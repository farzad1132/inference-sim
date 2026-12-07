package cmd

// CLI-level tests for `blis replay --mooncake`.
// NOTE: these tests mutate package-level CLI vars and MUST NOT use t.Parallel().

import (
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/inference-sim/inference-sim/substrate/contracts/spec/result"
)

// mooncakeTestTrace is three sessions of three turns: the first turns share their first two
// blocks, each later turn extends its session's prompt by one block, and one session states
// a timestamp and delays.
const mooncakeTestTrace = `{"session_id":"a","input_length":40,"output_length":4,"hash_ids":[1,2,3]}
{"session_id":"b","input_length":40,"output_length":4,"hash_ids":[1,2,4],"timestamp":0}
{"session_id":"a","input_length":56,"output_length":4,"hash_ids":[1,2,3,5],"delay":0}
{"session_id":"c","input_length":40,"output_length":4,"hash_ids":[1,2,6],"timestamp":3}
{"session_id":"b","input_length":56,"output_length":4,"hash_ids":[1,2,4,7],"timestamp":40}
{"session_id":"a","input_length":72,"output_length":4,"hash_ids":[1,2,3,5,8]}
{"session_id":"c","input_length":56,"output_length":4,"hash_ids":[1,2,6,9],"delay":5}
{"session_id":"b","input_length":72,"output_length":4,"hash_ids":[1,2,4,7,10],"delay":2.5}
{"session_id":"c","input_length":72,"output_length":4,"hash_ids":[1,2,6,9,11]}
`

func writeMooncakeTestTrace(t *testing.T) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "trace.jsonl")
	if err := os.WriteFile(p, []byte(mooncakeTestTrace), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

// runMooncakeReplay runs replayCmd over a Mooncake trace and returns stdout (the Result).
func runMooncakeReplay(t *testing.T, path string, args ...string) []byte {
	t.Helper()
	restore := captureCmdLevelVars()
	origSession := replaySessionMode
	defer func() {
		restore.restore()
		replaySessionMode = origSession
		mooncakePath, mooncakeFormat, mooncakeBlockSize, mooncakeSpeedup, mooncakeConcurrency = "", "", 0, 0, 0
		mooncakeArrival, mooncakeRate, mooncakeSmoothness, mooncakeWarmup = "", 0, 0, 0
		mooncakeNoDelays = false
		goodputSLOTTFT = ""
	}()
	catalogDir := setupKernelTestFixtures(t)
	testCmd := &cobra.Command{}
	registerSimConfigFlags(testCmd)
	registerAgentXReplayFlags(testCmd)
	registerMooncakeReplayFlags(testCmd)
	testCmd.Flags().StringVar(&traceHeaderPath, "trace-header", "", "")
	testCmd.Flags().StringVar(&traceDataPath, "trace-data", "", "")
	testCmd.Flags().StringVar(&replaySessionMode, "session-mode", "fixed", "")
	testCmd.Flags().IntVar(&requestTimeoutSecs, "timeout", 300, "")
	testCmd.Flags().StringVar(&goodputSLOTTFT, "slo-ttft", "", "")
	base := []string{
		"--catalog", catalogDir, "--scenario", kernelTestScenario, "--scenarios", kernelScenariosDir(t), "--registry", kernelRegistryDir(t),
		"--defaults-filepath", "../defaults.yaml",
		"--mooncake", path, "--mooncake-block-size", "16",
	}
	if err := testCmd.ParseFlags(append(base, args...)); err != nil {
		t.Fatalf("ParseFlags: %v", err)
	}
	origStdout := os.Stdout
	r, w, _ := os.Pipe()
	os.Stdout = w
	done := make(chan []byte, 1)
	go func() { b, _ := io.ReadAll(r); done <- b }()
	replayCmd.Run(testCmd, nil)
	_ = w.Close()
	os.Stdout = origStdout
	return <-done
}

// TestReplayMooncake_DeterministicConservingAndOrdered: INV-6 (two runs' Results are equal
// outside runtime), INV-1 (every turn of the trace is generated and completes), the Result
// names the trace in a mooncake binding, every session's first turn arrives at its
// normalized timestamp, and each later turn arrives no earlier than the previous one ends
// plus its delay.
func TestReplayMooncake_DeterministicConservingAndOrdered(t *testing.T) {
	path := writeMooncakeTestTrace(t)
	a := runMooncakeReplay(t, path)
	b := runMooncakeReplay(t, path)
	if len(a) == 0 || withoutRuntimeOrArtifactPaths(t, string(a)) != withoutRuntimeOrArtifactPaths(t, string(b)) {
		t.Fatal("mooncake replay is not byte-identical across runs outside runtime")
	}
	r := parseResult(t, string(a))
	if q := r.Requests; q.Generated != 9 || q.Completed != 9 {
		t.Fatalf("requests %+v, want 9 generated and completed", q)
	}
	m := r.Frame.Generator.Workload
	if m == nil || m.Mooncake == nil || m.Mooncake.Rows != 9 || m.Mooncake.BlockSize != 16 || m.Mooncake.Format != "mooncake" || len(m.Mooncake.SHA256) != 64 {
		t.Fatalf("workload binding %+v", m)
	}
	type turn struct{ arrival, end int64 }
	rows := mooncakeRowsByID(t, r)
	bySession := map[string][]turn{}
	for s := range 3 {
		for k := range 3 {
			row, ok := rows[fmt.Sprintf("mooncake_%d_%d", s, k)]
			if !ok {
				t.Fatalf("no row mooncake_%d_%d", s, k)
			}
			bySession[row.SessionID] = append(bySession[row.SessionID], turn{row.arrival, row.end})
		}
	}
	// The first turns arrive at 0, 0 and 3 ms; b's second turn waits 40 ms after its first
	// (inferred from timestamps), c's 5 ms, a's none.
	first := map[string]int64{"a": 0, "b": 0, "c": 3000}
	delay := map[string][]int64{"a": {0, 0}, "b": {40_000, 2_500}, "c": {5_000, 0}}
	for s, turns := range bySession {
		if turns[0].arrival != first[s] {
			t.Errorf("session %s first turn at %d µs, want %d", s, turns[0].arrival, first[s])
		}
		for k := 1; k < len(turns); k++ {
			if want := turns[k-1].end + delay[s][k-1]; turns[k].arrival != want {
				t.Errorf("session %s turn %d at %d µs, want previous end + delay = %d", s, k, turns[k].arrival, want)
			}
		}
	}
}

// TestReplayMooncake_ConcurrencyRunsSessionsInTurn: under --mooncake-concurrency 1 each
// session starts when the one before it ends.
func TestReplayMooncake_ConcurrencyRunsSessionsInTurn(t *testing.T) {
	r := parseResult(t, string(runMooncakeReplay(t, writeMooncakeTestTrace(t), "--mooncake-concurrency", "1")))
	if r.Requests.Completed != 9 || r.Frame.Generator.Load.Concurrency != 1 {
		t.Fatalf("requests %+v, load %+v", r.Requests, r.Frame.Generator.Load)
	}
	rows := mooncakeRowsByID(t, r)
	lastEnd, firstOfNext := rows["mooncake_0_2"].end, rows["mooncake_1_0"].arrival
	if lastEnd == 0 || firstOfNext != lastEnd {
		t.Errorf("session 1 starts at %d µs, session 0 ends at %d µs", firstOfNext, lastEnd)
	}
}

// TestReplayMooncake_Refusals: a flag of another workload, a Mooncake flag without
// --mooncake, a non-positive speedup, an unknown format and a malformed trace
// are each refused at startup.
func TestReplayMooncake_Refusals(t *testing.T) {
	cases := map[string][]string{
		"tracev2":           {"--trace-data", "d.csv"},
		"agentic":           {"--concurrency", "2"},
		"speedup":           {"--mooncake-speedup", "0"},
		"format":            {"--mooncake-format", "bogus"},
		"block size":        {"--mooncake-block-size", "4"},
		"output ids":        {},
		"flags alone":       {},
		"rate alone":        {"--mooncake-rate", "2"},
		"no rate":           {"--mooncake-arrival", "poisson"},
		"smoothness":        {"--mooncake-arrival", "poisson", "--mooncake-rate", "2", "--mooncake-arrival-smoothness", "2"},
		"closed loop":       {"--mooncake-arrival", "constant", "--mooncake-rate", "2", "--mooncake-concurrency", "1"},
		"zero rate":         {"--mooncake-arrival", "poisson", "--mooncake-rate", "0"},
		"NaN rate":          {"--mooncake-arrival", "gamma", "--mooncake-rate", "NaN"},
		"Inf rate":          {"--mooncake-arrival", "constant", "--mooncake-rate", "Inf"},
		"process":           {"--mooncake-arrival", "weibull", "--mooncake-rate", "2"},
		"huge rate":         {"--mooncake-arrival", "constant", "--mooncake-rate", "1e9"},
		"trace shape":       {"--mooncake-arrival-smoothness", "2"},
		"bad shape":         {"--mooncake-arrival", "gamma", "--mooncake-rate", "2", "--mooncake-arrival-smoothness", "-1"},
		"warmup <0":         {"--mooncake-warmup-sessions", "-1"},
		"warmup all":        {"--mooncake-warmup-sessions", "3"},
		"no delays speedup": {"--mooncake-concurrency", "1", "--mooncake-ignore-trace-delays", "--mooncake-speedup", "2"},
	}
	if name := os.Getenv("BLIS_MOONCAKE_REFUSAL"); name != "" {
		path := writeMooncakeTestTrace(t)
		switch name {
		case "output ids":
			_ = os.WriteFile(path, []byte(`{"output_length":2,"output_token_ids":[1],"hash_ids":[1]}`+"\n"), 0o644)
		case "flags alone":
			path = ""
		}
		args := cases[name]
		if name == "flags alone" {
			args = []string{"--mooncake-format", "mooncake-delta"}
		}
		runMooncakeReplay(t, path, args...)
		os.Exit(0)
	}
	want := map[string]string{
		"tracev2": "--trace-data does not apply to --mooncake", "agentic": "--concurrency does not apply to --mooncake",
		"speedup": "ratio must be a finite positive number", "format": "--mooncake-format must be",
		"block size": "exceeds hash_ids capacity", "output ids": "does not match output_token_ids length",
		"flags alone":       "--mooncake-format requires --mooncake",
		"rate alone":        "--mooncake-rate requires --mooncake-arrival",
		"no rate":           "requires --mooncake-rate",
		"smoothness":        "applies to --mooncake-arrival gamma only",
		"closed loop":       "excludes --mooncake-concurrency",
		"zero rate":         "rate: must be positive",
		"NaN rate":          "rate: must be a finite number",
		"Inf rate":          "rate: must be a finite number",
		"process":           "--mooncake-arrival must be",
		"huge rate":         "--mooncake-rate must be between",
		"trace shape":       "--mooncake-arrival-smoothness requires --mooncake-arrival",
		"bad shape":         "smoothness: must be positive",
		"warmup <0":         "--mooncake-warmup-sessions must be >= 0",
		"warmup all":        "leaves no session to measure: the trace has 3 sessions",
		"no delays speedup": "--mooncake-speedup has nothing to scale",
	}
	for name, w := range want {
		cmd := exec.Command(os.Args[0], "-test.run=TestReplayMooncake_Refusals")
		cmd.Env = append(os.Environ(), "BLIS_MOONCAKE_REFUSAL="+name)
		out, err := cmd.CombinedOutput()
		if err == nil || !strings.Contains(string(out), w) {
			t.Errorf("%s: want a fatal refusal mentioning %q, got err=%v\n%s", name, w, err, out)
		}
	}
}

// TestReplayMooncake_DrawnSessionStarts: with --mooncake-arrival the trace's timestamps are
// ignored; sessions start in file order at drawn times (one constant gap apart under
// constant), the same seed reproduces the Result, another seed moves the starts, later turns
// keep their delays, and the Result records the process.
func TestReplayMooncake_DrawnSessionStarts(t *testing.T) {
	path := writeMooncakeTestTrace(t)
	a := runMooncakeReplay(t, path, "--mooncake-arrival", "constant", "--mooncake-rate", "4")
	r := parseResult(t, string(a))
	if r.Requests.Completed != 9 {
		t.Fatalf("requests %+v", r.Requests)
	}
	rows := mooncakeRowsByID(t, r)
	for s, want := range []int64{250_000, 500_000, 750_000} {
		if got := rows[fmt.Sprintf("mooncake_%d_0", s)].arrival; got != want {
			t.Errorf("session %d starts at %d µs, want %d", s, got, want)
		}
	}
	// Session b (index 1) waits 40 ms after its first turn ends, inferred from timestamps.
	if b0, b1 := rows["mooncake_1_0"], rows["mooncake_1_1"]; b1.arrival != b0.end+40_000 {
		t.Errorf("b's second turn at %d µs, want first end + 40 ms = %d", b1.arrival, b0.end+40_000)
	}
	m := r.Frame.Generator.Workload.Mooncake
	if m.Arrival == nil || m.Arrival.Process != "constant" || m.Arrival.Rate != 4 {
		t.Fatalf("recorded arrival %+v", m.Arrival)
	}
	gamma := []string{"--mooncake-arrival", "gamma", "--mooncake-rate", "50", "--mooncake-arrival-smoothness", "0.5"}
	x := runMooncakeReplay(t, path, append(gamma, "--seed", "3")...)
	y := runMooncakeReplay(t, path, append(gamma, "--seed", "3")...)
	if withoutRuntimeOrArtifactPaths(t, string(x)) != withoutRuntimeOrArtifactPaths(t, string(y)) {
		t.Fatal("the same seed gave different Results")
	}
	z := runMooncakeReplay(t, path, append(gamma, "--seed", "4")...)
	if mooncakeRowsByID(t, parseResult(t, string(x)))["mooncake_0_0"].arrival == mooncakeRowsByID(t, parseResult(t, string(z)))["mooncake_0_0"].arrival {
		t.Error("two seeds drew the same first start")
	}
}

// TestReplayMooncake_IgnoreTraceDelays: under a concurrency load or drawn starts,
// --mooncake-ignore-trace-delays sends every later turn at the tick the previous one ends, and
// the Result records it. On trace timestamps it does nothing, as aiperf's flag does nothing
// under fixed-schedule: the Result is the one without the flag, recording false.
func TestReplayMooncake_IgnoreTraceDelays(t *testing.T) {
	path := writeMooncakeTestTrace(t)
	const flag = "--mooncake-ignore-trace-delays"
	loads := map[string][]string{
		"concurrency": {"--mooncake-concurrency", "1"},
		"drawn":       {"--mooncake-arrival", "constant", "--mooncake-rate", "4"},
	}
	for name, load := range loads {
		t.Run(name, func(t *testing.T) {
			r := parseResult(t, string(runMooncakeReplay(t, path, append(load, flag)...)))
			if r.Requests.Completed != 9 {
				t.Fatalf("requests %+v", r.Requests)
			}
			rows := mooncakeRowsByID(t, r)
			for s := range 3 {
				for k := 1; k < 3; k++ {
					prev, cur := rows[fmt.Sprintf("mooncake_%d_%d", s, k-1)], rows[fmt.Sprintf("mooncake_%d_%d", s, k)]
					if prev.end == 0 || cur.arrival != prev.end {
						t.Errorf("session %d turn %d at %d µs, want the previous turn's end %d", s, k, cur.arrival, prev.end)
					}
				}
			}
			if !r.Frame.Generator.Workload.Mooncake.IgnoreTraceDelays {
				t.Error("the Result does not record ignore_trace_delays")
			}
			// Without the flag, b (index 1) waits 40 ms after its first turn ends.
			kept := mooncakeRowsByID(t, parseResult(t, string(runMooncakeReplay(t, path, load...))))
			if b0, b1 := kept["mooncake_1_0"], kept["mooncake_1_1"]; b1.arrival != b0.end+40_000 {
				t.Errorf("without the flag b's second turn at %d µs, want first end + 40 ms = %d", b1.arrival, b0.end+40_000)
			}
		})
	}
	// Only input.options, the record of the flags given, may differ.
	withoutOptions := func(stdout []byte) (string, []result.Option) {
		r := parseResult(t, string(stdout))
		opts := r.Input.Options
		r.Input.Options = nil
		data, err := result.Marshal(r, result.FormatJSON)
		if err != nil {
			t.Fatal(err)
		}
		return withoutRuntimeOrArtifactPaths(t, string(data)), opts
	}
	t.Run("trace timestamps", func(t *testing.T) {
		with, opts := withoutOptions(runMooncakeReplay(t, path, flag))
		without, _ := withoutOptions(runMooncakeReplay(t, path))
		if with != without {
			t.Fatalf("on trace timestamps the flag changed the Result:\n%s", firstDiff(with, without))
		}
		if !slices.ContainsFunc(opts, func(o result.Option) bool { return o.Name == "mooncake-ignore-trace-delays" }) {
			t.Errorf("input.options %+v does not record the flag as given", opts)
		}
		if parseResult(t, with).Frame.Generator.Workload.Mooncake.IgnoreTraceDelays {
			t.Error("a trace-timestamp run recorded ignore_trace_delays: true")
		}
	})
}

// TestReplayMooncake_WarmupSessions: --mooncake-warmup-sessions 1 serves every turn but leaves
// the first session to start (a, tied with b at 0 and first in the file) out of the metrics:
// the per-request figures count the other six turns, the frame marks the warm-up and opens
// the window at the first measured arrival, and the Result records the count.
func TestReplayMooncake_WarmupSessions(t *testing.T) {
	path := writeMooncakeTestTrace(t)
	r := parseResult(t, string(runMooncakeReplay(t, path, "--mooncake-warmup-sessions", "1")))
	if r.Requests.Completed != 9 {
		t.Fatalf("requests %+v: warm-up turns must still be served", r.Requests)
	}
	if f, ok := r.Metrics["ttft_p99_ms"]; !ok || f.Samples != 6 {
		t.Errorf("ttft_p99_ms %+v, want 6 samples (sessions b and c)", f)
	}
	if w := r.Frame.Phases.Warmup.Rule; w != result.WarmupMarked {
		t.Errorf("warm-up rule %q, want %q", w, result.WarmupMarked)
	}
	if s := r.Frame.Phases.Measured.Start; s != result.StartFirstArrivalAfterWarmup {
		t.Errorf("window start %q", s)
	}
	// Session a (warm-up) and b both start at 0 and c at 3 ms, so the window still opens at 0;
	// what moves is the session breakdown, which counts b and c only.
	if r.Breakdowns == nil || r.Breakdowns.Sessions["sessions"] != 2 {
		t.Errorf("session breakdown %+v, want the 2 measured sessions", r.Breakdowns)
	}
	if n := r.Frame.Generator.Workload.Mooncake.WarmupSessions; n != 1 {
		t.Errorf("recorded warm-up sessions %d, want 1", n)
	}
	all := parseResult(t, string(runMooncakeReplay(t, path)))
	if f := all.Metrics["ttft_p99_ms"]; f.Samples != 9 || all.Frame.Phases.Warmup.Rule != result.WarmupNone {
		t.Errorf("without warm-up: ttft %+v, rule %q", f, all.Frame.Phases.Warmup.Rule)
	}
}

// TestReplayMooncake_WarmupLeavesGoodput: goodput counts measured requests only, in its
// numerator (completed, met) and its denominator (the arrivals slo_attainment is over). A TTFT
// target of an hour is met by every request, so attainment stays 1 with or without warm-up.
func TestReplayMooncake_WarmupLeavesGoodput(t *testing.T) {
	path := writeMooncakeTestTrace(t)
	for _, c := range []struct {
		warmup string
		want   int
	}{{"0", 9}, {"1", 6}, {"2", 3}} { // with 2, the window opens at c's start, 3 ms in
		r := parseResult(t, string(runMooncakeReplay(t, path, "--slo-ttft", "default=1h", "--mooncake-warmup-sessions", c.warmup)))
		if r.Goodput == nil {
			t.Fatalf("warm-up %s: no goodput section", c.warmup)
		}
		g := r.Goodput.PerClass["default"]
		att := r.Metrics["slo_attainment"]
		if g.Completed != c.want || g.Met != c.want || att.Samples != c.want || att.Value != 1 {
			t.Errorf("warm-up %s: goodput %+v, slo_attainment %+v; want %d measured requests, all met", c.warmup, g, att, c.want)
		}
		// goodput_rps is over the measured window, as request_throughput is: every measured
		// request met the target, so the two rates are equal.
		if gp, thr := r.Metrics["goodput_rps"].Value, r.Metrics["request_throughput"].Value; math.Abs(gp-float64(c.want)/r.Window.DurationS) > 1e-9 || math.Abs(gp-thr) > 1e-9 {
			t.Errorf("warm-up %s: goodput_rps %v, want %d over the %v s window (request_throughput %v)", c.warmup, gp, c.want, r.Window.DurationS, thr)
		}
	}
}

type mooncakeRow struct {
	SessionID    string
	arrival, end int64
}

// mooncakeRowsByID is the Result's request rows by id, with each one's arrival and
// completion (arrival + e2e) in µs.
func mooncakeRowsByID(t *testing.T, r *result.Result) map[string]mooncakeRow {
	t.Helper()
	out := map[string]mooncakeRow{}
	for _, row := range r.RequestRows {
		if row.E2EUs == nil {
			t.Fatalf("row %s has no e2e", row.ID)
		}
		out[row.ID] = mooncakeRow{SessionID: row.SessionID, arrival: row.ArrivalUs, end: row.ArrivalUs + *row.E2EUs}
	}
	return out
}

// TestReplayMooncake_FromResultReproduces: a Mooncake replay's Result records the trace by
// its sha256, never its path; `blis replay --from-result` with the same file reproduces its
// metrics and request rows, and with another file is refused.
func TestReplayMooncake_FromResultReproduces(t *testing.T) {
	path := writeMooncakeTestTrace(t)
	args := []string{"replay", "--scenario", kernelTestScenario, "--mooncake", path, "--mooncake-block-size", "16"}
	out, stderr, err := runKernelCLI(t, args...)
	if err != nil {
		t.Fatalf("replay: %v\n%s", err, lastLines(stderr, 3))
	}
	if strings.Contains(out, filepath.Dir(path)) {
		t.Fatal("the Result records the trace's host path")
	}
	file := filepath.Join(t.TempDir(), "r.json")
	if err := os.WriteFile(file, []byte(out), 0o644); err != nil {
		t.Fatal(err)
	}
	again, stderr, err := runKernelCLI(t, "replay", "--from-result", file, "--mooncake", path)
	if err != nil {
		t.Fatalf("--from-result: %v\n%s", err, lastLines(stderr, 3))
	}
	a, b := parseResult(t, out), parseResult(t, again)
	if a.Requests.Completed != b.Requests.Completed || a.Requests.Completed != 9 || len(a.RequestRows) != len(b.RequestRows) {
		t.Fatalf("reproduction differs: %+v vs %+v", a.Requests, b.Requests)
	}
	for i := range a.RequestRows {
		if ra, rb := a.RequestRows[i], b.RequestRows[i]; ra.ID != rb.ID || ra.ArrivalUs != rb.ArrivalUs || *ra.E2EUs != *rb.E2EUs {
			t.Fatalf("row %d differs: %+v vs %+v", i, ra, rb)
		}
	}
	other := filepath.Join(t.TempDir(), "other.jsonl")
	if err := os.WriteFile(other, []byte(mooncakeTestTrace+`{"output_length":1,"hash_ids":[1]}`+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, stderr, err := runKernelCLI(t, "replay", "--from-result", file, "--mooncake", other); err == nil || !strings.Contains(stderr, "is not the file the Result was produced with") {
		t.Errorf("another trace was not refused: err=%v\n%s", err, lastLines(stderr, 3))
	}
}
