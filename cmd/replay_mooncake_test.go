package cmd

// CLI-level tests for `blis replay --mooncake`.
// NOTE: these tests mutate package-level CLI vars and MUST NOT use t.Parallel().

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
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
		mooncakeArrival, mooncakeRate, mooncakeSmoothness = "", 0, 0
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
		"tracev2":     {"--trace-data", "d.csv"},
		"agentic":     {"--concurrency", "2"},
		"speedup":     {"--mooncake-speedup", "0"},
		"format":      {"--mooncake-format", "bogus"},
		"block size":  {"--mooncake-block-size", "4"},
		"output ids":  {},
		"flags alone": {},
		"rate alone":  {"--mooncake-rate", "2"},
		"no rate":     {"--mooncake-arrival", "poisson"},
		"smoothness":  {"--mooncake-arrival", "poisson", "--mooncake-rate", "2", "--mooncake-arrival-smoothness", "2"},
		"closed loop": {"--mooncake-arrival", "constant", "--mooncake-rate", "2", "--mooncake-concurrency", "1"},
		"zero rate":   {"--mooncake-arrival", "poisson", "--mooncake-rate", "0"},
		"NaN rate":    {"--mooncake-arrival", "gamma", "--mooncake-rate", "NaN"},
		"Inf rate":    {"--mooncake-arrival", "constant", "--mooncake-rate", "Inf"},
		"process":     {"--mooncake-arrival", "weibull", "--mooncake-rate", "2"},
		"huge rate":   {"--mooncake-arrival", "constant", "--mooncake-rate", "1e9"},
		"trace shape": {"--mooncake-arrival-smoothness", "2"},
		"bad shape":   {"--mooncake-arrival", "gamma", "--mooncake-rate", "2", "--mooncake-arrival-smoothness", "-1"},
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
		"flags alone": "--mooncake-format requires --mooncake",
		"rate alone":  "--mooncake-rate requires --mooncake-arrival",
		"no rate":     "requires --mooncake-rate",
		"smoothness":  "applies to --mooncake-arrival gamma only",
		"closed loop": "excludes --mooncake-concurrency",
		"zero rate":   "rate: must be positive",
		"NaN rate":    "rate: must be a finite number",
		"Inf rate":    "rate: must be a finite number",
		"process":     "--mooncake-arrival must be",
		"huge rate":   "--mooncake-rate must be between",
		"trace shape": "--mooncake-arrival-smoothness requires --mooncake-arrival",
		"bad shape":   "smoothness: must be positive",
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
