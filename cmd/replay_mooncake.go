package cmd

import (
	"time"

	"github.com/sirupsen/logrus"
	"github.com/spf13/cobra"

	sim "github.com/inference-sim/inference-sim/sim"
	simworkload "github.com/inference-sim/inference-sim/sim/workload"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/measurement"
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/workload"
)

// `blis replay --mooncake <trace.jsonl>`: replay a Mooncake JSONL trace the way aisim's trace
// replayer does (aisim 7f1309071, crates/core/src/replay/loadgen). Each row's hash_ids name
// its prompt's blocks, so requests share exactly the blocks they name; a session's turns run
// one at a time, each sent its delay after the previous one resolves.

var (
	mooncakePath        string
	mooncakeFormat      string
	mooncakeBlockSize   int
	mooncakeSpeedup     float64
	mooncakeConcurrency int
	mooncakeArrival     string
	mooncakeRate        float64
	mooncakeSmoothness  float64
	mooncakeWarmup      int
	mooncakeNoDelays    bool
)

// mooncakeFlags are the flags that apply only with --mooncake.
var mooncakeFlags = []string{"mooncake-format", "mooncake-block-size", "mooncake-speedup", "mooncake-concurrency",
	"mooncake-arrival", "mooncake-rate", "mooncake-arrival-smoothness", "mooncake-warmup-sessions", "mooncake-ignore-trace-delays"}

// mooncakeTraceArrival is --mooncake-arrival's default: each session starts at its timestamp.
const mooncakeTraceArrival = "trace"

func registerMooncakeReplayFlags(c *cobra.Command) {
	c.Flags().StringVar(&mooncakePath, "mooncake", "", "Replay a Mooncake JSONL trace (aisim's trace format: session_id, input_length, output_length, hash_ids, timestamp, delay per row) instead of a TraceV2 file. Excludes --trace-header/--trace-data/--session-mode and the agentic flags")
	c.Flags().StringVar(&mooncakeFormat, "mooncake-format", string(workload.MooncakeFull), `With --mooncake: "mooncake" (each turn's prompt is its own blocks) or "mooncake-delta" (each turn's prompt is the session's earlier prompts and completed outputs, then its own blocks)`)
	c.Flags().IntVar(&mooncakeBlockSize, "mooncake-block-size", simworkload.MooncakeDefaultBlockSize, "With --mooncake: the prompt tokens one hash id stands for")
	c.Flags().Float64Var(&mooncakeSpeedup, "mooncake-speedup", 1.0, "With --mooncake: divide every first-arrival timestamp and inter-turn delay by this (a concurrency load or a --mooncake-arrival process ignores first arrivals but still scales delays, so it is refused with --mooncake-ignore-trace-delays)")
	c.Flags().IntVar(&mooncakeConcurrency, "mooncake-concurrency", 0, "With --mooncake: run this many sessions at a time, admitted in file order, timestamps ignored (closed loop); 0 sends each session's first turn at its timestamp (open loop)")
	c.Flags().StringVar(&mooncakeArrival, "mooncake-arrival", mooncakeTraceArrival, `With --mooncake: when sessions start. "trace" starts each at its timestamp; "poisson", "gamma" or "constant" ignore the timestamps and draw the gaps between session starts, in file order, at --mooncake-rate (aiperf's request-rate mode with --continuation-dispatch direct). Later turns keep their trace delays either way, unless --mooncake-ignore-trace-delays`)
	c.Flags().Float64Var(&mooncakeRate, "mooncake-rate", 0, "With --mooncake-arrival poisson|gamma|constant: mean session starts per second, from 1e-6 to 1e6")
	c.Flags().IntVar(&mooncakeWarmup, "mooncake-warmup-sessions", 0, "With --mooncake: serve the first N sessions to start (timestamp order on trace timestamps, file order otherwise) but leave every one of their requests out of the metrics; the window starts at the first measured arrival. One phase, no hand-off: warm-up sessions keep loading the server while measured ones start. Take N >= the concurrency in closed loop, about rate x session lifetime in open loop. Must be below the session count")
	c.Flags().BoolVar(&mooncakeNoDelays, "mooncake-ignore-trace-delays", false, "With --mooncake-concurrency or --mooncake-arrival poisson|gamma|constant: send each later turn of a session as soon as the previous one resolves, dropping the trace's inter-turn delays (aiperf --ignore-trace-delays). No effect when the trace's timestamps start the sessions, as aiperf's flag does nothing under fixed-schedule")
	c.Flags().Float64Var(&mooncakeSmoothness, "mooncake-arrival-smoothness", 1, "With --mooncake-arrival gamma: the Gamma shape of the gaps (aiperf --arrival-smoothness): 1 is Poisson, below 1 burstier, above 1 smoother")
}

func mooncakeRequested() bool { return mooncakePath != "" }

// mooncakeRun is a resolved Mooncake replay.
type mooncakeRun struct {
	ref    *workload.MooncakeRef
	trace  *simworkload.MooncakeTrace
	driver *simworkload.MooncakeDriver
}

// checkMooncakeFlags refuses, before anything reads them, a --mooncake-* flag given without
// --mooncake and a flag of another workload given with it (R1).
func checkMooncakeFlags(cmd *cobra.Command) {
	if !mooncakeRequested() {
		for _, f := range mooncakeFlags {
			if cmd.Flags().Changed(f) {
				logrus.Fatalf("--%s requires --mooncake <trace.jsonl>", f)
			}
		}
		return
	}
	if agentXRequested() {
		logrus.Fatalf("--mooncake and --agentic-scenario/--workload-spec are two workloads; give one")
	}
	for _, f := range []string{"trace-header", "trace-data", "session-mode", "concurrent-sessions", "total-sessions", "shuffle-corpus", "think-time-ms", "think-time-dist", "trace-output", "corpus", "corpus-sha256", "concurrency", "benchmark-duration", "grace-period", "corpus-cache", "max-context-length"} {
		if cmd.Flags().Changed(f) {
			logrus.Fatalf("--%s does not apply to --mooncake (the trace fixes the workload)", f)
		}
	}
}

// buildMooncakeRun loads the trace and builds the driver. It returns the initial requests.
// checkMooncakeFlags has refused the flags of other workloads.
func buildMooncakeRun(cmd *cobra.Command) (*mooncakeRun, []*sim.Request) {
	format := workload.MooncakeFormat(mooncakeFormat)
	if format != workload.MooncakeFull && format != workload.MooncakeDelta {
		logrus.Fatalf("--mooncake-format must be %q or %q, got %q", workload.MooncakeFull, workload.MooncakeDelta, mooncakeFormat)
	}
	if mooncakeConcurrency < 0 {
		logrus.Fatalf("--mooncake-concurrency must be >= 0, got %d", mooncakeConcurrency)
	}
	if mooncakeWarmup < 0 {
		logrus.Fatalf("--mooncake-warmup-sessions must be >= 0, got %d", mooncakeWarmup)
	}
	arrival := mooncakeArrivalSpec(cmd)
	// As in aiperf, the flag has no effect when the trace's timestamps start the sessions.
	ignoreDelays := mooncakeNoDelays && (mooncakeConcurrency > 0 || arrival != nil)
	if mooncakeNoDelays && !ignoreDelays {
		logrus.Warnf("--mooncake-ignore-trace-delays has no effect with trace-timestamp session starts: pass --mooncake-concurrency or --mooncake-arrival poisson|gamma|constant (aiperf's flag likewise does nothing under fixed-schedule)")
	}
	// Under a concurrency load or drawn starts the speedup scales only the delays (R1).
	if ignoreDelays && cmd.Flags().Changed("mooncake-speedup") {
		logrus.Fatalf("--mooncake-speedup has nothing to scale with --mooncake-ignore-trace-delays: the load ignores first arrivals and the flag drops the delays")
	}
	t0 := time.Now()
	tr, err := simworkload.LoadMooncakeTrace(mooncakePath, mooncakeBlockSize)
	if err != nil {
		logrus.Fatalf("mooncake trace: %v", err)
	}
	// aisim normalizes the session starts and then applies the speedup (traffic.rs:732).
	tr.NormalizeSessionStarts()
	if err := tr.SpeedUp(mooncakeSpeedup); err != nil {
		logrus.Fatalf("--mooncake-speedup: %v", err)
	}
	if arrival != nil {
		s, err := simworkload.NewMooncakeArrivalSampler(string(arrival.Process), arrival.Rate, arrival.Smoothness)
		if err != nil {
			logrus.Fatalf("--mooncake-arrival: %v", err)
		}
		tr.DrawSessionStarts(s, sim.NewStream(seed, sim.StreamName{Component: "workload/mooncake", Purpose: "session-starts"}))
		logrus.Infof("mooncake replay: session starts drawn from %s at %g sessions/s; trace timestamps ignored", arrival.Process, arrival.Rate)
	}
	digest, err := fileDigest(mooncakePath)
	if err != nil {
		logrus.Fatalf("--mooncake %s: %v", mooncakePath, err)
	}
	drv, initial, err := simworkload.NewMooncakeDriver(tr, simworkload.MooncakeDriverConfig{
		Delta:          format == workload.MooncakeDelta,
		Concurrency:    mooncakeConcurrency,
		TimeoutUs:      mooncakeTimeoutUs(cmd),
		WarmupSessions: mooncakeWarmup,
		IgnoreDelays:   ignoreDelays,
	})
	if err != nil {
		if mooncakeWarmup >= len(tr.Sessions) {
			logrus.Fatalf("--mooncake-warmup-sessions %d leaves no session to measure: the trace has %d sessions", mooncakeWarmup, len(tr.Sessions))
		}
		logrus.Fatalf("mooncake replay: %v", err)
	}
	logrus.Infof("mooncake replay: %d rows, %d sessions, %d distinct hash ids, block size %d, sha256 %s, loaded in %.1fs",
		tr.Rows, len(tr.Sessions), tr.UniqueHashIDs, tr.BlockSize, digest, time.Since(t0).Seconds())
	ref := &workload.MooncakeRef{
		Data: artifactRef(mooncakePath), SHA256: digest, Rows: tr.Rows, Format: format,
		BlockSize: tr.BlockSize, Speedup: mooncakeSpeedup, Concurrency: mooncakeConcurrency,
		Arrival: arrival, WarmupSessions: mooncakeWarmup, IgnoreTraceDelays: ignoreDelays,
	}
	return &mooncakeRun{ref: ref, trace: tr, driver: drv}, initial
}

// mooncakeArrivalSpec is the session-arrival process the flags ask for, nil for "trace". It
// refuses a rate or smoothness given where it does not apply, and a process with a
// concurrency load (R1).
func mooncakeArrivalSpec(cmd *cobra.Command) *workload.MooncakeArrival {
	if mooncakeArrival == mooncakeTraceArrival {
		for _, f := range []string{"mooncake-rate", "mooncake-arrival-smoothness"} {
			if cmd.Flags().Changed(f) {
				logrus.Fatalf("--%s requires --mooncake-arrival poisson|gamma|constant", f)
			}
		}
		return nil
	}
	a := &workload.MooncakeArrival{Process: workload.MooncakeArrivalProcess(mooncakeArrival), Rate: mooncakeRate}
	switch a.Process {
	case workload.MooncakePoisson, workload.MooncakeConstant:
		if cmd.Flags().Changed("mooncake-arrival-smoothness") {
			logrus.Fatalf("--mooncake-arrival-smoothness applies to --mooncake-arrival gamma only")
		}
	case workload.MooncakeGamma:
		a.Smoothness = mooncakeSmoothness
	default:
		logrus.Fatalf("--mooncake-arrival must be %q, %q, %q or %q, got %q", mooncakeTraceArrival,
			workload.MooncakePoisson, workload.MooncakeGamma, workload.MooncakeConstant, mooncakeArrival)
	}
	if !cmd.Flags().Changed("mooncake-rate") {
		logrus.Fatalf("--mooncake-arrival %s requires --mooncake-rate (session starts per second)", mooncakeArrival)
	}
	if mooncakeConcurrency > 0 {
		logrus.Fatalf("--mooncake-arrival %s excludes --mooncake-concurrency: drawn session starts are open loop", mooncakeArrival)
	}
	if p := a.Validate(); !p.OK() {
		logrus.Fatalf("--mooncake-arrival: %s", p.Error())
	}
	if a.Rate < simworkload.MooncakeMinArrivalRate || a.Rate > simworkload.MooncakeMaxArrivalRate {
		logrus.Fatalf("--mooncake-rate must be between %g and %g sessions per second, got %g",
			simworkload.MooncakeMinArrivalRate, simworkload.MooncakeMaxArrivalRate, a.Rate)
	}
	return a
}

// mooncakeTimeoutUs is the client deadline in µs: none unless --timeout is set, as aisim
// sets no request deadline; a negative --timeout is none as well.
func mooncakeTimeoutUs(cmd *cobra.Command) int64 {
	if !cmd.Flags().Changed("timeout") || requestTimeoutSecs < 0 {
		return 0
	}
	return int64(requestTimeoutSecs) * 1_000_000
}

// requests is the number of requests the trace holds.
func (m *mooncakeRun) requests() int { return m.trace.Requests() }

// runControls are the run controls a Mooncake replay records.
func (m *mooncakeRun) runControls() runControls {
	return runControls{Seed: seed, NumRequests: m.requests(),
		Load: measurement.Load{Concurrency: m.ref.Concurrency}, Binding: &workload.Binding{Mooncake: m.ref}}
}

// frameGenerator is what a Mooncake replay tells the frame about its requests.
func (m *mooncakeRun) frameGenerator() frameGenerator {
	g := frameGenerator{Kind: generatorMooncake, Source: "sha256:" + m.ref.SHA256, Seed: seed}
	if m.ref.WarmupSessions > 0 {
		g.Warmup = "sessions" // the driver marks the warm-up sessions' requests
	}
	return g
}

// logStats reports on stderr how far the sessions got.
func (m *mooncakeRun) logStats() {
	st := m.driver.Stats()
	logrus.Infof("mooncake replay: %d sessions, %d started (%d warm-up, not measured), %d finished, %d turns unserved", st.Sessions, st.Started, st.WarmupSessions, st.Finished, st.UnservedTurns)
	if st.WarmupSessions > 0 && st.Started <= st.WarmupSessions {
		logrus.Warnf("mooncake replay: every one of the %d sessions that started is a warm-up session, so nothing was measured: the --horizon cap ended the run first", st.Started)
	}
	if st.Started < st.Sessions {
		logrus.Warnf("mooncake replay: %d of %d sessions never started: the --horizon cap ended the run first", st.Sessions-st.Started, st.Sessions)
	}
}
