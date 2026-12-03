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
)

// mooncakeFlags are the flags that apply only with --mooncake.
var mooncakeFlags = []string{"mooncake-format", "mooncake-block-size", "mooncake-speedup", "mooncake-concurrency"}

func registerMooncakeReplayFlags(c *cobra.Command) {
	c.Flags().StringVar(&mooncakePath, "mooncake", "", "Replay a Mooncake JSONL trace (aisim's trace format: session_id, input_length, output_length, hash_ids, timestamp, delay per row) instead of a TraceV2 file. Excludes --trace-header/--trace-data/--session-mode and the agentic flags")
	c.Flags().StringVar(&mooncakeFormat, "mooncake-format", string(workload.MooncakeFull), `With --mooncake: "mooncake" (each turn's prompt is its own blocks) or "mooncake-delta" (each turn's prompt is the session's earlier prompts and completed outputs, then its own blocks)`)
	c.Flags().IntVar(&mooncakeBlockSize, "mooncake-block-size", simworkload.MooncakeDefaultBlockSize, "With --mooncake: the prompt tokens one hash id stands for")
	c.Flags().Float64Var(&mooncakeSpeedup, "mooncake-speedup", 1.0, "With --mooncake: divide every first-arrival timestamp and inter-turn delay by this (a concurrency load ignores first arrivals but still scales delays)")
	c.Flags().IntVar(&mooncakeConcurrency, "mooncake-concurrency", 0, "With --mooncake: run this many sessions at a time, admitted in file order, timestamps ignored (closed loop); 0 sends each session's first turn at its timestamp (open loop)")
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
	digest, err := fileDigest(mooncakePath)
	if err != nil {
		logrus.Fatalf("--mooncake %s: %v", mooncakePath, err)
	}
	drv, initial, err := simworkload.NewMooncakeDriver(tr, simworkload.MooncakeDriverConfig{
		Delta:       format == workload.MooncakeDelta,
		Concurrency: mooncakeConcurrency,
		TimeoutUs:   mooncakeTimeoutUs(cmd),
	})
	if err != nil {
		logrus.Fatalf("mooncake replay: %v", err)
	}
	logrus.Infof("mooncake replay: %d rows, %d sessions, %d distinct hash ids, block size %d, sha256 %s, loaded in %.1fs",
		tr.Rows, len(tr.Sessions), tr.UniqueHashIDs, tr.BlockSize, digest, time.Since(t0).Seconds())
	ref := &workload.MooncakeRef{
		Data: artifactRef(mooncakePath), SHA256: digest, Rows: tr.Rows, Format: format,
		BlockSize: tr.BlockSize, Speedup: mooncakeSpeedup, Concurrency: mooncakeConcurrency,
	}
	return &mooncakeRun{ref: ref, trace: tr, driver: drv}, initial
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
	return frameGenerator{Kind: generatorMooncake, Source: "sha256:" + m.ref.SHA256, Seed: seed}
}

// logStats reports on stderr how far the sessions got.
func (m *mooncakeRun) logStats() {
	st := m.driver.Stats()
	logrus.Infof("mooncake replay: %d sessions, %d started, %d finished, %d turns unserved", st.Sessions, st.Started, st.Finished, st.UnservedTurns)
	if st.Started < st.Sessions {
		logrus.Warnf("mooncake replay: %d of %d sessions never started: the --horizon cap ended the run first", st.Sessions-st.Started, st.Sessions)
	}
}
