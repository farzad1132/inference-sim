package workload

// The Mooncake replay driver: a port of aisim's WorkloadDriver under its trace and
// concurrency policies (aisim 7f1309071, crates/core/src/replay/loadgen/driver.rs). A session
// has at most one turn in flight; turn k+1 is sent delay_after_previous after turn k resolves,
// or at once under IgnoreDelays.
// Under the trace policy (open loop) a session's first turn is sent at its first timestamp;
// under the concurrency policy N sessions run at a time, admitted in file order.

import (
	"fmt"
	"slices"

	"github.com/inference-sim/inference-sim/sim"
)

// MooncakeDriverConfig configures a Mooncake replay.
type MooncakeDriverConfig struct {
	// Delta selects the mooncake-delta format (aisim PromptMode::DeltaCumulative): each
	// turn's prompt is the session's earlier prompts and completed outputs followed by the
	// turn's own blocks. False is the mooncake format: each turn's prompt is its own blocks.
	Delta bool
	// Concurrency > 0 selects aisim's concurrency load (closed loop): that many sessions at a
	// time, timestamps ignored. 0 selects trace_timestamps (open loop).
	Concurrency int
	// TimeoutUs > 0 gives every request a client deadline of arrival + TimeoutUs. 0 is none,
	// as in aisim, which sets no request deadline.
	TimeoutUs int64
	// WarmupSessions is the number of sessions, counted in the order their first turns are
	// sent, whose every turn is tagged sim.PhaseWarmup: served, so it loads the cluster, but
	// left out of the metrics. The order is timestamp order (ties in file order) on trace
	// timestamps and file order under drawn starts or a concurrency load. 0 measures all.
	WarmupSessions int
	// IgnoreDelays sends turn k+1 at the tick turn k resolves, dropping the trace's
	// delay_after_previous (aiperf --ignore-trace-delays). False keeps the delays.
	IgnoreDelays bool
}

// MooncakeStats counts sessions by how far they got.
type MooncakeStats struct {
	Sessions int `json:"sessions"`
	// WarmupSessions is the sessions tagged warm-up: the first ones to start.
	WarmupSessions int `json:"warmup_sessions"`
	// Started is the sessions whose first turn was sent.
	Started int `json:"started"`
	// Finished is the sessions whose last turn resolved.
	Finished int `json:"finished"`
	// UnservedTurns is the turns the cluster or the engine ended without serving; the
	// session went on to its next turn, as aisim's does after a rejected turn.
	UnservedTurns int `json:"unserved_turns"`
}

type mooncakeSessionState struct {
	next    int // index of the turn in flight, or of the next turn to send
	started bool
	warmup  bool          // one of the first WarmupSessions sessions to start
	history []sim.TokenID // mooncake-delta: the prompt so far, outputs included
}

// MooncakeDriver issues a Mooncake trace's requests. It is called on the cluster's single
// Run goroutine only.
type MooncakeDriver struct {
	trace       *MooncakeTrace
	cfg         MooncakeDriverConfig
	sessions    []mooncakeSessionState
	inFlight    map[string]int // in-flight request id -> session index
	nextPending int            // concurrency: next session to admit
	active      int            // concurrency: sessions admitted and not ended
	stats       MooncakeStats
}

// NewMooncakeDriver builds the driver and returns it with the requests to send at the start:
// every session's first turn (trace policy), or the first Concurrency sessions' (concurrency
// policy), in arrival order, ties in file order.
func NewMooncakeDriver(t *MooncakeTrace, cfg MooncakeDriverConfig) (*MooncakeDriver, []*sim.Request, error) {
	if t == nil || len(t.Sessions) == 0 {
		return nil, nil, fmt.Errorf("mooncake trace has no sessions")
	}
	if cfg.Concurrency < 0 {
		return nil, nil, fmt.Errorf("concurrency must be >= 0, got %d", cfg.Concurrency)
	}
	if cfg.TimeoutUs < 0 {
		return nil, nil, fmt.Errorf("timeout must be >= 0 µs, got %d", cfg.TimeoutUs)
	}
	if cfg.WarmupSessions < 0 || cfg.WarmupSessions >= len(t.Sessions) {
		return nil, nil, fmt.Errorf("warm-up sessions must be in [0, %d) so a session is measured, got %d", len(t.Sessions), cfg.WarmupSessions)
	}
	d := &MooncakeDriver{
		trace:    t,
		cfg:      cfg,
		sessions: make([]mooncakeSessionState, len(t.Sessions)),
		inFlight: make(map[string]int, len(t.Sessions)),
		stats:    MooncakeStats{Sessions: len(t.Sessions)},
	}
	if cfg.Concurrency > 0 {
		return d, d.admitPending(0), nil
	}
	arrival := func(i int) int64 {
		if p := t.Sessions[i].FirstArrivalMs; p != nil {
			return msToUs(*p)
		}
		return 0
	}
	initial := make([]*sim.Request, 0, len(t.Sessions))
	for _, i := range mooncakeSessionOrder(t, arrival) {
		initial = append(initial, d.send(i, arrival(i)))
	}
	return d, initial, nil
}

// Stats returns the session counts.
func (d *MooncakeDriver) Stats() MooncakeStats { return d.stats }

// OnComplete is the cluster's onRequestDone: a completed turn, or one the engine refused
// (State still queued) or timed out. Every outcome moves the session to its next turn.
func (d *MooncakeDriver) OnComplete(req *sim.Request, tick int64) []*sim.Request {
	return d.resolve(req, tick, req.State == sim.StateCompleted)
}

// OnUnserved is the cluster's unserved hook: a turn the cluster ended without serving. The
// session goes on to its next turn, as aisim's does after a rejected turn (driver.rs:3519).
func (d *MooncakeDriver) OnUnserved(req *sim.Request, tick int64) []*sim.Request {
	return d.resolve(req, tick, false)
}

// resolve is aisim's resolve_turn (driver.rs:3501): the in-flight turn ended at tick.
func (d *MooncakeDriver) resolve(req *sim.Request, tick int64, completed bool) []*sim.Request {
	if req == nil {
		return nil
	}
	// Keyed by request id, not session id: a P/D sub-request or a second notice of the
	// same request names no turn in flight, and a session id may be any string, "" included.
	i, ok := d.inFlight[req.ID]
	if !ok {
		return nil
	}
	delete(d.inFlight, req.ID)
	s := &d.sessions[i]
	if !completed {
		d.stats.UnservedTurns++
	}
	turns := d.trace.Sessions[i].Turns
	s.next++
	if s.next < len(turns) {
		if d.cfg.Delta && completed {
			// The completed turn's emitted output joins the history (driver.rs:3538).
			n := min(max(req.GeneratedTokens, 0), len(req.OutputTokens))
			s.history = append(s.history, req.OutputTokens[:n]...)
		}
		arrival := tick
		if !d.cfg.IgnoreDelays {
			arrival += msToUs(turns[s.next].DelayAfterPreviousMs)
		}
		return []*sim.Request{d.send(i, arrival)}
	}
	s.history = nil
	d.stats.Finished++
	if d.cfg.Concurrency > 0 {
		d.active--
		return d.admitPending(tick)
	}
	return nil
}

// admitPending is ConcurrencyState::activate_pending (driver.rs:490): admit sessions in file
// order until Concurrency are active, each sending its first turn at now.
func (d *MooncakeDriver) admitPending(now int64) []*sim.Request {
	var out []*sim.Request
	for d.active < d.cfg.Concurrency && d.nextPending < len(d.sessions) {
		i := d.nextPending
		d.nextPending++
		d.active++
		out = append(out, d.send(i, now))
	}
	return out
}

// send builds the request for session i's next turn, arriving at arrival.
func (d *MooncakeDriver) send(i int, arrival int64) *sim.Request {
	s := &d.sessions[i]
	turn := &d.trace.Sessions[i].Turns[s.next]
	if !s.started {
		s.started = true
		s.warmup = d.stats.Started < d.cfg.WarmupSessions
		if s.warmup {
			d.stats.WarmupSessions++
		}
		d.stats.Started++
	}
	var in []sim.TokenID
	if d.cfg.Delta {
		s.history = mooncakeExtendTokens(s.history, turn.InputLength, turn.HashIDs, d.trace.BlockSize)
		in = slices.Clone(s.history)
	} else {
		in = mooncakeExtendTokens(make([]sim.TokenID, 0, turn.InputLength), turn.InputLength, turn.HashIDs, d.trace.BlockSize)
	}
	id := fmt.Sprintf("mooncake_%d_%d", i, s.next)
	d.inFlight[id] = i
	req := &sim.Request{
		ID:           id,
		ArrivalTime:  arrival,
		InputTokens:  in,
		OutputTokens: mooncakeOutputTokens(turn, i, s.next),
		MaxOutputLen: turn.MaxOutputTokens,
		State:        sim.StateQueued,
		Streaming:    true,
		SessionID:    d.trace.Sessions[i].SessionID,
		RoundIndex:   s.next,
	}
	if s.warmup {
		req.Phase = sim.PhaseWarmup
	}
	if d.cfg.TimeoutUs > 0 {
		req.Deadline = arrival + d.cfg.TimeoutUs
	}
	return req
}

// mooncakeExtendTokens is aisim's extend_validated_trace_tokens (trace.rs:438): each hash
// id's interned value, repeated for one block, until input_length tokens are written; the
// last block is cut short, and hash ids past input_length are ignored. The loader has
// checked that the hash ids cover input_length.
func mooncakeExtendTokens(dst []sim.TokenID, inputLength int, hashIDs []uint32, blockSize int) []sim.TokenID {
	remaining := inputLength
	for _, h := range hashIDs {
		if remaining == 0 {
			break
		}
		n := min(remaining, blockSize)
		for range n {
			dst = append(dst, sim.TokenID(h))
		}
		remaining -= n
	}
	return dst
}

// mooncakeOutputSalt namespaces synthetic output ids.
const mooncakeOutputSalt = 0x6d6f6f6e63616b65 // "mooncake"

// mooncakeOutputTokens is the turn's output ids: the row's output_token_ids, or synthetic ids
// that differ for every (session, turn, position), as aisim's draws from one ChaCha stream do
// (mod.rs:64). Their values matter only to mooncake-delta, whose later prompts hold them.
func mooncakeOutputTokens(turn *MooncakeTurn, session, turnIdx int) []sim.TokenID {
	out := make([]sim.TokenID, turn.MaxOutputTokens)
	if turn.OutputTokenIDs != nil {
		for k, id := range turn.OutputTokenIDs {
			out[k] = sim.TokenID(id) // the loader refused ids past int32
		}
		return out
	}
	base := agxMix(agxMix(mooncakeOutputSalt, uint64(session)), uint64(turnIdx))
	for k := range out {
		out[k] = sim.TokenID(agxMix(base, uint64(k)) >> 33) // 31 bits: a non-negative int32
	}
	return out
}
