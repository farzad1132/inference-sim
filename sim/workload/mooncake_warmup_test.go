package workload

import (
	"math/rand"
	"slices"
	"sort"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

// warmupTrace is four two-turn sessions whose timestamps run against file order: s3 starts
// first, then s1, s2 and s0.
func warmupTrace(t *testing.T) *MooncakeTrace {
	t.Helper()
	tr := readMooncake(t, 4,
		`{"session_id":"s0","output_length":1,"hash_ids":[1],"timestamp":30}`,
		`{"session_id":"s1","output_length":1,"hash_ids":[2],"timestamp":10}`,
		`{"session_id":"s2","output_length":1,"hash_ids":[3],"timestamp":20}`,
		`{"session_id":"s3","output_length":1,"hash_ids":[4],"timestamp":0}`,
		`{"session_id":"s0","output_length":1,"hash_ids":[1,5],"delay":1}`,
		`{"session_id":"s1","output_length":1,"hash_ids":[2,6],"delay":1}`,
		`{"session_id":"s2","output_length":1,"hash_ids":[3,7],"delay":1}`,
		`{"session_id":"s3","output_length":1,"hash_ids":[4,8],"delay":1}`,
	)
	tr.NormalizeSessionStarts()
	return tr
}

// driveAll runs the driver to the end, completing each request 1 ms after it arrives, in
// arrival order, and returns every request it sent.
func driveAll(t *testing.T, tr *MooncakeTrace, cfg MooncakeDriverConfig) ([]*sim.Request, MooncakeStats) {
	t.Helper()
	d, pending, err := NewMooncakeDriver(tr, cfg)
	if err != nil {
		t.Fatal(err)
	}
	var all []*sim.Request
	for len(pending) > 0 {
		sort.SliceStable(pending, func(a, b int) bool { return pending[a].ArrivalTime < pending[b].ArrivalTime })
		r := pending[0]
		pending = pending[1:]
		all = append(all, r)
		pending = append(pending, d.OnComplete(complete(r), r.ArrivalTime+1000)...)
	}
	return all, d.Stats()
}

// TestMooncake_WarmupTagsFirstSessionsToStart: --mooncake-warmup-sessions N tags every turn of
// the first N sessions to start, in the order first turns are sent under each load: timestamp
// order on trace timestamps, file order under drawn starts and under a concurrency load. Every
// other request is untagged, so it is measured.
func TestMooncake_WarmupTagsFirstSessionsToStart(t *testing.T) {
	drawn := func(tr *MooncakeTrace) {
		s, err := NewMooncakeArrivalSampler("constant", 10, 0)
		if err != nil {
			t.Fatal(err)
		}
		tr.DrawSessionStarts(s, rand.New(rand.NewSource(1)))
	}
	cases := []struct {
		name    string
		prepare func(*MooncakeTrace)
		cfg     MooncakeDriverConfig
		warmup  []string
	}{
		{"trace timestamps", nil, MooncakeDriverConfig{WarmupSessions: 2}, []string{"s1", "s3"}},
		{"drawn starts", drawn, MooncakeDriverConfig{WarmupSessions: 2}, []string{"s0", "s1"}},
		{"concurrency", nil, MooncakeDriverConfig{WarmupSessions: 2, Concurrency: 1}, []string{"s0", "s1"}},
		{"no warm-up", nil, MooncakeDriverConfig{}, nil},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tr := warmupTrace(t)
			if c.prepare != nil {
				c.prepare(tr)
			}
			all, st := driveAll(t, tr, c.cfg)
			if len(all) != 8 {
				t.Fatalf("sent %d requests, want 8", len(all))
			}
			turns := map[string]int{}
			for _, r := range all {
				want := sim.PhaseUnset
				if slices.Contains(c.warmup, r.SessionID) {
					want = sim.PhaseWarmup
					turns[r.SessionID]++
				}
				if r.Phase != want {
					t.Errorf("%s (session %s, turn %d): phase %q, want %q", r.ID, r.SessionID, r.RoundIndex, r.Phase, want)
				}
			}
			// Whole sessions: both turns of each warm-up session carry the tag.
			for _, s := range c.warmup {
				if turns[s] != 2 {
					t.Errorf("session %s: %d warm-up turns, want 2", s, turns[s])
				}
			}
			if st.WarmupSessions != len(c.warmup) {
				t.Errorf("stats count %d warm-up sessions, want %d", st.WarmupSessions, len(c.warmup))
			}
		})
	}
}

// TestMooncake_WarmupRefusals: a negative count, and one that leaves no session to measure,
// are refused.
func TestMooncake_WarmupRefusals(t *testing.T) {
	for _, n := range []int{-1, 4, 5} {
		if _, _, err := NewMooncakeDriver(warmupTrace(t), MooncakeDriverConfig{WarmupSessions: n}); err == nil {
			t.Errorf("WarmupSessions %d was accepted on a 4-session trace", n)
		}
	}
	if _, _, err := NewMooncakeDriver(warmupTrace(t), MooncakeDriverConfig{WarmupSessions: 3}); err != nil {
		t.Errorf("WarmupSessions 3 refused: %v", err)
	}
}

// TestMooncake_WarmupTieKeepsFileOrder: sessions that start at the same instant are counted
// in file order, so with N = 1 the first of two tied sessions in the file is the warm-up one,
// whatever their ids sort to.
func TestMooncake_WarmupTieKeepsFileOrder(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"z","output_length":1,"hash_ids":[1],"timestamp":5}`,
		`{"session_id":"a","output_length":1,"hash_ids":[2],"timestamp":5}`,
		`{"session_id":"m","output_length":1,"hash_ids":[3],"timestamp":9}`,
	)
	tr.NormalizeSessionStarts()
	all, _ := driveAll(t, tr, MooncakeDriverConfig{WarmupSessions: 1})
	for _, r := range all {
		if (r.Phase == sim.PhaseWarmup) != (r.SessionID == "z") {
			t.Errorf("session %s: phase %q; only z, first in the file, is warm-up", r.SessionID, r.Phase)
		}
	}
}
