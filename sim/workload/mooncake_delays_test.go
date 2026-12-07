package workload

import (
	"testing"
)

// TestMooncake_IgnoreDelaysSendsNextTurnAtResolve: with IgnoreDelays a session's next turn
// arrives at the tick its previous turn resolved; without it, delay_after_previous later.
// driveAll resolves each request 1 ms (1000 us) after it arrives.
func TestMooncake_IgnoreDelaysSendsNextTurnAtResolve(t *testing.T) {
	cases := []struct {
		name   string
		ignore bool
		gapsUs []int64 // arrival of turn k+1 minus arrival of turn k
	}{
		{"delays kept", false, []int64{1000 + 5000, 1000 + 7000}},
		{"delays ignored", true, []int64{1000, 1000}},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			tr := readMooncake(t, 4,
				`{"session_id":"s0","output_length":1,"hash_ids":[1],"timestamp":0}`,
				`{"session_id":"s0","output_length":1,"hash_ids":[1,2],"delay":5}`,
				`{"session_id":"s0","output_length":1,"hash_ids":[1,2,3],"delay":7}`,
			)
			all, _ := driveAll(t, tr, MooncakeDriverConfig{Concurrency: 1, IgnoreDelays: c.ignore})
			if len(all) != 3 {
				t.Fatalf("sent %d requests, want 3", len(all))
			}
			for k, want := range c.gapsUs {
				if got := all[k+1].ArrivalTime - all[k].ArrivalTime; got != want {
					t.Errorf("turn %d arrives %d us after turn %d, want %d", k+1, got, k, want)
				}
			}
		})
	}
}
