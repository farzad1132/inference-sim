package workload

// Tests for random Mooncake session starts (aiperf's request-rate mode with
// --continuation-dispatch direct).

import (
	"math"
	"math/rand"
	"slices"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

func mooncakeArrivalStream(seed int64) *rand.Rand {
	return sim.NewStream(seed, sim.StreamName{Component: "workload/mooncake", Purpose: "session-starts"})
}

func mustMooncakeSampler(t *testing.T, process string, rate, smoothness float64) ArrivalSampler {
	t.Helper()
	s, err := NewMooncakeArrivalSampler(process, rate, smoothness)
	if err != nil {
		t.Fatalf("NewMooncakeArrivalSampler(%s): %v", process, err)
	}
	return s
}

func sessionStartsMs(tr *MooncakeTrace) []float64 {
	out := make([]float64, len(tr.Sessions))
	for i, s := range tr.Sessions {
		out[i] = *s.FirstArrivalMs
	}
	return out
}

// At a constant rate R session i starts at (i+1)/R, in file order whatever the trace's
// timestamps say, a session without a timestamp included; the driver sends the first turns
// in that order; a later turn is still sent its trace delay after the previous one completes.
func TestMooncakeArrival_ConstantStartsInFileOrderAndTurnsKeepDelays(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"late","output_length":1,"hash_ids":[1],"timestamp":90}`,
		`{"session_id":"early","output_length":1,"hash_ids":[1],"timestamp":10}`,
		`{"session_id":"early","output_length":1,"hash_ids":[2],"delay":5}`,
		`{"session_id":"none","output_length":1,"hash_ids":[1]}`,
	)
	tr.NormalizeSessionStarts()
	tr.DrawSessionStarts(mustMooncakeSampler(t, "constant", 4, 0), mooncakeArrivalStream(1))
	if got := sessionStartsMs(tr); !slices.Equal(got, []float64{250, 500, 750}) {
		t.Fatalf("starts %v ms, want 250 500 750", got)
	}
	d, initial, err := NewMooncakeDriver(tr, MooncakeDriverConfig{})
	if err != nil {
		t.Fatal(err)
	}
	var ids []string
	for _, r := range initial {
		ids = append(ids, r.SessionID)
	}
	if !slices.Equal(ids, []string{"late", "early", "none"}) || initial[1].ArrivalTime != 500_000 {
		t.Fatalf("initial %v, early at %d µs", ids, initial[1].ArrivalTime)
	}
	next := d.OnComplete(complete(initial[1]), 900_000)
	if len(next) != 1 || next[0].ArrivalTime != 905_000 {
		t.Fatalf("follow-up %+v, want one turn at completion + 5 ms", next)
	}
}

// The same seed draws the same starts; another seed draws others.
func TestMooncakeArrival_Deterministic(t *testing.T) {
	draw := func(seed int64) []float64 {
		tr := &MooncakeTrace{Sessions: make([]MooncakeSession, 50)}
		tr.DrawSessionStarts(mustMooncakeSampler(t, "poisson", 3, 0), mooncakeArrivalStream(seed))
		return sessionStartsMs(tr)
	}
	if a, b := draw(7), draw(7); !slices.Equal(a, b) {
		t.Fatal("the same seed drew different starts")
	}
	if slices.Equal(draw(7), draw(8)) {
		t.Fatal("two seeds drew the same starts")
	}
}

// The gaps between starts have mean 1/rate, and CV 1 (Poisson) or 1/sqrt(k) (Gamma of
// smoothness k), as aiperf's interval generators do; starts never go back in time.
func TestMooncakeArrival_GapStatistics(t *testing.T) {
	const rate, n = 10.0, 50_000
	for _, tc := range []struct {
		process    string
		smoothness float64
		wantCV     float64
	}{
		{"poisson", 0, 1},
		{"gamma", 1, 1},
		{"gamma", 0.25, 2},
		{"gamma", 4, 0.5},
	} {
		tr := &MooncakeTrace{Sessions: make([]MooncakeSession, n)}
		tr.DrawSessionStarts(mustMooncakeSampler(t, tc.process, rate, tc.smoothness), mooncakeArrivalStream(3))
		starts := sessionStartsMs(tr)
		var sum, sumSq, prev float64
		for _, s := range starts {
			g := s - prev
			if g <= 0 {
				t.Fatalf("%s k=%g: gap %g ms is not positive", tc.process, tc.smoothness, g)
			}
			sum += g
			sumSq += g * g
			prev = s
		}
		mean := sum / n
		cv := math.Sqrt(sumSq/n-mean*mean) / mean
		if want := 1000 / rate; math.Abs(mean-want)/want > 0.02 {
			t.Errorf("%s k=%g: mean gap %.2f ms, want %.2f ±2%%", tc.process, tc.smoothness, mean, want)
		}
		if math.Abs(cv-tc.wantCV)/tc.wantCV > 0.06 {
			t.Errorf("%s k=%g: gap CV %.3f, want %.3f ±6%%", tc.process, tc.smoothness, cv, tc.wantCV)
		}
	}
}

func TestMooncakeArrival_SamplerRefusals(t *testing.T) {
	for name, tc := range map[string]struct {
		process          string
		rate, smoothness float64
	}{
		"unknown process":       {"weibull", 1, 0},
		"zero rate":             {"poisson", 0, 0},
		"NaN rate":              {"constant", math.NaN(), 0},
		"infinite rate":         {"poisson", math.Inf(1), 0},
		"smoothness on poisson": {"poisson", 1, 2},
		"negative smoothness":   {"gamma", 1, -1},
		"gamma without shape":   {"gamma", 1, 0},
		"rate below 1e-6/s":     {"poisson", 1e-7, 0},
		"rate above 1e6/s":      {"constant", 2e6, 0},
	} {
		if _, err := NewMooncakeArrivalSampler(tc.process, tc.rate, tc.smoothness); err == nil {
			t.Errorf("%s: accepted", name)
		}
	}
}

// --mooncake-speedup divides the trace delays; drawn session starts replace the scaled
// timestamps, so the speedup does not touch them.
func TestMooncakeArrival_SpeedupScalesDelaysNotDrawnStarts(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"a","output_length":1,"hash_ids":[1],"timestamp":1000}`,
		`{"session_id":"a","output_length":1,"hash_ids":[2],"delay":40}`,
	)
	tr.NormalizeSessionStarts()
	if err := tr.SpeedUp(4); err != nil {
		t.Fatal(err)
	}
	tr.DrawSessionStarts(mustMooncakeSampler(t, "constant", 2, 0), mooncakeArrivalStream(1))
	if got := *tr.Sessions[0].FirstArrivalMs; got != 500 {
		t.Errorf("start %g ms, want 500", got)
	}
	if got := tr.Sessions[0].Turns[1].DelayAfterPreviousMs; got != 10 {
		t.Errorf("delay %g ms, want 40/4 = 10", got)
	}
}
