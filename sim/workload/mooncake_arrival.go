package workload

// Random session starts for a Mooncake replay: aiperf's request-rate mode with
// --continuation-dispatch direct (aiperf timing/intervals.py, timing/strategies/request_rate.py).
// The process draws only when each session starts; a session's later turns keep their trace
// delays, counted from the previous turn's completion, so no turn waits for a rate tick.

import (
	"fmt"
	"math"
	"math/rand"
)

// The rates a drawn session start supports. Above MooncakeMaxArrivalRate the mean gap is under
// the clock's 1 µs tick, so the samplers' 1 µs floor would run slower than the rate recorded;
// below MooncakeMinArrivalRate (a mean gap of about 11.6 days) the µs sums risk overflow.
const (
	MooncakeMinArrivalRate = 1e-6
	MooncakeMaxArrivalRate = 1e6
)

// NewMooncakeArrivalSampler returns the sampler of the gaps between session starts:
// "poisson" (exponential, mean 1/rate), "gamma" (shape smoothness, mean 1/rate: aiperf's
// GammaIntervalGenerator) or "constant" (every gap 1/rate). ratePerSec is session starts per
// second, within [MooncakeMinArrivalRate, MooncakeMaxArrivalRate]; smoothness is gamma's
// shape and must be 0 for the other processes.
func NewMooncakeArrivalSampler(process string, ratePerSec, smoothness float64) (ArrivalSampler, error) {
	if math.IsNaN(ratePerSec) || ratePerSec < MooncakeMinArrivalRate || ratePerSec > MooncakeMaxArrivalRate {
		return nil, fmt.Errorf("rate must be between %g and %g sessions per second, got %v", MooncakeMinArrivalRate, MooncakeMaxArrivalRate, ratePerSec)
	}
	perUs := ratePerSec / 1e6
	switch process {
	case "poisson":
		if smoothness != 0 {
			return nil, fmt.Errorf("smoothness applies to gamma only")
		}
		return &PoissonSampler{rateMicros: perUs}, nil
	case "constant":
		if smoothness != 0 {
			return nil, fmt.Errorf("smoothness applies to gamma only")
		}
		return &ConstantArrivalSampler{iatMicros: max(int64(math.Round(1/perUs)), 1)}, nil
	case "gamma":
		if math.IsNaN(smoothness) || math.IsInf(smoothness, 0) || smoothness <= 0 {
			return nil, fmt.Errorf("smoothness must be a finite positive number, got %v", smoothness)
		}
		// aiperf: shape = smoothness, scale = 1/(rate*smoothness), so the mean stays 1/rate.
		return &GammaSampler{shape: smoothness, scale: 1 / (perUs * smoothness)}, nil
	default:
		return nil, fmt.Errorf("unknown arrival process %q: want poisson, gamma or constant", process)
	}
}

// DrawSessionStarts replaces every session's first arrival with a start drawn from s, in file
// order: session 0 starts one gap after time zero and session i one gap after session i-1,
// as aiperf's sequential trace sampler pairs sessions with rate intervals. Every session gets
// a start, including one whose first row had no timestamp. Each session is sent once: unlike
// aiperf's sampler, the trace does not wrap around when it runs out.
func (t *MooncakeTrace) DrawSessionStarts(s ArrivalSampler, rng *rand.Rand) {
	var atUs int64
	for i := range t.Sessions {
		atUs += s.SampleIAT(rng)
		ms := float64(atUs) / 1000
		t.Sessions[i].FirstArrivalMs = &ms
	}
}
