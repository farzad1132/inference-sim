package workload

import (
	"github.com/inference-sim/inference-sim/substrate/contracts/spec/trace"
	"math"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"
)

func chatbot() *Shape {
	return &Shape{Name: "chatbot",
		Prompt: Distribution{Mean: 256, StdDev: 100, Min: 2, Max: 800},
		Output: Distribution{Mean: 256, StdDev: 100, Min: 1, Max: 1024}}
}

// agentic is the long-context shape the published report corpus exercises: a
// request carrying tens of thousands of input tokens against a few hundred output.
func agentic() *Shape {
	return &Shape{Name: "agentic", PrefixTokens: 4096,
		Prompt: Distribution{Mean: 52393, Min: 8000, Max: 262144},
		Output: Distribution{Mean: 486, Min: 1, Max: 2048}}
}

func TestValidShapesPass(t *testing.T) {
	for _, s := range []*Shape{chatbot(), agentic()} {
		if p := s.Validate(); !p.OK() {
			t.Fatalf("%s rejected:\n%s", s.Name, p.Error())
		}
	}
}

func TestRejects(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*Shape)
	}{
		{"no name", func(s *Shape) { s.Name = "" }},
		{"negative prefix", func(s *Shape) { s.PrefixTokens = -1 }},
		{"prefix longer than the prompt", func(s *Shape) { s.PrefixTokens = 9999 }},
		{"zero prompt mean", func(s *Shape) { s.Prompt.Mean = 0 }},
		{"zero output mean", func(s *Shape) { s.Output.Mean = 0 }},
		{"min above max", func(s *Shape) { s.Prompt.Min = 900; s.Prompt.Max = 800 }},
		{"mean above max", func(s *Shape) { s.Prompt.Max = 10 }},
		{"mean below min", func(s *Shape) { s.Prompt.Min = 9000 }},
		{"negative stdev", func(s *Shape) { s.Prompt.StdDev = -1 }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			s := chatbot()
			tc.mutate(s)
			if p := s.Validate(); p.OK() {
				t.Fatal("expected rejection, got none")
			}
		})
	}
}

func seed(v int64) *int64 { return &v }

// traceRef is a well-formed concrete-arm reference: a data path, integrity and provenance
// fields, and the small header metadata including a server block and one SLO class.
func traceRef() *TraceRef {
	return &TraceRef{
		Data:   "traces/agentic-run.csv",
		SHA256: strRepeat("a", 64),
		Rows:   1048576,
		Header: trace.Header{
			Version: trace.Version, TimeUnit: "microseconds", Mode: trace.ModeConverted, WorkloadSeed: seed(0),
			GoodputSLOTargets: map[string]SLODimTargets{
				"critical": {TTFTMs: 500, ITLMs: 50, E2EMs: 30000}},
		},
	}
}

func TestValidBindingsPass(t *testing.T) {
	cases := map[string]*Binding{
		"shape arm": {Shape: "chatbot"},
		"trace arm": {Trace: traceRef()},
		"minimal trace: path + required header only": {Trace: &TraceRef{
			Data:   "t.csv",
			Header: trace.Header{Version: trace.Version, TimeUnit: "us", Mode: trace.ModeGenerated}}},
	}
	for name, b := range cases {
		t.Run(name, func(t *testing.T) {
			if p := b.Validate(); !p.OK() {
				t.Fatalf("valid binding rejected:\n%s", p.Error())
			}
		})
	}
}

// TestBindingIsExactlyOneArm is the sum-type law: a present binding chooses a shape or a
// trace, never both and never neither. A scenario with no traffic omits the binding
// entirely, so neither-arm is an error here rather than a silent "no traffic".
func TestBindingIsExactlyOneArm(t *testing.T) {
	cases := map[string]*Binding{
		"both arms set":   {Shape: "chatbot", Trace: traceRef()},
		"neither arm set": {},
	}
	for name, b := range cases {
		t.Run(name, func(t *testing.T) {
			if p := b.Validate(); p.OK() {
				t.Fatal("expected rejection, got none")
			}
		})
	}
}

func TestTraceRefRejects(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*TraceRef)
	}{
		{"no data path", func(tr *TraceRef) { tr.Data = "" }},
		{"short sha256", func(tr *TraceRef) { tr.SHA256 = "abc" }},
		{"non-hex sha256", func(tr *TraceRef) { tr.SHA256 = strRepeat("g", 64) }},
		{"negative rows", func(tr *TraceRef) { tr.Rows = -1 }},
		{"token blocks without a path", func(tr *TraceRef) {
			tr.TokenBlocks = &TokenBlocks{SHA256: strRepeat("a", 64)}
		}},
		{"token blocks without a digest", func(tr *TraceRef) {
			tr.TokenBlocks = &TokenBlocks{Path: "blocks.jsonl.zst"}
		}},
		{"token blocks with an uppercase digest", func(tr *TraceRef) {
			tr.TokenBlocks = &TokenBlocks{Path: "blocks.jsonl.zst", SHA256: strRepeat("A", 64)}
		}},
		{"older trace version", func(tr *TraceRef) { tr.Header.Version = 3 }},
		{"no time unit", func(tr *TraceRef) { tr.Header.TimeUnit = "" }},
		{"unknown time unit", func(tr *TraceRef) { tr.Header.TimeUnit = "fortnights" }},
		{"no mode", func(tr *TraceRef) { tr.Header.Mode = "" }},
		{"unknown mode", func(tr *TraceRef) { tr.Header.Mode = "simulated" }},
		{"mode real, which observe wrote", func(tr *TraceRef) { tr.Header.Mode = "real" }},
		{"empty slo class key", func(tr *TraceRef) {
			tr.Header.GoodputSLOTargets = map[string]SLODimTargets{"": {TTFTMs: 1}}
		}},
		{"slo class with no target", func(tr *TraceRef) {
			tr.Header.GoodputSLOTargets = map[string]SLODimTargets{"critical": {}}
		}},
		{"negative slo target", func(tr *TraceRef) {
			tr.Header.GoodputSLOTargets = map[string]SLODimTargets{"critical": {TTFTMs: -1}}
		}},
		{"non-finite slo target", func(tr *TraceRef) {
			tr.Header.GoodputSLOTargets = map[string]SLODimTargets{"critical": {TTFTMs: math.Inf(1)}}
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tr := traceRef()
			tc.mutate(tr)
			if p := (&Binding{Trace: tr}).Validate(); p.OK() {
				t.Fatal("expected rejection, got none")
			}
		})
	}
}

// strRepeat avoids importing strings for one call; the sha256 fixtures need a 64-char
// string and nothing else from it.
func strRepeat(s string, n int) string {
	out := make([]byte, 0, len(s)*n)
	for i := 0; i < n; i++ {
		out = append(out, s...)
	}
	return string(out)
}

func TestTraceRefWithTokenBlocksPasses(t *testing.T) {
	tr := traceRef()
	tr.TokenBlocks = &TokenBlocks{Path: "blocks.jsonl.zst", SHA256: strRepeat("a", 64)}
	if p := (&Binding{Trace: tr}).Validate(); !p.OK() {
		t.Fatalf("a trace with a block-hash sidecar was rejected:\n%s", p.Error())
	}
}

func mooncakeRef() *MooncakeRef {
	return &MooncakeRef{Data: "traces/sessions.jsonl", SHA256: strRepeat("a", 64), Rows: 8000,
		Format: MooncakeFull, BlockSize: 64, Speedup: 1}
}

func TestMooncakeBindingPasses(t *testing.T) {
	for name, m := range map[string]*MooncakeRef{
		"open loop":              mooncakeRef(),
		"delta":                  {Data: "t.jsonl", Format: MooncakeDelta, BlockSize: 512, Speedup: 2.5},
		"concurrency":            {Data: "t.jsonl", Format: MooncakeFull, BlockSize: 512, Speedup: 2, Concurrency: 4},
		"poisson":                {Data: "t.jsonl", Format: MooncakeFull, BlockSize: 512, Speedup: 1, Arrival: &MooncakeArrival{Process: MooncakePoisson, Rate: 2}},
		"gamma":                  {Data: "t.jsonl", Format: MooncakeFull, BlockSize: 512, Speedup: 1, Arrival: &MooncakeArrival{Process: MooncakeGamma, Rate: 2, Smoothness: 0.5}},
		"constant":               {Data: "t.jsonl", Format: MooncakeFull, BlockSize: 512, Speedup: 1, Arrival: &MooncakeArrival{Process: MooncakeConstant, Rate: 0.1}},
		"warm-up":                {Data: "t.jsonl", Format: MooncakeFull, BlockSize: 512, Speedup: 1, Concurrency: 4, WarmupSessions: 8},
		"no delays, concurrency": {Data: "t.jsonl", Format: MooncakeFull, BlockSize: 512, Speedup: 1, Concurrency: 4, IgnoreTraceDelays: true},
		"no delays, drawn":       {Data: "t.jsonl", Format: MooncakeFull, BlockSize: 512, Speedup: 1, Arrival: &MooncakeArrival{Process: MooncakePoisson, Rate: 2}, IgnoreTraceDelays: true},
	} {
		t.Run(name, func(t *testing.T) {
			if p := (&Binding{Mooncake: m}).Validate(); !p.OK() {
				t.Fatalf("valid binding rejected:\n%s", p.Error())
			}
		})
	}
	if p := (&Binding{Shape: "chatbot", Mooncake: mooncakeRef()}).Validate(); p.OK() {
		t.Error("a shape and a mooncake trace together were accepted")
	}
}

func TestMooncakeRefRejects(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*MooncakeRef)
	}{
		{"no data path", func(m *MooncakeRef) { m.Data = "" }},
		{"bad sha256", func(m *MooncakeRef) { m.SHA256 = "abc" }},
		{"negative rows", func(m *MooncakeRef) { m.Rows = -1 }},
		{"no format", func(m *MooncakeRef) { m.Format = "" }},
		{"unknown format", func(m *MooncakeRef) { m.Format = "mooncake-v2" }},
		{"zero block size", func(m *MooncakeRef) { m.BlockSize = 0 }},
		{"zero speedup", func(m *MooncakeRef) { m.Speedup = 0 }},
		{"negative speedup", func(m *MooncakeRef) { m.Speedup = -1 }},
		{"non-finite speedup", func(m *MooncakeRef) { m.Speedup = math.Inf(1) }},
		{"negative concurrency", func(m *MooncakeRef) { m.Concurrency = -1 }},
		{"arrival with concurrency", func(m *MooncakeRef) {
			m.Concurrency = 2
			m.Arrival = &MooncakeArrival{Process: MooncakePoisson, Rate: 1}
		}},
		{"unknown arrival process", func(m *MooncakeRef) { m.Arrival = &MooncakeArrival{Process: "weibull", Rate: 1} }},
		{"no arrival process", func(m *MooncakeRef) { m.Arrival = &MooncakeArrival{Rate: 1} }},
		{"zero arrival rate", func(m *MooncakeRef) { m.Arrival = &MooncakeArrival{Process: MooncakePoisson} }},
		{"non-finite arrival rate", func(m *MooncakeRef) { m.Arrival = &MooncakeArrival{Process: MooncakePoisson, Rate: math.NaN()} }},
		{"gamma without smoothness", func(m *MooncakeRef) { m.Arrival = &MooncakeArrival{Process: MooncakeGamma, Rate: 1} }},
		{"non-finite smoothness", func(m *MooncakeRef) {
			m.Arrival = &MooncakeArrival{Process: MooncakeGamma, Rate: 1, Smoothness: math.Inf(1)}
		}},
		{"smoothness on poisson", func(m *MooncakeRef) {
			m.Arrival = &MooncakeArrival{Process: MooncakePoisson, Rate: 1, Smoothness: 2}
		}},
		{"negative warm-up sessions", func(m *MooncakeRef) { m.WarmupSessions = -1 }},
		{"no delays on trace timestamps", func(m *MooncakeRef) { m.IgnoreTraceDelays = true }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := mooncakeRef()
			tc.mutate(m)
			if p := m.Validate(); p.OK() {
				t.Fatal("expected rejection, got none")
			}
		})
	}
}

// A trace-timestamp replay records no arrival key, so its Results keep their bytes; a drawn
// one round-trips.
func TestMooncakeArrivalYAML(t *testing.T) {
	out, err := yaml.Marshal(mooncakeRef())
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(out), "arrival") || strings.Contains(string(out), "warmup") || strings.Contains(string(out), "ignore_trace_delays") {
		t.Fatalf("a nil arrival, a zero warm-up count or a false ignore_trace_delays was written:\n%s", out)
	}
	m := mooncakeRef()
	m.Arrival = &MooncakeArrival{Process: MooncakeGamma, Rate: 2.5, Smoothness: 0.5}
	if out, err = yaml.Marshal(m); err != nil {
		t.Fatal(err)
	}
	var back MooncakeRef
	if err := yaml.Unmarshal(out, &back); err != nil {
		t.Fatal(err)
	}
	if back.Arrival == nil || *back.Arrival != *m.Arrival {
		t.Fatalf("arrival round-tripped to %+v from:\n%s", back.Arrival, out)
	}
}
