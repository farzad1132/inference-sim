package workload

// Tests for the Mooncake loader and driver. Each names the aisim test it ports (aisim
// 7f1309071, crates/core/src/replay/loadgen/tests.rs and driver.rs).

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/inference-sim/inference-sim/sim"
)

func readMooncake(t *testing.T, blockSize int, lines ...string) *MooncakeTrace {
	t.Helper()
	tr, err := ReadMooncakeTrace(strings.NewReader(strings.Join(lines, "\n")+"\n"), "trace.jsonl", blockSize)
	if err != nil {
		t.Fatalf("ReadMooncakeTrace: %v", err)
	}
	return tr
}

// Ports tests.rs:80 (fields parse and hash ids intern) and tests.rs:102 (identity above u32).
func TestMooncake_ParsesAndInternsGlobally(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"a","input_tokens":6,"output_tokens":3,"hash_ids":[7,8],"created_time":10.5}`,
		`{"session_id":"b","input_length":8,"output_length":1,"hash_ids":[8,18446744073709551615,4294967303],"timestamp":12}`,
		`{"session_id":"a","input_length":4,"output_length":2,"hash_ids":[4294967303],"delay_ms":5,"unknown_key":true}`,
	)
	if tr.Rows != 3 || len(tr.Sessions) != 2 || tr.UniqueHashIDs != 4 {
		t.Fatalf("rows %d sessions %d unique %d", tr.Rows, len(tr.Sessions), tr.UniqueHashIDs)
	}
	a, b := tr.Sessions[0], tr.Sessions[1]
	if !slices.Equal(a.Turns[0].HashIDs, []uint32{0, 1}) || !slices.Equal(b.Turns[0].HashIDs, []uint32{1, 2, 3}) ||
		!slices.Equal(a.Turns[1].HashIDs, []uint32{3}) {
		t.Errorf("interned ids %v %v %v", a.Turns[0].HashIDs, b.Turns[0].HashIDs, a.Turns[1].HashIDs)
	}
	if a.Turns[0].InputLength != 6 || a.Turns[0].MaxOutputTokens != 3 || *a.FirstArrivalMs != 10.5 || a.Turns[1].DelayAfterPreviousMs != 5 {
		t.Errorf("aliases not read: %+v", a)
	}
	if a.Turns[1].Line != 3 {
		t.Errorf("line %d, want 3", a.Turns[1].Line)
	}
}

// Ports tests.rs:300 (input_length defaults to capacity) and tests.rs:266 (session grouping,
// synthetic session ids, explicit delay; a timestamp infers the delay).
func TestMooncake_Defaults(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"output_length":1,"hash_ids":[1,2,3]}`,
		``,
		`{"session_id":"s","output_length":1,"hash_ids":[1],"timestamp":100}`,
		`{"session_id":"s","output_length":1,"hash_ids":[1],"timestamp":130}`,
		`{"session_id":"s","output_length":1,"hash_ids":[1],"timestamp":200,"delay":7}`,
		`{"session_id":"s","output_length":1,"hash_ids":[1]}`,
	)
	s0 := tr.Sessions[0]
	if s0.SessionID != "request_1" || !s0.Turns[0].SyntheticSessionID || s0.Turns[0].InputLength != 12 {
		t.Errorf("synthetic session %+v", s0)
	}
	got := []float64{}
	for _, tn := range tr.Sessions[1].Turns {
		got = append(got, tn.DelayAfterPreviousMs)
	}
	// 130-100 inferred; an explicit delay wins over a timestamp; no delay and no timestamp is 0.
	if !slices.Equal(got, []float64{0, 30, 7, 0}) {
		t.Errorf("delays %v", got)
	}
}

// Ports the refusals of MooncakeTraceBuilder::push and Trace::from_mooncake, plus BLIS's.
func TestMooncake_Refusals(t *testing.T) {
	cases := map[string]struct {
		blockSize int
		lines     []string
		want      string
	}{
		"block size":          {0, []string{`{}`}, "trace_block_size must be greater than 0"},
		"missing hash_ids":    {4, []string{`{"output_length":1}`}, "trace line 1 is missing hash_ids"},
		"null hash_ids":       {4, []string{`{"output_length":1,"hash_ids":null}`}, "trace line 1 is missing hash_ids"},
		"missing output":      {4, []string{`{"hash_ids":[1]}`}, "trace line 1 is missing output_length"},
		"over capacity":       {4, []string{`{"input_length":9,"output_length":1,"hash_ids":[1,2]}`}, "trace line 1 input_length 9 exceeds hash_ids capacity 8"},
		"output ids length":   {4, []string{`{"output_length":2,"output_token_ids":[1],"hash_ids":[1]}`}, "output_length 2 does not match output_token_ids length 1"},
		"output id past i32":  {4, []string{`{"output_length":1,"output_token_ids":[4294967295],"hash_ids":[1]}`}, "does not fit a token id"},
		"first-turn delay":    {4, []string{`{"session_id":"s","output_length":1,"hash_ids":[1],"delay":3}`}, "trace line 1 sets delay on the first turn of session s"},
		"uninferable delay":   {4, []string{`{"session_id":"s","output_length":1,"hash_ids":[1]}`, `{"session_id":"s","output_length":1,"hash_ids":[1],"timestamp":5}`}, "trace line 2 for session s cannot infer delay without a previous timestamp"},
		"negative delay":      {4, []string{`{"session_id":"s","output_length":1,"hash_ids":[1]}`, `{"session_id":"s","output_length":1,"hash_ids":[1],"delay":-1}`}, "trace line 2 has invalid delay -1"},
		"time goes back":      {4, []string{`{"session_id":"s","output_length":1,"hash_ids":[1],"timestamp":9}`, `{"session_id":"s","output_length":1,"hash_ids":[1],"timestamp":4}`}, "trace line 2 has invalid delay -5"},
		"bad json":            {4, []string{`{"output_length":`}, "failed to parse line 1 from trace.jsonl as JSON"},
		"negative length":     {4, []string{`{"input_length":-1,"output_length":1,"hash_ids":[1]}`}, "failed to parse line 1"},
		"alias twice":         {4, []string{`{"input_length":1,"input_tokens":1,"output_length":1,"hash_ids":[1]}`}, "duplicate field `input_length`"},
		"empty":               {4, []string{``, `  `}, "trace file trace.jsonl did not contain any requests"},
		"priority":            {4, []string{`{"output_length":1,"hash_ids":[1],"priority":2}`}, "trace line 1 sets priority 2"},
		"strict priority":     {4, []string{`{"output_length":1,"hash_ids":[1],"strict_priority":1}`}, "trace line 1 sets strict_priority 1"},
		"policy class":        {4, []string{`{"output_length":1,"hash_ids":[1],"policy_class":"gold"}`}, `trace line 1 sets policy_class "gold"`},
		"case-sensitive keys": {4, []string{`{"Output_Length":1,"hash_ids":[1]}`}, "trace line 1 is missing output_length"},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			_, err := ReadMooncakeTrace(strings.NewReader(strings.Join(tc.lines, "\n")), "trace.jsonl", tc.blockSize)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("err = %v, want it to contain %q", err, tc.want)
			}
		})
	}
	// The default values of the refused fields are accepted.
	readMooncake(t, 4, `{"output_length":1,"hash_ids":[1],"priority":0,"strict_priority":0,"policy_class":""}`)
}

// Ports tests.rs:857 (tokens repeat per block) and tests.rs:54 (the last block is cut short
// and hash ids past input_length are ignored).
func TestMooncake_TokensRepeatPerBlock(t *testing.T) {
	if got := mooncakeExtendTokens(nil, 6, []uint32{1, 2}, 4); !slices.Equal(got, []sim.TokenID{1, 1, 1, 1, 2, 2}) {
		t.Errorf("got %v", got)
	}
	if got := mooncakeExtendTokens(nil, 3, []uint32{5, 6, 7}, 2); !slices.Equal(got, []sim.TokenID{5, 5, 6}) {
		t.Errorf("got %v", got)
	}
	if got := mooncakeExtendTokens(nil, 0, []uint32{5}, 2); len(got) != 0 {
		t.Errorf("got %v", got)
	}
}

// Ports normalize_session_starts and speed_up_timing (trace.rs:1026, :1044).
func TestMooncake_NormalizeAndSpeedUp(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"a","output_length":1,"hash_ids":[1],"timestamp":1000}`,
		`{"session_id":"b","output_length":1,"hash_ids":[1],"timestamp":1600}`,
		`{"session_id":"b","output_length":1,"hash_ids":[1],"delay":30}`,
	)
	tr.NormalizeSessionStarts()
	if err := tr.SpeedUp(2); err != nil {
		t.Fatal(err)
	}
	if *tr.Sessions[0].FirstArrivalMs != 0 || *tr.Sessions[1].FirstArrivalMs != 300 || tr.Sessions[1].Turns[1].DelayAfterPreviousMs != 15 {
		t.Errorf("got %v %v %v", *tr.Sessions[0].FirstArrivalMs, *tr.Sessions[1].FirstArrivalMs, tr.Sessions[1].Turns[1].DelayAfterPreviousMs)
	}
	for _, r := range []float64{0, -1, math.Inf(1), math.NaN()} {
		if err := tr.SpeedUp(r); err == nil {
			t.Errorf("speedup %v accepted", r)
		}
	}
	// A session with no timestamp counts as 0 for the minimum and keeps none.
	tr = readMooncake(t, 4,
		`{"session_id":"a","output_length":1,"hash_ids":[1]}`,
		`{"session_id":"b","output_length":1,"hash_ids":[1],"timestamp":50}`,
	)
	tr.NormalizeSessionStarts()
	if tr.Sessions[0].FirstArrivalMs != nil || *tr.Sessions[1].FirstArrivalMs != 50 {
		t.Errorf("got %v %v", tr.Sessions[0].FirstArrivalMs, *tr.Sessions[1].FirstArrivalMs)
	}
}

func complete(req *sim.Request) *sim.Request {
	req.State = sim.StateCompleted
	req.GeneratedTokens = len(req.OutputTokens)
	return req
}

// Ports tests.rs:1588: turns are ready at their timestamps, 10 and 12 ms, and a completion at
// 20 ms with a 5 ms delay makes the next turn ready at 25 ms. A session holds one turn at a
// time, and initial requests are ordered by arrival, ties in file order.
func TestMooncake_DriverTraceTiming(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"late","output_length":1,"hash_ids":[1],"timestamp":12}`,
		`{"session_id":"early","output_length":1,"hash_ids":[1],"timestamp":10}`,
		`{"session_id":"early","output_length":1,"hash_ids":[2],"delay":5}`,
		`{"session_id":"tie","output_length":1,"hash_ids":[1],"timestamp":12}`,
	)
	tr.NormalizeSessionStarts()
	d, initial, err := NewMooncakeDriver(tr, MooncakeDriverConfig{})
	if err != nil {
		t.Fatal(err)
	}
	var got []string
	for _, r := range initial {
		got = append(got, r.SessionID)
	}
	if !slices.Equal(got, []string{"early", "late", "tie"}) || initial[0].ArrivalTime != 0 || initial[1].ArrivalTime != 2000 {
		t.Fatalf("initial %v, arrivals %d %d", got, initial[0].ArrivalTime, initial[1].ArrivalTime)
	}
	next := d.OnComplete(complete(initial[0]), 10_000)
	if len(next) != 1 || next[0].ArrivalTime != 15_000 || next[0].RoundIndex != 1 || next[0].ID != "mooncake_1_1" {
		t.Fatalf("follow-up %+v", next)
	}
	if d.OnComplete(initial[0], 11_000) != nil {
		t.Error("a duplicate completion sent a turn")
	}
	if out := d.OnComplete(complete(next[0]), 20_000); out != nil {
		t.Errorf("last turn sent %v", out)
	}
	if st := d.Stats(); st.Started != 3 || st.Finished != 1 {
		t.Errorf("stats %+v", st)
	}
}

// An unserved turn moves the session on, as aisim's rejected turn does (driver.rs:3519),
// and is counted.
func TestMooncake_UnservedTurnContinues(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"s","output_length":1,"hash_ids":[1]}`,
		`{"session_id":"s","output_length":1,"hash_ids":[1],"delay":2}`,
	)
	d, initial, _ := NewMooncakeDriver(tr, MooncakeDriverConfig{TimeoutUs: 7})
	if initial[0].Deadline != 7 {
		t.Errorf("deadline %d", initial[0].Deadline)
	}
	next := d.OnUnserved(initial[0], 100)
	if len(next) != 1 || next[0].ArrivalTime != 2100 || next[0].Deadline != 2107 || d.Stats().UnservedTurns != 1 {
		t.Fatalf("follow-up %+v stats %+v", next, d.Stats())
	}
}

// Ports driver.rs:4308 and :4370: a concurrency load runs N sessions at a time in file order,
// timestamps ignored, and a finished session's slot goes to the next pending one at once.
func TestMooncake_DriverConcurrency(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"a","output_length":1,"hash_ids":[1],"timestamp":500}`,
		`{"session_id":"b","output_length":1,"hash_ids":[1]}`,
		`{"session_id":"b","output_length":1,"hash_ids":[1],"delay":1}`,
		`{"session_id":"c","output_length":1,"hash_ids":[1]}`,
	)
	d, initial, _ := NewMooncakeDriver(tr, MooncakeDriverConfig{Concurrency: 2})
	if len(initial) != 2 || initial[0].SessionID != "a" || initial[1].SessionID != "b" || initial[0].ArrivalTime != 0 {
		t.Fatalf("initial %+v", initial)
	}
	if out := d.OnComplete(complete(initial[1]), 50); len(out) != 1 || out[0].SessionID != "b" || out[0].ArrivalTime != 1050 {
		t.Fatalf("b's next turn %+v", out)
	}
	if out := d.OnComplete(complete(initial[0]), 60); len(out) != 1 || out[0].SessionID != "c" || out[0].ArrivalTime != 60 {
		t.Fatalf("slot refill %+v", out)
	}
}

// Ports driver.rs:4552+: under mooncake-delta a turn's prompt is the session's earlier
// prompts and completed, emitted outputs, then its own blocks; an unserved turn adds no output.
func TestMooncake_DeltaAccumulates(t *testing.T) {
	tr := readMooncake(t, 2,
		`{"session_id":"s","input_length":3,"output_length":2,"output_token_ids":[90,91],"hash_ids":[1,2]}`,
		`{"session_id":"s","input_length":2,"output_length":2,"hash_ids":[3]}`,
		`{"session_id":"s","input_length":1,"output_length":1,"hash_ids":[4]}`,
	)
	d, initial, _ := NewMooncakeDriver(tr, MooncakeDriverConfig{Delta: true})
	r0 := initial[0]
	if !slices.Equal(r0.InputTokens, []sim.TokenID{0, 0, 1}) || !slices.Equal(r0.OutputTokens, []sim.TokenID{90, 91}) {
		t.Fatalf("turn 0 %v %v", r0.InputTokens, r0.OutputTokens)
	}
	r0.State, r0.GeneratedTokens = sim.StateCompleted, 1 // stopped after one token
	r1 := d.OnComplete(r0, 10)[0]
	if !slices.Equal(r1.InputTokens, []sim.TokenID{0, 0, 1, 90, 2, 2}) {
		t.Fatalf("turn 1 prompt %v", r1.InputTokens)
	}
	r1.GeneratedTokens = 2 // an evicted turn may have emitted tokens; they are not kept
	r2 := d.OnUnserved(r1, 20)[0]
	if !slices.Equal(r2.InputTokens, []sim.TokenID{0, 0, 1, 90, 2, 2, 3}) {
		t.Fatalf("turn 2 prompt %v", r2.InputTokens)
	}
}

// Two rows sharing a hash-id prefix get the same tokens exactly as far as their blocks
// match: requests share what their hash ids name, across sessions, and nothing more.
func TestMooncake_SharedPrefixIsTheHashPrefix(t *testing.T) {
	tr := readMooncake(t, 4,
		`{"session_id":"a","output_length":1,"hash_ids":[10,11,12]}`,
		`{"session_id":"b","output_length":1,"hash_ids":[10,11,13]}`,
	)
	_, initial, _ := NewMooncakeDriver(tr, MooncakeDriverConfig{})
	a, b := initial[0].InputTokens, initial[1].InputTokens
	common := 0
	for common < len(a) && a[common] == b[common] {
		common++
	}
	if common != 8 || len(a) != 12 || len(b) != 12 {
		t.Fatalf("common prefix %d tokens of %d/%d, want 8", common, len(a), len(b))
	}
	// Synthetic outputs differ across turns and are non-negative token ids.
	o := initial[0].OutputTokens[0]
	if o < 0 || o == initial[1].OutputTokens[0] {
		t.Errorf("synthetic outputs %d %d", o, initial[1].OutputTokens[0])
	}
}
