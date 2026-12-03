package workload

// The Mooncake trace loader: a port of aisim's Mooncake replay loader at aisim commit
// 7f1309071 (crates/core/src/replay/loadgen). Each Go function names the Rust one it mirrors;
// the checks, their order and their error text are aisim's, with two additions BLIS needs:
// a row that sets priority, strict_priority or policy_class is refused (BLIS has no
// per-request equivalent), and interned ids are bounded by sim.TokenID (int32), not u32.

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
)

// MooncakeDefaultBlockSize is aisim's trace hash-block size default (traffic.rs:574,
// config/traffic.py:132): the tokens one hash id stands for.
const MooncakeDefaultBlockSize = 512

// MooncakeRow is one parsed JSONL row (aisim types.rs:87 MooncakeRow). A nil pointer is an
// absent (or JSON null) key. Keys outside the set are ignored, as aisim's serde does.
type MooncakeRow struct {
	RequestID      *string
	SessionID      *string
	InputLength    *int // alias input_tokens
	OutputLength   *int // alias output_tokens
	OutputTokenIDs []uint32
	HashIDs        []uint64 // nil when absent
	Timestamp      *float64 // milliseconds; alias created_time
	Delay          *float64 // milliseconds; alias delay_ms
	Priority       *int32
	StrictPriority *uint32
	PolicyClass    *string
}

// MooncakeTurn is one row of a session (aisim types.rs:226 TurnTrace).
type MooncakeTurn struct {
	InputLength     int
	MaxOutputTokens int
	// OutputTokenIDs is the row's output_token_ids, nil when the row has none.
	OutputTokenIDs []uint32
	// ReplayKey is set only when OutputTokenIDs is (aisim effective_replay_key).
	ReplayKey string
	// HashIDs are the row's hash ids, interned: each distinct source id is numbered by
	// first appearance across the whole file.
	HashIDs              []uint32
	DelayAfterPreviousMs float64
	// SyntheticSessionID is true when the row named no session_id.
	SyntheticSessionID bool
	// Line is the row's 1-based physical line in the file.
	Line int
}

// MooncakeSession is the turns of one session_id, in file order (aisim types.rs:220).
type MooncakeSession struct {
	SessionID string
	// FirstArrivalMs is the first row's timestamp, nil when it has none.
	FirstArrivalMs *float64
	Turns          []MooncakeTurn
}

// MooncakeTrace is a loaded trace (aisim types.rs:43 Trace). Sessions are in order of first
// appearance, which is the order same-time sessions are dispatched in.
type MooncakeTrace struct {
	BlockSize int
	Sessions  []MooncakeSession
	// Rows is the number of non-blank rows read.
	Rows int
	// UniqueHashIDs is the number of distinct hash ids the trace names.
	UniqueHashIDs int
}

// errMooncakeHashIDOverflow is aisim's HASH_ID_OVERFLOW, bounded by sim.TokenID.
var errMooncakeHashIDOverflow = errors.New("trace contains more unique hash IDs than a token id (int32) can represent")

// mooncakeInterner is aisim's HashIdInterner (trace.rs:269): a dense id per distinct source
// hash id, numbered by first appearance.
type mooncakeInterner struct{ ids map[uint64]uint32 }

func (in *mooncakeInterner) internAll(hashIDs []uint64) ([]uint32, error) {
	out := make([]uint32, 0, len(hashIDs))
	for _, h := range hashIDs {
		id, ok := in.ids[h]
		if !ok {
			next := len(in.ids)
			if next > math.MaxInt32 {
				return nil, errMooncakeHashIDOverflow
			}
			id = uint32(next)
			in.ids[h] = id
		}
		out = append(out, id)
	}
	return out, nil
}

// mooncakeBuilder is aisim's MooncakeTraceBuilder (trace.rs:520).
type mooncakeBuilder struct {
	blockSize      int
	interner       mooncakeInterner
	sessions       []MooncakeSession
	sessionIndex   map[string]int
	lastTimestamps []*float64
	rows           int
}

// push is MooncakeTraceBuilder::push (trace.rs:541). lineIdx is the 0-based physical line.
func (b *mooncakeBuilder) push(lineIdx int, raw MooncakeRow) error {
	line := lineIdx + 1
	sessionID := fmt.Sprintf("request_%d", line)
	if raw.SessionID != nil {
		sessionID = *raw.SessionID
	}
	if raw.HashIDs == nil {
		return fmt.Errorf("trace line %d is missing hash_ids", line)
	}
	if len(raw.HashIDs) > math.MaxInt/b.blockSize {
		return fmt.Errorf("trace line %d synthesized capacity overflow", line)
	}
	capacity := len(raw.HashIDs) * b.blockSize
	inputLength := capacity
	if raw.InputLength != nil {
		inputLength = *raw.InputLength
	}
	if inputLength > capacity {
		return fmt.Errorf("trace line %d input_length %d exceeds hash_ids capacity %d", line, inputLength, capacity)
	}
	if raw.OutputLength == nil {
		return fmt.Errorf("trace line %d is missing output_length", line)
	}
	outputLength := *raw.OutputLength
	if raw.OutputTokenIDs != nil && len(raw.OutputTokenIDs) != outputLength {
		return fmt.Errorf("trace line %d output_length %d does not match output_token_ids length %d",
			line, outputLength, len(raw.OutputTokenIDs))
	}
	// BLIS addition: a token id is a sim.TokenID (int32), so an authored output id past it
	// cannot be carried without changing its identity.
	for _, id := range raw.OutputTokenIDs {
		if id > math.MaxInt32 {
			return fmt.Errorf("trace line %d output_token_ids holds %d, which does not fit a token id (int32)", line, id)
		}
	}
	// BLIS addition: the engines take no per-request priority, strict priority or policy
	// class, so a row that sets one is refused rather than replayed without it.
	if raw.Priority != nil && *raw.Priority != 0 {
		return fmt.Errorf("trace line %d sets priority %d: BLIS has no per-request priority; remove it or set it to 0", line, *raw.Priority)
	}
	if raw.StrictPriority != nil && *raw.StrictPriority != 0 {
		return fmt.Errorf("trace line %d sets strict_priority %d: BLIS has no per-request strict priority; remove it or set it to 0", line, *raw.StrictPriority)
	}
	if raw.PolicyClass != nil && *raw.PolicyClass != "" {
		return fmt.Errorf("trace line %d sets policy_class %q: BLIS has no per-request policy class; remove it", line, *raw.PolicyClass)
	}

	idx, ok := b.sessionIndex[sessionID]
	if !ok {
		idx = len(b.sessions)
		b.sessionIndex[sessionID] = idx
		b.sessions = append(b.sessions, MooncakeSession{SessionID: sessionID, FirstArrivalMs: raw.Timestamp})
		b.lastTimestamps = append(b.lastTimestamps, raw.Timestamp)
	}
	session := &b.sessions[idx]
	turnIdx := len(session.Turns)
	replayKey := ""
	if raw.OutputTokenIDs != nil {
		replayKey = mooncakeReplayKey(raw.RequestID, raw.SessionID, turnIdx, lineIdx)
	}
	var delay float64
	switch {
	case turnIdx == 0:
		if raw.Delay != nil && *raw.Delay != 0 {
			return fmt.Errorf("trace line %d sets delay on the first turn of session %s", line, session.SessionID)
		}
	case raw.Delay != nil:
		delay = *raw.Delay
	case raw.Timestamp != nil:
		prev := b.lastTimestamps[idx]
		if prev == nil {
			return fmt.Errorf("trace line %d for session %s cannot infer delay without a previous timestamp", line, session.SessionID)
		}
		delay = *raw.Timestamp - *prev
	}
	if math.IsNaN(delay) || math.IsInf(delay, 0) || delay < 0 {
		return fmt.Errorf("trace line %d has invalid delay %s", line, mooncakeFloat(delay))
	}
	hashIDs, err := b.interner.internAll(raw.HashIDs)
	if err != nil {
		return err
	}
	session.Turns = append(session.Turns, MooncakeTurn{
		InputLength:          inputLength,
		MaxOutputTokens:      outputLength,
		OutputTokenIDs:       raw.OutputTokenIDs,
		ReplayKey:            replayKey,
		HashIDs:              hashIDs,
		DelayAfterPreviousMs: delay,
		SyntheticSessionID:   raw.SessionID == nil,
		Line:                 line,
	})
	if raw.Timestamp != nil {
		b.lastTimestamps[idx] = raw.Timestamp
	}
	b.rows++
	return nil
}

// mooncakeReplayKey is aisim's effective_replay_key (types.rs:27).
func mooncakeReplayKey(requestID, sessionID *string, turnIdx, lineIdx int) string {
	if requestID != nil {
		if v := strings.TrimSpace(*requestID); v != "" {
			return v
		}
	}
	if sessionID != nil {
		if v := strings.TrimSpace(*sessionID); v != "" {
			return fmt.Sprintf("%s:%d", v, turnIdx)
		}
	}
	return fmt.Sprintf("line:%d", lineIdx)
}

// mooncakeFloat renders a float the way Rust's Display does for the values an error names.
func mooncakeFloat(f float64) string {
	switch {
	case math.IsNaN(f):
		return "NaN"
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	}
	return strconv.FormatFloat(f, 'f', -1, 64)
}

// LoadMooncakeTrace reads the Mooncake JSONL trace at path (aisim Trace::from_mooncake,
// trace.rs:681).
func LoadMooncakeTrace(path string, blockSize int) (*MooncakeTrace, error) {
	if blockSize <= 0 {
		return nil, errors.New("trace_block_size must be greater than 0")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("failed to open trace file %s: %w", path, err)
	}
	defer func() { _ = f.Close() }()
	return readMooncakeTrace(f, path, blockSize)
}

// ReadMooncakeTrace reads a Mooncake JSONL trace from r; name labels it in errors.
func ReadMooncakeTrace(r io.Reader, name string, blockSize int) (*MooncakeTrace, error) {
	if blockSize <= 0 {
		return nil, errors.New("trace_block_size must be greater than 0")
	}
	return readMooncakeTrace(r, name, blockSize)
}

func readMooncakeTrace(r io.Reader, name string, blockSize int) (*MooncakeTrace, error) {
	b := &mooncakeBuilder{
		blockSize:    blockSize,
		interner:     mooncakeInterner{ids: map[uint64]uint32{}},
		sessionIndex: map[string]int{},
	}
	br := bufio.NewReaderSize(r, 1<<20)
	for lineIdx := 0; ; lineIdx++ {
		line, err := br.ReadBytes('\n')
		if err != nil && !errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("failed to read line %d from %s: %w", lineIdx+1, name, err)
		}
		if len(line) == 0 && errors.Is(err, io.EOF) {
			break
		}
		if len(bytes.TrimSpace(line)) != 0 {
			row, perr := parseMooncakeRow(line)
			if perr != nil {
				return nil, fmt.Errorf("failed to parse line %d from %s as JSON: %w", lineIdx+1, name, perr)
			}
			if perr := b.push(lineIdx, row); perr != nil {
				return nil, perr
			}
		}
		if errors.Is(err, io.EOF) {
			break
		}
	}
	if len(b.sessions) == 0 {
		return nil, fmt.Errorf("trace file %s did not contain any requests", name)
	}
	return &MooncakeTrace{BlockSize: blockSize, Sessions: b.sessions, Rows: b.rows, UniqueHashIDs: len(b.interner.ids)}, nil
}

// mooncakeKeys are the row's keys, with their aliases (aisim types.rs:87). Each field is
// read from its name or its alias; a row with both is refused, as serde refuses a duplicate
// field.
var mooncakeKeys = [][2]string{
	{"request_id", ""}, {"session_id", ""}, {"input_length", "input_tokens"},
	{"output_length", "output_tokens"}, {"output_token_ids", ""}, {"hash_ids", ""},
	{"timestamp", "created_time"}, {"delay", "delay_ms"}, {"priority", ""},
	{"strict_priority", ""}, {"policy_class", ""},
}

// parseMooncakeRow decodes one row. Key names match exactly (serde is case-sensitive, and
// encoding/json's struct decoding is not), so the row is read as a map of raw values.
func parseMooncakeRow(line []byte) (MooncakeRow, error) {
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(line, &obj); err != nil {
		return MooncakeRow{}, err
	}
	if obj == nil {
		return MooncakeRow{}, errors.New("invalid type: null, expected struct MooncakeRow")
	}
	get := func(k [2]string) (json.RawMessage, error) {
		v, ok := obj[k[0]]
		if k[1] != "" {
			if a, aok := obj[k[1]]; aok {
				if ok {
					return nil, fmt.Errorf("duplicate field `%s`", k[0])
				}
				v, ok = a, true
			}
		}
		if !ok || string(bytes.TrimSpace(v)) == "null" {
			return nil, nil
		}
		return v, nil
	}
	var row MooncakeRow
	var err error
	for _, k := range mooncakeKeys {
		v, gerr := get(k)
		if gerr != nil {
			return MooncakeRow{}, gerr
		}
		if v == nil {
			continue
		}
		switch k[0] {
		case "request_id":
			row.RequestID, err = decodeMooncake[string](k[0], v)
		case "session_id":
			row.SessionID, err = decodeMooncake[string](k[0], v)
		case "input_length":
			row.InputLength, err = decodeMooncakeCount(k[0], v)
		case "output_length":
			row.OutputLength, err = decodeMooncakeCount(k[0], v)
		case "output_token_ids":
			var p *[]uint32
			if p, err = decodeMooncake[[]uint32](k[0], v); p != nil {
				row.OutputTokenIDs = *p
				if row.OutputTokenIDs == nil {
					row.OutputTokenIDs = []uint32{}
				}
			}
		case "hash_ids":
			var p *[]uint64
			if p, err = decodeMooncake[[]uint64](k[0], v); p != nil {
				row.HashIDs = *p
				if row.HashIDs == nil {
					row.HashIDs = []uint64{}
				}
			}
		case "timestamp":
			row.Timestamp, err = decodeMooncake[float64](k[0], v)
		case "delay":
			row.Delay, err = decodeMooncake[float64](k[0], v)
		case "priority":
			row.Priority, err = decodeMooncake[int32](k[0], v)
		case "strict_priority":
			row.StrictPriority, err = decodeMooncake[uint32](k[0], v)
		case "policy_class":
			row.PolicyClass, err = decodeMooncake[string](k[0], v)
		}
		if err != nil {
			return MooncakeRow{}, err
		}
	}
	return row, nil
}

func decodeMooncake[T any](key string, v json.RawMessage) (*T, error) {
	var out T
	if err := json.Unmarshal(v, &out); err != nil {
		return nil, fmt.Errorf("field `%s`: %w", key, err)
	}
	return &out, nil
}

// decodeMooncakeCount decodes a usize field: a non-negative integer that fits an int.
func decodeMooncakeCount(key string, v json.RawMessage) (*int, error) {
	u, err := decodeMooncake[uint64](key, v)
	if err != nil {
		return nil, err
	}
	if *u > math.MaxInt {
		return nil, fmt.Errorf("field `%s`: %d is out of range", key, *u)
	}
	n := int(*u)
	return &n, nil
}

// NormalizeSessionStarts moves every stated first arrival so the earliest session starts at
// 0 (aisim Trace::normalize_session_starts, trace.rs:1026). A session with no timestamp
// counts as 0 for the minimum and keeps no timestamp.
func (t *MooncakeTrace) NormalizeSessionStarts() {
	if len(t.Sessions) == 0 {
		return
	}
	minMs := math.Inf(1)
	for _, s := range t.Sessions {
		v := 0.0
		if s.FirstArrivalMs != nil {
			v = *s.FirstArrivalMs
		}
		minMs = math.Min(minMs, v)
	}
	for i := range t.Sessions {
		if p := t.Sessions[i].FirstArrivalMs; p != nil {
			v := *p - minMs
			t.Sessions[i].FirstArrivalMs = &v
		}
	}
}

// SpeedUp divides every first arrival and every inter-turn delay by ratio (aisim
// Trace::speed_up_timing, trace.rs:1044).
func (t *MooncakeTrace) SpeedUp(ratio float64) error {
	if math.IsNaN(ratio) || math.IsInf(ratio, 0) || ratio <= 0 {
		return fmt.Errorf("ratio must be a finite positive number, got %s", mooncakeFloat(ratio))
	}
	for i := range t.Sessions {
		s := &t.Sessions[i]
		if s.FirstArrivalMs != nil {
			v := *s.FirstArrivalMs / ratio
			s.FirstArrivalMs = &v
		}
		for j := range s.Turns {
			s.Turns[j].DelayAfterPreviousMs /= ratio
		}
	}
	return nil
}

// Requests returns the number of turns in the trace.
func (t *MooncakeTrace) Requests() int {
	n := 0
	for _, s := range t.Sessions {
		n += len(s.Turns)
	}
	return n
}

// mooncakeSessionOrder returns the session indices ordered by first arrival, ties by index:
// the order aisim's ready heap pops sessions ready at their first arrival (driver.rs:431).
func mooncakeSessionOrder(t *MooncakeTrace, arrival func(int) int64) []int {
	order := make([]int, len(t.Sessions))
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(a, b int) bool { return arrival(order[a]) < arrival(order[b]) })
	return order
}
