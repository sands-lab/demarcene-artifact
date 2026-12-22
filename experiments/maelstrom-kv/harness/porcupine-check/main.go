// Standalone Go linearizability checker for Maelstrom lin-kv histories using Porcupine.
//
// Parses Maelstrom/Jepsen `history.edn`, partitions operations per key, runs Wing-Gong-Lowe
// linearizability checking via `github.com/anishathalye/porcupine`, merges server message
// and latency telemetry, and emits a structured JSON report (plus HTML counterexample traces
// on violation).
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"

	"github.com/anishathalye/porcupine"
)

type kvState struct {
	Exists bool
	Val    string
}

type kvInput struct {
	Op   string // "read", "write", "cas"
	Key  string
	Val  string
	From string
	To   string
}

type kvOutput struct {
	Ok         bool
	Val        string
	ErrCode    int // 20 = key-does-not-exist, 22 = precondition-failed, 0 = none/other
	Indefinite bool
}

type CheckReport struct {
	Linearizable          bool     `json:"linearizable"`
	Status                string   `json:"status"` // "ok" | "illegal" | "unknown" | "empty"
	KnossosValid          *bool    `json:"knossos_valid,omitempty"`
	NumOps                int      `json:"num_ops"`
	NumKeys               int      `json:"num_keys"`
	DefiniteOps           int      `json:"definite_ops"`
	IndefiniteOps         int      `json:"indefinite_ops"`
	CommittedWrites       int      `json:"committed_writes"`
	AvailabilityRate      float64  `json:"availability_rate"`
	ThroughputOpsS        float64  `json:"throughput_ops_s"`
	MsgsPerOp             float64  `json:"msgs_per_op"`
	P50Ms                 float64  `json:"p50_ms"`
	P95Ms                 float64  `json:"p95_ms"`
	P99Ms                 float64  `json:"p99_ms"`
	DurationSec           float64  `json:"duration_sec"`
	ViolatedKeys          []string `json:"violated_keys"`
	CounterexampleSummary string   `json:"counterexample_summary"`
	HTMLTraces            []string `json:"html_traces"`
}

type ProxyTelemetry struct {
	NodeID            string    `json:"node_id"`
	ServerMsgsSent    int64     `json:"server_msgs_sent"`
	ServerMsgsRecv    int64     `json:"server_msgs_recv"`
	ClientReqs        int64     `json:"client_reqs"`
	DefiniteReplies   int64     `json:"definite_replies"`
	IndefiniteReplies int64     `json:"indefinite_replies"`
	OpLatenciesMs     []float64 `json:"op_latencies_ms"`
}

// ---------------------------------------------------------------------------
// Minimal EDN Tokenizer & Parser for Jepsen/Maelstrom history.edn lines
// ---------------------------------------------------------------------------

type ednParser struct {
	src string
	pos int
}

func (p *ednParser) skipWS() {
	for p.pos < len(p.src) {
		ch := p.src[p.pos]
		if ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == ',' {
			p.pos++
		} else if ch == ';' {
			for p.pos < len(p.src) && p.src[p.pos] != '\n' {
				p.pos++
			}
		} else {
			break
		}
	}
}

func (p *ednParser) parseValue() (interface{}, error) {
	p.skipWS()
	if p.pos >= len(p.src) {
		return nil, fmt.Errorf("unexpected EOF")
	}
	ch := p.src[p.pos]
	switch ch {
	case '{':
		return p.parseMap()
	case '[':
		return p.parseVec(']')
	case '(':
		return p.parseVec(')')
	case '#':
		// Tagged literal or set #{...}
		p.pos++
		if p.pos < len(p.src) && p.src[p.pos] == '{' {
			return p.parseVec('}')
		}
		// Skip tag symbol then parse value
		_, _ = p.parseAtom()
		return p.parseValue()
	case '"':
		return p.parseString()
	default:
		return p.parseAtom()
	}
}

func (p *ednParser) parseMap() (map[string]interface{}, error) {
	p.pos++ // skip '{'
	m := make(map[string]interface{})
	for {
		p.skipWS()
		if p.pos >= len(p.src) {
			return nil, fmt.Errorf("unterminated map")
		}
		if p.src[p.pos] == '}' {
			p.pos++
			return m, nil
		}
		k, err := p.parseValue()
		if err != nil {
			return nil, err
		}
		v, err := p.parseValue()
		if err != nil {
			return nil, err
		}
		m[fmt.Sprintf("%v", k)] = v
	}
}

func (p *ednParser) parseVec(closeCh byte) ([]interface{}, error) {
	p.pos++ // skip opener
	var arr []interface{}
	for {
		p.skipWS()
		if p.pos >= len(p.src) {
			return nil, fmt.Errorf("unterminated sequence")
		}
		if p.src[p.pos] == closeCh {
			p.pos++
			return arr, nil
		}
		v, err := p.parseValue()
		if err != nil {
			return nil, err
		}
		arr = append(arr, v)
	}
}

func (p *ednParser) parseString() (string, error) {
	p.pos++ // skip '"'
	var b strings.Builder
	for p.pos < len(p.src) {
		ch := p.src[p.pos]
		if ch == '\\' && p.pos+1 < len(p.src) {
			p.pos++
			switch p.src[p.pos] {
			case 'n':
				b.WriteByte('\n')
			case 't':
				b.WriteByte('\t')
			case 'r':
				b.WriteByte('\r')
			default:
				b.WriteByte(p.src[p.pos])
			}
			p.pos++
			continue
		}
		if ch == '"' {
			p.pos++
			return b.String(), nil
		}
		b.WriteByte(ch)
		p.pos++
	}
	return "", fmt.Errorf("unterminated string")
}

func (p *ednParser) parseAtom() (interface{}, error) {
	start := p.pos
	for p.pos < len(p.src) {
		ch := p.src[p.pos]
		if ch == ' ' || ch == '\t' || ch == '\n' || ch == '\r' || ch == ',' ||
			ch == '}' || ch == ']' || ch == ')' || ch == '{' || ch == '[' || ch == '(' {
			break
		}
		p.pos++
	}
	tok := p.src[start:p.pos]
	if tok == "nil" {
		return nil, nil
	}
	if tok == "true" {
		return true, nil
	}
	if tok == "false" {
		return false, nil
	}
	if iVal, err := strconv.ParseInt(tok, 10, 64); err == nil {
		return iVal, nil
	}
	if fVal, err := strconv.ParseFloat(tok, 64); err == nil {
		return fVal, nil
	}
	return tok, nil
}

func parseEDNMap(line string) (map[string]interface{}, error) {
	p := &ednParser{src: strings.TrimSpace(line)}
	if p.src == "" || p.src[0] != '{' {
		return nil, fmt.Errorf("not an EDN map")
	}
	v, err := p.parseValue()
	if err != nil {
		return nil, err
	}
	m, ok := v.(map[string]interface{})
	if !ok {
		return nil, fmt.Errorf("expected map")
	}
	return m, nil
}

func toStr(v interface{}) string {
	if v == nil {
		return "<nil>"
	}
	return fmt.Sprintf("%v", v)
}

func toInt64(v interface{}) (int64, bool) {
	switch x := v.(type) {
	case int64:
		return x, true
	case float64:
		return int64(x), true
	case int:
		return int64(x), true
	case string:
		i, err := strconv.ParseInt(x, 10, 64)
		return i, err == nil
	default:
		return 0, false
	}
}

func classifyErrorCode(errVal interface{}) int {
	if errVal == nil {
		return 0
	}
	s := strings.ToLower(fmt.Sprintf("%v", errVal))
	if strings.Contains(s, "key-does-not-exist") || strings.Contains(s, "key does not exist") {
		return 20
	}
	if strings.Contains(s, "precondition-failed") || strings.Contains(s, "precondition failed") {
		return 22
	}
	if arr, ok := errVal.([]interface{}); ok && len(arr) > 0 {
		if code, ok2 := toInt64(arr[0]); ok2 {
			return int(code)
		}
		first := strings.ToLower(fmt.Sprintf("%v", arr[0]))
		if strings.Contains(first, "key-does-not-exist") {
			return 20
		}
		if strings.Contains(first, "precondition-failed") {
			return 22
		}
	}
	if code, ok := toInt64(errVal); ok {
		return int(code)
	}
	return 0
}

// ---------------------------------------------------------------------------
// Porcupine Linearizable KV Model
// ---------------------------------------------------------------------------

func makeKVModel() porcupine.Model {
	return porcupine.Model{
		Init: func() interface{} {
			return kvState{Exists: false, Val: ""}
		},
		Step: func(state, input, output interface{}) (bool, interface{}) {
			st := state.(kvState)
			in := input.(kvInput)
			out := output.(kvOutput)

			switch in.Op {
			case "read":
				if out.Indefinite {
					return true, st
				}
				if out.Ok {
					return st.Exists && st.Val == out.Val, st
				}
				if out.ErrCode == 20 {
					return !st.Exists, st
				}
				return true, st

			case "write":
				// Both definite ok and indefinite (:info) writes update state at linearization point.
				// For :info writes with Return = maxTime + 1, if never observed, Porcupine places
				// them after all completed ops at maxTime + 1 without affecting any other op.
				return true, kvState{Exists: true, Val: in.Val}

			case "cas":
				if out.Ok {
					if st.Exists && st.Val == in.From {
						return true, kvState{Exists: true, Val: in.To}
					}
					return false, st
				}
				if out.ErrCode == 20 {
					return !st.Exists, st
				}
				if out.ErrCode == 22 {
					return st.Exists && st.Val != in.From, st
				}
				if out.Indefinite {
					// Indefinite CAS placed either where it succeeded (if precondition met)
					// or harmlessly at maxTime + 1 after all completed operations.
					if st.Exists && st.Val == in.From {
						return true, kvState{Exists: true, Val: in.To}
					}
					return true, st
				}
				return true, st
			default:
				return true, st
			}
		},
		Equal: func(s1, s2 interface{}) bool {
			return s1.(kvState) == s2.(kvState)
		},
		DescribeOperation: func(input, output interface{}) string {
			in := input.(kvInput)
			out := output.(kvOutput)
			switch in.Op {
			case "read":
				if out.Ok {
					return fmt.Sprintf("read(%s) -> %s", in.Key, out.Val)
				}
				return fmt.Sprintf("read(%s) -> err(%d)", in.Key, out.ErrCode)
			case "write":
				if out.Ok {
					return fmt.Sprintf("write(%s, %s) -> ok", in.Key, in.Val)
				}
				return fmt.Sprintf("write(%s, %s) -> info", in.Key, in.Val)
			case "cas":
				if out.Ok {
					return fmt.Sprintf("cas(%s, %s->%s) -> ok", in.Key, in.From, in.To)
				}
				if out.Indefinite {
					return fmt.Sprintf("cas(%s, %s->%s) -> info", in.Key, in.From, in.To)
				}
				return fmt.Sprintf("cas(%s, %s->%s) -> err(%d)", in.Key, in.From, in.To, out.ErrCode)
			default:
				return fmt.Sprintf("%s(%s)", in.Op, in.Key)
			}
		},
	}
}

func percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0.0
	}
	idx := int(math.Ceil((p/100.0)*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return math.Round(sorted[idx]*1000.0) / 1000.0
}

func parseResultsEDN(path string) (knossosValid *bool, msgsPerOp float64) {
	if path == "" {
		return nil, 0
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, 0
	}
	text := string(raw)

	reValid := regexp.MustCompile(`:valid\?\s+(true|false)`)
	if m := reValid.FindStringSubmatch(text); len(m) == 2 {
		v := m[1] == "true"
		knossosValid = &v
	}
	reMsgs := regexp.MustCompile(`:msgs-per-op\s+([0-9]+(?:\.[0-9]+)?)`)
	if m := reMsgs.FindStringSubmatch(text); len(m) == 2 {
		if f, err := strconv.ParseFloat(m[1], 64); err == nil {
			msgsPerOp = f
		}
	}
	return knossosValid, msgsPerOp
}

func loadProxyTelemetry(dir string) (totalServerMsgs int64, totalDefinite int64, latencies []float64) {
	if dir == "" {
		return 0, 0, nil
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		return 0, 0, nil
	}
	for _, entry := range entries {
		if entry.IsDir() || !strings.HasSuffix(entry.Name(), ".json") {
			continue
		}
		raw, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			continue
		}
		var t ProxyTelemetry
		if err := json.Unmarshal(raw, &t); err != nil {
			continue
		}
		totalServerMsgs += t.ServerMsgsSent
		totalDefinite += t.DefiniteReplies
		latencies = append(latencies, t.OpLatenciesMs...)
	}
	return totalServerMsgs, totalDefinite, latencies
}

type inflightOp struct {
	clientID int
	input    kvInput
	callTime int64
}

func extractKeyOp(fName string, val interface{}) (kvInput, bool) {
	op := strings.TrimPrefix(fName, ":")
	if op == "r" {
		op = "read"
	} else if op == "w" {
		op = "write"
	}
	if op != "read" && op != "write" && op != "cas" {
		return kvInput{}, false
	}

	// Standard Maelstrom lin-kv independent format: :value [key innerVal]
	arr, ok := val.([]interface{})
	if !ok || len(arr) < 2 {
		return kvInput{}, false
	}
	key := toStr(arr[0])
	switch op {
	case "read":
		return kvInput{Op: "read", Key: key, Val: toStr(arr[1])}, true
	case "write":
		return kvInput{Op: "write", Key: key, Val: toStr(arr[1])}, true
	case "cas":
		pair, ok := arr[1].([]interface{})
		if !ok || len(pair) < 2 {
			return kvInput{}, false
		}
		return kvInput{Op: "cas", Key: key, From: toStr(pair[0]), To: toStr(pair[1])}, true
	default:
		return kvInput{}, false
	}
}

func main() {
	historyPath := flag.String("history", "", "Path to Maelstrom history.edn")
	resultsPath := flag.String("results", "", "Optional path to Maelstrom results.edn")
	telemetryDir := flag.String("telemetry-dir", "", "Optional directory of fault-proxy JSON telemetry files")
	htmlDir := flag.String("html-dir", "", "Optional directory to write Porcupine HTML counterexample traces")
	timeoutSec := flag.Int("timeout-sec", 60, "Per-key Porcupine check timeout in seconds")
	outPath := flag.String("out", "", "Optional path to write JSON report")
	flag.Parse()

	if *historyPath == "" {
		fmt.Fprintln(os.Stderr, "porcupine-check: --history is required")
		os.Exit(2)
	}

	f, err := os.Open(*historyPath)
	if err != nil {
		fmt.Fprintf(os.Stderr, "porcupine-check: open history: %v\n", err)
		os.Exit(1)
	}
	defer f.Close()

	inflight := make(map[int]inflightOp)
	opsByKey := make(map[string][]porcupine.Operation)
	var latenciesMs []float64

	var minTime int64 = math.MaxInt64
	var maxTime int64 = 0
	numOps := 0
	definiteOps := 0
	indefiniteOps := 0
	committedWrites := 0

	scanner := bufio.NewScanner(f)
	scanner.Buffer(make([]byte, 64*1024), 16*1024*1024)
	for scanner.Scan() {
		line := strings.TrimSpace(scanner.Text())
		if line == "" || line[0] != '{' {
			continue
		}
		m, err := parseEDNMap(line)
		if err != nil {
			continue
		}
		procVal := m[":process"]
		procID, ok := toInt64(procVal)
		if !ok {
			// Skip :nemesis and non-numeric client processes
			continue
		}
		evType := toStr(m[":type"])
		fName := toStr(m[":f"])
		ts, hasTime := toInt64(m[":time"])
		if !hasTime {
			ts = maxTime + 1
		}
		if ts < minTime {
			minTime = ts
		}
		if ts > maxTime {
			maxTime = ts
		}

		switch evType {
		case ":invoke":
			in, valid := extractKeyOp(fName, m[":value"])
			if !valid {
				continue
			}
			inflight[int(procID)] = inflightOp{
				clientID: int(procID),
				input:    in,
				callTime: ts,
			}

		case ":ok":
			inf, exists := inflight[int(procID)]
			if !exists {
				continue
			}
			delete(inflight, int(procID))
			numOps++
			definiteOps++
			if inf.input.Op == "write" || inf.input.Op == "cas" {
				committedWrites++
			}
			out := kvOutput{Ok: true}
			if inf.input.Op == "read" {
				if parsed, valid := extractKeyOp(fName, m[":value"]); valid {
					out.Val = parsed.Val
				}
			}
			opsByKey[inf.input.Key] = append(opsByKey[inf.input.Key], porcupine.Operation{
				ClientId: inf.clientID,
				Input:    inf.input,
				Call:     inf.callTime,
				Output:   out,
				Return:   ts,
			})
			if ts >= inf.callTime {
				latenciesMs = append(latenciesMs, float64(ts-inf.callTime)/1e6)
			}

		case ":fail":
			inf, exists := inflight[int(procID)]
			if !exists {
				continue
			}
			delete(inflight, int(procID))
			numOps++
			code := classifyErrorCode(m[":error"])
			if (inf.input.Op == "read" && code == 20) || (inf.input.Op == "cas" && (code == 20 || code == 22)) {
				definiteOps++
				opsByKey[inf.input.Key] = append(opsByKey[inf.input.Key], porcupine.Operation{
					ClientId: inf.clientID,
					Input:    inf.input,
					Call:     inf.callTime,
					Output:   kvOutput{Ok: false, ErrCode: code},
					Return:   ts,
				})
				if ts >= inf.callTime {
					latenciesMs = append(latenciesMs, float64(ts-inf.callTime)/1e6)
				}
			} else {
				indefiniteOps++
			}

		case ":info":
			inf, exists := inflight[int(procID)]
			if !exists {
				continue
			}
			delete(inflight, int(procID))
			numOps++
			indefiniteOps++
			// Indefinite mutating ops may or may not have taken effect; extend Return to open end.
			if inf.input.Op == "write" || inf.input.Op == "cas" {
				opsByKey[inf.input.Key] = append(opsByKey[inf.input.Key], porcupine.Operation{
					ClientId: inf.clientID,
					Input:    inf.input,
					Call:     inf.callTime,
					Output:   kvOutput{Indefinite: true},
					Return:   -1, // Patched below to maxTime + 1
				})
			}
		}
	}

	// Any still-inflight mutating ops are treated as open-ended :info calls.
	for _, inf := range inflight {
		numOps++
		indefiniteOps++
		if inf.input.Op == "write" || inf.input.Op == "cas" {
			opsByKey[inf.input.Key] = append(opsByKey[inf.input.Key], porcupine.Operation{
				ClientId: inf.clientID,
				Input:    inf.input,
				Call:     inf.callTime,
				Output:   kvOutput{Indefinite: true},
				Return:   -1,
			})
		}
	}

	endSentinel := maxTime + 1
	model := makeKVModel()
	timeout := time.Duration(*timeoutSec) * time.Second

	keys := make([]string, 0, len(opsByKey))
	for k := range opsByKey {
		keys = append(keys, k)
	}
	sort.Strings(keys)

	allLinearizable := true
	overallStatus := "ok"
	var violatedKeys []string
	var htmlTraces []string
	var ceSummaries []string

	if *htmlDir != "" {
		_ = os.MkdirAll(*htmlDir, 0o755)
	}

	for _, key := range keys {
		ops := opsByKey[key]
		for i := range ops {
			if ops[i].Return < 0 {
				ops[i].Return = endSentinel
			}
		}
		res, info := porcupine.CheckOperationsVerbose(model, ops, timeout)
		switch res {
		case porcupine.Ok:
			continue
		case porcupine.Illegal:
			allLinearizable = false
			overallStatus = "illegal"
			violatedKeys = append(violatedKeys, key)
			snippet := buildCounterexampleSummary(key, ops)
			ceSummaries = append(ceSummaries, snippet)
			if *htmlDir != "" {
				safeKey := strings.ReplaceAll(key, "/", "_")
				htmlPath := filepath.Join(*htmlDir, fmt.Sprintf("porcupine-violation-%s.html", safeKey))
				if err := porcupine.VisualizePath(model, info, htmlPath); err == nil {
					htmlTraces = append(htmlTraces, htmlPath)
				}
			}
		default:
			allLinearizable = false
			if overallStatus == "ok" {
				overallStatus = "unknown"
			}
			violatedKeys = append(violatedKeys, key)
			ceSummaries = append(ceSummaries, fmt.Sprintf("key=%s: porcupine timeout/unknown (%d ops)", key, len(ops)))
		}
	}

	if numOps == 0 {
		overallStatus = "empty"
	}

	knossosValid, resultsMsgsPerOp := parseResultsEDN(*resultsPath)
	if knossosValid != nil && !*knossosValid {
		allLinearizable = false
		if overallStatus == "ok" {
			overallStatus = "illegal"
		}
		if len(ceSummaries) == 0 {
			ceSummaries = append(ceSummaries, "Knossos reported :valid? false")
		}
	}

	proxyServerMsgs, _, proxyLats := loadProxyTelemetry(*telemetryDir)
	if len(latenciesMs) == 0 && len(proxyLats) > 0 {
		latenciesMs = proxyLats
	}
	sort.Float64s(latenciesMs)

	durationSec := 0.0
	if maxTime > minTime && minTime != math.MaxInt64 {
		durationSec = float64(maxTime-minTime) / 1e9
	}
	avail := 0.0
	if numOps > 0 {
		avail = float64(definiteOps) / float64(numOps)
	}
	tput := 0.0
	if durationSec > 0 {
		tput = float64(definiteOps) / durationSec
	}
	msgsPerOp := resultsMsgsPerOp
	if msgsPerOp <= 0 && definiteOps > 0 && proxyServerMsgs > 0 {
		msgsPerOp = float64(proxyServerMsgs) / float64(definiteOps)
	}

	report := CheckReport{
		Linearizable:          allLinearizable && numOps > 0,
		Status:                overallStatus,
		KnossosValid:          knossosValid,
		NumOps:                numOps,
		NumKeys:               len(keys),
		DefiniteOps:           definiteOps,
		IndefiniteOps:         indefiniteOps,
		CommittedWrites:       committedWrites,
		AvailabilityRate:      math.Round(avail*10000.0) / 10000.0,
		ThroughputOpsS:        math.Round(tput*100.0) / 100.0,
		MsgsPerOp:             math.Round(msgsPerOp*1000.0) / 1000.0,
		P50Ms:                 percentile(latenciesMs, 50),
		P95Ms:                 percentile(latenciesMs, 95),
		P99Ms:                 percentile(latenciesMs, 99),
		DurationSec:           math.Round(durationSec*1000.0) / 1000.0,
		ViolatedKeys:          violatedKeys,
		CounterexampleSummary: strings.Join(ceSummaries, " | "),
		HTMLTraces:            htmlTraces,
	}
	if report.ViolatedKeys == nil {
		report.ViolatedKeys = []string{}
	}
	if report.HTMLTraces == nil {
		report.HTMLTraces = []string{}
	}

	encoded, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "porcupine-check: marshal report: %v\n", err)
		os.Exit(1)
	}
	if *outPath != "" {
		_ = os.MkdirAll(filepath.Dir(*outPath), 0o755)
		_ = os.WriteFile(*outPath, append(encoded, '\n'), 0o644)
	}
	fmt.Println(string(encoded))
}

func buildCounterexampleSummary(key string, ops []porcupine.Operation) string {
	sorted := append([]porcupine.Operation(nil), ops...)
	sort.Slice(sorted, func(i, j int) bool {
		return sorted[i].Call < sorted[j].Call
	})
	limit := 6
	if len(sorted) < limit {
		limit = len(sorted)
	}
	var parts []string
	for i := 0; i < limit; i++ {
		op := sorted[i]
		in := op.Input.(kvInput)
		out := op.Output.(kvOutput)
		switch in.Op {
		case "read":
			if out.Ok {
				parts = append(parts, fmt.Sprintf("c%d:read=%s", op.ClientId, out.Val))
			} else {
				parts = append(parts, fmt.Sprintf("c%d:read=err%d", op.ClientId, out.ErrCode))
			}
		case "write":
			parts = append(parts, fmt.Sprintf("c%d:write(%s)", op.ClientId, in.Val))
		case "cas":
			parts = append(parts, fmt.Sprintf("c%d:cas(%s->%s,ok=%v,err=%d)", op.ClientId, in.From, in.To, out.Ok, out.ErrCode))
		}
	}
	return fmt.Sprintf("key=%s linearizability violation (%d ops; sample: %s)", key, len(ops), strings.Join(parts, ", "))
}
