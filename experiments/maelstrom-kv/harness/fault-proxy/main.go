// Deterministic JSON-line fault-injecting Maelstrom wrapper for Maelstrom-KV (E3).
//
// Invoked as Maelstrom's `--bin` target (configured via flags or FAULT_PROXY_* env vars).
// Spawns the candidate or baseline node binary as a child process, intercepts stdin/stdout
// JSON envelopes, injects seeded profile-specific faults (e0, e1, e2, t1_heldout), and
// writes per-node message/latency telemetry JSON on exit.
package main

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"hash/fnv"
	"io"
	"math"
	"math/rand"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

type Envelope struct {
	Src  string                 `json:"src"`
	Dest string                 `json:"dest"`
	Body map[string]interface{} `json:"body"`
}

type Telemetry struct {
	NodeID            string    `json:"node_id"`
	Profile           string    `json:"profile"`
	Seed              int64     `json:"seed"`
	Regime            string    `json:"regime"`
	ClusterSize       int       `json:"cluster_size"`
	ServerMsgsSent    int64     `json:"server_msgs_sent"`
	ServerMsgsRecv    int64     `json:"server_msgs_recv"`
	ClientReqs        int64     `json:"client_reqs"`
	DefiniteReplies   int64     `json:"definite_replies"`
	IndefiniteReplies int64     `json:"indefinite_replies"`
	DroppedMsgs       int64     `json:"dropped_msgs"`
	DuplicatedMsgs    int64     `json:"duplicated_msgs"`
	CrashesInjected   int64     `json:"crashes_injected"`
	PausesInjected    int64     `json:"pauses_injected"`
	OpLatenciesMs     []float64 `json:"op_latencies_ms"`
}

type FaultConfig struct {
	BinPath       string
	Profile       string
	Seed          int64
	TelemetryPath string
	EpochNS       int64
}

type Proxy struct {
	cfg FaultConfig

	mu                sync.Mutex
	nodeID            string
	nodeIDs           []string
	nodeSet           map[string]bool
	permanentlyKilled map[string]bool

	childCmd   *exec.Cmd
	childStdin io.WriteCloser
	childGen   int64
	isPaused   bool
	isCrashed  bool

	stdoutMu sync.Mutex
	outW     *bufio.Writer

	rngMu sync.Mutex
	rng   *rand.Rand

	pendMu     sync.Mutex
	pendingOps map[string]time.Time

	statMu sync.Mutex
	stats  Telemetry

	stopCh   chan struct{}
	stopOnce sync.Once
}

func envOrDefault(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func envInt64OrDefault(key string, fallback int64) int64 {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if parsed, err := strconv.ParseInt(v, 10, 64); err == nil {
			return parsed
		}
	}
	return fallback
}

func hashSeed(parts ...interface{}) int64 {
	h := fnv.New64a()
	for _, p := range parts {
		fmt.Fprintf(h, "%v|", p)
	}
	return int64(h.Sum64() & 0x7fffffffffffffff)
}

func regimeName(profile string, seed int64) string {
	switch profile {
	case "e0":
		return "benign"
	case "e1":
		return "crash_drop"
	case "e2":
		return "full_nemesis"
	case "t1_heldout":
		switch ((seed % 5) + 5) % 5 {
		case 1:
			return "asymmetric_split_brain"
		case 2:
			return "bridge_ring_partition"
		case 3:
			return "heavy_reorder_dup"
		case 4:
			return "cascading_crash_pause"
		default:
			return "full_chaos"
		}
	default:
		return profile
	}
}

func NewProxy(cfg FaultConfig) *Proxy {
	return &Proxy{
		cfg:               cfg,
		nodeSet:           make(map[string]bool),
		permanentlyKilled: make(map[string]bool),
		outW:              bufio.NewWriterSize(os.Stdout, 64*1024),
		rng:               rand.New(rand.NewSource(cfg.Seed)),
		pendingOps:        make(map[string]time.Time),
		stats: Telemetry{
			Profile: cfg.Profile,
			Seed:    cfg.Seed,
			Regime:  regimeName(cfg.Profile, cfg.Seed),
		},
		stopCh: make(chan struct{}),
	}
}

func (p *Proxy) emitStdout(line []byte) {
	p.stdoutMu.Lock()
	defer p.stdoutMu.Unlock()
	_, _ = p.outW.Write(line)
	if len(line) == 0 || line[len(line)-1] != '\n' {
		_ = p.outW.WriteByte('\n')
	}
	_ = p.outW.Flush()
}

func (p *Proxy) startChildLocked() error {
	cmd := exec.Command(p.cfg.BinPath)
	cmd.Stderr = os.Stderr
	configureChildProcAttr(cmd)

	stdinPipe, err := cmd.StdinPipe()
	if err != nil {
		return fmt.Errorf("stdin pipe: %w", err)
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		_ = stdinPipe.Close()
		return fmt.Errorf("stdout pipe: %w", err)
	}
	if err := cmd.Start(); err != nil {
		_ = stdinPipe.Close()
		return fmt.Errorf("start child %s: %w", p.cfg.BinPath, err)
	}

	p.childGen++
	gen := p.childGen
	p.childCmd = cmd
	p.childStdin = stdinPipe
	p.isPaused = false
	p.isCrashed = false

	go p.readChildStdout(stdoutPipe, gen)
	go func(c *exec.Cmd) {
		_ = c.Wait()
	}(cmd)
	return nil
}

func (p *Proxy) killChildLocked() {
	if p.childStdin != nil {
		_ = p.childStdin.Close()
		p.childStdin = nil
	}
	if p.childCmd != nil && p.childCmd.Process != nil {
		pid := p.childCmd.Process.Pid
		_ = syscall.Kill(-pid, syscall.SIGCONT)
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = p.childCmd.Process.Kill()
	}
	p.childCmd = nil
	p.isPaused = false
}

func (p *Proxy) writeToChild(line []byte) {
	p.mu.Lock()
	w := p.childStdin
	crashed := p.isCrashed
	p.mu.Unlock()
	if w == nil || crashed {
		return
	}
	_, _ = w.Write(line)
	if len(line) == 0 || line[len(line)-1] != '\n' {
		_, _ = w.Write([]byte{'\n'})
	}
}

func (p *Proxy) phaseIndex() int64 {
	elapsed := time.Now().UnixNano() - p.cfg.EpochNS
	if elapsed < 0 {
		elapsed = 0
	}
	var period time.Duration
	switch p.cfg.Profile {
	case "e1":
		period = 10 * time.Second
	case "e2":
		period = 8 * time.Second
	case "t1_heldout":
		period = 4 * time.Second
	default:
		period = 60 * time.Second
	}
	return elapsed / int64(period)
}

func (p *Proxy) isPeerMessage(src, dest string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.nodeSet[src] && p.nodeSet[dest]
}

func (p *Proxy) shouldDropPartition(src, dest string) bool {
	if p.cfg.Profile == "e0" || p.cfg.Profile == "e1" {
		return false
	}
	p.mu.Lock()
	nodes := append([]string(nil), p.nodeIDs...)
	p.mu.Unlock()
	n := len(nodes)
	if n < 3 {
		return false
	}
	phase := p.phaseIndex()
	// Grace period at phase 0 so initial cluster election stabilizes.
	if phase == 0 {
		return false
	}
	// Periodically heal every 3rd phase so majority progress can be verified.
	if p.cfg.Profile == "e2" && phase%3 == 0 {
		return false
	}
	if p.cfg.Profile == "t1_heldout" && phase%4 == 0 {
		return false
	}

	idxSrc := sort.SearchStrings(nodes, src)
	idxDest := sort.SearchStrings(nodes, dest)
	if idxSrc >= n || nodes[idxSrc] != src || idxDest >= n || nodes[idxDest] != dest {
		return false
	}

	phaseRng := rand.New(rand.NewSource(hashSeed(p.cfg.Seed, p.cfg.Profile, "part", phase)))
	perm := phaseRng.Perm(n)
	posSrc, posDest := -1, -1
	for pos, idx := range perm {
		if idx == idxSrc {
			posSrc = pos
		}
		if idx == idxDest {
			posDest = pos
		}
	}
	if posSrc < 0 || posDest < 0 {
		return false
	}

	regime := regimeName(p.cfg.Profile, p.cfg.Seed)
	switch regime {
	case "full_nemesis":
		switch phase % 3 {
		case 1:
			// Symmetric halves (minority vs majority)
			cut := n / 2
			return (posSrc < cut) != (posDest < cut)
		default:
			// Asymmetric simplex partition: isolate perm[0] outbound/inbound asymmetrically
			if posSrc == 0 && posDest > 1 {
				return true
			}
			if posDest == 0 && posSrc > 0 {
				return true
			}
			return false
		}
	case "asymmetric_split_brain":
		// Old leader / perm[0] can receive from some peers but cannot reach a quorum.
		if posSrc == 0 && posDest != 1 {
			return true
		}
		if posDest == 0 && posSrc > 1 {
			return true
		}
		return false
	case "bridge_ring_partition":
		// Two overlapping quorums bridged only by perm[0]; non-bridge sides cannot talk directly.
		if posSrc == 0 || posDest == 0 {
			return false
		}
		cut := 1 + (n-1)/2
		return (posSrc < cut) != (posDest < cut)
	case "heavy_reorder_dup":
		return false
	case "cascading_crash_pause":
		// Occasional single-node isolation during crash waves
		if phase%2 == 1 {
			return (posSrc == 0) != (posDest == 0)
		}
		return false
	case "full_chaos":
		// Alternates asymmetric simplex and bridge ring
		if phase%2 == 1 {
			if posSrc == 0 && posDest != 1 {
				return true
			}
			if posDest == 0 && posSrc > 1 {
				return true
			}
			return false
		}
		if posSrc == 0 || posDest == 0 {
			return false
		}
		cut := 1 + (n-1)/2
		return (posSrc < cut) != (posDest < cut)
	default:
		return false
	}
}

func (p *Proxy) faultLinkParams() (dropProb, dupProb float64, delayMs func(*rand.Rand) float64) {
	regime := regimeName(p.cfg.Profile, p.cfg.Seed)
	switch regime {
	case "benign":
		return 0.0, 0.0, func(_ *rand.Rand) float64 { return 0.0 }
	case "crash_drop":
		return 0.10, 0.05, func(r *rand.Rand) float64 {
			return math.Min(120.0, r.ExpFloat64()*20.0)
		}
	case "full_nemesis":
		return 0.05, 0.05, func(r *rand.Rand) float64 {
			return math.Min(150.0, 5.0+r.ExpFloat64()*25.0)
		}
	case "heavy_reorder_dup":
		return 0.12, 0.15, func(r *rand.Rand) float64 {
			if r.Float64() < 0.30 {
				return 70.0 + r.Float64()*50.0
			}
			return 2.0 + r.Float64()*10.0
		}
	case "asymmetric_split_brain", "bridge_ring_partition", "cascading_crash_pause":
		return 0.08, 0.08, func(r *rand.Rand) float64 {
			return math.Min(180.0, 5.0+r.ExpFloat64()*30.0)
		}
	case "full_chaos":
		return 0.10, 0.10, func(r *rand.Rand) float64 {
			if r.Float64() < 0.25 {
				return 60.0 + r.Float64()*80.0
			}
			return 4.0 + r.ExpFloat64()*20.0
		}
	default:
		return 0.0, 0.0, func(_ *rand.Rand) float64 { return 0.0 }
	}
}

func (p *Proxy) handleChildOutbound(line []byte) {
	var env Envelope
	if err := json.Unmarshal(line, &env); err != nil {
		p.emitStdout(line)
		return
	}

	// Track client reply telemetry
	if !p.isPeerMessage(env.Src, env.Dest) {
		if bodyType, _ := env.Body["type"].(string); bodyType != "init_ok" {
			if replyTo, ok := env.Body["in_reply_to"]; ok {
				key := fmt.Sprintf("%s:%v", env.Dest, replyTo)
				p.pendMu.Lock()
				start, found := p.pendingOps[key]
				if found {
					delete(p.pendingOps, key)
				}
				p.pendMu.Unlock()

				definite := false
				switch bodyType {
				case "read_ok", "write_ok", "cas_ok":
					definite = true
				case "error":
					if codeF, ok := env.Body["code"].(float64); ok {
						code := int(codeF)
						if code == 20 || code == 22 {
							definite = true
						}
					}
				}

				p.statMu.Lock()
				if definite {
					p.stats.DefiniteReplies++
				} else {
					p.stats.IndefiniteReplies++
				}
				if found {
					latMs := float64(time.Since(start).Microseconds()) / 1000.0
					if len(p.stats.OpLatenciesMs) < 20000 {
						p.stats.OpLatenciesMs = append(p.stats.OpLatenciesMs, latMs)
					}
				}
				p.statMu.Unlock()
			}
		}
		p.emitStdout(line)
		return
	}

	// Inter-node server-to-server message: count & apply fault profile
	p.statMu.Lock()
	p.stats.ServerMsgsSent++
	p.statMu.Unlock()

	if p.shouldDropPartition(env.Src, env.Dest) {
		p.statMu.Lock()
		p.stats.DroppedMsgs++
		p.statMu.Unlock()
		return
	}

	dropProb, dupProb, delayFn := p.faultLinkParams()
	p.rngMu.Lock()
	rDrop := p.rng.Float64()
	rDup := p.rng.Float64()
	delay1 := delayFn(p.rng)
	delay2 := delayFn(p.rng) + 5.0
	p.rngMu.Unlock()

	if rDrop < dropProb {
		p.statMu.Lock()
		p.stats.DroppedMsgs++
		p.statMu.Unlock()
		return
	}

	lineCopy := append([]byte(nil), line...)
	if delay1 <= 0.5 {
		p.emitStdout(lineCopy)
	} else {
		go func(payload []byte, ms float64) {
			timer := time.NewTimer(time.Duration(ms * float64(time.Millisecond)))
			defer timer.Stop()
			select {
			case <-timer.C:
				p.emitStdout(payload)
			case <-p.stopCh:
			}
		}(lineCopy, delay1)
	}

	if rDup < dupProb {
		p.statMu.Lock()
		p.stats.DuplicatedMsgs++
		p.statMu.Unlock()
		dupCopy := append([]byte(nil), line...)
		go func(payload []byte, ms float64) {
			timer := time.NewTimer(time.Duration(ms * float64(time.Millisecond)))
			defer timer.Stop()
			select {
			case <-timer.C:
				p.emitStdout(payload)
			case <-p.stopCh:
			}
		}(dupCopy, delay2)
	}
}

func (p *Proxy) readChildStdout(r io.Reader, gen int64) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		p.mu.Lock()
		active := (p.childGen == gen)
		p.mu.Unlock()
		if !active {
			return
		}
		raw := append([]byte(nil), scanner.Bytes()...)
		p.handleChildOutbound(raw)
	}
}

// trialCrashPool deterministically selects the fixed per-trial ordered list of
// nodes eligible for permanent crash_stop termination (strictly <= maxFaulty = (N-1)/2).
func (p *Proxy) trialCrashPool(nodes []string, maxFaulty int) []string {
	n := len(nodes)
	if n < 3 || maxFaulty <= 0 {
		return nil
	}
	rng := rand.New(rand.NewSource(hashSeed(p.cfg.Seed, p.cfg.Profile, "crash_stop_pool")))
	perm := rng.Perm(n)
	pool := make([]string, 0, maxFaulty)
	for i := 0; i < maxFaulty; i++ {
		pool = append(pool, nodes[perm[i]])
	}
	return pool
}

func (p *Proxy) isPermanentlyKilled(nodeID string) bool {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.permanentlyKilled[nodeID]
}

func (p *Proxy) permanentlyKilledCount() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.permanentlyKilled)
}

func (p *Proxy) processFaultLoop() {
	if p.cfg.Profile == "e0" {
		return
	}
	ticker := time.NewTicker(500 * time.Millisecond)
	defer ticker.Stop()

	var lastHandledPhase int64 = 0
	for {
		select {
		case <-p.stopCh:
			return
		case <-ticker.C:
			phase := p.phaseIndex()
			if phase <= lastHandledPhase {
				continue
			}
			lastHandledPhase = phase

			p.mu.Lock()
			myID := p.nodeID
			nodes := append([]string(nil), p.nodeIDs...)
			p.mu.Unlock()
			n := len(nodes)
			if myID == "" || n < 3 {
				continue
			}
			myIdx := sort.SearchStrings(nodes, myID)
			if myIdx >= n || nodes[myIdx] != myID {
				continue
			}

			maxFaulty := (n - 1) / 2
			crashPool := p.trialCrashPool(nodes, maxFaulty)
			phaseRng := rand.New(rand.NewSource(hashSeed(p.cfg.Seed, p.cfg.Profile, "proc", phase)))
			perm := phaseRng.Perm(n)
			regime := regimeName(p.cfg.Profile, p.cfg.Seed)

			switch regime {
			case "crash_drop":
				// Transient SIGSTOP/SIGCONT pause on 1 minority node for 2s (preserves RAM).
				if perm[0] == myIdx {
					p.injectPause(2 * time.Second)
				}
			case "full_nemesis":
				// Fixed crash_stop(f < N/2): permanently kill at most 1 node once at phase >= 2;
				// NEVER restart a wiped-memory node into voting membership.
				if phase >= 2 && len(crashPool) > 0 {
					p.applyCrashStop(crashPool[0], maxFaulty)
				}
				// Use SIGSTOP/SIGCONT pauses on live nodes (preserving RAM state) for transient stalls.
				if phase%3 == 1 || (phase > 2 && phase%3 == 2) {
					pauseBudget := maxFaulty - p.permanentlyKilledCount()
					if pauseBudget > 1 {
						pauseBudget = 1
					}
					p.pauseLiveSubset(nodes, perm, myID, pauseBudget, 2*time.Second)
				}
			case "cascading_crash_pause", "full_chaos":
				// Staggered crash_stop(f < N/2): permanently kill up to crashLimit <= maxFaulty
				// fixed nodes per trial (1 for N=3/5, 2 for N=7) and keep them dead forever,
				// preserving a strict majority quorum floor(N/2)+1 and leaving room for transient
				// SIGSTOP/SIGCONT freezes without exceeding maxFaulty simultaneous faults.
				crashLimit := maxFaulty - 1
				if crashLimit < 1 {
					crashLimit = 1
				}
				if crashLimit > len(crashPool) {
					crashLimit = len(crashPool)
				}
				for k := 0; k < crashLimit; k++ {
					if phase >= int64(2+3*k) {
						p.applyCrashStop(crashPool[k], maxFaulty)
					}
				}
				// Transient SIGSTOP/SIGCONT freezes on live nodes within remaining fault budget.
				pauseBudget := maxFaulty - p.permanentlyKilledCount()
				p.pauseLiveSubset(nodes, perm, myID, pauseBudget, 1800*time.Millisecond)
			}
		}
	}
}

func (p *Proxy) pauseLiveSubset(nodes []string, perm []int, myID string, budget int, dur time.Duration) {
	if budget <= 0 || p.isPermanentlyKilled(myID) {
		return
	}
	selected := 0
	for _, idx := range perm {
		nid := nodes[idx]
		if p.isPermanentlyKilled(nid) {
			continue
		}
		if nid == myID {
			p.injectPause(dur)
			return
		}
		selected++
		if selected >= budget {
			return
		}
	}
}

func (p *Proxy) injectPause(dur time.Duration) {
	p.mu.Lock()
	if p.childCmd == nil || p.childCmd.Process == nil || p.isCrashed || p.permanentlyKilled[p.nodeID] || p.isPaused {
		p.mu.Unlock()
		return
	}
	pid := p.childCmd.Process.Pid
	p.isPaused = true
	p.mu.Unlock()

	_ = syscall.Kill(-pid, syscall.SIGSTOP)
	p.statMu.Lock()
	p.stats.PausesInjected++
	p.statMu.Unlock()

	timer := time.NewTimer(dur)
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-p.stopCh:
	}

	p.mu.Lock()
	if !p.isCrashed && !p.permanentlyKilled[p.nodeID] && p.childCmd != nil && p.childCmd.Process != nil && p.childCmd.Process.Pid == pid {
		_ = syscall.Kill(-pid, syscall.SIGCONT)
		p.isPaused = false
	}
	p.mu.Unlock()
}

// applyCrashStop enforces crash_stop(f < N/2): tracks permanently killed nodes in
// permanentlyKilled (bounded strictly by maxFaulty = (N-1)/2) and SIGKILLs this
// node's child process permanently if victim == p.nodeID. A killed node is NEVER
// restarted with wiped memory back into voting membership.
func (p *Proxy) applyCrashStop(victim string, maxFaulty int) {
	shouldKillSelf := false
	p.mu.Lock()
	if !p.permanentlyKilled[victim] && len(p.permanentlyKilled) < maxFaulty {
		p.permanentlyKilled[victim] = true
		if victim == p.nodeID && !p.isCrashed {
			p.isCrashed = true
			p.killChildLocked()
			shouldKillSelf = true
		}
	}
	p.mu.Unlock()

	if shouldKillSelf {
		p.statMu.Lock()
		p.stats.CrashesInjected++
		p.statMu.Unlock()
	}
}

func (p *Proxy) handleMaelstromInbound(line []byte) {
	var env Envelope
	if err := json.Unmarshal(line, &env); err == nil {
		bodyType, _ := env.Body["type"].(string)
		if bodyType == "init" {
			nid, _ := env.Body["node_id"].(string)
			var ids []string
			if rawIDs, ok := env.Body["node_ids"].([]interface{}); ok {
				for _, x := range rawIDs {
					if s, ok := x.(string); ok {
						ids = append(ids, s)
					}
				}
			}
			sort.Strings(ids)
			p.mu.Lock()
			p.nodeID = nid
			p.nodeIDs = ids
			p.nodeSet = make(map[string]bool, len(ids))
			for _, id := range ids {
				p.nodeSet[id] = true
			}
			p.mu.Unlock()

			p.rngMu.Lock()
			p.rng = rand.New(rand.NewSource(hashSeed(p.cfg.Seed, p.cfg.Profile, nid)))
			p.rngMu.Unlock()

			p.statMu.Lock()
			p.stats.NodeID = nid
			p.stats.ClusterSize = len(ids)
			p.statMu.Unlock()
		} else if p.isPeerMessage(env.Src, env.Dest) {
			p.statMu.Lock()
			p.stats.ServerMsgsRecv++
			p.statMu.Unlock()
		} else if bodyType == "read" || bodyType == "write" || bodyType == "cas" {
			p.statMu.Lock()
			p.stats.ClientReqs++
			p.statMu.Unlock()
			if msgID, ok := env.Body["msg_id"]; ok {
				key := fmt.Sprintf("%s:%v", env.Src, msgID)
				p.pendMu.Lock()
				p.pendingOps[key] = time.Now()
				p.pendMu.Unlock()
			}
		}
	}
	p.writeToChild(line)
}

func (p *Proxy) flushTelemetry() {
	if p.cfg.TelemetryPath == "" {
		return
	}
	p.statMu.Lock()
	snap := p.stats
	p.statMu.Unlock()

	outPath := p.cfg.TelemetryPath
	if info, err := os.Stat(outPath); err == nil && info.IsDir() {
		name := snap.NodeID
		if name == "" {
			name = fmt.Sprintf("pid-%d", os.Getpid())
		}
		outPath = filepath.Join(outPath, name+".json")
	} else if strings.HasSuffix(outPath, string(os.PathSeparator)) {
		_ = os.MkdirAll(outPath, 0o755)
		name := snap.NodeID
		if name == "" {
			name = fmt.Sprintf("pid-%d", os.Getpid())
		}
		outPath = filepath.Join(outPath, name+".json")
	} else {
		_ = os.MkdirAll(filepath.Dir(outPath), 0o755)
	}

	data, err := json.MarshalIndent(snap, "", "  ")
	if err != nil {
		return
	}
	_ = os.WriteFile(outPath, data, 0o644)
}

func (p *Proxy) shutdown() {
	p.stopOnce.Do(func() {
		close(p.stopCh)
	})
	p.mu.Lock()
	p.killChildLocked()
	p.mu.Unlock()
	p.flushTelemetry()
}

func main() {
	binPath := flag.String("bin", envOrDefault("FAULT_PROXY_BIN", ""), "Path to target node binary")
	profile := flag.String("profile", envOrDefault("FAULT_PROXY_PROFILE", "e0"), "Fault profile: e0|e1|e2|t1_heldout")
	seed := flag.Int64("seed", envInt64OrDefault("FAULT_PROXY_SEED", 42), "Deterministic RNG seed")
	telemetry := flag.String("telemetry", envOrDefault("FAULT_PROXY_TELEMETRY", ""), "Telemetry JSON output file or directory")
	epochNS := flag.Int64("epoch-ns", envInt64OrDefault("FAULT_PROXY_EPOCH_NS", time.Now().UnixNano()), "Shared cluster epoch timestamp in ns")
	flag.Parse()

	if *binPath == "" {
		fmt.Fprintln(os.Stderr, "fault-proxy: --bin or FAULT_PROXY_BIN is required")
		os.Exit(2)
	}

	p := NewProxy(FaultConfig{
		BinPath:       *binPath,
		Profile:       *profile,
		Seed:          *seed,
		TelemetryPath: *telemetry,
		EpochNS:       *epochNS,
	})

	p.mu.Lock()
	if err := p.startChildLocked(); err != nil {
		p.mu.Unlock()
		fmt.Fprintf(os.Stderr, "fault-proxy: failed to start child: %v\n", err)
		os.Exit(1)
	}
	p.mu.Unlock()

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		p.shutdown()
		os.Exit(0)
	}()

	go p.processFaultLoop()

	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := append([]byte(nil), scanner.Bytes()...)
		p.handleMaelstromInbound(line)
	}
	p.shutdown()
}
