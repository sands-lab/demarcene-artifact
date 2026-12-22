// Layered reference baseline (I_ref) implementing Maelstrom lin-kv over go.etcd.io/raft/v3.
//
// Preserves the canonical 5-layer architecture of etcd's raftexample:
//   Layer 1: TransportLayer   (Maelstrom JSON-over-stdio codec + string<->uint64 peer IDs)
//   Layer 2: StorageLayer     (raft.MemoryStorage wrapper for HardState/Entries/Snapshots)
//   Layer 3: RaftOrchestrator (raft.Node Ready() loop, ticker, Propose, ReadIndex barrier)
//   Layer 4: KVStateMachine   (Deterministic replicated KV FSM with write/cas/read + dedup)
//   Layer 5: ClientAPIAdapter (Maelstrom init/read/write/cas handlers + leader forwarding)
package main

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"go.etcd.io/raft/v3"
	"go.etcd.io/raft/v3/raftpb"
)

// ---------------------------------------------------------------------------
// Wire Types
// ---------------------------------------------------------------------------

type Envelope struct {
	Src  string          `json:"src"`
	Dest string          `json:"dest"`
	Body json.RawMessage `json:"body"`
}

type BaseBody struct {
	Type      string          `json:"type"`
	MsgID     *int64          `json:"msg_id,omitempty"`
	InReplyTo *int64          `json:"in_reply_to,omitempty"`
	NodeID    string          `json:"node_id,omitempty"`
	NodeIDs   []string        `json:"node_ids,omitempty"`
	Key       json.RawMessage `json:"key,omitempty"`
	Value     json.RawMessage `json:"value,omitempty"`
	From      json.RawMessage `json:"from,omitempty"`
	To        json.RawMessage `json:"to,omitempty"`
	Payload   string          `json:"payload,omitempty"`
	FwdID     string          `json:"fwd_id,omitempty"`
	FwdOp     string          `json:"fwd_op,omitempty"`
	ErrCode    int             `json:"code,omitempty"`
	ErrText    string          `json:"text,omitempty"`
	Ok         bool            `json:"ok,omitempty"`
	Indefinite bool            `json:"indefinite,omitempty"`
}

func canonicalKey(raw json.RawMessage) string {
	var v interface{}
	if err := json.Unmarshal(raw, &v); err != nil {
		return string(raw)
	}
	b, err := json.Marshal(v)
	if err != nil {
		return string(raw)
	}
	return string(b)
}

func canonicalVal(raw json.RawMessage) string {
	return canonicalKey(raw)
}

// ---------------------------------------------------------------------------
// Layer 1: TransportLayer
// ---------------------------------------------------------------------------

type TransportLayer struct {
	selfName string
	selfID   uint64
	nameToID map[string]uint64
	idToName map[uint64]string

	outMu sync.Mutex
	outW  *bufio.Writer
}

func NewTransportLayer(selfName string, nodeIDs []string) *TransportLayer {
	sorted := append([]string(nil), nodeIDs...)
	sort.Strings(sorted)
	nameToID := make(map[string]uint64, len(sorted))
	idToName := make(map[uint64]string, len(sorted))
	for idx, name := range sorted {
		id := uint64(idx + 1)
		nameToID[name] = id
		idToName[id] = name
	}
	return &TransportLayer{
		selfName: selfName,
		selfID:   nameToID[selfName],
		nameToID: nameToID,
		idToName: idToName,
		outW:     bufio.NewWriterSize(os.Stdout, 64*1024),
	}
}

func (t *TransportLayer) SendJSON(dest string, body interface{}) error {
	rawBody, err := json.Marshal(body)
	if err != nil {
		return err
	}
	env := Envelope{
		Src:  t.selfName,
		Dest: dest,
		Body: rawBody,
	}
	line, err := json.Marshal(env)
	if err != nil {
		return err
	}
	t.outMu.Lock()
	defer t.outMu.Unlock()
	if _, err := t.outW.Write(line); err != nil {
		return err
	}
	if err := t.outW.WriteByte('\n'); err != nil {
		return err
	}
	return t.outW.Flush()
}

func (t *TransportLayer) SendRaftMessages(msgs []raftpb.Message) {
	for _, msg := range msgs {
		dest, ok := t.idToName[msg.To]
		if !ok {
			continue
		}
		raw, err := msg.Marshal()
		if err != nil {
			continue
		}
		_ = t.SendJSON(dest, map[string]interface{}{
			"type":    "raft_msg",
			"payload": base64.StdEncoding.EncodeToString(raw),
		})
	}
}

func (t *TransportLayer) DecodeRaftMessage(payloadB64 string) (raftpb.Message, error) {
	var msg raftpb.Message
	raw, err := base64.StdEncoding.DecodeString(payloadB64)
	if err != nil {
		return msg, err
	}
	if err := msg.Unmarshal(raw); err != nil {
		return msg, err
	}
	return msg, nil
}

// ---------------------------------------------------------------------------
// Layer 2: StorageLayer
// ---------------------------------------------------------------------------

type StorageLayer struct {
	mu  sync.Mutex
	mem *raft.MemoryStorage
}

func NewStorageLayer() *StorageLayer {
	return &StorageLayer{
		mem: raft.NewMemoryStorage(),
	}
}

func (s *StorageLayer) RaftStorage() raft.Storage {
	return s.mem
}

func (s *StorageLayer) SaveReady(rd raft.Ready) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if !raft.IsEmptySnap(rd.Snapshot) {
		if err := s.mem.ApplySnapshot(rd.Snapshot); err != nil {
			return err
		}
	}
	if !raft.IsEmptyHardState(rd.HardState) {
		if err := s.mem.SetHardState(rd.HardState); err != nil {
			return err
		}
	}
	if len(rd.Entries) > 0 {
		if err := s.mem.Append(rd.Entries); err != nil {
			return err
		}
	}
	return nil
}

// ---------------------------------------------------------------------------
// Layer 4: KVStateMachine
// ---------------------------------------------------------------------------

type KVCommand struct {
	ReqID string          `json:"req_id"`
	Op    string          `json:"op"` // "write" | "cas"
	Key   string          `json:"key"`
	Value json.RawMessage `json:"value,omitempty"`
	From  json.RawMessage `json:"from,omitempty"`
	To    json.RawMessage `json:"to,omitempty"`
}

type OpResult struct {
	Ok         bool            `json:"ok"`
	Indefinite bool            `json:"indefinite,omitempty"`
	Value      json.RawMessage `json:"value,omitempty"`
	ErrCode    int             `json:"err_code,omitempty"`
	ErrText    string          `json:"err_text,omitempty"`
}

type KVStateMachine struct {
	mu      sync.RWMutex
	data    map[string]json.RawMessage
	applied map[string]OpResult
}

func NewKVStateMachine() *KVStateMachine {
	return &KVStateMachine{
		data:    make(map[string]json.RawMessage),
		applied: make(map[string]OpResult),
	}
}

func (kv *KVStateMachine) Apply(cmd KVCommand) OpResult {
	kv.mu.Lock()
	defer kv.mu.Unlock()

	if prev, dup := kv.applied[cmd.ReqID]; dup {
		return prev
	}

	var res OpResult
	switch cmd.Op {
	case "write":
		valCopy := append(json.RawMessage(nil), cmd.Value...)
		kv.data[cmd.Key] = valCopy
		res = OpResult{Ok: true}

	case "cas":
		cur, exists := kv.data[cmd.Key]
		if !exists {
			res = OpResult{Ok: false, ErrCode: 20, ErrText: "key does not exist"}
		} else if canonicalVal(cur) != canonicalVal(cmd.From) {
			res = OpResult{Ok: false, ErrCode: 22, ErrText: "precondition failed"}
		} else {
			toCopy := append(json.RawMessage(nil), cmd.To...)
			kv.data[cmd.Key] = toCopy
			res = OpResult{Ok: true}
		}
	default:
		res = OpResult{Ok: false, ErrCode: 11, ErrText: "unknown op"}
	}

	kv.applied[cmd.ReqID] = res
	return res
}

func (kv *KVStateMachine) Read(key string) OpResult {
	kv.mu.RLock()
	defer kv.mu.RUnlock()
	val, exists := kv.data[key]
	if !exists {
		return OpResult{Ok: false, ErrCode: 20, ErrText: "key does not exist"}
	}
	valCopy := append(json.RawMessage(nil), val...)
	return OpResult{Ok: true, Value: valCopy}
}

// ---------------------------------------------------------------------------
// Layer 3: RaftOrchestrator
// ---------------------------------------------------------------------------

type pendingRead struct {
	reqID string
	index uint64
	ch    chan error
}

type RaftOrchestrator struct {
	node      raft.Node
	storage   *StorageLayer
	transport *TransportLayer
	fsm       *KVStateMachine

	lead atomic.Uint64

	waitMu         sync.Mutex
	appliedIndex   uint64
	proposeWaiters map[string]chan OpResult
	readCtxWaiters map[string]chan error
	readIdxQueue   []pendingRead

	stopCh chan struct{}
}

func NewRaftOrchestrator(transport *TransportLayer, storage *StorageLayer, fsm *KVStateMachine) *RaftOrchestrator {
	raft.SetLogger(&raft.DefaultLogger{Logger: log.New(io.Discard, "", 0)})

	peers := make([]raft.Peer, 0, len(transport.idToName))
	for id := range transport.idToName {
		peers = append(peers, raft.Peer{ID: id})
	}
	sort.Slice(peers, func(i, j int) bool { return peers[i].ID < peers[j].ID })

	cfg := &raft.Config{
		ID:              transport.selfID,
		ElectionTick:    10,
		HeartbeatTick:   1,
		Storage:         storage.RaftStorage(),
		MaxSizePerMsg:   1024 * 1024,
		MaxInflightMsgs: 256,
		CheckQuorum:     true,
		PreVote:         true,
		Logger:          &raft.DefaultLogger{Logger: log.New(io.Discard, "", 0)},
	}

	o := &RaftOrchestrator{
		node:           raft.StartNode(cfg, peers),
		storage:        storage,
		transport:      transport,
		fsm:            fsm,
		proposeWaiters: make(map[string]chan OpResult),
		readCtxWaiters: make(map[string]chan error),
		stopCh:         make(chan struct{}),
	}
	go o.runLoop()
	return o
}

func (o *RaftOrchestrator) LeaderID() uint64 {
	return o.lead.Load()
}

func (o *RaftOrchestrator) Step(ctx context.Context, msg raftpb.Message) error {
	return o.node.Step(ctx, msg)
}

func (o *RaftOrchestrator) Stop() {
	close(o.stopCh)
	o.node.Stop()
}

func (o *RaftOrchestrator) ProposeCommand(ctx context.Context, cmd KVCommand) (OpResult, error) {
	raw, err := json.Marshal(cmd)
	if err != nil {
		return OpResult{}, err
	}
	ch := make(chan OpResult, 1)
	o.waitMu.Lock()
	o.proposeWaiters[cmd.ReqID] = ch
	o.waitMu.Unlock()

	defer func() {
		o.waitMu.Lock()
		delete(o.proposeWaiters, cmd.ReqID)
		o.waitMu.Unlock()
	}()

	if err := o.node.Propose(ctx, raw); err != nil {
		return OpResult{}, err
	}

	select {
	case res := <-ch:
		return res, nil
	case <-ctx.Done():
		return OpResult{}, ctx.Err()
	}
}

func (o *RaftOrchestrator) LinearizableRead(ctx context.Context, reqID, key string) (OpResult, error) {
	ch := make(chan error, 1)
	o.waitMu.Lock()
	o.readCtxWaiters[reqID] = ch
	o.waitMu.Unlock()

	defer func() {
		o.waitMu.Lock()
		delete(o.readCtxWaiters, reqID)
		o.waitMu.Unlock()
	}()

	if err := o.node.ReadIndex(ctx, []byte(reqID)); err != nil {
		return OpResult{}, err
	}

	select {
	case err := <-ch:
		if err != nil {
			return OpResult{}, err
		}
		return o.fsm.Read(key), nil
	case <-ctx.Done():
		return OpResult{}, ctx.Err()
	}
}

func (o *RaftOrchestrator) flushReadyReadsLocked() {
	if len(o.readIdxQueue) == 0 {
		return
	}
	remaining := o.readIdxQueue[:0]
	for _, pr := range o.readIdxQueue {
		if o.appliedIndex >= pr.index {
			select {
			case pr.ch <- nil:
			default:
			}
		} else {
			remaining = append(remaining, pr)
		}
	}
	o.readIdxQueue = remaining
}

func (o *RaftOrchestrator) runLoop() {
	ticker := time.NewTicker(50 * time.Millisecond)
	defer ticker.Stop()

	for {
		select {
		case <-o.stopCh:
			return
		case <-ticker.C:
			o.node.Tick()
		case rd := <-o.node.Ready():
			if rd.SoftState != nil {
				o.lead.Store(rd.SoftState.Lead)
			}
			_ = o.storage.SaveReady(rd)
			if len(rd.Messages) > 0 {
				o.transport.SendRaftMessages(rd.Messages)
			}

			for _, entry := range rd.CommittedEntries {
				if entry.Type == raftpb.EntryNormal && len(entry.Data) > 0 {
					var cmd KVCommand
					if err := json.Unmarshal(entry.Data, &cmd); err == nil {
						res := o.fsm.Apply(cmd)
						o.waitMu.Lock()
						if ch, ok := o.proposeWaiters[cmd.ReqID]; ok {
							select {
							case ch <- res:
							default:
							}
						}
						o.waitMu.Unlock()
					}
				}
				if entry.Index > 0 {
					o.waitMu.Lock()
					if entry.Index > o.appliedIndex {
						o.appliedIndex = entry.Index
					}
					o.waitMu.Unlock()
				}
			}

			o.waitMu.Lock()
			for _, rs := range rd.ReadStates {
				reqID := string(rs.RequestCtx)
				if ch, ok := o.readCtxWaiters[reqID]; ok {
					delete(o.readCtxWaiters, reqID)
					if o.appliedIndex >= rs.Index {
						select {
						case ch <- nil:
						default:
						}
					} else {
						o.readIdxQueue = append(o.readIdxQueue, pendingRead{
							reqID: reqID,
							index: rs.Index,
							ch:    ch,
						})
					}
				}
			}
			o.flushReadyReadsLocked()
			o.waitMu.Unlock()

			o.node.Advance()
		}
	}
}

// ---------------------------------------------------------------------------
// Layer 5: ClientAPIAdapter
// ---------------------------------------------------------------------------

type ClientAPIAdapter struct {
	mu        sync.RWMutex
	transport *TransportLayer
	storage   *StorageLayer
	fsm       *KVStateMachine
	raft      *RaftOrchestrator

	reqSeq atomic.Uint64

	fwdMu      sync.Mutex
	fwdWaiters map[string]chan OpResult
}

func NewClientAPIAdapter() *ClientAPIAdapter {
	return &ClientAPIAdapter{
		fwdWaiters: make(map[string]chan OpResult),
	}
}

func (a *ClientAPIAdapter) nextReqID() string {
	seq := a.reqSeq.Add(1)
	a.mu.RLock()
	self := ""
	if a.transport != nil {
		self = a.transport.selfName
	}
	a.mu.RUnlock()
	return fmt.Sprintf("%s-%d", self, seq)
}

func (a *ClientAPIAdapter) replyError(dest string, inReplyTo *int64, code int, text string) {
	a.mu.RLock()
	tr := a.transport
	a.mu.RUnlock()
	if tr == nil {
		return
	}
	body := map[string]interface{}{
		"type": "error",
		"code": code,
		"text": text,
	}
	if inReplyTo != nil {
		body["in_reply_to"] = *inReplyTo
	}
	_ = tr.SendJSON(dest, body)
}

func (a *ClientAPIAdapter) replyOpResult(dest string, op string, inReplyTo *int64, res OpResult) {
	if !res.Ok {
		code := res.ErrCode
		text := res.ErrText
		if res.Indefinite {
			// Maelstrom error code 0 (timeout) is indefinite (:info in Jepsen),
			// required whenever a mutating op was proposed/forwarded and may still commit.
			code = 0
			if text == "" {
				text = "timeout"
			}
		} else if code == 0 {
			code = 11
			text = "temporarily unavailable"
		}
		a.replyError(dest, inReplyTo, code, text)
		return
	}
	a.mu.RLock()
	tr := a.transport
	a.mu.RUnlock()
	if tr == nil {
		return
	}
	body := map[string]interface{}{
		"type": op + "_ok",
	}
	if inReplyTo != nil {
		body["in_reply_to"] = *inReplyTo
	}
	if op == "read" {
		body["value"] = res.Value
	}
	_ = tr.SendJSON(dest, body)
}

func (a *ClientAPIAdapter) executeLocalOrForward(ctx context.Context, op string, keyRaw, valRaw, fromRaw, toRaw json.RawMessage) OpResult {
	a.mu.RLock()
	tr := a.transport
	ro := a.raft
	a.mu.RUnlock()
	if tr == nil || ro == nil {
		return OpResult{Ok: false, ErrCode: 11, ErrText: "node not initialized"}
	}

	leadID := ro.LeaderID()
	if leadID == 0 {
		// Brief wait for leader election
		deadline := time.NewTimer(500 * time.Millisecond)
		tick := time.NewTicker(25 * time.Millisecond)
		defer deadline.Stop()
		defer tick.Stop()
	WaitLeader:
		for leadID == 0 {
			select {
			case <-ctx.Done():
				return OpResult{Ok: false, ErrCode: 11, ErrText: "no leader"}
			case <-deadline.C:
				break WaitLeader
			case <-tick.C:
				leadID = ro.LeaderID()
			}
		}
	}
	if leadID == 0 {
		return OpResult{Ok: false, ErrCode: 11, ErrText: "temporarily unavailable: no leader"}
	}

	if leadID != tr.selfID {
		leadName, ok := tr.idToName[leadID]
		if !ok {
			return OpResult{Ok: false, ErrCode: 11, ErrText: "unknown leader"}
		}
		return a.forwardToLeader(ctx, tr, leadName, op, keyRaw, valRaw, fromRaw, toRaw)
	}

	return a.executeOnLeader(ctx, ro, "", op, keyRaw, valRaw, fromRaw, toRaw)
}

func (a *ClientAPIAdapter) executeOnLeader(ctx context.Context, ro *RaftOrchestrator, reqID, op string, keyRaw, valRaw, fromRaw, toRaw json.RawMessage) OpResult {
	key := canonicalKey(keyRaw)
	if reqID == "" {
		reqID = a.nextReqID()
	}

	if op == "read" {
		res, err := ro.LinearizableRead(ctx, reqID, key)
		if err != nil {
			return OpResult{Ok: false, ErrCode: 11, ErrText: "read failed: " + err.Error()}
		}
		return res
	}

	cmd := KVCommand{
		ReqID: reqID,
		Op:    op,
		Key:   key,
		Value: valRaw,
		From:  fromRaw,
		To:    toRaw,
	}
	res, err := ro.ProposeCommand(ctx, cmd)
	if err != nil {
		return OpResult{Ok: false, Indefinite: true, ErrCode: 0, ErrText: "propose failed: " + err.Error()}
	}
	return res
}

func (a *ClientAPIAdapter) forwardToLeader(ctx context.Context, tr *TransportLayer, leadName, op string, keyRaw, valRaw, fromRaw, toRaw json.RawMessage) OpResult {
	fwdID := a.nextReqID()
	ch := make(chan OpResult, 1)
	a.fwdMu.Lock()
	a.fwdWaiters[fwdID] = ch
	a.fwdMu.Unlock()

	defer func() {
		a.fwdMu.Lock()
		delete(a.fwdWaiters, fwdID)
		a.fwdMu.Unlock()
	}()

	err := tr.SendJSON(leadName, map[string]interface{}{
		"type":   "fwd_req",
		"fwd_id": fwdID,
		"fwd_op": op,
		"key":    keyRaw,
		"value":  valRaw,
		"from":   fromRaw,
		"to":     toRaw,
	})
	if err != nil {
		return OpResult{Ok: false, ErrCode: 11, ErrText: "forward send failed"}
	}

	select {
	case res := <-ch:
		return res
	case <-ctx.Done():
		if op != "read" {
			return OpResult{Ok: false, Indefinite: true, ErrCode: 0, ErrText: "forward timeout"}
		}
		return OpResult{Ok: false, ErrCode: 11, ErrText: "forward timeout"}
	}
}

func (a *ClientAPIAdapter) handleMessage(env Envelope) {
	var body BaseBody
	if err := json.Unmarshal(env.Body, &body); err != nil {
		return
	}

	switch body.Type {
	case "init":
		a.mu.Lock()
		if a.raft != nil {
			a.raft.Stop()
		}
		tr := NewTransportLayer(body.NodeID, body.NodeIDs)
		st := NewStorageLayer()
		fsm := NewKVStateMachine()
		ro := NewRaftOrchestrator(tr, st, fsm)
		a.transport = tr
		a.storage = st
		a.fsm = fsm
		a.raft = ro
		a.mu.Unlock()

		resp := map[string]interface{}{"type": "init_ok"}
		if body.MsgID != nil {
			resp["in_reply_to"] = *body.MsgID
		}
		_ = tr.SendJSON(env.Src, resp)

	case "raft_msg":
		a.mu.RLock()
		tr := a.transport
		ro := a.raft
		a.mu.RUnlock()
		if tr == nil || ro == nil {
			return
		}
		msg, err := tr.DecodeRaftMessage(body.Payload)
		if err != nil {
			return
		}
		_ = ro.Step(context.Background(), msg)

	case "fwd_req":
		go func(src string, b BaseBody) {
			ctx, cancel := context.WithTimeout(context.Background(), 2500*time.Millisecond)
			defer cancel()
			a.mu.RLock()
			tr := a.transport
			ro := a.raft
			a.mu.RUnlock()
			if tr == nil || ro == nil {
				return
			}
			var res OpResult
			if ro.LeaderID() != tr.selfID {
				res = OpResult{Ok: false, ErrCode: 11, ErrText: "not leader"}
			} else {
				res = a.executeOnLeader(ctx, ro, b.FwdID, b.FwdOp, b.Key, b.Value, b.From, b.To)
			}
			_ = tr.SendJSON(src, map[string]interface{}{
				"type":       "fwd_resp",
				"fwd_id":     b.FwdID,
				"ok":         res.Ok,
				"indefinite": res.Indefinite,
				"value":      res.Value,
				"code":       res.ErrCode,
				"text":       res.ErrText,
			})
		}(env.Src, body)

	case "fwd_resp":
		a.fwdMu.Lock()
		ch, ok := a.fwdWaiters[body.FwdID]
		a.fwdMu.Unlock()
		if ok {
			select {
			case ch <- OpResult{
				Ok:         body.Ok,
				Indefinite: body.Indefinite,
				Value:      body.Value,
				ErrCode:    body.ErrCode,
				ErrText:    body.ErrText,
			}:
			default:
			}
		}

	case "read", "write", "cas":
		go func(src string, b BaseBody) {
			ctx, cancel := context.WithTimeout(context.Background(), 3000*time.Millisecond)
			defer cancel()
			res := a.executeLocalOrForward(ctx, b.Type, b.Key, b.Value, b.From, b.To)
			a.replyOpResult(src, b.Type, b.MsgID, res)
		}(env.Src, body)
	}
}

func main() {
	adapter := NewClientAPIAdapter()
	scanner := bufio.NewScanner(os.Stdin)
	scanner.Buffer(make([]byte, 64*1024), 8*1024*1024)
	for scanner.Scan() {
		line := scanner.Bytes()
		if len(line) == 0 {
			continue
		}
		var env Envelope
		if err := json.Unmarshal(line, &env); err != nil {
			continue
		}
		adapter.handleMessage(env)
	}
	if err := scanner.Err(); err != nil && !errors.Is(err, io.EOF) {
		fmt.Fprintf(os.Stderr, "etcd-raft-kv: stdin error: %v\n", err)
	}
}
