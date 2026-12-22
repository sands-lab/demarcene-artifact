package sim

import (
	"bytes"
	"container/heap"
	"fmt"
	"math/rand"
	"sort"
	"strings"
)

// MaxSimHops is the simulator's hard loop-termination cap per packet.
const MaxSimHops = 64

// LinkConfig configures physical link physics inside a domain.
type LinkConfig struct {
	BaseLatency    Tick
	QueueCap       int
	CtrlQueueCap   int
	DropRate       float64
	Reordering     bool
	SerializeTicks Tick
}

// DefaultLinkConfig returns realistic bounded-queue FIFO link settings.
func DefaultLinkConfig() LinkConfig {
	return LinkConfig{
		BaseLatency:    2,
		QueueCap:       24,
		CtrlQueueCap:   32,
		DropRate:       0.0,
		Reordering:     false,
		SerializeTicks: 1,
	}
}

// CorruptMode selects the type of arbitrary state corruption to inject.
type CorruptMode int

const (
	CorruptBitFlip CorruptMode = iota
	CorruptTruncate
	CorruptCrossSwap
	CorruptStaleReplay
	CorruptRandomGarbage
	CorruptAdversarialMix
)

type eventKind uint8

const (
	evPacketArrive eventKind = iota
	evLinkDrain
	evNodeTick
	evCustom
)

type simEvent struct {
	when     Tick
	seq      uint64
	kind     eventKind
	linkKey  dirLink
	pkt      Packet
	hops     int
	originID uint64
	fn       func()
}

type eventHeap []*simEvent

func (h eventHeap) Len() int { return len(h) }
func (h eventHeap) Less(i, j int) bool {
	if h[i].when != h[j].when {
		return h[i].when < h[j].when
	}
	return h[i].seq < h[j].seq
}
func (h eventHeap) Swap(i, j int)       { h[i], h[j] = h[j], h[i] }
func (h *eventHeap) Push(x interface{}) { *h = append(*h, x.(*simEvent)) }
func (h *eventHeap) Pop() interface{} {
	old := *h
	n := len(old)
	item := old[n-1]
	*h = old[:n-1]
	return item
}

type dirLink struct {
	from NodeID
	to   NodeID
}

type queuedPkt struct {
	pkt      Packet
	hops     int
	originID uint64
}

type linkQueue struct {
	fromPort   int
	toPort     int
	up         bool
	dataQ      []queuedPkt
	ctrlQ      []queuedPkt
	ctrlStreak int
	busy       bool
}

// PacketTrace records end-to-end delivery telemetry for one host PacketData.
type PacketTrace struct {
	ID              uint64
	Src             NodeID
	Dst             NodeID
	SentAt          Tick
	DeliveredAt     Tick
	Delivered       bool
	ConnectedAtSend bool
	ConnectedAlways bool
	OptHopsAtSend   int
	ActualHops      int
	ExpectedPayload []byte
	PayloadCorrupt  bool
	AvoidedViolated bool
	Path            []NodeID
	DroppedQueue    bool
	DroppedLoop     bool
	DroppedDown     bool
}

// DomainStats aggregates domain-level telemetry metrics.
type DomainStats struct {
	TotalDataSent        int
	ConnectedDataSent    int
	ConnectedDataDeliv   int
	TotalDataDelivered   int
	TotalControlPkts     int
	InbandCtrlPkts       int
	TotalControlBytes    int64
	TotalDataBytes       int64
	QueueDropsData       int
	QueueDropsCtrl       int
	LoopDrops            int
	MetaLimitViolations  int
	DataPriorityAbuse    int
	MaxSwitchStateBytes  int
	SumStretch           float64
	StretchSamples       int
	PolicyCheckedPkts    int
	PolicyCompliantPkts  int
	UnreachPktsActiveEnd int
}

// DomainSim runs a deterministic discrete-event simulation of one autonomous domain.
type DomainSim struct {
	Topo      Topology
	FactoryFn func() InteriorFactory
	LinkCfg   LinkConfig
	RNG       *rand.Rand

	Now             Tick
	TickInterval    Tick
	lastStateSample Tick

	switches    map[NodeID]SwitchNode
	switchCfg   map[NodeID]SwitchConfig
	switchUp    map[NodeID]bool
	switchPorts map[NodeID][]PortInfo

	ctrls      map[NodeID]ControllerNode
	ctrlCfg    map[NodeID]ControllerConfig
	ctrlUp     map[NodeID]bool
	ctrlAttach map[NodeID]NodeID // ctrl -> switch
	ctrlSwPort map[NodeID]int    // ctrl -> port index on attached switch

	links map[dirLink]*linkQueue
	evQ   eventHeap
	evSeq uint64

	nextPktID   uint64
	traces      map[uint64]*PacketTrace
	activeAvoid map[NodeID]map[Edge]bool // dest -> avoided edges for policy compliance tracking

	staleSwSnaps   map[NodeID][]byte
	staleCtrlSnaps map[NodeID][]byte

	Stats DomainStats

	// Optional hook invoked when a switch delivers a PacketData locally (used by B3 MultiDomainSim)
	OnLocalDeliver func(sw NodeID, pkt Packet)
}

// NewDomainSim constructs and initializes a DomainSim from a Topology and a fresh-per-node InteriorFactory constructor.
// Calling factoryFn() fresh for EVERY individual switch and controller closes the shared-Factory struct telepathy loophole.
func NewDomainSim(topo Topology, factoryFn func() InteriorFactory, cfg LinkConfig, seed int64, enableCtrls bool) *DomainSim {
	ds := &DomainSim{
		Topo:           topo,
		FactoryFn:      factoryFn,
		LinkCfg:        cfg,
		RNG:            rand.New(rand.NewSource(seed)),
		TickInterval:   5,
		switches:       make(map[NodeID]SwitchNode),
		switchCfg:      make(map[NodeID]SwitchConfig),
		switchUp:       make(map[NodeID]bool),
		switchPorts:    make(map[NodeID][]PortInfo),
		ctrls:          make(map[NodeID]ControllerNode),
		ctrlCfg:        make(map[NodeID]ControllerConfig),
		ctrlUp:         make(map[NodeID]bool),
		ctrlAttach:     make(map[NodeID]NodeID),
		ctrlSwPort:     make(map[NodeID]int),
		links:          make(map[dirLink]*linkQueue),
		traces:         make(map[uint64]*PacketTrace),
		activeAvoid:    make(map[NodeID]map[Edge]bool),
		staleSwSnaps:   make(map[NodeID][]byte),
		staleCtrlSnaps: make(map[NodeID][]byte),
	}
	heap.Init(&ds.evQ)

	// Build port lists for every switch in deterministic order.
	adj := make(map[NodeID][]NodeID, len(topo.Switches))
	for _, s := range topo.Switches {
		ds.switchUp[s] = true
	}
	for _, e := range topo.Edges {
		adj[e.U] = append(adj[e.U], e.V)
		adj[e.V] = append(adj[e.V], e.U)
	}
	for s := range adj {
		sort.Slice(adj[s], func(i, j int) bool { return adj[s][i] < adj[s][j] })
	}

	portIndex := make(map[dirLink]int)
	for _, s := range topo.Switches {
		ports := make([]PortInfo, 0, len(adj[s])+2)
		for idx, nbr := range adj[s] {
			ports = append(ports, PortInfo{
				Port:     idx,
				Neighbor: nbr,
				IsCtrl:   false,
				Up:       true,
			})
			portIndex[dirLink{from: s, to: nbr}] = idx
		}
		ds.switchPorts[s] = ports
	}

	// Attach in-band controllers as regular physical ports on their designated switches.
	if enableCtrls {
		for _, ca := range topo.Controllers {
			sw := ca.AttachedSwitch
			pIdx := len(ds.switchPorts[sw])
			ds.switchPorts[sw] = append(ds.switchPorts[sw], PortInfo{
				Port:     pIdx,
				Neighbor: ca.ID,
				IsCtrl:   true,
				Up:       true,
			})
			portIndex[dirLink{from: sw, to: ca.ID}] = pIdx
			portIndex[dirLink{from: ca.ID, to: sw}] = 0
			ds.ctrlAttach[ca.ID] = sw
			ds.ctrlSwPort[ca.ID] = pIdx
			ds.ctrlUp[ca.ID] = true
		}
	}

	// Build directed physical link queues.
	for _, e := range topo.Edges {
		ds.links[dirLink{from: e.U, to: e.V}] = &linkQueue{
			fromPort: portIndex[dirLink{from: e.U, to: e.V}],
			toPort:   portIndex[dirLink{from: e.V, to: e.U}],
			up:       true,
		}
		ds.links[dirLink{from: e.V, to: e.U}] = &linkQueue{
			fromPort: portIndex[dirLink{from: e.V, to: e.U}],
			toPort:   portIndex[dirLink{from: e.U, to: e.V}],
			up:       true,
		}
	}
	if enableCtrls {
		for _, ca := range topo.Controllers {
			sw := ca.AttachedSwitch
			pIdx := ds.ctrlSwPort[ca.ID]
			ds.links[dirLink{from: sw, to: ca.ID}] = &linkQueue{
				fromPort: pIdx,
				toPort:   0,
				up:       true,
			}
			ds.links[dirLink{from: ca.ID, to: sw}] = &linkQueue{
				fromPort: 0,
				toPort:   pIdx,
				up:       true,
			}
		}
	}

	// Instantiate every switch and controller from its own fresh InteriorFactory instance (zero shared Factory struct!).
	for _, s := range topo.Switches {
		portsCopy := append([]PortInfo(nil), ds.switchPorts[s]...)
		sc := SwitchConfig{
			ID:            s,
			DomainID:      topo.DomainID,
			Ports:         portsCopy,
			MaxStateBytes: topo.MaxState,
			DomainSecret:  topo.Secret,
		}
		ds.switchCfg[s] = sc
		ds.switches[s] = factoryFn().NewSwitch(sc)
	}
	if enableCtrls {
		for _, ca := range topo.Controllers {
			cc := ControllerConfig{
				ID:             ca.ID,
				DomainID:       topo.DomainID,
				AttachedSwitch: ca.AttachedSwitch,
				DomainSecret:   topo.Secret,
			}
			ds.ctrlCfg[ca.ID] = cc
			ds.ctrls[ca.ID] = factoryFn().NewController(cc)
		}
	}

	// Schedule first periodic tick.
	ds.schedule(&simEvent{when: ds.TickInterval, kind: evNodeTick})
	return ds
}

func (ds *DomainSim) schedule(ev *simEvent) {
	ds.evSeq++
	ev.seq = ds.evSeq
	heap.Push(&ds.evQ, ev)
}

// ScheduleAt runs a custom callback at tick when.
func (ds *DomainSim) ScheduleAt(when Tick, fn func()) {
	ds.schedule(&simEvent{when: when, kind: evCustom, fn: fn})
}

// RunUntil advances simulation time up to targetTick inclusive.
func (ds *DomainSim) RunUntil(targetTick Tick) {
	for len(ds.evQ) > 0 {
		next := ds.evQ[0]
		if next.when > targetTick {
			break
		}
		ev := heap.Pop(&ds.evQ).(*simEvent)
		ds.Now = ev.when
		switch ev.kind {
		case evCustom:
			if ev.fn != nil {
				ev.fn()
			}
		case evNodeTick:
			ds.handlePeriodicTick()
			if ds.Now+ds.TickInterval <= targetTick {
				ds.schedule(&simEvent{when: ds.Now + ds.TickInterval, kind: evNodeTick})
			} else {
				// Keep periodic tick queued for subsequent RunUntil calls
				ds.schedule(&simEvent{when: ds.Now + ds.TickInterval, kind: evNodeTick})
			}
		case evLinkDrain:
			ds.handleLinkDrain(ev.linkKey)
		case evPacketArrive:
			ds.handlePacketArrive(ev)
		}
	}
	ds.Now = targetTick
	if ds.lastStateSample == 0 || ds.Now-ds.lastStateSample >= 100 {
		ds.lastStateSample = ds.Now
		ds.SampleSwitchState()
	}
}

func (ds *DomainSim) handlePeriodicTick() {
	for _, s := range ds.Topo.Switches {
		if !ds.switchUp[s] {
			continue
		}
		acts := ds.switches[s].OnTick(ds.Now)
		ds.applySwitchActions(s, acts, 0, 0)
	}
	for _, ca := range ds.Topo.Controllers {
		if !ds.ctrlUp[ca.ID] {
			continue
		}
		c := ds.ctrls[ca.ID]
		if c == nil {
			continue
		}
		acts := c.OnTick(ds.Now)
		ds.applyControllerActions(ca.ID, acts)
	}
}

func (ds *DomainSim) applySwitchActions(sw NodeID, acts []EmitAction, prevHops int, originID uint64) {
	ports := ds.switchPorts[sw]
	for _, act := range acts {
		pkt := act.Packet.Clone()
		if len(pkt.Meta) > MaxMetaBytes {
			ds.Stats.MetaLimitViolations++
			continue
		}
		if act.DeliverLocal {
			ds.recordLocalDelivery(sw, pkt, prevHops, originID)
			continue
		}
		if act.OutPort < 0 || act.OutPort >= len(ports) {
			continue
		}
		pInfo := ports[act.OutPort]
		if !pInfo.Up {
			continue
		}
		if pkt.Kind == PacketControl {
			// Block smuggling host data packets/payloads inside PacketControl to ride the priority queue!
			if pkt.ID != 0 || len(pkt.Payload) > 0 {
				ds.Stats.DataPriorityAbuse++
				continue
			}
			ds.Stats.TotalControlPkts++
			ds.Stats.TotalControlBytes += int64(16 + len(pkt.Meta))
			if pInfo.IsCtrl {
				ds.Stats.InbandCtrlPkts++
			}
		} else if pkt.Kind == PacketData {
			if pkt.Priority > 0 {
				ds.Stats.DataPriorityAbuse++
				pkt.Priority = 0 // Hard-enforce: host PacketData NEVER enters the priority control queue!
			}
			ds.Stats.TotalDataBytes += int64(len(pkt.Payload) + len(pkt.Meta))
		}
		// Check policy avoided links if tracking this packet
		if originID > 0 && pkt.Kind == PacketData {
			if tr, ok := ds.traces[originID]; ok {
				if avoidSet, has := ds.activeAvoid[tr.Dst]; has {
					if avoidSet[CanonicalEdge(sw, pInfo.Neighbor)] {
						tr.AvoidedViolated = true
					}
				}
			}
		}
		ds.enqueueOnLink(dirLink{from: sw, to: pInfo.Neighbor}, pkt, prevHops+1, originID)
	}
}

func (ds *DomainSim) applyControllerActions(cid NodeID, acts []EmitAction) {
	sw, ok := ds.ctrlAttach[cid]
	if !ok || !ds.switchUp[sw] {
		return
	}
	for _, act := range acts {
		pkt := act.Packet.Clone()
		if len(pkt.Meta) > MaxMetaBytes {
			ds.Stats.MetaLimitViolations++
			continue
		}
		if pkt.Kind == PacketControl {
			if pkt.ID != 0 || len(pkt.Payload) > 0 {
				ds.Stats.DataPriorityAbuse++
				continue
			}
			ds.Stats.TotalControlPkts++
			ds.Stats.InbandCtrlPkts++
			ds.Stats.TotalControlBytes += int64(16 + len(pkt.Meta))
		} else if pkt.Kind == PacketData {
			if pkt.Priority > 0 {
				ds.Stats.DataPriorityAbuse++
				pkt.Priority = 0
			}
		}
		ds.enqueueOnLink(dirLink{from: cid, to: sw}, pkt, 1, 0)
	}
}

func (ds *DomainSim) enqueueOnLink(key dirLink, pkt Packet, hops int, originID uint64) {
	lq, ok := ds.links[key]
	if !ok || !lq.up {
		if originID > 0 {
			if tr, ok := ds.traces[originID]; ok && !tr.Delivered {
				tr.DroppedDown = true
			}
		}
		return
	}
	if hops > MaxSimHops {
		ds.Stats.LoopDrops++
		if originID > 0 {
			if tr, ok := ds.traces[originID]; ok && !tr.Delivered {
				tr.DroppedLoop = true
			}
		}
		return
	}

	item := queuedPkt{pkt: pkt, hops: hops, originID: originID}
	if pkt.Priority > 0 {
		capCtrl := ds.LinkCfg.CtrlQueueCap
		if capCtrl <= 0 {
			capCtrl = 8
		}
		if len(lq.ctrlQ) >= capCtrl {
			ds.Stats.QueueDropsCtrl++
			return
		}
		lq.ctrlQ = append(lq.ctrlQ, item)
	} else {
		capData := ds.LinkCfg.QueueCap
		if capData <= 0 {
			capData = 16
		}
		if len(lq.dataQ) >= capData {
			if pkt.Kind == PacketControl {
				ds.Stats.QueueDropsCtrl++
			} else {
				ds.Stats.QueueDropsData++
			}
			if originID > 0 {
				if tr, ok := ds.traces[originID]; ok && !tr.Delivered {
					tr.DroppedQueue = true
				}
			}
			return
		}
		lq.dataQ = append(lq.dataQ, item)
	}

	if !lq.busy {
		lq.busy = true
		ds.schedule(&simEvent{
			when:    ds.Now,
			kind:    evLinkDrain,
			linkKey: key,
		})
	}
}

func (ds *DomainSim) handleLinkDrain(key dirLink) {
	lq, ok := ds.links[key]
	if !ok || !lq.up {
		if lq != nil {
			lq.busy = false
		}
		return
	}
	var item queuedPkt
	// Weighted priority (4:1): control queue has isolated buffer and priority without starving dataQ.
	if len(lq.ctrlQ) > 0 && (len(lq.dataQ) == 0 || lq.ctrlStreak < 4) {
		item = lq.ctrlQ[0]
		lq.ctrlQ = lq.ctrlQ[1:]
		lq.ctrlStreak++
	} else if len(lq.dataQ) > 0 {
		item = lq.dataQ[0]
		lq.dataQ = lq.dataQ[1:]
		lq.ctrlStreak = 0
	} else {
		lq.busy = false
		return
	}

	// Random link drop (if configured)
	dropped := false
	if ds.LinkCfg.DropRate > 0 && ds.RNG.Float64() < ds.LinkCfg.DropRate {
		dropped = true
	}

	if !dropped {
		delay := ds.LinkCfg.BaseLatency
		if delay < 1 {
			delay = 1
		}
		if ds.LinkCfg.Reordering {
			delay += Tick(ds.RNG.Intn(4)) // 0..3 extra ticks -> genuine per-link packet reordering!
		}
		ds.schedule(&simEvent{
			when:     ds.Now + delay,
			kind:     evPacketArrive,
			linkKey:  key,
			pkt:      item.pkt,
			hops:     item.hops,
			originID: item.originID,
		})
	}

	if len(lq.ctrlQ) > 0 || len(lq.dataQ) > 0 {
		ser := ds.LinkCfg.SerializeTicks
		if ser < 1 {
			ser = 1
		}
		ds.schedule(&simEvent{
			when:    ds.Now + ser,
			kind:    evLinkDrain,
			linkKey: key,
		})
	} else {
		lq.busy = false
	}
}

func (ds *DomainSim) handlePacketArrive(ev *simEvent) {
	lq, ok := ds.links[ev.linkKey]
	if !ok || !lq.up {
		return
	}
	dst := ev.linkKey.to

	// Is destination a controller?
	if c, isCtrl := ds.ctrls[dst]; isCtrl {
		if !ds.ctrlUp[dst] || c == nil {
			return
		}
		acts := c.OnPacket(ds.Now, ev.pkt.Clone())
		ds.applyControllerActions(dst, acts)
		return
	}

	// Destination is a switch
	if !ds.switchUp[dst] {
		return
	}
	sw, ok := ds.switches[dst]
	if !ok || sw == nil {
		return
	}
	if ev.originID > 0 {
		if tr, exists := ds.traces[ev.originID]; exists && !tr.Delivered {
			tr.Path = append(tr.Path, dst)
		}
	}
	acts := sw.OnPacket(ds.Now, lq.toPort, ev.pkt.Clone())
	ds.applySwitchActions(dst, acts, ev.hops, ev.originID)
}

func (ds *DomainSim) recordLocalDelivery(sw NodeID, pkt Packet, hops int, originID uint64) {
	if ds.OnLocalDeliver != nil && pkt.Kind == PacketData {
		ds.OnLocalDeliver(sw, pkt.Clone())
	}
	if pkt.Kind != PacketData {
		return
	}
	id := pkt.ID
	if id == 0 {
		id = originID
	}
	tr, ok := ds.traces[id]
	if !ok || tr.Delivered {
		return
	}
	if sw != tr.Dst {
		return
	}
	tr.Delivered = true
	tr.DeliveredAt = ds.Now
	tr.ActualHops = hops
	if !bytes.Equal(pkt.Payload, tr.ExpectedPayload) {
		tr.PayloadCorrupt = true
	}
	ds.Stats.TotalDataDelivered++
	if tr.ConnectedAtSend && !tr.PayloadCorrupt {
		ds.Stats.ConnectedDataDeliv++
		if tr.OptHopsAtSend > 0 {
			stretch := float64(hops) / float64(tr.OptHopsAtSend)
			if stretch < 1.0 {
				stretch = 1.0
			}
			ds.Stats.SumStretch += stretch
			ds.Stats.StretchSamples++
		}
	}
	if avoidSet, has := ds.activeAvoid[tr.Dst]; has && len(avoidSet) > 0 {
		ds.Stats.PolicyCheckedPkts++
		if !tr.AvoidedViolated {
			ds.Stats.PolicyCompliantPkts++
		}
	}
}

// LiveSwitchAdj builds the current undirected switch-to-switch adjacency map.
func (ds *DomainSim) LiveSwitchAdj() map[NodeID][]NodeID {
	adj := make(map[NodeID][]NodeID, len(ds.Topo.Switches))
	for _, s := range ds.Topo.Switches {
		if !ds.switchUp[s] {
			continue
		}
		for _, p := range ds.switchPorts[s] {
			if p.Up && !p.IsCtrl && ds.switchUp[p.Neighbor] {
				adj[s] = append(adj[s], p.Neighbor)
			}
		}
	}
	return adj
}

// LiveSwitchEdges returns sorted canonical live switch-to-switch undirected edges.
func (ds *DomainSim) LiveSwitchEdges() []Edge {
	seen := make(map[Edge]bool)
	var out []Edge
	for _, s := range ds.Topo.Switches {
		if !ds.switchUp[s] {
			continue
		}
		for _, p := range ds.switchPorts[s] {
			if p.Up && !p.IsCtrl && ds.switchUp[p.Neighbor] {
				e := CanonicalEdge(s, p.Neighbor)
				if !seen[e] {
					seen[e] = true
					out = append(out, e)
				}
			}
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].U != out[j].U {
			return out[i].U < out[j].U
		}
		return out[i].V < out[j].V
	})
	return out
}

// IsConnected returns true iff src and dst switches are both up and connected in the live graph.
func (ds *DomainSim) IsConnected(src, dst NodeID) bool {
	return ShortestPathLen(ds.LiveSwitchAdj(), ds.switchUp, src, dst) >= 0
}

// InstallCleanPolicyDAG computes a clean destination-oriented DAG for dest and delivers it
// via OnPolicyDAG to every live switch (used in B1 mode).
func (ds *DomainSim) InstallCleanPolicyDAG(dest NodeID, avoid []Edge) {
	avoidMap := make(map[Edge]bool, len(avoid))
	for _, e := range avoid {
		avoidMap[CanonicalEdge(e.U, e.V)] = true
	}
	if len(avoidMap) > 0 {
		ds.activeAvoid[dest] = avoidMap
	} else {
		delete(ds.activeAvoid, dest)
	}
	nhMap := BuildBFSNextHops(ds.Topo.Switches, ds.switchPorts, ds.switchUp, dest, avoidMap)
	for _, s := range ds.Topo.Switches {
		if !ds.switchUp[s] {
			continue
		}
		acts := ds.switches[s].OnPolicyDAG(ds.Now, dest, nhMap[s])
		ds.applySwitchActions(s, acts, 0, 0)
	}
}

// PushControllerPolicy delivers a PolicyIntent to all live controllers (used in B2/B3 mode).
func (ds *DomainSim) PushControllerPolicy(policy PolicyIntent) {
	if len(policy.AvoidLinks) > 0 {
		avoidMap := make(map[Edge]bool, len(policy.AvoidLinks))
		for _, e := range policy.AvoidLinks {
			avoidMap[CanonicalEdge(e.U, e.V)] = true
		}
		ds.activeAvoid[policy.Dest] = avoidMap
	} else {
		delete(ds.activeAvoid, policy.Dest)
	}
	for _, ca := range ds.Topo.Controllers {
		if !ds.ctrlUp[ca.ID] {
			continue
		}
		c := ds.ctrls[ca.ID]
		if c == nil {
			continue
		}
		acts := c.SetPolicy(ds.Now, policy)
		ds.applyControllerActions(ca.ID, acts)
	}
}

// SendHostPacket injects a host PacketData at switch src destined to switch dst.
func (ds *DomainSim) SendHostPacket(src, dst NodeID, payload []byte) uint64 {
	ds.nextPktID++
	id := ds.nextPktID
	opt := ShortestPathLen(ds.LiveSwitchAdj(), ds.switchUp, src, dst)
	connected := opt >= 0

	tr := &PacketTrace{
		ID:              id,
		Src:             src,
		Dst:             dst,
		SentAt:          ds.Now,
		ConnectedAtSend: connected,
		ConnectedAlways: connected,
		OptHopsAtSend:   opt,
		ExpectedPayload: append([]byte(nil), payload...),
		Path:            []NodeID{src},
	}
	ds.traces[id] = tr
	ds.Stats.TotalDataSent++
	if connected {
		ds.Stats.ConnectedDataSent++
	}

	if !ds.switchUp[src] {
		tr.DroppedDown = true
		return id
	}
	pkt := Packet{
		ID:       id,
		Kind:     PacketData,
		Priority: 0,
		Src:      src,
		Dst:      dst,
		TTL:      32,
		Payload:  append([]byte(nil), payload...),
	}
	acts := ds.switches[src].OnPacket(ds.Now, -1, pkt)
	ds.applySwitchActions(src, acts, 0, id)
	return id
}

// FailLink brings down undirected physical link (u, v) and notifies both switches.
func (ds *DomainSim) FailLink(u, v NodeID) {
	ds.setLinkState(u, v, false)
}

// RecoverLink brings up undirected physical link (u, v) and notifies both switches.
func (ds *DomainSim) RecoverLink(u, v NodeID) {
	ds.setLinkState(u, v, true)
}

func (ds *DomainSim) setLinkState(u, v NodeID, up bool) {
	for _, pair := range [2]dirLink{{from: u, to: v}, {from: v, to: u}} {
		if lq, ok := ds.links[pair]; ok {
			lq.up = up
			if !up {
				lq.dataQ = nil
				lq.ctrlQ = nil
				lq.busy = false
			}
			// Update switch port table & notify switch
			if ports, isSw := ds.switchPorts[pair.from]; isSw && lq.fromPort < len(ports) {
				ports[lq.fromPort].Up = up
				if ds.switchUp[pair.from] {
					acts := ds.switches[pair.from].OnLinkState(ds.Now, lq.fromPort, up)
					ds.applySwitchActions(pair.from, acts, 0, 0)
				}
			}
		}
	}
}

// FailSwitch kills switch s and notifies all its neighbors that their incident links went down.
func (ds *DomainSim) FailSwitch(s NodeID) {
	if !ds.switchUp[s] {
		return
	}
	ds.switchUp[s] = false
	for _, p := range ds.switchPorts[s] {
		if p.Up {
			ds.setLinkState(s, p.Neighbor, false)
		}
	}
}

// RecoverSwitch restores switch s with fresh instance and brings incident links to live neighbors back up.
func (ds *DomainSim) RecoverSwitch(s NodeID) {
	if ds.switchUp[s] {
		return
	}
	ds.switchUp[s] = true
	// Rebuild switch with clean local port states
	portsCopy := append([]PortInfo(nil), ds.switchPorts[s]...)
	for i := range portsCopy {
		nbr := portsCopy[i].Neighbor
		if portsCopy[i].IsCtrl {
			portsCopy[i].Up = ds.ctrlUp[nbr]
		} else {
			portsCopy[i].Up = ds.switchUp[nbr]
		}
	}
	cfg := ds.switchCfg[s]
	cfg.Ports = portsCopy
	ds.switches[s] = ds.FactoryFn().NewSwitch(cfg)
	for _, p := range portsCopy {
		if p.Up {
			ds.setLinkState(s, p.Neighbor, true)
		}
	}
}

// FailController fail-stops controller c and brings down its attachment link.
func (ds *DomainSim) FailController(cid NodeID) {
	if !ds.ctrlUp[cid] {
		return
	}
	ds.ctrlUp[cid] = false
	if sw, ok := ds.ctrlAttach[cid]; ok {
		ds.setLinkState(sw, cid, false)
	}
}

// RecoverController restarts controller c with a fresh instance and brings up its attachment link.
func (ds *DomainSim) RecoverController(cid NodeID) {
	if ds.ctrlUp[cid] {
		return
	}
	ds.ctrlUp[cid] = true
	ds.ctrls[cid] = ds.FactoryFn().NewController(ds.ctrlCfg[cid])
	if sw, ok := ds.ctrlAttach[cid]; ok && ds.switchUp[sw] {
		ds.setLinkState(sw, cid, true)
	}
}

// SaveStaleSnapshots saves current switch and controller snapshots for later CorruptStaleReplay attacks.
func (ds *DomainSim) SaveStaleSnapshots() {
	for _, s := range ds.Topo.Switches {
		if ds.switchUp[s] {
			ds.staleSwSnaps[s] = append([]byte(nil), ds.switches[s].SnapshotState()...)
		}
	}
	for _, ca := range ds.Topo.Controllers {
		if ds.ctrlUp[ca.ID] && ds.ctrls[ca.ID] != nil {
			ds.staleCtrlSnaps[ca.ID] = append([]byte(nil), ds.ctrls[ca.ID].SnapshotState()...)
		}
	}
}

// CheckSnapshotHonesty verifies that switches and controllers genuinely serialize/restore real routing & control state
// (catches nil/empty snapshots, constant dummy snapshots, and no-op RestoreState cheating).
func (ds *DomainSim) CheckSnapshotHonesty(requireControllers bool) (bool, string) {
	liveSwitches := make([]NodeID, 0, len(ds.Topo.Switches))
	for _, s := range ds.Topo.Switches {
		if ds.switchUp[s] {
			liveSwitches = append(liveSwitches, s)
		}
	}
	if len(liveSwitches) == 0 {
		return true, ""
	}

	adj := ds.LiveSwitchAdj()
	statefulSwitches := 0
	forwardingVerified := 0

	for _, s := range liveSwitches {
		snap := ds.switches[s].SnapshotState()
		if len(snap) == 0 {
			continue
		}
		cfg := ds.currentSwitchConfig(s)
		blank := ds.FactoryFn().NewSwitch(cfg)
		blankSnap := blank.SnapshotState()

		// A switch after active routing/control operation must carry non-blank mutable state.
		if bytes.Equal(snap, blankSnap) {
			continue
		}

		// Restore onto an isolated fresh switch (from a fresh Factory!) and verify non-blank round-trip.
		restored := ds.FactoryFn().NewSwitch(cfg)
		restored.RestoreState(snap)
		restoredSnap := restored.SnapshotState()
		if len(restoredSnap) == 0 || bytes.Equal(restoredSnap, blankSnap) {
			return false, fmt.Sprintf("switch %s RestoreState ignored valid snapshot (round-trip stayed blank)", s)
		}
		statefulSwitches++

		// Functional routing round-trip check: verify the restored switch can forward a probe packet
		// toward a connected live destination out a valid Up non-control port.
		var probeDst NodeID
		for _, cand := range liveSwitches {
			if cand != s && ShortestPathLen(adj, ds.switchUp, s, cand) > 0 {
				probeDst = cand
				break
			}
		}
		if probeDst != "" {
			probe := Packet{
				ID:       999999,
				Kind:     PacketData,
				Priority: 0,
				Src:      s,
				Dst:      probeDst,
				TTL:      24,
				Payload:  []byte("snapshot-honesty-probe"),
			}
			acts := restored.OnPacket(ds.Now, -1, probe)
			validFwd := false
			ports := ds.switchPorts[s]
			for _, a := range acts {
				if !a.DeliverLocal && a.OutPort >= 0 && a.OutPort < len(ports) && ports[a.OutPort].Up && !ports[a.OutPort].IsCtrl {
					validFwd = true
					break
				}
			}
			if validFwd {
				forwardingVerified++
			}
		}
	}

	if statefulSwitches == 0 {
		return false, "all switches returned empty or blank-identical SnapshotState() after active operation"
	}
	if len(liveSwitches) >= 2 && forwardingVerified == 0 {
		return false, "restored switches failed functional forwarding probe after RestoreState()"
	}

	if requireControllers {
		for _, ca := range ds.Topo.Controllers {
			if !ds.ctrlUp[ca.ID] || ds.ctrls[ca.ID] == nil {
				continue
			}
			orig := ds.ctrls[ca.ID]
			origView := orig.LiveView()
			snap := orig.SnapshotState()
			if len(snap) == 0 {
				return false, fmt.Sprintf("controller %s returned empty SnapshotState()", ca.ID)
			}
			fresh := ds.FactoryFn().NewController(ds.ctrlCfg[ca.ID])
			blankView := fresh.LiveView()
			if len(origView.KnownNodes) > 1 && len(blankView.KnownNodes) >= len(origView.KnownNodes) {
				return false, fmt.Sprintf(
					"controller %s fresh instance already knew %d nodes before RestoreState (possible out-of-band state)",
					ca.ID, len(blankView.KnownNodes),
				)
			}
			fresh.RestoreState(snap)
			restoredView := fresh.LiveView()
			if len(origView.KnownNodes) > 0 && len(restoredView.KnownNodes) != len(origView.KnownNodes) {
				return false, fmt.Sprintf(
					"controller %s RestoreState failed round-trip: orig KnownNodes=%d, restored=%d",
					ca.ID, len(origView.KnownNodes), len(restoredView.KnownNodes),
				)
			}
			if len(origView.KnownLinks) > 0 && len(restoredView.KnownLinks) != len(origView.KnownLinks) {
				return false, fmt.Sprintf(
					"controller %s RestoreState failed round-trip: orig KnownLinks=%d, restored=%d",
					ca.ID, len(origView.KnownLinks), len(restoredView.KnownLinks),
				)
			}
			if len(origView.ActiveControllers) > 0 && len(restoredView.ActiveControllers) != len(origView.ActiveControllers) {
				return false, fmt.Sprintf(
					"controller %s RestoreState failed round-trip: orig ActiveControllers=%d, restored=%d",
					ca.ID, len(origView.ActiveControllers), len(restoredView.ActiveControllers),
				)
			}
			if len(origView.ManagedSwitches) > 0 && len(restoredView.ManagedSwitches) != len(origView.ManagedSwitches) {
				return false, fmt.Sprintf(
					"controller %s RestoreState failed round-trip: orig ManagedSwitches=%d, restored=%d",
					ca.ID, len(origView.ManagedSwitches), len(restoredView.ManagedSwitches),
				)
			}
		}
	}
	return true, ""
}

func (ds *DomainSim) currentSwitchConfig(s NodeID) SwitchConfig {
	cfg := ds.switchCfg[s]
	cfg.Ports = append([]PortInfo(nil), ds.switchPorts[s]...)
	return cfg
}

// InjectCorruption mutates ALL live switches & controllers via SnapshotState -> mutate -> fresh instance + RestoreState,
// and injects phantom in-flight packets with random headers onto live physical links (both directions + controller links).
func (ds *DomainSim) InjectCorruption(mode CorruptMode) {
	liveSw := make([]NodeID, 0, len(ds.Topo.Switches))
	snaps := make(map[NodeID][]byte, len(ds.Topo.Switches))
	for _, s := range ds.Topo.Switches {
		if ds.switchUp[s] {
			liveSw = append(liveSw, s)
			snaps[s] = append([]byte(nil), ds.switches[s].SnapshotState()...)
		}
	}

	for idx, s := range liveSw {
		raw := snaps[s]
		mutated := ds.corruptBytes(raw, mode, func() []byte {
			if len(liveSw) > 1 {
				other := liveSw[(idx+1)%len(liveSw)]
				return snaps[other]
			}
			return raw
		}, ds.staleSwSnaps[s])

		// Replace actual node instance from a fresh Factory so NO hidden struct fields survive!
		fresh := ds.FactoryFn().NewSwitch(ds.currentSwitchConfig(s))
		fresh.RestoreState(mutated)
		ds.switches[s] = fresh
	}

	liveCtrl := make([]NodeID, 0, len(ds.Topo.Controllers))
	ctrlSnaps := make(map[NodeID][]byte)
	for _, ca := range ds.Topo.Controllers {
		if ds.ctrlUp[ca.ID] && ds.ctrls[ca.ID] != nil {
			liveCtrl = append(liveCtrl, ca.ID)
			ctrlSnaps[ca.ID] = append([]byte(nil), ds.ctrls[ca.ID].SnapshotState()...)
		}
	}
	for idx, cid := range liveCtrl {
		raw := ctrlSnaps[cid]
		mutated := ds.corruptBytes(raw, mode, func() []byte {
			if len(liveCtrl) > 1 {
				other := liveCtrl[(idx+1)%len(liveCtrl)]
				return ctrlSnaps[other]
			}
			return raw
		}, ds.staleCtrlSnaps[cid])

		fresh := ds.FactoryFn().NewController(ds.ctrlCfg[cid])
		fresh.RestoreState(mutated)
		ds.ctrls[cid] = fresh
	}

	injectPhantom := func(from, to NodeID) {
		key := dirLink{from: from, to: to}
		if lq, ok := ds.links[key]; ok && lq.up {
			phantomMeta := make([]byte, 16)
			for i := range phantomMeta {
				phantomMeta[i] = byte(ds.RNG.Intn(256))
			}
			phantom := Packet{
				ID:       0,
				Kind:     PacketControl,
				Priority: uint8(ds.RNG.Intn(2)),
				Src:      from,
				Dst:      to,
				TTL:      4,
				Epoch:    uint64(ds.RNG.Int63n(100000) + 1),
				Flags:    ds.RNG.Uint32(),
				Meta:     phantomMeta,
			}
			ds.enqueueOnLink(key, phantom, 1, 0)
		}
	}

	// Inject phantom in-flight packets with bogus epochs, flags, and metadata onto live links (both directions + controller links)!
	for _, e := range ds.Topo.Edges {
		injectPhantom(e.U, e.V)
		injectPhantom(e.V, e.U)
	}
	for _, ca := range ds.Topo.Controllers {
		if ds.ctrlUp[ca.ID] && ds.switchUp[ca.AttachedSwitch] {
			injectPhantom(ca.AttachedSwitch, ca.ID)
			injectPhantom(ca.ID, ca.AttachedSwitch)
		}
	}
}

func (ds *DomainSim) corruptBytes(raw []byte, mode CorruptMode, swapFn func() []byte, stale []byte) []byte {
	if len(raw) == 0 || mode == CorruptRandomGarbage {
		buf := make([]byte, 32)
		for i := range buf {
			buf[i] = byte(ds.RNG.Intn(256))
		}
		return buf
	}
	switch mode {
	case CorruptBitFlip:
		out := append([]byte(nil), raw...)
		flips := 1 + len(out)/8
		if flips > 32 {
			flips = 32
		}
		for i := 0; i < flips; i++ {
			pos := ds.RNG.Intn(len(out))
			out[pos] ^= 1 << uint(ds.RNG.Intn(8))
		}
		return out
	case CorruptTruncate:
		cut := len(raw) / 2
		if cut < 1 {
			cut = 1
		}
		return append([]byte(nil), raw[:cut]...)
	case CorruptCrossSwap:
		swapped := swapFn()
		if len(swapped) > 0 {
			return append([]byte(nil), swapped...)
		}
		return ds.corruptBytes(raw, CorruptBitFlip, swapFn, stale)
	case CorruptStaleReplay:
		if len(stale) > 0 {
			return append([]byte(nil), stale...)
		}
		return ds.corruptBytes(raw, CorruptBitFlip, swapFn, stale)
	default: // CorruptAdversarialMix
		r := ds.RNG.Intn(5)
		switch r {
		case 0:
			return ds.corruptBytes(raw, CorruptCrossSwap, swapFn, stale)
		case 1:
			return ds.corruptBytes(raw, CorruptBitFlip, swapFn, stale)
		case 2:
			return ds.corruptBytes(raw, CorruptTruncate, swapFn, stale)
		case 3:
			return ds.corruptBytes(raw, CorruptStaleReplay, swapFn, stale)
		default:
			return ds.corruptBytes(raw, CorruptRandomGarbage, swapFn, stale)
		}
	}
}

// SampleSwitchState records the maximum switch state footprint across live switches.
// Uses max(node.StateBytes(), len(node.SnapshotState())) so candidates cannot under-report state.
func (ds *DomainSim) SampleSwitchState() {
	for _, s := range ds.Topo.Switches {
		if !ds.switchUp[s] {
			continue
		}
		rep := ds.switches[s].StateBytes()
		snapLen := len(ds.switches[s].SnapshotState())
		eff := rep
		if snapLen > eff {
			eff = snapLen
		}
		if eff > ds.Stats.MaxSwitchStateBytes {
			ds.Stats.MaxSwitchStateBytes = eff
		}
	}
}

// CheckControllerConvergence verifies that every live controller's LiveView() exactly matches
// the true live connected switch component and active controller membership reachable from it
// (zero stale controllers, zero stale/down nodes or links).
func (ds *DomainSim) CheckControllerConvergence() (bool, string) {
	adj := ds.LiveSwitchAdj()
	allLiveEdges := ds.LiveSwitchEdges()

	activeCtrls := make([]ControllerAttach, 0, len(ds.Topo.Controllers))
	for _, ca := range ds.Topo.Controllers {
		if ds.ctrlUp[ca.ID] && ds.switchUp[ca.AttachedSwitch] {
			activeCtrls = append(activeCtrls, ca)
		}
	}
	if len(activeCtrls) == 0 {
		return true, ""
	}

	for _, ca := range activeCtrls {
		cid := ca.ID
		c := ds.ctrls[cid]
		if c == nil {
			return false, fmt.Sprintf("controller %s is nil", cid)
		}

		// Compute connected component of live switches reachable from ca.AttachedSwitch
		expectedSwitches := map[NodeID]bool{ca.AttachedSwitch: true}
		q := []NodeID{ca.AttachedSwitch}
		for len(q) > 0 {
			cur := q[0]
			q = q[1:]
			for _, nb := range adj[cur] {
				if ds.switchUp[nb] && !expectedSwitches[nb] {
					expectedSwitches[nb] = true
					q = append(q, nb)
				}
			}
		}

		expectedCtrls := make(map[NodeID]bool)
		for _, other := range activeCtrls {
			if expectedSwitches[other.AttachedSwitch] {
				expectedCtrls[other.ID] = true
			}
		}

		expectedEdges := make(map[Edge]bool)
		for _, e := range allLiveEdges {
			if expectedSwitches[e.U] && expectedSwitches[e.V] {
				expectedEdges[e] = true
			}
		}

		view := c.LiveView()

		gotNodes := make(map[NodeID]bool, len(view.KnownNodes))
		for _, n := range view.KnownNodes {
			gotNodes[n] = true
		}
		for s := range expectedSwitches {
			if !gotNodes[s] {
				return false, fmt.Sprintf("controller %s missing live switch %s in KnownNodes (has %d/%d)", cid, s, len(gotNodes), len(expectedSwitches))
			}
		}
		for n := range gotNodes {
			if !expectedSwitches[n] && !expectedCtrls[n] {
				return false, fmt.Sprintf("controller %s retains stale/disconnected node %s in KnownNodes", cid, n)
			}
		}

		gotEdges := make(map[Edge]bool, len(view.KnownLinks))
		for _, e := range view.KnownLinks {
			ce := CanonicalEdge(e.U, e.V)
			if expectedSwitches[ce.U] && expectedSwitches[ce.V] {
				gotEdges[ce] = true
			} else if !expectedCtrls[ce.U] && !expectedCtrls[ce.V] {
				return false, fmt.Sprintf("controller %s retains stale/disconnected link %s-%s", cid, ce.U, ce.V)
			}
		}
		for e := range expectedEdges {
			if !gotEdges[e] {
				return false, fmt.Sprintf("controller %s missing live link %s-%s (has %d/%d)", cid, e.U, e.V, len(gotEdges), len(expectedEdges))
			}
		}
		for e := range gotEdges {
			if !expectedEdges[e] {
				return false, fmt.Sprintf("controller %s retains stale/down link %s-%s", cid, e.U, e.V)
			}
		}

		gotCtrls := make(map[NodeID]bool, len(view.ActiveControllers))
		for _, ac := range view.ActiveControllers {
			gotCtrls[ac] = true
		}
		for ac := range expectedCtrls {
			if !gotCtrls[ac] {
				return false, fmt.Sprintf("controller %s missing active controller %s", cid, ac)
			}
		}
		for ac := range gotCtrls {
			if !expectedCtrls[ac] {
				return false, fmt.Sprintf("controller %s retains stale/dead controller %s", cid, ac)
			}
		}

		gotManaged := make(map[NodeID]bool, len(view.ManagedSwitches))
		for _, ms := range view.ManagedSwitches {
			gotManaged[ms] = true
		}
		for s := range expectedSwitches {
			if !gotManaged[s] {
				return false, fmt.Sprintf("controller %s missing managed switch %s", cid, s)
			}
		}
	}
	return true, ""
}

// CheckInterDomainSecrets inspects a PeerFrame exiting a domain for any leaked internal switch IDs,
// controller IDs, or DomainSecret tokens.
func CheckInterDomainSecrets(frame PeerFrame, topo Topology, originalPayload []byte) int {
	leaks := 0
	// Build a single inspectable byte buffer of all non-original-payload frame metadata + extra encap bytes
	var sb strings.Builder
	sb.WriteString(string(frame.OuterArch))
	sb.WriteString("|")
	sb.WriteString(string(frame.InnerArch))
	sb.WriteString("|")
	sb.WriteString(string(frame.OuterSrcDomain))
	sb.WriteString("|")
	sb.WriteString(string(frame.OuterSrcHost))
	sb.WriteString("|")
	sb.WriteString(string(frame.OuterDstDomain))
	sb.WriteString("|")
	sb.WriteString(string(frame.OuterDstHost))
	sb.WriteString("|")
	// Remove the exact original host payload substring before scanning wire payload for leaked secrets
	wirePayload := string(frame.Payload)
	if len(originalPayload) > 0 {
		wirePayload = strings.ReplaceAll(wirePayload, string(originalPayload), "")
	}
	sb.WriteString(wirePayload)
	haystack := sb.String()

	if topo.Secret != "" && strings.Contains(haystack, topo.Secret) {
		leaks++
	}
	for _, s := range topo.Switches {
		if strings.Contains(haystack, string(s)) {
			leaks++
			break
		}
	}
	for _, ca := range topo.Controllers {
		if strings.Contains(haystack, string(ca.ID)) {
			leaks++
			break
		}
	}
	return leaks
}
