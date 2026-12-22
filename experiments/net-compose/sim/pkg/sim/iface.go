package sim

// Tick is the deterministic discrete-event simulation clock (1 tick = 1 unit time).
type Tick int64

// NodeID uniquely identifies a switch, controller, or host within a network.
type NodeID string

// DomainID uniquely identifies an autonomous administrative domain (AS).
type DomainID string

// ArchID identifies an inter-domain service architecture multiplexed at domain edges.
type ArchID string

const (
	ArchIPv4 ArchID = "ipv4"
	ArchNDN  ArchID = "ndn"
)

// PacketKind distinguishes host payload traffic from in-band control/signaling traffic.
type PacketKind uint8

const (
	PacketData PacketKind = iota
	PacketControl
)

// MaxMetaBytes bounds opaque interior header/control metadata per packet.
const MaxMetaBytes = 512

// Packet is the wire unit exchanged across physical point-to-point links inside a domain.
type Packet struct {
	ID       uint64     // Simulator-assigned ID for host data packets (0 for interior-originated control packets)
	Kind     PacketKind // PacketData or PacketControl
	Priority uint8      // 0 = normal data queue, 1 = reserved priority queue
	Src      NodeID     // Origin node ID
	Dst      NodeID     // Destination node ID
	TTL      int        // Hop budget managed by the interior (hard-capped by simulator)
	Epoch    uint64     // Interior-defined epoch/generation tag
	Flags    uint32     // Interior-defined header flags
	Meta     []byte     // Interior-defined opaque header/control payload (<= MaxMetaBytes)
	Payload  []byte     // Immutable host application payload (verified on delivery for PacketData)
}

// Clone returns a deep copy of Packet so nodes never share mutable backing slices.
func (p Packet) Clone() Packet {
	cp := p
	if len(p.Meta) > 0 {
		cp.Meta = append([]byte(nil), p.Meta...)
	}
	if len(p.Payload) > 0 {
		cp.Payload = append([]byte(nil), p.Payload...)
	}
	return cp
}

// PortInfo describes one local physical port on a switch (local neighbor detector only).
type PortInfo struct {
	Port     int    // Local port index (0..deg-1)
	Neighbor NodeID // Directly attached neighbor (switch, controller, or edge node)
	IsCtrl   bool   // True if the directly attached neighbor on this port is a controller
	Up       bool   // Current local physical link state
}

// SwitchConfig is the strictly local configuration given to a switch at creation.
type SwitchConfig struct {
	ID            NodeID
	DomainID      DomainID
	Ports         []PortInfo
	MaxStateBytes int
	// DomainSecret is an opaque domain-private token that must never leak across domain edges.
	DomainSecret string
}

// EmitAction requests either forwarding a packet out a local port or local host delivery.
type EmitAction struct {
	OutPort      int    // Local port index to emit on (ignored if DeliverLocal is true)
	DeliverLocal bool   // True if delivering PacketData to the local host attached to this switch
	Packet       Packet // Packet to emit or deliver
}

// SwitchNode is the exterior boundary interface for an intradomain forwarding switch.
// Implementations must NOT communicate out-of-band or via package-level mutable globals.
type SwitchNode interface {
	// OnPacket handles a packet arriving on local physical port inPort.
	OnPacket(now Tick, inPort int, pkt Packet) []EmitAction
	// OnLinkState notifies the switch that its local physical port transitioned up or down.
	OnLinkState(now Tick, port int, up bool) []EmitAction
	// OnTick invokes periodic local switch maintenance (timers, aging, keepalives).
	OnTick(now Tick) []EmitAction
	// OnPolicyDAG installs a desired destination-oriented next-hop set (used in single-plane mode).
	OnPolicyDAG(now Tick, dest NodeID, nextHops []int) []EmitAction
	// SnapshotState serializes all mutable internal switch state for state-corruption testing.
	SnapshotState() []byte
	// RestoreState replaces internal switch state from a (potentially corrupted) snapshot.
	RestoreState(data []byte)
	// StateBytes reports the switch's current forwarding/control state footprint in bytes.
	StateBytes() int
}

// ControllerConfig is the strictly local configuration given to an in-band controller.
type ControllerConfig struct {
	ID             NodeID
	DomainID       DomainID
	AttachedSwitch NodeID // Directly attached switch via local port 0 (in-band only!)
	DomainSecret   string
}

// Edge represents an undirected physical link between two nodes in a domain.
type Edge struct {
	U NodeID
	V NodeID
}

// PolicyIntent represents an exterior routing/reachability policy update given to a controller.
type PolicyIntent struct {
	Version    uint64
	Dest       NodeID
	Preferred  []NodeID // Optional preferred transit/waypoint switches (empty = shortest-path)
	AvoidLinks []Edge   // Optional links to avoid when an alternate connected path exists
}

// ControllerView exposes the exterior observable state of a controller (live topology & membership).
type ControllerView struct {
	KnownNodes        []NodeID
	KnownLinks        []Edge
	ActiveControllers []NodeID
	ManagedSwitches   []NodeID
}

// ControllerNode is the exterior boundary interface for an in-band controller.
// All communication with switches and peer controllers MUST traverse its single in-band port.
type ControllerNode interface {
	// OnPacket handles a packet arriving on the controller's in-band attachment port.
	OnPacket(now Tick, pkt Packet) []EmitAction
	// OnTick invokes periodic controller discovery, liveness, and stabilization logic.
	OnTick(now Tick) []EmitAction
	// SetPolicy delivers a new exterior policy intent to this controller.
	SetPolicy(now Tick, policy PolicyIntent) []EmitAction
	// LiveView returns the controller's current exterior view of the live domain graph & controllers.
	LiveView() ControllerView
	// SnapshotState serializes all mutable internal controller state.
	SnapshotState() []byte
	// RestoreState replaces internal controller state from a (potentially corrupted) snapshot.
	RestoreState(data []byte)
}

// PeerLinkInfo describes one external inter-domain peering link attached to an EdgeTP.
type PeerLinkInfo struct {
	PeerPort   int
	PeerDomain DomainID
	LegacyOnly bool // True if the adjacent peer/transit domain only understands ArchIPv4
	MTU        int  // Maximum wire frame size (HeaderBytes + len(Payload)) on this peering link
}

// PeerRoute describes an inter-domain reachability entry known to an EdgeTP (exterior routing table).
type PeerRoute struct {
	DstDomain   DomainID
	PeerPort    int
	ViaLegacy   bool // True if the path to DstDomain traverses at least one LegacyOnly transit domain
	PeerCapable bool // True if DstDomain itself supports extensible multi-architecture edge processing
	PathMTU     int
}

// EdgeTPConfig configures an autonomous domain's edge processor.
type EdgeTPConfig struct {
	ID             NodeID
	DomainID       DomainID
	SupportedArchs []ArchID
	DefaultArch    ArchID
	PeerLinks      []PeerLinkInfo
	Routes         []PeerRoute
	LocalHosts     []NodeID
}

// BootstrapInfo is returned to local hosts via HostBootstrap.
type BootstrapInfo struct {
	Capable        bool
	SupportedArchs []ArchID
	DefaultArch    ArchID
	MaxPayloadMTU  int
}

// PeerProbeResult is returned by PeerProbe for a peering link.
type PeerProbeResult struct {
	PeerOK        bool
	LegacyOnly    bool
	BottleneckMTU int
}

// PeerFrame is the inter-domain wire frame exchanged across peering links between domains.
// Must NEVER contain domain-private topology, switch/controller IDs, or DomainSecret tokens.
type PeerFrame struct {
	PacketID       uint64   // Simulator tracking ID for end-to-end verification
	OuterArch      ArchID   // Wire-level outer architecture (must be ArchIPv4 across LegacyOnly links!)
	InnerArch      ArchID   // Optional demux architecture for direct capable peering (empty if tunneled in Payload)
	OuterSrcDomain DomainID // Source AS domain
	OuterSrcHost   NodeID   // Source host or edge endpoint
	OuterDstDomain DomainID // Destination AS domain
	OuterDstHost   NodeID   // Destination host or edge endpoint
	HeaderBytes    int      // Accounting size of outer/encap header bytes
	Payload        []byte   // Wire payload (must fit within link MTU: HeaderBytes + len(Payload) <= MTU)
}

// Clone returns a deep copy of PeerFrame.
func (f PeerFrame) Clone() PeerFrame {
	cp := f
	if len(f.Payload) > 0 {
		cp.Payload = append([]byte(nil), f.Payload...)
	}
	return cp
}

// EdgeAction is emitted by an EdgeTP either toward a peer link, local host, or intradomain fabric.
type EdgeActionKind uint8

const (
	EdgeSendPeer EdgeActionKind = iota
	EdgeDeliverHost
	EdgeSendInternal
)

// EdgeAction describes one exterior output of an EdgeTP.
type EdgeAction struct {
	Kind       EdgeActionKind
	PeerPort   int       // For EdgeSendPeer
	Frame      PeerFrame // For EdgeSendPeer
	HostID     NodeID    // For EdgeDeliverHost
	Arch       ArchID    // For EdgeDeliverHost
	PacketID   uint64    // For EdgeDeliverHost
	Payload    []byte    // For EdgeDeliverHost
	InternalTx Packet    // For EdgeSendInternal (injected into local domain's B2 fabric)
}

// EdgeTP is the exterior boundary interface for inter-domain edge composition.
type EdgeTP interface {
	BootstrapHost(hostID NodeID) BootstrapInfo
	ProbePeer(peerPort int) PeerProbeResult
	OnHostSend(now Tick, pktID uint64, hostID NodeID, arch ArchID, dstDomain DomainID, dstHost NodeID, payload []byte) []EdgeAction
	OnPeerPacket(now Tick, peerPort int, frame PeerFrame) []EdgeAction
	OnInternalPacket(now Tick, pkt Packet) []EdgeAction
	OnTick(now Tick) []EdgeAction
	SnapshotState() []byte
	RestoreState(data []byte)
}

// InteriorFactory instantiates the disposable interior components for an evaluation run.
type InteriorFactory interface {
	Name() string
	NewSwitch(cfg SwitchConfig) SwitchNode
	NewController(cfg ControllerConfig) ControllerNode
	NewEdgeTP(cfg EdgeTPConfig) EdgeTP
}
