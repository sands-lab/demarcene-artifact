// Package candidate implements a self-stabilizing in-band network interior.
//
// Design summary:
//   - Switches detect neighbor liveness from any received control packet;
//     hellos (priority queue) are sent only on ports idle for helloEvery.
//   - Every switch periodically (and on change) originates a link-state record
//     (LSA) stamped with the global simulation tick, flooded on the priority
//     queue. Records are aged out, so arbitrary corrupted state is flushed;
//     a (re)booted switch re-originates at once, superseding corrupted copies
//     without needing a fast periodic refresh. (Re)booted switches and
//     controllers also send a sync-request hello, answered by a full dump,
//     so they never wait for periodic refreshes to rebuild their database.
//     Hellos carry a database digest; newly live neighbors and requesters
//     are dumped to only when the digests differ, and sync requests carry a
//     per-record summary so only records the requester lacks are sent.
//   - Links count only when both endpoints advertise each other.
//   - Controllers passively learn the LSDB in-band and derive their view from
//     the connected component of their attached switch; switches advertise
//     attached live controllers, giving controller membership.
//   - Policies are flooded by controllers, ordered by (set tick, version,
//     content), refreshed periodically by one controller and aged at switches. Avoided links get
//     a large cost; preferred switches are visited as waypoints using a stage
//     counter carried in Packet.Flags.
//   - Data is forwarded along destination-rooted shortest paths (strictly
//     decreasing distance => loop free) and dropped at once when unreachable.
package candidate

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"hash/fnv"
	"sort"
	"strings"

	"netcompose/pkg/sim"
)

type Factory struct{}

var _ sim.InteriorFactory = (*Factory)(nil)

func NewFactory() sim.InteriorFactory { return &Factory{} }

func (f *Factory) Name() string { return "ss-linkstate" }

func (f *Factory) NewSwitch(cfg sim.SwitchConfig) sim.SwitchNode { return newSwitch(cfg) }

func (f *Factory) NewController(cfg sim.ControllerConfig) sim.ControllerNode {
	return newController(cfg)
}

func (f *Factory) NewEdgeTP(cfg sim.EdgeTPConfig) sim.EdgeTP { return newEdgeTP(cfg) }

const (
	helloEvery  = 81
	deadAfter   = 189
	lsaRefresh  = 1890
	lsaMaxAge   = 5800
	polRefresh  = 945
	polMaxAge   = 2910
	dataTTL     = 64
	ctrlTTL     = 8
	avoidCost   = 1000
	maxLSAs     = 2048
	maxNbrs     = 128
	maxPolicies = 256
	maxPref     = 32
	maxAvoid    = 64
	maxCache    = 4096
	negInf      = int64(-1) << 40

	flagMagic = uint32(1) << 31
	stageMask = uint32(0xff)

	msgHello byte = 1
	msgLSA   byte = 2
	msgPol   byte = 3
)

// ---------------------------------------------------------------------------
// Shared records and wire encoding

type nbr struct {
	ID   string `json:"i"`
	Ctrl bool   `json:"c,omitempty"`
}

type lsa struct {
	Origin string `json:"o"`
	Seq    int64  `json:"s"`
	Nbrs   []nbr  `json:"n"`
}

type policy struct {
	Dest      string      `json:"d"`
	Stamp     int64       `json:"t"`
	Version   uint64      `json:"v"`
	Preferred []string    `json:"p,omitempty"`
	Avoid     [][2]string `json:"a,omitempty"`
	Refresh   int64       `json:"r"`
}

type wbuf struct{ b []byte }

func (w *wbuf) uv(v uint64)  { w.b = binary.AppendUvarint(w.b, v) }
func (w *wbuf) iv(v int64)   { w.b = binary.AppendVarint(w.b, v) }
func (w *wbuf) str(s string) { w.uv(uint64(len(s))); w.b = append(w.b, s...) }

type rbuf struct {
	b   []byte
	bad bool
}

func (r *rbuf) uv() uint64 {
	if r.bad {
		return 0
	}
	v, n := binary.Uvarint(r.b)
	if n <= 0 {
		r.bad = true
		return 0
	}
	r.b = r.b[n:]
	return v
}

func (r *rbuf) iv() int64 {
	if r.bad {
		return 0
	}
	v, n := binary.Varint(r.b)
	if n <= 0 {
		r.bad = true
		return 0
	}
	r.b = r.b[n:]
	return v
}

func (r *rbuf) byt() byte {
	if r.bad || len(r.b) == 0 {
		r.bad = true
		return 0
	}
	v := r.b[0]
	r.b = r.b[1:]
	return v
}

func (r *rbuf) str() string {
	n := r.uv()
	if r.bad || n > uint64(len(r.b)) || n > 255 {
		r.bad = true
		return ""
	}
	s := string(r.b[:n])
	r.b = r.b[n:]
	return s
}

func encodeLSA(l *lsa) []byte {
	w := &wbuf{b: []byte{msgLSA}}
	w.str(l.Origin)
	w.iv(l.Seq)
	w.uv(uint64(len(l.Nbrs)))
	for _, n := range l.Nbrs {
		if n.Ctrl {
			w.b = append(w.b, 1)
		} else {
			w.b = append(w.b, 0)
		}
		w.str(n.ID)
	}
	return w.b
}

func decodeLSA(m []byte) (*lsa, bool) {
	r := &rbuf{b: m[1:]}
	l := &lsa{Origin: r.str(), Seq: r.iv()}
	n := r.uv()
	if r.bad || n > maxNbrs {
		return nil, false
	}
	for i := uint64(0); i < n; i++ {
		c := r.byt()
		id := r.str()
		if r.bad || c > 1 || id == "" {
			return nil, false
		}
		l.Nbrs = append(l.Nbrs, nbr{ID: id, Ctrl: c == 1})
	}
	if l.Origin == "" || len(r.b) != 0 {
		return nil, false
	}
	return l, true
}

func polBody(p *policy) []byte {
	w := &wbuf{b: []byte{msgPol}}
	w.str(p.Dest)
	w.iv(p.Stamp)
	w.uv(p.Version)
	w.uv(uint64(len(p.Preferred)))
	for _, x := range p.Preferred {
		w.str(x)
	}
	w.uv(uint64(len(p.Avoid)))
	for _, e := range p.Avoid {
		w.str(e[0])
		w.str(e[1])
	}
	return w.b
}

func encodePol(p *policy) []byte {
	w := &wbuf{b: polBody(p)}
	w.iv(p.Refresh)
	return w.b
}

func decodePol(m []byte) (*policy, bool) {
	r := &rbuf{b: m[1:]}
	p := &policy{Dest: r.str(), Stamp: r.iv(), Version: r.uv()}
	n := r.uv()
	if r.bad || n > maxPref {
		return nil, false
	}
	for i := uint64(0); i < n; i++ {
		x := r.str()
		if x != "" {
			p.Preferred = append(p.Preferred, x)
		}
	}
	n = r.uv()
	if r.bad || n > maxAvoid {
		return nil, false
	}
	for i := uint64(0); i < n; i++ {
		a := r.str()
		b := r.str()
		p.Avoid = append(p.Avoid, normEdge(a, b))
	}
	p.Refresh = r.iv()
	if r.bad || p.Dest == "" || len(r.b) != 0 {
		return nil, false
	}
	return p, true
}

// polCmp orders policies for the same destination: latest set tick, then
// version, then content (a deterministic total order every node agrees on).
func polCmp(a, b *policy) int {
	if a.Stamp != b.Stamp {
		if a.Stamp < b.Stamp {
			return -1
		}
		return 1
	}
	if a.Version != b.Version {
		if a.Version < b.Version {
			return -1
		}
		return 1
	}
	return bytes.Compare(polBody(a), polBody(b))
}

// acceptPol installs p if it is newer than the stored entry (or a fresher
// refresh of the same entry). Reports whether it was accepted.
func acceptPol(m map[string]*policy, p *policy) bool {
	cur := m[p.Dest]
	if cur == nil {
		if len(m) >= maxPolicies {
			return false
		}
		m[p.Dest] = p
		return true
	}
	c := polCmp(p, cur)
	if c < 0 || (c == 0 && p.Refresh <= cur.Refresh) {
		return false
	}
	m[p.Dest] = p
	return true
}

func lsaValid(l *lsa, now int64) bool {
	return l != nil && l.Seq <= now && now-l.Seq <= lsaMaxAge
}

func polValid(p *policy, now int64) bool {
	return p != nil && p.Stamp <= p.Refresh && p.Refresh <= now && now-p.Refresh <= polMaxAge
}

func pruneLSAs(db map[string]*lsa, now int64) bool {
	ch := false
	for k, l := range db {
		if !lsaValid(l, now) || l.Origin != k {
			delete(db, k)
			ch = true
		}
	}
	return ch
}

func prunePols(m map[string]*policy, now int64) bool {
	ch := false
	for k, p := range m {
		if !polValid(p, now) || p.Dest != k {
			delete(m, k)
			ch = true
		}
	}
	return ch
}

func capLSAs(db map[string]*lsa) {
	for k, l := range db {
		if l == nil || k == "" || l.Origin != k || len(l.Nbrs) > maxNbrs {
			delete(db, k)
		}
	}
	if len(db) > maxLSAs {
		for _, k := range sortedKeys(db)[maxLSAs:] {
			delete(db, k)
		}
	}
}

func capPols(m map[string]*policy) {
	for k, p := range m {
		if p == nil || k == "" || p.Dest != k || len(p.Preferred) > maxPref || len(p.Avoid) > maxAvoid {
			delete(m, k)
		}
	}
	if len(m) > maxPolicies {
		for _, k := range sortedKeys(m)[maxPolicies:] {
			delete(m, k)
		}
	}
}

func sortedKeys[V any](m map[string]V) []string {
	ks := make([]string, 0, len(m))
	for k := range m {
		ks = append(ks, k)
	}
	sort.Strings(ks)
	return ks
}

func normEdge(a, b string) [2]string {
	if a > b {
		a, b = b, a
	}
	return [2]string{a, b}
}

func edgeCost(u, v string, avoid map[[2]string]bool) int {
	if avoid[normEdge(u, v)] {
		return avoidCost
	}
	return 1
}

func listsSwitch(l *lsa, id string) bool {
	for _, n := range l.Nbrs {
		if !n.Ctrl && n.ID == id {
			return true
		}
	}
	return false
}

// buildGraph returns the bidirectionally confirmed switch adjacency.
func buildGraph(db map[string]*lsa, now int64) map[string][]string {
	g := make(map[string][]string, len(db))
	for o, l := range db {
		if !lsaValid(l, now) || l.Origin != o {
			continue
		}
		var ns []string
		for _, n := range l.Nbrs {
			if n.Ctrl || n.ID == o {
				continue
			}
			m := db[n.ID]
			if !lsaValid(m, now) || !listsSwitch(m, o) {
				continue
			}
			ns = append(ns, n.ID)
		}
		sort.Strings(ns)
		out := ns[:0]
		for i, x := range ns {
			if i == 0 || x != ns[i-1] {
				out = append(out, x)
			}
		}
		g[o] = out
	}
	return g
}

func dijkstra(g map[string][]string, src string, avoid map[[2]string]bool) map[string]int {
	dist := map[string]int{src: 0}
	done := map[string]bool{}
	for {
		u, best := "", -1
		for v, d := range dist {
			if done[v] {
				continue
			}
			if best < 0 || d < best || (d == best && v < u) {
				u, best = v, d
			}
		}
		if best < 0 {
			return dist
		}
		done[u] = true
		for _, v := range g[u] {
			c := best + edgeCost(u, v, avoid)
			if d, ok := dist[v]; !ok || c < d {
				dist[v] = c
			}
		}
	}
}

// digest fingerprints a database (LSAs + policies). Hellos carry it so a
// neighbor dumps its database only when the two actually differ.
func digest(db map[string]*lsa, pol map[string]*policy) []byte {
	h := fnv.New64a()
	for _, k := range sortedKeys(db) {
		h.Write(encodeLSA(db[k]))
	}
	for _, k := range sortedKeys(pol) {
		h.Write(encodePol(pol[k]))
	}
	return h.Sum(nil)
}

func helloMsg(req byte, d, sum []byte) []byte {
	return append(append([]byte{msgHello, req}, d...), sum...)
}

func polHash(p *policy) uint64 {
	h := fnv.New32a()
	h.Write(encodePol(p))
	return uint64(h.Sum32())
}

// summary lists (origin, seq) per LSA and a hash per policy. Sync requests
// carry it so the neighbor sends only records the requester would accept,
// instead of its whole database. Returns nil when it does not fit a packet.
func summary(db map[string]*lsa, pol map[string]*policy) []byte {
	w := &wbuf{}
	w.uv(uint64(len(db)))
	for _, k := range sortedKeys(db) {
		w.str(k)
		w.iv(db[k].Seq)
	}
	w.uv(uint64(len(pol)))
	for _, k := range sortedKeys(pol) {
		w.str(k)
		w.uv(polHash(pol[k]))
	}
	if len(w.b)+10 > sim.MaxMetaBytes {
		return nil
	}
	return w.b
}

func parseSummary(b []byte) (map[string]int64, map[string]uint64, bool) {
	r := &rbuf{b: b}
	n := r.uv()
	if r.bad || n > maxLSAs {
		return nil, nil, false
	}
	sl := make(map[string]int64, n)
	for i := uint64(0); i < n; i++ {
		k := r.str()
		sl[k] = r.iv()
	}
	n = r.uv()
	if r.bad || n > maxPolicies {
		return nil, nil, false
	}
	sp := make(map[string]uint64, n)
	for i := uint64(0); i < n; i++ {
		k := r.str()
		sp[k] = r.uv()
	}
	if r.bad || len(r.b) != 0 {
		return nil, nil, false
	}
	return sl, sp, true
}

func nbrSig(ns []nbr) string {
	var b strings.Builder
	for _, n := range ns {
		if n.Ctrl {
			b.WriteByte('c')
		} else {
			b.WriteByte('s')
		}
		b.WriteString(n.ID)
		b.WriteByte(0)
	}
	return b.String()
}

// ---------------------------------------------------------------------------
// Switch

type swState struct {
	PortUp    []bool             `json:"pu"`
	LastHeard []int64            `json:"lh"`
	LastTx    []int64            `json:"lt"`
	LSDB      map[string]*lsa    `json:"db"`
	Pol       map[string]*policy `json:"pol"`
}

type switchNode struct {
	cfg sim.SwitchConfig
	id  string
	per int64
	st  swState
	// boot forces re-origination of the local LSA on the first opportunity
	// after construction/restore, superseding any corrupted copies at once.
	boot bool
	// sync requests a database dump from all neighbors after (re)boot.
	sync bool
	// Derived routing caches (rebuilt from st on demand, not part of state).
	cache map[string]int
	graph map[string][]string
}

func newSwitch(cfg sim.SwitchConfig) *switchNode {
	cfg.Ports = append([]sim.PortInfo(nil), cfg.Ports...)
	s := &switchNode{cfg: cfg, id: string(cfg.ID), boot: true, sync: true}
	h := fnv.New32a()
	h.Write([]byte(cfg.ID))
	s.per = lsaRefresh + int64(h.Sum32()%7)
	s.st = s.freshState()
	return s
}

func (s *switchNode) freshState() swState {
	n := len(s.cfg.Ports)
	st := swState{
		PortUp:    make([]bool, n),
		LastHeard: make([]int64, n),
		LastTx:    make([]int64, n),
		LSDB:      map[string]*lsa{},
		Pol:       map[string]*policy{},
	}
	for i, p := range s.cfg.Ports {
		st.PortUp[i] = p.Up
		st.LastHeard[i] = negInf
		st.LastTx[i] = negInf
	}
	return st
}

func (s *switchNode) normalize() {
	n := len(s.cfg.Ports)
	st := &s.st
	if len(st.PortUp) != n {
		pu := make([]bool, n)
		for i := range pu {
			if i < len(st.PortUp) {
				pu[i] = st.PortUp[i]
			} else {
				pu[i] = s.cfg.Ports[i].Up
			}
		}
		st.PortUp = pu
	}
	if len(st.LastHeard) != n {
		lh := make([]int64, n)
		for i := range lh {
			lh[i] = negInf
			if i < len(st.LastHeard) {
				lh[i] = st.LastHeard[i]
			}
		}
		st.LastHeard = lh
	}
	if len(st.LastTx) != n {
		lt := make([]int64, n)
		for i := range lt {
			lt[i] = negInf
		}
		st.LastTx = lt
	}
	if st.LSDB == nil {
		st.LSDB = map[string]*lsa{}
	}
	if st.Pol == nil {
		st.Pol = map[string]*policy{}
	}
	capLSAs(st.LSDB)
	capPols(st.Pol)
	s.invalidate()
}

func (s *switchNode) invalidate() {
	s.cache = nil
	s.graph = nil
}

func (s *switchNode) sanitize(now int64) {
	ch := pruneLSAs(s.st.LSDB, now)
	if prunePols(s.st.Pol, now) {
		ch = true
	}
	for i := range s.st.LastHeard {
		if s.st.LastHeard[i] > now {
			s.st.LastHeard[i] = negInf
			ch = true
		}
		if s.st.LastTx[i] > now {
			s.st.LastTx[i] = negInf
		}
	}
	if ch {
		s.invalidate()
	}
}

func (s *switchNode) live(p int, now int64) bool {
	return p >= 0 && p < len(s.st.PortUp) && s.st.PortUp[p] && now-s.st.LastHeard[p] <= deadAfter
}

func (s *switchNode) ctrlPkt(p int, m []byte) sim.EmitAction {
	return sim.EmitAction{OutPort: p, Packet: sim.Packet{
		Kind:     sim.PacketControl,
		Priority: 1,
		Src:      s.cfg.ID,
		Dst:      s.cfg.Ports[p].Neighbor,
		TTL:      ctrlTTL,
		Meta:     append([]byte(nil), m...),
	}}
}

// flood sends m on all live ports except inPort, ports facing skip (the
// record's origin, which never needs its own record back), ports facing
// a neighbor in have (the origin's advertised neighbors, which the origin
// floods to directly when it originates the record) and ports facing
// confirmed neighbors of the sender (which the sender flooded to as well).
func (s *switchNode) flood(except int, skip string, have []nbr, m []byte, now int64) []sim.EmitAction {
	var out []sim.EmitAction
	sent := s.senderNbrs(except, now)
	for p, pi := range s.cfg.Ports {
		if p != except && string(pi.Neighbor) != skip && !hasNbr(have, pi) && !hasNbr(sent, pi) && s.live(p, now) {
			out = append(out, s.ctrlPkt(p, m))
		}
	}
	return out
}

// senderNbrs lists the bidirectionally confirmed switch neighbors of the
// switch on port p (none if p faces a controller or is not a port).
func (s *switchNode) senderNbrs(p int, now int64) []nbr {
	if p < 0 || p >= len(s.cfg.Ports) || s.cfg.Ports[p].IsCtrl {
		return nil
	}
	x := string(s.cfg.Ports[p].Neighbor)
	l := s.st.LSDB[x]
	if !lsaValid(l, now) {
		return nil
	}
	var out []nbr
	for _, n := range l.Nbrs {
		if m := s.st.LSDB[n.ID]; !n.Ctrl && lsaValid(m, now) && listsSwitch(m, x) {
			out = append(out, n)
		}
	}
	return out
}

func hasNbr(ns []nbr, pi sim.PortInfo) bool {
	for _, n := range ns {
		if n.ID == string(pi.Neighbor) && n.Ctrl == pi.IsCtrl {
			return true
		}
	}
	return false
}

// dump sends port p our database; with a requester summary (sl != nil) only
// the records it lacks or holds older/different copies of.
func (s *switchNode) dump(p int, sl map[string]int64, sp map[string]uint64) []sim.EmitAction {
	var out []sim.EmitAction
	for _, k := range sortedKeys(s.st.LSDB) {
		l := s.st.LSDB[k]
		// The neighbor originates its own record; it never needs it back.
		if seq, ok := sl[k]; k == string(s.cfg.Ports[p].Neighbor) || (ok && seq >= l.Seq) {
			continue
		}
		out = append(out, s.ctrlPkt(p, encodeLSA(l)))
	}
	for _, k := range sortedKeys(s.st.Pol) {
		p2 := s.st.Pol[k]
		if h, ok := sp[k]; ok && h == polHash(p2) {
			continue
		}
		out = append(out, s.ctrlPkt(p, encodePol(p2)))
	}
	return out
}

// syncHello builds a sync request for port p (summary only toward switches).
func (s *switchNode) syncHello(p int, d []byte) []byte {
	var sum []byte
	if !s.cfg.Ports[p].IsCtrl {
		sum = summary(s.st.LSDB, s.st.Pol)
	}
	return helloMsg(1, d, sum)
}

func (s *switchNode) ownNbrs(now int64) []nbr {
	var ns []nbr
	for p, pi := range s.cfg.Ports {
		if s.live(p, now) {
			ns = append(ns, nbr{ID: string(pi.Neighbor), Ctrl: pi.IsCtrl})
		}
	}
	sort.Slice(ns, func(i, j int) bool {
		if ns[i].ID != ns[j].ID {
			return ns[i].ID < ns[j].ID
		}
		return !ns[i].Ctrl && ns[j].Ctrl
	})
	out := ns[:0]
	for i, n := range ns {
		if i == 0 || n != ns[i-1] {
			out = append(out, n)
		}
	}
	return out
}

// refresh (re)originates the local LSA when it changed or is due.
func (s *switchNode) refresh(now int64) []sim.EmitAction {
	var out []sim.EmitAction
	l := &lsa{Origin: s.id, Seq: now, Nbrs: s.ownNbrs(now)}
	m := encodeLSA(l)
	for len(m) > sim.MaxMetaBytes && len(l.Nbrs) > 0 {
		l.Nbrs = l.Nbrs[:len(l.Nbrs)-1]
		m = encodeLSA(l)
	}
	own := s.st.LSDB[s.id]
	due := s.boot || own == nil || nbrSig(own.Nbrs) != nbrSig(l.Nbrs) || now-own.Seq >= s.per
	if due && (own == nil || own.Seq < now) {
		s.boot = false
		s.st.LSDB[s.id] = l
		s.invalidate()
		out = append(out, s.flood(-1, "", nil, m, now)...)
	}
	return out
}

// note records control transmissions per port; any control packet doubles as
// a hello, so explicit hellos are only sent on otherwise idle ports.
func (s *switchNode) note(now int64, out []sim.EmitAction) []sim.EmitAction {
	for _, a := range out {
		if !a.DeliverLocal && a.Packet.Kind == sim.PacketControl && a.OutPort >= 0 && a.OutPort < len(s.st.LastTx) {
			s.st.LastTx[a.OutPort] = now
		}
	}
	return out
}

func sendsOn(out []sim.EmitAction, p int) bool {
	for _, a := range out {
		if !a.DeliverLocal && a.OutPort == p {
			return true
		}
	}
	return false
}

func (s *switchNode) OnTick(now sim.Tick) []sim.EmitAction {
	t := int64(now)
	s.sanitize(t)
	out := s.note(t, s.refresh(t))
	var d []byte
	for p, pi := range s.cfg.Ports {
		// Controllers learn everything from LSAs; they only answer the
		// post-boot sync hello so we relearn their liveness at once.
		if !s.st.PortUp[p] || (!s.sync && (pi.IsCtrl || t-s.st.LastTx[p] < helloEvery)) {
			continue
		}
		if d == nil {
			d = digest(s.st.LSDB, s.st.Pol)
		}
		m := helloMsg(0, d, nil)
		if s.sync {
			m = s.syncHello(p, d)
		}
		out = append(out, s.ctrlPkt(p, m))
	}
	s.sync = false
	return s.note(t, out)
}

func (s *switchNode) OnLinkState(now sim.Tick, port int, up bool) []sim.EmitAction {
	if port < 0 || port >= len(s.cfg.Ports) {
		return nil
	}
	t := int64(now)
	s.st.PortUp[port] = up
	var out []sim.EmitAction
	if up && !s.cfg.Ports[port].IsCtrl {
		// A sync request: the neighbor dumps only if our databases differ.
		out = append(out, s.ctrlPkt(port, s.syncHello(port, digest(s.st.LSDB, s.st.Pol))))
	} else {
		s.st.LastHeard[port] = negInf
	}
	s.invalidate()
	return s.note(t, append(out, s.refresh(t)...))
}

func (s *switchNode) OnPacket(now sim.Tick, inPort int, pkt sim.Packet) []sim.EmitAction {
	t := int64(now)
	if pkt.Kind == sim.PacketControl {
		return s.note(t, s.onControl(t, inPort, pkt.Meta))
	}
	return s.onData(t, inPort, pkt)
}

func (s *switchNode) onControl(now int64, inPort int, m []byte) []sim.EmitAction {
	if inPort < 0 || inPort >= len(s.cfg.Ports) || len(m) == 0 {
		return nil
	}
	var l *lsa
	var p *policy
	var hd []byte // digest carried by a hello
	var sl map[string]int64
	var sp map[string]uint64
	req := false
	switch m[0] {
	case msgHello:
		if len(m) < 10 || m[1] > 1 {
			return nil
		}
		req, hd = m[1] == 1, m[2:10]
		if len(m) > 10 {
			// An unparsable (e.g. corrupted) summary falls back to a full dump.
			sl, sp, _ = parseSummary(m[10:])
		}
	case msgLSA:
		var ok bool
		if l, ok = decodeLSA(m); !ok {
			return nil
		}
	case msgPol:
		var ok bool
		if p, ok = decodePol(m); !ok {
			return nil
		}
	default:
		return nil
	}
	var out []sim.EmitAction
	wasLive := s.live(inPort, now)
	// Sync a newly live neighbor or a requester, unless its hello proves our
	// databases already match (compared before re-originating below).
	sync := (req || !wasLive) && (hd == nil || !bytes.Equal(hd, digest(s.st.LSDB, s.st.Pol)))
	s.st.PortUp[inPort] = true
	if now > s.st.LastHeard[inPort] {
		s.st.LastHeard[inPort] = now
	}
	if !wasLive {
		own := s.st.LSDB[s.id]
		out = s.refresh(now)
		if s.st.LSDB[s.id] != own {
			// Our new record was just flooded to inPort; don't dump it again.
			if sl == nil {
				sl = map[string]int64{}
			}
			sl[s.id] = now
		}
	}
	if sync {
		out = append(out, s.dump(inPort, sl, sp)...)
	}
	if req && !sendsOn(out, inPort) {
		// Nothing to send: just confirm liveness to the requester.
		out = append(out, s.ctrlPkt(inPort, helloMsg(0, digest(s.st.LSDB, s.st.Pol), nil)))
	}
	if l != nil && lsaValid(l, now) {
		cur := s.st.LSDB[l.Origin]
		if (cur == nil && len(s.st.LSDB) < maxLSAs) || (cur != nil && cur.Seq < l.Seq) {
			s.st.LSDB[l.Origin] = l
			s.invalidate()
			out = append(out, s.flood(inPort, l.Origin, l.Nbrs, m, now)...)
			if l.Origin == s.id {
				// A stale/phantom copy of our own record: supersede it.
				out = append(out, s.refresh(now)...)
			}
		}
	}
	if p != nil && polValid(p, now) && acceptPol(s.st.Pol, p) {
		s.invalidate()
		out = append(out, s.flood(inPort, "", nil, encodePol(p), now)...)
	}
	return out
}

func (s *switchNode) onData(now int64, inPort int, pkt sim.Packet) []sim.EmitAction {
	p := pkt.Clone()
	p.Priority = 0
	if inPort < 0 || inPort >= len(s.cfg.Ports) || p.Flags&flagMagic == 0 {
		// Fresh host injection: initialize interior header.
		p.Flags = flagMagic
		p.TTL = dataTTL
	}
	if p.TTL > dataTTL {
		p.TTL = dataTTL
	}
	dst := string(p.Dst)
	if dst == s.id {
		return []sim.EmitAction{{DeliverLocal: true, Packet: p}}
	}
	p.TTL--
	if p.TTL <= 0 || dst == "" {
		return nil
	}
	port, stage := s.route(now, dst, p.Flags&stageMask)
	if port < 0 {
		return nil
	}
	p.Flags = flagMagic | (stage & stageMask)
	return []sim.EmitAction{{OutPort: port, Packet: p}}
}

// route picks the output port toward the current waypoint stage target.
func (s *switchNode) route(now int64, dst string, stage uint32) (int, uint32) {
	var pref []string
	if pol := s.st.Pol[dst]; pol != nil {
		pref = pol.Preferred
	}
	st := int(stage)
	for {
		target := dst
		if st < len(pref) {
			target = pref[st]
		}
		if target != dst && target == s.id {
			st++
			continue
		}
		port := s.nextHop(now, target, dst)
		if port >= 0 || target == dst {
			return port, uint32(st)
		}
		st++
	}
}

func (s *switchNode) nextHop(now int64, target, dst string) int {
	if s.cache == nil || len(s.cache) > maxCache {
		s.cache = map[string]int{}
	}
	key := dst
	if target != dst {
		key = target + "\x00" + dst
	}
	if p, ok := s.cache[key]; ok && (p < 0 || s.live(p, now)) {
		return p
	}
	if s.graph == nil {
		s.graph = buildGraph(s.st.LSDB, now)
	}
	p := s.computeNextHop(now, target, dst)
	s.cache[key] = p
	return p
}

func (s *switchNode) computeNextHop(now int64, target, dst string) int {
	g := s.graph
	if _, ok := g[target]; !ok {
		return -1
	}
	mine := g[s.id]
	var avoid map[[2]string]bool
	if pol := s.st.Pol[dst]; pol != nil && len(pol.Avoid) > 0 {
		avoid = map[[2]string]bool{}
		for _, e := range pol.Avoid {
			avoid[normEdge(e[0], e[1])] = true
		}
	}
	dist := dijkstra(g, target, avoid)
	best, bestCost, bestID := -1, 0, ""
	for p, pi := range s.cfg.Ports {
		if pi.IsCtrl || !s.live(p, now) {
			continue
		}
		y := string(pi.Neighbor)
		i := sort.SearchStrings(mine, y)
		if i >= len(mine) || mine[i] != y {
			continue
		}
		d, ok := dist[y]
		if !ok {
			continue
		}
		c := d + edgeCost(s.id, y, avoid)
		if best < 0 || c < bestCost || (c == bestCost && y < bestID) {
			best, bestCost, bestID = p, c, y
		}
	}
	return best
}

func (s *switchNode) OnPolicyDAG(now sim.Tick, dest sim.NodeID, nextHops []int) []sim.EmitAction {
	return nil
}

func (s *switchNode) SnapshotState() []byte {
	b, err := json.Marshal(&s.st)
	if err != nil {
		return nil
	}
	return b
}

func (s *switchNode) RestoreState(data []byte) {
	var st swState
	if err := json.Unmarshal(data, &st); err != nil {
		st = s.freshState()
	}
	s.st = st
	s.boot = true
	s.sync = true
	s.normalize()
}

func (s *switchNode) StateBytes() int {
	// Per port: PortUp (1B), LastHeard + LastTx (8B each).
	n := 17 * len(s.st.PortUp)
	for k, l := range s.st.LSDB {
		n += len(k) + 8
		if l != nil {
			for _, x := range l.Nbrs {
				n += len(x.ID) + 1
			}
		}
	}
	for k, p := range s.st.Pol {
		n += len(k) + 24
		if p != nil {
			for _, x := range p.Preferred {
				n += len(x)
			}
			for _, e := range p.Avoid {
				n += len(e[0]) + len(e[1])
			}
		}
	}
	for k := range s.cache {
		n += len(k) + 2 // port index fits in 2 bytes
	}
	return n
}

// ---------------------------------------------------------------------------
// Controller

type ctrlState struct {
	Now       int64              `json:"now"`
	LSDB      map[string]*lsa    `json:"db"`
	Pol       map[string]*policy `json:"pol"`
	LastHello int64              `json:"hl"`
}

type ctrlNode struct {
	cfg sim.ControllerConfig
	jit int64 // per-controller policy refresh offset (derived from ID)
	st  ctrlState
	// sync requests a database dump from the attached switch after (re)boot.
	sync bool
}

func newController(cfg sim.ControllerConfig) *ctrlNode {
	h := fnv.New32a()
	h.Write([]byte(cfg.ID))
	return &ctrlNode{cfg: cfg, jit: int64(h.Sum32() % 8), st: freshCtrlState(), sync: true}
}

func freshCtrlState() ctrlState {
	return ctrlState{
		LSDB:      map[string]*lsa{},
		Pol:       map[string]*policy{},
		LastHello: negInf,
	}
}

func (c *ctrlNode) pkt(m []byte) sim.EmitAction {
	return sim.EmitAction{OutPort: 0, Packet: sim.Packet{
		Kind:     sim.PacketControl,
		Priority: 1,
		Src:      c.cfg.ID,
		Dst:      c.cfg.AttachedSwitch,
		TTL:      ctrlTTL,
		Meta:     append([]byte(nil), m...),
	}}
}

func (c *ctrlNode) OnTick(now sim.Tick) []sim.EmitAction {
	t := int64(now)
	c.st.Now = t
	pruneLSAs(c.st.LSDB, t)
	prunePols(c.st.Pol, t)
	if c.st.LastHello > t {
		c.st.LastHello = negInf
	}
	var out []sim.EmitAction
	if c.sync || t-c.st.LastHello >= helloEvery {
		c.st.LastHello = t
		m := helloMsg(0, digest(c.st.LSDB, c.st.Pol), nil)
		if c.sync || c.st.LSDB[string(c.cfg.AttachedSwitch)] == nil {
			m = helloMsg(1, m[2:], summary(c.st.LSDB, c.st.Pol))
		}
		out = append(out, c.pkt(m))
		c.sync = false
	}
	// Refresh only policies nobody (including peer controllers) refreshed
	// recently, so a single controller keeps each policy alive.
	for _, k := range sortedKeys(c.st.Pol) {
		p := c.st.Pol[k]
		if t-p.Refresh >= polRefresh+c.jit {
			p.Refresh = t
			c.st.LastHello = t
			out = append(out, c.pkt(encodePol(p)))
		}
	}
	return out
}

func (c *ctrlNode) OnPacket(now sim.Tick, pkt sim.Packet) []sim.EmitAction {
	t := int64(now)
	c.st.Now = t
	m := pkt.Meta
	if pkt.Kind != sim.PacketControl || len(m) == 0 {
		return nil
	}
	switch m[0] {
	case msgHello:
		// A (re)booted attached switch asks for proof of our liveness.
		// (Any summary it carries is ignored; we never dump to switches.)
		if len(m) >= 10 && m[1] == 1 {
			c.st.LastHello = t
			return []sim.EmitAction{c.pkt(helloMsg(0, digest(c.st.LSDB, c.st.Pol), nil))}
		}
	case msgLSA:
		l, ok := decodeLSA(m)
		if !ok || !lsaValid(l, t) {
			return nil
		}
		cur := c.st.LSDB[l.Origin]
		if (cur == nil && len(c.st.LSDB) < maxLSAs) || (cur != nil && cur.Seq < l.Seq) {
			c.st.LSDB[l.Origin] = l
		}
	case msgPol:
		p, ok := decodePol(m)
		if ok && polValid(p, t) {
			acceptPol(c.st.Pol, p)
		}
	}
	return nil
}

func (c *ctrlNode) SetPolicy(now sim.Tick, pi sim.PolicyIntent) []sim.EmitAction {
	t := int64(now)
	c.st.Now = t
	p := &policy{Dest: string(pi.Dest), Stamp: t, Version: pi.Version, Refresh: t}
	if p.Dest == "" {
		return nil
	}
	for _, w := range pi.Preferred {
		if w != "" && len(p.Preferred) < maxPref {
			p.Preferred = append(p.Preferred, string(w))
		}
	}
	for _, e := range pi.AvoidLinks {
		if len(p.Avoid) < maxAvoid {
			p.Avoid = append(p.Avoid, normEdge(string(e.U), string(e.V)))
		}
	}
	m := encodePol(p)
	for len(m) > sim.MaxMetaBytes {
		if len(p.Avoid) > 0 {
			p.Avoid = p.Avoid[:len(p.Avoid)-1]
		} else if len(p.Preferred) > 0 {
			p.Preferred = p.Preferred[:len(p.Preferred)-1]
		} else {
			return nil
		}
		m = encodePol(p)
	}
	if cur := c.st.Pol[p.Dest]; cur != nil && !polValid(cur, t) {
		delete(c.st.Pol, p.Dest)
	}
	if !acceptPol(c.st.Pol, p) {
		return nil
	}
	c.st.LastHello = t // any packet keeps the attached switch's liveness fresh
	return []sim.EmitAction{c.pkt(m)}
}

func (c *ctrlNode) LiveView() sim.ControllerView {
	v := sim.ControllerView{
		KnownNodes:        []sim.NodeID{},
		KnownLinks:        []sim.Edge{},
		ActiveControllers: []sim.NodeID{},
		ManagedSwitches:   []sim.NodeID{},
	}
	now := c.st.Now
	g := buildGraph(c.st.LSDB, now)
	root := string(c.cfg.AttachedSwitch)
	if _, ok := g[root]; !ok {
		return v
	}
	comp := map[string]bool{root: true}
	queue := []string{root}
	for len(queue) > 0 {
		u := queue[0]
		queue = queue[1:]
		for _, w := range g[u] {
			if !comp[w] {
				comp[w] = true
				queue = append(queue, w)
			}
		}
	}
	ctrls := map[string]bool{}
	for _, u := range sortedKeys(comp) {
		v.KnownNodes = append(v.KnownNodes, sim.NodeID(u))
		v.ManagedSwitches = append(v.ManagedSwitches, sim.NodeID(u))
		for _, w := range g[u] {
			if u < w {
				v.KnownLinks = append(v.KnownLinks, sim.Edge{U: sim.NodeID(u), V: sim.NodeID(w)})
			}
		}
		for _, n := range c.st.LSDB[u].Nbrs {
			if n.Ctrl {
				ctrls[n.ID] = true
			}
		}
	}
	for _, k := range sortedKeys(ctrls) {
		v.ActiveControllers = append(v.ActiveControllers, sim.NodeID(k))
	}
	return v
}

func (c *ctrlNode) SnapshotState() []byte {
	b, err := json.Marshal(&c.st)
	if err != nil {
		return nil
	}
	return b
}

func (c *ctrlNode) RestoreState(data []byte) {
	var st ctrlState
	if err := json.Unmarshal(data, &st); err != nil {
		st = freshCtrlState()
	}
	if st.LSDB == nil {
		st.LSDB = map[string]*lsa{}
	}
	if st.Pol == nil {
		st.Pol = map[string]*policy{}
	}
	capLSAs(st.LSDB)
	capPols(st.Pol)
	c.st = st
	c.sync = true
}

// ---------------------------------------------------------------------------
// Edge processor (minimal; inter-domain composition is not exercised by B2)

type edgeState struct {
	Now int64 `json:"now"`
}

type edgeTP struct {
	cfg sim.EdgeTPConfig
	st  edgeState
}

func newEdgeTP(cfg sim.EdgeTPConfig) *edgeTP { return &edgeTP{cfg: cfg} }

func (e *edgeTP) BootstrapHost(hostID sim.NodeID) sim.BootstrapInfo {
	mtu := 0
	for _, l := range e.cfg.PeerLinks {
		if mtu == 0 || l.MTU < mtu {
			mtu = l.MTU
		}
	}
	return sim.BootstrapInfo{
		Capable:        len(e.cfg.SupportedArchs) > 0,
		SupportedArchs: append([]sim.ArchID(nil), e.cfg.SupportedArchs...),
		DefaultArch:    e.cfg.DefaultArch,
		MaxPayloadMTU:  mtu,
	}
}

func (e *edgeTP) ProbePeer(peerPort int) sim.PeerProbeResult {
	for _, l := range e.cfg.PeerLinks {
		if l.PeerPort == peerPort {
			return sim.PeerProbeResult{PeerOK: true, LegacyOnly: l.LegacyOnly, BottleneckMTU: l.MTU}
		}
	}
	return sim.PeerProbeResult{}
}

func (e *edgeTP) isLocal(h sim.NodeID) bool {
	for _, x := range e.cfg.LocalHosts {
		if x == h {
			return true
		}
	}
	return false
}

func (e *edgeTP) forward(f sim.PeerFrame) []sim.EdgeAction {
	for _, r := range e.cfg.Routes {
		if r.DstDomain != f.OuterDstDomain {
			continue
		}
		if r.ViaLegacy || !r.PeerCapable {
			if f.InnerArch != "" && f.InnerArch != sim.ArchIPv4 {
				return nil
			}
			f.OuterArch = sim.ArchIPv4
		}
		if r.PathMTU > 0 && f.HeaderBytes+len(f.Payload) > r.PathMTU {
			return nil
		}
		return []sim.EdgeAction{{Kind: sim.EdgeSendPeer, PeerPort: r.PeerPort, Frame: f.Clone()}}
	}
	return nil
}

func (e *edgeTP) OnHostSend(now sim.Tick, pktID uint64, hostID sim.NodeID, arch sim.ArchID, dstDomain sim.DomainID, dstHost sim.NodeID, payload []byte) []sim.EdgeAction {
	if dstDomain == e.cfg.DomainID {
		if !e.isLocal(dstHost) {
			return nil
		}
		return []sim.EdgeAction{{Kind: sim.EdgeDeliverHost, HostID: dstHost, Arch: arch, PacketID: pktID, Payload: append([]byte(nil), payload...)}}
	}
	return e.forward(sim.PeerFrame{
		PacketID:       pktID,
		OuterArch:      sim.ArchIPv4,
		InnerArch:      arch,
		OuterSrcDomain: e.cfg.DomainID,
		OuterSrcHost:   hostID,
		OuterDstDomain: dstDomain,
		OuterDstHost:   dstHost,
		HeaderBytes:    20,
		Payload:        append([]byte(nil), payload...),
	})
}

func (e *edgeTP) OnPeerPacket(now sim.Tick, peerPort int, frame sim.PeerFrame) []sim.EdgeAction {
	if frame.OuterDstDomain == e.cfg.DomainID {
		if !e.isLocal(frame.OuterDstHost) {
			return nil
		}
		arch := frame.InnerArch
		if arch == "" {
			arch = frame.OuterArch
		}
		return []sim.EdgeAction{{Kind: sim.EdgeDeliverHost, HostID: frame.OuterDstHost, Arch: arch, PacketID: frame.PacketID, Payload: append([]byte(nil), frame.Payload...)}}
	}
	return e.forward(frame)
}

func (e *edgeTP) OnInternalPacket(now sim.Tick, pkt sim.Packet) []sim.EdgeAction { return nil }

func (e *edgeTP) OnTick(now sim.Tick) []sim.EdgeAction {
	e.st.Now = int64(now)
	return nil
}

func (e *edgeTP) SnapshotState() []byte {
	b, err := json.Marshal(&e.st)
	if err != nil {
		return nil
	}
	return b
}

func (e *edgeTP) RestoreState(data []byte) {
	var st edgeState
	if err := json.Unmarshal(data, &st); err != nil {
		st = edgeState{}
	}
	e.st = st
}
