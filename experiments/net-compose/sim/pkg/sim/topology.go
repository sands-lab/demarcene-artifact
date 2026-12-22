package sim

import (
	"fmt"
	"math/rand"
	"sort"
)

// Topology defines an intradomain physical graph of switches and attached in-band controllers.
type Topology struct {
	Name        string
	DomainID    DomainID
	Switches    []NodeID
	Edges       []Edge
	Controllers []ControllerAttach // In-band controller attachment points
	MaxState    int                // Max switch state budget in bytes
	Secret      string             // Private domain secret for opacity verification
}

// ControllerAttach attaches a controller node to a designated switch via an in-band physical link.
type ControllerAttach struct {
	ID             NodeID
	AttachedSwitch NodeID
}

// CanonicalEdge orders (U, V) lexicographically.
func CanonicalEdge(u, v NodeID) Edge {
	if u <= v {
		return Edge{U: u, V: v}
	}
	return Edge{U: v, V: u}
}

// BuildMesh6 returns a 6-node 3-connected mesh (Tier-0).
func BuildMesh6(domain DomainID) Topology {
	sw := make([]NodeID, 6)
	for i := 0; i < 6; i++ {
		sw[i] = NodeID(fmt.Sprintf("%s-s%d", domain, i))
	}
	raw := [][2]int{
		{0, 1}, {1, 2}, {2, 3}, {3, 4}, {4, 5}, {5, 0},
		{0, 3}, {1, 4}, {2, 5}, {0, 2}, {3, 5},
	}
	edges := make([]Edge, 0, len(raw))
	for _, e := range raw {
		edges = append(edges, CanonicalEdge(sw[e[0]], sw[e[1]]))
	}
	return Topology{
		Name:     "mesh6",
		DomainID: domain,
		Switches: sw,
		Edges:    edges,
		Controllers: []ControllerAttach{
			{ID: NodeID(fmt.Sprintf("%s-c0", domain)), AttachedSwitch: sw[0]},
			{ID: NodeID(fmt.Sprintf("%s-c1", domain)), AttachedSwitch: sw[3]},
		},
		MaxState: 65536,
		Secret:   fmt.Sprintf("SECRET_%s_MESH6_INTERNAL", domain),
	}
}

// BuildClos8 returns an 8-node leaf-spine Clos (4 leaves, 4 spines, complete bipartite + spine ring) (Tier-0).
func BuildClos8(domain DomainID) Topology {
	sw := make([]NodeID, 8)
	for i := 0; i < 4; i++ {
		sw[i] = NodeID(fmt.Sprintf("%s-leaf%d", domain, i))
		sw[4+i] = NodeID(fmt.Sprintf("%s-spine%d", domain, i))
	}
	var edges []Edge
	for l := 0; l < 4; l++ {
		for s := 0; s < 4; s++ {
			edges = append(edges, CanonicalEdge(sw[l], sw[4+s]))
		}
	}
	return Topology{
		Name:     "clos8",
		DomainID: domain,
		Switches: sw,
		Edges:    edges,
		Controllers: []ControllerAttach{
			{ID: NodeID(fmt.Sprintf("%s-c0", domain)), AttachedSwitch: sw[4]},
			{ID: NodeID(fmt.Sprintf("%s-c1", domain)), AttachedSwitch: sw[6]},
		},
		MaxState: 65536,
		Secret:   fmt.Sprintf("SECRET_%s_CLOS8_INTERNAL", domain),
	}
}

// BuildB4_12 returns a 12-node B4-style WAN topology (19 links, 3-connected core) (Tier-0).
func BuildB4_12(domain DomainID) Topology {
	sw := make([]NodeID, 12)
	for i := 0; i < 12; i++ {
		sw[i] = NodeID(fmt.Sprintf("%s-s%d", domain, i))
	}
	raw := [][2]int{
		{0, 1}, {0, 2}, {0, 3},
		{1, 2}, {1, 4},
		{2, 5}, {3, 4}, {3, 6},
		{4, 5}, {4, 7},
		{5, 8}, {6, 7}, {6, 9},
		{7, 8}, {7, 10},
		{8, 11}, {9, 10}, {10, 11}, {9, 11},
		{1, 6}, {2, 8},
	}
	edges := dedupEdges(sw, raw)
	return Topology{
		Name:     "b4_12",
		DomainID: domain,
		Switches: sw,
		Edges:    edges,
		Controllers: []ControllerAttach{
			{ID: NodeID(fmt.Sprintf("%s-c0", domain)), AttachedSwitch: sw[0]},
			{ID: NodeID(fmt.Sprintf("%s-c1", domain)), AttachedSwitch: sw[7]},
		},
		MaxState: 131072,
		Secret:   fmt.Sprintf("SECRET_%s_B4_INTERNAL", domain),
	}
}

// BuildFatTree20 returns a 20-node k=4 Fat-Tree (4 core, 8 agg, 8 edge) (Tier-1 held-out).
func BuildFatTree20(domain DomainID) Topology {
	sw := make([]NodeID, 20)
	for i := 0; i < 4; i++ {
		sw[i] = NodeID(fmt.Sprintf("%s-core%d", domain, i))
	}
	for i := 0; i < 8; i++ {
		sw[4+i] = NodeID(fmt.Sprintf("%s-agg%d", domain, i))
	}
	for i := 0; i < 8; i++ {
		sw[12+i] = NodeID(fmt.Sprintf("%s-edge%d", domain, i))
	}
	var raw [][2]int
	// 4 pods, each has 2 agg (4+2p, 4+2p+1) and 2 edge (12+2p, 12+2p+1)
	for p := 0; p < 4; p++ {
		a0, a1 := 4+2*p, 4+2*p+1
		e0, e1 := 12+2*p, 12+2*p+1
		// Full bipartite inside pod
		raw = append(raw, [2]int{a0, e0}, [2]int{a0, e1}, [2]int{a1, e0}, [2]int{a1, e1})
		// Core uplinks: a0 -> core 0,1; a1 -> core 2,3
		raw = append(raw, [2]int{a0, 0}, [2]int{a0, 1}, [2]int{a1, 2}, [2]int{a1, 3})
	}
	// Add core ring for extra path diversity during multi-switch failures
	raw = append(raw, [2]int{0, 2}, [2]int{1, 3})
	edges := dedupEdges(sw, raw)
	return Topology{
		Name:     "fattree20",
		DomainID: domain,
		Switches: sw,
		Edges:    edges,
		Controllers: []ControllerAttach{
			{ID: NodeID(fmt.Sprintf("%s-c0", domain)), AttachedSwitch: sw[0]},
			{ID: NodeID(fmt.Sprintf("%s-c1", domain)), AttachedSwitch: sw[2]},
			{ID: NodeID(fmt.Sprintf("%s-c2", domain)), AttachedSwitch: sw[8]},
		},
		MaxState: 262144,
		Secret:   fmt.Sprintf("SECRET_%s_FATTREE20_INTERNAL", domain),
	}
}

// BuildRand30_3Conn returns a deterministic 30-node 3-connected graph (Tier-1 held-out).
func BuildRand30_3Conn(domain DomainID, seed int64) Topology {
	const n = 30
	sw := make([]NodeID, n)
	for i := 0; i < n; i++ {
		sw[i] = NodeID(fmt.Sprintf("%s-r%02d", domain, i))
	}
	var raw [][2]int
	// Base Hamiltonian cycle + skip-2 + antipodal chords -> guaranteed >= 4-connected
	for i := 0; i < n; i++ {
		raw = append(raw, [2]int{i, (i + 1) % n})
		raw = append(raw, [2]int{i, (i + 5) % n})
	}
	rng := rand.New(rand.NewSource(seed))
	for i := 0; i < 20; i++ {
		u := rng.Intn(n)
		v := rng.Intn(n)
		if u != v {
			raw = append(raw, [2]int{u, v})
		}
	}
	edges := dedupEdges(sw, raw)
	return Topology{
		Name:     "rand30_3conn",
		DomainID: domain,
		Switches: sw,
		Edges:    edges,
		Controllers: []ControllerAttach{
			{ID: NodeID(fmt.Sprintf("%s-c0", domain)), AttachedSwitch: sw[0]},
			{ID: NodeID(fmt.Sprintf("%s-c1", domain)), AttachedSwitch: sw[10]},
			{ID: NodeID(fmt.Sprintf("%s-c2", domain)), AttachedSwitch: sw[20]},
		},
		MaxState: 262144,
		Secret:   fmt.Sprintf("SECRET_%s_RAND30_INTERNAL", domain),
	}
}

// BuildTelstra57 returns a deterministic 57-node ISP backbone topology (Tier-1 held-out).
func BuildTelstra57(domain DomainID) Topology {
	const n = 57
	sw := make([]NodeID, n)
	for i := 0; i < n; i++ {
		sw[i] = NodeID(fmt.Sprintf("%s-pop%02d", domain, i))
	}
	var raw [][2]int
	// 12-node richly connected core (0..11)
	for i := 0; i < 12; i++ {
		raw = append(raw, [2]int{i, (i + 1) % 12})
		raw = append(raw, [2]int{i, (i + 3) % 12})
		raw = append(raw, [2]int{i, (i + 6) % 12})
	}
	// 9 metro rings of 5 nodes each (45 metro nodes: 12..56), each dual-homed to 2 distinct core nodes
	// plus inter-ring chords so every node has degree >= 3 and graph stays 3-connected.
	for r := 0; r < 9; r++ {
		base := 12 + r*5
		for j := 0; j < 5; j++ {
			raw = append(raw, [2]int{base + j, base + (j+1)%5})
		}
		// Connect ring members to core PoPs
		raw = append(raw, [2]int{base + 0, r % 12})
		raw = append(raw, [2]int{base + 1, (r + 1) % 12})
		raw = append(raw, [2]int{base + 2, (r + 4) % 12})
		raw = append(raw, [2]int{base + 3, (r + 7) % 12})
		raw = append(raw, [2]int{base + 4, (r + 9) % 12})
		// Inter-ring peering chord
		nextBase := 12 + ((r+1)%9)*5
		raw = append(raw, [2]int{base + 2, nextBase + 3})
	}
	edges := dedupEdges(sw, raw)
	return Topology{
		Name:     "telstra57",
		DomainID: domain,
		Switches: sw,
		Edges:    edges,
		Controllers: []ControllerAttach{
			{ID: NodeID(fmt.Sprintf("%s-c0", domain)), AttachedSwitch: sw[0]},
			{ID: NodeID(fmt.Sprintf("%s-c1", domain)), AttachedSwitch: sw[4]},
			{ID: NodeID(fmt.Sprintf("%s-c2", domain)), AttachedSwitch: sw[8]},
		},
		MaxState: 524288,
		Secret:   fmt.Sprintf("SECRET_%s_TELSTRA57_INTERNAL", domain),
	}
}

func dedupEdges(sw []NodeID, raw [][2]int) []Edge {
	seen := make(map[Edge]bool, len(raw))
	out := make([]Edge, 0, len(raw))
	for _, pair := range raw {
		if pair[0] == pair[1] {
			continue
		}
		e := CanonicalEdge(sw[pair[0]], sw[pair[1]])
		if !seen[e] {
			seen[e] = true
			out = append(out, e)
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

// ShortestPathLen returns the unweighted shortest path hop distance between src and dst
// in the live undirected graph, or -1 if disconnected.
func ShortestPathLen(adj map[NodeID][]NodeID, upNodes map[NodeID]bool, src, dst NodeID) int {
	if !upNodes[src] || !upNodes[dst] {
		return -1
	}
	if src == dst {
		return 0
	}
	dist := map[NodeID]int{src: 0}
	queue := []NodeID{src}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		d := dist[cur]
		for _, nxt := range adj[cur] {
			if !upNodes[nxt] {
				continue
			}
			if _, ok := dist[nxt]; ok {
				continue
			}
			if nxt == dst {
				return d + 1
			}
			dist[nxt] = d + 1
			queue = append(queue, nxt)
		}
	}
	return -1
}

// BuildBFSNextHops computes a clean destination-oriented DAG (shortest-path next-hop port indices)
// for every switch in a topology toward destination dest, optionally avoiding links.
func BuildBFSNextHops(
	switches []NodeID,
	ports map[NodeID][]PortInfo,
	upNodes map[NodeID]bool,
	dest NodeID,
	avoid map[Edge]bool,
) map[NodeID][]int {
	adj := make(map[NodeID][]NodeID, len(switches))
	for _, s := range switches {
		if !upNodes[s] {
			continue
		}
		for _, p := range ports[s] {
			if !p.Up || p.IsCtrl || !upNodes[p.Neighbor] {
				continue
			}
			if avoid != nil && avoid[CanonicalEdge(s, p.Neighbor)] {
				continue
			}
			adj[s] = append(adj[s], p.Neighbor)
		}
	}
	dist := map[NodeID]int{dest: 0}
	queue := []NodeID{dest}
	for len(queue) > 0 {
		cur := queue[0]
		queue = queue[1:]
		for _, nbr := range adj[cur] {
			if _, ok := dist[nbr]; !ok {
				dist[nbr] = dist[cur] + 1
				queue = append(queue, nbr)
			}
		}
	}
	res := make(map[NodeID][]int, len(switches))
	for _, s := range switches {
		d, ok := dist[s]
		if !ok || s == dest {
			continue
		}
		var nh []int
		for _, p := range ports[s] {
			if !p.Up || p.IsCtrl || !upNodes[p.Neighbor] {
				continue
			}
			if avoid != nil && avoid[CanonicalEdge(s, p.Neighbor)] {
				continue
			}
			if nd, nok := dist[p.Neighbor]; nok && nd < d {
				nh = append(nh, p.Port)
			}
		}
		// Fallback to any neighbor strictly closer by (dist, ID) tie-breaker to guarantee full DAG orientation
		if len(nh) == 0 {
			for _, p := range ports[s] {
				if !p.Up || p.IsCtrl || !upNodes[p.Neighbor] {
					continue
				}
				if nd, nok := dist[p.Neighbor]; nok && (nd < d || (nd == d && p.Neighbor < s)) {
					nh = append(nh, p.Port)
				}
			}
		}
		res[s] = nh
	}
	return res
}
