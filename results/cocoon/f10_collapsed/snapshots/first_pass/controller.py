"""Flat fault-tolerant data-plane controller for FaultTolerantDC.

Forwarding scheme (per destination switch t, i.e. per group of hosts sharing an
attachment switch):

* Untagged ("normal") traffic always moves strictly downhill in BFS distance to
  t.  A switch with >= 2 downhill neighbours lists all of them in its
  fast-failover group (a single fault can kill at most one of them).
* A switch x with a unique downhill neighbour p lists one or two backup
  neighbours, used only when p (or link x-p) is dead.  The avoided element E
  is switch p (or link x-t when p == t).
* A backup neighbour b recognises the detour by (in_port == x, vlan == 0) and
  tags the packet; tagged packets follow a path towards t in G \\ E, falling
  back to normal rules at switches whose normal primary path avoids E.
* Every detour is chosen (by simulating all source switches under the fault)
  to be node-disjoint from every prefix path that can reach x, so no switch is
  ever visited twice.  When a single backup cannot achieve that, stuck
  packets are grouped by arrival port and extra backups are selected through
  explicit (in_port, vlan == 0) rules at x; no group's backup is ever its own
  in_port, so correctness never relies on fast-failover bounce semantics.
* The destination edge strips the vlan tag on delivery to the host.
"""

import ipaddress
from bisect import bisect_left
from collections import deque

PRIO_ARP = 500
PRIO_DELIVER = 400
PRIO_TAG = 300
PRIO_ENTRY = 200
PRIO_INPORT = 150
PRIO_NORMAL = 100

_INF_CAP = 10 ** 9

_LINK_KEYS = (
    ("u", "v"), ("src", "dst"), ("source", "target"), ("a", "b"),
    ("node1", "node2"), ("from", "to"), ("n1", "n2"), ("s1", "s2"),
    ("endpoint1", "endpoint2"), ("left", "right"), ("src_node", "dst_node"),
    ("node_a", "node_b"), ("end1", "end2"),
)


# ---------------------------------------------------------------------------
# Topology parsing (defensive about schema variations)
# ---------------------------------------------------------------------------

def _node_id(x):
    if isinstance(x, dict):
        for k in ("id", "name", "node", "switch", "host"):
            if k in x:
                return str(x[k])
    return str(x)


def _as_list(obj):
    if obj is None:
        return []
    if isinstance(obj, dict):
        out = []
        for k, v in obj.items():
            if isinstance(v, dict):
                d = dict(v)
                d.setdefault("id", k)
                out.append(d)
            else:
                out.append({"id": k, "value": v})
        return out
    return list(obj)


def _link_ends(link):
    if isinstance(link, (list, tuple)):
        if len(link) >= 2:
            return _node_id(link[0]), _node_id(link[1])
        return None
    if isinstance(link, dict):
        for a, b in _LINK_KEYS:
            if a in link and b in link:
                return _node_id(link[a]), _node_id(link[b])
        for k in ("endpoints", "nodes", "ends", "pair"):
            v = link.get(k)
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                return _node_id(v[0]), _node_id(v[1])
    return None


def _ip_to_int(ip):
    s = str(ip).split("/")[0].strip()
    return int(ipaddress.IPv4Address(s))


def _int_to_ip(v):
    return str(ipaddress.IPv4Address(v))


def _parse(topology):
    raw_switches = _as_list(topology.get("switches"))
    raw_hosts = _as_list(topology.get("hosts"))
    raw_links = topology.get("links") or []
    if isinstance(raw_links, dict):
        raw_links = list(raw_links.values())

    caps = {}
    for sw in raw_switches:
        sid = _node_id(sw)
        cap = None
        if isinstance(sw, dict):
            for k in ("tcam_cap", "TCAM_cap", "tcam_capacity", "tcam", "capacity"):
                if sw.get(k) is not None:
                    cap = sw[k]
                    break
        try:
            caps[sid] = int(cap) if cap is not None else _INF_CAP
        except (TypeError, ValueError):
            caps[sid] = _INF_CAP

    host_ids = set()
    hosts = []
    for h in raw_hosts:
        if not isinstance(h, dict):
            continue
        hid = _node_id(h)
        ip = None
        for k in ("ip", "ip_addr", "ip_address", "ipv4", "address"):
            if h.get(k) is not None:
                ip = h[k]
                break
        att = None
        for k in ("attached_switch", "switch", "attached_to", "edge_switch",
                  "edge", "tor", "leaf"):
            if h.get(k) is not None:
                att = _node_id(h[k])
                break
        host_ids.add(hid)
        hosts.append({"id": hid, "ip": ip, "sw": att})

    pairs = []
    for link in raw_links:
        ends = _link_ends(link)
        if ends is None or ends[0] == ends[1]:
            continue
        pairs.append(ends)

    # Infer missing host attachment from links.
    host_link = {}
    for u, v in pairs:
        if u in host_ids and v not in host_ids:
            host_link.setdefault(u, v)
        elif v in host_ids and u not in host_ids:
            host_link.setdefault(v, u)
    for h in hosts:
        if h["sw"] is None:
            h["sw"] = host_link.get(h["id"])

    switch_ids = set(caps)
    for u, v in pairs:
        for n in (u, v):
            if n not in host_ids:
                switch_ids.add(n)
    for h in hosts:
        if h["sw"] is not None:
            switch_ids.add(h["sw"])
    for s in switch_ids:
        caps.setdefault(s, _INF_CAP)

    adj = {s: set() for s in switch_ids}
    for u, v in pairs:
        if u in host_ids or v in host_ids:
            continue
        adj[u].add(v)
        adj[v].add(u)
    adj = {s: sorted(ns) for s, ns in adj.items()}

    valid_hosts = []
    for h in hosts:
        if h["sw"] is None or h["ip"] is None:
            continue
        try:
            h["ip_int"] = _ip_to_int(h["ip"])
        except (ValueError, TypeError):
            continue
        valid_hosts.append(h)

    return sorted(switch_ids), caps, adj, valid_hosts


# ---------------------------------------------------------------------------
# Destination prefix computation
# ---------------------------------------------------------------------------

def _compute_prefixes(hosts):
    """For each attachment switch, a set of CIDR prefixes covering exactly its
    hosts' IPs and no IP of any other host (globally consistent, disjoint)."""
    by_sw = {}
    for h in hosts:
        by_sw.setdefault(h["sw"], []).append(h["ip_int"])
    result = {}
    for sw, own in by_sw.items():
        own_set = set(own)
        foreign = sorted(h["ip_int"] for h in hosts if h["sw"] != sw)
        nets = set()
        for ip in sorted(own_set):
            chosen = None
            for plen in range(8, 33):
                mask = ((1 << plen) - 1) << (32 - plen)
                lo = ip & mask
                hi = lo | (~mask & 0xFFFFFFFF)
                i = bisect_left(foreign, lo)
                if i < len(foreign) and foreign[i] <= hi:
                    continue
                chosen = (lo, plen)
                break
            if chosen is None:
                chosen = (ip, 32)
            nets.add(chosen)
        kept = []
        for lo, plen in sorted(nets, key=lambda x: (x[1], x[0])):
            covered = False
            for klo, kplen in kept:
                kmask = ((1 << kplen) - 1) << (32 - kplen)
                if (lo & kmask) == klo:
                    covered = True
                    break
            if not covered:
                kept.append((lo, plen))
        result[sw] = ["%s/%d" % (_int_to_ip(lo), plen) for lo, plen in sorted(kept)]
    return result


# ---------------------------------------------------------------------------
# Graph helpers
# ---------------------------------------------------------------------------

def _edge_ok(u, v, avoid):
    if avoid is None:
        return True
    if avoid[0] == "n":
        return u != avoid[1] and v != avoid[1]
    return not ((u == avoid[1] and v == avoid[2]) or (u == avoid[2] and v == avoid[1]))


def _bfs(adj, t, avoid=None, removed=None):
    if avoid is not None and avoid[0] == "n" and avoid[1] == t:
        return {}
    dist = {t: 0}
    dq = deque([t])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v in dist or not _edge_ok(u, v, avoid):
                continue
            if removed is not None and v in removed:
                continue
            dist[v] = dist[u] + 1
            dq.append(v)
    return dist


# ---------------------------------------------------------------------------
# Rule constructors
# ---------------------------------------------------------------------------

def _match(dst_ip=None, in_port=None, vlan=None, is_arp=False):
    return {
        "in_port": in_port,
        "src_ip": None,
        "dst_ip": dst_ip,
        "vlan": vlan,
        "proto": None,
        "dst_port": None,
        "is_arp": is_arp,
    }


def _forward(out_port, backups=(), set_vlan=None, strip_vlan=False, allow_bounce=False):
    act = {
        "type": "forward",
        "out_port": out_port,
        "backup_ports": list(backups),
        "set_vlan": set_vlan,
        "strip_vlan": strip_vlan,
    }
    if allow_bounce:
        act["allow_bounce"] = True
    return act


# ---------------------------------------------------------------------------
# Core synthesis
# ---------------------------------------------------------------------------

def _plan_dest(t, rot, adj, sources, sw_index, rot_off):
    """Plan forwarding towards destination switch t.

    Returns (normal, entries, tags, inport):
      normal[s]          = (out_port, backup_ports)
      entries[(b, x)]    = (next_hop, tag_key)   detour entry at b from x
      tags[(y, tag_key)] = next_hop              tagged forwarding at y
      inport[(x, i)]     = (out_port, backup_ports) for untagged packets
                           arriving at x from i (i None = x's own hosts)
    """
    dist = _bfs(adj, t)
    order = sorted((s for s in dist if s != t), key=lambda z: (dist[z], z))
    downs_of = {}
    for s in order:
        downs = [n for n in adj[s] if dist.get(n) == dist[s] - 1]
        r = (rot + rot_off[s]) % len(downs)
        downs_of[s] = downs[r:] + downs[:r]
    primary = {s: downs_of[s][0] for s in order}
    npath = {t: [t]}
    for s in order:
        npath[s] = [s] + npath[primary[s]]

    good_cache = {}

    def good_of(avoid):
        # Switches whose primary chain to t never touches the avoided element.
        g = good_cache.get(avoid)
        if g is None:
            g = set()
            for y in order:
                q = primary[y]
                if _edge_ok(y, q, avoid) and (q == t or q in g):
                    g.add(y)
            good_cache[avoid] = g
        return g

    tree_cache = {}

    def tree_of(avoid):
        # Shared shortest-path tree towards t in G \ avoid.
        tr = tree_cache.get(avoid)
        if tr is None:
            de = _bfs(adj, t, avoid)
            g = good_of(avoid)
            tr = {}
            for y in de:
                if y == t:
                    continue
                cands = [n for n in adj[y]
                         if de.get(n) == de[y] - 1 and _edge_ok(y, n, avoid)]
                cands.sort(key=lambda n: (n not in g, n))
                tr[y] = cands[0]
            tree_cache[avoid] = tr
        return tr

    def walk_normal(s, fault):
        path = [s]
        cur = s
        while cur != t:
            nxt = None
            for n in downs_of[cur]:
                if _edge_ok(cur, n, fault):
                    nxt = n
                    break
            if nxt is None:
                return path, False
            path.append(nxt)
            cur = nxt
        return path, True

    def trace(b, nh, g, forb, strict):
        # Path of a detoured packet starting at b.  hops lists (node, next)
        # pairs that need rules: the first is the entry rule at b, the rest
        # are tagged-forwarding rules.  strict: must revert to normal
        # forwarding at the first good switch (shared-tree semantics).
        if b in forb:
            return None
        path = [b]
        seen = {b}
        hops = []
        cur = b
        while cur != t:
            if cur in g:
                rest = npath[cur][1:]
                if all(n not in seen and n not in forb for n in rest):
                    return path + rest, hops
                if strict:
                    return None
            n = nh(cur, seen)
            if n is None or n in seen or n in forb:
                return None
            hops.append((cur, n))
            path.append(n)
            seen.add(n)
            cur = n
        return path, hops

    normal = {}
    entries = {}
    tags = {}
    inport = {}

    def cost_of(hops, key):
        c = 0
        for i, (y, _n) in enumerate(hops):
            if i == 0 or (y, key) not in tags:
                c += 1
        return c

    def best_option(x, b, avoid, forb, slot):
        g = good_of(avoid)
        best = None
        tr = tree_of(avoid)
        kd = ("d",) + avoid
        r = trace(b, lambda cur, seen: tr.get(cur), g, forb, True)
        if r is not None:
            best = (cost_of(r[1], kd), len(r[0]), r[1], kd)
            if best[0] == 0:
                return best
        dc = _bfs(adj, t, avoid, forb)
        if b in dc:
            def nh(cur, seen):
                d = dc[cur]
                cands = [n for n in adj[cur]
                         if dc.get(n) == d - 1 and n not in seen
                         and _edge_ok(cur, n, avoid)]
                if not cands:
                    return None
                cands.sort(key=lambda n: (n not in g, n))
                return cands[0]
            kc = ("c", x, slot)
            r = trace(b, nh, g, forb, False)
            if r is not None:
                cand = (cost_of(r[1], kc), len(r[0]), r[1], kc)
                if best is None or cand[:2] < best[:2]:
                    best = cand
        return best

    def commit(x, b, opt):
        hops, key = opt[2], opt[3]
        if hops:
            entries[(b, x)] = (hops[0][1], key)
            for y, n in hops[1:]:
                tags[(y, key)] = n

    for x in order:
        downs = downs_of[x]
        if len(downs) >= 2:
            normal[x] = (downs[0], downs[1:])
            continue
        p = downs[0]
        if p == t:
            avoid = ("l",) + tuple(sorted((x, t)))
            faults = [avoid]
        else:
            avoid = ("n", p)
            faults = [("l",) + tuple(sorted((x, p))), avoid]

        # Prefix paths of every source packet that first gets stuck at x.
        prefs = []
        for f in faults:
            for s in sources:
                if s == t or s not in dist:
                    continue
                if f[0] == "n" and s == f[1]:
                    continue
                path, ok = walk_normal(s, f)
                if not ok and path[-1] == x:
                    prefs.append((frozenset(path), path[-2] if len(path) > 1 else None))

        backups = []
        if prefs:
            # Group stuck packets by the port they arrive at x on (None =
            # hosts attached to x).  Each group gets one backup neighbour
            # whose detour avoids every switch that group already visited;
            # groups not served by the default backup get an in_port rule.
            groups = {}
            for nodes, ip in prefs:
                groups.setdefault(ip, set()).update(nodes)
            gkeys = sorted(groups, key=lambda k: (k is not None, k or ""))
            cands = [b for b in adj[x] if b != p and _edge_ok(x, b, avoid)]
            served = {}      # group key -> backup neighbour
            order_b = []     # backups in the order they were chosen
            remaining = list(gkeys)
            slot = 0
            while remaining:
                best = None
                for b in cands:
                    if b in order_b:
                        continue
                    forb = {x}
                    covered = []
                    opt = None
                    for gk in remaining:
                        trial = forb | groups[gk]
                        o = best_option(x, b, avoid, trial, slot)
                        if o is None:
                            continue
                        forb = trial
                        covered.append(gk)
                        opt = o
                    if not covered:
                        continue
                    miss_none = (None in remaining) and (None not in covered)
                    score = (miss_none, -len(covered), opt[0], opt[1], sw_index[b])
                    if best is None or score < best[0]:
                        best = (score, b, opt, covered)
                if best is None:
                    break
                _s, b, opt, covered = best
                commit(x, b, opt)
                order_b.append(b)
                slot += 1
                for gk in covered:
                    served[gk] = b
                remaining = [gk for gk in remaining if gk not in covered]

            # Best effort for groups without a fully disjoint detour.
            for gk in remaining:
                choice = None
                for b in cands:
                    if b == gk or b in groups[gk] or b in order_b:
                        continue
                    opt = best_option(x, b, avoid, {x}, slot)
                    if opt is None:
                        continue
                    score = (opt[0], opt[1], sw_index[b])
                    if choice is None or score < choice[0]:
                        choice = (score, b, opt)
                if choice is not None:
                    commit(x, choice[1], choice[2])
                    order_b.append(choice[1])
                    slot += 1
                    served[gk] = choice[1]
                else:
                    for b in order_b:
                        if b != gk:
                            served[gk] = b
                            break

            if served:
                if None in served:
                    default = served[None]
                else:
                    cnt = {}
                    for gk, b in served.items():
                        cnt[b] = cnt.get(b, 0) + 1
                    default = min(cnt, key=lambda b: (-cnt[b], order_b.index(b)))
                backups.append(default)
                for gk, b in served.items():
                    if b != default:
                        inport[(x, gk)] = (p, [b])
        normal[x] = (p, backups)

    return normal, entries, tags, inport


def _build(parsed, rot_mode):
    switch_ids, caps, adj, hosts = parsed
    prefixes = _compute_prefixes(hosts)
    sw_index = {s: i for i, s in enumerate(switch_ids)}
    if rot_mode == 0:
        rot_off = sw_index
    else:
        rot_off = {s: 0 for s in switch_ids}

    hosts_on = {}
    for h in hosts:
        hosts_on.setdefault(h["sw"], []).append(h)

    deliver = {s: [] for s in switch_ids}   # list of rule dicts

    for sw, hs in hosts_on.items():
        for h in sorted(hs, key=lambda x: x["ip_int"]):
            deliver[sw].append({
                "priority": PRIO_DELIVER,
                "match": _match(dst_ip="%s/32" % _int_to_ip(h["ip_int"])),
                "action": _forward(h["id"], strip_vlan=True),
            })

    per_switch = {s: [] for s in switch_ids}
    for sw in switch_ids:
        if sw in hosts_on:
            per_switch[sw].append({
                "priority": PRIO_ARP,
                "match": _match(is_arp=True),
                "action": {"type": "arp_reply"},
            })
        per_switch[sw].extend(deliver[sw])

    dsts = sorted(hosts_on)
    for ti, t in enumerate(dsts):
        normal, entries, tags, inport = _plan_dest(t, ti, adj, dsts, sw_index, rot_off)

        # VLAN ids are scoped per destination (rules also match dst_ip).
        used = set(k for (_y, k) in tags) | set(k for (_nh, k) in entries.values())
        vid = {}
        for k in sorted(used, key=repr):
            vid[k] = len(vid) + 1

        for (y, k), nh in sorted(tags.items(), key=lambda kv: (kv[0][0], vid[kv[0][1]])):
            for pfx in prefixes[t]:
                per_switch[y].append({
                    "priority": PRIO_TAG,
                    "match": _match(dst_ip=pfx, vlan=vid[k]),
                    "action": _forward(nh),
                })
        for (b, x), (nh, k) in sorted(entries.items()):
            for pfx in prefixes[t]:
                per_switch[b].append({
                    "priority": PRIO_ENTRY,
                    "match": _match(dst_ip=pfx, in_port=x, vlan=0),
                    "action": _forward(nh, set_vlan=vid[k]),
                })
        for (x, i), (out, backups) in sorted(inport.items(),
                                             key=lambda kv: (kv[0][0], kv[0][1] or "")):
            ports = [i] if i is not None else [h["id"] for h in hosts_on.get(x, [])]
            for port in sorted(ports):
                for pfx in prefixes[t]:
                    per_switch[x].append({
                        "priority": PRIO_INPORT,
                        "match": _match(dst_ip=pfx, in_port=port, vlan=0),
                        "action": _forward(out, backups),
                    })
        for s, (out, backups) in sorted(normal.items()):
            for pfx in prefixes[t]:
                per_switch[s].append({
                    "priority": PRIO_NORMAL,
                    "match": _match(dst_ip=pfx),
                    "action": _forward(out, backups),
                })

    overflow = sum(max(0, len(per_switch[s]) - caps[s]) for s in switch_ids)
    switches_out = {s: {"stages": 1, "rules": per_switch[s]} for s in switch_ids}
    return switches_out, overflow


def synthesize_tables(topology: dict) -> dict:
    """Compile a datacenter topology.json dict into canonical tables.json."""
    parsed = _parse(topology)
    switches_out = None
    best_overflow = None
    for rot_mode in (0, 1):
        cand, overflow = _build(parsed, rot_mode)
        if best_overflow is None or overflow < best_overflow:
            switches_out, best_overflow = cand, overflow
        if overflow == 0:
            break
    topo_id = topology.get("topology_id")
    if topo_id is None:
        topo_id = topology.get("id", topology.get("name", "unknown"))
    return {
        "schema_version": "1.0",
        "topology_id": topo_id,
        "switches": switches_out,
        "parametric_certificate": None,
    }


def generate_parametric_certificate(boundary_name: str):
    """Optional Mode 2 hints: per-switch invariants and a ranking function."""
    return {
        "boundary": boundary_name,
        "mode": "mode2_hints",
        "invariants": [
            "forall s, pkt: pkt.vlan == 0 and forwarded(s, pkt, n) => "
            "dist(n, dst_switch(pkt)) < dist(s, dst_switch(pkt)) or detour_entry(s, n, pkt)",
            "forall s, pkt: pkt.vlan == tag(E) and forwarded(s, pkt, n) => "
            "dist_without(E, n, dst_switch(pkt)) < dist_without(E, s, dst_switch(pkt)) "
            "or normal_path_avoids(E, n, dst_switch(pkt))",
            "forall h, pkt: delivered(HostIn(h, pkt)) => pkt.vlan == 0",
            "forall s: rule_count(s) <= TCAM_cap(s)",
        ],
        "ranking_function": {
            "type": "shortest_path_distance",
            "components": ["is_untagged(pkt)", "dist_without(tag(pkt), s, dst_switch(pkt))",
                           "dist(s, dst_switch(pkt))"],
            "monotone_strict": True,
        },
        "boogie_hints": [],
    }
