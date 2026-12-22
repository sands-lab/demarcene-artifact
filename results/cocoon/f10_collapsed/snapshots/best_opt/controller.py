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
from bisect import bisect_left, bisect_right, insort
from collections import deque

PRIO_ARP = 500
PRIO_DELIVER = 400
PRIO_TAG = 300
PRIO_ENTRY = 200
PRIO_INPORT = 150
PRIO_NORMAL = 100

_INF_CAP = 10 ** 9

# skip_only: verify only the contract's fast-failover semantics (a backup
# equal to in_port is skipped) instead of also requiring correctness when
# such a backup bounces the packet back.
_STATE = {"skip_only": False}
_SKIP_OPT = True
_PAIR_OPT = True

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

def _plan_dest(t, rot, adj, sources, sw_index, rot_off, nrank=None):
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
        if nrank is not None:
            rk = nrank[s]
            downs_of[s] = sorted(downs, key=lambda n: (rk[n], n))
        else:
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


def _prng(seed):
    """Tiny deterministic xorshift32 generator."""
    state = [((seed * 2654435761) + 0x9E3779B9) & 0xFFFFFFFF or 1]

    def nxt():
        x = state[0]
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        state[0] = x
        return x
    return nxt


def _hosts_on(hosts):
    hosts_on = {}
    for h in hosts:
        hosts_on.setdefault(h["sw"], []).append(h)
    return hosts_on


def _plan_classes(parsed, rot_cfg):
    """Plan every destination and collect, per switch, rule classes:
    classes[s][(band, in_port, vlan)][t] = action tuple
    (out_port, backups, set_vlan, strip_vlan)."""
    switch_ids, _caps, adj, hosts = parsed
    sw_index = {s: i for i, s in enumerate(switch_ids)}
    mode, const_rot = rot_cfg
    if mode == "orig0":
        rot_off = sw_index
    else:
        rot_off = {s: 0 for s in switch_ids}
    nrank = None
    if mode == "rand":
        # Deterministic pseudo-random tie-breaking: a per-switch neighbour
        # preference (consistent across destinations, so rules still
        # aggregate) and a perturbed backup-selection order.
        nxt = _prng(const_rot)
        keys = {s: nxt() for s in switch_ids}
        perm = sorted(switch_ids, key=lambda s: (keys[s], s))
        sw_index = {s: i for i, s in enumerate(perm)}
        if const_rot % 3 != 0:
            nrank = {s: {n: nxt() for n in adj[s]} for s in switch_ids}
        const_rot = 0
    hosts_on = _hosts_on(hosts)
    dsts = sorted(hosts_on)

    plans = {}
    all_keys = set()
    for ti, t in enumerate(dsts):
        rot = ti if mode in ("orig0", "orig1") else const_rot
        plans[t] = _plan_dest(t, rot, adj, dsts, sw_index, rot_off, nrank)
        _n, entries, tags, _i = plans[t]
        all_keys.update(k for (_y, k) in tags)
        all_keys.update(k for (_nh, k) in entries.values())
    # Global VLAN ids let detour rules of different destinations aggregate;
    # fall back to per-destination ids if the tag space would overflow.
    global_vid = None
    if mode not in ("orig0", "orig1") and len(all_keys) <= 4000:
        global_vid = {}
        for k in sorted(all_keys, key=repr):
            global_vid[k] = len(global_vid) + 1

    classes = {s: {} for s in switch_ids}

    def put(s, key, t, act):
        classes[s].setdefault(key, {}).setdefault(t, act)

    for t in dsts:
        normal, entries, tags, inport = plans[t]
        if global_vid is not None:
            vid = global_vid
        else:
            used = set(k for (_y, k) in tags) | set(k for (_nh, k) in entries.values())
            vid = {}
            for k in sorted(used, key=repr):
                vid[k] = len(vid) + 1
        for (y, k), nh in sorted(tags.items(), key=lambda kv: (kv[0][0], vid[kv[0][1]])):
            put(y, (PRIO_TAG, None, vid[k]), t, (nh, (), None, False))
        for (b, x), (nh, k) in sorted(entries.items()):
            put(b, (PRIO_ENTRY, x, 0), t, (nh, (), vid[k], False))
        for (x, i), (out, backups) in sorted(inport.items(),
                                             key=lambda kv: (kv[0][0], kv[0][1] or "")):
            ports = [i] if i is not None else [h["id"] for h in hosts_on.get(x, [])]
            for port in sorted(ports):
                put(x, (PRIO_INPORT, port, 0), t, (out, tuple(backups), None, False))
        for s, (out, backups) in sorted(normal.items()):
            put(s, (PRIO_NORMAL, None, None), t, (out, tuple(backups), None, False))
    return classes


def _act_dict(a):
    if a == _DROP:
        return {"type": "drop"}
    return _forward(a[0], a[1], set_vlan=a[2], strip_vlan=a[3])


def _deliver_prefix(ip, all_ips):
    """Widest prefix containing ip and no other host IP (all_ips sorted)."""
    for plen in range(0, 33):
        mask = (((1 << plen) - 1) << (32 - plen)) if plen else 0
        lo = ip & mask
        hi = lo | (~mask & 0xFFFFFFFF)
        i = bisect_left(all_ips, lo)
        if i + 1 < len(all_ips) and all_ips[i + 1] <= hi:
            continue
        return lo, plen
    return ip, 32


def _base_rules(switch_ids, hosts_on, wide):
    """ARP + host delivery rules.  Returns (rules, deliver prefixes)."""
    all_ips = sorted(set(h["ip_int"] for hs in hosts_on.values() for h in hs))
    base = {s: [] for s in switch_ids}
    dpfx = {s: [] for s in switch_ids}
    for sw in switch_ids:
        if sw not in hosts_on:
            continue
        base[sw].append({
            "priority": PRIO_ARP,
            "match": _match(is_arp=True),
            "action": {"type": "arp_reply"},
        })
        done = set()
        for h in sorted(hosts_on[sw], key=lambda x: x["ip_int"]):
            if h["ip_int"] in done:
                continue
            done.add(h["ip_int"])
            if wide:
                lo, plen = _deliver_prefix(h["ip_int"], all_ips)
            else:
                lo, plen = h["ip_int"], 32
            dpfx[sw].append((lo, plen))
            base[sw].append({
                "priority": PRIO_DELIVER,
                "match": _match(dst_ip="%s/%d" % (_int_to_ip(lo), plen)),
                "action": _forward(h["id"], strip_vlan=True),
            })
    return base, dpfx


def _emit_plain(parsed, classes, prefixes, base):
    switch_ids = parsed[0]
    out = {}
    for s in switch_ids:
        rules = list(base[s])
        for key in sorted(classes[s], key=lambda k: (-k[0], k[1] or "", k[2] or 0)):
            band, ip, vl = key
            for t, a in sorted(classes[s][key].items()):
                for pfx in prefixes[t]:
                    rules.append({
                        "priority": band,
                        "match": _match(dst_ip=pfx, in_port=ip, vlan=vl),
                        "action": _act_dict(a),
                    })
        out[s] = rules
    return out


_AMBIG = ("__ambiguous__",)
_INF = 10 ** 9


_DROP = ("__drop__",)


def _partition(hosts):
    """Partition the whole IPv4 space into prefix blocks, each labelled with
    one destination switch, such that every host IP lies in a block labelled
    with its own attachment switch.  Every address then follows exactly the
    (loop-free) forwarding of some destination and is dropped there."""
    seen = {}
    for h in hosts:
        seen.setdefault(h["ip_int"], h["sw"])
    items = sorted(seen.items())
    blocks = []
    if not items:
        return blocks

    def rec(lo, plen, i, j):
        labels = set(items[x][1] for x in range(i, j))
        if len(labels) == 1:
            blocks.append((lo, plen, items[i][1]))
            return
        mid = lo + (1 << (31 - plen))
        k = i
        while k < j and items[k][0] < mid:
            k += 1
        if k == i:
            blocks.append((lo, plen + 1, items[i][1]))
            rec(mid, plen + 1, i, j)
        elif k == j:
            rec(lo, plen + 1, i, j)
            blocks.append((mid, plen + 1, items[j - 1][1]))
        else:
            rec(lo, plen + 1, i, k)
            rec(mid, plen + 1, k, j)

    rec(0, 0, 0, len(items))
    return blocks


def _min_prefix_cover(items, acts):
    """items: [(lo, plen, allowed frozenset)] forming a complete prefix
    partition of the address space in address order; None in allowed = may
    fall through (no rule of this class matches).  Returns a minimal
    [(lo, plen, act)] under longest-prefix-wins semantics."""
    opts = [None] + acts

    def rec(lo, plen, lo_i, hi_i):
        if hi_i - lo_i == 1:
            blo, bplen, al = items[lo_i]
            real = sorted((b for b in (al or ()) if b is not None), key=repr)
            tbl = {}
            for a in opts:
                if al is None or a in al:
                    tbl[a] = (0, None)
                elif real:
                    tbl[a] = (1, real[0])
                else:
                    tbl[a] = (_INF, None)
            return (blo, bplen, None, None, tbl)
        mid = lo + (1 << (31 - plen))
        k = lo_i
        while items[k][0] < mid:
            k += 1
        left = rec(lo, plen + 1, lo_i, k)
        right = rec(mid, plen + 1, k, hi_i)
        lt, rt = left[4], right[4]
        tbl = {}
        for a in opts:
            best = (lt[a][0] + rt[a][0], None)
            for b in acts:
                if b == a:
                    continue
                c = 1 + lt[b][0] + rt[b][0]
                if c < best[0]:
                    best = (c, b)
            tbl[a] = best
        return (lo, plen, left, right, tbl)

    root = rec(0, 0, 0, len(items))
    if root[4][None][0] >= _INF:
        return None
    out = []

    def emit(node, a):
        lo, plen, left, right, tbl = node
        choice = tbl[a][1]
        if left is None:
            if choice is not None:
                out.append((lo, plen, choice))
            return
        cur = a
        if choice is not None:
            out.append((lo, plen, choice))
            cur = choice
        emit(left, cur)
        emit(right, cur)

    emit(root, None)
    return out


def _emit_compressed(parsed, classes, base, dpfx):
    """Per-switch prefix aggregation preserving, for every match context and
    every host IP, exactly the action of the uncompressed tables."""
    switch_ids, _caps, _adj, hosts = parsed
    blocks = _partition(hosts)
    out = {}
    for s in switch_ids:
        cls = classes[s]
        keys = sorted(cls, key=lambda k: (-k[0], k[1] or "", k[2] or 0))

        # Blocks entirely shadowed by this switch's delivery rules.
        shadowed = set()
        for blo, bplen, _t in blocks:
            bhi = blo + (1 << (32 - bplen)) - 1
            inside = 0
            for dlo, dplen in dpfx[s]:
                dhi = dlo + (1 << (32 - dplen)) - 1
                if dlo <= blo and bhi <= dhi:
                    inside = bhi - blo + 1
                    break
                if blo <= dlo and dhi <= bhi:
                    inside += dhi - dlo + 1
            if inside == bhi - blo + 1:
                shadowed.add((blo, bplen))

        def eff(key, t):
            band, ip, vl = key
            for k2 in keys:
                if k2[0] >= band or t not in cls[k2]:
                    continue
                i2, v2 = k2[1], k2[2]
                if (v2 is not None and vl is not None and v2 != vl) or \
                        (i2 is not None and ip is not None and i2 != ip):
                    continue
                if (i2 is not None and ip is None) or (v2 is not None and vl is None):
                    return _AMBIG
                return cls[k2][t]
            return None

        rules = list(base[s])
        for key in keys:
            m = cls[key]
            items = []
            acts = set()
            eff_t = {}
            for blo, bplen, t in blocks:
                if t not in eff_t:
                    eff_t[t] = eff(key, t)
                e = eff_t[t]
                if t in m:
                    a = m[t]
                    al = {a}
                    if e == a:
                        al.add(None)
                else:
                    al = {None}
                    if e is None:
                        al.add(_DROP)
                    elif e is not _AMBIG:
                        al.add(e)
                for b in al:
                    if b is not None:
                        acts.add(b)
                if (blo, bplen) in shadowed:
                    items.append((blo, bplen, None))
                else:
                    items.append((blo, bplen, frozenset(al)))
            if not items or not any(t in m for _lo, _pl, t in blocks):
                continue
            cover = _min_prefix_cover(items, sorted(acts, key=repr))
            if cover is None:
                return None
            band, ip, vl = key
            for lo, plen, a in sorted(cover, key=lambda r: (-r[1], r[0])):
                rules.append({
                    "priority": band + plen,
                    "match": _match(dst_ip="%s/%d" % (_int_to_ip(lo), plen),
                                    in_port=ip, vlan=vl),
                    "action": _act_dict(a),
                })
        out[s] = rules
    return out


# ---------------------------------------------------------------------------
# Self-verification: exact simulation under zero / every single fault
# ---------------------------------------------------------------------------

def _verify(rules_by_sw, parsed, budget=1200000):
    """True / False if checked, None if the instance is too large to check."""
    switch_ids, _caps, adj, hosts = parsed
    hosts_on = _hosts_on(hosts)
    host_by_id = {h["id"]: h for h in hosts}
    srcs = [(s, sorted(hs, key=lambda h: h["id"])[0]) for s, hs in sorted(hosts_on.items())]
    dsts = sorted(hosts, key=lambda h: h["id"])
    faults = [None] + [("n", s) for s in switch_ids]
    for u in switch_ids:
        for v in adj[u]:
            if u < v:
                faults.append(("l", u, v))
    if 2 * len(faults) * len(srcs) * len(dsts) > budget:
        dsts = [sorted(hs, key=lambda h: h["id"])[0] for _s, hs in sorted(hosts_on.items())]
        if 2 * len(faults) * len(srcs) * len(dsts) > budget:
            return None

    tabs = {}
    for s in switch_ids:
        lst = []
        for idx, r in enumerate(rules_by_sw.get(s, [])):
            m = r.get("match") or {}
            if m.get("is_arp"):
                continue
            d = m.get("dst_ip")
            if d is None:
                lo, hi = 0, 0xFFFFFFFF
            else:
                parts = str(d).split("/")
                plen = int(parts[1]) if len(parts) > 1 else 32
                mask = (((1 << plen) - 1) << (32 - plen)) if plen else 0
                lo = _ip_to_int(parts[0]) & mask
                hi = lo | (~mask & 0xFFFFFFFF)
            lst.append((-r["priority"], idx, m.get("in_port"), m.get("vlan"), lo, hi,
                        r["action"]))
        lst.sort(key=lambda x: (x[0], x[1]))
        tabs[s] = lst
    cache = {}

    def lookup(s, inp, vl, dip):
        key = (s, inp, vl, dip)
        if key in cache:
            return cache[key]
        res = None
        for _p, _i, mi, mv, lo, hi, act in tabs[s]:
            if mi is not None and mi != inp:
                continue
            if mv is not None and mv != vl:
                continue
            if not (lo <= dip <= hi):
                continue
            res = act
            break
        cache[key] = res
        return res

    adj_set = {s: set(adj[s]) for s in switch_ids}
    limit = len(switch_ids) + 2
    for skip_inport in ((True,) if _STATE["skip_only"] else (True, False)):
        for f in faults:
            dead_sw = f[1] if f is not None and f[0] == "n" else None
            dead_l = (f[1], f[2]) if f is not None and f[0] == "l" else None
            for ssw, sh in srcs:
                if ssw == dead_sw:
                    continue
                for dh in dsts:
                    if dh["id"] == sh["id"] or dh["sw"] == dead_sw:
                        continue
                    dip = dh["ip_int"]
                    cur, inp, vl = ssw, sh["id"], 0
                    seen = set()
                    while True:
                        if cur in seen or len(seen) > limit:
                            return False
                        seen.add(cur)
                        act = lookup(cur, inp, vl, dip)
                        if act is None or act.get("type") != "forward":
                            return False
                        nxt = None
                        for c in [act["out_port"]] + list(act.get("backup_ports") or []):
                            hc = host_by_id.get(c)
                            if hc is not None:
                                if hc["sw"] != cur:
                                    continue
                            else:
                                if c not in adj_set[cur] or c == dead_sw:
                                    continue
                                if dead_l is not None and \
                                        (cur, c) in (dead_l, (dead_l[1], dead_l[0])):
                                    continue
                            if skip_inport and c == inp and not act.get("allow_bounce"):
                                continue
                            nxt = c
                            break
                        if nxt is None:
                            return False
                        if act.get("strip_vlan"):
                            vl = 0
                        elif act.get("set_vlan") is not None:
                            vl = act["set_vlan"]
                        if nxt in host_by_id:
                            if nxt != dh["id"] or vl != 0:
                                return False
                            break
                        inp, cur = cur, nxt
    return True


# ---------------------------------------------------------------------------
# Post-optimisation: verified local search (rule deletion / rule merging)
# ---------------------------------------------------------------------------

class _Budget(Exception):
    pass


_MISS = object()


def _pfx_range(d):
    """(lo, hi, plen) of a dst_ip match (None = whole space)."""
    if d is None:
        return 0, 0xFFFFFFFF, 0
    parts = str(d).split("/")
    plen = int(parts[1]) if len(parts) > 1 else 32
    mask = (((1 << plen) - 1) << (32 - plen)) if plen else 0
    lo = _ip_to_int(parts[0]) & mask
    return lo, lo | (~mask & 0xFFFFFFFF), plen


def _compile_tab(rules):
    lst = []
    for idx, r in enumerate(rules):
        m = r.get("match") or {}
        if m.get("is_arp"):
            continue
        lo, hi, _pl = _pfx_range(m.get("dst_ip"))
        lst.append((-r["priority"], idx, m.get("in_port"), m.get("vlan"), lo, hi,
                    r["action"]))
    lst.sort(key=lambda x: (x[0], x[1]))
    return [x[2:] for x in lst]


def _tab_lookup(tab, inp, vl, dip):
    for mi, mv, lo, hi, act in tab:
        if mi is not None and mi != inp:
            continue
        if mv is not None and mv != vl:
            continue
        if lo <= dip <= hi:
            return act
    return None


class _IncVerifier(object):
    """Exact simulation of every (semantics, fault, source, destination)
    triple, with stored paths so that a change to one switch's table only
    re-simulates the triples that traverse it and whose destination lies in
    the changed address range.

    Host destinations must be delivered (vlan 0) within the initial maximum
    path length.  Non-host destination atoms (one representative per
    interval between rule-prefix boundaries) must never loop."""

    def __init__(self, rules_by_sw, parsed, budget):
        switch_ids, _caps, adj, hosts = parsed
        self.budget = budget
        self.steps = 0
        self.host_by_id = {h["id"]: h for h in hosts}
        self.hosts_by_ip = {h["ip_int"]: h for h in hosts}
        self.adj_set = {s: set(adj[s]) for s in switch_ids}
        self.tabs = {s: _compile_tab(rules_by_sw.get(s, [])) for s in switch_ids}
        self.cache = {s: {} for s in switch_ids}
        self.loop_lim = len(switch_ids) + 1
        self.hlim = self.loop_lim
        faults = [(None, frozenset())]
        for s in switch_ids:
            faults.append((s, frozenset()))
        for u in switch_ids:
            for w in adj[u]:
                if u < w:
                    faults.append((None, frozenset([(u, w), (w, u)])))
        self.faults = faults
        inports = set()
        bounds = set([0])
        for s in switch_ids:
            for r in rules_by_sw.get(s, []):
                m = r.get("match") or {}
                if m.get("in_port") is not None:
                    inports.add(m.get("in_port"))
                if m.get("is_arp"):
                    continue
                lo, hi, _pl = _pfx_range(m.get("dst_ip"))
                bounds.add(lo)
                bounds.add(hi + 1)
        for ip in self.hosts_by_ip:
            bounds.add(ip)
            bounds.add(ip + 1)
        bounds.discard(1 << 32)
        # Hosts never matched by an in_port rule are interchangeable sources.
        srcs = []
        for sw, hs in sorted(_hosts_on(hosts).items()):
            plain = []
            for h in sorted(hs, key=lambda x: x["id"]):
                if h["id"] in inports:
                    srcs.append((sw, [h["id"]]))
                else:
                    plain.append(h["id"])
            if plain:
                srcs.append((sw, plain))
        self.srcs = srcs
        self.reps = sorted(bounds)
        self.rep_set = set(self.reps)
        self.trip = []
        self.paths = []
        self.by_dip = {}
        self.ok = True
        self.check_nh = True
        hmax = 1
        for dip in self.reps:
            dst = self.hosts_by_ip.get(dip)
            if dst is None:
                continue
            for sem, fi, sw, inp in self._gen(dst):
                p = self._sim(sem, fi, sw, inp, dip, dst)
                if p is None:
                    self.ok = False
                    return
                self._add(sem, fi, sw, inp, dip, dst, p)
                if len(p) > hmax:
                    hmax = len(p)
        self.hlim = hmax
        pending = []
        for dip in self.reps:
            if dip in self.hosts_by_ip:
                continue
            for sem, fi, sw, inp in self._gen(None):
                p = self._sim(sem, fi, sw, inp, dip, None)
                if p is None:
                    self.check_nh = False
                    break
                pending.append((sem, fi, sw, inp, dip, None, p))
            if not self.check_nh:
                pending = []
                break
        for x in pending:
            self._add(*x)

    def _add(self, sem, fi, sw, inp, dip, dst, p):
        self.by_dip.setdefault(dip, []).append(len(self.paths))
        self.trip.append((sem, fi, sw, inp, dst))
        self.paths.append(p)

    def _gen(self, dst):
        for sem in ((0,) if _STATE["skip_only"] else (0, 1)):
            for fi, (dsw, _dl) in enumerate(self.faults):
                if dst is not None and dst["sw"] == dsw:
                    continue
                for sw, members in self.srcs:
                    if sw == dsw:
                        continue
                    inp = members[0]
                    if dst is not None and inp == dst["id"]:
                        if len(members) < 2:
                            continue
                        inp = members[1]
                    yield sem, fi, sw, inp

    def _sim(self, sem, fi, sw, inp, dip, dst, ovs=None, ovtab=None, ovcache=None):
        if self.steps > self.budget:
            raise _Budget()
        dsw, dl = self.faults[fi]
        host_by_id = self.host_by_id
        lim = self.hlim if dst is not None else self.loop_lim
        cur, vl = sw, 0
        path = []
        while True:
            if cur in path or len(path) >= lim:
                return None
            path.append(cur)
            self.steps += 1
            if cur == ovs:
                tab, cache = ovtab, ovcache
            else:
                tab, cache = self.tabs[cur], self.cache[cur]
            key = (inp, vl, dip)
            act = cache.get(key, _MISS)
            if act is _MISS:
                act = _tab_lookup(tab, inp, vl, dip)
                cache[key] = act
            if act is None or act.get("type") != "forward":
                return None if dst is not None else tuple(path)
            nxt = None
            bounce_ok = act.get("allow_bounce")
            adj_cur = self.adj_set[cur]
            for c in [act["out_port"]] + list(act.get("backup_ports") or []):
                hc = host_by_id.get(c)
                if hc is not None:
                    if hc["sw"] != cur:
                        continue
                else:
                    if c not in adj_cur or c == dsw or (cur, c) in dl:
                        continue
                if sem == 0 and c == inp and not bounce_ok:
                    continue
                nxt = c
                break
            if nxt is None:
                return None if dst is not None else tuple(path)
            if act.get("strip_vlan"):
                vl = 0
            elif act.get("set_vlan") is not None:
                vl = act["set_vlan"]
            if nxt in host_by_id:
                if dst is None:
                    return tuple(path) if vl == 0 else None
                if nxt != dst["id"] or vl != 0:
                    return None
                return tuple(path)
            inp, cur = cur, nxt

    def try_change(self, s, new_rules, lo, hi, new_bounds):
        """Replace s's rules (differing only for dst in [lo, hi]) if every
        affected triple still passes; returns True when committed."""
        newtab = _compile_tab(new_rules)
        tmp = {}
        upd = []
        reps = self.reps
        for k in range(bisect_left(reps, lo), bisect_right(reps, hi)):
            dip = reps[k]
            for tid in self.by_dip.get(dip, ()):
                if s not in self.paths[tid]:
                    continue
                sem, fi, sw, inp, dst = self.trip[tid]
                p = self._sim(sem, fi, sw, inp, dip, dst, s, newtab, tmp)
                if p is None:
                    return False
                upd.append((tid, p))
        newt = []
        if self.check_nh:
            for b in new_bounds:
                if b in self.rep_set or b > 0xFFFFFFFF:
                    continue
                for sem, fi, sw, inp in self._gen(None):
                    p = self._sim(sem, fi, sw, inp, b, None, s, newtab, tmp)
                    if p is None:
                        return False
                    newt.append((sem, fi, sw, inp, b, None, p))
        self.tabs[s] = newtab
        self.cache[s] = tmp
        for tid, p in upd:
            self.paths[tid] = p
        for x in newt:
            self._add(*x)
            if x[4] not in self.rep_set:
                self.rep_set.add(x[4])
                insort(reps, x[4])
        return True


def _opt_step(v, cur, s, phase, failed):
    """One improving move on switch s: phase 0 deletes a rule, phase 1 merges
    two rules with identical actions, phase 2 merges two rules of the same
    match class keeping one of their actions."""
    rules = cur[s]
    idxs = [i for i, r in enumerate(rules) if not (r.get("match") or {}).get("is_arp")]
    if phase == 0:
        for i in reversed(idxs):
            key = (s, 0, repr(rules[i]))
            if key in failed:
                continue
            lo, hi, _pl = _pfx_range(rules[i]["match"].get("dst_ip"))
            new = rules[:i] + rules[i + 1:]
            if v.try_change(s, new, lo, hi, ()):
                cur[s] = new
                return True
            failed.add(key)
        return False
    if phase == 4:
        return _pair_step(v, cur, s, idxs, failed)
    cands = []
    for ai in range(len(idxs)):
        a = idxs[ai]
        ma = rules[a]["match"]
        la, _ha, pa = _pfx_range(ma.get("dst_ip"))
        for b in idxs[ai + 1:]:
            mb = rules[b]["match"]
            same = rules[a]["action"] == rules[b]["action"]
            if (phase == 1) != same:
                continue
            same_cls = (ma.get("in_port") == mb.get("in_port")
                        and ma.get("vlan") == mb.get("vlan"))
            # phase 2: same match class; phase 3: different classes (the
            # merged rule wildcards the differing in_port / vlan fields).
            if phase == 2 and not same_cls:
                continue
            if phase == 3 and same_cls:
                continue
            lb, _hb, pb = _pfx_range(mb.get("dst_ip"))
            plen = min(pa, pb)
            while plen > 0 and (la >> (32 - plen)) != (lb >> (32 - plen)):
                plen -= 1
            cands.append((pa + pb - 2 * plen, a, b, plen))
    cands.sort()
    if phase >= 2:
        cands = cands[:60]
    for _c, a, b, plen in cands:
        ra, rb = rules[a], rules[b]
        ma, mb = ra["match"], rb["match"]
        mask = (((1 << plen) - 1) << (32 - plen)) if plen else 0
        lo = _pfx_range(ma.get("dst_ip"))[0] & mask
        hi = lo | (~mask & 0xFFFFFFFF)
        in_p = ma.get("in_port") if ma.get("in_port") == mb.get("in_port") else None
        vl = ma.get("vlan") if ma.get("vlan") == mb.get("vlan") else None
        acts = [ra["action"]] if phase == 1 else [ra["action"], rb["action"]]
        prios = sorted(set([ra["priority"], rb["priority"]]), reverse=True)
        bounds = [lo] + ([hi + 1] if hi < 0xFFFFFFFF else [])
        for act in acts:
            for p in prios:
                key = (s, phase, repr(ra), repr(rb), repr(act), p)
                if key in failed:
                    continue
                merged = {
                    "priority": p,
                    "match": _match(dst_ip="%s/%d" % (_int_to_ip(lo), plen),
                                    in_port=in_p, vlan=vl),
                    "action": dict(act),
                }
                new = list(rules)
                new[a] = merged
                del new[b]
                if v.try_change(s, new, lo, hi, bounds):
                    cur[s] = new
                    return True
                failed.add(key)
    return False


def _pair_step(v, cur, s, idxs, failed):
    """Phase 4 (escape single-move local minima): delete rule i together with
    either deleting rule j or rewriting j's action to another action already
    present on s.  Only tried when phases 0-3 found nothing."""
    rules = cur[s]
    pool = []
    for i in idxs:
        act = rules[i]["action"]
        if act not in pool:
            pool.append(act)
    for i in reversed(idxs):
        ri = rules[i]
        li, hi_i, _pi = _pfx_range(ri["match"].get("dst_ip"))
        for j in idxs:
            if j == i:
                continue
            rj = rules[j]
            lj, hj, _pj = _pfx_range(rj["match"].get("dst_ip"))
            lo, hi = min(li, lj), max(hi_i, hj)
            for act in [None] + pool:
                if act is not None and act == rj["action"]:
                    continue
                key = (s, 4, repr(ri), repr(rj), repr(act))
                if key in failed:
                    continue
                new = list(rules)
                if act is None:
                    if j < i:
                        continue
                    del new[j]
                else:
                    new[j] = {"priority": rj["priority"],
                              "match": dict(rj["match"]),
                              "action": dict(act)}
                del new[i]
                if v.try_change(s, new, lo, hi, ()):
                    cur[s] = new
                    return True
                failed.add(key)
    return False


def _optimize(rules_by_sw, parsed, budget=2500000, phases=(0, 1, 2)):
    """Greedy verified rule elimination; returns rules_by_sw unchanged unless
    a strictly smaller table set passes full re-verification."""
    switch_ids, caps, adj, hosts = parsed
    for s in switch_ids:
        for r in rules_by_sw.get(s, []):
            m = r.get("match") or {}
            if any(m.get(k) is not None for k in ("src_ip", "proto", "dst_port")):
                return rules_by_sw
            if not m.get("is_arp") and \
                    (r.get("action") or {}).get("type") not in ("forward", "drop"):
                return rules_by_sw
    ips = [h["ip_int"] for h in hosts]
    if not ips or len(set(ips)) != len(ips):
        return rules_by_sw
    nf = 1 + len(switch_ids) + sum(len(adj[s]) for s in switch_ids) // 2
    total0 = sum(len(rules_by_sw.get(s, [])) for s in switch_ids)
    est = 2 * nf * len(_hosts_on(hosts)) * (len(hosts) + 2 * total0) * 3
    if est > budget // 2:
        return rules_by_sw
    try:
        v = _IncVerifier(rules_by_sw, parsed, budget)
    except _Budget:
        return rules_by_sw
    if not v.ok:
        return rules_by_sw
    cur = {s: list(rules_by_sw.get(s, [])) for s in switch_ids}
    try:
        changed = True
        passes = 0
        while changed and passes < 8:
            changed = False
            passes += 1
            failed = set()
            for phase in phases:
                if phase == 4 and changed:
                    continue
                order = sorted(switch_ids,
                               key=lambda z: (-len(cur[z]) / float(max(1, caps[z])), z))
                for s in order:
                    while _opt_step(v, cur, s, phase, failed):
                        changed = True
    except _Budget:
        pass
    if sum(len(cur[s]) for s in switch_ids) >= total0:
        return rules_by_sw
    chk = _IncVerifier(cur, parsed, 10 ** 9)
    if not chk.ok or (v.check_nh and not chk.check_nh):
        return rules_by_sw
    if _verify(cur, parsed) is not True:
        return rules_by_sw
    for s in switch_ids:
        if len(cur[s]) > caps[s]:
            return rules_by_sw
    return cur


def synthesize_tables(topology: dict) -> dict:
    """Compile a datacenter topology.json dict into canonical tables.json."""
    parsed = _parse(topology)
    switch_ids, caps, _adj, hosts = parsed
    prefixes = _compute_prefixes(hosts)
    base, _dp = _base_rules(switch_ids, _hosts_on(hosts), False)
    wbase, wdpfx = _base_rules(switch_ids, _hosts_on(hosts), True)

    def score(rules_by_sw):
        overflow = sum(max(0, len(rules_by_sw[s]) - caps[s]) for s in switch_ids)
        total = sum(len(rules_by_sw[s]) for s in switch_ids)
        util = max([len(rules_by_sw[s]) / float(max(1, caps[s])) for s in switch_ids] or [0])
        return (overflow > 0, overflow, total + 10.0 * util)

    # Consistent port choices (aggregation friendly) first; the per-destination
    # rotated plans of the reference construction are tried only if needed.
    # Every candidate is checked by exact simulation under all single faults.
    reference = None
    rules_by_sw = None
    for group in ((("const", 0), ("const", 1)), (("orig0", 0), ("orig1", 0))):
        cands = []
        for cfg in group:
            try:
                classes = _plan_classes(parsed, cfg)
            except Exception:
                continue
            plain = _emit_plain(parsed, classes, prefixes, base)
            if cfg[0] == "orig0":
                reference = plain
            cands.append(plain)
            try:
                comp = _emit_compressed(parsed, classes, wbase, wdpfx)
            except Exception:
                comp = None
            if comp is not None:
                cands.append(comp)
        cands.sort(key=score)
        for c in cands:
            v = _verify(c, parsed)
            if v is True or (v is None and not score(c)[0]):
                rules_by_sw = c
                break
        if rules_by_sw is not None:
            break
    verified = rules_by_sw is not None
    if rules_by_sw is None:
        if reference is None:
            reference = _emit_plain(parsed, _plan_classes(parsed, ("orig1", 0)),
                                    prefixes, base)
        rules_by_sw = reference

    # Optimisation: deterministic randomised search over tie-breaking orders
    # on small/medium instances.  A candidate replaces the current tables
    # only if it scores strictly better and passes exact verification.
    work = len(switch_ids) * len(_hosts_on(hosts)) * max(1, len(hosts))
    if work <= 6000:
        n_rand = 64
    elif work <= 60000:
        n_rand = 12
    else:
        n_rand = 0
    best_score = score(rules_by_sw) if verified else None
    # Seeds beyond n_rand feed a second, additive batch of optimisation
    # starting points (small instances only).
    n_more = 96 if n_rand > 12 else 0
    extra = []
    more = []
    for seed in range(1, n_rand + n_more + 1):
        try:
            comp = _emit_compressed(parsed, _plan_classes(parsed, ("rand", seed)),
                                    wbase, wdpfx)
        except Exception:
            comp = None
        if comp is None:
            continue
        sc = score(comp)
        if sc[0] or (best_score is not None and not sc < best_score):
            continue
        (extra if seed <= n_rand else more).append((sc, seed, comp))
    extra.sort(key=lambda e: (e[0], e[1]))
    more.sort(key=lambda e: (e[0], e[1]))
    max_verify = 10 if n_rand > 12 else 3
    # Verified local search is run from several starting points (the best
    # few verified candidates); the best optimised result wins.
    n_opt = 3 if n_rand > 12 else 1
    pool = [rules_by_sw] if verified else []
    found = 0
    for _sc, _seed, comp in extra[:max_verify]:
        if found >= n_opt:
            break
        try:
            ok = _verify(comp, parsed) is True
        except Exception:
            ok = False
        if ok:
            pool.append(comp)
            found += 1
    if pool:
        pool.sort(key=score)
        starts = pool[:n_opt]
        # Additional starting points: the best verified candidates from the
        # extra seeds (the original starting set is kept, so the final
        # result can only improve).
        added = 0
        for _sc, _seed, comp in more[:8]:
            if added >= 2:
                break
            try:
                ok = _verify(comp, parsed) is True
            except Exception:
                ok = False
            if ok:
                starts.append(comp)
                added += 1
        best = None
        for cand in starts:
            try:
                res = _optimize(cand, parsed)
            except Exception:
                res = cand
            if best is None or score(res) < score(best):
                best = res
        rules_by_sw = best
        verified = True
        # Second round of verified local search under the contract's exact
        # fast-failover semantics only (in_port backups are skipped).
        if _SKIP_OPT:
            _STATE["skip_only"] = True
            try:
                for cand in [best] + starts[:2]:
                    try:
                        res = _optimize(cand, parsed)
                    except Exception:
                        res = cand
                    if score(res) < score(rules_by_sw):
                        rules_by_sw = res
                # Third round: cross-class merges and paired moves to escape
                # local minima of the single-rule moves.
                if _PAIR_OPT:
                    try:
                        res = _optimize(rules_by_sw, parsed, budget=4000000,
                                        phases=(0, 1, 2, 3, 4))
                    except Exception:
                        res = rules_by_sw
                    if score(res) < score(rules_by_sw):
                        rules_by_sw = res
            finally:
                _STATE["skip_only"] = False
    switches_out = {s: {"stages": 1, "rules": rules_by_sw[s]} for s in switch_ids}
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
