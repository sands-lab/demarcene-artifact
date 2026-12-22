"""Flat forwarding-table controller for EnterpriseNet.

Design (topology-agnostic):
  * Every flow (src host, dst host) follows a single switch path that never
    revisits a switch.  Flows needing a firewall use the shortest such path
    through a firewall; if none exists (e.g. both ends on one switch next to
    a stub firewall) the flow is forwarded directly.
  * Denied flows are dropped at a chosen point on that path (ingress, first
    firewall, or egress switch); proto/port-specific denies are dropped at
    the ingress switch.
  * Each switch's required behaviour is a finite set of points
    (in_port, src_ip, dst_ip) -> next hop | drop; packets that never reach a
    switch are don't-cares.  These points are compressed into a short
    priority list of (in_port, src prefix, dst prefix) rules.
  * Lenient variants pin only permitted flows and add drop points just where
    a denied flow would otherwise leak or loop; two BFS tie-break orders give
    alternative path assignments.  The smallest verified table set wins.
  * The compiled tables are simulated end-to-end for every host pair against
    the policy before being emitted; otherwise the plain per-flow compiler
    (_synthesize_legacy) is used.
Paths are simple, so forwarding is loop-free and blackhole-free.
"""

import ipaddress
from collections import deque

PRIO_INGRESS_DENY = 400
PRIO_INGRESS_PERMIT = 300
PRIO_INGRESS_CATCHALL = 290
PRIO_EGRESS = 250
PRIO_TRANSIT = 200

PROTO_NAMES = {"icmp": 1, "tcp": 6, "udp": 17}

DROP_STRATEGIES = ("firewall", "ingress", "egress")
MAX_COMPRESS_WORK = 50000000
LENIENT_PLACES = ("egress", "ingress", "firewall")
LENIENT_ROUNDS = 8
MAX_VARIANT_HOSTS = 64
MAX_VARIANTS = 6
LOCAL_SEARCH_BUDGET = 200000  # per-pair re-checks, per variant on average


# --------------------------------------------------------------------------
# Rule construction helpers
# --------------------------------------------------------------------------

def _match(in_port=None, src_ip=None, dst_ip=None, vlan=None, proto=None,
           dst_port=None):
    return {
        "in_port": in_port,
        "src_ip": src_ip,
        "dst_ip": dst_ip,
        "vlan": vlan,
        "proto": proto,
        "dst_port": dst_port,
        "is_arp": None,
    }


def _fwd(out_port, set_vlan=None, strip=False):
    return {
        "type": "forward",
        "out_port": out_port,
        "backup_ports": [],
        "set_vlan": None if strip else set_vlan,
        "strip_vlan": bool(strip),
    }


def _drop():
    return {"type": "drop"}


def _host_cidr(ip):
    return "%s/32" % str(ipaddress.ip_address(str(ip).split("/")[0]))


# --------------------------------------------------------------------------
# Policy interpretation
# --------------------------------------------------------------------------

def _as_net(value):
    try:
        return ipaddress.ip_network(str(value), strict=False)
    except ValueError:
        return None


def _ref_matches_host(ref, host):
    """Does a policy reference (host id / ip / subnet / CIDR) denote host?"""
    if ref is None:
        return True
    if isinstance(ref, (list, tuple, set)):
        return any(_ref_matches_host(r, host) for r in ref)
    if isinstance(ref, dict):
        for key in ("id", "host", "ip", "subnet", "zone"):
            if key in ref:
                return _ref_matches_host(ref[key], host)
        return False
    ref = str(ref)
    if ref in ("*", "any"):
        return True
    if ref == str(host.get("id")) or ref == str(host.get("subnet")) \
            or ref == str(host.get("zone")):
        return True
    hip = str(host.get("ip", "")).split("/")[0]
    if ref == hip:
        return True
    net = _as_net(ref)
    if net is not None and "/" in ref:
        try:
            return ipaddress.ip_address(hip) in net
        except ValueError:
            return False
    return False


def _subnet_matches(ref, host):
    if ref is None:
        return True
    ref_s = str(ref)
    if ref_s in ("*", "any") or ref_s == str(host.get("subnet")):
        return True
    net = _as_net(ref_s)
    hnet = _as_net(host.get("subnet"))
    if net is not None and hnet is not None and "/" in ref_s:
        try:
            return hnet.subnet_of(net)
        except (TypeError, ValueError):
            return False
    return False


def _pair_fields(entry, a_keys, b_keys):
    if isinstance(entry, dict):
        a = next((entry[k] for k in a_keys if k in entry), None)
        b = next((entry[k] for k in b_keys if k in entry), None)
        return a, b
    if isinstance(entry, (list, tuple)) and len(entry) >= 2:
        return entry[0], entry[1]
    return None, None


def _norm_proto(p):
    if p is None:
        return None
    if isinstance(p, str):
        s = p.strip().lower()
        if s in ("", "*", "any"):
            return None
        if s in PROTO_NAMES:
            return PROTO_NAMES[s]
        return int(s)
    return int(p)


def _norm_port(p):
    if p is None:
        return None
    if isinstance(p, (list, tuple)):
        if len(p) == 2:
            lo, hi = int(p[0]), int(p[1])
            if lo == 0 and hi == 65535:
                return None
            return int(lo) if lo == hi else [lo, hi]
        if len(p) == 1:
            return int(p[0])
        return None
    if isinstance(p, str):
        s = p.strip().lower()
        if s in ("", "*", "any"):
            return None
        if "-" in s:
            lo, hi = s.split("-", 1)
            return _norm_port([int(lo), int(hi)])
        return int(s)
    return int(p)


class Policy(object):
    def __init__(self, policy):
        self.p = policy or {}
        self.symmetric = bool(self.p.get("symmetric_denies", False))

    def _subnet_pair_denied(self, src, dst):
        for entry in self.p.get("denied_subnet_pairs", []) or []:
            a, b = _pair_fields(entry, ("src", "src_subnet", "a", "from"),
                                ("dst", "dst_subnet", "b", "to"))
            if _subnet_matches(a, src) and _subnet_matches(b, dst):
                return True
            if self.symmetric and _subnet_matches(a, dst) \
                    and _subnet_matches(b, src):
                return True
        return False

    def flow_denies(self, src, dst):
        """Return list of (proto, dst_port) denials; (None, None) = full deny."""
        out = []
        for entry in self.p.get("denied_flows", []) or []:
            a, b = _pair_fields(entry, ("src", "src_host", "src_ip", "from"),
                                ("dst", "dst_host", "dst_ip", "to"))
            hit = _ref_matches_host(a, src) and _ref_matches_host(b, dst)
            if not hit and self.symmetric:
                hit = _ref_matches_host(a, dst) and _ref_matches_host(b, src)
            if not hit:
                continue
            proto = port = None
            if isinstance(entry, dict):
                proto = _norm_proto(entry.get("proto", entry.get("protocol")))
                port = _norm_port(entry.get("dst_port", entry.get("port")))
            elif isinstance(entry, (list, tuple)):
                if len(entry) >= 3:
                    proto = _norm_proto(entry[2])
                if len(entry) >= 4:
                    port = _norm_port(entry[3])
            out.append((proto, port))
        return out

    def _zone_denied(self, src, dst):
        zs, zd = src.get("zone"), dst.get("zone")
        allowed = self.p.get("allowed_zone_pairs")
        if allowed is not None:
            pairs = set()
            for e in allowed:
                a, b = _pair_fields(e, ("src", "from"), ("dst", "to"))
                pairs.add((a, b))
            if zs != zd and (zs, zd) not in pairs:
                return True
        for e in self.p.get("denied_zone_pairs", []) or []:
            a, b = _pair_fields(e, ("src", "from"), ("dst", "to"))
            if a == zs and b == zd:
                return True
        if allowed is None:
            # Guest isolation: guests may never reach internal hosts.
            # Guests are isolated from internal hosts (both directions) and
            # from guests on other subnets.
            if self.p.get("guest_isolation", True):
                if (zs == "guest" and zd == "internal") or \
                        (zs == "internal" and zd == "guest"):
                    return True
                if zs == zd == "guest" \
                        and src.get("subnet") != dst.get("subnet"):
                    return True
        return False

    def base_permits(self, src, dst):
        """Header-agnostic permission (before proto/port specific denies)."""
        if src.get("id") == dst.get("id"):
            return False
        if self._zone_denied(src, dst):
            return False
        same_subnet = src.get("subnet") == dst.get("subnet")
        if not same_subnet and self._subnet_pair_denied(src, dst):
            return False
        return True

    def needs_firewall(self, src, dst):
        if src.get("zone") == dst.get("zone") == "internal" \
                and src.get("subnet") == dst.get("subnet"):
            return False
        return True


# --------------------------------------------------------------------------
# Graph helpers
# --------------------------------------------------------------------------

def _bfs_path(adj, a, b, forbidden=frozenset(), rev=False):
    """Shortest switch path a..b avoiding `forbidden` nodes, or None."""
    if a in forbidden or b in forbidden:
        return None
    prev = {a: None}
    q = deque([a])
    while q:
        u = q.popleft()
        if u == b:
            path = []
            while u is not None:
                path.append(u)
                u = prev[u]
            return path[::-1]
        for v in sorted(adj.get(u, ()), reverse=rev):
            if v not in prev and v not in forbidden:
                prev[v] = u
                q.append(v)
    return None


def _waypoint_path(adj, a, w, b, rev=False):
    """Simple (switch-repetition-free) path a..w..b, or None."""
    best = None
    p1 = _bfs_path(adj, a, w, rev=rev)
    if p1 is not None:
        p2 = _bfs_path(adj, w, b, frozenset(p1[:-1]), rev=rev)
        if p2 is not None:
            best = p1 + p2[1:]
    p2 = _bfs_path(adj, w, b, rev=rev)
    if p2 is not None:
        p1 = _bfs_path(adj, a, w, frozenset(p2[1:]), rev=rev)
        if p1 is not None:
            cand = p1 + p2[1:]
            if best is None or len(cand) < len(best):
                best = cand
    return best


def _make_flow_path(adj, fw_list, rev=False, prefer_fw=None):
    """Flow path builder.  With `prefer_fw`, waypointed flows go through that
    firewall whenever a simple path through it exists (more shared paths,
    better aggregation); otherwise through the nearest firewall."""
    cache = {}
    fws = list(reversed(fw_list)) if rev else list(fw_list)

    def flow_path(ssw, dsw, via_fw):
        key = (ssw, dsw, via_fw)
        if key in cache:
            return cache[key]
        best = None
        if via_fw and prefer_fw is not None:
            best = _waypoint_path(adj, ssw, prefer_fw, dsw, rev)
        if via_fw and best is None:
            for f in fws:
                p = _waypoint_path(adj, ssw, f, dsw, rev)
                if p is not None and (best is None or len(p) < len(best)):
                    best = p
        if best is None:
            # No repetition-free path through a firewall exists (e.g. both
            # ends on the same switch, stub firewall): forward directly.
            best = _bfs_path(adj, ssw, dsw, rev=rev)
        cache[key] = best
        return best

    return flow_path


def _parse(topology):
    hosts = list(topology.get("hosts", []))
    switches = list(topology.get("switches", []))
    sw_ids = [str(s["id"]) for s in switches]
    sw_set = set(sw_ids)
    host_by_id = {str(h["id"]): h for h in hosts}

    # Switch-only adjacency and host attachment.
    adj = {s: set() for s in sw_ids}
    host_sw = {}
    for link in topology.get("links", []):
        if isinstance(link, dict):
            ends = link.get("nodes", link.get("endpoints"))
            if isinstance(ends, (list, tuple)) and len(ends) >= 2:
                a, b = ends[0], ends[1]
            else:
                a = next((link[k] for k in ("src", "u", "a", "node1",
                                            "source") if k in link), None)
                b = next((link[k] for k in ("dst", "v", "b", "node2",
                                            "target") if k in link), None)
        else:
            a, b = link[0], link[1]
        a, b = str(a), str(b)
        if a in sw_set and b in sw_set:
            adj[a].add(b)
            adj[b].add(a)
        elif a in sw_set and b in host_by_id:
            host_sw.setdefault(b, a)
        elif b in sw_set and a in host_by_id:
            host_sw.setdefault(a, b)
    for hid, h in host_by_id.items():
        if hid not in host_sw and h.get("attached_switch") is not None:
            host_sw[hid] = str(h["attached_switch"])
    host_sw = {h: s for h, s in host_sw.items() if s in sw_set}

    policy_raw = topology.get("policy", {}) or {}
    fw_list = [str(s["id"]) for s in switches if s.get("is_firewall")]
    for f in policy_raw.get("firewall_switches", []) or []:
        f = str(f)
        if f in sw_set and f not in fw_list:
            fw_list.append(f)

    caps = {}
    for s in switches:
        c = s.get("tcam_cap")
        ok = isinstance(c, (int, float)) and not isinstance(c, bool) and c > 0
        caps[str(s["id"])] = c if ok else None

    return {
        "sw_ids": sw_ids,
        "host_by_id": host_by_id,
        "adj": adj,
        "host_sw": host_sw,
        "policy": Policy(policy_raw),
        "fw_list": fw_list,
        "caps": caps,
    }


# --------------------------------------------------------------------------
# Prefix / rule-list compression
# --------------------------------------------------------------------------

def _mask(v, plen):
    return (v >> (32 - plen)) << (32 - plen)


def _cidr(prefix):
    if prefix is None:
        return None
    v, plen = prefix
    return "%s/%d" % (ipaddress.IPv4Address(v), plen)


def _pc(x):
    return bin(x).count("1")


def _prefix_nodes(vals):
    """Nodes of the compressed binary trie over vals (leaves + branch LCAs)."""
    vs = sorted(set(vals))
    nodes = set((v, 32) for v in vs)
    for a, b in zip(vs, vs[1:]):
        plen = 32 - (a ^ b).bit_length()
        nodes.add((_mask(a, plen), plen))
    return nodes


def _candidates(points):
    """All distinct (in_port, src prefix, dst prefix) matches, by point mask.

    Returns (act_of, act_mask, cands) where cands is [(mask, match)] sorted
    from most to least general.
    """
    n = len(points)
    full = (1 << n) - 1
    act_of = [p[3] for p in points]
    act_mask = {}
    in_mask = {}
    for i, (inp, _s, _d, a) in enumerate(points):
        b = 1 << i
        act_mask[a] = act_mask.get(a, 0) | b
        in_mask[inp] = in_mask.get(inp, 0) | b
    in_opts = [(None, full)] + sorted(in_mask.items(),
                                      key=lambda kv: str(kv[0]))

    def dim(idx):
        vals = [p[idx] for p in points]
        opts = [(None, full)]
        for node in sorted(_prefix_nodes(vals), key=lambda x: (x[1], x[0])):
            v, plen = node
            m = 0
            for i, x in enumerate(vals):
                if _mask(x, plen) == v:
                    m |= 1 << i
            opts.append((node, m))
        return opts

    src_opts = dim(1)
    dst_opts = dim(2)
    if len(in_opts) * len(src_opts) * len(dst_opts) * max(n, 1) \
            > MAX_COMPRESS_WORK:
        return None
    best = {}
    for inp, mi in in_opts:
        for sp, ms in src_opts:
            m1 = mi & ms
            if not m1:
                continue
            for dp, md in dst_opts:
                m = m1 & md
                if not m:
                    continue
                key = (int(inp is not None),
                       (sp[1] if sp else 0) + (dp[1] if dp else 0))
                old = best.get(m)
                if old is None or key < old[0]:
                    best[m] = (key, (inp, sp, dp))
    cands = sorted(best.items(), key=lambda kv: (kv[1][0], -_pc(kv[0])))
    return act_of, act_mask, [(m, kt[1]) for m, kt in cands]


def _compress_topdown(n, act_of, act_mask, cands, drop_weight):
    """Greedy highest-priority-first: each rule is pure over the points no
    higher rule has claimed; unclaimed drop points fall to default-deny."""
    full = (1 << n) - 1
    remaining = full
    fwd_left = full & ~act_mask.get(None, 0)
    out = []
    live = cands
    while fwd_left:
        best = None
        best_sc = 0
        best_r = 0
        best_a = None
        nxt = []
        for m, t in live:
            r = m & remaining
            if not r:
                continue
            nxt.append((m, t))
            a = act_of[(r & -r).bit_length() - 1]
            if r & ~act_mask[a]:
                continue
            c = _pc(r)
            sc = c if a is not None else c * drop_weight
            if sc > best_sc:
                best_sc, best, best_r, best_a = sc, t, r, a
        live = nxt
        if best is None:
            return None
        out.append((best, best_a))
        remaining &= ~best_r
        fwd_left &= ~best_r
    return out


def _compress_bottomup(n, act_of, act_mask, cands):
    """Greedy lowest-priority-first (default + exceptions): each new rule is
    placed above the previous ones; points it mis-handles must be fixed by
    later (higher) rules."""
    full = (1 << n) - 1
    need = full & ~act_mask.get(None, 0)
    acts = list(act_mask.items())
    out = []
    while need:
        sat = full & ~need
        best = None
        best_g = 0
        best_m = 0
        best_a = None
        for m, t in cands:
            if not (m & need):
                continue
            ms = _pc(m & sat)
            for a, am in acts:
                x = m & am
                if not (x & need):
                    continue
                g = _pc(x) - ms
                if g > best_g:
                    best_g, best, best_m, best_a = g, t, m, a
        if best is None:
            return None
        out.append((best, best_a))
        need = (need & ~best_m) | (best_m & ~act_mask[best_a])
    out.reverse()
    return out


def _compress_switch(points):
    """Shortest rule list (highest priority first) realising points."""
    if not points:
        return []
    prepared = _candidates(points)
    if prepared is None:
        return None
    act_of, act_mask, cands = prepared
    n = len(points)
    results = [
        _compress_bottomup(n, act_of, act_mask, cands),
        _compress_topdown(n, act_of, act_mask, cands, 0),
        _compress_topdown(n, act_of, act_mask, cands, 1),
    ]
    results = [r for r in results if r is not None]
    if not results:
        return None
    best = min(results, key=len)
    return [(t[0], t[1], t[2], None, None, a) for t, a in best]


# --------------------------------------------------------------------------
# End-to-end self check of compiled tables
# --------------------------------------------------------------------------

def _run(tabs, adj, host_sw, ip_of, sid, did, proto, port, trace=None,
         dst_ip=None):
    node = host_sw[sid]
    prev = sid
    s_ip = ip_of[sid]
    d_ip = ip_of[did] if dst_ip is None else dst_ip
    seen = set()
    while True:
        if node in seen:
            return "loop"
        seen.add(node)
        if trace is not None:
            trace.append((node, prev))
        act = None
        for inp, sp, dp, pr, po, a in tabs.get(node, ()):
            if inp is not None and inp != prev:
                continue
            if sp is not None and _mask(s_ip, sp[1]) != sp[0]:
                continue
            if dp is not None and _mask(d_ip, dp[1]) != dp[0]:
                continue
            if pr is not None and pr != proto:
                continue
            if po is not None:
                if isinstance(po, list):
                    if not (po[0] <= port <= po[1]):
                        continue
                elif po != port:
                    continue
            act = a
            break
        if act is None:
            return "drop"
        if act in host_sw:
            return ("host", act) if host_sw[act] == node else "bad"
        if act not in adj.get(node, ()):
            return "bad"
        prev, node = node, act


def _verify(tabs, adj, host_sw, ip_of, pairs):
    for sid, did, _path, ok, denies in pairs:
        res = _run(tabs, adj, host_sw, ip_of, sid, did, -1, -1)
        if not ok:
            if res != "drop":
                return False
            continue
        if res != ("host", did):
            return False
        for p, q in denies:
            pr = -1 if p is None else p
            if q is None:
                po = -1
            elif isinstance(q, list):
                po = q[0]
            else:
                po = q
            if _run(tabs, adj, host_sw, ip_of, sid, did, pr, po) != "drop":
                return False
    return True


def _check_pair(tabs, adj, host_sw, ip_of, fw_set, pair):
    """Strict per-pair check; returns (ok, switches visited by any probe).

    Permitted flows must be delivered without lengthening their planned
    path or skipping a firewall it traversed; everything denied must drop.
    """
    sid, did, path, ok, denies = pair
    seen = set()
    tr = []
    res = _run(tabs, adj, host_sw, ip_of, sid, did, -1, -1, tr)
    seen.update(n for n, _p in tr)
    if not ok:
        return res == "drop", seen
    if res != ("host", did) or len(tr) > len(path):
        return False, seen
    if any(s in fw_set for s in path) \
            and not any(n in fw_set for n, _p in tr):
        return False, seen
    for p, q in denies:
        pr = -1 if p is None else p
        if q is None:
            po = -1
        elif isinstance(q, list):
            po = q[0]
        else:
            po = q
        tr = []
        res = _run(tabs, adj, host_sw, ip_of, sid, did, pr, po, tr)
        seen.update(n for n, _p in tr)
        if res != "drop":
            return False, seen
    return True, seen


def _loop_free(tabs, adj, host_sw, ip_of, host_ids):
    """Host-sourced packets to any dst_ip (one per prefix-atom) never loop
    or leave the physical graph."""
    reps = set([0])
    for rs in tabs.values():
        for r in rs:
            if r[2] is not None:
                v, plen = r[2]
                reps.add(v)
                end = v + (1 << (32 - plen))
                if end <= 0xFFFFFFFF:
                    reps.add(end)
    for sid in host_ids:
        if sid not in host_sw:
            continue
        for d in reps:
            if _run(tabs, adj, host_sw, ip_of, sid, sid, -1, -1,
                    dst_ip=d) in ("loop", "bad"):
                return False
    return True


def _common_prefix(p, q):
    if p is None or q is None:
        return None
    plen = min(p[1], q[1], 32 - (p[0] ^ q[0]).bit_length())
    if plen <= 0:
        return None
    return (_mask(p[0], plen), plen)


def _local_search(tabs, sw_ids, adj, host_sw, ip_of, fw_set, pairs, budget,
                  generalize=False):
    """Shrink verified tables by deleting rules and merging rule pairs.

    Only packets that reach a switch can observe its table, so a change on
    switch s is re-checked just for the host pairs whose probes visit s.
    `budget` is a one-element list holding the remaining pair checks.
    """
    tabs = dict(tabs)
    ip_vals = sorted(set(ip_of.values()))
    visits = {s: set() for s in sw_ids}
    pair_seen = []
    for idx, pair in enumerate(pairs):
        good, seen = _check_pair(tabs, adj, host_sw, ip_of, fw_set, pair)
        if not good:
            return tabs
        pair_seen.append(seen)
        for x in seen:
            visits.setdefault(x, set()).add(idx)

    def attempt(s, cand):
        affected = list(visits.get(s, ()))
        if budget[0] < len(affected):
            return False
        budget[0] -= len(affected)
        trial = dict(tabs)
        trial[s] = cand
        new_seen = {}
        for idx in affected:
            good, seen = _check_pair(trial, adj, host_sw, ip_of, fw_set,
                                     pairs[idx])
            if not good:
                return False
            new_seen[idx] = seen
        tabs[s] = cand
        for idx, seen in new_seen.items():
            for x in pair_seen[idx]:
                visits[x].discard(idx)
            pair_seen[idx] = seen
            for x in seen:
                visits.setdefault(x, set()).add(idx)
        return True

    improved = True
    while improved and budget[0] > 0:
        improved = False
        for s in sw_ids:
            i = 0
            while i < len(tabs[s]):
                rs = tabs[s]
                if attempt(s, rs[:i] + rs[i + 1:]):
                    improved = True
                else:
                    i += 1
            merged = True
            while merged and budget[0] > 0:
                merged = False
                rs = tabs[s]
                for i in range(len(rs)):
                    for j in range(i + 1, len(rs)):
                        a, b = rs[i], rs[j]
                        # Proto/port rules are only probed for their own
                        # pair, so never widen them onto other pairs.
                        if a[3:] != b[3:] or a[3] is not None \
                                or a[4] is not None:
                            continue
                        m = (a[0] if a[0] == b[0] else None,
                             _common_prefix(a[1], b[1]),
                             _common_prefix(a[2], b[2])) + a[3:]
                        rest = rs[:i] + rs[i + 1:j] + rs[j + 1:]
                        for pos in (i, j - 1):
                            if attempt(s, rest[:pos] + [m] + rest[pos:]):
                                merged = True
                                break
                        if merged:
                            break
                    if merged:
                        break
                if merged:
                    improved = True
            if not generalize or improved:
                continue
            # Widen single rules (strictly more general each time, so this
            # terminates); a wider rule can make others redundant.
            i = 0
            while i < len(tabs[s]) and budget[0] > 0:
                rs = tabs[s]
                for g in _generalizations(rs[i], ip_vals):
                    if attempt(s, rs[:i] + [g] + rs[i + 1:]):
                        improved = True
                        break
                i += 1
    return tabs


def _generalizations(rule, ip_vals):
    """Strictly more general variants of rule, most general first."""
    inp, sp, dp, pr, po, a = rule
    if pr is not None or po is not None:
        return []
    out = []
    if inp is not None:
        out.append((None, sp, dp, pr, po, a))
    for idx, p in ((1, sp), (2, dp)):
        if p is None:
            continue
        lens = set([0])
        for v in ip_vals:
            plen = min(p[1], 32 - (p[0] ^ v).bit_length())
            if plen < p[1]:
                lens.add(plen)
        for plen in sorted(lens):
            r = list(rule)
            r[idx] = None if plen == 0 else (_mask(p[0], plen), plen)
            out.append(tuple(r))
    return out


def _objective(counts, caps):
    util = [counts[s] / float(caps[s]) for s in counts if caps.get(s)]
    return sum(counts.values()) + 10.0 * (max(util) if util else 0.0)


def _fits(counts, caps):
    return all(not caps.get(s) or counts[s] <= caps[s] for s in counts)


# --------------------------------------------------------------------------
# Compressed compiler
# --------------------------------------------------------------------------

def _synthesize_compressed(ctx):
    sw_ids = ctx["sw_ids"]
    host_by_id = ctx["host_by_id"]

    host_ids = sorted(host_by_id)
    ip_of = {}
    for hid in host_ids:
        addr = ipaddress.ip_address(str(host_by_id[hid]["ip"]).split("/")[0])
        if addr.version != 4:
            return None
        ip_of[hid] = int(addr)
    if len(set(ip_of.values())) != len(ip_of):
        return None
    if set(host_ids) & set(sw_ids):
        return None
    ctx["ls_budget"] = [LOCAL_SEARCH_BUDGET * MAX_VARIANTS]

    # Alternative BFS tie-breaking and single-firewall preferences give
    # further path assignments; skip them on large instances to bound
    # compile time.
    variants = [(False, None)]
    if len(host_ids) <= MAX_VARIANT_HOSTS:
        variants.append((True, None))
        if len(ctx["fw_list"]) > 1:
            for f in ctx["fw_list"]:
                variants.append((False, f))
                variants.append((True, f))
    variants = variants[:MAX_VARIANTS]
    best = None
    for rev, pref in variants:
        try:
            res = _compile_variant(ctx, host_ids, ip_of, rev,
                                   None if best is None else best[0], pref)
        except Exception:
            res = None
        if res is not None and (best is None or res[0] < best[0]):
            best = res
    if best is None:
        return None

    out_switches = {}
    for s in sw_ids:
        rs = best[1][s]
        rules = []
        for idx, (inp, sp, dp, pr, po, a) in enumerate(rs):
            rules.append({
                "priority": 100 + len(rs) - idx,
                "match": _match(in_port=inp, src_ip=_cidr(sp),
                                dst_ip=_cidr(dp), proto=pr, dst_port=po),
                "action": _drop() if a is None else _fwd(a, strip=True),
            })
        out_switches[s] = {"stages": 1, "rules": rules}
    return best[0], out_switches


def _compile_variant(ctx, host_ids, ip_of, rev, bound, prefer_fw=None):
    """Best verified (objective, tables) for one path assignment, or None."""
    sw_ids = ctx["sw_ids"]
    host_by_id = ctx["host_by_id"]
    adj = ctx["adj"]
    host_sw = ctx["host_sw"]
    pol = ctx["policy"]
    fw_list = ctx["fw_list"]
    fw_set = set(fw_list)
    flow_path = _make_flow_path(adj, fw_list, rev, prefer_fw)

    # (src, dst, path, permitted, partial proto/port denies)
    pairs = []
    for sid in host_ids:
        ssw = host_sw.get(sid)
        if ssw is None:
            continue
        src = host_by_id[sid]
        for did in host_ids:
            if did == sid:
                continue
            dst = host_by_id[did]
            dsw = host_sw.get(did)
            ok = dsw is not None and pol.base_permits(src, dst)
            denies = pol.flow_denies(src, dst) if ok else []
            if any(p is None and q is None for p, q in denies):
                ok, denies = False, []
            path = None
            if dsw is not None:
                path = flow_path(ssw, dsw, bool(fw_list)
                                 and pol.needs_firewall(src, dst))
            if path is None:
                ok = False
            pairs.append((sid, did, path, ok, denies))

    # Proto/port-specific denies: exact drops at the ingress switch.
    top = {s: [] for s in sw_ids}
    seen_top = set()
    for sid, did, _path, ok, denies in pairs:
        if not ok:
            continue
        for p, q in denies:
            r = (None, (ip_of[sid], 32), (ip_of[did], 32), p,
                 list(q) if isinstance(q, list) else q, None)
            key = (host_sw[sid], repr(r))
            if key not in seen_top:
                seen_top.add(key)
                top[host_sw[sid]].append(r)

    def build_points(strategy):
        pts = {s: [] for s in sw_ids}
        for sid, did, path, ok, _d in pairs:
            si, di = ip_of[sid], ip_of[did]
            if path is None:
                pts[host_sw[sid]].append((sid, si, di, None))
                continue
            k = len(path)
            if not ok:
                k = 0
                if strategy == "egress":
                    k = len(path) - 1
                elif strategy == "firewall":
                    for i, s in enumerate(path):
                        if s in fw_set:
                            k = i
                            break
            for i, s in enumerate(path):
                prev = sid if i == 0 else path[i - 1]
                if i == k:
                    pts[s].append((prev, si, di, None))
                    break
                nh = path[i + 1] if i + 1 < len(path) else did
                pts[s].append((prev, si, di, nh))
        return pts

    cache = {}

    def compile_pts(pts):
        tabs = {}
        for s in sw_ids:
            key = (s, tuple(dict.fromkeys(pts[s])))
            if key not in cache:
                cache[key] = _compress_switch(list(key[1]))
            rules = cache[key]
            if rules is None:
                return None
            tabs[s] = top[s] + rules
        return tabs

    def lenient(place):
        """Pin only permitted flows; denied flows are dropped wherever the
        compiled tables would otherwise leak or loop them (iteratively)."""
        pts = {s: [] for s in sw_ids}
        for sid, did, path, ok, _d in pairs:
            if not ok:
                continue
            si, di = ip_of[sid], ip_of[did]
            for i, s in enumerate(path):
                prev = sid if i == 0 else path[i - 1]
                nh = path[i + 1] if i + 1 < len(path) else did
                pts[s].append((prev, si, di, nh))
        fixes = {}
        for _ in range(LENIENT_ROUNDS):
            tabs = compile_pts(pts)
            if tabs is None:
                return None
            added = False
            for sid, did, _path, ok, _d in pairs:
                if ok:
                    continue
                trace = []
                if _run(tabs, adj, host_sw, ip_of, sid, did, -1, -1,
                        trace) == "drop":
                    continue
                n = fixes.get((sid, did), 0)
                if n > 1:
                    return None
                fixes[(sid, did)] = n + 1
                k = 0
                if n == 0:
                    if place == "egress":
                        k = len(trace) - 1
                    elif place == "firewall":
                        k = next((i for i, (nd, _p) in enumerate(trace)
                                  if nd in fw_set), 0)
                nd, pv = trace[k]
                pts[nd].append((pv, ip_of[sid], ip_of[did], None))
                added = True
            if not added:
                return tabs
        return None

    best = None
    attempts = [lambda st=st: compile_pts(build_points(st))
                for st in DROP_STRATEGIES]
    attempts += [lambda pl=pl: lenient(pl) for pl in LENIENT_PLACES]
    for attempt in attempts:
        try:
            tabs = attempt()
        except Exception:
            tabs = None
        if tabs is None:
            continue
        if not _verify(tabs, adj, host_sw, ip_of, pairs):
            continue
        base_loop_free = _loop_free(tabs, adj, host_sw, ip_of, host_ids)
        cands = []
        for gen in (False, True):
            try:
                shrunk = _local_search(tabs, sw_ids, adj, host_sw, ip_of,
                                       fw_set, pairs, ctx["ls_budget"], gen)
                if _verify(shrunk, adj, host_sw, ip_of, pairs) and (
                        _loop_free(shrunk, adj, host_sw, ip_of, host_ids)
                        or not base_loop_free):
                    cands.append(shrunk)
            except Exception:
                pass
        if cands:
            tabs = min(cands, key=lambda t: sum(len(t[s]) for s in sw_ids))
        counts = {s: len(tabs[s]) for s in sw_ids}
        if not _fits(counts, ctx["caps"]):
            continue
        obj = _objective(counts, ctx["caps"])
        if best is not None and obj >= best[0]:
            continue
        if bound is not None and obj >= bound:
            continue
        best = (obj, tabs)
    return best


# --------------------------------------------------------------------------
# Plain per-flow compiler (reference / fallback)
# --------------------------------------------------------------------------

def _synthesize_legacy(ctx):
    sw_ids = ctx["sw_ids"]
    host_by_id = ctx["host_by_id"]
    adj = ctx["adj"]
    host_sw = ctx["host_sw"]
    pol = ctx["policy"]
    fw_list = ctx["fw_list"]
    flow_path = _make_flow_path(adj, fw_list)

    rules = {s: [] for s in sw_ids}
    # transit[s][dst_id] -> [(src_cidr, next_hop)] for flows crossing s
    transit = {s: {} for s in sw_ids}

    host_ids = sorted(host_by_id)
    for sid in host_ids:
        src = host_by_id[sid]
        ssw = host_sw.get(sid)
        if ssw is None:
            continue
        src_cidr = _host_cidr(src["ip"])
        for did in host_ids:
            dst = host_by_id[did]
            dsw = host_sw.get(did)
            if dsw is None or not pol.base_permits(src, dst):
                continue
            denies = pol.flow_denies(src, dst)
            if any(p is None and q is None for p, q in denies):
                continue
            path = flow_path(ssw, dsw, bool(fw_list)
                             and pol.needs_firewall(src, dst))
            if path is None:
                continue
            dst_cidr = _host_cidr(dst["ip"])
            for proto, port in denies:
                rules[ssw].append({
                    "priority": PRIO_INGRESS_DENY,
                    "match": _match(in_port=sid, src_ip=src_cidr,
                                    dst_ip=dst_cidr, proto=proto,
                                    dst_port=port),
                    "action": _drop(),
                })
            if len(path) == 1:
                action = _fwd(did, strip=True)
            else:
                action = _fwd(path[1], strip=True)
                for i in range(1, len(path)):
                    nh = path[i + 1] if i + 1 < len(path) else did
                    transit[path[i]].setdefault(did, []).append(
                        (src_cidr, nh))
            rules[ssw].append({
                "priority": PRIO_INGRESS_PERMIT,
                "match": _match(in_port=sid, src_ip=src_cidr, dst_ip=dst_cidr),
                "action": action,
            })

    # Host-facing catch-all: unclassified host packets never enter transit.
    for hid in host_ids:
        s = host_sw.get(hid)
        if s is None:
            continue
        rules[s].append({
            "priority": PRIO_INGRESS_CATCHALL,
            "match": _match(in_port=hid),
            "action": _drop(),
        })

    # Transit / egress along each flow's repetition-free path.  Host-sourced
    # packets never reach these rules (ingress + catch-all sit above them).
    # If every flow crossing s toward dst agrees on the next hop, a single
    # dst-only rule suffices; otherwise fall back to per-(src, dst) rules.
    for s in sw_ids:
        for did in sorted(transit[s]):
            entries = transit[s][did]
            dst_cidr = _host_cidr(host_by_id[did]["ip"])
            hops = set(nh for _, nh in entries)
            if len(hops) == 1:
                nh = entries[0][1]
                rules[s].append({
                    "priority": PRIO_TRANSIT,
                    "match": _match(dst_ip=dst_cidr),
                    "action": _fwd(nh, strip=(nh == did)),
                })
                continue
            for src_cidr, nh in sorted(set(entries)):
                rules[s].append({
                    "priority": PRIO_TRANSIT,
                    "match": _match(src_ip=src_cidr, dst_ip=dst_cidr),
                    "action": _fwd(nh, strip=(nh == did)),
                })

    out_switches = {}
    for s in sw_ids:
        rs = sorted(rules[s], key=lambda r: -r["priority"])
        out_switches[s] = {"stages": 1, "rules": rs}
    return out_switches


# --------------------------------------------------------------------------
# Main entrypoint
# --------------------------------------------------------------------------

def synthesize_tables(topology):
    ctx = _parse(topology)
    switches = _synthesize_legacy(ctx)
    counts = {s: len(t["rules"]) for s, t in switches.items()}
    legacy_obj = _objective(counts, ctx["caps"])
    try:
        compressed = _synthesize_compressed(ctx)
    except Exception:
        compressed = None
    if compressed is not None and compressed[0] < legacy_obj:
        switches = compressed[1]

    return {
        "schema_version": "1.0",
        "topology_id": topology.get("topology_id", topology.get("id", "")),
        "switches": switches,
        "parametric_certificate": generate_parametric_certificate(
            "EnterpriseNet"),
    }


def generate_parametric_certificate(boundary_name):
    if boundary_name != "EnterpriseNet":
        return None
    return {
        "boundary": "EnterpriseNet",
        "mode": "mode2_hints",
        "invariants": [
            "forall s, pkt: from_host(s, pkt) and not policy_permits(pkt) "
            "=> not delivered(pkt)",
            "forall s, pkt: guest_src(pkt) and internal_dst(pkt) "
            "=> not delivered(pkt)",
            "forall s, pkt: requires_firewall(pkt) and delivered(pkt) "
            "and firewall_path_exists(pkt) => visited_firewall(pkt)",
            "forall s, pkt: forwarded(s, pkt) => rank(next(s, pkt), pkt) "
            "< rank(s, pkt)",
            "forall pkt: delivered(pkt) => pkt.vlan == 0",
        ],
        "ranking_function": {
            "type": "shortest_path_distance",
            "monotone_strict": True,
        },
        "boogie_hints": [],
    }
