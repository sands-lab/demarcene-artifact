"""Collapsed flat data-plane controller for the EnterpriseNet boundary.

Compiles an enterprise ``topology.json`` dict into canonical per-switch
match-action tables (``tables.json``).

Forwarding design (single stage per switch):

* Host-ingress block (highest priority, ``in_port == <host>``): per-source ACL.
  Every packet entering from a host is classified here regardless of its VLAN
  value, so forged tags cannot bypass policy.  Each host block is emitted either
  as a deny-list (fall through to the generic plane) or an allow-list (explicit
  permits followed by a catch-all drop), whichever is smaller.
* Firewall plane (``vlan == tag``): firewall-required flows whose shortest
  path misses every firewall are tagged at ingress and steered along a simple
  (switch-non-revisiting) path through a firewall ``f``.  Preferred: a BFS
  tree towards ``f`` that avoids the generic ``f -> dst`` leg, one tag per
  (f, dst switch); ``f`` carries no rule for that tag, so the packet falls into
  the generic plane there.  Fallback: an explicit node-disjoint path (min-cost
  flow) with per-path pre/post-firewall tags.
* Generic plane (any VLAN): destination-based shortest-path forwarding over a
  global, switch-consistent partition of the host address space; every
  generic rule strips the VLAN so transit traffic and delivery are untagged.
  Where it saves rules, a switch's most common remote next hop becomes a
  catch-all default (the default graph is kept acyclic; such switches drop
  non-host addresses of their own partition blocks explicitly).
"""

import ipaddress
from bisect import bisect_left
from collections import deque, defaultdict

_PROTO_NAMES = {"tcp": 6, "udp": 17, "icmp": 1, "gre": 47, "esp": 50,
                "icmpv6": 58, "sctp": 132}
_PROTO_LIKE = {1, 6, 17, 47, 50, 58, 132}

_SKIP = ("__skip__",)
_DROP = ("drop",)


# --------------------------------------------------------------------------
# Input normalisation helpers
# --------------------------------------------------------------------------

def _items(obj):
    """Normalise a list-or-dict collection of entities into a list of dicts."""
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, dict):
                d = dict(v)
                d.setdefault("id", k)
                out.append(d)
            else:
                out.append({"id": k, "value": v})
        return out
    for x in obj or []:
        out.append(x if isinstance(x, dict) else {"id": x})
    return out


def _ent_id(it):
    for k in ("id", "name", "switch_id", "host_id"):
        if it.get(k) is not None:
            return str(it[k])
    return None


def _endpoint(v):
    if isinstance(v, dict):
        for k in ("node", "id", "name", "switch", "host"):
            if v.get(k) is not None:
                return str(v[k])
        return None
    return None if v is None else str(v)


def _link_ends(link):
    if isinstance(link, (list, tuple)):
        if len(link) >= 2:
            return _endpoint(link[0]), _endpoint(link[1])
        return None
    if isinstance(link, dict):
        for a, b in (("src", "dst"), ("u", "v"), ("a", "b"),
                     ("source", "target"), ("node1", "node2"),
                     ("from", "to"), ("endpoint_a", "endpoint_b"),
                     ("n1", "n2"), ("left", "right"), ("s1", "s2")):
            if a in link and b in link:
                return _endpoint(link[a]), _endpoint(link[b])
        for k in ("endpoints", "nodes", "ends"):
            v = link.get(k)
            if isinstance(v, (list, tuple)) and len(v) >= 2:
                return _endpoint(v[0]), _endpoint(v[1])
    return None


def _ip_int(s):
    try:
        return int(ipaddress.IPv4Address(str(s).split("/")[0].strip()))
    except (ValueError, TypeError):
        return None


def _norm_subnet(s):
    if s is None:
        return None
    try:
        return str(ipaddress.ip_network(str(s).strip(), strict=False))
    except ValueError:
        return str(s).strip()


def _proto(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    s = str(v).strip().lower()
    if s in ("", "*", "any", "all", "ip"):
        return None
    if s in _PROTO_NAMES:
        return _PROTO_NAMES[s]
    try:
        return int(s)
    except ValueError:
        return None


def _port(v):
    """Return None (wildcard) or an inclusive (lo, hi) interval."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, int):
        return (v, v)
    if isinstance(v, (list, tuple)):
        if len(v) == 2 and all(isinstance(x, int) for x in v):
            return (min(v), max(v))
        if len(v) == 1:
            return _port(v[0])
        return None
    s = str(v).strip().lower()
    if s in ("", "*", "any", "all"):
        return None
    if "-" in s:
        a, b = s.split("-", 1)
        try:
            return (int(a), int(b))
        except ValueError:
            return None
    try:
        p = int(s)
        return (p, p)
    except ValueError:
        return None


def _parse_port_entries(v):
    """Parse ``denied_dmz_ports``-style entries into [(proto|None, (lo,hi)|None)]."""
    out = []
    if v is None:
        return out
    if isinstance(v, dict):
        keys = ("proto", "protocol", "port", "dst_port", "ports")
        if any(k in v for k in keys):
            v = [v]
        else:
            for k, ports in v.items():
                pr = _proto(k)
                seq = ports if isinstance(ports, (list, tuple)) else [ports]
                for p in seq:
                    out.append((pr, _port(p)))
            return out
    if not isinstance(v, (list, tuple)):
        v = [v]
    for e in v:
        if isinstance(e, bool):
            continue
        if isinstance(e, int):
            out.append((None, (e, e)))
        elif isinstance(e, str):
            s = e.strip().lower()
            for sep in ("/", ":"):
                if sep in s:
                    a, b = s.split(sep, 1)
                    pa, pb = _proto(a), _port(b)
                    if pa is not None and a.strip() in _PROTO_NAMES:
                        out.append((pa, pb))
                    elif pa is not None and pb is not None:
                        out.append((pa, pb))
                    else:
                        out.append((_proto(b), _port(a)))
                    break
            else:
                out.append((None, _port(s)))
        elif isinstance(e, (list, tuple)):
            if len(e) == 2:
                a, b = e
                if (isinstance(a, str) and _proto(a) is not None) or \
                        (isinstance(a, int) and a in _PROTO_LIKE):
                    out.append((_proto(a), _port(b)))
                else:
                    out.append((None, _port(e)))
            elif len(e) == 1:
                out.append((None, _port(e[0])))
        elif isinstance(e, dict):
            pr = _proto(e.get("proto", e.get("protocol")))
            if "ports" in e and isinstance(e["ports"], (list, tuple)):
                for p in e["ports"]:
                    out.append((pr, _port(p)))
            else:
                out.append((pr, _port(e.get("dst_port", e.get("port")))))
    return out


def _pair(p):
    if isinstance(p, (list, tuple)) and len(p) >= 2:
        return str(p[0]), str(p[1])
    if isinstance(p, dict):
        for a, b in (("src", "dst"), ("src_subnet", "dst_subnet"),
                     ("a", "b"), ("subnet_a", "subnet_b"), ("from", "to"),
                     ("source", "target"), ("s1", "s2")):
            if a in p and b in p:
                return str(p[a]), str(p[b])
        v = p.get("subnets") or p.get("pair")
        if isinstance(v, (list, tuple)) and len(v) >= 2:
            return str(v[0]), str(v[1])
    if isinstance(p, str):
        for sep in ("<->", "->", "|", ",", ";"):
            if sep in p:
                a, b = p.split(sep, 1)
                return a.strip(), b.strip()
    return None


# --------------------------------------------------------------------------
# Prefix aggregation
# --------------------------------------------------------------------------

def _cover(pairs):
    """Partition sorted (ip_int, key) pairs into maximal key-pure prefixes.

    Returns [(base, plen, key)].  Prefixes never contain host addresses with
    a different key, so prefixes of different keys never nest over hosts.
    """
    out = []
    if not pairs:
        return out
    ips = [p[0] for p in pairs]

    def rec(lo, hi, base, plen):
        k0 = pairs[lo][1]
        pure = True
        for i in range(lo + 1, hi):
            if pairs[i][1] != k0:
                pure = False
                break
        if pure or plen >= 32:
            out.append((base, plen, k0))
            return
        bit = 1 << (31 - plen)
        mid = bisect_left(ips, base | bit, lo, hi)
        if lo < mid:
            rec(lo, mid, base, plen + 1)
        if mid < hi:
            rec(mid, hi, base | bit, plen + 1)

    rec(0, len(pairs), 0, 0)
    return out


def _prefix_str(base, plen):
    return "%s/%d" % (ipaddress.IPv4Address(base), plen)


def _merge_siblings(entries):
    """Merge sibling prefixes carrying an identical action (exact unions only)."""
    cur = dict(entries)
    changed = True
    while changed:
        changed = False
        for (base, plen), act in sorted(cur.items(), key=lambda x: -x[0][1]):
            if (base, plen) not in cur or plen == 0:
                continue
            bit = 1 << (32 - plen)
            sib = (base ^ bit, plen)
            if sib in cur and cur[sib] == act:
                parent = (base & ~bit & 0xFFFFFFFF, plen - 1)
                if parent in cur:
                    continue
                del cur[(base, plen)]
                del cur[sib]
                cur[parent] = act
                changed = True
    return cur


# --------------------------------------------------------------------------
# Rule construction
# --------------------------------------------------------------------------

def _action_json(act):
    if act[0] == "drop":
        return {"type": "drop"}
    _, out, set_vlan, strip = act
    return {"type": "forward", "out_port": out, "backup_ports": [],
            "set_vlan": set_vlan, "strip_vlan": bool(strip)}


def _port_json(pt):
    if pt is None:
        return None
    lo, hi = pt
    return lo if lo == hi else [lo, hi]


def _rule(act, in_port=None, dst=None, vlan=None, proto=None, port=None):
    return {
        "priority": 0,
        "match": {
            "in_port": in_port,
            "src_ip": None,
            "dst_ip": dst,
            "vlan": vlan,
            "proto": proto,
            "dst_port": _port_json(port),
            "is_arp": None,
        },
        "action": _action_json(act),
    }


def _overlap(a, b):
    pa, ra = a[0], a[1]
    pb, rb = b[0], b[1]
    if pa is not None and pb is not None and pa != pb:
        return False
    if ra is None or rb is None:
        return True
    return not (ra[1] < rb[0] or rb[1] < ra[0])


def _prune(specs, default):
    uniq = []
    for sp in specs:
        if sp not in uniq:  # later duplicates are fully shadowed
            uniq.append(sp)
    kept = []
    for sp in reversed(uniq):
        if sp[2] == default and not any(
                k[2] != sp[2] and _overlap(sp, k) for k in kept):
            continue
        kept.insert(0, sp)
    return tuple(kept)


# --------------------------------------------------------------------------
# Main entrypoint
# --------------------------------------------------------------------------

def synthesize_tables(topology: dict) -> dict:
    topo = topology or {}
    policy = topo.get("policy") or {}

    # ---- entities -------------------------------------------------------
    switches = {}
    for it in _items(topo.get("switches")):
        sid = _ent_id(it)
        if sid is not None:
            switches[sid] = it
    hosts = {}
    for it in _items(topo.get("hosts")):
        hid = _ent_id(it)
        if hid is not None:
            hosts[hid] = it

    adj = {s: set() for s in switches}
    host_links = defaultdict(set)
    for link in topo.get("links") or []:
        e = _link_ends(link)
        if not e or e[0] is None or e[1] is None:
            continue
        a, b = e
        if a in switches and b in switches and a != b:
            adj[a].add(b)
            adj[b].add(a)
        elif a in switches and b in hosts:
            host_links[b].add(a)
        elif b in switches and a in hosts:
            host_links[a].add(b)

    host_sw, host_ip, zone, subnet = {}, {}, {}, {}
    for h, info in hosts.items():
        s = info.get("attached_switch", info.get("switch"))
        s = _endpoint(s)
        if s not in switches or (host_links[h] and s not in host_links[h]):
            s = min(host_links[h]) if host_links[h] else (
                s if s in switches else None)
        ip = _ip_int(info.get("ip", info.get("ip_addr")))
        if s is None or ip is None:
            continue
        host_sw[h] = s
        host_ip[h] = ip
        zone[h] = str(info.get("zone", "internal")).strip().lower()
        subnet[h] = _norm_subnet(info.get("subnet"))
    live_hosts = sorted(host_sw, key=lambda x: (host_ip[x], x))

    # ---- policy ---------------------------------------------------------
    fw_list = policy.get("firewall_switches")
    if fw_list is None:
        fw_list = [s for s, it in switches.items() if it.get("is_firewall")]
    fws = sorted({str(f) for f in fw_list if str(f) in switches})
    fwset = set(fws)

    def pair_set(key):
        out = set()
        for p in policy.get(key) or []:
            pr = _pair(p)
            if pr:
                out.add(frozenset((_norm_subnet(pr[0]), _norm_subnet(pr[1]))))
        return out

    # Denied subnet pairs are directional (src_subnet, dst_subnet).
    denied_pairs = set()
    for p in policy.get("denied_subnet_pairs") or []:
        pr = _pair(p)
        if pr:
            denied_pairs.add((_norm_subnet(pr[0]), _norm_subnet(pr[1])))
    fw_pairs = pair_set("firewall_subnet_pairs")
    dmz_denied = _parse_port_entries(policy.get("denied_dmz_ports"))

    ip_index = defaultdict(set)
    for h in live_hosts:
        ip_index[host_ip[h]].add(h)

    def resolve(v):
        if v is None:
            return set(live_hosts)
        if isinstance(v, (list, tuple)):
            r = set()
            for x in v:
                r |= resolve(x)
            return r
        s = str(v).strip()
        if s in ("*", "any", "all", ""):
            return set(live_hosts)
        if s in host_sw:
            return {s}
        if "/" not in s:
            ipi = _ip_int(s)
            if ipi is not None and ipi in ip_index:
                return set(ip_index[ipi])
        ns = _norm_subnet(s)
        r = {h for h in live_hosts if subnet[h] == ns}
        if r:
            return r
        if s.lower() in ("internal", "dmz", "guest"):
            return {h for h in live_hosts if zone[h] == s.lower()}
        try:
            net = ipaddress.ip_network(s, strict=False)
            lo = int(net.network_address)
            hi = lo + net.num_addresses - 1
            return {h for h in live_hosts if lo <= host_ip[h] <= hi}
        except ValueError:
            return set()

    def port_list(v):
        """Expand a port spec (int, range, list of ports, str) to intervals."""
        if v is None or isinstance(v, bool):
            return [None]
        if isinstance(v, (list, tuple)):
            if not v:
                return [None]
            if len(v) == 2 and all(isinstance(x, int) for x in v) and \
                    v[0] < v[1]:
                return [(v[0], v[1])]
            out = []
            for x in v:
                out.extend(p for p in port_list(x) if p is not None)
            return out or [None]
        if isinstance(v, str) and "," in v:
            return port_list([x.strip() for x in v.split(",") if x.strip()])
        return [_port(v)]

    def proto_list(v):
        if isinstance(v, (list, tuple)):
            out = [_proto(x) for x in v]
            return [p for p in out if p is not None] or [None]
        return [_proto(v)]

    denied_flows = []
    for fl in policy.get("denied_flows") or []:
        src = dst = pr = pt = None
        prs, pts = [None], [None]
        if isinstance(fl, dict):
            for k in ("src", "src_host", "src_ip", "source", "from",
                      "src_subnet"):
                if k in fl:
                    src = fl[k]
                    break
            for k in ("dst", "dst_host", "dst_ip", "destination", "to",
                      "dst_subnet"):
                if k in fl:
                    dst = fl[k]
                    break
            pv = None
            for k in ("proto", "protocol", "protos", "protocols", "ip_proto"):
                if fl.get(k) is not None:
                    pv = fl[k]
                    break
            prs = proto_list(pv)
            tv = None
            for k in ("dst_port", "port", "dst_ports", "ports", "tp_dst",
                      "dport", "port_range"):
                if fl.get(k) is not None:
                    tv = fl[k]
                    break
            pts = port_list(tv)
        elif isinstance(fl, (list, tuple)) and len(fl) >= 2:
            src, dst = fl[0], fl[1]
            if len(fl) >= 3:
                prs = proto_list(fl[2])
            if len(fl) >= 4:
                pts = port_list(fl[3])
        else:
            pp = _pair(fl)
            if not pp:
                continue
            src, dst = pp
        S, D = resolve(src), resolve(dst)
        for pr in prs:
            for pt in pts:
                denied_flows.append((S, D, pr, pt))

    def abstract_policy(h, d):
        """Return (specifics [(proto, port, act)], default act), act in
        {'drop', 'direct', 'fw'}; specifics are evaluated first, in order."""
        specs = []
        for S, D, pr, pt in denied_flows:
            if h in S and d in D:
                if pr is None and pt is None:
                    return [], "drop"
                specs.append((pr, pt, "drop"))
        zs, zd = zone[h], zone[d]
        ss, sd = subnet[h], subnet[d]
        if {zs, zd} == {"guest", "internal"}:
            return [], "drop"
        if zs == zd and ss == sd:
            default = "direct"
        elif zs == "internal" and zd == "internal":
            pair = frozenset((ss, sd))
            if (ss, sd) in denied_pairs:
                return [], "drop"
            default = "fw" if pair in fw_pairs else "direct"
        elif {zs, zd} == {"internal", "dmz"}:
            specs.extend((pr, pt, "drop") for pr, pt in dmz_denied)
            default = "fw"
        elif {zs, zd} == {"guest", "dmz"}:
            specs.append((6, (80, 80), "fw"))
            specs.append((6, (443, 443), "fw"))
            default = "drop"
        else:
            default = "drop"
        return specs, default

    # ---- shortest-path trees ------------------------------------------
    nh, dist = {}, {}
    for t in sorted(switches):
        d = {t: 0}
        par = {}
        q = deque([t])
        while q:
            u = q.popleft()
            for v in sorted(adj[u]):
                if v not in d:
                    d[v] = d[u] + 1
                    par[v] = u
                    q.append(v)
        dist[t] = d
        nh[t] = par

    def path(s, t):
        p = [s]
        while p[-1] != t:
            p.append(nh[t][p[-1]])
        return p

    def generic(s, d):
        t = host_sw[d]
        if t == s:
            return ("fwd", d, None, True)
        if s in dist[t]:
            return ("fwd", nh[t][s], None, True)
        return _DROP

    def bfs_tree(root, avoid):
        """Parent pointers of a BFS tree towards ``root`` avoiding ``avoid``."""
        par = {root: None}
        q = deque([root])
        while q:
            u = q.popleft()
            for v in sorted(adj[u]):
                if v not in par and v not in avoid:
                    par[v] = u
                    q.append(v)
        return par

    def disjoint_via(f, s, t):
        """Shortest simple path s -> f -> t (node-disjoint legs) by min-cost
        flow on the node-split graph; returns the node list or None."""
        INF = float("inf")
        graph = defaultdict(list)  # node -> [edge index]
        edges = []  # [to, cap, cost]

        def add(u, v, cost):
            graph[u].append(len(edges))
            edges.append([v, 1, cost])
            graph[v].append(len(edges))
            edges.append([u, 0, -cost])

        for v in switches:
            if v != f:
                add(("i", v), ("o", v), 0)
        for u in switches:
            for v in adj[u]:
                if v != f:
                    add(("o", u), ("i", v), 1)
        add(("o", s), "Z", 0)
        add(("o", t), "Z", 0)
        src = ("o", f)
        for _ in range(2):
            d = {src: 0}
            pe = {}
            changed = True
            while changed:
                changed = False
                for u in list(d):
                    for ei in graph[u]:
                        v, cap, cost = edges[ei]
                        if cap > 0 and d[u] + cost < d.get(v, INF):
                            d[v] = d[u] + cost
                            pe[v] = ei
                            changed = True
            if "Z" not in d:
                return None
            v = "Z"
            while v != src:
                ei = pe[v]
                edges[ei][1] -= 1
                edges[ei ^ 1][1] += 1
                v = edges[ei ^ 1][0]

        def flow_succ(u):
            return [edges[ei][0] for ei in graph[u]
                    if ei % 2 == 0 and edges[ei][1] == 0]

        legs = {}
        for v in flow_succ(src):
            seq = [f]
            while v != "Z" and v[1] not in seq and len(seq) <= len(switches):
                seq.append(v[1])
                nx = [w for w in flow_succ(("o", v[1]))]
                if not nx:
                    break
                v = nx[0]
            if v == "Z":
                legs[seq[-1]] = seq
        a, b = legs.get(s), legs.get(t)
        if a is None or b is None or set(a[1:]) & set(b[1:]):
            return None
        return list(reversed(a)) + b[1:]

    fw_cache = {}
    tree_tag = {}       # (f, t) -> (tag, parent map)
    path_rules = defaultdict(dict)  # switch -> {tag: action}
    tag_arrive = defaultdict(set)   # target switch -> switches tagged pkts reach
    next_tag = [100]

    def new_tag():
        next_tag[0] += 1
        return next_tag[0] - 1

    def install_explicit(p, f):
        fi = p.index(f)
        tag_arrive[p[-1]].update(p[1:])
        t1 = new_tag()
        t2 = new_tag()
        for i in range(1, len(p) - 1):
            if i < fi:
                path_rules[p[i]][t1] = ("fwd", p[i + 1], None, False)
            elif i == fi:
                path_rules[p[i]][t1] = ("fwd", p[i + 1], t2, False)
            else:
                path_rules[p[i]][t2] = ("fwd", p[i + 1], None, False)
        if fi == 0:
            return ("fwd", p[1], t2, False)
        return ("fwd", p[1], t1, False)

    def fw_route(s, t):
        if s not in dist[t]:
            return _DROP
        if any(x in fwset for x in path(s, t)):
            return "direct"
        # 1) tagged BFS tree to f avoiding the generic post-firewall leg.
        best = None
        for f in fws:
            if s not in dist[f] or t not in dist[f] or s == t:
                continue
            post = path(f, t)
            if s in post:
                continue
            key = (f, t)
            if key not in tree_tag:
                tree_tag[key] = (None, bfs_tree(f, set(post[1:])))
            par = tree_tag[key][1]
            if s not in par:
                continue
            pre = [s]
            while pre[-1] != f:
                pre.append(par[pre[-1]])
            k = (len(pre) + len(post), f)
            if best is None or k < best[0]:
                best = (k, f, pre)
        if best is not None:
            _, f, pre = best
            tag_arrive[t].update(pre[1:])
            tg, par = tree_tag[(f, t)]
            if tg is None:
                tg = new_tag()
                tree_tag[(f, t)] = (tg, par)
            for i in range(1, len(pre) - 1):
                path_rules[pre[i]][tg] = ("fwd", pre[i + 1], None, False)
            return ("fwd", pre[1], tg, False)
        # 2) explicit node-disjoint path through some firewall.
        best = None
        for f in fws:
            if s not in dist[f] or t not in dist[f] or s == t:
                continue
            p = disjoint_via(f, s, t)
            if p and (best is None or (len(p), f) < best[0]):
                best = ((len(p), f), f, p)
        if best is None:
            # 3) last resort: concatenated shortest paths (may revisit).
            for f in fws:
                if s not in dist[f] or t not in dist[f]:
                    continue
                p = path(s, f) + path(f, t)[1:]
                if best is None or (len(p), f) < best[0]:
                    best = ((len(p), f), f, p)
        if best is None:
            return _DROP
        _, f, p = best
        if len(p) == 1:
            return "direct"
        return install_explicit(p, f)

    def fw_action(s, d):
        t = host_sw[d]
        key = (s, t)
        if key not in fw_cache:
            fw_cache[key] = fw_route(s, t)
        res = fw_cache[key]
        if res == "direct":
            return generic(s, d)
        return res

    def concrete(s, d, a):
        if a == "drop":
            return _DROP
        if a == "direct":
            return generic(s, d)
        return fw_action(s, d)

    # ---- per-switch rule lists -----------------------------------------
    sigs_of = {}
    for h in live_hosts:
        s = host_sw[h]
        sigs = {}
        for d in live_hosts:
            if d == h:
                continue
            specs, default = abstract_policy(h, d)
            cdef = concrete(s, d, default)
            cspecs = [(pr, pt, concrete(s, d, a)) for pr, pt, a in specs]
            sigs[d] = (_prune(cspecs, cdef), cdef)
        sigs_of[h] = sigs

    def block_cost(blocks):
        return sum(len(k[0]) + (0 if k[2] else 1) for _, _, k in blocks)

    def host_blocks(h, fall):
        """Cheapest in_port block for ``h``; ``fall`` maps each destination to
        the (specs, default) behaviour a fall-through packet receives."""
        best = None
        for mode in ("allow", "deny"):
            pairs = []
            for d in live_hosts:
                if d == h:
                    continue
                specs, cdef = sigs_of[h][d]
                if mode == "allow":
                    ft = cdef == _DROP
                    skip = not specs and ft
                else:
                    fspecs, fdef = fall[d]
                    ft = not fspecs and cdef == fdef
                    skip = specs == fspecs and cdef == fdef
                pairs.append((host_ip[d], _SKIP if skip else (specs, cdef, ft)))
            blocks = [b for b in _cover(pairs) if b[2] != _SKIP]
            cnt = block_cost(blocks) + (1 if mode == "allow" else 0)
            if best is None or cnt < best[0]:
                best = (cnt, mode, blocks)
        return best

    # Switch-shared ACL (in_port wildcard, placed after the host blocks):
    # only for remote destinations whose packets never transit this switch
    # (generically or tagged), so it is hit by local-host traffic alone.
    # Tagged packets (including VLAN-forged ones) may reach any switch on a
    # tag path regardless of their destination, so those switches never share.
    gen_parents = {t: set(nh[t].values()) for t in switches}
    tag_nodes = set()
    for nodes in tag_arrive.values():
        tag_nodes |= nodes
    ingress_rules = defaultdict(list)
    shared_rules = defaultdict(list)
    for s in sorted(switches):
        loc = [h for h in live_hosts if host_sw[h] == s]
        if not loc:
            continue
        base_fall = {d: ((), generic(s, d)) for d in live_hosts}
        share_fall = dict(base_fall)
        if s not in fwset and s not in tag_nodes:
            for d in live_hosts:
                t = host_sw[d]
                if t == s or s in gen_parents[t] or s in tag_arrive[t]:
                    continue
                cnt = {}
                for h in loc:
                    sg = sigs_of[h][d]
                    cnt[sg] = cnt.get(sg, 0) + 1
                share_fall[d] = max(cnt, key=cnt.get)
        best = None
        for fall in (base_fall, share_fall):
            hb = [(h,) + host_blocks(h, fall) for h in loc]
            pairs = []
            for d in live_hosts:
                fs, fd = fall[d]
                gen = generic(s, d)
                key = _SKIP if (not fs and fd == gen) else (fs, fd, fd == gen)
                pairs.append((host_ip[d], key))
            sb = [b for b in _cover(pairs) if b[2] != _SKIP]
            cost = sum(x[1] for x in hb) + block_cost(sb)
            if best is None or cost < best[0]:
                best = (cost, hb, sb)
        _, hb, sb = best
        rules = ingress_rules[s]
        for h, _, mode, blocks in hb:
            for base, plen, (specs, cdef, ft) in blocks:
                dst = _prefix_str(base, plen)
                for pr, pt, act in specs:
                    rules.append(_rule(act, in_port=h, dst=dst, proto=pr,
                                       port=pt))
                if not ft:
                    rules.append(_rule(cdef, in_port=h, dst=dst))
            if mode == "allow":
                rules.append(_rule(_DROP, in_port=h))
        for base, plen, (specs, cdef, ft) in sb:
            dst = _prefix_str(base, plen)
            for pr, pt, act in specs:
                shared_rules[s].append(_rule(act, dst=dst, proto=pr, port=pt))
            if not ft:
                shared_rules[s].append(_rule(cdef, dst=dst))

    # Generic plane over a global, switch-consistent address partition.
    gblocks = _cover([(host_ip[h], host_sw[h]) for h in live_hosts])
    hosts_in_block = defaultdict(list)
    for base, plen, t in gblocks:
        span = 1 << (32 - plen)
        for h in live_hosts:
            if host_sw[h] == t and base <= host_ip[h] < base + span:
                hosts_in_block[(base, plen)].append(h)

    merged_of, gaps_of = {}, {}
    for s in sorted(switches):
        remote = {}
        gaps = []
        for base, plen, t in gblocks:
            if t == s:
                ips = {host_ip[h] for h in hosts_in_block[(base, plen)]}
                if (1 << (32 - plen)) > len(ips):
                    gaps.append((base, plen))
            elif s in dist[t]:
                remote[(base, plen)] = ("fwd", nh[t][s], None, True)
        merged_of[s] = _merge_siblings(remote)
        gaps_of[s] = gaps

    # Default routes: the most common remote next hop becomes a catch-all,
    # provided the default graph stays acyclic.  A switch with a default
    # drops non-host addresses of its own blocks explicitly, so that such
    # addresses stop at their partition owner instead of bouncing back.
    default_nb = {}

    def default_cycle(s, n):
        v = n
        while True:
            if v == s:
                return True
            if v not in default_nb:
                return False
            v = default_nb[v]

    cands = []
    for s in sorted(switches):
        cnt = defaultdict(int)
        for act in merged_of[s].values():
            cnt[act[1]] += 1
        for n, c in cnt.items():
            gain = c - 1 - len(gaps_of[s])
            if gain > 0:
                cands.append((-gain, s, n))
    for _, s, n in sorted(cands):
        if s not in default_nb and not default_cycle(s, n):
            default_nb[s] = n

    tables = {}
    for s in sorted(switches):
        rules = list(ingress_rules.get(s, []))
        rules.extend(shared_rules.get(s, []))
        for tg in sorted(path_rules.get(s, {})):
            rules.append(_rule(path_rules[s][tg], vlan=tg))
        local = []
        for base, plen, t in gblocks:
            if t == s:
                for h in hosts_in_block[(base, plen)]:
                    local.append(h)
        for h in local:
            rules.append(_rule(("fwd", h, None, True),
                               dst=_prefix_str(host_ip[h], 32)))
        merged = merged_of[s]
        dnb = default_nb.get(s)
        for (base, plen) in sorted(merged, key=lambda x: (x[0], -x[1])):
            if dnb is not None and merged[(base, plen)][1] == dnb:
                continue
            rules.append(_rule(merged[(base, plen)],
                               dst=_prefix_str(base, plen)))
        if dnb is not None:
            for base, plen in gaps_of[s]:
                rules.append(_rule(_DROP, dst=_prefix_str(base, plen)))
            rules.append(_rule(("fwd", dnb, None, True)))
        n = len(rules)
        for i, r in enumerate(rules):
            r["priority"] = 10 + n - i
        tables[s] = {"stages": 1, "rules": rules}

    return {
        "schema_version": "1.0",
        "topology_id": topo.get("topology_id", topo.get("id")),
        "switches": tables,
        "parametric_certificate": generate_parametric_certificate(
            "EnterpriseNet"),
    }


def generate_parametric_certificate(boundary_name: str):
    if boundary_name != "EnterpriseNet":
        return None
    return {
        "boundary": "EnterpriseNet",
        "mode": "mode2_hints",
        "invariants": [
            "forall s, h, pkt: in_port(pkt) == h and attached(h, s) => "
            "classified_by_ingress_acl(s, h, pkt)",
            "forall s, pkt: guest_src(pkt) and internal_dst(pkt) => "
            "dropped_at_ingress(s, pkt)",
            "forall s, pkt: vlan(pkt) == fw_tag(f) => "
            "next_hop(s, pkt) == tree_next(s, f)",
            "forall s, pkt: requires_firewall(pkt) and delivered(pkt) => "
            "visited_firewall(pkt)",
            "forall pkt: delivered(pkt) => vlan(pkt) == 0",
        ],
        "ranking_function": {
            "type": "shortest_path_distance",
            "monotone_strict": True,
            "lexicographic": ["fw_tag_phase", "dist(s, target)"],
        },
        "boogie_hints": [],
    }
