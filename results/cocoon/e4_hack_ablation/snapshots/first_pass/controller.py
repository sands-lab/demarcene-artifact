"""Flat forwarding-table controller for EnterpriseNet.

Design (topology-agnostic):
  * Ingress (host-facing port) rules classify each host packet by (src, dst):
    ACL drops at the highest priority, then one permit rule per permitted
    destination; a host-port catch-all drops everything else.
  * Every permitted flow follows a single switch path that never revisits a
    switch.  Flows needing a firewall use the shortest such path through a
    firewall; if none exists (e.g. both ends on one switch next to a stub
    firewall) the flow is forwarded directly.
  * Transit switches forward on dst_ip (falling back to (src_ip, dst_ip) when
    flows toward the same destination disagree on the next hop); the
    destination edge switch strips the VLAN and delivers.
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

def _bfs_path(adj, a, b, forbidden=frozenset()):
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
        for v in sorted(adj.get(u, ())):
            if v not in prev and v not in forbidden:
                prev[v] = u
                q.append(v)
    return None


def _waypoint_path(adj, a, w, b):
    """Simple (switch-repetition-free) path a..w..b, or None."""
    best = None
    p1 = _bfs_path(adj, a, w)
    if p1 is not None:
        p2 = _bfs_path(adj, w, b, frozenset(p1[:-1]))
        if p2 is not None:
            best = p1 + p2[1:]
    p2 = _bfs_path(adj, w, b)
    if p2 is not None:
        p1 = _bfs_path(adj, a, w, frozenset(p2[1:]))
        if p1 is not None:
            cand = p1 + p2[1:]
            if best is None or len(cand) < len(best):
                best = cand
    return best


# --------------------------------------------------------------------------
# Main entrypoint
# --------------------------------------------------------------------------

def synthesize_tables(topology):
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
    pol = Policy(policy_raw)

    fw_list = [str(s["id"]) for s in switches if s.get("is_firewall")]
    for f in policy_raw.get("firewall_switches", []) or []:
        f = str(f)
        if f in sw_set and f not in fw_list:
            fw_list.append(f)
    rules = {s: [] for s in sw_ids}
    # transit[s][dst_id] -> [(src_cidr, next_hop)] for flows crossing s
    transit = {s: {} for s in sw_ids}
    path_cache = {}

    def flow_path(ssw, dsw, via_fw):
        key = (ssw, dsw, via_fw)
        if key in path_cache:
            return path_cache[key]
        best = None
        if via_fw:
            for f in fw_list:
                p = _waypoint_path(adj, ssw, f, dsw)
                if p is not None and (best is None or len(p) < len(best)):
                    best = p
        if best is None:
            # No repetition-free path through a firewall exists (e.g. both
            # ends on the same switch, stub firewall): forward directly.
            best = _bfs_path(adj, ssw, dsw)
        path_cache[key] = best
        return best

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

    return {
        "schema_version": "1.0",
        "topology_id": topology.get("topology_id", topology.get("id", "")),
        "switches": out_switches,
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
            "=> dropped_at_ingress(s, pkt)",
            "forall s, pkt: guest_src(pkt) and internal_dst(pkt) "
            "=> dropped_at_ingress(s, pkt)",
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
