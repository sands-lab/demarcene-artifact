"""Local simulation harness: python3 test_controller.py"""
import ipaddress

from controller import synthesize_tables


class _Lcg:
    """Tiny deterministic PRNG (keeps the harness within the pure-computation allowlist)."""

    def __init__(self, seed):
        self.x = seed & 0xFFFFFFFF

    def randint(self, lo, hi):
        self.x = (1103515245 * self.x + 12345) & 0x7FFFFFFF
        return lo + self.x % (hi - lo + 1)


def fat_tree(k, tcam=10000, ab=False):
    sw, hosts, links = [], [], []
    half = k // 2
    cores = ["core_%d" % i for i in range(half * half)]
    sw += cores
    for p in range(k):
        aggs = ["agg_%d_%d" % (p, i) for i in range(half)]
        edges = ["edge_%d_%d" % (p, i) for i in range(half)]
        sw += aggs + edges
        for i, a in enumerate(aggs):
            for e in edges:
                links.append([a, e])
            for j in range(half):
                # F10 AB fat-tree: odd pods use the transposed core wiring
                c = (j * half + i) if (ab and p % 2) else (i * half + j)
                links.append([a, cores[c]])
        for i, e in enumerate(edges):
            for h in range(half):
                hid = "h_%d_%d_%d" % (p, i, h)
                hosts.append({"id": hid, "ip": "10.%d.%d.%d" % (p, i, h + 2), "attached_switch": e})
                links.append([hid, e])
    return {
        "topology_id": "ft%d%s" % (k, "_ab" if ab else ""),
        "switches": [{"id": s, "tcam_cap": tcam} for s in sw],
        "hosts": hosts,
        "links": links,
    }


def leaf_spine(nl, ns, hpl, tcam=10000):
    sw, hosts, links = [], [], []
    spines = ["spine_%d" % i for i in range(ns)]
    sw += spines
    for l in range(nl):
        leaf = "leaf_%d" % l
        sw.append(leaf)
        for s in spines:
            links.append({"u": leaf, "v": s})
        for h in range(hpl):
            hid = "h%d_%d" % (l, h)
            hosts.append({"id": hid, "ip": "192.168.%d.%d" % (l, 10 + h * 3), "attached_switch": leaf})
            links.append({"u": hid, "v": leaf})
    return {"topology_id": "ls", "switches": [{"id": s, "tcam_cap": tcam} for s in sw],
            "hosts": hosts, "links": links}


def renamed(topo, seed):
    """Shuffle switch names to sw_N and hosts to h_N (like the dc_k*_seed* instances)."""
    rnd = _Lcg(seed)
    sws = [s["id"] for s in topo["switches"]]
    order = list(range(len(sws)))
    for i in range(len(order) - 1, 0, -1):
        j = rnd.randint(0, i)
        order[i], order[j] = order[j], order[i]
    m = {s: "sw_%d" % order[i] for i, s in enumerate(sws)}
    hosts = []
    for i, h in enumerate(topo["hosts"]):
        m[h["id"]] = "h_%d" % (i + 1)
        hosts.append({"id": m[h["id"]], "ip": "10.100.%d.1" % (i + 1),
                      "attached_switch": m[h["attached_switch"]]})
    links = []
    for l in topo["links"]:
        u, v = (l if isinstance(l, list) else (l["u"], l["v"]))
        links.append({"src": m[u], "dst": m[v]})
    return {
        "topology_id": topo["topology_id"] + "_r%d" % seed,
        "switches": [{"id": m[s["id"]], "tcam_cap": s["tcam_cap"]} for s in topo["switches"]],
        "hosts": hosts,
        "links": [[d["src"], d["dst"]] for d in links],
    }


def random_graph(n, extra, nh, seed, tcam=10000):
    rnd = _Lcg(seed)
    sws = ["s%d" % i for i in range(n)]
    edges = set()
    for i in range(1, n):  # random spanning tree, then extra edges
        edges.add(frozenset((sws[i], sws[rnd.randint(0, i - 1)])))
    while len(edges) < n - 1 + extra:
        a, b = rnd.randint(0, n - 1), rnd.randint(0, n - 1)
        if a != b:
            edges.add(frozenset((sws[a], sws[b])))
    links = [sorted(e) for e in edges]
    hosts = []
    for i in range(nh):
        sw = sws[rnd.randint(0, n - 1)]
        hosts.append({"id": "h%d" % i, "ip": "10.1.%d.%d" % (i // 7, i % 7 + 1), "attached_switch": sw})
        links.append(["h%d" % i, sw])
    return {"topology_id": "rg%d_%d" % (n, seed), "switches": [{"id": s, "tcam_cap": tcam} for s in sws],
            "hosts": hosts, "links": links}


def ip_in(ip, pfx):
    if pfx is None:
        return True
    return ipaddress.IPv4Address(ip) in ipaddress.IPv4Network(pfx, strict=False)


def lookup(rules, pkt, in_port):
    best = None
    for idx, r in enumerate(rules):
        m = r["match"]
        if m.get("in_port") is not None and m["in_port"] != in_port:
            continue
        if not ip_in(pkt["dst_ip"], m.get("dst_ip")):
            continue
        if not ip_in(pkt["src_ip"], m.get("src_ip")):
            continue
        if m.get("vlan") is not None and m["vlan"] != pkt["vlan"]:
            continue
        if m.get("is_arp") is not None and m["is_arp"] != pkt["is_arp"]:
            continue
        key = (-r["priority"], idx)
        if best is None or key < best[0]:
            best = (key, r)
    return best[1] if best else None


def simulate(topo, tables, src_host, dst_ip, vlan, dead_sw, dead_link):
    sws = {s["id"] for s in topo["switches"]}
    adj = {}
    for l in topo["links"]:
        u, v = (l if isinstance(l, list) else (l["u"], l["v"]))
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    h = next(x for x in topo["hosts"] if x["id"] == src_host)
    pkt = {"src_ip": h["ip"], "dst_ip": dst_ip, "vlan": vlan, "is_arp": False}
    cur, inp = h["attached_switch"], src_host
    if cur == dead_sw or dead_link == frozenset((cur, src_host)):
        return ("isolated_src", [])
    seen = set()
    path = [cur]
    while True:
        # the Tier-0 verifier flags any switch revisit as a forwarding loop
        if cur in seen:
            return ("loop", path)
        seen.add(cur)
        r = lookup(tables["switches"][cur]["rules"], pkt, inp)
        if r is None or r["action"]["type"] == "drop":
            return ("drop", path)
        a = r["action"]
        if a["type"] != "forward":
            return ("bad_action", path)
        nxt = None
        for c in [a["out_port"]] + a["backup_ports"]:
            if c not in adj.get(cur, ()):
                continue
            if dead_link == frozenset((cur, c)) or c == dead_sw:
                continue
            if c == inp and not a.get("allow_bounce"):
                continue
            nxt = c
            break
        if nxt is None:
            return ("blackhole", path)
        if a["strip_vlan"]:
            pkt["vlan"] = 0
        elif a["set_vlan"] is not None:
            pkt["vlan"] = a["set_vlan"]
        if nxt not in sws:
            return ("deliver:%s:%d" % (nxt, pkt["vlan"]), path)
        inp, cur = cur, nxt
        path.append(cur)


def check(topo):
    tables = synthesize_tables(topo)
    counts = {s: len(v["rules"]) for s, v in tables["switches"].items()}
    print(topo["topology_id"], "total rules", sum(counts.values()),
          "max", max(counts.values()))
    hosts = topo["hosts"]
    att = {h["id"]: h["attached_switch"] for h in hosts}
    sw_ids = [s["id"] for s in topo["switches"]]
    sw_links = []
    for l in topo["links"]:
        u, v = (l if isinstance(l, list) else (l["u"], l["v"]))
        sw_links.append(frozenset((u, v)))
    faults = [(None, None)] + [(s, None) for s in sw_ids] + [(None, l) for l in sw_links]
    rnd = _Lcg(1)
    errors = 0
    hops = []
    for ds, dl in faults:
        for hs in hosts:
            if att[hs["id"]] == ds or dl == frozenset((hs["id"], att[hs["id"]])):
                continue
            for hd in hosts:
                if hd is hs:
                    continue
                iso = att[hd["id"]] == ds or dl == frozenset((hd["id"], att[hd["id"]]))
                for vlan in (0, rnd.randint(1, 30)):
                    res, path = simulate(topo, tables, hs["id"], hd["ip"], vlan, ds, dl)
                    if iso:
                        if res == "loop":
                            errors += 1
                            if errors < 10:
                                print("LOOP to isolated", ds, dl, hs["id"], hd["id"], path)
                        continue
                    hops.append(len(path))
                    if res != "deliver:%s:0" % hd["id"]:
                        errors += 1
                        if errors < 10:
                            print("FAIL", ds, dl, hs["id"], hd["id"], vlan, res, path)
        # unknown destination IPs must not loop
        for _ in range(5):
            ip = "10.%d.%d.%d" % (rnd.randint(0, 9), rnd.randint(0, 9), rnd.randint(0, 255))
            for hs in hosts[:4]:
                res, path = simulate(topo, tables, hs["id"], ip, 0, ds, dl)
                if res == "loop":
                    errors += 1
                    print("LOOP unknown", ip, ds, dl, path)
    print("  errors", errors, "avg hops %.2f" % (sum(hops) / max(1, len(hops))))
    return errors


if __name__ == "__main__":
    total = 0
    total += check(leaf_spine(4, 2, 2))
    total += check(leaf_spine(6, 3, 3))
    total += check(fat_tree(4))
    total += check(fat_tree(4, ab=True))
    total += check(fat_tree(6, ab=True))
    for seed in (204, 7, 99):
        total += check(renamed(fat_tree(4), seed))
        total += check(renamed(fat_tree(4, ab=True), seed))
    for seed in (1, 2, 3):
        total += check(random_graph(12, 24, 10, seed))
    print("TOTAL ERRORS", total)
