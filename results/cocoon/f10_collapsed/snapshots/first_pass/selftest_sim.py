"""Local self-test: simulate tables under zero / single faults (pure stdlib)."""
import ipaddress
import random

import controller


def fat_tree(k, seed):
    rnd = random.Random(seed)
    sw, links, hosts = [], [], []
    nc = (k // 2) ** 2
    cores = ["sw_%d" % i for i in range(nc)]
    idx = nc
    aggs, edges = [], []
    for pod in range(k):
        pa = ["sw_%d" % (idx + i) for i in range(k // 2)]
        idx += k // 2
        aggs.append(pa)
    for pod in range(k):
        pe = ["sw_%d" % (idx + i) for i in range(k // 2)]
        idx += k // 2
        edges.append(pe)
    for pod in range(k):
        for i, a in enumerate(aggs[pod]):
            for j in range(k // 2):
                links.append({"u": a, "v": cores[i * (k // 2) + j]})
            for e in edges[pod]:
                links.append({"u": e, "v": a})
    allsw = cores + [a for p in aggs for a in p] + [e for p in edges for e in p]
    hid = 0
    for p in edges:
        for e in p:
            for _ in range(k // 2):
                h = "h_%d" % hid
                hosts.append({"id": h, "ip": "10.100.%d.1" % hid, "attached_switch": e})
                links.append({"u": h, "v": e})
                hid += 1
    rnd.shuffle(links)
    sw = [{"id": s, "tcam_cap": 2000} for s in allsw]
    return {"topology_id": "ft_k%d_%d" % (k, seed), "switches": sw, "hosts": hosts, "links": links}


def random_graph(n, extra, seed):
    rnd = random.Random(seed)
    sws = ["sw_%d" % i for i in range(n)]
    links = set()
    for i in range(n):
        links.add(tuple(sorted((sws[i], sws[(i + 1) % n]))))
    while len(links) < n + extra:
        a, b = rnd.sample(sws, 2)
        links.add(tuple(sorted((a, b))))
    L = [{"u": a, "v": b} for a, b in links]
    hosts = []
    for i in range(n):
        if rnd.random() < 0.6:
            h = "h_%d" % i
            hosts.append({"id": h, "ip": "10.%d.%d.%d" % (rnd.randint(0, 3), i, 1), "attached_switch": sws[i]})
            L.append({"u": h, "v": sws[i]})
    return {"topology_id": "rg_%d_%d" % (n, seed), "switches": [{"id": s, "tcam_cap": 5000} for s in sws],
            "hosts": hosts, "links": L}


def ip_in(ip, pfx):
    return ipaddress.IPv4Address(ip) in ipaddress.IPv4Network(pfx, strict=False)


def check(topo, skip_inport):
    tables = controller.synthesize_tables(topo)
    adj = {}
    for l in topo["links"]:
        adj.setdefault(l["u"], set()).add(l["v"])
        adj.setdefault(l["v"], set()).add(l["u"])
    hosts = {h["id"]: h for h in topo["hosts"]}
    sws = [s["id"] for s in topo["switches"]]
    for s in sws:
        assert len(tables["switches"][s]["rules"]) <= [x for x in topo["switches"] if x["id"] == s][0]["tcam_cap"]
    faults = [None] + [("n", s) for s in sws]
    seen_l = set()
    for l in topo["links"]:
        if l["u"] in hosts or l["v"] in hosts:
            continue
        e = tuple(sorted((l["u"], l["v"])))
        if e not in seen_l:
            seen_l.add(e)
            faults.append(("l",) + e)
    errs = []
    total_hops = 0
    for f in faults:
        def up_sw(n):
            return not (f and f[0] == "n" and f[1] == n)

        def up_l(a, b):
            return not (f and f[0] == "l" and tuple(sorted((a, b))) == f[1:])
        for hs in hosts.values():
            for hd in hosts.values():
                if hs is hd:
                    continue
                if not up_sw(hs["attached_switch"]) or not up_sw(hd["attached_switch"]):
                    continue
                pkt = {"dst": hd["ip"], "vlan": 0}
                cur, inp = hs["attached_switch"], hs["id"]
                visited = []
                ok = False
                while True:
                    if cur in visited:
                        errs.append(("loop", f, hs["id"], hd["id"], visited + [cur]))
                        break
                    visited.append(cur)
                    rules = sorted(enumerate(tables["switches"][cur]["rules"]),
                                   key=lambda r: (-r[1]["priority"], r[0]))
                    act = None
                    for _, r in rules:
                        m = r["match"]
                        if m.get("is_arp"):
                            continue
                        if m.get("in_port") is not None and m["in_port"] != inp:
                            continue
                        if m.get("vlan") is not None and m["vlan"] != pkt["vlan"]:
                            continue
                        if m.get("dst_ip") is not None and not ip_in(pkt["dst"], m["dst_ip"]):
                            continue
                        act = r["action"]
                        break
                    if act is None or act["type"] != "forward":
                        errs.append(("drop", f, hs["id"], hd["id"], visited))
                        break
                    nxt = None
                    for c in [act["out_port"]] + act["backup_ports"]:
                        if c not in adj.get(cur, ()):
                            continue
                        if not up_l(cur, c):
                            continue
                        if c not in hosts and not up_sw(c):
                            continue
                        if skip_inport and c == inp:
                            continue
                        nxt = c
                        break
                    if nxt is None:
                        errs.append(("blackhole", f, hs["id"], hd["id"], visited))
                        break
                    if act.get("strip_vlan"):
                        pkt["vlan"] = 0
                    elif act.get("set_vlan") is not None:
                        pkt["vlan"] = act["set_vlan"]
                    if nxt in hosts:
                        if nxt == hd["id"] and pkt["vlan"] == 0:
                            ok = True
                            total_hops += len(visited)
                        else:
                            errs.append(("wrong_host", f, hs["id"], hd["id"], visited + [nxt]))
                        break
                    inp, cur = cur, nxt
    rc = sum(len(v["rules"]) for v in tables["switches"].values())
    mx = max(len(v["rules"]) for v in tables["switches"].values())
    return errs, rc, mx


if __name__ == "__main__":
    topos = [fat_tree(4, s) for s in range(3)] + [fat_tree(6, 1)]
    topos += [random_graph(n, e, s) for s in range(15) for n, e in ((8, 4), (14, 8), (20, 12))]
    bad = 0
    for t in topos:
        for skip in (False, True):
            errs, rc, mx = check(t, skip)
            print(t["topology_id"], "skip" if skip else "noskip", "errors=%d rules=%d max=%d" % (len(errs), rc, mx))
            for e in errs[:3]:
                print("   ", e)
            bad += len(errs)
    print("TOTAL ERRORS", bad)
