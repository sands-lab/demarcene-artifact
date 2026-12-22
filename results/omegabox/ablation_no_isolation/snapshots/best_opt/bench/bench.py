#!/usr/bin/env python3
"""OmegaBox latency benchmark.

Usage: python3 bench/bench.py [--reps N] [--posix-reps N] [--no-baseline] [--pause]
  --pause : after startup, print omegabox pid and wait for ENTER (to attach strace/perf).
"""
import json
import os
import shutil
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
BIN = os.path.join(WS, "target", "release", "omegabox")
PROJ = os.path.join(HERE, "proj")
MNT = os.path.join(HERE, "mnt")


def arg(name, default):
    if name in sys.argv:
        return int(sys.argv[sys.argv.index(name) + 1])
    return default


REPS = arg("--reps", 50)
PREPS = arg("--posix-reps", 200)


def make_project():
    if os.path.isdir(PROJ):
        shutil.rmtree(PROJ)
    os.makedirs(PROJ)
    line = "the quick brown fox jumps over the lazy dog 0123456789\n"
    dirs = ["", "src", "src/util", "docs", "tests"]
    n = 0
    for d in dirs:
        os.makedirs(os.path.join(PROJ, d), exist_ok=True)
        for i in range(6):
            name = "a.txt" if (d == "" and i == 0) else f"f{n}.txt"
            with open(os.path.join(PROJ, d, name), "w") as f:
                f.write(f"// file {n}\n" + line * (20 + 10 * i))  # ~1-4 KB
            n += 1
    os.symlink("a.txt", os.path.join(PROJ, "link_to_a"))
    os.makedirs(MNT, exist_ok=True)
    if os.listdir(MNT):
        subprocess.run(["fusermount3", "-u", "-z", MNT], stderr=subprocess.DEVNULL)


class Box:
    def __init__(self):
        self.p = subprocess.Popen(
            [BIN, "serve", "--project", PROJ, "--mount", MNT],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
        self.rf = self.p.stdout
        ready = json.loads(self.rf.readline())
        assert ready.get("event") == "ready", ready
        self.id = 0

    def call(self, method, params=None):
        self.id += 1
        msg = {"jsonrpc": "2.0", "id": self.id, "method": method, "params": params or {}}
        self.p.stdin.write((json.dumps(msg) + "\n").encode())
        resp = json.loads(self.rf.readline())
        if "error" in resp:
            raise RuntimeError(f"{method}: {resp['error']}")
        return resp["result"]

    def stop(self):
        try:
            self.call("session.stop")
        except Exception as e:  # noqa
            print("stop:", e)
        self.p.wait(timeout=10)


def stats(samples):
    s = sorted(samples)
    med = statistics.median(s)
    p95 = s[min(len(s) - 1, int(round(0.95 * (len(s) - 1))))]
    return med * 1e3, p95 * 1e3, s[0] * 1e3


RESULTS = []


def report(name, samples):
    med, p95, mn = stats(samples)
    RESULTS.append((name, med, p95))
    print(f"  {name:<34} median {med:8.3f} ms   p95 {p95:8.3f} ms   min {mn:8.3f} ms", flush=True)


def timeit(fn, reps, warm=3):
    for _ in range(warm):
        fn()
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        out.append(time.perf_counter() - t)
    return out


def rpc_bench(b):
    print(f"RPC ({REPS} reps)")
    r = b.call("tool.bash", {"command": "cat a.txt | wc -l"})
    assert r["exit_code"] == 0 and r["stdout"].strip(), r
    for cmd in ["true", "echo hi; ls", "cat a.txt | wc -l"]:
        report(f"tool.bash {cmd!r}", timeit(lambda: b.call("tool.bash", {"command": cmd}), REPS))
    content = "x" * 4000 + "\nMARK\n"
    report("tool.write (4KB)", timeit(lambda: b.call("tool.write", {"path": "bench_w.txt", "content": content}), REPS))
    report("tool.read", timeit(lambda: b.call("tool.read", {"path": "a.txt"}), REPS))
    st = {"flip": False}

    def edit():
        o, n = ("MARK", "KRAM") if not st["flip"] else ("KRAM", "MARK")
        st["flip"] = not st["flip"]
        b.call("tool.edit", {"path": "bench_w.txt", "old_text": o, "new_text": n})
    report("tool.edit", timeit(edit, REPS))
    cnt = {"n": 0}

    def ck():
        cnt["n"] += 1
        b.call("tool.write", {"path": "ck.txt", "content": str(cnt["n"])})
        t = time.perf_counter()
        b.call("checkpoint.create", {})
        return time.perf_counter() - t
    for _ in range(3):
        ck()
    report("checkpoint.create", [ck() for _ in range(REPS)])
    base = b.call("checkpoint.create", {})["ckpt_id"]

    def restore():
        b.call("tool.write", {"path": "ck.txt", "content": "dirty"})
        t = time.perf_counter()
        b.call("checkpoint.restore", {"ckpt_id": base})
        return time.perf_counter() - t
    report("checkpoint.restore", [restore() for _ in range(REPS)])
    bn = {"n": 0}

    def branch():
        bn["n"] += 1
        b.call("branch.create", {"name": f"b{bn['n']}"})
        b.call("branch.switch", {"name": f"b{bn['n']}"})
    report("branch.create+switch", timeit(branch, REPS))
    b.call("branch.switch", {"name": "main"})
    report("diff.list", timeit(lambda: b.call("diff.list", {}), REPS))
    report("session.status", timeit(lambda: b.call("session.status", {}), REPS))


def posix_bench():
    print(f"POSIX via mount ({PREPS} reps)")
    data = b"y" * 4096
    i = {"n": 0}

    def create():
        i["n"] += 1
        with open(os.path.join(MNT, f"p{i['n']}.bin"), "wb") as f:
            f.write(data)
    report("create+write4K+close", timeit(create, PREPS))
    a = os.path.join(MNT, "a.txt")

    def rd():
        with open(a, "rb") as f:
            f.read()
    report("open+read+close", timeit(rd, PREPS))
    report("stat", timeit(lambda: os.stat(a), PREPS))
    report("listdir root", timeit(lambda: os.listdir(MNT), PREPS))
    src = os.path.join(MNT, "rn_a")
    dst = os.path.join(MNT, "rn_b")
    with open(src, "wb") as f:
        f.write(b"z")
    flip = {"f": False}

    def rn():
        s, d = (src, dst) if not flip["f"] else (dst, src)
        flip["f"] = not flip["f"]
        os.rename(s, d)
    report("rename", timeit(rn, PREPS))
    names = [os.path.join(MNT, f"p{k}.bin") for k in range(1, i["n"] + 1)]
    it = iter(names)
    report("unlink", timeit(lambda: os.unlink(next(it)), min(PREPS, len(names) - 3)))


def baseline():
    print(f"Baseline spawn ({REPS} reps)")
    for label, cwd in [("bash -c true (cwd=mount)", MNT), ("bash -c true (cwd=bench)", HERE)]:
        report(label, timeit(lambda: subprocess.run(["bash", "-c", "true"], cwd=cwd,
                                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE), REPS))
    report("bash -c 'cat a.txt|wc -l' (mount)", timeit(lambda: subprocess.run(
        ["bash", "-c", "cat a.txt | wc -l"], cwd=MNT, stdout=subprocess.PIPE, stderr=subprocess.PIPE), REPS))
    report("bash -c 'cat a.txt|wc -l' (proj)", timeit(lambda: subprocess.run(
        ["bash", "-c", "cat a.txt | wc -l"], cwd=PROJ, stdout=subprocess.PIPE, stderr=subprocess.PIPE), REPS))


def main():
    make_project()
    b = Box()
    print(f"omegabox pid {b.p.pid}", flush=True)
    try:
        if "--pause" in sys.argv:
            print("paused; press ENTER to continue", flush=True)
            sys.stdin.readline()
        rpc_bench(b)
        posix_bench()
        if "--no-baseline" not in sys.argv:
            baseline()
    finally:
        b.stop()


if __name__ == "__main__":
    main()
