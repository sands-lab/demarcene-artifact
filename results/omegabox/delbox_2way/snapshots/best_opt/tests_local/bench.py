#!/usr/bin/env python3
"""Micro-benchmark for delbox: per-operation latency of RPCs, exec and POSIX I/O.

Usage: python3 tests_local/bench.py [nfiles]
"""

import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
BIN = os.path.join(WS, "target", "release", "delbox")
RUN = os.path.join(HERE, "benchrun")
PROJ = os.path.join(RUN, "project")
MNT = os.path.join(RUN, "mnt")


def is_mounted(path):
    with open("/proc/self/mountinfo") as f:
        return any(l.split(" ")[4] == path for l in f)


class D:
    def __init__(self):
        self.p = subprocess.Popen([BIN, "serve", "--project", PROJ, "--mount", MNT],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.i = 0
        json.loads(self.p.stdout.readline())

    def call(self, m, params=None):
        self.i += 1
        self.p.stdin.write((json.dumps({"jsonrpc": "2.0", "id": self.i, "method": m, "params": params or {}}) + "\n").encode())
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r)
        return r["result"]


def timeit(name, n, fn):
    t0 = time.perf_counter()
    for i in range(n):
        fn(i)
    el = (time.perf_counter() - t0) * 1000
    print(f"{name:40s} n={n:5d} total={el:9.2f}ms  per={el / n:8.3f}ms", flush=True)


def main():
    nfiles = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    if is_mounted(MNT):
        subprocess.run(["fusermount", "-u", "-z", MNT])
    shutil.rmtree(RUN, ignore_errors=True)
    os.makedirs(MNT)
    for i in range(nfiles):
        d = os.path.join(PROJ, f"pkg{i % 20}", f"sub{i % 7}")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f"mod{i}.py"), "w") as f:
            f.write(("x = %d\n" % i) * 200)
    t0 = time.perf_counter()
    d = D()
    print(f"startup {(time.perf_counter() - t0) * 1000:.1f}ms")
    M = lambda *p: os.path.join(MNT, *p)  # noqa: E731
    try:
        files = []
        for dp, _, fns in os.walk(MNT):
            files += [os.path.join(dp, f) for f in fns]
        timeit("posix read all files (cold)", 1, lambda _: [open(f, "rb").read() for f in files])
        timeit("posix read all files (warm)", 1, lambda _: [open(f, "rb").read() for f in files])
        timeit("posix stat", 2000, lambda i: os.stat(files[i % len(files)]))
        def wr(i):
            with open(files[i % len(files)], "wb") as f:
                f.write(b"y = 1\n" * 300)
        timeit("posix write-trunc existing", 300, wr)
        def edit(i):
            p = files[(i * 7) % len(files)]
            s = open(p, "rb").read()
            with open(p, "wb") as f:
                f.write(s.replace(b"1", b"2", 1))
        timeit("posix read+edit", 300, edit)
        def newf(i):
            with open(M(f"new{i}.txt"), "wb") as f:
                f.write(b"z" * 5000)
        timeit("posix create new", 300, newf)
        big = b"q" * (1 << 20)
        def bigw(i):
            with open(M("big.bin"), "wb") as f:
                f.write(big * 8)
        timeit("posix write 8MB", 5, bigw)
        timeit("posix listdir", 200, lambda i: os.listdir(M(f"pkg{i % 20}", f"sub{i % 7}")))
        timeit("rpc session.status", 100, lambda i: d.call("session.status"))
        timeit("rpc checkpoint.create", 100, lambda i: d.call("checkpoint.create"))
        timeit("rpc diff.list", 100, lambda i: d.call("diff.list"))
        def cr(i):
            wr(i)
            d.call("checkpoint.create")
            d.call("checkpoint.restore", {"ckpt_id": "c%d" % (1 + i % 50)})
        timeit("write+ckpt+restore", 100, cr)
        for b in range(5):
            d.call("branch.create", {"name": f"b{b}"})
        def sw(i):
            d.call("branch.switch", {"name": f"b{i % 5}"})
            wr(i)
        timeit("branch.switch+write", 100, sw)
        d.call("branch.switch", {"name": "main"})
        timeit("exec true", 100, lambda i: d.call("session.exec", {"argv": ["true"]}))
        timeit("exec cat", 100, lambda i: d.call("session.exec", {"argv": ["cat", os.path.relpath(files[i], MNT)]}))
        timeit("exec sh -c grep -r", 10, lambda i: d.call("session.exec", {"argv": ["sh", "-c", "grep -rl 'x = 5' . | wc -l"]}))
        timeit("exec python3 -c pass", 10, lambda i: d.call("session.exec", {"argv": ["python3", "-c", "pass"]}))
        timeit("exec ls -lR", 10, lambda i: d.call("session.exec", {"argv": ["ls", "-lR"]}))
        timeit("rpc changes.abort", 1, lambda i: d.call("changes.abort", {"reset_all": True}))
        d.call("session.stop")
        d.p.wait(timeout=10)
    finally:
        if d.p.poll() is None:
            d.p.kill()
        if is_mounted(MNT):
            subprocess.run(["fusermount", "-u", "-z", MNT])
        shutil.rmtree(RUN, ignore_errors=True)


if __name__ == "__main__":
    main()
