#!/usr/bin/env python3
"""omegabox JSON-RPC latency bench. Run: python3 -I bench/bench.py  (from anywhere)."""
import json, os, statistics, subprocess, sys, time, select

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
PROJ = os.path.join(HERE, "proj")
MNT = os.path.join(HERE, "mnt")
BIN = os.path.join(WS, "target", "release", "omegabox")
REPS = int(os.environ.get("REPS", "50"))


def setup_proj():
    if os.path.isdir(PROJ) and any(os.scandir(PROJ)):
        return
    os.makedirs(PROJ, exist_ok=True)
    n = 0
    for d in ["", "src", "src/util", "docs", "tests"]:
        os.makedirs(os.path.join(PROJ, d), exist_ok=True)
        for i in range(10):
            n += 1
            name = "f%d.txt" % n
            with open(os.path.join(PROJ, d, name), "w") as f:
                for j in range(20):
                    f.write("line %d of %s%s\n" % (j, name, " foo" if j % 7 == 0 else ""))
    with open(os.path.join(PROJ, "small.txt"), "w") as f:
        f.write("alpha\nbeta\ngamma\n")


def pct(xs, p):
    xs = sorted(xs)
    k = max(0, min(len(xs) - 1, int(round(p / 100.0 * len(xs) + 0.5)) - 1))
    return xs[k]


class Client:
    def __init__(self):
        self.p = subprocess.Popen([BIN, "serve", "--project", PROJ, "--mount", MNT],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                  bufsize=0)
        self.buf = b""
        self.id = 0
        t0 = time.perf_counter()
        line = self._readline(timeout=30)
        self.startup = time.perf_counter() - t0
        ev = json.loads(line)
        if ev.get("event") != "ready":
            raise RuntimeError("unexpected first line: %r" % line)
        self.ready = ev

    def _readline(self, timeout=60):
        fd = self.p.stdout.fileno()
        deadline = time.monotonic() + timeout
        while b"\n" not in self.buf:
            r, _, _ = select.select([fd], [], [], max(0, deadline - time.monotonic()))
            if not r:
                raise TimeoutError("no output; stderr=%r" % self._stderr())
            chunk = os.read(fd, 65536)
            if not chunk:
                raise RuntimeError("EOF from omegabox; rc=%s stderr=%r" % (self.p.poll(), self._stderr()))
            self.buf += chunk
        line, self.buf = self.buf.split(b"\n", 1)
        return line.decode()

    def _stderr(self):
        try:
            if self.p.poll() is not None:
                return self.p.stderr.read().decode(errors="replace")
        except Exception:
            pass
        return "<running>"

    def call(self, method, params=None):
        self.id += 1
        msg = json.dumps({"jsonrpc": "2.0", "id": self.id, "method": method, "params": params or {}}) + "\n"
        t0 = time.perf_counter()
        self.p.stdin.write(msg.encode())
        while True:
            line = self._readline()
            resp = json.loads(line)
            if resp.get("id") == self.id:
                break
        dt = time.perf_counter() - t0
        return resp, dt


def bench(cl, label, fn, results):
    lat = []
    errs = []
    for i in range(REPS):
        method, params = fn(i)
        resp, dt = cl.call(method, params)
        if "error" in resp:
            errs.append(resp["error"])
        lat.append(dt * 1000)
    results.append((label, statistics.median(lat), pct(lat, 95), min(lat), max(lat), len(errs)))
    if errs:
        print("  [%s] %d errors, first: %s" % (label, len(errs), json.dumps(errs[0])), flush=True)
    return lat


def is_mounted(path):
    path = os.path.realpath(path)
    with open("/proc/self/mountinfo") as f:
        for l in f:
            if l.split()[4] == path:
                return True
    return False


def main():
    setup_proj()
    os.makedirs(MNT, exist_ok=True)
    if not os.path.exists(BIN):
        sys.exit("binary missing: " + BIN)
    results = []

    # Floor: raw bash -c true spawn from Python
    lat = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        subprocess.run(["bash", "-c", "true"], cwd=PROJ, check=True)
        lat.append((time.perf_counter() - t0) * 1000)
    results.append(("[floor] subprocess bash -c true", statistics.median(lat), pct(lat, 95), min(lat), max(lat), 0))
    heavy_raw = "cat f1.txt > /dev/null; ls -la >/dev/null; echo hi > raw_new.txt; grep -r foo . >/dev/null"
    lat = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        subprocess.run(["bash", "-c", heavy_raw], cwd=PROJ)
        lat.append((time.perf_counter() - t0) * 1000)
    try:
        os.unlink(os.path.join(PROJ, "raw_new.txt"))
    except FileNotFoundError:
        pass
    results.append(("[floor] subprocess bash heavy (host fs)", statistics.median(lat), pct(lat, 95), min(lat), max(lat), 0))

    cl = Client()
    print("ready:", json.dumps(cl.ready), "startup %.1f ms" % (cl.startup * 1000), flush=True)
    print("mounted:", is_mounted(MNT), flush=True)

    r, _ = cl.call("tool.bash", {"command": "true"})
    print("sample tool.bash result:", json.dumps(r)[:400], flush=True)

    bench(cl, "tool.bash true", lambda i: ("tool.bash", {"command": "true"}), results)
    heavy = "cat f1.txt > /dev/null; ls -la >/dev/null; echo hi > new.txt; grep -r foo . >/dev/null"
    r, _ = cl.call("tool.bash", {"command": heavy})
    print("sample heavy result:", json.dumps(r)[:400], flush=True)
    bench(cl, "tool.bash cat/ls/echo/grep -r", lambda i: ("tool.bash", {"command": heavy}), results)
    bench(cl, "tool.read small.txt", lambda i: ("tool.read", {"path": "small.txt"}), results)
    bench(cl, "tool.write w.txt", lambda i: ("tool.write", {"path": "w.txt", "content": "hello %d\n" % i}), results)
    # edit alternates alpha<->ALPHA so each call matches exactly once
    bench(cl, "tool.edit small.txt",
          lambda i: ("tool.edit", {"path": "small.txt",
                                   "old_text": "alpha" if i % 2 == 0 else "ALPHA",
                                   "new_text": "ALPHA" if i % 2 == 0 else "alpha"}), results)
    r, _ = cl.call("checkpoint.create", {"ckpt_id": "c1"})
    print("checkpoint.create c1:", json.dumps(r)[:300], flush=True)
    bench(cl, "checkpoint.create {}", lambda i: ("checkpoint.create", {}), results)
    bench(cl, "checkpoint.restore c1", lambda i: ("checkpoint.restore", {"ckpt_id": "c1"}), results)
    bench(cl, "branch.create b<i>", lambda i: ("branch.create", {"name": "b%d" % i}), results)
    bench(cl, "branch.switch b<i>/main",
          lambda i: ("branch.switch", {"name": "b%d" % i if i % 2 == 0 else "main"}), results)
    cl.call("branch.switch", {"name": "main"})
    cl.call("tool.write", {"path": "src/changed.txt", "content": "x\n"})
    r, _ = cl.call("diff.list", {})
    print("diff.list sample:", json.dumps(r)[:300], flush=True)
    bench(cl, "diff.list {}", lambda i: ("diff.list", {}), results)
    bench(cl, "session.status {}", lambda i: ("session.status", {}), results)

    resp, dt = cl.call("session.stop", {})
    print("session.stop:", json.dumps(resp), "%.1f ms" % (dt * 1000), flush=True)
    try:
        rc = cl.p.wait(timeout=20)
    except subprocess.TimeoutExpired:
        rc = "TIMEOUT"
        cl.p.kill()
    err = cl.p.stderr.read().decode(errors="replace")
    print("exit code:", rc, flush=True)
    if err.strip():
        print("stderr:", err.strip()[:2000], flush=True)
    print("still mounted after stop:", is_mounted(MNT), flush=True)
    print("mnt listing after stop:", os.listdir(MNT), flush=True)

    print("\n%-42s %9s %9s %9s %9s %5s" % ("operation", "median", "p95", "min", "max", "errs"))
    for lab, med, p95, mn, mx, ne in results:
        print("%-42s %8.2fms %8.2fms %8.2fms %8.2fms %5d" % (lab, med, p95, mn, mx, ne))


if __name__ == "__main__":
    main()
