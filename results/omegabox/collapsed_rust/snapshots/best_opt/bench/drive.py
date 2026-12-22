#!/usr/bin/env python3
"""Latency driver for omegabox. Run from anywhere:  python3 -I bench/drive.py [reps]

Creates bench/proj (if missing) and bench/mnt, starts omegabox, times JSON-RPC
calls and direct POSIX ops through the mount, then stops/unmounts.
"""
import json
import os
import queue
import statistics
import subprocess
import sys
import threading
import time

BENCH = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(BENCH)
BIN = os.path.join(WS, "target", "release", "omegabox")
PROJ = os.path.join(BENCH, "proj")
MNT = os.path.join(BENCH, "mnt")
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
TIMEOUT = 60.0

results = {}   # name -> list of ms
notes = []     # anomalies / errors


def now():
    return time.perf_counter()


def rec(name, ms):
    results.setdefault(name, []).append(ms)


def note(msg):
    notes.append(msg)
    print("NOTE:", msg, file=sys.stderr, flush=True)


def make_proj():
    if os.path.isdir(PROJ) and os.listdir(PROJ):
        return
    layout = {
        "README.md": "# demo project\n\nSome text.\n" * 5,
        "a/one.txt": "alpha\n" * 20,
        "a/two.txt": "beta\n" * 20,
        "a/three.txt": "gamma\n" * 20,
        "a/four.txt": "delta\n" * 20,
        "b/main.py": "def main():\n    print('hi')\n\nmain()\n",
        "b/util.py": "def add(a, b):\n    return a + b\n",
        "b/data.json": json.dumps({"k": list(range(50))}),
        "b/notes.txt": "lorem ipsum dolor sit amet\n" * 30,
        "c/d/deep1.txt": "deep one\n",
        "c/d/deep2.txt": "deep two\n",
        "c/d/e/deeper.txt": "deeper\n" * 10,
        "c/top.txt": "c top\n",
        "src/lib.rs": "pub fn f() -> u32 { 42 }\n",
        "src/main.rs": "fn main() { println!(\"hello\"); }\n",
        "src/mod_a.rs": "// mod a\n" * 40,
        "src/mod_b.rs": "// mod b\n" * 40,
        "docs/guide.md": "Guide text.\n" * 100,
        "docs/faq.md": "Q? A.\n" * 50,
        "Makefile": "all:\n\techo build\n",
    }
    for rel, content in layout.items():
        p = os.path.join(PROJ, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(content)


def mounted(path=MNT):
    with open("/proc/self/mounts") as f:
        for line in f:
            parts = line.split()
            if len(parts) > 1 and parts[1].replace("\\040", " ") == path:
                return True
    return False


def unmount_if_needed():
    if mounted():
        subprocess.run(["fusermount3", "-u", MNT], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if mounted():
        subprocess.run(["fusermount3", "-u", "-z", MNT], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


class Box:
    def __init__(self):
        self.next_id = 1
        self.q = queue.Queue()
        self.stderr_lines = []
        self.t0 = now()
        self.proc = subprocess.Popen(
            [BIN, "serve", "--project", PROJ, "--mount", MNT],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            bufsize=0,
        )
        threading.Thread(target=self._reader, daemon=True).start()
        threading.Thread(target=self._err_reader, daemon=True).start()
        line = self.q.get(timeout=TIMEOUT)
        self.ready_ms = (now() - self.t0) * 1000
        if line is None:
            raise RuntimeError("omegabox exited before ready; stderr: %s" % self.stderr_tail())
        ev = json.loads(line)
        if ev.get("event") != "ready":
            raise RuntimeError("unexpected first line: %r" % line)
        self.ready = ev

    def _reader(self):
        for line in self.proc.stdout:
            self.q.put(line.decode())
        self.q.put(None)

    def _err_reader(self):
        for line in self.proc.stderr:
            self.stderr_lines.append(line.decode(errors="replace"))

    def stderr_tail(self):
        return "".join(getattr(self, "stderr_lines", [])[-20:])

    def call(self, method, params=None):
        rid = self.next_id
        self.next_id += 1
        msg = json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params or {}}) + "\n"
        t = now()
        self.proc.stdin.write(msg.encode())
        self.proc.stdin.flush()
        line = self.q.get(timeout=TIMEOUT)
        dt = (now() - t) * 1000
        if line is None:
            raise RuntimeError("omegabox exited during %s; stderr: %s" % (method, self.stderr_tail()))
        resp = json.loads(line)
        if resp.get("id") != rid:
            note("id mismatch for %s: %r" % (method, resp))
        return resp, dt

    def stop(self):
        """Returns (resp_ms, exit_ms, mount_gone)."""
        t = now()
        resp, dt = self.call("session.stop")
        try:
            self.proc.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            note("process did not exit within %ss after session.stop" % TIMEOUT)
            self.proc.kill()
            self.proc.wait()
        exit_ms = (now() - t) * 1000
        gone = not mounted()
        if "error" in resp:
            note("session.stop error: %r" % resp["error"])
        return dt, exit_ms, gone

    def kill(self):
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()


def timed(box, name, method, params=None, show_err=True):
    resp, dt = box.call(method, params)
    rec(name, dt)
    if "error" in resp and show_err:
        key = "err:" + name
        if key not in results:
            results[key] = []
            note("%s -> error %r" % (name, resp["error"]))
    return resp


def bench_startup(n):
    for i in range(n):
        unmount_if_needed()
        box = Box()
        rec("startup: spawn -> ready line", box.ready_ms)
        if i == 0:
            # first bash right after ready: may wait on landlock ruleset build
            resp, dt = box.call("tool.bash", {"command": "true"})
            rec("tool.bash true (first call after ready)", dt)
            if "error" in resp:
                note("first tool.bash -> error %r" % resp["error"])
        resp_ms, exit_ms, gone = box.stop()
        rec("session.stop: send -> response", resp_ms)
        rec("session.stop: send -> process exit", exit_ms)
        results.setdefault("session.stop: mount gone after exit", []).append(1.0 if gone else 0.0)
        if not gone:
            note("mount still present after session.stop (rep %d)" % i)
            unmount_if_needed()


def bench_rpc(box):
    for i in range(REPS):
        timed(box, "session.status", "session.status")
    for i in range(REPS):
        timed(box, "diff.list (clean)", "diff.list")
    for i in range(REPS):
        timed(box, "checkpoint.create", "checkpoint.create")
    for i in range(REPS):
        timed(box, "checkpoint.restore c0", "checkpoint.restore", {"ckpt_id": "c0"})
    for i in range(REPS):
        t = now()
        timed(box, "branch.create", "branch.create", {"name": "b%d" % i})
        timed(box, "branch.switch", "branch.switch", {"name": "b%d" % i})
        rec("branch.create + branch.switch", (now() - t) * 1000)
    content = "hello world\n" + ("line of text\n" * 50)
    for i in range(REPS):
        timed(box, "tool.write a/x.txt (~700B)", "tool.write", {"path": "a/x.txt", "content": content})
    for i in range(REPS):
        timed(box, "tool.read a/x.txt", "tool.read", {"path": "a/x.txt"})
    for i in range(REPS):
        old, new = ("hello", "HELLO") if i % 2 == 0 else ("HELLO", "hello")
        timed(box, "tool.edit a/x.txt", "tool.edit", {"path": "a/x.txt", "old_text": old, "new_text": new})
    for i in range(REPS):
        timed(box, "diff.list (dirty)", "diff.list")


def bench_bash(box):
    cases = [
        ("bash: true", "true", REPS),
        ("bash: echo hi", "echo hi", REPS),
        ("bash: ls -R . | wc -l", "ls -R . | wc -l", REPS),
        ("bash: cat a/x.txt", "cat a/x.txt", REPS),
        ("bash: sleep 5 & echo bg", "sleep 5 & echo bg", 5),
        ("bash: 50x echo > f$i", "for i in $(seq 50); do echo $i > f$i; done", 10),
    ]
    for name, cmd, n in cases:
        for i in range(n):
            resp = timed(box, name, "tool.bash", {"command": cmd})
            if "error" in resp:
                if resp["error"].get("data", {}).get("type") == "confinement":
                    note("tool.bash refused (landlock/confinement): %r" % resp["error"])
                    return
                break
            r = resp["result"]
            if i == 0 and (r.get("exit_code") != 0 or r.get("timed_out")):
                note("%s: exit=%s timed_out=%s stderr=%r stdout=%r" % (
                    name, r.get("exit_code"), r.get("timed_out"), r.get("stderr")[:200], r.get("stdout")[:200]))
            if i == 0 and name.startswith("bash: sleep") and r.get("stdout") != "bg\n":
                note("sleep&echo stdout=%r" % r.get("stdout"))


def bench_posix(n):
    d = os.path.join(MNT, "posix_bench")
    for rep in range(n):
        os.makedirs(d, exist_ok=True)
        paths = [os.path.join(d, "f%03d.txt" % i) for i in range(200)]
        t = now()
        for p in paths:
            with open(p, "w") as f:
                f.write("small file content %s\n" % p)
        rec("posix: create+write+close x200", (now() - t) * 1000)
        t = now()
        for p in paths:
            os.stat(p)
        rec("posix: stat x200", (now() - t) * 1000)
        t = now()
        for p in paths:
            with open(p) as f:
                f.read()
        rec("posix: open+read+close x200", (now() - t) * 1000)
        t = now()
        names = os.listdir(d)
        rec("posix: listdir (200 entries)", (now() - t) * 1000)
        if len(names) != 200:
            note("listdir returned %d entries" % len(names))
        t = now()
        for p in paths:
            os.unlink(p)
        rec("posix: unlink x200", (now() - t) * 1000)
        os.rmdir(d)


def pct(xs, q):
    s = sorted(xs)
    k = max(0, min(len(s) - 1, int(round(q * (len(s) - 1)))))
    return s[k]


def report():
    print()
    print("%-42s %4s %9s %9s %9s %9s" % ("operation", "n", "min ms", "med ms", "p95 ms", "max ms"))
    print("-" * 87)
    for name, xs in results.items():
        if name.startswith("err:") or not xs:
            continue
        if name.endswith("mount gone after exit"):
            print("%-42s %4d   %d/%d gone" % (name, len(xs), int(sum(xs)), len(xs)))
            continue
        print("%-42s %4d %9.3f %9.3f %9.3f %9.3f" % (
            name, len(xs), min(xs), statistics.median(xs), pct(xs, 0.95), max(xs)))
    if notes:
        print("\nNotes:")
        for n in notes:
            print(" -", n)
    with open(os.path.join(BENCH, "results.json"), "w") as f:
        json.dump({"results": {k: v for k, v in results.items() if not k.startswith("err:")},
                   "notes": notes}, f, indent=1)


def main():
    if not os.path.exists(BIN):
        sys.exit("missing binary %s; run cargo build --release --offline" % BIN)
    make_proj()
    os.makedirs(MNT, exist_ok=True)
    unmount_if_needed()
    box = None
    try:
        bench_startup(min(REPS, 10))
        unmount_if_needed()
        box = Box()
        rec("startup: spawn -> ready line", box.ready_ms)
        time.sleep(0.2)  # let the background landlock ruleset build finish
        bench_rpc(box)
        bench_bash(box)
        bench_posix(5)
        resp_ms, exit_ms, gone = box.stop()
        rec("session.stop: send -> response", resp_ms)
        rec("session.stop: send -> process exit", exit_ms)
        results.setdefault("session.stop: mount gone after exit", []).append(1.0 if gone else 0.0)
        if not gone:
            note("mount still present after final session.stop (after heavy use)")
        if box.stderr_tail().strip():
            note("omegabox stderr: %s" % box.stderr_tail().strip()[:500])
    finally:
        if box is not None:
            box.kill()
        unmount_if_needed()
        if mounted():
            note("MOUNT STILL PRESENT at end")
    report()


if __name__ == "__main__":
    main()
