#!/usr/bin/env python3
"""End-to-end test for delbox.

Usage (from anywhere):  python3 tests_local/e2e.py
Requires: cargo build --release --offline already done, /dev/fuse + fusermount.
Scratch dirs live under tests_local/run/ (inside the workspace).
"""

import errno
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.dirname(HERE)
BIN = os.path.join(WS, "target", "release", "delbox")
RUN = os.path.join(HERE, "run")
PROJ = os.path.join(RUN, "project")
MNT = os.path.join(RUN, "mnt")

RESULTS = []


def check(name):
    def deco(fn):
        try:
            fn()
            RESULTS.append((name, True, ""))
            print(f"PASS {name}", flush=True)
        except Exception as e:  # noqa: BLE001
            RESULTS.append((name, False, repr(e)))
            print(f"FAIL {name}: {e!r}", flush=True)
            traceback.print_exc()
        return fn
    return deco


def expect(cond, msg="assertion failed"):
    if not cond:
        raise AssertionError(msg)


def expect_errno(code, fn, *a):
    try:
        fn(*a)
    except OSError as e:
        expect(e.errno == code, f"expected {errno.errorcode[code]}, got {errno.errorcode.get(e.errno, e.errno)}")
        return
    raise AssertionError(f"expected {errno.errorcode[code]}, call succeeded")


def tree_sha(root):
    h = hashlib.sha256()
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for n in sorted(fns + [d for d in dns if os.path.islink(os.path.join(dp, d))]):
            p = os.path.join(dp, n)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                h.update(b"L" + rel.encode() + b"\0" + os.readlink(p).encode() + b"\0")
            else:
                with open(p, "rb") as f:
                    h.update(b"F" + rel.encode() + b"\0" + hashlib.sha256(f.read()).digest())
        for d in dns:
            h.update(b"D" + os.path.relpath(os.path.join(dp, d), root).encode() + b"\0")
    return h.hexdigest()


def is_mounted(path):
    path = os.path.realpath(path)
    with open("/proc/self/mountinfo") as f:
        for line in f:
            parts = line.split(" ")
            if len(parts) > 4 and parts[4].replace("\\040", " ") == path:
                return True
    return False


def rd(path):
    with open(path, "rb") as f:
        return f.read()


def wr(path, data, mode="wb"):
    with open(path, mode) as f:
        f.write(data)


def cat(path):
    """Read via a fresh process."""
    r = subprocess.run(["cat", path], capture_output=True, timeout=10)
    return r.returncode, r.stdout


class Delbox:
    def __init__(self):
        self.stderr = open(os.path.join(RUN, "delbox.stderr"), "wb")
        self.p = subprocess.Popen(
            [BIN, "serve", "--project", PROJ, "--mount", MNT],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr,
        )
        self.q = queue.Queue()
        self.next_id = 1
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        for line in self.p.stdout:
            self.q.put(line)
        self.q.put(None)

    def read_line(self, timeout=30):
        line = self.q.get(timeout=timeout)
        if line is None:
            raise RuntimeError("delbox stdout closed")
        return json.loads(line)

    def call(self, method, params=None, timeout=60):
        rid = self.next_id
        self.next_id += 1
        req = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            req["params"] = params
        self.p.stdin.write((json.dumps(req) + "\n").encode())
        self.p.stdin.flush()
        while True:
            msg = self.read_line(timeout)
            if msg.get("id") == rid:
                return msg

    def ok(self, method, params=None, timeout=60):
        r = self.call(method, params, timeout)
        if "error" in r:
            raise AssertionError(f"{method} failed: {r['error']}")
        return r["result"]


def setup_dirs():
    if os.path.isdir(MNT) and is_mounted(MNT):
        subprocess.run(["fusermount", "-u", "-z", MNT], stderr=subprocess.DEVNULL)
    shutil.rmtree(RUN, ignore_errors=True)
    os.makedirs(os.path.join(PROJ, "sub"))
    os.makedirs(MNT)
    wr(os.path.join(PROJ, "a.txt"), b"alpha\n")
    wr(os.path.join(PROJ, "del.txt"), b"to be deleted\n")
    wr(os.path.join(PROJ, "sub", "b.txt"), b"beta\n")
    os.symlink("a.txt", os.path.join(PROJ, "link"))


def main():
    for req in ("/dev/fuse",):
        if not os.path.exists(req):
            print(f"SKIP: {req} missing; FUSE cannot be mounted here")
            return 2
    if not (shutil.which("fusermount") or shutil.which("fusermount3")):
        print("SKIP: fusermount not found; FUSE cannot be mounted here")
        return 2
    if not os.path.exists(BIN):
        print(f"missing binary {BIN}; run cargo build --release --offline")
        return 2

    setup_dirs()
    proj_sha0 = tree_sha(PROJ)
    d = Delbox()
    M = lambda *p: os.path.join(MNT, *p)  # noqa: E731

    try:
        @check("ready line")
        def _():
            ev = d.read_line(30)
            expect(ev.get("event") == "ready", ev)
            expect(ev.get("mountpoint") == MNT, ev)
            expect(ev.get("root_branch") == "main" and ev.get("root_ckpt") == "c0", ev)
            expect(is_mounted(MNT), "mount not in mountinfo")

        if not RESULTS[-1][1]:
            raise RuntimeError("delbox did not become ready")

        @check("ingested content visible")
        def _():
            expect(rd(M("a.txt")) == b"alpha\n")
            expect(rd(M("sub", "b.txt")) == b"beta\n")
            expect(os.readlink(M("link")) == "a.txt")

        # ---------------------------------------------------------------- POSIX
        @check("posix create/read/write")
        def _():
            wr(M("f1.txt"), b"hello world")
            expect(rd(M("f1.txt")) == b"hello world")
            with open(M("f1.txt"), "r+b") as f:
                f.seek(6)
                f.write(b"WORLD")
            expect(rd(M("f1.txt")) == b"hello WORLD")

        @check("posix sparse write zero-fill")
        def _():
            fd = os.open(M("sparse"), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                os.pwrite(fd, b"X", 10000)
            finally:
                os.close(fd)
            data = rd(M("sparse"))
            expect(len(data) == 10001, len(data))
            expect(data[:10000] == b"\0" * 10000 and data[10000:] == b"X")

        @check("posix O_EXCL -> EEXIST")
        def _():
            expect_errno(errno.EEXIST, os.open, M("f1.txt"), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)

        @check("posix O_APPEND")
        def _():
            wr(M("app"), b"abc")
            fd = os.open(M("app"), os.O_WRONLY | os.O_APPEND)
            try:
                os.lseek(fd, 0, os.SEEK_SET)
                os.write(fd, b"def")
                os.write(fd, b"ghi")
            finally:
                os.close(fd)
            expect(rd(M("app")) == b"abcdefghi", rd(M("app")))

        @check("posix truncate")
        def _():
            wr(M("tr"), b"abcdef")
            os.truncate(M("tr"), 2)
            expect(rd(M("tr")) == b"ab")
            os.truncate(M("tr"), 5)
            expect(rd(M("tr")) == b"ab\0\0\0")
            with open(M("tr"), "wb"):
                pass
            expect(rd(M("tr")) == b"")

        @check("posix rename atomic replace")
        def _():
            wr(M("rsrc"), b"new")
            wr(M("rdst"), b"old")
            os.rename(M("rsrc"), M("rdst"))
            expect(rd(M("rdst")) == b"new")
            expect(not os.path.exists(M("rsrc")))

        @check("posix rename dir into own subtree -> EINVAL")
        def _():
            os.makedirs(M("d1", "d2"))
            expect_errno(errno.EINVAL, os.rename, M("d1"), M("d1", "d2", "d3"))
            expect(os.path.isdir(M("d1", "d2")))

        @check("posix 256-byte name -> ENAMETOOLONG")
        def _():
            expect_errno(errno.ENAMETOOLONG, os.open, M("x" * 256), os.O_CREAT | os.O_WRONLY, 0o644)
            wr(M("y" * 255), b"ok")  # 255 is fine
            os.unlink(M("y" * 255))

        @check("posix unlink-while-open (incl. checkpoint create+restore)")
        def _():
            fd = os.open(M("ghost"), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                os.write(fd, b"persist")
                os.unlink(M("ghost"))
                expect(not os.path.exists(M("ghost")))
                expect(os.pread(fd, 100, 0) == b"persist")
                ck = d.ok("checkpoint.create", {})["ckpt_id"]
                expect(os.pread(fd, 100, 0) == b"persist")
                d.ok("checkpoint.restore", {"ckpt_id": ck})
                expect(os.pread(fd, 100, 0) == b"persist", "after restore")
                os.pwrite(fd, b"P", 0)
                expect(os.pread(fd, 100, 0) == b"Persist")
                expect(not os.path.exists(M("ghost")))
            finally:
                os.close(fd)

        @check("posix symlink/readlink")
        def _():
            os.symlink("f1.txt", M("ln2"))
            expect(os.readlink(M("ln2")) == "f1.txt")
            expect(rd(M("ln2")) == b"hello WORLD")
            expect(os.path.islink(M("ln2")))

        @check("posix readdir 2500 entries")
        def _():
            os.mkdir(M("big"))
            names = {f"e{i:05d}" for i in range(2500)}
            for n in names:
                wr(M("big", n), b"")
            got = os.listdir(M("big"))
            expect(len(got) == 2500, len(got))
            expect(set(got) == names)
            r = subprocess.run(["ls", "-1", M("big")], capture_output=True, timeout=30)
            expect(len(r.stdout.split()) == 2500)

        @check("posix rmdir non-empty -> ENOTEMPTY")
        def _():
            expect_errno(errno.ENOTEMPTY, os.rmdir, M("d1"))
            os.rmdir(M("d1", "d2"))
            os.rmdir(M("d1"))
            expect(not os.path.exists(M("d1")))

        @check("posix 16 threads concurrent writes")
        def _():
            os.mkdir(M("conc"))
            errs = []

            def worker(i):
                try:
                    pat = bytes([65 + i]) * 4096
                    with open(M("conc", f"t{i}"), "wb") as f:
                        for _ in range(64):
                            f.write(pat)
                except Exception as e:  # noqa: BLE001
                    errs.append(e)

            ts = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            expect(not errs, errs)
            for i in range(16):
                expect(rd(M("conc", f"t{i}")) == bytes([65 + i]) * 4096 * 64, f"t{i}")

        # ----------------------------------------------------- branches / ckpts
        def see(rel, want):
            """Check content from test proc, fresh `cat`, and session.exec."""
            p = M(rel)
            if want is None:
                expect(not os.path.lexists(p), f"{rel} should not exist")
                rc, _ = cat(p)
                expect(rc != 0, f"cat {rel} should fail")
                r = d.ok("session.exec", {"argv": ["cat", rel]})
                expect(r["exit_code"] != 0, f"exec cat {rel} should fail")
            else:
                expect(rd(p) == want, f"{rel}: {rd(p)!r} != {want!r}")
                rc, out = cat(p)
                expect(rc == 0 and out == want, f"cat {rel}: {out!r}")
                r = d.ok("session.exec", {"argv": ["cat", rel]})
                expect(r["exit_code"] == 0 and r["stdout"] == want.decode(), f"exec cat {rel}: {r}")

        ck = {}

        @check("checkpoint/branch/switch/restore coherence")
        def _():
            wr(M("coh.txt"), b"v1")
            ck["v1"] = d.ok("checkpoint.create", {"ckpt_id": "cv1"})["ckpt_id"]
            expect(ck["v1"] == "cv1")
            wr(M("coh.txt"), b"version-2")
            ck["v2"] = d.ok("checkpoint.create", {})["ckpt_id"]
            see("coh.txt", b"version-2")

            d.ok("branch.create", {"name": "feat"})
            r = d.ok("branch.switch", {"name": "feat"})
            expect(r["active_branch"] == "feat", r)
            see("coh.txt", b"version-2")
            wr(M("coh.txt"), b"feat")
            wr(M("only_feat.txt"), b"F")
            os.unlink(M("sub", "b.txt"))
            see("coh.txt", b"feat")
            see("sub/b.txt", None)

            d.ok("branch.switch", {"name": "main"})
            see("coh.txt", b"version-2")
            see("only_feat.txt", None)
            see("sub/b.txt", b"beta\n")

            d.ok("branch.switch", {"name": "feat"})
            see("coh.txt", b"feat")
            see("only_feat.txt", b"F")
            see("sub/b.txt", None)

            d.ok("branch.switch", {"name": "main"})
            d.ok("checkpoint.restore", {"ckpt_id": ck["v1"]})
            see("coh.txt", b"v1")
            d.ok("checkpoint.restore", {"ckpt_id": ck["v2"]})
            see("coh.txt", b"version-2")
            # restore c0 -> all session files vanish
            d.ok("checkpoint.restore", {"ckpt_id": "c0"})
            see("coh.txt", None)
            see("f1.txt", None)
            see("a.txt", b"alpha\n")
            d.ok("checkpoint.restore", {"ckpt_id": ck["v2"]})
            see("coh.txt", b"version-2")

            st = d.ok("session.status")
            expect(st["active_branch"] == "main", st)
            expect("feat" in st["branches"] and "cv1" in st["checkpoints"], st)

        @check("branch.create from_ckpt + diff.list on branch")
        def _():
            d.ok("branch.create", {"name": "old", "from_ckpt": "c0"})
            dl = d.ok("diff.list", {"branch": "old"})
            expect(dl == {"added": [], "modified": [], "deleted": []}, dl)
            dl = d.ok("diff.list", {"branch": "feat"})
            expect("only_feat.txt" in dl["added"] and "coh.txt" in dl["added"], dl)
            expect(dl["deleted"] == ["sub/b.txt"], dl)
            expect(dl["added"] == sorted(dl["added"]), dl)

        @check("project unchanged before commit")
        def _():
            expect(tree_sha(PROJ) == proj_sha0)

        @check("abort reset_all resets and drops branches")
        def _():
            r = d.ok("changes.abort", {"reset_all": True})
            expect(r.get("aborted") is True, r)
            st = d.ok("session.status")
            expect(st["branches"] == ["main"], st)
            expect(st["active_branch"] == "main", st)
            expect(st["dirty"] is False, st)
            expect("cv1" not in st["checkpoints"], st)
            see("coh.txt", None)
            see("sub/b.txt", b"beta\n")
            r = d.call("branch.switch", {"name": "feat"})
            expect("error" in r, r)
            dl = d.ok("diff.list", {})
            expect(dl == {"added": [], "modified": [], "deleted": []}, dl)

        @check("abort single branch")
        def _():
            d.ok("branch.create", {"name": "tmp"})
            d.ok("branch.switch", {"name": "tmp"})
            wr(M("tmpfile"), b"t")
            r = d.ok("changes.abort", {"branch": "tmp"})
            expect(r["reclaimed_branches"] == ["tmp"], r)
            st = d.ok("session.status")
            expect(st["active_branch"] == "main" and "tmp" not in st["branches"], st)
            see("tmpfile", None)

        # ------------------------------------------------------- diff / commit
        @check("diff.list correctness")
        def _():
            wr(M("a.txt"), b"alpha modified\n")
            wr(M("new.txt"), b"new\n")
            os.unlink(M("del.txt"))
            wr(M("sub", "c.txt"), b"c\n")
            os.mkdir(M("emptydir"))
            os.unlink(M("link"))
            os.symlink("sub/b.txt", M("link"))
            dl = d.ok("diff.list", {})
            expect(dl["added"] == ["new.txt", "sub/c.txt"], dl)
            expect(dl["modified"] == ["a.txt", "link"], dl)
            expect(dl["deleted"] == ["del.txt"], dl)
            dl2 = d.ok("diff.list", {"against": "c0", "branch": "main"})
            expect(dl2 == dl, dl2)
            expect(tree_sha(PROJ) == proj_sha0, "project changed before commit")

        @check("changes.commit applies")
        def _():
            r = d.ok("changes.commit", {})
            expect(r["committed"] is True, r)
            expect(r["added"] == ["new.txt", "sub/c.txt"], r)
            expect(r["modified"] == ["a.txt", "link"], r)
            expect(r["deleted"] == ["del.txt"], r)
            expect(r.get("new_root_ckpt"), r)
            expect(rd(os.path.join(PROJ, "a.txt")) == b"alpha modified\n")
            expect(rd(os.path.join(PROJ, "new.txt")) == b"new\n")
            expect(rd(os.path.join(PROJ, "sub", "c.txt")) == b"c\n")
            expect(not os.path.exists(os.path.join(PROJ, "del.txt")))
            expect(os.readlink(os.path.join(PROJ, "link")) == "sub/b.txt")
            expect(os.path.isdir(os.path.join(PROJ, "emptydir")))
            st = d.ok("session.status")
            expect(st["dirty"] is False, st)

        @check("external modification -> project-conflict, project untouched")
        def _():
            wr(M("a.txt"), b"sandbox edit\n")
            wr(M("another.txt"), b"x\n")
            wr(os.path.join(PROJ, "a.txt"), b"external edit\n")
            sha = tree_sha(PROJ)
            r = d.call("changes.commit", {})
            expect("error" in r, r)
            e = r["error"]
            expect("project-conflict" in e["message"], e)
            expect(e.get("data", {}).get("type") == "project-conflict", e)
            expect("a.txt" in e["data"]["paths"], e)
            expect(tree_sha(PROJ) == sha, "project modified by failed commit")
            expect(not os.path.exists(os.path.join(PROJ, "another.txt")))
            d.ok("changes.abort", {"reset_all": True})

        # ------------------------------------------------------------- exec
        @check("exec echo")
        def _():
            r = d.ok("session.exec", {"argv": ["echo", "hi"]})
            expect(r == {"exit_code": 0, "stdout": "hi\n", "stderr": "", "timed_out": False}, r)
            r = d.ok("session.exec", {"argv": ["sh", "-c", "echo err >&2; exit 3"]})
            expect(r["exit_code"] == 3 and r["stderr"] == "err\n", r)

        @check("exec cwd")
        def _():
            r = d.ok("session.exec", {"argv": ["sh", "-c", "pwd -P"]})
            expect(r["stdout"].strip() == os.path.realpath(MNT), r)
            r = d.ok("session.exec", {"argv": ["sh", "-c", "pwd -P; cat b.txt"], "cwd": "sub"})
            expect(r["stdout"] == os.path.realpath(M("sub")) + "\nbeta\n", r)
            r = d.ok("session.exec", {"argv": ["cat", "b.txt"], "cwd": M("sub")})
            expect(r["stdout"] == "beta\n", r)
            r = d.call("session.exec", {"argv": ["true"], "cwd": "/"})
            expect("error" in r, r)

        @check("exec cannot write into project (Landlock)")
        def _():
            sha = tree_sha(PROJ)
            r = d.ok("session.exec", {"argv": ["sh", "-c", f"echo x > '{PROJ}/f'"]})
            expect(r["exit_code"] != 0, r)
            r = d.ok("session.exec", {"argv": ["sh", "-c", f"echo x > '{PROJ}/a.txt'"]})
            expect(r["exit_code"] != 0, r)
            r = d.ok("session.exec", {"argv": ["sh", "-c", f"rm -f '{PROJ}/new.txt'"]})
            expect(r["exit_code"] != 0, r)
            r = d.ok("session.exec", {"argv": ["sh", "-c", f"mkdir '{PROJ}/sub/zz'"]})
            expect(r["exit_code"] != 0, r)
            expect(not os.path.exists(os.path.join(PROJ, "f")))
            expect(tree_sha(PROJ) == sha, "project changed by exec")

        @check("exec can write into mount")
        def _():
            r = d.ok("session.exec", {"argv": ["sh", "-c", f"echo y > '{MNT}/exec_out.txt' && echo z > rel_out.txt"]})
            expect(r["exit_code"] == 0, r)
            expect(rd(M("exec_out.txt")) == b"y\n")
            expect(rd(M("rel_out.txt")) == b"z\n")
            r = d.ok("session.exec", {"argv": ["sh", "-c", "echo ok > /dev/null && echo fine"]})
            expect(r["stdout"] == "fine\n", r)

        @check("exec timeout kills whole group")
        def _():
            t0 = time.monotonic()
            r = d.ok("session.exec", {"argv": ["sh", "-c", "sleep 31.7 & sleep 37.3; echo never"], "timeout_ms": 1000})
            el = time.monotonic() - t0
            expect(r["timed_out"] is True, r)
            expect(el < 6, f"took {el:.1f}s")
            time.sleep(0.5)
            survivors = []
            for pid in os.listdir("/proc"):
                if not pid.isdigit():
                    continue
                try:
                    with open(f"/proc/{pid}/cmdline", "rb") as f:
                        cl = f.read().replace(b"\0", b" ")
                    with open(f"/proc/{pid}/stat") as f:
                        state = f.read().rsplit(")", 1)[1].split()[0]
                except OSError:
                    continue
                if (b"sleep 31.7" in cl or b"sleep 37.3" in cl) and state != "Z":
                    survivors.append((pid, cl))
            expect(not survivors, survivors)
            pg = subprocess.run(["pgrep", "-f", "sleep 3[17]\\.[37]"], capture_output=True, text=True)
            expect(pg.stdout.strip() == "", f"pgrep: {pg.stdout}")
            # background child of a quickly-exiting parent is also killed
            r = d.ok("session.exec", {"argv": ["sh", "-c", "sleep 31.7 >/dev/null 2>&1 & echo bg"], "timeout_ms": 5000})
            expect(r["timed_out"] is False and r["stdout"] == "bg\n", r)
            time.sleep(0.5)
            pg = subprocess.run(["pgrep", "-f", "sleep 31\\.7"], capture_output=True, text=True)
            expect(pg.stdout.strip() == "", f"pgrep: {pg.stdout}")

        @check("project sha unchanged by sandbox activity")
        def _():
            # project was externally edited above; compare to that state
            expect(rd(os.path.join(PROJ, "a.txt")) == b"external edit\n")
            expect(not os.path.exists(os.path.join(PROJ, "exec_out.txt")))

        # ------------------------------------------------------------- stop
        @check("session.stop unmounts and exits 0")
        def _():
            r = d.ok("session.stop")
            expect(r == {"stopped": True}, r)
            rc = d.p.wait(timeout=15)
            expect(rc == 0, f"exit code {rc}")
            expect(not is_mounted(MNT), "still mounted")
    finally:
        if d.p.poll() is None:
            d.p.kill()
            d.p.wait()
        if is_mounted(MNT):
            subprocess.run(["fusermount", "-u", "-z", MNT], stderr=subprocess.DEVNULL)

    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    for n, _, e in failed:
        print(f"  FAILED: {n}: {e}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
