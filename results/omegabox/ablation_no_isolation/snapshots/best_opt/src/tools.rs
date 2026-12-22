//! Pi-style coding tools (read / write / edit / bash) over the in-memory tree.

use crate::vfs::{errstr, Ino, Kind, State, ROOT};
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::ffi::{CString, OsStr};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

fn uidgid() -> (u32, u32) {
    unsafe { (libc::getuid(), libc::getgid()) }
}

impl State {
    fn strip_mount<'a>(&self, p: &'a Path) -> Option<&'a Path> {
        p.strip_prefix(&self.mount).or_else(|_| p.strip_prefix(&self.mount_arg)).ok()
    }

    fn rel_components(&self, path: &str) -> Result<Vec<Vec<u8>>, String> {
        let p = Path::new(path);
        let rel = if p.is_absolute() {
            self.strip_mount(p).ok_or_else(|| format!("path escapes mount: {path}"))?
        } else {
            p
        };
        let mut out = Vec::new();
        for c in rel.components() {
            match c {
                Component::Normal(s) => out.push(s.as_bytes().to_vec()),
                Component::CurDir => {}
                Component::ParentDir => return Err(format!("path traversal ('..') not allowed: {path}")),
                _ => return Err(format!("invalid path: {path}")),
            }
        }
        Ok(out)
    }

    fn link_components(&self, t: &[u8]) -> Result<(bool, Vec<Vec<u8>>), String> {
        let p = Path::new(OsStr::from_bytes(t));
        let (abs, rel) = if p.is_absolute() {
            (true, self.strip_mount(p).ok_or_else(|| "symlink escapes mount".to_string())?)
        } else {
            (false, p)
        };
        let mut out = Vec::new();
        for c in rel.components() {
            match c {
                Component::Normal(s) => out.push(s.as_bytes().to_vec()),
                Component::ParentDir => out.push(b"..".to_vec()),
                _ => {}
            }
        }
        Ok((abs, out))
    }

    /// Resolve a tool path confined to the mount. Returns (parent dir, final name, existing inode).
    pub fn resolve(&mut self, path: &str, follow_last: bool, create: bool) -> Result<(Ino, Vec<u8>, Option<Ino>), String> {
        let mut q: VecDeque<Vec<u8>> = self.rel_components(path)?.into();
        let mut stack: Vec<Ino> = vec![ROOT];
        let mut hops = 0;
        while let Some(name) = q.pop_front() {
            if name == b".." {
                if stack.len() <= 1 {
                    return Err(format!("symlink escapes mount: {path}"));
                }
                stack.pop();
                continue;
            }
            let dir = *stack.last().unwrap();
            let last = q.is_empty();
            match self.child(dir, &name).map_err(errstr)? {
                Some(ino) => {
                    let node = self.node(ino).map_err(errstr)?;
                    match &node.kind {
                        Kind::Link(t) if !last || follow_last => {
                            hops += 1;
                            if hops > 40 {
                                return Err(format!("too many levels of symbolic links: {path}"));
                            }
                            let t = t.clone();
                            let (abs, comps) = self.link_components(&t)?;
                            if abs {
                                stack.truncate(1);
                            }
                            for c in comps.into_iter().rev() {
                                q.push_front(c);
                            }
                        }
                        Kind::Dir(_) if !last => stack.push(ino),
                        _ if last => return Ok((dir, name, Some(ino))),
                        _ => return Err(format!("not a directory: {path}")),
                    }
                }
                None => {
                    if last {
                        return Ok((dir, name, None));
                    }
                    if !create {
                        return Err(format!("no such file or directory: {path}"));
                    }
                    let (u, g) = uidgid();
                    let ino = self
                        .mknode(dir, &name, Kind::Dir(Arc::new(Default::default())), 0o755, u, g)
                        .map_err(errstr)?;
                    stack.push(ino);
                }
            }
        }
        let d = *stack.last().unwrap();
        let parent = if stack.len() >= 2 { stack[stack.len() - 2] } else { ROOT };
        Ok((parent, Vec::new(), Some(d)))
    }

    fn file_bytes(&mut self, path: &str) -> Result<(Ino, Arc<Vec<u8>>), String> {
        let (_, _, ino) = self.resolve(path, true, false)?;
        let ino = ino.ok_or_else(|| format!("no such file or directory: {path}"))?;
        match &self.node(ino).map_err(errstr)?.kind {
            Kind::File(d) => Ok((ino, d.clone())),
            Kind::Dir(_) => Err(format!("is a directory: {path}")),
            Kind::Link(_) => Err(format!("not a regular file: {path}")),
        }
    }

    pub fn tool_read(&mut self, path: &str, offset: usize, limit: usize) -> Result<Value, String> {
        let (_, d) = self.file_bytes(path)?;
        let text = String::from_utf8_lossy(&d);
        let lines: Vec<&str> = text.split_inclusive('\n').collect();
        let total = lines.len();
        let start = offset.max(1) - 1;
        let start = start.min(total);
        let end = start.saturating_add(limit).min(total);
        let content = lines[start..end].concat();
        Ok(json!({"content": content, "total_lines": total, "truncated": end < total}))
    }

    pub fn tool_write(&mut self, path: &str, content: &str) -> Result<Value, String> {
        let (parent, name, ino) = self.resolve(path, true, true)?;
        let bytes = content.as_bytes().to_vec();
        let n = bytes.len();
        match ino {
            Some(i) => self.set_content(i, bytes).map_err(|e| format!("{}: {path}", errstr(e)))?,
            None => {
                let (u, g) = uidgid();
                self.mknode(parent, &name, Kind::File(Arc::new(bytes)), 0o644, u, g)
                    .map_err(|e| format!("{}: {path}", errstr(e)))?;
            }
        }
        Ok(json!({"bytes_written": n, "path": path}))
    }

    pub fn tool_edit(&mut self, path: &str, old: &str, new: &str, all: bool) -> Result<Value, String> {
        if old.is_empty() {
            return Err("old_text must not be empty".into());
        }
        let (ino, d) = self.file_bytes(path)?;
        let text = std::str::from_utf8(&d).map_err(|_| format!("file is not valid UTF-8: {path}"))?;
        let count = text.matches(old).count();
        if count == 0 {
            return Err(format!("old_text not found in {path}"));
        }
        if !all && count != 1 {
            return Err(format!("old_text is not unique in {path}: found {count} matches (non-unique)"));
        }
        let out = if all { text.replace(old, new) } else { text.replacen(old, new, 1) };
        drop(d);
        self.set_content(ino, out.into_bytes()).map_err(errstr)?;
        let replacements = if all { count } else { 1 };
        Ok(json!({"replacements": replacements, "path": path}))
    }

    /// Validate a bash cwd inside the mount and return its host path.
    pub fn bash_cwd(&mut self, cwd: Option<&str>) -> Result<PathBuf, String> {
        let Some(c) = cwd else { return Ok(self.mount.clone()) };
        let comps = self.rel_components(c)?;
        let (_, _, ino) = self.resolve(c, true, false)?;
        let ino = ino.ok_or_else(|| format!("no such directory: {c}"))?;
        if !self.node(ino).map_err(errstr)?.is_dir() {
            return Err(format!("not a directory: {c}"));
        }
        let mut p = self.mount.clone();
        for x in comps {
            p.push(OsStr::from_bytes(&x));
        }
        Ok(p)
    }
}

// ------------------------------------------------------------------ bash

// FFI structs: fields are only read by the kernel.
#[allow(dead_code)]
#[repr(C)]
struct RulesetAttr {
    handled_access_fs: u64,
}

#[allow(dead_code)]
#[repr(C, packed)]
struct PathBeneath {
    allowed_access: u64,
    parent_fd: i32,
}

const SYS_LL_CREATE: libc::c_long = 444;
const SYS_LL_ADD: libc::c_long = 445;
const SYS_LL_RESTRICT: libc::c_long = 446;

/// Build a Landlock ruleset that only permits filesystem writes beneath `paths`.
fn landlock_ruleset(paths: &[&Path]) -> Option<i32> {
    unsafe {
        let abi = libc::syscall(SYS_LL_CREATE, std::ptr::null::<RulesetAttr>(), 0usize, 1u32);
        if abi < 1 {
            return None;
        }
        let mut handled: u64 = (1 << 1) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8)
            | (1 << 9) | (1 << 10) | (1 << 11) | (1 << 12);
        if abi >= 2 {
            handled |= 1 << 13;
        }
        if abi >= 3 {
            handled |= 1 << 14;
        }
        let attr = RulesetAttr { handled_access_fs: handled };
        let fd = libc::syscall(SYS_LL_CREATE, &attr as *const RulesetAttr, std::mem::size_of::<RulesetAttr>(), 0u32);
        if fd < 0 {
            return None;
        }
        let fd = fd as i32;
        for p in paths {
            let Ok(c) = CString::new(p.as_os_str().as_bytes()) else { continue };
            let pfd = libc::open(c.as_ptr(), libc::O_PATH | libc::O_CLOEXEC);
            if pfd < 0 {
                continue;
            }
            let pb = PathBeneath { allowed_access: handled, parent_fd: pfd };
            libc::syscall(SYS_LL_ADD, fd, 1u32, &pb as *const PathBeneath, 0u32);
            libc::close(pfd);
        }
        Some(fd)
    }
}

/// Fallback confinement when Landlock is unavailable: a private mount namespace with
/// `<project>` bind-remounted read-only. Runs in the forked child (async-signal-safe only).
unsafe fn ns_readonly(project: &CString, uid_map: &[u8], gid_map: &[u8]) -> bool {
    if libc::unshare(libc::CLONE_NEWNS) != 0 {
        if libc::unshare(libc::CLONE_NEWUSER | libc::CLONE_NEWNS) != 0 {
            return false;
        }
        let files: [(&[u8], &[u8]); 3] = [
            (&b"/proc/self/setgroups\0"[..], &b"deny"[..]),
            (&b"/proc/self/uid_map\0"[..], uid_map),
            (&b"/proc/self/gid_map\0"[..], gid_map),
        ];
        for (f, d) in files {
            let fd = libc::open(f.as_ptr() as *const libc::c_char, libc::O_WRONLY | libc::O_CLOEXEC);
            if fd >= 0 {
                libc::write(fd, d.as_ptr() as *const libc::c_void, d.len());
                libc::close(fd);
            }
        }
    }
    let none = std::ptr::null::<libc::c_char>();
    let root = b"/\0".as_ptr() as *const libc::c_char;
    if libc::mount(none, root, none, libc::MS_REC | libc::MS_PRIVATE, std::ptr::null()) != 0 {
        return false;
    }
    let p = project.as_ptr();
    if libc::mount(p, p, none, libc::MS_BIND | libc::MS_REC, std::ptr::null()) != 0 {
        return false;
    }
    libc::mount(none, p, none, libc::MS_REMOUNT | libc::MS_BIND | libc::MS_RDONLY, std::ptr::null()) == 0
}

fn child_exited(pid: i32) -> bool {
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        let r = libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        );
        r == 0 && info.si_pid() != 0
    }
}

/// Kill and reap any descendants re-parented to us (we are a child subreaper).
pub fn kill_orphans() {
    for _ in 0..8 {
        let mut pids: Vec<i32> = Vec::new();
        if let Ok(rd) = std::fs::read_dir("/proc/self/task") {
            for e in rd.flatten() {
                let Ok(s) = std::fs::read_to_string(e.path().join("children")) else { continue };
                pids.extend(s.split_whitespace().filter_map(|x| x.parse::<i32>().ok()));
            }
        }
        if pids.is_empty() {
            break;
        }
        for pid in pids {
            unsafe {
                libc::kill(pid, libc::SIGKILL);
                libc::waitpid(pid, std::ptr::null_mut(), 0);
            }
        }
    }
}

/// The ruleset (an O_CLOEXEC fd) is immutable once built, so it is created once and reused.
static RULESET: OnceLock<i32> = OnceLock::new();

static BASH: OnceLock<PathBuf> = OnceLock::new();

/// After the process group is killed, how long to wait for pipe EOF from escaped holders.
const DRAIN_MS: u64 = 50;

const SYS_PIDFD_OPEN: libc::c_long = 434;

pub fn run_bash(mount: &Path, project: &Path, cwd: &Path, command: &str, timeout_ms: u64) -> Value {
    let rsfd = *RULESET.get_or_init(|| landlock_ruleset(&[mount, Path::new("/dev")]).unwrap_or(-1));
    // Pre-built for the namespace fallback (no allocation allowed after fork).
    let proj_c = CString::new(project.as_os_str().as_bytes()).ok();
    let (uid, gid) = uidgid();
    let uid_map = format!("{uid} {uid} 1\n").into_bytes();
    let gid_map = format!("{gid} {gid} 1\n").into_bytes();
    // Resolve bash once so each spawn is a single execve instead of a PATH walk.
    let bash = BASH.get_or_init(|| {
        ["/bin/bash", "/usr/bin/bash", "/usr/local/bin/bash"]
            .iter()
            .map(PathBuf::from)
            .find(|p| p.is_file())
            .unwrap_or_else(|| PathBuf::from("bash"))
    });
    let mut cmd = Command::new(bash);
    cmd.arg0("bash")
        .arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(io::Error::last_os_error());
            }
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::pthread_sigmask(libc::SIG_SETMASK, &set, std::ptr::null_mut());
            libc::signal(libc::SIGPIPE, libc::SIG_DFL);
            libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL, 0, 0, 0);
            if rsfd < 0 {
                if let Some(p) = proj_c.as_ref() {
                    ns_readonly(p, &uid_map, &gid_map);
                }
            }
            if rsfd >= 0 {
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::syscall(SYS_LL_RESTRICT, rsfd, 0u32) != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return json!({"exit_code": 127, "stdout": "", "stderr": format!("failed to spawn bash: {e}"), "timed_out": false})
        }
    };
    let pid = child.id() as i32;
    // pidfd becomes readable the moment bash exits (no sleep-polling); -1 if unsupported.
    let pidfd = unsafe { libc::syscall(SYS_PIDFD_OPEN, pid, 0u32) } as i32;
    let fds = [
        child.stdout.as_ref().map(|s| s.as_raw_fd()).unwrap_or(-1),
        child.stderr.as_ref().map(|s| s.as_raw_fd()).unwrap_or(-1),
    ];
    let mut bufs: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
    let mut open = [fds[0] >= 0, fds[1] >= 0];
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut exited = false;
    let mut timed_out = false;
    let mut drain_until: Option<Instant> = None;
    let mut buf = vec![0u8; 65536];
    loop {
        if !exited && child_exited(pid) {
            exited = true;
            unsafe { libc::kill(-pid, libc::SIGKILL) };
            drain_until = Some(Instant::now() + Duration::from_millis(DRAIN_MS));
        }
        let now = Instant::now();
        if !exited && now >= deadline {
            timed_out = true;
            exited = true;
            unsafe { libc::kill(-pid, libc::SIGKILL) };
            drain_until = Some(now + Duration::from_millis(DRAIN_MS));
        }
        if exited && !open[0] && !open[1] {
            break;
        }
        if let Some(d) = drain_until {
            if now >= d {
                break;
            }
        }
        let mut pfds: Vec<libc::pollfd> = (0..2)
            .filter(|&i| open[i])
            .map(|i| libc::pollfd { fd: fds[i], events: libc::POLLIN, revents: 0 })
            .collect();
        if !exited && pidfd >= 0 {
            pfds.push(libc::pollfd { fd: pidfd, events: libc::POLLIN, revents: 0 });
        }
        if pfds.is_empty() {
            std::thread::sleep(Duration::from_millis(1));
            continue;
        }
        let limit = drain_until.unwrap_or(deadline);
        let mut wait_ms = (limit.saturating_duration_since(now).as_millis() + 1).min(i32::MAX as u128) as i32;
        if pidfd < 0 && !exited {
            wait_ms = wait_ms.min(10);
        }
        let r = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, wait_ms) };
        if r <= 0 {
            continue;
        }
        for pf in &pfds {
            if pf.revents == 0 || pf.fd == pidfd {
                continue;
            }
            let i = if pf.fd == fds[0] { 0 } else { 1 };
            let n = unsafe { libc::read(pf.fd, buf.as_mut_ptr() as *mut libc::c_void, buf.len()) };
            if n > 0 {
                bufs[i].extend_from_slice(&buf[..n as usize]);
            } else if n == 0 {
                open[i] = false;
            } else {
                let e = io::Error::last_os_error().raw_os_error().unwrap_or(0);
                if e != libc::EINTR && e != libc::EAGAIN {
                    open[i] = false;
                }
            }
        }
    }
    unsafe { libc::kill(-pid, libc::SIGKILL) };
    if pidfd >= 0 {
        unsafe { libc::close(pidfd) };
    }
    let status = child.wait();
    drop(child);
    kill_orphans();
    let code = match status {
        Ok(s) => s.code().unwrap_or_else(|| 128 + s.signal().unwrap_or(0)),
        Err(_) => -1,
    };
    json!({
        "exit_code": code,
        "stdout": String::from_utf8_lossy(&bufs[0]),
        "stderr": String::from_utf8_lossy(&bufs[1]),
        "timed_out": timed_out,
    })
}
