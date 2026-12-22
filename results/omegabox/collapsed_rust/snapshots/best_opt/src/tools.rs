//! Pi-style coding tools: read / write / edit operate directly on the in-memory
//! tree (confined to the mount); bash runs in its own session + Landlock domain.

use std::ffi::CString;
use std::os::unix::io::AsRawFd;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::fs::{errno_str, Kind, Resolved, State};
use crate::{RpcErr, RpcResult};

fn escape_err(msg: String) -> RpcErr {
    let ty = if msg.contains("escapes") { "path-escape" } else { "path-error" };
    RpcErr::with(msg, json!({"type": ty}))
}

fn str_param<'a>(p: &'a Value, k: &str) -> Result<&'a str, RpcErr> {
    p.get(k).and_then(|v| v.as_str()).ok_or_else(|| RpcErr::invalid(format!("missing string param '{k}'")))
}

pub fn read(st: &mut State, p: &Value) -> RpcResult {
    let path = str_param(p, "path")?;
    let offset = p.get("offset").and_then(|v| v.as_u64()).unwrap_or(1).max(1) as usize;
    let limit = p.get("limit").and_then(|v| v.as_u64()).unwrap_or(2000) as usize;
    let ino = match st.resolve(path, false, true).map_err(escape_err)? {
        Resolved::Found(i, _) => i,
        Resolved::Missing(..) => return Err(RpcErr::new(format!("no such file: {path}"))),
    };
    let data = match &st.node(ino).map_err(|e| RpcErr::new(errno_str(e)))?.kind {
        Kind::File(d) => d.clone(),
        Kind::Dir(_) => return Err(RpcErr::new(format!("is a directory: {path}"))),
        Kind::Link(_) => return Err(RpcErr::new(format!("unresolvable symlink: {path}"))),
    };
    let text = String::from_utf8_lossy(&data);
    let lines: Vec<&str> = text.split_inclusive('\n').collect();
    let total = lines.len();
    let start = (offset - 1).min(total);
    let end = start.saturating_add(limit).min(total);
    let content: String = lines[start..end].concat();
    Ok(json!({"content": content, "total_lines": total, "truncated": end < total}))
}

fn write_bytes(st: &mut State, path: &str, data: Vec<u8>) -> Result<(), RpcErr> {
    let r = match st.resolve(path, true, true).map_err(escape_err)? {
        Resolved::Found(ino, _) => st.set_content(ino, data),
        Resolved::Missing(parent, name) => {
            let (uid, gid) = (st.uid, st.gid);
            let len = data.len() as u64;
            st.ram_check(len)
                .and_then(|_| st.new_child(parent, &name, Kind::File(Arc::new(data)), 0o644, uid, gid))
                .map(|_| ())
        }
    };
    r.map_err(|e| RpcErr::new(format!("write failed ({}): {path}", errno_str(e))))
}

pub fn write(st: &mut State, p: &Value) -> RpcResult {
    let path = str_param(p, "path")?;
    let content = str_param(p, "content")?;
    write_bytes(st, path, content.as_bytes().to_vec())?;
    Ok(json!({"bytes_written": content.len(), "path": path}))
}

pub fn edit(st: &mut State, p: &Value) -> RpcResult {
    let path = str_param(p, "path")?;
    let old = str_param(p, "old_text")?;
    let new = str_param(p, "new_text")?;
    let all = p.get("replace_all").and_then(|v| v.as_bool()).unwrap_or(false);
    let ino = match st.resolve(path, false, true).map_err(escape_err)? {
        Resolved::Found(i, _) => i,
        Resolved::Missing(..) => return Err(RpcErr::new(format!("no such file: {path}"))),
    };
    let data = match &st.node(ino).map_err(|e| RpcErr::new(errno_str(e)))?.kind {
        Kind::File(d) => d.clone(),
        _ => return Err(RpcErr::new(format!("not a regular file: {path}"))),
    };
    let text = std::str::from_utf8(&data).map_err(|_| RpcErr::new(format!("file is not valid UTF-8: {path}")))?;
    if old.is_empty() {
        return Err(RpcErr::with("old_text must be non-empty", json!({"type": "invalid-old-text"})));
    }
    let count = text.matches(old).count();
    if count == 0 {
        return Err(RpcErr::with(
            format!("old_text not found in {path} (0 matches)"),
            json!({"type": "not-found", "matches": 0}),
        ));
    }
    if !all && count != 1 {
        return Err(RpcErr::with(
            format!("old_text is non-unique in {path} ({count} matches); must match exactly once"),
            json!({"type": "non-unique", "matches": count}),
        ));
    }
    let out = if all { text.replace(old, new) } else { text.replacen(old, new, 1) };
    st.set_content(ino, out.into_bytes())
        .map_err(|e| RpcErr::new(format!("edit failed ({}): {path}", errno_str(e))))?;
    Ok(json!({"replacements": if all { count } else { 1 }, "path": path}))
}

// ---------------------------------------------------------------------------
// bash
// ---------------------------------------------------------------------------

const SYS_LANDLOCK_CREATE_RULESET: libc::c_long = 444;
const SYS_LANDLOCK_ADD_RULE: libc::c_long = 445;
const SYS_LANDLOCK_RESTRICT_SELF: libc::c_long = 446;
const LL_WRITE_FILE: u64 = 1 << 1;
const LL_REMOVE_DIR: u64 = 1 << 4;
const LL_REMOVE_FILE: u64 = 1 << 5;
const LL_MAKE_CHAR: u64 = 1 << 6;
const LL_MAKE_DIR: u64 = 1 << 7;
const LL_MAKE_REG: u64 = 1 << 8;
const LL_MAKE_SOCK: u64 = 1 << 9;
const LL_MAKE_FIFO: u64 = 1 << 10;
const LL_MAKE_BLOCK: u64 = 1 << 11;
const LL_MAKE_SYM: u64 = 1 << 12;
const LL_REFER: u64 = 1 << 13;
const LL_TRUNCATE: u64 = 1 << 14;

#[repr(C)]
#[allow(dead_code)] // read by the kernel only
struct RulesetAttr {
    handled_access_fs: u64,
}

#[repr(C, packed)]
#[allow(dead_code)] // read by the kernel only
struct PathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

/// Build a Landlock ruleset (in the parent) that permits writes beneath the
/// mount and every host subtree that does not contain or lie within the project.
fn landlock_ruleset(mount: &Path, project: &Path) -> Option<i32> {
    unsafe {
        let abi = libc::syscall(SYS_LANDLOCK_CREATE_RULESET, std::ptr::null::<u8>(), 0usize, 1u32);
        if abi < 1 {
            return None;
        }
        let mut handled = LL_WRITE_FILE
            | LL_REMOVE_DIR
            | LL_REMOVE_FILE
            | LL_MAKE_CHAR
            | LL_MAKE_DIR
            | LL_MAKE_REG
            | LL_MAKE_SOCK
            | LL_MAKE_FIFO
            | LL_MAKE_BLOCK
            | LL_MAKE_SYM;
        if abi >= 2 {
            handled |= LL_REFER;
        }
        if abi >= 3 {
            handled |= LL_TRUNCATE;
        }
        let attr = RulesetAttr { handled_access_fs: handled };
        let fd = libc::syscall(
            SYS_LANDLOCK_CREATE_RULESET,
            &attr as *const RulesetAttr,
            std::mem::size_of::<RulesetAttr>(),
            0u32,
        );
        if fd < 0 {
            return None;
        }
        let fd = fd as i32;
        let file_access = handled & (LL_WRITE_FILE | LL_TRUNCATE);
        let mut rules: Vec<(PathBuf, u64)> = vec![(mount.to_path_buf(), handled)];
        // Allow writes everywhere except beneath `<project>`: walk the project's
        // ancestor chain and grant every sibling subtree that is off that chain.
        let project = std::fs::canonicalize(project).unwrap_or_else(|_| project.to_path_buf());
        let mut chain: Vec<&Path> = project.ancestors().collect();
        chain.reverse();
        for w in chain.windows(2) {
            let (dir, keep) = (w[0], w[1]);
            let Ok(rd) = std::fs::read_dir(dir) else { continue };
            for e in rd.flatten().take(8192) {
                let child = e.path();
                if child == keep {
                    continue;
                }
                let Ok(ft) = e.file_type() else { continue };
                if ft.is_dir() {
                    rules.push((child, handled));
                } else if !ft.is_symlink() {
                    rules.push((child, file_access));
                }
            }
        }
        for (p, access) in rules {
            if p != mount && (p.starts_with(&project) || project.starts_with(&p)) {
                continue;
            }
            let Ok(c) = CString::new(p.as_os_str().as_bytes()) else { continue };
            let pfd = libc::open(c.as_ptr(), libc::O_PATH | libc::O_CLOEXEC | libc::O_NOFOLLOW);
            if pfd < 0 {
                continue;
            }
            let pb = PathBeneathAttr { allowed_access: access, parent_fd: pfd };
            libc::syscall(SYS_LANDLOCK_ADD_RULE, fd, 1u32, &pb as *const PathBeneathAttr, 0u32);
            libc::close(pfd);
        }
        Some(fd)
    }
}

/// The ruleset is built once (scanning host ancestors is costly) and the
/// O_CLOEXEC fd is kept open for the spawner thread to restrict itself with.
static RULESET: OnceLock<Option<i32>> = OnceLock::new();

pub fn ruleset(mount: &Path, project: &Path) -> Option<i32> {
    *RULESET.get_or_init(|| landlock_ruleset(mount, project))
}

type SpawnReq = (Command, mpsc::Sender<std::io::Result<Child>>);

/// Landlock domains and `no_new_privs` are per-thread credentials inherited by
/// children. A dedicated thread restricts itself once and performs every bash
/// spawn, so the child is confined without a `pre_exec` hook and std can use
/// its `posix_spawn` (vfork) fast path instead of a full fork.
static SPAWNER: OnceLock<Option<Mutex<mpsc::Sender<SpawnReq>>>> = OnceLock::new();

pub fn spawner(mount: &Path, project: &Path) -> Option<&'static Mutex<mpsc::Sender<SpawnReq>>> {
    SPAWNER
        .get_or_init(|| {
            let fd = ruleset(mount, project)?;
            let (tx, rx) = mpsc::channel::<SpawnReq>();
            let (ok_tx, ok_rx) = mpsc::channel();
            std::thread::Builder::new()
                .name("bash-spawner".into())
                .spawn(move || {
                    let ok = unsafe {
                        libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0
                            && libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, fd, 0u32) == 0
                    };
                    let _ = ok_tx.send(ok);
                    if !ok {
                        return;
                    }
                    for (mut cmd, reply) in rx {
                        let _ = reply.send(cmd.spawn());
                    }
                })
                .ok()?;
            if ok_rx.recv().unwrap_or(false) {
                Some(Mutex::new(tx))
            } else {
                None
            }
        })
        .as_ref()
}

/// Absolute path of `bash`, resolved once so each spawn is a single execve.
fn bash_path() -> &'static Path {
    static BASH: OnceLock<PathBuf> = OnceLock::new();
    BASH.get_or_init(|| {
        let path = std::env::var_os("PATH").unwrap_or_else(|| "/usr/local/bin:/usr/bin:/bin".into());
        for dir in std::env::split_paths(&path) {
            let cand = dir.join("bash");
            if let Ok(c) = CString::new(cand.as_os_str().as_bytes()) {
                if dir.is_absolute() && unsafe { libc::access(c.as_ptr(), libc::X_OK) } == 0 {
                    return cand;
                }
            }
        }
        PathBuf::from("bash")
    })
}

const SYS_PIDFD_OPEN: libc::c_long = 434;
const OUT_CAP: usize = 64 << 20;

/// Drain whatever is currently readable from `fd`; returns false on EOF / error.
fn drain(fd: i32, buf: &mut Vec<u8>, chunk: &mut [u8]) -> bool {
    loop {
        let n = unsafe { libc::read(fd, chunk.as_mut_ptr() as *mut libc::c_void, chunk.len()) };
        if n > 0 {
            if buf.len() < OUT_CAP {
                buf.extend_from_slice(&chunk[..n as usize]);
            }
            continue;
        }
        if n == 0 {
            return false;
        }
        let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if e == libc::EINTR {
            continue;
        }
        return e == libc::EAGAIN || e == libc::EWOULDBLOCK;
    }
}

fn exited_nowait(pid: i32) -> bool {
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    let r = unsafe {
        libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, libc::WEXITED | libc::WNOHANG | libc::WNOWAIT)
    };
    r != 0 || unsafe { info.si_pid() } != 0
}

pub fn bash(st: &Arc<Mutex<State>>, p: &Value, current_pg: &Arc<Mutex<Option<i32>>>) -> RpcResult {
    let cmd = str_param(p, "command")?;
    let timeout = p.get("timeout_ms").and_then(|v| v.as_u64()).unwrap_or(15000);
    let (mount, project, cwd) = {
        let mut s = st.lock().unwrap_or_else(|e| e.into_inner());
        let mount = PathBuf::from(&s.mount);
        let project = s.project.clone();
        let cwd = match p.get("cwd").and_then(|v| v.as_str()) {
            None | Some("") => mount.clone(),
            Some(c) => match s.resolve(c, false, true).map_err(escape_err)? {
                Resolved::Found(ino, names) => {
                    if !matches!(s.node(ino).map(|n| &n.kind), Ok(Kind::Dir(_))) {
                        return Err(RpcErr::new(format!("cwd is not a directory: {c}")));
                    }
                    let mut d = mount.clone();
                    for n in names {
                        d.push(std::ffi::OsStr::from_bytes(&n));
                    }
                    d
                }
                Resolved::Missing(..) => return Err(RpcErr::new(format!("cwd does not exist: {c}"))),
            },
        };
        (mount, project, cwd)
    };

    // Fail closed: never run untrusted shell code without write confinement.
    let spawner = spawner(&mount, &project)
        .ok_or_else(|| RpcErr::with("landlock unavailable: refusing unconfined bash", json!({"type": "confinement"})))?;

    let mut command = Command::new(bash_path());
    command
        .arg("-c")
        .arg(cmd)
        .current_dir(&cwd)
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let (reply_tx, reply_rx) = mpsc::channel();
    let sent = spawner.lock().unwrap_or_else(|e| e.into_inner()).send((command, reply_tx)).is_ok();
    let mut child = match sent.then(|| reply_rx.recv().ok()).flatten() {
        Some(r) => r.map_err(|e| RpcErr::new(format!("failed to spawn bash: {e}")))?,
        None => return Err(RpcErr::with("bash spawner unavailable", json!({"type": "confinement"}))),
    };
    let pid = child.id() as i32;
    *current_pg.lock().unwrap_or_else(|e| e.into_inner()) = Some(pid);

    // Single-threaded event loop: poll both pipes plus a pidfd. The child is
    // never reaped before `kill(-pid)`, so the pgid cannot be recycled.
    let (out, err) = (child.stdout.take(), child.stderr.take());
    let fds = [out.as_ref().map_or(-1, |o| o.as_raw_fd()), err.as_ref().map_or(-1, |e| e.as_raw_fd())];
    for &fd in &fds {
        if fd >= 0 {
            unsafe { libc::fcntl(fd, libc::F_SETFL, libc::fcntl(fd, libc::F_GETFL) | libc::O_NONBLOCK) };
        }
    }
    let pidfd = unsafe { libc::syscall(SYS_PIDFD_OPEN, pid, 0u32) } as i32;
    let mut bufs = [Vec::new(), Vec::new()];
    let mut open = [fds[0] >= 0, fds[1] >= 0];
    let mut chunk = vec![0u8; 65536];
    let deadline = Instant::now() + Duration::from_millis(timeout.min(30 * 86_400_000));
    let mut grace_end: Option<Instant> = None;
    let mut timed_out = false;
    loop {
        if grace_end.is_none() {
            let now = Instant::now();
            if (pidfd < 0 && exited_nowait(pid)) || now >= deadline {
                timed_out = now >= deadline && !exited_nowait(pid);
                unsafe { libc::kill(-pid, libc::SIGKILL) };
                grace_end = Some(now + Duration::from_millis(2000));
            }
        }
        if !open[0] && !open[1] && grace_end.is_some() {
            break;
        }
        let now = Instant::now();
        let wait = match grace_end {
            Some(g) if now >= g => break,
            Some(g) => g - now,
            None if pidfd < 0 => deadline.saturating_duration_since(now).min(Duration::from_millis(5)),
            None => deadline.saturating_duration_since(now),
        };
        let mut pfds: Vec<libc::pollfd> = Vec::with_capacity(3);
        for i in 0..2 {
            if open[i] {
                pfds.push(libc::pollfd { fd: fds[i], events: libc::POLLIN, revents: 0 });
            }
        }
        if grace_end.is_none() && pidfd >= 0 {
            pfds.push(libc::pollfd { fd: pidfd, events: libc::POLLIN, revents: 0 });
        }
        let ms = wait.as_millis().min(i32::MAX as u128) as i32;
        let ms = if ms == 0 && !wait.is_zero() { 1 } else { ms };
        let r = unsafe { libc::poll(pfds.as_mut_ptr(), pfds.len() as libc::nfds_t, ms) };
        if r <= 0 {
            continue;
        }
        for p in &pfds {
            if p.revents == 0 {
                continue;
            }
            if p.fd == pidfd {
                unsafe { libc::kill(-pid, libc::SIGKILL) };
                grace_end = Some(Instant::now() + Duration::from_millis(2000));
            } else {
                let i = if p.fd == fds[0] { 0 } else { 1 };
                if !drain(p.fd, &mut bufs[i], &mut chunk) {
                    open[i] = false;
                }
            }
        }
    }
    if pidfd >= 0 {
        unsafe { libc::close(pidfd) };
    }
    unsafe { libc::kill(-pid, libc::SIGKILL) };
    let status = child.wait().map_err(|e| RpcErr::new(format!("wait failed: {e}")))?;
    *current_pg.lock().unwrap_or_else(|e| e.into_inner()) = None;
    drop((out, err));
    let [stdout, stderr] = bufs;
    let exit_code = status.code().unwrap_or_else(|| 128 + status.signal().unwrap_or(0));
    Ok(json!({
        "exit_code": exit_code,
        "stdout": String::from_utf8_lossy(&stdout),
        "stderr": String::from_utf8_lossy(&stderr),
        "timed_out": timed_out,
    }))
}
