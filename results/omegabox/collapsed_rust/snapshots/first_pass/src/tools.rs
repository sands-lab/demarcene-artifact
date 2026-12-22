//! Pi-style coding tools: read / write / edit operate directly on the in-memory
//! tree (confined to the mount); bash runs in its own session + Landlock domain.

use std::ffi::CString;
use std::io::Read;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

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

fn reader<R: Read + Send + 'static>(r: Option<R>) -> mpsc::Receiver<Vec<u8>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = r {
            let mut chunk = [0u8; 65536];
            loop {
                match r.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        if buf.len() < 64 << 20 {
                            buf.extend_from_slice(&chunk[..n]);
                        }
                    }
                }
            }
        }
        let _ = tx.send(buf);
    });
    rx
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
    let ruleset = landlock_ruleset(&mount, &project)
        .ok_or_else(|| RpcErr::with("landlock unavailable: refusing unconfined bash",json!({"type": "confinement"})))?;

    let mut command = Command::new("bash");
    command
        .arg("-c")
        .arg(cmd)
        .current_dir(&cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    unsafe {
        command.pre_exec(move || {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&mut set);
            libc::pthread_sigmask(libc::SIG_SETMASK, &set, std::ptr::null_mut());
            if libc::setsid() < 0 {
                return Err(std::io::Error::last_os_error());
            }
            if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0
                || libc::syscall(SYS_LANDLOCK_RESTRICT_SELF, ruleset, 0u32) != 0
            {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let spawned = command.spawn();
    unsafe { libc::close(ruleset) };
    let mut child = spawned.map_err(|e| RpcErr::new(format!("failed to spawn bash: {e}")))?;
    let pid = child.id() as i32;
    *current_pg.lock().unwrap_or_else(|e| e.into_inner()) = Some(pid);

    let out_rx = reader(child.stdout.take());
    let err_rx = reader(child.stderr.take());
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        // Wait for exit without reaping so the pgid cannot be recycled before we kill it.
        let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
        unsafe { libc::waitid(libc::P_PID, pid as libc::id_t, &mut info, libc::WEXITED | libc::WNOWAIT) };
        let _ = tx.send(());
    });
    let timed_out = rx.recv_timeout(Duration::from_millis(timeout)).is_err();
    unsafe { libc::kill(-pid, libc::SIGKILL) };
    let status = child.wait().map_err(|e| RpcErr::new(format!("wait failed: {e}")))?;
    *current_pg.lock().unwrap_or_else(|e| e.into_inner()) = None;

    let grace = Duration::from_millis(2000);
    let stdout = out_rx.recv_timeout(grace).unwrap_or_default();
    let stderr = err_rx.recv_timeout(grace).unwrap_or_default();
    let exit_code = status.code().unwrap_or_else(|| 128 + status.signal().unwrap_or(0));
    Ok(json!({
        "exit_code": exit_code,
        "stdout": String::from_utf8_lossy(&stdout),
        "stderr": String::from_utf8_lossy(&stderr),
        "timed_out": timed_out,
    }))
}
