//! `session.exec`: run argv in its own session/process group under a Landlock
//! ruleset that denies writes beneath `<project>`; kill the whole group afterwards.

use serde_json::{json, Value};
use std::ffi::CString;
use std::fs;
use std::io::{self, Read};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{mpsc, Mutex};
use std::time::Duration;

const SYS_CREATE_RULESET: libc::c_long = 444;
const SYS_ADD_RULE: libc::c_long = 445;
const SYS_RESTRICT_SELF: libc::c_long = 446;
const CREATE_RULESET_VERSION: u32 = 1;
const RULE_PATH_BENEATH: u32 = 1;

const A_EXECUTE: u64 = 1 << 0;
const A_WRITE_FILE: u64 = 1 << 1;
const A_READ_FILE: u64 = 1 << 2;
const A_READ_DIR: u64 = 1 << 3;
const A_ABI1_ALL: u64 = (1 << 13) - 1;
const A_REFER: u64 = 1 << 13;
const A_TRUNCATE: u64 = 1 << 14;

#[repr(C)]
struct RulesetAttr {
    handled_access_fs: u64,
}

#[repr(C, packed)]
struct PathBeneathAttr {
    allowed_access: u64,
    parent_fd: i32,
}

fn landlock_abi() -> i64 {
    unsafe { libc::syscall(SYS_CREATE_RULESET, std::ptr::null::<RulesetAttr>(), 0usize, CREATE_RULESET_VERSION) as i64 }
}

fn add_rule(rfd: i32, path: &Path, access: u64) {
    let Ok(c) = CString::new(path.as_os_str().as_bytes()) else { return };
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_PATH | libc::O_CLOEXEC | libc::O_NOFOLLOW) };
    if fd < 0 {
        return;
    }
    let attr = PathBeneathAttr { allowed_access: access, parent_fd: fd };
    unsafe {
        libc::syscall(SYS_ADD_RULE, rfd, RULE_PATH_BENEATH, &attr as *const PathBeneathAttr, 0u32);
        libc::close(fd);
    }
}

/// Build a ruleset: read/exec everywhere, full access everywhere except the
/// `<project>` subtree (granted per-sibling along the project's ancestor chain).
fn build_ruleset(mount: &Path, project: &Path) -> Option<i32> {
    let abi = landlock_abi();
    if abi < 1 {
        return None;
    }
    let mut all = A_ABI1_ALL;
    let mut file_acc = A_EXECUTE | A_WRITE_FILE | A_READ_FILE;
    if abi >= 2 {
        all |= A_REFER;
    }
    if abi >= 3 {
        all |= A_TRUNCATE;
        file_acc |= A_TRUNCATE;
    }
    let attr = RulesetAttr { handled_access_fs: all };
    let rfd = unsafe {
        libc::syscall(SYS_CREATE_RULESET, &attr as *const RulesetAttr, std::mem::size_of::<RulesetAttr>(), 0u32)
    } as i32;
    if rfd < 0 {
        return None;
    }
    add_rule(rfd, Path::new("/"), A_EXECUTE | A_READ_FILE | A_READ_DIR);
    if !mount.starts_with(project) {
        add_rule(rfd, mount, all);
    }
    let mut anc = PathBuf::from("/");
    for comp in project.components() {
        let Component::Normal(name) = comp else { continue };
        if let Ok(rd) = fs::read_dir(&anc) {
            for e in rd.flatten() {
                if e.file_name().as_os_str() == name {
                    continue;
                }
                let p = e.path();
                match fs::symlink_metadata(&p) {
                    Ok(md) if md.is_dir() => add_rule(rfd, &p, all),
                    Ok(md) if md.is_file() => add_rule(rfd, &p, file_acc),
                    _ => {}
                }
            }
        }
        anc.push(name);
    }
    Some(rfd)
}

/// Ruleset fd cached across exec calls, keyed by the mtimes of `<project>`'s
/// ancestor directories (a sibling added/removed there invalidates it).
struct CachedRuleset {
    key: Vec<(i64, i64, u64)>,
    rfd: i32,
}

static RULESET: Mutex<Option<CachedRuleset>> = Mutex::new(None);

fn ancestors_key(project: &Path) -> Vec<(i64, i64, u64)> {
    let mut v = Vec::new();
    let mut anc = PathBuf::from("/");
    for comp in project.components() {
        let Component::Normal(name) = comp else { continue };
        v.push(match fs::metadata(&anc) {
            Ok(md) => (md.mtime(), md.mtime_nsec(), md.ino()),
            Err(_) => (-1, -1, 0),
        });
        anc.push(name);
    }
    v
}

fn ruleset(mount: &Path, project: &Path) -> i32 {
    let key = ancestors_key(project);
    let mut g = RULESET.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(c) = g.as_ref() {
        if c.key == key {
            return c.rfd;
        }
    }
    if let Some(old) = g.take() {
        if old.rfd >= 0 {
            unsafe { libc::close(old.rfd) };
        }
    }
    let rfd = build_ruleset(mount, project).unwrap_or(-1);
    *g = Some(CachedRuleset { key, rfd });
    rfd
}

fn normalize(p: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for c in p.components() {
        match c {
            Component::ParentDir => {
                out.pop();
            }
            Component::CurDir => {}
            c => out.push(c),
        }
    }
    out
}

pub fn run(p: &Value, mount: &Path, mount_arg: &Path, project: &Path) -> Result<Value, String> {
    let argv: Vec<String> = match p.get("argv").and_then(|a| a.as_array()) {
        Some(a) => a.iter().map(|x| x.as_str().map(String::from)).collect::<Option<_>>().ok_or("argv must be strings")?,
        None => return Err("missing argv".into()),
    };
    if argv.is_empty() {
        return Err("argv must be non-empty".into());
    }
    let timeout = p.get("timeout_ms").and_then(|t| t.as_u64()).unwrap_or(15000);
    let cwd = match p.get("cwd").and_then(|c| c.as_str()) {
        None | Some("") => mount.to_path_buf(),
        Some(c) => {
            let cp = Path::new(c);
            let full = if cp.is_absolute() {
                let n = normalize(cp);
                match n.strip_prefix(mount_arg) {
                    Ok(rel) => mount.join(rel),
                    Err(_) => n,
                }
            } else {
                normalize(&mount.join(cp))
            };
            if !full.starts_with(mount) {
                return Err("cwd must be inside the mount".into());
            }
            full
        }
    };

    let rfd = ruleset(mount, project);
    let mut cmd = Command::new(&argv[0]);
    cmd.args(&argv[1..]).current_dir(&cwd).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    unsafe {
        cmd.pre_exec(move || {
            if libc::setsid() < 0 {
                return Err(io::Error::last_os_error());
            }
            if rfd >= 0 {
                if libc::prctl(libc::PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::syscall(SYS_RESTRICT_SELF, rfd, 0u32) != 0 {
                    return Err(io::Error::last_os_error());
                }
            }
            Ok(())
        });
    }
    let spawned = cmd.spawn();
    let mut child = match spawned {
        Ok(c) => c,
        Err(e) => {
            let code = if e.kind() == io::ErrorKind::NotFound { 127 } else { 126 };
            return Ok(json!({"exit_code": code, "stdout": "", "stderr": format!("delbox: {}: {}\n", argv[0], e), "timed_out": false}));
        }
    };
    let pgid = child.id() as i32;
    let reader = |r: Option<Box<dyn Read + Send>>| {
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            let mut buf = Vec::new();
            if let Some(mut r) = r {
                let _ = r.read_to_end(&mut buf);
            }
            let _ = tx.send(buf);
        });
        rx
    };
    let out_rx = reader(child.stdout.take().map(|s| Box::new(s) as Box<dyn Read + Send>));
    let err_rx = reader(child.stderr.take().map(|s| Box::new(s) as Box<dyn Read + Send>));
    let (wtx, wrx) = mpsc::channel();
    std::thread::spawn(move || {
        let _ = wtx.send(child.wait());
    });
    let mut timed_out = false;
    let status = match wrx.recv_timeout(Duration::from_millis(timeout)) {
        Ok(s) => s,
        Err(_) => {
            timed_out = true;
            unsafe { libc::kill(-pgid, libc::SIGKILL) };
            wrx.recv().map_err(|e| e.to_string())?
        }
    };
    // Reap any lingering group members so no orphans survive.
    unsafe { libc::kill(-pgid, libc::SIGKILL) };
    let grace = Duration::from_secs(2);
    let stdout = out_rx.recv_timeout(grace).unwrap_or_default();
    let stderr = err_rx.recv_timeout(grace).unwrap_or_default();
    let exit_code = match status {
        Ok(s) => s.code().unwrap_or_else(|| 128 + s.signal().unwrap_or(0)),
        Err(_) => -1,
    };
    Ok(json!({
        "exit_code": exit_code,
        "stdout": String::from_utf8_lossy(&stdout),
        "stderr": String::from_utf8_lossy(&stderr),
        "timed_out": timed_out,
    }))
}
