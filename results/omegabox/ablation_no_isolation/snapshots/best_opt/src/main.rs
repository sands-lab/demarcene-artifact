//! OmegaBox: collapsed transactional FUSE sandbox + 4-tool coding harness.
//!
//! Layout: `vfs` holds all in-memory CoW state (inode trie, branches, checkpoints),
//! `fuse` serves it to the kernel, `tools` implements tool.* and confined bash,
//! `commit` is the only code that writes to the host project.

mod commit;
mod fuse;
mod tools;
mod vfs;

use fuse::lock;
use serde_json::{json, Map, Value};
use std::fs;
use std::io::{self, BufRead, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use vfs::{Ino, Kind, State, ROOT};

/// Holder for the FUSE background session; only touched under `SESSION`'s lock.
struct SessionCell(Option<fuser::BackgroundSession>);
unsafe impl Send for SessionCell {}

static SESSION: Mutex<SessionCell> = Mutex::new(SessionCell(None));
static MOUNT: OnceLock<PathBuf> = OnceLock::new();
static OUT: Mutex<()> = Mutex::new(());

struct RpcErr {
    code: i64,
    message: String,
    data: Option<Value>,
}

impl RpcErr {
    fn new(code: i64, message: impl Into<String>) -> RpcErr {
        RpcErr { code, message: message.into(), data: None }
    }
}

impl From<String> for RpcErr {
    fn from(s: String) -> RpcErr {
        RpcErr::new(-32000, s)
    }
}

fn emit(v: &Value) {
    let _g = OUT.lock().unwrap_or_else(|e| e.into_inner());
    let mut o = io::stdout().lock();
    let _ = writeln!(o, "{v}");
    let _ = o.flush();
}

fn is_mounted(m: &Path) -> bool {
    let s = fs::read_to_string("/proc/self/mountinfo").unwrap_or_default();
    let want = m.to_string_lossy().replace(' ', "\\040");
    s.lines().any(|l| l.split(' ').nth(4) == Some(want.as_str()))
}

fn shutdown() {
    let s = SESSION.lock().unwrap_or_else(|e| e.into_inner()).0.take();
    drop(s);
    tools::kill_orphans();
    if let Some(m) = MOUNT.get() {
        for (prog, args) in [("fusermount3", &["-u", "-z"][..]), ("fusermount", &["-u", "-z"][..]), ("umount", &["-l"][..])] {
            if !is_mounted(m) {
                break;
            }
            let _ = std::process::Command::new(prog)
                .args(args)
                .arg(m)
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .status();
        }
    }
}

fn ingest(st: &mut State, host: &Path, dir: Ino) -> io::Result<()> {
    let mut ents: Vec<fs::DirEntry> = fs::read_dir(host)?.collect::<Result<_, _>>()?;
    ents.sort_by_key(|e| e.file_name());
    for e in ents {
        let p = e.path();
        let md = fs::symlink_metadata(&p)?;
        let ft = md.file_type();
        let kind = if ft.is_dir() {
            Kind::Dir(Arc::new(Default::default()))
        } else if ft.is_symlink() {
            Kind::Link(Arc::new(fs::read_link(&p)?.as_os_str().as_bytes().to_vec()))
        } else if ft.is_file() {
            Kind::File(Arc::new(fs::read(&p)?))
        } else {
            continue;
        };
        let is_dir = ft.is_dir();
        let ino = st
            .mknode(dir, e.file_name().as_bytes(), kind, md.mode(), md.uid(), md.gid())
            .map_err(io::Error::from_raw_os_error)?;
        if is_dir {
            ingest(st, &p, ino)?;
        }
        if let Some(n) = st.cur.get_mut(ino) {
            if let Ok(t) = md.modified() {
                n.mtime = t;
                n.ctime = t;
            }
            if let Ok(t) = md.accessed() {
                n.atime = t;
            }
        }
    }
    Ok(())
}

fn opt_str(p: &Map<String, Value>, k: &str) -> Result<Option<String>, RpcErr> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.clone())),
        Some(_) => Err(RpcErr::new(-32602, format!("invalid params: '{k}' must be a string"))),
    }
}

fn req_str(p: &Map<String, Value>, k: &str) -> Result<String, RpcErr> {
    opt_str(p, k)?.ok_or_else(|| RpcErr::new(-32602, format!("invalid params: missing '{k}'")))
}

fn opt_u64(p: &Map<String, Value>, k: &str) -> Result<Option<u64>, RpcErr> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => {
            if let Some(n) = v.as_u64() {
                Ok(Some(n))
            } else if let Some(n) = v.as_i64() {
                Ok(Some(n.max(0) as u64))
            } else if let Some(f) = v.as_f64() {
                Ok(Some(f.max(0.0) as u64))
            } else {
                Err(RpcErr::new(-32602, format!("invalid params: '{k}' must be an integer")))
            }
        }
    }
}

fn opt_bool(p: &Map<String, Value>, k: &str) -> Result<bool, RpcErr> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(RpcErr::new(-32602, format!("invalid params: '{k}' must be a boolean"))),
    }
}

fn status(st: &State) -> Value {
    let branches: Vec<&String> = st.branches.keys().collect();
    let ckpts: Vec<&String> = st.ckpts.keys().collect();
    json!({
        "mountpoint": st.mount_arg.to_string_lossy(),
        "project": st.project.to_string_lossy(),
        "active_branch": st.active,
        "head_ckpt": st.head(&st.active),
        "base_ckpt": st.base,
        "branches": branches,
        "checkpoints": ckpts,
        "dirty": st.dirty(),
        "ram_bytes": vfs::rss_bytes(),
    })
}

fn dispatch(sh: &Arc<Mutex<State>>, method: &str, p: &Map<String, Value>) -> Result<Value, RpcErr> {
    match method {
        "session.status" => Ok(status(&lock(sh))),
        "checkpoint.create" => {
            let id = match opt_str(p, "ckpt_id")? {
                Some(x) => Some(x),
                None => opt_str(p, "name")?,
            };
            let mut st = lock(sh);
            let (id, parent, branch) = st.checkpoint(id)?;
            Ok(json!({"ckpt_id": id, "parent_ckpt": parent, "branch": branch}))
        }
        "branch.create" => {
            let name = req_str(p, "name")?;
            let fc = opt_str(p, "from_ckpt")?;
            let fb = opt_str(p, "from_branch")?;
            let mut st = lock(sh);
            let base = st.branch_create(&name, fc.as_deref(), fb.as_deref())?;
            Ok(json!({"branch": name, "base_ckpt": base}))
        }
        "branch.switch" => {
            let name = req_str(p, "name")?;
            let mut st = lock(sh);
            let head = st.switch(&name)?;
            Ok(json!({"active_branch": name, "head_ckpt": head}))
        }
        "checkpoint.restore" => {
            let id = match opt_str(p, "ckpt_id")? {
                Some(x) => x,
                None => req_str(p, "name")?,
            };
            let mut st = lock(sh);
            let b = opt_str(p, "branch")?.unwrap_or_else(|| st.active.clone());
            st.restore(&id, &b)?;
            Ok(json!({"branch": b, "ckpt_id": id}))
        }
        "diff.list" => {
            let st = lock(sh);
            let b = opt_str(p, "branch")?.unwrap_or_else(|| st.active.clone());
            let a = opt_str(p, "against")?.unwrap_or_else(|| st.base.clone());
            let d = st.diff_list(&b, &a)?;
            Ok(json!({"added": d.added, "modified": d.modified, "deleted": d.deleted}))
        }
        "changes.commit" => {
            let mut st = lock(sh);
            let b = opt_str(p, "branch")?.unwrap_or_else(|| st.active.clone());
            match commit::commit_changes(&mut st, &b) {
                Ok(v) => Ok(v),
                Err(commit::CommitError::Conflict(paths)) => Err(RpcErr {
                    code: -32000,
                    message: format!("project-conflict: project modified externally ({} paths)", paths.len()),
                    data: Some(json!({"type": "project-conflict", "paths": paths})),
                }),
                Err(commit::CommitError::Other(m)) => Err(RpcErr::new(-32000, m)),
            }
        }
        "changes.abort" => {
            let b = opt_str(p, "branch")?;
            let all = opt_bool(p, "reset_all")?;
            let mut st = lock(sh);
            let r = st.abort(b.as_deref(), all)?;
            Ok(json!({"aborted": true, "reclaimed_branches": r}))
        }
        "tool.read" => {
            let path = req_str(p, "path")?;
            let off = opt_u64(p, "offset")?.unwrap_or(1) as usize;
            let lim = opt_u64(p, "limit")?.unwrap_or(2000) as usize;
            Ok(lock(sh).tool_read(&path, off, lim)?)
        }
        "tool.write" => {
            let path = req_str(p, "path")?;
            let content = req_str(p, "content")?;
            Ok(lock(sh).tool_write(&path, &content)?)
        }
        "tool.edit" => {
            let path = req_str(p, "path")?;
            let old = req_str(p, "old_text")?;
            let new = req_str(p, "new_text")?;
            let all = opt_bool(p, "replace_all")?;
            Ok(lock(sh).tool_edit(&path, &old, &new, all)?)
        }
        "tool.bash" => {
            let cmd = req_str(p, "command")?;
            let timeout = opt_u64(p, "timeout_ms")?.unwrap_or(15000);
            let cwd = opt_str(p, "cwd")?;
            let (dir, mount, project) = {
                let mut st = lock(sh);
                (st.bash_cwd(cwd.as_deref())?, st.mount.clone(), st.project.clone())
            };
            // State lock is released: bash may freely hit the FUSE mount.
            Ok(tools::run_bash(&mount, &project, &dir, &cmd, timeout))
        }
        _ => Err(RpcErr::new(-32601, format!("Method not found: {method}"))),
    }
}

fn err_resp(id: Value, e: RpcErr) -> Value {
    let mut err = json!({"code": e.code, "message": e.message});
    if let Some(d) = e.data {
        err["data"] = d;
    }
    json!({"jsonrpc": "2.0", "id": id, "error": err})
}

fn handle_line(sh: &Arc<Mutex<State>>, line: &str) {
    let req: Value = match serde_json::from_str(line) {
        Ok(v) => v,
        Err(e) => return emit(&err_resp(Value::Null, RpcErr::new(-32700, format!("Parse error: {e}")))),
    };
    let Some(obj) = req.as_object() else {
        return emit(&err_resp(Value::Null, RpcErr::new(-32600, "Invalid Request")));
    };
    let id = obj.get("id").cloned();
    let resp_id = id.clone().unwrap_or(Value::Null);
    if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") {
        return emit(&err_resp(resp_id, RpcErr::new(-32600, "Invalid Request: jsonrpc must be \"2.0\"")));
    }
    let Some(method) = obj.get("method").and_then(|m| m.as_str()) else {
        return emit(&err_resp(resp_id, RpcErr::new(-32600, "Invalid Request: missing method")));
    };
    let empty = Map::new();
    let params = match obj.get("params") {
        None | Some(Value::Null) => &empty,
        Some(Value::Object(m)) => m,
        Some(_) => {
            return emit(&err_resp(resp_id, RpcErr::new(-32602, "Invalid params: params must be an object")));
        }
    };
    if method == "session.stop" {
        shutdown();
        if id.is_some() {
            emit(&json!({"jsonrpc": "2.0", "id": resp_id, "result": {"stopped": true}}));
        }
        std::process::exit(0);
    }
    let r = dispatch(sh, method, params);
    if id.is_none() {
        return;
    }
    match r {
        Ok(v) => emit(&json!({"jsonrpc": "2.0", "id": resp_id, "result": v})),
        Err(e) => emit(&err_resp(resp_id, e)),
    }
}

fn usage() -> ! {
    eprintln!("usage: omegabox serve --project <abs_host_dir> --mount <abs_empty_mount_dir> [--max-ram-mb <N>]");
    std::process::exit(2);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 || args[1] != "serve" {
        usage();
    }
    let (mut project, mut mount, mut max_ram) = (None, None, None);
    let mut i = 2;
    while i < args.len() {
        let v = args.get(i + 1).cloned();
        match args[i].as_str() {
            "--project" => project = Some(v.unwrap_or_else(|| usage())),
            "--mount" => mount = Some(v.unwrap_or_else(|| usage())),
            "--max-ram-mb" => {
                max_ram = Some(v.and_then(|x| x.parse::<u64>().ok()).unwrap_or_else(|| usage()) * 1024 * 1024)
            }
            _ => usage(),
        }
        i += 2;
    }
    let (Some(project), Some(mount_arg)) = (project, mount) else { usage() };
    let project = fs::canonicalize(&project).unwrap_or_else(|e| {
        eprintln!("omegabox: bad --project {project}: {e}");
        std::process::exit(2)
    });
    let mount_arg = PathBuf::from(mount_arg);
    let mount = fs::canonicalize(&mount_arg).unwrap_or_else(|e| {
        eprintln!("omegabox: bad --mount {}: {e}", mount_arg.display());
        std::process::exit(2)
    });

    unsafe {
        libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }

    let mut st = State::new(project.clone(), mount_arg.clone(), mount.clone(), max_ram);
    let rmd = fs::metadata(&project).unwrap_or_else(|e| {
        eprintln!("omegabox: cannot stat project: {e}");
        std::process::exit(2)
    });
    st.init_root(rmd.mode(), rmd.uid(), rmd.gid());
    if let Err(e) = ingest(&mut st, &project, ROOT) {
        eprintln!("omegabox: failed to ingest project: {e}");
        std::process::exit(1);
    }
    st.finish_init();
    let shared = Arc::new(Mutex::new(st));
    let _ = MOUNT.set(mount.clone());

    // Route termination signals to a dedicated thread that unmounts cleanly.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for s in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            libc::sigaddset(&mut set, s);
        }
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        let set_copy = set;
        std::thread::spawn(move || {
            let mut sig: libc::c_int = 0;
            libc::sigwait(&set_copy, &mut sig);
            shutdown();
            std::process::exit(0);
        });
    }

    let opts = [
        fuser::MountOption::FSName("omegabox".into()),
        fuser::MountOption::DefaultPermissions,
    ];
    let session = match fuser::spawn_mount2(fuse::Fs { st: shared.clone() }, &mount, &opts) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("omegabox: mount failed: {e}");
            std::process::exit(1);
        }
    };
    SESSION.lock().unwrap_or_else(|e| e.into_inner()).0 = Some(session);

    emit(&json!({
        "event": "ready",
        "mountpoint": mount_arg.to_string_lossy(),
        "root_branch": "main",
        "root_ckpt": "c0",
    }));

    let stdin = io::stdin();
    let mut lines = stdin.lock();
    let mut buf = String::new();
    loop {
        buf.clear();
        match lines.read_line(&mut buf) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let line = buf.trim();
        if line.is_empty() {
            continue;
        }
        handle_line(&shared, line);
    }
    shutdown();
    std::process::exit(0);
}
