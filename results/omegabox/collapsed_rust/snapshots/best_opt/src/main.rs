//! OmegaBox: collapsed POSIX-over-FUSE in-memory VFS + CoW checkpoint/branch
//! tree + 4-tool coding harness behind a newline-delimited JSON-RPC 2.0 stdio
//! control plane.

mod commit;
mod fs;
mod tools;

use std::io::{BufRead, Write};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use fuser::{BackgroundSession, MountOption};
use serde_json::{json, Value};

pub struct RpcErr {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcErr {
    pub fn new(msg: impl Into<String>) -> Self {
        RpcErr { code: -32000, message: msg.into(), data: None }
    }
    pub fn with(msg: impl Into<String>, data: Value) -> Self {
        RpcErr { code: -32000, message: msg.into(), data: Some(data) }
    }
    pub fn invalid(msg: impl Into<String>) -> Self {
        RpcErr { code: -32602, message: msg.into(), data: None }
    }
}

pub type RpcResult = Result<Value, RpcErr>;

fn emit(v: &Value) {
    let s = serde_json::to_string(v).unwrap_or_default();
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{s}");
    let _ = o.flush();
}

fn force_unmount(mount: &str) {
    for bin in ["fusermount3", "fusermount"] {
        let ok = Command::new(bin)
            .args(["-u", "-z", mount])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if ok {
            return;
        }
    }
    if let Ok(c) = std::ffi::CString::new(mount) {
        unsafe { libc::umount2(c.as_ptr(), libc::MNT_DETACH) };
    }
}

struct Ctx {
    st: Arc<Mutex<fs::State>>,
    session: Option<BackgroundSession>,
    mount: String,
    current_pg: Arc<Mutex<Option<i32>>>,
}

impl Ctx {
    fn lock(&self) -> MutexGuard<'_, fs::State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn shutdown(&mut self) {
        if let Some(pg) = self.current_pg.lock().unwrap_or_else(|e| e.into_inner()).take() {
            unsafe { libc::kill(-pg, libc::SIGKILL) };
        }
        if let Some(sess) = self.session.take() {
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                sess.join();
                let _ = tx.send(());
            });
            // join() lazily unmounts and normally returns in a few ms; if a
            // lingering reference keeps the connection alive, detach and move on.
            if rx.recv_timeout(Duration::from_millis(250)).is_err() {
                force_unmount(&self.mount);
                let _ = rx.recv_timeout(Duration::from_millis(500));
            }
        }
    }
}

fn opt_str<'a>(p: &'a Value, k: &str) -> Result<Option<&'a str>, RpcErr> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(RpcErr::invalid(format!("param '{k}' must be a string"))),
    }
}

fn req_str<'a>(p: &'a Value, k: &str) -> Result<&'a str, RpcErr> {
    opt_str(p, k)?.ok_or_else(|| RpcErr::invalid(format!("missing string param '{k}'")))
}

fn dispatch(ctx: &mut Ctx, method: &str, p: &Value) -> RpcResult {
    match method {
        "session.status" => Ok(ctx.lock().status()),
        "checkpoint.create" => {
            let id = opt_str(p, "ckpt_id")?.or(opt_str(p, "name")?).map(str::to_string);
            ctx.lock().checkpoint_create(id)
        }
        "branch.create" => {
            let name = req_str(p, "name")?;
            ctx.lock().branch_create(name, opt_str(p, "from_ckpt")?, opt_str(p, "from_branch")?)
        }
        "branch.switch" => ctx.lock().branch_switch(req_str(p, "name")?),
        "checkpoint.restore" => ctx.lock().checkpoint_restore(req_str(p, "ckpt_id")?, opt_str(p, "branch")?),
        "diff.list" => ctx.lock().diff_list(opt_str(p, "branch")?, opt_str(p, "against")?),
        "changes.commit" => commit::commit_changes(&mut ctx.lock(), opt_str(p, "branch")?),
        "changes.abort" => {
            let all = p.get("reset_all").and_then(|v| v.as_bool()).unwrap_or(false);
            ctx.lock().abort(opt_str(p, "branch")?, all)
        }
        "tool.read" => tools::read(&mut ctx.lock(), p),
        "tool.write" => tools::write(&mut ctx.lock(), p),
        "tool.edit" => tools::edit(&mut ctx.lock(), p),
        "tool.bash" => tools::bash(&ctx.st, p, &ctx.current_pg),
        "session.stop" => {
            ctx.shutdown();
            Ok(json!({"stopped": true}))
        }
        _ => Err(RpcErr { code: -32601, message: format!("method not found: {method}"), data: None }),
    }
}

fn err_obj(id: Value, code: i64, message: String, data: Option<Value>) -> Value {
    let mut e = json!({"code": code, "message": message});
    if let Some(d) = data {
        e["data"] = d;
    }
    json!({"jsonrpc": "2.0", "id": id, "error": e})
}

fn usage() -> ! {
    eprintln!("usage: omegabox serve --project <abs_host_dir> --mount <abs_empty_mount_dir> [--max-ram-mb <N>]");
    std::process::exit(2);
}

fn block_signals() -> libc::sigset_t {
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for s in [libc::SIGTERM, libc::SIGINT, libc::SIGHUP] {
            libc::sigaddset(&mut set, s);
        }
        libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut());
        set
    }
}

fn main() {
    let sigset = block_signals();
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) != Some("serve") {
        usage();
    }
    let (mut project, mut mount, mut max_ram) = (None, None, None);
    let mut i = 2;
    while i < args.len() {
        let val = args.get(i + 1).cloned();
        match args[i].as_str() {
            "--project" => project = val,
            "--mount" => mount = val,
            "--max-ram-mb" => max_ram = val.and_then(|v| v.parse::<u64>().ok()).map(|m| m * 1024 * 1024),
            _ => usage(),
        }
        i += 2;
    }
    let (Some(project), Some(mount)) = (project, mount) else { usage() };
    let project = match std::fs::canonicalize(&project) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("omegabox: bad --project {project}: {e}");
            std::process::exit(1);
        }
    };
    let mount_canon = std::fs::canonicalize(&mount)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| mount.clone());

    let state = match fs::State::new(project, mount.clone(), mount_canon, max_ram) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("omegabox: failed to ingest project: {e}");
            std::process::exit(1);
        }
    };
    let st = Arc::new(Mutex::new(state));
    // No kernel `default_permissions`: with TTL 0 it forces an extra GETATTR
    // round trip per path component and per open. Permission checks are
    // enforced in userspace by `State::check_access` and friends instead.
    let opts = vec![MountOption::FSName("omegabox".into())];
    let session = match fuser::spawn_mount2(fs::Fs(st.clone()), &mount, &opts) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("omegabox: mount failed: {e}");
            std::process::exit(1);
        }
    };
    let _ = std::fs::metadata(&mount);
    {
        let (m, p) = (std::path::PathBuf::from(&mount), st.lock().unwrap_or_else(|e| e.into_inner()).project.clone());
        std::thread::spawn(move || {
            tools::spawner(&m, &p);
        });
    }

    let current_pg: Arc<Mutex<Option<i32>>> = Arc::new(Mutex::new(None));
    {
        let mount = mount.clone();
        let pg = current_pg.clone();
        std::thread::spawn(move || {
            let mut sig = 0;
            unsafe { libc::sigwait(&sigset, &mut sig) };
            if let Some(p) = *pg.lock().unwrap_or_else(|e| e.into_inner()) {
                unsafe { libc::kill(-p, libc::SIGKILL) };
            }
            force_unmount(&mount);
            std::process::exit(0);
        });
    }

    emit(&json!({"event": "ready", "mountpoint": mount, "root_branch": "main", "root_ckpt": "c0"}));

    let mut ctx = Ctx { st, session: Some(session), mount, current_pg };
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(line) {
            Ok(v) => v,
            Err(e) => {
                emit(&err_obj(Value::Null, -32700, format!("parse error: {e}"), None));
                continue;
            }
        };
        let id = req.get("id").cloned();
        let method = req.get("method").and_then(|m| m.as_str());
        let Some(method) = method.filter(|_| req.get("jsonrpc") == Some(&json!("2.0"))) else {
            emit(&err_obj(id.unwrap_or(Value::Null), -32600, "invalid request".into(), None));
            continue;
        };
        let params = match req.get("params") {
            None | Some(Value::Null) => json!({}),
            Some(v) => v.clone(),
        };
        let res = dispatch(&mut ctx, method, &params);
        let stopped = method == "session.stop" && res.is_ok();
        if let Some(id) = id {
            match res {
                Ok(r) => emit(&json!({"jsonrpc": "2.0", "id": id, "result": r})),
                Err(e) => emit(&err_obj(id, e.code, e.message, e.data)),
            }
        }
        if stopped {
            std::process::exit(0);
        }
    }
    ctx.shutdown();
    std::process::exit(0);
}
