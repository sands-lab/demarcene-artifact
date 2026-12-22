//! DelBox: in-memory CoW POSIX-over-FUSE sandbox with checkpoint/branch/diff/commit
//! and Landlock-confined exec, driven by newline-delimited JSON-RPC 2.0 on stdio.

mod commit;
mod exec;
mod pmap;
mod vfs;

use serde_json::{json, Value};
use std::io::{self, BufRead, Write};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex, MutexGuard};
use vfs::{Branch, Ckpt, State, Tree};

struct RpcErr {
    code: i64,
    message: String,
    data: Option<Value>,
}

fn err(msg: impl Into<String>) -> RpcErr {
    RpcErr { code: -32000, message: msg.into(), data: None }
}

fn bad_params(msg: impl Into<String>) -> RpcErr {
    RpcErr { code: -32602, message: msg.into(), data: None }
}

struct Ctx {
    st: Arc<Mutex<State>>,
    project: PathBuf,
    mount: PathBuf,
    project_arg: String,
    mount_arg: String,
    notifier: Option<fuser::Notifier>,
}

impl Ctx {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Push owed kernel cache invalidations. Called without the state lock held so the
    /// FUSE loop can serve requests the kernel blocks on while processing notifications.
    fn flush_inval(&self) {
        let inv = std::mem::take(&mut self.lock().pending_inval);
        let Some(n) = &self.notifier else { return };
        for i in inv {
            let _ = match i {
                vfs::Inval::Entry(parent, name) => n.inval_entry(parent, std::ffi::OsStr::from_bytes(&name)),
                vfs::Inval::Inode(ino) => n.inval_inode(ino, 0, 0),
            };
        }
    }
}

fn opt_str<'a>(p: &'a Value, k: &str) -> Result<Option<&'a str>, RpcErr> {
    match p.get(k) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s.as_str())),
        Some(_) => Err(bad_params(format!("'{}' must be a string", k))),
    }
}

fn next_ckpt_id(s: &mut State) -> String {
    loop {
        s.ckpt_seq += 1;
        let id = format!("c{}", s.ckpt_seq);
        if !s.ckpts.contains_key(&id) {
            return id;
        }
    }
}

fn resolve_ref(s: &State, r: &str) -> Option<Tree> {
    s.ckpts.get(r).map(|c| c.tree.clone()).or_else(|| s.tree_of(r))
}

fn trim_memory() {
    #[cfg(target_env = "gnu")]
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Drop non-root checkpoints matching `pred` unless still a surviving branch head.
fn drop_ckpts(s: &mut State, pred: impl Fn(&Ckpt) -> bool) {
    let heads: Vec<String> = s.branches.values().map(|b| b.head.clone()).collect();
    let roots = s.roots.clone();
    s.ckpts.retain(|k, c| roots.contains(k) || heads.contains(k) || !pred(c));
}

fn handle(ctx: &Ctx, method: &str, p: &Value) -> Result<Value, RpcErr> {
    match method {
        "session.status" => {
            let s = ctx.lock();
            let head = s.branches.get(&s.active).map(|b| b.head.clone()).unwrap_or_default();
            let cur = s.cur.clone();
            let base = s.base_tree.clone();
            let branches: Vec<&String> = s.branches.keys().collect();
            let ckpts: Vec<&String> = s.ckpts.keys().collect();
            let res = json!({
                "mountpoint": ctx.mount_arg,
                "project": ctx.project_arg,
                "active_branch": s.active,
                "head_ckpt": head,
                "branches": branches,
                "checkpoints": ckpts,
            });
            let hard = s.hardlinks;
            drop(s);
            let dirty = vfs::trees_differ(&cur, &base) && vfs::tree_diff(&base, &cur, hard).changed;
            let mut res = res;
            res["dirty"] = json!(dirty);
            res["ram_bytes"] = json!(vfs::rss_bytes());
            Ok(res)
        }
        "checkpoint.create" => {
            let mut s = ctx.lock();
            let id = match opt_str(p, "ckpt_id")?.or(opt_str(p, "name")?) {
                Some("") => return Err(bad_params("checkpoint id must be non-empty")),
                Some(id) => {
                    if s.ckpts.contains_key(id) {
                        return Err(err(format!("checkpoint '{}' already exists", id)));
                    }
                    id.to_string()
                }
                None => next_ckpt_id(&mut s),
            };
            let active = s.active.clone();
            let parent = s.branches.get(&active).map(|b| b.head.clone());
            let tree = s.cur.clone();
            s.ckpts.insert(id.clone(), Ckpt { tree, parent: parent.clone(), branch: active.clone() });
            if let Some(b) = s.branches.get_mut(&active) {
                b.head = id.clone();
            }
            Ok(json!({"ckpt_id": id, "parent_ckpt": parent, "branch": active}))
        }
        "branch.create" => {
            let mut s = ctx.lock();
            let name = opt_str(p, "name")?.ok_or_else(|| bad_params("missing 'name'"))?.to_string();
            if name.is_empty() {
                return Err(bad_params("branch name must be non-empty"));
            }
            if s.branches.contains_key(&name) {
                return Err(err(format!("branch '{}' already exists", name)));
            }
            let (tree, base) = if let Some(c) = opt_str(p, "from_ckpt")? {
                let ck = s.ckpts.get(c).ok_or_else(|| err(format!("unknown checkpoint '{}'", c)))?;
                (ck.tree.clone(), c.to_string())
            } else {
                let b = opt_str(p, "from_branch")?.map(String::from).unwrap_or_else(|| s.active.clone());
                let t = s.tree_of(&b).ok_or_else(|| err(format!("unknown branch '{}'", b)))?;
                (t, s.branches[&b].head.clone())
            };
            s.branches.insert(name.clone(), Branch { tree, head: base.clone() });
            Ok(json!({"branch": name, "base_ckpt": base}))
        }
        "branch.switch" => {
            let mut s = ctx.lock();
            let name = opt_str(p, "name")?.ok_or_else(|| bad_params("missing 'name'"))?;
            if !s.branches.contains_key(name) {
                return Err(err(format!("unknown branch '{}'", name)));
            }
            s.switch_to(name);
            Ok(json!({"active_branch": s.active, "head_ckpt": s.branches[name].head}))
        }
        "checkpoint.restore" => {
            let mut s = ctx.lock();
            let id = opt_str(p, "ckpt_id")?.ok_or_else(|| bad_params("missing 'ckpt_id'"))?.to_string();
            let (tree, parent) = s
                .ckpts
                .get(&id)
                .map(|c| (c.tree.clone(), c.parent.clone()))
                .ok_or_else(|| err(format!("unknown checkpoint '{}'", id)))?;
            let b = opt_str(p, "branch")?.map(String::from).unwrap_or_else(|| s.active.clone());
            if s.branches.contains_key(&b) {
                s.set_branch_tree(&b, tree);
                s.branches.get_mut(&b).unwrap().head = id.clone();
            } else {
                s.branches.insert(b.clone(), Branch { tree, head: id.clone() });
            }
            Ok(json!({"branch": b, "ckpt_id": id, "parent_ckpt": parent}))
        }
        "diff.list" => {
            let s = ctx.lock();
            let b = opt_str(p, "branch")?.map(String::from).unwrap_or_else(|| s.active.clone());
            let against = opt_str(p, "against")?.unwrap_or("c0");
            let new = s.tree_of(&b).ok_or_else(|| err(format!("unknown branch '{}'", b)))?;
            let old = resolve_ref(&s, against).ok_or_else(|| err(format!("unknown ref '{}'", against)))?;
            let hard = s.hardlinks;
            drop(s);
            let d = vfs::tree_diff(&old, &new, hard).sets;
            Ok(json!({"added": d.added, "modified": d.modified, "deleted": d.deleted}))
        }
        "changes.commit" => {
            let mut s = ctx.lock();
            let b = opt_str(p, "branch")?.map(String::from).unwrap_or_else(|| s.active.clone());
            let target_tree = s.tree_of(&b).ok_or_else(|| err(format!("unknown branch '{}'", b)))?;
            let base = vfs::flatten(&s.base_tree);
            let target = vfs::flatten(&target_tree);
            let host = commit::scan_host(&ctx.project).map_err(|e| err(format!("scan project: {}", e)))?;
            let conflicts = commit::conflicts(&host, &base);
            if !conflicts.is_empty() {
                return Err(RpcErr {
                    code: -32010,
                    message: format!("project-conflict: {} path(s) modified externally", conflicts.len()),
                    data: Some(json!({"type": "project-conflict", "paths": conflicts})),
                });
            }
            let d = vfs::diff(&base, &target);
            commit::commit_apply(&ctx.project, &base, &target).map_err(|e| err(format!("commit failed: {}", e)))?;
            let id = next_ckpt_id(&mut s);
            let parent = s.branches.get(&b).map(|x| x.head.clone());
            s.ckpts.insert(id.clone(), Ckpt { tree: target_tree.clone(), parent, branch: b.clone() });
            s.roots.insert(id.clone());
            s.base_ckpt = id.clone();
            s.base_tree = target_tree;
            if let Some(x) = s.branches.get_mut(&b) {
                x.head = id.clone();
            }
            Ok(json!({"committed": true, "added": d.added, "modified": d.modified, "deleted": d.deleted, "new_root_ckpt": id}))
        }
        "changes.abort" => {
            let mut s = ctx.lock();
            let branch = opt_str(p, "branch")?.map(String::from);
            let reset_all = p.get("reset_all").and_then(|v| v.as_bool()).unwrap_or(false) || branch.is_none();
            let base = s.base_tree.clone();
            let base_id = s.base_ckpt.clone();
            let reclaimed: Vec<String>;
            if reset_all {
                reclaimed = s.branches.keys().cloned().collect();
                s.switch_to("main");
                s.set_cur(base);
                s.branches.retain(|k, _| k == "main");
                if let Some(m) = s.branches.get_mut("main") {
                    m.head = base_id;
                    m.tree = Tree::new();
                }
                drop_ckpts(&mut s, |_| true);
            } else {
                let b = branch.unwrap();
                if !s.branches.contains_key(&b) {
                    return Err(err(format!("unknown branch '{}'", b)));
                }
                if b == "main" {
                    s.set_branch_tree("main", base);
                    s.branches.get_mut("main").unwrap().head = base_id;
                } else {
                    if s.active == b {
                        s.switch_to("main");
                    }
                    s.branches.remove(&b);
                }
                drop_ckpts(&mut s, |c| c.branch == b);
                reclaimed = vec![b];
            }
            drop(s);
            trim_memory();
            Ok(json!({"aborted": true, "reclaimed_branches": reclaimed}))
        }
        "session.exec" => exec::run(p, &ctx.mount, Path::new(&ctx.mount_arg), &ctx.project).map_err(|e| bad_params(e)),
        "session.stop" => Ok(json!({"stopped": true})),
        _ => Err(RpcErr { code: -32601, message: format!("method not found: {}", method), data: None }),
    }
}

fn respond(id: Value, r: Result<Value, RpcErr>) -> Value {
    match r {
        Ok(v) => json!({"jsonrpc": "2.0", "id": id, "result": v}),
        Err(e) => {
            let mut eo = json!({"code": e.code, "message": e.message});
            if let Some(d) = e.data {
                eo["data"] = d;
            }
            json!({"jsonrpc": "2.0", "id": id, "error": eo})
        }
    }
}

/// Handle one request object; returns (response if not a notification, stop requested).
fn process(ctx: &Ctx, req: &Value) -> (Option<Value>, bool) {
    let Some(obj) = req.as_object() else {
        return (Some(respond(Value::Null, Err(RpcErr { code: -32600, message: "invalid request".into(), data: None }))), false);
    };
    let id = obj.get("id").cloned();
    let method = obj.get("method").and_then(|m| m.as_str());
    let valid_id = matches!(id, None | Some(Value::Null) | Some(Value::String(_)) | Some(Value::Number(_)));
    if obj.get("jsonrpc").and_then(|v| v.as_str()) != Some("2.0") || method.is_none() || !valid_id {
        return (Some(respond(id.unwrap_or(Value::Null), Err(RpcErr { code: -32600, message: "invalid request".into(), data: None }))), false);
    }
    let method = method.unwrap();
    let params = match obj.get("params") {
        None | Some(Value::Null) => json!({}),
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => {
            return (id.map(|i| respond(i, Err(bad_params("params must be an object")))), false);
        }
    };
    let r = handle(ctx, method, &params);
    ctx.flush_inval();
    let stop = method == "session.stop" && r.is_ok();
    (id.map(|i| respond(i, r)), stop)
}

fn send(out: &mut impl Write, v: &Value) {
    let _ = writeln!(out, "{}", v);
    let _ = out.flush();
}

fn is_mounted(mount: &Path) -> bool {
    let Ok(s) = std::fs::read_to_string("/proc/self/mountinfo") else { return false };
    let want = mount.to_string_lossy().replace(' ', "\\040");
    s.lines().any(|l| l.split(' ').nth(4) == Some(want.as_str()))
}

fn unmount(sess: &mut Option<fuser::BackgroundSession>, mount: &Path) {
    if let Some(s) = sess.take() {
        drop(s);
    }
    for _ in 0..2 {
        if !is_mounted(mount) {
            return;
        }
        for bin in ["fusermount3", "fusermount"] {
            let _ = Command::new(bin).arg("-u").arg("-z").arg(mount).stderr(std::process::Stdio::null()).status();
            if !is_mounted(mount) {
                return;
            }
        }
        let _ = Command::new("umount").arg("-l").arg(mount).stderr(std::process::Stdio::null()).status();
    }
}

fn usage() -> ! {
    eprintln!("usage: delbox serve --project <abs_host_dir> --mount <abs_empty_mount_dir> [--max-ram-mb <N>]");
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
        let val = args.get(i + 1).cloned();
        match args[i].as_str() {
            "--project" => project = val,
            "--mount" => mount = val,
            "--max-ram-mb" => max_ram = val.and_then(|v| v.parse::<u64>().ok()).map(|m| m * 1024 * 1024),
            _ => usage(),
        }
        i += 2;
    }
    let (Some(project_arg), Some(mount_arg)) = (project, mount) else { usage() };
    let project = std::fs::canonicalize(&project_arg).unwrap_or_else(|e| {
        eprintln!("delbox: bad --project {}: {}", project_arg, e);
        std::process::exit(2)
    });
    let mount = std::fs::canonicalize(&mount_arg).unwrap_or_else(|e| {
        eprintln!("delbox: bad --mount {}: {}", mount_arg, e);
        std::process::exit(2)
    });

    let mut st = State::new(max_ram);
    if let Err(e) = vfs::ingest(&mut st, &project) {
        eprintln!("delbox: ingest failed: {}", e);
        std::process::exit(1);
    }
    st.ckpts.insert("c0".into(), Ckpt { tree: st.cur.clone(), parent: None, branch: "main".into() });
    st.roots.insert("c0".into());
    st.base_tree = st.cur.clone();
    st.branches.insert("main".into(), Branch { tree: Tree::new(), head: "c0".into() });
    let st = Arc::new(Mutex::new(st));

    // Kernel DAC on cached attrs (non-zero TTL): path walks over cached dentries
    // still honour directory search permission without extra upcalls.
    let opts = [fuser::MountOption::FSName("delbox".into()), fuser::MountOption::RW, fuser::MountOption::DefaultPermissions];
    let mut sess = match fuser::spawn_mount2(vfs::Fs { st: st.clone() }, &mount, &opts) {
        Ok(s) => Some(s),
        Err(e) => {
            eprintln!("delbox: mount failed: {}", e);
            std::process::exit(1);
        }
    };
    let notifier = sess.as_ref().map(|s| s.notifier());
    let ctx = Ctx { st, project, mount: mount.clone(), project_arg, mount_arg: mount_arg.clone(), notifier };

    let stdout = io::stdout();
    let mut out = stdout.lock();
    send(&mut out, &json!({"event": "ready", "mountpoint": mount_arg, "root_branch": "main", "root_ckpt": "c0"}));

    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                send(&mut out, &json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("parse error: {}", e)}}));
                continue;
            }
        };
        let mut stop = false;
        let reply = match &req {
            Value::Array(items) if !items.is_empty() => {
                let mut rs = Vec::new();
                for it in items {
                    let (r, s) = process(&ctx, it);
                    rs.extend(r);
                    stop |= s;
                }
                if rs.is_empty() { None } else { Some(Value::Array(rs)) }
            }
            _ => {
                let (r, s) = process(&ctx, &req);
                stop = s;
                r
            }
        };
        if stop {
            unmount(&mut sess, &mount);
        }
        if let Some(r) = reply {
            send(&mut out, &r);
        }
        if stop {
            std::process::exit(0);
        }
    }
    unmount(&mut sess, &mount);
    std::process::exit(0);
}
