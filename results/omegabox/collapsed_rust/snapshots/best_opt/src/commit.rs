//! `changes.commit`: conflict detection against the base snapshot and the only
//! code path in OmegaBox that mutates the host filesystem.

use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::sync::Arc;

use serde_json::json;

use crate::fs::{diff_maps, flatten, same_ent, Ckpt, Ent, FlatMap, State};
use crate::{RpcErr, RpcResult};

/// Read-only scan of the host project into the same flat form as a tree.
fn commit_scan_host(root: &Path) -> io::Result<FlatMap> {
    let mut out = FlatMap::new();
    commit_scan_rec(root, "", &mut out)?;
    Ok(out)
}

fn commit_scan_rec(dir: &Path, prefix: &str, out: &mut FlatMap) -> io::Result<()> {
    for e in std::fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        let md = std::fs::symlink_metadata(&p)?;
        let nm = String::from_utf8_lossy(e.file_name().as_bytes()).into_owned();
        let rel = if prefix.is_empty() { nm } else { format!("{prefix}/{nm}") };
        let ft = md.file_type();
        if ft.is_dir() {
            out.insert(rel.clone(), Ent::Dir((md.mode() & 0o7777) as u16));
            commit_scan_rec(&p, &rel, out)?;
        } else if ft.is_file() {
            out.insert(rel, Ent::File(Arc::new(std::fs::read(&p)?), (md.mode() & 0o7777) as u16));
        } else if ft.is_symlink() {
            let t = std::fs::read_link(&p)?;
            out.insert(rel, Ent::Link(Arc::from(t.as_os_str().as_bytes())));
        }
    }
    Ok(())
}

fn commit_conflicts(base: &FlatMap, host: &FlatMap) -> Vec<String> {
    let mut paths = std::collections::BTreeSet::new();
    for (p, e) in base {
        if matches!(e, Ent::Dir(_)) {
            continue;
        }
        match host.get(p) {
            Some(h) if same_ent(e, h) => {}
            _ => {
                paths.insert(p.clone());
            }
        }
    }
    for (p, h) in host {
        if matches!(h, Ent::Dir(_)) {
            continue;
        }
        match base.get(p) {
            Some(e) if !matches!(e, Ent::Dir(_)) => {}
            _ => {
                paths.insert(p.clone());
            }
        }
    }
    paths.into_iter().collect()
}

fn commit_remove_any(p: &Path) -> io::Result<()> {
    match std::fs::symlink_metadata(p) {
        Ok(md) if md.is_dir() => std::fs::remove_dir_all(p),
        Ok(_) => std::fs::remove_file(p),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

fn commit_write_file(p: &Path, data: &[u8], perm: u16) -> io::Result<()> {
    if let Ok(md) = std::fs::symlink_metadata(p) {
        if !md.is_file() {
            commit_remove_any(p)?;
        }
    }
    if let Err(e) = std::fs::write(p, data) {
        if e.kind() != io::ErrorKind::PermissionDenied {
            return Err(e);
        }
        std::fs::set_permissions(p, std::fs::Permissions::from_mode(0o600))?;
        std::fs::write(p, data)?;
    }
    std::fs::set_permissions(p, std::fs::Permissions::from_mode(perm as u32))
}

fn commit_apply(root: &Path, base: &FlatMap, new: &FlatMap) -> io::Result<()> {
    let kind_kept = |p: &String, e: &Ent| match (e, new.get(p)) {
        (Ent::Dir(_), Some(Ent::Dir(_))) => true,
        (Ent::File(..), Some(Ent::File(..))) => true,
        (Ent::Link(_), Some(Ent::Link(_))) => true,
        _ => false,
    };
    // 1. Deletions: non-directories first, then directories deepest-first.
    for (p, e) in base {
        if !matches!(e, Ent::Dir(_)) && !kind_kept(p, e) {
            commit_remove_any(&root.join(p))?;
        }
    }
    for (p, e) in base.iter().rev() {
        if matches!(e, Ent::Dir(_)) && !kind_kept(p, e) {
            commit_remove_any(&root.join(p))?;
        }
    }
    // 2. New directories (parents sort before children).
    for (p, e) in new {
        if let Ent::Dir(_) = e {
            let fp = root.join(p);
            match std::fs::symlink_metadata(&fp) {
                Ok(md) if md.is_dir() => {}
                Ok(_) => {
                    commit_remove_any(&fp)?;
                    std::fs::create_dir_all(&fp)?;
                }
                Err(_) => std::fs::create_dir_all(&fp)?,
            }
        }
    }
    // 3. Files and symlinks.
    for (p, e) in new {
        let old = base.get(p);
        let fp = root.join(p);
        match e {
            Ent::File(d, perm) => match old {
                Some(Ent::File(od, operm)) if Arc::ptr_eq(od, d) || od == d => {
                    if operm != perm {
                        std::fs::set_permissions(&fp, std::fs::Permissions::from_mode(*perm as u32))?;
                    }
                }
                _ => commit_write_file(&fp, d, *perm)?,
            },
            Ent::Link(t) => {
                if let Some(o) = old {
                    if same_ent(o, e) {
                        continue;
                    }
                }
                commit_remove_any(&fp)?;
                std::os::unix::fs::symlink(std::ffi::OsStr::from_bytes(t), &fp)?;
            }
            Ent::Dir(_) => {}
        }
    }
    // 4. Directory modes last (deepest first) so read-only dirs don't block writes.
    for (p, e) in new.iter().rev() {
        if let Ent::Dir(perm) = e {
            let changed = !matches!(base.get(p), Some(Ent::Dir(op)) if op == perm);
            if changed {
                std::fs::set_permissions(root.join(p), std::fs::Permissions::from_mode(*perm as u32))?;
            }
        }
    }
    Ok(())
}

pub fn commit_changes(st: &mut State, branch: Option<&str>) -> RpcResult {
    let b = branch.unwrap_or(st.active.as_str()).to_string();
    let new_tree = st.branch_tree(&b).ok_or_else(|| RpcErr::new(format!("unknown branch: {b}")))?;
    let base_tree = st
        .ckpts
        .get(&st.base_ckpt)
        .ok_or_else(|| RpcErr::new("base checkpoint missing"))?
        .tree
        .clone();
    let base_map = flatten(&base_tree);
    let host_map = commit_scan_host(&st.project).map_err(|e| RpcErr::new(format!("cannot scan project: {e}")))?;
    let conflicts = commit_conflicts(&base_map, &host_map);
    if !conflicts.is_empty() {
        return Err(RpcErr::with(
            format!("project-conflict: {} path(s) modified externally since base snapshot", conflicts.len()),
            json!({"type": "project-conflict", "paths": conflicts}),
        ));
    }
    let new_map = flatten(&new_tree);
    commit_apply(&st.project, &base_map, &new_map).map_err(|e| RpcErr::new(format!("commit failed: {e}")))?;
    let (added, modified, deleted) = diff_maps(&base_map, &new_map);
    let id = st.auto_ckpt_id();
    let parent = st.head_of(&b);
    st.ckpts.insert(id.clone(), Ckpt { tree: new_tree, parent: Some(parent), branch: b.clone() });
    st.roots.insert(id.clone());
    st.base_ckpt = id.clone();
    if let Some(br) = st.branches.get_mut(&b) {
        br.head = id.clone();
    }
    Ok(json!({
        "committed": true,
        "added": added,
        "modified": modified,
        "deleted": deleted,
        "new_root_ckpt": id,
    }))
}
