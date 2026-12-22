//! `changes.commit`: the ONLY place that mutates the host `<project>` directory.

use crate::vfs::{diff, listing, same_content, same_kind, Ckpt, Kind, Node, State};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub enum CommitError {
    Conflict(Vec<String>),
    Other(String),
}

enum HostEnt {
    File(Vec<u8>, u32),
    Link(Vec<u8>),
    Dir,
}

fn commit_scan_host(root: &Path, rel: &mut Vec<u8>, out: &mut BTreeMap<Vec<u8>, HostEnt>) -> io::Result<()> {
    let dir = if rel.is_empty() { root.to_path_buf() } else { root.join(OsStr::from_bytes(rel)) };
    for e in fs::read_dir(&dir)? {
        let e = e?;
        let len = rel.len();
        if len > 0 {
            rel.push(b'/');
        }
        rel.extend_from_slice(e.file_name().as_bytes());
        let p = e.path();
        let md = fs::symlink_metadata(&p)?;
        let ft = md.file_type();
        if ft.is_dir() {
            out.insert(rel.clone(), HostEnt::Dir);
            commit_scan_host(root, rel, out)?;
        } else if ft.is_symlink() {
            out.insert(rel.clone(), HostEnt::Link(fs::read_link(&p)?.as_os_str().as_bytes().to_vec()));
        } else if ft.is_file() {
            out.insert(rel.clone(), HostEnt::File(fs::read(&p)?, md.mode() & 0o7777));
        }
        rel.truncate(len);
    }
    Ok(())
}

fn commit_host_matches(h: &HostEnt, n: &Node) -> bool {
    match (h, &n.kind) {
        (HostEnt::File(d, m), Kind::File(x)) => d.as_slice() == x.as_slice() && *m == n.perm,
        (HostEnt::Link(t), Kind::Link(x)) => t.as_slice() == x.as_slice(),
        (HostEnt::Dir, Kind::Dir(_)) => true,
        _ => false,
    }
}

fn commit_ignore_missing(r: io::Result<()>) -> io::Result<()> {
    match r {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        x => x,
    }
}

fn commit_apply(project: &Path, base: &BTreeMap<Vec<u8>, Arc<Node>>, new: &BTreeMap<Vec<u8>, Arc<Node>>) -> io::Result<()> {
    let hp = |p: &[u8]| -> PathBuf { project.join(OsStr::from_bytes(p)) };
    // Deletions (children before parents).
    for (p, bn) in base.iter().rev() {
        let keep = new.get(p).map_or(false, |nn| same_kind(bn, nn));
        if keep {
            continue;
        }
        let path = hp(p);
        if bn.is_dir() {
            commit_ignore_missing(fs::remove_dir_all(&path))?;
        } else {
            commit_ignore_missing(fs::remove_file(&path))?;
        }
    }
    // Creations / updates (parents before children).
    let mut dir_perms: Vec<(PathBuf, u32)> = Vec::new();
    for (p, nn) in new.iter() {
        let path = hp(p);
        let bn = base.get(p).filter(|b| same_kind(b, nn));
        match &nn.kind {
            Kind::Dir(_) => {
                if bn.is_none() {
                    match fs::create_dir(&path) {
                        Err(e) if e.kind() != io::ErrorKind::AlreadyExists => return Err(e),
                        _ => {}
                    }
                }
                if bn.map_or(true, |b| b.perm != nn.perm) {
                    dir_perms.push((path, nn.perm));
                }
            }
            Kind::File(d) => {
                if bn.map_or(false, |b| same_content(b, nn)) {
                    continue;
                }
                let content_same = matches!(bn.map(|b| &b.kind), Some(Kind::File(x)) if Arc::ptr_eq(x, d) || x == d);
                if !content_same {
                    commit_ignore_missing(fs::remove_file(&path))?;
                    fs::write(&path, d.as_slice())?;
                }
                fs::set_permissions(&path, fs::Permissions::from_mode(nn.perm))?;
            }
            Kind::Link(t) => {
                if bn.map_or(false, |b| same_content(b, nn)) {
                    continue;
                }
                commit_ignore_missing(fs::remove_file(&path))?;
                std::os::unix::fs::symlink(OsStr::from_bytes(t), &path)?;
            }
        }
    }
    for (path, perm) in dir_perms.iter().rev() {
        fs::set_permissions(path, fs::Permissions::from_mode(*perm))?;
    }
    Ok(())
}

pub fn commit_changes(st: &mut State, branch: &str) -> Result<Value, CommitError> {
    let tree = st.tree_of(branch).ok_or_else(|| CommitError::Other(format!("no such branch: {branch}")))?;
    let base_tree = st.base_tree();
    let base_all = listing(&base_tree, true);

    // Conflict detection: host must still equal the base snapshot.
    let mut host = BTreeMap::new();
    commit_scan_host(&st.project, &mut Vec::new(), &mut host)
        .map_err(|e| CommitError::Other(format!("failed to scan project: {e}")))?;
    let mut conflicts: BTreeSet<Vec<u8>> = BTreeSet::new();
    for (p, h) in host.iter() {
        match base_all.get(p) {
            Some(n) if commit_host_matches(h, n) => {}
            _ => {
                conflicts.insert(p.clone());
            }
        }
    }
    for p in base_all.keys() {
        if !host.contains_key(p) {
            conflicts.insert(p.clone());
        }
    }
    drop(host);
    if !conflicts.is_empty() {
        return Err(CommitError::Conflict(
            conflicts.iter().map(|p| String::from_utf8_lossy(p).into_owned()).collect(),
        ));
    }

    let d = diff(&base_tree, &tree, !st.hardlinks);
    let new_all = listing(&tree, true);
    commit_apply(&st.project, &base_all, &new_all)
        .map_err(|e| CommitError::Other(format!("commit failed: {e}")))?;

    let id = st.next_ckpt_id();
    let parent = st.head(branch);
    st.ckpts.insert(
        id.clone(),
        Ckpt { tree, parent: Some(parent), branch: branch.to_string(), root: true },
    );
    st.base = id.clone();
    if let Some(b) = st.branches.get_mut(branch) {
        b.head = id.clone();
    }
    Ok(json!({
        "committed": true,
        "added": d.added,
        "modified": d.modified,
        "deleted": d.deleted,
        "new_root_ckpt": id,
    }))
}
