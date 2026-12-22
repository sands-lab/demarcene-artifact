//! Host-side project access. `scan_host` is read-only; every host mutation lives in
//! `commit_apply` (and its `commit_*` helpers), which only `changes.commit` invokes.

use crate::vfs::{ent_eq, Ent, Flat};
use std::ffi::OsStr;
use std::fs;
use std::io::{self, ErrorKind};
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Read-only snapshot of the host project tree.
pub fn scan_host(root: &Path) -> io::Result<Flat> {
    let mut out = Flat::new();
    scan_dir(root, &mut Vec::new(), &mut out)?;
    Ok(out)
}

fn scan_dir(dir: &Path, prefix: &mut Vec<u8>, out: &mut Flat) -> io::Result<()> {
    for e in fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        let md = fs::symlink_metadata(&p)?;
        let plen = prefix.len();
        if plen > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(e.file_name().as_bytes());
        let ft = md.file_type();
        let perm = (md.mode() & 0o7777) as u16;
        if ft.is_dir() {
            out.insert(prefix.clone(), Ent::Dir(perm));
            scan_dir(&p, prefix, out)?;
        } else if ft.is_file() {
            out.insert(prefix.clone(), Ent::File(Arc::new(fs::read(&p)?), perm));
        } else if ft.is_symlink() {
            out.insert(prefix.clone(), Ent::Link(Arc::new(fs::read_link(&p)?.into_os_string().into_vec())));
        }
        prefix.truncate(plen);
    }
    Ok(())
}

/// Paths where the host differs from the base snapshot (external modification).
pub fn conflicts(host: &Flat, base: &Flat) -> Vec<String> {
    let mut v: Vec<String> = Vec::new();
    for (p, e) in host {
        match base.get(p) {
            Some(b) if ent_eq(b, e, false) => {}
            _ => v.push(String::from_utf8_lossy(p).into_owned()),
        }
    }
    for p in base.keys() {
        if !host.contains_key(p) {
            v.push(String::from_utf8_lossy(p).into_owned());
        }
    }
    v.sort();
    v.dedup();
    v
}

fn ignore_missing(r: io::Result<()>) -> io::Result<()> {
    match r {
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        r => r,
    }
}

fn commit_set_perm(path: &Path, perm: u16) -> io::Result<()> {
    fs::set_permissions(path, fs::Permissions::from_mode(perm as u32))
}

fn commit_write_file(path: &Path, data: &[u8]) -> io::Result<()> {
    match fs::write(path, data) {
        Err(e) if e.kind() == ErrorKind::PermissionDenied => {
            commit_set_perm(path, 0o600)?;
            fs::write(path, data)
        }
        r => r,
    }
}

fn commit_remove(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(md) if md.is_dir() => ignore_missing(fs::remove_dir_all(path)),
        Ok(_) => ignore_missing(fs::remove_file(path)),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e),
    }
}

/// Apply the `base -> target` delta onto the host project directory.
pub fn commit_apply(root: &Path, base: &Flat, target: &Flat) -> io::Result<()> {
    let full = |p: &[u8]| -> PathBuf { root.join(OsStr::from_bytes(p)) };
    // Deletions and kind changes, deepest paths first.
    for (p, e) in base.iter().rev() {
        let keep = match (e, target.get(p)) {
            (Ent::Dir(_), Some(Ent::Dir(_))) => true,
            (Ent::File(..), Some(Ent::File(..))) => true,
            (Ent::Link(_), Some(Ent::Link(_))) => true,
            _ => false,
        };
        if !keep {
            commit_remove(&full(p))?;
        }
    }
    // Creations and modifications, parents first.
    let mut dir_perms = Vec::new();
    for (p, t) in target {
        let path = full(p);
        let old = base.get(p);
        match t {
            Ent::Dir(perm) => {
                match fs::create_dir(&path) {
                    Err(e) if e.kind() != ErrorKind::AlreadyExists => return Err(e),
                    _ => {}
                }
                if !matches!(old, Some(Ent::Dir(op)) if op == perm) {
                    dir_perms.push((path, *perm));
                }
            }
            Ent::File(data, perm) => {
                let same_content = matches!(old, Some(o @ Ent::File(..)) if ent_eq(o, t, false));
                if !same_content {
                    commit_write_file(&path, data)?;
                }
                if !matches!(old, Some(Ent::File(_, op)) if op == perm) || !same_content {
                    commit_set_perm(&path, *perm)?;
                }
            }
            Ent::Link(l) => {
                if !matches!(old, Some(o @ Ent::Link(_)) if ent_eq(o, t, false)) {
                    commit_remove(&path)?;
                    std::os::unix::fs::symlink(OsStr::from_bytes(l), &path)?;
                }
            }
        }
    }
    for (path, perm) in dir_perms.into_iter().rev() {
        commit_set_perm(&path, perm)?;
    }
    Ok(())
}
