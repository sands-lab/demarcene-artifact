//! In-memory copy-on-write inode store, FUSE adapter and DeltaTree control plane.
//!
//! Every branch / checkpoint is a `Table`: a two-level persistent array of
//! `Arc<Inode>` indexed by a globally unique inode number.  Snapshots are O(1)
//! `Arc` clones; the first mutation after a snapshot copies one top-level
//! vector of chunk pointers plus the touched 64-slot chunk and inode.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime};

use fuser::{
    FileAttr, FileType, Filesystem, ReplyAttr, ReplyCreate, ReplyData, ReplyDirectory, ReplyEmpty,
    ReplyEntry, ReplyOpen, ReplyStatfs, ReplyWrite, Request, TimeOrNow,
};
use libc::{
    EACCES, EEXIST, EINVAL, EISDIR, ENAMETOOLONG, ENOENT, ENOSPC, ENOTDIR, ENOTEMPTY, EPERM, O_ACCMODE,
    O_APPEND, O_EXCL, O_RDONLY, O_TRUNC,
};
use serde_json::{json, Value};

use crate::{RpcErr, RpcResult};

pub const ROOT: u64 = 1;
const CHUNK: usize = 64;
const TTL: Duration = Duration::from_secs(0);
const FOPEN_DIRECT_IO: u32 = 1;
const RENAME_NOREPLACE: u32 = 1;
const RENAME_EXCHANGE: u32 = 2;
const NAME_MAX: usize = 255;
const MAY_R: u16 = 4;
const MAY_W: u16 = 2;
const MAY_X: u16 = 1;

#[derive(Clone)]
pub enum Kind {
    File(Arc<Vec<u8>>),
    Dir(Arc<BTreeMap<Vec<u8>, u64>>),
    Link(Arc<[u8]>),
}

#[derive(Clone)]
pub struct Inode {
    pub kind: Kind,
    pub perm: u16,
    pub nlink: u32,
    pub uid: u32,
    pub gid: u32,
    pub atime: SystemTime,
    pub mtime: SystemTime,
    pub ctime: SystemTime,
    pub parent: u64,
    /// Ever hard-linked: `parent` may not name every containing directory.
    pub hard: bool,
}

impl Inode {
    fn is_dir(&self) -> bool {
        matches!(self.kind, Kind::Dir(_))
    }
}

type Chunk = Vec<Option<Arc<Inode>>>;

/// Persistent inode table (structural sharing between snapshots).
#[derive(Clone, Default)]
pub struct Table {
    chunks: Arc<Vec<Arc<Chunk>>>,
}

impl Table {
    pub fn get(&self, ino: u64) -> Option<&Arc<Inode>> {
        let i = ino as usize;
        self.chunks.get(i / CHUNK).and_then(|c| c[i % CHUNK].as_ref())
    }

    pub fn get_mut(&mut self, ino: u64) -> Option<&mut Inode> {
        self.get(ino)?;
        let i = ino as usize;
        let chunks = Arc::make_mut(&mut self.chunks);
        let c = Arc::make_mut(&mut chunks[i / CHUNK]);
        c[i % CHUNK].as_mut().map(Arc::make_mut)
    }

    pub fn insert(&mut self, ino: u64, n: Inode) {
        let i = ino as usize;
        let chunks = Arc::make_mut(&mut self.chunks);
        while chunks.len() <= i / CHUNK {
            chunks.push(Arc::new(vec![None; CHUNK]));
        }
        Arc::make_mut(&mut chunks[i / CHUNK])[i % CHUNK] = Some(Arc::new(n));
    }

    pub fn remove(&mut self, ino: u64) {
        if self.get(ino).is_none() {
            return;
        }
        let i = ino as usize;
        let chunks = Arc::make_mut(&mut self.chunks);
        Arc::make_mut(&mut chunks[i / CHUNK])[i % CHUNK] = None;
    }

    pub fn ptr_eq(&self, o: &Table) -> bool {
        Arc::ptr_eq(&self.chunks, &o.chunks)
    }
}

// ---------------------------------------------------------------------------
// Structural flattening / diff
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum Ent {
    File(Arc<Vec<u8>>, u16),
    Link(Arc<[u8]>),
    Dir(u16),
}

pub type FlatMap = BTreeMap<String, Ent>;

pub fn flatten(t: &Table) -> FlatMap {
    let mut out = BTreeMap::new();
    flatten_rec(t, ROOT, "", &mut out, 0);
    out
}

fn flatten_rec(t: &Table, ino: u64, prefix: &str, out: &mut FlatMap, depth: usize) {
    if depth > 4096 {
        return;
    }
    let Some(n) = t.get(ino) else { return };
    let Kind::Dir(m) = &n.kind else { return };
    for (name, &c) in m.iter() {
        let nm = String::from_utf8_lossy(name);
        let p = if prefix.is_empty() { nm.into_owned() } else { format!("{prefix}/{nm}") };
        let Some(cn) = t.get(c) else { continue };
        match &cn.kind {
            Kind::File(d) => {
                out.insert(p, Ent::File(d.clone(), cn.perm));
            }
            Kind::Link(l) => {
                out.insert(p, Ent::Link(l.clone()));
            }
            Kind::Dir(_) => {
                out.insert(p.clone(), Ent::Dir(cn.perm));
                flatten_rec(t, c, &p, out, depth + 1);
            }
        }
    }
}

pub fn same_ent(a: &Ent, b: &Ent) -> bool {
    match (a, b) {
        (Ent::File(x, pm), Ent::File(y, pn)) => pm == pn && (Arc::ptr_eq(x, y) || x == y),
        (Ent::Link(x), Ent::Link(y)) => x == y,
        (Ent::Dir(_), Ent::Dir(_)) => true,
        _ => false,
    }
}

/// (added, modified, deleted) over regular files and symlinks, sorted.
pub fn diff_maps(a: &FlatMap, b: &FlatMap) -> (Vec<String>, Vec<String>, Vec<String>) {
    let (mut added, mut modified, mut deleted) = (vec![], vec![], vec![]);
    for (p, eb) in b {
        if matches!(eb, Ent::Dir(_)) {
            continue;
        }
        match a.get(p) {
            None | Some(Ent::Dir(_)) => added.push(p.clone()),
            Some(ea) => {
                if !same_ent(ea, eb) {
                    modified.push(p.clone())
                }
            }
        }
    }
    for (p, ea) in a {
        if matches!(ea, Ent::Dir(_)) {
            continue;
        }
        match b.get(p) {
            None | Some(Ent::Dir(_)) => deleted.push(p.clone()),
            _ => {}
        }
    }
    (added, modified, deleted)
}

type DiffSets = (Vec<String>, Vec<String>, Vec<String>);

/// Structural diff: only directories on the ancestor chain of an inode whose
/// `Arc` differs between the two tables are visited, so cost is O(delta * depth).
pub fn diff_tables(a: &Table, b: &Table) -> DiffSets {
    if a.ptr_eq(b) {
        return (vec![], vec![], vec![]);
    }
    let Some(marked) = dirty_dirs(a, b) else {
        return diff_maps(&flatten(a), &flatten(b));
    };
    let mut out = (vec![], vec![], vec![]);
    diff_dir(a, b, &marked, ROOT, ROOT, "", &mut out, 0);
    out.0.sort();
    out.1.sort();
    out.2.sort();
    out
}

/// Directories (in either table) that may contain a change; `None` if a changed
/// inode was ever hard-linked (parent pointers are then not authoritative).
fn dirty_dirs(a: &Table, b: &Table) -> Option<HashSet<u64>> {
    let (ca, cb) = (&a.chunks, &b.chunks);
    let mut marked = HashSet::new();
    for ci in 0..ca.len().max(cb.len()) {
        let (x, y) = (ca.get(ci), cb.get(ci));
        if let (Some(x), Some(y)) = (x, y) {
            if Arc::ptr_eq(x, y) {
                continue;
            }
        }
        for si in 0..CHUNK {
            let sa = x.and_then(|c| c[si].as_ref());
            let sb = y.and_then(|c| c[si].as_ref());
            let same = match (sa, sb) {
                (Some(p), Some(q)) => Arc::ptr_eq(p, q),
                (None, None) => true,
                _ => false,
            };
            if same {
                continue;
            }
            let ino = (ci * CHUNK + si) as u64;
            for (t, n) in [(a, sa), (b, sb)] {
                let Some(n) = n else { continue };
                if n.hard {
                    return None;
                }
                if n.is_dir() {
                    marked.insert(ino);
                }
                let mut p = n.parent;
                for _ in 0..4096 {
                    marked.insert(p);
                    match t.get(p) {
                        Some(pn) if p != ROOT && pn.parent != p => p = pn.parent,
                        _ => break,
                    }
                }
            }
        }
    }
    Some(marked)
}

fn join_path(prefix: &str, name: &[u8]) -> String {
    let nm = String::from_utf8_lossy(name);
    if prefix.is_empty() {
        nm.into_owned()
    } else {
        format!("{prefix}/{nm}")
    }
}

fn leaf_same(x: &Inode, y: &Inode) -> bool {
    match (&x.kind, &y.kind) {
        (Kind::File(d), Kind::File(e)) => x.perm == y.perm && (Arc::ptr_eq(d, e) || d == e),
        (Kind::Link(s), Kind::Link(t)) => s == t,
        _ => false,
    }
}

/// Push every regular file / symlink at or beneath `n` (path `p`) into `out`.
fn diff_all(t: &Table, n: &Inode, p: String, out: &mut Vec<String>, depth: usize) {
    match &n.kind {
        Kind::Dir(m) => {
            if depth > 4096 {
                return;
            }
            for (name, &c) in m.iter() {
                if let Some(cn) = t.get(c) {
                    diff_all(t, cn, join_path(&p, name), out, depth + 1);
                }
            }
        }
        _ => out.push(p),
    }
}

#[allow(clippy::too_many_arguments)]
fn diff_dir(a: &Table, b: &Table, marked: &HashSet<u64>, ai: u64, bi: u64, prefix: &str, out: &mut DiffSets, depth: usize) {
    if depth > 4096 {
        return;
    }
    let (Some(an), Some(bn)) = (a.get(ai), b.get(bi)) else { return };
    if ai == bi && Arc::ptr_eq(an, bn) && !marked.contains(&ai) {
        return;
    }
    let (Kind::Dir(am), Kind::Dir(bm)) = (&an.kind, &bn.kind) else { return };
    for (name, &bc) in bm.iter() {
        let Some(bcn) = b.get(bc) else { continue };
        let p = join_path(prefix, name);
        match am.get(name).and_then(|&ac| a.get(ac).map(|n| (ac, n))) {
            None => diff_all(b, bcn, p, &mut out.0, depth + 1),
            Some((ac, acn)) => match (acn.is_dir(), bcn.is_dir()) {
                (true, true) => diff_dir(a, b, marked, ac, bc, &p, out, depth + 1),
                (true, false) => {
                    diff_all(a, acn, p.clone(), &mut out.2, depth + 1);
                    out.0.push(p);
                }
                (false, true) => {
                    out.2.push(p.clone());
                    diff_all(b, bcn, p, &mut out.0, depth + 1);
                }
                (false, false) => {
                    if !(Arc::ptr_eq(acn, bcn) || leaf_same(acn, bcn)) {
                        out.1.push(p);
                    }
                }
            },
        }
    }
    for (name, &ac) in am.iter() {
        if bm.get(name).and_then(|&bc| b.get(bc)).is_some() {
            continue;
        }
        if let Some(acn) = a.get(ac) {
            diff_all(a, acn, join_path(prefix, name), &mut out.2, depth + 1);
        }
    }
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------

pub struct Branch {
    pub tree: Table,
    pub head: String,
}

pub struct Ckpt {
    pub tree: Table,
    #[allow(dead_code)]
    pub parent: Option<String>,
    pub branch: String,
}

struct Handle {
    ino: u64,
    append: bool,
}

type DirList = Arc<Vec<(u64, FileType, Vec<u8>)>>;

pub struct State {
    pub mount: String,
    pub mount_canon: String,
    pub project: PathBuf,
    /// Live tree of the active branch (the entry in `branches` is empty while active).
    pub tree: Table,
    pub next_ino: u64,
    pub active: String,
    pub branches: BTreeMap<String, Branch>,
    pub ckpts: BTreeMap<String, Ckpt>,
    pub base_ckpt: String,
    pub roots: BTreeSet<String>,
    pub ckpt_seq: u64,
    handles: HashMap<u64, Handle>,
    next_fh: u64,
    open_count: HashMap<u64, u32>,
    orphans: HashMap<u64, Arc<Inode>>,
    dirs: HashMap<u64, DirList>,
    pub max_ram: Option<u64>,
    ram_base: Cell<u64>,
    ram_pending: Cell<u64>,
    ram_calls: Cell<u64>,
    pub uid: u32,
    pub gid: u32,
    /// Supplementary groups of this process (FUSE requests carry only the primary gid).
    groups: Vec<u32>,
}

fn supplementary_groups() -> Vec<u32> {
    let n = unsafe { libc::getgroups(0, std::ptr::null_mut()) };
    let mut v: Vec<libc::gid_t> = vec![0; n.max(0) as usize];
    let n = unsafe { libc::getgroups(v.len() as libc::c_int, v.as_mut_ptr()) };
    v.truncate(n.max(0) as usize);
    v
}

pub fn rss_bytes() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: u64 = s.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    pages * if ps > 0 { ps as u64 } else { 4096 }
}

pub fn mkattr(ino: u64, n: &Inode) -> FileAttr {
    let (kind, size) = match &n.kind {
        Kind::File(d) => (FileType::RegularFile, d.len() as u64),
        Kind::Dir(_) => (FileType::Directory, 4096),
        Kind::Link(t) => (FileType::Symlink, t.len() as u64),
    };
    FileAttr {
        ino,
        size,
        blocks: (size + 511) / 512,
        atime: n.atime,
        mtime: n.mtime,
        ctime: n.ctime,
        crtime: n.ctime,
        kind,
        perm: n.perm,
        nlink: n.nlink,
        uid: n.uid,
        gid: n.gid,
        rdev: 0,
        blksize: 4096,
        flags: 0,
    }
}

fn ftype(n: &Inode) -> FileType {
    match n.kind {
        Kind::File(_) => FileType::RegularFile,
        Kind::Dir(_) => FileType::Directory,
        Kind::Link(_) => FileType::Symlink,
    }
}

fn check_name(name: &[u8]) -> Result<(), i32> {
    if name.len() > NAME_MAX {
        Err(ENAMETOOLONG)
    } else if name.is_empty() || name.contains(&b'/') {
        Err(EINVAL)
    } else {
        Ok(())
    }
}

fn set_len(d: &mut Arc<Vec<u8>>, sz: usize) {
    if d.len() == sz {
        return;
    }
    if sz < d.len() && Arc::get_mut(d).is_none() {
        *d = Arc::new(d[..sz].to_vec());
    } else {
        Arc::make_mut(d).resize(sz, 0);
    }
}

fn systime(md: &std::fs::Metadata) -> SystemTime {
    md.modified().unwrap_or_else(|_| SystemTime::now())
}

fn ingest_rec(t: &mut Table, next: &mut u64, path: &Path, ino: u64, parent: u64, md: &std::fs::Metadata) -> std::io::Result<()> {
    let mut children = BTreeMap::new();
    let mut subdirs = 0u32;
    let mut entries: Vec<_> = std::fs::read_dir(path)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for e in entries {
        let p = e.path();
        let cmd = std::fs::symlink_metadata(&p)?;
        let ft = cmd.file_type();
        let c = *next;
        let mk = |kind: Kind| Inode {
            kind,
            perm: (cmd.mode() & 0o7777) as u16,
            nlink: 1,
            uid: cmd.uid(),
            gid: cmd.gid(),
            atime: systime(&cmd),
            mtime: systime(&cmd),
            ctime: systime(&cmd),
            parent: ino,
            hard: false,
        };
        if ft.is_dir() {
            *next += 1;
            ingest_rec(t, next, &p, c, ino, &cmd)?;
            subdirs += 1;
        } else if ft.is_file() {
            *next += 1;
            t.insert(c, mk(Kind::File(Arc::new(std::fs::read(&p)?))));
        } else if ft.is_symlink() {
            *next += 1;
            let tgt = std::fs::read_link(&p)?;
            t.insert(c, mk(Kind::Link(Arc::from(tgt.as_os_str().as_bytes()))));
        } else {
            continue;
        }
        children.insert(e.file_name().as_bytes().to_vec(), c);
    }
    t.insert(
        ino,
        Inode {
            kind: Kind::Dir(Arc::new(children)),
            perm: (md.permissions().mode() & 0o7777) as u16,
            nlink: 2 + subdirs,
            uid: md.uid(),
            gid: md.gid(),
            atime: systime(md),
            mtime: systime(md),
            ctime: systime(md),
            parent,
            hard: false,
        },
    );
    Ok(())
}

pub enum Resolved {
    Found(u64, Vec<Vec<u8>>),
    Missing(u64, Vec<u8>),
}

fn comps(s: &[u8]) -> Vec<Vec<u8>> {
    s.split(|&b| b == b'/').filter(|c| !c.is_empty()).map(|c| c.to_vec()).collect()
}

impl State {
    pub fn new(project: PathBuf, mount: String, mount_canon: String, max_ram: Option<u64>) -> std::io::Result<State> {
        let md = std::fs::metadata(&project)?;
        let mut tree = Table::default();
        let mut next = ROOT + 1;
        ingest_rec(&mut tree, &mut next, &project, ROOT, ROOT, &md)?;
        let mut ckpts = BTreeMap::new();
        ckpts.insert("c0".to_string(), Ckpt { tree: tree.clone(), parent: None, branch: "main".into() });
        let mut branches = BTreeMap::new();
        branches.insert("main".to_string(), Branch { tree: Table::default(), head: "c0".into() });
        let mut roots = BTreeSet::new();
        roots.insert("c0".to_string());
        Ok(State {
            mount,
            mount_canon,
            project,
            tree,
            next_ino: next,
            active: "main".into(),
            branches,
            ckpts,
            base_ckpt: "c0".into(),
            roots,
            ckpt_seq: 0,
            handles: HashMap::new(),
            next_fh: 1,
            open_count: HashMap::new(),
            orphans: HashMap::new(),
            dirs: HashMap::new(),
            max_ram,
            ram_base: Cell::new(0),
            ram_pending: Cell::new(0),
            ram_calls: Cell::new(0),
            uid: unsafe { libc::geteuid() },
            gid: unsafe { libc::getegid() },
            groups: supplementary_groups(),
        })
    }

    // ----- inode access ---------------------------------------------------

    pub fn node(&self, ino: u64) -> Result<&Arc<Inode>, i32> {
        self.tree.get(ino).or_else(|| self.orphans.get(&ino)).ok_or(ENOENT)
    }

    pub fn node_mut(&mut self, ino: u64) -> Result<&mut Inode, i32> {
        if self.tree.get(ino).is_some() {
            return Ok(self.tree.get_mut(ino).unwrap());
        }
        match self.orphans.get_mut(&ino) {
            Some(a) => Ok(Arc::make_mut(a)),
            None => Err(ENOENT),
        }
    }

    pub fn attr(&self, ino: u64) -> Result<FileAttr, i32> {
        Ok(mkattr(ino, self.node(ino)?))
    }

    fn children(&self, ino: u64) -> Result<&Arc<BTreeMap<Vec<u8>, u64>>, i32> {
        match &self.node(ino)?.kind {
            Kind::Dir(m) => Ok(m),
            _ => Err(ENOTDIR),
        }
    }

    fn is_dir(&self, ino: u64) -> bool {
        self.node(ino).map(|n| n.is_dir()).unwrap_or(false)
    }

    // ----- permission checks ------------------------------------------------
    // The mount runs without kernel `default_permissions`: at TTL 0 that would
    // cost an extra GETATTR round trip per path component and per open.

    fn in_group(&self, uid: u32, gid: u32, g: u32) -> bool {
        gid == g || (uid == self.uid && self.groups.contains(&g))
    }

    pub fn check_access(&self, ino: u64, uid: u32, gid: u32, want: u16) -> Result<(), i32> {
        let n = self.node(ino)?;
        if uid == 0 {
            if (want & MAY_X) != 0 && !n.is_dir() && (n.perm & 0o111) == 0 {
                return Err(EACCES);
            }
            return Ok(());
        }
        let bits = (if uid == n.uid {
            n.perm >> 6
        } else if self.in_group(uid, gid, n.gid) {
            n.perm >> 3
        } else {
            n.perm
        }) & 7;
        if (bits & want) == want {
            Ok(())
        } else {
            Err(EACCES)
        }
    }

    fn may_open(&self, ino: u64, uid: u32, gid: u32, flags: i32) -> Result<(), i32> {
        const FMODE_EXEC: i32 = 0x20;
        let mut want = match flags & O_ACCMODE {
            O_RDONLY => MAY_R,
            libc::O_WRONLY => MAY_W,
            _ => MAY_R | MAY_W,
        };
        if (flags & FMODE_EXEC) != 0 {
            want = MAY_X;
        }
        if (flags & O_TRUNC) != 0 {
            want |= MAY_W;
        }
        self.check_access(ino, uid, gid, want)
    }

    /// Write+search on `parent`, plus sticky-bit ownership for removals.
    fn may_delete(&self, parent: u64, name: &[u8], uid: u32, gid: u32) -> Result<(), i32> {
        self.check_access(parent, uid, gid, MAY_W | MAY_X)?;
        let p = self.node(parent)?;
        if uid != 0 && (p.perm & 0o1000) != 0 && p.uid != uid {
            if let Some(&c) = self.children(parent)?.get(name) {
                if self.node(c)?.uid != uid {
                    return Err(EPERM);
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn may_setattr(
        &self,
        ino: u64,
        uid: u32,
        gid: u32,
        mode: Option<u32>,
        nuid: Option<u32>,
        ngid: Option<u32>,
        size: Option<u64>,
        fh: Option<u64>,
        atime: &Option<TimeOrNow>,
        mtime: &Option<TimeOrNow>,
    ) -> Result<(), i32> {
        if uid == 0 {
            return Ok(());
        }
        let n = self.node(ino)?;
        let owner = n.uid == uid;
        let bad_uid = nuid.map_or(false, |u| !owner || u != n.uid);
        let bad_gid = ngid.map_or(false, |g| !owner || (g != n.gid && !self.in_group(uid, gid, g)));
        if (mode.is_some() && !owner) || bad_uid || bad_gid {
            return Err(EPERM);
        }
        if size.is_some() && fh.is_none() {
            self.check_access(ino, uid, gid, MAY_W)?;
        }
        for t in [atime, mtime].into_iter().flatten() {
            match t {
                TimeOrNow::SpecificTime(_) if !owner => return Err(EPERM),
                TimeOrNow::Now if !owner => self.check_access(ino, uid, gid, MAY_W)?,
                _ => {}
            }
        }
        Ok(())
    }

    /// RAM cap check. `/proc/self/statm` is only re-read when the estimate
    /// (last measured RSS + growth since) gets within `RAM_SLACK` of the cap,
    /// or every `RAM_REMEASURE` calls, keeping small writes syscall-free.
    pub fn ram_check(&self, grow: u64) -> Result<(), i32> {
        const RAM_SLACK: u64 = 16 << 20;
        const RAM_REMEASURE: u64 = 128;
        let Some(cap) = self.max_ram else { return Ok(()) };
        if grow == 0 {
            return Ok(());
        }
        let (base, pending) = (self.ram_base.get(), self.ram_pending.get());
        let calls = self.ram_calls.get().wrapping_add(1);
        self.ram_calls.set(calls);
        let est = base.saturating_add(pending).saturating_add(grow).saturating_add(RAM_SLACK);
        if base != 0 && calls % RAM_REMEASURE != 0 && est <= cap {
            self.ram_pending.set(pending + grow);
            return Ok(());
        }
        let rss = rss_bytes();
        self.ram_base.set(rss);
        if rss.saturating_add(grow) > cap {
            self.ram_pending.set(0);
            return Err(ENOSPC);
        }
        self.ram_pending.set(grow);
        Ok(())
    }

    /// Swap the live tree; open handles whose inode vanished keep a private copy.
    pub fn replace_tree(&mut self, new: Table) -> Table {
        let old = std::mem::replace(&mut self.tree, new);
        let open: Vec<u64> = self.open_count.keys().copied().collect();
        for ino in open {
            if self.tree.get(ino).is_some() {
                self.orphans.remove(&ino);
            } else if !self.orphans.contains_key(&ino) {
                if let Some(n) = old.get(ino) {
                    self.orphans.insert(ino, n.clone());
                }
            }
        }
        self.dirs.clear();
        old
    }

    // ----- POSIX operations -----------------------------------------------

    pub fn lookup(&self, parent: u64, name: &[u8]) -> Result<FileAttr, i32> {
        if name.len() > NAME_MAX {
            return Err(ENAMETOOLONG);
        }
        if name == b"." {
            return self.attr(parent);
        }
        if name == b".." {
            let p = self.node(parent)?.parent;
            return self.attr(p);
        }
        let c = *self.children(parent)?.get(name).ok_or(ENOENT)?;
        self.attr(c)
    }

    pub fn new_child(&mut self, parent: u64, name: &[u8], kind: Kind, perm: u16, uid: u32, gid: u32) -> Result<u64, i32> {
        check_name(name)?;
        if self.children(parent)?.contains_key(name) {
            return Err(EEXIST);
        }
        let is_dir = matches!(kind, Kind::Dir(_));
        let now = SystemTime::now();
        let ino = self.next_ino;
        self.next_ino += 1;
        self.tree.insert(
            ino,
            Inode {
                kind,
                perm,
                nlink: if is_dir { 2 } else { 1 },
                uid,
                gid,
                atime: now,
                mtime: now,
                ctime: now,
                parent,
                hard: false,
            },
        );
        let p = self.node_mut(parent)?;
        if let Kind::Dir(m) = &mut p.kind {
            Arc::make_mut(m).insert(name.to_vec(), ino);
        }
        if is_dir {
            p.nlink += 1;
        }
        p.mtime = now;
        p.ctime = now;
        Ok(ino)
    }

    fn detach_entry(&mut self, parent: u64, name: &[u8]) {
        let now = SystemTime::now();
        if let Ok(p) = self.node_mut(parent) {
            if let Kind::Dir(m) = &mut p.kind {
                Arc::make_mut(m).remove(name);
            }
            p.mtime = now;
            p.ctime = now;
        }
    }

    fn attach_entry(&mut self, parent: u64, name: &[u8], ino: u64) {
        let now = SystemTime::now();
        if let Ok(p) = self.node_mut(parent) {
            if let Kind::Dir(m) = &mut p.kind {
                Arc::make_mut(m).insert(name.to_vec(), ino);
            }
            p.mtime = now;
            p.ctime = now;
        }
    }

    fn adjust_nlink(&mut self, ino: u64, delta: i32) {
        if let Ok(n) = self.node_mut(ino) {
            n.nlink = (n.nlink as i64 + delta as i64).max(0) as u32;
        }
    }

    fn drop_link(&mut self, c: u64) {
        let now = SystemTime::now();
        let gone = match self.node_mut(c) {
            Ok(n) => {
                n.nlink = n.nlink.saturating_sub(1);
                n.ctime = now;
                n.nlink == 0
            }
            Err(_) => false,
        };
        if gone && !self.open_count.contains_key(&c) {
            self.tree.remove(c);
        }
    }

    pub fn unlink(&mut self, parent: u64, name: &[u8]) -> Result<(), i32> {
        check_name(name)?;
        let c = *self.children(parent)?.get(name).ok_or(ENOENT)?;
        if self.is_dir(c) {
            return Err(EISDIR);
        }
        self.detach_entry(parent, name);
        self.drop_link(c);
        Ok(())
    }

    pub fn rmdir(&mut self, parent: u64, name: &[u8]) -> Result<(), i32> {
        if name == b"." {
            return Err(EINVAL);
        }
        if name == b".." {
            return Err(ENOTEMPTY);
        }
        check_name(name)?;
        let c = *self.children(parent)?.get(name).ok_or(ENOENT)?;
        match &self.node(c)?.kind {
            Kind::Dir(m) => {
                if !m.is_empty() {
                    return Err(ENOTEMPTY);
                }
            }
            _ => return Err(ENOTDIR),
        }
        self.detach_entry(parent, name);
        self.adjust_nlink(parent, -1);
        self.tree.remove(c);
        Ok(())
    }

    fn is_ancestor_or_self(&self, anc: u64, mut p: u64) -> bool {
        for _ in 0..100_000 {
            if p == anc {
                return true;
            }
            if p == ROOT {
                return false;
            }
            match self.node(p) {
                Ok(n) if n.parent != p => p = n.parent,
                _ => return false,
            }
        }
        false
    }

    pub fn rename(&mut self, parent: u64, name: &[u8], np: u64, nname: &[u8], flags: u32) -> Result<(), i32> {
        check_name(name)?;
        check_name(nname)?;
        let src = *self.children(parent)?.get(name).ok_or(ENOENT)?;
        let dst = self.children(np)?.get(nname).copied();
        let src_dir = self.is_dir(src);
        if src_dir && self.is_ancestor_or_self(src, np) {
            return Err(EINVAL);
        }
        let now = SystemTime::now();
        if flags & RENAME_EXCHANGE != 0 {
            let dst = dst.ok_or(ENOENT)?;
            let dst_dir = self.is_dir(dst);
            if dst_dir && self.is_ancestor_or_self(dst, parent) {
                return Err(EINVAL);
            }
            self.attach_entry(parent, name, dst);
            self.attach_entry(np, nname, src);
            if parent != np {
                self.node_mut(src)?.parent = np;
                self.node_mut(dst)?.parent = parent;
                if src_dir {
                    self.adjust_nlink(parent, -1);
                    self.adjust_nlink(np, 1);
                }
                if dst_dir {
                    self.adjust_nlink(np, -1);
                    self.adjust_nlink(parent, 1);
                }
            }
            self.node_mut(src)?.ctime = now;
            self.node_mut(dst)?.ctime = now;
            return Ok(());
        }
        if let Some(d) = dst {
            if flags & RENAME_NOREPLACE != 0 {
                return Err(EEXIST);
            }
            if d == src {
                return Ok(());
            }
            let d_dir = self.is_dir(d);
            if src_dir {
                if !d_dir {
                    return Err(ENOTDIR);
                }
                if !self.children(d)?.is_empty() {
                    return Err(ENOTEMPTY);
                }
            } else if d_dir {
                return Err(EISDIR);
            }
            if d_dir {
                self.tree.remove(d);
                self.adjust_nlink(np, -1);
            } else {
                self.drop_link(d);
            }
        }
        self.detach_entry(parent, name);
        self.attach_entry(np, nname, src);
        if parent != np {
            if src_dir {
                self.adjust_nlink(parent, -1);
                self.adjust_nlink(np, 1);
            }
            self.node_mut(src)?.parent = np;
        }
        self.node_mut(src)?.ctime = now;
        Ok(())
    }

    pub fn link(&mut self, ino: u64, np: u64, nname: &[u8]) -> Result<FileAttr, i32> {
        check_name(nname)?;
        if self.is_dir(ino) {
            return Err(EPERM);
        }
        self.node(ino)?;
        if self.children(np)?.contains_key(nname) {
            return Err(EEXIST);
        }
        self.attach_entry(np, nname, ino);
        let now = SystemTime::now();
        let n = self.node_mut(ino)?;
        n.nlink += 1;
        n.hard = true;
        n.ctime = now;
        Ok(mkattr(ino, n))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn setattr(
        &mut self,
        ino: u64,
        mode: Option<u32>,
        uid: Option<u32>,
        gid: Option<u32>,
        size: Option<u64>,
        atime: Option<TimeOrNow>,
        mtime: Option<TimeOrNow>,
    ) -> Result<FileAttr, i32> {
        if let Some(sz) = size {
            let cur = match &self.node(ino)?.kind {
                Kind::File(d) => d.len() as u64,
                Kind::Dir(_) => return Err(EISDIR),
                Kind::Link(_) => return Err(EINVAL),
            };
            if sz > cur {
                self.ram_check(sz - cur)?;
            }
        }
        let now = SystemTime::now();
        let n = self.node_mut(ino)?;
        if let Some(m) = mode {
            n.perm = (m & 0o7777) as u16;
            n.ctime = now;
        }
        if let Some(u) = uid {
            n.uid = u;
            n.ctime = now;
        }
        if let Some(g) = gid {
            n.gid = g;
            n.ctime = now;
        }
        if let Some(sz) = size {
            if let Kind::File(d) = &mut n.kind {
                set_len(d, sz as usize);
            }
            n.mtime = now;
            n.ctime = now;
        }
        let tm = |t: TimeOrNow| match t {
            TimeOrNow::Now => now,
            TimeOrNow::SpecificTime(t) => t,
        };
        if let Some(t) = atime {
            n.atime = tm(t);
        }
        if let Some(t) = mtime {
            n.mtime = tm(t);
            n.ctime = now;
        }
        Ok(mkattr(ino, n))
    }

    fn add_handle(&mut self, ino: u64, append: bool) -> u64 {
        let fh = self.next_fh;
        self.next_fh += 1;
        self.handles.insert(fh, Handle { ino, append });
        *self.open_count.entry(ino).or_insert(0) += 1;
        fh
    }

    pub fn open(&mut self, ino: u64, flags: i32) -> Result<u64, i32> {
        let acc = flags & O_ACCMODE;
        let n = self.node(ino)?;
        if n.is_dir() && acc != O_RDONLY {
            return Err(EISDIR);
        }
        if flags & O_TRUNC != 0 && acc != O_RDONLY {
            if let Kind::File(d) = &n.kind {
                if !d.is_empty() {
                    let now = SystemTime::now();
                    let n = self.node_mut(ino)?;
                    if let Kind::File(d) = &mut n.kind {
                        *d = Arc::new(Vec::new());
                    }
                    n.mtime = now;
                    n.ctime = now;
                }
            }
        }
        Ok(self.add_handle(ino, flags & O_APPEND != 0))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create(&mut self, parent: u64, name: &[u8], mode: u32, umask: u32, flags: i32, uid: u32, gid: u32) -> Result<(FileAttr, u64), i32> {
        check_name(name)?;
        let existing = self.children(parent)?.get(name).copied();
        let fh = match existing {
            Some(i) => {
                if flags & O_EXCL != 0 {
                    return Err(EEXIST);
                }
                if self.is_dir(i) {
                    return Err(EISDIR);
                }
                let fh = self.open(i, flags)?;
                return Ok((self.attr(i)?, fh));
            }
            None => {
                let perm = (mode & !umask & 0o7777) as u16;
                let ino = self.new_child(parent, name, Kind::File(Arc::new(Vec::new())), perm, uid, gid)?;
                (ino, self.add_handle(ino, flags & O_APPEND != 0))
            }
        };
        Ok((self.attr(fh.0)?, fh.1))
    }

    pub fn write(&mut self, ino: u64, fh: u64, offset: i64, data: &[u8]) -> Result<u32, i32> {
        let append = self.handles.get(&fh).map(|h| h.append).unwrap_or(false);
        let cur = match &self.node(ino)?.kind {
            Kind::File(d) => d.len(),
            Kind::Dir(_) => return Err(EISDIR),
            Kind::Link(_) => return Err(EINVAL),
        };
        if offset < 0 {
            return Err(EINVAL);
        }
        let off = if append { cur } else { offset as usize };
        let end = off + data.len();
        if end > cur {
            self.ram_check((end - cur) as u64)?;
        }
        let now = SystemTime::now();
        let n = self.node_mut(ino)?;
        if let Kind::File(d) = &mut n.kind {
            let v = Arc::make_mut(d);
            if v.len() < end {
                v.resize(end, 0);
            }
            v[off..end].copy_from_slice(data);
        }
        n.mtime = now;
        n.ctime = now;
        Ok(data.len() as u32)
    }

    pub fn release(&mut self, fh: u64) {
        let Some(h) = self.handles.remove(&fh) else { return };
        let last = match self.open_count.get_mut(&h.ino) {
            Some(c) => {
                *c -= 1;
                *c == 0
            }
            None => false,
        };
        if last {
            self.open_count.remove(&h.ino);
            self.orphans.remove(&h.ino);
            if let Some(n) = self.tree.get(h.ino) {
                if n.nlink == 0 && !n.is_dir() {
                    self.tree.remove(h.ino);
                }
            }
        }
    }

    pub fn opendir(&mut self, ino: u64) -> Result<u64, i32> {
        let list = self.dir_list(ino)?;
        let fh = self.next_fh;
        self.next_fh += 1;
        self.dirs.insert(fh, list);
        Ok(fh)
    }

    fn dir_list(&self, ino: u64) -> Result<DirList, i32> {
        let n = self.node(ino)?;
        let Kind::Dir(m) = &n.kind else { return Err(ENOTDIR) };
        let mut v = Vec::with_capacity(m.len() + 2);
        v.push((ino, FileType::Directory, b".".to_vec()));
        v.push((n.parent, FileType::Directory, b"..".to_vec()));
        for (name, &c) in m.iter() {
            if let Some(cn) = self.tree.get(c) {
                v.push((c, ftype(cn), name.clone()));
            }
        }
        Ok(Arc::new(v))
    }

    // ----- tool path resolution (confined to the mount) --------------------

    fn strip_mount<'a>(&self, p: &'a [u8]) -> Option<&'a [u8]> {
        for m in [self.mount.as_bytes(), self.mount_canon.as_bytes()] {
            let m = if m.len() > 1 && m.ends_with(b"/") { &m[..m.len() - 1] } else { m };
            if p.starts_with(m) && (p.len() == m.len() || p[m.len()] == b'/') {
                return Some(&p[m.len()..]);
            }
        }
        None
    }

    /// Resolve a tool path inside the in-memory tree, following symlinks while
    /// refusing anything that escapes the mount root.
    pub fn resolve(&mut self, path: &str, create_parents: bool, follow_last: bool) -> Result<Resolved, String> {
        let pb = path.as_bytes();
        let rel = if pb.starts_with(b"/") {
            self.strip_mount(pb).ok_or_else(|| format!("path escapes mount: {path}"))?
        } else {
            pb
        };
        let mut pending: VecDeque<Vec<u8>> = comps(rel).into();
        let mut stack: Vec<(Vec<u8>, u64)> = Vec::new();
        let mut hops = 0;
        while let Some(c) = pending.pop_front() {
            if c == b"." {
                continue;
            }
            if c == b".." {
                if stack.pop().is_none() {
                    return Err(format!("path escapes mount via '..': {path}"));
                }
                continue;
            }
            let cur = stack.last().map(|x| x.1).unwrap_or(ROOT);
            let child = match self.node(cur).map(|n| &n.kind) {
                Ok(Kind::Dir(m)) => m.get(&c).copied(),
                _ => return Err(format!("not a directory: {path}")),
            };
            match child {
                None => {
                    if pending.is_empty() {
                        return Ok(Resolved::Missing(cur, c));
                    }
                    if !create_parents {
                        return Err(format!("no such file or directory: {path}"));
                    }
                    let (uid, gid) = (self.uid, self.gid);
                    let ino = self
                        .new_child(cur, &c, Kind::Dir(Arc::new(BTreeMap::new())), 0o755, uid, gid)
                        .map_err(|e| format!("cannot create directory ({}): {path}", errno_str(e)))?;
                    stack.push((c, ino));
                }
                Some(ino) => {
                    let n = self.node(ino).map_err(|_| format!("no such file or directory: {path}"))?;
                    if let Kind::Link(t) = &n.kind {
                        if !pending.is_empty() || follow_last {
                            hops += 1;
                            if hops > 40 {
                                return Err(format!("too many levels of symbolic links: {path}"));
                            }
                            let t = t.clone();
                            let tc = if t.starts_with(b"/") {
                                let r = self
                                    .strip_mount(&t)
                                    .ok_or_else(|| format!("symlink escapes mount: {path}"))?;
                                stack.clear();
                                comps(r)
                            } else {
                                comps(&t)
                            };
                            for x in tc.into_iter().rev() {
                                pending.push_front(x);
                            }
                            continue;
                        }
                    }
                    if !pending.is_empty() && !n.is_dir() {
                        return Err(format!("not a directory: {path}"));
                    }
                    stack.push((c, ino));
                }
            }
        }
        let ino = stack.last().map(|x| x.1).unwrap_or(ROOT);
        Ok(Resolved::Found(ino, stack.into_iter().map(|x| x.0).collect()))
    }

    pub fn set_content(&mut self, ino: u64, data: Vec<u8>) -> Result<(), i32> {
        let cur = match &self.node(ino)?.kind {
            Kind::File(d) => d.len(),
            Kind::Dir(_) => return Err(EISDIR),
            Kind::Link(_) => return Err(EINVAL),
        };
        if data.len() > cur {
            self.ram_check((data.len() - cur) as u64)?;
        }
        let now = SystemTime::now();
        let n = self.node_mut(ino)?;
        n.kind = Kind::File(Arc::new(data));
        n.mtime = now;
        n.ctime = now;
        Ok(())
    }

    // ----- DeltaTree control plane ------------------------------------------

    pub fn auto_ckpt_id(&mut self) -> String {
        loop {
            self.ckpt_seq += 1;
            let id = format!("c{}", self.ckpt_seq);
            if !self.ckpts.contains_key(&id) {
                return id;
            }
        }
    }

    pub fn head_of(&self, b: &str) -> String {
        self.branches.get(b).map(|x| x.head.clone()).unwrap_or_default()
    }

    pub fn branch_tree(&self, b: &str) -> Option<Table> {
        if b == self.active {
            Some(self.tree.clone())
        } else {
            self.branches.get(b).map(|x| x.tree.clone())
        }
    }

    fn resolve_ref(&self, r: &str) -> Result<Table, RpcErr> {
        if let Some(c) = self.ckpts.get(r) {
            return Ok(c.tree.clone());
        }
        self.branch_tree(r).ok_or_else(|| RpcErr::new(format!("unknown checkpoint or branch: {r}")))
    }

    pub fn dirty(&self) -> bool {
        match self.ckpts.get(&self.base_ckpt) {
            Some(c) => {
                let (a, m, d) = diff_tables(&c.tree, &self.tree);
                !(a.is_empty() && m.is_empty() && d.is_empty())
            }
            None => true,
        }
    }

    pub fn status(&self) -> Value {
        json!({
            "mountpoint": self.mount,
            "project": self.project.to_string_lossy(),
            "active_branch": self.active,
            "head_ckpt": self.head_of(&self.active),
            "branches": self.branches.keys().collect::<Vec<_>>(),
            "checkpoints": self.ckpts.keys().collect::<Vec<_>>(),
            "dirty": self.dirty(),
            "ram_bytes": rss_bytes(),
        })
    }

    pub fn checkpoint_create(&mut self, id: Option<String>) -> RpcResult {
        let id = match id {
            Some(i) => {
                if i.is_empty() {
                    return Err(RpcErr::new("checkpoint id must be non-empty"));
                }
                if self.ckpts.contains_key(&i) {
                    return Err(RpcErr::new(format!("checkpoint already exists: {i}")));
                }
                i
            }
            None => self.auto_ckpt_id(),
        };
        let parent = self.head_of(&self.active);
        self.ckpts.insert(
            id.clone(),
            Ckpt { tree: self.tree.clone(), parent: Some(parent.clone()), branch: self.active.clone() },
        );
        if let Some(b) = self.branches.get_mut(&self.active) {
            b.head = id.clone();
        }
        Ok(json!({"ckpt_id": id, "parent_ckpt": parent, "branch": self.active}))
    }

    pub fn branch_create(&mut self, name: &str, from_ckpt: Option<&str>, from_branch: Option<&str>) -> RpcResult {
        if name.is_empty() {
            return Err(RpcErr::new("branch name must be non-empty"));
        }
        if self.branches.contains_key(name) {
            return Err(RpcErr::new(format!("branch already exists: {name}")));
        }
        let (tree, base) = if let Some(c) = from_ckpt {
            let ck = self.ckpts.get(c).ok_or_else(|| RpcErr::new(format!("unknown checkpoint: {c}")))?;
            (ck.tree.clone(), c.to_string())
        } else if let Some(b) = from_branch {
            let t = self.branch_tree(b).ok_or_else(|| RpcErr::new(format!("unknown branch: {b}")))?;
            (t, self.head_of(b))
        } else {
            (self.tree.clone(), self.head_of(&self.active))
        };
        self.branches.insert(name.to_string(), Branch { tree, head: base.clone() });
        Ok(json!({"branch": name, "base_ckpt": base}))
    }

    fn activate(&mut self, name: &str) {
        if name == self.active {
            return;
        }
        let new = std::mem::take(&mut self.branches.get_mut(name).unwrap().tree);
        let old = self.replace_tree(new);
        if let Some(b) = self.branches.get_mut(&self.active) {
            b.tree = old;
        }
        self.active = name.to_string();
    }

    pub fn branch_switch(&mut self, name: &str) -> RpcResult {
        if !self.branches.contains_key(name) {
            return Err(RpcErr::new(format!("unknown branch: {name}")));
        }
        self.activate(name);
        Ok(json!({"active_branch": self.active, "head_ckpt": self.head_of(name)}))
    }

    pub fn checkpoint_restore(&mut self, ckpt: &str, branch: Option<&str>) -> RpcResult {
        let tree = self
            .ckpts
            .get(ckpt)
            .ok_or_else(|| RpcErr::new(format!("unknown checkpoint: {ckpt}")))?
            .tree
            .clone();
        let b = branch.unwrap_or(self.active.as_str()).to_string();
        if !self.branches.contains_key(&b) {
            return Err(RpcErr::new(format!("unknown branch: {b}")));
        }
        if b == self.active {
            self.replace_tree(tree);
        } else {
            self.branches.get_mut(&b).unwrap().tree = tree;
        }
        self.branches.get_mut(&b).unwrap().head = ckpt.to_string();
        Ok(json!({"branch": b, "ckpt_id": ckpt}))
    }

    pub fn diff_list(&self, branch: Option<&str>, against: Option<&str>) -> RpcResult {
        let b = branch.unwrap_or(self.active.as_str());
        let bt = self.branch_tree(b).ok_or_else(|| RpcErr::new(format!("unknown branch: {b}")))?;
        let at = self.resolve_ref(against.unwrap_or(self.base_ckpt.as_str()))?;
        let (a, m, d) = diff_tables(&at, &bt);
        Ok(json!({"added": a, "modified": m, "deleted": d}))
    }

    pub fn abort(&mut self, branch: Option<&str>, reset_all: bool) -> RpcResult {
        let base_tree = self
            .ckpts
            .get(&self.base_ckpt)
            .ok_or_else(|| RpcErr::new("base checkpoint missing"))?
            .tree
            .clone();
        let base = self.base_ckpt.clone();
        let mut reclaimed = Vec::new();
        match branch {
            Some(b) if !reset_all => {
                if !self.branches.contains_key(b) {
                    return Err(RpcErr::new(format!("unknown branch: {b}")));
                }
                if b == "main" {
                    if self.active == "main" {
                        self.replace_tree(base_tree);
                    } else {
                        self.branches.get_mut("main").unwrap().tree = base_tree;
                    }
                    self.branches.get_mut("main").unwrap().head = base;
                } else {
                    if self.active == b {
                        self.activate("main");
                    }
                    self.branches.remove(b);
                }
                reclaimed.push(b.to_string());
                let roots = &self.roots;
                self.ckpts.retain(|k, c| roots.contains(k) || c.branch != b);
            }
            _ => {
                self.activate("main");
                let names: Vec<String> = self.branches.keys().filter(|k| *k != "main").cloned().collect();
                for n in names {
                    self.branches.remove(&n);
                    reclaimed.push(n);
                }
                self.replace_tree(base_tree);
                self.branches.insert("main".into(), Branch { tree: Table::default(), head: base });
                reclaimed.push("main".into());
                let roots = &self.roots;
                self.ckpts.retain(|k, _| roots.contains(k));
            }
        }
        reclaimed.sort();
        unsafe {
            libc::malloc_trim(0);
        }
        self.ram_base.set(0);
        Ok(json!({"aborted": true, "reclaimed_branches": reclaimed}))
    }
}

pub fn errno_str(e: i32) -> String {
    std::io::Error::from_raw_os_error(e).to_string()
}

// ---------------------------------------------------------------------------
// FUSE adapter
// ---------------------------------------------------------------------------

pub struct Fs(pub Arc<Mutex<State>>);

impl Fs {
    fn st(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Filesystem for Fs {
    fn lookup(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEntry) {
        let r = {
            let st = self.st();
            st.check_access(parent, req.uid(), req.gid(), MAY_X).and_then(|_| st.lookup(parent, name.as_bytes()))
        };
        match r {
            Ok(a) => reply.entry(&TTL, &a, 0),
            Err(e) => reply.error(e),
        }
    }

    fn getattr(&mut self, _req: &Request<'_>, ino: u64, reply: ReplyAttr) {
        let r = self.st().attr(ino);
        match r {
            Ok(a) => reply.attr(&TTL, &a),
            Err(e) => reply.error(e),
        }
    }

    fn access(&mut self, req: &Request<'_>, ino: u64, mask: i32, reply: ReplyEmpty) {
        let want = (mask & 7) as u16;
        let r = {
            let st = self.st();
            if want == 0 {
                st.node(ino).map(|_| ())
            } else {
                st.check_access(ino, req.uid(), req.gid(), want)
            }
        };
        match r {
            Ok(()) => reply.ok(),
            Err(e) => reply.error(e),
        }
    }

    fn setattr(
        &mut self,
        req: &Request<'_>,
        ino: u64,
        mode: Option<u32>,
        uid: Option<u32>,
        gid: Option<u32>,
        size: Option<u64>,
        atime: Option<TimeOrNow>,
        mtime: Option<TimeOrNow>,
        _ctime: Option<SystemTime>,
        fh: Option<u64>,
        _crtime: Option<SystemTime>,
        _chgtime: Option<SystemTime>,
        _bkuptime: Option<SystemTime>,
        _flags: Option<u32>,
        reply: ReplyAttr,
    ) {
        let r = {
            let mut st = self.st();
            st.may_setattr(ino, req.uid(), req.gid(), mode, uid, gid, size, fh, &atime, &mtime)
                .and_then(|_| st.setattr(ino, mode, uid, gid, size, atime, mtime))
        };
        match r {
            Ok(a) => reply.attr(&TTL, &a),
            Err(e) => reply.error(e),
        }
    }

    fn readlink(&mut self, _req: &Request<'_>, ino: u64, reply: ReplyData) {
        let r = self.st().node(ino).map(|n| n.kind.clone());
        match r {
            Ok(Kind::Link(t)) => reply.data(&t),
            Ok(_) => reply.error(EINVAL),
            Err(e) => reply.error(e),
        }
    }

    fn mknod(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, mode: u32, umask: u32, _rdev: u32, reply: ReplyEntry) {
        if mode & libc::S_IFMT != libc::S_IFREG && mode & libc::S_IFMT != 0 {
            reply.error(EPERM);
            return;
        }
        let perm = (mode & !umask & 0o7777) as u16;
        let r = {
            let mut st = self.st();
            st.check_access(parent, req.uid(), req.gid(), MAY_W | MAY_X)
                .and_then(|_| st.new_child(parent, name.as_bytes(), Kind::File(Arc::new(Vec::new())), perm, req.uid(), req.gid()))
                .and_then(|i| st.attr(i))
        };
        match r {
            Ok(a) => reply.entry(&TTL, &a, 0),
            Err(e) => reply.error(e),
        }
    }

    fn mkdir(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, mode: u32, umask: u32, reply: ReplyEntry) {
        let perm = (mode & !umask & 0o7777) as u16;
        let r = {
            let mut st = self.st();
            st.check_access(parent, req.uid(), req.gid(), MAY_W | MAY_X)
                .and_then(|_| st.new_child(parent, name.as_bytes(), Kind::Dir(Arc::new(BTreeMap::new())), perm, req.uid(), req.gid()))
                .and_then(|i| st.attr(i))
        };
        match r {
            Ok(a) => reply.entry(&TTL, &a, 0),
            Err(e) => reply.error(e),
        }
    }

    fn unlink(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEmpty) {
        let r = {
            let mut st = self.st();
            st.may_delete(parent, name.as_bytes(), req.uid(), req.gid())
                .and_then(|_| st.unlink(parent, name.as_bytes()))
        };
        match r {
            Ok(()) => reply.ok(),
            Err(e) => reply.error(e),
        }
    }

    fn rmdir(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEmpty) {
        let r = {
            let mut st = self.st();
            st.may_delete(parent, name.as_bytes(), req.uid(), req.gid())
                .and_then(|_| st.rmdir(parent, name.as_bytes()))
        };
        match r {
            Ok(()) => reply.ok(),
            Err(e) => reply.error(e),
        }
    }

    fn symlink(&mut self, req: &Request<'_>, parent: u64, link_name: &OsStr, target: &Path, reply: ReplyEntry) {
        let kind = Kind::Link(Arc::from(target.as_os_str().as_bytes()));
        let r = {
            let mut st = self.st();
            st.check_access(parent, req.uid(), req.gid(), MAY_W | MAY_X)
                .and_then(|_| st.new_child(parent, link_name.as_bytes(), kind, 0o777, req.uid(), req.gid()))
                .and_then(|i| st.attr(i))
        };
        match r {
            Ok(a) => reply.entry(&TTL, &a, 0),
            Err(e) => reply.error(e),
        }
    }

    fn rename(
        &mut self,
        req: &Request<'_>,
        parent: u64,
        name: &OsStr,
        newparent: u64,
        newname: &OsStr,
        flags: u32,
        reply: ReplyEmpty,
    ) {
        let r = {
            let mut st = self.st();
            st.may_delete(parent, name.as_bytes(), req.uid(), req.gid())
                .and_then(|_| st.may_delete(newparent, newname.as_bytes(), req.uid(), req.gid()))
                .and_then(|_| st.rename(parent, name.as_bytes(), newparent, newname.as_bytes(), flags))
        };
        match r {
            Ok(()) => reply.ok(),
            Err(e) => reply.error(e),
        }
    }

    fn link(&mut self, req: &Request<'_>, ino: u64, newparent: u64, newname: &OsStr, reply: ReplyEntry) {
        let r = {
            let mut st = self.st();
            st.check_access(newparent, req.uid(), req.gid(), MAY_W | MAY_X)
                .and_then(|_| st.link(ino, newparent, newname.as_bytes()))
        };
        match r {
            Ok(a) => reply.entry(&TTL, &a, 0),
            Err(e) => reply.error(e),
        }
    }

    fn open(&mut self, req: &Request<'_>, ino: u64, flags: i32, reply: ReplyOpen) {
        let r = {
            let mut st = self.st();
            st.may_open(ino, req.uid(), req.gid(), flags).and_then(|_| st.open(ino, flags))
        };
        match r {
            Ok(fh) => reply.opened(fh, FOPEN_DIRECT_IO),
            Err(e) => reply.error(e),
        }
    }

    fn read(
        &mut self,
        _req: &Request<'_>,
        ino: u64,
        _fh: u64,
        offset: i64,
        size: u32,
        _flags: i32,
        _lock_owner: Option<u64>,
        reply: ReplyData,
    ) {
        // Clone the blob `Arc` and reply outside the lock.
        let r = self.st().node(ino).map(|n| n.kind.clone());
        match r {
            Ok(Kind::File(d)) => {
                let off = (offset.max(0) as usize).min(d.len());
                let end = off.saturating_add(size as usize).min(d.len());
                reply.data(&d[off..end]);
            }
            Ok(Kind::Dir(_)) => reply.error(EISDIR),
            Ok(Kind::Link(_)) => reply.error(EINVAL),
            Err(e) => reply.error(e),
        }
    }

    fn write(
        &mut self,
        _req: &Request<'_>,
        ino: u64,
        fh: u64,
        offset: i64,
        data: &[u8],
        _write_flags: u32,
        _flags: i32,
        _lock_owner: Option<u64>,
        reply: ReplyWrite,
    ) {
        let r = self.st().write(ino, fh, offset, data);
        match r {
            Ok(n) => reply.written(n),
            Err(e) => reply.error(e),
        }
    }

    fn flush(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _lock_owner: u64, reply: ReplyEmpty) {
        reply.ok();
    }

    fn release(
        &mut self,
        _req: &Request<'_>,
        _ino: u64,
        fh: u64,
        _flags: i32,
        _lock_owner: Option<u64>,
        _flush: bool,
        reply: ReplyEmpty,
    ) {
        self.st().release(fh);
        reply.ok();
    }

    fn fsync(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _datasync: bool, reply: ReplyEmpty) {
        reply.ok();
    }

    fn opendir(&mut self, req: &Request<'_>, ino: u64, _flags: i32, reply: ReplyOpen) {
        let r = {
            let mut st = self.st();
            st.check_access(ino, req.uid(), req.gid(), MAY_R).and_then(|_| st.opendir(ino))
        };
        match r {
            Ok(fh) => reply.opened(fh, 0),
            Err(e) => reply.error(e),
        }
    }

    fn readdir(&mut self, _req: &Request<'_>, ino: u64, fh: u64, offset: i64, mut reply: ReplyDirectory) {
        let list = {
            let st = self.st();
            match st.dirs.get(&fh) {
                Some(l) => l.clone(),
                None => match st.dir_list(ino) {
                    Ok(l) => l,
                    Err(e) => {
                        reply.error(e);
                        return;
                    }
                },
            }
        };
        for (i, (ino, kind, name)) in list.iter().enumerate().skip(offset.max(0) as usize) {
            if reply.add(*ino, (i + 1) as i64, *kind, OsStr::from_bytes(name)) {
                break;
            }
        }
        reply.ok();
    }

    fn releasedir(&mut self, _req: &Request<'_>, _ino: u64, fh: u64, _flags: i32, reply: ReplyEmpty) {
        self.st().dirs.remove(&fh);
        reply.ok();
    }

    fn fsyncdir(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _datasync: bool, reply: ReplyEmpty) {
        reply.ok();
    }

    fn statfs(&mut self, _req: &Request<'_>, _ino: u64, reply: ReplyStatfs) {
        reply.statfs(1 << 24, 1 << 23, 1 << 23, 1 << 20, 1 << 19, 4096, NAME_MAX as u32, 4096);
    }

    fn create(
        &mut self,
        req: &Request<'_>,
        parent: u64,
        name: &OsStr,
        mode: u32,
        umask: u32,
        flags: i32,
        reply: ReplyCreate,
    ) {
        let (uid, gid) = (req.uid(), req.gid());
        let r = {
            let mut st = self.st();
            let allowed = match st.children(parent).map(|m| m.get(name.as_bytes()).copied()) {
                Ok(Some(_)) if (flags & O_EXCL) != 0 => Ok(()),
                Ok(Some(i)) => st.may_open(i, uid, gid, flags),
                Ok(None) => st.check_access(parent, uid, gid, MAY_W | MAY_X),
                Err(e) => Err(e),
            };
            allowed.and_then(|_| st.create(parent, name.as_bytes(), mode, umask, flags, uid, gid))
        };
        match r {
            Ok((a, fh)) => reply.created(&TTL, &a, 0, fh, FOPEN_DIRECT_IO),
            Err(e) => reply.error(e),
        }
    }
}
