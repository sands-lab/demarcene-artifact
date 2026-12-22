//! In-memory CoW inode store, branch/checkpoint state, and the FUSE frontend.

use crate::pmap::PMap;
use fuser::{
    FileAttr, FileType, Filesystem, KernelConfig, ReplyAttr, ReplyCreate, ReplyData,
    ReplyDirectory, ReplyEmpty, ReplyEntry, ReplyOpen, ReplyStatfs, ReplyWrite, Request,
    TimeOrNow,
};
use libc::{
    c_int, EACCES, EEXIST, EFBIG, EINVAL, EISDIR, ENAMETOOLONG, ENOENT, ENOSPC, ENOTDIR, ENOTEMPTY,
    EOPNOTSUPP, EPERM,
};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fs;
use std::io;
use std::os::unix::ffi::{OsStrExt, OsStringExt};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub const ROOT: u64 = 1;
/// Kernel entry/attr cache lifetime. In-band changes are kept coherent by the kernel
/// itself; out-of-band tree swaps (switch/restore/abort) send exact invalidations.
const TTL: Duration = Duration::from_secs(1);
/// FOPEN_KEEP_CACHE: page cache stays valid across opens (invalidated on tree swaps).
const FOPEN_KEEP_CACHE: u32 = 1 << 1;
const NAME_MAX: usize = 255;
const MAX_FILE: usize = 1 << 36;
const RENAME_NOREPLACE: u32 = 1;
const RENAME_EXCHANGE: u32 = 2;

pub type Dir = BTreeMap<Vec<u8>, u64>;

#[derive(Clone)]
pub enum Data {
    File(Arc<Vec<u8>>),
    Dir(Arc<Dir>),
    Link(Arc<Vec<u8>>),
}

#[derive(Clone)]
pub struct Inode {
    pub data: Data,
    pub perm: u16,
    pub uid: u32,
    pub gid: u32,
    pub nlink: u32,
    pub parent: u64,
    pub atime: SystemTime,
    pub mtime: SystemTime,
    pub ctime: SystemTime,
}

impl Inode {
    fn new(data: Data, perm: u16, uid: u32, gid: u32, parent: u64) -> Self {
        let now = SystemTime::now();
        let nlink = if matches!(data, Data::Dir(_)) { 2 } else { 1 };
        Inode { data, perm, uid, gid, nlink, parent, atime: now, mtime: now, ctime: now }
    }

    fn from_meta(data: Data, md: &fs::Metadata, parent: u64) -> Self {
        let mtime = md.modified().unwrap_or(UNIX_EPOCH);
        let ctime = UNIX_EPOCH + Duration::new(md.ctime().max(0) as u64, md.ctime_nsec().clamp(0, 999_999_999) as u32);
        let mut n = Inode::new(data, (md.mode() & 0o7777) as u16, md.uid(), md.gid(), parent);
        n.atime = md.accessed().unwrap_or(mtime);
        n.mtime = mtime;
        n.ctime = ctime;
        n
    }

    pub fn is_dir(&self) -> bool {
        matches!(self.data, Data::Dir(_))
    }

    fn size(&self) -> u64 {
        match &self.data {
            Data::File(d) => d.len() as u64,
            Data::Dir(m) => (m.len() as u64).max(4096),
            Data::Link(l) => l.len() as u64,
        }
    }

    fn kind(&self) -> FileType {
        match self.data {
            Data::File(_) => FileType::RegularFile,
            Data::Dir(_) => FileType::Directory,
            Data::Link(_) => FileType::Symlink,
        }
    }

    fn dir(&self) -> Option<&Dir> {
        match &self.data {
            Data::Dir(m) => Some(m),
            _ => None,
        }
    }

    fn dir_mut(&mut self) -> Option<&mut Dir> {
        match &mut self.data {
            Data::Dir(m) => Some(Arc::make_mut(m)),
            _ => None,
        }
    }

    fn touch(&mut self) {
        let now = SystemTime::now();
        self.mtime = now;
        self.ctime = now;
    }
}

fn mk_attr(ino: u64, n: &Inode) -> FileAttr {
    let size = n.size();
    FileAttr {
        ino,
        size,
        blocks: (size + 511) / 512,
        atime: n.atime,
        mtime: n.mtime,
        ctime: n.ctime,
        crtime: n.ctime,
        kind: n.kind(),
        perm: n.perm,
        nlink: n.nlink,
        uid: n.uid,
        gid: n.gid,
        rdev: 0,
        blksize: 4096,
        flags: 0,
    }
}

pub type Tree = PMap<Arc<Inode>>;

pub struct Ckpt {
    pub tree: Tree,
    pub parent: Option<String>,
    pub branch: String,
}

pub struct Branch {
    /// Stored tree; stale (empty) while the branch is active (live tree is `State::cur`).
    pub tree: Tree,
    pub head: String,
}

/// Kernel cache invalidation owed after the live tree was swapped out-of-band.
pub enum Inval {
    Entry(u64, Vec<u8>),
    Inode(u64),
}

pub enum Handle {
    File { ino: u64, append: bool },
    Dir { entries: Arc<Vec<(u64, FileType, Vec<u8>)>> },
}

pub struct State {
    pub cur: Tree,
    pub active: String,
    pub branches: BTreeMap<String, Branch>,
    pub ckpts: BTreeMap<String, Ckpt>,
    /// Checkpoints that mirror a host state (c0 and every commit root); survive aborts.
    pub roots: BTreeSet<String>,
    pub base_ckpt: String,
    pub base_tree: Tree,
    pub ckpt_seq: u64,
    next_ino: u64,
    next_fh: u64,
    handles: HashMap<u64, Handle>,
    /// Inodes no longer in the live tree but still referenced by open file handles.
    detached: HashMap<u64, Arc<Inode>>,
    max_ram: Option<u64>,
    grow_since_check: u64,
    ram_full: bool,
    /// Pending kernel invalidations; flushed by the RPC thread after unlocking.
    pub pending_inval: Vec<Inval>,
    /// Set once any hard link was made: non-dir `parent` pointers are then no longer
    /// unique, so diffs fall back to full flattening.
    pub hardlinks: bool,
}

/// Same values in two trees (structural sharing).
pub fn same_node(a: &Arc<Inode>, b: &Arc<Inode>) -> bool {
    Arc::ptr_eq(a, b)
}

/// Kernel-visible differences between two trees: changed inodes and changed
/// directory entries of directories present in both / the old tree. O(delta).
fn tree_invals(old: &Tree, new: &Tree, out: &mut Vec<Inval>) {
    old.diff_keys(new, same_node, &mut |k: u64, a: Option<&Arc<Inode>>, b: Option<&Arc<Inode>>| {
        if let Some(od) = a.and_then(|n| n.dir()) {
            let nd = b.and_then(|n| n.dir());
            match nd {
                Some(nd) if std::ptr::eq(od, nd) => {}
                Some(nd) => {
                    for (name, ino) in od.iter() {
                        if nd.get(name) != Some(ino) {
                            out.push(Inval::Entry(k, name.clone()));
                        }
                    }
                    // Names new in this directory may be cached as negative entries.
                    for name in nd.keys() {
                        if !od.contains_key(name) {
                            out.push(Inval::Entry(k, name.clone()));
                        }
                    }
                }
                None => {
                    for name in od.keys() {
                        out.push(Inval::Entry(k, name.clone()));
                    }
                }
            }
        } else if let Some(nd) = b.and_then(|n| n.dir()) {
            if a.is_none() {
                // Directory reappearing: drop any negative entries the kernel may hold.
                for name in nd.keys() {
                    out.push(Inval::Entry(k, name.clone()));
                }
            }
        }
        out.push(Inval::Inode(k));
    });
}

/// True if two trees differ in any inode (cheap pre-check before flattening).
pub fn trees_differ(a: &Tree, b: &Tree) -> bool {
    if a.ptr_eq(b) {
        return false;
    }
    let mut any = false;
    a.diff_keys(b, same_node, &mut |_: u64, _: Option<&Arc<Inode>>, _: Option<&Arc<Inode>>| any = true);
    any
}

pub fn rss_bytes() -> u64 {
    let s = fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: u64 = s.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    pages * if ps > 0 { ps as u64 } else { 4096 }
}

impl State {
    pub fn new(max_ram: Option<u64>) -> Self {
        State {
            cur: PMap::new(),
            active: "main".into(),
            branches: BTreeMap::new(),
            ckpts: BTreeMap::new(),
            roots: BTreeSet::new(),
            base_ckpt: "c0".into(),
            base_tree: PMap::new(),
            ckpt_seq: 0,
            next_ino: ROOT + 1,
            next_fh: 1,
            handles: HashMap::new(),
            detached: HashMap::new(),
            max_ram,
            grow_since_check: 0,
            ram_full: false,
            pending_inval: Vec::new(),
            hardlinks: false,
        }
    }

    /// Live tree of `name` (the active branch's tree is `cur`).
    pub fn tree_of(&self, name: &str) -> Option<Tree> {
        if name == self.active {
            Some(self.cur.clone())
        } else {
            self.branches.get(name).map(|b| b.tree.clone())
        }
    }

    /// Replace the live tree, keeping inodes referenced by open handles readable.
    pub fn set_cur(&mut self, t: Tree) {
        for h in self.handles.values() {
            if let Handle::File { ino, .. } = h {
                if let Some(n) = self.cur.get(*ino) {
                    self.detached.insert(*ino, n.clone());
                }
            }
        }
        tree_invals(&self.cur, &t, &mut self.pending_inval);
        self.cur = t;
    }

    /// Replace the tree stored for `name`, whether active or not.
    pub fn set_branch_tree(&mut self, name: &str, t: Tree) {
        if name == self.active {
            self.set_cur(t);
        } else if let Some(b) = self.branches.get_mut(name) {
            b.tree = t;
        }
    }

    pub fn switch_to(&mut self, name: &str) {
        if name == self.active {
            return;
        }
        let newt = match self.branches.get_mut(name) {
            Some(b) => std::mem::take(&mut b.tree),
            None => return,
        };
        let old = self.cur.clone();
        self.set_cur(newt);
        if let Some(b) = self.branches.get_mut(&self.active) {
            b.tree = old;
        }
        self.active = name.to_string();
    }

    fn get(&self, ino: u64) -> Option<&Arc<Inode>> {
        self.cur.get(ino).or_else(|| self.detached.get(&ino))
    }

    fn cur_mut(&mut self, ino: u64) -> Option<&mut Inode> {
        self.cur.get_mut(ino).map(|a| Arc::make_mut(a))
    }

    fn node_mut(&mut self, ino: u64) -> Option<&mut Inode> {
        if self.cur.get(ino).is_some() {
            return self.cur_mut(ino);
        }
        self.detached.get_mut(&ino).map(|a| Arc::make_mut(a))
    }

    fn attr(&self, ino: u64) -> Result<FileAttr, c_int> {
        self.get(ino).map(|n| mk_attr(ino, n)).ok_or(ENOENT)
    }

    fn child(&self, parent: u64, name: &[u8]) -> Result<u64, c_int> {
        if name.len() > NAME_MAX {
            return Err(ENAMETOOLONG);
        }
        let p = self.cur.get(parent).ok_or(ENOENT)?;
        p.dir().ok_or(ENOTDIR)?.get(name).copied().ok_or(ENOENT)
    }

    fn drop_inode(&mut self, ino: u64) {
        let open = self.handles.values().any(|h| matches!(h, Handle::File { ino: i, .. } if *i == ino));
        if let Some(n) = self.cur.remove(ino) {
            if open {
                self.detached.insert(ino, n);
            }
        }
    }

    fn ram_ok(&mut self, grow: u64) -> bool {
        let Some(max) = self.max_ram else { return true };
        self.grow_since_check += grow;
        if self.grow_since_check < (1 << 20) && grow < (1 << 20) && !self.ram_full {
            return true;
        }
        self.grow_since_check = 0;
        self.ram_full = rss_bytes() + grow > max;
        !self.ram_full
    }

    fn new_fh(&mut self, h: Handle) -> u64 {
        let fh = self.next_fh;
        self.next_fh += 1;
        self.handles.insert(fh, h);
        fh
    }

    fn create_node(&mut self, parent: u64, name: &[u8], data: Data, perm: u16, uid: u32, gid: u32) -> Result<u64, c_int> {
        match self.child(parent, name) {
            Ok(_) => return Err(EEXIST),
            Err(ENOENT) => {}
            Err(e) => return Err(e),
        }
        if !self.ram_ok(256) {
            return Err(ENOSPC);
        }
        let is_dir = matches!(data, Data::Dir(_));
        let ino = self.next_ino;
        self.next_ino += 1;
        self.cur.insert(ino, Arc::new(Inode::new(data, perm, uid, gid, parent)));
        let p = self.cur_mut(parent).ok_or(ENOENT)?;
        p.dir_mut().ok_or(ENOTDIR)?.insert(name.to_vec(), ino);
        if is_dir {
            p.nlink += 1;
        }
        p.touch();
        Ok(ino)
    }

    fn unlink(&mut self, parent: u64, name: &[u8]) -> Result<(), c_int> {
        let ino = self.child(parent, name)?;
        if self.cur.get(ino).ok_or(ENOENT)?.is_dir() {
            return Err(EISDIR);
        }
        let p = self.cur_mut(parent).ok_or(ENOENT)?;
        p.dir_mut().ok_or(ENOTDIR)?.remove(name);
        p.touch();
        self.dec_link(ino);
        Ok(())
    }

    fn dec_link(&mut self, ino: u64) {
        if let Some(n) = self.cur_mut(ino) {
            n.nlink = n.nlink.saturating_sub(1);
            n.ctime = SystemTime::now();
            if n.nlink == 0 {
                self.drop_inode(ino);
            }
        }
    }

    fn rmdir(&mut self, parent: u64, name: &[u8]) -> Result<(), c_int> {
        if name == b"." {
            return Err(EINVAL);
        }
        if name == b".." {
            return Err(ENOTEMPTY);
        }
        let ino = self.child(parent, name)?;
        let n = self.cur.get(ino).ok_or(ENOENT)?;
        let d = n.dir().ok_or(ENOTDIR)?;
        if !d.is_empty() {
            return Err(ENOTEMPTY);
        }
        let p = self.cur_mut(parent).ok_or(ENOENT)?;
        p.dir_mut().ok_or(ENOTDIR)?.remove(name);
        p.nlink = p.nlink.saturating_sub(1);
        p.touch();
        self.drop_inode(ino);
        Ok(())
    }

    fn is_ancestor(&self, anc: u64, mut ino: u64) -> bool {
        for _ in 0..100_000 {
            if ino == anc {
                return true;
            }
            if ino == ROOT {
                return false;
            }
            match self.cur.get(ino) {
                Some(n) => ino = n.parent,
                None => return false,
            }
        }
        false
    }

    fn rename(&mut self, parent: u64, name: &[u8], np: u64, nn: &[u8], flags: u32) -> Result<(), c_int> {
        if nn.len() > NAME_MAX {
            return Err(ENAMETOOLONG);
        }
        let src = self.child(parent, name)?;
        if !self.cur.get(np).ok_or(ENOENT)?.is_dir() {
            return Err(ENOTDIR);
        }
        let dst = match self.child(np, nn) {
            Ok(d) => Some(d),
            Err(ENOENT) => None,
            Err(e) => return Err(e),
        };
        let src_dir = self.cur.get(src).ok_or(ENOENT)?.is_dir();
        if src_dir && self.is_ancestor(src, np) {
            return Err(EINVAL);
        }
        if flags & RENAME_EXCHANGE != 0 {
            let d = dst.ok_or(ENOENT)?;
            let d_dir = self.cur.get(d).ok_or(ENOENT)?.is_dir();
            if d_dir && self.is_ancestor(d, parent) {
                return Err(EINVAL);
            }
            self.cur_mut(parent).unwrap().dir_mut().unwrap().insert(name.to_vec(), d);
            self.cur_mut(np).unwrap().dir_mut().unwrap().insert(nn.to_vec(), src);
            if parent != np {
                if src_dir {
                    self.cur_mut(src).unwrap().parent = np;
                    self.cur_mut(parent).unwrap().nlink -= 1;
                    self.cur_mut(np).unwrap().nlink += 1;
                }
                if d_dir {
                    self.cur_mut(d).unwrap().parent = parent;
                    self.cur_mut(np).unwrap().nlink -= 1;
                    self.cur_mut(parent).unwrap().nlink += 1;
                }
                // Non-directories track their (unique, absent hard links) parent too.
                self.cur_mut(src).unwrap().parent = np;
                self.cur_mut(d).unwrap().parent = parent;
            }
            for i in [parent, np, src, d] {
                if let Some(n) = self.cur_mut(i) {
                    n.ctime = SystemTime::now();
                }
            }
            return Ok(());
        }
        if let Some(d) = dst {
            if flags & RENAME_NOREPLACE != 0 {
                return Err(EEXIST);
            }
            if d == src {
                return Ok(());
            }
            let dn = self.cur.get(d).ok_or(ENOENT)?;
            let d_dir = dn.is_dir();
            if src_dir && !d_dir {
                return Err(ENOTDIR);
            }
            if !src_dir && d_dir {
                return Err(EISDIR);
            }
            if d_dir && !dn.dir().unwrap().is_empty() {
                return Err(ENOTEMPTY);
            }
            self.cur_mut(np).unwrap().dir_mut().unwrap().remove(nn);
            if d_dir {
                self.cur_mut(np).unwrap().nlink -= 1;
                self.drop_inode(d);
            } else {
                self.dec_link(d);
            }
        }
        {
            let p = self.cur_mut(parent).unwrap();
            p.dir_mut().unwrap().remove(name);
            p.touch();
            if src_dir && parent != np {
                p.nlink -= 1;
            }
        }
        {
            let p = self.cur_mut(np).unwrap();
            p.dir_mut().unwrap().insert(nn.to_vec(), src);
            p.touch();
            if src_dir && parent != np {
                p.nlink += 1;
            }
        }
        let s = self.cur_mut(src).unwrap();
        s.parent = np;
        s.ctime = SystemTime::now();
        Ok(())
    }

    fn listing(&self, ino: u64) -> Result<Vec<(u64, FileType, Vec<u8>)>, c_int> {
        let n = self.cur.get(ino).ok_or(ENOENT)?;
        let d = n.dir().ok_or(ENOTDIR)?;
        let mut v = Vec::with_capacity(d.len() + 2);
        v.push((ino, FileType::Directory, b".".to_vec()));
        v.push((if ino == ROOT { ROOT } else { n.parent }, FileType::Directory, b"..".to_vec()));
        for (name, c) in d.iter() {
            let kind = self.cur.get(*c).map(|x| x.kind()).unwrap_or(FileType::RegularFile);
            v.push((*c, kind, name.clone()));
        }
        Ok(v)
    }

    /// Resize a regular file's content (truncate or zero-extend).
    fn resize(&mut self, ino: u64, size: u64) -> Result<(), c_int> {
        let size = size as usize;
        if size > MAX_FILE {
            return Err(EFBIG);
        }
        let len = match self.get(ino).ok_or(ENOENT)?.data {
            Data::File(ref d) => d.len(),
            Data::Dir(_) => return Err(EISDIR),
            Data::Link(_) => return Err(EINVAL),
        };
        if size > len && !self.ram_ok((size - len) as u64) {
            return Err(ENOSPC);
        }
        let n = self.node_mut(ino).ok_or(ENOENT)?;
        if let Data::File(d) = &mut n.data {
            if size == 0 {
                *d = Arc::new(Vec::new());
            } else if size != len {
                let v = Arc::make_mut(d);
                if size > len && v.try_reserve(size - len).is_err() {
                    return Err(ENOSPC);
                }
                v.resize(size, 0);
            }
        }
        n.touch();
        Ok(())
    }

    fn write(&mut self, ino: u64, fh: u64, offset: i64, data: &[u8]) -> Result<u32, c_int> {
        let append = matches!(self.handles.get(&fh), Some(Handle::File { append: true, .. }));
        let len = match self.get(ino).ok_or(ENOENT)?.data {
            Data::File(ref d) => d.len(),
            Data::Dir(_) => return Err(EISDIR),
            Data::Link(_) => return Err(EINVAL),
        };
        if offset < 0 {
            return Err(EINVAL);
        }
        let off = if append { len } else { offset as usize };
        let end = off.checked_add(data.len()).ok_or(EFBIG)?;
        if end > MAX_FILE {
            return Err(EFBIG);
        }
        if end > len && !self.ram_ok((end - len) as u64) {
            return Err(ENOSPC);
        }
        let n = self.node_mut(ino).ok_or(ENOENT)?;
        if let Data::File(d) = &mut n.data {
            let v = Arc::make_mut(d);
            if end > v.len() {
                if v.try_reserve(end - v.len()).is_err() {
                    return Err(ENOSPC);
                }
                v.resize(end, 0);
            }
            v[off..end].copy_from_slice(data);
        }
        n.touch();
        Ok(data.len() as u32)
    }

    fn release(&mut self, fh: u64) {
        if let Some(Handle::File { ino, .. }) = self.handles.remove(&fh) {
            let still = self.handles.values().any(|h| matches!(h, Handle::File { ino: i, .. } if *i == ino));
            if !still {
                self.detached.remove(&ino);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Ingest & structural flattening

pub fn ingest(st: &mut State, root: &Path) -> io::Result<()> {
    let md = fs::symlink_metadata(root)?;
    st.cur.insert(ROOT, Arc::new(Inode::from_meta(Data::Dir(Arc::new(Dir::new())), &md, ROOT)));
    ingest_dir(st, root, ROOT)
}

fn ingest_dir(st: &mut State, dir: &Path, dino: u64) -> io::Result<()> {
    let mut entries = Dir::new();
    let mut subdirs = 0;
    for e in fs::read_dir(dir)? {
        let e = e?;
        let p = e.path();
        let md = fs::symlink_metadata(&p)?;
        let ft = md.file_type();
        let ino = st.next_ino;
        if ft.is_dir() {
            st.next_ino += 1;
            st.cur.insert(ino, Arc::new(Inode::from_meta(Data::Dir(Arc::new(Dir::new())), &md, dino)));
            ingest_dir(st, &p, ino)?;
            subdirs += 1;
        } else if ft.is_file() {
            st.next_ino += 1;
            let data = fs::read(&p)?;
            st.cur.insert(ino, Arc::new(Inode::from_meta(Data::File(Arc::new(data)), &md, dino)));
        } else if ft.is_symlink() {
            st.next_ino += 1;
            let t = fs::read_link(&p)?.into_os_string().into_vec();
            st.cur.insert(ino, Arc::new(Inode::from_meta(Data::Link(Arc::new(t)), &md, dino)));
        } else {
            continue;
        }
        entries.insert(e.file_name().into_vec(), ino);
    }
    let n = st.cur_mut(dino).unwrap();
    n.data = Data::Dir(Arc::new(entries));
    n.nlink = 2 + subdirs;
    Ok(())
}

#[derive(Clone)]
pub enum Ent {
    Dir(u16),
    File(Arc<Vec<u8>>, u16),
    Link(Arc<Vec<u8>>),
}

pub type Flat = BTreeMap<Vec<u8>, Ent>;

/// Same kind and content; with `perms`, regular-file permission bits must match too.
pub fn ent_eq(a: &Ent, b: &Ent, perms: bool) -> bool {
    match (a, b) {
        (Ent::Dir(_), Ent::Dir(_)) => true,
        (Ent::File(x, pa), Ent::File(y, pb)) => (Arc::ptr_eq(x, y) || x == y) && (!perms || pa == pb),
        (Ent::Link(x), Ent::Link(y)) => Arc::ptr_eq(x, y) || x == y,
        _ => false,
    }
}

pub fn flatten(t: &Tree) -> Flat {
    let mut out = Flat::new();
    let mut prefix = Vec::new();
    walk(t, ROOT, &mut prefix, &mut out);
    out
}

fn walk(t: &Tree, ino: u64, prefix: &mut Vec<u8>, out: &mut Flat) {
    let Some(d) = t.get(ino).and_then(|n| n.dir()) else { return };
    for (name, c) in d.iter() {
        let Some(cn) = t.get(*c) else { continue };
        let plen = prefix.len();
        if plen > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(name);
        match &cn.data {
            Data::Dir(_) => {
                out.insert(prefix.clone(), Ent::Dir(cn.perm));
                walk(t, *c, prefix, out);
            }
            Data::File(x) => {
                out.insert(prefix.clone(), Ent::File(x.clone(), cn.perm));
            }
            Data::Link(x) => {
                out.insert(prefix.clone(), Ent::Link(x.clone()));
            }
        }
        prefix.truncate(plen);
    }
}

pub struct DiffSets {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

fn lossy(p: &[u8]) -> String {
    String::from_utf8_lossy(p).into_owned()
}

/// Structural diff of regular files and symlinks, `old` -> `new`; sorted output.
pub fn diff(old: &Flat, new: &Flat) -> DiffSets {
    let mut ds = DiffSets { added: vec![], modified: vec![], deleted: vec![] };
    for (p, e) in new {
        if matches!(e, Ent::Dir(_)) {
            continue;
        }
        match old.get(p) {
            None | Some(Ent::Dir(_)) => ds.added.push(lossy(p)),
            Some(o) => {
                if !ent_eq(o, e, true) {
                    ds.modified.push(lossy(p));
                }
            }
        }
    }
    for (p, e) in old {
        if matches!(e, Ent::Dir(_)) {
            continue;
        }
        if matches!(new.get(p), None | Some(Ent::Dir(_))) {
            ds.deleted.push(lossy(p));
        }
    }
    ds
}

/// True if two flattened trees differ in any entry (including directories / perms).
pub fn flat_differs(a: &Flat, b: &Flat) -> bool {
    if a.len() != b.len() {
        return true;
    }
    a.iter().zip(b.iter()).any(|((pa, ea), (pb, eb))| {
        pa != pb
            || !ent_eq(ea, eb, true)
            || matches!((ea, eb), (Ent::Dir(x), Ent::Dir(y)) if x != y)
    })
}

/// Structural diff plus whether anything differs at all (directories / perms included).
pub struct TreeDiff {
    pub sets: DiffSets,
    pub changed: bool,
}

#[derive(Default)]
struct DiffAcc {
    added: Vec<Vec<u8>>,
    modified: Vec<Vec<u8>>,
    deleted: Vec<Vec<u8>>,
    dir_changed: bool,
}

/// Inodes on the path from a changed inode up to the root, per tree.
struct DiffCtx<'a> {
    old: &'a Tree,
    new: &'a Tree,
    t_old: HashSet<u64>,
    t_new: HashSet<u64>,
}

fn mark_up(t: &Tree, mut ino: u64, set: &mut HashSet<u64>) {
    for _ in 0..100_000 {
        if !set.insert(ino) || ino == ROOT {
            return;
        }
        match t.get(ino) {
            Some(n) => ino = n.parent,
            None => return,
        }
    }
}

/// Same kind and content (regular files: permission bits too); non-directories only.
fn leaf_eq(a: &Inode, b: &Inode) -> bool {
    match (&a.data, &b.data) {
        (Data::File(x), Data::File(y)) => (Arc::ptr_eq(x, y) || x == y) && a.perm == b.perm,
        (Data::Link(x), Data::Link(y)) => Arc::ptr_eq(x, y) || x == y,
        _ => false,
    }
}

impl<'a> DiffCtx<'a> {
    fn touched(&self, ino: u64) -> bool {
        self.t_old.contains(&ino) || self.t_new.contains(&ino)
    }

    fn dirs(&self, od: Option<&Dir>, nd: Option<&Dir>, prefix: &mut Vec<u8>, acc: &mut DiffAcc) {
        if let Some(od) = od {
            for (name, &oc) in od.iter() {
                let nc = nd.and_then(|d| d.get(name)).copied();
                self.entry(name, Some(oc), nc, prefix, acc);
            }
        }
        if let Some(nd) = nd {
            for (name, &nc) in nd.iter() {
                if od.map_or(true, |d| !d.contains_key(name)) {
                    self.entry(name, None, Some(nc), prefix, acc);
                }
            }
        }
    }

    fn entry(&self, name: &[u8], oc: Option<u64>, nc: Option<u64>, prefix: &mut Vec<u8>, acc: &mut DiffAcc) {
        if let (Some(a), Some(b)) = (oc, nc) {
            // Same inode, unchanged, and no changed descendant: identical subtree.
            if a == b && !self.touched(a) {
                return;
            }
        }
        let on = oc.and_then(|i| self.old.get(i));
        let nn = nc.and_then(|i| self.new.get(i));
        let plen = prefix.len();
        if plen > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(name);
        let od = on.and_then(|x| x.dir());
        let nd = nn.and_then(|x| x.dir());
        if od.is_some() || nd.is_some() {
            if od.is_none() || nd.is_none() || on.map(|x| x.perm) != nn.map(|x| x.perm) {
                acc.dir_changed = true;
            }
            self.dirs(od, nd, prefix, acc);
        }
        let of = on.filter(|x| !x.is_dir());
        let nf = nn.filter(|x| !x.is_dir());
        match (of, nf) {
            (Some(a), Some(b)) => {
                if !leaf_eq(a, b) {
                    acc.modified.push(prefix.clone());
                }
            }
            (Some(_), None) => acc.deleted.push(prefix.clone()),
            (None, Some(_)) => acc.added.push(prefix.clone()),
            (None, None) => {}
        }
        prefix.truncate(plen);
    }
}

fn sorted_lossy(mut v: Vec<Vec<u8>>) -> Vec<String> {
    v.sort();
    v.dedup();
    v.iter().map(|p| lossy(p)).collect()
}

/// Structural diff `old` -> `new` in O(delta): only inodes that differ between the
/// CoW trees and their ancestors are visited. Matches `diff(flatten(old), flatten(new))`.
pub fn tree_diff(old: &Tree, new: &Tree, hardlinks: bool) -> TreeDiff {
    let mut keys: Vec<u64> = Vec::new();
    if !old.ptr_eq(new) {
        old.diff_keys(new, same_node, &mut |k: u64, _: Option<&Arc<Inode>>, _: Option<&Arc<Inode>>| keys.push(k));
    }
    if keys.is_empty() {
        return TreeDiff { sets: DiffSets { added: vec![], modified: vec![], deleted: vec![] }, changed: false };
    }
    if hardlinks {
        let (a, b) = (flatten(old), flatten(new));
        let changed = flat_differs(&a, &b);
        return TreeDiff { sets: diff(&a, &b), changed };
    }
    let mut ctx = DiffCtx { old, new, t_old: HashSet::new(), t_new: HashSet::new() };
    for &k in &keys {
        mark_up(old, k, &mut ctx.t_old);
        mark_up(new, k, &mut ctx.t_new);
    }
    let mut acc = DiffAcc::default();
    let mut prefix = Vec::new();
    let od = old.get(ROOT).and_then(|n| n.dir());
    let nd = new.get(ROOT).and_then(|n| n.dir());
    ctx.dirs(od, nd, &mut prefix, &mut acc);
    let changed = acc.dir_changed || !acc.added.is_empty() || !acc.modified.is_empty() || !acc.deleted.is_empty();
    let sets = DiffSets {
        added: sorted_lossy(acc.added),
        modified: sorted_lossy(acc.modified),
        deleted: sorted_lossy(acc.deleted),
    };
    TreeDiff { sets, changed }
}

// ---------------------------------------------------------------------------
// FUSE frontend

pub struct Fs {
    pub st: Arc<Mutex<State>>,
}

impl Fs {
    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn entry(s: &State, r: Result<u64, c_int>, reply: ReplyEntry) {
    match r.and_then(|ino| s.attr(ino)) {
        Ok(a) => reply.entry(&TTL, &a, 0),
        Err(e) => reply.error(e),
    }
}

fn empty(r: Result<(), c_int>, reply: ReplyEmpty) {
    match r {
        Ok(()) => reply.ok(),
        Err(e) => reply.error(e),
    }
}

fn perm_of(mode: u32, umask: u32) -> u16 {
    (mode & !umask & 0o7777) as u16
}

const MAY_R: i32 = 4;
const MAY_W: i32 = 2;
const MAY_X: i32 = 1;

fn in_group(pid: u32, gid: u32) -> bool {
    let Ok(s) = fs::read_to_string(format!("/proc/{}/status", pid)) else { return false };
    s.lines()
        .find_map(|l| l.strip_prefix("Groups:"))
        .map(|g| g.split_whitespace().any(|x| x.parse::<u32>().ok() == Some(gid)))
        .unwrap_or(false)
}

/// Kernel-equivalent DAC check. The mount omits `default_permissions`, which with a
/// zero attr TTL would cost an extra GETATTR upcall per path component.
fn may(n: &Inode, req: &Request<'_>, mask: i32) -> bool {
    let mask = (mask & 7) as u16;
    if mask == 0 {
        return true;
    }
    let uid = req.uid();
    if uid == 0 {
        return (mask & 1) == 0 || n.is_dir() || (n.perm & 0o111) != 0;
    }
    let g = (n.perm >> 3) & 7;
    let o = n.perm & 7;
    let bits = if uid == n.uid {
        (n.perm >> 6) & 7
    } else if req.gid() == n.gid {
        g
    } else if ((g & mask) == mask) != ((o & mask) == mask) && in_group(req.pid(), n.gid) {
        g
    } else {
        o
    };
    (bits & mask) == mask
}

fn need(s: &State, ino: u64, req: &Request<'_>, mask: i32) -> Result<(), c_int> {
    match s.get(ino) {
        Some(n) if may(n, req, mask) => Ok(()),
        Some(_) => Err(EACCES),
        None => Err(ENOENT),
    }
}

fn open_mask(flags: i32) -> i32 {
    let m = match flags & 3 {
        0 => MAY_R,
        1 => MAY_W,
        _ => MAY_R | MAY_W,
    };
    // __FMODE_EXEC: execve needs only the exec bit (checked by the kernel).
    let m = if flags & 0x20 != 0 { m & !MAY_R } else { m };
    if flags & libc::O_TRUNC != 0 {
        m | MAY_W
    } else {
        m
    }
}

impl Filesystem for Fs {
    fn init(&mut self, _req: &Request<'_>, config: &mut KernelConfig) -> Result<(), c_int> {
        // FUSE_AUTO_INVAL_DATA: drop cached pages when mtime/size change (branch switch/restore).
        let _ = config.add_capabilities(1 << 12);
        // FUSE_ATOMIC_O_TRUNC: open(O_TRUNC) truncates in OPEN, saving a SETATTR upcall.
        let _ = config.add_capabilities(1 << 3);
        // FUSE_CACHE_SYMLINKS: readlink served from page cache (dropped by inval_inode).
        let _ = config.add_capabilities(1 << 23);
        Ok(())
    }

    fn lookup(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEntry) {
        let s = self.lock();
        let r = need(&s, parent, req, MAY_X).and_then(|_| s.child(parent, name.as_bytes()));
        if r == Err(ENOENT) && s.cur.get(parent).is_some() {
            // Zero nodeid: negative entry the kernel may cache for TTL.
            let mut a = mk_attr(0, s.cur.get(parent).unwrap());
            a.ino = 0;
            return reply.entry(&TTL, &a, 0);
        }
        entry(&s, r, reply);
    }

    fn getattr(&mut self, _req: &Request<'_>, ino: u64, reply: ReplyAttr) {
        let s = self.lock();
        match s.attr(ino) {
            Ok(a) => reply.attr(&TTL, &a),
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
        let mut s = self.lock();
        let (cu, cg) = (req.uid(), req.gid());
        let allowed = match s.get(ino) {
            None => return reply.error(ENOENT),
            Some(n) => {
                let owner = cu == 0 || cu == n.uid;
                let explicit = matches!(atime, Some(TimeOrNow::SpecificTime(_)))
                    || matches!(mtime, Some(TimeOrNow::SpecificTime(_)));
                // Non-owners may only drop setuid/setgid bits (kernel kill-priv on write).
                let chmod_bad = mode.map_or(false, |m| (m & 0o7777) as u16 != (n.perm & !0o6000));
                if !owner && (chmod_bad || explicit) {
                    Err(EPERM)
                } else if uid.map_or(false, |u| cu != 0 && u != n.uid) {
                    Err(EPERM)
                } else if gid.map_or(false, |g| {
                    cu != 0 && (cu != n.uid || (g != n.gid && g != cg && !in_group(req.pid(), g)))
                }) {
                    Err(EPERM)
                } else if size.is_some() && fh.is_none() && !may(n, req, MAY_W) {
                    Err(EACCES)
                } else if !owner && (atime.is_some() || mtime.is_some()) && !may(n, req, MAY_W) {
                    Err(EACCES)
                } else {
                    Ok(())
                }
            }
        };
        if let Err(e) = allowed {
            return reply.error(e);
        }
        if let Some(sz) = size {
            if let Err(e) = s.resize(ino, sz) {
                return reply.error(e);
            }
        }
        let now = SystemTime::now();
        let tm = |t: TimeOrNow| match t {
            TimeOrNow::Now => now,
            TimeOrNow::SpecificTime(t) => t,
        };
        let n = s.node_mut(ino).unwrap();
        if let Some(m) = mode {
            n.perm = (m & 0o7777) as u16;
        }
        if let Some(u) = uid {
            n.uid = u;
        }
        if let Some(g) = gid {
            n.gid = g;
        }
        if let Some(t) = atime {
            n.atime = tm(t);
        }
        if let Some(t) = mtime {
            n.mtime = tm(t);
        }
        n.ctime = now;
        let a = mk_attr(ino, n);
        reply.attr(&TTL, &a);
    }

    fn readlink(&mut self, _req: &Request<'_>, ino: u64, reply: ReplyData) {
        let s = self.lock();
        match s.get(ino).map(|n| &n.data) {
            Some(Data::Link(t)) => reply.data(t),
            Some(_) => reply.error(EINVAL),
            None => reply.error(ENOENT),
        }
    }

    fn mknod(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, mode: u32, umask: u32, _rdev: u32, reply: ReplyEntry) {
        let mut s = self.lock();
        let fmt = mode & libc::S_IFMT;
        if fmt != 0 && fmt != libc::S_IFREG {
            return reply.error(EPERM);
        }
        if let Err(e) = need(&s, parent, req, MAY_W | MAY_X) {
            return reply.error(e);
        }
        let r = s.create_node(parent, name.as_bytes(), Data::File(Arc::new(Vec::new())), perm_of(mode, umask), req.uid(), req.gid());
        entry(&s, r, reply);
    }

    fn mkdir(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, mode: u32, umask: u32, reply: ReplyEntry) {
        let mut s = self.lock();
        let r = need(&s, parent, req, MAY_W | MAY_X).and_then(|_| {
            s.create_node(parent, name.as_bytes(), Data::Dir(Arc::new(Dir::new())), perm_of(mode, umask), req.uid(), req.gid())
        });
        entry(&s, r, reply);
    }

    fn unlink(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEmpty) {
        let mut s = self.lock();
        let r = need(&s, parent, req, MAY_W | MAY_X).and_then(|_| s.unlink(parent, name.as_bytes()));
        empty(r, reply);
    }

    fn rmdir(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEmpty) {
        let mut s = self.lock();
        let r = need(&s, parent, req, MAY_W | MAY_X).and_then(|_| s.rmdir(parent, name.as_bytes()));
        empty(r, reply);
    }

    fn symlink(&mut self, req: &Request<'_>, parent: u64, link_name: &OsStr, target: &Path, reply: ReplyEntry) {
        let mut s = self.lock();
        let t = target.as_os_str().as_bytes().to_vec();
        let r = need(&s, parent, req, MAY_W | MAY_X)
            .and_then(|_| s.create_node(parent, link_name.as_bytes(), Data::Link(Arc::new(t)), 0o777, req.uid(), req.gid()));
        entry(&s, r, reply);
    }

    fn rename(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, newparent: u64, newname: &OsStr, flags: u32, reply: ReplyEmpty) {
        let mut s = self.lock();
        let r = (|| {
            need(&s, parent, req, MAY_W | MAY_X)?;
            need(&s, newparent, req, MAY_W | MAY_X)?;
            if parent != newparent {
                // Moving a directory rewrites its "..": needs write on the directory itself.
                if let Ok(src) = s.child(parent, name.as_bytes()) {
                    if s.get(src).map(|n| n.is_dir()).unwrap_or(false) {
                        need(&s, src, req, MAY_W)?;
                    }
                }
            }
            s.rename(parent, name.as_bytes(), newparent, newname.as_bytes(), flags)
        })();
        empty(r, reply);
    }

    fn link(&mut self, req: &Request<'_>, ino: u64, newparent: u64, newname: &OsStr, reply: ReplyEntry) {
        let mut s = self.lock();
        let r = (|| {
            need(&s, newparent, req, MAY_W | MAY_X)?;
            let nn = newname.as_bytes();
            let n = s.cur.get(ino).ok_or(ENOENT)?;
            if n.is_dir() {
                return Err(EPERM);
            }
            match s.child(newparent, nn) {
                Ok(_) => return Err(EEXIST),
                Err(ENOENT) => {}
                Err(e) => return Err(e),
            }
            let p = s.cur_mut(newparent).ok_or(ENOENT)?;
            p.dir_mut().ok_or(ENOTDIR)?.insert(nn.to_vec(), ino);
            p.touch();
            let n = s.cur_mut(ino).unwrap();
            n.nlink += 1;
            n.ctime = SystemTime::now();
            s.hardlinks = true;
            Ok(ino)
        })();
        entry(&s, r, reply);
    }

    fn open(&mut self, req: &Request<'_>, ino: u64, flags: i32, reply: ReplyOpen) {
        let mut s = self.lock();
        match s.get(ino).map(|n| (n.is_dir(), may(n, req, open_mask(flags)))) {
            None => reply.error(ENOENT),
            Some((_, false)) => reply.error(EACCES),
            Some((is_dir, true)) => {
                // Only sent when the kernel negotiated FUSE_ATOMIC_O_TRUNC.
                if !is_dir && flags & libc::O_TRUNC != 0 {
                    if let Err(e) = s.resize(ino, 0) {
                        return reply.error(e);
                    }
                }
                let fh = s.new_fh(Handle::File { ino, append: flags & libc::O_APPEND != 0 });
                reply.opened(fh, if is_dir { 0 } else { FOPEN_KEEP_CACHE });
            }
        }
    }

    fn read(&mut self, _req: &Request<'_>, ino: u64, _fh: u64, offset: i64, size: u32, _flags: i32, _lock: Option<u64>, reply: ReplyData) {
        let s = self.lock();
        let d = match s.get(ino).map(|n| &n.data) {
            Some(Data::File(d)) => d.clone(),
            Some(Data::Dir(_)) => return reply.error(EISDIR),
            Some(_) => return reply.error(EINVAL),
            None => return reply.error(ENOENT),
        };
        drop(s);
        let off = offset.max(0) as usize;
        if off >= d.len() {
            reply.data(&[]);
        } else {
            let end = d.len().min(off + size as usize);
            reply.data(&d[off..end]);
        }
    }

    fn write(&mut self, _req: &Request<'_>, ino: u64, fh: u64, offset: i64, data: &[u8], _wf: u32, _flags: i32, _lock: Option<u64>, reply: ReplyWrite) {
        match self.lock().write(ino, fh, offset, data) {
            Ok(n) => reply.written(n),
            Err(e) => reply.error(e),
        }
    }

    /// ENOSYS makes the kernel treat FLUSH as a successful no-op and stop sending it,
    /// saving a synchronous round trip on every close(2). Data is never buffered here.
    fn flush(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _lock: u64, reply: ReplyEmpty) {
        reply.error(libc::ENOSYS);
    }

    fn release(&mut self, _req: &Request<'_>, _ino: u64, fh: u64, _flags: i32, _lock: Option<u64>, _flush: bool, reply: ReplyEmpty) {
        self.lock().release(fh);
        reply.ok();
    }

    /// ENOSYS: kernel records no_fsync and returns success without further upcalls.
    fn fsync(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _ds: bool, reply: ReplyEmpty) {
        reply.error(libc::ENOSYS);
    }

    fn opendir(&mut self, req: &Request<'_>, ino: u64, _flags: i32, reply: ReplyOpen) {
        let mut s = self.lock();
        match need(&s, ino, req, MAY_R).and_then(|_| s.listing(ino)) {
            Ok(v) => {
                let fh = s.new_fh(Handle::Dir { entries: Arc::new(v) });
                reply.opened(fh, 0);
            }
            Err(e) => reply.error(e),
        }
    }

    fn readdir(&mut self, _req: &Request<'_>, ino: u64, fh: u64, offset: i64, mut reply: ReplyDirectory) {
        let s = self.lock();
        let entries = match s.handles.get(&fh) {
            Some(Handle::Dir { entries }) => entries.clone(),
            _ => match s.listing(ino) {
                Ok(v) => Arc::new(v),
                Err(e) => return reply.error(e),
            },
        };
        drop(s);
        for (i, (ino, kind, name)) in entries.iter().enumerate().skip(offset.max(0) as usize) {
            if reply.add(*ino, (i + 1) as i64, *kind, OsStr::from_bytes(name)) {
                break;
            }
        }
        reply.ok();
    }

    fn releasedir(&mut self, _req: &Request<'_>, _ino: u64, fh: u64, _flags: i32, reply: ReplyEmpty) {
        self.lock().handles.remove(&fh);
        reply.ok();
    }

    fn fsyncdir(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _ds: bool, reply: ReplyEmpty) {
        reply.error(libc::ENOSYS);
    }

    fn statfs(&mut self, _req: &Request<'_>, _ino: u64, reply: ReplyStatfs) {
        let s = self.lock();
        let total: u64 = s.max_ram.unwrap_or(1 << 40);
        drop(s);
        let used = rss_bytes().min(total);
        let blocks = total / 4096;
        let free = (total - used) / 4096;
        reply.statfs(blocks, free, free, 1 << 32, 1 << 31, 4096, NAME_MAX as u32, 4096);
    }

    fn access(&mut self, req: &Request<'_>, ino: u64, mask: i32, reply: ReplyEmpty) {
        let s = self.lock();
        empty(need(&s, ino, req, mask), reply);
    }

    fn create(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, mode: u32, umask: u32, flags: i32, reply: ReplyCreate) {
        let mut s = self.lock();
        let name = name.as_bytes();
        if let Err(e) = need(&s, parent, req, MAY_X) {
            return reply.error(e);
        }
        let r = match s.child(parent, name) {
            Ok(ino) => {
                if flags & libc::O_EXCL != 0 {
                    Err(EEXIST)
                } else if s.cur.get(ino).map(|n| n.is_dir()).unwrap_or(false) {
                    Err(EISDIR)
                } else if !s.cur.get(ino).map(|n| may(n, req, open_mask(flags))).unwrap_or(false) {
                    Err(EACCES)
                } else if flags & libc::O_TRUNC != 0 {
                    s.resize(ino, 0).map(|_| ino)
                } else {
                    Ok(ino)
                }
            }
            Err(ENOENT) => need(&s, parent, req, MAY_W | MAY_X).and_then(|_| {
                s.create_node(parent, name, Data::File(Arc::new(Vec::new())), perm_of(mode, umask), req.uid(), req.gid())
            }),
            Err(e) => Err(e),
        };
        match r.and_then(|ino| s.attr(ino).map(|a| (ino, a))) {
            Ok((ino, a)) => {
                let fh = s.new_fh(Handle::File { ino, append: flags & libc::O_APPEND != 0 });
                reply.created(&TTL, &a, 0, fh, 0);
            }
            Err(e) => reply.error(e),
        }
    }

    fn fallocate(&mut self, _req: &Request<'_>, ino: u64, _fh: u64, offset: i64, length: i64, mode: i32, reply: ReplyEmpty) {
        if mode != 0 {
            return reply.error(EOPNOTSUPP);
        }
        let mut s = self.lock();
        let len = match s.get(ino).map(|n| &n.data) {
            Some(Data::File(d)) => d.len() as u64,
            Some(_) => return reply.error(EISDIR),
            None => return reply.error(ENOENT),
        };
        let end = (offset.max(0) + length.max(0)) as u64;
        let r = if end > len { s.resize(ino, end) } else { Ok(()) };
        empty(r, reply);
    }
}
