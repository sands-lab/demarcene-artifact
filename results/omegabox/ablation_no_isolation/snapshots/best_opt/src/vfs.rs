//! In-memory copy-on-write VFS state: persistent inode trie, branches, checkpoints.
//!
//! Every branch / checkpoint is a `Tree` (a persistent 64-way radix trie keyed by
//! inode number with `Arc`-shared nodes). Taking a checkpoint or creating a branch
//! is an O(1) `Arc` clone; the first mutation after a snapshot path-copies only
//! the touched trie nodes (O(delta)).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::SystemTime;

pub type Ino = u64;
pub const ROOT: Ino = 1;
pub type R<T> = Result<T, i32>;

const LBITS: u64 = 6;
const FAN: usize = 64;
const LEVELS: u64 = 5;
pub const MAX_INO: u64 = 1 << (LBITS * LEVELS);
const MAX_FILE: u64 = 1 << 34;

pub type Entries = BTreeMap<Vec<u8>, Ino>;

#[derive(Clone)]
pub enum Kind {
    File(Arc<Vec<u8>>),
    Dir(Arc<Entries>),
    Link(Arc<Vec<u8>>),
}

#[derive(Clone)]
pub struct Node {
    pub kind: Kind,
    pub perm: u32,
    pub uid: u32,
    pub gid: u32,
    pub nlink: u32,
    pub atime: SystemTime,
    pub mtime: SystemTime,
    pub ctime: SystemTime,
    pub parent: Ino,
}

impl Node {
    pub fn is_dir(&self) -> bool {
        matches!(self.kind, Kind::Dir(_))
    }
}

/// Same visible content (used by diff / commit).
pub fn same_content(a: &Node, b: &Node) -> bool {
    match (&a.kind, &b.kind) {
        (Kind::File(x), Kind::File(y)) => (Arc::ptr_eq(x, y) || x == y) && a.perm == b.perm,
        (Kind::Link(x), Kind::Link(y)) => x == y,
        (Kind::Dir(_), Kind::Dir(_)) => true,
        _ => false,
    }
}

pub fn same_kind(a: &Node, b: &Node) -> bool {
    std::mem::discriminant(&a.kind) == std::mem::discriminant(&b.kind)
}

#[derive(Clone)]
enum TNode {
    Inner(Vec<Option<Arc<TNode>>>),
    Leaf(Vec<Option<Arc<Node>>>),
}

impl TNode {
    fn empty(level: u64) -> TNode {
        if level == LEVELS - 1 {
            TNode::Leaf(vec![None; FAN])
        } else {
            TNode::Inner(vec![None; FAN])
        }
    }
}

fn idx(ino: Ino, level: u64) -> usize {
    ((ino >> (LBITS * (LEVELS - 1 - level))) as usize) & (FAN - 1)
}

#[derive(Clone)]
pub struct Tree {
    root: Arc<TNode>,
}

impl Tree {
    pub fn new() -> Tree {
        Tree { root: Arc::new(TNode::empty(0)) }
    }

    pub fn get(&self, ino: Ino) -> Option<&Arc<Node>> {
        if ino >= MAX_INO {
            return None;
        }
        let mut n: &TNode = &self.root;
        let mut level = 0;
        loop {
            match n {
                TNode::Inner(v) => {
                    n = v[idx(ino, level)].as_deref()?;
                    level += 1;
                }
                TNode::Leaf(v) => return v[idx(ino, level)].as_ref(),
            }
        }
    }

    fn slot(n: &mut TNode, ino: Ino, level: u64) -> &mut Option<Arc<Node>> {
        let i = idx(ino, level);
        match n {
            TNode::Inner(v) => {
                let c = v[i].get_or_insert_with(|| Arc::new(TNode::empty(level + 1)));
                Tree::slot(Arc::make_mut(c), ino, level + 1)
            }
            TNode::Leaf(v) => &mut v[i],
        }
    }

    pub fn get_mut(&mut self, ino: Ino) -> Option<&mut Node> {
        self.get(ino)?;
        Tree::slot(Arc::make_mut(&mut self.root), ino, 0)
            .as_mut()
            .map(Arc::make_mut)
    }

    pub fn insert(&mut self, ino: Ino, node: Node) {
        *Tree::slot(Arc::make_mut(&mut self.root), ino, 0) = Some(Arc::new(node));
    }

    pub fn remove(&mut self, ino: Ino) {
        if self.get(ino).is_some() {
            *Tree::slot(Arc::make_mut(&mut self.root), ino, 0) = None;
        }
    }

    pub fn same_root(&self, o: &Tree) -> bool {
        Arc::ptr_eq(&self.root, &o.root)
    }

    /// Inodes whose node differs (by pointer) between two trees; skips shared trie subtrees.
    pub fn changed_inos(&self, o: &Tree) -> Vec<Ino> {
        let mut out = Vec::new();
        if !self.same_root(o) {
            tdiff(Some(&*self.root), Some(&*o.root), 0, &mut out);
        }
        out
    }
}

fn tdiff(a: Option<&TNode>, b: Option<&TNode>, prefix: u64, out: &mut Vec<Ino>) {
    let leafy = matches!(a.or(b), Some(TNode::Leaf(_)));
    for i in 0..FAN {
        let p = (prefix << LBITS) | i as u64;
        if leafy {
            let x = match a {
                Some(TNode::Leaf(v)) => v[i].as_ref(),
                _ => None,
            };
            let y = match b {
                Some(TNode::Leaf(v)) => v[i].as_ref(),
                _ => None,
            };
            match (x, y) {
                (None, None) => {}
                (Some(x), Some(y)) if Arc::ptr_eq(x, y) => {}
                _ => out.push(p),
            }
        } else {
            let x = match a {
                Some(TNode::Inner(v)) => v[i].as_ref(),
                _ => None,
            };
            let y = match b {
                Some(TNode::Inner(v)) => v[i].as_ref(),
                _ => None,
            };
            match (x, y) {
                (None, None) => {}
                (Some(x), Some(y)) if Arc::ptr_eq(x, y) => {}
                _ => tdiff(x.map(|n| &**n), y.map(|n| &**n), p, out),
            }
        }
    }
}

/// Full path listing (relative, '/'-separated bytes) of a tree.
/// `dirs` controls whether directories are included.
pub fn listing(t: &Tree, dirs: bool) -> BTreeMap<Vec<u8>, Arc<Node>> {
    let mut out = BTreeMap::new();
    let mut prefix = Vec::new();
    walk(t, ROOT, &mut prefix, dirs, &mut out);
    out
}

fn walk(t: &Tree, ino: Ino, prefix: &mut Vec<u8>, dirs: bool, out: &mut BTreeMap<Vec<u8>, Arc<Node>>) {
    let Some(n) = t.get(ino) else { return };
    let Kind::Dir(e) = &n.kind else { return };
    for (name, &c) in e.iter() {
        let Some(cn) = t.get(c) else { continue };
        let len = prefix.len();
        if len > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(name);
        if cn.is_dir() {
            if dirs {
                out.insert(prefix.clone(), cn.clone());
            }
            walk(t, c, prefix, dirs, out);
        } else {
            out.insert(prefix.clone(), cn.clone());
        }
        prefix.truncate(len);
    }
}

pub struct Diff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub deleted: Vec<String>,
}

impl Diff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.deleted.is_empty()
    }
}

fn pstr(p: &[u8]) -> String {
    String::from_utf8_lossy(p).into_owned()
}

/// Exact structural diff from `a` (old) to `b` (new) over regular files and symlinks.
///
/// `parents_exact` asserts every reachable node's `parent` field names its containing
/// directory (true unless hard links were ever created); it enables an O(delta) walk that
/// only descends into directories on the ancestor chains of changed inodes.
pub fn diff(a: &Tree, b: &Tree, parents_exact: bool) -> Diff {
    let mut d = Diff { added: vec![], modified: vec![], deleted: vec![] };
    if a.same_root(b) {
        return d;
    }
    if parents_exact {
        let changed = a.changed_inos(b);
        if changed.is_empty() {
            return d;
        }
        let mut w = DeltaWalk {
            a,
            b,
            changed: changed.iter().copied().collect(),
            ma: HashSet::new(),
            mb: HashSet::new(),
            added: vec![],
            modified: vec![],
            deleted: vec![],
        };
        for &ino in &changed {
            mark_chain(a, ino, &mut w.ma);
            mark_chain(b, ino, &mut w.mb);
        }
        w.dir(ROOT, ROOT, &mut Vec::new());
        for (src, dst) in [(&mut w.added, &mut d.added), (&mut w.modified, &mut d.modified), (&mut w.deleted, &mut d.deleted)] {
            src.sort_unstable();
            *dst = src.iter().map(|p| pstr(p)).collect();
        }
        return d;
    }
    let la = listing(a, false);
    let lb = listing(b, false);
    for (p, nb) in lb.iter() {
        match la.get(p) {
            None => d.added.push(pstr(p)),
            Some(na) => {
                if !(Arc::ptr_eq(na, nb) || same_content(na, nb)) {
                    d.modified.push(pstr(p));
                }
            }
        }
    }
    for p in la.keys() {
        if !lb.contains_key(p) {
            d.deleted.push(pstr(p));
        }
    }
    d
}

/// Mark every ancestor directory of `ino` in tree `t`.
fn mark_chain(t: &Tree, ino: Ino, m: &mut HashSet<Ino>) {
    let Some(n) = t.get(ino) else { return };
    let mut p = n.parent;
    loop {
        if !m.insert(p) || p == ROOT {
            return;
        }
        match t.get(p) {
            Some(n) => p = n.parent,
            None => return,
        }
    }
}

struct DeltaWalk<'a> {
    a: &'a Tree,
    b: &'a Tree,
    changed: HashSet<Ino>,
    ma: HashSet<Ino>,
    mb: HashSet<Ino>,
    added: Vec<Vec<u8>>,
    modified: Vec<Vec<u8>>,
    deleted: Vec<Vec<u8>>,
}

impl DeltaWalk<'_> {
    fn push(prefix: &mut Vec<u8>, name: &[u8]) -> usize {
        let len = prefix.len();
        if len > 0 {
            prefix.push(b'/');
        }
        prefix.extend_from_slice(name);
        len
    }

    /// Record every file/symlink beneath (or at) `ino` in tree `t` into `out`.
    fn all(t: &Tree, ino: Ino, prefix: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
        let Some(n) = t.get(ino) else { return };
        match &n.kind {
            Kind::Dir(e) => {
                for (name, &c) in e.iter() {
                    let len = Self::push(prefix, name);
                    Self::all(t, c, prefix, out);
                    prefix.truncate(len);
                }
            }
            _ => out.push(prefix.clone()),
        }
    }

    fn dir(&mut self, ia: Ino, ib: Ino, prefix: &mut Vec<u8>) {
        let (Some(na), Some(nb)) = (self.a.get(ia), self.b.get(ib)) else { return };
        let (Kind::Dir(ea), Kind::Dir(eb)) = (&na.kind, &nb.kind) else { return };
        let (ea, eb) = (ea.clone(), eb.clone());
        let mut ia_it = ea.iter().peekable();
        let mut ib_it = eb.iter().peekable();
        loop {
            let ord = match (ia_it.peek(), ib_it.peek()) {
                (None, None) => break,
                (Some(_), None) => std::cmp::Ordering::Less,
                (None, Some(_)) => std::cmp::Ordering::Greater,
                (Some((x, _)), Some((y, _))) => x.cmp(y),
            };
            match ord {
                std::cmp::Ordering::Less => {
                    let (name, &c) = ia_it.next().unwrap();
                    let len = Self::push(prefix, name);
                    Self::all(self.a, c, prefix, &mut self.deleted);
                    prefix.truncate(len);
                }
                std::cmp::Ordering::Greater => {
                    let (name, &c) = ib_it.next().unwrap();
                    let len = Self::push(prefix, name);
                    Self::all(self.b, c, prefix, &mut self.added);
                    prefix.truncate(len);
                }
                std::cmp::Ordering::Equal => {
                    let (name, &ca) = ia_it.next().unwrap();
                    let (_, &cb) = ib_it.next().unwrap();
                    let len = Self::push(prefix, name);
                    self.entry(ca, cb, prefix);
                    prefix.truncate(len);
                }
            }
        }
    }

    fn entry(&mut self, ca: Ino, cb: Ino, prefix: &mut Vec<u8>) {
        let (Some(na), Some(nb)) = (self.a.get(ca), self.b.get(cb)) else {
            if self.a.get(ca).is_some() {
                Self::all(self.a, ca, prefix, &mut self.deleted);
            }
            if self.b.get(cb).is_some() {
                Self::all(self.b, cb, prefix, &mut self.added);
            }
            return;
        };
        match (na.is_dir(), nb.is_dir()) {
            (true, true) => {
                let same = ca == cb
                    && Arc::ptr_eq(na, nb)
                    && !self.changed.contains(&ca)
                    && !self.ma.contains(&ca)
                    && !self.mb.contains(&cb);
                if !same {
                    self.dir(ca, cb, prefix);
                }
            }
            (true, false) => {
                Self::all(self.a, ca, prefix, &mut self.deleted);
                self.added.push(prefix.clone());
            }
            (false, true) => {
                self.deleted.push(prefix.clone());
                Self::all(self.b, cb, prefix, &mut self.added);
            }
            (false, false) => {
                if !(Arc::ptr_eq(na, nb) || same_content(na, nb)) {
                    self.modified.push(prefix.clone());
                }
            }
        }
    }
}

pub struct Fh {
    pub ino: Ino,
    pub append: bool,
}

pub struct DirH {
    pub entries: Arc<Entries>,
    pub ino: Ino,
    pub parent: Ino,
}

pub struct Branch {
    pub tree: Tree,
    pub head: String,
}

pub struct Ckpt {
    pub tree: Tree,
    /// DAG lineage; recorded for completeness, not consulted yet.
    #[allow(dead_code)]
    pub parent: Option<String>,
    pub branch: String,
    pub root: bool,
}

pub struct State {
    pub project: PathBuf,
    pub mount_arg: PathBuf,
    pub mount: PathBuf,
    /// Live tree of the active branch (the active branch's `Branch.tree` is a placeholder).
    pub cur: Tree,
    pub active: String,
    pub branches: BTreeMap<String, Branch>,
    pub ckpts: BTreeMap<String, Ckpt>,
    pub ckpt_seq: u64,
    /// Checkpoint mirroring the host project contents (c0 or latest commit root).
    pub base: String,
    pub next_ino: Ino,
    pub fhs: HashMap<u64, Fh>,
    pub dhs: HashMap<u64, DirH>,
    pub next_fh: u64,
    pub max_ram: Option<u64>,
    pub rss_cache: u64,
    pub growth: u64,
    /// Set once any hard link exists; node `parent` fields are then no longer exact.
    pub hardlinks: bool,
}

pub fn now() -> SystemTime {
    SystemTime::now()
}

pub fn rss_bytes() -> u64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: u64 = s.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    pages * if ps > 0 { ps as u64 } else { 4096 }
}

pub fn errstr(e: i32) -> String {
    std::io::Error::from_raw_os_error(e).to_string()
}

impl State {
    pub fn new(project: PathBuf, mount_arg: PathBuf, mount: PathBuf, max_ram: Option<u64>) -> State {
        State {
            project,
            mount_arg,
            mount,
            cur: Tree::new(),
            active: "main".into(),
            branches: BTreeMap::new(),
            ckpts: BTreeMap::new(),
            ckpt_seq: 0,
            base: "c0".into(),
            next_ino: 2,
            fhs: HashMap::new(),
            dhs: HashMap::new(),
            next_fh: 1,
            max_ram,
            rss_cache: 0,
            growth: 0,
            hardlinks: false,
        }
    }

    pub fn init_root(&mut self, perm: u32, uid: u32, gid: u32) {
        let t = now();
        self.cur.insert(
            ROOT,
            Node {
                kind: Kind::Dir(Arc::new(BTreeMap::new())),
                perm: perm & 0o7777,
                uid,
                gid,
                nlink: 2,
                atime: t,
                mtime: t,
                ctime: t,
                parent: ROOT,
            },
        );
    }

    pub fn finish_init(&mut self) {
        self.ckpts.insert(
            "c0".into(),
            Ckpt { tree: self.cur.clone(), parent: None, branch: "main".into(), root: true },
        );
        self.branches.insert("main".into(), Branch { tree: Tree::new(), head: "c0".into() });
    }

    // ---------------------------------------------------------------- memory cap

    pub fn ram_check(&mut self, extra: u64) -> R<()> {
        let Some(cap) = self.max_ram else { return Ok(()) };
        self.growth += extra;
        if self.growth > (1 << 20) || extra > (1 << 20) || self.rss_cache == 0 {
            self.rss_cache = rss_bytes();
            self.growth = 0;
        }
        if self.rss_cache + extra > cap {
            Err(libc::ENOSPC)
        } else {
            Ok(())
        }
    }

    // ---------------------------------------------------------------- POSIX core

    pub fn node(&self, ino: Ino) -> R<&Arc<Node>> {
        self.cur.get(ino).ok_or(libc::ENOENT)
    }

    pub fn entries(&self, ino: Ino) -> R<&Arc<Entries>> {
        match &self.node(ino)?.kind {
            Kind::Dir(e) => Ok(e),
            _ => Err(libc::ENOTDIR),
        }
    }

    pub fn child(&self, parent: Ino, name: &[u8]) -> R<Option<Ino>> {
        let e = self.entries(parent)?;
        if name.len() > 255 {
            return Err(libc::ENAMETOOLONG);
        }
        if name == b"." {
            return Ok(Some(parent));
        }
        if name == b".." {
            return Ok(Some(self.node(parent)?.parent));
        }
        Ok(e.get(name).copied())
    }

    pub fn lookup(&self, parent: Ino, name: &[u8]) -> R<Ino> {
        self.child(parent, name)?.ok_or(libc::ENOENT)
    }

    fn alloc_ino(&mut self) -> R<Ino> {
        if self.next_ino >= MAX_INO {
            return Err(libc::ENOSPC);
        }
        let i = self.next_ino;
        self.next_ino += 1;
        Ok(i)
    }

    fn add_entry(&mut self, parent: Ino, name: &[u8], ino: Ino, t: SystemTime) {
        if let Some(p) = self.cur.get_mut(parent) {
            if let Kind::Dir(e) = &mut p.kind {
                Arc::make_mut(e).insert(name.to_vec(), ino);
            }
            p.mtime = t;
            p.ctime = t;
        }
    }

    fn del_entry(&mut self, parent: Ino, name: &[u8], t: SystemTime) {
        if let Some(p) = self.cur.get_mut(parent) {
            if let Kind::Dir(e) = &mut p.kind {
                Arc::make_mut(e).remove(name);
            }
            p.mtime = t;
            p.ctime = t;
        }
    }

    pub fn mknode(&mut self, parent: Ino, name: &[u8], kind: Kind, perm: u32, uid: u32, gid: u32) -> R<Ino> {
        if name.is_empty() || name.contains(&b'/') {
            return Err(libc::EINVAL);
        }
        if self.child(parent, name)?.is_some() {
            return Err(libc::EEXIST);
        }
        let extra = match &kind {
            Kind::File(d) => d.len() as u64,
            _ => 0,
        };
        self.ram_check(extra + 256)?;
        let ino = self.alloc_ino()?;
        let t = now();
        let dir = matches!(kind, Kind::Dir(_));
        self.cur.insert(
            ino,
            Node {
                kind,
                perm: perm & 0o7777,
                uid,
                gid,
                nlink: if dir { 2 } else { 1 },
                atime: t,
                mtime: t,
                ctime: t,
                parent,
            },
        );
        self.add_entry(parent, name, ino, t);
        if dir {
            self.adj_nlink(parent, 1);
        }
        Ok(ino)
    }

    /// Directory link counts track subdirectories (2 + #subdirs).
    fn adj_nlink(&mut self, ino: Ino, delta: i32) {
        if delta == 0 {
            return;
        }
        if let Some(n) = self.cur.get_mut(ino) {
            n.nlink = (n.nlink as i64 + delta as i64).max(0) as u32;
        }
    }

    pub fn is_open(&self, ino: Ino) -> bool {
        self.fhs.values().any(|f| f.ino == ino)
    }

    /// Drop an inode that has no links and no open handles.
    pub fn reap(&mut self, ino: Ino) {
        let dead = matches!(self.cur.get(ino), Some(n) if n.nlink == 0);
        if dead && !self.is_open(ino) {
            self.cur.remove(ino);
        }
    }

    pub fn unlink(&mut self, parent: Ino, name: &[u8]) -> R<()> {
        let ino = self.lookup(parent, name)?;
        if self.node(ino)?.is_dir() {
            return Err(libc::EISDIR);
        }
        let t = now();
        self.del_entry(parent, name, t);
        if let Some(n) = self.cur.get_mut(ino) {
            n.nlink = n.nlink.saturating_sub(1);
            n.ctime = t;
        }
        self.reap(ino);
        Ok(())
    }

    pub fn rmdir(&mut self, parent: Ino, name: &[u8]) -> R<()> {
        if name == b"." {
            return Err(libc::EINVAL);
        }
        if name == b".." {
            return Err(libc::ENOTEMPTY);
        }
        let ino = self.lookup(parent, name)?;
        match &self.node(ino)?.kind {
            Kind::Dir(e) => {
                if !e.is_empty() {
                    return Err(libc::ENOTEMPTY);
                }
            }
            _ => return Err(libc::ENOTDIR),
        }
        if ino == ROOT {
            return Err(libc::EBUSY);
        }
        let t = now();
        self.del_entry(parent, name, t);
        self.cur.remove(ino);
        self.adj_nlink(parent, -1);
        Ok(())
    }

    fn is_ancestor(&self, anc: Ino, mut d: Ino) -> R<bool> {
        let mut guard = 0;
        loop {
            if d == anc {
                return Ok(true);
            }
            if d == ROOT {
                return Ok(false);
            }
            d = self.node(d)?.parent;
            guard += 1;
            if guard > 1_000_000 {
                return Ok(false);
            }
        }
    }

    pub fn rename(&mut self, p: Ino, name: &[u8], np: Ino, nn: &[u8], flags: u32) -> R<()> {
        if name.len() > 255 || nn.len() > 255 {
            return Err(libc::ENAMETOOLONG);
        }
        if name == b"." || name == b".." || nn == b"." || nn == b".." {
            return Err(libc::EINVAL);
        }
        let src = self.lookup(p, name)?;
        self.entries(np)?;
        let dst = self.child(np, nn)?;
        let src_dir = self.node(src)?.is_dir();
        if src_dir && self.is_ancestor(src, np)? {
            return Err(libc::EINVAL);
        }
        const NOREPLACE: u32 = 1;
        const EXCHANGE: u32 = 2;
        let t = now();
        if flags & EXCHANGE != 0 {
            let d = dst.ok_or(libc::ENOENT)?;
            let d_dir = self.node(d)?.is_dir();
            if d_dir && self.is_ancestor(d, p)? {
                return Err(libc::EINVAL);
            }
            self.add_entry(p, name, d, t);
            self.add_entry(np, nn, src, t);
            if let Some(n) = self.cur.get_mut(src) {
                n.parent = np;
                n.ctime = t;
            }
            if let Some(n) = self.cur.get_mut(d) {
                n.parent = p;
                n.ctime = t;
            }
            if p != np {
                let delta = d_dir as i32 - src_dir as i32;
                self.adj_nlink(p, delta);
                self.adj_nlink(np, -delta);
            }
            return Ok(());
        }
        let mut dst_dir = false;
        if let Some(d) = dst {
            if d == src {
                return Ok(());
            }
            if flags & NOREPLACE != 0 {
                return Err(libc::EEXIST);
            }
            match &self.node(d)?.kind {
                Kind::Dir(e) => {
                    if !src_dir {
                        return Err(libc::EISDIR);
                    }
                    if !e.is_empty() {
                        return Err(libc::ENOTEMPTY);
                    }
                    dst_dir = true;
                }
                _ => {
                    if src_dir {
                        return Err(libc::ENOTDIR);
                    }
                }
            }
        }
        self.del_entry(p, name, t);
        if let Some(d) = dst {
            if dst_dir {
                self.cur.remove(d);
            } else {
                if let Some(n) = self.cur.get_mut(d) {
                    n.nlink = n.nlink.saturating_sub(1);
                    n.ctime = t;
                }
                self.reap(d);
            }
        }
        self.add_entry(np, nn, src, t);
        if let Some(n) = self.cur.get_mut(src) {
            n.parent = np;
            n.ctime = t;
        }
        if dst_dir {
            self.adj_nlink(np, -1);
        }
        if src_dir {
            self.adj_nlink(p, -1);
            self.adj_nlink(np, 1);
        }
        Ok(())
    }

    pub fn link(&mut self, ino: Ino, np: Ino, nn: &[u8]) -> R<()> {
        if self.node(ino)?.is_dir() {
            return Err(libc::EPERM);
        }
        if self.child(np, nn)?.is_some() {
            return Err(libc::EEXIST);
        }
        let t = now();
        self.hardlinks = true;
        self.add_entry(np, nn, ino, t);
        if let Some(n) = self.cur.get_mut(ino) {
            n.nlink += 1;
            n.ctime = t;
        }
        Ok(())
    }

    pub fn truncate(&mut self, ino: Ino, size: u64) -> R<()> {
        let cur_len = match &self.node(ino)?.kind {
            Kind::File(d) => d.len() as u64,
            Kind::Dir(_) => return Err(libc::EISDIR),
            Kind::Link(_) => return Err(libc::EINVAL),
        };
        if size > MAX_FILE {
            return Err(libc::EFBIG);
        }
        if size > cur_len {
            self.ram_check(size - cur_len)?;
        }
        let t = now();
        let n = self.cur.get_mut(ino).ok_or(libc::ENOENT)?;
        if size != cur_len {
            if let Kind::File(d) = &mut n.kind {
                let v = Arc::make_mut(d);
                v.resize(size as usize, 0);
                if size < cur_len {
                    v.shrink_to_fit();
                }
            }
        }
        n.mtime = t;
        n.ctime = t;
        Ok(())
    }

    pub fn write(&mut self, ino: Ino, off: u64, data: &[u8], append: bool) -> R<usize> {
        let cur_len = match &self.node(ino)?.kind {
            Kind::File(d) => d.len() as u64,
            Kind::Dir(_) => return Err(libc::EISDIR),
            Kind::Link(_) => return Err(libc::EINVAL),
        };
        let off = if append { cur_len } else { off };
        let end = off + data.len() as u64;
        if end > MAX_FILE {
            return Err(libc::EFBIG);
        }
        if end > cur_len {
            self.ram_check(end - cur_len)?;
        }
        let t = now();
        let n = self.cur.get_mut(ino).ok_or(libc::ENOENT)?;
        if let Kind::File(d) = &mut n.kind {
            let v = Arc::make_mut(d);
            let (o, e) = (off as usize, end as usize);
            if e > v.len() {
                v.resize(e, 0);
            }
            v[o..e].copy_from_slice(data);
        }
        n.mtime = t;
        n.ctime = t;
        Ok(data.len())
    }

    pub fn set_content(&mut self, ino: Ino, data: Vec<u8>) -> R<()> {
        self.ram_check(data.len() as u64)?;
        let t = now();
        let n = self.cur.get_mut(ino).ok_or(libc::ENOENT)?;
        match &mut n.kind {
            Kind::File(d) => *d = Arc::new(data),
            Kind::Dir(_) => return Err(libc::EISDIR),
            Kind::Link(_) => return Err(libc::EINVAL),
        }
        n.mtime = t;
        n.ctime = t;
        Ok(())
    }

    // ---------------------------------------------------------------- DAG ops

    pub fn tree_of(&self, b: &str) -> Option<Tree> {
        if b == self.active {
            Some(self.cur.clone())
        } else {
            self.branches.get(b).map(|x| x.tree.clone())
        }
    }

    pub fn resolve_ref(&self, r: &str) -> Option<Tree> {
        if let Some(c) = self.ckpts.get(r) {
            Some(c.tree.clone())
        } else {
            self.tree_of(r)
        }
    }

    /// Keep inodes referenced by open handles alive (as unlinked orphans) across tree swaps.
    fn fixup_handles(&mut self, old: &Tree) {
        let inos: Vec<Ino> = self.fhs.values().map(|f| f.ino).collect();
        for ino in inos {
            if self.cur.get(ino).is_none() {
                if let Some(n) = old.get(ino) {
                    let mut n = (**n).clone();
                    n.nlink = 0;
                    self.cur.insert(ino, n);
                }
            }
        }
    }

    pub fn set_tree(&mut self, b: &str, t: Tree) {
        if b == self.active {
            let old = std::mem::replace(&mut self.cur, t);
            self.fixup_handles(&old);
        } else if let Some(x) = self.branches.get_mut(b) {
            x.tree = t;
        }
    }

    pub fn next_ckpt_id(&mut self) -> String {
        loop {
            self.ckpt_seq += 1;
            let id = format!("c{}", self.ckpt_seq);
            if !self.ckpts.contains_key(&id) {
                return id;
            }
        }
    }

    pub fn head(&self, b: &str) -> String {
        self.branches.get(b).map(|x| x.head.clone()).unwrap_or_default()
    }

    pub fn checkpoint(&mut self, id: Option<String>) -> Result<(String, String, String), String> {
        let id = match id {
            Some(s) => {
                if s.is_empty() {
                    return Err("checkpoint id must not be empty".into());
                }
                if self.ckpts.contains_key(&s) {
                    return Err(format!("checkpoint already exists: {s}"));
                }
                s
            }
            None => self.next_ckpt_id(),
        };
        let active = self.active.clone();
        let parent = self.head(&active);
        self.ckpts.insert(
            id.clone(),
            Ckpt { tree: self.cur.clone(), parent: Some(parent.clone()), branch: active.clone(), root: false },
        );
        if let Some(b) = self.branches.get_mut(&active) {
            b.head = id.clone();
        }
        Ok((id, parent, active))
    }

    pub fn branch_create(&mut self, name: &str, from_ckpt: Option<&str>, from_branch: Option<&str>) -> Result<String, String> {
        if name.is_empty() {
            return Err("branch name must not be empty".into());
        }
        if self.branches.contains_key(name) {
            return Err(format!("branch already exists: {name}"));
        }
        let (tree, base) = if let Some(c) = from_ckpt {
            let ck = self.ckpts.get(c).ok_or_else(|| format!("no such checkpoint: {c}"))?;
            (ck.tree.clone(), c.to_string())
        } else if let Some(b) = from_branch {
            let t = self.tree_of(b).ok_or_else(|| format!("no such branch: {b}"))?;
            (t, self.head(b))
        } else {
            (self.cur.clone(), self.head(&self.active.clone()))
        };
        self.branches.insert(name.to_string(), Branch { tree, head: base.clone() });
        Ok(base)
    }

    pub fn switch(&mut self, name: &str) -> Result<String, String> {
        if name == self.active {
            return Ok(self.head(name));
        }
        let b = self.branches.get_mut(name).ok_or_else(|| format!("no such branch: {name}"))?;
        let t = std::mem::replace(&mut b.tree, Tree::new());
        let old_name = std::mem::replace(&mut self.active, name.to_string());
        let old = std::mem::replace(&mut self.cur, t);
        self.fixup_handles(&old);
        if let Some(ob) = self.branches.get_mut(&old_name) {
            ob.tree = old;
        }
        Ok(self.head(name))
    }

    pub fn restore(&mut self, ckpt: &str, branch: &str) -> Result<(), String> {
        if !self.branches.contains_key(branch) {
            return Err(format!("no such branch: {branch}"));
        }
        let t = self.ckpts.get(ckpt).ok_or_else(|| format!("no such checkpoint: {ckpt}"))?.tree.clone();
        self.set_tree(branch, t);
        if let Some(b) = self.branches.get_mut(branch) {
            b.head = ckpt.to_string();
        }
        Ok(())
    }

    pub fn diff_list(&self, branch: &str, against: &str) -> Result<Diff, String> {
        let b = self.tree_of(branch).ok_or_else(|| format!("no such branch: {branch}"))?;
        let a = self.resolve_ref(against).ok_or_else(|| format!("no such checkpoint or branch: {against}"))?;
        Ok(diff(&a, &b, !self.hardlinks))
    }

    pub fn base_tree(&self) -> Tree {
        self.ckpts.get(&self.base).map(|c| c.tree.clone()).unwrap_or_else(Tree::new)
    }

    pub fn dirty(&self) -> bool {
        let base = self.base_tree();
        !self.cur.same_root(&base) && !diff(&base, &self.cur, !self.hardlinks).is_empty()
    }

    fn drop_ckpts(&mut self, pred: impl Fn(&Ckpt) -> bool) {
        let heads: Vec<String> = self.branches.values().map(|b| b.head.clone()).collect();
        let base = self.base.clone();
        self.ckpts.retain(|id, c| c.root || *id == base || heads.contains(id) || !pred(&*c));
    }

    pub fn abort(&mut self, branch: Option<&str>, reset_all: bool) -> Result<Vec<String>, String> {
        let base_tree = self.base_tree();
        let base = self.base.clone();
        let mut reclaimed: Vec<String>;
        match branch {
            Some(b) if !reset_all => {
                if !self.branches.contains_key(b) {
                    return Err(format!("no such branch: {b}"));
                }
                if b == "main" {
                    self.set_tree("main", base_tree);
                    self.branches.get_mut("main").unwrap().head = base;
                } else {
                    if self.active == b {
                        self.switch("main")?;
                    }
                    self.branches.remove(b);
                }
                let bn = b.to_string();
                self.drop_ckpts(|c| c.branch == bn);
                reclaimed = vec![b.to_string()];
            }
            _ => {
                reclaimed = self.branches.keys().cloned().collect();
                if self.active != "main" {
                    self.switch("main")?;
                }
                self.branches.retain(|k, _| k == "main");
                self.set_tree("main", base_tree);
                self.branches.get_mut("main").unwrap().head = base;
                self.drop_ckpts(|_| true);
            }
        }
        reclaimed.sort();
        unsafe {
            libc::malloc_trim(0);
        }
        self.rss_cache = 0;
        Ok(reclaimed)
    }
}
