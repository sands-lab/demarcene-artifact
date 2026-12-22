//! FUSE adapter: thin translation of kernel requests onto the shared `State`.

use crate::vfs::{Ino, Kind, Node, State, DirH, Fh, ROOT};
use fuser::{
    FileAttr, FileType, Filesystem, ReplyAttr, ReplyCreate, ReplyData, ReplyDirectory, ReplyEmpty,
    ReplyEntry, ReplyOpen, ReplyStatfs, ReplyWrite, Request, TimeOrNow,
};
use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, SystemTime};

const TTL: Duration = Duration::from_secs(0);
const OPEN_FLAGS: u32 = fuser::consts::FOPEN_DIRECT_IO;

pub fn lock(m: &Mutex<State>) -> MutexGuard<'_, State> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Fs {
    pub st: Arc<Mutex<State>>,
}

pub fn file_type(n: &Node) -> FileType {
    match n.kind {
        Kind::File(_) => FileType::RegularFile,
        Kind::Dir(_) => FileType::Directory,
        Kind::Link(_) => FileType::Symlink,
    }
}

pub fn attr_of(ino: Ino, n: &Node) -> FileAttr {
    let size = match &n.kind {
        Kind::File(d) => d.len() as u64,
        Kind::Dir(_) => 4096,
        Kind::Link(t) => t.len() as u64,
    };
    FileAttr {
        ino,
        size,
        blocks: (size + 511) / 512,
        atime: n.atime,
        mtime: n.mtime,
        ctime: n.ctime,
        crtime: n.ctime,
        kind: file_type(n),
        perm: (n.perm & 0o7777) as u16,
        nlink: n.nlink,
        uid: n.uid,
        gid: n.gid,
        rdev: 0,
        blksize: 4096,
        flags: 0,
    }
}

fn entry(st: &State, r: Result<Ino, i32>, reply: ReplyEntry) {
    match r.and_then(|i| st.node(i).map(|n| attr_of(i, n))) {
        Ok(a) => reply.entry(&TTL, &a, 0),
        Err(e) => reply.error(e),
    }
}

fn tm(t: TimeOrNow) -> SystemTime {
    match t {
        TimeOrNow::SpecificTime(s) => s,
        TimeOrNow::Now => SystemTime::now(),
    }
}

impl Filesystem for Fs {
    fn lookup(&mut self, _req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEntry) {
        let st = lock(&self.st);
        let r = st.lookup(parent, name.as_bytes());
        entry(&st, r, reply);
    }

    fn getattr(&mut self, _req: &Request<'_>, ino: u64, reply: ReplyAttr) {
        let st = lock(&self.st);
        match st.node(ino) {
            Ok(n) => reply.attr(&TTL, &attr_of(ino, n)),
            Err(e) => reply.error(e),
        }
    }

    fn setattr(
        &mut self,
        _req: &Request<'_>,
        ino: u64,
        mode: Option<u32>,
        uid: Option<u32>,
        gid: Option<u32>,
        size: Option<u64>,
        atime: Option<TimeOrNow>,
        mtime: Option<TimeOrNow>,
        _ctime: Option<SystemTime>,
        _fh: Option<u64>,
        _crtime: Option<SystemTime>,
        _chgtime: Option<SystemTime>,
        _bkuptime: Option<SystemTime>,
        _flags: Option<u32>,
        reply: ReplyAttr,
    ) {
        let mut st = lock(&self.st);
        if let Err(e) = st.node(ino) {
            return reply.error(e);
        }
        if let Some(sz) = size {
            if let Err(e) = st.truncate(ino, sz) {
                return reply.error(e);
            }
        }
        let now = SystemTime::now();
        if mode.is_some() || uid.is_some() || gid.is_some() || atime.is_some() || mtime.is_some() {
            if let Some(n) = st.cur.get_mut(ino) {
                if let Some(m) = mode {
                    n.perm = m & 0o7777;
                }
                if let Some(u) = uid {
                    n.uid = u;
                }
                if let Some(g) = gid {
                    n.gid = g;
                }
                if let Some(a) = atime {
                    n.atime = tm(a);
                }
                if let Some(m) = mtime {
                    n.mtime = tm(m);
                }
                n.ctime = now;
            }
        }
        match st.node(ino) {
            Ok(n) => reply.attr(&TTL, &attr_of(ino, n)),
            Err(e) => reply.error(e),
        }
    }

    fn readlink(&mut self, _req: &Request<'_>, ino: u64, reply: ReplyData) {
        let st = lock(&self.st);
        match st.node(ino).map(|n| &n.kind) {
            Ok(Kind::Link(t)) => reply.data(t),
            Ok(_) => reply.error(libc::EINVAL),
            Err(e) => reply.error(e),
        }
    }

    fn mknod(
        &mut self,
        req: &Request<'_>,
        parent: u64,
        name: &OsStr,
        mode: u32,
        umask: u32,
        _rdev: u32,
        reply: ReplyEntry,
    ) {
        if mode & libc::S_IFMT != libc::S_IFREG && mode & libc::S_IFMT != 0 {
            return reply.error(libc::EPERM);
        }
        let mut st = lock(&self.st);
        let r = st.mknode(
            parent,
            name.as_bytes(),
            Kind::File(Arc::new(Vec::new())),
            mode & !umask,
            req.uid(),
            req.gid(),
        );
        entry(&st, r, reply);
    }

    fn mkdir(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, mode: u32, umask: u32, reply: ReplyEntry) {
        let mut st = lock(&self.st);
        let r = st.mknode(
            parent,
            name.as_bytes(),
            Kind::Dir(Arc::new(Default::default())),
            mode & !umask,
            req.uid(),
            req.gid(),
        );
        entry(&st, r, reply);
    }

    fn unlink(&mut self, _req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEmpty) {
        let mut st = lock(&self.st);
        match st.unlink(parent, name.as_bytes()) {
            Ok(()) => reply.ok(),
            Err(e) => reply.error(e),
        }
    }

    fn rmdir(&mut self, _req: &Request<'_>, parent: u64, name: &OsStr, reply: ReplyEmpty) {
        let mut st = lock(&self.st);
        match st.rmdir(parent, name.as_bytes()) {
            Ok(()) => reply.ok(),
            Err(e) => reply.error(e),
        }
    }

    fn symlink(&mut self, req: &Request<'_>, parent: u64, name: &OsStr, link: &Path, reply: ReplyEntry) {
        let mut st = lock(&self.st);
        let r = st.mknode(
            parent,
            name.as_bytes(),
            Kind::Link(Arc::new(link.as_os_str().as_bytes().to_vec())),
            0o777,
            req.uid(),
            req.gid(),
        );
        entry(&st, r, reply);
    }

    fn rename(
        &mut self,
        _req: &Request<'_>,
        parent: u64,
        name: &OsStr,
        newparent: u64,
        newname: &OsStr,
        flags: u32,
        reply: ReplyEmpty,
    ) {
        let mut st = lock(&self.st);
        match st.rename(parent, name.as_bytes(), newparent, newname.as_bytes(), flags) {
            Ok(()) => reply.ok(),
            Err(e) => reply.error(e),
        }
    }

    fn link(&mut self, _req: &Request<'_>, ino: u64, newparent: u64, newname: &OsStr, reply: ReplyEntry) {
        let mut st = lock(&self.st);
        let r = st.link(ino, newparent, newname.as_bytes()).map(|_| ino);
        entry(&st, r, reply);
    }

    fn open(&mut self, _req: &Request<'_>, ino: u64, flags: i32, reply: ReplyOpen) {
        let mut st = lock(&self.st);
        match st.node(ino) {
            Ok(n) => {
                if n.is_dir() && (flags & libc::O_ACCMODE) != libc::O_RDONLY {
                    return reply.error(libc::EISDIR);
                }
            }
            Err(e) => return reply.error(e),
        }
        let fh = st.next_fh;
        st.next_fh += 1;
        st.fhs.insert(fh, Fh { ino, append: flags & libc::O_APPEND != 0 });
        reply.opened(fh, OPEN_FLAGS);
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
        let st = lock(&self.st);
        match st.node(ino).map(|n| &n.kind) {
            Ok(Kind::File(d)) => {
                let off = (offset.max(0) as usize).min(d.len());
                let end = off.saturating_add(size as usize).min(d.len());
                reply.data(&d[off..end]);
            }
            Ok(Kind::Dir(_)) => reply.error(libc::EISDIR),
            Ok(_) => reply.error(libc::EINVAL),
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
        flags: i32,
        _lock_owner: Option<u64>,
        reply: ReplyWrite,
    ) {
        let mut st = lock(&self.st);
        let append = st.fhs.get(&fh).map(|f| f.append).unwrap_or(false) || flags & libc::O_APPEND != 0;
        match st.write(ino, offset.max(0) as u64, data, append) {
            Ok(n) => reply.written(n as u32),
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
        let mut st = lock(&self.st);
        if let Some(f) = st.fhs.remove(&fh) {
            st.reap(f.ino);
        }
        reply.ok();
    }

    fn fsync(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _datasync: bool, reply: ReplyEmpty) {
        reply.ok();
    }

    fn opendir(&mut self, _req: &Request<'_>, ino: u64, _flags: i32, reply: ReplyOpen) {
        let mut st = lock(&self.st);
        let (entries, parent) = match st.node(ino) {
            Ok(n) => match &n.kind {
                Kind::Dir(e) => (e.clone(), n.parent),
                _ => return reply.error(libc::ENOTDIR),
            },
            Err(e) => return reply.error(e),
        };
        let fh = st.next_fh;
        st.next_fh += 1;
        st.dhs.insert(fh, DirH { entries, ino, parent });
        reply.opened(fh, 0);
    }

    fn readdir(&mut self, _req: &Request<'_>, ino: u64, fh: u64, offset: i64, mut reply: ReplyDirectory) {
        let st = lock(&self.st);
        let (entries, parent) = match st.dhs.get(&fh) {
            Some(d) if d.ino == ino => (d.entries.clone(), d.parent),
            _ => match st.node(ino) {
                Ok(n) => match &n.kind {
                    Kind::Dir(e) => (e.clone(), n.parent),
                    _ => return reply.error(libc::ENOTDIR),
                },
                Err(e) => return reply.error(e),
            },
        };
        let mut i = offset.max(0) as usize;
        if i == 0 {
            if reply.add(ino, 1, FileType::Directory, ".") {
                return reply.ok();
            }
            i = 1;
        }
        if i == 1 {
            let p = if ino == ROOT { ROOT } else { parent };
            if reply.add(p, 2, FileType::Directory, "..") {
                return reply.ok();
            }
            i = 2;
        }
        for (k, (name, &c)) in entries.iter().enumerate().skip(i - 2) {
            let Some(cn) = st.cur.get(c) else { continue };
            if reply.add(c, (k + 3) as i64, file_type(cn), OsStr::from_bytes(name)) {
                break;
            }
        }
        reply.ok();
    }

    fn releasedir(&mut self, _req: &Request<'_>, _ino: u64, fh: u64, _flags: i32, reply: ReplyEmpty) {
        let mut st = lock(&self.st);
        st.dhs.remove(&fh);
        reply.ok();
    }

    fn fsyncdir(&mut self, _req: &Request<'_>, _ino: u64, _fh: u64, _datasync: bool, reply: ReplyEmpty) {
        reply.ok();
    }

    fn statfs(&mut self, _req: &Request<'_>, _ino: u64, reply: ReplyStatfs) {
        let st = lock(&self.st);
        let total: u64 = st.max_ram.unwrap_or(1 << 40) / 4096;
        let used = (crate::vfs::rss_bytes() / 4096).min(total);
        let files = crate::vfs::MAX_INO;
        let ffree = files.saturating_sub(st.next_ino);
        reply.statfs(total, total - used, total - used, files, ffree, 4096, 255, 4096);
    }

    fn access(&mut self, _req: &Request<'_>, ino: u64, _mask: i32, reply: ReplyEmpty) {
        let st = lock(&self.st);
        match st.node(ino) {
            Ok(_) => reply.ok(),
            Err(e) => reply.error(e),
        }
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
        let mut st = lock(&self.st);
        let name = name.as_bytes();
        let existing = match st.child(parent, name) {
            Ok(x) => x,
            Err(e) => return reply.error(e),
        };
        let ino = match existing {
            Some(i) => {
                if flags & libc::O_EXCL != 0 {
                    return reply.error(libc::EEXIST);
                }
                match st.node(i) {
                    Ok(n) if n.is_dir() => return reply.error(libc::EISDIR),
                    Err(e) => return reply.error(e),
                    _ => {}
                }
                if flags & libc::O_TRUNC != 0 {
                    if let Err(e) = st.truncate(i, 0) {
                        return reply.error(e);
                    }
                }
                i
            }
            None => match st.mknode(
                parent,
                name,
                Kind::File(Arc::new(Vec::new())),
                mode & !umask,
                req.uid(),
                req.gid(),
            ) {
                Ok(i) => i,
                Err(e) => return reply.error(e),
            },
        };
        let attr = match st.node(ino) {
            Ok(n) => attr_of(ino, n),
            Err(e) => return reply.error(e),
        };
        let fh = st.next_fh;
        st.next_fh += 1;
        st.fhs.insert(fh, Fh { ino, append: flags & libc::O_APPEND != 0 });
        reply.created(&TTL, &attr, 0, fh, OPEN_FLAGS);
    }

    fn fallocate(
        &mut self,
        _req: &Request<'_>,
        ino: u64,
        _fh: u64,
        offset: i64,
        length: i64,
        mode: i32,
        reply: ReplyEmpty,
    ) {
        if mode != 0 {
            return reply.error(libc::EOPNOTSUPP);
        }
        let mut st = lock(&self.st);
        let len = match st.node(ino).map(|n| &n.kind) {
            Ok(Kind::File(d)) => d.len() as u64,
            Ok(Kind::Dir(_)) => return reply.error(libc::EISDIR),
            Ok(_) => return reply.error(libc::EINVAL),
            Err(e) => return reply.error(e),
        };
        let end = (offset.max(0) + length.max(0)) as u64;
        if end > len {
            if let Err(e) = st.truncate(ino, end) {
                return reply.error(e);
            }
        }
        reply.ok();
    }
}
