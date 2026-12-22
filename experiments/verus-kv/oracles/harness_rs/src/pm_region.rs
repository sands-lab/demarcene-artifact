//! Persistent memory region implementations:
//! - `PmRegion`: Exterior byte-addressable persistent memory trait.
//! - `VolatilePmMock`: Optane-speed in-memory proxy (`pmemmock`).
//! - `FileBackedPm`: POSIX `mmap(MAP_SHARED)` + `msync(MS_SYNC)` file-backed PM.
//! - `AdversarialPmRegion`: Held-out Tier-1 crash/reorder/bit-flip fault injector.

use std::collections::BTreeSet;
use std::fs::{File, OpenOptions};
use std::path::Path;

use crate::flat_kv_trait::KvError;

/// Cacheline granularity used for dirty tracking and partial-flush crash modeling.
pub const CACHELINE_SIZE: usize = 64;

/// 8-byte atomic persistence granularity (matching x86-64/PMEM word semantics).
pub const ATOMIC_WORD_SIZE: usize = 8;

/// I/O statistics collected across all `PmRegion` backends.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PmStats {
    pub read_ops: u64,
    pub write_ops: u64,
    pub bytes_written: u64,
    pub flush_ops: u64,
}

/// Exterior byte-addressable persistent memory trait.
pub trait PmRegion {
    fn len(&self) -> usize;

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, KvError>;

    fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), KvError>;

    fn flush(&mut self) -> Result<(), KvError>;

    fn stats(&self) -> PmStats;

    fn reset_stats(&mut self);
}

// ---------------------------------------------------------------------------
// 1. VolatilePmMock (Optane-speed in-memory proxy)
// ---------------------------------------------------------------------------

/// Memory-speed persistent memory mock (`VolatileMemoryMockingPersistentMemoryRegion` proxy).
#[derive(Debug, Clone)]
pub struct VolatilePmMock {
    buf: Vec<u8>,
    durable: Vec<u8>,
    stats: PmStats,
}

impl VolatilePmMock {
    pub fn new(size: usize) -> Self {
        Self {
            buf: vec![0u8; size],
            durable: vec![0u8; size],
            stats: PmStats::default(),
        }
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Self {
        let durable = bytes.clone();
        Self {
            buf: bytes,
            durable,
            stats: PmStats::default(),
        }
    }

    /// Return a copy of the durable (last flushed) image.
    pub fn durable_image(&self) -> Vec<u8> {
        self.durable.clone()
    }

    /// Simulate a clean reboot using only the last flushed durable image.
    pub fn reboot_durable(&self) -> Self {
        Self::from_bytes(self.durable.clone())
    }
}

impl PmRegion for VolatilePmMock {
    fn len(&self) -> usize {
        self.buf.len()
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, KvError> {
        let end = offset.checked_add(len).ok_or(KvError::IoError)?;
        if end > self.buf.len() {
            return Err(KvError::IoError);
        }
        Ok(self.buf[offset..end].to_vec())
    }

    fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), KvError> {
        let end = offset.checked_add(data.len()).ok_or(KvError::IoError)?;
        if end > self.buf.len() {
            return Err(KvError::IoError);
        }
        self.buf[offset..end].copy_from_slice(data);
        self.stats.write_ops += 1;
        self.stats.bytes_written += data.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), KvError> {
        self.durable.copy_from_slice(&self.buf);
        self.stats.flush_ops += 1;
        Ok(())
    }

    fn stats(&self) -> PmStats {
        self.stats
    }

    fn reset_stats(&mut self) {
        self.stats = PmStats::default();
    }
}

// ---------------------------------------------------------------------------
// 2. FileBackedPm (POSIX mmap + msync(MS_SYNC) on NVMe / scratch)
// ---------------------------------------------------------------------------

#[cfg(unix)]
mod unix_mmap {
    use std::ffi::c_void;

    pub const PROT_READ: i32 = 0x1;
    pub const PROT_WRITE: i32 = 0x2;
    pub const MAP_SHARED: i32 = 0x1;

    #[cfg(target_os = "linux")]
    pub const MS_SYNC: i32 = 4;
    #[cfg(target_os = "macos")]
    pub const MS_SYNC: i32 = 0x0010;
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    pub const MS_SYNC: i32 = 4;

    pub const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        pub fn msync(addr: *mut c_void, len: usize, flags: i32) -> i32;
        pub fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
}

/// File-backed persistent memory region using POSIX `mmap(MAP_SHARED)` + `msync(MS_SYNC)`.
#[cfg(unix)]
pub struct FileBackedPm {
    _file: File,
    ptr: *mut u8,
    len: usize,
    stats: PmStats,
}

#[cfg(unix)]
impl FileBackedPm {
    /// Create or truncate a file at `path` of `size` bytes and map it with `MAP_SHARED`.
    pub fn create<P: AsRef<Path>>(path: P, size: usize) -> Result<Self, KvError> {
        use std::os::unix::io::AsRawFd;

        if size == 0 {
            return Err(KvError::RegionTooSmall);
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|_| KvError::IoError)?;
        file.set_len(size as u64).map_err(|_| KvError::IoError)?;
        file.sync_all().map_err(|_| KvError::IoError)?;

        let ptr = unsafe {
            unix_mmap::mmap(
                std::ptr::null_mut(),
                size,
                unix_mmap::PROT_READ | unix_mmap::PROT_WRITE,
                unix_mmap::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == unix_mmap::MAP_FAILED || ptr.is_null() {
            return Err(KvError::IoError);
        }
        Ok(Self {
            _file: file,
            ptr: ptr as *mut u8,
            len: size,
            stats: PmStats::default(),
        })
    }

    /// Re-open an existing persistent memory file at `path` for recovery.
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, KvError> {
        use std::os::unix::io::AsRawFd;

        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|_| KvError::IoError)?;
        let size = file.metadata().map_err(|_| KvError::IoError)?.len() as usize;
        if size == 0 {
            return Err(KvError::RegionTooSmall);
        }
        let ptr = unsafe {
            unix_mmap::mmap(
                std::ptr::null_mut(),
                size,
                unix_mmap::PROT_READ | unix_mmap::PROT_WRITE,
                unix_mmap::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == unix_mmap::MAP_FAILED || ptr.is_null() {
            return Err(KvError::IoError);
        }
        Ok(Self {
            _file: file,
            ptr: ptr as *mut u8,
            len: size,
            stats: PmStats::default(),
        })
    }
}

#[cfg(unix)]
impl Drop for FileBackedPm {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = unix_mmap::munmap(self.ptr as *mut std::ffi::c_void, self.len);
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(unix)]
impl PmRegion for FileBackedPm {
    fn len(&self) -> usize {
        self.len
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, KvError> {
        let end = offset.checked_add(len).ok_or(KvError::IoError)?;
        if end > self.len {
            return Err(KvError::IoError);
        }
        let slice = unsafe { std::slice::from_raw_parts(self.ptr.add(offset), len) };
        Ok(slice.to_vec())
    }

    fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), KvError> {
        let end = offset.checked_add(data.len()).ok_or(KvError::IoError)?;
        if end > self.len {
            return Err(KvError::IoError);
        }
        unsafe {
            let dst = std::slice::from_raw_parts_mut(self.ptr.add(offset), data.len());
            dst.copy_from_slice(data);
        }
        self.stats.write_ops += 1;
        self.stats.bytes_written += data.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), KvError> {
        let rc = unsafe {
            unix_mmap::msync(
                self.ptr as *mut std::ffi::c_void,
                self.len,
                unix_mmap::MS_SYNC,
            )
        };
        if rc != 0 {
            return Err(KvError::IoError);
        }
        self.stats.flush_ops += 1;
        Ok(())
    }

    fn stats(&self) -> PmStats {
        self.stats
    }

    fn reset_stats(&mut self) {
        self.stats = PmStats::default();
    }
}

// ---------------------------------------------------------------------------
// 3. AdversarialPmRegion (Tier-1 Crash-Subset Reorder & Bit-Flip Oracle)
// ---------------------------------------------------------------------------

/// Snapshot of a single pending-write barrier epoch recorded by `AdversarialPmRegion`.
#[derive(Debug, Clone)]
pub struct PendingEpoch {
    pub durable_before: Vec<u8>,
    pub volatile_after: Vec<u8>,
    pub dirty_cachelines: Vec<usize>,
    pub dirty_words: Vec<usize>,
}

/// Deterministic xorshift64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }
}

/// Adversarial persistent memory region for held-out Tier-1 crash & corruption testing.
///
/// Tracks every write at 64-byte cacheline and 8-byte word granularity between `flush()`
/// barriers, records every pre-flush epoch so the oracle can exhaustively drop/reorder
/// arbitrary unflushed subsets, and supports bit-flip injection across arbitrary offsets.
#[derive(Debug, Clone)]
pub struct AdversarialPmRegion {
    durable: Vec<u8>,
    volatile: Vec<u8>,
    dirty_lines: BTreeSet<usize>,
    dirty_words: BTreeSet<usize>,
    recorded_epochs: Vec<PendingEpoch>,
    recording: bool,
    stats: PmStats,
    /// Optional forced-crash countdown: fail after N `write_bytes` calls (for crash-during-recovery).
    fail_after_writes: Option<usize>,
}

impl AdversarialPmRegion {
    pub fn new(size: usize) -> Self {
        Self {
            durable: vec![0u8; size],
            volatile: vec![0u8; size],
            dirty_lines: BTreeSet::new(),
            dirty_words: BTreeSet::new(),
            recorded_epochs: Vec::new(),
            recording: false,
            stats: PmStats::default(),
            fail_after_writes: None,
        }
    }

    pub fn from_image(image: Vec<u8>) -> Self {
        let durable = image.clone();
        Self {
            durable,
            volatile: image,
            dirty_lines: BTreeSet::new(),
            dirty_words: BTreeSet::new(),
            recorded_epochs: Vec::new(),
            recording: false,
            stats: PmStats::default(),
            fail_after_writes: None,
        }
    }

    pub fn with_write_crash_limit(mut self, writes_before_crash: usize) -> Self {
        self.fail_after_writes = Some(writes_before_crash);
        self
    }

    pub fn start_recording(&mut self) {
        self.recorded_epochs.clear();
        self.recording = true;
    }

    pub fn stop_recording(&mut self) -> Vec<PendingEpoch> {
        self.recording = false;
        if !self.dirty_lines.is_empty() || !self.dirty_words.is_empty() {
            self.recorded_epochs.push(self.current_epoch());
        }
        std::mem::take(&mut self.recorded_epochs)
    }

    pub fn current_epoch(&self) -> PendingEpoch {
        PendingEpoch {
            durable_before: self.durable.clone(),
            volatile_after: self.volatile.clone(),
            dirty_cachelines: self.dirty_lines.iter().copied().collect(),
            dirty_words: self.dirty_words.iter().copied().collect(),
        }
    }

    pub fn durable_image(&self) -> Vec<u8> {
        self.durable.clone()
    }

    pub fn volatile_image(&self) -> Vec<u8> {
        self.volatile.clone()
    }

    pub fn dirty_cacheline_count(&self) -> usize {
        self.dirty_lines.len()
    }

    /// Generate crash images for an epoch by applying arbitrary subsets of unflushed
    /// 64-byte cachelines (and 8-byte words for torn multi-word writes) onto `durable_before`.
    ///
    /// - If `dirty_cachelines.len() <= 8`: exhaustively enumerates all $2^k$ subsets (up to `max_images`).
    /// - Otherwise: enumerates key adversarial patterns (empty, full, every singleton,
    ///   every prefix drop, every suffix/reverse-order drop, alternating parity) plus seeded random subsets.
    pub fn generate_crash_images(
        epoch: &PendingEpoch,
        max_images: usize,
        seed: u64,
    ) -> Vec<Vec<u8>> {
        let mut images: Vec<Vec<u8>> = Vec::new();
        let lines = &epoch.dirty_cachelines;
        let n = lines.len();

        let apply_line_mask = |keep: &[bool]| -> Vec<u8> {
            let mut img = epoch.durable_before.clone();
            for (idx, &cl) in lines.iter().enumerate() {
                if keep[idx] {
                    let start = cl * CACHELINE_SIZE;
                    let end = (start + CACHELINE_SIZE).min(img.len());
                    img[start..end].copy_from_slice(&epoch.volatile_after[start..end]);
                }
            }
            img
        };

        if n == 0 {
            images.push(epoch.durable_before.clone());
            return images;
        }

        if n <= 8 && (1usize << n) <= max_images {
            let total = 1usize << n;
            for mask in 0..total {
                let keep: Vec<bool> = (0..n).map(|b| ((mask >> b) & 1) != 0).collect();
                images.push(apply_line_mask(&keep));
            }
        } else {
            // 1. All dropped (pure durable) and all persisted (full volatile)
            images.push(epoch.durable_before.clone());
            if images.len() < max_images {
                images.push(epoch.volatile_after.clone());
            }
            // 2. Reverse-order persistence (later cachelines persist while earlier ones are dropped!)
            for cut in 1..n {
                if images.len() >= max_images {
                    break;
                }
                let keep: Vec<bool> = (0..n).map(|i| i >= cut).collect();
                images.push(apply_line_mask(&keep));
            }
            // 3. Prefix persistence (earlier cachelines persist while later ones are dropped)
            for cut in 1..n {
                if images.len() >= max_images {
                    break;
                }
                let keep: Vec<bool> = (0..n).map(|i| i < cut).collect();
                images.push(apply_line_mask(&keep));
            }
            // 4. Single-cacheline out-of-order writes
            for idx in 0..n {
                if images.len() >= max_images {
                    break;
                }
                let keep: Vec<bool> = (0..n).map(|i| i == idx).collect();
                images.push(apply_line_mask(&keep));
            }
            // 5. Seeded random cacheline subsets
            let mut rng = SplitMix64::new(seed);
            while images.len() < max_images {
                let keep: Vec<bool> = (0..n).map(|_| (rng.next_u64() & 1) != 0).collect();
                images.push(apply_line_mask(&keep));
            }
        }

        // 6. Also inject 8-byte-word torn-write images if multiple words were dirtied in a single cacheline
        if epoch.dirty_words.len() >= 2 && images.len() < max_images + 8 {
            let w_len = epoch.dirty_words.len();
            // First half of words only
            let mut img_first = epoch.durable_before.clone();
            for &w in &epoch.dirty_words[..w_len / 2] {
                let start = w * ATOMIC_WORD_SIZE;
                let end = (start + ATOMIC_WORD_SIZE).min(img_first.len());
                img_first[start..end].copy_from_slice(&epoch.volatile_after[start..end]);
            }
            images.push(img_first);

            // Second half of words only (reordered within same cacheline!)
            let mut img_second = epoch.durable_before.clone();
            for &w in &epoch.dirty_words[w_len / 2..] {
                let start = w * ATOMIC_WORD_SIZE;
                let end = (start + ATOMIC_WORD_SIZE).min(img_second.len());
                img_second[start..end].copy_from_slice(&epoch.volatile_after[start..end]);
            }
            images.push(img_second);
        }

        images
    }

    /// Flip `num_flips` distinct bits within `[range_start, range_end)` of `image`.
    pub fn inject_bit_flips(
        image: &[u8],
        range_start: usize,
        range_end: usize,
        num_flips: usize,
        seed: u64,
    ) -> Vec<u8> {
        let mut out = image.to_vec();
        let lo = range_start.min(out.len());
        let hi = range_end.min(out.len());
        if lo >= hi || num_flips == 0 {
            return out;
        }
        let span = hi - lo;
        let mut rng = SplitMix64::new(seed);
        let mut flipped: BTreeSet<(usize, u8)> = BTreeSet::new();
        let mut attempts = 0usize;
        while flipped.len() < num_flips && attempts < num_flips * 16 {
            attempts += 1;
            let byte_idx = lo + rng.next_usize(span);
            let bit_idx = (rng.next_u64() & 7) as u8;
            if flipped.insert((byte_idx, bit_idx)) {
                out[byte_idx] ^= 1u8 << bit_idx;
            }
        }
        out
    }
}

impl PmRegion for AdversarialPmRegion {
    fn len(&self) -> usize {
        self.volatile.len()
    }

    fn read_bytes(&self, offset: usize, len: usize) -> Result<Vec<u8>, KvError> {
        let end = offset.checked_add(len).ok_or(KvError::IoError)?;
        if end > self.volatile.len() {
            return Err(KvError::IoError);
        }
        Ok(self.volatile[offset..end].to_vec())
    }

    fn write_bytes(&mut self, offset: usize, data: &[u8]) -> Result<(), KvError> {
        if let Some(rem) = self.fail_after_writes {
            if rem == 0 {
                return Err(KvError::IoError);
            }
            self.fail_after_writes = Some(rem - 1);
        }
        let end = offset.checked_add(data.len()).ok_or(KvError::IoError)?;
        if end > self.volatile.len() {
            return Err(KvError::IoError);
        }
        if data.is_empty() {
            return Ok(());
        }
        self.volatile[offset..end].copy_from_slice(data);

        let first_line = offset / CACHELINE_SIZE;
        let last_line = (end - 1) / CACHELINE_SIZE;
        for cl in first_line..=last_line {
            self.dirty_lines.insert(cl);
        }
        let first_word = offset / ATOMIC_WORD_SIZE;
        let last_word = (end - 1) / ATOMIC_WORD_SIZE;
        for w in first_word..=last_word {
            self.dirty_words.insert(w);
        }

        if self.recording {
            self.recorded_epochs.push(self.current_epoch());
        }

        self.stats.write_ops += 1;
        self.stats.bytes_written += data.len() as u64;
        Ok(())
    }

    fn flush(&mut self) -> Result<(), KvError> {
        if self.recording && (!self.dirty_lines.is_empty() || !self.dirty_words.is_empty()) {
            self.recorded_epochs.push(self.current_epoch());
        }
        self.durable.copy_from_slice(&self.volatile);
        self.dirty_lines.clear();
        self.dirty_words.clear();
        self.stats.flush_ops += 1;
        Ok(())
    }

    fn stats(&self) -> PmStats {
        self.stats
    }

    fn reset_stats(&mut self) {
        self.stats = PmStats::default();
    }
}
