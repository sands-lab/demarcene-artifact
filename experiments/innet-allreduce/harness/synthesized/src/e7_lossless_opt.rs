//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: direct (all-to-all) reduce-scatter + all-gather among workers over
//! lossless FIFO RDMA RC two-sided SENDs, with a one-hop broadcast mode for
//! sparse / small tensors.
//!
//! * The tensor is cut into blocks of `blk` elements; block `g` is owned by
//!   worker `g % N` (round-robin spreads clustered sparsity across owners).
//! * Each worker picks a mode per epoch from its own data:
//!   - reduce-scatter (RS): the contribution for block `g` goes to its owner
//!     only; the owner accumulates in `f64` and, once all `N - 1` remote
//!     contributions arrived, sends the rounded reduced block to every peer
//!     (all-gather, AG). Two hops, minimal bytes for dense data.
//!   - broadcast (BC): the contribution for every block goes to every peer,
//!     which reduces locally. One hop; chosen when the extra bytes cost less
//!     than the saved hop (sparse or small tensors).
//!   Modes may differ between workers: a worker finalizes a block either from
//!   broadcasts of all `N - 1` peers or from the owner's AG. The owner skips
//!   the AG only when every worker (itself included) broadcast that block.
//! * Blocks are adaptively encoded as dense, u16 offsets, bitmap, varint
//!   run-lengths or Rice-coded gaps (whichever is smallest), followed by the
//!   nonzero values; several blocks are packed per message to amortize the
//!   WQE doorbell tax.
//! * Error budget (contract: `|err| <= 1e-4 * |exact| + 1e-5`):
//!   - contributions travel as signed fixed-point integers in units of
//!     `2 * CONTRIB_ERR / (N - 1)`, so the `N - 1` remote contributions add at
//!     most `CONTRIB_ERR` absolute error; the bit width adapts to each block's
//!     magnitude (falling back to raw f32 for huge or non-finite values);
//!   - final AG values are quantized in the log domain
//!     `u = ln(1 + r|v| / a) / 2r`, whose worst-case error is
//!     `(a + r|v|) * e^r`, i.e. absolute `a` near zero and relative `r` above.
//!   Worst case: 8.8e-6 + 1.0e-6 + ~9.81e-5 * |exact| is inside the budget.
//! * Value codes are bit-packed at a fixed width or Rice-coded after a
//!   zigzag / distance-from-max mapping, whichever is smaller per block.
//! * Every message carries its epoch; messages for epochs not yet submitted
//!   are buffered and replayed at `Submit`, messages for finished epochs are
//!   dropped, so epochs never cross-contaminate.
//!
//! Aggregators are unused (they allocate nothing, trivially within budget).

use std::collections::{BTreeMap, BTreeSet};

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

const MAX_BLOCK: usize = 32768; // must stay <= 65536 for u16 offsets
const MIN_BLOCK: usize = 64;

/// Flush a packed multi-block message once it reaches this size.
const PACK_BYTES: usize = 64 * 1024;

const KIND_RS: u8 = 0;
const KIND_AG: u8 = 1;
const KIND_BC: u8 = 2;

const ENC_DENSE: u8 = 0;
const ENC_INDEX: u8 = 1;
const ENC_BITMAP: u8 = 2;
const ENC_RUNS: u8 = 3;
const ENC_RICE: u8 = 4;

const VF_F32: u8 = 0;
const VF_FIX: u8 = 1;
const VF_LOG: u8 = 2;

/// Max absolute error added by all remote fixed-point contributions together.
const CONTRIB_ERR: f64 = 8.8e-6;
/// Absolute part of the AG quantization error.
const AG_ABS: f64 = 1.0e-6;
/// Relative part of the AG quantization error.
const AG_REL: f64 = 9.8e-5;
const AG_SCALE: f64 = AG_ABS / AG_REL;
const AG_STEP: f64 = 2.0 * AG_REL;
/// AG values beyond this magnitude are sent as raw f32.
const AG_MAX: f32 = 1e30;

/// Rice parameters tried for gap coding (gaps are < `MAX_BLOCK`).
const RICE_M: usize = 16;
/// Rice-coded values: a unary prefix this long escapes to a raw code.
const RICE_ESC: u64 = 24;

/// epoch (8) + tensor len (8) + kind (1)
const HDR_LEN: usize = 17;
/// block id (4) + encoded block length (4)
const BLK_HDR: usize = 8;
/// enc (1) + count (4) + value format (3)
const BLK_FMT: usize = 8;

pub struct CandidateInterior;

impl CandidateInterior {
    pub fn new() -> Self {
        Self
    }
}

impl Default for CandidateInterior {
    fn default() -> Self {
        Self::new()
    }
}

impl InNetAllReduceInterior for CandidateInterior {
    fn name(&self) -> &'static str {
        "candidate"
    }

    fn create_worker(&self, worker_id: usize, cfg: &ClusterConfig) -> Box<dyn WorkerNode> {
        let n = cfg.num_workers.max(1);
        Box::new(Worker {
            id: worker_id,
            n,
            rs_scale: contrib_scale(n),
            bytes_per_us: (cfg.link_bandwidth_gbps * 125.0).max(1.0),
            rtt_us: cfg.base_rtt_us as f64,
            epochs: BTreeMap::new(),
            pending: BTreeMap::new(),
            completed: BTreeSet::new(),
        })
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(IdleAggregator)
    }
}

// ---------------------------------------------------------------------------
// Wire helpers
// ---------------------------------------------------------------------------

fn rd_u16(b: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([b[p], b[p + 1]])
}

fn rd_u32(b: &[u8], p: usize) -> u32 {
    u32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]])
}

fn rd_u64(b: &[u8], p: usize) -> u64 {
    u64::from_le_bytes([
        b[p],
        b[p + 1],
        b[p + 2],
        b[p + 3],
        b[p + 4],
        b[p + 5],
        b[p + 6],
        b[p + 7],
    ])
}

fn block_size(len: usize, n: usize) -> usize {
    let target = (len + 2 * n - 1) / (2 * n);
    target.max(MIN_BLOCK).min(MAX_BLOCK)
}

fn block_range(g: usize, blk: usize, len: usize) -> (usize, usize) {
    let lo = g * blk;
    let hi = (lo + blk).min(len);
    (lo, hi)
}

fn new_msg(epoch: u64, len: usize, kind: u8) -> Vec<u8> {
    let mut m = Vec::new();
    m.extend_from_slice(&epoch.to_le_bytes());
    m.extend_from_slice(&(len as u64).to_le_bytes());
    m.push(kind);
    m
}

/// Append `g (4) + blen (4) + encoded block` to a packed message.
/// `contrib` selects fixed-point contribution values (`Some(scale)`) or
/// log-quantized final values (`None`).
fn append_block(msg: &mut Vec<u8>, g: usize, vals: &[f32], contrib: Option<f64>) {
    msg.extend_from_slice(&(g as u32).to_le_bytes());
    let lp = msg.len();
    msg.extend_from_slice(&[0u8; 4]);
    let start = msg.len();
    encode_block(msg, vals, contrib);
    let bl = (msg.len() - start) as u32;
    msg[lp..lp + 4].copy_from_slice(&bl.to_le_bytes());
}

fn send_all(ctx: &mut dyn NodeCtx, id: usize, n: usize, msg: &[u8]) {
    for k in 1..n {
        let _ = ctx.rdma_send(NodeId::Worker((id + k) % n), msg, 0);
    }
}

fn low_mask(bits: u32) -> u64 {
    if bits >= 64 {
        u64::MAX
    } else {
        (1u64 << bits) - 1
    }
}

/// Fixed-point scale (1 / step) such that `N - 1` contributions rounded to
/// multiples of the step add at most `CONTRIB_ERR` absolute error.
fn contrib_scale(n: usize) -> f64 {
    let remote = n.saturating_sub(1).max(1) as f64;
    remote / (2.0 * CONTRIB_ERR)
}

/// Log-domain magnitude code of an AG value (0 means zero).
fn log_mag(v: f32) -> u64 {
    ((v.abs() as f64 / AG_SCALE).ln_1p() / AG_STEP).round() as u64
}

fn varint_len(mut x: usize) -> usize {
    let mut n = 1;
    while x >= 0x80 {
        x >>= 7;
        n += 1;
    }
    n
}

fn put_varint(out: &mut Vec<u8>, mut x: usize) {
    while x >= 0x80 {
        out.push(((x as u8) & 0x7f) | 0x80);
        x >>= 7;
    }
    out.push(x as u8);
}

/// Returns `(value, next position)`, or `None` on truncated/oversized input.
fn get_varint(b: &[u8], mut p: usize) -> Option<(usize, usize)> {
    let mut x: usize = 0;
    let mut shift = 0;
    loop {
        if p >= b.len() || shift > 56 {
            return None;
        }
        let byte = b[p];
        p += 1;
        x |= ((byte & 0x7f) as usize) << shift;
        if byte & 0x80 == 0 {
            return Some((x, p));
        }
        shift += 7;
    }
}

/// Per-block value format.
#[derive(Clone, Copy)]
enum Fmt {
    /// Raw f32 bits (lossless).
    F32,
    /// Signed `bits`-bit integers in units of `1 / scale`.
    Fix { bits: u32, scale: f64 },
    /// Sign bit + `bits - 1`-bit log-domain magnitude code.
    Log { bits: u32 },
}

impl Fmt {
    /// Fixed-point contribution format wide enough for the block's values.
    fn contrib(vals: &[f32], scale: f64) -> Fmt {
        let mut maxq = 0.0f64;
        for &v in vals {
            if !v.is_finite() {
                return Fmt::F32;
            }
            let a = (v.abs() as f64 * scale).round();
            if a > maxq {
                maxq = a;
            }
        }
        if maxq >= 2147483647.0 {
            return Fmt::F32;
        }
        let bits = 65 - (maxq as u64).leading_zeros();
        if bits >= 32 {
            Fmt::F32
        } else {
            Fmt::Fix { bits, scale }
        }
    }

    /// Log-quantized format covering the magnitudes of the block's values.
    fn reduced(vals: &[f32]) -> Fmt {
        let mut maxc = 0u64;
        for &v in vals {
            if !v.is_finite() || v.abs() > AG_MAX {
                return Fmt::F32;
            }
            let c = log_mag(v);
            if c > maxc {
                maxc = c;
            }
        }
        let mag_bits = (64 - maxc.leading_zeros()).max(1);
        Fmt::Log { bits: 1 + mag_bits }
    }

    fn for_block(vals: &[f32], contrib: Option<f64>) -> Fmt {
        match contrib {
            Some(scale) => Fmt::contrib(vals, scale),
            None => Fmt::reduced(vals),
        }
    }

    fn parse(vf: u8, p1: u8, rs_scale: f64) -> Option<Fmt> {
        match vf {
            VF_F32 => Some(Fmt::F32),
            VF_FIX if (1..=32).contains(&p1) => Some(Fmt::Fix {
                bits: p1 as u32,
                scale: rs_scale,
            }),
            VF_LOG if (2..=32).contains(&p1) => Some(Fmt::Log { bits: p1 as u32 }),
            _ => None,
        }
    }

    fn header(&self) -> [u8; 3] {
        match *self {
            Fmt::F32 => [VF_F32, 0, 0],
            Fmt::Fix { bits, .. } => [VF_FIX, bits as u8, 0],
            Fmt::Log { bits } => [VF_LOG, bits as u8, 0],
        }
    }

    fn bits(&self) -> u32 {
        match *self {
            Fmt::F32 => 32,
            Fmt::Fix { bits, .. } => bits,
            Fmt::Log { bits } => bits,
        }
    }

    /// Wire code of `v`, or `None` if it encodes as zero (code 0).
    /// Every `Some` code is nonzero.
    fn code(&self, v: f32) -> Option<u64> {
        match *self {
            Fmt::F32 => {
                if v == 0.0 {
                    None
                } else {
                    Some(v.to_bits() as u64)
                }
            }
            Fmt::Fix { bits, scale } => {
                let q = (v as f64 * scale).round() as i64;
                if q == 0 {
                    None
                } else {
                    Some((q as u64) & low_mask(bits))
                }
            }
            Fmt::Log { bits } => {
                let mag = log_mag(v);
                if mag == 0 {
                    None
                } else {
                    let sign = (v < 0.0) as u64;
                    Some((sign << (bits - 1)) | mag)
                }
            }
        }
    }

    fn value(&self, c: u64) -> f64 {
        match *self {
            Fmt::F32 => f32::from_bits(c as u32) as f64,
            Fmt::Fix { bits, scale } => sext(c, bits) as f64 / scale,
            Fmt::Log { bits } => {
                let mag = c & low_mask(bits - 1);
                let a = AG_SCALE * (AG_STEP * mag as f64).exp_m1();
                if (c >> (bits - 1)) & 1 == 1 {
                    -a
                } else {
                    a
                }
            }
        }
    }
}

/// Bytes taken by `k` bit-packed values of `bits` bits each.
fn vals_bytes(k: usize, bits: u32) -> usize {
    (k * bits as usize + 7) / 8
}

/// LSB-first bit packer.
struct ValWriter {
    bits: u32,
    acc: u64,
    nbits: u32,
}

impl ValWriter {
    fn new(bits: u32) -> Self {
        Self {
            bits,
            acc: 0,
            nbits: 0,
        }
    }

    fn put(&mut self, out: &mut Vec<u8>, code: u64) {
        let bits = self.bits;
        self.put_n(out, code, bits);
    }

    /// Append the low `bits` (<= 32) bits of `code`.
    fn put_n(&mut self, out: &mut Vec<u8>, code: u64, bits: u32) {
        self.acc |= (code & low_mask(bits)) << self.nbits;
        self.nbits += bits;
        while self.nbits >= 8 {
            out.push(self.acc as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }

    fn finish(&mut self, out: &mut Vec<u8>) {
        if self.nbits > 0 {
            out.push(self.acc as u8);
            self.acc = 0;
            self.nbits = 0;
        }
    }
}

/// Bounds-checked LSB-first bit reader.
struct BitReader<'a> {
    b: &'a [u8],
    p: usize,
    acc: u64,
    nbits: u32,
}

impl<'a> BitReader<'a> {
    fn new(b: &'a [u8], p: usize) -> Self {
        Self {
            b,
            p,
            acc: 0,
            nbits: 0,
        }
    }

    fn refill(&mut self) {
        while self.nbits <= 56 && self.p < self.b.len() {
            self.acc |= (self.b[self.p] as u64) << self.nbits;
            self.p += 1;
            self.nbits += 8;
        }
    }

    fn skip(&mut self, n: u32) {
        self.acc = if n >= 64 { 0 } else { self.acc >> n };
        self.nbits -= n;
    }

    /// Next `n` (<= 56) bits, or `None` past the end.
    fn read(&mut self, n: u32) -> Option<u64> {
        if self.nbits < n {
            self.refill();
            if self.nbits < n {
                return None;
            }
        }
        let v = self.acc & low_mask(n);
        self.skip(n);
        Some(v)
    }

    /// Count of one bits before the terminating zero (consumed), or `max`
    /// when `max` ones were read (no terminator consumed).
    fn unary(&mut self, max: u32) -> Option<u32> {
        let mut q = 0u32;
        loop {
            if self.nbits == 0 {
                self.refill();
                if self.nbits == 0 {
                    return None;
                }
            }
            let t = (!self.acc).trailing_zeros().min(self.nbits);
            if t >= max - q {
                self.skip(max - q);
                return Some(max);
            }
            if t < self.nbits {
                self.skip(t + 1);
                return Some(q + t);
            }
            self.skip(t);
            q += t;
        }
    }
}

/// Sign-extend a `bits`-bit two's complement code.
fn sext(c: u64, bits: u32) -> i64 {
    if bits < 64 && (c >> (bits - 1)) & 1 == 1 {
        (c as i64).wrapping_sub(1i64 << bits)
    } else {
        c as i64
    }
}

/// Value section coding of a block.
#[derive(Clone, Copy)]
enum VCode {
    /// Codes bit-packed at the format's width.
    Fixed,
    /// Rice-coded `zmap`ped codes with parameter `k`; `base` is the largest
    /// log magnitude in the block (log formats only, sent as a u32 prefix).
    Rice { k: u32, base: u64 },
}

impl VCode {
    fn header(&self) -> u8 {
        match *self {
            VCode::Fixed => 0,
            VCode::Rice { k, .. } => 1 + k as u8,
        }
    }

    fn parse(b: u8, fmt: &Fmt) -> Option<VCode> {
        if b == 0 {
            return Some(VCode::Fixed);
        }
        let k = (b - 1) as u32;
        match *fmt {
            Fmt::F32 => None,
            _ if k > fmt.bits() => None,
            _ => Some(VCode::Rice { k, base: 0 }),
        }
    }
}

/// Map a code to a small unsigned integer (0 for zero): zigzag for
/// fixed-point, `2 * (base - mag) + sign + 1` for log codes. Fits in
/// `fmt.bits()` bits.
fn zmap(fmt: &Fmt, c: u64, base: u64) -> u64 {
    match *fmt {
        Fmt::Fix { bits, .. } => {
            let q = sext(c, bits);
            if q >= 0 {
                (q as u64) << 1
            } else {
                (((-(q + 1)) as u64) << 1) | 1
            }
        }
        Fmt::Log { bits } => {
            if c == 0 {
                0
            } else {
                let mag = c & low_mask(bits - 1);
                (((base - mag) << 1) | ((c >> (bits - 1)) & 1)) + 1
            }
        }
        Fmt::F32 => c,
    }
}

/// Inverse of `zmap`; `None` on invalid input.
fn zunmap(fmt: &Fmt, z: u64, base: u64) -> Option<u64> {
    match *fmt {
        Fmt::Fix { bits, .. } => {
            let q = if z & 1 == 0 {
                (z >> 1) as i64
            } else {
                -((z >> 1) as i64) - 1
            };
            Some((q as u64) & low_mask(bits))
        }
        Fmt::Log { bits } => {
            if z == 0 {
                return Some(0);
            }
            let d = (z - 1) >> 1;
            if d >= base {
                return None;
            }
            Some((((z - 1) & 1) << (bits - 1)) | (base - d))
        }
        Fmt::F32 => Some(z),
    }
}

/// Sequential value decoder over a block's value section.
struct ValDec<'a> {
    r: BitReader<'a>,
    fmt: Fmt,
    vc: VCode,
}

impl<'a> ValDec<'a> {
    fn new(b: &'a [u8], p: usize, fmt: Fmt, vc: VCode) -> Option<Self> {
        let mut vc = vc;
        let mut p = p;
        if let (VCode::Rice { k, .. }, Fmt::Log { bits }) = (vc, fmt) {
            if p + 4 > b.len() {
                return None;
            }
            let base = rd_u32(b, p) as u64;
            if base == 0 || base > low_mask(bits - 1) {
                return None;
            }
            vc = VCode::Rice { k, base };
            p += 4;
        }
        Some(Self {
            r: BitReader::new(b, p),
            fmt,
            vc,
        })
    }

    fn next(&mut self) -> Option<f64> {
        let c = match self.vc {
            VCode::Fixed => self.r.read(self.fmt.bits())?,
            VCode::Rice { k, base } => {
                let q = self.r.unary(RICE_ESC as u32)?;
                let z = if q as u64 >= RICE_ESC {
                    self.r.read(self.fmt.bits())?
                } else {
                    ((q as u64) << k) | self.r.read(k)?
                };
                zunmap(&self.fmt, z, base)?
            }
        };
        Some(self.fmt.value(c))
    }
}

/// Smallest value section coding `(coding, bytes)` for the nonzero codes
/// only and for all codes (dense encoding).
fn plan_values(codes: &[u64], fmt: &Fmt, nnz: usize) -> ((VCode, usize), (VCode, usize)) {
    let n = codes.len();
    let bits = fmt.bits();
    let fixed = (
        (VCode::Fixed, vals_bytes(nnz, bits)),
        (VCode::Fixed, vals_bytes(n, bits)),
    );
    if nnz == 0 {
        return fixed;
    }
    let (base, prefix) = match *fmt {
        Fmt::F32 => return fixed,
        Fmt::Fix { .. } => (0u64, 0usize),
        Fmt::Log { bits } => (
            codes
                .iter()
                .map(|&c| c & low_mask(bits - 1))
                .max()
                .unwrap_or(0),
            4usize,
        ),
    };
    let zs: Vec<u64> = codes
        .iter()
        .filter(|&&c| c != 0)
        .map(|&c| zmap(fmt, c, base))
        .collect();
    let sum: u64 = zs.iter().sum();
    let k_hi = (64 - (sum / nnz as u64).leading_zeros()).min(bits);
    let k_lo = (64 - (sum / n as u64).leading_zeros()).saturating_sub(3);
    let zeros = (n - nnz) as u64;
    let (mut best_s, mut best_d) = fixed;
    for k in k_lo..=k_hi {
        let mut tot = 0u64;
        for &z in &zs {
            let q = z >> k;
            tot += if q < RICE_ESC {
                q + 1 + k as u64
            } else {
                RICE_ESC + bits as u64
            };
        }
        let vc = VCode::Rice { k, base };
        let s = prefix + ((tot + 7) / 8) as usize;
        if s < best_s.1 {
            best_s = (vc, s);
        }
        let d = prefix + ((tot + zeros * (1 + k as u64) + 7) / 8) as usize;
        if d < best_d.1 {
            best_d = (vc, d);
        }
    }
    (best_s, best_d)
}

/// Append the value section: the codes (nonzero only unless `all`) under `vc`.
fn write_values(out: &mut Vec<u8>, codes: &[u64], fmt: &Fmt, vc: VCode, all: bool) {
    let bits = fmt.bits();
    if let (VCode::Rice { base, .. }, Fmt::Log { .. }) = (vc, *fmt) {
        out.extend_from_slice(&(base as u32).to_le_bytes());
    }
    let mut w = ValWriter::new(bits);
    for &c in codes {
        if c == 0 && !all {
            continue;
        }
        match vc {
            VCode::Fixed => w.put(out, c),
            VCode::Rice { k, base } => {
                let z = zmap(fmt, c, base);
                let q = z >> k;
                if q < RICE_ESC {
                    w.put_n(out, low_mask(q as u32), q as u32);
                    w.put_n(out, 0, 1);
                    w.put_n(out, z, k);
                } else {
                    w.put_n(out, low_mask(RICE_ESC as u32), RICE_ESC as u32);
                    w.put_n(out, z, bits);
                }
            }
        }
    }
    w.finish(out);
}

/// Bit `bp` of an LSB-first bit stream, or `None` past the end.
fn get_bit(b: &[u8], bp: usize) -> Option<u64> {
    if bp / 8 >= b.len() {
        None
    } else {
        Some(((b[bp / 8] >> (bp % 8)) & 1) as u64)
    }
}

/// Nonzero count, nonzero runs, run header bytes and best Rice gap coding
/// of a block's codes.
struct Shape {
    nnz: usize,
    runs: usize,
    run_hdr: usize,
    rice_m: u32,
    /// Rice section bytes, including the parameter byte.
    rice_bytes: usize,
}

fn analyze(codes: &[u64]) -> Shape {
    let n = codes.len();
    let mut nnz = 0usize;
    let mut runs = 0usize;
    let mut run_hdr = 0usize;
    let mut prev_end = 0usize;
    let mut run_start = 0usize;
    let mut in_run = false;
    let mut next = 0usize;
    let mut rice_q = [0usize; RICE_M];
    for (i, &c) in codes.iter().enumerate() {
        if c != 0 {
            nnz += 1;
            let d = i - next;
            for (m, q) in rice_q.iter_mut().enumerate() {
                *q += d >> m;
            }
            next = i + 1;
            if !in_run {
                in_run = true;
                run_start = i;
            }
        } else if in_run {
            in_run = false;
            runs += 1;
            run_hdr += varint_len(run_start - prev_end) + varint_len(i - run_start);
            prev_end = i;
        }
    }
    if in_run {
        runs += 1;
        run_hdr += varint_len(run_start - prev_end) + varint_len(n - run_start);
    }
    let mut rice_m = 0u32;
    let mut rice_bits = usize::MAX;
    for (m, &q) in rice_q.iter().enumerate() {
        let b = q + nnz * (1 + m);
        if b < rice_bits {
            rice_bits = b;
            rice_m = m as u32;
        }
    }
    Shape {
        nnz,
        runs,
        run_hdr,
        rice_m,
        rice_bytes: 1 + (rice_bits + 7) / 8,
    }
}

/// Smallest encoding and its body size (excluding the `BLK_FMT` header);
/// `vb` / `dense` are the value section sizes for nonzeros / all values.
fn choose_enc(sh: &Shape, n: usize, vb: usize, dense: usize) -> (u8, usize) {
    let index = 2 * sh.nnz + vb;
    let bitmap = (n + 7) / 8 + vb;
    let rle = sh.run_hdr + vb;
    let rice = sh.rice_bytes + vb;
    let best = dense.min(index).min(bitmap).min(rle).min(rice);
    if index == best {
        (ENC_INDEX, index)
    } else if rle == best {
        (ENC_RUNS, rle)
    } else if rice == best {
        (ENC_RICE, rice)
    } else if bitmap == best {
        (ENC_BITMAP, bitmap)
    } else {
        (ENC_DENSE, dense)
    }
}

fn block_codes(vals: &[f32], fmt: &Fmt) -> Vec<u64> {
    vals.iter().map(|&v| fmt.code(v).unwrap_or(0)).collect()
}

/// Chosen format, codes, structure encoding and value coding of a block.
struct Plan {
    fmt: Fmt,
    codes: Vec<u64>,
    sh: Shape,
    enc: u8,
    size: usize,
    vc: VCode,
}

fn plan_block(vals: &[f32], contrib: Option<f64>) -> Plan {
    let fmt = Fmt::for_block(vals, contrib);
    let codes = block_codes(vals, &fmt);
    let sh = analyze(&codes);
    let (sparse, dense) = plan_values(&codes, &fmt, sh.nnz);
    let (enc, size) = choose_enc(&sh, vals.len(), sparse.1, dense.1);
    let vc = if enc == ENC_DENSE { dense.0 } else { sparse.0 };
    Plan {
        fmt,
        codes,
        sh,
        enc,
        size,
        vc,
    }
}

fn encoded_size(vals: &[f32], contrib: Option<f64>) -> usize {
    BLK_FMT + plan_block(vals, contrib).size
}

/// Append `enc (1) + count (4) + format (3) + structure + values` using the
/// smallest encoding.
fn encode_block(out: &mut Vec<u8>, vals: &[f32], contrib: Option<f64>) {
    let n = vals.len();
    let Plan {
        fmt,
        codes,
        sh,
        enc,
        size,
        vc,
    } = plan_block(vals, contrib);
    out.reserve(BLK_FMT + size);
    out.push(enc);
    let count = match enc {
        ENC_DENSE => n,
        ENC_RUNS => sh.runs,
        _ => sh.nnz,
    };
    out.extend_from_slice(&(count as u32).to_le_bytes());
    let mut fh = fmt.header();
    fh[2] = vc.header();
    out.extend_from_slice(&fh);
    match enc {
        ENC_DENSE => {}
        ENC_INDEX => {
            for (i, &c) in codes.iter().enumerate() {
                if c != 0 {
                    out.extend_from_slice(&(i as u16).to_le_bytes());
                }
            }
        }
        ENC_BITMAP => {
            let start = out.len();
            out.resize(start + (n + 7) / 8, 0);
            for (i, &c) in codes.iter().enumerate() {
                if c != 0 {
                    out[start + i / 8] |= 1u8 << (i % 8);
                }
            }
        }
        ENC_RICE => {
            let m = sh.rice_m;
            out.push(m as u8);
            let mut w = ValWriter::new(1);
            let mut next = 0usize;
            for (i, &c) in codes.iter().enumerate() {
                if c != 0 {
                    let d = i - next;
                    let mut q = (d >> m) as u32;
                    while q >= 32 {
                        w.put_n(out, low_mask(32), 32);
                        q -= 32;
                    }
                    w.put_n(out, low_mask(q), q);
                    w.put_n(out, 0, 1);
                    w.put_n(out, d as u64, m);
                    next = i + 1;
                }
            }
            w.finish(out);
        }
        _ => {
            let mut prev_end = 0usize;
            let mut i = 0usize;
            while i < n {
                if codes[i] != 0 {
                    let s = i;
                    while i < n && codes[i] != 0 {
                        i += 1;
                    }
                    put_varint(out, s - prev_end);
                    put_varint(out, i - s);
                    prev_end = i;
                } else {
                    i += 1;
                }
            }
        }
    }
    write_values(out, &codes, &fmt, vc, enc == ENC_DENSE);
}

/// Decode a block of `n` elements, calling `f(offset, value)` for every
/// (potentially) nonzero element. Returns false on malformed input.
fn decode_block<F: FnMut(usize, f64)>(data: &[u8], n: usize, rs_scale: f64, f: F) -> bool {
    decode_block_opt(data, n, rs_scale, f).is_some()
}

fn decode_block_opt<F: FnMut(usize, f64)>(
    data: &[u8],
    n: usize,
    rs_scale: f64,
    mut f: F,
) -> Option<()> {
    if data.len() < BLK_FMT {
        return None;
    }
    let enc = data[0];
    let count = rd_u32(data, 1) as usize;
    let fmt = Fmt::parse(data[5], data[6], rs_scale)?;
    let vc = VCode::parse(data[7], &fmt)?;
    if count > n {
        return None;
    }
    let body = &data[BLK_FMT..];
    match enc {
        ENC_DENSE => {
            if count != n {
                return None;
            }
            let mut r = ValDec::new(body, 0, fmt, vc)?;
            for i in 0..n {
                f(i, r.next()?);
            }
        }
        ENC_INDEX => {
            if body.len() < 2 * count {
                return None;
            }
            let mut r = ValDec::new(body, 2 * count, fmt, vc)?;
            for k in 0..count {
                let off = rd_u16(body, 2 * k) as usize;
                if off >= n {
                    return None;
                }
                f(off, r.next()?);
            }
        }
        ENC_BITMAP => {
            let bm_len = (n + 7) / 8;
            if body.len() < bm_len {
                return None;
            }
            let mut r = ValDec::new(body, bm_len, fmt, vc)?;
            let mut k = 0;
            for i in 0..n {
                if (body[i / 8] >> (i % 8)) & 1 == 1 {
                    if k >= count {
                        return None;
                    }
                    f(i, r.next()?);
                    k += 1;
                }
            }
        }
        ENC_RICE => {
            if body.is_empty() {
                return None;
            }
            let m = body[0] as usize;
            if m >= RICE_M {
                return None;
            }
            let mut pos_list = Vec::with_capacity(count);
            let mut bp = 8usize;
            let mut next = 0usize;
            for _ in 0..count {
                let mut q = 0usize;
                loop {
                    let b = get_bit(body, bp)?;
                    bp += 1;
                    if b == 0 {
                        break;
                    }
                    q += 1;
                    if q > n {
                        return None;
                    }
                }
                let mut r = 0usize;
                for t in 0..m {
                    r |= (get_bit(body, bp)? as usize) << t;
                    bp += 1;
                }
                let pos = next + ((q << m) | r);
                if pos >= n {
                    return None;
                }
                pos_list.push(pos);
                next = pos + 1;
            }
            let mut r = ValDec::new(body, (bp + 7) / 8, fmt, vc)?;
            for pos in pos_list {
                f(pos, r.next()?);
            }
        }
        ENC_RUNS => {
            let mut runs = Vec::with_capacity(count);
            let mut p = 0usize;
            let mut pos = 0usize;
            for _ in 0..count {
                let (gap, p1) = get_varint(body, p)?;
                let (rl, p2) = get_varint(body, p1)?;
                if gap > n || rl > n || pos + gap + rl > n {
                    return None;
                }
                let s = pos + gap;
                runs.push((s, rl));
                pos = s + rl;
                p = p2;
            }
            let mut r = ValDec::new(body, p, fmt, vc)?;
            for (s, rl) in runs {
                for k in 0..rl {
                    f(s + k, r.next()?);
                }
            }
        }
        _ => return None,
    }
    Some(())
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

struct EpochState {
    len: usize,
    blk: usize,
    nblocks: usize,
    /// This worker broadcast its contribution to every peer.
    bcast: bool,
    /// f64 accumulators for owned blocks, indexed by `g / n`.
    acc: Vec<Vec<f64>>,
    /// Remote contributions received per owned block.
    recv: Vec<usize>,
    /// Of those, how many were broadcasts.
    bc_cnt: Vec<usize>,
    /// f64 accumulators for non-owned blocks fed by broadcasts, by `g`.
    bacc: Vec<Vec<f64>>,
    /// Broadcast contributions received per non-owned block.
    bc_recv: Vec<usize>,
    /// Own tensor until a block is final, then the reduced values.
    result: Vec<f32>,
    finals: usize,
    is_final: Vec<bool>,
}

struct Worker {
    id: usize,
    n: usize,
    /// Contributions are fixed-point multiples of `1 / rs_scale`.
    rs_scale: f64,
    bytes_per_us: f64,
    rtt_us: f64,
    epochs: BTreeMap<u64, EpochState>,
    pending: BTreeMap<u64, Vec<Vec<u8>>>,
    completed: BTreeSet<u64>,
}

impl Worker {
    fn finish(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        if let Some(st) = self.epochs.remove(&epoch) {
            self.completed.insert(epoch);
            self.pending.remove(&epoch);
            ctx.complete_epoch(epoch, st.result);
        }
    }

    /// Broadcast iff the estimated objective change (time saved by skipping
    /// the all-gather hop vs. extra bytes) is negative. `e` is this worker's
    /// encoded contribution size in bytes. The extra-bytes time is weighted
    /// twice: broadcast incast measured slower than its raw byte count.
    fn choose_bcast(&self, len: usize, e: usize) -> bool {
        let n = self.n as f64;
        let e = e as f64;
        let s = 4.0 * len as f64;
        let bw = self.bytes_per_us;
        let hop = self.rtt_us;
        // Typical log-quantized AG value: sign + ~16-bit magnitude code.
        let ag_ratio = 17.0 / 32.0;
        let rs_up = e * (n - 1.0) / n;
        // Union of nonzeros unknown: assume halfway between full overlap and disjoint.
        let ag_up = (n - 1.0) / n * (ag_ratio * s).min(ag_ratio * e * (n + 1.0) / 2.0);
        let bc_up = (n - 1.0) * e;
        let dup = bc_up - rs_up - ag_up;
        let dt = 2.0 * dup / bw - hop;
        let bound = 2.0 * (n - 1.0) / n * s / bw + hop;
        let dwire = n * dup / (2.0 * (n - 1.0) * s);
        0.65 * dt / bound.max(1.0) + 0.35 * dwire < 0.0
    }

    fn handle_msg(&mut self, payload: &[u8], ctx: &mut dyn NodeCtx) {
        if payload.len() < HDR_LEN {
            return;
        }
        let epoch = rd_u64(payload, 0);
        let len = rd_u64(payload, 8) as usize;
        let kind = payload[16];
        if self.completed.contains(&epoch) {
            return;
        }
        if !self.epochs.contains_key(&epoch) {
            self.pending
                .entry(epoch)
                .or_default()
                .push(payload.to_vec());
            return;
        }
        if kind != KIND_RS && kind != KIND_AG && kind != KIND_BC {
            return;
        }
        let id = self.id;
        let n = self.n;
        let rs_scale = self.rs_scale;
        let mut done = false;
        let mut ag_out: Vec<u8> = Vec::new();
        if let Some(st) = self.epochs.get_mut(&epoch) {
            if len != st.len {
                return;
            }
            let mut p = HDR_LEN;
            while p + BLK_HDR <= payload.len() {
                let g = rd_u32(payload, p) as usize;
                let bl = rd_u32(payload, p + 4) as usize;
                p += BLK_HDR;
                if p + bl > payload.len() {
                    break;
                }
                let data = &payload[p..p + bl];
                p += bl;
                if g >= st.nblocks || st.is_final[g] {
                    continue;
                }
                let (lo, hi) = block_range(g, st.blk, st.len);
                if kind == KIND_AG {
                    if g % n == id {
                        continue;
                    }
                    let res = &mut st.result[lo..hi];
                    for v in res.iter_mut() {
                        *v = 0.0;
                    }
                    if !decode_block(data, hi - lo, rs_scale, |i, v| res[i] = v as f32) {
                        continue;
                    }
                    st.bacc[g] = Vec::new();
                    st.is_final[g] = true;
                    st.finals += 1;
                } else if g % n == id {
                    // Contribution (RS or BC) to a block this worker owns.
                    let li = g / n;
                    let acc = &mut st.acc[li];
                    if acc.len() != hi - lo {
                        continue;
                    }
                    if !decode_block(data, hi - lo, rs_scale, |i, v| acc[i] += v) {
                        continue;
                    }
                    st.recv[li] += 1;
                    if kind == KIND_BC {
                        st.bc_cnt[li] += 1;
                    }
                    if st.recv[li] + 1 >= n {
                        let acc = std::mem::take(&mut st.acc[li]);
                        let all_bc = st.bcast && st.bc_cnt[li] + 1 >= n;
                        if all_bc {
                            // Every peer reduces this block from broadcasts.
                            for (dst, a) in st.result[lo..hi].iter_mut().zip(acc.iter()) {
                                *dst = *a as f32;
                            }
                        } else {
                            // Keep exactly the values the peers will decode.
                            let sums: Vec<f32> = acc.iter().map(|&a| a as f32).collect();
                            let fmt = Fmt::reduced(&sums);
                            for (dst, &v) in st.result[lo..hi].iter_mut().zip(sums.iter()) {
                                *dst = match fmt.code(v) {
                                    Some(c) => fmt.value(c) as f32,
                                    None => 0.0,
                                };
                            }
                            if ag_out.is_empty() {
                                ag_out = new_msg(epoch, st.len, KIND_AG);
                            }
                            append_block(&mut ag_out, g, &sums, None);
                            if ag_out.len() >= PACK_BYTES {
                                send_all(ctx, id, n, &ag_out);
                                ag_out.clear();
                            }
                        }
                        st.is_final[g] = true;
                        st.finals += 1;
                    }
                } else if kind == KIND_BC {
                    // Broadcast contribution to a block owned by someone else.
                    if st.bacc[g].is_empty() {
                        st.bacc[g] = st.result[lo..hi].iter().map(|&v| v as f64).collect();
                    }
                    let ba = &mut st.bacc[g];
                    if !decode_block(data, hi - lo, rs_scale, |i, v| ba[i] += v) {
                        continue;
                    }
                    st.bc_recv[g] += 1;
                    if st.bc_recv[g] + 1 >= n {
                        let ba = std::mem::take(&mut st.bacc[g]);
                        for (dst, a) in st.result[lo..hi].iter_mut().zip(ba.iter()) {
                            *dst = *a as f32;
                        }
                        st.is_final[g] = true;
                        st.finals += 1;
                    }
                }
            }
            if !ag_out.is_empty() {
                send_all(ctx, id, n, &ag_out);
            }
            done = st.finals == st.nblocks;
        }
        if done {
            self.finish(epoch, ctx);
        }
    }
}

impl WorkerNode for Worker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        if self.completed.contains(&epoch) || self.epochs.contains_key(&epoch) {
            return;
        }
        let len = tensor.len();
        let n = self.n;
        let id = self.id;
        if n <= 1 || len == 0 || id >= n {
            self.completed.insert(epoch);
            self.pending.remove(&epoch);
            ctx.complete_epoch(epoch, tensor.to_vec());
            return;
        }
        let ck = Some(self.rs_scale);
        let blk = block_size(len, n);
        let nblocks = (len + blk - 1) / blk;
        let owned = if nblocks > id {
            (nblocks - id + n - 1) / n
        } else {
            0
        };
        let mut acc = Vec::with_capacity(owned);
        for k in 0..owned {
            let (lo, hi) = block_range(id + k * n, blk, len);
            acc.push(tensor[lo..hi].iter().map(|&v| v as f64).collect::<Vec<f64>>());
        }

        let mut enc_total = 0usize;
        for g in 0..nblocks {
            let (lo, hi) = block_range(g, blk, len);
            enc_total += BLK_HDR + encoded_size(&tensor[lo..hi], ck);
        }
        let bcast = self.choose_bcast(len, enc_total);

        if bcast {
            // One hop: every block to every peer, packed.
            let mut buf: Vec<u8> = Vec::new();
            for g in 0..nblocks {
                let (lo, hi) = block_range(g, blk, len);
                if buf.is_empty() {
                    buf = new_msg(epoch, len, KIND_BC);
                }
                append_block(&mut buf, g, &tensor[lo..hi], ck);
                if buf.len() >= PACK_BYTES {
                    send_all(ctx, id, n, &buf);
                    buf.clear();
                }
            }
            if !buf.is_empty() {
                send_all(ctx, id, n, &buf);
            }
        } else {
            // Reduce-scatter: interleave destinations so every owner gets its
            // first blocks early and can start the all-gather pipeline.
            let mut bufs: Vec<Vec<u8>> = vec![Vec::new(); n];
            let rounds = (nblocks + n - 1) / n;
            for round in 0..rounds {
                for k in 1..n {
                    let dst = (id + k) % n;
                    let g = round * n + dst;
                    if g >= nblocks {
                        continue;
                    }
                    let (lo, hi) = block_range(g, blk, len);
                    if bufs[dst].is_empty() {
                        bufs[dst] = new_msg(epoch, len, KIND_RS);
                    }
                    append_block(&mut bufs[dst], g, &tensor[lo..hi], ck);
                    if bufs[dst].len() >= PACK_BYTES {
                        let m = std::mem::take(&mut bufs[dst]);
                        let _ = ctx.rdma_send(NodeId::Worker(dst), &m, 0);
                    }
                }
            }
            for k in 1..n {
                let dst = (id + k) % n;
                if !bufs[dst].is_empty() {
                    let _ = ctx.rdma_send(NodeId::Worker(dst), &bufs[dst], 0);
                }
            }
        }

        self.epochs.insert(
            epoch,
            EpochState {
                len,
                blk,
                nblocks,
                bcast,
                acc,
                recv: vec![0; owned],
                bc_cnt: vec![0; owned],
                bacc: vec![Vec::new(); nblocks],
                bc_recv: vec![0; nblocks],
                result: tensor.to_vec(),
                finals: 0,
                is_final: vec![false; nblocks],
            },
        );

        if let Some(list) = self.pending.remove(&epoch) {
            for p in list {
                self.handle_msg(&p, ctx);
            }
        }
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        if let NetEvent::RdmaSendRecv { payload, .. } = event {
            self.handle_msg(payload, ctx);
        }
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

// ---------------------------------------------------------------------------
// Aggregator (unused; allocates nothing)
// ---------------------------------------------------------------------------

struct IdleAggregator;

impl AggregatorNode for IdleAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
