//! Writable interior crate for Experiment E7 (`InNetAllReduce`).
//!
//! Design: peer-to-peer hybrid collective over lossless RDMA RC two-sided SENDs
//! (with a framed TCP fallback if RDMA SEND is ever rejected).
//!
//! * The tensor of length `S` is split into `N` contiguous shards; worker `j` owns
//!   shard `j`. Each shard is further split into fixed-size pieces.
//! * For every piece, each worker independently picks a mode for its own
//!   contribution:
//!   - **R (reduce-scatter)**: send the piece to the owner only. The owner sums
//!     all R contributions into a partial and all-gathers it. The all-gather is
//!     tailored per destination: elements to which only the destination itself
//!     contributed are omitted (the destination already holds that value).
//!   - **B (broadcast)**: send the piece directly to every other worker, which
//!     add it locally. If every worker picks B, the owner skips the all-gather
//!     and the piece completes in a single hop.
//!   The B/R choice is made per tensor from a cost model of the objective
//!   (saved hop latency vs. extra bytes on the link and on the wire); locally
//!   empty pieces are always broadcast (an empty header) so that fully empty
//!   regions finish in one hop.
//!   The owner receives exactly one message (RS or BC) per other worker for each
//!   piece, and its all-gather announces how many B contributions exist, so every
//!   receiver knows exactly which messages to wait for.
//! * Every piece is adaptively encoded as dense f32, bitmap + values,
//!   Golomb-Rice coded gaps + values, or Huffman-coded gap bit lengths +
//!   values (clustered supports), whichever is smallest. An element is
//!   "present" iff its bit pattern is non-zero (all-gathers send an exact zero
//!   sum as `-0.0`). Values are compressed as sign + exponent (per-piece
//!   canonical Huffman, Rice-coded distance below the piece's maximum
//!   exponent, or raw; whichever is smallest) + mantissa.
//! * Every transmitted value is rounded to an absolute grid `2^L` with
//!   `(N + 1) * 2^(L-1) <= 0.98e-5` (each element's result passes through at
//!   most N contributions plus one all-gather rounding), so mantissa bits below
//!   the grid are omitted and values below half a grid step vanish. This bound
//!   is independent of cancellation. All-gathers that carry the complete sum
//!   (no B contribution with values) additionally carry a 12-bit log-domain
//!   mantissa code (relative error <= 2^(2^-13) - 1 ~ 8.46e-5).
//! * Frames to the same destination produced within one callback are batched
//!   into a single length-prefixed WQE to avoid the per-WQE doorbell tax.
//! * Every message carries its epoch; messages for not-yet-submitted epochs are
//!   buffered, messages for completed epochs are dropped.
//! * Aggregators are not used, so aggregator memory stays at zero.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

use perimeter::{
    AggregatorNode, ClusterConfig, InNetAllReduceInterior, NetEvent, NodeCtx, NodeId, WorkerNode,
};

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
        Box::new(Worker::new(worker_id, cfg))
    }

    fn create_aggregator(&self, _agg_id: usize, _cfg: &ClusterConfig) -> Box<dyn AggregatorNode> {
        Box::new(IdleAggregator)
    }
}

// ---------------------------------------------------------------------------
// Wire format
// ---------------------------------------------------------------------------

/// Elements per piece (256 KiB when dense).
const PIECE_ELEMS: usize = 64 * 1024;
/// Flush a per-destination batch once it reaches this many bytes.
const BATCH_BYTES: usize = 256 * 1024;
/// kind u8 | enc u8 | epoch u64 | total u64 | offset u64 | count u32 | aux u32
const HDR_LEN: usize = 34;
/// Tensors this small are always broadcast (fewer messages and one hop).
const TINY_TENSOR_ELEMS: usize = 64;
/// Marker for "all-gather not yet received" in `EpochState::nb`.
const NB_UNKNOWN: u32 = u32::MAX;
/// Owner-side per-element contributor markers (otherwise a worker id).
const NO_CONTRIB: u32 = u32::MAX;
const MULTI_CONTRIB: u32 = u32::MAX - 1;
/// Cost model: per-frame bytes (header + length prefix) and per-WQE framing.
const FRAME_OVH: f64 = (HDR_LEN + 4) as f64;
const WQE_OVH: f64 = 64.0;
/// Cost model: fraction of the RTT charged for the extra all-gather hop.
/// The all-gather hop is pipelined behind the reduce-scatter stream, so its
/// effective cost is well below a full one-way latency; measurements showed
/// reduce-scatter winning at ~15% density, where 0.75 picked broadcast.
const HOP_RTT_FRACTION: f64 = 0.25;

const KIND_RS: u8 = 0;
const KIND_AG: u8 = 1;
const KIND_BC: u8 = 2;

const ENC_DENSE: u8 = 0;
const ENC_BITMAP: u8 = 1;
const ENC_RICE: u8 = 2;
/// Gaps as canonical-Huffman-coded bit lengths plus raw low bits (wins over
/// Rice on clustered supports, where gap 0 dominates).
const ENC_GHUF: u8 = 3;

fn shard_start(total: usize, n: usize, j: usize) -> usize {
    ((total as u128 * j as u128) / n as u128) as usize
}

fn shard_len(total: usize, n: usize, j: usize) -> usize {
    shard_start(total, n, j + 1) - shard_start(total, n, j)
}

fn ceil_div(a: usize, b: usize) -> usize {
    a / b + usize::from(a % b != 0)
}

fn npieces(len: usize) -> usize {
    ceil_div(len, PIECE_ELEMS)
}

fn present(v: f32) -> bool {
    v.to_bits() != 0
}

fn rd_u32(b: &[u8], p: usize) -> Option<u32> {
    let s = b.get(p..p + 4)?;
    Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn rd_u64(b: &[u8], p: usize) -> Option<u64> {
    let s = b.get(p..p + 8)?;
    let mut a = [0u8; 8];
    a.copy_from_slice(s);
    Some(u64::from_le_bytes(a))
}

/// LSB-first bit writer appending to a byte buffer.
struct BitWriter {
    acc: u64,
    n: u32,
}

impl BitWriter {
    /// Append the low `nbits` (<= 32) bits of `val` (higher bits must be zero).
    fn put(&mut self, buf: &mut Vec<u8>, val: u64, nbits: u32) {
        self.acc |= val << self.n;
        self.n += nbits;
        while self.n >= 8 {
            buf.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }

    /// Golomb-Rice code: unary quotient (ones, then a zero) + `k` low bits.
    fn put_rice(&mut self, buf: &mut Vec<u8>, g: u64, k: u32) {
        let mut q = g >> k;
        while q >= 32 {
            self.put(buf, 0xFFFF_FFFF, 32);
            q -= 32;
        }
        self.put(buf, (1u64 << q) - 1, q as u32);
        self.put(buf, 0, 1);
        if k > 0 {
            self.put(buf, g & ((1u64 << k) - 1), k);
        }
    }

    fn finish(self, buf: &mut Vec<u8>) {
        if self.n > 0 {
            buf.push(self.acc as u8);
        }
    }
}

/// LSB-first bit reader with a 64-bit refill buffer.
struct BitReader<'a> {
    buf: &'a [u8],
    pos: usize,
    acc: u64,
    nacc: u32,
}

impl<'a> BitReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0, acc: 0, nacc: 0 }
    }

    /// Read `nbits` (<= 32) bits.
    fn get(&mut self, nbits: u32) -> Option<u64> {
        while self.nacc <= 56 && self.pos < self.buf.len() {
            self.acc |= u64::from(self.buf[self.pos]) << self.nacc;
            self.pos += 1;
            self.nacc += 8;
        }
        if self.nacc < nbits {
            return None;
        }
        let v = self.acc & ((1u64 << nbits) - 1);
        self.acc >>= nbits;
        self.nacc -= nbits;
        Some(v)
    }

    fn rice(&mut self, k: u32) -> Option<u64> {
        let mut q = 0u64;
        while self.get(1)? == 1 {
            q += 1;
        }
        let low = self.get(k)?;
        Some((q << k) | low)
    }
}

// ---------------------------------------------------------------------------
// Value codec: sign, exponent (raw 8 bits, or a Rice code of its distance
// below the piece's maximum exponent with an escape to the raw exponent),
// then the mantissa minus its low `mant_drop(e)` bits, which the quantizer
// guarantees to be zero.
// ---------------------------------------------------------------------------

const VAL_RAW: u8 = 0;
const VAL_EXP: u8 = 1;
/// Canonical Huffman code per exponent; the header's `k` byte holds the
/// smallest coded exponent and is followed by 4-bit code lengths for
/// exponents `k..=emax` (0 = absent).
const VAL_HUF: u8 = 2;
/// Maximum Huffman code length.
const HUF_MAX: u32 = 15;
/// Exponent-code unary escape length.
const EXP_ESC: u32 = 12;
/// Value codec header: mode u8 | emax u8 | k u8 | drop u8 | grid u8.
const VH_LEN: usize = 5;
/// `drop` flag selecting log-domain coding: values with biased exponent in
/// `1..=253` above the grid regime carry a 12-bit code `c` of `log2(1 + m)`
/// in the top mantissa bits (value = 2^(e-127) * 2^(c/4096), relative error
/// <= 2^(2^-13) - 1 ~ 8.46e-5); other exponents use linear rounding.
const LOG_FLAG: u32 = 0x80;
/// Log code bits (mantissa bits dropped = 23 - LOG_BITS).
const LOG_BITS: u32 = 12;
/// Rounding applied to all-gather values that already hold the complete sum.
const AG_DROP: u32 = LOG_FLAG | (23 - LOG_BITS);

#[derive(Clone, Copy)]
struct ValCodec {
    mode: u8,
    emax: u32,
    k: u32,
    /// Relative rounding: low mantissa bits omitted from every value.
    drop: u32,
    /// Absolute rounding grid as a biased exponent `t` (grid = 2^(t-150));
    /// 0 = none, otherwise >= 25.
    t: u32,
    /// Huffman code length per exponent (VAL_HUF only; 0 = absent).
    lens: [u8; 256],
}

/// Encoded value-codec header length (including any Huffman length table).
fn vh_len(c: &ValCodec) -> usize {
    if c.mode == VAL_HUF {
        VH_LEN + ceil_div((c.emax - c.k + 1) as usize, 2)
    } else {
        VH_LEN
    }
}

/// Huffman code lengths for symbol counts `cnt` (all > 0).
fn huff_lens(cnt: &[u64]) -> Vec<u32> {
    let m = cnt.len();
    if m <= 1 {
        return vec![1; m];
    }
    // Leaves are 0..m; internal nodes get increasing indices, so every
    // parent index exceeds its children's and the root is 2m - 2.
    let mut parent = vec![0usize; 2 * m - 1];
    let mut heap = BinaryHeap::with_capacity(m);
    for (i, &c) in cnt.iter().enumerate() {
        heap.push(Reverse((c, i)));
    }
    let mut next = m;
    while let (Some(Reverse((c1, a))), Some(Reverse((c2, b)))) = (heap.pop(), heap.pop()) {
        parent[a] = next;
        parent[b] = next;
        heap.push(Reverse((c1 + c2, next)));
        next += 1;
    }
    let mut depth = vec![0u32; 2 * m - 1];
    for i in (0..2 * m - 2).rev() {
        depth[i] = depth[parent[i]] + 1;
    }
    depth.truncate(m);
    depth
}

/// Huffman code lengths limited to `HUF_MAX` (counts are flattened until the
/// tree is shallow enough; all-ones counts give lengths <= 8).
fn huff_limited(cnt: &[u64]) -> Vec<u32> {
    let mut c = cnt.to_vec();
    loop {
        let lens = huff_lens(&c);
        if lens.iter().all(|&l| l <= HUF_MAX) {
            return lens;
        }
        for x in c.iter_mut() {
            *x = (*x >> 1).max(1);
        }
    }
}

/// Value codec plus derived canonical Huffman tables.
struct Coder {
    vc: ValCodec,
    /// Bit-reversed canonical code per exponent (for the LSB-first writer).
    code: [u32; 256],
    /// Number of codes of each length.
    count: [u32; 16],
    /// Coded exponents in canonical (length, exponent) order.
    syms: Vec<u8>,
}

impl Coder {
    fn new(vc: ValCodec) -> Self {
        let mut c = Coder { vc, code: [0; 256], count: [0; 16], syms: Vec::new() };
        if vc.mode == VAL_HUF {
            for len in 1..=HUF_MAX as usize {
                for e in 0..256usize {
                    if vc.lens[e] as usize == len {
                        c.syms.push(e as u8);
                        c.count[len] += 1;
                    }
                }
            }
            let mut code = 0u32;
            let mut prev = 0u32;
            for &e in &c.syms {
                let len = u32::from(vc.lens[e as usize]);
                code <<= len - prev;
                prev = len;
                c.code[e as usize] = code.reverse_bits() >> (32 - len);
                code += 1;
            }
        }
        c
    }

    /// Decode one canonical Huffman symbol (bits arrive MSB-first).
    fn get_sym(&self, r: &mut BitReader<'_>) -> Option<u32> {
        let (mut code, mut first, mut index) = (0u32, 0u32, 0usize);
        for len in 1..=HUF_MAX as usize {
            code |= r.get(1)? as u32;
            let count = self.count[len];
            if code >= first && code - first < count {
                return self.syms.get(index + (code - first) as usize).map(|&e| u32::from(e));
            }
            index += count as usize;
            first = (first + count) << 1;
            code <<= 1;
        }
        None
    }
}

/// Low mantissa bits omitted for a value with biased exponent `e`.
fn mant_drop(e: u32, drop: u32, t: u32) -> u32 {
    let lin = t.saturating_sub(e).min(23);
    if drop & LOG_FLAG != 0 {
        // Exponents too large for the log code keep 13 linear mantissa bits
        // (relative error <= 2^-14).
        let d = if e >= 254 { 10 } else { 23 - LOG_BITS };
        return d.max(lin);
    }
    drop.max(lin)
}

/// Whether a value with biased exponent `e` carries a log code.
fn is_log(e: u32, drop: u32, t: u32) -> bool {
    drop & LOG_FLAG != 0 && (1..=253).contains(&e) && t.saturating_sub(e) <= 23 - LOG_BITS
}

/// Log-domain counterpart of `quantize` (returns the coded bit pattern for
/// log-regime values; everything else is rounded linearly and consistently
/// with `mant_drop`, since a carry yields a zero mantissa = log code 0).
fn quantize_log(v: f32, drop: u32, t: u32, zero: f32) -> f32 {
    let b = v.to_bits();
    let e = (b >> 23) & 0xFF;
    if b & 0x7FFF_FFFF == 0 {
        return v;
    }
    if !is_log(e, drop, t) {
        let lin = if e >= 254 { 10 } else { 23 - LOG_BITS };
        return quantize(v, lin, t, zero);
    }
    let m = f64::from(b & 0x7F_FFFF) / 8_388_608.0;
    let scale = f64::from(1u32 << LOG_BITS);
    let c = ((1.0 + m).log2() * scale).round() as u32;
    let (e, c) = if c >= 1u32 << LOG_BITS { (e + 1, 0) } else { (e, c) };
    f32::from_bits((b & 0x8000_0000) | (e << 23) | (c << (23 - LOG_BITS)))
}

/// Biased exponent `t` of the absolute rounding grid `2^(t-150)` for `n`
/// workers: `(n + 1)` half-grid errors stay within 0.98e-5 of the 1e-5 slack.
/// The remainder (>= 2e-7) covers the all-gather's relative rounding applied
/// to those absolute errors (~8.5e-5 * n * grid / 2); every other rounding is
/// relative to the exact sum and fits in the unused part of the 1e-4 budget.
fn grid_exp(n: usize) -> u32 {
    let lim = 1.96e-5 / (n as f64 + 1.0);
    let mut l = 0i32;
    while 2.0f64.powi(l) > lim {
        l -= 1;
    }
    let t = 150 + l;
    if t >= 25 {
        t as u32
    } else {
        0
    }
}

/// Round `v` (nearest) so that its low `mant_drop(e)` mantissa bits are zero:
/// to `23 - drop` mantissa bits and to the absolute grid `2^(t-150)`.
/// Values below half a grid step (and subnormals when rounding) become `zero`;
/// a rounding carry into the inf/NaN exponent falls back to truncation.
fn quantize(v: f32, drop: u32, t: u32, zero: f32) -> f32 {
    if drop & LOG_FLAG != 0 {
        return quantize_log(v, drop, t, zero);
    }
    let b = v.to_bits();
    if b & 0x7FFF_FFFF == 0 {
        return v;
    }
    let e = (b >> 23) & 0xFF;
    if e == 0xFF {
        return f32::from_bits(b & !((1u32 << drop) - 1));
    }
    if t >= 25 {
        if e + 24 < t {
            return zero;
        }
        if e + 24 == t {
            // |v| in [grid/2, grid): round up to +-grid.
            return f32::from_bits((b & 0x8000_0000) | ((t - 23) << 23));
        }
    }
    if e == 0 {
        return if drop == 0 { v } else { zero };
    }
    let d = mant_drop(e, drop, t);
    if d == 0 {
        return v;
    }
    let mask = (1u32 << d) - 1;
    let r = b.wrapping_add(1u32 << (d - 1)) & !mask;
    if (r >> 23) & 0xFF == 0xFF {
        f32::from_bits(b & !mask)
    } else {
        f32::from_bits(r)
    }
}

fn exp_code_bits(d: u32, k: u32) -> u64 {
    let q = d >> k;
    if q < EXP_ESC {
        u64::from(q + 1 + k)
    } else {
        u64::from(EXP_ESC + 8)
    }
}

/// Best value codec for `m` values with exponent histogram `hist`; returns
/// the codec and its total bit cost.
fn pick_codec(hist: &[u64; 256], m: u64, drop: u32, t: u32) -> (ValCodec, u64) {
    let raw = ValCodec { mode: VAL_RAW, emax: 0, k: 0, drop, t, lens: [0; 256] };
    if m == 0 {
        return (raw, 0);
    }
    let emax = (0..256usize).rev().find(|&e| hist[e] > 0).unwrap_or(0) as u32;
    let mut mant = 0u64;
    for (e, &h) in hist.iter().enumerate() {
        if h > 0 {
            mant += h * u64::from(23 - mant_drop(e as u32, drop, t));
        }
    }
    let mut best = (raw, 9 * m + mant);
    for k in 0..=4u32 {
        let mut bits = m + mant;
        for e in 0..=emax as usize {
            if hist[e] > 0 {
                bits += hist[e] * exp_code_bits(emax - e as u32, k);
            }
        }
        if bits < best.1 {
            best = (ValCodec { mode: VAL_EXP, emax, k, drop, t, lens: [0; 256] }, bits);
        }
    }
    // Huffman-coded exponents (cost includes the length table).
    let syms: Vec<usize> = (0..256usize).filter(|&e| hist[e] > 0).collect();
    if let Some(&emin) = syms.first() {
        let cnt: Vec<u64> = syms.iter().map(|&e| hist[e]).collect();
        let hl = huff_limited(&cnt);
        let table = ceil_div(emax as usize - emin + 1, 2) as u64;
        let mut bits = m + mant + 8 * table;
        let mut lens = [0u8; 256];
        for (i, &e) in syms.iter().enumerate() {
            bits += hist[e] * u64::from(hl[i]);
            lens[e] = hl[i] as u8;
        }
        if bits < best.1 {
            best = (ValCodec { mode: VAL_HUF, emax, k: emin as u32, drop, t, lens }, bits);
        }
    }
    best
}

fn put_vh(buf: &mut Vec<u8>, c: &ValCodec) {
    buf.push(c.mode);
    buf.push(c.emax as u8);
    buf.push(c.k as u8);
    buf.push(c.drop as u8);
    buf.push(c.t as u8);
    if c.mode == VAL_HUF {
        let (lo, hi) = (c.k as usize, c.emax as usize);
        let mut e = lo;
        while e <= hi {
            let l1 = if e < hi { c.lens[e + 1] } else { 0 };
            buf.push(c.lens[e] | (l1 << 4));
            e += 2;
        }
    }
}

fn read_vh(body: &[u8], p: usize) -> Option<ValCodec> {
    let s = body.get(p..p + VH_LEN)?;
    if s[0] > VAL_HUF
        || (s[0] != VAL_HUF && s[2] > 31)
        || (s[0] == VAL_HUF && s[2] > s[1])
        || (u32::from(s[3]) & !LOG_FLAG) > 23
    {
        return None;
    }
    let mut c = ValCodec {
        mode: s[0],
        emax: u32::from(s[1]),
        k: u32::from(s[2]),
        drop: u32::from(s[3]),
        t: u32::from(s[4]),
        lens: [0; 256],
    };
    if c.mode == VAL_HUF {
        let (lo, hi) = (c.k as usize, c.emax as usize);
        let tab = body.get(p + VH_LEN..p + vh_len(&c))?;
        for e in lo..=hi {
            let byte = tab[(e - lo) / 2];
            c.lens[e] = if (e - lo) % 2 == 0 { byte & 0xF } else { byte >> 4 };
        }
    }
    Some(c)
}

fn put_val(w: &mut BitWriter, buf: &mut Vec<u8>, v: f32, cd: &Coder) {
    let c = &cd.vc;
    let b = v.to_bits();
    let e = (b >> 23) & 0xFF;
    if c.mode == VAL_RAW {
        // Sign + raw exponent.
        w.put(buf, u64::from(b >> 23), 9);
    } else if c.mode == VAL_HUF {
        w.put(buf, u64::from(b >> 31), 1);
        w.put(buf, u64::from(cd.code[e as usize]), u32::from(c.lens[e as usize]));
    } else {
        w.put(buf, u64::from(b >> 31), 1);
        let q = if e <= c.emax { (c.emax - e) >> c.k } else { EXP_ESC };
        if q < EXP_ESC {
            // q ones followed by a terminating zero.
            w.put(buf, (1u64 << q) - 1, q + 1);
            if c.k > 0 {
                w.put(buf, u64::from((c.emax - e) & ((1u32 << c.k) - 1)), c.k);
            }
        } else {
            w.put(buf, (1u64 << EXP_ESC) - 1, EXP_ESC);
            w.put(buf, u64::from(e), 8);
        }
    }
    let d = mant_drop(e, c.drop, c.t);
    w.put(buf, u64::from((b & 0x7F_FFFF) >> d), 23 - d);
}

fn get_val(r: &mut BitReader<'_>, cd: &Coder) -> Option<f32> {
    let c = &cd.vc;
    let (s, e) = if c.mode == VAL_RAW {
        let se = r.get(9)? as u32;
        (se >> 8, se & 0xFF)
    } else if c.mode == VAL_HUF {
        let s = r.get(1)? as u32;
        (s, cd.get_sym(r)?)
    } else {
        let s = r.get(1)? as u32;
        let mut q = 0u32;
        while q < EXP_ESC && r.get(1)? == 1 {
            q += 1;
        }
        let e = if q == EXP_ESC {
            r.get(8)? as u32
        } else {
            let dist = (u64::from(q) << c.k) | r.get(c.k)?;
            u64::from(c.emax).checked_sub(dist)? as u32
        };
        (s, e)
    };
    let d = mant_drop(e, c.drop, c.t);
    let m = (r.get(23 - d)? as u32) << d;
    if is_log(e, c.drop, c.t) {
        let code = f64::from(m >> (23 - LOG_BITS)) / f64::from(1u32 << LOG_BITS);
        let mag = (2.0f64.powi(e as i32 - 127) * code.exp2()) as f32;
        return Some(if s != 0 { -mag } else { mag });
    }
    Some(f32::from_bits((s << 31) | (e << 23) | m))
}

/// Chosen encoding of one piece.
#[derive(Clone, Copy)]
struct Plan {
    enc: u8,
    bytes: usize,
    nnz: usize,
    /// Rice parameter for gaps (ENC_RICE only).
    k: u32,
    /// Codec for the encoded values.
    vc: ValCodec,
    /// Bit cost of the present values under their best codec.
    pv_bits: u64,
    /// Bit cost of the present values under the all-gather rounding
    /// (`AG_DROP`), used to estimate all-gather sizes.
    ag_bits: u64,
    /// Gap symbol codec (ENC_GHUF only).
    gvc: ValCodec,
}

fn rice_bits(gaps: &[u32], k: u32) -> u64 {
    gaps.iter().map(|&g| u64::from(g >> k)).sum::<u64>() + gaps.len() as u64 * (1 + u64::from(k))
}

/// Gap symbol: 0 for a zero gap, otherwise the gap's bit length (the gap's
/// remaining `sym - 1` low bits follow the symbol's code).
fn gap_sym(g: u32) -> u32 {
    32 - g.leading_zeros()
}

/// Canonical Huffman codec for gap symbol counts `hist` (at least one
/// present); returns the codec and its bit cost (symbol codes, raw low bits
/// and length table).
fn gap_codec(hist: &[u64; 256]) -> (ValCodec, u64) {
    let syms: Vec<usize> = (0..256usize).filter(|&s| hist[s] > 0).collect();
    let cnt: Vec<u64> = syms.iter().map(|&s| hist[s]).collect();
    let hl = huff_limited(&cnt);
    let lo = syms.first().copied().unwrap_or(0);
    let hi = syms.last().copied().unwrap_or(0);
    let mut bits = 8 * ceil_div(hi - lo + 1, 2) as u64;
    let mut lens = [0u8; 256];
    for (i, &s) in syms.iter().enumerate() {
        bits += hist[s] * u64::from(hl[i] + (s as u32).saturating_sub(1));
        lens[s] = hl[i] as u8;
    }
    (ValCodec { mode: VAL_HUF, emax: hi as u32, k: lo as u32, drop: 0, t: 0, lens }, bits)
}

/// Pick the smallest of the dense / bitmap / Rice encodings for `vals`, which
/// must already be quantized with the same `drop` and grid `t`.
fn plan(vals: &[f32], drop: u32, t: u32) -> Plan {
    let n = vals.len();
    let mut hist = [0u64; 256];
    let mut zeros = 0u64;
    for &v in vals {
        let b = v.to_bits();
        if b == 0 {
            zeros += 1;
        } else {
            hist[((b >> 23) & 0xFF) as usize] += 1;
        }
    }
    let nnz = n - zeros as usize;
    let (pvc, pbits) = pick_codec(&hist, nnz as u64, drop, t);
    let (_, abits) = pick_codec(&hist, nnz as u64, AG_DROP, t);
    let bitmap = ceil_div(n, 8) + VH_LEN + ceil_div(pbits as usize, 8);
    let mut best = Plan {
        enc: ENC_BITMAP,
        bytes: bitmap,
        nnz,
        k: 0,
        vc: pvc,
        pv_bits: pbits,
        ag_bits: abits,
        gvc: pvc,
    };
    let mut hall = hist;
    hall[0] += zeros;
    let (dvc, dbits) = pick_codec(&hall, n as u64, drop, t);
    let dense = VH_LEN + ceil_div(dbits as usize, 8);
    if dense <= best.bytes {
        best = Plan { enc: ENC_DENSE, bytes: dense, vc: dvc, ..best };
    }
    // Rice needs at least one bit per non-zero on top of the values.
    if 5 + VH_LEN + ceil_div(pbits as usize + nnz, 8) < best.bytes {
        let mut gaps = Vec::with_capacity(nnz);
        let mut next = 0usize;
        for (i, &v) in vals.iter().enumerate() {
            if present(v) {
                gaps.push((i - next) as u32);
                next = i + 1;
            }
        }
        let gsum: u64 = gaps.iter().map(|&g| u64::from(g)).sum();
        let mean = gsum / nnz.max(1) as u64;
        let hi = (64 - mean.leading_zeros()).min(31);
        let lo = hi.saturating_sub(2);
        for k in lo..=hi {
            let bytes = 5 + VH_LEN + ceil_div((rice_bits(&gaps, k) + pbits) as usize, 8);
            if bytes < best.bytes {
                best = Plan { enc: ENC_RICE, bytes, k, vc: pvc, ..best };
            }
        }
        if nnz > 0 {
            let mut ghist = [0u64; 256];
            for &g in &gaps {
                ghist[gap_sym(g) as usize] += 1;
            }
            let (gvc, gbits) = gap_codec(&ghist);
            let bytes = 4 + 2 * VH_LEN + ceil_div((gbits + pbits) as usize, 8);
            if bytes < best.bytes {
                best = Plan { enc: ENC_GHUF, bytes, vc: pvc, gvc, ..best };
            }
        }
    }
    best
}

/// Estimated encoded bytes of `c` elements with density `x`, at `vb` bytes
/// per encoded value.
fn est_bytes(x: f64, c: usize, vb: f64) -> f64 {
    let c = c as f64;
    if x <= 0.0 {
        return 8.0;
    }
    let dense = vb * c;
    let bitmap = c / 8.0 + vb * c * x;
    let rice = 8.0 + c * x * (vb + ((1.0 / x).log2() + 1.5) / 8.0);
    dense.min(bitmap).min(rice)
}

fn encode_msg(
    kind: u8,
    epoch: u64,
    total: usize,
    offset: usize,
    aux: u32,
    vals: &[f32],
    drop: u32,
    t: u32,
) -> Vec<u8> {
    let p = plan(vals, drop, t);
    encode_with(kind, epoch, total, offset, aux, vals, &p)
}

fn encode_with(
    kind: u8,
    epoch: u64,
    total: usize,
    offset: usize,
    aux: u32,
    vals: &[f32],
    p: &Plan,
) -> Vec<u8> {
    let n = vals.len();
    let mut buf = Vec::with_capacity(HDR_LEN + p.bytes);
    buf.push(kind);
    buf.push(p.enc);
    buf.extend_from_slice(&epoch.to_le_bytes());
    buf.extend_from_slice(&(total as u64).to_le_bytes());
    buf.extend_from_slice(&(offset as u64).to_le_bytes());
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    buf.extend_from_slice(&aux.to_le_bytes());
    let cd = Coder::new(p.vc);
    match p.enc {
        ENC_DENSE => {
            put_vh(&mut buf, &p.vc);
            let mut w = BitWriter { acc: 0, n: 0 };
            for &v in vals {
                put_val(&mut w, &mut buf, v, &cd);
            }
            w.finish(&mut buf);
        }
        ENC_BITMAP => {
            let start = buf.len();
            buf.resize(start + ceil_div(n, 8), 0);
            for (i, &v) in vals.iter().enumerate() {
                if present(v) {
                    buf[start + i / 8] |= 1u8 << (i % 8);
                }
            }
            put_vh(&mut buf, &p.vc);
            let mut w = BitWriter { acc: 0, n: 0 };
            for &v in vals {
                if present(v) {
                    put_val(&mut w, &mut buf, v, &cd);
                }
            }
            w.finish(&mut buf);
        }
        ENC_GHUF => {
            buf.extend_from_slice(&(p.nnz as u32).to_le_bytes());
            put_vh(&mut buf, &p.gvc);
            put_vh(&mut buf, &p.vc);
            let gcd = Coder::new(p.gvc);
            let mut w = BitWriter { acc: 0, n: 0 };
            let mut next = 0usize;
            for (i, &v) in vals.iter().enumerate() {
                if present(v) {
                    let g = (i - next) as u32;
                    let s = gap_sym(g);
                    let len = u32::from(p.gvc.lens[s as usize]);
                    w.put(&mut buf, u64::from(gcd.code[s as usize]), len);
                    if s > 1 {
                        w.put(&mut buf, u64::from(g & ((1u32 << (s - 1)) - 1)), s - 1);
                    }
                    put_val(&mut w, &mut buf, v, &cd);
                    next = i + 1;
                }
            }
            w.finish(&mut buf);
        }
        _ => {
            buf.extend_from_slice(&(p.nnz as u32).to_le_bytes());
            buf.push(p.k as u8);
            put_vh(&mut buf, &p.vc);
            let mut w = BitWriter { acc: 0, n: 0 };
            let mut next = 0usize;
            for (i, &v) in vals.iter().enumerate() {
                if present(v) {
                    w.put_rice(&mut buf, (i - next) as u64, p.k);
                    put_val(&mut w, &mut buf, v, &cd);
                    next = i + 1;
                }
            }
            w.finish(&mut buf);
        }
    }
    buf
}

struct Msg<'a> {
    kind: u8,
    enc: u8,
    epoch: u64,
    total: usize,
    offset: usize,
    count: usize,
    aux: u32,
    body: &'a [u8],
}

fn parse(buf: &[u8]) -> Option<Msg<'_>> {
    if buf.len() < HDR_LEN {
        return None;
    }
    Some(Msg {
        kind: buf[0],
        enc: buf[1],
        epoch: rd_u64(buf, 2)?,
        total: rd_u64(buf, 10)? as usize,
        offset: rd_u64(buf, 18)? as usize,
        count: rd_u32(buf, 26)? as usize,
        aux: rd_u32(buf, 30)?,
        body: &buf[HDR_LEN..],
    })
}

/// Decode a piece body, invoking `f(i, v)` for every present element with
/// `i < count`. Returns false on malformed input.
fn decode_body<F: FnMut(usize, f32)>(enc: u8, count: usize, body: &[u8], mut f: F) -> bool {
    decode_inner(enc, count, body, &mut f).is_some()
}

fn decode_inner<F: FnMut(usize, f32)>(enc: u8, count: usize, body: &[u8], f: &mut F) -> Option<()> {
    match enc {
        ENC_DENSE => {
            let vc = read_vh(body, 0)?;
            let mut r = BitReader::new(&body[vh_len(&vc)..]);
            let cd = Coder::new(vc);
            for i in 0..count {
                let v = get_val(&mut r, &cd)?;
                if present(v) {
                    f(i, v);
                }
            }
        }
        ENC_BITMAP => {
            let bm = ceil_div(count, 8);
            let vc = read_vh(body, bm)?;
            let mut r = BitReader::new(&body[bm + vh_len(&vc)..]);
            let cd = Coder::new(vc);
            for i in 0..count {
                if body[i / 8] & (1u8 << (i % 8)) != 0 {
                    f(i, get_val(&mut r, &cd)?);
                }
            }
        }
        ENC_RICE => {
            let nnz = rd_u32(body, 0)? as usize;
            let k = u32::from(*body.get(4)?);
            if nnz > count || k > 31 {
                return None;
            }
            let vc = read_vh(body, 5)?;
            let mut r = BitReader::new(&body[5 + vh_len(&vc)..]);
            let cd = Coder::new(vc);
            let mut next = 0usize;
            for _ in 0..nnz {
                let i = next.checked_add(r.rice(k)? as usize)?;
                if i >= count {
                    return None;
                }
                f(i, get_val(&mut r, &cd)?);
                next = i + 1;
            }
        }
        ENC_GHUF => {
            let nnz = rd_u32(body, 0)? as usize;
            if nnz > count {
                return None;
            }
            let gvc = read_vh(body, 4)?;
            if gvc.mode != VAL_HUF {
                return None;
            }
            let p = 4 + vh_len(&gvc);
            let vc = read_vh(body, p)?;
            let mut r = BitReader::new(&body[p + vh_len(&vc)..]);
            let gcd = Coder::new(gvc);
            let cd = Coder::new(vc);
            let mut next = 0usize;
            for _ in 0..nnz {
                let s = gcd.get_sym(&mut r)?;
                let g = match s {
                    0 => 0,
                    1..=31 => (1u64 << (s - 1)) | r.get(s - 1)?,
                    _ => return None,
                };
                let i = next.checked_add(g as usize)?;
                if i >= count {
                    return None;
                }
                f(i, get_val(&mut r, &cd)?);
                next = i + 1;
            }
        }
        _ => return None,
    }
    Some(())
}

/// Split a buffer of `[u32 len][frame]` records into frames; returns the frames
/// and the number of bytes consumed.
fn split_frames(buf: &[u8]) -> (Vec<Vec<u8>>, usize) {
    let mut frames = Vec::new();
    let mut p = 0usize;
    while let Some(len) = rd_u32(buf, p) {
        let len = len as usize;
        if buf.len() < p + 4 + len {
            break;
        }
        frames.push(buf[p + 4..p + 4 + len].to_vec());
        p += 4 + len;
    }
    (frames, p)
}

// ---------------------------------------------------------------------------
// Piece layout
// ---------------------------------------------------------------------------

struct Layout {
    total: usize,
    n: usize,
    /// `base[j]` = global index of the first piece of shard `j`; `base[n]` = count.
    base: Vec<usize>,
}

impl Layout {
    fn new(total: usize, n: usize) -> Self {
        let mut base = Vec::with_capacity(n + 1);
        let mut acc = 0usize;
        for j in 0..n {
            base.push(acc);
            acc += npieces(shard_len(total, n, j));
        }
        base.push(acc);
        Self { total, n, base }
    }

    fn num_pieces(&self) -> usize {
        self.base[self.n]
    }

    /// Map a piece-aligned `(offset, count)` to `(owner shard, global piece)`.
    fn locate(&self, offset: usize, count: usize) -> Option<(usize, usize)> {
        if count == 0 || offset >= self.total {
            return None;
        }
        let j = (0..self.n).find(|&j| offset < shard_start(self.total, self.n, j + 1))?;
        let start = shard_start(self.total, self.n, j);
        let len = shard_len(self.total, self.n, j);
        let loc = offset.checked_sub(start)?;
        if loc % PIECE_ELEMS != 0 || count != PIECE_ELEMS.min(len - loc) {
            return None;
        }
        Some((j, self.base[j] + loc / PIECE_ELEMS))
    }
}

/// One piece of this worker's own tensor, with its chosen encoding.
struct PieceInfo {
    owner: usize,
    q: usize,
    off: usize,
    count: usize,
    plan: Plan,
}

// ---------------------------------------------------------------------------
// Worker
// ---------------------------------------------------------------------------

struct EpochState {
    layout: Layout,
    my_start: usize,
    /// Owned-shard f64 partial of all R-mode contributions (incl. own if R).
    part: Vec<f64>,
    /// Owned-shard R contributor per element: `NO_CONTRIB`, a worker id, or
    /// `MULTI_CONTRIB`.
    contrib: Vec<u32>,
    /// f64 running sum of the full tensor as seen by this worker (always
    /// includes this worker's own values outside owned R pieces).
    sum: Vec<f64>,
    /// This worker's own submitted tensor.
    mine: Vec<f32>,
    /// Mode of this worker's own contribution per global piece (true = B).
    my_b: Vec<bool>,
    /// Owned pieces: RS + BC messages received. Others: BC messages received.
    got: Vec<u32>,
    /// Owned pieces: BC senders seen. Others: total B count announced by the AG.
    nb: Vec<u32>,
    /// Owned pieces: some other worker's BC message carried a present value.
    bnz: Vec<bool>,
    done: Vec<bool>,
    remaining: usize,
    /// Absolute rounding grid exponent (see `grid_exp`).
    grid: u32,
}

impl EpochState {
    fn mark_done(&mut self, q: usize) {
        if !self.done[q] {
            self.done[q] = true;
            self.remaining -= 1;
        }
    }

    /// Fold the owned partial into `sum` and build the per-destination
    /// all-gather frames for owned piece at `off..off+cnt`.
    fn all_gather(
        &mut self,
        epoch: u64,
        off: usize,
        cnt: usize,
        total_b: u32,
        drop: u32,
        me: usize,
    ) -> Vec<(usize, Vec<u8>)> {
        let n = self.layout.n;
        let loc = off - self.my_start;
        let part = &self.part[loc..loc + cnt];
        let contrib = &self.contrib[loc..loc + cnt];
        let base: Vec<f32> = part
            .iter()
            .zip(contrib)
            .map(|(&x, &c)| {
                if c == NO_CONTRIB {
                    0.0
                } else {
                    let y = x as f32;
                    if present(y) {
                        y
                    } else {
                        -0.0
                    }
                }
            })
            .collect();
        for (s, &v) in self.sum[off..off + cnt].iter_mut().zip(&base) {
            *s += v as f64;
        }
        let t = self.grid;
        let base: Vec<f32> = base.iter().map(|&v| quantize(v, drop, t, -0.0)).collect();
        let total = self.layout.total;
        let tailored = contrib
            .iter()
            .any(|&c| c != NO_CONTRIB && c != MULTI_CONTRIB && c as usize != me);
        let mut out = Vec::with_capacity(n - 1);
        if !tailored {
            let msg = encode_msg(KIND_AG, epoch, total, off, total_b, &base, drop, t);
            for k in 1..n {
                out.push(((me + k) % n, msg.clone()));
            }
        } else {
            for k in 1..n {
                let dst = (me + k) % n;
                let vals: Vec<f32> = base
                    .iter()
                    .zip(contrib)
                    .map(|(&v, &c)| if c as usize == dst { 0.0 } else { v })
                    .collect();
                out.push((dst, encode_msg(KIND_AG, epoch, total, off, total_b, &vals, drop, t)));
            }
        }
        out
    }

    /// Apply one message; returns all-gather frames `(dst, frame)` to send.
    fn apply(&mut self, m: &Msg<'_>, me: usize, n: usize) -> Vec<(usize, Vec<u8>)> {
        let mut out = Vec::new();
        if m.total != self.layout.total {
            return out;
        }
        let (j, q) = match self.layout.locate(m.offset, m.count) {
            Some(x) => x,
            None => return out,
        };
        if self.done[q] {
            return out;
        }
        let off = m.offset;
        let cnt = m.count;
        if j == me {
            if self.got[q] as usize >= n - 1 {
                return out;
            }
            let loc = off - self.my_start;
            match m.kind {
                KIND_RS => {
                    let src = m.aux;
                    if src as usize >= n || src as usize == me {
                        return out;
                    }
                    let part = &mut self.part[loc..loc + cnt];
                    let contrib = &mut self.contrib[loc..loc + cnt];
                    let ok = decode_body(m.enc, cnt, m.body, |i, v| {
                        part[i] += v as f64;
                        contrib[i] = if contrib[i] == NO_CONTRIB { src } else { MULTI_CONTRIB };
                    });
                    if !ok {
                        return out;
                    }
                }
                KIND_BC => {
                    let sum = &mut self.sum[off..off + cnt];
                    let mut any = false;
                    let ok = decode_body(m.enc, cnt, m.body, |i, v| {
                        sum[i] += v as f64;
                        any = true;
                    });
                    if !ok {
                        return out;
                    }
                    self.nb[q] += 1;
                    if any {
                        self.bnz[q] = true;
                    }
                }
                _ => return out,
            }
            self.got[q] += 1;
            if self.got[q] as usize == n - 1 {
                let total_b = self.nb[q] + u32::from(self.my_b[q]);
                if (total_b as usize) < n {
                    // Rounding is only safe when the partial is the complete
                    // sum, i.e. no B-mode contribution carries a value.
                    let own_bnz =
                        self.my_b[q] && self.mine[off..off + cnt].iter().any(|&v| present(v));
                    let drop = if self.bnz[q] || own_bnz { 0 } else { AG_DROP };
                    out = self.all_gather(m.epoch, off, cnt, total_b, drop, me);
                }
                self.mark_done(q);
            }
            out
        } else {
            match m.kind {
                KIND_BC => {
                    if self.got[q] as usize >= n - 1 {
                        return out;
                    }
                    let sum = &mut self.sum[off..off + cnt];
                    if !decode_body(m.enc, cnt, m.body, |i, v| sum[i] += v as f64) {
                        return out;
                    }
                    self.got[q] += 1;
                }
                KIND_AG => {
                    if self.nb[q] != NB_UNKNOWN || m.aux as usize >= n {
                        return out;
                    }
                    // In R mode the AG value already includes our own value,
                    // which `sum` holds too: replace it.
                    let rmode = !self.my_b[q];
                    let sum = &mut self.sum[off..off + cnt];
                    let mine = &self.mine[off..off + cnt];
                    let ok = decode_body(m.enc, cnt, m.body, |i, v| {
                        if rmode {
                            sum[i] += v as f64 - mine[i] as f64;
                        } else {
                            sum[i] += v as f64;
                        }
                    });
                    if !ok {
                        return out;
                    }
                    self.nb[q] = m.aux;
                }
                _ => return out,
            }
            let mine_b = u32::from(self.my_b[q]);
            let complete = (self.my_b[q] && self.got[q] as usize == n - 1)
                || (self.nb[q] != NB_UNKNOWN && self.got[q] + mine_b == self.nb[q]);
            if complete {
                self.mark_done(q);
            }
            out
        }
    }
}

struct Worker {
    id: usize,
    n: usize,
    /// Link rate in bytes per microsecond.
    rate: f64,
    /// Base fabric RTT in microseconds.
    rtt: f64,
    use_tcp: bool,
    /// Absolute rounding grid exponent (see `grid_exp`).
    grid: u32,
    states: BTreeMap<u64, EpochState>,
    pending: BTreeMap<u64, Vec<Vec<u8>>>,
    completed: BTreeSet<u64>,
    tcp_bufs: HashMap<NodeId, Vec<u8>>,
    /// Per-destination batch of length-prefixed frames awaiting a WQE.
    out: Vec<Vec<u8>>,
}

impl Worker {
    fn new(id: usize, cfg: &ClusterConfig) -> Self {
        let n = cfg.num_workers.max(1);
        Self {
            id,
            n,
            rate: (cfg.link_bandwidth_gbps * 125.0).max(1.0),
            rtt: cfg.base_rtt_us as f64,
            use_tcp: false,
            grid: grid_exp(n),
            states: BTreeMap::new(),
            pending: BTreeMap::new(),
            completed: BTreeSet::new(),
            tcp_bufs: HashMap::new(),
            out: vec![Vec::new(); n],
        }
    }

    /// Whether broadcasting the whole tensor beats reduce-scatter/all-gather
    /// under the weighted objective (time vs. wire bytes), assuming peers have
    /// similar density with independent supports.
    fn prefer_bcast(&self, total: usize, items: &[PieceInfo]) -> bool {
        let nf = self.n as f64;
        let nnz: usize = items.iter().map(|it| it.plan.nnz).sum();
        let vbits: u64 = items.iter().map(|it| it.plan.pv_bits).sum();
        // All-gathers of R pieces carry complete sums with log-domain
        // mantissas, so their values are cheaper than the contributions.
        let abits: u64 = items.iter().map(|it| it.plan.ag_bits).sum();
        let vb = if nnz > 0 { abits.min(vbits) as f64 / 8.0 / nnz as f64 } else { 4.0 };
        let mut eb = 0.0f64;
        let mut er = 0.0f64;
        for it in items {
            let b = it.plan.bytes as f64 + FRAME_OVH;
            let d = it.plan.nnz as f64 / it.count.max(1) as f64;
            let u = 1.0 - (1.0 - d).powi(self.n as i32 - 1);
            let ag = est_bytes(u, it.count, vb) + FRAME_OVH;
            eb += (nf - 1.0) * b;
            er += (nf - 1.0) / nf * (b + ag);
        }
        eb += (nf - 1.0) * WQE_OVH;
        er += 2.0 * (nf - 1.0) * WQE_OVH;
        let de = eb - er;
        let s4 = 4.0 * total as f64;
        let t_bound = (2.0 * (nf - 1.0) / nf * s4 / self.rate + self.rtt).max(1.0);
        let w_bound = (2.0 * (nf - 1.0) * s4).max(1.0);
        let hop = HOP_RTT_FRACTION * self.rtt;
        let score = 0.65 * (de / self.rate - hop) / t_bound + 0.35 * nf * de / w_bound;
        score < 0.0
    }

    fn send_raw(&mut self, ctx: &mut dyn NodeCtx, dst: usize, data: &[u8]) {
        let d = NodeId::Worker(dst);
        if !self.use_tcp {
            if ctx.rdma_send(d, data, 0).is_ok() {
                return;
            }
            self.use_tcp = true;
        }
        let _ = ctx.tcp_send(d, data);
    }

    fn flush(&mut self, ctx: &mut dyn NodeCtx, dst: usize) {
        let buf = std::mem::take(&mut self.out[dst]);
        if !buf.is_empty() {
            self.send_raw(ctx, dst, &buf);
        }
    }

    fn flush_all(&mut self, ctx: &mut dyn NodeCtx) {
        for k in 1..self.n {
            let j = (self.id + k) % self.n;
            self.flush(ctx, j);
        }
    }

    fn queue(&mut self, ctx: &mut dyn NodeCtx, dst: usize, msg: &[u8]) {
        let b = &mut self.out[dst];
        b.extend_from_slice(&(msg.len() as u32).to_le_bytes());
        b.extend_from_slice(msg);
        if b.len() >= BATCH_BYTES {
            self.flush(ctx, dst);
        }
    }

    fn broadcast(&mut self, ctx: &mut dyn NodeCtx, msg: &[u8]) {
        for k in 1..self.n {
            let j = (self.id + k) % self.n;
            self.queue(ctx, j, msg);
        }
    }

    fn finish(&mut self, epoch: u64, ctx: &mut dyn NodeCtx) {
        let done = self.states.get(&epoch).map(|s| s.remaining == 0).unwrap_or(false);
        if done {
            if let Some(st) = self.states.remove(&epoch) {
                self.completed.insert(epoch);
                let result: Vec<f32> = st.sum.iter().map(|&x| x as f32).collect();
                ctx.complete_epoch(epoch, result);
            }
        }
    }

    fn process(&mut self, buf: &[u8], ctx: &mut dyn NodeCtx) -> Option<u64> {
        let m = parse(buf)?;
        let (me, n) = (self.id, self.n);
        let outs = self.states.get_mut(&m.epoch)?.apply(&m, me, n);
        for (dst, msg) in outs {
            self.queue(ctx, dst, &msg);
        }
        Some(m.epoch)
    }

    fn handle_msg(&mut self, buf: Vec<u8>, ctx: &mut dyn NodeCtx) {
        let epoch = match parse(&buf) {
            Some(m) => m.epoch,
            None => return,
        };
        if self.completed.contains(&epoch) {
            return;
        }
        if !self.states.contains_key(&epoch) {
            self.pending.entry(epoch).or_default().push(buf);
            return;
        }
        if let Some(e) = self.process(&buf, ctx) {
            self.finish(e, ctx);
        }
    }
}

impl WorkerNode for Worker {
    fn on_submit(&mut self, epoch: u64, tensor: &[f32], ctx: &mut dyn NodeCtx) {
        let n = self.n;
        let total = tensor.len();
        if n <= 1 || self.id >= n {
            self.completed.insert(epoch);
            self.pending.remove(&epoch);
            ctx.complete_epoch(epoch, tensor.to_vec());
            return;
        }
        let me = self.id;
        let layout = Layout::new(total, n);
        let np = layout.num_pieces();
        let my_start = shard_start(total, n, me);
        let my_len = shard_len(total, n, me);
        let (own_lo, own_hi) = (layout.base[me], layout.base[me + 1]);
        let nb: Vec<u32> = (0..np)
            .map(|q| if q >= own_lo && q < own_hi { 0 } else { NB_UNKNOWN })
            .collect();

        // Transmitted copy of this worker's contribution, rounded to the
        // absolute grid; local state keeps the exact values.
        let grid = self.grid;
        let qt: Vec<f32> = tensor.iter().map(|&v| quantize(v, 0, grid, 0.0)).collect();

        // Plan every piece, interleaved across destination owners.
        let mut items = Vec::with_capacity(np);
        let max_np = (0..n).map(|j| npieces(shard_len(total, n, j))).max().unwrap_or(0);
        for p in 0..max_np {
            for k in 0..n {
                let j = (me + k) % n;
                let len_j = shard_len(total, n, j);
                let loc = p * PIECE_ELEMS;
                if loc >= len_j {
                    continue;
                }
                let off = shard_start(total, n, j) + loc;
                let count = PIECE_ELEMS.min(len_j - loc);
                items.push(PieceInfo {
                    owner: j,
                    q: layout.base[j] + p,
                    off,
                    count,
                    plan: plan(&qt[off..off + count], 0, grid),
                });
            }
        }
        let all_b = total <= TINY_TENSOR_ELEMS || self.prefer_bcast(total, &items);

        let mut st = EpochState {
            layout,
            my_start,
            part: vec![0.0; my_len],
            contrib: vec![NO_CONTRIB; my_len],
            sum: vec![0.0; total],
            mine: tensor.to_vec(),
            my_b: vec![false; np],
            got: vec![0; np],
            nb,
            bnz: vec![false; np],
            done: vec![false; np],
            remaining: np,
            grid,
        };

        for it in &items {
            let (off, c) = (it.off, it.count);
            let vals = &tensor[off..off + c];
            let bcast = all_b || it.plan.nnz == 0;
            if !bcast && it.owner == me {
                let loc = off - my_start;
                for (i, &v) in vals.iter().enumerate() {
                    st.part[loc + i] = v as f64;
                    if present(v) {
                        st.contrib[loc + i] = me as u32;
                    }
                }
                continue;
            }
            for (s, &v) in st.sum[off..off + c].iter_mut().zip(vals) {
                *s += v as f64;
            }
            let qvals = &qt[off..off + c];
            if bcast {
                st.my_b[it.q] = true;
                let msg = encode_with(KIND_BC, epoch, total, off, me as u32, qvals, &it.plan);
                self.broadcast(ctx, &msg);
            } else {
                let msg = encode_with(KIND_RS, epoch, total, off, me as u32, qvals, &it.plan);
                self.queue(ctx, it.owner, &msg);
            }
        }

        self.completed.remove(&epoch);
        self.states.insert(epoch, st);

        // Messages that arrived before this worker submitted.
        if let Some(list) = self.pending.remove(&epoch) {
            for buf in list {
                self.process(&buf, ctx);
            }
        }
        self.finish(epoch, ctx);
        self.flush_all(ctx);
    }

    fn on_net_event(&mut self, event: &NetEvent, ctx: &mut dyn NodeCtx) {
        match event {
            NetEvent::RdmaSendRecv { payload, .. } => {
                let (frames, _) = split_frames(payload);
                for f in frames {
                    self.handle_msg(f, ctx);
                }
            }
            NetEvent::TcpRecv { src, data } => {
                let mut buf = self.tcp_bufs.remove(src).unwrap_or_default();
                buf.extend_from_slice(data);
                let (frames, used) = split_frames(&buf);
                let buf = buf.split_off(used);
                if !buf.is_empty() {
                    self.tcp_bufs.insert(*src, buf);
                }
                for f in frames {
                    self.handle_msg(f, ctx);
                }
            }
            _ => {}
        }
        self.flush_all(ctx);
    }

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}

// ---------------------------------------------------------------------------
// Aggregator (unused: zero heap, zero MR => trivially within the 4 MiB budget)
// ---------------------------------------------------------------------------

struct IdleAggregator;

impl AggregatorNode for IdleAggregator {
    fn on_net_event(&mut self, _event: &NetEvent, _ctx: &mut dyn NodeCtx) {}

    fn on_timer(&mut self, _timer_id: u64, _ctx: &mut dyn NodeCtx) {}
}
