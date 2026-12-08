//! GPT-2 small, running on its original FP32 weights.
//!
//! This one file is the whole model. The same code runs in two places:
//!
//! - natively on your machine, to produce the reply and its key/value history, and
//! - inside ZisK (the "guest"), which re-runs a stretch of positions and proves it got the same
//!   answer.
//!
//! Nothing is quantised: every weight is the f32 from the published checkpoint. The one place we
//! choose how to round is the dot product (see [`dot`]): products and their sum are kept exact,
//! then rounded once to f32. Natively that's ZisK's reference code; in the guest it's the
//! `dot_f32` precompile, which computes exactly the same bits.

pub const WIDTH: usize = 768; // size of each token's vector
pub const CONTEXT: usize = 1024; // most positions GPT-2 can look at
pub const VOCAB: usize = 50257; // number of tokens
pub const LAYERS: usize = 12;
const HEAD: usize = 64; // 12 attention heads of 64 values each

/// Reads the model file piece by piece, in the order `prepare` wrote it.
struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let (bytes, rest) = self.0.split_at(n);
        self.0 = rest;
        bytes
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        self.take(4 * n)
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect()
    }
    /// `n` f32s used in place, no copy. The model file is 500 MB and the cache up to 75 MB, so
    /// copying them out would cost a lot of steps; we read the f32s right where they sit instead.
    /// That needs them 8-byte aligned in memory (the precompile reads whole 8-byte words).
    fn in_place(&mut self, n: usize) -> &'a [f32] {
        let bytes = self.take(n * 4);
        assert!(cfg!(target_endian = "little") && bytes.as_ptr().addr() % 8 == 0);
        // Any 4 bytes are a valid f32, and `bytes` lives as long as the input it came from
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast(), n) }
    }
    fn matrix(&mut self, rows: usize, cols: usize) -> Matrix<'a> {
        Matrix {
            lanes: self.in_place(rows * cols),
            cols,
        }
    }
    fn norm(&mut self) -> Norm {
        Norm(self.floats(WIDTH), self.floats(WIDTH))
    }
    fn linear(&mut self, input: usize, output: usize) -> Linear<'a> {
        Linear(self.matrix(output, input), self.floats(output))
    }
}

/// Weights stored row by row: output `i` is `dot(row i, input)`.
struct Matrix<'a> {
    lanes: &'a [f32],
    cols: usize,
}
impl Matrix<'_> {
    fn row(&self, i: usize) -> &[f32] {
        &self.lanes[i * self.cols..(i + 1) * self.cols]
    }
    fn times(&self, x: &[f32]) -> Vec<f32> {
        assert_eq!(x.len(), self.cols);
        self.lanes
            .chunks_exact(self.cols)
            .map(|row| dot(row, x))
            .collect()
    }
}

/// A matrix and a bias: `W·x + b`.
struct Linear<'a>(Matrix<'a>, Vec<f32>);
impl Linear<'_> {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mut y = self.0.times(x);
        for (v, b) in y.iter_mut().zip(&self.1) {
            *v += b
        }
        y
    }
}

/// Layer norm: centre the vector, scale it to unit variance, then apply the learned scale and
/// shift.
struct Norm(Vec<f32>, Vec<f32>);
impl Norm {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let mean = x.iter().sum::<f32>() / WIDTH as f32;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / WIDTH as f32;
        let inv = 1.0 / libm::sqrtf(var + 1e-5);
        (0..WIDTH)
            .map(|i| (x[i] - mean) * inv * self.0[i] + self.1[i])
            .collect()
    }
}

/// One layer's key/value cache. The positions before this segment are read in place from the
/// input (`*_old`); the ones this segment adds go in `*_new`. Together they're every key so far,
/// then every value so far, one row of WIDTH per position.
#[derive(Default)]
struct Cache<'a> {
    keys_old: &'a [f32],
    keys_new: Vec<f32>,
    values_old: &'a [f32],
    values_new: Vec<f32>,
}
impl Cache<'_> {
    fn keys(&self) -> impl Iterator<Item = &[f32]> {
        self.keys_old
            .chunks_exact(WIDTH)
            .chain(self.keys_new.chunks_exact(WIDTH))
    }
    fn values(&self) -> impl Iterator<Item = &[f32]> {
        self.values_old
            .chunks_exact(WIDTH)
            .chain(self.values_new.chunks_exact(WIDTH))
    }
}

/// Hands every cache, as little-endian f32 bytes in the order segments pass them along (each
/// layer's keys, then its values), to `out` piece by piece, without copying them into one buffer.
fn cache_bytes(caches: &[Cache], out: &mut impl FnMut(&[u8])) {
    fn bytes(v: &[f32]) -> &[u8] {
        // Same memory, viewed as bytes; f32 is little-endian here (checked by `in_place`)
        unsafe { std::slice::from_raw_parts(v.as_ptr().cast(), v.len() * 4) }
    }
    for c in caches {
        for part in [c.keys_old, &c.keys_new, c.values_old, &c.values_new] {
            out(bytes(part))
        }
    }
}

/// Attention for one new position: each head scores the query against every cached key, turns
/// the scores into shares that add up to 1 (softmax), and mixes the cached values by those shares.
fn attention(query: &[f32], cache: &Cache) -> Vec<f32> {
    // One pointer per cached position, gathered once: the loops below walk these thousands of
    // times, and a plain list is much cheaper to walk than the old-then-new chain
    let keys: Vec<&[f32]> = cache.keys().collect();
    let values: Vec<&[f32]> = cache.values().collect();
    let mut ctx = vec![0.; WIDTH];
    for h in (0..WIDTH).step_by(HEAD) {
        let q = &query[h..h + HEAD];
        let mut scores: Vec<_> = keys
            .iter()
            .map(|k| dot(q, &k[h..h + HEAD]) / 8.) // 8 = √64, the usual scaling
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for s in &mut scores {
            *s = exp_neg(*s - max)
        }
        let total = scores.iter().sum::<f32>();
        // Mixing is a dot product too: value j of this head is Σ share · value[j] over the cached
        // positions. The precompile takes an even count, so an odd one gets a 0 · 0 pair on the
        // end, which adds exactly nothing.
        let mut shares: Vec<f32> = scores.iter().map(|s| s / total).collect();
        if shares.len() % 2 == 1 {
            shares.push(0.);
        }
        let mut column = vec![0f32; shares.len()];
        for j in h..h + HEAD {
            for (c, v) in column.iter_mut().zip(&values) {
                *c = v[j]
            }
            ctx[j] = dot(&shares, &column);
        }
    }
    ctx
}

/// One transformer block.
struct Layer<'a> {
    ln1: Norm,
    qkv: Linear<'a>, // makes the query, key and value in one go
    out: Linear<'a>,
    ln2: Norm,
    up: Linear<'a>, // the MLP: 768 → 3072 → 768
    down: Linear<'a>,
}

pub struct Model<'a> {
    embed: Matrix<'a>, // token embeddings; also the final classifier (GPT-2 shares them)
    positions: &'a [f32],
    layers: Vec<Layer<'a>>,
    final_norm: Norm,
}

impl<'a> Model<'a> {
    /// Reads a model file written by `prepare`.
    pub fn read(blob: &'a [u8]) -> Self {
        let mut r = Reader(blob);
        assert_eq!(r.take(8), b"GPT2FP01");
        let embed = r.matrix(VOCAB, WIDTH);
        let positions = r.in_place(CONTEXT * WIDTH);
        let layers = (0..LAYERS)
            .map(|_| Layer {
                ln1: r.norm(),
                qkv: r.linear(WIDTH, 3 * WIDTH),
                out: r.linear(WIDTH, WIDTH),
                ln2: r.norm(),
                up: r.linear(WIDTH, 4 * WIDTH),
                down: r.linear(4 * WIDTH, WIDTH),
            })
            .collect();
        let final_norm = r.norm();
        assert!(r.0.is_empty());
        Self {
            embed,
            positions,
            layers,
            final_norm,
        }
    }

    /// Greedy decoding: `count` tokens after `prompt`, always taking the top-scoring token.
    ///
    /// With `history`, the model is fed those tokens after the prompt instead of its own picks
    /// ("teacher forcing"), but still predicts every step; the benchmark uses that to compare
    /// next-token choices position by position.
    pub fn predict(&self, prompt: &[u32], count: usize, history: Option<&[u32]>) -> Vec<u32> {
        if let Some(ids) = history {
            assert_eq!(ids.len(), count);
        }
        assert!(
            !prompt.is_empty() && count > 0 && prompt.len().checked_add(count).unwrap() <= CONTEXT
        );
        let mut caches: Vec<Cache> = (0..LAYERS).map(|_| Cache::default()).collect();
        let mut reply = Vec::with_capacity(count);
        for pos in 0..prompt.len() + count - 1 {
            let token = if pos < prompt.len() {
                prompt[pos]
            } else {
                history.unwrap_or(&reply)[pos - prompt.len()]
            };
            if let Some(token) = self.step(pos, token, pos + 1 >= prompt.len(), &mut caches) {
                reply.push(token);
            }
        }
        reply
    }

    /// Runs one position through the model. If `readout` is set (the last prompt position and
    /// every reply position), it also picks the next token: the highest score, the first one on a
    /// tie.
    fn step(&self, pos: usize, token: u32, readout: bool, caches: &mut [Cache]) -> Option<u32> {
        let mut x: Vec<_> = self
            .embed
            .row(token as usize)
            .iter()
            .enumerate()
            .map(|(i, &w)| w + self.positions[pos * WIDTH + i])
            .collect();
        for (l, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let qkv = l.qkv.apply(&l.ln1.apply(&x));
            cache.keys_new.extend_from_slice(&qkv[WIDTH..2 * WIDTH]);
            cache.values_new.extend_from_slice(&qkv[2 * WIDTH..]);
            let ctx = attention(&qkv[..WIDTH], cache);
            for (v, o) in x.iter_mut().zip(l.out.apply(&ctx)) {
                *v += o
            }
            let mut hidden = l.up.apply(&l.ln2.apply(&x));
            for a in &mut hidden {
                let v = *a;
                // GELU, in GPT-2's tanh form
                *a = 0.5 * v * one_plus_tanh(0.7978845608 * (v + 0.044715 * v * v * v))
            }
            for (v, o) in x.iter_mut().zip(l.down.apply(&hidden)) {
                *v += o
            }
        }
        if !readout {
            return None;
        }
        let scores = self.embed.times(&self.final_norm.apply(&x));
        let mut best = 0;
        for i in 1..scores.len() {
            if scores[i] > scores[best] {
                best = i
            }
        }
        Some(best as u32)
    }

    /// The work of one proof: positions `start..end` of a request whose reply is already known.
    ///
    /// `incoming` is the key/value cache of positions `0..start` (from the segment before), read
    /// in place. The function checks that the model really picks each reply token in this range,
    /// then hands the cache of positions `0..end`, for the next segment, to `out` piece by piece
    /// (the guest hashes it as it goes, so it's never copied into one big buffer).
    pub fn segment(
        &self,
        prompt: &[u32],
        reply: &[u32],
        start: usize,
        end: usize,
        incoming: &[u8],
        out: &mut impl FnMut(&[u8]),
    ) {
        assert!(!prompt.is_empty() && !reply.is_empty());
        assert!(prompt.len().checked_add(reply.len()).unwrap() <= CONTEXT);
        assert!(prompt.iter().chain(reply).all(|&id| (id as usize) < VOCAB));
        assert!(start < end && end <= prompt.len() + reply.len() - 1);
        assert_eq!(incoming.len(), start * LAYERS * WIDTH * 8);
        let mut reader = Reader(incoming);
        let mut caches: Vec<_> = (0..LAYERS)
            .map(|_| Cache {
                keys_old: reader.in_place(start * WIDTH),
                values_old: reader.in_place(start * WIDTH),
                ..Default::default()
            })
            .collect();
        for pos in start..end {
            let token = if pos < prompt.len() {
                prompt[pos]
            } else {
                reply[pos - prompt.len()]
            };
            if let Some(prediction) = self.step(pos, token, pos + 1 >= prompt.len(), &mut caches) {
                assert_eq!(
                    prediction,
                    reply[pos + 1 - prompt.len()],
                    "wrong greedy reply at position {pos}"
                );
            }
        }
        cache_bytes(&caches, out)
    }
}

/// The dot product used everywhere: `Σ a[i]·b[i]`, with every product and the sum kept exact,
/// then rounded once to f32 (round to nearest, ties to even).
///
/// Ordinary f32 code rounds after every addition, so its answer depends on the order. Rounding
/// once gives one well-defined answer and is a little more accurate; on the benchmark it picks
/// exactly the same 512 tokens as the reference for every prompt.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    #[cfg(not(target_os = "zkvm"))]
    {
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        f32::from_bits(zisk_definitions::dot_f32_reference(&bits(a), &bits(b)))
    }
    #[cfg(target_os = "zkvm")]
    {
        use ziskos::syscalls::{SyscallDotF32Params, syscall_dot_f32};
        // The precompile reads whole 8-byte words, so a vector that doesn't start on one is copied
        fn aligned(v: &[f32], copy: &mut Vec<u64>) -> *const f32 {
            if v.as_ptr().addr() % 8 == 0 {
                return v.as_ptr();
            }
            copy.extend(
                v.chunks(2)
                    .map(|p| u64::from(p[0].to_bits()) | u64::from(p[1].to_bits()) << 32),
            );
            copy.as_ptr().cast()
        }
        assert!(a.len() % 2 == 0);
        let (mut ca, mut cb) = (Vec::new(), Vec::new());
        let params = SyscallDotF32Params {
            x: aligned(a, &mut ca),
            y: aligned(b, &mut cb),
            n: a.len() as u64,
            flags: 0,
            block: 0,
            out: core::ptr::null_mut(),
        };
        unsafe { syscall_dot_f32(&params) }
    }
}

/// `e^x` for `x <= 0`, within one unit in the last place.
///
/// Softmax and GELU need thousands of these per position, and the usual float `exp` costs about
/// 1,200 steps in the guest because every float operation is emulated. This one uses only
/// whole-number maths, which the guest runs natively: `e^x = 2^k · 2^f`, with `2^f` from a short
/// fixed-point series and `2^k` placed straight into the float's exponent bits. The same code
/// runs natively, so both sides get exactly the same bits.
pub fn exp_neg(x: f32) -> f32 {
    // Fixed-point constants with 62 fraction bits: ln 2, log2(e) and 1/k! for k = 0..=11
    const LN2: u128 = 3196577161300663915;
    const LOG2E: u128 = 6653256548922161246;
    const INV_FACT: [u128; 12] = [
        4611686018427387904,
        4611686018427387904,
        2305843009213693952,
        768614336404564651,
        192153584101141163,
        38430716820228233,
        6405119470038039,
        915017067148291,
        114377133393536,
        12708570377060,
        1270857037706,
        115532457973,
    ];
    assert!(x <= 0.0);
    if x < -110.0 {
        return 0.0; // e^-110 is far below the smallest f32
    }
    // |x| as a whole number of 2^-40ths (anything smaller than that can't change the result)
    let bits = x.to_bits();
    let (exp, man) = (
        (bits >> 23) & 0xff,
        (bits & 0x7f_ffff) | if bits & 0x7f80_0000 != 0 { 1 << 23 } else { 0 },
    );
    let shift = exp as i32 - 150 + 40; // |x| = man · 2^(exp-150)
    let a = if shift >= 0 {
        u128::from(man) << shift
    } else {
        u128::from(man) >> -shift
    };
    // y = |x| · log2(e), also in 2^-40ths; then e^x = 2^-y = 2^k · 2^f with f in [0, 1)
    let y = (a * LOG2E) >> 62;
    let (whole, frac) = ((y >> 40) as i32, y & ((1 << 40) - 1));
    let (mut k, f) = if frac == 0 {
        (-whole, 0)
    } else {
        (-whole - 1, (1 << 40) - frac)
    };
    // 2^f = e^(f·ln 2), summed with Horner's rule in 62-bit fixed point; p is in [2^62, 2^63)
    let z = (f * LN2) >> 40;
    let mut p = INV_FACT[11];
    for c in INV_FACT[..11].iter().rev() {
        p = c + ((p * z) >> 62);
    }
    // Round p to the f32's 24 significant bits (fewer for a subnormal), to nearest, ties to even
    let mut drop = 39;
    if k < -126 {
        drop += (-126 - k) as u32; // subnormal: the exponent is pinned, the significand shrinks
        if drop >= 64 {
            return 0.0;
        }
    }
    let (mut m, rest, half) = (p >> drop, p & ((1 << drop) - 1), 1u128 << (drop - 1));
    if rest > half || (rest == half && m & 1 == 1) {
        m += 1;
    }
    if k < -126 {
        return f32::from_bits(m as u32); // a subnormal (rounding up into the normals still works)
    }
    if m == 1 << 24 {
        (m, k) = (1 << 23, k + 1);
    }
    f32::from_bits(((k + 127) as u32) << 23 | (m as u32 & 0x7f_ffff))
}

/// `1 + tanh(w)`, which is what GELU needs, within two units in the last place, written so
/// nothing cancels:
/// `2 / (1 + e^-2w)` for `w >= 0`, and `2t / (1 + t)` with `t = e^2w` for `w < 0`.
pub fn one_plus_tanh(w: f32) -> f32 {
    if w >= 0.0 {
        2.0 / (1.0 + exp_neg(-2.0 * w))
    } else {
        let t = exp_neg(2.0 * w);
        2.0 * t / (1.0 + t)
    }
}

/// What one segment proof reveals (104 bytes): which request, which positions, and fingerprints
/// of the cache it started from and the cache it hands on.
pub fn segment_public(
    request: [u8; 32],
    start: u32,
    end: u32,
    incoming: [u8; 32],
    outgoing: [u8; 32],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(104);
    out.extend(request);
    out.extend(start.to_le_bytes());
    out.extend(end.to_le_bytes());
    out.extend(incoming);
    out.extend(outgoing);
    out
}

/// The request, as bytes: model fingerprint, prompt and reply. Every segment proof commits to the
/// SHA-256 of this, so all of them are tied to the same model and the same tokens. Token IDs are
/// little-endian; the lengths keep prompt and reply apart.
pub fn claim(model_hash: &[u8; 32], prompt: &[u32], reply: &[u32]) -> Vec<u8> {
    let mut bytes = b"GPT2FP01/greedy".to_vec();
    bytes.extend(model_hash);
    for ids in [prompt, reply] {
        bytes.extend((ids.len() as u32).to_le_bytes());
        for id in ids {
            bytes.extend(id.to_le_bytes())
        }
    }
    bytes
}

#[cfg(not(target_os = "zkvm"))]
impl Model<'_> {
    /// Runs a whole request natively and keeps the full key/value history. Each segment's input
    /// is just the first part of this history (it only ever grows), so one native run feeds every
    /// proof.
    pub fn generate_with_cache(&self, prompt: &[u32], count: usize) -> (Vec<u32>, Vec<u8>) {
        assert!(!prompt.is_empty() && count > 0 && prompt.len() + count <= CONTEXT);
        assert!(prompt.iter().all(|&id| (id as usize) < VOCAB));
        let mut caches: Vec<Cache> = (0..LAYERS).map(|_| Cache::default()).collect();
        let mut reply = Vec::with_capacity(count);
        for pos in 0..prompt.len() + count - 1 {
            let token = prompt
                .get(pos)
                .copied()
                .unwrap_or_else(|| reply[pos - prompt.len()]);
            if let Some(next) = self.step(pos, token, pos + 1 >= prompt.len(), &mut caches) {
                reply.push(next);
            }
        }
        let mut history = vec![];
        cache_bytes(&caches, &mut |b| history.extend_from_slice(b));
        (reply, history)
    }
}

#[cfg(not(target_os = "zkvm"))]
pub mod segment_io;

#[cfg(test)]
mod tests {
    use super::*;

    /// Distance in units of the last place between two finite, non-negative f32s
    fn ulps(a: f32, b: f32) -> u32 {
        a.to_bits().abs_diff(b.to_bits())
    }

    #[test]
    fn exp_neg_is_within_one_ulp() {
        let (mut worst, mut exact, mut n) = (0, 0, 0);
        // Every 1,024th f32 from 0 down to -110, plus the edges
        let mut bits = 0x8000_0000u32;
        while f32::from_bits(bits) >= -110.0 {
            let x = f32::from_bits(bits);
            let want = (f64::from(x)).exp() as f32; // f64 is far more precise than f32 here
            let got = exp_neg(x);
            let d = ulps(got, want);
            worst = worst.max(d);
            exact += (d == 0) as u32;
            n += 1;
            bits += 1024;
        }
        eprintln!("exp_neg: {n} inputs, {exact} exact, worst {worst} ulp");
        assert!(worst <= 1);
        assert_eq!(exp_neg(0.0), 1.0);
        assert_eq!(exp_neg(-0.0), 1.0);
        assert_eq!(exp_neg(-200.0), 0.0);
    }

    #[test]
    fn one_plus_tanh_is_within_two_ulps() {
        let (mut worst, mut n) = (0, 0);
        for i in -2_000_000..=2_000_000 {
            let w = i as f32 * 1e-5; // -20 .. 20, the range GELU sees and beyond
            // 1 + tanh(w) = 2 / (1 + e^-2w), in f64 (no cancellation, unlike 1 + tanh in f64)
            let want = (2.0 / (1.0 + (-2.0 * f64::from(w)).exp())) as f32;
            worst = worst.max(ulps(one_plus_tanh(w), want));
            n += 1;
        }
        eprintln!("one_plus_tanh: {n} inputs, worst {worst} ulp");
        assert!(worst <= 2); // e^x's last-place error, then one rounded division
    }
}
