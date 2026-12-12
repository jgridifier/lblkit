//! Hot loops: stable log-sum-exp over dense rows, dense column blocks and CSR/CSC gathers,
//! plus a vectorisable exp. Each public kernel is compiled for several instruction sets
//! (`multiversion`) and dispatched at run time, so the wheel stays portable.

// Index loops over fixed-width lane arrays are deliberate: they are what LLVM vectorises.
#![allow(clippy::needless_range_loop, clippy::excessive_precision, clippy::too_many_arguments)]

use multiversion::multiversion;

pub const NEG: f64 = f64::NEG_INFINITY;
const L: usize = 8;

const LOG2E: f64 = std::f64::consts::LOG2_E;
// fdlibm split of ln 2: LN2_HI has 32 significant bits, so k * LN2_HI is exact for |k| < 2^20.
const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
const SHIFT: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52: adding it rounds to an integer
const C2: f64 = 1.0 / 2.0;
const C3: f64 = 1.0 / 6.0;
const C4: f64 = 1.0 / 24.0;
const C5: f64 = 1.0 / 120.0;
const C6: f64 = 1.0 / 720.0;
const C7: f64 = 1.0 / 5040.0;
const C8: f64 = 1.0 / 40320.0;
const C9: f64 = 1.0 / 362880.0;
const C10: f64 = 1.0 / 3628800.0;
const C11: f64 = 1.0 / 39916800.0;
const C12: f64 = 1.0 / 479001600.0;
const C13: f64 = 1.0 / 6227020800.0;

/// exp(x) for x <= 709, branch-free so loops over it vectorise. Values below -708 (including
/// -inf) return 0 instead of a subnormal: in a max-shifted log-sum-exp the largest term is 1,
/// so a term below 1e-307 cannot change the sum. Accuracy: a couple of ulp (degree-13 Taylor
/// polynomial on |r| <= ln2/2, truncation error < 1e-17 relative). `FMA` picks fused
/// multiply-add for the polynomial (only where the target has it; otherwise mul + add).
#[inline(always)]
pub fn exp_fast_t<const FMA: bool>(x: f64) -> f64 {
    #[inline(always)]
    fn ma<const FMA: bool>(a: f64, b: f64, c: f64) -> f64 {
        if FMA {
            a.mul_add(b, c)
        } else {
            a * b + c
        }
    }
    let xc = if x < -708.0 { -708.0 } else { x };
    let k = xc * LOG2E + SHIFT;
    let kf = k - SHIFT;
    let r = (xc - kf * LN2_HI) - kf * LN2_LO;
    let mut p = C13;
    p = ma::<FMA>(p, r, C12);
    p = ma::<FMA>(p, r, C11);
    p = ma::<FMA>(p, r, C10);
    p = ma::<FMA>(p, r, C9);
    p = ma::<FMA>(p, r, C8);
    p = ma::<FMA>(p, r, C7);
    p = ma::<FMA>(p, r, C6);
    p = ma::<FMA>(p, r, C5);
    p = ma::<FMA>(p, r, C4);
    p = ma::<FMA>(p, r, C3);
    p = ma::<FMA>(p, r, C2);
    p = ma::<FMA>(p, r, 1.0);
    p = ma::<FMA>(p, r, 1.0);
    let n = (k.to_bits() as i64).wrapping_sub(SHIFT.to_bits() as i64);
    let scale = f64::from_bits(((n + 1023) as u64) << 52);
    let v = p * scale;
    if x < -708.0 {
        0.0
    } else {
        v
    }
}

/// exp_fast without FMA (portable reference).
#[inline(always)]
pub fn exp_fast(x: f64) -> f64 {
    exp_fast_t::<false>(x)
}

#[inline(always)]
fn finish(mx: f64, s: f64) -> f64 {
    mx + s.ln()
}

/// LSE_j (w_j - c_j * inv); -inf when the max is not finite (all -inf, i.e. no allowed pair).
#[multiversion(targets = "simd")]
pub fn lse_affine(w: &[f64], c: &[f64], inv: f64) -> f64 {
    const FMA: bool = multiversion::target::target_cfg_f!(target_feature = "fma");
    let len = c.len();
    let w = &w[..len];
    let mut mxl = [NEG; L];
    let wc = w.chunks_exact(L);
    let cc = c.chunks_exact(L);
    let (wr, cr) = (wc.remainder(), cc.remainder());
    for (wb, cb) in wc.zip(cc) {
        for l in 0..L {
            let v = wb[l] - cb[l] * inv;
            mxl[l] = if v > mxl[l] { v } else { mxl[l] };
        }
    }
    let mut mx = NEG;
    for l in 0..L {
        if mxl[l] > mx {
            mx = mxl[l];
        }
    }
    for (wv, cv) in wr.iter().zip(cr) {
        let v = wv - cv * inv;
        if v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return NEG;
    }
    let mut acc = [0.0f64; L];
    for (wb, cb) in w.chunks_exact(L).zip(c.chunks_exact(L)) {
        for l in 0..L {
            acc[l] += exp_fast_t::<FMA>((wb[l] - cb[l] * inv) - mx);
        }
    }
    let mut s = 0.0;
    for l in 0..L {
        s += acc[l];
    }
    for (wv, cv) in wr.iter().zip(cr) {
        s += exp_fast_t::<FMA>((wv - cv * inv) - mx);
    }
    finish(mx, s)
}

/// LSE_p (w[idx_p] - c_p * inv) over one CSR (or CSC) segment. Caller guarantees idx < w.len().
#[multiversion(targets = "simd")]
pub fn lse_gather(w: &[f64], idx: &[u32], c: &[f64], inv: f64) -> f64 {
    const FMA: bool = multiversion::target::target_cfg_f!(target_feature = "fma");
    let len = c.len();
    let idx = &idx[..len];
    let mut mxl = [NEG; L];
    let ic = idx.chunks_exact(L);
    let cc = c.chunks_exact(L);
    let (ir, cr) = (ic.remainder(), cc.remainder());
    for (ib, cb) in ic.zip(cc) {
        for l in 0..L {
            let v = unsafe { *w.get_unchecked(ib[l] as usize) } - cb[l] * inv;
            mxl[l] = if v > mxl[l] { v } else { mxl[l] };
        }
    }
    let mut mx = NEG;
    for l in 0..L {
        if mxl[l] > mx {
            mx = mxl[l];
        }
    }
    for (iv, cv) in ir.iter().zip(cr) {
        let v = unsafe { *w.get_unchecked(*iv as usize) } - cv * inv;
        if v > mx {
            mx = v;
        }
    }
    if !mx.is_finite() {
        return NEG;
    }
    let mut acc = [0.0f64; L];
    for (ib, cb) in idx.chunks_exact(L).zip(c.chunks_exact(L)) {
        for l in 0..L {
            let v = unsafe { *w.get_unchecked(ib[l] as usize) } - cb[l] * inv;
            acc[l] += exp_fast_t::<FMA>(v - mx);
        }
    }
    let mut s = 0.0;
    for l in 0..L {
        s += acc[l];
    }
    for (iv, cv) in ir.iter().zip(cr) {
        let v = unsafe { *w.get_unchecked(*iv as usize) } - cv * inv;
        s += exp_fast_t::<FMA>(v - mx);
    }
    finish(mx, s)
}

/// Plain LSE of a vector (used for the scalar total-mass step).
#[multiversion(targets = "simd")]
pub fn lse_plain(v: &[f64]) -> f64 {
    const FMA: bool = multiversion::target::target_cfg_f!(target_feature = "fma");
    let mut mxl = [NEG; L];
    let vc = v.chunks_exact(L);
    let vr = vc.remainder();
    for vb in vc {
        for l in 0..L {
            mxl[l] = if vb[l] > mxl[l] { vb[l] } else { mxl[l] };
        }
    }
    let mut mx = NEG;
    for l in 0..L {
        if mxl[l] > mx {
            mx = mxl[l];
        }
    }
    for &x in vr {
        if x > mx {
            mx = x;
        }
    }
    if !mx.is_finite() {
        return NEG;
    }
    let mut acc = [0.0f64; L];
    for vb in v.chunks_exact(L) {
        for l in 0..L {
            acc[l] += exp_fast_t::<FMA>(vb[l] - mx);
        }
    }
    let mut s = 0.0;
    for l in 0..L {
        s += acc[l];
    }
    for &x in vr {
        s += exp_fast_t::<FMA>(x - mx);
    }
    finish(mx, s)
}

/// Column LSE for a block of columns [j0, j0 + out.len()) of a row-major (n, m) matrix, without
/// a transposed copy: out_j = LSE_i (w_i - c_ij * inv). Two streaming passes (max, then sum).
#[multiversion(targets = "simd")]
pub fn lse_cols_block(c: &[f64], n: usize, m: usize, j0: usize, w: &[f64], inv: f64, mx: &mut [f64], out: &mut [f64]) {
    const FMA: bool = multiversion::target::target_cfg_f!(target_feature = "fma");
    let wd = out.len();
    let mx = &mut mx[..wd];
    for v in mx.iter_mut() {
        *v = NEG;
    }
    for i in 0..n {
        let row = &c[i * m + j0..i * m + j0 + wd];
        let wi = w[i];
        for (mv, cv) in mx.iter_mut().zip(row) {
            let v = wi - cv * inv;
            *mv = if v > *mv { v } else { *mv };
        }
    }
    for v in out.iter_mut() {
        *v = 0.0;
    }
    for i in 0..n {
        let row = &c[i * m + j0..i * m + j0 + wd];
        let wi = w[i];
        for ((o, mv), cv) in out.iter_mut().zip(mx.iter()).zip(row) {
            let sh = if mv.is_finite() { *mv } else { 0.0 };
            *o += exp_fast_t::<FMA>((wi - cv * inv) - sh);
        }
    }
    for (o, mv) in out.iter_mut().zip(mx.iter()) {
        *o = if mv.is_finite() { finish(*mv, *o) } else { NEG };
    }
}

/// OR-reduce "any value above t" over a slice (vectorises; used to skip top-k blocks).
#[multiversion(targets = "simd")]
pub fn any_above(v: &[f32], t: f32) -> bool {
    let mut acc = 0u32;
    for &x in v {
        acc |= (x > t) as u32;
    }
    acc != 0
}
