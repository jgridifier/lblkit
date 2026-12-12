//! lblkit_ot_rs: Rust kernels for `lblkit.ot`.
//!
//! Same math, update order and stopping rule as the NumPy reference in `lblkit/ot/core.py`:
//!
//! * Sinkhorn (balanced / unbalanced), log domain, potentials f = eps log u, g = eps log v:
//!   f_i <- lam_a eps (log a_i - LSE_j((g_j - C_ij)/eps)), then g_j likewise with the new f;
//!   stop when max(|df|, |dg|)/eps < tol. lam = tau/(tau+eps), 1 for tau = inf.
//! * Partial OT, Dykstra with vector corrections in logs (rows, then columns, then total mass);
//!   stop when max(|d log u|, |d log v|, |d log c|) < tol.
//! * A row or column with no allowed pair has LSE = -inf and keeps potential 0.
//!
//! Plan: T_ij = exp(log_c + (f_i + g_j - C_ij)/eps).
//!
//! All compute runs with the GIL released; parallel over rows / columns with rayon.

use std::borrow::Cow;

use numpy::{AllowTypeChange, IntoPyArray, PyArray1, PyArrayLike1, PyArrayLike2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

pub mod kernels;
use kernels::{any_above, lse_affine, lse_cols_block, lse_gather, lse_plain, NEG};

type F64Arr<'py> = Bound<'py, PyArray1<f64>>;
type I64Arr<'py> = Bound<'py, PyArray1<i64>>;

// ------------------------------------------------------------------------------------------ utils

fn lam(tau: f64, eps: f64) -> f64 {
    if tau.is_finite() {
        tau / (tau + eps)
    } else {
        1.0
    }
}

#[inline]
fn scaling(lam: f64, eps: f64, log_m: f64, lse: f64) -> f64 {
    if lse.is_finite() {
        lam * eps * (log_m - lse)
    } else {
        0.0
    }
}

fn max_abs_diff(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).fold(0.0f64, |acc, (p, q)| {
        let d = (p - q).abs();
        if d > acc || d.is_nan() {
            d
        } else {
            acc
        }
    })
}

fn vec1<'a, T: numpy::Element + Copy>(a: &'a numpy::PyReadonlyArray1<'_, T>) -> Cow<'a, [T]> {
    match a.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(a.as_array().iter().copied().collect()),
    }
}

fn vec2<'a, T: numpy::Element + Copy>(a: &'a numpy::PyReadonlyArray2<'_, T>) -> Cow<'a, [T]> {
    match a.as_slice() {
        Ok(s) => Cow::Borrowed(s),
        Err(_) => Cow::Owned(a.as_array().iter().copied().collect()),
    }
}

fn check_eps(eps: f64) -> PyResult<()> {
    if !(eps > 0.0 && eps.is_finite()) {
        return Err(PyValueError::new_err("eps must be a positive finite number"));
    }
    Ok(())
}

/// Rows of work per rayon task so each task handles at least ~16k entries.
fn min_len(per_item: usize) -> usize {
    (16_384 / per_item.max(1)).max(1)
}

// ------------------------------------------------------------------------------------------ problems

/// Something we can take row- and column-wise LSE of: out_i = LSE_j(w_j - C_ij inv) and
/// out_j = LSE_i(w_i - C_ij inv).
trait Lse: Sync {
    fn n(&self) -> usize;
    fn m(&self) -> usize;
    fn rows(&self, w: &[f64], inv: f64, out: &mut [f64]);
    fn cols(&self, w: &[f64], inv: f64, out: &mut [f64]);
}

enum ColMode {
    Transpose(Vec<f64>),
    Blocked,
}

struct Dense<'a> {
    c: &'a [f64],
    n: usize,
    m: usize,
    col: ColMode,
}

const COL_BLOCK: usize = 128;

fn transpose(c: &[f64], n: usize, m: usize) -> Vec<f64> {
    let mut ct = vec![0.0f64; n * m];
    if n == 0 || m == 0 {
        return ct;
    }
    const BJ: usize = 32;
    ct.par_chunks_mut(n * BJ).enumerate().for_each(|(jb, dst)| {
        let j0 = jb * BJ;
        let wd = dst.len() / n;
        const BI: usize = 256;
        let mut i0 = 0;
        while i0 < n {
            let i1 = (i0 + BI).min(n);
            for jj in 0..wd {
                let drow = &mut dst[jj * n..(jj + 1) * n];
                for i in i0..i1 {
                    drow[i] = c[i * m + j0 + jj];
                }
            }
            i0 = i1;
        }
    });
    ct
}

impl<'a> Dense<'a> {
    fn new(c: &'a [f64], n: usize, m: usize, mode: &str) -> PyResult<Self> {
        // auto: below ~1M entries the matrix sits in cache and column blocks win; above, a
        // transposed copy (2x memory) makes the column sweep contiguous (measured ~30% faster
        // per iteration at n = m = 4000 on 4 cores).
        let mode = if mode == "auto" { if n * m < 1_000_000 { "blocked" } else { "transpose" } } else { mode };
        let col = match mode {
            "transpose" => ColMode::Transpose(transpose(c, n, m)),
            "blocked" => ColMode::Blocked,
            _ => return Err(PyValueError::new_err("col_mode must be 'auto', 'transpose' or 'blocked'")),
        };
        Ok(Dense { c, n, m, col })
    }
}

fn dense_rows(c: &[f64], n: usize, m: usize, w: &[f64], inv: f64, out: &mut [f64]) {
    debug_assert_eq!(out.len(), n);
    out.par_iter_mut()
        .enumerate()
        .with_min_len(min_len(m))
        .for_each(|(i, o)| *o = lse_affine(w, &c[i * m..(i + 1) * m], inv));
}

impl Lse for Dense<'_> {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        self.m
    }
    fn rows(&self, w: &[f64], inv: f64, out: &mut [f64]) {
        dense_rows(self.c, self.n, self.m, w, inv, out)
    }
    fn cols(&self, w: &[f64], inv: f64, out: &mut [f64]) {
        match &self.col {
            ColMode::Transpose(ct) => dense_rows(ct, self.m, self.n, w, inv, out),
            ColMode::Blocked => {
                let (c, n, m) = (self.c, self.n, self.m);
                out.par_chunks_mut(COL_BLOCK).enumerate().for_each_init(
                    || vec![0.0f64; COL_BLOCK],
                    |mx, (jb, o)| lse_cols_block(c, n, m, jb * COL_BLOCK, w, inv, mx, o),
                );
            }
        }
    }
}

/// Kept pairs in CSR (rows) and the same pairs in CSC (columns, rows ascending within a column).
struct Sparse<'a> {
    n: usize,
    m: usize,
    indptr: Vec<usize>,
    idx: Vec<u32>,
    cost: &'a [f64],
    colptr: Vec<usize>,
    rows_c: Vec<u32>,
    cost_c: Vec<f64>,
}

fn csr_checked(indptr: &[i64], indices: &[i64], nnz_cost: usize, n: usize, m: usize) -> PyResult<(Vec<usize>, Vec<u32>)> {
    if indptr.len() != n + 1 {
        return Err(PyValueError::new_err(format!("indptr has length {}, expected len(a) + 1 = {}", indptr.len(), n + 1)));
    }
    if indices.len() != nnz_cost {
        return Err(PyValueError::new_err("indices and cost must have the same length"));
    }
    if indptr[0] != 0 || indptr[n] as usize != indices.len() || indptr.windows(2).any(|w| w[1] < w[0]) {
        return Err(PyValueError::new_err("indptr must start at 0, be non-decreasing and end at nnz"));
    }
    if m > u32::MAX as usize || n > u32::MAX as usize {
        return Err(PyValueError::new_err("too many rows or columns (limit 2^32 - 1)"));
    }
    if indices.iter().any(|&j| j < 0 || j as usize >= m) {
        return Err(PyValueError::new_err("indices must lie in [0, len(b))"));
    }
    let ip: Vec<usize> = indptr.iter().map(|&x| x as usize).collect();
    let idx: Vec<u32> = indices.iter().map(|&j| j as u32).collect();
    Ok((ip, idx))
}

impl<'a> Sparse<'a> {
    fn new(indptr: Vec<usize>, idx: Vec<u32>, cost: &'a [f64], n: usize, m: usize) -> Self {
        let nnz = idx.len();
        let mut colptr = vec![0usize; m + 1];
        for &j in &idx {
            colptr[j as usize + 1] += 1;
        }
        for j in 0..m {
            colptr[j + 1] += colptr[j];
        }
        let mut next = colptr.clone();
        let mut rows_c = vec![0u32; nnz];
        let mut cost_c = vec![0.0f64; nnz];
        for i in 0..n {
            for p in indptr[i]..indptr[i + 1] {
                let j = idx[p] as usize;
                let q = next[j];
                next[j] += 1;
                rows_c[q] = i as u32;
                cost_c[q] = cost[p];
            }
        }
        Sparse { n, m, indptr, idx, cost, colptr, rows_c, cost_c }
    }
}

impl Lse for Sparse<'_> {
    fn n(&self) -> usize {
        self.n
    }
    fn m(&self) -> usize {
        self.m
    }
    fn rows(&self, w: &[f64], inv: f64, out: &mut [f64]) {
        let (ip, idx, cost) = (&self.indptr, &self.idx, self.cost);
        let avg = idx.len() / self.n.max(1) + 1;
        out.par_iter_mut().enumerate().with_min_len(min_len(avg)).for_each(|(i, o)| {
            let (s, e) = (ip[i], ip[i + 1]);
            *o = lse_gather(w, &idx[s..e], &cost[s..e], inv);
        });
    }
    fn cols(&self, w: &[f64], inv: f64, out: &mut [f64]) {
        let (cp, rows, cost) = (&self.colptr, &self.rows_c, &self.cost_c);
        let avg = rows.len() / self.m.max(1) + 1;
        out.par_iter_mut().enumerate().with_min_len(min_len(avg)).for_each(|(j, o)| {
            let (s, e) = (cp[j], cp[j + 1]);
            *o = lse_gather(w, &rows[s..e], &cost[s..e], inv);
        });
    }
}

// ------------------------------------------------------------------------------------------ solvers

struct SinkOut {
    f: Vec<f64>,
    g: Vec<f64>,
    iters: usize,
    converged: bool,
}

#[allow(clippy::too_many_arguments)]
fn sinkhorn<P: Lse>(p: &P, a: &[f64], b: &[f64], eps: f64, tau_a: f64, tau_b: f64, max_iter: usize, tol: f64,
                    f0: Option<Vec<f64>>, g0: Option<Vec<f64>>) -> SinkOut {
    let (n, m) = (p.n(), p.m());
    let inv = 1.0 / eps;
    let la: Vec<f64> = a.iter().map(|x| x.ln()).collect();
    let lb: Vec<f64> = b.iter().map(|x| x.ln()).collect();
    let (lam_a, lam_b) = (lam(tau_a, eps), lam(tau_b, eps));
    let mut f = f0.unwrap_or_else(|| vec![0.0; n]);
    let mut g = g0.unwrap_or_else(|| vec![0.0; m]);
    let mut f_new = vec![0.0; n];
    let mut g_new = vec![0.0; m];
    let mut wg = vec![0.0; m];
    let mut wf = vec![0.0; n];
    let (mut iters, mut converged) = (0usize, false);
    for it in 1..=max_iter {
        iters = it;
        for (w, x) in wg.iter_mut().zip(&g) {
            *w = x * inv;
        }
        p.rows(&wg, inv, &mut f_new);
        for (fi, l) in f_new.iter_mut().zip(&la) {
            *fi = scaling(lam_a, eps, *l, *fi);
        }
        for (w, x) in wf.iter_mut().zip(&f_new) {
            *w = x * inv;
        }
        p.cols(&wf, inv, &mut g_new);
        for (gj, l) in g_new.iter_mut().zip(&lb) {
            *gj = scaling(lam_b, eps, *l, *gj);
        }
        let err = max_abs_diff(&f_new, &f).max(max_abs_diff(&g_new, &g)) / eps;
        std::mem::swap(&mut f, &mut f_new);
        std::mem::swap(&mut g, &mut g_new);
        if err < tol {
            converged = true;
            break;
        }
    }
    SinkOut { f, g, iters, converged }
}

struct PartialOut {
    f: Vec<f64>,
    g: Vec<f64>,
    log_c: f64,
    iters: usize,
    converged: bool,
}

/// Dykstra iterations. The row LSE computed for the total-mass step (with the updated log v) is
/// exactly the row LSE the next iteration's row step needs (log v does not change in between),
/// so it is cached: two LSE sweeps per iteration instead of the reference's three, same values.
#[allow(clippy::too_many_arguments)]
fn partial<P: Lse>(p: &P, a: &[f64], b: &[f64], mass: f64, eps: f64, max_iter: usize, tol: f64, guard_init: bool) -> PartialOut {
    let (n, m) = (p.n(), p.m());
    let inv = 1.0 / eps;
    let la: Vec<f64> = a.iter().map(|x| x.ln()).collect();
    let lb: Vec<f64> = b.iter().map(|x| x.ln()).collect();
    let lmass = mass.ln();
    let mut lu = vec![0.0; n];
    let mut lv = vec![0.0; m];
    let mut rowlse = vec![0.0; n];
    let mut collse = vec![0.0; m];
    let mut tmp = vec![0.0; n];
    p.rows(&lv, inv, &mut rowlse);
    for i in 0..n {
        tmp[i] = rowlse[i] + lu[i];
    }
    let mut lc = if !guard_init || rowlse.iter().any(|x| x.is_finite()) { lmass - lse_plain(&tmp) } else { 0.0 };
    let mut q1 = vec![0.0; n];
    let mut q2 = vec![0.0; m];
    let mut q3 = 0.0f64;
    let mut lu0 = vec![0.0; n];
    let mut lv0 = vec![0.0; m];
    let (mut iters, mut converged) = (0usize, false);
    for it in 1..=max_iter {
        iters = it;
        lu0.copy_from_slice(&lu);
        lv0.copy_from_slice(&lv);
        let lc0 = lc;
        // rows: T 1 <= a
        for i in 0..n {
            lu[i] += q1[i];
            let r = lc + lu[i] + rowlse[i];
            let s = if r.is_finite() { (la[i] - r).min(0.0) } else { 0.0 };
            lu[i] += s;
            q1[i] = -s;
        }
        // columns: T^T 1 <= b
        for j in 0..m {
            lv[j] += q2[j];
        }
        p.cols(&lu, inv, &mut collse);
        for j in 0..m {
            let cs = lc + lv[j] + collse[j];
            let t = if cs.is_finite() { (lb[j] - cs).min(0.0) } else { 0.0 };
            lv[j] += t;
            q2[j] = -t;
        }
        // total mass
        lc += q3;
        p.rows(&lv, inv, &mut rowlse);
        for i in 0..n {
            tmp[i] = lu[i] + rowlse[i];
        }
        let tot = lc + lse_plain(&tmp);
        let sc = lmass - tot;
        lc += sc;
        q3 = -sc;
        let err = max_abs_diff(&lu, &lu0).max(max_abs_diff(&lv, &lv0)).max((lc - lc0).abs());
        if err < tol {
            converged = true;
            break;
        }
    }
    let f = lu.iter().map(|x| eps * x).collect();
    let g = lv.iter().map(|x| eps * x).collect();
    PartialOut { f, g, log_c: lc, iters, converged }
}

// ------------------------------------------------------------------------------------------ top-k

/// Fixed-size min-heap keeping the k largest (value, index) pairs.
struct TopK {
    k: usize,
    v: Vec<f32>,
    i: Vec<u32>,
}

impl TopK {
    fn new(k: usize) -> Self {
        TopK { k, v: Vec::with_capacity(k), i: Vec::with_capacity(k) }
    }
    #[inline]
    fn sift_down(&mut self, mut p: usize) {
        let n = self.v.len();
        loop {
            let l = 2 * p + 1;
            if l >= n {
                break;
            }
            let r = l + 1;
            let c = if r < n && self.v[r] < self.v[l] { r } else { l };
            if self.v[c] < self.v[p] {
                self.v.swap(c, p);
                self.i.swap(c, p);
                p = c;
            } else {
                break;
            }
        }
    }
    #[inline]
    fn sift_up(&mut self, mut p: usize) {
        while p > 0 {
            let q = (p - 1) / 2;
            if self.v[p] < self.v[q] {
                self.v.swap(p, q);
                self.i.swap(p, q);
                p = q;
            } else {
                break;
            }
        }
    }
    #[inline]
    fn offer(&mut self, val: f32, idx: u32) {
        if self.v.len() < self.k {
            self.v.push(val);
            self.i.push(idx);
            let p = self.v.len() - 1;
            self.sift_up(p);
        } else if val > self.v[0] {
            self.v[0] = val;
            self.i[0] = idx;
            self.sift_down(0);
        }
    }
    fn push_block(&mut self, s: &[f32], base: u32) {
        let mut j = 0usize;
        // fill phase
        while self.v.len() < self.k && j < s.len() {
            self.offer(s[j], base + j as u32);
            j += 1;
        }
        const CH: usize = 32;
        while j < s.len() {
            let e = (j + CH).min(s.len());
            let t = self.v[0];
            if any_above(&s[j..e], t) {
                for q in j..e {
                    if s[q] > self.v[0] {
                        self.offer(s[q], base + q as u32);
                    }
                }
            }
            j = e;
        }
    }
    fn write(&self, ind: &mut [i64], val: &mut [f64]) {
        let mut pairs: Vec<(u32, f32)> = self.i.iter().copied().zip(self.v.iter().copied()).collect();
        pairs.sort_unstable_by_key(|p| p.0);
        for (q, (ii, vv)) in pairs.into_iter().enumerate() {
            ind[q] = ii as i64;
            val[q] = vv as f64;
        }
    }
}

fn topk_core(x: &[f32], n: usize, y: &[f32], m: usize, d: usize, k: usize) -> (Vec<i64>, Vec<f64>) {
    let k = k.min(m);
    let mut ind = vec![0i64; n * k];
    let mut val = vec![0.0f64; n * k];
    if k == 0 || n == 0 {
        return (ind, val);
    }
    const BR: usize = 256;
    const BC: usize = 1024;
    ind.par_chunks_mut(BR * k).zip(val.par_chunks_mut(BR * k)).enumerate().for_each(|(bi, (ic, vc))| {
        let r0 = bi * BR;
        let br = ic.len() / k;
        let mut s = vec![0.0f32; br * BC];
        let mut heaps: Vec<TopK> = (0..br).map(|_| TopK::new(k)).collect();
        let mut c0 = 0usize;
        while c0 < m {
            let bc = BC.min(m - c0);
            if d == 0 {
                s[..br * bc].iter_mut().for_each(|v| *v = 0.0);
            } else {
                // S (br x bc) = X[r0..r0+br] (br x d) * Y[c0..c0+bc]^T (d x bc)
                unsafe {
                    matrixmultiply::sgemm(
                        br, d, bc, 1.0,
                        x.as_ptr().add(r0 * d), d as isize, 1,
                        y.as_ptr().add(c0 * d), 1, d as isize,
                        0.0, s.as_mut_ptr(), bc as isize, 1,
                    );
                }
            }
            for (r, h) in heaps.iter_mut().enumerate() {
                h.push_block(&s[r * bc..(r + 1) * bc], c0 as u32);
            }
            c0 += bc;
        }
        for (r, h) in heaps.iter().enumerate() {
            h.write(&mut ic[r * k..(r + 1) * k], &mut vc[r * k..(r + 1) * k]);
        }
    });
    (ind, val)
}

// ------------------------------------------------------------------------------------------ python

/// Log-domain (un)balanced Sinkhorn on a dense cost (+inf = forbidden pair).
/// Returns (f, g, iters, converged).
#[pyfunction]
#[pyo3(signature = (c, a, b, eps, tau_a=f64::INFINITY, tau_b=f64::INFINITY, max_iter=2000, tol=1e-6, f0=None, g0=None, col_mode="auto"))]
#[allow(clippy::too_many_arguments)]
fn sinkhorn_log_dense<'py>(
    py: Python<'py>,
    c: PyArrayLike2<'py, f64, AllowTypeChange>,
    a: PyArrayLike1<'py, f64, AllowTypeChange>,
    b: PyArrayLike1<'py, f64, AllowTypeChange>,
    eps: f64,
    tau_a: f64,
    tau_b: f64,
    max_iter: usize,
    tol: f64,
    f0: Option<PyArrayLike1<'py, f64, AllowTypeChange>>,
    g0: Option<PyArrayLike1<'py, f64, AllowTypeChange>>,
    col_mode: &str,
) -> PyResult<(F64Arr<'py>, F64Arr<'py>, usize, bool)> {
    check_eps(eps)?;
    let (n, m) = (c.shape()[0], c.shape()[1]);
    if a.len() != n || b.len() != m {
        return Err(PyValueError::new_err("C must have shape (len(a), len(b))"));
    }
    let f0 = f0.map(|x| vec1(&x).into_owned());
    let g0 = g0.map(|x| vec1(&x).into_owned());
    if f0.as_ref().is_some_and(|v| v.len() != n) || g0.as_ref().is_some_and(|v| v.len() != m) {
        return Err(PyValueError::new_err("f0 / g0 have the wrong length"));
    }
    let (cs, av, bv) = (vec2(&c), vec1(&a), vec1(&b));
    let mode = col_mode.to_string();
    let out = py.detach(|| -> PyResult<SinkOut> {
        let p = Dense::new(&cs, n, m, &mode)?;
        Ok(sinkhorn(&p, &av, &bv, eps, tau_a, tau_b, max_iter, tol, f0, g0))
    })?;
    Ok((out.f.into_pyarray(py), out.g.into_pyarray(py), out.iters, out.converged))
}

/// Entropic partial OT (Dykstra, log domain) on a dense cost. Returns (f, g, log_c, iters, converged)
/// with f = eps log u, g = eps log v; plan T = exp(log_c + (f_i + g_j - C_ij)/eps).
#[pyfunction]
#[pyo3(signature = (c, a, b, mass, eps, max_iter=2000, tol=1e-6, col_mode="auto"))]
#[allow(clippy::too_many_arguments)]
fn partial_log_dense<'py>(
    py: Python<'py>,
    c: PyArrayLike2<'py, f64, AllowTypeChange>,
    a: PyArrayLike1<'py, f64, AllowTypeChange>,
    b: PyArrayLike1<'py, f64, AllowTypeChange>,
    mass: f64,
    eps: f64,
    max_iter: usize,
    tol: f64,
    col_mode: &str,
) -> PyResult<(F64Arr<'py>, F64Arr<'py>, f64, usize, bool)> {
    check_eps(eps)?;
    let (n, m) = (c.shape()[0], c.shape()[1]);
    if a.len() != n || b.len() != m {
        return Err(PyValueError::new_err("C must have shape (len(a), len(b))"));
    }
    let (cs, av, bv) = (vec2(&c), vec1(&a), vec1(&b));
    let (sa, sb): (f64, f64) = (av.iter().sum(), bv.iter().sum());
    if !(0.0 < mass && mass <= sa.min(sb) + 1e-12) {
        return Err(PyValueError::new_err("mass must be in (0, min(sum a, sum b)]"));
    }
    let mode = col_mode.to_string();
    let out = py.detach(|| -> PyResult<PartialOut> {
        let p = Dense::new(&cs, n, m, &mode)?;
        Ok(partial(&p, &av, &bv, mass, eps, max_iter, tol, true))
    })?;
    Ok((out.f.into_pyarray(py), out.g.into_pyarray(py), out.log_c, out.iters, out.converged))
}

/// Log-domain (un)balanced Sinkhorn on a CSR set of kept pairs (others forbidden).
/// Returns (f, g, iters, converged).
#[pyfunction]
#[pyo3(signature = (indptr, indices, cost, a, b, eps, tau_a=f64::INFINITY, tau_b=f64::INFINITY, max_iter=2000, tol=1e-6, f0=None, g0=None))]
#[allow(clippy::too_many_arguments)]
fn sinkhorn_log_sparse<'py>(
    py: Python<'py>,
    indptr: PyArrayLike1<'py, i64, AllowTypeChange>,
    indices: PyArrayLike1<'py, i64, AllowTypeChange>,
    cost: PyArrayLike1<'py, f64, AllowTypeChange>,
    a: PyArrayLike1<'py, f64, AllowTypeChange>,
    b: PyArrayLike1<'py, f64, AllowTypeChange>,
    eps: f64,
    tau_a: f64,
    tau_b: f64,
    max_iter: usize,
    tol: f64,
    f0: Option<PyArrayLike1<'py, f64, AllowTypeChange>>,
    g0: Option<PyArrayLike1<'py, f64, AllowTypeChange>>,
) -> PyResult<(F64Arr<'py>, F64Arr<'py>, usize, bool)> {
    check_eps(eps)?;
    let (n, m) = (a.len(), b.len());
    let f0 = f0.map(|x| vec1(&x).into_owned());
    let g0 = g0.map(|x| vec1(&x).into_owned());
    if f0.as_ref().is_some_and(|v| v.len() != n) || g0.as_ref().is_some_and(|v| v.len() != m) {
        return Err(PyValueError::new_err("f0 / g0 have the wrong length"));
    }
    let (ip, ix, cs, av, bv) = (vec1(&indptr), vec1(&indices), vec1(&cost), vec1(&a), vec1(&b));
    let (ipu, idx) = csr_checked(&ip, &ix, cs.len(), n, m)?;
    let out = py.detach(|| {
        let p = Sparse::new(ipu, idx, &cs, n, m);
        sinkhorn(&p, &av, &bv, eps, tau_a, tau_b, max_iter, tol, f0, g0)
    });
    Ok((out.f.into_pyarray(py), out.g.into_pyarray(py), out.iters, out.converged))
}

/// Entropic partial OT on a CSR set of kept pairs. Returns (f, g, log_c, iters, converged).
#[pyfunction]
#[pyo3(signature = (indptr, indices, cost, a, b, mass, eps, max_iter=2000, tol=1e-6))]
#[allow(clippy::too_many_arguments)]
fn partial_log_sparse<'py>(
    py: Python<'py>,
    indptr: PyArrayLike1<'py, i64, AllowTypeChange>,
    indices: PyArrayLike1<'py, i64, AllowTypeChange>,
    cost: PyArrayLike1<'py, f64, AllowTypeChange>,
    a: PyArrayLike1<'py, f64, AllowTypeChange>,
    b: PyArrayLike1<'py, f64, AllowTypeChange>,
    mass: f64,
    eps: f64,
    max_iter: usize,
    tol: f64,
) -> PyResult<(F64Arr<'py>, F64Arr<'py>, f64, usize, bool)> {
    check_eps(eps)?;
    let (n, m) = (a.len(), b.len());
    let (ip, ix, cs, av, bv) = (vec1(&indptr), vec1(&indices), vec1(&cost), vec1(&a), vec1(&b));
    let (ipu, idx) = csr_checked(&ip, &ix, cs.len(), n, m)?;
    let out = py.detach(|| {
        let p = Sparse::new(ipu, idx, &cs, n, m);
        partial(&p, &av, &bv, mass, eps, max_iter, tol, false)
    });
    Ok((out.f.into_pyarray(py), out.g.into_pyarray(py), out.log_c, out.iters, out.converged))
}

/// Plan values on the kept pairs, aligned with `cost`, plus row and column sums of the plan.
/// v_p = exp(log_c + (f_i + g_j - cost_p)/eps); NaN and +inf map to 0 (as the NumPy reference).
#[pyfunction]
#[pyo3(signature = (indptr, indices, cost, f, g, eps, log_c=0.0))]
#[allow(clippy::too_many_arguments)]
fn plan_sparse<'py>(
    py: Python<'py>,
    indptr: PyArrayLike1<'py, i64, AllowTypeChange>,
    indices: PyArrayLike1<'py, i64, AllowTypeChange>,
    cost: PyArrayLike1<'py, f64, AllowTypeChange>,
    f: PyArrayLike1<'py, f64, AllowTypeChange>,
    g: PyArrayLike1<'py, f64, AllowTypeChange>,
    eps: f64,
    log_c: f64,
) -> PyResult<(F64Arr<'py>, F64Arr<'py>, F64Arr<'py>)> {
    check_eps(eps)?;
    let (n, m) = (f.len(), g.len());
    let (ip, ix, cs, fv, gv) = (vec1(&indptr), vec1(&indices), vec1(&cost), vec1(&f), vec1(&g));
    let (ipu, idx) = csr_checked(&ip, &ix, cs.len(), n, m)?;
    let (vals, rm, cm) = py.detach(|| {
        let nnz = idx.len();
        let mut vals = vec![0.0f64; nnz];
        let mut rm = vec![0.0f64; n];
        // split vals into per-row chunks
        let mut chunks: Vec<&mut [f64]> = Vec::with_capacity(n);
        let mut rest: &mut [f64] = &mut vals;
        for i in 0..n {
            let (h, t) = rest.split_at_mut(ipu[i + 1] - ipu[i]);
            chunks.push(h);
            rest = t;
        }
        chunks.into_par_iter().zip(rm.par_iter_mut()).enumerate().with_min_len(256).for_each(|(i, (row, r))| {
            let s = ipu[i];
            let mut acc = 0.0;
            for (q, v) in row.iter_mut().enumerate() {
                let p = s + q;
                let x = ((fv[i] + gv[idx[p] as usize] - cs[p]) / eps + log_c).exp();
                let x = if x.is_nan() || x == f64::INFINITY { 0.0 } else { x };
                *v = x;
                acc += x;
            }
            *r = acc;
        });
        let mut cm = vec![0.0f64; m];
        for (p, &j) in idx.iter().enumerate() {
            cm[j as usize] += vals[p];
        }
        (vals, rm, cm)
    });
    Ok((vals.into_pyarray(py), rm.into_pyarray(py), cm.into_pyarray(py)))
}

/// Top-k cosine neighbours of each row of X among the rows of Y (both L2-normalised, float32),
/// blockwise and parallel over rows; never forms the n x m matrix. Returns CSR
/// (indptr, indices, sim) with k = min(k, len(Y)) entries per row, indices ascending within a row.
#[pyfunction]
#[pyo3(signature = (x, y, k))]
fn topk_cosine<'py>(
    py: Python<'py>,
    x: PyArrayLike2<'py, f32, AllowTypeChange>,
    y: PyArrayLike2<'py, f32, AllowTypeChange>,
    k: usize,
) -> PyResult<(I64Arr<'py>, I64Arr<'py>, F64Arr<'py>)> {
    let (n, d) = (x.shape()[0], x.shape()[1]);
    let (m, d2) = (y.shape()[0], y.shape()[1]);
    if d != d2 {
        return Err(PyValueError::new_err("X and Y must have the same number of columns"));
    }
    if m > u32::MAX as usize {
        return Err(PyValueError::new_err("too many rows in Y"));
    }
    let (xs, ys) = (vec2(&x), vec2(&y));
    let kk = k.min(m);
    let (ind, val) = py.detach(|| topk_core(&xs, n, &ys, m, d, k));
    let indptr: Vec<i64> = (0..=n).map(|i| (i * kk) as i64).collect();
    Ok((indptr.into_pyarray(py), ind.into_pyarray(py), val.into_pyarray(py)))
}

/// Number of threads in rayon's global pool.
#[pyfunction]
fn num_threads() -> usize {
    rayon::current_num_threads()
}

#[pymodule]
fn lblkit_ot_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sinkhorn_log_dense, m)?)?;
    m.add_function(wrap_pyfunction!(partial_log_dense, m)?)?;
    m.add_function(wrap_pyfunction!(sinkhorn_log_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(partial_log_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(plan_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(topk_cosine, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add("NEG", NEG)?;
    Ok(())
}
