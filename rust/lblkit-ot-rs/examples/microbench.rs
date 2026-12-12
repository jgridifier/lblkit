//! Single-thread microbenchmark of the LSE kernel and the vectorised exp:
//! `cargo run --release --example microbench`
use lblkit_ot_rs::kernels::*;
use std::time::Instant;
fn main() {
    let mut worst = [0.0f64; 2];
    let mut x: f64 = -745.0;
    while x < 709.0 {
        let e = x.exp();
        if e > 1e-300 {
            let r0 = ((exp_fast_t::<false>(x) - e) / e).abs();
            let r1 = ((exp_fast_t::<true>(x) - e) / e).abs();
            worst[0] = worst[0].max(r0);
            worst[1] = worst[1].max(r1);
        }
        x += 0.000123;
    }
    println!("max rel err vs std exp: nofma {:.2e} fma {:.2e}", worst[0], worst[1]);
    let m = 4000usize;
    let w: Vec<f64> = (0..m).map(|i| (i as f64 * 0.37).sin()).collect();
    let c: Vec<f64> = (0..m).map(|i| (i as f64 * 0.11).cos() + 1.0).collect();
    let reps = 20000;
    let t = Instant::now();
    let mut s = 0.0;
    for r in 0..reps { s += lse_affine(&w, &c, 20.0 + r as f64 * 1e-9); }
    let dt = t.elapsed().as_secs_f64();
    println!("lse_affine {:.3} ns/elem  ({})", dt / (reps * m) as f64 * 1e9, s);
    let t = Instant::now();
    let mut s = 0.0;
    for r in 0..reps { let x = -(r as f64) * 1e-3; for j in 0..m { s += exp_fast(x - c[j]); } }
    let dt = t.elapsed().as_secs_f64();
    println!("exp_fast scalar loop {:.3} ns/elem ({})", dt / (reps * m) as f64 * 1e9, s);
    let t = Instant::now();
    let mut s = 0.0;
    for r in 0..reps { let x = -(r as f64) * 1e-3; for j in 0..m { s += (x - c[j]).exp(); } }
    let dt = t.elapsed().as_secs_f64();
    println!("std exp {:.3} ns/elem ({})", dt / (reps * m) as f64 * 1e9, s);
}
