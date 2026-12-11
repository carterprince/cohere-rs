//! `cohere-rs vkbench`: GEMM microbenchmarks at the encoder's shapes, checked against the CPU.

use super::{Ctx, Pc};
use anyhow::Result;

pub fn main() -> Result<()> {
    let ctx = Ctx::new()?;
    eprintln!("device: {}", ctx.name);
    let mut seed = 1u64;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    };
    // a 6 s clip (75 frames): Nano's encoder shapes (d 768, ff 2304), then the full model's (d 1280, ff 3840)
    let shapes = [(75, 4608, 768), (75, 768, 2304), (75, 2304, 768), (75, 1536, 768), (75, 768, 768),
                  (75, 7680, 1280), (75, 1280, 3840), (75, 3840, 1280), (75, 2560, 1280), (75, 1280, 1280)];
    for &(m, n, k) in &shapes {
        let x = ctx.alloc(m * k * 4)?;
        let (qx, dx) = (ctx.alloc(m * k)?, ctx.alloc(m * k / 32 * 4)?);
        let (qw, dw) = (ctx.alloc(n * k)?, ctx.alloc(n * k / 32 * 4)?);
        let o = ctx.alloc(m * n * 4)?;
        for v in x.slice::<f32>() {
            *v = rnd();
        }
        // weights: random Q8_0-style blocks
        let (qws, dws) = (qw.slice::<i8>(), dw.slice::<f32>());
        for v in qws.iter_mut() {
            *v = (rnd() * 254.0) as i8;
        }
        for v in dws.iter_mut() {
            *v = 0.01 + rnd().abs() * 0.01;
        }
        let quant = |c: &super::Cmd| {
            c.dispatch("quant_q8", (((m * k) as u32).div_ceil(256), 1, 1), Pc::default().p(x.addr).p(qx.addr).p(dx.addr).i((m * k) as i32));
        };
        let gemm = |c: &super::Cmd| {
            // the engine's tile choice (Engine::gemm)
            let tiles = m.div_ceil(128).max(1);
            let ri = std::env::var("RI").ok().and_then(|v| v.parse().ok()).unwrap_or(m.div_ceil(16 * tiles).clamp(1, 8));
            let wide = std::env::var_os("WIDE").is_some();
            c.dispatch(
                &format!("gemm_q8{}_r{ri}", if wide { "w" } else { "" }),
                ((n / if wide { 128 } else { 64 }) as u32, m.div_ceil(16 * ri) as u32, 1),
                Pc::default().p(qx.addr).p(dx.addr).p(qw.addr).p(dw.addr).p(o.addr).i(m as i32).i(n as i32).i(k as i32),
            );
        };
        let reps = 20;
        let qp = ctx.timestamps(3)?;
        let c = ctx.cmd()?;
        c.reset_ts(qp, 3);
        c.ts(qp, 0);
        for _ in 0..reps {
            quant(&c);
        }
        c.ts(qp, 1);
        for _ in 0..reps {
            gemm(&c);
        }
        c.ts(qp, 2);
        c.run()?;
        let t = ctx.read_timestamps(qp, 3)?;
        let (uq, ug) = ((t[1] - t[0]) / reps as f64, (t[2] - t[1]) / reps as f64);
        // reference: exact f32 product of x with the dequantized weights; error includes activation quantization
        let (xs, os) = (x.slice::<f32>(), o.slice::<f32>());
        let (mut err, mut mag) = (0f32, 0f32);
        for &(i, j) in &[(0, 0), (m - 1, n - 1), (m / 2, n / 3), (m / 3, n / 2)] {
            let r: f32 = (0..k).map(|q| xs[i * k + q] * qws[j * k + q] as f32 * dws[j * k / 32 + q / 32]).sum();
            err = err.max((r - os[i * n + j]).abs());
            mag = mag.max(r.abs());
        }
        println!(
            "gemm_q8 M={m:4} N={n:5} K={k:5}: {ug:7.1} us  {:6.0} GOP/s   (+quant {uq:5.1} us)   rel err {:.1e}",
            2.0 * (m * n * k) as f64 / ug / 1e3,
            err / mag
        );
        unsafe { ctx.dev.destroy_query_pool(qp, None) };
        for b in [x, qx, dx, qw, dw, o] {
            ctx.free(b);
        }
    }
    Ok(())
}
