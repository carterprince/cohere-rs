//! Cohere Transcribe 2 (cohere_v2 GGUF) on Vulkan. Same model code as the CUDA engine (model.rs),
//! with every projection an int8 x int8 dot-product kernel: weights are Q8_0 blocks (repacked
//! from the file, or requantized from other types at load), and each projection's input is
//! written already quantized (per 32-value block, like ggml's q8_1) by the kernel that produces
//! it. Everything else is f32. Decoder steps replay one pre-recorded command buffer per
//! utterance; the token, its position and the generated ids stay on the device.

use super::{Arena, Cmd, Ctx, Mem, Pc};
use crate::mel::Mel;
use crate::text::Detok;
use anyhow::{bail, Context, Result};
use candle_core::quantized::{gguf_file, GgmlDType};
use candle_core::Device;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// A projection weight [n][k] as int8 + per-32 f32 scales.
/// Projection weights [n][k]: `q` int8 + `d` f32 per-32 scales, or (q4k) `q` the Q4_K file's 4-bit
/// values ([n][k/2] bytes, in the file's order) + `d` per 32-value sub-block (scale, min) as an f16
/// pair ([n][k/32] u32): weight = scale * q - min.
struct Q8 {
    q: Mem,
    d: Mem,
    n: usize,
    k: usize,
    q4k: bool,
    /// Q5_K only: the 5th bit of each value, a u32 mask per 32-value sub-block ([n][k/32]); else 0
    hb: u64,
}

/// A q8 activation [rows][k]: int8 values + per-32 scales.
#[derive(Clone, Copy)]
struct A8 {
    q: Mem,
    d: Mem,
}

impl A8 {
    /// Row `r` of a tensor with row length `k`.
    fn row(&self, r: usize, k: usize) -> (u64, u64) {
        (self.q.at(r * k), self.d.at(r * k / 32 * 4))
    }
}

struct EncBlock {
    norm_ff1: Mem,
    ff1: (Q8, Mem, Mem, Mem, Q8), // gate||up, gate bias, up bias, down bias, down
    norm_attn: Mem,
    qkv: Q8,
    o: Q8,
    o_b: Mem,
    q_norm: Mem,
    k_norm: Mem,
    norm_conv: Mem,
    pw1: Q8,
    pw1_b: Mem,
    dw_w: Mem, // [K][d]
    dw_b: Mem,
    bn_alpha: Mem,
    bn_beta: Mem,
    pw2: Q8,
    pw2_b: Mem,
    norm_ff2: Mem,
    ff2: (Q8, Mem, Mem, Mem, Q8),
}

struct DecBlock {
    norm_self: Mem,
    sqkv: Q8, // q || k || v
    so: Q8,
    sq_norm: Mem,
    sk_norm: Mem,
    norm_cross: Mem,
    cq: Q8,
    ckv: Q8, // cross k || v (once per utterance over the encoder frames)
    co: Q8,
    cq_norm: Mem,
    ck_norm: Mem,
    norm_ff: Mem,
    gu: Q8, // gate || up
    down: Q8,
}

/// Per-utterance buffers, sized for up to `t_cap` encoder frames (`l_cap` mel frames).
struct Ws {
    arena: Arena,
    l_cap: usize,
    t_cap: usize,
    mel: Mem,
    sub: [Mem; 2],
    flat: A8,
    x: Mem,
    h: A8,
    big: Mem, // gate||up / qkv / pointwise1 outputs [T][max(2 ff, 3 d, 2 d)]
    s: A8,    // swiglu output [T][ff]
    q: Mem,
    k: Mem,
    v: Mem,
    att: A8,
    y: Mem,
    g: A8,
    encd: Mem, // encoder output projected to the decoder width [T][D]
    encq: A8,
    ckv: Mem,              // [T][2 D] scratch
    cross: Vec<(Mem, Mem)>, // per decoder layer: [nh][T][hd] k, v
}

/// Fixed decoder buffers.
struct Dec {
    _arena: Arena,
    cache: Vec<(Mem, Mem)>, // [nkv][cap][hd]
    ids: Mem,               // prompt ids, then the current token at [0]
    hist: Mem,
    pos: Mem,
    x: Mem,
    h: A8,
    qkv: Mem,
    q: Mem,
    att: A8,
    y: Mem,
    cq: Mem,
    gu: Mem,
    s: A8,
    logits: Mem,
}

pub struct Timing {
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub n_tokens: usize,
}

pub struct Engine {
    pub ctx: Ctx,
    _weights: Arena,
    /// GPU memory holding the weights, MiB.
    pub weight_mib: f64,
    // subsampling
    sub_c: usize,
    conv0_w: Mem,
    conv0_b: Mem,
    dw: Vec<(Mem, Mem)>,
    pw: Vec<(Mem, Mem)>, // f32 [C][C], [C]
    pre_out: Q8,
    pre_out_b: Mem,
    enc: Vec<EncBlock>,
    enc_final: Mem,
    enc_dec_proj: Q8,
    enc_cos: Mem,
    enc_sin: Mem,
    // decoder
    embed: Mem, // f32 [V][D]
    head: Q8,
    dec: Vec<DecBlock>,
    dec_final: Mem,
    dec_cos: Mem,
    dec_sin: Mem,
    // hparams
    d: usize,
    d_ff: usize,
    enc_heads: usize,
    enc_hd: usize,
    enc_eps: f32,
    ffn_scale: f32,
    conv_k: usize,
    dd: usize,
    dec_ff: usize,
    dec_heads: usize,
    dec_kv_heads: usize,
    dec_hd: usize,
    dec_eps: f32,
    pub max_len: usize,
    pub eos: u32,
    prompt_prefix: Vec<u32>,
    styles: HashMap<String, u32>,
    languages: HashMap<String, u32>,
    auto_lang: u32,
    pub mel: Mel,
    pub detok: Detok,
    pub device_name: String,
    ws: RefCell<Option<Ws>>,
    decb: Dec,
}

struct Gguf {
    content: gguf_file::Content,
    file: File,
}

fn int_of(v: &gguf_file::Value) -> Result<i64> {
    use gguf_file::Value::*;
    Ok(match v {
        U8(x) => *x as i64,
        I8(x) => *x as i64,
        U16(x) => *x as i64,
        I16(x) => *x as i64,
        U32(x) => *x as i64,
        I32(x) => *x as i64,
        U64(x) => *x as i64,
        I64(x) => *x,
        Bool(b) => *b as i64,
        _ => bail!("not an integer: {v:?}"),
    })
}

impl Gguf {
    fn md(&self, k: &str) -> Result<&gguf_file::Value> {
        self.content.metadata.get(k).with_context(|| format!("missing metadata {k}"))
    }
    fn int(&self, k: &str) -> Result<i64> {
        int_of(self.md(k)?)
    }
    fn ints(&self, k: &str) -> Result<Vec<i64>> {
        self.md(k)?.to_vec()?.iter().map(int_of).collect()
    }
    fn f32(&self, k: &str) -> Result<f32> {
        Ok(self.md(k)?.to_f32()?)
    }
    fn strs(&self, k: &str) -> Result<Vec<String>> {
        Ok(self.md(k)?.to_vec()?.iter().map(|v| v.to_string().cloned()).collect::<candle_core::Result<_>>()?)
    }
    /// Tensor as f32 (dequantized), flattened.
    fn f(&mut self, name: &str) -> Result<Vec<f32>> {
        let q = self.content.tensor(&mut self.file, name, &Device::Cpu).with_context(|| name.to_string())?;
        Ok(q.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?)
    }
    /// Raw Q4_K blocks of the tensors concatenated along `out` (+ rows, cols), if all are Q4_K.
    /// Q4_K or Q5_K tensors (all one type) concatenated along `out`, unpacked to (low 4 bits of the
    /// values in Q4_K order, per-sub-block (scale, min) f16 pairs, Q5_K: per-sub-block masks of the
    /// 5th bits, rows, cols) so the kernels skip decoding the 6-bit scales; None for other types.
    #[allow(clippy::type_complexity)]
    fn kq(&mut self, names: &[String]) -> Result<Option<(Vec<u8>, Vec<u32>, Option<Vec<u32>>, usize, usize)>> {
        let (mut qs, mut sm, mut hb, mut n, mut kk, mut ty) = (vec![], vec![], vec![], 0, 0, None);
        for name in names {
            let t = self.content.tensor(&mut self.file, name, &Device::Cpu).with_context(|| name.to_string())?;
            let (rows, k) = t.shape().dims2()?;
            let q5 = match t.dtype() {
                GgmlDType::Q4K => false,
                GgmlDType::Q5K => true,
                _ => return Ok(None),
            };
            if k % 256 != 0 || ty.is_some_and(|t| t != q5) {
                return Ok(None);
            }
            ty = Some(q5);
            for b in t.data()?.chunks_exact(if q5 { 176 } else { 144 }) {
                let (d, dmin) = (half_to_f32(u16::from_le_bytes([b[0], b[1]])), half_to_f32(u16::from_le_bytes([b[2], b[3]])));
                let s = &b[4..16];
                for j in 0..8 {
                    // ggml get_scale_min_k4
                    let (sc, m) = if j < 4 {
                        (s[j] & 63, s[j + 4] & 63)
                    } else {
                        ((s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4))
                    };
                    let h = |x: f32| half::f16::from_f32(x).to_bits() as u32;
                    sm.push(h(d * sc as f32) | (h(dmin * m as f32) << 16));
                }
                if q5 {
                    // qh[l] bit j: 5th bit of value l of sub-block j (ggml dequantize_row_q5_K)
                    let qh = &b[16..48];
                    for j in 0..8 {
                        hb.push((0..32).fold(0u32, |a, l| a | (((qh[l] >> j) & 1) as u32) << l));
                    }
                }
                qs.extend_from_slice(&b[if q5 { 48 } else { 16 }..]);
            }
            (n, kk) = (n + rows, k);
        }
        Ok(Some((qs, sm, ty.unwrap_or(false).then_some(hb), n, kk)))
    }
    /// Projection weights (torch [out, in] each) concatenated along `out`, as int8 + scales.
    /// Q8_0 tensors are repacked bit-exactly; anything else is dequantized and requantized.
    fn q8(&mut self, names: &[String]) -> Result<(Vec<i8>, Vec<f32>, usize, usize)> {
        let (mut qs, mut ds, mut n) = (vec![], vec![], 0);
        let mut kk = 0;
        for name in names {
            let t = self.content.tensor(&mut self.file, name, &Device::Cpu).with_context(|| name.to_string())?;
            let (rows, k) = t.shape().dims2()?;
            if k % 64 != 0 {
                bail!("{name}: inner dim {k} is not a multiple of 64");
            }
            kk = k;
            n += rows;
            if t.dtype() == GgmlDType::Q8_0 {
                let raw = t.data()?;
                for b in raw.chunks_exact(34) {
                    ds.push(half_to_f32(u16::from_le_bytes([b[0], b[1]])));
                    qs.extend(b[2..].iter().map(|&x| x as i8));
                }
            } else {
                let v = t.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
                for b in v.chunks_exact(32) {
                    let amax = b.iter().fold(0f32, |m, x| m.max(x.abs()));
                    let d = amax / 127.0;
                    let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                    ds.push(d);
                    qs.extend(b.iter().map(|x| (x * id).round() as i8));
                }
            }
        }
        Ok((qs, ds, n, kk))
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let man = (h & 0x3ff) as u32;
    if exp == 0 {
        let v = man as f32 * 2f32.powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

/// torch-formula RoPE tables (f32 inv_freq, f32 angle, cos/sin rounded from f64): [n][d/2] each.
fn rope_tables(theta: f32, d: usize, n: usize) -> (Vec<f32>, Vec<f32>) {
    let half = d / 2;
    let inv: Vec<f32> = (0..half).map(|i| 1.0f32 / ((theta as f64).powf(((2 * i) as f32 / d as f32) as f64) as f32)).collect();
    let (mut c, mut s) = (Vec::with_capacity(n * half), Vec::with_capacity(n * half));
    for t in 0..n {
        for &f in &inv {
            let a = t as f32 * f;
            c.push((a as f64).cos() as f32);
            s.push((a as f64).sin() as f32);
        }
    }
    (c, s)
}

fn sub_len(l: usize) -> usize {
    (l - 1) / 2 + 1
}

struct Up<'a> {
    ctx: &'a Ctx,
    arena: &'a mut Arena,
}

impl Up<'_> {
    fn f32(&mut self, v: &[f32]) -> Result<Mem> {
        let m = self.arena.alloc(self.ctx, v.len() * 4)?;
        m.write(v);
        Ok(m)
    }
    /// Q4_K weights stay 4-bit (raw blocks); anything else becomes int8.
    fn w(&mut self, g: &mut Gguf, names: &[String]) -> Result<Q8> {
        if let Some((qs, sm, hb, n, k)) = g.kq(names)? {
            let q = self.arena.alloc(self.ctx, qs.len())?;
            q.write(&qs);
            let d = self.arena.alloc(self.ctx, sm.len() * 4)?;
            d.write(&sm);
            let hb = match hb {
                Some(hb) => {
                    let m = self.arena.alloc(self.ctx, hb.len() * 4)?;
                    m.write(&hb);
                    m.addr
                }
                None => 0,
            };
            return Ok(Q8 { q, d, n, k, q4k: true, hb });
        }
        self.q8(g.q8(names)?)
    }
    fn q8(&mut self, (qs, ds, n, k): (Vec<i8>, Vec<f32>, usize, usize)) -> Result<Q8> {
        let q = self.arena.alloc(self.ctx, qs.len())?;
        q.write(&qs);
        let d = self.f32(&ds)?;
        Ok(Q8 { q, d, n, k, q4k: false, hb: 0 })
    }
}

impl Engine {
    pub fn load(path: &Path) -> Result<Self> {
        let ctx = Ctx::new()?;
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)?;
        let mut g = Gguf { content, file };
        if g.md("general.architecture")?.to_string()?.as_str() != "cohere_v2" {
            bail!("not a cohere_v2 GGUF");
        }
        let mut weights = Arena::new(256 << 20);
        let e = "stt.cohere_v2.encoder.";
        let dd = "stt.cohere_v2.decoder.";
        let p = "stt.cohere_v2.prompt.";
        if g.int(&format!("{e}subsampling_kernel"))? != 3 || g.int(&format!("{e}subsampling_stride"))? != 2 {
            bail!("unsupported subsampling");
        }
        let n_stages = (g.int(&format!("{e}subsampling_factor"))? as f64).log2() as usize;
        let enc_layers = g.int(&format!("{e}n_layers"))? as usize;
        let c = g.int(&format!("{e}subsampling_channels"))? as usize;

        let n_mels = g.int("stt.frontend.num_mels")? as usize;
        let window = g.f("frontend.window")?;
        let fb = g.f("frontend.mel_filterbank")?;
        let mel = Mel::new(
            n_mels,
            g.int("stt.frontend.n_fft")? as usize,
            g.int("stt.frontend.hop_length")? as usize,
            g.f32("stt.frontend.pre_emphasis")?,
            &window,
            fb,
        );

        let mut up = Up { ctx: &ctx, arena: &mut weights };
        let conv0_w = up.f32(&g.f("enc.pre_encode.conv.0.weight")?)?;
        let conv0_b = up.f32(&g.f("enc.pre_encode.conv.0.bias")?)?;
        let (mut dw, mut pw) = (vec![], vec![]);
        for s in 1..n_stages {
            let (idw, ipw) = (3 * s - 1, 3 * s);
            dw.push((up.f32(&g.f(&format!("enc.pre_encode.conv.{idw}.weight"))?)?, up.f32(&g.f(&format!("enc.pre_encode.conv.{idw}.bias"))?)?));
            pw.push((up.f32(&g.f(&format!("enc.pre_encode.conv.{ipw}.weight"))?)?, up.f32(&g.f(&format!("enc.pre_encode.conv.{ipw}.bias"))?)?));
        }
        let pre_out = up.w(&mut g, &["enc.pre_encode.out.weight".into()])?;
        let pre_out_b = up.f32(&g.f("enc.pre_encode.out.bias")?)?;

        if g.int(&format!("{e}mlp_bias"))? == 0 {
            bail!("expected encoder FFN biases");
        }
        let bn_eps = g.f32(&format!("{e}conv_bn_eps"))?;
        let conv_k = g.int(&format!("{e}conv_kernel"))? as usize;
        let mut enc = Vec::with_capacity(enc_layers);
        for i in 0..enc_layers {
            let b = format!("enc.blocks.{i}");
            let ffn = |g: &mut Gguf, up: &mut Up, pre: &str| -> Result<(Q8, Mem, Mem, Mem, Q8)> {
                Ok((
                    up.w(g, &[format!("{pre}.gate_proj.weight"), format!("{pre}.up_proj.weight")])?,
                    up.f32(&g.f(&format!("{pre}.gate_proj.bias"))?)?,
                    up.f32(&g.f(&format!("{pre}.up_proj.bias"))?)?,
                    up.f32(&g.f(&format!("{pre}.down_proj.bias"))?)?,
                    up.w(g, &[format!("{pre}.down_proj.weight")])?,
                ))
            };
            let (bw, bb) = (g.f(&format!("{b}.conv.bn.weight"))?, g.f(&format!("{b}.conv.bn.bias"))?);
            let (rm, rv) = (g.f(&format!("{b}.conv.bn.running_mean"))?, g.f(&format!("{b}.conv.bn.running_var"))?);
            let alpha: Vec<f32> = bw.iter().zip(&rv).map(|(w, v)| w / (v + bn_eps).sqrt()).collect();
            let beta: Vec<f32> = bb.iter().zip(&rm).zip(&alpha).map(|((b, m), a)| b - m * a).collect();
            let dww = g.f(&format!("{b}.conv.depthwise.weight"))?; // [d][1][K]
            let d = dww.len() / conv_k;
            let mut dwt = vec![0f32; dww.len()];
            for ch in 0..d {
                for j in 0..conv_k {
                    dwt[j * d + ch] = dww[ch * conv_k + j];
                }
            }
            enc.push(EncBlock {
                norm_ff1: up.f32(&g.f(&format!("{b}.norm_ff1.weight"))?)?,
                ff1: ffn(&mut g, &mut up, &format!("{b}.ff1"))?,
                norm_attn: up.f32(&g.f(&format!("{b}.norm_attn.weight"))?)?,
                qkv: up.w(&mut g, &[format!("{b}.attn.linear_q.weight"), format!("{b}.attn.linear_k.weight"), format!("{b}.attn.linear_v.weight")])?,
                o: up.w(&mut g, &[format!("{b}.attn.linear_out.weight")])?,
                o_b: up.f32(&g.f(&format!("{b}.attn.linear_out.bias"))?)?,
                q_norm: up.f32(&g.f(&format!("{b}.attn.q_norm.weight"))?)?,
                k_norm: up.f32(&g.f(&format!("{b}.attn.k_norm.weight"))?)?,
                norm_conv: up.f32(&g.f(&format!("{b}.norm_conv.weight"))?)?,
                pw1: up.w(&mut g, &[format!("{b}.conv.pointwise1.weight")])?,
                pw1_b: up.f32(&g.f(&format!("{b}.conv.pointwise1.bias"))?)?,
                dw_w: up.f32(&dwt)?,
                dw_b: up.f32(&g.f(&format!("{b}.conv.depthwise.bias"))?)?,
                bn_alpha: up.f32(&alpha)?,
                bn_beta: up.f32(&beta)?,
                pw2: up.w(&mut g, &[format!("{b}.conv.pointwise2.weight")])?,
                pw2_b: up.f32(&g.f(&format!("{b}.conv.pointwise2.bias"))?)?,
                norm_ff2: up.f32(&g.f(&format!("{b}.norm_ff2.weight"))?)?,
                ff2: ffn(&mut g, &mut up, &format!("{b}.ff2"))?,
            });
        }
        let enc_final = up.f32(&g.f("enc.final_norm.weight")?)?;
        let enc_dec_proj = up.w(&mut g, &["enc_dec_proj.weight".into()])?;
        let enc_hd = g.int(&format!("{e}head_dim"))? as usize;
        let enc_max = g.int(&format!("{e}max_position_embeddings"))? as usize;
        let (ec, es) = rope_tables(g.f32(&format!("{e}rope_theta"))?, enc_hd, enc_max);
        let (enc_cos, enc_sin) = (up.f32(&ec)?, up.f32(&es)?);

        let embed = up.f32(&g.f("dec.embed.token.weight")?)?;
        let head = up.w(&mut g, &["dec.embed.token.weight".into()])?;
        let dec_layers = g.int(&format!("{dd}n_layers"))? as usize;
        let mut dec = Vec::with_capacity(dec_layers);
        for i in 0..dec_layers {
            let b = format!("dec.blocks.{i}");
            dec.push(DecBlock {
                norm_self: up.f32(&g.f(&format!("{b}.norm_self.weight"))?)?,
                sqkv: up.w(&mut g, &[format!("{b}.self_attn.q.weight"), format!("{b}.self_attn.k.weight"), format!("{b}.self_attn.v.weight")])?,
                so: up.w(&mut g, &[format!("{b}.self_attn.out.weight")])?,
                sq_norm: up.f32(&g.f(&format!("{b}.self_attn.q_norm.weight"))?)?,
                sk_norm: up.f32(&g.f(&format!("{b}.self_attn.k_norm.weight"))?)?,
                norm_cross: up.f32(&g.f(&format!("{b}.norm_cross.weight"))?)?,
                cq: up.w(&mut g, &[format!("{b}.cross_attn.q.weight")])?,
                ckv: up.w(&mut g, &[format!("{b}.cross_attn.k.weight"), format!("{b}.cross_attn.v.weight")])?,
                co: up.w(&mut g, &[format!("{b}.cross_attn.out.weight")])?,
                cq_norm: up.f32(&g.f(&format!("{b}.cross_attn.q_norm.weight"))?)?,
                ck_norm: up.f32(&g.f(&format!("{b}.cross_attn.k_norm.weight"))?)?,
                norm_ff: up.f32(&g.f(&format!("{b}.norm_ff.weight"))?)?,
                gu: up.w(&mut g, &[format!("{b}.ffn.gate_proj.weight"), format!("{b}.ffn.up_proj.weight")])?,
                down: up.w(&mut g, &[format!("{b}.ffn.down_proj.weight")])?,
            });
        }
        let dec_final = up.f32(&g.f("dec.final_norm.weight")?)?;
        let max_len = g.int("stt.cohere_v2.generation.max_length")? as usize;
        let dec_hd = g.int(&format!("{dd}head_dim"))? as usize;
        let (dc, ds) = rope_tables(g.f32(&format!("{dd}rope_theta"))?, dec_hd, max_len);
        let (dec_cos, dec_sin) = (up.f32(&dc)?, up.f32(&ds)?);

        let to_u32 = |v: Vec<i64>| v.into_iter().map(|x| x as u32).collect::<Vec<_>>();
        let styles = g.strs(&format!("{p}transcript_styles"))?.into_iter().zip(to_u32(g.ints(&format!("{p}transcript_style_token_ids"))?)).collect();
        let languages = g.strs(&format!("{p}languages"))?.into_iter().zip(to_u32(g.ints(&format!("{p}language_token_ids"))?)).collect();
        let detok = Detok::new(g.strs("tokenizer.ggml.tokens")?, g.ints("tokenizer.ggml.token_type")?);
        let dec_heads = g.int(&format!("{dd}n_heads"))? as usize;
        if g.int(&format!("{dd}cross_n_heads"))? as usize != dec_heads {
            bail!("cross heads != self heads");
        }
        let enc_heads = g.int(&format!("{e}n_heads"))? as usize;
        let dm = g.int(&format!("{dd}d_model"))? as usize;
        let dec_ff = g.int(&format!("{dd}d_ff"))? as usize;
        let dec_kv_heads = g.int(&format!("{dd}n_kv_heads"))? as usize;
        if enc_hd > 256 || dec_hd > 256 || enc_hd % 32 != 0 || dec_hd % 32 != 0 {
            bail!("unsupported head dim");
        }

        // fixed decoder buffers
        let mut da = Arena::new(64 << 20);
        let nmax = 16; // prompt rows
        let a8 = |a: &mut Arena, n: usize| -> Result<A8> { Ok(A8 { q: a.alloc(&ctx, n)?, d: a.alloc(&ctx, n / 32 * 4)? }) };
        let mut cache = vec![];
        for _ in 0..dec_layers {
            cache.push((da.alloc(&ctx, dec_kv_heads * max_len * dec_hd * 4)?, da.alloc(&ctx, dec_kv_heads * max_len * dec_hd * 4)?));
        }
        let vocab = head.n;
        let decb = Dec {
            cache,
            ids: da.alloc(&ctx, nmax * 4)?,
            hist: da.alloc(&ctx, max_len * 4)?,
            pos: da.alloc(&ctx, 4)?,
            x: da.alloc(&ctx, nmax * dm * 4)?,
            h: a8(&mut da, nmax * dm)?,
            qkv: da.alloc(&ctx, nmax * (dec_heads + 2 * dec_kv_heads) * dec_hd * 4)?,
            q: da.alloc(&ctx, dec_heads * nmax * dec_hd * 4)?,
            att: a8(&mut da, nmax * dec_heads * dec_hd)?,
            y: da.alloc(&ctx, nmax * dm * 4)?,
            cq: da.alloc(&ctx, nmax * dec_heads * dec_hd * 4)?,
            gu: da.alloc(&ctx, nmax * 2 * dec_ff * 4)?,
            s: a8(&mut da, nmax * dec_ff)?,
            logits: da.alloc(&ctx, vocab * 4)?,
            _arena: da,
        };
        let device_name = ctx.name.clone();
        Ok(Self {
            sub_c: c,
            conv0_w,
            conv0_b,
            dw,
            pw,
            pre_out,
            pre_out_b,
            enc,
            enc_final,
            enc_dec_proj,
            enc_cos,
            enc_sin,
            embed,
            head,
            dec,
            dec_final,
            dec_cos,
            dec_sin,
            d: enc_heads * enc_hd,
            d_ff: g.int(&format!("{e}d_ff"))? as usize,
            enc_heads,
            enc_hd,
            enc_eps: g.f32(&format!("{e}rms_norm_eps"))?,
            ffn_scale: g.f32(&format!("{e}ffn_residual_scale"))?,
            conv_k,
            dd: dm,
            dec_ff,
            dec_heads,
            dec_kv_heads,
            dec_hd,
            dec_eps: g.f32(&format!("{dd}rms_norm_eps"))?,
            max_len,
            eos: g.int("tokenizer.ggml.eos_token_id")? as u32,
            prompt_prefix: to_u32(g.ints(&format!("{p}prefix_token_ids"))?),
            styles,
            languages,
            auto_lang: g.int(&format!("{p}auto_language_token_id"))? as u32,
            mel,
            detok,
            device_name,
            ws: RefCell::new(None),
            decb,
            weight_mib: weights.bytes() as f64 / (1 << 20) as f64,
            _weights: weights,
            ctx,
        })
    }

    pub fn prompt(&self, style: &str, lang: Option<&str>) -> Result<Vec<u32>> {
        let mut p = self.prompt_prefix.clone();
        p.push(*self.styles.get(style).with_context(|| format!("unknown style {style}"))?);
        p.push(match lang {
            None | Some("auto") => self.auto_lang,
            Some(l) => *self.languages.get(l).with_context(|| format!("unsupported language {l}"))?,
        });
        Ok(p)
    }

    /// Workspace for `l` mel frames (grown as needed, never shrunk).
    fn ws(&self, l: usize) -> Result<std::cell::RefMut<'_, Ws>> {
        let mut w = self.ws.borrow_mut();
        if w.as_ref().is_none_or(|w| w.l_cap < l) {
            if let Some(mut old) = w.take() {
                old.arena.free(&self.ctx);
            }
            let l_cap = l.max(3000).next_power_of_two();
            *w = Some(self.make_ws(l_cap)?);
        }
        Ok(std::cell::RefMut::map(w, |w| w.as_mut().unwrap()))
    }

    fn make_ws(&self, l_cap: usize) -> Result<Ws> {
        let ctx = &self.ctx;
        let mut a = Arena::new(64 << 20);
        let (f, c) = (self.mel.n_mels, self.sub_c);
        let (h1, w1) = (sub_len(l_cap), sub_len(f));
        let mut t = h1;
        let mut wf = w1;
        for _ in &self.dw {
            t = sub_len(t);
            wf = sub_len(wf);
        }
        let t_cap = t;
        let (d, ff, dm) = (self.d, self.d_ff, self.dd);
        let a8 = |a: &mut Arena, n: usize| -> Result<A8> { Ok(A8 { q: a.alloc(ctx, n)?, d: a.alloc(ctx, n / 32 * 4)? }) };
        let big = (2 * ff).max(3 * d).max(2 * d);
        let mut cross = vec![];
        for _ in &self.dec {
            let n = self.dec_heads * t_cap * self.dec_hd * 4;
            cross.push((a.alloc(ctx, n)?, a.alloc(ctx, n)?));
        }
        Ok(Ws {
            l_cap,
            t_cap,
            mel: a.alloc(ctx, f * l_cap * 4)?,
            sub: [a.alloc(ctx, c * h1 * w1 * 4)?, a.alloc(ctx, c * h1 * w1 * 4)?],
            flat: a8(&mut a, t_cap * c * wf)?,
            x: a.alloc(ctx, t_cap * d * 4)?,
            h: a8(&mut a, t_cap * d.max(dm))?,
            big: a.alloc(ctx, t_cap * big * 4)?,
            s: a8(&mut a, t_cap * ff)?,
            q: a.alloc(ctx, t_cap * d * 4)?,
            k: a.alloc(ctx, t_cap * d * 4)?,
            v: a.alloc(ctx, t_cap * d * 4)?,
            att: a8(&mut a, t_cap * d)?,
            y: a.alloc(ctx, t_cap * d * 4)?,
            g: a8(&mut a, t_cap * d)?,
            encd: a.alloc(ctx, t_cap * dm * 4)?,
            encq: a8(&mut a, t_cap * dm)?,
            ckv: a.alloc(ctx, t_cap * 2 * dm * 4)?,
            cross,
            arena: a,
        })
    }

    // ---- kernel wrappers ----
    fn gemm(&self, c: &Cmd, x: (u64, u64), w: &Q8, out: u64, m: usize) {
        // fewest wasted rows: as many 128-row tiles as needed, then the smallest height that fits
        let tiles = m.div_ceil(128).max(1);
        let ri = m.div_ceil(16 * tiles).clamp(1, 8);
        let tm = 16 * ri;
        // 8 columns per thread (128-wide tiles) where the width allows: fewer shared-memory reads per dot
        let base = match (w.q4k, w.hb != 0) {
            (true, false) => "gemm_q4k",
            (true, true) => "gemm_q5k",
            _ => "gemm_q8",
        };
        let (wide, tn) = if w.n % 128 == 0 { ("w", 128) } else { ("", 64) };
        let pc = Pc::default().p(x.0).p(x.1).p(w.q.addr).p(w.d.addr);
        let pc = if w.q4k { pc.p(w.hb) } else { pc };
        let pc = pc.p(out).i(m as i32).i(w.n as i32).i(w.k as i32);
        c.dispatch(&format!("{base}{wide}_r{ri}"), ((w.n / tn) as u32, m.div_ceil(tm) as u32, 1), pc);
    }
    /// Matrix-vector product for up to 8 rows (weights read once).
    fn gemv(&self, c: &Cmd, x: (u64, u64), w: &Q8, out: u64, m: usize) {
        assert!(m <= 8);
        if w.q4k {
            c.dispatch(
                if w.hb != 0 { "gemv_q5k" } else { "gemv_q4k" },
                (w.n.div_ceil(16) as u32, 1, 1),
                Pc::default().p(x.0).p(x.1).p(w.q.addr).p(w.d.addr).p(w.hb).p(out).i(w.n as i32).i(w.k as i32).i(m as i32),
            );
            return;
        }
        c.dispatch(
            "gemv_q8",
            (w.n.div_ceil(8) as u32, 1, 1),
            Pc::default().p(x.0).p(x.1).p(w.q.addr).p(w.d.addr).p(out).i(w.n as i32).i(w.k as i32).i(m as i32),
        );
    }
    /// x += scale * (y + yb) (or x += yb); h = rmsnorm(x) * w as q8. One workgroup per row.
    #[allow(clippy::too_many_arguments)]
    fn add_rms(&self, c: &Cmd, x: u64, y: u64, yb: u64, scale: f32, w: u64, h: A8, rows: usize, d: usize, eps: f32) {
        c.dispatch(
            "add_rms",
            (rows as u32, 1, 1),
            Pc::default().p(x).p(y).p(yb).p(w).p(h.q.addr).p(h.d.addr).f(scale).f(eps).i(d as i32),
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn head_prep(&self, c: &Cmd, src: u64, stride: usize, n: usize, nh: usize, hd: usize, nw: u64, eps: f32, rope: Option<(u64, u64, usize)>, dst: u64, cap: usize, dst_pos0: usize, posp: u64) {
        let (cs, sn, pos0) = rope.unwrap_or((0, 0, 0));
        c.dispatch(
            "head_prep",
            (n as u32, nh as u32, 1),
            Pc::default()
                .p(src)
                .p(nw)
                .p(cs)
                .p(sn)
                .p(dst)
                .p(posp)
                .i(stride as i32)
                .i(hd as i32)
                .i(pos0 as i32)
                .i(cap as i32)
                .i(dst_pos0 as i32)
                .i((posp != 0 && cap > 1) as i32)
                .f(eps),
        );
    }
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, c: &Cmd, q: u64, k: u64, v: u64, out: A8, nq: usize, nh: usize, nkv: usize, hd: usize, cap: usize, kv_len: usize, causal_past: i32, posp: u64) {
        let scale = (hd as f64).powf(-0.5) as f32;
        let rows = if posp != 0 { cap } else { kv_len };
        let tiled = nq > 1 && causal_past < 0 && posp == 0 && hd <= 160;
        let (name, grid) = match (nq > 1, rows <= 512) {
            // unmasked (encoder): keys tiled through shared memory, any length
            _ if tiled => ("attn_tile", (nq.div_ceil(16) as u32, nh as u32, 1)),
            (true, true) => ("attn_multi", (nq.div_ceil(8) as u32, nh as u32, 1)),
            (true, false) => ("attn_multi_long", (nq as u32, nh as u32, 1)),
            (false, true) => ("attention", (1, nh as u32, 1)),
            (false, false) => ("attention_long", (1, nh as u32, 1)),
        };
        assert!(nq == 1 || posp == 0, "multi-query attention takes no device-side position");
        c.dispatch(
            name,
            grid,
            Pc::default()
                .p(q)
                .p(k)
                .p(v)
                .p(out.q.addr)
                .p(out.d.addr)
                .p(posp)
                .i(nq as i32)
                .i(nh as i32)
                .i(nkv as i32)
                .i(hd as i32)
                .i(cap as i32)
                .i(kv_len as i32)
                .i(causal_past)
                .f(scale),
        );
    }
    fn elems(n: usize) -> (u32, u32, u32) {
        (n.div_ceil(256) as u32, 1, 1)
    }

    /// Record the encoder over mel [F][L] (already in ws.mel); output: ws.encq (q8 [T][D]).
    /// Every 8 layers the buffer so far is submitted and recording continues in a fresh one: the
    /// kernel driver kills a GPU job after ~10 s, which a long clip through the full model can
    /// reach in one piece when the GPU is clocked down (on battery).
    fn record_encode<'a>(&'a self, c: &mut Cmd<'a>, ws: &Ws, l: usize) -> Result<usize> {
        c.tag("enc.");
        let (f, ch) = (self.mel.n_mels, self.sub_c);
        let (mut h, mut w) = (sub_len(l), sub_len(f));
        assert_eq!(ch, 256, "conv0 kernel assumes 256 channels");
        c.dispatch(
            "conv0_silu",
            (w.div_ceil(16) as u32, h as u32, 1),
            Pc::default().p(ws.mel.addr).p(self.conv0_w.addr).p(self.conv0_b.addr).p(ws.sub[0].addr).i(l as i32).i(f as i32).i(ch as i32).i(h as i32).i(w as i32),
        );
        // stage outputs always end up back in sub[0] (sub[1] holds the depthwise result)
        let (src, tmp) = (ws.sub[0], ws.sub[1]);
        for ((dw_w, dw_b), (pw_w, pw_b)) in self.dw.iter().zip(&self.pw) {
            let (h1, w1) = (sub_len(h), sub_len(w));
            c.dispatch(
                "dwconv2d_s2",
                Self::elems(ch * h1 * w1),
                Pc::default().p(src.addr).p(dw_w.addr).p(dw_b.addr).p(tmp.addr).i(ch as i32).i(h as i32).i(w as i32).i(h1 as i32).i(w1 as i32),
            );
            // pointwise conv as a GEMM over channel-last pixels, + bias + SiLU, back into `src`
            let m = h1 * w1;
            c.dispatch(
                "gemm_f32",
                ((ch / 64) as u32, m.div_ceil(128) as u32, 1),
                Pc::default().p(tmp.addr).p(pw_w.addr).p(pw_b.addr).p(src.addr).i(m as i32).i(ch as i32).i(ch as i32).i(1),
            );
            (h, w) = (h1, w1);
        }
        let t = h;
        c.dispatch(
            "flatten_q8",
            Self::elems(t * ch * w),
            Pc::default().p(src.addr).p(ws.flat.q.addr).p(ws.flat.d.addr).i(t as i32).i(w as i32).i(ch as i32),
        );
        let (d, ff, nh, hd, eps) = (self.d, self.d_ff, self.enc_heads, self.enc_hd, self.enc_eps);
        self.gemm(c, ws.flat.row(0, 0), &self.pre_out, ws.x.addr, t);
        self.add_rms(c, ws.x.addr, 0, self.pre_out_b.addr, 1.0, self.enc[0].norm_ff1.addr, ws.h, t, d, eps);

        let rope = Some((self.enc_cos.addr, self.enc_sin.addr, 0));
        let ffn = |c: &Cmd, fw: &(Q8, Mem, Mem, Mem, Q8)| {
            self.gemm(c, ws.h.row(0, d), &fw.0, ws.big.addr, t); // [T][2 ff]
            c.dispatch(
                "swiglu_q8",
                Self::elems(t * ff),
                Pc::default()
                    .p(ws.big.addr)
                    .p(ws.big.at(ff * 4))
                    .p(fw.1.addr)
                    .p(fw.2.addr)
                    .p(ws.s.q.addr)
                    .p(ws.s.d.addr)
                    .i((2 * ff) as i32)
                    .i((2 * ff) as i32)
                    .i(t as i32)
                    .i(ff as i32),
            );
            self.gemm(c, ws.s.row(0, ff), &fw.4, ws.y.addr, t);
        };
        for (bi, b) in self.enc.iter().enumerate() {
            if bi > 0 && bi % 8 == 0 {
                std::mem::replace(c, self.ctx.cmd()?).run()?;
                c.tag("enc.");
            }
            let c = &*c;
            ffn(c, &b.ff1);
            self.add_rms(c, ws.x.addr, ws.y.addr, b.ff1.3.addr, self.ffn_scale, b.norm_attn.addr, ws.h, t, d, eps);
            // attention
            self.gemm(c, ws.h.row(0, d), &b.qkv, ws.big.addr, t); // [T][3d]
            let st = 3 * d;
            self.head_prep(c, ws.big.addr, st, t, nh, hd, b.q_norm.addr, eps, rope, ws.q.addr, t, 0, 0);
            self.head_prep(c, ws.big.at(d * 4), st, t, nh, hd, b.k_norm.addr, eps, rope, ws.k.addr, t, 0, 0);
            self.head_prep(c, ws.big.at(2 * d * 4), st, t, nh, hd, 0, eps, None, ws.v.addr, t, 0, 0);
            self.attention(c, ws.q.addr, ws.k.addr, ws.v.addr, ws.att, t, nh, nh, hd, t, t, -1, 0);
            self.gemm(c, ws.att.row(0, d), &b.o, ws.y.addr, t);
            self.add_rms(c, ws.x.addr, ws.y.addr, b.o_b.addr, 1.0, b.norm_conv.addr, ws.h, t, d, eps);
            // conv module
            self.gemm(c, ws.h.row(0, d), &b.pw1, ws.big.addr, t); // [T][2d]
            c.dispatch(
                "glu_dwconv_q8",
                Self::elems(t * d),
                Pc::default()
                    .p(ws.big.addr)
                    .p(b.pw1_b.addr)
                    .p(b.dw_w.addr)
                    .p(b.dw_b.addr)
                    .p(b.bn_alpha.addr)
                    .p(b.bn_beta.addr)
                    .p(ws.g.q.addr)
                    .p(ws.g.d.addr)
                    .i(t as i32)
                    .i(d as i32)
                    .i(self.conv_k as i32),
            );
            self.gemm(c, ws.g.row(0, d), &b.pw2, ws.y.addr, t);
            self.add_rms(c, ws.x.addr, ws.y.addr, b.pw2_b.addr, 1.0, b.norm_ff2.addr, ws.h, t, d, eps);
            ffn(c, &b.ff2);
            let next = self.enc.get(bi + 1).map(|nb| nb.norm_ff1.addr).unwrap_or(self.enc_final.addr);
            self.add_rms(c, ws.x.addr, ws.y.addr, b.ff2.3.addr, self.ffn_scale, next, ws.h, t, d, eps);
        }
        // project to the decoder width and quantize for the cross K/V projections
        self.gemm(c, ws.h.row(0, d), &self.enc_dec_proj, ws.encd.addr, t);
        c.dispatch("quant_q8", Self::elems(t * self.dd), Pc::default().p(ws.encd.addr).p(ws.encq.q.addr).p(ws.encq.d.addr).i((t * self.dd) as i32));
        Ok(t)
    }

    /// Cross K/V per decoder layer: [nh][T][hd] (k with its RMSNorm).
    fn record_cross(&self, c: &Cmd, ws: &Ws, t: usize) {
        c.tag("cross.");
        let (nh, hd, eps) = (self.dec_heads, self.dec_hd, self.dec_eps);
        for (b, (ck, cv)) in self.dec.iter().zip(&ws.cross) {
            self.gemm(c, ws.encq.row(0, self.dd), &b.ckv, ws.ckv.addr, t); // [T][2 nh hd]
            let st = 2 * nh * hd;
            self.head_prep(c, ws.ckv.addr, st, t, nh, hd, b.ck_norm.addr, eps, None, ck.addr, t, 0, 0);
            self.head_prep(c, ws.ckv.at(nh * hd * 4), st, t, nh, hd, 0, eps, None, cv.addr, t, 0, 0);
        }
    }

    /// One decoder pass over `n` rows of `ids` at positions past.. Single-token steps (n == 1)
    /// take their position from the device (`pos`); the prompt pass uses past = 0.
    /// Ends with argmax_step on the last row's logits.
    fn record_dec(&self, c: &Cmd, ws: &Ws, t_enc: usize, n: usize, n0: usize) {
        let db = &self.decb;
        let (nh, nkv, hd, dm, eps, cap) = (self.dec_heads, self.dec_kv_heads, self.dec_hd, self.dd, self.dec_eps, self.max_len);
        let step = n == 1;
        c.tag(if step { "step." } else { "prefill." });
        let posp = if step { db.pos.addr } else { 0 };
        c.dispatch(
            "embed_rms",
            (n as u32, 1, 1),
            Pc::default().p(self.embed.addr).p(db.ids.addr).p(db.x.addr).p(self.dec[0].norm_self.addr).p(db.h.q.addr).p(db.h.d.addr).f(eps).i(dm as i32),
        );
        let rope = Some((self.dec_cos.addr, self.dec_sin.addr, 0));
        let mm = |x: (u64, u64), w: &Q8, out: u64| {
            if n <= 8 {
                self.gemv(c, x, w, out, n)
            } else {
                self.gemm(c, x, w, out, n)
            }
        };
        let qkv_w = (nh + 2 * nkv) * hd;
        for (li, b) in self.dec.iter().enumerate() {
            let (kc, vc) = db.cache[li];
            if step { c.tag("step.sqkv_"); }
            mm(db.h.row(0, dm), &b.sqkv, db.qkv.addr);
            if step { c.tag("step."); }
            self.head_prep(c, db.qkv.addr, qkv_w, n, nh, hd, b.sq_norm.addr, eps, rope, db.q.addr, n, 0, posp);
            self.head_prep(c, db.qkv.at(nh * hd * 4), qkv_w, n, nkv, hd, b.sk_norm.addr, eps, rope, kc.addr, cap, 0, posp);
            self.head_prep(c, db.qkv.at((nh + nkv) * hd * 4), qkv_w, n, nkv, hd, 0, eps, None, vc.addr, cap, 0, posp);
            if step {
                c.tag("step.self_");
                self.attention(c, db.q.addr, kc.addr, vc.addr, db.att, 1, nh, nkv, hd, cap, 1, 0, posp);
                c.tag("step.");
            } else {
                self.attention(c, db.q.addr, kc.addr, vc.addr, db.att, n, nh, nkv, hd, cap, n, 0, 0);
            }
            if step { c.tag("step.so_"); }
            mm(db.att.row(0, nh * hd), &b.so, db.y.addr);
            if step { c.tag("step."); }
            self.add_rms(c, db.x.addr, db.y.addr, 0, 1.0, b.norm_cross.addr, db.h, n, dm, eps);
            // cross-attention
            if step { c.tag("step.cq_"); }
            mm(db.h.row(0, dm), &b.cq, db.cq.addr);
            if step { c.tag("step."); }
            self.head_prep(c, db.cq.addr, nh * hd, n, nh, hd, b.cq_norm.addr, eps, None, db.q.addr, n, 0, 0);
            let (ck, cv) = ws.cross[li];
            self.attention(c, db.q.addr, ck.addr, cv.addr, db.att, n, nh, nh, hd, t_enc, t_enc, -1, 0);
            if step { c.tag("step.co_"); }
            mm(db.att.row(0, nh * hd), &b.co, db.y.addr);
            if step { c.tag("step."); }
            self.add_rms(c, db.x.addr, db.y.addr, 0, 1.0, b.norm_ff.addr, db.h, n, dm, eps);
            // MLP
            let ff = self.dec_ff;
            if step { c.tag("step.gu_"); }
            mm(db.h.row(0, dm), &b.gu, db.gu.addr);
            if step { c.tag("step."); }
            c.dispatch(
                "swiglu_q8",
                Self::elems(n * ff),
                Pc::default()
                    .p(db.gu.addr)
                    .p(db.gu.at(ff * 4))
                    .p(0)
                    .p(0)
                    .p(db.s.q.addr)
                    .p(db.s.d.addr)
                    .i((2 * ff) as i32)
                    .i((2 * ff) as i32)
                    .i(n as i32)
                    .i(ff as i32),
            );
            if step { c.tag("step.down_"); }
            mm(db.s.row(0, ff), &b.down, db.y.addr);
            if step { c.tag("step."); }
            let next = self.dec.get(li + 1).map(|nb| nb.norm_self.addr).unwrap_or(self.dec_final.addr);
            self.add_rms(c, db.x.addr, db.y.addr, 0, 1.0, next, db.h, n, dm, eps);
        }
        // logits of the last row only
        c.tag(if step { "step.head_" } else { "prefill.head_" });
        self.gemv(c, db.h.row(n - 1, dm), &self.head, db.logits.addr, 1);
        c.tag(if step { "step." } else { "prefill." });
        c.dispatch(
            "argmax_step",
            (1, 1, 1),
            Pc::default().p(db.logits.addr).p(db.ids.addr).p(db.hist.addr).p(db.pos.addr).i(self.head.n as i32).i(n0 as i32),
        );
    }

    pub fn transcribe(&self, pcm: &[f32], prompt: &[u32]) -> Result<(String, Timing)> {
        let (mel, l) = self.mel.compute(pcm);
        let t0 = std::time::Instant::now();
        let ws = self.ws(l)?;
        ws.mel.write(&mel);
        let db = &self.decb;
        let n0 = prompt.len();
        if n0 > 16 {
            bail!("prompt too long");
        }
        db.ids.write(prompt);
        // argmax_step writes hist[pos - n0 + 1] then pos += 1: start at n0 - 1 so the prompt
        // pass's pick lands in hist[0] and the first step runs at position n0.
        db.pos.write(&[(n0 - 1) as i32]);

        let c = self.ctx.cmd()?;
        let mut c = c;
        let t = self.record_encode(&mut c, &ws, l)?;
        if t > ws.t_cap {
            bail!("encoder length {t} exceeds workspace {}", ws.t_cap);
        }
        self.record_cross(&c, &ws, t);
        self.record_dec(&c, &ws, t, n0, n0);
        c.run()?;
        let t1 = std::time::Instant::now();

        // single-token steps: one recorded buffer of `chunk` steps, replayed until eos
        let chunk = 4;
        let c = self.ctx.cmd()?;
        for _ in 0..chunk {
            self.record_dec(&c, &ws, t, 1, n0);
        }
        let rec = c.finish()?;
        let hist = db.hist.slice::<u32>();
        let cap = self.max_len;
        let max_new = crate::chunk::max_new_tokens(pcm.len(), n0, cap); // runaway guard
        let mut out = vec![];
        let mut past = n0; // tokens in the KV cache
        let mut seen = 0;
        'outer: loop {
            // the newest pick is hist[past - n0]; stop at eos or when the cache would overflow
            while seen <= past - n0 {
                let id = hist[seen];
                seen += 1;
                if id == self.eos {
                    break 'outer;
                }
                out.push(id);
            }
            if past + chunk >= cap || out.len() >= max_new {
                break;
            }
            rec.submit_wait()?;
            past += chunk;
        }
        drop(rec);
        out.truncate(max_new);
        let t2 = std::time::Instant::now();
        let text = self.detok.decode(&out);
        Ok((text, Timing { encode_ms: (t1 - t0).as_secs_f64() * 1e3, decode_ms: (t2 - t1).as_secs_f64() * 1e3, n_tokens: out.len() }))
    }
}
