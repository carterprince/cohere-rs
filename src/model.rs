//! Cohere Transcribe 2 (cohere_v2 GGUF) on candle + CUDA. Ported from transcribe.cpp's
//! src/arch/cohere_v2/{encoder,decoder,model}.cpp. Activations are f32. Projections use candle's
//! quantized matmuls (MMQ / MMVQ); everything between them is our fused kernels (kernels.cu).
//!
//! The encoder runs over the valid mel frames only: the reference's time masks zero every frame
//! past the valid length before each conv / after each subsampling stage, and masks those keys in
//! attention, which is the same as not having the frames (all paddings are zeros).

use anyhow::{bail, Context, Result};
use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, Module, Tensor, D};
use std::borrow::Cow;
use std::ffi::c_void;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use crate::kern::{Kern, A};
use crate::mel::Mel;
use crate::text::Detok;

struct Gguf {
    content: gguf_file::Content,
    file: File,
    dev: Device,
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
    fn qcpu(&mut self, name: &str) -> Result<QTensor> {
        Ok(self.content.tensor(&mut self.file, name, &Device::Cpu).with_context(|| name.to_string())?)
    }
    /// Dequantized f32 tensor on the device.
    fn t(&mut self, name: &str) -> Result<Tensor> {
        let q = self.qcpu(name)?;
        Ok(q.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?.to_device(&self.dev)?)
    }
    /// Projection weights `names` (torch [out, in] each), packed along `out` into one matmul when
    /// they share a quantized dtype; float weights are dequantized to f32 and concatenated.
    fn proj(&mut self, names: &[String]) -> Result<Proj> {
        let qs = names.iter().map(|n| self.qcpu(n)).collect::<Result<Vec<_>>>()?;
        let outs: Vec<usize> = qs.iter().map(|q| q.shape().dims()[0]).collect();
        let k = qs[0].shape().dims()[1];
        let same = qs.iter().all(|q| q.dtype() == qs[0].dtype());
        let total: usize = outs.iter().sum();
        let packed_parts = || {
            let mut off = 0;
            outs.iter()
                .map(|&o| {
                    off += o;
                    (0, off - o, total)
                })
                .collect::<Vec<_>>()
        };
        if same && is_float(qs[0].dtype()) {
            let ts = qs.iter().map(|q| q.dequantize(&Device::Cpu)).collect::<candle_core::Result<Vec<_>>>()?;
            let t = Tensor::cat(&ts, 0)?.to_dtype(DType::F32)?.to_device(&self.dev)?;
            Ok(Proj { groups: vec![QMatMul::Tensor(t)], parts: packed_parts() })
        } else if same {
            let mut bytes = Vec::new();
            for q in &qs {
                bytes.extend_from_slice(&q.data()?);
            }
            let st = QStorage::from_data(Cow::Owned(bytes), &self.dev, qs[0].dtype())?;
            let w = QMatMul::from_qtensor(QTensor::new(st, (total, k))?)?;
            Ok(Proj { groups: vec![w], parts: packed_parts() })
        } else {
            let parts = outs.iter().enumerate().map(|(g, &o)| (g, 0, o)).collect();
            let groups = qs.into_iter().map(|q| self.to_dev(q)).collect::<Result<_>>()?;
            Ok(Proj { groups, parts })
        }
    }
    fn to_dev(&self, q: QTensor) -> Result<QMatMul> {
        if is_float(q.dtype()) {
            return Ok(QMatMul::Tensor(q.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?.to_device(&self.dev)?));
        }
        let st = QStorage::from_data(q.data()?, &self.dev, q.dtype())?;
        Ok(QMatMul::from_qtensor(QTensor::new(st, q.shape().clone())?)?)
    }
    /// f16 weights `names` (torch [out, in] each) on the device, concatenated along `out`.
    fn w16(&mut self, names: &[String]) -> Result<Tensor> {
        let mut ts = vec![];
        for n in names {
            let q = self.qcpu(n)?;
            ts.push(if is_float(q.dtype()) {
                q.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?.to_device(&self.dev)?.to_dtype(DType::F16)?
            } else {
                let st = QStorage::from_data(q.data()?, &self.dev, q.dtype())?;
                QTensor::new(st, q.shape().clone())?.dequantize_f16(&self.dev)?
            });
        }
        Ok(if ts.len() == 1 { ts.pop().unwrap() } else { Tensor::cat(&ts, 0)? })
    }
    fn lin(&mut self, name: &str) -> Result<QMatMul> {
        let q = self.qcpu(name)?;
        self.to_dev(q)
    }
}

fn is_float(d: GgmlDType) -> bool {
    matches!(d, GgmlDType::F32 | GgmlDType::F16 | GgmlDType::BF16)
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
        other => bail!("not an integer: {other:?}"),
    })
}

/// One or more matmuls whose outputs are addressed as parts: (group, column offset, row stride).
struct Proj {
    groups: Vec<QMatMul>,
    parts: Vec<(usize, usize, usize)>,
}

impl Proj {
    fn fwd(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        Ok(self.groups.iter().map(|g| g.forward(x)).collect::<candle_core::Result<_>>()?)
    }
}

struct Ffn {
    gu: Proj,
    b: Option<(Tensor, Tensor, Tensor)>, // gate, up, down biases
    down: QMatMul,
}

/// Encoder FFN on f16 weights: gate||up packed [2 ff, d], biases (gate, up, down).
struct Ffn16 {
    gu: Tensor,
    b: (Tensor, Tensor, Tensor),
    down: Tensor,
}

struct EncBlock {
    norm_ff1: Tensor,
    ff1: Ffn16,
    norm_attn: Tensor,
    qkv: Tensor, // f16 [3d, d]
    o: Tensor,
    o_b: Tensor,
    q_norm: Tensor,
    k_norm: Tensor,
    norm_conv: Tensor,
    pw1: Tensor,
    pw1_b: Tensor,
    dw_w: Tensor, // [k, d]
    dw_b: Tensor,
    bn_alpha: Tensor,
    bn_beta: Tensor,
    pw2: Tensor,
    pw2_b: Tensor,
    norm_ff2: Tensor,
    ff2: Ffn16,
}

struct DecBlock {
    norm_self: Tensor,
    sqkv: Proj,
    so: QMatMul,
    sq_norm: Tensor,
    sk_norm: Tensor,
    norm_cross: Tensor,
    cq: QMatMul,
    ckv: Tensor, // f16 [2 H hd, D]: cross k || v (run once per utterance over the encoder frames)
    co: QMatMul,
    cq_norm: Tensor,
    ck_norm: Tensor,
    norm_ff: Tensor,
    ff: Ffn,
}

pub struct Prof {
    on: bool,
    last: std::cell::Cell<std::time::Instant>,
    pub acc: std::cell::RefCell<Vec<(&'static str, f64)>>,
}

impl Prof {
    pub fn new() -> Self {
        Self::new_env("COHERE_PROF")
    }
    pub fn new_env(var: &str) -> Self {
        Self { on: !var.is_empty() && std::env::var_os(var).is_some(), last: std::time::Instant::now().into(), acc: Default::default() }
    }
    pub fn mark(&self, dev: &Device, name: &'static str) {
        if !self.on {
            return;
        }
        dev.synchronize().ok();
        let now = std::time::Instant::now();
        let ms = (now - self.last.get()).as_secs_f64() * 1e3;
        self.last.set(now);
        let mut a = self.acc.borrow_mut();
        match a.iter_mut().find(|(n, _)| *n == name) {
            Some(e) => e.1 += ms,
            None => a.push((name, ms)),
        }
    }
}

/// A quantized weight for the raw MMVQ path (graph-captured decode steps).
struct Mv {
    w: u64,
    dtype: GgmlDType,
    rows: usize,
    k: usize,
}

fn mv_of(q: &QMatMul) -> Option<Mv> {
    use GgmlDType::*;
    match q {
        QMatMul::QTensor(t) if matches!(t.dtype(), Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q2K | Q3K | Q4K | Q5K | Q6K) => {
            let (rows, k) = t.shape().dims2().ok()?;
            Some(Mv { w: t.device_ptr().ok()? as u64, dtype: t.dtype(), rows, k })
        }
        _ => None,
    }
}

type Launcher = unsafe extern "C" fn(*const c_void, *const c_void, *mut c_void, i32, i32, i32, i32, i32, *mut c_void);

fn launcher_f32(d: GgmlDType) -> Launcher {
    use candle_core::cuda::kernels::ffi;
    use GgmlDType::*;
    match d {
        Q4_0 => ffi::launch_mmvq_gguf_q4_0_f32_plain,
        Q4_1 => ffi::launch_mmvq_gguf_q4_1_f32_plain,
        Q5_0 => ffi::launch_mmvq_gguf_q5_0_f32_plain,
        Q5_1 => ffi::launch_mmvq_gguf_q5_1_f32_plain,
        Q8_0 => ffi::launch_mmvq_gguf_q8_0_f32_plain,
        Q2K => ffi::launch_mmvq_gguf_q2_k_f32_plain,
        Q3K => ffi::launch_mmvq_gguf_q3_k_f32_plain,
        Q4K => ffi::launch_mmvq_gguf_q4_k_f32_plain,
        Q5K => ffi::launch_mmvq_gguf_q5_k_f32_plain,
        Q6K => ffi::launch_mmvq_gguf_q6_k_f32_plain,
        _ => unreachable!(),
    }
}

struct DecMv {
    sqkv: Vec<Mv>,
    so: Mv,
    cq: Mv,
    co: Mv,
    gu: Vec<Mv>,
    down: Mv,
}

/// Fixed buffers of one utterance's graph-captured decode step.
struct GraphBufs {
    tok: Tensor,
    hist: Tensor,
    pos: Tensor,
    st: StepBufs,
    y: Tensor,
    cq: Tensor,
    qkv: Vec<Vec<Tensor>>,
    gu: Vec<Vec<Tensor>>,
    logits: Tensor,
    scratch: Tensor,
}

struct StepBufs {
    x: Tensor,
    h: Tensor,
    q: Tensor,
    att: Tensor,
    s: Tensor,
}

pub struct Timing {
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub n_tokens: usize,
}

pub struct Model {
    dev: Device,
    k: Kern,
    // subsampling
    sub_c: usize,
    conv0_w: Tensor, // [C, 9]
    conv0_b: Tensor,
    dw: Vec<(Tensor, Tensor)>, // ([C, 9], [C])
    pw: Vec<(Tensor, Tensor)>, // ([C, C], [C])
    pre_out: Tensor,
    pre_out_b: Tensor,
    enc: Vec<EncBlock>,
    enc_final: Tensor,
    enc_dec_proj: Tensor,
    enc_cos: Tensor,
    enc_sin: Tensor,
    // decoder
    embed: Tensor, // [V, D] f32
    head: QMatMul,
    dec: Vec<DecBlock>,
    dec_final: Tensor,
    dec_cos: Tensor,
    dec_sin: Tensor,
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
    pub weight_type: String,
    pub prof: Prof,
    pub sprof: Prof,
    nprof: Prof,
    dec_mv: Option<(Vec<DecMv>, Mv)>,
}

/// torch-formula RoPE tables (f32 inv_freq, f32 angle, cos/sin rounded from f64): [n, d/2] each.
fn rope_tables(theta: f32, d: usize, n: usize, dev: &Device) -> Result<(Tensor, Tensor)> {
    let half = d / 2;
    let inv: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / ((theta as f64).powf(((2 * i) as f32 / d as f32) as f64) as f32))
        .collect();
    let mut c = Vec::with_capacity(n * half);
    let mut s = Vec::with_capacity(n * half);
    for t in 0..n {
        for &f in &inv {
            let a = t as f32 * f;
            c.push((a as f64).cos() as f32);
            s.push((a as f64).sin() as f32);
        }
    }
    Ok((Tensor::from_vec(c, (n, half), dev)?, Tensor::from_vec(s, (n, half), dev)?))
}

fn sub_len(l: usize) -> usize {
    // (l + 2p - k) / s + 1 with k = 3, p = 1, s = 2
    (l - 1) / 2 + 1
}

impl Model {
    pub fn load(path: &Path, dev: &Device) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let content = gguf_file::Content::read(&mut file)?;
        let arch = content.metadata.get("general.architecture").map(|v| v.to_string().cloned());
        if !matches!(arch, Some(Ok(ref a)) if a == "cohere_v2") {
            bail!("not a cohere_v2 GGUF");
        }
        let weight_type = content
            .tensor_infos
            .get("enc.blocks.0.attn.linear_q.weight")
            .map(|t| format!("{:?}", t.ggml_dtype))
            .unwrap_or_default();
        let k = Kern::new(dev)?;
        let mut g = Gguf { content, file, dev: dev.clone() };
        let e = "stt.cohere_v2.encoder.";
        let dd = "stt.cohere_v2.decoder.";
        let p = "stt.cohere_v2.prompt.";

        if g.int(&format!("{e}subsampling_kernel"))? != 3 || g.int(&format!("{e}subsampling_stride"))? != 2 {
            bail!("unsupported subsampling");
        }
        let n_stages = (g.int(&format!("{e}subsampling_factor"))? as f64).log2() as usize;
        let enc_layers = g.int(&format!("{e}n_layers"))? as usize;
        let c = g.int(&format!("{e}subsampling_channels"))? as usize;

        // ---- frontend ----
        let n_mels = g.int("stt.frontend.num_mels")? as usize;
        let n_fft = g.int("stt.frontend.n_fft")? as usize;
        let window = g.qcpu("frontend.window")?.dequantize(&Device::Cpu)?.to_vec1::<f32>()?;
        let fb = g.qcpu("frontend.mel_filterbank")?.dequantize(&Device::Cpu)?.flatten_all()?.to_vec1::<f32>()?;
        let mel = Mel::new(
            n_mels,
            n_fft,
            g.int("stt.frontend.hop_length")? as usize,
            g.f32("stt.frontend.pre_emphasis")?,
            &window,
            fb,
        );

        // ---- subsampling ----
        let conv0_w = g.t("enc.pre_encode.conv.0.weight")?.reshape((c, 9))?;
        let conv0_b = g.t("enc.pre_encode.conv.0.bias")?;
        let (mut dw, mut pw) = (vec![], vec![]);
        for s in 1..n_stages {
            let (idw, ipw) = (3 * s - 1, 3 * s);
            dw.push((
                g.t(&format!("enc.pre_encode.conv.{idw}.weight"))?.reshape((c, 9))?,
                g.t(&format!("enc.pre_encode.conv.{idw}.bias"))?,
            ));
            pw.push((
                g.t(&format!("enc.pre_encode.conv.{ipw}.weight"))?.reshape((c, c))?,
                g.t(&format!("enc.pre_encode.conv.{ipw}.bias"))?,
            ));
        }
        let pre_out = g.w16(&["enc.pre_encode.out.weight".into()])?;
        let pre_out_b = g.t("enc.pre_encode.out.bias")?;

        // ---- encoder blocks ----
        if !g.md(&format!("{e}mlp_bias"))?.to_bool()? {
            bail!("expected encoder FFN biases");
        }
        let bn_eps = g.f32(&format!("{e}conv_bn_eps"))? as f64;
        let conv_k = g.int(&format!("{e}conv_kernel"))? as usize;
        let ffn16 = |g: &mut Gguf, pre: &str| -> Result<Ffn16> {
            Ok(Ffn16 {
                gu: g.w16(&[format!("{pre}.gate_proj.weight"), format!("{pre}.up_proj.weight")])?,
                b: (
                    g.t(&format!("{pre}.gate_proj.bias"))?,
                    g.t(&format!("{pre}.up_proj.bias"))?,
                    g.t(&format!("{pre}.down_proj.bias"))?,
                ),
                down: g.w16(&[format!("{pre}.down_proj.weight")])?,
            })
        };
        let ffn = |g: &mut Gguf, pre: &str, bias: bool| -> Result<Ffn> {
            Ok(Ffn {
                gu: g.proj(&[format!("{pre}.gate_proj.weight"), format!("{pre}.up_proj.weight")])?,
                b: if bias {
                    Some((
                        g.t(&format!("{pre}.gate_proj.bias"))?,
                        g.t(&format!("{pre}.up_proj.bias"))?,
                        g.t(&format!("{pre}.down_proj.bias"))?,
                    ))
                } else {
                    None
                },
                down: g.lin(&format!("{pre}.down_proj.weight"))?,
            })
        };
        let mut enc = Vec::with_capacity(enc_layers);
        for i in 0..enc_layers {
            let b = format!("enc.blocks.{i}");
            let bn_w = g.t(&format!("{b}.conv.bn.weight"))?;
            let bn_b = g.t(&format!("{b}.conv.bn.bias"))?;
            let rm = g.t(&format!("{b}.conv.bn.running_mean"))?;
            let rv = g.t(&format!("{b}.conv.bn.running_var"))?;
            let bn_alpha = (bn_w / (rv + bn_eps)?.sqrt()?)?;
            let bn_beta = (bn_b - (rm * &bn_alpha)?)?;
            let dw_w = g.t(&format!("{b}.conv.depthwise.weight"))?;
            let d = dw_w.dim(0)?;
            let dw_w = dw_w.reshape((d, conv_k))?.t()?.contiguous()?;
            enc.push(EncBlock {
                norm_ff1: g.t(&format!("{b}.norm_ff1.weight"))?,
                ff1: ffn16(&mut g, &format!("{b}.ff1"))?,
                norm_attn: g.t(&format!("{b}.norm_attn.weight"))?,
                qkv: g.w16(&[
                    format!("{b}.attn.linear_q.weight"),
                    format!("{b}.attn.linear_k.weight"),
                    format!("{b}.attn.linear_v.weight"),
                ])?,
                o: g.w16(&[format!("{b}.attn.linear_out.weight")])?,
                o_b: g.t(&format!("{b}.attn.linear_out.bias"))?,
                q_norm: g.t(&format!("{b}.attn.q_norm.weight"))?,
                k_norm: g.t(&format!("{b}.attn.k_norm.weight"))?,
                norm_conv: g.t(&format!("{b}.norm_conv.weight"))?,
                pw1: g.w16(&[format!("{b}.conv.pointwise1.weight")])?,
                pw1_b: g.t(&format!("{b}.conv.pointwise1.bias"))?,
                dw_w,
                dw_b: g.t(&format!("{b}.conv.depthwise.bias"))?,
                bn_alpha,
                bn_beta,
                pw2: g.w16(&[format!("{b}.conv.pointwise2.weight")])?,
                pw2_b: g.t(&format!("{b}.conv.pointwise2.bias"))?,
                norm_ff2: g.t(&format!("{b}.norm_ff2.weight"))?,
                ff2: ffn16(&mut g, &format!("{b}.ff2"))?,
            });
        }
        let enc_final = g.t("enc.final_norm.weight")?;
        let enc_dec_proj = g.w16(&["enc_dec_proj.weight".into()])?;
        let enc_hd = g.int(&format!("{e}head_dim"))? as usize;
        let enc_max = g.int(&format!("{e}max_position_embeddings"))? as usize;
        let (enc_cos, enc_sin) = rope_tables(g.f32(&format!("{e}rope_theta"))?, enc_hd, enc_max, dev)?;

        // ---- decoder ----
        let emb_q = g.qcpu("dec.embed.token.weight")?;
        let embed = emb_q.dequantize(&Device::Cpu)?.to_dtype(DType::F32)?.to_device(dev)?;
        let head = g.to_dev(emb_q)?;
        let dec_layers = g.int(&format!("{dd}n_layers"))? as usize;
        let mut dec = Vec::with_capacity(dec_layers);
        for i in 0..dec_layers {
            let b = format!("dec.blocks.{i}");
            dec.push(DecBlock {
                norm_self: g.t(&format!("{b}.norm_self.weight"))?,
                sqkv: g.proj(&[
                    format!("{b}.self_attn.q.weight"),
                    format!("{b}.self_attn.k.weight"),
                    format!("{b}.self_attn.v.weight"),
                ])?,
                so: g.lin(&format!("{b}.self_attn.out.weight"))?,
                sq_norm: g.t(&format!("{b}.self_attn.q_norm.weight"))?,
                sk_norm: g.t(&format!("{b}.self_attn.k_norm.weight"))?,
                norm_cross: g.t(&format!("{b}.norm_cross.weight"))?,
                cq: g.lin(&format!("{b}.cross_attn.q.weight"))?,
                ckv: g.w16(&[format!("{b}.cross_attn.k.weight"), format!("{b}.cross_attn.v.weight")])?,
                co: g.lin(&format!("{b}.cross_attn.out.weight"))?,
                cq_norm: g.t(&format!("{b}.cross_attn.q_norm.weight"))?,
                ck_norm: g.t(&format!("{b}.cross_attn.k_norm.weight"))?,
                norm_ff: g.t(&format!("{b}.norm_ff.weight"))?,
                ff: ffn(&mut g, &format!("{b}.ffn"), false)?,
            });
        }
        let dec_final = g.t("dec.final_norm.weight")?;
        let max_len = g.int("stt.cohere_v2.generation.max_length")? as usize;
        let dec_hd = g.int(&format!("{dd}head_dim"))? as usize;
        let (dec_cos, dec_sin) = rope_tables(g.f32(&format!("{dd}rope_theta"))?, dec_hd, max_len, dev)?;

        // ---- prompt / text ----
        let to_u32 = |v: Vec<i64>| v.into_iter().map(|x| x as u32).collect::<Vec<_>>();
        let styles = g
            .strs(&format!("{p}transcript_styles"))?
            .into_iter()
            .zip(to_u32(g.ints(&format!("{p}transcript_style_token_ids"))?))
            .collect();
        let languages = g
            .strs(&format!("{p}languages"))?
            .into_iter()
            .zip(to_u32(g.ints(&format!("{p}language_token_ids"))?))
            .collect();
        let detok = Detok::new(g.strs("tokenizer.ggml.tokens")?, g.ints("tokenizer.ggml.token_type")?);

        let dec_heads = g.int(&format!("{dd}n_heads"))? as usize;
        if g.int(&format!("{dd}cross_n_heads"))? as usize != dec_heads {
            bail!("cross heads != self heads");
        }
        let enc_heads = g.int(&format!("{e}n_heads"))? as usize;
        let dec_mv = (|| {
            let mut v = vec![];
            for b in &dec {
                v.push(DecMv {
                    sqkv: b.sqkv.groups.iter().map(mv_of).collect::<Option<_>>()?,
                    so: mv_of(&b.so)?,
                    cq: mv_of(&b.cq)?,
                    co: mv_of(&b.co)?,
                    gu: b.ff.gu.groups.iter().map(mv_of).collect::<Option<_>>()?,
                    down: mv_of(&b.ff.down)?,
                });
            }
            Some((v, mv_of(&head)?))
        })();
        Ok(Self {
            dev: dev.clone(),
            k,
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
            dd: g.int(&format!("{dd}d_model"))? as usize,
            dec_ff: g.int(&format!("{dd}d_ff"))? as usize,
            dec_heads,
            dec_kv_heads: g.int(&format!("{dd}n_kv_heads"))? as usize,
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
            weight_type,
            prof: Prof::new(),
            sprof: Prof::new_env("COHERE_SPROF"),
            nprof: Prof::new_env(""),
            dec_mv,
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

    // ---- kernel wrappers ----
    fn p(&self, t: &Tensor) -> Result<A> {
        Ok(A::P(self.k.ptr(t)?))
    }
    fn opt(&self, t: Option<&Tensor>) -> Result<A> {
        Ok(A::P(match t {
            Some(t) => self.k.ptr(t)?,
            None => 0,
        }))
    }
    /// Part `i` of a projection's outputs: (pointer, row stride).
    fn part(&self, outs: &[Tensor], proj: &Proj, i: usize) -> Result<(A, A)> {
        let (g, off, stride) = proj.parts[i];
        Ok((A::P(self.k.ptr(&outs[g])? + 4 * off as u64), A::I(stride as i32)))
    }
    #[allow(clippy::too_many_arguments)]
    fn add_rms(&self, x: &Tensor, y: Option<&Tensor>, yb: Option<&Tensor>, scale: f32, w: &Tensor, h: &Tensor, rows: usize, d: usize, eps: f32) -> Result<()> {
        let args = [self.p(x)?, self.opt(y)?, self.opt(yb)?, A::F(scale), self.p(w)?, self.p(h)?, A::P(0), A::I(d as i32), A::F(eps)];
        self.k.launch("add_rms", (rows as u32, 1, 1), 256, 0, &args)
    }
    /// add_rms with the normed output written as f16 (the encoder's GEMM input).
    #[allow(clippy::too_many_arguments)]
    fn add_rms16(&self, x: &Tensor, y: Option<&Tensor>, yb: Option<&Tensor>, scale: f32, w: &Tensor, h16: &Tensor, rows: usize, d: usize, eps: f32) -> Result<()> {
        let args = [self.p(x)?, self.opt(y)?, self.opt(yb)?, A::F(scale), self.p(w)?, A::P(0), self.p(h16)?, A::I(d as i32), A::F(eps)];
        self.k.launch("add_rms", (rows as u32, 1, 1), 256, 0, &args)
    }
    #[allow(clippy::too_many_arguments)]
    fn head_prep(&self, src: (A, A), n: usize, nh: usize, hd: usize, norm: Option<&Tensor>, eps: f32, rope: Option<(&Tensor, &Tensor, usize)>, dst: &Tensor, cap: usize, dst_pos0: usize) -> Result<()> {
        self.head_prep_p(src, n, nh, hd, norm, eps, rope, dst, cap, dst_pos0, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn head_prep_p(&self, src: (A, A), n: usize, nh: usize, hd: usize, norm: Option<&Tensor>, eps: f32, rope: Option<(&Tensor, &Tensor, usize)>, dst: &Tensor, cap: usize, dst_pos0: usize, posp: Option<&Tensor>) -> Result<()> {
        let (cs, sn, pos0) = match rope {
            Some((c, s, p)) => (self.p(c)?, self.p(s)?, p),
            None => (A::P(0), A::P(0), 0),
        };
        let args = [src.0, src.1, A::I(hd as i32), self.opt(norm)?, A::F(eps), cs, sn, A::I(pos0 as i32), self.p(dst)?, A::I(cap as i32), A::I(dst_pos0 as i32), self.opt(posp)?, A::I((cap > 1) as i32)];
        let block = hd.div_ceil(32).max(4) * 32; // one thread per dim (kernel limit 256)
        assert!(block <= 256, "head dim {hd} > 256");
        self.k.launch("head_prep", (n as u32, nh as u32, 1), block as u32, 0, &args)
    }
    #[allow(clippy::too_many_arguments)]
    fn attention(&self, q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor, nq: usize, nh: usize, nkv: usize, hd: usize, cap: usize, kv_len: usize, causal_past: i32) -> Result<()> {
        self.attention_p(q, k, v, out, nq, nh, nkv, hd, cap, kv_len, causal_past, None)
    }
    /// With `posp`, kv_len and causal_past are offsets added to the device-side position.
    #[allow(clippy::too_many_arguments)]
    fn attention_p(&self, q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor, nq: usize, nh: usize, nkv: usize, hd: usize, cap: usize, kv_len: usize, causal_past: i32, posp: Option<&Tensor>) -> Result<()> {
        self.attention_x(q, k, v, out, nq, nh, nkv, hd, cap, kv_len, causal_past, posp, false)
    }
    #[allow(clippy::too_many_arguments)]
    fn attention_x(&self, q: &Tensor, k: &Tensor, v: &Tensor, out: &Tensor, nq: usize, nh: usize, nkv: usize, hd: usize, cap: usize, kv_len: usize, causal_past: i32, posp: Option<&Tensor>, f16: bool) -> Result<()> {
        let scale = (hd as f64).powf(-0.5) as f32;
        let args = [self.p(q)?, self.p(k)?, self.p(v)?, self.p(out)?, A::I(nq as i32), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I(cap as i32), A::I(kv_len as i32), A::I(causal_past), A::F(scale), self.opt(posp)?, A::I(f16 as i32)];
        let block = if nq == 1 { 512 } else { 256 };
        let groups = block / (hd / 4);
        let rows = if posp.is_some() { cap } else { kv_len };
        let smem = (hd + ((rows + 3) & !3) + groups * hd) * 4;
        self.k.launch("attention", (nq as u32, nh as u32, 1), block as u32, smem as u32, &args)
    }
    /// out = down(silu(gate(h) + gb) * (up(h) + ub)) (+ down bias is left to the caller).
    fn ffn(&self, f: &Ffn, h: &Tensor, s: &Tensor, n: usize, width: usize) -> Result<Tensor> {
        let outs = f.gu.fwd(h)?;
        let (g, gs) = self.part(&outs, &f.gu, 0)?;
        let (u, us) = self.part(&outs, &f.gu, 1)?;
        let (gb, ub) = (self.opt(f.b.as_ref().map(|b| &b.0))?, self.opt(f.b.as_ref().map(|b| &b.1))?);
        self.k.launch1("swiglu", n * width, &[g, gs, u, us, gb, ub, self.p(s)?, A::I(n as i32), A::I(width as i32), A::I(0)])?;
        Ok(f.down.forward(s)?)
    }

    /// mel [n_mels, L] -> encoder output projected to the decoder width, f16 [1, T, D].
    /// Projections are f16 x f16 tensor-core GEMMs with f32 accumulation and f32 outputs; the
    /// residual stream and everything between the GEMMs stay f32.
    pub fn encode(&self, mel: &[f32], l: usize) -> Result<Tensor> {
        let (kk, f, c) = (&self.k, self.mel.n_mels, self.sub_c);
        let mel = Tensor::from_slice(mel, (f, l), &self.dev)?;
        let (mut h, mut w) = (sub_len(l), sub_len(f));
        let mut x = kk.empty((c, h, w))?;
        kk.launch1(
            "conv0_silu",
            c * h * w,
            &[self.p(&mel)?, self.p(&self.conv0_w)?, self.p(&self.conv0_b)?, self.p(&x)?, A::I(l as i32), A::I(f as i32), A::I(c as i32), A::I(h as i32), A::I(w as i32)],
        )?;
        for ((dw_w, dw_b), (pw_w, pw_b)) in self.dw.iter().zip(&self.pw) {
            let (h1, w1) = (sub_len(h), sub_len(w));
            let y = kk.empty((c, h1 * w1))?;
            kk.launch1(
                "dwconv2d_s2",
                c * h1 * w1,
                &[self.p(&x)?, self.p(dw_w)?, self.p(dw_b)?, self.p(&y)?, A::I(c as i32), A::I(h as i32), A::I(w as i32), A::I(h1 as i32), A::I(w1 as i32)],
            )?;
            let z = pw_w.matmul(&y)?;
            kk.launch1("bias_silu_rows", c * h1 * w1, &[self.p(&z)?, self.p(pw_b)?, A::I(c as i32), A::I((h1 * w1) as i32)])?;
            x = z;
            (h, w) = (h1, w1);
        }
        let t = h;
        let flat = kk.empty16((1, t, c * w))?;
        kk.launch1("sub_flatten", c * t * w, &[self.p(&x)?, self.p(&flat)?, A::I(c as i32), A::I(t as i32), A::I(w as i32), A::I(1)])?;
        let (d, ff, nh, hd, eps) = (self.d, self.d_ff, self.enc_heads, self.enc_hd, self.enc_eps);
        let x = kk.gemm16(&flat, t, &self.pre_out)?;
        let hb = kk.empty16((1, t, d))?;
        self.add_rms16(&x, None, Some(&self.pre_out_b), 1.0, &self.enc[0].norm_ff1, &hb, t, d, eps)?;
        self.prof.mark(&self.dev, "enc.subsample");

        let s = kk.empty16((1, t, ff))?;
        let (q, k, v) = (kk.empty((nh, t, hd))?, kk.empty((nh, t, hd))?, kk.empty((nh, t, hd))?);
        let att = kk.empty16((1, t, d))?;
        let g = kk.empty16((1, t, d))?;
        let rope = Some((&self.enc_cos, &self.enc_sin, 0));
        let ffn = |f: &Ffn16| -> Result<Tensor> {
            let gu = kk.gemm16(&hb, t, &f.gu)?; // [T, 2 ff]
            let base = kk.ptr(&gu)?;
            let st = A::I((2 * ff) as i32);
            kk.launch1(
                "swiglu",
                t * ff,
                &[A::P(base), A::I((2 * ff) as i32), A::P(base + 4 * ff as u64), st, self.p(&f.b.0)?, self.p(&f.b.1)?, self.p(&s)?, A::I(t as i32), A::I(ff as i32), A::I(1)],
            )?;
            kk.gemm16(&s, t, &f.down)
        };
        for (bi, b) in self.enc.iter().enumerate() {
            // x += 0.5 * FFN1(h)
            let y = ffn(&b.ff1)?;
            self.add_rms16(&x, Some(&y), Some(&b.ff1.b.2), self.ffn_scale, &b.norm_attn, &hb, t, d, eps)?;
            self.prof.mark(&self.dev, "enc.ff1");
            // x += attn(h)
            let qkv = kk.gemm16(&hb, t, &b.qkv)?; // [T, 3d]
            let base = kk.ptr(&qkv)?;
            let part = |i: usize| (A::P(base + 4 * (i * d) as u64), A::I((3 * d) as i32));
            self.head_prep(part(0), t, nh, hd, Some(&b.q_norm), eps, rope, &q, t, 0)?;
            self.head_prep(part(1), t, nh, hd, Some(&b.k_norm), eps, rope, &k, t, 0)?;
            self.head_prep(part(2), t, nh, hd, None, eps, None, &v, t, 0)?;
            self.attention_x(&q, &k, &v, &att, t, nh, nh, hd, t, t, -1, None, true)?;
            let y = kk.gemm16(&att, t, &b.o)?;
            self.add_rms16(&x, Some(&y), Some(&b.o_b), 1.0, &b.norm_conv, &hb, t, d, eps)?;
            self.prof.mark(&self.dev, "enc.attn");
            // x += conv(h)
            let cc = kk.gemm16(&hb, t, &b.pw1)?;
            kk.launch1(
                "glu_dwconv_bn_silu",
                t * d,
                &[self.p(&cc)?, self.p(&b.pw1_b)?, self.p(&b.dw_w)?, self.p(&b.dw_b)?, self.p(&b.bn_alpha)?, self.p(&b.bn_beta)?, self.p(&g)?, A::I(t as i32), A::I(d as i32), A::I(self.conv_k as i32), A::I(1)],
            )?;
            let y = kk.gemm16(&g, t, &b.pw2)?;
            self.add_rms16(&x, Some(&y), Some(&b.pw2_b), 1.0, &b.norm_ff2, &hb, t, d, eps)?;
            self.prof.mark(&self.dev, "enc.conv");
            // x += 0.5 * FFN2(h), then the next block's first norm (or the final norm)
            let y = ffn(&b.ff2)?;
            let next = self.enc.get(bi + 1).map(|nb| &nb.norm_ff1).unwrap_or(&self.enc_final);
            self.add_rms16(&x, Some(&y), Some(&b.ff2.b.2), self.ffn_scale, next, &hb, t, d, eps)?;
            self.prof.mark(&self.dev, "enc.ff2");
        }
        let out = kk.gemm16(&hb, t, &self.enc_dec_proj)?.to_dtype(DType::F16)?;
        self.prof.mark(&self.dev, "enc.final");
        Ok(out)
    }

    /// Greedy decode over the encoder output; returns the generated ids (no prompt, no eos).
    /// Greedy decoding of at most `max_new` tokens (eos excluded).
    pub fn decode(&self, enc: &Tensor, prompt: &[u32], max_new: usize) -> Result<Vec<u32>> {
        let kk = &self.k;
        let (nh, nkv, hd, dm, eps) = (self.dec_heads, self.dec_kv_heads, self.dec_hd, self.dd, self.dec_eps);
        let t_enc = enc.dim(1)?;
        let cap = self.max_len;

        // Cross K/V once per utterance; self K/V caches [nkv][cap][hd] per layer.
        let mut cross = Vec::with_capacity(self.dec.len());
        let mut cache = Vec::with_capacity(self.dec.len());
        for b in &self.dec {
            let (ck, cv) = (kk.empty((nh, t_enc, hd))?, kk.empty((nh, t_enc, hd))?);
            let kv = kk.gemm16(enc, t_enc, &b.ckv)?; // [T, 2 H hd]
            let base = kk.ptr(&kv)?;
            let stride = A::I((2 * nh * hd) as i32);
            self.head_prep((A::P(base), stride), t_enc, nh, hd, Some(&b.ck_norm), eps, None, &ck, t_enc, 0)?;
            let stride = A::I((2 * nh * hd) as i32);
            self.head_prep((A::P(base + 4 * (nh * hd) as u64), stride), t_enc, nh, hd, None, eps, None, &cv, t_enc, 0)?;
            cross.push((ck, cv));
            cache.push((kk.empty((nkv, cap, hd))?, kk.empty((nkv, cap, hd))?));
        }
        self.prof.mark(&self.dev, "dec.cross_kv");

        // Prefill, then single-token steps that read the previous argmax straight from the GPU.
        // The host checks for eos every `chunk` steps; steps past eos are discarded.
        let chunk = 2; // eos checked every 2 steps: fastest in the Dec 10 ablation (1 ties, 4+ slower)
        let prompt_ids = Tensor::new(prompt, &self.dev)?;
        let bufs = |n: usize| -> Result<StepBufs> {
            Ok(StepBufs {
                x: kk.empty((1, n, dm))?,
                h: kk.empty((1, n, dm))?,
                q: kk.empty((nh, n, hd))?,
                att: kk.empty((1, n, nh * hd))?,
                s: kk.empty((1, n, self.dec_ff))?,
            })
        };
        let n0 = prompt.len();
        let limit = cap.min(n0 + max_new); // sequence length at which decoding stops
        let am = self.dec_step(&prompt_ids, n0, 0, &bufs(n0)?, &cache, &cross, t_enc)?;
        if self.dec_mv.is_some() && std::env::var_os("COHERE_NO_GRAPH").is_none() {
            let last = am.flatten_all()?.narrow(0, n0 - 1, 1)?;
            return self.decode_graph(&last, n0, limit, &cache, &cross, t_enc, chunk);
        }
        let mut last = am.flatten_all()?.narrow(0, n0 - 1, 1)?;
        let one = bufs(1)?;
        let mut past = n0;
        let mut pending = vec![last.clone()];
        let mut out = Vec::new();
        loop {
            let stop = past + 1 >= limit;
            if pending.len() >= chunk || stop {
                let ids = Tensor::cat(&pending, 0)?.to_vec1::<u32>()?;
                pending.clear();
                let mut done = stop;
                for id in ids {
                    if id == self.eos {
                        done = true;
                        break;
                    }
                    out.push(id);
                }
                if done {
                    break;
                }
            }
            last = self.dec_step(&last, 1, past, &one, &cache, &cross, t_enc)?.flatten_all()?;
            self.prof.mark(&self.dev, "dec.step");
            pending.push(last.clone());
            past += 1;
        }
        out.truncate(limit.saturating_sub(n0));
        Ok(out)
    }

    /// Matrix-vector product through candle's MMVQ kernels: input quantized to q8_1 into `scratch`.
    fn mmv(&self, m: &Mv, x: u64, out: u64, scratch: u64) -> Result<()> {
        let kp = m.k.div_ceil(512) * 512;
        let stream = self.k.stream().cu_stream() as *mut c_void;
        unsafe {
            candle_core::cuda::kernels::ffi::launch_mmvq_gguf_quantize_q8_1_f32(x as *const c_void, scratch as *mut c_void, m.k as i32, kp as i32, 1, stream);
            launcher_f32(m.dtype)(m.w as *const c_void, scratch as *const c_void, out as *mut c_void, m.k as i32, m.rows as i32, (kp / 32) as i32, m.rows as i32, 1, stream);
        }
        Ok(())
    }

    /// Single-token decode steps as one CUDA graph per utterance, replayed until eos. The token,
    /// its position and the generated ids live on the device; the host reads them every `chunk`.
    #[allow(clippy::too_many_arguments)]
    fn decode_graph(&self, last: &Tensor, n0: usize, limit: usize, cache: &[(Tensor, Tensor)], cross: &[(Tensor, Tensor)], t_enc: usize, chunk: usize) -> Result<Vec<u32>> {
        let kk = &self.k;
        let (mvs, head_mv) = self.dec_mv.as_ref().unwrap();
        let (nh, hd, dm, cap) = (self.dec_heads, self.dec_hd, self.dd, self.max_len);
        let max_k = mvs.iter().flat_map(|m| [m.so.k, m.cq.k, m.co.k, m.down.k]).chain([head_mv.k]).max().unwrap();
        let outs = |ms: &[Mv]| ms.iter().map(|m| kk.empty((1, 1, m.rows))).collect::<Result<Vec<_>>>();
        let gb = GraphBufs {
            tok: kk.empty_u32(1)?,
            hist: kk.empty_u32(cap)?,
            pos: kk.empty_u32(1)?,
            st: StepBufs {
                x: kk.empty((1, 1, dm))?,
                h: kk.empty((1, 1, dm))?,
                q: kk.empty((nh, 1, hd))?,
                att: kk.empty((1, 1, nh * hd))?,
                s: kk.empty((1, 1, self.dec_ff))?,
            },
            y: kk.empty((1, 1, dm))?,
            cq: kk.empty((1, 1, nh * hd))?,
            qkv: mvs.iter().map(|m| outs(&m.sqkv)).collect::<Result<_>>()?,
            gu: mvs.iter().map(|m| outs(&m.gu)).collect::<Result<_>>()?,
            logits: kk.empty(head_mv.rows)?,
            scratch: kk.empty(max_k.div_ceil(512) * 512 / 32 * 36 / 4 + 64)?,
        };
        kk.launch("seed", (1, 1, 1), 1, 0, &[self.p(last)?, self.p(&gb.tok)?, self.p(&gb.hist)?, self.p(&gb.pos)?, A::I(n0 as i32)])?;

        let stream = kk.stream().clone();
        stream.begin_capture(candle_core::cuda::cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let r = self.graph_step(&gb, mvs, head_mv, cache, cross, t_enc, n0);
        let graph = stream.end_capture(candle_core::cuda::cudarc::driver::sys::CUgraphInstantiate_flags(0))?;
        r?;
        let graph = graph.context("empty graph")?;

        let mut out = Vec::new();
        let mut past = n0; // tokens in the KV cache
        let mut seen = 0; // hist entries already read (hist[0] comes from the prefill)
        loop {
            let n = chunk.min(limit - 1 - past.min(limit - 1));
            for _ in 0..n {
                graph.launch()?;
            }
            past += n;
            let have = past - n0 + 1;
            let ids = gb.hist.narrow(0, seen, have - seen)?.to_vec1::<u32>()?;
            seen = have;
            let mut done = past + 1 >= limit;
            for id in ids {
                if id == self.eos {
                    done = true;
                    break;
                }
                out.push(id);
            }
            if done {
                out.truncate(limit - n0);
                return Ok(out);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn graph_step(&self, gb: &GraphBufs, mvs: &[DecMv], head_mv: &Mv, cache: &[(Tensor, Tensor)], cross: &[(Tensor, Tensor)], t_enc: usize, _n0: usize) -> Result<()> {
        let kk = &self.k;
        let (nh, nkv, hd, dm, eps, cap) = (self.dec_heads, self.dec_kv_heads, self.dec_hd, self.dd, self.dec_eps, self.max_len);
        let StepBufs { x, h, q, att, s } = &gb.st;
        let sc = kk.ptr(&gb.scratch)?;
        let pos = Some(&gb.pos);
        kk.launch(
            "embed_rms",
            (1, 1, 1),
            256,
            0,
            &[self.p(&self.embed)?, self.p(&gb.tok)?, self.p(x)?, self.p(&self.dec[0].norm_self)?, self.p(h)?, A::I(dm as i32), A::F(eps)],
        )?;
        let rope = Some((&self.dec_cos, &self.dec_sin, 0));
        for (li, (b, m)) in self.dec.iter().zip(mvs).enumerate() {
            let (kc, vc) = &cache[li];
            let qkv = &gb.qkv[li];
            for (mv, o) in m.sqkv.iter().zip(qkv) {
                self.mmv(mv, kk.ptr(h)?, kk.ptr(o)?, sc)?;
            }
            self.head_prep_p(self.part(qkv, &b.sqkv, 0)?, 1, nh, hd, Some(&b.sq_norm), eps, rope, q, 1, 0, pos)?;
            self.head_prep_p(self.part(qkv, &b.sqkv, 1)?, 1, nkv, hd, Some(&b.sk_norm), eps, rope, kc, cap, 0, pos)?;
            self.head_prep_p(self.part(qkv, &b.sqkv, 2)?, 1, nkv, hd, None, eps, None, vc, cap, 0, pos)?;
            self.attention_p(q, kc, vc, att, 1, nh, nkv, hd, cap, 1, 0, pos)?;
            self.mmv(&m.so, kk.ptr(att)?, kk.ptr(&gb.y)?, sc)?;
            self.add_rms(x, Some(&gb.y), None, 1.0, &b.norm_cross, h, 1, dm, eps)?;
            self.mmv(&m.cq, kk.ptr(h)?, kk.ptr(&gb.cq)?, sc)?;
            self.head_prep((self.p(&gb.cq)?, A::I((nh * hd) as i32)), 1, nh, hd, Some(&b.cq_norm), eps, None, q, 1, 0)?;
            let (ck, cv) = &cross[li];
            self.attention(q, ck, cv, att, 1, nh, nh, hd, t_enc, t_enc, -1)?;
            self.mmv(&m.co, kk.ptr(att)?, kk.ptr(&gb.y)?, sc)?;
            self.add_rms(x, Some(&gb.y), None, 1.0, &b.norm_ff, h, 1, dm, eps)?;
            let gu = &gb.gu[li];
            for (mv, o) in m.gu.iter().zip(gu) {
                self.mmv(mv, kk.ptr(h)?, kk.ptr(o)?, sc)?;
            }
            let (g, gs) = self.part(gu, &b.ff.gu, 0)?;
            let (u, us) = self.part(gu, &b.ff.gu, 1)?;
            kk.launch1("swiglu", self.dec_ff, &[g, gs, u, us, A::P(0), A::P(0), self.p(s)?, A::I(1), A::I(self.dec_ff as i32), A::I(0)])?;
            self.mmv(&m.down, kk.ptr(s)?, kk.ptr(&gb.y)?, sc)?;
            let next = self.dec.get(li + 1).map(|nb| &nb.norm_self).unwrap_or(&self.dec_final);
            self.add_rms(x, Some(&gb.y), None, 1.0, next, h, 1, dm, eps)?;
        }
        self.mmv(head_mv, kk.ptr(h)?, kk.ptr(&gb.logits)?, sc)?;
        kk.launch(
            "argmax_step",
            (1, 1, 1),
            1024,
            0,
            &[self.p(&gb.logits)?, A::I(head_mv.rows as i32), self.p(&gb.tok)?, self.p(&gb.hist)?, self.p(&gb.pos)?, A::I(_n0 as i32)],
        )?;
        Ok(())
    }

    /// One decoder pass over `n` tokens at positions past.. (ids: u32 [n] on the device);
    /// returns the argmax ids [1, n].
    #[allow(clippy::too_many_arguments)]
    fn dec_step(&self, ids: &Tensor, n: usize, past: usize, bf: &StepBufs, cache: &[(Tensor, Tensor)], cross: &[(Tensor, Tensor)], t_enc: usize) -> Result<Tensor> {
        let kk = &self.k;
        let (nh, nkv, hd, dm, eps, cap) = (self.dec_heads, self.dec_kv_heads, self.dec_hd, self.dd, self.dec_eps, self.max_len);
        let StepBufs { x, h, q, att, s } = bf;
        let st = if n == 1 { &self.sprof } else { &self.nprof };
        st.mark(&self.dev, "idle");
        kk.launch(
            "embed_rms",
            (n as u32, 1, 1),
            256,
            0,
            &[self.p(&self.embed)?, self.p(ids)?, self.p(x)?, self.p(&self.dec[0].norm_self)?, self.p(h)?, A::I(dm as i32), A::F(eps)],
        )?;
        let rope = Some((&self.dec_cos, &self.dec_sin, past));
        st.mark(&self.dev, "s.embed");
        for (li, b) in self.dec.iter().enumerate() {
            let (kc, vc) = &cache[li];
            // self-attention
            let qkv = b.sqkv.fwd(h)?;
            st.mark(&self.dev, "s.self_qkv_mm");
            self.head_prep(self.part(&qkv, &b.sqkv, 0)?, n, nh, hd, Some(&b.sq_norm), eps, rope, q, n, 0)?;
            self.head_prep(self.part(&qkv, &b.sqkv, 1)?, n, nkv, hd, Some(&b.sk_norm), eps, rope, kc, cap, past)?;
            self.head_prep(self.part(&qkv, &b.sqkv, 2)?, n, nkv, hd, None, eps, None, vc, cap, past)?;
            st.mark(&self.dev, "s.self_prep");
            self.attention(q, kc, vc, att, n, nh, nkv, hd, cap, past + n, past as i32)?;
            st.mark(&self.dev, "s.self_attn");
            let y = b.so.forward(att)?;
            st.mark(&self.dev, "s.self_o_mm");
            self.add_rms(x, Some(&y), None, 1.0, &b.norm_cross, h, n, dm, eps)?;
            st.mark(&self.dev, "s.add_rms");
            // cross-attention
            let cq = b.cq.forward(h)?;
            st.mark(&self.dev, "s.cross_q_mm");
            self.head_prep((self.p(&cq)?, A::I((nh * hd) as i32)), n, nh, hd, Some(&b.cq_norm), eps, None, q, n, 0)?;
            st.mark(&self.dev, "s.cross_prep");
            let (ck, cv) = &cross[li];
            self.attention(q, ck, cv, att, n, nh, nh, hd, t_enc, t_enc, -1)?;
            st.mark(&self.dev, "s.cross_attn");
            let y = b.co.forward(att)?;
            st.mark(&self.dev, "s.cross_o_mm");
            self.add_rms(x, Some(&y), None, 1.0, &b.norm_ff, h, n, dm, eps)?;
            st.mark(&self.dev, "s.add_rms");
            // MLP
            let y = self.ffn(&b.ff, h, s, n, self.dec_ff)?;
            st.mark(&self.dev, "s.mlp");
            let next = self.dec.get(li + 1).map(|nb| &nb.norm_self).unwrap_or(&self.dec_final);
            self.add_rms(x, Some(&y), None, 1.0, next, h, n, dm, eps)?;
            st.mark(&self.dev, "s.add_rms");
        }
        let lg = self.head.forward(h)?;
        st.mark(&self.dev, "s.head_mm");
        let am = lg.argmax(D::Minus1)?;
        st.mark(&self.dev, "s.argmax");
        Ok(am)
    }

    pub fn transcribe(&self, pcm: &[f32], prompt: &[u32]) -> Result<(String, Timing)> {
        self.prof.mark(&self.dev, "idle");
        let (mel, l) = self.mel.compute(pcm);
        self.prof.mark(&self.dev, "mel");
        let t0 = std::time::Instant::now();
        let enc = self.encode(&mel, l)?;
        self.dev.synchronize()?;
        let t1 = std::time::Instant::now();
        let ids = self.decode(&enc, prompt, crate::chunk::max_new_tokens(pcm.len(), prompt.len(), self.max_len))?;
        let t2 = std::time::Instant::now();
        let text = self.detok.decode(&ids);
        Ok((
            text,
            Timing {
                encode_ms: (t1 - t0).as_secs_f64() * 1e3,
                decode_ms: (t2 - t1).as_secs_f64() * 1e3,
                n_tokens: ids.len(),
            },
        ))
    }
}
