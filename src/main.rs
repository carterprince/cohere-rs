//! cohere-rs: Cohere Transcribe 2 GGUF inference on candle + CUDA (feature `cuda`), on our own
//! Vulkan kernels (feature `vk`), or through transcribe.cpp's Vulkan backend (feature `vulkan`;
//! with both Vulkan features, `--ggml` picks transcribe.cpp).
//!
//! usage: cohere-rs -m MODEL.gguf [--style verbatim|clean] [-l LANG|auto] [--cpu] [--repeat N] WAV...
//!        cohere-rs daemon -m MODEL.gguf [--style S] [-l LANG]   (push-to-talk dictation, see daemon.rs)
//! Prints one JSON line per file.

#[cfg(all(feature = "cuda", any(feature = "vulkan", feature = "vk")))]
compile_error!("the `cuda` feature excludes `vulkan` and `vk`");
#[cfg(not(any(feature = "cuda", feature = "vulkan", feature = "vk")))]
compile_error!("enable the `cuda`, `vk` or `vulkan` feature");

mod daemon;
#[cfg(feature = "vk")]
mod vk;
#[cfg(feature = "cuda")]
mod kern;
#[cfg(any(feature = "cuda", feature = "vk"))]
mod mel;
#[cfg(feature = "cuda")]
mod model;
#[cfg(any(feature = "cuda", feature = "vk"))]
mod text;

use anyhow::{bail, Context, Result};
use std::path::PathBuf;

fn read_wav(path: &PathBuf) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = r.spec();
    if spec.sample_rate != 16000 || spec.channels != 1 {
        bail!("{}: need 16 kHz mono, got {} Hz x {}", path.display(), spec.sample_rate, spec.channels);
    }
    Ok(match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
        hound::SampleFormat::Int => {
            let scale = (1i64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>().map(|s| s.map(|v| v as f32 / scale)).collect::<Result<_, _>>()?
        }
    })
}

fn main() -> Result<()> {
    #[cfg(feature = "vk")]
    if std::env::args().nth(1).as_deref() == Some("vkbench") {
        return vk::bench::main();
    }
    let mut args = std::env::args().skip(1);
    let (mut model, mut style, mut lang, mut cpu, mut repeat, mut files, mut daemon, mut dry_run) =
        (None, "verbatim".to_string(), Some("en".to_string()), false, 1usize, vec![], false, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" | "--model" => model = args.next().map(PathBuf::from),
            "--style" => style = args.next().context("--style needs a value")?,
            "-l" | "--language" => lang = args.next().filter(|l| l != "auto"),
            "--cpu" => cpu = true,
            "daemon" => daemon = true,
            "--dry-run" => dry_run = true,
            "--ggml" => {
                #[cfg(not(feature = "vulkan"))]
                bail!("--ggml needs the `vulkan` feature");
                #[cfg(feature = "vulkan")]
                unsafe {
                    std::env::set_var("COHERE_GGML", "1")
                };
            }
            "--repeat" => repeat = args.next().context("--repeat needs a value")?.parse()?,
            _ => files.push(PathBuf::from(a)),
        }
    }
    let model = model.context("usage: cohere-rs -m MODEL.gguf [--style S] [-l LANG] [--cpu] [--repeat N] WAV...")?;
    #[cfg(feature = "vk")]
    if std::env::var_os("COHERE_GGML").is_none() {
        return run_vk(model, style, lang, repeat, files, daemon, dry_run);
    }
    run(model, style, lang, cpu, repeat, files, daemon, dry_run)
}

#[cfg(all(feature = "vk", not(feature = "vulkan")))]
#[allow(clippy::too_many_arguments)]
fn run(_: PathBuf, _: String, _: Option<String>, _: bool, _: usize, _: Vec<PathBuf>, _: bool, _: bool) -> Result<()> {
    unreachable!()
}

#[cfg(feature = "vk")]
fn run_vk(model: PathBuf, style: String, lang: Option<String>, repeat: usize, files: Vec<PathBuf>, daemon: bool, dry_run: bool) -> Result<()> {
    let t0 = std::time::Instant::now();
    let m = vk::engine::Engine::load(&model)?;
    eprintln!("loaded {} in {:.0} ms (device: {})", model.display(), t0.elapsed().as_secs_f64() * 1e3, m.device_name);
    let prompt = m.prompt(&style, lang.as_deref())?;
    if daemon {
        return daemon::main(&mut |pcm| Ok(m.transcribe(pcm, &prompt)?.0), dry_run);
    }
    for f in &files {
        let pcm = read_wav(f)?;
        for _ in 0..repeat {
            let t = std::time::Instant::now();
            let (text, tm) = m.transcribe(&pcm, &prompt)?;
            let total = t.elapsed().as_secs_f64() * 1e3;
            println!(
                "{}",
                serde_json::json!({
                    "file": f.display().to_string(),
                    "text": text,
                    "audio_s": pcm.len() as f64 / 16000.0,
                    "total_ms": total,
                    "encode_ms": tm.encode_ms,
                    "decode_ms": tm.decode_ms,
                    "n_tokens": tm.n_tokens,
                })
            );
        }
    }
    m.ctx.print_prof();
    Ok(())
}

#[cfg(feature = "vulkan")]
#[allow(clippy::too_many_arguments)]
fn run(model: PathBuf, style: String, lang: Option<String>, cpu: bool, repeat: usize, files: Vec<PathBuf>, daemon: bool, dry_run: bool) -> Result<()> {
    use transcribe_cpp as tc;
    tc::disable_logging();
    let t0 = std::time::Instant::now();
    let backend = if cpu { tc::Backend::Cpu } else { tc::Backend::Auto };
    let m = tc::Model::load_with(&model, &tc::ModelOptions { backend, ..Default::default() }).map_err(|e| anyhow::anyhow!("{e}"))?;
    let mut session = m.session().map_err(|e| anyhow::anyhow!("{e}"))?;
    let gpus: Vec<String> = tc::devices().into_iter().map(|d| d.description).collect();
    eprintln!("loaded {} in {:.0} ms (devices: {})", model.display(), t0.elapsed().as_secs_f64() * 1e3, gpus.join(", "));
    let opts = tc::RunOptions {
        language: lang,
        transcript_style: if style == "clean" { tc::TranscriptStyle::Clean } else { tc::TranscriptStyle::Verbatim },
        ..Default::default()
    };
    let mut run = |pcm: &[f32]| -> Result<tc::Transcript> { session.run(pcm, &opts).map_err(|e| anyhow::anyhow!("{e}")) };
    if daemon {
        return daemon::main(&mut |pcm| Ok(run(pcm)?.text.trim().to_string()), dry_run);
    }
    for f in &files {
        let pcm = read_wav(f)?;
        for _ in 0..repeat {
            let t = std::time::Instant::now();
            let tr = run(&pcm)?;
            let total = t.elapsed().as_secs_f64() * 1e3;
            println!(
                "{}",
                serde_json::json!({
                    "file": f.display().to_string(),
                    "text": tr.text.trim(),
                    "audio_s": pcm.len() as f64 / 16000.0,
                    "total_ms": total,
                    "mel_ms": tr.timings.mel_ms,
                    "encode_ms": tr.timings.encode_ms,
                    "decode_ms": tr.timings.decode_ms,
                })
            );
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run(model: PathBuf, style: String, lang: Option<String>, cpu: bool, repeat: usize, files: Vec<PathBuf>, daemon: bool, dry_run: bool) -> Result<()> {
    use candle_core::Device;
    let dev = if cpu { Device::Cpu } else { Device::new_cuda(0)? };

    let t0 = std::time::Instant::now();
    let m = model::Model::load(&model, &dev)?;
    dev.synchronize()?;
    eprintln!("loaded {} ({}) in {:.0} ms", model.display(), m.weight_type, t0.elapsed().as_secs_f64() * 1e3);
    let prompt = m.prompt(&style, lang.as_deref())?;
    if daemon {
        return daemon::main(&mut |pcm| Ok(m.transcribe(pcm, &prompt)?.0), dry_run);
    }

    for f in &files {
        let pcm = read_wav(f)?;
        for _ in 0..repeat {
            let t = std::time::Instant::now();
            let (text, tm) = m.transcribe(&pcm, &prompt)?;
            let total = t.elapsed().as_secs_f64() * 1e3;
            println!(
                "{}",
                serde_json::json!({
                    "file": f.display().to_string(),
                    "text": text,
                    "audio_s": pcm.len() as f64 / 16000.0,
                    "total_ms": total,
                    "encode_ms": tm.encode_ms,
                    "decode_ms": tm.decode_ms,
                    "n_tokens": tm.n_tokens,
                })
            );
        }
    }
    if std::env::var_os("COHERE_PROF").is_some() {
        let n = (files.len() * repeat) as f64;
        for (k, v) in m.prof.acc.borrow().iter().filter(|(k, _)| *k != "idle") {
            eprintln!("{k:14} {:7.2} ms/clip", v / n);
        }
    }
    if std::env::var_os("COHERE_SPROF").is_some() {
        let acc = m.sprof.acc.borrow();
        let n = acc.iter().find(|(k, _)| *k == "s.argmax").map(|_| 1.0).unwrap_or(1.0);
        let total: f64 = acc.iter().filter(|(k, _)| *k != "idle").map(|(_, v)| v).sum();
        for (k, v) in acc.iter().filter(|(k, _)| *k != "idle") {
            eprintln!("{k:14} {:6.1}%  {:8.1} ms total", 100.0 * v / total, v / n);
        }
    }
    Ok(())
}
