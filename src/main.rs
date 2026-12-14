//! cohere-rs: Cohere Transcribe 2 GGUF inference on candle + CUDA (feature `cuda`) or on our own
//! Vulkan kernels (feature `vk`).
//!
//! usage: cohere-rs -m MODEL.gguf [--style verbatim|clean] [-l LANG|auto] [--repeat N] WAV...
//!        cohere-rs daemon -m MODEL.gguf [--style S] [-l LANG]   (push-to-talk dictation, see daemon.rs)
//!        cohere-rs splits -m MODEL.gguf WAV...   (print the long-audio chunk ranges, see chunk.rs)
//! Prints one JSON line per file.

#[cfg(all(feature = "cuda", feature = "vk"))]
compile_error!("the `cuda` and `vk` features are exclusive");
#[cfg(not(any(feature = "cuda", feature = "vk")))]
compile_error!("enable the `cuda` or `vk` feature");

#[cfg(any(feature = "cuda", feature = "vk"))]
mod chunk;
mod daemon;
#[cfg(any(feature = "cuda", feature = "vk"))]
mod letters;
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
    let (mut model, mut style, mut lang, mut repeat, mut files, mut daemon, mut dry_run) =
        (None, "verbatim".to_string(), Some("en".to_string()), 1usize, vec![], false, false);
    let mut splits = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" | "--model" => model = args.next().map(PathBuf::from),
            "--style" => style = args.next().context("--style needs a value")?,
            "-l" | "--language" => lang = args.next().filter(|l| l != "auto"),
            "daemon" => daemon = true,
            "splits" => splits = true,
            "--dry-run" => dry_run = true,
            "--repeat" => repeat = args.next().context("--repeat needs a value")?.parse()?,
            _ => files.push(PathBuf::from(a)),
        }
    }
    let model = model.context("usage: cohere-rs -m MODEL.gguf [--style S] [-l LANG] [--repeat N] WAV...")?;
    if splits {
        let ch = chunk::Chunker::from_gguf(&model)?;
        for f in &files {
            let pcm = read_wav(f)?;
            println!("{}", serde_json::json!({"file": f.display().to_string(), "n": pcm.len(), "ranges": ch.ranges(&pcm)}));
        }
        return Ok(());
    }
    #[cfg(feature = "vk")]
    {
        run_vk(model, style, lang, repeat, files, daemon, dry_run)
    }
    #[cfg(feature = "cuda")]
    run(model, style, lang, repeat, files, daemon, dry_run)
}

#[cfg(feature = "vk")]
fn run_vk(model: PathBuf, style: String, lang: Option<String>, repeat: usize, files: Vec<PathBuf>, daemon: bool, dry_run: bool) -> Result<()> {
    let t0 = std::time::Instant::now();
    let m = vk::engine::Engine::load(&model)?;
    eprintln!("loaded {} in {:.0} ms (device: {}, weights {:.0} MiB)", model.display(), t0.elapsed().as_secs_f64() * 1e3, m.device_name, m.weight_mib);
    let prompt = m.prompt(&style, lang.as_deref())?;
    let ch = chunk::Chunker::from_gguf(&model)?;
    let lang = lang.as_deref();
    if daemon {
        return daemon::main(&mut |pcm| Ok(ch.transcribe(pcm, lang, |c| m.transcribe(c, &prompt))?.0), dry_run);
    }
    for f in &files {
        let pcm = read_wav(f)?;
        for _ in 0..repeat {
            let t = std::time::Instant::now();
            let (text, tms) = ch.transcribe(&pcm, lang, |c| m.transcribe(c, &prompt))?;
            let total = t.elapsed().as_secs_f64() * 1e3;
            let (encode_ms, decode_ms, n_tokens) =
                tms.iter().fold((0.0, 0.0, 0), |a, t| (a.0 + t.encode_ms, a.1 + t.decode_ms, a.2 + t.n_tokens));
            println!(
                "{}",
                serde_json::json!({
                    "file": f.display().to_string(),
                    "text": text,
                    "audio_s": pcm.len() as f64 / 16000.0,
                    "total_ms": total,
                    "chunks": tms.len(),
                    "encode_ms": encode_ms,
                    "decode_ms": decode_ms,
                    "n_tokens": n_tokens,
                })
            );
        }
    }
    m.ctx.print_prof();
    Ok(())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run(model: PathBuf, style: String, lang: Option<String>, repeat: usize, files: Vec<PathBuf>, daemon: bool, dry_run: bool) -> Result<()> {
    use candle_core::Device;
    let dev = Device::new_cuda(0)?;

    let t0 = std::time::Instant::now();
    let m = model::Model::load(&model, &dev)?;
    dev.synchronize()?;
    eprintln!("loaded {} ({}) in {:.0} ms", model.display(), m.weight_type, t0.elapsed().as_secs_f64() * 1e3);
    let prompt = m.prompt(&style, lang.as_deref())?;
    let ch = chunk::Chunker::from_gguf(&model)?;
    let lang = lang.as_deref();
    if daemon {
        return daemon::main(&mut |pcm| Ok(ch.transcribe(pcm, lang, |c| m.transcribe(c, &prompt))?.0), dry_run);
    }

    for f in &files {
        let pcm = read_wav(f)?;
        for _ in 0..repeat {
            let t = std::time::Instant::now();
            let (text, tms) = ch.transcribe(&pcm, lang, |c| m.transcribe(c, &prompt))?;
            let total = t.elapsed().as_secs_f64() * 1e3;
            let (encode_ms, decode_ms, n_tokens) =
                tms.iter().fold((0.0, 0.0, 0), |a, t| (a.0 + t.encode_ms, a.1 + t.decode_ms, a.2 + t.n_tokens));
            println!(
                "{}",
                serde_json::json!({
                    "file": f.display().to_string(),
                    "text": text,
                    "audio_s": pcm.len() as f64 / 16000.0,
                    "total_ms": total,
                    "chunks": tms.len(),
                    "encode_ms": encode_ms,
                    "decode_ms": decode_ms,
                    "n_tokens": n_tokens,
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
