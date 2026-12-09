//! cohere-rs: Cohere Transcribe 2 GGUF inference on candle + CUDA.
//!
//! usage: cohere-rs -m MODEL.gguf [--style verbatim|clean] [-l LANG|auto] [--cpu] [--repeat N] WAV...
//!        cohere-rs daemon -m MODEL.gguf [--style S] [-l LANG]   (push-to-talk dictation, see daemon.rs)
//! Prints one JSON line per file.

mod daemon;
mod kern;
mod mel;
mod model;
mod text;

use anyhow::{bail, Context, Result};
use candle_core::Device;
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
            "--repeat" => repeat = args.next().context("--repeat needs a value")?.parse()?,
            _ => files.push(PathBuf::from(a)),
        }
    }
    let model = model.context("usage: cohere-rs -m MODEL.gguf [--style S] [-l LANG] [--cpu] [--repeat N] WAV...")?;
    let dev = if cpu { Device::Cpu } else { Device::new_cuda(0)? };

    let t0 = std::time::Instant::now();
    let m = model::Model::load(&model, &dev)?;
    dev.synchronize()?;
    eprintln!("loaded {} ({}) in {:.0} ms", model.display(), m.weight_type, t0.elapsed().as_secs_f64() * 1e3);
    let prompt = m.prompt(&style, lang.as_deref())?;
    if daemon {
        return daemon::main(&m, &prompt, dry_run);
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
