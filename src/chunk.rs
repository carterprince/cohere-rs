//! Long audio, exactly as the reference (Transformers `CohereAsrFeatureExtractor` +
//! `CohereAsrV2Processor.decode`) handles it: audio longer than `max_audio_clip_s - overlap_chunk_second`
//! goes through the energy splitter, which cuts chunks of at most `max_audio_clip_s` at the start of the
//! quietest `energy_window_samples` window in each chunk's last `overlap_chunk_second`. Every chunk is
//! transcribed on its own (its own log-mel and per-feature normalization), and the chunk texts are
//! stripped, empty ones dropped, and joined with a space (no separator for Chinese and Japanese).
//! The cohere-tech-report (Appendix B) describes the same split for their long-audio benchmarks.

use crate::letters::is_letter;
use anyhow::{Context, Result};
use candle_core::quantized::gguf_file;
use std::path::Path;

pub struct Chunker {
    sr: usize,
    max_audio_clip_s: f64,
    overlap_s: f64,
    window: usize,
    no_space: Vec<String>,
}

/// Python `str.isspace()` characters (what the reference's `str.strip()` removes).
fn py_space(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\u{1c}'..='\u{1f}' | ' ' | '\u{85}' | '\u{a0}' | '\u{1680}' | '\u{2000}'..='\u{200a}'
        | '\u{2028}' | '\u{2029}' | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

/// Python `str.strip()`.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// Python `round()` of a float to an int: round half to even.
fn py_round(x: f64) -> usize {
    x.round_ties_even() as usize
}

impl Chunker {
    /// Reads the chunking parameters the converter stores in the GGUF (from the processor config).
    pub fn from_gguf(path: &Path) -> Result<Self> {
        let mut f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let c = gguf_file::Content::read(&mut f)?;
        let md = |k: &str| c.metadata.get(k).with_context(|| format!("missing metadata {k}"));
        let num = |k: &str| -> Result<f64> {
            use gguf_file::Value::*;
            Ok(match md(k)? {
                F32(v) => *v as f64,
                F64(v) => *v,
                U32(v) => *v as f64,
                I32(v) => *v as f64,
                U64(v) => *v as f64,
                I64(v) => *v as f64,
                v => anyhow::bail!("{k}: unexpected type {v:?}"),
            })
        };
        let no_space = md("stt.cohere_v2.no_space_languages")?
            .to_vec()?
            .iter()
            .map(|v| v.to_string().cloned())
            .collect::<candle_core::Result<_>>()?;
        Ok(Self {
            sr: num("stt.frontend.sample_rate")? as usize,
            max_audio_clip_s: num("stt.cohere_v2.chunk.max_audio_clip_s")?,
            overlap_s: num("stt.cohere_v2.chunk.overlap_s")?,
            window: num("stt.cohere_v2.chunk.energy_window_samples")? as usize,
            no_space,
        })
    }

    /// `_find_split_point_energy`: start of the quietest (lowest RMS) full window in
    /// `pcm[start..end]`, stepping by the window size; the first one wins ties.
    fn split_point(&self, pcm: &[f32], start: usize, end: usize) -> usize {
        let seg = &pcm[start..end];
        let w = self.window;
        if seg.len() <= w {
            return (start + end) / 2;
        }
        let mut min_energy = f32::INFINITY;
        let mut quietest = start;
        let upper = seg.len() - w;
        // The reference computes sqrt(mean(x * x)) in float32 with torch; the mean is accumulated
        // here in f64 and rounded to f32 (the correctly rounded value), then the f32 square root.
        let mut i = 0;
        while i < upper {
            let sum: f64 = seg[i..i + w].iter().map(|&x| (x * x) as f64).sum();
            let energy = ((sum / w as f64) as f32).sqrt();
            if energy < min_energy {
                min_energy = energy;
                quietest = start + i;
            }
            i += w;
        }
        quietest
    }

    /// The (start, end) sample ranges the reference transcribes for this audio: one range for audio
    /// up to the fast-path threshold, else `_split_audio_chunks_energy`.
    pub fn ranges(&self, pcm: &[f32]) -> Vec<(usize, usize)> {
        let total = pcm.len();
        let fast_path_threshold_s = (self.max_audio_clip_s - self.overlap_s).max(0.0);
        if total as f64 / self.sr as f64 <= fast_path_threshold_s {
            return vec![(0, total)];
        }
        let chunk_size = py_round(self.max_audio_clip_s * self.sr as f64).max(1);
        let context = py_round(self.overlap_s * self.sr as f64).max(1);
        if total <= chunk_size {
            return vec![(0, total)];
        }
        let mut out = vec![];
        let mut idx = 0;
        while idx < total {
            if idx + chunk_size >= total {
                out.push((idx, total));
                break;
            }
            let search_start = idx.max((idx + chunk_size).saturating_sub(context));
            let search_end = (idx + chunk_size).min(total);
            let split = if search_end <= search_start {
                idx + chunk_size
            } else {
                self.split_point(pcm, search_start, search_end)
            };
            let split = split.min(total).max(idx + 1);
            out.push((idx, split));
            idx = split;
        }
        out.retain(|&(s, e)| e > s);
        out
    }

    /// `decode(..., audio_chunk_index=...)`: strip each text, drop empty ones, join with a space, or
    /// with nothing for Chinese/Japanese (for automatic language: if most letters are Chinese
    /// characters or kana). `chunked` is false on the fast path, where the text is only stripped.
    pub fn join(&self, texts: &[String], lang: Option<&str>, chunked: bool) -> String {
        if !chunked {
            return texts.first().map(|t| py_strip(t).to_string()).unwrap_or_default();
        }
        let parts: Vec<&str> = texts.iter().map(|t| py_strip(t)).filter(|t| !t.is_empty()).collect();
        let spaced = parts.join(" ");
        let unspaced = parts.concat();
        let no_space = match lang {
            Some(l) => self.no_space.iter().any(|x| x == l),
            None => is_chinese_or_japanese_script(&unspaced),
        };
        if no_space { unspaced } else { spaced }
    }

    /// Transcribes `pcm` the reference way, calling `transcribe` once per chunk.
    pub fn transcribe<T>(&self, pcm: &[f32], lang: Option<&str>, mut transcribe: impl FnMut(&[f32]) -> Result<(String, T)>) -> Result<(String, Vec<T>)> {
        let ranges = self.ranges(pcm);
        let chunked = pcm.len() as f64 / self.sr as f64 > (self.max_audio_clip_s - self.overlap_s).max(0.0);
        let mut texts = vec![];
        let mut extra = vec![];
        for (s, e) in ranges {
            let (t, x) = transcribe(&pcm[s..e])?;
            texts.push(t);
            extra.push(x);
        }
        Ok((self.join(&texts, lang, chunked), extra))
    }
}

/// The reference's `generation_config.json` caps a sequence (prompt included) at 512 tokens; the GGUF's
/// `generation.max_length` (4096) only sizes the KV cache.
const REFERENCE_MAX_LENGTH: usize = 512;

/// Runaway guard: the most tokens to generate for `samples` of 16 kHz audio after an `n0`-token prompt.
/// Speech never comes close (the fastest labeled clip is 8.1 tokens/s, 19 tokens in 2.4 s; a 35 s chunk of
/// fast speech is ~175 tokens), but a model stuck repeating itself stops here instead of at the cache size.
pub fn max_new_tokens(samples: usize, n0: usize, max_len: usize) -> usize {
    let by_audio = 16 + (8 * samples).div_ceil(16000);
    by_audio.min(REFERENCE_MAX_LENGTH.min(max_len).saturating_sub(n0)).max(1)
}

/// `_is_chinese_or_japanese_char`.
fn is_chinese_or_japanese_char(c: char) -> bool {
    let c = c as u32;
    (0x4E00..=0x9FFF).contains(&c)
        || (0x3400..=0x4DBF).contains(&c)
        || (0x20000..=0x2A6DF).contains(&c)
        || (0x2A700..=0x2B73F).contains(&c)
        || (0x2B740..=0x2B81F).contains(&c)
        || (0x2B820..=0x2CEAF).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0x2F800..=0x2FA1F).contains(&c)
        || (0x3040..=0x30FF).contains(&c)
        || (0x31F0..=0x31FF).contains(&c)
        || (0xFF66..=0xFF9F).contains(&c)
}

/// `_is_chinese_or_japanese_script`: whether most letters (general category L*) are Chinese or kana.
fn is_chinese_or_japanese_script(text: &str) -> bool {
    let (mut n, mut cj) = (0usize, 0usize);
    for c in text.chars().filter(|&c| is_letter(c)) {
        n += 1;
        cj += is_chinese_or_japanese_char(c) as usize;
    }
    2 * cj > n
}
