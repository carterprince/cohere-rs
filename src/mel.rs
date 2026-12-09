//! Log-mel frontend of Cohere Transcribe 2 (NeMo-style, as in transcribe.cpp's MelFrontend with
//! pad_mode "constant" + per_feature normalize). Runs on the CPU in f64.

use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftPlanner};

pub struct Mel {
    pub n_mels: usize,
    n_fft: usize,
    hop: usize,
    pre_emphasis: f64,
    window: Vec<f64>,     // [n_fft], the win_length window centered
    filters: Vec<(usize, Vec<f64>)>, // per mel bin: first nonzero FFT bin, weights from there
    fft: std::sync::Arc<dyn rustfft::Fft<f64>>,
    pool: rayon::ThreadPool,
}

const LOG_GUARD: f64 = 5.960464477539063e-08; // 2^-24
const NORM_EPS: f64 = 1e-5;

impl Mel {
    pub fn new(n_mels: usize, n_fft: usize, hop: usize, pre_emphasis: f32, window: &[f32], filterbank: Vec<f32>) -> Self {
        let mut w = vec![0.0; n_fft];
        let left = (n_fft - window.len()) / 2;
        for (i, v) in window.iter().enumerate() {
            w[left + i] = *v as f64;
        }
        assert_eq!(filterbank.len(), n_mels * (n_fft / 2 + 1));
        let n_bins = n_fft / 2 + 1;
        let filters = filterbank
            .chunks(n_bins)
            .map(|row| {
                let lo = row.iter().position(|&v| v != 0.0).unwrap_or(0);
                let hi = row.iter().rposition(|&v| v != 0.0).map_or(lo, |i| i + 1);
                (lo, row[lo..hi].iter().map(|&v| v as f64).collect())
            })
            .collect();
        let fft = FftPlanner::new().plan_fft_forward(n_fft);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(8).build().expect("thread pool");
        Self { n_mels, n_fft, hop, pre_emphasis: pre_emphasis as f64, window: w, filters, fft, pool }
    }

    /// 16 kHz mono PCM in [-1, 1] -> normalized log-mel `[n_mels, L]` row-major, L = n / hop
    /// valid frames (the trailing center-pad frame the reference zeroes is dropped).
    pub fn compute(&self, pcm: &[f32]) -> (Vec<f32>, usize) {
        let n = pcm.len();
        let pad = self.n_fft / 2;
        let mut padded = vec![0.0f64; n + 2 * pad];
        for i in 0..n {
            let prev = if i == 0 { 0.0 } else { self.pre_emphasis * pcm[i - 1] as f64 };
            padded[pad + i] = pcm[i] as f64 - prev;
        }
        let n_frames = n / self.hop + 1;
        let n_bins = self.n_fft / 2 + 1;
        // frame-major log-mel [n_frames][n_mels], frames in parallel
        let mut fm = vec![0.0f64; n_frames * self.n_mels];
        self.pool.install(|| {
            fm.par_chunks_mut(self.n_mels).enumerate().for_each_init(
                || (vec![Complex::new(0.0, 0.0); self.n_fft], vec![0.0f64; n_bins], vec![Complex::new(0.0, 0.0); self.fft.get_inplace_scratch_len()]),
                |(buf, power, scratch), (t, out)| {
                    let s = t * self.hop;
                    for k in 0..self.n_fft {
                        buf[k] = Complex::new(padded[s + k] * self.window[k], 0.0);
                    }
                    self.fft.process_with_scratch(buf, scratch);
                    for k in 0..n_bins {
                        power[k] = buf[k].norm_sqr();
                    }
                    for (m, (lo, wts)) in self.filters.iter().enumerate() {
                        let acc: f64 = wts.iter().zip(&power[*lo..]).map(|(a, b)| a * b).sum();
                        out[m] = (acc + LOG_GUARD).ln();
                    }
                },
            )
        });
        let mut log_mel = vec![0.0f64; self.n_mels * n_frames];
        for t in 0..n_frames {
            for m in 0..self.n_mels {
                log_mel[m * n_frames + t] = fm[t * self.n_mels + m];
            }
        }
        // Per-feature normalize over the valid frames, unbiased variance, std + eps.
        let l = n_frames - 1;
        let mut out = vec![0.0f32; self.n_mels * l];
        for m in 0..self.n_mels {
            let row = &log_mel[m * n_frames..m * n_frames + l];
            let mean = row.iter().sum::<f64>() / l as f64;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / (l as f64 - 1.0);
            let inv = 1.0 / (var.sqrt() + NORM_EPS);
            for (o, v) in out[m * l..(m + 1) * l].iter_mut().zip(row) {
                *o = ((v - mean) * inv) as f32;
            }
        }
        (out, l)
    }
}
