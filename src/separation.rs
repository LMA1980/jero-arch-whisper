//! Bounded overlap-add STFT/ISTFT 4-stem audio source separation (`vocals`, `drums`, `bass`,
//! `other`) consuming `jero-kernels-rvv` STFT/ISTFT primitives with fail-closed validation.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType};

use crate::ops::{bounds_err, checked_mul, is_supported_quant, matvec_any, validate_finite_slice};
use crate::weights::{require_1d_f32, require_2d_matvec};

/// Canonical stem ordering emitted by [`HybridDemucsRecipe`].
pub const STEM_NAMES: [&str; 4] = ["vocals", "drums", "bass", "other"];

/// Configuration for bounded chunked 4-stem audio separation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StemSeparationConfig {
    /// Audio sample rate in Hertz (`16_000`, `24_000`, `44_100`, or `48_000`).
    pub sample_rate_hz: u32,
    /// Power-of-two STFT window length (`>= 16`).
    pub n_fft: usize,
    /// STFT frame hop (`1..=n_fft`).
    pub hop_length: usize,
    /// Fixed chunk length in samples capping transient working memory.
    pub chunk_samples: usize,
    /// Overlap between consecutive chunks in samples (`< chunk_samples`).
    pub chunk_overlap: usize,
    /// Hidden width of the compact U-Net spectral bottleneck.
    pub hidden_dim: usize,
}

impl Default for StemSeparationConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 44_100,
            n_fft: 256,
            hop_length: 64,
            chunk_samples: 2_048,
            chunk_overlap: 256,
            hidden_dim: 16,
        }
    }
}

impl StemSeparationConfig {
    /// Validates FFT, chunking, sample rate, and bottleneck parameters.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !matches!(self.sample_rate_hz, 16_000 | 24_000 | 44_100 | 48_000) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "htdemucs".to_owned(),
                reason: format!("unsupported sample rate {} Hz", self.sample_rate_hz),
            });
        }
        if self.n_fft < 16 || !self.n_fft.is_power_of_two() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "htdemucs".to_owned(),
                reason: format!("n_fft must be a power of 2 >= 16, got {}", self.n_fft),
            });
        }
        if self.hop_length == 0 || self.hop_length > self.n_fft {
            return Err(K3Error::CapabilityMismatch {
                architecture: "htdemucs".to_owned(),
                reason: format!(
                    "hop_length ({}) must be in 1..={}",
                    self.hop_length, self.n_fft
                ),
            });
        }
        if self.chunk_samples < self.n_fft || self.chunk_overlap >= self.chunk_samples {
            return Err(K3Error::CapabilityMismatch {
                architecture: "htdemucs".to_owned(),
                reason: "chunk_samples must be >= n_fft and > chunk_overlap".to_owned(),
            });
        }
        if self.hidden_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "htdemucs".to_owned(),
                reason: "hidden_dim must be non-zero".to_owned(),
            });
        }
        Ok(())
    }

    /// Returns unique STFT frequency bin count (`n_fft / 2 + 1`).
    #[must_use]
    pub const fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }
}

/// Equal-length separated audio stems (`vocals`, `drums`, `bass`, `other`).
#[derive(Debug, Clone, PartialEq)]
pub struct SeparatedStems {
    /// Sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Separated vocal waveform.
    pub vocals: Vec<f32>,
    /// Separated drums waveform.
    pub drums: Vec<f32>,
    /// Separated bass waveform.
    pub bass: Vec<f32>,
    /// Separated residual ("other") waveform.
    pub other: Vec<f32>,
}

impl SeparatedStems {
    /// Sums all four separated stems sample-by-sample.
    #[must_use]
    pub fn sum(&self) -> Vec<f32> {
        let n = self.vocals.len();
        let mut out = vec![0.0_f32; n];
        for (i, slot) in out.iter_mut().enumerate().take(n) {
            *slot = self.vocals[i] + self.drums[i] + self.bass[i] + self.other[i];
        }
        out
    }

    /// Computes maximum absolute reconstruction deviation between stem sum and input mix.
    #[must_use]
    pub fn max_reconstruction_error(&self, mix: &[f32]) -> f32 {
        self.sum()
            .iter()
            .zip(mix.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max)
    }
}

/// Hybrid spectrogram U-Net 4-stem source separation recipe (`"htdemucs"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HybridDemucsRecipe {
    /// Separation parameters.
    pub config: StemSeparationConfig,
}

impl HybridDemucsRecipe {
    /// Constructs a validated separation recipe.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `config` is invalid.
    pub fn new(config: StemSeparationConfig) -> Result<Self, K3Error> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Separates mono `pcm` into 4 equal-length stems using bounded overlap-add chunking.
    ///
    /// # Errors
    /// Returns [`K3Error`] on empty/non-finite PCM or missing/shape-mismatched U-Net weights.
    pub fn separate(
        &self,
        weights: &dyn ModelWeights,
        pcm: &[f32],
    ) -> Result<SeparatedStems, K3Error> {
        self.config.validate()?;
        if pcm.is_empty() {
            return Err(bounds_err(
                "sep_pcm",
                self.config.n_fft,
                0,
                "separation PCM input must not be empty".to_owned(),
            ));
        }
        validate_finite_slice("sep_pcm", pcm)?;

        let n_bins = self.config.n_bins();
        let h_dim = self.config.hidden_dim;
        let mask_out = checked_mul("sep_mask_head", 4, n_bins)?;
        let enc_w = require_2d_matvec(weights, &["sep.enc.weight"], h_dim, n_bins)?;
        let enc_b = require_1d_f32(weights, &["sep.enc.bias"], h_dim)?;
        let bot_w = require_2d_matvec(weights, &["sep.bottleneck.weight"], h_dim, h_dim)?;
        let bot_b = require_1d_f32(weights, &["sep.bottleneck.bias"], h_dim)?;
        let dec_w = require_2d_matvec(weights, &["sep.dec.weight"], mask_out, h_dim)?;
        let dec_b = require_1d_f32(weights, &["sep.dec.bias"], mask_out)?;

        let total_len = pcm.len();
        let mut vocals = vec![0.0_f32; total_len];
        let mut drums = vec![0.0_f32; total_len];
        let mut bass = vec![0.0_f32; total_len];
        let mut other = vec![0.0_f32; total_len];
        let mut weight_acc = vec![0.0_f32; total_len];

        let chunk = self.config.chunk_samples;
        let stride = chunk - self.config.chunk_overlap;
        let mut start = 0_usize;
        let mut chunk_buf = vec![0.0_f32; chunk];

        while start < total_len {
            let take = (total_len - start).min(chunk);
            chunk_buf[..take].copy_from_slice(&pcm[start..start + take]);
            chunk_buf[take..].fill(0.0);

            let stem_chunks = self.separate_chunk(
                &chunk_buf[..chunk],
                &enc_w,
                &enc_b,
                &bot_w,
                &bot_b,
                &dec_w,
                &dec_b,
            )?;

            let win = build_chunk_fade_window(
                take,
                self.config.chunk_overlap,
                start > 0,
                start + take < total_len,
            );
            for i in 0..take {
                let w = win[i];
                vocals[start + i] += stem_chunks[0][i] * w;
                drums[start + i] += stem_chunks[1][i] * w;
                bass[start + i] += stem_chunks[2][i] * w;
                other[start + i] += stem_chunks[3][i] * w;
                weight_acc[start + i] += w;
            }
            if start + take >= total_len {
                break;
            }
            start += stride;
        }

        for i in 0..total_len {
            let w = weight_acc[i].max(1e-8_f32);
            let inv = 1.0_f32 / w;
            vocals[i] *= inv;
            drums[i] *= inv;
            bass[i] *= inv;
            other[i] *= inv;
        }
        validate_finite_slice("sep_vocals", &vocals)?;
        validate_finite_slice("sep_drums", &drums)?;
        validate_finite_slice("sep_bass", &bass)?;
        validate_finite_slice("sep_other", &other)?;

        Ok(SeparatedStems {
            sample_rate_hz: self.config.sample_rate_hz,
            vocals,
            drums,
            bass,
            other,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "processes one bounded chunk with pre-validated U-Net weight views"
    )]
    fn separate_chunk(
        &self,
        chunk: &[f32],
        enc_w: &jero_core::TensorView<'_>,
        enc_b: &[f32],
        bot_w: &jero_core::TensorView<'_>,
        bot_b: &[f32],
        dec_w: &jero_core::TensorView<'_>,
        dec_b: &[f32],
    ) -> Result<[Vec<f32>; 4], K3Error> {
        let n_fft = self.config.n_fft;
        let hop = self.config.hop_length;
        let n_bins = self.config.n_bins();
        let h_dim = self.config.hidden_dim;
        let n_frames = (chunk.len().saturating_sub(n_fft)).div_ceil(hop) + 1;
        let spec_len = n_frames * n_bins;
        let istft_len = (n_frames - 1) * hop + n_fft;

        let mut spec_re = vec![0.0_f32; spec_len];
        let mut spec_im = vec![0.0_f32; spec_len];
        stft_hann(&mut spec_re, &mut spec_im, chunk, n_fft, hop, n_frames)?;

        let mut mag = vec![0.0_f32; n_bins];
        let mut h = vec![0.0_f32; h_dim];
        let mut bot = vec![0.0_f32; h_dim];
        let mut logits = vec![0.0_f32; 4 * n_bins];
        let mut masks = [
            vec![0.0_f32; spec_len],
            vec![0.0_f32; spec_len],
            vec![0.0_f32; spec_len],
            vec![0.0_f32; spec_len],
        ];

        for f in 0..n_frames {
            let row = f * n_bins;
            for k in 0..n_bins {
                let r = spec_re[row + k];
                let im = spec_im[row + k];
                mag[k] = (r * r + im * im).sqrt().ln_1p();
            }
            matvec_any(&mut h, enc_w, &mag)?;
            for (v, &b) in h.iter_mut().zip(enc_b.iter()) {
                *v = (*v + b).max(0.0_f32);
            }
            matvec_any(&mut bot, bot_w, &h)?;
            for (i, v) in bot.iter_mut().enumerate() {
                // Skip connection mirroring U-Net residual path.
                *v = (*v + bot_b[i]).tanh() + h[i];
            }
            matvec_any(&mut logits, dec_w, &bot)?;
            for (v, &b) in logits.iter_mut().zip(dec_b.iter()) {
                *v += b;
            }
            // Partition-of-unity softmax across the 4 stems per frequency bin.
            for k in 0..n_bins {
                let vals = [
                    logits[k],
                    logits[n_bins + k],
                    logits[2 * n_bins + k],
                    logits[3 * n_bins + k],
                ];
                let max_v = vals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let e = vals.map(|x| (x - max_v).exp());
                let sum = e[0] + e[1] + e[2] + e[3];
                let inv = if sum > 0.0 && sum.is_finite() {
                    1.0_f32 / sum
                } else {
                    0.25_f32
                };
                for s in 0..4 {
                    masks[s][row + k] = e[s] * inv;
                }
            }
        }

        let mut stem_re = vec![0.0_f32; spec_len];
        let mut stem_im = vec![0.0_f32; spec_len];
        let mut recon = vec![0.0_f32; istft_len];
        let mut norm_scratch = vec![0.0_f32; istft_len];
        let mut stems = [
            Vec::with_capacity(chunk.len()),
            Vec::with_capacity(chunk.len()),
            Vec::with_capacity(chunk.len()),
            Vec::with_capacity(chunk.len()),
        ];

        for s in 0..4 {
            for i in 0..spec_len {
                let m = masks[s][i];
                stem_re[i] = spec_re[i] * m;
                stem_im[i] = spec_im[i] * m;
            }
            istft_hann(
                &mut recon,
                &mut norm_scratch,
                &stem_re,
                &stem_im,
                n_fft,
                hop,
                n_frames,
            )?;
            stems[s].extend_from_slice(&recon[..chunk.len()]);
        }
        Ok(stems)
    }
}

impl ArchRecipe for HybridDemucsRecipe {
    fn architecture_id(&self) -> &'static str {
        "htdemucs"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        _metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.config.validate()?;
        let n_bins = self.config.n_bins();
        let h_dim = self.config.hidden_dim;
        let mask_out = checked_mul("sep_mask_head", 4, n_bins)?;
        let _ = require_2d_matvec(weights, &["sep.enc.weight"], h_dim, n_bins)?;
        let _ = require_1d_f32(weights, &["sep.enc.bias"], h_dim)?;
        let _ = require_2d_matvec(weights, &["sep.bottleneck.weight"], h_dim, h_dim)?;
        let _ = require_1d_f32(weights, &["sep.bottleneck.bias"], h_dim)?;
        let _ = require_2d_matvec(weights, &["sep.dec.weight"], mask_out, h_dim)?;
        let _ = require_1d_f32(weights, &["sep.dec.bias"], mask_out)?;
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.forward_classify(ctx, weights)
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: "htdemucs".to_owned(),
            reason: "HybridDemucsRecipe does not perform autoregressive token decode".to_owned(),
        })
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let waveform = ctx
            .audio_waveform()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "htdemucs".to_owned(),
                reason: "HybridDemucsRecipe requires ExecutionContext::with_audio_waveform"
                    .to_owned(),
            })?;
        let stems = self.separate(weights, waveform.samples())?;
        let energies = [
            rms(&stems.vocals),
            rms(&stems.drums),
            rms(&stems.bass),
            rms(&stems.other),
        ];
        for (dst, &val) in ctx.logits_mut().iter_mut().zip(energies.iter()) {
            *dst = val;
        }
        Ok(())
    }
}

fn build_chunk_fade_window(len: usize, overlap: usize, fade_in: bool, fade_out: bool) -> Vec<f32> {
    let mut win = vec![1.0_f32; len];
    let ov = overlap.min(len / 2);
    if ov == 0 {
        return win;
    }
    #[expect(clippy::cast_precision_loss, reason = "overlap length fits in f32")]
    let denom = ov as f32;
    if fade_in {
        for (i, slot) in win.iter_mut().enumerate().take(ov) {
            #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
            let t = (i as f32 + 0.5_f32) / denom;
            *slot = t.clamp(0.0, 1.0);
        }
    }
    if fade_out {
        for i in 0..ov {
            #[expect(clippy::cast_precision_loss, reason = "index fits in f32")]
            let t = (i as f32 + 0.5_f32) / denom;
            win[len - 1 - i] = win[len - 1 - i].min(t.clamp(0.0, 1.0));
        }
    }
    win
}

fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    #[expect(clippy::cast_precision_loss, reason = "sample count fits in f32")]
    let inv = 1.0_f32 / (samples.len() as f32);
    (samples.iter().map(|&x| x * x).sum::<f32>() * inv).sqrt()
}

pub(crate) fn stft_hann(
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    signal: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::stft_hann_f32(spec_re, spec_im, signal, n_fft, hop_length, n_frames)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        fallback_stft_hann(spec_re, spec_im, signal, n_fft, hop_length, n_frames)
    }
}

pub(crate) fn istft_hann(
    out: &mut [f32],
    norm_scratch: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::istft_hann_overlap_add_f32(
            out,
            norm_scratch,
            spec_re,
            spec_im,
            n_fft,
            hop_length,
            n_frames,
        )
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        fallback_istft_hann(
            out,
            norm_scratch,
            spec_re,
            spec_im,
            n_fft,
            hop_length,
            n_frames,
        )
    }
}

#[cfg(not(feature = "with-kernels"))]
fn fft_radix2(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    let log_n = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - log_n);
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0_f64 } else { -1.0_f64 };
    for stage in 1..=log_n {
        let m = 1_usize << stage;
        let half = m >> 1;
        #[expect(clippy::cast_precision_loss, reason = "FFT size fits in f64")]
        let m_f64 = m as f64;
        for j in 0..half {
            #[expect(clippy::cast_precision_loss, reason = "index fits in f64")]
            let ang = sign * 2.0_f64 * core::f64::consts::PI * (j as f64) / m_f64;
            #[expect(clippy::cast_possible_truncation, reason = "twiddle fits in f32")]
            let (wr, wi) = (ang.cos() as f32, ang.sin() as f32);
            let mut k = 0_usize;
            while k < n {
                let i1 = k + j;
                let i2 = i1 + half;
                let tr = wr * re[i2] - wi * im[i2];
                let ti = wr * im[i2] + wi * re[i2];
                re[i2] = re[i1] - tr;
                im[i2] = im[i1] - ti;
                re[i1] += tr;
                im[i1] += ti;
                k += m;
            }
        }
    }
    if inverse {
        #[expect(clippy::cast_precision_loss, reason = "FFT size fits in f32")]
        let inv = 1.0_f32 / (n as f32);
        for i in 0..n {
            re[i] *= inv;
            im[i] *= inv;
        }
    }
}

#[cfg(not(feature = "with-kernels"))]
fn fallback_stft_hann(
    spec_re: &mut [f32],
    spec_im: &mut [f32],
    signal: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    let n_bins = n_fft / 2 + 1;
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Hann window in [0, 1]"
    )]
    let win: Vec<f32> = (0..n_fft)
        .map(|n| {
            (0.5 * (1.0 - (2.0 * core::f64::consts::PI * n as f64 / n_fft as f64).cos())) as f32
        })
        .collect();
    let mut re = vec![0.0_f32; n_fft];
    let mut im = vec![0.0_f32; n_fft];
    for f in 0..n_frames {
        let start = f * hop_length;
        for i in 0..n_fft {
            re[i] = signal.get(start + i).copied().unwrap_or(0.0) * win[i];
            im[i] = 0.0;
        }
        fft_radix2(&mut re, &mut im, false);
        spec_re[f * n_bins..(f + 1) * n_bins].copy_from_slice(&re[..n_bins]);
        spec_im[f * n_bins..(f + 1) * n_bins].copy_from_slice(&im[..n_bins]);
    }
    Ok(())
}

#[cfg(not(feature = "with-kernels"))]
fn fallback_istft_hann(
    out: &mut [f32],
    norm_scratch: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    n_fft: usize,
    hop_length: usize,
    n_frames: usize,
) -> Result<(), K3Error> {
    let n_bins = n_fft / 2 + 1;
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Hann window in [0, 1]"
    )]
    let win: Vec<f32> = (0..n_fft)
        .map(|n| {
            (0.5 * (1.0 - (2.0 * core::f64::consts::PI * n as f64 / n_fft as f64).cos())) as f32
        })
        .collect();
    out.fill(0.0);
    norm_scratch.fill(0.0);
    let mut re = vec![0.0_f32; n_fft];
    let mut im = vec![0.0_f32; n_fft];
    for f in 0..n_frames {
        let row = f * n_bins;
        re[..n_bins].copy_from_slice(&spec_re[row..row + n_bins]);
        im[..n_bins].copy_from_slice(&spec_im[row..row + n_bins]);
        for k in 1..(n_fft / 2) {
            re[n_fft - k] = re[k];
            im[n_fft - k] = -im[k];
        }
        im[0] = 0.0;
        im[n_fft / 2] = 0.0;
        fft_radix2(&mut re, &mut im, true);
        let start = f * hop_length;
        for i in 0..n_fft {
            out[start + i] += re[i] * win[i];
            norm_scratch[start + i] += win[i] * win[i];
        }
    }
    for (o, &e) in out.iter_mut().zip(norm_scratch.iter()) {
        *o = if e > 1e-8_f32 { *o / e } else { 0.0 };
    }
    Ok(())
}
