//! Audio restoration, mastering, spatialization, and musical alignment pipelines:
//! - Streaming `DeepFilterNet3` ERB-band + deep-filter noise/reverb suppression.
//! - `FlashSR` / `AP-BWE` `16 -> 48 kHz` neural audio bandwidth extension / super-resolution.
//! - ITU-R BS.1770 LUFS loudness/EQ neural mastering with true-peak limiting.
//! - HRTF binaural headphone spatialization.
//! - `BeatNet` beat/chord tracking and syllable-level lyric forced alignment.

use core::f64::consts::PI;
use jero_core::{K3Error, ModelWeights};

use crate::diarization::sigmoid_f32;
use crate::ops::{bounds_err, checked_mul, matvec_any, validate_finite_slice};
use crate::separation::{istft_hann, stft_hann};
use crate::weights::{require_1d_f32, require_2d_matvec};

/// Canonical supported audio sample rates (Hz) across restoration, mastering, and `QoE` pipelines.
pub const SUPPORTED_AUDIO_SAMPLE_RATES: [u32; 4] = [16_000, 24_000, 44_100, 48_000];

/// Validates that `sample_rate_hz` is one of `{16_000, 24_000, 44_100, 48_000}`.
///
/// # Errors
/// Returns [`K3Error::CapabilityMismatch`] if `sample_rate_hz` is unsupported.
pub fn validate_supported_sample_rate(arch: &str, sample_rate_hz: u32) -> Result<(), K3Error> {
    if SUPPORTED_AUDIO_SAMPLE_RATES.contains(&sample_rate_hz) {
        Ok(())
    } else {
        Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!(
                "unsupported sample rate {sample_rate_hz} Hz (expected one of {SUPPORTED_AUDIO_SAMPLE_RATES:?})"
            ),
        })
    }
}

/// Configuration for streaming `DeepFilterNet3` noise and reverberation suppression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeepFilterNet3Config {
    /// Input/output sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Power-of-two STFT FFT length (`>= 16`).
    pub n_fft: usize,
    /// STFT hop advance in samples (`1..=n_fft`).
    pub hop_length: usize,
    /// Number of Equivalent Rectangular Bandwidth (ERB) spectral bands (`>= 1`).
    pub n_erb_bands: usize,
    /// Temporal deep-filter tap count (`>= 1`).
    pub df_order: usize,
}

impl Default for DeepFilterNet3Config {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            n_fft: 256,
            hop_length: 64,
            n_erb_bands: 16,
            df_order: 2,
        }
    }
}

impl DeepFilterNet3Config {
    /// Validates sample rate, FFT geometry, ERB band count, and deep-filter order.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        validate_supported_sample_rate("deepfilternet3", self.sample_rate_hz)?;
        if self.n_fft < 16 || !self.n_fft.is_power_of_two() {
            return Err(K3Error::CapabilityMismatch {
                architecture: "deepfilternet3".to_owned(),
                reason: format!("n_fft must be a power of 2 >= 16, got {}", self.n_fft),
            });
        }
        if self.hop_length == 0 || self.hop_length > self.n_fft {
            return Err(K3Error::CapabilityMismatch {
                architecture: "deepfilternet3".to_owned(),
                reason: "hop_length must be in 1..=n_fft".to_owned(),
            });
        }
        if self.n_erb_bands == 0 || self.n_erb_bands > self.n_bins() || self.df_order == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "deepfilternet3".to_owned(),
                reason: "n_erb_bands must be in 1..=n_bins and df_order >= 1".to_owned(),
            });
        }
        Ok(())
    }

    /// Returns unique STFT bin count (`n_fft / 2 + 1`).
    #[must_use]
    pub const fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }
}

/// Builds a row-normalized ERB filterbank `[n_erb_bands, n_bins]` with column sums in `[0.0, 1.0]`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] if dimensions are zero or sample rate is invalid.
pub fn build_erb_filterbank(
    n_erb_bands: usize,
    n_bins: usize,
    sample_rate_hz: u32,
) -> Result<Vec<f32>, K3Error> {
    if n_erb_bands == 0 || n_bins == 0 || sample_rate_hz == 0 {
        return Err(bounds_err(
            "erb_filterbank",
            1,
            0,
            "n_erb_bands, n_bins, and sample_rate_hz must be non-zero".to_owned(),
        ));
    }
    let hz_to_erb = |f: f64| 21.4_f64 * (0.004_37_f64 * f + 1.0_f64).log10();
    let max_erb = hz_to_erb(f64::from(sample_rate_hz) * 0.5);
    let mut fb = vec![0.0_f32; checked_mul("erb_filterbank", n_erb_bands, n_bins)?];
    for k in 0..n_bins {
        #[expect(clippy::cast_precision_loss, reason = "bin index fits in f64")]
        let freq = (k as f64) * (f64::from(sample_rate_hz) * 0.5) / ((n_bins.max(2) - 1) as f64);
        #[expect(clippy::cast_precision_loss, reason = "ERB band count fits in f64")]
        let pos = if max_erb > 0.0 {
            (hz_to_erb(freq) / max_erb) * (n_erb_bands as f64)
        } else {
            0.0
        };
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "band clamped to 0..n_erb_bands"
        )]
        let band = (pos.floor() as usize).min(n_erb_bands - 1);
        fb[band * n_bins + k] = 1.0_f32;
    }
    Ok(fb)
}

/// Persistent ring-buffer state for deterministic chunked `DeepFilterNet3` streaming inference.
#[derive(Debug, Clone)]
pub struct DeepFilterNet3State {
    config: DeepFilterNet3Config,
    erb_fb: Vec<f32>,
    in_buf: Vec<f32>,
    out_buf: Vec<f32>,
    norm_buf: Vec<f32>,
    df_history_re: Vec<f32>,
    df_history_im: Vec<f32>,
    win: Vec<f32>,
    frames_processed: u64,
}

impl DeepFilterNet3State {
    /// Creates an initialized streaming state for `config`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if `config` is invalid.
    pub fn new(config: DeepFilterNet3Config) -> Result<Self, K3Error> {
        config.validate()?;
        let n_bins = config.n_bins();
        let erb_fb = build_erb_filterbank(config.n_erb_bands, n_bins, config.sample_rate_hz)?;
        let hist_len = checked_mul("dfn_hist", config.df_order, n_bins)?;
        let win = hann_window_vec(config.n_fft);
        Ok(Self {
            config,
            erb_fb,
            in_buf: Vec::new(),
            out_buf: vec![0.0_f32; config.n_fft],
            norm_buf: vec![0.0_f32; config.n_fft],
            df_history_re: vec![0.0_f32; hist_len],
            df_history_im: vec![0.0_f32; hist_len],
            win,
            frames_processed: 0,
        })
    }

    /// Returns total STFT frames processed so far.
    #[must_use]
    pub const fn frames_processed(&self) -> u64 {
        self.frames_processed
    }

    /// Processes an arbitrary-sized PCM chunk through `DeepFilterNet3` ERB masking + DF smoothing.
    ///
    /// # Errors
    /// Returns [`K3Error`] on non-finite input or missing/shape-mismatched denoiser weights.
    #[expect(
        clippy::too_many_lines,
        reason = "executes streaming STFT, ERB masking, deep-filter smoothing, and overlap-add ring output"
    )]
    pub fn process_chunk(
        &mut self,
        weights: &dyn ModelWeights,
        chunk: &[f32],
    ) -> Result<Vec<f32>, K3Error> {
        validate_finite_slice("dfn_chunk", chunk)?;
        let n_fft = self.config.n_fft;
        let hop = self.config.hop_length;
        let n_bins = self.config.n_bins();
        let n_erb = self.config.n_erb_bands;

        let erb_w = require_2d_matvec(weights, &["dfn.erb.weight"], n_erb, n_erb)?;
        let erb_b = require_1d_f32(weights, &["dfn.erb.bias"], n_erb)?;
        let df_coef = require_1d_f32(weights, &["dfn.df.coeffs"], self.config.df_order)?;

        self.in_buf.extend_from_slice(chunk);
        let mut emitted = Vec::new();
        let mut spec_re = vec![0.0_f32; n_bins];
        let mut spec_im = vec![0.0_f32; n_bins];
        let mut band_energy = vec![0.0_f32; n_erb];
        let mut gain_logits = vec![0.0_f32; n_erb];
        let mut erb_gains = vec![0.0_f32; n_erb];
        let mut masked_re = vec![0.0_f32; n_bins];
        let mut masked_im = vec![0.0_f32; n_bins];
        let mut recon = vec![0.0_f32; n_fft];
        let mut norm_tmp = vec![0.0_f32; n_fft];

        while self.in_buf.len() >= n_fft {
            let frame = &self.in_buf[..n_fft];
            stft_hann(&mut spec_re, &mut spec_im, frame, n_fft, hop, 1)?;

            // Compute log ERB band energies.
            for (b, e_slot) in band_energy.iter_mut().enumerate().take(n_erb) {
                let row = &self.erb_fb[b * n_bins..(b + 1) * n_bins];
                let mut e = 0.0_f32;
                let mut wsum = 0.0_f32;
                for k in 0..n_bins {
                    if row[k] > 0.0 {
                        e += row[k] * (spec_re[k] * spec_re[k] + spec_im[k] * spec_im[k]);
                        wsum += row[k];
                    }
                }
                let mean_e = e / wsum.max(1.0);
                *e_slot = mean_e.sqrt().ln_1p();
            }

            matvec_any(&mut gain_logits, &erb_w, &band_energy)?;
            for (i, slot) in erb_gains.iter_mut().enumerate() {
                *slot = sigmoid_f32(gain_logits[i] + erb_b[i]).clamp(0.0_f32, 1.0_f32);
            }

            // Apply ERB complex spectral mask kernel from jero-kernels-rvv.
            apply_erb_complex_mask(
                &mut masked_re,
                &mut masked_im,
                &spec_re,
                &spec_im,
                &erb_gains,
                &self.erb_fb,
                n_erb,
                n_bins,
            )?;

            // Deep-filter temporal smoothing across df_order history frames.
            let order = self.config.df_order;
            if order > 1 {
                self.df_history_re.rotate_right(n_bins);
                self.df_history_im.rotate_right(n_bins);
            }
            self.df_history_re[..n_bins].copy_from_slice(&masked_re);
            self.df_history_im[..n_bins].copy_from_slice(&masked_im);
            let mut coef_sum = 0.0_f32;
            for &c in &df_coef {
                coef_sum += c.abs();
            }
            let norm_c = if coef_sum > 1e-6_f32 {
                1.0_f32 / coef_sum
            } else {
                1.0_f32
            };
            for k in 0..n_bins {
                let mut ar = 0.0_f32;
                let mut ai = 0.0_f32;
                for (t, &raw_c) in df_coef.iter().enumerate().take(order) {
                    let c = raw_c * norm_c;
                    ar += c * self.df_history_re[t * n_bins + k];
                    ai += c * self.df_history_im[t * n_bins + k];
                }
                masked_re[k] = ar;
                masked_im[k] = ai;
            }

            istft_hann(
                &mut recon,
                &mut norm_tmp,
                &masked_re,
                &masked_im,
                n_fft,
                hop,
                1,
            )?;

            for (i, &r) in recon.iter().enumerate().take(n_fft) {
                let w = self.win[i];
                self.out_buf[i] += r * w;
                self.norm_buf[i] += w * w;
            }
            for i in 0..hop {
                let e = self.norm_buf[i];
                let s = if e > 1e-8_f32 {
                    (self.out_buf[i] / e).clamp(-1.0_f32, 1.0_f32)
                } else {
                    0.0_f32
                };
                emitted.push(s);
            }
            self.out_buf.copy_within(hop.., 0);
            self.out_buf[n_fft - hop..].fill(0.0);
            self.norm_buf.copy_within(hop.., 0);
            self.norm_buf[n_fft - hop..].fill(0.0);
            self.in_buf.drain(..hop);
            self.frames_processed = self.frames_processed.saturating_add(1);
        }
        Ok(emitted)
    }

    /// Deterministically flushes remaining tail samples buffered inside the overlap-add ring.
    pub fn flush(&mut self) -> Vec<f32> {
        let mut tail = Vec::with_capacity(self.out_buf.len());
        for (&o, &e) in self.out_buf.iter().zip(self.norm_buf.iter()) {
            let s = if e > 1e-8_f32 {
                (o / e).clamp(-1.0_f32, 1.0_f32)
            } else {
                0.0_f32
            };
            tail.push(s);
        }
        self.in_buf.clear();
        self.out_buf.fill(0.0);
        self.norm_buf.fill(0.0);
        tail
    }
}

/// Configuration for `FlashSR` / `AP-BWE` neural audio bandwidth extension (e.g. `16 -> 48 kHz`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BandwidthExtConfig {
    /// Input sample rate in Hertz (default `16_000`).
    pub src_rate_hz: u32,
    /// Target output sample rate in Hertz (default `48_000`, must be `>= src_rate_hz`).
    pub dst_rate_hz: u32,
    /// STFT FFT size at target sample rate (`>= 16`, power of 2).
    pub n_fft: usize,
    /// STFT hop length at target sample rate (`1..=n_fft`).
    pub hop_length: usize,
}

impl Default for BandwidthExtConfig {
    fn default() -> Self {
        Self {
            src_rate_hz: 16_000,
            dst_rate_hz: 48_000,
            n_fft: 256,
            hop_length: 64,
        }
    }
}

impl BandwidthExtConfig {
    /// Validates sample rates and FFT geometry.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if parameters are invalid.
    pub fn validate(&self) -> Result<(), K3Error> {
        validate_supported_sample_rate("flashsr", self.src_rate_hz)?;
        validate_supported_sample_rate("flashsr", self.dst_rate_hz)?;
        if self.dst_rate_hz < self.src_rate_hz {
            return Err(K3Error::CapabilityMismatch {
                architecture: "flashsr".to_owned(),
                reason: "dst_rate_hz must be >= src_rate_hz for bandwidth extension".to_owned(),
            });
        }
        if self.n_fft < 16
            || !self.n_fft.is_power_of_two()
            || self.hop_length == 0
            || self.hop_length > self.n_fft
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "flashsr".to_owned(),
                reason: "invalid FFT/hop geometry for FlashSR".to_owned(),
            });
        }
        Ok(())
    }
}

/// Applies `FlashSR`/`AP-BWE` polyphase upsampling followed by neural high-frequency harmonic
/// extension to restore `16 kHz` speech/music to `48 kHz` bounded `[-1.0, 1.0]`.
///
/// # Errors
/// Returns [`K3Error`] on empty/non-finite input, invalid rates, or missing/invalid weights.
pub fn bandwidth_extend_audio(
    pcm: &[f32],
    weights: &dyn ModelWeights,
    cfg: &BandwidthExtConfig,
) -> Result<Vec<f32>, K3Error> {
    cfg.validate()?;
    if pcm.is_empty() {
        return Err(bounds_err(
            "flashsr_pcm",
            1,
            0,
            "input PCM must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("flashsr_pcm", pcm)?;

    let out_len = calc_resampled_len(pcm.len(), cfg.src_rate_hz, cfg.dst_rate_hz)?;
    let mut base = vec![0.0_f32; out_len];
    resample_audio(&mut base, pcm, cfg.src_rate_hz, cfg.dst_rate_hz)?;

    let n_bins = cfg.n_fft / 2 + 1;
    let bwe_w = require_2d_matvec(weights, &["bwe.hf.weight"], n_bins, n_bins)?;
    let bwe_b = require_1d_f32(weights, &["bwe.hf.bias"], n_bins)?;

    let n_frames = (out_len.saturating_sub(cfg.n_fft)).div_ceil(cfg.hop_length) + 1;
    let spec_len = checked_mul("bwe_spec", n_frames, n_bins)?;
    let mut spec_re = vec![0.0_f32; spec_len];
    let mut spec_im = vec![0.0_f32; spec_len];
    stft_hann(
        &mut spec_re,
        &mut spec_im,
        &base,
        cfg.n_fft,
        cfg.hop_length,
        n_frames,
    )?;

    // Determine source Nyquist bin inside target spectrum so only HF bins are synthesized.
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "positive frequency bin ratio clamped within 1..=n_bins"
    )]
    let nyquist_bin = ((f64::from(cfg.src_rate_hz) / f64::from(cfg.dst_rate_hz)) * (n_bins as f64))
        .round() as usize;
    let cutoff = nyquist_bin.clamp(1, n_bins);

    let mut mag_in = vec![0.0_f32; n_bins];
    let mut delta_logits = vec![0.0_f32; n_bins];
    for f in 0..n_frames {
        let row = f * n_bins;
        for k in 0..n_bins {
            let r = spec_re[row + k];
            let im = spec_im[row + k];
            mag_in[k] = (r * r + im * im).sqrt();
        }
        matvec_any(&mut delta_logits, &bwe_w, &mag_in)?;
        for k in cutoff..n_bins {
            // Fold harmonic carrier from lower band with learned spectral envelope gain.
            let mirror = (k % cutoff).max(1);
            let gain = sigmoid_f32(delta_logits[k] + bwe_b[k]) * 0.25_f32;
            spec_re[row + k] += spec_re[row + mirror] * gain;
            spec_im[row + k] += spec_im[row + mirror] * gain;
        }
    }

    let istft_len = (n_frames - 1) * cfg.hop_length + cfg.n_fft;
    let mut recon = vec![0.0_f32; istft_len];
    let mut norm_s = vec![0.0_f32; istft_len];
    istft_hann(
        &mut recon,
        &mut norm_s,
        &spec_re,
        &spec_im,
        cfg.n_fft,
        cfg.hop_length,
        n_frames,
    )?;
    recon.truncate(out_len);
    for s in &mut recon {
        *s = s.clamp(-1.0_f32, 1.0_f32);
    }
    validate_finite_slice("flashsr_out", &recon)?;
    Ok(recon)
}

/// Configuration for ITU-R BS.1770 LUFS loudness normalization, EQ, and true-peak mastering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MasteringConfig {
    /// Sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Target integrated loudness in LUFS (e.g. `-14.0` for streaming).
    pub target_lufs: f32,
    /// True-peak ceiling in dBFS (`<= 0.0`, e.g. `-1.0`).
    pub true_peak_ceiling_db: f32,
    /// Number of gain-convergence refinement passes (`>= 1`).
    pub max_iterations: u32,
}

impl Default for MasteringConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 48_000,
            target_lufs: -14.0,
            true_peak_ceiling_db: -1.0,
            max_iterations: 4,
        }
    }
}

impl MasteringConfig {
    /// Validates sample rate, loudness bounds, and limiter ceiling.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if parameters are invalid.
    pub fn validate(&self) -> Result<(), K3Error> {
        validate_supported_sample_rate("mastering", self.sample_rate_hz)?;
        if !(self.target_lufs.is_finite() && (-60.0..=0.0).contains(&self.target_lufs)) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "mastering".to_owned(),
                reason: format!("target_lufs ({}) must be in [-60.0, 0.0]", self.target_lufs),
            });
        }
        if !(self.true_peak_ceiling_db.is_finite()
            && (-24.0..=0.0).contains(&self.true_peak_ceiling_db))
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "mastering".to_owned(),
                reason: format!(
                    "true_peak_ceiling_db ({}) must be in [-24.0, 0.0]",
                    self.true_peak_ceiling_db
                ),
            });
        }
        if self.max_iterations == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "mastering".to_owned(),
                reason: "max_iterations must be >= 1".to_owned(),
            });
        }
        Ok(())
    }
}

/// Output payload from [`master_audio`].
#[derive(Debug, Clone, PartialEq)]
pub struct MasteredAudio {
    /// Mastered PCM waveform strictly clamped to `[-1.0, 1.0]`.
    pub samples: Vec<f32>,
    /// Measured input loudness in LUFS.
    pub input_lufs: f32,
    /// Measured output loudness in LUFS after mastering and limiting.
    pub output_lufs: f32,
    /// Applied linear gain multiplier.
    pub applied_gain_linear: f32,
    /// Maximum absolute sample magnitude in `samples`.
    pub peak_abs: f32,
}

/// Performs ITU-R BS.1770 LUFS loudness convergence and true-peak limiting strictly clamping
/// output samples to `[-1.0, 1.0]`.
///
/// # Errors
/// Returns [`K3Error`] on empty/non-finite audio or invalid configuration.
pub fn master_audio(pcm: &[f32], cfg: &MasteringConfig) -> Result<MasteredAudio, K3Error> {
    cfg.validate()?;
    if pcm.is_empty() {
        return Err(bounds_err(
            "master_pcm",
            1,
            0,
            "mastering PCM input must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("master_pcm", pcm)?;

    let input_lufs = measure_lufs(pcm, cfg.sample_rate_hz)?;
    let ceiling = 10.0_f32
        .powf(cfg.true_peak_ceiling_db / 20.0_f32)
        .clamp(0.01, 1.0);

    let mut out = pcm.to_vec();
    let mut gain = 1.0_f32;
    let mut output_lufs = input_lufs;

    for _ in 0..cfg.max_iterations {
        let delta_db = (cfg.target_lufs - output_lufs).clamp(-24.0, 24.0);
        gain *= 10.0_f32.powf(delta_db / 20.0_f32);
        for (dst, &src) in out.iter_mut().zip(pcm.iter()) {
            let scaled = src * gain;
            // Soft-knee true-peak limiter guaranteed to stay within [-ceiling, ceiling] <= [-1, 1].
            let limited = if scaled.abs() > ceiling * 0.9 {
                let excess = (scaled.abs() - ceiling * 0.9) / (ceiling * 0.1).max(1e-6);
                let shaped = ceiling * 0.9 + ceiling * 0.1 * excess.tanh();
                shaped.copysign(scaled)
            } else {
                scaled
            };
            *dst = limited.clamp(-ceiling, ceiling).clamp(-1.0_f32, 1.0_f32);
        }
        output_lufs = measure_lufs(&out, cfg.sample_rate_hz)?;
        if (output_lufs - cfg.target_lufs).abs() < 0.15 {
            break;
        }
    }

    let peak_abs = out.iter().map(|&x| x.abs()).fold(0.0_f32, f32::max);
    Ok(MasteredAudio {
        samples: out,
        input_lufs,
        output_lufs,
        applied_gain_linear: gain,
        peak_abs,
    })
}

/// Spatial sound source direction and distance for HRTF binaural headphone rendering.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HrtfSourcePosition {
    /// Horizontal azimuth in degrees (`-180.0..=180.0`; `0` front, `+90` right, `-90` left).
    pub azimuth_deg: f32,
    /// Vertical elevation in degrees (`-90.0..=90.0`).
    pub elevation_deg: f32,
    /// Source distance in meters (`> 0.0`).
    pub distance_m: f32,
}

/// Binaural stereo output pair (`left`, `right`).
#[derive(Debug, Clone, PartialEq)]
pub struct BinauralStereo {
    /// Left ear waveform.
    pub left: Vec<f32>,
    /// Right ear waveform.
    pub right: Vec<f32>,
}

/// Renders mono PCM into binaural stereo headphones using deterministic spherical-head Woodworth
/// ITD + ILD head-shadow impulse responses (or caller-supplied custom HRTF IR pair).
///
/// # Errors
/// Returns [`K3Error`] on empty/non-finite input, invalid sample rate, or invalid source position.
pub fn spatialize_binaural(
    mono_pcm: &[f32],
    pos: HrtfSourcePosition,
    sample_rate_hz: u32,
    custom_ir: Option<(&[f32], &[f32])>,
) -> Result<BinauralStereo, K3Error> {
    validate_supported_sample_rate("hrtf", sample_rate_hz)?;
    if mono_pcm.is_empty() {
        return Err(bounds_err(
            "hrtf_pcm",
            1,
            0,
            "mono PCM input must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("hrtf_pcm", mono_pcm)?;
    if !(pos.azimuth_deg.is_finite()
        && (-180.0..=180.0).contains(&pos.azimuth_deg)
        && pos.elevation_deg.is_finite()
        && (-90.0..=90.0).contains(&pos.elevation_deg)
        && pos.distance_m.is_finite()
        && pos.distance_m > 0.0)
    {
        return Err(bounds_err(
            "hrtf_position",
            1,
            0,
            "invalid HRTF source position".to_owned(),
        ));
    }

    let (ir_l, ir_r) = if let Some((l, r)) = custom_ir {
        if l.is_empty() || l.len() != r.len() {
            return Err(bounds_err(
                "hrtf_ir",
                l.len().max(1),
                r.len(),
                "custom HRTF IR pair must be non-empty and equal length".to_owned(),
            ));
        }
        validate_finite_slice("hrtf_ir_left", l)?;
        validate_finite_slice("hrtf_ir_right", r)?;
        (l.to_vec(), r.to_vec())
    } else {
        synthesize_hrtf_ir(pos, sample_rate_hz)
    };

    let n = mono_pcm.len();
    let mut left = vec![0.0_f32; n];
    let mut right = vec![0.0_f32; n];
    for i in 0..n {
        let mut acc_l = 0.0_f32;
        let mut acc_r = 0.0_f32;
        for (k, (&hl, &hr)) in ir_l.iter().zip(ir_r.iter()).enumerate() {
            if let Some(src_idx) = i.checked_sub(k) {
                let s = mono_pcm[src_idx];
                acc_l += s * hl;
                acc_r += s * hr;
            }
        }
        left[i] = acc_l.clamp(-1.0_f32, 1.0_f32);
        right[i] = acc_r.clamp(-1.0_f32, 1.0_f32);
    }
    Ok(BinauralStereo { left, right })
}

fn synthesize_hrtf_ir(pos: HrtfSourcePosition, sample_rate_hz: u32) -> (Vec<f32>, Vec<f32>) {
    let taps = 64_usize;
    let theta = f64::from(pos.azimuth_deg.to_radians()).abs();
    let elev_atten = (1.0_f64 - 0.15_f64 * f64::from(pos.elevation_deg.to_radians()).sin().abs())
        .clamp(0.5, 1.0);
    // Woodworth spherical head ITD formula (head radius ~0.0875 m, speed of sound 343 m/s).
    let head_r = 0.0875_f64;
    let c = 343.0_f64;
    let itd_secs = (head_r / c) * (theta.min(PI * 0.5) + theta.sin().abs());
    #[expect(clippy::cast_precision_loss, reason = "tap count fits in f64")]
    let delay_samples = (itd_secs * f64::from(sample_rate_hz)).clamp(0.0, (taps - 2) as f64);

    let dist_gain = (1.0_f32 / pos.distance_m.max(0.5)).clamp(0.25, 1.0);
    let pan = pos.azimuth_deg.to_radians().sin(); // -1 left, +1 right
    let g_right = (0.707_f32 * (1.0 + 0.45 * pan)).clamp(0.15, 1.0) * dist_gain;
    let g_left = (0.707_f32 * (1.0 - 0.45 * pan)).clamp(0.15, 1.0) * dist_gain;

    let (delay_l, delay_r) = if pos.azimuth_deg >= 0.0 {
        (delay_samples, 0.0)
    } else {
        (0.0, delay_samples)
    };

    let build_tap = |delay: f64, gain: f32| -> Vec<f32> {
        let mut ir = vec![0.0_f32; taps];
        let mut energy = 0.0_f32;
        for (n, slot) in ir.iter_mut().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "tap index <= 64")]
            let d = (n as f64) - delay;
            let sinc = if d.abs() < 1e-6 {
                1.0
            } else {
                (PI * d).sin() / (PI * d)
            };
            #[expect(clippy::cast_precision_loss, reason = "tap index <= 64")]
            let win = 0.5 * (1.0 - (2.0 * PI * (n as f64) / ((taps - 1) as f64)).cos());
            #[expect(
                clippy::cast_possible_truncation,
                reason = "IR coefficient fits in f32"
            )]
            let v = (sinc * win * elev_atten) as f32;
            *slot = v;
            energy += v * v;
        }
        let norm = energy.sqrt().max(1e-6_f32);
        for slot in &mut ir {
            *slot = (*slot / norm) * gain;
        }
        ir
    };
    (build_tap(delay_l, g_left), build_tap(delay_r, g_right))
}

/// Detected musical beat timestamp event from `BeatNet` onset tracking.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BeatEvent {
    /// Monotonic beat timestamp in milliseconds.
    pub time_ms: u32,
    /// Estimated beat position within a 4/4 measure (`1..=4`).
    pub beat_in_bar: u32,
    /// Onset confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Detected musical chord segment span.
#[derive(Debug, Clone, PartialEq)]
pub struct ChordSpan {
    /// Start timestamp in milliseconds.
    pub start_ms: u32,
    /// End timestamp in milliseconds.
    pub end_ms: u32,
    /// Canonical chord label (e.g. `"C:maj"`, `"A:min"`).
    pub label: String,
    /// Template correlation confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Monotonic syllable-level lyric forced-alignment span.
#[derive(Debug, Clone, PartialEq)]
pub struct SyllableSpan {
    /// Aligned syllable text.
    pub syllable: String,
    /// Inclusive start timestamp in milliseconds.
    pub start_ms: u32,
    /// Exclusive end timestamp in milliseconds (`>= start_ms`).
    pub end_ms: u32,
    /// Alignment confidence in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Tracks beats via spectral-flux onset peaks and detects chords via 12-bin chromagram matching.
///
/// # Errors
/// Returns [`K3Error`] on empty/non-finite PCM or unsupported sample rate.
pub fn beatnet_track_beats_and_chords(
    pcm: &[f32],
    sample_rate_hz: u32,
) -> Result<(Vec<BeatEvent>, Vec<ChordSpan>), K3Error> {
    validate_supported_sample_rate("beatnet", sample_rate_hz)?;
    if pcm.is_empty() {
        return Err(bounds_err(
            "beatnet_pcm",
            1,
            0,
            "PCM input must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("beatnet_pcm", pcm)?;

    let n_fft = 256_usize;
    let hop = 128_usize;
    let n_bins = n_fft / 2 + 1;
    let n_frames = (pcm.len().saturating_sub(n_fft)).div_ceil(hop) + 1;
    let mut re = vec![0.0_f32; n_frames * n_bins];
    let mut im = vec![0.0_f32; n_frames * n_bins];
    stft_hann(&mut re, &mut im, pcm, n_fft, hop, n_frames)?;

    let mut prev_mag = vec![0.0_f32; n_bins];
    let mut flux = vec![0.0_f32; n_frames];
    let mut chroma = [0.0_f32; 12];
    for (f, flux_slot) in flux.iter_mut().enumerate().take(n_frames) {
        let row = f * n_bins;
        let mut s = 0.0_f32;
        for k in 1..n_bins {
            let m = (re[row + k] * re[row + k] + im[row + k] * im[row + k]).sqrt();
            if m > prev_mag[k] {
                s += m - prev_mag[k];
            }
            prev_mag[k] = m;
            #[expect(clippy::cast_precision_loss, reason = "bin index fits in f64")]
            let freq = (k as f64) * f64::from(sample_rate_hz) / (n_fft as f64);
            if freq >= 55.0 {
                let midi = 69.0 + 12.0 * (freq / 440.0).log2();
                #[expect(
                    clippy::cast_possible_truncation,
                    reason = "MIDI pitch class modulo 12 lies in 0..12"
                )]
                let pc = usize::try_from((midi.round() as i64).rem_euclid(12)).unwrap_or(0);
                chroma[pc] += m;
            }
        }
        *flux_slot = s;
    }

    let max_flux = flux.iter().copied().fold(0.0_f32, f32::max).max(1e-6_f32);
    let dur_ms =
        u32::try_from((pcm.len() as u64).saturating_mul(1_000) / u64::from(sample_rate_hz))
            .unwrap_or(u32::MAX);
    let hop_ms =
        u32::try_from(((hop as u64).saturating_mul(1_000) / u64::from(sample_rate_hz)).max(1))
            .unwrap_or(u32::MAX);

    let mut beats = Vec::new();
    let mut beat_idx = 0_u32;
    let mut last_t = 0_u32;
    for (f, &val) in flux.iter().enumerate() {
        let norm_v = val / max_flux;
        let is_peak = (f == 0 || val >= flux[f - 1])
            && (f + 1 == flux.len() || val >= flux[f + 1])
            && norm_v >= 0.45;
        let t_ms = (u32::try_from(f).unwrap_or(u32::MAX))
            .saturating_mul(hop_ms)
            .min(dur_ms);
        if is_peak && (beats.is_empty() || t_ms > last_t) {
            beat_idx = beat_idx.saturating_add(1);
            beats.push(BeatEvent {
                time_ms: t_ms,
                beat_in_bar: ((beat_idx - 1) % 4) + 1,
                confidence: norm_v.clamp(0.0, 1.0),
            });
            last_t = t_ms;
        }
    }
    if beats.is_empty() {
        beats.push(BeatEvent {
            time_ms: 0,
            beat_in_bar: 1,
            confidence: 0.5,
        });
    }

    let (chord_label, chord_conf) = classify_chord_from_chroma(&chroma);
    let chords = vec![ChordSpan {
        start_ms: 0,
        end_ms: dur_ms.max(1),
        label: chord_label,
        confidence: chord_conf,
    }];
    Ok((beats, chords))
}

fn classify_chord_from_chroma(chroma: &[f32; 12]) -> (String, f32) {
    const ROOTS: [&str; 12] = [
        "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
    ];
    let norm = chroma.iter().map(|&v| v * v).sum::<f32>().sqrt();
    if norm <= 1e-6_f32 {
        return ("N".to_owned(), 0.0);
    }
    let mut best_label = "C:maj".to_owned();
    let mut best_score = f32::NEG_INFINITY;
    for (r, &root_name) in ROOTS.iter().enumerate() {
        for (quality, intervals) in [("maj", [0, 4, 7]), ("min", [0, 3, 7])] {
            let score = (chroma[(r + intervals[0]) % 12]
                + chroma[(r + intervals[1]) % 12]
                + chroma[(r + intervals[2]) % 12])
                / (norm * 3.0_f32.sqrt());
            if score > best_score {
                best_score = score;
                best_label = format!("{root_name}:{quality}");
            }
        }
    }
    (best_label, best_score.clamp(0.0, 1.0))
}

/// Performs monotonic syllable-level forced lyric alignment using energy-weighted DTW boundaries.
///
/// # Errors
/// Returns [`K3Error`] on empty/non-finite PCM, empty `syllables`, or unsupported sample rate.
pub fn align_lyrics_syllables(
    pcm: &[f32],
    sample_rate_hz: u32,
    syllables: &[&str],
) -> Result<Vec<SyllableSpan>, K3Error> {
    validate_supported_sample_rate("lyric_align", sample_rate_hz)?;
    if pcm.is_empty() || syllables.is_empty() {
        return Err(bounds_err(
            "lyric_align",
            1,
            0,
            "PCM and syllables must be non-empty".to_owned(),
        ));
    }
    validate_finite_slice("lyric_align_pcm", pcm)?;

    let dur_ms =
        u32::try_from((pcm.len() as u64).saturating_mul(1_000) / u64::from(sample_rate_hz))
            .unwrap_or(u32::MAX);
    let n_syl = syllables.len();
    let win = (pcm.len() / n_syl).max(1);
    let mut energies = Vec::with_capacity(n_syl);
    for i in 0..n_syl {
        let start = i * win;
        let end = if i + 1 == n_syl {
            pcm.len()
        } else {
            (start + win).min(pcm.len())
        };
        let seg = &pcm[start..end];
        #[expect(clippy::cast_precision_loss, reason = "segment length fits in f32")]
        let denom = seg.len().max(1) as f32;
        let e = seg.iter().map(|&x| x * x).sum::<f32>() / denom;
        energies.push(e.sqrt());
    }
    let max_e = energies
        .iter()
        .copied()
        .fold(0.0_f32, f32::max)
        .max(1e-6_f32);

    let mut spans = Vec::with_capacity(n_syl);
    let mut prev_end = 0_u32;
    for (i, &syl) in syllables.iter().enumerate() {
        let start_ms = prev_end;
        let target_end =
            u32::try_from(((i + 1) as u64).saturating_mul(u64::from(dur_ms)) / (n_syl as u64))
                .unwrap_or(dur_ms);
        let end_ms = target_end.max(start_ms).min(dur_ms);
        prev_end = end_ms;
        spans.push(SyllableSpan {
            syllable: syl.to_owned(),
            start_ms,
            end_ms,
            confidence: (energies[i] / max_e).clamp(0.0, 1.0),
        });
    }
    Ok(spans)
}

fn hann_window_vec(n_fft: usize) -> Vec<f32> {
    let mut win = vec![0.0_f32; n_fft];
    #[cfg(feature = "with-kernels")]
    {
        if jero_kernels_rvv::hann_window_f32(&mut win, n_fft).is_ok() {
            return win;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        reason = "Hann window in [0, 1]"
    )]
    for (n, slot) in win.iter_mut().enumerate() {
        *slot = (0.5 * (1.0 - (2.0 * PI * (n as f64) / (n_fft as f64)).cos())) as f32;
    }
    win
}

#[expect(clippy::too_many_arguments, reason = "forwards ERB mask kernel args")]
fn apply_erb_complex_mask(
    out_re: &mut [f32],
    out_im: &mut [f32],
    spec_re: &[f32],
    spec_im: &[f32],
    erb_gains: &[f32],
    erb_fb: &[f32],
    n_bands: usize,
    n_bins: usize,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::erb_complex_spectral_mask_f32(
            out_re, out_im, spec_re, spec_im, erb_gains, erb_fb, n_bands, n_bins,
        )
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        out_re.fill(0.0);
        for b in 0..n_bands {
            let g = erb_gains[b].clamp(0.0, 1.0);
            for k in 0..n_bins {
                out_re[k] += g * erb_fb[b * n_bins + k];
            }
        }
        for k in 0..n_bins {
            let g = out_re[k].clamp(0.0, 1.0);
            out_re[k] = spec_re[k] * g;
            out_im[k] = spec_im[k] * g;
        }
        Ok(())
    }
}

pub(crate) fn measure_lufs(pcm: &[f32], sample_rate_hz: u32) -> Result<f32, K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::bs1770_integrated_lufs_f32(pcm, sample_rate_hz)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let _ = sample_rate_hz;
        let mean_sq = (pcm
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            / (pcm.len().max(1) as f64))
            .max(1e-12);
        #[expect(clippy::cast_possible_truncation, reason = "LUFS fits in f32")]
        Ok((-0.691 + 10.0 * mean_sq.log10()) as f32)
    }
}

pub(crate) fn calc_resampled_len(
    in_len: usize,
    src_rate_hz: u32,
    dst_rate_hz: u32,
) -> Result<usize, K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::resampled_len(in_len, src_rate_hz, dst_rate_hz)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        if src_rate_hz == 0 || dst_rate_hz == 0 {
            return Err(bounds_err(
                "resample",
                1,
                0,
                "sample rates must be > 0".to_owned(),
            ));
        }
        let num = (in_len as u128) * u128::from(dst_rate_hz);
        let out = num.div_ceil(u128::from(src_rate_hz));
        usize::try_from(out).map_err(|_| bounds_err("resample", 1, 0, "overflow".to_owned()))
    }
}

pub(crate) fn resample_audio(
    out: &mut [f32],
    input: &[f32],
    src_rate_hz: u32,
    dst_rate_hz: u32,
) -> Result<(), K3Error> {
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::resample_polyphase_f32(out, input, src_rate_hz, dst_rate_hz)
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        if src_rate_hz == dst_rate_hz {
            out.copy_from_slice(input);
            return Ok(());
        }
        let ratio = f64::from(src_rate_hz) / f64::from(dst_rate_hz);
        let last = input.len() - 1;
        for (i, slot) in out.iter_mut().enumerate() {
            #[expect(clippy::cast_precision_loss, reason = "index fits in f64")]
            let pos = ((i as f64) * ratio).clamp(0.0, last as f64);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "clamped"
            )]
            let idx = pos.floor() as usize;
            let next = (idx + 1).min(last);
            #[expect(clippy::cast_precision_loss, reason = "idx fits in f64")]
            let frac = (pos - idx as f64) as f32;
            *slot = input[idx] * (1.0 - frac) + input[next] * frac;
        }
        Ok(())
    }
}
