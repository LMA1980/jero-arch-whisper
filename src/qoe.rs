//! No-reference perceptual audio `QoE` predictors emitting validated `jero_core::QoeScorecard`
//! payloads:
//! - `UTMOSv2` speech naturalness MOS predictor (`1.0..=5.0`).
//! - `DNSMOS` speech signal/background/overall MOS predictor (`1.0..=5.0`).
//! - `Audiobox-Aesthetics` 4-axis music & audio quality predictor.

use jero_core::{
    CalibratedPreferenceScore, K3Error, ModelWeights, PerceptualMetricKind, QoeScorecard,
    is_valid_sha256_hex,
};

use crate::diarization::sigmoid_f32;
use crate::ops::{bounds_err, matvec_any, validate_finite_slice};
use crate::restoration::{calc_resampled_len, resample_audio, validate_supported_sample_rate};
use crate::weights::{require_1d_f32, require_2d_matvec};

/// Feature vector dimension extracted per audio analysis window for `QoE` predictors.
pub const QOE_WINDOW_FEATURE_DIM: usize = 6;

/// Configuration shared across `UTMOSv2`, `DNSMOS`, and `Audiobox-Aesthetics` predictors.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioQoeConfig {
    /// Input PCM sample rate in Hertz (`16_000`, `24_000`, `44_100`, or `48_000`).
    pub sample_rate_hz: u32,
    /// Window size in samples at `16 kHz` used for chunked temporal mean pooling.
    pub window_samples: usize,
    /// Window hop advance in samples at `16 kHz`.
    pub hop_samples: usize,
    /// Full 64-char SHA-256 hex digest identifying the judge model artifact.
    pub model_digest: String,
    /// Minimum aggregate normalized score in `[0.0, 1.0]` for scorecard pass gate.
    pub threshold: f32,
    /// Calibration schema version identifier.
    pub calibration_version: String,
}

impl AudioQoeConfig {
    /// Validates sample rate, windowing, SHA-256 digest, and threshold bounds.
    ///
    /// # Errors
    /// Returns [`K3Error`] if any field violates invariants.
    pub fn validate(&self) -> Result<(), K3Error> {
        validate_supported_sample_rate("audio_qoe", self.sample_rate_hz)?;
        if self.window_samples < 32
            || self.hop_samples == 0
            || self.hop_samples > self.window_samples
        {
            return Err(bounds_err(
                "audio_qoe_window",
                32,
                self.window_samples,
                "window_samples must be >= 32 and hop_samples in 1..=window_samples".to_owned(),
            ));
        }
        if !is_valid_sha256_hex(&self.model_digest) {
            return Err(bounds_err(
                "audio_qoe_digest",
                64,
                self.model_digest.len(),
                "model_digest must be a 64-character hex SHA-256 string".to_owned(),
            ));
        }
        if !(self.threshold.is_finite() && (0.0..=1.0).contains(&self.threshold)) {
            return Err(bounds_err(
                "audio_qoe_threshold",
                1,
                0,
                format!(
                    "threshold ({}) must be finite in [0.0, 1.0]",
                    self.threshold
                ),
            ));
        }
        if self.calibration_version.is_empty() {
            return Err(bounds_err(
                "audio_qoe_version",
                1,
                0,
                "calibration_version must not be empty".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Output of the no-reference `UTMOSv2` speech naturalness predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct UtmosV2Result {
    /// Raw predicted Mean Opinion Score strictly in `[1.0, 5.0]`.
    pub mos: f32,
    /// Calibrated normalized score strictly in `[0.0, 1.0]`.
    pub normalized: f32,
    /// Validated `jero-core` scorecard carrying exact SHA-256 model digest.
    pub scorecard: QoeScorecard,
}

/// Output of the no-reference `DNSMOS` speech quality predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct DnsMosResult {
    /// Speech signal distortion MOS in `[1.0, 5.0]`.
    pub sig_mos: f32,
    /// Background noise intrusiveness MOS in `[1.0, 5.0]`.
    pub bak_mos: f32,
    /// Overall quality MOS in `[1.0, 5.0]`.
    pub ovrl_mos: f32,
    /// Validated `jero-core` scorecard carrying all three axes.
    pub scorecard: QoeScorecard,
}

/// Output of the 4-axis `Audiobox-Aesthetics` music/audio `QoE` predictor.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioboxAestheticsResult {
    /// Production Quality axis (`1.0..=10.0`).
    pub production_quality: f32,
    /// Production Complexity axis (`1.0..=10.0`).
    pub production_complexity: f32,
    /// Content Enjoyment axis (`1.0..=10.0`).
    pub content_enjoyment: f32,
    /// Content Usefulness axis (`1.0..=10.0`).
    pub content_usefulness: f32,
    /// Validated `jero-core` scorecard with `PerceptualMetricKind::AudioboxAesthetics` entries.
    pub scorecard: QoeScorecard,
}

/// Predicts speech naturalness MOS via `UTMOSv2` with automatic resampling guard to `16 kHz`.
///
/// # Errors
/// Returns [`K3Error`] on invalid config/audio or missing/corrupted model weights.
pub fn predict_utmos_v2(
    subject_id: &str,
    pcm: &[f32],
    weights: &dyn ModelWeights,
    cfg: &AudioQoeConfig,
) -> Result<UtmosV2Result, K3Error> {
    cfg.validate()?;
    let pcm_16k = resample_to_16k_if_needed(pcm, cfg.sample_rate_hz)?;
    let pooled = extract_pooled_audio_features(&pcm_16k, cfg.window_samples, cfg.hop_samples)?;

    let w = require_2d_matvec(weights, &["utmos.head.weight"], 1, QOE_WINDOW_FEATURE_DIM)?;
    let b = require_1d_f32(weights, &["utmos.head.bias"], 1)?;
    let mut out = [0.0_f32; 1];
    matvec_any(&mut out, &w, &pooled)?;
    let norm = sigmoid_f32(out[0] + b[0]).clamp(0.0_f32, 1.0_f32);
    let mos = (1.0_f32 + 4.0_f32 * norm).clamp(1.0_f32, 5.0_f32);

    let entry = CalibratedPreferenceScore {
        axis: "naturalness".to_owned(),
        metric: PerceptualMetricKind::UtmosV2,
        direction: PerceptualMetricKind::UtmosV2.direction(),
        raw_value: mos,
        calibrated_score: norm,
        model_digest: cfg.model_digest.clone(),
    };
    let scorecard = build_scorecard(subject_id, vec![entry], norm, cfg)?;
    Ok(UtmosV2Result {
        mos,
        normalized: norm,
        scorecard,
    })
}

/// Predicts `DNSMOS` signal, background, and overall speech MOS with automatic resampling to `16 kHz`.
///
/// # Errors
/// Returns [`K3Error`] on invalid config/audio or missing/corrupted model weights.
pub fn predict_dnsmos(
    subject_id: &str,
    pcm: &[f32],
    weights: &dyn ModelWeights,
    cfg: &AudioQoeConfig,
) -> Result<DnsMosResult, K3Error> {
    cfg.validate()?;
    let pcm_16k = resample_to_16k_if_needed(pcm, cfg.sample_rate_hz)?;
    let pooled = extract_pooled_audio_features(&pcm_16k, cfg.window_samples, cfg.hop_samples)?;

    let w = require_2d_matvec(weights, &["dnsmos.head.weight"], 3, QOE_WINDOW_FEATURE_DIM)?;
    let b = require_1d_f32(weights, &["dnsmos.head.bias"], 3)?;
    let mut out = [0.0_f32; 3];
    matvec_any(&mut out, &w, &pooled)?;
    let norm = [
        sigmoid_f32(out[0] + b[0]).clamp(0.0_f32, 1.0_f32),
        sigmoid_f32(out[1] + b[1]).clamp(0.0_f32, 1.0_f32),
        sigmoid_f32(out[2] + b[2]).clamp(0.0_f32, 1.0_f32),
    ];
    let mos = norm.map(|n| (1.0_f32 + 4.0_f32 * n).clamp(1.0_f32, 5.0_f32));
    let axes = ["signal_quality", "background_noise", "overall_quality"];
    let scores: Vec<CalibratedPreferenceScore> = axes
        .iter()
        .enumerate()
        .map(|(i, &axis)| CalibratedPreferenceScore {
            axis: axis.to_owned(),
            metric: PerceptualMetricKind::DnsMos,
            direction: PerceptualMetricKind::DnsMos.direction(),
            raw_value: mos[i],
            calibrated_score: norm[i],
            model_digest: cfg.model_digest.clone(),
        })
        .collect();
    let agg = ((norm[0] + norm[1] + norm[2]) / 3.0_f32).clamp(0.0_f32, 1.0_f32);
    let scorecard = build_scorecard(subject_id, scores, agg, cfg)?;
    Ok(DnsMosResult {
        sig_mos: mos[0],
        bak_mos: mos[1],
        ovrl_mos: mos[2],
        scorecard,
    })
}

/// Predicts 4-axis `Audiobox-Aesthetics` scores (`Production Quality`, `Production Complexity`,
/// `Content Enjoyment`, `Content Usefulness`).
///
/// # Errors
/// Returns [`K3Error`] on invalid config/audio or missing/corrupted model weights.
pub fn predict_audiobox_aesthetics(
    subject_id: &str,
    pcm: &[f32],
    weights: &dyn ModelWeights,
    cfg: &AudioQoeConfig,
) -> Result<AudioboxAestheticsResult, K3Error> {
    cfg.validate()?;
    let pcm_16k = resample_to_16k_if_needed(pcm, cfg.sample_rate_hz)?;
    let pooled = extract_pooled_audio_features(&pcm_16k, cfg.window_samples, cfg.hop_samples)?;

    let w = require_2d_matvec(
        weights,
        &["audiobox.head.weight"],
        4,
        QOE_WINDOW_FEATURE_DIM,
    )?;
    let b = require_1d_f32(weights, &["audiobox.head.bias"], 4)?;
    let mut out = [0.0_f32; 4];
    matvec_any(&mut out, &w, &pooled)?;
    let norms: [f32; 4] =
        core::array::from_fn(|i| sigmoid_f32(out[i] + b[i]).clamp(0.0_f32, 1.0_f32));
    let raw: [f32; 4] = norms.map(|n| (1.0_f32 + 9.0_f32 * n).clamp(1.0_f32, 10.0_f32));
    let axes = [
        "production_quality",
        "production_complexity",
        "content_enjoyment",
        "content_usefulness",
    ];
    let scores: Vec<CalibratedPreferenceScore> = axes
        .iter()
        .enumerate()
        .map(|(i, &axis)| CalibratedPreferenceScore {
            axis: axis.to_owned(),
            metric: PerceptualMetricKind::AudioboxAesthetics,
            direction: PerceptualMetricKind::AudioboxAesthetics.direction(),
            raw_value: raw[i],
            calibrated_score: norms[i],
            model_digest: cfg.model_digest.clone(),
        })
        .collect();
    let agg = ((norms[0] + norms[1] + norms[2] + norms[3]) * 0.25_f32).clamp(0.0_f32, 1.0_f32);
    let scorecard = build_scorecard(subject_id, scores, agg, cfg)?;
    Ok(AudioboxAestheticsResult {
        production_quality: raw[0],
        production_complexity: raw[1],
        content_enjoyment: raw[2],
        content_usefulness: raw[3],
        scorecard,
    })
}

fn build_scorecard(
    subject_id: &str,
    scores: Vec<CalibratedPreferenceScore>,
    aggregate_score: f32,
    cfg: &AudioQoeConfig,
) -> Result<QoeScorecard, K3Error> {
    let card = QoeScorecard {
        subject_id: subject_id.to_owned(),
        scores,
        aggregate_score,
        threshold: cfg.threshold,
        calibration_version: cfg.calibration_version.clone(),
        passed: aggregate_score >= cfg.threshold,
    };
    card.validate()?;
    Ok(card)
}

fn resample_to_16k_if_needed(pcm: &[f32], sample_rate_hz: u32) -> Result<Vec<f32>, K3Error> {
    if pcm.is_empty() {
        return Err(bounds_err(
            "audio_qoe_pcm",
            1,
            0,
            "PCM input must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("audio_qoe_pcm", pcm)?;
    if sample_rate_hz == 16_000 {
        return Ok(pcm.to_vec());
    }
    let out_len = calc_resampled_len(pcm.len(), sample_rate_hz, 16_000)?;
    let mut resampled = vec![0.0_f32; out_len];
    resample_audio(&mut resampled, pcm, sample_rate_hz, 16_000)?;
    Ok(resampled)
}

fn extract_pooled_audio_features(
    pcm_16k: &[f32],
    window: usize,
    hop: usize,
) -> Result<[f32; QOE_WINDOW_FEATURE_DIM], K3Error> {
    let mut acc = [0.0_f32; QOE_WINDOW_FEATURE_DIM];
    let mut count = 0_usize;
    let mut start = 0_usize;

    while start < pcm_16k.len() {
        let end = (start + window).min(pcm_16k.len());
        let seg = &pcm_16k[start..end];
        if !seg.is_empty() {
            let feats = window_acoustic_features(seg);
            for (a, &f) in acc.iter_mut().zip(feats.iter()) {
                *a += f;
            }
            count += 1;
        }
        if end >= pcm_16k.len() {
            break;
        }
        start += hop;
    }

    if count == 0 {
        return Err(bounds_err(
            "audio_qoe_features",
            1,
            0,
            "failed to extract any QoE feature windows".to_owned(),
        ));
    }
    #[expect(clippy::cast_precision_loss, reason = "window count fits in f32")]
    let inv = 1.0_f32 / (count as f32);
    for slot in &mut acc {
        *slot *= inv;
    }
    validate_finite_slice("audio_qoe_features", &acc)?;
    Ok(acc)
}

fn window_acoustic_features(seg: &[f32]) -> [f32; QOE_WINDOW_FEATURE_DIM] {
    #[expect(clippy::cast_precision_loss, reason = "window len fits in f32")]
    let inv_n = 1.0_f32 / (seg.len() as f32);
    let rms = (seg.iter().map(|&x| x * x).sum::<f32>() * inv_n).sqrt();
    let peak = seg.iter().map(|&x| x.abs()).fold(0.0_f32, f32::max);
    let crest = (peak / rms.max(1e-6_f32)).min(10.0) / 10.0;
    let mut zcr = 0_usize;
    let mut diff_sq = 0.0_f32;
    let mut dc = 0.0_f32;
    for &x in seg {
        dc += x;
    }
    dc *= inv_n;
    for w in seg.windows(2) {
        if (w[0] >= 0.0) != (w[1] >= 0.0) {
            zcr += 1;
        }
        let d = w[1] - w[0];
        diff_sq += d * d;
    }
    #[expect(clippy::cast_precision_loss, reason = "window len fits in f32")]
    let zcr_rate = (zcr as f32) / (seg.len().saturating_sub(1).max(1) as f32);
    let hf_ratio = ((diff_sq * inv_n).sqrt() / rms.max(1e-6_f32)).min(2.0) * 0.5;
    // Tonal smoothness proxy: clean harmonics have high autocorrelation lag-1, white noise near 0.
    let mut num = 0.0_f32;
    let mut den = 0.0_f32;
    for w in seg.windows(2) {
        let a = w[0] - dc;
        let b = w[1] - dc;
        num += a * b;
        den += a * a;
    }
    let autocorr = (num / den.max(1e-8_f32)).clamp(-1.0, 1.0);
    [rms, peak, crest, zcr_rate, hf_ratio, autocorr]
}
