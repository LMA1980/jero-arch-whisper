//! Audio provenance and anti-spoofing:
//! - Sample-localized `AudioSeal` imperceptible watermark embedding and detection (`16–48 kHz`),
//!   emitting validated `jero_core::MediaProvenanceEnvelope` metadata.
//! - `AASIST` spectro-temporal heterogeneous graph deepfake voice anti-spoofing detector.

use core::f64::consts::PI;
use jero_core::{
    K3Error, MediaProvenanceEnvelope, ModelWeights, WatermarkScheme, is_valid_sha256_hex,
};

use crate::diarization::sigmoid_f32;
use crate::ops::{bounds_err, checked_mul, matvec_any, validate_finite_slice};
use crate::restoration::{calc_resampled_len, resample_audio, validate_supported_sample_rate};
use crate::weights::{require_1d_f32, require_2d_matvec};

/// Configuration for sample-localized `AudioSeal` watermark embedding and detection.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSealConfig {
    /// Sample rate in Hertz (`16_000`, `24_000`, `44_100`, or `48_000`).
    pub sample_rate_hz: u32,
    /// Exact payload length in bits (`1..=128`).
    pub payload_bit_len: u32,
    /// Per-window detection localization size in samples.
    pub window_samples: usize,
    /// Minimum perceptual SNR floor in dB enforced during embedding.
    pub min_snr_db: f32,
    /// Nominal carrier amplitude before SNR clamping.
    pub strength: f32,
    /// Full 64-character hex SHA-256 digest of the C2PA manifest store.
    pub c2pa_manifest_sha256: String,
    /// Minimum correlation confidence threshold for watermark presence.
    pub detection_threshold: f32,
}

impl AudioSealConfig {
    /// Validates sample rate, payload bit length, SNR floor, strength, and C2PA digest.
    ///
    /// # Errors
    /// Returns [`K3Error`] on any invalid parameter.
    pub fn validate(&self) -> Result<(), K3Error> {
        validate_supported_sample_rate("audioseal", self.sample_rate_hz)?;
        if self.payload_bit_len == 0 || self.payload_bit_len > 128 {
            return Err(bounds_err(
                "audioseal_bits",
                16,
                self.payload_bit_len as usize,
                "payload_bit_len must be in 1..=128".to_owned(),
            ));
        }
        if self.window_samples < 32 {
            return Err(bounds_err(
                "audioseal_window",
                32,
                self.window_samples,
                "window_samples must be >= 32".to_owned(),
            ));
        }
        if !(self.min_snr_db.is_finite() && (10.0..=60.0).contains(&self.min_snr_db)) {
            return Err(bounds_err(
                "audioseal_snr",
                1,
                0,
                format!("min_snr_db ({}) must be in [10.0, 60.0]", self.min_snr_db),
            ));
        }
        if !(self.strength.is_finite() && self.strength > 0.0 && self.strength <= 0.25) {
            return Err(bounds_err(
                "audioseal_strength",
                1,
                0,
                format!("strength ({}) must be in (0.0, 0.25]", self.strength),
            ));
        }
        if !is_valid_sha256_hex(&self.c2pa_manifest_sha256) {
            return Err(bounds_err(
                "audioseal_c2pa",
                64,
                self.c2pa_manifest_sha256.len(),
                "c2pa_manifest_sha256 must be a full 64-character hex SHA-256 digest".to_owned(),
            ));
        }
        if !(self.detection_threshold.is_finite()
            && (0.0..=1.0).contains(&self.detection_threshold))
        {
            return Err(bounds_err(
                "audioseal_threshold",
                1,
                0,
                "detection_threshold must be finite in [0.0, 1.0]".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Output of `AudioSeal` watermark embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSealEmbedResult {
    /// Watermarked PCM samples clamped strictly to `[-1.0, 1.0]`.
    pub watermarked: Vec<f32>,
    /// Measured perceptual SNR between original signal and watermark delta in dB.
    pub snr_db: f32,
    /// Packed payload bytes (`len == payload_bit_len.div_ceil(8)`).
    pub payload_bytes: Vec<u8>,
}

/// Output of `AudioSeal` localized watermark detection.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioSealDetectResult {
    /// Per-window watermark presence probabilities in `[0.0, 1.0]`.
    pub window_probs: Vec<f32>,
    /// Decoded message bits (`0` or `1`, length == `payload_bit_len`).
    pub decoded_bits: Vec<u8>,
    /// Packed decoded payload bytes (`len == payload_bit_len.div_ceil(8)`).
    pub decoded_bytes: Vec<u8>,
    /// Aggregate verification confidence in `[0.0, 1.0]`.
    pub confidence: f32,
    /// Whether the watermark exceeded `detection_threshold`.
    pub detected: bool,
    /// Validated `jero-core` provenance envelope.
    pub provenance: MediaProvenanceEnvelope,
}

/// Embeds an imperceptible, sample-localized spread-spectrum `AudioSeal` watermark in the
/// resampling-invariant mid-band (`1.2 kHz..=5.6 kHz`) while enforcing perceptual SNR floor bounds.
///
/// # Errors
/// Returns [`K3Error`] on invalid config, empty/non-finite PCM, or wrong bit vector length.
pub fn audioseal_embed(
    pcm: &[f32],
    message_bits: &[u8],
    cfg: &AudioSealConfig,
) -> Result<AudioSealEmbedResult, K3Error> {
    cfg.validate()?;
    if pcm.is_empty() {
        return Err(bounds_err(
            "audioseal_pcm",
            1,
            0,
            "PCM input must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("audioseal_pcm", pcm)?;
    let n_bits = cfg.payload_bit_len as usize;
    if message_bits.len() != n_bits || message_bits.iter().any(|&b| b > 1) {
        return Err(bounds_err(
            "audioseal_bits",
            n_bits,
            message_bits.len(),
            format!("message_bits must have length {n_bits} containing only 0/1"),
        ));
    }

    let n = pcm.len();
    let mut delta = vec![0.0_f32; n];
    #[expect(clippy::cast_precision_loss, reason = "bit count <= 128")]
    let inv_sqrt_bits = 1.0_f32 / (n_bits as f32).sqrt();
    for (b_idx, &bit) in message_bits.iter().enumerate() {
        let sign = if bit == 1 { 1.0_f32 } else { -1.0_f32 };
        let freq_hz = carrier_freq_hz(b_idx, n_bits);
        for (i, d_slot) in delta.iter_mut().enumerate() {
            let t = f64::from(u32::try_from(i).unwrap_or(u32::MAX)) / f64::from(cfg.sample_rate_hz);
            #[expect(clippy::cast_possible_truncation, reason = "sine in [-1, 1]")]
            let carrier = (2.0 * PI * freq_hz * t).sin() as f32;
            *d_slot += sign * carrier * inv_sqrt_bits;
        }
    }

    // Scale watermark delta to satisfy nominal strength AND perceptual SNR floor.
    #[expect(clippy::cast_precision_loss, reason = "sample count fits in f32")]
    let n_f32 = n as f32;
    let sig_pow: f32 = pcm.iter().map(|&x| x * x).sum::<f32>() / n_f32;
    let raw_del_pow: f32 = delta.iter().map(|&x| x * x).sum::<f32>() / n_f32;
    let mut scale = cfg.strength;
    if sig_pow > 1e-10_f32 && raw_del_pow > 1e-10_f32 {
        let max_del_pow = sig_pow / 10.0_f32.powf(cfg.min_snr_db / 10.0_f32);
        let max_scale = (max_del_pow / raw_del_pow).sqrt();
        scale = scale.min(max_scale);
    }

    let mut watermarked = Vec::with_capacity(n);
    let mut eff_del_pow = 0.0_f32;
    for (&x, &d) in pcm.iter().zip(delta.iter()) {
        let w = (x + scale * d).clamp(-1.0_f32, 1.0_f32);
        let diff = w - x;
        eff_del_pow += diff * diff;
        watermarked.push(w);
    }
    eff_del_pow = (eff_del_pow / n_f32).max(1e-12_f32);
    let snr_db = 10.0_f32 * (sig_pow.max(1e-12_f32) / eff_del_pow).log10();

    Ok(AudioSealEmbedResult {
        watermarked,
        snr_db,
        payload_bytes: pack_bits(message_bits),
    })
}

/// Detects sample-localized `AudioSeal` watermarks and decodes message bits, returning a
/// validated [`MediaProvenanceEnvelope`].
///
/// # Errors
/// Returns [`K3Error`] on invalid config or empty/non-finite PCM.
pub fn audioseal_detect(
    pcm: &[f32],
    cfg: &AudioSealConfig,
) -> Result<AudioSealDetectResult, K3Error> {
    cfg.validate()?;
    if pcm.is_empty() {
        return Err(bounds_err(
            "audioseal_pcm",
            1,
            0,
            "PCM input must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("audioseal_pcm", pcm)?;

    let n_bits = cfg.payload_bit_len as usize;
    let mut decoded_bits = Vec::with_capacity(n_bits);
    let mut abs_corrs = Vec::with_capacity(n_bits);

    for b_idx in 0..n_bits {
        let freq_hz = carrier_freq_hz(b_idx, n_bits);
        let mut corr = 0.0_f64;
        let mut norm = 0.0_f64;
        for (i, &sample) in pcm.iter().enumerate() {
            let t = f64::from(u32::try_from(i).unwrap_or(u32::MAX)) / f64::from(cfg.sample_rate_hz);
            let carrier = (2.0 * PI * freq_hz * t).sin();
            corr += f64::from(sample) * carrier;
            norm += carrier * carrier;
        }
        let proj = if norm > 0.0 { corr / norm } else { 0.0 };
        decoded_bits.push(u8::from(proj >= 0.0));
        #[expect(
            clippy::cast_possible_truncation,
            reason = "correlation magnitude fits in f32"
        )]
        let corr_f32 = proj.abs() as f32;
        abs_corrs.push(corr_f32);
    }

    // Compute localized per-window detection probabilities.
    let mut window_probs = Vec::new();
    #[expect(clippy::cast_precision_loss, reason = "bit count <= 128")]
    let n_bits_f32 = n_bits as f32;
    for chunk in pcm.chunks(cfg.window_samples) {
        let offset = chunk.as_ptr() as usize - pcm.as_ptr() as usize;
        let start_idx = offset / size_of::<f32>();
        let mut energy = 0.0_f32;
        for (b_idx, &bit) in decoded_bits.iter().enumerate() {
            let sign = if bit == 1 { 1.0_f64 } else { -1.0_f64 };
            let freq_hz = carrier_freq_hz(b_idx, n_bits);
            let mut dot = 0.0_f64;
            let mut cnorm = 0.0_f64;
            for (j, &s) in chunk.iter().enumerate() {
                let t = f64::from(u32::try_from(start_idx + j).unwrap_or(u32::MAX))
                    / f64::from(cfg.sample_rate_hz);
                let carrier = (2.0 * PI * freq_hz * t).sin();
                dot += f64::from(s) * carrier;
                cnorm += carrier * carrier;
            }
            if cnorm > 0.0 {
                #[expect(clippy::cast_possible_truncation, reason = "projection fits in f32")]
                let term = ((dot / cnorm) * sign) as f32;
                energy += term;
            }
        }
        let mean_proj = energy / n_bits_f32;
        let p = sigmoid_f32(mean_proj * 2_500.0 - 0.5).clamp(0.0_f32, 1.0_f32);
        window_probs.push(p);
    }

    let mean_corr = abs_corrs.iter().copied().sum::<f32>() / n_bits_f32;
    let confidence = sigmoid_f32(mean_corr * 2_500.0 - 0.5).clamp(0.0_f32, 1.0_f32);
    let detected = confidence >= cfg.detection_threshold;
    let decoded_bytes = pack_bits(&decoded_bits);

    let provenance = MediaProvenanceEnvelope {
        c2pa_manifest_sha256: cfg.c2pa_manifest_sha256.clone(),
        watermark_scheme: WatermarkScheme::AudioSeal,
        payload_bit_len: cfg.payload_bit_len,
        payload_bytes: decoded_bytes.clone(),
        verification_confidence: confidence,
        verified: detected,
    };
    provenance.validate()?;

    Ok(AudioSealDetectResult {
        window_probs,
        decoded_bits,
        decoded_bytes,
        confidence,
        detected,
        provenance,
    })
}

/// Orthogonal carrier spacing across the resampling-invariant `1.2 kHz..=5.6 kHz` band.
fn carrier_freq_hz(bit_idx: usize, total_bits: usize) -> f64 {
    let low = 1_200.0_f64;
    let span = 4_400.0_f64;
    #[expect(clippy::cast_precision_loss, reason = "bit count <= 128")]
    let frac = (bit_idx as f64 + 0.5_f64) / (total_bits.max(1) as f64);
    low + frac * span
}

fn pack_bits(bits: &[u8]) -> Vec<u8> {
    let mut out = vec![0_u8; bits.len().div_ceil(8)];
    for (i, &b) in bits.iter().enumerate() {
        if b != 0 {
            out[i / 8] |= 1_u8 << (i % 8);
        }
    }
    out
}

/// Configuration for the `AASIST` spectro-temporal heterogeneous graph anti-spoofing detector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AasistConfig {
    /// Input audio sample rate in Hertz (`16_000`, `24_000`, `44_100`, or `48_000`).
    pub sample_rate_hz: u32,
    /// Number of spectral graph nodes (`>= 2`).
    pub n_spectral_nodes: usize,
    /// Number of temporal graph nodes (`>= 2`).
    pub n_temporal_nodes: usize,
    /// Graph node hidden embedding width (`>= 2`).
    pub hidden_dim: usize,
    /// Spoof classification probability threshold in `(0.0, 1.0)`.
    pub spoof_threshold: f32,
}

impl Default for AasistConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            n_spectral_nodes: 4,
            n_temporal_nodes: 4,
            hidden_dim: 8,
            spoof_threshold: 0.5,
        }
    }
}

impl AasistConfig {
    /// Validates sample rate, graph dimensions, and classification threshold.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        validate_supported_sample_rate("aasist", self.sample_rate_hz)?;
        if self.n_spectral_nodes < 2 || self.n_temporal_nodes < 2 || self.hidden_dim < 2 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "aasist".to_owned(),
                reason: "graph node counts and hidden_dim must be >= 2".to_owned(),
            });
        }
        if !(self.spoof_threshold.is_finite()
            && self.spoof_threshold > 0.0
            && self.spoof_threshold < 1.0)
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "aasist".to_owned(),
                reason: "spoof_threshold must be strictly in (0.0, 1.0)".to_owned(),
            });
        }
        Ok(())
    }
}

/// Output of `AASIST` deepfake voice anti-spoofing inference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AasistResult {
    /// Raw bonafide class logit.
    pub bonafide_logit: f32,
    /// Raw spoof/deepfake class logit.
    pub spoof_logit: f32,
    /// Softmax probability that the audio is spoofed/synthetic in `[0.0, 1.0]`.
    pub spoof_probability: f32,
    /// Binary classification decision (`spoof_probability >= spoof_threshold`).
    pub is_spoof: bool,
    /// Signed log-likelihood ratio (`bonafide_logit - spoof_logit`) for EER curve scoring.
    pub cm_score: f32,
}

/// Runs `AASIST` heterogeneous spectro-temporal graph attention anti-spoofing scoring on PCM.
///
/// # Errors
/// Returns [`K3Error`] on invalid config, empty/non-finite PCM, or missing/corrupted weights.
#[expect(
    clippy::too_many_lines,
    reason = "runs AASIST node projection, heterogeneous GAT attention, subgraph readout, and scoring"
)]
pub fn aasist_detect_spoof(
    pcm: &[f32],
    weights: &dyn ModelWeights,
    cfg: &AasistConfig,
) -> Result<AasistResult, K3Error> {
    cfg.validate()?;
    if pcm.is_empty() {
        return Err(bounds_err(
            "aasist_pcm",
            1,
            0,
            "PCM input must not be empty".to_owned(),
        ));
    }
    validate_finite_slice("aasist_pcm", pcm)?;

    let pcm_16k = if cfg.sample_rate_hz == 16_000 {
        pcm.to_vec()
    } else {
        let out_len = calc_resampled_len(pcm.len(), cfg.sample_rate_hz, 16_000)?;
        let mut r = vec![0.0_f32; out_len];
        resample_audio(&mut r, pcm, cfg.sample_rate_hz, 16_000)?;
        r
    };

    let ns = cfg.n_spectral_nodes;
    let nt = cfg.n_temporal_nodes;
    let d = cfg.hidden_dim;
    let proj_w = require_2d_matvec(weights, &["aasist.node_proj.weight"], d, 4)?;
    let proj_b = require_1d_f32(weights, &["aasist.node_proj.bias"], d)?;
    let gat_w = require_2d_matvec(weights, &["aasist.gat.weight"], d, d)?;
    let head_w = require_2d_matvec(weights, &["aasist.head.weight"], 2, 2 * d)?;
    let head_b = require_1d_f32(weights, &["aasist.head.bias"], 2)?;

    // Build spectral & temporal node raw descriptors ([4] each) -> project to [ns + nt, d].
    let n_total = ns + nt;
    let mut nodes = vec![0.0_f32; checked_mul("aasist_nodes", n_total, d)?];
    for s in 0..ns {
        let feat = extract_band_descriptor(&pcm_16k, s, ns);
        let dst = &mut nodes[s * d..(s + 1) * d];
        matvec_any(dst, &proj_w, &feat)?;
        for (v, &b) in dst.iter_mut().zip(proj_b.iter()) {
            *v = (*v + b).tanh();
        }
    }
    for t in 0..nt {
        let feat = extract_time_descriptor(&pcm_16k, t, nt);
        let dst = &mut nodes[(ns + t) * d..(ns + t + 1) * d];
        matvec_any(dst, &proj_w, &feat)?;
        for (v, &b) in dst.iter_mut().zip(proj_b.iter()) {
            *v = (*v + b).tanh();
        }
    }

    // Heterogeneous spectro-temporal graph attention message passing.
    let mut agg_nodes = vec![0.0_f32; n_total * d];
    let mut scores = vec![0.0_f32; n_total];
    for i in 0..n_total {
        let qi = &nodes[i * d..(i + 1) * d];
        let mut max_s = f32::NEG_INFINITY;
        for (j, slot) in scores.iter_mut().enumerate() {
            let kj = &nodes[j * d..(j + 1) * d];
            let dot: f32 = qi.iter().zip(kj.iter()).map(|(&a, &b)| a * b).sum();
            #[expect(clippy::cast_precision_loss, reason = "hidden_dim fits in f32")]
            let s = dot / (d as f32).sqrt();
            *slot = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_w = 0.0_f32;
        for s in &mut scores {
            let w = (*s - max_s).exp();
            *s = w;
            sum_w += w;
        }
        let inv = if sum_w > 0.0 && sum_w.is_finite() {
            1.0 / sum_w
        } else {
            #[expect(clippy::cast_precision_loss, reason = "node count fits in f32")]
            let fallback = 1.0 / (n_total as f32);
            fallback
        };
        let mut msg = vec![0.0_f32; d];
        for (j, &w) in scores.iter().enumerate() {
            let alpha = w * inv;
            let kj = &nodes[j * d..(j + 1) * d];
            for c in 0..d {
                msg[c] += alpha * kj[c];
            }
        }
        let out_i = &mut agg_nodes[i * d..(i + 1) * d];
        matvec_any(out_i, &gat_w, &msg)?;
        for (c, v) in out_i.iter_mut().enumerate() {
            *v = (*v + qi[c]).max(0.0_f32);
        }
    }

    // Pool spectral and temporal subgraphs separately into [2 * d] readout.
    let mut readout = vec![0.0_f32; 2 * d];
    for s in 0..ns {
        for c in 0..d {
            readout[c] += agg_nodes[s * d + c];
        }
    }
    for t in 0..nt {
        for c in 0..d {
            readout[d + c] += agg_nodes[(ns + t) * d + c];
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "spectral node count fits in f32"
    )]
    let inv_spectral = 1.0_f32 / (ns as f32);
    #[expect(
        clippy::cast_precision_loss,
        reason = "temporal node count fits in f32"
    )]
    let inv_temporal = 1.0_f32 / (nt as f32);
    for c in 0..d {
        readout[c] *= inv_spectral;
        readout[d + c] *= inv_temporal;
    }

    let mut logits = [0.0_f32; 2];
    matvec_any(&mut logits, &head_w, &readout)?;
    logits[0] += head_b[0];
    logits[1] += head_b[1];
    validate_finite_slice("aasist_logits", &logits)?;

    let spoof_probability = sigmoid_f32(logits[1] - logits[0]).clamp(0.0_f32, 1.0_f32);
    Ok(AasistResult {
        bonafide_logit: logits[0],
        spoof_logit: logits[1],
        spoof_probability,
        is_spoof: spoof_probability >= cfg.spoof_threshold,
        cm_score: logits[0] - logits[1],
    })
}

fn extract_band_descriptor(pcm: &[f32], band: usize, n_bands: usize) -> [f32; 4] {
    let mut energy = 0.0_f32;
    let mut peak = 0.0_f32;
    let mut zcr = 0_usize;
    let mut cnt = 0_usize;
    for (i, &x) in pcm.iter().enumerate() {
        if i % n_bands == band {
            energy += x * x;
            peak = peak.max(x.abs());
            cnt += 1;
            if i >= n_bands && (pcm[i - n_bands] >= 0.0) != (x >= 0.0) {
                zcr += 1;
            }
        }
    }
    #[expect(clippy::cast_precision_loss, reason = "descriptor counts fit in f32")]
    let inv = 1.0_f32 / (cnt.max(1) as f32);
    let rms = (energy * inv).sqrt();
    #[expect(
        clippy::cast_precision_loss,
        reason = "band descriptor counts fit in f32"
    )]
    {
        [
            rms,
            peak,
            (zcr as f32) * inv,
            (band as f32) / (n_bands as f32),
        ]
    }
}

fn extract_time_descriptor(pcm: &[f32], seg_idx: usize, n_segs: usize) -> [f32; 4] {
    let start = seg_idx * pcm.len() / n_segs;
    let end = ((seg_idx + 1) * pcm.len() / n_segs)
        .max(start + 1)
        .min(pcm.len());
    let seg = &pcm[start..end];
    #[expect(clippy::cast_precision_loss, reason = "segment length fits in f32")]
    let inv = 1.0_f32 / (seg.len() as f32);
    let rms = (seg.iter().map(|&x| x * x).sum::<f32>() * inv).sqrt();
    let peak = seg.iter().map(|&x| x.abs()).fold(0.0_f32, f32::max);
    let mut zcr = 0_usize;
    for w in seg.windows(2) {
        if (w[0] >= 0.0) != (w[1] >= 0.0) {
            zcr += 1;
        }
    }
    #[expect(
        clippy::cast_precision_loss,
        reason = "time descriptor counts fit in f32"
    )]
    {
        [
            rms,
            peak,
            (zcr as f32) * inv,
            (seg_idx as f32) / (n_segs as f32),
        ]
    }
}
