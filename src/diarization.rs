//! Streaming frame-level Silero-style Voice Activity Detection (VAD) and ECAPA-TDNN speaker
//! embedding extraction with deterministic agglomerative cosine turn diarization.

use jero_core::{ArchRecipe, ExecutionContext, K3Error, ModelMetadata, ModelWeights, QuantType};

use crate::ops::{
    bounds_err, checked_mul, dot_product_f32, is_supported_quant, validate_finite_slice,
};
use crate::weights::{require_1d_f32, require_2d_matvec};

/// Configuration for streaming frame-level Silero-style Voice Activity Detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadConfig {
    /// Input PCM sample rate in Hertz (`16_000`, `24_000`, `44_100`, or `48_000`).
    pub sample_rate_hz: u32,
    /// Analysis window length in samples.
    pub frame_size: usize,
    /// Hop advance between consecutive frames in samples.
    pub hop_size: usize,
    /// Acoustic feature dimension consumed by the recurrent cell (`>= 1`).
    pub feature_dim: usize,
    /// Hidden state width of the compact streaming LSTM-like cell (`>= 1`).
    pub hidden_dim: usize,
    /// Speech probability activation threshold in `(0.0, 1.0)`.
    pub threshold: f32,
    /// Minimum consecutive active frames required to open a speech segment.
    pub min_speech_frames: u32,
    /// Minimum consecutive inactive frames required to close a speech segment.
    pub min_silence_frames: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            sample_rate_hz: 16_000,
            frame_size: 512,
            hop_size: 256,
            feature_dim: 4,
            hidden_dim: 8,
            threshold: 0.5,
            min_speech_frames: 2,
            min_silence_frames: 2,
        }
    }
}

impl VadConfig {
    /// Validates sample rate, frame/hop geometry, state dimensions, and threshold.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant is violated.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !matches!(
            self.sample_rate_hz,
            8_000 | 16_000 | 24_000 | 44_100 | 48_000
        ) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "silero-vad".to_owned(),
                reason: format!("unsupported VAD sample rate {} Hz", self.sample_rate_hz),
            });
        }
        if self.frame_size == 0
            || self.hop_size == 0
            || self.hop_size > self.frame_size
            || self.feature_dim == 0
            || self.hidden_dim == 0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "silero-vad".to_owned(),
                reason: "frame_size, hop_size (<= frame_size), feature_dim, and hidden_dim must be non-zero".to_owned(),
            });
        }
        if !(self.threshold.is_finite() && self.threshold > 0.0 && self.threshold < 1.0) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "silero-vad".to_owned(),
                reason: format!(
                    "threshold ({}) must be finite and strictly in (0.0, 1.0)",
                    self.threshold
                ),
            });
        }
        Ok(())
    }

    /// Returns the duration of one frame hop in integer milliseconds (rounded to nearest ms, min 1).
    #[must_use]
    pub const fn hop_ms(&self) -> u32 {
        let num = (self.hop_size as u64).saturating_mul(1_000);
        let sr = self.sample_rate_hz as u64;
        if sr == 0 {
            return 1;
        }
        let ms = (num + sr / 2) / sr;
        #[expect(
            clippy::cast_possible_truncation,
            reason = "typical hop duration in ms fits comfortably in u32"
        )]
        let ms_u32 = ms as u32;
        if ms == 0 { 1 } else { ms_u32 }
    }
}

/// Compact persistent recurrent state for low-latency frame-by-frame VAD streaming.
#[derive(Debug, Clone, PartialEq)]
pub struct VadStreamState {
    hidden: Vec<f32>,
    cell: Vec<f32>,
    frame_index: u32,
    in_speech: bool,
    speech_run: u32,
    silence_run: u32,
}

impl VadStreamState {
    /// Creates a zero-initialized streaming state matching `cfg.hidden_dim`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `cfg` is invalid.
    pub fn new(cfg: &VadConfig) -> Result<Self, K3Error> {
        cfg.validate()?;
        Ok(Self {
            hidden: vec![0.0_f32; cfg.hidden_dim],
            cell: vec![0.0_f32; cfg.hidden_dim],
            frame_index: 0,
            in_speech: false,
            speech_run: 0,
            silence_run: 0,
        })
    }

    /// Resets hidden state and frame counters for a new utterance.
    pub fn reset(&mut self) {
        self.hidden.fill(0.0);
        self.cell.fill(0.0);
        self.frame_index = 0;
        self.in_speech = false;
        self.speech_run = 0;
        self.silence_run = 0;
    }

    /// Returns the zero-based count of processed frames.
    #[must_use]
    pub const fn frame_index(&self) -> u32 {
        self.frame_index
    }

    /// Returns whether the hysteresis state machine is currently inside a speech span.
    #[must_use]
    pub const fn in_speech(&self) -> bool {
        self.in_speech
    }
}

/// Single detected speech activity frame span.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadSegment {
    /// Inclusive start frame index.
    pub start_frame: u32,
    /// Exclusive end frame index (`> start_frame`).
    pub end_frame: u32,
    /// Start timestamp in milliseconds.
    pub start_ms: u32,
    /// End timestamp in milliseconds.
    pub end_ms: u32,
    /// Mean voice probability across the segment in `[0.0, 1.0]`.
    pub mean_probability: f32,
}

/// Streaming frame-level Silero-style Voice Activity Detection recipe (`"silero-vad"`).
#[derive(Debug, Clone, PartialEq)]
pub struct SileroVadRecipe {
    /// Model configuration parameters.
    pub config: VadConfig,
}

impl SileroVadRecipe {
    /// Creates a new VAD recipe from validated configuration.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `config` is invalid.
    pub fn new(config: VadConfig) -> Result<Self, K3Error> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Evaluates a single audio frame against `weights` and updates `state`, returning a finite
    /// voice probability in `[0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid frame length, non-finite audio/weights, or missing tensors.
    pub fn process_frame(
        &self,
        state: &mut VadStreamState,
        weights: &dyn ModelWeights,
        frame: &[f32],
    ) -> Result<f32, K3Error> {
        self.config.validate()?;
        if frame.len() != self.config.frame_size {
            return Err(bounds_err(
                "vad_frame",
                self.config.frame_size,
                frame.len(),
                format!(
                    "expected VAD frame len {}, got {}",
                    self.config.frame_size,
                    frame.len()
                ),
            ));
        }
        validate_finite_slice("vad_frame", frame)?;
        let h_dim = self.config.hidden_dim;
        let f_dim = self.config.feature_dim;
        if state.hidden.len() != h_dim || state.cell.len() != h_dim {
            return Err(bounds_err(
                "vad_state",
                h_dim,
                state.hidden.len(),
                "VAD stream state hidden_dim mismatch".to_owned(),
            ));
        }

        let feats = extract_vad_frame_features(frame, f_dim);
        let in_dim = f_dim + h_dim;
        let gate_dim = checked_mul("vad_gates", 4, h_dim)?;
        let w_ih = require_2d_matvec(
            weights,
            &["vad.cell.weight", "model.cell.weight"],
            gate_dim,
            in_dim,
        )?;
        let b_ih = require_1d_f32(weights, &["vad.cell.bias", "model.cell.bias"], gate_dim)?;
        let w_out =
            require_2d_matvec(weights, &["vad.head.weight", "model.head.weight"], 1, h_dim)?;
        let b_out = require_1d_f32(weights, &["vad.head.bias", "model.head.bias"], 1)?;

        let mut concat = Vec::with_capacity(in_dim);
        concat.extend_from_slice(&feats);
        concat.extend_from_slice(&state.hidden);
        let mut gates = vec![0.0_f32; gate_dim];
        crate::ops::matvec_any(&mut gates, &w_ih, &concat)?;
        for (g, &b) in gates.iter_mut().zip(b_ih.iter()) {
            *g += b;
        }

        for i in 0..h_dim {
            let ig = sigmoid_f32(gates[i]);
            let fg = sigmoid_f32(gates[h_dim + i]);
            let gg = gates[2 * h_dim + i].tanh();
            let og = sigmoid_f32(gates[3 * h_dim + i]);
            let c_new = fg * state.cell[i] + ig * gg;
            let h_new = og * c_new.tanh();
            state.cell[i] = c_new;
            state.hidden[i] = h_new;
        }

        let mut logit = [0.0_f32; 1];
        crate::ops::matvec_any(&mut logit, &w_out, &state.hidden)?;
        let prob = sigmoid_f32(logit[0] + b_out[0]).clamp(0.0_f32, 1.0_f32);
        if !prob.is_finite() {
            return Err(bounds_err(
                "vad_probability",
                1,
                0,
                "VAD produced non-finite probability".to_owned(),
            ));
        }

        state.frame_index = state.frame_index.saturating_add(1);
        if prob >= self.config.threshold {
            state.speech_run = state.speech_run.saturating_add(1);
            state.silence_run = 0;
            if state.speech_run >= self.config.min_speech_frames {
                state.in_speech = true;
            }
        } else {
            state.silence_run = state.silence_run.saturating_add(1);
            state.speech_run = 0;
            if state.silence_run >= self.config.min_silence_frames {
                state.in_speech = false;
            }
        }
        Ok(prob)
    }

    /// Runs streaming VAD across an arbitrary PCM clip and returns per-frame probabilities and
    /// merged speech segments.
    ///
    /// # Errors
    /// Returns [`K3Error`] on empty/non-finite PCM or invalid/missing weights.
    pub fn detect_segments(
        &self,
        weights: &dyn ModelWeights,
        pcm: &[f32],
    ) -> Result<(Vec<f32>, Vec<VadSegment>), K3Error> {
        self.config.validate()?;
        if pcm.is_empty() {
            return Err(bounds_err(
                "vad_pcm",
                self.config.frame_size,
                0,
                "VAD PCM input must not be empty".to_owned(),
            ));
        }
        validate_finite_slice("vad_pcm", pcm)?;

        let mut state = VadStreamState::new(&self.config)?;
        let mut frame_buf = vec![0.0_f32; self.config.frame_size];
        let mut probs = Vec::new();
        let mut start = 0_usize;
        while start < pcm.len() {
            let take = (pcm.len() - start).min(self.config.frame_size);
            frame_buf[..take].copy_from_slice(&pcm[start..start + take]);
            frame_buf[take..].fill(0.0);
            let p = self.process_frame(&mut state, weights, &frame_buf)?;
            probs.push(p);
            if start + self.config.hop_size >= pcm.len() {
                break;
            }
            start += self.config.hop_size;
        }

        let segments = hysteresis_segments(&probs, &self.config);
        Ok((probs, segments))
    }
}

impl ArchRecipe for SileroVadRecipe {
    fn architecture_id(&self) -> &'static str {
        "silero-vad"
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
        let in_dim = self.config.feature_dim + self.config.hidden_dim;
        let gate_dim = checked_mul("vad_gates", 4, self.config.hidden_dim)?;
        let _ = require_2d_matvec(
            weights,
            &["vad.cell.weight", "model.cell.weight"],
            gate_dim,
            in_dim,
        )?;
        let _ = require_1d_f32(weights, &["vad.cell.bias", "model.cell.bias"], gate_dim)?;
        let _ = require_2d_matvec(
            weights,
            &["vad.head.weight", "model.head.weight"],
            1,
            self.config.hidden_dim,
        )?;
        let _ = require_1d_f32(weights, &["vad.head.bias", "model.head.bias"], 1)?;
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
            architecture: "silero-vad".to_owned(),
            reason: "SileroVadRecipe is a frame classifier and does not perform token decode"
                .to_owned(),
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
                architecture: "silero-vad".to_owned(),
                reason: "SileroVadRecipe requires ExecutionContext::with_audio_waveform".to_owned(),
            })?;
        let (probs, _) = self.detect_segments(weights, waveform.samples())?;
        let mean_p = if probs.is_empty() {
            0.0
        } else {
            #[expect(clippy::cast_precision_loss, reason = "frame count fits in f32")]
            let m = probs.iter().copied().sum::<f32>() / (probs.len() as f32);
            m
        };
        if let Some(slot) = ctx.logits_mut().first_mut() {
            *slot = mean_p;
        }
        Ok(())
    }
}

/// Configuration for ECAPA-TDNN speaker embedding extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcapaTdnnConfig {
    /// Expected input frame feature width (e.g. Mel bins or acoustic descriptors).
    pub input_dim: usize,
    /// TDNN channel width.
    pub hidden_dim: usize,
    /// Output L2-normalized speaker embedding dimension.
    pub embedding_dim: usize,
    /// `LayerNorm` epsilon (stored as bits or standard constant `1e-5` used internally).
    pub sample_rate_hz: u32,
}

impl EcapaTdnnConfig {
    /// Validates non-zero dimensions and supported sample rate.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any dimension is zero or rate is unsupported.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.input_dim == 0 || self.hidden_dim == 0 || self.embedding_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "ecapa-tdnn".to_owned(),
                reason: "input_dim, hidden_dim, and embedding_dim must be non-zero".to_owned(),
            });
        }
        if !matches!(
            self.sample_rate_hz,
            8_000 | 16_000 | 24_000 | 44_100 | 48_000
        ) {
            return Err(K3Error::CapabilityMismatch {
                architecture: "ecapa-tdnn".to_owned(),
                reason: format!("unsupported sample rate {} Hz", self.sample_rate_hz),
            });
        }
        Ok(())
    }
}

/// ECAPA-TDNN speaker embedding extractor recipe (`"ecapa-tdnn"`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EcapaTdnnRecipe {
    /// Model configuration parameters.
    pub config: EcapaTdnnConfig,
}

impl EcapaTdnnRecipe {
    /// Constructs a validated ECAPA-TDNN recipe.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if `config` is invalid.
    pub fn new(config: EcapaTdnnConfig) -> Result<Self, K3Error> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Extracts an L2-normalized speaker embedding from frame features `[n_frames, input_dim]`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid shapes, non-finite inputs/weights, or missing tensors.
    pub fn extract_embedding(
        &self,
        weights: &dyn ModelWeights,
        frames: &[f32],
        n_frames: usize,
    ) -> Result<Vec<f32>, K3Error> {
        self.config.validate()?;
        let in_dim = self.config.input_dim;
        let h_dim = self.config.hidden_dim;
        let e_dim = self.config.embedding_dim;
        if n_frames == 0 {
            return Err(bounds_err(
                "ecapa_frames",
                in_dim,
                0,
                "n_frames must be non-zero".to_owned(),
            ));
        }
        let expected = checked_mul("ecapa_frames", n_frames, in_dim)?;
        if frames.len() != expected {
            return Err(bounds_err(
                "ecapa_frames",
                expected,
                frames.len(),
                format!("ecapa frames len {} != {n_frames}x{in_dim}", frames.len()),
            ));
        }
        validate_finite_slice("ecapa_frames", frames)?;

        let tdnn_w = require_2d_matvec(weights, &["ecapa.tdnn.weight"], h_dim, in_dim)?;
        let tdnn_b = require_1d_f32(weights, &["ecapa.tdnn.bias"], h_dim)?;
        let asp_w = require_2d_matvec(weights, &["ecapa.asp.weight"], 1, h_dim)?;
        let asp_b = require_1d_f32(weights, &["ecapa.asp.bias"], 1)?;
        let stat_dim = checked_mul("ecapa_stat_dim", 2, h_dim)?;
        let fc_w = require_2d_matvec(weights, &["ecapa.fc.weight"], e_dim, stat_dim)?;
        let fc_b = require_1d_f32(weights, &["ecapa.fc.bias"], e_dim)?;

        // TDNN projection + ReLU per frame.
        let mut hidden = vec![0.0_f32; checked_mul("ecapa_hidden", n_frames, h_dim)?];
        let mut attn_logits = vec![0.0_f32; n_frames];
        for t in 0..n_frames {
            let src = &frames[t * in_dim..(t + 1) * in_dim];
            let dst = &mut hidden[t * h_dim..(t + 1) * h_dim];
            crate::ops::matvec_any(dst, &tdnn_w, src)?;
            for (v, &b) in dst.iter_mut().zip(tdnn_b.iter()) {
                *v = (*v + b).max(0.0_f32);
            }
            let mut score = [0.0_f32; 1];
            crate::ops::matvec_any(&mut score, &asp_w, dst)?;
            attn_logits[t] = (score[0] + asp_b[0]).tanh();
        }

        // Attentive Statistics Pooling (weighted mean + std).
        let max_l = attn_logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut sum_w = 0.0_f32;
        for l in &mut attn_logits {
            let w = (*l - max_l).exp();
            *l = w;
            sum_w += w;
        }
        let inv_w = if sum_w > 0.0 && sum_w.is_finite() {
            1.0_f32 / sum_w
        } else {
            return Err(bounds_err(
                "ecapa_asp",
                1,
                0,
                "attentive statistics pooling produced non-positive weight sum".to_owned(),
            ));
        };
        for l in &mut attn_logits {
            *l *= inv_w;
        }

        let mut stats = vec![0.0_f32; stat_dim];
        for (t, &alpha) in attn_logits.iter().enumerate() {
            let row = &hidden[t * h_dim..(t + 1) * h_dim];
            for c in 0..h_dim {
                stats[c] += alpha * row[c];
            }
        }
        for (t, &alpha) in attn_logits.iter().enumerate() {
            let row = &hidden[t * h_dim..(t + 1) * h_dim];
            for c in 0..h_dim {
                let d = row[c] - stats[c];
                stats[h_dim + c] += alpha * d * d;
            }
        }
        for c in 0..h_dim {
            stats[h_dim + c] = stats[h_dim + c].max(1e-8_f32).sqrt();
        }

        let mut emb = vec![0.0_f32; e_dim];
        crate::ops::matvec_any(&mut emb, &fc_w, &stats)?;
        for (v, &b) in emb.iter_mut().zip(fc_b.iter()) {
            *v += b;
        }
        l2_normalize_checked(&mut emb, "ecapa_embedding")?;
        Ok(emb)
    }
}

impl ArchRecipe for EcapaTdnnRecipe {
    fn architecture_id(&self) -> &'static str {
        "ecapa-tdnn"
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
        let _ = require_2d_matvec(
            weights,
            &["ecapa.tdnn.weight"],
            self.config.hidden_dim,
            self.config.input_dim,
        )?;
        let _ = require_1d_f32(weights, &["ecapa.tdnn.bias"], self.config.hidden_dim)?;
        let _ = require_2d_matvec(weights, &["ecapa.asp.weight"], 1, self.config.hidden_dim)?;
        let _ = require_1d_f32(weights, &["ecapa.asp.bias"], 1)?;
        let stat_dim = checked_mul("ecapa_stat_dim", 2, self.config.hidden_dim)?;
        let _ = require_2d_matvec(
            weights,
            &["ecapa.fc.weight"],
            self.config.embedding_dim,
            stat_dim,
        )?;
        let _ = require_1d_f32(weights, &["ecapa.fc.bias"], self.config.embedding_dim)?;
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
            architecture: "ecapa-tdnn".to_owned(),
            reason: "EcapaTdnnRecipe is an embedding encoder and does not perform token decode"
                .to_owned(),
        })
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let frames = ctx
            .feature_input()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "ecapa-tdnn".to_owned(),
                reason: "EcapaTdnnRecipe requires feature_input [n_frames, input_dim]".to_owned(),
            })?;
        let (n_frames, _) = ctx
            .feature_dims()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "ecapa-tdnn".to_owned(),
                reason: "EcapaTdnnRecipe missing feature_dims".to_owned(),
            })?;
        let emb = self.extract_embedding(weights, frames, n_frames)?;
        if let Some(out) = ctx.embedding_output_mut() {
            if out.len() < emb.len() {
                return Err(bounds_err(
                    "embedding_output",
                    emb.len(),
                    out.len(),
                    "embedding_output buffer smaller than ECAPA embedding_dim".to_owned(),
                ));
            }
            out[..emb.len()].copy_from_slice(&emb);
        }
        Ok(())
    }
}

/// Speaker diarization turn span with deterministic `u32` speaker ID and frame/ms boundaries.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerTurnSpan {
    /// Deterministic zero-based speaker cluster identifier assigned in order of first appearance.
    pub speaker_id: u32,
    /// Inclusive start frame offset.
    pub start_frame: u32,
    /// Exclusive end frame offset (`>= start_frame`).
    pub end_frame: u32,
    /// Inclusive start timestamp in milliseconds.
    pub start_ms: u32,
    /// Exclusive end timestamp in milliseconds.
    pub end_ms: u32,
    /// Mean intra-cluster cosine similarity in `[0.0, 1.0]`.
    pub confidence: f32,
}

/// Clusters normalized speaker embeddings with deterministic average-linkage agglomerative cosine
/// clustering, merges contiguous same-speaker turns, and returns spans sorted by `(start_frame, end_frame, speaker_id)`.
///
/// # Errors
/// Returns [`K3Error::TensorBoundsError`] on empty/mismatched inputs, non-finite embeddings,
/// zero-norm embeddings, or invalid similarity threshold.
#[expect(
    clippy::too_many_lines,
    reason = "performs validation, L2 normalization, average-linkage cosine clustering, and contiguous turn merging"
)]
pub fn agglomerative_diarize(
    embeddings: &[Vec<f32>],
    frame_spans: &[(u32, u32)],
    frame_ms: u32,
    similarity_threshold: f32,
) -> Result<Vec<SpeakerTurnSpan>, K3Error> {
    if embeddings.is_empty() || embeddings.len() != frame_spans.len() {
        return Err(bounds_err(
            "diarization_embeddings",
            embeddings.len().max(1),
            frame_spans.len(),
            "embeddings and frame_spans must be non-empty and equal length".to_owned(),
        ));
    }
    if !(similarity_threshold.is_finite() && (-1.0..=1.0).contains(&similarity_threshold)) {
        return Err(bounds_err(
            "diarization_threshold",
            1,
            0,
            format!("similarity_threshold ({similarity_threshold}) must be in [-1.0, 1.0]"),
        ));
    }
    let dim = embeddings[0].len();
    if dim == 0 {
        return Err(bounds_err(
            "diarization_embeddings",
            1,
            0,
            "embedding dimension must be non-zero".to_owned(),
        ));
    }

    let mut normed: Vec<Vec<f32>> = Vec::with_capacity(embeddings.len());
    for emb in embeddings {
        if emb.len() != dim {
            return Err(bounds_err(
                "diarization_embeddings",
                dim,
                emb.len(),
                "all speaker embeddings must share identical dimension".to_owned(),
            ));
        }
        let mut copy = emb.clone();
        l2_normalize_checked(&mut copy, "diarization_embedding")?;
        normed.push(copy);
    }

    let mut clusters: Vec<Vec<usize>> = (0..normed.len()).map(|i| vec![i]).collect();
    while clusters.len() > 1 {
        let mut best_sim = f32::NEG_INFINITY;
        let mut best_pair = (0_usize, 1_usize);
        for a in 0..clusters.len() {
            for b in (a + 1)..clusters.len() {
                let mut sum_sim = 0.0_f32;
                let mut pairs = 0_usize;
                for &ia in &clusters[a] {
                    for &ib in &clusters[b] {
                        sum_sim += dot_product_f32(&normed[ia], &normed[ib]);
                        pairs += 1;
                    }
                }
                #[expect(clippy::cast_precision_loss, reason = "pair count fits in f32")]
                let avg_sim = sum_sim / (pairs as f32);
                if avg_sim > best_sim {
                    best_sim = avg_sim;
                    best_pair = (a, b);
                }
            }
        }
        if best_sim < similarity_threshold {
            break;
        }
        let (a, b) = best_pair;
        let merged = clusters.remove(b);
        clusters[a].extend(merged);
    }

    // Assign raw cluster index per segment, then canonicalize speaker IDs by first appearance.
    let mut raw_labels = vec![0_usize; normed.len()];
    for (cid, members) in clusters.iter().enumerate() {
        for &idx in members {
            raw_labels[idx] = cid;
        }
    }

    let mut order: Vec<usize> = (0..normed.len()).collect();
    order.sort_by_key(|&i| (frame_spans[i].0, frame_spans[i].1, i));

    let mut remap: Vec<Option<u32>> = vec![None; clusters.len()];
    let mut next_id = 0_u32;
    let mut turns: Vec<SpeakerTurnSpan> = Vec::new();
    for idx in order {
        let (start_f, end_f) = frame_spans[idx];
        if end_f < start_f {
            return Err(bounds_err(
                "diarization_span",
                start_f as usize,
                end_f as usize,
                format!("inverted frame span ({start_f}, {end_f})"),
            ));
        }
        let raw_c = raw_labels[idx];
        let spk_id = if let Some(existing) = remap[raw_c] {
            existing
        } else {
            let assigned = next_id;
            remap[raw_c] = Some(assigned);
            next_id = next_id.saturating_add(1);
            assigned
        };
        let conf = cluster_self_similarity(&clusters[raw_c], &normed, idx);
        if let Some(last) = turns.last_mut()
            && last.speaker_id == spk_id
            && start_f <= last.end_frame
        {
            last.end_frame = last.end_frame.max(end_f);
            last.end_ms = last.end_frame.saturating_mul(frame_ms);
            last.confidence = f32::midpoint(last.confidence, conf);
            continue;
        }
        turns.push(SpeakerTurnSpan {
            speaker_id: spk_id,
            start_frame: start_f,
            end_frame: end_f,
            start_ms: start_f.saturating_mul(frame_ms),
            end_ms: end_f.saturating_mul(frame_ms),
            confidence: conf,
        });
    }
    turns.sort_by_key(|t| (t.start_frame, t.end_frame, t.speaker_id));
    Ok(turns)
}

fn cluster_self_similarity(members: &[usize], normed: &[Vec<f32>], target: usize) -> f32 {
    if members.len() <= 1 {
        return 1.0_f32;
    }
    let mut sum = 0.0_f32;
    let mut count = 0_usize;
    for &m in members {
        if m != target {
            sum += dot_product_f32(&normed[target], &normed[m]).clamp(0.0_f32, 1.0_f32);
            count += 1;
        }
    }
    if count == 0 {
        1.0_f32
    } else {
        #[expect(clippy::cast_precision_loss, reason = "cluster size fits in f32")]
        let avg = sum / (count as f32);
        avg.clamp(0.0_f32, 1.0_f32)
    }
}

fn extract_vad_frame_features(frame: &[f32], feature_dim: usize) -> Vec<f32> {
    let mut feats = vec![0.0_f32; feature_dim];
    if frame.is_empty() {
        return feats;
    }
    #[expect(clippy::cast_precision_loss, reason = "frame len fits in f32")]
    let inv_n = 1.0_f32 / (frame.len() as f32);
    let rms = (frame.iter().map(|&x| x * x).sum::<f32>() * inv_n).sqrt();
    let peak = frame.iter().map(|&x| x.abs()).fold(0.0_f32, f32::max);
    let mut zcr = 0_usize;
    let mut hf = 0.0_f32;
    for w in frame.windows(2) {
        if (w[0] >= 0.0) != (w[1] >= 0.0) {
            zcr += 1;
        }
        let d = w[1] - w[0];
        hf += d * d;
    }
    #[expect(clippy::cast_precision_loss, reason = "frame len fits in f32")]
    let zcr_rate = (zcr as f32) / (frame.len().saturating_sub(1).max(1) as f32);
    let hf_rms = (hf * inv_n).sqrt();

    let base = [rms, peak, zcr_rate, hf_rms];
    for (i, slot) in feats.iter_mut().enumerate() {
        *slot = base[i % base.len()];
    }
    feats
}

fn hysteresis_segments(probs: &[f32], cfg: &VadConfig) -> Vec<VadSegment> {
    let hop_ms = cfg.hop_ms();
    let mut segments = Vec::new();
    let mut in_speech = false;
    let mut seg_start = 0_usize;
    let mut speech_run = 0_u32;
    let mut silence_run = 0_u32;

    for (idx, &p) in probs.iter().enumerate() {
        if p >= cfg.threshold {
            speech_run = speech_run.saturating_add(1);
            silence_run = 0;
            if !in_speech && speech_run >= cfg.min_speech_frames {
                in_speech = true;
                seg_start = idx + 1 - (speech_run as usize);
            }
        } else {
            silence_run = silence_run.saturating_add(1);
            speech_run = 0;
            if in_speech && silence_run >= cfg.min_silence_frames {
                let seg_end = idx + 1 - (silence_run as usize);
                if seg_end > seg_start {
                    push_vad_segment(&mut segments, probs, seg_start, seg_end, hop_ms);
                }
                in_speech = false;
            }
        }
    }
    if in_speech && probs.len() > seg_start {
        push_vad_segment(&mut segments, probs, seg_start, probs.len(), hop_ms);
    }
    segments
}

fn push_vad_segment(
    segments: &mut Vec<VadSegment>,
    probs: &[f32],
    start: usize,
    end: usize,
    hop_ms: u32,
) {
    let slice = &probs[start..end];
    #[expect(
        clippy::cast_precision_loss,
        reason = "segment frame count fits in f32"
    )]
    let mean_p = slice.iter().copied().sum::<f32>() / (slice.len() as f32);
    let sf = u32::try_from(start).unwrap_or(u32::MAX);
    let ef = u32::try_from(end).unwrap_or(u32::MAX);
    segments.push(VadSegment {
        start_frame: sf,
        end_frame: ef,
        start_ms: sf.saturating_mul(hop_ms),
        end_ms: ef.saturating_mul(hop_ms),
        mean_probability: mean_p.clamp(0.0, 1.0),
    });
}

#[inline]
pub(crate) fn sigmoid_f32(x: f32) -> f32 {
    1.0_f32 / (1.0_f32 + (-x.clamp(-40.0, 40.0)).exp())
}

pub(crate) fn l2_normalize_checked(values: &mut [f32], name: &str) -> Result<(), K3Error> {
    validate_finite_slice(name, values)?;
    let norm_sq: f32 = values.iter().map(|&v| v * v).sum();
    if !norm_sq.is_finite() || norm_sq <= 1e-24_f32 {
        return Err(bounds_err(
            name,
            1,
            0,
            format!("vector '{name}' has zero or non-finite L2 norm"),
        ));
    }
    #[cfg(feature = "with-kernels")]
    {
        jero_kernels_rvv::l2_norm_inplace_f32(values, 1e-12_f32)?;
    }
    #[cfg(not(feature = "with-kernels"))]
    {
        let inv = 1.0_f32 / norm_sq.sqrt();
        for v in values.iter_mut() {
            *v *= inv;
        }
    }
    validate_finite_slice(name, values)
}
