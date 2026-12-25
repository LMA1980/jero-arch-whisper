//! Autoregressive neural codec TTS and lightweight vocoder recipes:
//! - [`Qwen3TtsRecipe`] (`"qwen3tts"`): autoregressive codec token generator + RVQ vocoder.
//! - [`Zonos3Recipe`] (`"zonos3"`): conditioning-projected codec TTS + RVQ vocoder.
//! - [`TinyVocaRecipe`] (`"tiny-voca"`): lightweight zero-KV acoustic-to-vocoder TTS recipe.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, KvCacheView, KvGeometry,
    ModelMetadata, ModelWeights, QuantType, SafeTensorsFile, TensorView,
};

use crate::ops::{
    add_bias_seq, axpy_f32, bounds_err, causal_attention_prefill, checked_mul, dequantize_row_f32,
    gelu_inplace, is_supported_quant, layernorm, matmul_any, matvec_any, validate_finite_slice,
};
use crate::weights::{
    require_1d_f32, require_2d_matvec, require_embedding_table, require_optional_1d_f32,
    resolve_optional_tensor,
};

/// Canonical supported audio sample rates (Hz) for TTS codec and vocoder synthesis recipes.
pub const SUPPORTED_TTS_SAMPLE_RATES: [u32; 7] =
    [8_000, 16_000, 22_050, 24_000, 32_000, 44_100, 48_000];

/// Upper bound on RVQ codebook levels accepted during recipe validation.
pub const MAX_CODEC_CODEBOOKS: usize = 64;

/// Upper bound on vocoder per-frame PCM upsampling ratio accepted during recipe validation.
pub const MAX_UPSAMPLE_FACTOR: usize = 16_384;

/// End-to-end TTS codec generation and vocoder synthesis output.
#[derive(Debug, Clone, PartialEq)]
pub struct CodecSynthesisResult {
    /// Output waveform sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Flattened `[num_codebooks, num_frames]` RVQ token grid.
    pub codec_tokens: Vec<u32>,
    /// Number of RVQ codebook levels per frame.
    pub num_codebooks: usize,
    /// Number of generated temporal codec frames.
    pub num_frames: usize,
    /// Synthesized mono PCM waveform bounded in `[-1.0, 1.0]`.
    pub waveform: Vec<f32>,
}

/// Prosody, speaker, and emotion conditioning payload for [`Zonos3Recipe`].
#[derive(Debug, Clone, PartialEq)]
pub struct Zonos3Conditioning {
    /// Optional speaker reference embedding vector of length `speaker_dim`.
    pub speaker_embed: Option<Vec<f32>>,
    /// Target speaking rate in phonemes/second (must be finite and in `(0.0, 100.0]`).
    pub speaking_rate: f32,
    /// Target pitch standard deviation in Hz (must be finite and in `[0.0, 200.0]`).
    pub pitch_std: f32,
    /// Optional emotion weight vector of length `emotion_dim` (finite, non-negative).
    pub emotion_weights: Vec<f32>,
}

impl Default for Zonos3Conditioning {
    fn default() -> Self {
        Self {
            speaker_embed: None,
            speaking_rate: 15.0,
            pitch_std: 20.0,
            emotion_weights: Vec::new(),
        }
    }
}

impl Zonos3Conditioning {
    /// Validates prosody bounds, optional speaker embedding, and emotion vector fail-closed.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] or [`K3Error::TensorBoundsError`] if any field is
    /// non-finite, out of range, or mismatched against `speaker_dim` / `emotion_dim`.
    pub fn validate(&self, speaker_dim: usize, emotion_dim: usize) -> Result<(), K3Error> {
        if !self.speaking_rate.is_finite()
            || self.speaking_rate <= 0.0
            || self.speaking_rate > 100.0
        {
            return Err(K3Error::CapabilityMismatch {
                architecture: "zonos3".to_owned(),
                reason: format!(
                    "speaking_rate ({}) must be finite and in (0.0, 100.0]",
                    self.speaking_rate
                ),
            });
        }
        if !self.pitch_std.is_finite() || self.pitch_std < 0.0 || self.pitch_std > 200.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "zonos3".to_owned(),
                reason: format!(
                    "pitch_std ({}) must be finite and in [0.0, 200.0]",
                    self.pitch_std
                ),
            });
        }
        if let Some(spk) = self.speaker_embed.as_deref() {
            if spk.len() != speaker_dim {
                return Err(bounds_err(
                    "zonos3.speaker_embed",
                    speaker_dim,
                    spk.len(),
                    format!(
                        "expected speaker_embed len {speaker_dim}, got {}",
                        spk.len()
                    ),
                ));
            }
            validate_finite_slice("zonos3.speaker_embed", spk)?;
        }
        if !self.emotion_weights.is_empty() {
            if self.emotion_weights.len() != emotion_dim {
                return Err(bounds_err(
                    "zonos3.emotion_weights",
                    emotion_dim,
                    self.emotion_weights.len(),
                    format!(
                        "expected emotion_weights len {emotion_dim}, got {}",
                        self.emotion_weights.len()
                    ),
                ));
            }
            validate_finite_slice("zonos3.emotion_weights", &self.emotion_weights)?;
            for (idx, &w) in self.emotion_weights.iter().enumerate() {
                if w < 0.0 {
                    return Err(K3Error::CapabilityMismatch {
                        architecture: "zonos3".to_owned(),
                        reason: format!("emotion_weights[{idx}] ({w}) must be non-negative"),
                    });
                }
            }
        }
        Ok(())
    }
}

/// `Qwen3-TTS` autoregressive codec token generator and RVQ vocoder recipe (`"qwen3tts"`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen3TtsRecipe {
    /// Text/control input vocabulary size.
    pub vocab_size: usize,
    /// Transformer hidden dimension (`d_model`).
    pub hidden_dim: usize,
    /// Number of causal self-attention heads.
    pub n_heads: usize,
    /// Number of causal Transformer decoder layers.
    pub n_layers: usize,
    /// Intermediate FFN width.
    pub ffn_dim: usize,
    /// Maximum autoregressive sequence capacity.
    pub max_seq_len: usize,
    /// Number of RVQ acoustic codebook levels per frame.
    pub num_codebooks: usize,
    /// Token vocabulary size per RVQ codebook level.
    pub codebook_size: usize,
    /// Output PCM sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Output PCM samples synthesized per codec frame.
    pub upsample_factor: usize,
    /// Optional speaker conditioning vector width.
    pub speaker_dim: usize,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

impl Default for Qwen3TtsRecipe {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            hidden_dim: 1024,
            n_heads: 16,
            n_layers: 28,
            ffn_dim: 3072,
            max_seq_len: 4096,
            num_codebooks: 16,
            codebook_size: 2048,
            sample_rate_hz: 24_000,
            upsample_factor: 1920,
            speaker_dim: 1024,
            norm_eps: 1e-6,
        }
    }
}

impl Qwen3TtsRecipe {
    /// Validates structural dimensions, RVQ codebook bounds, sample rate, and epsilon.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant is violated.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        validate_transformer_dims(
            "qwen3tts",
            self.vocab_size,
            self.hidden_dim,
            self.n_heads,
            self.n_layers,
            self.ffn_dim,
            self.max_seq_len,
            self.norm_eps,
        )?;
        if self.speaker_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "qwen3tts".to_owned(),
                reason: "speaker_dim must be non-zero".to_owned(),
            });
        }
        validate_codec_dims(
            "qwen3tts",
            self.num_codebooks,
            self.codebook_size,
            self.sample_rate_hz,
            self.upsample_factor,
        )
    }

    /// Hydrates a [`Qwen3TtsRecipe`] from parsed [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if architecture is non-`qwen3tts` or invalid.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        validate_arch_id(metadata.architecture(), "qwen3tts")?;
        let def = Self::default();
        let hidden_dim = nonzero_or(metadata.embedding_dim(), def.hidden_dim);
        let n_heads = resolve_heads(metadata.head_count(), hidden_dim, def.n_heads);
        let recipe = Self {
            vocab_size: metadata
                .vocab_size()
                .filter(|&v| v > 0)
                .unwrap_or(def.vocab_size),
            hidden_dim,
            n_heads,
            n_layers: nonzero_or(metadata.layer_count(), def.n_layers),
            ffn_dim: metadata
                .feed_forward_length()
                .filter(|&v| v > 0)
                .unwrap_or(def.ffn_dim),
            max_seq_len: nonzero_or(metadata.context_length(), def.max_seq_len),
            norm_eps: metadata
                .rms_norm_eps()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(def.norm_eps),
            ..def
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`Qwen3TtsRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(v) = parse_gguf_usize(gguf, &["qwen3tts.vocab_size"]) {
            recipe.vocab_size = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["qwen3tts.embedding_length"]) {
            recipe.hidden_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["qwen3tts.attention.head_count"]) {
            recipe.n_heads = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["qwen3tts.block_count"]) {
            recipe.n_layers = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["qwen3tts.feed_forward_length"]) {
            recipe.ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["qwen3tts.context_length"]) {
            recipe.max_seq_len = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["qwen3tts.codec.num_codebooks", "qwen3tts.num_codebooks"],
        ) {
            recipe.num_codebooks = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["qwen3tts.codec.codebook_size", "qwen3tts.codebook_size"],
        ) {
            recipe.codebook_size = v;
        }
        if let Some(v) = parse_gguf_u32(
            gguf,
            &["qwen3tts.audio.sample_rate", "qwen3tts.sample_rate"],
        ) {
            recipe.sample_rate_hz = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &[
                "qwen3tts.vocoder.upsample_factor",
                "qwen3tts.upsample_factor",
            ],
        ) {
            recipe.upsample_factor = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["qwen3tts.speaker_dim"]) {
            recipe.speaker_dim = v;
        }
        if let Some(v) = parse_gguf_f32(
            gguf,
            &[
                "qwen3tts.attention.layer_norm_epsilon",
                "qwen3tts.layer_norm_eps",
            ],
        ) {
            recipe.norm_eps = v;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`Qwen3TtsRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = safetensors_arch(st);
        validate_arch_id(&arch, "qwen3tts")?;
        let def = Self::default();
        let recipe = Self {
            vocab_size: parse_st_usize(st, &["vocab_size", "qwen3tts.vocab_size"])
                .unwrap_or(def.vocab_size),
            hidden_dim: parse_st_usize(st, &["hidden_size", "qwen3tts.hidden_dim"])
                .unwrap_or(def.hidden_dim),
            n_heads: parse_st_usize(st, &["num_attention_heads", "qwen3tts.n_heads"])
                .unwrap_or(def.n_heads),
            n_layers: parse_st_usize(st, &["num_hidden_layers", "qwen3tts.n_layers"])
                .unwrap_or(def.n_layers),
            ffn_dim: parse_st_usize(st, &["intermediate_size", "qwen3tts.ffn_dim"])
                .unwrap_or(def.ffn_dim),
            max_seq_len: parse_st_usize(st, &["max_position_embeddings", "qwen3tts.max_seq_len"])
                .unwrap_or(def.max_seq_len),
            num_codebooks: parse_st_usize(st, &["num_codebooks", "qwen3tts.num_codebooks"])
                .unwrap_or(def.num_codebooks),
            codebook_size: parse_st_usize(st, &["codebook_size", "qwen3tts.codebook_size"])
                .unwrap_or(def.codebook_size),
            sample_rate_hz: parse_st_u32(st, &["sample_rate", "qwen3tts.sample_rate"])
                .unwrap_or(def.sample_rate_hz),
            upsample_factor: parse_st_usize(st, &["upsample_factor", "qwen3tts.upsample_factor"])
                .unwrap_or(def.upsample_factor),
            speaker_dim: parse_st_usize(st, &["speaker_dim", "qwen3tts.speaker_dim"])
                .unwrap_or(def.speaker_dim),
            norm_eps: parse_st_f32(st, &["layer_norm_eps", "rms_norm_eps", "qwen3tts.norm_eps"])
                .unwrap_or(def.norm_eps),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Constructs the causal decoder [`KvGeometry`] for capacity `n_ctx`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if recipe dimensions or `n_ctx` are invalid.
    pub fn kv_geometry(&self, n_ctx: usize) -> Result<KvGeometry, K3Error> {
        self.validate_config()?;
        KvGeometry::new(
            self.n_layers,
            self.n_heads,
            self.hidden_dim / self.n_heads,
            n_ctx,
            None,
        )
    }

    /// Autoregressively generates a `[num_codebooks, num_frames]` RVQ token grid from `prompt_tokens`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config, out-of-range tokens, non-finite speaker conditioning,
    /// context overflow, or missing/invalid weights.
    pub fn generate_codec_tokens(
        &self,
        weights: &dyn ModelWeights,
        prompt_tokens: &[u32],
        num_frames: usize,
        speaker_embed: Option<&[f32]>,
    ) -> Result<Vec<u32>, K3Error> {
        self.validate_config()?;
        let speaker_prefix = match speaker_embed {
            Some(spk) => {
                if spk.len() != self.speaker_dim {
                    return Err(bounds_err(
                        "qwen3tts.speaker_embed",
                        self.speaker_dim,
                        spk.len(),
                        format!(
                            "expected speaker_embed len {}, got {}",
                            self.speaker_dim,
                            spk.len()
                        ),
                    ));
                }
                validate_finite_slice("qwen3tts.speaker_embed", spk)?;
                let spk_w = require_2d_matvec(
                    weights,
                    &["qwen3tts.speaker_proj.weight"],
                    self.hidden_dim,
                    self.speaker_dim,
                )?;
                let spk_b = require_optional_1d_f32(
                    weights,
                    &["qwen3tts.speaker_proj.bias"],
                    self.hidden_dim,
                )?;
                let mut proj = vec![0.0_f32; self.hidden_dim];
                matvec_any(&mut proj, &spk_w, spk)?;
                if let Some(bias) = spk_b.as_deref() {
                    axpy_f32(&mut proj, bias, 1.0);
                }
                Some(proj)
            }
            None => None,
        };
        let cfg = CodecDecodeConfig {
            prefix: "qwen3tts",
            vocab_size: self.vocab_size,
            hidden_dim: self.hidden_dim,
            n_heads: self.n_heads,
            n_layers: self.n_layers,
            ffn_dim: self.ffn_dim,
            max_seq_len: self.max_seq_len,
            num_codebooks: self.num_codebooks,
            codebook_size: self.codebook_size,
            norm_eps: self.norm_eps,
        };
        generate_autoregressive_rvq(
            &cfg,
            weights,
            prompt_tokens,
            num_frames,
            speaker_prefix.as_deref(),
        )
    }

    /// Synthesizes mono PCM samples from a flattened `[num_codebooks, num_frames]` RVQ token grid.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid codes, mismatched grid size, or missing vocoder weights.
    pub fn decode_vocoder(
        &self,
        weights: &dyn ModelWeights,
        rvq_codes: &[u32],
        num_frames: usize,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        decode_rvq_to_waveform(
            "qwen3tts",
            weights,
            rvq_codes,
            self.num_codebooks,
            self.codebook_size,
            num_frames,
            self.hidden_dim,
            self.upsample_factor,
        )
    }

    /// Runs end-to-end prompt-to-RVQ generation followed by vocoder PCM synthesis.
    ///
    /// # Errors
    /// Returns [`K3Error`] on any validation, weight, or numeric error.
    pub fn synthesize(
        &self,
        weights: &dyn ModelWeights,
        prompt_tokens: &[u32],
        num_frames: usize,
        speaker_embed: Option<&[f32]>,
    ) -> Result<CodecSynthesisResult, K3Error> {
        let codec_tokens =
            self.generate_codec_tokens(weights, prompt_tokens, num_frames, speaker_embed)?;
        let waveform = self.decode_vocoder(weights, &codec_tokens, num_frames)?;
        Ok(CodecSynthesisResult {
            sample_rate_hz: self.sample_rate_hz,
            codec_tokens,
            num_codebooks: self.num_codebooks,
            num_frames,
            waveform,
        })
    }
}

impl ArchRecipe for Qwen3TtsRecipe {
    fn architecture_id(&self) -> &'static str {
        "qwen3tts"
    }

    fn requires_kv_cache(&self) -> bool {
        true
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        validate_metadata_quants("qwen3tts", metadata, weights)?;
        if weights.tensor_count() > 0 {
            let cfg = CodecDecodeConfig {
                prefix: "qwen3tts",
                vocab_size: self.vocab_size,
                hidden_dim: self.hidden_dim,
                n_heads: self.n_heads,
                n_layers: self.n_layers,
                ffn_dim: self.ffn_dim,
                max_seq_len: self.max_seq_len,
                num_codebooks: self.num_codebooks,
                codebook_size: self.codebook_size,
                norm_eps: self.norm_eps,
            };
            validate_codec_model_weights(&cfg, weights, self.upsample_factor)?;
        }
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let tokens = ctx.prompt_tokens().to_vec();
        run_causal_recipe_step(
            "qwen3tts",
            weights,
            ctx,
            &tokens,
            CausalDims {
                vocab_size: self.vocab_size,
                hidden_dim: self.hidden_dim,
                n_heads: self.n_heads,
                n_layers: self.n_layers,
                ffn_dim: self.ffn_dim,
                max_seq_len: self.max_seq_len,
                norm_eps: self.norm_eps,
            },
        )
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let token = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "qwen3tts".to_owned(),
                reason: "decode_step called without a staged decode_token".to_owned(),
            })?;
        run_causal_recipe_step(
            "qwen3tts",
            weights,
            ctx,
            &[token],
            CausalDims {
                vocab_size: self.vocab_size,
                hidden_dim: self.hidden_dim,
                n_heads: self.n_heads,
                n_layers: self.n_layers,
                ffn_dim: self.ffn_dim,
                max_seq_len: self.max_seq_len,
                norm_eps: self.norm_eps,
            },
        )
    }
}

/// Zyphra Zonos 3 conditioning-projected codec TTS recipe (`"zonos3"`).
#[derive(Debug, Clone, PartialEq)]
pub struct Zonos3Recipe {
    /// Text/control input vocabulary size.
    pub vocab_size: usize,
    /// Transformer hidden dimension (`d_model`).
    pub hidden_dim: usize,
    /// Number of causal self-attention heads.
    pub n_heads: usize,
    /// Number of causal Transformer layers.
    pub n_layers: usize,
    /// Intermediate FFN width.
    pub ffn_dim: usize,
    /// Maximum sequence capacity.
    pub max_seq_len: usize,
    /// Number of DAC/RVQ acoustic codebook levels (default `9`).
    pub num_codebooks: usize,
    /// Vocabulary size per codebook level.
    pub codebook_size: usize,
    /// Output PCM sample rate in Hertz (default `44_100`).
    pub sample_rate_hz: u32,
    /// Output PCM samples synthesized per codec frame.
    pub upsample_factor: usize,
    /// Speaker conditioning embedding dimension.
    pub speaker_dim: usize,
    /// Emotion conditioning vector dimension.
    pub emotion_dim: usize,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

impl Default for Zonos3Recipe {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            hidden_dim: 1024,
            n_heads: 16,
            n_layers: 24,
            ffn_dim: 4096,
            max_seq_len: 4096,
            num_codebooks: 9,
            codebook_size: 1024,
            sample_rate_hz: 44_100,
            upsample_factor: 512,
            speaker_dim: 256,
            emotion_dim: 8,
            norm_eps: 1e-5,
        }
    }
}

impl Zonos3Recipe {
    /// Validates structural dimensions, conditioning widths, codebook count, and sample rate.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        validate_transformer_dims(
            "zonos3",
            self.vocab_size,
            self.hidden_dim,
            self.n_heads,
            self.n_layers,
            self.ffn_dim,
            self.max_seq_len,
            self.norm_eps,
        )?;
        if self.speaker_dim == 0 || self.emotion_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "zonos3".to_owned(),
                reason: "speaker_dim and emotion_dim must be non-zero".to_owned(),
            });
        }
        validate_codec_dims(
            "zonos3",
            self.num_codebooks,
            self.codebook_size,
            self.sample_rate_hz,
            self.upsample_factor,
        )
    }

    /// Returns the flat input feature width consumed by `zonos3.cond.weight`
    /// (`speaker_dim + emotion_dim + 2` for `[speaking_rate, pitch_std]`).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if the sum overflows `usize`.
    pub fn conditioning_input_dim(&self) -> Result<usize, K3Error> {
        self.speaker_dim
            .checked_add(self.emotion_dim)
            .and_then(|v| v.checked_add(2))
            .ok_or_else(|| {
                bounds_err(
                    "zonos3.cond",
                    usize::MAX,
                    0,
                    "zonos3 conditioning dimension overflowed usize".to_owned(),
                )
            })
    }

    /// Hydrates a [`Zonos3Recipe`] from parsed [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid dims.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        validate_arch_id(metadata.architecture(), "zonos3")?;
        let def = Self::default();
        let hidden_dim = nonzero_or(metadata.embedding_dim(), def.hidden_dim);
        let n_heads = resolve_heads(metadata.head_count(), hidden_dim, def.n_heads);
        let recipe = Self {
            vocab_size: metadata
                .vocab_size()
                .filter(|&v| v > 0)
                .unwrap_or(def.vocab_size),
            hidden_dim,
            n_heads,
            n_layers: nonzero_or(metadata.layer_count(), def.n_layers),
            ffn_dim: metadata
                .feed_forward_length()
                .filter(|&v| v > 0)
                .unwrap_or(def.ffn_dim),
            max_seq_len: nonzero_or(metadata.context_length(), def.max_seq_len),
            norm_eps: metadata
                .rms_norm_eps()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(def.norm_eps),
            ..def
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`Zonos3Recipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.vocab_size"]) {
            recipe.vocab_size = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.embedding_length"]) {
            recipe.hidden_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.attention.head_count"]) {
            recipe.n_heads = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.block_count"]) {
            recipe.n_layers = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.feed_forward_length"]) {
            recipe.ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.context_length"]) {
            recipe.max_seq_len = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["zonos3.codec.num_codebooks", "zonos3.num_codebooks"],
        ) {
            recipe.num_codebooks = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["zonos3.codec.codebook_size", "zonos3.codebook_size"],
        ) {
            recipe.codebook_size = v;
        }
        if let Some(v) = parse_gguf_u32(gguf, &["zonos3.audio.sample_rate", "zonos3.sample_rate"]) {
            recipe.sample_rate_hz = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["zonos3.vocoder.upsample_factor", "zonos3.upsample_factor"],
        ) {
            recipe.upsample_factor = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.speaker_dim"]) {
            recipe.speaker_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["zonos3.emotion_dim"]) {
            recipe.emotion_dim = v;
        }
        if let Some(v) = parse_gguf_f32(
            gguf,
            &[
                "zonos3.attention.layer_norm_epsilon",
                "zonos3.layer_norm_eps",
            ],
        ) {
            recipe.norm_eps = v;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`Zonos3Recipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = safetensors_arch(st);
        validate_arch_id(&arch, "zonos3")?;
        let def = Self::default();
        let recipe = Self {
            vocab_size: parse_st_usize(st, &["vocab_size", "zonos3.vocab_size"])
                .unwrap_or(def.vocab_size),
            hidden_dim: parse_st_usize(st, &["hidden_size", "zonos3.hidden_dim"])
                .unwrap_or(def.hidden_dim),
            n_heads: parse_st_usize(st, &["num_attention_heads", "zonos3.n_heads"])
                .unwrap_or(def.n_heads),
            n_layers: parse_st_usize(st, &["num_hidden_layers", "zonos3.n_layers"])
                .unwrap_or(def.n_layers),
            ffn_dim: parse_st_usize(st, &["intermediate_size", "zonos3.ffn_dim"])
                .unwrap_or(def.ffn_dim),
            max_seq_len: parse_st_usize(st, &["max_position_embeddings", "zonos3.max_seq_len"])
                .unwrap_or(def.max_seq_len),
            num_codebooks: parse_st_usize(st, &["num_codebooks", "zonos3.num_codebooks"])
                .unwrap_or(def.num_codebooks),
            codebook_size: parse_st_usize(st, &["codebook_size", "zonos3.codebook_size"])
                .unwrap_or(def.codebook_size),
            sample_rate_hz: parse_st_u32(st, &["sample_rate", "zonos3.sample_rate"])
                .unwrap_or(def.sample_rate_hz),
            upsample_factor: parse_st_usize(st, &["upsample_factor", "zonos3.upsample_factor"])
                .unwrap_or(def.upsample_factor),
            speaker_dim: parse_st_usize(st, &["speaker_dim", "zonos3.speaker_dim"])
                .unwrap_or(def.speaker_dim),
            emotion_dim: parse_st_usize(st, &["emotion_dim", "zonos3.emotion_dim"])
                .unwrap_or(def.emotion_dim),
            norm_eps: parse_st_f32(st, &["layer_norm_eps", "rms_norm_eps", "zonos3.norm_eps"])
                .unwrap_or(def.norm_eps),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Projects validated speaker, emotion, and prosody conditioning into a single hidden prefix vector.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid conditioning values or missing/mismatched `zonos3.cond.weight`.
    pub fn build_conditioning_prefix(
        &self,
        weights: &dyn ModelWeights,
        cond: &Zonos3Conditioning,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        cond.validate(self.speaker_dim, self.emotion_dim)?;
        let in_dim = self.conditioning_input_dim()?;
        let mut features = vec![0.0_f32; in_dim];
        if let Some(spk) = cond.speaker_embed.as_deref() {
            features[..self.speaker_dim].copy_from_slice(spk);
        }
        if !cond.emotion_weights.is_empty() {
            let start = self.speaker_dim;
            features[start..start + self.emotion_dim].copy_from_slice(&cond.emotion_weights);
        }
        let prosody_start = self.speaker_dim + self.emotion_dim;
        features[prosody_start] = cond.speaking_rate * 0.01_f32;
        features[prosody_start + 1] = cond.pitch_std * 0.005_f32;

        let cond_w = require_2d_matvec(weights, &["zonos3.cond.weight"], self.hidden_dim, in_dim)?;
        let cond_b = require_optional_1d_f32(weights, &["zonos3.cond.bias"], self.hidden_dim)?;
        let mut prefix = vec![0.0_f32; self.hidden_dim];
        matvec_any(&mut prefix, &cond_w, &features)?;
        if let Some(bias) = cond_b.as_deref() {
            axpy_f32(&mut prefix, bias, 1.0);
        }
        validate_finite_slice("zonos3.cond_prefix", &prefix)?;
        Ok(prefix)
    }

    /// Generates a `[num_codebooks, num_frames]` codec grid conditioned on `cond`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid conditioning/config, context overflow, or missing weights.
    pub fn generate_codec_tokens(
        &self,
        weights: &dyn ModelWeights,
        prompt_tokens: &[u32],
        num_frames: usize,
        cond: &Zonos3Conditioning,
    ) -> Result<Vec<u32>, K3Error> {
        let prefix = self.build_conditioning_prefix(weights, cond)?;
        let cfg = CodecDecodeConfig {
            prefix: "zonos3",
            vocab_size: self.vocab_size,
            hidden_dim: self.hidden_dim,
            n_heads: self.n_heads,
            n_layers: self.n_layers,
            ffn_dim: self.ffn_dim,
            max_seq_len: self.max_seq_len,
            num_codebooks: self.num_codebooks,
            codebook_size: self.codebook_size,
            norm_eps: self.norm_eps,
        };
        generate_autoregressive_rvq(&cfg, weights, prompt_tokens, num_frames, Some(&prefix))
    }

    /// Synthesizes mono PCM samples from a `[num_codebooks, num_frames]` RVQ token grid.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid codes, mismatched grid size, or missing vocoder weights.
    pub fn decode_vocoder(
        &self,
        weights: &dyn ModelWeights,
        rvq_codes: &[u32],
        num_frames: usize,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        decode_rvq_to_waveform(
            "zonos3",
            weights,
            rvq_codes,
            self.num_codebooks,
            self.codebook_size,
            num_frames,
            self.hidden_dim,
            self.upsample_factor,
        )
    }

    /// Runs conditioned codec generation and vocoder PCM synthesis end-to-end.
    ///
    /// # Errors
    /// Returns [`K3Error`] on any validation, weight, or numeric failure.
    pub fn synthesize(
        &self,
        weights: &dyn ModelWeights,
        prompt_tokens: &[u32],
        num_frames: usize,
        cond: &Zonos3Conditioning,
    ) -> Result<CodecSynthesisResult, K3Error> {
        let codec_tokens = self.generate_codec_tokens(weights, prompt_tokens, num_frames, cond)?;
        let waveform = self.decode_vocoder(weights, &codec_tokens, num_frames)?;
        Ok(CodecSynthesisResult {
            sample_rate_hz: self.sample_rate_hz,
            codec_tokens,
            num_codebooks: self.num_codebooks,
            num_frames,
            waveform,
        })
    }

    /// Constructs the causal decoder [`KvGeometry`] for capacity `n_ctx`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if recipe dimensions or `n_ctx` are invalid.
    pub fn kv_geometry(&self, n_ctx: usize) -> Result<KvGeometry, K3Error> {
        self.validate_config()?;
        KvGeometry::new(
            self.n_layers,
            self.n_heads,
            self.hidden_dim / self.n_heads,
            n_ctx,
            None,
        )
    }
}

impl ArchRecipe for Zonos3Recipe {
    fn architecture_id(&self) -> &'static str {
        "zonos3"
    }

    fn requires_kv_cache(&self) -> bool {
        true
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        validate_metadata_quants("zonos3", metadata, weights)?;
        if weights.tensor_count() > 0 {
            let in_dim = self.conditioning_input_dim()?;
            let _ = require_2d_matvec(weights, &["zonos3.cond.weight"], self.hidden_dim, in_dim)?;
            let cfg = CodecDecodeConfig {
                prefix: "zonos3",
                vocab_size: self.vocab_size,
                hidden_dim: self.hidden_dim,
                n_heads: self.n_heads,
                n_layers: self.n_layers,
                ffn_dim: self.ffn_dim,
                max_seq_len: self.max_seq_len,
                num_codebooks: self.num_codebooks,
                codebook_size: self.codebook_size,
                norm_eps: self.norm_eps,
            };
            validate_codec_model_weights(&cfg, weights, self.upsample_factor)?;
        }
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let tokens = ctx.prompt_tokens().to_vec();
        run_causal_recipe_step(
            "zonos3",
            weights,
            ctx,
            &tokens,
            CausalDims {
                vocab_size: self.vocab_size,
                hidden_dim: self.hidden_dim,
                n_heads: self.n_heads,
                n_layers: self.n_layers,
                ffn_dim: self.ffn_dim,
                max_seq_len: self.max_seq_len,
                norm_eps: self.norm_eps,
            },
        )
    }

    fn decode_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let token = ctx
            .decode_token()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "zonos3".to_owned(),
                reason: "decode_step called without a staged decode_token".to_owned(),
            })?;
        run_causal_recipe_step(
            "zonos3",
            weights,
            ctx,
            &[token],
            CausalDims {
                vocab_size: self.vocab_size,
                hidden_dim: self.hidden_dim,
                n_heads: self.n_heads,
                n_layers: self.n_layers,
                ffn_dim: self.ffn_dim,
                max_seq_len: self.max_seq_len,
                norm_eps: self.norm_eps,
            },
        )
    }
}

/// Lightweight zero-KV vocoder and TTS synthesis recipe (`"tiny-voca"`).
#[derive(Debug, Clone, PartialEq)]
pub struct TinyVocaRecipe {
    /// Input token vocabulary size.
    pub vocab_size: usize,
    /// Acoustic projection hidden width.
    pub hidden_dim: usize,
    /// Number of RVQ/VQ codebook levels (default `1`).
    pub num_codebooks: usize,
    /// Vocabulary size per codebook level.
    pub codebook_size: usize,
    /// Output PCM sample rate in Hertz (default `22_050`).
    pub sample_rate_hz: u32,
    /// Output PCM samples synthesized per frame.
    pub upsample_factor: usize,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

impl Default for TinyVocaRecipe {
    fn default() -> Self {
        Self {
            vocab_size: 512,
            hidden_dim: 128,
            num_codebooks: 1,
            codebook_size: 1024,
            sample_rate_hz: 22_050,
            upsample_factor: 256,
            norm_eps: 1e-5,
        }
    }
}

impl TinyVocaRecipe {
    /// Validates vocabulary, acoustic width, codebook bounds, sample rate, and epsilon.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        if self.vocab_size == 0 || self.hidden_dim == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "tiny-voca".to_owned(),
                reason: "vocab_size and hidden_dim must be non-zero".to_owned(),
            });
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "tiny-voca".to_owned(),
                reason: format!("norm_eps ({}) must be finite and > 0", self.norm_eps),
            });
        }
        validate_codec_dims(
            "tiny-voca",
            self.num_codebooks,
            self.codebook_size,
            self.sample_rate_hz,
            self.upsample_factor,
        )
    }

    /// Hydrates a [`TinyVocaRecipe`] from parsed [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid dims.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        validate_arch_id(metadata.architecture(), "tiny-voca")?;
        let def = Self::default();
        let recipe = Self {
            vocab_size: metadata
                .vocab_size()
                .filter(|&v| v > 0)
                .unwrap_or(def.vocab_size),
            hidden_dim: nonzero_or(metadata.embedding_dim(), def.hidden_dim),
            norm_eps: metadata
                .rms_norm_eps()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(def.norm_eps),
            ..def
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`TinyVocaRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(v) = parse_gguf_usize(gguf, &["tiny-voca.vocab_size", "tiny_voca.vocab_size"]) {
            recipe.vocab_size = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["tiny-voca.embedding_length", "tiny_voca.embedding_length"],
        ) {
            recipe.hidden_dim = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &[
                "tiny-voca.codec.num_codebooks",
                "tiny-voca.num_codebooks",
                "tiny_voca.num_codebooks",
            ],
        ) {
            recipe.num_codebooks = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &[
                "tiny-voca.codec.codebook_size",
                "tiny-voca.codebook_size",
                "tiny_voca.codebook_size",
            ],
        ) {
            recipe.codebook_size = v;
        }
        if let Some(v) = parse_gguf_u32(
            gguf,
            &[
                "tiny-voca.audio.sample_rate",
                "tiny-voca.sample_rate",
                "tiny_voca.sample_rate",
            ],
        ) {
            recipe.sample_rate_hz = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &[
                "tiny-voca.vocoder.upsample_factor",
                "tiny-voca.upsample_factor",
                "tiny_voca.upsample_factor",
            ],
        ) {
            recipe.upsample_factor = v;
        }
        if let Some(v) = parse_gguf_f32(
            gguf,
            &["tiny-voca.layer_norm_eps", "tiny_voca.layer_norm_eps"],
        ) {
            recipe.norm_eps = v;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`TinyVocaRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = safetensors_arch(st);
        validate_arch_id(&arch, "tiny-voca")?;
        let def = Self::default();
        let recipe = Self {
            vocab_size: parse_st_usize(st, &["vocab_size", "tiny-voca.vocab_size"])
                .unwrap_or(def.vocab_size),
            hidden_dim: parse_st_usize(st, &["hidden_size", "tiny-voca.hidden_dim"])
                .unwrap_or(def.hidden_dim),
            num_codebooks: parse_st_usize(st, &["num_codebooks", "tiny-voca.num_codebooks"])
                .unwrap_or(def.num_codebooks),
            codebook_size: parse_st_usize(st, &["codebook_size", "tiny-voca.codebook_size"])
                .unwrap_or(def.codebook_size),
            sample_rate_hz: parse_st_u32(st, &["sample_rate", "tiny-voca.sample_rate"])
                .unwrap_or(def.sample_rate_hz),
            upsample_factor: parse_st_usize(st, &["upsample_factor", "tiny-voca.upsample_factor"])
                .unwrap_or(def.upsample_factor),
            norm_eps: parse_st_f32(st, &["layer_norm_eps", "tiny-voca.norm_eps"])
                .unwrap_or(def.norm_eps),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Synthesizes mono PCM samples from a `[num_codebooks, num_frames]` VQ/RVQ token grid.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid codes, mismatched lengths, or missing vocoder weights.
    pub fn decode_vocoder(
        &self,
        weights: &dyn ModelWeights,
        codes: &[u32],
        num_frames: usize,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        decode_rvq_to_waveform(
            "tiny-voca",
            weights,
            codes,
            self.num_codebooks,
            self.codebook_size,
            num_frames,
            self.hidden_dim,
            self.upsample_factor,
        )
    }

    /// Maps input token IDs through the lightweight acoustic projection, predicts codec tokens,
    /// and decodes PCM audio via [`Self::decode_vocoder`].
    ///
    /// # Errors
    /// Returns [`K3Error`] on empty/out-of-range tokens or missing/invalid weights.
    pub fn synthesize_from_tokens(
        &self,
        weights: &dyn ModelWeights,
        tokens: &[u32],
    ) -> Result<CodecSynthesisResult, K3Error> {
        self.validate_config()?;
        let (hidden, _) = self.encode_acoustic(weights, tokens)?;
        let num_frames = tokens.len();
        let d = self.hidden_dim;
        let mut codec_tokens =
            vec![0_u32; checked_mul("tiny_voca_codes", self.num_codebooks, num_frames)?];
        let mut logits = vec![0.0_f32; self.codebook_size];
        for c in 0..self.num_codebooks {
            let head_name = format!("tiny-voca.codec_head.{c}.weight");
            let head_w = require_2d_matvec(weights, &[&head_name], self.codebook_size, d)?;
            let head_b = require_optional_1d_f32(
                weights,
                &[&format!("tiny-voca.codec_head.{c}.bias")],
                self.codebook_size,
            )?;
            for f in 0..num_frames {
                matvec_any(&mut logits, &head_w, &hidden[f * d..(f + 1) * d])?;
                if let Some(bias) = head_b.as_deref() {
                    axpy_f32(&mut logits, bias, 1.0);
                }
                codec_tokens[c * num_frames + f] = argmax_u32("tiny-voca.codec_logits", &logits)?;
            }
        }
        let waveform = self.decode_vocoder(weights, &codec_tokens, num_frames)?;
        Ok(CodecSynthesisResult {
            sample_rate_hz: self.sample_rate_hz,
            codec_tokens,
            num_codebooks: self.num_codebooks,
            num_frames,
            waveform,
        })
    }

    fn encode_acoustic<'w>(
        &self,
        weights: &'w dyn ModelWeights,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, TensorView<'w>), K3Error> {
        validate_token_ids("tiny-voca", tokens, self.vocab_size)?;
        let d = self.hidden_dim;
        let (emb_view, _) =
            require_embedding_table(weights, &["tiny-voca.tok_emb.weight"], self.vocab_size, d)?;
        let ln_w = require_1d_f32(weights, &["tiny-voca.norm.weight"], d)?;
        let ln_b = require_1d_f32(weights, &["tiny-voca.norm.bias"], d)?;
        let acoustic_w = require_2d_matvec(weights, &["tiny-voca.acoustic.weight"], d, d)?;
        let acoustic_b = require_optional_1d_f32(weights, &["tiny-voca.acoustic.bias"], d)?;

        let seq_len = tokens.len();
        let mut emb = vec![0.0_f32; checked_mul("tiny_voca_emb", seq_len, d)?];
        for (i, &tok) in tokens.iter().enumerate() {
            dequantize_row_f32(&emb_view, tok as usize, &mut emb[i * d..(i + 1) * d])?;
        }
        let mut out = vec![0.0_f32; emb.len()];
        matmul_any(&mut out, &acoustic_w, &emb, seq_len)?;
        add_bias_seq(&mut out, acoustic_b.as_deref(), seq_len, d);
        gelu_inplace(&mut out)?;
        axpy_f32(&mut out, &emb, 1.0);
        apply_layernorm_seq(&mut out, seq_len, d, &ln_w, &ln_b, self.norm_eps)?;
        Ok((out, emb_view))
    }
}

impl ArchRecipe for TinyVocaRecipe {
    fn architecture_id(&self) -> &'static str {
        "tiny-voca"
    }

    fn requires_kv_cache(&self) -> bool {
        false
    }

    fn supports_quant(&self, quant: QuantType) -> bool {
        is_supported_quant(quant)
    }

    fn validate_model(
        &self,
        metadata: &ModelMetadata,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        validate_metadata_quants("tiny-voca", metadata, weights)?;
        if weights.tensor_count() > 0 {
            let d = self.hidden_dim;
            let _ = require_embedding_table(
                weights,
                &["tiny-voca.tok_emb.weight"],
                self.vocab_size,
                d,
            )?;
            let _ = require_2d_matvec(weights, &["tiny-voca.acoustic.weight"], d, d)?;
            let _ = require_1d_f32(weights, &["tiny-voca.norm.weight"], d)?;
            let _ = require_1d_f32(weights, &["tiny-voca.norm.bias"], d)?;
            for c in 0..self.num_codebooks {
                let _ = require_2d_matvec(
                    weights,
                    &[&format!("tiny-voca.codec_head.{c}.weight")],
                    self.codebook_size,
                    d,
                )?;
                let _ = require_embedding_table(
                    weights,
                    &[&format!("tiny-voca.rvq.{c}.weight")],
                    self.codebook_size,
                    d,
                )?;
            }
            let _ = require_2d_matvec(
                weights,
                &["tiny-voca.vocoder.proj.weight"],
                self.upsample_factor,
                d,
            )?;
        }
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        let tokens = ctx.prompt_tokens().to_vec();
        let (hidden, emb_view) = self.encode_acoustic(weights, &tokens)?;
        let d = self.hidden_dim;
        let last = &hidden[(tokens.len() - 1) * d..tokens.len() * d];
        if ctx.compute_logits() {
            project_lm_logits("tiny-voca", weights, &emb_view, last, self.vocab_size, ctx)?;
        }
        if let Some(wave_slot) = ctx.audio_waveform_mut() {
            if wave_slot.sample_rate_hz() != self.sample_rate_hz {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "tiny-voca".to_owned(),
                    reason: format!(
                        "audio_waveform sample rate {} Hz != recipe {} Hz",
                        wave_slot.sample_rate_hz(),
                        self.sample_rate_hz
                    ),
                });
            }
            let synth = self.synthesize_from_tokens(weights, &tokens)?;
            let buf = wave_slot
                .samples_mut()
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "tiny-voca".to_owned(),
                    reason: "audio_waveform attachment is read-only".to_owned(),
                })?;
            if buf.len() < synth.waveform.len() {
                return Err(bounds_err(
                    "tiny-voca.audio_waveform",
                    synth.waveform.len(),
                    buf.len(),
                    format!(
                        "audio_waveform len {} < synthesized len {}",
                        buf.len(),
                        synth.waveform.len()
                    ),
                ));
            }
            buf[..synth.waveform.len()].copy_from_slice(&synth.waveform);
        }
        Ok(())
    }

    fn decode_step(
        &self,
        _ctx: &mut ExecutionContext<'_>,
        _weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        Err(K3Error::CapabilityMismatch {
            architecture: "tiny-voca".to_owned(),
            reason:
                "TinyVocaRecipe is a zero-KV feed-forward vocoder and does not execute token decode"
                    .to_owned(),
        })
    }
}

// ---------------------------------------------------------------------------
// Shared internal helpers reused by duplex_asr.rs
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) struct CausalDims {
    pub(crate) vocab_size: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) n_layers: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) norm_eps: f32,
}

#[derive(Clone, Copy)]
pub(crate) struct CodecDecodeConfig<'a> {
    pub(crate) prefix: &'a str,
    pub(crate) vocab_size: usize,
    pub(crate) hidden_dim: usize,
    pub(crate) n_heads: usize,
    pub(crate) n_layers: usize,
    pub(crate) ffn_dim: usize,
    pub(crate) max_seq_len: usize,
    pub(crate) num_codebooks: usize,
    pub(crate) codebook_size: usize,
    pub(crate) norm_eps: f32,
}

pub(crate) const fn nonzero_or(val: usize, fallback: usize) -> usize {
    if val > 0 { val } else { fallback }
}

pub(crate) const fn resolve_heads(meta_heads: usize, hidden_dim: usize, fallback: usize) -> usize {
    if meta_heads > 0 && hidden_dim % meta_heads == 0 {
        meta_heads
    } else if hidden_dim % fallback == 0 {
        fallback
    } else if hidden_dim >= 64 && hidden_dim % 64 == 0 {
        hidden_dim / 64
    } else if hidden_dim % 8 == 0 {
        8
    } else if hidden_dim % 4 == 0 {
        4
    } else if hidden_dim % 2 == 0 {
        2
    } else {
        1
    }
}

pub(crate) fn validate_arch_id(raw_arch: &str, canonical: &str) -> Result<(), K3Error> {
    let lower = raw_arch.trim().to_ascii_lowercase();
    let canon_low = canonical.to_ascii_lowercase();
    let canon_under = canon_low.replace('-', "_");
    let canon_hyphen = canon_low.replace('_', "-");
    let matches_base = |c: &str| {
        lower == c || lower.starts_with(&format!("{c}-")) || lower.starts_with(&format!("{c}_"))
    };
    if matches_base(&canon_low) || matches_base(&canon_under) || matches_base(&canon_hyphen) {
        Ok(())
    } else {
        Err(K3Error::CapabilityMismatch {
            architecture: lower,
            reason: format!("expected '{canonical}' architecture metadata, got '{raw_arch}'"),
        })
    }
}

pub(crate) fn safetensors_arch(st: &SafeTensorsFile<'_>) -> String {
    st.metadata_value("model_type")
        .or_else(|| st.metadata_value("general.architecture"))
        .unwrap_or_else(|| st.metadata().architecture())
        .trim()
        .to_ascii_lowercase()
}

pub(crate) fn parse_gguf_usize(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<usize> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key).and_then(GgufValue::as_usize) {
            return Some(val);
        }
    }
    None
}

pub(crate) fn parse_gguf_u32(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<u32> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key).and_then(GgufValue::as_u32) {
            return Some(val);
        }
    }
    None
}

pub(crate) fn parse_gguf_f32(gguf: &GgufFile<'_>, keys: &[&str]) -> Option<f32> {
    for &key in keys {
        if let Some(val) = gguf.metadata_value(key).and_then(GgufValue::as_f32) {
            return Some(val);
        }
    }
    None
}

pub(crate) fn parse_st_usize(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<usize> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            if let Ok(val) = raw.trim().parse::<usize>() {
                return Some(val);
            }
        }
    }
    None
}

pub(crate) fn parse_st_u32(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<u32> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            if let Ok(val) = raw.trim().parse::<u32>() {
                return Some(val);
            }
        }
    }
    None
}

pub(crate) fn parse_st_f32(st: &SafeTensorsFile<'_>, keys: &[&str]) -> Option<f32> {
    for &key in keys {
        if let Some(raw) = st.metadata_value(key) {
            if let Ok(val) = raw.trim().parse::<f32>() {
                return Some(val);
            }
        }
    }
    None
}

pub(crate) fn validate_tts_sample_rate(arch: &str, sample_rate_hz: u32) -> Result<(), K3Error> {
    if SUPPORTED_TTS_SAMPLE_RATES.contains(&sample_rate_hz) {
        Ok(())
    } else {
        Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!(
                "unsupported sample rate {sample_rate_hz} Hz (expected one of {SUPPORTED_TTS_SAMPLE_RATES:?})"
            ),
        })
    }
}

pub(crate) fn validate_codec_dims(
    arch: &str,
    num_codebooks: usize,
    codebook_size: usize,
    sample_rate_hz: u32,
    upsample_factor: usize,
) -> Result<(), K3Error> {
    if num_codebooks == 0 || num_codebooks > MAX_CODEC_CODEBOOKS {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("num_codebooks ({num_codebooks}) must be in 1..={MAX_CODEC_CODEBOOKS}"),
        });
    }
    if codebook_size == 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: "codebook_size must be non-zero".to_owned(),
        });
    }
    validate_tts_sample_rate(arch, sample_rate_hz)?;
    if upsample_factor == 0 || upsample_factor > MAX_UPSAMPLE_FACTOR {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!(
                "upsample_factor ({upsample_factor}) must be in 1..={MAX_UPSAMPLE_FACTOR}"
            ),
        });
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "validates shared Transformer dimensions in a single fail-closed call"
)]
pub(crate) fn validate_transformer_dims(
    arch: &str,
    vocab_size: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_layers: usize,
    ffn_dim: usize,
    max_seq_len: usize,
    norm_eps: f32,
) -> Result<(), K3Error> {
    for (name, val) in [
        ("vocab_size", vocab_size),
        ("hidden_dim", hidden_dim),
        ("n_heads", n_heads),
        ("n_layers", n_layers),
        ("ffn_dim", ffn_dim),
        ("max_seq_len", max_seq_len),
    ] {
        if val == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: format!("{arch} config field '{name}' must be non-zero"),
            });
        }
    }
    if hidden_dim % n_heads != 0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("hidden_dim ({hidden_dim}) is not divisible by n_heads ({n_heads})"),
        });
    }
    if !norm_eps.is_finite() || norm_eps <= 0.0 {
        return Err(K3Error::CapabilityMismatch {
            architecture: arch.to_owned(),
            reason: format!("norm_eps ({norm_eps}) must be finite and > 0"),
        });
    }
    Ok(())
}

pub(crate) fn validate_metadata_quants(
    arch: &str,
    metadata: &ModelMetadata,
    weights: &dyn ModelWeights,
) -> Result<(), K3Error> {
    for desc in metadata.tensors() {
        if !is_supported_quant(desc.quant()) {
            return Err(K3Error::unsupported_tensor_quant(
                arch,
                desc.name(),
                desc.quant(),
            ));
        }
        if weights.tensor_count() > 0 {
            let view = weights.tensor(desc.name())?;
            if !is_supported_quant(view.quant()) {
                return Err(K3Error::unsupported_tensor_quant(
                    arch,
                    view.name(),
                    view.quant(),
                ));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_token_ids(
    arch: &str,
    tokens: &[u32],
    vocab_size: usize,
) -> Result<(), K3Error> {
    if tokens.is_empty() {
        return Err(bounds_err(
            arch,
            1,
            0,
            format!("{arch} requires at least one token"),
        ));
    }
    for (idx, &tok) in tokens.iter().enumerate() {
        if usize::try_from(tok).unwrap_or(usize::MAX) >= vocab_size {
            return Err(bounds_err(
                arch,
                vocab_size,
                tok as usize,
                format!("token ID {tok} at index {idx} exceeds vocab_size={vocab_size}"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn apply_layernorm_seq(
    data: &mut [f32],
    seq_len: usize,
    dim: usize,
    weight: &[f32],
    bias: &[f32],
    eps: f32,
) -> Result<(), K3Error> {
    let mut tmp = vec![0.0_f32; dim];
    for r in 0..seq_len {
        let row = &mut data[r * dim..(r + 1) * dim];
        layernorm(&mut tmp, row, Some(weight), Some(bias), eps)?;
        row.copy_from_slice(&tmp);
    }
    Ok(())
}

pub(crate) fn argmax_u32(name: &str, logits: &[f32]) -> Result<u32, K3Error> {
    if logits.is_empty() {
        return Err(bounds_err(
            name,
            1,
            0,
            format!("{name} logits cannot be empty"),
        ));
    }
    validate_finite_slice(name, logits)?;
    let mut best_idx = 0_usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    u32::try_from(best_idx).map_err(|_| {
        bounds_err(
            name,
            u32::MAX as usize,
            best_idx,
            format!("{name} argmax index {best_idx} overflows u32"),
        )
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "executes one causal Transformer block with KV cache reuse across TTS/duplex/omni recipes"
)]
pub(crate) fn run_causal_transformer_layer(
    prefix: &str,
    weights: &dyn ModelWeights,
    layer: usize,
    hidden_dim: usize,
    n_heads: usize,
    ffn_dim: usize,
    norm_eps: f32,
    start_pos: usize,
    seq_len: usize,
    kv_view: &mut KvCacheView<'_>,
    hidden: &mut [f32],
) -> Result<(), K3Error> {
    run_causal_attn_sublayer(
        prefix, weights, layer, hidden_dim, n_heads, norm_eps, start_pos, seq_len, kv_view, hidden,
    )?;
    run_causal_ffn_sublayer(
        prefix, weights, layer, hidden_dim, ffn_dim, norm_eps, seq_len, hidden,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs LayerNorm + causal self-attention + KV cache write + residual projection"
)]
fn run_causal_attn_sublayer(
    prefix: &str,
    weights: &dyn ModelWeights,
    layer: usize,
    hidden_dim: usize,
    n_heads: usize,
    norm_eps: f32,
    start_pos: usize,
    seq_len: usize,
    kv_view: &mut KvCacheView<'_>,
    hidden: &mut [f32],
) -> Result<(), K3Error> {
    let total = checked_mul(prefix, seq_len, hidden_dim)?;
    let head_dim = hidden_dim / n_heads;
    #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
    let scale = 1.0_f32 / (head_dim as f32).sqrt();
    let end_pos = start_pos + seq_len;

    let ln1_w = require_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.ln1.weight")],
        hidden_dim,
    )?;
    let ln1_b = require_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.ln1.bias")],
        hidden_dim,
    )?;
    let mut norm = hidden.to_vec();
    apply_layernorm_seq(&mut norm, seq_len, hidden_dim, &ln1_w, &ln1_b, norm_eps)?;

    let q_w = require_2d_matvec(
        weights,
        &[&format!("{prefix}.blocks.{layer}.q.weight")],
        hidden_dim,
        hidden_dim,
    )?;
    let k_w = require_2d_matvec(
        weights,
        &[&format!("{prefix}.blocks.{layer}.k.weight")],
        hidden_dim,
        hidden_dim,
    )?;
    let v_w = require_2d_matvec(
        weights,
        &[&format!("{prefix}.blocks.{layer}.v.weight")],
        hidden_dim,
        hidden_dim,
    )?;
    let o_w = require_2d_matvec(
        weights,
        &[&format!("{prefix}.blocks.{layer}.o.weight")],
        hidden_dim,
        hidden_dim,
    )?;
    let q_b = require_optional_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.q.bias")],
        hidden_dim,
    )?;
    let k_b = require_optional_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.k.bias")],
        hidden_dim,
    )?;
    let v_b = require_optional_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.v.bias")],
        hidden_dim,
    )?;
    let o_b = require_optional_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.o.bias")],
        hidden_dim,
    )?;

    let mut q = vec![0.0_f32; total];
    let mut k = vec![0.0_f32; total];
    let mut v = vec![0.0_f32; total];
    matmul_any(&mut q, &q_w, &norm, seq_len)?;
    add_bias_seq(&mut q, q_b.as_deref(), seq_len, hidden_dim);
    matmul_any(&mut k, &k_w, &norm, seq_len)?;
    add_bias_seq(&mut k, k_b.as_deref(), seq_len, hidden_dim);
    matmul_any(&mut v, &v_w, &norm, seq_len)?;
    add_bias_seq(&mut v, v_b.as_deref(), seq_len, hidden_dim);

    for m in 0..seq_len {
        let (k_slot, v_slot) = kv_view.write_pos_range(layer, start_pos + m)?;
        k_slot.copy_from_slice(&k[m * hidden_dim..(m + 1) * hidden_dim]);
        v_slot.copy_from_slice(&v[m * hidden_dim..(m + 1) * hidden_dim]);
    }

    let mut attn_ctx = vec![0.0_f32; total];
    let mut scratch = vec![0.0_f32; end_pos];
    let (k_plane, v_plane) = kv_view.valid_kv_range(layer, end_pos)?;
    causal_attention_prefill(
        &mut attn_ctx,
        &q,
        k_plane,
        v_plane,
        seq_len,
        n_heads,
        head_dim,
        start_pos,
        end_pos,
        scale,
        &mut scratch,
    )?;

    let mut attn_out = vec![0.0_f32; total];
    matmul_any(&mut attn_out, &o_w, &attn_ctx, seq_len)?;
    add_bias_seq(&mut attn_out, o_b.as_deref(), seq_len, hidden_dim);
    axpy_f32(hidden, &attn_out, 1.0);
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "runs LayerNorm + GELU FFN residual block"
)]
fn run_causal_ffn_sublayer(
    prefix: &str,
    weights: &dyn ModelWeights,
    layer: usize,
    hidden_dim: usize,
    ffn_dim: usize,
    norm_eps: f32,
    seq_len: usize,
    hidden: &mut [f32],
) -> Result<(), K3Error> {
    let total = checked_mul(prefix, seq_len, hidden_dim)?;
    let ln2_w = require_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.ln2.weight")],
        hidden_dim,
    )?;
    let ln2_b = require_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.ln2.bias")],
        hidden_dim,
    )?;
    let mut norm = hidden.to_vec();
    apply_layernorm_seq(&mut norm, seq_len, hidden_dim, &ln2_w, &ln2_b, norm_eps)?;

    let fc1_w = require_2d_matvec(
        weights,
        &[&format!("{prefix}.blocks.{layer}.fc1.weight")],
        ffn_dim,
        hidden_dim,
    )?;
    let fc2_w = require_2d_matvec(
        weights,
        &[&format!("{prefix}.blocks.{layer}.fc2.weight")],
        hidden_dim,
        ffn_dim,
    )?;
    let fc1_b = require_optional_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.fc1.bias")],
        ffn_dim,
    )?;
    let fc2_b = require_optional_1d_f32(
        weights,
        &[&format!("{prefix}.blocks.{layer}.fc2.bias")],
        hidden_dim,
    )?;

    let mut ffn = vec![0.0_f32; checked_mul(prefix, seq_len, ffn_dim)?];
    matmul_any(&mut ffn, &fc1_w, &norm, seq_len)?;
    add_bias_seq(&mut ffn, fc1_b.as_deref(), seq_len, ffn_dim);
    gelu_inplace(&mut ffn)?;

    let mut ffn_out = vec![0.0_f32; total];
    matmul_any(&mut ffn_out, &fc2_w, &ffn, seq_len)?;
    add_bias_seq(&mut ffn_out, fc2_b.as_deref(), seq_len, hidden_dim);
    axpy_f32(hidden, &ffn_out, 1.0);
    Ok(())
}

pub(crate) fn validate_causal_blocks(
    prefix: &str,
    weights: &dyn ModelWeights,
    n_layers: usize,
    hidden_dim: usize,
    ffn_dim: usize,
) -> Result<(), K3Error> {
    for layer in 0..n_layers {
        let _ = require_1d_f32(
            weights,
            &[&format!("{prefix}.blocks.{layer}.ln1.weight")],
            hidden_dim,
        )?;
        let _ = require_1d_f32(
            weights,
            &[&format!("{prefix}.blocks.{layer}.ln1.bias")],
            hidden_dim,
        )?;
        for proj in ["q", "k", "v", "o"] {
            let _ = require_2d_matvec(
                weights,
                &[&format!("{prefix}.blocks.{layer}.{proj}.weight")],
                hidden_dim,
                hidden_dim,
            )?;
        }
        let _ = require_1d_f32(
            weights,
            &[&format!("{prefix}.blocks.{layer}.ln2.weight")],
            hidden_dim,
        )?;
        let _ = require_1d_f32(
            weights,
            &[&format!("{prefix}.blocks.{layer}.ln2.bias")],
            hidden_dim,
        )?;
        let _ = require_2d_matvec(
            weights,
            &[&format!("{prefix}.blocks.{layer}.fc1.weight")],
            ffn_dim,
            hidden_dim,
        )?;
        let _ = require_2d_matvec(
            weights,
            &[&format!("{prefix}.blocks.{layer}.fc2.weight")],
            hidden_dim,
            ffn_dim,
        )?;
    }
    Ok(())
}

pub(crate) fn validate_codec_model_weights(
    cfg: &CodecDecodeConfig<'_>,
    weights: &dyn ModelWeights,
    upsample_factor: usize,
) -> Result<(), K3Error> {
    let p = cfg.prefix;
    let d = cfg.hidden_dim;
    let _ = require_embedding_table(
        weights,
        &[&format!("{p}.tok_emb.weight")],
        cfg.vocab_size,
        d,
    )?;
    let _ = require_1d_f32(weights, &[&format!("{p}.norm.weight")], d)?;
    let _ = require_1d_f32(weights, &[&format!("{p}.norm.bias")], d)?;
    validate_causal_blocks(p, weights, cfg.n_layers, d, cfg.ffn_dim)?;
    for c in 0..cfg.num_codebooks {
        let _ = require_2d_matvec(
            weights,
            &[&format!("{p}.codec_head.{c}.weight")],
            cfg.codebook_size,
            d,
        )?;
        let _ = require_embedding_table(
            weights,
            &[&format!("{p}.rvq.{c}.weight")],
            cfg.codebook_size,
            d,
        )?;
    }
    let _ = require_2d_matvec(
        weights,
        &[&format!("{p}.vocoder.proj.weight")],
        upsample_factor,
        d,
    )?;
    Ok(())
}

pub(crate) fn run_causal_recipe_step(
    prefix: &str,
    weights: &dyn ModelWeights,
    ctx: &mut ExecutionContext<'_>,
    tokens: &[u32],
    dims: CausalDims,
) -> Result<(), K3Error> {
    validate_token_ids(prefix, tokens, dims.vocab_size)?;
    let start_pos = ctx.position();
    let end_pos = start_pos
        .checked_add(tokens.len())
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: dims.max_seq_len,
        })?;
    if end_pos > dims.max_seq_len || end_pos > ctx.n_ctx() {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: end_pos,
            max_context_tokens: dims.max_seq_len.min(ctx.n_ctx()),
        });
    }
    if ctx.compute_logits() && ctx.logits().len() < dims.vocab_size {
        return Err(bounds_err(
            "logits",
            dims.vocab_size,
            ctx.logits().len(),
            format!(
                "logits buffer len {} < vocab_size ({})",
                ctx.logits().len(),
                dims.vocab_size
            ),
        ));
    }

    let geom = KvGeometry::new(
        dims.n_layers,
        dims.n_heads,
        dims.hidden_dim / dims.n_heads,
        ctx.n_ctx(),
        None,
    )?;
    let d = dims.hidden_dim;
    let (emb_view, _) = require_embedding_table(
        weights,
        &[&format!("{prefix}.tok_emb.weight")],
        dims.vocab_size,
        d,
    )?;
    let mut hidden = vec![0.0_f32; checked_mul(prefix, tokens.len(), d)?];
    for (i, &tok) in tokens.iter().enumerate() {
        dequantize_row_f32(&emb_view, tok as usize, &mut hidden[i * d..(i + 1) * d])?;
    }

    {
        let mut kv_view = KvCacheView::new(ctx.kv_cache_mut(), geom)?;
        for layer in 0..dims.n_layers {
            run_causal_transformer_layer(
                prefix,
                weights,
                layer,
                d,
                dims.n_heads,
                dims.ffn_dim,
                dims.norm_eps,
                start_pos,
                tokens.len(),
                &mut kv_view,
                &mut hidden,
            )?;
        }
    }
    ctx.advance_position(tokens.len())?;

    if ctx.compute_logits() {
        let ln_w = require_1d_f32(weights, &[&format!("{prefix}.norm.weight")], d)?;
        let ln_b = require_1d_f32(weights, &[&format!("{prefix}.norm.bias")], d)?;
        let last = &hidden[(tokens.len() - 1) * d..tokens.len() * d];
        let mut normed = vec![0.0_f32; d];
        layernorm(&mut normed, last, Some(&ln_w), Some(&ln_b), dims.norm_eps)?;
        project_lm_logits(prefix, weights, &emb_view, &normed, dims.vocab_size, ctx)?;
    }
    Ok(())
}

fn project_lm_logits(
    prefix: &str,
    weights: &dyn ModelWeights,
    emb_view: &TensorView<'_>,
    normed_hidden: &[f32],
    vocab_size: usize,
    ctx: &mut ExecutionContext<'_>,
) -> Result<(), K3Error> {
    if ctx.logits().len() < vocab_size {
        return Err(bounds_err(
            "logits",
            vocab_size,
            ctx.logits().len(),
            format!(
                "logits buffer len {} < vocab_size ({vocab_size})",
                ctx.logits().len()
            ),
        ));
    }
    let head_name = format!("{prefix}.lm_head.weight");
    let untied = match resolve_optional_tensor(weights, &[&head_name])? {
        Some(_) => Some(require_2d_matvec(
            weights,
            &[&head_name],
            vocab_size,
            normed_hidden.len(),
        )?),
        None => None,
    };
    let proj = untied.as_ref().unwrap_or(emb_view);
    let bias = require_optional_1d_f32(weights, &[&format!("{prefix}.lm_head.bias")], vocab_size)?;
    let dst = &mut ctx.logits_mut()[..vocab_size];
    matmul_any(dst, proj, normed_hidden, 1)?;
    if let Some(b) = bias.as_deref() {
        axpy_f32(dst, b, 1.0);
    }
    validate_finite_slice(&format!("{prefix}.logits"), dst)
}

#[expect(
    clippy::too_many_lines,
    reason = "runs prefill and frame-by-frame autoregressive RVQ codec generation with KV cache reuse"
)]
pub(crate) fn generate_autoregressive_rvq(
    cfg: &CodecDecodeConfig<'_>,
    weights: &dyn ModelWeights,
    prompt_tokens: &[u32],
    num_frames: usize,
    cond_prefix: Option<&[f32]>,
) -> Result<Vec<u32>, K3Error> {
    let p = cfg.prefix;
    validate_token_ids(p, prompt_tokens, cfg.vocab_size)?;
    if num_frames == 0 {
        return Err(bounds_err(
            &format!("{p}.num_frames"),
            1,
            0,
            format!("{p} requires num_frames >= 1"),
        ));
    }
    let prefix_len = usize::from(cond_prefix.is_some());
    let total_steps = prefix_len
        .checked_add(prompt_tokens.len())
        .and_then(|v| v.checked_add(num_frames))
        .ok_or(K3Error::ContextLengthExceeded {
            requested_tokens: usize::MAX,
            max_context_tokens: cfg.max_seq_len,
        })?;
    if total_steps > cfg.max_seq_len {
        return Err(K3Error::ContextLengthExceeded {
            requested_tokens: total_steps,
            max_context_tokens: cfg.max_seq_len,
        });
    }

    let d = cfg.hidden_dim;
    let (tok_emb, _) = require_embedding_table(
        weights,
        &[&format!("{p}.tok_emb.weight")],
        cfg.vocab_size,
        d,
    )?;
    let ln_w = require_1d_f32(weights, &[&format!("{p}.norm.weight")], d)?;
    let ln_b = require_1d_f32(weights, &[&format!("{p}.norm.bias")], d)?;

    let init_len = prefix_len + prompt_tokens.len();
    let mut hidden = vec![0.0_f32; checked_mul(p, init_len, d)?];
    if let Some(cond) = cond_prefix {
        hidden[..d].copy_from_slice(cond);
    }
    for (i, &tok) in prompt_tokens.iter().enumerate() {
        let row = prefix_len + i;
        dequantize_row_f32(&tok_emb, tok as usize, &mut hidden[row * d..(row + 1) * d])?;
    }

    let geom = KvGeometry::new(
        cfg.n_layers,
        cfg.n_heads,
        d / cfg.n_heads,
        total_steps,
        None,
    )?;
    let mut kv_buf = vec![0.0_f32; geom.required_f32_len()?];
    let mut kv_view = KvCacheView::new(&mut kv_buf, geom)?;
    for layer in 0..cfg.n_layers {
        run_causal_transformer_layer(
            p,
            weights,
            layer,
            d,
            cfg.n_heads,
            cfg.ffn_dim,
            cfg.norm_eps,
            0,
            init_len,
            &mut kv_view,
            &mut hidden,
        )?;
    }

    let mut pos = init_len;
    let mut last_hidden = hidden[(init_len - 1) * d..init_len * d].to_vec();
    let mut normed = vec![0.0_f32; d];
    let mut codes = vec![0_u32; checked_mul(p, cfg.num_codebooks, num_frames)?];
    let mut logits = vec![0.0_f32; cfg.codebook_size];
    let mut rvq_row = vec![0.0_f32; d];
    let mut next_input = vec![0.0_f32; d];

    for frame in 0..num_frames {
        layernorm(
            &mut normed,
            &last_hidden,
            Some(&ln_w),
            Some(&ln_b),
            cfg.norm_eps,
        )?;
        next_input.fill(0.0);
        for c in 0..cfg.num_codebooks {
            let head_w = require_2d_matvec(
                weights,
                &[&format!("{p}.codec_head.{c}.weight")],
                cfg.codebook_size,
                d,
            )?;
            let head_b = require_optional_1d_f32(
                weights,
                &[&format!("{p}.codec_head.{c}.bias")],
                cfg.codebook_size,
            )?;
            matvec_any(&mut logits, &head_w, &normed)?;
            if let Some(bias) = head_b.as_deref() {
                axpy_f32(&mut logits, bias, 1.0);
            }
            let code = argmax_u32(&format!("{p}.codec_logits"), &logits)?;
            codes[c * num_frames + frame] = code;

            let (rvq_emb, _) = require_embedding_table(
                weights,
                &[&format!("{p}.rvq.{c}.weight")],
                cfg.codebook_size,
                d,
            )?;
            dequantize_row_f32(&rvq_emb, code as usize, &mut rvq_row)?;
            axpy_f32(&mut next_input, &rvq_row, 1.0);
        }

        if frame + 1 < num_frames {
            last_hidden.copy_from_slice(&next_input);
            for layer in 0..cfg.n_layers {
                run_causal_transformer_layer(
                    p,
                    weights,
                    layer,
                    d,
                    cfg.n_heads,
                    cfg.ffn_dim,
                    cfg.norm_eps,
                    pos,
                    1,
                    &mut kv_view,
                    &mut last_hidden,
                )?;
            }
            pos += 1;
        }
    }
    Ok(codes)
}

#[expect(
    clippy::too_many_arguments,
    reason = "decodes flattened [num_codebooks, num_frames] RVQ grids to bounded mono PCM waveforms"
)]
pub(crate) fn decode_rvq_to_waveform(
    prefix: &str,
    weights: &dyn ModelWeights,
    codes: &[u32],
    num_codebooks: usize,
    codebook_size: usize,
    num_frames: usize,
    hidden_dim: usize,
    upsample_factor: usize,
) -> Result<Vec<f32>, K3Error> {
    if num_frames == 0 {
        return Err(bounds_err(
            &format!("{prefix}.rvq_codes"),
            1,
            0,
            format!("{prefix} vocoder requires num_frames >= 1"),
        ));
    }
    let expected_codes = checked_mul(&format!("{prefix}.rvq_codes"), num_codebooks, num_frames)?;
    if codes.len() != expected_codes {
        return Err(bounds_err(
            &format!("{prefix}.rvq_codes"),
            expected_codes,
            codes.len(),
            format!(
                "rvq_codes len {} != num_codebooks({num_codebooks}) * num_frames({num_frames})",
                codes.len()
            ),
        ));
    }
    for (idx, &code) in codes.iter().enumerate() {
        if usize::try_from(code).unwrap_or(usize::MAX) >= codebook_size {
            return Err(bounds_err(
                &format!("{prefix}.rvq_codes"),
                codebook_size,
                code as usize,
                format!(
                    "codec token {code} at flat index {idx} exceeds codebook_size={codebook_size}"
                ),
            ));
        }
    }

    let mut latent = vec![0.0_f32; checked_mul(prefix, num_frames, hidden_dim)?];
    let mut row_buf = vec![0.0_f32; hidden_dim];
    for c in 0..num_codebooks {
        let (rvq_emb, _) = require_embedding_table(
            weights,
            &[&format!("{prefix}.rvq.{c}.weight")],
            codebook_size,
            hidden_dim,
        )?;
        for f in 0..num_frames {
            let code = codes[c * num_frames + f] as usize;
            dequantize_row_f32(&rvq_emb, code, &mut row_buf)?;
            axpy_f32(
                &mut latent[f * hidden_dim..(f + 1) * hidden_dim],
                &row_buf,
                1.0,
            );
        }
    }

    let proj_w = require_2d_matvec(
        weights,
        &[&format!("{prefix}.vocoder.proj.weight")],
        upsample_factor,
        hidden_dim,
    )?;
    let proj_b = require_optional_1d_f32(
        weights,
        &[&format!("{prefix}.vocoder.proj.bias")],
        upsample_factor,
    )?;

    let out_len = checked_mul(&format!("{prefix}.waveform"), num_frames, upsample_factor)?;
    let mut waveform = vec![0.0_f32; out_len];
    matmul_any(&mut waveform, &proj_w, &latent, num_frames)?;
    add_bias_seq(
        &mut waveform,
        proj_b.as_deref(),
        num_frames,
        upsample_factor,
    );
    for sample in &mut waveform {
        *sample = sample.tanh();
    }
    validate_finite_slice(&format!("{prefix}.waveform"), &waveform)?;
    Ok(waveform)
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::gguf::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::{AudioWaveformBuffer, GgufFile, QuantType, SafeTensorsFile, TensorView};

    struct TestTensor {
        name: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    pub(crate) struct TestWeights {
        entries: Vec<TestTensor>,
    }

    impl TestWeights {
        pub(crate) fn new() -> Self {
            Self {
                entries: Vec::new(),
            }
        }

        pub(crate) fn push_f32(
            &mut self,
            name: impl Into<String>,
            shape: Vec<usize>,
            vals: &[f32],
        ) {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.entries.push(TestTensor {
                name: name.into(),
                shape,
                bytes,
            });
        }

        pub(crate) fn remove(&mut self, name: &str) {
            self.entries.retain(|e| e.name != name);
        }
    }

    impl ModelWeights for TestWeights {
        fn tensor(&self, name: &str) -> Result<TensorView<'_>, K3Error> {
            let entry = self
                .entries
                .iter()
                .find(|e| e.name == name)
                .ok_or_else(|| K3Error::TensorBoundsError {
                    tensor_name: name.to_owned(),
                    offset: 0,
                    byte_len: 0,
                    buffer_len: 0,
                    reason: format!("missing tensor '{name}'"),
                })?;
            TensorView::from_bytes(&entry.name, QuantType::F32, &entry.shape, 0, &entry.bytes)
        }

        fn contains_tensor(&self, name: &str) -> bool {
            self.entries.iter().any(|e| e.name == name)
        }

        fn tensor_count(&self) -> usize {
            self.entries.len()
        }

        fn total_weight_bytes(&self) -> usize {
            self.entries.iter().map(|e| e.bytes.len()).sum()
        }
    }

    fn det(len: usize, seed: usize, scale: f32) -> Vec<f32> {
        (0..len)
            .map(|i| {
                #[expect(clippy::cast_precision_loss, reason = "small test index")]
                let x = (((i * 11 + seed * 7 + 3) % 19) as f32 - 9.0) * scale;
                x
            })
            .collect()
    }

    fn push_causal_blocks(
        w: &mut TestWeights,
        prefix: &str,
        n_layers: usize,
        d: usize,
        ffn: usize,
    ) {
        let ones = vec![1.0_f32; d];
        let zeros = vec![0.0_f32; d];
        for l in 0..n_layers {
            let s = 10 + l * 13;
            w.push_f32(format!("{prefix}.blocks.{l}.ln1.weight"), vec![d], &ones);
            w.push_f32(format!("{prefix}.blocks.{l}.ln1.bias"), vec![d], &zeros);
            for (idx, p) in ["q", "k", "v", "o"].iter().enumerate() {
                w.push_f32(
                    format!("{prefix}.blocks.{l}.{p}.weight"),
                    vec![d, d],
                    &det(d * d, s + idx, 0.05),
                );
            }
            w.push_f32(format!("{prefix}.blocks.{l}.ln2.weight"), vec![d], &ones);
            w.push_f32(format!("{prefix}.blocks.{l}.ln2.bias"), vec![d], &zeros);
            w.push_f32(
                format!("{prefix}.blocks.{l}.fc1.weight"),
                vec![ffn, d],
                &det(ffn * d, s + 5, 0.04),
            );
            w.push_f32(
                format!("{prefix}.blocks.{l}.fc2.weight"),
                vec![d, ffn],
                &det(d * ffn, s + 6, 0.04),
            );
        }
    }

    #[derive(Clone, Copy)]
    struct TestCodecDims {
        vocab: usize,
        d: usize,
        n_layers: usize,
        ffn: usize,
        n_cb: usize,
        cb_size: usize,
        upsample: usize,
    }

    fn build_codec_weights(prefix: &str, dims: TestCodecDims) -> TestWeights {
        let mut w = TestWeights::new();
        w.push_f32(
            format!("{prefix}.tok_emb.weight"),
            vec![dims.vocab, dims.d],
            &det(dims.vocab * dims.d, 1, 0.08),
        );
        w.push_f32(
            format!("{prefix}.norm.weight"),
            vec![dims.d],
            &vec![1.0_f32; dims.d],
        );
        w.push_f32(
            format!("{prefix}.norm.bias"),
            vec![dims.d],
            &vec![0.0_f32; dims.d],
        );
        push_causal_blocks(&mut w, prefix, dims.n_layers, dims.d, dims.ffn);
        for c in 0..dims.n_cb {
            w.push_f32(
                format!("{prefix}.codec_head.{c}.weight"),
                vec![dims.cb_size, dims.d],
                &det(dims.cb_size * dims.d, 40 + c, 0.09),
            );
            w.push_f32(
                format!("{prefix}.rvq.{c}.weight"),
                vec![dims.cb_size, dims.d],
                &det(dims.cb_size * dims.d, 60 + c, 0.07),
            );
        }
        w.push_f32(
            format!("{prefix}.vocoder.proj.weight"),
            vec![dims.upsample, dims.d],
            &det(dims.upsample * dims.d, 90, 0.1),
        );
        w.push_f32(
            format!("{prefix}.vocoder.proj.bias"),
            vec![dims.upsample],
            &det(dims.upsample, 91, 0.02),
        );
        w
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Qwen3-TTS GGUF/SafeTensors hydration, synthesis, ArchRecipe stepping, and fail-closed errors"
    )]
    #[test]
    fn qwen3tts_gguf_safetensors_and_synthesis() {
        let kvs = [
            ("qwen3tts.vocab_size", GgufValue::Uint32(12)),
            ("qwen3tts.embedding_length", GgufValue::Uint32(8)),
            ("qwen3tts.attention.head_count", GgufValue::Uint32(2)),
            ("qwen3tts.block_count", GgufValue::Uint32(1)),
            ("qwen3tts.feed_forward_length", GgufValue::Uint32(16)),
            ("qwen3tts.context_length", GgufValue::Uint32(16)),
            ("qwen3tts.codec.num_codebooks", GgufValue::Uint32(2)),
            ("qwen3tts.codec.codebook_size", GgufValue::Uint32(6)),
            ("qwen3tts.audio.sample_rate", GgufValue::Uint32(24_000)),
            ("qwen3tts.vocoder.upsample_factor", GgufValue::Uint32(4)),
            ("qwen3tts.speaker_dim", GgufValue::Uint32(4)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "qwen3tts",
            32,
            &kvs,
            &[("qwen3tts.norm.weight", QuantType::F32, &[8])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let recipe = Qwen3TtsRecipe::from_gguf(&gguf).expect("hydrate qwen3tts gguf");
        assert_eq!(recipe.architecture_id(), "qwen3tts");
        assert!(recipe.requires_kv_cache());
        assert_eq!(recipe.num_codebooks, 2);
        assert_eq!(recipe.sample_rate_hz, 24_000);

        let st_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "qwen3tts"),
                ("vocab_size", "12"),
                ("hidden_size", "8"),
                ("num_attention_heads", "2"),
                ("num_hidden_layers", "1"),
                ("intermediate_size", "16"),
                ("max_position_embeddings", "16"),
                ("num_codebooks", "2"),
                ("codebook_size", "6"),
                ("sample_rate", "24000"),
                ("upsample_factor", "4"),
                ("speaker_dim", "4"),
            ],
            &[("qwen3tts.norm.weight", QuantType::F32, &[8], &[0_u8; 32])],
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
        let st_recipe = Qwen3TtsRecipe::from_safetensors(&st).expect("hydrate qwen3tts st");
        assert_eq!(st_recipe.hidden_dim, 8);
        assert_eq!(st_recipe.upsample_factor, 4);

        let mut weights = build_codec_weights(
            "qwen3tts",
            TestCodecDims {
                vocab: 12,
                d: 8,
                n_layers: 1,
                ffn: 16,
                n_cb: 2,
                cb_size: 6,
                upsample: 4,
            },
        );
        weights.push_f32(
            "qwen3tts.speaker_proj.weight",
            vec![8, 4],
            &det(32, 7, 0.08),
        );
        recipe
            .validate_model(gguf.metadata(), &weights)
            .expect("validate model");

        let spk = [0.2_f32, -0.3, 0.4, 0.1];
        let out = recipe
            .synthesize(&weights, &[1, 3], 3, Some(&spk))
            .expect("synthesize");
        assert_eq!(out.sample_rate_hz, 24_000);
        assert_eq!(out.codec_tokens.len(), 2 * 3);
        assert_eq!(out.waveform.len(), 3 * 4);
        assert!(out.waveform.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        // Deterministic ArchRecipe prefill + decode
        let geom = recipe.kv_geometry(8).expect("kv geom");
        let mut kv = vec![0.0_f32; geom.required_f32_len().expect("kv len")];
        let mut logits = vec![0.0_f32; 12];
        let mut ctx = ExecutionContext::new(&[1, 3], 8, &mut logits, &mut kv)
            .expect("ctx")
            .with_kv_geometry(geom)
            .expect("geom");
        recipe.prefill_step(&mut ctx, &weights).expect("prefill");
        assert_eq!(ctx.position(), 2);
        ctx.prepare_decode(4).expect("prep decode");
        recipe.decode_step(&mut ctx, &weights).expect("decode");
        assert_eq!(ctx.position(), 3);
        assert!(ctx.logits().iter().all(|v| v.is_finite()));

        // Negative / fail-closed checks
        assert!(
            recipe
                .synthesize(&weights, &[1], 1, Some(&[f32::NAN, 0.0, 0.0, 0.0]))
                .is_err()
        );
        assert!(recipe.decode_vocoder(&weights, &[99, 0], 1).is_err());
        let mut bad = recipe.clone();
        bad.num_codebooks = 0;
        assert!(bad.validate_config().is_err());
        let mut bad_sr = recipe.clone();
        bad_sr.sample_rate_hz = 12_345;
        assert!(bad_sr.validate_config().is_err());
        weights.remove("qwen3tts.rvq.1.weight");
        assert!(recipe.validate_model(gguf.metadata(), &weights).is_err());
    }

    #[test]
    fn zonos3_conditioning_hydration_and_synthesis() {
        let kvs = [
            ("zonos3.vocab_size", GgufValue::Uint32(10)),
            ("zonos3.embedding_length", GgufValue::Uint32(8)),
            ("zonos3.attention.head_count", GgufValue::Uint32(2)),
            ("zonos3.block_count", GgufValue::Uint32(1)),
            ("zonos3.feed_forward_length", GgufValue::Uint32(16)),
            ("zonos3.context_length", GgufValue::Uint32(16)),
            ("zonos3.codec.num_codebooks", GgufValue::Uint32(2)),
            ("zonos3.codec.codebook_size", GgufValue::Uint32(5)),
            ("zonos3.audio.sample_rate", GgufValue::Uint32(44_100)),
            ("zonos3.vocoder.upsample_factor", GgufValue::Uint32(4)),
            ("zonos3.speaker_dim", GgufValue::Uint32(4)),
            ("zonos3.emotion_dim", GgufValue::Uint32(2)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "zonos3",
            32,
            &kvs,
            &[("zonos3.norm.weight", QuantType::F32, &[8])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse zonos3 gguf");
        let recipe = Zonos3Recipe::from_gguf(&gguf).expect("hydrate zonos3");
        assert_eq!(recipe.architecture_id(), "zonos3");
        assert_eq!(recipe.sample_rate_hz, 44_100);
        assert_eq!(recipe.conditioning_input_dim().expect("cond dim"), 8);

        let st_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "zonos3"),
                ("vocab_size", "10"),
                ("hidden_size", "8"),
                ("num_attention_heads", "2"),
                ("num_hidden_layers", "1"),
                ("intermediate_size", "16"),
                ("max_position_embeddings", "16"),
                ("num_codebooks", "2"),
                ("codebook_size", "5"),
                ("sample_rate", "44100"),
                ("upsample_factor", "4"),
                ("speaker_dim", "4"),
                ("emotion_dim", "2"),
            ],
            &[("zonos3.norm.weight", QuantType::F32, &[8], &[0_u8; 32])],
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
        assert_eq!(
            Zonos3Recipe::from_safetensors(&st)
                .expect("hydrate st")
                .emotion_dim,
            2
        );

        let mut weights = build_codec_weights(
            "zonos3",
            TestCodecDims {
                vocab: 10,
                d: 8,
                n_layers: 1,
                ffn: 16,
                n_cb: 2,
                cb_size: 5,
                upsample: 4,
            },
        );
        weights.push_f32("zonos3.cond.weight", vec![8, 8], &det(64, 15, 0.06));
        weights.push_f32("zonos3.cond.bias", vec![8], &det(8, 16, 0.02));
        recipe
            .validate_model(gguf.metadata(), &weights)
            .expect("validate zonos3");

        let cond = Zonos3Conditioning {
            speaker_embed: Some(vec![0.1, -0.2, 0.3, 0.4]),
            speaking_rate: 12.0,
            pitch_std: 18.0,
            emotion_weights: vec![0.7, 0.3],
        };
        let res = recipe
            .synthesize(&weights, &[0, 2], 2, &cond)
            .expect("zonos3 synth");
        assert_eq!(res.waveform.len(), 8);
        assert!(res.waveform.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        // Fail-closed invalid conditioning
        let bad_rate = Zonos3Conditioning {
            speaking_rate: -1.0,
            ..cond.clone()
        };
        assert!(recipe.synthesize(&weights, &[0], 1, &bad_rate).is_err());
        let bad_emo = Zonos3Conditioning {
            emotion_weights: vec![-0.1, 0.5],
            ..cond
        };
        assert!(recipe.synthesize(&weights, &[0], 1, &bad_emo).is_err());
    }

    #[test]
    fn tiny_voca_hydration_vocoder_and_zero_kv_execution() {
        let kvs = [
            ("tiny-voca.vocab_size", GgufValue::Uint32(8)),
            ("tiny-voca.embedding_length", GgufValue::Uint32(4)),
            ("tiny-voca.codec.num_codebooks", GgufValue::Uint32(1)),
            ("tiny-voca.codec.codebook_size", GgufValue::Uint32(6)),
            ("tiny-voca.audio.sample_rate", GgufValue::Uint32(22_050)),
            ("tiny-voca.vocoder.upsample_factor", GgufValue::Uint32(3)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "tiny-voca",
            32,
            &kvs,
            &[("tiny-voca.norm.weight", QuantType::F32, &[4])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse tiny-voca gguf");
        let recipe = TinyVocaRecipe::from_gguf(&gguf).expect("hydrate tiny-voca");
        assert_eq!(recipe.architecture_id(), "tiny-voca");
        assert!(!recipe.requires_kv_cache());

        let st_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "tiny_voca"),
                ("vocab_size", "8"),
                ("hidden_size", "4"),
                ("num_codebooks", "1"),
                ("codebook_size", "6"),
                ("sample_rate", "22050"),
                ("upsample_factor", "3"),
            ],
            &[("tiny-voca.norm.weight", QuantType::F32, &[4], &[0_u8; 16])],
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
        assert_eq!(
            TinyVocaRecipe::from_safetensors(&st)
                .expect("hydrate st")
                .upsample_factor,
            3
        );

        let mut weights = TestWeights::new();
        weights.push_f32("tiny-voca.tok_emb.weight", vec![8, 4], &det(32, 2, 0.1));
        weights.push_f32("tiny-voca.acoustic.weight", vec![4, 4], &det(16, 3, 0.1));
        weights.push_f32("tiny-voca.norm.weight", vec![4], &[1.0; 4]);
        weights.push_f32("tiny-voca.norm.bias", vec![4], &[0.0; 4]);
        weights.push_f32(
            "tiny-voca.codec_head.0.weight",
            vec![6, 4],
            &det(24, 4, 0.1),
        );
        weights.push_f32("tiny-voca.rvq.0.weight", vec![6, 4], &det(24, 5, 0.1));
        weights.push_f32(
            "tiny-voca.vocoder.proj.weight",
            vec![3, 4],
            &det(12, 6, 0.15),
        );
        recipe
            .validate_model(gguf.metadata(), &weights)
            .expect("validate tiny-voca");

        let mut wave_buf = vec![0.0_f32; 6];
        let wave_slot =
            AudioWaveformBuffer::from_mut_slice(22_050, 1, &mut wave_buf).expect("wave");
        let mut logits = vec![0.0_f32; 8];
        let mut kv = [];
        let mut ctx = ExecutionContext::new(&[1, 2], 4, &mut logits, &mut kv)
            .expect("ctx")
            .with_audio_waveform(wave_slot);
        recipe.prefill_step(&mut ctx, &weights).expect("prefill");
        assert!(ctx.logits().iter().all(|v| v.is_finite()));
        assert!(recipe.decode_step(&mut ctx, &weights).is_err());
        assert!(wave_buf.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        let wrong_arch = create_synthetic_gguf_v3_with_kvs(
            "llama",
            32,
            &[],
            &[("blk.0.norm.weight", QuantType::F32, &[4])],
        );
        let wrong_gguf = GgufFile::parse(&wrong_arch).expect("parse wrong");
        assert!(TinyVocaRecipe::from_gguf(&wrong_gguf).is_err());
    }
}
