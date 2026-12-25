//! Full-duplex neural voice, Mimi RVQ temporal-depth streaming, ASR v2, and omni recipes:
//! - [`PocketTtsRecipe`] (`"pockettts"`): Kyutai Pocket-TTS codec synthesis recipe.
//! - [`MoshiRecipe`] (`"moshi"`): Kyutai Moshi inner-monologue + 8-codebook Mimi RVQ
//!   temporal-depth transformer.
//! - [`CohereAsrV2Recipe`] (`"cohere_asr_v2"`): Cohere ASR v2 encoder-decoder recipe.
//! - [`ClefRecipe`] (`"clef"` / `"clef_omni"`): audio/omni multimodal recipe.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, K3Error, KvCacheView, KvGeometry, ModelMetadata,
    ModelWeights, QuantType, SafeTensorsFile,
};

use crate::audio_dsp::{extract_mel_filters_from_weights, pcm_to_log_mel_with_filters};
use crate::ops::{
    axpy_f32, bidirectional_attention, bounds_err, causal_attention_prefill, checked_mul,
    conv1d_k3_gelu, cross_attention, dequantize_row_f32, gelu_inplace, is_supported_quant,
    layernorm, matmul_any, matvec_any, validate_finite_slice,
};
use crate::tts_codecs::{
    CausalDims, CodecDecodeConfig, CodecSynthesisResult, apply_layernorm_seq, argmax_u32,
    decode_rvq_to_waveform, generate_autoregressive_rvq, nonzero_or, parse_gguf_f32,
    parse_gguf_u32, parse_gguf_usize, parse_st_f32, parse_st_u32, parse_st_usize, resolve_heads,
    run_causal_recipe_step, run_causal_transformer_layer, safetensors_arch, validate_arch_id,
    validate_causal_blocks, validate_codec_dims, validate_codec_model_weights,
    validate_metadata_quants, validate_token_ids, validate_transformer_dims,
    validate_tts_sample_rate,
};
use crate::weights::{
    require_1d_f32, require_2d_matvec, require_3d_conv1d_f32, require_embedding_table,
    require_optional_1d_f32, resolve_optional_tensor,
};

/// Default Mimi RVQ codebook count for Kyutai Moshi checkpoints.
pub const MOSHI_DEFAULT_CODEBOOKS: usize = 8;

/// Kyutai `Pocket-TTS` autoregressive Mimi RVQ codec synthesis recipe (`"pockettts"`).
#[derive(Debug, Clone, PartialEq)]
pub struct PocketTtsRecipe {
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
    /// Number of Mimi RVQ codebook levels (default `8`).
    pub num_codebooks: usize,
    /// Vocabulary size per codebook level.
    pub codebook_size: usize,
    /// Output PCM sample rate in Hertz (default `24_000`).
    pub sample_rate_hz: u32,
    /// Output PCM samples synthesized per codec frame.
    pub upsample_factor: usize,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

impl Default for PocketTtsRecipe {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            hidden_dim: 512,
            n_heads: 8,
            n_layers: 6,
            ffn_dim: 2048,
            max_seq_len: 2048,
            num_codebooks: MOSHI_DEFAULT_CODEBOOKS,
            codebook_size: 2048,
            sample_rate_hz: 24_000,
            upsample_factor: 1920,
            norm_eps: 1e-5,
        }
    }
}

impl PocketTtsRecipe {
    /// Validates structural dimensions, RVQ codebook bounds, sample rate, and epsilon.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        validate_transformer_dims(
            "pockettts",
            self.vocab_size,
            self.hidden_dim,
            self.n_heads,
            self.n_layers,
            self.ffn_dim,
            self.max_seq_len,
            self.norm_eps,
        )?;
        validate_codec_dims(
            "pockettts",
            self.num_codebooks,
            self.codebook_size,
            self.sample_rate_hz,
            self.upsample_factor,
        )
    }

    /// Hydrates a [`PocketTtsRecipe`] from parsed [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid dims.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        validate_arch_id(metadata.architecture(), "pockettts")?;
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

    /// Hydrates a [`PocketTtsRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(v) = parse_gguf_usize(gguf, &["pockettts.vocab_size"]) {
            recipe.vocab_size = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["pockettts.embedding_length"]) {
            recipe.hidden_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["pockettts.attention.head_count"]) {
            recipe.n_heads = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["pockettts.block_count"]) {
            recipe.n_layers = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["pockettts.feed_forward_length"]) {
            recipe.ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["pockettts.context_length"]) {
            recipe.max_seq_len = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["pockettts.codec.num_codebooks", "pockettts.num_codebooks"],
        ) {
            recipe.num_codebooks = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["pockettts.codec.codebook_size", "pockettts.codebook_size"],
        ) {
            recipe.codebook_size = v;
        }
        if let Some(v) = parse_gguf_u32(
            gguf,
            &["pockettts.audio.sample_rate", "pockettts.sample_rate"],
        ) {
            recipe.sample_rate_hz = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &[
                "pockettts.vocoder.upsample_factor",
                "pockettts.upsample_factor",
            ],
        ) {
            recipe.upsample_factor = v;
        }
        if let Some(v) = parse_gguf_f32(
            gguf,
            &[
                "pockettts.attention.layer_norm_epsilon",
                "pockettts.layer_norm_eps",
            ],
        ) {
            recipe.norm_eps = v;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`PocketTtsRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = safetensors_arch(st);
        validate_arch_id(&arch, "pockettts")?;
        let def = Self::default();
        let recipe = Self {
            vocab_size: parse_st_usize(st, &["vocab_size", "pockettts.vocab_size"])
                .unwrap_or(def.vocab_size),
            hidden_dim: parse_st_usize(st, &["hidden_size", "pockettts.hidden_dim"])
                .unwrap_or(def.hidden_dim),
            n_heads: parse_st_usize(st, &["num_attention_heads", "pockettts.n_heads"])
                .unwrap_or(def.n_heads),
            n_layers: parse_st_usize(st, &["num_hidden_layers", "pockettts.n_layers"])
                .unwrap_or(def.n_layers),
            ffn_dim: parse_st_usize(st, &["intermediate_size", "pockettts.ffn_dim"])
                .unwrap_or(def.ffn_dim),
            max_seq_len: parse_st_usize(st, &["max_position_embeddings", "pockettts.max_seq_len"])
                .unwrap_or(def.max_seq_len),
            num_codebooks: parse_st_usize(st, &["num_codebooks", "pockettts.num_codebooks"])
                .unwrap_or(def.num_codebooks),
            codebook_size: parse_st_usize(st, &["codebook_size", "pockettts.codebook_size"])
                .unwrap_or(def.codebook_size),
            sample_rate_hz: parse_st_u32(st, &["sample_rate", "pockettts.sample_rate"])
                .unwrap_or(def.sample_rate_hz),
            upsample_factor: parse_st_usize(st, &["upsample_factor", "pockettts.upsample_factor"])
                .unwrap_or(def.upsample_factor),
            norm_eps: parse_st_f32(st, &["layer_norm_eps", "pockettts.norm_eps"])
                .unwrap_or(def.norm_eps),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Generates a `[num_codebooks, num_frames]` Mimi RVQ token grid from `prompt_tokens`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config/tokens, context overflow, or missing weights.
    pub fn generate_codec_tokens(
        &self,
        weights: &dyn ModelWeights,
        prompt_tokens: &[u32],
        num_frames: usize,
    ) -> Result<Vec<u32>, K3Error> {
        self.validate_config()?;
        let cfg = CodecDecodeConfig {
            prefix: "pockettts",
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
        generate_autoregressive_rvq(&cfg, weights, prompt_tokens, num_frames, None)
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
            "pockettts",
            weights,
            rvq_codes,
            self.num_codebooks,
            self.codebook_size,
            num_frames,
            self.hidden_dim,
            self.upsample_factor,
        )
    }

    /// Runs end-to-end prompt-to-RVQ generation and vocoder PCM synthesis.
    ///
    /// # Errors
    /// Returns [`K3Error`] on any validation, weight, or numeric failure.
    pub fn synthesize(
        &self,
        weights: &dyn ModelWeights,
        prompt_tokens: &[u32],
        num_frames: usize,
    ) -> Result<CodecSynthesisResult, K3Error> {
        let codec_tokens = self.generate_codec_tokens(weights, prompt_tokens, num_frames)?;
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
    /// Returns [`K3Error`] on invalid config or zero/overflowing `n_ctx`.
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

impl ArchRecipe for PocketTtsRecipe {
    fn architecture_id(&self) -> &'static str {
        "pockettts"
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
        validate_metadata_quants("pockettts", metadata, weights)?;
        if weights.tensor_count() > 0 {
            let cfg = CodecDecodeConfig {
                prefix: "pockettts",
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
            "pockettts",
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
                architecture: "pockettts".to_owned(),
                reason: "decode_step called without a staged decode_token".to_owned(),
            })?;
        run_causal_recipe_step(
            "pockettts",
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

/// Persistent streaming temporal KV state for [`MoshiRecipe`].
#[derive(Debug, Clone, PartialEq)]
pub struct MoshiStreamState {
    temporal_kv: Vec<f32>,
    max_frames: usize,
    position: usize,
}

impl MoshiStreamState {
    /// Allocates a zero-initialized temporal KV buffer bounded to `max_frames`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if `recipe` is invalid or `max_frames` is zero or exceeds `max_seq_len`.
    pub fn new(recipe: &MoshiRecipe, max_frames: usize) -> Result<Self, K3Error> {
        recipe.validate_config()?;
        if max_frames == 0 || max_frames > recipe.max_seq_len {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: max_frames,
                max_context_tokens: recipe.max_seq_len,
            });
        }
        let geom = recipe.temporal_kv_geometry(max_frames)?;
        Ok(Self {
            temporal_kv: vec![0.0_f32; geom.required_f32_len()?],
            max_frames,
            position: 0,
        })
    }

    /// Resets cached temporal keys/values and cursor position for a new conversation turn.
    pub fn reset(&mut self) {
        self.temporal_kv.fill(0.0);
        self.position = 0;
    }

    /// Returns the number of temporal frames already committed to the KV cache.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// Returns the maximum frame capacity allocated in this streaming state.
    #[must_use]
    pub const fn max_frames(&self) -> usize {
        self.max_frames
    }
}

/// Single full-duplex frame output emitted by [`MoshiRecipe::step_frame`].
#[derive(Debug, Clone, PartialEq)]
pub struct MoshiFrameOutput {
    /// Emitted inner-monologue text token ID.
    pub text_token: u32,
    /// Inner-monologue text logits (`text_vocab_size`).
    pub text_logits: Vec<f32>,
    /// Emitted Mimi RVQ audio codebook tokens (`num_codebooks`).
    pub audio_codes: Vec<u32>,
    /// Per-codebook logits emitted by the depth transformer (`[num_codebooks][codebook_size]`).
    pub codebook_logits: Vec<Vec<f32>>,
}

/// Kyutai Moshi full-duplex inner-monologue + Mimi RVQ temporal-depth Transformer recipe (`"moshi"`).
#[derive(Debug, Clone, PartialEq)]
pub struct MoshiRecipe {
    /// Inner-monologue text vocabulary size.
    pub text_vocab_size: usize,
    /// Temporal Transformer hidden width.
    pub hidden_dim: usize,
    /// Temporal Transformer attention head count.
    pub n_heads: usize,
    /// Number of temporal Transformer layers.
    pub n_layers: usize,
    /// Temporal Transformer FFN width.
    pub ffn_dim: usize,
    /// Depth Transformer hidden width.
    pub depth_hidden_dim: usize,
    /// Depth Transformer attention head count.
    pub depth_n_heads: usize,
    /// Number of depth Transformer layers.
    pub depth_n_layers: usize,
    /// Depth Transformer FFN width.
    pub depth_ffn_dim: usize,
    /// Maximum temporal frame context length.
    pub max_seq_len: usize,
    /// Number of Mimi RVQ audio codebooks decoded per temporal frame (default `8`).
    pub num_codebooks: usize,
    /// Vocabulary size per Mimi RVQ codebook level.
    pub codebook_size: usize,
    /// Output PCM sample rate in Hertz (default `24_000`).
    pub sample_rate_hz: u32,
    /// Output PCM samples per codec frame.
    pub upsample_factor: usize,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

impl Default for MoshiRecipe {
    fn default() -> Self {
        Self {
            text_vocab_size: 32_000,
            hidden_dim: 1024,
            n_heads: 16,
            n_layers: 32,
            ffn_dim: 4096,
            depth_hidden_dim: 512,
            depth_n_heads: 8,
            depth_n_layers: 6,
            depth_ffn_dim: 2048,
            max_seq_len: 3000,
            num_codebooks: MOSHI_DEFAULT_CODEBOOKS,
            codebook_size: 2048,
            sample_rate_hz: 24_000,
            upsample_factor: 1920,
            norm_eps: 1e-5,
        }
    }
}

impl MoshiRecipe {
    /// Validates temporal, depth, codebook, sample rate, and epsilon invariants.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        validate_transformer_dims(
            "moshi",
            self.text_vocab_size,
            self.hidden_dim,
            self.n_heads,
            self.n_layers,
            self.ffn_dim,
            self.max_seq_len,
            self.norm_eps,
        )?;
        validate_transformer_dims(
            "moshi.depth",
            self.codebook_size,
            self.depth_hidden_dim,
            self.depth_n_heads,
            self.depth_n_layers,
            self.depth_ffn_dim,
            self.num_codebooks.saturating_add(1),
            self.norm_eps,
        )?;
        validate_codec_dims(
            "moshi",
            self.num_codebooks,
            self.codebook_size,
            self.sample_rate_hz,
            self.upsample_factor,
        )
    }

    /// Hydrates a [`MoshiRecipe`] from parsed [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid dims.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        validate_arch_id(metadata.architecture(), "moshi")?;
        let def = Self::default();
        let hidden_dim = nonzero_or(metadata.embedding_dim(), def.hidden_dim);
        let n_heads = resolve_heads(metadata.head_count(), hidden_dim, def.n_heads);
        let recipe = Self {
            text_vocab_size: metadata
                .vocab_size()
                .filter(|&v| v > 0)
                .unwrap_or(def.text_vocab_size),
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

    /// Hydrates a [`MoshiRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.vocab_size", "moshi.text_vocab_size"]) {
            recipe.text_vocab_size = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.embedding_length"]) {
            recipe.hidden_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.attention.head_count"]) {
            recipe.n_heads = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.block_count"]) {
            recipe.n_layers = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.feed_forward_length"]) {
            recipe.ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.depth.embedding_length"]) {
            recipe.depth_hidden_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.depth.attention.head_count"]) {
            recipe.depth_n_heads = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.depth.block_count"]) {
            recipe.depth_n_layers = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.depth.feed_forward_length"]) {
            recipe.depth_ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["moshi.context_length"]) {
            recipe.max_seq_len = v;
        }
        if let Some(v) =
            parse_gguf_usize(gguf, &["moshi.codec.num_codebooks", "moshi.num_codebooks"])
        {
            recipe.num_codebooks = v;
        }
        if let Some(v) =
            parse_gguf_usize(gguf, &["moshi.codec.codebook_size", "moshi.codebook_size"])
        {
            recipe.codebook_size = v;
        }
        if let Some(v) = parse_gguf_u32(gguf, &["moshi.audio.sample_rate", "moshi.sample_rate"]) {
            recipe.sample_rate_hz = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["moshi.vocoder.upsample_factor", "moshi.upsample_factor"],
        ) {
            recipe.upsample_factor = v;
        }
        if let Some(v) = parse_gguf_f32(
            gguf,
            &["moshi.attention.layer_norm_epsilon", "moshi.layer_norm_eps"],
        ) {
            recipe.norm_eps = v;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`MoshiRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = safetensors_arch(st);
        validate_arch_id(&arch, "moshi")?;
        let def = Self::default();
        let recipe = Self {
            text_vocab_size: parse_st_usize(st, &["text_vocab_size", "vocab_size"])
                .unwrap_or(def.text_vocab_size),
            hidden_dim: parse_st_usize(st, &["hidden_size", "moshi.hidden_dim"])
                .unwrap_or(def.hidden_dim),
            n_heads: parse_st_usize(st, &["num_attention_heads", "moshi.n_heads"])
                .unwrap_or(def.n_heads),
            n_layers: parse_st_usize(st, &["num_hidden_layers", "moshi.n_layers"])
                .unwrap_or(def.n_layers),
            ffn_dim: parse_st_usize(st, &["intermediate_size", "moshi.ffn_dim"])
                .unwrap_or(def.ffn_dim),
            depth_hidden_dim: parse_st_usize(st, &["depth_hidden_dim", "moshi.depth_hidden_dim"])
                .unwrap_or(def.depth_hidden_dim),
            depth_n_heads: parse_st_usize(st, &["depth_n_heads", "moshi.depth_n_heads"])
                .unwrap_or(def.depth_n_heads),
            depth_n_layers: parse_st_usize(st, &["depth_n_layers", "moshi.depth_n_layers"])
                .unwrap_or(def.depth_n_layers),
            depth_ffn_dim: parse_st_usize(st, &["depth_ffn_dim", "moshi.depth_ffn_dim"])
                .unwrap_or(def.depth_ffn_dim),
            max_seq_len: parse_st_usize(st, &["max_position_embeddings", "moshi.max_seq_len"])
                .unwrap_or(def.max_seq_len),
            num_codebooks: parse_st_usize(st, &["num_codebooks", "moshi.num_codebooks"])
                .unwrap_or(def.num_codebooks),
            codebook_size: parse_st_usize(st, &["codebook_size", "moshi.codebook_size"])
                .unwrap_or(def.codebook_size),
            sample_rate_hz: parse_st_u32(st, &["sample_rate", "moshi.sample_rate"])
                .unwrap_or(def.sample_rate_hz),
            upsample_factor: parse_st_usize(st, &["upsample_factor", "moshi.upsample_factor"])
                .unwrap_or(def.upsample_factor),
            norm_eps: parse_st_f32(st, &["layer_norm_eps", "moshi.norm_eps"])
                .unwrap_or(def.norm_eps),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Constructs the temporal causal KV cache [`KvGeometry`] for `max_frames`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config or zero/overflowing `max_frames`.
    pub fn temporal_kv_geometry(&self, max_frames: usize) -> Result<KvGeometry, K3Error> {
        self.validate_config()?;
        KvGeometry::new(
            self.n_layers,
            self.n_heads,
            self.hidden_dim / self.n_heads,
            max_frames,
            None,
        )
    }

    /// Constructs the per-frame depth Transformer causal KV cache [`KvGeometry`].
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config.
    pub fn depth_kv_geometry(&self) -> Result<KvGeometry, K3Error> {
        self.validate_config()?;
        KvGeometry::new(
            self.depth_n_layers,
            self.depth_n_heads,
            self.depth_hidden_dim / self.depth_n_heads,
            self.num_codebooks + 1,
            None,
        )
    }

    /// Executes one full-duplex temporal step followed by autoregressive depth decoding across
    /// all `self.num_codebooks` Mimi RVQ levels.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config/state, out-of-range tokens, context exhaustion, or
    /// missing/invalid weights.
    pub fn step_frame(
        &self,
        weights: &dyn ModelWeights,
        state: &mut MoshiStreamState,
        text_token: u32,
        user_codes: &[u32],
        prev_agent_codes: &[u32],
    ) -> Result<MoshiFrameOutput, K3Error> {
        self.validate_config()?;
        validate_token_ids("moshi.text_token", &[text_token], self.text_vocab_size)?;
        self.validate_frame_codes("moshi.user_codes", user_codes)?;
        self.validate_frame_codes("moshi.prev_agent_codes", prev_agent_codes)?;
        if state.position >= state.max_frames || state.position >= self.max_seq_len {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: state.position.saturating_add(1),
                max_context_tokens: state.max_frames.min(self.max_seq_len),
            });
        }
        let geom = self.temporal_kv_geometry(state.max_frames)?;
        if state.temporal_kv.len() < geom.required_f32_len()? {
            return Err(bounds_err(
                "moshi.temporal_kv",
                geom.required_f32_len()?,
                state.temporal_kv.len(),
                "temporal_kv buffer shorter than required geometry".to_owned(),
            ));
        }

        let d = self.hidden_dim;
        let (text_emb, _) =
            require_embedding_table(weights, &["moshi.text_emb.weight"], self.text_vocab_size, d)?;
        let mut hidden = vec![0.0_f32; d];
        dequantize_row_f32(&text_emb, text_token as usize, &mut hidden)?;
        let mut emb_row = vec![0.0_f32; d];
        for c in 0..self.num_codebooks {
            let (u_emb, _) = require_embedding_table(
                weights,
                &[&format!("moshi.user_rvq.{c}.weight")],
                self.codebook_size,
                d,
            )?;
            dequantize_row_f32(&u_emb, user_codes[c] as usize, &mut emb_row)?;
            axpy_f32(&mut hidden, &emb_row, 1.0);

            let (a_emb, _) = require_embedding_table(
                weights,
                &[&format!("moshi.agent_rvq.{c}.weight")],
                self.codebook_size,
                d,
            )?;
            dequantize_row_f32(&a_emb, prev_agent_codes[c] as usize, &mut emb_row)?;
            axpy_f32(&mut hidden, &emb_row, 1.0);
        }

        let mut kv_view = KvCacheView::new(&mut state.temporal_kv, geom)?;
        for layer in 0..self.n_layers {
            run_causal_transformer_layer(
                "moshi",
                weights,
                layer,
                d,
                self.n_heads,
                self.ffn_dim,
                self.norm_eps,
                state.position,
                1,
                &mut kv_view,
                &mut hidden,
            )?;
        }

        let ln_w = require_1d_f32(weights, &["moshi.norm.weight"], d)?;
        let ln_b = require_1d_f32(weights, &["moshi.norm.bias"], d)?;
        let mut temporal_norm = vec![0.0_f32; d];
        layernorm(
            &mut temporal_norm,
            &hidden,
            Some(&ln_w),
            Some(&ln_b),
            self.norm_eps,
        )?;

        let text_head_w = require_2d_matvec(
            weights,
            &["moshi.text_head.weight"],
            self.text_vocab_size,
            d,
        )?;
        let text_head_b =
            require_optional_1d_f32(weights, &["moshi.text_head.bias"], self.text_vocab_size)?;
        let mut text_logits = vec![0.0_f32; self.text_vocab_size];
        matvec_any(&mut text_logits, &text_head_w, &temporal_norm)?;
        if let Some(bias) = text_head_b.as_deref() {
            axpy_f32(&mut text_logits, bias, 1.0);
        }
        let emitted_text = argmax_u32("moshi.text_logits", &text_logits)?;

        let (audio_codes, codebook_logits) = self.run_depth_transformer(weights, &temporal_norm)?;
        state.position += 1;

        Ok(MoshiFrameOutput {
            text_token: emitted_text,
            text_logits,
            audio_codes,
            codebook_logits,
        })
    }

    /// Synthesizes mono PCM samples from a `[num_codebooks, num_frames]` Mimi RVQ token grid.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid codes, mismatched grid size, or missing vocoder weights.
    pub fn decode_mimi_rvq(
        &self,
        weights: &dyn ModelWeights,
        audio_codes: &[u32],
        num_frames: usize,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        decode_rvq_to_waveform(
            "moshi",
            weights,
            audio_codes,
            self.num_codebooks,
            self.codebook_size,
            num_frames,
            self.hidden_dim,
            self.upsample_factor,
        )
    }

    fn validate_frame_codes(&self, name: &str, codes: &[u32]) -> Result<(), K3Error> {
        if codes.len() != self.num_codebooks {
            return Err(bounds_err(
                name,
                self.num_codebooks,
                codes.len(),
                format!(
                    "{name} len {} != num_codebooks ({})",
                    codes.len(),
                    self.num_codebooks
                ),
            ));
        }
        for (c, &code) in codes.iter().enumerate() {
            if usize::try_from(code).unwrap_or(usize::MAX) >= self.codebook_size {
                return Err(bounds_err(
                    name,
                    self.codebook_size,
                    code as usize,
                    format!(
                        "{name}[{c}]={code} exceeds codebook_size={}",
                        self.codebook_size
                    ),
                ));
            }
        }
        Ok(())
    }

    fn run_depth_transformer(
        &self,
        weights: &dyn ModelWeights,
        temporal_norm: &[f32],
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), K3Error> {
        let dd = self.depth_hidden_dim;
        let in_proj_w = require_2d_matvec(
            weights,
            &["moshi.depth.in_proj.weight"],
            dd,
            self.hidden_dim,
        )?;
        let in_proj_b = require_optional_1d_f32(weights, &["moshi.depth.in_proj.bias"], dd)?;
        let mut depth_cond = vec![0.0_f32; dd];
        matvec_any(&mut depth_cond, &in_proj_w, temporal_norm)?;
        if let Some(bias) = in_proj_b.as_deref() {
            axpy_f32(&mut depth_cond, bias, 1.0);
        }

        let d_ln_w = require_1d_f32(weights, &["moshi.depth.norm.weight"], dd)?;
        let d_ln_b = require_1d_f32(weights, &["moshi.depth.norm.bias"], dd)?;
        let depth_geom = self.depth_kv_geometry()?;
        let mut depth_kv = vec![0.0_f32; depth_geom.required_f32_len()?];
        let mut depth_kv_view = KvCacheView::new(&mut depth_kv, depth_geom)?;

        let mut step_h = depth_cond.clone();
        let mut normed = vec![0.0_f32; dd];
        let mut emb_row = vec![0.0_f32; dd];
        let mut audio_codes = Vec::with_capacity(self.num_codebooks);
        let mut all_logits = Vec::with_capacity(self.num_codebooks);

        for c in 0..self.num_codebooks {
            for layer in 0..self.depth_n_layers {
                run_causal_transformer_layer(
                    "moshi.depth",
                    weights,
                    layer,
                    dd,
                    self.depth_n_heads,
                    self.depth_ffn_dim,
                    self.norm_eps,
                    c,
                    1,
                    &mut depth_kv_view,
                    &mut step_h,
                )?;
            }
            layernorm(
                &mut normed,
                &step_h,
                Some(&d_ln_w),
                Some(&d_ln_b),
                self.norm_eps,
            )?;
            let head_w = require_2d_matvec(
                weights,
                &[&format!("moshi.depth.head.{c}.weight")],
                self.codebook_size,
                dd,
            )?;
            let head_b = require_optional_1d_f32(
                weights,
                &[&format!("moshi.depth.head.{c}.bias")],
                self.codebook_size,
            )?;
            let mut logits = vec![0.0_f32; self.codebook_size];
            matvec_any(&mut logits, &head_w, &normed)?;
            if let Some(bias) = head_b.as_deref() {
                axpy_f32(&mut logits, bias, 1.0);
            }
            let code = argmax_u32(&format!("moshi.depth.logits.{c}"), &logits)?;
            audio_codes.push(code);
            all_logits.push(logits);

            if c + 1 < self.num_codebooks {
                let (d_emb, _) = require_embedding_table(
                    weights,
                    &[&format!("moshi.depth.emb.{c}.weight")],
                    self.codebook_size,
                    dd,
                )?;
                dequantize_row_f32(&d_emb, code as usize, &mut emb_row)?;
                step_h.copy_from_slice(&depth_cond);
                axpy_f32(&mut step_h, &emb_row, 1.0);
            }
        }
        Ok((audio_codes, all_logits))
    }

    fn run_temporal_context_step(
        &self,
        weights: &dyn ModelWeights,
        ctx: &mut ExecutionContext<'_>,
        tokens: &[u32],
    ) -> Result<(), K3Error> {
        validate_token_ids("moshi", tokens, self.text_vocab_size)?;
        let start_pos = ctx.position();
        let end_pos =
            start_pos
                .checked_add(tokens.len())
                .ok_or(K3Error::ContextLengthExceeded {
                    requested_tokens: usize::MAX,
                    max_context_tokens: self.max_seq_len,
                })?;
        if end_pos > self.max_seq_len || end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: self.max_seq_len.min(ctx.n_ctx()),
            });
        }
        let d = self.hidden_dim;
        let (text_emb, _) =
            require_embedding_table(weights, &["moshi.text_emb.weight"], self.text_vocab_size, d)?;
        let mut hidden = vec![0.0_f32; checked_mul("moshi", tokens.len(), d)?];
        for (i, &tok) in tokens.iter().enumerate() {
            dequantize_row_f32(&text_emb, tok as usize, &mut hidden[i * d..(i + 1) * d])?;
        }
        let geom = self.temporal_kv_geometry(ctx.n_ctx())?;
        {
            let mut kv_view = KvCacheView::new(ctx.kv_cache_mut(), geom)?;
            for layer in 0..self.n_layers {
                run_causal_transformer_layer(
                    "moshi",
                    weights,
                    layer,
                    d,
                    self.n_heads,
                    self.ffn_dim,
                    self.norm_eps,
                    start_pos,
                    tokens.len(),
                    &mut kv_view,
                    &mut hidden,
                )?;
            }
        }
        ctx.advance_position(tokens.len())?;

        let ln_w = require_1d_f32(weights, &["moshi.norm.weight"], d)?;
        let ln_b = require_1d_f32(weights, &["moshi.norm.bias"], d)?;
        let last = &hidden[(tokens.len() - 1) * d..tokens.len() * d];
        let mut temporal_norm = vec![0.0_f32; d];
        layernorm(
            &mut temporal_norm,
            last,
            Some(&ln_w),
            Some(&ln_b),
            self.norm_eps,
        )?;
        if ctx.compute_logits() {
            if ctx.logits().len() < self.text_vocab_size {
                return Err(bounds_err(
                    "logits",
                    self.text_vocab_size,
                    ctx.logits().len(),
                    "logits buffer shorter than text_vocab_size".to_owned(),
                ));
            }
            let head_w = require_2d_matvec(
                weights,
                &["moshi.text_head.weight"],
                self.text_vocab_size,
                d,
            )?;
            let head_b =
                require_optional_1d_f32(weights, &["moshi.text_head.bias"], self.text_vocab_size)?;
            let dst = &mut ctx.logits_mut()[..self.text_vocab_size];
            matvec_any(dst, &head_w, &temporal_norm)?;
            if let Some(bias) = head_b.as_deref() {
                axpy_f32(dst, bias, 1.0);
            }
            validate_finite_slice("moshi.text_logits", dst)?;
        }
        if let Some(rvq_slot) = ctx.rvq_codebook_mut() {
            let expected_cb = u32::try_from(self.num_codebooks).unwrap_or(u32::MAX);
            if rvq_slot.codebook_count() != expected_cb {
                return Err(bounds_err(
                    "moshi.rvq_codebook",
                    self.num_codebooks,
                    rvq_slot.codebook_count() as usize,
                    "attached RvqCodebookSlot codebook_count mismatch".to_owned(),
                ));
            }
            let (codes, _) = self.run_depth_transformer(weights, &temporal_norm)?;
            for (c, &code) in codes.iter().enumerate() {
                let c_u32 = u32::try_from(c).unwrap_or(u32::MAX);
                rvq_slot.set(c_u32, 0, code)?;
            }
        }
        Ok(())
    }
}

impl ArchRecipe for MoshiRecipe {
    fn architecture_id(&self) -> &'static str {
        "moshi"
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
        validate_metadata_quants("moshi", metadata, weights)?;
        if weights.tensor_count() > 0 {
            let d = self.hidden_dim;
            let dd = self.depth_hidden_dim;
            let _ = require_embedding_table(
                weights,
                &["moshi.text_emb.weight"],
                self.text_vocab_size,
                d,
            )?;
            let _ = require_1d_f32(weights, &["moshi.norm.weight"], d)?;
            let _ = require_1d_f32(weights, &["moshi.norm.bias"], d)?;
            let _ = require_2d_matvec(
                weights,
                &["moshi.text_head.weight"],
                self.text_vocab_size,
                d,
            )?;
            validate_causal_blocks("moshi", weights, self.n_layers, d, self.ffn_dim)?;
            let _ = require_2d_matvec(weights, &["moshi.depth.in_proj.weight"], dd, d)?;
            let _ = require_1d_f32(weights, &["moshi.depth.norm.weight"], dd)?;
            let _ = require_1d_f32(weights, &["moshi.depth.norm.bias"], dd)?;
            validate_causal_blocks(
                "moshi.depth",
                weights,
                self.depth_n_layers,
                dd,
                self.depth_ffn_dim,
            )?;
            for c in 0..self.num_codebooks {
                let _ = require_embedding_table(
                    weights,
                    &[&format!("moshi.user_rvq.{c}.weight")],
                    self.codebook_size,
                    d,
                )?;
                let _ = require_embedding_table(
                    weights,
                    &[&format!("moshi.agent_rvq.{c}.weight")],
                    self.codebook_size,
                    d,
                )?;
                let _ = require_2d_matvec(
                    weights,
                    &[&format!("moshi.depth.head.{c}.weight")],
                    self.codebook_size,
                    dd,
                )?;
                if c + 1 < self.num_codebooks {
                    let _ = require_embedding_table(
                        weights,
                        &[&format!("moshi.depth.emb.{c}.weight")],
                        self.codebook_size,
                        dd,
                    )?;
                }
            }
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
        self.run_temporal_context_step(weights, ctx, &tokens)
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
                architecture: "moshi".to_owned(),
                reason: "decode_step called without a staged decode_token".to_owned(),
            })?;
        self.run_temporal_context_step(weights, ctx, &[token])
    }
}

/// Cohere ASR v2 encoder-decoder speech recognition recipe (`"cohere_asr_v2"`).
#[derive(Debug, Clone, PartialEq)]
pub struct CohereAsrV2Recipe {
    /// Input Mel frequency bin count (default `80`).
    pub n_mels: usize,
    /// Maximum audio encoder sequence length after stride-2 `Conv1d` stem.
    pub n_audio_ctx: usize,
    /// Audio encoder hidden dimension.
    pub n_audio_state: usize,
    /// Audio encoder attention head count.
    pub n_audio_head: usize,
    /// Audio encoder block count.
    pub n_audio_layer: usize,
    /// Audio encoder FFN width.
    pub audio_ffn_dim: usize,
    /// Maximum text decoder context length.
    pub n_text_ctx: usize,
    /// Text decoder hidden dimension.
    pub n_text_state: usize,
    /// Text decoder attention head count.
    pub n_text_head: usize,
    /// Text decoder block count.
    pub n_text_layer: usize,
    /// Text decoder FFN width.
    pub text_ffn_dim: usize,
    /// Decoder vocabulary size.
    pub n_vocab: usize,
    /// Expected input PCM sample rate in Hertz (default `16_000`).
    pub sample_rate_hz: u32,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

impl Default for CohereAsrV2Recipe {
    fn default() -> Self {
        Self {
            n_mels: 80,
            n_audio_ctx: 1500,
            n_audio_state: 512,
            n_audio_head: 8,
            n_audio_layer: 6,
            audio_ffn_dim: 2048,
            n_text_ctx: 448,
            n_text_state: 512,
            n_text_head: 8,
            n_text_layer: 6,
            text_ffn_dim: 2048,
            n_vocab: 32_000,
            sample_rate_hz: 16_000,
            norm_eps: 1e-5,
        }
    }
}

impl CohereAsrV2Recipe {
    /// Validates encoder, decoder, sample rate, and epsilon invariants.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        if self.n_mels == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "cohere_asr_v2".to_owned(),
                reason: "n_mels must be non-zero".to_owned(),
            });
        }
        validate_transformer_dims(
            "cohere_asr_v2.encoder",
            self.n_vocab,
            self.n_audio_state,
            self.n_audio_head,
            self.n_audio_layer,
            self.audio_ffn_dim,
            self.n_audio_ctx,
            self.norm_eps,
        )?;
        validate_transformer_dims(
            "cohere_asr_v2.decoder",
            self.n_vocab,
            self.n_text_state,
            self.n_text_head,
            self.n_text_layer,
            self.text_ffn_dim,
            self.n_text_ctx,
            self.norm_eps,
        )?;
        validate_tts_sample_rate("cohere_asr_v2", self.sample_rate_hz)
    }

    /// Hydrates a [`CohereAsrV2Recipe`] from parsed [`ModelMetadata`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid dims.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        validate_arch_id(metadata.architecture(), "cohere_asr_v2")?;
        let def = Self::default();
        let d_enc = nonzero_or(metadata.embedding_dim(), def.n_audio_state);
        let h_enc = resolve_heads(metadata.head_count(), d_enc, def.n_audio_head);
        let recipe = Self {
            n_audio_state: d_enc,
            n_audio_head: h_enc,
            n_audio_layer: nonzero_or(metadata.layer_count(), def.n_audio_layer),
            audio_ffn_dim: metadata
                .feed_forward_length()
                .filter(|&v| v > 0)
                .unwrap_or(def.audio_ffn_dim),
            n_text_state: d_enc,
            n_text_head: h_enc,
            n_text_layer: nonzero_or(metadata.layer_count(), def.n_text_layer),
            text_ffn_dim: metadata
                .feed_forward_length()
                .filter(|&v| v > 0)
                .unwrap_or(def.text_ffn_dim),
            n_vocab: metadata
                .vocab_size()
                .filter(|&v| v > 0)
                .unwrap_or(def.n_vocab),
            norm_eps: metadata
                .rms_norm_eps()
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(def.norm_eps),
            ..def
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`CohereAsrV2Recipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.n_mels"]) {
            recipe.n_mels = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.encoder.context_length"]) {
            recipe.n_audio_ctx = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.encoder.embedding_length"]) {
            recipe.n_audio_state = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.encoder.attention.head_count"]) {
            recipe.n_audio_head = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.encoder.block_count"]) {
            recipe.n_audio_layer = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.encoder.feed_forward_length"]) {
            recipe.audio_ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.decoder.context_length"]) {
            recipe.n_text_ctx = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.decoder.embedding_length"]) {
            recipe.n_text_state = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.decoder.attention.head_count"]) {
            recipe.n_text_head = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.decoder.block_count"]) {
            recipe.n_text_layer = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.decoder.feed_forward_length"]) {
            recipe.text_ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["cohere_asr_v2.vocab_size"]) {
            recipe.n_vocab = v;
        }
        if let Some(v) = parse_gguf_u32(gguf, &["cohere_asr_v2.audio.sample_rate"]) {
            recipe.sample_rate_hz = v;
        }
        if let Some(v) = parse_gguf_f32(gguf, &["cohere_asr_v2.layer_norm_eps"]) {
            recipe.norm_eps = v;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`CohereAsrV2Recipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = safetensors_arch(st);
        validate_arch_id(&arch, "cohere_asr_v2")?;
        let def = Self::default();
        let recipe = Self {
            n_mels: parse_st_usize(st, &["num_mel_bins", "n_mels"]).unwrap_or(def.n_mels),
            n_audio_ctx: parse_st_usize(st, &["max_source_positions", "n_audio_ctx"])
                .unwrap_or(def.n_audio_ctx),
            n_audio_state: parse_st_usize(st, &["encoder_hidden_size", "d_model", "n_audio_state"])
                .unwrap_or(def.n_audio_state),
            n_audio_head: parse_st_usize(st, &["encoder_attention_heads", "n_audio_head"])
                .unwrap_or(def.n_audio_head),
            n_audio_layer: parse_st_usize(st, &["encoder_layers", "n_audio_layer"])
                .unwrap_or(def.n_audio_layer),
            audio_ffn_dim: parse_st_usize(st, &["encoder_ffn_dim", "audio_ffn_dim"])
                .unwrap_or(def.audio_ffn_dim),
            n_text_ctx: parse_st_usize(st, &["max_target_positions", "n_text_ctx"])
                .unwrap_or(def.n_text_ctx),
            n_text_state: parse_st_usize(st, &["decoder_hidden_size", "d_model", "n_text_state"])
                .unwrap_or(def.n_text_state),
            n_text_head: parse_st_usize(st, &["decoder_attention_heads", "n_text_head"])
                .unwrap_or(def.n_text_head),
            n_text_layer: parse_st_usize(st, &["decoder_layers", "n_text_layer"])
                .unwrap_or(def.n_text_layer),
            text_ffn_dim: parse_st_usize(st, &["decoder_ffn_dim", "text_ffn_dim"])
                .unwrap_or(def.text_ffn_dim),
            n_vocab: parse_st_usize(st, &["vocab_size", "n_vocab"]).unwrap_or(def.n_vocab),
            sample_rate_hz: parse_st_u32(st, &["sample_rate"]).unwrap_or(def.sample_rate_hz),
            norm_eps: parse_st_f32(st, &["layer_norm_eps"]).unwrap_or(def.norm_eps),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Returns the stride-2 `Conv1d` encoder frame count `(n_frames - 1) / 2 + 1`.
    #[must_use]
    pub const fn encoder_output_len(n_frames: usize) -> Option<usize> {
        if n_frames == 0 {
            None
        } else {
            Some((n_frames - 1) / 2 + 1)
        }
    }

    /// Returns the required `f32` length for `cross_attn_kv` (`[n_text_layer, 2, enc_len, n_text_state]`).
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config, zero `n_frames`, or overflow.
    pub fn cross_attn_kv_len(&self, n_frames: usize) -> Result<usize, K3Error> {
        self.validate_config()?;
        let enc_len = Self::encoder_output_len(n_frames).ok_or_else(|| {
            bounds_err(
                "cohere_asr_v2.n_frames",
                1,
                0,
                "n_frames must be non-zero".to_owned(),
            )
        })?;
        checked_mul(
            "cohere_asr_v2.cross_attn_kv",
            self.n_text_layer,
            checked_mul(
                "cohere_asr_v2.cross_attn_kv",
                2 * enc_len,
                self.n_text_state,
            )?,
        )
    }

    /// Constructs the decoder self-attention [`KvGeometry`] for capacity `n_ctx`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config or zero/overflowing `n_ctx`.
    pub fn kv_geometry(&self, n_ctx: usize) -> Result<KvGeometry, K3Error> {
        self.validate_config()?;
        KvGeometry::new(
            self.n_text_layer,
            self.n_text_head,
            self.n_text_state / self.n_text_head,
            n_ctx,
            None,
        )
    }

    /// Reuses the crate's 16 kHz Slaney log-Mel frontend to compute `[n_mels, n_frames]` features.
    ///
    /// # Errors
    /// Returns [`K3Error`] if `sample_rate_hz != 16_000`, `n_mels` is not `80`/`128`, or PCM is empty/non-finite.
    pub fn pcm_to_log_mel(
        &self,
        pcm_16khz: &[f32],
        weights: Option<&dyn ModelWeights>,
    ) -> Result<(Vec<f32>, usize), K3Error> {
        self.validate_config()?;
        if self.sample_rate_hz != 16_000 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "cohere_asr_v2".to_owned(),
                reason: format!(
                    "pcm_to_log_mel requires 16000 Hz sample rate, got {}",
                    self.sample_rate_hz
                ),
            });
        }
        if pcm_16khz.is_empty() {
            return Err(bounds_err(
                "cohere_asr_v2.pcm",
                160,
                0,
                "PCM input must not be empty".to_owned(),
            ));
        }
        let n_frames = pcm_16khz.len().div_ceil(160);
        let enc_len = Self::encoder_output_len(n_frames).unwrap_or(0);
        if enc_len > self.n_audio_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: enc_len,
                max_context_tokens: self.n_audio_ctx,
            });
        }
        let filters = extract_mel_filters_from_weights(weights, self.n_mels)?;
        let mel = pcm_to_log_mel_with_filters(pcm_16khz, Some(&filters), self.n_mels, n_frames)?;
        Ok((mel, n_frames))
    }

    /// Runs the stride-2 `Conv1d` stem + bidirectional encoder blocks and populates `cross_attn_kv`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid dims, non-finite inputs, context overflow, or missing weights.
    pub fn encode_audio(
        &self,
        weights: &dyn ModelWeights,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        cross_attn_kv: &mut [f32],
    ) -> Result<(), K3Error> {
        let enc_len = self.validate_encode_inputs(mel, n_mels, n_frames, cross_attn_kv.len())?;
        let mut hidden = self.run_encoder_stem(weights, mel, n_frames, enc_len)?;
        for layer in 0..self.n_audio_layer {
            self.run_encoder_block(weights, layer, enc_len, &mut hidden)?;
        }
        let d_enc = self.n_audio_state;
        let ln_w = require_1d_f32(weights, &["cohere_asr_v2.enc.norm.weight"], d_enc)?;
        let ln_b = require_1d_f32(weights, &["cohere_asr_v2.enc.norm.bias"], d_enc)?;
        apply_layernorm_seq(&mut hidden, enc_len, d_enc, &ln_w, &ln_b, self.norm_eps)?;
        self.write_cross_kv(weights, &hidden, enc_len, cross_attn_kv)
    }

    fn validate_encode_inputs(
        &self,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        kv_len: usize,
    ) -> Result<usize, K3Error> {
        self.validate_config()?;
        if n_mels != self.n_mels || n_frames == 0 {
            return Err(bounds_err(
                "cohere_asr_v2.mel",
                self.n_mels,
                n_mels,
                format!("expected n_mels={} and n_frames > 0", self.n_mels),
            ));
        }
        let expected_mel = checked_mul("cohere_asr_v2.mel", n_mels, n_frames)?;
        if mel.len() != expected_mel {
            return Err(bounds_err(
                "cohere_asr_v2.mel",
                expected_mel,
                mel.len(),
                "mel buffer length mismatch".to_owned(),
            ));
        }
        validate_finite_slice("cohere_asr_v2.mel", mel)?;
        let enc_len = (n_frames - 1) / 2 + 1;
        if enc_len > self.n_audio_ctx {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: enc_len,
                max_context_tokens: self.n_audio_ctx,
            });
        }
        let expected_kv = self.cross_attn_kv_len(n_frames)?;
        if kv_len != expected_kv {
            return Err(bounds_err(
                "cohere_asr_v2.cross_attn_kv",
                expected_kv,
                kv_len,
                "cross_attn_kv length mismatch".to_owned(),
            ));
        }
        Ok(enc_len)
    }

    fn run_encoder_stem(
        &self,
        weights: &dyn ModelWeights,
        mel: &[f32],
        n_frames: usize,
        enc_len: usize,
    ) -> Result<Vec<f32>, K3Error> {
        let d_enc = self.n_audio_state;
        let conv1_w = require_3d_conv1d_f32(
            weights,
            &["cohere_asr_v2.enc.conv1.weight"],
            d_enc,
            self.n_mels,
        )?;
        let conv1_b = require_1d_f32(weights, &["cohere_asr_v2.enc.conv1.bias"], d_enc)?;
        let conv2_w =
            require_3d_conv1d_f32(weights, &["cohere_asr_v2.enc.conv2.weight"], d_enc, d_enc)?;
        let conv2_b = require_1d_f32(weights, &["cohere_asr_v2.enc.conv2.bias"], d_enc)?;

        let mut c1 = vec![0.0_f32; checked_mul("cohere_asr_v2.c1", d_enc, n_frames)?];
        conv1d_k3_gelu(
            &mut c1,
            mel,
            self.n_mels,
            n_frames,
            &conv1_w,
            &conv1_b,
            d_enc,
            1,
        )?;
        let mut c2 = vec![0.0_f32; checked_mul("cohere_asr_v2.c2", d_enc, enc_len)?];
        conv1d_k3_gelu(&mut c2, &c1, d_enc, n_frames, &conv2_w, &conv2_b, d_enc, 2)?;

        let (pos_emb, _) = require_embedding_table(
            weights,
            &["cohere_asr_v2.enc.pos_emb.weight"],
            enc_len,
            d_enc,
        )?;
        let mut hidden = vec![0.0_f32; c2.len()];
        let mut pos_row = vec![0.0_f32; d_enc];
        for t in 0..enc_len {
            dequantize_row_f32(&pos_emb, t, &mut pos_row)?;
            let row = &mut hidden[t * d_enc..(t + 1) * d_enc];
            for (d, slot) in row.iter_mut().enumerate() {
                *slot = c2[d * enc_len + t] + pos_row[d];
            }
        }
        Ok(hidden)
    }

    fn write_cross_kv(
        &self,
        weights: &dyn ModelWeights,
        hidden: &[f32],
        enc_len: usize,
        cross_attn_kv: &mut [f32],
    ) -> Result<(), K3Error> {
        let d_enc = self.n_audio_state;
        let d_dec = self.n_text_state;
        let plane = enc_len * d_dec;
        for layer in 0..self.n_text_layer {
            let kw = require_2d_matvec(
                weights,
                &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_k.weight")],
                d_dec,
                d_enc,
            )?;
            let vw = require_2d_matvec(
                weights,
                &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_v.weight")],
                d_dec,
                d_enc,
            )?;
            let layer_buf = &mut cross_attn_kv[layer * 2 * plane..(layer + 1) * 2 * plane];
            let (k_plane, v_plane) = layer_buf.split_at_mut(plane);
            matmul_any(k_plane, &kw, hidden, enc_len)?;
            matmul_any(v_plane, &vw, hidden, enc_len)?;
        }
        validate_finite_slice("cohere_asr_v2.cross_attn_kv", cross_attn_kv)
    }

    fn run_encoder_block(
        &self,
        weights: &dyn ModelWeights,
        layer: usize,
        enc_len: usize,
        hidden: &mut [f32],
    ) -> Result<(), K3Error> {
        let d = self.n_audio_state;
        let head_dim = d / self.n_audio_head;
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let ln1_w = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.ln1.weight")],
            d,
        )?;
        let ln1_b = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.ln1.bias")],
            d,
        )?;
        let mut norm = hidden.to_vec();
        apply_layernorm_seq(&mut norm, enc_len, d, &ln1_w, &ln1_b, self.norm_eps)?;

        let qw = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.q.weight")],
            d,
            d,
        )?;
        let kw = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.k.weight")],
            d,
            d,
        )?;
        let vw = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.v.weight")],
            d,
            d,
        )?;
        let ow = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.o.weight")],
            d,
            d,
        )?;
        let mut q = vec![0.0_f32; hidden.len()];
        let mut k = vec![0.0_f32; hidden.len()];
        let mut v = vec![0.0_f32; hidden.len()];
        let mut ctx_buf = vec![0.0_f32; hidden.len()];
        let mut out = vec![0.0_f32; hidden.len()];
        matmul_any(&mut q, &qw, &norm, enc_len)?;
        matmul_any(&mut k, &kw, &norm, enc_len)?;
        matmul_any(&mut v, &vw, &norm, enc_len)?;
        bidirectional_attention(
            &mut ctx_buf,
            &q,
            &k,
            &v,
            enc_len,
            self.n_audio_head,
            head_dim,
            scale,
        )?;
        matmul_any(&mut out, &ow, &ctx_buf, enc_len)?;
        axpy_f32(hidden, &out, 1.0);

        let ln2_w = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.ln2.weight")],
            d,
        )?;
        let ln2_b = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.ln2.bias")],
            d,
        )?;
        norm.copy_from_slice(hidden);
        apply_layernorm_seq(&mut norm, enc_len, d, &ln2_w, &ln2_b, self.norm_eps)?;

        let fc1_w = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.fc1.weight")],
            self.audio_ffn_dim,
            d,
        )?;
        let fc2_w = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.enc.blocks.{layer}.fc2.weight")],
            d,
            self.audio_ffn_dim,
        )?;
        let mut ffn = vec![0.0_f32; enc_len * self.audio_ffn_dim];
        matmul_any(&mut ffn, &fc1_w, &norm, enc_len)?;
        gelu_inplace(&mut ffn)?;
        matmul_any(&mut out, &fc2_w, &ffn, enc_len)?;
        axpy_f32(hidden, &out, 1.0);
        Ok(())
    }

    fn validate_decode_and_cross_kv(
        &self,
        ctx: &ExecutionContext<'_>,
        tokens: &[u32],
    ) -> Result<(usize, usize), K3Error> {
        validate_token_ids("cohere_asr_v2", tokens, self.n_vocab)?;
        let start_pos = ctx.position();
        let end_pos =
            start_pos
                .checked_add(tokens.len())
                .ok_or(K3Error::ContextLengthExceeded {
                    requested_tokens: usize::MAX,
                    max_context_tokens: self.n_text_ctx,
                })?;
        if end_pos > self.n_text_ctx || end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: self.n_text_ctx.min(ctx.n_ctx()),
            });
        }
        let d = self.n_text_state;
        let stride = checked_mul("cohere_asr_v2.cross_attn_kv", self.n_text_layer, 2 * d)?;
        let ckv = ctx
            .cross_attn_kv()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "cohere_asr_v2".to_owned(),
                reason: "decoder requires populated cross_attn_kv".to_owned(),
            })?;
        if ckv.is_empty() || ckv.len() % stride != 0 {
            return Err(bounds_err(
                "cohere_asr_v2.cross_attn_kv",
                stride,
                ckv.len(),
                "cross_attn_kv len must be a positive multiple of n_text_layer * 2 * n_text_state"
                    .to_owned(),
            ));
        }
        validate_finite_slice("cohere_asr_v2.cross_attn_kv", ckv)?;
        Ok((start_pos, ckv.len() / stride))
    }

    fn decode_tokens(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        tokens: &[u32],
    ) -> Result<(), K3Error> {
        let (start_pos, enc_len) = self.validate_decode_and_cross_kv(ctx, tokens)?;
        let d = self.n_text_state;
        let (tok_emb, _) = require_embedding_table(
            weights,
            &["cohere_asr_v2.dec.tok_emb.weight"],
            self.n_vocab,
            d,
        )?;
        let mut hidden = vec![0.0_f32; checked_mul("cohere_asr_v2.dec_hidden", tokens.len(), d)?];
        for (i, &tok) in tokens.iter().enumerate() {
            dequantize_row_f32(&tok_emb, tok as usize, &mut hidden[i * d..(i + 1) * d])?;
        }

        let geom = self.kv_geometry(ctx.n_ctx())?;
        let head_dim = d / self.n_text_head;
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        for layer in 0..self.n_text_layer {
            {
                let mut kv_view = KvCacheView::new(ctx.kv_cache_mut(), geom)?;
                self.run_decoder_self_and_write_kv(
                    weights,
                    layer,
                    start_pos,
                    tokens.len(),
                    &mut kv_view,
                    &mut hidden,
                )?;
            }
            let ckv = ctx
                .cross_attn_kv()
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "cohere_asr_v2".to_owned(),
                    reason: "decoder missing cross_attn_kv".to_owned(),
                })?;
            let plane = enc_len * d;
            let k_enc = &ckv[layer * 2 * plane..layer * 2 * plane + plane];
            let v_enc = &ckv[layer * 2 * plane + plane..(layer + 1) * 2 * plane];
            self.run_decoder_cross_and_mlp(
                weights,
                layer,
                tokens.len(),
                enc_len,
                head_dim,
                scale,
                k_enc,
                v_enc,
                &mut hidden,
            )?;
        }
        ctx.advance_position(tokens.len())?;

        if ctx.compute_logits() {
            if ctx.logits().len() < self.n_vocab {
                return Err(bounds_err(
                    "logits",
                    self.n_vocab,
                    ctx.logits().len(),
                    "logits buffer shorter than n_vocab".to_owned(),
                ));
            }
            let ln_w = require_1d_f32(weights, &["cohere_asr_v2.dec.norm.weight"], d)?;
            let ln_b = require_1d_f32(weights, &["cohere_asr_v2.dec.norm.bias"], d)?;
            let last = &hidden[(tokens.len() - 1) * d..tokens.len() * d];
            let mut normed = vec![0.0_f32; d];
            layernorm(&mut normed, last, Some(&ln_w), Some(&ln_b), self.norm_eps)?;
            let dst = &mut ctx.logits_mut()[..self.n_vocab];
            matmul_any(dst, &tok_emb, &normed, 1)?;
            validate_finite_slice("cohere_asr_v2.logits", dst)?;
        }
        Ok(())
    }

    fn run_decoder_self_and_write_kv(
        &self,
        weights: &dyn ModelWeights,
        layer: usize,
        start_pos: usize,
        seq_len: usize,
        kv_view: &mut KvCacheView<'_>,
        hidden: &mut [f32],
    ) -> Result<(), K3Error> {
        let d = self.n_text_state;
        let head_dim = d / self.n_text_head;
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let end_pos = start_pos + seq_len;

        let ln_w = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.ln1.weight")],
            d,
        )?;
        let ln_b = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.ln1.bias")],
            d,
        )?;
        let mut norm = hidden.to_vec();
        apply_layernorm_seq(&mut norm, seq_len, d, &ln_w, &ln_b, self.norm_eps)?;

        let qw = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.q.weight")],
            d,
            d,
        )?;
        let kw = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.k.weight")],
            d,
            d,
        )?;
        let vw = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.v.weight")],
            d,
            d,
        )?;
        let ow = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.o.weight")],
            d,
            d,
        )?;
        let mut q = vec![0.0_f32; hidden.len()];
        let mut k = vec![0.0_f32; hidden.len()];
        let mut v = vec![0.0_f32; hidden.len()];
        matmul_any(&mut q, &qw, &norm, seq_len)?;
        matmul_any(&mut k, &kw, &norm, seq_len)?;
        matmul_any(&mut v, &vw, &norm, seq_len)?;
        for m in 0..seq_len {
            let (k_slot, v_slot) = kv_view.write_pos_range(layer, start_pos + m)?;
            k_slot.copy_from_slice(&k[m * d..(m + 1) * d]);
            v_slot.copy_from_slice(&v[m * d..(m + 1) * d]);
        }
        let mut attn = vec![0.0_f32; hidden.len()];
        let mut scratch = vec![0.0_f32; end_pos];
        let (k_plane, v_plane) = kv_view.valid_kv_range(layer, end_pos)?;
        causal_attention_prefill(
            &mut attn,
            &q,
            k_plane,
            v_plane,
            seq_len,
            self.n_text_head,
            head_dim,
            start_pos,
            end_pos,
            scale,
            &mut scratch,
        )?;
        let mut out = vec![0.0_f32; hidden.len()];
        matmul_any(&mut out, &ow, &attn, seq_len)?;
        axpy_f32(hidden, &out, 1.0);
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "runs decoder cross-attention reusing cached encoder K/V and residual MLP"
    )]
    fn run_decoder_cross_and_mlp(
        &self,
        weights: &dyn ModelWeights,
        layer: usize,
        seq_len: usize,
        enc_len: usize,
        head_dim: usize,
        scale: f32,
        k_enc: &[f32],
        v_enc: &[f32],
        hidden: &mut [f32],
    ) -> Result<(), K3Error> {
        let d = self.n_text_state;
        let cln_w = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_ln.weight")],
            d,
        )?;
        let cln_b = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_ln.bias")],
            d,
        )?;
        let mut norm = hidden.to_vec();
        apply_layernorm_seq(&mut norm, seq_len, d, &cln_w, &cln_b, self.norm_eps)?;

        let cqw = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_q.weight")],
            d,
            d,
        )?;
        let cow = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_o.weight")],
            d,
            d,
        )?;
        let mut q = vec![0.0_f32; hidden.len()];
        let mut ctx_buf = vec![0.0_f32; hidden.len()];
        let mut out = vec![0.0_f32; hidden.len()];
        matmul_any(&mut q, &cqw, &norm, seq_len)?;
        cross_attention(
            &mut ctx_buf,
            &q,
            k_enc,
            v_enc,
            seq_len,
            enc_len,
            self.n_text_head,
            head_dim,
            scale,
        )?;
        matmul_any(&mut out, &cow, &ctx_buf, seq_len)?;
        axpy_f32(hidden, &out, 1.0);

        let mln_w = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.ln2.weight")],
            d,
        )?;
        let mln_b = require_1d_f32(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.ln2.bias")],
            d,
        )?;
        norm.copy_from_slice(hidden);
        apply_layernorm_seq(&mut norm, seq_len, d, &mln_w, &mln_b, self.norm_eps)?;

        let fc1_w = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.fc1.weight")],
            self.text_ffn_dim,
            d,
        )?;
        let fc2_w = require_2d_matvec(
            weights,
            &[&format!("cohere_asr_v2.dec.blocks.{layer}.fc2.weight")],
            d,
            self.text_ffn_dim,
        )?;
        let mut ffn = vec![0.0_f32; seq_len * self.text_ffn_dim];
        matmul_any(&mut ffn, &fc1_w, &norm, seq_len)?;
        gelu_inplace(&mut ffn)?;
        matmul_any(&mut out, &fc2_w, &ffn, seq_len)?;
        axpy_f32(hidden, &out, 1.0);
        Ok(())
    }
}

impl ArchRecipe for CohereAsrV2Recipe {
    fn architecture_id(&self) -> &'static str {
        "cohere_asr_v2"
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
        validate_metadata_quants("cohere_asr_v2", metadata, weights)?;
        if weights.tensor_count() > 0 {
            let d_enc = self.n_audio_state;
            let d_dec = self.n_text_state;
            let _ = require_3d_conv1d_f32(
                weights,
                &["cohere_asr_v2.enc.conv1.weight"],
                d_enc,
                self.n_mels,
            )?;
            let _ =
                require_3d_conv1d_f32(weights, &["cohere_asr_v2.enc.conv2.weight"], d_enc, d_enc)?;
            let _ = require_1d_f32(weights, &["cohere_asr_v2.enc.norm.weight"], d_enc)?;
            let _ = require_1d_f32(weights, &["cohere_asr_v2.enc.norm.bias"], d_enc)?;
            validate_causal_blocks(
                "cohere_asr_v2.enc",
                weights,
                self.n_audio_layer,
                d_enc,
                self.audio_ffn_dim,
            )?;
            let _ = require_embedding_table(
                weights,
                &["cohere_asr_v2.dec.tok_emb.weight"],
                self.n_vocab,
                d_dec,
            )?;
            let _ = require_1d_f32(weights, &["cohere_asr_v2.dec.norm.weight"], d_dec)?;
            let _ = require_1d_f32(weights, &["cohere_asr_v2.dec.norm.bias"], d_dec)?;
            validate_causal_blocks(
                "cohere_asr_v2.dec",
                weights,
                self.n_text_layer,
                d_dec,
                self.text_ffn_dim,
            )?;
            for layer in 0..self.n_text_layer {
                let _ = require_2d_matvec(
                    weights,
                    &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_q.weight")],
                    d_dec,
                    d_dec,
                )?;
                let _ = require_2d_matvec(
                    weights,
                    &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_k.weight")],
                    d_dec,
                    d_enc,
                )?;
                let _ = require_2d_matvec(
                    weights,
                    &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_v.weight")],
                    d_dec,
                    d_enc,
                )?;
                let _ = require_2d_matvec(
                    weights,
                    &[&format!("cohere_asr_v2.dec.blocks.{layer}.cross_o.weight")],
                    d_dec,
                    d_dec,
                )?;
            }
        }
        Ok(())
    }

    fn prefill_step(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        self.validate_config()?;
        if let Some(mel) = ctx.audio_mel() {
            let (n_mels, n_frames) =
                ctx.audio_dims()
                    .ok_or_else(|| K3Error::CapabilityMismatch {
                        architecture: "cohere_asr_v2".to_owned(),
                        reason: "audio_mel attached without valid audio_dims".to_owned(),
                    })?;
            let mel_owned = mel.to_vec();
            let ckv = ctx
                .cross_attn_kv_mut()
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "cohere_asr_v2".to_owned(),
                    reason: "audio_mel requires mutable cross_attn_kv".to_owned(),
                })?;
            self.encode_audio(weights, &mel_owned, n_mels, n_frames, ckv)?;
        }
        let tokens = ctx.prompt_tokens().to_vec();
        self.decode_tokens(ctx, weights, &tokens)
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
                architecture: "cohere_asr_v2".to_owned(),
                reason: "decode_step called without a staged decode_token".to_owned(),
            })?;
        self.decode_tokens(ctx, weights, &[token])
    }
}

/// Clef audio and omni-modal Transformer recipe (`"clef"` / `"clef_omni"`).
#[derive(Debug, Clone, PartialEq)]
pub struct ClefRecipe {
    /// When `true`, exposes `"clef_omni"` and enables optional CHW vision prefix conditioning.
    pub is_omni: bool,
    /// Input audio Mel bin count.
    pub n_mels: usize,
    /// Maximum audio Mel frame count accepted in prefill.
    pub max_audio_frames: usize,
    /// Transformer hidden dimension.
    pub hidden_dim: usize,
    /// Number of causal attention heads.
    pub n_heads: usize,
    /// Number of causal Transformer blocks.
    pub n_layers: usize,
    /// Intermediate FFN width.
    pub ffn_dim: usize,
    /// Text token vocabulary size.
    pub vocab_size: usize,
    /// Maximum combined sequence capacity (`audio + vision + text`).
    pub max_seq_len: usize,
    /// Supported audio sample rate in Hertz.
    pub sample_rate_hz: u32,
    /// Required CHW channel count for omni vision inputs (`Some` iff `is_omni`).
    pub vision_dim: Option<usize>,
    /// `LayerNorm` epsilon.
    pub norm_eps: f32,
}

impl Default for ClefRecipe {
    fn default() -> Self {
        Self::new()
    }
}

impl ClefRecipe {
    /// Creates an audio-only `clef` recipe (`architecture_id() == "clef"`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            is_omni: false,
            n_mels: 80,
            max_audio_frames: 1500,
            hidden_dim: 512,
            n_heads: 8,
            n_layers: 6,
            ffn_dim: 2048,
            vocab_size: 32_000,
            max_seq_len: 2048,
            sample_rate_hz: 16_000,
            vision_dim: None,
            norm_eps: 1e-5,
        }
    }

    /// Creates an omni-modal `clef_omni` recipe (`architecture_id() == "clef_omni"`).
    #[must_use]
    pub const fn new_omni() -> Self {
        Self {
            is_omni: true,
            vision_dim: Some(512),
            ..Self::new()
        }
    }

    /// Validates dimensions, omni vision configuration, sample rate, and epsilon.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] if any invariant fails.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        let arch = self.architecture_id();
        validate_transformer_dims(
            arch,
            self.vocab_size,
            self.hidden_dim,
            self.n_heads,
            self.n_layers,
            self.ffn_dim,
            self.max_seq_len,
            self.norm_eps,
        )?;
        if self.n_mels == 0 || self.max_audio_frames == 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "n_mels and max_audio_frames must be non-zero".to_owned(),
            });
        }
        if self.is_omni && self.vision_dim.is_none_or(|v| v == 0) {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "clef_omni requires vision_dim = Some(n) with n > 0".to_owned(),
            });
        }
        if !self.is_omni && self.vision_dim.is_some() {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch.to_owned(),
                reason: "audio-only clef recipe must have vision_dim = None".to_owned(),
            });
        }
        validate_tts_sample_rate(arch, self.sample_rate_hz)
    }

    /// Hydrates a [`ClefRecipe`] from parsed [`ModelMetadata`], auto-detecting `clef_omni`.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid dims.
    pub fn from_metadata(metadata: &ModelMetadata) -> Result<Self, K3Error> {
        let raw_arch = metadata.architecture().trim().to_ascii_lowercase();
        let is_omni =
            raw_arch == "clef_omni" || raw_arch == "clef-omni" || raw_arch.starts_with("clef_omni");
        if is_omni {
            validate_arch_id(metadata.architecture(), "clef_omni")?;
        } else {
            validate_arch_id(metadata.architecture(), "clef")?;
        }
        let def = if is_omni {
            Self::new_omni()
        } else {
            Self::new()
        };
        let hidden_dim = nonzero_or(metadata.embedding_dim(), def.hidden_dim);
        let n_heads = resolve_heads(metadata.head_count(), hidden_dim, def.n_heads);
        let recipe = Self {
            is_omni,
            hidden_dim,
            n_heads,
            n_layers: nonzero_or(metadata.layer_count(), def.n_layers),
            ffn_dim: metadata
                .feed_forward_length()
                .filter(|&v| v > 0)
                .unwrap_or(def.ffn_dim),
            vocab_size: metadata
                .vocab_size()
                .filter(|&v| v > 0)
                .unwrap_or(def.vocab_size),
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

    /// Hydrates a [`ClefRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let mut recipe = Self::from_metadata(gguf.metadata())?;
        if let Some(v) = parse_gguf_usize(gguf, &["clef.n_mels", "clef_omni.n_mels"]) {
            recipe.n_mels = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["clef.max_audio_frames", "clef_omni.max_audio_frames"],
        ) {
            recipe.max_audio_frames = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["clef.embedding_length", "clef_omni.embedding_length"],
        ) {
            recipe.hidden_dim = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &[
                "clef.attention.head_count",
                "clef_omni.attention.head_count",
            ],
        ) {
            recipe.n_heads = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["clef.block_count", "clef_omni.block_count"]) {
            recipe.n_layers = v;
        }
        if let Some(v) = parse_gguf_usize(
            gguf,
            &["clef.feed_forward_length", "clef_omni.feed_forward_length"],
        ) {
            recipe.ffn_dim = v;
        }
        if let Some(v) = parse_gguf_usize(gguf, &["clef.vocab_size", "clef_omni.vocab_size"]) {
            recipe.vocab_size = v;
        }
        if let Some(v) =
            parse_gguf_usize(gguf, &["clef.context_length", "clef_omni.context_length"])
        {
            recipe.max_seq_len = v;
        }
        if let Some(v) = parse_gguf_u32(
            gguf,
            &["clef.audio.sample_rate", "clef_omni.audio.sample_rate"],
        ) {
            recipe.sample_rate_hz = v;
        }
        if recipe.is_omni {
            if let Some(v) = parse_gguf_usize(gguf, &["clef_omni.vision_dim", "clef.vision_dim"]) {
                recipe.vision_dim = Some(v);
            }
        }
        if let Some(v) = parse_gguf_f32(gguf, &["clef.layer_norm_eps", "clef_omni.layer_norm_eps"])
        {
            recipe.norm_eps = v;
        }
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`ClefRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on architecture mismatch or invalid hyperparameters.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = safetensors_arch(st);
        let is_omni = arch == "clef_omni" || arch == "clef-omni" || arch.starts_with("clef_omni");
        if is_omni {
            validate_arch_id(&arch, "clef_omni")?;
        } else {
            validate_arch_id(&arch, "clef")?;
        }
        let def = if is_omni {
            Self::new_omni()
        } else {
            Self::new()
        };
        let vision_dim = if is_omni {
            Some(parse_st_usize(st, &["vision_dim", "clef_omni.vision_dim"]).unwrap_or(512))
        } else {
            None
        };
        let recipe = Self {
            is_omni,
            n_mels: parse_st_usize(st, &["num_mel_bins", "n_mels"]).unwrap_or(def.n_mels),
            max_audio_frames: parse_st_usize(st, &["max_audio_frames"])
                .unwrap_or(def.max_audio_frames),
            hidden_dim: parse_st_usize(st, &["hidden_size", "d_model"]).unwrap_or(def.hidden_dim),
            n_heads: parse_st_usize(st, &["num_attention_heads", "n_heads"]).unwrap_or(def.n_heads),
            n_layers: parse_st_usize(st, &["num_hidden_layers", "n_layers"])
                .unwrap_or(def.n_layers),
            ffn_dim: parse_st_usize(st, &["intermediate_size", "ffn_dim"]).unwrap_or(def.ffn_dim),
            vocab_size: parse_st_usize(st, &["vocab_size"]).unwrap_or(def.vocab_size),
            max_seq_len: parse_st_usize(st, &["max_position_embeddings", "max_seq_len"])
                .unwrap_or(def.max_seq_len),
            sample_rate_hz: parse_st_u32(st, &["sample_rate"]).unwrap_or(def.sample_rate_hz),
            vision_dim,
            norm_eps: parse_st_f32(st, &["layer_norm_eps"]).unwrap_or(def.norm_eps),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Constructs the causal [`KvGeometry`] for capacity `n_ctx`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid config or zero/overflowing `n_ctx`.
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

    fn build_prefill_embeddings(
        &self,
        ctx: &ExecutionContext<'_>,
        weights: &dyn ModelWeights,
        tokens: &[u32],
    ) -> Result<Vec<f32>, K3Error> {
        let d = self.hidden_dim;
        let mut hidden = Vec::new();
        if let Some(mel) = ctx.audio_mel() {
            let (n_mels, n_frames) =
                ctx.audio_dims()
                    .ok_or_else(|| K3Error::CapabilityMismatch {
                        architecture: self.architecture_id().to_owned(),
                        reason: "audio_mel attached without valid audio_dims".to_owned(),
                    })?;
            if n_mels != self.n_mels || n_frames == 0 || n_frames > self.max_audio_frames {
                return Err(bounds_err(
                    "clef.audio_mel",
                    self.n_mels,
                    n_mels,
                    format!(
                        "expected n_mels={} and 1 <= n_frames <= {}",
                        self.n_mels, self.max_audio_frames
                    ),
                ));
            }
            validate_finite_slice("clef.audio_mel", mel)?;
            let mut frames = vec![0.0_f32; checked_mul("clef.audio_frames", n_frames, n_mels)?];
            for f in 0..n_frames {
                for m in 0..n_mels {
                    frames[f * n_mels + m] = mel[m * n_frames + f];
                }
            }
            let audio_w = require_2d_matvec(weights, &["clef.audio_proj.weight"], d, n_mels)?;
            let mut proj = vec![0.0_f32; checked_mul("clef.audio_proj", n_frames, d)?];
            matmul_any(&mut proj, &audio_w, &frames, n_frames)?;
            hidden.extend_from_slice(&proj);
        }

        if let Some(vision) = ctx.vision_input() {
            if !self.is_omni {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "clef".to_owned(),
                    reason: "audio-only clef recipe does not accept vision_input; use ClefRecipe::new_omni()"
                        .to_owned(),
                });
            }
            let v_dim = self.vision_dim.unwrap_or(0);
            let (ch, h, w) = ctx
                .vision_dims()
                .ok_or_else(|| K3Error::CapabilityMismatch {
                    architecture: "clef_omni".to_owned(),
                    reason: "vision_input attached without valid vision_dims".to_owned(),
                })?;
            if ch != v_dim {
                return Err(bounds_err(
                    "clef_omni.vision_input",
                    v_dim,
                    ch,
                    format!("vision channels ({ch}) must match vision_dim ({v_dim})"),
                ));
            }
            validate_finite_slice("clef_omni.vision_input", vision)?;
            let spatial = checked_mul("clef_omni.vision_spatial", h, w)?;
            let mut tokens_v = vec![0.0_f32; checked_mul("clef_omni.vision_tokens", spatial, ch)?];
            for s in 0..spatial {
                for c in 0..ch {
                    tokens_v[s * ch + c] = vision[c * spatial + s];
                }
            }
            let vis_w = require_2d_matvec(weights, &["clef_omni.vision_proj.weight"], d, ch)?;
            let mut proj = vec![0.0_f32; checked_mul("clef_omni.vision_proj", spatial, d)?];
            matmul_any(&mut proj, &vis_w, &tokens_v, spatial)?;
            hidden.extend_from_slice(&proj);
        }

        validate_token_ids(self.architecture_id(), tokens, self.vocab_size)?;
        let (tok_emb, _) =
            require_embedding_table(weights, &["clef.tok_emb.weight"], self.vocab_size, d)?;
        let base = hidden.len();
        hidden.resize(base + checked_mul("clef.tok_hidden", tokens.len(), d)?, 0.0);
        for (i, &tok) in tokens.iter().enumerate() {
            let off = base + i * d;
            dequantize_row_f32(&tok_emb, tok as usize, &mut hidden[off..off + d])?;
        }
        Ok(hidden)
    }

    fn execute_hidden(
        &self,
        weights: &dyn ModelWeights,
        ctx: &mut ExecutionContext<'_>,
        mut hidden: Vec<f32>,
    ) -> Result<(), K3Error> {
        let d = self.hidden_dim;
        let seq_len = hidden.len() / d;
        let start_pos = ctx.position();
        let end_pos = start_pos
            .checked_add(seq_len)
            .ok_or(K3Error::ContextLengthExceeded {
                requested_tokens: usize::MAX,
                max_context_tokens: self.max_seq_len,
            })?;
        if end_pos > self.max_seq_len || end_pos > ctx.n_ctx() {
            return Err(K3Error::ContextLengthExceeded {
                requested_tokens: end_pos,
                max_context_tokens: self.max_seq_len.min(ctx.n_ctx()),
            });
        }
        let geom = self.kv_geometry(ctx.n_ctx())?;
        {
            let mut kv_view = KvCacheView::new(ctx.kv_cache_mut(), geom)?;
            for layer in 0..self.n_layers {
                run_causal_transformer_layer(
                    "clef",
                    weights,
                    layer,
                    d,
                    self.n_heads,
                    self.ffn_dim,
                    self.norm_eps,
                    start_pos,
                    seq_len,
                    &mut kv_view,
                    &mut hidden,
                )?;
            }
        }
        ctx.advance_position(seq_len)?;

        if ctx.compute_logits() {
            if ctx.logits().len() < self.vocab_size {
                return Err(bounds_err(
                    "logits",
                    self.vocab_size,
                    ctx.logits().len(),
                    "logits buffer shorter than vocab_size".to_owned(),
                ));
            }
            let ln_w = require_1d_f32(weights, &["clef.norm.weight"], d)?;
            let ln_b = require_1d_f32(weights, &["clef.norm.bias"], d)?;
            let last = &hidden[(seq_len - 1) * d..seq_len * d];
            let mut normed = vec![0.0_f32; d];
            layernorm(&mut normed, last, Some(&ln_w), Some(&ln_b), self.norm_eps)?;
            let (tok_emb, _) =
                require_embedding_table(weights, &["clef.tok_emb.weight"], self.vocab_size, d)?;
            let untied = match resolve_optional_tensor(weights, &["clef.lm_head.weight"])? {
                Some(_) => Some(require_2d_matvec(
                    weights,
                    &["clef.lm_head.weight"],
                    self.vocab_size,
                    d,
                )?),
                None => None,
            };
            let proj = untied.as_ref().unwrap_or(&tok_emb);
            let dst = &mut ctx.logits_mut()[..self.vocab_size];
            matmul_any(dst, proj, &normed, 1)?;
            validate_finite_slice("clef.logits", dst)?;
        }
        Ok(())
    }
}

impl ArchRecipe for ClefRecipe {
    fn architecture_id(&self) -> &'static str {
        if self.is_omni { "clef_omni" } else { "clef" }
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
        validate_metadata_quants(self.architecture_id(), metadata, weights)?;
        if weights.tensor_count() > 0 {
            let d = self.hidden_dim;
            let _ = require_embedding_table(weights, &["clef.tok_emb.weight"], self.vocab_size, d)?;
            let _ = require_2d_matvec(weights, &["clef.audio_proj.weight"], d, self.n_mels)?;
            if let Some(v_dim) = self.vision_dim {
                let _ = require_2d_matvec(weights, &["clef_omni.vision_proj.weight"], d, v_dim)?;
            }
            let _ = require_1d_f32(weights, &["clef.norm.weight"], d)?;
            let _ = require_1d_f32(weights, &["clef.norm.bias"], d)?;
            validate_causal_blocks("clef", weights, self.n_layers, d, self.ffn_dim)?;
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
        let hidden = self.build_prefill_embeddings(ctx, weights, &tokens)?;
        self.execute_hidden(weights, ctx, hidden)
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
                architecture: self.architecture_id().to_owned(),
                reason: "decode_step called without a staged decode_token".to_owned(),
            })?;
        validate_token_ids(self.architecture_id(), &[token], self.vocab_size)?;
        let d = self.hidden_dim;
        let (tok_emb, _) =
            require_embedding_table(weights, &["clef.tok_emb.weight"], self.vocab_size, d)?;
        let mut hidden = vec![0.0_f32; d];
        dequantize_row_f32(&tok_emb, token as usize, &mut hidden)?;
        self.execute_hidden(weights, ctx, hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use jero_core::gguf::test_helpers::create_synthetic_gguf_v3_with_kvs;
    use jero_core::safetensors::test_helpers::create_synthetic_safetensors;
    use jero_core::{GgufFile, GgufValue, QuantType, RvqCodebookSlot, SafeTensorsFile, TensorView};

    struct TestTensor {
        name: String,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    struct TestWeights {
        entries: Vec<TestTensor>,
    }

    impl TestWeights {
        fn new() -> Self {
            Self {
                entries: Vec::new(),
            }
        }

        fn push_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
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

        fn remove(&mut self, name: &str) {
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
                let x = (((i * 13 + seed * 5 + 7) % 23) as f32 - 11.0) * scale;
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
            let s = 17 + l * 19;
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

    fn build_moshi_weights(recipe: &MoshiRecipe) -> TestWeights {
        let d = recipe.hidden_dim;
        let dd = recipe.depth_hidden_dim;
        let mut w = TestWeights::new();
        w.push_f32(
            "moshi.text_emb.weight",
            vec![recipe.text_vocab_size, d],
            &det(recipe.text_vocab_size * d, 1, 0.07),
        );
        w.push_f32("moshi.norm.weight", vec![d], &vec![1.0_f32; d]);
        w.push_f32("moshi.norm.bias", vec![d], &vec![0.0_f32; d]);
        w.push_f32(
            "moshi.text_head.weight",
            vec![recipe.text_vocab_size, d],
            &det(recipe.text_vocab_size * d, 2, 0.08),
        );
        push_causal_blocks(&mut w, "moshi", recipe.n_layers, d, recipe.ffn_dim);
        w.push_f32(
            "moshi.depth.in_proj.weight",
            vec![dd, d],
            &det(dd * d, 3, 0.06),
        );
        w.push_f32("moshi.depth.norm.weight", vec![dd], &vec![1.0_f32; dd]);
        w.push_f32("moshi.depth.norm.bias", vec![dd], &vec![0.0_f32; dd]);
        push_causal_blocks(
            &mut w,
            "moshi.depth",
            recipe.depth_n_layers,
            dd,
            recipe.depth_ffn_dim,
        );
        for c in 0..recipe.num_codebooks {
            w.push_f32(
                format!("moshi.user_rvq.{c}.weight"),
                vec![recipe.codebook_size, d],
                &det(recipe.codebook_size * d, 30 + c, 0.05),
            );
            w.push_f32(
                format!("moshi.agent_rvq.{c}.weight"),
                vec![recipe.codebook_size, d],
                &det(recipe.codebook_size * d, 50 + c, 0.05),
            );
            w.push_f32(
                format!("moshi.depth.head.{c}.weight"),
                vec![recipe.codebook_size, dd],
                &det(recipe.codebook_size * dd, 70 + c, 0.09),
            );
            w.push_f32(
                format!("moshi.rvq.{c}.weight"),
                vec![recipe.codebook_size, d],
                &det(recipe.codebook_size * d, 90 + c, 0.06),
            );
            if c + 1 < recipe.num_codebooks {
                w.push_f32(
                    format!("moshi.depth.emb.{c}.weight"),
                    vec![recipe.codebook_size, dd],
                    &det(recipe.codebook_size * dd, 110 + c, 0.07),
                );
            }
        }
        w.push_f32(
            "moshi.vocoder.proj.weight",
            vec![recipe.upsample_factor, d],
            &det(recipe.upsample_factor * d, 130, 0.09),
        );
        w
    }

    #[test]
    fn pockettts_hydration_and_synthesis() {
        let kvs = [
            ("pockettts.vocab_size", GgufValue::Uint32(10)),
            ("pockettts.embedding_length", GgufValue::Uint32(8)),
            ("pockettts.attention.head_count", GgufValue::Uint32(2)),
            ("pockettts.block_count", GgufValue::Uint32(1)),
            ("pockettts.feed_forward_length", GgufValue::Uint32(16)),
            ("pockettts.context_length", GgufValue::Uint32(16)),
            ("pockettts.codec.num_codebooks", GgufValue::Uint32(2)),
            ("pockettts.codec.codebook_size", GgufValue::Uint32(5)),
            ("pockettts.audio.sample_rate", GgufValue::Uint32(24_000)),
            ("pockettts.vocoder.upsample_factor", GgufValue::Uint32(4)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "pockettts",
            32,
            &kvs,
            &[("pockettts.norm.weight", QuantType::F32, &[8])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let recipe = PocketTtsRecipe::from_gguf(&gguf).expect("hydrate pockettts");
        assert_eq!(recipe.architecture_id(), "pockettts");
        assert_eq!(recipe.num_codebooks, 2);

        let st_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "pockettts"),
                ("vocab_size", "10"),
                ("hidden_size", "8"),
                ("num_attention_heads", "2"),
                ("num_hidden_layers", "1"),
                ("intermediate_size", "16"),
                ("max_position_embeddings", "16"),
                ("num_codebooks", "2"),
                ("codebook_size", "5"),
                ("sample_rate", "24000"),
                ("upsample_factor", "4"),
            ],
            &[("pockettts.norm.weight", QuantType::F32, &[8], &[0_u8; 32])],
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
        assert_eq!(
            PocketTtsRecipe::from_safetensors(&st)
                .expect("hydrate st")
                .sample_rate_hz,
            24_000
        );

        let mut w = TestWeights::new();
        w.push_f32("pockettts.tok_emb.weight", vec![10, 8], &det(80, 1, 0.07));
        w.push_f32("pockettts.norm.weight", vec![8], &[1.0; 8]);
        w.push_f32("pockettts.norm.bias", vec![8], &[0.0; 8]);
        push_causal_blocks(&mut w, "pockettts", 1, 8, 16);
        for c in 0..2 {
            w.push_f32(
                format!("pockettts.codec_head.{c}.weight"),
                vec![5, 8],
                &det(40, 10 + c, 0.08),
            );
            w.push_f32(
                format!("pockettts.rvq.{c}.weight"),
                vec![5, 8],
                &det(40, 20 + c, 0.06),
            );
        }
        w.push_f32(
            "pockettts.vocoder.proj.weight",
            vec![4, 8],
            &det(32, 30, 0.09),
        );
        recipe.validate_model(gguf.metadata(), &w).expect("valid");
        let res = recipe.synthesize(&w, &[1, 4], 2).expect("synth");
        assert_eq!(res.waveform.len(), 8);
        assert!(res.waveform.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
        assert!(recipe.decode_vocoder(&w, &[0, 0, 0], 1).is_err());
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Moshi GGUF/SafeTensors hydration, 8-codebook temporal+depth stepping, and fail-closed errors"
    )]
    #[test]
    fn moshi_8_codebook_temporal_depth_streaming_and_arch_recipe() {
        let kvs = [
            ("moshi.vocab_size", GgufValue::Uint32(10)),
            ("moshi.embedding_length", GgufValue::Uint32(8)),
            ("moshi.attention.head_count", GgufValue::Uint32(2)),
            ("moshi.block_count", GgufValue::Uint32(1)),
            ("moshi.feed_forward_length", GgufValue::Uint32(16)),
            ("moshi.depth.embedding_length", GgufValue::Uint32(4)),
            ("moshi.depth.attention.head_count", GgufValue::Uint32(2)),
            ("moshi.depth.block_count", GgufValue::Uint32(1)),
            ("moshi.depth.feed_forward_length", GgufValue::Uint32(8)),
            ("moshi.context_length", GgufValue::Uint32(8)),
            ("moshi.codec.num_codebooks", GgufValue::Uint32(8)),
            ("moshi.codec.codebook_size", GgufValue::Uint32(6)),
            ("moshi.audio.sample_rate", GgufValue::Uint32(24_000)),
            ("moshi.vocoder.upsample_factor", GgufValue::Uint32(2)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "moshi",
            32,
            &kvs,
            &[("moshi.norm.weight", QuantType::F32, &[8])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse moshi gguf");
        let recipe = MoshiRecipe::from_gguf(&gguf).expect("hydrate moshi");
        assert_eq!(recipe.architecture_id(), "moshi");
        assert_eq!(recipe.num_codebooks, MOSHI_DEFAULT_CODEBOOKS);

        let st_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "moshi"),
                ("text_vocab_size", "10"),
                ("hidden_size", "8"),
                ("num_attention_heads", "2"),
                ("num_hidden_layers", "1"),
                ("intermediate_size", "16"),
                ("depth_hidden_dim", "4"),
                ("depth_n_heads", "2"),
                ("depth_n_layers", "1"),
                ("depth_ffn_dim", "8"),
                ("max_position_embeddings", "8"),
                ("num_codebooks", "8"),
                ("codebook_size", "6"),
                ("sample_rate", "24000"),
                ("upsample_factor", "2"),
            ],
            &[("moshi.norm.weight", QuantType::F32, &[8], &[0_u8; 32])],
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
        assert_eq!(
            MoshiRecipe::from_safetensors(&st)
                .expect("hydrate st")
                .num_codebooks,
            8
        );

        let mut weights = build_moshi_weights(&recipe);
        recipe
            .validate_model(gguf.metadata(), &weights)
            .expect("validate moshi");

        let mut state = MoshiStreamState::new(&recipe, 4).expect("moshi state");
        let user_codes = [0_u32, 1, 2, 3, 4, 5, 0, 1];
        let prev_agent = [1_u32, 1, 1, 1, 1, 1, 1, 1];
        let f0 = recipe
            .step_frame(&weights, &mut state, 2, &user_codes, &prev_agent)
            .expect("step 0");
        assert_eq!(state.position(), 1);
        assert_eq!(f0.audio_codes.len(), 8);
        assert_eq!(f0.codebook_logits.len(), 8);
        assert!(f0.text_logits.iter().all(|v| v.is_finite()));
        let f1 = recipe
            .step_frame(
                &weights,
                &mut state,
                f0.text_token,
                &user_codes,
                &f0.audio_codes,
            )
            .expect("step 1");
        assert_eq!(state.position(), 2);
        assert_eq!(f1.audio_codes.len(), 8);

        let pcm = recipe
            .decode_mimi_rvq(&weights, &f0.audio_codes, 1)
            .expect("decode mimi");
        assert_eq!(pcm.len(), 2);
        assert!(pcm.iter().all(|s| s.is_finite() && s.abs() <= 1.0));

        // ArchRecipe decode_step populates attached 8-codebook RvqCodebookSlot
        let geom = recipe.temporal_kv_geometry(4).expect("temp geom");
        let mut kv = vec![0.0_f32; geom.required_f32_len().expect("kv len")];
        let mut logits = vec![0.0_f32; 10];
        let mut rvq_buf = [0_u32; 8];
        let rvq_slot = RvqCodebookSlot::from_mut_slice(8, 6, 1, &mut rvq_buf).expect("rvq slot");
        let mut ctx = ExecutionContext::new(&[2], 4, &mut logits, &mut kv)
            .expect("ctx")
            .with_kv_geometry(geom)
            .expect("geom")
            .with_rvq_codebook(rvq_slot);
        recipe.prefill_step(&mut ctx, &weights).expect("prefill");
        assert_eq!(ctx.position(), 1);
        assert!(rvq_buf.iter().all(|&c| c < 6));

        // Negative checks
        assert!(
            recipe
                .step_frame(&weights, &mut state, 2, &[0; 7], &prev_agent)
                .is_err()
        );
        assert!(
            recipe
                .step_frame(&weights, &mut state, 99, &user_codes, &prev_agent)
                .is_err()
        );
        state.reset();
        assert_eq!(state.position(), 0);
        weights.remove("moshi.depth.head.7.weight");
        assert!(recipe.validate_model(gguf.metadata(), &weights).is_err());
    }

    fn build_cohere_weights() -> TestWeights {
        let mut w = TestWeights::new();
        w.push_f32(
            "cohere_asr_v2.enc.conv1.weight",
            vec![8, 4, 3],
            &det(96, 1, 0.05),
        );
        w.push_f32("cohere_asr_v2.enc.conv1.bias", vec![8], &det(8, 2, 0.01));
        w.push_f32(
            "cohere_asr_v2.enc.conv2.weight",
            vec![8, 8, 3],
            &det(192, 3, 0.05),
        );
        w.push_f32("cohere_asr_v2.enc.conv2.bias", vec![8], &det(8, 4, 0.01));
        w.push_f32(
            "cohere_asr_v2.enc.pos_emb.weight",
            vec![8, 8],
            &det(64, 5, 0.03),
        );
        w.push_f32("cohere_asr_v2.enc.norm.weight", vec![8], &[1.0; 8]);
        w.push_f32("cohere_asr_v2.enc.norm.bias", vec![8], &[0.0; 8]);
        push_causal_blocks(&mut w, "cohere_asr_v2.enc", 1, 8, 16);

        w.push_f32(
            "cohere_asr_v2.dec.tok_emb.weight",
            vec![12, 8],
            &det(96, 6, 0.08),
        );
        w.push_f32("cohere_asr_v2.dec.norm.weight", vec![8], &[1.0; 8]);
        w.push_f32("cohere_asr_v2.dec.norm.bias", vec![8], &[0.0; 8]);
        push_causal_blocks(&mut w, "cohere_asr_v2.dec", 1, 8, 16);
        w.push_f32(
            "cohere_asr_v2.dec.blocks.0.cross_ln.weight",
            vec![8],
            &[1.0; 8],
        );
        w.push_f32(
            "cohere_asr_v2.dec.blocks.0.cross_ln.bias",
            vec![8],
            &[0.0; 8],
        );
        for (i, p) in ["cross_q", "cross_k", "cross_v", "cross_o"]
            .iter()
            .enumerate()
        {
            w.push_f32(
                format!("cohere_asr_v2.dec.blocks.0.{p}.weight"),
                vec![8, 8],
                &det(64, 20 + i, 0.06),
            );
        }
        w
    }

    #[expect(
        clippy::too_many_lines,
        reason = "verifies Cohere ASR v2 GGUF/SafeTensors hydration, encoder-decoder stepping, and log-Mel reuse"
    )]
    #[test]
    fn cohere_asr_v2_encoder_decoder_and_hydration() {
        let kvs = [
            ("cohere_asr_v2.n_mels", GgufValue::Uint32(4)),
            ("cohere_asr_v2.encoder.context_length", GgufValue::Uint32(8)),
            (
                "cohere_asr_v2.encoder.embedding_length",
                GgufValue::Uint32(8),
            ),
            (
                "cohere_asr_v2.encoder.attention.head_count",
                GgufValue::Uint32(2),
            ),
            ("cohere_asr_v2.encoder.block_count", GgufValue::Uint32(1)),
            (
                "cohere_asr_v2.encoder.feed_forward_length",
                GgufValue::Uint32(16),
            ),
            ("cohere_asr_v2.decoder.context_length", GgufValue::Uint32(8)),
            (
                "cohere_asr_v2.decoder.embedding_length",
                GgufValue::Uint32(8),
            ),
            (
                "cohere_asr_v2.decoder.attention.head_count",
                GgufValue::Uint32(2),
            ),
            ("cohere_asr_v2.decoder.block_count", GgufValue::Uint32(1)),
            (
                "cohere_asr_v2.decoder.feed_forward_length",
                GgufValue::Uint32(16),
            ),
            ("cohere_asr_v2.vocab_size", GgufValue::Uint32(12)),
            ("cohere_asr_v2.audio.sample_rate", GgufValue::Uint32(16_000)),
        ];
        let bytes = create_synthetic_gguf_v3_with_kvs(
            "cohere_asr_v2",
            32,
            &kvs,
            &[("cohere_asr_v2.enc.norm.weight", QuantType::F32, &[8])],
        );
        let gguf = GgufFile::parse(&bytes).expect("parse gguf");
        let recipe = CohereAsrV2Recipe::from_gguf(&gguf).expect("hydrate cohere");
        assert_eq!(recipe.architecture_id(), "cohere_asr_v2");

        let st_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "cohere_asr_v2"),
                ("n_mels", "4"),
                ("max_source_positions", "8"),
                ("encoder_hidden_size", "8"),
                ("encoder_attention_heads", "2"),
                ("encoder_layers", "1"),
                ("encoder_ffn_dim", "16"),
                ("max_target_positions", "8"),
                ("decoder_hidden_size", "8"),
                ("decoder_attention_heads", "2"),
                ("decoder_layers", "1"),
                ("decoder_ffn_dim", "16"),
                ("vocab_size", "12"),
                ("sample_rate", "16000"),
            ],
            &[(
                "cohere_asr_v2.enc.norm.weight",
                QuantType::F32,
                &[8],
                &[0_u8; 32],
            )],
        );
        let st = SafeTensorsFile::parse(&st_bytes).expect("parse st");
        assert_eq!(
            CohereAsrV2Recipe::from_safetensors(&st)
                .expect("hydrate st")
                .n_vocab,
            12
        );

        let w = build_cohere_weights();
        recipe
            .validate_model(gguf.metadata(), &w)
            .expect("valid cohere");

        let mel = det(4 * 6, 42, 0.2);
        let mut cross_kv = vec![0.0_f32; recipe.cross_attn_kv_len(6).expect("ckv len")];
        let geom = recipe.kv_geometry(8).expect("geom");
        let mut kv = vec![0.0_f32; geom.required_f32_len().expect("kv len")];
        let mut logits = vec![0.0_f32; 12];
        let mut ctx = ExecutionContext::new(&[1, 3], 8, &mut logits, &mut kv)
            .expect("ctx")
            .with_kv_geometry(geom)
            .expect("geom")
            .with_audio_mel(&mel, 4, 6)
            .expect("mel")
            .with_cross_attn_kv(&mut cross_kv)
            .expect("ckv");
        recipe.prefill_step(&mut ctx, &w).expect("prefill");
        assert_eq!(ctx.position(), 2);
        ctx.prepare_decode(5).expect("prep");
        recipe.decode_step(&mut ctx, &w).expect("decode");
        assert_eq!(ctx.position(), 3);
        assert!(ctx.logits().iter().all(|v| v.is_finite()));

        // Reject missing cross_attn_kv
        let mut no_ckv_logits = vec![0.0_f32; 12];
        let mut no_ckv = vec![0.0_f32; geom.required_f32_len().expect("kv len")];
        let mut bad_ctx = ExecutionContext::new(&[1], 8, &mut no_ckv_logits, &mut no_ckv)
            .expect("ctx")
            .with_kv_geometry(geom)
            .expect("geom");
        assert!(recipe.prefill_step(&mut bad_ctx, &w).is_err());

        // Reused log-Mel frontend with 80 mels
        let mel_recipe = CohereAsrV2Recipe {
            n_mels: 80,
            ..recipe
        };
        let pcm = vec![0.1_f32; 320];
        let (log_mel, frames) = mel_recipe.pcm_to_log_mel(&pcm, None).expect("log mel");
        assert_eq!(frames, 2);
        assert_eq!(log_mel.len(), 80 * 2);
    }

    #[test]
    fn clef_and_clef_omni_hydration_and_multimodal_prefill() {
        let kvs_audio = [
            ("clef.n_mels", GgufValue::Uint32(4)),
            ("clef.max_audio_frames", GgufValue::Uint32(8)),
            ("clef.embedding_length", GgufValue::Uint32(8)),
            ("clef.attention.head_count", GgufValue::Uint32(2)),
            ("clef.block_count", GgufValue::Uint32(1)),
            ("clef.feed_forward_length", GgufValue::Uint32(16)),
            ("clef.vocab_size", GgufValue::Uint32(10)),
            ("clef.context_length", GgufValue::Uint32(16)),
            ("clef.audio.sample_rate", GgufValue::Uint32(16_000)),
        ];
        let audio_bytes = create_synthetic_gguf_v3_with_kvs(
            "clef",
            32,
            &kvs_audio,
            &[("clef.norm.weight", QuantType::F32, &[8])],
        );
        let audio_gguf = GgufFile::parse(&audio_bytes).expect("parse clef");
        let audio_recipe = ClefRecipe::from_gguf(&audio_gguf).expect("hydrate clef");
        assert_eq!(audio_recipe.architecture_id(), "clef");
        assert!(!audio_recipe.is_omni);

        let omni_st_bytes = create_synthetic_safetensors(
            &[
                ("model_type", "clef_omni"),
                ("n_mels", "4"),
                ("max_audio_frames", "8"),
                ("hidden_size", "8"),
                ("num_attention_heads", "2"),
                ("num_hidden_layers", "1"),
                ("intermediate_size", "16"),
                ("vocab_size", "10"),
                ("max_position_embeddings", "16"),
                ("sample_rate", "16000"),
                ("vision_dim", "4"),
            ],
            &[("clef.norm.weight", QuantType::F32, &[8], &[0_u8; 32])],
        );
        let omni_st = SafeTensorsFile::parse(&omni_st_bytes).expect("parse omni st");
        let omni_recipe = ClefRecipe::from_safetensors(&omni_st).expect("hydrate clef_omni");
        assert_eq!(omni_recipe.architecture_id(), "clef_omni");
        assert!(omni_recipe.is_omni);
        assert_eq!(ClefRecipe::new_omni().architecture_id(), "clef_omni");

        let mut w = TestWeights::new();
        w.push_f32("clef.tok_emb.weight", vec![10, 8], &det(80, 1, 0.08));
        w.push_f32("clef.audio_proj.weight", vec![8, 4], &det(32, 2, 0.07));
        w.push_f32(
            "clef_omni.vision_proj.weight",
            vec![8, 4],
            &det(32, 3, 0.07),
        );
        w.push_f32("clef.norm.weight", vec![8], &[1.0; 8]);
        w.push_f32("clef.norm.bias", vec![8], &[0.0; 8]);
        push_causal_blocks(&mut w, "clef", 1, 8, 16);
        omni_recipe
            .validate_model(omni_st.metadata(), &w)
            .expect("validate clef_omni");

        let mel = det(4 * 2, 10, 0.2);
        let vision = det(4 * 2, 11, 0.2);
        let geom = omni_recipe.kv_geometry(12).expect("geom");
        let mut kv = vec![0.0_f32; geom.required_f32_len().expect("kv len")];
        let mut logits = vec![0.0_f32; 10];
        let mut ctx = ExecutionContext::new(&[1, 2], 12, &mut logits, &mut kv)
            .expect("ctx")
            .with_kv_geometry(geom)
            .expect("geom")
            .with_audio_mel(&mel, 4, 2)
            .expect("mel")
            .with_vision_input(&vision, 4, 1, 2)
            .expect("vision");
        omni_recipe
            .prefill_step(&mut ctx, &w)
            .expect("omni prefill");
        assert_eq!(ctx.position(), 6); // 2 audio + 2 vision + 2 text
        ctx.prepare_decode(3).expect("prep decode");
        omni_recipe.decode_step(&mut ctx, &w).expect("decode");
        assert_eq!(ctx.position(), 7);
        assert!(ctx.logits().iter().all(|v| v.is_finite()));

        // Audio-only clef must reject vision_input fail-closed
        let mut kv2 = vec![0.0_f32; geom.required_f32_len().expect("kv len")];
        let mut logits2 = vec![0.0_f32; 10];
        let mut bad_ctx = ExecutionContext::new(&[1], 12, &mut logits2, &mut kv2)
            .expect("ctx")
            .with_kv_geometry(geom)
            .expect("geom")
            .with_vision_input(&vision, 4, 1, 2)
            .expect("vision");
        assert!(audio_recipe.prefill_step(&mut bad_ctx, &w).is_err());

        // Reject bad omni config (vision_dim = None)
        let mut bad_omni = ClefRecipe::new_omni();
        bad_omni.vision_dim = None;
        assert!(bad_omni.validate_config().is_err());
    }
}
