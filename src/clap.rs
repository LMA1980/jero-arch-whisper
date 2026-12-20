//! `ClapAudioRecipe`: Cross-modal audio encoder (HTSAT / audio `ViT`) projecting log-Mel features
//! into a shared L2-normalized audio-text embedding space for GGUF and `SafeTensors` checkpoints.

use jero_core::{
    ArchRecipe, ExecutionContext, GgufFile, GgufValue, K3Error, ModelMetadata, ModelWeights,
    QuantType, SafeTensorsFile,
};

use crate::diarization::l2_normalize_checked;
use crate::ops::{
    axpy_f32, bidirectional_attention, bounds_err, checked_mul, gelu_inplace, is_supported_quant,
    layernorm, matmul_any, validate_finite_slice,
};
use crate::weights::{require_1d_f32, require_2d_matvec, require_embedding_table};

/// `CLAP` cross-modal audio encoder architecture recipe (`"clap"`).
#[derive(Debug, Clone, PartialEq)]
pub struct ClapAudioRecipe {
    /// Input Mel frequency bin count (e.g. `64` or `80`).
    pub n_mels: usize,
    /// Number of input patches/frames expected by positional embedding capacity.
    pub max_frames: usize,
    /// Encoder Transformer hidden dimension (`d_model`).
    pub hidden_dim: usize,
    /// Number of attention heads per Transformer block.
    pub n_heads: usize,
    /// Number of Transformer encoder blocks.
    pub n_layers: usize,
    /// Intermediate FFN width.
    pub ffn_dim: usize,
    /// Shared cross-modal audio-text projection embedding dimension.
    pub projection_dim: usize,
    /// `LayerNorm` epsilon (default `1e-5`).
    pub norm_eps: f32,
}

impl Default for ClapAudioRecipe {
    fn default() -> Self {
        Self {
            n_mels: 64,
            max_frames: 1000,
            hidden_dim: 768,
            n_heads: 12,
            n_layers: 12,
            ffn_dim: 3072,
            projection_dim: 512,
            norm_eps: 1e-5,
        }
    }
}

impl ClapAudioRecipe {
    /// Validates structural dimensions and epsilon fail-closed.
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on zero dimensions, indivisible head count, or
    /// invalid `norm_eps`.
    pub fn validate_config(&self) -> Result<(), K3Error> {
        let fields = [
            ("n_mels", self.n_mels),
            ("max_frames", self.max_frames),
            ("hidden_dim", self.hidden_dim),
            ("n_heads", self.n_heads),
            ("n_layers", self.n_layers),
            ("ffn_dim", self.ffn_dim),
            ("projection_dim", self.projection_dim),
        ];
        for (name, val) in fields {
            if val == 0 {
                return Err(K3Error::CapabilityMismatch {
                    architecture: "clap".to_owned(),
                    reason: format!("CLAP config field '{name}' must be non-zero"),
                });
            }
        }
        if self.hidden_dim % self.n_heads != 0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "clap".to_owned(),
                reason: format!(
                    "hidden_dim ({}) is not divisible by n_heads ({})",
                    self.hidden_dim, self.n_heads
                ),
            });
        }
        if !self.norm_eps.is_finite() || self.norm_eps <= 0.0 {
            return Err(K3Error::CapabilityMismatch {
                architecture: "clap".to_owned(),
                reason: format!("norm_eps ({}) must be finite and > 0", self.norm_eps),
            });
        }
        Ok(())
    }

    /// Hydrates a [`ClapAudioRecipe`] from a parsed [`GgufFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on non-CLAP architecture or invalid geometry.
    pub fn from_gguf(gguf: &GgufFile<'_>) -> Result<Self, K3Error> {
        let arch = gguf.metadata().architecture().trim().to_ascii_lowercase();
        if arch != "clap" && !arch.starts_with("clap-") && !arch.starts_with("clap_") {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch,
                reason: "expected 'clap' GGUF architecture".to_owned(),
            });
        }
        let get = |k: &str, def: usize| {
            gguf.metadata_value(k)
                .and_then(GgufValue::as_usize)
                .filter(|&v| v > 0)
                .unwrap_or(def)
        };
        let recipe = Self {
            n_mels: get("clap.n_mels", 64),
            max_frames: get("clap.max_frames", 1000),
            hidden_dim: get("clap.hidden_dim", 768),
            n_heads: get("clap.n_heads", 12),
            n_layers: get("clap.n_layers", 12),
            ffn_dim: get("clap.ffn_dim", 3072),
            projection_dim: get("clap.projection_dim", 512),
            norm_eps: gguf
                .metadata_value("clap.layer_norm_eps")
                .and_then(GgufValue::as_f32)
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1e-5),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Hydrates a [`ClapAudioRecipe`] from a parsed [`SafeTensorsFile`].
    ///
    /// # Errors
    /// Returns [`K3Error::CapabilityMismatch`] on non-CLAP metadata or invalid geometry.
    pub fn from_safetensors(st: &SafeTensorsFile<'_>) -> Result<Self, K3Error> {
        let arch = st
            .metadata_value("model_type")
            .or_else(|| st.metadata_value("general.architecture"))
            .unwrap_or_else(|| st.metadata().architecture())
            .trim()
            .to_ascii_lowercase();
        if arch != "clap" && !arch.starts_with("clap-") && !arch.starts_with("clap_") {
            return Err(K3Error::CapabilityMismatch {
                architecture: arch,
                reason: "expected 'clap' SafeTensors metadata".to_owned(),
            });
        }
        let get = |keys: &[&str], def: usize| {
            for &k in keys {
                if let Some(v) = st
                    .metadata_value(k)
                    .and_then(|s| s.trim().parse::<usize>().ok())
                    .filter(|&v| v > 0)
                {
                    return v;
                }
            }
            def
        };
        let recipe = Self {
            n_mels: get(&["n_mels", "spec_size", "clap.n_mels"], 64),
            max_frames: get(&["max_frames", "clap.max_frames"], 1000),
            hidden_dim: get(&["hidden_dim", "hidden_size", "clap.hidden_dim"], 768),
            n_heads: get(&["n_heads", "num_attention_heads", "clap.n_heads"], 12),
            n_layers: get(&["n_layers", "num_hidden_layers", "clap.n_layers"], 12),
            ffn_dim: get(&["ffn_dim", "intermediate_size", "clap.ffn_dim"], 3072),
            projection_dim: get(
                &["projection_dim", "joint_embed_dim", "clap.projection_dim"],
                512,
            ),
            norm_eps: st
                .metadata_value("layer_norm_eps")
                .and_then(|s| s.trim().parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(1e-5),
        };
        recipe.validate_config()?;
        Ok(recipe)
    }

    /// Encodes a `[n_mels, n_frames]` Mel matrix into an L2-normalized embedding vector of length
    /// `matryoshka_dim.unwrap_or(self.projection_dim)`.
    ///
    /// # Errors
    /// Returns [`K3Error`] on invalid dimensions, missing/corrupt weights, or non-finite values.
    #[expect(
        clippy::too_many_lines,
        reason = "executes full CLAP patch embed, Transformer stack, pooling, projection, and L2 norm"
    )]
    pub fn encode_audio_embedding(
        &self,
        weights: &dyn ModelWeights,
        mel: &[f32],
        n_mels: usize,
        n_frames: usize,
        matryoshka_dim: Option<usize>,
    ) -> Result<Vec<f32>, K3Error> {
        self.validate_config()?;
        if n_mels != self.n_mels || n_frames == 0 || n_frames > self.max_frames {
            return Err(bounds_err(
                "clap_audio_mel",
                self.n_mels,
                n_mels,
                format!(
                    "expected n_mels={} and 1 <= n_frames <= {}, got {n_mels}x{n_frames}",
                    self.n_mels, self.max_frames
                ),
            ));
        }
        let expected_mel = checked_mul("clap_audio_mel", n_mels, n_frames)?;
        if mel.len() != expected_mel {
            return Err(bounds_err(
                "clap_audio_mel",
                expected_mel,
                mel.len(),
                format!("mel len {} != {n_mels}x{n_frames}", mel.len()),
            ));
        }
        validate_finite_slice("clap_audio_mel", mel)?;

        let out_dim = matryoshka_dim.unwrap_or(self.projection_dim);
        if out_dim == 0 || out_dim > self.projection_dim {
            return Err(bounds_err(
                "clap_matryoshka_dim",
                self.projection_dim,
                out_dim,
                format!(
                    "matryoshka_dim ({out_dim}) must be in 1..={}",
                    self.projection_dim
                ),
            ));
        }

        // Transpose [n_mels, n_frames] -> [n_frames, n_mels] patch token rows.
        let mut patches = vec![0.0_f32; expected_mel];
        for f in 0..n_frames {
            for m in 0..n_mels {
                patches[f * n_mels + m] = mel[m * n_frames + f];
            }
        }

        let d = self.hidden_dim;
        let patch_w = require_2d_matvec(
            weights,
            &[
                "clap.patch_embed.weight",
                "audio_model.patch_embed.proj.weight",
            ],
            d,
            n_mels,
        )?;
        let patch_b = require_1d_f32(
            weights,
            &["clap.patch_embed.bias", "audio_model.patch_embed.proj.bias"],
            d,
        )?;
        let (pos_view, _) = require_embedding_table(
            weights,
            &[
                "clap.pos_embed",
                "audio_model.embeddings.position_embeddings",
            ],
            n_frames,
            d,
        )?;

        let mut hidden = vec![0.0_f32; checked_mul("clap_hidden", n_frames, d)?];
        matmul_any(&mut hidden, &patch_w, &patches, n_frames)?;
        let mut pos_row = vec![0.0_f32; d];
        for f in 0..n_frames {
            crate::ops::dequantize_row_f32(&pos_view, f, &mut pos_row)?;
            let row = &mut hidden[f * d..(f + 1) * d];
            for i in 0..d {
                row[i] += patch_b[i] + pos_row[i];
            }
        }

        let head_dim = d / self.n_heads;
        #[expect(clippy::cast_precision_loss, reason = "head_dim fits in f32")]
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        for layer in 0..self.n_layers {
            self.run_layer(weights, layer, n_frames, scale, head_dim, &mut hidden)?;
        }

        let ln_w = require_1d_f32(
            weights,
            &["clap.ln.weight", "audio_model.layernorm.weight"],
            d,
        )?;
        let ln_b = require_1d_f32(weights, &["clap.ln.bias", "audio_model.layernorm.bias"], d)?;
        let mut norm_tmp = vec![0.0_f32; d];
        let mut pooled = vec![0.0_f32; d];
        for f in 0..n_frames {
            layernorm(
                &mut norm_tmp,
                &hidden[f * d..(f + 1) * d],
                Some(&ln_w),
                Some(&ln_b),
                self.norm_eps,
            )?;
            axpy_f32(&mut pooled, &norm_tmp, 1.0);
        }
        #[expect(clippy::cast_precision_loss, reason = "frame count fits in f32")]
        let inv_f = 1.0_f32 / (n_frames as f32);
        for v in &mut pooled {
            *v *= inv_f;
        }

        let proj_w = require_2d_matvec(
            weights,
            &[
                "clap.audio_projection.weight",
                "audio_projection.linear1.weight",
            ],
            self.projection_dim,
            d,
        )?;
        let proj_b = require_1d_f32(
            weights,
            &[
                "clap.audio_projection.bias",
                "audio_projection.linear1.bias",
            ],
            self.projection_dim,
        )?;
        let mut full_emb = vec![0.0_f32; self.projection_dim];
        crate::ops::matvec_any(&mut full_emb, &proj_w, &pooled)?;
        for (v, &b) in full_emb.iter_mut().zip(proj_b.iter()) {
            *v += b;
        }
        full_emb.truncate(out_dim);
        l2_normalize_checked(&mut full_emb, "clap_embedding")?;
        Ok(full_emb)
    }

    fn run_layer(
        &self,
        weights: &dyn ModelWeights,
        layer: usize,
        n_frames: usize,
        scale: f32,
        head_dim: usize,
        hidden: &mut [f32],
    ) -> Result<(), K3Error> {
        let d = self.hidden_dim;
        let ln1_w = require_1d_f32(weights, &[&format!("clap.blocks.{layer}.ln1.weight")], d)?;
        let ln1_b = require_1d_f32(weights, &[&format!("clap.blocks.{layer}.ln1.bias")], d)?;
        let mut norm = vec![0.0_f32; hidden.len()];
        for f in 0..n_frames {
            layernorm(
                &mut norm[f * d..(f + 1) * d],
                &hidden[f * d..(f + 1) * d],
                Some(&ln1_w),
                Some(&ln1_b),
                self.norm_eps,
            )?;
        }
        let qw = require_2d_matvec(weights, &[&format!("clap.blocks.{layer}.q.weight")], d, d)?;
        let kw = require_2d_matvec(weights, &[&format!("clap.blocks.{layer}.k.weight")], d, d)?;
        let vw = require_2d_matvec(weights, &[&format!("clap.blocks.{layer}.v.weight")], d, d)?;
        let ow = require_2d_matvec(weights, &[&format!("clap.blocks.{layer}.o.weight")], d, d)?;
        let mut q = vec![0.0_f32; hidden.len()];
        let mut k = vec![0.0_f32; hidden.len()];
        let mut v = vec![0.0_f32; hidden.len()];
        let mut ctx = vec![0.0_f32; hidden.len()];
        let mut out = vec![0.0_f32; hidden.len()];
        matmul_any(&mut q, &qw, &norm, n_frames)?;
        matmul_any(&mut k, &kw, &norm, n_frames)?;
        matmul_any(&mut v, &vw, &norm, n_frames)?;
        bidirectional_attention(
            &mut ctx,
            &q,
            &k,
            &v,
            n_frames,
            self.n_heads,
            head_dim,
            scale,
        )?;
        matmul_any(&mut out, &ow, &ctx, n_frames)?;
        axpy_f32(hidden, &out, 1.0);

        let ln2_w = require_1d_f32(weights, &[&format!("clap.blocks.{layer}.ln2.weight")], d)?;
        let ln2_b = require_1d_f32(weights, &[&format!("clap.blocks.{layer}.ln2.bias")], d)?;
        for f in 0..n_frames {
            layernorm(
                &mut norm[f * d..(f + 1) * d],
                &hidden[f * d..(f + 1) * d],
                Some(&ln2_w),
                Some(&ln2_b),
                self.norm_eps,
            )?;
        }
        let fc1_w = require_2d_matvec(
            weights,
            &[&format!("clap.blocks.{layer}.fc1.weight")],
            self.ffn_dim,
            d,
        )?;
        let fc2_w = require_2d_matvec(
            weights,
            &[&format!("clap.blocks.{layer}.fc2.weight")],
            d,
            self.ffn_dim,
        )?;
        let mut ffn = vec![0.0_f32; n_frames * self.ffn_dim];
        matmul_any(&mut ffn, &fc1_w, &norm, n_frames)?;
        gelu_inplace(&mut ffn)?;
        matmul_any(&mut out, &fc2_w, &ffn, n_frames)?;
        axpy_f32(hidden, &out, 1.0);
        Ok(())
    }
}

impl ArchRecipe for ClapAudioRecipe {
    fn architecture_id(&self) -> &'static str {
        "clap"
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
        for desc in metadata.tensors() {
            if !self.supports_quant(desc.quant()) {
                return Err(K3Error::unsupported_tensor_quant(
                    "clap",
                    desc.name(),
                    desc.quant(),
                ));
            }
        }
        if weights.tensor_count() > 0 {
            let d = self.hidden_dim;
            let _ = require_2d_matvec(
                weights,
                &[
                    "clap.patch_embed.weight",
                    "audio_model.patch_embed.proj.weight",
                ],
                d,
                self.n_mels,
            )?;
            let _ = require_1d_f32(
                weights,
                &["clap.patch_embed.bias", "audio_model.patch_embed.proj.bias"],
                d,
            )?;
            let _ = require_2d_matvec(
                weights,
                &[
                    "clap.audio_projection.weight",
                    "audio_projection.linear1.weight",
                ],
                self.projection_dim,
                d,
            )?;
            let _ = require_1d_f32(
                weights,
                &[
                    "clap.audio_projection.bias",
                    "audio_projection.linear1.bias",
                ],
                self.projection_dim,
            )?;
        }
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
            architecture: "clap".to_owned(),
            reason: "ClapAudioRecipe is a zero-KV encoder and does not perform token decode"
                .to_owned(),
        })
    }

    fn forward_classify(
        &self,
        ctx: &mut ExecutionContext<'_>,
        weights: &dyn ModelWeights,
    ) -> Result<(), K3Error> {
        let mel = ctx.audio_mel().ok_or_else(|| K3Error::CapabilityMismatch {
            architecture: "clap".to_owned(),
            reason: "ClapAudioRecipe requires ExecutionContext::with_audio_mel".to_owned(),
        })?;
        let (n_mels, n_frames) = ctx
            .audio_dims()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "clap".to_owned(),
                reason: "ClapAudioRecipe requires valid audio_dims".to_owned(),
            })?;
        let matryoshka = ctx.matryoshka_dim();
        let emb = self.encode_audio_embedding(weights, mel, n_mels, n_frames, matryoshka)?;
        let out = ctx
            .embedding_output_mut()
            .ok_or_else(|| K3Error::CapabilityMismatch {
                architecture: "clap".to_owned(),
                reason: "ClapAudioRecipe requires ExecutionContext::with_embedding_output"
                    .to_owned(),
            })?;
        if out.len() < emb.len() {
            return Err(bounds_err(
                "embedding_output",
                emb.len(),
                out.len(),
                format!(
                    "embedding_output len {} < CLAP output len {}",
                    out.len(),
                    emb.len()
                ),
            ));
        }
        out[..emb.len()].copy_from_slice(&emb);
        Ok(())
    }
}
