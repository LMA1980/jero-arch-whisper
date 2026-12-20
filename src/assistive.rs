//! Low-rank dysarthric and atypical-speech personalized ASR adaptation heads with strict
//! per-speaker profile isolation, zero-regression base-model guarantees, and intelligibility
//! calibration.

use std::collections::BTreeMap;

use jero_core::{K3Error, is_valid_sha256_hex};

use crate::ops::{bounds_err, checked_mul, validate_finite_slice};

/// Per-speaker intelligibility calibration parameters applied to ASR decoder logits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntelligibilityCalibration {
    /// Positive softmax temperature scaling factor (`> 0.0`).
    pub temperature: f32,
    /// Additive logit calibration bias (finite).
    pub bias: f32,
    /// Optional reference baseline WER in `[0.0, 1.0]` recorded during local enrollment.
    pub reference_wer: Option<f32>,
}

impl Default for IntelligibilityCalibration {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            bias: 0.0,
            reference_wer: None,
        }
    }
}

impl IntelligibilityCalibration {
    /// Validates calibration temperature, bias finiteness, and optional WER range.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if any parameter is out of bounds.
    pub fn validate(&self) -> Result<(), K3Error> {
        if !(self.temperature.is_finite() && self.temperature > 0.0 && self.temperature <= 10.0) {
            return Err(bounds_err(
                "intelligibility_temperature",
                1,
                0,
                format!(
                    "temperature ({}) must be finite and in (0.0, 10.0]",
                    self.temperature
                ),
            ));
        }
        if !self.bias.is_finite() {
            return Err(bounds_err(
                "intelligibility_bias",
                1,
                0,
                "calibration bias must be finite".to_owned(),
            ));
        }
        if let Some(wer) = self.reference_wer
            && !(wer.is_finite() && (0.0..=1.0).contains(&wer))
        {
            return Err(bounds_err(
                "intelligibility_wer",
                1,
                0,
                format!("reference_wer ({wer}) must be finite in [0.0, 1.0]"),
            ));
        }
        Ok(())
    }
}

/// Compact low-rank `LoRA` delta matrix computing `(alpha / rank) * B @ (A @ x)`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraAdapterHead {
    /// Down-projection matrix `A` shaped `[rank, dim]` (row-major).
    pub down_a: Vec<f32>,
    /// Up-projection matrix `B` shaped `[dim, rank]` (row-major).
    pub up_b: Vec<f32>,
    /// Hidden state dimension matching base encoder/decoder layer.
    pub dim: usize,
    /// Low-rank bottleneck rank (`>= 1`, typically `4..=16`).
    pub rank: usize,
    /// Scaling numerator (`alpha / rank`).
    pub alpha: f32,
}

impl LoraAdapterHead {
    /// Creates a zero-initialized `LoRA` head whose delta is identically zero (zero regression).
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on zero dims, overflow, or invalid `alpha`.
    pub fn new_zero(dim: usize, rank: usize, alpha: f32) -> Result<Self, K3Error> {
        let len = checked_mul("lora_matrix", dim, rank)?;
        let head = Self {
            down_a: vec![0.0_f32; len],
            up_b: vec![0.0_f32; len],
            dim,
            rank,
            alpha,
        };
        head.validate()?;
        Ok(head)
    }

    /// Validates dimensions, matrix lengths, scaling alpha, and finite floats fail-closed.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] if validation fails.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.dim == 0 || self.rank == 0 || self.rank > self.dim {
            return Err(bounds_err(
                "lora_dims",
                1,
                self.rank,
                format!(
                    "LoRA rank ({}) must be in 1..=dim ({})",
                    self.rank, self.dim
                ),
            ));
        }
        let expected = checked_mul("lora_matrix", self.dim, self.rank)?;
        if self.down_a.len() != expected || self.up_b.len() != expected {
            return Err(bounds_err(
                "lora_matrix",
                expected,
                self.down_a.len(),
                format!(
                    "LoRA A/B lengths ({}, {}) must both equal dim*rank ({expected})",
                    self.down_a.len(),
                    self.up_b.len()
                ),
            ));
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(bounds_err(
                "lora_alpha",
                1,
                0,
                format!("LoRA alpha ({}) must be finite and >= 0.0", self.alpha),
            ));
        }
        validate_finite_slice("lora_down_a", &self.down_a)?;
        validate_finite_slice("lora_up_b", &self.up_b)
    }

    /// Applies the low-rank residual adaptation `hidden += (alpha / rank) * B @ (A @ hidden)`
    /// in-place over a single hidden row of length `self.dim` without mutating base weights.
    ///
    /// # Errors
    /// Returns [`K3Error::TensorBoundsError`] on mismatched length or non-finite values.
    pub fn apply_inplace(&self, hidden: &mut [f32]) -> Result<(), K3Error> {
        self.validate()?;
        if hidden.len() != self.dim {
            return Err(bounds_err(
                "lora_hidden",
                self.dim,
                hidden.len(),
                format!("hidden len {} != adapter dim {}", hidden.len(), self.dim),
            ));
        }
        validate_finite_slice("lora_hidden", hidden)?;
        #[expect(clippy::cast_precision_loss, reason = "rank fits in f32")]
        let scale = self.alpha / (self.rank as f32);
        if scale == 0.0 {
            return Ok(());
        }

        let mut mid = vec![0.0_f32; self.rank];
        for (r, m_slot) in mid.iter_mut().enumerate() {
            let row = &self.down_a[r * self.dim..(r + 1) * self.dim];
            *m_slot = row.iter().zip(hidden.iter()).map(|(&a, &x)| a * x).sum();
        }
        for (d, h_slot) in hidden.iter_mut().enumerate() {
            let row = &self.up_b[d * self.rank..(d + 1) * self.rank];
            let delta: f32 = row.iter().zip(mid.iter()).map(|(&b, &m)| b * m).sum();
            *h_slot += scale * delta;
        }
        validate_finite_slice("lora_hidden_out", hidden)
    }
}

/// Strictly local, isolated per-speaker adaptation profile for dysarthric or atypical speech.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeakerAdapterProfile {
    /// Opaque local speaker profile identifier (no PII required).
    pub profile_id: String,
    /// Optional 64-char SHA-256 hex digest of the serialized local adapter payload.
    pub payload_digest: String,
    /// Per-encoder-layer `LoRA` adapter heads keyed by layer index.
    pub encoder_heads: BTreeMap<u32, LoraAdapterHead>,
    /// Per-decoder-layer `LoRA` adapter heads keyed by layer index.
    pub decoder_heads: BTreeMap<u32, LoraAdapterHead>,
    /// Intelligibility confidence calibration parameters.
    pub calibration: IntelligibilityCalibration,
}

impl SpeakerAdapterProfile {
    /// Validates profile identifier, digest, calibration, and every attached `LoRA` head.
    ///
    /// # Errors
    /// Returns [`K3Error`] if any component fails validation.
    pub fn validate(&self) -> Result<(), K3Error> {
        if self.profile_id.is_empty()
            || self.profile_id.contains('/')
            || self.profile_id.contains('\\')
            || self.profile_id.contains("..")
            || self.profile_id.contains('\0')
        {
            return Err(bounds_err(
                "speaker_profile_id",
                1,
                0,
                format!("invalid local speaker profile_id '{}'", self.profile_id),
            ));
        }
        if !is_valid_sha256_hex(&self.payload_digest) {
            return Err(bounds_err(
                "speaker_profile_digest",
                64,
                self.payload_digest.len(),
                "payload_digest must be a 64-character hex SHA-256 string".to_owned(),
            ));
        }
        self.calibration.validate()?;
        for head in self.encoder_heads.values() {
            head.validate()?;
        }
        for head in self.decoder_heads.values() {
            head.validate()?;
        }
        Ok(())
    }
}

/// Runtime hot-swap slot keeping speaker adaptation weights strictly isolated from shared base weights.
#[derive(Debug, Clone, Default)]
pub struct SpeakerAdapterSlot {
    active: Option<SpeakerAdapterProfile>,
}

impl SpeakerAdapterSlot {
    /// Creates an empty adapter slot (zero-regression passthrough to base model).
    #[must_use]
    pub const fn new() -> Self {
        Self { active: None }
    }

    /// Validates and atomically swaps in a new isolated per-speaker profile, dropping any prior
    /// profile state completely.
    ///
    /// # Errors
    /// Returns [`K3Error`] without replacing the current slot if `profile` fails validation.
    pub fn load_profile(&mut self, profile: SpeakerAdapterProfile) -> Result<(), K3Error> {
        profile.validate()?;
        self.active = Some(profile);
        Ok(())
    }

    /// Unloads the active profile, restoring exact base-model behavior.
    pub fn unload(&mut self) {
        self.active = None;
    }

    /// Returns the active local speaker profile ID, if any.
    #[must_use]
    pub fn active_profile_id(&self) -> Option<&str> {
        self.active.as_ref().map(|p| p.profile_id.as_str())
    }

    /// Applies the active speaker's encoder adapter delta for `layer`, if present.
    ///
    /// # Errors
    /// Returns [`K3Error`] if the adapter fails dimension/finiteness checks.
    pub fn apply_encoder_layer(&self, layer: u32, hidden: &mut [f32]) -> Result<(), K3Error> {
        if let Some(head) = self
            .active
            .as_ref()
            .and_then(|p| p.encoder_heads.get(&layer))
        {
            head.apply_inplace(hidden)?;
        }
        Ok(())
    }

    /// Applies the active speaker's decoder adapter delta for `layer`, if present.
    ///
    /// # Errors
    /// Returns [`K3Error`] if the adapter fails dimension/finiteness checks.
    pub fn apply_decoder_layer(&self, layer: u32, hidden: &mut [f32]) -> Result<(), K3Error> {
        if let Some(head) = self
            .active
            .as_ref()
            .and_then(|p| p.decoder_heads.get(&layer))
        {
            head.apply_inplace(hidden)?;
        }
        Ok(())
    }

    /// Applies active speaker intelligibility temperature/bias calibration to decoder logits and
    /// returns the calibrated max-token confidence score in `[0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns [`K3Error`] if `logits` is empty or contains non-finite values.
    pub fn calibrate_logits(&self, logits: &mut [f32]) -> Result<f32, K3Error> {
        if logits.is_empty() {
            return Err(bounds_err(
                "assistive_logits",
                1,
                0,
                "logits must not be empty".to_owned(),
            ));
        }
        validate_finite_slice("assistive_logits", logits)?;
        let cal = self
            .active
            .as_ref()
            .map_or_else(IntelligibilityCalibration::default, |p| p.calibration);
        let inv_t = 1.0_f32 / cal.temperature;
        let mut max_l = f32::NEG_INFINITY;
        for slot in logits.iter_mut() {
            let v = *slot * inv_t + cal.bias;
            *slot = v;
            if v > max_l {
                max_l = v;
            }
        }
        let mut sum = 0.0_f32;
        for &v in logits.iter() {
            sum += (v - max_l).exp();
        }
        let conf = if sum > 0.0 && sum.is_finite() {
            (1.0_f32 / sum).clamp(0.0_f32, 1.0_f32)
        } else {
            0.0_f32
        };
        Ok(conf)
    }
}
