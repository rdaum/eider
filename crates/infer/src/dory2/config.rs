//! Dory 2.0 configuration, layer schedule, and quantization manifest metadata.

use eider_cuda::{Error, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Attention KV cache policy across recurrent loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dory2KvCacheMode {
    /// Each recurrent loop keeps its own attention KV cache (exact).
    PerLoop,
    /// Recurrent attention layers share one KV cache overwritten on each loop,
    /// keeping attention KV memory at the 1-loop footprint.
    LastLoop,
}

impl Dory2KvCacheMode {
    /// Parses a checkpoint or CLI string (`"per_loop"` or `"last_loop"`).
    pub fn parse(value: &str) -> Result<Self> {
        match value {
            "per_loop" | "per-loop" => Ok(Self::PerLoop),
            "last_loop" | "last-loop" => Ok(Self::LastLoop),
            other => Err(invalid(format!(
                "unsupported recurrent_kv_cache_mode {other:?}; expected per_loop or last_loop"
            ))),
        }
    }

    /// Canonical checkpoint string representation.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PerLoop => "per_loop",
            Self::LastLoop => "last_loop",
        }
    }
}

/// Layer kind in Dory 2.0's `layer_types` schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dory2LayerKind {
    LinearAttention,
    FullAttention,
    Mlp,
}

/// Optional per-matrix quantization manifest descriptor inside `config.json`.
#[derive(Clone, Debug, Deserialize)]
pub struct Dory2PerTensorQuantization {
    pub version: u32,
    #[serde(default)]
    pub recipe: Option<String>,
    pub allocation: String,
    #[serde(default)]
    pub activations: Option<String>,
}

/// Matrix storage format in `quantization_allocation.json`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dory2MatrixFormat {
    Bf16,
    Mxfp8,
    Nvfp4,
}

#[derive(Debug, Deserialize)]
struct QuantizationAllocationFile {
    formats: BTreeMap<String, String>,
}

/// Validated Dory 2.0 (`Dory2ForCausalLM`) checkpoint configuration.
#[derive(Clone, Debug, Deserialize)]
pub struct Dory2Config {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub tie_word_embeddings: bool,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub hidden_act: String,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_num_householder: usize,
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    pub n_recurrent_loops: usize,
    pub loop_conditioning_hidden_size: usize,
    pub loop_conditioning_max_loops: usize,
    pub loop_adapter_rank: usize,
    pub loop_input_mixing: bool,
    pub layer_types: Vec<String>,
    #[serde(default = "default_kv_mode")]
    pub recurrent_kv_cache_mode: String,
    #[serde(default)]
    pub per_tensor_quantization: Option<Dory2PerTensorQuantization>,
}

fn default_kv_mode() -> String {
    "per_loop".to_string()
}

impl Dory2Config {
    /// Loads and validates `config.json`, applying optional CLI overrides.
    pub fn load(
        root: &Path,
        loops_override: Option<usize>,
        kv_mode_override: Option<Dory2KvCacheMode>,
    ) -> Result<Self> {
        let bytes = std::fs::read(root.join("config.json")).map_err(|e| invalid(e.to_string()))?;
        let mut config: Self =
            serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
        if let Some(loops) = loops_override {
            config.n_recurrent_loops = loops;
        }
        if let Some(mode) = kv_mode_override {
            config.recurrent_kv_cache_mode = mode.as_str().to_string();
        }
        config.validate()?;
        Ok(config)
    }

    /// Validates architecture invariants and dimensions supported by the CUDA kernels.
    pub fn validate(&self) -> Result<()> {
        if self.model_type != "dory2" {
            return Err(invalid(format!(
                "expected model_type \"dory2\", got {:?}",
                self.model_type
            )));
        }
        if self.tie_word_embeddings {
            return Err(invalid("Dory 2.0 requires untied embeddings"));
        }
        if self.hidden_act != "relu2" || !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0
        {
            return Err(invalid("Dory 2.0 requires relu2 and positive rms_norm_eps"));
        }
        if self.n_recurrent_layers == 0
            || self
                .n_input_layers
                .checked_add(self.n_recurrent_layers)
                .and_then(|n| n.checked_add(self.n_output_layers))
                != Some(self.num_hidden_layers)
            || self.layer_types.len() != self.num_hidden_layers
        {
            return Err(invalid("invalid Dory 2.0 layer partitions"));
        }
        if !(1..=4).contains(&self.n_recurrent_loops) {
            return Err(invalid(format!(
                "n_recurrent_loops must be in 1..=4, got {}",
                self.n_recurrent_loops
            )));
        }
        let _ = self.kv_cache_mode()?;
        if self.head_dim != 128
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || self.num_attention_heads > 64
        {
            return Err(invalid("unsupported attention geometry for Dory 2.0"));
        }
        if self.linear_key_head_dim != 64
            || self.linear_value_head_dim != 32
            || self.linear_conv_kernel_dim != 4
            || self.linear_num_householder == 0
            || self.linear_num_key_heads == 0
            || self.linear_num_value_heads == 0
            || !self
                .linear_num_value_heads
                .is_multiple_of(self.linear_num_key_heads)
        {
            return Err(invalid(
                "unsupported Gated DeltaProduct geometry (requires K=64, V=32, conv=4)",
            ));
        }
        if self.hidden_size == 0
            || !self.hidden_size.is_multiple_of(32)
            || self.intermediate_size == 0
            || !self.intermediate_size.is_multiple_of(32)
            || self.vocab_size == 0
            || !self.vocab_size.is_multiple_of(16)
            || self.vocab_size > u32::MAX as usize
            || self.max_position_embeddings == 0
            || self.loop_conditioning_hidden_size == 0
            || !self.loop_conditioning_hidden_size.is_multiple_of(2)
            || self.loop_conditioning_max_loops == 0
            || (self.loop_adapter_rank != 0 && !self.loop_adapter_rank.is_multiple_of(32))
        {
            return Err(invalid(
                "unsupported Dory 2.0 hidden/vocab/conditioning dimensions",
            ));
        }
        for kind in &self.layer_types {
            let _ = parse_layer_kind(kind)?;
        }
        if let Some(quant) = &self.per_tensor_quantization
            && (quant.version != 1 || quant.allocation.is_empty())
        {
            return Err(invalid(
                "per_tensor_quantization requires version 1 and an allocation filename",
            ));
        }
        Ok(())
    }

    /// Parsed attention KV cache mode across recurrent loops.
    pub fn kv_cache_mode(&self) -> Result<Dory2KvCacheMode> {
        Dory2KvCacheMode::parse(&self.recurrent_kv_cache_mode)
    }

    /// Parsed layer kinds for all `num_hidden_layers` physical layers.
    pub fn layer_kinds(&self) -> Result<Vec<Dory2LayerKind>> {
        self.layer_types
            .iter()
            .map(|s| parse_layer_kind(s))
            .collect()
    }

    /// GDP total value dimension (`linear_num_value_heads * linear_value_head_dim`).
    pub fn gdp_value_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// GDP total key dimension (`linear_num_key_heads * linear_key_head_dim`).
    pub fn gdp_key_dim(&self) -> usize {
        self.linear_num_key_heads * self.linear_key_head_dim
    }

    /// GDP causal convolution channel width (`M * V_dim + (M + 1) * K_dim`).
    pub fn gdp_conv_dim(&self) -> usize {
        let m = self.linear_num_householder;
        m * self.gdp_value_dim() + (m + 1) * self.gdp_key_dim()
    }

    /// Loads per-matrix quantization formats if `per_tensor_quantization` is configured.
    pub fn load_quantization_formats(
        &self,
        root: &Path,
    ) -> Result<Option<BTreeMap<String, Dory2MatrixFormat>>> {
        let Some(quant) = &self.per_tensor_quantization else {
            return Ok(None);
        };
        let bytes = std::fs::read(root.join(&quant.allocation))
            .map_err(|e| invalid(format!("read {}: {e}", quant.allocation)))?;
        let file: QuantizationAllocationFile =
            serde_json::from_slice(&bytes).map_err(|e| invalid(e.to_string()))?;
        let mut formats = BTreeMap::new();
        for (name, fmt) in file.formats {
            let parsed = match fmt.as_str() {
                "BF16" => Dory2MatrixFormat::Bf16,
                "MXFP8" => Dory2MatrixFormat::Mxfp8,
                "NVFP4" => Dory2MatrixFormat::Nvfp4,
                other => {
                    return Err(invalid(format!(
                        "unsupported quantization format {other:?} for {name}"
                    )));
                }
            };
            formats.insert(name, parsed);
        }
        Ok(Some(formats))
    }
}

fn parse_layer_kind(kind: &str) -> Result<Dory2LayerKind> {
    match kind {
        "linear_attention" => Ok(Dory2LayerKind::LinearAttention),
        "full_attention" => Ok(Dory2LayerKind::FullAttention),
        "mlp" => Ok(Dory2LayerKind::Mlp),
        other => Err(invalid(format!("unknown Dory 2.0 layer type {other:?}"))),
    }
}

pub(super) fn invalid(detail: impl Into<String>) -> Error {
    Error::Format {
        label: "Dory2",
        detail: detail.into(),
    }
}
