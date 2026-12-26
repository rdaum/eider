//! Configuration and YaRN rotary schedule for Nemotron 3.5 Decision.

use eider_cuda::{Error, Result};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::path::Path;

/// Hugging Face architecture name identifying Nemotron 3.5 Decision checkpoints.
pub const NEMOTRON_DECISION_ARCHITECTURE: &str = "NemotronForDecision";

/// Attention layout used when answering one decision request.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NemotronDecisionAttentionLayout {
    /// Accuracy mode: each question gets an independent bidirectional read of
    /// `[state, question]`.
    #[default]
    StateSeesOwnQuestion,
    /// Throughput mode: the shared state attends only to itself and each
    /// question attends bidirectionally to `[state, own_question]`.
    StateSeesNoQuestions,
}

#[derive(Clone, Debug, Deserialize)]
struct RawModelConfig {
    model_type: String,
    #[serde(default)]
    architectures: Vec<String>,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    vocab_size: usize,
    rms_norm_eps: f32,
    max_position_embeddings: usize,
    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    mlp_bias: bool,
    #[serde(default)]
    sliding_window: Option<usize>,
    #[serde(default)]
    is_causal: Option<bool>,
    rope_parameters: RawRopeParameters,
}

#[derive(Clone, Debug, Deserialize)]
struct RawRopeParameters {
    rope_type: String,
    rope_theta: f64,
    #[serde(default)]
    factor: Option<f64>,
    #[serde(default)]
    beta_fast: Option<f64>,
    #[serde(default)]
    beta_slow: Option<f64>,
    #[serde(default)]
    mscale: Option<f64>,
    #[serde(default)]
    mscale_all_dim: Option<f64>,
    #[serde(default)]
    original_max_position_embeddings: Option<usize>,
    #[serde(default)]
    llama_4_scaling_beta: Option<f64>,
    #[serde(default = "default_true")]
    truncate: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Deserialize)]
struct RawDecisionJson {
    labels: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    temperature: BTreeMap<String, f32>,
    #[serde(default = "default_noul_options")]
    noul_options: Vec<String>,
    #[serde(default = "default_max_candidates_per_read")]
    max_candidates_per_read: usize,
    #[serde(default = "default_max_questions")]
    max_questions: usize,
    #[serde(default = "default_max_input_tokens")]
    max_input_tokens: usize,
    #[serde(default = "default_readout_token_id")]
    readout_token_id: u32,
    #[serde(default)]
    state_end_token_id: Option<u32>,
    #[serde(default)]
    decision_attention_layout: NemotronDecisionAttentionLayout,
}

fn default_noul_options() -> Vec<String> {
    vec!["false".to_string(), "true".to_string()]
}

fn default_max_candidates_per_read() -> usize {
    1024
}

fn default_max_questions() -> usize {
    512
}

fn default_max_input_tokens() -> usize {
    131_072
}

fn default_readout_token_id() -> u32 {
    100
}

/// Validated Nemotron 3.5 Decision backbone and decision-head configuration.
#[derive(Clone, Debug)]
pub struct NemotronDecisionConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub rope_inv_freq: Vec<f32>,
    pub rope_attention_scaling: f32,
    pub llama4_scaling_beta: f32,
    pub original_max_position_embeddings: usize,
    pub readout_token_id: u32,
    pub state_end_token_id: u32,
    pub max_candidates_per_read: usize,
    pub max_questions: usize,
    pub max_input_tokens: usize,
    pub choice_temperature: f32,
    pub score_temperature: f32,
    pub noul_temperature: f32,
    pub attention_layout: NemotronDecisionAttentionLayout,
}

pub(crate) fn invalid(detail: impl Into<String>) -> Error {
    Error::Format {
        label: "Nemotron 3.5 Decision",
        detail: detail.into(),
    }
}

impl NemotronDecisionConfig {
    /// Reads and validates `config.json` and `decision.json` from `model_dir`.
    pub fn load(
        model_dir: &Path,
        layout_override: Option<NemotronDecisionAttentionLayout>,
    ) -> Result<Self> {
        let config_path = model_dir.join("config.json");
        let config_text = std::fs::read_to_string(&config_path)
            .map_err(|error| invalid(format!("read {}: {error}", config_path.display())))?;
        let raw: RawModelConfig = serde_json::from_str(&config_text)
            .map_err(|error| invalid(format!("parse {}: {error}", config_path.display())))?;

        let decision_path = model_dir.join("decision.json");
        let decision_text = std::fs::read_to_string(&decision_path)
            .map_err(|error| invalid(format!("read {}: {error}", decision_path.display())))?;
        let decision: RawDecisionJson = serde_json::from_str(&decision_text)
            .map_err(|error| invalid(format!("parse {}: {error}", decision_path.display())))?;

        Self::from_raw(raw, decision, layout_override)
    }

    fn from_raw(
        raw: RawModelConfig,
        decision: RawDecisionJson,
        layout_override: Option<NemotronDecisionAttentionLayout>,
    ) -> Result<Self> {
        if raw.model_type != "ministral3"
            || !raw
                .architectures
                .iter()
                .any(|name| name == NEMOTRON_DECISION_ARCHITECTURE)
        {
            return Err(invalid(format!(
                "expected ministral3 / {NEMOTRON_DECISION_ARCHITECTURE}, got {:?} / {:?}",
                raw.model_type, raw.architectures
            )));
        }
        if raw.head_dim != 128 {
            return Err(invalid(format!(
                "unsupported head_dim {}; expected 128",
                raw.head_dim
            )));
        }
        if raw.num_hidden_layers == 0
            || raw.num_attention_heads == 0
            || raw.num_key_value_heads == 0
            || !raw
                .num_attention_heads
                .is_multiple_of(raw.num_key_value_heads)
            || raw.hidden_size != raw.num_attention_heads * raw.head_dim
        {
            return Err(invalid("inconsistent attention or hidden dimensions"));
        }
        if raw.hidden_act.as_deref().unwrap_or("silu") != "silu"
            || raw.attention_bias
            || raw.mlp_bias
            || raw.sliding_window.is_some()
            || raw.is_causal == Some(true)
        {
            return Err(invalid(
                "unsupported Ministral 3 decision activation, bias, sliding window, or causal mode",
            ));
        }
        if decision.noul_options != ["false", "true"] {
            return Err(invalid(
                "decision.json noul_options must be [\"false\", \"true\"]",
            ));
        }
        let state_end_token_id = decision
            .state_end_token_id
            .ok_or_else(|| invalid("decision.json requires state_end_token_id"))?;
        if state_end_token_id == decision.readout_token_id
            || decision.readout_token_id as usize >= raw.vocab_size
            || state_end_token_id as usize >= raw.vocab_size
        {
            return Err(invalid("invalid readout_token_id or state_end_token_id"));
        }
        for kind in ["choice", "score", "noul"] {
            if decision.labels.get(kind).is_none_or(|v| v.len() < 2) {
                return Err(invalid(format!(
                    "decision.json is missing valid labels for {kind:?}"
                )));
            }
        }
        let temp = |kind: &str| -> Result<f32> {
            let t = decision.temperature.get(kind).copied().unwrap_or(1.0);
            if !t.is_finite() || t <= 0.0 {
                return Err(invalid(format!("invalid temperature {t} for {kind:?}")));
            }
            Ok(t)
        };

        let (rope_inv_freq, rope_attention_scaling, orig_max_pos) = compute_rope_parameters(
            &raw.rope_parameters,
            raw.head_dim,
            raw.max_position_embeddings,
        )?;

        let llama4_scaling_beta = raw.rope_parameters.llama_4_scaling_beta.unwrap_or(0.0) as f32;

        Ok(Self {
            hidden_size: raw.hidden_size,
            intermediate_size: raw.intermediate_size,
            num_hidden_layers: raw.num_hidden_layers,
            num_attention_heads: raw.num_attention_heads,
            num_key_value_heads: raw.num_key_value_heads,
            head_dim: raw.head_dim,
            vocab_size: raw.vocab_size,
            rms_norm_eps: raw.rms_norm_eps,
            max_position_embeddings: raw.max_position_embeddings,
            rope_inv_freq,
            rope_attention_scaling,
            llama4_scaling_beta,
            original_max_position_embeddings: orig_max_pos,
            readout_token_id: decision.readout_token_id,
            state_end_token_id,
            max_candidates_per_read: decision.max_candidates_per_read,
            max_questions: decision.max_questions,
            max_input_tokens: decision.max_input_tokens.min(raw.max_position_embeddings),
            choice_temperature: temp("choice")?,
            score_temperature: temp("score")?,
            noul_temperature: temp("noul")?,
            attention_layout: layout_override.unwrap_or(decision.decision_attention_layout),
        })
    }
}

/// Computes inverse frequencies matching Transformers' `_compute_yarn_parameters`
/// (or standard RoPE when `rope_type == "default"`).
fn compute_rope_parameters(
    rope: &RawRopeParameters,
    head_dim: usize,
    max_position_embeddings: usize,
) -> Result<(Vec<f32>, f32, usize)> {
    let half = head_dim / 2;
    let base = rope.rope_theta;
    if !base.is_finite() || base <= 0.0 {
        return Err(invalid("rope_theta must be positive and finite"));
    }
    if rope.rope_type == "default" {
        let inv_freq = (0..half)
            .map(|i| (1.0 / base.powf((2 * i) as f64 / head_dim as f64)) as f32)
            .collect();
        return Ok((inv_freq, 1.0, max_position_embeddings));
    }
    if rope.rope_type != "yarn" {
        return Err(invalid(format!(
            "unsupported rope_type {:?}",
            rope.rope_type
        )));
    }
    let orig_max = rope
        .original_max_position_embeddings
        .ok_or_else(|| invalid("YaRN RoPE requires original_max_position_embeddings"))?;
    let factor = rope
        .factor
        .unwrap_or(max_position_embeddings as f64 / orig_max as f64);
    let beta_fast = rope.beta_fast.unwrap_or(32.0);
    let beta_slow = rope.beta_slow.unwrap_or(1.0);
    let get_mscale = |scale: f64, mscale: f64| -> f64 {
        if scale <= 1.0 {
            1.0
        } else {
            0.1 * mscale * scale.ln() + 1.0
        }
    };
    let attention_scaling = match (rope.mscale, rope.mscale_all_dim) {
        (Some(m), Some(ma)) if m != 0.0 && ma != 0.0 => {
            get_mscale(factor, m) / get_mscale(factor, ma)
        }
        _ => get_mscale(factor, 1.0),
    };

    let find_correction_dim = |num_rotations: f64| -> f64 {
        (head_dim as f64 * (orig_max as f64 / (num_rotations * 2.0 * PI)).ln()) / (2.0 * base.ln())
    };
    let mut low = find_correction_dim(beta_fast);
    let mut high = find_correction_dim(beta_slow);
    if rope.truncate {
        low = low.floor();
        high = high.ceil();
    }
    low = low.max(0.0);
    high = high.min((head_dim - 1) as f64);
    if (high - low).abs() < f64::EPSILON {
        high += 0.001;
    }

    let mut inv_freq = Vec::with_capacity(half);
    for i in 0..half {
        let pos_freq = base.powf((2 * i) as f64 / head_dim as f64);
        let inv_extrap = 1.0 / pos_freq;
        let inv_interp = 1.0 / (factor * pos_freq);
        let ramp = ((i as f64 - low) / (high - low)).clamp(0.0, 1.0);
        let extrap_factor = 1.0 - ramp;
        let value = inv_interp * (1.0 - extrap_factor) + inv_extrap * extrap_factor;
        inv_freq.push(value as f32);
    }

    Ok((inv_freq, attention_scaling as f32, orig_max))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yarn_inv_freq_matches_transformers_ministral3() {
        let rope = RawRopeParameters {
            rope_type: "yarn".to_string(),
            rope_theta: 5_000_000.0,
            factor: Some(16.0),
            beta_fast: Some(32.0),
            beta_slow: Some(1.0),
            mscale: Some(1.0),
            mscale_all_dim: Some(1.0),
            original_max_position_embeddings: Some(16_384),
            llama_4_scaling_beta: Some(0.1),
            truncate: true,
        };
        let (inv_freq, scale, orig_max) = compute_rope_parameters(&rope, 128, 262_144).unwrap();
        assert_eq!(inv_freq.len(), 64);
        assert!((scale - 1.0).abs() < 1e-6);
        assert_eq!(orig_max, 16_384);
        // i=0 is in the extrapolation zone (low > 0), so inv_freq[0] == 1.0.
        assert!((inv_freq[0] - 1.0).abs() < 1e-6);
        // High dimensions are interpolated by factor 16.
        let expected_last = (1.0 / (16.0 * 5_000_000.0_f64.powf(126.0 / 128.0))) as f32;
        assert!(
            (inv_freq[63] - expected_last).abs() < 1e-10,
            "last={} expected={expected_last}",
            inv_freq[63]
        );
    }
}
