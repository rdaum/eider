//! Nemotron 3.5 Decision (Ministral 3 bidirectional) model loader and GPU
//! execution runtime.
//!
//! Supports both the ModelOpt mixed NVFP4 + FP8 checkpoint
//! (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`) and the BF16 checkpoint
//! (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`), executing both
//! `state_sees_own_question` (accuracy mode) and `state_sees_no_questions`
//! (shared-state throughput mode) via non-causal FlashAttention-2 with bounded
//! LRU prefix caching and per-geometry CUDA graph replay.

mod config;
use config::invalid;
pub use config::{
    NEMOTRON_DECISION_ARCHITECTURE, NemotronDecisionAttentionLayout, NemotronDecisionConfig,
};
mod prefix;
pub use prefix::NemotronDecisionPrefixCache;

use eider_cuda::nemotron_decision::{self as kernels, NemotronDecisionBranchPlan};
use eider_cuda::{
    Bf16TnMatmulPlan, CublasLt, CudaGraphExec, CudaStream, DeviceBuffer, Fp4TnMatmulPlan,
    Fp8TnMatmulPlan, GemmShape, ModelOptCublasLtWeight, Nvfp4Matrix, Nvfp4TnInputs, Result,
    bf16_linear_logits_f32_batch_into_on_stream, quantize_fp8_e4m3_f32_prefix_into_on_stream,
    quantize_nvfp4_col_major_f32_device_into_on_stream,
};
use eider_format::ModelOptCheckpoint;
use eider_runtime::decision::DecisionPromptCompiler;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

const PROJECTION_CHUNK_ROWS: usize = 1024;
const PLAN_CACHE_LIMIT: usize = 128;
const EXECUTION_CACHE_LIMIT: usize = 8;

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);

struct ProjectionPlans {
    hidden_size: usize,
    plan_epoch: u64,
    cublas_workspace: Rc<DeviceBuffer<u8>>,
    bf16_plans: HashMap<(usize, usize, usize), Bf16TnMatmulPlan>,
    fp8_plans: HashMap<(usize, usize, usize), Fp8TnMatmulPlan>,
    fp4_plans: HashMap<(usize, usize, usize), Fp4TnMatmulPlan>,
    fp8_input: DeviceBuffer<u8>,
    nvfp4_hidden: Nvfp4Matrix,
    nvfp4_ffn: Nvfp4Matrix,
}

impl ProjectionPlans {
    fn new(hidden_size: usize, intermediate_size: usize, chunk_rows: usize) -> Result<Self> {
        Ok(Self {
            hidden_size,
            plan_epoch: 0,
            cublas_workspace: Rc::new(DeviceBuffer::zeroed(16 << 20)?),
            bf16_plans: HashMap::new(),
            fp8_plans: HashMap::new(),
            fp4_plans: HashMap::new(),
            fp8_input: DeviceBuffer::zeroed(chunk_rows * intermediate_size.max(hidden_size))?,
            nvfp4_hidden: Nvfp4Matrix::zeroed_col_major(hidden_size, chunk_rows)?,
            nvfp4_ffn: Nvfp4Matrix::zeroed_col_major(intermediate_size, chunk_rows)?,
        })
    }

    fn device_bytes(&self) -> usize {
        self.cublas_workspace.device_bytes()
            + self.fp8_input.device_bytes()
            + self.nvfp4_hidden.device_bytes()
            + self.nvfp4_ffn.device_bytes()
    }
}

enum ProjectionLinear {
    Bf16 {
        weight: DeviceBuffer<u16>,
        out_features: usize,
        in_features: usize,
    },
    Fp8 {
        weight: DeviceBuffer<u8>,
        weight_scale: f32,
        input_scale: f32,
        out_features: usize,
        in_features: usize,
    },
    Nvfp4 {
        weight: ModelOptCublasLtWeight,
        out_features: usize,
        in_features: usize,
    },
}

impl ProjectionLinear {
    fn load(
        cp: &ModelOptCheckpoint,
        prefix: &str,
        out_features: usize,
        in_features: usize,
    ) -> Result<Self> {
        let weight_name = format!("{prefix}.weight");
        let info = cp.tensor_info(&weight_name)?;
        match info.dtype.as_str() {
            "BF16" => {
                let weight = read_bf16_tensor(cp, &weight_name, &[out_features, in_features])?;
                Ok(Self::Bf16 {
                    weight,
                    out_features,
                    in_features,
                })
            }
            "F8_E4M3" => {
                let w = cp.load_fp8_linear(prefix)?;
                let input_scale = w.input_scale.ok_or_else(|| {
                    invalid(format!("FP8 projection {prefix} is missing input_scale"))
                })?;
                if (w.out_features, w.in_features) != (out_features, in_features)
                    || !w.weight_scale.is_finite()
                    || !input_scale.is_finite()
                    || input_scale <= 0.0
                {
                    return Err(invalid(format!("invalid FP8 projection {prefix}")));
                }
                Ok(Self::Fp8 {
                    weight: DeviceBuffer::from_host(&w.weight)?,
                    weight_scale: w.weight_scale,
                    input_scale,
                    out_features,
                    in_features,
                })
            }
            "U8" => {
                let w = cp.load_nvfp4_linear(prefix)?;
                if (w.out_features, w.in_features) != (out_features, in_features)
                    || !w.weight_scale_2.is_finite()
                    || w.weight_scale_2 <= 0.0
                {
                    return Err(invalid(format!("invalid NVFP4 projection {prefix}")));
                }
                Ok(Self::Nvfp4 {
                    weight: ModelOptCublasLtWeight::from_modelopt(&w)?,
                    out_features,
                    in_features,
                })
            }
            other => Err(invalid(format!(
                "unsupported weight dtype {other:?} for {prefix}"
            ))),
        }
    }

    fn is_bf16(&self) -> bool {
        matches!(self, Self::Bf16 { .. })
    }

    /// True when `self` and `other` quantize the same input buffer identically
    /// (same format, input width, and calibrated `input_scale`), allowing
    /// sibling projections (`q/k/v`, `gate/up`) to quantize once per chunk.
    fn shares_quantized_input_with(&self, other: &Self) -> bool {
        match (self, other) {
            (
                Self::Fp8 {
                    input_scale: a,
                    in_features: in_a,
                    ..
                },
                Self::Fp8 {
                    input_scale: b,
                    in_features: in_b,
                    ..
                },
            ) => in_a == in_b && a.to_bits() == b.to_bits(),
            (
                Self::Nvfp4 {
                    weight: a,
                    in_features: in_a,
                    ..
                },
                Self::Nvfp4 {
                    weight: b,
                    in_features: in_b,
                    ..
                },
            ) => in_a == in_b && a.input_scale().to_bits() == b.input_scale().to_bits(),
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &self,
        x_f32: &DeviceBuffer<f32>,
        x_bf16: (&DeviceBuffer<u16>, usize),
        out_f32: &mut DeviceBuffer<f32>,
        rows: usize,
        reuse_quantized_input: bool,
        plans: &mut ProjectionPlans,
        lt: &CublasLt,
        stream: &CudaStream,
    ) -> Result<()> {
        match self {
            Self::Bf16 {
                weight,
                out_features,
                in_features,
            } => {
                let (bf16_buf, bf16_offset) = x_bf16;
                let key = (rows, *out_features, *in_features);
                if !plans.bf16_plans.contains_key(&key) {
                    if plans.bf16_plans.len() >= PLAN_CACHE_LIMIT {
                        stream.synchronize()?;
                        plans.bf16_plans.clear();
                        plans.plan_epoch = plans.plan_epoch.wrapping_add(1);
                    }
                    plans.bf16_plans.insert(
                        key,
                        Bf16TnMatmulPlan::new_with_workspace(
                            lt,
                            GemmShape::new(*out_features, rows, *in_features),
                            Rc::clone(&plans.cublas_workspace),
                        )?,
                    );
                }
                plans.bf16_plans[&key].run_offsets_on_stream(
                    lt,
                    weight,
                    0,
                    bf16_buf,
                    bf16_offset,
                    out_f32.output(),
                    0,
                    stream,
                )
            }
            Self::Fp8 {
                weight,
                weight_scale,
                input_scale,
                out_features,
                in_features,
            } => {
                if !reuse_quantized_input {
                    quantize_fp8_e4m3_f32_prefix_into_on_stream(
                        x_f32,
                        plans.fp8_input.output(),
                        rows * *in_features,
                        *input_scale,
                        stream,
                    )?;
                }
                let key = (rows, *out_features, *in_features);
                if !plans.fp8_plans.contains_key(&key) {
                    if plans.fp8_plans.len() >= PLAN_CACHE_LIMIT {
                        stream.synchronize()?;
                        plans.fp8_plans.clear();
                        plans.plan_epoch = plans.plan_epoch.wrapping_add(1);
                    }
                    plans.fp8_plans.insert(
                        key,
                        Fp8TnMatmulPlan::new(
                            lt,
                            GemmShape::new(*out_features, rows, *in_features),
                            8 << 20,
                        )?,
                    );
                }
                plans.fp8_plans[&key].run_with_alpha_on_stream(
                    lt,
                    weight,
                    &plans.fp8_input,
                    out_f32.output(),
                    *weight_scale * *input_scale,
                    stream,
                )
            }
            Self::Nvfp4 {
                weight,
                out_features,
                in_features,
            } => {
                let activation = if *in_features == plans.hidden_size {
                    &mut plans.nvfp4_hidden
                } else {
                    &mut plans.nvfp4_ffn
                };
                activation.cols = rows;
                if !reuse_quantized_input {
                    quantize_nvfp4_col_major_f32_device_into_on_stream(
                        *in_features,
                        rows,
                        x_f32,
                        activation,
                        weight.input_scale(),
                        stream,
                    )?;
                }
                let key = (rows, *out_features, *in_features);
                if !plans.fp4_plans.contains_key(&key) {
                    if plans.fp4_plans.len() >= PLAN_CACHE_LIMIT {
                        stream.synchronize()?;
                        plans.fp4_plans.clear();
                        plans.plan_epoch = plans.plan_epoch.wrapping_add(1);
                    }
                    plans.fp4_plans.insert(
                        key,
                        Fp4TnMatmulPlan::new_f32_output_for_shape(
                            lt,
                            GemmShape::new(*out_features, rows, *in_features),
                            Nvfp4TnInputs::new(weight.matrix(), activation),
                            8 << 20,
                        )?,
                    );
                }
                plans.fp4_plans[&key].run_with_alpha_beta_f32_inout_buffer_on_stream(
                    lt,
                    Nvfp4TnInputs::new(weight.matrix(), activation),
                    out_f32.inout(),
                    weight.matmul_alpha(),
                    0.0,
                    stream,
                )
            }
        }
    }
}

struct Layer {
    input_layernorm: DeviceBuffer<u16>,
    post_attention_layernorm: DeviceBuffer<u16>,
    q_proj: ProjectionLinear,
    k_proj: ProjectionLinear,
    v_proj: ProjectionLinear,
    o_proj: ProjectionLinear,
    gate_proj: ProjectionLinear,
    up_proj: ProjectionLinear,
    down_proj: ProjectionLinear,
    needs_attn_bf16_norm: bool,
    needs_mlp_bf16_norm: bool,
    k_reuses_q_quant: bool,
    v_reuses_k_quant: bool,
    up_reuses_gate_quant: bool,
}

pub(super) struct LayerKv {
    pub(super) key: DeviceBuffer<u16>,
    pub(super) value: DeviceBuffer<u16>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum WaveKind {
    OwnQuestion,
    SharedState,
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct ExecutionKey {
    kind: WaveKind,
    prefix: usize,
    lengths: Vec<usize>,
    include_prefix: bool,
}

struct WaveExecution {
    key: ExecutionKey,
    // Drop captured graph before the plan buffers it references.
    graph: Option<CudaGraphExec>,
    plan: Option<NemotronDecisionBranchPlan>,
    warmed: bool,
}

/// Resident Nemotron 3.5 Decision weights and compact label readout head.
pub struct NemotronDecisionModel {
    model_id: u64,
    config: NemotronDecisionConfig,
    pub(super) stream: CudaStream,
    lt: CublasLt,
    embedding: DeviceBuffer<u16>,
    norm: DeviceBuffer<u16>,
    inv_freq: DeviceBuffer<f32>,
    label_token_ids: Vec<u32>,
    label_index_by_token: HashMap<u32, usize>,
    label_head: DeviceBuffer<u16>,
    layers: Vec<Layer>,
}

/// Reusable GPU scratch, retained wave graphs/plans, and shared-state KV cache.
pub struct NemotronDecisionWorkspace {
    // Captured graphs reference buffers below; keep them first so they drop first.
    executions: Vec<WaveExecution>,
    execution_epoch: (u64, u64),
    buffer_epoch: u64,
    model_id: u64,
    hidden_size: usize,
    q_width: usize,
    pub(super) kv_width: usize,
    pub(super) num_layers: usize,
    num_attention_heads: usize,
    num_labels: usize,
    chunk_rows: usize,
    seq_capacity: usize,
    kv_capacity: usize,
    cached_prefix_tokens: Vec<u32>,
    plans: ProjectionPlans,
    // Chunk-sized projection scratch (bounded regardless of total sequence length).
    norm_f32: DeviceBuffer<f32>,
    norm_bf16: DeviceBuffer<u16>,
    q_chunk_f32: DeviceBuffer<f32>,
    k_chunk_f32: DeviceBuffer<f32>,
    v_chunk_f32: DeviceBuffer<f32>,
    o_chunk_f32: DeviceBuffer<f32>,
    gate_chunk_f32: DeviceBuffer<f32>,
    up_chunk_f32: DeviceBuffer<f32>,
    mlp_mid_f32: DeviceBuffer<f32>,
    mlp_mid_bf16: DeviceBuffer<u16>,
    // Full-wave BF16 activation buffers (resized on demand up to max_input_tokens).
    tokens: DeviceBuffer<u32>,
    position_ids: DeviceBuffer<u32>,
    scale_position_ids: DeviceBuffer<u32>,
    cu_seqlens: DeviceBuffer<i32>,
    marks: DeviceBuffer<u32>,
    hidden: DeviceBuffer<u16>,
    q_full: DeviceBuffer<u16>,
    k_full: DeviceBuffer<u16>,
    v_full: DeviceBuffer<u16>,
    attn_out: DeviceBuffer<u16>,
    lse: DeviceBuffer<f32>,
    // Readout scratch.
    readout_f32: DeviceBuffer<f32>,
    logits_f32: DeviceBuffer<f32>,
    // Paged KV cache for state_sees_no_questions.
    pub(super) kv_layers: Vec<LayerKv>,
}

impl NemotronDecisionModel {
    /// Loads a Nemotron 3.5 Decision checkpoint (mixed NVFP4+FP8 or BF16).
    pub fn load(
        model_dir: &Path,
        layout_override: Option<NemotronDecisionAttentionLayout>,
    ) -> Result<Self> {
        let config = NemotronDecisionConfig::load(model_dir, layout_override)?;
        let compiler = DecisionPromptCompiler::from_model_dir(model_dir)
            .map_err(|error| invalid(format!("load decision labels: {error}")))?;
        let label_token_ids = compiler
            .labels()
            .iter()
            .map(|(_, id)| *id)
            .collect::<Vec<_>>();
        let label_index_by_token = label_token_ids
            .iter()
            .enumerate()
            .map(|(idx, &id)| (id, idx))
            .collect::<HashMap<_, _>>();

        let cp = ModelOptCheckpoint::open(model_dir)?;
        let stream = CudaStream::new_non_blocking()?;
        let lt = CublasLt::new()?;

        let h = config.hidden_size;
        let f = config.intermediate_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;

        let embedding =
            read_bf16_tensor(&cp, "model.embed_tokens.weight", &[config.vocab_size, h])?;
        let norm = read_bf16_tensor(&cp, "model.norm.weight", &[h])?;
        let label_head = read_bf16_rows(
            &cp,
            "lm_head.weight",
            config.vocab_size,
            h,
            &label_token_ids,
        )?;
        let inv_freq = DeviceBuffer::from_host(&config.rope_inv_freq)?;

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for i in 0..config.num_hidden_layers {
            let base = format!("model.layers.{i}");
            let input_layernorm =
                read_bf16_tensor(&cp, &format!("{base}.input_layernorm.weight"), &[h])?;
            let post_attention_layernorm = read_bf16_tensor(
                &cp,
                &format!("{base}.post_attention_layernorm.weight"),
                &[h],
            )?;
            let q_proj =
                ProjectionLinear::load(&cp, &format!("{base}.self_attn.q_proj"), q_dim, h)?;
            let k_proj =
                ProjectionLinear::load(&cp, &format!("{base}.self_attn.k_proj"), kv_dim, h)?;
            let v_proj =
                ProjectionLinear::load(&cp, &format!("{base}.self_attn.v_proj"), kv_dim, h)?;
            let o_proj =
                ProjectionLinear::load(&cp, &format!("{base}.self_attn.o_proj"), h, q_dim)?;
            let gate_proj = ProjectionLinear::load(&cp, &format!("{base}.mlp.gate_proj"), f, h)?;
            let up_proj = ProjectionLinear::load(&cp, &format!("{base}.mlp.up_proj"), f, h)?;
            let down_proj = ProjectionLinear::load(&cp, &format!("{base}.mlp.down_proj"), h, f)?;
            let needs_attn_bf16_norm = q_proj.is_bf16() || k_proj.is_bf16() || v_proj.is_bf16();
            let needs_mlp_bf16_norm = gate_proj.is_bf16() || up_proj.is_bf16();
            let k_reuses_q_quant = k_proj.shares_quantized_input_with(&q_proj);
            let v_reuses_k_quant = v_proj.shares_quantized_input_with(&k_proj);
            let up_reuses_gate_quant = up_proj.shares_quantized_input_with(&gate_proj);
            layers.push(Layer {
                input_layernorm,
                post_attention_layernorm,
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
                needs_attn_bf16_norm,
                needs_mlp_bf16_norm,
                k_reuses_q_quant,
                v_reuses_k_quant,
                up_reuses_gate_quant,
            });
        }

        let model_id = NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            model_id,
            config,
            stream,
            lt,
            embedding,
            norm,
            inv_freq,
            label_token_ids,
            label_index_by_token,
            label_head,
            layers,
        })
    }

    pub(super) fn model_id(&self) -> u64 {
        self.model_id
    }

    pub(super) fn check_workspace(&self, ws: &NemotronDecisionWorkspace) -> Result<()> {
        if ws.model_id != self.model_id {
            return Err(invalid(
                "NemotronDecisionWorkspace belongs to a different NemotronDecisionModel instance",
            ));
        }
        Ok(())
    }

    /// Creates a bounded LRU shared-state prefix cache bound to this model instance.
    pub fn new_prefix_cache(&self, budget: usize) -> NemotronDecisionPrefixCache {
        NemotronDecisionPrefixCache::new(self, budget)
    }

    /// Returns the validated checkpoint configuration.
    pub fn config(&self) -> &NemotronDecisionConfig {
        &self.config
    }

    /// Returns the unique label token IDs loaded into the compact readout head.
    pub fn label_token_ids(&self) -> &[u32] {
        &self.label_token_ids
    }

    /// Synchronizes the model's CUDA stream.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()
    }

    /// Allocates reusable scratch for decision forward passes.
    pub fn new_workspace(&self, initial_seq_capacity: usize) -> Result<NemotronDecisionWorkspace> {
        let c = &self.config;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let q_width = c.num_attention_heads * c.head_dim;
        let kv_width = c.num_key_value_heads * c.head_dim;
        let chunk_rows = PROJECTION_CHUNK_ROWS;
        let seq_cap = initial_seq_capacity.max(256);
        let max_readout_batch = c.max_questions.max(64);
        let num_labels = self.label_token_ids.len();

        Ok(NemotronDecisionWorkspace {
            executions: Vec::new(),
            execution_epoch: (0, 0),
            buffer_epoch: 0,
            model_id: self.model_id,
            hidden_size: h,
            q_width,
            kv_width,
            num_layers: c.num_hidden_layers,
            num_attention_heads: c.num_attention_heads,
            num_labels,
            chunk_rows,
            seq_capacity: seq_cap,
            kv_capacity: 0,
            cached_prefix_tokens: Vec::new(),
            plans: ProjectionPlans::new(h, f, chunk_rows)?,
            norm_f32: DeviceBuffer::zeroed(chunk_rows * h)?,
            norm_bf16: DeviceBuffer::zeroed(chunk_rows * h)?,
            q_chunk_f32: DeviceBuffer::zeroed(chunk_rows * q_width)?,
            k_chunk_f32: DeviceBuffer::zeroed(chunk_rows * kv_width)?,
            v_chunk_f32: DeviceBuffer::zeroed(chunk_rows * kv_width)?,
            o_chunk_f32: DeviceBuffer::zeroed(chunk_rows * h)?,
            gate_chunk_f32: DeviceBuffer::zeroed(chunk_rows * f)?,
            up_chunk_f32: DeviceBuffer::zeroed(chunk_rows * f)?,
            mlp_mid_f32: DeviceBuffer::zeroed(chunk_rows * f)?,
            mlp_mid_bf16: DeviceBuffer::zeroed(chunk_rows * f)?,
            tokens: DeviceBuffer::zeroed(seq_cap)?,
            position_ids: DeviceBuffer::zeroed(seq_cap)?,
            scale_position_ids: DeviceBuffer::zeroed(seq_cap)?,
            cu_seqlens: DeviceBuffer::zeroed(max_readout_batch + 2)?,
            marks: DeviceBuffer::zeroed(max_readout_batch)?,
            hidden: DeviceBuffer::zeroed(seq_cap * h)?,
            q_full: DeviceBuffer::zeroed(seq_cap * q_width)?,
            k_full: DeviceBuffer::zeroed(seq_cap * kv_width)?,
            v_full: DeviceBuffer::zeroed(seq_cap * kv_width)?,
            attn_out: DeviceBuffer::zeroed(seq_cap * q_width)?,
            lse: DeviceBuffer::zeroed(seq_cap * c.num_attention_heads)?,
            readout_f32: DeviceBuffer::zeroed(max_readout_batch * h)?,
            logits_f32: DeviceBuffer::zeroed(max_readout_batch * num_labels)?,
            kv_layers: Vec::new(),
        })
    }

    /// Evaluates one wave of independent `[state, question_i]` bidirectional
    /// reads (`state_sees_own_question`), capturing and replaying repeated
    /// geometries as CUDA graphs.
    pub fn score_own_question_wave(
        &self,
        ws: &mut NemotronDecisionWorkspace,
        prefix_tokens: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<Vec<Vec<f32>>> {
        self.check_workspace(ws)?;
        if prefix_tokens.is_empty() || suffixes.is_empty() {
            return Err(invalid(
                "decision wave requires non-empty prefix and suffixes",
            ));
        }
        let batch = suffixes.len();
        let suffix_lens = suffixes.iter().map(|s| s.len()).collect::<Vec<_>>();
        let total_tokens: usize = suffix_lens
            .iter()
            .map(|&len| prefix_tokens.len() + len)
            .sum();
        let max_seqlen = suffix_lens
            .iter()
            .map(|&len| prefix_tokens.len() + len)
            .max()
            .unwrap();
        ws.ensure_seq_capacity(total_tokens, batch)?;

        let mut tokens = Vec::with_capacity(total_tokens);
        let mut positions = Vec::with_capacity(total_tokens);
        let mut cu_seqlens = Vec::with_capacity(batch + 1);
        let mut marks = Vec::with_capacity(batch);
        cu_seqlens.push(0i32);
        for suffix in suffixes {
            let seq_len = prefix_tokens.len() + suffix.len();
            tokens.extend_from_slice(prefix_tokens);
            tokens.extend_from_slice(suffix);
            positions.extend(0..seq_len as u32);
            cu_seqlens.push(tokens.len() as i32);
            marks.push(tokens.len() as u32);
        }

        ws.tokens.copy_prefix_from_host(&tokens)?;
        ws.position_ids.copy_prefix_from_host(&positions)?;
        ws.scale_position_ids.copy_prefix_from_host(&positions)?;
        ws.cu_seqlens.copy_prefix_from_host(&cu_seqlens)?;
        ws.marks.copy_prefix_from_host(&marks)?;

        let key = ExecutionKey {
            kind: WaveKind::OwnQuestion,
            prefix: prefix_tokens.len(),
            lengths: suffix_lens,
            include_prefix: true,
        };
        let mut execution = ws.take_execution(key, || Ok(None))?;
        let epoch_before = ws.current_epoch();
        let outcome = (|| -> Result<()> {
            if execution.graph.is_none() && execution.warmed {
                execution.graph =
                    Some(self.stream.capture(|_| {
                        self.enqueue_own_question(ws, batch, total_tokens, max_seqlen)
                    })?);
            }
            if let Some(graph) = &execution.graph {
                graph.launch(&self.stream)?;
            } else {
                self.enqueue_own_question(ws, batch, total_tokens, max_seqlen)?;
                execution.warmed = ws.current_epoch() == epoch_before;
            }
            Ok(())
        })();
        if let Err(err) = outcome {
            let _ = self.synchronize();
            return Err(err);
        }
        let result = self.read_logits_host(ws, batch)?;
        ws.retain_execution(execution);
        Ok(result)
    }

    /// Evaluates one wave of shared-state questions (`state_sees_no_questions`).
    ///
    /// Preserves cached state KV pages across KV-capacity growth, retains
    /// per-geometry page-table plans, and captures repeated geometries as CUDA
    /// graphs.
    pub fn score_shared_state_wave(
        &self,
        ws: &mut NemotronDecisionWorkspace,
        prefix_tokens: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<Vec<Vec<f32>>> {
        self.check_workspace(ws)?;
        if prefix_tokens.is_empty() || suffixes.is_empty() {
            return Err(invalid(
                "shared-state wave requires non-empty prefix and suffixes",
            ));
        }
        let suffix_lens = suffixes.iter().map(|s| s.len()).collect::<Vec<_>>();
        let batch = suffixes.len();

        // Decide prefix reuse before capacity growth: if we are replacing the
        // cached state, invalidate the old marker BEFORE any growth or GPU write
        // so we neither copy stale prefix pages forward nor leave the old state
        // marked valid if a GPU operation fails. If reusing the cached state,
        // `ensure_kv_capacity` preserves its prefix pages across reallocation.
        let include_prefix = !ws.has_cached_prefix(prefix_tokens);
        if include_prefix {
            ws.clear_cached_prefix();
        }
        let required_kv_rows = shared_state_kv_rows(prefix_tokens.len(), &suffix_lens);
        ws.ensure_kv_capacity(required_kv_rows, &self.stream)?;
        let total_tokens =
            usize::from(include_prefix) * prefix_tokens.len() + suffix_lens.iter().sum::<usize>();
        ws.ensure_seq_capacity(total_tokens, batch)?;

        let mut tokens = Vec::with_capacity(total_tokens);
        let mut marks = Vec::with_capacity(batch);
        if include_prefix {
            tokens.extend_from_slice(prefix_tokens);
        }
        for suffix in suffixes {
            tokens.extend_from_slice(suffix);
            marks.push(tokens.len() as u32);
        }

        ws.tokens.copy_prefix_from_host(&tokens)?;
        ws.marks.copy_prefix_from_host(&marks)?;

        let prefix_len = prefix_tokens.len();
        let key = ExecutionKey {
            kind: WaveKind::SharedState,
            prefix: prefix_len,
            lengths: suffix_lens.clone(),
            include_prefix,
        };
        let mut execution = ws.take_execution(key, || {
            Ok(Some(NemotronDecisionBranchPlan::new(
                prefix_len,
                &suffix_lens,
                include_prefix,
            )?))
        })?;
        let epoch_before = ws.current_epoch();
        let outcome = (|| -> Result<()> {
            if execution.graph.is_none() && execution.warmed {
                let plan = execution.plan.as_mut().expect("shared-state plan");
                execution.graph = Some(
                    self.stream
                        .capture(|_| self.enqueue_shared_state(ws, plan, batch, total_tokens))?,
                );
            }
            if let Some(graph) = &execution.graph {
                graph.launch(&self.stream)?;
            } else {
                let plan = execution.plan.as_mut().expect("shared-state plan");
                self.enqueue_shared_state(ws, plan, batch, total_tokens)?;
                execution.warmed = ws.current_epoch() == epoch_before;
            }
            Ok(())
        })();
        if let Err(err) = outcome {
            let _ = self.synchronize();
            return Err(err);
        }

        let result = self.read_logits_host(ws, batch)?;
        if include_prefix {
            ws.set_cached_prefix(prefix_tokens);
        }
        ws.retain_execution(execution);
        Ok(result)
    }

    /// Maps compact label-head logits onto one branch's requested token IDs.
    pub fn extract_branch_logits(
        &self,
        all_label_logits: &[f32],
        branch_label_token_ids: &[u32],
    ) -> Result<Vec<f32>> {
        branch_label_token_ids
            .iter()
            .map(|token_id| {
                let idx = self
                    .label_index_by_token
                    .get(token_id)
                    .copied()
                    .ok_or_else(|| {
                        invalid(format!("label token ID {token_id} is not in label head"))
                    })?;
                Ok(all_label_logits[idx])
            })
            .collect()
    }

    fn enqueue_own_question(
        &self,
        ws: &mut NemotronDecisionWorkspace,
        batch: usize,
        total_tokens: usize,
        max_seqlen: usize,
    ) -> Result<()> {
        kernels::embedding_bf16(
            &self.embedding,
            &ws.tokens,
            ws.hidden.output(),
            self.config.vocab_size,
            self.config.hidden_size,
            total_tokens,
            &self.stream,
        )?;
        for layer in &self.layers {
            self.run_qkv_chunks(layer, ws, total_tokens, None)?;
            kernels::varlen_bidirectional_attention(
                &ws.q_full,
                &ws.k_full,
                &ws.v_full,
                ws.attn_out.output(),
                ws.lse.output(),
                &mut ws.cu_seqlens,
                batch,
                total_tokens,
                max_seqlen,
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                &self.stream,
            )?;
            self.run_o_and_mlp_chunks(layer, ws, total_tokens)?;
        }
        self.enqueue_readout(ws, batch)
    }

    fn enqueue_shared_state(
        &self,
        ws: &mut NemotronDecisionWorkspace,
        plan: &mut NemotronDecisionBranchPlan,
        batch: usize,
        total_tokens: usize,
    ) -> Result<()> {
        kernels::embedding_bf16(
            &self.embedding,
            &ws.tokens,
            ws.hidden.output(),
            self.config.vocab_size,
            self.config.hidden_size,
            total_tokens,
            &self.stream,
        )?;
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.run_qkv_chunks(
                layer,
                ws,
                total_tokens,
                Some((plan.positions(), plan.scale_positions())),
            )?;
            let kv = &mut ws.kv_layers[layer_idx];
            plan.attention(
                &ws.q_full,
                &ws.k_full,
                &ws.v_full,
                kv.key.output(),
                kv.value.output(),
                ws.lse.output(),
                ws.attn_out.output(),
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                &self.stream,
            )?;
            self.run_o_and_mlp_chunks(layer, ws, total_tokens)?;
        }
        self.enqueue_readout(ws, batch)
    }

    fn enqueue_readout(&self, ws: &mut NemotronDecisionWorkspace, batch: usize) -> Result<()> {
        let h = self.config.hidden_size;
        let num_labels = self.label_token_ids.len();
        kernels::gather_rmsnorm_bf16(
            &ws.hidden,
            &self.norm,
            &ws.marks,
            ws.readout_f32.output(),
            batch,
            h,
            self.config.rms_norm_eps,
            &self.stream,
        )?;
        bf16_linear_logits_f32_batch_into_on_stream(
            &ws.readout_f32,
            &self.label_head,
            ws.logits_f32.output(),
            batch,
            num_labels,
            h,
            &self.stream,
        )
    }

    fn read_logits_host(
        &self,
        ws: &NemotronDecisionWorkspace,
        batch: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let num_labels = self.label_token_ids.len();
        let host = ws
            .logits_f32
            .copy_prefix_to_host(batch * num_labels, &self.stream)?;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            out.push(host[b * num_labels..(b + 1) * num_labels].to_vec());
        }
        Ok(out)
    }

    fn run_qkv_chunks(
        &self,
        layer: &Layer,
        ws: &mut NemotronDecisionWorkspace,
        total_tokens: usize,
        external_positions: Option<(&DeviceBuffer<u32>, &DeviceBuffer<u32>)>,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let mut row_offset = 0;
        while row_offset < total_tokens {
            let rows = ws.chunk_rows.min(total_tokens - row_offset);
            kernels::rmsnorm_bf16_offset(
                &ws.hidden,
                row_offset,
                &layer.input_layernorm,
                ws.norm_f32.output(),
                layer.needs_attn_bf16_norm.then(|| ws.norm_bf16.output()),
                rows,
                h,
                c.rms_norm_eps,
                &self.stream,
            )?;
            layer.q_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.q_chunk_f32,
                rows,
                false,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            layer.k_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.k_chunk_f32,
                rows,
                layer.k_reuses_q_quant,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            layer.v_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.v_chunk_f32,
                rows,
                layer.v_reuses_k_quant,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            let (positions, scale_positions) =
                external_positions.unwrap_or((&ws.position_ids, &ws.scale_position_ids));
            kernels::rope_qkv_f32_to_bf16_offset(
                &ws.q_chunk_f32,
                &ws.k_chunk_f32,
                &ws.v_chunk_f32,
                ws.q_full.output(),
                ws.k_full.output(),
                ws.v_full.output(),
                row_offset,
                &self.inv_freq,
                positions,
                scale_positions,
                c.rope_attention_scaling,
                c.llama4_scaling_beta,
                c.original_max_position_embeddings as f32,
                rows,
                c.num_attention_heads,
                c.num_key_value_heads,
                &self.stream,
            )?;
            row_offset += rows;
        }
        Ok(())
    }

    fn run_o_and_mlp_chunks(
        &self,
        layer: &Layer,
        ws: &mut NemotronDecisionWorkspace,
        total_tokens: usize,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let mut row_offset = 0;
        while row_offset < total_tokens {
            let rows = ws.chunk_rows.min(total_tokens - row_offset);
            if !layer.o_proj.is_bf16() {
                kernels::bf16_to_f32_offset(
                    &ws.attn_out,
                    row_offset * h,
                    ws.norm_f32.output(),
                    rows * h,
                    &self.stream,
                )?;
            }
            layer.o_proj.run_chunk(
                &ws.norm_f32,
                (&ws.attn_out, row_offset * h),
                &mut ws.o_chunk_f32,
                rows,
                false,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            kernels::add_f32_to_bf16_offset(
                ws.hidden.inout(),
                row_offset * h,
                &ws.o_chunk_f32,
                rows * h,
                &self.stream,
            )?;

            kernels::rmsnorm_bf16_offset(
                &ws.hidden,
                row_offset,
                &layer.post_attention_layernorm,
                ws.norm_f32.output(),
                layer.needs_mlp_bf16_norm.then(|| ws.norm_bf16.output()),
                rows,
                h,
                c.rms_norm_eps,
                &self.stream,
            )?;
            layer.gate_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.gate_chunk_f32,
                rows,
                false,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            layer.up_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.up_chunk_f32,
                rows,
                layer.up_reuses_gate_quant,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            kernels::swiglu_f32(
                &ws.gate_chunk_f32,
                &ws.up_chunk_f32,
                ws.mlp_mid_f32.output(),
                layer.down_proj.is_bf16().then(|| ws.mlp_mid_bf16.output()),
                rows * f,
                &self.stream,
            )?;
            layer.down_proj.run_chunk(
                &ws.mlp_mid_f32,
                (&ws.mlp_mid_bf16, 0),
                &mut ws.o_chunk_f32,
                rows,
                false,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            kernels::add_f32_to_bf16_offset(
                ws.hidden.inout(),
                row_offset * h,
                &ws.o_chunk_f32,
                rows * h,
                &self.stream,
            )?;

            row_offset += rows;
        }
        Ok(())
    }
}

fn shared_state_kv_rows(prefix_len: usize, suffix_lens: &[usize]) -> usize {
    let mut pages = prefix_len.div_ceil(64);
    let tail = prefix_len % 64;
    for &len in suffix_lens {
        pages += (tail + len).div_ceil(64);
    }
    pages * 64
}

impl NemotronDecisionWorkspace {
    /// Drops any retained shared-state prefix so the next `state_sees_no_questions`
    /// wave recomputes the state KV cache from scratch.
    pub fn clear_cached_prefix(&mut self) {
        self.cached_prefix_tokens.clear();
    }

    /// Returns true if the active workspace KV cache currently holds `tokens`.
    pub fn has_cached_prefix(&self, tokens: &[u32]) -> bool {
        !tokens.is_empty()
            && self.cached_prefix_tokens == tokens
            && self.kv_layers.len() == self.num_layers
            && self.kv_capacity >= tokens.len()
    }

    pub(super) fn set_cached_prefix(&mut self, tokens: &[u32]) {
        self.cached_prefix_tokens.clear();
        self.cached_prefix_tokens.extend_from_slice(tokens);
    }

    /// Ensures `kv_layers` has capacity for a prefix restored from the LRU
    /// cache, without copying the previous unrelated prefix.
    pub(super) fn prepare_for_prefix_restore(
        &mut self,
        prefix_len: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        self.cached_prefix_tokens.clear();
        self.ensure_kv_capacity(prefix_len, stream)
    }

    /// Number of currently captured CUDA wave graphs.
    #[cfg(test)]
    pub fn captured_graphs(&self) -> usize {
        self.executions.iter().filter(|e| e.graph.is_some()).count()
    }

    /// Device bytes owned by persistent workspace and KV buffers.
    pub fn device_bytes(&self) -> usize {
        let fixed = self.plans.device_bytes()
            + self.norm_f32.device_bytes()
            + self.norm_bf16.device_bytes()
            + self.q_chunk_f32.device_bytes()
            + self.k_chunk_f32.device_bytes()
            + self.v_chunk_f32.device_bytes()
            + self.o_chunk_f32.device_bytes()
            + self.gate_chunk_f32.device_bytes()
            + self.up_chunk_f32.device_bytes()
            + self.mlp_mid_f32.device_bytes()
            + self.mlp_mid_bf16.device_bytes()
            + self.hidden.device_bytes()
            + self.q_full.device_bytes()
            + self.k_full.device_bytes()
            + self.v_full.device_bytes()
            + self.attn_out.device_bytes()
            + self.lse.device_bytes()
            + self.readout_f32.device_bytes()
            + self.logits_f32.device_bytes();
        let kv: usize = self
            .kv_layers
            .iter()
            .map(|layer| layer.key.device_bytes() + layer.value.device_bytes())
            .sum();
        fixed + kv
    }

    fn current_epoch(&self) -> (u64, u64) {
        (self.buffer_epoch, self.plans.plan_epoch)
    }

    fn take_execution(
        &mut self,
        key: ExecutionKey,
        build_plan: impl FnOnce() -> Result<Option<NemotronDecisionBranchPlan>>,
    ) -> Result<WaveExecution> {
        let epoch = self.current_epoch();
        if self.execution_epoch != epoch {
            self.executions.clear();
            self.execution_epoch = epoch;
        }
        if let Some(idx) = self.executions.iter().position(|e| e.key == key) {
            return Ok(self.executions.remove(idx));
        }
        if self.executions.len() >= EXECUTION_CACHE_LIMIT {
            self.executions.remove(0);
        }
        Ok(WaveExecution {
            key,
            graph: None,
            plan: build_plan()?,
            warmed: false,
        })
    }

    fn retain_execution(&mut self, execution: WaveExecution) {
        let epoch = self.current_epoch();
        if self.execution_epoch != epoch {
            self.executions.clear();
            self.execution_epoch = epoch;
            return;
        }
        if self.executions.len() >= EXECUTION_CACHE_LIMIT {
            self.executions.remove(0);
        }
        self.executions.push(execution);
    }

    fn ensure_seq_capacity(&mut self, required_tokens: usize, required_batch: usize) -> Result<()> {
        let mut grew = false;
        if required_tokens > self.seq_capacity {
            let cap = required_tokens.next_power_of_two();
            self.executions.clear();
            self.tokens = DeviceBuffer::zeroed(cap)?;
            self.position_ids = DeviceBuffer::zeroed(cap)?;
            self.scale_position_ids = DeviceBuffer::zeroed(cap)?;
            self.hidden = DeviceBuffer::zeroed(cap * self.hidden_size)?;
            self.q_full = DeviceBuffer::zeroed(cap * self.q_width)?;
            self.k_full = DeviceBuffer::zeroed(cap * self.kv_width)?;
            self.v_full = DeviceBuffer::zeroed(cap * self.kv_width)?;
            self.attn_out = DeviceBuffer::zeroed(cap * self.q_width)?;
            self.lse = DeviceBuffer::zeroed(cap * self.num_attention_heads)?;
            self.seq_capacity = cap;
            grew = true;
        }
        if required_batch > self.marks.len() {
            let cap = required_batch.next_power_of_two();
            self.executions.clear();
            self.cu_seqlens = DeviceBuffer::zeroed(cap + 2)?;
            self.marks = DeviceBuffer::zeroed(cap)?;
            self.readout_f32 = DeviceBuffer::zeroed(cap * self.hidden_size)?;
            self.logits_f32 = DeviceBuffer::zeroed(cap * self.num_labels)?;
            grew = true;
        }
        if grew {
            self.buffer_epoch = self.buffer_epoch.wrapping_add(1);
        }
        Ok(())
    }

    fn ensure_kv_capacity(&mut self, required_rows: usize, stream: &CudaStream) -> Result<()> {
        if required_rows <= self.kv_capacity && self.kv_layers.len() == self.num_layers {
            return Ok(());
        }
        let cap = required_rows.next_multiple_of(64).max(1024);
        let elems = cap * self.kv_width;
        // Captured graphs reference the old kv_layers pointers; drop them first.
        self.executions.clear();
        let preserve_rows = if !self.cached_prefix_tokens.is_empty()
            && self.kv_layers.len() == self.num_layers
            && self.cached_prefix_tokens.len() <= self.kv_capacity
        {
            self.cached_prefix_tokens.len()
        } else {
            self.cached_prefix_tokens.clear();
            0
        };
        let preserve_elems = preserve_rows * self.kv_width;
        let old_layers = std::mem::take(&mut self.kv_layers);
        let saved_prefix = std::mem::take(&mut self.cached_prefix_tokens);
        self.kv_capacity = 0;
        let mut new_layers = Vec::with_capacity(self.num_layers);
        let build = (|| -> Result<()> {
            if preserve_elems > 0 {
                for old in &old_layers {
                    let mut key = DeviceBuffer::zeroed(elems)?;
                    let mut value = DeviceBuffer::zeroed(elems)?;
                    key.copy_range_from_device_on_stream(0, &old.key, 0, preserve_elems, stream)?;
                    value.copy_range_from_device_on_stream(
                        0,
                        &old.value,
                        0,
                        preserve_elems,
                        stream,
                    )?;
                    new_layers.push(LayerKv { key, value });
                }
                // Complete D2D copies before dropping `old_layers`.
                stream.synchronize()?;
            } else {
                for _ in 0..self.num_layers {
                    new_layers.push(LayerKv {
                        key: DeviceBuffer::zeroed(elems)?,
                        value: DeviceBuffer::zeroed(elems)?,
                    });
                }
            }
            Ok(())
        })();
        if let Err(err) = build {
            let _ = stream.synchronize();
            return Err(err);
        }
        self.kv_layers = new_layers;
        self.kv_capacity = cap;
        if preserve_elems > 0 {
            self.cached_prefix_tokens = saved_prefix;
        }
        self.buffer_epoch = self.buffer_epoch.wrapping_add(1);
        Ok(())
    }
}

fn read_bf16_tensor(
    cp: &ModelOptCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<DeviceBuffer<u16>> {
    let info = cp.tensor_info(name)?;
    if info.dtype != "BF16" || info.shape != expected_shape {
        return Err(invalid(format!(
            "tensor {name} has dtype {} shape {:?}; expected BF16 {:?}",
            info.dtype, info.shape, expected_shape
        )));
    }
    let shard = cp.open_shard_for_tensor(name)?;
    let bytes = shard.read_tensor_bytes(name)?;
    let values = bytes_to_u16_vec(&bytes)?;
    DeviceBuffer::from_host(&values)
}

fn read_bf16_rows(
    cp: &ModelOptCheckpoint,
    name: &str,
    vocab_size: usize,
    width: usize,
    row_ids: &[u32],
) -> Result<DeviceBuffer<u16>> {
    let info = cp.tensor_info(name)?;
    if info.dtype != "BF16" || info.shape != [vocab_size, width] {
        return Err(invalid(format!(
            "tensor {name} has dtype {} shape {:?}; expected BF16 [{vocab_size}, {width}]",
            info.dtype, info.shape
        )));
    }
    let shard = cp.open_shard_for_tensor(name)?;
    let row_bytes = width * 2;
    let mut values = Vec::with_capacity(row_ids.len() * width);
    for &id in row_ids {
        if id as usize >= vocab_size {
            return Err(invalid(format!(
                "label row {id} exceeds vocab {vocab_size}"
            )));
        }
        let offset = (id as u64) * (row_bytes as u64);
        let bytes = shard.read_tensor_byte_range(name, offset, row_bytes)?;
        values.extend_from_slice(&bytes_to_u16_vec(&bytes)?);
    }
    DeviceBuffer::from_host(&values)
}

fn bytes_to_u16_vec(bytes: &[u8]) -> Result<Vec<u16>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(invalid("BF16 tensor byte length is odd"));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|pair| u16::from_le_bytes(*pair))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::nemotron_decision_serving::NemotronDecisionService;
    use eider_runtime::cache::SequenceCacheConfig;
    use eider_runtime::decision::{
        DecisionAnswer, DecisionPromptCompiler, DecisionPromptQuestion, DecisionPromptRequest,
    };
    use eider_runtime::engine::EngineService;
    use eider_runtime::scheduler::SchedulerConfig;
    use serde_json::json;
    use std::time::Instant;

    fn sample_request() -> DecisionPromptRequest {
        DecisionPromptRequest {
            state: json!({"ticket": "The service is down and all users are affected."}),
            questions: vec![
                (
                    "urgent".to_string(),
                    DecisionPromptQuestion::Noul {
                        instructions: json!("Does the ticket need urgent attention?"),
                        true_description: "Yes".to_string(),
                        false_description: "No".to_string(),
                    },
                ),
                (
                    "team".to_string(),
                    DecisionPromptQuestion::Choice {
                        instructions: json!("Which team should handle this ticket?"),
                        options: vec![
                            (
                                "billing".to_string(),
                                Some("Payments and invoices".to_string()),
                            ),
                            (
                                "operations".to_string(),
                                Some("Service outages".to_string()),
                            ),
                        ],
                    },
                ),
                (
                    "severity".to_string(),
                    DecisionPromptQuestion::Score {
                        instructions: json!("How severe is the service impact?"),
                        levels: vec![
                            "Low impact".to_string(),
                            "Degraded service".to_string(),
                            "Service unavailable".to_string(),
                        ],
                    },
                ),
            ],
        }
    }

    fn complete(
        svc: &mut NemotronDecisionService<'_>,
        compiled: &eider_runtime::decision::DecisionRequest,
    ) -> (
        eider_runtime::decision::DecisionCompletion,
        std::time::Duration,
    ) {
        let id = svc
            .add_decision(compiled.clone())
            .expect("admit")
            .request_id;
        let started = Instant::now();
        for _ in 0..64 {
            let tick = svc.tick(&mut |_| {}).expect("tick");
            assert!(
                tick.decisions_failed.is_empty(),
                "{:?}",
                tick.decisions_failed
            );
            if let Some(done) = tick.decisions_finished.into_iter().next() {
                assert_eq!(done.request_id, id);
                return (done.completion, started.elapsed());
            }
        }
        panic!("decision did not finish");
    }

    #[test]
    #[ignore = "requires NEMOTRON_DECISION_MODEL checkpoint and an idle GPU"]
    fn nemotron_decision_both_layouts_match_reference_and_reuse_prefix() {
        let model_dir =
            std::env::var("NEMOTRON_DECISION_MODEL").expect("set NEMOTRON_DECISION_MODEL");
        let path = Path::new(&model_dir);

        let compiler = DecisionPromptCompiler::from_model_dir(path).expect("native compiler");
        let compiled = compiler.prepare(sample_request()).expect("compile request");
        assert_eq!(compiled.prefix_tokens.len(), 68);
        assert_eq!(
            &compiled.prefix_tokens[..6],
            &[10, 25708, 1010, 1069, 43807, 1278]
        );
        assert_eq!(compiled.prefix_tokens.last(), Some(&101));
        assert_eq!(compiled.branches[0].suffix_tokens.len(), 62);
        assert_eq!(compiled.branches[1].suffix_tokens.len(), 69);
        assert_eq!(compiled.branches[2].suffix_tokens.len(), 85);
        for branch in &compiled.branches {
            assert_eq!(branch.suffix_tokens.last(), Some(&100));
        }

        for layout in [
            NemotronDecisionAttentionLayout::StateSeesOwnQuestion,
            NemotronDecisionAttentionLayout::StateSeesNoQuestions,
        ] {
            let model = NemotronDecisionModel::load(path, Some(layout)).expect("load model");
            let mut service = NemotronDecisionService::new_with_cache_config(
                &model,
                SchedulerConfig {
                    prefill_token_capacity: 4096,
                    decision_branch_capacity: 8,
                    max_context_tokens: 32_768,
                    max_active_sequences: 1,
                    ..SchedulerConfig::default()
                },
                SequenceCacheConfig {
                    max_retained_bytes: 256 * 1024 * 1024,
                },
            )
            .expect("create service");

            let (first, cold_elapsed) = complete(&mut service, &compiled);
            let (second, warm_elapsed) = complete(&mut service, &compiled);
            let (third, graph_elapsed) = complete(&mut service, &compiled);
            eprintln!(
                "layout={layout:?} cold_ms={:.2} warm_ms={:.2} graph_ms={:.2}",
                cold_elapsed.as_secs_f64() * 1000.0,
                warm_elapsed.as_secs_f64() * 1000.0,
                graph_elapsed.as_secs_f64() * 1000.0,
            );
            for (bl, (_, ans)) in first.branch_logits.iter().zip(&first.answers) {
                eprintln!(
                    "  {}: logits={:?} answer={ans:?}",
                    bl.question_id, bl.logits
                );
            }

            let DecisionAnswer::Noul { probability } = first.answers[0].1 else {
                panic!("expected noul");
            };
            assert!(
                probability > 0.9,
                "urgent probability too low: {probability}"
            );
            let DecisionAnswer::Choice { ref choice, .. } = first.answers[1].1 else {
                panic!("expected choice");
            };
            assert_eq!(choice, "operations");
            let DecisionAnswer::Score { score, .. } = first.answers[2].1 else {
                panic!("expected score");
            };
            assert!(score > 1.5, "severity score too low: {score}");

            for (a, b) in first.branch_logits.iter().zip(&second.branch_logits) {
                assert_eq!(a.question_id, b.question_id);
                for (&x, &y) in a.logits.iter().zip(&b.logits) {
                    assert!((x - y).abs() < 0.05, "{}: {x} vs {y}", a.question_id);
                }
            }
            for (a, b) in second.branch_logits.iter().zip(&third.branch_logits) {
                assert_eq!(a.question_id, b.question_id);
                for (&x, &y) in a.logits.iter().zip(&b.logits) {
                    assert!(
                        (x - y).abs() < 1e-4,
                        "graph replay drift {}: {x} vs {y}",
                        a.question_id
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "requires NEMOTRON_DECISION_MODEL checkpoint and an idle GPU"]
    fn shared_state_kv_growth_lru_prefix_cache_and_graph_replay_stay_exact() {
        let model_dir =
            std::env::var("NEMOTRON_DECISION_MODEL").expect("set NEMOTRON_DECISION_MODEL");
        let path = Path::new(&model_dir);
        let compiler = DecisionPromptCompiler::from_model_dir(path).expect("native compiler");
        let model = NemotronDecisionModel::load(
            path,
            Some(NemotronDecisionAttentionLayout::StateSeesNoQuestions),
        )
        .expect("load model");

        // Regression test for Astra's KV-growth bug: short question followed by a
        // >1024-token question on the exact same state must preserve cached prefix
        // KV pages and produce identical logits on growth and on replay.
        let make_growth_req = |anchor_repeats: usize| {
            let prefix = "anchor ".repeat(anchor_repeats);
            compiler
                .prepare(DecisionPromptRequest {
                    state: json!({"ticket": "The service is down and all users are affected."}),
                    questions: vec![(
                        "team".to_string(),
                        DecisionPromptQuestion::Choice {
                            instructions: json!(format!(
                                "{prefix}Which team should handle this ticket?"
                            )),
                            options: vec![
                                (
                                    "billing".to_string(),
                                    Some("Payments and invoices".to_string()),
                                ),
                                (
                                    "operations".to_string(),
                                    Some("Service outages".to_string()),
                                ),
                            ],
                        },
                    )],
                })
                .expect("compile growth request")
        };

        let short_req = make_growth_req(0);
        let grown_req = make_growth_req(1100); // forces kv_capacity growth past initial 1024
        let grown_more_req = make_growth_req(1800);
        assert!(grown_req.logical_input_tokens() > 1024);
        assert!(grown_more_req.logical_input_tokens() > grown_req.logical_input_tokens());

        let mut service = NemotronDecisionService::new_with_cache_config(
            &model,
            SchedulerConfig {
                prefill_token_capacity: 4096,
                decision_branch_capacity: 8,
                max_context_tokens: 32_768,
                max_active_sequences: 1,
                ..SchedulerConfig::default()
            },
            SequenceCacheConfig {
                max_retained_bytes: 256 * 1024 * 1024,
            },
        )
        .expect("create service");

        let _ = complete(&mut service, &short_req);
        let (grown_first, _) = complete(&mut service, &grown_req);
        let (grown_replay, _) = complete(&mut service, &grown_req);
        let (grown_more_first, _) = complete(&mut service, &grown_more_req);
        let (grown_more_replay, _) = complete(&mut service, &grown_more_req);

        for (label, a, b) in [
            ("grown_700", &grown_first, &grown_replay),
            ("grown_1100", &grown_more_first, &grown_more_replay),
        ] {
            assert_eq!(a.answers[0].1, b.answers[0].1, "{label} answer drifted");
            for (&x, &y) in a.branch_logits[0]
                .logits
                .iter()
                .zip(&b.branch_logits[0].logits)
            {
                assert!(
                    (x - y).abs() < 0.05,
                    "{label} logits drifted across KV growth: {x} vs {y}"
                );
            }
        }

        // Interleaved LRU prefix cache test: state A -> state B -> state A must
        // restore state A from the LRU cache and match cold logits.
        let req_a = compiler
            .prepare(DecisionPromptRequest {
                state: json!({"ticket": "Billing invoice #42 was double charged."}),
                questions: vec![(
                    "team".to_string(),
                    DecisionPromptQuestion::Choice {
                        instructions: json!("Which team should handle this?"),
                        options: vec![
                            ("billing".to_string(), Some("Invoices".to_string())),
                            ("operations".to_string(), Some("Outages".to_string())),
                        ],
                    },
                )],
            })
            .expect("compile A");
        let req_b = compiler
            .prepare(DecisionPromptRequest {
                state: json!({"ticket": "Primary database node is unreachable."}),
                questions: vec![(
                    "team".to_string(),
                    DecisionPromptQuestion::Choice {
                        instructions: json!("Which team should handle this?"),
                        options: vec![
                            ("billing".to_string(), Some("Invoices".to_string())),
                            ("operations".to_string(), Some("Outages".to_string())),
                        ],
                    },
                )],
            })
            .expect("compile B");

        let (a_cold, _) = complete(&mut service, &req_a);
        let (b_cold, _) = complete(&mut service, &req_b);
        let (a_restored, _) = complete(&mut service, &req_a);
        assert!(service.retained_prefix_count() >= 2);
        let choice_of = |ans: &DecisionAnswer| match ans {
            DecisionAnswer::Choice {
                choice,
                probabilities,
                ..
            } => (choice.clone(), probabilities[0].1),
            other => panic!("expected choice answer, got {other:?}"),
        };
        let (a_cold_choice, a_cold_p) = choice_of(&a_cold.answers[0].1);
        let (a_restored_choice, a_restored_p) = choice_of(&a_restored.answers[0].1);
        let (b_cold_choice, _) = choice_of(&b_cold.answers[0].1);
        assert_eq!(a_cold_choice, "billing");
        assert_eq!(a_restored_choice, "billing");
        assert_eq!(b_cold_choice, "operations");
        assert!(
            (a_cold_p - a_restored_p).abs() < 0.01,
            "LRU restored A probability drifted: {a_cold_p} vs {a_restored_p}"
        );
        for (&x, &y) in a_cold.branch_logits[0]
            .logits
            .iter()
            .zip(&a_restored.branch_logits[0].logits)
        {
            assert!(
                (x - y).abs() < 0.2,
                "LRU restored A logits drifted: {x} vs {y}"
            );
        }

        // Interleaved concurrent multi-wave states with decision_branch_capacity=1:
        // every shared-state wave must check workspace.has_cached_prefix and restore
        // from LRU when another request replaced the workspace, with zero logit drift
        // relative to sequential warm runs and identical outputs across identical branches.
        let interleave_cfg = SchedulerConfig {
            decision_branch_capacity: 1,
            ..SchedulerConfig::default()
        };
        let mut interleave_svc = NemotronDecisionService::new_with_cache_config(
            &model,
            interleave_cfg,
            SequenceCacheConfig {
                max_retained_bytes: 512 * 1024 * 1024,
            },
        )
        .expect("interleave service");
        let build_multi = |tag: usize, notes: &str| {
            let questions = (0..7)
                .map(|k| {
                    (
                        format!("q{k}"),
                        DecisionPromptQuestion::Choice {
                            instructions: json!("Which team should handle this?"),
                            options: vec![
                                ("billing".to_string(), Some("Invoices".to_string())),
                                ("operations".to_string(), Some("Outages".to_string())),
                            ],
                        },
                    )
                })
                .collect::<Vec<_>>();
            compiler
                .prepare(DecisionPromptRequest {
                    state: json!({
                        "ticket": tag,
                        "notes": notes,
                        "extra": "padding ".repeat(600),
                    }),
                    questions,
                })
                .expect("compile multi-wave")
        };
        let multi_a = build_multi(34, "Duplicate charge on invoice 4421.");
        let multi_b = build_multi(67, "Database primary failed over in us-west.");

        // Prime LRU with both states, then run sequential warm baseline.
        let (cold_a, _) = complete(&mut interleave_svc, &multi_a);
        let (cold_b, _) = complete(&mut interleave_svc, &multi_b);
        assert!(
            !cold_a.timings.shared_prefill.is_zero() && cold_a.timings.branch_fork.is_zero(),
            "cold request must attribute prefill/snapshot to shared_prefill, not branch_fork: {:?}",
            cold_a.timings
        );
        assert!(
            !cold_b.timings.shared_prefill.is_zero() && cold_b.timings.branch_fork.is_zero(),
            "cold request B must attribute prefill/snapshot to shared_prefill, not branch_fork: {:?}",
            cold_b.timings
        );
        assert_eq!(interleave_svc.retained_prefix_count(), 2);
        let (warm_a, _) = complete(&mut interleave_svc, &multi_a);
        let (warm_b, _) = complete(&mut interleave_svc, &multi_b);
        let (warm_b_ws_hit, _) = complete(&mut interleave_svc, &multi_b);
        assert!(
            warm_a.timings.shared_prefill.is_zero() && !warm_a.timings.branch_fork.is_zero(),
            "warm LRU restore must record branch_fork with zero shared_prefill: {:?}",
            warm_a.timings
        );
        assert!(
            warm_b_ws_hit.timings.shared_prefill.is_zero()
                && warm_b_ws_hit.timings.branch_fork.is_zero(),
            "warm workspace hit must record zero shared_prefill and zero branch_fork: {:?}",
            warm_b_ws_hit.timings
        );

        // Interleave both requests round-robin (1 branch per tick).
        let id_a = interleave_svc
            .add_decision(multi_a.clone())
            .expect("add multi_a")
            .request_id;
        let id_b = interleave_svc
            .add_decision(multi_b.clone())
            .expect("add multi_b")
            .request_id;
        let mut both_a = None;
        let mut both_b = None;
        while both_a.is_none() || both_b.is_none() {
            let tick = interleave_svc.tick(&mut |_| {}).expect("interleave tick");
            assert!(tick.decisions_failed.is_empty());
            for finished in tick.decisions_finished {
                if finished.request_id == id_a {
                    both_a = Some(finished.completion);
                } else if finished.request_id == id_b {
                    both_b = Some(finished.completion);
                }
            }
        }
        let both_a = both_a.expect("both_a finished");
        let both_b = both_b.expect("both_b finished");

        for (label, warm, both) in [("A", &warm_a, &both_a), ("B", &warm_b, &both_b)] {
            assert_eq!(both.branch_logits.len(), 7);
            // All 7 identical questions must produce identical logits (no wave-0 vs wave-1..6 split).
            let first = &both.branch_logits[0].logits;
            for (idx, branch) in both.branch_logits.iter().enumerate() {
                assert_eq!(
                    &branch.logits, first,
                    "interleaved state {label} branch {idx} drifted from branch 0"
                );
            }
            // Interleaved warm logits must match sequential warm logits exactly.
            for (idx, (w, b)) in warm
                .branch_logits
                .iter()
                .zip(&both.branch_logits)
                .enumerate()
            {
                let drift = w
                    .logits
                    .iter()
                    .zip(&b.logits)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    drift == 0.0,
                    "interleaved state {label} branch {idx} drifted from sequential warm: max_diff={drift}"
                );
            }
            // Interleaved waves must have restored from LRU (branch_fork > 0),
            // done zero cold shared_prefill, and avoided recomputing the prefix.
            assert!(
                both.timings.shared_prefill.is_zero(),
                "interleaved warm state {label} unexpectedly ran cold shared_prefill: {:?}",
                both.timings
            );
            assert!(
                !both.timings.branch_fork.is_zero(),
                "interleaved state {label} did not record LRU restores in branch_fork"
            );
            assert!(
                both.timings.branch_inference < warm.timings.branch_inference * 2,
                "interleaved state {label} inference regressed: both={:?} vs warm={:?}",
                both.timings.branch_inference,
                warm.timings.branch_inference
            );
        }

        // Graph capture + replay with new token contents on identical geometry.
        let mut ws = model.new_workspace(512).expect("graph ws");
        let suffix_a = [req_a.branches[0].suffix_tokens.as_slice()];
        let out1 = model
            .score_shared_state_wave(&mut ws, &req_a.prefix_tokens, &suffix_a)
            .expect("eager 1");
        assert_eq!(ws.captured_graphs(), 0);
        let out2 = model
            .score_shared_state_wave(&mut ws, &req_a.prefix_tokens, &suffix_a)
            .expect("eager 2 (warm cache geometry)");
        assert_eq!(ws.captured_graphs(), 0);
        let out3 = model
            .score_shared_state_wave(&mut ws, &req_a.prefix_tokens, &suffix_a)
            .expect("capture");
        assert_eq!(ws.captured_graphs(), 1);
        let out4 = model
            .score_shared_state_wave(&mut ws, &req_a.prefix_tokens, &suffix_a)
            .expect("replay");
        assert_eq!(ws.captured_graphs(), 1);
        let ids = &req_a.branches[0].label_token_ids;
        let l2 = model.extract_branch_logits(&out2[0], ids).unwrap();
        let l3 = model.extract_branch_logits(&out3[0], ids).unwrap();
        let l4 = model.extract_branch_logits(&out4[0], ids).unwrap();
        assert_eq!(l2, l3);
        assert_eq!(l3, l4);
        assert!(!out1.is_empty());

        // Changing suffix token contents with the exact same geometry must flow
        // into the replayed CUDA graph and change the output.
        let mut mutated = req_a.branches[0].suffix_tokens.clone();
        mutated[0] = 1234;
        mutated[1] = 5678;
        let out_mut = model
            .score_shared_state_wave(&mut ws, &req_a.prefix_tokens, &[mutated.as_slice()])
            .expect("mutated replay");
        assert_eq!(ws.captured_graphs(), 1);
        let l_mut = model.extract_branch_logits(&out_mut[0], ids).unwrap();
        assert_ne!(
            l3, l_mut,
            "replayed CUDA graph ignored updated token inputs"
        );

        // Workspace growth must invalidate previously captured CUDA graphs cleanly
        // (both SharedState KV growth and OwnQuestion seq_capacity growth).
        let big_suffix = [grown_req.branches[0].suffix_tokens.as_slice()];
        let big_out1 = model
            .score_shared_state_wave(&mut ws, &grown_req.prefix_tokens, &big_suffix)
            .expect("grown shared-state eager");
        assert_eq!(
            ws.captured_graphs(),
            0,
            "workspace growth must invalidate prior captured graphs"
        );
        let big_out2 = model
            .score_shared_state_wave(&mut ws, &grown_req.prefix_tokens, &big_suffix)
            .expect("grown shared-state warm");
        let big_out3 = model
            .score_shared_state_wave(&mut ws, &grown_req.prefix_tokens, &big_suffix)
            .expect("grown shared-state capture");
        assert_eq!(ws.captured_graphs(), 1);
        let big_ids = &grown_req.branches[0].label_token_ids;
        assert_eq!(
            model.extract_branch_logits(&big_out2[0], big_ids).unwrap(),
            model.extract_branch_logits(&big_out3[0], big_ids).unwrap()
        );
        assert!(!big_out1.is_empty());

        // Default layout (OwnQuestion) 1-question CUDA graph capture + growth invalidation.
        let mut own_ws = model.new_workspace(256).expect("own ws");
        let own_s1 = [short_req.branches[0].suffix_tokens.as_slice()];
        let o1 = model
            .score_own_question_wave(&mut own_ws, &short_req.prefix_tokens, &own_s1)
            .expect("own eager");
        assert_eq!(own_ws.captured_graphs(), 0);
        let o2 = model
            .score_own_question_wave(&mut own_ws, &short_req.prefix_tokens, &own_s1)
            .expect("own capture");
        assert_eq!(own_ws.captured_graphs(), 1);
        let o3 = model
            .score_own_question_wave(&mut own_ws, &short_req.prefix_tokens, &own_s1)
            .expect("own replay");
        assert_eq!(own_ws.captured_graphs(), 1);
        let s_ids = &short_req.branches[0].label_token_ids;
        assert_eq!(
            model.extract_branch_logits(&o1[0], s_ids).unwrap(),
            model.extract_branch_logits(&o2[0], s_ids).unwrap()
        );
        assert_eq!(
            model.extract_branch_logits(&o2[0], s_ids).unwrap(),
            model.extract_branch_logits(&o3[0], s_ids).unwrap()
        );
        // Trigger seq_capacity growth (>256 tokens) and verify graph invalidation + re-capture.
        let og1 = model
            .score_own_question_wave(&mut own_ws, &grown_req.prefix_tokens, &big_suffix)
            .expect("own grown eager");
        assert_eq!(own_ws.captured_graphs(), 0);
        let og2 = model
            .score_own_question_wave(&mut own_ws, &grown_req.prefix_tokens, &big_suffix)
            .expect("own grown capture");
        assert_eq!(own_ws.captured_graphs(), 1);
        assert_eq!(
            model.extract_branch_logits(&og1[0], big_ids).unwrap(),
            model.extract_branch_logits(&og2[0], big_ids).unwrap()
        );

        // Cross-model isolation: workspaces and prefix caches are bound to the
        // loaded model instance and must reject reuse against another model.
        let other_model = NemotronDecisionModel::load(
            Path::new(&model_dir),
            Some(NemotronDecisionAttentionLayout::StateSeesNoQuestions),
        )
        .expect("load second model instance");
        let mut other_ws = other_model.new_workspace(512).expect("other ws");
        let mut cache_a = model.new_prefix_cache(256 * 1024 * 1024);
        cache_a
            .retain(&model, &ws, &grown_req.prefix_tokens)
            .expect("retain in cache_a");
        assert_eq!(cache_a.len(), 1);
        let disabled_cache_a = model.new_prefix_cache(0);

        // Warmed graphs and workspaces from `model` must be rejected by `other_model`.
        assert!(
            other_model
                .score_own_question_wave(&mut own_ws, &grown_req.prefix_tokens, &big_suffix)
                .is_err(),
            "other_model must reject OwnQuestion workspace belonging to model"
        );
        assert!(
            other_model
                .score_shared_state_wave(&mut ws, &grown_req.prefix_tokens, &big_suffix)
                .is_err(),
            "other_model must reject SharedState workspace belonging to model"
        );
        // Prefix cache bound to `model` must reject `other_model` even with `other_ws`
        // (and even when disabled), and must also reject `model` + `other_ws`.
        assert!(
            cache_a
                .restore_exact(&other_model, &mut other_ws, &grown_req.prefix_tokens)
                .is_err(),
            "cache_a must reject restore_exact on other_model"
        );
        assert!(
            !other_ws.has_cached_prefix(&grown_req.prefix_tokens),
            "rejected restore_exact must not populate other_ws"
        );
        assert!(
            cache_a
                .retain(&other_model, &other_ws, &grown_req.prefix_tokens)
                .is_err(),
            "cache_a must reject retain on other_model"
        );
        assert!(
            cache_a
                .restore_exact(&model, &mut other_ws, &grown_req.prefix_tokens)
                .is_err(),
            "cache_a must reject mismatched workspace even when model matches"
        );
        assert!(
            cache_a
                .retain(&model, &other_ws, &grown_req.prefix_tokens)
                .is_err(),
            "cache_a retain must reject mismatched workspace"
        );
        let mut disabled_cache_a = disabled_cache_a;
        assert!(
            disabled_cache_a
                .restore_exact(&other_model, &mut other_ws, &grown_req.prefix_tokens)
                .is_err(),
            "disabled prefix cache must still reject other_model"
        );
        assert!(
            disabled_cache_a
                .retain(&other_model, &other_ws, &grown_req.prefix_tokens)
                .is_err(),
            "disabled prefix cache retain must still reject other_model"
        );
        // Using `other_model` with its own workspace continues to work normally.
        let other_out = other_model
            .score_shared_state_wave(&mut other_ws, &short_req.prefix_tokens, &own_s1)
            .expect("other_model with own workspace");
        assert!(!other_out.is_empty());
    }
}
