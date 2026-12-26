//! Nemotron 3.5 Decision (Ministral 3 bidirectional) model loader and GPU
//! execution runtime.
//!
//! Supports both the ModelOpt mixed NVFP4 + FP8 checkpoint
//! (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4`) and the BF16 checkpoint
//! (`nvidia/NVIDIA-Nemotron-3.5-Decision-8B-BF16`), executing both
//! `state_sees_own_question` (accuracy mode) and `state_sees_no_questions`
//! (shared-state throughput mode) via non-causal FlashAttention-2.

mod config;
use config::invalid;
pub use config::{
    NEMOTRON_DECISION_ARCHITECTURE, NemotronDecisionAttentionLayout, NemotronDecisionConfig,
};

use eider_cuda::nemotron_decision::{self as kernels, NemotronDecisionBranchPlan};
use eider_cuda::{
    Bf16TnMatmulPlan, CublasLt, CudaStream, DeviceBuffer, Fp4TnMatmulPlan, Fp8TnMatmulPlan,
    GemmShape, ModelOptCublasLtWeight, Nvfp4Matrix, Nvfp4TnInputs, Result,
    bf16_linear_logits_f32_batch_into_on_stream, quantize_fp8_e4m3_f32_prefix_into_on_stream,
    quantize_nvfp4_col_major_f32_device_into_on_stream,
};
use eider_format::ModelOptCheckpoint;
use eider_runtime::decision::DecisionPromptCompiler;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

const PROJECTION_CHUNK_ROWS: usize = 1024;
const PLAN_CACHE_LIMIT: usize = 32;

struct ProjectionPlans {
    hidden_size: usize,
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

    #[allow(clippy::too_many_arguments)]
    fn run_chunk(
        &self,
        x_f32: &DeviceBuffer<f32>,
        x_bf16: (&DeviceBuffer<u16>, usize),
        out_f32: &mut DeviceBuffer<f32>,
        rows: usize,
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
                quantize_fp8_e4m3_f32_prefix_into_on_stream(
                    x_f32,
                    plans.fp8_input.output(),
                    rows * *in_features,
                    *input_scale,
                    stream,
                )?;
                let key = (rows, *out_features, *in_features);
                if !plans.fp8_plans.contains_key(&key) {
                    if plans.fp8_plans.len() >= PLAN_CACHE_LIMIT {
                        stream.synchronize()?;
                        plans.fp8_plans.clear();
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
                quantize_nvfp4_col_major_f32_device_into_on_stream(
                    *in_features,
                    rows,
                    x_f32,
                    activation,
                    weight.input_scale(),
                    stream,
                )?;
                let key = (rows, *out_features, *in_features);
                if !plans.fp4_plans.contains_key(&key) {
                    if plans.fp4_plans.len() >= PLAN_CACHE_LIMIT {
                        stream.synchronize()?;
                        plans.fp4_plans.clear();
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
}

struct LayerKv {
    key: DeviceBuffer<u16>,
    value: DeviceBuffer<u16>,
}

/// Resident Nemotron 3.5 Decision weights and compact label readout head.
pub struct NemotronDecisionModel {
    config: NemotronDecisionConfig,
    stream: CudaStream,
    lt: CublasLt,
    embedding: DeviceBuffer<u16>,
    norm: DeviceBuffer<u16>,
    inv_freq: DeviceBuffer<f32>,
    label_token_ids: Vec<u32>,
    label_index_by_token: HashMap<u32, usize>,
    label_head: DeviceBuffer<u16>,
    layers: Vec<Layer>,
}

/// Reusable GPU scratch and optional shared-state KV cache for decision reads.
pub struct NemotronDecisionWorkspace {
    hidden_size: usize,
    q_width: usize,
    kv_width: usize,
    num_layers: usize,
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
    kv_layers: Vec<LayerKv>,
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
            });
        }

        Ok(Self {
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
    /// reads (`state_sees_own_question`).
    ///
    /// Returns one full compact-label logit vector per suffix in `suffixes`.
    pub fn score_own_question_wave(
        &self,
        ws: &mut NemotronDecisionWorkspace,
        prefix_tokens: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<Vec<Vec<f32>>> {
        if prefix_tokens.is_empty() || suffixes.is_empty() {
            return Err(invalid(
                "decision wave requires non-empty prefix and suffixes",
            ));
        }
        let batch = suffixes.len();
        let total_tokens: usize = suffixes.iter().map(|s| prefix_tokens.len() + s.len()).sum();
        let max_seqlen = suffixes
            .iter()
            .map(|s| prefix_tokens.len() + s.len())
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

        self.readout_marks(ws, batch)
    }

    /// Evaluates one wave of shared-state questions (`state_sees_no_questions`).
    ///
    /// Reuses the cached state KV pages whenever `prefix_tokens` matches the
    /// workspace's retained prefix.
    pub fn score_shared_state_wave(
        &self,
        ws: &mut NemotronDecisionWorkspace,
        prefix_tokens: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<Vec<Vec<f32>>> {
        if prefix_tokens.is_empty() || suffixes.is_empty() {
            return Err(invalid(
                "shared-state wave requires non-empty prefix and suffixes",
            ));
        }
        let include_prefix = ws.cached_prefix_tokens != prefix_tokens;
        let suffix_lens = suffixes.iter().map(|s| s.len()).collect::<Vec<_>>();
        let mut plan =
            NemotronDecisionBranchPlan::new(prefix_tokens.len(), &suffix_lens, include_prefix)?;
        let total_tokens = plan.rows();
        let batch = suffixes.len();
        ws.ensure_seq_capacity(total_tokens, batch)?;
        ws.ensure_kv_capacity(plan.cache_capacity())?;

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

        let result = self.readout_marks(ws, batch)?;
        if include_prefix {
            ws.cached_prefix_tokens.clear();
            ws.cached_prefix_tokens.extend_from_slice(prefix_tokens);
        }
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
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            layer.k_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.k_chunk_f32,
                rows,
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            layer.v_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.v_chunk_f32,
                rows,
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
                &mut ws.plans,
                &self.lt,
                &self.stream,
            )?;
            layer.up_proj.run_chunk(
                &ws.norm_f32,
                (&ws.norm_bf16, 0),
                &mut ws.up_chunk_f32,
                rows,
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

    fn readout_marks(
        &self,
        ws: &mut NemotronDecisionWorkspace,
        batch: usize,
    ) -> Result<Vec<Vec<f32>>> {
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
        )?;
        let host = ws.logits_f32.copy_to_host(&self.stream)?;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            out.push(host[b * num_labels..(b + 1) * num_labels].to_vec());
        }
        Ok(out)
    }
}

impl NemotronDecisionWorkspace {
    /// Drops any retained shared-state prefix so the next `state_sees_no_questions`
    /// wave recomputes the state KV cache from scratch.
    pub fn clear_cached_prefix(&mut self) {
        self.cached_prefix_tokens.clear();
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

    fn ensure_seq_capacity(&mut self, required_tokens: usize, required_batch: usize) -> Result<()> {
        if required_tokens > self.seq_capacity {
            let cap = required_tokens.next_power_of_two();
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
        }
        if required_batch > self.marks.len() {
            let cap = required_batch.next_power_of_two();
            self.cu_seqlens = DeviceBuffer::zeroed(cap + 2)?;
            self.marks = DeviceBuffer::zeroed(cap)?;
            self.readout_f32 = DeviceBuffer::zeroed(cap * self.hidden_size)?;
            self.logits_f32 = DeviceBuffer::zeroed(cap * self.num_labels)?;
        }
        Ok(())
    }

    fn ensure_kv_capacity(&mut self, required_rows: usize) -> Result<()> {
        if required_rows <= self.kv_capacity && self.kv_layers.len() == self.num_layers {
            return Ok(());
        }
        let cap = required_rows.next_multiple_of(64).max(1024);
        let elems = cap * self.kv_width;
        self.kv_layers.clear();
        self.cached_prefix_tokens.clear();
        for _ in 0..self.num_layers {
            self.kv_layers.push(LayerKv {
                key: DeviceBuffer::zeroed(elems)?,
                value: DeviceBuffer::zeroed(elems)?,
            });
        }
        self.kv_capacity = cap;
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
            let mut service = NemotronDecisionService::new(
                &model,
                SchedulerConfig {
                    prefill_token_capacity: 4096,
                    decision_branch_capacity: 8,
                    max_context_tokens: 32_768,
                    max_active_sequences: 1,
                    ..SchedulerConfig::default()
                },
            )
            .expect("create service");

            let run_once = |svc: &mut NemotronDecisionService<'_>| {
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
            };

            let (first, cold_elapsed) = run_once(&mut service);
            let (second, warm_elapsed) = run_once(&mut service);
            eprintln!(
                "layout={layout:?} cold_ms={:.2} warm_ms={:.2}",
                cold_elapsed.as_secs_f64() * 1000.0,
                warm_elapsed.as_secs_f64() * 1000.0
            );
            for (bl, (_, ans)) in first.branch_logits.iter().zip(&first.answers) {
                eprintln!(
                    "  {}: logits={:?} answer={ans:?}",
                    bl.question_id, bl.logits
                );
            }

            // Semantic sanity checks on the outage ticket.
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

            // Repeated call (including cached-prefix reuse in StateSeesNoQuestions)
            // must closely match the first pass.
            for (a, b) in first.branch_logits.iter().zip(&second.branch_logits) {
                assert_eq!(a.question_id, b.question_id);
                for (&x, &y) in a.logits.iter().zip(&b.logits) {
                    assert!((x - y).abs() < 0.05, "{}: {x} vs {y}", a.question_id);
                }
            }
        }
    }
}
