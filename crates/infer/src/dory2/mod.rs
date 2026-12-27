//! Dory 2.0 (`Dory2ForCausalLM`) hybrid Gated DeltaProduct + NoPE attention
//! model loader and GPU runtime.
//!
//! Supports both mixed per-matrix quantized checkpoints (`NVFP4` + `MXFP8` +
//! `BF16` via `quantization_allocation.json`, BF16 activations) and plain `BF16`
//! checkpoints, adjustable recurrent loops (`1..=4`), `per_loop` and `last_loop`
//! attention KV caching, bounded hybrid prefix caching, CUDA graph decode, and
//! self-speculative `loop_draft` decoding.

mod config;
mod prefix;

pub use config::{Dory2Config, Dory2KvCacheMode, Dory2LayerKind, Dory2MatrixFormat};
pub use prefix::Dory2PrefixCache;

use config::invalid;
use eider_cuda::dory2 as kernels;
use eider_cuda::{
    Bf16TnMatmulPlan, CublasLt, CudaGraphExec, CudaStream, DeviceBuffer, GemmShape, Result,
    argmax_f32_into_on_stream, dory_embedding, lfm2_decode_inputs_on_stream,
};
use eider_format::ModelOptCheckpoint;
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum tokens verified in one self-speculative target pass (`anchor + drafts`).
pub const MAX_VERIFY_TOKENS: usize = 8;

static NEXT_MODEL_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_WORKSPACE_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_SEQUENCE_ID: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Host helpers for BF16/FP8/FP4 conversion and load-time loop table building.
// ---------------------------------------------------------------------------

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let rounding = 0x7fffu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

fn bf16_to_f32(v: u16) -> f32 {
    f32::from_bits((v as u32) << 16)
}

fn e4m3_to_f32(code: u8) -> f32 {
    let sign = ((code & 0x80) as u32) << 24;
    let exp = ((code >> 3) & 0x0f) as u32;
    let mant = (code & 7) as u32;
    if exp == 0 {
        let val = (mant as f32) * 2.0f32.powi(-9);
        return if sign != 0 { -val } else { val };
    }
    f32::from_bits(sign | ((exp + 120) << 23) | (mant << 20))
}

fn e8m0_to_f32(code: u8) -> f32 {
    if code == 0 {
        2.0f32.powi(-127)
    } else {
        f32::from_bits((code as u32) << 23)
    }
}

fn e2m1_to_f32(nib: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0x0f) as usize]
}

fn bytes_to_u16_vec(bytes: &[u8]) -> Result<Vec<u16>> {
    if !bytes.len().is_multiple_of(2) {
        return Err(invalid("BF16 tensor byte length is odd"));
    }
    let (chunks, _) = bytes.as_chunks::<2>();
    Ok(chunks.iter().map(|c| u16::from_le_bytes(*c)).collect())
}

fn read_tensor_bytes(cp: &ModelOptCheckpoint, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
    let info = cp.tensor_info(name)?;
    let shard = cp.open_shard_for_tensor(name)?;
    let bytes = shard.read_tensor_bytes(name)?;
    Ok((info.dtype.clone(), info.shape.clone(), bytes))
}

fn read_bf16_vec(
    cp: &ModelOptCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<Vec<u16>> {
    let (dtype, shape, bytes) = read_tensor_bytes(cp, name)?;
    if dtype != "BF16" || shape != expected_shape {
        return Err(invalid(format!(
            "tensor {name} has dtype {dtype} shape {shape:?}; expected BF16 {expected_shape:?}"
        )));
    }
    bytes_to_u16_vec(&bytes)
}

fn read_bf16_dev(
    cp: &ModelOptCheckpoint,
    name: &str,
    expected_shape: &[usize],
) -> Result<DeviceBuffer<u16>> {
    DeviceBuffer::from_host(&read_bf16_vec(cp, name, expected_shape)?)
}

fn read_f32_scalar(cp: &ModelOptCheckpoint, name: &str) -> Result<f32> {
    let (dtype, shape, bytes) = read_tensor_bytes(cp, name)?;
    if dtype != "F32" || !(shape.is_empty() || shape == [1]) || bytes.len() != 4 {
        return Err(invalid(format!(
            "tensor {name} has dtype {dtype} shape {shape:?}; expected F32 scalar"
        )));
    }
    let value = f32::from_le_bytes(bytes.try_into().unwrap());
    if !value.is_finite() {
        return Err(invalid(format!("non-finite scalar {name}")));
    }
    Ok(value)
}

fn matrix_format(
    formats: Option<&BTreeMap<String, Dory2MatrixFormat>>,
    weight_name: &str,
) -> Result<Dory2MatrixFormat> {
    let Some(map) = formats else {
        return Ok(Dory2MatrixFormat::Bf16);
    };
    map.get(weight_name).copied().ok_or_else(|| {
        invalid(format!(
            "missing quantization allocation entry for {weight_name}"
        ))
    })
}

/// Host-side dequantized linear layer used once at load time to precompute the
/// exact BF16 loop-conditioning tables for `K = 1..=4`.
struct HostLinear {
    weight: Vec<f32>,
    bias: Option<Vec<f32>>,
    out_dim: usize,
    in_dim: usize,
}

impl HostLinear {
    fn load(
        cp: &ModelOptCheckpoint,
        formats: Option<&BTreeMap<String, Dory2MatrixFormat>>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let fmt = matrix_format(formats, &w_name)?;
        let weight = match fmt {
            Dory2MatrixFormat::Bf16 => read_bf16_vec(cp, &w_name, &[out_dim, in_dim])?
                .into_iter()
                .map(bf16_to_f32)
                .collect(),
            Dory2MatrixFormat::Mxfp8 => {
                let (dtype, shape, w_bytes) = read_tensor_bytes(cp, &w_name)?;
                if dtype != "F8_E4M3" || shape != [out_dim, in_dim] {
                    return Err(invalid(format!("invalid MXFP8 weight {w_name}")));
                }
                let s_name = format!("{prefix}.weight_scale");
                let (sdtype, sshape, s_bytes) = read_tensor_bytes(cp, &s_name)?;
                if sdtype != "U8" || sshape != [out_dim, in_dim / 32] {
                    return Err(invalid(format!("invalid MXFP8 scale {s_name}")));
                }
                let mut out = Vec::with_capacity(out_dim * in_dim);
                for r in 0..out_dim {
                    for c in 0..in_dim {
                        let w = e4m3_to_f32(w_bytes[r * in_dim + c]);
                        let s = e8m0_to_f32(s_bytes[r * (in_dim / 32) + c / 32]);
                        out.push(bf16_to_f32(f32_to_bf16(w * s)));
                    }
                }
                out
            }
            Dory2MatrixFormat::Nvfp4 => {
                let (dtype, shape, w_bytes) = read_tensor_bytes(cp, &w_name)?;
                if dtype != "U8" || shape != [out_dim, in_dim / 2] {
                    return Err(invalid(format!("invalid NVFP4 weight {w_name}")));
                }
                let s_name = format!("{prefix}.weight_scale");
                let (sdtype, sshape, s_bytes) = read_tensor_bytes(cp, &s_name)?;
                if sdtype != "F8_E4M3" || sshape != [out_dim, in_dim / 16] {
                    return Err(invalid(format!("invalid NVFP4 scale {s_name}")));
                }
                let global = read_f32_scalar(cp, &format!("{prefix}.weight_scale_2"))?;
                let mut out = Vec::with_capacity(out_dim * in_dim);
                for r in 0..out_dim {
                    for c in 0..in_dim {
                        let byte = w_bytes[r * (in_dim / 2) + c / 2];
                        let nib = if c % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                        let s = e4m3_to_f32(s_bytes[r * (in_dim / 16) + c / 16]);
                        out.push(bf16_to_f32(f32_to_bf16(e2m1_to_f32(nib) * s)) * global);
                    }
                }
                out
            }
        };
        let bias = if has_bias {
            Some(
                read_bf16_vec(cp, &format!("{prefix}.bias"), &[out_dim])?
                    .into_iter()
                    .map(bf16_to_f32)
                    .collect(),
            )
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            out_dim,
            in_dim,
        })
    }

    fn apply_bf16(&self, x: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut out = Vec::with_capacity(self.out_dim);
        for r in 0..self.out_dim {
            let row = &self.weight[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for (&w, &xv) in row.iter().zip(x) {
                acc += w * xv;
            }
            if let Some(b) = &self.bias {
                acc += b[r];
            }
            out.push(bf16_to_f32(f32_to_bf16(acc)));
        }
        out
    }
}

fn sinusoidal_embedding_bf16(value: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    for i in 0..half {
        let freq = (-(100.0f32.ln()) * (i as f32) / (half as f32)).exp();
        let arg = value * freq * 100.0;
        out[i] = bf16_to_f32(f32_to_bf16(arg.cos()));
        out[half + i] = bf16_to_f32(f32_to_bf16(arg.sin()));
    }
    out
}

fn vec_f32_to_bf16_dev(vals: &[f32]) -> Result<DeviceBuffer<u16>> {
    let bf16: Vec<u16> = vals.iter().copied().map(f32_to_bf16).collect();
    DeviceBuffer::from_host(&bf16)
}

// ---------------------------------------------------------------------------
// Per-matrix mixed-precision linear layer (NVFP4 / MXFP8 / BF16 -> BF16/F32).
// ---------------------------------------------------------------------------

enum LinearWeight {
    Nvfp4 {
        weight: DeviceBuffer<u8>,
        scales: DeviceBuffer<u8>,
        global_scale: f32,
    },
    Mxfp8 {
        weight: DeviceBuffer<u8>,
        scales: DeviceBuffer<u8>,
    },
    Bf16 {
        weight: DeviceBuffer<u16>,
    },
}

struct Dory2Linear {
    weight: LinearWeight,
    bias: Option<DeviceBuffer<u16>>,
    out_dim: usize,
    in_dim: usize,
}

impl Dory2Linear {
    fn load(
        cp: &ModelOptCheckpoint,
        formats: Option<&BTreeMap<String, Dory2MatrixFormat>>,
        prefix: &str,
        out_dim: usize,
        in_dim: usize,
        has_bias: bool,
    ) -> Result<Self> {
        let w_name = format!("{prefix}.weight");
        let fmt = matrix_format(formats, &w_name)?;
        let weight = match fmt {
            Dory2MatrixFormat::Bf16 => LinearWeight::Bf16 {
                weight: read_bf16_dev(cp, &w_name, &[out_dim, in_dim])?,
            },
            Dory2MatrixFormat::Mxfp8 => {
                let (dtype, shape, w_bytes) = read_tensor_bytes(cp, &w_name)?;
                if dtype != "F8_E4M3" || shape != [out_dim, in_dim] {
                    return Err(invalid(format!("invalid MXFP8 weight {w_name}")));
                }
                let s_name = format!("{prefix}.weight_scale");
                let (sdtype, sshape, s_bytes) = read_tensor_bytes(cp, &s_name)?;
                if sdtype != "U8" || sshape != [out_dim, in_dim / 32] {
                    return Err(invalid(format!("invalid MXFP8 scale {s_name}")));
                }
                LinearWeight::Mxfp8 {
                    weight: DeviceBuffer::from_host(&w_bytes)?,
                    scales: DeviceBuffer::from_host(&s_bytes)?,
                }
            }
            Dory2MatrixFormat::Nvfp4 => {
                let (dtype, shape, w_bytes) = read_tensor_bytes(cp, &w_name)?;
                if dtype != "U8" || shape != [out_dim, in_dim / 2] {
                    return Err(invalid(format!("invalid NVFP4 weight {w_name}")));
                }
                let s_name = format!("{prefix}.weight_scale");
                let (sdtype, sshape, s_bytes) = read_tensor_bytes(cp, &s_name)?;
                if sdtype != "F8_E4M3" || sshape != [out_dim, in_dim / 16] {
                    return Err(invalid(format!("invalid NVFP4 scale {s_name}")));
                }
                let global_scale = read_f32_scalar(cp, &format!("{prefix}.weight_scale_2"))?;
                LinearWeight::Nvfp4 {
                    weight: DeviceBuffer::from_host(&w_bytes)?,
                    scales: DeviceBuffer::from_host(&s_bytes)?,
                    global_scale,
                }
            }
        };
        let bias = if has_bias {
            Some(read_bf16_dev(cp, &format!("{prefix}.bias"), &[out_dim])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            out_dim,
            in_dim,
        })
    }

    fn run_bf16(
        &self,
        input: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<u16>,
        rows: usize,
        gemm: &mut PrefillGemm,
        dequant_scratch: &mut DeviceBuffer<u16>,
        stream: &CudaStream,
    ) -> Result<()> {
        if rows <= 8 {
            return match &self.weight {
                LinearWeight::Nvfp4 {
                    weight,
                    scales,
                    global_scale,
                } => kernels::nvfp4_linear_bf16(
                    input,
                    weight,
                    scales,
                    self.bias.as_ref(),
                    output.output(),
                    *global_scale,
                    rows,
                    self.out_dim,
                    self.in_dim,
                    stream,
                ),
                LinearWeight::Mxfp8 { weight, scales } => kernels::mxfp8_linear_bf16(
                    input,
                    weight,
                    scales,
                    self.bias.as_ref(),
                    output.output(),
                    rows,
                    self.out_dim,
                    self.in_dim,
                    stream,
                ),
                LinearWeight::Bf16 { weight } => kernels::bf16_linear_bf16(
                    input,
                    weight,
                    self.bias.as_ref(),
                    output.output(),
                    rows,
                    self.out_dim,
                    self.in_dim,
                    stream,
                ),
            };
        }
        match &self.weight {
            LinearWeight::Bf16 { weight } => {
                gemm.run(
                    weight,
                    input,
                    output,
                    rows,
                    self.out_dim,
                    self.in_dim,
                    1.0,
                    stream,
                )?;
            }
            LinearWeight::Mxfp8 { weight, scales } => {
                kernels::dequant_mxfp8_bf16(
                    weight,
                    scales,
                    dequant_scratch.output(),
                    self.out_dim,
                    self.in_dim,
                    stream,
                )?;
                gemm.run(
                    dequant_scratch,
                    input,
                    output,
                    rows,
                    self.out_dim,
                    self.in_dim,
                    1.0,
                    stream,
                )?;
            }
            LinearWeight::Nvfp4 {
                weight,
                scales,
                global_scale,
            } => {
                kernels::dequant_nvfp4_bf16(
                    weight,
                    scales,
                    dequant_scratch.output(),
                    self.out_dim,
                    self.in_dim,
                    stream,
                )?;
                gemm.run(
                    dequant_scratch,
                    input,
                    output,
                    rows,
                    self.out_dim,
                    self.in_dim,
                    *global_scale,
                    stream,
                )?;
            }
        }
        if let Some(bias) = &self.bias {
            kernels::add_bias_bf16(output.inout(), bias, rows, self.out_dim, stream)?;
        }
        Ok(())
    }

    fn run_f32_small(
        &self,
        input: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<f32>,
        rows: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        match &self.weight {
            LinearWeight::Nvfp4 {
                weight,
                scales,
                global_scale,
            } => kernels::nvfp4_linear_f32(
                input,
                weight,
                scales,
                self.bias.as_ref(),
                output.output(),
                *global_scale,
                rows,
                self.out_dim,
                self.in_dim,
                stream,
            ),
            LinearWeight::Mxfp8 { weight, scales } => kernels::mxfp8_linear_f32(
                input,
                weight,
                scales,
                self.bias.as_ref(),
                output.output(),
                rows,
                self.out_dim,
                self.in_dim,
                stream,
            ),
            LinearWeight::Bf16 { weight } => kernels::bf16_linear_f32(
                input,
                weight,
                self.bias.as_ref(),
                output.output(),
                rows,
                self.out_dim,
                self.in_dim,
                stream,
            ),
        }
    }
}

/// Cached cuBLASLt BF16 GEMM plans for prefill (`rows > 8`).
struct PrefillGemm {
    lt: CublasLt,
    workspace: Rc<DeviceBuffer<u8>>,
    max_rows: usize,
    plans: HashMap<(usize, usize, usize), Bf16TnMatmulPlan>,
}

impl PrefillGemm {
    fn new(max_rows: usize) -> Result<Self> {
        Ok(Self {
            lt: CublasLt::new()?,
            workspace: Rc::new(DeviceBuffer::zeroed(32 * 1024 * 1024)?),
            max_rows,
            plans: HashMap::new(),
        })
    }

    fn ensure_plan(&mut self, n_bucket: usize, out: usize, cols: usize) -> Result<()> {
        let key = (n_bucket, out, cols);
        if let std::collections::hash_map::Entry::Vacant(entry) = self.plans.entry(key) {
            entry.insert(Bf16TnMatmulPlan::new_bf16_with_workspace(
                &self.lt,
                GemmShape {
                    m: out,
                    n: n_bucket,
                    k: cols,
                },
                Rc::clone(&self.workspace),
            )?);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        weight: &DeviceBuffer<u16>,
        input: &DeviceBuffer<u16>,
        output: &mut DeviceBuffer<u16>,
        rows: usize,
        out: usize,
        cols: usize,
        scale: f32,
        stream: &CudaStream,
    ) -> Result<()> {
        // Bucket `rows` to power-of-2 sizes so cuBLASLt never re-runs slow
        // heuristic searches on arbitrary prompt tail lengths; rows `0..rows`
        // stay in place and downstream kernels process only `rows`.
        let n_bucket = rows.next_power_of_two().max(16).min(self.max_rows);
        self.ensure_plan(n_bucket, out, cols)?;
        let key = (n_bucket, out, cols);
        self.plans[&key].run_scaled_bf16_on_stream(
            &self.lt,
            weight,
            input,
            output.output(),
            scale,
            stream,
        )
    }

    fn device_bytes(&self) -> usize {
        self.workspace.device_bytes()
    }
}

// ---------------------------------------------------------------------------
// Layer & precomputed loop-conditioning structures.
// ---------------------------------------------------------------------------

struct LoopAdapter {
    down_proj: Dory2Linear,
    up_proj: Dory2Linear,
}

#[allow(clippy::large_enum_variant)]
enum Mixer {
    LinearAttention {
        z_proj: Dory2Linear,
        v_proj: Dory2Linear,
        k_proj: Dory2Linear,
        q_proj: Dory2Linear,
        b_proj: Dory2Linear,
        a_proj: Dory2Linear,
        conv1d_weight: DeviceBuffer<u16>,
        a_log: DeviceBuffer<f32>,
        dt_bias: DeviceBuffer<f32>,
        norm_weight: DeviceBuffer<u16>,
        out_proj: Dory2Linear,
    },
    FullAttention {
        q_proj: Dory2Linear,
        k_proj: Dory2Linear,
        v_proj: Dory2Linear,
        o_proj: Dory2Linear,
    },
    Mlp {
        up_proj: Dory2Linear,
        down_proj: Dory2Linear,
    },
}

struct Layer {
    norm: DeviceBuffer<u16>,
    mixer: Mixer,
    adapter: Option<LoopAdapter>,
}

struct SublayerCond {
    scale: DeviceBuffer<u16>,
    shift: DeviceBuffer<u16>,
    gate: DeviceBuffer<u16>,
    adapter_gate: Option<DeviceBuffer<u16>>,
}

struct SeamCond {
    entry_scale: DeviceBuffer<u16>,
    entry_shift: DeviceBuffer<u16>,
    exit_gate: DeviceBuffer<u16>,
    input_mix: Option<DeviceBuffer<u16>>,
}

/// Precomputed conditioning vectors for one total loop budget `K in 1..=4`.
struct LoopScheduleTable {
    seams: Vec<SeamCond>,              // [K]
    recurrent: Vec<Vec<SublayerCond>>, // [K][n_recurrent_layers]
    output: Vec<SublayerCond>,         // [n_output_layers]
}

// ---------------------------------------------------------------------------
// Device state sets (attention KV + GDP conv/SSM states) and sequences.
// ---------------------------------------------------------------------------

pub(super) struct KvLayer {
    pub(super) key: DeviceBuffer<u16>,
    pub(super) value: DeviceBuffer<u16>,
}

pub(super) struct GdpLayerState {
    pub(super) conv: DeviceBuffer<u16>, // [3 * conv_dim]
    pub(super) ssm: DeviceBuffer<f32>,  // [hv * 32 * 64]
}

/// Complete attention KV + GDP recurrent state for one loop count (`K` target or `1` draft).
pub(super) struct Dory2StateSet {
    pub(super) num_loops: usize,
    pub(super) kv_mode: Dory2KvCacheMode,
    pub(super) capacity: usize,
    pub(super) position: usize,
    pub(super) kv_caches: Vec<KvLayer>,
    pub(super) gdp_states: Vec<GdpLayerState>,
    /// Mapping: for input layers `0..n_in`, recurrent `(loop, l)`, output `l` -> cache index.
    kv_slot_map: Vec<Vec<usize>>, // [physical_layer][loop_or_0] -> kv_caches index
    gdp_slot_map: Vec<Vec<usize>>, // [physical_layer][loop_or_0] -> gdp_states index
}

impl Dory2StateSet {
    fn new(
        config: &Dory2Config,
        kinds: &[Dory2LayerKind],
        num_loops: usize,
        kv_mode: Dory2KvCacheMode,
        capacity: usize,
    ) -> Result<Self> {
        let kv_width = config.num_key_value_heads * config.head_dim;
        let conv_elems = 3 * config.gdp_conv_dim();
        let ssm_elems = config.linear_num_value_heads * 32 * 64;
        let n_in = config.n_input_layers;
        let n_rec = config.n_recurrent_layers;

        let mut kv_caches = Vec::new();
        let mut gdp_states = Vec::new();
        let mut kv_slot_map = vec![Vec::new(); config.num_hidden_layers];
        let mut gdp_slot_map = vec![Vec::new(); config.num_hidden_layers];

        for (layer_idx, &kind) in kinds.iter().enumerate() {
            let is_recurrent = layer_idx >= n_in && layer_idx < n_in + n_rec;
            match kind {
                Dory2LayerKind::FullAttention => {
                    let count = if is_recurrent && kv_mode == Dory2KvCacheMode::PerLoop {
                        num_loops
                    } else {
                        1
                    };
                    for _ in 0..count {
                        let idx = kv_caches.len();
                        kv_caches.push(KvLayer {
                            key: DeviceBuffer::zeroed(capacity * kv_width)?,
                            value: DeviceBuffer::zeroed(capacity * kv_width)?,
                        });
                        kv_slot_map[layer_idx].push(idx);
                    }
                }
                Dory2LayerKind::LinearAttention => {
                    let count = if is_recurrent { num_loops } else { 1 };
                    for _ in 0..count {
                        let idx = gdp_states.len();
                        gdp_states.push(GdpLayerState {
                            conv: DeviceBuffer::zeroed(conv_elems)?,
                            ssm: DeviceBuffer::zeroed(ssm_elems)?,
                        });
                        gdp_slot_map[layer_idx].push(idx);
                    }
                }
                Dory2LayerKind::Mlp => {}
            }
        }

        Ok(Self {
            num_loops,
            kv_mode,
            capacity,
            position: 0,
            kv_caches,
            gdp_states,
            kv_slot_map,
            gdp_slot_map,
        })
    }

    fn kv_index(&self, layer_idx: usize, loop_idx: usize) -> usize {
        let slots = &self.kv_slot_map[layer_idx];
        if slots.len() == 1 {
            slots[0]
        } else {
            slots[loop_idx]
        }
    }

    fn gdp_index(&self, layer_idx: usize, loop_idx: usize) -> usize {
        let slots = &self.gdp_slot_map[layer_idx];
        if slots.len() == 1 {
            slots[0]
        } else {
            slots[loop_idx]
        }
    }

    fn reset(&mut self, stream: &CudaStream) -> Result<()> {
        self.position = 0;
        for gdp in &mut self.gdp_states {
            gdp.conv.zero_on_stream(stream)?;
            gdp.ssm.zero_on_stream(stream)?;
        }
        Ok(())
    }

    pub(super) fn device_bytes(&self) -> usize {
        let kv: usize = self
            .kv_caches
            .iter()
            .map(|c| c.key.device_bytes() + c.value.device_bytes())
            .sum();
        let gdp: usize = self
            .gdp_states
            .iter()
            .map(|g| g.conv.device_bytes() + g.ssm.device_bytes())
            .sum();
        kv + gdp
    }
}

struct PendingVerifyState {
    workspace_id: u64,
    sequence_id: u64,
    generation: u64,
    start: usize,
    block: Vec<u32>,
}

struct PendingDraftState {
    workspace_id: u64,
    sequence_id: u64,
    generation: u64,
    start: usize,
    anchor: u32,
    drafted: Vec<u32>,
}

/// Reusable workspace for Dory 2.0 prefill, decode, and self-speculative verify.
pub struct Dory2PrefillWorkspace {
    model_id: u64,
    workspace_id: u64,
    buffer_epoch: u64,
    next_spec_generation: u64,
    active_verify: Option<PendingVerifyState>,
    active_draft: Option<PendingDraftState>,
    capacity: usize,
    gemm: PrefillGemm,
    tokens_dev: DeviceBuffer<u32>,
    pos_dev: DeviceBuffer<u32>,
    hidden: DeviceBuffer<u16>,
    input_h: DeviceBuffer<u16>,
    state: DeviceBuffer<u16>,
    state_next: DeviceBuffer<u16>,
    loop_input: DeviceBuffer<u16>,
    loop_x: DeviceBuffer<u16>,
    normed: DeviceBuffer<u16>,
    branch_out: DeviceBuffer<u16>,
    adapter_mid: DeviceBuffer<u16>,
    adapter_mid_gated: DeviceBuffer<u16>,
    adapter_up: DeviceBuffer<u16>,
    mlp_mid: DeviceBuffer<u16>,
    attn_q: DeviceBuffer<u16>,
    attn_k: DeviceBuffer<u16>,
    attn_v: DeviceBuffer<u16>,
    attn_out: DeviceBuffer<u16>,
    attn_scratch: DeviceBuffer<f32>,
    gdp_z: DeviceBuffer<u16>,
    gdp_v: DeviceBuffer<u16>,
    gdp_k: DeviceBuffer<u16>,
    gdp_q: DeviceBuffer<u16>,
    gdp_b: DeviceBuffer<u16>,
    gdp_a: DeviceBuffer<u16>,
    gdp_mixed: DeviceBuffer<u16>,
    gdp_conv_out: DeviceBuffer<u16>,
    gdp_core_out: DeviceBuffer<u16>,
    gdp_normed: DeviceBuffer<u16>,
    single_hidden: DeviceBuffer<u16>,
    dequant_scratch: DeviceBuffer<u16>,
    verify_logits: DeviceBuffer<f32>,
    // Lazily allocated rollback snapshots for self-speculative verify/draft.
    target_conv_snaps: Vec<DeviceBuffer<u16>>,
    target_ssm_snaps: Vec<DeviceBuffer<f32>>,
    draft_conv_snaps: Vec<DeviceBuffer<u16>>,
    draft_ssm_snaps: Vec<DeviceBuffer<f32>>,
}

impl Dory2PrefillWorkspace {
    /// Maximum tokens handled in a single prefill call.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Device bytes owned by this workspace.
    pub fn device_bytes(&self) -> usize {
        let snaps: usize = self
            .target_conv_snaps
            .iter()
            .chain(&self.draft_conv_snaps)
            .map(DeviceBuffer::device_bytes)
            .sum::<usize>()
            + self
                .target_ssm_snaps
                .iter()
                .chain(&self.draft_ssm_snaps)
                .map(DeviceBuffer::device_bytes)
                .sum::<usize>();
        self.gemm.device_bytes()
            + self.tokens_dev.device_bytes()
            + self.pos_dev.device_bytes()
            + self.hidden.device_bytes()
            + self.input_h.device_bytes()
            + self.state.device_bytes()
            + self.state_next.device_bytes()
            + self.loop_input.device_bytes()
            + self.loop_x.device_bytes()
            + self.normed.device_bytes()
            + self.branch_out.device_bytes()
            + self.adapter_mid.device_bytes()
            + self.adapter_mid_gated.device_bytes()
            + self.adapter_up.device_bytes()
            + self.mlp_mid.device_bytes()
            + self.attn_q.device_bytes()
            + self.attn_k.device_bytes()
            + self.attn_v.device_bytes()
            + self.attn_out.device_bytes()
            + self.attn_scratch.device_bytes()
            + self.gdp_z.device_bytes()
            + self.gdp_v.device_bytes()
            + self.gdp_k.device_bytes()
            + self.gdp_q.device_bytes()
            + self.gdp_b.device_bytes()
            + self.gdp_a.device_bytes()
            + self.gdp_mixed.device_bytes()
            + self.gdp_conv_out.device_bytes()
            + self.gdp_core_out.device_bytes()
            + self.gdp_normed.device_bytes()
            + self.single_hidden.device_bytes()
            + self.dequant_scratch.device_bytes()
            + self.verify_logits.device_bytes()
            + snaps
    }

    fn next_generation(&mut self) -> u64 {
        self.next_spec_generation = self.next_spec_generation.wrapping_add(1).max(1);
        self.next_spec_generation
    }

    fn clear_sequence_pending(&mut self, sequence_id: u64) {
        if self
            .active_verify
            .as_ref()
            .is_some_and(|v| v.sequence_id == sequence_id)
        {
            self.active_verify = None;
        }
        if self
            .active_draft
            .as_ref()
            .is_some_and(|d| d.sequence_id == sequence_id)
        {
            self.active_draft = None;
        }
    }

    fn ensure_target_snapshots(&mut self, slots: usize, conv_dim: usize, hv: usize) -> Result<()> {
        if self.target_conv_snaps.len() == slots {
            return Ok(());
        }
        let conv_elems = MAX_VERIFY_TOKENS * 3 * conv_dim;
        let ssm_elems = MAX_VERIFY_TOKENS * hv * 32 * 64;
        self.target_conv_snaps = (0..slots)
            .map(|_| DeviceBuffer::zeroed(conv_elems))
            .collect::<Result<Vec<_>>>()?;
        self.target_ssm_snaps = (0..slots)
            .map(|_| DeviceBuffer::zeroed(ssm_elems))
            .collect::<Result<Vec<_>>>()?;
        Ok(())
    }

    fn ensure_draft_snapshots(&mut self, slots: usize, conv_dim: usize, hv: usize) -> Result<()> {
        if self.draft_conv_snaps.len() == slots {
            return Ok(());
        }
        let conv_elems = MAX_VERIFY_TOKENS * 3 * conv_dim;
        let ssm_elems = MAX_VERIFY_TOKENS * hv * 32 * 64;
        self.draft_conv_snaps = (0..slots)
            .map(|_| DeviceBuffer::zeroed(conv_elems))
            .collect::<Result<Vec<_>>>()?;
        self.draft_ssm_snaps = (0..slots)
            .map(|_| DeviceBuffer::zeroed(ssm_elems))
            .collect::<Result<Vec<_>>>()?;
        Ok(())
    }
}

/// Per-sequence state for Dory 2.0 (target KV/GDP state, optional 1-loop draft
/// state for self-speculation, logits buffers, and captured decode CUDA graphs).
pub struct Dory2Sequence {
    // Captured graphs reference buffers below and the workspace; drop them first.
    target_decode_graph: Option<(u64, u64, CudaGraphExec)>,
    target_verify_graph: Option<(u64, u64, usize, CudaGraphExec)>,
    draft_decode_graph: Option<(u64, u64, CudaGraphExec)>,
    draft_catchup_graph: Option<(u64, u64, CudaGraphExec)>,
    model_id: u64,
    sequence_id: u64,
    pub(super) valid: bool,
    pub(super) target: Dory2StateSet,
    pub(super) draft: Option<Dory2StateSet>,
    decode_token: DeviceBuffer<u32>,
    decode_pos: DeviceBuffer<u32>,
    decode_len: DeviceBuffer<u32>,
    logits: DeviceBuffer<f32>,
    argmax_id: DeviceBuffer<u32>,
    argmax_val: DeviceBuffer<f32>,
    pending_verify: Option<PendingVerifyState>,
    pending_draft: Option<PendingDraftState>,
}

impl Dory2Sequence {
    /// Current committed token position in the sequence.
    pub fn position(&self) -> usize {
        self.target.position
    }

    /// Maximum sequence length supported by this allocation.
    pub fn capacity(&self) -> usize {
        self.target.capacity
    }

    /// Returns whether this sequence holds a 1-loop draft cache set.
    pub fn has_draft(&self) -> bool {
        self.draft.is_some()
    }

    /// Returns whether this sequence holds an uncommitted speculative verify or draft.
    pub(super) fn has_pending_speculation(&self) -> bool {
        self.pending_verify.is_some() || self.pending_draft.is_some()
    }

    /// Resets KV positions and zeroes GDP recurrent states for sequence reuse.
    pub fn reset(&mut self, model: &Dory2Model) -> Result<()> {
        model.check_sequence(self)?;
        self.target.reset(&model.stream)?;
        if let Some(draft) = &mut self.draft {
            draft.reset(&model.stream)?;
        }
        self.pending_verify = None;
        self.pending_draft = None;
        self.valid = true;
        model.synchronize()
    }

    /// Device bytes owned by this sequence.
    pub fn device_bytes(&self) -> usize {
        self.target.device_bytes()
            + self.draft.as_ref().map_or(0, Dory2StateSet::device_bytes)
            + self.decode_token.device_bytes()
            + self.decode_pos.device_bytes()
            + self.logits.device_bytes()
            + self.argmax_id.device_bytes()
            + self.argmax_val.device_bytes()
    }
}

/// Resident Dory 2.0 model weights and precomputed loop-conditioning tables.
pub struct Dory2Model {
    model_id: u64,
    config: Dory2Config,
    kv_mode: Dory2KvCacheMode,
    layer_kinds: Vec<Dory2LayerKind>,
    pub(super) stream: CudaStream,
    embedding: DeviceBuffer<u16>,
    layers: Vec<Layer>,
    seam_entry_norm: DeviceBuffer<u16>,
    state_update_proj: Dory2Linear,
    base_alpha_raw: DeviceBuffer<u16>,
    norm_f: DeviceBuffer<u16>,
    lm_head: Dory2Linear,
    /// Precomputed loop tables indexed by `num_loops - 1` (`0..4`).
    loop_tables: Vec<LoopScheduleTable>,
}

impl Dory2Model {
    /// Loads a Dory 2.0 checkpoint (mixed NVFP4+MXFP8+BF16 or plain BF16).
    pub fn load(
        model_dir: &Path,
        loops_override: Option<usize>,
        kv_mode_override: Option<Dory2KvCacheMode>,
    ) -> Result<Self> {
        let config = Dory2Config::load(model_dir, loops_override, kv_mode_override)?;
        let kv_mode = config.kv_cache_mode()?;
        let layer_kinds = config.layer_kinds()?;
        let formats = config.load_quantization_formats(model_dir)?;
        let cp = ModelOptCheckpoint::open(model_dir)?;
        let stream = CudaStream::new_non_blocking()?;

        let h = config.hidden_size;
        let f = config.intermediate_size;
        let q_dim = config.num_attention_heads * config.head_dim;
        let kv_dim = config.num_key_value_heads * config.head_dim;
        let gdp_v_dim = config.gdp_value_dim();
        let gdp_k_dim = config.gdp_key_dim();
        let m = config.linear_num_householder;
        let hv = config.linear_num_value_heads;
        let conv_dim = config.gdp_conv_dim();
        let rank = config.loop_adapter_rank;
        let cond_dim = config.loop_conditioning_hidden_size;

        let embedding = read_bf16_dev(&cp, "model.embed_tokens.weight", &[config.vocab_size, h])?;
        let norm_f = read_bf16_dev(&cp, "model.norm_f.weight", &[h])?;
        let lm_head = Dory2Linear::load(
            &cp,
            formats.as_ref(),
            "lm_head",
            config.vocab_size,
            h,
            false,
        )?;
        let seam_entry_norm = read_bf16_dev(&cp, "model.loop_seam.entry_norm.weight", &[h])?;
        let state_update_proj =
            Dory2Linear::load(&cp, formats.as_ref(), "model.state_update.proj", h, h, true)?;
        let base_alpha_raw = read_bf16_dev(&cp, "model.state_update.base_alpha_raw", &[h])?;

        // Load layers and collect conditioning heads on host for precomputing loop tables.
        struct HostLayerCondHeads {
            gamma: HostLinear,
            beta: HostLinear,
            gate: HostLinear,
            adapter_gate: Option<HostLinear>,
        }

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        let mut cond_heads = Vec::new();
        for (i, &kind) in layer_kinds.iter().enumerate() {
            let base = format!("model.layers.{i}");
            let norm = read_bf16_dev(&cp, &format!("{base}.norm.weight"), &[h])?;
            let mixer = match kind {
                Dory2LayerKind::LinearAttention => {
                    let mp = format!("{base}.mixer");
                    let z_proj = Dory2Linear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{mp}.z_proj"),
                        gdp_v_dim,
                        h,
                        false,
                    )?;
                    let v_proj = Dory2Linear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{mp}.v_proj"),
                        m * gdp_v_dim,
                        h,
                        false,
                    )?;
                    let k_proj = Dory2Linear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{mp}.k_proj"),
                        m * gdp_k_dim,
                        h,
                        false,
                    )?;
                    let q_proj = Dory2Linear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{mp}.q_proj"),
                        gdp_k_dim,
                        h,
                        false,
                    )?;
                    let b_proj = Dory2Linear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{mp}.b_proj"),
                        m * hv,
                        h,
                        false,
                    )?;
                    let a_proj = Dory2Linear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{mp}.a_proj"),
                        hv,
                        h,
                        false,
                    )?;
                    let conv1d_weight =
                        read_bf16_dev(&cp, &format!("{mp}.conv1d.weight"), &[conv_dim, 1, 4])?;
                    let a_log_f32: Vec<f32> = read_bf16_vec(&cp, &format!("{mp}.A_log"), &[hv])?
                        .into_iter()
                        .map(bf16_to_f32)
                        .collect();
                    let dt_bias_f32: Vec<f32> =
                        read_bf16_vec(&cp, &format!("{mp}.dt_bias"), &[hv])?
                            .into_iter()
                            .map(bf16_to_f32)
                            .collect();
                    let norm_weight =
                        read_bf16_dev(&cp, &format!("{mp}.norm.weight"), &[gdp_v_dim])?;
                    let out_proj = Dory2Linear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{mp}.out_proj"),
                        h,
                        gdp_v_dim,
                        false,
                    )?;
                    Mixer::LinearAttention {
                        z_proj,
                        v_proj,
                        k_proj,
                        q_proj,
                        b_proj,
                        a_proj,
                        conv1d_weight,
                        a_log: DeviceBuffer::from_host(&a_log_f32)?,
                        dt_bias: DeviceBuffer::from_host(&dt_bias_f32)?,
                        norm_weight,
                        out_proj,
                    }
                }
                Dory2LayerKind::FullAttention => {
                    let mp = format!("{base}.mixer");
                    Mixer::FullAttention {
                        q_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{mp}.q_proj"),
                            q_dim,
                            h,
                            false,
                        )?,
                        k_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{mp}.k_proj"),
                            kv_dim,
                            h,
                            false,
                        )?,
                        v_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{mp}.v_proj"),
                            kv_dim,
                            h,
                            false,
                        )?,
                        o_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{mp}.o_proj"),
                            h,
                            q_dim,
                            false,
                        )?,
                    }
                }
                Dory2LayerKind::Mlp => {
                    let mp = format!("{base}.mixer");
                    Mixer::Mlp {
                        up_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{mp}.up_proj"),
                            f,
                            h,
                            false,
                        )?,
                        down_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{mp}.down_proj"),
                            h,
                            f,
                            false,
                        )?,
                    }
                }
            };

            let adapter = if i >= config.n_input_layers {
                let lc = format!("{base}.loop_conditioning");
                cond_heads.push(HostLayerCondHeads {
                    gamma: HostLinear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{lc}.gamma_head"),
                        h,
                        cond_dim,
                        true,
                    )?,
                    beta: HostLinear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{lc}.beta_head"),
                        h,
                        cond_dim,
                        true,
                    )?,
                    gate: HostLinear::load(
                        &cp,
                        formats.as_ref(),
                        &format!("{lc}.gate_head"),
                        h,
                        cond_dim,
                        true,
                    )?,
                    adapter_gate: if rank > 0 {
                        Some(HostLinear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{lc}.adapter_gate"),
                            rank,
                            cond_dim,
                            true,
                        )?)
                    } else {
                        None
                    },
                });
                if rank > 0 {
                    Some(LoopAdapter {
                        down_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{lc}.down_proj"),
                            rank,
                            h,
                            false,
                        )?,
                        up_proj: Dory2Linear::load(
                            &cp,
                            formats.as_ref(),
                            &format!("{lc}.up_proj"),
                            h,
                            rank,
                            false,
                        )?,
                    })
                } else {
                    None
                }
            } else {
                None
            };

            layers.push(Layer {
                norm,
                mixer,
                adapter,
            });
        }

        // Precompute exact conditioning tables for every loop count K in 1..=4.
        let cond_mlp0 = HostLinear::load(
            &cp,
            formats.as_ref(),
            "model.loop_conditioner.mlp.0",
            cond_dim,
            2 * cond_dim,
            true,
        )?;
        let cond_mlp2 = HostLinear::load(
            &cp,
            formats.as_ref(),
            "model.loop_conditioner.mlp.2",
            cond_dim,
            cond_dim,
            true,
        )?;
        let seam_gamma = HostLinear::load(
            &cp,
            formats.as_ref(),
            "model.loop_seam.entry_gamma",
            h,
            cond_dim,
            true,
        )?;
        let seam_beta = HostLinear::load(
            &cp,
            formats.as_ref(),
            "model.loop_seam.entry_beta",
            h,
            cond_dim,
            true,
        )?;
        let seam_exit = HostLinear::load(
            &cp,
            formats.as_ref(),
            "model.loop_seam.exit_gate",
            h,
            cond_dim,
            true,
        )?;
        let seam_input_mix = if config.loop_input_mixing {
            Some(HostLinear::load(
                &cp,
                formats.as_ref(),
                "model.loop_seam.input_mix",
                h,
                cond_dim,
                true,
            )?)
        } else {
            None
        };

        let eval_cond = |progress: f32, budget: f32| -> Vec<f32> {
            let mut inp = sinusoidal_embedding_bf16(progress, cond_dim);
            inp.extend(sinusoidal_embedding_bf16(budget, cond_dim));
            let mut h1 = cond_mlp0.apply_bf16(&inp);
            for v in &mut h1 {
                let s = *v / (1.0 + (-*v).exp());
                *v = bf16_to_f32(f32_to_bf16(s));
            }
            cond_mlp2.apply_bf16(&h1)
        };
        let build_sublayer = |heads: &HostLayerCondHeads, c: &[f32]| -> Result<SublayerCond> {
            let scale: Vec<f32> = heads
                .gamma
                .apply_bf16(c)
                .into_iter()
                .map(|v| bf16_to_f32(f32_to_bf16(1.0 + v)))
                .collect();
            let shift = heads.beta.apply_bf16(c);
            let gate: Vec<f32> = heads
                .gate
                .apply_bf16(c)
                .into_iter()
                .map(|v| bf16_to_f32(f32_to_bf16(1.0 + v)))
                .collect();
            let adapter_gate = match &heads.adapter_gate {
                Some(ag) => Some(vec_f32_to_bf16_dev(&ag.apply_bf16(c))?),
                None => None,
            };
            Ok(SublayerCond {
                scale: vec_f32_to_bf16_dev(&scale)?,
                shift: vec_f32_to_bf16_dev(&shift)?,
                gate: vec_f32_to_bf16_dev(&gate)?,
                adapter_gate,
            })
        };

        let kmax = config.loop_conditioning_max_loops;
        let max_table_loops = config.n_recurrent_loops.max(kmax);
        let mut loop_tables = Vec::with_capacity(max_table_loops);
        for k in 1..=max_table_loops {
            let budget = (k.min(kmax) as f32) / (kmax as f32);
            let mut seams = Vec::with_capacity(k);
            let mut recurrent = Vec::with_capacity(k);
            for step in 0..k {
                let progress = (step + 1) as f32 / (k as f32);
                let c = eval_cond(progress, budget);
                let entry_scale: Vec<f32> = seam_gamma
                    .apply_bf16(&c)
                    .into_iter()
                    .map(|v| bf16_to_f32(f32_to_bf16(1.0 + v)))
                    .collect();
                let entry_shift = seam_beta.apply_bf16(&c);
                let prior = if step == 0 { 1.0 } else { 0.0 };
                let exit_gate: Vec<f32> = seam_exit
                    .apply_bf16(&c)
                    .into_iter()
                    .map(|v| bf16_to_f32(f32_to_bf16(prior + v)))
                    .collect();
                let input_mix = match &seam_input_mix {
                    Some(im) => Some(vec_f32_to_bf16_dev(&im.apply_bf16(&c))?),
                    None => None,
                };
                seams.push(SeamCond {
                    entry_scale: vec_f32_to_bf16_dev(&entry_scale)?,
                    entry_shift: vec_f32_to_bf16_dev(&entry_shift)?,
                    exit_gate: vec_f32_to_bf16_dev(&exit_gate)?,
                    input_mix,
                });
                let mut layer_conds = Vec::with_capacity(config.n_recurrent_layers);
                for heads in &cond_heads[..config.n_recurrent_layers] {
                    layer_conds.push(build_sublayer(heads, &c)?);
                }
                recurrent.push(layer_conds);
            }
            let c_out = eval_cond(1.0, budget);
            let mut output = Vec::with_capacity(config.n_output_layers);
            for o in 0..config.n_output_layers {
                output.push(build_sublayer(
                    &cond_heads[config.n_recurrent_layers + o],
                    &c_out,
                )?);
            }
            loop_tables.push(LoopScheduleTable {
                seams,
                recurrent,
                output,
            });
        }

        let model_id = NEXT_MODEL_ID.fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            model_id,
            config,
            kv_mode,
            layer_kinds,
            stream,
            embedding,
            layers,
            seam_entry_norm,
            state_update_proj,
            base_alpha_raw,
            norm_f,
            lm_head,
            loop_tables,
        })
    }

    /// Returns the validated checkpoint configuration.
    pub fn config(&self) -> &Dory2Config {
        &self.config
    }

    /// Returns the active attention KV cache mode across recurrent loops.
    pub fn kv_mode(&self) -> Dory2KvCacheMode {
        self.kv_mode
    }

    /// Synchronizes the model's CUDA stream.
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize()
    }

    pub(super) fn model_id(&self) -> u64 {
        self.model_id
    }

    pub(super) fn check_sequence(&self, seq: &Dory2Sequence) -> Result<()> {
        if seq.model_id != self.model_id {
            return Err(invalid(
                "Dory2Sequence belongs to a different Dory2Model instance",
            ));
        }
        Ok(())
    }

    fn check_workspace(&self, ws: &Dory2PrefillWorkspace) -> Result<()> {
        if ws.model_id != self.model_id {
            return Err(invalid(
                "Dory2PrefillWorkspace belongs to a different Dory2Model instance",
            ));
        }
        Ok(())
    }

    /// Creates a bounded LRU hybrid prefix cache bound to this model instance.
    pub fn new_prefix_cache(&self, budget: usize) -> Dory2PrefixCache {
        Dory2PrefixCache::new(self, budget)
    }

    /// Allocates a reusable workspace for prefill, decode, and self-speculation.
    pub fn new_workspace(&self, max_rows: usize) -> Result<Dory2PrefillWorkspace> {
        let c = &self.config;
        let cap = max_rows.max(MAX_VERIFY_TOKENS);
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let gdp_v_dim = c.gdp_value_dim();
        let gdp_k_dim = c.gdp_key_dim();
        let m = c.linear_num_householder;
        let hv = c.linear_num_value_heads;
        let conv_dim = c.gdp_conv_dim();
        let rank = c.loop_adapter_rank.max(32);
        let max_mat_elems = (f * h).max(m * gdp_v_dim * h);

        Ok(Dory2PrefillWorkspace {
            model_id: self.model_id,
            workspace_id: NEXT_WORKSPACE_ID.fetch_add(1, Ordering::Relaxed),
            buffer_epoch: 0,
            next_spec_generation: 0,
            active_verify: None,
            active_draft: None,
            capacity: cap,
            gemm: PrefillGemm::new(cap)?,
            tokens_dev: DeviceBuffer::zeroed(cap)?,
            pos_dev: DeviceBuffer::zeroed(cap)?,
            hidden: DeviceBuffer::zeroed(cap * h)?,
            input_h: DeviceBuffer::zeroed(cap * h)?,
            state: DeviceBuffer::zeroed(cap * h)?,
            state_next: DeviceBuffer::zeroed(cap * h)?,
            loop_input: DeviceBuffer::zeroed(cap * h)?,
            loop_x: DeviceBuffer::zeroed(cap * h)?,
            normed: DeviceBuffer::zeroed(cap * h)?,
            branch_out: DeviceBuffer::zeroed(cap * h)?,
            adapter_mid: DeviceBuffer::zeroed(cap * rank)?,
            adapter_mid_gated: DeviceBuffer::zeroed(cap * rank)?,
            adapter_up: DeviceBuffer::zeroed(cap * h)?,
            mlp_mid: DeviceBuffer::zeroed(cap * f)?,
            attn_q: DeviceBuffer::zeroed(cap * q_dim)?,
            attn_k: DeviceBuffer::zeroed(cap * kv_dim)?,
            attn_v: DeviceBuffer::zeroed(cap * kv_dim)?,
            attn_out: DeviceBuffer::zeroed(cap * q_dim)?,
            attn_scratch: DeviceBuffer::zeroed(kernels::attention_128_workspace_len(
                cap,
                c.num_attention_heads,
                8,
            ))?,
            gdp_z: DeviceBuffer::zeroed(cap * gdp_v_dim)?,
            gdp_v: DeviceBuffer::zeroed(cap * m * gdp_v_dim)?,
            gdp_k: DeviceBuffer::zeroed(cap * m * gdp_k_dim)?,
            gdp_q: DeviceBuffer::zeroed(cap * gdp_k_dim)?,
            gdp_b: DeviceBuffer::zeroed(cap * m * hv)?,
            gdp_a: DeviceBuffer::zeroed(cap * hv)?,
            gdp_mixed: DeviceBuffer::zeroed(cap * conv_dim)?,
            gdp_conv_out: DeviceBuffer::zeroed(cap * conv_dim)?,
            gdp_core_out: DeviceBuffer::zeroed(cap * gdp_v_dim)?,
            gdp_normed: DeviceBuffer::zeroed(cap * gdp_v_dim)?,
            single_hidden: DeviceBuffer::zeroed(h)?,
            dequant_scratch: DeviceBuffer::zeroed(max_mat_elems)?,
            verify_logits: DeviceBuffer::zeroed(MAX_VERIFY_TOKENS * c.vocab_size)?,
            target_conv_snaps: Vec::new(),
            target_ssm_snaps: Vec::new(),
            draft_conv_snaps: Vec::new(),
            draft_ssm_snaps: Vec::new(),
        })
    }

    /// Allocates a sequence with KV + GDP recurrent states for `capacity` tokens.
    /// When `enable_self_spec` is true and `n_recurrent_loops > 1`, also allocates
    /// the lightweight 1-loop draft cache set for `loop_draft` self-speculation.
    pub fn new_sequence(&self, capacity: usize, enable_self_spec: bool) -> Result<Dory2Sequence> {
        if capacity == 0 || capacity > self.config.max_position_embeddings {
            return Err(invalid(format!("invalid sequence capacity {capacity}")));
        }
        if enable_self_spec
            && self.config.n_recurrent_loops > 1
            && self.kv_mode == Dory2KvCacheMode::LastLoop
        {
            return Err(invalid(
                "self-speculative decoding requires per_loop KV cache mode",
            ));
        }
        let target = Dory2StateSet::new(
            &self.config,
            &self.layer_kinds,
            self.config.n_recurrent_loops,
            self.kv_mode,
            capacity,
        )?;
        let draft = if enable_self_spec && self.config.n_recurrent_loops > 1 {
            Some(Dory2StateSet::new(
                &self.config,
                &self.layer_kinds,
                1,
                Dory2KvCacheMode::PerLoop,
                capacity,
            )?)
        } else {
            None
        };
        Ok(Dory2Sequence {
            target_decode_graph: None,
            target_verify_graph: None,
            draft_decode_graph: None,
            draft_catchup_graph: None,
            model_id: self.model_id,
            sequence_id: NEXT_SEQUENCE_ID.fetch_add(1, Ordering::Relaxed),
            valid: true,
            target,
            draft,
            decode_token: DeviceBuffer::zeroed(1)?,
            decode_pos: DeviceBuffer::zeroed(1)?,
            decode_len: DeviceBuffer::zeroed(1)?,
            logits: DeviceBuffer::zeroed(self.config.vocab_size)?,
            argmax_id: DeviceBuffer::zeroed(1)?,
            argmax_val: DeviceBuffer::zeroed(1)?,
            pending_verify: None,
            pending_draft: None,
        })
    }

    /// Pre-builds all cuBLASLt prefill GEMM plans for power-of-2 row buckets up
    /// to `ws.capacity()` so live requests never stall on heuristic searches.
    pub fn warm_prefill_plans(&self, ws: &mut Dory2PrefillWorkspace) -> Result<()> {
        self.check_workspace(ws)?;
        let c = &self.config;
        let h = c.hidden_size;
        let f = c.intermediate_size;
        let q_dim = c.num_attention_heads * c.head_dim;
        let kv_dim = c.num_key_value_heads * c.head_dim;
        let gdp_v_dim = c.gdp_value_dim();
        let gdp_k_dim = c.gdp_key_dim();
        let m = c.linear_num_householder;
        let hv = c.linear_num_value_heads;
        let rank = c.loop_adapter_rank;

        let mut shapes = vec![
            (h, h),
            (f, h),
            (h, f),
            (q_dim, h),
            (kv_dim, h),
            (h, q_dim),
            (gdp_v_dim, h),
            (m * gdp_v_dim, h),
            (m * gdp_k_dim, h),
            (gdp_k_dim, h),
            (m * hv, h),
            (hv, h),
            (h, gdp_v_dim),
        ];
        if rank > 0 {
            shapes.push((rank, h));
            shapes.push((h, rank));
        }
        shapes.sort_unstable();
        shapes.dedup();

        let mut bucket = 16usize;
        while bucket <= ws.capacity {
            for &(out, cols) in &shapes {
                ws.gemm.ensure_plan(bucket, out, cols)?;
            }
            bucket *= 2;
        }
        Ok(())
    }

    /// Prefills `tokens` without computing LM-head logits (for intermediate chunks).
    /// When the sequence holds a draft cache set, keeps the 1-loop draft state in sync.
    pub fn prefill_hidden(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        tokens: &[u32],
    ) -> Result<()> {
        self.prefill_inner(ws, seq, tokens, false)
    }

    /// Prefills `tokens` and computes final-token F32 logits into `seq.logits`.
    pub fn prefill(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        tokens: &[u32],
    ) -> Result<()> {
        self.prefill_inner(ws, seq, tokens, true)
    }

    fn prefill_inner(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        tokens: &[u32],
        compute_logits: bool,
    ) -> Result<()> {
        self.check_workspace(ws)?;
        self.check_sequence(seq)?;
        if !seq.valid {
            return Err(invalid(
                "sequence state is invalid; call reset() before prefill",
            ));
        }
        if tokens.is_empty() || tokens.len() > ws.capacity {
            return Err(invalid(format!(
                "prefill chunk len {} out of bounds (workspace cap {})",
                tokens.len(),
                ws.capacity
            )));
        }
        if seq.target.position + tokens.len() > seq.target.capacity {
            return Err(invalid("prefill exceeds sequence capacity"));
        }
        seq.pending_verify = None;
        seq.pending_draft = None;
        ws.clear_sequence_pending(seq.sequence_id);
        let start = seq.target.position;
        let rows = tokens.len();
        let positions: Vec<u32> = (start as u32..(start + rows) as u32).collect();
        // `self.stream` is non-blocking; complete any prior work reading
        // `ws.tokens_dev` / `ws.pos_dev` before overwriting them via default-stream H2D copy.
        self.synchronize()?;
        ws.tokens_dev.copy_prefix_from_host(tokens)?;
        ws.pos_dev.copy_prefix_from_host(&positions)?;

        // Sync draft cache set first when present (1 loop, no logits needed).
        if let Some(draft) = &mut seq.draft {
            debug_assert_eq!(draft.position, start);
            self.enqueue_backbone(
                ws,
                draft,
                BackboneInputs::Workspace,
                rows,
                SnapshotMode::None,
            )?;
            draft.position = start + rows;
        }

        // Run target cache set at `n_recurrent_loops`.
        self.enqueue_backbone(
            ws,
            &mut seq.target,
            BackboneInputs::Workspace,
            rows,
            SnapshotMode::None,
        )?;
        seq.target.position = start + rows;

        if compute_logits {
            let h = self.config.hidden_size;
            ws.single_hidden.copy_range_from_device_on_stream(
                0,
                &ws.normed,
                (rows - 1) * h,
                h,
                &self.stream,
            )?;
            self.lm_head
                .run_f32_small(&ws.single_hidden, &mut seq.logits, 1, &self.stream)?;
        }
        Ok(())
    }

    /// Decodes a single token on the target state set (using a captured CUDA graph
    /// after warmup), updating `seq.logits`. Also keeps the draft state set in sync
    /// if present (for non-speculative fallback steps).
    pub fn decode(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        token: u32,
    ) -> Result<()> {
        self.check_workspace(ws)?;
        self.check_sequence(seq)?;
        if !seq.valid {
            return Err(invalid(
                "sequence state is invalid; call reset() before decode",
            ));
        }
        if seq.target.position >= seq.target.capacity {
            return Err(invalid("decode exceeds sequence capacity"));
        }
        seq.pending_verify = None;
        seq.pending_draft = None;
        ws.clear_sequence_pending(seq.sequence_id);
        let pos = seq.target.position as u32;
        lfm2_decode_inputs_on_stream(
            token,
            pos,
            seq.decode_token.output(),
            seq.decode_pos.output(),
            seq.decode_len.output(),
            &self.stream,
        )?;

        if seq.draft.is_some() {
            self.run_decode_graph(ws, seq, true, false)?;
            seq.draft.as_mut().unwrap().position = pos as usize + 1;
        }
        self.run_decode_graph(ws, seq, false, true)?;
        seq.target.position = pos as usize + 1;
        Ok(())
    }

    /// Runs `steps` self-speculative 1-loop draft steps starting from `anchor`,
    /// invoking `sample_draft(logits_f32)` after each step to select the drafted token
    /// (allowing both greedy and exact stochastic proposal recording).
    ///
    /// Snapshots each post-step draft GDP state so [`accept_verified`] can synchronize
    /// the draft cache set in O(1) without re-running rejected tokens.
    pub fn draft_self_speculative(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        anchor: u32,
        steps: usize,
        mut sample_draft: impl FnMut(&[f32]) -> Result<u32>,
    ) -> Result<Vec<u32>> {
        self.check_workspace(ws)?;
        self.check_sequence(seq)?;
        if !seq.valid {
            return Err(invalid(
                "sequence state is invalid; call reset() before drafting",
            ));
        }
        if self.config.n_recurrent_loops > 1 && self.kv_mode == Dory2KvCacheMode::LastLoop {
            return Err(invalid(
                "self-speculative decoding requires per_loop KV cache mode",
            ));
        }
        if steps == 0 || steps + 1 > MAX_VERIFY_TOKENS {
            return Err(invalid(format!("invalid draft steps {steps}")));
        }
        let Some(draft) = seq.draft.as_ref() else {
            return Err(invalid("sequence has no draft cache set for loop_draft"));
        };
        if draft.position != seq.target.position {
            return Err(invalid("draft and target positions out of sync"));
        }
        if draft.position + steps + 1 > draft.capacity {
            return Err(invalid("self-speculative draft exceeds sequence capacity"));
        }
        if seq.pending_verify.is_some() {
            return Err(invalid(
                "cannot start draft while sequence has an unaccepted verification",
            ));
        }
        let draft_start = draft.position;
        let draft_slots = draft.gdp_states.len();
        // Invalidate sequence and any prior workspace/sequence draft snapshots
        // before mutating draft state or invoking the fallible sampler callback.
        seq.valid = false;
        ws.active_draft = None;
        seq.pending_draft = None;
        ws.ensure_draft_snapshots(
            draft_slots,
            self.config.gdp_conv_dim(),
            self.config.linear_num_value_heads,
        )?;
        let generation = ws.next_generation();

        let conv_elems = 3 * self.config.gdp_conv_dim();
        let ssm_elems = self.config.linear_num_value_heads * 32 * 64;
        let mut drafted = Vec::with_capacity(steps);
        let mut cur_token = anchor;

        for step in 0..steps {
            let pos = (draft_start + step) as u32;
            lfm2_decode_inputs_on_stream(
                cur_token,
                pos,
                seq.decode_token.output(),
                seq.decode_pos.output(),
                seq.decode_len.output(),
                &self.stream,
            )?;
            self.run_decode_graph(ws, seq, true, true)?;
            seq.draft.as_mut().unwrap().position = pos as usize + 1;

            // Snapshot post-step draft GDP states for O(1) rollback on partial acceptance.
            let draft_ref = seq.draft.as_ref().unwrap();
            for (slot, gdp) in draft_ref.gdp_states.iter().enumerate() {
                ws.draft_conv_snaps[slot].copy_range_from_device_on_stream(
                    step * conv_elems,
                    &gdp.conv,
                    0,
                    conv_elems,
                    &self.stream,
                )?;
                ws.draft_ssm_snaps[slot].copy_range_from_device_on_stream(
                    step * ssm_elems,
                    &gdp.ssm,
                    0,
                    ssm_elems,
                    &self.stream,
                )?;
            }

            let logits = seq.logits.copy_to_host(&self.stream)?;
            let next = sample_draft(&logits)?;
            drafted.push(next);
            cur_token = next;
        }
        let binding = PendingDraftState {
            workspace_id: ws.workspace_id,
            sequence_id: seq.sequence_id,
            generation,
            start: draft_start,
            anchor,
            drafted: drafted.clone(),
        };
        ws.active_draft = Some(PendingDraftState {
            workspace_id: binding.workspace_id,
            sequence_id: binding.sequence_id,
            generation: binding.generation,
            start: binding.start,
            anchor: binding.anchor,
            drafted: binding.drafted.clone(),
        });
        seq.pending_draft = Some(binding);
        seq.valid = true;
        Ok(drafted)
    }

    /// Verifies `block` (`[anchor, d_1, ..., d_steps]`, length `2..=MAX_VERIFY_TOKENS`)
    /// in a single target pass at `n_recurrent_loops`, storing all `block.len()`
    /// target logit rows in `ws.verify_logits` and recording per-token GDP snapshots
    /// for rollback in [`accept_verified`].
    pub fn verify_self_speculative(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        block: &[u32],
    ) -> Result<()> {
        self.check_workspace(ws)?;
        self.check_sequence(seq)?;
        if !seq.valid {
            return Err(invalid(
                "sequence state is invalid; call reset() before verification",
            ));
        }
        if self.config.n_recurrent_loops > 1 && self.kv_mode == Dory2KvCacheMode::LastLoop {
            return Err(invalid(
                "self-speculative decoding requires per_loop KV cache mode",
            ));
        }
        if block.is_empty() || block.len() > MAX_VERIFY_TOKENS {
            return Err(invalid(format!("invalid verify block len {}", block.len())));
        }
        let start = seq.target.position;
        if start + block.len() > seq.target.capacity {
            return Err(invalid("verify block exceeds sequence capacity"));
        }
        // Validate draft ownership (including anchor `block[0]` and drafted
        // continuation `block[1..]`) BEFORE mutating target state or workspace buffers.
        if seq.draft.is_some() {
            let (Some(seq_d), Some(ws_d)) = (&seq.pending_draft, &ws.active_draft) else {
                return Err(invalid(
                    "no active draft snapshot for this sequence and workspace",
                ));
            };
            if seq_d.workspace_id != ws.workspace_id
                || ws_d.sequence_id != seq.sequence_id
                || ws_d.generation != seq_d.generation
                || ws_d.start != start
                || seq_d.start != start
                || ws_d.anchor != seq_d.anchor
                || ws_d.drafted != seq_d.drafted
                || block.len() != seq_d.drafted.len() + 1
                || block[0] != seq_d.anchor
                || &block[1..] != seq_d.drafted.as_slice()
            {
                return Err(invalid(
                    "verify block (anchor + drafts) does not match active draft snapshot",
                ));
            }
        }
        let target_slots = seq.target.gdp_states.len();
        // Invalidate any prior workspace/sequence verification state before overwriting buffers.
        ws.active_verify = None;
        seq.pending_verify = None;
        ws.ensure_target_snapshots(
            target_slots,
            self.config.gdp_conv_dim(),
            self.config.linear_num_value_heads,
        )?;
        let generation = ws.next_generation();

        let rows = block.len();
        kernels::verify_inputs_on_stream(
            block,
            start as u32,
            ws.tokens_dev.output(),
            ws.pos_dev.output(),
            &self.stream,
        )?;

        let graph_matches = seq
            .target_verify_graph
            .as_ref()
            .is_some_and(|(wid, ep, r, _)| {
                *wid == ws.workspace_id && *ep == ws.buffer_epoch && *r == rows
            });
        if graph_matches {
            seq.target_verify_graph
                .as_ref()
                .unwrap()
                .3
                .launch(&self.stream)?;
        } else {
            seq.target_verify_graph = None;
            let captured = self.stream.capture(|_| {
                self.enqueue_backbone(
                    ws,
                    &mut seq.target,
                    BackboneInputs::Workspace,
                    rows,
                    SnapshotMode::Target,
                )?;
                self.lm_head
                    .run_f32_small(&ws.normed, &mut ws.verify_logits, rows, &self.stream)
            })?;
            captured.launch(&self.stream)?;
            seq.target_verify_graph = Some((ws.workspace_id, ws.buffer_epoch, rows, captured));
        }
        seq.target.position = start + rows;
        let binding = PendingVerifyState {
            workspace_id: ws.workspace_id,
            sequence_id: seq.sequence_id,
            generation,
            start,
            block: block.to_vec(),
        };
        ws.active_verify = Some(PendingVerifyState {
            workspace_id: binding.workspace_id,
            sequence_id: binding.sequence_id,
            generation: binding.generation,
            start: binding.start,
            block: binding.block.clone(),
        });
        seq.pending_verify = Some(binding);
        Ok(())
    }

    /// Reads the verified `[rows, vocab_size]` F32 logits from the last
    /// [`verify_self_speculative`] call back to host.
    pub fn verified_logits_to_host(
        &self,
        ws: &Dory2PrefillWorkspace,
        seq: &Dory2Sequence,
    ) -> Result<Vec<f32>> {
        self.check_workspace(ws)?;
        self.check_sequence(seq)?;
        if !seq.valid {
            return Err(invalid(
                "sequence state is invalid; call reset() before accepting verification",
            ));
        }
        let (Some(seq_v), Some(ws_v)) = (&seq.pending_verify, &ws.active_verify) else {
            return Err(invalid(
                "no active speculative verification for this sequence and workspace",
            ));
        };
        if seq_v.workspace_id != ws.workspace_id
            || ws_v.sequence_id != seq.sequence_id
            || ws_v.generation != seq_v.generation
            || ws_v.start != seq_v.start
            || ws_v.block != seq_v.block
        {
            return Err(invalid(
                "workspace verification buffer was overwritten by another verification",
            ));
        }
        let len = seq_v.block.len() * self.config.vocab_size;
        Ok(ws
            .verify_logits
            .copy_prefix_to_host(len, &self.stream)?
            .to_vec())
    }

    /// Commits `kept` tokens (`1..=block.len()`) from the last speculative verify
    /// pass, rolling back target GDP/KV state when `kept < block.len()` and syncing
    /// the 1-loop draft cache set to exact position `start + kept`.
    pub fn accept_verified(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        block: &[u32],
        kept: usize,
    ) -> Result<()> {
        self.check_workspace(ws)?;
        self.check_sequence(seq)?;
        if !seq.valid {
            return Err(invalid(
                "sequence state is invalid; call reset() before accepting verification",
            ));
        }
        let (Some(seq_v), Some(ws_v)) = (&seq.pending_verify, &ws.active_verify) else {
            return Err(invalid(
                "no active speculative verification for this sequence and workspace",
            ));
        };
        if seq_v.workspace_id != ws.workspace_id
            || ws_v.sequence_id != seq.sequence_id
            || ws_v.generation != seq_v.generation
            || ws_v.start != seq_v.start
            || ws_v.block != seq_v.block
        {
            return Err(invalid(
                "workspace verification snapshots do not belong to this sequence verification",
            ));
        }
        let verify_len = seq_v.block.len();
        if kept == 0 || kept > verify_len || block != seq_v.block.as_slice() {
            return Err(invalid(format!(
                "invalid accept_verified kept={kept} verify_len={verify_len} or mismatched block"
            )));
        }
        let start = seq_v.start;

        // Validate draft snapshot ownership BEFORE mutating any sequence state.
        let draft_steps = if seq.draft.is_some() {
            let (Some(seq_d), Some(ws_d)) = (&seq.pending_draft, &ws.active_draft) else {
                return Err(invalid(
                    "no active draft snapshot for this sequence and workspace",
                ));
            };
            if seq_d.workspace_id != ws.workspace_id
                || ws_d.sequence_id != seq.sequence_id
                || ws_d.generation != seq_d.generation
                || ws_d.start != start
                || seq_d.start != start
                || ws_d.anchor != seq_d.anchor
                || ws_d.drafted != seq_d.drafted
                || block.len() != seq_d.drafted.len() + 1
                || block[0] != seq_d.anchor
                || &block[1..] != seq_d.drafted.as_slice()
            {
                return Err(invalid(
                    "workspace draft snapshots do not match this sequence verification",
                ));
            }
            Some(seq_d.drafted.len())
        } else {
            None
        };

        // Consume pending ownership before GPU rollback/catch-up writes.
        seq.pending_verify = None;
        ws.active_verify = None;
        if draft_steps.is_some() {
            seq.pending_draft = None;
            ws.active_draft = None;
        }

        let conv_elems = 3 * self.config.gdp_conv_dim();
        let ssm_elems = self.config.linear_num_value_heads * 32 * 64;

        // 1) Roll back target GDP state if fewer than `verify_len` tokens were accepted.
        if kept < verify_len {
            let snap_idx = kept - 1;
            for (slot, gdp) in seq.target.gdp_states.iter_mut().enumerate() {
                gdp.conv.copy_range_from_device_on_stream(
                    0,
                    &ws.target_conv_snaps[slot],
                    snap_idx * conv_elems,
                    conv_elems,
                    &self.stream,
                )?;
                gdp.ssm.copy_range_from_device_on_stream(
                    0,
                    &ws.target_ssm_snaps[slot],
                    snap_idx * ssm_elems,
                    ssm_elems,
                    &self.stream,
                )?;
            }
        }
        seq.target.position = start + kept;

        // 2) Synchronize the 1-loop draft state set to exact position `start + kept`.
        if let Some(draft_steps) = draft_steps {
            if kept == draft_steps + 1 {
                // All drafts accepted: draft already processed block[0..draft_steps];
                // advance it by the one final accepted draft token `block[draft_steps]`.
                let pos = (start + draft_steps) as u32;
                lfm2_decode_inputs_on_stream(
                    block[draft_steps],
                    pos,
                    seq.decode_token.output(),
                    seq.decode_pos.output(),
                    seq.decode_len.output(),
                    &self.stream,
                )?;
                self.run_decode_graph(ws, seq, true, false)?;
                seq.draft.as_mut().unwrap().position = start + kept;
            } else if kept < draft_steps {
                // Partial acceptance: restore draft's post-(kept-1) snapshot in O(1).
                let snap_idx = kept - 1;
                let draft_mut = seq.draft.as_mut().unwrap();
                for (slot, gdp) in draft_mut.gdp_states.iter_mut().enumerate() {
                    gdp.conv.copy_range_from_device_on_stream(
                        0,
                        &ws.draft_conv_snaps[slot],
                        snap_idx * conv_elems,
                        conv_elems,
                        &self.stream,
                    )?;
                    gdp.ssm.copy_range_from_device_on_stream(
                        0,
                        &ws.draft_ssm_snaps[slot],
                        snap_idx * ssm_elems,
                        ssm_elems,
                        &self.stream,
                    )?;
                }
                draft_mut.position = start + kept;
            } else {
                // kept == draft_steps: draft is already at exact position `start + kept`!
                seq.draft.as_mut().unwrap().position = start + kept;
            }
        }
        Ok(())
    }

    /// Computes greedy argmax over `seq.logits` on GPU.
    pub fn argmax_with_logit(&self, seq: &mut Dory2Sequence) -> Result<(u32, f32)> {
        self.check_sequence(seq)?;
        argmax_f32_into_on_stream(
            &seq.logits,
            seq.argmax_id.output(),
            seq.argmax_val.output(),
            &self.stream,
        )?;
        let id = seq.argmax_id.copy_to_host(&self.stream)?[0];
        let val = seq.argmax_val.copy_to_host(&self.stream)?[0];
        Ok((id, val))
    }

    /// Copies the single-token `seq.logits` vector to host.
    pub fn logits_to_host(&self, seq: &Dory2Sequence) -> Result<Vec<f32>> {
        self.check_sequence(seq)?;
        Ok(seq.logits.copy_to_host(&self.stream)?.to_vec())
    }

    // -----------------------------------------------------------------------
    // Internal CUDA graph decode and backbone execution.
    // -----------------------------------------------------------------------

    fn run_decode_graph(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        seq: &mut Dory2Sequence,
        is_draft: bool,
        with_logits: bool,
    ) -> Result<()> {
        let graph_slot = match (is_draft, with_logits) {
            (false, _) => &mut seq.target_decode_graph,
            (true, true) => &mut seq.draft_decode_graph,
            (true, false) => &mut seq.draft_catchup_graph,
        };
        let matches = graph_slot
            .as_ref()
            .is_some_and(|(wid, ep, _)| *wid == ws.workspace_id && *ep == ws.buffer_epoch);
        if matches {
            return graph_slot.as_ref().unwrap().2.launch(&self.stream);
        }
        // Drop any stale graph before capturing.
        *graph_slot = None;
        let state_set = if is_draft {
            seq.draft.as_mut().unwrap()
        } else {
            &mut seq.target
        };
        let captured = self.stream.capture(|_| {
            self.enqueue_backbone(
                ws,
                state_set,
                BackboneInputs::Decode {
                    tokens: &seq.decode_token,
                    positions: &seq.decode_pos,
                },
                1,
                SnapshotMode::None,
            )?;
            if with_logits {
                self.lm_head
                    .run_f32_small(&ws.normed, &mut seq.logits, 1, &self.stream)?;
            }
            Ok(())
        })?;
        captured.launch(&self.stream)?;
        let slot = match (is_draft, with_logits) {
            (false, _) => &mut seq.target_decode_graph,
            (true, true) => &mut seq.draft_decode_graph,
            (true, false) => &mut seq.draft_catchup_graph,
        };
        *slot = Some((ws.workspace_id, ws.buffer_epoch, captured));
        Ok(())
    }

    fn enqueue_backbone(
        &self,
        ws: &mut Dory2PrefillWorkspace,
        state_set: &mut Dory2StateSet,
        inputs: BackboneInputs<'_>,
        rows: usize,
        snapshots: SnapshotMode,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let n_in = c.n_input_layers;
        let n_rec = c.n_recurrent_layers;
        let num_loops = state_set.num_loops;
        let table = &self.loop_tables[num_loops - 1];

        let token_ids = match inputs {
            BackboneInputs::Workspace => &ws.tokens_dev,
            BackboneInputs::Decode { tokens, .. } => tokens,
        };
        dory_embedding(
            &self.embedding,
            token_ids,
            ws.hidden.output(),
            c.vocab_size,
            h,
            rows,
            &self.stream,
        )?;

        // 1) Input block (layers 0..n_in, unconditioned).
        for layer_idx in 0..n_in {
            self.enqueue_layer(
                layer_idx,
                0,
                None,
                ResidualSlot::Hidden,
                ws,
                state_set,
                inputs,
                rows,
                snapshots,
            )?;
        }

        // Seed `input_h` and initial latent `state` from input block output.
        let elems = rows * h;
        ws.input_h
            .copy_range_from_device_on_stream(0, &ws.hidden, 0, elems, &self.stream)?;
        ws.state
            .copy_range_from_device_on_stream(0, &ws.hidden, 0, elems, &self.stream)?;

        // 2) Recurrent block repeated `num_loops` times.
        for loop_idx in 0..num_loops {
            let seam = &table.seams[loop_idx];
            // loop_input = state + input_h
            kernels::gated_residual_add(
                &ws.state,
                &ws.input_h,
                None,
                ws.loop_input.output(),
                rows,
                h,
                &self.stream,
            )?;
            if loop_idx == 0 {
                ws.loop_x.copy_range_from_device_on_stream(
                    0,
                    &ws.loop_input,
                    0,
                    elems,
                    &self.stream,
                )?;
            } else {
                kernels::seam_entry(
                    &ws.loop_input,
                    &ws.input_h,
                    &self.seam_entry_norm,
                    &seam.entry_scale,
                    &seam.entry_shift,
                    seam.input_mix.as_ref(),
                    ws.loop_x.output(),
                    rows,
                    h,
                    c.rms_norm_eps,
                    &self.stream,
                )?;
            }

            for (r, sublayer_cond) in table.recurrent[loop_idx].iter().enumerate() {
                let layer_idx = n_in + r;
                self.enqueue_layer(
                    layer_idx,
                    loop_idx,
                    Some(sublayer_cond),
                    ResidualSlot::LoopX,
                    ws,
                    state_set,
                    inputs,
                    rows,
                    snapshots,
                )?;
            }

            // State update + exit gate:
            // new_state = state + sigmoid(W * loop_input + b) * softplus(base_alpha_raw) * (loop_x - state)
            // state = state + exit_gate * (new_state - state)
            self.state_update_proj.run_bf16(
                &ws.loop_input,
                &mut ws.branch_out,
                rows,
                &mut ws.gemm,
                &mut ws.dequant_scratch,
                &self.stream,
            )?;
            kernels::state_update_exit(
                &ws.state,
                &ws.loop_x,
                &ws.branch_out,
                &self.base_alpha_raw,
                &seam.exit_gate,
                ws.state_next.output(),
                rows,
                h,
                &self.stream,
            )?;
            ws.state
                .copy_range_from_device_on_stream(0, &ws.state_next, 0, elems, &self.stream)?;
        }

        // 3) Output block (layers n_in + n_rec .. num_hidden_layers, conditioned on K).
        for (o, sublayer_cond) in table.output.iter().enumerate() {
            let layer_idx = n_in + n_rec + o;
            self.enqueue_layer(
                layer_idx,
                0,
                Some(sublayer_cond),
                ResidualSlot::State,
                ws,
                state_set,
                inputs,
                rows,
                snapshots,
            )?;
        }

        // 4) Final RMSNorm -> `ws.normed`.
        kernels::rmsnorm_adaln(
            &ws.state,
            &self.norm_f,
            None,
            None,
            ws.normed.output(),
            rows,
            h,
            c.rms_norm_eps,
            &self.stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_layer(
        &self,
        layer_idx: usize,
        loop_idx: usize,
        cond: Option<&SublayerCond>,
        slot: ResidualSlot,
        ws: &mut Dory2PrefillWorkspace,
        state_set: &mut Dory2StateSet,
        inputs: BackboneInputs<'_>,
        rows: usize,
        snapshots: SnapshotMode,
    ) -> Result<()> {
        let c = &self.config;
        let h = c.hidden_size;
        let layer = &self.layers[layer_idx];

        // 1) Pre-norm (+ AdaLN modulation for recurrent & output layers).
        let input_buf = match slot {
            ResidualSlot::Hidden => &ws.hidden,
            ResidualSlot::LoopX => &ws.loop_x,
            ResidualSlot::State => &ws.state,
        };
        kernels::rmsnorm_adaln(
            input_buf,
            &layer.norm,
            cond.map(|v| &v.scale),
            cond.map(|v| &v.shift),
            ws.normed.output(),
            rows,
            h,
            c.rms_norm_eps,
            &self.stream,
        )?;

        // 2) Optional gated low-rank loop adapter: y = y + up_proj(adapter_gate * down_proj(y)).
        if let (Some(adapter), Some(adapter_gate)) = (
            layer.adapter.as_ref(),
            cond.and_then(|v| v.adapter_gate.as_ref()),
        ) {
            adapter.down_proj.run_bf16(
                &ws.normed,
                &mut ws.adapter_mid,
                rows,
                &mut ws.gemm,
                &mut ws.dequant_scratch,
                &self.stream,
            )?;
            kernels::mul_vec_bf16(
                &ws.adapter_mid,
                adapter_gate,
                ws.adapter_mid_gated.output(),
                rows,
                c.loop_adapter_rank,
                &self.stream,
            )?;
            adapter.up_proj.run_bf16(
                &ws.adapter_mid_gated,
                &mut ws.adapter_up,
                rows,
                &mut ws.gemm,
                &mut ws.dequant_scratch,
                &self.stream,
            )?;
            kernels::gated_residual_add_inplace(
                ws.normed.inout(),
                &ws.adapter_up,
                None,
                rows,
                h,
                &self.stream,
            )?;
        }

        // 3) Sublayer mixer -> `ws.branch_out`.
        match &layer.mixer {
            Mixer::Mlp { up_proj, down_proj } => {
                up_proj.run_bf16(
                    &ws.normed,
                    &mut ws.mlp_mid,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                kernels::relu2_bf16_inplace(
                    ws.mlp_mid.inout(),
                    rows * c.intermediate_size,
                    &self.stream,
                )?;
                down_proj.run_bf16(
                    &ws.mlp_mid,
                    &mut ws.branch_out,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
            }
            Mixer::FullAttention {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
            } => {
                q_proj.run_bf16(
                    &ws.normed,
                    &mut ws.attn_q,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                k_proj.run_bf16(
                    &ws.normed,
                    &mut ws.attn_k,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                v_proj.run_bf16(
                    &ws.normed,
                    &mut ws.attn_v,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                let kv_idx = state_set.kv_index(layer_idx, loop_idx);
                let kv = &mut state_set.kv_caches[kv_idx];
                let pos_buf = match inputs {
                    BackboneInputs::Workspace => &ws.pos_dev,
                    BackboneInputs::Decode { positions, .. } => positions,
                };
                kernels::attention_128(
                    &ws.attn_q,
                    &ws.attn_k,
                    &ws.attn_v,
                    kv.key.inout(),
                    kv.value.inout(),
                    ws.attn_scratch.output(),
                    ws.attn_out.output(),
                    pos_buf,
                    rows,
                    c.num_attention_heads,
                    c.num_key_value_heads,
                    8,
                    state_set.capacity,
                    &self.stream,
                )?;
                o_proj.run_bf16(
                    &ws.attn_out,
                    &mut ws.branch_out,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
            }
            Mixer::LinearAttention {
                z_proj,
                v_proj,
                k_proj,
                q_proj,
                b_proj,
                a_proj,
                conv1d_weight,
                a_log,
                dt_bias,
                norm_weight,
                out_proj,
            } => {
                z_proj.run_bf16(
                    &ws.normed,
                    &mut ws.gdp_z,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                v_proj.run_bf16(
                    &ws.normed,
                    &mut ws.gdp_v,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                k_proj.run_bf16(
                    &ws.normed,
                    &mut ws.gdp_k,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                q_proj.run_bf16(
                    &ws.normed,
                    &mut ws.gdp_q,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                b_proj.run_bf16(
                    &ws.normed,
                    &mut ws.gdp_b,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
                a_proj.run_bf16(
                    &ws.normed,
                    &mut ws.gdp_a,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;

                let m = c.linear_num_householder;
                let v_w = m * c.gdp_value_dim();
                let k_w = m * c.gdp_key_dim();
                let q_w = c.gdp_key_dim();
                let conv_dim = c.gdp_conv_dim();
                kernels::pack_vkq_bf16(
                    &ws.gdp_v,
                    &ws.gdp_k,
                    &ws.gdp_q,
                    ws.gdp_mixed.output(),
                    rows,
                    v_w,
                    k_w,
                    q_w,
                    &self.stream,
                )?;

                let gdp_idx = state_set.gdp_index(layer_idx, loop_idx);
                let gdp_state = &mut state_set.gdp_states[gdp_idx];
                let (conv_snap, ssm_snap) = match snapshots {
                    SnapshotMode::None => (None, None),
                    SnapshotMode::Target => (
                        Some(ws.target_conv_snaps[gdp_idx].output()),
                        Some(ws.target_ssm_snaps[gdp_idx].output()),
                    ),
                };
                kernels::gdp_conv1d_silu(
                    &ws.gdp_mixed,
                    conv1d_weight,
                    gdp_state.conv.inout(),
                    ws.gdp_conv_out.output(),
                    conv_snap,
                    rows,
                    conv_dim,
                    &self.stream,
                )?;
                kernels::gdp_recurrence(
                    &ws.gdp_conv_out,
                    &ws.gdp_b,
                    &ws.gdp_a,
                    a_log,
                    dt_bias,
                    gdp_state.ssm.inout(),
                    ws.gdp_core_out.output(),
                    ssm_snap,
                    rows,
                    m,
                    c.linear_num_key_heads,
                    c.linear_num_value_heads,
                    &self.stream,
                )?;
                kernels::gated_group_rmsnorm(
                    &ws.gdp_core_out,
                    &ws.gdp_z,
                    norm_weight,
                    ws.gdp_normed.output(),
                    rows,
                    c.gdp_value_dim(),
                    c.gdp_value_dim() / c.linear_num_key_heads,
                    c.rms_norm_eps,
                    &self.stream,
                )?;
                out_proj.run_bf16(
                    &ws.gdp_normed,
                    &mut ws.branch_out,
                    rows,
                    &mut ws.gemm,
                    &mut ws.dequant_scratch,
                    &self.stream,
                )?;
            }
        }

        // 4) Residual add (+ optional branch gate).
        let residual_out = match slot {
            ResidualSlot::Hidden => &mut ws.hidden,
            ResidualSlot::LoopX => &mut ws.loop_x,
            ResidualSlot::State => &mut ws.state,
        };
        kernels::gated_residual_add_inplace(
            residual_out.inout(),
            &ws.branch_out,
            cond.map(|v| &v.gate),
            rows,
            h,
            &self.stream,
        )
    }
}

#[derive(Clone, Copy)]
enum BackboneInputs<'a> {
    Workspace,
    Decode {
        tokens: &'a DeviceBuffer<u32>,
        positions: &'a DeviceBuffer<u32>,
    },
}

#[derive(Clone, Copy)]
enum ResidualSlot {
    Hidden,
    LoopX,
    State,
}

#[derive(Clone, Copy)]
enum SnapshotMode {
    None,
    Target,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const PROMPT_IDS: &[u32] = &[
        10, 3263, 1010, 7493, 1395, 1032, 1049, 1055, 1364, 1032, 1050, 1051, 1063, 11, 1010, 10,
        1503, 19464, 1010, 12, 1010,
    ];

    fn top5(logits: &[f32]) -> Vec<(u32, f32)> {
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();
        pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
        pairs.truncate(5);
        pairs
    }

    #[test]
    #[ignore = "requires local Dory 2.0 BF16 checkpoint on GPU"]
    fn dory2_bf16_matches_pytorch_reference_across_loops() -> Result<()> {
        let dir = PathBuf::from(std::env::var("DORY2_BF16_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/models/dory-2.0-4b-bf16",
                std::env::var("HOME").unwrap_or_default()
            )
        }));
        let expected: &[(usize, &[(u32, f32)])] = &[
            (1, &[(1784, 28.8409), (2438, 26.0259), (4019, 16.6037)]),
            (2, &[(1784, 29.5501), (2438, 26.1174), (4019, 17.3813)]),
            (4, &[(1784, 29.4074), (2438, 26.3236), (4019, 17.7113)]),
        ];
        for &(loops, gold) in expected {
            let model = Dory2Model::load(&dir, Some(loops), Some(Dory2KvCacheMode::PerLoop))?;
            let mut ws = model.new_workspace(64)?;
            let mut seq = model.new_sequence(128, false)?;
            model.prefill(&mut ws, &mut seq, PROMPT_IDS)?;
            let logits = model.logits_to_host(&seq)?;
            let got = top5(&logits);
            eprintln!("BF16 K={loops} top5={got:?}");
            for (rank, &(gold_id, gold_val)) in gold.iter().enumerate() {
                assert_eq!(
                    got[rank].0, gold_id,
                    "BF16 K={loops} rank {rank} token mismatch: got {:?} vs gold {gold:?}",
                    got
                );
                let diff = (got[rank].1 - gold_val).abs();
                assert!(
                    diff < 0.35,
                    "BF16 K={loops} rank {rank} logit drifted: got {} vs gold {} (diff={diff})",
                    got[rank].1,
                    gold_val
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Dory 2.0 NVFP4 checkpoint on GPU"]
    fn dory2_nvfp4_decode_prefix_cache_self_spec_and_isolation() -> Result<()> {
        let dir = PathBuf::from(std::env::var("DORY2_NVFP4_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/models/dory-2.0-4b-nvfp4",
                std::env::var("HOME").unwrap_or_default()
            )
        }));
        let model = Dory2Model::load(&dir, Some(4), Some(Dory2KvCacheMode::PerLoop))?;
        let mut ws = model.new_workspace(64)?;

        // 1) Full prefill + 16 greedy decode tokens (baseline).
        let mut base_seq = model.new_sequence(128, false)?;
        model.prefill(&mut ws, &mut base_seq, PROMPT_IDS)?;
        let base_logits = model.logits_to_host(&base_seq)?;
        let base_top5 = top5(&base_logits);
        eprintln!("NVFP4 K=4 top5={base_top5:?}");
        assert_eq!(base_top5[0].0, 1784, "expected top-1 token 1784 ('The')");

        let mut base_tokens = Vec::with_capacity(16);
        let mut next = model.argmax_with_logit(&mut base_seq)?.0;
        base_tokens.push(next);
        for _ in 1..16 {
            model.decode(&mut ws, &mut base_seq, next)?;
            next = model.argmax_with_logit(&mut base_seq)?.0;
            base_tokens.push(next);
        }

        // 2) Hybrid prefix cache retain at len 12 -> restore -> prefill tail ->
        // bit-exact match with uncached 12+9 chunked prefill, and close BF16 match
        // with single-chunk 21-token prefill.
        let mut cache = model.new_prefix_cache(512 * 1024 * 1024);
        let mut pfx_seq = model.new_sequence(128, true)?;
        model.prefill_hidden(&mut ws, &mut pfx_seq, &PROMPT_IDS[..12])?;
        cache.retain(&model, &pfx_seq, &PROMPT_IDS[..12])?;
        assert_eq!(cache.len(), 1);
        model.prefill(&mut ws, &mut pfx_seq, &PROMPT_IDS[12..])?;
        let chunked_logits = model.logits_to_host(&pfx_seq)?;

        let mut restored_seq = model.new_sequence(128, true)?;
        let matched = cache.restore(&model, &mut restored_seq, PROMPT_IDS)?;
        assert_eq!(matched, 12);
        model.prefill(&mut ws, &mut restored_seq, &PROMPT_IDS[12..])?;
        let restored_logits = model.logits_to_host(&restored_seq)?;
        let exact_pfx_diff = chunked_logits
            .iter()
            .zip(&restored_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let chunk_vs_full_diff = base_logits
            .iter()
            .zip(&restored_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "NVFP4 prefix restore exact_diff={exact_pfx_diff:.6} chunk_vs_full_diff={chunk_vs_full_diff:.6}"
        );
        assert_eq!(
            exact_pfx_diff, 0.0,
            "prefix-restored logits must match uncached chunked prefill bit-for-bit"
        );
        assert!(
            chunk_vs_full_diff < 0.5,
            "chunked vs full prefill drifted too far: {chunk_vs_full_diff}"
        );
        assert_eq!(top5(&restored_logits)[0].0, base_top5[0].0);

        // Also test multi-chunk FA2 prefill (16 + 16 vs 32) to verify FA2 bottom-right causal alignment.
        let mut long_prompt = PROMPT_IDS.to_vec();
        long_prompt.extend_from_slice(&PROMPT_IDS[..11]); // 32 tokens
        let mut full32 = model.new_sequence(128, false)?;
        model.prefill(&mut ws, &mut full32, &long_prompt)?;
        let full32_logits = model.logits_to_host(&full32)?;
        let mut split32 = model.new_sequence(128, false)?;
        model.prefill_hidden(&mut ws, &mut split32, &long_prompt[..16])?;
        model.prefill(&mut ws, &mut split32, &long_prompt[16..])?;
        let split32_logits = model.logits_to_host(&split32)?;
        let split32_diff = full32_logits
            .iter()
            .zip(&split32_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!("NVFP4 FA2 chunked 16+16 vs 32 max_diff={split32_diff:.6}");
        assert!(
            split32_diff < 0.5,
            "FA2 chunked 16+16 vs 32 drifted: {split32_diff}"
        );
        assert_eq!(top5(&full32_logits)[0].0, top5(&split32_logits)[0].0);

        // 3) Self-speculative `loop_draft` (draft_loops=1, steps=3, target_loops=4)
        // on `restored_seq` must match `base_tokens` 100% identically!
        let mut spec_tokens = Vec::with_capacity(16);
        let mut anchor = model.argmax_with_logit(&mut restored_seq)?.0;
        spec_tokens.push(anchor);
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        while spec_tokens.len() < 16 {
            let steps = 3usize.min(16 - spec_tokens.len());
            if steps == 0 {
                break;
            }
            let drafted = model.draft_self_speculative(
                &mut ws,
                &mut restored_seq,
                anchor,
                steps,
                |logits| {
                    let (id, _) = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    Ok(id as u32)
                },
            )?;
            total_drafted += drafted.len();
            let mut block = Vec::with_capacity(steps + 1);
            block.push(anchor);
            block.extend_from_slice(&drafted);
            model.verify_self_speculative(&mut ws, &mut restored_seq, &block)?;
            let vlogits = model.verified_logits_to_host(&ws, &restored_seq)?;
            let vocab = model.config().vocab_size;

            let mut accepted_all = true;
            let mut emitted = Vec::new();
            for (row, &d) in drafted.iter().enumerate() {
                let row_slice = &vlogits[row * vocab..(row + 1) * vocab];
                let target_tok = row_slice
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                emitted.push(target_tok);
                if target_tok != d {
                    accepted_all = false;
                    break;
                }
                total_accepted += 1;
            }
            let kept = if accepted_all {
                let row_slice = &vlogits[steps * vocab..(steps + 1) * vocab];
                let bonus = row_slice
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                emitted.push(bonus);
                steps + 1
            } else {
                emitted.len()
            };
            model.accept_verified(&mut ws, &mut restored_seq, &block, kept)?;
            for tok in emitted {
                if spec_tokens.len() < 16 {
                    spec_tokens.push(tok);
                }
            }
            anchor = *spec_tokens.last().unwrap();
        }
        eprintln!(
            "NVFP4 loop_draft accepted={total_accepted}/{total_drafted} tokens={spec_tokens:?}"
        );
        assert_eq!(
            spec_tokens, base_tokens,
            "self-speculative loop_draft tokens diverged from 4-loop baseline"
        );

        // 4) Last-loop KV cache mode + cross-model isolation check.
        let model_last = Dory2Model::load(&dir, Some(4), Some(Dory2KvCacheMode::LastLoop))?;
        let mut ws_last = model_last.new_workspace(64)?;
        let mut seq_last = model_last.new_sequence(128, false)?;
        model_last.prefill(&mut ws_last, &mut seq_last, PROMPT_IDS)?;
        assert_eq!(model_last.argmax_with_logit(&mut seq_last)?.0, 1784);
        assert!(
            model_last
                .prefill(&mut ws, &mut seq_last, PROMPT_IDS)
                .is_err(),
            "mismatched workspace must be rejected"
        );
        assert!(
            model_last
                .prefill(&mut ws_last, &mut base_seq, PROMPT_IDS)
                .is_err(),
            "mismatched sequence must be rejected"
        );
        assert!(
            cache
                .restore(&model_last, &mut seq_last, PROMPT_IDS)
                .is_err(),
            "mismatched prefix cache must be rejected"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Dory 2.0 NVFP4 checkpoint on GPU"]
    fn dory2_nvfp4_long_greedy_speculative_parity() -> Result<()> {
        let dir = PathBuf::from(std::env::var("DORY2_NVFP4_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/models/dory-2.0-4b-nvfp4",
                std::env::var("HOME").unwrap_or_default()
            )
        }));
        let model = Dory2Model::load(&dir, Some(4), Some(Dory2KvCacheMode::PerLoop))?;
        let mut ws = model.new_workspace(64)?;
        let vocab = model.config().vocab_size;
        let total_tokens = 100usize;

        // 1) Ordinary 1-token decode for `total_tokens` steps, recording logits.
        let mut base_seq = model.new_sequence(256, false)?;
        model.prefill(&mut ws, &mut base_seq, PROMPT_IDS)?;
        let mut base_tokens = Vec::with_capacity(total_tokens);
        let mut base_logits_all = Vec::with_capacity(total_tokens);
        let first_logits = model.logits_to_host(&base_seq)?;
        let first_tok = top5(&first_logits)[0].0;
        base_tokens.push(first_tok);
        base_logits_all.push(first_logits);
        let mut cur = first_tok;
        for _ in 1..total_tokens {
            model.decode(&mut ws, &mut base_seq, cur)?;
            let l = model.logits_to_host(&base_seq)?;
            cur = top5(&l)[0].0;
            base_tokens.push(cur);
            base_logits_all.push(l);
        }

        // 2) Self-speculative `loop_draft` (3 drafts per cycle) for `total_tokens` steps.
        let mut spec_seq = model.new_sequence(256, true)?;
        model.prefill(&mut ws, &mut spec_seq, PROMPT_IDS)?;
        let mut spec_tokens = Vec::with_capacity(total_tokens);
        let mut spec_logits_all = Vec::with_capacity(total_tokens);
        let spec_first_logits = model.logits_to_host(&spec_seq)?;
        let mut anchor = top5(&spec_first_logits)[0].0;
        spec_tokens.push(anchor);
        spec_logits_all.push(spec_first_logits);
        let mut total_drafted = 0usize;
        let mut total_accepted = 0usize;
        let mut total_rejections = 0usize;

        while spec_tokens.len() < total_tokens {
            let steps = 3usize.min(total_tokens - spec_tokens.len());
            if steps == 0 {
                break;
            }
            let drafted =
                model.draft_self_speculative(&mut ws, &mut spec_seq, anchor, steps, |logits| {
                    let (id, _) = logits
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .unwrap();
                    Ok(id as u32)
                })?;
            total_drafted += drafted.len();
            let mut block = Vec::with_capacity(steps + 1);
            block.push(anchor);
            block.extend_from_slice(&drafted);
            model.verify_self_speculative(&mut ws, &mut spec_seq, &block)?;
            let vlogits = model.verified_logits_to_host(&ws, &spec_seq)?;

            let mut accepted_all = true;
            let mut emitted = Vec::new();
            for (row, &d) in drafted.iter().enumerate() {
                let row_slice = &vlogits[row * vocab..(row + 1) * vocab];
                let target_tok = row_slice
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                emitted.push((target_tok, row_slice.to_vec()));
                if target_tok != d {
                    accepted_all = false;
                    total_rejections += 1;
                    break;
                }
                total_accepted += 1;
            }
            let kept = if accepted_all {
                let row_slice = &vlogits[steps * vocab..(steps + 1) * vocab];
                let bonus = row_slice
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0 as u32;
                emitted.push((bonus, row_slice.to_vec()));
                steps + 1
            } else {
                emitted.len()
            };
            model.accept_verified(&mut ws, &mut spec_seq, &block, kept)?;
            for (tok, l) in emitted {
                if spec_tokens.len() < total_tokens {
                    spec_tokens.push(tok);
                    spec_logits_all.push(l);
                }
            }
            anchor = *spec_tokens.last().unwrap();
        }

        let mut max_diff_overall = 0.0f32;
        let mut first_div: Option<usize> = None;
        for step in 0..total_tokens {
            let diff = base_logits_all[step]
                .iter()
                .zip(&spec_logits_all[step])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            if diff > max_diff_overall {
                max_diff_overall = diff;
            }
            if base_tokens[step] != spec_tokens[step] && first_div.is_none() {
                first_div = Some(step);
                eprintln!(
                    "DIVERGED at offset {step}: base={} spec={} max_logit_diff={diff:.6}\n  base top5={:?}\n  spec top5={:?}",
                    base_tokens[step],
                    spec_tokens[step],
                    top5(&base_logits_all[step]),
                    top5(&spec_logits_all[step]),
                );
                break;
            }
        }
        eprintln!(
            "100-token parity: accepted={total_accepted}/{total_drafted} rejections={total_rejections} max_logit_diff={max_diff_overall:.6} first_div={first_div:?}"
        );
        assert_eq!(
            spec_tokens, base_tokens,
            "100-token greedy speculative decode diverged from ordinary decode (first_div={first_div:?}, max_diff={max_diff_overall:.6})"
        );
        assert!(
            max_diff_overall < 0.02,
            "100-token greedy speculative logits drifted too far: {max_diff_overall}"
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires local Dory 2.0 NVFP4 checkpoint on GPU"]
    fn dory2_nvfp4_partial_rollback_and_workspace_isolation() -> Result<()> {
        let dir = PathBuf::from(std::env::var("DORY2_NVFP4_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/models/dory-2.0-4b-nvfp4",
                std::env::var("HOME").unwrap_or_default()
            )
        }));
        let model = Dory2Model::load(&dir, Some(4), Some(Dory2KvCacheMode::PerLoop))?;
        let mut ws = model.new_workspace(64)?;
        let vocab = model.config().vocab_size;

        // 1) Workspace verification + draft isolation across two sequences (A and B).
        let prompt_b: &[u32] = &[10, 1503, 19464, 1010, 12, 1010, 1784, 2438, 4019, 1032];
        let mut seq_a = model.new_sequence(128, true)?;
        let mut seq_b = model.new_sequence(128, true)?;
        model.prefill(&mut ws, &mut seq_a, PROMPT_IDS)?;
        model.prefill(&mut ws, &mut seq_b, prompt_b)?;
        let anchor_a = model.argmax_with_logit(&mut seq_a)?.0;
        let anchor_b = model.argmax_with_logit(&mut seq_b)?.0;

        let drafts_a =
            model.draft_self_speculative(&mut ws, &mut seq_a, anchor_a, 3, |logits| {
                Ok(top5(logits)[0].0)
            })?;
        let mut block_a = vec![anchor_a];
        block_a.extend_from_slice(&drafts_a);
        model.verify_self_speculative(&mut ws, &mut seq_a, &block_a)?;
        let expected_a_logits = model.verified_logits_to_host(&ws, &seq_a)?;
        assert_eq!(expected_a_logits.len(), block_a.len() * vocab);

        // Interleave sequence B on the same workspace.
        let drafts_b =
            model.draft_self_speculative(&mut ws, &mut seq_b, anchor_b, 3, |logits| {
                Ok(top5(logits)[0].0)
            })?;
        let mut block_b = vec![anchor_b];
        block_b.extend_from_slice(&drafts_b);
        model.verify_self_speculative(&mut ws, &mut seq_b, &block_b)?;

        // Reading A's verified logits or accepting A must fail instead of reading B's buffers!
        assert!(
            model.verified_logits_to_host(&ws, &seq_a).is_err(),
            "reading stale verified logits after another sequence verified must fail"
        );
        assert!(
            model
                .accept_verified(&mut ws, &mut seq_a, &block_a, 1)
                .is_err(),
            "accepting stale verification snapshots after another sequence verified must fail"
        );
        // Sequence B itself must still read & accept cleanly, and reject tampered blocks.
        let b_logits = model.verified_logits_to_host(&ws, &seq_b)?;
        assert_eq!(b_logits.len(), block_b.len() * vocab);
        let mut bad_block_b = block_b.clone();
        bad_block_b[1] ^= 1;
        assert!(
            model
                .accept_verified(&mut ws, &mut seq_b, &bad_block_b, 2)
                .is_err(),
            "mismatched verify block must be rejected"
        );
        model.accept_verified(&mut ws, &mut seq_b, &block_b, 2)?;
        assert_eq!(seq_b.position(), prompt_b.len() + 2);
        // Double accept must also be rejected.
        assert!(
            model
                .accept_verified(&mut ws, &mut seq_b, &block_b, 1)
                .is_err(),
            "second accept_verified on already-consumed verification must fail"
        );

        // Draft-only overwrite test: draft A -> draft B -> verify A must fail
        // before mutating A's target state because B overwrote workspace draft snapshots.
        seq_a.reset(&model)?;
        seq_b.reset(&model)?;
        model.prefill(&mut ws, &mut seq_a, PROMPT_IDS)?;
        model.prefill(&mut ws, &mut seq_b, prompt_b)?;
        let drafts_a2 =
            model.draft_self_speculative(&mut ws, &mut seq_a, anchor_a, 3, |logits| {
                Ok(top5(logits)[0].0)
            })?;
        let _drafts_b2 =
            model.draft_self_speculative(&mut ws, &mut seq_b, anchor_b, 3, |logits| {
                Ok(top5(logits)[0].0)
            })?;
        let mut block_a2 = vec![anchor_a];
        block_a2.extend_from_slice(&drafts_a2);
        let pos_before_verify = seq_a.position();
        assert!(
            model
                .verify_self_speculative(&mut ws, &mut seq_a, &block_a2)
                .is_err(),
            "verify_self_speculative must fail when another sequence overwrote draft snapshots"
        );
        assert_eq!(seq_a.position(), pos_before_verify);

        // Anchor mismatch test: drafting from `anchor_a` then verifying with a
        // different anchor `block[0]` must fail BEFORE mutating target state!
        seq_a.reset(&model)?;
        model.prefill(&mut ws, &mut seq_a, PROMPT_IDS)?;
        let drafts_a3 =
            model.draft_self_speculative(&mut ws, &mut seq_a, anchor_a, 3, |logits| {
                Ok(top5(logits)[0].0)
            })?;
        let mut bad_anchor_block = vec![anchor_a ^ 1];
        bad_anchor_block.extend_from_slice(&drafts_a3);
        let pos_before_bad_anchor = seq_a.position();
        assert!(
            model
                .verify_self_speculative(&mut ws, &mut seq_a, &bad_anchor_block)
                .is_err(),
            "verify_self_speculative must reject a mismatched anchor token"
        );
        assert_eq!(seq_a.position(), pos_before_bad_anchor);
        // Correct anchor still verifies cleanly.
        let mut good_anchor_block = vec![anchor_a];
        good_anchor_block.extend_from_slice(&drafts_a3);
        model.verify_self_speculative(&mut ws, &mut seq_a, &good_anchor_block)?;
        model.accept_verified(&mut ws, &mut seq_a, &good_anchor_block, 1)?;

        // Failed draft sampling callback must invalidate the sequence and prevent
        // poisoning the prefix cache (and disallow retrying without reset).
        seq_a.reset(&model)?;
        model.prefill(&mut ws, &mut seq_a, PROMPT_IDS)?;
        let mut cache = model.new_prefix_cache(512 * 1024 * 1024);
        let mut cb_step = 0usize;
        let err = model.draft_self_speculative(&mut ws, &mut seq_a, anchor_a, 3, |logits| {
            cb_step += 1;
            if cb_step == 2 {
                return Err(invalid("injected draft sampler error"));
            }
            Ok(top5(logits)[0].0)
        });
        assert!(err.is_err(), "injected callback failure must propagate");
        assert!(
            model
                .draft_self_speculative(&mut ws, &mut seq_a, anchor_a, 1, |l| Ok(top5(l)[0].0))
                .is_err(),
            "invalidated sequence must reject retry without reset"
        );
        assert!(
            cache.retain(&model, &seq_a, PROMPT_IDS).is_err(),
            "prefix cache must refuse to retain an invalidated/desynced sequence"
        );
        assert!(cache.is_empty());
        seq_a.reset(&model)?;
        model.prefill(&mut ws, &mut seq_a, PROMPT_IDS)?;
        cache.retain(&model, &seq_a, PROMPT_IDS)?;
        assert_eq!(cache.len(), 1);

        // 2) Forced partial speculative rollback: test kept = 1 (reject at d_1) and
        // kept = 2 (reject at d_2), then verify both target and draft match ordinary decode!
        for kept in [1usize, 2usize] {
            let mut clean = model.new_sequence(128, true)?;
            let mut rolled = model.new_sequence(128, true)?;
            model.prefill(&mut ws, &mut clean, PROMPT_IDS)?;
            model.prefill(&mut ws, &mut rolled, PROMPT_IDS)?;
            let anchor = model.argmax_with_logit(&mut clean)?.0;

            // Force wrong draft tokens after `kept - 1` so rollback exercises both
            // target and draft GDP snapshot restoration.
            let mut step_idx = 0usize;
            let drafts =
                model.draft_self_speculative(&mut ws, &mut rolled, anchor, 3, |logits| {
                    let tok = if step_idx + 1 < kept {
                        top5(logits)[0].0
                    } else {
                        // Intentionally pick a bogus token to force divergence before rollback.
                        (top5(logits)[0].0 + 17) % (vocab as u32)
                    };
                    step_idx += 1;
                    Ok(tok)
                })?;
            let mut block = vec![anchor];
            block.extend_from_slice(&drafts);
            model.verify_self_speculative(&mut ws, &mut rolled, &block)?;
            let vlogits = model.verified_logits_to_host(&ws, &rolled)?;
            let next_after_kept = top5(&vlogits[(kept - 1) * vocab..kept * vocab])[0].0;
            model.accept_verified(&mut ws, &mut rolled, &block, kept)?;
            assert_eq!(rolled.position(), PROMPT_IDS.len() + kept);

            // Advance clean sequence by the exact same `kept` committed tokens via 1-token decode.
            for &tok in &block[..kept] {
                model.decode(&mut ws, &mut clean, tok)?;
            }

            // Now decode 4 more tokens on both (and also verify draft stays in sync by running
            // another draft+verify cycle on `rolled`!).
            let mut cur = next_after_kept;
            for step in 0..4 {
                model.decode(&mut ws, &mut clean, cur)?;
                model.decode(&mut ws, &mut rolled, cur)?;
                let l_clean = model.logits_to_host(&clean)?;
                let l_rolled = model.logits_to_host(&rolled)?;
                let diff = l_clean
                    .iter()
                    .zip(&l_rolled)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!("partial rollback kept={kept} post-step {step}: max_diff={diff:.6}");
                assert!(
                    diff < 0.15,
                    "post-rollback target logits drifted (kept={kept}, step={step}): diff={diff}"
                );
                cur = top5(&l_clean)[0].0;
                assert_eq!(cur, top5(&l_rolled)[0].0);
            }

            // Verify draft cache set also matches clean's draft cache set after rollback!
            let d_clean =
                model.draft_self_speculative(&mut ws, &mut clean, cur, 2, |l| Ok(top5(l)[0].0))?;
            let d_rolled =
                model.draft_self_speculative(&mut ws, &mut rolled, cur, 2, |l| Ok(top5(l)[0].0))?;
            assert_eq!(
                d_clean, d_rolled,
                "post-rollback draft predictions diverged for kept={kept}"
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires local Dory 2.0 NVFP4 checkpoint on GPU"]
    fn dory2_nvfp4_last_loop_chunking_and_speculative() -> Result<()> {
        let dir = PathBuf::from(std::env::var("DORY2_NVFP4_MODEL").unwrap_or_else(|_| {
            format!(
                "{}/models/dory-2.0-4b-nvfp4",
                std::env::var("HOME").unwrap_or_default()
            )
        }));
        let model = Dory2Model::load(&dir, Some(4), Some(Dory2KvCacheMode::LastLoop))?;
        let mut ws = model.new_workspace(64)?;

        // 1) Self-speculation is explicitly disabled under LastLoop when K > 1.
        assert!(
            model.new_sequence(128, true).is_err(),
            "LastLoop with K > 1 must reject self-speculative sequence creation"
        );

        // 2) Prefix restore exactness in LastLoop mode (12+9 chunked vs restored 12+9).
        let mut cache = model.new_prefix_cache(512 * 1024 * 1024);
        let mut seq_chunked = model.new_sequence(128, false)?;
        model.prefill_hidden(&mut ws, &mut seq_chunked, &PROMPT_IDS[..12])?;
        cache.retain(&model, &seq_chunked, &PROMPT_IDS[..12])?;
        model.prefill(&mut ws, &mut seq_chunked, &PROMPT_IDS[12..])?;
        let chunked_logits = model.logits_to_host(&seq_chunked)?;

        let mut seq_restored = model.new_sequence(128, false)?;
        assert_eq!(cache.restore(&model, &mut seq_restored, PROMPT_IDS)?, 12);
        model.prefill(&mut ws, &mut seq_restored, &PROMPT_IDS[12..])?;
        let restored_logits = model.logits_to_host(&seq_restored)?;
        let pfx_diff = chunked_logits
            .iter()
            .zip(&restored_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(pfx_diff, 0.0, "LastLoop prefix restore must be bit-exact");

        // 3) Single-chunk prefill + ordinary 24-token decode + rejection of verify_self_speculative.
        let mut seq_full = model.new_sequence(128, false)?;
        model.prefill(&mut ws, &mut seq_full, PROMPT_IDS)?;
        let full_logits = model.logits_to_host(&seq_full)?;
        let chunk_vs_full = full_logits
            .iter()
            .zip(&chunked_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        eprintln!(
            "LastLoop 12+9 vs 21 max_diff={chunk_vs_full:.6}, top1 full={} chunked={}",
            top5(&full_logits)[0].0,
            top5(&chunked_logits)[0].0
        );
        let first = top5(&full_logits)[0].0;
        assert_eq!(first, 1784);
        assert!(
            model
                .verify_self_speculative(&mut ws, &mut seq_full, &[first, first])
                .is_err(),
            "LastLoop with K > 1 must reject verify_self_speculative"
        );

        let mut base_tokens = Vec::with_capacity(24);
        let mut cur = first;
        base_tokens.push(cur);
        for _ in 1..24 {
            model.decode(&mut ws, &mut seq_full, cur)?;
            cur = model.argmax_with_logit(&mut seq_full)?.0;
            base_tokens.push(cur);
        }
        assert_eq!(base_tokens.len(), 24);
        Ok(())
    }
}
