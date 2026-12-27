//! Dory 2.0 CUDA kernels: mixed NVFP4/MXFP8/BF16 W*A16 linears, Gated DeltaProduct
//! (GDP) conv1d + recurrence, gated group RMSNorm, AdaLN/seam/state-update ops, and
//! NoPE causal head_dim=128 FlashAttention.
#![allow(clippy::too_many_arguments)]

use crate::cuda::check_cuda;
use crate::{CudaStream, DeviceBuffer, DeviceInOut, DeviceOutput, Error, Result};
use std::ffi::c_void;

unsafe extern "C" {
    fn infer_dory2_nvfp4_linear(
        input: *const u16,
        weight: *const u8,
        scales: *const u8,
        bias: *const u16,
        output: *mut c_void,
        global_scale: f32,
        rows: u32,
        out_dim: u32,
        cols: u32,
        f32_out: bool,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_mxfp8_linear(
        input: *const u16,
        weight: *const u8,
        scales: *const u8,
        bias: *const u16,
        output: *mut c_void,
        rows: u32,
        out_dim: u32,
        cols: u32,
        f32_out: bool,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_bf16_linear(
        input: *const u16,
        weight: *const u16,
        bias: *const u16,
        output: *mut c_void,
        rows: u32,
        out_dim: u32,
        cols: u32,
        f32_out: bool,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_dequant_mxfp8_bf16(
        weight: *const u8,
        scales: *const u8,
        out: *mut u16,
        out_dim: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_dequant_nvfp4_bf16(
        weight: *const u8,
        scales: *const u8,
        out: *mut u16,
        out_dim: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_add_bias_bf16(
        x: *mut u16,
        bias: *const u16,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_gdp_conv1d_silu(
        x: *const u16,
        weight: *const u16,
        conv_state: *mut u16,
        out: *mut u16,
        snapshots: *mut u16,
        rows: u32,
        dim: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_gdp_recurrence(
        conv_out: *const u16,
        b_in: *const u16,
        a_in: *const u16,
        a_log: *const f32,
        dt_bias: *const f32,
        ssm_state: *mut f32,
        out: *mut u16,
        ssm_snapshots: *mut f32,
        rows: u32,
        m: u32,
        h: u32,
        hv: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_gated_group_rmsnorm(
        x: *const u16,
        z: *const u16,
        weight: *const u16,
        out: *mut u16,
        rows: u32,
        dim: u32,
        group_size: u32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_rmsnorm_adaln(
        x: *const u16,
        norm_w: *const u16,
        scale: *const u16,
        shift: *const u16,
        out: *mut u16,
        rows: u32,
        cols: u32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_seam_entry(
        loop_input: *const u16,
        input_h: *const u16,
        norm_w: *const u16,
        entry_scale: *const u16,
        entry_shift: *const u16,
        input_mix: *const u16,
        out: *mut u16,
        rows: u32,
        cols: u32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_state_update_exit(
        state: *const u16,
        new_x: *const u16,
        proj_out: *const u16,
        base_alpha_raw: *const u16,
        exit_gate: *const u16,
        out_state: *mut u16,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_gated_residual_add(
        residual: *const u16,
        branch: *const u16,
        gate: *const u16,
        out: *mut u16,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_mul_vec_bf16(
        x: *const u16,
        vec: *const u16,
        out: *mut u16,
        rows: u32,
        cols: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_relu2_bf16(x: *const u16, out: *mut u16, count: u32, stream: *mut c_void)
    -> i32;
    fn infer_dory2_pack_vkq_bf16(
        v: *const u16,
        k: *const u16,
        q: *const u16,
        out: *mut u16,
        rows: u32,
        v_w: u32,
        k_w: u32,
        q_w: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_verify_inputs(
        host_tokens: *const u32,
        start_pos: u32,
        count: u32,
        tokens_out: *mut u32,
        pos_out: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_dory2_attention(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        ck: *mut u16,
        cv: *mut u16,
        scratch: *mut f32,
        out: *mut u16,
        pos: *const u32,
        rows: u32,
        qh: u32,
        kh: u32,
        splits: u32,
        capacity: u32,
        stream: *mut c_void,
    ) -> i32;
}

fn invalid(detail: impl Into<String>) -> Error {
    Error::Format {
        label: "Dory2",
        detail: detail.into(),
    }
}

/// Runs a small-batch (`1..=8` rows) row-major NVFP4 W4A16 linear projection into BF16.
pub fn nvfp4_linear_bf16(
    input: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<u8>,
    bias: Option<&DeviceBuffer<u16>>,
    mut output: DeviceOutput<'_, u16>,
    global_scale: f32,
    rows: usize,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || rows > 8
        || out_dim == 0
        || !out_dim.is_multiple_of(16)
        || cols == 0
        || !cols.is_multiple_of(16)
        || input.len() < rows * cols
        || weight.len() != out_dim * (cols / 2)
        || scales.len() != out_dim * (cols / 16)
        || output.len() < rows * out_dim
        || bias.is_some_and(|b| b.len() != out_dim)
        || !global_scale.is_finite()
    {
        return Err(invalid("NVFP4 linear dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_nvfp4_linear",
            infer_dory2_nvfp4_linear(
                input.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                scales.as_const_ptr().cast(),
                bias.map_or(std::ptr::null(), |b| b.as_const_ptr().cast()),
                output.as_mut_ptr().cast(),
                global_scale,
                rows as u32,
                out_dim as u32,
                cols as u32,
                false,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs a small-batch (`1..=8` rows) row-major NVFP4 W4A16 linear projection into F32.
pub fn nvfp4_linear_f32(
    input: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<u8>,
    bias: Option<&DeviceBuffer<u16>>,
    mut output: DeviceOutput<'_, f32>,
    global_scale: f32,
    rows: usize,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || rows > 8
        || out_dim == 0
        || !out_dim.is_multiple_of(16)
        || cols == 0
        || !cols.is_multiple_of(16)
        || input.len() < rows * cols
        || weight.len() != out_dim * (cols / 2)
        || scales.len() != out_dim * (cols / 16)
        || output.len() < rows * out_dim
        || bias.is_some_and(|b| b.len() != out_dim)
        || !global_scale.is_finite()
    {
        return Err(invalid("NVFP4 linear F32 dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_nvfp4_linear",
            infer_dory2_nvfp4_linear(
                input.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                scales.as_const_ptr().cast(),
                bias.map_or(std::ptr::null(), |b| b.as_const_ptr().cast()),
                output.as_mut_ptr().cast(),
                global_scale,
                rows as u32,
                out_dim as u32,
                cols as u32,
                true,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs a small-batch (`1..=8` rows) row-major MXFP8 W8A16 linear projection into BF16.
pub fn mxfp8_linear_bf16(
    input: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<u8>,
    bias: Option<&DeviceBuffer<u16>>,
    mut output: DeviceOutput<'_, u16>,
    rows: usize,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || rows > 8
        || out_dim == 0
        || !out_dim.is_multiple_of(16)
        || cols == 0
        || !cols.is_multiple_of(32)
        || input.len() < rows * cols
        || weight.len() != out_dim * cols
        || scales.len() != out_dim * (cols / 32)
        || output.len() < rows * out_dim
        || bias.is_some_and(|b| b.len() != out_dim)
    {
        return Err(invalid("MXFP8 linear dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_mxfp8_linear",
            infer_dory2_mxfp8_linear(
                input.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                scales.as_const_ptr().cast(),
                bias.map_or(std::ptr::null(), |b| b.as_const_ptr().cast()),
                output.as_mut_ptr().cast(),
                rows as u32,
                out_dim as u32,
                cols as u32,
                false,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs a small-batch (`1..=8` rows) row-major MXFP8 W8A16 linear projection into F32.
pub fn mxfp8_linear_f32(
    input: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<u8>,
    bias: Option<&DeviceBuffer<u16>>,
    mut output: DeviceOutput<'_, f32>,
    rows: usize,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || rows > 8
        || out_dim == 0
        || !out_dim.is_multiple_of(16)
        || cols == 0
        || !cols.is_multiple_of(32)
        || input.len() < rows * cols
        || weight.len() != out_dim * cols
        || scales.len() != out_dim * (cols / 32)
        || output.len() < rows * out_dim
        || bias.is_some_and(|b| b.len() != out_dim)
    {
        return Err(invalid("MXFP8 linear F32 dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_mxfp8_linear",
            infer_dory2_mxfp8_linear(
                input.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                scales.as_const_ptr().cast(),
                bias.map_or(std::ptr::null(), |b| b.as_const_ptr().cast()),
                output.as_mut_ptr().cast(),
                rows as u32,
                out_dim as u32,
                cols as u32,
                true,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs a small-batch (`1..=8` rows) row-major BF16 linear projection into BF16.
pub fn bf16_linear_bf16(
    input: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u16>,
    bias: Option<&DeviceBuffer<u16>>,
    mut output: DeviceOutput<'_, u16>,
    rows: usize,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || rows > 8
        || out_dim == 0
        || !out_dim.is_multiple_of(16)
        || cols == 0
        || !cols.is_multiple_of(16)
        || input.len() < rows * cols
        || weight.len() != out_dim * cols
        || output.len() < rows * out_dim
        || bias.is_some_and(|b| b.len() != out_dim)
    {
        return Err(invalid("BF16 linear dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_bf16_linear",
            infer_dory2_bf16_linear(
                input.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                bias.map_or(std::ptr::null(), |b| b.as_const_ptr().cast()),
                output.as_mut_ptr().cast(),
                rows as u32,
                out_dim as u32,
                cols as u32,
                false,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs a small-batch (`1..=8` rows) row-major BF16 linear projection into F32.
pub fn bf16_linear_f32(
    input: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u16>,
    bias: Option<&DeviceBuffer<u16>>,
    mut output: DeviceOutput<'_, f32>,
    rows: usize,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || rows > 8
        || out_dim == 0
        || !out_dim.is_multiple_of(16)
        || cols == 0
        || !cols.is_multiple_of(16)
        || input.len() < rows * cols
        || weight.len() != out_dim * cols
        || output.len() < rows * out_dim
        || bias.is_some_and(|b| b.len() != out_dim)
    {
        return Err(invalid("BF16 linear F32 dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_bf16_linear",
            infer_dory2_bf16_linear(
                input.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                bias.map_or(std::ptr::null(), |b| b.as_const_ptr().cast()),
                output.as_mut_ptr().cast(),
                rows as u32,
                out_dim as u32,
                cols as u32,
                true,
                stream.as_raw(),
            ),
        )
    }
}

/// Dequantizes a row-major MXFP8 weight matrix into BF16 scratch for cuBLASLt prefill.
pub fn dequant_mxfp8_bf16(
    weight: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<u8>,
    mut out: DeviceOutput<'_, u16>,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if out_dim == 0
        || cols == 0
        || !cols.is_multiple_of(32)
        || weight.len() != out_dim * cols
        || scales.len() != out_dim * (cols / 32)
        || out.len() < out_dim * cols
    {
        return Err(invalid("MXFP8 dequant dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_dequant_mxfp8_bf16",
            infer_dory2_dequant_mxfp8_bf16(
                weight.as_const_ptr().cast(),
                scales.as_const_ptr().cast(),
                out.as_mut_ptr().cast(),
                out_dim as u32,
                cols as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Dequantizes a row-major NVFP4 weight matrix (without global_scale) into BF16 scratch.
pub fn dequant_nvfp4_bf16(
    weight: &DeviceBuffer<u8>,
    scales: &DeviceBuffer<u8>,
    mut out: DeviceOutput<'_, u16>,
    out_dim: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if out_dim == 0
        || cols == 0
        || !cols.is_multiple_of(16)
        || weight.len() != out_dim * (cols / 2)
        || scales.len() != out_dim * (cols / 16)
        || out.len() < out_dim * cols
    {
        return Err(invalid("NVFP4 dequant dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_dequant_nvfp4_bf16",
            infer_dory2_dequant_nvfp4_bf16(
                weight.as_const_ptr().cast(),
                scales.as_const_ptr().cast(),
                out.as_mut_ptr().cast(),
                out_dim as u32,
                cols as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Adds a BF16 bias vector to every row of `x` in place.
pub fn add_bias_bf16(
    mut x: DeviceInOut<'_, u16>,
    bias: &DeviceBuffer<u16>,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0 || cols == 0 || x.len() < rows * cols || bias.len() != cols {
        return Err(invalid("add_bias dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_add_bias_bf16",
            infer_dory2_add_bias_bf16(
                x.as_mut_ptr().cast(),
                bias.as_const_ptr().cast(),
                rows as u32,
                cols as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs width-4 causal depthwise conv1d + SiLU on `[rows, dim]`, updating `conv_state`
/// (`[3, dim]`) and optionally writing per-step post-token conv state snapshots (`[rows, 3, dim]`).
pub fn gdp_conv1d_silu(
    x: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u16>,
    mut conv_state: DeviceInOut<'_, u16>,
    mut out: DeviceOutput<'_, u16>,
    mut snapshots: Option<DeviceOutput<'_, u16>>,
    rows: usize,
    dim: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || dim == 0
        || x.len() < rows * dim
        || weight.len() != dim * 4
        || conv_state.len() != dim * 3
        || out.len() < rows * dim
        || snapshots.as_ref().is_some_and(|s| s.len() < rows * 3 * dim)
    {
        return Err(invalid("GDP conv1d dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_gdp_conv1d_silu",
            infer_dory2_gdp_conv1d_silu(
                x.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                conv_state.as_mut_ptr().cast(),
                out.as_mut_ptr().cast(),
                snapshots
                    .as_mut()
                    .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr().cast()),
                rows as u32,
                dim as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs Gated DeltaProduct recurrence (`K=64, V=32`, arbitrary `M, H, HV` with `HV % H == 0`).
/// Optionally records per-token F32 state snapshots `[rows, HV, 32, 64]` for speculative rollback.
pub fn gdp_recurrence(
    conv_out: &DeviceBuffer<u16>,
    b_in: &DeviceBuffer<u16>,
    a_in: &DeviceBuffer<u16>,
    a_log: &DeviceBuffer<f32>,
    dt_bias: &DeviceBuffer<f32>,
    mut ssm_state: DeviceInOut<'_, f32>,
    mut out: DeviceOutput<'_, u16>,
    mut ssm_snapshots: Option<DeviceOutput<'_, f32>>,
    rows: usize,
    m: usize,
    h: usize,
    hv: usize,
    stream: &CudaStream,
) -> Result<()> {
    let vdim = hv * 32;
    let kdim = h * 64;
    let conv_dim = m * vdim + (m + 1) * kdim;
    let state_elems = hv * 32 * 64;
    if rows == 0
        || m == 0
        || h == 0
        || hv == 0
        || !hv.is_multiple_of(h)
        || conv_out.len() < rows * conv_dim
        || b_in.len() < rows * m * hv
        || a_in.len() < rows * hv
        || a_log.len() != hv
        || dt_bias.len() != hv
        || ssm_state.len() != state_elems
        || out.len() < rows * vdim
        || ssm_snapshots
            .as_ref()
            .is_some_and(|s| s.len() < rows * state_elems)
    {
        return Err(invalid("GDP recurrence dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_gdp_recurrence",
            infer_dory2_gdp_recurrence(
                conv_out.as_const_ptr().cast(),
                b_in.as_const_ptr().cast(),
                a_in.as_const_ptr().cast(),
                a_log.as_const_ptr().cast(),
                dt_bias.as_const_ptr().cast(),
                ssm_state.as_mut_ptr().cast(),
                out.as_mut_ptr().cast(),
                ssm_snapshots
                    .as_mut()
                    .map_or(std::ptr::null_mut(), |s| s.as_mut_ptr().cast()),
                rows as u32,
                m as u32,
                h as u32,
                hv as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs gated group RMSNorm: `out = rms_norm_group(x * silu(z)) * weight`.
pub fn gated_group_rmsnorm(
    x: &DeviceBuffer<u16>,
    z: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u16>,
    mut out: DeviceOutput<'_, u16>,
    rows: usize,
    dim: usize,
    group_size: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || dim == 0
        || group_size == 0
        || !dim.is_multiple_of(group_size)
        || x.len() < rows * dim
        || z.len() < rows * dim
        || weight.len() != dim
        || out.len() < rows * dim
    {
        return Err(invalid("gated group RMSNorm dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_gated_group_rmsnorm",
            infer_dory2_gated_group_rmsnorm(
                x.as_const_ptr().cast(),
                z.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                out.as_mut_ptr().cast(),
                rows as u32,
                dim as u32,
                group_size as u32,
                eps,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs RMSNorm, optionally fused with AdaLN modulation `scale * normed + shift`.
pub fn rmsnorm_adaln(
    x: &DeviceBuffer<u16>,
    norm_w: &DeviceBuffer<u16>,
    scale: Option<&DeviceBuffer<u16>>,
    shift: Option<&DeviceBuffer<u16>>,
    mut out: DeviceOutput<'_, u16>,
    rows: usize,
    cols: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || cols == 0
        || x.len() < rows * cols
        || norm_w.len() != cols
        || out.len() < rows * cols
        || scale.is_some() != shift.is_some()
        || scale.is_some_and(|s| s.len() != cols)
        || shift.is_some_and(|s| s.len() != cols)
    {
        return Err(invalid("RMSNorm/AdaLN dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_rmsnorm_adaln",
            infer_dory2_rmsnorm_adaln(
                x.as_const_ptr().cast(),
                norm_w.as_const_ptr().cast(),
                scale.map_or(std::ptr::null(), |s| s.as_const_ptr().cast()),
                shift.map_or(std::ptr::null(), |s| s.as_const_ptr().cast()),
                out.as_mut_ptr().cast(),
                rows as u32,
                cols as u32,
                eps,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs loop seam re-entry: `entry_scale * rms_norm(loop_input) + entry_shift + input_mix * input_h`.
pub fn seam_entry(
    loop_input: &DeviceBuffer<u16>,
    input_h: &DeviceBuffer<u16>,
    norm_w: &DeviceBuffer<u16>,
    entry_scale: &DeviceBuffer<u16>,
    entry_shift: &DeviceBuffer<u16>,
    input_mix: Option<&DeviceBuffer<u16>>,
    mut out: DeviceOutput<'_, u16>,
    rows: usize,
    cols: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || cols == 0
        || loop_input.len() < rows * cols
        || input_h.len() < rows * cols
        || norm_w.len() != cols
        || entry_scale.len() != cols
        || entry_shift.len() != cols
        || input_mix.is_some_and(|m| m.len() != cols)
        || out.len() < rows * cols
    {
        return Err(invalid("seam entry dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_seam_entry",
            infer_dory2_seam_entry(
                loop_input.as_const_ptr().cast(),
                input_h.as_const_ptr().cast(),
                norm_w.as_const_ptr().cast(),
                entry_scale.as_const_ptr().cast(),
                entry_shift.as_const_ptr().cast(),
                input_mix.map_or(std::ptr::null(), |m| m.as_const_ptr().cast()),
                out.as_mut_ptr().cast(),
                rows as u32,
                cols as u32,
                eps,
                stream.as_raw(),
            ),
        )
    }
}

/// Runs Dory 2.0 state update + loop exit gate in one pass.
pub fn state_update_exit(
    state: &DeviceBuffer<u16>,
    new_x: &DeviceBuffer<u16>,
    proj_out: &DeviceBuffer<u16>,
    base_alpha_raw: &DeviceBuffer<u16>,
    exit_gate: &DeviceBuffer<u16>,
    mut out_state: DeviceOutput<'_, u16>,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || cols == 0
        || state.len() < rows * cols
        || new_x.len() < rows * cols
        || proj_out.len() < rows * cols
        || base_alpha_raw.len() != cols
        || exit_gate.len() != cols
        || out_state.len() < rows * cols
    {
        return Err(invalid("state update exit dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_state_update_exit",
            infer_dory2_state_update_exit(
                state.as_const_ptr().cast(),
                new_x.as_const_ptr().cast(),
                proj_out.as_const_ptr().cast(),
                base_alpha_raw.as_const_ptr().cast(),
                exit_gate.as_const_ptr().cast(),
                out_state.as_mut_ptr().cast(),
                rows as u32,
                cols as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Computes `residual += branch * gate` (or `residual += branch` when `gate` is `None`) in place.
pub fn gated_residual_add_inplace(
    mut residual: DeviceInOut<'_, u16>,
    branch: &DeviceBuffer<u16>,
    gate: Option<&DeviceBuffer<u16>>,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || cols == 0
        || residual.len() < rows * cols
        || branch.len() < rows * cols
        || gate.is_some_and(|g| g.len() != cols)
    {
        return Err(invalid("gated residual add inplace dimensions"));
    }
    let ptr = residual.as_mut_ptr().cast();
    unsafe {
        check_cuda(
            "infer_dory2_gated_residual_add",
            infer_dory2_gated_residual_add(
                ptr,
                branch.as_const_ptr().cast(),
                gate.map_or(std::ptr::null(), |g| g.as_const_ptr().cast()),
                ptr,
                rows as u32,
                cols as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Computes `out = residual + branch * gate` (or `residual + branch` when `gate` is `None`).
pub fn gated_residual_add(
    residual: &DeviceBuffer<u16>,
    branch: &DeviceBuffer<u16>,
    gate: Option<&DeviceBuffer<u16>>,
    mut out: DeviceOutput<'_, u16>,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || cols == 0
        || residual.len() < rows * cols
        || branch.len() < rows * cols
        || gate.is_some_and(|g| g.len() != cols)
        || out.len() < rows * cols
    {
        return Err(invalid("gated residual add dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_gated_residual_add",
            infer_dory2_gated_residual_add(
                residual.as_const_ptr().cast(),
                branch.as_const_ptr().cast(),
                gate.map_or(std::ptr::null(), |g| g.as_const_ptr().cast()),
                out.as_mut_ptr().cast(),
                rows as u32,
                cols as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Multiplies each row of `x` elementwise by `vec`: `out[r, c] = x[r, c] * vec[c]`.
pub fn mul_vec_bf16(
    x: &DeviceBuffer<u16>,
    vec: &DeviceBuffer<u16>,
    mut out: DeviceOutput<'_, u16>,
    rows: usize,
    cols: usize,
    stream: &CudaStream,
) -> Result<()> {
    if rows == 0
        || cols == 0
        || x.len() < rows * cols
        || vec.len() != cols
        || out.len() < rows * cols
    {
        return Err(invalid("mul_vec dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_mul_vec_bf16",
            infer_dory2_mul_vec_bf16(
                x.as_const_ptr().cast(),
                vec.as_const_ptr().cast(),
                out.as_mut_ptr().cast(),
                rows as u32,
                cols as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Computes elementwise squared ReLU (`max(x, 0)^2`) in place in BF16.
pub fn relu2_bf16_inplace(
    mut x: DeviceInOut<'_, u16>,
    count: usize,
    stream: &CudaStream,
) -> Result<()> {
    if count == 0 || count > u32::MAX as usize || x.len() < count {
        return Err(invalid("relu2 inplace dimensions"));
    }
    let ptr = x.as_mut_ptr().cast();
    unsafe {
        check_cuda(
            "infer_dory2_relu2_bf16",
            infer_dory2_relu2_bf16(ptr, ptr, count as u32, stream.as_raw()),
        )
    }
}

/// Computes elementwise squared ReLU (`max(x, 0)^2`) in BF16.
pub fn relu2_bf16(
    x: &DeviceBuffer<u16>,
    mut out: DeviceOutput<'_, u16>,
    count: usize,
    stream: &CudaStream,
) -> Result<()> {
    if count == 0 || count > u32::MAX as usize || x.len() < count || out.len() < count {
        return Err(invalid("relu2 dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_relu2_bf16",
            infer_dory2_relu2_bf16(
                x.as_const_ptr().cast(),
                out.as_mut_ptr().cast(),
                count as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Packs per-row `[v | k | q]` slices into contiguous `[rows, v_w + k_w + q_w]` BF16 rows.
pub fn pack_vkq_bf16(
    v: &DeviceBuffer<u16>,
    k: &DeviceBuffer<u16>,
    q: &DeviceBuffer<u16>,
    mut out: DeviceOutput<'_, u16>,
    rows: usize,
    v_w: usize,
    k_w: usize,
    q_w: usize,
    stream: &CudaStream,
) -> Result<()> {
    let total_w = v_w + k_w + q_w;
    if rows == 0
        || total_w == 0
        || v.len() < rows * v_w
        || k.len() < rows * k_w
        || q.len() < rows * q_w
        || out.len() < rows * total_w
    {
        return Err(invalid("pack_vkq dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_pack_vkq_bf16",
            infer_dory2_pack_vkq_bf16(
                v.as_const_ptr().cast(),
                k.as_const_ptr().cast(),
                q.as_const_ptr().cast(),
                out.as_mut_ptr().cast(),
                rows as u32,
                v_w as u32,
                k_w as u32,
                q_w as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Writes up to 8 verify token IDs and contiguous positions directly on `stream`
/// without a host/default-stream synchronization.
pub fn verify_inputs_on_stream(
    tokens: &[u32],
    start_pos: u32,
    mut tokens_out: DeviceOutput<'_, u32>,
    mut pos_out: DeviceOutput<'_, u32>,
    stream: &CudaStream,
) -> Result<()> {
    if tokens.is_empty()
        || tokens.len() > 8
        || tokens_out.len() < tokens.len()
        || pos_out.len() < tokens.len()
    {
        return Err(invalid("verify_inputs dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_verify_inputs",
            infer_dory2_verify_inputs(
                tokens.as_ptr(),
                start_pos,
                tokens.len() as u32,
                tokens_out.as_mut_ptr().cast(),
                pos_out.as_mut_ptr().cast(),
                stream.as_raw(),
            ),
        )
    }
}

/// Returns the F32 scratch length required by [`attention_128`].
pub fn attention_128_workspace_len(rows: usize, qheads: usize, splits: usize) -> usize {
    let split_len = rows * qheads * splits * 130;
    let fa_verify_len = splits * qheads * rows * 129 + qheads * rows + 4;
    let fa_prefill_len = rows * qheads + 4;
    split_len.max(fa_verify_len).max(fa_prefill_len)
}

/// Appends K/V at `positions` and computes causal NoPE GQA attention (`head_dim = 128`).
pub fn attention_128(
    q: &DeviceBuffer<u16>,
    k: &DeviceBuffer<u16>,
    v: &DeviceBuffer<u16>,
    mut cache_k: DeviceInOut<'_, u16>,
    mut cache_v: DeviceInOut<'_, u16>,
    mut scratch: DeviceOutput<'_, f32>,
    mut out: DeviceOutput<'_, u16>,
    positions: &DeviceBuffer<u32>,
    rows: usize,
    qheads: usize,
    kvheads: usize,
    splits: usize,
    capacity: usize,
    stream: &CudaStream,
) -> Result<()> {
    let need = attention_128_workspace_len(rows, qheads, splits);
    if rows == 0
        || qheads == 0
        || kvheads == 0
        || !qheads.is_multiple_of(kvheads)
        || splits == 0
        || capacity == 0
        || q.len() < rows * qheads * 128
        || k.len() < rows * kvheads * 128
        || v.len() < rows * kvheads * 128
        || cache_k.len() < capacity * kvheads * 128
        || cache_v.len() < capacity * kvheads * 128
        || scratch.len() < need
        || out.len() < rows * qheads * 128
        || positions.len() < rows
    {
        return Err(invalid("attention_128 dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_dory2_attention",
            infer_dory2_attention(
                q.as_const_ptr().cast(),
                k.as_const_ptr().cast(),
                v.as_const_ptr().cast(),
                cache_k.as_mut_ptr().cast(),
                cache_v.as_mut_ptr().cast(),
                scratch.as_mut_ptr().cast(),
                out.as_mut_ptr().cast(),
                positions.as_const_ptr().cast(),
                rows as u32,
                qheads as u32,
                kvheads as u32,
                splits as u32,
                capacity as u32,
                stream.as_raw(),
            ),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn mixed_small_linears_and_dequant_match_cpu() -> Result<()> {
        let stream = CudaStream::new_non_blocking()?;
        let rows = 4usize;
        let out_dim = 32usize;
        let cols = 64usize;

        let x_f32: Vec<f32> = (0..rows * cols)
            .map(|i| (((i * 17 + 3) % 23) as f32 - 11.0) * 0.125)
            .collect();
        let x_bf16: Vec<u16> = x_f32.iter().copied().map(f32_to_bf16).collect();
        let x_dev = DeviceBuffer::from_host(&x_bf16)?;

        let bias_f32: Vec<f32> = (0..out_dim).map(|i| (i as f32 - 15.0) * 0.05).collect();
        let bias_bf16: Vec<u16> = bias_f32.iter().copied().map(f32_to_bf16).collect();
        let bias_dev = DeviceBuffer::from_host(&bias_bf16)?;

        // 1) MXFP8 linear + dequant
        let mxfp8_w: Vec<u8> = (0..out_dim * cols)
            .map(|i| {
                let sign = ((i * 7) & 1) as u8;
                let exp = ((i * 3) % 10 + 2) as u8;
                let mant = (i % 8) as u8;
                (sign << 7) | (exp << 3) | mant
            })
            .collect();
        let mxfp8_s: Vec<u8> = (0..out_dim * (cols / 32))
            .map(|i| 124 + (i % 6) as u8)
            .collect();
        let mxfp8_w_dev = DeviceBuffer::from_host(&mxfp8_w)?;
        let mxfp8_s_dev = DeviceBuffer::from_host(&mxfp8_s)?;
        let mut out_f32 = DeviceBuffer::<f32>::zeroed(rows * out_dim)?;
        mxfp8_linear_f32(
            &x_dev,
            &mxfp8_w_dev,
            &mxfp8_s_dev,
            Some(&bias_dev),
            out_f32.output(),
            rows,
            out_dim,
            cols,
            &stream,
        )?;
        let mut deq_mxfp8 = DeviceBuffer::<u16>::zeroed(out_dim * cols)?;
        dequant_mxfp8_bf16(
            &mxfp8_w_dev,
            &mxfp8_s_dev,
            deq_mxfp8.output(),
            out_dim,
            cols,
            &stream,
        )?;
        stream.synchronize()?;
        let got_mxfp8 = out_f32.copy_to_host(&stream)?;
        let got_deq_mxfp8 = deq_mxfp8.copy_to_host(&stream)?;
        for o in 0..out_dim {
            for k in 0..cols {
                let expected_w = e4m3_to_f32(mxfp8_w[o * cols + k])
                    * e8m0_to_f32(mxfp8_s[o * (cols / 32) + k / 32]);
                let got_w = bf16_to_f32(got_deq_mxfp8[o * cols + k]);
                assert!((expected_w - got_w).abs() <= 1e-2 * expected_w.abs().max(1.0));
            }
            for r in 0..rows {
                let mut acc = 0.0f32;
                for k in 0..cols {
                    let w = bf16_to_f32(f32_to_bf16(
                        e4m3_to_f32(mxfp8_w[o * cols + k])
                            * e8m0_to_f32(mxfp8_s[o * (cols / 32) + k / 32]),
                    ));
                    acc += w * bf16_to_f32(x_bf16[r * cols + k]);
                }
                acc += bf16_to_f32(bias_bf16[o]);
                let diff = (acc - got_mxfp8[r * out_dim + o]).abs();
                assert!(
                    diff < 1e-3,
                    "MXFP8 mismatch at ({r},{o}): {acc} vs {}",
                    got_mxfp8[r * out_dim + o]
                );
            }
        }

        // 2) NVFP4 linear + dequant
        let nvfp4_w: Vec<u8> = (0..out_dim * (cols / 2))
            .map(|i| (((i * 5) & 0x0f) as u8) | ((((i * 11 + 3) & 0x0f) as u8) << 4))
            .collect();
        let nvfp4_s: Vec<u8> = (0..out_dim * (cols / 16))
            .map(|i| (((i % 8) + 4) << 3) as u8 | ((i * 3) % 8) as u8)
            .collect();
        let global_scale = 0.375f32;
        let nvfp4_w_dev = DeviceBuffer::from_host(&nvfp4_w)?;
        let nvfp4_s_dev = DeviceBuffer::from_host(&nvfp4_s)?;
        nvfp4_linear_f32(
            &x_dev,
            &nvfp4_w_dev,
            &nvfp4_s_dev,
            Some(&bias_dev),
            out_f32.output(),
            global_scale,
            rows,
            out_dim,
            cols,
            &stream,
        )?;
        let mut deq_nvfp4 = DeviceBuffer::<u16>::zeroed(out_dim * cols)?;
        dequant_nvfp4_bf16(
            &nvfp4_w_dev,
            &nvfp4_s_dev,
            deq_nvfp4.output(),
            out_dim,
            cols,
            &stream,
        )?;
        stream.synchronize()?;
        let got_nvfp4 = out_f32.copy_to_host(&stream)?;
        let got_deq_nvfp4 = deq_nvfp4.copy_to_host(&stream)?;
        for o in 0..out_dim {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for k in 0..cols {
                    let byte = nvfp4_w[o * (cols / 2) + k / 2];
                    let nib = if k % 2 == 0 { byte & 0x0f } else { byte >> 4 };
                    let w = bf16_to_f32(f32_to_bf16(
                        e2m1_to_f32(nib) * e4m3_to_f32(nvfp4_s[o * (cols / 16) + k / 16]),
                    ));
                    assert_eq!(w, bf16_to_f32(got_deq_nvfp4[o * cols + k]));
                    acc += w * bf16_to_f32(x_bf16[r * cols + k]);
                }
                acc = acc * global_scale + bf16_to_f32(bias_bf16[o]);
                let diff = (acc - got_nvfp4[r * out_dim + o]).abs();
                assert!(
                    diff < 1e-3,
                    "NVFP4 mismatch at ({r},{o}): {acc} vs {}",
                    got_nvfp4[r * out_dim + o]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn gdp_conv_recurrence_and_gated_norm_match_cpu() -> Result<()> {
        let stream = CudaStream::new_non_blocking()?;
        let rows = 5usize;
        let m = 3usize;
        let h = 2usize;
        let hv = 4usize;
        let k_dim = 64usize;
        let v_dim = 32usize;
        let vdim = hv * v_dim;
        let kdim = h * k_dim;
        let conv_dim = m * vdim + (m + 1) * kdim;

        let x_bf16: Vec<u16> = (0..rows * conv_dim)
            .map(|i| f32_to_bf16((((i * 13 + 7) % 19) as f32 - 9.0) * 0.08))
            .collect();
        let w_bf16: Vec<u16> = (0..conv_dim * 4)
            .map(|i| f32_to_bf16((((i * 5 + 1) % 11) as f32 - 5.0) * 0.1))
            .collect();
        let b_bf16: Vec<u16> = (0..rows * m * hv)
            .map(|i| f32_to_bf16(((i % 9) as f32 - 4.0) * 0.25))
            .collect();
        let a_bf16: Vec<u16> = (0..rows * hv)
            .map(|i| f32_to_bf16(((i % 7) as f32 - 3.0) * 0.2))
            .collect();
        let a_log: Vec<f32> = (0..hv).map(|i| -1.5 + i as f32 * 0.2).collect();
        let dt_bias: Vec<f32> = (0..hv).map(|i| 0.5 + i as f32 * 0.1).collect();

        // CPU reference
        let mut cpu_conv_state = vec![0.0f32; 3 * conv_dim];
        let mut cpu_conv_out = vec![0u16; rows * conv_dim];
        let mut cpu_conv_snaps = vec![vec![0u16; 3 * conv_dim]; rows];
        for t in 0..rows {
            for d in 0..conv_dim {
                let cur = bf16_to_f32(x_bf16[t * conv_dim + d]);
                let acc = bf16_to_f32(w_bf16[d * 4]) * cpu_conv_state[d]
                    + bf16_to_f32(w_bf16[d * 4 + 1]) * cpu_conv_state[conv_dim + d]
                    + bf16_to_f32(w_bf16[d * 4 + 2]) * cpu_conv_state[2 * conv_dim + d]
                    + bf16_to_f32(w_bf16[d * 4 + 3]) * cur;
                let silu = acc / (1.0 + (-acc).exp());
                cpu_conv_out[t * conv_dim + d] = f32_to_bf16(silu);
                cpu_conv_state[d] = cpu_conv_state[conv_dim + d];
                cpu_conv_state[conv_dim + d] = cpu_conv_state[2 * conv_dim + d];
                cpu_conv_state[2 * conv_dim + d] = cur;
                cpu_conv_snaps[t][d] = f32_to_bf16(cpu_conv_state[d]);
                cpu_conv_snaps[t][conv_dim + d] = f32_to_bf16(cpu_conv_state[conv_dim + d]);
                cpu_conv_snaps[t][2 * conv_dim + d] = f32_to_bf16(cpu_conv_state[2 * conv_dim + d]);
            }
        }

        let mut cpu_ssm = vec![0.0f32; hv * v_dim * k_dim];
        let mut cpu_out = vec![0.0f32; rows * vdim];
        let mut cpu_ssm_snap2 = vec![0.0f32; hv * v_dim * k_dim];
        for t in 0..rows {
            for head in 0..hv {
                let g_head = head / (hv / h);
                let a_val = bf16_to_f32(a_bf16[t * hv + head]);
                let x_sp = a_val + dt_bias[head];
                let sp = if x_sp > 20.0 {
                    x_sp
                } else {
                    (1.0 + x_sp.exp()).ln()
                };
                let decay = (-(a_log[head].exp()) * sp).exp();
                let st = &mut cpu_ssm[head * v_dim * k_dim..(head + 1) * v_dim * k_dim];
                for val in st.iter_mut() {
                    *val *= decay;
                }
                for step in 0..m {
                    let k_off = t * conv_dim + m * vdim + step * kdim + g_head * k_dim;
                    let mut k = [0.0f32; 64];
                    let mut sq = 0.0f32;
                    for j in 0..k_dim {
                        k[j] = bf16_to_f32(cpu_conv_out[k_off + j]);
                        sq += k[j] * k[j];
                    }
                    let inv = 1.0 / (sq + 1e-6).sqrt();
                    for val in &mut k {
                        *val *= inv;
                    }
                    let b_val = bf16_to_f32(b_bf16[t * m * hv + step * hv + head]);
                    let beta = 1.0 / (1.0 + (-b_val).exp());
                    let v_off = t * conv_dim + step * vdim + head * v_dim;
                    for r in 0..v_dim {
                        let mut dot = 0.0f32;
                        for j in 0..k_dim {
                            dot += st[r * k_dim + j] * k[j];
                        }
                        let delta = (bf16_to_f32(cpu_conv_out[v_off + r]) - dot) * beta;
                        for j in 0..k_dim {
                            st[r * k_dim + j] += delta * k[j];
                        }
                    }
                }
                let q_off = t * conv_dim + m * vdim + m * kdim + g_head * k_dim;
                let mut q = [0.0f32; 64];
                let mut sq = 0.0f32;
                for j in 0..k_dim {
                    q[j] = bf16_to_f32(cpu_conv_out[q_off + j]);
                    sq += q[j] * q[j];
                }
                let inv = (1.0 / (sq + 1e-6).sqrt()) * 0.125;
                for val in &mut q {
                    *val *= inv;
                }
                for r in 0..v_dim {
                    let mut o = 0.0f32;
                    for j in 0..k_dim {
                        o += st[r * k_dim + j] * q[j];
                    }
                    cpu_out[t * vdim + head * v_dim + r] = o;
                }
            }
            if t == 2 {
                cpu_ssm_snap2.copy_from_slice(&cpu_ssm);
            }
        }

        // GPU execution
        let x_dev = DeviceBuffer::from_host(&x_bf16)?;
        let w_dev = DeviceBuffer::from_host(&w_bf16)?;
        let mut conv_state_dev = DeviceBuffer::<u16>::zeroed(3 * conv_dim)?;
        let mut conv_out_dev = DeviceBuffer::<u16>::zeroed(rows * conv_dim)?;
        let mut conv_snaps_dev = DeviceBuffer::<u16>::zeroed(rows * 3 * conv_dim)?;
        gdp_conv1d_silu(
            &x_dev,
            &w_dev,
            conv_state_dev.inout(),
            conv_out_dev.output(),
            Some(conv_snaps_dev.output()),
            rows,
            conv_dim,
            &stream,
        )?;
        let b_dev = DeviceBuffer::from_host(&b_bf16)?;
        let a_dev = DeviceBuffer::from_host(&a_bf16)?;
        let a_log_dev = DeviceBuffer::from_host(&a_log)?;
        let dt_bias_dev = DeviceBuffer::from_host(&dt_bias)?;
        let mut ssm_dev = DeviceBuffer::<f32>::zeroed(hv * v_dim * k_dim)?;
        let mut out_dev = DeviceBuffer::<u16>::zeroed(rows * vdim)?;
        let mut ssm_snaps_dev = DeviceBuffer::<f32>::zeroed(rows * hv * v_dim * k_dim)?;
        gdp_recurrence(
            &conv_out_dev,
            &b_dev,
            &a_dev,
            &a_log_dev,
            &dt_bias_dev,
            ssm_dev.inout(),
            out_dev.output(),
            Some(ssm_snaps_dev.output()),
            rows,
            m,
            h,
            hv,
            &stream,
        )?;
        stream.synchronize()?;

        let got_out = out_dev.copy_to_host(&stream)?;
        let got_ssm = ssm_dev.copy_to_host(&stream)?;
        let got_ssm_snaps = ssm_snaps_dev.copy_to_host(&stream)?;
        let got_conv_snaps = conv_snaps_dev.copy_to_host(&stream)?;

        let max_out_diff = got_out
            .iter()
            .zip(&cpu_out)
            .map(|(&g, &e)| (bf16_to_f32(g) - e).abs())
            .fold(0.0f32, f32::max);
        assert!(max_out_diff < 5e-3, "GDP out max_diff={max_out_diff}");

        let max_ssm_diff = got_ssm
            .iter()
            .zip(&cpu_ssm)
            .map(|(&g, &e)| (g - e).abs())
            .fold(0.0f32, f32::max);
        assert!(max_ssm_diff < 2e-3, "GDP final ssm max_diff={max_ssm_diff}");

        let snap2 = &got_ssm_snaps[2 * hv * v_dim * k_dim..3 * hv * v_dim * k_dim];
        let max_snap2_diff = snap2
            .iter()
            .zip(&cpu_ssm_snap2)
            .map(|(&g, &e)| (g - e).abs())
            .fold(0.0f32, f32::max);
        assert!(max_snap2_diff < 2e-3, "GDP snap2 max_diff={max_snap2_diff}");

        let conv_snap2 = &got_conv_snaps[2 * 3 * conv_dim..3 * 3 * conv_dim];
        assert_eq!(conv_snap2, cpu_conv_snaps[2].as_slice());

        // Gated group RMSNorm check
        let z_bf16: Vec<u16> = (0..rows * vdim)
            .map(|i| f32_to_bf16((((i * 7 + 2) % 15) as f32 - 7.0) * 0.2))
            .collect();
        let nw_bf16: Vec<u16> = (0..vdim)
            .map(|i| f32_to_bf16(0.8 + (i % 5) as f32 * 0.1))
            .collect();
        let z_dev = DeviceBuffer::from_host(&z_bf16)?;
        let nw_dev = DeviceBuffer::from_host(&nw_bf16)?;
        let mut normed_dev = DeviceBuffer::<u16>::zeroed(rows * vdim)?;
        let group_size = vdim / h;
        gated_group_rmsnorm(
            &out_dev,
            &z_dev,
            &nw_dev,
            normed_dev.output(),
            rows,
            vdim,
            group_size,
            1e-5,
            &stream,
        )?;
        stream.synchronize()?;
        let got_normed = normed_dev.copy_to_host(&stream)?;
        for r in 0..rows {
            for g in 0..h {
                let base = r * vdim + g * group_size;
                let mut ys = vec![0.0f32; group_size];
                let mut sq = 0.0f32;
                for i in 0..group_size {
                    let xv = bf16_to_f32(got_out[base + i]);
                    let zv = bf16_to_f32(z_bf16[base + i]);
                    let y = xv * zv / (1.0 + (-zv).exp());
                    ys[i] = y;
                    sq += y * y;
                }
                let rstd = 1.0 / (sq / group_size as f32 + 1e-5).sqrt();
                for i in 0..group_size {
                    let exp = ys[i] * rstd * bf16_to_f32(nw_bf16[g * group_size + i]);
                    let got = bf16_to_f32(got_normed[base + i]);
                    assert!((exp - got).abs() < 1e-2, "gated norm diff: {exp} vs {got}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn attention_128_prefill_verify_and_decode_match_cpu() -> Result<()> {
        let stream = CudaStream::new_non_blocking()?;
        let qh = 6usize;
        let kh = 2usize;
        let cap = 64usize;
        let prefill = 20usize;
        let verify = 4usize;
        let total = prefill + verify + 1;

        let q_all: Vec<u16> = (0..total * qh * 128)
            .map(|i| f32_to_bf16((((i * 11 + 3) % 17) as f32 - 8.0) * 0.1))
            .collect();
        let k_all: Vec<u16> = (0..total * kh * 128)
            .map(|i| f32_to_bf16((((i * 7 + 5) % 19) as f32 - 9.0) * 0.1))
            .collect();
        let v_all: Vec<u16> = (0..total * kh * 128)
            .map(|i| f32_to_bf16((((i * 13 + 1) % 15) as f32 - 7.0) * 0.1))
            .collect();

        // CPU causal reference
        let scale = 1.0 / 128.0f32.sqrt();
        let mut cpu_out = vec![0.0f32; total * qh * 128];
        for t in 0..total {
            for head in 0..qh {
                let kvh = head / (qh / kh);
                let mut scores = vec![0.0f32; t + 1];
                let mut max_s = f32::NEG_INFINITY;
                for s in 0..=t {
                    let mut dot = 0.0f32;
                    for d in 0..128 {
                        dot += bf16_to_f32(q_all[(t * qh + head) * 128 + d])
                            * bf16_to_f32(k_all[(s * kh + kvh) * 128 + d]);
                    }
                    scores[s] = dot * scale;
                    max_s = max_s.max(scores[s]);
                }
                let mut denom = 0.0f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    denom += *sc;
                }
                for d in 0..128 {
                    let mut acc = 0.0f32;
                    for s in 0..=t {
                        acc += (scores[s] / denom) * bf16_to_f32(v_all[(s * kh + kvh) * 128 + d]);
                    }
                    cpu_out[(t * qh + head) * 128 + d] = acc;
                }
            }
        }

        let mut ck = DeviceBuffer::<u16>::zeroed(cap * kh * 128)?;
        let mut cv = DeviceBuffer::<u16>::zeroed(cap * kh * 128)?;
        let mut scratch = DeviceBuffer::<f32>::zeroed(attention_128_workspace_len(prefill, qh, 8))?;

        // 1) Prefill (rows = 20 -> FA2 prefill path)
        let q1 = DeviceBuffer::from_host(&q_all[..prefill * qh * 128])?;
        let k1 = DeviceBuffer::from_host(&k_all[..prefill * kh * 128])?;
        let v1 = DeviceBuffer::from_host(&v_all[..prefill * kh * 128])?;
        let pos1 = DeviceBuffer::from_host(&(0..prefill as u32).collect::<Vec<_>>())?;
        let mut o1 = DeviceBuffer::<u16>::zeroed(prefill * qh * 128)?;
        attention_128(
            &q1,
            &k1,
            &v1,
            ck.inout(),
            cv.inout(),
            scratch.output(),
            o1.output(),
            &pos1,
            prefill,
            qh,
            kh,
            8,
            cap,
            &stream,
        )?;

        // 2) Speculative verify (rows = 4 -> split-KV causal path)
        let q2 =
            DeviceBuffer::from_host(&q_all[prefill * qh * 128..(prefill + verify) * qh * 128])?;
        let k2 =
            DeviceBuffer::from_host(&k_all[prefill * kh * 128..(prefill + verify) * kh * 128])?;
        let v2 =
            DeviceBuffer::from_host(&v_all[prefill * kh * 128..(prefill + verify) * kh * 128])?;
        let pos2 = DeviceBuffer::from_host(
            &(prefill as u32..(prefill + verify) as u32).collect::<Vec<_>>(),
        )?;
        let mut o2 = DeviceBuffer::<u16>::zeroed(verify * qh * 128)?;
        attention_128(
            &q2,
            &k2,
            &v2,
            ck.inout(),
            cv.inout(),
            scratch.output(),
            o2.output(),
            &pos2,
            verify,
            qh,
            kh,
            8,
            cap,
            &stream,
        )?;

        // 3) Single-token decode (rows = 1 -> FA2 split-KV decode path)
        let q3 = DeviceBuffer::from_host(&q_all[(prefill + verify) * qh * 128..])?;
        let k3 = DeviceBuffer::from_host(&k_all[(prefill + verify) * kh * 128..])?;
        let v3 = DeviceBuffer::from_host(&v_all[(prefill + verify) * kh * 128..])?;
        let pos3 = DeviceBuffer::from_host(&[(prefill + verify) as u32])?;
        let mut o3 = DeviceBuffer::<u16>::zeroed(qh * 128)?;
        attention_128(
            &q3,
            &k3,
            &v3,
            ck.inout(),
            cv.inout(),
            scratch.output(),
            o3.output(),
            &pos3,
            1,
            qh,
            kh,
            8,
            cap,
            &stream,
        )?;

        stream.synchronize()?;
        let mut got = o1.copy_to_host(&stream)?.to_vec();
        got.extend_from_slice(&o2.copy_to_host(&stream)?);
        got.extend_from_slice(&o3.copy_to_host(&stream)?);
        let max_diff = got
            .iter()
            .zip(&cpu_out)
            .map(|(&g, &e)| (bf16_to_f32(g) - e).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-2, "attention_128 max_diff={max_diff}");

        // 4) Chunked FA2 prefill (16 + 16 vs CPU) to verify bottom-right causal alignment!
        let mut ck2 = DeviceBuffer::<u16>::zeroed(cap * kh * 128)?;
        let mut cv2 = DeviceBuffer::<u16>::zeroed(cap * kh * 128)?;
        let mut scratch2 = DeviceBuffer::<f32>::zeroed(attention_128_workspace_len(32, qh, 8))?;
        let qa: Vec<u16> = (0..32 * qh * 128)
            .map(|i| f32_to_bf16((((i * 11 + 3) % 17) as f32 - 8.0) * 0.1))
            .collect();
        let ka: Vec<u16> = (0..32 * kh * 128)
            .map(|i| f32_to_bf16((((i * 7 + 5) % 19) as f32 - 9.0) * 0.1))
            .collect();
        let va: Vec<u16> = (0..32 * kh * 128)
            .map(|i| f32_to_bf16((((i * 13 + 1) % 15) as f32 - 7.0) * 0.1))
            .collect();
        let q_full = DeviceBuffer::from_host(&qa)?;
        let k_full = DeviceBuffer::from_host(&ka)?;
        let v_full = DeviceBuffer::from_host(&va)?;
        let pos_full = DeviceBuffer::from_host(&(0..32u32).collect::<Vec<_>>())?;
        let mut o_full = DeviceBuffer::<u16>::zeroed(32 * qh * 128)?;
        attention_128(
            &q_full,
            &k_full,
            &v_full,
            ck2.inout(),
            cv2.inout(),
            scratch2.output(),
            o_full.output(),
            &pos_full,
            32,
            qh,
            kh,
            8,
            cap,
            &stream,
        )?;
        let full_host = o_full.copy_to_host(&stream)?.to_vec();

        let mut ck3 = DeviceBuffer::<u16>::zeroed(cap * kh * 128)?;
        let mut cv3 = DeviceBuffer::<u16>::zeroed(cap * kh * 128)?;
        let q_c1 = DeviceBuffer::from_host(&qa[..16 * qh * 128])?;
        let k_c1 = DeviceBuffer::from_host(&ka[..16 * kh * 128])?;
        let v_c1 = DeviceBuffer::from_host(&va[..16 * kh * 128])?;
        let pos_c1 = DeviceBuffer::from_host(&(0..16u32).collect::<Vec<_>>())?;
        let mut o_c1 = DeviceBuffer::<u16>::zeroed(16 * qh * 128)?;
        attention_128(
            &q_c1,
            &k_c1,
            &v_c1,
            ck3.inout(),
            cv3.inout(),
            scratch2.output(),
            o_c1.output(),
            &pos_c1,
            16,
            qh,
            kh,
            8,
            cap,
            &stream,
        )?;
        let q_c2 = DeviceBuffer::from_host(&qa[16 * qh * 128..])?;
        let k_c2 = DeviceBuffer::from_host(&ka[16 * kh * 128..])?;
        let v_c2 = DeviceBuffer::from_host(&va[16 * kh * 128..])?;
        let pos_c2 = DeviceBuffer::from_host(&(16..32u32).collect::<Vec<_>>())?;
        let mut o_c2 = DeviceBuffer::<u16>::zeroed(16 * qh * 128)?;
        attention_128(
            &q_c2,
            &k_c2,
            &v_c2,
            ck3.inout(),
            cv3.inout(),
            scratch2.output(),
            o_c2.output(),
            &pos_c2,
            16,
            qh,
            kh,
            8,
            cap,
            &stream,
        )?;
        let mut split_host = o_c1.copy_to_host(&stream)?.to_vec();
        split_host.extend_from_slice(&o_c2.copy_to_host(&stream)?);
        let chunk_diff = full_host
            .iter()
            .zip(&split_host)
            .map(|(&a, &b)| (bf16_to_f32(a) - bf16_to_f32(b)).abs())
            .fold(0.0f32, f32::max);
        assert!(
            chunk_diff < 1e-2,
            "chunked FA2 16+16 vs 32 max_diff={chunk_diff}"
        );
        Ok(())
    }
}
