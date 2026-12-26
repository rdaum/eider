//! Nemotron 3.5 Decision (Ministral 3 bidirectional) CUDA kernels.
#![allow(clippy::too_many_arguments)]

use crate::cuda::check_cuda;
use crate::{CudaStream, DeviceBuffer, DeviceInOut, DeviceOutput, Error, Result};
use std::ffi::c_void;

unsafe extern "C" {
    fn infer_nemotron_decision_embedding_bf16(
        table: *const u16,
        ids: *const u32,
        out: *mut u16,
        vocab: u32,
        width: u32,
        rows: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_rmsnorm_bf16(
        x: *const u16,
        weight: *const u16,
        out_f32: *mut f32,
        out_bf16: *mut u16,
        rows: u32,
        width: u32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_gather_rmsnorm_bf16(
        x: *const u16,
        weight: *const u16,
        marks: *const u32,
        out_f32: *mut f32,
        count: u32,
        width: u32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_rope_qkv_f32_to_bf16(
        q_in: *const f32,
        k_in: *const f32,
        v_in: *const f32,
        q_out: *mut u16,
        k_out: *mut u16,
        v_out: *mut u16,
        inv_freq: *const f32,
        position_ids: *const u32,
        scale_position_ids: *const u32,
        attention_scaling: f32,
        llama4_beta: f32,
        orig_max_pos: f32,
        rows: u32,
        qheads: u32,
        kvheads: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_bf16_to_f32(
        src: *const u16,
        dst: *mut f32,
        count: usize,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_add_f32_to_bf16(
        hidden: *mut u16,
        branch: *const f32,
        count: usize,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_swiglu_f32(
        gate: *const f32,
        up: *const f32,
        out_f32: *mut f32,
        out_bf16: *mut u16,
        count: usize,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_varlen_attention(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        o: *mut u16,
        lse: *mut f32,
        cu_seqlens: *mut i32,
        batch: u32,
        total_tokens: u32,
        max_seqlen: u32,
        qheads: u32,
        kvheads: u32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_nemotron_decision_branch_attention(
        q: *const u16,
        k: *const u16,
        v: *const u16,
        ck: *mut u16,
        cv: *mut u16,
        scratch: *mut f32,
        out: *mut u16,
        destinations: *const u32,
        offsets: *mut i32,
        lengths: *mut i32,
        pages: *mut i32,
        prefix: u32,
        prefix_rows: u32,
        branches: u32,
        rows: u32,
        max_rows: u32,
        stride: u32,
        qheads: u32,
        kvheads: u32,
        stream: *mut c_void,
    ) -> i32;
}

fn invalid(detail: impl Into<String>) -> Error {
    Error::Format {
        label: "Nemotron Decision kernel",
        detail: detail.into(),
    }
}

/// Gathers BF16 token embeddings for `rows` token IDs.
pub fn embedding_bf16(
    table: &DeviceBuffer<u16>,
    ids: &DeviceBuffer<u32>,
    mut output: DeviceOutput<'_, u16>,
    vocab: usize,
    width: usize,
    rows: usize,
    stream: &CudaStream,
) -> Result<()> {
    let total = rows
        .checked_mul(width)
        .ok_or_else(|| invalid("embedding element count overflow"))?;
    if total == 0
        || vocab == 0
        || vocab > u32::MAX as usize
        || rows > u32::MAX as usize
        || width > u32::MAX as usize
        || table.len() != vocab.saturating_mul(width)
        || ids.len() < rows
        || output.len() < total
    {
        return Err(invalid("invalid embedding buffer dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_nemotron_decision_embedding_bf16",
            infer_nemotron_decision_embedding_bf16(
                table.as_const_ptr().cast(),
                ids.as_const_ptr().cast(),
                output.as_mut_ptr().cast(),
                vocab as u32,
                width as u32,
                rows as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Applies Ministral 3 RMSNorm to BF16 rows starting at `row_offset`.
///
/// Writes BF16-rounded values into `out_f32` (for FP8/NVFP4 quantization) and
/// optionally into `out_bf16` (for BF16 projections).
pub fn rmsnorm_bf16_offset(
    input: &DeviceBuffer<u16>,
    row_offset: usize,
    weight: &DeviceBuffer<u16>,
    mut out_f32: DeviceOutput<'_, f32>,
    mut out_bf16: Option<DeviceOutput<'_, u16>>,
    rows: usize,
    width: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let start = row_offset
        .checked_mul(width)
        .ok_or_else(|| invalid("rmsnorm offset overflow"))?;
    let count = rows
        .checked_mul(width)
        .ok_or_else(|| invalid("rmsnorm element count overflow"))?;
    if rows == 0
        || width == 0
        || rows > u32::MAX as usize
        || width > u32::MAX as usize
        || !eps.is_finite()
        || eps < 0.0
        || input.len() < start.saturating_add(count)
        || weight.len() != width
        || out_f32.len() < count
        || out_bf16.as_ref().is_some_and(|buf| buf.len() < count)
    {
        return Err(invalid("invalid rmsnorm buffer dimensions"));
    }
    let bf16_ptr = out_bf16
        .as_mut()
        .map_or(std::ptr::null_mut(), |buf| buf.as_mut_ptr().cast());
    unsafe {
        check_cuda(
            "infer_nemotron_decision_rmsnorm_bf16",
            infer_nemotron_decision_rmsnorm_bf16(
                input.as_const_ptr().cast::<u16>().add(start),
                weight.as_const_ptr().cast(),
                out_f32.as_mut_ptr().cast(),
                bf16_ptr,
                rows as u32,
                width as u32,
                eps,
                stream.as_raw(),
            ),
        )
    }
}

/// Gathers `count` readout rows (`marks[b] - 1`) and applies final RMSNorm.
pub fn gather_rmsnorm_bf16(
    input: &DeviceBuffer<u16>,
    weight: &DeviceBuffer<u16>,
    marks: &DeviceBuffer<u32>,
    mut out_f32: DeviceOutput<'_, f32>,
    count: usize,
    width: usize,
    eps: f32,
    stream: &CudaStream,
) -> Result<()> {
    let out_len = count
        .checked_mul(width)
        .ok_or_else(|| invalid("gather rmsnorm output overflow"))?;
    if count == 0
        || width == 0
        || count > u32::MAX as usize
        || width > u32::MAX as usize
        || !eps.is_finite()
        || eps < 0.0
        || weight.len() != width
        || marks.len() < count
        || out_f32.len() < out_len
    {
        return Err(invalid("invalid gather rmsnorm dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_nemotron_decision_gather_rmsnorm_bf16",
            infer_nemotron_decision_gather_rmsnorm_bf16(
                input.as_const_ptr().cast(),
                weight.as_const_ptr().cast(),
                marks.as_const_ptr().cast(),
                out_f32.as_mut_ptr().cast(),
                count as u32,
                width as u32,
                eps,
                stream.as_raw(),
            ),
        )
    }
}

/// Applies YaRN RoPE and Llama-4 Q scaling to a chunk of F32 Q/K/V rows and
/// writes BF16 outputs at `row_offset` in the full-sequence attention buffers.
pub fn rope_qkv_f32_to_bf16_offset(
    q_in: &DeviceBuffer<f32>,
    k_in: &DeviceBuffer<f32>,
    v_in: &DeviceBuffer<f32>,
    mut q_out: DeviceOutput<'_, u16>,
    mut k_out: DeviceOutput<'_, u16>,
    mut v_out: DeviceOutput<'_, u16>,
    row_offset: usize,
    inv_freq: &DeviceBuffer<f32>,
    position_ids: &DeviceBuffer<u32>,
    scale_position_ids: &DeviceBuffer<u32>,
    attention_scaling: f32,
    llama4_beta: f32,
    orig_max_pos: f32,
    rows: usize,
    qheads: usize,
    kvheads: usize,
    stream: &CudaStream,
) -> Result<()> {
    let q_width = qheads.saturating_mul(128);
    let k_width = kvheads.saturating_mul(128);
    let q_start = row_offset.saturating_mul(q_width);
    let k_start = row_offset.saturating_mul(k_width);
    let q_len = rows.saturating_mul(q_width);
    let k_len = rows.saturating_mul(k_width);
    if rows == 0
        || qheads == 0
        || kvheads == 0
        || inv_freq.len() != 64
        || q_in.len() < q_len
        || k_in.len() < k_len
        || v_in.len() < k_len
        || q_out.len() < q_start.saturating_add(q_len)
        || k_out.len() < k_start.saturating_add(k_len)
        || v_out.len() < k_start.saturating_add(k_len)
        || position_ids.len() < row_offset.saturating_add(rows)
        || scale_position_ids.len() < row_offset.saturating_add(rows)
    {
        return Err(invalid("invalid RoPE QKV buffer dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_nemotron_decision_rope_qkv_f32_to_bf16",
            infer_nemotron_decision_rope_qkv_f32_to_bf16(
                q_in.as_const_ptr().cast(),
                k_in.as_const_ptr().cast(),
                v_in.as_const_ptr().cast(),
                q_out.as_mut_ptr().cast::<u16>().add(q_start),
                k_out.as_mut_ptr().cast::<u16>().add(k_start),
                v_out.as_mut_ptr().cast::<u16>().add(k_start),
                inv_freq.as_const_ptr().cast(),
                position_ids.as_const_ptr().cast::<u32>().add(row_offset),
                scale_position_ids
                    .as_const_ptr()
                    .cast::<u32>()
                    .add(row_offset),
                attention_scaling,
                llama4_beta,
                orig_max_pos,
                rows as u32,
                qheads as u32,
                kvheads as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Converts a contiguous slice of BF16 values starting at `elem_offset` to F32.
pub fn bf16_to_f32_offset(
    src: &DeviceBuffer<u16>,
    elem_offset: usize,
    mut dst: DeviceOutput<'_, f32>,
    count: usize,
    stream: &CudaStream,
) -> Result<()> {
    if count == 0 || src.len() < elem_offset.saturating_add(count) || dst.len() < count {
        return Err(invalid("invalid bf16_to_f32 dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_nemotron_decision_bf16_to_f32",
            infer_nemotron_decision_bf16_to_f32(
                src.as_const_ptr().cast::<u16>().add(elem_offset),
                dst.as_mut_ptr().cast(),
                count,
                stream.as_raw(),
            ),
        )
    }
}

/// Adds BF16-rounded F32 branch output into BF16 hidden state at `elem_offset`.
pub fn add_f32_to_bf16_offset(
    mut hidden: DeviceInOut<'_, u16>,
    elem_offset: usize,
    branch: &DeviceBuffer<f32>,
    count: usize,
    stream: &CudaStream,
) -> Result<()> {
    if count == 0 || hidden.len() < elem_offset.saturating_add(count) || branch.len() < count {
        return Err(invalid("invalid residual add dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_nemotron_decision_add_f32_to_bf16",
            infer_nemotron_decision_add_f32_to_bf16(
                hidden.as_mut_ptr().cast::<u16>().add(elem_offset),
                branch.as_const_ptr().cast(),
                count,
                stream.as_raw(),
            ),
        )
    }
}

/// Computes BF16-boundary SwiGLU (`silu(gate) * up`) into F32 and optional BF16.
pub fn swiglu_f32(
    gate: &DeviceBuffer<f32>,
    up: &DeviceBuffer<f32>,
    mut out_f32: DeviceOutput<'_, f32>,
    mut out_bf16: Option<DeviceOutput<'_, u16>>,
    count: usize,
    stream: &CudaStream,
) -> Result<()> {
    if count == 0
        || gate.len() < count
        || up.len() < count
        || out_f32.len() < count
        || out_bf16.as_ref().is_some_and(|buf| buf.len() < count)
    {
        return Err(invalid("invalid SwiGLU dimensions"));
    }
    let bf16_ptr = out_bf16
        .as_mut()
        .map_or(std::ptr::null_mut(), |buf| buf.as_mut_ptr().cast());
    unsafe {
        check_cuda(
            "infer_nemotron_decision_swiglu_f32",
            infer_nemotron_decision_swiglu_f32(
                gate.as_const_ptr().cast(),
                up.as_const_ptr().cast(),
                out_f32.as_mut_ptr().cast(),
                bf16_ptr,
                count,
                stream.as_raw(),
            ),
        )
    }
}

/// Non-causal bidirectional varlen attention (`head_dim = 128`, BF16).
pub fn varlen_bidirectional_attention(
    q: &DeviceBuffer<u16>,
    k: &DeviceBuffer<u16>,
    v: &DeviceBuffer<u16>,
    mut o: DeviceOutput<'_, u16>,
    mut lse: DeviceOutput<'_, f32>,
    cu_seqlens: &mut DeviceBuffer<i32>,
    batch: usize,
    total_tokens: usize,
    max_seqlen: usize,
    qheads: usize,
    kvheads: usize,
    stream: &CudaStream,
) -> Result<()> {
    let qn = total_tokens.saturating_mul(qheads).saturating_mul(128);
    let kn = total_tokens.saturating_mul(kvheads).saturating_mul(128);
    if batch == 0
        || total_tokens == 0
        || max_seqlen == 0
        || qheads == 0
        || kvheads == 0
        || !qheads.is_multiple_of(kvheads)
        || cu_seqlens.len() < batch + 1
        || q.len() < qn
        || k.len() < kn
        || v.len() < kn
        || o.len() < qn
        || lse.len() < total_tokens.saturating_mul(qheads)
    {
        return Err(invalid("invalid varlen bidirectional attention dimensions"));
    }
    unsafe {
        check_cuda(
            "infer_nemotron_decision_varlen_attention",
            infer_nemotron_decision_varlen_attention(
                q.as_const_ptr().cast(),
                k.as_const_ptr().cast(),
                v.as_const_ptr().cast(),
                o.as_mut_ptr().cast(),
                lse.as_mut_ptr().cast(),
                cu_seqlens.as_mut_ptr().cast(),
                batch as u32,
                total_tokens as u32,
                max_seqlen as u32,
                qheads as u32,
                kvheads as u32,
                stream.as_raw(),
            ),
        )
    }
}

/// Paged non-causal shared-state attention plan for `state_sees_no_questions`.
///
/// The shared state attends bidirectionally to itself (`0..prefix`), and each
/// question suffix attends bidirectionally to `[0..prefix]` and itself.
pub struct NemotronDecisionBranchPlan {
    prefix: usize,
    prefix_rows: usize,
    rows: usize,
    max_rows: usize,
    capacity: usize,
    stride: usize,
    positions: DeviceBuffer<u32>,
    scale_positions: DeviceBuffer<u32>,
    destinations: DeviceBuffer<u32>,
    offsets: DeviceBuffer<i32>,
    lengths: DeviceBuffer<i32>,
    pages: DeviceBuffer<i32>,
}

impl NemotronDecisionBranchPlan {
    /// Builds page-table and position metadata for a packed shared-state wave.
    ///
    /// When `include_prefix` is true, the shared state (`0..prefix`) is segment 0
    /// and is evaluated alongside the question suffixes. When false, the state's
    /// KV cache pages `0..prefix.div_ceil(64)` are assumed already populated.
    pub fn new(prefix: usize, lengths: &[usize], include_prefix: bool) -> Result<Self> {
        let prefix_rows = if include_prefix { prefix } else { 0 };
        let rows = lengths
            .iter()
            .try_fold(prefix_rows, |acc, &n| acc.checked_add(n))
            .ok_or_else(|| invalid("branch row count overflow"))?;
        if prefix == 0
            || prefix > 1_048_576
            || rows == 0
            || lengths.is_empty()
            || lengths.contains(&0)
        {
            return Err(invalid("invalid shared-state branch dimensions"));
        }
        let max_suffix = *lengths.iter().max().unwrap();
        let max_rows = max_suffix.max(prefix_rows);
        let stride = (prefix + max_suffix).div_ceil(64);
        let prefix_segments = usize::from(include_prefix);
        let mut pages = vec![0i32; stride * (lengths.len() + prefix_segments)];
        let mut positions = Vec::with_capacity(rows);
        let mut scale_positions = Vec::with_capacity(rows);
        let mut destinations = Vec::with_capacity(rows);
        let mut offsets = Vec::with_capacity(lengths.len() + prefix_segments + 1);
        offsets.push(0i32);
        let mut used = Vec::with_capacity(lengths.len() + prefix_segments);

        if include_prefix {
            for (page, entry) in pages[..prefix.div_ceil(64)].iter_mut().enumerate() {
                *entry = page as i32;
            }
            for pos in 0..prefix {
                positions.push(pos as u32);
                scale_positions.push(pos as u32);
                destinations.push(pos as u32);
            }
            offsets.push(prefix as i32);
            used.push(prefix as i32);
        }

        let mut next_page = prefix.div_ceil(64);
        for (branch, &len) in lengths.iter().enumerate() {
            let table = &mut pages
                [(branch + prefix_segments) * stride..(branch + prefix_segments + 1) * stride];
            for (page, entry) in table[..prefix / 64].iter_mut().enumerate() {
                *entry = page as i32;
            }
            let count = (prefix % 64 + len).div_ceil(64);
            for page in 0..count {
                table[prefix / 64 + page] = (next_page + page) as i32;
            }
            for row in 0..len {
                let pos = prefix + row;
                positions.push(pos as u32);
                // Logical position within the branch matches state_sees_no_questions
                // prefix+question length (also independent of wave ordering).
                scale_positions.push(pos as u32);
                destinations.push((next_page * 64 + prefix % 64 + row) as u32);
            }
            offsets.push(positions.len() as i32);
            used.push((prefix + len) as i32);
            next_page += count;
        }

        Ok(Self {
            prefix,
            prefix_rows,
            rows,
            max_rows,
            capacity: next_page * 64,
            stride,
            positions: DeviceBuffer::from_host(&positions)?,
            scale_positions: DeviceBuffer::from_host(&scale_positions)?,
            destinations: DeviceBuffer::from_host(&destinations)?,
            offsets: DeviceBuffer::from_host(&offsets)?,
            lengths: DeviceBuffer::from_host(&used)?,
            pages: DeviceBuffer::from_host(&pages)?,
        })
    }

    /// Total packed query rows in this wave.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Minimum KV cache row capacity required for this wave.
    pub fn cache_capacity(&self) -> usize {
        self.capacity
    }

    /// RoPE position IDs for each packed row.
    pub fn positions(&self) -> &DeviceBuffer<u32> {
        &self.positions
    }

    /// Llama-4 attention-scaling positions for each packed row.
    pub fn scale_positions(&self) -> &DeviceBuffer<u32> {
        &self.scale_positions
    }

    /// Scatters K/V into paged storage, clones partial prefix page, and runs
    /// non-causal paged bidirectional attention.
    pub fn attention(
        &mut self,
        q: &DeviceBuffer<u16>,
        k: &DeviceBuffer<u16>,
        v: &DeviceBuffer<u16>,
        mut cache_key: DeviceOutput<'_, u16>,
        mut cache_value: DeviceOutput<'_, u16>,
        mut scratch: DeviceOutput<'_, f32>,
        mut output: DeviceOutput<'_, u16>,
        qheads: usize,
        kvheads: usize,
        stream: &CudaStream,
    ) -> Result<()> {
        let qn = self.rows.saturating_mul(qheads).saturating_mul(128);
        let kn = self.rows.saturating_mul(kvheads).saturating_mul(128);
        let cn = self.capacity.saturating_mul(kvheads).saturating_mul(128);
        if qheads == 0
            || kvheads == 0
            || !qheads.is_multiple_of(kvheads)
            || q.len() < qn
            || k.len() < kn
            || v.len() < kn
            || output.len() < qn
            || cache_key.len() < cn
            || cache_value.len() < cn
            || scratch.len() < self.rows.saturating_mul(qheads)
        {
            return Err(invalid("invalid shared-state branch attention buffers"));
        }
        unsafe {
            check_cuda(
                "infer_nemotron_decision_branch_attention",
                infer_nemotron_decision_branch_attention(
                    q.as_const_ptr().cast(),
                    k.as_const_ptr().cast(),
                    v.as_const_ptr().cast(),
                    cache_key.as_mut_ptr().cast(),
                    cache_value.as_mut_ptr().cast(),
                    scratch.as_mut_ptr().cast(),
                    output.as_mut_ptr().cast(),
                    self.destinations.as_const_ptr().cast(),
                    self.offsets.as_mut_ptr().cast(),
                    self.lengths.as_mut_ptr().cast(),
                    self.pages.as_mut_ptr().cast(),
                    self.prefix as u32,
                    self.prefix_rows as u32,
                    self.lengths.len() as u32,
                    self.rows as u32,
                    self.max_rows as u32,
                    self.stride as u32,
                    qheads as u32,
                    kvheads as u32,
                    stream.as_raw(),
                ),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{bf16_to_f32, f32_to_bf16};
    use serial_test::serial;

    fn bf(x: f32) -> f32 {
        bf16_to_f32(f32_to_bf16(x))
    }

    fn cpu_bidir_attention(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_rows: usize,
        k_rows: usize,
        qheads: usize,
        kvheads: usize,
    ) -> Vec<f32> {
        let scale = (128.0_f32).sqrt().recip();
        let ratio = qheads / kvheads;
        let mut out = vec![0.0_f32; q_rows * qheads * 128];
        for r in 0..q_rows {
            for qh in 0..qheads {
                let kh = qh / ratio;
                let qb = (r * qheads + qh) * 128;
                let mut scores = vec![0.0_f32; k_rows];
                let mut max_s = f32::NEG_INFINITY;
                for (kr, score) in scores.iter_mut().enumerate() {
                    let kb = (kr * kvheads + kh) * 128;
                    let mut dot = 0.0_f32;
                    for d in 0..128 {
                        dot += q[qb + d] * k[kb + d];
                    }
                    let s = dot * scale;
                    *score = s;
                    max_s = max_s.max(s);
                }
                let mut den = 0.0_f32;
                for s in &mut scores {
                    *s = (*s - max_s).exp();
                    den += *s;
                }
                for d in 0..128 {
                    let mut acc = 0.0_f32;
                    for (kr, &score) in scores.iter().enumerate() {
                        let kb = (kr * kvheads + kh) * 128;
                        acc += (score / den) * v[kb + d];
                    }
                    out[qb + d] = acc;
                }
            }
        }
        out
    }

    #[test]
    #[serial]
    fn varlen_and_paged_bidirectional_attention_match_cpu_reference() -> Result<()> {
        let stream = CudaStream::new_non_blocking()?;
        let qheads = 8;
        let kvheads = 2;
        // Exercise unaligned prefix (70 = 1 full page + 6 tail tokens) and two branches.
        let prefix = 70;
        let q1 = 19;
        let q2 = 31;
        let total = prefix + q1 + q2;

        let make_vec = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| bf((((i * 37 + seed * 13) % 97) as f32 - 48.0) / 64.0))
                .collect()
        };
        let q_host = make_vec(total * qheads * 128, 1);
        let k_host = make_vec(total * kvheads * 128, 2);
        let v_host = make_vec(total * kvheads * 128, 3);
        let to_bf16 = |s: &[f32]| s.iter().map(|&x| f32_to_bf16(x)).collect::<Vec<_>>();

        let q_dev = DeviceBuffer::from_host(&to_bf16(&q_host))?;
        let k_dev = DeviceBuffer::from_host(&to_bf16(&k_host))?;
        let v_dev = DeviceBuffer::from_host(&to_bf16(&v_host))?;
        let mut o_dev = DeviceBuffer::zeroed(total * qheads * 128)?;
        let mut lse_dev = DeviceBuffer::zeroed(total * qheads)?;

        // 1. Paged shared-state bidirectional attention (state_sees_no_questions).
        let mut plan = NemotronDecisionBranchPlan::new(prefix, &[q1, q2], true)?;
        let mut ck = DeviceBuffer::zeroed(plan.cache_capacity() * kvheads * 128)?;
        let mut cv = DeviceBuffer::zeroed(plan.cache_capacity() * kvheads * 128)?;
        plan.attention(
            &q_dev,
            &k_dev,
            &v_dev,
            ck.output(),
            cv.output(),
            lse_dev.output(),
            o_dev.output(),
            qheads,
            kvheads,
            &stream,
        )?;
        let actual = o_dev.copy_to_host(&stream)?;

        // Expected: state sees state; branch 1 sees [state, q1]; branch 2 sees [state, q2].
        let exp_state = cpu_bidir_attention(
            &q_host[..prefix * qheads * 128],
            &k_host[..prefix * kvheads * 128],
            &v_host[..prefix * kvheads * 128],
            prefix,
            prefix,
            qheads,
            kvheads,
        );
        let b1_k = &k_host[..(prefix + q1) * kvheads * 128];
        let b1_v = &v_host[..(prefix + q1) * kvheads * 128];
        let exp_b1 = cpu_bidir_attention(
            &q_host[prefix * qheads * 128..(prefix + q1) * qheads * 128],
            b1_k,
            b1_v,
            q1,
            prefix + q1,
            qheads,
            kvheads,
        );
        let mut b2_k = k_host[..prefix * kvheads * 128].to_vec();
        b2_k.extend_from_slice(&k_host[(prefix + q1) * kvheads * 128..]);
        let mut b2_v = v_host[..prefix * kvheads * 128].to_vec();
        b2_v.extend_from_slice(&v_host[(prefix + q1) * kvheads * 128..]);
        let exp_b2 = cpu_bidir_attention(
            &q_host[(prefix + q1) * qheads * 128..],
            &b2_k,
            &b2_v,
            q2,
            prefix + q2,
            qheads,
            kvheads,
        );
        let mut expected = exp_state;
        expected.extend_from_slice(&exp_b1);
        expected.extend_from_slice(&exp_b2);
        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            let diff = (bf16_to_f32(got) - want).abs();
            assert!(
                diff < 0.01,
                "paged idx={i}: got={} want={want}",
                bf16_to_f32(got)
            );
        }

        // 2. Varlen independent bidirectional sequences (state_sees_own_question).
        let mut cu =
            DeviceBuffer::from_host(&[0i32, prefix as i32, (prefix + q1) as i32, total as i32])?;
        varlen_bidirectional_attention(
            &q_dev,
            &k_dev,
            &v_dev,
            o_dev.output(),
            lse_dev.output(),
            &mut cu,
            3,
            total,
            prefix,
            qheads,
            kvheads,
            &stream,
        )?;
        let varlen_actual = o_dev.copy_to_host(&stream)?;
        let mut varlen_expected = cpu_bidir_attention(
            &q_host[..prefix * qheads * 128],
            &k_host[..prefix * kvheads * 128],
            &v_host[..prefix * kvheads * 128],
            prefix,
            prefix,
            qheads,
            kvheads,
        );
        varlen_expected.extend_from_slice(&cpu_bidir_attention(
            &q_host[prefix * qheads * 128..(prefix + q1) * qheads * 128],
            &k_host[prefix * kvheads * 128..(prefix + q1) * kvheads * 128],
            &v_host[prefix * kvheads * 128..(prefix + q1) * kvheads * 128],
            q1,
            q1,
            qheads,
            kvheads,
        ));
        varlen_expected.extend_from_slice(&cpu_bidir_attention(
            &q_host[(prefix + q1) * qheads * 128..],
            &k_host[(prefix + q1) * kvheads * 128..],
            &v_host[(prefix + q1) * kvheads * 128..],
            q2,
            q2,
            qheads,
            kvheads,
        ));
        for (i, (&got, &want)) in varlen_actual.iter().zip(&varlen_expected).enumerate() {
            let diff = (bf16_to_f32(got) - want).abs();
            assert!(
                diff < 0.01,
                "varlen idx={i}: got={} want={want}",
                bf16_to_f32(got)
            );
        }
        Ok(())
    }
}
