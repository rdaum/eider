// Nemotron 3.5 Decision (Ministral 3 bidirectional) CUDA elementwise and
// attention support kernels. BF16 activations with F32 reductions.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#if EIDER_FLASH_ATTENTION
extern "C" int infer_nemotron_decision_flash_varlen(
    void* query,
    void* key,
    void* value,
    void* output,
    float* lse,
    int* cu_seqlens,
    int batch,
    int total_tokens,
    int max_seqlen,
    int qheads,
    int kvheads,
    cudaStream_t stream);
extern "C" int infer_nemotron_decision_flash_paged(
    void* query,
    void* key,
    void* value,
    void* output,
    float* lse,
    int* offsets,
    int* lengths,
    int* pages,
    int branches,
    int rows,
    int max_rows,
    int page_stride,
    int qheads,
    int kvheads,
    cudaStream_t stream);
#endif

namespace {

__device__ __forceinline__ float bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) {
        x += __shfl_down_sync(0xffffffff, x, d);
    }
    return __shfl_sync(0xffffffff, x, 0);
}

__device__ __forceinline__ float block_sum(float x) {
    __shared__ float s[8];
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) {
        s[threadIdx.x >> 5] = x;
    }
    __syncthreads();
    x = warp_sum(threadIdx.x < 8 ? s[threadIdx.x] : 0.f);
    if (threadIdx.x == 0) {
        s[0] = x;
    }
    __syncthreads();
    const float result = s[0];
    __syncthreads();
    return result;
}

__global__ void embedding_bf16_kernel(
    const __nv_bfloat16* table,
    const uint32_t* ids,
    __nv_bfloat16* out,
    uint32_t vocab,
    uint32_t width,
    size_t total) {
    const size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const size_t row = idx / width;
    const size_t col = idx % width;
    const uint32_t id = ids[row];
    out[idx] = id < vocab ? table[size_t(id) * width + col] : __float2bfloat16_rn(0.f);
}

__global__ void rmsnorm_bf16_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    float* out_f32,
    __nv_bfloat16* out_bf16,
    uint32_t width,
    float eps) {
    const size_t base = size_t(blockIdx.x) * width;
    float sum_sq = 0.f;
    for (uint32_t j = threadIdx.x; j < width; j += 256) {
        const float v = __bfloat162float(x[base + j]);
        sum_sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sum_sq) / float(width) + eps);
    for (uint32_t j = threadIdx.x; j < width; j += 256) {
        const float v = __bfloat162float(x[base + j]);
        const float w = __bfloat162float(weight[j]);
        const float y = bf(bf(v * inv) * w);
        out_f32[base + j] = y;
        if (out_bf16 != nullptr) {
            out_bf16[base + j] = __float2bfloat16_rn(y);
        }
    }
}

__global__ void gather_rmsnorm_bf16_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const uint32_t* marks,
    float* out_f32,
    uint32_t width,
    float eps) {
    const uint32_t row = marks[blockIdx.x] - 1;
    const size_t src = size_t(row) * width;
    const size_t dst = size_t(blockIdx.x) * width;
    float sum_sq = 0.f;
    for (uint32_t j = threadIdx.x; j < width; j += 256) {
        const float v = __bfloat162float(x[src + j]);
        sum_sq += v * v;
    }
    const float inv = rsqrtf(block_sum(sum_sq) / float(width) + eps);
    for (uint32_t j = threadIdx.x; j < width; j += 256) {
        const float v = __bfloat162float(x[src + j]);
        const float w = __bfloat162float(weight[j]);
        out_f32[dst + j] = bf(bf(v * inv) * w);
    }
}

// Applies YaRN half-split RoPE to Q and K (head_dim=128), multiplies Q by the
// Ministral 3 / Llama 4 attention temperature scale, and rounds Q/K/V to BF16.
__global__ void rope_qkv_f32_to_bf16_kernel(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    const float* inv_freq,
    const uint32_t* position_ids,
    const uint32_t* scale_position_ids,
    float attention_scaling,
    float llama4_beta,
    float orig_max_pos,
    uint32_t qheads,
    uint32_t kvheads) {
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t d = threadIdx.x;  // 0..63
    const float pos = float(position_ids[row]);
    const float angle = pos * inv_freq[d];
    float s_f32, c_f32;
    sincosf(angle, &s_f32, &c_f32);
    const float cs = bf(c_f32 * attention_scaling);
    const float sn = bf(s_f32 * attention_scaling);

    if (head < qheads) {
        const size_t base = (size_t(row) * qheads + head) * 128;
        const float x0 = bf(q_in[base + d]);
        const float x1 = bf(q_in[base + d + 64]);
        float r0 = bf(bf(x0 * cs) + bf((-x1) * sn));
        float r1 = bf(bf(x1 * cs) + bf(x0 * sn));
        if (llama4_beta != 0.f && orig_max_pos > 0.f) {
            const float sp = float(scale_position_ids[row]);
            const float l4 = bf(1.f + llama4_beta * logf(1.f + floorf(sp / orig_max_pos)));
            r0 = bf(r0 * l4);
            r1 = bf(r1 * l4);
        }
        q_out[base + d] = __float2bfloat16_rn(r0);
        q_out[base + d + 64] = __float2bfloat16_rn(r1);
    } else {
        const uint32_t kh = head - qheads;
        const size_t base = (size_t(row) * kvheads + kh) * 128;
        const float x0 = bf(k_in[base + d]);
        const float x1 = bf(k_in[base + d + 64]);
        const float r0 = bf(bf(x0 * cs) + bf((-x1) * sn));
        const float r1 = bf(bf(x1 * cs) + bf(x0 * sn));
        k_out[base + d] = __float2bfloat16_rn(r0);
        k_out[base + d + 64] = __float2bfloat16_rn(r1);
        v_out[base + d] = __float2bfloat16_rn(v_in[base + d]);
        v_out[base + d + 64] = __float2bfloat16_rn(v_in[base + d + 64]);
    }
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* src, float* dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void add_f32_to_bf16_kernel(__nv_bfloat16* hidden, const float* branch, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        hidden[i] = __float2bfloat16_rn(__bfloat162float(hidden[i]) + bf(branch[i]));
    }
}

__global__ void swiglu_f32_kernel(
    const float* gate,
    const float* up,
    float* out_f32,
    __nv_bfloat16* out_bf16,
    size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        const float g = bf(gate[i]);
        const float u = bf(up[i]);
        const float act = bf(g / (1.f + expf(-g)));
        const float y = bf(act * u);
        out_f32[i] = y;
        if (out_bf16 != nullptr) {
            out_bf16[i] = __float2bfloat16_rn(y);
        }
    }
}

__global__ void branch_tail_kernel(
    __nv_bfloat16* ck,
    __nv_bfloat16* cv,
    const int* pages,
    uint32_t prefix,
    uint32_t stride,
    uint32_t width) {
    const uint32_t i = blockIdx.x * 256 + threadIdx.x;
    const uint32_t tail = prefix % 64;
    if (i >= tail * width) {
        return;
    }
    const size_t src = size_t(prefix - tail) * width + i;
    const size_t dst = size_t(pages[blockIdx.y * stride + prefix / 64]) * 64 * width + i;
    ck[dst] = ck[src];
    cv[dst] = cv[src];
}

__global__ void branch_append_kernel(
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* ck,
    __nv_bfloat16* cv,
    const uint32_t* destinations,
    size_t n,
    uint32_t width) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        const size_t dst = size_t(destinations[i / width]) * width + (i % width);
        ck[dst] = k[i];
        cv[dst] = v[i];
    }
}

#if !EIDER_FLASH_ATTENTION
// Portable non-causal fallback when CUTLASS / FlashAttention-2 is absent.
__global__ void varlen_bidir_fallback_kernel(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    const int* cu_seqlens,
    uint32_t qheads,
    uint32_t kvheads) {
    const uint32_t seq = blockIdx.y;
    const uint32_t qh = blockIdx.z;
    const uint32_t start = uint32_t(cu_seqlens[seq]);
    const uint32_t end = uint32_t(cu_seqlens[seq + 1]);
    const uint32_t q_row = start + blockIdx.x;
    if (q_row >= end) {
        return;
    }
    const uint32_t kh = qh / (qheads / kvheads);
    const uint32_t d = threadIdx.x;  // 0..127
    const float qv = __bfloat162float(q[(size_t(q_row) * qheads + qh) * 128 + d]);
    const float scale = 0.08838834764831845f;
    float mx = -INFINITY;
    float denom = 0.f;
    float acc = 0.f;
    for (uint32_t kv_row = start; kv_row < end; ++kv_row) {
        const size_t kb = (size_t(kv_row) * kvheads + kh) * 128;
        float dot = qv * __bfloat162float(k[kb + d]);
        dot = block_sum(dot) * scale;
        const float new_mx = fmaxf(mx, dot);
        const float alpha = expf(mx - new_mx);
        const float w = expf(dot - new_mx);
        denom = denom * alpha + w;
        acc = acc * alpha + w * __bfloat162float(v[kb + d]);
        mx = new_mx;
    }
    o[(size_t(q_row) * qheads + qh) * 128 + d] = __float2bfloat16_rn(acc / denom);
}

__global__ void paged_bidir_fallback_kernel(
    const __nv_bfloat16* q,
    const __nv_bfloat16* ck,
    const __nv_bfloat16* cv,
    __nv_bfloat16* o,
    const int* offsets,
    const int* lengths,
    const int* pages,
    uint32_t stride,
    uint32_t qheads,
    uint32_t kvheads) {
    const uint32_t b = blockIdx.y;
    const uint32_t qh = blockIdx.z;
    const uint32_t q_start = uint32_t(offsets[b]);
    const uint32_t q_end = uint32_t(offsets[b + 1]);
    const uint32_t q_row = q_start + blockIdx.x;
    if (q_row >= q_end) {
        return;
    }
    const uint32_t k_len = uint32_t(lengths[b]);
    const uint32_t kh = qh / (qheads / kvheads);
    const uint32_t d = threadIdx.x;  // 0..127
    const float qv = __bfloat162float(q[(size_t(q_row) * qheads + qh) * 128 + d]);
    const float scale = 0.08838834764831845f;
    float mx = -INFINITY;
    float denom = 0.f;
    float acc = 0.f;
    for (uint32_t pos = 0; pos < k_len; ++pos) {
        const uint32_t phys = uint32_t(pages[b * stride + pos / 64]) * 64 + (pos % 64);
        const size_t kb = (size_t(phys) * kvheads + kh) * 128;
        float dot = qv * __bfloat162float(ck[kb + d]);
        dot = block_sum(dot) * scale;
        const float new_mx = fmaxf(mx, dot);
        const float alpha = expf(mx - new_mx);
        const float w = expf(dot - new_mx);
        denom = denom * alpha + w;
        acc = acc * alpha + w * __bfloat162float(cv[kb + d]);
        mx = new_mx;
    }
    o[(size_t(q_row) * qheads + qh) * 128 + d] = __float2bfloat16_rn(acc / denom);
}
#endif

}  // namespace

extern "C" int infer_nemotron_decision_embedding_bf16(
    const __nv_bfloat16* table,
    const uint32_t* ids,
    __nv_bfloat16* out,
    uint32_t vocab,
    uint32_t width,
    uint32_t rows,
    cudaStream_t stream) {
    const size_t total = size_t(rows) * width;
    embedding_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        table, ids, out, vocab, width, total);
    return cudaGetLastError();
}

extern "C" int infer_nemotron_decision_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    float* out_f32,
    __nv_bfloat16* out_bf16,
    uint32_t rows,
    uint32_t width,
    float eps,
    cudaStream_t stream) {
    rmsnorm_bf16_kernel<<<rows, 256, 0, stream>>>(x, weight, out_f32, out_bf16, width, eps);
    return cudaGetLastError();
}

extern "C" int infer_nemotron_decision_gather_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    const uint32_t* marks,
    float* out_f32,
    uint32_t count,
    uint32_t width,
    float eps,
    cudaStream_t stream) {
    gather_rmsnorm_bf16_kernel<<<count, 256, 0, stream>>>(x, weight, marks, out_f32, width, eps);
    return cudaGetLastError();
}

extern "C" int infer_nemotron_decision_rope_qkv_f32_to_bf16(
    const float* q_in,
    const float* k_in,
    const float* v_in,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    const float* inv_freq,
    const uint32_t* position_ids,
    const uint32_t* scale_position_ids,
    float attention_scaling,
    float llama4_beta,
    float orig_max_pos,
    uint32_t rows,
    uint32_t qheads,
    uint32_t kvheads,
    cudaStream_t stream) {
    rope_qkv_f32_to_bf16_kernel<<<dim3(rows, qheads + kvheads), 64, 0, stream>>>(
        q_in,
        k_in,
        v_in,
        q_out,
        k_out,
        v_out,
        inv_freq,
        position_ids,
        scale_position_ids,
        attention_scaling,
        llama4_beta,
        orig_max_pos,
        qheads,
        kvheads);
    return cudaGetLastError();
}

extern "C" int infer_nemotron_decision_bf16_to_f32(
    const __nv_bfloat16* src,
    float* dst,
    size_t count,
    cudaStream_t stream) {
    bf16_to_f32_kernel<<<(count + 255) / 256, 256, 0, stream>>>(src, dst, count);
    return cudaGetLastError();
}

extern "C" int infer_nemotron_decision_add_f32_to_bf16(
    __nv_bfloat16* hidden,
    const float* branch,
    size_t count,
    cudaStream_t stream) {
    add_f32_to_bf16_kernel<<<(count + 255) / 256, 256, 0, stream>>>(hidden, branch, count);
    return cudaGetLastError();
}

extern "C" int infer_nemotron_decision_swiglu_f32(
    const float* gate,
    const float* up,
    float* out_f32,
    __nv_bfloat16* out_bf16,
    size_t count,
    cudaStream_t stream) {
    swiglu_f32_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
        gate, up, out_f32, out_bf16, count);
    return cudaGetLastError();
}

extern "C" int infer_nemotron_decision_varlen_attention(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* o,
    float* lse,
    int* cu_seqlens,
    uint32_t batch,
    uint32_t total_tokens,
    uint32_t max_seqlen,
    uint32_t qheads,
    uint32_t kvheads,
    cudaStream_t stream) {
#if EIDER_FLASH_ATTENTION
    return infer_nemotron_decision_flash_varlen(
        const_cast<__nv_bfloat16*>(q),
        const_cast<__nv_bfloat16*>(k),
        const_cast<__nv_bfloat16*>(v),
        o,
        lse,
        cu_seqlens,
        int(batch),
        int(total_tokens),
        int(max_seqlen),
        int(qheads),
        int(kvheads),
        stream);
#else
    (void)lse;
    (void)total_tokens;
    varlen_bidir_fallback_kernel<<<dim3(max_seqlen, batch, qheads), 128, 0, stream>>>(
        q, k, v, o, cu_seqlens, qheads, kvheads);
    return cudaGetLastError();
#endif
}

extern "C" int infer_nemotron_decision_branch_attention(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* ck,
    __nv_bfloat16* cv,
    float* scratch,
    __nv_bfloat16* out,
    const uint32_t* destinations,
    int* offsets,
    int* lengths,
    int* pages,
    uint32_t prefix,
    uint32_t prefix_rows,
    uint32_t branches,
    uint32_t rows,
    uint32_t max_rows,
    uint32_t stride,
    uint32_t qheads,
    uint32_t kvheads,
    cudaStream_t stream) {
    const uint32_t width = kvheads * 128;
    const size_t total = size_t(rows) * width;
    branch_append_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        k, v, ck, cv, destinations, total, width);
    const uint32_t first_suffix = prefix_rows ? 1 : 0;
    if ((prefix % 64) != 0 && branches > first_suffix) {
        const uint32_t tail_elems = (prefix % 64) * width;
        branch_tail_kernel<<<dim3((tail_elems + 255) / 256, branches - first_suffix), 256, 0, stream>>>(
            ck, cv, pages + first_suffix * stride, prefix, stride, width);
    }
#if EIDER_FLASH_ATTENTION
    return infer_nemotron_decision_flash_paged(
        const_cast<__nv_bfloat16*>(q),
        ck,
        cv,
        out,
        scratch,
        offsets,
        lengths,
        pages,
        int(branches),
        int(rows),
        int(max_rows),
        int(stride),
        int(qheads),
        int(kvheads),
        stream);
#else
    (void)scratch;
    paged_bidir_fallback_kernel<<<dim3(max_rows, branches, qheads), 128, 0, stream>>>(
        q, ck, cv, out, offsets, lengths, pages, stride, qheads, kvheads);
    return cudaGetLastError();
#endif
}
