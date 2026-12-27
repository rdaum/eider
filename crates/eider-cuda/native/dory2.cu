// Dory 2.0 hybrid Gated DeltaProduct + NoPE attention + mixed NVFP4/MXFP8/BF16 W*A16 kernels.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#if EIDER_FLASH_ATTENTION
extern "C" int infer_dory2_flash_attention(
    void* query, void* key, void* value, void* output, float* lse, int* key_length,
    int rows, int capacity, int qheads, int kvheads, cudaStream_t stream);
extern "C" int infer_dory2_flash_decode(
    void* query, void* key, void* value, void* output, float* scratch, int* key_length,
    int capacity, int qheads, int kvheads, int splits, cudaStream_t stream);
extern "C" int infer_dory2_flash_verify(
    void* query, void* key, void* value, void* output, float* scratch, int* key_length,
    int rows, int capacity, int qheads, int kvheads, int splits, cudaStream_t stream);
#endif

namespace {

__device__ __forceinline__ float f(const __nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 bf(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi) {
    return uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(lo))) |
           (uint32_t(__bfloat16_as_ushort(__float2bfloat16_rn(hi))) << 16);
}

__device__ __forceinline__ float e4m3(uint8_t code) {
    const uint32_t sign = uint32_t(code & 0x80u) << 24;
    const uint32_t exp = (code >> 3) & 0x0fu;
    const uint32_t mant = code & 7u;
    if (exp == 0) {
        const float val = float(mant) * 0x1p-9f;
        return sign ? -val : val;
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ float e8m0(uint8_t code) {
    return code ? __uint_as_float(uint32_t(code) << 23) : 0x1p-127f;
}

__device__ __forceinline__ float e2m1(uint32_t nib) {
    constexpr float kLut[16] = {
        0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
       -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0x0fu];
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum(float v) {
    __shared__ float shared[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    v = warp_sum(v);
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    v = (warp == 0 && lane < nwarps) ? shared[lane] : 0.0f;
    if (warp == 0) v = warp_sum(v);
    if (threadIdx.x == 0) shared[0] = v;
    __syncthreads();
    return shared[0];
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x * sigmoid_f(x);
}

__device__ __forceinline__ float softplus_f(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// ---------------------------------------------------------------------------
// Bandwidth-saturated warp-streaming small-batch (1..=8) W*A16 linear kernels
// for NVFP4, MXFP8, and BF16 on GB10 (sm_121a).
//
// Each warp owns one output row and streams contiguous 64-bit (NVFP4) or
// 128-bit (MXFP8/BF16) weight chunks across all 32 lanes with hardware PTX
// FP4/FP8->FP16x2 conversion, reusing each loaded weight across `rows <= 8`
// activation rows with identical per-row reduction order for `rows == 1`
// decode and `rows == 4` speculative verification.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float2 e2m1x2_f2(uint32_t packed8) {
    uint32_t h2;
    asm("{.reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b;}"
        : "=r"(h2) : "r"(packed8));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 e4m3x2_f2(uint32_t packed16) {
    uint32_t h2;
    asm("{.reg .b16 b; cvt.u16.u32 b, %1; cvt.rn.f16x2.e4m3x2 %0, b;}"
        : "=r"(h2) : "r"(packed16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float bf16_lo(uint32_t word) {
    return __uint_as_float(word << 16);
}

__device__ __forceinline__ float bf16_hi(uint32_t word) {
    return __uint_as_float(word & 0xffff0000u);
}

__device__ __forceinline__ float dot8_bf16_f32(
    const float w[8], const uint4 x
) {
    float s = __fmul_rn(w[0], bf16_lo(x.x));
    s = __fmaf_rn(w[1], bf16_hi(x.x), s);
    s = __fmaf_rn(w[2], bf16_lo(x.y), s);
    s = __fmaf_rn(w[3], bf16_hi(x.y), s);
    s = __fmaf_rn(w[4], bf16_lo(x.z), s);
    s = __fmaf_rn(w[5], bf16_hi(x.z), s);
    s = __fmaf_rn(w[6], bf16_lo(x.w), s);
    s = __fmaf_rn(w[7], bf16_hi(x.w), s);
    return s;
}

template <int MaxRows, bool F32Out>
__global__ void dory2_nvfp4_matvec_kernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ output,
    float global_scale,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t cols
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t out_row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (out_row >= out_dim) return;

    const uint8_t* w_row = weight + size_t(out_row) * (cols >> 1);
    const uint8_t* sc_row = scales + size_t(out_row) * (cols >> 4);
    float acc[MaxRows];
    #pragma unroll
    for (int r = 0; r < MaxRows; ++r) acc[r] = 0.0f;

    for (uint32_t k = lane * 16u; k < cols; k += 512u) {
        const uint2 wp = *reinterpret_cast<const uint2*>(w_row + (k >> 1));
        const float sc = e4m3(sc_row[k >> 4]);

        float w0[8], w1[8];
        const float2 p0 = e2m1x2_f2(wp.x);
        const float2 p1 = e2m1x2_f2(wp.x >> 8);
        const float2 p2 = e2m1x2_f2(wp.x >> 16);
        const float2 p3 = e2m1x2_f2(wp.x >> 24);
        w0[0] = p0.x; w0[1] = p0.y; w0[2] = p1.x; w0[3] = p1.y;
        w0[4] = p2.x; w0[5] = p2.y; w0[6] = p3.x; w0[7] = p3.y;

        const float2 p4 = e2m1x2_f2(wp.y);
        const float2 p5 = e2m1x2_f2(wp.y >> 8);
        const float2 p6 = e2m1x2_f2(wp.y >> 16);
        const float2 p7 = e2m1x2_f2(wp.y >> 24);
        w1[0] = p4.x; w1[1] = p4.y; w1[2] = p5.x; w1[3] = p5.y;
        w1[4] = p6.x; w1[5] = p6.y; w1[6] = p7.x; w1[7] = p7.y;

        #pragma unroll
        for (int r = 0; r < MaxRows; ++r) {
            if (r >= int(rows)) break;
            const __nv_bfloat16* xr = input + size_t(r) * cols + k;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xr);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xr + 8);
            const float block_dot = dot8_bf16_f32(w0, x0) + dot8_bf16_f32(w1, x1);
            acc[r] = __fmaf_rn(block_dot, sc, acc[r]);
        }
    }

    const float b_val = bias ? f(bias[out_row]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < MaxRows; ++r) {
        if (r >= int(rows)) break;
        const float sum = warp_sum(acc[r]) * global_scale + b_val;
        if (lane == 0) {
            const size_t idx = size_t(r) * out_dim + out_row;
            if constexpr (F32Out) {
                reinterpret_cast<float*>(output)[idx] = sum;
            } else {
                reinterpret_cast<__nv_bfloat16*>(output)[idx] = bf(sum);
            }
        }
    }
}

template <int MaxRows, bool F32Out>
__global__ void dory2_mxfp8_matvec_kernel(
    const __nv_bfloat16* __restrict__ input,
    const uint8_t* __restrict__ weight,
    const uint8_t* __restrict__ scales,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ output,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t cols
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t out_row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (out_row >= out_dim) return;

    const uint8_t* w_row = weight + size_t(out_row) * cols;
    const uint8_t* sc_row = scales + size_t(out_row) * (cols >> 5);
    float acc[MaxRows];
    #pragma unroll
    for (int r = 0; r < MaxRows; ++r) acc[r] = 0.0f;

    for (uint32_t k = lane * 16u; k < cols; k += 512u) {
        const uint4 wp = *reinterpret_cast<const uint4*>(w_row + k);
        const float sc = e8m0(sc_row[k >> 5]);

        float w0[8], w1[8];
        const float2 p0 = e4m3x2_f2(wp.x);
        const float2 p1 = e4m3x2_f2(wp.x >> 16);
        const float2 p2 = e4m3x2_f2(wp.y);
        const float2 p3 = e4m3x2_f2(wp.y >> 16);
        w0[0] = p0.x; w0[1] = p0.y; w0[2] = p1.x; w0[3] = p1.y;
        w0[4] = p2.x; w0[5] = p2.y; w0[6] = p3.x; w0[7] = p3.y;

        const float2 p4 = e4m3x2_f2(wp.z);
        const float2 p5 = e4m3x2_f2(wp.z >> 16);
        const float2 p6 = e4m3x2_f2(wp.w);
        const float2 p7 = e4m3x2_f2(wp.w >> 16);
        w1[0] = p4.x; w1[1] = p4.y; w1[2] = p5.x; w1[3] = p5.y;
        w1[4] = p6.x; w1[5] = p6.y; w1[6] = p7.x; w1[7] = p7.y;

        #pragma unroll
        for (int r = 0; r < MaxRows; ++r) {
            if (r >= int(rows)) break;
            const __nv_bfloat16* xr = input + size_t(r) * cols + k;
            const uint4 x0 = *reinterpret_cast<const uint4*>(xr);
            const uint4 x1 = *reinterpret_cast<const uint4*>(xr + 8);
            const float block_dot = dot8_bf16_f32(w0, x0) + dot8_bf16_f32(w1, x1);
            acc[r] = __fmaf_rn(block_dot, sc, acc[r]);
        }
    }

    const float b_val = bias ? f(bias[out_row]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < MaxRows; ++r) {
        if (r >= int(rows)) break;
        const float sum = warp_sum(acc[r]) + b_val;
        if (lane == 0) {
            const size_t idx = size_t(r) * out_dim + out_row;
            if constexpr (F32Out) {
                reinterpret_cast<float*>(output)[idx] = sum;
            } else {
                reinterpret_cast<__nv_bfloat16*>(output)[idx] = bf(sum);
            }
        }
    }
}

template <int MaxRows, bool F32Out>
__global__ void dory2_bf16_matvec_kernel(
    const __nv_bfloat16* __restrict__ input,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    void* __restrict__ output,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t cols
) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t out_row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (out_row >= out_dim) return;

    const __nv_bfloat16* w_row = weight + size_t(out_row) * cols;
    float acc[MaxRows];
    #pragma unroll
    for (int r = 0; r < MaxRows; ++r) acc[r] = 0.0f;

    if (cols >= 64u) {
        for (uint32_t k = lane * 8u; k < cols; k += 256u) {
            const uint4 wp = *reinterpret_cast<const uint4*>(w_row + k);
            float wv[8];
            wv[0] = bf16_lo(wp.x); wv[1] = bf16_hi(wp.x);
            wv[2] = bf16_lo(wp.y); wv[3] = bf16_hi(wp.y);
            wv[4] = bf16_lo(wp.z); wv[5] = bf16_hi(wp.z);
            wv[6] = bf16_lo(wp.w); wv[7] = bf16_hi(wp.w);

            #pragma unroll
            for (int r = 0; r < MaxRows; ++r) {
                if (r >= int(rows)) break;
                const uint4 xv = *reinterpret_cast<const uint4*>(input + size_t(r) * cols + k);
                acc[r] += dot8_bf16_f32(wv, xv);
            }
        }
    } else {
        for (uint32_t k = lane; k < cols; k += 32u) {
            const float wv = f(w_row[k]);
            #pragma unroll
            for (int r = 0; r < MaxRows; ++r) {
                if (r >= int(rows)) break;
                acc[r] = __fmaf_rn(wv, f(input[size_t(r) * cols + k]), acc[r]);
            }
        }
    }

    const float b_val = bias ? f(bias[out_row]) : 0.0f;
    #pragma unroll
    for (int r = 0; r < MaxRows; ++r) {
        if (r >= int(rows)) break;
        const float sum = warp_sum(acc[r]) + b_val;
        if (lane == 0) {
            const size_t idx = size_t(r) * out_dim + out_row;
            if constexpr (F32Out) {
                reinterpret_cast<float*>(output)[idx] = sum;
            } else {
                reinterpret_cast<__nv_bfloat16*>(output)[idx] = bf(sum);
            }
        }
    }
}

inline uint32_t select_warps_per_cta(uint32_t out_dim) {
    if (out_dim <= 128u) return 1u;
    if (out_dim <= 512u) return 2u;
    return 4u;
}

// Dequantize MXFP8 [out, cols] -> BF16 [out, cols] for prefill cuBLASLt GEMM.
__global__ void dequant_mxfp8_bf16_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc,
    __nv_bfloat16* __restrict__ out,
    uint32_t out_dim,
    uint32_t cols
) {
    const size_t total = size_t(out_dim) * cols;
    const size_t idx = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (idx >= total) return;
    const size_t row = idx / cols;
    const size_t col = idx - row * cols;
    const uint16_t bytes = *reinterpret_cast<const uint16_t*>(w + idx);
    const float scale = e8m0(sc[row * (cols / 32) + (col >> 5)]);
    out[idx] = bf(e4m3(bytes & 0xffu) * scale);
    out[idx + 1] = bf(e4m3(bytes >> 8) * scale);
}

// Dequantize NVFP4 [out, cols/2] + E4M3 scales [out, cols/16] -> BF16 [out, cols]
// (without global_scale; caller applies global_scale in cuBLASLt alpha).
__global__ void dequant_nvfp4_bf16_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ sc,
    __nv_bfloat16* __restrict__ out,
    uint32_t out_dim,
    uint32_t cols
) {
    const size_t total_pairs = size_t(out_dim) * (cols / 2);
    const size_t pair_idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (pair_idx >= total_pairs) return;
    const size_t col_pair = pair_idx % (cols / 2);
    const size_t row = pair_idx / (cols / 2);
    const uint8_t byte = w[pair_idx];
    const float scale = e4m3(sc[row * (cols / 16) + (col_pair >> 3)]);
    out[pair_idx * 2] = bf(e2m1(byte & 0x0fu) * scale);
    out[pair_idx * 2 + 1] = bf(e2m1(byte >> 4) * scale);
}

__global__ void add_bias_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t rows,
    uint32_t cols
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < size_t(rows) * cols) {
        x[idx] = bf(f(x[idx]) + f(bias[idx % cols]));
    }
}

// ---------------------------------------------------------------------------
// Gated DeltaProduct (GDP) causal conv1d (width 4) + SiLU.
// ---------------------------------------------------------------------------

__global__ void gdp_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ weight,   // [D, 4]
    __nv_bfloat16* __restrict__ conv_state,     // [3, D]
    __nv_bfloat16* __restrict__ out,            // [T, D]
    __nv_bfloat16* __restrict__ snapshots,      // nullable [T, 3, D]
    uint32_t rows,
    uint32_t dim
) {
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;

    const float w0 = f(weight[size_t(d) * 4 + 0]);
    const float w1 = f(weight[size_t(d) * 4 + 1]);
    const float w2 = f(weight[size_t(d) * 4 + 2]);
    const float w3 = f(weight[size_t(d) * 4 + 3]);

    float s0 = f(conv_state[size_t(0) * dim + d]);
    float s1 = f(conv_state[size_t(1) * dim + d]);
    float s2 = f(conv_state[size_t(2) * dim + d]);

    for (uint32_t t = 0; t < rows; ++t) {
        const float cur = f(x[size_t(t) * dim + d]);
        const float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * cur;
        out[size_t(t) * dim + d] = bf(silu_f(acc));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (snapshots) {
            const size_t base = size_t(t) * 3 * dim + d;
            snapshots[base + size_t(0) * dim] = bf(s0);
            snapshots[base + size_t(1) * dim] = bf(s1);
            snapshots[base + size_t(2) * dim] = bf(s2);
        }
    }
    conv_state[size_t(0) * dim + d] = bf(s0);
    conv_state[size_t(1) * dim + d] = bf(s1);
    conv_state[size_t(2) * dim + d] = bf(s2);
}

// ---------------------------------------------------------------------------
// Gated DeltaProduct (GDP) recurrence: M=3, H=8, HV=96, K=64, V=32.
// 96 blocks (1 per value head), 128 threads (4 warps x 32 lanes).
// Each warp owns 8 V-rows; each lane holds 2 K-columns (k = lane, lane + 32).
// Entire [32, 64] F32 state stays resident in 16 registers/thread across T!
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(128) void gdp_recurrence_kernel(
    const __nv_bfloat16* __restrict__ conv_out,  // [T, conv_dim]
    const __nv_bfloat16* __restrict__ b_in,      // [T, M * HV]
    const __nv_bfloat16* __restrict__ a_in,      // [T, HV]
    const float* __restrict__ A_log,             // [HV]
    const float* __restrict__ dt_bias,           // [HV]
    float* __restrict__ ssm_state,               // [HV, V=32, K=64]
    __nv_bfloat16* __restrict__ out,             // [T, HV * V]
    float* __restrict__ ssm_snapshots,           // nullable [T, HV, V=32, K=64]
    uint32_t rows,
    uint32_t M,
    uint32_t H,
    uint32_t HV
) {
    constexpr uint32_t K = 64;
    constexpr uint32_t V = 32;
    const uint32_t hv = blockIdx.x;
    const uint32_t h = hv / (HV / H);
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t v_base = warp * 8;

    const uint32_t vdim = HV * V;
    const uint32_t kdim = H * K;
    const uint32_t conv_dim = M * vdim + (M + 1) * kdim;

    float* head_state = ssm_state + size_t(hv) * V * K;
    float s0[8], s1[8];
    #pragma unroll
    for (uint32_t r = 0; r < 8; ++r) {
        const size_t row_off = size_t(v_base + r) * K;
        s0[r] = head_state[row_off + lane];
        s1[r] = head_state[row_off + lane + 32];
    }

    const float neg_A = -expf(A_log[hv]);
    const float dt_b = dt_bias[hv];
    const float q_scale = 0.125f;  // 1 / sqrt(64)

    for (uint32_t t = 0; t < rows; ++t) {
        const __nv_bfloat16* p_conv = conv_out + size_t(t) * conv_dim;
        const float a_val = f(a_in[size_t(t) * HV + hv]);
        const float g_val = neg_A * softplus_f(a_val + dt_b);
        const float decay = expf(g_val);
        #pragma unroll
        for (uint32_t r = 0; r < 8; ++r) {
            s0[r] *= decay;
            s1[r] *= decay;
        }

        for (uint32_t step = 0; step < M; ++step) {
            const __nv_bfloat16* p_k = p_conv + size_t(M) * vdim + size_t(step) * kdim + size_t(h) * K;
            float k0 = f(p_k[lane]);
            float k1 = f(p_k[lane + 32]);
            const float k_norm_sq = warp_sum(k0 * k0 + k1 * k1);
            const float k_inv = rsqrtf(k_norm_sq + 1e-6f);
            k0 *= k_inv;
            k1 *= k_inv;

            const float beta = sigmoid_f(f(b_in[size_t(t) * M * HV + size_t(step) * HV + hv]));
            const __nv_bfloat16* p_v = p_conv + size_t(step) * vdim + size_t(hv) * V + v_base;

            #pragma unroll
            for (uint32_t r = 0; r < 8; ++r) {
                const float kv = warp_sum(s0[r] * k0 + s1[r] * k1);
                const float delta = (f(p_v[r]) - kv) * beta;
                s0[r] += delta * k0;
                s1[r] += delta * k1;
            }
        }

        const __nv_bfloat16* p_q = p_conv + size_t(M) * vdim + size_t(M) * kdim + size_t(h) * K;
        float q0 = f(p_q[lane]);
        float q1 = f(p_q[lane + 32]);
        const float q_norm_sq = warp_sum(q0 * q0 + q1 * q1);
        const float q_inv = rsqrtf(q_norm_sq + 1e-6f) * q_scale;
        q0 *= q_inv;
        q1 *= q_inv;

        __nv_bfloat16* p_o = out + size_t(t) * vdim + size_t(hv) * V + v_base;
        #pragma unroll
        for (uint32_t r = 0; r < 8; ++r) {
            const float o_val = warp_sum(s0[r] * q0 + s1[r] * q1);
            if (lane == 0) p_o[r] = bf(o_val);
        }

        if (ssm_snapshots) {
            float* snap = ssm_snapshots + (size_t(t) * HV + hv) * V * K;
            #pragma unroll
            for (uint32_t r = 0; r < 8; ++r) {
                const size_t row_off = size_t(v_base + r) * K;
                snap[row_off + lane] = s0[r];
                snap[row_off + lane + 32] = s1[r];
            }
        }
    }

    #pragma unroll
    for (uint32_t r = 0; r < 8; ++r) {
        const size_t row_off = size_t(v_base + r) * K;
        head_state[row_off + lane] = s0[r];
        head_state[row_off + lane + 32] = s1[r];
    }
}

// ---------------------------------------------------------------------------
// Gated group RMSNorm: out = rms_norm_group(x * silu(z)) * weight.
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(128) void gated_group_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    uint32_t dim,
    uint32_t group_size,
    float eps
) {
    const uint32_t row = blockIdx.x;
    const uint32_t group = blockIdx.y;
    const uint32_t base = group * group_size;
    const size_t row_off = size_t(row) * dim + base;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float y = f(x[row_off + i]) * silu_f(f(z[row_off + i]));
        sum_sq += y * y;
    }
    const float rstd = rsqrtf(block_sum(sum_sq) / float(group_size) + eps);
    for (uint32_t i = threadIdx.x; i < group_size; i += blockDim.x) {
        const float y = f(x[row_off + i]) * silu_f(f(z[row_off + i]));
        out[row_off + i] = bf(y * rstd * f(weight[base + i]));
    }
}

// ---------------------------------------------------------------------------
// RMSNorm, AdaLN, Seam entry, State update + exit, ReLU^2, elementwise ops.
// ---------------------------------------------------------------------------

__global__ __launch_bounds__(256) void rmsnorm_adaln_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ scale,  // nullable
    const __nv_bfloat16* __restrict__ shift,  // nullable
    __nv_bfloat16* __restrict__ out,
    uint32_t cols,
    float eps
) {
    const size_t row_off = size_t(blockIdx.x) * cols;
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = f(x[row_off + i]);
        sum_sq += v * v;
    }
    const float rstd = rsqrtf(block_sum(sum_sq) / float(cols) + eps);
    if (scale && shift) {
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
            const float normed = f(bf(f(x[row_off + i]) * rstd * f(norm_w[i])));
            out[row_off + i] = bf(f(scale[i]) * normed + f(shift[i]));
        }
    } else {
        for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
            out[row_off + i] = bf(f(x[row_off + i]) * rstd * f(norm_w[i]));
        }
    }
}

__global__ __launch_bounds__(256) void seam_entry_kernel(
    const __nv_bfloat16* __restrict__ loop_input,
    const __nv_bfloat16* __restrict__ input_h,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ entry_scale,
    const __nv_bfloat16* __restrict__ entry_shift,
    const __nv_bfloat16* __restrict__ input_mix,  // nullable
    __nv_bfloat16* __restrict__ out,
    uint32_t cols,
    float eps
) {
    const size_t row_off = size_t(blockIdx.x) * cols;
    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
        const float v = f(loop_input[row_off + i]);
        sum_sq += v * v;
    }
    const float rstd = rsqrtf(block_sum(sum_sq) / float(cols) + eps);
    for (uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
        const float normed = f(bf(f(loop_input[row_off + i]) * rstd * f(norm_w[i])));
        float y = f(bf(f(entry_scale[i]) * normed + f(entry_shift[i])));
        if (input_mix) {
            y = f(bf(y + f(input_mix[i]) * f(input_h[row_off + i])));
        }
        out[row_off + i] = bf(y);
    }
}

__global__ void state_update_exit_kernel(
    const __nv_bfloat16* __restrict__ state,
    const __nv_bfloat16* __restrict__ new_x,
    const __nv_bfloat16* __restrict__ proj_out,
    const __nv_bfloat16* __restrict__ base_alpha_raw,
    const __nv_bfloat16* __restrict__ exit_gate,
    __nv_bfloat16* __restrict__ out_state,
    uint32_t rows,
    uint32_t cols
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * cols) return;
    const uint32_t c = idx % cols;
    const float st = f(state[idx]);
    const float nx = f(new_x[idx]);
    const float beta = sigmoid_f(f(proj_out[idx])) * softplus_f(f(base_alpha_raw[c]));
    const float mid = f(bf(st + beta * (nx - st)));
    out_state[idx] = bf(st + f(exit_gate[c]) * (mid - st));
}

__global__ void gated_residual_add_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ gate,  // nullable
    __nv_bfloat16* __restrict__ out,
    uint32_t rows,
    uint32_t cols
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * cols) return;
    const float r = f(residual[idx]);
    const float b = f(branch[idx]);
    if (gate) {
        const float g = f(gate[idx % cols]);
        out[idx] = bf(r + f(bf(b * g)));
    } else {
        out[idx] = bf(r + b);
    }
}

__global__ void mul_vec_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ vec,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows,
    uint32_t cols
) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * cols) return;
    out[idx] = bf(f(x[idx]) * f(vec[idx % cols]));
}

__global__ void relu2_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    uint32_t count
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const float v = f(x[idx]);
    out[idx] = v > 0.0f ? bf(v * v) : bf(0.0f);
}

struct VerifyTokens8 {
    uint32_t items[8];
};

__global__ void verify_inputs_kernel(
    VerifyTokens8 tokens,
    uint32_t start_pos,
    uint32_t count,
    uint32_t* __restrict__ tokens_out,
    uint32_t* __restrict__ pos_out
) {
    const uint32_t i = threadIdx.x;
    if (i < count) {
        tokens_out[i] = tokens.items[i];
        pos_out[i] = start_pos + i;
    }
}

__global__ void pack_vkq_bf16_kernel(
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows,
    uint32_t v_w,
    uint32_t k_w,
    uint32_t q_w
) {
    const uint32_t total_w = v_w + k_w + q_w;
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= size_t(rows) * total_w) return;
    const uint32_t row = idx / total_w;
    const uint32_t col = idx - size_t(row) * total_w;
    if (col < v_w) {
        out[idx] = v[size_t(row) * v_w + col];
    } else if (col < v_w + k_w) {
        out[idx] = k[size_t(row) * k_w + (col - v_w)];
    } else {
        out[idx] = q[size_t(row) * q_w + (col - v_w - k_w)];
    }
}

// ---------------------------------------------------------------------------
// Causal NoPE GQA Attention (head_dim=128): append + FA2 / split-KV fallback.
// ---------------------------------------------------------------------------

__global__ void kv_append_128_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ ck,
    __nv_bfloat16* __restrict__ cv,
    const uint32_t* __restrict__ pos,
    uint32_t total,
    uint32_t kv_width,
    uint32_t capacity,
    int* __restrict__ key_length
) {
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        const uint32_t row = idx / kv_width;
        const uint32_t col = idx - row * kv_width;
        const uint32_t slot = pos[row];
        if (slot < capacity) {
            const size_t dst = size_t(slot) * kv_width + col;
            ck[dst] = k[idx];
            cv[dst] = v[idx];
        }
        if (idx == total - 1 && key_length) {
            key_length[0] = int(slot + 1);
        }
    }
}

// Split-KV causal attention for small multi-row batches (2..=15) or fallback when
// FlashAttention is disabled. `head_dim = 128`, 128 threads per block.
__global__ __launch_bounds__(128) void split_attention_128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ ck,
    const __nv_bfloat16* __restrict__ cv,
    float* __restrict__ partial,  // [rows, qh, splits, 130] (m, l, 128*o)
    const uint32_t* __restrict__ pos,
    uint32_t qh,
    uint32_t kh,
    uint32_t splits
) {
    const uint32_t head = blockIdx.x;
    const uint32_t row = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t d = threadIdx.x;
    const uint32_t kv_head = head / (qh / kh);
    const uint32_t end = pos[row] + 1;
    const uint32_t chunk = (end + splits - 1) / splits;
    const uint32_t lo = split * chunk;
    const uint32_t hi = min(end, lo + chunk);

    const float qv = f(q[(size_t(row) * qh + head) * 128 + d]) * 0.08838834764831843f;
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint32_t t = lo; t < hi; ++t) {
        const size_t kv_off = (size_t(t) * kh + kv_head) * 128 + d;
        const float score = block_sum(qv * f(ck[kv_off]));
        const float nm = fmaxf(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float p = expf(score - nm);
        acc = acc * alpha + p * f(cv[kv_off]);
        l = l * alpha + p;
        m = nm;
    }

    float* dst = partial + ((size_t(row) * qh + head) * splits + split) * 130;
    if (d == 0) {
        dst[0] = m;
        dst[1] = l;
    }
    dst[2 + d] = acc;
}

__global__ __launch_bounds__(128) void merge_attention_128_kernel(
    const float* __restrict__ partial,
    __nv_bfloat16* __restrict__ out,
    uint32_t splits
) {
    const uint32_t row_head = blockIdx.x;
    const uint32_t d = threadIdx.x;
    const float* base = partial + size_t(row_head) * splits * 130;

    float m = -INFINITY;
    for (uint32_t s = 0; s < splits; ++s) {
        m = fmaxf(m, base[size_t(s) * 130]);
    }
    float l = 0.0f;
    float acc = 0.0f;
    for (uint32_t s = 0; s < splits; ++s) {
        const float sm = base[size_t(s) * 130];
        const float sl = base[size_t(s) * 130 + 1];
        if (sl > 0.0f) {
            const float w = expf(sm - m);
            l += sl * w;
            acc += base[size_t(s) * 130 + 2 + d] * w;
        }
    }
    out[size_t(row_head) * 128 + d] = bf(l > 0.0f ? acc / l : 0.0f);
}

}  // namespace

extern "C" int infer_dory2_nvfp4_linear(
    const __nv_bfloat16* input,
    const uint8_t* weight,
    const uint8_t* scales,
    const __nv_bfloat16* bias,
    void* output,
    float global_scale,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t cols,
    bool f32_out,
    cudaStream_t stream
) {
    const uint32_t warps = select_warps_per_cta(out_dim);
    const dim3 grid((out_dim + warps - 1u) / warps, 1, 1);
    const uint32_t threads = warps * 32u;
    if (rows == 1u) {
        if (f32_out) {
            dory2_nvfp4_matvec_kernel<1, true><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, global_scale, rows, out_dim, cols);
        } else {
            dory2_nvfp4_matvec_kernel<1, false><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, global_scale, rows, out_dim, cols);
        }
    } else if (rows <= 4u) {
        if (f32_out) {
            dory2_nvfp4_matvec_kernel<4, true><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, global_scale, rows, out_dim, cols);
        } else {
            dory2_nvfp4_matvec_kernel<4, false><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, global_scale, rows, out_dim, cols);
        }
    } else {
        if (f32_out) {
            dory2_nvfp4_matvec_kernel<8, true><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, global_scale, rows, out_dim, cols);
        } else {
            dory2_nvfp4_matvec_kernel<8, false><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, global_scale, rows, out_dim, cols);
        }
    }
    return cudaGetLastError();
}

extern "C" int infer_dory2_mxfp8_linear(
    const __nv_bfloat16* input,
    const uint8_t* weight,
    const uint8_t* scales,
    const __nv_bfloat16* bias,
    void* output,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t cols,
    bool f32_out,
    cudaStream_t stream
) {
    const uint32_t warps = select_warps_per_cta(out_dim);
    const dim3 grid((out_dim + warps - 1u) / warps, 1, 1);
    const uint32_t threads = warps * 32u;
    if (rows == 1u) {
        if (f32_out) {
            dory2_mxfp8_matvec_kernel<1, true><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, rows, out_dim, cols);
        } else {
            dory2_mxfp8_matvec_kernel<1, false><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, rows, out_dim, cols);
        }
    } else if (rows <= 4u) {
        if (f32_out) {
            dory2_mxfp8_matvec_kernel<4, true><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, rows, out_dim, cols);
        } else {
            dory2_mxfp8_matvec_kernel<4, false><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, rows, out_dim, cols);
        }
    } else {
        if (f32_out) {
            dory2_mxfp8_matvec_kernel<8, true><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, rows, out_dim, cols);
        } else {
            dory2_mxfp8_matvec_kernel<8, false><<<grid, threads, 0, stream>>>(
                input, weight, scales, bias, output, rows, out_dim, cols);
        }
    }
    return cudaGetLastError();
}

extern "C" int infer_dory2_bf16_linear(
    const __nv_bfloat16* input,
    const __nv_bfloat16* weight,
    const __nv_bfloat16* bias,
    void* output,
    uint32_t rows,
    uint32_t out_dim,
    uint32_t cols,
    bool f32_out,
    cudaStream_t stream
) {
    const uint32_t warps = select_warps_per_cta(out_dim);
    const dim3 grid((out_dim + warps - 1u) / warps, 1, 1);
    const uint32_t threads = warps * 32u;
    if (rows == 1u) {
        if (f32_out) {
            dory2_bf16_matvec_kernel<1, true><<<grid, threads, 0, stream>>>(
                input, weight, bias, output, rows, out_dim, cols);
        } else {
            dory2_bf16_matvec_kernel<1, false><<<grid, threads, 0, stream>>>(
                input, weight, bias, output, rows, out_dim, cols);
        }
    } else if (rows <= 4u) {
        if (f32_out) {
            dory2_bf16_matvec_kernel<4, true><<<grid, threads, 0, stream>>>(
                input, weight, bias, output, rows, out_dim, cols);
        } else {
            dory2_bf16_matvec_kernel<4, false><<<grid, threads, 0, stream>>>(
                input, weight, bias, output, rows, out_dim, cols);
        }
    } else {
        if (f32_out) {
            dory2_bf16_matvec_kernel<8, true><<<grid, threads, 0, stream>>>(
                input, weight, bias, output, rows, out_dim, cols);
        } else {
            dory2_bf16_matvec_kernel<8, false><<<grid, threads, 0, stream>>>(
                input, weight, bias, output, rows, out_dim, cols);
        }
    }
    return cudaGetLastError();
}

extern "C" int infer_dory2_dequant_mxfp8_bf16(
    const uint8_t* weight,
    const uint8_t* scales,
    __nv_bfloat16* out,
    uint32_t out_dim,
    uint32_t cols,
    cudaStream_t stream
) {
    const size_t pairs = size_t(out_dim) * (cols / 2);
    dequant_mxfp8_bf16_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(
        weight, scales, out, out_dim, cols);
    return cudaGetLastError();
}

extern "C" int infer_dory2_dequant_nvfp4_bf16(
    const uint8_t* weight,
    const uint8_t* scales,
    __nv_bfloat16* out,
    uint32_t out_dim,
    uint32_t cols,
    cudaStream_t stream
) {
    const size_t pairs = size_t(out_dim) * (cols / 2);
    dequant_nvfp4_bf16_kernel<<<(pairs + 255) / 256, 256, 0, stream>>>(
        weight, scales, out, out_dim, cols);
    return cudaGetLastError();
}

extern "C" int infer_dory2_add_bias_bf16(
    __nv_bfloat16* x,
    const __nv_bfloat16* bias,
    uint32_t rows,
    uint32_t cols,
    cudaStream_t stream
) {
    const size_t total = size_t(rows) * cols;
    add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, bias, rows, cols);
    return cudaGetLastError();
}

extern "C" int infer_dory2_gdp_conv1d_silu(
    const __nv_bfloat16* x,
    const __nv_bfloat16* weight,
    __nv_bfloat16* conv_state,
    __nv_bfloat16* out,
    __nv_bfloat16* snapshots,
    uint32_t rows,
    uint32_t dim,
    cudaStream_t stream
) {
    gdp_conv1d_silu_kernel<<<(dim + 255) / 256, 256, 0, stream>>>(
        x, weight, conv_state, out, snapshots, rows, dim);
    return cudaGetLastError();
}

extern "C" int infer_dory2_gdp_recurrence(
    const __nv_bfloat16* conv_out,
    const __nv_bfloat16* b_in,
    const __nv_bfloat16* a_in,
    const float* A_log,
    const float* dt_bias,
    float* ssm_state,
    __nv_bfloat16* out,
    float* ssm_snapshots,
    uint32_t rows,
    uint32_t M,
    uint32_t H,
    uint32_t HV,
    cudaStream_t stream
) {
    gdp_recurrence_kernel<<<HV, 128, 0, stream>>>(
        conv_out, b_in, a_in, A_log, dt_bias, ssm_state, out, ssm_snapshots, rows, M, H, HV);
    return cudaGetLastError();
}

extern "C" int infer_dory2_gated_group_rmsnorm(
    const __nv_bfloat16* x,
    const __nv_bfloat16* z,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t dim,
    uint32_t group_size,
    float eps,
    cudaStream_t stream
) {
    gated_group_rmsnorm_kernel<<<dim3(rows, dim / group_size), 128, 0, stream>>>(
        x, z, weight, out, dim, group_size, eps);
    return cudaGetLastError();
}

extern "C" int infer_dory2_rmsnorm_adaln(
    const __nv_bfloat16* x,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* scale,
    const __nv_bfloat16* shift,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t cols,
    float eps,
    cudaStream_t stream
) {
    rmsnorm_adaln_kernel<<<rows, 256, 0, stream>>>(x, norm_w, scale, shift, out, cols, eps);
    return cudaGetLastError();
}

extern "C" int infer_dory2_seam_entry(
    const __nv_bfloat16* loop_input,
    const __nv_bfloat16* input_h,
    const __nv_bfloat16* norm_w,
    const __nv_bfloat16* entry_scale,
    const __nv_bfloat16* entry_shift,
    const __nv_bfloat16* input_mix,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t cols,
    float eps,
    cudaStream_t stream
) {
    seam_entry_kernel<<<rows, 256, 0, stream>>>(
        loop_input, input_h, norm_w, entry_scale, entry_shift, input_mix, out, cols, eps);
    return cudaGetLastError();
}

extern "C" int infer_dory2_state_update_exit(
    const __nv_bfloat16* state,
    const __nv_bfloat16* new_x,
    const __nv_bfloat16* proj_out,
    const __nv_bfloat16* base_alpha_raw,
    const __nv_bfloat16* exit_gate,
    __nv_bfloat16* out_state,
    uint32_t rows,
    uint32_t cols,
    cudaStream_t stream
) {
    const size_t total = size_t(rows) * cols;
    state_update_exit_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        state, new_x, proj_out, base_alpha_raw, exit_gate, out_state, rows, cols);
    return cudaGetLastError();
}

extern "C" int infer_dory2_gated_residual_add(
    const __nv_bfloat16* residual,
    const __nv_bfloat16* branch,
    const __nv_bfloat16* gate,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t cols,
    cudaStream_t stream
) {
    const size_t total = size_t(rows) * cols;
    gated_residual_add_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        residual, branch, gate, out, rows, cols);
    return cudaGetLastError();
}

extern "C" int infer_dory2_mul_vec_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* vec,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t cols,
    cudaStream_t stream
) {
    const size_t total = size_t(rows) * cols;
    mul_vec_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(x, vec, out, rows, cols);
    return cudaGetLastError();
}

extern "C" int infer_dory2_relu2_bf16(
    const __nv_bfloat16* x,
    __nv_bfloat16* out,
    uint32_t count,
    cudaStream_t stream
) {
    relu2_bf16_kernel<<<(count + 255) / 256, 256, 0, stream>>>(x, out, count);
    return cudaGetLastError();
}

extern "C" int infer_dory2_pack_vkq_bf16(
    const __nv_bfloat16* v,
    const __nv_bfloat16* k,
    const __nv_bfloat16* q,
    __nv_bfloat16* out,
    uint32_t rows,
    uint32_t v_w,
    uint32_t k_w,
    uint32_t q_w,
    cudaStream_t stream
) {
    const size_t total = size_t(rows) * (v_w + k_w + q_w);
    pack_vkq_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        v, k, q, out, rows, v_w, k_w, q_w);
    return cudaGetLastError();
}

extern "C" int infer_dory2_verify_inputs(
    const uint32_t* host_tokens,
    uint32_t start_pos,
    uint32_t count,
    uint32_t* tokens_out,
    uint32_t* pos_out,
    cudaStream_t stream
) {
    VerifyTokens8 packed{};
    for (uint32_t i = 0; i < count && i < 8; ++i) packed.items[i] = host_tokens[i];
    verify_inputs_kernel<<<1, 32, 0, stream>>>(packed, start_pos, count, tokens_out, pos_out);
    return cudaGetLastError();
}

extern "C" int infer_dory2_attention(
    const __nv_bfloat16* q,
    const __nv_bfloat16* k,
    const __nv_bfloat16* v,
    __nv_bfloat16* ck,
    __nv_bfloat16* cv,
    float* scratch,
    __nv_bfloat16* out,
    const uint32_t* pos,
    uint32_t rows,
    uint32_t qh,
    uint32_t kh,
    uint32_t splits,
    uint32_t capacity,
    cudaStream_t stream
) {
    int* key_length = nullptr;
#if EIDER_FLASH_ATTENTION
    if (rows >= 16) key_length = reinterpret_cast<int*>(scratch + size_t(rows) * qh);
    else if (rows == 1 && qh <= 64) key_length = reinterpret_cast<int*>(scratch + size_t(splits) * qh * 129 + qh);
    else if (rows >= 2 && rows < 16 && qh <= 64) {
        key_length = reinterpret_cast<int*>(scratch + size_t(splits) * qh * rows * 129 + size_t(qh) * rows);
    }
#endif
    const uint32_t total = rows * kh * 128;
    kv_append_128_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
        k, v, ck, cv, pos, total, kh * 128, capacity, key_length);
#if EIDER_FLASH_ATTENTION
    if (rows == 1 && qh <= 64) {
        return infer_dory2_flash_decode(
            const_cast<__nv_bfloat16*>(q), ck, cv, out, scratch, key_length,
            int(capacity), int(qh), int(kh), int(splits), stream);
    }
    if (rows >= 2 && rows < 16 && qh <= 64) {
        return infer_dory2_flash_verify(
            const_cast<__nv_bfloat16*>(q), ck, cv, out, scratch, key_length,
            int(rows), int(capacity), int(qh), int(kh), int(splits), stream);
    }
    if (rows >= 16) {
        return infer_dory2_flash_attention(
            const_cast<__nv_bfloat16*>(q), ck, cv, out, scratch, key_length,
            int(rows), int(capacity), int(qh), int(kh), stream);
    }
#endif
    split_attention_128_kernel<<<dim3(qh, rows, splits), 128, 0, stream>>>(
        q, ck, cv, scratch, pos, qh, kh, splits);
    merge_attention_128_kernel<<<rows * qh, 128, 0, stream>>>(scratch, out, splits);
    return cudaGetLastError();
}
