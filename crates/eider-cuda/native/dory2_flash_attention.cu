// Native FA2 forward only for Dory 2.0: BF16, head dimension 128, causal, NoPE.
#define FLASHATTENTION_DISABLE_DROPOUT
#include "vendor/flash-attention/flash.h"
#include "vendor/flash-attention/flash_fwd_kernel.h"

using Dory2FlashTraits = Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::bfloat16_t>;

namespace eider_dory2_flash {
__global__ void dory2_flash_prefill_kernel(const __grid_constant__ flash::Flash_fwd_params params) {
    flash::compute_attn<Dory2FlashTraits, false, true, false, false, false, true, false, false>(params);
}

__global__ void dory2_flash_split_kernel(const __grid_constant__ flash::Flash_fwd_params params) {
    flash::compute_attn_splitkv<Dory2FlashTraits, false, false, false, false, true, false, true, false>(params);
}

__global__ void dory2_flash_split_causal_kernel(const __grid_constant__ flash::Flash_fwd_params params) {
    flash::compute_attn_splitkv<Dory2FlashTraits, true, false, false, false, true, false, true, false>(params);
}

__global__ void dory2_flash_combine_kernel(const __grid_constant__ flash::Flash_fwd_params params) {
    flash::combine_attn_seqk_parallel<Dory2FlashTraits, 4, 5, true>(params);
}
}  // namespace eider_dory2_flash

extern "C" int infer_dory2_flash_attention(
    void* query,
    void* key,
    void* value,
    void* output,
    float* lse,
    int* key_length,
    int rows,
    int capacity,
    int qheads,
    int kvheads,
    cudaStream_t stream
) {
    flash::Flash_fwd_params p{};
    p.q_ptr = query;
    p.k_ptr = key;
    p.v_ptr = value;
    p.o_ptr = output;
    p.softmax_lse_ptr = lse;
    p.seqused_k = key_length;
    p.b = 1;
    p.h = qheads;
    p.h_k = kvheads;
    p.h_h_k_ratio = qheads / kvheads;
    p.d = p.d_rounded = 128;
    p.seqlen_q = p.total_q = rows;
    p.seqlen_k = capacity;
    p.seqlen_q_rounded = (rows + 127) / 128 * 128;
    p.seqlen_k_rounded = (capacity + 127) / 128 * 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.q_row_stride = p.o_row_stride = qheads * 128;
    p.k_row_stride = p.v_row_stride = kvheads * 128;
    p.q_batch_stride = p.o_batch_stride = int64_t(rows) * qheads * 128;
    p.k_batch_stride = p.v_batch_stride = int64_t(capacity) * kvheads * 128;
    p.scale_softmax = 0.08838834764831843f;       // 1 / sqrt(128)
    p.scale_softmax_log2 = 0.1275174238867731f;   // (1 / sqrt(128)) * log2(e)
    p.p_dropout = 1.f;
    p.rp_dropout = 1.f;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.is_bf16 = true;
    p.is_causal = true;
    p.window_size_left = -1;
    p.window_size_right = 0;

    static const cudaError_t status = cudaFuncSetAttribute(
        eider_dory2_flash::dory2_flash_prefill_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        Dory2FlashTraits::kSmemSize
    );
    if (status != cudaSuccess) return status;
    eider_dory2_flash::dory2_flash_prefill_kernel<<<
        dim3((rows + 63) / 64, 1, qheads),
        Dory2FlashTraits::kNThreads,
        Dory2FlashTraits::kSmemSize,
        stream>>>(p);
    return cudaGetLastError();
}

extern "C" int infer_dory2_flash_decode(
    void* query,
    void* key,
    void* value,
    void* output,
    float* scratch,
    int* key_length,
    int capacity,
    int qheads,
    int kvheads,
    int splits,
    cudaStream_t stream
) {
    flash::Flash_fwd_params p{};
    p.q_ptr = query;
    p.k_ptr = key;
    p.v_ptr = value;
    p.o_ptr = output;
    p.oaccum_ptr = scratch;
    p.softmax_lseaccum_ptr = scratch + splits * qheads * 128;
    p.softmax_lse_ptr = scratch + splits * qheads * 129;
    p.seqused_k = key_length;
    // Reshape GQA query heads into rows of one KV head (all attend to same decode position).
    p.b = 1;
    p.h = p.h_k = kvheads;
    p.h_h_k_ratio = 1;
    p.d = p.d_rounded = 128;
    p.seqlen_q = p.total_q = qheads / kvheads;
    p.seqlen_k = capacity;
    p.seqlen_q_rounded = 128;
    p.seqlen_k_rounded = (capacity + 127) / 128 * 128;
    p.q_row_stride = p.o_row_stride = 128;
    p.q_head_stride = p.o_head_stride = p.seqlen_q * 128;
    p.k_row_stride = p.v_row_stride = kvheads * 128;
    p.k_head_stride = p.v_head_stride = 128;
    p.q_batch_stride = p.o_batch_stride = qheads * 128;
    p.k_batch_stride = p.v_batch_stride = int64_t(capacity) * kvheads * 128;
    p.scale_softmax = 0.08838834764831843f;
    p.scale_softmax_log2 = 0.1275174238867731f;
    p.p_dropout = 1.f;
    p.rp_dropout = 1.f;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.is_bf16 = true;
    p.window_size_left = -1;
    p.window_size_right = -1;
    p.num_splits = splits;

    static const cudaError_t status = cudaFuncSetAttribute(
        eider_dory2_flash::dory2_flash_split_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        Dory2FlashTraits::kSmemSize
    );
    if (status != cudaSuccess) return status;
    eider_dory2_flash::dory2_flash_split_kernel<<<
        dim3(1, splits, kvheads),
        Dory2FlashTraits::kNThreads,
        Dory2FlashTraits::kSmemSize,
        stream>>>(p);
    eider_dory2_flash::dory2_flash_combine_kernel<<<(qheads + 3) / 4, 128, 0, stream>>>(p);
    return cudaGetLastError();
}

extern "C" int infer_dory2_flash_verify(
    void* query,
    void* key,
    void* value,
    void* output,
    float* scratch,
    int* key_length,
    int rows,
    int capacity,
    int qheads,
    int kvheads,
    int splits,
    cudaStream_t stream
) {
    flash::Flash_fwd_params p{};
    p.q_ptr = query;
    p.k_ptr = key;
    p.v_ptr = value;
    p.o_ptr = output;
    p.oaccum_ptr = scratch;
    p.softmax_lseaccum_ptr = scratch + int64_t(splits) * qheads * rows * 128;
    p.softmax_lse_ptr = scratch + int64_t(splits) * qheads * rows * 129;
    p.seqused_k = key_length;
    p.b = 1;
    p.h = qheads;
    p.h_k = kvheads;
    p.h_h_k_ratio = qheads / kvheads;
    p.d = p.d_rounded = 128;
    p.seqlen_q = p.total_q = rows;
    p.seqlen_k = capacity;
    p.seqlen_q_rounded = (rows + 127) / 128 * 128;
    p.seqlen_k_rounded = (capacity + 127) / 128 * 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.q_row_stride = p.o_row_stride = qheads * 128;
    p.k_row_stride = p.v_row_stride = kvheads * 128;
    p.q_batch_stride = p.o_batch_stride = int64_t(rows) * qheads * 128;
    p.k_batch_stride = p.v_batch_stride = int64_t(capacity) * kvheads * 128;
    p.scale_softmax = 0.08838834764831843f;
    p.scale_softmax_log2 = 0.1275174238867731f;
    p.p_dropout = 1.f;
    p.rp_dropout = 1.f;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.is_bf16 = true;
    p.is_causal = true;
    p.window_size_left = -1;
    p.window_size_right = 0;
    p.num_splits = splits;

    static const cudaError_t status = cudaFuncSetAttribute(
        eider_dory2_flash::dory2_flash_split_causal_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        Dory2FlashTraits::kSmemSize
    );
    if (status != cudaSuccess) return status;
    eider_dory2_flash::dory2_flash_split_causal_kernel<<<
        dim3((rows + 63) / 64, splits, qheads),
        Dory2FlashTraits::kNThreads,
        Dory2FlashTraits::kSmemSize,
        stream>>>(p);
    eider_dory2_flash::dory2_flash_combine_kernel<<<(qheads * rows + 3) / 4, 128, 0, stream>>>(p);
    return cudaGetLastError();
}
