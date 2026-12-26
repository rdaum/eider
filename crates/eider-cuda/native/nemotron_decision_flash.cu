// Native FlashAttention-2 forward only: BF16, head dimension 128, non-causal
// bidirectional varlen and paged shared-state attention for Nemotron Decision.
#define FLASHATTENTION_DISABLE_DROPOUT
#include "vendor/flash-attention/flash.h"
#include "vendor/flash-attention/flash_fwd_kernel.h"

using NemotronDecisionFlashTraits =
    Flash_fwd_kernel_traits<128, 64, 64, 4, false, false, cutlass::bfloat16_t>;

namespace eider_nemotron_decision_flash {

__global__ void varlen_bidir_kernel(
    const __grid_constant__ flash::Flash_fwd_params params) {
    flash::compute_attn<
        NemotronDecisionFlashTraits,
        /*Is_dropout=*/false,
        /*Is_causal=*/false,
        /*Is_local=*/false,
        /*Has_alibi=*/false,
        /*Is_even_MN=*/false,
        /*Is_even_K=*/true,
        /*Is_softcap=*/false,
        /*Return_softmax=*/false>(params);
}

__global__ void paged_bidir_kernel(
    const __grid_constant__ flash::Flash_fwd_params params) {
    flash::compute_attn_splitkv<
        NemotronDecisionFlashTraits,
        /*Is_causal=*/false,
        /*Is_local=*/false,
        /*Has_alibi=*/false,
        /*Is_even_MN=*/false,
        /*Is_even_K=*/true,
        /*Is_softcap=*/false,
        /*Split=*/false,
        /*Append_KV=*/false>(params);
}

}  // namespace eider_nemotron_decision_flash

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
    cudaStream_t stream) {
    flash::Flash_fwd_params p{};
    p.q_ptr = query;
    p.k_ptr = key;
    p.v_ptr = value;
    p.o_ptr = output;
    p.softmax_lse_ptr = lse;
    p.cu_seqlens_q = cu_seqlens;
    p.cu_seqlens_k = cu_seqlens;
    p.is_seqlens_k_cumulative = true;
    p.b = batch;
    p.h = qheads;
    p.h_k = kvheads;
    p.h_h_k_ratio = qheads / kvheads;
    p.d = p.d_rounded = 128;
    p.seqlen_q = max_seqlen;
    p.seqlen_k = max_seqlen;
    p.total_q = total_tokens;
    p.seqlen_q_rounded = (max_seqlen + 127) / 128 * 128;
    p.seqlen_k_rounded = (max_seqlen + 127) / 128 * 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.q_row_stride = p.o_row_stride = qheads * 128;
    p.k_row_stride = p.v_row_stride = kvheads * 128;
    // 1 / sqrt(128) and (1 / sqrt(128)) * log2(e)
    p.scale_softmax = 0.08838834764831845f;
    p.scale_softmax_log2 = 0.12751742388661977f;
    p.p_dropout = 1.f;
    p.rp_dropout = 1.f;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.is_bf16 = true;
    p.is_causal = false;
    p.unpadded_lse = true;
    p.window_size_left = -1;
    p.window_size_right = -1;

    static const cudaError_t status = cudaFuncSetAttribute(
        eider_nemotron_decision_flash::varlen_bidir_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        NemotronDecisionFlashTraits::kSmemSize);
    if (status != cudaSuccess) {
        return status;
    }
    eider_nemotron_decision_flash::varlen_bidir_kernel<<<
        dim3((max_seqlen + 63) / 64, batch, qheads),
        NemotronDecisionFlashTraits::kNThreads,
        NemotronDecisionFlashTraits::kSmemSize,
        stream>>>(p);
    return cudaGetLastError();
}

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
    cudaStream_t stream) {
    flash::Flash_fwd_params p{};
    p.q_ptr = query;
    p.k_ptr = key;
    p.v_ptr = value;
    p.o_ptr = output;
    p.softmax_lse_ptr = lse;
    p.cu_seqlens_q = offsets;
    p.seqused_k = lengths;
    p.block_table = pages;
    p.block_table_batch_stride = page_stride;
    p.page_block_size = 64;
    p.b = branches;
    p.h = qheads;
    p.h_k = kvheads;
    p.h_h_k_ratio = qheads / kvheads;
    p.d = p.d_rounded = 128;
    p.seqlen_q = max_rows;
    p.total_q = rows;
    p.seqlen_k = page_stride * 64;
    p.seqlen_q_rounded = (max_rows + 127) / 128 * 128;
    p.seqlen_k_rounded = (p.seqlen_k + 127) / 128 * 128;
    p.q_head_stride = p.k_head_stride = p.v_head_stride = p.o_head_stride = 128;
    p.q_row_stride = p.o_row_stride = qheads * 128;
    p.k_row_stride = p.v_row_stride = kvheads * 128;
    p.k_batch_stride = p.v_batch_stride = int64_t(64) * kvheads * 128;
    p.scale_softmax = 0.08838834764831845f;
    p.scale_softmax_log2 = 0.12751742388661977f;
    p.p_dropout = 1.f;
    p.rp_dropout = 1.f;
    p.scale_softmax_rp_dropout = p.scale_softmax;
    p.is_bf16 = true;
    p.is_causal = false;
    p.unpadded_lse = true;
    p.window_size_left = -1;
    p.window_size_right = -1;

    static const cudaError_t status = cudaFuncSetAttribute(
        eider_nemotron_decision_flash::paged_bidir_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        NemotronDecisionFlashTraits::kSmemSize);
    if (status != cudaSuccess) {
        return status;
    }
    eider_nemotron_decision_flash::paged_bidir_kernel<<<
        dim3((max_rows + 63) / 64, branches, qheads),
        NemotronDecisionFlashTraits::kNThreads,
        NemotronDecisionFlashTraits::kSmemSize,
        stream>>>(p);
    return cudaGetLastError();
}
