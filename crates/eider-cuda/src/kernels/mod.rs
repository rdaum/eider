//! CUDA-backed operation families used by the inference layers.

#[cfg(feature = "cuda-oxide")]
pub(crate) mod core_oxide;
pub(crate) mod deepseek4;
pub(crate) mod dory;
pub mod dory2;
pub(crate) mod gemma4_attention;
pub(crate) mod ggml_blocks;
pub mod inkling2;
pub(crate) mod lfm2;
pub mod lfm3;
pub mod lilicorr;
pub(crate) mod non_gemm;
pub(crate) mod qwen36_gdn;
#[cfg(feature = "cuda-oxide")]
pub(crate) mod qwen36_gdn_oxide;
#[cfg(test)]
mod qwen36_gdn_reference;
pub(crate) mod qwen38;
#[cfg(feature = "cuda-oxide")]
pub(crate) mod qwen38_oxide;
pub(crate) mod sink_attention;
pub(crate) mod sm121_w4a16;
#[cfg(feature = "cuda-oxide")]
pub(crate) mod sm121_w4a16_oxide;
#[cfg(feature = "cuda-oxide")]
pub(crate) mod sm121_w4a4_oxide;
pub(crate) mod sm12x_kv_cache;
#[cfg(feature = "cuda-oxide")]
pub(crate) mod sm12x_kv_cache_oxide;
pub(crate) mod sm12x_mma;
#[cfg(feature = "cuda-oxide")]
pub(crate) mod w4a16_matvec_oxide;

pub(crate) mod nemotron3_ssd;
pub mod nemotron_decision;
