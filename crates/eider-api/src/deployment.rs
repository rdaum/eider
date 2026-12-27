//! Supported-model resolution and immutable Hugging Face snapshot handling.

use eider_inference::nemotron_decision::NEMOTRON_DECISION_ARCHITECTURE;
use eider_inference::nemotron3::{NEMOTRON_OMNI_ARCHITECTURE, Nemotron3Manifest};
use fs2::available_space;
use futures::StreamExt;
use hf_hub::progress::{DownloadEvent, ProgressEvent, ProgressHandler};
use hf_hub::repository::RepoTreeEntry;
use hf_hub::{HFClient, split_id};
use serde::Deserialize;
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tracing::{info, warn};

use crate::metrics::metrics as server_metrics;

const MUSE_DFLASH_REPOSITORY: &str = "meta-models/Muse-Glimmer-30B-GGUF";
const MUSE_DFLASH_REVISION: &str = "93769bc7ab5ad1e9cd22d857e3138cf5d977ae81";
const MUSE_DFLASH_FILE: &str = "dflash-kquant.gguf";
const QWEN38_DFLASH2_REPOSITORY: &str = "z-lab/Qwen3.8-27B-DFlash2";
const QWEN38_DFLASH2_REVISION: &str = "50307d4c4cde6860d4eee73e2547cd786fe8e8a4";
const FLINT_TOKENIZER_REVISION: &str = "2a247be0c0aec895ccb0ac7ca92229ec6df37288";

/// A reviewed model available through the `eider-serve` catalogue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ModelSpec {
    pub id: &'static str,
    pub repository: &'static str,
    pub revision: &'static str,
    pub model_type: &'static str,
    pub artifact_kind: ArtifactKind,
    pub artifact_estimate_bytes: u64,
    pub defaults: ServingDefaults,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ArtifactKind {
    None,
    Qwen36Experts,
    Qwen38Weights,
    Step37Experts,
    LagunaExperts,
    Deepseek4Experts,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ServingDefaults {
    pub served_model_name: &'static str,
    pub max_context_tokens: usize,
    pub prefill_token_capacity: usize,
    pub step_expert_capacity: usize,
}

fn default_speculative_drafts(model_type: &str) -> usize {
    match model_type {
        "qwen3_8_flash_next" => 1,
        // Dory 2.0 self-speculates with its own weights at draft_loops=1.
        "dory2" => 3,
        // Inkling's verification reads every routed expert of its rows, so
        // short DSpark blocks maximize throughput.
        "inkling2_loop" => 4,
        _ => 0,
    }
}

fn default_max_active_sequences(model_type: &str) -> usize {
    match model_type {
        "flint" | "dory2" | "inkling2_loop" | "nemotron_decision" => 1,
        "gemma4" => 4,
        _ => 8,
    }
}

const CATALOGUE: &[ModelSpec] = &[
    ModelSpec {
        id: "flint-nvfp4",
        repository: "RecursiveSI/flint-nvfp4-gguf",
        revision: "6ec43e19b565fc8d560e2d04985d7724f20673bf",
        model_type: "flint",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-flint",
            max_context_tokens: 32_768,
            prefill_token_capacity: 256,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "dory1.0-4b-nvfp4",
        repository: "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-NVFP4",
        revision: "41f02335e1a1ad3289b8b32485e2265cbe97cfdf",
        model_type: "dory",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-dory1.0-4b",
            max_context_tokens: 262_144,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "dory2.0-4b-nvfp4",
        repository: "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4",
        revision: "f022d0a377748caa0442ee6b008d2b7f1113a7d2",
        model_type: "dory2",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-dory2.0-4b",
            max_context_tokens: 262_144,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "inkling-2-mini-text",
        repository: "thinkingmachines/Inkling-2-Mini",
        revision: "ed40e7da625f594fc9c4990f5f66be24873c22d7",
        model_type: "inkling2_loop",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-inkling2-mini-text",
            max_context_tokens: 262_144,
            prefill_token_capacity: 1_024,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "lfm3-1.7b-nvfp4",
        repository: "LiquidAI/LFM3-1.7B-NVFP4",
        revision: "b30025bbbbcbf62f6c110b40d51d36af6579f6a2",
        model_type: "lfm3",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-lfm3-1.7b",
            max_context_tokens: 32_768,
            prefill_token_capacity: 256,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "lfm2.5-24b-a2b-nvfp4",
        repository: "infinity-ai-institute/LFM2.5-24B-A2B-NVFP4",
        revision: "2d61270a276c320af204143d3d73e524f9ef44d2",
        model_type: "lfm2_moe",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-lfm2.5-24b-a2b",
            max_context_tokens: 32_768,
            prefill_token_capacity: 1_024,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "bitnet-b1.58-2b-4t",
        repository: "microsoft/bitnet-b1.58-2B-4T",
        revision: "04c3b9ad9361b824064a1f25ea60a8be9599b127",
        model_type: "bitnet",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-bitnet-b1.58-2b",
            max_context_tokens: 4_096,
            prefill_token_capacity: 256,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "muse-glimmer-30b-nvfp4",
        repository: "Inferact/Muse-Glimmer-30B-NVFP4-W4A4",
        revision: "d35cb79050f419c457611b1cee5c5d15b176f285",
        model_type: "muse_glimmer",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-muse-glimmer-30b",
            max_context_tokens: 131_072,
            prefill_token_capacity: 64,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "ling-3.0-tiny-nvfp4",
        repository: "inclusionAI/Ling-3.0-tiny-fp8",
        revision: "83a95ed0f8923357bf91a5351ad9d5c9d6e7f40e",
        model_type: "bailing_hybrid",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-ling-3.0-tiny",
            max_context_tokens: 4_096,
            prefill_token_capacity: 4,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "qwen3.6-35b-a3b",
        repository: "nvidia/Qwen3.6-35B-A3B-NVFP4",
        revision: "491c2f1ea524c639598bf8fa787a93fed5a6fbce",
        model_type: "qwen3_5_moe",
        artifact_kind: ArtifactKind::Qwen36Experts,
        artifact_estimate_bytes: 6 << 30,
        defaults: ServingDefaults {
            served_model_name: "eider-qwen3.6",
            max_context_tokens: 32_768,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "ornith-1.5-35b-a3b",
        repository: "ornith-ai/Ornith-1.5-35B-A3B-NVFP4",
        revision: "0f0b1b59b879ccde1353e6ebd0fb10c204d4c544",
        model_type: "qwen3_5_moe",
        artifact_kind: ArtifactKind::Qwen36Experts,
        artifact_estimate_bytes: 20 << 30,
        defaults: ServingDefaults {
            served_model_name: "eider-ornith-1.5-35b-a3b",
            max_context_tokens: 262_144,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "qwen3.8-27b",
        repository: "unsloth/Qwen3.8-27B-NVFP4",
        revision: "7d6f8d4d72f56b92b3cdbf22f156b90e1bab0108",
        model_type: "qwen3_5",
        artifact_kind: ArtifactKind::Qwen38Weights,
        artifact_estimate_bytes: 16 << 30,
        defaults: ServingDefaults {
            served_model_name: "eider-qwen3.8",
            max_context_tokens: 32_768,
            prefill_token_capacity: 1_024,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "qwen3.8-flash-next",
        repository: "Inferact/Qwen3.8-Flash-Next-NVFP4",
        revision: "129972269565f7f4f664fdf8dd42268d3bbda9fd",
        model_type: "qwen3_8_flash_next",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-qwen3.8-flash-next",
            max_context_tokens: 262_144,
            prefill_token_capacity: 512,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "agents-a1",
        repository: "r0b0tlab/Agents-A1-NVFP4",
        revision: "68a7ff18c006927cbf3a97f76f293452ca14e016",
        model_type: "qwen3_5_moe",
        artifact_kind: ArtifactKind::Qwen36Experts,
        artifact_estimate_bytes: 6 << 30,
        defaults: ServingDefaults {
            served_model_name: "eider-agents-a1",
            max_context_tokens: 262_144,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "laguna-s-2.1",
        repository: "poolside/Laguna-S-2.1-NVFP4",
        revision: "07614121b31898586430f189d27a25a0be310843",
        model_type: "laguna",
        artifact_kind: ArtifactKind::LagunaExperts,
        artifact_estimate_bytes: 20 << 30,
        defaults: ServingDefaults {
            served_model_name: "eider-laguna-s-2.1",
            max_context_tokens: 262_144,
            prefill_token_capacity: 4_096,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "step-3.7-flash",
        repository: "stepfun-ai/Step-3.7-Flash-NVFP4",
        revision: "4275532ffd9a9496ff36b7a2dc4a9db1048da438",
        model_type: "step3p7",
        artifact_kind: ArtifactKind::Step37Experts,
        artifact_estimate_bytes: 110 << 30,
        defaults: ServingDefaults {
            served_model_name: "eider-step3.7",
            max_context_tokens: 32_768,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
    // Gemma 4 arrived after the original deployment proposal. Keep both the
    // NVIDIA NVFP4 checkpoint and its upstream BF16 source explicit: their
    // weight formats differ, but both are validated by the Gemma 4 loader.
    ModelSpec {
        id: "gemma-4-26b-a4b-nvfp4",
        repository: "nvidia/Gemma-4-26B-A4B-NVFP4",
        revision: "a19cfe00be84568a6867111c9a68c9c44fdcffe6",
        model_type: "gemma4",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-gemma4-26b",
            max_context_tokens: 65_536,
            prefill_token_capacity: 1_536,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "gemma-4-26b-a4b-it",
        repository: "google/gemma-4-26B-A4B-it",
        revision: "01e5b3ee840d3a9e0b0b493c593e85398a30ef75",
        model_type: "gemma4",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-gemma4-26b",
            max_context_tokens: 65_536,
            prefill_token_capacity: 1_536,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "nemotron-3.5-decision-8b-nvfp4",
        repository: "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4",
        revision: "0fd7092f83574b762c23aef162fe79b1c651b368",
        model_type: "nemotron_decision",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-nemotron3.5-decision-8b",
            max_context_tokens: 131_072,
            prefill_token_capacity: 4_096,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "nemotron-3-puzzle-75b-a9b",
        repository: "nvidia/NVIDIA-Nemotron-Labs-3-Puzzle-75B-A9B-NVFP4",
        revision: "1d370e47fbc56d1019a471c2339663cdbbb5236f",
        model_type: "nemotron_h_puzzle",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-nemotron3-puzzle",
            max_context_tokens: 262_144,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
    ModelSpec {
        id: "nemotron-3-super-120b-a12b",
        repository: "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4",
        revision: "4f0cf9daaeb7a4d5e23f80a00e7ed15f0e03caf6",
        model_type: "nemotron_h",
        artifact_kind: ArtifactKind::None,
        artifact_estimate_bytes: 0,
        defaults: ServingDefaults {
            served_model_name: "eider-nemotron3-super",
            max_context_tokens: 262_144,
            prefill_token_capacity: 2_048,
            step_expert_capacity: 240,
        },
    },
];

#[derive(Clone, Debug)]
pub struct ResolvedModel {
    pub checkpoint_dir: PathBuf,
    pub artifact_dir: PathBuf,
    pub dflash_gguf: Option<PathBuf>,
    pub dflash2_dir: Option<PathBuf>,
    pub identity: String,
    pub defaults: ServingDefaults,
    pub default_max_active_sequences: usize,
    pub default_speculative_drafts: usize,
    pub preparation: ArtifactKind,
}

#[derive(Deserialize)]
struct CheckpointConfig {
    model_type: String,
    #[serde(default)]
    architectures: Option<Vec<String>>,
}

/// All reviewed models available through Eider's built-in catalogue.
pub fn catalogue_models() -> &'static [ModelSpec] {
    CATALOGUE
}

pub fn catalogue_model(id: &str) -> Result<&'static ModelSpec, String> {
    CATALOGUE.iter().find(|spec| spec.id == id).ok_or_else(|| {
        let supported = CATALOGUE
            .iter()
            .map(|spec| spec.id)
            .collect::<Vec<_>>()
            .join(", ");
        format!("unsupported model {id:?}; supported models: {supported}")
    })
}

pub async fn resolve_catalogue_model(id: &str, offline: bool) -> Result<ResolvedModel, String> {
    server_metrics().model_resolutions.inc();
    let spec = catalogue_model(id)?;
    if spec.model_type == "flint" {
        return resolve_flint(spec, offline).await;
    }
    let (owner, name) = split_id(spec.repository);
    let client =
        HFClient::new().map_err(|error| format!("configure Hugging Face client: {error}"))?;
    let repository = client.model(owner, name);
    let artifact_dir = artifact_dir(spec.repository, spec.revision, spec.artifact_kind)?;
    let metadata_root = fetch_metadata_root(&repository, spec, offline).await?;
    validate_checkpoint(&metadata_root, spec.model_type)?;
    if !matches!(
        spec.model_type,
        "bitnet" | "dory" | "lfm3" | "nemotron_decision"
    ) {
        validate_weight_index(&metadata_root)?;
    }
    if !offline {
        preflight_download(&repository, spec, &artifact_dir).await?;
    }
    let checkpoint_dir = repository
        .snapshot_download()
        .revision(spec.revision)
        .allow_patterns(vec![
            "config.json".to_string(),
            "decision.json".to_string(),
            "decision_template.jinja".to_string(),
            "generation_config.json".to_string(),
            "tokenizer.json".to_string(),
            "tokenizer_config.json".to_string(),
            "chat_template.jinja".to_string(),
            "quantization_allocation.json".to_string(),
            "model.safetensors.index.json".to_string(),
            "*.safetensors".to_string(),
        ])
        .local_files_only(offline)
        .progress(DeploymentProgress {
            model: spec.id,
            last_progress: Mutex::new(None),
        })
        .send()
        .await
        .map_err(|error| {
            if offline {
                format!(
                    "offline snapshot for {id} ({}) at {} is incomplete: {error}",
                    spec.repository, spec.revision
                )
            } else {
                format!(
                    "resolve {id} ({}) at {}: {error}",
                    spec.repository, spec.revision
                )
            }
        })?;
    validate_checkpoint(&checkpoint_dir, spec.model_type)?;
    validate_runtime_files(&checkpoint_dir, spec.model_type)?;
    let dflash_gguf = if spec.model_type == "muse_glimmer" {
        Some(resolve_muse_dflash(offline).await?)
    } else {
        None
    };
    let dflash2_dir = if spec.id == "qwen3.8-27b" {
        Some(resolve_qwen38_dflash2(offline).await?)
    } else {
        None
    };
    info!(
        model = spec.id,
        repository = spec.repository,
        revision = spec.revision,
        checkpoint_dir = %checkpoint_dir.display(),
        artifact_dir = %artifact_dir.display(),
        "resolved catalogue model"
    );
    Ok(ResolvedModel {
        checkpoint_dir,
        artifact_dir,
        dflash_gguf,
        dflash2_dir,
        identity: format!("{}@{}", spec.id, spec.revision),
        defaults: spec.defaults,
        default_max_active_sequences: default_max_active_sequences(spec.model_type),
        default_speculative_drafts: default_speculative_drafts(spec.model_type),
        preparation: spec.artifact_kind,
    })
}

async fn resolve_qwen38_dflash2(offline: bool) -> Result<PathBuf, String> {
    let (owner, name) = split_id(QWEN38_DFLASH2_REPOSITORY);
    let client =
        HFClient::new().map_err(|error| format!("configure Hugging Face client: {error}"))?;
    client
        .model(owner, name)
        .snapshot_download()
        .revision(QWEN38_DFLASH2_REVISION)
        .allow_patterns(vec![
            "config.json".to_string(),
            "model.safetensors.index.json".to_string(),
            "*.safetensors".to_string(),
        ])
        .local_files_only(offline)
        .send()
        .await
        .map_err(|error| {
            format!("resolve {QWEN38_DFLASH2_REPOSITORY}@{QWEN38_DFLASH2_REVISION}: {error}")
        })
}

async fn resolve_flint(spec: &ModelSpec, offline: bool) -> Result<ResolvedModel, String> {
    let client = HFClient::new().map_err(|e| format!("configure Hugging Face client: {e}"))?;
    let (owner, name) = split_id(spec.repository);
    let repository = client.model(owner, name);
    let artifact_dir = artifact_dir(spec.repository, spec.revision, spec.artifact_kind)?;
    if !offline {
        preflight_download(&repository, spec, &artifact_dir).await?;
    }
    let gguf = repository
        .download_file()
        .filename("flint-nvfp4.gguf")
        .revision(spec.revision)
        .local_files_only(offline)
        .send()
        .await
        .map_err(|e| format!("resolve Flint weights: {e}"))?;
    let files = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "chat_template.jinja",
    ];
    let metadata = client
        .model("RecursiveSI", "flint")
        .snapshot_download()
        .revision(FLINT_TOKENIZER_REVISION)
        .allow_patterns(files.iter().map(|s| (*s).to_string()).collect::<Vec<_>>())
        .local_files_only(offline)
        .send()
        .await
        .map_err(|e| format!("resolve Flint tokenizer and configuration: {e}"))?;
    // Compose two immutable snapshots below the Eider cache. Never add files to
    // either Hugging Face snapshot.
    let checkpoint_dir = artifact_dir.join(format!("runtime-{FLINT_TOKENIZER_REVISION}"));
    std::fs::create_dir_all(&checkpoint_dir)
        .map_err(|e| format!("create Flint runtime directory: {e}"))?;
    for (name, source) in files
        .iter()
        .map(|&name| (name, metadata.join(name)))
        .chain(std::iter::once(("flint-nvfp4.gguf", gguf)))
    {
        let target = checkpoint_dir.join(name);
        match std::os::unix::fs::symlink(&source, &target) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                if std::fs::read_link(&target).map_err(|e| e.to_string())? != source {
                    return Err(format!(
                        "Flint runtime link {} points at a different snapshot",
                        target.display()
                    ));
                }
            }
            Err(error) => return Err(format!("link {}: {error}", target.display())),
        }
    }
    validate_checkpoint(&checkpoint_dir, "flint")?;
    validate_runtime_files(&checkpoint_dir, "flint")?;
    info!(model = spec.id, checkpoint_dir = %checkpoint_dir.display(), "resolved catalogue model");
    Ok(ResolvedModel {
        checkpoint_dir,
        artifact_dir,
        dflash_gguf: None,
        dflash2_dir: None,
        identity: format!("{}@{}+{FLINT_TOKENIZER_REVISION}", spec.id, spec.revision),
        defaults: spec.defaults,
        default_max_active_sequences: 1,
        default_speculative_drafts: 0,
        preparation: ArtifactKind::None,
    })
}

async fn resolve_muse_dflash(offline: bool) -> Result<PathBuf, String> {
    let (owner, name) = split_id(MUSE_DFLASH_REPOSITORY);
    let client =
        HFClient::new().map_err(|error| format!("configure Hugging Face client: {error}"))?;
    let repository = client.model(owner, name);
    let path = repository
        .download_file()
        .filename(MUSE_DFLASH_FILE)
        .revision(MUSE_DFLASH_REVISION)
        .local_files_only(offline)
        .send()
        .await
        .map_err(|error| {
            if offline {
                format!(
                    "offline DFlash companion {} at {} is incomplete: {error}",
                    MUSE_DFLASH_REPOSITORY, MUSE_DFLASH_REVISION
                )
            } else {
                format!(
                    "resolve DFlash companion {} at {}: {error}",
                    MUSE_DFLASH_REPOSITORY, MUSE_DFLASH_REVISION
                )
            }
        })?;
    info!(
        repository = MUSE_DFLASH_REPOSITORY,
        revision = MUSE_DFLASH_REVISION,
        gguf = %path.display(),
        "resolved Muse Glimmer DFlash companion"
    );
    Ok(path)
}

async fn fetch_metadata_root(
    repository: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    spec: &ModelSpec,
    offline: bool,
) -> Result<PathBuf, String> {
    let config = repository
        .download_file()
        .filename("config.json")
        .revision(spec.revision)
        .local_files_only(offline)
        .send()
        .await
        .map_err(|error| {
            format!(
                "fetch config for {} at {}: {error}",
                spec.repository, spec.revision
            )
        })?;
    if !matches!(
        spec.model_type,
        "bitnet" | "dory" | "lfm3" | "nemotron_decision"
    ) {
        repository
            .download_file()
            .filename("model.safetensors.index.json")
            .revision(spec.revision)
            .local_files_only(offline)
            .send()
            .await
            .map_err(|error| {
                format!(
                    "fetch safetensors index for {} at {}: {error}",
                    spec.repository, spec.revision
                )
            })?;
    }
    config.parent().map(Path::to_path_buf).ok_or_else(|| {
        format!(
            "Hugging Face returned config path without a snapshot root: {}",
            config.display()
        )
    })
}

async fn preflight_download(
    repository: &hf_hub::HFRepository<hf_hub::RepoTypeModel>,
    spec: &ModelSpec,
    artifact_dir: &Path,
) -> Result<(), String> {
    let stream = repository
        .list_tree()
        .revision(spec.revision)
        .recursive(true)
        .send()
        .map_err(|error| format!("list {} at {}: {error}", spec.repository, spec.revision))?;
    let mut stream = Box::pin(stream);
    let mut checkpoint_bytes = 0u64;
    while let Some(entry) = stream.next().await {
        let entry = entry
            .map_err(|error| format!("list {} at {}: {error}", spec.repository, spec.revision))?;
        let RepoTreeEntry::File { path, size, .. } = entry else {
            continue;
        };
        if required_snapshot_path(&path) {
            checkpoint_bytes = checkpoint_bytes
                .checked_add(size)
                .ok_or_else(|| format!("checkpoint size overflows u64 for {}", spec.repository))?;
        }
    }
    if checkpoint_bytes == 0 {
        return Err(format!(
            "{} at {} has no supported checkpoint files",
            spec.repository, spec.revision
        ));
    }
    ensure_space(
        &hf_hub::resolve_cache_dir(),
        checkpoint_bytes,
        "Hugging Face snapshot",
    )?;
    ensure_space(
        artifact_dir,
        spec.artifact_estimate_bytes,
        "Eider artifacts",
    )?;
    info!(
        model = spec.id,
        checkpoint_gib = checkpoint_bytes as f64 / (1u64 << 30) as f64,
        artifact_gib = spec.artifact_estimate_bytes as f64 / (1u64 << 30) as f64,
        "completed deployment disk-space preflight"
    );
    Ok(())
}

fn required_snapshot_path(path: &str) -> bool {
    matches!(
        path,
        "config.json"
            | "decision.json"
            | "decision_template.jinja"
            | "generation_config.json"
            | "tokenizer.json"
            | "tokenizer_config.json"
            | "chat_template.jinja"
            | "model.safetensors.index.json"
            | "flint-nvfp4.gguf"
    ) || path.ends_with(".safetensors")
}

fn ensure_space(path: &Path, required_bytes: u64, purpose: &str) -> Result<(), String> {
    if required_bytes == 0 {
        return Ok(());
    }
    let filesystem_path = existing_parent(path)?;
    let available = available_space(&filesystem_path).map_err(|error| {
        format!(
            "inspect available space at {}: {error}",
            filesystem_path.display()
        )
    })?;
    if available < required_bytes {
        return Err(format!(
            "insufficient space for {purpose}: need {:.1} GiB, have {:.1} GiB on {}",
            required_bytes as f64 / (1u64 << 30) as f64,
            available as f64 / (1u64 << 30) as f64,
            filesystem_path.display(),
        ));
    }
    Ok(())
}

fn existing_parent(path: &Path) -> Result<PathBuf, String> {
    let mut path = path.to_path_buf();
    while !path.exists() {
        if !path.pop() {
            return Err(format!("no existing parent for {}", path.display()));
        }
    }
    Ok(path)
}

struct DeploymentProgress {
    model: &'static str,
    last_progress: Mutex<Option<Instant>>,
}

impl ProgressHandler for DeploymentProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        match event {
            ProgressEvent::Download(DownloadEvent::Start {
                total_files,
                total_bytes,
            }) => {
                server_metrics()
                    .model_download_bytes
                    .add(*total_bytes as isize);
                info!(
                    model = self.model,
                    total_files, total_bytes, "starting model download"
                )
            }
            ProgressEvent::Download(DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                bytes_per_sec,
            }) => {
                let Ok(mut last_progress) = self.last_progress.lock() else {
                    return;
                };
                let now = Instant::now();
                if last_progress
                    .is_some_and(|last| now.duration_since(last) < Duration::from_secs(5))
                {
                    return;
                }
                *last_progress = Some(now);
                info!(
                    model = self.model,
                    bytes_completed, total_bytes, bytes_per_sec, "downloading model"
                );
            }
            ProgressEvent::Download(DownloadEvent::Complete) => {
                info!(model = self.model, "model download complete")
            }
            ProgressEvent::Download(DownloadEvent::Progress { files }) => {
                for file in files {
                    if file.status == hf_hub::progress::FileStatus::Complete {
                        info!(model = self.model, file = %file.filename, bytes = file.total_bytes, "downloaded model file");
                    }
                }
            }
            ProgressEvent::Upload(_) => warn!(
                model = self.model,
                "unexpected upload progress during model resolution"
            ),
        }
    }
}

pub fn resolve_local_model(model_dir: impl Into<PathBuf>) -> Result<ResolvedModel, String> {
    let checkpoint_dir = model_dir.into();
    if !checkpoint_dir.is_dir() {
        return Err(format!(
            "local model directory does not exist: {}",
            checkpoint_dir.display()
        ));
    }
    let model_type = checkpoint_model_type(&checkpoint_dir)?;
    if !matches!(
        model_type.as_str(),
        "flint"
            | "inkling2_loop"
            | "bitnet"
            | "dory"
            | "dory2"
            | "lfm2_moe"
            | "lfm3"
            | "bailing_hybrid"
            | "muse_glimmer"
            | "bonsai"
            | "qwen3_5"
            | "qwen3_5_moe"
            | "qwen3_8_flash_next"
            | "step3p7"
            | "nemotron_h"
            | "nemotron_h_puzzle"
            | "nemotron_decision"
            | "gemma4"
            | "laguna"
            | "deepseek_v4"
    ) {
        return Err(format!(
            "unsupported model_type {model_type:?} in {}",
            checkpoint_dir.join("config.json").display()
        ));
    }
    validate_runtime_files(&checkpoint_dir, &model_type)?;
    let artifact_dir = local_artifact_dir(&checkpoint_dir, &model_type)?;
    Ok(ResolvedModel {
        checkpoint_dir,
        artifact_dir,
        dflash_gguf: None,
        dflash2_dir: None,
        identity: format!("local-{model_type}"),
        defaults: ServingDefaults {
            served_model_name: "eider-local",
            max_context_tokens: match model_type.as_str() {
                "bitnet" => 4_096,
                "bailing_hybrid" => 4_096,
                "bonsai" => 65_536,
                "qwen3_8_flash_next" | "dory" | "dory2" => 262_144,
                "nemotron_decision" => 131_072,
                _ => 32_768,
            },
            prefill_token_capacity: match model_type.as_str() {
                "flint" => 256,
                "dory" | "dory2" => 2_048,
                "nemotron_decision" => 4_096,
                "lfm2_moe" => 1_024,
                "lfm3" => 256,
                "bailing_hybrid" => 4,
                "bonsai" => 256,
                "qwen3_8_flash_next" => 512,
                _ => 2_048,
            },
            step_expert_capacity: 240,
        },
        default_max_active_sequences: default_max_active_sequences(&model_type),
        default_speculative_drafts: default_speculative_drafts(&model_type),
        preparation: match model_type.as_str() {
            "qwen3_5_moe" => ArtifactKind::Qwen36Experts,
            "qwen3_5" => ArtifactKind::Qwen38Weights,
            "step3p7" => ArtifactKind::Step37Experts,
            "laguna" => ArtifactKind::LagunaExperts,
            "deepseek_v4" => ArtifactKind::Deepseek4Experts,
            _ => ArtifactKind::None,
        },
    })
}

fn validate_checkpoint(checkpoint_dir: &Path, expected_model_type: &str) -> Result<(), String> {
    let actual = checkpoint_model_type(checkpoint_dir)?;
    if actual != expected_model_type {
        return Err(format!(
            "checkpoint {} has model_type {actual:?}; catalogue requires {expected_model_type:?}",
            checkpoint_dir.display()
        ));
    }
    Ok(())
}

fn checkpoint_model_type(checkpoint_dir: &Path) -> Result<String, String> {
    let path = checkpoint_dir.join("config.json");
    let contents = std::fs::read_to_string(&path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    let config: CheckpointConfig = serde_json::from_str(&contents)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    if config
        .architectures
        .iter()
        .flatten()
        .any(|name| name == NEMOTRON_OMNI_ARCHITECTURE)
    {
        Nemotron3Manifest::from_config_str(&contents).map_err(|error| error.to_string())?;
        return Ok("nemotron_h".to_string());
    }
    if config
        .architectures
        .iter()
        .flatten()
        .any(|name| name == NEMOTRON_DECISION_ARCHITECTURE)
    {
        return Ok("nemotron_decision".to_string());
    }
    Ok(config.model_type)
}

fn validate_weight_index(checkpoint_dir: &Path) -> Result<(), String> {
    let path = checkpoint_dir.join("model.safetensors.index.json");
    if !path.is_file() {
        let single = checkpoint_dir.join("model.safetensors");
        return single.is_file().then_some(()).ok_or_else(|| {
            format!(
                "required checkpoint weights are missing: expected {} or {}",
                path.display(),
                single.display()
            )
        });
    }
    let contents = std::fs::read_to_string(&path)
        .map_err(|error| format!("read {}: {error}", path.display()))?;
    let index: serde_json::Value = serde_json::from_str(&contents)
        .map_err(|error| format!("parse {}: {error}", path.display()))?;
    let Some(weights) = index
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
    else {
        return Err(format!("{} has no object weight_map", path.display()));
    };
    if weights.is_empty() {
        return Err(format!("{} has an empty weight_map", path.display()));
    }
    if weights.values().any(|value| {
        value
            .as_str()
            .is_none_or(|path| !path.ends_with(".safetensors"))
    }) {
        return Err(format!(
            "{} names a non-safetensors weight shard",
            path.display()
        ));
    }
    Ok(())
}

fn validate_runtime_files(checkpoint_dir: &Path, model_type: &str) -> Result<(), String> {
    for filename in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        let path = checkpoint_dir.join(filename);
        if !path.is_file() {
            return Err(format!(
                "required checkpoint file is missing: {}",
                path.display()
            ));
        }
    }
    let standalone_template = checkpoint_dir.join("chat_template.jinja");
    if model_type != "bonsai" && !standalone_template.is_file() {
        let tokenizer_config_path = checkpoint_dir.join("tokenizer_config.json");
        let tokenizer_config = std::fs::read_to_string(&tokenizer_config_path)
            .map_err(|error| format!("read {}: {error}", tokenizer_config_path.display()))?;
        let tokenizer_config: serde_json::Value = serde_json::from_str(&tokenizer_config)
            .map_err(|error| format!("parse {}: {error}", tokenizer_config_path.display()))?;
        if tokenizer_config
            .get("chat_template")
            .and_then(serde_json::Value::as_str)
            .is_none()
        {
            return Err(format!(
                "required chat template is missing: {} and tokenizer_config.json has no string chat_template",
                standalone_template.display()
            ));
        }
    }
    if model_type == "bonsai" {
        let gguf = checkpoint_dir.join("Ternary-Bonsai-8B-Q2_0_g64.gguf");
        if !gguf.is_file() {
            return Err(format!(
                "required Bonsai GGUF is missing: {}",
                gguf.display()
            ));
        }
        return Ok(());
    }
    if model_type == "flint" {
        let path = checkpoint_dir.join("flint-nvfp4.gguf");
        eider_inference::flint::FlintConfig::open(&path).map_err(|e| e.to_string())?;
        return Ok(());
    }
    if model_type == "nemotron_decision" {
        for filename in ["decision.json", "decision_template.jinja"] {
            let path = checkpoint_dir.join(filename);
            if !path.is_file() {
                return Err(format!(
                    "required Nemotron Decision file is missing: {}",
                    path.display()
                ));
            }
        }
    }
    validate_weight_index(checkpoint_dir)?;
    let index_path = checkpoint_dir.join("model.safetensors.index.json");
    if !index_path.is_file() {
        return Ok(());
    }
    let index = std::fs::read_to_string(&index_path)
        .map_err(|error| format!("read weight index in {}: {error}", checkpoint_dir.display()))?;
    let index: serde_json::Value = serde_json::from_str(&index).map_err(|error| {
        format!(
            "parse weight index in {}: {error}",
            checkpoint_dir.display()
        )
    })?;
    let weights = index["weight_map"]
        .as_object()
        .expect("validate_weight_index requires an object weight_map");
    let mut shards = weights
        .values()
        .filter_map(serde_json::Value::as_str)
        .collect::<Vec<_>>();
    shards.sort_unstable();
    shards.dedup();
    for shard in shards {
        let path = checkpoint_dir.join(shard);
        if !path.is_file() {
            return Err(format!(
                "required weight shard is missing: {}",
                path.display()
            ));
        }
    }
    Ok(())
}

fn artifact_dir(repository: &str, revision: &str, kind: ArtifactKind) -> Result<PathBuf, String> {
    let kind = match kind {
        ArtifactKind::None => "none",
        ArtifactKind::Qwen36Experts => "qwen36-experts-v1",
        ArtifactKind::Qwen38Weights => "qwen38-derived-v1",
        ArtifactKind::Step37Experts => "step37-experts-v1",
        ArtifactKind::LagunaExperts => "laguna-experts-v1",
        ArtifactKind::Deepseek4Experts => "deepseek4-experts-nvfp4-v2",
    };
    let root = xdg_cache_home()?;
    Ok(root
        .join("eider/models")
        .join(repository.replace('/', "--"))
        .join(revision)
        .join(kind))
}

fn local_artifact_dir(checkpoint_dir: &Path, model_type: &str) -> Result<PathBuf, String> {
    let canonical = checkpoint_dir
        .canonicalize()
        .unwrap_or_else(|_| checkpoint_dir.to_path_buf());
    let encoded = canonical.to_string_lossy().replace(['/', '\\'], "--");
    artifact_dir(
        &encoded,
        model_type,
        match model_type {
            "qwen3_5_moe" => ArtifactKind::Qwen36Experts,
            "qwen3_5" => ArtifactKind::Qwen38Weights,
            "step3p7" => ArtifactKind::Step37Experts,
            "laguna" => ArtifactKind::LagunaExperts,
            "deepseek_v4" => ArtifactKind::Deepseek4Experts,
            _ => ArtifactKind::None,
        },
    )
}

fn xdg_cache_home() -> Result<PathBuf, String> {
    if let Some(path) = env::var_os("XDG_CACHE_HOME") {
        return Ok(PathBuf::from(path));
    }
    let home = env::var_os("HOME").ok_or("HOME is unset and XDG_CACHE_HOME is not configured")?;
    Ok(PathBuf::from(home).join(".cache"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static NEXT_FIXTURE: AtomicUsize = AtomicUsize::new(1);

    #[test]
    fn inkling_catalogue_pins_text_checkpoint_and_local_architecture() {
        let model = catalogue_model("inkling-2-mini-text").unwrap();
        assert_eq!(model.repository, "thinkingmachines/Inkling-2-Mini");
        assert_eq!(model.revision, "ed40e7da625f594fc9c4990f5f66be24873c22d7");
        assert_eq!(model.defaults.max_context_tokens, 262_144);
        assert_eq!(model.defaults.served_model_name, "eider-inkling2-mini-text");
        assert_eq!(default_max_active_sequences(model.model_type), 1);
        let fixture = CheckpointFixture::new_single("inkling2_loop");
        assert_eq!(
            eider_inference::checkpoint_architecture(&fixture.path()).unwrap(),
            eider_inference::CheckpointArchitecture::Inkling2
        );
        assert_eq!(
            resolve_local_model(fixture.path()).unwrap().preparation,
            ArtifactKind::None
        );
    }

    #[test]
    fn catalogue_pins_flint_weights_and_tokenizer() {
        let model = catalogue_model("flint-nvfp4").unwrap();
        assert_eq!(model.model_type, "flint");
        assert_eq!(model.repository, "RecursiveSI/flint-nvfp4-gguf");
        assert_eq!(model.revision, "6ec43e19b565fc8d560e2d04985d7724f20673bf");
        assert_eq!(
            FLINT_TOKENIZER_REVISION,
            "2a247be0c0aec895ccb0ac7ca92229ec6df37288"
        );
        assert_eq!(model.defaults.served_model_name, "eider-flint");
        assert_eq!(model.defaults.max_context_tokens, 32_768);
        assert_eq!(model.defaults.prefill_token_capacity, 256);
        assert_eq!(default_max_active_sequences(model.model_type), 1);
    }

    #[test]
    fn catalogue_includes_both_supported_gemma4_weight_formats() {
        let nvfp4 = catalogue_model("gemma-4-26b-a4b-nvfp4").unwrap();
        assert_eq!(nvfp4.model_type, "gemma4");
        assert_eq!(nvfp4.defaults.max_context_tokens, 65_536);
        assert_eq!(nvfp4.defaults.prefill_token_capacity, 1_536);
        assert_eq!(default_max_active_sequences(nvfp4.model_type), 4);
        assert_eq!(
            catalogue_model("gemma-4-26b-a4b-it").unwrap().model_type,
            "gemma4"
        );
        assert_eq!(default_max_active_sequences("qwen3_5"), 8);
    }

    #[test]
    fn catalogue_pins_official_bitnet_checkpoint() {
        let model = catalogue_model("bitnet-b1.58-2b-4t").unwrap();
        assert_eq!(model.model_type, "bitnet");
        assert_eq!(model.repository, "microsoft/bitnet-b1.58-2B-4T");
        assert_eq!(model.revision, "04c3b9ad9361b824064a1f25ea60a8be9599b127");
        assert_eq!(model.defaults.max_context_tokens, 4_096);
    }

    #[test]
    fn dory_catalogue_and_single_file_checkpoint_resolve() {
        let spec = catalogue_model("dory1.0-4b-nvfp4").unwrap();
        assert_eq!(spec.model_type, "dory");
        assert_eq!(spec.revision, "41f02335e1a1ad3289b8b32485e2265cbe97cfdf");
        let fixture = CheckpointFixture::new_single("dory");
        let resolved = resolve_local_model(fixture.path()).unwrap();
        assert_eq!(resolved.preparation, ArtifactKind::None);
        assert_eq!(resolved.defaults.max_context_tokens, 262_144);
        assert_eq!(resolved.defaults.prefill_token_capacity, 256);
        assert_eq!(
            eider_inference::checkpoint_architecture(&fixture.path()).unwrap(),
            eider_inference::CheckpointArchitecture::Dory
        );
    }

    #[test]
    fn catalogue_pins_official_lfm3_and_resolves_single_file_checkpoint() {
        let spec = catalogue_model("lfm3-1.7b-nvfp4").unwrap();
        assert_eq!(spec.repository, "LiquidAI/LFM3-1.7B-NVFP4");
        assert_eq!(spec.revision, "b30025bbbbcbf62f6c110b40d51d36af6579f6a2");
        assert_eq!(spec.model_type, "lfm3");
        assert_eq!(spec.defaults.served_model_name, "eider-lfm3-1.7b");
        let fixture = CheckpointFixture::new_single("lfm3");
        let resolved = resolve_local_model(fixture.path()).unwrap();
        assert_eq!(resolved.preparation, ArtifactKind::None);
        assert_eq!(resolved.defaults.prefill_token_capacity, 256);
        assert_eq!(
            eider_inference::checkpoint_architecture(&fixture.path()).unwrap(),
            eider_inference::CheckpointArchitecture::Lfm3
        );
    }

    #[test]
    fn catalogue_pins_lfm25_nvfp4_and_local_resolution_accepts_it() {
        let spec = catalogue_model("lfm2.5-24b-a2b-nvfp4").unwrap();
        assert_eq!(
            spec.repository,
            "infinity-ai-institute/LFM2.5-24B-A2B-NVFP4"
        );
        assert_eq!(spec.revision, "2d61270a276c320af204143d3d73e524f9ef44d2");
        assert_eq!(spec.model_type, "lfm2_moe");
        assert_eq!(spec.artifact_kind, ArtifactKind::None);
        assert_eq!(spec.defaults.prefill_token_capacity, 1_024);
        let fixture = CheckpointFixture::new("lfm2_moe", true);
        let resolved = resolve_local_model(fixture.path()).unwrap();
        assert_eq!(resolved.defaults.prefill_token_capacity, 1_024);
    }

    #[test]
    fn catalogue_pins_muse_glimmer_nvfp4_checkpoint() {
        let model = catalogue_model("muse-glimmer-30b-nvfp4").unwrap();
        assert_eq!(model.model_type, "muse_glimmer");
        assert_eq!(model.repository, "Inferact/Muse-Glimmer-30B-NVFP4-W4A4");
        assert_eq!(model.revision, "d35cb79050f419c457611b1cee5c5d15b176f285");
        assert_eq!(model.defaults.max_context_tokens, 131_072);
    }

    #[test]
    fn catalogue_pins_qwen38_nvfp4_checkpoint() {
        let model = catalogue_model("qwen3.8-27b").unwrap();
        assert_eq!(model.model_type, "qwen3_5");
        assert_eq!(model.repository, "unsloth/Qwen3.8-27B-NVFP4");
        assert_eq!(model.revision, "7d6f8d4d72f56b92b3cdbf22f156b90e1bab0108");
        assert_eq!(model.artifact_kind, ArtifactKind::Qwen38Weights);
        assert!(model.artifact_estimate_bytes >= 16 << 30);
        assert_eq!(model.defaults.served_model_name, "eider-qwen3.8");
        assert_eq!(model.defaults.max_context_tokens, 32_768);
        assert_eq!(model.defaults.prefill_token_capacity, 1_024);
        assert_eq!(QWEN38_DFLASH2_REPOSITORY, "z-lab/Qwen3.8-27B-DFlash2");
        assert_eq!(
            QWEN38_DFLASH2_REVISION,
            "50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
        );
    }

    #[test]
    fn catalogue_pins_qwen38_flash_next_checkpoint() {
        let model = catalogue_model("qwen3.8-flash-next").unwrap();
        assert_eq!(model.model_type, "qwen3_8_flash_next");
        assert_eq!(model.repository, "Inferact/Qwen3.8-Flash-Next-NVFP4");
        assert_eq!(model.revision, "129972269565f7f4f664fdf8dd42268d3bbda9fd");
        assert_eq!(model.artifact_kind, ArtifactKind::None);
        assert_eq!(model.defaults.served_model_name, "eider-qwen3.8-flash-next");
        assert_eq!(model.defaults.max_context_tokens, 262_144);
        assert_eq!(model.defaults.prefill_token_capacity, 512);
        assert_eq!(default_speculative_drafts(model.model_type), 1);
        assert_eq!(default_speculative_drafts("inkling2_loop"), 4);
        assert_eq!(default_speculative_drafts("qwen3_5"), 0);
    }

    #[test]
    fn catalogue_pins_ornith_15_nvfp4_checkpoint() {
        let model = catalogue_model("ornith-1.5-35b-a3b").unwrap();
        assert_eq!(model.model_type, "qwen3_5_moe");
        assert_eq!(model.repository, "ornith-ai/Ornith-1.5-35B-A3B-NVFP4");
        assert_eq!(model.revision, "0f0b1b59b879ccde1353e6ebd0fb10c204d4c544");
        assert_eq!(model.artifact_kind, ArtifactKind::Qwen36Experts);
        assert!(model.artifact_estimate_bytes >= 18 << 30);
        assert_eq!(model.defaults.served_model_name, "eider-ornith-1.5-35b-a3b");
        assert_eq!(model.defaults.max_context_tokens, 262_144);
    }

    #[test]
    fn catalogue_pins_ling3_tiny_nvfp4_source_checkpoint() {
        let model = catalogue_model("ling-3.0-tiny-nvfp4").unwrap();
        assert_eq!(model.model_type, "bailing_hybrid");
        assert_eq!(model.repository, "inclusionAI/Ling-3.0-tiny-fp8");
        assert_eq!(model.revision, "83a95ed0f8923357bf91a5351ad9d5c9d6e7f40e");
        assert_eq!(model.defaults.max_context_tokens, 4_096);
        assert_eq!(model.defaults.prefill_token_capacity, 4);
    }

    #[test]
    fn local_checkpoint_validation_accepts_ling3() {
        let fixture = CheckpointFixture::new("bailing_hybrid", true);
        let resolved = resolve_local_model(fixture.path()).expect("resolve Ling fixture");
        assert_eq!(resolved.preparation, ArtifactKind::None);
        assert_eq!(resolved.defaults.max_context_tokens, 4_096);
        assert_eq!(resolved.defaults.prefill_token_capacity, 4);
    }

    #[test]
    fn local_checkpoint_validation_accepts_single_safetensors_and_inline_template() {
        let fixture = CheckpointFixture::new_single("bitnet");
        let resolved = resolve_local_model(fixture.path()).expect("resolve BitNet fixture");
        assert_eq!(resolved.preparation, ArtifactKind::None);
        assert_eq!(resolved.defaults.max_context_tokens, 4_096);
    }

    #[test]
    fn local_checkpoint_validation_accepts_bonsai_gguf_without_standalone_template() {
        let fixture = CheckpointFixture::new_bonsai();
        let resolved = resolve_local_model(fixture.path()).expect("resolve Bonsai fixture");
        assert_eq!(resolved.preparation, ArtifactKind::None);
        assert_eq!(resolved.defaults.max_context_tokens, 65_536);
        assert_eq!(resolved.defaults.prefill_token_capacity, 256);
    }

    #[test]
    fn catalogue_includes_pinned_laguna_checkpoint_and_artifacts() {
        let model = catalogue_model("laguna-s-2.1").unwrap();
        assert_eq!(model.model_type, "laguna");
        assert_eq!(model.artifact_kind, ArtifactKind::LagunaExperts);
        assert_eq!(model.revision, "07614121b31898586430f189d27a25a0be310843");
        assert_eq!(model.defaults.prefill_token_capacity, 4_096);
    }

    #[test]
    fn unknown_catalogue_model_lists_choices() {
        let error = catalogue_model("not-a-model").unwrap_err();
        assert!(error.contains("gemma-4-26b-a4b-nvfp4"));
    }

    #[test]
    fn preflight_counts_only_runtime_snapshot_files() {
        assert!(required_snapshot_path("model-00001-of-00002.safetensors"));
        assert!(required_snapshot_path("chat_template.jinja"));
        assert!(required_snapshot_path("flint-nvfp4.gguf"));
        assert!(!required_snapshot_path("README.md"));
        assert!(!required_snapshot_path("modeling_gemma4.py"));
    }

    #[test]
    fn prepared_models_have_conservative_artifact_estimates() {
        assert!(
            catalogue_model("step-3.7-flash")
                .unwrap()
                .artifact_estimate_bytes
                >= 100 << 30
        );
        assert!(
            catalogue_model("agents-a1")
                .unwrap()
                .artifact_estimate_bytes
                >= 5 << 30
        );
        assert!(
            catalogue_model("laguna-s-2.1")
                .unwrap()
                .artifact_estimate_bytes
                >= 18 << 30
        );
    }

    #[test]
    fn local_checkpoint_validation_accepts_complete_gemma4_fixture() {
        let fixture = CheckpointFixture::new("gemma4", true);
        let resolved = resolve_local_model(fixture.path()).expect("resolve complete fixture");
        assert_eq!(resolved.preparation, ArtifactKind::None);
        assert!(resolved.artifact_dir.ends_with("none"));
    }

    #[test]
    fn local_nemotron_omni_selects_the_text_runtime() {
        for config in [
            include_str!("../../infer/src/nemotron3/fixtures/omni-config.json"),
            include_str!("../../infer/src/nemotron3/fixtures/bolt-74b-config.json"),
        ] {
            let fixture = CheckpointFixture::new(NEMOTRON_OMNI_ARCHITECTURE, true);
            std::fs::write(fixture.path().join("config.json"), config).unwrap();
            let resolved = resolve_local_model(fixture.path()).expect("resolve Omni text model");
            assert_eq!(resolved.identity, "local-nemotron_h");
            assert_eq!(resolved.preparation, ArtifactKind::None);
            assert_eq!(
                eider_inference::checkpoint_architecture(&fixture.path()).unwrap(),
                eider_inference::CheckpointArchitecture::Nemotron3,
            );
        }
    }

    #[test]
    fn local_nemotron_omni_rejects_missing_text_config_before_loading_weights() {
        let fixture = CheckpointFixture::new(NEMOTRON_OMNI_ARCHITECTURE, true);
        let config = serde_json::json!({
            "model_type": NEMOTRON_OMNI_ARCHITECTURE,
            "architectures": [NEMOTRON_OMNI_ARCHITECTURE],
        });
        std::fs::write(fixture.path().join("config.json"), config.to_string()).unwrap();
        assert!(
            resolve_local_model(fixture.path())
                .unwrap_err()
                .contains("text configuration")
        );
    }

    #[test]
    fn catalogue_pins_nemotron_decision_nvfp4_and_resolves_local_fixture() {
        let spec = catalogue_model("nemotron-3.5-decision-8b-nvfp4").unwrap();
        assert_eq!(
            spec.repository,
            "nvidia/NVIDIA-Nemotron-3.5-Decision-8B-NVFP4"
        );
        assert_eq!(spec.revision, "0fd7092f83574b762c23aef162fe79b1c651b368");
        assert_eq!(spec.model_type, "nemotron_decision");
        assert_eq!(spec.artifact_kind, ArtifactKind::None);
        assert_eq!(
            spec.defaults.served_model_name,
            "eider-nemotron3.5-decision-8b"
        );
        assert_eq!(spec.defaults.max_context_tokens, 131_072);
        assert_eq!(default_max_active_sequences(spec.model_type), 1);

        let fixture = CheckpointFixture::new_single("ministral3");
        std::fs::write(
            fixture.path().join("config.json"),
            r#"{"model_type":"ministral3","architectures":["NemotronForDecision"]}"#,
        )
        .unwrap();
        std::fs::write(fixture.path().join("decision.json"), "{}").unwrap();
        std::fs::write(fixture.path().join("decision_template.jinja"), "").unwrap();

        let resolved = resolve_local_model(fixture.path()).expect("resolve Nemotron Decision");
        assert_eq!(resolved.preparation, ArtifactKind::None);
        assert_eq!(resolved.defaults.max_context_tokens, 131_072);
        assert_eq!(
            eider_inference::checkpoint_architecture(&fixture.path()).unwrap(),
            eider_inference::CheckpointArchitecture::NemotronDecision
        );
    }

    #[test]
    fn local_checkpoint_validation_selects_deepseek_expert_artifacts() {
        let fixture = CheckpointFixture::new("deepseek_v4", true);
        let resolved = resolve_local_model(fixture.path()).expect("resolve DeepSeek fixture");
        assert_eq!(resolved.preparation, ArtifactKind::Deepseek4Experts);
        assert!(
            resolved
                .artifact_dir
                .ends_with("deepseek4-experts-nvfp4-v2")
        );
    }

    #[test]
    fn local_checkpoint_validation_rejects_missing_weight_shard_before_runtime_startup() {
        let fixture = CheckpointFixture::new("gemma4", false);
        let error = resolve_local_model(fixture.path()).expect_err("missing shard must fail");
        assert!(error.contains("required weight shard is missing"));
    }

    #[test]
    fn local_checkpoint_validation_rejects_unknown_architecture_before_runtime_startup() {
        let fixture = CheckpointFixture::new("unknown-architecture", true);
        let error = resolve_local_model(fixture.path()).expect_err("unknown model type must fail");
        assert!(error.contains("unsupported model_type"));
    }

    struct CheckpointFixture {
        root: PathBuf,
    }

    impl CheckpointFixture {
        fn new(model_type: &str, write_shard: bool) -> Self {
            let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir()
                .join(format!("eider-deployment-test-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&root).expect("create fixture root");
            std::fs::write(
                root.join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .expect("write config");
            for filename in [
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            ] {
                std::fs::write(root.join(filename), "{}").expect("write required metadata");
            }
            std::fs::write(
                root.join("model.safetensors.index.json"),
                r#"{"weight_map":{"model.weight":"model-00001-of-00001.safetensors"}}"#,
            )
            .expect("write weight index");
            if write_shard {
                std::fs::write(root.join("model-00001-of-00001.safetensors"), [])
                    .expect("write shard");
            }
            Self { root }
        }

        fn new_single(model_type: &str) -> Self {
            let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir()
                .join(format!("eider-deployment-test-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&root).expect("create fixture root");
            std::fs::write(
                root.join("config.json"),
                format!(r#"{{"model_type":"{model_type}"}}"#),
            )
            .expect("write config");
            std::fs::write(root.join("tokenizer.json"), "{}").expect("write tokenizer");
            std::fs::write(
                root.join("tokenizer_config.json"),
                r#"{"chat_template":"{{ messages }}"}"#,
            )
            .expect("write tokenizer config");
            std::fs::write(root.join("model.safetensors"), []).expect("write single weights");
            Self { root }
        }

        fn new_bonsai() -> Self {
            let id = NEXT_FIXTURE.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir()
                .join(format!("eider-deployment-test-{}-{id}", std::process::id()));
            std::fs::create_dir_all(&root).expect("create fixture root");
            std::fs::write(root.join("config.json"), r#"{"model_type":"bonsai"}"#)
                .expect("write config");
            std::fs::write(root.join("tokenizer.json"), "{}").expect("write tokenizer");
            std::fs::write(root.join("tokenizer_config.json"), "{}")
                .expect("write tokenizer config");
            std::fs::write(root.join("Ternary-Bonsai-8B-Q2_0_g64.gguf"), []).expect("write GGUF");
            Self { root }
        }

        fn path(&self) -> PathBuf {
            self.root.clone()
        }
    }

    impl Drop for CheckpointFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }
}
