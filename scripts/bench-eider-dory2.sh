#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
hf_home="${HF_HOME:-${XDG_CACHE_HOME:-${HOME:?HOME must be set}/.cache}/huggingface}"
hf_cache="${HF_HUB_CACHE:-$hf_home/hub}"
revision="f022d0a377748caa0442ee6b008d2b7f1113a7d2"
snapshot_dir="$hf_cache/models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/snapshots/$revision"
if [[ -d "$snapshot_dir" ]]; then
  default_model="$snapshot_dir"
else
  default_model="$HOME/models/dory-2.0-4b-nvfp4"
fi

export DORY2_NVFP4_MODEL="${DORY2_NVFP4_MODEL:-$default_model}"

exec cargo bench \
  --manifest-path "$repo_dir/Cargo.toml" \
  -p eider-inference \
  --bench dory2_decode \
  -- "$@"
