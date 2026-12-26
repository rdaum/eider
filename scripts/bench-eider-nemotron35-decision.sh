#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
hf_home="${HF_HOME:-${XDG_CACHE_HOME:-${HOME:?HOME must be set}/.cache}/huggingface}"
hf_cache="${HF_HUB_CACHE:-$hf_home/hub}"
revision="0fd7092f83574b762c23aef162fe79b1c651b368"
default_model="$hf_cache/models--nvidia--NVIDIA-Nemotron-3.5-Decision-8B-NVFP4/snapshots/$revision"

export NEMOTRON_DECISION_MODEL="${NEMOTRON_DECISION_MODEL:-$default_model}"

exec cargo bench \
  --manifest-path "$repo_dir/Cargo.toml" \
  -p eider-inference \
  --bench nemotron35_decision \
  -- "$@"
