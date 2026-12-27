#!/usr/bin/env bash
set -euo pipefail
repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
hf_home="${HF_HOME:-${XDG_CACHE_HOME:-${HOME:?HOME must be set}/.cache}/huggingface}"
hf_cache="${HF_HUB_CACHE:-$hf_home/hub}"
revision="f022d0a377748caa0442ee6b008d2b7f1113a7d2"
snapshot_dir="$hf_cache/models--nvidia--NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4/snapshots/$revision"
local_dir="${EIDER_DORY2_MODEL_DIR:-$HOME/models/dory-2.0-4b-nvfp4}"

server_args=("$@")
add_default() {
  local option="$1" value="$2" arg
  for arg in "${server_args[@]}"; do
    if [[ "$arg" == "$option" || "$arg" == "$option="* ]]; then
      return
    fi
  done
  server_args+=("$option" "$value")
}
add_default --max-active-sequences 1
add_default --decode-capacity 1
add_default --prefill-sequence-capacity 1

# Pass --dory-loops 1..4 to trade reasoning depth for latency,
# --dory-kv-cache-mode last-loop for 1-loop KV memory footprint,
# or --speculative-drafts 0..7 to tune loop_draft self-speculation (default 3).
if [[ -d "$snapshot_dir" ]]; then
  exec cargo run --release --manifest-path "$repo_dir/Cargo.toml" \
    -p eider-api --bin eider-serve -- dory2.0-4b-nvfp4 --offline "${server_args[@]}"
fi

add_default --served-model-name eider-dory2.0-4b
exec cargo run --release --manifest-path "$repo_dir/Cargo.toml" \
  -p eider-api --bin eider-serve -- --model-dir "$local_dir" "${server_args[@]}"
