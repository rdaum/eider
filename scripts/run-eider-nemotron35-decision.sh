#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
model_id="nemotron-3.5-decision-8b-nvfp4"
server_args=("$@")

# Explicit server arguments take precedence over launcher defaults.
add_default() {
  local option="$1" value="$2" arg
  for arg in "${server_args[@]}"; do
    if [[ "$arg" == "$option" || "$arg" == "$option="* ]]; then
      return
    fi
  done
  server_args+=("$option" "$value")
}

has_option() {
  local option="$1" arg
  for arg in "${server_args[@]}"; do
    if [[ "$arg" == "$option" || "$arg" == "$option="* ]]; then
      return 0
    fi
  done
  return 1
}

add_default --max-active-sequences 1
add_default --decode-capacity 1
add_default --prefill-sequence-capacity 1
add_default --prefill-token-capacity "${EIDER_PREFILL_TOKEN_CAPACITY:-4096}"
add_default --decision-branch-capacity "${EIDER_DECISION_BRANCH_CAPACITY:-8}"
if [[ -n "${EIDER_DECISION_ATTENTION_LAYOUT:-}" ]]; then
  add_default --decision-attention-layout "$EIDER_DECISION_ATTENTION_LAYOUT"
fi

model_args=()
if ! has_option --model-dir; then
  model_args=("$model_id" --offline)
fi

exec cargo run --release \
  --manifest-path "$repo_dir/Cargo.toml" \
  -p eider-api \
  --bin eider-serve \
  -- "${model_args[@]}" "${server_args[@]}"
