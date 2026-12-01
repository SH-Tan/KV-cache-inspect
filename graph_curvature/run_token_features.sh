#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

PYTHON_BIN="${PYTHON_BIN:-/home/tans5/anaconda3/envs/prune_llm/bin/python}"
MODEL_PATH="${MODEL_PATH:-ibm-granite/granite-3.3-2b-instruct}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_PATH}"
CACHE_DIR="${CACHE_DIR:-$REPO_DIR/llm_weights}"
GPU="${GPU:-0}"
DEVICE="${DEVICE:-cuda:0}"  # CUDA_VISIBLE_DEVICES maps the selected GPU to local cuda:0.
DTYPE="${DTYPE:-auto}"
# Match the datasets in run.sh; inspect 50 prompts per dataset by default.
TASKS="${TASKS:-${TASK:-longbench_lcc,longbench_trec,longbench_qasper,longbench_multi_news}}"
NUM_SAMPLES="${NUM_SAMPLES:-10}"
PROMPT_INDEX="${PROMPT_INDEX:-0}"
MAX_LENGTH="${MAX_LENGTH:-}"
BLOCK_SIZE="${BLOCK_SIZE:-128}"
CPU_THREADS="${CPU_THREADS:-32}"
SEED="${SEED:-29}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/logs/token_features/$(date +%Y%m%d_%H%M%S)}"

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONHASHSEED="$SEED"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$CPU_THREADS}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$CPU_THREADS}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$CPU_THREADS}"

source_flags=()
if [[ ${PROMPT+x} && ${PROMPT_FILE+x} ]]; then
  echo "Set either PROMPT or PROMPT_FILE, not both" >&2
  exit 2
elif [[ ${PROMPT+x} ]]; then
  source_flags+=(--prompt "$PROMPT")
elif [[ ${PROMPT_FILE+x} ]]; then
  source_flags+=(--prompt-file "$PROMPT_FILE")
fi
flags=()
if [ "$LOCAL_FILES_ONLY" = 1 ]; then
  flags+=(--local-files-only)
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
if [ "$TRUST_REMOTE_CODE" = 1 ]; then
  flags+=(--trust-remote-code)
fi
if [ -n "$MAX_LENGTH" ]; then
  flags+=(--max-length "$MAX_LENGTH")
fi

run_features() {
  local output="$1"
  shift
  "$PYTHON_BIN" "$SCRIPT_DIR/inspect_token_features.py" \
    --model-path "$MODEL_PATH" --tokenizer-path "$TOKENIZER_PATH" \
    --cache-dir "$CACHE_DIR" --device "$DEVICE" --dtype "$DTYPE" \
    --output-dir "$output" --block-size "$BLOCK_SIZE" \
    --cpu-threads "$CPU_THREADS" --seed "$SEED" "${flags[@]}" "$@"
}

if [ "${#source_flags[@]}" -gt 0 ]; then
  run_features "$OUTPUT_DIR" "${source_flags[@]}" "$@"
else
  IFS=',' read -r -a task_names <<< "${TASKS// /}"
  for task in "${task_names[@]}"; do
    output="$OUTPUT_DIR"
    if [ "${#task_names[@]}" -gt 1 ]; then
      output="$output/$task"
    fi
    run_features "$output" --task "$task" --prompt-index "$PROMPT_INDEX" \
      --num-samples "$NUM_SAMPLES" "$@"
  done
fi
