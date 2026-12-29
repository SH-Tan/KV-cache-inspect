#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Calculate curvature only; use run_eval.sh to evaluate saved scores.
# Environment variables override these defaults.
PYTHON_BIN="${PYTHON_BIN:-/home/tans5/anaconda3/envs/prune_llm/bin/python}"
MODEL_PATH="${MODEL_PATH:-ibm-granite/granite-3.3-2b-instruct}"
TOKENIZER_PATH="${TOKENIZER_PATH:-$MODEL_PATH}"
CACHE_DIR="${CACHE_DIR:-$REPO_DIR/llm_weights}"
# Select physical GPU 0 or 1 here, or set GPU when launching.
GPU="${GPU:-0}"
DEVICE="cuda:0"  # CUDA_VISIBLE_DEVICES maps the selected GPU to this local index.
COMPUTE_DEVICE="${COMPUTE_DEVICE:-cpu}"
DTYPE="${DTYPE:-auto}"
CURVATURE_DTYPE="${CURVATURE_DTYPE:-float32}"
# TASK still selects one dataset; TASKS selects a comma-separated list.
TASKS="${TASKS:-${TASK:-longbench_lcc,longbench_trec}}" # longbench_qasper,longbench_multi_news
# Number of prompts per task.
NUM_SAMPLES="${NUM_SAMPLES:-100}"
MAX_LENGTH="${MAX_LENGTH:-}"
LAYER_START="${LAYER_START:-0}"
LAYER_END="${LAYER_END:-}"
ALPHA="${ALPHA:-0.9}"
ATTENTION_SOFTMAX="${ATTENTION_SOFTMAX:-1}"  # 1=after softmax, 0=before softmax
NORMALIZE_COST="${NORMALIZE_COST:-1}"
USE_BETA="${USE_BETA:-0}"
# Beta normalization and curvature calculation include token 0 like every other token.
BETA_NORMALIZATION="${BETA_NORMALIZATION:-minmax}"  # Applied after L2/sum(L2): none, minmax, softmax
BETA_TEMPERATURE="${BETA_TEMPERATURE:-1.0}"  # Used only by softmax
LAST_K="${LAST_K:-1}"
# With LAST_K=1, attention_mean passes through each head's original final A row.
QUERY_AGGREGATION="${QUERY_AGGREGATION:-attention_mean}"
# This A40 host has 48 physical cores / 96 logical CPUs.
WORKERS="${WORKERS:-48}"
SEED="${SEED:-29}"
LOCAL_FILES_ONLY="${LOCAL_FILES_ONLY:-1}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
SAVE_CURVATURE="${SAVE_CURVATURE:-1}"
LOG_ONLY="${LOG_ONLY:-0}"  # Rebuild layer summaries without calculating or writing curvature.
OUTPUT_DIR="${OUTPUT_DIR:-$REPO_DIR/logs/graph_curvature/$(date +%Y%m%d_%H%M%S)}"

case "$SAVE_CURVATURE" in
  0|1) ;;
  *) echo "SAVE_CURVATURE must be 0 or 1" >&2; exit 2 ;;
esac

export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONHASHSEED="$SEED"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"

flags=()
case "$LOG_ONLY" in
  1) flags+=(--log-only) ;;
  0) ;;
  *) echo "LOG_ONLY must be 0 or 1" >&2; exit 2 ;;
esac
if [ "$LOCAL_FILES_ONLY" = 1 ]; then
  flags+=(--local-files-only)
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
if [ "$TRUST_REMOTE_CODE" = 1 ]; then
  flags+=(--trust-remote-code)
fi
if [ -n "$LAYER_END" ]; then
  flags+=(--layer-end "$LAYER_END")
fi
if [ -n "$MAX_LENGTH" ]; then
  flags+=(--max-length "$MAX_LENGTH")
fi

IFS=',' read -r -a task_names <<< "${TASKS// /}"

for task in "${task_names[@]}"; do
  output="$OUTPUT_DIR"
  if [ "${#task_names[@]}" -gt 1 ]; then
    output="$output/$task"
  fi
  "$PYTHON_BIN" "$SCRIPT_DIR/run_experiment.py" \
    --model-path "$MODEL_PATH" --tokenizer-path "$TOKENIZER_PATH" \
    --cache-dir "$CACHE_DIR" --output-dir "$output" \
    --device "$DEVICE" --compute-device "$COMPUTE_DEVICE" \
    --dtype "$DTYPE" --curvature-dtype "$CURVATURE_DTYPE" \
    --task "$task" --num-samples "$NUM_SAMPLES" --layer-start "$LAYER_START" \
    --alpha "$ALPHA" --workers "$WORKERS" --seed "$SEED" \
    --attention-softmax "$ATTENTION_SOFTMAX" --normalize-cost "$NORMALIZE_COST" \
    --use-beta "$USE_BETA" --beta-normalization "$BETA_NORMALIZATION" \
    --beta-temperature "$BETA_TEMPERATURE" \
    --last-k "$LAST_K" --query-aggregation "$QUERY_AGGREGATION" \
    --save-curvature "$SAVE_CURVATURE" "${flags[@]}"
done
