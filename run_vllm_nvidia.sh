#!/bin/bash
set -euo pipefail

# Bare-metal equivalent of run_container_nvidia.sh for boxes without Docker. Unlike the Gaudi
# setup (qwen2_5_vl_setup.sh), which has to build vllm-gaudi from source, standard NVIDIA/CUDA
# vLLM ships as a normal pip wheel, so this just needs a venv - no source build, no root.
#
# Optional vLLM settings, read from the environment (see run_vllm_nvidia.sbatch for GPU sizing):
#   QUANTIZATION            --quantization, only to quantize a bf16 checkpoint in flight (bitsandbytes);
#                           pre-quantized checkpoints (AWQ, GPTQ, INT8, FP8) are detected from their config
#   KV_CACHE_DTYPE          --kv-cache-dtype, e.g. fp8 to halve the KV cache
#   GPU_MEMORY_UTILIZATION  --gpu-memory-utilization (vLLM default 0.9)
#   MAX_NUM_SEQS            --max-num-seqs, concurrent requests
#   SERVED_MODEL_NAME       --served-model-name, the name clients send (default: MODEL)
#   VLLM_EXTRA_ARGS         further vllm serve arguments, split on whitespace

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

RUNTIME_ENV="${SCRIPT_DIR}/runtime-env.sh"
if [[ ! -f "$RUNTIME_ENV" ]]; then
  echo "Error: runtime-env.sh not found at ${RUNTIME_ENV}" >&2
  exit 1
fi
source "$RUNTIME_ENV"

VENV_DIR="${VENV_DIR:-${SCRIPT_DIR}/.venv-vllm}"
CACHE_DIR="${MODEL_CACHE_DIR:-${SCRIPT_DIR}/model_cache}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
VLLM_VERSION="${VLLM_VERSION:-}"
LOG_FILE="${LOG_FILE:-${SCRIPT_DIR}/vllm.log}"
TMUX_SESSION="${TMUX_SESSION:-vllm}"
FOREGROUND=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --cache-dir)            CACHE_DIR="$2"; shift 2 ;;
    --venv-dir)             VENV_DIR="$2"; shift 2 ;;
    --tensor-parallel-size) TENSOR_PARALLEL_SIZE="$2"; shift 2 ;;
    --log-file)             LOG_FILE="$2"; shift 2 ;;
    --tmux-session)         TMUX_SESSION="$2"; shift 2 ;;
    --foreground)           FOREGROUND=1; shift ;;
    *) break ;;
  esac
done

mkdir -p "$CACHE_DIR"
export HF_HOME="$CACHE_DIR"

# Create the venv and install vllm only on first run, so re-runs start serving immediately.
if [[ ! -d "$VENV_DIR" ]]; then
  echo "Creating virtualenv at ${VENV_DIR}..."
  python3 -m venv "$VENV_DIR"
  source "${VENV_DIR}/bin/activate"
  pip install --upgrade pip
  pip install "vllm${VLLM_VERSION:+==$VLLM_VERSION}"
else
  source "${VENV_DIR}/bin/activate"
fi

SERVE_ARGS=(
  vllm serve "${MODEL}"
  --host "${VLLM_HOST}"
  --port "${VLLM_PORT}"
  --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
  --max_model_len 99200
  --limit-mm-per-prompt '{"image":6}'
  --enable-auto-tool-choice
  --tool-call-parser hermes
  --chat-template "${SCRIPT_DIR}/chat_template.jinja"
)
[[ -n "${QUANTIZATION:-}" ]]           && SERVE_ARGS+=(--quantization "${QUANTIZATION}")
[[ -n "${KV_CACHE_DTYPE:-}" ]]         && SERVE_ARGS+=(--kv-cache-dtype "${KV_CACHE_DTYPE}")
[[ -n "${GPU_MEMORY_UTILIZATION:-}" ]] && SERVE_ARGS+=(--gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}")
[[ -n "${MAX_NUM_SEQS:-}" ]]           && SERVE_ARGS+=(--max-num-seqs "${MAX_NUM_SEQS}")
[[ -n "${SERVED_MODEL_NAME:-}" ]]      && SERVE_ARGS+=(--served-model-name "${SERVED_MODEL_NAME}")
[[ -n "${VLLM_EXTRA_ARGS:-}" ]]        && read -r -a EXTRA <<< "${VLLM_EXTRA_ARGS}" && SERVE_ARGS+=("${EXTRA[@]}")

if [[ "$FOREGROUND" -eq 1 ]]; then
  echo "Serving ${MODEL} on ${VLLM_HOST}:${VLLM_PORT} (tensor-parallel-size=${TENSOR_PARALLEL_SIZE})..."
  exec "${SERVE_ARGS[@]}"
fi

# Quote the command so it survives being handed to `tmux`/`bash -c` as a single string, with the
# venv's activation (HF_HOME and PATH) carried over explicitly rather than relying on env inheritance.
SERVE_CMD="export HF_HOME=$(printf '%q' "$HF_HOME"); $(printf '%q ' "${SERVE_ARGS[@]}")"

if command -v tmux >/dev/null 2>&1; then
  tmux new-session -d -s "$TMUX_SESSION" "$SERVE_CMD"
  echo "Serving ${MODEL} on ${VLLM_HOST}:${VLLM_PORT} in tmux session '${TMUX_SESSION}'."
  echo "Attach with: tmux attach -t ${TMUX_SESSION}"
else
  nohup bash -c "$SERVE_CMD" >"$LOG_FILE" 2>&1 &
  echo "Serving ${MODEL} on ${VLLM_HOST}:${VLLM_PORT} in the background (PID $!)."
  echo "tmux not found - logs are at: ${LOG_FILE}"
fi
