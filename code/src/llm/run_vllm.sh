#!/bin/bash
# Phase-2 open-weight probe launcher (in-process vLLM `LLM` class).
#
# Unlike the codeswitch run.sh, this does NOT `vllm serve` — run_vllm.py loads the model
# in-process via the vLLM LLM class. This wrapper just sets the GPU knobs and invokes it,
# capturing a log. Designed for SLURM / nlprun.
#
# Usage:
#   ./run_vllm.sh <model> [<tensor-parallel-size>] [-- <extra run_vllm.py args>]
#
# Examples:
#   ./run_vllm.sh qwen2.5-7b                              # roster name, single GPU
#   ./run_vllm.sh llama-3.3-70b 4                         # 4-way TP
#   ./run_vllm.sh qwen2.5-72b 2 -- --quant fp8 --n 30     # extra flags after --
#
# Run from the repo's code/ directory (so `python -m probe.run_vllm` resolves).

set -e

if [ $# -lt 1 ]; then
    echo "Usage: $0 <model> [<tensor-parallel-size>] [-- <extra run_vllm.py args>]"
    exit 1
fi

MODEL="$1"; shift
TP="1"
if [ $# -gt 0 ] && [ "$1" != "--" ]; then
    TP="$1"; shift
fi
if [ "${1:-}" == "--" ]; then shift; fi   # drop the -- separator
EXTRA_ARGS=("$@")

export VLLM_TP="${TP}"
export VLLM_DTYPE="${VLLM_DTYPE:-bfloat16}"

# Cache directories — override with env vars if needed, e.g. for scratch storage.
BASE="nlp/scr/phoongkz/.cache"
export HF_HOME="${HF_HOME:-/$BASE/hf_cache}"
export TORCH_HOME="${TORCH_HOME:-/$BASE/torch_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/$BASE/triton_cache}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/$BASE/torch_extensions}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/$BASE/vllm_cache}"

mkdir -p logs
LOG="logs/probe-vllm-$(echo "${MODEL}" | tr '/' '_')-$$.log"

echo "[$(date)] Phase-2 open-weight probe"
echo "[$(date)]   model: ${MODEL}"
echo "[$(date)]   tp:    ${VLLM_TP}"
echo "[$(date)]   dtype: ${VLLM_DTYPE}"
echo "[$(date)]   extra: ${EXTRA_ARGS[*]}"
echo "[$(date)]   log:   ${LOG}"

python -m probe.run_vllm --model "${MODEL}" "${EXTRA_ARGS[@]}" 2>&1 | tee "${LOG}"

echo "[$(date)] Done."
