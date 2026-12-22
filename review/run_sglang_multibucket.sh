#!/usr/bin/env bash
set -euo pipefail
umask 077
root=/opt/qwen4
source_dir=$root/work/fp4-pv-prefill-sglang
cd -- "$(dirname -- "$0")"
test -r "$root/models/Qwen4-35B-A3B-NVFP4-Abliterated/config.json"
test -r "$root/models/Qwen4-35B-A3B-Dflash2/config.json"
export PYTHONPATH="$source_dir/python"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export SGLANG_QSA_FP4_KV_SM120_PREFILL=1
export SGLANG_QSA_FP4_KV_SM120_PREFILL_FP8_PV=0 SGLANG_QSA_FP4_KV_SM120_PREFILL_FP4_PV=0
export SGLANG_QWEN4_OFFLOAD_EMBED_TOKENS=1 SGLANG_QWEN4_OFFLOAD_EMBED_BACKEND=pinned
export SGLANG_QWEN4_OFFLOAD_VISUAL=1 SGLANG_QWEN4_VISUAL_CPU=1
export SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1
export SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=1
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
exec "$root/venv/bin/python" -u sglang_multibucket_live.py "$@"
