#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
ep_size=${EP_BENCH_SIZE:-4}
case "$ep_size" in
  4) export CUDA_VISIBLE_DEVICES=0,1,2,3 ;;
  8) export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 ;;
  *) exit 2 ;;
esac
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NO_PROXY=127.0.0.1,localhost
export no_proxy="$NO_PROXY"
model=/root/Qwen4-35B-A3B-FP8
backend=${1:-baseline}
if (( $# )); then shift; fi
exec .venv/bin/vllm serve "$model" --tokenizer "$model/tokenizer-compat" \
  --host 127.0.0.1 --port 8124 --served-model-name qwen4 \
  --api-server-count 1 --language-model-only --dtype bfloat16 --enforce-eager \
  --tensor-parallel-size 1 --data-parallel-size "$ep_size" --enable-expert-parallel \
  --all2all-backend "$backend" --moe-backend marlin \
  --max-model-len 512 --max-num-batched-tokens 512 --max-num-seqs 16 \
  --no-enable-prefix-caching --gpu-memory-utilization 0.88 \
  --distributed-timeout-seconds 180 --seed "${EP_BENCH_SEED:-42}" "$@"
