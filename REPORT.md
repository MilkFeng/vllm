# vLLM Token 级稀疏 Dispatch 实验

基线为 `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6`。4×A100-SXM4-40GB，卡间 PHB，CUDA 13.0，NCCL 2.30.7，GPU 顺序 0,1,2,3。服务仅读取本机 Qwen4-35B-A3B-FP8，Marlin W8A16，BF16 激活，H=2048、I=512、E=256、K=8，EP=DP=4、TP=1。

拆分前同机对照中，每卡 512 行、H=4096、E=64、I=2048 且远端唯一行占原生跨卡行数不超过 40% 时，BF16 vLLM TritonExperts 双槽微基准中位耗时从 6.244 降到 5.118 ms。44 次对照均有改善。高密度组从 6.826 增到 7.356 ms。双槽指连续调用两次取平均，按四卡最慢时间统计，剔除首次重复。

真实 Qwen4 短请求四并发强制稀疏从 36.49 降至 25.74 token/s。显式放宽 Marlin 形状保护时，504 Token 输入、四并发 TTFT p50 从 233.05 增至 278.19 ms，8 条请求中 5 条生成序列相同。全模型逐位一致仍待验证。自动模式在缺少适用的正收益校准时保留原生 AG/RS。

## 本机复跑

真实请求脚本使用实验目录已有的 `results/sharegpt.json`。单次结果使用新的名称。命令在 checkout 根目录运行。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
.venv/bin/python -m pytest --noconftest -q tests/kernels/moe/test_sparse_scheduler.py tests/distributed/test_sparse_ep.py
.venv/bin/python bench/run_ep.py token-run baseline token_sparse --offset 16
.venv/bin/python bench/run_ep.py token-check token_sparse --verify --count 4
OMP_NUM_THREADS=1 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 4 bench/micro_ep.py matrix results/token-matrix --repeats 5 --seed 9017
```

见 [设计](docs/DESIGN.md) 和 [调用链](docs/MAP.md)。
