# vLLM Token 级稀疏 Dispatch 实验

## 八卡 Feature A 共享锁页内存优化

同一台 8×RTX PRO 5000 72GB，PHB，EP=DP=8，TP=1，模型级 eager，本地 Qwen4-35B-A3B-FP8，BF16 激活，Marlin W8A16，关闭前缀缓存。通过本机 vLLM HTTP 流式请求复测。原生和 A 复用同一服务、权重、专家、采样设置和 ReduceScatter。仅切换 MoE Dispatch，A 在最大单卡行数达到 128、全组总行数≤4096 时尝试加速 Prefill，纯 Decode 走原生。使用显式放宽精度开关。

| 并发 | 输入 / 输出 | TTFT P50 原生 → A ms | 请求总延迟 P50 原生 → A ms | 总延迟变化 | 吞吐变化 | A 耗时更短的轮数 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 504 / 8 | 312.29 → 290.74 | 1093.01 → 1057.99 | −3.20% | +1.64% | 8/10 |
| 8 | 504 / 8 | 436.88 → 383.50 | 1100.21 → 1095.96 | −0.39% | −0.02% | 4/10 |
| 4 | 504 / 2 | 310.77 → 290.53 | 375.19 → 366.01 | −2.45% | +5.06% | 6/6 |
| 8 | 504 / 2 | 438.55 → 390.57 | 440.00 → 394.18 | −10.41% | +6.89% | 5/6 |

同一批 8 个 ShareGPT 长提示词按固定顺序轮流映射到 0–7 卡，temperature=0，seed=42。每轮交替改变原生和 A 的先后顺序。8 输出合并两次实验的 4 和 6 轮，每档每侧 80 个观测。2 输出为追加的短输出对照，6 轮，每档每侧 48 个观测。P50 按客户端完整请求计，吞吐按生成量除以所有轮次墙钟时间。预热和影子校验、轮间切换均在计时外，实际分批、回退和同步计入。部分八并发轮次由 vLLM 拆成两次 Prefill，全部保留。

收益主要集中在首 Token。八并发 8 输出时 TTFT P50 降低 12.22%，但 TPOT 中位数从 95.09 增至 104.59 ms，整轮吞吐基本持平。八并发 2 输出时总延迟 P95 从 451.15 增至 475.52 ms。四并发 8 输出时总延迟 P95 从 1132.99 增至 1137.04 ms。短输出收益和尾延迟仍需在更多请求集验证。

每卡 504 行的独立 Dispatch 探针中，原生约 3.09 ms，跨 GPU 直接写约 17.5 ms，共享锁页内存按需读约 2.34 ms。新路径让来源将有远端命中的激活写入共享区一次，目标按 TopK 掩码读取，路由 ID 和权重保留全部行。实际主机链路包含写入、读取和同步，上一版 P2P 的字节降幅不能直接套用。

1000 批八卡 Dispatch 测试包含 800 次共享缓冲区读写和 200 次原生回退，核对有效行、未命中行清零、ID 和权重，逐位差异 0，全部完成。真实请求另做了 3520 次逐 Rank 逐层同输入检查，A 对原生有 620700 个 BF16 元素位模式不同，原生重复执行有 468849 个不同，两组最大绝对误差均为 0.015625。两档 8 输出分别有 57/80 条完整生成序列一致，2 输出分别为 47/48、46/48。原生自身也有波动，现有数据无法排除新增差异。严格模式回退原生。

[完整汇总](results/pro5000-ep8/ipc-prefill/summary.json) · [8 输出初测](results/pro5000-ep8/ipc-prefill/shm/requests.csv) · [8 输出复测](results/pro5000-ep8/ipc-prefill/confirm/requests.csv) · [2 输出](results/pro5000-ep8/ipc-prefill/short/requests.csv) · [回归](results/pro5000-ep8/ipc-prefill/stress/)

本机双终端复跑，先在仓库根目录启动服务，再从另一终端执行三组配对请求。每次使用新的结果目录。

```bash
env PYTHONPATH="$PWD" EP_BENCH_SIZE=8 VLLM_SERVER_DEV_MODE=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 bash bench/serve.sh token_sparse --additional-config '{"sparse_moe":{"token_shm":true,"relaxed":true,"min_token_rows":128}}' --worker-extension-cls bench.token_ab.TokenWorker
```

```bash
.venv/bin/python bench/prefill_ab.py results/ab-first --rounds 4
.venv/bin/python bench/prefill_ab.py results/ab-short --rounds 6 --length 2
.venv/bin/python bench/prefill_ab.py results/ab-confirm --rounds 6 --length 8
env PYTHONPATH="$PWD" OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 .venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 8 tests/distributed/test_sparse_ep.py token results/ab-stress --steps 1000 --seed 48071
```

分布式回归在服务退出后独立运行。

## 八卡 Feature A 复测

原始实验分支 `exp/pro5000-ep8`，8×RTX PRO 5000 72GB，PHB，EP=DP=8，TP=1。复用 vLLM 的原生 AG/RS 和专家内核，将原有 A 的四卡路由统计、元数据、收发与回填扩展至八卡。回程仍为原生 ReduceScatter。

### 大批量 BF16 微基准

H=4096、E=64、I=2048，Triton 专家，合成等长来源。每种配置运行 9 次，剔除第一次。每次取八卡中最慢的墙钟时间，双槽连续调用两次后除以二。计时覆盖路由分析、主机等待、元数据、Dispatch、Expert 和 Combine。所有 432 次 A 与基线的配对，包括首次运行，均逐位一致。

| 每卡行数与路由 | 槽 | 原生 P50 ms | A P50 ms | 耗时变化 | A 更快 |
| --- | --- | ---: | ---: | ---: | ---: |
| 512，TopK 1/2，含跨卡传输 | 单 | 12.636 | 11.295 | −10.61% | 48/48 |
| 512，TopK 1/2，含跨卡传输 | 双 | 12.530 | 11.224 | −10.43% | 48/48 |
| 128，TopK 1/2，含跨卡传输 | 双 | 3.586 | 5.339 | +48.88% | 0/48 |
| 512，TopK 8，均匀 | 双 | 13.532 | 15.026 | +11.04% | 0/8 |
| 512，TopK 8，全本地 | 双 | 13.484 | 8.435 | −37.45% | 8/8 |

跨卡组包含均匀、全跨卡和对卡 0 加权的三类路由。按旧实验的低远端比例口径纳入全本地样本，512 行双槽中远端唯一行占比≤40% 的 72 组 P50 从 12.553 降至 10.484 ms，降幅 16.48%。这些是重复计时，同一配置复用相同输入。

### 本地 Qwen4-35B-A3B-FP8 真实请求

Marlin W8A16，BF16 激活，TopK=8，40 层，eager。每档使用相同 8 条 ShareGPT 请求，输入 504 Token，输出 8 Token，禁用前缀缓存。A 设定最大单卡行数至少 128，短 Decode 走原生。显式启用 `--relaxed` 放宽 Marlin 大 M 限制，默认严格模式在这些 Prefill 形状回退。原生在本轮重新启动服务测一次，A 关闭逐层日志连续测两轮。各服务均先单请求预热一次。

| 并发 | 原生 TTFT P50 ms | A 第一轮 / 第二轮 P50 ms | 第二轮相对原生 | 原生 / A 第二轮输入吞吐 tok/s |
| --- | ---: | ---: | ---: | ---: |
| 4 | 322.58 | 446.54 / 418.73 | +29.81% | 1769 / 1658 |
| 8 | 423.81 | 563.06 / 551.01 | +30.01% | 3499 / 3031 |

额外的逐层日志实验中，四并发和八并发 TTFT P50 为 2081.89、564.46 ms。四并发前后两批差异很大，原因尚未定位。共记录 120 次正式 Prefill 层调用。八并发平均 Fanout 为 5.28，跨卡行数从 1,128,960 降至 745,392。按每行原生 4160 字节、A 另带 8 字节行号估算，Dispatch 有效载荷减少 33.85%，四并发减少 33.99%。此口径只统计逻辑数据载荷。A 仍有元数据交换、索引打包、P2P 提交和全局布局回填成本。两档实际请求均未观察到端到端收益。

关闭日志的第二轮两档首 Token ID 均 8/8 相同，完整序列各 5/8 相同，完整 logprobs 各 0/8。真实模型逐位一致性未通过。全部请求均完成，服务退出时 abort 模式下出现 Gloo 对端断开，已确认测试进程释放 GPU。

[微基准汇总](results/pro5000-ep8/token-micro/summary.csv) · [路由统计](results/pro5000-ep8/token-prefill.json) · [无日志复测](results/pro5000-ep8/token-warm.json) · [原生 CSV](results/prefill-pro5000-ep8-a-baseline/requests.csv) · [A CSV](results/prefill-pro5000-ep8-awarm-token_sparse/requests.csv)

```bash
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 8 bench/micro_ep.py token results/pro5000-ep8/repeat-token --rows 128 512 --topk 1 2 8 --shapes uniform local cross 75 --repeats 9 --seed 9017
.venv/bin/python bench/run_ep.py prefill-repeat-a baseline --ep 8 --count 8 --length 8 --concurrency 4 8 --seed 42
.venv/bin/python bench/run_ep.py prefill-repeat-a token_sparse --ep 8 --count 8 --length 8 --concurrency 4 8 --seed 42 --relaxed --min-token-rows 128 --log-token-stats
.venv/bin/python bench/run_ep.py prefill-repeat-awarm token_sparse --ep 8 --count 8 --length 8 --concurrency 4 8 4 8 --seed 42 --relaxed --min-token-rows 128
```

## 四卡 A100 实验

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
