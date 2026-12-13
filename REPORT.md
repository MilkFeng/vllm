# 基于 vLLM 的 MoE 多粒度稀疏通信与活跃 Rank 调度优化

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

## 八卡仅在 Decode 启用 Feature B

8×RTX PRO 5000，EP=DP=8，TP=1，本地 Qwen4-35B-A3B-FP8，Marlin W8A16，BF16 激活，模型级 eager。原生和上一版复用已有结果。本次只启动新版服务，按同一顺序向 0 至 7 卡各发一条 ShareGPT 请求，单并发，每条生成 16 个 Token。下表包含全部 8 条配对请求。

| 路径 | TTFT P50 ms | TPOT P50 / P95 ms | 请求总延迟 P50 ms |
| --- | ---: | ---: | ---: |
| 原生 AG/RS | 251.55 | 115.32 / 120.81 | 1983.98 |
| 上一版 B + Marlin 局部图 | 271.78 | 105.11 / 111.52 | 1855.04 |
| 仅 Decode 启用 B + Marlin 局部图 | 259.75 | 106.26 / 112.08 | 1851.24 |

在已有 DP 同步中汇总真实 Prefill 标记。八卡仅在全组有一个真实 Decode Token 时进入 B。Prefill、混合批、全空或多 Token 直接使用原生模块。40 层均在前两次 Decode 调度中命中过 IPC。首次 BF16 归约顺序和局部图回放检查通过。

8/8 条 TTFT 低于上一版，P50 下降 12.03 ms，仍高于原生 8.20 ms。剔除两侧第一条后，原生和新版 TTFT P50 分别为 251.12 和 257.83 ms。新版 TPOT P50 比上一版增加 1.09%，比原生降低 7.86%，请求总延迟 P50 比原生降低 6.69%。局部图也贡献了 Decode 收益。分次运行的小样本无法量化调度本身的耗时。

与原生相比，首 Token ID 一致 8/8，完整序列一致 5/8，完整 logprobs 一致 4/8。来源 0、3、7 的生成结果分别在第 2、5、3 个 Token 首次分歧。这三条的首 Token logprob 在原生 Prefill 分支就有差异，起因待定位。全模型逐位一致性尚未通过。8 条请求均成功完成，服务随后以 abort 模式关闭，部分 worker 在 dummy forward 中记录了 Gloo 对端断开。已确认测试 GPU 进程退出。

[配对统计](results/pro5000-ep8/decodeonly-paired.json) · [逐请求 CSV](results/pro5000-ep8/decodeonly-active_rank_sparse/requests.csv)

```bash
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
.venv/bin/python bench/run_ep.py pro5000-ep8/repeat-decodeonly baseline active_rank_sparse --ep 8 --count 8 --offset 16 --length 16 --concurrency 1 --seed 42
```

## RTX PRO 5000 八卡单并发 Decode 优化

沿用上轮八卡 Qwen4-35B-A3B-FP8 服务和相同 8 条 ShareGPT 请求，每条生成 16 个 Token。仅本次优化版本重新启动服务。每列分位数按 8 个请求统计，TPOT 为单个请求首次和末次 Token 到达的时间差除以 15。

| 路径 | TPOT P50 / P95 ms | TTFT P50 ms | 请求延迟 P50 ms | 两端均去首条后生成 token/s |
| --- | ---: | ---: | ---: | ---: |
| 上轮原生 AG/RS | 115.32 / 120.81 | 251.55 | 1983.98 | 7.99 |
| 上轮强制 B | 121.57 / 125.47 | 277.40 | 2112.73 | 7.58 |
| B + 合并提交 + Marlin 局部图回放 | 105.11 / 111.52 | 271.78 | 1855.04 | 8.58 |

优化版 8/8 条 TPOT 低于原生，P50 较原生下降 8.85%，较旧 B 下降 13.53%。TTFT P50 较原生增加 20.24 ms。包含全部请求时，三组按生成数除以总请求延迟分别为 7.32、7.57 和 8.55 token/s。原生首条 TTFT 达到 1728 ms，表中吞吐额外给出对称剔除首条后的结果。

此次收益来自两项改动的合计。无 trace 的正常路径在一次 C++ 调用中完成路由交换、校验和 IPC 发送，仍需等待 metadata。Marlin 在固定的八行输入上录制本地专家计算并回放，未命中专家的 Rank 跳过计算。40 层都有 IPC 命中记录。首次回放对同一层输入比较 eager 和图输出的 BF16 位模式，失败则退回 eager。服务保持模型级 eager，原生对照采用原有 AG/RS 和 eager 专家。此次未单独量化两项改动各自的贡献。

优化版与原生的生成序列有 6/8 条完全相同，logprobs 有 3/8 条完全相同。全模型逐位等价和多并发收益有待验证。实验使用 `active_rank_sparse` 显式开启。

[配对汇总](results/pro5000-ep8/graph-paired.json) · [请求数据](results/pro5000-ep8/graph-active_rank_sparse/requests.csv)

## RTX PRO 5000 八卡首次实测

实验分支 `exp/pro5000-ep8` 基于 `6aa8fc0`。8×RTX PRO 5000 72GB Blackwell，PHB，56 个有向卡对均支持 P2P。EP=DP=8、TP=1、eager、本地 Qwen4-35B-A3B-FP8、Marlin W8A16。八卡 B 单独适配每卡物理一行且全组只有一个有效来源的 Decode，按 mask 用 CUDA IPC 分发和回收，按实测 BF16 顺序归约。40 层均记录过 IPC 命中。多来源、全活跃和尺寸不匹配的轮次回退 AG/RS。

为缩短租用时间，仅取两端相同的前 8 条单并发 ShareGPT 请求，每张卡轮流作为来源，温度 0，每条输出 16 个 Token。原生与强制 B 的 TPOT P50 为 115.32 和 121.57 ms，B 慢 5.42%，8 对中 1 对更快。TTFT P50 为 251.55 和 277.40 ms。原生第一条 TTFT 为 1728 ms，全 8 条按输出数除以请求延迟之和，分别为 7.32 和 7.57 token/s。两边同时剔除第一条后为 7.99 和 7.58 token/s。生成序列完全相同 5/8，logprobs 完全相同 3/8，八卡全模型逐位等价待验证。建议默认保留原生。

[配对统计](results/pro5000-ep8/paired.json) · [原生](results/pro5000-ep8/pair-baseline/requests.csv) · [强制 B](results/pro5000-ep8/pair-active_rank_sparse/requests.csv)

```bash
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 OMP_NUM_THREADS=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
.venv/bin/python bench/run_ep.py pro5000-ep8/rerun baseline active_rank_sparse --ep 8 --count 8 --offset 16 --length 16 --concurrency 1 --seed 42
```

## 四卡实验总结与八卡交接

本次在 `feat/rank-sparse` 上完成 Feature B，继承 `feat/token-sparse` 的 `8cad1cc`。基线源码为 vLLM `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6`。单机 4×A100-SXM4-40GB，卡间 PHB，EP=DP=4，TP=1，eager。真实请求只使用本地 Qwen4-35B-A3B-FP8、Marlin W8A16 和 BF16 激活。

| 测量范围 | 原生 AG/RS | 实验路径 | 结论 |
| --- | ---: | ---: | --- |
| A，大批量低远端比例，合成 BF16 双槽 P50 | 6.244 ms | 5.118 ms | 每卡 512 行，远端唯一行比例≤40%，约 1.22 倍 |
| B，三卡活跃，新请求 Marlin 回放 P50 | 432.99 µs | 398.14 µs | 两批共 57 组配对全部更快，降幅约 8% |
| B，完整单 Token 混合回放 P50 | 429.50 µs | 581.51 µs | 1400 次中 986 次全活跃，强制 B 慢 35.39% |
| B，真实服务单并发生成吞吐 | 8.92 token/s | 8.41 token/s | 强制 B 下降 5.64% |
| B，真实服务四并发生成吞吐 | 38.33 token/s | 36.04 token/s | 强制 B 下降 5.99% |

**真实请求默认使用原生 AG/RS。** A 通过按 Token 和目标去重减少去程传输。B 在单来源小批量 Decode 中跳过空卡的数据收发、专家和回程等待，后续全组同步仍有等待。三卡回放的输入、专家部分和及结果已通过同输入影子对照，独立服务间的生成序列存在差异。当前没有全模型逐位等价或自然混合负载端到端加速的结论。

### EP=8 的路由估算与实现边界

将两批四卡路由中的 256 个专家按连续 ID 分为八组，每卡 32 个。对每次层调用，活跃集合取有效来源和目标专家所在 Rank 的并集。四卡用记录的来源，八卡均匀枚举相同数量的来源卡组合。单来源样本共 4200 次，包含预热和追加采集。下表中的百分比是可退出的机会，八卡吞吐和延迟待实机验证。[路由估算](results/summary/b-ep8-estimate.csv)

| 场景 | 平均活跃卡数 | 至少一卡可退出 | 至少两卡可退出 |
| --- | ---: | ---: | ---: |
| EP=4，单 Token 实际路由 | 3.68 | 30.36% | 1.62% |
| EP=8，单 Token 估算 | 5.59 | 98.97% | 84.92% |
| EP=8，四个来源各一个 Token，840 次估算 | 7.87 | 11.94% | 0.82% |

**当前后端限定 EP=4。** `vllm/config/parallel.py` 在 DP=8 时回退原生，`bench/serve.sh` 和 `bench/micro_ep.py` 的设备映射也固定为四卡。迁移后先记录八卡拓扑、P2P 和 NCCL 环境，再采集原生 EP=8 基线。优先验证单 Token 下五卡或六卡活跃的场景，两者合计 73.70%。远端目标均值从 2.68 增至 4.59，需扩展调度器的计数和掩码、CUDA IPC 缓冲及同步协议，并用新拓扑重新验证 BF16 归约顺序和校准阈值。

复跑时使用本地 `/root/Qwen4-35B-A3B-FP8` 及其 `tokenizer-compat`，请求文件为 `results/sharegpt.json`。四卡原始路由、服务日志和 Nsight 时间线保存在迁移包的 `results/` 中。仓库中的汇总可直接查看。

## 四卡实验明细

### Feature B 三卡活跃、单卡退出的 Decode

在 `feat/rank-sparse` 上，单机四张 A100、PHB、EP=DP=4、TP=1。单个有效 Token、四卡物理长度均为 1、来源发给两张远端卡时，**两套 Qwen4 路由回放的每层 P50 降低 8.21% 和 8.05%**。强制 B 对自然混合流量仍有负收益，线上默认保留原生 AG/RS。

| FP8 Marlin 回放 | 调用数 | 配对更快 | 原生 → B P50 µs | P95 µs | P99 µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| [初始三卡路由](results/summary/b3-marlin-first.csv) | 816 | 34/34 | 424.75 → 389.87 | 438.21 → 400.89 | 443.06 → 403.35 |
| [新请求三卡路由](results/summary/b3-marlin.csv) | 391 | 23/23 | 432.99 → 398.14 | 441.00 → 411.29 | 489.40 → 422.69 |
| [新请求全部单 Token 路由](results/summary/b3-marlin-mixed.csv) | 1400 | 1/35 | 429.50 → 581.51 | 455.54 → 608.66 | 705.26 → 658.21 |

每个 Rank 从本地 Qwen4-35B-A3B-FP8 加载每层 64 个专家，使用 vLLM 的 Marlin W8A16 重排和 FusedMoEKernel。按记录的层号选择 40 层中的实际权重，保留四卡真实 ID、路由权重、来源和 dummy 行，BF16 隐藏向量用固定种子生成。预热一遍，交替改变两条路径的先后顺序，按 24、17、40 次连续调用分组，取各卡从入口到同步的最大墙钟时间除以组内调用数。表中分位数描述组均值。每组输出按 BF16 位模式校验。分桶只用于评估，调度器读取在线元数据。三卡组剔除了其他轮次，真实切换开销见混合组。

第一批包含之前两次追加的采集。第二批来自独立 ShareGPT 请求及预热，391 次三卡调用中 375 次来源也算专家，16 次只在两个远端计算。另有 986 次四卡活跃、23 次两卡活跃。回放三卡组每个批组末次调用的四卡样本中，分析、metadata、决策的中位数分别为 24.92、45.17 和 7.58 µs。全活跃时强制 B 已支付规划和同步成本，还需回退原生。按有效边估算，三卡每轮发出两份 4160 字节、收回两份 4096 字节，合计 16512 字节。原生含 dummy 的 AG/RS 逻辑量为 99072 字节。该估算排除了 metadata 和信号，实际 PCIe 流量尚未测量。

真实服务另用 16 条 ShareGPT 请求、每条输出 8 个 Token、相同种子和 GPU 顺序，无影子校验和 trace。单并发原生与强制 B 分别为 8.92 和 8.41 token/s，TPOT P50 为 88.82 和 95.69 ms。四并发为 38.33 和 36.04 token/s，TPOT P50 为 89.94 和 96.60 ms。两档各有 12/16 和 9/16 条生成序列完全一致，完整 logprobs 各有 8/16 和 0/16 条相同。跨服务全模型逐位等价仍待验证。[服务指标](results/summary/b3-real.csv)

同一输入下的真实服务逐层影子对照中，391 次三卡调用的 1564 条 Rank 记录全部通过派发行、专家部分和及结果逐位核对。第 63 步第 11 层停服全空轮次只落盘三卡，已剔除。混合回归 1000 批通过，另测来源、空卡和归约顺序轮换。[影子统计](results/summary/b3-verified.json) · [测试日志](results/b3-final-tests.log)

独立 BF16 TritonExperts 诊断使用记录的路由和合成参数。Nsight 的 170 轮三卡回放分别出现 510 次 Dispatch 和 510 次 Combine 内核，数据阶段没有 NCCL collective。另在元数据后给空卡注入 1 ms 主机延迟，每次取三个活跃 Rank 中 Dispatch、专家、Combine 总用时的最大值。136 轮的中位数从 462.34 变为 498.18 µs。排除组间 barrier 后，上一轮活跃卡的下轮 metadata 最大值中位数从 53.60 升至 726.56 µs。当前层数据阶段跳过空卡，后续全组同步仍会等待。[时间线](results/b3-timeline.nsys-rep) · [内核统计](results/summary/b3-nsys.csv) · [延迟明细](results/summary/b3-delay.csv)

#### 复跑三卡实验

在仓库根目录运行，使用新输出目录。旧路由放在 `results/trace-token`，第二组由以下命令采集。若新采集的三卡调用总数有变化，调整每组长度和重复次数以覆盖一遍。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=1
.venv/bin/python bench/run_ep.py trio-check active_rank_sparse --verify --record-routes --count 4 --seed 2027 --offset 32
.venv/bin/python bench/run_ep.py trio-real baseline active_rank_sparse --count 16 --offset 16 --seed 42
trio_launch=(.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 4 bench/micro_ep.py decode)
trio_args=(--topk 8 --rows 1 --marlin /root/Qwen4-35B-A3B-FP8)
trio_new=(--seed 40403 --replay results/trio-check-active_rank_sparse)
"${trio_launch[@]}" results/trio-first "${trio_args[@]}" --shapes trio --burst 24 --repeats 34 --seed 30517 --replay results/trace-token
"${trio_launch[@]}" results/trio-new "${trio_args[@]}" --shapes trio --burst 17 --repeats 23 "${trio_new[@]}"
"${trio_launch[@]}" results/trio-mixed "${trio_args[@]}" --shapes mixed --burst 40 --repeats 35 "${trio_new[@]}"
.venv/bin/python bench/decode_summary.py results/trio-first results/trio-new results/trio-mixed --output results/trio-comparison.csv
trio_diag=(--topk 8 --rows 1 --shapes trio --burst 17 --repeats 8 --trace)
"${trio_launch[@]}" results/trio-no-delay "${trio_diag[@]}" "${trio_new[@]}" --delay 0
"${trio_launch[@]}" results/trio-delay "${trio_diag[@]}" "${trio_new[@]}" --delay 1
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --output=results/trio-timeline --export=sqlite "${trio_launch[@]}" results/trio-traced "${trio_diag[@]}" "${trio_new[@]}"
```

### 此前 Feature B 单卡活跃实验

在单机四卡上，**仅一个来源有 1、2、4、8 或 16 行，所有有效专家均在该来源卡，另外三卡输入长度为零**时，自动模式把每层耗时 p50 从 606.54 降至 518.83 µs，下降 14.46%。p95 从 623.50 降至 577.42 µs。p99 从 646.83 增至 781.52 µs。180 组配对中 173 组更快。K=1/2/8，H=2048、I=512、E=256，使用真实 vLLM FusedMoEKernel 和 BF16 TritonExperts，专家参数、激活和路由为合成输入。

| 单个来源的 Token 数 | 原生 p50 µs | 自动 p50 µs | 降幅 | 更快组数 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 608.09 | 520.55 | 14.40% | 35/36 |
| 2 | 604.29 | 518.44 | 14.21% | 34/36 |
| 4 | 606.92 | 511.29 | 15.76% | 34/36 |
| 8 | 606.40 | 516.64 | 14.80% | 35/36 |
| 16 | 604.67 | 548.10 | 9.36% | 35/36 |

每个样本连续执行 40 次同一层，入口前 barrier，出口同步，取四卡墙钟最大值除以 40。每轮随机更换专家、输入和权重系数，组内保持路由类别，组间轮换来源并交换先跑次序。每个组合预热两组，随后测 12 组。每次保留所有输出并按 BF16 位模式比较。测量包括元数据、主机等待、计划、通信、专家、回程和切换。最后一轮活跃卡的规划时间中位数为 116.5 µs，其中统计 66.1、元数据 41.8、决策 7.4 µs。空卡较早进入下轮元数据，四卡规划中位数为 427.4 µs。

先用 seed 91437 校准，p50 从 572.89 降到 501.79 µs，p95 从 596.87 降到 561.45 µs。切换开销预算取 25 µs。seed 675481 首次独立验证 p50 降 11.23%。减少回退路径日志与事件开销后，以 seed 832719 得到表中结果。其他场景均回退，仍有额外成本。单来源只发往远端时 p50 增加 6.53%，两个本地来源增加 2.57%，有 padding 的远端场景增加 3.30%，四卡都活跃增加 3.27%，一个来源命中本地及一个远端时增加 6.68%。[校准结果](results/summary/b-cal40.csv) · [独立验证](results/summary/b-eval40.csv) · [最终分桶](results/summary/b-final40.csv) · [校准配置](results/summary/b-local.json)

强制 B 的单远端对照还测试了第一槽空卡延迟 1 ms 的情况。丢弃前 6 组后，120 组 Rank 0 第一槽耗时中位数从 1.772 降到 0.671 ms，连续两槽合计从 2.409 降到 1.974 ms，下降约 18%。[双槽明细](results/straggler-warp1/rank0.csv)

本地 Qwen4 严格影子采集在 2,375 个完整的非 profile 层次中，仅 40 次有真实任务且命中 B（24 次两卡、16 次三卡），另 215 次命中为全空。一卡活跃的轮次为零。共 1,020 条 Rank 层记录通过逐位校验。关服时第 63 步第 15 层的全空轮次只有 Rank 1、2、3 落盘，汇总单独记录并排除。真实路由和实验所用的 BF16 单来源窗口有明显差别。

本地 Qwen4 的新一轮无采集请求复测使用相同的 16 条 ShareGPT 请求。单并发原生和强制 B 分别为 8.91 和 7.55 token/s，四并发为 39.72 和 34.74 token/s。四并发 TPOT p50 为 86.55 和 100.79 ms。两档各有 12/16 条生成序列完全相同。模型端到端继续使用原生。小批量校准文件限定为 TritonExperts，禁止用于 Marlin。[请求明细](results/b-real-active_rank_sparse/requests.csv) · [汇总](results/summary/e2e.csv)

### 优化前的单边直传与第一版矩阵

基于 `feat/token-sparse` 的 `8cad1cc`。B 若全组只有一个来源、一个远端专家目标，直接传整份来源的隐藏状态、ID 和权重，回程直接写入来源输出。该场景天然保持行序。四卡轮换源和目标的输出与原生逐位相同。

每组 66 轮，去掉前六轮。8 行、H=2048、E=256、I=512 的四卡 BF16 微基准中，Rank 1 发给 Rank 0，Rank 2 和 3 在第一槽人为延迟 1 ms。Rank 0 第一槽中位数从原生 1.750 降为 0.973 ms，连续两槽从 2.373 变为 2.408 ms。无延迟时第一槽从 0.721 增至 0.994 ms。实测收益集中在慢卡存在时的当前数据阶段。见 [straggler-direct0 和 straggler-direct1](results/summary/straggler.csv)。

**A 的获益窗口是大批量且低远端行比例。** 在 H=4096、E=64、I=2048 的原生 vLLM BF16 专家路径上，四卡各 512 行、远端唯一行数占原生跨卡行数≤40%，种子 9017 的 44 次双槽对照全部更快。四卡最慢时间 p50 从 6.244 降到 5.118 ms，p95 从 6.852 降到 5.627 ms，约 1.22 倍。相同尺寸高密度组 p50 从 6.826 增到 7.356 ms。该收益限于微基准中的特定大批量。

**B 的目标是小批量 Decode。** 名义每卡 1 至 16 个 token，仅一卡活跃时，短包复用和本地直通后的双槽 p50 为 0.738 ms，原生 0.618 ms。两卡活跃时为 1.333 与 0.606 ms。B 能避免当前数据阶段对空卡的等待，在本机常规负载下仍需回退。见 [场景分桶](results/summary/scenarios.csv)。

单独的 [场景校准](results/summary/scenarios.json) 从首轮矩阵按上述窗口提取历史，首次采集没有切换记录，采用 25 µs 预算。种子 25790 的自动调度独立验证中，扣除首次重复后，双槽命中 A 共 30 次，p50 从 6.047 降到 5.000 ms，p95 从 6.808 降到 5.452 ms。33 次密集回退的 p50 从 6.619 变为 6.969 ms，1,260 次在分析前直接回退的 p50 从 0.772 变为 0.789 ms。全部输出逐位相同。[自动选择结果](results/summary/auto.csv)。

Qwen4 单独使用真实路由回放校准。新请求 offset 32、12 条、seed 2027 的原生与自动模式分别为单并发 8.65、8.82 token/s，四并发 38.34、38.93 token/s。两者均用原生 AG/RS，差值按运行波动处理。

本地 Qwen4-35B-A3B-FP8 第一轮测试由原生 AG/RS 获得最高端到端吞吐。融合路由分析后，四并发下 A、B、组合吞吐相对同轮基线分别下降 29.5%、13.1%、14.2%。自动策略保留原生路径。

| 融合版实测 | 并发 | TTFT p50 ms | TPOT p50 ms | 生成 token/s |
| --- | ---: | ---: | ---: | ---: |
| 原生 AG/RS | 1 | 209.08 | 92.14 | 8.72 |
| A | 1 | 239.73 | 129.93 | 6.56 |
| B | 1 | 235.57 | 112.69 | 7.04 |
| A+B | 1 | 230.89 | 110.60 | 7.42 |
| 原生 AG/RS | 4 | 207.73 | 91.92 | 36.49 |
| A | 4 | 235.03 | 143.25 | 25.74 |
| B | 4 | 223.60 | 110.07 | 31.72 |
| A+B | 4 | 238.87 | 112.44 | 31.29 |

逐请求输出在 `results/fused-*/requests.csv`。TTFT、TPOT、总延迟 p50/p95/p99、输入与输出吞吐在 [e2e.csv](results/summary/e2e.csv)。每组先预热 1 条，ShareGPT 首轮用户请求 offset 16 取 16 条，先串行再按四条一组等待全部完成，rank 取请求序号模四。每条贪心生成 8 个 token。TTFT 从 HTTP 请求开始到首 token，TPOT 为首末 token 间隔除以 7。吞吐以该组墙钟时间为分母，包含 prefill、decode、同步、调度和回退。每档仅 16 条，尾分位数受个别样本影响。跨轮次基线有波动，比较以同轮为准。

第一版使用多个 PyTorch 张量操作，四并发原生、A、B、组合、冷启动自动分别为 38.43、22.02、25.97、26.76、38.02 token/s。将目标掩码、计数、前缀和及压缩合并到 Triton 内核后，组合 TPOT 从 131.96 降到 112.44 ms。原始两轮分别保存为 `measured-*` 与 `fused-*`。

## 为什么传输少了仍然慢

1. **A 减少去程字节。** 4,040 组真实路由回放中，按远端源目标对计算，原生 Dispatch 576,076,800 B，A 为 411,464,960 B，降 28.6%。回程仍为 567,214,080 B，两程合计降 14.4%。估计包含 ID、权重、稀疏索引，另需每卡每层 216 B metadata。统计为逻辑载荷，实际 PCIe 流量还受 NCCL 算法和协议影响。
2. **A 的小消息成本高。** 每条非空边需要打包索引、隐藏状态、ID、权重，再解包并恢复 Standard 全局行布局。全尺寸占位保留了内存开销。原生等长 AG/RS 使用规则的集合通信。双槽矩阵去除第 1 次重复后，名义每卡 1 至 16 个 Token 的四卡最慢时间中位数，原生 659 µs，A 为 1,525 µs。
3. **B 的机会少。** K=8 的实际回放中 3,179 组四卡都活跃，另 776 组为保留归约次序而回退，只有 85 组（2.10%）真正使用活跃边。B 和组合的 Dispatch 与回程分别为 572,354,600 和 563,548,160 B。强制实验即使回退也已支付规划成本。40 个 MoE 层使每层 0.5 ms 的额外时间累积为每步约 20 ms。
4. **B 可以移除当前数据阶段对空卡的依赖。** 微基准令 Rank 1 的八行只发往 Rank 0，在 metadata 之后将 Rank 2、3 延迟 20 ms。Rank 0 Dispatch、专家、Combine 中位数分别从 350、394、190 µs 变为 373、401、199 µs；第二槽的 metadata 中位数从 0.353 增至 19.410 ms。等待移到了下一次全组同步。逐卡结果见 [delay.csv](results/summary/delay.csv)。
5. **时间线。** 对 [Nsight Systems 记录](results/ep-delay.nsys-rep) 按 NVTX 区间、CPU 启动线程、进程和 correlation ID 关联 CUDA 内核。24 次稀疏调用中 Dispatch 和 Combine 各有 48 次 NCCL SendRecv 启动，全部来自卡 0、1。专家内核只由卡 0 启动，数据区间中集合通信启动数为零。其余区间包括全组 metadata、微基准 barrier 和原生对照。详见 [nsys.csv](results/summary/nsys.csv)。

## 环境与实现

额外的长 Prefill 使用 8 条 ShareGPT 长输入，按本地 tokenizer 各取 504 Token，生成 8 Token，显式放宽 Marlin 保护。四并发 TTFT p50 从 233.05 增至 278.19 ms，A 与原生生成序列相同的请求为 5/8。串行同样为 5/8。强制模式也覆盖后续 Decode。长输入在本机 Qwen4 上仍未显示 A 的端到端收益。见 [请求结果](results/prefill-token_sparse/requests.csv)。

补充小批量实验用 H=2048、I=512、E=256 的 vLLM BF16 专家，Rank 1 发八行到 Rank 0，Rank 2、3 在第一槽数据阶段前延迟 1 ms，第二槽无延迟。去掉六轮预热后，60 轮 Rank 0 第一槽 p50 从原生 1.742 降至 B 的 1.243 ms，连续两槽则从 2.374 升至 2.664 ms。无延迟时第一槽为 0.682 与 1.183 ms。B 在人工制造的慢卡条件下缩短本轮活跃卡等待，未改善连续执行总时间。[逐卡延迟结果](results/summary/straggler.csv)。

结合上游 #43547、#44185、#48720 和 #60928 检查首轮一致性、空步、路径历史及异常传播，详见设计文档。[四卡校验日志](results/consensus-test.log)。测试覆盖元数据不一致，异步 NCCL 故障后的在线恢复仍缺实测。

- [环境快照](results/environment.json)，checkout `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6`，分支 `exp/moe-token-sparse-active-rank`。vLLM 0.35.0rc1.dev902，Python 3.14.7，PyTorch 2.14.0+cu130，CUDA runtime 与 nvcc 13.0，NCCL 2.30.7，驱动 595.84，Nsight Systems 2025.3.2。
- GPU 顺序 0,1,2,3，四张 A100-SXM4-40GB，所有卡对均为 PHB。启动设置 `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`，未指定 NCCL 算法或协议。进程启动参数见 [serve.sh](bench/serve.sh) 和各次运行的 command.json。
- 真实服务仅加载 `/root/Qwen4-35B-A3B-FP8` 的 33 个本地分片和 `tokenizer-compat`。[权重核验](results/weight-verification.log)。Qwen4 共 40 层，H=2048，I=512，每层 256 个路由专家，K=8，每卡 64 个。权重为块大小 128×128 的 FP8，A100 使用 Marlin W8A16 和 BF16 激活。纯 BF16 专家权重仅用于微基准。TP=1，EP=DP=4，eager，最大长度和每步 token 上限 512，最大序列数 16，禁用前缀缓存，显存利用率设为 0.88。
- [真实调用链](docs/MAP.md)，[设计、调度与回退](docs/DESIGN.md)。服务从 `vllm serve` 和 `/v1/completions` 进入。无采集的请求测量与开启 CUDA 事件、原生影子对照的调试执行分别保存。启动时本地 tokenizer 配置探测有报错日志，实测请求均完成并核验返回 token 数。

## 验证范围

本轮 [13 项测试](results/b3-final-tests.log) 全部通过。B 和组合模式分别连续执行 1,000 批，每种模式各有 564 次进入实验后端、436 次回退。四个进程的计划摘要相同，BF16 输出逐位匹配。测试还覆盖三卡归约及角色切换、单边源和目标轮换、多来源本地切片复用、元数据拒绝及恢复。

加固后的本地 Qwen4 四卡复测（seed 2027，offset 32，4 条请求各跑两档并发）共 2,384 次层调用。组合路径命中 264 次，其中 224 次为全空，真正有任务的为 40 次（23 次双卡、17 次三卡）。1,056 条 rank 层影子对照均逐位相同。其余 2,120 次回退由全活跃 1,388 次、Marlin 形状保护 360 次和归约顺序保护 372 次构成。单进程 PyTorch 历史峰值最大为 14,751,386,112 字节，包含预热和影子执行。见 [逐轮原始记录](results/fusedcheck-token_sparse_active_rank/)。

[微基准汇总](results/summary/micro.csv) 以每次调用的四卡最大耗时为样本，包含 kernel.apply、同步和回退，原始数据含首次编译。单槽为一次调用，双槽连续两次取平均，DBO 并发重叠尚未验证。矩阵 H=4096、E=64、I=2048，7 个 Token 数、3 个 K、7 类路由、3 类来源共 441 个组合，每组四策略、两种槽位、三次重复，每卡 10,584 行。20%、37.5%、60%、75% 为 rank 0 抽样权重，专家无放回抽样。空来源为仅 rank 0 有输入。两版矩阵均与原生 BF16 输出逐位相同。

[连续测试](results/distributed-test.log) 在同一调度器上连续运行 1,000 批，564 批组合与 436 批原生，四卡完整计划哈希相同，输出逐位一致。另有 [混合压力回归](results/stress/) 覆盖 K=1/2/8、单目标、全本地、全跨卡、全空、接收专用和不等长序列。257 维尾块测试核验真实 prepare/finalize 的行、ID、权重和标记结果；常规尺寸使用 vLLM 实际 TritonExperts。回放保留真实 ID 和权重，选各来源长度≤128 且至少一条有效路由的层调用，激活与 BF16 专家参数为合成张量。

严格影子测试使用同一层真实输入和本地 Marlin 权重。初版大 M 曾观测到部分和差异，所以只在全局 M=4 或 8 时放行严格 Marlin。加保护后 A、B、组合分别检查 8,060、1,056、1,040 条实际执行稀疏路径的 rank 层记录，传输行、专家部分和、最终输出均无位差。跨进程请求的生成序列存在差异，原生基线自身复跑也有差异。全模型逐位一致和任务质量等价仍待验证，实测自动策略保持原生。

## 规划与自动回退

四卡融合后回放结果，时间单位 µs。前两列为每轮四卡最慢用时，后续为所有 rank 的第二槽主机统计。规划合计按每条记录的分析、metadata、判断求和再统计。主机等待已经包含在 metadata 内。切换为第一槽有切换时四卡最大完成事件等待的 p95，未计未来可能发生的再编译。

| 策略 | 层 p50 | 层 p95 | 分析 p50 | metadata p50 | 其中主机等待 | 判断 p50 | 规划 p50/p95 | 切换 p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 | 578 | 726 | | | | | | |
| A | 1457 | 1826 | 213 | 237 | 158 | 39 | 495/1100 | 2.8 |
| B | 1036 | 1349 | 207 | 125 | 46 | 40 | 377/609 | 10.1 |
| A+B | 1026 | 1330 | 205 | 125 | 46 | 39 | 375/597 | 8.7 |

[校准文件](results/summary/calibration.json) 使用回放分位数，不读取测试序号、路由分布标签、种子或单批最快实现。所有强制路径的 p50、p95 均高于原生。自动模式在构造时直接选择原生 AG/RS。若有盈利校准数据，运行期间还需通过 fanout 分布、最大包长、活跃卡数、驻留、显存、精度和支持能力检查。CUDA Graph、非线性映射、EPLB、LoRA、非支持拓扑及 DBO 等由静态条件排除。量化方式及 CPU/GPU 同步限制见设计文档。

## 复跑

在 `/root/vllm-moe-sparse` 使用现有 CUDA 虚拟环境。选择新前缀和输出目录，避免混入之前的运行数据。汇总脚本默认读取本次已归档的系列名，可指向复制了同等目录结构的结果根目录。

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
.venv/bin/python -m pytest --noconftest -s -q tests/kernels/moe/test_sparse_scheduler.py tests/distributed/test_sparse_ep.py
.venv/bin/python bench/run_ep.py rerun token_sparse_active_rank token_sparse active_rank_sparse baseline --offset 16
.venv/bin/python bench/run_ep.py b-retest baseline active_rank_sparse --count 16 --offset 16
.venv/bin/python bench/run_ep.py b-reverify active_rank_sparse --verify --count 4 --seed 2027 --offset 32
.venv/bin/python bench/run_ep.py prefill-rerun baseline token_sparse --count 8 --relaxed
.venv/bin/python bench/run_ep.py calibrationtest baseline sparse_auto --seed 2027 --count 12 --offset 32 --calibration results/summary/calibration.json
.venv/bin/python bench/run_ep.py audit token_sparse active_rank_sparse token_sparse_active_rank --count 4 --verify
.venv/bin/python bench/run_ep.py rerun-check token_sparse_active_rank --count 4 --verify --seed 2027 --offset 32
.venv/bin/python bench/run_ep.py capture token_sparse --record-routes --count 4
export OMP_NUM_THREADS=1
launch=(.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node 4 bench/micro_ep.py)
"${launch[@]}" decode results/recal40 --burst 40 --repeats 16 --seed 91437 --shapes local remote pair
.venv/bin/python bench/decode_summary.py results/recal40 --output results/recal40.csv --calibrate results/recal40.json
"${launch[@]}" decode results/retest40 --burst 40 --repeats 12 --seed 832719 --calibration results/recal40.json
.venv/bin/python bench/decode_summary.py results/retest40 --output results/retest40.csv
"${launch[@]}" straggler results/retest-warp1 --steps 126 --delay 1 --seed 74073
"${launch[@]}" matrix results/rerun-matrix --repeats 3
"${launch[@]}" matrix results/rerun-target --repeats 5 --seed 9017
.venv/bin/python bench/scenarios.py
"${launch[@]}" matrix results/rerun-auto --repeats 4 --seed 25790 --calibration results/summary/scenarios.json
"${launch[@]}" stress results/rerun-stress --steps 1000 --seed 7823
"${launch[@]}" replay results/rerun-replay --seed 6771 --replay results/trace-token
"${launch[@]}" delay results/rerun-delay0 --steps 30
"${launch[@]}" delay results/rerun-delay20 --steps 30 --delay 20
"${launch[@]}" straggler results/rerun-straggler-0 --steps 66 --delay 0
"${launch[@]}" straggler results/rerun-straggler-1 --steps 66 --delay 1
nsys profile --sample=none --cpuctxsw=none --trace=cuda,nvtx --output=results/rerun-nsys --export=sqlite "${launch[@]}" delay results/rerun-timeline --steps 12 --delay 20
.venv/bin/python bench/summarize.py
```

[逐层 CSV](results/summary/layers.csv) 与 [路由汇总](results/summary/routes.json) 保留逐 rank 事件、活跃分布与回退。事件按 trace 记录汇总，剔除最大来源为 512 的启动 profile，仍含预热与 dummy 层。影子校验对照会额外执行原生路径，计时应使用无 verify 的采集。两个追加采集的 `trace-token` 会重启 step_id，回放以物理行顺序为准。原生服务和实验服务均以进程退出为异常恢复边界，NCCL 异步故障注入及组内热恢复尚未验证。
