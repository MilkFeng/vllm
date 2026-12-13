# Token 级稀疏 Dispatch

在单机 EP=DP=4、TP=1 的 vLLM eager 模块化专家路径中使用 `--all2all-backend token_sparse`，`baseline` 对应原生 AG/RS。CUDA Graph、LoRA、EPLB、动态专家映射、DBO 和不支持的形状回退原生。调用链见 [MAP.md](MAP.md)。

每个有效 TopK 槽根据线性专家映射计算目标 Rank。以 Token 的目标位图去重，保留 slot 到目标包内行的映射。仅本地命中时直接复用本地行，fanout≥3 时装入包的 dense 区域，其余远端行进入 sparse 区域。每个桶按原始索引稳定排列。一个目标包传输索引、BF16 隐藏向量、完整 ID 和 FP32 权重。每个专家仍计算自己的所有槽。

所有进程先交换 27 个 int64，核对轮次、层、配置、调度状态、dtype 和来源行数，根据各目标计数、fanout 直方图及显存能力形成一致计划。头信息或非法路由触发全组拒绝。空来源仍需进入 metadata 及最终 ReduceScatter。数据发送按源、目标、字段排序，跳过自环与零边。收端按来源长度前缀和及本地索引恢复 Standard 布局，缺失行用远端 ID 占位，保留全局 M 和原始 k 顺序。无入边时提供空专家输入，在 Combine 时补零部分和。

`sparse_auto` 从 `sparse_moe.calibration.paths.token_sparse` 读取 p50_us、p95_us、baseline_p50_us、baseline_p95_us 与 switch_us。两个分位数加切换成本均较低时才启用，支持 hidden、min_source 和 max_source 的校准区间。默认冷启动走原生，按全组 DP 长度排除不匹配场景，按有效远端行比例、fanout 直方图和载荷筛选。缺少正收益校准则直接构造原生后端。强制模式仍保留精度保护，Marlin 严格限制全局 M 为 4 或 8。
