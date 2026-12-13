# vLLM MoE EP 调用链

基线 checkout 为 `fcdb8ddb8c0ef6007ed7740611302387bde3d7c6`。目标部署为单机 DP=4、TP=1、EP=4。A100 上 `ParallelConfig._resolve_all2all_backend` 将默认 auto 解析成 `allgather_reducescatter`。

| 阶段 | 基线位置与数据流 |
| --- | --- |
| 模型入口 | `vllm/models/qwen4_exp/nvidia/model.py::Qwen4ExpSparseMoeBlock` 继承 `vllm/model_executor/models/qwen3_next.py::Qwen3NextSparseMoeBlock`，接收 decoder 的归一化隐藏状态，展成 `[T,2048]`。共享专家走模型原有路径。 |
| Router | `vllm/model_executor/layers/fused_moe/runner/moe_runner.py` 的 `_forward_impl` 调用 GateLinear 生成 logits，`_apply_quant_method` 调用 `router.select_experts`。同层目录 `router/fused_topk_router.py` 产生 `[T,8]` FP32 权重和 int32 全局专家 ID。`router/base_router.py` 处理 EPLB、ID 类型和 padding mask。 |
| 专家归属 | `fused_moe/layer.py::FusedMoEFactory` 构造 `ExpertMapManager`，`expert_map_manager.py::determine_expert_map` 生成全局专家到本地权重槽的表，远端为 -1。均匀线性布局中目标 Rank 为全局专家 ID 除以每卡专家数。 |
| 启动选择 | `fused_moe/all2all_utils.py::maybe_make_prepare_finalize` 与 `oracle/base.py` 将通信实现和专家内核绑定。 |
| Dispatch | FP8 方法进入 `modular_kernel.py::FusedMoEKernelModularImpl`。`prepare_finalize/naive_dp_ep.py::MoEPrepareAndFinalizeNaiveDPEPModular.prepare` 通过 EP coordinator 调用 `AgRsAll2AllManager.dispatch`。按源 Rank 顺序拼接 `[T,H]`、`[T,K]` 权重与 ID。Standard 布局行数为各来源实际长度之和。 |
| Combine | Qwen4 使用 `experts/marlin_moe.py::MarlinExperts`，微基准使用 `experts/triton_moe.py::TritonExperts`。专家映射过滤远端槽。默认 GEMM2 应用路由权重，本地 `moe_sum` 读原 TopK 槽，Finalize 接收到已归约的部分和。`naive_dp_ep.finalize` 调用 `combine_into_output`，按 DP token sizes ReduceScatter，恢复源 Rank 的本地 Token 顺序。 |
| 通信 | `vllm/distributed/parallel_state.py::GroupCoordinator` 持有设备组与 Gloo CPU 组。设备包装位于 `device_communicators/cuda_communicator.py`，路由在 `all2all.py::AgRsAll2AllManager`，NCCL 封装在 `pynccl.py`，另有 PyTorch ProcessGroupNCCL 的 AllToAll 和 P2P。 |
| Forward 顺序 | EP 组按 DP×PCP×TP 建立。DP padding 及 dummy batch 仍进入 forward，`forward_context.py::DPMetadata` 提供源行数。TP 与 PCP 可能改变通信组和行切分。 |
| 集合通信与捕获 | AG/RS 要求通信组参与并保持调用顺序。CUDA Graph 可以覆盖基线 MoE，具体取决于模型及编译模式。基线 P/F 的 DBO 通信流交接在 `naive_dp_ep.py::_comm_region`。实验主机元数据读取仅在 eager 下启用。 |

同目录的 `alltoall_batched.py` 是另一种固定容量 AllToAll 实现，CUDA 的默认 AG/RS 路径使用 Standard layout。

## 进程和事件顺序

`vllm/v1/worker/gpu/model_runner.py` 为实际输入和 dummy forward 设置 `is_padding`，非 profile 的 dummy 行经 TopK 屏蔽为 -1。DP 分组一致地进入每个 MoE 层。即使某进程只有 padding，它仍可能接收其他来源的专家任务。Worker 的进程同步、下一轮 DP 协调、Attention、共享专家和 KV cache 均由 vLLM 执行。

`vllm/distributed/device_communicators/all2all.py::AgRsAll2AllManager` 在本部署的非序列并行模式选 DP group。等长和变长分别经 `cuda_communicator.py` 与 `pynccl.py` 的 gather、scatter 接口实现，变长可拆成按根排序的 Broadcast 和 Reduce。基线要求全组同序进入。实验的 `prepare_finalize/sparse.py` 使用已有 EP device group 的 ProcessGroupNCCL，先全组 metadata，再按计划 `batch_isend_irecv`。Work.wait 将依赖交给当前 CUDA 流，切换前排空本层记录的完成事件。基线的 DBO 双流和 graph capture 依赖静态形状或调度，实验限定 eager 且关闭 ubatching。

配置解析在 `vllm/config/parallel.py`。CUDA communicator 和 `fused_moe/config.py` 复用 AG/RS 管理器，`all2all_utils.py` 在 Standard 模块化分支选择实验 P/F，原生构造函数承担冷启动和静态回退。

## 八卡 Feature A 的共享内存入口

`all2all_utils.py::maybe_make_prepare_finalize` 在显式开启共享内存与放宽精度时选择 `prepare_finalize/token_ep8.py::TokenPrefillEP8`。其 `prepare` 调用 `token_ep8.cu::prefill_pull8` 完成 GPU 握手、来源写入及按目标读取。专家和 Combine 复用原生模块。`bench/prefill_ab.py` 通过本机测试服务的 `bench/token_ab.py::TokenWorker` 在请求轮次之间进行原生、A 和影子模式切换。

## 仅 Decode 的 B 入口

`vllm/v1/worker/gpu/model_runner.py::gather_batch_req_state` 从 CPU 请求状态识别真实 Prefill。`gpu/dp_utils.py::sync_cudagraph_and_dp_padding` 在原有批次同步中汇总，`forward_context.py::DPMetadata.num_decode_tokens` 将结果共享给所有层。`prepare_finalize/sparse.py::DecodeOnlyImpl.apply` 直接调用原生模块或进入 B。八卡使用 `prepare_finalize/decode_ep8.py::ActiveDecodeEP8` 与 `DecodeGraphImpl`，动态通信位于 `prepare_finalize/active_decode.cu`，局部图只回放专家计算。
