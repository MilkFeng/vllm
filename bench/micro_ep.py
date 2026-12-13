# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""torchrun driver for vLLM Standard-layout BF16 EP dispatch and experts."""

import argparse
import csv
import json
import os
from datetime import timedelta
from itertools import product
from pathlib import Path
from time import perf_counter_ns, sleep
from typing import cast

import numpy as np
import torch
import torch.distributed as dist

from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.forward_context import DPMetadata, get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FUSED_MOE_UNQUANTIZED_CONFIG,
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.expert_map_manager import determine_expert_map
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEKernel
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.sparse import (
    SparseTokenPrepareAndFinalize,
)
from vllm.model_executor.layers.fused_moe.sparse_scheduler import (
    ACTIVE,
    BASE,
    BOTH,
    TOKEN,
)
from vllm.v1.worker.workspace import init_workspace_manager

BACKENDS = (BASE, TOKEN, ACTIVE, BOTH)
DTYPE = torch.bfloat16
ROUTES = ("uniform", "20", "37.5", "60", "75", "local", "cross")


def synthetic(n, k, route, rank, experts, rng, ep_size=4):
    per = experts // ep_size
    prob = np.ones(experts)
    if route == "local":
        prob[:] = 0
        prob[rank * per : (rank + 1) * per] = 1
    elif route == "cross":
        prob[rank * per : (rank + 1) * per] = 0
    elif route == "single":
        prob[per:] = 0
    elif route != "uniform":
        share = float(route) / 100
        prob[:per] = share
        prob[per:] = (1 - share) / (ep_size - 1)
    # Sample unique experts in slot order without replacement.
    scores = rng.exponential(size=(n, experts))
    scores[:, prob == 0] = np.inf
    ids = (scores / np.maximum(prob, 1e-30)).argsort(axis=1)[:, :k].copy()
    weights = rng.random((n, k), dtype=np.float32)
    return ids, weights / weights.sum(axis=1, keepdims=True)


def cases(args, rank):
    rng = np.random.default_rng(args.seed + rank)
    if args.suite == "token":
        peers = dist.get_world_size()
        for n, k, route in product(args.rows, args.topk, args.shapes):
            sizes = [n] * peers
            yield route, "equal", sizes, *synthetic(n, k, route, rank, 64, rng, peers)
        return
    if args.suite == "replay":
        with (args.replay / f"rank{rank}.jsonl").open() as f:
            for line in f:
                r = json.loads(line)
                if max(r["sizes"]) > 128 or sum(r["fanout_histogram"][1:]) == 0:
                    continue
                yield r["layer_id"], "replay", r["sizes"], r["ids"], r["weights"]
        return
    if args.suite == "matrix":
        for n, k, route, source in product(
            (1, 2, 4, 8, 16, 128, 512), (1, 2, 8), ROUTES, ("equal", "uneven", "empty")
        ):
            sizes = {
                "equal": [n] * 4,
                "uneven": [n, max(1, n // 2), max(1, n // 4), n + 1],
                "empty": [n, 0, 0, 0],
            }[source]
            yield route, source, sizes, *synthetic(sizes[rank], k, route, rank, 64, rng)
        return
    for i in range(args.steps):
        source = i % 4
        route = ("single", "cross", "uniform", "local", "local", "single", "75")[i % 7]
        sizes = [
            [0, 5, 0, 0],
            [3, 0, 4, 0],
            [1, 1, 1, 1],
            [1, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 1, 3, 7],
            [5, 1, 3, 0],
        ][i % 7]
        sizes = sizes[source:] + sizes[:source]
        if args.suite in ("delay", "straggler"):
            sizes = [0, 8, 0, 0]
            route = "single"
        k = (1, 2, 8)[i % 3]
        yield route, "mixed", sizes, *synthetic(sizes[rank], k, route, rank, 64, rng)


def build(
    config,
    rank,
    device,
    hidden,
    intermediate,
    experts,
    k,
    policy,
    slots,
    args,
    *,
    marlin=None,
    layer="bench",
):
    peers = config.parallel_config.data_parallel_size
    parallel = FusedMoEParallelConfig.make(1, 1, peers, 1, config.parallel_config)
    moe = FusedMoEConfig(
        num_experts=experts,
        experts_per_token=k,
        hidden_dim=hidden,
        intermediate_size=intermediate,
        num_local_experts=experts // peers,
        num_logical_experts=experts,
        activation=MoEActivation.SILU,
        device=device,
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=parallel,
        in_dtype=DTYPE,
        moe_backend="triton" if marlin is None else "marlin",
    )
    if marlin is None:
        impl = TritonExperts(moe, FUSED_MOE_UNQUANTIZED_CONFIG)
    else:
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            MarlinExperts,
        )

        impl = MarlinExperts(moe, marlin)
    if policy == BASE:
        pf = MoEPrepareAndFinalizeNaiveDPEPModular(False, peers)
    else:
        pf = SparseTokenPrepareAndFinalize(
            policy,
            layer,
            ep_size=peers,
            slots=slots,
            calibration=args.calibration,
            relaxed=args.relaxed,
            trace_dir=args.output if args.suite == "delay" or args.trace else None,
            delay_inactive_ms=(
                args.delay if args.suite in ("delay", "straggler", "decode") else 0
            ),
        )
    return FusedMoEKernel(pf, impl)


@torch.inference_mode()
def run(args, rank, config, device):
    if args.suite == "decode":
        from decode_ep import measure

        measure(args, rank, config, device, build)
        return
    hidden, intermediate, experts = (4096, 2048, 64)
    if args.suite in ("replay", "straggler"):
        hidden, intermediate, experts = 2048, 512, 256
    elif args.suite not in ("matrix", "token"):
        hidden, intermediate = 256, 128
    peers = config.parallel_config.data_parallel_size
    torch.manual_seed(args.seed + rank)
    w1 = (
        torch.randn(
            (experts // peers, 2 * intermediate, hidden), device=device, dtype=DTYPE
        )
        * 0.02
    )
    w2 = (
        torch.randn(
            (experts // peers, hidden, intermediate), device=device, dtype=DTYPE
        )
        * 0.02
    )
    expert_map = determine_expert_map(peers, rank, experts)[1]
    assert expert_map is not None
    expert_map = expert_map.to(device)
    kernels = {}
    out_file = args.output / f"rank{rank}.csv"
    writer = None
    with out_file.open("w") as f:
        for i, (route, source, sizes, ids, weights) in enumerate(cases(args, rank)):
            ids = torch.as_tensor(ids, dtype=torch.int32, device=device)
            weights = torch.as_tensor(weights, dtype=torch.float32, device=device)
            n, k = ids.shape
            x = torch.randn((n, hidden), dtype=DTYPE, device=device)
            inputs = (
                x,
                w1,
                w2,
                weights,
                ids,
                MoEActivation.SILU,
                experts,
                expert_map,
                False,
            )
            counts = torch.tensor(sizes, dtype=torch.int32)
            with (
                set_forward_context(None, config, n, counts),
                cast(DPMetadata, get_forward_context().dp_metadata).sp_local_sizes(
                    1, use_ep=True
                ),
            ):
                for slots in [1, 2] if args.suite in ("matrix", "token") else [2]:
                    modes = (BASE, "sparse_auto") if args.calibration else BACKENDS
                    if args.suite == "token":
                        modes = (BASE, TOKEN)
                    if args.suite == "stress":
                        modes = (BASE, (BOTH, ACTIVE, TOKEN)[(i // 3) % 3])
                    if args.suite == "delay":
                        modes = (BASE, BOTH)
                    if args.suite == "straggler":
                        modes = (BASE, ACTIVE)
                    for mode in modes:
                        key = (k, mode, slots)
                        if key not in kernels:
                            kernels[key] = build(
                                config,
                                rank,
                                device,
                                hidden,
                                intermediate,
                                experts,
                                k,
                                mode,
                                slots,
                                args,
                            )
                        kernel = kernels[key]
                        pf = kernel.prepare_finalize
                        for rep in range(args.repeats):
                            dist.barrier()
                            torch.accelerator.synchronize()
                            start = perf_counter_ns()
                            if args.suite == "straggler":
                                if mode == ACTIVE:
                                    pf.delay = args.delay
                                elif rank in (2, 3) and args.delay:
                                    sleep(args.delay / 1000)
                            results = [kernel.apply(*inputs)]
                            first_us = 0.0
                            if args.suite == "straggler":
                                torch.accelerator.synchronize()
                                first_us = (perf_counter_ns() - start) / 1000
                                if mode == ACTIVE:
                                    pf.delay = 0
                            first = getattr(pf, "stats", {})
                            if slots == 2:
                                results.append(kernel.apply(*inputs))
                            torch.accelerator.synchronize()
                            us = (perf_counter_ns() - start) / 1000 / slots
                            if mode == BASE:
                                ref = [r.clone() for r in results]
                            bad = sum(
                                int(
                                    (
                                        a.view(torch.int16) != b.view(torch.int16)
                                    ).count_nonzero()
                                )
                                for a, b in zip(results, ref)
                            )
                            err = max(
                                (
                                    float((a.float() - b.float()).abs().max())
                                    for a, b in zip(results, ref)
                                    if a.numel()
                                ),
                                default=0,
                            )
                            plan = getattr(pf, "last_plan", None)
                            stats = getattr(pf, "stats", {})
                            actual = plan.backend if plan else BASE
                            rows = (
                                sum(sizes) * (peers - 1)
                                if plan is None
                                else sum(
                                    sum(row) - row[j]
                                    for j, row in enumerate(plan.wire_count)
                                )
                            )
                            row = dict(
                                case=i,
                                repeat=rep,
                                rank=rank,
                                route=route,
                                source=source,
                                sizes=json.dumps(sizes),
                                hidden=hidden,
                                topk=k,
                                slots=slots,
                                requested=mode,
                                backend=actual,
                                us=us,
                                bad=bad,
                                max_abs=err,
                                active=sum(plan.active_rank_mask) if plan else peers,
                                reason=plan.fallback_reason
                                if plan
                                else stats.get("fallback_reason", ""),
                                dispatch_rows=rows,
                                dispatch_bytes=rows
                                * (2 * hidden + 8 * k + (8 if actual != BASE else 0)),
                                combine_rows=rows
                                if actual in (ACTIVE, BOTH)
                                else (peers - 1) * sum(sizes),
                                analysis_us=stats.get("analysis_us", 0),
                                metadata_us=stats.get("metadata_us", 0),
                                host_wait_us=stats.get("host_wait_us", 0),
                                decision_us=stats.get("decision_us", 0),
                                switch_us=first.get("switch_us", 0),
                                first_us=first_us,
                            )
                            if writer is None:
                                writer = csv.DictWriter(f, fieldnames=list(row))
                                writer.writeheader()
                            writer.writerow(row)
            if i % 50 == 0:
                f.flush()
                if rank == 0:
                    print("completed case", i, flush=True)
    dist.barrier()
    print("completed", out_file, flush=True)


def main(worker=run):
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "suite",
        choices=["matrix", "stress", "replay", "delay", "straggler", "decode", "token"],
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=31415)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--replay", type=Path, default=Path("results/trace-token"))
    parser.add_argument("--relaxed", action="store_true")
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--delay", type=float, default=0)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--burst", type=int, default=16)
    parser.add_argument("--topk", type=int, nargs="+", default=[1, 2, 8])
    parser.add_argument("--rows", type=int, nargs="+")
    parser.add_argument(
        "--shapes",
        nargs="+",
    )
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--marlin", type=Path, help="Local Qwen4 FP8 replay checkpoint")
    args = parser.parse_args()
    if not args.rows:
        args.rows = [128, 512] if args.suite == "token" else [1, 2, 4, 8, 16]
    if not args.shapes:
        args.shapes = (
            ["uniform", "local", "cross"]
            if args.suite == "token"
            else ["local", "remote", "pair", "fan", "padded", "all"]
        )
    if args.calibration:
        args.calibration = json.loads(args.calibration.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size != 4 and not (world_size == 8 and args.suite == "token"):
        raise ValueError("Expected four workers or eight for token")
    device = torch.device("cuda", rank)
    torch.accelerator.set_device_index(rank)
    pc = ParallelConfig(
        data_parallel_size=world_size,
        data_parallel_rank=rank,
        data_parallel_size_local=world_size,
        enable_expert_parallel=True,
        distributed_executor_backend="external_launcher",
        all2all_backend="allgather_reducescatter",
    )
    config = VllmConfig(parallel_config=pc)
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size, rank, local_rank=rank, timeout=timedelta(seconds=120)
        )
        initialize_model_parallel()
        init_workspace_manager(device)
        try:
            worker(args, rank, config, device)
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


if __name__ == "__main__":
    main()
