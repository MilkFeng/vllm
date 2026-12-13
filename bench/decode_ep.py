# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paired wall times for uninterrupted vLLM EP decode bursts, without delays."""

import csv
import json
from collections import Counter
from contextlib import ExitStack
from functools import cache
from itertools import product
from time import perf_counter_ns
from typing import cast

import torch
import torch.distributed as dist

from vllm.forward_context import DPMetadata, get_forward_context, set_forward_context
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.expert_map_manager import determine_expert_map
from vllm.model_executor.layers.fused_moe.sparse_scheduler import ACTIVE, AUTO, BASE


@cache
def decode_routes(folder, rank, trio):
    """Physical line order is preserved across appended trace sessions."""
    rows = []
    with (folder / f"rank{rank}.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["sizes"] != [1] * 4 or sum(row["active_send"]) != 1:
                continue
            if trio and sum(row["active_rank_mask"]) != 3:
                continue
            layer = int(row["layer_id"].split(".layers.")[1].split(".")[0])
            rows.append((row["ids"], row["weights"], layer))
    if not rows:
        raise ValueError(f"No matching decode routes in {folder}")
    return rows


def marlin_layers(folder, rank, device):
    """Read the local 64 experts per layer and use vLLM's W8A16 repacker."""
    from safetensors import safe_open

    from vllm.model_executor.layers.fused_moe.config import fp8_w8a16_moe_quant_config
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        prepare_fp8_moe_layer_for_marlin,
    )

    index = json.loads((folder / "model.safetensors.index.json").read_text())
    spec = torch.nn.Module()
    spec.num_experts = 64
    spec.hidden_size = 2048
    spec.intermediate_size_per_partition = 512
    spec.weight_block_size = [128, 128]
    spec.orig_dtype = torch.bfloat16
    layers = {}
    with ExitStack() as stack:
        files = {}

        def read(key):
            shard = index["weight_map"][key]
            if shard not in files:
                files[shard] = stack.enter_context(
                    safe_open(folder / shard, framework="pt", device="cpu")
                )
            return files[shard].get_tensor(key)

        for layer in range(40):
            prefix = f"model.language_model.layers.{layer}.mlp.experts"
            keys = [f"{prefix}.{rank * 64 + i}" for i in range(64)]
            fields = []
            for suffix in ("weight", "weight_scale_inv"):
                for names in (("gate_proj", "up_proj"), ("down_proj",)):
                    tensors = [
                        read(f"{key}.{name}.{suffix}") for key in keys for name in names
                    ]
                    fields.append(
                        torch.stack(tensors)
                        .reshape(64, -1, tensors[0].size(1))
                        .to(device)
                    )
            w1, w2, s1, s2 = prepare_fp8_moe_layer_for_marlin(spec, *fields)
            quant = fp8_w8a16_moe_quant_config(s1, s2, block_shape=[128, 128])
            layers[layer] = w1, w2, quant
    return layers


def replay_work(args, shape, rank, rep, layers, expert_map):
    routes = decode_routes(args.replay, rank, shape == "trio")
    start = rep * args.burst
    rows = [routes[i % len(routes)] for i in range(start, start + args.burst)]
    ids, weights, numbers = zip(*rows)
    device = expert_map.device
    ids = torch.tensor(ids, device=device, dtype=torch.int32)
    weights = torch.tensor(weights, device=device, dtype=torch.float32)
    x = torch.randn((args.burst, 1, 2048), dtype=torch.bfloat16, device=device)
    indices = numbers if args.marlin else (0,) * args.burst
    work = []
    for a, w, i, layer in zip(x, weights, ids, indices):
        w1, w2, _ = layers[layer]
        work.append((a, w1, w2, w, i, MoEActivation.SILU, 256, expert_map, False))
    return [1] * 4, work, indices


def inputs(shape, n, k, rank, src, experts, w1, w2, expert_map, burst):
    per = experts // 4
    peer = (src + 1) % 4
    sizes = [0] * 4
    sizes[src] = n
    if shape in ("padded", "all"):
        sizes = [n] * 4
    elif shape in ("pair", "exchange"):
        sizes[peer] = n
    rows = sizes[rank]
    x = torch.randn((burst, rows, w1.shape[-1]), device=w1.device, dtype=w1.dtype)
    weights = torch.rand((burst, rows, k), device=w1.device)
    weights = weights / weights.sum(-1, keepdim=True)
    ids = torch.rand((burst, rows, per), device=w1.device).topk(k).indices.int()
    if shape == "padded" and rank != src:
        ids.fill_(-1)
        weights.zero_()
    elif shape == "fan":
        ids[..., ::2] += peer * per
        ids[..., 1::2] += src * per
    elif shape == "exchange":
        ids += (src if rank == peer else peer) * per
    elif shape in ("remote", "padded"):
        ids += peer * per
    elif shape in ("local", "pair", "all"):
        ids += rank * per
    else:
        raise ValueError(shape)
    args = [
        (a, w1, w2, w, i, MoEActivation.SILU, experts, expert_map, False)
        for a, w, i in zip(x, weights, ids)
    ]
    return sizes, args


def measure(args, rank, config, device, build):
    h, intermediate, e = (4096, 2048, 64) if args.wide else (2048, 512, 256)
    torch.manual_seed(args.seed + rank)
    if args.marlin:
        if (
            args.wide
            or args.topk != [8]
            or args.rows != [1]
            or set(args.shapes) - {"trio", "mixed"}
        ):
            raise ValueError("Marlin replay requires single-token Qwen4 routes")
        layers = marlin_layers(args.marlin, rank, device)
    else:
        w1 = (
            torch.randn(
                (e // 4, 2 * intermediate, h), device=device, dtype=torch.bfloat16
            )
            * 0.02
        )
        w2 = (
            torch.randn((e // 4, h, intermediate), device=device, dtype=torch.bfloat16)
            * 0.02
        )
        layers = {0: (w1, w2, None)}
    expert_map = determine_expert_map(4, rank, e)[1]
    assert expert_map is not None
    expert_map = expert_map.to(device)
    mode = AUTO if args.calibration else ACTIVE
    writer = None
    with (args.output / f"rank{rank}.csv").open("x") as f:
        for k in args.topk:
            kernels = {
                (p, layer): build(
                    config,
                    rank,
                    device,
                    h,
                    intermediate,
                    e,
                    k,
                    p,
                    2,
                    args,
                    marlin=quant,
                    layer=f"bench.layers.{layer}.mlp.experts",
                )
                for p in (BASE, mode)
                for layer, (_, _, quant) in layers.items()
            }
            for n, shape in product(args.rows, args.shapes):
                if k == 1 and shape == "fan":
                    continue
                warmup = args.repeats if args.marlin else 2
                for rep in range(-warmup, args.repeats):
                    src = rep % 4
                    if shape in ("trio", "mixed"):
                        if (h, n, k) != (2048, 1, 8):
                            raise ValueError("Use --topk 8 --rows 1 for Qwen4 replay")
                        src = -1  # Each recorded step carries its own source.
                        sizes, work, indices = replay_work(
                            args, shape, rank, rep, layers, expert_map
                        )
                    else:
                        indices = (0,) * args.burst
                        w1, w2, _ = layers[0]
                        sizes, work = inputs(
                            shape, n, k, rank, src, e, w1, w2, expert_map, args.burst
                        )
                    runs = {}
                    times = {}
                    selected = Counter()
                    with (
                        set_forward_context(
                            None,
                            config,
                            sizes[rank],
                            torch.tensor(sizes, dtype=torch.int32),
                        ),
                        cast(
                            DPMetadata, get_forward_context().dp_metadata
                        ).sp_local_sizes(1, use_ep=True),
                    ):
                        for policy in (BASE, mode) if rep % 2 == 0 else (mode, BASE):
                            jobs = [
                                (kernels[policy, layer], (item[0].clone(), *item[1:]))
                                for item, layer in zip(work, indices, strict=True)
                            ]
                            dist.barrier()
                            torch.accelerator.synchronize()
                            start = perf_counter_ns()
                            out = []
                            for kernel, item in jobs:
                                out.append(kernel.apply(*item))
                                plan = getattr(
                                    kernel.prepare_finalize, "last_plan", None
                                )
                                selected[plan.backend if plan else BASE] += 1
                            torch.accelerator.synchronize()
                            times[policy] = (
                                (perf_counter_ns() - start) / 1000 / args.burst
                            )
                            runs[policy] = torch.cat(out).view(torch.int16)
                    assert torch.equal(runs[mode], runs[BASE]), (shape, rank, k, n, rep)
                    if rep < 0:
                        continue
                    stats = kernels[mode, indices[-1]].prepare_finalize.stats
                    row = dict(
                        rank=rank,
                        shape=shape,
                        source=src,
                        n=n,
                        k=k,
                        h=h,
                        repeat=rep,
                        burst=args.burst,
                        native=times[BASE],
                        candidate=times[mode],
                        selected=selected[ACTIVE],
                        native_decode=stats.get("native_decode", False),
                        analysis=stats.get("analysis_us", 0),
                        metadata=stats.get("metadata_us", 0),
                        decision=stats.get("decision_us", 0),
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                f.flush()
            if rank == 0:
                print("completed K", k, flush=True)
    dist.barrier()
