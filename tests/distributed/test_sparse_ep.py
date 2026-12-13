# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU regression for sparse dispatch, empty ranks and round consistency."""

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import pytest


def check_transport(args, rank, config, device):
    import torch

    from bench.micro_ep import (
        BASE,
        DTYPE,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        TOKEN,
        build,
        determine_expert_map,
        get_forward_context,
        set_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )

    expert_map = determine_expert_map(4, rank, 64)[1].to(device)
    # A rank taking an early native fallback must not strand peers in metadata.
    sizes = torch.ones(4, dtype=torch.int32)
    x = torch.ones((1, 257), device=device, dtype=DTYPE)
    ids = torch.zeros((1, 1), device=device, dtype=torch.int32)
    weights = torch.ones((1, 1), device=device)
    with (
        set_forward_context(None, config, 1, sizes),
        get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True),
    ):
        for fault in ("config", "dtype", "route"):
            mode = "sparse_auto" if fault == "config" and rank == 3 else TOKEN
            pf = build(
                config, rank, device, 256, 128, 64, 1, mode, 1, args
            ).prepare_finalize
            local_ids = ids
            if rank == 3 and fault == "dtype":
                local_ids = ids.long()
            if rank == 3 and fault == "route":
                local_ids = ids + 64
            expected = "Invalid route metadata" if fault == "route" else "mismatch"
            with pytest.raises(RuntimeError, match=expected):
                pf.prepare(
                    x,
                    weights,
                    local_ids,
                    64,
                    expert_map,
                    False,
                    FUSED_MOE_UNQUANTIZED_CONFIG,
                )
    print("EP metadata fault checks passed", rank, flush=True)
    for k in (1, 2, 8):
        sizes = [5, 0, 3, 0]
        n = sizes[rank]
        ids = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [16, 17, 18, 19, 0, 1, 2, 3],
                [32, 16, 1, 48, 49, 17, 33, 2],
                [0, 16, 1, 17, 2, 18, 3, 19],
                [-1] * 8,
            ],
            dtype=torch.int32,
            device=device,
        )[:n, :k].contiguous()
        weights = (
            torch.arange(n * k, device=device, dtype=torch.float32).reshape(n, k) / 64
        )
        x = (torch.arange(n * 257, device=device).view(n, 257) % 31 + rank * 32).to(
            DTYPE
        )
        for mode in (BASE, TOKEN):
            kernel = build(config, rank, device, 256, 128, 64, k, mode, 1, args)
            pf = kernel.prepare_finalize
            with (
                set_forward_context(
                    None, config, n, torch.tensor(sizes, dtype=torch.int32)
                ),
                get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True),
            ):
                rx, _, _, ri, rw = pf.prepare(
                    x, weights, ids, 64, expert_map, False, FUSED_MOE_UNQUANTIZED_CONFIG
                )
                hit = (ri // 16 == rank).any(1)
                if mode == BASE:
                    ref = [v[hit].clone() for v in (rx, ri, rw)]
                else:
                    for actual, expected in zip((rx, ri, rw), ref):
                        assert torch.equal(actual[hit], expected)
                # Exact row and rank sentinels for the return path.
                partial = rx * (rank + 1) * hit[:, None]
                result = torch.empty_like(x)
                pf.finalize(result, partial, rw, ri, False, TopKWeightAndReduceNoOP())
                if mode == BASE:
                    reference = result
                else:
                    assert torch.equal(
                        result.view(torch.int16), reference.view(torch.int16)
                    )


def check_token_prefill(args, rank, config, device):
    """Reuse one EP8 mailbox across layers, changing sources and native steps."""
    import torch

    from bench.micro_ep import (
        BASE,
        DTYPE,
        build,
        determine_expert_map,
        get_forward_context,
        set_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.config import fp8_w8a16_moe_quant_config
    from vllm.model_executor.layers.fused_moe.prepare_finalize.token_ep8 import (
        TokenPrefillEP8,
    )

    torch.manual_seed(args.seed + rank)
    scales = torch.ones(32, device=device)
    quant = fp8_w8a16_moe_quant_config(scales, scales, block_shape=[128, 128])
    kernel = build(config, rank, device, 2048, 512, 256, 8, BASE, 1, args, marlin=quant)
    expert_map = determine_expert_map(8, rank, 256)[1].to(device)
    layers = [TokenPrefillEP8(str(i)) for i in range(2)]
    for layer in layers:
        layer.post_init_setup(kernel.fused_experts)
    mismatches = torch.zeros((), dtype=torch.int64, device=device)
    for step in range(args.steps):
        sizes = (
            [504] * 8,
            [128, 1, 2, 129, 1, 1, 3, 1],
            [1] * 8,
            [1, 1, 1, 1, 1, 1, 1, 256],
            [512] * 8,
        )[step % 5]
        shift = step % 8
        sizes = sizes[shift:] + sizes[:shift]
        n = sizes[rank]
        x = torch.randn((n, 2048), dtype=DTYPE, device=device)
        weights = torch.rand((n, 8), device=device)
        ids = torch.randint(256, (n, 8), dtype=torch.int32, device=device)
        if n == 1:
            ids.fill_(-1)
        elif step % 3 == 0:
            ids.copy_(torch.arange(8, device=device) + rank * 32)
        elif step % 3 == 1:
            ids.copy_(torch.arange(8, device=device) * 32)
        inputs = (x, weights, ids, 256, expert_map, False, quant)
        with (
            set_forward_context(None, config, n, torch.tensor(sizes)),
            get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True),
        ):
            ref, _, _, ri, rw = kernel.prepare_finalize.prepare(*inputs)
            actual, _, _, ai, aw = layers[step % 2].prepare(*inputs)
            if max(sizes) >= 128:
                hit = (ri // 32 == rank).any(dim=1)
                ref.masked_fill_(~hit[:, None], 0)
            mismatches += (ref.view(torch.int16) != actual.view(torch.int16)).sum()
            mismatches += (ri != ai).sum() + (rw != aw).sum()
    hits = sum(layer.hits for layer in layers)
    assert int(mismatches) == 0 and hits == args.steps - (args.steps + 2) // 5
    report = dict(rank=rank, steps=args.steps, hits=hits, errors=int(mismatches))
    (args.output / f"prefill{rank}.json").write_text(json.dumps(report))
    print(f"EP8 checked {report}", flush=True)


def worker(args, rank, config, device):
    import torch

    from bench.micro_ep import (
        BASE,
        DTYPE,
        TOKEN,
        MoEActivation,
        build,
        cases,
        determine_expert_map,
        get_forward_context,
        set_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.sparse_scheduler import analyze_routes

    with torch.inference_mode():
        check_transport(args, rank, config, device)
        for n in (0, 1, 3, 32, 77, 513):
            for k in (1, 2, 8):
                ids = torch.randint(-1, 64, (n, k), dtype=torch.int32)
                weights = torch.ones((n, k))
                ref = analyze_routes(ids, weights, rank, 64)
                gpu = analyze_routes(ids.cuda(), weights.cuda(), rank, 64)
                for key, value in vars(ref).items():
                    if key == "order":
                        for peer, count in enumerate(ref.summary[:4]):
                            assert torch.equal(
                                value[peer, :count], gpu.order[peer, :count].cpu()
                            )
                    else:
                        assert torch.equal(value, getattr(gpu, key).cpu())
        torch.manual_seed(args.seed + rank)
        w1 = torch.randn((16, 256, 256), device=device, dtype=DTYPE) * 0.02
        w2 = torch.randn((16, 256, 128), device=device, dtype=DTYPE) * 0.02
        expert_map = determine_expert_map(4, rank, 64)[1].to(device)
        native = build(config, rank, device, 256, 128, 64, 2, BASE, 2, args)
        tested = build(config, rank, device, 256, 128, 64, 2, TOKEN, 2, args)
        batches = []
        for _, _, sizes, ids, weights in cases(args, rank):
            if ids.shape[1] == 2:
                batches.append(
                    (
                        sizes,
                        torch.as_tensor(ids, device=device, dtype=torch.int32),
                        torch.as_tensor(weights, device=device),
                        torch.randn((sizes[rank], 256), dtype=DTYPE, device=device),
                    )
                )
        results = []
        counts = Counter()
        digest = hashlib.sha256()
        for kernel in (native, tested):
            outputs = []
            for i in range(args.steps):
                sizes, ids, weights, x = batches[i % len(batches)]
                with (
                    set_forward_context(
                        None, config, len(x), torch.tensor(sizes, dtype=torch.int32)
                    ),
                    get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True),
                ):
                    y = kernel.apply(
                        x.clone(),
                        w1,
                        w2,
                        weights,
                        ids,
                        MoEActivation.SILU,
                        64,
                        expert_map,
                        False,
                    )
                    outputs.append(y.clone())
                if kernel is tested:
                    plan = tested.prepare_finalize.last_plan
                    counts[plan.backend] += 1
                    digest.update(json.dumps(asdict(plan), sort_keys=True).encode())
            results.append(torch.cat(outputs).view(torch.int16))
        assert torch.equal(*results)
        assert set(counts) == {TOKEN}
        report = dict(
            plans=digest.hexdigest(), counts=counts, rows=len(results[0]), errors=0
        )
        (args.output / f"check{rank}.json").write_text(json.dumps(report))
        print(rank, report, flush=True)


@pytest.mark.distributed
def test_four_rank_sequence(tmp_path):
    root = Path(__file__).resolve().parents[2]
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        VLLM_NO_USAGE_STATS="1",
        TORCH_NCCL_ASYNC_ERROR_HANDLING="1",
        OMP_NUM_THREADS="1",
    )
    env["PYTHONPATH"] = os.pathsep.join([str(root), env.get("PYTHONPATH", "")])
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=4",
            __file__,
            "stress",
            str(tmp_path),
            "--steps",
            "1000",
            "--seed",
            "48071",
        ],
        env=env,
        check=True,
        timeout=360,
    )
    reports = [json.loads((tmp_path / f"check{r}.json").read_text()) for r in range(4)]
    assert len({r["plans"] for r in reports}) == 1
    assert all(sum(r["counts"].values()) == 1000 for r in reports)


if __name__ == "__main__":
    from bench.micro_ep import main

    main(check_token_prefill if int(os.environ["WORLD_SIZE"]) == 8 else worker)
