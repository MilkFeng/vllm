# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GPU regressions for sparse dispatch, empty ranks and protocol switches."""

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
        ACTIVE,
        BASE,
        BOTH,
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
            mode = "sparse_auto" if fault == "config" and rank == 3 else ACTIVE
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
        for mode in (BASE, TOKEN, ACTIVE, BOTH):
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


def check_three_active(args, rank, config, device):
    """Rotate peer roles and alternate IPC, native and empty-source rounds."""
    import torch

    from bench.micro_ep import (
        ACTIVE,
        BASE,
        DTYPE,
        FUSED_MOE_UNQUANTIZED_CONFIG,
        build,
        determine_expert_map,
        get_forward_context,
        set_forward_context,
    )
    from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
        TopKWeightAndReduceNoOP,
    )

    expert_map = determine_expert_map(4, rank, 256)[1].to(device)
    paths = [
        build(config, rank, device, 2048, 512, 256, 8, mode, 2, args).prepare_finalize
        for mode in (BASE, ACTIVE)
    ]
    for step in range(64):
        src = (step // 4) % 4
        peers = [(src + i) % 4 for i in (1, 2, 3)]
        peers.pop((step // 16) % 3)
        dest = [src, *peers]
        sizes = [1] * 4
        if step % 4 == 1:
            dest = peers
        elif step % 4 == 2:
            dest = list(range(4))
        elif step % 4 == 3:
            sizes = [int(r == src) for r in range(4)]
        n = sizes[rank]
        row = [64 * dest[i % len(dest)] + i for i in range(8)]
        ids = torch.tensor(
            [row if rank == src else [-1] * 8], device=device, dtype=torch.int32
        )[:n]
        weights = torch.full((n, 8), 0.125, device=device)
        x = torch.full((n, 2048), step + rank, device=device, dtype=DTYPE)
        with (
            set_forward_context(
                None, config, n, torch.tensor(sizes, dtype=torch.int32)
            ),
            get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True),
        ):
            for pf in paths:
                rx, _, _, ri, rw = pf.prepare(
                    x,
                    weights,
                    ids,
                    256,
                    expert_map,
                    False,
                    FUSED_MOE_UNQUANTIZED_CONFIG,
                )
                hit = (ri // 64 == rank).any(dim=1)
                if pf is paths[0]:
                    reference = [t[hit].clone() for t in (rx, ri, rw)]
                else:
                    for t, expected in zip((rx, ri, rw), reference):
                        assert torch.equal(t[hit], expected)
                    assert (pf.last_plan.token_policy == "decode_trio") == (
                        step % 4 < 2
                    )
                    if step % 4 < 2 and rank not in dest:
                        assert len(rx) == 0
                # Only a remote-first BF16 reduction preserves the unit term.
                value = 1 if rank == src else (512 if rank == peers[0] else -512)
                partial = torch.full_like(rx, value) * hit[:, None]
                result = torch.empty_like(x)
                pf.finalize(result, partial, rw, ri, False, TopKWeightAndReduceNoOP())
                if pf is paths[0]:
                    expected_output = result.view(torch.int16)
                else:
                    assert torch.equal(result.view(torch.int16), expected_output)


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
        ACTIVE,
        BASE,
        BOTH,
        DTYPE,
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
        check_three_active(args, rank, config, device)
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
        active = build(config, rank, device, 256, 128, 64, 2, ACTIVE, 2, args)
        for src in range(4):
            dst = (src + 1) % 4
            sizes = torch.zeros(4, dtype=torch.int32)
            sizes[src] = 3
            n = 3 if rank == src else 0
            x = torch.randn((n, 256), dtype=DTYPE, device=device)
            ids = torch.tensor(
                [[16 * dst, 16 * dst + 1]], device=device, dtype=torch.int32
            ).repeat(n, 1)
            weights = torch.tensor([[0.25, 0.75]], device=device).repeat(n, 1)
            inputs = (w1, w2, weights, ids, MoEActivation.SILU, 64, expert_map, False)
            with (
                set_forward_context(None, config, n, sizes),
                get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True),
            ):
                ref = native.apply(x.clone(), *inputs)
                actual = active.apply(x, *inputs)
                assert active.prepare_finalize.stats["single_edge"]
                assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
        # Reuse a padded local workspace, change the active pair and then the layout.
        for counts in ([0, 1, 3, 0], [0, 1, 3, 0], [3, 0, 0, 1], [0, 0, 5, 0]):
            n = counts[rank]
            x = torch.randn((n, 256), dtype=DTYPE, device=device)
            ids = torch.tensor(
                [[16 * rank, 16 * rank + 3]], device=device, dtype=torch.int32
            ).repeat(n, 1)
            weights = torch.tensor([[0.25, 0.75]], device=device).repeat(n, 1)
            inputs = (w1, w2, weights, ids, MoEActivation.SILU, 64, expert_map, False)
            with (
                set_forward_context(
                    None, config, n, torch.tensor(counts, dtype=torch.int32)
                ),
                get_forward_context().dp_metadata.sp_local_sizes(1, use_ep=True),
            ):
                ref = native.apply(x.clone(), *inputs)
                actual = active.apply(x, *inputs)
                assert active.prepare_finalize.last_plan.max_send_rows == 0
                assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
        tested = build(config, rank, device, 256, 128, 64, 2, BOTH, 2, args)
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
        counts = {}
        digest = hashlib.sha256()
        for mode, kernel in ((BASE, native), (BOTH, tested), (ACTIVE, active)):
            hits = Counter()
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
                if mode != BASE:
                    plan = kernel.prepare_finalize.last_plan
                    hits[plan.backend] += 1
                    digest.update(json.dumps(asdict(plan), sort_keys=True).encode())
            results.append(torch.cat(outputs).view(torch.int16))
            if mode != BASE:
                assert torch.equal(results[0], results[-1])
                assert set(hits) == {BASE, mode}
                counts[mode] = hits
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
    for report in reports:
        assert len(report["counts"]) == 2
        assert all(sum(hits.values()) == 1000 for hits in report["counts"].values())


if __name__ == "__main__":
    from bench.micro_ep import main

    main(check_token_prefill if int(os.environ["WORLD_SIZE"]) == 8 else worker)
