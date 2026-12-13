# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager BF16 Standard-layout dispatch with vLLM expert kernels."""

import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.sparse_scheduler import (
    AUTO,
    BASE,
    EP,
    TOKEN,
    SparseMoEScheduler,
    analyze_routes,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)

logger = init_logger(__name__)


@dataclass
class Exchange:
    positions: torch.Tensor
    total: int


def _exchange(sends, receives, counts):
    group = get_ep_group()
    rank = group.rank_in_group
    ops = []
    for src, row in enumerate(counts):
        for dst, count in enumerate(row):
            if src == dst or not count:
                continue
            if rank == src:
                op, peer, data = dist.isend, dst, sends[dst]
            elif rank == dst:
                op, peer, data = dist.irecv, src, receives[src]
            else:
                continue
            for tensor in data:
                if tensor.shape[0] != count or not tensor.is_contiguous():
                    raise RuntimeError(
                        f"Inconsistent sparse EP packet {src}->{dst}, expected "
                        f"{count} rows, got {tensor.shape} stride {tensor.stride()}"
                    )
                ops.append(
                    dist.P2POp(op, tensor, group.ranks[peer], group.device_group)
                )
    if ops:
        for work in dist.batch_isend_irecv(ops):
            work.wait()


class SparseTokenPrepareAndFinalize(MoEPrepareAndFinalizeNaiveDPEPModular):
    def __init__(
        self,
        backend,
        layer_id,
        *,
        ep_size=EP,
        min_token_rows=0,
        log_token_stats=False,
        relaxed=False,
        calibration=None,
        slots=1,
        trace_dir=None,
        record_routes=False,
        verify=False,
    ):
        super().__init__(is_sequence_parallel=False, num_dispatchers=ep_size)
        self.scheduler = SparseMoEScheduler(
            backend, relaxed=relaxed, calibration=calibration, slots=slots
        )
        self.layer_id = layer_id
        self.min_token_rows = min_token_rows
        self.log_token_stats = log_token_stats
        self.step_id = 0
        self.trace = Path(trace_dir) if trace_dir else None
        if self.trace:
            self.trace.mkdir(parents=True, exist_ok=True)
        self.record_routes = record_routes
        self.verify = verify
        if verify and not self.trace:
            raise ValueError("verify requires trace_dir")
        self.last_plan = None
        self.pending = None
        self.supported = False
        self.marlin = False
        self.events = [None] * slots
        self.stats: dict[str, Any] = {}
        self.packet = None
        self.consensus = False
        self.signature = zlib.crc32(
            json.dumps(
                [
                    layer_id,
                    backend,
                    relaxed,
                    calibration,
                    min_token_rows,
                    slots,
                    verify,
                    bool(self.trace),
                ],
                sort_keys=True,
            ).encode()
        )

    def post_init_setup(self, fused_experts):
        self.signature = zlib.crc32(
            type(fused_experts).__name__.encode(), self.signature
        )
        self.marlin = type(fused_experts).__name__ == "MarlinExperts"
        if self.verify:
            self.experts = fused_experts
        self.supported = type(fused_experts).__name__ in (
            "MarlinExperts",
            "TritonExperts",
        ) and isinstance(
            fused_experts.finalize_weight_and_reduce_impl(), TopKWeightAndReduceNoOP
        )

    def allocate_fused_expert_output(
        self, shape, dtype, device, weight_and_reduce_impl
    ):
        # Symmetric memory registration is collective, including during allocation.
        if self.pending is not None:
            return None
        return super().allocate_fused_expert_output(
            shape, dtype, device, weight_and_reduce_impl
        )

    def _plan(
        self, x, ids, weights, num_experts, expert_map, quant_config, apply_input
    ):
        group = get_ep_group()
        rank = group.rank_in_group
        metadata = get_forward_context().dp_metadata
        assert metadata is not None
        sizes = metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        peers = self.num_dispatchers()
        assert len(sizes) == peers
        started = perf_counter_ns()
        n, h = x.shape
        k = ids.shape[1]
        supported = (
            self.supported
            and x.dtype == torch.bfloat16
            and weights.dtype == torch.float32
            and ids.dtype in (torch.int32, torch.int64)
            and not quant_config.is_quantized
            and self._lora_context is None
            and expert_map is not None
            and k > 0
            and (not apply_input or k == 1)
        )
        if x.is_cuda:
            free, _ = torch.accelerator.get_memory_info(x.device)
            required = (sum(sizes) + peers * n) * (h * 16 + 32 * k)
            supported &= free >= required + (64 << 20)
        state = f"{self.scheduler.previous}/{self.scheduler.residence}".encode()
        header = [
            zlib.crc32(state, self.signature),
            self.step_id,
            h,
            k,
            num_experts,
            *(zlib.crc32(str(t.dtype).encode()) for t in (x, ids, weights)),
            int(apply_input),
            *sizes,
            rank,
            n,
            int(supported),
        ]
        header_size = len(header)
        if self.packet is None:
            words = header_size + 2 * peers + 3
            self.packet = x.new_empty(words, dtype=torch.long)
            self.gathered = self.packet.new_empty(peers * words)
        packet, gathered = self.packet, self.gathered
        packet[:header_size].copy_(
            torch.tensor(header, dtype=torch.long, device="cpu"), non_blocking=True
        )
        routes = analyze_routes(ids, weights, rank, num_experts, peers)
        packet[header_size:].copy_(routes.summary)
        exchange = perf_counter_ns()
        dist.all_gather_single(gathered, packet, group=group.device_group)
        wait = perf_counter_ns()
        rows = gathered.view(peers, -1).cpu().tolist()
        decision = perf_counter_ns()
        for peer, row in enumerate(rows):
            if row[: header_size - 1] != [*header[:-3], peer, sizes[peer]]:
                raise RuntimeError("EP round, config, dtype or shape mismatch")
        reason = (
            None if all(r[header_size - 1] for r in rows) else "capability_or_memory"
        )
        if self.marlin and not self.scheduler.relaxed and sum(sizes) not in (4, 8):
            reason = "marlin_exact_shape"
        if self.scheduler.backend == TOKEN and max(sizes) < self.min_token_rows:
            reason = "small_token_batch"
        summaries = [r[header_size:] for r in rows]
        plan = self.scheduler.plan(summaries, sizes, h, reason)
        self.consensus = True
        self.last_plan = plan
        self.stats = dict(
            step_id=self.step_id,
            layer_id=self.layer_id,
            rank=rank,
            sizes=sizes,
            analysis_us=(exchange - started) / 1e3,
            metadata_us=(decision - exchange) / 1e3,
            host_wait_us=(decision - wait) / 1e3,
            decision_us=(perf_counter_ns() - decision) / 1e3,
            row_bytes=2 * h + k * (weights.element_size() + ids.element_size()) + 8,
            metadata_bytes=packet.numel() * packet.element_size(),
        )
        if plan.fallback_reason:
            logger.info_once("Sparse EP fallback: %s", plan.fallback_reason)
        if self.log_token_stats and rank == 0 and plan.backend == TOKEN:
            logger.info(
                "Token EP layer=%s step=%d sizes=%s hist=%s remote=%d",
                self.layer_id,
                self.step_id,
                sizes,
                plan.fanout_histogram,
                sum(s[-2] for s in summaries),
            )
        if self.record_routes and self.trace:
            self.stats["ids"] = ids.cpu().tolist()
            self.stats["weights"] = weights.cpu().tolist()
        return routes, sizes, plan

    def _dispatch(self, x, weights, ids, routes, sizes, num_experts):
        plan = self.last_plan
        assert plan is not None
        rank = get_ep_group().rank_in_group
        counts = plan.wire_count
        peers = len(counts)
        n, h = x.shape
        all_rows = torch.arange(n, device=x.device)
        sends = {}
        receives = {}
        for peer in range(peers):
            count = counts[rank][peer]
            index = routes.order[peer][:count]
            if count:
                sends[peer] = (
                    index,
                    *(a.index_select(0, index) for a in (x, ids, weights)),
                )
            incoming = counts[peer][rank]
            if incoming:
                if peer == rank:
                    receives[peer] = sends[peer]
                else:
                    receives[peer] = tuple(
                        a.new_empty((incoming, *a.shape[1:]))
                        for a in (all_rows, x, ids, weights)
                    )
        _exchange(sends, receives, counts)
        total = sum(sizes)
        if receives:
            offset = 0
            for src, size in enumerate(sizes):
                if src in receives and offset:
                    idx, *data = receives[src]
                    receives[src] = (idx + offset, *data)
                offset += size
            positions, rx, ri, rw = (
                torch.cat(parts) for parts in zip(*receives.values())
            )
            # Keep baseline M, global source order and k slots for identical
            # shape-dependent GEMM choices. Missing rows map to a remote expert.
            remote = ((rank + 1) % peers) * (num_experts // peers)
            out = x.new_zeros((total, h))
            out_ids = ids.new_full((total, ids.shape[1]), remote)
            out_weights = weights.new_zeros(out_ids.shape)
            out.index_copy_(0, positions, rx)
            out_ids.index_copy_(0, positions, ri)
            out_weights.index_copy_(0, positions, rw)
        else:
            positions = all_rows[:0]
            out, out_ids, out_weights = x[:0], ids[:0], weights[:0]
        self.pending = Exchange(positions, total)
        self.stats["expert_rows"] = out.shape[0]
        return out, None, None, out_ids, out_weights

    def prepare(
        self,
        a1,
        topk_weights,
        topk_ids,
        num_experts,
        expert_map,
        apply_router_weight_on_input,
        quant_config,
        defer_input_quant=False,
    ):
        args = (
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
        )
        if self.pending is not None:
            raise RuntimeError("Unfinished sparse EP round")
        self.step_id += 1
        self.last_plan = None
        if self.min_token_rows and self.scheduler.backend == TOKEN and not self.trace:
            metadata = get_forward_context().dp_metadata
            assert metadata is not None
            sizes = metadata.get_chunk_sizes_across_dp_rank()
            assert sizes is not None
            if max(sizes) < self.min_token_rows:
                self.stats = {"fallback_reason": "small_token_batch"}
                logger.info_once("Sparse EP fallback: small token batch")
                return super().prepare(*args)
        if self.scheduler.backend == AUTO and self.consensus and not self.trace:
            metadata = get_forward_context().dp_metadata
            assert metadata is not None
            sizes = metadata.get_chunk_sizes_across_dp_rank()
            assert sizes is not None
            if self.scheduler.can_bypass(sizes, a1.shape[1]):
                if self.scheduler.previous != BASE:
                    for event in self.events:
                        if event is not None:
                            event.synchronize()
                    self.scheduler.residence = 0
                self.scheduler.previous = BASE
                self.scheduler.residence += 1
                self.stats = {"fallback_reason": "outside_calibration"}
                logger.info_once("Sparse EP fallback: outside calibration range")
                return super().prepare(*args)
        if self.trace:
            self.marks = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
            self.marks[0].record()
        routes, sizes, plan = self._plan(
            a1,
            topk_ids,
            topk_weights,
            num_experts,
            expert_map,
            quant_config,
            apply_router_weight_on_input,
        )
        switch_start = perf_counter_ns()
        if plan.switched and a1.is_cuda:
            for event in self.events:
                if event is not None:
                    event.synchronize()
        self.stats["switch_us"] = (
            (perf_counter_ns() - switch_start) / 1e3 if plan.switched else 0.0
        )
        if self.trace:
            self.marks[1].record()
            torch.cuda.nvtx.range_push("EP dispatch " + plan.backend)
        if plan.backend == BASE:
            result = super().prepare(*args)
        else:
            if apply_router_weight_on_input:
                a1 = a1 * topk_weights.to(a1.dtype)
            result = self._dispatch(
                a1, topk_weights, topk_ids, routes, sizes, num_experts
            )
        if self.verify and plan.backend != BASE:
            self._reference(args, result)
        if self.trace:
            torch.cuda.nvtx.range_pop()
            self.marks[2].record()
            torch.cuda.nvtx.range_push("EP experts")
        return result

    def _reference(self, args, result):
        from vllm.model_executor.layers.fused_moe.modular_kernel import (
            FusedMoEKernelModularImpl,
        )

        x, weights, ids, num_experts, expert_map, apply_input, _, _ = args
        layer = get_forward_context().no_compile_layers[self.layer_id].routed_experts
        baseline = MoEPrepareAndFinalizeNaiveDPEPModular(False, self.num_dispatchers())
        impl = FusedMoEKernelModularImpl(baseline, self.experts)
        full, scale, metadata, full_ids, full_weights = baseline.prepare(*args)
        assert full_ids is not None and full_weights is not None
        assert self.pending is not None and self.pending.positions is not None
        rows = self.pending.positions
        dispatched, _, _, actual_ids, actual_weights = result
        self.stats["bad_dispatch"] = sum(
            (
                a.index_select(0, rows).view(torch.uint8)
                != b.index_select(0, rows).view(torch.uint8)
            )
            .count_nonzero()
            .item()
            for a, b in (
                (full, dispatched),
                (full_ids, actual_ids),
                (full_weights, actual_weights),
            )
        )
        local = impl._fused_experts(
            x.dtype,
            full,
            scale,
            layer.w13_weight,
            layer.w2_weight,
            full_weights,
            full_ids,
            layer.activation,
            num_experts,
            layer.w13_weight.shape[0],
            expert_map,
            apply_input,
            metadata,
        )
        assert isinstance(local, torch.Tensor)
        self.ref_partial = local.clone()
        self.ref_output = torch.empty_like(x)
        baseline.finalize(
            self.ref_output,
            local,
            full_weights,
            full_ids,
            apply_input,
            self.experts.finalize_weight_and_reduce_impl(),
        )

    def _compare(self, key, actual, expected):
        self.stats[key + "_bits_differ"] = int(
            (actual.view(torch.int16) != expected.view(torch.int16)).count_nonzero()
        )
        self.stats[key + "_max_abs"] = (
            float((actual.float() - expected.float()).abs().max())
            if actual.numel()
            else 0.0
        )

    def finalize(
        self,
        output,
        fused_expert_output,
        topk_weights,
        topk_ids,
        apply_router_weight_on_input,
        weight_and_reduce_impl,
    ):
        plan = self.last_plan
        if self.trace:
            assert plan is not None
            torch.cuda.nvtx.range_pop()
            self.marks[3].record()
            torch.cuda.nvtx.range_push("EP combine " + plan.backend)
        ctx = self.pending
        if self.verify and ctx is not None:
            observed = fused_expert_output
            if observed.shape[0] == 0:
                observed = torch.zeros_like(self.ref_partial)
            self._compare("partial", observed, self.ref_partial)
            del self.ref_partial
        if ctx is None:
            super().finalize(
                output,
                fused_expert_output,
                topk_weights,
                topk_ids,
                apply_router_weight_on_input,
                weight_and_reduce_impl,
            )
        else:
            partial = fused_expert_output
            if partial.shape[0] == 0:
                partial = output.new_zeros((ctx.total, output.shape[1]))
            elif partial.data_ptr() == output.data_ptr():
                partial = partial.clone()
            get_ep_group().combine_into_output(
                partial, output, is_sequence_parallel=False
            )
        if self.verify and ctx is not None:
            self._compare("output", output, self.ref_output)
            del self.ref_output
        self.pending = None
        if output.is_cuda:
            self.events[self.step_id % len(self.events)] = (
                torch.cuda.current_stream().record_event()
            )
        if self.trace:
            torch.cuda.nvtx.range_pop()
            self.marks[4].record()
            self._record()

    def _record(self):
        assert self.trace is not None and self.last_plan is not None
        self.marks[-1].synchronize()
        stats = self.stats
        stats.update(asdict(self.last_plan))
        for i, key in enumerate(
            ("planning_us", "dispatch_us", "expert_us", "combine_us")
        ):
            stats[key] = self.marks[i].elapsed_time(self.marks[i + 1]) * 1000
        stats["peak_bytes"] = torch.accelerator.max_memory_allocated()
        with (self.trace / f"rank{stats['rank']}.jsonl").open("a") as stream:
            stream.write(json.dumps(stats) + "\n")
