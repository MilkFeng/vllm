# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager BF16 Standard-layout dispatch with vLLM expert kernels."""

import json
import time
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
from vllm.model_executor.layers.fused_moe.modular_kernel import (
    FusedMoEKernelModularImpl,
)
from vllm.model_executor.layers.fused_moe.prepare_finalize.naive_dp_ep import (
    MoEPrepareAndFinalizeNaiveDPEPModular,
)
from vllm.model_executor.layers.fused_moe.sparse_scheduler import (
    ACTIVE,
    AUTO,
    BASE,
    BOTH,
    EP,
    TOKEN,
    SparseMoEScheduler,
    active_summary,
    analyze_routes,
)
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)

logger = init_logger(__name__)


@dataclass
class Exchange:
    indices: list
    positions: torch.Tensor | None
    counts: tuple
    total: int
    local_only: bool = False
    single_edge: tuple[int, int] | None = None
    source_offset: int = 0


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


class DecodeOnlyImpl(FusedMoEKernelModularImpl):
    """Choose a complete native or sparse call using the shared DP decision."""

    def __init__(self, prepare_finalize, fused_experts):
        super().__init__(prepare_finalize, fused_experts)
        self.ep_size = prepare_finalize.num_dispatchers()
        native = MoEPrepareAndFinalizeNaiveDPEPModular(num_dispatchers=self.ep_size)
        self.native_impl = FusedMoEKernelModularImpl(native, fused_experts)

    def apply(self, *args, **kwargs):
        metadata = get_forward_context().dp_metadata
        count = metadata.num_decode_tokens if metadata else 0
        if not count or (self.ep_size == 8 and count != 1):
            return self.native_impl.apply(*args, **kwargs)
        return super().apply(*args, **kwargs)


class SparseTokenPrepareAndFinalize(MoEPrepareAndFinalizeNaiveDPEPModular):
    modular_impl = FusedMoEKernelModularImpl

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
        delay_inactive_ms=0,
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
        self.delay = delay_inactive_ms
        self.last_plan = None
        self.pending = None
        self.supported = False
        self.marlin = False
        self.events = [None] * slots
        self.stats: dict[str, Any] = {}
        self.packet = None
        self.transport = None
        self.native = None
        self.static_header = None
        self.previous_routes = None
        self.previous_plan = None
        self.local_buffer = None
        self.trio = None
        self.trio_ready = False
        self.decode_window = (
            self.scheduler.calibration.get("paths", {}).get(ACTIVE, {})
            if self.scheduler.backend == AUTO and self.scheduler.active_only
            else {}
        )
        self.kernel_name = ""
        self.probe_delay = 0
        self.reported_fallbacks: set[str] = set()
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
        self.kernel_name = type(fused_experts).__name__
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
        state = f"{self.scheduler.previous}/{self.scheduler.residence}".encode()
        signature = zlib.crc32(state, self.signature)
        comm = getattr(group.device_communicator, "pynccl_comm", None)
        available = comm is not None and not comm.disabled
        if (
            self.packet is None
            and available
            and self.scheduler.backend in (ACTIVE, AUTO)
        ):
            from .active_decode import decode_exchange

            self.native = decode_exchange()
        trio_shape = (
            self.scheduler.active_only
            and available
            and self.native is not None
            and (h, k, num_experts) == (2048, 8, 256)
            and list(sizes) == [1] * EP
            and ids.dtype == torch.int32
            and x.is_cuda
            and x.is_contiguous()
            and ids.is_contiguous()
            and weights.is_contiguous()
        )
        # The fixed decode layout and both return buffers are already reserved.
        if x.is_cuda and not (trio_shape and self.trio_ready):
            free, _ = torch.accelerator.get_memory_info(x.device)
            required = (sum(sizes) + peers * n) * (h * 16 + 32 * k)
            supported &= free >= required + (64 << 20)
        capability = (
            int(supported)
            | (int(available) << 1)
            | (int(self.native is not None) << 2)
            | (int(trio_shape) << 3)
        )
        shape = [
            h,
            k,
            num_experts,
            *(zlib.crc32(str(t.dtype).encode()) for t in (x, ids, weights)),
            int(apply_input),
            *sizes,
            rank,
            n,
        ]
        header_size = len(shape) + 3
        if self.packet is None:
            words = header_size + 2 * peers + 3
            self.packet = x.new_empty(words, dtype=torch.long)
            self.gathered = self.packet.new_empty(peers * words)
            self.scratch = self.packet.new_empty((3, 3 * 32 * 8))
            self.host = torch.empty(
                peers * words + 2, dtype=torch.long, pin_memory=True
            )
            self.host_rows = self.host[:-2].view(peers, words)
            self.host_timing = self.host[-2:]
        packet, gathered = self.packet, self.gathered
        short = (
            self.scheduler.active_only
            and n <= 32
            and k in (1, 2, 8)
            and ids.is_cuda
            and ids.is_contiguous()
        )
        if not short or shape != self.static_header:
            header = [signature, self.step_id, *shape, capability]
            packet[:header_size].copy_(
                torch.tensor(header, dtype=torch.long, device="cpu"), non_blocking=True
            )
            self.static_header = shape
        fast = (
            short
            and n > 0
            and self.transport is not None
            and self.native is not None
            and ids.dtype == torch.int32
        )
        routes = None
        if short and not fast:
            active_summary(
                ids,
                rank,
                num_experts,
                self.scratch,
                packet,
                self.step_id,
                signature,
                capability,
            )
        elif not short:
            routes = analyze_routes(ids, weights, rank, num_experts, peers)
            packet[header_size:].copy_(routes.summary)
        if fast or self.trio_ready:
            assert self.transport is not None and self.native is not None
            comm_ptr, stream_ptr = self.transport._resolve_stream(None)
            params = (n, k, num_experts, rank, self.step_id, signature, capability)
            if self.trio_ready:
                assert self.trio is not None
                self.trio.round += 1
                error = self.native.gather_trio(
                    stream_ptr,
                    self.trio.boxes,
                    self.trio.round,
                    ids.data_ptr() if fast else None,
                    packet.data_ptr(),
                    self.host.data_ptr(),
                    *params,
                )
            else:
                error = self.native.exchange_decode(
                    stream_ptr,
                    comm_ptr,
                    ids.data_ptr(),
                    packet.data_ptr(),
                    gathered.data_ptr(),
                    self.host.data_ptr(),
                    *params,
                )
            if error:
                raise RuntimeError(f"EP metadata failed: {error.decode()}")
            metadata_ns, host_ns = self.host_timing.tolist()
            exchange = perf_counter_ns() - metadata_ns
            wait = exchange + metadata_ns - host_ns
        else:
            exchange = perf_counter_ns()
            if self.transport is not None:
                self.transport.all_gather(gathered, packet)
            else:
                dist.all_gather_single(gathered, packet, group=group.device_group)
            wait = perf_counter_ns()
            self.host_rows.copy_(gathered.view(peers, -1))
        rows = self.host_rows.tolist()
        decision = perf_counter_ns()
        common = [signature, self.step_id, *shape[:-2]]
        for peer, row in enumerate(rows):
            if row[: header_size - 1] != [*common, peer, sizes[peer]]:
                raise RuntimeError("EP round, config, dtype or shape mismatch")
        flags = [r[header_size - 1] for r in rows]
        if not self.consensus and self.scheduler.backend in (ACTIVE, AUTO):
            if all(f & 2 for f in flags):
                self.transport = comm
            if not all(f & 4 for f in flags):
                self.native = None
        reason = None if all(f & 1 for f in flags) else "capability_or_memory"
        if self.marlin and not self.scheduler.relaxed and sum(sizes) not in (4, 8):
            reason = "marlin_exact_shape"
        if self.scheduler.backend == TOKEN and max(sizes) < self.min_token_rows:
            reason = "small_token_batch"
        window = self.decode_window
        if window and (
            window.get("experts", num_experts) != num_experts
            or window.get("expert_kernel", self.kernel_name) != self.kernel_name
            or (
                window.get("require_native")
                and (
                    self.native is None
                    or self.transport is None
                    or ids.dtype != torch.int32
                )
            )
        ):
            reason = "outside_decode_calibration"
        trio_ready = False
        if not reason and all(f & 8 for f in flags):
            if self.trio is None:
                from .active_decode import TrioDecode

                self.trio = TrioDecode(x, ids, weights)
                buffer = self._allocate_combine_input((EP, h), x.dtype, x.device)
                passed = self.trio.probe(group, buffer).int()
                if not self.trio.open_mailboxes(self.native, group):
                    passed.zero_()
                dist.all_reduce(passed, op=dist.ReduceOp.MIN, group=group.device_group)
                self.trio_ready = bool(passed.item())
                logger.info_once("EP4 decode BF16 order qualified: %s", self.trio_ready)
            trio_ready = self.trio_ready
        summaries = [r[header_size:] for r in rows]
        key = (summaries, shape, reason, trio_ready)
        cache_key = None
        cached = None
        if (
            trio_ready
            and self.scheduler.backend == ACTIVE
            and self.scheduler.previous == ACTIVE
        ):
            assert self.trio is not None
            cache_key = tuple(map(tuple, summaries))
            cached = self.trio.plans.get(cache_key)
        if cached is not None:
            plan = cached
            self.scheduler.residence += 1
        elif short and key == self.previous_routes and self.previous_plan is not None:
            plan = self.previous_plan
            self.scheduler.residence += 1
        else:
            plan = self.scheduler.plan(
                summaries,
                sizes,
                h,
                reason,
                trio_ready=trio_ready,
                allow_active=metadata.num_decode_tokens > 0,
            )
            self.previous_plan = (
                plan if short and plan.backend == ACTIVE and not plan.switched else None
            )
            self.previous_routes = key
            if cache_key is not None and plan.token_policy == "decode_trio":
                assert self.trio is not None
                self.trio.plans[cache_key] = plan
        self.consensus = True
        self.last_plan = plan
        self.stats = dict(
            step_id=self.step_id,
            layer_id=self.layer_id,
            rank=rank,
            sizes=sizes,
            native_decode=fast,
            analysis_us=(exchange - started) / 1e3,
            metadata_us=(decision - exchange) / 1e3,
            host_wait_us=(decision - wait) / 1e3,
            decision_us=(perf_counter_ns() - decision) / 1e3,
            row_bytes=2 * h + k * (weights.element_size() + ids.element_size()) + 8,
            metadata_bytes=packet.numel() * packet.element_size(),
        )
        if plan.fallback_reason:
            self._log_fallback(plan.fallback_reason)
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

    def _log_fallback(self, reason: str) -> None:
        if reason not in self.reported_fallbacks:
            self.reported_fallbacks.add(reason)
            logger.info_once("Sparse EP fallback: %s", reason)

    def _single_edge(self, x, weights, ids, src, dst, total):
        # A single whole-source packet already has Standard row order.
        rank = get_ep_group().rank_in_group
        assert self.last_plan is not None
        counts = self.last_plan.wire_count
        sends, receives = {}, {}
        fields = (x, ids, weights)
        if rank == src:
            sends[dst] = tuple(t.contiguous() for t in fields)
        if rank == dst:
            receives[src] = tuple(t.new_empty((total, *t.shape[1:])) for t in fields)
        if (
            self.native is not None
            and self.transport is not None
            and ids.dtype == torch.int32
            and rank in (src, dst)
        ):
            data = sends[dst] if rank == src else receives[src]
            comm, stream = self.transport._resolve_stream(None)
            error = self.native.transfer_decode(
                stream,
                comm,
                *(t.data_ptr() for t in data),
                data[0].numel(),
                data[1].numel(),
                dst if rank == src else src,
                int(rank == src),
            )
            if error:
                raise RuntimeError(f"EP short dispatch failed: {error.decode()}")
        elif self.transport is not None and rank in (src, dst):
            self.transport.group_start()
            try:
                if rank == src:
                    for field in sends[dst]:
                        self.transport.send(field, dst)
                else:
                    for field in receives[src]:
                        self.transport.recv(field, src)
            finally:
                self.transport.group_end()
        elif rank in (src, dst):
            _exchange(sends, receives, counts)
        rows = total if rank == dst else 0
        positions = torch.arange(rows, device=x.device) if self.verify else None
        self.pending = Exchange([], positions, counts, total, single_edge=(src, dst))
        self.stats["expert_rows"] = rows
        self.stats["single_edge"] = True
        if rank == dst:
            x, ids, weights = receives[src]
            return x, None, None, ids, weights
        return x[:0], None, None, ids[:0], weights[:0]

    def _dispatch(self, x, weights, ids, routes, sizes, num_experts):
        plan = self.last_plan
        assert plan is not None
        rank = get_ep_group().rank_in_group
        counts = plan.wire_count
        peers = len(counts)
        n, h = x.shape
        if plan.token_policy == "decode_trio":
            assert self.trio is not None
            src = plan.active_send.index(True)
            receives = plan.active_recv[rank]
            positions = None
            if self.verify:
                positions = torch.arange(src, src + int(receives), device=x.device)
            self.pending = Exchange([], positions, counts, EP)
            self.stats["expert_rows"] = EP if receives else 0
            if not plan.active_rank_mask[rank]:
                return x[:0], None, None, ids[:0], weights[:0]
            result = self.trio.dispatch(
                self.native, self.transport, rank, plan, self.step_id, x, ids, weights
            )
            if not receives:
                return x[:0], None, None, ids[:0], weights[:0]
            return result
        if (
            plan.backend == ACTIVE
            and plan.max_send_rows > 0
            and max(sizes) == sum(sizes)
            and sum(plan.active_recv) == 1
        ):
            return self._single_edge(
                x,
                weights,
                ids,
                sizes.index(max(sizes)),
                plan.active_recv.index(True),
                sum(sizes),
            )
        if plan.backend in (ACTIVE, BOTH) and plan.max_send_rows == 0:
            active = plan.active_rank_mask[rank]
            rows = n if active else 0
            offset = sum(sizes[:rank])
            total = sum(sizes)
            positions = (
                torch.arange(offset, offset + rows, device=x.device)
                if self.verify
                else None
            )
            self.pending = Exchange(
                [], positions, counts, total, local_only=True, source_offset=offset
            )
            self.stats["expert_rows"] = total if active else 0
            if not active:
                return x[:0], None, None, ids[:0], weights[:0]
            if n == total:
                return x, None, None, ids, weights
            # Keep the global M and k-slot order, even on a local-only edge.
            key = (total, n, offset, h, ids.shape[1], ids.dtype, num_experts, x.device)
            if self.local_buffer is None or self.local_buffer[0] != key:
                remote = ((rank + 1) % peers) * (num_experts // peers)
                ri = ids.new_full((total, ids.shape[1]), remote)
                rx = x.new_zeros((total, h))
                rw = weights.new_zeros(ri.shape)
                self.local_buffer = (key, rx, ri, rw) if total <= 64 else None
            else:
                _, rx, ri, rw = self.local_buffer
            rx[offset : offset + n].copy_(x)
            ri[offset : offset + n].copy_(ids)
            rw[offset : offset + n].copy_(weights)
            return rx, None, None, ri, rw
        all_rows = torch.arange(n, device=x.device)
        indices = []
        sends = {}
        receives = {}
        for peer in range(peers):
            count = counts[rank][peer]
            index = (all_rows if plan.backend == ACTIVE else routes.order[peer])[:count]
            indices.append(index)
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
        self.pending = Exchange(indices, positions, counts, total)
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
                self._log_fallback("small_token_batch")
                return super().prepare(*args)
        if self.scheduler.backend == AUTO and self.consensus and not self.trace:
            metadata = get_forward_context().dp_metadata
            assert metadata is not None
            sizes = metadata.get_chunk_sizes_across_dp_rank()
            assert sizes is not None
            bypass = self.scheduler.can_bypass(sizes, a1.shape[1])
            if self.probe_delay or bypass:
                self.probe_delay = max(0, self.probe_delay - 1)
                if self.scheduler.previous != BASE:
                    for event in self.events:
                        if event is not None:
                            event.synchronize()
                    self.scheduler.residence = 0
                self.scheduler.previous = BASE
                self.scheduler.residence += 1
                self.previous_plan = None
                self.stats = {
                    "fallback_reason": "outside_calibration"
                    if bypass
                    else "probe_delay"
                }
                self._log_fallback(self.stats["fallback_reason"])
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
        if self.decode_window and plan.fallback_reason in (
            "dense_or_small",
            "outside_decode_calibration",
            "reduction_order",
            "all_active",
        ):
            self.probe_delay = 15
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
            if (
                self.delay
                and plan.backend in (ACTIVE, BOTH)
                and not plan.active_rank_mask[get_ep_group().rank_in_group]
            ):
                time.sleep(self.delay / 1000)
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

    def _return_partials(self, output, partial, ctx):
        rank = get_ep_group().rank_in_group
        assert self.last_plan is not None
        if not self.last_plan.active_rank_mask[rank]:
            output.zero_()
            return
        if self.last_plan.token_policy == "decode_trio":
            assert self.trio is not None
            self.trio.combine(self.native, partial, output)
            return
        if ctx.local_only:
            if output.shape == partial.shape:
                output.copy_(partial)
            else:
                output.copy_(partial.narrow(0, ctx.source_offset, output.shape[0]))
            return
        counts = tuple(zip(*ctx.counts))
        if ctx.single_edge is not None:
            src, dst = ctx.single_edge
            if rank == dst:
                if self.transport is not None:
                    self.transport.send(partial.contiguous(), src)
                else:
                    _exchange({src: (partial.contiguous(),)}, {}, counts)
            else:
                result = (
                    output
                    if output.is_contiguous()
                    else torch.empty_like(output, memory_format=torch.contiguous_format)
                )
                if self.transport is not None:
                    self.transport.recv(result, dst)
                else:
                    _exchange({}, {dst: (result,)}, counts)
                if result is not output:
                    output.copy_(result)
            return
        sends = {}
        receives = {}
        assert ctx.positions is not None
        if ctx.positions.numel():
            packed = partial.index_select(0, ctx.positions)
            for src, chunk in enumerate(packed.split(counts[rank])):
                if chunk.shape[0]:
                    sends[src] = (chunk,)
        for peer, count in enumerate(ctx.counts[rank]):
            if count:
                receives[peer] = (
                    sends[peer]
                    if peer == rank
                    else (output.new_empty((count, output.shape[1])),)
                )
        _exchange(sends, receives, counts)
        # The local output can alias partial. All reads above precede writes.
        acc = torch.zeros_like(output, dtype=torch.float32)
        for peer, (chunk,) in receives.items():
            acc.index_add_(0, ctx.indices[peer], chunk.float())
        output.copy_(acc)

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
        elif plan is not None and plan.backend == TOKEN:
            partial = fused_expert_output
            if partial.shape[0] == 0:
                partial = output.new_zeros((ctx.total, output.shape[1]))
            elif partial.data_ptr() == output.data_ptr():
                partial = partial.clone()
            get_ep_group().combine_into_output(
                partial, output, is_sequence_parallel=False
            )
        else:
            self._return_partials(output, fused_expert_output, ctx)
        if self.verify and ctx is not None:
            self._compare("output", output, self.ref_output)
            del self.ref_output
        self.pending = None
        # The next scheduled step necessarily drains earlier calls on this
        # same eager stream when it reads the gathered metadata.
        if output.is_cuda and plan is not None:
            slot = self.step_id % len(self.events)
            event = self.events[slot]
            if event is None:
                event = torch.cuda.Event()
                self.events[slot] = event
            event.record()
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
