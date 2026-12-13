# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single valid token across eight padded EP ranks."""

import ctypes
import zlib
from time import perf_counter_ns

import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.utils.torch_utils import current_stream

from .active_decode import DecodeBuffers, decode_exchange
from .sparse import DecodeOnlyImpl, Exchange, SparseTokenPrepareAndFinalize

logger = init_logger(__name__)


class DecodeGraphImpl(DecodeOnlyImpl):
    """Capture the original Marlin calls with stable, per-layer IPC inputs."""

    graph = None
    graph_key = None
    graph_failed = False

    def _fused_experts(self, *args, **kwargs):
        if args:
            return super()._fused_experts(*args, **kwargs)
        pf = self.prepare_finalize
        x = kwargs["a1q"]
        if (
            pf.pending is None
            or not pf.marlin
            or self.graph_failed
            or x is not pf.buffers.x
            or kwargs["topk_ids"] is not pf.buffers.ids
            or kwargs["topk_weights"] is not pf.buffers.weights
            or torch.cuda.is_current_stream_capturing()
        ):
            return super()._fused_experts(**kwargs)
        key = (
            kwargs["w1"].data_ptr(),
            kwargs["w2"].data_ptr(),
            kwargs["expert_map"].data_ptr(),
            kwargs["activation"],
            current_stream().cuda_stream,
        )
        if self.graph is None:
            if not key[-1]:
                return super()._fused_experts(**kwargs)
            # Warm up the exact kernel shape before recording. The graph owns
            # the temporary allocations and retains the persistent output view.
            result = super()._fused_experts(**kwargs)
            graph = torch.cuda.CUDAGraph()
            try:
                graph.capture_begin(capture_error_mode="thread_local")
                try:
                    out = super()._fused_experts(**kwargs)
                finally:
                    graph.capture_end()
            except RuntimeError as exc:
                logger.warning_once("EP8 expert capture unavailable: %s", exc)
                self.graph_failed = True
                return result
            expected = result.clone()
            graph.replay()
            if not torch.equal(out.view(torch.int16), expected.view(torch.int16)):
                self.graph_failed = True
                logger.warning("EP8 graph qualification failed at %s", pf.layer_id)
                return expected
            self.graph = graph
            self.graph_key = key
            self.graph_output = out
            logger.info_once("EP8 Marlin graph passed BF16 replay check")
            return out
        if key != self.graph_key:
            return super()._fused_experts(**kwargs)
        self.graph.replay()
        return self.graph_output


class ActiveDecodeEP8(SparseTokenPrepareAndFinalize):
    modular_impl = DecodeGraphImpl

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._num_dispatchers = 8
        self.ready = None
        self.hits = 0

    def _init_ipc(self, group, x, ids, weights, supported):
        self.native = decode_exchange()
        ok = x.new_tensor(int(supported and self.native is not None), dtype=torch.int32)
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group.device_group)
        if not ok.item():
            return False
        self.buffers = DecodeBuffers(x, ids, weights, 8)
        self.headers = torch.empty(9, dtype=torch.int64, pin_memory=True)
        self.header_ptr = self.headers.data_ptr()
        self.route_code = ctypes.c_uint64.from_address(self.header_ptr + 64)
        if not self.buffers.open_mailboxes(self.native, group):
            ok.zero_()
        # Probe the same BF16 ReduceScatter as the baseline using all columns.
        buf = self._allocate_combine_input((8, 2048), x.dtype, x.device)
        if buf is None:
            buf = self.buffers.x
        out = torch.empty_like(x)
        rank = group.rank_in_group
        rng = torch.Generator(device=x.device).manual_seed(818)
        for _ in range(3):
            values = torch.randn(
                (8, 8, 2048), device=x.device, dtype=x.dtype, generator=rng
            )
            buf.copy_(values[rank])
            group.combine_into_output(buf, out, is_sequence_parallel=False)
            exact = values[(rank + 1) % 8, rank].clone()
            for j in range(2, 9):
                exact.add_(values[(rank + j) % 8, rank])
            ok.mul_((out.view(torch.int16) == exact.view(torch.int16)).all())
        dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group.device_group)
        ready = bool(ok.item())
        logger.info_once("EP8 IPC and native BF16 order qualified = %s", ready)
        return ready

    def _plan(
        self, x, ids, weights, num_experts, expert_map, quant_config, apply_input
    ):
        group = get_ep_group()
        rank = group.rank_in_group
        metadata = get_forward_context().dp_metadata
        assert metadata is not None
        sizes = metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        started = perf_counter_ns()
        reason = None
        masks = (0,) * 8
        if tuple(sizes) != (1,) * 8:
            reason = "outside_decode"
        else:
            supported = (
                self.supported
                and x.shape == (1, 2048)
                and ids.shape == weights.shape == (1, 8)
                and num_experts == 256
                and x.dtype == torch.bfloat16
                and ids.dtype == torch.int32
                and weights.dtype == torch.float32
                and expert_map is not None
                and not apply_input
                and not quant_config.is_quantized
                and self._lora_context is None
                and all(t.is_cuda and t.is_contiguous() for t in (x, ids, weights))
            )
            if self.ready is None:
                self.ready = self._init_ipc(group, x, ids, weights, supported)
            if not self.ready:
                reason = "unqualified_ep8"
        exchange = perf_counter_ns()
        if not reason:
            self.buffers.round += 1
            self.stream = current_stream().cuda_stream
            signature = zlib.crc32(str(self.step_id).encode(), self.signature)
            common = (self.stream, self.buffers.boxes, self.buffers.round)
            route_ptr = ids.data_ptr() if supported else None
            if self.trace or self.delay:
                err = self.native.exchange8(
                    *common, signature, rank, route_ptr, self.header_ptr
                )
            else:
                err = self.native.prepare8(
                    *common,
                    self.step_id,
                    signature,
                    rank,
                    x.data_ptr(),
                    route_ptr,
                    weights.data_ptr(),
                    *self.buffers.layout,
                    self.header_ptr,
                )
            if err:
                raise RuntimeError(err.decode())
            code = 0 if self.trace or self.delay else self.route_code.value
            if code:
                src = code >> 8
                masks = (0,) * src + (code & 255,) + (0,) * (7 - src)
            else:
                values = self.headers.tolist()[:8]
                if any((v >> 32) & 0xFFFFFFFF != signature for v in values):
                    raise RuntimeError("EP8 layer or round mismatch")
                masks = tuple(v & 0xFFFFFFFF for v in values)
                if any(m & 512 for m in masks):
                    raise RuntimeError("EP8 invalid expert ID")
                if any(m & 256 for m in masks):
                    reason = "unsupported_ep8_input"
                    masks = (0,) * 8
        decision = perf_counter_ns()
        plan = self.scheduler.decode8(
            masks, self.scheduler.previous, reason, len(self.events)
        )
        self.scheduler.previous = plan.backend
        self.last_plan = plan
        self.stats = dict(
            rank=rank,
            step_id=self.step_id,
            layer_id=self.layer_id,
            sizes=sizes,
            analysis_us=(exchange - started) / 1e3,
            metadata_us=(decision - exchange) / 1e3,
            decision_us=(perf_counter_ns() - decision) / 1e3,
            row_bytes=4160,
        )
        if plan.fallback_reason:
            self._log_fallback(plan.fallback_reason)
        else:
            self.src = plan.active_send.index(True)
            self.mask = masks[self.src]
            self.hits += 1
            if rank == 0 and self.hits == 1:
                logger.info(
                    "EP8 IPC selected layer=%s step=%s active=%s",
                    self.layer_id,
                    self.step_id,
                    sum(plan.active_rank_mask),
                )
        if self.trace and self.record_routes:
            self.stats.update(ids=ids.tolist(), weights=weights.tolist())
        return None, sizes, plan

    def _dispatch(self, x, weights, ids, routes, sizes, num_experts):
        rank = self.stats["rank"]
        plan = self.last_plan
        assert plan is not None
        hit = plan.active_recv[rank]
        positions = (
            torch.arange(self.src, self.src + int(hit), device=x.device)
            if self.verify
            else None
        )
        self.pending = Exchange([], positions, plan.wire_count, 8)
        self.stats["expert_rows"] = 8 if hit else 0
        b = self.buffers
        if plan.active_rank_mask[rank]:
            self.args8 = (self.stream, b.boxes, self.step_id, self.src, rank, self.mask)
            if self.trace or self.delay:
                err = self.native.send8(
                    *self.args8,
                    x.data_ptr(),
                    ids.data_ptr(),
                    weights.data_ptr(),
                    *b.layout,
                )
                if err:
                    raise RuntimeError(err.decode())
        if not hit:
            return x[:0], None, None, ids[:0], weights[:0]
        return b.x, None, None, b.ids, b.weights

    def _return_partials(self, output, partial, ctx):
        assert self.last_plan is not None
        if not self.last_plan.active_rank_mask[self.stats["rank"]]:
            output.zero_()
            return
        partial = partial.contiguous()
        err = self.native.return8(*self.args8, partial.data_ptr(), output.data_ptr())
        if err:
            raise RuntimeError(err.decode())
