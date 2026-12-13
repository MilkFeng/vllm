# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode metadata and direct transfers for EP4 and EP8."""

import ctypes
import weakref
from functools import cache
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.logger import init_logger
from vllm.utils.nccl import find_nccl_include_paths, find_nccl_library_paths

logger = init_logger(__name__)


@cache
def decode_exchange():
    try:
        from torch.utils.cpp_extension import load

        path = load(
            name="vllm_ep4_decode",
            sources=[str(Path(__file__).with_suffix(".cu"))],
            extra_include_paths=find_nccl_include_paths(),
            extra_ldflags=[
                *(f"-L{p}" for p in find_nccl_library_paths() or []),
                "-l:libnccl.so.2",
            ],
            is_python_module=False,
        )
        lib = ctypes.CDLL(path)
        fn = lib.exchange_decode
        fn.argtypes = (
            [ctypes.c_void_p] * 6
            + [ctypes.c_int] * 4
            + [ctypes.c_int64] * 2
            + [ctypes.c_int]
        )
        fn.restype = ctypes.c_char_p
        lib.gather_trio.argtypes = (
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
            + [ctypes.c_void_p] * 3
            + [ctypes.c_int] * 4
            + [ctypes.c_int64] * 2
            + [ctypes.c_int]
        )
        lib.gather_trio.restype = ctypes.c_char_p
        lib.transfer_decode.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_int64] * 2 + [ctypes.c_int] * 2
        )
        lib.transfer_decode.restype = ctypes.c_char_p
        lib.mailbox_size.restype = ctypes.c_size_t
        lib.close_peer.argtypes = [ctypes.c_void_p]
        lib.close_peer.restype = None
        prefix = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p]
        lib.dispatch_trio.argtypes = prefix + [ctypes.c_void_p] * 7
        lib.dispatch_trio.restype = ctypes.c_char_p
        lib.combine_trio.argtypes = prefix + [ctypes.c_int] + [ctypes.c_void_p] * 2
        lib.combine_trio.restype = ctypes.c_char_p
        lib.wide_size.restype = ctypes.c_size_t
        base = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64]
        lib.exchange8.argtypes = (
            base + [ctypes.c_uint64, ctypes.c_int] + [ctypes.c_void_p] * 2
        )
        lib.exchange8.restype = ctypes.c_char_p
        lib.send8.argtypes = base + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 6
        lib.send8.restype = ctypes.c_char_p
        lib.prepare8.argtypes = (
            base
            + [ctypes.c_uint64, ctypes.c_uint32, ctypes.c_int]
            + [ctypes.c_void_p] * 7
        )
        lib.prepare8.restype = ctypes.c_char_p
        lib.return8.argtypes = base + [ctypes.c_int] * 3 + [ctypes.c_void_p] * 2
        lib.return8.restype = ctypes.c_char_p
        return lib
    except (ImportError, RuntimeError, OSError, AttributeError) as exc:
        logger.warning_once("EP decode extension unavailable, using torch: %s", exc)
        return None


class DecodeBuffers:
    """Single-token padded expert inputs and per-layer peer mailboxes."""

    def __init__(self, x, ids, weights, size=4):
        self.plans = {}
        self.x = x.new_empty((size, 2048))
        self.ids = ids.new_empty((size, 8))
        self.weights = weights.new_empty((size, 8))
        self.layout = (self.x.data_ptr(), self.ids.data_ptr(), self.weights.data_ptr())
        self.boxes = (ctypes.c_void_p * size)()
        self.round = 0

    @torch.inference_mode(False)
    def open_mailboxes(self, native, group):
        from vllm import _custom_ops as ops

        rank = group.rank_in_group
        handle = None
        try:
            size = native.wide_size() if len(self.boxes) == 8 else native.mailbox_size()
            ptr, handle = ops.allocate_shared_buffer_and_handle(size)
            self.boxes[rank] = ptr
            weakref.finalize(self, ops.free_shared_buffer, ptr)
        except (RuntimeError, AttributeError) as exc:
            logger.warning_once("EP decode allocation unavailable: %s", exc)
        handles: list[torch.Tensor | None] = [None] * len(self.boxes)
        dist.all_gather_object(handles, handle, group.cpu_group)
        if any(h is None for h in handles):
            return False
        try:
            for peer, h in enumerate(handles):
                if peer != rank:
                    assert h is not None
                    ptr = ops.open_mem_handle(h)
                    self.boxes[peer] = ptr
                    weakref.finalize(self, native.close_peer, ptr)
        except RuntimeError as exc:
            logger.warning_once("EP peer access unavailable: %s", exc)
            return False
        return True


class TrioDecode(DecodeBuffers):
    """Single-token EP4 dispatch with two remote destinations."""

    def probe(self, group, combine_input):
        # Cancellation exposes both the last addend and BF16 intermediate
        # rounding. Exercise every lane and every choice of the absent peer.
        data = self.x if combine_input is None else combine_input
        out = self.x.new_empty((1, 2048))
        checks = []
        for absent in range(1, 4):
            for small in range(4):
                if small == absent:
                    continue
                others = [i for i in range(4) if i not in (absent, small)]
                values = {absent: 0, small: 1, others[0]: 512, others[1]: -512}
                for src in range(4):
                    data[src].fill_(values[(group.rank_in_group - src) % 4])
                group.combine_into_output(data, out, is_sequence_parallel=False)
                checks.append((out == int(small == 0)).all())
        return torch.stack(checks).all()

    def dispatch(self, native, transport, rank, plan, step, x, ids, weights):
        src = plan.active_send.index(True)
        peers = [i for i, hit in enumerate(plan.active_recv) if hit and i != src]
        _, stream = transport._resolve_stream(None)
        slot = -1 if rank == src else peers.index(rank)
        self.args = (stream, step, src, self.boxes[src], slot)
        error = native.dispatch_trio(
            stream,
            step,
            src,
            self.boxes[peers[0]] if rank == src else self.boxes[rank],
            self.boxes[peers[1]] if rank == src else None,
            x.data_ptr(),
            ids.data_ptr(),
            weights.data_ptr(),
            *self.layout,
        )
        if error:
            raise RuntimeError(f"EP trio dispatch failed: {error.decode()}")
        return self.x, None, None, self.ids, self.weights

    def combine(self, native, partial, out):
        partial = partial.contiguous()
        result = out if out.is_contiguous() else torch.empty_like(self.x[:1])
        error = native.combine_trio(
            *self.args,
            partial.data_ptr() if partial.numel() else None,
            result.data_ptr(),
        )
        if error:
            raise RuntimeError(f"EP trio combine failed: {error.decode()}")
        if result is not out:
            out.copy_(result)
