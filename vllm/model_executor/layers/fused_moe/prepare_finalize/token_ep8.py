# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse GPU reads from a shared, pinned EP8 prefill buffer."""

import ctypes
import weakref
import zlib
from functools import cache
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import torch
import torch.distributed as dist

from vllm.distributed import get_ep_group
from vllm.distributed.device_communicators.shm_broadcast import check_shm_free_space
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.utils.host_memory import pin_tensor, unpin_tensor
from vllm.utils.torch_utils import current_stream, get_accelerator_view_from_cpu_tensor

from .naive_dp_ep import MoEPrepareAndFinalizeNaiveDPEPModular

logger = init_logger(__name__)
_mailboxes = weakref.WeakKeyDictionary()
_MAX_ROWS = 4096


@cache
def _load_token_dispatch():
    try:
        from torch.utils.cpp_extension import load

        path = load(
            name="vllm_ep8_token",
            sources=[str(Path(__file__).with_suffix(".cu"))],
            is_python_module=False,
        )
        lib = ctypes.CDLL(path)
        lib.prefill_size.restype = ctypes.c_size_t
        lib.prefill_pull8.argtypes = (
            [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint32]
            + [ctypes.c_int] * 4
            + [ctypes.c_void_p] * 6
        )
        lib.prefill_pull8.restype = ctypes.c_char_p
        return lib
    except (ImportError, RuntimeError, OSError, AttributeError) as exc:
        logger.warning_once("EP8 token extension unavailable: %s", exc)
        return None


class PrefillBuffers:
    def __init__(self, shm, x, ids, weights):
        self.shm = shm
        self.round = 0
        self.x = x.new_empty((_MAX_ROWS, 2048))
        self.ids = ids.new_empty((_MAX_ROWS, 8))
        self.weights = weights.new_empty((_MAX_ROWS, 8))
        self.cpu = torch.frombuffer(shm.buf, dtype=torch.uint8)
        pin_tensor(self.cpu)
        weakref.finalize(self, unpin_tensor, self.cpu)
        self.view = get_accelerator_view_from_cpu_tensor(self.cpu)


def _open(group, x, ids, weights, native):
    if group in _mailboxes:
        return _mailboxes[group]
    size = native.prefill_size()
    shm = None
    name = [None]
    if group.rank_in_group == 0:
        try:
            check_shm_free_space(size, allocation_name="EP8 token dispatch")
            shm = SharedMemory(create=True, size=size)
            name[0] = shm.name
        except (RuntimeError, OSError) as exc:
            logger.warning_once("EP8 host allocation unavailable: %s", exc)
    dist.broadcast_object_list(name, src=group.ranks[0], group=group.cpu_group)
    box = None
    if name[0]:
        try:
            if shm is None:
                shm = SharedMemory(name=name[0], track=False)
            box = PrefillBuffers(shm, x, ids, weights)
        except (RuntimeError, OSError) as exc:
            logger.warning_once("EP8 host mapping unavailable: %s", exc)
    ok = torch.tensor(int(box is not None), device="cpu")
    dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if group.rank_in_group == 0 and shm is not None:
        shm.unlink()
    _mailboxes[group] = box if ok.item() else None
    return _mailboxes[group]


class TokenPrefillEP8(MoEPrepareAndFinalizeNaiveDPEPModular):
    """The eager EP group shares one stream-ordered input allocation."""

    def __init__(self, layer_id, min_token_rows=128):
        super().__init__(num_dispatchers=8)
        self.signature = zlib.crc32(layer_id.encode())
        if min_token_rows < 1:
            raise ValueError("EP8 token SHM requires a positive minimum row count")
        self.min_rows = min_token_rows
        self.marlin = False
        self.ready = None
        self.hits = 0

    def post_init_setup(self, fused_experts):
        self.marlin = type(fused_experts).__name__ == "MarlinExperts"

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
        metadata = get_forward_context().dp_metadata
        assert metadata is not None
        sizes = metadata.get_chunk_sizes_across_dp_rank()
        assert sizes is not None
        total = sum(sizes)
        if (
            self.ready is not False
            and max(sizes) >= self.min_rows
            and not metadata.num_decode_tokens
            and total <= _MAX_ROWS
        ):
            group = get_ep_group()
            rank = group.rank_in_group
            n = sizes[rank]
            supported = (
                self.marlin
                and num_experts == 256
                and expert_map is not None
                and not apply_router_weight_on_input
                and not quant_config.is_quantized
                and self._lora_context is None
                and a1.shape == (n, 2048)
                and topk_ids.shape == topk_weights.shape == (n, 8)
                and a1.dtype == torch.bfloat16
                and topk_ids.dtype == torch.int32
                and topk_weights.dtype == torch.float32
                and a1.data_ptr() % 16 == 0
                and all(
                    t.is_cuda and t.is_contiguous()
                    for t in (a1, topk_ids, topk_weights)
                )
            )
            if self.ready is None:
                self.native = _load_token_dispatch()
                ok = torch.tensor(
                    int(supported and self.native is not None), device="cpu"
                )
                dist.all_reduce(ok, op=dist.ReduceOp.MIN, group=group.cpu_group)
                self.box = (
                    _open(group, a1, topk_ids, topk_weights, self.native)
                    if ok.item()
                    else None
                )
                self.ready = self.box is not None
                logger.info_once("EP8 token SHM qualified = %s", self.ready)
            if self.ready:
                if not supported:
                    raise RuntimeError("EP8 prefill input changed after qualification")
                box = self.box
                box.round += 1
                error = self.native.prefill_pull8(
                    current_stream().cuda_stream,
                    box.view.data_ptr(),
                    box.round,
                    zlib.crc32(str(sizes).encode(), self.signature),
                    rank,
                    sum(sizes[:rank]),
                    n,
                    total,
                    a1.data_ptr(),
                    topk_ids.data_ptr(),
                    topk_weights.data_ptr(),
                    box.x.data_ptr(),
                    box.ids.data_ptr(),
                    box.weights.data_ptr(),
                )
                if error:
                    raise RuntimeError(error.decode())
                self.hits += 1
                return box.x[:total], None, None, box.ids[:total], box.weights[:total]
        return super().prepare(
            a1,
            topk_weights,
            topk_ids,
            num_experts,
            expert_map,
            apply_router_weight_on_input,
            quant_config,
            defer_input_quant,
        )
