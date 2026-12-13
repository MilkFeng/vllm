# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer eager scheduling for expert parallelism."""

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite

import torch

from vllm.triton_utils import tl, triton

EP = 4
BASE = "baseline"
TOKEN = "token_sparse"
ACTIVE = "active_rank_sparse"
BOTH = "token_sparse_active_rank"
AUTO = "sparse_auto"


@dataclass
class Routes:
    expert_id: torch.Tensor
    route_weight: torch.Tensor
    destination_rank: torch.Tensor
    assignment_id: torch.Tensor
    assignment_to_row: torch.Tensor
    rank_mask: torch.Tensor
    fanout: torch.Tensor
    local: torch.Tensor
    sparse: torch.Tensor
    dense: torch.Tensor
    order: torch.Tensor
    summary: torch.Tensor

    @property
    def local_token_count(self):
        return self.local.sum()

    @property
    def remote_unique_count(self):
        return self.summary[-2]


@triton.jit(do_not_specialize=["step", "state", "capability"])
def _route_kernel(
    ids,
    slots,
    tokens,
    order,
    summary,
    n,
    rank,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK: tl.constexpr,
    PEERS: tl.constexpr,
    header=None,
    step=0,
    state=0,
    capability=0,
):
    if header is not None:
        tl.store(header, state)
        tl.store(header + 1, step)
        tl.store(header + 15, capability)
    t = tl.arange(0, BLOCK)
    rows = t < n
    ix = t[:, None] * K + tl.arange(0, K)[None, :]
    ids_in = tl.load(ids + ix, rows[:, None], other=-1)
    valid = (ids_in >= 0) & (ids_in < E)
    dst = tl.where(valid, ids_in // (E // PEERS), -1).to(tl.int32)
    mask = tl.full((BLOCK,), 0, tl.int32)
    fanout = tl.full((BLOCK,), 0, tl.int32)
    for peer in tl.static_range(PEERS):
        hit = tl.max((dst == peer).to(tl.int32), 1)
        mask = mask | (hit << peer)
        fanout += hit
    dense = fanout > PEERS // 2
    local = mask == (1 << rank)
    remote = 0
    packet_row = tl.full((BLOCK, K), -1, tl.int32)
    for peer in tl.static_range(PEERS):
        hit = (mask & (1 << peer)) != 0
        first = (hit & ~dense).to(tl.int32)
        last = (hit & dense).to(tl.int32)
        count = tl.sum(hit.to(tl.int32), 0)
        pos = (
            tl.where(dense, tl.sum(first, 0) + tl.cumsum(last, 0), tl.cumsum(first, 0))
            - 1
        )
        packet_row = tl.where(dst == peer, pos[:, None], packet_row)
        tl.store(order + peer * n + pos, t, hit)
        tl.store(summary + peer, count)
        remote += tl.where(peer != rank, count, 0)
    for degree in tl.static_range(PEERS + 1):
        tl.store(
            summary + PEERS + degree,
            tl.sum(((fanout == degree) & rows).to(tl.int32), 0),
        )
    tl.store(summary + 2 * PEERS + 1, remote)
    invalid = (ids_in < -1) | (ids_in >= E)
    tl.store(summary + 2 * PEERS + 2, tl.max(tl.max(invalid.to(tl.int32), 1), 0))
    tl.store(slots + ix, dst, rows[:, None])
    tl.store(slots + n * K + ix, ix, rows[:, None])
    tl.store(slots + 2 * n * K + ix, packet_row, rows[:, None])
    tl.store(tokens + t, mask, rows)
    tl.store(tokens + n + t, fanout, rows)
    tl.store(tokens + 2 * n + t, local, rows)
    tl.store(tokens + 3 * n + t, (fanout > 0) & ~local & ~dense, rows)
    tl.store(tokens + 4 * n + t, dense, rows)


def active_summary(ids, rank, num_experts, scratch, packet, step, state, capability):
    """Write the dynamic header and route summary in a single launch."""
    n, k = ids.shape
    _route_kernel[(1,)](
        ids,
        scratch[0],
        scratch[1],
        scratch[2],
        packet[16:],
        n,
        rank,
        k,
        num_experts,
        32,
        EP,
        packet,
        step,
        state,
        capability,
        num_warps=1,
    )


def _gpu_routes(ids, weights, rank, num_experts, ep_size):
    n, k = ids.shape
    slots = ids.new_empty((3, n, k), dtype=torch.long)
    tokens = slots.new_empty((5, n))
    order = slots.new_empty((ep_size, n))
    summary = slots.new_empty((2 * ep_size + 3,))
    block = max(32, triton.next_power_of_2(n))
    _route_kernel[(1,)](
        ids,
        slots,
        tokens,
        order,
        summary,
        n,
        rank,
        k,
        num_experts,
        block,
        ep_size,
        num_warps=1 if block <= 32 else 4,
    )
    mask, fanout, local, sparse, dense = tokens.unbind()
    return Routes(
        ids,
        weights,
        *slots.unbind(),
        mask,
        fanout,
        local.bool(),
        sparse.bool(),
        dense.bool(),
        order,
        summary,
    )


def analyze_routes(ids, weights, rank, num_experts, ep_size=EP):
    """Map each slot to a destination and its row within that peer's packet."""
    if ids.ndim != 2 or weights.shape != ids.shape or num_experts % ep_size:
        raise ValueError("Expected [T,K] routes and evenly placed experts")
    n, k = ids.shape
    if (
        ids.is_cuda
        and ids.is_contiguous()
        and n <= 1024
        and k in (1, 2, 8)
        and ids.dtype in (torch.int32, torch.int64)
    ):
        return _gpu_routes(ids, weights, rank, num_experts, ep_size)
    device = ids.device
    peers = torch.arange(ep_size, device=device)
    valid = (ids >= 0) & (ids < num_experts)
    dest = torch.where(valid, ids // (num_experts // ep_size), -1)
    hits = (dest.unsqueeze(-1) == peers).any(1)
    mask = (hits.long() << peers).sum(1)
    fanout = hits.sum(1)
    local = mask == (1 << rank)
    dense = fanout > ep_size // 2
    sparse = (fanout > 0) & ~local & ~dense
    # Each peer gets local/sparse rows then dense rows, stable inside a bucket.
    first = hits & ~dense[:, None]
    last = hits & dense[:, None]
    offsets = torch.where(last, first.sum(0) + last.cumsum(0), first.cumsum(0)) - 1
    assignment = torch.arange(n * k, device=device).view(n, k)
    row = offsets.gather(1, dest.clamp_min(0).long()).masked_fill(~valid, -1)
    order = torch.argsort(
        torch.where(hits, offsets, n).T.contiguous(), dim=1, stable=True
    )
    counts = hits.sum(0)
    hist = (fanout[:, None] == torch.arange(ep_size + 1, device=device)).sum(0)
    remote = counts.sum() - counts[rank]
    invalid = ((ids < -1) | (ids >= num_experts)).any()
    summary = torch.cat((counts, hist, torch.stack((remote, invalid))))
    return Routes(
        ids,
        weights,
        dest,
        assignment,
        row,
        mask,
        fanout,
        local,
        sparse,
        dense,
        order,
        summary,
    )


@dataclass(frozen=True)
class SparseMoEPlan:
    backend: str
    token_policy: str
    active_rank_mask: tuple[bool, ...]
    active_edge_mask: tuple[tuple[bool, ...], ...]
    single_or_dual_slot: str
    precision_contract: str
    fallback_reason: str | None
    send_count: tuple
    recv_count: tuple
    active_send: tuple
    active_recv: tuple
    wire_count: tuple
    fanout_histogram: tuple
    max_send_rows: int
    max_recv_rows: int
    remote_unique_row_ratio: float
    estimated_padding_rows: int
    history: dict
    switched: bool


class SparseMoEScheduler:
    def __init__(self, backend, *, relaxed=False, calibration=None, slots=1):
        if backend not in (BASE, TOKEN, ACTIVE, BOTH, AUTO) or slots not in (1, 2):
            raise ValueError("Invalid sparse policy or slot count")
        self.backend = backend
        self.relaxed = relaxed
        self.calibration = calibration or {}
        self.slots = slots
        self.previous = BASE
        self.residence = 0
        paths = self.calibration.get("paths", {})
        self.active_only = backend == ACTIVE or (
            backend == AUTO
            and self.profitable(paths.get(ACTIVE, {}))
            and not any(self.profitable(paths.get(p, {})) for p in (TOKEN, BOTH))
        )

    def matches(self, policy, sizes, hidden):
        record = self.calibration.get("paths", {}).get(policy, {})
        return (
            record.get("hidden", hidden) == hidden
            and min(sizes) >= record.get("min_source", 0)
            and max(sizes) <= record.get("max_source", max(sizes))
            and sum(n > 0 for n in sizes) <= record.get("max_sources", EP)
        )

    def can_bypass(self, sizes, hidden):
        if self.backend == AUTO and self.active_only:
            return not self.matches(ACTIVE, sizes, hidden)
        paths = self.calibration.get("paths", {})
        return self.backend == AUTO and not any(
            self.matches(p, sizes, hidden) and self.profitable(paths.get(p, {}))
            for p in (TOKEN, ACTIVE, BOTH)
        )

    def plan(
        self,
        summaries,
        sizes,
        hidden,
        unsupported=None,
        *,
        trio_ready=False,
        allow_active=True,
    ):
        peers = len(sizes)
        if len(summaries) != peers or not (
            peers == EP or (peers == 8 and self.backend == TOKEN)
        ):
            raise ValueError("Invalid EP metadata count")
        send = tuple(tuple(s[:peers]) for s in summaries)
        recv = tuple(zip(*send))
        for n, row in zip(sizes, summaries, strict=True):
            degrees = row[peers:-2]
            if (
                len(row) != 2 * peers + 3
                or row[-1]
                or min(row) < 0
                or sum(degrees) != n
                or sum(row[:peers]) != sum(i * x for i, x in enumerate(degrees))
                or max(row[:peers]) > n - degrees[0]
            ):
                raise RuntimeError("Invalid route metadata, abort EP step")
        if any(s[-2] != sum(s[:peers]) - s[r] for r, s in enumerate(summaries)):
            raise RuntimeError("Inconsistent remote count")
        outgoing = tuple(any(s) for s in send)
        incoming = tuple(any(s) for s in recv)
        active = tuple(a or b for a, b in zip(outgoing, incoming))
        edges = tuple(tuple(bool(v) for v in row) for row in send)
        hist = tuple(map(sum, zip(*(r[peers:-2] for r in summaries))))
        valid = sum(hist[1:])
        ratio = sum(s[-2] for s in summaries) / max(1, valid * (peers - 1))
        peak_send = max(sum(row) - row[i] for i, row in enumerate(send))
        peak_recv = max(sum(row) - row[i] for i, row in enumerate(recv))
        dense = [sum(s[peers + peers // 2 + 1 : -2]) for s in summaries]
        padding = max(dense) * peers - sum(dense)
        policy = self.backend
        reason = unsupported
        history = {}
        if policy == AUTO:
            cfg = self.calibration
            use_tokens = (
                not self.active_only
                and self.matches(TOKEN, sizes, hidden)
                and ratio <= cfg.get("max_remote_ratio", 0.6)
                and hist[1] + hist[2] >= valid * 0.5
                and peak_send * hidden * 2 >= cfg.get("min_bytes", 65536)
            )
            active_cfg = cfg.get("paths", {}).get(ACTIVE, {})
            use_active = (
                allow_active
                and self.matches(ACTIVE, sizes, hidden)
                and sum(active) <= min(EP - 1, active_cfg.get("max_active", EP - 1))
                and peak_recv <= cfg.get("max_recv", 2048)
            )
            if use_active:
                policy = (
                    BOTH if use_tokens and self.matches(BOTH, sizes, hidden) else ACTIVE
                )
            else:
                policy = TOKEN if use_tokens else BASE
            history = cfg.get("paths", {}).get(policy, {})
            if not reason:
                if not self.residence:
                    reason = "cold_start"
                elif not valid or policy == BASE:
                    reason = "dense_or_small"
                elif self.previous != policy and self.residence < cfg.get(
                    "min_residence", 3
                ):
                    reason = "residence"
                elif not self.matches(policy, sizes, hidden) or not self.profitable(
                    history
                ):
                    reason = "no_calibrated_gain"
        trio = (
            trio_ready
            and policy == ACTIVE
            and hidden == 2048
            and tuple(sizes) == (1,) * EP
            and valid == 1
            and sum(active) == 3
            and peak_send == 2
        )
        if not reason and policy in (ACTIVE, BOTH):
            if all(active):
                reason = "all_active"
            elif not self.relaxed and not trio and (hist[3] or hist[4]):
                reason = "reduction_order"
        if reason:
            policy = BASE
        switched = policy != self.previous
        self.residence = 1 if switched else self.residence + 1
        self.previous = policy
        wire = send
        if policy == ACTIVE:
            # Ablation: transmit the entire source batch on each live edge.
            wire = tuple(
                tuple(sizes[src] if count else 0 for count in row)
                for src, row in enumerate(send)
            )
        if policy == BASE:
            wire = tuple((n,) * peers for n in sizes)
        edge_policy = "decode_trio" if trio else "whole_edge"
        return SparseMoEPlan(
            policy,
            {BASE: "gather", ACTIVE: edge_policy}.get(policy, "local_sparse_dense"),
            active,
            edges,
            "dual" if self.slots == 2 else "single",
            "relaxed" if self.relaxed and policy != BASE else "exact",
            reason,
            send,
            recv,
            outgoing,
            incoming,
            wire,
            hist,
            peak_send,
            peak_recv,
            ratio,
            padding,
            history,
            switched,
        )

    @staticmethod
    @lru_cache(maxsize=4096)
    def decode8(masks, previous, reason, slots):
        send = tuple(tuple((m >> i) & 1 for i in range(8)) for m in masks)
        recv = tuple(zip(*send))
        outgoing = tuple(map(bool, masks))
        incoming = tuple(map(any, recv))
        active = tuple(a or b for a, b in zip(outgoing, incoming))
        degrees = [m.bit_count() for m in masks]
        remote = [sum(row) - row[i] for i, row in enumerate(send)]
        if not reason:
            if all(active):
                reason = "all_active"
            elif sum(outgoing) != 1:
                reason = "not_single_source"
        policy = BASE if reason else ACTIVE
        return SparseMoEPlan(
            policy,
            "gather" if reason else "decode_ep8",
            active,
            tuple(tuple(map(bool, row)) for row in send),
            "dual" if slots == 2 else "single",
            "exact",
            reason,
            send,
            recv,
            outgoing,
            incoming,
            ((1,) * 8,) * 8 if reason else send,
            tuple(degrees.count(d) for d in range(9)),
            max(remote),
            max(sum(row) - row[i] for i, row in enumerate(recv)),
            sum(remote) / max(1, 7 * sum(outgoing)),
            0,
            {},
            policy != previous,
        )

    @staticmethod
    def profitable(history):
        fields = ("p50_us", "p95_us", "baseline_p50_us", "baseline_p95_us", "switch_us")
        if not all(
            k in history and isfinite(history[k]) and history[k] >= 0 for k in fields
        ):
            return False
        return all(
            history[k] + history["switch_us"] < history["baseline_" + k]
            for k in ("p50_us", "p95_us")
        )
