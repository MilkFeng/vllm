# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

from vllm.model_executor.layers.fused_moe.sparse_scheduler import (
    ACTIVE,
    AUTO,
    BASE,
    BOTH,
    TOKEN,
    SparseMoEScheduler,
    analyze_routes,
)


@pytest.mark.parametrize("k", [1, 2, 8])
def test_unique_packet_preserves_every_slot(k):
    ids = torch.tensor(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [16, 17, 18, 19, 20, 21, 22, 23],
            [48, 32, 0, 16, 49, 1, 33, 17],
            [16, 0, 17, 1, 18, 2, 19, 3],
            [-1] * 8,
        ],
        dtype=torch.int32,
    )[:, :k]
    weights = torch.arange(ids.numel(), dtype=torch.float32).view_as(ids) / 32
    routes = analyze_routes(ids, weights, 0, 64)
    assert routes.order.is_contiguous()
    assert routes.rank_mask.tolist() == [
        1,
        2,
        {1: 8, 2: 12, 8: 15}[k],
        2 if k == 1 else 3,
        0,
    ]
    assert routes.fanout.tolist() == [m.bit_count() for m in routes.rank_mask.tolist()]
    assert int(routes.local_token_count) == 1
    assert torch.equal(routes.route_weight, weights)
    for peer in range(4):
        expected = [
            i for i, t in enumerate(ids) if any(int(e) // 16 == peer for e in t)
        ]
        expected.sort(key=lambda i: int(routes.dense[i]))
        assert routes.order[peer, : len(expected)].tolist() == expected
        assert routes.summary[peer] == len(expected)
    for i, row in enumerate(ids):
        for j, expert in enumerate(row):
            assert routes.assignment_id[i, j] == i * k + j
            pos = routes.assignment_to_row[i, j]
            if expert < 0:
                assert pos == -1
            else:
                assert routes.order[expert // 16, pos] == i
    if k == 8:
        assert routes.assignment_to_row[1].unique().numel() == 1
        assert routes.remote_unique_count == 5


def metadata(ranks):
    sizes, summaries = [], []
    for rank, rows in enumerate(ranks):
        ids = (
            torch.tensor(rows, dtype=torch.int32)
            if rows
            else torch.empty((0, 2), dtype=torch.int32)
        )
        routes = analyze_routes(
            ids, torch.ones_like(ids, dtype=torch.float32), rank, 64
        )
        sizes.append(len(rows))
        summaries.append(routes.summary.tolist())
    return summaries, sizes, 4096


def test_ep8_token_rows_keep_rank_seven_and_repeated_expert_assignments():
    ids = torch.tensor(
        [[0, 8, 16, 24, 32, 40, 48, 56], [56, 58, 59, 57, 60, 61, 62, 63]],
        dtype=torch.int32,
    )
    routes = analyze_routes(ids, torch.ones_like(ids).float(), 0, 64, ep_size=8)
    assert routes.rank_mask.tolist() == [255, 128]
    assert routes.order[7].tolist() == [1, 0]
    assert routes.assignment_to_row[1].tolist() == [0] * 8
    rows = [routes.summary.tolist()] + [[0] * 19] * 7
    plan = SparseMoEScheduler(TOKEN).plan(rows, [2] + [0] * 7, 4096)
    assert plan.backend == TOKEN
    assert plan.recv_count[7][0] == plan.send_count[0][7] == 2
    assert plan.fanout_histogram == (0, 1, 0, 0, 0, 0, 0, 0, 1)
    assert plan.remote_unique_row_ratio == 8 / 14
    assert plan.estimated_padding_rows == 7


def test_receive_only_and_local_only():
    inputs = metadata([[[16, 17], [16, 1]], [], [[32, 33]], []])
    p = SparseMoEScheduler(BOTH).plan(*inputs)
    assert p.backend == BOTH
    assert p.active_rank_mask == (True, True, True, False)
    assert p.active_send == (True, False, True, False)
    assert p.recv_count[1] == (2, 0, 0, 0)
    assert p.send_count[0] == (1, 2, 0, 0)
    assert p.active_edge_mask[0] == (True, True, False, False)
    assert p.max_send_rows == p.max_recv_rows == 2


def test_invalid_metadata_aborts():
    inputs = metadata([[[0, 1]], [], [], []])
    inputs[0][0][0] += 1
    with pytest.raises(RuntimeError, match="metadata"):
        SparseMoEScheduler(TOKEN).plan(*inputs)


def test_precision_and_fallback():
    inputs = metadata([[[0, 16, 32]], [], [], []])
    assert SparseMoEScheduler(ACTIVE).plan(*inputs).fallback_reason == "reduction_order"
    assert SparseMoEScheduler(ACTIVE, relaxed=True).plan(*inputs).backend == ACTIVE
    assert SparseMoEScheduler(TOKEN).plan(*inputs, "memory").backend == BASE
    assert SparseMoEScheduler(ACTIVE).plan(*metadata([[[0, 1]]] * 4)).backend == BASE


def test_trio_requires_qualified_single_source_and_two_remote_peers():
    empty = [[-1] * 8]
    routes = [[[0, 16, 32, 1, 17, 33, 2, 3]], empty, empty, empty]
    sched = SparseMoEScheduler(ACTIVE)
    records, sizes, _ = metadata(routes)
    assert sched.plan(records, sizes, 2048).fallback_reason == "reduction_order"
    p = sched.plan(records, sizes, 2048, trio_ready=True)
    assert p.token_policy == "decode_trio"
    assert p.precision_contract == "exact"
    assert p.active_rank_mask == (True, True, True, False)
    assert p.send_count[0] == (1, 1, 1, 0)
    assert sched.plan(records, sizes, 2048, "oom", trio_ready=True).backend == BASE
    routes[1] = [[16] * 8]
    assert sched.plan(*metadata(routes), trio_ready=True).backend == BASE
    routes[1] = empty
    routes[0] = [[16, 32, 48, 17, 33, 49, 18, 34]]
    assert (
        sched.plan(*metadata(routes), trio_ready=True).fallback_reason == "all_active"
    )
    routes[0] = [[16, 32, 17, 33, 18, 34, 19, 35]]
    records, sizes, _ = metadata(routes)
    assert (
        sched.plan(records, sizes, 2048, trio_ready=True).token_policy == "decode_trio"
    )


@pytest.mark.parametrize(
    "policy,rows",
    [
        (BOTH, [[[16, 17]], [], [], []]),
        (TOKEN, [[[16, 17]], [[32, 33]], [[48, 49]], [[0, 1]]]),
        (ACTIVE, [[[16, 32]], [], [], []]),
    ],
)
def test_calibration_and_residence(policy, rows):
    history = dict(
        p50_us=10, p95_us=20, baseline_p50_us=15, baseline_p95_us=25, switch_us=2
    )
    cfg = dict(paths={policy: history}, min_bytes=1)
    scheduler = SparseMoEScheduler(AUTO, calibration=cfg)
    inputs = metadata(rows)
    assert scheduler.plan(*inputs).fallback_reason == "cold_start"
    assert scheduler.plan(*inputs).fallback_reason == "residence"
    assert scheduler.plan(*inputs).backend == BASE
    assert scheduler.plan(*inputs).backend == policy
    history["switch_us"] = 6
    assert scheduler.plan(*inputs).backend == BASE


def test_prefill_disables_rank_scheduling_but_allows_token_sparsity():
    costs = dict(
        p50_us=5, p95_us=7, baseline_p50_us=10, baseline_p95_us=13, switch_us=1
    )
    cfg = dict(min_bytes=1, min_residence=1, paths={BOTH: costs, TOKEN: costs})
    scheduler = SparseMoEScheduler(AUTO, calibration=cfg)
    inputs = metadata([[[16, 17]], [], [], []])
    assert scheduler.plan(*inputs).backend == BASE
    assert scheduler.plan(*inputs).backend == BOTH
    assert scheduler.plan(*inputs, allow_active=False).backend == TOKEN
    assert scheduler.plan(*inputs).backend == BOTH


def test_independent_batch_windows():
    costs = dict(
        p50_us=5, p95_us=7, baseline_p50_us=10, baseline_p95_us=13, switch_us=1
    )
    cfg = dict(
        min_bytes=0,
        min_residence=1,
        paths={
            TOKEN: dict(costs, hidden=4096, min_source=512, max_source=512),
            ACTIVE: dict(costs, hidden=4096, max_source=16, max_active=1),
        },
    )
    scheduler = SparseMoEScheduler(AUTO, calibration=cfg)
    assert scheduler.can_bypass([128] * 4, 4096)
    assert scheduler.can_bypass([512] * 4, 2048)
    assert not scheduler.can_bypass([512] * 4, 4096)
    small = metadata([[[0, 1]], [], [], []])
    assert scheduler.plan(*small).backend == BASE
    assert scheduler.plan(*small).backend == ACTIVE
    assert scheduler.plan(*metadata([[[16, 17]], [], [], []])).backend == BASE
    large = metadata(
        [[[0, 1]] * 512, [[16, 17]] * 512, [[32, 33]] * 512, [[48, 49]] * 512]
    )
    assert scheduler.plan(*large).backend == TOKEN


def test_decode_calibration_excludes_remote_and_multiple_sources():
    window = dict(
        hidden=2048,
        max_sources=1,
        max_active=1,
        max_source=16,
        p50_us=500,
        p95_us=540,
        baseline_p50_us=570,
        baseline_p95_us=600,
        switch_us=25,
    )
    scheduler = SparseMoEScheduler(AUTO, calibration={"paths": {ACTIVE: window}})
    assert scheduler.can_bypass([1, 1, 0, 0], 2048)
    assert scheduler.can_bypass([0, 17, 0, 0], 2048)
    assert not scheduler.can_bypass([0, 1, 0, 0], 2048)
    for _ in range(4):
        summaries, sizes, _ = metadata([[], [[16, 17]], [], []])
        plan = scheduler.plan(summaries, sizes, 2048)
    assert plan.backend == ACTIVE
    summaries, sizes, _ = metadata([[], [[32, 33]], [], []])
    assert scheduler.plan(summaries, sizes, 2048).backend == BASE
