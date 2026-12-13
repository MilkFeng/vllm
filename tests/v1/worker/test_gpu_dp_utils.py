# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

import pytest

from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=local_allow_skip,
        )
    assert sync is not None
    return sync.skip_drafts


def test_skip_drafts_requires_all_ranks():
    assert _run_sync(True, True)
    assert not _run_sync(True, False)
    assert not _run_sync(False, True)
    assert not _run_sync(False, False)


@pytest.mark.parametrize(
    "phases, expected",
    [
        ([None] * 8, 0),
        ([None] * 7 + [True], 0),
        ([False, True] + [None] * 6, 0),
        ([None] * 7 + [False], 1),
        ([False, False] + [None] * 6, 2),
    ],
)
@pytest.mark.parametrize("backend", ["token_sparse", "active_rank_sparse"])
def test_decode_agreement_excludes_prefill_and_dummy_rows(phases, expected, backend):
    """All ranks have one physical row, even for a one-token prompt."""
    config = ParallelConfig()
    config.all2all_backend = backend

    def reduce_votes(tensor):
        for peer, phase in enumerate(phases):
            if peer != rank:
                tensor[0, peer] = 1
                tensor[5, peer] = 1
                tensor[7, peer] = 0 if phase is None else (-1 if phase else 1)

    with mock.patch.object(dp_utils, "get_dp_group") as group:
        group.return_value.cpu_all_reduce_ = reduce_votes
        for rank, phase in enumerate(phases):
            _, sync = dp_utils.dispatch_cg_and_sync_dp(
                cudagraph_manager=None,
                num_reqs=1,
                num_tokens=1,
                uniform_token_count=1,
                dp_size=8,
                dp_rank=rank,
                need_eager=True,
                parallel_config=config,
                has_prefill=phase,
            )
            assert sync is not None
            assert sync.num_decode_tokens == expected
            assert sync.num_tokens_across_dp.tolist() == [1] * 8


def test_dispatch_dp1_returns_no_sync():
    # With a single rank there is no agreement to make; callers fall back to
    # their local allow_skip_drafts value.
    _, sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=None,
        num_reqs=2,
        num_tokens=4,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        allow_skip_drafts=True,
    )
    assert sync is None
