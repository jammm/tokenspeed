"""Contract for physical cache-page sanitization.

``ModelExecutor.zero_cache_pages`` runs the scheduler's page-reuse list through
the target pool and any stateful draft pool. Only pools that alias recurrent
state and KV bytes need this; pure-attention pools do not, so the page list is
safely ignored for them instead of crashing the engine at startup.
"""

from __future__ import annotations

import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ci_system.ci_register import register_cuda_ci  # noqa: E402

register_cuda_ci(est_time=15, suite="runtime-1gpu")


class _Stream:
    """Records the streams it was asked to wait on, in call order."""

    def __init__(self, name, trace):
        self.name = name
        self._trace = trace

    def wait_stream(self, stream):
        self._trace.append((self.name, "waits on", stream.name))


def _as_lists(pages):
    """Translated pages arrive as per-group arrays; compare them as lists."""
    return {group: list(map(int, ids)) for group, ids in pages.items()}


class TestZeroCachePagesContractTest:
    # Group-keyed requests are translated from scheduler (virtual) IDs before
    # any pool sees them; every group here is replicated, so the translation
    # only drops the reserved null block 0.
    _GROUPS = ("full", "state", "history", "target_only")

    @classmethod
    def _fake(cls, pool, draft_pool, trace):
        return types.SimpleNamespace(
            token_to_kv_pool=pool,
            draft_token_to_kv_pool=draft_pool,
            device="cpu",
            default_stream=_Stream("default", trace),
            execution_stream=_Stream("execution", trace),
            _cache_runtime_contract=types.SimpleNamespace(
                group_specs=tuple(
                    types.SimpleNamespace(group_id=group_id, shard_count=1)
                    for group_id in cls._GROUPS
                ),
                virtual_block_counts={group_id: 64 for group_id in cls._GROUPS},
            ),
            _cache_kvp_rank=0,
        )

    @classmethod
    def _call(cls, pool, page_ids, draft_pool=None):
        from tokenspeed.runtime.execution.model_executor import ModelExecutor

        fake = cls._fake(pool, draft_pool, trace=[])
        return ModelExecutor.zero_cache_pages(fake, page_ids)

    def test_empty_page_list_is_a_noop(self):
        from tokenspeed.runtime.execution.model_executor import ModelExecutor

        trace = []
        fake = self._fake(types.SimpleNamespace(), None, trace)
        assert (ModelExecutor.zero_cache_pages(fake, [])) is None
        assert (trace) == ([]), "an empty list places no fence either"

    def test_zeroing_orders_itself_behind_the_default_stream(self):
        # The zeroing runs on the execution stream, behind the forwards in
        # flight there (the pages' previous owner may still be writing them),
        # and waits for the plan's store fence and copies on the default
        # stream before the pool touches a byte. The function places that
        # wait itself rather than relying on a caller-side fence, and the
        # default stream never waits on the execution stream here.
        from tokenspeed.runtime.execution.model_executor import ModelExecutor

        trace = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_pages=lambda page_ids: trace.append(("zero", list(page_ids))),
        )
        fake = self._fake(pool, None, trace)
        assert (ModelExecutor.zero_cache_pages(fake, [4, 5])) is None
        assert (trace) == ([("execution", "waits on", "default"), ("zero", [4, 5])])

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
    def test_zeroing_launches_on_the_execution_stream(self):
        # On a device the pool's kernels go to the execution stream (not the
        # current, default stream) and the returned event is recorded there.
        from tokenspeed.runtime.execution.model_executor import ModelExecutor

        seen = []
        execution = torch.cuda.Stream()
        page = torch.ones(1024, device="cuda")

        def zero_pages(page_ids):
            seen.append(torch.cuda.current_stream())
            page.zero_()

        pool = types.SimpleNamespace(requires_page_zeroing=True, zero_pages=zero_pages)
        fake = self._fake(pool, None, [])
        fake.device = "cuda"
        fake.device_module = torch.cuda
        fake.default_stream = torch.cuda.default_stream()
        fake.execution_stream = execution
        with torch.cuda.stream(fake.default_stream):
            done = ModelExecutor.zero_cache_pages(fake, [4, 5])
            assert torch.cuda.current_stream() == fake.default_stream
        assert seen == [execution]
        done.synchronize()
        assert int(page.count_nonzero()) == 0

    def test_pure_attention_pool_ignores_page_reuse_list(self):
        # No zero_pages and not flagged as state-aliasing -> skip, no raise.
        pool = types.SimpleNamespace(requires_page_zeroing=False)
        assert (self._call(pool, [1, 2, 3])) is None

    def test_missing_flag_defaults_to_skip(self):
        pool = types.SimpleNamespace()  # attribute absent entirely
        assert (self._call(pool, [1, 2, 3])) is None

    def test_state_aliasing_pool_without_impl_fails_loudly(self):
        # Declares it needs zeroing but forgot to implement it -> tripwire.
        pool = types.SimpleNamespace(requires_page_zeroing=True)
        with pytest.raises((RuntimeError)):
            self._call(pool, [1, 2, 3])

    def test_pool_with_impl_is_invoked(self):
        seen = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_pages=lambda page_ids: seen.append(list(page_ids)),
        )
        # device="cpu" -> returns None after invoking zero_pages.
        assert (self._call(pool, [4, 5])) is None
        assert (seen) == ([[4, 5]])

    def test_group_aware_pool_is_invoked(self):
        seen = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: seen.append(_as_lists(pages)),
        )
        pages = {"full": [4, 5], "state": [9]}
        assert (self._call(pool, pages)) is None
        assert (seen) == ([pages])

    def test_group_aware_pool_never_sees_the_null_block(self):
        seen = []
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: seen.append(_as_lists(pages)),
        )
        assert (self._call(pool, {"full": [0, 4], "state": [0]})) is None
        assert (seen) == ([{"full": [4], "state": []}])

    def test_group_aware_pool_rejects_out_of_range_virtual_blocks(self):
        pool = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: None,
        )
        with pytest.raises((IndexError)):
            self._call(pool, {"full": [64]})

    def test_stateful_draft_pool_zeros_its_group_subset(self):
        target_seen = []
        draft_seen = []
        target = types.SimpleNamespace(
            requires_page_zeroing=True,
            zero_new_blocks=lambda pages: target_seen.append(_as_lists(pages)),
        )
        draft = types.SimpleNamespace(
            requires_page_zeroing=True,
            arena=types.SimpleNamespace(
                cache_group_specs=(
                    types.SimpleNamespace(group_id="history"),
                    types.SimpleNamespace(group_id="state"),
                ),
            ),
            zero_new_blocks=lambda pages: draft_seen.append(_as_lists(pages)),
        )
        pages = {"history": [4], "state": [9], "target_only": [12]}

        assert (self._call(target, pages, draft)) is None
        assert (target_seen) == ([pages])
        assert (draft_seen) == ([{"history": [4], "state": [9]}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, *sys.argv[1:]]))
