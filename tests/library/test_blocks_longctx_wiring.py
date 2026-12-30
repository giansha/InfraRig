"""Unit tests for Wave 2 catalog/wrapper wiring of long-context & concurrency invariants."""

from __future__ import annotations

import pytest

from infrarig.analysis.whatif import audit_model_invariants as analysis_audit
from infrarig.library import Workspace, audit_model_invariants, describe
from infrarig.library import __all__ as library_all
from infrarig.library.blocks.device import (
    cached_serving_batcher,
    continuous_batcher,
    radix_prefix_cache,
    serving_batcher,
    spec_batcher,
    spec_serving_batcher,
)

NEW_BATCHER_KEYS = {
    "max_consecutive_prefill_steps",
    "max_prefill_tokens",
    "chunk_align_pages",
    "spec_accept_by_req",
    "spec_accept_by_prefix",
}


def test_audit_model_invariants_reexported():
    assert audit_model_invariants is analysis_audit
    assert "audit_model_invariants" in library_all


def test_describe_param_specs_parity():
    desc = describe()
    for name in (
        "continuous_batcher@1",
        "serving_batcher@1",
        "cached_serving_batcher@1",
        "spec_batcher@1",
        "spec_serving_batcher@1",
    ):
        card = desc[name]
        assert NEW_BATCHER_KEYS <= set(card["param_specs"])
        assert set(card["needs"]) <= set(card["param_specs"])
        # New optional keys must stay out of `needs` so existing refine() callers remain valid.
        assert not (NEW_BATCHER_KEYS & set(card["needs"]))

    rc = desc["radix_prefix_cache@1"]
    assert "write_through_overhead_ns" in rc["param_specs"]
    assert "write_through_overhead_ns" not in rc["needs"]
    assert "default True" in rc["param_specs"]["write_through_async"]
    assert set(rc["needs"]) <= set(rc["param_specs"])


@pytest.mark.parametrize(
    "builder",
    [
        continuous_batcher,
        serving_batcher,
        cached_serving_batcher,
        spec_batcher,
        spec_serving_batcher,
    ],
)
def test_batcher_wrappers_omit_default_new_keys(builder):
    w = Workspace()
    kv = w.pool("kv", "page", 16)
    blk_default = builder(kv, max_num_batched_tokens=64, max_num_seqs=4)
    assert not (NEW_BATCHER_KEYS & set(blk_default.params))

    blk_explicit_defaults = builder(
        kv,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        max_consecutive_prefill_steps=0,
        max_prefill_tokens=0,
        chunk_align_pages=False,
        spec_accept_by_req={},
        spec_accept_by_prefix={},
    )
    assert blk_explicit_defaults.params == blk_default.params


@pytest.mark.parametrize(
    "builder,extra_kwargs",
    [
        (continuous_batcher, {}),
        (serving_batcher, {}),
        (cached_serving_batcher, {}),
        (spec_batcher, {}),
        (spec_serving_batcher, {"use_cache": True}),
        (spec_serving_batcher, {"use_cache": False}),
    ],
)
def test_batcher_wrappers_emit_non_default_new_keys(builder, extra_kwargs):
    w = Workspace()
    kv = w.pool("kv", "page", 16)
    blk = builder(
        kv,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        spec_draft_tokens=2,
        max_consecutive_prefill_steps=3,
        max_prefill_tokens=128,
        chunk_align_pages=True,
        spec_accept_by_req={"r1": (1, 0, 2)},
        spec_accept_by_prefix={"repo": (0, 1, 3)},
        **extra_kwargs,
    )
    if builder is spec_serving_batcher and extra_kwargs.get("use_cache") is False:
        assert blk.kind == "spec_batcher@1"
    assert blk.params["max_consecutive_prefill_steps"] == 3
    assert blk.params["max_prefill_tokens"] == 128
    assert blk.params["chunk_align_pages"] is True
    assert blk.params["spec_accept_by_req"] == {"r1": [1, 0, 2]}
    assert blk.params["spec_accept_by_prefix"] == {"repo": [0, 1, 3]}


def test_batcher_wrapper_forwards_bool_for_int_validation():
    w = Workspace()
    kv = w.pool("kv", "page", 16)
    blk = continuous_batcher(
        kv,
        max_num_batched_tokens=64,
        max_num_seqs=4,
        max_consecutive_prefill_steps=True,
        max_prefill_tokens=True,
    )
    assert blk.params["max_consecutive_prefill_steps"] is True
    assert blk.params["max_prefill_tokens"] is True


def test_radix_prefix_cache_wrapper_default_omission_and_emission():
    w = Workspace()
    l1 = w.pool("l1", "page", 8)
    l2 = w.pool("l2", "page", 16)
    h2d = w.flow("h2d", "B/ns", 10)

    blk_default = radix_prefix_cache(l1, l2, h2d)
    assert set(blk_default.params) == {"write_policy", "restore_overhead_ns", "evict_overhead_ns"}

    blk_explicit_async = radix_prefix_cache(
        l1, l2, h2d, write_through_async=True, write_through_overhead_ns=0
    )
    assert blk_explicit_async.params == blk_default.params

    blk_blocking = radix_prefix_cache(
        l1,
        l2,
        h2d,
        write_policy="write_through",
        write_through_async=False,
        write_through_overhead_ns=500,
    )
    assert blk_blocking.params["write_through_async"] is False
    assert blk_blocking.params["write_through_overhead_ns"] == 500

    blk_bad_bool = radix_prefix_cache(l1, l2, h2d, write_through_overhead_ns=True)
    assert blk_bad_bool.params["write_through_overhead_ns"] is True
