"""Unit and integration tests for static model invariant audits in What-If analysis."""

from __future__ import annotations

import pytest

from infrarig.analysis.dse import ObjectiveSpec
from infrarig.analysis.whatif import (
    WhatIfLedger,
    analyze_critical_path_headroom,
    audit_extrapolation_drift,
    audit_model_invariants,
)
from infrarig.library import GPU, Workspace, device
from infrarig.library.blocks.comm import batch_transfer_op
from infrarig.library.blocks.device import (
    cached_serving_batcher,
    radix_prefix_cache,
    state_pool_gate,
)
from infrarig.library.blocks.operators import attention_op
from infrarig.library.blocks.workloads import request_source
from infrarig.library.whatif import WhatIfSandbox


def _base_doc(
    *,
    resources: dict | None = None,
    components: dict | None = None,
    links: list | None = None,
) -> dict:
    return {
        "version": 1,
        "resources": dict(resources or {}),
        "components": dict(components or {}),
        "links": list(links or []),
        "inputs": [],
        "costs": {},
        "metadata": {},
    }


def _gate_comp(pool: str, *, slots_per_req: int = 1, allow_prefix_cache: bool = True) -> dict:
    return {
        "type": "state_pool_gate@1",
        "params": {
            "slots_per_req": slots_per_req,
            "allow_prefix_cache": allow_prefix_cache,
        },
        "bind": {"state_pool": pool},
        "scope": "gpu0",
    }


def _batcher_comp(
    *,
    ctype: str = "serving_batcher@1",
    max_num_seqs: int = 4,
    spec_draft_tokens: int = 0,
    kv_pool: str = "kv",
) -> dict:
    return {
        "type": ctype,
        "params": {
            "max_num_batched_tokens": 1024,
            "max_num_seqs": max_num_seqs,
            "spec_draft_tokens": spec_draft_tokens,
        },
        "bind": {"kv_pool": kv_pool},
        "scope": "gpu0",
    }


def _cache_comp(
    *,
    write_policy: str = "write_through",
    evict_link: str | None = "pcie_d2h",
    restore_link: str = "pcie_h2d",
) -> dict:
    bind = {
        "l1_pool": "kv_l1",
        "l2_pool": "kv_l2",
        "restore_link": restore_link,
    }
    if evict_link is not None:
        bind["evict_link"] = evict_link
    return {
        "type": "radix_prefix_cache@1",
        "params": {"write_policy": write_policy},
        "bind": bind,
        "scope": "gpu0",
    }


def _xfer_comp(
    *,
    link: str = "pcie_h2d",
    fixed_bytes: int = 0,
    bytes_per_token: int = 0,
    bytes_per_seq: int = 0,
) -> dict:
    return {
        "type": "batch_transfer_op@1",
        "params": {
            "fixed_bytes": fixed_bytes,
            "bytes_per_token": bytes_per_token,
            "bytes_per_seq": bytes_per_seq,
        },
        "bind": {"link": link},
        "scope": "gpu0",
    }


def test_state_pool_caps_concurrency_and_clears_when_raised():
    doc_capped = _base_doc(
        resources={"state": {"kind": "pool", "unit": "slot", "capacity": 11}},
        components={
            "gate": _gate_comp("state", slots_per_req=5, allow_prefix_cache=False),
            "batcher": _batcher_comp(
                ctype="spec_serving_batcher@1", max_num_seqs=4, spec_draft_tokens=7
            ),
        },
        links=[["gate.admitted", "batcher.arrive"]],
    )
    warns = audit_model_invariants(doc_capped)
    caps = [w for w in warns if w["code"] == "state_pool_caps_concurrency"]
    assert len(caps) == 1
    assert caps[0]["severity"] == "high"
    assert "eff_cap=2" in caps[0]["message"]
    assert "4" in caps[0]["message"]

    # Raising pool capacity to 21 yields 21 // 5 = 4 >= max_num_seqs=4
    doc_ok = _base_doc(
        resources={"state": {"kind": "pool", "unit": "slot", "capacity": 21}},
        components=doc_capped["components"],
        links=doc_capped["links"],
    )
    assert [
        w for w in audit_model_invariants(doc_ok) if w["code"] == "state_pool_caps_concurrency"
    ] == []


def test_multi_instance_and_pd_link_reachability_no_cartesian_false_positives():
    """Review Focus #3: independent gate->batcher chains and PD handoffs never cross-pair."""
    doc = _base_doc(
        resources={
            "p_state": {"kind": "pool", "unit": "slot", "capacity": 11},
            "d_state": {"kind": "pool", "unit": "slot", "capacity": 21},
        },
        components={
            "g1": _gate_comp("p_state", slots_per_req=5, allow_prefix_cache=False),
            "relay": {"type": "router@1", "params": {}, "bind": {}, "scope": "gpu0"},
            "b1": _batcher_comp(max_num_seqs=2, spec_draft_tokens=0),
            "g2": _gate_comp("d_state", slots_per_req=5, allow_prefix_cache=True),
            "b2": _batcher_comp(
                ctype="spec_serving_batcher@1", max_num_seqs=4, spec_draft_tokens=5
            ),
        },
        links=[
            # Chain 1 (multi-hop): g1 cap 11 // 5 = 2 == b1 max_num_seqs=2 (OK)
            ["g1.admitted", "relay.in"],
            ["relay.out", "b1.arrive"],
            # PD handoff across batchers must NOT cause g1 to pair with b2 (where 11//5=2 < 4)
            ["b1.kv_handoff", "b2.arrive"],
            # Chain 2 (direct): g2 cap 21 // 5 = 4 == b2 max_num_seqs=4 (OK)
            ["g2.admitted", "b2.arrive"],
        ],
    )
    warns = audit_model_invariants(doc)
    assert [w for w in warns if w["code"] == "state_pool_caps_concurrency"] == []
    assert [w for w in warns if w["code"] == "spec_hybrid_state_slots_unverified"] == []

    # Also ensure an unlinked gate + batcher does NOT cross-pair
    doc_unlinked = _base_doc(
        resources={"state": {"kind": "pool", "unit": "slot", "capacity": 4}},
        components={
            "g": _gate_comp("state", slots_per_req=4, allow_prefix_cache=True),
            "b": _batcher_comp(ctype="spec_serving_batcher@1", max_num_seqs=8, spec_draft_tokens=4),
        },
        links=[],
    )
    assert audit_model_invariants(doc_unlinked) == []

    # Ensure chained gate (g1.admitted -> g2.arrive -> g2.admitted -> b2.arrive) does NOT pair g1 with b2
    doc_chained_gates = _base_doc(
        resources={
            "s1": {"kind": "pool", "unit": "slot", "capacity": 5},
            "s2": {"kind": "pool", "unit": "slot", "capacity": 20},
        },
        components={
            "g1": _gate_comp("s1", slots_per_req=5, allow_prefix_cache=True),
            "g2": _gate_comp("s2", slots_per_req=5, allow_prefix_cache=False),
            "b2": _batcher_comp(max_num_seqs=4, spec_draft_tokens=0),
        },
        links=[
            ["g1.admitted", "g2.arrive"],
            ["g2.admitted", "b2.arrive"],
        ],
    )
    assert audit_model_invariants(doc_chained_gates) == []


def test_spec_hybrid_state_slots_unverified_conditions():
    # Emits even if pool resource is missing/unbounded
    doc_hit = _base_doc(
        resources={},
        components={
            "gate": _gate_comp("missing_pool", slots_per_req=1, allow_prefix_cache=True),
            "batcher": _batcher_comp(
                ctype="spec_serving_batcher@1", max_num_seqs=2, spec_draft_tokens=7
            ),
        },
        links=[["gate.admitted", "batcher.arrive"]],
    )
    warns = audit_model_invariants(doc_hit)
    assert len(warns) == 1
    assert warns[0]["code"] == "spec_hybrid_state_slots_unverified"
    assert warns[0]["severity"] == "medium"

    # Clears when slots_per_req > 1
    doc_slots2 = _base_doc(
        resources={},
        components={
            "gate": _gate_comp("missing_pool", slots_per_req=2, allow_prefix_cache=True),
            "batcher": _batcher_comp(
                ctype="spec_serving_batcher@1", max_num_seqs=2, spec_draft_tokens=7
            ),
        },
        links=[["gate.admitted", "batcher.arrive"]],
    )
    assert audit_model_invariants(doc_slots2) == []

    # Clears when allow_prefix_cache is False
    doc_no_pc = _base_doc(
        resources={},
        components={
            "gate": _gate_comp("missing_pool", slots_per_req=1, allow_prefix_cache=False),
            "batcher": _batcher_comp(
                ctype="spec_serving_batcher@1", max_num_seqs=2, spec_draft_tokens=7
            ),
        },
        links=[["gate.admitted", "batcher.arrive"]],
    )
    assert audit_model_invariants(doc_no_pc) == []

    # Clears when spec_draft_tokens == 0
    doc_ar = _base_doc(
        resources={},
        components={
            "gate": _gate_comp("missing_pool", slots_per_req=1, allow_prefix_cache=True),
            "batcher": _batcher_comp(
                ctype="serving_batcher@1", max_num_seqs=2, spec_draft_tokens=0
            ),
        },
        links=[["gate.admitted", "batcher.arrive"]],
    )
    assert audit_model_invariants(doc_ar) == []


@pytest.mark.parametrize(
    "xfer_kwargs",
    [
        {"fixed_bytes": 4096},
        {"bytes_per_token": 128},
        {"bytes_per_seq": 256},
    ],
)
def test_disjoint_pcie_links_emits_only_for_active_nonzero_xfer(xfer_kwargs: dict):
    doc_disjoint = _base_doc(
        components={
            "cache": _cache_comp(write_policy="write_through", evict_link="pcie_d2h"),
            "xfer": _xfer_comp(link="pcie_h2d", **xfer_kwargs),
        }
    )
    warns = audit_model_invariants(doc_disjoint)
    assert len(warns) == 1
    assert warns[0]["code"] == "disjoint_pcie_links"
    assert warns[0]["severity"] == "low"


def test_disjoint_pcie_links_skipped_when_shared_absent_zero_or_non_wt():
    # Shared bus link
    doc_shared = _base_doc(
        components={
            "cache": _cache_comp(write_policy="write_through", evict_link="pcie_bus"),
            "xfer": _xfer_comp(link="pcie_bus", fixed_bytes=1024),
        }
    )
    assert audit_model_invariants(doc_shared) == []

    # Shared bus link via restore_link fallback when evict_link omitted
    doc_fallback = _base_doc(
        components={
            "cache": _cache_comp(
                write_policy="write_through", evict_link=None, restore_link="pcie_bus"
            ),
            "xfer": _xfer_comp(link="pcie_bus", fixed_bytes=1024),
        }
    )
    assert audit_model_invariants(doc_fallback) == []

    # Cache-only model (no batch_transfer_op@1)
    doc_cache_only = _base_doc(
        components={"cache": _cache_comp(write_policy="write_through", evict_link="pcie_d2h")}
    )
    assert audit_model_invariants(doc_cache_only) == []

    # All batch_transfer_op@1 ops are zero-byte disabled stages
    doc_zero_xfer = _base_doc(
        components={
            "cache": _cache_comp(write_policy="write_through", evict_link="pcie_d2h"),
            "xfer": _xfer_comp(link="pcie_h2d", fixed_bytes=0, bytes_per_token=0, bytes_per_seq=0),
        }
    )
    assert audit_model_invariants(doc_zero_xfer) == []

    # write_back / none write policy
    for pol in ("write_back", "none"):
        doc_wb = _base_doc(
            components={
                "cache": _cache_comp(write_policy=pol, evict_link="pcie_d2h"),
                "xfer": _xfer_comp(link="pcie_h2d", fixed_bytes=1024),
            }
        )
        assert audit_model_invariants(doc_wb) == []


def test_audit_model_invariants_rejects_non_mapping():
    with pytest.raises(ValueError, match="mapping"):
        audit_model_invariants(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_drift_audit_surfaces_unchanged_baseline_invariants_and_deduplicates():
    doc = _base_doc(
        resources={"state": {"kind": "pool", "unit": "slot", "capacity": 11}},
        components={
            "gate": _gate_comp("state", slots_per_req=5, allow_prefix_cache=False),
            "batcher": _batcher_comp(
                ctype="spec_serving_batcher@1", max_num_seqs=4, spec_draft_tokens=7
            ),
            "cache": _cache_comp(write_policy="write_through", evict_link="pcie_d2h"),
            "xfer": _xfer_comp(link="pcie_h2d", bytes_per_token=64),
        },
        links=[["gate.admitted", "batcher.arrive"]],
    )
    # Identical base and trial: gate/cache were NOT mutated, yet both traps remain visible
    res = audit_extrapolation_drift(doc, doc)
    codes = [w["code"] for w in res["consistency_warnings"]]
    assert codes == ["state_pool_caps_concurrency", "disjoint_pcie_links"]


def test_ledger_record_baseline_consistency_warnings_default_and_explicit():
    hr = analyze_critical_path_headroom([], sim_end_ns=100)
    objs = [ObjectiveSpec("wall_ms", "lower", "ms", "step")]

    l_default = WhatIfLedger("default_warns", objectives=objs)
    rec0 = l_default.record_baseline(metrics={"wall_ms": 1.0}, headroom=hr)
    assert rec0.drift_audit is not None
    assert rec0.drift_audit["consistency_warnings"] == []

    sample = [{"code": "state_pool_caps_concurrency", "severity": "high", "message": "capped"}]
    l_explicit = WhatIfLedger("explicit_warns", objectives=objs)
    rec1 = l_explicit.record_baseline(
        metrics={"wall_ms": 1.0},
        headroom=hr,
        consistency_warnings=[*sample, *sample],
    )
    assert rec1.drift_audit is not None
    assert rec1.drift_audit["consistency_warnings"] == sample


def _build_gated_sandbox_model(cfg: dict):
    w = Workspace()
    dev = w.add("gpu0", device(GPU(compute=1_000, memory=1_000)))
    kv = w.pool("kv", "page", 64)
    l2 = w.pool("l2", "page", 64)
    state_pool = w.pool("state_pool", "slot", cfg["state_slots"])
    pcie_h2d = w.flow("pcie_h2d", "B/ns", 32)
    pcie_d2h = w.flow("pcie_d2h", "B/ns", 32)

    src = w.add("src", request_source(), scope="client")
    gate = w.add(
        "gate",
        state_pool_gate(state_pool, slots_per_req=cfg["slots_per_req"], allow_prefix_cache=True),
        scope="gpu0",
    )
    batcher = w.add(
        "batcher",
        cached_serving_batcher(
            kv,
            max_num_batched_tokens=64,
            max_num_seqs=cfg["max_num_seqs"],
            page_size=4,
            spec_draft_tokens=cfg["spec_draft_tokens"],
            spec_accept_weights=([0, 1] if cfg["spec_draft_tokens"] == 1 else ()),
        ),
        scope="gpu0",
    )
    cache = w.add(
        "cache",
        radix_prefix_cache(
            kv,
            l2,
            pcie_h2d,
            evict_link=(pcie_h2d if cfg["shared_pcie"] else pcie_d2h),
            write_policy="write_through",
        ),
        scope="gpu0",
    )
    xfer = w.add(
        "xfer",
        batch_transfer_op(pcie_h2d, fixed_bytes=cfg["xfer_bytes"], stage="h2d"),
        scope="gpu0",
    )
    op = w.add(
        "op",
        attention_op(
            dev.compute(),
            dev.memory(),
            flops_per_token=100,
            attention_flops_per_kv_token=0,
            weight_bytes=1_000,
            kv_bytes_per_token=10,
        ),
        scope="gpu0",
    )

    w.connect(src["send"], gate["arrive"])
    w.connect(gate["admitted"], batcher["arrive"])
    w.connect(batcher["completed"], src["done"])
    w.connect(batcher["completed"], gate["release"])
    w.connect(batcher["cache_req"], cache["request"])
    w.connect(cache["result"], batcher["cache_res"])
    w.connect(batcher["dispatch"], xfer["work"])
    w.connect(xfer["next"], op["work"])
    w.connect(op["done"], batcher["step_done"])
    w.send(0, src["arrive"], ["r0", 8, 2, "sys", 16, 0])
    return w.compile()


def test_sandbox_run_baseline_surfaces_invariants_in_consistency_warnings():
    sb = WhatIfSandbox(
        study_id="inv_sandbox",
        build_fn=_build_gated_sandbox_model,
        base_config={
            "state_slots": 11,
            "slots_per_req": 5,
            "max_num_seqs": 4,
            "spec_draft_tokens": 0,
            "shared_pcie": False,
            "xfer_bytes": 1024,
        },
        extract_metrics=lambda art, cfg: {"wall_ms": float(art["result"].now) / 1e6},
        objectives=[ObjectiveSpec("wall_ms", "lower", "ms", "end_to_end")],
    )
    base_rec = sb.run_baseline()
    codes = [w["code"] for w in base_rec["drift_audit"]["consistency_warnings"]]
    assert "state_pool_caps_concurrency" in codes
    assert "disjoint_pcie_links" in codes

    # Fix both traps in a trial and verify warnings clear
    t1 = sb.try_changes("fixed", changes={"state_slots": 20, "shared_pcie": True})
    assert t1["drift_audit"]["consistency_warnings"] == []
