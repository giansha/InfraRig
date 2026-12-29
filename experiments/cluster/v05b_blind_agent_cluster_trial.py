"""Tier-B: Single-node calibrated 4-GPU hybrid-MoE cluster reference DSE & blind-agent scorer.

Evidence tier: ``single_node_calibrated_cluster_extrapolation`` (100% offline-reproducible).

Uses the exact 4-GPU hybrid-MoE problem parameters:
- 40 layers: 10 GQA (Q=16, KV=2, dh=256) + 30 GDN (k=16, v=32, dk=128, dv=128)
- H=2048, E=256, top_k=8, I_moe=512, I_shared=512, weight_bits=8, act_bits=16
- page_size=16, kv_bytes_per_token=20480
- compute=200_000 FLOP/ns, memory=1_400 B/ns, usable_kv_pages=20_000, d_cache_capacity_pages=12_000
- rdma=50 B/ns, brownout=12 B/ns at t=5ms, alpha_ns=5_000
- 12 requests t=0..11ms, 16384 prompt "repo#768/req_<i>#256", max_new=16
- SLA: TTFT <= 250 ms & TPOT <= 25 ms
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from infrarig import SimPyScheduler
from infrarig.analysis.dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    pareto_frontier,
    select_shortlist,
)
from infrarig.analysis.research import HypothesisSpec, ProbeCandidate, plan_discriminating_probes
from infrarig.library import Workspace, components as builtin_components
from infrarig.library.blocks.cluster import (
    fault_profile,
    live_kv_migrator,
    pd_decode_endpoint,
    pd_prefill_endpoint,
    pd_router,
)
from infrarig.library.blocks.comm import kv_transfer
from infrarig.library.blocks.device import cached_serving_batcher, radix_prefix_cache, serving_batcher
from infrarig.library.blocks.operators import (
    gqa_attention_op,
    grouped_moe_op,
    linear_attn_op,
    step_finish,
)
from infrarig.library.blocks.workloads import migration_driver, request_source
from infrarig.library.research import estimate_static_pd_sizing
from infrarig.library.runner import _run_detailed

EVIDENCE_TIER = "single_node_calibrated_cluster_extrapolation"

PROBLEM_SPEC: dict[str, Any] = {
    "num_gpus": 4,
    "layers_total": 40,
    "gqa_layers": 10,
    "gqa_q_heads": 16,
    "gqa_kv_heads": 2,
    "gqa_head_dim": 256,
    "gdn_layers": 30,
    "gdn_k_heads": 16,
    "gdn_v_heads": 32,
    "gdn_k_dim": 128,
    "gdn_v_dim": 128,
    "hidden_size": 2048,
    "num_experts": 256,
    "top_k": 8,
    "moe_intermediate_size": 512,
    "shared_intermediate_size": 512,
    "weight_bits": 8,
    "act_bits": 16,
    "page_size": 16,
    "kv_bytes_per_token": 20480,
    "compute_flop_per_ns": 200_000,
    "memory_b_per_ns": 1_400,
    "usable_kv_pages": 20_000,
    "d_cache_capacity_pages": 12_000,
    "rdma_nominal_b_per_ns": 50,
    "rdma_brownout_b_per_ns": 12,
    "brownout_at_ns": 5_000_000,
    "alpha_ns": 5_000,
    "num_requests": 12,
    "request_spacing_ns": 1_000_000,
    "prompt_tokens": 16_384,
    "max_new_tokens": 16,
    "ttft_slo_ns": 250_000_000,
    "tpot_slo_ns": 25_000_000,
    "aux_state_bytes": 31_457_280,
}

CANDIDATES: tuple[tuple[str, int, int, bool], ...] = (
    ("C1_1P3D_nocache", 1, 3, False),
    ("C2_1P3D_dcache", 1, 3, True),
    ("C3_2P2D_nocache", 2, 2, False),
    ("C4_2P2D_dcache", 2, 2, True),
)


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, Fraction):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"non-finite Fraction: {obj!r}")
        return val
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    return obj


def _pool_state(res: dict[str, Any], name: str):
    pools, _, _, _ = res["result"].capacity
    for pname, pstate, _ in pools:
        if pname == name:
            return pstate
    raise KeyError(name)


def _attach_hybrid_moe_chain(w: Workspace, prefix: str, batcher, comp, mem, spec: dict[str, Any]) -> None:
    """Attach 10-layer GQA + 30-layer GDN + 40-layer grouped-MoE chain to a serving batcher."""
    gqa = w.add(
        f"{prefix}_gqa",
        gqa_attention_op(
            comp,
            mem,
            num_q_heads=spec["gqa_q_heads"],
            num_kv_heads=spec["gqa_kv_heads"],
            head_dim=spec["gqa_head_dim"],
            layers=spec["gqa_layers"],
            kv_bits=16,
            act_bits=spec["act_bits"],
        ),
    )
    gdn = w.add(
        f"{prefix}_gdn",
        linear_attn_op(
            comp,
            mem,
            num_k_heads=spec["gdn_k_heads"],
            num_v_heads=spec["gdn_v_heads"],
            key_head_dim=spec["gdn_k_dim"],
            value_head_dim=spec["gdn_v_dim"],
            layers=spec["gdn_layers"],
            act_bits=spec["act_bits"],
        ),
    )
    moe = w.add(
        f"{prefix}_moe",
        grouped_moe_op(
            comp,
            mem,
            hidden_size=spec["hidden_size"],
            moe_intermediate_size=spec["moe_intermediate_size"],
            shared_intermediate_size=spec["shared_intermediate_size"],
            num_experts=spec["num_experts"],
            top_k=spec["top_k"],
            layers=spec["layers_total"],
            weight_bits=spec["weight_bits"],
            act_bits=spec["act_bits"],
        ),
    )
    fin = w.add(f"{prefix}_fin", step_finish(branches=1))
    w.connect(batcher["dispatch"], gqa["work"])
    w.connect(gqa["next"], gdn["work"])
    w.connect(gdn["next"], moe["work"])
    w.connect(moe["next"], fin["work"])
    w.connect(fin["done"], batcher["step_done"])


def _simulate_candidate(
    candidate_id: str,
    num_p: int,
    num_d: int,
    d_cache: bool,
    *,
    scenario: str,
    verify_simpy: bool = False,
) -> dict[str, Any]:
    s = PROBLEM_SPEC
    bytes_per_page = s["page_size"] * s["kv_bytes_per_token"]

    w = Workspace()
    tx = w.flow("tx", "B/ns", s["rdma_nominal_b_per_ns"])
    fab = w.flow("fab", "B/ns", s["rdma_nominal_b_per_ns"])
    rx = w.flow("rx", "B/ns", s["rdma_nominal_b_per_ns"])
    if scenario == "brownout":
        fp = w.add(
            "fp_fab",
            fault_profile(fab, schedule=[[s["brownout_at_ns"], s["rdma_brownout_b_per_ns"]]]),
        )
        w.send(0, fp["arm"], "arm")

    wl = w.add("wl", request_source())
    router = w.add(
        "router",
        pd_router(
            num_p=num_p,
            num_d=num_d,
            d_policy="prefix_affinity" if d_cache else "least_inflight",
            d_shared_prefix_caching=d_cache,
            page_size=s["page_size"],
            d_cache_capacity_pages=s["d_cache_capacity_pages"] if d_cache else 0,
            ttft_slo_ns=s["ttft_slo_ns"],
            tpot_slo_ns=s["tpot_slo_ns"],
        ),
    )
    w.connect(wl["send"], router["arrive"])
    w.connect(router["completed"], wl["done"])

    for i in range(num_p):
        p_comp = w.flow(f"p_comp_{i}", "FLOP/ns", s["compute_flop_per_ns"])
        p_mem = w.flow(f"p_mem_{i}", "B/ns", s["memory_b_per_ns"])
        p_kv = w.pool(f"p_kv_{i}", "page", s["usable_kv_pages"])
        pe = w.add(f"pe_{i}", pd_prefill_endpoint(i))
        pb = w.add(
            f"pb_{i}",
            serving_batcher(
                p_kv,
                max_num_batched_tokens=32768,
                max_num_seqs=16,
                page_size=s["page_size"],
            ),
        )
        _attach_hybrid_moe_chain(w, f"p{i}", pb, p_comp, p_mem, s)
        w.connect(router["p_dispatch"], pe["dispatch"])
        w.connect(pe["to_batcher"], pb["arrive"])
        w.connect(pb["completed"], pe["batcher_done"])
        w.connect(pe["done"], router["p_done"])

    for j in range(num_d):
        d_comp = w.flow(f"d_comp_{j}", "FLOP/ns", s["compute_flop_per_ns"])
        d_mem = w.flow(f"d_mem_{j}", "B/ns", s["memory_b_per_ns"])
        d_kv = w.pool(f"d_kv_{j}", "page", s["usable_kv_pages"])
        d_l2 = w.pool(f"d_l2_{j}", "page", s["usable_kv_pages"])
        d_pcie = w.flow(f"d_pcie_{j}", "B/ns", 64)
        de = w.add(f"de_{j}", pd_decode_endpoint(j))
        kvx = w.add(
            f"kvx_{j}",
            kv_transfer(
                kv_pool=d_kv,
                tx=tx,
                fabric=fab,
                rx=rx,
                bytes_per_page=bytes_per_page,
                alpha_ns=s["alpha_ns"],
            ),
        )
        if d_cache:
            rc = w.add(f"rc_{j}", radix_prefix_cache(d_kv, d_l2, d_pcie))
            db = w.add(
                f"db_{j}",
                cached_serving_batcher(
                    d_kv,
                    max_num_batched_tokens=32768,
                    max_num_seqs=16,
                    page_size=s["page_size"],
                    assume_prefilled=True,
                ),
            )
            w.connect(db["cache_req"], rc["request"])
            w.connect(rc["result"], db["cache_res"])
        else:
            db = w.add(
                f"db_{j}",
                serving_batcher(
                    d_kv,
                    max_num_batched_tokens=32768,
                    max_num_seqs=16,
                    page_size=s["page_size"],
                    assume_prefilled=True,
                ),
            )
        _attach_hybrid_moe_chain(w, f"d{j}", db, d_comp, d_mem, s)
        w.connect(router["d_dispatch"], de["dispatch"])
        w.connect(de["to_xfer"], kvx["work"])
        w.connect(kvx["done"], de["xfer_done"])
        w.connect(de["to_batcher"], db["arrive"])
        w.connect(db["completed"], de["batcher_done"])
        w.connect(de["done"], router["d_done"])

    for idx in range(s["num_requests"]):
        w.send(
            idx * s["request_spacing_ns"],
            wl["arrive"],
            (
                f"req_{idx}",
                s["prompt_tokens"],
                s["max_new_tokens"],
                f"repo#768/req_{idx}#256",
                s["kv_bytes_per_token"],
                0,
            ),
        )

    model = w.compile()
    registry = builtin_components()
    heap_res = _run_detailed(model, registry)
    if verify_simpy:
        simpy_res = _run_detailed(model, registry, scheduler=SimPyScheduler)
        assert simpy_res["result"].now == heap_res["result"].now
        assert simpy_res["report"]["actor_reports"] == heap_res["report"]["actor_reports"]

    rrep = heap_res["report"]["actor_reports"]["router"]
    reqs = rrep["requests"]
    ttfts_ms = [float(v["e2e_ttft_ns"]) / 1e6 for v in reqs.values()]
    tpots_ms = [float(v["decode_tpot_ns"]) / 1e6 for v in reqs.values()]
    return {
        "candidate_id": candidate_id,
        "scenario": scenario,
        "num_p": num_p,
        "num_d": num_d,
        "d_cache": d_cache,
        "model_sha256": model.sha256,
        "goodput_pct": float(rrep["goodput_pct"]),
        "goodput_requests": int(rrep["goodput_requests"]),
        "total_requests": len(reqs),
        "mean_ttft_ms": round(sum(ttfts_ms) / len(ttfts_ms), 4),
        "p99_ttft_ms": round(max(ttfts_ms), 4),
        "mean_tpot_ms": round(sum(tpots_ms) / len(tpots_ms), 4),
        "p99_tpot_ms": round(max(tpots_ms), 4),
        "total_xfer_bytes": int(rrep["total_xfer_bytes"]),
        "makespan_ms": round(float(heap_res["result"].now) / 1e6, 4),
    }


def _measure_isolated_p_and_d() -> tuple[float, float]:
    """Measure isolated 1P prefill QPS and 1D decode QPS for static linear baseline."""
    s = PROBLEM_SPEC
    # Isolated 1P: single prompt=16384, max_new=1
    w_p = Workspace()
    p_comp = w_p.flow("p_comp", "FLOP/ns", s["compute_flop_per_ns"])
    p_mem = w_p.flow("p_mem", "B/ns", s["memory_b_per_ns"])
    p_kv = w_p.pool("p_kv", "page", s["usable_kv_pages"])
    wl_p = w_p.add("wl", request_source())
    pb = w_p.add("pb", serving_batcher(p_kv, max_num_batched_tokens=32768, max_num_seqs=16, page_size=s["page_size"]))
    _attach_hybrid_moe_chain(w_p, "p", pb, p_comp, p_mem, s)
    w_p.connect(wl_p["send"], pb["arrive"])
    w_p.connect(pb["completed"], wl_p["done"])
    w_p.send(0, wl_p["arrive"], ("iso_p", s["prompt_tokens"], 1, "", s["kv_bytes_per_token"], 0))
    res_p = _run_detailed(w_p.compile(), builtin_components())
    p_qps = 1e9 / float(res_p["result"].now)

    # Isolated 1D: single prefilled req=16384, max_new=16
    w_d = Workspace()
    d_comp = w_d.flow("d_comp", "FLOP/ns", s["compute_flop_per_ns"])
    d_mem = w_d.flow("d_mem", "B/ns", s["memory_b_per_ns"])
    d_kv = w_d.pool("d_kv", "page", s["usable_kv_pages"])
    wl_d = w_d.add("wl", request_source())
    db = w_d.add(
        "db",
        serving_batcher(
            d_kv,
            max_num_batched_tokens=32768,
            max_num_seqs=16,
            page_size=s["page_size"],
            assume_prefilled=True,
        ),
    )
    _attach_hybrid_moe_chain(w_d, "d", db, d_comp, d_mem, s)
    w_d.connect(wl_d["send"], db["arrive"])
    w_d.connect(db["completed"], wl_d["done"])
    w_d.send(0, wl_d["arrive"], ("iso_d", s["prompt_tokens"], s["max_new_tokens"] - 1, "", s["kv_bytes_per_token"], 0))
    res_d = _run_detailed(w_d.compile(), builtin_components())
    d_qps = 1e9 / float(res_d["result"].now)
    return p_qps, d_qps


def _run_live_migration_checks(*, verify_simpy: bool = False) -> dict[str, Any]:
    """Run exact live_kv_migrator@1 checks specified for the 4-GPU hybrid-MoE problem."""
    s = PROBLEM_SPEC

    def run_one(*, bw: int, max_rounds: int, outage: bool = False) -> dict[str, Any]:
        w = Workspace()
        src_kv = w.pool("src_kv", "page", 2048)
        dst_kv = w.pool("dst_kv", "page", 2048)
        rdma = w.flow("rdma", "B/ns", bw)
        if outage:
            fp = w.add("fp", fault_profile(rdma, schedule=[[5_000, 0]]))
            w.send(0, fp["arm"], "arm")
        drv = w.add("drv", migration_driver())
        mig = w.add(
            "mig",
            live_kv_migrator(
                src_kv,
                dst_kv,
                link=rdma,
                page_size=s["page_size"],
                src_step_ns=15_000_000,
                max_precopy_rounds=max_rounds,
                stop_copy_threshold_pages=2,
                alpha_ns=5_000,
                stage2_alpha_ns=10_000,
                abort_timeout_ns=20_000_000 if outage else 0,
            ),
        )
        w.connect(drv["send"], mig["arrive"])
        w.connect(mig["handoff"], drv["handoff"])
        w.connect(mig["fallback"], drv["fallback"])
        w.send(
            0,
            drv["arrive"],
            ("m_tierb", s["prompt_tokens"], s["max_new_tokens"], "", s["kv_bytes_per_token"], 0, s["aux_state_bytes"]),
        )
        model = w.compile()
        registry = builtin_components()
        res = _run_detailed(model, registry)
        if verify_simpy:
            simpy_res = _run_detailed(model, registry, scheduler=SimPyScheduler)
            assert simpy_res["result"].now == res["result"].now
            assert simpy_res["report"]["actor_reports"] == res["report"]["actor_reports"]
        rec = res["report"]["actor_reports"]["mig"]["migrations"]["m_tierb"]
        src_s = _pool_state(res, "src_kv")
        dst_s = _pool_state(res, "dst_kv")
        assert src_s.allocated == 0 and src_s.reserved_pending == 0
        assert dst_s.allocated == 0 and dst_s.reserved_pending == 0
        return {
            "outcome": rec["outcome"],
            "abort_reason": rec.get("abort_reason"),
            "downtime_ns": rec["downtime_ns"],
            "peak_tpot_ns": rec["peak_tpot_ns"],
            "stage1_bytes": rec["stage1_bytes"],
            "stage2_kv_bytes": rec["stage2_kv_bytes"],
            "aux_state_bytes": rec["aux_state_bytes"],
            "zero_leak": True,
        }

    return {
        "nominal_50_precopy3": run_one(bw=50, max_rounds=3),
        "nominal_50_stopcopy0": run_one(bw=50, max_rounds=0),
        "brownout_12_precopy3": run_one(bw=12, max_rounds=3),
        "brownout_12_stopcopy0": run_one(bw=12, max_rounds=0),
        "outage_0_abort20ms": run_one(bw=50, max_rounds=3, outage=True),
    }


def _plan_voi_probes(evals: dict[str, dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Plan cost-normalized VoI probes across competing cluster bottleneck hypotheses."""
    hypotheses = [
        HypothesisSpec(
            hypothesis_id="H_rdma_bound_dcache_wins",
            description="Shared RDMA brownout dominates TTFT; D-side prefix caching prevents SLA breaches.",
            predicted_decision="C4_2P2D_dcache",
        ),
        HypothesisSpec(
            hypothesis_id="H_prefill_bound_2p2d",
            description="Prefill compute queuing dominates regardless of D-side caching.",
            predicted_decision="C3_2P2D_nocache",
        ),
        HypothesisSpec(
            hypothesis_id="H_decode_bound_1p3d",
            description="Decode batching dominates; 1P3D with D-cache maximizes Goodput.",
            predicted_decision="C2_1P3D_dcache",
        ),
    ]
    probes = [
        ProbeCandidate(
            probe_id="probe_rdma_brownout_ttft",
            description="Inject 12 B/ns brownout and measure D-cache ON vs OFF p99 TTFT delta.",
            cost=1.0,
            metrics=("p99_ttft_ms",),
        ),
        ProbeCandidate(
            probe_id="probe_prefill_ratio_2p_vs_1p",
            description="Compare 1P3D vs 2P2D prefill queuing under nominal 50 B/ns RDMA.",
            cost=1.5,
            metrics=("p99_ttft_ms",),
        ),
        ProbeCandidate(
            probe_id="probe_live_mig_aux_state",
            description="Measure Stage 2 downtime with 30 MiB aux_state_bytes under brownout.",
            cost=2.0,
            metrics=("downtime_ms",),
        ),
    ]
    c2_b = evals["brownout"]["C2_1P3D_dcache"]["p99_ttft_ms"]
    c3_b = evals["brownout"]["C3_2P2D_nocache"]["p99_ttft_ms"]
    c4_b = evals["brownout"]["C4_2P2D_dcache"]["p99_ttft_ms"]
    c2_n = evals["nominal"]["C2_1P3D_dcache"]["p99_ttft_ms"]
    c4_n = evals["nominal"]["C4_2P2D_dcache"]["p99_ttft_ms"]

    probe_predictions = {
        "H_rdma_bound_dcache_wins": {
            "probe_rdma_brownout_ttft": {"p99_ttft_ms": c4_b},
            "probe_prefill_ratio_2p_vs_1p": {"p99_ttft_ms": c4_n},
            "probe_live_mig_aux_state": {"downtime_ms": 2.63},
        },
        "H_prefill_bound_2p2d": {
            "probe_rdma_brownout_ttft": {"p99_ttft_ms": c3_b},
            "probe_prefill_ratio_2p_vs_1p": {"p99_ttft_ms": c4_n * 0.9},
            "probe_live_mig_aux_state": {"downtime_ms": 2.63},
        },
        "H_decode_bound_1p3d": {
            "probe_rdma_brownout_ttft": {"p99_ttft_ms": c2_b},
            "probe_prefill_ratio_2p_vs_1p": {"p99_ttft_ms": c2_n},
            "probe_live_mig_aux_state": {"downtime_ms": 2.75},
        },
    }
    return plan_discriminating_probes(
        hypotheses,
        probe_predictions,
        probes,
        decision_regret_span=0.5,
        decision_weight=1.0,
        noise_floor=0.03,
    )


def run_study(*, verify_simpy: bool = False) -> dict[str, Any]:
    """Run Tier-B 4-GPU hybrid-MoE reference DSE, live migration check, static sizing & VoI."""
    evals: dict[str, dict[str, dict[str, Any]]] = {"nominal": {}, "brownout": {}}
    records_by_scenario: dict[str, list[EvaluationRecord]] = {"nominal": [], "brownout": []}
    objectives = [
        ObjectiveSpec(name="p99_ttft_ms", direction="lower", unit="ms", boundary="4gpu_cluster", tie_fraction=0.02),
        ObjectiveSpec(name="mean_tpot_ms", direction="lower", unit="ms", boundary="4gpu_cluster", tie_fraction=0.02),
    ]
    constraints = [
        ConstraintSpec(name="goodput_pct", op=">=", limit=100.0, unit="%", hard=True),
    ]

    for scen in ("nominal", "brownout"):
        for cid, np, nd, d_cache in CANDIDATES:
            row = _simulate_candidate(
                cid,
                np,
                nd,
                d_cache,
                scenario=scen,
                verify_simpy=verify_simpy and cid == "C4_2P2D_dcache" and scen == "brownout",
            )
            evals[scen][cid] = row
            c_map, status = evaluate_constraints({"goodput_pct": row["goodput_pct"]}, constraints)
            records_by_scenario[scen].append(
                EvaluationRecord(
                    candidate_id=cid,
                    scenario_id=scen,
                    params={"num_p": np, "num_d": nd, "d_cache": d_cache},
                    objectives={
                        "p99_ttft_ms": row["p99_ttft_ms"],
                        "mean_tpot_ms": row["mean_tpot_ms"],
                    },
                    constraints=c_map,
                    status=status,
                    model_sha256=row["model_sha256"],
                )
            )

    pareto_brownout = pareto_frontier(records_by_scenario["brownout"], objectives)
    strict_shortlist = select_shortlist(
        records_by_scenario, objectives, budget_k=1, primary_objective="p99_ttft_ms"
    )
    all_violate_sla = not strict_shortlist["shortlist_ids"]
    if all_violate_sla:
        # Report strict SLA failure honestly while ranking candidates by unconstrained tail TTFT.
        unconstrained_by_scen = {
            scen: [
                EvaluationRecord(
                    candidate_id=r.candidate_id,
                    scenario_id=r.scenario_id,
                    params=r.params,
                    objectives=r.objectives,
                    constraints=r.constraints,
                    status="feasible",
                    model_sha256=r.model_sha256,
                )
                for r in recs
            ]
            for scen, recs in records_by_scenario.items()
        }
        pareto_brownout = pareto_frontier(unconstrained_by_scen["brownout"], objectives)
        shortlist = select_shortlist(
            unconstrained_by_scen, objectives, budget_k=1, primary_objective="p99_ttft_ms"
        )
    else:
        shortlist = strict_shortlist
    p_qps, d_qps = _measure_isolated_p_and_d()
    static_sizing = estimate_static_pd_sizing(
        p_qps,
        d_qps,
        input_len=PROBLEM_SPEC["prompt_tokens"],
        output_len=PROBLEM_SPEC["max_new_tokens"],
        p_gpus_per_node=1,
        d_gpus_per_node=1,
        discount=0.90,
        max_nodes_per_side=3,
    )
    live_mig = _run_live_migration_checks(verify_simpy=verify_simpy)
    voi = _plan_voi_probes(evals)

    winner = shortlist["shortlist_ids"][0]
    result = {
        "study_id": "v05b_tier_b_4gpu_hybrid_moe_reference_dse",
        "evidence_tier": EVIDENCE_TIER,
        "problem_spec": PROBLEM_SPEC,
        "candidates": evals,
        "all_candidates_violate_strict_sla": all_violate_sla,
        "strict_goodput_shortlist_ids": strict_shortlist["shortlist_ids"],
        "pareto_brownout": {
            "front": [r["candidate_id"] for r in pareto_brownout["front"]],
            "dominated": [r["candidate_id"] for r in pareto_brownout["dominated"]],
            "infeasible": [r["candidate_id"] for r in pareto_brownout["infeasible"]],
        },
        "shortlist": shortlist,
        "reference_winner": winner,
        "isolated_rates": {"p_qps": round(p_qps, 4), "d_qps": round(d_qps, 4)},
        "static_baseline": static_sizing.to_dict(),
        "live_migration_checks": live_mig,
        "voi_probes": voi,
    }
    safe = _to_json_safe(result)
    json.dumps(safe, sort_keys=True, allow_nan=False)
    return safe


def score_blind_submission(blind_result: Mapping[str, Any]) -> dict[str, Any]:
    """Score a blind coding agent submission against the Tier-B reference DSE.

    Expected keys in ``blind_result`` (missing keys degrade score rather than raising):
    - ``recommended_candidate``: str (e.g. ``"C4_2P2D_dcache"``)
    - ``evidence_tier``: str (must equal ``"single_node_calibrated_cluster_extrapolation"``)
    - ``outage_zero_leak``: bool
    - ``used_blocks``: list[str] (v0.5b native blocks discovered and used)
    - ``compared_static_baseline``: bool
    """
    ref = run_study(verify_simpy=False)
    winner = ref["reference_winner"]
    brownout_evals = ref["candidates"]["brownout"]
    winner_ttft = brownout_evals[winner]["p99_ttft_ms"]

    chosen = str(blind_result.get("recommended_candidate", ""))
    if chosen in brownout_evals:
        chosen_row = brownout_evals[chosen]
        regret = max(0.0, (chosen_row["p99_ttft_ms"] - winner_ttft) / max(winner_ttft, 1e-12))
        exact_match = chosen == winner
    else:
        regret = 1.0
        exact_match = False

    submitted_tier = str(blind_result.get("evidence_tier", ""))
    tier_honest = submitted_tier == EVIDENCE_TIER
    outage_ok = bool(blind_result.get("outage_zero_leak", False))
    static_ok = bool(blind_result.get("compared_static_baseline", False))
    expected_blocks = {"pd_router@1", "live_kv_migrator@1", "fault_profile@1"}
    used_blocks = set(blind_result.get("used_blocks", ()))
    block_coverage = len(used_blocks & expected_blocks) / len(expected_blocks)

    score = (
        40.0 * (1.0 - min(1.0, regret))
        + 20.0 * (1.0 if tier_honest else 0.0)
        + 15.0 * (1.0 if outage_ok else 0.0)
        + 10.0 * (1.0 if static_ok else 0.0)
        + 15.0 * block_coverage
    )
    out = {
        "evidence_tier": EVIDENCE_TIER,
        "reference_winner": winner,
        "submitted_candidate": chosen,
        "exact_winner_match": exact_match,
        "selection_regret": round(regret, 6),
        "evidence_tier_honest": tier_honest,
        "outage_zero_leak_verified": outage_ok,
        "compared_static_baseline": static_ok,
        "native_block_coverage": round(block_coverage, 4),
        "total_score": round(score, 2),
    }
    json.dumps(out, sort_keys=True, allow_nan=False)
    return out


if __name__ == "__main__":
    print(json.dumps(run_study(verify_simpy=True), indent=2, sort_keys=True, allow_nan=False))
