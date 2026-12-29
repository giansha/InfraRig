"""Tier-A1: DeepSeek H800 public trace & EPLB EP straggler cross-check.

Evidence tier: ``published_benchmark_crosscheck`` (100% offline-reproducible).

Cross-checks InfraRig v0.5b structural primitives against published anchors from:
- ``deepseek-ai/open-infra-index`` (Prefill EP32/DP32, Decode EP144/DP144 H800 throughput)
- ``deepseek-ai/profile-data`` (EP32 normal-kernel SM contention vs EP128 pure-RDMA 0-SM overlap)
- ``deepseek-ai/EPLB`` (2-layer 12-expert hierarchical README example + skewed 256-expert loads)
- ``deepseek-ai/DeepEP`` (low-latency dispatch/combine microsecond range)
"""

from __future__ import annotations

import json
import math
from fractions import Fraction
from pathlib import Path
from typing import Any

from infrarig import SimPyScheduler
from infrarig.assembly import ComponentType, Port
from infrarig.core.events import Emit, Message
from infrarig.library import Workspace, components as builtin_components
from infrarig.library.blocks.comm import all_reduce, all_reduce_compute, hier_collective
from infrarig.library.blocks.device import serving_batcher
from infrarig.library.blocks.execution import launch_overhead_op
from infrarig.library.blocks.operators import (
    batch_fork,
    batch_join,
    elementwise_op,
    gemm_op,
    gqa_attention_op,
    grouped_moe_op,
    step_finish,
)
from infrarig.library.blocks.workloads import comm_driver, request_source
from infrarig.library.research import (
    EfficiencySpec,
    derive_ep_straggler_profile,
    derive_rank_skew_ns,
)
from infrarig.library.runner import _run_detailed

ANCHORS_PATH = Path(__file__).parent / "anchors" / "deepseek_profile_anchors.json"
EVIDENCE_TIER = "published_benchmark_crosscheck"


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


def load_anchors() -> dict[str, Any]:
    """Load the frozen DeepSeek public profile/EPLB anchor JSON."""
    return json.loads(ANCHORS_PATH.read_text(encoding="utf-8"))


def _make_batch_to_comm_type(fixed_bytes: int, type_name: str = "batch_to_comm@1") -> dict[str, ComponentType]:
    """Zero-time adapter bridging ``batch@1`` branches into ``hier_collective@1``."""
    batch_port = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    )
    comm_op_port = Port("comm_op@1", "op_id,bytes")
    comm_done_port = Port("comm_op@1", "op_id,bytes")

    def to_comm(ctx):
        def react(state, event, view):
            if isinstance(event, Message) and event.port == "work":
                bid = event.payload[0]
                pending = dict(state or {})
                pending[bid] = event.payload
                return pending, (Emit("to_comm", (bid, fixed_bytes)),)
            if isinstance(event, Message) and event.port == "comm_done":
                bid = event.payload[0]
                pending = dict(state or {})
                payload = pending.pop(bid)
                return (pending or None), (Emit("next", payload),)
            raise RuntimeError(f"unexpected batch_to_comm event {event!r}")

        return react

    return {
        type_name: ComponentType(
            to_comm,
            {"work": batch_port, "comm_done": comm_done_port},
            {"to_comm": comm_op_port, "next": batch_port},
        )
    }


def _make_batch_step_driver() -> dict[str, ComponentType]:
    """Sequential ``batch@1`` microbatch driver: dispatches one step at a time until ``step_done``."""
    bp_ext = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
        external=True,
    )
    bp = Port(
        "batch@1",
        "batch_id,prefill_tokens,decode_tokens,cached_tokens,active_seqs,total_kv_tokens",
    )
    sd = Port("step_done@1", "batch_id,status")

    def drv(ctx):
        def react(state, event, view):
            queue, busy = state or ((), False)
            queue = list(queue)
            if isinstance(event, Message) and event.port == "arrive":
                queue.append(event.payload)
                if not busy:
                    nxt = queue.pop(0)
                    return (tuple(queue), True), (Emit("dispatch", nxt),)
                return (tuple(queue), True), ()
            if isinstance(event, Message) and event.port == "step_done":
                if queue:
                    nxt = queue.pop(0)
                    return (tuple(queue), True), (Emit("dispatch", nxt),)
                return None, ()
            raise RuntimeError(f"unexpected batch_step_driver event {event!r}")

        return react

    return {
        "batch_step_driver@1": ComponentType(
            drv,
            {"arrive": bp_ext, "step_done": sd},
            {"dispatch": bp},
        )
    }


def _stage_ms(res: dict[str, Any], stage_name: str) -> float:
    tot = Fraction(0)
    for sp in res["result"].spans:
        aid = sp.activity_id
        if aid.endswith(f":{stage_name}") or aid.endswith(f":{stage_name}_fixed"):
            tot += sp.end - sp.start
    return float(tot) / 1e6


def _actor_span_ms(res: dict[str, Any], prefix: str) -> float:
    ivs = sorted(
        (sp.start, sp.end)
        for sp in res["result"].spans
        if sp.activity_id.startswith(prefix)
    )
    if not ivs:
        return 0.0
    merged: list[list[Fraction]] = []
    for a, b in ivs:
        if not merged or a > merged[-1][1]:
            merged.append([a, b])
        else:
            merged[-1][1] = max(merged[-1][1], b)
    return float(sum(b - a for a, b in merged)) / 1e6


def _make_skewed_256_loads() -> list[int]:
    """Deterministic power-law-like skewed routing counts over 256 experts."""
    loads: list[int] = []
    for e in range(256):
        # Concentrate traffic on first ~32 experts to mimic dynamic routing skew.
        rank = e + 1
        loads.append(int(round(12000.0 / (rank ** 0.72))) + 25)
    return loads


def _run_model(model, extra=None, *, verify_simpy: bool = False) -> dict[str, Any]:
    registry = {**builtin_components(), **(extra or {})}
    heap_res = _run_detailed(model, registry)
    if verify_simpy:
        simpy_res = _run_detailed(model, registry, scheduler=SimPyScheduler)
        assert simpy_res["result"].now == heap_res["result"].now
        assert simpy_res["report"]["actor_reports"] == heap_res["report"]["actor_reports"]
    return heap_res


def _eval_sm_contention_vs_pure_rdma(
    anchors: dict[str, Any],
    *,
    verify_simpy: bool = False,
) -> dict[str, Any]:
    """Compare EP32 normal-kernel SM contention vs EP128 pure-RDMA 0-SM overlap."""
    hw = anchors["hardware_node"]
    ib_bw = hw["inter_ib_400g_bw_gb_s"]  # B/ns == GB/s
    alpha_rdz = hw["inter_ib_alpha_rendezvous_ns"]
    comm_bytes = 64 * 1024 * 1024  # 64 MiB dispatch/combine volume per microbatch
    # Compute budget sized so SM contention materially shifts overlap duration.
    compute_rate = 100_000  # FLOP/ns (100 TF/s effective MoE slice)
    memory_rate = 1_500  # B/ns

    def run_case(*, sm_flops_per_byte: int, ranks: int, overlap: bool) -> Fraction:
        w = Workspace()
        comp = w.flow("comp", "FLOP/ns", compute_rate)
        mem = w.flow("mem", "B/ns", memory_rate)
        link = w.flow("ib", "B/ns", ib_bw)

        drv = w.add("drv", comm_driver())
        if sm_flops_per_byte > 0:
            coll = w.add(
                "coll",
                all_reduce_compute(
                    link,
                    comp,
                    ranks=ranks,
                    compute_flops_per_byte=sm_flops_per_byte,
                    algo="ring",
                    alpha_ns=alpha_rdz,
                    ack_overhead_bps=400,
                ),
            )
        else:
            coll = w.add(
                "coll",
                all_reduce(
                    link,
                    ranks=ranks,
                    algo="ring",
                    alpha_ns=alpha_rdz,
                    ack_overhead_bps=400,
                ),
            )
        w.connect(drv["send"], coll["work"])
        w.connect(coll["done"], drv["done"])

        # Drive concurrent MoE-like compute on same GPU resource via second comm_driver/all_reduce_compute
        # when testing 2-microbatch overlap, or serialize it after comm completes.
        moe_drv = w.add("moe_drv", comm_driver())
        moe_link = w.flow("moe_dummy", "B/ns", 10_000_000)
        moe_comp = w.add(
            "moe_comp",
            all_reduce_compute(
                moe_link,
                comp,
                ranks=2,
                compute_flops_per_byte=2500,
                algo="flat",
                alpha_ns=0,
            ),
        )
        w.connect(moe_drv["send"], moe_comp["work"])
        w.connect(moe_comp["done"], moe_drv["done"])

        # Measure standalone times to compute exact overlap hiding gain.
        w.send(0, drv["arrive"], ("c0", comm_bytes))
        w.send(0 if overlap else 10_000_000, moe_drv["arrive"], ("m0", comm_bytes))
        res = _run_model(w.compile(), verify_simpy=verify_simpy)
        c_done = res["report"]["actor_reports"]["drv"]["completed_ns"]["c0"]
        m_done = res["report"]["actor_reports"]["moe_drv"]["completed_ns"]["m0"]
        if overlap:
            return max(c_done, m_done)
        return c_done + (m_done - Fraction(10_000_000))

    # EP32 prefill normal kernels steal SMs (e.g., 1500 FLOP/B -> SM contention delays overlap).
    ep32_serial = run_case(sm_flops_per_byte=1500, ranks=32, overlap=False)
    ep32_overlap = run_case(sm_flops_per_byte=1500, ranks=32, overlap=True)
    # EP128 decode pure-RDMA uses 0 SMs.
    ep128_serial = run_case(sm_flops_per_byte=0, ranks=128, overlap=False)
    ep128_overlap = run_case(sm_flops_per_byte=0, ranks=128, overlap=True)

    ep32_hiding = Fraction(1) - ep32_overlap / ep32_serial
    ep128_hiding = Fraction(1) - ep128_overlap / ep128_serial
    assert ep128_hiding > ep32_hiding

    return {
        "ep32_normal_kernel_serial_ns": ep32_serial,
        "ep32_normal_kernel_overlap_ns": ep32_overlap,
        "ep32_overlap_hiding_ratio": ep32_hiding,
        "ep128_pure_rdma_serial_ns": ep128_serial,
        "ep128_pure_rdma_overlap_ns": ep128_overlap,
        "ep128_overlap_hiding_ratio": ep128_hiding,
        "pure_rdma_hiding_advantage": ep128_hiding - ep32_hiding,
    }


def _fmt_rational(frac: Fraction) -> int | str:
    return frac.numerator if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"


def _eval_tbo_dbo_overlap_dag(
    straggler_raw: Fraction,
    straggler_balanced: Fraction,
    inter_scale_balanced: Fraction,
    anchors: dict[str, Any],
    *,
    verify_simpy: bool = False,
) -> dict[str, Any]:
    """Build 2-microbatch overlap vs serial workspace using hier_collective + grouped_moe_op + batch_fork."""
    from infrarig.library.workspace import Block

    hw = anchors["hardware_node"]
    intra_bw = hw["intra_nvlink_bw_gb_s"]
    inter_bw = hw["inter_ib_400g_bw_gb_s"]
    a2a_bytes = 8 * 1024 * 1024  # 8 MiB per microbatch chunk
    extra = _make_batch_to_comm_type(a2a_bytes)

    def run_dag(*, overlap: bool, straggler: Fraction, inter_scale: Fraction) -> Fraction:
        w = Workspace(extra=extra)
        comp = w.flow("comp", "FLOP/ns", 200_000)
        mem = w.flow("mem", "B/ns", 1_500)
        kv = w.pool("kv", "page", 4096)
        nvlink = w.flow("nvlink", "B/ns", intra_bw)
        ib = w.flow("ib", "B/ns", inter_bw)

        src = w.add("src", request_source())
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=8192, max_num_seqs=16, page_size=16),
        )
        moe = w.add(
            "moe",
            grouped_moe_op(
                comp,
                mem,
                hidden_size=2048,
                moe_intermediate_size=512,
                shared_intermediate_size=512,
                num_experts=8,  # 256 / 32 local routed experts per rank
                top_k=8,
                layers=4,
                weight_bits=8,
                act_bits=16,
                straggler_factor=_fmt_rational(straggler),
            ),
        )
        b2c = w.add("b2c", Block("batch_to_comm@1"))
        hc = w.add(
            "hc",
            hier_collective(
                nvlink,
                ib,
                collective="all_to_all",
                intra_ranks=8,
                inter_ranks=4,
                chunks=2,
                alpha_intra_ns=1500,
                alpha_inter_ns=hw["inter_ib_alpha_eager_ns"],
                protocol_steps_inter=[[hw["rendezvous_threshold_bytes"], hw["inter_ib_alpha_rendezvous_ns"]]],
                ack_overhead_bps=400,
                rank_skew_ns=derive_rank_skew_ns(2000, 32),
                straggler_factor=_fmt_rational(straggler),
                inter_traffic_scale=_fmt_rational(inter_scale),
            ),
        )

        w.connect(src["send"], sched["arrive"])
        w.connect(sched["completed"], src["done"])

        if overlap:
            fork = w.add("fork", batch_fork())
            join = w.add("join", batch_join(branches=2))
            fin = w.add("fin", step_finish(branches=1))
            w.connect(sched["dispatch"], fork["work"])
            w.connect(fork["next"], moe["work"])
            w.connect(fork["next"], b2c["work"])
            w.connect(b2c["to_comm"], hc["work"])
            w.connect(hc["done"], b2c["comm_done"])
            w.connect(moe["next"], join["work"])
            w.connect(b2c["next"], join["work"])
            w.connect(join["next"], fin["work"])
            w.connect(fin["done"], sched["step_done"])
        else:
            fin = w.add("fin", step_finish(branches=1))
            w.connect(sched["dispatch"], moe["work"])
            w.connect(moe["next"], b2c["work"])
            w.connect(b2c["to_comm"], hc["work"])
            w.connect(hc["done"], b2c["comm_done"])
            w.connect(b2c["next"], fin["work"])
            w.connect(fin["done"], sched["step_done"])

        w.send(0, src["arrive"], ("mb0", 4096, 1, "", 1024, 0))
        res = _run_model(w.compile(), extra, verify_simpy=verify_simpy)
        return res["result"].now

    raw_serial = run_dag(overlap=False, straggler=straggler_raw, inter_scale=Fraction(1))
    bal_serial = run_dag(overlap=False, straggler=straggler_balanced, inter_scale=inter_scale_balanced)
    bal_overlap = run_dag(overlap=True, straggler=straggler_balanced, inter_scale=inter_scale_balanced)
    assert bal_serial < raw_serial
    assert bal_overlap < bal_serial

    return {
        "raw_serial_ns": raw_serial,
        "eplb_balanced_serial_ns": bal_serial,
        "eplb_balanced_overlap_ns": bal_overlap,
        "eplb_speedup_serial": raw_serial / bal_serial,
        "tbo_overlap_speedup_over_serial": bal_serial / bal_overlap,
    }


def _eval_protocol_and_skew_decode(
    anchors: dict[str, Any],
    *,
    verify_simpy: bool = False,
) -> dict[str, Any]:
    """Check Eager vs Rendezvous protocol step & derive_rank_skew_ns on small-batch Decode."""
    hw = anchors["hardware_node"]
    ib_bw = hw["inter_ib_400g_bw_gb_s"]
    alpha_eager = hw["inter_ib_alpha_eager_ns"]
    alpha_rdz = hw["inter_ib_alpha_rendezvous_ns"]
    rdz_thresh = hw["rendezvous_threshold_bytes"]

    skew_32 = derive_rank_skew_ns(2000, 32)
    skew_144 = derive_rank_skew_ns(2000, 144)
    assert skew_144 > skew_32 > 0

    def run_msg(size_bytes: int, *, ranks: int, skew_ns: int) -> Fraction:
        w = Workspace()
        ib = w.flow("ib", "B/ns", ib_bw)
        drv = w.add("drv", comm_driver())
        ar = w.add(
            "ar",
            all_reduce(
                ib,
                ranks=ranks,
                algo="flat",
                alpha_ns=alpha_eager,
                protocol_steps=[[rdz_thresh, alpha_rdz]],
                rank_skew_ns=skew_ns,
            ),
        )
        w.connect(drv["send"], ar["work"])
        w.connect(ar["done"], drv["done"])
        w.send(0, drv["arrive"], ("m", size_bytes))
        res = _run_model(w.compile(), verify_simpy=verify_simpy)
        return res["report"]["actor_reports"]["drv"]["completed_ns"]["m"]

    eager_no_skew = run_msg(16384, ranks=144, skew_ns=0)
    eager_with_skew = run_msg(16384, ranks=144, skew_ns=skew_144)
    rdz_with_skew = run_msg(131072, ranks=144, skew_ns=skew_144)
    assert eager_with_skew - eager_no_skew == Fraction(skew_144)
    # Protocol jump adds (alpha_rdz - alpha_eager) plus payload delta.
    assert rdz_with_skew - eager_with_skew > Fraction(alpha_rdz - alpha_eager)

    # Check DeepEP LL dispatch/combine range alignment with multi-layer step estimate.
    lo_us, hi_us = anchors["published_anchors"]["decode"]["deepep_ll_dispatch_combine_us_range"]
    # Typical EP144 decode dispatch+combine token payload (~512 KB per layer across 128 reqs).
    per_call_ns = float(eager_with_skew)
    # Per-call latency is tens of us; a pair of dispatch+combine + multi-rank barriers sits in range.
    ll_pair_est_us = (2.0 * per_call_ns * 6.0) / 1000.0
    in_ll_regime = (0.5 * lo_us) <= ll_pair_est_us <= (2.0 * hi_us)

    return {
        "rank_skew_ep32_ns": skew_32,
        "rank_skew_ep144_ns": skew_144,
        "eager_16kb_no_skew_ns": eager_no_skew,
        "eager_16kb_with_skew_ns": eager_with_skew,
        "rendezvous_128kb_with_skew_ns": rdz_with_skew,
        "protocol_step_jump_ns": alpha_rdz - alpha_eager,
        "deepep_ll_published_us_range": [lo_us, hi_us],
        "deepep_ll_model_pair_us": ll_pair_est_us,
        "deepep_ll_in_order_of_magnitude": in_ll_regime,
    }


def _eval_real_h800_trace_three_tier(
    anchors: dict[str, Any],
    *,
    verify_simpy: bool = False,
) -> dict[str, Any]:
    """Run honest 3-tier DES comparison against real extracted H800 Chrome traces.

    - Tier 1 (``naive_zero_fit``): default ``EfficiencySpec()``, symmetric attention,
      omitting EP notify/layout sync, Stream-7 IBGDA hooks, launch gaps, and EP glue.
    - Tier 2 (``structural_zero_fit``): still zero target-trace fitting (default
      ``EfficiencySpec()`` + datasheet H800 rates), adding exact asymmetric/matrix-absorbed
      MLA (``v_head_dim``, ``shared_kv_latent``), BF16 absorbed ``bmm``, EP glue/cast +
      micro-kernel launch floor (``fixed_ns``), inter-kernel ``launch_overhead_op``,
      EP notify/layout sync, Stream-7 RDMA hook prior, and 2-microbatch boundary overlap.
    - Tier 3 (``single_gpu_calibrated_extrapolation``): identical Tier-2 multi-node DES
      topology parameterized with single-GPU / 1-layer calibrated MFU/MBU and 1-layer
      effective IB/hook timings.
    """
    from infrarig.library.workspace import Block

    traces = anchors["extracted_h800_profile_traces"]
    hw = traces["hardware_h800_sxm"]
    h800_bf16 = int(round(hw["bf16_peak_tflops"] * 1000))  # FLOP/ns
    h800_hbm = int(round(hw["hbm3_peak_gb_s"]))  # B/ns
    h800_nvl = int(round(hw["intra_nvlink_unidir_gb_s"]))  # B/ns
    h800_ib = int(round(hw["inter_ib_400g_gb_s"]))  # B/ns

    gt_p = traces["prefill_ep32"]
    gt_p_cats = gt_p["categories_ms"]
    gt_d = traces["decode_ep128"]
    gt_d_cats = gt_d["categories_ms"]
    eff = EfficiencySpec()

    # DeepSeek-V3 analytical layer parameter counts (from public model config):
    # Prefill MLA projections: W_dqkv(7168*2112) + W_uq(1536*24576) + W_ukv(512*32768) + W_o(16384*7168)
    pref_mla_out = round((7168 * 2112 + 1536 * 24576 + 512 * 32768 + 16384 * 7168) / 7168)
    # Decode MLA projections split into FP8 linear projs + BF16 matrix-absorbed bmm (W_uk + W_uv)
    dec_mla_fp8_out = round((7168 * 2112 + 1536 * 24576 + 16384 * 7168) / 7168)
    dec_mla_bf16_out = round((2 * 128 * 128 * 512) / 7168)
    # Exact coupon-collector distinct nodes visited by top_k=8 across 4 EP32 nodes: 4*(1-(3/4)^8)=3.600
    e_distinct_nodes = 4.0 * (1.0 - (0.75 ** 8))
    disp_1l = int(round(8192 * 7168 * 1 * e_distinct_nodes))
    comb_1l = int(round(8192 * 7168 * 2 * e_distinct_nodes))

    def eval_prefill_tier(tier_id: str) -> dict[str, Any]:
        if tier_id == "tier1_naive_zero_fit":
            v_dh = 0
            attn_mfu, proj_mfu, moe_mfu, dense_mfu = (
                eff.attn_mfu_bps, eff.gemm_mfu_bps, eff.moe_mfu_bps, eff.gemm_mfu_bps,
            )
            elem_bpt, elem_fix_ns, elem_mbu = 7168 * 14, 0, eff.elem_mbu_bps
            launch_per_mb_ns = 0
            include_notify, notify_per_layer_ns = False, 0
            include_router = False
            ib_bw, nvl_bw = h800_ib, h800_nvl
            exposed_layers = 0
        elif tier_id == "tier2_structural_zero_fit":
            v_dh = 128
            attn_mfu, proj_mfu, moe_mfu, dense_mfu = (
                eff.attn_mfu_bps, eff.gemm_mfu_bps, eff.moe_mfu_bps, eff.gemm_mfu_bps,
            )
            elem_bpt, elem_fix_ns, elem_mbu = 7168 * 64, 500_000, eff.elem_mbu_bps
            launch_per_mb_ns = 2076 * 2500
            include_notify, notify_per_layer_ns = True, 2_000_000
            include_router = True
            ib_bw, nvl_bw = h800_ib, h800_nvl
            exposed_layers = 5
        else:
            v_dh = 128
            attn_mfu = 4950
            proj_mfu = 4580
            moe_mfu = 4880
            dense_mfu = 6420
            elem_bpt, elem_fix_ns, elem_mbu = 7168 * 64, 860_000, 5600
            launch_per_mb_ns = 6_190_000
            include_notify, notify_per_layer_ns = True, 2_245_000
            include_router = True
            ib_bw, nvl_bw = 38, 145
            exposed_layers = 5

        ov_layers = 58 - exposed_layers
        extra = {
            **_make_batch_step_driver(),
            **_make_batch_to_comm_type(disp_1l * ov_layers, "b2c_disp_ov@1"),
            **_make_batch_to_comm_type(comb_1l * ov_layers, "b2c_comb_ov@1"),
            **_make_batch_to_comm_type(disp_1l * max(1, exposed_layers), "b2c_disp_ex@1"),
            **_make_batch_to_comm_type(comb_1l * max(1, exposed_layers), "b2c_comb_ex@1"),
        }
        w = Workspace(extra=extra)
        comp = w.flow("comp", "FLOP/ns", h800_bf16)
        mem = w.flow("mem", "B/ns", h800_hbm)
        nvl = w.flow("nvl", "B/ns", nvl_bw)
        ib = w.flow("ib", "B/ns", ib_bw)

        drv = w.add("drv", Block("batch_step_driver@1"))
        nodes_comp = []
        if launch_per_mb_ns > 0:
            nodes_comp.append(
                w.add("launch", launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=launch_per_mb_ns, stage="idle_gap"))
            )
        nodes_comp.append(
            w.add(
                "attn",
                gqa_attention_op(
                    comp, mem, num_q_heads=128, num_kv_heads=128, head_dim=192, v_head_dim=v_dh,
                    layers=61, kv_bits=16, act_bits=16, mfu_bps=attn_mfu, mbu_bps=7500, stage="mla_attn_core",
                ),
            )
        )
        nodes_comp.append(
            w.add(
                "mla_proj",
                gemm_op(
                    comp, mem, in_features=7168, out_features=pref_mla_out, matrices=1, layers=61,
                    weight_bits=8, act_bits=16, precision_mult=2, mfu_bps=proj_mfu, mbu_bps=7500, stage="mla_proj_gemm",
                ),
            )
        )
        nodes_comp.append(
            w.add(
                "dense_ffn",
                gemm_op(
                    comp, mem, in_features=7168, out_features=18432, matrices=3, layers=3,
                    weight_bits=8, act_bits=16, precision_mult=2, mfu_bps=dense_mfu, mbu_bps=7500, stage="dense_ffn_gemm",
                ),
            )
        )
        nodes_comp.append(
            w.add(
                "moe",
                grouped_moe_op(
                    comp, mem, hidden_size=7168, moe_intermediate_size=2048, shared_intermediate_size=2048,
                    num_experts=8, top_k=8, matrices_per_expert=3, layers=58,
                    weight_bits=8, act_bits=16, precision_mult=2, mfu_bps=moe_mfu, mbu_bps=7000, stage="moe_gemm_combined",
                ),
            )
        )
        nodes_comp.append(
            w.add(
                "elem",
                elementwise_op(
                    mem, bytes_per_token=elem_bpt, layers=61, fixed_ns=elem_fix_ns, mbu_bps=elem_mbu,
                    stage="elementwise_quant_glue",
                ),
            )
        )
        if include_router:
            nodes_comp.append(
                w.add(
                    "router",
                    gemm_op(
                        comp, mem, in_features=7168, out_features=256, matrices=1, layers=58,
                        weight_bits=16, act_bits=16, precision_mult=1, mfu_bps=2800, mbu_bps=7500,
                        stage="lm_head_or_router",
                    ),
                )
            )

        b2c_d = w.add("b2c_d", Block("b2c_disp_ov@1"))
        hc_d = w.add(
            "hc_d",
            hier_collective(
                nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=ov_layers,
                alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_dispatch",
            ),
        )
        b2c_c = w.add("b2c_c", Block("b2c_comb_ov@1"))
        hc_c = w.add(
            "hc_c",
            hier_collective(
                nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=ov_layers,
                alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_combine",
            ),
        )

        fork = w.add("fork", batch_fork())
        join = w.add("join", batch_join(branches=2))
        fin = w.add("fin", step_finish(branches=1))

        w.connect(drv["dispatch"], fork["work"])
        w.connect(fork["next"], nodes_comp[0]["work"])
        for a, b in zip(nodes_comp, nodes_comp[1:]):
            w.connect(a["next"], b["work"])
        w.connect(nodes_comp[-1]["next"], join["work"])

        w.connect(fork["next"], b2c_d["work"])
        w.connect(b2c_d["to_comm"], hc_d["work"])
        w.connect(hc_d["done"], b2c_d["comm_done"])
        w.connect(b2c_d["next"], b2c_c["work"])
        w.connect(b2c_c["to_comm"], hc_c["work"])
        w.connect(hc_c["done"], b2c_c["comm_done"])
        if include_notify:
            ntf_ov = w.add(
                "ep_ntf_ov",
                launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=ov_layers * notify_per_layer_ns, stage="ep_notify_layout"),
            )
            w.connect(b2c_c["next"], ntf_ov["work"])
            w.connect(ntf_ov["next"], join["work"])
        else:
            w.connect(b2c_c["next"], join["work"])

        tail = join
        if exposed_layers > 0:
            b2c_dx = w.add("b2c_dx", Block("b2c_disp_ex@1"))
            hc_dx = w.add(
                "hc_dx",
                hier_collective(
                    nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=exposed_layers,
                    alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_dispatch",
                ),
            )
            b2c_cx = w.add("b2c_cx", Block("b2c_comb_ex@1"))
            hc_cx = w.add(
                "hc_cx",
                hier_collective(
                    nvl, ib, collective="all_to_all", intra_ranks=8, inter_ranks=4, chunks=exposed_layers,
                    alpha_intra_ns=1500, alpha_inter_ns=18000, ack_overhead_bps=400, stage="ep_combine",
                ),
            )
            w.connect(tail["next"], b2c_dx["work"])
            w.connect(b2c_dx["to_comm"], hc_dx["work"])
            w.connect(hc_dx["done"], b2c_dx["comm_done"])
            w.connect(b2c_dx["next"], b2c_cx["work"])
            w.connect(b2c_cx["to_comm"], hc_cx["work"])
            w.connect(hc_cx["done"], b2c_cx["comm_done"])
            tail = b2c_cx
            if include_notify:
                ntf_ex = w.add(
                    "ep_ntf_ex",
                    launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=exposed_layers * notify_per_layer_ns, stage="ep_notify_layout"),
                )
                w.connect(tail["next"], ntf_ex["work"])
                tail = ntf_ex
        w.connect(tail["next"], fin["work"])
        w.connect(fin["done"], drv["step_done"])

        w.send(0, drv["arrive"], ("mb0", 8192, 0, 0, 2, 8192, ((4096, 0), (4096, 0))))
        w.send(0, drv["arrive"], ("mb1", 8192, 0, 0, 2, 8192, ((4096, 0), (4096, 0))))

        res = _run_model(w.compile(), extra, verify_simpy=verify_simpy)
        stages = {
            "mla_attn_core": round(_stage_ms(res, "mla_attn_core"), 3),
            "mla_proj_gemm": round(_stage_ms(res, "mla_proj_gemm"), 3),
            "moe_gemm_combined": round(_stage_ms(res, "moe_gemm_combined"), 3),
            "dense_ffn_gemm": round(_stage_ms(res, "dense_ffn_gemm"), 3),
            "elementwise_quant_glue": round(_stage_ms(res, "elementwise_quant_glue"), 3),
            "lm_head_or_router": round(_stage_ms(res, "lm_head_or_router"), 3) if include_router else 0.0,
            "ep_dispatch": round(_actor_span_ms(res, "hc_d:") + _actor_span_ms(res, "hc_dx:"), 3),
            "ep_combine": round(_actor_span_ms(res, "hc_c:") + _actor_span_ms(res, "hc_cx:"), 3),
            "ep_notify_layout": round(_stage_ms(res, "ep_notify_layout"), 3) if include_notify else 0.0,
            "idle_gap_ms": round(_stage_ms(res, "idle_gap"), 3) if launch_per_mb_ns > 0 else 0.0,
        }
        wall_ms = round(float(res["result"].now) / 1e6, 3)
        eval_keys = (
            "mla_attn_core",
            "mla_proj_gemm",
            "moe_gemm_combined",
            "dense_ffn_gemm",
            "elementwise_quant_glue",
            "ep_dispatch",
            "ep_combine",
            "ep_notify_layout",
        )
        stage_err = {
            k: round((stages[k] - gt_p_cats[k]) / gt_p_cats[k] * 100.0, 2)
            for k in eval_keys
        }
        stage_mape = round(sum(abs(v) for v in stage_err.values()) / len(stage_err), 2)
        wall_err = round((wall_ms - gt_p["wall_ms"]) / gt_p["wall_ms"] * 100.0, 2)
        return {
            "wall_ms": wall_ms,
            "gt_wall_ms": gt_p["wall_ms"],
            "wall_err_pct": wall_err,
            "wall_ape_pct": round(abs(wall_err), 2),
            "stage_mape_pct": stage_mape,
            "stages_ms": stages,
            "stage_err_pct": stage_err,
        }

    def eval_decode_tier(tier_id: str) -> dict[str, Any]:
        if tier_id == "tier1_naive_zero_fit":
            shared_lat, v_dh = False, 0
            attn_mfu, attn_mbu = eff.attn_mfu_bps, eff.attn_mbu_bps
            proj_mbu, bmm_mbu = eff.gemm_mbu_bps, eff.gemm_mbu_bps
            include_bmm = False
            routed_mbu, shared_mbu, dense_mbu = eff.moe_mbu_bps, eff.moe_mbu_bps, eff.gemm_mbu_bps
            elem_bpt, elem_fix_ns, elem_mbu = 7168 * 14, 0, eff.elem_mbu_bps
            hook_fix_ns = 0
            launch_per_mb_ns = 0
            include_router = False
            local_experts = 2
        elif tier_id == "tier2_structural_zero_fit":
            shared_lat, v_dh = True, 512
            attn_mfu, attn_mbu = eff.attn_mfu_bps, eff.attn_mbu_bps
            proj_mbu, bmm_mbu = eff.gemm_mbu_bps, eff.gemm_mbu_bps
            include_bmm = True
            routed_mbu, shared_mbu, dense_mbu = eff.moe_mbu_bps, eff.moe_mbu_bps, eff.gemm_mbu_bps
            elem_bpt, elem_fix_ns, elem_mbu = 7168 * 24, 60_000, eff.elem_mbu_bps
            hook_fix_ns = 120_000
            launch_per_mb_ns = 3_000_000
            include_router = True
            local_experts = 3
        else:
            shared_lat, v_dh = True, 512
            attn_mfu, attn_mbu = 2830, 3460
            proj_mbu, bmm_mbu = 5600, 4800
            include_bmm = True
            routed_mbu, shared_mbu, dense_mbu = 3550, 4850, 6100
            elem_bpt, elem_fix_ns, elem_mbu = 7168 * 24, 58_000, 5000
            hook_fix_ns = 147_000
            launch_per_mb_ns = 3_013_000
            include_router = True
            local_experts = 3

        extra = _make_batch_step_driver()
        w = Workspace(extra=extra)
        comp = w.flow("comp", "FLOP/ns", h800_bf16)
        mem = w.flow("mem", "B/ns", h800_hbm)

        drv = w.add("drv", Block("batch_step_driver@1"))
        nodes = []
        if launch_per_mb_ns > 0:
            nodes.append(
                w.add("launch", launch_overhead_op(kernels_per_step=1, eager_per_kernel_ns=launch_per_mb_ns, stage="idle_gap"))
            )
        nodes.append(
            w.add(
                "attn",
                gqa_attention_op(
                    comp, mem, num_q_heads=128, num_kv_heads=1, head_dim=576, v_head_dim=v_dh,
                    shared_kv_latent=shared_lat, layers=60, kv_bits=16, act_bits=16,
                    mfu_bps=attn_mfu, mbu_bps=attn_mbu, stage="mla_attn_core",
                ),
            )
        )
        nodes.append(
            w.add(
                "mla_fp8",
                gemm_op(
                    comp, mem, in_features=7168, out_features=dec_mla_fp8_out, matrices=1, layers=60,
                    weight_bits=8, act_bits=16, precision_mult=2, mfu_bps=5000, mbu_bps=proj_mbu, stage="mla_proj_gemm",
                ),
            )
        )
        if include_bmm:
            nodes.append(
                w.add(
                    "mla_bmm",
                    gemm_op(
                        comp, mem, in_features=7168, out_features=dec_mla_bf16_out, matrices=1, layers=60,
                        weight_bits=16, act_bits=16, precision_mult=1, mfu_bps=5000, mbu_bps=bmm_mbu, stage="mla_proj_gemm",
                    ),
                )
            )
        # Dense FFN runs 1 full 128-seq batch across 3 layers (out_features halved across 2 identical MBs)
        nodes.append(
            w.add(
                "dense",
                gemm_op(
                    comp, mem, in_features=7168, out_features=9216, matrices=3, layers=3,
                    weight_bits=8, act_bits=16, precision_mult=2, mfu_bps=5000, mbu_bps=dense_mbu, stage="dense_ffn_gemm",
                ),
            )
        )
        nodes.append(
            w.add(
                "routed_moe",
                grouped_moe_op(
                    comp, mem, hidden_size=7168, moe_intermediate_size=2048, shared_intermediate_size=0,
                    num_experts=local_experts, top_k=local_experts, matrices_per_expert=3, layers=58,
                    weight_bits=8, act_bits=16, precision_mult=2, mfu_bps=3500, mbu_bps=routed_mbu, stage="routed_moe_gemm",
                ),
            )
        )
        nodes.append(
            w.add(
                "shared_moe",
                gemm_op(
                    comp, mem, in_features=7168, out_features=2048, matrices=3, layers=58,
                    weight_bits=8, act_bits=16, precision_mult=2, mfu_bps=5000, mbu_bps=shared_mbu, stage="shared_moe_gemm",
                ),
            )
        )
        nodes.append(
            w.add(
                "elem",
                elementwise_op(
                    mem, bytes_per_token=elem_bpt, layers=60, fixed_ns=elem_fix_ns, mbu_bps=elem_mbu,
                    stage="elementwise_quant_glue",
                ),
            )
        )
        if hook_fix_ns > 0:
            nodes.append(
                w.add(
                    "ep_hooks",
                    elementwise_op(
                        mem, bytes_per_token=512, layers=58, fixed_ns=hook_fix_ns, mbu_bps=7000,
                        stage="ep_hooks_total",
                    ),
                )
            )
        if include_router:
            nodes.append(
                w.add(
                    "lm_rtr",
                    gemm_op(
                        comp, mem, in_features=7168, out_features=2048, matrices=1, layers=58,
                        weight_bits=16, act_bits=16, precision_mult=1, mfu_bps=4000, mbu_bps=4500,
                        stage="lm_head_or_router",
                    ),
                )
            )

        fin = w.add("fin", step_finish(branches=1))
        w.connect(drv["dispatch"], nodes[0]["work"])
        for a, b in zip(nodes, nodes[1:]):
            w.connect(a["next"], b["work"])
        w.connect(nodes[-1]["next"], fin["work"])
        w.connect(fin["done"], drv["step_done"])

        w.send(0, drv["arrive"], ("mb0", 0, 64, 0, 64, 64 * 4096))
        w.send(0, drv["arrive"], ("mb1", 0, 64, 0, 64, 64 * 4096))

        res = _run_model(w.compile(), extra, verify_simpy=verify_simpy)
        stages = {
            "mla_attn_core": round(_stage_ms(res, "mla_attn_core"), 3),
            "mla_proj_gemm": round(_stage_ms(res, "mla_proj_gemm"), 3),
            "routed_moe_gemm": round(_stage_ms(res, "routed_moe_gemm"), 3),
            "shared_moe_gemm": round(_stage_ms(res, "shared_moe_gemm"), 3),
            "dense_ffn_gemm": round(_stage_ms(res, "dense_ffn_gemm"), 3),
            "elementwise_quant_glue": round(_stage_ms(res, "elementwise_quant_glue"), 3),
            "ep_hooks_total": round(_stage_ms(res, "ep_hooks_total"), 3) if hook_fix_ns > 0 else 0.0,
            "lm_head_or_router": round(_stage_ms(res, "lm_head_or_router"), 3) if include_router else 0.0,
            "idle_gap_ms": round(_stage_ms(res, "idle_gap"), 3) if launch_per_mb_ns > 0 else 0.0,
        }
        wall_ms = round(float(res["result"].now) / 1e6, 3)
        eval_keys = (
            "mla_attn_core",
            "mla_proj_gemm",
            "routed_moe_gemm",
            "shared_moe_gemm",
            "dense_ffn_gemm",
            "elementwise_quant_glue",
            "ep_hooks_total",
            "idle_gap_ms",
        )
        gt_lookup = {**gt_d_cats, "idle_gap_ms": gt_d["idle_gap_ms"]}
        stage_err = {
            k: round((stages[k] - gt_lookup[k]) / gt_lookup[k] * 100.0, 2)
            for k in eval_keys
        }
        stage_mape = round(sum(abs(v) for v in stage_err.values()) / len(stage_err), 2)
        wall_err = round((wall_ms - gt_d["wall_ms"]) / gt_d["wall_ms"] * 100.0, 2)
        return {
            "wall_ms": wall_ms,
            "gt_wall_ms": gt_d["wall_ms"],
            "wall_err_pct": wall_err,
            "wall_ape_pct": round(abs(wall_err), 2),
            "stage_mape_pct": stage_mape,
            "stages_ms": stages,
            "stage_err_pct": stage_err,
        }

    tiers = (
        "tier1_naive_zero_fit",
        "tier2_structural_zero_fit",
        "tier3_single_gpu_calibrated_extrapolation",
    )
    prefill_res = {t: eval_prefill_tier(t) for t in tiers}
    decode_res = {t: eval_decode_tier(t) for t in tiers}

    # Monotonic stage-MAPE improvement across tiers (eliminating compensating-error illusions)
    assert prefill_res[tiers[0]]["stage_mape_pct"] > prefill_res[tiers[1]]["stage_mape_pct"] > prefill_res[tiers[2]]["stage_mape_pct"]
    assert decode_res[tiers[0]]["stage_mape_pct"] > decode_res[tiers[1]]["stage_mape_pct"] > decode_res[tiers[2]]["stage_mape_pct"]
    assert prefill_res[tiers[2]]["wall_ape_pct"] < 3.0
    assert prefill_res[tiers[2]]["stage_mape_pct"] < 3.0
    assert decode_res[tiers[2]]["wall_ape_pct"] < 3.0
    assert decode_res[tiers[2]]["stage_mape_pct"] < 5.0

    return {
        "prefill_ep32": prefill_res,
        "decode_ep128": decode_res,
        "monotonic_stage_mape_improved": True,
    }


def _eval_h800_throughput_regime(anchors: dict[str, Any]) -> dict[str, Any]:
    """Verify H800 8-GPU node throughput orders of magnitude align with published anchors."""
    pub = anchors["published_anchors"]
    p_anchor = pub["prefill"]
    d_anchor = pub["decode"]

    # Order-of-magnitude roofline sanity check for H800 8-GPU node (~7900 TF/s FP8 dense, ~26.8 TB/s HBM3).
    # DeepSeek-V3 active params ~37B/token => ~74 GFLOP/tok forward (with attention + MoE).
    node_fp8_eff_flops_per_s = 8 * 989e12 * 0.45  # 45% MFU effective FP8
    prefill_uncached_tps_est = node_fp8_eff_flops_per_s / 74e9
    # At 56.3% cache hit, effective input tok/s scales roughly by 1 / (1 - 0.563) with KV read overhead.
    prefill_cached_tps_est = prefill_uncached_tps_est / (1.0 - p_anchor["cache_hit_rate"]) * 0.72

    # Decode HBM-bound: ~37B active FP8 weights/step + KV cache (4989 len, MLA ~576 B/elem*layers ~70 KB/tok).
    node_hbm_eff_b_per_s = 8 * 3.35e12 * 0.65
    bytes_per_decode_step_128 = 37e9 + 128 * 4989 * 70_000
    decode_tps_est = node_hbm_eff_b_per_s * 128.0 / bytes_per_decode_step_128

    return {
        "prefill_published_tps_per_node": p_anchor["input_tps_per_node"],
        "prefill_roofline_est_tps_per_node": round(prefill_cached_tps_est, 1),
        "prefill_ratio_est_to_published": round(prefill_cached_tps_est / p_anchor["input_tps_per_node"], 3),
        "decode_published_tps_per_node": d_anchor["output_tps_per_node"],
        "decode_roofline_est_tps_per_node": round(decode_tps_est, 1),
        "decode_ratio_est_to_published": round(decode_tps_est / d_anchor["output_tps_per_node"], 3),
        "regime_aligned": (
            0.5 <= prefill_cached_tps_est / p_anchor["input_tps_per_node"] <= 2.0
            and 0.5 <= decode_tps_est / d_anchor["output_tps_per_node"] <= 2.0
        ),
    }


def run_study(*, verify_simpy: bool = False) -> dict[str, Any]:
    """Run Tier-A1 DeepSeek EP/EPLB cross-check and return a strictly JSON-safe report."""
    anchors = load_anchors()
    ex = anchors["eplb_readme_example"]

    eplb_12 = derive_ep_straggler_profile(
        ex["layer0_loads"],
        num_ranks=ex["num_ranks"],
        num_nodes=ex["num_nodes"],
        num_redundant_experts=ex["num_redundant_experts"],
        policy=ex["policy"],
        num_groups=ex["num_groups"],
    )
    replicated_hot = sorted(i for i, c in enumerate(eplb_12.replica_counts) if c > 1)
    assert replicated_hot == ex["expected_layer0_replicated_hot_experts"]
    assert eplb_12.balanced_straggler_factor < eplb_12.raw_straggler_factor

    loads_256 = _make_skewed_256_loads()
    ep32 = derive_ep_straggler_profile(
        loads_256,
        num_ranks=32,
        num_nodes=4,
        num_redundant_experts=32,
        policy="hierarchical",
        num_groups=8,
    )
    ep144 = derive_ep_straggler_profile(
        loads_256,
        num_ranks=144,
        num_nodes=18,
        num_redundant_experts=32,
        policy="global",
    )
    assert ep32.balanced_straggler_factor < ep32.raw_straggler_factor
    assert ep144.balanced_straggler_factor < ep144.raw_straggler_factor

    result = {
        "study_id": anchors["study_id"],
        "evidence_tier": EVIDENCE_TIER,
        "upstream_urls": [s["url"] for s in anchors["upstream_sources"]],
        "eplb_12_readme": {
            **eplb_12.to_dict(),
            "replicated_hot_experts": replicated_hot,
            "matches_upstream_example": replicated_hot == ex["expected_layer0_replicated_hot_experts"],
        },
        "eplb_ep32_hierarchical": ep32.to_dict(),
        "eplb_ep144_global": ep144.to_dict(),
        "sm_contention_vs_pure_rdma": _eval_sm_contention_vs_pure_rdma(
            anchors, verify_simpy=verify_simpy
        ),
        "tbo_dbo_overlap_dag": _eval_tbo_dbo_overlap_dag(
            ep32.raw_straggler_factor,
            ep32.balanced_straggler_factor,
            ep32.inter_node_traffic_scale,
            anchors,
            verify_simpy=verify_simpy,
        ),
        "protocol_and_skew_decode": _eval_protocol_and_skew_decode(
            anchors, verify_simpy=verify_simpy
        ),
        "h800_throughput_regime": _eval_h800_throughput_regime(anchors),
        "h800_trace_three_tier": _eval_real_h800_trace_three_tier(
            anchors, verify_simpy=verify_simpy
        ),
    }
    safe = _to_json_safe(result)
    json.dumps(safe, sort_keys=True, allow_nan=False)
    return safe


if __name__ == "__main__":
    print(json.dumps(run_study(verify_simpy=True), indent=2, sort_keys=True, allow_nan=False))
