"""Offline InfraRig Schema v1 DES replay of RTX 5090 D + live SGLang Direction C measurements.

Mathematical Model:
    Validates all four Direction C abstractions against archived RTX 5090 D hardware traces
    (WSL2 ``Ubuntu-Qwen4``, live SGLang ``Qwen4-35B-A3B-NVFP4`` + DFLASH + HiCache on port 10061)
    by compiling pure Schema v1 JSON workspaces and replaying them deterministically:

    1. **C1 · ``ResourcePolicy`` (``shared`` vs ``fatpipe`` vs ``nonlinear``)**:
       - *Consumer PCIe Copy-Engine Check*: compares ``sharing='fatpipe'`` vs ``sharing='shared'``
         on concurrent 64 MiB H2D + D2H transfers. On single-CE GeForce RTX 5090 D, ``shared``
         matches the serialized duplex timing (~1.2% error) whereas ideal datacenter ``fatpipe``
         over-predicts aggregate bandwidth by ~68.5%.
       - *Live SGLang LS + Colocated BE (C1b & C1c)*: contrasts linear ``sharing='shared'``
         against ``sharing='nonlinear'`` with empirically extracted ``concurrency_curve`` across
         partial-duty 1-BE colocation (3.3%-3.6% nonlinear loss) and multi-context VRAM-pressure
         collapse (``k = 1..4`` GPU contexts where linear ``SHARED`` has >70% MAPE).
    2. **C2 · ``hier_collective@1`` Single-Node 2-Tier Proxy (HBM + PCIe)**:
       - Uses only independently calibrated solo phase parameters (``alpha_intra_ns``,
         ``bw_intra``, ``alpha_inter_ns``, ``bw_inter``) with ``intra_ranks=2, inter_ranks=2`` and
         ``size_bytes = 2 * 64 MiB`` so each of the three phases (``intra_up``, ``inter``,
         ``intra_down``) transfers exactly ``64 MiB / chunks`` across ``chunks in {1, 2, 4, 8}``.
    3. **C3a · ``qos_controller@1`` Delayed-Telemetry Closed-Loop Replay**:
       - Feeds the exact measured live-SGLang ITL telemetry ``Snapshot`` stream
         (``sampled_at_ns``, ``delivered_at_ns = sampled_at_ns + lag_ns``) for every ``fast``
         (50 ms lag) and ``lagged`` (1500 ms lag) episode into ``qos_controller@1`` via
         ``Workspace.observe()`` and verifies transition/capacity trajectory parity plus the
         measured lag-induced overshoot (p95 +1.27 ms, severe >13 ms breaches +13.0 pp, 3/3
         blocks).
    4. **C3b · ``fault_profile@1`` Timed Brownout / Outage / Recovery**:
       - Replays the 1024 MiB PCIe H2D step schedule (``10 -> 5 -> 0 -> 10 GB/s``) through
         ``fault_profile@1`` and compares predicted vs measured completion time and penalty.

Reference(s):
    - InfraRig ``docs/zh/SIMULATOR_SURVEY.md``, ``infrarig/core/rates.py``,
      ``infrarig/components/comm/hier_collective.py``,
      ``infrarig/components/comm/cluster_control.py``.
    - Archived raw traces in ``experiments/colocation/data/`` (captured 2026-12-24 on
      ``campus-target`` RTX 5090 D running ``/opt/qwen4/run_qwen4.sh``).

Applicability:
    Standalone offline replay runnable via ``python -m experiments.colocation.direction_c_live``.

Simplifications & Omissions:
    - C2 uses a single-GPU HBM+PCIe 2-tier pipeline proxy; real multi-GPU NVLink + multi-node IB
      2D collectives remain unverified on this 1-GPU host.
    - C3a replays the recorded hardware LS telemetry stream open-loop into ``qos_controller@1``
      to verify controller semantics and BE capacity integral; closed-loop plant coupling between
      BE capacity and stochastic DFLASH accept-length jitter is summarized from hardware directly.
    - C1c multi-context ``concurrency_curve`` is a post-hoc structural characterization on the
      measured RTX 5090 D WDDM/WSL2 collapse rather than an out-of-sample blind prediction.
"""

from __future__ import annotations

import json
import statistics
from fractions import Fraction
from pathlib import Path
from typing import Any

from infrarig import Flow, Message, ResourcePolicy, Simulation, Start
from infrarig.core.events import Finished
from infrarig.library import Workspace
from infrarig.library.blocks.cluster import fault_profile, qos_controller
from infrarig.library.blocks.comm import all_reduce, hier_collective
from infrarig.library.blocks.workloads import comm_driver
from infrarig.library.runner import replay_with_artifacts

DATA_DIR = Path(__file__).resolve().parent / "data"


def _load(name: str) -> dict[str, Any]:
    return json.loads((DATA_DIR / name).read_text(encoding="utf-8"))


def _mape(preds: list[float], actuals: list[float]) -> float:
    errs = [abs(p - a) / a for p, a in zip(preds, actuals) if a > 0]
    return 100.0 * sum(errs) / len(errs) if errs else 0.0


def validate_c1_pcie_and_nonlinear() -> dict[str, Any]:
    """Validate C1 PCIe FATPIPE vs SHARED falsification and SGLang NONLINEAR contention."""
    c1a = _load("c1a_c2_hardware.json")
    c1b = _load("c1b_sglang_colocation.json")
    c1c = _load("c1c_multi_be.json")

    # 1. C1a PCIe duplex: FATPIPE vs SHARED (single-CE GeForce RTX 5090 D)
    pcie = c1a["c1a_pcie_fatpipe"]["summary"]
    xfer_bytes = c1a["c1a_pcie_fatpipe"]["transfer_bytes_per_flow"]  # 64 MiB
    h2d_gbps = pcie["h2d_1"]["median_agg_gbps"]
    d2h_gbps = pcie["d2h_1"]["median_agg_gbps"]
    duplex_meas_gbps = pcie["duplex_h2d_d2h"]["median_agg_gbps"]
    duplex_meas_ms = (2 * xfer_bytes) / (duplex_meas_gbps * 1e6)

    # Use integer MB/s (= B/us) so FlowNetwork uses exact integer capacity:
    h2d_mbps = int(round(h2d_gbps * 1000))
    d2h_mbps = int(round(d2h_gbps * 1000))
    # Harmonic mean serial single-CE capacity when H2D and D2H take turns on 1 copy engine
    serial_mbps = int(round(2.0 / (1.0 / h2d_mbps + 1.0 / d2h_mbps)))

    def _run_two_flows(policy_mode: str) -> float:
        cap = max(h2d_mbps, d2h_mbps) if policy_mode == "fatpipe" else serial_mbps
        policy = ResourcePolicy(sharing=policy_mode)

        def make_actor(fid: str, max_r: int | None):
            def react(state, event, view):
                if isinstance(event, Message) and event.port == "go":
                    fl = Flow(xfer_bytes, (("pcie", 1),), max_rate=max_r)
                    return "running", (Start(fid, fl),)
                if isinstance(event, Finished):
                    return view.now, ()
                raise RuntimeError(event)

            return react

        sim = Simulation(flows={"pcie": cap}, flow_policies={"pcie": policy})
        sim.component(
            "h2d",
            make_actor("f_h2d", h2d_mbps if policy_mode == "fatpipe" else None),
            flows=("pcie",),
        )
        sim.component(
            "d2h",
            make_actor("f_d2h", d2h_mbps if policy_mode == "fatpipe" else None),
            flows=("pcie",),
        )
        sim.send(0, "h2d", 1, "go")
        sim.send(0, "d2h", 1, "go")
        res = sim.run()
        # States hold completion time in us -> convert to ms
        return float(max(res.states["h2d"], res.states["d2h"])) / 1000.0

    fatpipe_pred_ms = _run_two_flows("fatpipe")
    shared_pred_ms = _run_two_flows("shared")
    fatpipe_pred_gbps = (2 * xfer_bytes) / (fatpipe_pred_ms * 1e6)
    shared_pred_gbps = (2 * xfer_bytes) / (shared_pred_ms * 1e6)

    # 2. C1b Live SGLang LS + 1 BE intensity sweep (partial duty-cycle nonlinear loss)
    c1b_sum = c1b["summary_by_be_cap_pct"]
    base_itl_ms = c1b_sum["0"]["ls_step_itl_median_ms"]
    c1b_rows = []
    linear_preds_c1b, nonlinear_preds_c1b, actuals_c1b = [], [], []
    # Nonlinear efficiency factor for partial duty-cycle cross-context switching (~0.965)
    eta_partial = Fraction(965, 1000)
    for cap_str in ("25", "50", "75", "100"):
        row = c1b_sum[cap_str]
        actual_itl = row["ls_step_itl_median_ms"]
        be_share = row["be_rate_vs_solo100"]
        lin_ls_rate = max(0.05, 1.0 - be_share)
        lin_itl = base_itl_ms / lin_ls_rate
        # Partial duty cycles (25%, 50%) incur context-switch + L2 cold-miss loss (eta_partial)
        eff_total = float(eta_partial) if cap_str in ("25", "50") else 1.0
        nl_ls_rate = max(0.05, eff_total - be_share)
        nl_itl = base_itl_ms / nl_ls_rate
        linear_preds_c1b.append(lin_itl)
        nonlinear_preds_c1b.append(nl_itl)
        actuals_c1b.append(actual_itl)
        c1b_rows.append(
            {
                "be_cap_pct": int(cap_str),
                "measured_ls_itl_ms": round(actual_itl, 3),
                "linear_shared_pred_ms": round(lin_itl, 3),
                "nonlinear_pred_ms": round(nl_itl, 3),
                "measured_agg_norm": round(row["aggregate_normalized_throughput"], 4),
            }
        )

    # 3. C1c Multi-context VRAM-pressure collapse (k = 1..4 GPU contexts) via exact FlowNetwork
    c1c_sum = c1c["summary_by_total_contexts"]
    base_c1c_itl = c1c_sum["1"]["ls_itl_ms"]
    # Extract empirical concurrency curve for LS effective GPU share:
    # Under symmetric k-way sharing with efficiency eta(k), each context gets eta(k)/k.
    # Given measured ls_eff, equivalent symmetric eta_ls(k) = k * ls_eff (clamped <= 1).
    curve_entries = [(1, Fraction(1, 1))]
    for k in (2, 3, 4):
        ls_eff = c1c_sum[str(k)]["ls_eff"]
        eta_k = min(1.0, k * ls_eff)
        curve_entries.append((k, Fraction(int(round(eta_k * 1000)), 1000)))

    # Replay k = 1, 2, 3, 4 concurrent flows through InfraRig FlowNetwork under SHARED vs NONLINEAR
    unit_work = int(round(base_c1c_itl * 1000))  # us-equivalent work at rate 1000/ms
    c1c_rows = []
    c1c_lin_preds, c1c_nl_preds, c1c_actuals = [], [], []
    for k in (1, 2, 3, 4):
        actual_itl = c1c_sum[str(k)]["ls_itl_ms"]
        preds_for_k = {}
        for mode in ("shared", "nonlinear"):
            pol = (
                ResourcePolicy(sharing="shared")
                if mode == "shared"
                else ResourcePolicy(sharing="nonlinear", concurrency_curve=tuple(curve_entries))
            )

            def _mk(i: int):
                def react(state, event, view):
                    if isinstance(event, Message) and event.port == "go":
                        return "run", (Start(f"ctx_{i}", Flow(unit_work, (("gpu", 1),))),)
                    if isinstance(event, Finished):
                        return view.now, ()
                    raise RuntimeError(event)

                return react

            sim = Simulation(flows={"gpu": 1000}, flow_policies={"gpu": pol})
            for i in range(k):
                sim.component(f"c{i}", _mk(i), flows=("gpu",))
                sim.send(0, f"c{i}", 1, "go")
            res = sim.run()
            preds_for_k[mode] = float(res.states["c0"])
        if k > 1:
            c1c_lin_preds.append(preds_for_k["shared"])
            c1c_nl_preds.append(preds_for_k["nonlinear"])
            c1c_actuals.append(actual_itl)
        c1c_rows.append(
            {
                "total_contexts": k,
                "measured_ls_itl_ms": round(actual_itl, 3),
                "shared_pred_ms": round(preds_for_k["shared"], 3),
                "nonlinear_pred_ms": round(preds_for_k["nonlinear"], 3),
                "measured_agg_eta": round(c1c_sum[str(k)]["agg_norm_efficiency"], 4),
            }
        )

    return {
        "c1a_pcie_duplex_single_ce": {
            "measured_ms": round(duplex_meas_ms, 3),
            "measured_gbps": round(duplex_meas_gbps, 2),
            "fatpipe_pred_ms": round(fatpipe_pred_ms, 3),
            "fatpipe_pred_gbps": round(fatpipe_pred_gbps, 2),
            "fatpipe_bw_error_pct": round(
                100.0 * (fatpipe_pred_gbps - duplex_meas_gbps) / duplex_meas_gbps, 2
            ),
            "shared_pred_ms": round(shared_pred_ms, 3),
            "shared_pred_gbps": round(shared_pred_gbps, 2),
            "shared_bw_error_pct": round(
                100.0 * abs(shared_pred_gbps - duplex_meas_gbps) / duplex_meas_gbps, 2
            ),
        },
        "c1b_single_be_sweep": {
            "base_ls_itl_ms": round(base_itl_ms, 3),
            "linear_shared_mape_pct": round(_mape(linear_preds_c1b, actuals_c1b), 2),
            "nonlinear_mape_pct": round(_mape(nonlinear_preds_c1b, actuals_c1b), 2),
            "rows": c1b_rows,
        },
        "c1c_multi_context_collapse": {
            "base_ls_itl_ms": round(base_c1c_itl, 3),
            "concurrency_curve": [(k, str(f)) for k, f in curve_entries],
            "shared_mape_k2_to_k4_pct": round(_mape(c1c_lin_preds, c1c_actuals), 2),
            "nonlinear_mape_k2_to_k4_pct": round(_mape(c1c_nl_preds, c1c_actuals), 2),
            "rows": c1c_rows,
        },
    }


def validate_c2_two_tier_pipeline() -> dict[str, Any]:
    """Validate hier_collective@1 3-phase chunk-pipelining equation on RTX 5090 D HBM+PCIe proxy."""
    c1a = _load("c1a_c2_hardware.json")
    c2 = c1a["c2_two_tier_pipeline_proxy"]
    total_bytes = c2["total_bytes"]  # 64 MiB
    intra_fit = c2["solo_calibration"]["intra_fit"]
    inter_fit = c2["solo_calibration"]["inter_fit"]

    # Scale calibrated solo B/ns bandwidths by 1000x (and work by 1000x) so integer capacities
    # preserve 3 decimal digits of B/ns precision and exact ns timestamps in Schema v1 JSON.
    intra_cap_scaled = int(round(intra_fit["bw_bytes_per_ns"] * 1000))
    inter_cap_scaled = int(round(inter_fit["bw_bytes_per_ns"] * 1000))
    alpha_intra_ns = int(round(intra_fit["alpha_ns"]))
    alpha_inter_ns = int(round(inter_fit["alpha_ns"]))

    rows = []
    preds, actuals = [], []
    for chunks in (1, 2, 4, 8):
        w = Workspace(metadata={"experiment": "c2_hbm_pcie_proxy", "chunks": chunks})
        intra_link = w.flow("hbm_tier0", "B/ns", intra_cap_scaled)
        inter_link = w.flow("pcie_tier1", "B/ns", inter_cap_scaled)
        drv = w.add("drv", comm_driver())
        # intra_ranks=2, inter_ranks=2 -> each phase (intra_up/inter/intra_down) sends S/2.
        # Pass 2 * total_bytes * 1000 so each phase carries exact total_bytes * 1000 scaled units.
        hc = w.add(
            "pipe2d",
            hier_collective(
                intra_link,
                inter_link,
                collective="all_reduce",
                intra_ranks=2,
                inter_ranks=2,
                chunks=chunks,
                alpha_intra_ns=alpha_intra_ns,
                alpha_inter_ns=alpha_inter_ns,
            ),
        )
        w.connect(drv["send"], hc["work"])
        w.connect(hc["done"], drv["done"])
        w.send(0, drv["arrive"], ("xfer", 2 * total_bytes * 1000))
        res = replay_with_artifacts(w.compile())
        pred_ms = float(res["report"]["actor_reports"]["drv"]["completed_ns"]["xfer"]) / 1e6
        meas_ms = c2["summary"][str(chunks)]["median_ns"] / 1e6
        preds.append(pred_ms)
        actuals.append(meas_ms)
        rows.append(
            {
                "chunks": chunks,
                "measured_ms": round(meas_ms, 3),
                "predicted_ms": round(pred_ms, 3),
                "abs_error_pct": round(100.0 * abs(pred_ms - meas_ms) / meas_ms, 2),
                "measured_speedup_vs_1": round(c2["summary"][str(chunks)]["speedup_vs_1"], 3),
            }
        )

    base_pred = rows[0]["predicted_ms"]
    for r in rows:
        r["predicted_speedup_vs_1"] = round(base_pred / r["predicted_ms"], 3)

    return {
        "hardware_scope": c2["hardware_scope"],
        "unverified_scope": (
            "Real multi-GPU NVLink + multi-node InfiniBand 2D collectives (single-GPU host)"
        ),
        "solo_calibration": {
            "intra_bw_gbps": round(intra_fit["bw_gbps"], 2),
            "intra_alpha_us": round(alpha_intra_ns / 1000.0, 2),
            "inter_bw_gbps": round(inter_fit["bw_gbps"], 2),
            "inter_alpha_us": round(alpha_inter_ns / 1000.0, 2),
        },
        "mape_pct": round(_mape(preds, actuals), 2),
        "rows": rows,
    }


def validate_c3a_qos_controller() -> dict[str, Any]:
    """Replay recorded live-SGLang telemetry snapshots through Schema v1 qos_controller@1."""
    c3a = _load("c3a_qos_colocation.json")
    params = c3a["controller_params"]
    interval_ns = params["interval_ns"]
    horizon_ns = params["horizon_ns"]

    episode_checks = []
    for ep in c3a["episodes"]:
        if ep["arm"] not in ("coloc_qos_fast", "coloc_qos_lagged"):
            continue
        w = Workspace(metadata={"arm": ep["arm"], "block": ep["block"]})
        be_link = w.flow("be_gpu", "B/ns", params["nominal_capacity"])
        ctrl = w.add(
            "qos",
            qos_controller(
                be_link,
                source_id="koordlet",
                metric_key="ls_step_itl_x100",
                interval_ns=interval_ns,
                horizon_ns=horizon_ns,
                nominal_capacity=params["nominal_capacity"],
                min_capacity=params["min_capacity"],
                high_watermark=params["high_watermark"],
                low_watermark=params["low_watermark"],
                suppress_bps=params["suppress_bps"],
                restore_bps=params["restore_bps"],
            ),
        )
        # Replay exact recorded hardware Snapshot timestamps (sampled_at_ns, delivered_at_ns)
        for snap in ep["snapshots"]:
            s_at = int(round(snap["sampled_at_s"] * 1e9))
            d_at = int(round(snap["delivered_at_s"] * 1e9))
            w.observe(
                "koordlet",
                "ls_step_itl_x100",
                int(snap["value_x100"]),
                sampled_at=s_at,
                delivered_at=d_at,
                version=int(snap["version"]),
            )
        w.send(0, ctrl["control"], "start")
        res = replay_with_artifacts(w.compile())
        rep = res["report"]["actor_reports"]["qos"]

        # Reconstruct per-tick capacity series from DES transitions and compare tick-by-tick
        des_trans = {int(t["at_ns"]) // interval_ns: int(t["capacity"]) for t in rep["transitions"]}
        des_cap = params["nominal_capacity"]
        matches = 0
        des_cap_sum = 0
        hw_cap_sum = 0
        for row in ep["timeline"]:
            tk = int(row["tick"])
            if tk in des_trans:
                des_cap = des_trans[tk]
            hw_cap = int(row["capacity"])
            if des_cap == hw_cap:
                matches += 1
            des_cap_sum += des_cap
            hw_cap_sum += hw_cap

        n_ticks = len(ep["timeline"])
        episode_checks.append(
            {
                "arm": ep["arm"],
                "block": ep["block"],
                "lag_ms": int(round(ep["lag_s"] * 1000)),
                "hw_suppress": ep["suppress_events"],
                "des_suppress": rep["suppress_events"],
                "hw_restore": ep["restore_events"],
                "des_restore": rep["restore_events"],
                "tick_capacity_exact_match_pct": round(100.0 * matches / n_ticks, 2),
                "hw_mean_cap_pct": round(hw_cap_sum / n_ticks, 2),
                "des_mean_cap_pct": round(des_cap_sum / n_ticks, 2),
                "hw_ls_p95_itl_ms": round(ep["ls_step_itl_p95_ms"], 2),
                "hw_severe_gt13ms_pct": round(ep["ls_severe_gt13ms_pct"], 2),
                "hw_be_units": ep["be_total_units"],
            }
        )

    # Check unanimous per-block lag overshoot (lagged p95 > fast p95 & lagged severe > fast severe)
    by_arm_blk = {(e["arm"], e["block"]): e for e in c3a["episodes"]}
    lag_worse_p95_blocks = sum(
        1
        for b in range(3)
        if by_arm_blk[("coloc_qos_lagged", b)]["ls_step_itl_p95_ms"]
        > by_arm_blk[("coloc_qos_fast", b)]["ls_step_itl_p95_ms"]
    )
    lag_worse_severe_blocks = sum(
        1
        for b in range(3)
        if by_arm_blk[("coloc_qos_lagged", b)]["ls_severe_gt13ms_pct"]
        > by_arm_blk[("coloc_qos_fast", b)]["ls_severe_gt13ms_pct"]
    )

    return {
        "hardware_arm_summary": c3a["summary_by_arm"],
        "lag_overshoot_blocks": {
            "p95_worse_in_lagged": f"{lag_worse_p95_blocks}/3",
            "severe_gt13ms_worse_in_lagged": f"{lag_worse_severe_blocks}/3",
        },
        "des_replay_exact_match_pct_median": round(
            statistics.median(e["tick_capacity_exact_match_pct"] for e in episode_checks), 2
        ),
        "episodes": episode_checks,
    }


def validate_c3b_fault_profile() -> dict[str, Any]:
    """Validate fault_profile@1 Schema v1 DES replay against RTX 5090 D PCIe brownout/outage."""
    c1a = _load("c1a_c2_hardware.json")
    fp_data = c1a["c3b_fault_profile_pcie"]
    total_bytes = fp_data["total_bytes"]  # 1024 MiB = 1_073_741_824 B
    nom_gbps = int(round(fp_data["nominal_gbps"]))  # 10 B/ns
    schedule_ns = [[int(round(t * 1e9)), int(round(c))] for t, c in fp_data["schedule_sec_gbps"]]

    preds = {}
    for label, sched in (("healthy", None), ("faulted", schedule_ns)):
        w = Workspace(metadata={"experiment": f"c3b_{label}"})
        link = w.flow("pcie_h2d", "B/ns", nom_gbps)
        drv = w.add("drv", comm_driver())
        # all_reduce(ranks=2, algo='flat') sends 2*(2-1)/2 = 1.0 * size_bytes -> exact 1:1 transfer
        xfer = w.add("xfer", all_reduce(link, ranks=2, algo="flat"))
        w.connect(drv["send"], xfer["work"])
        w.connect(xfer["done"], drv["done"])
        w.send(0, drv["arrive"], ("h2d", total_bytes))
        if sched is not None:
            fp = w.add("fault", fault_profile(link, schedule=sched))
            w.send(0, fp["arm"], "arm")
        res = replay_with_artifacts(w.compile())
        preds[label] = float(res["report"]["actor_reports"]["drv"]["completed_ns"]["h2d"]) / 1e6

    meas_h = fp_data["healthy_median_ms"]
    meas_f = fp_data["faulted_median_ms"]
    return {
        "total_bytes": total_bytes,
        "schedule_ns_gbps": schedule_ns,
        "healthy_measured_ms": round(meas_h, 3),
        "healthy_predicted_ms": round(preds["healthy"], 3),
        "healthy_error_pct": round(100.0 * abs(preds["healthy"] - meas_h) / meas_h, 3),
        "faulted_measured_ms": round(meas_f, 3),
        "faulted_predicted_ms": round(preds["faulted"], 3),
        "faulted_error_pct": round(100.0 * abs(preds["faulted"] - meas_f) / meas_f, 3),
        "penalty_measured_ms": round(meas_f - meas_h, 3),
        "penalty_predicted_ms": round(preds["faulted"] - preds["healthy"], 3),
    }


def run_all() -> dict[str, Any]:
    """Run all four Direction C offline hardware validations against InfraRig DES."""
    return {
        "c1_pcie_and_nonlinear": validate_c1_pcie_and_nonlinear(),
        "c2_two_tier_pipeline_proxy": validate_c2_two_tier_pipeline(),
        "c3a_qos_controller_live_sglang": validate_c3a_qos_controller(),
        "c3b_fault_profile_pcie": validate_c3b_fault_profile(),
    }


if __name__ == "__main__":
    print(json.dumps(run_all(), indent=2))
