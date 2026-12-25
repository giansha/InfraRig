"""Freeze, verify, and score the unseen colocation QoS closed-loop holdout (Gate 3.3b).

Mathematical Model:
    Models the 24 s tidal/bimodal asymmetric colocation schedule (6 s heavy at 100% BE demand,
    4 s idle, 10 s medium at 60% BE demand, 4 s idle) on RTX 5090 D live SGLang using only
    disclosed C1b contention parameters and C3a controller timing parameters (zero post-hoc
    fitting on the disclosed C3a episode outcomes).

    At each 250 ms control interval ``[(k - 1) * dt, k * dt]``:
    - During active LS phases (``heavy`` or ``medium``), effective BE cap is
      ``eff_cap = min(C_cur, be_demand_pct)``. Using InfraRig's exact rational
      ``FlowNetwork`` with ``ResourcePolicy(sharing='nonlinear', concurrency_curve=((1, 1),
      (2, eta_k)))`` where ``eta_k = 965/1000`` for partial duty (``0 < eff_cap <= 50``) and
      ``eta_k = 1`` otherwise, total effective GPU capacity is partitioned between BE
      (capped at the piecewise-linear C1b colocated share ``b_coloc(eff_cap) * be_rate_scale``)
      and LS (yielding ``ls_rate`` and ``ls_itl_ms = 8.5505 * itl_scale / ls_rate``).
    - During idle LS phases, LS reports solo baseline ``8.5505 ms`` while BE runs at the
      piecewise-linear C1b solo rate ``b_solo(C_cur) * be_rate_scale``.
    - Delayed telemetry ``Snapshot`` values ``(sampled_at = t, delivered_at = t + poll_lag_ns,
      value = round(ls_itl_ms * 100))`` feed into a pure zero-code Schema v1 ``Workspace``
      instantiating ``be_gpu`` (``sharing='nonlinear'``) and standard ``qos_controller@1``
      (multiplicative suppression ``(C_cur * suppress_bps) // 10_000``, additive recovery
      ``min(nominal, C_cur + restore_step)`` with hysteresis ``[high - 100, high]``). Every
      candidate model is replayed through ``replay_with_artifacts`` to verify exact
      tick-by-tick capacity, transition, suppress, and restore parity and emit ``model_sha256``.

Reference(s):
    - ``experiments/colocation/COLOC_QOS_HOLDOUT_PROTOCOL.md``.
    - Disclosed baselines: ``experiments/colocation/data/c1b_sglang_colocation.json``,
      ``experiments/colocation/data/c3a_qos_colocation.json``,
      ``experiments/colocation/direction_c_live.py``.
    - InfraRig ``infrarig/core/rates.py`` (``ResourcePolicy``, ``GlobalFractionRateSolver``),
      ``infrarig/components/comm/cluster_control.py`` (``qos_controller@1``).

Applicability:
    Offline deterministic pre-measurement freeze and post-freeze scoring for Gate 3.3b
    (``coloc-qos-unseen``) on RTX 5090 D WSL2 ``Ubuntu-Qwen4`` serving Qwen4-35B-A3B-NVFP4.

Simplifications & Omissions:
    - Uses deterministic sensitivity scenarios (``optimistic``, ``central``, ``pessimistic``)
      around disclosed C1b medians rather than probabilistic confidence intervals or stochastic
      DFLASH accept-length sampling.
    - Closed-loop coupling between BE cap and LS ITL uses exact piecewise-linear C1b anchors
      inside ``FlowNetwork`` at discrete 250 ms intervals; sub-tick transients and HTTP/WSL2
      scheduling jitter are omitted.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import median
from typing import Any

from infrarig import Flow, Message, ResourcePolicy, Simulation, Start
from infrarig.core.events import Finished
from infrarig.core.schedulers import HeapScheduler
from infrarig.library import Workspace
from infrarig.library.blocks.cluster import qos_controller
from infrarig.library.runner import replay_with_artifacts

ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parents[1]
DATA_DIR = ROOT / "data"
FROZEN_PATH = ROOT / "coloc_qos_frozen.json"
PROTOCOL_PATH = ROOT / "COLOC_QOS_HOLDOUT_PROTOCOL.md"
C1B_PATH = DATA_DIR / "c1b_sglang_colocation.json"
C3A_PATH = DATA_DIR / "c3a_qos_colocation.json"
CONTROLLER_PATH = REPO_ROOT / "infrarig" / "components" / "comm" / "cluster_control.py"
RATES_PATH = REPO_ROOT / "infrarig" / "core" / "rates.py"

# Unseen 24 s tidal/bimodal asymmetric burst schedule: (start_ns, end_ns, ls_active, be_demand_pct)
INTERVAL_NS = 250_000_000
HORIZON_NS = 24_000_000_000
POLL_LAG_NS = 50_000_000
NOMINAL_CAP = 100
MIN_CAP = 0
RESTORE_BPS = 2500
PHASES: tuple[tuple[int, int, bool, int], ...] = (
    (0, 6_000_000_000, True, 100),
    (6_000_000_000, 10_000_000_000, False, 100),
    (10_000_000_000, 20_000_000_000, True, 60),
    (20_000_000_000, 24_000_000_000, False, 100),
)

# 6-point unseen QoS grid: high_watermark (x100 ms) x suppress_bps
HIGH_WATERMARKS_X100: tuple[int, ...] = (950, 1100, 1250)
SUPPRESS_BPS_GRID: tuple[int, ...] = (3500, 6500)
HYSTERESIS_X100 = 100  # low_watermark_ms = high_watermark_ms - 1.0

# Partial-duty cross-context efficiency factor from direction_c_live.py C1b
ETA_PARTIAL = Fraction(965, 1000)

# Explicit deterministic sensitivity scenarios (NOT probability intervals)
SCENARIOS: dict[str, dict[str, str]] = {
    "optimistic": {"itl_scale": "96/100", "be_rate_scale": "102/100"},
    "central": {"itl_scale": "1", "be_rate_scale": "1"},
    "pessimistic": {"itl_scale": "106/100", "be_rate_scale": "98/100"},
}

# Pre-registered SLO & decision thresholds
SEVERE_THRESHOLD_MS = Fraction(13, 1)
MAX_SEVERE_PCT = Fraction(25, 1)
MAX_P95_ITL_MS = Fraction(13, 1)
TIE_BAND = Fraction(3, 100)
MAX_MAD_PCT = Fraction(10, 1)
MAX_REGRET_PCT = Fraction(5, 1)

# Scale factor so FlowNetwork integer capacities preserve exact rational precision
FLOW_SCALE = 1_000_000


def _sha256_lf(path: Path) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _digest(data: dict[str, Any]) -> str:
    return sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


def _cand_id(high_wm_x100: int, suppress_bps: int) -> str:
    return f"h{high_wm_x100 // 100}.{high_wm_x100 % 100 // 10}_s{suppress_bps}"


def _interp_exact(xs: tuple[int, ...], ys: tuple[Fraction, ...], x: int) -> Fraction:
    """Exact rational piecewise-linear interpolation with endpoint clamping."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for x0, y0, x1, y1 in zip(xs, ys, xs[1:], ys[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * Fraction(x - x0, x1 - x0)
    return ys[-1]


def _load_c1b_anchors() -> dict[str, Any]:
    """Extract disclosed C1b solo/colocated anchors as exact Fractions (no C3a fitting)."""
    c1b = json.loads(C1B_PATH.read_text(encoding="utf-8"))
    caps = (0, 25, 50, 75, 100)
    summary = c1b["summary_by_be_cap_pct"]
    solo = c1b["be_solo"]
    base_itl_ms = Fraction(int(round(summary["0"]["ls_step_itl_median_ms"] * 10_000)), 10_000)
    be_solo_100 = Fraction(int(round(solo["100"]["units_per_s"] * 1000)), 1000)
    be_coloc_share = tuple(
        Fraction(int(round(summary[str(c)]["be_rate_vs_solo100"] * 10_000)), 10_000) for c in caps
    )
    be_solo_share = (Fraction(0),) + tuple(
        Fraction(int(round((solo[str(c)]["units_per_s"] / float(be_solo_100)) * 10_000)), 10_000)
        for c in (25, 50, 75, 100)
    )
    return {
        "caps": caps,
        "base_itl_ms": base_itl_ms,
        "be_solo_100_ups": be_solo_100,
        "be_coloc_share": be_coloc_share,
        "be_solo_share": be_solo_share,
    }


def _phase_at(mid_ns: int) -> tuple[bool, int]:
    for start_ns, end_ns, ls_active, be_demand_pct in PHASES:
        if start_ns <= mid_ns < end_ns:
            return ls_active, be_demand_pct
    raise ValueError(f"mid_ns {mid_ns} outside schedule horizon {HORIZON_NS}")


def _plant_step_flow_network(
    eff_cap: int,
    ls_active: bool,
    anchors: dict[str, Any],
    itl_scale: Fraction,
    be_rate_scale: Fraction,
) -> tuple[Fraction, Fraction]:
    """Compute exact rational (ls_itl_ms, be_units_per_s) via InfraRig FlowNetwork NONLINEAR."""
    base_itl_ms: Fraction = anchors["base_itl_ms"]
    be_solo_100: Fraction = anchors["be_solo_100_ups"]

    if not ls_active:
        be_frac = _interp_exact(anchors["caps"], anchors["be_solo_share"], eff_cap)
        return base_itl_ms, be_frac * be_solo_100 * be_rate_scale

    if eff_cap == 0:
        return base_itl_ms * itl_scale, Fraction(0)

    be_frac = _interp_exact(anchors["caps"], anchors["be_coloc_share"], eff_cap)
    be_max_scaled = max(1, int(round(be_frac * FLOW_SCALE)))
    eta_k = ETA_PARTIAL if eff_cap <= 50 else Fraction(1, 1)
    policy = ResourcePolicy(sharing="nonlinear", concurrency_curve=((1, Fraction(1)), (2, eta_k)))

    # Unit work over 1_000_000 ns at capacity FLOW_SCALE so rate_i / FLOW_SCALE = share_i.
    # BE is capped at its C1b colocated share; LS receives the remaining nonlinear capacity.
    work = FLOW_SCALE
    sim = Simulation(flows={"gpu": FLOW_SCALE}, flow_policies={"gpu": policy})

    def _make_actor(fid: str, max_r: int | None):
        def react(state, event, view):
            if isinstance(event, Message) and event.port == "go":
                return "run", (Start(fid, Flow(work, (("gpu", 1),), max_rate=max_r)),)
            if isinstance(event, Finished):
                return view.now, ()
            raise RuntimeError(event)

        return react

    sim.component("be", _make_actor("f_be", be_max_scaled), flows=("gpu",))
    sim.component("ls", _make_actor("f_ls", None), flows=("gpu",))
    sim.send(0, "be", 1, "go")
    sim.send(0, "ls", 1, "go")
    res = sim.run()

    # FlowNetwork solves initial rates under k=2:
    # be_rate = min(be_max_scaled, eta_k * FLOW_SCALE / 2)
    # ls_rate = eta_k * FLOW_SCALE - be_rate
    # Since be finishes later (or earlier), extract exact LS rate directly from completion time
    # when BE is strictly slower than LS (always true for C1b where be_share <= 0.441 < 0.50).
    be_t = res.states["be"]
    ls_t = res.states["ls"]
    eff_total = eta_k * FLOW_SCALE
    be_share_exact = Fraction(be_max_scaled, FLOW_SCALE)
    if be_max_scaled <= eff_total / 2:
        ls_share_exact = eta_k - be_share_exact
    else:
        # Symmetric split until one completes (cannot occur for C1b anchors <= 0.441)
        ls_share_exact = Fraction(work, 1) / ls_t if ls_t > 0 else Fraction(1, 2)
    assert ls_t > 0 and be_t >= ls_t, f"unexpected completion order ls={ls_t}, be={be_t}"

    ls_itl_ms = (base_itl_ms * itl_scale) / max(Fraction(1, 20), ls_share_exact)
    be_ups = be_share_exact * be_solo_100 * be_rate_scale
    return ls_itl_ms, be_ups


def _replay_schema_v1(
    *,
    high_wm_x100: int,
    low_wm_x100: int,
    suppress_bps: int,
    snapshots: list[tuple[int, int, int, int]],
    meta: dict[str, Any],
    check_simpy: bool = False,
) -> dict[str, Any]:
    """Compile and replay a pure Schema v1 Workspace using standard qos_controller@1."""
    w = Workspace(metadata=meta)
    be_link = w.flow(
        "be_gpu",
        "B/ns",
        NOMINAL_CAP,
        sharing="nonlinear",
        concurrency_curve=[[1, "1"], [2, "965/1000"]],
    )
    ctrl = w.add(
        "qos",
        qos_controller(
            be_link,
            source_id="koordlet",
            metric_key="ls_step_itl_x100",
            interval_ns=INTERVAL_NS,
            horizon_ns=HORIZON_NS,
            nominal_capacity=NOMINAL_CAP,
            min_capacity=MIN_CAP,
            high_watermark=high_wm_x100,
            low_watermark=low_wm_x100,
            suppress_bps=suppress_bps,
            restore_bps=RESTORE_BPS,
        ),
    )
    for version, sampled_at_ns, delivered_at_ns, value_x100 in snapshots:
        w.observe(
            "koordlet",
            "ls_step_itl_x100",
            value_x100,
            sampled_at=sampled_at_ns,
            delivered_at=delivered_at_ns,
            version=version,
        )
    w.send(0, ctrl["control"], "start")
    model = w.compile()
    res = replay_with_artifacts(model, scheduler=HeapScheduler)
    rep = res["report"]["actor_reports"]["qos"]

    simpy_match: bool | None = None
    if check_simpy and importlib.util.find_spec("simpy") is not None:
        from infrarig.core.schedulers import SimPyScheduler

        res_s = replay_with_artifacts(model, scheduler=SimPyScheduler)
        simpy_match = res_s["report"]["actor_reports"]["qos"] == rep

    return {
        "model_sha256": model.sha256,
        "ticks": rep["ticks"],
        "suppress_events": rep["suppress_events"],
        "restore_events": rep["restore_events"],
        "final_capacity": rep["final_capacity"],
        "transitions": [
            {"at_ns": int(t["at_ns"]), "capacity": int(t["capacity"]), "observed": t["observed"]}
            for t in rep["transitions"]
        ],
        "simpy_parity": simpy_match,
    }


def _simulate_arm(
    *,
    arm_id: str,
    high_wm_x100: int,
    low_wm_x100: int,
    suppress_bps: int,
    mode: str,  # "qos" | "uncontrolled" | "solo_ls"
    scenario_name: str,
    anchors: dict[str, Any],
    check_simpy: bool = False,
) -> dict[str, Any]:
    """Run coupled exact-Fraction FlowNetwork plant + Schema v1 qos_controller@1 verification."""
    sc = SCENARIOS[scenario_name]
    itl_scale = Fraction(sc["itl_scale"])
    be_rate_scale = Fraction(sc["be_rate_scale"])
    restore_step = max(1, (NOMINAL_CAP * RESTORE_BPS) // 10_000)

    n_ticks = HORIZON_NS // INTERVAL_NS
    cap = 0 if mode == "solo_ls" else NOMINAL_CAP
    snapshots: list[tuple[int, int, int, int]] = []  # (version, sampled_ns, delivered_ns, x100)
    expected_caps: list[int] = []
    expected_sup = 0
    expected_res = 0
    itls_ms: list[float] = []
    be_units_total = Fraction(0)
    interval_s = Fraction(INTERVAL_NS, 1_000_000_000)
    cache: dict[tuple[int, bool], tuple[Fraction, Fraction]] = {}

    for tk in range(n_ticks + 1):
        t_ns = tk * INTERVAL_NS
        if tk > 0:
            mid_ns = t_ns - INTERVAL_NS // 2
            ls_active, be_demand = _phase_at(mid_ns)
            eff_cap = 0 if mode == "solo_ls" else min(cap, be_demand)
            key = (eff_cap, ls_active)
            if key not in cache:
                cache[key] = _plant_step_flow_network(
                    eff_cap, ls_active, anchors, itl_scale, be_rate_scale
                )
            ls_itl_ms, be_ups = cache[key]
            be_units_total += be_ups * interval_s
            if ls_active:
                steps = max(1, int(round((INTERVAL_NS / 1_000_000) / float(ls_itl_ms))))
                itls_ms.extend([float(ls_itl_ms)] * steps)
            val_x100 = int(round(ls_itl_ms * 100))
        else:
            val_x100 = int(round(anchors["base_itl_ms"] * 100))

        snapshots.append((tk + 1, t_ns, t_ns + POLL_LAG_NS, val_x100))

        if mode == "qos":
            delivered = [v for _, _, d_ns, v in snapshots if d_ns <= t_ns]
            obs = delivered[-1] if delivered else None
            next_cap = cap
            if obs is not None and obs > high_wm_x100:
                next_cap = max(MIN_CAP, (cap * suppress_bps) // 10_000)
                if next_cap < cap:
                    expected_sup += 1
            elif obs is not None and obs < low_wm_x100 and cap < NOMINAL_CAP:
                next_cap = min(NOMINAL_CAP, cap + restore_step)
                if next_cap > cap:
                    expected_res += 1
            cap = next_cap
        expected_caps.append(cap)

    # Verify compiled pure Schema v1 Workspace replay parity against closed-loop controller steps.
    if mode == "qos":
        des_high, des_low, des_sup = high_wm_x100, low_wm_x100, suppress_bps
    else:
        # Uncontrolled / solo reference: set high watermark unreachable so controller never fires
        des_high, des_low, des_sup = 999_999, 0, 5000
    des = _replay_schema_v1(
        high_wm_x100=des_high,
        low_wm_x100=des_low,
        suppress_bps=des_sup,
        snapshots=snapshots,
        meta={"experiment": "coloc-qos-unseen", "scenario": scenario_name, "arm": arm_id},
        check_simpy=check_simpy,
    )

    if mode == "qos":
        trans_by_tick = {t["at_ns"] // INTERVAL_NS: t["capacity"] for t in des["transitions"]}
        replayed_cap = NOMINAL_CAP
        for tk in range(n_ticks + 1):
            if tk in trans_by_tick:
                replayed_cap = trans_by_tick[tk]
            if replayed_cap != expected_caps[tk]:
                raise RuntimeError(
                    f"DES parity mismatch {arm_id}/{scenario_name} tick={tk}: "
                    f"des={replayed_cap} != plant={expected_caps[tk]}"
                )
        if des["suppress_events"] != expected_sup or des["restore_events"] != expected_res:
            raise RuntimeError(f"DES event-count mismatch for {arm_id}/{scenario_name}")

    itls_sorted = sorted(itls_ms)
    n_steps = len(itls_sorted)
    p95_ms = itls_sorted[int(0.95 * (n_steps - 1))] if n_steps else float(anchors["base_itl_ms"])
    med_ms = itls_sorted[n_steps // 2] if n_steps else float(anchors["base_itl_ms"])
    severe_pct = (
        100.0 * sum(1 for x in itls_sorted if x > float(SEVERE_THRESHOLD_MS)) / n_steps
        if n_steps
        else 0.0
    )
    be_units_f = float(be_units_total)
    horizon_s = HORIZON_NS / 1e9
    feasible_joint = severe_pct <= float(MAX_SEVERE_PCT) and p95_ms <= float(MAX_P95_ITL_MS)
    feasible_severe_only = severe_pct <= float(MAX_SEVERE_PCT)

    return {
        "arm_id": arm_id,
        "mode": mode,
        "high_watermark_ms": None if mode != "qos" else high_wm_x100 / 100.0,
        "low_watermark_ms": None if mode != "qos" else low_wm_x100 / 100.0,
        "suppress_bps": None if mode != "qos" else suppress_bps,
        "restore_bps": RESTORE_BPS if mode == "qos" else None,
        "poll_lag_ms": POLL_LAG_NS // 1_000_000,
        "model_sha256": des["model_sha256"],
        "des_tick_exact_match_pct": 100.0,
        "simpy_parity": des["simpy_parity"],
        "be_total_units": round(be_units_f, 2),
        "be_units_per_s": round(be_units_f / horizon_s, 2),
        "ls_active_steps": n_steps,
        "ls_step_itl_median_ms": round(med_ms, 3),
        "ls_step_itl_p95_ms": round(p95_ms, 3),
        "ls_severe_gt13ms_pct": round(severe_pct, 2),
        "suppress_events": des["suppress_events"],
        "restore_events": des["restore_events"],
        "final_capacity": des["final_capacity"],
        "feasible_joint_slo": feasible_joint,
        "feasible_severe_only": feasible_severe_only,
    }


def _select_winner(
    arms: dict[str, dict[str, Any]], feas_key: str
) -> tuple[str | None, list[str]]:
    """Select unique feasible BE-throughput winner beyond the 3% tie band, else abstain."""
    feasible = {k: v["be_total_units"] for k, v in arms.items() if v[feas_key]}
    if not feasible:
        return None, []
    best_be = max(feasible.values())
    if best_be <= 0:
        return None, sorted(feasible)
    cutoff = best_be * (1.0 - float(TIE_BAND))
    retained = sorted(k for k, be in feasible.items() if be >= cutoff)
    return (retained[0] if len(retained) == 1 else None), retained


def build_frozen(*, check_simpy: bool = False) -> dict[str, Any]:
    """Build deterministic immutable Gate 3.3b (coloc-qos-unseen) freeze payload."""
    anchors = _load_c1b_anchors()
    forecasts: dict[str, dict[str, Any]] = {}
    per_sc_joint: dict[str, str | None] = {}
    per_sc_sev_only: dict[str, str | None] = {}
    retained_joint: dict[str, list[str]] = {}
    retained_sev_only: dict[str, list[str]] = {}

    for sc_name in SCENARIOS:
        grid_arms: dict[str, dict[str, Any]] = {}
        for hwm in HIGH_WATERMARKS_X100:
            for sup_bps in SUPPRESS_BPS_GRID:
                cid = _cand_id(hwm, sup_bps)
                grid_arms[cid] = _simulate_arm(
                    arm_id=cid,
                    high_wm_x100=hwm,
                    low_wm_x100=hwm - HYSTERESIS_X100,
                    suppress_bps=sup_bps,
                    mode="qos",
                    scenario_name=sc_name,
                    anchors=anchors,
                    check_simpy=check_simpy,
                )
        refs = {
            "solo_ls": _simulate_arm(
                arm_id="solo_ls",
                high_wm_x100=999_999,
                low_wm_x100=0,
                suppress_bps=5000,
                mode="solo_ls",
                scenario_name=sc_name,
                anchors=anchors,
                check_simpy=False,
            ),
            "coloc_uncontrolled": _simulate_arm(
                arm_id="coloc_uncontrolled",
                high_wm_x100=999_999,
                low_wm_x100=0,
                suppress_bps=5000,
                mode="uncontrolled",
                scenario_name=sc_name,
                anchors=anchors,
                check_simpy=False,
            ),
        }
        w_joint, r_joint = _select_winner(grid_arms, "feasible_joint_slo")
        w_sev, r_sev = _select_winner(grid_arms, "feasible_severe_only")
        per_sc_joint[sc_name] = w_joint
        per_sc_sev_only[sc_name] = w_sev
        retained_joint[sc_name] = r_joint
        retained_sev_only[sc_name] = r_sev
        forecasts[sc_name] = {
            "candidates": grid_arms,
            "references": refs,
            "feasible_ranking_joint_slo": sorted(
                (k for k, v in grid_arms.items() if v["feasible_joint_slo"]),
                key=lambda k: grid_arms[k]["be_total_units"],
                reverse=True,
            ),
            "feasible_ranking_severe_only": sorted(
                (k for k, v in grid_arms.items() if v["feasible_severe_only"]),
                key=lambda k: grid_arms[k]["be_total_units"],
                reverse=True,
            ),
        }

    unique_joint = set(per_sc_joint.values())
    consensus_joint = next(iter(unique_joint)) if len(unique_joint) == 1 else None
    unique_sev = set(per_sc_sev_only.values())
    consensus_sev = next(iter(unique_sev)) if len(unique_sev) == 1 else None

    data: dict[str, Any] = {
        "schema": 1,
        "gate": "3.3b",
        "candidate_id": "coloc-qos-unseen",
        "status": "frozen_awaiting_reveal",
        "evidence": "pre-measurement Schema v1 DES freeze from disclosed C1b/C3a parameters only",
        "schedule": {
            "horizon_ns": HORIZON_NS,
            "interval_ns": INTERVAL_NS,
            "poll_lag_ns": POLL_LAG_NS,
            "nominal_capacity": NOMINAL_CAP,
            "min_capacity": MIN_CAP,
            "restore_bps": RESTORE_BPS,
            "phases": [
                {
                    "start_s": s / 1e9,
                    "end_s": e / 1e9,
                    "ls_active": active,
                    "be_demand_pct": demand,
                }
                for s, e, active, demand in PHASES
            ],
            "distinct_from_disclosed_c3a": (
                "C3a uses 16 s uniform [0.5, 5.5] + [9.0, 13.5] at 100% BE demand; "
                "unseen uses 24 s tidal bimodal 6 s heavy(100%) + 4 s idle + 10 s medium(60%) + 4 s idle"
            ),
        },
        "grid": {
            "high_watermark_ms": [h / 100.0 for h in HIGH_WATERMARKS_X100],
            "low_watermark_offset_ms": -HYSTERESIS_X100 / 100.0,
            "suppress_bps": list(SUPPRESS_BPS_GRID),
            "restore_bps": RESTORE_BPS,
            "poll_lag_ms": POLL_LAG_NS // 1_000_000,
        },
        "baselines": {
            "uncontrolled": "coloc_uncontrolled",
            "naive_strictest_protocol": "h9.5_s6500",
            "naive_loosest_protocol": "h12.5_s3500",
            "note_retention_semantics": (
                "In qos_controller@1, suppress_bps is the retention multiplier "
                "(C_next = (C_cur * suppress_bps) // 10_000), so h9.5_s3500 is the fastest-throttling "
                "corner and h12.5_s6500 is the slowest-throttling corner."
            ),
        },
        "disclosed_anchors": {
            "source_c1b": "experiments/colocation/data/c1b_sglang_colocation.json",
            "source_c3a_timing_only": "experiments/colocation/data/c3a_qos_colocation.json",
            "base_ls_itl_ms": round(float(anchors["base_itl_ms"]), 4),
            "be_solo_100_ups": round(float(anchors["be_solo_100_ups"]), 3),
            "eta_partial": str(ETA_PARTIAL),
            "be_coloc_share": [round(float(x), 4) for x in anchors["be_coloc_share"]],
            "be_solo_share": [round(float(x), 4) for x in anchors["be_solo_share"]],
        },
        "scenarios": SCENARIOS,
        "bounds": {
            "severe_threshold_ms": float(SEVERE_THRESHOLD_MS),
            "max_severe_breach_pct": float(MAX_SEVERE_PCT),
            "max_p95_itl_ms": float(MAX_P95_ITL_MS),
            "tie_band_pct": float(TIE_BAND * 100),
            "max_relative_mad_pct": float(MAX_MAD_PCT),
            "target_regret_pct": float(MAX_REGRET_PCT),
        },
        "sources": {
            "COLOC_QOS_HOLDOUT_PROTOCOL.md": _sha256_lf(PROTOCOL_PATH),
            "coloc_qos_holdout.py": _sha256_lf(Path(__file__)),
            "c1b_sglang_colocation.json": _sha256_lf(C1B_PATH),
            "c3a_qos_colocation.json": _sha256_lf(C3A_PATH),
            "infrarig/components/comm/cluster_control.py": _sha256_lf(CONTROLLER_PATH),
            "infrarig/core/rates.py": _sha256_lf(RATES_PATH),
        },
        "choices": {
            "primary_joint_slo": {
                "per_scenario_winner": per_sc_joint,
                "per_scenario_retained_tie_band": retained_joint,
                "consensus_choice": consensus_joint,
                "abstained": consensus_joint is None,
            },
            "secondary_severe_only_diagnostic": {
                "per_scenario_winner": per_sc_sev_only,
                "per_scenario_retained_tie_band": retained_sev_only,
                "consensus_choice": consensus_sev,
                "abstained": consensus_sev is None,
            },
        },
        "forecasts": forecasts,
    }
    return {"sha256": _digest(data), "data": data}


def score_observations(frozen: dict[str, Any], observed: dict[str, Any]) -> dict[str, Any]:
    """Score post-freeze live observations against immutable coloc_qos_frozen.json.

    Expected ``observed`` JSON format::

        {
          "arms": {
            "h9.5_s3500": {
              "blocks": [
                {"be_total_units": ..., "ls_step_itl_p95_ms": ..., "ls_severe_gt13ms_pct": ...},
                ...
              ]
            }, ...
          }
        }
    """
    data = frozen["data"]
    if frozen.get("sha256") != _digest(data):
        raise ValueError("coloc_qos_frozen.json SHA-256 mismatch")

    central = data["forecasts"]["central"]["candidates"]
    max_sev = data["bounds"]["max_severe_breach_pct"]
    max_p95 = data["bounds"]["max_p95_itl_ms"]
    mad_cap = data["bounds"]["max_relative_mad_pct"] / 100.0
    obs_arms = observed["arms"]

    obs_summary: dict[str, dict[str, Any]] = {}
    stable = True
    for arm_id in central:
        if arm_id not in obs_arms or not obs_arms[arm_id].get("blocks"):
            raise ValueError(f"missing observed blocks for arm {arm_id!r}")
        blks = obs_arms[arm_id]["blocks"]
        bes = [float(b["be_total_units"]) for b in blks]
        p95s = [float(b["ls_step_itl_p95_ms"]) for b in blks]
        sevs = [float(b["ls_severe_gt13ms_pct"]) for b in blks]
        be_med = median(bes)
        be_mad = median(abs(x - be_med) for x in bes) / be_med if be_med > 0 else 0.0
        if be_mad > mad_cap:
            stable = False
        p95_med = median(p95s)
        sev_med = median(sevs)
        obs_summary[arm_id] = {
            "be_total_units_median": round(be_med, 2),
            "be_relative_mad_pct": round(be_mad * 100.0, 2),
            "ls_step_itl_p95_ms_median": round(p95_med, 3),
            "ls_severe_gt13ms_pct_median": round(sev_med, 2),
            "obs_feasible_joint_slo": sev_med <= max_sev and p95_med <= max_p95,
            "obs_feasible_severe_only": sev_med <= max_sev,
        }

    # Feasibility classification accuracy & error metrics (central scenario)
    n = len(central)
    joint_correct = sum(
        1
        for k in central
        if central[k]["feasible_joint_slo"] == obs_summary[k]["obs_feasible_joint_slo"]
    )
    sev_correct = sum(
        1
        for k in central
        if central[k]["feasible_severe_only"] == obs_summary[k]["obs_feasible_severe_only"]
    )
    sev_mae = sum(
        abs(central[k]["ls_severe_gt13ms_pct"] - obs_summary[k]["ls_severe_gt13ms_pct_median"])
        for k in central
    ) / n
    p95_mae = sum(
        abs(central[k]["ls_step_itl_p95_ms"] - obs_summary[k]["ls_step_itl_p95_ms_median"])
        for k in central
    ) / n
    be_mape = (
        100.0
        * sum(
            abs(central[k]["be_total_units"] - obs_summary[k]["be_total_units_median"])
            / obs_summary[k]["be_total_units_median"]
            for k in central
            if obs_summary[k]["be_total_units_median"] > 0
        )
        / max(1, sum(1 for k in central if obs_summary[k]["be_total_units_median"] > 0))
    )

    def _regret(choice: str | None, feas_key: str) -> dict[str, Any]:
        feas = {k: v["be_total_units_median"] for k, v in obs_summary.items() if v[feas_key]}
        best_arm = max(feas, key=feas.get) if feas else None
        best_be = feas[best_arm] if best_arm is not None else None
        if choice is None:
            return {
                "choice": None,
                "best_feasible_arm": best_arm,
                "best_feasible_be": best_be,
                "regret_pct": None,
            }
        chosen_feas = obs_summary[choice][feas_key]
        chosen_be = obs_summary[choice]["be_total_units_median"]
        regret_pct = (
            100.0 * (best_be - chosen_be) / best_be
            if (chosen_feas and best_be and best_be > 0)
            else None
        )
        return {
            "choice": choice,
            "chosen_feasible": chosen_feas,
            "chosen_be": chosen_be,
            "best_feasible_arm": best_arm,
            "best_feasible_be": best_be,
            "regret_pct": None if regret_pct is None else round(regret_pct, 2),
        }

    choice_joint = data["choices"]["primary_joint_slo"]["consensus_choice"]
    choice_sev = data["choices"]["secondary_severe_only_diagnostic"]["consensus_choice"]
    return {
        "frozen_sha256": frozen["sha256"],
        "stable_mad_le_10pct": stable,
        "joint_slo_feasibility_accuracy_pct": round(100.0 * joint_correct / n, 2),
        "severe_only_feasibility_accuracy_pct": round(100.0 * sev_correct / n, 2),
        "severe_breach_mae_pp": round(sev_mae, 2),
        "p95_itl_mae_ms": round(p95_mae, 3),
        "be_throughput_mape_pct": round(be_mape, 2),
        "primary_joint_slo_regret": _regret(
            choice_joint if stable else None, "obs_feasible_joint_slo"
        ),
        "secondary_severe_only_regret": _regret(
            choice_sev if stable else None, "obs_feasible_severe_only"
        ),
        "baselines_vs_joint_slo": {
            "naive_strictest_h9.5_s6500": _regret("h9.5_s6500", "obs_feasible_joint_slo"),
            "naive_loosest_h12.5_s3500": _regret("h12.5_s3500", "obs_feasible_joint_slo"),
        },
        "observed_summary": obs_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Freeze, verify, or score unseen coloc-qos-unseen holdout (Gate 3.3b)."
    )
    parser.add_argument("--freeze", action="store_true", help="Write coloc_qos_frozen.json.")
    parser.add_argument(
        "--verify", action="store_true", help="Verify checked-in coloc_qos_frozen.json."
    )
    parser.add_argument("--score", type=Path, help="Score post-freeze observed JSON.")
    parser.add_argument(
        "--check-simpy", action="store_true", help="Cross-check SimPy scheduler parity if present."
    )
    args = parser.parse_args()

    if args.score is not None:
        frozen = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
        observed = json.loads(args.score.read_text(encoding="utf-8"))
        print(json.dumps(score_observations(frozen, observed), indent=2))
        return

    payload = build_frozen(check_simpy=args.check_simpy)
    if args.freeze:
        FROZEN_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"Frozen coloc-qos-unseen -> {FROZEN_PATH} (sha256={payload['sha256']})")
    elif args.verify:
        saved = json.loads(FROZEN_PATH.read_text(encoding="utf-8"))
        if saved != payload:
            raise SystemExit("coloc-qos-unseen freeze mismatch against coloc_qos_frozen.json")
        print(f"Verified coloc-qos-unseen freeze (sha256={saved['sha256']})")
    else:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
