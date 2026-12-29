"""Layer 2 cross-model migration auditor and heterogeneous research study runner.

Mathematical Model:
    1. Memory Regime & Delta Accounting (``audit_model_migration``):
       For source profile ``S`` and target profile ``T``, computes exact per-rank
       weight, KV-pool, recurrent-state, runtime, and scratchpad footprints via
       ``derive_layer_params()`` and ``estimate_memory_budget()``. Capacity regime
       classifies each profile against usable memory ``C_usable`` and watermark
       ``w_bps`` as ``"overflow"`` (``total_required > C_usable``),
       ``"high_watermark"`` (``utilization_bps >= w_bps``), ``"safe"``, or
       ``"unbounded"`` (when device capacity is unspecified).

    2. Four-Tier Structural Operator Migration Coverage:
       Partitions derived operator specs by structural family key:
           family_key(op_kind, sig) = ("gqa_attention", "indexer")  if op_kind == "gqa_attention" and include_pv == 0
                                    = ("gqa_attention", "full")     if op_kind == "gqa_attention" and include_pv == 1
                                    = (op_kind, "default")          otherwise.
       Each target role is classified in strict precedence order:
       - ``"exact_calibrated"``: exact match in ``CalibrationStore`` for
         ``(hardware_id, backend, op_kind, signature)``; also runs
         ``evaluate_calibration_diagnostics()`` and checks whether reference
         prefill/decode points lie inside the measured envelope.
       - ``"same_family_extrapolated"``: source contains the same ``family_key``
         (preferring identical ``role`` name when present) with matching precision
         bitwidths and compute keys, differing only in geometry.
       - ``"quant_or_backend_changed"``: source contains the same ``family_key``
         but bitwidths or compute keys changed (invalidating empirical efficiency
         reuse).
       - ``"unseen_operator_family"``: ``family_key`` is absent from source.

    3. Roofline-Weighted Microbenchmark Prioritization:
       For each target role ``r`` with depth ``L_r``, computes exact single-layer
       100% theoretical roofline solo time ``t_roof(r, p) * L_r`` at prefill and
       decode reference points using ``_single_layer_roofline_ns()``. Roles with
       ``token_mode == "active_seqs"`` (such as ``lm_head``) evaluate prefill at
       ``tokens = 1`` rather than ``ref_prefill_tokens``. Relative shares are:
           share_phase(r) = T_r(phase) / sum_j T_j(phase),
           max_roofline_share(r) = max(share_prefill(r), share_decode(r)).
       Uncalibrated roles rank by ``(-max_roofline_share, role)`` alongside
       task counts and sample task IDs from ``build_bench_plan()``.

    4. Heterogeneous Study Orchestration & Auto Decision-Regret Span (``run_research_study``):
       Compiles each ``VariantSpec.build_model(scenario)`` into a Schema v1
       ``Model``, memoizes replay artifacts strictly by canonical ``model.sha256``,
       preserves exact ``int``/``Fraction`` metrics into Layer 1 three-valued
       constraints and Pareto/shortlist kernels, computes structural
       ``model_diff()`` against ``baseline_id``, and detects bottleneck shifts.
       When ``decision_regret_span is None`` and surviving hypotheses predict
       ``>= 2`` distinct evaluated variants, computes:
           R_span = max_{s} max_{a, b} |z(a, s) - z(b, s)| / max(|min(z(a, s), z(b, s))|, 1e-12),
       returning ``1.0`` if any referenced decision is non-feasible in a scenario,
       and otherwise falling back to finite ``shortlist["worst_case_regret"]`` or ``0.0``.

Reference(s):
    docs/zh/ARCHITECTURE_V03B.md (Sections 4.2, 4.3, and 5),
    docs/zh/ARCHITECTURE_V03A.md,
    infrarig/analysis/research.py (Layer 1 contract),
    infrarig/library/arch.py,
    infrarig/library/calibration.py, and
    infrarig/library/dse.py.

Applicability:
    Pure Python standard library Layer 2 migration auditing and multi-variant
    heterogeneous study orchestration across GPU, NPU, and TPU ``DeviceSpec``
    models (with optional lazy ``SimPyScheduler`` parity checks when
    ``verify_simpy_sample > 0``). All outputs serialize strictly under
    ``json.dumps(..., sort_keys=True, allow_nan=False)``.

Simplifications & Omissions:
    - Operator roofline prioritization assumes additive sequential layer times
      and omits inter-operator fusion, L2 residency carryover, and communication
      overlap when ranking missing microbenchmark roles.
    - Reference-envelope checks use axis-aligned min/max bounding intervals per
      phase rather than convex hulls over ``(tokens, kv_len)``.
    - ``device_from_dict()`` intentionally excludes vendor SKU presets; callers
      supply explicit vendor-neutral compute rates, memory bandwidths, and capacities.
    - Dual-backend ``SimPyScheduler`` parity checks are skipped when a custom
      ``replay_fn`` hook is supplied.
"""

from __future__ import annotations

import itertools
import json
import math
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from infrarig.analysis.dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    _json_number,
    _json_sanitize,
    _record_to_dict,
    _signed_value,
    _validate_finite_real,
    _validate_nonempty_str,
    _validate_nonneg_int,
    _validate_objectives,
    evaluate_constraints,
    select_shortlist,
)
from infrarig.analysis.research import (
    HypothesisSpec,
    ObservationAnchor,
    ProbeCandidate,
    StudyKind,
    build_research_report,
    evaluate_hypotheses,
    model_diff,
    plan_discriminating_probes,
)
from infrarig.analysis.uncertainty import (
    UncertainFactor,
    build_no_prior_scenarios,
    summarize_uncertainty_sensitivity,
)
from infrarig.assembly import Model
from infrarig.components.operators.moe import _expected_active_experts, _expert_cache_hit_rate
from infrarig.core.schedulers import HeapScheduler

from .arch import (
    DraftMemorySpec,
    EfficiencySpec,
    MemoryBudget,
    ModelArch,
    ParallelSpec,
    derive_layer_params,
    derive_operator_specs,
    estimate_memory_budget,
)
from .calibration import (
    CalibrationRecord,
    CalibrationStore,
    _single_layer_roofline_ns,
    build_bench_plan,
    evaluate_calibration_diagnostics,
)
from .dse import (
    _compile_model,
    _infer_fidelity,
    _obj_numeric_equal,
    detect_bottleneck_shifts,
    extract_bottleneck,
)
from .hardware import GPU, NPU, TPU, DeviceSpec, DispatchSpec
from .quant import (
    BF16,
    FP8,
    FP16,
    FP32,
    INT8,
    MXFP4,
    NVFP4,
    W4A16_G128,
    DType,
    QuantPolicy,
    QuantRule,
)
from .runner import replay_with_artifacts
from .workspace import Workspace

_EPS_DENOM = 1e-12
_VALID_STUDY_KINDS = ("migration", "optimization_comparison", "hybrid_diagnosis")
_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2, "info": 3}

_STANDARD_DTYPES: dict[str, DType] = {
    "fp32": FP32,
    "fp16": FP16,
    "bf16": BF16,
    "fp8": FP8,
    "int8": INT8,
    "nvfp4": NVFP4,
    "mxfp4": MXFP4,
    "w4a16_g128": W4A16_G128,
}

_MIGRATION_TIERS = (
    "exact_calibrated",
    "same_family_extrapolated",
    "quant_or_backend_changed",
    "unseen_operator_family",
)


def _require_pos_int(value: Any, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return value


def _require_nonneg_int(value: Any, label: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer, got {value!r}")
    return value


def _optional_pos_int(value: Any, label: str) -> int | None:
    if value is None:
        return None
    return _require_pos_int(value, label)


def _parse_rates_map(raw: Any, label: str) -> dict[str, int]:
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping of precision key to positive int")
    out: dict[str, int] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{label} contains invalid key {k!r}")
        out[k.strip().lower()] = _require_pos_int(v, f"{label}[{k!r}]")
    return out


def _parse_dispatch_spec(raw: Any, default: DispatchSpec) -> DispatchSpec:
    if raw is None:
        return default
    if isinstance(raw, DispatchSpec):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"dispatch_spec must be a mapping, got {type(raw).__name__}")
    mode = str(raw.get("mode", default.mode)).strip()
    if not mode:
        raise ValueError("dispatch_spec.mode must be a non-empty string")
    eager = _require_nonneg_int(
        raw.get("eager_launch_ns", default.eager_launch_ns),
        "dispatch_spec.eager_launch_ns",
    )
    graph = _require_nonneg_int(
        raw.get("graph_launch_ns", default.graph_launch_ns),
        "dispatch_spec.graph_launch_ns",
    )
    return DispatchSpec(mode=mode, eager_launch_ns=eager, graph_launch_ns=graph)


def device_from_dict(data: Mapping[str, Any]) -> DeviceSpec:
    """Load a vendor-neutral ``GPU``, ``NPU``, or ``TPU`` ``DeviceSpec`` from a JSON mapping.

    Mathematical Model:
        Constructs a typed physical accelerator specification parameterized solely by
        caller-supplied reference compute rates ``R_base`` (FLOP/ns), precision peak
        tables ``{k: R_k}`` (yielding exact rational multipliers ``R_k / R_base``),
        primary memory bandwidth ``B_mem`` (B/ns), optional memory capacity (bytes),
        optional copy/SDMA/VMEM tiers, and launch ``DispatchSpec`` latencies.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 5) and
        infrarig/library/hardware/devices.py.

    Applicability:
        CLI and programmatic JSON loading across ``arch_family`` in
        ``{"gpu", "npu", "tpu"}``. Intentionally provides zero vendor SKU presets.

    Simplifications & Omissions:
        Validates positive integer capacities and rates verbatim; does not infer
        undisclosed precision rates beyond each ``DeviceSpec`` class's built-in
        fallback order.
    """
    if not isinstance(data, Mapping):
        raise ValueError(f"device spec must be a mapping, got {type(data).__name__}")
    family = str(data.get("arch_family", "")).strip().lower()
    if family not in ("gpu", "npu", "tpu"):
        raise ValueError(
            f"device arch_family must be one of ('gpu', 'npu', 'tpu'), got {data.get('arch_family')!r}"
        )

    memory = _require_pos_int(data.get("memory"), f"{family}.memory")
    memory_bytes = _optional_pos_int(data.get("memory_bytes"), f"{family}.memory_bytes")

    if family == "gpu":
        default_dispatch = DispatchSpec("cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000)
        return GPU(
            compute=_require_pos_int(data.get("compute"), "gpu.compute"),
            memory=memory,
            compute_rates=_parse_rates_map(data.get("compute_rates"), "gpu.compute_rates"),
            memory_bytes=memory_bytes,
            copy_bw=_optional_pos_int(data.get("copy_bw"), "gpu.copy_bw"),
            dispatch_spec=_parse_dispatch_spec(data.get("dispatch_spec"), default_dispatch),
        )

    if family == "npu":
        default_dispatch = DispatchSpec("acl_graph", eager_launch_ns=6_000, graph_launch_ns=2_500)
        return NPU(
            cube=_require_pos_int(data.get("cube"), "npu.cube"),
            vector=_require_pos_int(data.get("vector"), "npu.vector"),
            memory=memory,
            cube_rates=_parse_rates_map(data.get("cube_rates"), "npu.cube_rates"),
            vector_rates=_parse_rates_map(data.get("vector_rates"), "npu.vector_rates"),
            memory_bytes=memory_bytes,
            sdma_bw=_optional_pos_int(data.get("sdma_bw"), "npu.sdma_bw"),
            dispatch_spec=_parse_dispatch_spec(data.get("dispatch_spec"), default_dispatch),
        )

    # family == "tpu"
    default_dispatch = DispatchSpec("xla_compiled", eager_launch_ns=0, graph_launch_ns=0)
    return TPU(
        mxu=_require_pos_int(data.get("mxu"), "tpu.mxu"),
        vpu=_require_pos_int(data.get("vpu"), "tpu.vpu"),
        memory=memory,
        mxu_rates=_parse_rates_map(data.get("mxu_rates"), "tpu.mxu_rates"),
        vpu_rates=_parse_rates_map(data.get("vpu_rates"), "tpu.vpu_rates"),
        memory_bytes=memory_bytes,
        vmem_bw=_optional_pos_int(data.get("vmem_bw"), "tpu.vmem_bw"),
        vmem_bytes=_optional_pos_int(data.get("vmem_bytes"), "tpu.vmem_bytes"),
        dispatch_spec=_parse_dispatch_spec(data.get("dispatch_spec"), default_dispatch),
    )


def _parse_dtype_entry(raw: Any, label: str) -> DType:
    if isinstance(raw, DType):
        return raw
    if isinstance(raw, str):
        key = raw.strip().lower()
        if key in _STANDARD_DTYPES:
            return _STANDARD_DTYPES[key]
        raise ValueError(
            f"unknown dtype {raw!r} in {label}; expected one of {sorted(_STANDARD_DTYPES)}"
        )
    if isinstance(raw, Mapping):
        name = raw.get("name")
        bits = raw.get("bits")
        compute_key = raw.get("compute_key")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{label}.name must be a non-empty string")
        if bits is None:
            raise ValueError(f"{label}.bits is required")
        if not isinstance(compute_key, str) or not compute_key.strip():
            raise ValueError(f"{label}.compute_key must be a non-empty string")
        return DType(name=name.strip(), bits=bits, compute_key=compute_key.strip())
    raise ValueError(f"invalid dtype entry in {label}: {raw!r}")


def _parse_quant_rule(raw: Any, label: str) -> QuantRule:
    if isinstance(raw, QuantRule):
        return raw
    if isinstance(raw, str):
        dt = _parse_dtype_entry(raw, label)
        if raw.strip().lower() == "w4a16_g128":
            return QuantRule(weight=dt, activation=BF16, compute_key=dt.compute_key)
        return QuantRule(weight=dt, activation=dt, compute_key=dt.compute_key)
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a dtype string or mapping, got {type(raw).__name__}")
    allowed = {"weight", "activation", "compute_key", "qk_compute_key", "pv_compute_key"}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise ValueError(f"{label} contains unknown QuantRule field(s): {sorted(unknown)}")
    return QuantRule(
        weight=_parse_dtype_entry(raw["weight"], f"{label}.weight") if raw.get("weight") is not None else None,
        activation=(
            _parse_dtype_entry(raw["activation"], f"{label}.activation")
            if raw.get("activation") is not None
            else None
        ),
        compute_key=raw.get("compute_key"),
        qk_compute_key=raw.get("qk_compute_key"),
        pv_compute_key=raw.get("pv_compute_key"),
    )


def quant_policy_from_spec(
    spec: str | Mapping[str, Any] | None,
    *,
    hf_config: Mapping[str, Any] | None = None,
) -> QuantPolicy:
    """Construct a ``QuantPolicy`` from a preset name, ``"auto"``, or custom JSON mapping.

    Mathematical Model:
        Maps quantization descriptors onto exact rational bitwidth ``DType`` triples
        ``(weight, activation, kv_cache, recurrent_state)`` plus optional per-scope
        ``QuantRule`` overrides. Weight-only preset ``"w4a16_g128"`` assigns
        ``weight = W4A16_G128`` (``33/8`` bits/elem) and retains ``activation = BF16``
        (``16`` bits/elem). Passing ``None`` or ``"auto"`` delegates to
        ``QuantPolicy.from_hf_config(hf_config)`` when ``hf_config`` is supplied,
        otherwise defaults to BF16/FP32 ``QuantPolicy()``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 5) and infrarig/library/quant.py.

    Applicability:
        CLI and programmatic quantization policy loading for ``bf16``, ``fp16``,
        ``fp32``, ``fp8``, ``int8``, ``nvfp4``, ``mxfp4``, ``w4a16_g128``, or custom
        mapping specs (``default``, ``weight``, ``activation``, ``kv``/``kv_cache``,
        ``recurrent_state``, ``rules``/``overrides``).

    Simplifications & Omissions:
        Uniform preset names (other than ``w4a16_g128``) set both ``weight`` and
        ``activation`` to the named dtype while keeping ``kv_cache = BF16`` and
        ``recurrent_state = FP32`` unless specified in a custom mapping.
    """
    if isinstance(spec, QuantPolicy):
        return spec
    if spec is None:
        return QuantPolicy.from_hf_config(hf_config) if hf_config is not None else QuantPolicy()
    if isinstance(spec, str):
        key = spec.strip().lower()
        if not key:
            raise ValueError("quant spec string must be non-empty")
        if key == "auto":
            return QuantPolicy.from_hf_config(hf_config) if hf_config is not None else QuantPolicy()
        if key not in _STANDARD_DTYPES:
            raise ValueError(
                f"unknown quant spec {spec!r}; expected 'auto' or one of {sorted(_STANDARD_DTYPES)}"
            )
        dt = _STANDARD_DTYPES[key]
        if key == "w4a16_g128":
            return QuantPolicy(weight=dt, activation=BF16, kv_cache=BF16, recurrent_state=FP32)
        if key in ("fp16", "fp32", "bf16"):
            return QuantPolicy(weight=dt, activation=dt, kv_cache=dt, recurrent_state=FP32)
        return QuantPolicy(weight=dt, activation=dt, kv_cache=BF16, recurrent_state=FP32)

    if not isinstance(spec, Mapping):
        raise ValueError(
            f"quant spec must be None, str, or mapping, got {type(spec).__name__}"
        )

    allowed_keys = {
        "default",
        "weight",
        "activation",
        "kv",
        "kv_cache",
        "recurrent_state",
        "rules",
        "overrides",
    }
    unknown = set(spec.keys()) - allowed_keys
    if unknown:
        raise ValueError(f"quant spec contains unknown field(s): {sorted(unknown)}")

    default_w = BF16
    default_a = BF16
    if spec.get("default") is not None:
        raw_def = spec["default"]
        if isinstance(raw_def, str) and raw_def.strip().lower() == "w4a16_g128":
            default_w = W4A16_G128
            default_a = BF16
        else:
            def_dt = _parse_dtype_entry(raw_def, "quant.default")
            default_w = def_dt
            default_a = def_dt

    weight = (
        _parse_dtype_entry(spec["weight"], "quant.weight")
        if spec.get("weight") is not None
        else default_w
    )
    activation = (
        _parse_dtype_entry(spec["activation"], "quant.activation")
        if spec.get("activation") is not None
        else default_a
    )
    raw_kv = spec["kv_cache"] if spec.get("kv_cache") is not None else spec.get("kv")
    kv_cache = _parse_dtype_entry(raw_kv, "quant.kv_cache") if raw_kv is not None else BF16
    rec_state = (
        _parse_dtype_entry(spec["recurrent_state"], "quant.recurrent_state")
        if spec.get("recurrent_state") is not None
        else FP32
    )

    raw_rules = spec["overrides"] if spec.get("overrides") is not None else spec.get("rules")
    overrides: dict[str, QuantRule] = {}
    if raw_rules is not None:
        if not isinstance(raw_rules, Mapping):
            raise ValueError("quant.overrides/rules must be a mapping")
        for scope, rule_val in raw_rules.items():
            if not isinstance(scope, str) or not scope.strip():
                raise ValueError(f"quant override scope must be a non-empty string, got {scope!r}")
            overrides[scope.strip()] = _parse_quant_rule(rule_val, f"quant.overrides[{scope!r}]")

    return QuantPolicy(
        weight=weight,
        activation=activation,
        kv_cache=kv_cache,
        recurrent_state=rec_state,
        overrides=overrides,
    )


@dataclass(frozen=True)
class ModelProfile:
    """Immutable full-stack profile pairing model geometry, hardware, quant, and memory budgets.

    Mathematical Model:
        Bundles ``(ModelArch, DeviceSpec, QuantPolicy, ParallelSpec, EfficiencySpec)``
        together with serving pool parameters ``(kv_total_tokens, recurrent_state_slots,
        recurrent_state_multiplier, extra_weight_bytes, graph_and_runtime_bytes,
        activation_scratch_bytes, usable_memory_fraction_bps, high_watermark_bps,
        draft_memory, host_memory_bytes, host_pin_fraction_bps, offload_weight_bytes,
        resident_cache_bytes)`` so ``audit_model_migration()`` evaluates operator signatures
        and memory headroom transitions (including optional colocated speculative
        draft VRAM and hybrid CPU/GPU offload residency) reproducibly from one value object.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 4.2) and infrarig/library/arch.py.

    Applicability:
        Cross-model, cross-quantization, and cross-hardware migration auditing across
        dense, sparse-MoE, and hybrid full+linear-attention architectures, with or
        without colocated speculative draft models.

    Simplifications & Omissions:
        Memory reserve terms (``extra_weight_bytes``, ``graph_and_runtime_bytes``,
        ``activation_scratch_bytes``) default to ``0`` and ``draft_memory`` defaults
        to ``None`` unless explicitly configured by the caller.
    """

    name: str
    arch: ModelArch
    device: DeviceSpec
    quant: QuantPolicy = field(default_factory=QuantPolicy)
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    efficiency: EfficiencySpec = field(default_factory=EfficiencySpec)
    kv_total_tokens: int = 0
    recurrent_state_slots: int = 0
    recurrent_state_multiplier: int | str | Fraction = 1
    extra_weight_bytes: int = 0
    graph_and_runtime_bytes: int = 0
    activation_scratch_bytes: int = 0
    usable_memory_fraction_bps: int = 10_000
    usable_capacity_bytes: int | None = None
    high_watermark_bps: int = 9_500
    routing_skew_bps: int = 0
    attn_tile_union_factor: int | str | Fraction = 1
    draft_memory: DraftMemorySpec | None = None
    host_memory_bytes: int | None = None
    host_pin_fraction_bps: int = 10_000
    offload_weight_bytes: int = 0
    resident_cache_bytes: int = 0

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.name, "ModelProfile.name")
        _require_nonneg_int(self.resident_cache_bytes, "ModelProfile.resident_cache_bytes")

    @classmethod
    def from_hf_config(
        cls,
        name: str,
        config: Mapping[str, Any],
        device: DeviceSpec,
        *,
        quant: QuantPolicy | None = None,
        **kwargs: Any,
    ) -> ModelProfile:
        """Build a ``ModelProfile`` from a HuggingFace ``config.json`` mapping.

        When ``quant`` is ``None``, automatically derives quantization scopes via
        ``QuantPolicy.from_hf_config(config)`` so quantized checkpoints are never
        silently downgraded to BF16.
        """
        if not isinstance(config, Mapping):
            raise ValueError(f"config must be a mapping, got {type(config).__name__}")
        arch = ModelArch.from_hf_config(dict(config))
        q_pol = QuantPolicy.from_hf_config(config) if quant is None else quant
        return cls(name=name, arch=arch, device=device, quant=q_pol, **kwargs)


def _operator_family_key(op_kind: str, sig: Mapping[str, Any]) -> tuple[str, str]:
    if op_kind == "gqa_attention":
        return ("gqa_attention", "indexer" if int(sig.get("include_pv", 1)) == 0 else "full")
    return (op_kind, "default")


def _precision_compute_key(op_kind: str, sig: Mapping[str, Any]) -> tuple[Any, ...]:
    if op_kind in ("gemm", "grouped_moe"):
        return (str(sig["weight_bits"]), str(sig["act_bits"]), str(sig["compute_key"]))
    if op_kind == "gqa_attention":
        return (
            str(sig["kv_bits"]),
            str(sig["act_bits"]),
            str(sig["qk_compute_key"]),
            str(sig["pv_compute_key"]),
        )
    if op_kind == "linear_attn":
        return (str(sig["state_bits"]), str(sig["act_bits"]), str(sig["compute_key"]))
    return ()


def _memory_regime(budget: MemoryBudget, high_watermark_bps: int) -> str:
    if budget.device_capacity_bytes is None or budget.utilization_bps is None:
        return "unbounded"
    if budget.exceeds_capacity:
        return "overflow"
    if budget.utilization_bps >= high_watermark_bps:
        return "high_watermark"
    return "safe"


def _check_axis_range(vals: Sequence[int], target: int, label: str) -> str | None:
    if not vals:
        return f"no measured {label} points"
    lo, hi = min(vals), max(vals)
    if target < lo or target > hi:
        return f"{label}={target} outside measured [{lo}, {hi}]"
    return None


def _ref_points_in_envelope(
    op_kind: str,
    params: Mapping[str, Any],
    records: Sequence[CalibrationRecord],
    *,
    ref_prefill_tokens: int,
    ref_decode_tokens: int,
    ref_kv_len: int,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not records:
        return False, ["no calibration records"]

    if op_kind in ("gemm", "grouped_moe", "elementwise"):
        toks = [int(r.point["tokens"]) for r in records]
        if op_kind == "gemm" and params.get("token_mode") == "active_seqs":
            for label, tgt in (("prefill_tokens", 1), ("decode_tokens", ref_decode_tokens)):
                msg = _check_axis_range(toks, tgt, label)
                if msg:
                    reasons.append(msg)
        else:
            for label, tgt in (
                ("prefill_tokens", ref_prefill_tokens),
                ("decode_tokens", ref_decode_tokens),
            ):
                msg = _check_axis_range(toks, tgt, label)
                if msg:
                    reasons.append(msg)
        return (len(reasons) == 0), reasons

    if op_kind == "linear_attn":
        pref_toks = [int(r.point["tokens"]) for r in records if r.point["phase"] in ("prefill", "any")]
        dec_toks = [int(r.point["tokens"]) for r in records if r.point["phase"] in ("decode", "any")]
        msg_p = _check_axis_range(pref_toks, ref_prefill_tokens, "prefill.tokens")
        msg_d = _check_axis_range(dec_toks, ref_decode_tokens, "decode.tokens")
        if msg_p:
            reasons.append(msg_p)
        if msg_d:
            reasons.append(msg_d)
        return (len(reasons) == 0), reasons

    if op_kind == "gqa_attention":
        pref_recs = [r for r in records if r.point["phase"] in ("prefill", "any")]
        dec_recs = [r for r in records if r.point["phase"] in ("decode", "any")]
        pref_kv = max(ref_kv_len, ref_prefill_tokens)
        msg_pt = _check_axis_range([int(r.point["tokens"]) for r in pref_recs], ref_prefill_tokens, "prefill.tokens")
        msg_pk = _check_axis_range([int(r.point["kv_len"]) for r in pref_recs], pref_kv, "prefill.kv_len")
        msg_dt = _check_axis_range([int(r.point["tokens"]) for r in dec_recs], ref_decode_tokens, "decode.tokens")
        msg_dk = _check_axis_range([int(r.point["kv_len"]) for r in dec_recs], ref_kv_len, "decode.kv_len")
        for msg in (msg_pt, msg_pk, msg_dt, msg_dk):
            if msg:
                reasons.append(msg)
        return (len(reasons) == 0), reasons

    return False, [f"unsupported op_kind {op_kind!r}"]


def _ref_roofline_points(
    op_kind: str,
    params: Mapping[str, Any],
    *,
    ref_prefill_tokens: int,
    ref_decode_tokens: int,
    ref_kv_len: int,
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    if op_kind == "gemm":
        if params.get("token_mode") == "active_seqs":
            return (1,), (ref_decode_tokens,)
        return (ref_prefill_tokens,), (ref_decode_tokens,)
    if op_kind in ("grouped_moe", "elementwise"):
        return (ref_prefill_tokens,), (ref_decode_tokens,)
    if op_kind == "gqa_attention":
        return (
            ("prefill", ref_prefill_tokens, max(ref_kv_len, ref_prefill_tokens)),
            ("decode", ref_decode_tokens, ref_kv_len),
        )
    if op_kind == "linear_attn":
        return ("prefill", ref_prefill_tokens), ("decode", ref_decode_tokens)
    raise ValueError(f"unsupported op_kind {op_kind!r}")


def _numeric_delta(src: Any, tgt: Any) -> Any:
    if src is None or tgt is None or isinstance(src, bool) or isinstance(tgt, bool):
        return None
    return tgt - src


def _profile_memory_budget(profile: ModelProfile, layer_params: Mapping[str, Any]) -> MemoryBudget:
    return estimate_memory_budget(
        layer_params["summary"],
        profile.device,
        kv_total_tokens=profile.kv_total_tokens,
        recurrent_state_slots=profile.recurrent_state_slots,
        recurrent_state_multiplier=profile.recurrent_state_multiplier,
        extra_weight_bytes=profile.extra_weight_bytes,
        graph_and_runtime_bytes=profile.graph_and_runtime_bytes,
        activation_scratch_bytes=profile.activation_scratch_bytes,
        usable_memory_fraction_bps=profile.usable_memory_fraction_bps,
        usable_capacity_bytes=profile.usable_capacity_bytes,
        high_watermark_bps=profile.high_watermark_bps,
        draft_memory=profile.draft_memory,
        host_memory_bytes=profile.host_memory_bytes,
        host_pin_fraction_bps=profile.host_pin_fraction_bps,
        offload_weight_bytes=profile.offload_weight_bytes,
    )


def audit_model_migration(
    source: ModelProfile,
    target: ModelProfile,
    *,
    calibration: CalibrationStore | Path | str | None = None,
    hardware_id: str | None = None,
    backend: str | None = None,
    ref_prefill_tokens: int = 2048,
    ref_decode_tokens: int = 8,
    ref_kv_len: int = 4096,
    token_grid: Sequence[int] | None = None,
    decode_token_grid: Sequence[int] | None = None,
    kv_len_grid: Sequence[int] | None = None,
    source_model: Mapping[str, Any] | Any | None = None,
    target_model: Mapping[str, Any] | Any | None = None,
) -> dict[str, Any]:
    """Audit operator coverage, memory transitions, negative-transfer risks, and bench priority.

    Mathematical Model:
        Compares ``source`` and ``target`` profiles across five deterministic checks:
        1. Full-stack memory footprint delta and regime transition
           (``safe``, ``high_watermark``, ``overflow``, or ``unbounded``).
        2. Four-tier operator migration coverage using structural ``family_key``
           (splitting ``gqa_attention`` by ``include_pv`` into ``indexer`` vs ``full``)
           with precedence ``exact_calibrated > same_family_extrapolated >
           quant_or_backend_changed > unseen_operator_family``.
        3. Deterministic negative-transfer risk register with unique ``risk_id`` keys
           (``quant_changed:<role>``, ``unseen_family:<role>``,
           ``memory_overflow:target``, ``memory_high_watermark:target``,
           ``host_pin_overflow:target``, ``device_or_parallel_changed``,
           ``faster_than_roofline:<role>``, ``out_of_envelope:<role>``).
        4. Prioritized missing-operator microbench plan built via ``build_bench_plan()``
           and ranked by descending ``max_roofline_share`` using
           ``_single_layer_roofline_ns() * layers``. Roles with
           ``token_mode == "active_seqs"`` (``lm_head``) evaluate prefill at
           ``tokens = 1`` so prefill roofline share is never inflated by
           ``ref_prefill_tokens``.
        5. Optional Schema v1 ``model_diff(source_model, target_model)`` attachment.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 4.2),
        infrarig/library/arch.py, and
        infrarig/library/calibration.py.

    Applicability:
        Pre-deployment migration auditing across model families, quantization policies,
        parallelism splits, and heterogeneous hardware targets. Raises ``ValueError``
        when ``calibration`` is supplied without ``hardware_id``; synthesizes
        ``f"{target.device.arch_family}_target"`` (default ``backend="default"``) when
        both ``calibration`` and ``hardware_id`` are omitted.

    Simplifications & Omissions:
        - Assumes additive sequential layer roofline times when computing
          ``max_roofline_share`` without modeling cross-operator fusion or overlap.
        - Envelope membership checks per-phase min/max axis ranges rather than full
          joint convex hulls.
    """
    if not isinstance(source, ModelProfile):
        raise ValueError(f"source must be a ModelProfile, got {type(source).__name__}")
    if not isinstance(target, ModelProfile):
        raise ValueError(f"target must be a ModelProfile, got {type(target).__name__}")
    _require_pos_int(ref_prefill_tokens, "ref_prefill_tokens")
    _require_pos_int(ref_decode_tokens, "ref_decode_tokens")
    _require_pos_int(ref_kv_len, "ref_kv_len")

    if calibration is not None:
        if not isinstance(hardware_id, str) or not hardware_id.strip():
            raise ValueError("hardware_id is required when calibration is provided")
        eff_hw_id = hardware_id.strip().lower()
        store: CalibrationStore | None = (
            CalibrationStore.open(calibration)
            if isinstance(calibration, (str, Path))
            else calibration
        )
    else:
        if hardware_id is None or not str(hardware_id).strip():
            eff_hw_id = f"{target.device.arch_family}_target"
        else:
            eff_hw_id = hardware_id.strip().lower()
        store = None

    eff_backend = (
        "default" if backend is None or not str(backend).strip() else str(backend).strip().lower()
    )

    src_params = derive_layer_params(
        source.arch,
        source.device,
        source.quant,
        source.parallel,
        source.efficiency,
        routing_skew_bps=source.routing_skew_bps,
        attn_tile_union_factor=source.attn_tile_union_factor,
    )
    tgt_params = derive_layer_params(
        target.arch,
        target.device,
        target.quant,
        target.parallel,
        target.efficiency,
        routing_skew_bps=target.routing_skew_bps,
        attn_tile_union_factor=target.attn_tile_union_factor,
    )

    src_budget = _profile_memory_budget(source, src_params)
    tgt_budget = _profile_memory_budget(target, tgt_params)
    src_regime = _memory_regime(src_budget, source.high_watermark_bps)
    tgt_regime = _memory_regime(tgt_budget, target.high_watermark_bps)

    src_summary = src_params["summary"]
    tgt_summary = tgt_params["summary"]

    hybrid_info: dict[str, Any] | None = None
    hybrid_gpu_fits: bool | None = None
    hybrid_gpu_total_required_bytes: int | None = None
    hybrid_gpu_overflow_bytes: int | None = None
    if target.offload_weight_bytes > 0:
        hybrid_gpu_resident_bytes = (
            max(0, tgt_budget.model_weight_bytes - target.offload_weight_bytes)
            + target.resident_cache_bytes
        )
        non_model_gpu_bytes = (
            tgt_budget.extra_weight_bytes
            + tgt_budget.kv_pool_bytes
            + tgt_budget.recurrent_pool_bytes
            + tgt_budget.graph_and_runtime_bytes
            + tgt_budget.activation_scratch_bytes
            + tgt_budget.draft_memory_bytes
        )
        hybrid_gpu_total_required_bytes = hybrid_gpu_resident_bytes + non_model_gpu_bytes
        if tgt_budget.usable_capacity_bytes is not None:
            hybrid_gpu_overflow_bytes = max(
                0, hybrid_gpu_total_required_bytes - tgt_budget.usable_capacity_bytes
            )
            hybrid_gpu_fits = hybrid_gpu_total_required_bytes <= tgt_budget.usable_capacity_bytes
        hybrid_info = {
            "resident_cache_bytes": target.resident_cache_bytes,
            "hybrid_gpu_resident_bytes": hybrid_gpu_resident_bytes,
            "hybrid_gpu_total_required_bytes": hybrid_gpu_total_required_bytes,
            "hybrid_gpu_overflow_bytes": hybrid_gpu_overflow_bytes,
            "hybrid_gpu_fits": hybrid_gpu_fits,
        }

    suppress_gpu_overflow = (
        target.offload_weight_bytes > 0
        and target.resident_cache_bytes > 0
        and hybrid_gpu_fits is True
    )
    hybrid_gpu_overflow = (
        target.offload_weight_bytes > 0
        and target.resident_cache_bytes > 0
        and hybrid_gpu_fits is False
    )

    target_mem_dict: dict[str, Any] = {
        "total_weight_bytes": tgt_summary["total_weight_bytes"],
        "active_weight_bytes_t1": tgt_summary["active_weight_bytes_t1"],
        "kv_bytes_per_token": tgt_summary["kv_bytes_per_token"],
        "linear_state_bytes_per_seq": tgt_summary["linear_state_bytes_per_seq"],
        **tgt_budget.to_dict(),
    }
    if hybrid_info is not None:
        target_mem_dict.update(hybrid_info)
        if suppress_gpu_overflow and tgt_regime == "overflow":
            target_mem_dict["memory_overflow_suppressed_by_hybrid_offload"] = True

    memory_comparison = {
        "source_regime": src_regime,
        "target_regime": tgt_regime,
        "regime_transition": f"{src_regime} -> {tgt_regime}",
        "source": {
            "total_weight_bytes": src_summary["total_weight_bytes"],
            "active_weight_bytes_t1": src_summary["active_weight_bytes_t1"],
            "kv_bytes_per_token": src_summary["kv_bytes_per_token"],
            "linear_state_bytes_per_seq": src_summary["linear_state_bytes_per_seq"],
            **src_budget.to_dict(),
        },
        "target": target_mem_dict,
        "delta": {
            "total_weight_bytes": _numeric_delta(
                src_summary["total_weight_bytes"], tgt_summary["total_weight_bytes"]
            ),
            "active_weight_bytes_t1": _numeric_delta(
                src_summary["active_weight_bytes_t1"], tgt_summary["active_weight_bytes_t1"]
            ),
            "kv_bytes_per_token": _numeric_delta(
                src_summary["kv_bytes_per_token"], tgt_summary["kv_bytes_per_token"]
            ),
            "linear_state_bytes_per_seq": _numeric_delta(
                src_summary["linear_state_bytes_per_seq"],
                tgt_summary["linear_state_bytes_per_seq"],
            ),
            "draft_memory_bytes": _numeric_delta(
                src_budget.draft_memory_bytes,
                tgt_budget.draft_memory_bytes,
            ),
            "total_required_bytes": _numeric_delta(
                src_budget.total_required_bytes, tgt_budget.total_required_bytes
            ),
            "headroom_bytes": _numeric_delta(
                src_budget.headroom_bytes, tgt_budget.headroom_bytes
            ),
            "utilization_bps": _numeric_delta(
                src_budget.utilization_bps, tgt_budget.utilization_bps
            ),
        },
    }

    source_specs = derive_operator_specs(
        source.arch,
        source.device,
        source.quant,
        source.parallel,
        source.efficiency,
        routing_skew_bps=source.routing_skew_bps,
        attn_tile_union_factor=source.attn_tile_union_factor,
    )
    target_specs = derive_operator_specs(
        target.arch,
        target.device,
        target.quant,
        target.parallel,
        target.efficiency,
        routing_skew_bps=target.routing_skew_bps,
        attn_tile_union_factor=target.attn_tile_union_factor,
    )

    source_by_family: dict[tuple[str, str], list[tuple[str, tuple[Any, ...]]]] = {}
    for s_role, (s_kind, _s_params, s_sig, _s_unit) in source_specs.items():
        fam = _operator_family_key(s_kind, s_sig)
        source_by_family.setdefault(fam, []).append((s_role, _precision_compute_key(s_kind, s_sig)))
    for fam in source_by_family:
        source_by_family[fam].sort(key=lambda item: item[0])

    # Compute exact theoretical roofline times and phase shares across target operators.
    mem_bw = target.device.memory_tier().bandwidth
    prefill_ns_by_role: dict[str, Fraction] = {}
    decode_ns_by_role: dict[str, Fraction] = {}
    for role, (op_kind, t_op_params, _t_sig, t_unit) in target_specs.items():
        ref_c = 0 if op_kind == "elementwise" else target.device.compute_specs[t_unit].base_rate
        layers = int(t_op_params.get("layers", 1))
        pref_pt, dec_pt = _ref_roofline_points(
            op_kind,
            t_op_params,
            ref_prefill_tokens=ref_prefill_tokens,
            ref_decode_tokens=ref_decode_tokens,
            ref_kv_len=ref_kv_len,
        )
        prefill_ns_by_role[role] = (
            _single_layer_roofline_ns(op_kind, t_op_params, pref_pt, ref_c, mem_bw) * layers
        )
        decode_ns_by_role[role] = (
            _single_layer_roofline_ns(op_kind, t_op_params, dec_pt, ref_c, mem_bw) * layers
        )

    total_prefill_ns = sum(prefill_ns_by_role.values(), Fraction(0))
    total_decode_ns = sum(decode_ns_by_role.values(), Fraction(0))

    operator_coverage: list[dict[str, Any]] = []
    negative_transfer_risks: list[dict[str, Any]] = []
    risk_ids_by_role: dict[str, list[str]] = {}

    def _add_risk(
        risk_id: str,
        code: str,
        severity: str,
        message: str,
        *,
        role: str | None = None,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        negative_transfer_risks.append(
            {
                "risk_id": risk_id,
                "code": code,
                "severity": severity,
                "role": role,
                "message": message,
                "details": _json_sanitize(dict(details or {})),
            }
        )
        if role is not None:
            risk_ids_by_role.setdefault(role, []).append(risk_id)

    for role in sorted(target_specs):
        op_kind, t_op_params, t_sig, t_unit = target_specs[role]
        fam = _operator_family_key(op_kind, t_sig)
        fam_label = f"{fam[0]}:{fam[1]}"
        t_prec = _precision_compute_key(op_kind, t_sig)
        pref_share = (
            float(prefill_ns_by_role[role] / total_prefill_ns) if total_prefill_ns > 0 else 0.0
        )
        dec_share = (
            float(decode_ns_by_role[role] / total_decode_ns) if total_decode_ns > 0 else 0.0
        )
        max_share = max(pref_share, dec_share)

        recs = (
            store.lookup_records(
                hardware_id=eff_hw_id, backend=eff_backend, op_kind=op_kind, signature=t_sig
            )
            if store is not None
            else []
        )
        pts = (
            store.lookup(
                hardware_id=eff_hw_id, backend=eff_backend, op_kind=op_kind, signature=t_sig
            )
            if store is not None
            else []
        )

        matched_source_role: str | None = None
        calib_diag: dict[str, Any] | None = None
        in_envelope: bool | None = None
        envelope_reasons: list[str] = []

        if pts:
            tier = "exact_calibrated"
            ref_c = 0 if op_kind == "elementwise" else target.device.compute_specs[t_unit].base_rate
            calib_diag = evaluate_calibration_diagnostics(op_kind, t_op_params, pts, ref_c, mem_bw)
            in_envelope, envelope_reasons = _ref_points_in_envelope(
                op_kind,
                t_op_params,
                recs,
                ref_prefill_tokens=ref_prefill_tokens,
                ref_decode_tokens=ref_decode_tokens,
                ref_kv_len=ref_kv_len,
            )
            if calib_diag.get("faster_than_roofline"):
                _add_risk(
                    f"faster_than_roofline:{role}",
                    "faster_than_roofline",
                    "medium",
                    calib_diag.get(
                        "warning",
                        f"Calibration for '{role}' includes points faster than nominal 100% roofline.",
                    ),
                    role=role,
                    details={
                        "max_roofline_eff_pct": calib_diag.get("max_roofline_eff_pct"),
                        "points": calib_diag.get("points"),
                    },
                )
            if not in_envelope:
                _add_risk(
                    f"out_of_envelope:{role}",
                    "out_of_envelope",
                    "medium",
                    (
                        f"Reference point(s) for calibrated role '{role}' fall outside the "
                        f"measured envelope: {'; '.join(envelope_reasons)}."
                    ),
                    role=role,
                    details={"reasons": envelope_reasons},
                )
        else:
            candidates = source_by_family.get(fam, [])
            if not candidates:
                tier = "unseen_operator_family"
                _add_risk(
                    f"unseen_family:{role}",
                    "unseen_operator_family",
                    "high",
                    (
                        f"Target role '{role}' introduces operator family '{fam_label}' "
                        f"absent from source '{source.name}'; zero empirical transfer basis."
                    ),
                    role=role,
                    details={"family_key": fam_label, "op_kind": op_kind},
                )
            else:
                same_name = next((item for item in candidates if item[0] == role), None)
                if same_name is not None:
                    matched_source_role = same_name[0]
                    if same_name[1] == t_prec:
                        tier = "same_family_extrapolated"
                    else:
                        tier = "quant_or_backend_changed"
                else:
                    prec_match = next((item for item in candidates if item[1] == t_prec), None)
                    if prec_match is not None:
                        matched_source_role = prec_match[0]
                        tier = "same_family_extrapolated"
                    else:
                        matched_source_role = candidates[0][0]
                        tier = "quant_or_backend_changed"

                if tier == "quant_or_backend_changed":
                    s_prec = dict(candidates)[matched_source_role]
                    _add_risk(
                        f"quant_changed:{role}",
                        "quant_or_backend_changed",
                        "high",
                        (
                            f"Target role '{role}' changed precision/compute key relative to "
                            f"source '{matched_source_role}' ({s_prec} -> {t_prec}); source "
                            f"efficiency coefficients are invalidated."
                        ),
                        role=role,
                        details={
                            "family_key": fam_label,
                            "source_role": matched_source_role,
                            "source_precision": list(s_prec),
                            "target_precision": list(t_prec),
                        },
                    )

        operator_coverage.append(
            {
                "role": role,
                "op_kind": op_kind,
                "family_key": fam_label,
                "tier": tier,
                "matched_source_role": matched_source_role,
                "signature": dict(t_sig),
                "compute_unit": t_unit,
                "layers": int(t_op_params.get("layers", 1)),
                "token_mode": t_op_params.get("token_mode"),
                "calibrated_points": len(pts),
                "ref_points_in_envelope": in_envelope,
                "out_of_envelope_reasons": envelope_reasons,
                "calibration_diagnostics": calib_diag,
                "prefill_roofline_ns": _json_number(prefill_ns_by_role[role]),
                "decode_roofline_ns": _json_number(decode_ns_by_role[role]),
                "prefill_roofline_share": pref_share,
                "decode_roofline_share": dec_share,
                "max_roofline_share": max_share,
            }
        )

    # High-severity memory transition risks (intentionally NOT linked to operator bench tasks).
    if tgt_budget.draft_breakdown and tgt_budget.draft_breakdown.get("warnings"):
        draft_warns = [str(w) for w in tgt_budget.draft_breakdown["warnings"]]
        _add_risk(
            "draft_memory_warning:target",
            "draft_memory_warning",
            "medium",
            f"Target '{target.name}' draft memory audit warning(s): {'; '.join(draft_warns)}.",
            details={
                "draft_memory_bytes": tgt_budget.draft_memory_bytes,
                "warnings": draft_warns,
            },
        )
    if (tgt_regime == "overflow" and not suppress_gpu_overflow) or hybrid_gpu_overflow:
        if hybrid_gpu_overflow and hybrid_gpu_overflow_bytes is not None:
            ov_req = hybrid_gpu_total_required_bytes
            ov_bytes = hybrid_gpu_overflow_bytes
            ov_msg = (
                f"Target '{target.name}' hybrid GPU-resident footprint ({ov_req} B, "
                f"including {target.resident_cache_bytes} B resident cache) exceeds "
                f"usable capacity {tgt_budget.usable_capacity_bytes} B by {ov_bytes} B; "
                f"source no-paging assumptions are invalidated."
            )
        else:
            ov_bytes = tgt_budget.overflow_bytes
            ov_msg = (
                f"Target '{target.name}' requires {tgt_budget.total_required_bytes} B exceeding "
                f"usable capacity {tgt_budget.usable_capacity_bytes} B by {ov_bytes} B; "
                f"source no-paging assumptions are invalidated."
            )
        ov_details: dict[str, Any] = {
            "regime_transition": memory_comparison["regime_transition"],
            "overflow_bytes": ov_bytes,
            "utilization_bps": tgt_budget.utilization_bps,
        }
        if hybrid_info is not None:
            ov_details.update(hybrid_info)
        _add_risk(
            "memory_overflow:target",
            "memory_overflow",
            "high",
            ov_msg,
            details=ov_details,
        )
    elif tgt_regime == "high_watermark" and not suppress_gpu_overflow:
        _add_risk(
            "memory_high_watermark:target",
            "memory_high_watermark",
            "high",
            (
                f"Target '{target.name}' memory utilization reached {tgt_budget.utilization_bps} bps "
                f"(watermark {target.high_watermark_bps} bps, headroom {tgt_budget.headroom_bytes} B); "
                f"source stability assumptions may fail under fragmentation."
            ),
            details={
                "regime_transition": memory_comparison["regime_transition"],
                "headroom_bytes": tgt_budget.headroom_bytes,
                "utilization_bps": tgt_budget.utilization_bps,
            },
        )

    if tgt_budget.host_pin_exceeds:
        hp_details: dict[str, Any] = {
            "host_memory_bytes": tgt_budget.host_memory_bytes,
            "usable_host_pin_bytes": tgt_budget.usable_host_pin_bytes,
            "offload_weight_bytes": tgt_budget.offload_weight_bytes,
            "host_pin_overflow_bytes": tgt_budget.host_pin_overflow_bytes,
            "recommended_h2d_floor_gbps": 0.5,
        }
        if hybrid_info is not None:
            hp_details.update(hybrid_info)
        _add_risk(
            "host_pin_overflow:target",
            "host_pin_overflow",
            "high",
            (
                f"Target '{target.name}' offloaded weights ({tgt_budget.offload_weight_bytes} B) "
                f"exceed page-locked host RAM budget ({tgt_budget.usable_host_pin_bytes} B) by "
                f"{tgt_budget.host_pin_overflow_bytes} B; pinned PCIe H2D priors are invalidated "
                f"under unpinned/mmap staging fallback — extend H2D bandwidth sensitivity lower "
                f"bound down to ~0.5 GB/s."
            ),
            details=hp_details,
        )

    device_changed = source.device != target.device
    parallel_changed = source.parallel != target.parallel
    if device_changed or parallel_changed:
        _add_risk(
            "device_or_parallel_changed",
            "device_or_parallel_changed",
            "medium",
            (
                f"Hardware or parallelism split changed "
                f"(device_changed={device_changed}, "
                f"parallel={source.parallel.tp}/{source.parallel.ep} -> "
                f"{target.parallel.tp}/{target.parallel.ep}); host/communication overlap "
                f"priors from source require re-validation."
            ),
            details={
                "device_changed": device_changed,
                "parallel_changed": parallel_changed,
                "source_arch_family": source.device.arch_family,
                "target_arch_family": target.device.arch_family,
                "source_parallel": {"tp": source.parallel.tp, "ep": source.parallel.ep},
                "target_parallel": {"tp": target.parallel.tp, "ep": target.parallel.ep},
            },
        )

    negative_transfer_risks.sort(
        key=lambda r: (_SEVERITY_RANK.get(r["severity"], 99), r["risk_id"])
    )

    # Build incremental microbench plan and prioritize missing roles by max_roofline_share.
    bp_kwargs: dict[str, Any] = {
        "hardware_id": eff_hw_id,
        "backend": eff_backend,
        "existing": store,
        "routing_skew_bps": target.routing_skew_bps,
    }
    if token_grid is not None:
        bp_kwargs["token_grid"] = token_grid
    if decode_token_grid is not None:
        bp_kwargs["decode_token_grid"] = decode_token_grid
    if kv_len_grid is not None:
        bp_kwargs["kv_len_grid"] = kv_len_grid

    bench_plan = build_bench_plan(
        target.arch,
        target.device,
        target.quant,
        target.parallel,
        **bp_kwargs,
    )
    tasks_by_role: dict[str, list[str]] = {}
    for task in bench_plan.tasks:
        for role in task.op_roles:
            tasks_by_role.setdefault(role, []).append(task.task_id)

    prioritized_bench_plan: list[dict[str, Any]] = []
    for cov in operator_coverage:
        if cov["tier"] == "exact_calibrated":
            continue
        role = cov["role"]
        role_task_ids = tasks_by_role.get(role, [])
        prioritized_bench_plan.append(
            {
                "role": role,
                "op_kind": cov["op_kind"],
                "family_key": cov["family_key"],
                "tier": cov["tier"],
                "max_roofline_share": cov["max_roofline_share"],
                "prefill_roofline_share": cov["prefill_roofline_share"],
                "decode_roofline_share": cov["decode_roofline_share"],
                "task_count": len(role_task_ids),
                "sample_task_ids": role_task_ids[:3],
                "addresses_risk_ids": sorted(risk_ids_by_role.get(role, [])),
                "signature": dict(cov["signature"]),
            }
        )
    prioritized_bench_plan.sort(key=lambda item: (-item["max_roofline_share"], item["role"]))

    tier_counts = Counter(item["tier"] for item in operator_coverage)
    coverage_summary = {tier: tier_counts.get(tier, 0) for tier in _MIGRATION_TIERS}
    risk_summary = {
        "total": len(negative_transfer_risks),
        "high": sum(1 for r in negative_transfer_risks if r["severity"] == "high"),
        "medium": sum(1 for r in negative_transfer_risks if r["severity"] == "medium"),
        "info": sum(1 for r in negative_transfer_risks if r["severity"] == "info"),
    }

    attached_diff: dict[str, Any] | None = None
    if source_model is not None and target_model is not None:
        attached_diff = model_diff(
            source_model,
            target_model,
            base_label=source.name,
            target_label=target.name,
        )

    result: dict[str, Any] = {
        "schema": 1,
        "source_name": source.name,
        "target_name": target.name,
        "hardware_id": eff_hw_id,
        "backend": eff_backend,
        "reference_points": {
            "prefill_tokens": ref_prefill_tokens,
            "decode_tokens": ref_decode_tokens,
            "kv_len": ref_kv_len,
        },
        "source_parallel": {"tp": source.parallel.tp, "ep": source.parallel.ep},
        "target_parallel": {"tp": target.parallel.tp, "ep": target.parallel.ep},
        "device_changed": device_changed,
        "parallel_changed": parallel_changed,
        "memory_comparison": memory_comparison,
        "operator_coverage": operator_coverage,
        "coverage_summary": coverage_summary,
        "negative_transfer_risks": negative_transfer_risks,
        "risk_summary": risk_summary,
        "prioritized_bench_plan": prioritized_bench_plan,
        "bench_plan_summary": {
            "hardware_id": bench_plan.hardware_id,
            "backend": bench_plan.backend,
            "unique_operators": bench_plan.unique_operators,
            "skipped_cached": bench_plan.skipped_cached,
            "total_tasks": len(bench_plan.tasks),
        },
        "model_diff": attached_diff,
    }
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


@dataclass(frozen=True)
class VariantSpec:
    """Declarative specification for one structurally distinct study variant.

    Mathematical Model:
        Pairs a unique identifier ``variant_id`` with a graph constructor
        ``build_model(scenario) -> Model | Workspace`` so heterogeneous topologies,
        custom ``Workspace(extra=...)`` prototypes, and alternative control paths
        can be evaluated side by side within a single study.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 4.3).

    Applicability:
        Inputs to ``run_research_study()`` for multi-optimization comparison,
        migration evaluation, or hybrid replay diagnosis.

    Simplifications & Omissions:
        Does not restrict graph structure across variants; structural comparability
        (workload parity and shared-resource integrity) is audited downstream by
        ``model_diff()`` and ``review_checklist``.
    """

    variant_id: str
    label: str
    build_model: Callable[[dict[str, Any]], Model | Workspace]
    evidence: str = "workspace_des"
    assumptions: tuple[str, ...] = ()
    metric_focus: tuple[str, ...] = ()
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_nonempty_str(self.variant_id, "VariantSpec.variant_id")
        _validate_nonempty_str(self.label, "VariantSpec.label")
        if not callable(self.build_model):
            raise TypeError(f"VariantSpec.build_model must be callable, got {type(self.build_model).__name__}")
        _validate_nonempty_str(self.evidence, "VariantSpec.evidence")
        object.__setattr__(self, "assumptions", tuple(str(a) for a in self.assumptions))
        object.__setattr__(self, "metric_focus", tuple(str(m) for m in self.metric_focus))
        if not isinstance(self.params, Mapping):
            raise ValueError("VariantSpec.params must be a mapping")
        object.__setattr__(self, "params", dict(self.params))


def _auto_decision_regret_span(
    hypotheses: Sequence[HypothesisSpec],
    hyp_eval: Mapping[str, Any] | None,
    records_by_scenario: Mapping[str, Sequence[EvaluationRecord]],
    primary_obj: ObjectiveSpec,
    shortlist_raw: Mapping[str, Any],
    evaluated_vids: set[str],
) -> float:
    if hyp_eval is not None:
        live_set = {str(x) for x in hyp_eval.get("live_hypothesis_ids", ())}
    else:
        live_set = {h.hypothesis_id for h in hypotheses}

    decisions = sorted(
        {
            h.predicted_decision
            for h in hypotheses
            if h.hypothesis_id in live_set
            and h.predicted_decision is not None
            and h.predicted_decision in evaluated_vids
        }
    )
    if len(decisions) >= 2:
        max_span = 0.0
        for recs in records_by_scenario.values():
            rec_by_id = {r.candidate_id: r for r in recs}
            for d1, d2 in itertools.combinations(decisions, 2):
                r1 = rec_by_id.get(d1)
                r2 = rec_by_id.get(d2)
                if r1 is None or r2 is None:
                    continue
                if r1.status != "feasible" or r2.status != "feasible":
                    return 1.0
                z1 = float(_signed_value(r1.objectives[primary_obj.name], primary_obj.direction))
                z2 = float(_signed_value(r2.objectives[primary_obj.name], primary_obj.direction))
                best = min(z1, z2)
                pair_regret = abs(z1 - z2) / max(abs(best), _EPS_DENOM)
                if not math.isfinite(pair_regret):
                    return 1.0
                if pair_regret > max_span:
                    max_span = pair_regret
        return 0.0 if max_span == 0.0 else max_span

    wcr = shortlist_raw.get("worst_case_regret")
    if isinstance(wcr, (int, float)) and not isinstance(wcr, bool) and math.isfinite(wcr):
        return float(max(0.0, wcr))
    return 0.0


def _run_research_study_impl(
    variants: Sequence[VariantSpec],
    extract_metrics: Callable[
        [dict[str, Any], dict[str, Any], dict[str, Any]],
        tuple[dict[str, int | float | Fraction], dict[str, Any]],
    ],
    *,
    baseline_id: str,
    scenarios: Mapping[str, Mapping[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    study_kind: StudyKind = "optimization_comparison",
    diff_scenario_id: str | None = None,
    migration_audit: Mapping[str, Any] | None = None,
    acknowledged_risks: Mapping[str, str] | None = None,
    hypotheses: Sequence[HypothesisSpec] = (),
    anchor_predictions: Mapping[str, Mapping[str, float]] | None = None,
    observations: Sequence[ObservationAnchor] = (),
    probes: Sequence[ProbeCandidate] = (),
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
    decision_regret_span: float | None = None,
    reversal_boundaries: Sequence[Mapping[str, Any]] = (),
    verify_simpy_sample: int = 0,
    scheduler=HeapScheduler,
    replay_fn: Callable[[Model], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[EvaluationRecord]]]:
    if study_kind not in _VALID_STUDY_KINDS:
        raise ValueError(f"study_kind must be one of {_VALID_STUDY_KINDS}, got {study_kind!r}")
    variant_list = list(variants)
    if not variant_list:
        raise ValueError("variants must be non-empty")
    seen_vids: set[str] = set()
    for v in variant_list:
        if not isinstance(v, VariantSpec):
            raise TypeError(f"expected VariantSpec, got {type(v).__name__}")
        if v.variant_id in seen_vids:
            raise ValueError(f"duplicate variant_id: {v.variant_id!r}")
        seen_vids.add(v.variant_id)
    if baseline_id not in seen_vids:
        raise ValueError(f"baseline_id {baseline_id!r} not found in variants")
    if not scenarios:
        raise ValueError("scenarios must be non-empty")

    objs = _validate_objectives(objectives)
    primary_obj = objs[0]
    _validate_nonneg_int(budget_k, "budget_k", minimum=1)
    tf = float(_validate_finite_real(tie_fraction, "tie_fraction"))
    if tf < 0.0:
        raise ValueError(f"tie_fraction must be >= 0, got {tie_fraction!r}")
    _validate_nonneg_int(verify_simpy_sample, "verify_simpy_sample", minimum=0)

    diff_sid = diff_scenario_id if diff_scenario_id is not None else next(iter(scenarios))
    if diff_sid not in scenarios:
        raise ValueError(f"diff_scenario_id {diff_sid!r} not found in scenarios")

    if not acknowledged_risks:
        ack_map: dict[str, str] = {}
    elif isinstance(acknowledged_risks, Mapping):
        ack_map = {str(k): str(v) for k, v in acknowledged_risks.items()}
    else:
        raise ValueError("acknowledged_risks must be a mapping or None")

    t_total_start = time.perf_counter()
    replay_cache: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    model_cache: dict[str, tuple[Model, dict[str, Any], dict[str, Any]]] = {}
    compiled_models: dict[tuple[str, str], Model] = {}
    sha_by_var_scen: dict[tuple[str, str], str] = {}
    cache_hits = 0
    exact_runs = 0
    exact_wall_s = 0.0

    records_by_scenario: dict[str, list[EvaluationRecord]] = {sid: [] for sid in scenarios}
    evaluations: list[dict[str, Any]] = []

    for sid, sparams in scenarios.items():
        s_dict = dict(sparams)
        for v in variant_list:
            model = _compile_model(v.build_model(dict(s_dict)))
            sha = model.sha256
            compiled_models[(v.variant_id, sid)] = model
            sha_by_var_scen[(v.variant_id, sid)] = sha

            if sha in replay_cache:
                cache_hits += 1
                artifacts, bottleneck = replay_cache[sha]
                wall = 0.0
            else:
                exact_runs += 1
                t0 = time.perf_counter()
                if replay_fn is not None:
                    artifacts = replay_fn(model)
                else:
                    artifacts = replay_with_artifacts(model, scheduler=scheduler)
                wall = max(0.0, time.perf_counter() - t0)
                exact_wall_s += wall
                bottleneck = extract_bottleneck(artifacts)
                replay_cache[sha] = (artifacts, bottleneck)
                model_cache[sha] = (
                    model,
                    {"variant_id": v.variant_id, **v.params},
                    dict(s_dict),
                )

            call_params = {"variant_id": v.variant_id, **v.params}
            obj_map, metrics_map = extract_metrics(artifacts, dict(call_params), dict(s_dict))
            c_map, status = evaluate_constraints(metrics_map, constraints)
            fidelity = _infer_fidelity(artifacts, v.evidence, replay_fn is not None)
            rec = EvaluationRecord(
                candidate_id=v.variant_id,
                scenario_id=sid,
                params=dict(call_params),
                objectives=dict(obj_map),
                constraints=c_map,
                status=status,
                model_sha256=sha,
                bottleneck=bottleneck,
                eval_wall_s=wall,
                fidelity=fidelity,
                evidence=v.evidence,
            )
            records_by_scenario[sid].append(rec)
            evaluations.append(_record_to_dict(rec))

    # Auto structural model_diff relative to baseline_id at diff_sid.
    base_model = compiled_models[(baseline_id, diff_sid)]
    model_diffs: dict[str, dict[str, Any]] = {}
    for v in variant_list:
        if v.variant_id == baseline_id:
            continue
        model_diffs[v.variant_id] = model_diff(
            base_model,
            compiled_models[(v.variant_id, diff_sid)],
            base_label=baseline_id,
            target_label=v.variant_id,
        )

    shortlist_raw = select_shortlist(
        records_by_scenario,
        objs,
        budget_k=budget_k,
        tie_fraction=tf,
        primary_objective=primary_obj.name,
    )
    pareto_by_scenario = shortlist_raw["pareto_by_scenario"]
    bottleneck_shifts = detect_bottleneck_shifts(evaluations, reference_id=baseline_id)

    # Optional competing-hypothesis evaluation and VoI probe planning.
    hyp_eval: dict[str, Any] | None = None
    if hypotheses:
        hyp_eval = evaluate_hypotheses(
            hypotheses,
            anchor_predictions or {},
            observations,
        )

    probe_plan: dict[str, Any] | None = None
    if hypotheses and probes and probe_predictions is not None:
        if decision_regret_span is None:
            r_span = _auto_decision_regret_span(
                hypotheses,
                hyp_eval,
                records_by_scenario,
                primary_obj,
                shortlist_raw,
                seen_vids,
            )
        else:
            r_span = float(_validate_finite_real(decision_regret_span, "decision_regret_span"))
        probe_plan = plan_discriminating_probes(
            hypotheses,
            probe_predictions,
            probes,
            evaluation=hyp_eval,
            decision_regret_span=r_span,
        )

    # Optional dual-backend SimPyScheduler parity check (lazy import only).
    if verify_simpy_sample == 0:
        simpy_parity: dict[str, Any] = {
            "status": "not_run",
            "requested": 0,
            "checked": 0,
            "checked_models": [],
            "mismatches": [],
        }
    elif replay_fn is not None:
        simpy_parity = {
            "status": "skipped_custom_replay_fn",
            "requested": verify_simpy_sample,
            "checked": 0,
            "checked_models": [],
            "mismatches": [],
        }
    else:
        try:
            import simpy as _simpy  # noqa: F401
            from infrarig.core.schedulers import SimPyScheduler
        except ImportError:
            simpy_parity = {
                "status": "skipped_missing_simpy",
                "requested": verify_simpy_sample,
                "checked": 0,
                "checked_models": [],
                "mismatches": [],
            }
        else:
            priority_shas: list[str] = []
            seen_sha: set[str] = set()
            for sid in scenarios:
                sha = sha_by_var_scen.get((baseline_id, sid))
                if sha and sha not in seen_sha:
                    seen_sha.add(sha)
                    priority_shas.append(sha)
            for vid in shortlist_raw["shortlist_ids"]:
                for sid in scenarios:
                    sha = sha_by_var_scen.get((vid, sid))
                    if sha and sha not in seen_sha:
                        seen_sha.add(sha)
                        priority_shas.append(sha)
            for sid in scenarios:
                for vid in pareto_by_scenario[sid]["front_ids"]:
                    sha = sha_by_var_scen.get((vid, sid))
                    if sha and sha not in seen_sha:
                        seen_sha.add(sha)
                        priority_shas.append(sha)
            for sha in sorted(model_cache):
                if sha not in seen_sha:
                    seen_sha.add(sha)
                    priority_shas.append(sha)

            sample_shas = priority_shas[:verify_simpy_sample]
            mismatches: list[dict[str, Any]] = []
            for sha in sample_shas:
                model, cparams, sparams = model_cache[sha]
                heap_art, _ = replay_cache[sha]
                simpy_art = replay_with_artifacts(model, scheduler=SimPyScheduler)
                heap_end = heap_art["report"].get("simulation_end_ns")
                simpy_end = simpy_art["report"].get("simulation_end_ns")
                if heap_end != simpy_end:
                    mismatches.append(
                        {
                            "model_sha256": sha,
                            "field": "simulation_end_ns",
                            "heap": _json_sanitize(heap_end),
                            "simpy": _json_sanitize(simpy_end),
                        }
                    )
                heap_objs, _ = extract_metrics(heap_art, dict(cparams), dict(sparams))
                simpy_objs, _ = extract_metrics(simpy_art, dict(cparams), dict(sparams))
                for obj in objs:
                    hv = heap_objs.get(obj.name)
                    sv = simpy_objs.get(obj.name)
                    if hv is None or sv is None or not _obj_numeric_equal(hv, sv):
                        mismatches.append(
                            {
                                "model_sha256": sha,
                                "field": f"objective:{obj.name}",
                                "heap": _json_sanitize(hv),
                                "simpy": _json_sanitize(sv),
                            }
                        )
            simpy_parity = {
                "status": "passed" if not mismatches else "failed",
                "requested": verify_simpy_sample,
                "checked": len(sample_shas),
                "checked_models": sample_shas,
                "mismatches": mismatches,
            }

    total_wall_s = max(0.0, time.perf_counter() - t_total_start)
    variants_meta = [
        {
            "variant_id": v.variant_id,
            "label": v.label,
            "evidence": v.evidence,
            "assumptions": list(v.assumptions),
            "metric_focus": list(v.metric_focus),
            "params": _json_sanitize(dict(v.params)),
        }
        for v in variant_list
    ]
    artifacts_sha256 = {
        f"{vid}@{sid}": sha for (vid, sid), sha in sorted(sha_by_var_scen.items())
    }
    cost_accounting = {
        "variants_count": len(variant_list),
        "scenarios_count": len(scenarios),
        "total_pairs": len(variant_list) * len(scenarios),
        "unique_models": len(replay_cache),
        "cache_hits": cache_hits,
        "exact_runs": exact_runs,
        "exact_wall_s": exact_wall_s,
        "total_wall_s": total_wall_s,
        "simpy_parity_status": simpy_parity["status"],
    }

    report = build_research_report(
        study_kind=study_kind,
        baseline_id=baseline_id,
        objectives=objs,
        constraints=constraints,
        records_by_scenario=records_by_scenario,
        model_diffs=model_diffs,
        variants=variants_meta,
        migration_audit=migration_audit,
        acknowledged_risks=ack_map,
        hypothesis_evaluation=hyp_eval,
        probe_plan=probe_plan,
        reversal_boundaries=reversal_boundaries,
        bottleneck_shifts=bottleneck_shifts,
        simpy_parity=simpy_parity,
        cost_accounting=cost_accounting,
        artifacts_sha256=artifacts_sha256,
        budget_k=budget_k,
        tie_fraction=tf,
        primary_objective=primary_obj.name,
        metadata={
            "diff_scenario_id": diff_sid,
            "scenarios": _json_sanitize({sid: dict(sp) for sid, sp in scenarios.items()}),
        },
    )
    json.dumps(report, sort_keys=True, allow_nan=False)
    return report, records_by_scenario


def run_research_study(
    variants: Sequence[VariantSpec],
    extract_metrics: Callable[
        [dict[str, Any], dict[str, Any], dict[str, Any]],
        tuple[dict[str, int | float | Fraction], dict[str, Any]],
    ],
    *,
    baseline_id: str,
    scenarios: Mapping[str, Mapping[str, Any]],
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    budget_k: int = 1,
    tie_fraction: float = 0.03,
    study_kind: StudyKind = "optimization_comparison",
    diff_scenario_id: str | None = None,
    migration_audit: Mapping[str, Any] | None = None,
    acknowledged_risks: Mapping[str, str] | None = None,
    hypotheses: Sequence[HypothesisSpec] = (),
    anchor_predictions: Mapping[str, Mapping[str, float]] | None = None,
    observations: Sequence[ObservationAnchor] = (),
    probes: Sequence[ProbeCandidate] = (),
    probe_predictions: Mapping[str, Mapping[str, Mapping[str, float]]] | None = None,
    decision_regret_span: float | None = None,
    reversal_boundaries: Sequence[Mapping[str, Any]] = (),
    verify_simpy_sample: int = 0,
    scheduler=HeapScheduler,
    replay_fn: Callable[[Model], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Orchestrate a heterogeneous multi-variant research study into a ``schema: 1`` report.

    Mathematical Model:
        Compiles each ``(variant, scenario)`` pair into a Schema v1 ``Model``,
        memoizing replays strictly by canonical ``model.sha256`` (via
        ``replay_with_artifacts`` or optional ``v0.2B`` ``replay_fn``). Invokes
        ``extract_metrics(artifacts, {"variant_id": variant.variant_id, **variant.params}, scenario)``
        and forwards exact ``int``/``Fraction`` objective and constraint values to
        Layer 1 three-valued constraint evaluation, Pareto partitioning, and
        Minimax-Regret Top-K shortlisting. Generates structural ``model_diff()``
        audits relative to ``baseline_id`` at ``diff_scenario_id``, detects
        bottleneck shifts, optionally evaluates competing hypotheses and ranks
        discriminating probes using auto-derived ``R_span`` when
        ``decision_regret_span is None``, and optionally validates up to
        ``verify_simpy_sample`` models against ``SimPyScheduler``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03B.md (Section 4.3),
        infrarig/analysis/research.py, and
        infrarig/library/dse.py.

    Applicability:
        Multi-optimization structural comparisons, cross-model migration studies,
        and hybrid-replay diagnosis over arbitrary InfraRig ``Workspace`` or
        ``Model`` graphs.

    Simplifications & Omissions:
        - Auto-derived ``R_span`` truncates infeasible cross-hypothesis decision
          comparisons to ``1.0`` rather than ``+infinity``.
        - ``SimPyScheduler`` parity checks are skipped when a custom ``replay_fn``
          is supplied or when ``simpy`` is unavailable.
    """
    report, _ = _run_research_study_impl(
        variants,
        extract_metrics,
        baseline_id=baseline_id,
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=budget_k,
        tie_fraction=tie_fraction,
        study_kind=study_kind,
        diff_scenario_id=diff_scenario_id,
        migration_audit=migration_audit,
        acknowledged_risks=acknowledged_risks,
        hypotheses=hypotheses,
        anchor_predictions=anchor_predictions,
        observations=observations,
        probes=probes,
        probe_predictions=probe_predictions,
        decision_regret_span=decision_regret_span,
        reversal_boundaries=reversal_boundaries,
        verify_simpy_sample=verify_simpy_sample,
        scheduler=scheduler,
        replay_fn=replay_fn,
    )
    return report


def run_uncertainty_sensitivity(
    variants: Sequence[VariantSpec],
    extract_metrics: Callable[
        [dict[str, Any], dict[str, Any], dict[str, Any]],
        tuple[dict[str, int | float | Fraction], dict[str, Any]],
    ],
    *,
    factors: Sequence[UncertainFactor],
    baseline_id: str,
    objectives: Sequence[ObjectiveSpec],
    constraints: Sequence[ConstraintSpec] = (),
    mode: Literal["axis_sweep", "cartesian"] = "axis_sweep",
    nominal: Mapping[str, Any] | None = None,
    budget_k: int = 2,
    tie_fraction: float = 0.03,
    primary_objective: str | None = None,
    verify_simpy_sample: int = 0,
    scheduler=HeapScheduler,
    replay_fn: Callable[[Model], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run a no-prior physical-domain uncertainty sensitivity sweep over heterogeneous variants.

    Mathematical Model:
        Expands ``factors`` over their full physically feasible bounds without assuming
        a prior probability density via ``build_no_prior_scenarios(factors, mode=mode,
        nominal=nominal)``:
        - ``mode="axis_sweep"`` produces ``sum_j |S_j|`` one-factor-at-a-time scenarios;
        - ``mode="cartesian"`` produces ``prod_j |S_j|`` joint scenarios.

        Each ``(variant, scenario)`` compiles to a Schema v1 ``Model`` and executes
        through ``run_research_study`` semantics, inheriting ``model.sha256`` replay
        deduplication, baseline structural ``model_diff()``, bottleneck shift detection,
        optional ``SimPyScheduler`` parity checks, and wall-clock-invariant
        ``study_digest``. Exact ``int``/``Fraction`` ``EvaluationRecord`` objects are
        passed directly into ``summarize_uncertainty_sensitivity()`` to compute
        deterministic physical envelopes ``(min, median, max, spread_pct)``,
        Minimax-Regret Top-K shortlists, ranking reversal and feasibility cliff
        brackets, matched-mean shape shifts, and ``HypothesisSpec``-compatible
        ``regime_hypotheses`` suitable for ``plan_discriminating_probes()``.

    Reference(s):
        docs/zh/ARCHITECTURE_V03A.md,
        docs/zh/ARCHITECTURE_V03B.md,
        infrarig/analysis/uncertainty.py, and
        infrarig/library/research.py (``run_research_study``).

    Applicability:
        Layer 2 pre-measurement uncertainty sensitivity analysis for speculative
        decoding acceptance distributions, sparse attention retention/tile-union
        sweeps, routing skew, cache hit rate, or arbitrary bounded model parameters
        across any InfraRig ``Workspace`` or ``Model`` topology.

    Simplifications & Omissions:
        - Envelopes are deterministic physical-domain worst/best bounds, NOT
          statistical confidence intervals or Bayesian posteriors.
        - ``axis_sweep`` omits cross-factor interaction corners; use
          ``mode="cartesian"`` when joint interactions are required.
        - Underlying ``study_report`` shortlists against ``objectives[0]`` while
          ``sensitivity_report`` respects ``primary_objective`` when specified.
        - ``SimPyScheduler`` parity checks are skipped when a custom ``replay_fn``
          is supplied or when ``simpy`` is unavailable.
    """
    scenarios, scenario_meta = build_no_prior_scenarios(
        factors,
        mode=mode,
        nominal=nominal,
    )
    study_report, records_by_scenario = _run_research_study_impl(
        variants,
        extract_metrics,
        baseline_id=baseline_id,
        scenarios=scenarios,
        objectives=objectives,
        constraints=constraints,
        budget_k=budget_k,
        tie_fraction=tie_fraction,
        study_kind="optimization_comparison",
        verify_simpy_sample=verify_simpy_sample,
        scheduler=scheduler,
        replay_fn=replay_fn,
    )
    sensitivity_report = summarize_uncertainty_sensitivity(
        records_by_scenario,
        scenario_meta,
        objectives,
        baseline_id=baseline_id,
        primary_objective=primary_objective,
        tie_fraction=tie_fraction,
        budget_k=budget_k,
    )
    result: dict[str, Any] = {
        "schema": 1,
        "sensitivity_report": sensitivity_report,
        "study_report": study_report,
        "scenarios": scenarios,
        "scenario_meta": scenario_meta,
        "regime_hypotheses": sensitivity_report["regime_hypotheses"],
        "simpy_parity": study_report["simpy_parity"],
        "study_digest": study_report["study_digest"],
    }
    json.dumps(result, sort_keys=True, allow_nan=False)
    return result


def _parse_pos_rational_rate(value: int | str | Fraction, label: str) -> Fraction:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive rational, got {value!r}")
    if isinstance(value, Fraction):
        if value <= 0:
            raise ValueError(f"{label} must be positive, got {value!r}")
        return value
    if type(value) is int:
        if value <= 0:
            raise ValueError(f"{label} must be positive, got {value!r}")
        return Fraction(value)
    if isinstance(value, str) and "/" in value:
        parts = value.split("/")
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            n, d = int(parts[0]), int(parts[1])
            if n > 0 and d > 0:
                return Fraction(n, d)
    raise ValueError(f"{label} must be a positive int, 'p/q' string, or Fraction, got {value!r}")


def derive_two_phase_offload_params(
    *,
    cold_transfer_bytes: int,
    cold_observed_ns: int,
    warm_decode_tokens: int,
    num_experts: int,
    top_k: int,
    cache_slots: int,
    expert_weight_bytes: int,
    layers: int,
    warm_link_rate: int | str | Fraction,
    warm_transfer_ns: int,
) -> dict[str, Any]:
    """Derive exact two-phase (cold fill + warm decode) ``expert_cache_op@1`` calibration parameters.

    Mathematical Model:
        Separates cold cache-warming throughput constraints from steady-state warm decode reuse so
        phase asymmetry does not collapse both regimes into a single biased bandwidth or hit rate:

        1. Cold-fill effective bandwidth ceiling (exact rational ``B/ns``):
               cold_max_rate = cold_transfer_bytes / cold_observed_ns
           Returned as ``int`` when integral or exact ``'p/q'`` rational string otherwise.
        2. Warm decode miss rate per layer on the unthrottled steady-state link ``R_warm``:
               warm_bytes     = warm_transfer_ns * R_warm
               miss_per_layer = warm_bytes / (expert_weight_bytes * layers)
        3. Monotone inversion of the analytical LRU occupancy law over integer basis points
           ``s_bps in [0, 10_000]``:
               m(s_bps) = E_active(N, K, T_warm, s_bps) * (1 - h(N, S, E_active, s_bps))
           Because ``m(s_bps)`` is monotonically non-increasing in ``s_bps``, binary search locates
           the integer ``routing_skew_bps in [0, 10_000]`` minimizing ``|m(s_bps) - miss_per_layer|``
           (clamped to ``0`` when ``miss_per_layer >= m(0)`` and ``10_000`` when
           ``miss_per_layer <= m(10_000)``).
        4. Corresponding warm decode hit rate:
               decode_hit_bps = clamp(round((1 - miss_per_layer / E_active(s_bps)) * 10_000), 0, 10_000)
           (returning ``10_000`` if ``S >= N`` and ``0`` if ``S == 0``).

    Reference(s):
        InfraRig ``infrarig/components/operators/moe.py`` (``_expected_active_experts`` and
        ``_expert_cache_hit_rate``); two-phase cold/warm hybrid MoE offloading calibration methodology.

    Applicability:
        Vendor-neutral parameter recovery for ``expert_cache_op@1`` when both a cold cache-fill
        anchor and a steady-state warm decode anchor are measured on GPU, NPU, or TPU offload links.

    Simplifications & Omissions:
        - Assumes ``warm_transfer_ns`` reflects link-bound transfer time at ``warm_link_rate`` with
          negligible per-miss driver staging overhead (subtract ``miss_overhead_ns`` beforehand if
          significant).
        - Quantizes ``routing_skew_bps`` and ``decode_hit_bps`` to integer basis points ``[0, 10_000]``.
    """
    _require_pos_int(cold_transfer_bytes, "cold_transfer_bytes")
    _require_pos_int(cold_observed_ns, "cold_observed_ns")
    _require_pos_int(warm_decode_tokens, "warm_decode_tokens")
    _require_pos_int(num_experts, "num_experts")
    _require_pos_int(top_k, "top_k")
    if top_k > num_experts:
        raise ValueError(f"top_k ({top_k}) must not exceed num_experts ({num_experts})")
    _require_nonneg_int(cache_slots, "cache_slots")
    if cache_slots > num_experts:
        raise ValueError(f"cache_slots ({cache_slots}) must not exceed num_experts ({num_experts})")
    _require_pos_int(expert_weight_bytes, "expert_weight_bytes")
    _require_pos_int(layers, "layers")
    _require_nonneg_int(warm_transfer_ns, "warm_transfer_ns")
    link_rate = _parse_pos_rational_rate(warm_link_rate, "warm_link_rate")

    cold_rate = Fraction(cold_transfer_bytes, cold_observed_ns)
    cold_max_rate: int | str = (
        cold_rate.numerator
        if cold_rate.denominator == 1
        else f"{cold_rate.numerator}/{cold_rate.denominator}"
    )

    warm_bytes = Fraction(warm_transfer_ns) * link_rate
    miss_per_layer = warm_bytes / (expert_weight_bytes * layers)

    def _misses_at(skew_bps: int) -> Fraction:
        active = _expected_active_experts(num_experts, top_k, warm_decode_tokens, skew_bps)
        hit = _expert_cache_hit_rate(
            num_experts=num_experts,
            cache_slots=cache_slots,
            active_experts=active,
            routing_skew_bps=skew_bps,
            is_prefill=False,
            prefill_hit_bps=None,
            decode_hit_bps=None,
        )
        return active * (Fraction(1) - hit)

    m_lo = _misses_at(0)
    m_hi = _misses_at(10_000)
    if miss_per_layer >= m_lo:
        best_skew = 0
    elif miss_per_layer <= m_hi:
        best_skew = 10_000
    else:
        lo, hi = 0, 10_000
        while lo < hi:
            mid = (lo + hi) // 2
            if _misses_at(mid) > miss_per_layer:
                lo = mid + 1
            else:
                hi = mid
        cand_lo = max(0, lo - 1)
        best_skew = (
            cand_lo
            if abs(_misses_at(cand_lo) - miss_per_layer) <= abs(_misses_at(lo) - miss_per_layer)
            else lo
        )

    if cache_slots >= num_experts:
        decode_hit_bps = 10_000
    elif cache_slots == 0:
        decode_hit_bps = 0
    else:
        active_hat = _expected_active_experts(num_experts, top_k, warm_decode_tokens, best_skew)
        hit_obs = Fraction(1) - (miss_per_layer / active_hat) if active_hat > 0 else Fraction(1)
        decode_hit_bps = max(0, min(10_000, round(hit_obs * 10_000)))

    return {
        "cold_max_rate": cold_max_rate,
        "decode_hit_bps": decode_hit_bps,
        "routing_skew_bps": best_skew,
    }


_VALID_EP_POLICIES = ("none", "global", "hierarchical")


def _format_exact_rational(value: Fraction) -> int | str:
    return value.numerator if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _parse_nonneg_exact_load(value: Any, label: str) -> Fraction:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a nonnegative int or Fraction, got {value!r}")
    if isinstance(value, Fraction):
        if value < 0:
            raise ValueError(f"{label} must be nonnegative, got {value!r}")
        return value
    if type(value) is int:
        if value < 0:
            raise ValueError(f"{label} must be nonnegative, got {value!r}")
        return Fraction(value)
    raise ValueError(f"{label} must be a nonnegative int or Fraction, got {value!r}")


def _replicate_experts_greedy(
    expert_ids: Sequence[int],
    loads: Sequence[Fraction],
    extra_slots: int,
) -> dict[int, int]:
    counts = {eid: 1 for eid in expert_ids}
    for _ in range(extra_slots):
        best_id = min(
            expert_ids,
            key=lambda eid: (-Fraction(loads[eid], counts[eid]), eid),
        )
        counts[best_id] += 1
    return counts


def _lpt_pack_equal_bins(
    items: Sequence[tuple[int, Fraction]],
    num_bins: int,
) -> tuple[list[list[int]], list[Fraction]]:
    cap = len(items) // num_bins
    ordered = sorted(items, key=lambda pair: (-pair[1], pair[0]))
    bin_items: list[list[int]] = [[] for _ in range(num_bins)]
    bin_loads: list[Fraction] = [Fraction(0) for _ in range(num_bins)]
    for item_id, item_load in ordered:
        best_bin = min(
            (b for b in range(num_bins) if len(bin_items[b]) < cap),
            key=lambda b: (bin_loads[b], b),
        )
        bin_items[best_bin].append(item_id)
        bin_loads[best_bin] += item_load
    return bin_items, bin_loads


@dataclass(frozen=True)
class EPStragglerProfile:
    """Immutable exact-rational expert-parallel straggler and traffic-locality profile.

    Mathematical Model:
        Captures the static contiguous-partition straggler ratio
        ``raw_straggler_factor = max_r(L_r^raw) / mean_r(L_r^raw)``, the post-placement
        ratio ``balanced_straggler_factor = max_r(L_r^bal) / mean_r(L_r^bal)``, and the
        normalized cross-node traffic multiplier ``inter_node_traffic_scale`` in ``[0, 1]``
        (``0`` when ``num_nodes == 1``) derived by ``derive_ep_straggler_profile()``.
        All load and ratio fields are stored as exact ``fractions.Fraction`` values.

    Reference(s):
        docs/zh/ARCHITECTURE_V05B.md (Section 3.1.2) and ``deepseek-ai/EPLB``
        load-balanced expert replication and packing formulation.

    Applicability:
        Inputs to ``hier_collective@1`` (``straggler_factor``, ``inter_traffic_scale``)
        and ``grouped_moe_op@1`` (``straggler_factor``) for large-scale EP cluster
        extrapolation without instantiating ``N x N`` per-rank graphs.

    Simplifications & Omissions:
        Serialization via ``to_dict()`` emits exact ``int`` or ``'p/q'`` rational strings
        for ``Fraction`` fields so values remain directly accepted by block parameter
        parsers and strict JSON encoders.
    """

    num_experts: int
    num_ranks: int
    num_nodes: int
    num_redundant_experts: int
    policy: str
    raw_straggler_factor: Fraction
    balanced_straggler_factor: Fraction
    inter_node_traffic_scale: Fraction
    replica_counts: tuple[int, ...]
    rank_loads: tuple[Fraction, ...]
    rank_assignments: tuple[tuple[int, ...], ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize profile into a strictly JSON-safe dictionary with exact rationals."""
        out: dict[str, Any] = {
            "num_experts": self.num_experts,
            "num_ranks": self.num_ranks,
            "num_nodes": self.num_nodes,
            "num_redundant_experts": self.num_redundant_experts,
            "policy": self.policy,
            "raw_straggler_factor": _format_exact_rational(self.raw_straggler_factor),
            "balanced_straggler_factor": _format_exact_rational(self.balanced_straggler_factor),
            "inter_node_traffic_scale": _format_exact_rational(self.inter_node_traffic_scale),
            "replica_counts": list(self.replica_counts),
            "rank_loads": [_format_exact_rational(v) for v in self.rank_loads],
            "rank_assignments": [list(a) for a in self.rank_assignments],
        }
        json.dumps(out, sort_keys=True, allow_nan=False)
        return out


def derive_ep_straggler_profile(
    expert_loads: Sequence[int | Fraction],
    *,
    num_ranks: int,
    num_nodes: int = 1,
    num_redundant_experts: int = 0,
    policy: Literal["none", "global", "hierarchical"] = "none",
    num_groups: int = 1,
) -> EPStragglerProfile:
    """Derive exact EP straggler amplification and cross-node traffic scale from expert loads.

    Mathematical Model:
        Given exact nonnegative expert loads ``w_0, ..., w_{E-1}`` with ``W = sum(w_e) > 0``,
        rank count ``R = num_ranks``, node count ``N = num_nodes``, redundant replica count
        ``M = num_redundant_experts``, and group count ``G = num_groups``:

        1. Strict divisibility invariants:
               E >= 1,  R >= 1,  N >= 1,  M >= 0,  W > 0,
               R mod N == 0,  (E + M) mod R == 0,
           when ``policy == "none"`` additionally:
               M == 0  (which implies E mod R == 0),
           and when ``policy == "hierarchical"`` additionally:
               E mod G == 0,  G mod N == 0,  M mod N == 0.
        2. Static contiguous baseline (balanced order-preserving partition):
               q, rem = divmod(E, R),
               rank r receives q + 1 consecutive experts if r < rem else q,
               L_r^raw = sum_{e in raw_assign[r]} w_e,
               raw_straggler_factor = 1  (if R == 1) else max_r(L_r^raw) / (W / R).
        3. Placement policies:
           - ``"none"``: retains static contiguous partition (``replica_counts = (1, ..., 1)``).
           - ``"global"``: greedily increments replica count ``c_e`` ``M`` times, picking
             ``argmax_e (w_e / c_e)`` (tie-breaking on smallest expert ID ``e``); then packs
             all ``E + M`` replicas of weight ``w_e / c_e`` into ``R`` equal-capacity ranks
             via Longest-Processing-Time (LPT) assignment (descending load, tie-break smallest
             expert ID; least-loaded eligible rank, tie-break smallest rank ID).
           - ``"hierarchical"``: partitions contiguous expert groups of size ``E // G`` onto
             ``N`` equal-capacity nodes via LPT on group totals; within each node independently
             runs ``M // N`` greedy replications and LPT packing across that node's ``R // N``
             ranks.
        4. Balanced straggler and cross-node traffic locality:
               balanced_straggler_factor = 1  (if R == 1) else max_r(L_r^bal) / (W / R).
           When ``N == 1``, ``inter_node_traffic_scale = 0``. For ``N > 1``, letting
           ``f_local(e) = |nodes hosting >= 1 replica of e| / N`` under uniform source-node
           demand with local-replica-first routing:
               p_inter = sum_e w_e * (1 - f_local(e)) / W,
               inter_node_traffic_scale = p_inter / ((N - 1) / N)  in [0, 1].
           With zero cross-node replication, ``inter_node_traffic_scale`` equals exactly ``1``.

    Reference(s):
        docs/zh/ARCHITECTURE_V05B.md (Section 3.1.2) and ``deepseek-ai/EPLB``
        (hierarchical and global redundant expert load balancing algorithm).

    Applicability:
        Vendor-neutral offline derivation of exact rational ``straggler_factor`` and
        ``inter_traffic_scale`` parameters for ``hier_collective@1`` and ``grouped_moe_op@1``
        under arbitrary MoE routing histograms (including production shapes where
        ``(E + M) % R == 0`` while ``E % R != 0``). Raises ``ValueError`` loudly on any
        violated divisibility or input constraint.

    Simplifications & Omissions:
        - Models uniform source-node DP token origin and deterministic local-replica-first
          routing when estimating ``inter_node_traffic_scale``.
        - Does not model replica selection jitter among multiple remote nodes or dynamic
          per-step migration overhead between rebalancing epochs.
    """
    if isinstance(expert_loads, (str, bytes)) or not isinstance(expert_loads, Sequence):
        raise ValueError("expert_loads must be a non-empty sequence of nonnegative int or Fraction")
    if len(expert_loads) == 0:
        raise ValueError("expert_loads must be non-empty")
    loads = tuple(
        _parse_nonneg_exact_load(val, f"expert_loads[{idx}]")
        for idx, val in enumerate(expert_loads)
    )
    num_experts = len(loads)
    _require_pos_int(num_ranks, "num_ranks")
    _require_pos_int(num_nodes, "num_nodes")
    _require_nonneg_int(num_redundant_experts, "num_redundant_experts")
    _require_pos_int(num_groups, "num_groups")
    if policy not in _VALID_EP_POLICIES:
        raise ValueError(f"policy must be one of {_VALID_EP_POLICIES}, got {policy!r}")

    total_load = sum(loads, Fraction(0))
    if total_load <= 0:
        raise ValueError("sum(expert_loads) must be strictly positive")
    if num_ranks % num_nodes != 0:
        raise ValueError(f"num_ranks ({num_ranks}) must be divisible by num_nodes ({num_nodes})")
    if (num_experts + num_redundant_experts) % num_ranks != 0:
        raise ValueError(
            f"(num_experts + num_redundant_experts) ({num_experts + num_redundant_experts}) "
            f"must be divisible by num_ranks ({num_ranks})"
        )
    if policy == "none" and num_redundant_experts != 0:
        raise ValueError(
            f"num_redundant_experts ({num_redundant_experts}) must be 0 when policy == 'none'"
        )
    if policy == "hierarchical":
        if num_experts % num_groups != 0:
            raise ValueError(
                f"num_experts ({num_experts}) must be divisible by num_groups ({num_groups})"
            )
        if num_groups % num_nodes != 0:
            raise ValueError(
                f"num_groups ({num_groups}) must be divisible by num_nodes ({num_nodes})"
            )
        if num_redundant_experts % num_nodes != 0:
            raise ValueError(
                f"num_redundant_experts ({num_redundant_experts}) must be divisible by "
                f"num_nodes ({num_nodes}) for hierarchical policy"
            )

    q, rem = divmod(num_experts, num_ranks)
    raw_assign_list: list[tuple[int, ...]] = []
    start = 0
    for r in range(num_ranks):
        count = q + 1 if r < rem else q
        raw_assign_list.append(tuple(range(start, start + count)))
        start += count
    raw_assignments = tuple(raw_assign_list)
    raw_loads = tuple(sum((loads[e] for e in assigned), Fraction(0)) for assigned in raw_assignments)
    mean_load = total_load / num_ranks
    raw_straggler = Fraction(1) if num_ranks == 1 else max(raw_loads) / mean_load

    if policy == "none":
        replica_counts = tuple(1 for _ in range(num_experts))
        rank_assignments = raw_assignments
        rank_loads = raw_loads
    elif policy == "global":
        counts_map = _replicate_experts_greedy(range(num_experts), loads, num_redundant_experts)
        replica_counts = tuple(counts_map[e] for e in range(num_experts))
        items: list[tuple[int, Fraction]] = []
        for eid in range(num_experts):
            per_rep = Fraction(loads[eid], counts_map[eid])
            for _ in range(counts_map[eid]):
                items.append((eid, per_rep))
        packed_items, packed_loads = _lpt_pack_equal_bins(items, num_ranks)
        rank_assignments = tuple(tuple(slot) for slot in packed_items)
        rank_loads = tuple(packed_loads)
    else:
        # policy == "hierarchical"
        experts_per_group = num_experts // num_groups
        group_items: list[tuple[int, Fraction]] = []
        group_experts: list[tuple[int, ...]] = []
        for gid in range(num_groups):
            g_ids = tuple(range(gid * experts_per_group, (gid + 1) * experts_per_group))
            group_experts.append(g_ids)
            group_items.append((gid, sum((loads[e] for e in g_ids), Fraction(0))))
        node_groups, _ = _lpt_pack_equal_bins(group_items, num_nodes)

        ranks_per_node = num_ranks // num_nodes
        extra_per_node = num_redundant_experts // num_nodes
        counts_list = [1] * num_experts
        all_rank_assignments: list[tuple[int, ...]] = []
        all_rank_loads: list[Fraction] = []
        for node_id in range(num_nodes):
            node_eids = sorted(eid for gid in node_groups[node_id] for eid in group_experts[gid])
            node_counts = _replicate_experts_greedy(node_eids, loads, extra_per_node)
            node_items: list[tuple[int, Fraction]] = []
            for eid in node_eids:
                counts_list[eid] = node_counts[eid]
                per_rep = Fraction(loads[eid], node_counts[eid])
                for _ in range(node_counts[eid]):
                    node_items.append((eid, per_rep))
            packed_items, packed_loads = _lpt_pack_equal_bins(node_items, ranks_per_node)
            all_rank_assignments.extend(tuple(slot) for slot in packed_items)
            all_rank_loads.extend(packed_loads)
        replica_counts = tuple(counts_list)
        rank_assignments = tuple(all_rank_assignments)
        rank_loads = tuple(all_rank_loads)

    balanced_straggler = Fraction(1) if num_ranks == 1 else max(rank_loads) / mean_load

    if num_nodes == 1:
        inter_node_traffic_scale = Fraction(0)
    else:
        ranks_per_node = num_ranks // num_nodes
        hosting_nodes: list[set[int]] = [set() for _ in range(num_experts)]
        for r, assigned in enumerate(rank_assignments):
            node_id = r // ranks_per_node
            for eid in assigned:
                hosting_nodes[eid].add(node_id)
        p_inter = (
            sum(
                (
                    loads[eid] * (Fraction(1) - Fraction(len(hosting_nodes[eid]), num_nodes))
                    for eid in range(num_experts)
                ),
                Fraction(0),
            )
            / total_load
        )
        p_unif = Fraction(num_nodes - 1, num_nodes)
        inter_node_traffic_scale = p_inter / p_unif

    return EPStragglerProfile(
        num_experts=num_experts,
        num_ranks=num_ranks,
        num_nodes=num_nodes,
        num_redundant_experts=num_redundant_experts,
        policy=policy,
        raw_straggler_factor=raw_straggler,
        balanced_straggler_factor=balanced_straggler,
        inter_node_traffic_scale=inter_node_traffic_scale,
        replica_counts=replica_counts,
        rank_loads=rank_loads,
        rank_assignments=rank_assignments,
    )


def derive_rank_skew_ns(single_rank_jitter_ns: int | float, ranks: int) -> int:
    """Estimate multi-rank collective launch/barrier skew in integer nanoseconds.

    Mathematical Model:
        Approximates the expected maximum order statistic across ``R = ranks``
        independent zero-mean Gaussian launch-jitter draws with standard deviation
        ``sigma = single_rank_jitter_ns``:
            rank_skew_ns = 0                                   if R == 1 or sigma == 0
                         = floor(sigma * sqrt(2 * ln(R)))      otherwise.

    Reference(s):
        docs/zh/ARCHITECTURE_V05B.md (Section 3.1.2); Vidur multi-rank collective
        synchronization jitter modeling.

    Applicability:
        Converts a measured or assumed per-rank launch jitter standard deviation into
        the deterministic ``rank_skew_ns`` parameter accepted by collective blocks.

    Simplifications & Omissions:
        Uses the leading-order asymptotic Gaussian maximum ``sigma * sqrt(2 ln R)``
        and omits the ``- (ln ln R + ln 4pi) / (2 sqrt(2 ln R))`` Gumbel shift,
        cross-rank clock correlation, and heavy-tailed OS/fabric interference spikes.
    """
    _require_pos_int(ranks, "ranks")
    jitter = _validate_finite_real(single_rank_jitter_ns, "single_rank_jitter_ns")
    jitter_f = float(jitter)
    if jitter_f < 0.0:
        raise ValueError(f"single_rank_jitter_ns must be nonnegative, got {single_rank_jitter_ns!r}")
    if ranks == 1 or jitter_f == 0.0:
        return 0
    return int(math.floor(jitter_f * math.sqrt(2.0 * math.log(ranks))))


@dataclass(frozen=True)
class StaticPDRatioCandidate:
    """Single coprime ``xPyD`` cluster ratio evaluated under the static linear baseline.

    Mathematical Model:
        For ``rp`` prefill nodes and ``rd`` decode nodes with per-node capacities
        ``p_qps`` and ``d_qps`` and safety discount ``delta in (0, 1]``:
            p_cap = rp * p_qps,  d_cap = rd * d_qps,
            qps_ceiling = min(p_cap, d_cap),  qps_conservative = qps_ceiling * delta,
            headroom_pct = 0  if p_cap == d_cap  else (max - min) / max * 100,
            balance_score = (output_tps_ceiling / total_gpus)
                            * (1 - 0.015 * max(0, min(rp, rd) - 1)).

    Reference(s):
        docs/zh/ARCHITECTURE_V05B.md (Section 3.3.3) and ``mantuoluozk/pd-bench``
        ``calculator.py`` static ``xPyD`` ratio sizing baseline.

    Applicability:
        Reference analytical baseline for comparing static linear sizing against
        discrete-event ``xPyD`` cluster simulations.

    Simplifications & Omissions:
        Ignores bursty arrivals, RDMA brownouts, KV-cache capacity cliffs, shared
        prefix eviction, and live-migration downtime stalls.
    """

    ratio_label: str
    num_p_nodes: int
    num_d_nodes: int
    p_gpus: int
    d_gpus: int
    total_gpus: int
    p_capacity_qps: float
    d_capacity_qps: float
    qps_ceiling: float
    qps_conservative: float
    input_tps_ceiling: float
    output_tps_ceiling: float
    input_tps_conservative: float
    output_tps_conservative: float
    output_tps_per_gpu_ceiling: float
    output_tps_per_gpu_conservative: float
    bottleneck: Literal["P", "D", "balanced"]
    headroom_pct: float
    balance_score: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate metrics into a strictly JSON-safe dictionary."""
        out: dict[str, Any] = {
            "ratio_label": self.ratio_label,
            "num_p_nodes": self.num_p_nodes,
            "num_d_nodes": self.num_d_nodes,
            "p_gpus": self.p_gpus,
            "d_gpus": self.d_gpus,
            "total_gpus": self.total_gpus,
            "p_capacity_qps": _json_number(self.p_capacity_qps, "p_capacity_qps"),
            "d_capacity_qps": _json_number(self.d_capacity_qps, "d_capacity_qps"),
            "qps_ceiling": _json_number(self.qps_ceiling, "qps_ceiling"),
            "qps_conservative": _json_number(self.qps_conservative, "qps_conservative"),
            "input_tps_ceiling": _json_number(self.input_tps_ceiling, "input_tps_ceiling"),
            "output_tps_ceiling": _json_number(self.output_tps_ceiling, "output_tps_ceiling"),
            "input_tps_conservative": _json_number(
                self.input_tps_conservative, "input_tps_conservative"
            ),
            "output_tps_conservative": _json_number(
                self.output_tps_conservative, "output_tps_conservative"
            ),
            "output_tps_per_gpu_ceiling": _json_number(
                self.output_tps_per_gpu_ceiling, "output_tps_per_gpu_ceiling"
            ),
            "output_tps_per_gpu_conservative": _json_number(
                self.output_tps_per_gpu_conservative, "output_tps_per_gpu_conservative"
            ),
            "bottleneck": self.bottleneck,
            "headroom_pct": _json_number(self.headroom_pct, "headroom_pct"),
            "balance_score": _json_number(self.balance_score, "balance_score"),
        }
        json.dumps(out, sort_keys=True, allow_nan=False)
        return out


@dataclass(frozen=True)
class StaticPDSizingResult:
    """Result bundle from ``estimate_static_pd_sizing()``.

    Mathematical Model:
        Stores the input node rates, token lengths, discount factor, ideal decode-to-prefill
        node ratio ``ideal_d_per_p = p_qps / d_qps``, the top-ranked ``recommended``
        candidate, and all evaluated coprime candidates ordered by descending
        ``balance_score``.

    Reference(s):
        docs/zh/ARCHITECTURE_V05B.md (Section 3.3.3) and ``mantuoluozk/pd-bench``
        ``calculator.py``.

    Applicability:
        Static baseline comparison output alongside DES-based ``xPyD`` cluster studies.

    Simplifications & Omissions:
        Represents steady-state linear node-rate composition only; does not emit
        tail-latency distributions or per-request joint goodput.
    """

    p_qps: float
    d_qps: float
    input_len: int
    output_len: int
    p_gpus_per_node: int
    d_gpus_per_node: int
    discount: float
    ideal_d_per_p: float
    recommended: StaticPDRatioCandidate
    candidates: tuple[StaticPDRatioCandidate, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize sizing result and ranked candidates into a strictly JSON-safe dictionary."""
        out: dict[str, Any] = {
            "p_qps": _json_number(self.p_qps, "p_qps"),
            "d_qps": _json_number(self.d_qps, "d_qps"),
            "input_len": self.input_len,
            "output_len": self.output_len,
            "p_gpus_per_node": self.p_gpus_per_node,
            "d_gpus_per_node": self.d_gpus_per_node,
            "discount": _json_number(self.discount, "discount"),
            "ideal_d_per_p": _json_number(self.ideal_d_per_p, "ideal_d_per_p"),
            "recommended": self.recommended.to_dict(),
            "candidates": [c.to_dict() for c in self.candidates],
        }
        json.dumps(out, sort_keys=True, allow_nan=False)
        return out


def estimate_static_pd_sizing(
    p_qps: float,
    d_qps: float,
    *,
    input_len: int,
    output_len: int,
    p_gpus_per_node: int = 8,
    d_gpus_per_node: int = 8,
    discount: float = 0.90,
    max_nodes_per_side: int = 16,
) -> StaticPDSizingResult:
    """Compute the static linear ``xPyD`` cluster ratio baseline for disaggregated serving.

    Mathematical Model:
        Given single-node sustainable prefill throughput ``p_qps > 0`` and decode
        throughput ``d_qps > 0`` with ideal ratio ``r* = p_qps / d_qps``:

        1. Enumerates coprime node pairs ``(rp, rd)`` with ``1 <= rp, rd <= max_nodes_per_side``
           by rounding ``rp * r*`` to clamped ``floor`` and ``ceil`` neighbors and keeping
           pairs with ``gcd(rp, rd) == 1``.
        2. Evaluates each pair under the linear bottleneck formula:
               p_cap = rp * p_qps,  d_cap = rd * d_qps,
               qps_ceiling = min(p_cap, d_cap),
               qps_conservative = qps_ceiling * discount,
               output_tps_ceiling = qps_ceiling * output_len,
               balance_score = (output_tps_ceiling / total_gpus)
                               * (1 - 0.015 * max(0, min(rp, rd) - 1)).
        3. Ranks candidates by descending ``balance_score`` (tie-breaking on ascending
           ``total_gpus``, ``rp``, ``rd``) and returns the top entry as ``recommended``.

    Reference(s):
        docs/zh/ARCHITECTURE_V05B.md (Section 3.3.3) and ``mantuoluozk/pd-bench``
        ``calculator.py`` static ratio calculator.

    Applicability:
        Explicit event-free heuristic baseline used to quantify where steady-state
        linear sizing holds versus where arrival burstiness, fabric brownouts,
        D-side prefix sharing, or migration stalls cause divergence in DES replay.

    Simplifications & Omissions:
        - Assumes throughput scales linearly with node count and applies a single
          caller-supplied scalar ``discount`` instead of modeling queuing, KV-transfer
          contention, or per-request TTFT/TPOT SLO constraints.
        - ``discount=0.90`` is an explicit caller-configurable baseline default, not a
          calibrated hardware constant.
    """
    p_qps_f = float(_validate_finite_real(p_qps, "p_qps"))
    d_qps_f = float(_validate_finite_real(d_qps, "d_qps"))
    if p_qps_f <= 0.0:
        raise ValueError(f"p_qps must be strictly positive, got {p_qps!r}")
    if d_qps_f <= 0.0:
        raise ValueError(f"d_qps must be strictly positive, got {d_qps!r}")
    _require_pos_int(input_len, "input_len")
    _require_pos_int(output_len, "output_len")
    _require_pos_int(p_gpus_per_node, "p_gpus_per_node")
    _require_pos_int(d_gpus_per_node, "d_gpus_per_node")
    _require_pos_int(max_nodes_per_side, "max_nodes_per_side")
    discount_f = float(_validate_finite_real(discount, "discount"))
    if discount_f <= 0.0 or discount_f > 1.0:
        raise ValueError(f"discount must be in (0, 1], got {discount!r}")

    ideal_d_per_p = p_qps_f / d_qps_f
    pairs: set[tuple[int, int]] = set()
    for rp in range(1, max_nodes_per_side + 1):
        target_rd = rp * ideal_d_per_p
        for raw_rd in (math.floor(target_rd), math.ceil(target_rd)):
            rd = max(1, min(max_nodes_per_side, raw_rd))
            if math.gcd(rp, rd) == 1:
                pairs.add((rp, rd))

    candidates: list[StaticPDRatioCandidate] = []
    for rp, rd in pairs:
        p_gpus = rp * p_gpus_per_node
        d_gpus = rd * d_gpus_per_node
        total_gpus = p_gpus + d_gpus
        p_cap = rp * p_qps_f
        d_cap = rd * d_qps_f
        qps_ceil = min(p_cap, d_cap)
        qps_cons = qps_ceil * discount_f
        in_ceil = qps_ceil * input_len
        out_ceil = qps_ceil * output_len
        in_cons = qps_cons * input_len
        out_cons = qps_cons * output_len
        out_per_gpu_ceil = out_ceil / total_gpus
        out_per_gpu_cons = out_cons / total_gpus
        if math.isclose(p_cap, d_cap, rel_tol=1e-12, abs_tol=1e-12):
            bottleneck: Literal["P", "D", "balanced"] = "balanced"
            headroom_pct = 0.0
        elif p_cap < d_cap:
            bottleneck = "P"
            headroom_pct = ((d_cap - p_cap) / d_cap) * 100.0
        else:
            bottleneck = "D"
            headroom_pct = ((p_cap - d_cap) / p_cap) * 100.0
        penalty = 1.0 - 0.015 * max(0, min(rp, rd) - 1)
        balance_score = out_per_gpu_ceil * penalty
        candidates.append(
            StaticPDRatioCandidate(
                ratio_label=f"{rp}P{rd}D",
                num_p_nodes=rp,
                num_d_nodes=rd,
                p_gpus=p_gpus,
                d_gpus=d_gpus,
                total_gpus=total_gpus,
                p_capacity_qps=p_cap,
                d_capacity_qps=d_cap,
                qps_ceiling=qps_ceil,
                qps_conservative=qps_cons,
                input_tps_ceiling=in_ceil,
                output_tps_ceiling=out_ceil,
                input_tps_conservative=in_cons,
                output_tps_conservative=out_cons,
                output_tps_per_gpu_ceiling=out_per_gpu_ceil,
                output_tps_per_gpu_conservative=out_per_gpu_cons,
                bottleneck=bottleneck,
                headroom_pct=headroom_pct,
                balance_score=balance_score,
            )
        )

    candidates.sort(key=lambda c: (-c.balance_score, c.total_gpus, c.num_p_nodes, c.num_d_nodes))
    return StaticPDSizingResult(
        p_qps=p_qps_f,
        d_qps=d_qps_f,
        input_len=input_len,
        output_len=output_len,
        p_gpus_per_node=p_gpus_per_node,
        d_gpus_per_node=d_gpus_per_node,
        discount=discount_f,
        ideal_d_per_p=ideal_d_per_p,
        recommended=candidates[0],
        candidates=tuple(candidates),
    )


__all__ = [
    "EPStragglerProfile",
    "ModelProfile",
    "StaticPDRatioCandidate",
    "StaticPDSizingResult",
    "VariantSpec",
    "audit_model_migration",
    "derive_ep_straggler_profile",
    "derive_rank_skew_ns",
    "derive_two_phase_offload_params",
    "device_from_dict",
    "estimate_static_pd_sizing",
    "quant_policy_from_spec",
    "run_research_study",
    "run_uncertainty_sensitivity",
]
