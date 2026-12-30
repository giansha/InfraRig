"""Discover and replace versioned model blocks on the existing assembly interface."""

from .arch import (
    DraftMemorySpec,
    EfficiencySpec,
    GraphCaptureMemorySpec,
    MemoryBudget,
    MemorySpillRegime,
    ModelArch,
    ParallelSpec,
    RecurrentStateMemorySpec,
    RuntimeMemorySpec,
    derive_layer_params,
    derive_operator_specs,
    estimate_draft_memory_bytes,
    estimate_graph_capture_bytes,
    estimate_memory_budget,
    estimate_recurrent_state_bytes,
    estimate_runtime_memory_bytes,
    evaluate_memory_spill_regime,
)
from .calibration import (
    BenchPlan,
    BenchRunResult,
    BenchTask,
    CalibrationRecord,
    CalibrationStore,
    build_bench_plan,
    make_pytorch_runner,
    run_microbench,
)
from .catalog import components, describe, refine
from .dse import (
    DesignAxis,
    DesignSpace,
    detect_bottleneck_shifts,
    extract_bottleneck,
    run_workspace_dse,
)
from .ep import TokenBatch
from .hardware import (
    GPU,
    NPU,
    TPU,
    ComputeUnitSpec,
    DevicePorts,
    DeviceSpec,
    DispatchSpec,
    MemoryTierSpec,
    NodePorts,
    NodeSpec,
    device,
    gpu,
    gpu_node,
    node,
)
from .quant import (
    BF16,
    FP8,
    FP16,
    FP32,
    INT8,
    MXFP4,
    NVFP4,
    Q8_0,
    W4A16_G128,
    DType,
    QuantPolicy,
    QuantRule,
)
from .recipes import paired_windows
from .research import (
    EPStragglerProfile,
    ModelProfile,
    StaticPDRatioCandidate,
    StaticPDSizingResult,
    VariantSpec,
    audit_model_migration,
    derive_ep_straggler_profile,
    derive_rank_skew_ns,
    device_from_dict,
    estimate_static_pd_sizing,
    quant_policy_from_spec,
    run_research_study,
    run_uncertainty_sensitivity,
)
from .runner import replay
from .whatif import WhatIfSandbox, extract_actor_stages
from .workspace import Block, Workspace, subsystem
from .analytical import execution_device, routed_device
from infrarig.analysis.whatif import (
    CalibrationAnchorSpec,
    CalibrationEnvelope,
    WhatIfLedger,
    audit_model_invariants,
)


def templates():
    """Discover public builders alongside the component catalog."""
    from inspect import Parameter, signature

    def spec(builder):
        params = signature(builder).parameters
        return {
            "builder": f"infrarig.library.{builder.__name__}",
            "required": [k for k, p in params.items() if k != "w" and p.default is Parameter.empty],
            "defaults": {
                k: p.default for k, p in params.items() if p.default is not Parameter.empty
            },
            "description": builder.__doc__,
        }

    return {
        fn.__name__ + "@1": spec(fn)
        for fn in (paired_windows, device, node, gpu, gpu_node, execution_device, routed_device)
    }


__all__ = [
    "execution_device",
    "routed_device",
    "BF16",
    "BenchPlan",
    "BenchRunResult",
    "BenchTask",
    "Block",
    "CalibrationAnchorSpec",
    "CalibrationEnvelope",
    "CalibrationRecord",
    "CalibrationStore",
    "ComputeUnitSpec",
    "DType",
    "DesignAxis",
    "DesignSpace",
    "DevicePorts",
    "DeviceSpec",
    "DispatchSpec",
    "DraftMemorySpec",
    "EPStragglerProfile",
    "EfficiencySpec",
    "FP16",
    "FP32",
    "FP8",
    "GPU",
    "GraphCaptureMemorySpec",
    "INT8",
    "MXFP4",
    "MemoryBudget",
    "MemorySpillRegime",
    "MemoryTierSpec",
    "ModelArch",
    "ModelProfile",
    "NPU",
    "NVFP4",
    "NodePorts",
    "NodeSpec",
    "ParallelSpec",
    "Q8_0",
    "QuantPolicy",
    "QuantRule",
    "RecurrentStateMemorySpec",
    "RuntimeMemorySpec",
    "StaticPDRatioCandidate",
    "StaticPDSizingResult",
    "TPU",
    "TokenBatch",
    "VariantSpec",
    "W4A16_G128",
    "WhatIfLedger",
    "WhatIfSandbox",
    "Workspace",
    "audit_model_invariants",
    "audit_model_migration",
    "build_bench_plan",
    "components",
    "derive_ep_straggler_profile",
    "derive_layer_params",
    "derive_operator_specs",
    "derive_rank_skew_ns",
    "describe",
    "detect_bottleneck_shifts",
    "device",
    "device_from_dict",
    "estimate_draft_memory_bytes",
    "estimate_graph_capture_bytes",
    "estimate_memory_budget",
    "estimate_recurrent_state_bytes",
    "estimate_runtime_memory_bytes",
    "estimate_static_pd_sizing",
    "evaluate_memory_spill_regime",
    "extract_actor_stages",
    "extract_bottleneck",
    "gpu",
    "gpu_node",
    "make_pytorch_runner",
    "node",
    "paired_windows",
    "quant_policy_from_spec",
    "refine",
    "replay",
    "run_microbench",
    "run_research_study",
    "run_uncertainty_sensitivity",
    "run_workspace_dse",
    "subsystem",
    "templates",
]
