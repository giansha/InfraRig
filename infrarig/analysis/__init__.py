"""Non-interfering analysis, Perfetto trace and topology export for simulations."""

from .dse import (
    ConstraintSpec,
    EvaluationRecord,
    ObjectiveSpec,
    evaluate_constraints,
    export_dse_markdown,
    export_dse_svg,
    pareto_frontier,
    scan_2d_phase_diagram,
    scan_reversal_boundaries,
    select_shortlist,
)
from .hybrid_replay import (
    ClockValidationError,
    ObservedSlice,
    TraceWindow,
    hybrid_replay_registry,
    locate_earliest_divergence,
    run_hybrid_replay,
    to_perfetto_comparison,
    trace_window_from_p0_summary,
    validate_observed_trace,
    validate_p0_trace_json,
)
from .intervals import summarize, summarize_by_scope
from .roofline import RooflineGap, roofline_gap
from .topology_export import export_dot, export_mermaid, export_profile_svg
from .trace_export import export_perfetto_trace, write_perfetto_trace

__all__ = [
    "ClockValidationError",
    "ConstraintSpec",
    "EvaluationRecord",
    "ObjectiveSpec",
    "ObservedSlice",
    "RooflineGap",
    "TraceWindow",
    "evaluate_constraints",
    "export_dot",
    "export_dse_markdown",
    "export_dse_svg",
    "export_mermaid",
    "export_perfetto_trace",
    "export_profile_svg",
    "hybrid_replay_registry",
    "locate_earliest_divergence",
    "pareto_frontier",
    "roofline_gap",
    "run_hybrid_replay",
    "scan_2d_phase_diagram",
    "scan_reversal_boundaries",
    "select_shortlist",
    "summarize",
    "summarize_by_scope",
    "to_perfetto_comparison",
    "trace_window_from_p0_summary",
    "validate_observed_trace",
    "validate_p0_trace_json",
    "write_perfetto_trace",
]
