"""Non-interfering analysis, Perfetto trace and topology export for simulations."""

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
    "ObservedSlice",
    "RooflineGap",
    "TraceWindow",
    "export_dot",
    "export_mermaid",
    "export_perfetto_trace",
    "export_profile_svg",
    "hybrid_replay_registry",
    "locate_earliest_divergence",
    "roofline_gap",
    "run_hybrid_replay",
    "summarize",
    "summarize_by_scope",
    "to_perfetto_comparison",
    "trace_window_from_p0_summary",
    "validate_observed_trace",
    "validate_p0_trace_json",
    "write_perfetto_trace",
]
