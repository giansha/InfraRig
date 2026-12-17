"""Non-interfering analysis, Perfetto trace and topology export for simulations."""

from .intervals import summarize, summarize_by_scope
from .roofline import RooflineGap, roofline_gap
from .topology_export import export_dot, export_mermaid, export_profile_svg
from .trace_export import export_perfetto_trace, write_perfetto_trace

__all__ = [
    "RooflineGap",
    "export_dot",
    "export_mermaid",
    "export_perfetto_trace",
    "export_profile_svg",
    "roofline_gap",
    "summarize",
    "summarize_by_scope",
    "write_perfetto_trace",
]
