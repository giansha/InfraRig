"""Host-side request ingress / API frontend component (HTTP, tokenizer, IPC)."""

from __future__ import annotations

from infragym.assembly import Binding
from infragym.core.events import Emit
from infragym.core.rates import Flow

from .stream import streams


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def request_ingress(ctx: Binding):
    """Host CPU frontend stage modeling fixed + per-token request ingress latency on request@1."""
    expected = {"fixed_cycles", "cycles_per_token", "workers", "stage"}
    p = ctx.params
    if (
        p.keys() != expected
        or not _nonneg_int(p["fixed_cycles"])
        or not _nonneg_int(p["cycles_per_token"])
        or not _pos_int(p["workers"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid request_ingress parameters")

    host = ctx.resources["host"]
    fixed_cycles = p["fixed_cycles"]
    per_tok = p["cycles_per_token"]

    def work(req):
        prompt_tokens = req[1]
        total = fixed_cycles + per_tok * prompt_tokens
        return Flow(total, ((host, 1),)) if total > 0 else None

    return streams(p["workers"], p["stage"], work, lambda req: Emit("forward", req))
