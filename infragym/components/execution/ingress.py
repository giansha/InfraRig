"""Host-side request ingress / API frontend component (HTTP, tokenizer, IPC)."""

from __future__ import annotations

import re
from fractions import Fraction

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


def _optional_rate_cap(value) -> Fraction | None:
    if type(value) is int and value == 0:
        return None
    if type(value) is int and value >= 1:
        return Fraction(value)
    if isinstance(value, str) and re.fullmatch(r"[1-9][0-9]*/[1-9][0-9]*", value):
        return Fraction(value)
    raise ValueError("max_worker_rate must be 0 (unlimited), positive int, or exact 'p/q'")


def request_ingress(ctx: Binding):
    """Host CPU frontend stage modeling fixed + per-token request ingress latency on request@1."""
    required = {"fixed_cycles", "cycles_per_token", "workers", "stage"}
    optional = {"max_worker_rate"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not _nonneg_int(p["fixed_cycles"])
        or not _nonneg_int(p["cycles_per_token"])
        or not _pos_int(p["workers"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid request_ingress parameters")

    cap = _optional_rate_cap(p.get("max_worker_rate", 0))
    host = ctx.resources["host"]
    fixed_cycles = p["fixed_cycles"]
    per_tok = p["cycles_per_token"]

    def work(req):
        prompt_tokens = req[1]
        total = fixed_cycles + per_tok * prompt_tokens
        return Flow(total, ((host, 1),), max_rate=cap) if total > 0 else None

    return streams(p["workers"], p["stage"], work, lambda req: Emit("forward", req))
