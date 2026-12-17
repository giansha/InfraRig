"""Host-side request ingress / API frontend component (HTTP, tokenizer, IPC)."""

from __future__ import annotations

import re
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.core.events import Emit
from infrarig.core.rates import Flow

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
    """Host-side request frontend queue (HTTP/gRPC framing, tokenization, ZMQ IPC) on ``request@1``.

    Mathematical Model:
        Assigns each incoming request ``(req_id, prompt_tokens, ...)`` to the least-loaded of
        ``workers`` FIFO lanes on shared host CPU resource ``host`` (capacity ``C_host`` in
        ``cycle/ns``), with host CPU demand and per-worker rate ceiling:

            work_cycles = fixed_cycles + cycles_per_token * prompt_tokens   [cycles]
            v_i <= max_worker_rate                                         [optional single-core cap]

        Zero total cycles bypass the host queue immediately. Setting ``max_worker_rate = C_core``
        while sizing ``host`` to ``N_cores * C_core`` ensures a single request cannot run faster
        than one CPU core while overloaded bursts still contend on aggregate host cores.

    Reference(s):
        InfraRig ``max_rate`` capped ``Flow`` sharing (``ARCHITECTURE_V01.md`` §5.1); Vidur
        ``cpu_overheads``; SGLang/vLLM OpenAI frontend vs raw ``/generate`` token-ID profiling.

    Applicability:
        Short- and medium-prompt TTFT bottlenecks where FastAPI/HTTP, tokenization, or ZMQ IPC
        serialization dominates execution latency or contends under high concurrency.

    Simplifications & Omissions:
        - Models aggregate linear tokenization cycles and fixed RPC framing; omits non-linear
          regex/BPE vocabulary worst-case behavior and batched multi-worker Python GIL effects.
        - Covers only request ingress (``arrival -> scheduler``); streaming response detokenization
          and SSE flush overhead on generated output tokens are omitted.
    """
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
