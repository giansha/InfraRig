"""Collective communication, alpha-beta bandwidth curves, compute contention and KV transfers."""

from __future__ import annotations

from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.core.capacity import Acquire, Allocate, Granted, Release, Retire
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow

from infrarig.components.execution.stream import StreamQueue


def _id_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value and value != "alpha"


def validate_comm_op(payload) -> None:
    if (
        not isinstance(payload, tuple)
        or len(payload) != 2
        or not _id_str(payload[0])
        or not _nonneg_int(payload[1])
    ):
        raise ValueError("expected (op_id, nonnegative_bytes)")


def _validate_bw_curve(curve) -> tuple[tuple[int, int], ...]:
    if not isinstance(curve, list):
        raise ValueError("bw_curve must be a list of [bytes, eff_pct] pairs")
    parsed: list[tuple[int, int]] = []
    for pair in curve:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not _nonneg_int(pair[0])
            or type(pair[1]) is not int
            or not 1 <= pair[1] <= 100
        ):
            raise ValueError("bw_curve entries must be [nonneg_bytes, eff_pct in 1..100]")
        if parsed and pair[0] <= parsed[-1][0]:
            raise ValueError("bw_curve bytes must be strictly increasing")
        parsed.append((pair[0], pair[1]))
    return tuple(parsed)


def _efficiency(curve: tuple[tuple[int, int], ...], size_bytes: int) -> Fraction:
    if not curve:
        return Fraction(1)
    if size_bytes <= curve[0][0]:
        return Fraction(curve[0][1], 100)
    for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
        if size_bytes <= x1:
            pct = y0 + Fraction((y1 - y0) * (size_bytes - x0), x1 - x0)
            return pct / 100
    return Fraction(curve[-1][1], 100)


def _bus_factor(ranks: int, algo: str) -> Fraction:
    if ranks == 1:
        return Fraction(0)
    if algo == "ring":
        return Fraction(2 * (ranks - 1), ranks)
    if algo == "tree":
        return Fraction(2)
    if algo == "flat":
        return Fraction(1)
    raise ValueError(f"unsupported collective algorithm {algo!r}")


def _make_comm_flow(
    effective_bytes: Fraction,
    links: tuple[str, ...],
    *,
    compute: str | None = None,
    compute_flops_per_byte: int = 0,
) -> Flow:
    demands: list[tuple[str, int | Fraction]] = [(link, 1) for link in links]
    weight: int | Fraction = 1
    if compute is not None and compute_flops_per_byte > 0:
        demands.append((compute, compute_flops_per_byte))
        # Normalize weight to compute units so saturation shares fairly with compute flows.
        weight = Fraction(1, compute_flops_per_byte)
    return Flow(effective_bytes, tuple(demands), weight=weight)


def comm_driver(ctx: Binding):
    """External workload driver and completion collector for comm_op@1."""
    if ctx.params:
        raise ValueError("comm_driver has no parameters")

    def react(state, event, view):
        pending, done = state or ({}, {})
        if isinstance(event, Message) and event.port == "arrive":
            op_id = event.payload[0]
            if op_id in pending or op_id in done:
                raise ValueError(f"duplicate comm op_id {op_id!r}")
            return ({**pending, op_id: event.payload}, done), (Emit("send", event.payload),)
        if isinstance(event, Message) and event.port == "done":
            op_id = event.payload[0]
            if pending.get(op_id) != event.payload:
                raise ValueError(f"unmatched comm result {event.payload!r}")
            nxt = dict(pending)
            nxt.pop(op_id)
            return (nxt, {**done, op_id: view.now}), ()
        raise RuntimeError(f"unexpected comm_driver event {event!r}")

    return react


def comm_driver_report(state, params: dict) -> dict:
    pending, done = state or ({}, {})
    if pending:
        raise RuntimeError(f"unfinished comm ops: {sorted(pending)}")
    return {"completed_ns": done}


def _build_all_reduce(ctx: Binding, *, with_compute: bool):
    expected = {"ranks", "algo", "alpha_ns", "bw_curve", "stage"}
    if with_compute:
        expected = expected | {"compute_flops_per_byte"}
    p = ctx.params
    if (
        p.keys() != expected
        or not _pos_int(p["ranks"])
        or p["algo"] not in ("ring", "tree", "flat")
        or not _nonneg_int(p["alpha_ns"])
        or not _valid_stage(p["stage"])
        or (with_compute and not _nonneg_int(p["compute_flops_per_byte"]))
    ):
        raise ValueError("invalid all_reduce parameters")

    ranks = p["ranks"]
    factor = _bus_factor(ranks, p["algo"])
    alpha_ns = p["alpha_ns"]
    curve = _validate_bw_curve(p["bw_curve"])
    stage = p["stage"]
    link = ctx.resources["link"]
    compute = ctx.resources["compute"] if with_compute else None
    compute_fpb = p["compute_flops_per_byte"] if with_compute else 0

    def react(state, event, view):
        queue, jobs = state or (StreamQueue(), {})
        jobs = dict(jobs)
        effects = []
        if isinstance(event, Message) and event.port == "work":
            op_id, size_bytes = event.payload
            if ranks == 1 or (size_bytes == 0 and alpha_ns == 0):
                return state, (Emit("done", event.payload),)
            bus_bytes = Fraction(size_bytes) * factor
            eff_bytes = bus_bytes / _efficiency(curve, size_bytes) if bus_bytes > 0 else Fraction(0)
            if alpha_ns > 0:
                alpha_id = f"{view.actor}:{op_id}:alpha"
                queue = queue.submit(Start(alpha_id, Fixed(alpha_ns), correlation_ids=(op_id,)))
                if eff_bytes == 0:
                    jobs[alpha_id] = (event.payload, True)
                else:
                    xfer_id = f"{view.actor}:{op_id}:{stage}"
                    flow = _make_comm_flow(
                        eff_bytes, (link,), compute=compute, compute_flops_per_byte=compute_fpb
                    )
                    jobs[alpha_id] = (event.payload, False)
                    jobs[xfer_id] = (event.payload, True)
                    queue = queue.submit(Start(xfer_id, flow, correlation_ids=(op_id,)))
            else:
                xfer_id = f"{view.actor}:{op_id}:{stage}"
                flow = _make_comm_flow(
                    eff_bytes, (link,), compute=compute, compute_flops_per_byte=compute_fpb
                )
                jobs[xfer_id] = (event.payload, True)
                queue = queue.submit(Start(xfer_id, flow, correlation_ids=(op_id,)))
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            payload, is_final = jobs.pop(event.activity_id)
            queue = queue.complete(event.activity_id)
            if is_final:
                effects.append(Emit("done", payload))
        else:
            raise RuntimeError(f"unexpected all_reduce event {event!r}")

        queue, command = queue.dispatch(frozenset())
        if command:
            effects.append(command)
        return ((queue, jobs) if jobs else None), tuple(effects)

    return react


def all_reduce(ctx: Binding):
    """Collective AllReduce with alpha startup latency and size-dependent bus efficiency."""
    return _build_all_reduce(ctx, with_compute=False)


def all_reduce_compute(ctx: Binding):
    """Collective AllReduce that also contends on device compute capacity while transmitting."""
    return _build_all_reduce(ctx, with_compute=True)


def rdma_compute_path(ctx: Binding):
    """Directed RDMA path for routed_plan@1 with optional alpha latency and compute contention."""
    expected = {"src", "dst", "phase", "alpha_ns", "compute_flops_per_byte"}
    p = ctx.params
    if (
        p.keys() != expected
        or p["phase"] not in ("dispatch", "combine")
        or not _nonneg_int(p["src"])
        or not _nonneg_int(p["dst"])
        or p["src"] == p["dst"]
        or not _nonneg_int(p["alpha_ns"])
        or not _nonneg_int(p["compute_flops_per_byte"])
    ):
        raise ValueError("invalid rdma_compute_path parameters")

    src, dst, phase = p["src"], p["dst"], p["phase"]
    alpha_ns = p["alpha_ns"]
    compute_fpb = p["compute_flops_per_byte"]
    links = (ctx.resources["tx"], ctx.resources["fabric"], ctx.resources["rx"])
    if len(set(links)) != 3:
        raise ValueError("rdma_compute_path needs distinct tx, fabric and rx links")
    compute = ctx.resources["compute"]

    def react(state, event, view):
        pending = dict(state or ())
        if isinstance(event, Message) and event.port == "work":
            plan = event.payload
            if plan.phase != ("routed" if phase == "dispatch" else "expert_gemm"):
                raise ValueError(f"unexpected previous phase for {phase}")
            ranks = len(plan.traffic)
            if max(src, dst) >= ranks or len(plan.traffic[src]) != ranks:
                raise ValueError("path outside traffic matrix")
            count = plan.traffic[src][dst]
            if not _nonneg_int(count) or not _pos_int(plan.width):
                raise ValueError("invalid traffic count or byte width")
            if count == 0:
                return (pending or None), (Emit("done", (plan, phase, src, dst)),)
            size_bytes = Fraction(count * plan.width)
            if alpha_ns > 0:
                name = f"{ctx.actor}:{plan.batch_id}:alpha"
                if name in pending:
                    raise ValueError("duplicate transfer for batch")
                pending[name] = ("alpha", plan, size_bytes)
                return pending, (Start(name, Fixed(alpha_ns), correlation_ids=(plan.batch_id,)),)
            name = f"{ctx.actor}:{plan.batch_id}:{phase}"
            if name in pending:
                raise ValueError("duplicate transfer for batch")
            pending[name] = ("xfer", plan, size_bytes)
            flow = _make_comm_flow(
                size_bytes, links, compute=compute, compute_flops_per_byte=compute_fpb
            )
            return pending, (Start(name, flow, correlation_ids=(plan.batch_id,)),)

        if (
            isinstance(event, Finished)
            and event.outcome == "COMPLETED"
            and event.activity_id in pending
        ):
            kind, plan, size_bytes = pending.pop(event.activity_id)
            if kind == "alpha":
                name = f"{ctx.actor}:{plan.batch_id}:{phase}"
                pending[name] = ("xfer", plan, size_bytes)
                flow = _make_comm_flow(
                    size_bytes, links, compute=compute, compute_flops_per_byte=compute_fpb
                )
                return pending, (Start(name, flow, correlation_ids=(plan.batch_id,)),)
            return (pending or None), (Emit("done", (plan, phase, src, dst)),)

        raise RuntimeError(f"unexpected rdma_compute_path event for {ctx.actor}: {event!r}")

    return react


def kv_transfer(ctx: Binding):
    """Coupled 3-hop RDMA KV transfer holding a kernel kv_pool buffer lease until completion."""
    expected = {"bytes_per_page", "alpha_ns", "stage"}
    p = ctx.params
    if (
        p.keys() != expected
        or not _pos_int(p["bytes_per_page"])
        or not _nonneg_int(p["alpha_ns"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid kv_transfer parameters")

    bpp = p["bytes_per_page"]
    alpha_ns = p["alpha_ns"]
    stage = p["stage"]
    links = (ctx.resources["tx"], ctx.resources["fabric"], ctx.resources["rx"])
    if len(set(links)) != 3:
        raise ValueError("kv_transfer needs distinct tx, fabric and rx links")
    kv_pool = ctx.resources["kv_pool"]

    def react(state, event, view):
        pending_acq, active, attempts = state or ({}, {}, 0)
        pending_acq, active = dict(pending_acq), dict(active)

        if isinstance(event, Message) and event.port == "work":
            op_id, size_bytes = event.payload
            if size_bytes == 0 and alpha_ns == 0:
                return state, (Emit("done", event.payload),)
            pages = max(1, (size_bytes + bpp - 1) // bpp)
            if pages > view.pool(kv_pool).capacity:
                raise RuntimeError(f"{ctx.actor}: transfer {op_id!r} exceeds kv_pool capacity")
            attempts += 1
            attempt = (f"{ctx.actor}:kv", attempts)
            pending_acq[attempt] = event.payload
            return (pending_acq, active, attempts), (
                Acquire(attempt, (Allocate(kv_pool, pages),), mode="ATOMIC", on_busy="WAIT"),
            )

        if isinstance(event, Granted):
            payload = pending_acq.pop(event.attempt, None)
            if payload is None:
                raise RuntimeError(f"unexpected Granted {event!r} for {ctx.actor}")
            op_id, size_bytes = payload
            (ref,) = event.allocations
            (lease,) = event.leases
            if alpha_ns > 0:
                name = f"{ctx.actor}:{op_id}:alpha"
                active[name] = ("alpha", payload, ref, lease)
                start = Start(name, Fixed(alpha_ns), (lease,), correlation_ids=(op_id,))
            else:
                name = f"{ctx.actor}:{op_id}:{stage}"
                active[name] = ("xfer", payload, ref, lease)
                work = (
                    Flow(size_bytes, tuple((r, 1) for r in links)) if size_bytes > 0 else Fixed(0)
                )
                start = Start(name, work, (lease,), correlation_ids=(op_id,))
            return (pending_acq, active, attempts), (start,)

        if isinstance(event, Finished) and event.outcome == "COMPLETED":
            item = active.pop(event.activity_id, None)
            if item is None:
                raise RuntimeError(f"unexpected Finished {event!r} for {ctx.actor}")
            kind, payload, ref, lease = item
            op_id, size_bytes = payload
            if kind == "alpha":
                name = f"{ctx.actor}:{op_id}:{stage}"
                active[name] = ("xfer", payload, ref, lease)
                work = (
                    Flow(size_bytes, tuple((r, 1) for r in links)) if size_bytes > 0 else Fixed(0)
                )
                return (pending_acq, active, attempts), (
                    Start(name, work, (lease,), correlation_ids=(op_id,)),
                )
            nxt = (pending_acq, active, attempts) if (pending_acq or active) else None
            return nxt, (Release(lease), Retire(ref), Emit("done", payload))

        raise RuntimeError(f"unexpected kv_transfer event for {ctx.actor}: {event!r}")

    return react
