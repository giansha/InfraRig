"""Hierarchical 2D collective decomposition with chunk pipelining (ASTRA-sim v2.0 model)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction

from infrarig.assembly import Binding
from infrarig.components.execution.stream import StreamQueue
from infrarig.core.events import Emit, Finished, Fixed, Message, Start
from infrarig.core.rates import Flow

from .comm_ops import _efficiency, _nonneg_int, _pos_int, _valid_stage, _validate_bw_curve


@dataclass(frozen=True)
class _ActiveOp:
    payload: tuple[str, int]
    phases: tuple[tuple[str, int, Fraction], ...]
    chunk_stage: tuple[int, ...]
    done_chunks: int = 0


def _phase_spec(
    collective: str,
    size_bytes: int,
    intra_ranks: int,
    inter_ranks: int,
    chunks: int,
    alpha_intra_ns: int,
    alpha_inter_ns: int,
    eta_intra: Fraction,
    eta_inter: Fraction,
) -> tuple[tuple[str, int, Fraction], ...]:
    """Build ordered (lane, alpha_ns, eff_bytes) phases for one chunk of a 2D collective."""
    chunk_bytes = Fraction(size_bytes, chunks)
    total_ranks = intra_ranks * inter_ranks
    phases: list[tuple[str, int, Fraction]] = []

    if collective == "all_reduce":
        if intra_ranks > 1:
            rs_bytes = chunk_bytes * Fraction(intra_ranks - 1, intra_ranks) / eta_intra
            phases.append(("intra_up", alpha_intra_ns, rs_bytes))
        if inter_ranks > 1:
            inter_payload = chunk_bytes / intra_ranks
            ar_bytes = inter_payload * Fraction(2 * (inter_ranks - 1), inter_ranks) / eta_inter
            phases.append(("inter", alpha_inter_ns, ar_bytes))
        if intra_ranks > 1:
            ag_bytes = chunk_bytes * Fraction(intra_ranks - 1, intra_ranks) / eta_intra
            phases.append(("intra_down", alpha_intra_ns, ag_bytes))
    elif collective == "reduce_scatter":
        if intra_ranks > 1:
            rs_intra = chunk_bytes * Fraction(intra_ranks - 1, intra_ranks) / eta_intra
            phases.append(("intra_up", alpha_intra_ns, rs_intra))
        if inter_ranks > 1:
            rs_inter = (
                (chunk_bytes / intra_ranks) * Fraction(inter_ranks - 1, inter_ranks) / eta_inter
            )
            phases.append(("inter", alpha_inter_ns, rs_inter))
    elif collective == "all_gather":
        if inter_ranks > 1:
            ag_inter = (
                (chunk_bytes / intra_ranks) * Fraction(inter_ranks - 1, inter_ranks) / eta_inter
            )
            phases.append(("inter", alpha_inter_ns, ag_inter))
        if intra_ranks > 1:
            ag_intra = chunk_bytes * Fraction(intra_ranks - 1, intra_ranks) / eta_intra
            phases.append(("intra_down", alpha_intra_ns, ag_intra))
    elif collective == "all_to_all":
        if intra_ranks > 1:
            a2a_intra = chunk_bytes * Fraction(intra_ranks - 1, total_ranks) / eta_intra
            phases.append(("intra_up", alpha_intra_ns, a2a_intra))
        if inter_ranks > 1:
            a2a_inter = chunk_bytes * Fraction(total_ranks - intra_ranks, total_ranks) / eta_inter
            phases.append(("inter", alpha_inter_ns, a2a_inter))
    else:
        raise ValueError(f"unsupported collective {collective!r}")

    return tuple(phases)


def hier_collective(ctx: Binding):
    """2D hierarchical collective (intra-node + inter-node) with deadlock-free chunk pipelining.

    Mathematical Model:
        Decomposes a logical collective operation ``(op_id, S)`` across a 2D physical hierarchy of
        ``N_intra = intra_ranks`` per node (on ``intra_link``) and ``N_inter = inter_ranks`` nodes
        (on ``inter_link``), pipelined into ``K = chunks`` equal slices ``S_c = S / K``:

        - **``all_reduce`` (3-phase 2D RS -> AR -> AG)**:
          1. ``intra_up`` (intra-node ReduceScatter): ``S_c * (N_intra - 1) / N_intra / eta_intra``
          2. ``inter`` (inter-node AllReduce):
             ``(S_c / N_intra) * 2*(N_inter - 1) / N_inter / eta_inter``
          3. ``intra_down`` (intra-node AllGather): ``S_c * (N_intra - 1) / N_intra / eta_intra``
        - **``reduce_scatter``**: ``intra_up`` then ``inter`` (shrinking by dimension size).
        - **``all_gather``**: ``inter`` then ``intra_down`` (exact inverse of ``reduce_scatter``
          for full gathered tensor size ``S``).
        - **``all_to_all``**: ``intra_up`` with ``S_c * (N_intra - 1) / N_tot / eta_intra`` then
          ``inter`` with ``S_c * (N_tot - N_intra) / N_tot / eta_inter``
          (``N_tot = N_intra * N_inter``).

        Three independent FIFO lanes (``intra_up``, ``inter``, ``intra_down``) avoid same-dimension
        head-of-line deadlock between ascending RS and descending AG phases (matching ASTRA-sim
        v2.0 half-queue partitioning in ``Sys.cc``). Both ``intra_up`` and ``intra_down`` bind the
        same physical ``intra_link`` so overlapping chunks contend fairly via ``FlowNetwork``, while
        ``inter`` overlaps in parallel on ``inter_link``. Piecewise efficiencies ``eta_intra`` and
        ``eta_inter`` evaluate at per-chunk message size ``ceil(S / K)`` using ``bw_curve_*``.
        Fixed startup latencies ``alpha_intra_ns`` / ``alpha_inter_ns`` precede each non-empty lane
        transfer. Operations with ``N_intra * N_inter == 1`` or zero bytes and zero alphas bypass
        in ``0`` ns.

    Reference(s):
        - Won et al., ASTRA-sim 2.0 (ISPASS 2023), ``astra-sim/system/Sys.cc``
          (``generate_collective``, 2D RS->AR->AG decomposition, chunk pipelining, and deadlock-free
          phase queue partitioning).
        - SimGrid SMPI/LV08 piecewise bandwidth efficiency curves; Hockney alpha-beta model.

    Applicability:
        Multi-node TP AllReduce, SP ReduceScatter/AllGather, and MoE EP All-to-All across
        asymmetric intra-node (NVLink/NVSwitch) and inter-node (InfiniBand/RoCE) fabrics.

    Simplifications & Omissions:
        - Supports 2 physical dimensions (intra-node + inter-node); 3D+ hierarchies compose via
          chained ``hier_collective@1`` actors or workspace ``@subsystem`` wrappers.
        - Abstracts per-hop ring/tree switch port scheduling onto one shared ``intra_link`` and
          one shared ``inter_link`` (pair with ``ResourcePolicy(sharing='nonlinear')`` on
          ``inter_link`` to capture switch incast degradation).
        - Serializes distinct ``comm_op@1`` requests per actor while pipelining chunks within an op.
    """
    expected = {
        "collective",
        "intra_ranks",
        "inter_ranks",
        "chunks",
        "alpha_intra_ns",
        "alpha_inter_ns",
        "bw_curve_intra",
        "bw_curve_inter",
        "stage",
    }
    p = ctx.params
    if (
        p.keys() != expected
        or p["collective"] not in ("all_reduce", "reduce_scatter", "all_gather", "all_to_all")
        or not _pos_int(p["intra_ranks"])
        or not _pos_int(p["inter_ranks"])
        or not _pos_int(p["chunks"])
        or not _nonneg_int(p["alpha_intra_ns"])
        or not _nonneg_int(p["alpha_inter_ns"])
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid hier_collective parameters")

    collective = p["collective"]
    intra_ranks = p["intra_ranks"]
    inter_ranks = p["inter_ranks"]
    chunks = p["chunks"]
    alpha_intra = p["alpha_intra_ns"]
    alpha_inter = p["alpha_inter_ns"]
    curve_intra = _validate_bw_curve(p["bw_curve_intra"])
    curve_inter = _validate_bw_curve(p["bw_curve_inter"])
    stage = p["stage"]
    intra_link = ctx.resources["intra_link"]
    inter_link = ctx.resources["inter_link"]
    lane_links = {"intra_up": intra_link, "inter": inter_link, "intra_down": intra_link}

    def _enqueue_chunk_phase(
        op_id: str,
        chunk_idx: int,
        phase_idx: int,
        phase: tuple[str, int, Fraction],
        lanes: dict[str, StreamQueue],
        inflight: dict[str, tuple[str, int, int, bool]],
        actor: str,
    ) -> None:
        lane, alpha_ns, eff_bytes = phase
        link = lane_links[lane]
        q = lanes[lane]
        base_id = f"{actor}:{op_id}:c{chunk_idx}:p{phase_idx}:{lane}"
        if alpha_ns > 0 and eff_bytes > 0:
            a_id = f"{base_id}:alpha"
            x_id = f"{base_id}:{stage}"
            q = q.submit(Start(a_id, Fixed(alpha_ns), correlation_ids=(op_id,)))
            q = q.submit(Start(x_id, Flow(eff_bytes, ((link, 1),)), correlation_ids=(op_id,)))
            inflight[a_id] = (lane, chunk_idx, phase_idx, False)
            inflight[x_id] = (lane, chunk_idx, phase_idx, True)
        elif alpha_ns > 0:
            a_id = f"{base_id}:alpha"
            q = q.submit(Start(a_id, Fixed(alpha_ns), correlation_ids=(op_id,)))
            inflight[a_id] = (lane, chunk_idx, phase_idx, True)
        else:
            x_id = f"{base_id}:{stage}"
            q = q.submit(Start(x_id, Flow(eff_bytes, ((link, 1),)), correlation_ids=(op_id,)))
            inflight[x_id] = (lane, chunk_idx, phase_idx, True)
        lanes[lane] = q

    def _start_op(payload, lanes, inflight, actor):
        op_id, size_bytes = payload
        chunk_int = (size_bytes + chunks - 1) // chunks if size_bytes > 0 else 0
        eta_in = _efficiency(curve_intra, chunk_int)
        eta_ex = _efficiency(curve_inter, chunk_int)
        phases = _phase_spec(
            collective,
            size_bytes,
            intra_ranks,
            inter_ranks,
            chunks,
            alpha_intra,
            alpha_inter,
            eta_in,
            eta_ex,
        )
        # Filter out completely empty phases (0 alpha and 0 bytes).
        phases = tuple(ph for ph in phases if ph[1] > 0 or ph[2] > 0)
        if not phases:
            return None
        active = _ActiveOp(payload=payload, phases=phases, chunk_stage=(0,) * chunks)
        for c in range(chunks):
            _enqueue_chunk_phase(op_id, c, 0, phases[0], lanes, inflight, actor)
        return active

    def react(state, event, view):
        if state is None:
            active = None
            backlog: tuple[tuple[str, int], ...] = ()
            lanes = {k: StreamQueue() for k in ("intra_up", "inter", "intra_down")}
            inflight: dict[str, tuple[str, int, int, bool]] = {}
        else:
            active, backlog, lanes_t, inflight_t = state
            lanes = dict(lanes_t)
            inflight = dict(inflight_t)

        effects: list = []

        if isinstance(event, Message) and event.port == "work":
            payload = event.payload
            if active is None:
                active = _start_op(payload, lanes, inflight, view.actor)
                if active is None:
                    effects.append(Emit("done", payload))
            else:
                backlog = (*backlog, payload)
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            lane, chunk_idx, phase_idx, is_phase_final = inflight.pop(event.activity_id)
            lanes[lane] = lanes[lane].complete(event.activity_id)
            if is_phase_final:
                assert active is not None
                next_phase = phase_idx + 1
                if next_phase < len(active.phases):
                    stages = list(active.chunk_stage)
                    stages[chunk_idx] = next_phase
                    active = replace(active, chunk_stage=tuple(stages))
                    _enqueue_chunk_phase(
                        active.payload[0],
                        chunk_idx,
                        next_phase,
                        active.phases[next_phase],
                        lanes,
                        inflight,
                        view.actor,
                    )
                else:
                    done_chunks = active.done_chunks + 1
                    if done_chunks == chunks:
                        effects.append(Emit("done", active.payload))
                        active = None
                        while backlog and active is None:
                            nxt, backlog = backlog[0], backlog[1:]
                            active = _start_op(nxt, lanes, inflight, view.actor)
                            if active is None:
                                effects.append(Emit("done", nxt))
                    else:
                        active = replace(active, done_chunks=done_chunks)
        else:
            raise RuntimeError(f"unexpected hier_collective event {event!r}")

        for lane_name in ("intra_up", "inter", "intra_down"):
            q, cmd = lanes[lane_name].dispatch(frozenset())
            lanes[lane_name] = q
            if cmd is not None:
                effects.append(cmd)

        next_state = (
            None
            if (active is None and not backlog and not inflight)
            else (active, backlog, tuple(lanes.items()), tuple(inflight.items()))
        )
        return next_state, tuple(effects)

    return react
