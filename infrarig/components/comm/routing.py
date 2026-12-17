"""Token-wise Top-K and an immutable, source-preserving communication plan."""

from math import isfinite
from typing import NamedTuple

from infrarig.core.events import Emit


class Plan(NamedTuple):
    batch_id: str
    width: int
    placement: tuple[int, ...]
    counts: tuple[tuple[int, ...], ...]  # [source rank][expert]
    traffic: tuple[tuple[int, ...], ...]  # [source rank][destination rank]
    expert_load: tuple[int, ...]
    assignments: int
    phase: str = "routed"


def validate_batch(batch):
    if not isinstance(batch, tuple) or len(batch) not in (3, 4):
        raise ValueError("expected [id, tokens_by_rank, hidden_bytes, optional_scores]")
    name, counts, width = batch[:3]
    if not isinstance(name, str) or not name or ":" in name:
        raise ValueError("invalid batch id")
    if (
        not isinstance(counts, tuple)
        or any(type(x) is not int or x < 0 for x in counts)
        or not sum(counts)
        or type(width) is not int
        or width <= 0
    ):
        raise ValueError("expected nonempty token counts and positive hidden byte width")
    if len(batch) == 4 and (not isinstance(batch[3], tuple) or len(batch[3]) != sum(counts)):
        raise ValueError("expected one vector of scores per token in source order")


def _check(placement, ranks, k, hot):
    if (
        type(ranks) is not int
        or ranks < 1
        or not isinstance(placement, (list, tuple))
        or any(type(r) is not int or not 0 <= r < ranks for r in placement)
        or type(k) is not int
        or not 1 <= k <= len(placement)
    ):
        raise ValueError("invalid rank, expert placement or top_k")
    if (
        not isinstance(hot, (list, tuple))
        or len(hot) > k
        or any(type(e) is not int or not 0 <= e < len(placement) for e in hot)
        or len(set(hot)) != len(hot)
    ):
        raise ValueError("invalid hot expert IDs")


def route(batch, placement, k, hot=(), *, cursor=0):
    """Deterministic Top-K expert routing producing rank-level All-to-All traffic matrices.

    Mathematical Model:
        For each token across source ranks ``sizes = tokens_by_rank`` with ``R = len(sizes)``
        ranks and ``E = len(placement)`` experts:
        - Explicit scores: selects the top ``k`` expert IDs maximizing ``score[e]`` (smallest ID
          breaks ties).
        - Cyclic synthetic mode: places ``hot`` experts first, then distributes remaining ``k - |hot|``
          slots round-robin from non-hot pool modulo ``E - |hot|`` shifted by ``cursor + token``.
        Aggregates exact assignment count matrix ``counts[src][e]``, rank traffic matrix
        ``traffic[src][dst] = sum_{e : placement[e]==dst} counts[src][e]``, and global expert loads
        preserving ``sum(expert_load) == sum(sizes) * k``.

    Reference(s):
        Switch Transformer / GShard / DeepSeek-MoE Top-K rank routing; InfraRig ``moe_ep.py``.

    Applicability:
        Explicit per-token expert-load and hotspot routing experiments.

    Simplifications & Omissions:
        - Ignores capacity-factor token dropping/overflow, auxiliary load-balancing loss feedback,
          and router gating linear/softmax compute latency (``0`` ns routing decision).
    """
    validate_batch(batch)
    name, sizes, width = batch[:3]
    ranks, experts = len(sizes), len(placement)
    _check(placement, ranks, k, hot)
    counts, traffic = [], []
    pool = [e for e in range(experts) if e not in hot]
    offset = 0
    for n in sizes:
        row, destinations = [0] * experts, [0] * ranks
        for token in range(offset, offset + n):
            if len(batch) == 4:
                scores = batch[3][token]
                if (
                    not isinstance(scores, tuple)
                    or len(scores) != experts
                    or any(
                        type(x) is not int and (type(x) is not float or not isfinite(x))
                        for x in scores
                    )
                ):
                    raise ValueError("expected finite scores for all experts")
                chosen = sorted(range(experts), key=lambda e: (-scores[e], e))[:k]
            else:
                chosen = [
                    *hot,
                    *(pool[(cursor + token + j) % len(pool)] for j in range(k - len(hot))),
                ]
            for expert in chosen:
                row[expert] += 1
                destinations[placement[expert]] += 1
        offset += n
        counts.append(tuple(row))
        traffic.append(tuple(destinations))
    load = tuple(map(sum, zip(*counts)))
    if sum(load) != sum(sizes) * k:
        raise RuntimeError("routing lost assignments")
    return Plan(name, width, tuple(placement), tuple(counts), tuple(traffic), load, sum(load))


def topk(ctx):
    """Stateless-decision Top-K MoE router actor converting ``token_batch@1`` to ``routed_plan@1``.

    Mathematical Model:
        Delegates routing and traffic matrix construction to ``route()`` with cyclic offset
        ``cursor`` incremented by total step tokens ``sum(tokens_by_rank)`` per batch, then pairs
        outbound dispatch plans against returned ``combine`` receipts for latency reporting.
        Zero routing execution latency unless preceded by explicit host/compute blocks.
    """
    args = ctx.params
    if args.keys() != {"placement", "ranks", "top_k", "hot"}:
        raise ValueError("expected placement, ranks, top_k and hot")
    placement, ranks, k, hot = (args[key] for key in ("placement", "ranks", "top_k", "hot"))
    _check(placement, ranks, k, hot)

    def react(state, event, view):
        pending, completed, cursor = ({}, {}, 0) if state is None else state
        if event.port == "arrive":
            batch = event.payload
            if len(batch[1]) != ranks or batch[0] in pending or batch[0] in completed:
                raise ValueError("rank count mismatch or duplicate batch id")
            plan = route(batch, placement, k, hot, cursor=cursor)
            pending = {**pending, plan.batch_id: (view.now, plan)}
            return (pending, completed, cursor + sum(batch[1])), (Emit("routed", plan),)
        plan = event.payload
        if plan.phase != "combine":
            raise ValueError("router needs the completed combine phase")
        pending = pending.copy()
        if plan.batch_id not in pending or pending[plan.batch_id][1] != plan._replace(
            phase="routed"
        ):
            raise ValueError("unmatched combine completion")
        start, _ = pending.pop(plan.batch_id)
        report = dict(
            arrival_ns=start,
            finish_ns=view.now,
            latency_ns=view.now - start,
            assignments=plan.assignments,
            expert_load=plan.expert_load,
            tokens_by_rank=tuple(map(sum, zip(*plan.traffic))),
            source_to_expert=plan.counts,
            source_to_rank=plan.traffic,
            bytes_per_assignment=plan.width,
        )
        return (pending, {**completed, plan.batch_id: report}, cursor), ()

    return react


def routing_report(state, params):
    pending, done, _ = state or ({}, {}, 0)
    if pending:
        raise RuntimeError(f"missing combine acknowledgements for {sorted(pending)}")
    return {"batches": done}
