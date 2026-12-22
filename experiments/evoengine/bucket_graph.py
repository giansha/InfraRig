"""Replay competing fixed-length graph policies in a workspace-local FIFO."""

from dataclasses import dataclass, field
from statistics import mean

from infrarig import Finished, Fixed, HeapScheduler, Message, Start
from infrarig.assembly import ComponentType, Port
from infrarig.components import StreamQueue
from infrarig.library import Block, Workspace

MS = 1_000_000
TYPE = "multi_bucket_prefill@1"
BOOT = "boot"


@dataclass(frozen=True)
class Bucket:
    eager_ms: int
    replay_ms: int
    startup_capture_ms: int
    demand_capture_ms: int
    footprint_mib: int


@dataclass(frozen=True)
class Policy:
    mode: str
    buckets: tuple


@dataclass
class _State:
    queue: StreamQueue = field(default_factory=StreamQueue)
    pending_or_captured: set = field(default_factory=set)
    finished_ns: dict = field(default_factory=dict)


def _component(ctx):
    """Process fixed-bucket requests and capture on one serialized lane.

    Mathematical Model:
        Activity j occupies [start_j,end_j), where start_j=max(a_j,end_(j-1))
        and end_j=start_j+duration_j. Duration comes from E or G for a
        request and C_start or C_demand for capture. Boot enqueues each startup
        capture before requests. Demand capture is queued immediately before
        the first request for its bucket. All requests use one FIFO. All
        selected graphs fit the memory envelope sum_b footprint_b <= budget.
        Captures remain resident for the remaining lifetime.
    Reference(s):
        EvoEngine prefill-bucket-graph-capture.md (observations.json);
        SGLang capture/replay measurement boundary (../qwen/PREFILL_GRAPH_RESULTS.md).
    Applicability:
        A fixed set of exact shape buckets on one non-preemptible batch-one
        Prefill lane. External arrivals start at engine initialization complete.
    Simplifications & Omissions:
        Pre-ready arrivals wait behind startup capture. The footprint is a
        declared incremental budget charge; there is no eviction, workspace
        peak prediction, allocation-order effect or allocator fragmentation.
        No decode, dynamic batching, frontend overhead or device overlap.
    """
    costs = ctx.params["costs"]
    selected = tuple(ctx.params["buckets"])
    mode = ctx.params["mode"]

    def capture(bucket, state):
        charge = costs[bucket][f"{mode}_capture_ms"]
        state.queue = state.queue.submit(
            Start(f"{ctx.actor}:bucket{bucket}:capture", Fixed(charge * MS))
        )
        state.pending_or_captured.add(bucket)

    def react(state, event, view):
        if state is None:
            state = _State()
        if isinstance(event, Message):
            request, bucket = event.payload
            if request == BOOT:
                if mode == "startup":
                    for target in selected:
                        capture(target, state)
            else:
                use_graph = bucket in selected
                if use_graph and bucket not in state.pending_or_captured:
                    capture(bucket, state)
                stage = "replay" if use_graph else "eager"
                state.queue = state.queue.submit(
                    Start(
                        f"{ctx.actor}:{request}:{stage}", Fixed(costs[bucket][stage + "_ms"] * MS)
                    )
                )
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            state.queue = state.queue.complete(event.activity_id)
            _, name, stage = event.activity_id.split(":")
            state.finished_ns[f"{stage}:{name}"] = view.now
        else:
            raise RuntimeError(f"unexpected prefill event: {event}")
        state.queue, command = state.queue.dispatch(frozenset())
        return state, (command,) if command else ()

    return react


def _finish(state, _params):
    if not state.queue.idle:
        raise RuntimeError("prefill stream did not drain")
    return state.finished_ns


def run(policy, costs, arrivals, budget_mib, *, scheduler=HeapScheduler):
    """Evaluate a policy with integer-ms inputs and exact simulated times."""
    if sum(costs[b].footprint_mib for b in policy.buckets) > budget_mib:
        raise ValueError("selected graphs exceed the declared memory envelope")
    workspace = Workspace(
        stages=["capture", "eager", "replay"],
        extra={
            TYPE: ComponentType(
                _component,
                inputs={"cmd": Port("bucket_prefill@1", "id,bucket", external=True)},
                outputs={},
                costs=("capture", "eager", "replay"),
                finish=_finish,
            )
        },
    )
    actor = workspace.add(
        "prefill",
        Block(
            TYPE,
            {
                "mode": policy.mode,
                "buckets": list(policy.buckets),
                "costs": {name: vars(bucket) for name, bucket in costs.items()},
            },
        ),
    )
    workspace.send(0, actor["cmd"], [BOOT, ""])
    for i, (arrival, bucket) in enumerate(arrivals):
        workspace.send(arrival * MS, actor["cmd"], [str(i), bucket])
    report = workspace.run(scheduler=scheduler)
    done = report["actor_reports"]["prefill"]
    captures = {
        b: int(done[f"capture:bucket{b}"]) / MS
        for b in policy.buckets
        if f"capture:bucket{b}" in done
    }
    ttft = [
        int(done[f"{'replay' if bucket in policy.buckets else 'eager'}:{i}"]) / MS - at
        for i, (at, bucket) in enumerate(arrivals)
    ]
    return {
        "sha256": report["sha256"],
        "busy_ms": int(sum(report["global"]["sum_ns"].values())) / MS,
        "mean_ttft_ms": mean(ttft),
        "p95_ttft_ms": sorted(ttft)[(95 * len(ttft) + 99) // 100 - 1],
        "ready_increment_ms": max(captures.values(), default=0) if policy.mode == "startup" else 0,
        "capture_end_ms": captures,
        "graph_envelope_mib": sum(costs[b].footprint_mib for b in captures),
    }
