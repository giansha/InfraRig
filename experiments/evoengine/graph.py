"""Workspace-local fixed-bucket service; execution uses InfraRig's standard FIFO."""

from dataclasses import dataclass, field

from infrarig import Finished, Fixed, HeapScheduler, Message, Start
from infrarig.assembly import ComponentType, Port
from infrarig.components import StreamQueue
from infrarig.library import Block, Workspace

POLICIES = ("eager", "pre_capture", "on_demand")
TYPE = "fixed_prefill_graph@1"
BOOT = "boot"


@dataclass(frozen=True)
class Costs:
    eager_ns: int
    replay_ns: int
    capture_ns: int

    def __post_init__(self):
        if (
            any(
                type(value) is not int or value < 0
                for value in (self.eager_ns, self.replay_ns, self.capture_ns)
            )
            or self.eager_ns == 0
        ):
            raise ValueError("expected exact nonnegative nanoseconds and positive eager cost")


@dataclass(frozen=True)
class PrefillState:
    queue: StreamQueue
    capture_enqueued: bool
    completions: dict = field(default_factory=dict)


def _component(ctx):
    """Send capture and first-token path activities to one non-preemptible FIFO.

    Mathematical Model:
        For job k with arrival a_k, start_k=max(a_k, finish_(k-1)) and
        finish_k=start_k+service_k. Capture is a separate job of duration C.
        Pre-capture enqueues it at boot. On demand enqueues it just before the
        first eligible request. Eager/fallback costs E, graph replay costs G.
        Pinned graph availability lasts for the entire process horizon.

    Reference(s):
        EvoInf-EvoEngine recipe prefill-bucket-graph-capture.md and Qwen3
        GraphDecoder._prefill_graph (revision in observations.json).

    Applicability:
        Isolated, one compatible bucket, batch-one first-token path; compare
        client arrival relative to boot and total serialized service demand.

    Simplifications & Omissions:
        Positive or zero fixed capture cost includes all incremental warmup and
        capture work. On-demand capture has the same incremental cost as startup
        only as a scenario assumption. No decode interference, batching, graph
        eviction, per-kernel cost, re-capture, or partial overlap. Fallback
        requests use the same eager cost proxy across policies.
    """
    policy = ctx.params["policy"]
    costs = Costs(**ctx.params["costs"])
    capture = Start(f"{ctx.actor}:{BOOT}:capture", Fixed(costs.capture_ns))

    def react(state, event, view):
        if state is None:
            preload = policy == "pre_capture"
            queue = StreamQueue().submit(capture) if preload else StreamQueue()
            state = PrefillState(queue, preload)
        queue, enqueued, done = state.queue, state.capture_enqueued, state.completions
        if isinstance(event, Message):
            name, eligible = event.payload
            if name != BOOT:
                use_graph = eligible and policy != "eager"
                if use_graph and not enqueued:
                    queue, enqueued = queue.submit(capture), True
                stage = "replay" if use_graph else "eager"
                duration = costs.replay_ns if use_graph else costs.eager_ns
                queue = queue.submit(Start(f"{ctx.actor}:{name}:{stage}", Fixed(duration)))
        elif isinstance(event, Finished) and event.outcome == "COMPLETED":
            queue = queue.complete(event.activity_id)
            _, name, stage = event.activity_id.split(":")
            done = {**done, name: {"end_ns": view.now, "path": stage}}
        else:
            raise RuntimeError(f"unexpected prefill event: {event}")
        queue, command = queue.dispatch(frozenset())
        return PrefillState(queue, enqueued, done), (command,) if command else ()

    return react


def _finish(state, _params):
    if not state.queue.idle:
        raise RuntimeError("prefill stream did not drain")
    return state.completions


def run(policy, costs, requests, *, scheduler=HeapScheduler):
    """Run one scenario from boot. Requests are (arrival_ns, bucket-compatible)."""
    if policy not in POLICIES:
        raise ValueError(f"unknown prefill policy {policy!r}")
    requests = tuple(sorted(requests, key=lambda request: request[0]))
    if not requests:
        raise ValueError("a scenario needs at least one request")
    workspace = Workspace(
        stages=["capture", "eager", "replay"],
        extra={
            TYPE: ComponentType(
                _component,
                inputs={"cmd": Port("prefill_trial@1", "id,bool", external=True)},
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
                "policy": policy,
                "costs": {
                    "eager_ns": costs.eager_ns,
                    "replay_ns": costs.replay_ns,
                    "capture_ns": costs.capture_ns,
                },
            },
        ),
    )
    workspace.send(0, actor["cmd"], [BOOT, False])
    for index, (arrival, eligible) in enumerate(requests):
        workspace.send(arrival, actor["cmd"], [f"r{index}", eligible])
    report = workspace.run(scheduler=scheduler)
    done = report["actor_reports"]["prefill"]
    ttfts = [int(done[f"r{i}"]["end_ns"]) - at for i, (at, _) in enumerate(requests)]
    stage_times = report["global"]["sum_ns"]
    return {
        "sha256": report["sha256"],
        "busy_ns": int(sum(stage_times.values())),
        "last_token_from_boot_ns": max(int(done[f"r{i}"]["end_ns"]) for i in range(len(requests))),
        "ttft_ns": ttfts,
        "capture_count": int(BOOT in done),
        "capture_end_ns": int(done[BOOT]["end_ns"]) if BOOT in done else None,
        "paths": [done[f"r{i}"]["path"] for i in range(len(requests))],
    }
