<div align="center">

[中文](../zh/CORE_CONTRACT.md) | English

</div>

# InfraRig v0.1 Core Semantics & Interface Contract

Intended for component authors, simulation backend implementers, and model users. Its core guarantee is **backend substitutability**: given identical models, workloads, initial states, policies, and random seeds, switching scheduling backends (`HeapScheduler` / `SimPyScheduler`) produces identical resource ownership, work progress, visible outputs, and decisions. Different implementations may emit different numbers of internal wakeup events to realize equivalent observable behavior.

See [executable tests](../../tests/integration/test_minimal_counterexamples.py) for the nine minimal acceptance counterexamples, and [Simulation Principles](INFERENCE_SIMULATION_PRINCIPLES.md) for modeling and trust criteria. Throughout this document, "must" defines normative v0.1 contract requirements, while "reference rule" designates the default arbitration rule followed by reference backends.

## 1. Who Owns What

| Boundary | Owns | Must Not Depend On |
|---|---|---|
| Models & Components | Declaring object bindings, ports, visible channels, and cost scopes; emitting `Effect` intents from events, private state, and read-only views | Backend queues, mutable references to other components, or undelivered future info |
| Simulation Kernel | Maintaining virtual time & causality, object identities & leases, validating/committing effects, settling work, and delivering receipts | Domain semantics of tokens, batches, GPUs, experts, or KV blocks |
| Pluggable Policies | Request arbitration order, queuing discipline, rate sharing, allocator reuse, residency, and pressure responses | Undeclared global state or host execution speed |
| Observation & Analysis | Correlating real and simulated traces, auditing double counting, provenance tracking, and decision sensitivity | Altering simulation event order via trace recorders |

A single physical egress port has one unique resource identity within a model instance; multiple links reference it, while separate physical ports carry distinct identities. Object-to-component mappings allow both 1:N and N:1 relations. Assembly validates port semantics, units, read/write permissions, object references, and cost-scope exclusivity (e.g., if a coarse step charges for a transfer, a refined subgraph must detach that parent transfer cost before adding an explicit transfer activity).

| Assembly Declaration | Required Fields |
|---|---|
| `Port` & Links | Direction (in/out), payload schema & units, object refs, propagation delay, and visibility scope; explicit `fanout` / `fanin` declarations (`fanout` delivers per destination, `fanin` preserves source name) |
| `CapacityResource` | Unique ID, capacity unit, allocatable total capacity, and granularity; occupancy changes solely on allocation and retirement |
| `FlowResource` | Unique ID, per-unit-time supply, and authorized capacity controllers; solved jointly under §5 constraints |
| `Component` | Component ID, ports, local role-to-physical-resource bindings, required permissions, policy version, and initial private state; aliases create no extra capacity |

~~~mermaid
flowchart LR
    E["Events & Receipts"] --> C["Private State Transition"]
    V["Delivered Read-Only Views"] --> C
    C --> P["Ordered Intents (Effects)"]
    P --> G["Validation, Arbitration & Commit"]
    G --> L["Capacity & Leases"]
    G --> W["Activities & Remaining Work"]
    W <--> R["Rate Solver"]
    L --> K["Next Microstep or Future Time"]
    W --> K
    K --> E
    K --> V
    G -.-> O["Optional Trace"]
    W -.-> O
~~~

<a id="11-model-json-manifest-format"></a>
## 1.1 Model JSON Manifest Format (Schema v1)

Models built via `Workspace.compile()` or manual assembly save as zero-code JSON manifests replayable standalone via `python -m infrarig <model.json>` in any environment running the same version. The [assembler](../../infrarig/assembly/model.py) parses only standard block type names, physical resources, port wiring, cost scopes, and external inputs—never executing dynamic imports or Python code from JSON.

| JSON Field | Description |
|---|---|
| `version`, `metadata` | Current format version is `1`. `metadata` records scenario name, evidence tier, assumptions, and `analysis` / `hierarchy` export trees |
| `resources` | Keyed by unique physical resource ID. `pool` specifies non-negative integer `capacity`; `flow` rates accept non-negative ints or exact rational strings (e.g., `"3/2"` B/ns) plus optional `sharing` (`"shared"` default / `"fatpipe"` non-contending ceiling / `"nonlinear"` concurrency degradation) and `concurrency_curve` (`[[k>=1, eff], ...]`). Shared egress ports are declared once |
| `components` | Keyed by component instance name; each declares versioned `type`, observation `scope`, optional `cost_scope`, `params`, resource role mapping `bind`, plus optional `sources` (telemetry read permissions) and `controls` (rate control permissions) |
| `costs` | Lists required work categories per `cost_scope` (e.g., prepare, transfer, compute); each item must be claimed by exactly one component, preventing double counting or gaps statically |
| `links` | `[output_end, input_end]` or `[output_end, input_end, delay_ns]` formatted as `component.port`; fanout and fanin must be enabled in port contracts |
| `inputs` | List of external arrivals with `at_ns`, `to`, and serializable `payload`; simultaneous arrivals on one port preserve array order |
| `snapshots` | Optional array of delayed telemetry snapshots with `source_id, source_epoch, key, version, sampled_at, delivered_at, value`, enforcing `sampled_at <= delivered_at` |

Before instantiation, the assembler statically verifies port directions, payload schemas, units, resource types, pool bindings, mandatory links, and mutually exclusive cost scopes. Non-integer nanosecond times, workloads, and rates stay exact rationals (`int` / `Fraction`) internally, formatted as `"p/q"` strings in CLI reports. See [staging.json](../../examples/staging.json) and [compare_granularity.py](../../examples/compare_granularity.py) for static replay and granularity comparison fixtures.

## 2. Time, Causality, and Zero-Time Microsteps

**Ordering exists even within the same physical timestamp.** A component requesting the last free slot at `5 ms` can win it at `5 ms`, yet it can observe the grant receipt only strictly after submitting its request. InfraRig models zero-time causality via microsteps rather than distorting duration with artificial `1 ns` offsets.

The reference kernel accepts non-negative `int` or `Fraction` values in nanoseconds (`ns`). Timestamps, durations, remaining work, and rates use exact rational arithmetic without truncating completion instants to integers. External clocks must be aligned with documented error bounds before inferring causality; display precision alone never warrants causal edges.

Scheduling keys compare lexicographically as `(t, rank, seq)` with `rank = 5 × μ + phase`, equivalent to `(t, μ, phase, seq)`, where `μ` starts at `0` per timestamp and `phase` selects the table row below. Deterministic `seq` reflects arrival and emission ordering for remaining ties only, never priority. Inspired by [Ptolemy II superdense time](https://ptolemy.berkeley.edu/ptolemyII/ptII11.0/ptII/doc/codeDoc/ptolemy/domains/de/kernel/DEDirector.html).

| Phase | Kernel Action | Visible Effect on Components |
|---|---|---|
| 0 · Settle | Advance active work to `t` at prior rates, collect completions, and terminate corresponding physical accesses; subsequent same-instant microsteps elapse zero physical time | Completed work is irreversible; physical finish alone publishes no logical data |
| 1 · Control | Apply arriving cancellations, stops, retirements, and version invalidations (cancellations beat undelivered grants and unpublished outputs); fire due visibility notices | Materialize the read-only shared snapshot for this microstep; finished physical accesses and unpublished outputs can coexist |
| 2 · Deliver | Re-validate and deliver active receipts and port inputs; execute component reactions in deterministic order and gather intents | Components never re-enter within a step; private state passes linearly across callbacks of the same component while reading one shared snapshot |
| 3 · Commit | Process valid releases/retirements, arbitrate queued waiters merged with new acquires, and validate activity `Start` requests; committed reservations immediately consume capacity | Enqueue outcomes for the next microstep; newly granted attempts cannot start work in the same microstep |
| 4 · Solve | Re-solve changed flow rate components before leaving instant `t` and schedule completion wakeups | Predict future completions from the final active set |

**Time Progression Rules**

1. Future-time events enter at `μ = 0`. Same-round outputs flow forward into later phases; zero-delay messages, receipts, and controls enter at earliest `μ + 1` and never backfill finished phases.
2. Same-instant cancellations arriving in Phase 1 preserve physical work done up to `t` while suppressing revocable logical publication. Cancellations emitted in Phase 2 take effect at the next microstep and cannot retract already-delivered receipts or completed accesses.
3. Outputs within a batch are indexed deterministically by component identity, delivery sequence, and intent order; resource arbitration uses §4 sorting. Fixed inputs, seeds, model version, arbitration policy, and per-component PRNG streams guarantee determinism without trace loggers consuming PRNG draws.
4. Termination yields `Completed` when the queue empties cleanly, `Stalled` (reporting waiting relations, or cycle if provably deadlocked) if pending requests cannot make progress, and `ZeroTimeLoop` (with recent causal trace) if the per-instant microstep limit is exceeded rather than silently advancing physical time.

**Same-Instant Delivery Ordering.** Phase 1 applies cancellations, stops, and retirements before deciding which due publications fire, re-validating pending grants before snapshot capture. Phase 2 orders deliveries by component identity first, then by the event precedence table below regardless of internal timer heap layout:

| Order | Event Kind | Tie-Breaker Within Kind |
|---|---|---|
| 0 | Subscribed `Started` | Activity ID |
| 1 | `Finished / Stopped / StartRejected` | Activity ID |
| 2 | Acquire Receipts | Full `(request_id, attempt_id)` key |
| 3 | `DataReady / Invalidated` | Allocation ref, content version |
| 4 | Port Inputs | Port name, source component, FIFO send order |

**Coalesced Rate Solving.** Because physical progress within zero-time microsteps is `0`, snapshots expose no instantaneous rates, `0`-work requests bypass the solver, and pure-function policies produce identical outputs without side effects, the kernel coalesces solving to once per dirty connected component at the final Phase 4 of timestamp `t` by default (`defer_solve=False` solves per microstep; `local=False` solves globally). The kernel itself remains a single-threaded global event loop; component decomposition applies to rate solving only, not parallel event execution.

## 3. Interfaces & Object Identities

Draft signatures appear below. Sequences are ordered whenever order carries semantic meaning. Time, work, capacity, and rates carry explicit units, and components access only declared views and ports:

~~~text
react(private, event, view)          -> (next_private, tuple[Effect, ...])
View.pool(pool_id)                   -> PoolState
View.object(object_ref)              -> ObjectState | None
View.read(channel, key)              -> Snapshot | None
View.query(object_ref, version)      -> Ready | NotReady | Unknown
Scheduler.push(key, event)           -> None
Scheduler.peek_key()                 -> Key | Empty
Scheduler.pop()                      -> (Key, Event)
RateSolver.solve(problem)            -> RatesByActivity
Simulation.run()                     -> Result
~~~

`Scheduler` defines a logical queue abstraction supporting alternative backends with equivalent wakeup semantics; grant arbitration and data visibility belong exclusively to the kernel and contracts. Stale timers may be dropped lazily but must never trigger callbacks, alter final virtual time, or reorder valid events.

| Identity Tuple | Meaning & Invalidation Rule |
|---|---|
| `request_id, attempt_id` | Composite acquire attempt key; retries mint new attempt keys so stale receipts cannot satisfy newer attempts |
| `pool_id, slot_id, generation_id` | `ObjectRef` of an allocation instance; `generation_id` increments on slot reuse (variable-extent regions use equivalent unique IDs) |
| `lease_id, holder, mode, object_ref` | Specific read/write capability; releases target exact `lease_id`, never bare slot numbers |
| `activity_id, schedule_epoch` | Work identity plus expected-completion epoch; rate recomputations invalidate stale epochs without changing `activity_id` |
| `source_id, source_epoch, version` | Telemetry stream generation and sample version; epoch change prevents stale samples from overwriting newer ones |
| `event_id, cause_ids, correlation_ids` | Unique event, direct causal predecessors, and many-to-many correlation tags (shared correlation tags alone imply no ordering constraint) |

Grant authorization, work launch, and publication validate independently. Components may transition private state to "waiting" upon emitting an acquire, yet must await an authorized lease before declaring resource possession; the kernel strictly blocks `Start` calls lacking required active leases while leaving internal Python attributes under component governance.

## 4. Acquires, Receipts & Capacity Leases

### 4.1 Two-Phase Acquisition

~~~text
Acquire(attempt, claims, mode="ATOMIC", on_busy="WAIT", priority=0, notify_queued=False)
  claim   = Allocate(pool, quantity) | Borrow(object_ref, READ | WRITE)
  mode    = ATOMIC | STEPWISE
  on_busy = WAIT | REJECT

Queued(attempt, reserved, missing)
Granted(attempt, allocations, leases)
Denied(attempt, reason) | Cancelled(attempt)

Cancel(attempt)    Release(lease_id)    Retire(object_ref)
~~~

Each `attempt` carries an ordered, non-empty claim sequence. `Allocate` creates ownership plus an initial write lease; `Borrow` grants an access lease on an existing object. Duplicate identical attempts are idempotent, whereas conflicting contents, unit mismatches, or unauthorized targets raise contract errors rather than shortage denials.

| Outcome | Commit Action | Delivered Receipt |
|---|---|---|
| All claims satisfied | Register objects & leases, deduct capacity immediately, mark grant pending | `Granted` at next microstep (including previously queued waiters) |
| Temporarily busy & `WAIT` | `ATOMIC` holds zero new resources; `STEPWISE` reserves sequentially until first shortage | `Queued` (if subscribed) on initial wait or reservation progress; partial holds cannot start activities |
| Impossible claim or busy & `REJECT` | Roll back undelivered pending holds from this attempt while keeping prior holdings intact | `Denied` (retry requires a fresh attempt key) |
| Cancelled before grant delivery | Remove from wait queue, unwind pending holds, invalidate pending grant | Single terminal `Cancelled` |

Reference arbitration sorts `(priority, first_seen_tag, component_id, request_id, attempt_id)` ascending, where `first_seen_tag` preserves the original entry timestamp and microstep across waits. Waiters skip only if unready without blocking later satisfiable requests (non-blocking head-of-line; starvation freedom is not guaranteed unless swapped via an explicit scheduling policy).

Wait queues re-evaluate only when relevant pools change or prerequisites invalidate. Each Phase 3 settles releases/retirements and stale-wait unwinding, arbitrates merged waiters and new requests, then checks `Start` intents. Every attempt yields at most one terminal receipt (`Granted`, `Denied`, or `Cancelled`), and a `Denied` decision cannot be overridden by a subsequent cancel. Pre-delivery validation emits `Denied(STALE)` if prerequisites broke before delivery.

**Grant delivery transfers lifecycle ownership.** Before delivery, `Cancel` unwinds holds automatically inside the kernel; after delivery, holders clean up by stopping work, releasing leases, and retiring allocations. One long-lived lease can serve multiple sequential or read-shared activities.

`Acquire / Release / Retire / Start` emitted in Phase 2 participate in the same round's Phase 3, whereas `Cancel / Stop` enter the next microstep's Phase 1 (so cancelling immediately after submitting in the same reaction still intercepts pending grants; freeing a lease and starting on it in the same reaction rejects the `Start` because release runs first).

### 4.2 Access Control & Retirement

- Each capacity pool maintains `free + reserved_pending + allocated = capacity` in a single unit. Promoting pending reservations to granted shifts accounting buckets without changing available capacity; multiple concurrent readers borrowing the same object never deduct capacity multiple times.
- Multiple concurrent `READ` leases coexist on one object, while `WRITE` leases are exclusive. Only the owner may `Retire(object_ref)`, which rejects future borrows and new work while draining active accesses; capacity returns only after all remaining activities finish and leases release. Content versions increment independently of allocation generation.
- Starting an activity binds its active leases: at most one in-flight activity may hold a `WRITE` lease (same-batch conflicts accept the first in deterministic intent order and emit `StartRejected(BUSY)` for the rest), while `READ` leases allow concurrent activities. Releasing a lease blocks subsequent `Start` calls while maintaining conflict protection until in-flight readers drain; stale notifications and duplicate releases are no-ops, and targeting retired generations fails as stale.
- `Stop(activity_id)` suppresses unpublished outputs by default while non-interruptible physical work runs to completion (`interruptible=True` allows early stop). Request cancellation, activity stopping, lease release, and allocation retirement remain distinct operations.

`ObjectRef` is the minimal granularity for concurrent read/write synchronization (allocate separate refs if two KV layers transfer independently). Releasing all leases on an unretired object leaves ownership intact for subsequent borrows; v0.1 keeps long-lived objects owned by their creator cache without ownership transfer or atomic lock downgrades. Lease IDs issue monotonically by claim order, and `Granted.allocations` reports newly created allocations only.

**Layered Memory Accounting.** Kernel pending holds sit below allocator `reserved_bytes`: a cache block allocator may `Allocate` a contiguous slab while tracking internal sub-blocks, physical VRAM/RAM residency (`Resident`), and driver budgets separately. Admission limits, live active leases, and temporary verification buffers remain distinct quantities.

### 4.3 Step-by-Step Last-Slot Contention Walkthrough

Assume equal priority for A and B (`A < B`), 1 free slot, both `WAIT`:

| `(t, μ)` Phase | Observable Action | Pool State |
|---|---|---|
| `(5,0)` Deliver | A and B both observe 1 free slot and emit `Acquire` | `free = 1` |
| `(5,0)` Commit | A receives pending reservation; B queues | `reserved_pending = 1, free = 0` |
| `(5,1)` Control | If A cancels now, kernel unwinds A's hold and suppresses pending grant | `free = 1` |
| `(5,1)` Deliver & Commit | A receives `Cancelled`; B may observe `Queued` and wins the pending reservation | `reserved_pending = 1, free = 0` |
| `(5,2)` Deliver | B receives valid `Granted` and may now emit `Start` | `allocated = 1, free = 0` |

Without cancellation, A receives `Granted` at `(5,1)` while B remains queued—requiring zero deep-copy rollback of arbitrary Python private state.

## 5. Activities, Flow Rates & Completion Events

~~~text
Start(activity_id, work, leases=(), dependencies=(), notify_started=False,
      interruptible=False, correlation_ids=())
  work = Fixed(duration) | Flow(remaining, demands, weight)
  demands = tuple[(resource_id, consumption_per_work_unit), ...]
Stop(activity_id)
Started(activity_id) | StartRejected(activity_id, reason)
Finished(activity_id, outcome="COMPLETED") | Stopped(activity_id)
SetCapacity(resource, capacity)
~~~

Upon `Start`, the kernel checks identities, permissions, active leases, data readiness versions, and local predecessor dependencies before accumulating work, rejecting invalid launches via `StartRejected`. Fixed pure delays use `Fixed`; resource-contended execution uses `Flow`.

`activity_id` must be unique per simulation run. String dependencies name completed activities within the same component; cross-component handoffs use ports or `(ObjectRef, version)` visibility awaits. Required access leases must always be passed explicitly even when dependencies exist. Pre-submitted device queues live in domain queue components that emit `Start` once execution slots open.

- Normal finish delivers `Finished(..., "COMPLETED")`; early cancellation on interruptible work delivers `Stopped`; draining non-interruptible work stopped mid-flight (or stopped in the same control phase it finishes) delivers `Finished(..., "DRAINED")`. Only `COMPLETED` satisfies success dependencies; late stops suppress pending publications without altering already-delivered completions.
- `Fixed(0)` and `Flow(0, ...)` skip rate solving and complete at Phase 0 of the next microstep (delivering subscribed `Started` before the terminal receipt). Negative durations or workloads trigger contract errors.

### 5.1 `RateSolver`

Solvers consume immutable rate problems `(remaining, weight > 0, capacities >= 0, non-empty positive demands >= 0)` sharing consistent units per resource, without reading future arrivals or mutating kernel state:

$$
v_i \ge 0, \qquad \sum_i a_{ri}v_i \le C_r, \qquad
W_i(t)=\max\{0,W_i(t_0)-v_i(t-t_0)\}.
$$

Here $a_{ri}$ is resource $r$ consumed per unit work of activity $i$ under capacity supply $C_r$. **Each activity holds a single scalar remaining workload**, so multi-hop transfers bottlenecked simultaneously by NIC `tx`, shared fabric, and `rx` progress together, whereas buffered multi-stage pipelines model separate stages with explicit dependencies.

The reference policy computes weighted max-min fairness over $v_i / w_i$: across unfrozen activities $U$, each round advances by bottleneck slack over resources with positive active demand:

$$
\Delta\lambda = \min_r \frac{C_r^{\mathrm{rem}}}{\sum_{i \in U}a_{ri}w_i},
\qquad v_i \leftarrow v_i + w_i\Delta\lambda \quad (i \in U).
$$

After subtracting consumed capacities, activities touching saturated resources freeze and remaining capacities iterate until convergence. Scaling workload units $(W_i, a_{ri}, w_i) \mapsto (kW_i, a_{ri}/k, kw_i)$ leaves physical shares and finish times invariant. Missing entries, negative rates, or capacity oversubscription indicate solver failure. Alternative fairness rules plug in as explicit policies (cf. [SimGrid resource models](https://simgrid.org/doc/latest/Models.html)).

### 5.2 Settlement & Localized Recomputation

1. Whenever an activity starts, finishes, stops, or changes resource capacity, settle prior rates to current `t` once per activity and collect all exact ties. Lazy materialization is permitted provided reads return identical exact values.
2. Build the bipartite activity–resource graph over positive demands and take the union of connected components containing modified endpoints across the pre- and post-change graphs (splitting when removing a bridging activity, merging when adding one).
3. Solve dirty components locally only when the active fairness policy decomposes cleanly by connected component; global quota constraints fall back to global solving matching the reference result.
4. Schedule completion wakeups at `t + W_i / v_i` whenever $W_i > 0$ and $v_i > 0$, bumping `schedule_epoch` on rate updates so stale notifications drop safely. One nearest-completion wakeup per component is allowed if exact simultaneous ties, merges, and splits remain identical.
5. Zero-rate pending activities (`v_i == 0`) wait passively for state changes without busy-loop wakeups. No integer nanosecond rounding is permitted in the reference kernel; approximate backends must document error bounds and still pass all ordering invariants.

## 6. Visibility, Observation & Reproducibility

~~~text
Emit(port, payload, delay)
Publish(ref, version, audience, ready_after=(), delay=0)
Await(ref, version)
Snapshot(source_id, source_epoch, key, version, sampled_at, delivered_at, value)
Record(event_id, logical_tag, subject_refs, cause_ids, correlation_ids,
       labels, clock_domain, time_bounds, evidence)
~~~

**Messages & Data Readiness.** `Emit` sends immutable payloads with total delivery delay `emit_delay + link_delay >= 0` (`0` delivers at `μ + 1`). `Publish` declares success predecessors `ready_after` (including all concurrent writers) and visibility lag before notifying target `Await` readers. Publication, source slot reuse, and consumer acks remain distinct events. Publication failures, object retirement, or version overwrites dispatch `Invalidated` notices; obsolete notices cannot mutate newer allocations.

**Publication Eligibility.** Checks active write leases prior to same-round releases so finishing writers can atomically `Publish` and `Release` in one reaction; registering new publications happens after `Start` checks so a write activity never invalidates its own upcoming publication.

**Single-Slot In-Place Overwrite.** One `ObjectRef` holds one physical payload at a time. Starting a `Start` bound to a `WRITE` lease destructively invalidates older published and in-flight versions immediately (while allowing same-microstep prior callbacks' frozen snapshots to observe the old view, returning `Unknown` / dispatching `Invalidated` thereafter). Acquiring/releasing leases without starting a write or having `Start` rejected leaves content intact. Stopping an already-started write never restores prior contents; invalidation controls logical visibility without breaking physical lease protection during teardown. Prep work preceding buffer mutation must defer binding the `WRITE` lease until payload mutation begins; rollback semantics require distinct allocations.

**Query & Await.** `View.query` inspects without subscribing: `NotReady` when allocated and live below target version, `Unknown` when missing/retired/overwritten/failed. `Await` coalesces duplicate waiters per `(consumer, object, version)`, notifies at `μ + 1` if already ready, or sends `Invalidated` on overwrite/retirement; readers still need active `READ` leases alongside readiness to start access work.

**Delayed Snapshots.** Channels retain the latest delivered snapshot per `(source_id, key)` enforcing `sampled_at <= delivered_at`, throwing `ValueError` for undeclared sources and `None` when empty. Bumping `source_epoch` clears prior keys; within one epoch, strictly older/duplicate versions cannot regress state. Components may act on valid stale telemetry while kernel resource arbitration runs against exact live pools. Intentional packet reordering belongs to explicit network components.

**Partial-Order Traces.** `Intent`, `Submission`, `Span`, and `Visibility` act as optional observation tags over half-open intervals `[start, end)`: one operation may span multiple intervals or share fused kernels, and unknown boundaries remain explicitly unknown rather than invented from display precision. For example, correlating 42,540 H2D copies in real Nsight SQLite traces (`review/trace_probe.py` on the `dev` branch) showed 41,922 GPU DMA starts occurring before `cudaMemcpyAsync` returned, leaving driver internal submission unmeasured between overlapping CPU API and GPU DMA intervals.

**Non-Intrusive Observation.** Toggling detailed tracing may change host CPU runtime and file size, never virtual time, PRNG draws, event precedence, or final states. Conversely, monitoring RPCs or metric queries executed *by the simulated inference system* carry real simulated costs inside the model. Backend comparisons assert §7 observable outputs while ignoring internal wakeup identities.

## 7. Nine Minimal Acceptance Counterexamples (C1–C9)

All cases start idle with zero baseline delays (`ms`, decimal `MB`/`GB`) comparing attempt outcomes, ownership generations, capacity curves, finish times, visibility states, decisions, and stop reasons:

| ID | Setup & Actions | Required Observable Outcome |
|---|---|---|
| C1 Same-Instant Contention | Capacity 1; A and B acquire at same microstep (`A < B`), B `REJECT`; swap insertion order and rerun. Repeat with `WAIT` and cancel A before delivery | Only A wins regardless of insertion order; B gets `Denied` with zero work. With `WAIT`+`Cancel(A)`, A gets `Cancelled` and B receives `Granted` per §4.3 |
| C2 Atomic vs Stepwise | X and Y capacity 1 each; Y busy; request `(X, Y)` then cancel | `ATOMIC` leaves X free; `STEPWISE` holds X in `reserved_pending`; neither starts work; canceling restores free X without disturbing Y's holder |
| C3 In-Flight Teardown | A writes slot 7 `[0, 5)` non-interruptible; A stops/retires at `2`; B acquires slot 7 at `3`. Repeat stopping A at control phase `5` | B acquires slot 7 no earlier than after `5`; A emits no new output. Stopping at phase `5` settles full physical work while suppressing unpublished results |
| C4 Stale Notice | Slot 7 retires gen 8 and allocates gen 9; inject late gen-8 finish and duplicate release | Gen-9 owner, occupancy, version, and waiters remain untouched; gen-9 finish fires normally once |
| C5 Dynamic Rate Recompute | `20 GB/s` link; A sends `100 MB` at `0`, B sends `100 MB` at `2` (equal weight) | At `2`, A has `60 MB` left, prior completion at `5` invalidates, A finishes at `8`, B at `10` with zero extra releases or events beyond `10` |
| C6 Joint Rate Caps | A and B each send `100 MB` at `0` sharing `20 GB/s`; A also capped at `4 GB/s` sink (plus split & weighted variants below) | Initial rates `4` & `16 GB/s`; B finishes at `6.25`, A at `25` |
| C7 Delayed Stale Snapshot | v1 sampled `1` delivered `6`; v2 sampled `2` delivered `4`; initial unknown | Unknown at `3`; v2 visible at `4`; still v2 after `6`; higher versions from older epochs cannot overwrite new epochs |
| C8 Asynchronous Intervals | API `[0, 4)`, device DMA `[2, 5)`, source free `5`, destination readable `7`; consumer queries & awaits at `6` | Overlap `2` with unknown internal submission; query at `6` returns `NotReady` without auto-retry; single `DataReady` arrives at `7` |
| C9 Observation Transparency | Run C1–C8 with tracing off vs on, across Heap and SimPy backends | Identical external outputs, virtual end time, same-instant winners, receipt order, generations, and decisions |

**C6 Split Variant.** `X = 10 MB/ms`, `Y = 10 MB/ms`. A uses `100 MB` on `X` at `0`; B uses `120 MB` on `Y` at `0`; at `2`, C joins needing `20 MB` consuming `1 MB` of both `X` and `Y` per work unit (equal weights) -> all run at `5 MB/ms`; at `6`, C completes leaving A/B with `60`/`80 MB`, jumping back to `10 MB/ms` to finish at `12` and `14` (B's stale predicted finish at `12` must be dropped safely alongside A's real finish at `12`, matching global and local recomputation).

**C6 Heterogeneous Consumption Variant.** Capacity `12`, two equal-weight work items of `10` with demands `2` and `1` run at rates `4` (`8` and `4` physical shares). Rescaling the first to `(work=20, demand=1, weight=2)` yields rates `8` and `4`, identical physical shares, and identical finish time `2.5`.

## 8. Backend Choice & Real-System Integration Boundaries

Python stdlib `heapq` implements §2 keys cleanly; `SimPy` 4.1.2 `Environment.schedule` supports `(time, priority, eid, event)` adapters matching microstep precedence exactly.

Both schedulers and rate solvers plug out cleanly (`review/trace_probe.py` on the `dev` branch and [SimGrid linear resource models](https://simgrid.org/doc/latest/Models.html) serve as external solver benchmarks). Optimize hotspots incrementally only while preserving every C1–C9 invariant.

| System Pattern | Behaviors to Correlate | Required Evidence Boundaries |
|---|---|---|
| MoE Expert Prefetch & Reordering | Expert generations, finish notices, point-in-time queries & batch membership | Experts unfinished at check time miss selection; never replace non-blocking checks with blocking waits silently |
| Host Pinned Staging Buffers | Staging pool fills, submission windows, source slot release & VRAM reuse | CPU prep and GPU DMA overlap via shared triggers rather than naive serial summation |
| Paged KV & Hybrid State Pools | Allocator reserved footprint, VRAM residency, transfer traffic & operator paths | Keep static admission quotas, runtime leases, and speculative scratch buffers separated |
| Tiered Caching & Prefix Reuse | Logical tokens, device hits, host reloads & incremental compute | Decompose into actual reloaded bytes + incremental compute rather than scaling full-sequence curves linearly |
| Cluster PD Disaggregation | Shared NIC egress, sender in-flight leases, receiver readiness & stale load views | Flag uncalibrated cluster transfers and decision-inversion bounds explicitly |

Passing C1–C9 verifies DES kernel semantics; engineering prediction fidelity on specific inference stacks still requires independent trace alignment and candidate-ranking regret validation.
