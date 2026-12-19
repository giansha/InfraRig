"""Logical matrix tasks and a full-tile analytical provider.

Mathematical Model:
    For each active expert e, valid M_e rows cost 2*M_e*N*K useful FLOPs.
    One group executes 2*bM*bN*K FLOPs including M padding; N,K are aligned.
    Each group reads bM*K activation elements, writes bM*bN outputs and
    references K*bN elements of B[e,n]. Optional masked I/O uses valid M.
    The cold serial fully associative LRU holds L equal weight strips only.
    A miss adds one strip to external traffic. See HardwareSpec.roofline.
Reference(s):
    ARCHITECTURE_V02A.md sections 1 and 8, T4 G1-G5. Mattson stack distance.
Applicability:
    Independent dense products, no split K. Explicit ordered assignment counts.
    The same logical task may be lowered by a workspace callable or TileSight.
Simplifications & Omissions:
    No inter-launch state, activation reuse, cache competition, alignment
    amplification, synchronization overhead or guaranteed hardware issue order.
    LRU is a controlled traffic scenario, not an inferred GPU cache policy.
"""

from dataclasses import asdict, dataclass
from collections import OrderedDict

from infrarig.components.device.plans import ExecutionPlan, integer, name
from .analytical import ComputeSignature

_WIDTH = {"fp16": 2, "bf16": 2, "fp32": 4}


@dataclass(frozen=True)
class Matmul:
    """One expert's A[M,K] @ B[K,N]. B identity is scoped to this grouped task."""

    expert: int
    m: int
    n: int
    k: int

    def __post_init__(self):
        if type(self.expert) is not int or self.expert < 0:
            raise ValueError("invalid expert")
        for x in (self.m, self.n, self.k):
            integer(x)


@dataclass(frozen=True)
class GroupedMatmul:
    """Ordered independent products with a shared numerical contract, including singleton GEMM."""

    key: str
    products: tuple[Matmul, ...]
    dtype: str = "fp16"
    accumulator: str = "fp32"

    def __post_init__(self):
        name(self.key)
        object.__setattr__(self, "products", tuple(self.products))
        if not self.products or not all(isinstance(p, Matmul) for p in self.products):
            raise ValueError("expected active products")
        if len({p.expert for p in self.products}) != len(self.products):
            raise ValueError("duplicate weight identity")
        if self.dtype not in _WIDTH or self.accumulator not in _WIDTH:
            raise ValueError("unsupported precision")

    @property
    def useful(self):
        return sum(2 * p.m * p.n * p.k for p in self.products)

    def signature(self, engine="tensor", op="mma"):
        return ComputeSignature(engine, op, self.dtype, self.dtype, self.accumulator, self.dtype)

    def record(self):
        return dict(
            products=[asdict(p) for p in self.products],
            dtype=self.dtype,
            accumulator=self.accumulator,
            useful_flops=self.useful,
        )


@dataclass(frozen=True)
class Strip:
    expert: int
    row: int
    col: int
    valid: int
    miss: bool
    distance: int | None


def strips(task, bm, bn, *, cache=0, order=None):
    """Traverse equal K-by-bN weight strips. Order is a permutation of natural group indices."""
    integer(bm)
    integer(bn)
    if type(cache) is not int or cache < 0:
        raise ValueError("invalid weight capacity")
    tiles = []
    for p in task.products:
        if p.n % bn or p.k != task.products[0].k:
            raise ValueError("require aligned N and uniform K")
        for row in range(0, p.m, bm):
            for col in range(0, p.n, bn):
                tiles.append((p.expert, row, col, min(bm, p.m - row)))
    indices = list(range(len(tiles)))
    if order is not None:
        order = list(order)
        if sorted(order) != indices or any(type(i) is not int for i in order):
            raise ValueError("expected group permutation")
        indices = order
    recent = OrderedDict()
    for i in indices:
        e, r, c, m = tiles[i]
        key = (e, c)
        distance = list(reversed(recent)).index(key) if key in recent else None
        recent[key] = None
        recent.move_to_end(key)
        yield Strip(e, r, c, m, distance is None or distance >= cache, distance)


def analytical(
    task,
    hw,
    *,
    tile,
    engine="tensor",
    op="mma",
    cache=0,
    order=None,
    masked=False,
    space=None,
    launch_ns=0,
):
    """Price one launch with local compute and shared 'memory' service. See module equations."""
    bm, bn = tile
    sig = task.signature(engine, op)
    k = task.products[0].k
    width = _WIDTH[task.dtype]
    rows = list(strips(task, bm, bn, cache=cache, order=order))
    costs = []
    for s in rows:
        io = (s.valid if masked else bm) * (k + bn)
        memory = width * (io + s.miss * k * bn)
        costs.append((hw.roofline("expert_gemm", sig, 2 * bm * bn * k, {"memory": memory}),))
    return ExecutionPlan(
        task.key,
        costs[0],
        len(rows),
        space or {},
        launch_ns=launch_ns,
        other_groups=tuple(costs[1:]),
        details=task.record()
        | dict(
            backend="full_tile",
            tile=[bm, bn],
            cache_strips=cache,
            masked=masked,
            hardware_digest=hw.digest,
            dispatch=[asdict(s) for s in rows],
            executed_flops=len(rows) * 2 * bm * bn * k,
            weight_ddr_bytes=sum(s.miss for s in rows) * width * k * bn,
        ),
    )


def materialize(task, provider):
    """Check the logical boundary of a workspace callable returning (hardware, plan)."""
    hw, p = provider(task)
    if p.key != task.key or any(p.details.get(k) != v for k, v in task.record().items()):
        raise ValueError("provider changed logical work or numerical contract")
    if p.details.get("hardware_digest") != hw.digest:
        raise ValueError("missing or inconsistent hardware binding")
    return hw, p
