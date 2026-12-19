"""T5 retrospective, closed-launch analytical ablations for paged QSA.

Mathematical Model:
    g=ceil(q/8), 2g CTAs. A CTA handles 8x8 query heads, d=256.
    For U selected keys rounded to BN, S=64U logits and V=256U elements.
    Padded QK and PV each cost F=2*S*256 FLOPs. Logical work counts
    min(2048, prefix + row + 1) keys per query head. B0 charges one product
    each at half peak. B1+ issues QK twice (two Q limbs). B2+ issues
    FP4 PV four times (two P x two V limbs). FP16 PV uses one product.
    Count 5 scalar ops/logit, 2 per expanded V, 2 per reordered V,
    2 limbs x (6 per quantized value + 8 per 16-value scale), plus
    two scalar normalization ops per accumulated output per BN tile.
    DRAM per CTA = 2*144*U*miss + 2*64*256*2 bytes (packed K,V and Q,O).
    B0 uses global max at 50% compute, 75% bandwidth. B1/B2 take the
    max of tensor, vector and memory times per wave. B3 serializes
    expansion/reblocking, QK, softmax, quantization and PV with three
    barriers per Exact-V tile or two per FP4 tile. Model first fetch
    + (L-1)*max(fetch,overlappable)
    + final overlappable work; remaining work serial. Bound by aggregate
    service and by the longest domain. Each CTA holds SMEM throughout.
    Compact scans one 4-byte word per causal four-key block per query
    tile. Scatter reads q*2048 indices. Time both at the memory roof.
Reference(s):
    SGLang 8f304aa5 qsa_sm120_fp4_prefill.cuh (qk_ldsm, SmemExact,
    SmemQuantizedPv, pv_fp4_tile, requantize_v_fp4, qsa_compact_kernel),
    kernel-probe.py, ARCHITECTURE_V02A.md T5. Rates are scenario priors.
Applicability:
    Single prefill chunk, high overlap union, no split-K or row rescue.
    Fused union body and bandwidth floors for preparation, in ns.
Simplifications & Omissions:
    Scenario counts for scalar instructions and barriers, unknown clock,
    register spills, cache and bank conflicts. Ignore launch latency here
    (service retains v3 host cost), wide checks, bitmap atomics, kernel
    setup and early returns. Tail chunks with split-K use a labeled proxy.
    Historical targets known. No numerical quality inference or blind claim.
"""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Scenario:
    fp4: float = 1187500  # FLOP/ns device-wide
    fp16: float = 419000
    vector: float = 26000  # scalar-equivalent operations/ns
    memory: float = 1792  # bytes/ns
    miss: float = 0.5
    union: float = 1.0
    resident: int = 2
    barrier_ns: float = 16

    def __post_init__(self):
        if (
            min(self.fp4, self.fp16, self.vector, self.memory) <= 0
            or not 0 <= self.miss <= 1
            or self.union < 1
            or self.resident not in (1, 2)
            or self.barrier_ns < 0
        ):
            raise ValueError("invalid scenario")


def predict(q, context, mode, level, scenario=Scenario()):
    """Inclusive context length. Returns a closed-launch estimate, not per-SM Flow service."""
    if mode not in ("fp16", "fp4") or level not in range(4) or not 0 < q <= context:
        raise ValueError("invalid QSA point")
    a = scenario
    fp4 = mode == "fp4"
    bn = 64 if fp4 else 32
    smem = 39488 if fp4 else 45920
    cap = min(102400 // smem, a.resident) if level == 3 else 1
    groups = 2 * ceil(q / 8)
    steps = ceil(min(context, 2048 * a.union) / bn)
    u = steps * bn
    s, v = 64 * u, 256 * u
    f = 2 * s * 256
    limbs = 4 if fp4 and level >= 2 else 1
    counts = dict(
        qk=f * (2 if level else 1),
        pv=f * limbs,
        softmax=5 * s if level else 0,
        unpack=2 * v if level >= 2 else 0,
        reorder=0,
        quantize=0,
        scales=0,
        normalize=0,
    )
    if fp4 and level >= 2:
        counts.update(
            reorder=2 * v,
            quantize=12 * (v + s),
            scales=16 * ((v + s) // 16),
            normalize=2 * 64 * 256 * steps,
        )
    qk = counts["qk"] / a.fp4
    pv = counts["pv"] / (a.fp4 if fp4 else a.fp16)
    scalar = sum(n for k, n in counts.items() if k not in ("qk", "pv")) / a.vector
    kv = 2 * 144 * u * a.miss / a.memory
    io = 2 * 64 * 256 * 2 / a.memory
    totals = dict(matrix=0.0, vector=0.0, memory=0.0, pipeline=0.0)
    body = 0
    for start in range(0, groups, 170 * cap if level else groups):
        live = min(groups - start, 170 * cap) if level else groups
        share = 170 * ceil(live / 170) if level else live * 2
        bounds = dict(
            matrix=(qk + pv) * share,
            vector=scalar * share,
            memory=(kv + io) * live / (1 if level else 0.75),
            pipeline=0.0,
        )
        if level == 3:
            # Exact-V has a three-buffer prefetch. FP4 starts next K,V after S2.
            overlap = pv if fp4 else qk + pv + scalar
            visible = (qk + pv + scalar - overlap) * share
            part = overlap * share
            bounds["pipeline"] = (
                visible
                + io * live
                + (2 if fp4 else 3) * steps * a.barrier_ns
                + (kv * live + part + (steps - 1) * max(kv * live, part)) / steps
            )
        body += max(bounds.values())
        for key, x in bounds.items():
            totals[key] += x
    scan = sum((context - q + min(i + 8, q) + 3) // 4 for i in range(0, q, 8))
    compact = 4 * scan / a.memory
    scatter = q * 2048 * 4 / a.memory
    ramp = min(q, max(0, 2048 - (context - q)))
    valid_keys = ramp * (context - q) + ramp * (ramp + 1) // 2 + (q - ramp) * 2048
    return dict(
        ns=body + compact + scatter,
        body_ns=body,
        compact_ns=compact,
        scatter_ns=scatter,
        logical_flops=4 * 16 * 256 * valid_keys,
        padded_flops=2 * f * groups,
        per_cta=counts,
        smem_bytes=smem,
        groups=groups,
        residency=cap,
        bounds_ns=totals,
        bottleneck=max(totals, key=totals.get),
        split_proxy=groups * 2 <= 340,
    )


def serving(n, background_ms, mode, level, scenario=Scenario()):
    """Replace the v3 serial GQA stage chunk by chunk. Tail split timing is unresolved."""
    points = [
        predict(min(n - i, 2048), min(i + 2048, n), mode, level, scenario)
        for i in range(0, n, 2048)
    ]
    return dict(
        ms=background_ms + 10 * sum(x["ns"] for x in points) / 1e6,
        chunks=len(points),
        split_proxies=sum(x["split_proxy"] for x in points),
    )
