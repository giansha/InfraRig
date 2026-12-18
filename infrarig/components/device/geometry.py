"""Homogeneous placement domains and dense tile geometry.

Mathematical Model:
    Local and shared rates C_r use resource units/ns. A signature with
    peak P consumes F*C_engine/P reference FLOPs. Solo time is max(D_r/C_r).
    Round each allocation q to ceil(q/g)*g. For full-tile GEMM, ceil(M/m)
    *ceil(N/n) groups each execute 2*m*n*ceil(K/k)*k FLOPs. The compute-only
    wave diagnostic assumes one group per domain and no other residents.
Reference(s):
    ARCHITECTURE_V02A.md sections 3-6; NVIDIA Matrix Multiplication Background
    User's Guide, tile and wave quantization. ComputeUnitSpec rate normalization.
Applicability:
    Dense rectangular GEMM, one matrix engine per domain with a shared
    reference rate across precision paths. Memory service is caller-specified.
Simplifications & Omissions:
    No inferred cache hits, warp scheduling, alignment rules or vendor dispatch.
    Wave time is a diagnostic, never a cap on sibling progress.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field
from fractions import Fraction

from .plans import ComputeSignature, ExecutionPlan, KernelCost, integer, name, number, quantity


def _ceil(x, y):
    return (x + y - 1) // y


@dataclass(frozen=True)
class HardwareSpec:
    """Rates per domain (local) and per device (shared). Every peak is per domain."""

    domains: int
    space: dict[str, int]
    local: dict[str, Fraction]
    shared: dict[str, Fraction]
    peaks: dict[ComputeSignature, Fraction] = field(default_factory=dict)
    granularity: dict[str, int] = field(default_factory=dict)
    units: dict[str, str] = field(default_factory=dict)
    source: str = "user"

    def __post_init__(self):
        integer(self.domains)
        if "block" not in self.space or self.local.keys() & self.shared.keys():
            raise ValueError("require block capacity and distinct local/shared rates")
        for k, v in (*self.space.items(), *self.granularity.items()):
            name(k)
            integer(v)
        if self.granularity.keys() - self.space.keys():
            raise ValueError("unknown allocation granularity")
        for attr in ("local", "shared"):
            object.__setattr__(
                self,
                attr,
                {name(k): quantity(v, positive=True) for k, v in getattr(self, attr).items()},
            )
        if self.units.keys() - (self.local.keys() | self.shared.keys()) or any(
            not isinstance(u, str) or not u.endswith("/ns") for u in self.units.values()
        ):
            raise ValueError("expected rate units per ns")
        if not isinstance(self.source, str) or not self.source:
            raise ValueError("hardware source is required")
        for sig in self.peaks:
            if (
                not isinstance(sig, ComputeSignature)
                or sig.engine not in self.local
                or sig.sparsity != "dense"
            ):
                raise ValueError("unsupported signature")
        object.__setattr__(
            self, "peaks", {k: quantity(v, positive=True) for k, v in self.peaks.items()}
        )

    def footprint(self, space):
        """Validate and round an indivisible group's allocation."""
        result = {}
        for k, v in {"block": 1, **space}.items():
            g = self.granularity.get(k, 1)
            result[k] = _ceil(integer(v), g) * g
            if result[k] > self.space.get(k, 0):
                raise ValueError(f"{k} exceeds domain capacity")
        return result

    def roofline(self, stage, signature, flops, traffic=None):
        """Return isolated time and physical services at the declared reference rates."""
        if signature not in self.peaks:
            raise ValueError("unsupported compute signature")
        engine = signature.engine
        service = {k: quantity(v, positive=True) for k, v in (traffic or {}).items()}
        rates = self.local | self.shared
        if engine in service or service.keys() - rates.keys():
            raise ValueError("invalid or duplicate demand")
        service[engine] = quantity(flops, positive=True) * rates[engine] / self.peaks[signature]
        return KernelCost(
            stage, max(v / rates[k] for k, v in service.items()), service, signature=signature
        )

    def gemm(self, key, signature, *, shape, tile, traffic=None, **kwargs):
        """Full-tile dense GEMM. Supply per-group traffic and optional placement constraints."""
        m, n, k = map(integer, shape)
        bm, bn, bk = map(integer, tile)
        groups = _ceil(m, bm) * _ceil(n, bn)
        work = 2 * bm * bn * _ceil(k, bk) * bk
        phase = self.roofline("compute", signature, work, traffic)
        width = len(kwargs.get("domains", ())) or self.domains
        return ExecutionPlan(
            key,
            (phase,),
            groups=groups,
            details={
                "hardware_digest": self.digest,
                "shape": list(shape),
                "tile": list(tile),
                "useful_flops": 2 * m * n * k,
                "executed_flops": groups * work,
                "compute_wave_ns": number(work * _ceil(groups, width) / self.peaks[signature]),
                "traffic_model": "per_group" if traffic else "compute_only",
            },
            **kwargs,
        )

    def record(self):
        return dict(
            vars(self),
            local={k: number(v) for k, v in self.local.items()},
            shared={k: number(v) for k, v in self.shared.items()},
            peaks=[
                [asdict(k), number(self.peaks[k])]
                for k in sorted(self.peaks, key=lambda x: tuple(vars(x).values()))
            ],
        )

    @property
    def digest(self):
        """Stable binding for costs materialized before DES admission."""
        return hashlib.sha256(
            json.dumps(self.record(), sort_keys=True, allow_nan=False).encode()
        ).hexdigest()

    @classmethod
    def load(cls, record):
        data = dict(record)
        rows = data.pop("peaks")
        peaks = {ComputeSignature(**sig): v for sig, v in rows}
        if len(peaks) != len(rows):
            raise ValueError("duplicate signature")
        return cls(peaks=peaks, **data)
