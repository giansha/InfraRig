"""Extensible vendor-neutral data types and scoped quantization policies."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction


def parse_bits(value: int | str) -> Fraction:
    if type(value) is int and value >= 1:
        return Fraction(value)
    if isinstance(value, str) and "/" in value:
        parts = value.split("/")
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            n, d = int(parts[0]), int(parts[1])
            if n >= 1 and d >= 1:
                return Fraction(n, d)
    raise ValueError(f"expected positive integer or 'p/q' bitwidth, got {value!r}")


@dataclass(frozen=True)
class DType:
    """Data representation decoupled from hardware vendor names.

    ``bits`` captures effective storage bits per element including block-scaling
    metadata (e.g. NVFP4 = 4 + 8/16 = '9/2', OCP MXFP4 = 4 + 8/32 = '17/4',
    W4A16 group-128 = 4 + 16/128 = '33/8'). ``compute_key`` selects the matching
    hardware throughput tier on any DeviceSpec.
    """

    name: str
    bits: int | str
    compute_key: str

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("DType.name must be a nonempty string")
        parse_bits(self.bits)
        if not isinstance(self.compute_key, str) or not self.compute_key.strip():
            raise ValueError("DType.compute_key must be a nonempty string")
        object.__setattr__(self, "compute_key", self.compute_key.lower())

    @property
    def bytes_per_element(self) -> Fraction:
        return parse_bits(self.bits) / 8


# Standard open-source numeric formats; users can define arbitrary custom DTypes.
FP32 = DType("fp32", 32, "fp32")
FP16 = DType("fp16", 16, "fp16")
BF16 = DType("bf16", 16, "bf16")
FP8 = DType("fp8", 8, "fp8")
INT8 = DType("int8", 8, "int8")
NVFP4 = DType("nvfp4", "9/2", "fp4")  # 4-bit E2M1 + 1 FP8 E4M3 scale / 16 elems = 4.5 bits
MXFP4 = DType("mxfp4", "17/4", "fp4")  # 4-bit E2M1 + 1 E8M0 scale / 32 elems = 4.25 bits
W4A16_G128 = DType("w4a16_g128", "33/8", "fp16")  # 4-bit + FP16 scale / 128 elems = 4.125 bits


@dataclass(frozen=True)
class QuantRule:
    """Scoped override for an operator family or named module (e.g. 'lm_head', 'moe_ffn')."""

    weight: DType | None = None
    activation: DType | None = None
    compute_key: str | None = None
    qk_compute_key: str | None = None
    pv_compute_key: str | None = None

    def __post_init__(self):
        for name in ("compute_key", "qk_compute_key", "pv_compute_key"):
            val = getattr(self, name)
            if val is not None:
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"QuantRule.{name} must be a nonempty string or None")
                object.__setattr__(self, name, val.lower())


@dataclass(frozen=True)
class QuantPolicy:
    """Hardware-agnostic default data types plus arbitrary per-scope QuantRule overrides."""

    weight: DType = BF16
    activation: DType = BF16
    kv_cache: DType = BF16
    recurrent_state: DType = FP32
    overrides: Mapping[str, QuantRule] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "overrides", dict(self.overrides))

    def rule_for(self, scope: str) -> QuantRule:
        return self.overrides.get(scope, QuantRule())

    def weight_for(self, scope: str) -> DType:
        return self.rule_for(scope).weight or self.weight

    def activation_for(self, scope: str) -> DType:
        return self.rule_for(scope).activation or self.activation

    def compute_key_for(self, scope: str, *, default_dtype: DType | None = None) -> str:
        rule = self.rule_for(scope)
        if rule.compute_key is not None:
            return rule.compute_key
        base = default_dtype or self.weight_for(scope)
        return base.compute_key
