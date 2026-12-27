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
    """Vendor-neutral numerical data format storing exact rational bitwidth and compute tier key.

    Mathematical Model:
        Effective storage density per parameter/element combines payload bits ``b_elem`` and
        amortized per-block metadata scale bits ``b_scale`` over group size ``g``:

            b_eff             = b_elem + b_scale / g         [bits / elem]
            bytes_per_element = Fraction(b_eff, 8)           [bytes / elem]

        Built-in block-scaled formats (exact rational strings preventing FP rounding drift):
        - ``NVFP4``:      ``4 + 8 / 16   = '9/2'``  (4-bit E2M1 + FP8 E4M3 scale per 16 elems)
        - ``MXFP4``:      ``4 + 8 / 32   = '17/4'`` (4-bit E2M1 + E8M0 scale per 32 elems)
        - ``W4A16_G128``: ``4 + 16 / 128 = '33/8'`` (4-bit int + FP16 scale per 128 elems)
        - ``Q8_0``:       ``8 + 16 / 32  = '17/2'`` (8-bit int + FP16 scale per 32 elems)

    Reference(s):
        - NVIDIA Blackwell Microscaling (NVFP4 E2M1+E4M3); OCP Microscaling (MX) Spec v1.0 (MXFP4).
        - AWQ / GPTQ group-wise W4A16 weight quantization.

    Applicability:
        Exact memory traffic, weight footprint, KV cache byte-per-token accounting, and hardware
        throughput tier routing via ``compute_key``.

    Simplifications & Omissions:
        - Omits second-level per-tensor FP32 global scale scalars (negligible compared to weights),
          integer zero-point scale terms beyond specified ``bits``, and tile padding alignment bytes.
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
Q8_0 = DType("q8_0", "17/2", "int8")  # 8-bit int + 1 FP16 scale / 32 elems = 8.5 bits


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

    @classmethod
    def from_hf_config(
        cls,
        config: Mapping,
        *,
        kv_cache: DType | None = None,
        recurrent_state: DType | None = None,
        overrides: Mapping[str, QuantRule] | None = None,
    ) -> QuantPolicy:
        """Infer a scoped ``QuantPolicy`` from a HuggingFace ``config.json`` dictionary.

        Mathematical Model:
            Maps ``quantization_config`` group/method metadata (``compressed-tensors``,
            ``modelopt``, ``fp8``, ``awq``, ``gptq``) and fallback ``torch_dtype`` onto canonical
            InfraRig operator scopes (``full_proj``, ``linear_proj``, ``moe_ffn``, ``shared_expert``,
            ``dense_ffn``, ``lm_head``). Weight + input-activation schemes select ``w_dt.compute_key``
            (weight-only W4A16 falls back to ``a_dt.compute_key`` or base compute tier). Ignored
            patterns (``ignore``, ``modules_to_not_convert``, ``exclude_modules``) revert matched
            scopes to unquantized ``base_dt``.

        Reference(s):
            HuggingFace ``quantization_config``, ``vllm/compressed-tensors``, NVIDIA ModelOpt schemas.

        Applicability:
            Zero-touch baseline quantization derivation directly from released checkpoints.

        Simplifications & Omissions:
            - Intentionally skips auxiliary ``mtp.*`` and ``vision*`` module patterns unless mapped
              explicitly by the caller via ``overrides``.
            - When a single linear layer inside a scope uses heterogeneous group bitwidths, applies the
              matched group's scheme across the entire scope.
        """
        text_cfg = config.get("text_config", config)
        base_dt = _parse_base_dtype(
            text_cfg.get("torch_dtype")
            or text_cfg.get("dtype")
            or config.get("torch_dtype")
            or config.get("dtype")
        )
        rec_dt = recurrent_state or _parse_base_dtype(
            text_cfg.get("mamba_ssm_dtype") or config.get("mamba_ssm_dtype"), default=FP32
        )

        qcfg = config.get("quantization_config") or text_cfg.get("quantization_config")
        kv_dt = kv_cache
        default_w = base_dt
        default_a = base_dt
        scope_rules: dict[str, QuantRule] = {}

        if isinstance(qcfg, Mapping):
            if kv_dt is None and isinstance(qcfg.get("kv_cache_scheme"), Mapping):
                kv_dt = _dtype_from_scheme(qcfg["kv_cache_scheme"], base_dt)

            groups = qcfg.get("config_groups")
            if isinstance(groups, Mapping):
                for group in groups.values():
                    if not isinstance(group, Mapping):
                        continue
                    targets = group.get("targets") or ()
                    if not isinstance(targets, (list, tuple)):
                        continue
                    matched: set[str] = set()
                    for tgt in targets:
                        if isinstance(tgt, str):
                            matched |= _match_scopes(tgt)
                    if not matched:
                        continue
                    w_scheme = group.get("weights")
                    a_scheme = group.get("input_activations")
                    w_dt = _dtype_from_scheme(w_scheme, base_dt)
                    a_dt = _dtype_from_scheme(a_scheme, base_dt) if a_scheme else base_dt
                    ck = w_dt.compute_key if a_scheme else a_dt.compute_key
                    if "__default__" in matched:
                        default_w, default_a = w_dt, a_dt
                        matched.discard("__default__")
                    for scope in matched:
                        scope_rules[scope] = QuantRule(weight=w_dt, activation=a_dt, compute_key=ck)
            else:
                method = str(qcfg.get("quant_method") or "").strip().lower()
                algo = str(qcfg.get("quant_algo") or "").strip().upper()
                if method == "fp8" or algo == "FP8":
                    default_w, default_a = FP8, FP8
                    scope_rules.setdefault(
                        "lm_head",
                        QuantRule(
                            weight=base_dt, activation=base_dt, compute_key=base_dt.compute_key
                        ),
                    )
                elif method in ("nvfp4", "modelopt") and algo in ("", "NVFP4"):
                    default_w, default_a = NVFP4, NVFP4
                    scope_rules.setdefault(
                        "lm_head",
                        QuantRule(
                            weight=base_dt, activation=base_dt, compute_key=base_dt.compute_key
                        ),
                    )
                elif method in ("awq", "gptq"):
                    bits = int(qcfg.get("bits", 4))
                    gs = int(qcfg.get("group_size", 128))
                    if bits == 4 and gs == 128:
                        default_w = W4A16_G128
                    else:
                        default_w = DType(f"w{bits}a16", bits, base_dt.compute_key)
                    default_a = base_dt
                    scope_rules.setdefault(
                        "lm_head",
                        QuantRule(
                            weight=base_dt, activation=base_dt, compute_key=base_dt.compute_key
                        ),
                    )

            ignored = (
                qcfg.get("ignore")
                or qcfg.get("modules_to_not_convert")
                or qcfg.get("exclude_modules")
                or ()
            )
            if isinstance(ignored, (list, tuple)):
                base_rule = QuantRule(
                    weight=base_dt, activation=base_dt, compute_key=base_dt.compute_key
                )
                for pat in ignored:
                    if isinstance(pat, str):
                        for scope in _match_scopes(pat):
                            if scope != "__default__":
                                scope_rules[scope] = base_rule

        if overrides:
            scope_rules.update(overrides)

        return cls(
            weight=default_w,
            activation=default_a,
            kv_cache=kv_dt or base_dt,
            recurrent_state=rec_dt,
            overrides=scope_rules,
        )


def _parse_base_dtype(raw, *, default: DType = BF16) -> DType:
    if not raw:
        return default
    key = str(raw).strip().lower()
    if key in ("bfloat16", "bf16"):
        return BF16
    if key in ("float16", "fp16", "half"):
        return FP16
    if key in ("float32", "fp32", "float"):
        return FP32
    if key in ("float8", "fp8", "fp8_e4m3", "float8_e4m3fn"):
        return FP8
    if key in ("int8",):
        return INT8
    return default


def _dtype_from_scheme(scheme: Mapping | None, fallback: DType) -> DType:
    if not isinstance(scheme, Mapping):
        return fallback
    num_bits = int(scheme.get("num_bits", 16))
    kind = str(scheme.get("type", "float")).strip().lower()
    group_size = scheme.get("group_size")
    if num_bits == 4 and kind == "float":
        if group_size == 16:
            return NVFP4
        if group_size == 32:
            return MXFP4
        return DType("fp4", 4, "fp4")
    if num_bits == 4 and kind == "int":
        if group_size == 128:
            return W4A16_G128
        return DType("int4", 4, "int4")
    if num_bits == 8 and kind == "float":
        return FP8
    if num_bits == 8 and kind == "int":
        return INT8
    if num_bits == 32:
        return FP32
    return fallback


def _match_scopes(pattern: str) -> set[str]:
    p = pattern.strip().lower()
    if not p or p.startswith(("mtp.", "vision", "visual")):
        return set()
    if p == "linear":
        return {"__default__"}
    scopes: set[str] = set()
    if "lm_head" in p:
        scopes.add("lm_head")
    if "self_attn" in p or "full_attn" in p:
        scopes.add("full_proj")
    if "linear_attn" in p or "mamba" in p or ".ssm" in p:
        scopes.add("linear_proj")
    if "shared_expert" in p and not p.endswith("shared_expert_gate"):
        scopes.add("shared_expert")
    elif "experts" in p and "shared" not in p:
        scopes.add("moe_ffn")
    elif (".mlp" in p or p == "mlp") and not any(
        tok in p for tok in ("expert", "gate", "hyper_connection")
    ):
        scopes.add("dense_ffn")
    return scopes
