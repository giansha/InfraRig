"""Pure-data first-principles architecture parameter derivation for heterogeneous devices.

Never instantiates a Workspace or hardcodes model topologies. Translates a
ModelArch, any DeviceSpec (GPU, NPU, TPU, or custom), a QuantPolicy, and
ParallelSpec into per-operator parameter dictionaries and compute-unit routing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

from .calibration import (
    CalibrationStore,
    evaluate_calibration_diagnostics,
    operator_signature_from_params,
)
from .hardware import DeviceSpec
from .quant import QuantPolicy


def _ceil_int(value: Fraction) -> int:
    return int(math.ceil(value))


def _norm_tile_union(value: int | str | Fraction) -> int | str:
    if isinstance(value, bool):
        raise ValueError("attn_tile_union_factor must be a rational >= 1, not bool")
    if isinstance(value, Fraction):
        frac = value
    elif type(value) is int:
        frac = Fraction(value)
    elif isinstance(value, str) and value.strip():
        frac = Fraction(value.strip())
    else:
        raise ValueError(f"invalid attn_tile_union_factor {value!r}")
    if frac < 1:
        raise ValueError(f"attn_tile_union_factor must be >= 1, got {value!r}")
    return frac.numerator if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"


@dataclass(frozen=True)
class EfficiencySpec:
    """Achievable per-family operator utilization coefficients in basis points (1..10_000).

    Mathematical Model:
        Maps discrete integers ``bps in [1, 10_000]`` to rational utilization fractions
        ``MFU = mfu_bps / 10_000`` and ``MBU = mbu_bps / 10_000`` scaling operator compute/memory
        work as ``W_eff = W_raw / MFU`` and ``B_eff = B_raw / MBU`` when uncalibrated.
        ``EfficiencySpec.roofline()`` sets every field to ``10_000`` (100% theoretical bound).

    Reference(s):
        Chowdhery et al. MFU definition; InfraRig ``MODEL_LIBRARY.md``.

    Applicability:
        First-principles uncalibrated Roofline estimation and gap analysis against physical limits.

    Simplifications & Omissions:
        Assumes constant utilization across all batch token lengths within an operator family;
        substitute ``CalibrationStore`` empirical anchors to capture shape-dependent efficiency.
    """

    gemm_mfu_bps: int = 5000
    gemm_mbu_bps: int = 7500
    attn_mfu_bps: int = 5000
    attn_mbu_bps: int = 7500
    linear_mfu_bps: int = 4000
    linear_mbu_bps: int = 7000
    moe_mfu_bps: int = 3500
    moe_mbu_bps: int = 7000
    elem_mbu_bps: int = 6500
    lm_head_mfu_bps: int = 5000
    lm_head_mbu_bps: int = 7500

    @classmethod
    def roofline(cls) -> EfficiencySpec:
        """100% MFU/MBU theoretical hardware roofline upper-bound preset."""
        return cls(
            gemm_mfu_bps=10_000,
            gemm_mbu_bps=10_000,
            attn_mfu_bps=10_000,
            attn_mbu_bps=10_000,
            linear_mfu_bps=10_000,
            linear_mbu_bps=10_000,
            moe_mfu_bps=10_000,
            moe_mbu_bps=10_000,
            elem_mbu_bps=10_000,
            lm_head_mfu_bps=10_000,
            lm_head_mbu_bps=10_000,
        )


@dataclass(frozen=True)
class ParallelSpec:
    """Single-rank parallelism divisors for per-device parameter derivation."""

    tp: int = 1
    ep: int = 1

    def __post_init__(self):
        if type(self.tp) is not int or self.tp < 1:
            raise ValueError("tp must be a positive integer")
        if type(self.ep) is not int or self.ep < 1:
            raise ValueError("ep must be a positive integer")


@dataclass(frozen=True)
class ModelArch:
    """Architecture geometry for dense, sparse-MoE, and hybrid linear+full-attention models."""

    hidden_size: int
    num_layers: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int = 151_936
    intermediate_size: int = 0
    full_attn_layers: int | None = None
    linear_attn_layers: int = 0
    linear_num_k_heads: int = 0
    linear_num_v_heads: int = 0
    linear_key_head_dim: int = 0
    linear_value_head_dim: int = 0
    linear_conv_kernel: int = 4
    linear_chunk_size: int = 64
    num_experts: int = 0
    top_k: int = 0
    moe_intermediate_size: int = 0
    shared_intermediate_size: int = 0
    moe_layers: int | None = None
    dense_ffn_layers: int | None = None
    moe_latent_size: int = 0
    mlp_matrices: int = 3
    attn_q_gate: bool = False
    attn_kv_budget: int = 0
    indexer_num_heads: int = 0
    indexer_kv_heads: int = 0
    indexer_head_dim: int = 0
    indexer_compress_ratio: int = 1

    def __post_init__(self):
        decoupled = self.moe_layers is not None or self.dense_ffn_layers is not None
        full = (
            self.num_layers - self.linear_attn_layers
            if self.full_attn_layers is None
            else self.full_attn_layers
        )
        eff_moe = (
            (self.num_layers if self.num_experts > 0 else 0)
            if self.moe_layers is None
            else self.moe_layers
        )
        eff_dense = (
            (0 if self.num_experts > 0 else self.num_layers)
            if self.dense_ffn_layers is None
            else self.dense_ffn_layers
        )
        object.__setattr__(self, "full_attn_layers", full)
        object.__setattr__(self, "moe_layers", eff_moe)
        object.__setattr__(self, "dense_ffn_layers", eff_dense)
        if self.hidden_size < 1 or self.num_layers < 1:
            raise ValueError("hidden_size and num_layers must be >= 1")
        if full < 0 or self.linear_attn_layers < 0:
            raise ValueError("full_attn_layers and linear_attn_layers must be >= 0")
        if eff_moe < 0 or eff_dense < 0:
            raise ValueError("moe_layers and dense_ffn_layers must be >= 0")
        if self.moe_latent_size < 0:
            raise ValueError("moe_latent_size must be >= 0")
        if eff_moe + eff_dense > self.num_layers:
            raise ValueError("moe_layers + dense_ffn_layers must be <= num_layers")
        if not decoupled:
            if full + self.linear_attn_layers != self.num_layers:
                raise ValueError("full_attn_layers + linear_attn_layers must equal num_layers")
        else:
            if full + self.linear_attn_layers > self.num_layers:
                raise ValueError("full_attn_layers + linear_attn_layers must be <= num_layers")
            if full + self.linear_attn_layers + eff_moe + eff_dense < self.num_layers:
                raise ValueError(
                    "full_attn_layers + linear_attn_layers + moe_layers + dense_ffn_layers "
                    "must be >= num_layers"
                )
        if full > 0 and (self.num_q_heads < 1 or self.num_kv_heads < 1 or self.head_dim < 1):
            raise ValueError("full attention layers require positive head counts and head_dim")
        if self.linear_attn_layers > 0 and (
            self.linear_num_k_heads < 1
            or self.linear_num_v_heads < 1
            or self.linear_key_head_dim < 1
            or self.linear_value_head_dim < 1
        ):
            raise ValueError("linear attention layers require positive linear head geometry")
        if eff_moe > 0:
            if self.num_experts < 1 or self.top_k < 1 or self.top_k > self.num_experts:
                raise ValueError(
                    "moe_layers > 0 requires num_experts >= 1 and 1 <= top_k <= num_experts"
                )
            if self.moe_intermediate_size < 1:
                raise ValueError("MoE models require positive moe_intermediate_size")
        elif self.num_experts > 0 and not decoupled:
            if self.top_k < 1 or self.top_k > self.num_experts:
                raise ValueError("MoE models require 1 <= top_k <= num_experts")
            if self.moe_intermediate_size < 1:
                raise ValueError("MoE models require positive moe_intermediate_size")
        if self.moe_latent_size > 0 and eff_moe == 0:
            raise ValueError("moe_latent_size > 0 requires moe_layers > 0")
        if eff_dense > 0 and self.intermediate_size < 1:
            raise ValueError("dense models require positive intermediate_size")
        if self.attn_kv_budget < 0 or self.indexer_compress_ratio < 1:
            raise ValueError("attn_kv_budget must be >= 0 and indexer_compress_ratio must be >= 1")
        if self.indexer_num_heads < 0 or self.indexer_kv_heads < 0 or self.indexer_head_dim < 0:
            raise ValueError("indexer geometry values must be nonnegative")

    def effective_kv_page_size(self, base_page_size: int) -> int:
        """Compute KV page size aligned to any compressed sparse indexer block stride.

        Mathematical Model:
            When a compressed sparse KV indexer is present (``indexer_num_heads > 0``,
            ``indexer_head_dim > 0``, and ``sigma = indexer_compress_ratio > 1``), aligns the
            logical KV page size to an exact multiple of the compression ratio:

                page_size_eff = base_page_size * sigma

            Otherwise returns ``base_page_size`` unchanged.

        Reference(s):
            Compressed sparse-indexer KV paging alignment paired with PagedAttention
            (Kwon et al., SOSP 2023).

        Applicability:
            Determining effective KV cache page granularity for serving batchers and memory
            pool sizing on dense or hybrid architectures with compressed sparse indexers.

        Simplifications & Omissions:
            - Returns ``base_page_size * sigma`` rather than ``lcm(base_page_size, sigma)`` so
              every compressed indexer entry spans whole logical pages without partial-page
              masking.
        """
        if type(base_page_size) is not int or base_page_size < 1:
            raise ValueError(f"base_page_size must be an integer >= 1, got {base_page_size!r}")
        if (
            self.indexer_num_heads > 0
            and self.indexer_head_dim > 0
            and self.indexer_compress_ratio > 1
        ):
            return base_page_size * self.indexer_compress_ratio
        return base_page_size

    @classmethod
    def from_hf_config(cls, config: dict) -> ModelArch:
        """Build ModelArch from a HuggingFace-style config.json dict (supports text_config).

        Also maps standard Mamba-2 HF/GGUF SSM keys (``ssm_heads``, ``ssm_head_dim``,
        ``ssm_d_state``) onto ``linear_num_v_heads``, ``linear_num_k_heads``,
        ``linear_value_head_dim``, and ``linear_key_head_dim`` when the explicit
        ``linear_*`` keys are absent or zero.
        """
        cfg = config.get("text_config", config)
        hidden = int(cfg["hidden_size"])
        num_layers = int(cfg["num_hidden_layers"])
        num_q = int(cfg["num_attention_heads"])
        num_kv = int(cfg.get("num_key_value_heads", num_q))
        head_dim = int(cfg.get("head_dim", hidden // num_q))
        vocab_size = int(cfg.get("vocab_size", 151_936))

        num_experts = int(
            cfg.get("num_experts")
            or cfg.get("num_local_experts")
            or cfg.get("n_routed_experts")
            or 0
        )
        top_k = int(cfg.get("num_experts_per_tok") or cfg.get("top_k") or (1 if num_experts else 0))
        moe_inter = int(cfg.get("moe_intermediate_size") or cfg.get("intermediate_size") or 0)
        shared_inter = int(cfg.get("shared_expert_intermediate_size") or 0)
        if shared_inter == 0 and cfg.get("n_shared_experts"):
            shared_inter = int(cfg["n_shared_experts"]) * moe_inter
        moe_latent = int(cfg.get("moe_latent_size") or 0)

        moe_layers: int | None = None
        dense_ffn_layers: int | None = None
        hybrid_pattern = cfg.get("hybrid_override_pattern")
        layer_types = cfg.get("layer_types")
        if isinstance(hybrid_pattern, str) and len(hybrid_pattern) == num_layers:
            full_layers = hybrid_pattern.count("*")
            linear_layers = hybrid_pattern.count("M")
            moe_layers = hybrid_pattern.count("E")
            dense_ffn_layers = hybrid_pattern.count("-")
        elif isinstance(layer_types, list) and len(layer_types) == num_layers:
            full_layers = sum(1 for t in layer_types if "full" in str(t))
            linear_layers = num_layers - full_layers
        elif cfg.get("full_attention_interval"):
            interval = int(cfg["full_attention_interval"])
            full_layers = num_layers // interval
            linear_layers = num_layers - full_layers
        else:
            full_layers = num_layers
            linear_layers = 0

        if moe_layers is None and dense_ffn_layers is None and num_experts > 0:
            first_k_dense = int(cfg.get("first_k_dense_replace") or 0)
            if first_k_dense > 0:
                dense_ffn_layers = first_k_dense
                moe_layers = num_layers - first_k_dense

        gate_type = cfg.get("output_gate_type")
        has_q_gate = bool(cfg.get("attn_output_gate", False)) or (
            isinstance(gate_type, str) and gate_type.strip().lower() not in ("", "none", "false")
        )
        if cfg.get("indexer_budget"):
            kv_budget = int(cfg["indexer_budget"])
        elif cfg.get("use_sliding_window", False) and cfg.get("sliding_window"):
            kv_budget = int(cfg["sliding_window"])
        else:
            kv_budget = 0
        idx_q = int(cfg.get("indexer_n_heads") or cfg.get("indexer_num_heads") or 0)
        idx_kv = int(cfg.get("indexer_kv_heads") or (1 if idx_q > 0 else 0))
        idx_hd = int(cfg.get("indexer_head_dim") or 0)
        idx_ratio = int(cfg.get("indexer_compress_ratio") or 1)

        ssm_heads = int(cfg.get("ssm_heads") or 0)
        ssm_head_dim = int(cfg.get("ssm_head_dim") or 0)
        ssm_d_state = int(cfg.get("ssm_d_state") or 0)
        lin_k_heads = int(cfg.get("linear_num_key_heads") or ssm_heads or 0)
        lin_v_heads = int(cfg.get("linear_num_value_heads") or ssm_heads or 0)
        lin_k_dim = int(cfg.get("linear_key_head_dim") or ssm_d_state or 0)
        lin_v_dim = int(cfg.get("linear_value_head_dim") or ssm_head_dim or 0)

        return cls(
            hidden_size=hidden,
            num_layers=num_layers,
            num_q_heads=num_q,
            num_kv_heads=num_kv,
            head_dim=head_dim,
            vocab_size=vocab_size,
            intermediate_size=int(cfg.get("intermediate_size") or 0),
            full_attn_layers=full_layers,
            linear_attn_layers=linear_layers,
            linear_num_k_heads=lin_k_heads,
            linear_num_v_heads=lin_v_heads,
            linear_key_head_dim=lin_k_dim,
            linear_value_head_dim=lin_v_dim,
            linear_conv_kernel=int(cfg.get("linear_conv_kernel_dim", 4)),
            num_experts=num_experts,
            top_k=top_k,
            moe_intermediate_size=moe_inter if num_experts else 0,
            shared_intermediate_size=shared_inter,
            moe_layers=moe_layers,
            dense_ffn_layers=dense_ffn_layers,
            moe_latent_size=moe_latent,
            attn_q_gate=has_q_gate,
            attn_kv_budget=kv_budget,
            indexer_num_heads=idx_q,
            indexer_kv_heads=idx_kv,
            indexer_head_dim=idx_hd,
            indexer_compress_ratio=idx_ratio,
        )


def _shard(value: int, divisor: int, name: str, *, allow_replicate: bool = False) -> int:
    if value % divisor == 0:
        return value // divisor
    if allow_replicate and value < divisor:
        return 1
    raise ValueError(f"{name}={value} is not divisible by parallelism factor {divisor}")


def derive_operator_specs(
    arch: ModelArch,
    device: DeviceSpec,
    quant: QuantPolicy = QuantPolicy(),
    parallel: ParallelSpec = ParallelSpec(),
    efficiency: EfficiencySpec = EfficiencySpec(),
    *,
    routing_skew_bps: int = 0,
    attn_tile_union_factor: int | str | Fraction = 1,
) -> dict[str, tuple[str, dict, dict[str, int | str], str]]:
    """Derive canonical operator specs from architecture, hardware, quantization, and TP/EP splits.

    Mathematical Model:
        Given hidden width ``H = arch.hidden_size``, ``tp = parallel.tp``, ``ep = parallel.ep``,
        sharded counts use exact divisibility (or replicate when head count ``< tp``):
        - ``full_proj`` (``gemm``, when ``full_attn_layers > 0``):
              out_features = (1 + 1_{attn_q_gate}) * q_dim + 2 * kv_dim + q_dim
          with ``q_dim = (H_q // tp) * d_h``, ``kv_dim = H_kv_local * d_h``, ``matrices = 1``.
        - ``gqa_attention``: ``(H_q_local, H_kv_local, d_h)``, ``kv_budget = attn_kv_budget``,
          ``kv_stride = 1``, ``include_pv = True``, ``tile_union_factor = attn_tile_union_factor``,
          independent ``(qk_precision_mult, pv_precision_mult)``.
        - ``attn_indexer`` (``gqa_attention``, when ``indexer_num_heads > 0``):
          unbounded (``kv_budget = 0``), score-only (``include_pv = False``: QK^T and K/Q traffic
          only, omitting non-existent PV and V reads) compressed indexer with
          ``kv_stride = indexer_compress_ratio``.
        - ``linear_proj`` (``gemm``, when ``linear_attn_layers > 0``): approximates Q/K/V/Z/G/Beta/O
          linear projection width as ``2 * H_k_local * d_k + 3 * H_v_local * d_v``, ``matrices = 1``.
        - ``linear_attn``: O(1) recurrent state operator using ``quant.recurrent_state.bits``.
        - ``moe_ffn`` (``grouped_moe``, when ``moe_layers > 0``): ``num_experts // ep`` local
          experts, ``local_top_k = min(top_k, local_experts)``, ``moe_inter // tp``, operating on
          width ``moe_latent_size`` (if ``> 0``) else ``H``; automatically emits
          ``moe_latent_proj`` (``gemm``, ``H -> 2 * moe_latent_size // tp``) when
          ``moe_latent_size > 0`` and splits ``shared_ffn`` (``gemm`` at full width ``H``) when
          ``moe_latent_size > 0`` or ``shared_expert`` quantization/compute_key differs from
          ``moe_ffn``.
        - ``dense_ffn`` (``gemm``, when ``dense_ffn_layers > 0``): ``intermediate_size // tp``
          over ``dense_ffn_layers`` (supports mixed dense + MoE architectures such as
          ``first_k_dense_replace`` as well as interleaved hybrid layer patterns).
        - ``elementwise``: ``bytes_per_token = max(1, ceil(10 * H * b_a / 8))`` B/token/layer
          covering ~2x RMSNorm, RoPE, residual add, and activation epilogues.
        - ``lm_head`` (``gemm``, ``layers=1``, ``token_mode='active_seqs'``): projects ``H -> vocab // tp``.

    Reference(s):
        - InfraRig ``MODEL_LIBRARY.md`` & ``whitebox_operator_research_and_design.md``.
        - Megatron-LM TP/SP sharding; DeepSeek-V3 / Qwen3.5 / Qwen4 hybrid MoE & GDN dimensions.

    Applicability:
        White-box parameter synthesis for dense, sparse-MoE, and hybrid full+linear-attention models
        targeting any ``DeviceSpec`` (GPU, NPU, TPU, or custom accelerators).

    Simplifications & Omissions:
        - Omits token embedding lookup, logit sampling (top-k/top-p), Hyper-Connections (``hc_count``),
          and Multi-Token Prediction (MTP) auxiliary heads unless composed in user workspaces.
        - Assumes homogeneous sharded layers aggregated across ``layers`` (omits per-layer inter-op
          overlap such as TP AllReduce overlapping attention projections unless unrolled by layer).
        - ``linear_proj`` and ``elementwise`` widths are analytical structural templates rather than
          exact per-framework tensor-shape parsers (override via workspace or CSV ``CalibrationStore``).
    """
    tp, ep = parallel.tp, parallel.ep
    h = arch.hidden_size
    tile_union = _norm_tile_union(attn_tile_union_factor)
    specs: dict[str, tuple[str, dict, dict[str, int | str], str]] = {}

    full_layers = arch.full_attn_layers or 0
    if full_layers > 0:
        hq_local = _shard(arch.num_q_heads, tp, "num_q_heads")
        hkv_local = _shard(arch.num_kv_heads, tp, "num_kv_heads", allow_replicate=True)
        q_dim = hq_local * arch.head_dim
        kv_dim = hkv_local * arch.head_dim
        q_factor = 2 if arch.attn_q_gate else 1
        proj_out = q_factor * q_dim + 2 * kv_dim + q_dim

        fp_w = quant.weight_for("full_proj")
        fp_a = quant.activation_for("full_proj")
        fp_key = quant.compute_key_for("full_proj")
        fp_params = dict(
            in_features=h,
            out_features=proj_out,
            layers=full_layers,
            matrices=1,
            weight_bits=fp_w.bits,
            act_bits=fp_a.bits,
            precision_mult=device.precision_mult(fp_key, op_kind="matmul"),
            mfu_bps=efficiency.gemm_mfu_bps,
            mbu_bps=efficiency.gemm_mbu_bps,
            token_mode="all",
            stage="full_attn_proj",
        )
        specs["full_proj"] = (
            "gemm",
            fp_params,
            operator_signature_from_params("gemm", fp_params, compute_keys={"compute_key": fp_key}),
            device.compute_unit_name("matmul"),
        )

        attn_rule = quant.rule_for("gqa_attention")
        attn_act = quant.activation_for("gqa_attention")
        qk_key = attn_rule.qk_compute_key or attn_rule.compute_key or attn_act.compute_key
        pv_key = attn_rule.pv_compute_key or attn_rule.compute_key or attn_act.compute_key
        attn_params = dict(
            num_q_heads=hq_local,
            num_kv_heads=hkv_local,
            head_dim=arch.head_dim,
            layers=full_layers,
            kv_bits=quant.kv_cache.bits,
            act_bits=attn_act.bits,
            qk_precision_mult=device.precision_mult(qk_key, op_kind="attention"),
            pv_precision_mult=device.precision_mult(pv_key, op_kind="attention"),
            kv_budget=arch.attn_kv_budget,
            kv_stride=1,
            include_pv=True,
            tile_union_factor=tile_union,
            mfu_bps=efficiency.attn_mfu_bps,
            mbu_bps=efficiency.attn_mbu_bps,
            stage="gqa_attention",
        )
        specs["gqa_attention"] = (
            "gqa_attention",
            attn_params,
            operator_signature_from_params(
                "gqa_attention",
                attn_params,
                compute_keys={"qk_compute_key": qk_key, "pv_compute_key": pv_key},
            ),
            device.compute_unit_name("attention"),
        )

        if arch.indexer_num_heads > 0 and arch.indexer_head_dim > 0:
            idx_hq = _shard(arch.indexer_num_heads, tp, "indexer_num_heads", allow_replicate=True)
            idx_hkv = _shard(
                arch.indexer_kv_heads or 1, tp, "indexer_kv_heads", allow_replicate=True
            )
            idx_rule = quant.rule_for("attn_indexer")
            idx_act = quant.activation_for("attn_indexer")
            idx_qk = idx_rule.qk_compute_key or idx_rule.compute_key or idx_act.compute_key
            idx_kv_bits = idx_rule.weight.bits if idx_rule.weight is not None else idx_act.bits
            idx_qk_mult = device.precision_mult(idx_qk, op_kind="attention")
            idx_params = dict(
                num_q_heads=idx_hq,
                num_kv_heads=min(idx_hkv, idx_hq),
                head_dim=arch.indexer_head_dim,
                layers=full_layers,
                kv_bits=idx_kv_bits,
                act_bits=idx_act.bits,
                qk_precision_mult=idx_qk_mult,
                pv_precision_mult=idx_qk_mult,
                kv_budget=0,
                kv_stride=arch.indexer_compress_ratio,
                include_pv=False,
                tile_union_factor=1,
                mfu_bps=efficiency.attn_mfu_bps,
                mbu_bps=efficiency.attn_mbu_bps,
                stage="attn_indexer",
            )
            specs["attn_indexer"] = (
                "gqa_attention",
                idx_params,
                operator_signature_from_params(
                    "gqa_attention",
                    idx_params,
                    compute_keys={"qk_compute_key": idx_qk, "pv_compute_key": idx_qk},
                ),
                device.compute_unit_name("attention"),
            )

    if arch.linear_attn_layers > 0:
        hk_local = _shard(arch.linear_num_k_heads, tp, "linear_num_k_heads", allow_replicate=True)
        hv_local = _shard(arch.linear_num_v_heads, tp, "linear_num_v_heads")
        lin_proj_out = (
            2 * hk_local * arch.linear_key_head_dim + 3 * hv_local * arch.linear_value_head_dim
        )

        lp_w = quant.weight_for("linear_proj")
        lp_a = quant.activation_for("linear_proj")
        lp_key = quant.compute_key_for("linear_proj")
        lp_params = dict(
            in_features=h,
            out_features=lin_proj_out,
            layers=arch.linear_attn_layers,
            matrices=1,
            weight_bits=lp_w.bits,
            act_bits=lp_a.bits,
            precision_mult=device.precision_mult(lp_key, op_kind="matmul"),
            mfu_bps=efficiency.gemm_mfu_bps,
            mbu_bps=efficiency.gemm_mbu_bps,
            token_mode="all",
            stage="linear_attn_proj",
        )
        specs["linear_proj"] = (
            "gemm",
            lp_params,
            operator_signature_from_params("gemm", lp_params, compute_keys={"compute_key": lp_key}),
            device.compute_unit_name("matmul"),
        )

        la_act = quant.activation_for("linear_attn")
        la_key = quant.compute_key_for("linear_attn", default_dtype=la_act)
        la_params = dict(
            num_k_heads=hk_local,
            num_v_heads=hv_local,
            key_head_dim=arch.linear_key_head_dim,
            value_head_dim=arch.linear_value_head_dim,
            layers=arch.linear_attn_layers,
            chunk_size=arch.linear_chunk_size,
            state_bits=quant.recurrent_state.bits,
            act_bits=la_act.bits,
            conv_kernel=arch.linear_conv_kernel,
            precision_mult=device.precision_mult(la_key, op_kind="linear_attn"),
            mfu_bps=efficiency.linear_mfu_bps,
            mbu_bps=efficiency.linear_mbu_bps,
            stage="linear_attn",
        )
        specs["linear_attn"] = (
            "linear_attn",
            la_params,
            operator_signature_from_params(
                "linear_attn", la_params, compute_keys={"compute_key": la_key}
            ),
            device.compute_unit_name("linear_attn"),
        )

    moe_layers = arch.moe_layers or 0
    dense_ffn_layers = arch.dense_ffn_layers or 0

    if moe_layers > 0:
        local_experts = _shard(arch.num_experts, ep, "num_experts")
        moe_inter_local = _shard(arch.moe_intermediate_size, tp, "moe_intermediate_size")
        shared_local = (
            _shard(arch.shared_intermediate_size, tp, "shared_intermediate_size")
            if arch.shared_intermediate_size > 0
            else 0
        )
        local_top_k = min(arch.top_k, local_experts)
        moe_w = quant.weight_for("moe_ffn")
        moe_a = quant.activation_for("moe_ffn")
        moe_key = quant.compute_key_for("moe_ffn")

        sh_w = quant.weight_for("shared_expert")
        sh_a = quant.activation_for("shared_expert")
        sh_key = quant.compute_key_for("shared_expert")
        expert_h = arch.moe_latent_size if arch.moe_latent_size > 0 else h
        split_shared = shared_local > 0 and (
            arch.moe_latent_size > 0 or (sh_w, sh_a, sh_key) != (moe_w, moe_a, moe_key)
        )

        moe_params = dict(
            hidden_size=expert_h,
            moe_intermediate_size=moe_inter_local,
            num_experts=local_experts,
            top_k=local_top_k,
            shared_intermediate_size=0 if split_shared else shared_local,
            matrices_per_expert=arch.mlp_matrices,
            layers=moe_layers,
            weight_bits=moe_w.bits,
            act_bits=moe_a.bits,
            routing_skew_bps=routing_skew_bps,
            precision_mult=device.precision_mult(moe_key, op_kind="moe"),
            mfu_bps=efficiency.moe_mfu_bps,
            mbu_bps=efficiency.moe_mbu_bps,
            stage="grouped_moe",
        )
        specs["moe_ffn"] = (
            "grouped_moe",
            moe_params,
            operator_signature_from_params(
                "grouped_moe", moe_params, compute_keys={"compute_key": moe_key}
            ),
            device.compute_unit_name("moe"),
        )

        if arch.moe_latent_size > 0:
            lp_w = quant.weight_for("moe_latent_proj")
            lp_a = quant.activation_for("moe_latent_proj")
            lp_key = quant.compute_key_for("moe_latent_proj")
            latent_out = _shard(
                2 * arch.moe_latent_size, tp, "moe_latent_size", allow_replicate=True
            )
            lat_params = dict(
                in_features=h,
                out_features=latent_out,
                layers=moe_layers,
                matrices=1,
                weight_bits=lp_w.bits,
                act_bits=lp_a.bits,
                precision_mult=device.precision_mult(lp_key, op_kind="matmul"),
                mfu_bps=efficiency.gemm_mfu_bps,
                mbu_bps=efficiency.gemm_mbu_bps,
                token_mode="all",
                stage="moe_latent_proj",
            )
            specs["moe_latent_proj"] = (
                "gemm",
                lat_params,
                operator_signature_from_params(
                    "gemm", lat_params, compute_keys={"compute_key": lp_key}
                ),
                device.compute_unit_name("matmul"),
            )

        if split_shared:
            sh_params = dict(
                in_features=h,
                out_features=shared_local,
                layers=moe_layers,
                matrices=arch.mlp_matrices,
                weight_bits=sh_w.bits,
                act_bits=sh_a.bits,
                precision_mult=device.precision_mult(sh_key, op_kind="matmul"),
                mfu_bps=efficiency.gemm_mfu_bps,
                mbu_bps=efficiency.gemm_mbu_bps,
                token_mode="all",
                stage="shared_ffn",
            )
            specs["shared_ffn"] = (
                "gemm",
                sh_params,
                operator_signature_from_params(
                    "gemm", sh_params, compute_keys={"compute_key": sh_key}
                ),
                device.compute_unit_name("matmul"),
            )

    if dense_ffn_layers > 0:
        inter_local = _shard(arch.intermediate_size, tp, "intermediate_size")
        ffn_w = quant.weight_for("dense_ffn")
        ffn_a = quant.activation_for("dense_ffn")
        ffn_key = quant.compute_key_for("dense_ffn")
        ffn_params = dict(
            in_features=h,
            out_features=inter_local,
            layers=dense_ffn_layers,
            matrices=arch.mlp_matrices,
            weight_bits=ffn_w.bits,
            act_bits=ffn_a.bits,
            precision_mult=device.precision_mult(ffn_key, op_kind="matmul"),
            mfu_bps=efficiency.gemm_mfu_bps,
            mbu_bps=efficiency.gemm_mbu_bps,
            token_mode="all",
            stage="dense_ffn",
        )
        specs["dense_ffn"] = (
            "gemm",
            ffn_params,
            operator_signature_from_params(
                "gemm", ffn_params, compute_keys={"compute_key": ffn_key}
            ),
            device.compute_unit_name("matmul"),
        )

    elem_act = quant.activation_for("elementwise")
    elem_bytes_per_token = max(1, _ceil_int(10 * h * elem_act.bytes_per_element))
    elem_params = dict(
        bytes_per_token=elem_bytes_per_token,
        layers=arch.num_layers,
        mbu_bps=efficiency.elem_mbu_bps,
        stage="elementwise",
    )
    specs["elementwise"] = (
        "elementwise",
        elem_params,
        operator_signature_from_params("elementwise", elem_params, compute_keys={}),
        device.compute_unit_name("elementwise"),
    )

    vocab_local = _shard(arch.vocab_size, tp, "vocab_size")
    lm_w = quant.weight_for("lm_head")
    lm_a = quant.activation_for("lm_head")
    lm_key = quant.compute_key_for("lm_head")
    lm_params = dict(
        in_features=h,
        out_features=vocab_local,
        layers=1,
        matrices=1,
        weight_bits=lm_w.bits,
        act_bits=lm_a.bits,
        precision_mult=device.precision_mult(lm_key, op_kind="matmul"),
        mfu_bps=efficiency.lm_head_mfu_bps,
        mbu_bps=efficiency.lm_head_mbu_bps,
        token_mode="active_seqs",
        stage="lm_head",
    )
    specs["lm_head"] = (
        "gemm",
        lm_params,
        operator_signature_from_params("gemm", lm_params, compute_keys={"compute_key": lm_key}),
        device.compute_unit_name("matmul"),
    )
    return specs


def derive_layer_params(
    arch: ModelArch,
    device: DeviceSpec,
    quant: QuantPolicy = QuantPolicy(),
    parallel: ParallelSpec = ParallelSpec(),
    efficiency: EfficiencySpec = EfficiencySpec(),
    *,
    graph_max_tokens: int = 0,
    graph_max_seqs: int = 0,
    graph_prefill: bool = False,
    routing_skew_bps: int = 0,
    attn_tile_union_factor: int | str | Fraction = 1,
    fixed_host_ns: int = 0,
    prefill_fixed_host_ns: int = 0,
    decode_fixed_host_ns: int = 0,
    ideal_launch: bool = False,
    kernels_per_layer: int = 6,
    calibration: CalibrationStore | Path | str | None = None,
    hardware_id: str | None = None,
    backend: str = "default",
) -> dict[str, dict]:
    """Derive full device operator parameters, CSV calibration overlays, and memory footprint summary.

    Mathematical Model:
        Extends ``derive_operator_specs()`` with optional per-operator CSV microbenchmark injection
        (matching strict single-layer canonical signatures against ``(hardware_id, backend)`` while
        unmatched operators keep Roofline fallbacks), device-specific launch estimation:

            kernels_per_step = num_layers * kernels_per_layer + 2

        and per-rank exact device memory footprint accounting:
        - ``kv_bytes_per_token``: ``ceil(L_full * 2 * H_kv_local * d_h * kv_cache.bytes_per_element)``
        - ``indexer_kv_bytes_per_token``: ``ceil(L_full * H_idx_kv * d_idx * idx_kv_dtype.bytes_per_element / sigma)``
          when a compressed/score-only indexer is present (else ``0``), using
          ``quant.rule_for('attn_indexer').weight`` if set else ``quant.activation_for('attn_indexer')``
          (matching ``derive_operator_specs()`` ``kv_bits`` exactly).
        - ``linear_state_bytes_per_seq``: ``ceil(L_lin * H_v_local * d_k * d_v * rec_state.bytes_per_element)``
        - ``total_weight_bytes``: sum of full/linear projections, all local experts (+ shared),
          or dense FFN, plus local ``lm_head`` weights.
        - ``active_weight_bytes_t1``: single-token active weights charging ``min(top_k, local_experts)``
          routed experts per MoE layer.
        - ``memory_headroom_bytes``: ``max(0, device.memory_capacity_bytes() - total_weight_bytes)``.
        - ``hidden_size``: ``arch.hidden_size``.
        - ``peak_ffn_width``: ``max(hidden_size, intermediate_size, moe_intermediate_size, shared_intermediate_size)``.
        - ``act_bytes_per_elem``: exact integer or ``'p/q'`` rational string for ``quant.activation.bytes_per_element``.

    Reference(s):
        InfraRig ``arch.py`` & ``calibration.py`` workflow; LLM memory sizing from ``Config.json``.

    Applicability:
        Single-rank per-device parameter synthesis for serving batchers, KV page sizing,
        hybrid state pools, and calibrated/uncalibrated forward pipelines.

    Simplifications & Omissions:
        - Excludes token embedding table weights (often offloaded or replicated across vocabulary ranks),
          runtime activation scratchpads, CUDA Graph buffer pools, and PyTorch caching allocator
          fragmentation from ``total_weight_bytes`` and ``memory_headroom_bytes``.
        - Uses static empirical heuristic ``kernels_per_layer`` (default ``6``) unless overridden.
    """
    tp, ep = parallel.tp, parallel.ep
    h = arch.hidden_size

    specs = derive_operator_specs(
        arch,
        device,
        quant,
        parallel,
        efficiency,
        routing_skew_bps=routing_skew_bps,
        attn_tile_union_factor=attn_tile_union_factor,
    )
    out: dict[str, dict] = {}
    routing: dict[str, str] = {}
    for role, (_op_kind, op_params, _sig, unit_name) in specs.items():
        out[role] = dict(op_params)
        routing[role] = unit_name

    store: CalibrationStore | None = None
    if calibration is not None:
        if not isinstance(hardware_id, str) or not hardware_id.strip():
            raise ValueError("hardware_id is required when calibration is provided")
        store = (
            CalibrationStore.open(calibration)
            if isinstance(calibration, (str, Path))
            else calibration
        )
        mem_bw = device.memory_tier().bandwidth
        calibrated_diag: dict[str, dict] = {}
        fallback_ops: list[str] = []
        for role, (op_kind, _op_params, sig, unit_name) in specs.items():
            pts = store.lookup(
                hardware_id=hardware_id, backend=backend, op_kind=op_kind, signature=sig
            )
            if pts:
                out[role]["calib_points"] = pts
                out[role]["calib_ref_memory_rate"] = mem_bw
                ref_c = 0
                if op_kind != "elementwise":
                    ref_c = device.compute_specs[unit_name].base_rate
                    out[role]["calib_ref_compute_rate"] = ref_c
                calibrated_diag[role] = evaluate_calibration_diagnostics(
                    op_kind, out[role], pts, ref_c, mem_bw
                )
            else:
                fallback_ops.append(role)
        out["calibration_report"] = {
            "hardware_id": hardware_id.strip().lower(),
            "backend": backend.strip().lower(),
            "calibrated": calibrated_diag,
            "fallback_to_roofline": fallback_ops,
            "loaded_files": [str(p) for p in store.loaded_files],
        }

    total_weight_bytes = Fraction(0)
    active_weight_t1 = Fraction(0)
    kv_bytes_per_token = Fraction(0)
    indexer_kv_bytes_per_token = Fraction(0)
    linear_state_bytes_per_seq = Fraction(0)

    full_layers = arch.full_attn_layers or 0
    if full_layers > 0:
        hkv_local = _shard(arch.num_kv_heads, tp, "num_kv_heads", allow_replicate=True)
        fp_w = quant.weight_for("full_proj")
        full_proj_w = full_layers * h * out["full_proj"]["out_features"] * fp_w.bytes_per_element
        total_weight_bytes += full_proj_w
        active_weight_t1 += full_proj_w
        kv_bytes_per_token += (
            full_layers * 2 * hkv_local * arch.head_dim * quant.kv_cache.bytes_per_element
        )
        if arch.indexer_num_heads > 0 and arch.indexer_head_dim > 0:
            idx_hq = _shard(arch.indexer_num_heads, tp, "indexer_num_heads", allow_replicate=True)
            idx_hkv = _shard(
                arch.indexer_kv_heads or 1, tp, "indexer_kv_heads", allow_replicate=True
            )
            idx_hkv_eff = min(idx_hkv, idx_hq)
            idx_w = quant.weight_for("attn_indexer")
            idx_proj_w = (
                full_layers
                * h
                * (idx_hq + idx_hkv_eff)
                * arch.indexer_head_dim
                * idx_w.bytes_per_element
            )
            total_weight_bytes += idx_proj_w
            active_weight_t1 += idx_proj_w
            idx_rule = quant.rule_for("attn_indexer")
            idx_kv_dtype = (
                idx_rule.weight
                if idx_rule.weight is not None
                else quant.activation_for("attn_indexer")
            )
            indexer_kv_bytes_per_token += (
                Fraction(full_layers * idx_hkv_eff * arch.indexer_head_dim)
                * idx_kv_dtype.bytes_per_element
                / arch.indexer_compress_ratio
            )

    if arch.linear_attn_layers > 0:
        hv_local = _shard(arch.linear_num_v_heads, tp, "linear_num_v_heads")
        lp_w = quant.weight_for("linear_proj")
        lin_proj_w = (
            arch.linear_attn_layers
            * h
            * out["linear_proj"]["out_features"]
            * lp_w.bytes_per_element
        )
        total_weight_bytes += lin_proj_w
        active_weight_t1 += lin_proj_w
        linear_state_bytes_per_seq += (
            arch.linear_attn_layers
            * hv_local
            * arch.linear_key_head_dim
            * arch.linear_value_head_dim
            * quant.recurrent_state.bytes_per_element
        )

    moe_layers = arch.moe_layers or 0
    dense_ffn_layers = arch.dense_ffn_layers or 0

    if moe_layers > 0:
        local_experts = _shard(arch.num_experts, ep, "num_experts")
        moe_inter_local = _shard(arch.moe_intermediate_size, tp, "moe_intermediate_size")
        shared_local = (
            _shard(arch.shared_intermediate_size, tp, "shared_intermediate_size")
            if arch.shared_intermediate_size > 0
            else 0
        )
        local_top_k = min(arch.top_k, local_experts)
        moe_w = quant.weight_for("moe_ffn")
        sh_w = quant.weight_for("shared_expert")
        expert_h = arch.moe_latent_size if arch.moe_latent_size > 0 else h
        moe_scale = moe_layers * arch.mlp_matrices * expert_h
        shared_scale = moe_layers * arch.mlp_matrices * h
        total_weight_bytes += moe_scale * local_experts * moe_inter_local * moe_w.bytes_per_element
        active_weight_t1 += moe_scale * local_top_k * moe_inter_local * moe_w.bytes_per_element
        if "moe_latent_proj" in out:
            lat_w = quant.weight_for("moe_latent_proj")
            lat_bytes = (
                moe_layers * h * out["moe_latent_proj"]["out_features"] * lat_w.bytes_per_element
            )
            total_weight_bytes += lat_bytes
            active_weight_t1 += lat_bytes
        if "shared_ffn" in out:
            sh_bytes = shared_scale * shared_local * sh_w.bytes_per_element
            total_weight_bytes += sh_bytes
            active_weight_t1 += sh_bytes
        elif shared_local > 0:
            sh_bytes = shared_scale * shared_local * moe_w.bytes_per_element
            total_weight_bytes += sh_bytes
            active_weight_t1 += sh_bytes

    if dense_ffn_layers > 0:
        inter_local = _shard(arch.intermediate_size, tp, "intermediate_size")
        ffn_w = quant.weight_for("dense_ffn")
        dense_w = dense_ffn_layers * arch.mlp_matrices * h * inter_local * ffn_w.bytes_per_element
        total_weight_bytes += dense_w
        active_weight_t1 += dense_w

    vocab_local = _shard(arch.vocab_size, tp, "vocab_size")
    lm_w = quant.weight_for("lm_head")
    lm_bytes = h * vocab_local * lm_w.bytes_per_element
    total_weight_bytes += lm_bytes
    active_weight_t1 += lm_bytes

    out["launch"] = dict(
        kernels_per_step=arch.num_layers * kernels_per_layer + 2,
        eager_per_kernel_ns=0 if ideal_launch else device.dispatch.eager_launch_ns,
        graph_replay_ns=0 if ideal_launch else device.dispatch.graph_launch_ns,
        graph_max_tokens=graph_max_tokens,
        graph_max_seqs=graph_max_seqs,
        graph_prefill=graph_prefill,
        fixed_host_ns=0 if ideal_launch else fixed_host_ns,
        prefill_fixed_host_ns=0 if ideal_launch else prefill_fixed_host_ns,
        decode_fixed_host_ns=0 if ideal_launch else decode_fixed_host_ns,
        stage="launch",
    )

    total_w_int = _ceil_int(total_weight_bytes)
    cap = device.memory_capacity_bytes()
    headroom = None if cap is None else max(0, cap - total_w_int)
    out["routing"] = routing
    has_indexer = full_layers > 0 and arch.indexer_num_heads > 0 and arch.indexer_head_dim > 0
    act_bpe = quant.activation.bytes_per_element
    peak_ffn_width = max(
        h,
        arch.intermediate_size,
        arch.moe_intermediate_size,
        arch.shared_intermediate_size,
    )
    out["summary"] = dict(
        arch_family=device.arch_family,
        hidden_size=h,
        peak_ffn_width=peak_ffn_width,
        act_bytes_per_elem=(
            act_bpe.numerator
            if act_bpe.denominator == 1
            else f"{act_bpe.numerator}/{act_bpe.denominator}"
        ),
        kv_bytes_per_token=max(1, _ceil_int(kv_bytes_per_token)) if full_layers > 0 else 0,
        indexer_kv_bytes_per_token=(
            max(1, _ceil_int(indexer_kv_bytes_per_token)) if has_indexer else 0
        ),
        linear_state_bytes_per_seq=_ceil_int(linear_state_bytes_per_seq),
        total_weight_bytes=total_w_int,
        active_weight_bytes_t1=_ceil_int(active_weight_t1),
        memory_headroom_bytes=headroom,
    )
    return out


def _nonneg_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return value


def _pos_int(value: Any, name: str) -> int:
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _nonneg_bps_range(value: Any, name: str) -> int:
    if type(value) is not int or not (0 <= value <= 10_000):
        raise ValueError(f"{name} must be an integer in 0..10000, got {value!r}")
    return value


def _bps_range(value: Any, name: str) -> int:
    if type(value) is not int or not (1 <= value <= 10_000):
        raise ValueError(f"{name} must be an integer in 1..10000, got {value!r}")
    return value


def _pos_rational_ge_one(value: int | str | Fraction, name: str) -> Fraction:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a rational >= 1, not bool")
    if isinstance(value, Fraction):
        frac = value
    elif type(value) is int:
        frac = Fraction(value)
    elif isinstance(value, str) and value.strip():
        frac = Fraction(value.strip())
    else:
        raise ValueError(f"invalid {name} {value!r}")
    if frac < 1:
        raise ValueError(f"{name} must be >= 1, got {value!r}")
    return frac


def _nonneg_rational(value: int | str | Fraction, name: str) -> Fraction:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a nonnegative rational, not bool")
    if isinstance(value, Fraction):
        frac = value
    elif type(value) is int:
        frac = Fraction(value)
    elif isinstance(value, str) and value.strip():
        frac = Fraction(value.strip())
    else:
        raise ValueError(f"invalid {name} {value!r}")
    if frac < 0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return frac


@dataclass(frozen=True)
class GraphCaptureMemorySpec:
    """First-principles memory sizing specification for captured execution graph pools.

    Mathematical Model:
        Models static memory reserved when capturing ``num_buckets`` discrete batch/token graph
        shapes up to ``max_capture_tokens`` tokens:

            shared_pool_bytes    = ceil(max_capture_tokens * peak_ffn_width * act_bpe * activation_buffer_factor)
            bucket_buffers_bytes = num_buckets * (
                per_bucket_fixed_bytes
                + ceil(max_capture_tokens * hidden_size * act_bpe * per_bucket_replay_factor)
            )
            total_bytes          = shared_pool_bytes + bucket_buffers_bytes

        where ``activation_buffer_factor >= 1`` accounts for shared static I/O, residual, and FFN
        workspace buffers, and ``per_bucket_replay_factor >= 0`` accounts for non-aliased per-bucket
        replay input/output/index tensors.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting; static graph-capture
        memory pooling across accelerators (GPU, NPU, TPU).

    Applicability:
        Pre-run device memory budgeting when serving with static captured execution graphs across
        multiple discrete batch/token buckets.

    Simplifications & Omissions:
        - Uses a single peak width ``peak_ffn_width`` (unsharded architectural maximum across
          hidden and FFN widths) rather than simulating per-framework allocator lifetime aliasing
          across individual graph nodes.
        - Omits driver-internal executable code caches unless folded into ``per_bucket_fixed_bytes``.
    """

    num_buckets: int
    max_capture_tokens: int
    per_bucket_fixed_bytes: int = 0
    activation_buffer_factor: int | str | Fraction = 4
    per_bucket_replay_factor: int | str | Fraction = "1/4"

    def __post_init__(self) -> None:
        _nonneg_int(self.num_buckets, "num_buckets")
        _nonneg_int(self.max_capture_tokens, "max_capture_tokens")
        _nonneg_int(self.per_bucket_fixed_bytes, "per_bucket_fixed_bytes")
        _pos_rational_ge_one(self.activation_buffer_factor, "activation_buffer_factor")
        _nonneg_rational(self.per_bucket_replay_factor, "per_bucket_replay_factor")


def estimate_graph_capture_bytes(
    spec: GraphCaptureMemorySpec, summary: Mapping[str, Any]
) -> dict[str, Any]:
    """Compute exact device memory bytes reserved by captured execution graph buckets.

    Mathematical Model:
        Reads ``hidden_size`` (default ``0``), ``peak_ffn_width`` (default ``hidden_size``), and
        ``act_bytes_per_elem`` (default ``2``) from ``summary``, then evaluates:

            shared_pool_bytes    = ceil(max_capture_tokens * peak_ffn_width * act_bpe * activation_buffer_factor)
            bucket_buffers_bytes = num_buckets * (
                per_bucket_fixed_bytes
                + ceil(max_capture_tokens * hidden_size * act_bpe * per_bucket_replay_factor)
            )
            total_bytes          = shared_pool_bytes + bucket_buffers_bytes

        using exact ``fractions.Fraction`` arithmetic before ceiling to integer bytes.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting; static graph-capture
        pool sizing across ``DeviceSpec`` targets.

    Applicability:
        Standalone estimation from ``derive_layer_params()['summary']`` (or minimal summary dicts)
        and integration via ``estimate_memory_budget(..., graph_capture=spec)``.

    Simplifications & Omissions:
        - Assumes minimal summary dicts lacking ``hidden_size`` contribute only
          ``num_buckets * per_bucket_fixed_bytes``, and defaults missing ``act_bytes_per_elem`` to
          ``2`` bytes/elem.
        - Does not model temporary peak capture-time spikes outside the steady-state retained pool.
    """
    hidden_size = _nonneg_int(summary.get("hidden_size", 0), "summary.hidden_size")
    peak_ffn_width = _nonneg_int(
        summary.get("peak_ffn_width", hidden_size), "summary.peak_ffn_width"
    )
    act_bpe = _nonneg_rational(summary.get("act_bytes_per_elem", 2), "summary.act_bytes_per_elem")
    act_factor = _pos_rational_ge_one(spec.activation_buffer_factor, "activation_buffer_factor")
    replay_factor = _nonneg_rational(spec.per_bucket_replay_factor, "per_bucket_replay_factor")

    shared_pool_bytes = _ceil_int(
        Fraction(spec.max_capture_tokens * peak_ffn_width) * act_bpe * act_factor
    )
    per_bucket_replay_bytes = _ceil_int(
        Fraction(spec.max_capture_tokens * hidden_size) * act_bpe * replay_factor
    )
    bucket_buffers_bytes = spec.num_buckets * (
        spec.per_bucket_fixed_bytes + per_bucket_replay_bytes
    )
    total_bytes = shared_pool_bytes + bucket_buffers_bytes

    return {
        "num_buckets": spec.num_buckets,
        "max_capture_tokens": spec.max_capture_tokens,
        "shared_pool_bytes": shared_pool_bytes,
        "bucket_buffers_bytes": bucket_buffers_bytes,
        "total_bytes": total_bytes,
    }


@dataclass(frozen=True)
class DraftMemorySpec:
    """Per-device memory sizing specification for a draft or auxiliary model.

    Mathematical Model:
        Captures static weights, KV cache ring/pool, optional recurrent state pool (with
        checkpoint/rollback multiplier ``m_rec >= 1``), and CUDA/runtime workspace and graph
        reserves for a colocated draft or auxiliary model on the same device:

            B_w    = weight_bytes                        if weight_bytes is not None
                     else derive_layer_params(arch, device, quant, parallel)["summary"]["total_weight_bytes"]
            B_kv   = kv_total_tokens * kv_bytes_per_token(arch, quant, parallel)
            B_rec  = ceil(recurrent_state_slots * linear_state_bytes_per_seq(arch, quant, parallel) * m_rec)
            B_ws   = workspace_and_graph_bytes
            B_tot  = B_w + B_kv + B_rec + B_ws

        When ``arch is None``, geometry-derived per-token KV and per-sequence recurrent terms
        default to ``0`` and ``weight_bytes`` must be supplied explicitly.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting; speculative decoding
        colocated draft serving footprint decomposition (e.g., DFlash2 draft KV ring + workspace).

    Applicability:
        Pre-run VRAM capacity planning for speculative decoding draft models, EAGLE/DFlash
        auxiliary heads, or reward/verifier models colocated alongside a target LLM.

    Simplifications & Omissions:
        - Assumes explicit caller-provided ``workspace_and_graph_bytes`` rather than modeling
          framework allocator fragmentation, CUDA context overhead, or kernel scratchpad sizing.
        - Does not automatically subtract tied/shared embeddings or ``lm_head`` weights unless
          the caller supplies an explicit ``weight_bytes`` override.
    """

    arch: ModelArch | None = None
    quant: QuantPolicy = field(default_factory=QuantPolicy)
    parallel: ParallelSpec = field(default_factory=ParallelSpec)
    weight_bytes: int | None = None
    kv_total_tokens: int = 0
    recurrent_state_slots: int = 0
    recurrent_state_multiplier: int | str | Fraction = 1
    workspace_and_graph_bytes: int = 0

    def __post_init__(self) -> None:
        if self.arch is None and self.weight_bytes is None:
            raise ValueError("DraftMemorySpec requires at least one of arch or weight_bytes")
        if self.weight_bytes is not None:
            _nonneg_int(self.weight_bytes, "weight_bytes")
        _nonneg_int(self.kv_total_tokens, "kv_total_tokens")
        _nonneg_int(self.recurrent_state_slots, "recurrent_state_slots")
        _pos_rational_ge_one(self.recurrent_state_multiplier, "recurrent_state_multiplier")
        _nonneg_int(self.workspace_and_graph_bytes, "workspace_and_graph_bytes")


def estimate_draft_memory_bytes(spec: DraftMemorySpec, device: DeviceSpec) -> dict[str, Any]:
    """Compute an exact per-device memory breakdown for a colocated draft or auxiliary model.

    Mathematical Model:
        Evaluates the additive draft-model footprint in exact integer bytes:

            weight_bytes              = spec.weight_bytes (if given) else derived total_weight_bytes
            kv_pool_bytes             = spec.kv_total_tokens * kv_bytes_per_token
            recurrent_pool_bytes      = ceil(spec.recurrent_state_slots * linear_state_bytes_per_seq * m_rec)
            workspace_and_graph_bytes = spec.workspace_and_graph_bytes
            total_bytes               = weight_bytes + kv_pool_bytes + recurrent_pool_bytes + workspace_and_graph_bytes

        Emits an explicit warning when ``weight_bytes > 0`` and both ``kv_pool_bytes == 0`` and
        ``workspace_and_graph_bytes == 0`` to flag weight-only underestimation risk. Also warns
        if ``arch is None`` while nonzero ``kv_total_tokens`` or ``recurrent_state_slots`` are
        supplied, because per-token/per-sequence bytes cannot be derived without geometry.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting; speculative decoding
        colocated draft VRAM observations (weight-only lower bound vs KV ring + workspace).

    Applicability:
        Standalone sizing of speculative draft or auxiliary models, or composition into
        ``estimate_memory_budget(..., draft_memory=spec)`` across any ``DeviceSpec`` target.

    Simplifications & Omissions:
        - Uses ``derive_layer_params(spec.arch, device, spec.quant, spec.parallel)`` for KV,
          recurrent-state, and non-overridden weight totals; omits dynamic allocator
          fragmentation, CUDA graph capture peak spikes, and framework-specific ring padding.
        - Does not infer hidden runtime workspaces when ``workspace_and_graph_bytes`` is zero.
    """
    derived_weight_bytes = 0
    kv_bpt = 0
    lin_bps = 0
    if spec.arch is not None:
        summary = derive_layer_params(spec.arch, device, spec.quant, spec.parallel)["summary"]
        derived_weight_bytes = _nonneg_int(
            summary["total_weight_bytes"], "summary.total_weight_bytes"
        )
        kv_bpt = _nonneg_int(summary.get("kv_bytes_per_token", 0), "summary.kv_bytes_per_token")
        lin_bps = _nonneg_int(
            summary.get("linear_state_bytes_per_seq", 0), "summary.linear_state_bytes_per_seq"
        )

    weight_bytes = spec.weight_bytes if spec.weight_bytes is not None else derived_weight_bytes
    rec_mult = _pos_rational_ge_one(spec.recurrent_state_multiplier, "recurrent_state_multiplier")
    kv_pool_bytes = spec.kv_total_tokens * kv_bpt
    recurrent_pool_bytes = _ceil_int(Fraction(spec.recurrent_state_slots * lin_bps) * rec_mult)
    workspace_and_graph_bytes = spec.workspace_and_graph_bytes
    total_bytes = weight_bytes + kv_pool_bytes + recurrent_pool_bytes + workspace_and_graph_bytes

    warnings: list[str] = []
    if spec.arch is None and (spec.kv_total_tokens > 0 or spec.recurrent_state_slots > 0):
        warnings.append(
            "draft model kv_total_tokens/recurrent_state_slots require arch geometry; "
            "derived KV and recurrent pools defaulted to 0 bytes"
        )
    if weight_bytes > 0 and kv_pool_bytes == 0 and workspace_and_graph_bytes == 0:
        warnings.append(
            "draft model accounts for weights only; omitting draft KV ring and CUDA/runtime "
            "workspace can severely underestimate VRAM footprint"
        )

    return {
        "weight_bytes": weight_bytes,
        "kv_pool_bytes": kv_pool_bytes,
        "recurrent_pool_bytes": recurrent_pool_bytes,
        "workspace_and_graph_bytes": workspace_and_graph_bytes,
        "total_bytes": total_bytes,
        "warnings": warnings,
    }


@dataclass(frozen=True)
class RecurrentStateMemorySpec:
    """First-principles sizing and concurrency cap spec for hybrid recurrent state pools.

    Mathematical Model:
        Models a fixed-slot recurrent state pool shared across concurrent requests (e.g.
        linear-attention or SSM hidden states) and optional speculative-decoding intermediate
        rollback buffers:

            slot_limited_concurrency       = floor(total_slots / slots_per_request)
            effective_max_running_requests = min(max_running_requests, slot_limited_concurrency)
                                             if max_running_requests is not None
                                             else slot_limited_concurrency
            capped_by_recurrent_state      = (
                max_running_requests is not None
                and slot_limited_concurrency < max_running_requests
            )
            base_pool_bytes = ceil(
                total_slots * linear_state_bytes_per_seq * extra_pool_multiplier
            )
            resolved_spec_slots = (
                spec_state_slots
                if spec_state_slots is not None
                else (effective_max_running_requests + 1 if effective_max_running_requests > 0 else 0)
            )
            intermediate_pool_bytes = (
                ceil(
                    resolved_spec_slots
                    * spec_draft_tokens
                    * linear_state_bytes_per_seq
                    * intermediate_state_factor
                )
                if (spec_draft_tokens > 0 and store_intermediate_states and resolved_spec_slots > 0)
                else 0
            )
            total_recurrent_bytes = base_pool_bytes + intermediate_pool_bytes

        where ``slots_per_request >= 1``, ``extra_pool_multiplier >= 1``, and
        ``intermediate_state_factor >= 0`` are exact rationals.

    Reference(s):
        Hybrid attention + recurrent state-pool concurrency capping and speculative
        intermediate rollback-buffer sizing (e.g., SGLang ``kv_cache_configurator.py`` and
        ``memory_pool.py``).

    Applicability:
        Pre-run concurrency auditing and VRAM capacity planning for hybrid linear+full
        attention models with or without speculative decoding and prefix checkpointing.

    Simplifications & Omissions:
        - Assumes every active request holds a uniform integer count ``slots_per_request``
          rather than simulating dynamic checkpoint creation/eviction across prefix trees.
        - Omits auxiliary index/mapping table bytes (typically negligible relative to state
          tensors) unless folded into ``extra_pool_multiplier`` or ``RuntimeMemorySpec``.
    """

    total_slots: int
    slots_per_request: int = 1
    max_running_requests: int | None = None
    spec_draft_tokens: int = 0
    spec_state_slots: int | None = None
    intermediate_state_factor: int | str | Fraction = 1
    store_intermediate_states: bool = True
    extra_pool_multiplier: int | str | Fraction = 1

    def __post_init__(self) -> None:
        _nonneg_int(self.total_slots, "total_slots")
        _pos_int(self.slots_per_request, "slots_per_request")
        if self.max_running_requests is not None:
            _pos_int(self.max_running_requests, "max_running_requests")
        _nonneg_int(self.spec_draft_tokens, "spec_draft_tokens")
        if self.spec_state_slots is not None:
            _nonneg_int(self.spec_state_slots, "spec_state_slots")
        _nonneg_rational(self.intermediate_state_factor, "intermediate_state_factor")
        if type(self.store_intermediate_states) is not bool:
            raise ValueError(
                f"store_intermediate_states must be a bool, got {self.store_intermediate_states!r}"
            )
        _pos_rational_ge_one(self.extra_pool_multiplier, "extra_pool_multiplier")


def estimate_recurrent_state_bytes(
    spec: RecurrentStateMemorySpec, summary: Mapping[str, Any]
) -> dict[str, Any]:
    """Compute effective concurrency and exact recurrent-state memory bytes.

    Mathematical Model:
        Reads ``linear_state_bytes_per_seq`` (default ``0``) from ``summary`` and evaluates
        ``RecurrentStateMemorySpec`` in exact ``fractions.Fraction`` arithmetic before
        ceiling to integer bytes:

            slot_limited_concurrency       = total_slots // slots_per_request
            effective_max_running_requests = min(max_running_requests, slot_limited_concurrency)
                                             (if max_running_requests is given, else slot_limited_concurrency)
            base_pool_bytes                = ceil(total_slots * linear_state_bytes_per_seq * extra_pool_multiplier)
            intermediate_pool_bytes        = ceil(resolved_spec_slots * spec_draft_tokens
                                                  * linear_state_bytes_per_seq * intermediate_state_factor)
                                             (when spec_draft_tokens > 0, store_intermediate_states is True,
                                              and resolved_spec_slots > 0; else 0)
            total_recurrent_bytes          = base_pool_bytes + intermediate_pool_bytes

        Emits a warning string when ``capped_by_recurrent_state`` is ``True``.

    Reference(s):
        Hybrid recurrent state-pool concurrency capping and speculative rollback-buffer
        sizing (see ``RecurrentStateMemorySpec``).

    Applicability:
        Standalone concurrency/VRAM analysis from ``derive_layer_params()['summary']`` and
        integration via ``estimate_memory_budget(..., recurrent_state_spec=spec)``.

    Simplifications & Omissions:
        - Assumes ``linear_state_bytes_per_seq`` represents one full recurrent state slot
          across all local linear-attention layers; omits per-layer heterogeneous state widths
          if absent from ``summary``.
        - Does not model replay-based commit compute overhead when
          ``store_intermediate_states=False``.
    """
    lin_bps = _nonneg_int(
        summary.get("linear_state_bytes_per_seq", 0), "summary.linear_state_bytes_per_seq"
    )
    extra_mult = _pos_rational_ge_one(spec.extra_pool_multiplier, "extra_pool_multiplier")
    inter_factor = _nonneg_rational(spec.intermediate_state_factor, "intermediate_state_factor")

    slot_limited_concurrency = spec.total_slots // spec.slots_per_request
    if spec.max_running_requests is not None:
        effective_max_running_requests = min(spec.max_running_requests, slot_limited_concurrency)
        capped_by_recurrent_state = slot_limited_concurrency < spec.max_running_requests
    else:
        effective_max_running_requests = slot_limited_concurrency
        capped_by_recurrent_state = False

    base_pool_bytes = _ceil_int(Fraction(spec.total_slots * lin_bps) * extra_mult)
    if spec.spec_state_slots is not None:
        resolved_spec_slots = spec.spec_state_slots
    else:
        resolved_spec_slots = (
            effective_max_running_requests + 1 if effective_max_running_requests > 0 else 0
        )

    if spec.spec_draft_tokens > 0 and spec.store_intermediate_states and resolved_spec_slots > 0:
        intermediate_pool_bytes = _ceil_int(
            Fraction(resolved_spec_slots * spec.spec_draft_tokens * lin_bps) * inter_factor
        )
    else:
        intermediate_pool_bytes = 0

    total_recurrent_bytes = base_pool_bytes + intermediate_pool_bytes
    warnings: list[str] = []
    if capped_by_recurrent_state:
        warnings.append(
            f"effective concurrency capped to {effective_max_running_requests} by recurrent "
            f"state pool ({spec.total_slots} slots / {spec.slots_per_request} per request < "
            f"requested max_running_requests={spec.max_running_requests})"
        )

    return {
        "total_slots": spec.total_slots,
        "slots_per_request": spec.slots_per_request,
        "max_running_requests": spec.max_running_requests,
        "slot_limited_concurrency": slot_limited_concurrency,
        "effective_max_running_requests": effective_max_running_requests,
        "capped_by_recurrent_state": capped_by_recurrent_state,
        "spec_draft_tokens": spec.spec_draft_tokens,
        "resolved_spec_slots": resolved_spec_slots,
        "store_intermediate_states": spec.store_intermediate_states,
        "base_pool_bytes": base_pool_bytes,
        "intermediate_pool_bytes": intermediate_pool_bytes,
        "total_recurrent_bytes": total_recurrent_bytes,
        "warnings": warnings,
    }


@dataclass(frozen=True)
class RuntimeMemorySpec:
    """Explicit non-weight, non-KV device runtime overhead specification.

    Mathematical Model:
        Decomposes caller- or runtime-calibrated device reserves outside model weights and
        cache pools relative to ``core_bytes``:

            allocator_overhead_bytes = ceil(core_bytes * allocator_overhead_bps / 10_000)
            runtime_overhead_bytes   = (
                fixed_runtime_bytes
                + allocator_overhead_bytes
                + staging_and_workspace_bytes
                + extra_embedding_or_head_bytes
            )

        where ``allocator_overhead_bps in [0, 10_000]`` and all byte reserves are nonnegative
        integers.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting; structured
        separation of physical model geometry from runtime/allocator reserves.

    Applicability:
        Pre-run VRAM capacity budgeting on any accelerator target when fixed driver/context
        memory, caching-allocator fragmentation, staging/workspace buffers, or omitted
        embedding/head tensors must be accounted for explicitly.

    Simplifications & Omissions:
        - Approximates caching-allocator fragmentation linearly via ``allocator_overhead_bps``
          rather than simulating per-tensor block-splitting lifetimes.
        - Carries zero built-in vendor or engine defaults; callers supply calibrated reserves.
    """

    fixed_runtime_bytes: int = 0
    allocator_overhead_bps: int = 0
    staging_and_workspace_bytes: int = 0
    extra_embedding_or_head_bytes: int = 0

    def __post_init__(self) -> None:
        _nonneg_int(self.fixed_runtime_bytes, "fixed_runtime_bytes")
        _nonneg_bps_range(self.allocator_overhead_bps, "allocator_overhead_bps")
        _nonneg_int(self.staging_and_workspace_bytes, "staging_and_workspace_bytes")
        _nonneg_int(self.extra_embedding_or_head_bytes, "extra_embedding_or_head_bytes")


def estimate_runtime_memory_bytes(spec: RuntimeMemorySpec, core_bytes: int) -> dict[str, Any]:
    """Compute structured runtime overhead bytes from a ``RuntimeMemorySpec`` and ``core_bytes``.

    Mathematical Model:
        Evaluates exact integer ceiling arithmetic with zero floating-point drift:

            allocator_overhead_bytes = ceil(core_bytes * allocator_overhead_bps / 10_000)
                                     = (core_bytes * allocator_overhead_bps + 9_999) // 10_000
            runtime_overhead_bytes   = (
                fixed_runtime_bytes
                + allocator_overhead_bytes
                + staging_and_workspace_bytes
                + extra_embedding_or_head_bytes
            )

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting (see
        ``RuntimeMemorySpec``).

    Applicability:
        Standalone calculation of runtime/allocator overhead or composition into
        ``estimate_memory_budget(..., runtime_memory=spec)`` where
        ``core_bytes = model_weight + extra_weight + kv_pool + indexer_kv + recurrent_pool + draft``.

    Simplifications & Omissions:
        - Excludes static graph-capture pools (modeled separately via ``GraphCaptureMemorySpec``)
          and per-step dynamic activation scratchpads (``activation_scratch_bytes``).
    """
    _nonneg_int(core_bytes, "core_bytes")
    allocator_overhead_bytes = (core_bytes * spec.allocator_overhead_bps + 9_999) // 10_000
    runtime_overhead_bytes = (
        spec.fixed_runtime_bytes
        + allocator_overhead_bytes
        + spec.staging_and_workspace_bytes
        + spec.extra_embedding_or_head_bytes
    )
    return {
        "core_bytes": core_bytes,
        "fixed_runtime_bytes": spec.fixed_runtime_bytes,
        "allocator_overhead_bps": spec.allocator_overhead_bps,
        "allocator_overhead_bytes": allocator_overhead_bytes,
        "staging_and_workspace_bytes": spec.staging_and_workspace_bytes,
        "extra_embedding_or_head_bytes": spec.extra_embedding_or_head_bytes,
        "runtime_overhead_bytes": runtime_overhead_bytes,
    }


@dataclass(frozen=True)
class MemorySpillRegime:
    """Two-regime memory-pressure and host-paging evaluation result.

    Mathematical Model:
        Separates cold transient spill from warmed steady-state spill using exact rational
        arithmetic:

            f_cold   = 0                                        if W <= 0 or P <= C_soft
                     = min(1, (P - C_soft) / W)                 otherwise
            f_steady = f_cold * (steady_retention_bps / 10_000)

        where ``P = peak_reserved_bytes``, ``W = working_set_bytes``, ``C_soft = soft_cap_bytes``,
        and ``C_hard = hard_cap_bytes`` (with ``C_soft <= C_hard``).

        Risk tier follows strict priority order:
        1. ``"OOM"`` if ``not allow_host_paging and P > C_hard``;
        2. ``"SUSTAINED_SPILL"`` if ``f_steady > 0``;
        3. ``"TRANSIENT_SPILL"`` if ``f_cold > 0``;
        4. ``"TIGHT_JITTER"`` if ``P > floor(C_soft * (10_000 - tight_margin_bps) / 10_000)``;
        5. ``"SAFE"`` otherwise.

    Reference(s):
        Two-regime transient-vs-steady paging analysis for host-paged accelerator memory
        (e.g., managed/shared virtual memory oversubscription vs. dedicated device memory).

    Applicability:
        Hardware-agnostic risk classification and dual-point (cold vs. steady) spill fraction
        generation for ``batch_transfer_op@1`` or What-If feasibility audits.

    Simplifications & Omissions:
        - Models spill fractions as linear ratios of bytes above ``soft_cap_bytes`` divided by
          ``working_set_bytes`` rather than simulating page-fault locality or LRU thrashing.
        - Accepts caller-supplied ``steady_retention_bps`` (setting ``10_000`` recovers a
          single-regime static spill model).
    """

    peak_reserved_bytes: int
    working_set_bytes: int
    soft_cap_bytes: int
    hard_cap_bytes: int
    allow_host_paging: bool
    cold_spill_fraction: Fraction
    steady_spill_fraction: Fraction
    steady_retention_bps: int
    risk_tier: str
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize spill regime into a JSON-compatible dictionary with exact rational strings."""
        return {
            "peak_reserved_bytes": self.peak_reserved_bytes,
            "working_set_bytes": self.working_set_bytes,
            "soft_cap_bytes": self.soft_cap_bytes,
            "hard_cap_bytes": self.hard_cap_bytes,
            "allow_host_paging": self.allow_host_paging,
            "cold_spill_fraction": (
                f"{self.cold_spill_fraction.numerator}/{self.cold_spill_fraction.denominator}"
            ),
            "steady_spill_fraction": (
                f"{self.steady_spill_fraction.numerator}/{self.steady_spill_fraction.denominator}"
            ),
            "steady_retention_bps": self.steady_retention_bps,
            "risk_tier": self.risk_tier,
            "warnings": list(self.warnings),
        }


def evaluate_memory_spill_regime(
    peak_reserved_bytes: int,
    working_set_bytes: int,
    soft_cap_bytes: int,
    hard_cap_bytes: int,
    *,
    allow_host_paging: bool = False,
    steady_retention_bps: int = 0,
    tight_margin_bps: int = 500,
) -> MemorySpillRegime:
    """Evaluate cold and steady-state host-paging spill fractions and risk tier.

    Mathematical Model:
        See ``MemorySpillRegime`` for exact ``Fraction`` equations and strict five-tier risk
        classification (``"SAFE"``, ``"TIGHT_JITTER"``, ``"TRANSIENT_SPILL"``,
        ``"SUSTAINED_SPILL"``, ``"OOM"``). Raises ``ValueError`` when
        ``soft_cap_bytes > hard_cap_bytes``.

    Reference(s):
        See ``MemorySpillRegime``.

    Applicability:
        Evaluating cold-start paging cliffs separately from warmed steady-state execution
        without embedding vendor-specific device sizes or OS paging policies.

    Simplifications & Omissions:
        - See ``MemorySpillRegime``.
        - Emits a physical-oversubscription warning whenever ``allow_host_paging=True`` and
          ``peak_reserved_bytes > hard_cap_bytes`` regardless of ``steady_retention_bps``.
    """
    _nonneg_int(peak_reserved_bytes, "peak_reserved_bytes")
    _nonneg_int(working_set_bytes, "working_set_bytes")
    _nonneg_int(soft_cap_bytes, "soft_cap_bytes")
    _nonneg_int(hard_cap_bytes, "hard_cap_bytes")
    if soft_cap_bytes > hard_cap_bytes:
        raise ValueError(
            f"soft_cap_bytes ({soft_cap_bytes}) must be <= hard_cap_bytes ({hard_cap_bytes})"
        )
    if type(allow_host_paging) is not bool:
        raise ValueError(f"allow_host_paging must be a bool, got {allow_host_paging!r}")
    _nonneg_bps_range(steady_retention_bps, "steady_retention_bps")
    _nonneg_bps_range(tight_margin_bps, "tight_margin_bps")

    if working_set_bytes <= 0 or peak_reserved_bytes <= soft_cap_bytes:
        f_cold = Fraction(0)
        f_steady = Fraction(0)
    else:
        f_cold = min(Fraction(1), Fraction(peak_reserved_bytes - soft_cap_bytes, working_set_bytes))
        f_steady = f_cold * Fraction(steady_retention_bps, 10_000)

    warnings: list[str] = []
    if not allow_host_paging and peak_reserved_bytes > hard_cap_bytes:
        risk_tier = "OOM"
        warnings.append(
            f"peak_reserved_bytes ({peak_reserved_bytes} B) exceeds hard_cap_bytes "
            f"({hard_cap_bytes} B) with host paging disabled: hard OOM"
        )
    else:
        if allow_host_paging and peak_reserved_bytes > hard_cap_bytes:
            warnings.append(
                "peak_reserved_bytes exceeds physical hard_cap_bytes under host paging; "
                "high OOM/thrashing risk"
            )
        if f_steady > 0:
            risk_tier = "SUSTAINED_SPILL"
        elif f_cold > 0:
            risk_tier = "TRANSIENT_SPILL"
        elif peak_reserved_bytes > (soft_cap_bytes * (10_000 - tight_margin_bps)) // 10_000:
            risk_tier = "TIGHT_JITTER"
        else:
            risk_tier = "SAFE"

    return MemorySpillRegime(
        peak_reserved_bytes=peak_reserved_bytes,
        working_set_bytes=working_set_bytes,
        soft_cap_bytes=soft_cap_bytes,
        hard_cap_bytes=hard_cap_bytes,
        allow_host_paging=allow_host_paging,
        cold_spill_fraction=f_cold,
        steady_spill_fraction=f_steady,
        steady_retention_bps=steady_retention_bps,
        risk_tier=risk_tier,
        warnings=tuple(warnings),
    )


@dataclass(frozen=True)
class MemoryBudget:
    """Full-stack per-device memory footprint and headroom analysis.

    Mathematical Model:
        Aggregates static weights, KV cache pool, recurrent state pool (with optional framework
        checkpoint/rollback buffer multiplier ``m_rec >= 1`` or structured
        ``RecurrentStateMemorySpec`` including speculative intermediate rollback buffers),
        graph/runtime reserves, dynamic activation/workspace scratchpad, optional colocated
        draft/auxiliary model memory, and optional structured runtime/allocator overhead:

            kv_pool_bytes           = kv_total_tokens * kv_bytes_per_token
            indexer_kv_bytes        = kv_total_tokens * indexer_kv_bytes_per_token
            recurrent_pool_bytes    = estimate_recurrent_state_bytes(recurrent_state_spec, summary)["total_recurrent_bytes"]
                                      if recurrent_state_spec is not None
                                      else ceil(recurrent_state_slots * linear_state_bytes_per_seq * m_rec)
            graph_capture_bytes     = estimate_graph_capture_bytes(graph_capture, summary)["total_bytes"] (else 0)
            graph_and_runtime_bytes = caller_graph_and_runtime_bytes + graph_capture_bytes
            draft_memory_bytes      = estimate_draft_memory_bytes(draft_memory, device)["total_bytes"] (else 0)
            core_bytes              = (
                model_weight_bytes
                + extra_weight_bytes
                + kv_pool_bytes
                + indexer_kv_bytes
                + recurrent_pool_bytes
                + draft_memory_bytes
            )
            runtime_overhead_bytes  = estimate_runtime_memory_bytes(runtime_memory, core_bytes)["runtime_overhead_bytes"]
                                      (else 0)
            total_required_bytes    = (
                core_bytes
                + graph_and_runtime_bytes
                + activation_scratch_bytes
                + runtime_overhead_bytes
            )

        Note that ``intermediate_recurrent_bytes`` is already included inside
        ``recurrent_pool_bytes`` and is NOT double-counted in ``total_required_bytes``.

        ``includes_runtime_overhead`` is ``True`` iff any of ``runtime_memory is not None``,
        ``graph_capture is not None``, caller ``graph_and_runtime_bytes > 0``, or
        ``activation_scratch_bytes > 0``. When ``False``, a lower-bound note is placed in
        ``advisories`` (leaving ``warnings`` unchanged for backward compatibility).

        Against usable device memory:
            C_usable = usable_capacity_bytes                                  if provided
                     = floor(C_device * usable_memory_fraction_bps / 10_000)  else (if C_device given)

            headroom_bytes   = C_usable - total_required_bytes   (negative on overcommit)
            overflow_bytes   = max(0, total_required_bytes - C_usable)
            utilization_bps  = round(10_000 * total_required_bytes / C_usable)
            exceeds_capacity = total_required_bytes > C_usable

        When ``host_memory_bytes`` is supplied alongside ``offload_weight_bytes >= 0``,
        also checks whether offloaded weights fit inside the page-locked host pinning arena:

            usable_host_pin_bytes   = floor(host_memory_bytes * host_pin_fraction_bps / 10_000)
            host_pin_overflow_bytes = max(0, offload_weight_bytes - usable_host_pin_bytes)
            host_pin_exceeds        = offload_weight_bytes > usable_host_pin_bytes

        Exceeding ``usable_host_pin_bytes`` emits an explicit warning because DMA engines
        fall back from page-locked PCIe H2D transfers to unpinned/mmap staging transfers.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting; Kwon et al.
        PagedAttention (SOSP 2023); hybrid attention+recurrent serving pool sizing;
        CPU/GPU hybrid MoE page-locked host pinning cliffs.

    Applicability:
        Pre-run capacity verification, KV/state pool sizing, concurrency-cap auditing, and
        long-context OOM or host-paging risk detection across GPUs, NPUs, TPUs, and custom
        ``DeviceSpec`` targets.

    Simplifications & Omissions:
        - Requires explicit caller-provided budgets for ``extra_weight_bytes``,
          ``graph_and_runtime_bytes``, ``activation_scratch_bytes``, ``runtime_memory``, and
          draft ``workspace_and_graph_bytes`` rather than hardcoding allocator fragmentation or
          OS/driver reservation heuristics.
        - Represents legacy framework-specific auxiliary state caches via the scalar
          ``recurrent_state_multiplier`` when ``recurrent_state_spec`` is omitted.
    """

    device_capacity_bytes: int | None
    usable_capacity_bytes: int | None
    model_weight_bytes: int
    extra_weight_bytes: int
    kv_pool_bytes: int
    recurrent_pool_bytes: int
    graph_and_runtime_bytes: int
    activation_scratch_bytes: int
    total_required_bytes: int
    headroom_bytes: int | None
    overflow_bytes: int
    utilization_bps: int | None
    exceeds_capacity: bool
    warnings: tuple[str, ...] = ()
    draft_memory_bytes: int = 0
    draft_breakdown: Mapping[str, Any] | None = None
    host_memory_bytes: int | None = None
    usable_host_pin_bytes: int | None = None
    offload_weight_bytes: int = 0
    host_pin_overflow_bytes: int = 0
    host_pin_exceeds: bool = False
    indexer_kv_bytes: int = 0
    graph_capture_bytes: int = 0
    graph_capture_breakdown: Mapping[str, Any] | None = None
    intermediate_recurrent_bytes: int = 0
    effective_max_running_requests: int | None = None
    capped_by_recurrent_state: bool = False
    runtime_overhead_bytes: int = 0
    runtime_memory_breakdown: Mapping[str, Any] | None = None
    includes_runtime_overhead: bool = False
    advisories: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize budget breakdown into a JSON-compatible dictionary."""
        draft_dict: dict[str, Any] | None = None
        if self.draft_breakdown is not None:
            draft_dict = dict(self.draft_breakdown)
            if "warnings" in draft_dict:
                draft_dict["warnings"] = list(draft_dict["warnings"])
        gc_dict = (
            dict(self.graph_capture_breakdown) if self.graph_capture_breakdown is not None else None
        )
        rt_mem_dict = (
            dict(self.runtime_memory_breakdown)
            if self.runtime_memory_breakdown is not None
            else None
        )
        return {
            "device_capacity_bytes": self.device_capacity_bytes,
            "usable_capacity_bytes": self.usable_capacity_bytes,
            "model_weight_bytes": self.model_weight_bytes,
            "extra_weight_bytes": self.extra_weight_bytes,
            "kv_pool_bytes": self.kv_pool_bytes,
            "indexer_kv_bytes": self.indexer_kv_bytes,
            "recurrent_pool_bytes": self.recurrent_pool_bytes,
            "intermediate_recurrent_bytes": self.intermediate_recurrent_bytes,
            "effective_max_running_requests": self.effective_max_running_requests,
            "capped_by_recurrent_state": self.capped_by_recurrent_state,
            "graph_and_runtime_bytes": self.graph_and_runtime_bytes,
            "graph_capture_bytes": self.graph_capture_bytes,
            "graph_capture_breakdown": gc_dict,
            "activation_scratch_bytes": self.activation_scratch_bytes,
            "runtime_overhead_bytes": self.runtime_overhead_bytes,
            "runtime_memory_breakdown": rt_mem_dict,
            "includes_runtime_overhead": self.includes_runtime_overhead,
            "draft_memory_bytes": self.draft_memory_bytes,
            "draft_breakdown": draft_dict,
            "total_required_bytes": self.total_required_bytes,
            "headroom_bytes": self.headroom_bytes,
            "overflow_bytes": self.overflow_bytes,
            "utilization_bps": self.utilization_bps,
            "exceeds_capacity": self.exceeds_capacity,
            "host_memory_bytes": self.host_memory_bytes,
            "usable_host_pin_bytes": self.usable_host_pin_bytes,
            "offload_weight_bytes": self.offload_weight_bytes,
            "host_pin_overflow_bytes": self.host_pin_overflow_bytes,
            "host_pin_exceeds": self.host_pin_exceeds,
            "warnings": list(self.warnings),
            "advisories": list(self.advisories),
        }


def estimate_memory_budget(
    summary: Mapping[str, Any],
    device: DeviceSpec,
    *,
    kv_total_tokens: int = 0,
    recurrent_state_slots: int = 0,
    recurrent_state_multiplier: int | str | Fraction = 1,
    recurrent_state_factor: int | str | Fraction = 1,
    recurrent_state_spec: RecurrentStateMemorySpec | None = None,
    extra_weight_bytes: int = 0,
    graph_and_runtime_bytes: int = 0,
    graph_capture: GraphCaptureMemorySpec | None = None,
    activation_scratch_bytes: int = 0,
    runtime_memory: RuntimeMemorySpec | None = None,
    usable_memory_fraction_bps: int = 10_000,
    usable_capacity_bytes: int | None = None,
    high_watermark_bps: int = 9_500,
    draft_memory: DraftMemorySpec | None = None,
    host_memory_bytes: int | None = None,
    host_pin_fraction_bps: int = 10_000,
    offload_weight_bytes: int = 0,
) -> MemoryBudget:
    """Compute a full-stack per-device ``MemoryBudget`` from ``derive_layer_params()['summary']``.

    Mathematical Model:
        See ``MemoryBudget``, ``RecurrentStateMemorySpec``, ``RuntimeMemorySpec``,
        ``GraphCaptureMemorySpec``, and ``estimate_draft_memory_bytes`` for exact pool
        summation, recurrent concurrency capping and speculative intermediate rollback state,
        structured runtime/allocator overhead over ``core_bytes``, optional static graph-capture
        pool sizing, optional draft/auxiliary model accounting, exact ``usable_capacity_bytes``
        override or ``usable_memory_fraction_bps`` scaling, signed headroom, utilization basis
        points, optional host-RAM page-locked pinning headroom check, and warning/advisory
        criteria.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` full-stack memory capacity budgeting; Kwon et al.
        PagedAttention (SOSP 2023).

    Applicability:
        Pre-run capacity verification across target-only, colocated speculative-decoding,
        hybrid recurrent-state, and CPU/GPU hybrid offloaded deployments on GPUs, NPUs, TPUs,
        and custom ``DeviceSpec`` targets.

    Simplifications & Omissions:
        - See ``MemoryBudget``, ``RecurrentStateMemorySpec``, ``RuntimeMemorySpec``,
          ``GraphCaptureMemorySpec``, and ``DraftMemorySpec``.
        - ``recurrent_state_spec`` is mutually exclusive with non-default
          ``recurrent_state_slots``, ``recurrent_state_multiplier``, and
          ``recurrent_state_factor``.
        - When no runtime/graph/activation reserves are supplied, emits a lower-bound note in
          ``advisories`` (not ``warnings``) to preserve backward compatibility.
        - Host-RAM pinning budget compares static ``offload_weight_bytes`` against
          ``floor(host_memory_bytes * host_pin_fraction_bps / 10_000)`` without dynamically modeling
          OS standby cache eviction or concurrent host process allocation.
    """
    model_w = _nonneg_int(summary["total_weight_bytes"], "summary.total_weight_bytes")
    kv_bpt = _nonneg_int(summary.get("kv_bytes_per_token", 0), "summary.kv_bytes_per_token")
    idx_kv_bpt = _nonneg_int(
        summary.get("indexer_kv_bytes_per_token", 0), "summary.indexer_kv_bytes_per_token"
    )
    lin_bps = _nonneg_int(
        summary.get("linear_state_bytes_per_seq", 0), "summary.linear_state_bytes_per_seq"
    )
    kv_toks = _nonneg_int(kv_total_tokens, "kv_total_tokens")
    rec_slots = _nonneg_int(recurrent_state_slots, "recurrent_state_slots")
    rec_mult = _pos_rational_ge_one(recurrent_state_multiplier, "recurrent_state_multiplier")
    rec_factor = _pos_rational_ge_one(recurrent_state_factor, "recurrent_state_factor")
    if rec_mult != 1 and rec_factor != 1:
        raise ValueError("specify only one of recurrent_state_multiplier or recurrent_state_factor")
    if recurrent_state_spec is not None and (rec_slots > 0 or rec_mult != 1 or rec_factor != 1):
        raise ValueError(
            "recurrent_state_spec is mutually exclusive with recurrent_state_slots, "
            "recurrent_state_multiplier, and recurrent_state_factor"
        )
    eff_rec_mult = rec_mult if rec_mult != 1 else rec_factor
    extra_w = _nonneg_int(extra_weight_bytes, "extra_weight_bytes")
    base_rt_bytes = _nonneg_int(graph_and_runtime_bytes, "graph_and_runtime_bytes")
    gc_info: dict[str, Any] | None = None
    gc_bytes = 0
    if graph_capture is not None:
        gc_info = estimate_graph_capture_bytes(graph_capture, summary)
        gc_bytes = gc_info["total_bytes"]
    rt_bytes = base_rt_bytes + gc_bytes
    act_bytes = _nonneg_int(activation_scratch_bytes, "activation_scratch_bytes")
    usable_bps = _bps_range(usable_memory_fraction_bps, "usable_memory_fraction_bps")
    exact_usable = (
        None
        if usable_capacity_bytes is None
        else _nonneg_int(usable_capacity_bytes, "usable_capacity_bytes")
    )
    warn_bps = _bps_range(high_watermark_bps, "high_watermark_bps")
    host_mem = (
        None if host_memory_bytes is None else _nonneg_int(host_memory_bytes, "host_memory_bytes")
    )
    host_pin_bps = _bps_range(host_pin_fraction_bps, "host_pin_fraction_bps")
    offload_w = _nonneg_int(offload_weight_bytes, "offload_weight_bytes")

    draft_info: dict[str, Any] | None = None
    draft_bytes = 0
    draft_warnings: list[str] = []
    if draft_memory is not None:
        draft_info = estimate_draft_memory_bytes(draft_memory, device)
        draft_bytes = draft_info["total_bytes"]
        draft_warnings = list(draft_info["warnings"])

    kv_pool_b = kv_toks * kv_bpt
    idx_kv_b = kv_toks * idx_kv_bpt
    inter_rec_b = 0
    eff_max_reqs: int | None = None
    capped_by_rec = False
    rec_warnings: list[str] = []
    if recurrent_state_spec is not None:
        rec_info = estimate_recurrent_state_bytes(recurrent_state_spec, summary)
        rec_pool_b = rec_info["total_recurrent_bytes"]
        inter_rec_b = rec_info["intermediate_pool_bytes"]
        eff_max_reqs = rec_info["effective_max_running_requests"]
        capped_by_rec = rec_info["capped_by_recurrent_state"]
        rec_warnings = list(rec_info["warnings"])
    else:
        rec_pool_b = _ceil_int(Fraction(rec_slots * lin_bps) * eff_rec_mult)

    core_bytes = model_w + extra_w + kv_pool_b + idx_kv_b + rec_pool_b + draft_bytes
    rt_mem_info: dict[str, Any] | None = None
    rt_mem_bytes = 0
    if runtime_memory is not None:
        rt_mem_info = estimate_runtime_memory_bytes(runtime_memory, core_bytes)
        rt_mem_bytes = rt_mem_info["runtime_overhead_bytes"]

    includes_rt_overhead = (
        runtime_memory is not None
        or graph_capture is not None
        or base_rt_bytes > 0
        or act_bytes > 0
    )
    advisories_list: list[str] = []
    if not includes_rt_overhead:
        advisories_list.append(
            "runtime overhead, allocator fragmentation, and graph/activation reserves are "
            "omitted; total_required_bytes is a lower bound"
        )

    total_req = core_bytes + rt_bytes + act_bytes + rt_mem_bytes

    cap = device.memory_capacity_bytes()
    warnings_list: list[str] = []
    if exact_usable is None and cap is None:
        usable = None
        headroom = None
        overflow = 0
        util_bps = None
        exceeds = False
    else:
        usable = exact_usable if exact_usable is not None else (cap * usable_bps) // 10_000
        headroom = usable - total_req
        overflow = max(0, total_req - usable)
        exceeds = total_req > usable
        util_bps = (
            round(10_000 * total_req / usable) if usable > 0 else (10_001 if total_req else 0)
        )
        if exceeds:
            warnings_list.append(
                f"required device memory ({total_req} B) exceeds usable capacity ({usable} B) "
                f"by {overflow} B ({util_bps / 100:.2f}% utilization): OOM or host-memory paging risk"
            )
        elif util_bps >= warn_bps:
            warnings_list.append(
                f"device memory utilization ({util_bps / 100:.2f}%) reached high watermark "
                f"({warn_bps / 100:.2f}%): low headroom ({headroom} B) for fragmentation or scratchpad growth"
            )

    if host_mem is None:
        usable_host_pin = None
        host_pin_overflow = 0
        host_pin_exceeds = False
    else:
        usable_host_pin = (host_mem * host_pin_bps) // 10_000
        host_pin_overflow = max(0, offload_w - usable_host_pin)
        host_pin_exceeds = offload_w > usable_host_pin
        if host_pin_exceeds:
            warnings_list.append(
                f"offloaded weight footprint ({offload_w} B) exceeds page-locked host RAM budget "
                f"({usable_host_pin} B) by {host_pin_overflow} B: DMA transfers fall back to "
                f"unpinned/mmap staging (effective H2D bandwidth may drop to ~0.5 GB/s)"
            )

    warnings_list.extend(rec_warnings)
    warnings_list.extend(draft_warnings)

    return MemoryBudget(
        device_capacity_bytes=cap,
        usable_capacity_bytes=usable,
        model_weight_bytes=model_w,
        extra_weight_bytes=extra_w,
        kv_pool_bytes=kv_pool_b,
        recurrent_pool_bytes=rec_pool_b,
        graph_and_runtime_bytes=rt_bytes,
        activation_scratch_bytes=act_bytes,
        total_required_bytes=total_req,
        headroom_bytes=headroom,
        overflow_bytes=overflow,
        utilization_bps=util_bps,
        exceeds_capacity=exceeds,
        warnings=tuple(warnings_list),
        draft_memory_bytes=draft_bytes,
        draft_breakdown=draft_info,
        host_memory_bytes=host_mem,
        usable_host_pin_bytes=usable_host_pin,
        offload_weight_bytes=offload_w,
        host_pin_overflow_bytes=host_pin_overflow,
        host_pin_exceeds=host_pin_exceeds,
        indexer_kv_bytes=idx_kv_b,
        graph_capture_bytes=gc_bytes,
        graph_capture_breakdown=gc_info,
        intermediate_recurrent_bytes=inter_rec_b,
        effective_max_running_requests=eff_max_reqs,
        capped_by_recurrent_state=capped_by_rec,
        runtime_overhead_bytes=rt_mem_bytes,
        runtime_memory_breakdown=rt_mem_info,
        includes_runtime_overhead=includes_rt_overhead,
        advisories=tuple(advisories_list),
    )
