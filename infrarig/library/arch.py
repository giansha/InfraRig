"""Pure-data first-principles architecture parameter derivation for heterogeneous devices.

Never instantiates a Workspace or hardcodes model topologies. Translates a
ModelArch, any DeviceSpec (GPU, NPU, TPU, or custom), a QuantPolicy, and
ParallelSpec into per-operator parameter dictionaries and compute-unit routing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .calibration import (
    CalibrationStore,
    evaluate_calibration_diagnostics,
    operator_signature_from_params,
)
from .hardware import DeviceSpec
from .quant import QuantPolicy


def _ceil_int(value: Fraction) -> int:
    return int(math.ceil(value))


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
    mlp_matrices: int = 3
    attn_q_gate: bool = False
    attn_kv_budget: int = 0
    indexer_num_heads: int = 0
    indexer_kv_heads: int = 0
    indexer_head_dim: int = 0
    indexer_compress_ratio: int = 1

    def __post_init__(self):
        full = (
            self.num_layers - self.linear_attn_layers
            if self.full_attn_layers is None
            else self.full_attn_layers
        )
        object.__setattr__(self, "full_attn_layers", full)
        if self.hidden_size < 1 or self.num_layers < 1:
            raise ValueError("hidden_size and num_layers must be >= 1")
        if (
            full < 0
            or self.linear_attn_layers < 0
            or full + self.linear_attn_layers != self.num_layers
        ):
            raise ValueError("full_attn_layers + linear_attn_layers must equal num_layers")
        if full > 0 and (self.num_q_heads < 1 or self.num_kv_heads < 1 or self.head_dim < 1):
            raise ValueError("full attention layers require positive head counts and head_dim")
        if self.linear_attn_layers > 0 and (
            self.linear_num_k_heads < 1
            or self.linear_num_v_heads < 1
            or self.linear_key_head_dim < 1
            or self.linear_value_head_dim < 1
        ):
            raise ValueError("linear attention layers require positive linear head geometry")
        if self.num_experts > 0 and (self.top_k < 1 or self.top_k > self.num_experts):
            raise ValueError("MoE models require 1 <= top_k <= num_experts")
        if self.num_experts > 0 and self.moe_intermediate_size < 1:
            raise ValueError("MoE models require positive moe_intermediate_size")
        if self.num_experts == 0 and self.intermediate_size < 1:
            raise ValueError("dense models require positive intermediate_size")
        if self.attn_kv_budget < 0 or self.indexer_compress_ratio < 1:
            raise ValueError("attn_kv_budget must be >= 0 and indexer_compress_ratio must be >= 1")
        if self.indexer_num_heads < 0 or self.indexer_kv_heads < 0 or self.indexer_head_dim < 0:
            raise ValueError("indexer geometry values must be nonnegative")

    @classmethod
    def from_hf_config(cls, config: dict) -> ModelArch:
        """Build ModelArch from a HuggingFace-style config.json dict (supports text_config)."""
        cfg = config.get("text_config", config)
        hidden = int(cfg["hidden_size"])
        num_layers = int(cfg["num_hidden_layers"])
        num_q = int(cfg["num_attention_heads"])
        num_kv = int(cfg.get("num_key_value_heads", num_q))
        head_dim = int(cfg.get("head_dim", hidden // num_q))
        vocab_size = int(cfg.get("vocab_size", 151_936))

        layer_types = cfg.get("layer_types")
        if isinstance(layer_types, list) and len(layer_types) == num_layers:
            full_layers = sum(1 for t in layer_types if "full" in str(t))
            linear_layers = num_layers - full_layers
        elif cfg.get("full_attention_interval"):
            interval = int(cfg["full_attention_interval"])
            full_layers = num_layers // interval
            linear_layers = num_layers - full_layers
        else:
            full_layers = num_layers
            linear_layers = 0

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
            linear_num_k_heads=int(cfg.get("linear_num_key_heads") or 0),
            linear_num_v_heads=int(cfg.get("linear_num_value_heads") or 0),
            linear_key_head_dim=int(cfg.get("linear_key_head_dim") or 0),
            linear_value_head_dim=int(cfg.get("linear_value_head_dim") or 0),
            linear_conv_kernel=int(cfg.get("linear_conv_kernel_dim", 4)),
            num_experts=num_experts,
            top_k=top_k,
            moe_intermediate_size=moe_inter if num_experts else 0,
            shared_intermediate_size=shared_inter,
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
) -> dict[str, tuple[str, dict, dict[str, int | str], str]]:
    """Derive canonical operator specs from architecture, hardware, quantization, and TP/EP splits.

    Mathematical Model:
        Given hidden width ``H = arch.hidden_size``, ``tp = parallel.tp``, ``ep = parallel.ep``,
        sharded counts use exact divisibility (or replicate when head count ``< tp``):
        - ``full_proj`` (``gemm``, when ``full_attn_layers > 0``):
              out_features = (1 + 1_{attn_q_gate}) * q_dim + 2 * kv_dim + q_dim
          with ``q_dim = (H_q // tp) * d_h``, ``kv_dim = H_kv_local * d_h``, ``matrices = 1``.
        - ``gqa_attention``: ``(H_q_local, H_kv_local, d_h)``, ``kv_budget = attn_kv_budget``,
          ``kv_stride = 1``, independent ``(qk_precision_mult, pv_precision_mult)``.
        - ``attn_indexer`` (``gqa_attention``, when ``indexer_num_heads > 0``):
          unbounded (``kv_budget = 0``) compressed indexer with ``kv_stride = indexer_compress_ratio``.
        - ``linear_proj`` (``gemm``, when ``linear_attn_layers > 0``): approximates Q/K/V/Z/G/Beta/O
          linear projection width as ``2 * H_k_local * d_k + 3 * H_v_local * d_v``, ``matrices = 1``.
        - ``linear_attn``: O(1) recurrent state operator using ``quant.recurrent_state.bits``.
        - ``moe_ffn`` (``grouped_moe``, when ``num_experts > 0``): ``num_experts // ep`` local
          experts, ``local_top_k = min(top_k, local_experts)``, ``moe_inter // tp``; automatically
          splits ``shared_ffn`` (``gemm``) when ``shared_expert`` quantization/compute_key differs
          from ``moe_ffn``. Else ``dense_ffn`` (``gemm``) with ``intermediate_size // tp``.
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
            idx_pv = idx_rule.pv_compute_key or idx_rule.compute_key or idx_act.compute_key
            idx_kv_bits = idx_rule.weight.bits if idx_rule.weight is not None else idx_act.bits
            idx_params = dict(
                num_q_heads=idx_hq,
                num_kv_heads=min(idx_hkv, idx_hq),
                head_dim=arch.indexer_head_dim,
                layers=full_layers,
                kv_bits=idx_kv_bits,
                act_bits=idx_act.bits,
                qk_precision_mult=device.precision_mult(idx_qk, op_kind="attention"),
                pv_precision_mult=device.precision_mult(idx_pv, op_kind="attention"),
                kv_budget=0,
                kv_stride=arch.indexer_compress_ratio,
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
                    compute_keys={"qk_compute_key": idx_qk, "pv_compute_key": idx_pv},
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

    if arch.num_experts > 0:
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
        split_shared = shared_local > 0 and (sh_w, sh_a, sh_key) != (moe_w, moe_a, moe_key)

        moe_params = dict(
            hidden_size=h,
            moe_intermediate_size=moe_inter_local,
            num_experts=local_experts,
            top_k=local_top_k,
            shared_intermediate_size=0 if split_shared else shared_local,
            matrices_per_expert=arch.mlp_matrices,
            layers=arch.num_layers,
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

        if split_shared:
            sh_params = dict(
                in_features=h,
                out_features=shared_local,
                layers=arch.num_layers,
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
    else:
        inter_local = _shard(arch.intermediate_size, tp, "intermediate_size")
        ffn_w = quant.weight_for("dense_ffn")
        ffn_a = quant.activation_for("dense_ffn")
        ffn_key = quant.compute_key_for("dense_ffn")
        ffn_params = dict(
            in_features=h,
            out_features=inter_local,
            layers=arch.num_layers,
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
    fixed_host_ns: int = 0,
    prefill_fixed_host_ns: int = 0,
    decode_fixed_host_ns: int = 0,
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
        - ``linear_state_bytes_per_seq``: ``ceil(L_lin * H_v_local * d_k * d_v * rec_state.bytes_per_element)``
        - ``total_weight_bytes``: sum of full/linear projections, all local experts (+ shared),
          or dense FFN, plus local ``lm_head`` weights.
        - ``active_weight_bytes_t1``: single-token active weights charging ``min(top_k, local_experts)``
          routed experts per MoE layer.
        - ``memory_headroom_bytes``: ``max(0, device.memory_capacity_bytes() - total_weight_bytes)``.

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
        arch, device, quant, parallel, efficiency, routing_skew_bps=routing_skew_bps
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

    if arch.num_experts > 0:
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
        moe_scale = arch.num_layers * arch.mlp_matrices * h
        total_weight_bytes += moe_scale * local_experts * moe_inter_local * moe_w.bytes_per_element
        active_weight_t1 += moe_scale * local_top_k * moe_inter_local * moe_w.bytes_per_element
        if "shared_ffn" in out:
            sh_bytes = moe_scale * shared_local * sh_w.bytes_per_element
            total_weight_bytes += sh_bytes
            active_weight_t1 += sh_bytes
        elif shared_local > 0:
            sh_bytes = moe_scale * shared_local * moe_w.bytes_per_element
            total_weight_bytes += sh_bytes
            active_weight_t1 += sh_bytes
    else:
        inter_local = _shard(arch.intermediate_size, tp, "intermediate_size")
        ffn_w = quant.weight_for("dense_ffn")
        dense_w = arch.num_layers * arch.mlp_matrices * h * inter_local * ffn_w.bytes_per_element
        total_weight_bytes += dense_w
        active_weight_t1 += dense_w

    vocab_local = _shard(arch.vocab_size, tp, "vocab_size")
    lm_w = quant.weight_for("lm_head")
    lm_bytes = h * vocab_local * lm_w.bytes_per_element
    total_weight_bytes += lm_bytes
    active_weight_t1 += lm_bytes

    out["launch"] = dict(
        kernels_per_step=arch.num_layers * kernels_per_layer + 2,
        eager_per_kernel_ns=device.dispatch.eager_launch_ns,
        graph_replay_ns=device.dispatch.graph_launch_ns,
        graph_max_tokens=graph_max_tokens,
        graph_max_seqs=graph_max_seqs,
        graph_prefill=graph_prefill,
        fixed_host_ns=fixed_host_ns,
        prefill_fixed_host_ns=prefill_fixed_host_ns,
        decode_fixed_host_ns=decode_fixed_host_ns,
        stage="launch",
    )

    total_w_int = _ceil_int(total_weight_bytes)
    cap = device.memory_capacity_bytes()
    headroom = None if cap is None else max(0, cap - total_w_int)
    out["routing"] = routing
    out["summary"] = dict(
        arch_family=device.arch_family,
        kv_bytes_per_token=max(1, _ceil_int(kv_bytes_per_token)) if full_layers > 0 else 0,
        linear_state_bytes_per_seq=_ceil_int(linear_state_bytes_per_seq),
        total_weight_bytes=total_w_int,
        active_weight_bytes_t1=_ceil_int(active_weight_t1),
        memory_headroom_bytes=headroom,
    )
    return out
