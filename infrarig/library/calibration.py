"""Reusable operator-level microbenchmark calibration store, bench planner, and runner.

Supports lazy on-demand loading from a directory of per-hardware/per-operator CSV files
(``<store>/<hardware_id>/<op_kind>.csv``) or a single CSV file, strict canonical signature
matching, incremental microbenchmark planning, and pluggable local/remote runners.

Zero third-party dependencies at import time (PyTorch is imported lazily only if
``make_pytorch_runner`` is called).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

from infrarig.components.operators._common import pos_rational, roofline_solo_ns
from infrarig.components.operators.attention import _bounded_prefill_pairs
from infrarig.components.operators.moe import _expected_active_experts

OP_SCHEMAS: dict[str, dict[str, tuple[str, ...]]] = {
    "gemm": {
        "id_cols": (
            "in_features",
            "out_features",
            "matrices",
            "weight_bits",
            "act_bits",
            "compute_key",
        ),
        "axis_cols": ("tokens",),
    },
    "grouped_moe": {
        "id_cols": (
            "hidden_size",
            "moe_intermediate_size",
            "num_experts",
            "top_k",
            "shared_intermediate_size",
            "matrices_per_expert",
            "weight_bits",
            "act_bits",
            "compute_key",
            "routing_skew_bps",
        ),
        "axis_cols": ("tokens",),
    },
    "gqa_attention": {
        "id_cols": (
            "num_q_heads",
            "num_kv_heads",
            "head_dim",
            "kv_bits",
            "act_bits",
            "qk_compute_key",
            "pv_compute_key",
            "kv_budget",
            "kv_stride",
            "include_pv",
        ),
        "axis_cols": ("phase", "tokens", "kv_len"),
    },
    "linear_attn": {
        "id_cols": (
            "num_k_heads",
            "num_v_heads",
            "key_head_dim",
            "value_head_dim",
            "chunk_size",
            "state_bits",
            "act_bits",
            "conv_kernel",
            "compute_key",
        ),
        "axis_cols": ("phase", "tokens"),
    },
    "elementwise": {
        "id_cols": ("bytes_per_token",),
        "axis_cols": ("tokens",),
    },
}

_RATIONAL_COLS = frozenset({"weight_bits", "act_bits", "kv_bits", "state_bits"})
_STR_COLS = frozenset({"compute_key", "qk_compute_key", "pv_compute_key", "phase"})
_BOOL_INT_COLS = frozenset({"include_pv"})
_OPTIONAL_ID_DEFAULTS: dict[tuple[str, str], int] = {("gqa_attention", "include_pv"): 1}
_VALID_PHASES = frozenset({"prefill", "decode", "any"})
_META_COLS = ("source", "measured_at", "notes")

DEFAULT_TOKEN_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048)
DEFAULT_DECODE_TOKEN_GRID: tuple[int, ...] = (1, 2, 4, 8, 16, 32)
DEFAULT_KV_LEN_GRID: tuple[int, ...] = (256, 1024, 4096, 8192)


def csv_columns(op_kind: str) -> tuple[str, ...]:
    """Ordered CSV header columns for a canonical operator kind."""
    if op_kind not in OP_SCHEMAS:
        raise ValueError(f"unsupported op_kind {op_kind!r}; expected one of {sorted(OP_SCHEMAS)}")
    schema = OP_SCHEMAS[op_kind]
    return (
        "hardware_id",
        "backend",
        *schema["id_cols"],
        *schema["axis_cols"],
        "latency_ns",
        *_META_COLS,
    )


def _norm_tag(value: str, label: str, *, path_safe: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    text = value.strip().lower()
    if path_safe and (
        "/" in text or "\\" in text or ".." in text or text in (".", "..") or ":" in text
    ):
        raise ValueError(f"{label} must be a path-safe identifier, got {value!r}")
    return text


def _norm_bits(value: Any) -> str:
    if isinstance(value, Fraction):
        frac = value
    elif type(value) is int:
        frac = Fraction(value)
    elif isinstance(value, (float, str)):
        text = str(value).strip()
        if not text:
            raise ValueError("bitwidth cannot be empty")
        frac = Fraction(text)
    else:
        raise ValueError(f"invalid bitwidth value {value!r}")
    if frac <= 0:
        raise ValueError(f"bitwidth must be positive, got {value!r}")
    return str(frac.numerator) if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}"


def _norm_int(value: Any, label: str, *, minimum: int = 0) -> int:
    if type(value) is int:
        iv = value
    elif isinstance(value, str) and value.strip():
        iv = int(value.strip())
    else:
        raise ValueError(f"{label} must be an integer, got {value!r}")
    if iv < minimum:
        raise ValueError(f"{label} must be >= {minimum}, got {iv}")
    return iv


def _norm_bool_int(value: Any, label: str) -> int:
    if type(value) is bool:
        return 1 if value else 0
    if type(value) is int and value in (0, 1):
        return value
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("1", "true"):
            return 1
        if low in ("0", "false"):
            return 0
    raise ValueError(f"{label} must be boolean or 0/1, got {value!r}")


def canonicalize_signature(op_kind: str, signature: Mapping[str, Any]) -> dict[str, int | str]:
    """Validate and canonicalize an operator's static geometry + precision signature."""
    if op_kind not in OP_SCHEMAS:
        raise ValueError(f"unsupported op_kind {op_kind!r}")
    id_cols = OP_SCHEMAS[op_kind]["id_cols"]
    missing = [
        c for c in id_cols if c not in signature and (op_kind, c) not in _OPTIONAL_ID_DEFAULTS
    ]
    if missing:
        raise ValueError(f"{op_kind} signature missing columns: {missing}")
    out: dict[str, int | str] = {}
    for col in id_cols:
        val = signature[col] if col in signature else _OPTIONAL_ID_DEFAULTS[(op_kind, col)]
        if col in _RATIONAL_COLS:
            out[col] = _norm_bits(val)
        elif col in _STR_COLS:
            out[col] = _norm_tag(str(val), f"{op_kind}.{col}")
        elif col in _BOOL_INT_COLS:
            out[col] = _norm_bool_int(val, f"{op_kind}.{col}")
        else:
            min_v = (
                0
                if col
                in ("shared_intermediate_size", "routing_skew_bps", "kv_budget", "conv_kernel")
                else 1
            )
            out[col] = _norm_int(val, f"{op_kind}.{col}", minimum=min_v)
    return out


def canonicalize_point(op_kind: str, point: Mapping[str, Any]) -> dict[str, int | str]:
    """Validate and canonicalize an operator's dynamic sweep axis values."""
    if op_kind not in OP_SCHEMAS:
        raise ValueError(f"unsupported op_kind {op_kind!r}")
    axis_cols = OP_SCHEMAS[op_kind]["axis_cols"]
    missing = [c for c in axis_cols if c not in point]
    if missing:
        raise ValueError(f"{op_kind} point missing axes: {missing}")
    out: dict[str, int | str] = {}
    for col in axis_cols:
        val = point[col]
        if col == "phase":
            phase = _norm_tag(str(val), f"{op_kind}.phase")
            if phase not in _VALID_PHASES:
                raise ValueError(f"invalid phase {val!r}; expected one of {sorted(_VALID_PHASES)}")
            out[col] = phase
        else:
            out[col] = _norm_int(val, f"{op_kind}.{col}", minimum=1)
    return out


def _sig_tuple(op_kind: str, sig: Mapping[str, int | str]) -> tuple[int | str, ...]:
    return tuple(sig[c] for c in OP_SCHEMAS[op_kind]["id_cols"])


def _point_tuple(op_kind: str, point: Mapping[str, int | str]) -> tuple[int | str, ...]:
    return tuple(point[c] for c in OP_SCHEMAS[op_kind]["axis_cols"])


@dataclass(frozen=True)
class CalibrationRecord:
    """Single measured per-layer solo latency data point for one operator signature."""

    hardware_id: str
    backend: str
    op_kind: str
    signature: dict[str, int | str]
    point: dict[str, int | str]
    latency_ns: int
    source: str = ""
    measured_at: str = ""
    notes: str = ""

    def __post_init__(self):
        object.__setattr__(
            self, "hardware_id", _norm_tag(self.hardware_id, "hardware_id", path_safe=True)
        )
        object.__setattr__(self, "backend", _norm_tag(self.backend, "backend"))
        if self.op_kind not in OP_SCHEMAS:
            raise ValueError(f"unsupported op_kind {self.op_kind!r}")
        object.__setattr__(self, "signature", canonicalize_signature(self.op_kind, self.signature))
        object.__setattr__(self, "point", canonicalize_point(self.op_kind, self.point))
        object.__setattr__(self, "latency_ns", _norm_int(self.latency_ns, "latency_ns", minimum=1))
        object.__setattr__(self, "source", str(self.source or "").strip())
        object.__setattr__(self, "measured_at", str(self.measured_at or "").strip())
        object.__setattr__(self, "notes", str(self.notes or "").strip())

    def to_csv_row(self) -> dict[str, Any]:
        row: dict[str, Any] = {"hardware_id": self.hardware_id, "backend": self.backend}
        row.update(self.signature)
        row.update(self.point)
        row["latency_ns"] = self.latency_ns
        row["source"] = self.source
        row["measured_at"] = self.measured_at
        row["notes"] = self.notes
        return row


def _required_csv_cols(op_kind: str) -> set[str]:
    schema = OP_SCHEMAS[op_kind]
    req_id = {c for c in schema["id_cols"] if (op_kind, c) not in _OPTIONAL_ID_DEFAULTS}
    return req_id | set(schema["axis_cols"]) | {"latency_ns"}


def _infer_op_kind_from_header(fieldnames: Sequence[str], path: Path) -> str:
    cols = set(fieldnames)
    stem = path.stem.lower()
    if stem in OP_SCHEMAS and _required_csv_cols(stem).issubset(cols):
        return stem
    matches = [kind for kind in OP_SCHEMAS if _required_csv_cols(kind).issubset(cols)]
    if len(matches) == 1:
        return matches[0]
    raise ValueError(
        f"cannot infer op_kind from CSV {path}: header={list(fieldnames)}, matches={matches}"
    )


class CalibrationStore:
    """Lazy on-demand CSV store matching empirical operator measurements by canonical signature.

    Mathematical Model:
        Keys records strictly by ``(hardware_id, backend, op_kind, signature_tuple, point_tuple)``,
        normalizing bitwidths cleanly into exact reduced rationals (so ``'4.5' == '9/2'``). Intentionally
        excludes ``layers`` from ``signature_tuple`` so a single-layer microbenchmark point ``y_ns``
        reuses linearly across arbitrary model depths (``L * y_ns``). When opened on a directory,
        performs zero upfront reads beyond the ``<dir>/<hardware_id>/<op_kind>.csv`` partitions
        actually touched by ``lookup()`` or ``has_point()``.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` & ``WORKSPACE.md`` operator calibration framework.

    Applicability:
        Sharing real GPU/NPU/TPU kernel latencies across model configs, TP/EP sizes, and workspaces
        while guaranteeing zero cross-hardware or cross-backend accidental matches.

    Simplifications & Omissions:
        - Assumes linear depth scaling ``T_total = L * T_layer`` across identical homogeneous layers
          (omits inter-layer L2 cache state carry-over unless calibrated explicitly per block).
    """

    def __init__(self, root: str | Path | None = None):
        self._root: Path | None = Path(root) if root is not None else None
        self._is_single_file: bool = bool(self._root is not None and self._root.is_file())
        self._loaded_partitions: set[tuple[str, str]] = set()
        self._loaded_files: list[Path] = []
        self._dirty_partitions: set[tuple[str, str]] = set()
        # (hw, backend, op_kind, sig_tuple) -> {point_tuple: CalibrationRecord}
        self._records: dict[
            tuple[str, str, str, tuple[int | str, ...]],
            dict[tuple[int | str, ...], CalibrationRecord],
        ] = {}
        if self._is_single_file and self._root is not None:
            self._load_csv_file(self._root)

    @classmethod
    def open(cls, path: str | Path) -> CalibrationStore:
        """Open a calibration directory (lazy per-hardware/op CSVs) or a single CSV file."""
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"calibration path does not exist: {p}")
        return cls(p)

    @property
    def loaded_files(self) -> tuple[Path, ...]:
        """CSV files actually read from disk so far (reflects lazy on-demand loading)."""
        return tuple(self._loaded_files)

    def _load_csv_file(self, path: Path, expected_op_kind: str | None = None) -> None:
        if path in self._loaded_files:
            return
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            if not reader.fieldnames:
                self._loaded_files.append(path)
                return
            has_op_col = "op_kind" in reader.fieldnames
            inferred = (
                None
                if has_op_col
                else (expected_op_kind or _infer_op_kind_from_header(reader.fieldnames, path))
            )
            for raw in reader:
                if not any((v or "").strip() for v in raw.values()):
                    continue
                kind = _norm_tag(raw["op_kind"], "op_kind") if has_op_col else inferred
                assert kind is not None
                schema = OP_SCHEMAS[kind]
                rec = CalibrationRecord(
                    hardware_id=raw["hardware_id"],
                    backend=raw.get("backend") or "default",
                    op_kind=kind,
                    signature={c: raw[c] for c in schema["id_cols"] if c in raw},
                    point={c: raw[c] for c in schema["axis_cols"]},
                    latency_ns=raw["latency_ns"],
                    source=raw.get("source", ""),
                    measured_at=raw.get("measured_at", ""),
                    notes=raw.get("notes", ""),
                )
                self._insert(rec, mark_dirty=False)
        self._loaded_files.append(path)

    def _ensure_loaded(self, hardware_id: str, op_kind: str) -> None:
        if self._root is None or self._is_single_file:
            return
        hw = _norm_tag(hardware_id, "hardware_id", path_safe=True)
        part = (hw, op_kind)
        if part in self._loaded_partitions:
            return
        self._loaded_partitions.add(part)
        target = self._root / hw / f"{op_kind}.csv"
        if target.is_file():
            self._load_csv_file(target, expected_op_kind=op_kind)

    def _insert(self, record: CalibrationRecord, *, mark_dirty: bool) -> None:
        key = (
            record.hardware_id,
            record.backend,
            record.op_kind,
            _sig_tuple(record.op_kind, record.signature),
        )
        pt_key = _point_tuple(record.op_kind, record.point)
        bucket = self._records.setdefault(key, {})
        bucket[pt_key] = record
        if mark_dirty:
            self._dirty_partitions.add((record.hardware_id, record.op_kind))

    def add(self, record: CalibrationRecord) -> None:
        """Insert or update a calibration record (upserts by canonical signature + sweep point)."""
        self._ensure_loaded(record.hardware_id, record.op_kind)
        self._insert(record, mark_dirty=True)

    def add_record(
        self,
        *,
        hardware_id: str,
        backend: str = "default",
        op_kind: str,
        signature: Mapping[str, Any],
        point: Mapping[str, Any],
        latency_ns: int,
        source: str = "",
        measured_at: str = "",
        notes: str = "",
    ) -> CalibrationRecord:
        """Convenience wrapper constructing and inserting a CalibrationRecord."""
        rec = CalibrationRecord(
            hardware_id=hardware_id,
            backend=backend,
            op_kind=op_kind,
            signature=dict(signature),
            point=dict(point),
            latency_ns=latency_ns,
            source=source,
            measured_at=measured_at,
            notes=notes,
        )
        self.add(rec)
        return rec

    def lookup_records(
        self,
        *,
        hardware_id: str,
        backend: str = "default",
        op_kind: str,
        signature: Mapping[str, Any],
    ) -> list[CalibrationRecord]:
        """Strictly look up all measured points for one (hardware_id, backend, op_kind, signature)."""
        hw = _norm_tag(hardware_id, "hardware_id", path_safe=True)
        be = _norm_tag(backend, "backend")
        if op_kind not in OP_SCHEMAS:
            raise ValueError(f"unsupported op_kind {op_kind!r}")
        self._ensure_loaded(hw, op_kind)
        canon_sig = canonicalize_signature(op_kind, signature)
        key = (hw, be, op_kind, _sig_tuple(op_kind, canon_sig))
        bucket = self._records.get(key)
        if not bucket:
            return []
        return [bucket[pt_k] for pt_k in sorted(bucket)]

    def lookup(
        self,
        *,
        hardware_id: str,
        backend: str = "default",
        op_kind: str,
        signature: Mapping[str, Any],
    ) -> list[list[Any]]:
        """Look up sorted operator calib_points ready for component params, or [] if absent."""
        recs = self.lookup_records(
            hardware_id=hardware_id, backend=backend, op_kind=op_kind, signature=signature
        )
        if not recs:
            return []
        axis_cols = OP_SCHEMAS[op_kind]["axis_cols"]
        return [[*(rec.point[c] for c in axis_cols), rec.latency_ns] for rec in recs]

    def has_point(
        self,
        *,
        hardware_id: str,
        backend: str = "default",
        op_kind: str,
        signature: Mapping[str, Any],
        point: Mapping[str, Any],
    ) -> bool:
        """Check whether a specific (signature, sweep point) is already cached."""
        hw = _norm_tag(hardware_id, "hardware_id", path_safe=True)
        be = _norm_tag(backend, "backend")
        self._ensure_loaded(hw, op_kind)
        canon_sig = canonicalize_signature(op_kind, signature)
        canon_pt = canonicalize_point(op_kind, point)
        key = (hw, be, op_kind, _sig_tuple(op_kind, canon_sig))
        bucket = self._records.get(key)
        return bool(bucket and _point_tuple(op_kind, canon_pt) in bucket)

    def all_records(self) -> list[CalibrationRecord]:
        """Return all currently loaded/in-memory records (if opened on a dir, loads all partitions)."""
        if self._root is not None and not self._is_single_file and self._root.is_dir():
            for hw_dir in sorted(self._root.iterdir()):
                if not hw_dir.is_dir():
                    continue
                for op_kind in OP_SCHEMAS:
                    self._ensure_loaded(hw_dir.name, op_kind)
        out: list[CalibrationRecord] = []
        for key in sorted(self._records):
            bucket = self._records[key]
            for pt_k in sorted(bucket):
                out.append(bucket[pt_k])
        return out

    def save(self, directory: str | Path) -> list[Path]:
        """Persist in-memory/dirty records into ``<directory>/<hardware_id>/<op_kind>.csv``.

        Preserves any pre-existing records on disk for other backends/shapes in the same CSV.
        """
        out_dir = Path(directory)
        partitions: dict[tuple[str, str], list[CalibrationRecord]] = {}
        for (hw, _be, kind, _sig), bucket in self._records.items():
            partitions.setdefault((hw, kind), []).extend(bucket.values())

        written: list[Path] = []
        for (hw, kind), mem_recs in sorted(partitions.items()):
            target = out_dir / hw / f"{kind}.csv"
            merged: dict[
                tuple[str, tuple[int | str, ...], tuple[int | str, ...]], CalibrationRecord
            ] = {}
            if target.is_file():
                existing = CalibrationStore(target)
                for rec in existing.all_records():
                    if rec.hardware_id == hw and rec.op_kind == kind:
                        mkey = (
                            rec.backend,
                            _sig_tuple(kind, rec.signature),
                            _point_tuple(kind, rec.point),
                        )
                        merged[mkey] = rec
            for rec in mem_recs:
                mkey = (
                    rec.backend,
                    _sig_tuple(kind, rec.signature),
                    _point_tuple(kind, rec.point),
                )
                merged[mkey] = rec
            target.parent.mkdir(parents=True, exist_ok=True)
            cols = csv_columns(kind)
            with target.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=cols)
                writer.writeheader()
                for mkey in sorted(merged):
                    writer.writerow(merged[mkey].to_csv_row())
            written.append(target)
        self._dirty_partitions.clear()
        return written

    def save_csv(self, path: str | Path, *, op_kind: str, hardware_id: str | None = None) -> Path:
        """Write records for a single op_kind to one flat CSV file."""
        if op_kind not in OP_SCHEMAS:
            raise ValueError(f"unsupported op_kind {op_kind!r}")
        hw_filter = (
            _norm_tag(hardware_id, "hardware_id", path_safe=True)
            if hardware_id is not None
            else None
        )
        rows = [
            rec
            for rec in self.all_records()
            if rec.op_kind == op_kind and (hw_filter is None or rec.hardware_id == hw_filter)
        ]
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        cols = csv_columns(op_kind)
        with target.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols)
            writer.writeheader()
            for rec in rows:
                writer.writerow(rec.to_csv_row())
        return target

    def summary(self) -> dict[str, Any]:
        """Summarize loaded/available records grouped by hardware_id -> op_kind -> backend."""
        tree: dict[str, dict[str, dict[str, int]]] = {}
        for rec in self.all_records():
            by_op = tree.setdefault(rec.hardware_id, {})
            by_be = by_op.setdefault(rec.op_kind, {})
            by_be[rec.backend] = by_be.get(rec.backend, 0) + 1
        return {
            "total_records": sum(
                c for by_op in tree.values() for by_be in by_op.values() for c in by_be.values()
            ),
            "by_hardware": tree,
        }


def operator_signature_from_params(
    op_kind: str, params: Mapping[str, Any], *, compute_keys: Mapping[str, str]
) -> dict[str, int | str]:
    """Extract canonical calibration signature from a derived operator param dict."""
    if op_kind == "gemm":
        return canonicalize_signature(
            "gemm",
            {
                "in_features": params["in_features"],
                "out_features": params["out_features"],
                "matrices": params["matrices"],
                "weight_bits": params["weight_bits"],
                "act_bits": params["act_bits"],
                "compute_key": compute_keys["compute_key"],
            },
        )
    if op_kind == "grouped_moe":
        return canonicalize_signature(
            "grouped_moe",
            {
                "hidden_size": params["hidden_size"],
                "moe_intermediate_size": params["moe_intermediate_size"],
                "num_experts": params["num_experts"],
                "top_k": params["top_k"],
                "shared_intermediate_size": params["shared_intermediate_size"],
                "matrices_per_expert": params["matrices_per_expert"],
                "weight_bits": params["weight_bits"],
                "act_bits": params["act_bits"],
                "compute_key": compute_keys["compute_key"],
                "routing_skew_bps": params["routing_skew_bps"],
            },
        )
    if op_kind == "gqa_attention":
        return canonicalize_signature(
            "gqa_attention",
            {
                "num_q_heads": params["num_q_heads"],
                "num_kv_heads": params["num_kv_heads"],
                "head_dim": params["head_dim"],
                "kv_bits": params["kv_bits"],
                "act_bits": params["act_bits"],
                "qk_compute_key": compute_keys["qk_compute_key"],
                "pv_compute_key": compute_keys["pv_compute_key"],
                "kv_budget": params["kv_budget"],
                "kv_stride": params["kv_stride"],
                "include_pv": params.get("include_pv", True),
            },
        )
    if op_kind == "linear_attn":
        return canonicalize_signature(
            "linear_attn",
            {
                "num_k_heads": params["num_k_heads"],
                "num_v_heads": params["num_v_heads"],
                "key_head_dim": params["key_head_dim"],
                "value_head_dim": params["value_head_dim"],
                "chunk_size": params["chunk_size"],
                "state_bits": params["state_bits"],
                "act_bits": params["act_bits"],
                "conv_kernel": params["conv_kernel"],
                "compute_key": compute_keys["compute_key"],
            },
        )
    if op_kind == "elementwise":
        return canonicalize_signature("elementwise", {"bytes_per_token": params["bytes_per_token"]})
    raise ValueError(f"unsupported op_kind {op_kind!r}")


def _single_layer_roofline_ns(
    op_kind: str,
    params: Mapping[str, Any],
    point: Sequence[Any],
    ref_compute_rate: int,
    ref_memory_rate: int,
) -> Fraction:
    """Compute exact 100% single-layer theoretical roofline solo time (ns) at one calib point."""
    if op_kind == "gemm":
        tokens = int(point[0])
        k_dim, n_dim, matrices = params["in_features"], params["out_features"], params["matrices"]
        w_bpe = pos_rational(params["weight_bits"]) / 8
        a_bpe = pos_rational(params["act_bits"]) / 8
        prec = pos_rational(params["precision_mult"])
        raw_c = Fraction(matrices * 2 * tokens * k_dim * n_dim) / prec
        raw_m = matrices * (k_dim * n_dim * w_bpe + tokens * (k_dim + n_dim) * a_bpe)
        return roofline_solo_ns(raw_c, raw_m, ref_compute_rate, ref_memory_rate)
    if op_kind == "grouped_moe":
        tokens = int(point[0])
        h = params["hidden_size"]
        mi = params["moe_intermediate_size"]
        si = params["shared_intermediate_size"]
        ne, tk = params["num_experts"], params["top_k"]
        mpe = params["matrices_per_expert"]
        skew = params["routing_skew_bps"]
        w_bpe = pos_rational(params["weight_bits"]) / 8
        a_bpe = pos_rational(params["act_bits"]) / 8
        prec = pos_rational(params["precision_mult"])
        active = _expected_active_experts(ne, tk, tokens, skew)
        raw_c = Fraction(mpe * 2 * tokens * h * (tk * mi + si)) / prec
        w_bytes = mpe * h * (active * mi + si) * w_bpe
        a_bytes = mpe * tokens * (tk * (h + mi) + (h + si if si else 0)) * a_bpe
        return roofline_solo_ns(raw_c, w_bytes + a_bytes, ref_compute_rate, ref_memory_rate)
    if op_kind == "gqa_attention":
        phase, tokens, kv_len = str(point[0]), int(point[1]), int(point[2])
        hq, hkv, dh = params["num_q_heads"], params["num_kv_heads"], params["head_dim"]
        kv_bpe = pos_rational(params["kv_bits"]) / 8
        a_bpe = pos_rational(params["act_bits"]) / 8
        include_pv = params.get("include_pv", True)
        tile_union = pos_rational(params.get("tile_union_factor", 1))
        inv_prec = Fraction(1) / pos_rational(params["qk_precision_mult"]) + (
            Fraction(1) / pos_rational(params["pv_precision_mult"]) if include_pv else Fraction(0)
        )
        kv_factor = 2 if include_pv else 1
        act_factor = 2 if include_pv else 1
        kv_budget = params.get("kv_budget", 0)
        kv_stride = params.get("kv_stride", 1)
        pref_budget = Fraction(kv_budget) * tile_union if kv_budget > 0 else Fraction(0)
        if phase == "decode":
            eff_kv = min(kv_len, kv_budget) if kv_budget > 0 else kv_len
            pairs = Fraction(tokens * eff_kv, kv_stride)
            kv_io = Fraction(tokens * eff_kv + tokens, kv_stride)
        else:
            cached = max(0, kv_len - tokens)
            pairs = _bounded_prefill_pairs(tokens, cached, pref_budget) / kv_stride
            kv_read = min(Fraction(kv_len), pref_budget) if pref_budget > 0 else Fraction(kv_len)
            kv_io = (kv_read + Fraction(tokens)) / kv_stride
        raw_c = Fraction(2 * hq * dh) * pairs * inv_prec
        raw_m = kv_factor * hkv * dh * kv_io * kv_bpe + act_factor * hq * dh * tokens * a_bpe
        return roofline_solo_ns(raw_c, raw_m, ref_compute_rate, ref_memory_rate)
    if op_kind == "linear_attn":
        phase, tokens = str(point[0]), int(point[1])
        hk, hv = params["num_k_heads"], params["num_v_heads"]
        dk, dv = params["key_head_dim"], params["value_head_dim"]
        chunk, conv = params["chunk_size"], params["conv_kernel"]
        s_bpe = pos_rational(params["state_bits"]) / 8
        a_bpe = pos_rational(params["act_bits"]) / 8
        prec = pos_rational(params["precision_mult"])
        state_elems = hv * dk * dv
        conv_w = 2 * hk * dk + hv * dv
        act_w = 2 * hk * dk + 2 * hv * dv
        if phase == "decode":
            flops = Fraction(tokens * (6 * state_elems + 2 * conv * conv_w))
            seqs = tokens
        else:
            c_eff = min(tokens, chunk)
            flops = Fraction(
                tokens * (4 * state_elems + 2 * hv * c_eff * (dk + dv) + 2 * conv * conv_w)
            )
            seqs = 1
        raw_c = flops / prec
        raw_m = 2 * seqs * state_elems * s_bpe + tokens * act_w * a_bpe
        return roofline_solo_ns(raw_c, raw_m, ref_compute_rate, ref_memory_rate)
    if op_kind == "elementwise":
        tokens = int(point[0])
        return roofline_solo_ns(
            Fraction(0), Fraction(tokens * params["bytes_per_token"]), 0, ref_memory_rate
        )
    raise ValueError(f"unsupported op_kind {op_kind!r}")


def evaluate_calibration_diagnostics(
    op_kind: str,
    params: Mapping[str, Any],
    calib_points: Sequence[Sequence[Any]],
    ref_compute_rate: int,
    ref_memory_rate: int,
) -> dict[str, Any]:
    """Diagnose empirical microbenchmark points against the 100%-efficiency single-layer Roofline.

    Mathematical Model:
        For each measured anchor ``p_i`` with per-layer measured time ``T_meas(p_i)`` and analytical
        100% single-layer lower bound ``T_roof(p_i) = _single_layer_roofline_ns(op_kind, params, p_i, ...)``,
        computes empirical hardware efficiency:

            eff_pct(p_i) = 100 * T_roof(p_i) / T_meas(p_i)   [%]

        Flags ``faster_than_roofline = True`` with a warning whenever any anchor achieves
        ``T_meas(p_i) < T_roof(p_i)`` (i.e. ``eff_pct > 100%``), signaling boost-clock overshoot,
        L2-cache weight hits, fused kernel compute reduction, or mismatched ``DeviceSpec``/``QuantPolicy``.

    Reference(s):
        Roofline efficiency diagnostic (Williams et al., 2009); InfraRig ``CALIBRATION`` workflow.

    Applicability:
        Sanity verification immediately when injecting CSV measurements via ``derive_layer_params()``.

    Simplifications & Omissions:
        - Assumes nominal boost-free ``DeviceSpec`` peak rates as the 100% ceiling; hardware running
          above base TDP boost clocks or benefitting from cross-iteration L2 weight reuse can legitimately
          exceed ``100%`` slightly on small shapes.
    """
    ratios: list[float] = []
    faster_points: list[list[Any]] = []
    for row in calib_points:
        meas_ns = int(row[-1])
        roof_ns = _single_layer_roofline_ns(
            op_kind, params, row[:-1], ref_compute_rate, ref_memory_rate
        )
        if roof_ns > 0:
            eff_pct = float(roof_ns * 100 / meas_ns)
            ratios.append(eff_pct)
            if meas_ns < roof_ns:
                faster_points.append(list(row))
    diag: dict[str, Any] = {
        "points": len(calib_points),
        "min_roofline_eff_pct": round(min(ratios), 2) if ratios else None,
        "max_roofline_eff_pct": round(max(ratios), 2) if ratios else None,
        "faster_than_roofline": bool(faster_points),
    }
    if faster_points:
        diag["warning"] = (
            f"{len(faster_points)}/{len(calib_points)} measured point(s) are faster than nominal "
            f"100% roofline (max {diag['max_roofline_eff_pct']}%): verify DeviceSpec peak rate, "
            f"boost clock, or QuantPolicy precision."
        )
    return diag


@dataclass(frozen=True)
class BenchTask:
    """One single-layer microbenchmark measurement task."""

    task_id: str
    hardware_id: str
    backend: str
    op_kind: str
    op_roles: tuple[str, ...]
    signature: dict[str, int | str]
    point: dict[str, int | str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "hardware_id": self.hardware_id,
            "backend": self.backend,
            "op_kind": self.op_kind,
            "op_roles": list(self.op_roles),
            "signature": dict(self.signature),
            "point": dict(self.point),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchTask:
        return cls(
            task_id=str(data["task_id"]),
            hardware_id=_norm_tag(data["hardware_id"], "hardware_id", path_safe=True),
            backend=_norm_tag(data.get("backend", "default"), "backend"),
            op_kind=str(data["op_kind"]),
            op_roles=tuple(str(r) for r in data.get("op_roles", ())),
            signature=canonicalize_signature(data["op_kind"], data["signature"]),
            point=canonicalize_point(data["op_kind"], data["point"]),
        )


@dataclass(frozen=True)
class BenchPlan:
    """Deduplicated, JSON-serializable microbenchmark plan for a model + hardware configuration."""

    hardware_id: str
    backend: str
    tasks: tuple[BenchTask, ...]
    skipped_cached: int = 0
    unique_operators: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "hardware_id": self.hardware_id,
            "backend": self.backend,
            "unique_operators": self.unique_operators,
            "skipped_cached": self.skipped_cached,
            "tasks": [t.to_dict() for t in self.tasks],
        }

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: str | Path) -> BenchPlan:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            hardware_id=_norm_tag(data["hardware_id"], "hardware_id", path_safe=True),
            backend=_norm_tag(data.get("backend", "default"), "backend"),
            tasks=tuple(BenchTask.from_dict(t) for t in data.get("tasks", ())),
            skipped_cached=int(data.get("skipped_cached", 0)),
            unique_operators=int(data.get("unique_operators", 0)),
        )


def _sweep_points_for(
    op_kind: str,
    roles: tuple[str, ...],
    token_grid: Sequence[int],
    decode_token_grid: Sequence[int],
    kv_len_grid: Sequence[int],
) -> list[dict[str, int | str]]:
    if op_kind == "gemm":
        grid = decode_token_grid if roles == ("lm_head",) else token_grid
        return [{"tokens": int(t)} for t in grid]
    if op_kind in ("grouped_moe", "elementwise"):
        return [{"tokens": int(t)} for t in token_grid]
    if op_kind == "linear_attn":
        pts = [{"phase": "prefill", "tokens": int(t)} for t in token_grid]
        pts.extend({"phase": "decode", "tokens": int(t)} for t in decode_token_grid)
        return pts
    if op_kind == "gqa_attention":
        pts: list[dict[str, int | str]] = []
        pref_q = [int(t) for t in token_grid if int(t) >= 32] or [int(t) for t in token_grid]
        for q in pref_q:
            matched_kv = [int(kv) for kv in kv_len_grid if int(kv) >= q]
            if not matched_kv:
                matched_kv = [q]
            for kv in matched_kv:
                pts.append({"phase": "prefill", "tokens": q, "kv_len": kv})
        for d in decode_token_grid:
            for kv in kv_len_grid:
                pts.append({"phase": "decode", "tokens": int(d), "kv_len": int(kv)})
        return pts
    raise ValueError(f"unsupported op_kind {op_kind!r}")


def build_bench_plan(
    arch,
    device,
    quant=None,
    parallel=None,
    *,
    hardware_id: str,
    backend: str = "default",
    existing: CalibrationStore | str | Path | None = None,
    token_grid: Sequence[int] = DEFAULT_TOKEN_GRID,
    decode_token_grid: Sequence[int] = DEFAULT_DECODE_TOKEN_GRID,
    kv_len_grid: Sequence[int] = DEFAULT_KV_LEN_GRID,
    include_ops: Sequence[str] | None = None,
    routing_skew_bps: int = 0,
) -> BenchPlan:
    """Extract a deduplicated single-layer microbenchmark plan for a model on one device.

    Automatically skips points already present in ``existing`` (incremental calibration).
    """
    from .arch import ParallelSpec, derive_operator_specs
    from .quant import QuantPolicy

    hw = _norm_tag(hardware_id, "hardware_id", path_safe=True)
    be = _norm_tag(backend, "backend")
    q_pol = QuantPolicy() if quant is None else quant
    p_spec = ParallelSpec() if parallel is None else parallel
    store = CalibrationStore.open(existing) if isinstance(existing, (str, Path)) else existing

    specs = derive_operator_specs(arch, device, q_pol, p_spec, routing_skew_bps=routing_skew_bps)
    allowed = set(include_ops) if include_ops is not None else None

    # Deduplicate by (op_kind, canonical_sig_tuple)
    unique_ops: dict[
        tuple[str, tuple[int | str, ...]], tuple[str, dict[str, int | str], list[str]]
    ] = {}
    for role, (op_kind, _params, sig, _unit_name) in specs.items():
        if allowed is not None and role not in allowed and op_kind not in allowed:
            continue
        ukey = (op_kind, _sig_tuple(op_kind, sig))
        if ukey not in unique_ops:
            unique_ops[ukey] = (op_kind, sig, [role])
        else:
            unique_ops[ukey][2].append(role)

    tasks: list[BenchTask] = []
    skipped = 0
    idx = 0
    for op_kind, sig, roles_list in unique_ops.values():
        roles = tuple(roles_list)
        for pt in _sweep_points_for(op_kind, roles, token_grid, decode_token_grid, kv_len_grid):
            if store is not None and store.has_point(
                hardware_id=hw, backend=be, op_kind=op_kind, signature=sig, point=pt
            ):
                skipped += 1
                continue
            idx += 1
            tasks.append(
                BenchTask(
                    task_id=f"{op_kind}:{roles[0]}:{idx}",
                    hardware_id=hw,
                    backend=be,
                    op_kind=op_kind,
                    op_roles=roles,
                    signature=sig,
                    point=pt,
                )
            )
    return BenchPlan(
        hardware_id=hw,
        backend=be,
        tasks=tuple(tasks),
        skipped_cached=skipped,
        unique_operators=len(unique_ops),
    )


BenchRunner = Callable[[BenchTask], int | float | None]


@dataclass
class BenchRunResult:
    """Summary of executing a BenchPlan through a microbenchmark runner."""

    store: CalibrationStore
    measured_count: int = 0
    skipped_count: int = 0
    skipped_tasks: list[str] = field(default_factory=list)
    saved_files: list[Path] = field(default_factory=list)


def run_microbench(
    plan: BenchPlan,
    runner: BenchRunner,
    *,
    store: CalibrationStore | None = None,
    save_dir: str | Path | None = None,
    source: str = "microbench",
    notes: str = "",
) -> BenchRunResult:
    """Execute a BenchPlan using any callable runner and store/persist measured latencies."""
    target_store = CalibrationStore() if store is None else store
    timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    result = BenchRunResult(store=target_store)
    for task in plan.tasks:
        measured = runner(task)
        if measured is None:
            result.skipped_count += 1
            result.skipped_tasks.append(task.task_id)
            continue
        latency_ns = int(round(float(measured)))
        if latency_ns < 1:
            raise ValueError(
                f"runner returned non-positive latency_ns={measured!r} for {task.task_id}"
            )
        target_store.add_record(
            hardware_id=task.hardware_id,
            backend=task.backend,
            op_kind=task.op_kind,
            signature=task.signature,
            point=task.point,
            latency_ns=latency_ns,
            source=source,
            measured_at=timestamp,
            notes=notes,
        )
        result.measured_count += 1
    if save_dir is not None and result.measured_count > 0:
        result.saved_files = target_store.save(save_dir)
    return result


def make_pytorch_runner(*, device: str = "cuda", warmup: int = 10, iters: int = 50) -> BenchRunner:
    """Build an optional PyTorch single-layer microbenchmark runner (lazy-imports ``torch``).

    Mathematical Model:
        Executes ``warmup`` warm iterations + ``iters`` timed iterations using ``torch.cuda.Event``
        (on CUDA devices, scaled to integer ns) or ``time.perf_counter_ns`` (on CPU) and reports
        ``median(samples_ns)`` for each synthetic single-layer operator workload:
        - ``gemm``: ``matrices`` separate ``torch.mm((tokens, K), (K, N))`` passes.
        - ``gqa_attention``: dense causal (prefill) or non-causal (decode) ``scaled_dot_product_attention``
          over effective sequence span ``eff_kv = min(kv_len, kv_budget)`` (when ``kv_stride == 1``).
        - ``grouped_moe``: runs ``active = round(E_active)`` balanced ``torch.mm((ceil(tokens*top_k/active), H),
          (H, I_moe))`` loops per matrix (plus optional shared expert), mimicking expected occupancy.
        - ``elementwise``: mirrors total byte traffic via half-read / half-write ``dst.copy_(src)``.
        Returns ``None`` (clean skip) for FP4/FP8/INT8/mixed-precision/``linear_attn``/compressed indexer
        kernels so domain-specific runners (e.g. FlashInfer/SGLang/vLLM kernels) can fill those entries.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` & ``WORKSPACE.md`` microbenchmark runner protocol.

    Applicability:
        Quick zero-dependency-on-framework baseline kernel timing for native FP16/BF16/FP32 operators.

    Simplifications & Omissions:
        - **MoE proxy**: uses balanced sequential ``torch.mm`` across ``active`` buckets rather than
          a single fused CUTLASS/Triton grouped GEMM kernel (overestimates launch count and omits tail imbalance).
        - **Attention proxy**: executes contiguous PyTorch SDPA without PagedAttention KV gather tables.
        - **Timing isolation**: measures solo single-stream kernel/dispatch median inside ``torch.inference_mode()``,
          excluding host continuous-batching scheduler overhead and multi-stream hardware contention.
    """
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError(
            "make_pytorch_runner() requires PyTorch; install torch or pass a custom runner callable"
        ) from exc

    dev = torch.device(device)
    is_cuda = dev.type == "cuda"

    def _torch_dtype(bits: str, compute_key: str):
        if bits == "16":
            return torch.bfloat16 if "bf16" in compute_key else torch.float16
        if bits == "32":
            return torch.float32
        return None

    def _time_fn(fn: Callable[[], Any]) -> int:
        with torch.inference_mode():
            for _ in range(warmup):
                fn()
            if is_cuda:
                torch.cuda.synchronize(dev)
                samples_ns: list[float] = []
                for _ in range(iters):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    fn()
                    end.record()
                    torch.cuda.synchronize(dev)
                    samples_ns.append(start.elapsed_time(end) * 1e6)
            else:
                samples_ns = []
                for _ in range(iters):
                    t0 = time.perf_counter_ns()
                    fn()
                    samples_ns.append(float(time.perf_counter_ns() - t0))
        return max(1, int(round(statistics.median(samples_ns))))

    def runner(task: BenchTask) -> int | None:
        sig = task.signature
        pt = task.point
        if task.op_kind == "gemm":
            if sig["weight_bits"] != sig["act_bits"]:
                return None
            dt = _torch_dtype(str(sig["weight_bits"]), str(sig["compute_key"]))
            if dt is None:
                return None
            tokens = int(pt["tokens"])
            k_dim, n_dim, matrices = (
                int(sig["in_features"]),
                int(sig["out_features"]),
                int(sig["matrices"]),
            )
            x = torch.randn((tokens, k_dim), device=dev, dtype=dt)
            ws = [torch.randn((k_dim, n_dim), device=dev, dtype=dt) for _ in range(matrices)]
            return _time_fn(lambda: [torch.mm(x, w) for w in ws])

        if task.op_kind == "gqa_attention":
            if (
                sig["kv_bits"] != sig["act_bits"]
                or int(sig["kv_stride"]) != 1
                or int(sig.get("include_pv", 1)) == 0
            ):
                return None
            dt = _torch_dtype(str(sig["act_bits"]), str(sig["qk_compute_key"]))
            if dt is None:
                return None
            phase = str(pt["phase"])
            tokens, kv_len = int(pt["tokens"]), int(pt["kv_len"])
            hq, hkv, dh = int(sig["num_q_heads"]), int(sig["num_kv_heads"]), int(sig["head_dim"])
            budget = int(sig["kv_budget"])
            eff_kv = min(kv_len, budget) if budget > 0 else kv_len
            if phase == "decode":
                q = torch.randn((tokens, hq, 1, dh), device=dev, dtype=dt)
                k = torch.randn((tokens, hkv, eff_kv, dh), device=dev, dtype=dt)
                v = torch.randn((tokens, hkv, eff_kv, dh), device=dev, dtype=dt)
                is_causal = False
            else:
                q = torch.randn((1, hq, tokens, dh), device=dev, dtype=dt)
                k = torch.randn((1, hkv, eff_kv, dh), device=dev, dtype=dt)
                v = torch.randn((1, hkv, eff_kv, dh), device=dev, dtype=dt)
                is_causal = True
            return _time_fn(
                lambda: F.scaled_dot_product_attention(
                    q, k, v, is_causal=is_causal, enable_gqa=(hq != hkv)
                )
            )

        if task.op_kind == "grouped_moe":
            if sig["weight_bits"] != sig["act_bits"]:
                return None
            dt = _torch_dtype(str(sig["weight_bits"]), str(sig["compute_key"]))
            if dt is None:
                return None
            tokens = int(pt["tokens"])
            h = int(sig["hidden_size"])
            mi = int(sig["moe_intermediate_size"])
            si = int(sig["shared_intermediate_size"])
            ne, tk = int(sig["num_experts"]), int(sig["top_k"])
            mpe = int(sig["matrices_per_expert"])
            skew = int(sig["routing_skew_bps"])
            active = max(1, int(round(float(_expected_active_experts(ne, tk, tokens, skew)))))
            tok_per_exp = max(1, int(math.ceil(tokens * tk / active)))
            xs = [torch.randn((tok_per_exp, h), device=dev, dtype=dt) for _ in range(active)]
            ws = [torch.randn((h, mi), device=dev, dtype=dt) for _ in range(active)]
            sh_x = torch.randn((tokens, h), device=dev, dtype=dt) if si > 0 else None
            sh_w = torch.randn((h, si), device=dev, dtype=dt) if si > 0 else None

            def run_moe():
                for _ in range(mpe):
                    for xe, we in zip(xs, ws):
                        torch.mm(xe, we)
                    if sh_x is not None and sh_w is not None:
                        torch.mm(sh_x, sh_w)

            return _time_fn(run_moe)

        if task.op_kind == "elementwise":
            tokens = int(pt["tokens"])
            bpt = int(sig["bytes_per_token"])
            # Copy half bytes read + half bytes written ~= bytes_per_token total traffic
            n_elems = max(1, (tokens * bpt) // 4)
            src = torch.empty((n_elems,), device=dev, dtype=torch.float16)
            dst = torch.empty_like(src)
            return _time_fn(lambda: dst.copy_(src))

        return None

    return runner


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m infrarig.library.calibration",
        description="Inspect or execute InfraRig operator microbenchmark calibration plans.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inspect = sub.add_parser("inspect", help="Summarize a calibration CSV directory or file.")
    p_inspect.add_argument("path", help="Calibration directory or CSV file.")

    p_run = sub.add_parser("run", help="Run a saved BenchPlan JSON and save CSV calibration data.")
    p_run.add_argument("plan", help="Path to saved BenchPlan JSON.")
    p_run.add_argument("--out", required=True, help="Output calibration store directory.")
    p_run.add_argument("--runner", choices=("pytorch",), default="pytorch")
    p_run.add_argument("--device", default="cuda")
    p_run.add_argument("--warmup", type=int, default=10)
    p_run.add_argument("--iters", type=int, default=50)
    p_run.add_argument("--source", default="pytorch_microbench")
    p_run.add_argument("--notes", default="")

    args = parser.parse_args(argv)
    if args.cmd == "inspect":
        store = CalibrationStore.open(args.path)
        print(json.dumps(store.summary(), indent=2))
        return 0
    if args.cmd == "run":
        plan = BenchPlan.load(args.plan)
        runner = make_pytorch_runner(device=args.device, warmup=args.warmup, iters=args.iters)
        res = run_microbench(
            plan,
            runner,
            save_dir=args.out,
            source=args.source,
            notes=args.notes,
        )
        print(
            json.dumps(
                {
                    "hardware_id": plan.hardware_id,
                    "backend": plan.backend,
                    "measured": res.measured_count,
                    "skipped": res.skipped_count,
                    "saved_files": [str(p) for p in res.saved_files],
                },
                indent=2,
            )
        )
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
