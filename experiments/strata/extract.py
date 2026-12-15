"""Rebuild experiments/strata/data/observations.json from a local ai-systems-cookbook checkout."""

import argparse
import csv
import io
import json
import re
import sqlite3
from bisect import bisect_right
from collections import Counter
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from infragym import Span
from infragym.analysis import summarize

PROFILE = "work/nemotron-profile-analysis"
REPORT = "docs/NEMOTRON_HOST_PREFETCH_PROFILE.md"
DESTINATION = Path(__file__).resolve().parent / "data" / "observations.json"
COPY_BYTES = 1_548_288
SCOPES = {"demand_copy_submit": "demand", "prefetch_submit": "prefetch"}


def _units(value, factor=1_000_000):
    scaled = Decimal(value) * factor
    if not scaled.is_finite() or scaled < 0 or scaled != int(scaled):
        raise ValueError("expected nonnegative integral ns or bytes")
    return int(scaled)


def _step(row):
    forward = _units(row["forward_ms"])
    parts = {
        k: _units(row[f"gpu_{k}_ms"])
        for k in ("kernel_only", "h2d_only", "kernel_h2d", "other_only", "no_cuda_activity")
    }
    if sum(parts.values()) != forward or forward != int(row["nsys_end_ns"]) - int(
        row["nsys_start_ns"]
    ):
        raise ValueError("GPU occupancy buckets do not partition the forward interval")
    return {
        "position": int(row["position"]),
        "forward_ns": forward,
        "kernel_ns": parts["kernel_only"] + parts["kernel_h2d"],
        "h2d_ns": parts["h2d_only"] + parts["kernel_h2d"],
        "overlap_ns": parts["kernel_h2d"],
        "layers": [[0, 0] for _ in range(40)],
    }


def _intervals(rows):
    """Return a containment lookup on ordered half-open NVTX ranges."""
    if any(a >= b or (i and rows[i - 1][1] > a) for i, (a, b, *_) in enumerate(rows)):
        raise ValueError("unexpected empty or overlapping NVTX ranges")
    starts = [r[0] for r in rows]

    def lookup(t):
        i = bisect_right(starts, t) - 1
        return rows[i] if i >= 0 and t < rows[i][1] else None

    return lookup


def _measure(db, rows, steps):
    markers = db.execute(
        "SELECT start,end,globalTid,text FROM NVTX_EVENTS "
        "WHERE text LIKE 'decode pos=%' AND end IS NOT NULL ORDER BY start"
    ).fetchall()
    if not markers or len(markers) != len(rows):
        raise ValueError("token count mismatch")
    tid = markers[0][2]
    for (a, b, thread, label), row in zip(markers, rows):
        if (a, b, thread, label) != (
            int(row["nsys_start_ns"]),
            int(row["nsys_end_ns"]),
            tid,
            f"decode pos={row['position']} id={row['input_id']}",
        ):
            raise ValueError("token CSV and Nsight session differ")
    token_at = _intervals([(a, b, i) for i, (a, b, *_) in enumerate(markers)])
    layers = []
    for a, b, text in db.execute(
        "SELECT start,end,text FROM NVTX_EVENTS WHERE globalTid=? "
        "AND text LIKE 'layer=% kind=moe moe=%' ORDER BY start",
        (tid,),
    ):
        window = token_at(a)
        layer = int(text.rsplit("=", 1)[1])
        if not window or b > window[1] or (window[2], layer) != divmod(len(layers), 40):
            raise ValueError("MoE layers must be ordered and contained in one token")
        layers.append((a, b, window[2], layer))
    if len(layers) != 40 * len(rows):
        raise ValueError("expected 40 MoE layers per forward")
    layer_at = _intervals(layers)
    scopes = []
    totals = {(i, k): Counter() for i in range(len(rows)) for k in SCOPES}
    for a, b, scope in db.execute(
        "SELECT start,end,text FROM NVTX_EVENTS WHERE globalTid=? "
        "AND text IN ('demand_copy_submit','prefetch_submit') ORDER BY start",
        (tid,),
    ):
        layer = layer_at(a)
        if not layer or b > layer[1]:
            raise ValueError("host submit scope escaped the MoE layer")
        _, _, i, index = layer
        scopes.append((a, b, i, index, scope))
        totals[i, scope]["host_ns"] += b - a
    scope_at = _intervals(scopes)

    # Join within the process, attribute by host API entry, and keep the whole
    # GPU event even if it ran after the host submit range had ended.
    seen = set()
    copies = [{phase: [] for phase in SCOPES.values()} for _ in rows]
    for a, b, cid, size, start, end, api in db.execute(
        """SELECT r.start,r.end,r.correlationId,m.bytes,m.start,m.end,s.value
           FROM CUPTI_ACTIVITY_KIND_MEMCPY m JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
             ON r.correlationId=m.correlationId AND (r.globalTid & -16777216)=m.globalPid
           JOIN StringIds s ON s.id=r.nameId
           WHERE m.copyKind=1 AND r.globalTid=? AND r.start>=? AND r.start<?""",
        (tid, markers[0][0], markers[-1][1]),
    ):
        scope = scope_at(a)
        if not scope:
            if size == COPY_BYTES:
                raise ValueError("expert-sized H2D outside a named submit scope")
            continue
        _, limit, i, index, key = scope
        if (
            cid in seen
            or size != COPY_BYTES
            or not api.startswith("cudaMemcpyAsync")
            or not a <= b <= limit
            or not a <= start < end <= markers[i][1]
        ):
            raise ValueError("ambiguous or unexpected expert transfer")
        seen.add(cid)
        copies[i][SCOPES[key]].append(Span(f"copy:{i}:transfer:{cid}", start, end, "COMPLETED"))
        steps[i]["layers"][index][int(key == "prefetch_submit")] += 1
        totals[i, key].update(count=1, bytes=size, gpu_ns=end - start, api_ns=b - a)
    for i, (begin, finish, *_) in enumerate(markers):
        kernels = db.execute(
            "SELECT start,end FROM CUPTI_ACTIVITY_KIND_KERNEL "
            "WHERE globalPid=? AND end>? AND start<?",
            (tid & -16777216, begin, finish),
        )
        spans = [
            Span(f"gpu:{i}:compute:{j}", max(a, begin), min(b, finish), "COMPLETED")
            for j, (a, b) in enumerate(kernels)
        ]
        report = summarize(spans + copies[i]["prefetch"] + copies[i]["demand"])
        if (
            report["busy_ns"]["compute"] != steps[i]["kernel_ns"]
            or report["overlap_ns"] > steps[i]["overlap_ns"]
        ):
            raise ValueError(f"kernel union or H2D overlap mismatch at step {i}")
        steps[i]["expert_overlap_ns"] = int(report["overlap_ns"])
        steps[i]["overlap_by_scope_ns"] = {
            phase: int(summarize(spans + subset)["overlap_ns"]) if subset else 0
            for phase, subset in copies[i].items()
        }
    return totals


def tokens(rows, sqlite_bytes):
    """Read an in-memory copy only. No archive members are written to disk."""
    steps = [_step(row) for row in rows]
    with closing(sqlite3.connect(":memory:")) as db:
        db.deserialize(sqlite_bytes)
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        totals = _measure(db, rows, steps)
    for i, (step, row) in enumerate(zip(steps, rows)):
        for key, name in SCOPES.items():
            measured = {
                "host_ns": _units(row[f"host_{key}_ms"]),
                "api_ns": _units(row[f"host_memcpy_api_{key}_ms"]),
                "bytes": _units(row[f"h2d_{key}_mib"], 1 << 20),
                "count": int(row[f"h2d_{key}_count"]),
                "gpu_ns": _units(row[f"h2d_{key}_gpu_sum_ms"]),
            }
            if any(totals[i, key][k] != n for k, n in measured.items()):
                raise ValueError(f"Nsight totals disagree with {name} token summary")
            measured["no_cuda_ns"] = _units(row[f"no_cuda_activity_during_{key}_ms"])
            if max(measured["no_cuda_ns"], measured["api_ns"]) > measured["host_ns"]:
                raise ValueError("invalid host scope decomposition")
            step[name] = measured
        if any(d % 2 or p not in (0, 2) for d, p in step["layers"]) or step["layers"][-1][1]:
            raise ValueError("expected paired copies and a prefetch budget of one")
    return steps


def extract(root: Path):
    sources = []

    def read(path):
        data = (root / path).read_bytes()
        sources.append({"path": path, "sha256": sha256(data).hexdigest()})
        return data

    report = read(REPORT).decode("utf-8-sig")
    binary = re.search(r"strata-nemotron-ready-timeline.exe`，SHA-256 为 `([0-9a-f]{64})`", report)
    if not binary or not all(
        s in report for s in ("63563c17", "e42e7736", "`r=4`", "预取预算 1", "44 GiB")
    ):
        raise ValueError("profile configuration differs from the documented experiment")
    runs = {}
    baseline = None
    for version, role in [("v1", "fit"), ("v2", "holdout")]:
        stem = f"host-stage-etw-{version}"
        csv_name = f"{stem}-analysis-tokens.csv"
        database = f"decode-profile-{stem}-r4-b1-both.sqlite"
        corr = f"{stem}-fault-correlation.json"
        names = [csv_name, database] + ([corr] if version == "v2" else [])
        with ZipFile(io.BytesIO(read(f"{PROFILE}/{stem}-analysis.zip"))) as archive:
            members = {k: archive.read(k) for k in names}
        sources[-1]["member_sha256"] = {k: sha256(v).hexdigest() for k, v in members.items()}
        rows = list(csv.DictReader(io.StringIO(members[csv_name].decode("utf-8-sig"))))
        if [int(r["position"]) for r in rows] != list(range(40, 79)):
            raise ValueError("expected decode positions 40 through 78")
        ids = [r["input_id"] for r in rows]
        if baseline is not None and baseline != ids:
            raise ValueError("fixed input differs between sessions")
        baseline = ids
        raw = read(f"{PROFILE}/{stem}-correlated.json") if version == "v1" else members[corr]
        etw = json.loads(raw.decode("utf-8-sig"), parse_float=Decimal)
        if etw["tokens"] != len(rows) or bool(etw["switch_events"]) != (version == "v1"):
            raise ValueError("unexpected ETW coverage")
        faults = etw["model_hard_faults"]
        # The exported correlation means contain floating point roundoff.
        # Reconstruct the total once and round to the nearest ns, never per step.
        off = None
        if etw["switch_events"]:
            off = {
                name: round(
                    etw["scopes"][key]["off_cpu_during_model_hard_fault_ms_per_token"]
                    * len(rows)
                    * 1_000_000
                )
                for key, name in SCOPES.items()
            }
        runs[version] = {
            "role": role,
            "hard_faults": faults["count"],
            "hard_fault_bytes": faults["bytes"],
            "off_cpu_fault_ns": off,
            "tokens": tokens(rows, members[database]),
        }
    return {
        "schema": 1,
        "config": {
            "hardware": "RTX 5090 D",
            "host": "Windows 11",
            "working_set_gib": 44,
            "model": "Nemotron 3.5 Super 120B-A12B NVFP4 GGUF",
            "engine": "Strata",
            "instrumentation_commit": "63563c17",
            "implementation_commit": "e42e7736f2d2a3bdad5d2a2a4205f14b5ff1ba07",
            "binary_sha256": binary.group(1),
            "single_request": True,
            "mtp": False,
            "r": 4,
            "budget": 1,
            "completion_events": True,
            "pinned_slots": 8,
            "expert_slots_per_layer": 184,
            "moe_layers": 40,
            "copy_bytes": COPY_BYTES,
            "copies_per_expert": 2,
        },
        "sources": sources,
        "extraction": {
            "tool": "experiments/strata/extract.py",
            "expert_overlap_ns": "Intersection of same-process kernel union and only the expert H2D intervals joined to the two submit scopes. Clipped to the forward interval.",
            "overlap_by_scope_ns": "Separate intersections by issuer. For the combined result always use expert_overlap_ns.",
            "forward_ns": "NVTX single-token forward, fixed matched inputs. Not serving throughput.",
            "layers": "MoE index 0..39. Each pair counts demand and next-layer prefetch H2D events, attributed by issuing runtime API start. Two copies per expert.",
            "scope": "demand_copy_submit / prefetch_submit host_ns includes api_ns (cudaMemcpyAsync). no_cuda_ns is the part without observed process GPU activity. gpu_ns sums H2D event durations joined by PID and correlationId.",
            "overlap_ns": "Intersection of kernel and all H2D interval unions inside forward, including non-expert copies. Both kernel_ns and h2d_ns include this intersection.",
            "off_cpu_fault_ns": "Whole-run sum of same-thread off-CPU time overlapping model-file hard faults within each submit scope, reconstructed from ETW means. Subset of host_ns. UTC alignment uncertainty uncalibrated. No v2 switch data.",
            "limitation": "Cache state and instrumentation differ. v2 adds memory events and CPU stacks. Same inputs do not imply identical routing, workload or a controlled intervention.",
        },
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cookbook_root", type=Path)
    args = parser.parse_args()
    data = extract(args.cookbook_root)
    text = json.dumps(data, indent=2)
    # Keep the forty layer pairs on one line per token for readable diffs.
    text = re.sub(
        r'"layers": (\[[\s\[\],0-9]+\])', lambda m: '"layers": ' + "".join(m[1].split()), text
    )
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(text + "\n", encoding="utf-8", newline="\n")
    print("Wrote experiments/strata/data/observations.json")


if __name__ == "__main__":
    main()
