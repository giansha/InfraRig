"""Post-reveal probes. Never update the first forecast or score with these samples.

Mathematical Model:
    For ordered node intervals [s_i,e_i], separate busy=sum(e_i-s_i),
    gaps=sum(s_{i+1}-e_i) and residual=event-(e_last-s_first).
    Diagnostic node time is one graph event divided by 64. Graph ids
    6*v+3*l+j encode variant v, load l and log2(M/4)=j. Id 18 is empty.
    Cross-device shared sensitivity = ceil(groups/36) * wavefronts/group
    / 1.98 GHz. Clock-normalized graph time = median(node_ns * GHz) /
    1.98. This intentionally scales dispatch too, for diagnosis only.
Reference(s):
    PROTOCOL.md, benchmark.cu at 7269664, CUDA clock64 and Nsight Systems
    CUPTI_ACTIVITY_KIND_KERNEL (2026.6.1). See diagnostic.cu for controls.
Applicability:
    One-stream T6 graphs with 64 distinct nodes. Diagnostics only.
Simplifications & Omissions:
    Traces perturb timing. Clock probes bracket the graph; attribution
    requires new observations. Scatter in a recorded event cannot be
    recovered from the historical timing alone.
"""

from pathlib import Path
from hashlib import sha256
from statistics import median, harmonic_mean
from itertools import groupby
import csv
import json
import sqlite3
from .reveal import frozen, score

ROOT = Path(__file__).parent


def prepare(path, phase=False):
    """Reuse frozen kernel, allocation and correctness checks without editing benchmark.cu."""
    raw = (ROOT / "benchmark.cu").read_bytes().replace(b"\r\n", b"\n")
    expected = json.loads((ROOT / "frozen.json").read_text())["data"]["sources"]["benchmark.cu"]
    if sha256(raw).hexdigest() != expected:
        raise ValueError("unexpected baseline")
    prefix = raw.decode().split("int main(")[0]
    header, setup = prefix.split("template<int M>\nvoid setup(")
    setup = "template<int M, int V=0>\nvoid setup(" + setup
    launch = next(line for line in setup.splitlines() if "product<M><<<" in line)
    setup = setup.replace(
        launch,
        "        if constexpr(V==0) "
        + launch.strip()
        + "\n        else "
        + launch.strip().replace("product<M>", "staged<M,V==2>"),
    )
    variants, runner = (ROOT / "diagnostic.cu").read_text().split("void prepare(")
    if phase:
        variants, main = (ROOT / "phase.cu").read_text().split("int main()")
        setup = setup.replace("staged<M,V==2>", "phases<M>")
        runner = runner.split("    setup<4,2>")[0] + "}\nint main()" + main
    path.write_text(header + variants + setup + "void prepare(" + runner, encoding="utf8")


def matched_rows(path):
    """Link every event to one correlation id. Skip 3 correctness and 18 warm graphs."""
    from contextlib import closing

    with closing(
        sqlite3.connect(path.with_suffix(".sqlite").as_uri() + "?mode=ro", uri=True)
    ) as conn:
        rows = conn.execute(
            "SELECT correlationId,blockY,start,end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
        ).fetchall()
    groups = [list(g) for _, g in groupby(rows, key=lambda row: row[0])]
    raw = path.with_suffix(".txt").read_text().splitlines()[1:]
    if (
        len(groups) != 84
        or len(raw) != 63
        or len({g[0][0] for g in groups}) != 84
        or any(len(g) != 64 or len({r[1] for r in g}) != 1 for g in groups)
    ):
        raise ValueError("unexpected graph trace")
    samples = []
    for index, (line, g) in enumerate(zip(raw, groups[21:], strict=True)):
        round_id, m, elapsed = line.split()
        if (
            int(round_id) != index // 3
            or int(m) != g[0][1]
            or int(m) != 4 << ((index + index // 3) % 3)
        ):
            raise ValueError("graph order mismatch")
        spans = [b - a for _, _, a, b in g]
        gaps = [v[2] - u[3] for u, v in zip(g, g[1:])]
        if min(spans) <= 0 or min(gaps) < 0:
            raise ValueError("invalid intervals")
        envelope = g[-1][3] - g[0][2]
        samples.append(
            dict(
                round=int(round_id),
                m=int(m),
                event=float(elapsed),
                body=median(spans),
                busy=sum(spans) / 64,
                gap=sum(gaps) / 64,
                residual=float(elapsed) - envelope / 64,
            )
        )
    return samples


def matched(path):
    """Summarize the per-graph matched rows by tile height."""
    samples = matched_rows(path)
    fields = ("event", "body", "busy", "gap", "residual")
    return {
        str(m): {field: median(x[field] for x in samples if x["m"] == m) for field in fields}
        for m in (4, 8, 16)
    }


def interleaved(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 3 * 19 * 19:
        raise ValueError("incomplete windows")
    result = {}
    for group in range(19):
        values = [x for x in rows if int(x["graph"]) == group]
        windows = []
        for w in range(3):
            chunk = [x for x in values if int(x["window"]) == w]
            if sorted(int(x["round"]) for x in chunk) != list(range(19)):
                raise ValueError("incomplete interleaving")
            times = [float(x["node_ns"]) for x in chunk]
            clocks = [harmonic_mean([float(x["pre_ghz"]), float(x["post_ghz"])]) for x in chunk]
            windows.append(
                dict(
                    ns=median(times),
                    ghz=median(clocks),
                    cycles=median(t * c for t, c in zip(times, clocks)),
                )
            )
        result[str(group)] = windows
    return result


def phases(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    result = {}
    for group in range(12):
        sample = [r for r in rows if int(r["graph"]) == group]
        if sorted(int(x["round"]) for x in sample) != list(range(12)):
            raise ValueError("missing phase samples")
        if group >= 6 and any(
            int(x["sms"]) != 36
            or int(x["span_cycles"]) != int(x["late_cycles"]) + int(x["tail_cycles"])
            for x in sample
        ):
            raise ValueError("invalid SM span")
        result[str(group)] = {
            k: median(float(x[k]) for x in sample) for k in sample[0] if k not in ("round", "graph")
        }
    return result


def counters(path):
    """Sanitize NCU export. Preserve out-of-range rates for audit, never for fitting."""
    lines = path.read_text().splitlines()
    header = next(i for i, line in enumerate(lines) if line.startswith('"ID"'))
    rows = list(csv.DictReader(lines[header:]))[1:]
    fields = dict(
        long_pct="smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
        barrier_pct="smsp__warp_issue_stalled_barrier_per_warp_active.pct",
        issue_pct="smsp__issue_active.avg.pct_of_peak_sustained_active",
        occupancy_pct="sm__warps_active.avg.pct_of_peak_sustained_active",
        eligible="smsp__warps_eligible.avg.per_cycle_active",
        l2_hit_pct="lts__t_sector_hit_rate.pct",
        wave_ld="l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum",
        wave_st="l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum",
        conflicts="l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
        instructions="smsp__inst_executed.sum",
    )
    output = {}
    for r in rows:
        kernel = r["Kernel Name"].split("(")[0]
        if not kernel.startswith(("void product", "void staged")):
            continue
        if kernel.startswith("void staged") and not kernel.endswith(", 1>"):
            # The two staged variants have the same grid and block dimensions.
            # Only the register-prefetch kernel belongs in this comparison.
            continue
        key = kernel.split(" ")[1].split("<")[0] + "/" + r["Grid Size"].split(",")[0][1:]
        if key in output:
            raise ValueError("duplicate grid")
        output[key] = {k: float(r[v].replace(",", "")) for k, v in fields.items() if v in r}
    return output


def extract(root):
    """The original files stay in the private capture directory."""
    a, b = root / "diag1", root / "diag2"
    if (
        sha256((root / "t6.exe").read_bytes()).hexdigest()
        != json.loads((ROOT / "observed.json").read_text())["binary_sha256"]
    ):
        raise ValueError("wrong original executable")
    files = [
        p
        for case in ("even", "skew")
        for p in [a / f"link_{case}.sqlite", a / f"link_{case}.txt", a / f"{case}.csv"]
    ]
    files.extend(
        [
            a / "diag2.csv",
            b / "4070.csv",
            b / "wide.csv",
            b / "critical.csv",
            b / "diagnostic.cu",
            b / "phase.cu",
            root / "t6.exe",
        ]
    )
    return dict(
        sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
        local_trace={case: matched(a / f"link_{case}") for case in ("even", "skew")},
        interleaved={
            gpu: interleaved(b / file)
            for gpu, file in [("4070", "4070.csv"), ("5090D", "wide.csv")]
        },
        local_phases=phases(b / "critical.csv"),
        remote_ncu={case: counters(a / f"{case}.csv") for case in ("even", "skew", "diag2")},
    )


def report(data):
    """Compare matched medians and a cross-device service sensitivity, not a new score."""
    doc = frozen()
    original = score(doc, json.loads((ROOT / "observed.json").read_text()))
    rows = []
    for i, case in enumerate(("even", "skew")):
        for j, m in enumerate((4, 8, 16)):
            node = str(m)
            graph = i * 3 + j
            old = original[case]["ns"]["points"][node]
            forecast = doc["data"]["forecasts"][case]["central"][node]
            blocks = forecast["spans"] - 1  # one launch span, one phase per group
            if blocks != forecast["peak_groups"]:
                raise ValueError("single-wave diagnostic requires all groups to fit")
            counts = data["remote_ncu"]["diag2"][f"product/{blocks}"]
            waves = counts["wave_ld"] / (blocks * (m // 2) * 16)
            store = counts["wave_st"] / blocks
            # Conditional lower bound only: 1 shared wavefront/cycle per SM,
            # measured 5090 D wave count, 4070 placement, no latency penalty.
            shared_ns = (waves * 16 * (m // 2) + store) * ((blocks + 35) // 36) / 1.98
            variants = {}
            for gpu, series in data["interleaved"].items():
                variants[gpu] = [
                    median(x["ns"] for x in series[str(graph + v * 6)][1:]) for v in range(3)
                ]
            critical = data["local_phases"][str(graph + 6)]
            cycles = median(x["cycles"] for x in data["interleaved"]["4070"][str(graph)][1:])
            rows.append(
                dict(
                    case=case,
                    m=m,
                    ratio=old["median_ns"] / old["predicted_ns"],
                    frozen_ns=old["predicted_ns"],
                    original_ns=old["median_ns"],
                    conditioned_cycles=cycles,
                    scaled_to_1980_ns=cycles / 1.98,
                    effective_ghz_if_same_work=cycles / old["median_ns"],
                    predicted_cycles=(old["predicted_ns"] - 1000) * 1.98,
                    trace=data["local_trace"][case][node],
                    last_warp_load_cycles=critical["tail_load"],
                    last_warp_math_cycles=critical["tail_math"],
                    span_cycles=critical["span_cycles"],
                    waves_per_warp_tile=waves,
                    shared_floor_ns=shared_ns,
                    variants=variants,
                )
            )
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--extract", type=Path)
    parser.add_argument("--phase", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        prepare(args.prepare, args.phase)
    elif args.extract:
        print(json.dumps(extract(args.extract.resolve()), indent=2))
    else:
        print(json.dumps(report(json.loads((ROOT / "diagnosis.json").read_text())), indent=2))
