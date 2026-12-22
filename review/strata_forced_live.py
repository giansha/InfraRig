"""Run the frozen fixed-token Strata campaign or its untimed path qualification."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path


def run_one(root, exe, output, freeze, state, budget, *, timed):
    work = freeze["workload"]
    prelude = work["prelude"] if state == "high" else []
    prompt, continuation = work["prompt"], work["continuation"]
    output.mkdir()
    case = output / "tokens.txt"
    case.write_text(
        " ".join(
            map(
                str,
                [len(prelude), len(prompt), len(continuation), *prelude, *prompt, *continuation],
            )
        ),
        encoding="ascii",
    )
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("STRATA_", "INFRARIG_STRATA_"))
    }
    env.update(
        STRATA_NEMO_MMAP_EXPERTS="1",
        STRATA_NEMO_PINNED_SLOTS="8",
        STRATA_NEMO_RESIDENT_ROUTE="0",
        STRATA_NEMO_PREFETCH_BUDGET=str(budget),
        INFRARIG_STRATA_CASE=str(case),
    )
    if timed:
        env["INFRARIG_STRATA_MEASURE"] = "1"
    else:
        env["INFRARIG_STRATA_RESIDENCY"] = "1"
        env["STRATA_NEMO_ROUTE_TRACE"] = str(output / "routes.bin")
    model = root / "models" / "Nemotron-3.5-Super-120B-A12B-NVFP4-00001-of-00002.gguf"
    args = [
        str(exe),
        "--gguf",
        str(model),
        "--serve",
        "--max-context",
        "2048",
        "--kv-base",
        "2048",
        "--chunk",
        "64",
        "--expert-slots",
        "184",
        "--vram-reserve-mib",
        "1536",
        "--skip-w",
        "0",
        "--tail-skip",
        "0",
        "--prompt-skip-w",
        "0",
        "--prefetch",
        str(int(budget != 0)),
    ]
    limiter = root.parent.parent / "tools" / "nemotron" / "limit-working-set.ps1"
    stdout = output / "out.txt"
    stderr = output / "err.txt"
    with (
        stdout.open("x", encoding="utf-8") as out,
        stderr.open("x", encoding="utf-8") as err,
        subprocess.Popen(
            args,
            cwd=root / "strata-cache-metrics",
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ) as child,
    ):
        try:
            subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(limiter),
                    "-ProcessId",
                    str(child.pid),
                    "-MaxGiB",
                    "44",
                ],
                capture_output=True,
                check=True,
                timeout=20,
            )
            if child.wait(timeout=300):
                raise RuntimeError(f"native engine returned {child.returncode}: {stderr}")
        except BaseException:
            child.kill()
            raise
    logs = stdout.read_text(encoding="utf-8", errors="replace").splitlines()
    (work_row,) = [line.split()[1:] for line in logs if line.startswith("INFRARIG_WORK ")]
    count, slots, hits, misses, skipped, issued, used, wasted = map(int, work_row)
    logits = [line.split()[1:] for line in logs if line.startswith("INFRARIG_LOGIT ")]
    if (
        count != len(continuation)
        or len(logits) != count
        or slots != 184
        or skipped
        or issued > count * 39 * budget
    ):
        raise RuntimeError(f"work/quality constraint failed: {stdout}")
    record = {
        "state": state,
        "budget": budget,
        "expert_slots": slots,
        "hits": hits,
        "misses": misses,
        "issued": issued,
        "used": used,
        "wasted": wasted,
        "steps": count,
        "argmax": [int(x) for x, _ in logits],
        "target_logit": [float.fromhex(x) for _, x in logits],
    }
    if timed:
        (elapsed,) = [line.split()[1] for line in logs if line.startswith("INFRARIG_DECODE_MS ")]
        record["ms_per_token"] = float(elapsed) / count
    else:
        import struct

        raw = (output / "routes.bin").read_bytes()
        ptr, trace = 0, []
        while ptr < len(raw):
            layer, tokens = struct.unpack_from("<ii", raw, ptr)
            ptr += 8
            length = 4 * tokens * 22
            if tokens == 1:
                trace.append((layer, raw[ptr : ptr + length].hex()))
            ptr += length
        if len(trace) != 40 * count:
            raise RuntimeError("incomplete route trace")
        record["route_sha256"] = hashlib.sha256(json.dumps(trace).encode()).hexdigest()
        before = [
            list(map(int, line.split()[1:]))
            for line in stderr.read_text(encoding="utf-8", errors="replace").splitlines()
            if line.startswith("INFRARIG_RESIDENCY ")
        ]
        if len(before) != count or len(before[0]) != 41 or before[0][0] != len(prompt):
            raise RuntimeError("unidentified pre-state")
        record["first_decode_slots_total"] = sum(before[0][1:])
    return record


def same_work(rows):
    first = rows[0]
    for row in rows[1:]:
        if row["argmax"] != first["argmax"] or any(
            abs(a - b) > 0.0001
            for a, b in zip(row["target_logit"], first["target_logit"], strict=True)
        ):
            raise RuntimeError("fixed-token numerical check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    raw = args.freeze.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    frozen = json.loads(raw)
    timed = args.qualification is not None
    key = "timer_sha256" if timed else "observer_sha256"
    if hashlib.sha256(args.exe.read_bytes()).hexdigest() != frozen[key]:
        raise ValueError("executable differs from the freeze")
    if timed:
        certification = json.loads(args.qualification.read_bytes())
        if certification["freeze_sha256"] != digest or not certification["qualified"]:
            raise ValueError("this workload did not pass untimed qualification")
    args.output.mkdir()
    with (args.output / "observations.jsonl").open("x", encoding="utf-8") as stream:
        rounds = frozen["run_order"] if timed else [frozen["run_order"][0]]
        all_rows = []
        for block, order in enumerate(rounds):
            for state, budget in order:
                name = f"{block}-{state}-{budget}"
                row = run_one(
                    args.root, args.exe, args.output / name, frozen, state, budget, timed=timed
                )
                row.update(block=block, freeze_sha256=digest)
                all_rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                print(f"{name} completed", flush=True)
        same_work(all_rows)
        if not timed:
            low = [row for row in all_rows if row["state"] == "low"]
            high = [row for row in all_rows if row["state"] == "high"]
            if len({row["route_sha256"] for row in all_rows}) != 1:
                raise RuntimeError("exact expert routing differs across candidates")
            if (
                min(r["first_decode_slots_total"] for r in high)
                - max(r["first_decode_slots_total"] for r in low)
                < frozen["minimum_resident_delta"]
            ):
                raise RuntimeError("warm and cold expert residence were not sufficiently separated")
            if any(row["budget"] > 0 and row["issued"] == 0 for row in all_rows):
                raise RuntimeError("a finite budget did not issue prefetches")
            (args.output / "qualified.json").write_text(
                json.dumps({"qualified": True, "freeze_sha256": digest}, indent=2), encoding="utf-8"
            )


if __name__ == "__main__":
    main()
