"""Check exact route, finite prefetch controls and cache state on the Windows box."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
from pathlib import Path


def request(process, tokens, count):
    process.stdin.write(f"GEN {count} nocache=1 {','.join(map(str, tokens))}\n")
    process.stdin.flush()
    generated = []
    for line in process.stdout:
        if line.startswith("T "):
            generated.append(int(line.split()[1]))
        elif line.startswith("DONE "):
            parts = line.split()
            if int(parts[1]) != count or len(generated) != count or int(parts[8]) != 0:
                raise RuntimeError("output count or prefix-reuse check failed")
            # The stock protocol reports latency. Discard it during qualification.
            return generated
        elif line.startswith("ERR "):
            raise RuntimeError(line.strip())
    raise RuntimeError("engine exited before completing the request")


def qualify(root, exe, output, budget, target, prelude):
    model = root / "models" / "Nemotron-3.5-Super-120B-A12B-NVFP4-00001-of-00002.gguf"
    env = {key: value for key, value in os.environ.items() if not key.startswith("STRATA_")}
    env.update(
        STRATA_NEMO_MMAP_EXPERTS="1",
        STRATA_NEMO_PINNED_SLOTS="8",
        STRATA_NEMO_RESIDENT_ROUTE="0",
        STRATA_NEMO_PREFETCH_BUDGET=str(budget),
        STRATA_NEMO_ROUTE_TRACE=str(output.with_suffix(".route.bin")),
        STRATA_NEMO_PREFETCH_BUDGET_TRACE=str(output.with_suffix(".budget.bin")),
        INFRARIG_STRATA_RESIDENCY="1",
    )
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
        "--spec",
        "0",
        "--skip-w",
        "0",
        "--tail-skip",
        "0",
        "--prompt-skip-w",
        "0",
        "--prefetch",
        str(int(budget != 0)),
    ]
    with (
        output.with_suffix(".stderr.txt").open("x", encoding="utf-8") as error,
        subprocess.Popen(
            args,
            cwd=root / "strata-cache-metrics",
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=error,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        ) as process,
    ):
        limiter = root.parent.parent / "tools" / "nemotron" / "limit-working-set.ps1"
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
                    str(process.pid),
                    "-MaxGiB",
                    "44",
                ],
                capture_output=True,
                check=True,
                timeout=20,
            )
            for line in process.stdout:
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError("engine exited before ready")
            if prelude:
                request(process, prelude, 1)
            ids = request(process, target, 3)
            process.stdin.write("QUIT\n")
            process.stdin.flush()
            if process.wait(timeout=30):
                raise RuntimeError("engine exited with an error")
        except BaseException:
            process.kill()
            raise
    log = output.with_suffix(".stderr.txt").read_text(encoding="utf-8", errors="replace")
    resident = [
        list(map(int, line.split()[1:]))
        for line in log.splitlines()
        if line.startswith("INFRARIG_RESIDENCY ")
    ]
    if (
        len(resident) != 2
        or any(len(row) != 41 for row in resident)
        or resident[0][0] != len(target)
    ):
        raise RuntimeError("first Decode pre-state was not identified")
    route = output.with_suffix(".route.bin").read_bytes()
    position, decode_routes = 0, []
    while position < len(route):
        layer, rows = struct.unpack_from("<ii", route, position)
        position += 8
        length = rows * 22 * 4
        if rows == 1:
            decode_routes.append((layer, route[position : position + length].hex()))
        position += length
    allocated = output.with_suffix(".budget.bin")
    raw = allocated.read_bytes() if allocated.exists() else b""
    requests = [issued for _, _, _, issued, _, _ in struct.iter_unpack("<6Q", raw)]
    if len(decode_routes) != 2 * 40 or any(count > budget for count in requests):
        raise RuntimeError("prefetch budget or decode-route contract failed")
    return {
        "budget": budget,
        "prelude": bool(prelude),
        "first_decode_slots_total": sum(resident[0][1:]),
        "first_decode_slots_by_layer": resident[0][1:],
        "output_ids": ids,
        "decode_routes_sha256": hashlib.sha256(json.dumps(decode_routes).encode()).hexdigest(),
        "prefetch_issued": sum(requests),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=lambda path: Path(path).resolve())
    parser.add_argument("exe", type=lambda path: Path(path).resolve())
    parser.add_argument("output", type=lambda path: Path(path).resolve())
    parser.add_argument("budget", type=int, choices=(0, 1, 2))
    parser.add_argument("--prelude", action="store_true")
    parser.add_argument("--target-length", type=int, choices=(8, 64), default=64)
    args = parser.parse_args()
    # Development-only input. The final held-out workload is supplied by its own freeze.
    samples = list(range(2003, 2003 + args.target_length))
    prelude = list(range(4100, 4356)) if args.prelude else []
    print(json.dumps(qualify(args.root, args.exe, args.output, args.budget, samples, prelude)))


if __name__ == "__main__":
    main()
