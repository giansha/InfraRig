"""Reconcile serialized Qwen4 serving runs without importing or running their scripts.

Run from the InfraGYM checkout with python -m review.extract_qwen COOKBOOK_ROOT.
"""

import argparse
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

OUTPUT = Path(__file__).resolve().parents[1] / "examples" / "m3" / "qwen.json"
PV_SPLIT = {
    "90K": "calibration",
    "216K": "calibration",
    "90K-restored": "diagnostic",
    "near512K": "holdout",
}
RUNS = {
    "pv": (
        "fp4-pv-prefill",
        "serving-compare",
        ("exact_v", "fp4_pv"),
        ("216K", "90K", "near512K", "90K-restored"),
    ),
    "indexer": (
        "prefill-indexer",
        "serve-benchmark",
        ("baseline", "optimized"),
        ("prime", "90K", "216K-1", "509K-1", "90K-restored", "216K-2", "509K-2"),
    ),
}
PREFILL = re.compile(
    r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), "
    r".*?#running-req: (\d+), #queue-req: (\d+), #pending-token: (\d+), cuda graph: (True|False)"
)


def _ms(seconds):
    if type(seconds) not in (float, int):
        raise ValueError("missing client timer")
    value = Decimal(str(seconds)) * 1000
    if value < 0 or value != int(value):
        raise ValueError("expected client timer rounded to milliseconds")
    return int(value)


def _config(server):
    def one(pattern):
        matches = [m.groups() for line in server if (m := re.search(pattern, line))]
        if len(matches) != 1:
            raise ValueError(f"expected a single server record for {pattern}")
        return tuple(map(int, matches[0]))

    (page,) = one(r"Setting page size to (\d+) for compressed QSA")
    if one(r"server_args=.*Qwen4-35B-A3B.*'page_size': (\d+)") != (page,):
        raise ValueError("page size mismatch")
    chunk, context = one(r"chunked_prefill_size=(\d+),.*context_len=(\d+)")
    return page, chunk, context


def _prefills(server, chunk_size):
    """Consecutive pending counts disambiguate a single chunked request."""
    chunks = []
    for line, text in enumerate(server, 1):
        if "Prefill batch" not in text:
            continue
        match = PREFILL.search(text)
        if not match:
            raise ValueError(f"unexpected prefill format on line {line}")
        seqs, new, cached, running, queued, pending = map(int, match.groups()[:6])
        if not chunks:
            # Both scripts issue short, uncached health and concurrency probes.
            if not (pending or cached):
                continue
            first, hits, graph, remaining = line, cached, match[7] == "True", new + pending
        elif cached or graph != (match[7] == "True"):
            raise ValueError(f"unexpected prefix or graph change on line {line}")
        if (seqs, running, queued) != (1, 0, 0) or not 0 < new <= chunk_size:
            raise ValueError(f"expected isolated request on line {line}")
        remaining -= new
        if remaining != pending:
            raise ValueError(f"broken token accounting on line {line}")
        chunks.append(new)
        if pending == 0:
            yield {
                "server_lines": [first, line],
                "cached_tokens": hits,
                "new_tokens": sum(chunks),
                "chunk_tokens": chunks,
                "cuda_graph": graph,
            }
            chunks = []
    if chunks:
        raise ValueError("incomplete chunk sequence")


def observations(group, mode, cases, client, server):
    """Join by the script's serialized order, with independent token checks."""
    page, chunk, context = _config(server)
    trials = []
    active = None
    ready = None
    for line, item in enumerate(client, 1):
        if item.get("stage") == "candidate-ready":
            active = item["mode"]
            if active == mode:
                if ready is not None or item["settings"]["context_length"] != context:
                    raise ValueError("ambiguous run or server/client context mismatch")
                ready = line
        elif item.get("test", "").startswith(mode + "-"):
            if mode != active:
                raise ValueError(f"unexpected client run on line {line}")
            trials.append((line, item))

    rows = []
    for case, (line, item), batch in zip(cases, trials, _prefills(server, chunk), strict=True):
        if item["test"] != f"{mode}-{case}":
            raise ValueError(f"client experiment order differs at {mode}-{case}")
        delta = item["cache_delta"]
        host = delta.get("host", 0)
        if (
            batch["new_tokens"] + batch["cached_tokens"] != item["prompt_tokens"]
            or host != batch["cached_tokens"]
            or (host > 0) != (case == "90K-restored")
        ):
            raise ValueError(f"client and server disagree at {mode}-{case}")
        first, elapsed = _ms(item["ttft_s"]), _ms(item["seconds"])
        if first > elapsed:
            raise ValueError(f"inconsistent client timers for {mode}-{case}")
        rows.append(
            {
                "group": group,
                "mode": mode,
                "case": case,
                "split": "transfer_holdout" if group == "indexer" else PV_SPLIT[case],
                "settings_line": ready,
                "client_line": line,
                "ttft_ms": first,
                "elapsed_ms": elapsed,
                "prompt_tokens": item["prompt_tokens"],
                "completion_tokens": item["completion_tokens"],
                "host_tokens": host,
                "host_counter_reported": "host" in delta,
                "host_read_ms": None,
                "page_size": page,
                "chunk_size": chunk,
                **batch,
            }
        )
    return rows


def extract(root: Path) -> dict:
    sources, groups, requests = {}, {}, []

    def read(key, path, lines):
        blob = (root / path).read_bytes()
        sources[key] = {"path": path, "sha256": hashlib.sha256(blob).hexdigest(), "lines": lines}
        # Physical LF line numbers match ripgrep; progress bars use bare CR.
        return blob.split(b"\n")

    read("counters", "work/qwen4/fp4-hicache/serving-check.py", [[58, 64]])
    read("pv_notes", "work/qwen4/fp4-pv-prefill/qsa-deployment-section.md", [[5, 16]])
    manager = "work/qwen4/sglang/python/sglang/srt/managers"
    read("policy_reference", f"{manager}/schedule_policy.py", [[1462, 1468], [2314, 2316]])
    read(
        "metrics_reference",
        f"{manager}/scheduler_components/metrics_reporter.py",
        [[740, 748], [761, 771], [790, 798]],
    )
    for group, (folder, trial, modes, cases) in RUNS.items():
        base = f"work/qwen4/{folder}"
        script_lines = (
            [[24, 80], [132, 157]] if group == "pv" else [[13, 20], [100, 117], [135, 170]]
        )
        read(f"{group}.script", f"{base}/{trial}.py", script_lines)
        bundle = read(f"{group}.bundle", f"{base}/candidate.bundle", [[1, 3]])
        # The public tip in the bundle is stronger evidence than a folder name.
        tip = bundle[2].split(b" ")[0].decode("ascii")
        prerequisite = bundle[1].split(b" ")[0].decode("ascii")
        if not re.fullmatch("[0-9a-f]{40}", tip) or not re.fullmatch("-[0-9a-f]{40}", prerequisite):
            raise ValueError(f"unknown candidate bundle header for {group}")

        rows = []
        raw = read(f"{group}.client", f"{base}/{trial}.log", rows)
        client = [json.loads(s) if s.startswith(b"{") else {} for s in raw]
        if not any(item.get("stage") == "comparisons-complete" for item in client):
            raise ValueError(f"incomplete run for {group}")
        groups[group] = {}
        for mode in modes:
            lines = []
            raw = read(f"{group}.{mode}", f"{base}/serving-{mode}.log", lines)
            server = [line.decode("utf-8") for line in raw]
            result = observations(group, mode, cases, client, server)
            ready = result[0]["settings_line"]
            settings = client[ready - 1]["settings"]
            rows.append([ready, result[-1]["client_line"]])
            lines.extend(
                [i, i]
                for i, text in enumerate(server, 1)
                if any(
                    k in text
                    for k in ("Setting page size to", "server_args=", "chunked_prefill_size=")
                )
            )
            lines.extend(r["server_lines"] for r in result)
            groups[group][mode] = {
                "candidate_commit": prerequisite[1:] if mode == "baseline" else tip,
                "pv": "fp4_pv" if mode == "fp4_pv" else "exact_v",
                "settings_line": ready,
                "settings": {
                    k: settings[k]
                    for k in (
                        "context_length",
                        "kv_cache_dtype",
                        "enable_hierarchical_cache",
                        "hicache_size",
                        "max_running_requests",
                        "speculative_algorithm",
                        "speculative_draft_attention_backend",
                    )
                },
            }
            requests.extend(result)

    if (
        groups["pv"]["exact_v"]["candidate_commit"]
        != groups["indexer"]["baseline"]["candidate_commit"]
    ):
        raise ValueError("indexer candidate is not based on the PV comparison tree")
    return {
        "schema": 1,
        "system": "SGLang / Qwen4-35B-A3B / RTX 5090 D",
        "evidence": {
            "source_root": "ai-systems-cookbook",
            "lines": "1-based inclusive LF ranges; client is group.client, server is group.mode.",
            "join": "Serial script order and token counts; no shared request ID. Health, concurrency and instrumented observed trials excluded.",
            "revision": "Candidate bundle tips and launch scripts identify intended trees. No per-request runtime git attestation. The reference checkout 7e9a51f7 only explains counter conventions.",
            "timing": "Monotonic client clock from before urlopen until first nonempty content (ttft_ms) or stream close and sampler join (elapsed_ms), rounded to ms. No separate host-read or per-chunk duration was measured.",
            "tokens": "chunk_tokens are server #new-token per batch. cached_tokens includes host_tokens from the client-side /metrics delta. Missing host counters are marked and treated as zero only for uncached requests.",
            "split": "Retrospective split by request. Calibration is cold PV 90K and 216K only. Transfers belong to a separate indexer run. Its baseline uses the earlier Exact-V tree; optimized changes the indexer.",
        },
        "sources": sources,
        "groups": groups,
        "requests": requests,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cookbook_root", type=Path)
    data = extract(parser.parse_args().cookbook_root)
    # One request per line keeps long arrays compact and comparisons readable.
    records = data.pop("requests")
    text = json.dumps(data, indent=2)[:-2] + ',\n  "requests": [\n'
    text += ",\n".join("    " + json.dumps(r) for r in records) + "\n  ]\n}\n"
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"{len(records)} requests written to {OUTPUT.name}")


if __name__ == "__main__":
    main()
