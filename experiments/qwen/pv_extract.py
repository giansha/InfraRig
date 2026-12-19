"""Extract only retrospective measurements and independent v3 background predictions.

Mathematical Model:
    Serial background = simulated client TTFT minus sum of prefill GQA spans.
Reference(s):
    model_v3.py single-request forward chain, kernel-probe.py median of 7,
    serving-compare.py at SGLang 8f304aa5.
Applicability:
    Cold single-request traces, 2048-token chunks, ten attention layers.
Simplifications & Omissions:
    Preserve v3 ingress, host dispatch, indexer and all other costs. No use
    of measured timings in the background. Raw prompts and outputs excluded.
"""

import hashlib
import json
from pathlib import Path
import sys
from infrarig.library.runner import replay_with_artifacts


def extract(source, workspace):
    sys.path.insert(0, str(workspace.parent))
    from qwen4_serving_sim.model_v3 import build_model

    logs = [source / "kernel-probe-v2.log", source / "serving-compare.log"]

    def records(path):
        for line in path.read_text(encoding="utf8").splitlines():
            if line.startswith("{"):
                yield json.loads(line)

    micro = [r for r in records(logs[0]) if r.get("pv") in ("fp16", "fp4")]
    service = [
        {k: r[k] for k in ("test", "needle_hits", "prompt_tokens", "ttft_s")}
        for r in records(logs[1])
        if r.get("prompt_tokens") in (216327, 509359)
    ]
    if len(micro) != 6 or len(service) != 4:
        raise ValueError("unexpected observation count")
    background = {}
    for n in (216327, 509359):
        model, _ = build_model(requests=[(0, "r0", n, 32, "cold")])
        run = replay_with_artifacts(model)
        end = run["report"]["actor_reports"]["client"]["requests"]["r0"]["ttft_ns"]
        spans = [
            s
            for s in run["result"].spans
            if s.end <= end and s.activity_id.startswith("forward/gqa:")
        ]
        assert len(spans) == (n + 2047) // 2048
        background[n] = dict(
            model=model.sha256,
            ttft_without_gqa_ms=float(end - sum(s.end - s.start for s in spans)) / 1e6,
            original_ms=float(end) / 1e6,
        )
    files = logs + [
        source / "kernel-probe.py",
        source / "candidate.bundle",
        workspace / "model_v3.py",
        workspace / "qwen4_config.json",
    ]
    return dict(
        commit="8f304aa56a51ce6bedacc4461ce5a2f2082794c3",
        sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        micro=micro,
        service=service,
        background=background,
    )


if __name__ == "__main__":
    print(json.dumps(extract(*map(Path, sys.argv[1:])), indent=2))
