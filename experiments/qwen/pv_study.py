"""T5 offline comparison. Measurements enter scoring only.

Mathematical Model:
    Error = predicted/observed-1. Slowdown = FP4/Exact-V-1. Compare
    same-context predictions with one common scenario per pair.
Reference(s):
    pv.py, pv_extract.py and archived data/pv.json.
Applicability:
    Known Qwen4 historical regression and sensitivity checks.
Simplifications & Omissions:
    No repeated service measurements. Quality thresholds belong to users.
    The sampled scenario range is neither a CI nor an exhaustive bound.
"""

import json
from itertools import product
from pathlib import Path
from time import perf_counter
from .pv import predict, serving, Scenario


def score(pred, observed):
    return dict(
        pred_ms=pred,
        observed_ms=observed,
        errors=[p / y - 1 for p, y in zip(pred, observed, strict=True)],
        predicted_slowdown=pred[1] / pred[0] - 1,
        observed_slowdown=observed[1] / observed[0] - 1,
        direction=(pred[1] - pred[0]) * (observed[1] - observed[0]) > 0,
    )


def study(data=None):
    if data is None:
        data = json.loads(
            Path(__file__).with_name("data").joinpath("pv.json").read_text(encoding="utf8")
        )
    modes = ("fp16", "fp4")
    rows = {}
    for level in range(4):
        start = perf_counter()
        micro = {}
        service = {}
        for n in (16384, 131072, 524288):
            actual = {x["pv"]: x for x in data["micro"] if x["context"] == n}
            points = [predict(2048, n, m, level) for m in modes]
            micro[n] = score(
                [x["ns"] / 1e6 for x in points], [actual[m]["ms"] for m in modes]
            ) | dict(
                relative_l2=actual["fp4"]["relative_l2"],
                bottlenecks=[x["bottleneck"] for x in points],
            )
        for n in (216327, 509359):
            base = data["background"][str(n)]["ttft_without_gqa_ms"]
            actual = sorted(
                [x for x in data["service"] if x["prompt_tokens"] == n], key=lambda x: x["test"]
            )
            points = [serving(n, base, m, level) for m in modes]
            service[n] = score(
                [x["ms"] for x in points], [x["ttft_s"] * 1000 for x in actual]
            ) | dict(
                recall_hits=[x["needle_hits"] for x in actual],
                split_proxies=points[0]["split_proxies"],
            )
        rows[f"B{level}"] = dict(micro=micro, service=service, solve_s=perf_counter() - start)
    scan = []
    for miss, union, peak, cap, vec in product(
        (0, 0.5, 1), (1, 2), (600000, 1187500, 1700000), (1, 2), (13000, 26000, 52000)
    ):
        a = Scenario(miss=miss, union=union, fp4=peak, resident=cap, vector=vec)
        x, y = [predict(2048, 524288, m, 3, a)["ns"] for m in modes]
        scan.append((y / x - 1, vars(a)))
    return dict(
        evidence="retrospective",
        order=modes,
        ablations=rows,
        B3_scan=dict(
            points=len(scan),
            low=min(scan, key=lambda x: x[0]),
            high=max(scan, key=lambda x: x[0]),
            fp4_wins=sum(x[0] < 0 for x in scan),
        ),
        historical_v3=score([32128, 31457], rows["B3"]["service"][509359]["observed_ms"]),
    )


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
