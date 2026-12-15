"""Recompute post-submit kernel attribution from the two original Nsight archives."""

import argparse
import json
import sqlite3
from bisect import bisect_left, bisect_right
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

from .extract import COPY_BYTES, DESTINATION, _intervals

OUTPUT = DESTINATION.with_name("issuance.json")


def _timeline(db, tid, copies=False):
    """Check one-to-one CPU correlation and monotone single-stream device execution."""
    if copies:
        table, field, where = "MEMCPY", "m.bytes", f"AND m.copyKind=1 AND m.bytes={COPY_BYTES}"
    else:
        table, field, where = "KERNEL", "(SELECT value FROM StringIds WHERE id=m.shortName)", ""
    rows = db.execute(
        f"""
        SELECT r.start,m.start,m.end,{field},m.correlationId
          FROM CUPTI_ACTIVITY_KIND_{table} m
          LEFT JOIN CUPTI_ACTIVITY_KIND_RUNTIME r
            ON r.correlationId=m.correlationId AND (r.globalTid & -16777216)=m.globalPid
            AND r.globalTid=?
          WHERE m.globalPid=? {where}
          ORDER BY m.start
    """,
        (tid, tid & -16777216),
    ).fetchall()
    seen = set()
    previous_end = previous_issue = -1
    for issue, start, end, _, cid in rows:
        if (
            issue is None
            or cid in seen
            or not previous_issue <= issue <= start < end
            or start < previous_end
        ):
            raise ValueError(f"unmatched, duplicate or unordered {table} event")
        seen.add(cid)
        previous_end, previous_issue = end, issue
    return rows


def measure(db):
    """Restrict the three-way partition to the observed single-stream trace layout."""
    threads = db.execute(
        "SELECT DISTINCT globalTid FROM NVTX_EVENTS WHERE text LIKE 'decode pos=%'"
    ).fetchall()
    if len(threads) != 1:
        raise ValueError("expected one decode thread")
    tid = threads[0][0]
    layers = db.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE globalTid=? AND text LIKE "
        "'layer=% kind=moe moe=%' ORDER BY start",
        (tid,),
    ).fetchall()
    layer_at = _intervals(layers)
    kernels = _timeline(db, tid)
    copies = _timeline(db, tid, copies=True)
    issues = [k[0] for k in kernels]
    ends = [k[2] for k in kernels]
    submits = [c[0] for c in copies]
    overlap = dict(before=0, same_layer_tail=0, later=0)
    totals = [[0, 0] for _ in range(3)]
    windows = early = 0
    scopes = db.execute(
        "SELECT start,end FROM NVTX_EVENTS WHERE globalTid=? AND text='prefetch_submit' "
        "ORDER BY start",
        (tid,),
    ).fetchall()
    _intervals(scopes)
    for a, b in scopes:
        transfers = copies[bisect_left(submits, a) : bisect_left(submits, b)]
        if not transfers:
            continue
        layer = layer_at(a)
        if len(transfers) != 2 or not layer or layer[1] < b:
            raise ValueError("expected one expert pair inside a MoE layer")
        windows += 1
        early += transfers[0][1] < b
        left = bisect_left(issues, b)
        tail = kernels[left : bisect_left(issues, layer[1])]
        if [k[3] for k in tail] != ["tc_tiled_kernel"] * 3 or left != bisect_left(issues, a):
            raise ValueError("unexpected launch sequence in this build")
        previous = b
        for segment, (_, start, end, *_) in zip(totals, tail):
            segment[0] += start - previous
            segment[1] += end - start
            previous = end

        # Single-stream intervals were checked above. Each intersection belongs
        # to exactly one bucket according to CPU issue, even for a late device start.
        for _, start, end, *_ in transfers:
            j = bisect_right(ends, start)
            while j < len(kernels) and kernels[j][1] < end:
                issued, x, y, *_ = kernels[j]
                key = (
                    "before" if issued < a else "same_layer_tail" if issued < layer[1] else "later"
                )
                overlap[key] += min(end, y) - max(start, x)
                j += 1
    return dict(
        windows=windows, dma_before_submit_end=early, overlap_ns=overlap, sum_segments_ns=totals
    )


def extract(root):
    evidence = json.loads(DESTINATION.read_bytes())
    result = {}
    for name, run in evidence["runs"].items():
        member = f"decode-profile-host-stage-etw-{name}-r4-b1-both.sqlite"
        (source,) = [s for s in evidence["sources"] if member in s.get("member_sha256", {})]
        with ZipFile(root / source["path"]) as archive:
            data = archive.read(member)
        digest = sha256(data).hexdigest()
        if digest != source["member_sha256"][member]:
            raise ValueError("trace differs from the baseline archive member")
        with closing(sqlite3.connect(":memory:")) as db:
            db.deserialize(data)
            db.execute("PRAGMA query_only=ON")
            db.execute("PRAGMA trusted_schema=OFF")
            row = measure(db)
        expected = sum(t["overlap_by_scope_ns"]["prefetch"] for t in run["tokens"])
        count = sum(t["prefetch"]["count"] for t in run["tokens"])
        if sum(row["overlap_ns"].values()) != expected or row["windows"] * 2 != count:
            raise ValueError("CPU issue partition disagrees with GPU union or copy count")
        result[name] = dict(role=run["role"], sqlite_sha256=digest, **row)
    return {
        "schema": 1,
        "source": "experiments/strata/data/observations.json",
        "window": "Nonempty prefetch_submit. Two copies, three subsequent tc_tiled_kernel launches in the same host MoE layer.",
        "sum_segments_ns": "Per ordinal sum over windows of [gap from scope end or previous kernel end, device active duration].",
        "overlap_ns": "Classify by kernel runtime entry before submit, after submit within the same layer, or at/after layer end.",
        "runs": result,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cookbook_root", type=Path)
    report = extract(parser.parse_args().cookbook_root)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
