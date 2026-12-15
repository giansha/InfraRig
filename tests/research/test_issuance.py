"""Attribute by CPU issue relative to the host scope, never by kernel start alone."""

import json
import sqlite3
from pathlib import Path

import pytest


def trace():
    db = sqlite3.connect(":memory:")
    db.executescript("""
    CREATE TABLE NVTX_EVENTS(start,end,globalTid,text);
    INSERT INTO NVTX_EVENTS VALUES
      (0,100,7,'decode pos=40 id=999'),(0,60,7,'layer=1 kind=moe moe=0'),
      (10,30,7,'prefetch_submit');
    CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,end,globalTid,correlationId);
    CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start,end,globalPid,correlationId,shortName);
    CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY(start,end,globalPid,correlationId,bytes,copyKind);
    CREATE TABLE StringIds(id,value);
    INSERT INTO StringIds VALUES(1,'tc_tiled_kernel');
    INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
       (5,9,7,1),(30,31,7,2),(33,35,7,3),(38,39,7,4),(60,62,7,5),
       (15,17,7,6),(20,21,7,7),(0,1,16777217,2);
    INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
       (31,34,0,1,1),(36,39,0,2,1),(44,46,0,3,1),(56,61,0,4,1),(63,70,0,5,1);
    INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES
       (26,40,0,6,1548288,1),(43,68,0,7,1548288,1);
    """)
    db.commit()
    return db


def test_three_branches_partition_overlap_at_half_open_boundaries():
    from experiments.strata.issuance import measure

    db = trace()
    row = measure(db)
    db.close()
    assert row["windows"] == row["dma_before_submit_end"] == 1
    assert row["overlap_ns"] == {"before": 3, "same_layer_tail": 10, "later": 5}
    assert row["sum_segments_ns"] == [[6, 3], [5, 2], [10, 5]]
    assert "999" not in json.dumps(row)


@pytest.mark.parametrize(
    "sql",
    [
        "delete from CUPTI_ACTIVITY_KIND_RUNTIME where correlationId=2",
        "update CUPTI_ACTIVITY_KIND_KERNEL set start=38 where correlationId=3",
        "update CUPTI_ACTIVITY_KIND_RUNTIME set start=14 where correlationId=2",
        "delete from CUPTI_ACTIVITY_KIND_MEMCPY where correlationId=7",
        "insert into CUPTI_ACTIVITY_KIND_RUNTIME values(30,31,7,2)",
    ],
)
def test_ambiguous_issuance_or_incomplete_pair_does_not_silently_drop_work(sql):
    from experiments.strata.issuance import measure

    db = trace()
    db.execute(sql)
    with pytest.raises(ValueError):
        measure(db)
    db.close()


def test_scope_partition_reconciles_with_independent_old_gpu_union():
    root = Path(__file__).resolve().parents[2] / "experiments/strata/data"
    earlier = json.loads((root / "observations.json").read_bytes())
    evidence = json.loads((root / "issuance.json").read_bytes())
    for name, run in earlier["runs"].items():
        detail = evidence["runs"][name]
        assert detail["windows"] * 2 == sum(t["prefetch"]["count"] for t in run["tokens"])
        assert sum(detail["overlap_ns"].values()) == sum(
            t["overlap_by_scope_ns"]["prefetch"] for t in run["tokens"]
        )
        assert detail["overlap_ns"]["same_layer_tail"] > 0
        assert all(t["overlap_by_scope_ns"]["demand"] == 0 for t in run["tokens"])
