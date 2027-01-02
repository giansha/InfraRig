"""Materialize a small TileSight program for standalone InfraRig replay.

Mathematical Model:
    One sequential main launch plus combine when splits > 1. The warm
    scenario overrides only combine reads of O_partial and LSE at DDR.
Reference(s):
    TileSight 75428c41 examples/flashmla_decode.py, ANALYTICAL_MODEL.md T2/T2w.
Applicability:
    Reproduction with the upstream H200 microbenchmark preset on CPU.
Simplifications & Omissions:
    No measured inference result, device profiling or cross-launch eviction.
"""

import argparse

from infrarig.library import Workspace, replay
from infrarig.library.analytical import execution_device
from infrarig.library.tile_backend import materialize


def build(splits, warm=False):
    from tilesight import Options
    from tilesight.arch.h200_sxm import H200_SXM
    from tilesight.modeling.program.examples import flashmla_decode_program

    program = flashmla_decode_program(
        batch=4,
        heads=128,
        kv_len=1024,
        head_group=64,
        d_qk=576,
        d_v=512,
        block_n=64,
        num_splits=splits,
    )
    hardware, plans = materialize(
        program,
        H200_SXM().set_to_microbench(),
        options=Options(cache="fast", ii_mode="periodic_best"),
        warm_reads=("combine/split/load_partial", "combine/split/load_lse") if warm else (),
    )
    w = Workspace(metadata={"splits": splits, "warm_reads": warm, "evidence": "calibrated"})
    gpu = w.add("gpu", execution_device(hardware, plans))
    for plan in plans:
        w.send(0, gpu["submit"], plan.key)
        print(
            plan.key,
            "body ns",
            float(plan.phases[0].solo_ns),
            "DDR read B",
            plan.details["traffic"]["ddr_read_bytes"],
        )
    return w.compile()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=int, default=4, choices=(1, 2, 4, 8, 16))
    parser.add_argument("--warm", action="store_true")
    parser.add_argument("--save-model")
    args = parser.parse_args()
    if args.warm and args.splits == 1:
        parser.error("--warm requires a combine launch")
    graph = build(args.splits, args.warm)
    if args.save_model:
        graph.save(args.save_model)
    print("program us", float(replay(graph)["simulation_end_ns"]) / 1000)
