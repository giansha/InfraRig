"""Tests for v0.5b operator extensions: asymmetric MLA (v_head_dim, shared_kv_latent) and elementwise fixed_ns."""

from fractions import Fraction
import importlib.util

import pytest

from infrarig import SimPyScheduler
from infrarig.library import Workspace, describe, replay
from infrarig.library.blocks.device import serving_batcher
from infrarig.library.blocks.operators import elementwise_op, gqa_attention_op, step_finish
from infrarig.library.blocks.workloads import request_source
from infrarig.library.runner import replay_with_artifacts

_HAS_SIMPY = importlib.util.find_spec("simpy") is not None


def _run_dual(model):
    heap = replay_with_artifacts(model)
    if _HAS_SIMPY:
        sp = replay_with_artifacts(model, scheduler=SimPyScheduler)
        assert sp["result"].now == heap["result"].now
        assert sp["report"]["actor_reports"] == heap["report"]["actor_reports"]
    return heap


def test_gqa_attention_asymmetric_v_head_dim_and_shared_kv_latent():
    """Asymmetric QK/V dims and single-tensor shared_kv_latent compute exact FLOPs & KV bytes."""
    # Case 1: Prefill asymmetric QK=192, V=128 vs symmetric 160 -> exact same FLOP sum (192+128 == 2*160)
    def run_prefill(dh, v_dh):
        w = Workspace()
        comp = w.flow("c", "FLOP/ns", 1_000_000)
        mem = w.flow("m", "B/ns", 10_000)
        kv = w.pool("kv", "page", 2048)
        src = w.add("src", request_source())
        sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=1024, max_num_seqs=4, page_size=16))
        op = w.add(
            "op",
            gqa_attention_op(
                comp, mem, num_q_heads=16, num_kv_heads=16, head_dim=dh, v_head_dim=v_dh,
                layers=2, kv_bits=16, act_bits=16,
            ),
        )
        fin = w.add("fin", step_finish(branches=1))
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        w.send(0, src["arrive"], ("r0", 512, 1, "", 256, 0))
        return _run_dual(w.compile())["result"].now

    t_asym = run_prefill(192, 128)
    t_sym = run_prefill(160, 0)
    assert t_asym == t_sym

    # Case 2: Memory-bound decode with shared_kv_latent=True halves KV read bytes vs standard K+V.
    def run_decode(shared_latent: bool, v_dh: int):
        w = Workspace()
        comp = w.flow("c", "FLOP/ns", 100_000_000)  # Huge compute -> strictly memory bound
        mem = w.flow("m", "B/ns", 1000)
        kv = w.pool("kv", "page", 4096)
        src = w.add("src", request_source())
        sched = w.add(
            "sched",
            serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=4, page_size=16, assume_prefilled=True),
        )
        op = w.add(
            "op",
            gqa_attention_op(
                comp, mem, num_q_heads=16, num_kv_heads=1, head_dim=576, v_head_dim=v_dh,
                shared_kv_latent=shared_latent, layers=1, kv_bits=16, act_bits=16,
            ),
        )
        fin = w.add("fin", step_finish(branches=1))
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        w.send(0, src["arrive"], ("r0", 1024, 1, "", 1152, 0))
        return _run_dual(w.compile())["result"].now

    t_std = run_decode(False, 576)
    t_lat = run_decode(True, 512)
    # Standard reads 1025 * 2 * 576 * 2 B; latent reads 1025 * 1 * 576 * 2 B -> nearly 2x faster!
    assert t_lat < t_std
    assert Fraction(45, 100) < (t_lat / t_std) < Fraction(55, 100)

    # Default omission preserves frozen Model JSON hashes
    b_def = gqa_attention_op("c", "m", num_q_heads=8, num_kv_heads=2, head_dim=64)
    assert "v_head_dim" not in b_def.params
    assert "shared_kv_latent" not in b_def.params
    assert "v_head_dim" in describe()["gqa_attention_op@1"]["param_specs"]
    assert "shared_kv_latent" in describe()["gqa_attention_op@1"]["param_specs"]


def test_elementwise_op_fixed_ns_launch_floor_and_parity():
    """elementwise_op fixed_ns adds exact per-layer fixed launch/hook latency ahead of HBM flow."""
    def run_ew(fixed_ns: int):
        w = Workspace()
        mem = w.flow("m", "B/ns", 1000)
        kv = w.pool("kv", "page", 256)
        src = w.add("src", request_source())
        sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=4, page_size=16))
        op = w.add(
            "ew",
            elementwise_op(mem, bytes_per_token=1000, layers=10, fixed_ns=fixed_ns),
        )
        fin = w.add("fin", step_finish(branches=1))
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        w.send(0, src["arrive"], ("r0", 16, 1, "", 64, 0))
        return _run_dual(w.compile())["result"].now

    t0 = run_ew(0)
    t_fixed = run_ew(500)
    # 16 tokens * 10 layers * 1000 B / 1000 B/ns = 160 ns; + 10 layers * 500 ns = 5160 ns.
    assert t0 == Fraction(160)
    assert t_fixed == Fraction(5160)

    b_def = elementwise_op("m", bytes_per_token=1000, layers=10)
    assert "fixed_ns" not in b_def.params
    assert "fixed_ns" in describe()["elementwise_op@1"]["param_specs"]

    with pytest.raises(ValueError):
        w = Workspace()
        mem = w.flow("m", "B/ns", 1000)
        kv = w.pool("kv", "page", 64)
        src = w.add("src", request_source())
        sched = w.add("sched", serving_batcher(kv, max_num_batched_tokens=64, max_num_seqs=1))
        op = w.add("ew", elementwise_op(mem, bytes_per_token=1000, fixed_ns=-1))
        fin = w.add("fin", step_finish(branches=1))
        w.connect(src["send"], sched["arrive"])
        w.connect(sched["dispatch"], op["work"])
        w.connect(op["next"], fin["work"])
        w.connect(fin["done"], sched["step_done"])
        w.connect(sched["completed"], src["done"])
        replay(w.compile())
