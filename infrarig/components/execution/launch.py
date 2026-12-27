"""Mode-aware kernel launch / device-graph replay overhead component."""

from __future__ import annotations

from infrarig.assembly import Binding
from infrarig.core.events import Emit, Fixed

from .stream import streams


def _pos_int(value) -> bool:
    return type(value) is int and value >= 1


def _nonneg_int(value) -> bool:
    return type(value) is int and value >= 0


def _valid_stage(value) -> bool:
    return isinstance(value, str) and bool(value.strip()) and ":" not in value


def launch_overhead_op(ctx: Binding):
    """Mode-aware kernel launch (Eager vs Device Graph) and per-step host loop overhead on ``batch@1``.

    Mathematical Model:
        Given ``batch@1 = (batch_id, p, d, c, B_seq, S_kv)`` with total tokens ``T = p + d``,
        evaluates device-graph capture eligibility:

            has_graph     = (graph_max_tokens > 0) or (graph_max_seqs > 0)
            within_tokens = (graph_max_tokens == 0) or (T <= graph_max_tokens)
            within_seqs   = (graph_max_seqs == 0) or (B_seq <= graph_max_seqs)
            use_graph     = has_graph and (p == 0 or graph_prefill) and within_tokens and within_seqs

        Charges exact deterministic pre-step duration:

            phase_fixed   = prefill_fixed_host_ns if p > 0 else decode_fixed_host_ns
            overhead_ns   = fixed_host_ns + phase_fixed + (
                                graph_replay_ns if use_graph
                                else kernels_per_step * eager_per_kernel_ns
                            )

        Submitting ``Fixed(overhead_ns)`` (or bypassing if ``overhead_ns == 0``) on 1 FIFO stream
        before forwarding ``batch@1`` downstream via ``next``.

    Reference(s):
        - vLLM / SGLang Eager vs CUDA Graph (``--cuda-graph-max-bs``, ``--disable-prefill-cuda-graph``)
          and Ascend ACL Graph runtime launch measurements.
        - CUPTI Activity / CUDA Runtime launch-gap taxonomy (``INFERENCE_SIMULATION_PRINCIPLES.md``).

    Applicability:
        Forward-step CPU scheduling, sampler prep, and kernel-launch tax differentiation between
        eager prefill/large-batch steps and small-batch captured decode/verification steps.

    Simplifications & Omissions:
        - Aggregates all host dispatch and kernel-launch gaps into a single serial ``Fixed`` interval
          ahead of compute kernels (assumes host cannot asynchronously queue layer ``l+1`` behind
          layer ``l`` GPU execution); use ``overlap_window`` when post-submit CPU/GPU overlap is under study.
        - Assumes constant ``graph_replay_ns`` independent of captured ``B_seq`` bucket padding.
    """
    required = {
        "kernels_per_step",
        "eager_per_kernel_ns",
        "graph_replay_ns",
        "graph_max_tokens",
        "graph_prefill",
        "fixed_host_ns",
        "stage",
    }
    optional = {"graph_max_seqs", "prefill_fixed_host_ns", "decode_fixed_host_ns"}
    p = ctx.params
    if (
        not required.issubset(p.keys())
        or not set(p.keys()).issubset(required | optional)
        or not _pos_int(p["kernels_per_step"])
        or not _nonneg_int(p["eager_per_kernel_ns"])
        or not _nonneg_int(p["graph_replay_ns"])
        or not _nonneg_int(p["graph_max_tokens"])
        or not _nonneg_int(p.get("graph_max_seqs", 0))
        or type(p["graph_prefill"]) is not bool
        or not _nonneg_int(p["fixed_host_ns"])
        or not _nonneg_int(p.get("prefill_fixed_host_ns", 0))
        or not _nonneg_int(p.get("decode_fixed_host_ns", 0))
        or not _valid_stage(p["stage"])
    ):
        raise ValueError("invalid launch_overhead_op parameters")

    kernels = p["kernels_per_step"]
    eager_ns = p["eager_per_kernel_ns"]
    graph_ns = p["graph_replay_ns"]
    graph_max_tokens = p["graph_max_tokens"]
    graph_max_seqs = p.get("graph_max_seqs", 0)
    graph_prefill = p["graph_prefill"]
    fixed_ns = p["fixed_host_ns"]
    prefill_fixed = p.get("prefill_fixed_host_ns", 0)
    decode_fixed = p.get("decode_fixed_host_ns", 0)

    def work(batch):
        _, prefill, decode, _, active_seqs, _ = batch[:6]
        tokens = prefill + decode
        has_graph = graph_max_tokens > 0 or graph_max_seqs > 0
        within_tokens = graph_max_tokens == 0 or tokens <= graph_max_tokens
        within_seqs = graph_max_seqs == 0 or active_seqs <= graph_max_seqs
        use_graph = has_graph and (prefill == 0 or graph_prefill) and within_tokens and within_seqs
        phase_fixed = prefill_fixed if prefill > 0 else decode_fixed
        overhead = fixed_ns + phase_fixed + (graph_ns if use_graph else kernels * eager_ns)
        return Fixed(overhead) if overhead > 0 else None

    return streams(1, p["stage"], work, lambda batch: Emit("next", batch))
