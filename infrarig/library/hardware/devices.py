"""Concrete heterogeneous accelerator specifications: GPU, NPU (Cube+Vector), TPU (MXU+VPU)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from infrarig.library.workspace import subsystem

from .base import (
    ComputeUnitSpec,
    DevicePorts,
    DeviceSpec,
    DispatchSpec,
    MemoryTierSpec,
    NodePorts,
    NodeSpec,
    device,
    node,
)


@dataclass(frozen=True)
class GPU(DeviceSpec):
    """Unified-compute GPU hardware specification (e.g. NVIDIA Hopper/Blackwell, AMD CDNA).

    Mathematical Model:
        Routes all compute operator families (``matmul``, ``attention``, ``linear_attn``, ``moe``,
        ``vector``, ``elementwise``) onto a single shared ``compute`` engine of reference capacity
        ``compute`` (FLOP/ns, normalized to FP16/BF16 dense) while scaling precision keys via
        ``precision_mult(key) = R_key / compute`` and charging bandwidth against a unified
        ``memory`` tier (HBM/GDDR, B/ns). Fallback order for unmapped keys: ``fp8 -> fp16 -> bf16``.

    Reference(s):
        NVIDIA RTX Blackwell Whitepaper (Appendix A, GB202), Hopper H100 & Blackwell B200 Datasheets.

    Applicability:
        Single- and multi-GPU serving simulations where all precision flavors share GPU SMs/CUs.

    Simplifications & Omissions:
        - Models aggregate sustained memory bandwidth rather than explicit L2 cache hit ratios,
          TMA asynchronous descriptor latencies, or power/thermal boost-clock droop.
    """

    compute: int  # reference dense compute rate (FLOP/ns, typically FP16/BF16)
    memory: int  # HBM/GDDR bandwidth (B/ns)
    compute_rates: Mapping[str, int] = field(default_factory=dict)
    memory_bytes: int | None = None
    copy_bw: int | None = None
    dispatch_spec: DispatchSpec = field(
        default_factory=lambda: DispatchSpec(
            "cuda_graph", eager_launch_ns=5_000, graph_launch_ns=2_000
        )
    )

    def __post_init__(self):
        rates = {
            "fp16": self.compute,
            "bf16": self.compute,
            **{k.lower(): v for k, v in self.compute_rates.items()},
        }
        unit = ComputeUnitSpec(
            "compute", self.compute, rates, fallback_order=("fp8", "fp16", "bf16")
        )
        mem = MemoryTierSpec("memory", self.memory, self.memory_bytes)
        copies = {}
        if self.copy_bw is not None:
            if type(self.copy_bw) is not int or self.copy_bw <= 0:
                raise ValueError("GPU.copy_bw must be a positive integer or None")
            copies["copy"] = self.copy_bw
        object.__setattr__(self, "_compute_specs", {"compute": unit})
        object.__setattr__(self, "_memory_specs", {"memory": mem})
        object.__setattr__(self, "_copy_specs", copies)

    @property
    def arch_family(self) -> str:
        return "gpu"

    @property
    def compute_specs(self) -> Mapping[str, ComputeUnitSpec]:
        return self._compute_specs

    @property
    def memory_specs(self) -> Mapping[str, MemoryTierSpec]:
        return self._memory_specs

    @property
    def primary_memory_name(self) -> str:
        return "memory"

    @property
    def op_routing(self) -> Mapping[str, str]:
        return {
            "default": "compute",
            "matmul": "compute",
            "attention": "compute",
            "linear_attn": "compute",
            "moe": "compute",
            "vector": "compute",
            "elementwise": "compute",
        }

    @property
    def copy_specs(self) -> Mapping[str, int]:
        return self._copy_specs

    @property
    def dispatch(self) -> DispatchSpec:
        return self.dispatch_spec


@dataclass(frozen=True)
class NPU(DeviceSpec):
    """Decoupled Cube + Vector NPU hardware specification (e.g. Huawei Ascend DaVinci 910B/910C).

    Mathematical Model:
        Splits compute contention across two physically independent engines sharing ``hbm`` memory:
        - ``cube`` (``op_kind in {'matmul', 'attention', 'linear_attn', 'moe', 'default'}``, fallback
          ``int8 -> fp16 -> bf16``).
        - ``vector`` (``op_kind in {'vector', 'elementwise'}``, fallback ``fp16 -> bf16``).
        Concurrent Cube GEMM and Vector elementwise streams execute in parallel unless both saturate
        ``hbm`` bandwidth (``memory`` tier).

    Reference(s):
        Huawei Ascend DaVinci Architecture (Cube Matrix Unit + Vector Unit decoupled pipeline).

    Applicability:
        NPUs supporting concurrent Cube/Vector dispatch (e.g., ACL Graph / Ascend inference).

    Simplifications & Omissions:
        - Omits on-chip Unified Buffer (UB) / L1 SRAM double-buffering capacity limits and explicit
          Cube-to-Vector synchronization barrier latencies beyond FIFO stream dependencies.
    """

    cube: int  # matrix cube engine reference FLOP/ns (e.g. FP16/BF16)
    vector: int  # vector engine reference FLOP/ns
    memory: int  # HBM bandwidth (B/ns)
    cube_rates: Mapping[str, int] = field(default_factory=dict)
    vector_rates: Mapping[str, int] = field(default_factory=dict)
    memory_bytes: int | None = None
    sdma_bw: int | None = None
    dispatch_spec: DispatchSpec = field(
        default_factory=lambda: DispatchSpec(
            "acl_graph", eager_launch_ns=6_000, graph_launch_ns=2_500
        )
    )

    def __post_init__(self):
        c_rates = {
            "fp16": self.cube,
            "bf16": self.cube,
            **{k.lower(): v for k, v in self.cube_rates.items()},
        }
        v_rates = {
            "fp16": self.vector,
            "bf16": self.vector,
            **{k.lower(): v for k, v in self.vector_rates.items()},
        }
        cube_unit = ComputeUnitSpec(
            "cube", self.cube, c_rates, fallback_order=("int8", "fp16", "bf16")
        )
        vec_unit = ComputeUnitSpec("vector", self.vector, v_rates, fallback_order=("fp16", "bf16"))
        mem = MemoryTierSpec("hbm", self.memory, self.memory_bytes)
        copies = {}
        if self.sdma_bw is not None:
            if type(self.sdma_bw) is not int or self.sdma_bw <= 0:
                raise ValueError("NPU.sdma_bw must be a positive integer or None")
            copies["sdma"] = self.sdma_bw
        object.__setattr__(self, "_compute_specs", {"cube": cube_unit, "vector": vec_unit})
        object.__setattr__(self, "_memory_specs", {"hbm": mem})
        object.__setattr__(self, "_copy_specs", copies)

    @property
    def arch_family(self) -> str:
        return "npu"

    @property
    def compute_specs(self) -> Mapping[str, ComputeUnitSpec]:
        return self._compute_specs

    @property
    def memory_specs(self) -> Mapping[str, MemoryTierSpec]:
        return self._memory_specs

    @property
    def primary_memory_name(self) -> str:
        return "hbm"

    @property
    def op_routing(self) -> Mapping[str, str]:
        return {
            "default": "cube",
            "matmul": "cube",
            "attention": "cube",
            "linear_attn": "cube",
            "moe": "cube",
            "vector": "vector",
            "elementwise": "vector",
        }

    @property
    def copy_specs(self) -> Mapping[str, int]:
        return self._copy_specs

    @property
    def dispatch(self) -> DispatchSpec:
        return self.dispatch_spec


@dataclass(frozen=True)
class TPU(DeviceSpec):
    """Systolic MXU + VPU accelerator specification (e.g. Google TPU v5p / v6e).

    Mathematical Model:
        Decouples systolic matrix unit ``mxu`` (``matmul``, ``attention``, ``linear_attn``, ``moe``,
        fallback ``fp8 -> int8 -> bf16``) from vector unit ``vpu`` (``vector``, ``elementwise``,
        fallback ``bf16 -> fp32``), defaulting to compiled XLA zero-launch dispatch (``0`` ns unless
        overridden via ``dispatch_spec``). Optionally mounts secondary ``vmem`` memory tier.

    Reference(s):
        Jouppi et al., TPU Architecture / Cloud TPU v5p & Trillium (v6e) XLA SPMD execution model.

    Applicability:
        TPU inference topologies contrasting decoupled MXU/VPU overlap and zero-launch XLA steps.

    Simplifications & Omissions:
        - ``vmem_bw`` / ``vmem_bytes`` mount an addressable workspace resource, yet ``derive_layer_params()``
          currently routes operator memory demands solely to ``primary_memory_name='hbm'`` without
          automatic VMEM spill modeling.
        - Omits ACI / ICI 3D torus hop routing latencies inside ``TPU`` itself (model via ``p2p_link``
          / ``rdma_path`` topologies).
    """

    mxu: int  # systolic matrix multiply unit reference FLOP/ns (typically BF16)
    vpu: int  # vector processing unit FLOP/ns
    memory: int  # HBM bandwidth (B/ns)
    mxu_rates: Mapping[str, int] = field(default_factory=dict)
    vpu_rates: Mapping[str, int] = field(default_factory=dict)
    memory_bytes: int | None = None
    vmem_bw: int | None = None
    vmem_bytes: int | None = None
    dispatch_spec: DispatchSpec = field(
        default_factory=lambda: DispatchSpec("xla_compiled", eager_launch_ns=0, graph_launch_ns=0)
    )

    def __post_init__(self):
        m_rates = {
            "bf16": self.mxu,
            "fp16": self.mxu,
            **{k.lower(): v for k, v in self.mxu_rates.items()},
        }
        v_rates = {
            "bf16": self.vpu,
            "fp32": self.vpu,
            **{k.lower(): v for k, v in self.vpu_rates.items()},
        }
        mxu_unit = ComputeUnitSpec("mxu", self.mxu, m_rates, fallback_order=("fp8", "int8", "bf16"))
        vpu_unit = ComputeUnitSpec("vpu", self.vpu, v_rates, fallback_order=("bf16", "fp32"))
        mems = {"hbm": MemoryTierSpec("hbm", self.memory, self.memory_bytes)}
        if self.vmem_bw is not None:
            mems["vmem"] = MemoryTierSpec("vmem", self.vmem_bw, self.vmem_bytes)
        object.__setattr__(self, "_compute_specs", {"mxu": mxu_unit, "vpu": vpu_unit})
        object.__setattr__(self, "_memory_specs", mems)

    @property
    def arch_family(self) -> str:
        return "tpu"

    @property
    def compute_specs(self) -> Mapping[str, ComputeUnitSpec]:
        return self._compute_specs

    @property
    def memory_specs(self) -> Mapping[str, MemoryTierSpec]:
        return self._memory_specs

    @property
    def primary_memory_name(self) -> str:
        return "hbm"

    @property
    def op_routing(self) -> Mapping[str, str]:
        return {
            "default": "mxu",
            "matmul": "mxu",
            "attention": "mxu",
            "linear_attn": "mxu",
            "moe": "mxu",
            "vector": "vpu",
            "elementwise": "vpu",
        }

    @property
    def dispatch(self) -> DispatchSpec:
        return self.dispatch_spec


@subsystem
def gpu(w, spec: GPU) -> DevicePorts:
    """Mount a GPU DeviceSpec (shorthand for device(spec))."""
    if not isinstance(spec, GPU):
        raise ValueError("expected a GPU spec")
    return device(spec).build(w)


@subsystem
def gpu_node(w, spec: NodeSpec) -> NodePorts:
    """Mount a NodeSpec (shorthand for node(spec))."""
    return node(spec).build(w)
