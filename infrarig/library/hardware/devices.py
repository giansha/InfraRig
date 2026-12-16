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
    """Unified-compute GPU (e.g. NVIDIA Hopper/Blackwell, AMD CDNA).

    All operator kinds contend on a single shared physical ``compute`` flow
    resource, while ``compute_rates`` maps precision keys (e.g. 'fp8', 'fp4')
    to peak FLOP/ns multipliers.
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
    """Decoupled Cube + Vector NPU (e.g. Huawei Ascend DaVinci 910B/910C)."""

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
    """Systolic MXU + VPU accelerator (e.g. Google TPU v5p / v6e)."""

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
