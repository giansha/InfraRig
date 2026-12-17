"""Sub-device, heterogeneous device, and node hardware abstractions.

Separates physical resource declarations from vendor-specific names so GPUs,
Ascend-style Cube/Vector NPUs, Google-style MXU/VPU TPUs, and custom user
accelerators mount cleanly onto the same simulation kernel and operator blocks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction

from infrarig.library.workspace import Resource, subsystem


def _rational_param(value: Fraction) -> int | str:
    return value.numerator if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _check_pos_int(value, label: str) -> None:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")


def _check_nonneg_int(value, label: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")


@dataclass(frozen=True)
class ComputeUnitSpec:
    """Physical sub-device compute engine normalizing multi-precision peaks onto one shared Flow.

    Mathematical Model:
        Declares a kernel ``Flow`` reference capacity ``C_base = base_rate`` [FLOP/ns] and optional
        precision peak table ``R_key = rates[key]``. Any operator running precision ``key`` uses
        exact rational speed ratio:

            precision_mult(key) = Fraction(rate_for(key), base_rate)

        When ``flow_demand = raw_flops / precision_mult``, the kernel integrates completion time as:

            T_compute = (raw_flops / precision_mult) / base_rate = raw_flops / R_key   [ns]

        allowing FP4/FP8/BF16/FP16/INT8 kernels dispatched onto the same engine to achieve their
        native peak ceilings alone while sharing hardware cycles fairly under concurrent multi-stream load.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` multi-precision hardware scaling; ``whitebox_operator_research_and_design.md``.

    Applicability:
        GPU Tensor/CUDA unified compute fabrics, NPU Cube vs Vector cores, and TPU MXU vs VPU arrays.

    Simplifications & Omissions:
        - Assumes clock frequency invariance under dynamic power/thermal limits and ignores reduced
          Tensor Core efficiency for narrow M/K/N matrix tiles (captured instead via operator ``MFU``
          or microbenchmark ``CalibrationStore`` anchors).
    """

    name: str
    base_rate: int  # reference FLOP/ns exposed as the kernel flow resource
    rates: Mapping[str, int] = field(default_factory=dict)
    fallback_order: tuple[str, ...] = ()

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("ComputeUnitSpec.name must be a nonempty string")
        _check_pos_int(self.base_rate, f"{self.name}.base_rate")
        normalized: dict[str, int] = {}
        for k, v in self.rates.items():
            if not isinstance(k, str) or not k.strip():
                raise ValueError(f"{self.name}: invalid compute rate key {k!r}")
            _check_pos_int(v, f"{self.name}.rates[{k!r}]")
            normalized[k.lower()] = v
        object.__setattr__(self, "rates", normalized)
        object.__setattr__(self, "fallback_order", tuple(k.lower() for k in self.fallback_order))

    def rate_for(self, compute_key: str, *, fallback: bool = True) -> int:
        key = compute_key.lower()
        if key in self.rates:
            return self.rates[key]
        if fallback:
            for alt in self.fallback_order:
                if alt in self.rates:
                    return self.rates[alt]
            return self.base_rate
        raise ValueError(f"compute unit {self.name!r} does not declare rate for {compute_key!r}")

    def precision_mult(self, compute_key: str, *, fallback: bool = True) -> int | str:
        """Exact rational peak multiplier (rate_for(key) / base_rate) for operator flows."""
        return _rational_param(
            Fraction(self.rate_for(compute_key, fallback=fallback), self.base_rate)
        )


@dataclass(frozen=True)
class MemoryTierSpec:
    """One physical memory tier (e.g. HBM, GDDR, on-chip VMEM/UB, Host DRAM)."""

    name: str
    bandwidth: int  # B/ns
    capacity_bytes: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("MemoryTierSpec.name must be a nonempty string")
        _check_pos_int(self.bandwidth, f"{self.name}.bandwidth")
        if self.capacity_bytes is not None:
            _check_pos_int(self.capacity_bytes, f"{self.name}.capacity_bytes")


@dataclass(frozen=True)
class DispatchSpec:
    """Kernel launch / graph replay characteristics for a device runtime."""

    mode: str = "eager_or_graph"
    eager_launch_ns: int = 0
    graph_launch_ns: int = 0

    def __post_init__(self):
        if not isinstance(self.mode, str) or not self.mode.strip():
            raise ValueError("DispatchSpec.mode must be a nonempty string")
        _check_nonneg_int(self.eager_launch_ns, "DispatchSpec.eager_launch_ns")
        _check_nonneg_int(self.graph_launch_ns, "DispatchSpec.graph_launch_ns")


@dataclass(frozen=True)
class DevicePorts:
    """Mounted resource handles for any DeviceSpec inside a Workspace."""

    arch_family: str
    compute_units: Mapping[str, Resource]
    memory_tiers: Mapping[str, Resource]
    copy_engines: Mapping[str, Resource]
    op_routing: Mapping[str, str]
    primary_memory_name: str

    def compute(self, op_kind: str = "default") -> Resource:
        """Resolve a physical compute engine by direct unit name or operator kind."""
        if op_kind in self.compute_units:
            return self.compute_units[op_kind]
        unit_name = self.op_routing.get(op_kind, self.op_routing["default"])
        return self.compute_units[unit_name]

    def memory(self, tier: str | None = None) -> Resource:
        """Resolve a physical memory tier handle (defaults to the primary device memory)."""
        return self.memory_tiers[self.primary_memory_name if tier is None else tier]

    def copy(self, name: str | None = None) -> Resource:
        """Resolve a physical copy/DMA engine handle."""
        if not self.copy_engines:
            raise KeyError("device does not declare any copy engines")
        if name is None:
            return next(iter(self.copy_engines.values()))
        return self.copy_engines[name]


class DeviceSpec(ABC):
    """Abstract base class for heterogeneous accelerators (GPU, NPU, TPU, CPU, custom).

    Mathematical Model:
        Represents an accelerator as orthogonal dictionaries of named ``ComputeUnitSpec`` engines
        (e.g. unified ``{'compute'}`` vs decoupled ``{'cube', 'vector'}`` or ``{'mxu', 'vpu'}``),
        named ``MemoryTierSpec`` bandwidth/capacity tiers, optional ``copy_specs`` DMA engines,
        a runtime ``DispatchSpec`` launch latency profile, and an ``op_routing`` mapping from
        semantic operator families (``matmul``, ``attention``, ``linear_attn``, ``moe``,
        ``elementwise``) to physical compute engines.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` layered hardware architecture (sub-device & device layers).

    Applicability:
        Homogeneous and mixed-vendor heterogeneous nodes (e.g., GPU + NPU / TPU pods).

    Simplifications & Omissions:
        - Separate engines in ``compute_specs`` (such as Cube and Vector on NPUs) do not share SM/core
          execution slots with each other unless mounted onto a shared underlying ``Flow`` resource,
          while memory tiers like ``primary_memory_name`` remain contended by all kernels.
    """

    @property
    @abstractmethod
    def arch_family(self) -> str: ...

    @property
    @abstractmethod
    def compute_specs(self) -> Mapping[str, ComputeUnitSpec]: ...

    @property
    @abstractmethod
    def memory_specs(self) -> Mapping[str, MemoryTierSpec]: ...

    @property
    @abstractmethod
    def primary_memory_name(self) -> str: ...

    @property
    @abstractmethod
    def op_routing(self) -> Mapping[str, str]:
        """Map operator kinds ('matmul', 'attention', 'linear_attn', 'moe', 'vector', 'default')."""

    @property
    def copy_specs(self) -> Mapping[str, int]:
        return {}

    @property
    def dispatch(self) -> DispatchSpec:
        return DispatchSpec()

    def compute_unit_name(self, op_kind: str = "default") -> str:
        if op_kind in self.compute_specs:
            return op_kind
        return self.op_routing.get(op_kind, self.op_routing["default"])

    def compute_unit_for(self, op_kind: str = "default") -> ComputeUnitSpec:
        return self.compute_specs[self.compute_unit_name(op_kind)]

    def memory_tier(self, name: str | None = None) -> MemoryTierSpec:
        return self.memory_specs[self.primary_memory_name if name is None else name]

    def rate_for(self, compute_key: str, *, op_kind: str = "default", fallback: bool = True) -> int:
        return self.compute_unit_for(op_kind).rate_for(compute_key, fallback=fallback)

    def precision_mult(
        self, compute_key: str, *, op_kind: str = "default", fallback: bool = True
    ) -> int | str:
        return self.compute_unit_for(op_kind).precision_mult(compute_key, fallback=fallback)

    def memory_capacity_bytes(self, tier: str | None = None) -> int | None:
        return self.memory_tier(tier).capacity_bytes

    def mount(self, w) -> DevicePorts:
        compute_ports = {
            name: w.flow(name, "FLOP/ns", unit.base_rate)
            for name, unit in self.compute_specs.items()
        }
        memory_ports = {
            name: w.flow(name, "B/ns", tier.bandwidth) for name, tier in self.memory_specs.items()
        }
        copy_ports = {name: w.flow(name, "B/ns", bw) for name, bw in self.copy_specs.items()}
        return DevicePorts(
            arch_family=self.arch_family,
            compute_units=compute_ports,
            memory_tiers=memory_ports,
            copy_engines=copy_ports,
            op_routing=dict(self.op_routing),
            primary_memory_name=self.primary_memory_name,
        )


@dataclass(frozen=True)
class NodeSpec:
    """Host node hardware model binding accelerator devices, intra-node interconnect, NIC, and CPU.

    Mathematical Model:
        Exposes one aggregate intra-node link ``local`` (B/ns), separate outbound ``tx`` and
        inbound ``rx`` NIC links (B/ns), and one aggregate host ``cpu`` stream capacity ``host``
        (cycle/ns) alongside per-device engines/memories mounted under ``{arch_family}{i}/...``.

    Reference(s):
        InfraRig ``MODEL_LIBRARY.md`` node-level abstraction.

    Applicability:
        Single-node or multi-node clusters where all accelerators in a node share one root
        PCIe/NVLink pool and unified network TX/RX NIC pipes.

    Simplifications & Omissions:
        - Collapses dual PCIe switches, NUMA socket affinity, and GPUDirect P2P meshes into a
          single shared ``local`` rate resource (multi-hop asymmetric topologies must mount extra
          links in user workspaces).
    """

    devices: tuple[DeviceSpec, ...]
    local: int  # aggregate intra-node interconnect B/ns
    tx: int  # outbound NIC B/ns
    rx: int  # inbound NIC B/ns
    host: int  # aggregate host CPU cycles/ns

    def __post_init__(self):
        if not self.devices or any(not isinstance(d, DeviceSpec) for d in self.devices):
            raise ValueError("NodeSpec.devices must be a nonempty tuple of DeviceSpec instances")
        _check_pos_int(self.local, "NodeSpec.local")
        _check_pos_int(self.tx, "NodeSpec.tx")
        _check_pos_int(self.rx, "NodeSpec.rx")
        _check_pos_int(self.host, "NodeSpec.host")


@dataclass(frozen=True)
class NodePorts:
    """Mounted handles for a node's devices, intra-node link, NIC directions, and host CPU."""

    devices: tuple[DevicePorts, ...]
    local: Resource
    tx: Resource
    rx: Resource
    host: Resource


@subsystem
def device(w, spec: DeviceSpec) -> DevicePorts:
    """Mount any DeviceSpec (GPU, NPU, TPU, or custom accelerator) into a Workspace."""
    if not isinstance(spec, DeviceSpec):
        raise ValueError("expected a DeviceSpec instance")
    return spec.mount(w)


@subsystem
def node(w, spec: NodeSpec) -> NodePorts:
    """Mount a homogeneous or heterogeneous node with local interconnect, NICs, and host CPU."""
    if not isinstance(spec, NodeSpec):
        raise ValueError("expected a NodeSpec instance")
    mounted = tuple(
        w.add(f"{dev.arch_family}{i}", device(dev)) for i, dev in enumerate(spec.devices)
    )
    return NodePorts(
        devices=mounted,
        local=w.flow("local", "B/ns", spec.local),
        tx=w.flow("tx", "B/ns", spec.tx),
        rx=w.flow("rx", "B/ns", spec.rx),
        host=w.flow("host", "cycle/ns", spec.host),
    )
