"""Component-local index for versioned slots."""

from __future__ import annotations

from dataclasses import dataclass

from infrarig.core.capacity import ObjectRef, Retire
from infrarig.core.visibility import View


@dataclass(frozen=True, slots=True)
class Entry:
    ref: ObjectRef
    version: int
    units: int


@dataclass(frozen=True, slots=True)
class SlotCache:
    """Immutable component-local key index over kernel-managed ``ObjectRef`` allocations.

    Mathematical Model:
        Maps cache keys ``k -> Entry(ref, version, units)``. Lookup succeeds if and only if
        the kernel visibility check ``view.query(entry.ref, entry.version) == 'Ready'``.
        ``evict()`` emits a kernel ``Retire(ref)`` proposal solely when ``obj.owner == actor``,
        ``not obj.retiring``, ``reader_count == 0``, and ``not obj.has_writer``, preserving
        in-flight lease safety under concurrent async reads or DMA writes.

    Reference(s):
        InfraRig ``ARCHITECTURE_V01.md`` §4 & §6; safe async block eviction modeled after
        vLLM V1 ``KVConnectorBase_V1`` and SGLang RadixCache pinning.

    Applicability:
        Single- or multi-tier cache state management backed by kernel ``Capacity`` pools.

    Simplifications & Omissions:
        - Stores flat string keys rather than hierarchical block-prefix radix trees (long shared
          prefixes must be keyed at explicit prefix boundaries by callers or batchers).
        - Lookup, install, and LRU list bookkeeping consume zero simulated time unless coupled
          with explicit host or link delays in caller components.
    """

    entries: tuple[tuple[str, Entry], ...] = ()

    def _find(self, key: str) -> Entry | None:
        return next((entry for name, entry in self.entries if name == key), None)

    def install(self, key: str, ref: ObjectRef, version: int, units: int) -> SlotCache:
        if not isinstance(key, str) or not key or not isinstance(ref, ObjectRef):
            raise ValueError("expected a nonempty cache key and ObjectRef")
        if type(version) is not int or version < 0 or type(units) is not int or units < 1:
            raise ValueError("expected a nonnegative version and positive integer units")
        if self._find(key) is not None:
            raise ValueError(f"evict {key!r} before replacing its allocation")
        return SlotCache((*self.entries, (key, Entry(ref, version, units))))

    def lookup(self, key: str, view: View) -> Entry | None:
        entry = self._find(key)
        if entry and view.query(entry.ref, entry.version) == "Ready":
            return entry
        return None

    def evict(self, key: str, view: View) -> tuple[SlotCache, Retire | None]:
        """Propose retirement from the current view. The kernel arbitrates at commit."""
        entry = self._find(key)
        if entry is None:
            return self, None
        obj = view.object(entry.ref)
        if obj is None:
            # A hidden pool and an expired generation both look absent.
            try:
                view.pool(entry.ref.pool)
            except ValueError:
                return self, None
        elif obj.owner != view.actor or obj.retiring or obj.reader_count or obj.has_writer:
            return self, None
        remaining = tuple(pair for pair in self.entries if pair[0] != key)
        return SlotCache(remaining), Retire(entry.ref) if obj is not None else None
