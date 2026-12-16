"""Component-local index for versioned slots."""

from __future__ import annotations

from dataclasses import dataclass

from infragym.core.capacity import ObjectRef, Retire
from infragym.core.visibility import View


@dataclass(frozen=True, slots=True)
class Entry:
    ref: ObjectRef
    version: int
    units: int


@dataclass(frozen=True, slots=True)
class SlotCache:
    """Immutable index over allocations managed by the kernel.

    The caller allocates, publishes and borrows. Units are descriptive only.
    A hit never substitutes for a lease or a version dependency on Start.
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
