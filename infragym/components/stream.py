"""Component-local FIFO execution streams."""

from __future__ import annotations

from dataclasses import dataclass

from infragym.core.events import Start


@dataclass(frozen=True, slots=True)
class StreamQueue:
    """One serial stream in a component's private state.

    The caller submits commands in FIFO order, returns dispatched starts to
    the kernel, and shares successful activity IDs across its streams. Only
    call complete() for a successful Finished event. Rejection, cancellation
    and lease lifetimes belong to the calling component.
    """

    pending: tuple[Start, ...] = ()
    active: str | None = None

    @property
    def idle(self) -> bool:
        return self.active is None and not self.pending

    def submit(self, command: Start) -> StreamQueue:
        if not isinstance(command, Start):
            raise ValueError("expected a Start command")
        if any(
            not isinstance(dep, str) or dep == command.activity_id for dep in command.dependencies
        ):
            raise ValueError("stream dependencies must name other local activities")
        return StreamQueue((*self.pending, command), self.active)

    def dispatch(self, ready: frozenset[str]) -> tuple[StreamQueue, Start | None]:
        """Dispatch at most the head, without consuming shared readiness."""
        if self.active is not None or not self.pending:
            return self, None
        head = self.pending[0]
        if not ready.issuperset(head.dependencies):
            return self, None
        return StreamQueue(self.pending[1:], head.activity_id), head

    def complete(self, activity_id: str) -> StreamQueue:
        if self.active is None or activity_id != self.active:
            raise ValueError(f"unexpected completion {activity_id!r}, active is {self.active!r}")
        return StreamQueue(self.pending)
