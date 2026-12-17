"""A credit-driven workload source for repeated two-phase jobs."""

from infrarig.core.events import Emit, Message


def pair_sequence(jobs):
    """Credit-feedback alternating two-worker sequence driver over static pairs of ``job@1``.

    Mathematical Model:
        Advances discrete cursor ``c in {0, ..., len(jobs)}`` one step per returned ``*_done``
        credit, alternating ``first`` (even ``c``) and ``second`` (odd ``c``) emissions so job
        ``c + 1`` starts strictly at ``t_end(c)``.

    Reference(s):
        InfraRig multi-stage refinement driver (``MODEL_LIBRARY.md``, ``paired_windows()``).

    Applicability:
        Closed sequential execution pairs for controlled compute/transfer overlap comparisons.

    Simplifications & Omissions:
        Strictly single in-flight sequential chaining across pairs (no sliding-window pipelining).
    """
    ports = ("first", "second")

    def react(cursor, event, view):
        if not isinstance(event, Message):
            raise ValueError("expected a sequence message")
        if event.port == "begin":
            if cursor is not None:
                raise ValueError("sequence already started")
            cursor = 0
        else:
            if (
                cursor is None
                or cursor >= len(jobs)
                or event.port != ports[cursor % 2] + "_done"
                or event.payload != jobs[cursor][0]
            ):
                raise ValueError("unexpected phase credit")
            cursor += 1
        if cursor == len(jobs):
            return cursor, ()
        return cursor, (Emit(ports[cursor % 2], jobs[cursor]),)

    return react
