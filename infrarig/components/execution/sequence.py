"""A credit-driven workload source for repeated two-phase jobs."""

from infrarig.core.events import Emit, Message


def pair_sequence(jobs):
    """Alternate first and second workers. The cursor counts returned credits."""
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
