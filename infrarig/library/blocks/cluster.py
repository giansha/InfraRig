"""Network and cluster level block builders (fault injection, rate control)."""

from infrarig.library.workspace import Block


def rate_control(link):
    """Build a ``rate_control@1`` actor updating a bound ``flow`` capacity [B/ns] mid-simulation.

    Receives non-negative integer capacities on external port ``capacity`` (``0`` stalls in-flight
    transfers immediately via ``FlowNetwork.set_capacity``). See ``infrarig.components.comm.control``.
    """
    return Block("rate_control@1", bind={"link": link}, controls=(link,))
