"""Network and cluster level block builders (fault injection, rate control)."""

from infrarig.library.workspace import Block


def rate_control(link):
    return Block("rate_control@1", bind={"link": link}, controls=(link,))
