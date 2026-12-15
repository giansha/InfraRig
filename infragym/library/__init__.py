"""Discover and replace versioned model blocks on the existing assembly interface."""

from .catalog import components, describe, refine
from .ep import TokenBatch
from .hardware import GPU, GPUNode, gpu, gpu_node
from .recipes import paired_windows
from .runner import replay
from .workspace import Block, Workspace, subsystem


def templates():
    """Discover public builders alongside the component catalog."""
    from inspect import Parameter, signature

    def spec(builder):
        params = signature(builder).parameters
        return {
            "builder": f"infragym.library.{builder.__name__}",
            "required": [k for k, p in params.items() if k != "w" and p.default is Parameter.empty],
            "defaults": {
                k: p.default for k, p in params.items() if p.default is not Parameter.empty
            },
            "description": builder.__doc__,
        }

    return {fn.__name__ + "@1": spec(fn) for fn in (paired_windows, gpu, gpu_node)}


__all__ = [
    "Workspace",
    "Block",
    "subsystem",
    "templates",
    "components",
    "describe",
    "paired_windows",
    "refine",
    "replay",
    "GPU",
    "GPUNode",
    "TokenBatch",
    "gpu",
    "gpu_node",
]
