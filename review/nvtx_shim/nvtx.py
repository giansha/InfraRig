"""Minimal SGLang profiling shim backed by PyTorch's NVTX range API.

Only annotate(message, color=...) is used by the target scheduler helpers.
Colors are intentionally ignored. This module is injected solely into the
isolated profiling service and is not installed in the user's environment.
"""

from torch.cuda import nvtx as _nvtx


def annotate(message, color=None):
    return _nvtx.range(message)
