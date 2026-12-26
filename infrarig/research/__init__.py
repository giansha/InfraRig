"""Machine-readable CLI package for InfraRig v0.3B research workflows."""

from __future__ import annotations


def __getattr__(name: str):
    if name == "main":
        from .__main__ import main

        return main
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["main"]
