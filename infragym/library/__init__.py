"""Discover and replace versioned model blocks on the existing assembly interface."""

from .catalog import components, describe, refine
from .recipes import paired_windows

__all__ = ["components", "describe", "paired_windows", "refine"]
