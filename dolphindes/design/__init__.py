"""Convenience utilities for simple inverse design.

These are a few small helpers for designing structures to compare with bounds, not a
high-performance inverse design library. They are written in JAX, which is an
optional dependency (``pip install dolphindes[jax]``).
"""

from .adapters import jax_to_nlopt
from .binarize import tanh_projection

__all__ = ["jax_to_nlopt", "tanh_projection"]
