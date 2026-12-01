"""Adapters between JAX objectives and external optimizers."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

__all__ = ["jax_to_nlopt"]

NloptCallback = Callable[[NDArray[np.float64], NDArray[np.float64]], float]


def jax_to_nlopt(f: Callable[[Any], Any]) -> NloptCallback:
    """Wrap a JAX function into NLopt's ``(x, grad) -> float`` convention.

    NLopt calls an objective or constraint as ``f(x, grad)``: it returns the value at
    ``x`` and, when ``grad.size > 0``, writes the gradient into ``grad`` in place.

    Parameters
    ----------
    f : callable
        A JAX function ``x -> scalar``.

    Returns
    -------
    callback : callable
        ``callback(x, grad) -> float`` for NLopt.

    Raises
    ------
    RuntimeError
        If JAX is not configured for 64-bit precision.
    """
    if not jax.config.read("jax_enable_x64"):
        raise RuntimeError(
            "jax_to_nlopt requires 64-bit JAX, or gradients are silently computed in "
            "float32. Run `jax.config.update('jax_enable_x64', True)` at startup."
        )

    value_and_grad = jax.value_and_grad(f)

    def callback(x: NDArray[np.float64], grad: NDArray[np.float64]) -> float:
        if grad.size == 0:
            return float(f(jnp.asarray(x)))
        val, g = value_and_grad(jnp.asarray(x))
        grad[:] = np.asarray(g)
        return float(val)

    return callback
