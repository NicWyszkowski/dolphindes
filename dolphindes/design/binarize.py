"""Binarization of design densities."""

from __future__ import annotations

from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from jax.typing import ArrayLike
    from jaxtyping import Array, Float

__all__ = ["tanh_projection"]


def tanh_projection(
    rho: ArrayLike, beta: float, eta: float = 0.5
) -> Float[Array, "..."]:
    r"""Smoothed threshold projection of a density onto {0, 1}.

    .. math::

        \tilde\rho = \frac{\tanh(\beta\eta) + \tanh(\beta(\rho - \eta))}
        {\tanh(\beta\eta) + \tanh(\beta(1 - \eta))}

    maps [0, 1] onto [0, 1], keeping 0 and 1 fixed. As ``beta`` goes to 0 it
    approaches the identity, and ``beta = 0`` returns ``rho``. As ``beta`` grows it
    approaches the step function that is 0 below ``eta`` and 1 above it, so
    increasing ``beta`` over the course of an optimization drives the density towards
    a binary structure.

    Parameters
    ----------
    rho : array_like
        Density, with entries in [0, 1].
    beta : float
        Projection strength, nonnegative and finite. ``beta = 0`` is the identity;
        large ``beta`` is close to a hard threshold.
    eta : float, optional
        Threshold in [0, 1]. Default 0.5.

    Returns
    -------
    rho_proj : jax.Array
        Projected density, same shape as ``rho``.
    """
    # Cast to the dtype the formula returns, so both lax.cond branches match.
    rho = jnp.asarray(rho, dtype=jnp.result_type(rho, beta, eta, 1.0))

    def project(rho: Array) -> Array:
        t_eta = jnp.tanh(beta * eta)
        return (t_eta + jnp.tanh(beta * (rho - eta))) / (
            t_eta + jnp.tanh(beta * (1.0 - eta))
        )

    # The formula is 0/0 at beta = 0; its beta -> 0 limit is the identity.
    return jax.lax.cond(beta == 0, lambda rho: rho, project, rho)
