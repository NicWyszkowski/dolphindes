"""Tests for dolphindes.design."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dolphindes.design import jax_to_nlopt, tanh_projection


@pytest.mark.parametrize("eta", [0.3, 0.5])
def test_tanh_projection(eta):
    rho = jnp.linspace(0.0, 1.0, 101)

    # 0 and 1 are fixed for any beta.
    for beta in [1.0, 8.0, 64.0]:
        np.testing.assert_allclose(
            tanh_projection(jnp.array([0.0, 1.0]), beta, eta), [0.0, 1.0], atol=1e-14
        )

    # beta = 0 is the identity, with a unit (not NaN) gradient.
    np.testing.assert_array_equal(tanh_projection(rho, 0.0, eta), rho)
    grad = jax.grad(lambda r: tanh_projection(r, 0.0, eta).sum())(rho)
    np.testing.assert_array_equal(grad, np.ones_like(rho))

    # Large beta is the hard threshold at eta, away from eta.
    away = np.abs(rho - eta) > 0.05
    np.testing.assert_allclose(
        tanh_projection(rho, 1e3, eta)[away],
        (rho > eta)[away].astype(float),
        atol=1e-12,
    )


@pytest.fixture
def quadratic():
    """f(x) = x^T A x / 2 + b^T x, with value and gradient known in closed form."""
    rng = np.random.default_rng(0)
    n = 6
    a = rng.standard_normal((n, n))
    a = a @ a.T
    b = rng.standard_normal(n)
    x = rng.standard_normal(n)

    def f(x):
        return 0.5 * x @ jnp.asarray(a) @ x + jnp.asarray(b) @ x

    return a, b, x, f


def test_jax_to_nlopt_value_and_gradient(quadratic):
    a, b, x, f = quadratic
    grad = np.zeros_like(x)
    value = jax_to_nlopt(f)(x, grad)
    assert value == pytest.approx(0.5 * x @ a @ x + b @ x, rel=1e-12)
    # NLopt reads the gradient from the array it passed in.
    np.testing.assert_allclose(grad, a @ x + b, rtol=1e-12, atol=1e-12)


def test_jax_to_nlopt_without_gradient(quadratic):
    a, b, x, f = quadratic
    grad = np.array([])
    value = jax_to_nlopt(f)(x, grad)
    assert value == pytest.approx(0.5 * x @ a @ x + b @ x, rel=1e-12)
    assert grad.size == 0
