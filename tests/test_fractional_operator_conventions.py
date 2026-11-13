from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fpde_derivatives import caputo_l1_time
from fractional_weak_form import (
    FractionalOperatorSpec,
    SeparableWeakLibrary2D,
    adjoint_tests_1d,
    caputo_l1_adjoint_tests,
    caputo_l1_matrix,
    fourier_test_matrix,
    gl_matrix,
)


@pytest.mark.parametrize("n, n_rows", [(3, 3), (5, 5), (6, 5)])
def test_fourier_tests_include_all_paired_modes(n, n_rows):
    x = 2 * np.pi * np.arange(n) / n
    tests = fourier_test_matrix(x, max_mode=n)
    assert tests.shape == (n_rows, n)
    np.testing.assert_allclose(tests @ tests.T, np.eye(n_rows), atol=1e-12)


@pytest.mark.parametrize("order", [0.0, 1.0, 2.0])
def test_integer_l1_matrix_and_transpose_match_strong_stencil(order):
    t = np.linspace(0.0, 1.0, 9)
    h = t[1] - t[0]
    u = t**2 + 0.3 * t**3
    phi = np.vstack([np.ones_like(t), np.cos(t)])
    strong = caputo_l1_time(u, order, h)
    matrix = caputo_l1_matrix(t.size, order, h)
    np.testing.assert_allclose(matrix @ u, strong, atol=1e-12)
    np.testing.assert_allclose(caputo_l1_adjoint_tests(phi, t, order) @ u, phi @ strong, atol=1e-12)


@pytest.mark.parametrize("order", [0.6, 1.4])
@pytest.mark.parametrize("side", ["left", "right", "symmetric"])
def test_gl_caputo_uses_the_endpoint_of_each_one_sided_stencil(order, side):
    t = np.linspace(0.0, 1.0, 7)
    x = np.linspace(2.0, 3.0, 9)
    h = x[1] - x[0]
    profile = x**3 + x
    field = (1 + t[:, None]) * profile
    library = SeparableWeakLibrary2D(t, x, np.eye(t.size), np.eye(x.size))

    right_polynomial = np.full_like(x, profile[-1])
    left_polynomial = np.full_like(x, profile[0])
    if order > 1:
        right_polynomial += (x - x[-1]) * (profile[-1] - profile[-2]) / h
        left_polynomial += (x - x[0]) * (profile[1] - profile[0]) / h
    right = gl_matrix(x.size, order, h, "right") @ (profile - right_polynomial)
    left = gl_matrix(x.size, order, h, "left") @ (profile - left_polynomial)
    expected = {"left": left, "right": right, "symmetric": 0.5 * (left + right)}[side]
    spec = FractionalOperatorSpec("caputo", order, axis="x", side=side)
    tests = np.vstack([np.ones_like(x), np.sin(x)])
    np.testing.assert_allclose(adjoint_tests_1d(tests, x, spec) @ profile, tests @ expected, atol=1e-10)
    feature = library.weak_operator_feature(field, spec).reshape(field.shape)
    np.testing.assert_allclose(feature, library.dt * h * (1 + t[:, None]) * expected, atol=1e-12)
