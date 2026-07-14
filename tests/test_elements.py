"""Reference elements: partition of unity, quadrature exactness, caching."""

from math import factorial

import numpy as onp
import pytest

from formax.elements import P0, P1, _quad_rule, tabulate


@pytest.mark.parametrize("element", [P0, P1])
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_partition_of_unity(element, degree):
    ref = tabulate(element, degree)
    assert onp.allclose(ref.shape_vals.a.sum(axis=1), 1.0, atol=1e-14)
    assert onp.allclose(ref.grads_ref.a.sum(axis=1), 0.0, atol=1e-14)


def _exact_monomial(i: int, j: int) -> float:
    """Integral of x^i y^j over the reference triangle: i! j! / (i+j+2)!."""
    return factorial(i) * factorial(j) / factorial(i + j + 2)


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_quadrature_exactness(degree):
    pts, w = _quad_rule(degree)
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            got = float((w * pts[:, 0] ** i * pts[:, 1] ** j).sum())
            assert got == pytest.approx(_exact_monomial(i, j), abs=1e-15)


def test_weights_sum_to_triangle_area():
    for degree in (1, 2, 3, 4):
        _, w = _quad_rule(degree)
        assert w.sum() == pytest.approx(0.5, abs=1e-15)


def test_degree_beyond_available_rules_is_loud():
    with pytest.raises(ValueError, match="degree 9"):
        _quad_rule(9)


def test_tabulation_is_cached():
    assert tabulate(P1, 2) is tabulate(P1, 2)


def test_geometry_tables_are_p1_even_for_p0():
    ref = tabulate(P0, 2)
    assert ref.shape_vals.a.shape[1] == 1
    assert ref.geom_shape_vals.a.shape[1] == 3
    assert onp.allclose(ref.geom_grads_ref.a[0], [[-1, -1], [1, 0], [0, 1]])
