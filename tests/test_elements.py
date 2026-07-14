"""Reference elements: partition of unity, quadrature exactness, caching."""

from math import factorial

import numpy as onp
import pytest

from formax.elements import (
    LOCAL_FACET_VERTS,
    P0,
    P1,
    P2,
    REF_VERTS,
    _quad_rule,
    _quad_rule_1d,
    tabulate,
)


@pytest.mark.parametrize("element", [P0, P1, P2])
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


# ---- P2 ----------------------------------------------------------------------
P2_NODES = onp.concatenate([REF_VERTS, REF_VERTS[LOCAL_FACET_VERTS].mean(axis=1)])


def test_p2_kronecker_delta_at_its_nodes():
    """Pins the local ordering: vertices 0-2, then edge dof 3+k at the
    midpoint of local facet k."""
    from formax.elements import _p2_vals

    assert onp.allclose(_p2_vals(P2_NODES), onp.eye(6), atol=1e-15)


def test_p2_reproduces_a_quadratic_exactly():
    """A quadratic interpolated at the 6 nodes is reproduced exactly —
    values and gradients — at every quadrature point."""
    poly = lambda p: p[:, 0] ** 2 + 2 * p[:, 0] * p[:, 1] - 3 * p[:, 1] + 1  # noqa: E731
    grad = lambda p: onp.stack([2 * p[:, 0] + 2 * p[:, 1], 2 * p[:, 0] - 3], axis=1)  # noqa: E731
    dofs = poly(P2_NODES)
    ref = tabulate(P2, 4)
    pts = ref.q_pts.a
    assert onp.allclose(ref.shape_vals.a @ dofs, poly(pts), atol=1e-14)
    got = onp.einsum("qbe,b->qe", ref.grads_ref.a, dofs)
    assert onp.allclose(got, grad(pts), atol=1e-14)


# ---- 1D rules and facet tables ----------------------------------------------
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_1d_quadrature_exactness(degree):
    s, w = _quad_rule_1d(degree)
    for i in range(degree + 1):
        exact = (1 - (-1) ** (i + 1)) / (i + 1)  # int_{-1}^{1} s^i ds
        assert float((w * s**i).sum()) == pytest.approx(exact, abs=1e-15)


def test_1d_degree_beyond_available_rules_is_loud():
    with pytest.raises(ValueError, match="degree 9"):
        _quad_rule_1d(9)


@pytest.mark.parametrize("element", [P0, P1, P2])
@pytest.mark.parametrize("degree", [1, 2, 4])
def test_facet_points_lie_on_their_edge(element, degree):
    ref = tabulate(element, degree)
    s = ref.facet_q_1d.a
    t = (s[:, None] + 1) / 2
    for k, (a, b) in enumerate(LOCAL_FACET_VERTS):
        expect = REF_VERTS[a] + t * (REF_VERTS[b] - REF_VERTS[a])
        vals = ref.facet_shape_vals.a[k]
        # partition of unity per edge, gradients sum to zero per edge
        assert onp.allclose(vals.sum(axis=1), 1.0, atol=1e-14)
        assert onp.allclose(ref.facet_grads_ref.a[k].sum(axis=1), 0.0, atol=1e-14)
        # the embedded points reproduce linear coordinates via the P1 table
        if element is P1:
            assert onp.allclose(vals @ REF_VERTS, expect, atol=1e-14)


@pytest.mark.parametrize(("element", "n_support"), [(P0, 1), (P1, 2), (P2, 3)])
def test_facet_tables_have_exactly_the_supported_columns(element, n_support):
    """On facet k, l_k = 0 kills every basis function not living on that
    edge — full n_b columns stay honest because the rest are zeros."""
    ref = tabulate(element, 4)
    for k in range(3):
        vals = ref.facet_shape_vals.a[k]
        nonzero = onp.abs(vals).max(axis=0) > 1e-14
        assert nonzero.sum() == n_support
        if element is P1:
            assert set(onp.nonzero(nonzero)[0]) == set(LOCAL_FACET_VERTS[k])
        if element is P2:
            assert set(onp.nonzero(nonzero)[0]) == set(LOCAL_FACET_VERTS[k]) | {3 + k}
