"""Probes: phase-1 location, exact point evaluation, AD both ways.

Exactness tests run on a perturbed mesh — structured meshes have
symmetric per-cell Jacobians that hide transpose bugs in the gradient
path (the plan-001 lesson, applied to the probe pipeline too).
"""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from formax import P1, P2, Constraints, Probes, Problem, build_space, disk, dx, energy, solve
from tests import util


def _space(element=P1, nx=3, ny=3):
    data = util.perturbed_unit_square(nx, ny)
    return build_space(data, element)


def test_locate_finds_the_owning_cell_of_every_centroid():
    space, _, coords0 = _space()
    cells = space.cells.a
    centroids = onp.asarray(coords0)[cells].mean(axis=1)
    probes = Probes.locate(space, coords0, centroids)
    assert onp.array_equal(probes.cell.a, onp.arange(len(cells)))
    assert onp.allclose(probes.ref_coords.a, 1 / 3)


def test_locate_rejects_a_point_outside_the_mesh():
    space, _, coords0 = _space()
    with pytest.raises(ValueError, match=r"outside the mesh.*\n?"):
        Probes.locate(space, coords0, onp.array([[0.5, 0.5], [2.0, -1.0]]))
    with pytest.raises(ValueError, match="point 1"):
        Probes.locate(space, coords0, onp.array([[0.5, 0.5], [2.0, -1.0]]))


def test_a_probe_at_a_shared_vertex_is_deterministic_and_exact():
    space, _, coords0 = _space()
    corner = onp.asarray(coords0)[[0]]  # a mesh vertex: many owners tie
    a = Probes.locate(space, coords0, corner)
    b = Probes.locate(space, coords0, corner)
    assert a.cell.a[0] == b.cell.a[0]
    dofs = jnp.asarray(2.0 * onp.asarray(coords0)[:, 0] - onp.asarray(coords0)[:, 1])
    assert float(a.values(coords0, dofs)[0, 0]) == pytest.approx(
        2 * float(corner[0, 0]) - float(corner[0, 1]), abs=1e-14
    )


_POINTS = onp.array([[0.13, 0.41], [0.52, 0.19], [0.77, 0.66], [0.31, 0.88]])


def test_p1_probes_reproduce_a_linear_field_exactly():
    space, _, coords0 = _space(P1)
    xy = onp.asarray(coords0)
    dofs = jnp.asarray(2.0 * xy[:, 0] - 3.0 * xy[:, 1] + 1.0)
    probes = Probes.locate(space, coords0, _POINTS)
    vals = probes.values(coords0, dofs)
    grads = probes.grads(coords0, dofs)
    assert onp.allclose(vals[:, 0], 2 * _POINTS[:, 0] - 3 * _POINTS[:, 1] + 1, atol=1e-13)
    assert onp.allclose(grads[:, 0, :], [2.0, -3.0], atol=1e-13)


def test_p2_probes_reproduce_a_quadratic_field_exactly():
    space, _, coords0 = _space(P2)

    def f(x, y):
        return x**2 + x * y - y + 0.5

    xy = space.dof_coords(coords0)
    dofs = f(xy[:, 0], xy[:, 1])
    probes = Probes.locate(space, coords0, _POINTS)
    vals = probes.values(coords0, dofs)
    grads = probes.grads(coords0, dofs)
    x, y = _POINTS[:, 0], _POINTS[:, 1]
    assert onp.allclose(vals[:, 0], f(x, y), atol=1e-13)
    assert onp.allclose(grads[:, 0, 0], 2 * x + y, atol=1e-12)
    assert onp.allclose(grads[:, 0, 1], x - 1, atol=1e-12)


def test_probes_are_static_and_jit_stable():
    space, _, coords0 = _space()
    probes = Probes.locate(space, coords0, _POINTS)
    assert jax.tree_util.tree_leaves(probes) == []
    assert hash(probes) == hash(Probes.locate(space, coords0, _POINTS))
    traces = []

    @jax.jit
    def run(pr, coords, dofs):
        traces.append(1)
        return pr.grads(coords, dofs)

    dofs = jnp.asarray(onp.asarray(coords0)[:, 0])
    first = run(probes, coords0, dofs)
    second = run(probes, coords0, 2 * dofs)
    assert len(traces) == 1
    assert onp.array_equal(2 * onp.asarray(first), onp.asarray(second))
    assert onp.array_equal(onp.asarray(run(probes, coords0, dofs)), onp.asarray(first))


def test_value_gradient_wrt_dofs_is_the_interpolation_row():
    space, _, coords0 = _space(P2)
    probes = Probes.locate(space, coords0, _POINTS[:1])
    g = jax.grad(lambda d: probes.values(coords0, d)[0, 0])(jnp.zeros(space.n_dofs))
    row = onp.zeros(space.n_dofs)
    row[probes.cell_dofs.a[0]] = probes.shape_vals.a[0]
    assert onp.allclose(onp.asarray(g), row, atol=1e-15)


def test_probe_gradient_shape_derivative_matches_finite_differences():
    """grads depends on coords through the owning cell's Jacobian — the
    probe-moves-with-the-mesh fact, checked by AD vs central FD."""
    space, _, coords0 = _space(P1)
    xy = onp.asarray(coords0)
    dofs = jnp.asarray(onp.sin(xy[:, 0]) * xy[:, 1])
    probes = Probes.locate(space, coords0, _POINTS)

    def s(coords):
        g = probes.grads(coords, dofs)
        return jnp.sum(g[:, 0, 0] ** 2 + 0.5 * g[:, 0, 1])

    rng = onp.random.default_rng(3)
    direction = jnp.asarray(rng.uniform(-1, 1, coords0.shape))
    ad = float(jnp.vdot(jax.grad(s)(coords0), direction))
    eps = 1e-6
    fd = float((s(coords0 + eps * direction) - s(coords0 - eps * direction)) / (2 * eps))
    assert ad == pytest.approx(fd, rel=1e-6)


def test_probe_objective_is_linear_in_the_source_through_the_solve():
    """d|B|/dJ == |B|/J on a coarse wire disk: one jax.grad through the
    preconditioned solve and the probe gradient — the acceptance test's
    derivative path on a mesh that compiles fast."""
    data = disk({"wire": 0.01, "air": 0.1}, n_theta=8, n_rings={"wire": 2, "air": 3})
    space, groups, coords0 = build_space(data, P1)
    cons = {"A": Constraints.build(space, groups, dirichlet={"outer": 0.0})}
    problem = Problem(
        fields={"A": space},
        cons=cons,
        terms=(
            energy(util.w_mag, dx(groups, "wire"), fields=("A",)),
            energy(util.w_mag, dx(groups, "air"), fields=("A",)),
            energy(util.w_src, dx(groups, "wire"), fields=("A",)),
        ),
    )
    probes = Probes.locate(space, coords0, onp.array([[0.05, 0.0]]))

    def b_mag(j):
        a = solve(problem, coords0, {"nu": 1.0, "J": j})["A"]
        g = probes.grads(coords0, a)[0, 0]
        return jnp.hypot(g[1], -g[0])

    j0 = 1.0 / (onp.pi * 0.01**2)
    b = float(b_mag(j0))
    assert float(jax.grad(b_mag)(j0)) == pytest.approx(b / j0, rel=1e-8)
