"""Surface assembly: facet geometry, ds terms, and their invariants."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from formax import (
    P1,
    Constraints,
    Problem,
    assemble_scalar,
    build_space,
    dx,
    energy,
    prolong,
    residual,
    residual_full,
    solve,
    unit_square,
)
from formax.assemble import facet_geometry
from formax.elements import P2, tabulate
from formax.form import ds
from formax.mesh import facet_vertices
from tests import util

OUTWARD = {"left": (-1, 0), "right": (1, 0), "bottom": (0, -1), "top": (0, 1)}


# ---- kernels (module-level: identity-stable) ---------------------------------
def w_robin(u, du, q, p):
    """Robin BC as an ordinary surface energy: 0.5 a u^2 - a u_env u."""
    return 0.5 * p["alpha"] * u[0] ** 2 - p["alpha"] * p["u_env"] * u[0]


def w_neumann_top(u, du, q, p):
    """-g u with g = du/dn of sin(pi x) sin(pi y) at y = 1."""
    return jnp.pi * jnp.sin(jnp.pi * q.x[0]) * u[0]


def w_mms(u, du, q, p):
    """0.5 |grad u|^2 - f u with f manufactured for sin(pi x) sin(pi y)."""
    f = 2 * jnp.pi**2 * jnp.sin(jnp.pi * q.x[0]) * jnp.sin(jnp.pi * q.x[1])
    return 0.5 * (du[0, 0] ** 2 + du[0, 1] ** 2) - f * u[0]


def w_load(u, du, q, p):
    """Linear load: the residual rows are the boundary mass of the test set."""
    return u[0]


def w_one(q, p):
    """Field-free surface density 1: assembles the boundary length."""
    return jnp.asarray(1.0)


def w_nx(q, p):
    """Field-free surface density n_x: reads the outward normal."""
    return q.n[0]


# ---- facet geometry ----------------------------------------------------------
def test_facet_geometry_on_the_unit_square():
    data = unit_square(2, 3)
    ref = tabulate(P1, 2)
    for side, n_expect in OUTWARD.items():
        for cell, loc in data.facet_groups[side]:
            x_e = jnp.asarray(data.points[data.cells[cell]])
            n, ds_w, x_q = facet_geometry(x_e, jnp.asarray(loc), ref)
            assert onp.allclose(onp.asarray(n), n_expect, atol=1e-15)
            v = data.points[facet_vertices(data.cells, onp.array([[cell, loc]]))[0]]
            length = onp.linalg.norm(v[1] - v[0])
            assert float(ds_w.sum()) == pytest.approx(length, abs=1e-15)
            # quadrature points lie on the segment
            t = onp.asarray(x_q) - v[0]
            cross = t[:, 0] * (v[1] - v[0])[1] - t[:, 1] * (v[1] - v[0])[0]
            assert onp.allclose(cross, 0.0, atol=1e-15)


def test_facet_normals_stay_outward_under_an_affine_map():
    """The transpose-trap analogue for facets: structured meshes hide
    orientation bugs, so map the mesh through a random affine transform."""
    data = unit_square(2, 2)
    rng = onp.random.default_rng(11)
    amat = rng.normal(size=(2, 2))
    amat = amat @ amat.T + 2 * onp.eye(2)  # positive determinant, well away from 0
    pts = data.points @ amat.T + rng.normal(size=2)
    ref = tabulate(P1, 2)
    for side in OUTWARD:
        for cell, loc in data.facet_groups[side]:
            x_e = jnp.asarray(pts[data.cells[cell]])
            n, _, x_q = facet_geometry(x_e, jnp.asarray(loc), ref)
            n = onp.asarray(n)
            v = pts[facet_vertices(data.cells, onp.array([[cell, loc]]))[0]]
            tangent = v[1] - v[0]
            assert abs(n @ tangent) < 1e-12 * onp.linalg.norm(tangent)
            assert onp.linalg.norm(n) == pytest.approx(1.0, abs=1e-14)
            outward = onp.asarray(x_q).mean(axis=0) - pts[data.cells[cell]].mean(axis=0)
            assert n @ outward > 0


# ---- field-free surface functionals -------------------------------------------
def _load_problem(n=3, element=P1):
    space, groups, coords0 = build_space(unit_square(n, n), element)
    cons = {"u": Constraints.build(space, groups, dirichlet={})}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(energy(w_load, ds(groups, "right"), fields=("u",)),),
    )
    return problem, space, groups, coords0


def test_field_free_surface_term_assembles_the_side_length():
    problem, space, groups, coords0 = _load_problem()
    sol = {"u": jnp.zeros(space.n_dofs)}
    term = energy(w_one, ds(groups, "top", degree=1), fields=())
    got = assemble_scalar(problem, coords0, sol, {}, terms=(term,))
    assert float(got) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize(("side", "expect"), sorted((s, n[0]) for s, n in OUTWARD.items()))
def test_q_n_is_the_signed_outward_normal(side, expect):
    problem, space, groups, coords0 = _load_problem()
    sol = {"u": jnp.zeros(space.n_dofs)}
    term = energy(w_nx, ds(groups, side, degree=1), fields=())
    got = assemble_scalar(problem, coords0, sol, {}, terms=(term,))
    assert float(got) == pytest.approx(expect, abs=1e-14)


def test_boundary_length_shape_gradient_matches_finite_differences():
    """Facet normals and lengths are pure functions of coords (PHILOSOPHY
    §4): the shape derivative of a boundary integral needs no extra code."""
    problem, space, groups, coords0 = _load_problem()
    sol = {"u": jnp.zeros(space.n_dofs)}
    term = energy(w_one, ds(groups, "right", degree=1), fields=())

    def length(coords):
        return assemble_scalar(problem, coords, sol, {}, terms=(term,))

    g = jax.grad(length)(coords0)
    v = jnp.asarray(onp.random.default_rng(12).normal(size=coords0.shape))
    h = 1e-6
    fd = (length(coords0 + h * v) - length(coords0 - h * v)) / (2 * h)
    assert abs(float(jnp.vdot(g, v)) - float(fd)) < 1e-8


# ---- the invariant, extended --------------------------------------------------
@pytest.mark.parametrize("element", [P1, P2])
def test_grad_consistency_with_surface_terms(element):
    """THE invariant (grad(assemble_scalar . prolong) == residual), now
    with Robin and Neumann surface energies in the sum."""
    data = util.perturbed_unit_square(5, 5, seed=3)
    space, groups, coords0 = build_space(data, element)
    cons = {"u": Constraints.build(space, groups, dirichlet={"left": 0.0})}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(
            energy(util.w_mag, dx(groups, "domain"), fields=("u",)),
            energy(w_robin, ds(groups, "right"), fields=("u",)),
            energy(w_neumann_top, ds(groups, "top"), fields=("u",)),
        ),
    )
    params = {"nu": 1.7, "alpha": 2.0, "u_env": 3.0}
    cons_u = cons["u"]
    free = {"u": jnp.asarray(onp.random.default_rng(4).normal(size=cons_u.n_free))}

    def total_energy(f):
        sol = {"u": prolong(f["u"], coords0, space, cons_u, params)}
        return assemble_scalar(problem, coords0, sol, params)

    g = jax.grad(total_energy)(free)["u"]
    r = residual(free, coords0, problem, params)["u"]
    assert float(jnp.abs(g - r).max()) < 1e-13


# ---- physics: Robin exact, Neumann MMS -----------------------------------------
@pytest.mark.parametrize("element", [P1, P2])
def test_robin_recovers_the_exact_linear_solution(element):
    """-u'' = 0, u(0) = 0, u' + a(u - u_env) = 0 at x = 1 has the linear
    solution u = a u_env / (1 + a) x, exactly representable — the solve
    must hit it to solver tolerance."""
    space, groups, coords0 = build_space(unit_square(4, 4), element)
    cons = {"u": Constraints.build(space, groups, dirichlet={"left": 0.0})}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(
            energy(util.w_mag, dx(groups, "domain"), fields=("u",)),
            energy(w_robin, ds(groups, "right"), fields=("u",)),
        ),
    )
    alpha, u_env = 2.0, 3.0
    params = {"nu": 1.0, "alpha": alpha, "u_env": u_env}
    u = solve(problem, coords0, params)["u"]
    c = alpha * u_env / (1 + alpha)
    exact = c * space.dof_coords(coords0)[:, 0]
    assert float(jnp.abs(u - exact).max()) < 1e-10


def _neumann_mms(n):
    space, groups, coords0 = build_space(unit_square(n, n), P1)
    dirichlet = {"left": 0.0, "right": 0.0, "bottom": 0.0}
    cons = {"u": Constraints.build(space, groups, dirichlet=dirichlet)}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(
            energy(w_mms, dx(groups, "domain", degree=4), fields=("u",)),
            energy(w_neumann_top, ds(groups, "top", degree=4), fields=("u",)),
        ),
    )
    u = solve(problem, coords0, {})["u"]
    x = onp.asarray(coords0)
    exact = onp.sin(onp.pi * x[:, 0]) * onp.sin(onp.pi * x[:, 1])
    return float(jnp.abs(u - exact).max())


def test_neumann_mms_converges_at_second_order():
    e8, e16 = _neumann_mms(8), _neumann_mms(16)
    assert 3.0 < e8 / e16 < 5.5  # P1 nodal error shrinks ~4x per halving


# ---- determinism ---------------------------------------------------------------
def test_surface_rows_match_the_hand_boundary_mass_and_repeat_bitwise():
    n = 3
    problem, space, _groups, coords0 = _load_problem(n)
    sol = {"u": jnp.zeros(space.n_dofs)}
    rows = residual_full(sol, coords0, problem, {})["u"]
    x = onp.asarray(coords0)
    expected = onp.zeros(space.n_dofs)
    on_right = x[:, 0] == 1
    corner = on_right & ((x[:, 1] == 0) | (x[:, 1] == 1))
    expected[on_right] = 1 / n
    expected[corner] = 1 / (2 * n)  # side ends carry half a facet
    assert onp.allclose(onp.asarray(rows), expected, atol=1e-15)
    again = residual_full(sol, coords0, problem, {})["u"]
    assert (onp.asarray(rows) == onp.asarray(again)).all()


def test_facet_problem_jits_without_retracing():
    problem, space, _groups, coords0 = _load_problem()
    sol = {"u": jnp.ones(space.n_dofs)}
    traces = []

    @jax.jit
    def total(c):
        traces.append(1)
        return assemble_scalar(problem, c, sol, {})

    a = total(coords0)
    b = total(coords0 * 1.5)
    assert len(traces) == 1
    assert float(a) != float(b)
