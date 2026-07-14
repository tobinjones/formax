"""End-to-end acceptance: the plan-001 exit criteria.

Mirrors EXAMPLE.py minus gmsh: manufactured solution, Dirichlet reactions,
per-region materials, and differentiation through the whole solve.
"""

import subprocess
import sys
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from formax import (
    P1,
    P2,
    Constraints,
    PerRegion,
    Probes,
    Problem,
    assemble_scalar,
    build_space,
    disk,
    ds,
    dx,
    energy,
    flux,
    from_gmsh_file,
    from_gmsh_model,
    from_meshio,
    prolong,
    residual,
    residual_full,
    restrict,
    solve,
    unit_square,
)
from tests import util

PUBLIC_API = [
    "P1",
    "P2",
    "Constraints",
    "PerRegion",
    "Probes",
    "Problem",
    "assemble_scalar",
    "build_space",
    "disk",
    "ds",
    "dx",
    "energy",
    "flux",
    "from_gmsh_file",
    "from_gmsh_model",
    "from_meshio",
    "prolong",
    "residual",
    "residual_full",
    "restrict",
    "solve",
    "unit_square",
]
_USED = (
    P1,
    P2,
    Constraints,
    PerRegion,
    Probes,
    Problem,
    assemble_scalar,
    build_space,
    disk,
    ds,
    dx,
    energy,
    flux,
    from_gmsh_file,
    from_gmsh_model,
    from_meshio,
    prolong,
    residual,
    residual_full,
    restrict,
    solve,
    unit_square,
)


def test_public_surface_is_exactly_what_this_file_imports():
    import formax

    assert sorted(formax.__all__) == sorted(PUBLIC_API)
    assert len(_USED) == len(PUBLIC_API)


def test_import_is_side_effect_free_and_adapter_free():
    code = (
        "import sys, formax, jax; "
        "assert jax.config.jax_enable_x64 is False, 'import mutated jax config'; "
        "assert not {'gmsh', 'meshio', 'matplotlib'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---- manufactured solution -------------------------------------------------
def w_mms(u, du, q, p):
    """0.5 |grad u|^2 - f u with f manufactured for u = sin(pi x) sin(pi y)."""
    f = 2 * jnp.pi**2 * jnp.sin(jnp.pi * q.x[0]) * jnp.sin(jnp.pi * q.x[1])
    return 0.5 * (du[0, 0] ** 2 + du[0, 1] ** 2) - f * u[0]


def w_minus_f(q, p):
    """The field-free density -f, for the reaction-balance cross-check."""
    return -2 * jnp.pi**2 * jnp.sin(jnp.pi * q.x[0]) * jnp.sin(jnp.pi * q.x[1])


def _mms(n, element=P1):
    space, groups, coords0 = build_space(unit_square(n, n), element)
    cons = {"u": Constraints.build(space, groups, dirichlet=dict.fromkeys(util.SIDES, 0.0))}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(energy(w_mms, dx(groups, "domain", degree=4), fields=("u",)),),
    )
    u = solve(problem, coords0, {})["u"]
    x = onp.asarray(space.dof_coords(coords0))
    exact = onp.sin(onp.pi * x[:, 0]) * onp.sin(onp.pi * x[:, 1])
    return problem, coords0, u, float(jnp.abs(u - exact).max())


def test_mms_converges_at_second_order():
    *_, e8 = _mms(8)
    *_, e16 = _mms(16)
    assert 3.0 < e8 / e16 < 5.5  # P1 nodal error shrinks ~4x per halving


def test_p2_mms_converges_at_third_order_or_better():
    *_, e8 = _mms(8, P2)
    *_, e16 = _mms(16, P2)
    assert e8 / e16 > 6.0  # O(h^3) says 8x; superconvergence may beat it


def test_p2_gradient_wrt_material_constant_matches_finite_differences():
    data = util.perturbed_unit_square(4, 4, seed=13)
    problem, *_, coords0, _ = util.poisson_problem(data, element=P2)

    def obj(nu):
        return jnp.sum(solve(problem, coords0, {"nu": nu, "J": 1.0})["u"] ** 2)

    g = float(jax.grad(obj)(1.5))
    h = 1e-5
    fd = (obj(1.5 + h) - obj(1.5 - h)) / (2 * h)
    assert abs(g - float(fd)) < 1e-6 * max(1.0, abs(float(fd)))


def test_dirichlet_reactions_balance_the_source():
    """Sum of residual_full rows at the solution equals the discrete -int f
    exactly: the free rows vanish and the hat functions sum to one."""
    problem, coords0, u, _ = _mms(8)
    rows = residual_full({"u": u}, coords0, problem, {})["u"]
    total_f = assemble_scalar(
        problem,
        coords0,
        {"u": u},
        {},
        terms=(energy(w_minus_f, dx_from(problem), fields=()),),
    )
    assert float(jnp.abs(rows.sum() - total_f)) < 1e-8


def dx_from(problem):
    """The MMS problem's own measure (same cells, same degree)."""
    return problem.terms[0].measure


# ---- two regions, PerRegion ------------------------------------------------
def _two_region(n=16, nu=(1.0, 3.0)):
    data = unit_square(n, n)
    centroids = data.points[data.cells].mean(axis=1)
    left = onp.nonzero(centroids[:, 0] < 0.5)[0]
    right = onp.nonzero(centroids[:, 0] >= 0.5)[0]
    data = replace(data, cell_groups={"left_half": left, "right_half": right})
    space, groups, coords0 = build_space(data, P1)
    cons = {"u": Constraints.build(space, groups, dirichlet={"left": 0.0, "right": 0.0})}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=tuple(
            energy(w, dx(groups, g), fields=("u",))
            for g in ("left_half", "right_half")
            for w in (util.w_mag, util.w_src)
        ),
    )
    params = {"nu": PerRegion({"left_half": nu[0], "right_half": nu[1]}), "J": 1.0}
    return problem, coords0, params


def test_two_region_solution_matches_the_1d_analytic_profile():
    nu1, nu2, j = 1.0, 3.0, 1.0
    problem, coords0, params = _two_region()
    u = onp.asarray(solve(problem, coords0, params)["u"])
    x = onp.asarray(coords0)[:, 0]
    c = -j * (3 * nu1 + nu2) / (4 * (nu1 + nu2))
    exact = onp.where(
        x < 0.5,
        -(j * x**2 / 2 + c * x) / nu1,
        (j * (1 - x**2) / 2 + c * (1 - x)) / nu2,
    )
    assert onp.abs(u - exact).max() < 2e-3


def test_missing_region_is_loud_at_lowering():
    problem, coords0, _ = _two_region()
    bad = {"nu": PerRegion({"left_half": 1.0}), "J": 1.0}
    free0 = {"u": jnp.zeros(problem.cons["u"].n_free)}
    with pytest.raises(KeyError, match=r"right_half.*split-source"):
        residual(free0, coords0, problem, bad)


def test_gradient_wrt_material_constants_matches_finite_differences():
    problem, coords0, _ = _two_region(n=8)

    def obj(values):
        params = {"nu": PerRegion({"left_half": values[0], "right_half": values[1]}), "J": 1.0}
        return jnp.sum(solve(problem, coords0, params)["u"] ** 2)

    v0 = jnp.array([1.0, 3.0])
    g = jax.grad(obj)(v0)
    for i in range(2):
        h = 1e-5 * jnp.zeros(2).at[i].set(1.0)
        fd = (obj(v0 + h) - obj(v0 - h)) / (2e-5)
        assert float(abs(g[i] - fd)) < 1e-6 * max(1.0, float(abs(fd)))


def test_gradient_wrt_coords_matches_finite_differences():
    data = util.perturbed_unit_square(4, 4, seed=9)
    problem, _, _, coords0, params = util.poisson_problem(data)

    def obj(coords):
        return jnp.sum(solve(problem, coords, params)["u"] ** 2)

    g = jax.grad(obj)(coords0)
    v = jnp.asarray(onp.random.default_rng(10).normal(size=coords0.shape))
    h = 1e-6
    fd = (obj(coords0 + h * v) - obj(coords0 - h * v)) / (2 * h)
    ad = float(jnp.vdot(g, v))
    assert abs(ad - float(fd)) < 1e-5 * max(1.0, abs(float(fd)))


# ---- phase-2 purity ---------------------------------------------------------
def test_jitted_objective_does_not_retrace_across_parameter_values():
    problem, _, _, coords0, _ = util.poisson_problem()
    traces = []

    @jax.jit
    def obj(nu):
        traces.append(1)
        return jnp.sum(solve(problem, coords0, {"nu": nu, "J": 1.0})["u"] ** 2)

    a, b = obj(1.0), obj(2.0)
    assert len(traces) == 1
    assert float(a) != float(b)
