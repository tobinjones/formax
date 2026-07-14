"""solve: Newton + CG against dense linear algebra; structure routing."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as onp
import pytest

from formax import (
    P1,
    Constraints,
    Problem,
    build_space,
    dx,
    flux,
    prolong,
    residual,
    solve,
    unit_square,
)
from tests import util


def test_solution_matches_dense_solve():
    data = util.perturbed_unit_square(3, 3, seed=8)
    problem, space, _, coords0, params = util.poisson_problem(data)
    cons = problem.cons["u"]
    u = solve(problem, coords0, params)["u"]

    free0 = {"u": jnp.zeros(cons.n_free)}
    k = jax.jacfwd(lambda f: residual(f, coords0, problem, params)["u"])(free0)["u"]
    b = -residual(free0, coords0, problem, params)["u"]
    dense = prolong(jnp.linalg.solve(k, b), coords0, space, cons, params)
    assert float(jnp.abs(u - dense).max()) < 1e-9


def test_newton_converges_in_one_step_on_affine_residuals():
    """One real step; optimistix's termination rule spends a second,
    confirming step, so max_steps=2 must suffice and the result must equal
    a single hand-computed Newton step from zero."""
    problem, space, _, coords0, params = util.poisson_problem()
    cons = problem.cons["u"]
    u = solve(problem, coords0, params, max_steps=2)["u"]

    free0 = {"u": jnp.zeros(cons.n_free)}
    k = jax.jacfwd(lambda f: residual(f, coords0, problem, params)["u"])(free0)["u"]
    step = jnp.linalg.solve(k, -residual(free0, coords0, problem, params)["u"])
    one_newton_step = prolong(step, coords0, space, cons, params)
    assert float(jnp.abs(u - one_newton_step).max()) < 1e-10


def test_initial_guess_is_accepted():
    problem, _, _, coords0, params = util.poisson_problem()
    u = solve(problem, coords0, params)
    again = solve(problem, coords0, params, u0=u, max_steps=2)
    assert float(jnp.abs(u["u"] - again["u"]).max()) < 1e-10


def k_poisson_flux(u, du, q, p):
    """The Poisson residual in flux form: f = -J, F = nu grad u."""
    return ((-p["J"] * jnp.ones_like(u), p["nu"] * du),)


def _flux_problem():
    space, groups, coords0 = build_space(unit_square(4, 4), P1)
    cons = {"u": Constraints.build(space, groups, dirichlet=dict.fromkeys(util.SIDES, 0.0))}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(flux(k_poisson_flux, dx(groups, "domain"), fields=("u",)),),
    )
    return problem, coords0


def test_no_structure_requires_an_explicit_solver():
    problem, coords0 = _flux_problem()
    assert problem.structure is None
    with pytest.raises(ValueError, match="linear_solver"):
        solve(problem, coords0, {"nu": 1.0, "J": 1.0})


def test_flux_kernel_with_explicit_solver_matches_energy_form():
    problem, coords0 = _flux_problem()
    params = {"nu": 1.0, "J": 1.0}
    u_flux = solve(
        problem, coords0, params, linear_solver=lx.Normal(lx.CG(rtol=1e-10, atol=1e-12))
    )["u"]
    energy_problem, _, _, coords0e, _ = util.poisson_problem()
    u_energy = solve(energy_problem, coords0e, params)["u"]
    assert float(jnp.abs(u_flux - u_energy).max()) < 1e-8


def test_repeated_solves_are_bitwise_identical():
    problem, _, _, coords0, params = util.poisson_problem()
    a = onp.asarray(solve(problem, coords0, params)["u"])
    b = onp.asarray(solve(problem, coords0, params)["u"])
    assert onp.array_equal(a, b)
