"""The Jacobi preconditioner: diagonal correctness, routing, effectiveness."""

import jax
import jax.numpy as jnp
import lineax as lx
import numpy as onp

from formax import P1, Constraints, Problem, build_space, dx, energy, prolong, residual, solve
from formax.assemble import _jacobi_diag
from formax.constraints import restrict
from formax.form import ds
from formax.solver import jacobi_preconditioner
from tests import util
from tests.test_endtoend import _two_region
from tests.test_surface import w_robin


def _free_diag_by_dense_jacfwd(problem, coords, params, free):
    dense = jax.jacfwd(lambda f: residual(f, coords, problem, params)["u"])(free)["u"]
    return jnp.diagonal(dense)


def _free_diag_by_jacobi(problem, space, coords, params, free):
    cons = problem.cons["u"]
    sol = {"u": prolong(free["u"], coords, space, cons, params)}
    return restrict(_jacobi_diag(sol, coords, problem, params)["u"], cons)


def test_jacobi_diag_matches_the_dense_jacobian_diagonal():
    data = util.perturbed_unit_square(4, 4, seed=20)
    problem, space, _, coords0, params = util.poisson_problem(data)
    free = {"u": jnp.asarray(onp.random.default_rng(21).normal(size=problem.cons["u"].n_free))}
    got = _free_diag_by_jacobi(problem, space, coords0, params, free)
    want = _free_diag_by_dense_jacfwd(problem, coords0, params, free)
    assert float(jnp.abs(got - want).max()) < 1e-12


def test_jacobi_diag_includes_surface_terms():
    data = util.perturbed_unit_square(4, 4, seed=22)
    space, groups, coords0 = build_space(data, P1)
    cons = {"u": Constraints.build(space, groups, dirichlet={"left": 0.0})}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(
            energy(util.w_mag, dx(groups, "domain"), fields=("u",)),
            energy(w_robin, ds(groups, "right"), fields=("u",)),
        ),
    )
    params = {"nu": 1.0, "alpha": 5.0, "u_env": 1.0}
    free = {"u": jnp.zeros(cons["u"].n_free)}
    got = _free_diag_by_jacobi(problem, space, coords0, params, free)
    want = _free_diag_by_dense_jacfwd(problem, coords0, params, free)
    assert float(jnp.abs(got - want).max()) < 1e-12
    # the Robin block actually contributes: drop alpha and the diag changes
    plain = {"nu": 1.0, "alpha": 0.0, "u_env": 1.0}
    assert (
        float(jnp.abs(got - _free_diag_by_jacobi(problem, space, coords0, plain, free)).max()) > 0
    )


def test_preconditioned_default_matches_an_explicit_cg_override():
    problem, coords0, params = _two_region(n=8)
    u_default = solve(problem, coords0, params)["u"]  # spd route: Jacobi CG
    u_plain = solve(problem, coords0, params, linear_solver=lx.CG(rtol=1e-8, atol=1e-10))["u"]
    assert float(jnp.abs(u_default - u_plain).max()) < 1e-6


def test_jacobi_cuts_cg_iterations_under_material_contrast():
    """Tested at the lineax level: optimistix hides solver stats."""
    problem, coords0, params = _two_region(n=8, nu=(1.0, 1e4))
    free0 = {"u": jnp.zeros(problem.cons["u"].n_free)}
    r0 = residual(free0, coords0, problem, params)
    b = jax.tree_util.tree_map(jnp.negative, r0)

    def matvec(v):
        return jax.jvp(lambda f: residual(f, coords0, problem, params), (free0,), (v,))[1]

    op = lx.FunctionLinearOperator(
        matvec, jax.eval_shape(lambda: free0), tags=lx.positive_semidefinite_tag
    )
    cg = lx.CG(rtol=1e-8, atol=1e-10, max_steps=100_000)
    plain = lx.linear_solve(op, b, cg)
    prec = jacobi_preconditioner(problem, coords0, params, free0)
    jacobi = lx.linear_solve(op, b, cg, options={"preconditioner": prec})
    assert float(jnp.abs(jacobi.value["u"] - plain.value["u"]).max()) < 1e-6
    assert int(jacobi.stats["num_steps"]) < int(plain.stats["num_steps"])


def test_gradients_through_the_preconditioned_solve_match_fd():
    """The stop_gradient on the diagonal is load-bearing: AD through the
    default (Jacobi CG) solve must still agree with finite differences."""
    problem, coords0, _ = _two_region(n=8)

    def obj(nu1):
        from formax import PerRegion

        params = {"nu": PerRegion({"left_half": nu1, "right_half": 1e3}), "J": 1.0}
        return jnp.sum(solve(problem, coords0, params)["u"] ** 2)

    g = float(jax.grad(obj)(1.0))
    h = 1e-5
    fd = (obj(1.0 + h) - obj(1.0 - h)) / (2 * h)
    assert abs(g - float(fd)) < 1e-6 * max(1.0, abs(float(fd)))
