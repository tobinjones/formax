"""Assembly invariants: grad-consistency, determinism, fixed-shape chunks."""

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
)
from formax.elements import P2
from formax.mesh import MeshData
from tests import util

ONE_TRIANGLE = MeshData(
    points=onp.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]),
    cells=onp.array([[0, 1, 2]]),
    cell_groups={"domain": onp.array([0])},
    facet_groups={},
)


def _sol(space, dofs):
    return {"u": jnp.asarray(dofs, dtype=jnp.float64)}, space


def test_hand_integrable_single_triangle():
    space, groups, coords0 = build_space(ONE_TRIANGLE, P1)
    cons = {"u": Constraints.build(space, groups, dirichlet={})}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(energy(util.w_mag, dx(groups, "domain"), fields=("u",)),),
    )
    params = {"nu": 1.0, "J": 2.0}
    sol = {"u": jnp.array([0.0, 1.0, 0.0])}  # u = x, grad u = (1, 0)
    e = assemble_scalar(problem, coords0, sol, params)
    assert float(e) == pytest.approx(0.25, abs=1e-15)  # 0.5 * |grad|^2 * area

    src = (energy(util.w_src, dx(groups, "domain"), fields=("u",)),)
    work = assemble_scalar(problem, coords0, sol, params, terms=src)
    assert float(work) == pytest.approx(-2.0 / 6.0, abs=1e-15)  # -J int x


@pytest.mark.parametrize("element", [P1, P2])
def test_grad_consistency_on_a_perturbed_mesh(element):
    """THE invariant: grad(assemble_scalar . prolong) == residual."""
    data = util.perturbed_unit_square(6, 6, seed=1)
    problem, space, _, coords0, params = util.poisson_problem(data, element=element)
    cons = problem.cons["u"]
    free = {"u": jnp.asarray(onp.random.default_rng(2).normal(size=cons.n_free))}

    def total_energy(f):
        sol = {"u": prolong(f["u"], coords0, space, cons, params)}
        return assemble_scalar(problem, coords0, sol, params)

    g = jax.grad(total_energy)(free)["u"]
    r = residual(free, coords0, problem, params)["u"]
    assert float(jnp.abs(g - r).max()) < 1e-13


def test_chunked_assembly_matches_vmap_bitwise():
    data = util.perturbed_unit_square(6, 6, seed=4)  # 72 cells; 7 pads to 77
    plain, _, _, coords0, params = util.poisson_problem(data)
    chunked, *_ = util.poisson_problem(data, batch_size=7)
    free = {"u": jnp.asarray(onp.random.default_rng(5).normal(size=plain.cons["u"].n_free))}
    r_plain = residual(free, coords0, plain, params)["u"]
    r_chunk = residual(free, coords0, chunked, params)["u"]
    assert (r_plain == r_chunk).all()
    e_plain = assemble_scalar(plain, coords0, {"u": jnp.ones(plain.fields["u"].n_dofs)}, params)
    e_chunk = assemble_scalar(chunked, coords0, {"u": jnp.ones(plain.fields["u"].n_dofs)}, params)
    assert float(e_plain) == float(e_chunk)


def test_assembly_is_deterministic_across_runs():
    data = util.perturbed_unit_square(5, 5, seed=6)
    problem, _, _, coords0, params = util.poisson_problem(data)
    free = {"u": jnp.asarray(onp.random.default_rng(7).normal(size=problem.cons["u"].n_free))}
    runs = [onp.asarray(residual(free, coords0, problem, params)["u"]) for _ in range(2)]
    assert onp.array_equal(runs[0], runs[1])
