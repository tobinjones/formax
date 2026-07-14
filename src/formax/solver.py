"""Newton solve over the free dofs, with structure-routed linear solvers.

The operator (the residual and its JVPs) is pure and matrix-free; the
linear solve is a pluggable backend; adjoints live once, above the
backends, in the implicit-function-theorem wrapper optx supplies
(PHILOSOPHY §9). We do not write our own Newton.
"""

import jax.numpy as jnp
import lineax as lx
import optimistix as optx
from jaxtyping import PyTree

from formax.assemble import Solution, residual
from formax.constraints import Constraints, prolong
from formax.form import Problem, Saddle, field_cons
from formax.space import Coords


def _free_part(u_full, cons: Constraints):
    """Free dof values of a full vector (the inverse gather of prolong)."""
    src = jnp.asarray(cons.src.a)
    keep = src >= 0
    return jnp.zeros(cons.n_free, dtype=u_full.dtype).at[src[keep]].set(u_full[keep])


def _residual_fn(free, args):
    coords, params, problem = args
    return residual(free, coords, problem, params)


def solve(
    problem: Problem,
    coords: Coords,
    params: PyTree,
    u0: Solution | None = None,
    *,
    rtol: float = 1e-8,
    atol: float = 1e-10,
    max_steps: int = 20,
    linear_solver: lx.AbstractLinearSolver | None = None,
    on_fail: str = "error",
) -> Solution:
    """Solves the problem and returns full (prolonged) dofs per field.

    Always Newton: on an affine residual, Newton from u0 converges in one
    step at the identical cost of a dedicated linear path, so there is no
    linear flag. Differentiation is by the implicit function theorem —
    one adjoint solve through the same linear backend.

    Args:
        problem: The phase-1 bundle.
        coords: The one dynamic geometry argument.
        params: The user parameter pytree.
        u0: Optional initial guess as full dofs per field.
        rtol: Relative tolerance, shared by Newton and the linear solver.
        atol: Absolute tolerance, likewise.
        max_steps: Newton step budget.
        linear_solver: Overrides the structure routing (any lineax solver).
        on_fail: "error" raises on non-convergence; "nan" lands in a later
            plan.

    Returns:
        {field: full dofs} at the solution.
    """
    if on_fail != "error":
        raise NotImplementedError('on_fail="nan" lands in a later plan')
    tags: frozenset = frozenset()
    if problem.structure == "spd":
        tags = frozenset({lx.positive_semidefinite_tag})
        if linear_solver is None:
            linear_solver = lx.CG(rtol=rtol, atol=atol)
    elif isinstance(problem.structure, Saddle):
        raise NotImplementedError("Saddle routing lands in a later plan")
    elif linear_solver is None:
        raise ValueError(
            "problem declares no structure (non-energy terms carry no "
            "guarantee): pass linear_solver= explicitly"
        )
    spaces = {n: fs for n, fs in problem.fields.items() if fs is not None}
    cons = {n: field_cons(problem.cons, n) for n in spaces}
    if u0 is None:
        free0 = {n: jnp.zeros(cons[n].n_free, dtype=coords.dtype) for n in spaces}
    else:
        free0 = {n: _free_part(u0[n], cons[n]) for n in spaces}
    sol = optx.root_find(
        _residual_fn,
        optx.Newton(rtol=rtol, atol=atol, linear_solver=linear_solver),
        free0,
        args=(coords, params, problem),
        max_steps=max_steps,
        adjoint=optx.ImplicitAdjoint(linear_solver=linear_solver),
        tags=tags,
        throw=True,
    )
    return {n: prolong(sol.value[n], coords, fs, cons[n], params) for n, fs in spaces.items()}
