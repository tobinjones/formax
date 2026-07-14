"""Newton solve over the free dofs, with structure-routed linear solvers.

The operator (the residual and its JVPs) is pure and matrix-free; the
linear solve is a pluggable backend; adjoints live once, above the
backends, in the implicit-function-theorem wrapper optx supplies
(PHILOSOPHY §9). We do not write our own Newton.
"""

from typing import Any

import jax
import jax.numpy as jnp
import lineax as lx
import optimistix as optx
from jaxtyping import PyTree

from formax.assemble import Solution, _jacobi_diag, residual
from formax.constraints import Constraints, prolong, restrict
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


class _Preconditioned(lx.AbstractLinearSolver):
    """Delegates to an inner solver, injecting a fixed preconditioner into
    the lineax options (optimistix's Newton passes none). The same
    operator is injected on the transpose path — correct here because the
    Jacobi preconditioner is diagonal, hence its own transpose."""

    solver: lx.AbstractLinearSolver
    preconditioner: lx.AbstractLinearOperator

    def _options(self, options: dict[str, Any]) -> dict[str, Any]:
        return {**options, "preconditioner": self.preconditioner}

    def init(self, operator, options):
        return self.solver.init(operator, self._options(options))

    def compute(self, state, vector, options):
        return self.solver.compute(state, vector, self._options(options))

    def transpose(self, state, options):
        return self.solver.transpose(state, self._options(options))

    def conj(self, state, options):
        return self.solver.conj(state, self._options(options))

    def assume_full_rank(self):
        return self.solver.assume_full_rank()


def jacobi_preconditioner(
    problem: Problem,
    coords: Coords,
    params: PyTree,
    free0: dict[str, jax.Array],
) -> lx.AbstractLinearOperator:
    """The default Jacobi (inverse-diagonal) preconditioner over free dofs.

    Built once per solve at the initial guess and wrapped in stop_gradient
    — the stale-values licence of PHILOSOPHY §4: only convergence may
    depend on a preconditioner, never the answer. restrict of the full
    diagonal IS diag(P^T J P) up to the (standard, stated) Jacobi neglect
    of off-diagonal coupling: gather-form P with sign^2 = 1 sums each
    free dof's own diagonal entries. No zero-guard on the divide: a zero
    diagonal is a singularity symptom and should surface, not be masked.
    """
    spaces = {n: fs for n, fs in problem.fields.items() if fs is not None}
    cons = {n: field_cons(problem.cons, n) for n in spaces}
    sol0 = {n: prolong(free0[n], coords, fs, cons[n], params) for n, fs in spaces.items()}
    diag_full = _jacobi_diag(sol0, coords, problem, params)
    diag = jax.lax.stop_gradient({n: restrict(diag_full[n], cons[n]) for n in spaces})

    def apply(r):
        return jax.tree_util.tree_map(lambda a, d: a / d, r, diag)

    structure = jax.eval_shape(lambda: free0)
    return lx.FunctionLinearOperator(apply, structure, tags=lx.positive_semidefinite_tag)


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
        linear_solver: Overrides the structure routing entirely — an
            explicit solver is the user's whole choice, so no Jacobi
            preconditioner is injected into it.
        on_fail: "error" raises on non-convergence; "nan" lands in a later
            plan.

    Returns:
        {field: full dofs} at the solution.
    """
    if on_fail != "error":
        raise NotImplementedError('on_fail="nan" lands in a later plan')
    spaces = {n: fs for n, fs in problem.fields.items() if fs is not None}
    cons = {n: field_cons(problem.cons, n) for n in spaces}
    if u0 is None:
        free0 = {n: jnp.zeros(cons[n].n_free, dtype=coords.dtype) for n in spaces}
    else:
        free0 = {n: _free_part(u0[n], cons[n]) for n in spaces}
    tags: frozenset = frozenset()
    if problem.structure == "spd":
        tags = frozenset({lx.positive_semidefinite_tag})
        if linear_solver is None:
            prec = jacobi_preconditioner(problem, coords, params, free0)
            linear_solver = _Preconditioned(lx.CG(rtol=rtol, atol=atol), prec)
    elif isinstance(problem.structure, Saddle):
        raise NotImplementedError("Saddle routing lands in a later plan")
    elif linear_solver is None:
        raise ValueError(
            "problem declares no structure (non-energy terms carry no "
            "guarantee): pass linear_solver= explicitly"
        )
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
