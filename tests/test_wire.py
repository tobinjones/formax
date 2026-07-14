"""Wire acceptance: EXAMPLE.py's magnetostatics minus gmsh and probes.

    -div(nu grad A_z) = J_z,  A_z = 0 at r = R
    wire radius a with uniform J_z = I / (pi a^2); air outside; nu = 1/mu0.
    A_z(0) = mu0 I / (4 pi) + mu0 I ln(R/a) / (2 pi).

The mesh is the built-in polar disk, so the wire is an inscribed polygon:
n_theta = 32 carries a ~0.64% area deficit (sin(x)/x at x = 2 pi / 32),
which floors every comparison against the round-wire analytics — the
tolerances below come from that geometry error, not from h.
"""

import jax
import numpy as onp
import pytest

from formax import (
    P1,
    P2,
    Constraints,
    Problem,
    assemble_scalar,
    build_space,
    disk,
    ds,
    dx,
    energy,
    residual_full,
    solve,
)

MU0 = 4e-7 * onp.pi
CURRENT, A_WIRE, R_OUT = 1.0, 0.01, 0.1
EXACT_A0 = MU0 * CURRENT / (4 * onp.pi) + MU0 * CURRENT * onp.log(R_OUT / A_WIRE) / (2 * onp.pi)


def w_mag(A, dA, q, p):
    """Field energy density 0.5 nu |grad A|^2."""
    return 0.5 * p["nu"] * (dA[0, 0] ** 2 + dA[0, 1] ** 2)


def w_source(A, dA, q, p):
    """Source work -J A: its own Term over the wire measure only (the
    split-source pattern) — the measure restriction scopes J."""
    return -p["J"] * A[0]


def w_current(q, p):
    """Field-free density J: assembles the discrete wire current."""
    return p["J"]


def w_ampere(A, dA, q, p):
    """Ampere's law as a surface density: H_t integrated CCW along the rim
    is -nu dA/dn, and its loop integral is the enclosed current."""
    return -p["nu"] * (dA[0, 0] * q.n[0] + dA[0, 1] * q.n[1])


def _params(j=CURRENT / (onp.pi * A_WIRE**2)):
    return {"nu": 1.0 / MU0, "J": j}


_CACHE: dict[str, tuple] = {}


def _solved(element):
    """One solve per element, shared by the checks below."""
    if element.name not in _CACHE:
        data = disk({"wire": A_WIRE, "air": R_OUT}, n_theta=32, n_rings={"wire": 4, "air": 12})
        space, groups, coords0 = build_space(data, element)
        cons = {"A": Constraints.build(space, groups, dirichlet={"outer": 0.0})}
        problem = Problem(
            fields={"A": space},
            cons=cons,
            terms=(
                energy(w_mag, dx(groups, "wire"), fields=("A",)),
                energy(w_mag, dx(groups, "air"), fields=("A",)),
                energy(w_source, dx(groups, "wire"), fields=("A",)),
            ),
        )
        A = solve(problem, coords0, _params())["A"]
        _CACHE[element.name] = (problem, groups, coords0, A)
    return _CACHE[element.name]


def _discrete_current(problem, groups, coords0, A):
    term = energy(w_current, dx(groups, "wire", degree=1), fields=())
    return float(assemble_scalar(problem, coords0, {"A": A}, _params(), terms=(term,)))


@pytest.mark.parametrize("element", [P1, P2])
def test_center_value_matches_the_analytic_wire(element):
    *_, A = _solved(element)
    assert float(A[0]) == pytest.approx(EXACT_A0, rel=2e-2)


@pytest.mark.parametrize("element", [P1, P2])
def test_reactions_balance_the_discrete_current(element):
    """Sum of residual_full rows at the solution equals minus the discrete
    wire current exactly: free rows vanish and the basis sums to one."""
    problem, groups, coords0, A = _solved(element)
    i_disc = _discrete_current(problem, groups, coords0, A)
    assert 0.98 * CURRENT < i_disc < CURRENT  # the inscribed-polygon deficit
    rows = residual_full({"A": A}, coords0, problem, _params())["A"]
    assert abs(float(rows.sum()) + i_disc) < 1e-8


@pytest.mark.parametrize(("element", "tol"), [(P1, 0.06), (P2, 0.03)])
def test_ampere_surface_integral_recovers_the_current(element, tol):
    problem, groups, coords0, A = _solved(element)
    i_disc = _discrete_current(problem, groups, coords0, A)
    term = energy(w_ampere, ds(groups, "outer"), fields=("A",))
    i_line = float(assemble_scalar(problem, coords0, {"A": A}, _params(), terms=(term,)))
    assert i_line == pytest.approx(i_disc, rel=tol)


def test_p2_beats_p1():
    """On the same mesh, P2 must be strictly more accurate than P1 — on
    the gradient-driven Ampere functional (robustly order-separated) and
    on the center value."""
    errs, center = {}, {}
    for element in (P1, P2):
        problem, groups, coords0, A = _solved(element)
        i_disc = _discrete_current(problem, groups, coords0, A)
        term = energy(w_ampere, ds(groups, "outer"), fields=("A",))
        i_line = float(assemble_scalar(problem, coords0, {"A": A}, _params(), terms=(term,)))
        errs[element.name] = abs(i_line - i_disc) / i_disc
        center[element.name] = abs(float(A[0]) - EXACT_A0)
    assert errs["P2"] < errs["P1"]
    assert center["P2"] < center["P1"]


def test_center_value_is_linear_in_the_drive_current():
    """d A(0) / d J == A(0) / J for this linear problem — one jax.grad
    through the whole (Jacobi-preconditioned) solve."""
    problem, _groups, coords0, A = _solved(P2)
    j0 = CURRENT / (onp.pi * A_WIRE**2)

    def center(j):
        return solve(problem, coords0, _params(j))["A"][0]

    g = float(jax.grad(center)(j0))
    assert g == pytest.approx(float(A[0]) / j0, rel=1e-6)
