"""Shared test fixtures: kernels and small problems.

Kernels are module-level on purpose: static integrand fields hash by
identity, so a kernel must be identity-stable for the program lifetime.
"""

from dataclasses import replace

import numpy as onp

from formax import P1, Constraints, Problem, build_space, dx, energy, unit_square

SIDES = ("left", "right", "bottom", "top")


def w_mag(u, du, q, p):
    """Field energy density 0.5 nu |grad u|^2."""
    return 0.5 * p["nu"] * (du[0, 0] ** 2 + du[0, 1] ** 2)


def w_src(u, du, q, p):
    """Source work -J u."""
    return -p["J"] * u[0]


def perturbed_unit_square(nx: int, ny: int, seed: int = 0, amp: float = 0.25):
    """unit_square with interior nodes jiggled — structured meshes hide
    transpose bugs (symmetric per-cell Jacobians), so invariant tests must
    not run on one."""
    data = unit_square(nx, ny)
    pts = data.points.copy()
    interior = ((pts > 0) & (pts < 1)).all(axis=1)
    rng = onp.random.default_rng(seed)
    pts[interior] += amp / max(nx, ny) * rng.uniform(-1, 1, (int(interior.sum()), 2))
    return replace(data, points=pts)


def poisson_problem(data=None, batch_size=None, nu=1.0, j=1.0, element=P1):
    """A Poisson problem with homogeneous Dirichlet walls on all sides.

    Returns:
        (problem, space, groups, coords0, params).
    """
    if data is None:
        data = unit_square(4, 4)
    space, groups, coords0 = build_space(data, element)
    cons = {"u": Constraints.build(space, groups, dirichlet=dict.fromkeys(SIDES, 0.0))}
    problem = Problem(
        fields={"u": space},
        cons=cons,
        terms=(
            energy(w_mag, dx(groups, "domain", batch_size=batch_size), fields=("u",)),
            energy(w_src, dx(groups, "domain", batch_size=batch_size), fields=("u",)),
        ),
    )
    return problem, space, groups, coords0, {"nu": nu, "J": j}
