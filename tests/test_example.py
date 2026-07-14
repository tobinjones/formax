"""EXAMPLE.py, verbatim: the plan-003 acceptance test.

This file differs from LOCAL/design_docs/EXAMPLE.py in exactly three ways,
checked by eye at review: the import line (`sketch` -> `formax`), asserts
where it prints, and a parametrization over {P1, P2} (EXAMPLE uses P1; the
P2 leg exercises the P2 dofmap and probe gradients on a genuinely
unstructured mesh). Physics, mesh, kernels, and the two-phase structure
are EXAMPLE.py's own:

    -div(nu grad A_z) = J_z,   A_z = 0 at r = R
    wire: radius a, uniform J_z = I / (pi a^2);  air: J_z = 0;  nu = 1/mu0.

    B_phi(r) = mu0 I / (2 pi r)  for r >= a.
"""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

from formax import (
    P1,
    P2,
    Constraints,
    Probes,
    Problem,
    build_space,
    dx,
    energy,
    from_gmsh_model,
    solve,
)

MU0 = 4e-7 * jnp.pi
I, a, R = 1.0, 0.01, 0.1  # amps, wire radius, domain radius


def make_wire_model(h=0.004):
    """Wire disk inside air disk; physical groups wire, air, outer."""
    import gmsh

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    wire = occ.addDisk(0, 0, 0, a, a)
    outer = occ.addDisk(0, 0, 0, R, R)
    occ.fragment([(2, outer)], [(2, wire)])
    occ.synchronize()
    surfs = gmsh.model.getEntities(2)
    wire_s = [t for d, t in surfs if occ.getMass(2, t) < 2 * onp.pi * a**2]
    air_s = [t for d, t in surfs if t not in wire_s]
    gmsh.model.addPhysicalGroup(2, wire_s, tag=1, name="wire")
    gmsh.model.addPhysicalGroup(2, air_s, tag=2, name="air")
    bnd = gmsh.model.getBoundary([(2, t) for t in air_s], oriented=False)
    outer_c = [abs(t) for d, t in bnd if occ.getMass(1, abs(t)) > onp.pi * (R + a)]
    gmsh.model.addPhysicalGroup(1, outer_c, tag=1, name="outer")
    pts = gmsh.model.getBoundary([(2, t) for t in wire_s], recursive=True)
    gmsh.model.mesh.setSize(pts, a / 6)  # resolve the source region
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.model.mesh.generate(2)


def w_mag(A, grad_A, q, p):  # field energy density; residual = AD of this
    return 0.5 * p["nu"] * (grad_A[0, 0] ** 2 + grad_A[0, 1] ** 2)


def w_source(A, grad_A, q, p):  # source work -J A: its OWN Term, wire only
    return -p["J"] * A[0]


_CACHE: dict[str, Any] = {}  # the MeshData, then one B_mag per element


def _b_mag(element):
    """EXAMPLE.py's two phases, once per element: returns its B_mag."""
    if "data" not in _CACHE:
        import gmsh

        # ---- phase 1: impure setup, runs once -------------------------
        if gmsh.isInitialized():
            gmsh.finalize()
        make_wire_model()
        _CACHE["data"] = from_gmsh_model(gmsh.model)
        gmsh.finalize()
    if element.name not in _CACHE:
        data = _CACHE["data"]
        space_A, groups, coords0 = build_space(data, element=element)
        cons = {"A": Constraints.build(space_A, groups, dirichlet={"outer": 0.0})}
        probes = Probes.locate(space_A, coords0, onp.array([[0.05, 0.0]]))
        problem = Problem(
            fields={"A": space_A},
            cons=cons,
            terms=(
                energy(w_mag, dx(groups, "wire"), fields=("A",)),
                energy(w_mag, dx(groups, "air"), fields=("A",)),
                energy(w_source, dx(groups, "wire"), fields=("A",)),
            ),
        )

        # ---- phase 2: pure, traced -------------------------------------
        def B_mag(I_amps):
            params = {"nu": 1.0 / MU0, "J": I_amps / (onp.pi * a**2)}
            A = solve(problem, coords0, params)["A"]
            g = probes.grads(coords0, A)[0, 0]  # (dA/dx, dA/dy)
            return jnp.hypot(g[1], -g[0])  # B = (dA/dy, -dA/dx)

        _CACHE[element.name] = B_mag
    return _CACHE[element.name]


EXACT_B = MU0 * I / (2 * onp.pi * 0.05)  # 4e-6 T at the probe


@pytest.mark.parametrize(("element", "tol"), [(P1, 0.05), (P2, 0.02)])
def test_the_probed_field_matches_the_analytic_wire(element, tol):
    B = float(_b_mag(element)(I))
    assert pytest.approx(float(EXACT_B), rel=tol) == B


def test_p2_beats_p1_at_the_probe():
    err = {e.name: abs(float(_b_mag(e)(I)) - float(EXACT_B)) for e in (P1, P2)}
    assert err["P2"] < err["P1"]


@pytest.mark.parametrize("element", [P1, P2])
def test_the_pipeline_is_one_differentiable_function(element):
    """The reason this library exists: sensitivity of the probe field to
    the drive current — exactly B/I for this linear problem — is one
    jax.grad through gmsh mesh, preconditioned solve, and probe."""
    B_mag = _b_mag(element)
    dB_dI = float(jax.grad(B_mag)(I))
    assert dB_dI == pytest.approx(float(B_mag(I)) / I, rel=1e-8)


def test_two_runs_are_bitwise_identical():
    B_mag = _b_mag(P1)
    assert float(B_mag(I)) == float(B_mag(I))
