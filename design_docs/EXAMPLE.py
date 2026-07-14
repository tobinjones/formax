"""Magnetostatic field around a long straight wire.

    -div(nu grad A_z) = J_z,   A_z = 0 at r = R
    wire: radius a, uniform J_z = I / (pi a^2);  air: J_z = 0;  nu = 1/mu0.

Analytic:  B_phi(r) = mu0 I r / (2 pi a^2)  (r < a),   mu0 I / (2 pi r)  (r >= a)
           A_z(0)   = mu0 I / (4 pi) + mu0 I ln(R/a) / (2 pi)      [A_z(R) = 0]

"""

import gmsh
import numpy as onp
import jax
import jax.numpy as jnp

from sketch import (
    Constraints,
    P1,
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


# ---- phase 1: impure setup, runs once ---------------------------------------
make_wire_model()
data = from_gmsh_model(gmsh.model)
gmsh.finalize()

space_A, groups, coords0 = build_space(data, element=P1)
cons = {"A": Constraints.build(space_A, groups, dirichlet={"outer": 0.0})}
probes = Probes.locate(space_A, coords0, onp.array([[0.05, 0.0]]))


def w_mag(A, grad_A, q, p):  # field energy density; residual = AD of this
    return 0.5 * p["nu"] * (grad_A[0, 0] ** 2 + grad_A[0, 1] ** 2)


def w_source(A, grad_A, q, p):  # source work -J A: its OWN Term, wire only
    return -p["J"] * A[0]


# Measures are field-agnostic; the fields dict is written once, here, and
# Problem owns the field <-> measure pairing. All-energy terms => structure
# defaults to "spd" => CG with the default Jacobi preconditioner. The source
# is its own Term over the wire measure ONLY (the split-source pattern,
# PHILOSOPHY §6): the measure restriction scopes J.
problem = Problem(
    fields={"A": space_A},
    cons=cons,
    terms=(
        energy(w_mag, dx(groups, "wire"), fields=("A",)),
        energy(w_mag, dx(groups, "air"), fields=("A",)),
        energy(w_source, dx(groups, "wire"), fields=("A",)),
    ),
)


# ---- phase 2: pure, traced ---------------------------------------------------
def B_mag(I_amps):
    params = {
        "nu": 1.0 / MU0,  # plain constant (uniform here; a magnetic wire
        #   would use PerRegion({"wire": ..., "air": ...}) — every region
        #   w_mag integrates over stated, zeros never assumed)
        "J": I_amps / (onp.pi * a**2),  # plain constant too: w_source
        #   integrates over the wire ONLY, so the measure restriction
        #   scopes J — nothing to enumerate for "air"
    }
    A = solve(problem, coords0, params)["A"]  # affine residual: Newton = 1 step
    g = probes.grads(coords0, A)[0, 0]  # (dA/dx, dA/dy); probe bound to space_A
    return jnp.hypot(g[1], -g[0])  # B = (dA/dy, -dA/dx)


B = B_mag(I)
print(f"|B|(0.05) = {B:.4e}   exact {MU0 * I / (2 * onp.pi * 0.05):.4e}")

# The reason this library exists: the whole pipeline is one differentiable
# function. Sensitivity of the probe field to the drive current — for this
# linear problem exactly B/I = 4e-6 T/A — is one more line:
dB_dI = jax.grad(B_mag)(I)
# ...as would be d|B|/d(coords) for shape gradients, jax.vmap(B_mag) over a
# current sweep, or wrapping B_mag in an optimiser.
