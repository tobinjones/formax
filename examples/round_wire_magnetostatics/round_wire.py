r"""
Hello, world for ``formax``: the magnetic field of a round wire.

A long straight wire of radius ``a`` carries a current ``I`` out of the page.
We compute the magnetic field ``B`` in the cross-section by finite elements,
check it against the textbook ``|B| = mu0 I / (2 pi r)``, and then — the reason
this library exists — differentiate the whole pipeline with ``jax.grad``.

We solve for the magnetic vector potential ``A`` (the field is ``B =
(dA/dy, -dA/dx)``) via the magnetostatic energy principle: the true ``A``
minimises

    Pi(A) = integral of [ 1/2 nu |grad A|**2 - J A ] dArea,   nu = 1/mu0.

You hand formax that energy density and it forms and solves the equations; you
never assemble a stiffness matrix by hand. The physics, the boundary
conditions, and the exact solution are derived in the README beside this file;
here we walk the code.

The program splits in two, and so does formax:

  * PHASE 1 (setup)  — impure, runs once: mesh, unknowns, boundary, probe.
  * PHASE 2 (solve)  — pure, differentiable: everything JAX traces.

Run it with::

    uv run python examples/round_wire_magnetostatics/round_wire.py
"""

# formax never touches JAX's global config (a library shouldn't), so opt into
# 64-bit floats here, before the first solve: FEM systems are ill-conditioned
# enough that float32 visibly hurts.
import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as onp

from formax import (
    P1,
    Constraints,
    Probes,
    Problem,
    build_space,
    disk,
    dx,
    energy,
    solve,
)

# Physical constants and the geometry of our problem. SI units throughout:
# metres, amps, teslas.
MU0 = 4e-7 * jnp.pi  # permeability of free space
I = 1.0  # wire current [A]
a = 0.01  # wire radius   [m]
R = 0.1  # domain radius [m] — the far boundary where we pin A = 0


# =============================================================================
# PHASE 1 — setup (impure, runs once)
# =============================================================================

# --- The mesh ---------------------------------------------------------------
# formax's polar disk mesher lays down concentric rings and lets the wire/air
# interface fall exactly on a ring, so every triangle belongs cleanly to one
# material. That gives named cell groups "wire" and "air" and a boundary group
# "outer" (the rim), with no geometry classification to do. Refine n_theta
# (triangles around the circle) and n_rings (radial layers per region) and the
# answer converges toward the exact field.
mesh = disk(
    regions={"wire": a, "air": R},  # region name -> outer radius, increasing
    n_theta=64,
    n_rings={"wire": 4, "air": 40},
)

# --- The function space -----------------------------------------------------
# build_space returns the FunctionSpace (where the P1 unknowns live — one value
# of A per vertex), the named `groups` we refer to below, and the vertex
# `coords0`. Coordinates come back as a separate array, never stored in the
# space: they are the thing we later differentiate with respect to (for shape
# optimisation), so they stay an explicit argument, not hidden state.
space, groups, coords0 = build_space(mesh, element=P1)

# --- Boundary condition -----------------------------------------------------
# Pin A = 0 on the "outer" rim: the field has decayed to nothing far from the
# wire. This also removes the gauge freedom (A is otherwise defined only up to
# a constant) and makes the linear system solvable.
cons = {"A": Constraints.build(space, groups, dirichlet={"outer": 0.0})}

# --- A probe ----------------------------------------------------------------
# We want |B| at one point, r = 0.05 m out in the air. A Probe evaluates the
# field (or its gradient) at a fixed location, located once against the mesh.
#
# One subtlety: with P1 elements grad(A) is constant within each triangle and
# jumps across edges, so a gradient read on a vertex or edge is ambiguous. We
# nudge the probe to an angle *between* two mesh spokes, cleanly inside one
# triangle.
r_probe = 0.05
theta_probe = onp.pi / 64  # halfway between spokes -> interior to a triangle
probe_xy = r_probe * onp.array([[onp.cos(theta_probe), onp.sin(theta_probe)]])
probe = Probes.locate(space, coords0, probe_xy)


# --- The physics ------------------------------------------------------------
# The two pieces of the energy Pi(A) = int[ 1/2 nu |grad A|^2 - J A ], each a
# pointwise density. The kernel signature is fixed: (A, grad_A, q, p) — field
# value, its gradient, geometric context q (unused here), and parameters p.
# A and grad_A carry a leading field-component axis (length 1 for our scalar
# A), hence the [0] / [0, 0] indexing. formax differentiates these to build the
# equations.


def w_field(A, grad_A, q, p):
    """Magnetic field energy density, 1/2 * nu * |grad A|**2."""
    return 0.5 * p["nu"] * (grad_A[0, 0] ** 2 + grad_A[0, 1] ** 2)


def w_source(A, grad_A, q, p):
    """Work done by the current source, -J * A."""
    return -p["J"] * A[0]


# A Problem bundles the fields, their constraints, and the physics as a tuple
# of integral terms, each pairing an energy density with a measure
# dx(groups, "<region>"). The field energy lives over BOTH regions (formax
# assumes nothing — you state where each term applies); the source lives over
# "wire" ONLY, so the current J simply doesn't exist in the air, nothing to
# zero out. All terms are energies, so formax infers a symmetric positive
# definite system and picks a conjugate-gradient solver with a Jacobi
# preconditioner: you declare physics, it chooses the numerics.
problem = Problem(
    fields={"A": space},
    cons=cons,
    terms=(
        energy(w_field, dx(groups, "wire"), fields=("A",)),
        energy(w_field, dx(groups, "air"), fields=("A",)),
        energy(w_source, dx(groups, "wire"), fields=("A",)),
    ),
)


# =============================================================================
# PHASE 2 — solve (pure, differentiable)
# =============================================================================
# Everything below is one pure function of the current. No hidden state, and
# the geometry is an explicit argument, so JAX can trace it and hand us exact
# derivatives.


def B_of_current(current):
    """Return |B| at the probe, as a differentiable function of the current."""
    # Parameters are just arguments — no globals, no set_params(). nu is the
    # uniform reluctivity; J is the current spread over the wire area, scoped to
    # the wire by its measure.
    params = {
        "nu": 1.0 / MU0,
        "J": current / (onp.pi * a**2),
    }

    # Solve for A. The residual is affine (linear physics), so Newton converges
    # in a single step — the cost of one linear solve.
    A = solve(problem, coords0, params)["A"]

    # B = (dA/dy, -dA/dx). The probe returns grad(A) = (dA/dx, dA/dy) at our
    # point; we rotate and take the magnitude.
    dA_dx, dA_dy = probe.grads(coords0, A)[0, 0]
    return jnp.hypot(dA_dy, -dA_dx)


# --- Check against the textbook field ---------------------------------------
B = B_of_current(I)
B_exact = MU0 * I / (2 * onp.pi * r_probe)
print(f"|B| at r = {r_probe} m : {B:.4e} T   (exact {B_exact:.4e} T)")
print(f"relative error         : {abs(B - B_exact) / B_exact:.2%}")

# --- The payoff: one differentiable pipeline --------------------------------
# assemble -> solve the linear system -> read the probe is a single
# differentiable function, so the sensitivity dB/dI is one more line: no adjoint
# code, no finite differences, jax.grad walks backward through the solver. For
# this linear problem B scales with I, so dB/dI equals B/I to machine
# precision. The same grad gives shape gradients (d|B|/d(mesh coordinates)) for
# optimising the geometry, and jax.vmap sweeps a batch of currents at once.
dB_dI = jax.grad(B_of_current)(I)
print(f"dB/dI (autodiff)       : {dB_dI:.4e} T/A   (exact B/I = {B / I:.4e})")
