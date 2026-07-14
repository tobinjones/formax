r"""
==============================================================================
 A round current-carrying wire, solved with finite elements
==============================================================================

This is a "hello world" for ``formax``. If you have never written a finite
element program before, this file is meant to be *read top to bottom* like a
short lecture: every block builds one idea, and by the end you will have
computed a magnetic field and — the reason this library exists — its
derivative, all from the same handful of lines.

The physics
-----------
A long straight wire of radius ``a`` carries a current ``I`` pointing out of
the page. We want the magnetic field ``B`` it produces. Because nothing
changes along the wire, this is a genuinely 2D problem in the cross-section.

The trick every magnetostatics course teaches: instead of solving for the two
components of ``B`` directly, introduce a single scalar, the *magnetic vector
potential* ``A`` (here just its out-of-page component ``A_z``, which we call
``A``). The field is its rotated gradient,

    B = (dA/dy, -dA/dx),

which automatically satisfies ``div B = 0`` for free. Ampere's law then
collapses to one scalar Poisson-like equation:

    -div( nu grad A ) = J          (nu = 1/mu0 is the "reluctivity",
                                     J = current per unit area, out of page)

Inside the wire ``J = I / (pi a**2)`` (current spread over its area); in the
air around it ``J = 0``. We solve on a big disk of radius ``R`` and pin
``A = 0`` on its rim (a stand-in for "the field has died away far from the
wire").

The exact answer is the textbook one, and we will check against it:

    |B|(r) = mu0 * I / (2 * pi * r)      for r >= a.

Why finite elements, and why *energy*
-------------------------------------
Magnetostatics has a variational principle: the true ``A`` is the one that
*minimises* the field energy minus the work done by the source,

    Pi(A) = integral of [ 1/2 * nu * |grad A|**2  -  J * A ] dArea.

That is the whole physics. In ``formax`` you hand it exactly that integrand —
an ``energy`` density — and the library does the calculus for you: setting the
derivative of ``Pi`` to zero *is* the weak form, and differentiating the
energy density once is exactly how the library forms the equations to solve.
You never write down a stiffness matrix or a test function by hand.

The finite element method approximates ``A`` by a simple function — here a
linear "tent" over each triangle of a mesh (the ``P1`` element). Minimising
``Pi`` over all such piecewise-linear functions turns the calculus problem
into a linear algebra problem the computer can solve. Refine the mesh and the
approximation converges to the true field.

The two-phase rule
-------------------
Read the code in two halves, and formax is built around this split:

  * PHASE 1 (setup) — impure, runs once: build the mesh, enumerate unknowns,
    pin boundary values, place the probe. Ordinary Python and NumPy.
  * PHASE 2 (solve) — pure, differentiable: everything that depends on the
    current, the geometry, or the answer. This is the part JAX traces, and
    therefore the part you can ``grad`` / ``jit`` / ``vmap``.

Run it with::

    uv run python examples/round_wire_magnetostatics/round_wire.py
"""

# formax never touches JAX's global config itself (a library shouldn't), so we
# opt into 64-bit floats here, before the first solve. FEM linear systems are
# ill-conditioned enough that float32 will visibly hurt; always run in x64.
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
# A finite element mesh chops the domain into triangles. formax ships a
# built-in polar disk mesher that is perfect here: it lays down concentric
# rings and — crucially — lets the *wire/air interface fall exactly on a ring*,
# so each triangle belongs cleanly to one material. That gives us two named
# cell groups, "wire" and "air", and one boundary group, "outer" (the rim),
# with no messy geometry classification.
#
#   n_theta  = triangles around the circle (angular resolution)
#   n_rings  = radial layers within each region (radial resolution)
#
# Refine these numbers and watch the answer converge toward the exact field.
mesh = disk(
    regions={"wire": a, "air": R},  # region name -> outer radius, increasing
    n_theta=64,
    n_rings={"wire": 4, "air": 40},
)

# --- The function space -----------------------------------------------------
# build_space turns the raw mesh into (1) a FunctionSpace — the bookkeeping of
# where the unknowns ("degrees of freedom") live — for the P1 element, one
# unknown value of A per mesh vertex; (2) `groups`, the named region/boundary
# index sets we refer to below; and (3) `coords0`, the vertex coordinates.
#
# Note coordinates come back as a *separate* array, never stored inside the
# space. That is deliberate: coordinates are the one thing we will later
# differentiate with respect to (for shape optimisation), so they must be an
# explicit argument, not hidden state.
space, groups, coords0 = build_space(mesh, element=P1)

# --- Boundary condition -----------------------------------------------------
# A Dirichlet condition: pin A = 0 on the "outer" rim. Physically this says the
# vector potential (and hence the field's influence) has decayed to nothing far
# from the wire. Without *some* condition the problem is singular — A is only
# defined up to a constant — so this both models the physics and makes the
# linear system solvable.
cons = {"A": Constraints.build(space, groups, dirichlet={"outer": 0.0})}

# --- A probe ----------------------------------------------------------------
# We want |B| at one point, r = 0.05 m out in the air (halfway to the rim).
# A Probe evaluates the field (or its gradient) at a fixed location, located
# once here against the reference mesh.
#
# One subtlety worth teaching: with P1 elements grad(A) is *constant within
# each triangle* and jumps across triangle edges, so a gradient read exactly on
# a vertex or edge is ambiguous. We therefore nudge the probe to an angle
# *between* two mesh spokes, placing it cleanly in the interior of one triangle.
r_probe = 0.05
theta_probe = onp.pi / 64  # halfway between spokes -> interior to a triangle
probe_xy = r_probe * onp.array([[onp.cos(theta_probe), onp.sin(theta_probe)]])
probe = Probes.locate(space, coords0, probe_xy)


# --- The physics ------------------------------------------------------------
# Here are the two pieces of the energy Pi(A) = int[ 1/2 nu |grad A|^2 - J A ].
# Each is a pointwise "energy density": a plain function of the field value A,
# its gradient grad_A, the geometric context q (unused here), and a dict of
# parameters p. formax differentiates these for you to build the equations.
#
# The kernel signature is fixed and closed: (A, grad_A, q, p). `A` and `grad_A`
# arrive with a leading field-component axis (length 1 for our scalar A), which
# is why we index [0] / [0, 0] below.


def w_field(A, grad_A, q, p):
    """Magnetic field energy density, 1/2 * nu * |grad A|**2."""
    return 0.5 * p["nu"] * (grad_A[0, 0] ** 2 + grad_A[0, 1] ** 2)


def w_source(A, grad_A, q, p):
    """Work done by the current source, -J * A."""
    return -p["J"] * A[0]


# A Problem bundles the unknown field(s), their boundary conditions, and the
# physics as a tuple of integral *terms*. Each term pairs an energy density
# with a *measure* dx(groups, "<region>") — the region it integrates over.
#
# Notice the field-energy term appears over BOTH regions: formax never assumes
# a region contributes zero, you state where each piece of physics lives. The
# source term, on the other hand, lives over the "wire" ONLY. This is the
# idiomatic way to scope a source: because w_source is integrated only on the
# wire, the current J simply doesn't exist in the air — nothing to zero out.
#
# All terms are energies, so formax infers the system is symmetric positive
# definite and automatically picks a conjugate-gradient solver with a Jacobi
# preconditioner. You declared physics; it chose the numerics.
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
# Everything below is one pure function of the current I. That purity is the
# whole point: because B_of_current has no hidden state and reads its geometry
# from an explicit argument, JAX can trace it and hand us exact derivatives.


def B_of_current(current):
    """Return |B| at the probe, as a differentiable function of the current."""
    # Parameters are just arguments — no global setup, no set_params(). nu is a
    # plain constant (uniform material). J is the current spread over the wire
    # area; it is scoped to the wire by the measure, as explained above.
    params = {
        "nu": 1.0 / MU0,
        "J": current / (onp.pi * a**2),
    }

    # Solve for A. The residual is affine (linear physics), so Newton's method
    # converges in a single step — same cost as a direct linear solve.
    A = solve(problem, coords0, params)["A"]

    # Read the field off the potential: B = (dA/dy, -dA/dx). The probe returns
    # grad(A) = (dA/dx, dA/dy) at our point; we rotate and take the magnitude.
    dA_dx, dA_dy = probe.grads(coords0, A)[0, 0]
    return jnp.hypot(dA_dy, -dA_dx)


# --- Check against the textbook field ---------------------------------------
B = B_of_current(I)
B_exact = MU0 * I / (2 * onp.pi * r_probe)
print(f"|B| at r = {r_probe} m : {B:.4e} T   (exact {B_exact:.4e} T)")
print(f"relative error         : {abs(B - B_exact) / B_exact:.2%}")

# --- The payoff: one differentiable pipeline --------------------------------
# The entire computation — assemble, solve the linear system, read the probe —
# is a single differentiable function. So the sensitivity of the field to the
# drive current is literally one more line. No adjoint code, no finite
# differences: jax.grad walks backward through the solver for you.
#
# For this linear problem B scales exactly with I, so dB/dI must equal B/I —
# and it does, to machine precision. The same jax.grad would give shape
# gradients (d|B|/d(mesh coordinates)) for optimising the wire's geometry, and
# jax.vmap would sweep a whole batch of currents at once.
dB_dI = jax.grad(B_of_current)(I)
print(f"dB/dI (autodiff)       : {dB_dI:.4e} T/A   (exact B/I = {B / I:.4e})")
