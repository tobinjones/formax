# Hello, world: the magnetic field of a round wire

The smallest complete `formax` program that is still *real* magnetostatics.
A long straight wire carries a current; we compute the magnetic field around
it with the finite element method, check it against the textbook answer, and
then differentiate the whole pipeline — the reason this library exists.

Read [`round_wire.py`](./round_wire.py) top to bottom: it is written as a short
lecture, one idea per block. This README is the theory that sits behind it.

## Run it

```
uv run python examples/round_wire_magnetostatics/round_wire.py
```

Expected output (numbers depend on mesh resolution):

```
|B| at r = 0.05 m : 4.0458e-06 T   (exact 4.0000e-06 T)
relative error         : 1.14%
dB/dI (autodiff)       : 4.0458e-06 T/A   (exact B/I = 4.0458e-06)
```

## The problem

A long straight wire of radius `a` carries current `I` out of the page.
Nothing varies along the wire, so this is a 2D problem in the cross-section.

Rather than solve for the two components of the field **B** directly, we use
the classic device of the **magnetic vector potential** `A` (its out-of-page
component `A_z`, which we just call `A`). The field is its rotated gradient:

```
B = (∂A/∂y, -∂A/∂x)
```

This form makes `∇·B = 0` automatic. Ampère's law then reduces to a single
scalar Poisson-type equation for `A`:

```
-∇·(ν ∇A) = J          ν = 1/μ₀ (reluctivity),  J = current density (out of page)
```

- **Inside the wire** (`r < a`): `J = I / (π a²)` — the current spread over the
  cross-sectional area.
- **In the air** (`a ≤ r ≤ R`): `J = 0`.
- **On the far boundary** (`r = R`): `A = 0`, standing in for "the field has
  decayed to nothing far away." This also removes the gauge freedom (`A` is
  otherwise only defined up to a constant) and makes the system solvable.

## The exact answer (so we can check)

By Ampère's law and symmetry the field is purely azimuthal, `|B| = B_φ`, with

```
         μ₀ I r / (2π a²)     r < a     (rises linearly inside the wire)
|B|(r) =
         μ₀ I / (2π r)        r ≥ a     (falls off as 1/r outside)
```

The example probes at `r = 0.05 m`, safely in the air, and compares to
`μ₀ I / (2π r)`.

## Why finite elements, and why "energy"

Magnetostatics obeys a **variational principle**: the true `A` minimises the
field energy minus the work done by the source,

```
Π(A) = ∫ [ ½ ν |∇A|²  −  J·A ] dArea.
```

Setting the derivative of `Π` to zero *is* the weak (variational) form of the
PDE above — this is the [principle of minimum energy] made computational. The
finite element method replaces the search "over all functions `A`" with a
search over a finite, simple family: here **piecewise-linear functions on a
triangular mesh** (the `P1` element — one value of `A` per vertex, linearly
interpolated across each triangle). Minimising `Π` over that family is a
linear-algebra problem the computer solves; refining the mesh converges to the
true field.

In `formax` you hand it the integrand of `Π` directly as an `energy` density.
The library differentiates that density to build the equations — you never
assemble a stiffness matrix or write a test function by hand. Because every
term is an energy, `formax` knows the system is symmetric positive-definite
and automatically selects a conjugate-gradient solver. **You declare the
physics; it chooses the numerics.**

## How the code is organised: the two-phase rule

`formax` splits every program into two halves, and so does this example:

| Phase | What | Character |
|-------|------|-----------|
| **1 — setup** | build the mesh, enumerate unknowns, pin the boundary, place the probe | impure, host-side, runs once |
| **2 — solve** | anything depending on the current, geometry, or the solution | **pure and differentiable** — JAX traces it |

Keeping the solve pure is what makes the last line of the program possible.

## The payoff

The whole pipeline — assemble → solve the linear system → read the field at the
probe — is a *single differentiable function* of the current. So the
sensitivity `dB/dI` is one call to `jax.grad`, computed by an exact adjoint
through the solver (no finite differences). For this linear problem `B ∝ I`, so
`dB/dI` equals `B/I` to machine precision — which the program confirms.

The same machinery gives:

- **shape gradients** — `d|B|/d(mesh coordinates)`, for optimising the wire's
  geometry, because coordinates are an explicit argument to the pure solve;
- **batched sweeps** — `jax.vmap(B_of_current)(currents)` to evaluate many
  drive currents at once.

## Where to go next

- Bump `n_theta` / `n_rings` in the script and watch the error shrink.
- Swap `element=P1` for `element=P2` (quadratic elements) for a more accurate
  field at the same mesh — see `tests/test_example.py`, which runs the same
  physics on an unstructured gmsh mesh for both elements.

[principle of minimum energy]: https://en.wikipedia.org/wiki/Minimum_total_potential_energy_principle
