# API review: the phase-1 surface, via the round-wire example

*Status: proposal for discussion — nothing here is implemented. Written against `dev` at `dbc6009`, after writing the first tutorial (`examples/round_wire_magnetostatics/`).*

The trigger: the tutorial's `build_space` line reads badly and raises questions the
surrounding prose has to spend paragraphs deflecting. This note diagnoses why, lists
what in the current API is load-bearing and must not move, and proposes a menu of
refactorings. The bar throughout: **every line of the tutorial's phase 1 should be
motivatable in one sentence.**

## Diagnosis: `build_space` is three jobs wearing one name

`build_space(mesh, element) -> (space, groups, coords0)` (`space.py`) actually computes:

1. **Dof enumeration** — `space = f(mesh topology, element)`. The only part the name promises.
2. **Group repackaging** — `Groups(cells=dict(data.cell_groups), ...)` is a verbatim copy
   of fields `MeshData` already has. No computation; a rename.
3. **Coordinate extraction** — `jnp.asarray(data.points)`. Also no computation.

Jobs 2 and 3 are *mesh* facts, not space facts. That is exactly why the tutorial comment
has to swerve mid-sentence ("returns the FunctionSpace…, the named groups…, and the
vertex coords") and then spend three more lines justifying why coordinates come back
separately. The line is hard to motivate because it isn't motivatable — it's an accident
of bundling.

Two pieces of evidence from the code itself that this is a seam, not a design:

- **`Groups` isn't exported** from `__init__.py`. The tutorial's `groups` variable has a
  type the user can't name — an implementation detail that leaked into the user's hands
  and then has to be threaded manually into `dx()`, `ds()`, and `Constraints.build()`.
- **It breaks under the roadmap.** The mixed-element future (`Problem` already takes a
  `fields` dict; `Saddle` exists) means calling `build_space(mesh, P1)` and
  `build_space(mesh, P2)` — and getting two identical copies of `groups` and `coords0`.
  The bundle only makes sense in the single-field case.

## What is load-bearing — do not touch

- **The two-phase rule, with coordinates as an explicit argument never stored on
  anything.** This is the whole shape-gradient story; every option below preserves it.
- **Named groups as the only user vocabulary**, with `KeyError`s that list what exists.
- **Terms as (kernel, measure, fields) triples**, energy vs flux, and the "zeros are
  stated, never assumed" split-source pattern — the wire/air term structure in the
  example is a genuinely good teaching moment.
- **`Constraints` as a first-class inspectable object** (needed for the
  periodic/anti-periodic future), `Probes.locate` phase-1 / pure-method phase-2, and
  `solve`'s structure routing.

## Options

### A. Split `build_space`; make the mesh the hub; delete `Groups` — *recommended*

`MeshData` already contains everything `Groups` holds, plus `points`. So:

- Delete `Groups`; `dx`, `ds`, and `Constraints.build` take the mesh directly.
- `build_space(mesh, element) -> tuple` becomes
  `FunctionSpace.build(mesh, element) -> FunctionSpace`, matching the
  classmethod-constructor idiom already in use (`Constraints.build`, `Probes.locate`).
- Coordinates become an explicit *extraction* by the user:
  `coords0 = jnp.asarray(mesh.points)` (or a one-line helper `formax.coords0(mesh)` if
  `mesh.py` should stay jax-free, which it deliberately is). This turns the
  hardest-to-motivate line into the easiest: "we pull the vertex coordinates out of the
  mesh as a JAX array, because from here on geometry is an explicit argument to
  everything — that's what makes shape gradients possible." One line that *teaches the
  library's central design decision instead of apologizing for a tuple.*
- Consider renaming `MeshData` → `Mesh` once it is the user-facing hub; the `-Data`
  suffix reads as "internal schema" (which it was — the docstring calls it "the neutral
  ingestion schema").

### B. Late-binding measures and constraints at `Problem` — *bolder; hold in reserve*

Have `dx("wire")` / `ds("outer")` carry only a *name*, and give `Problem(mesh=..., ...)`
the job of resolving names — it is already "the only place fields and measures meet."
Optionally also accept plain dicts for Dirichlet
(`Problem(..., dirichlet={"A": {"outer": 0.0}})`), constructing `Constraints` internally.

Pros: terms become mesh-independent (write once, run a convergence sweep over refined
meshes — a real workflow); the tutorial loses the `groups`/`mesh` threading entirely;
unknown-name errors still fire loudly in phase 1, just at `Problem` construction.
Cons: `dx` loses its immediate error; objects are less inspectable at the point of
writing; it is a step toward implicit resolution, which cuts against the library's
stated explicitness ethos. Option A alone may get the tutorial where it needs to be;
the mesh-independent-terms property is the one argument that might justify B later.

### C. Term sugar: multi-region measures and lighter `fields=`

Two irritants in the `terms=` tuple:

1. `w_field` appears **twice**, once for wire and once for air. Semantically that is one
   statement ("field energy everywhere") written as two. Cheapest fix:
   `dx(mesh, ("wire", "air"))` as sugar that `Problem` expands into two internal terms —
   zero assembly changes, and `PerRegion` (which resolves by measure name) keeps working
   untouched. A true union measure (one vmap over the combined cells) would require
   `PerRegion` to lower to a per-cell array; not worth it yet.
2. `fields=("A",)` — the 1-tuple is noise. Accept `fields="A"`, and/or default
   `fields=None` to "all declared fields" at `Problem` time (safe and unambiguous for
   single-field problems). The string form at minimum.

With both, the physics block collapses to two lines that each map to one sentence of the
README:

```python
terms=(
    energy(w_field, dx(mesh, ("wire", "air")), fields="A"),   # field energy, everywhere
    energy(w_source, dx(mesh, "wire"), fields="A"),           # source lives in the wire only
)
```

### D. Kernel signature: drop the component axis for scalar fields

The tutorial spends a paragraph explaining `A[0]` and `grad_A[0, 0]` — the leading vec
axis of length 1. That is the second-worst "raises questions" moment after
`build_space`. Since each field's vec size is static, scalar fields could receive `A` as
a scalar and `grad_A` as shape `(2,)`:

```python
def w_field(A, grad_A, q, p):
    return 0.5 * p["nu"] * jnp.dot(grad_A, grad_A)

def w_source(A, grad_A, q, p):
    return -p["J"] * A
```

The kernels now transcribe the math in Π(A) symbol-for-symbol. Cost:
`_lower_energy`/kernel-input plumbing in `assemble.py` grows a per-field shape policy,
and vector fields (when they land) will carry the axis while scalars don't — a
defensible convention (it is NumPy's own scalar/array convention) but a real
inconsistency to own. Judged worth it; the alternative is the tutorial forever
apologizing for `[0, 0]`.

### E. Small renames while pre-alpha

- `cons` → `constraints` everywhere user-facing (parameter names, the example variable).
  Three saved characters aren't worth an abbreviation in a teaching API.
- If any function-style space builder survives instead of `FunctionSpace.build`, name it
  for what it does to the *unknowns*, not the space: `enumerate_dofs`, `discretize`.
  But the classmethod is better.

## Rejected options

- **A `Domain`/`Simulation` god-object** bundling mesh + spaces + constraints + coords.
  Shortest tutorial of all, but it destroys the thing that makes formax legible: the
  traced inputs of every phase-2 function are exactly `(coords, params, solution)` and
  everything else is inert static data you can print. FEniCS went this way; formax
  shouldn't.
- **Storing coords on the space or the mesh-as-pytree.** The explicit-coords rule is the
  whole differentiability story; any convenience here is borrowed against the library's
  reason to exist.

## The resulting tutorial, phase 1, in full

```python
mesh = disk(regions={"wire": a, "air": R}, n_theta=64, n_rings={"wire": 4, "air": 40})

space = FunctionSpace.build(mesh, P1)   # where the unknowns live: one A per vertex
coords0 = jnp.asarray(mesh.points)      # geometry, explicit from here on

constraints = {"A": Constraints.build(space, mesh, dirichlet={"outer": 0.0})}
probe = Probes.locate(space, coords0, probe_xy)

problem = Problem(
    fields={"A": space},
    cons=constraints,
    terms=(
        energy(w_field, dx(mesh, ("wire", "air")), fields="A"),
        energy(w_source, dx(mesh, "wire"), fields="A"),
    ),
)
```

Nine lines, each motivatable in one sentence. The package: **A** (split + kill
`Groups`), **C** (both sugars), **D** (scalar kernels), **E** (renames), with **B** held
in reserve. A + C + E are mechanical; D touches `assemble.py` and the tests.
