# Plan 001 — Dev environment, module layout, minimal testable core

Goal: after this plan, `uv run pytest` proves the smallest honest slice of
the v1 design end-to-end — a P1 Poisson/magnetostatics problem on a built-in
structured mesh, assembled from energy Terms, solved by Newton–CG, and
differentiated through with `jax.grad` — with the architecture invariants
(grad-consistency, deterministic scatter, purity of phase 2) held by tests,
not by intention.

Everything here is a subset of SKETCH.py. Where this plan defers something,
SKETCH.py stays the record of the full seam; nothing lands that would need
undoing to reach it.

Style, for every snippet in this plan and the code it becomes: when in
doubt, choose "grog" solutions; the ideal snippet could pass as one of
Norvig's pytudes; Google-style docstrings; simple language, jargon only
where specificity earns it.

---

## 1. Development environment

Already in place (do not redo): uv project, `ruff` + `ty` + `pytest` +
`hypothesis` dev group, ruff/ty/pytest config in pyproject.

To do:

1. Add runtime dependencies:

       uv add jax equinox lineax optimistix jaxtyping numpy

   That is the full v1 core dependency list from PHILOSOPHY §9. No gmsh, no
   meshio yet — this plan uses a built-in structured mesh, and keeping the
   adapters out keeps the core import graph honest from day one.

2. Float64. FEM residual/gradient checks are meaningless at float32, but
   the library must not mutate global config at import (PHILOSOPHY §9).
   Resolution:
   - `tests/conftest.py` sets `jax.config.update("jax_enable_x64", True)`
     before any test imports formax.
   - README gains one line telling users to do the same.

3. Test conventions:
   - `tests/conftest.py` also registers a hypothesis profile (`ci`:
     more examples, no deadline — JIT compile times violate the default
     deadline).
   - Kernel signatures are fixed by the closed calling convention, so test
     kernels will have unused arguments; add a per-file ruff ignore for
     `ARG` in `tests/` rather than weakening the global config.

4. Developer loop, documented in README (no task runner — three commands
   don't need one):

       uv run pytest
       uv run ruff check --fix . && uv run ruff format .
       uv run ty check

## 2. Module layout

Minimal: eight modules, mapping one-to-one onto SKETCH.py sections so a
reader can diff sketch against implementation. No packages-within-package,
no `utils.py`.

    src/formax/
        __init__.py    public API re-exports (the names EXAMPLE.py imports)
        statics.py     [0] StaticArray
        mesh.py        [1] MeshData, Groups, unit_square (adapters come later
                           and live in a separate module when they do)
        elements.py    [2] Element, ReferenceElement, _tabulate cache, P0/P1/P2
        space.py       [2] FunctionSpace, build_space, edge enumeration
        constraints.py [4] Constraints, prolong, restrict
        form.py        [3+5] Measure, FacetMeasure, dx, ds, Q, Term,
                           energy/flux, PerRegion/Spatial/FieldData,
                           _prepare_params, Saddle, Problem, _TermPlan,
                           _sorted_scatter
        assemble.py    [6+7+8] cell_geometry, physical_grads, facet_geometry,
                           _lower_energy, _cell_kernel_inputs, _chunked_map,
                           residual_full, residual, assemble_scalar
        solve.py       [9] solve (Optimistix Newton over Lineax CG)

Judgement calls, stated:
- Geometry and assembly share a module: `cell_geometry` has exactly one
  consumer family and splitting them buys nothing at this size.
- Measures live with Terms/Problem in `form.py`: they meet only at Problem
  construction, and that meeting point is the module's whole story.
- Deferred names (`interface`, `Probes`, `project`, shape stack) do NOT get
  stub files. A module is created when its first working function lands.

## 3. Minimum testable subset

The thinnest vertical slice that exercises every architectural commitment
that is cheap to test now and expensive to retrofit later.

**In:** P0 + P1 elements; `unit_square` mesh with named cell/facet groups;
`build_space` with sorted-edge enumeration (edges built now — P2 and the
incidence map `G` consume them later); volume Measures via `dx`; Dirichlet
constraints (constant and callable values) with the phase-1 sorted-restrict
product; plain-constant and `PerRegion` params; energy Terms only;
`Problem` with its loud validation; `cell_geometry` / `physical_grads`;
`_chunked_map` (fixed-shape, checkpointed); deterministic per-field scatter;
`residual` / `residual_full` / `assemble_scalar`; `solve` = Optimistix
Newton + Lineax CG, `on_fail="error"` only.

**Out (and where it goes):** surface assembly and `ds` facet selection —
plan 002, deliberately next: PHILOSOPHY §7 wants it built alongside, not
after. P2 (needs dof_coords + edge dofs in constraints) — plan 002. Jacobi
preconditioner — plan 002 (unpreconditioned CG is fine at this mesh size;
SKETCH says so). gmsh/meshio adapters, `Spatial`/`FieldData` lowering,
`frozen`, periodic constraints, `on_fail="nan"`, probes, flux kernels,
Saddle routing, the shape stack — later plans, in roughly that order.

### Build order (each step lands with its tests)

1. **`statics.py`** — StaticArray as sketched.
   Tests: hash stable across equal arrays, unequal on content change,
   immutability enforced. Hypothesis over small int/float arrays.

2. **`elements.py`** — closed-form P0/P1 tables (P2 tables may be written
   now if trivial, but nothing in this plan consumes them); Gauss–Legendre
   quadrature on the reference triangle for degrees 1–4; geometry tables
   are the P1 tables verbatim at the same points. Facet table slots exist
   on ReferenceElement but may raise until plan 002.
   Tests: partition of unity (Σφ = 1 at every quad point), gradients sum
   to zero, quadrature exactness on monomials up to the stated degree.

3. **`mesh.py`** — MeshData, Groups, `unit_square(nx, ny)` producing cell
   group `"domain"` and facet groups `"left"/"right"/"bottom"/"top"`
   (facet groups are carried in MeshData now, consumed in plan 002).
   Tests: cell count, CCW orientation of every cell, group lookups raise
   KeyError listing available names.

4. **`space.py`** — `build_space`: sorted-edge enumeration, dofmap (== cells
   for P1), returns `(FunctionSpace, Groups, coords0)` with coords never
   stored on the space.
   Tests: edge count matches Euler's formula on unit_square; dofmap indices
   in range; FunctionSpace is hashable and leafless
   (`jax.tree_util.tree_leaves` is empty).

5. **`constraints.py`** — `Constraints.build` (Dirichlet only: scalar and
   callable values; conflicting values at shared nodes → error, equal
   merge), `prolong`, `restrict` with the phase-1 argsorted segment
   product.
   Tests: round-trip `restrict(prolong(u)) == u` for zero-offset BCs;
   adjointness `⟨P u, r⟩ == ⟨u, Pᵀ r⟩` (hypothesis, random u, r);
   restrict equals a naive `.at[].add()` scatter bitwise.

6. **`assemble.py` part 1: geometry** — `cell_geometry`, `physical_grads`.
   Tests: the einsum-order trap named in SKETCH — randomized affine cells
   against analytic gradients (structured meshes hide the transpose bug,
   so the test mesh must not be structured); detJ error fires on an
   inverted cell.

7. **`form.py`** — markers, measures, Term constructors, `_sorted_scatter`,
   `_TermPlan`, `Problem` with its validation errors.
   Tests: every loud error in the sketch actually raises with the promised
   message content (unknown field in a Term, untouched field, field-free
   term without explicit degree, PerRegion missing a region names the
   split-source pattern); Problem passes through `jax.jit` as a static
   argument without retracing on second call.

8. **`assemble.py` part 2: assembly** — `_lower_energy`,
   `_cell_kernel_inputs`, `_chunked_map`, `_volume_term_residual`,
   `residual_full`, `residual`, `assemble_scalar`.
   Tests:
   - grad-consistency (THE invariant, PHILOSOPHY §10):
     `jax.grad(assemble_scalar ∘ prolong)(u_free) == residual(u_free)`
     to tight tolerance, on an unstructured-ish (randomly perturbed
     interior) mesh.
   - `_chunked_map` equals plain vmap bitwise, including a batch_size that
     does not divide n_cells (padding path).
   - scatter determinism: two runs bitwise-identical; sorted path equals
     naive scatter-add.
   - a hand-integrable single-triangle case: Dirichlet energy of a linear
     field matches the closed form.

9. **`solve.py`** — Newton via `optx.root_find` with a Lineax CG linear
   solver, routed by `structure == "spd"`; explicit `linear_solver`
   override; non-energy structure → loud error (even though flux terms
   don't exist yet, the error path does).
   Tests: on the affine Poisson residual, Newton reports convergence in
   one step; solution matches a dense `numpy.linalg.solve` of the
   assembled system (assembled by brute force in the test via
   `jax.jacfwd(residual)` — small mesh, test-only).

10. **End-to-end acceptance** (`tests/test_endtoend.py`) — the plan's exit
    criteria, mirroring EXAMPLE.py minus gmsh:
    - Poisson MMS: manufactured `u = sin(πx)sin(πy)` on unit_square,
      f via the energy kernel `½|∇u|² − f u` with `Spatial`-free constant
      handling (f folded into the kernel via `q.x` — q already carries x);
      max nodal error shrinks by ~4× per mesh halving (P1, second order).
    - Two-region PerRegion problem (left/right half domains as two cell
      groups in a second builder variant or via a split of "domain"):
      exercises per-measure lowering and the missing-region error.
    - Differentiate through the solve: `jax.grad` of a scalar objective
      w.r.t. a material constant matches central finite differences to
      1e-6 relative; the same w.r.t. `coords` runs and matches finite
      differences on a coarse mesh (slow: mark it, keep it small).
    - Purity check: two jitted solves from the same inputs are bitwise
      identical; jitting `objective` and calling at two different `nu`
      values does not retrace (compile-counter via a traced-side print or
      `jax.make_jaxpr` comparison — keep it simple).

### Acceptance criteria

- `uv run pytest` green; `uv run ruff check .` and `uv run ty check` clean.
- The grad-consistency, determinism, and one-step-Newton tests exist and
  pass — these are the tests later plans must keep green.
- `formax.__init__` exports exactly the names the e2e test imports, and
  nothing that raises NotImplementedError.
- No module imports gmsh, meshio, or matplotlib. `import formax` performs
  no config mutation and no work beyond definitions.

### Explicitly not in this plan

Surface terms, P2, Jacobi preconditioning, gmsh ingestion, probes,
`on_fail="nan"`, frozen measures, periodic constraints, Spatial/FieldData
lowering, flux kernels, and everything in SKETCH sections [10]–[11].
Plan 002 should start with surface assembly + P2 + Jacobi, because those
three unlock the wire example (EXAMPLE.py) as the second acceptance test.
