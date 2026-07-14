# Plan 002 — Surface assembly, P2, Jacobi preconditioning

Goal: after this plan, `uv run pytest` proves the wire problem — the
physics of EXAMPLE.py minus gmsh and probes — end-to-end: magnetostatics
on a built-in two-region disk mesh, split-source Terms, Dirichlet at the
rim, P1 **and** P2 elements, Jacobi-preconditioned CG by default, and
`jax.grad` straight through the solve. On the way it lands exactly the
three items plan 001 deferred to the front of this plan: exterior surface
assembly (`ds`), P2, and the Jacobi preconditioner. Surface assembly goes
first among equals because PHILOSOPHY §7 wants it built alongside the
volume path, not bolted on after.

Everything here is a subset of SKETCH.py. Where this plan defers something,
SKETCH.py stays the record of the full seam; nothing lands that would need
undoing to reach it.

Style, unchanged from plan 001: when in doubt, choose "grog" solutions;
the ideal snippet could pass as one of Norvig's pytudes; Google-style
docstrings; simple language, jargon only where specificity earns it.
Plan 001's invariant tests (grad-consistency, bitwise determinism,
one-step Newton, MMS order, AD-vs-FD through the solve) must stay green,
untouched, throughout.

---

## 1. Scope

**In:** facet tables on `ReferenceElement` (1D Gauss embedded in each of
the 3 local edges, full `n_b` columns per edge); `FacetMeasure` and `ds()`;
`facet_geometry`; surface residual and surface scalar assembly with `q.n`;
P2 (closed-form tables, edge-dof dofmap, `dof_coords`, boundary dofs in
`Constraints.build`); `_jacobi_diag` and the preconditioned default CG
route; a built-in `disk` mesh builder; the wire acceptance test.

**Out (and where it goes):** gmsh/meshio adapters and `Probes` — plan 003,
deliberately paired: they are exactly what remains to run EXAMPLE.py
verbatim. `Spatial`/`FieldData` lowering, periodic and `fix_constant`
constraints, `on_fail="nan"`, Saddle routing, `interface()`, frozen-measure
tests (the `stop_gradient` hook exists, still untested), flux-term test
coverage, the two-level P1-in-P2 preconditioner (roadmap; promotion is
governed by an iteration budget, not taste), and the shape stack — later
plans, in roughly that order.

## 2. Module changes

No new modules. Every change lands in an existing file, keeping the
one-to-one map onto SKETCH.py sections. Judgement calls, stated:

- **Robin and Neumann ship as test kernels, not library functions.** A
  Neumann load is the surface energy density `-g*u`; Robin is
  `0.5*alpha*u**2 - alpha*u_env*u`. The library's job ends at making `ds()`
  and the closed kernel arity uniform across volume and surface — shipping
  named BC helpers would be a third way to say the physics.
- **`FacetMeasure` has no `frozen` and no `batch_size`** (as sketched). The
  boundary is O(√n_cells); chunking a facet loop buys memory nobody is
  short of, and freezing stays per-volume-measure. Plain vmap.
- **`_jacobi_diag` lives in `assemble.py`**, not `solver.py`: it is
  assembly (same per-cell prologue, same sorted scatter), and `solver.py`
  already imports from `assemble.py`, not vice versa.
- **The disk builder is a phase-1 numpy exercise in `mesh.py`**, next to
  `unit_square` — adapters still stay out of the core import graph.

### elements.py

1. **1D Gauss–Legendre rules** on [-1, 1], keyed by exactness like the 2D
   dict: degree 1 → 1 point, 3 → 2 points, 5 → 3 points; weights sum to 2
   (the physical L/2 scaling belongs to `facet_geometry`). A request for
   degree d gets the smallest rule with exactness ≥ d, same helper shape
   as `_quad_rule`.
2. **P2 tables.** Local ordering pinned to the facet convention already in
   the file: dofs (v0, v1, v2, e0, e1, e2) where edge dof `3+k` is the
   midpoint of the edge opposite vertex k, i.e. of `LOCAL_FACET_VERTS[k]`.
   With barycentric l = (1-x-y, x, y): vertex basis `l_i*(2*l_i - 1)`,
   edge basis `4*l_a*l_b` for (a, b) = LOCAL_FACET_VERTS[k]; gradients by
   hand from `grad l_i`. `P2 = Element(name="P2", n_basis_per_cell=6,
   default_quad_degree=4)` — the degree-4 rule already exists.
3. **Facet tables on `ReferenceElement`**, for P0/P1/P2 uniformly:
   `facet_q_1d (n_qf,)`, `facet_q_w (n_qf,)`,
   `facet_shape_vals (3, n_qf, n_b)`, `facet_grads_ref (3, n_qf, n_b, 2)`.
   Built by mapping the 1D points onto each local edge,
   `x(s) = v_a + (s+1)/2 * (v_b - v_a)`, and evaluating the FULL basis —
   zeros where a basis function is unsupported on that edge, so downstream
   einsums are uniform. The 1D rule is selected by the same degree as the
   volume rule, so `plan.ref` and every `field_refs[n]` at one measure
   agree on n_qf by construction. On facet k, `l_k = 0` kills the vertex-k
   and the two other edge basis functions: exactly 3 nonzero columns for
   P2 (2 for P1, 1 for P0) — a test, and the fact that makes "full n_b
   columns" honest rather than wasteful.

### mesh.py

`disk(regions, n_theta, n_rings)` — a structured polar disk:
`regions: dict[str, float]` maps region name → outer radius in increasing
order (`{"wire": a, "air": R}`); `n_rings: dict[str, int]` gives radial
resolution per region (linspace within each region is fine; note geomspace
in the air as the upgrade if an error budget ever demands it). Vertex 0 is
the center (the wire test reads `A[0]`); each ring has `n_theta` vertices;
the center fan is `n_theta` triangles, each ring band `2*n_theta`, all CCW.
Region boundaries fall exactly on rings, so cell groups are exact by
construction (no centroid classification). One facet group `"outer"`.
Tests: CCW everywhere (build_space checks, but assert here too), cell
groups partition all cells, outer facet vertices at radius R, cell/vertex
counts by formula.

### space.py

- `build_space` P2 branch: dofmap column `3+k` is
  `n_verts + edge_id(sorted(LOCAL_FACET_VERTS[k] vertices))`, edge ids by
  lookup into the already-built sorted unique edge table (searchsorted).
  `n_dofs = n_verts + n_edges`.
- `dof_coords` P2 branch, per the sketch: `concat([coords,
  coords[edges].mean(axis=1)])` — straight-edge midpoints, part of the
  isoparametric seam, derived in-trace.
- New helper `facet_dofs(space, facets) -> onp.ndarray`: the dof ids a
  (cell, local_facet) array touches — vertex pairs via `facet_vertices`,
  plus the edge dof for P2. This is the one place the "a tagged curve
  contributes vertex AND edge dofs" rule lives; `Constraints.build`
  consumes it.

### constraints.py

Replace the P1-only vertex logic in `Constraints.build` with
`facet_dofs`; drop the `element.name != "P1"` refusal. Conflict/merge
logic is already dof-level and survives unchanged. Callable Dirichlet
values are already evaluated at `space.dof_coords(coords)` by `prolong`,
so P2 midpoint rows work with no change there — the Dirichlet trace of a
non-quadratic callable is interpolation at the dof positions, standard
and worth one sentence in the docstring.

### form.py

- `FacetMeasure` (name, facet_cell, facet_loc, degree, on_fail — as
  sketched) and `ds(groups, name, *, degree=None, on_fail="error")` with
  the same loud KeyError listing available facet groups.
- `Term.measure` widens to `Measure | FacetMeasure`.
- `Problem._plan` branches: scatter rows gather `dofmap[facet_cell]` for
  facet measures (a corner cell owning two boundary facets appears twice —
  the sorted scatter handles duplicates by construction). Existing
  validation applies verbatim (field-free terms need an explicit degree on
  facet measures too).
- `Q.n` already exists; the surface prologue fills it, volume leaves it
  None. `q.detJ` stays None on facets — a kernel reading it there fails at
  trace time, loudly, which is correct.

### assemble.py

- `facet_geometry(x_cell, loc, ref) -> (n, ds_w, x_q)` per the sketch:
  vertex coordinates directly (straight, sub-parametric edges — the
  isoparametric seam note carries over); outward normal from the CCW
  tangent rotation; `ds_w = facet_q_w * L / 2`. `on_fail` guards the one
  detectable degeneracy, `L <= 0` (`eqx.error_if` / NaN, same dial as
  detJ).
- `_facet_kernel_inputs(x_e, loc, u_es, plan)` — the surface twin of
  `_cell_kernel_inputs`: `q = Q(x=x_q, n=n)`; field values from
  `facet_shape_vals[loc]`, physical gradients from
  `physical_grads(facet_grads_ref[loc], invJ)` where invJ comes from the
  constant P1 geometry gradients (J is per-cell constant for straight
  P1 geometry; note in the docstring that curved geometry would need
  per-facet-point geometry tables — the seam widening here, on purpose).
  Indexing tables by the traced `loc` is fine: static shapes, dynamic
  index.
- `_surface_term_residual`: mirror of `_volume_term_residual` — gather
  coords and dofs by `facet_cell`, vmap the per-facet kernel (no
  chunking), pair with `(phi, grads)` weighted by `ds_w`, scatter through
  `plan.scatter`. Same `_lower_energy`, same determinism.
- `residual_full` routes on `isinstance(measure, Measure)`;
  `assemble_scalar` accepts surface energy terms (drop the volume-only
  refusal; the per-facet energy is `sum(ds_w * w(...))`).
- `_jacobi_diag(problem, coords, sol, params) -> dict[str, Array]` (full
  rows): for each energy term, the per-cell (or per-facet) local residual
  as a function of that field's local dofs, `jax.jacfwd` per field slot,
  take the (n_b, n_b) diagonal — n_b ≤ 6, this is cheap — and scatter
  through the existing sorted products. Cross-field blocks ignored
  (that's what Jacobi means; stated). Flux terms → NotImplementedError
  (the spd route is all-energy anyway). The solver restricts the summed
  full rows: with gather-form P and sign² = 1, `restrict(diag_full)` IS
  diag(PᵀJP) up to the ignored cross terms — one line, no new machinery.

### solver.py

Default spd route becomes Jacobi-preconditioned CG, built once per
`solve` call at the initial guess and wrapped in `stop_gradient` — the
stale-values licence of PHILOSOPHY §4: convergence may depend on it, the
answer may not. Mechanics:

- `diag = restrict(stop_gradient(_jacobi_diag(...)))` per field, at
  `prolong(free0)`.
- The preconditioner is a `lx.FunctionLinearOperator` over the free-dof
  dict structure (from `jax.eval_shape`), dividing by the diagonal,
  tagged positive_semidefinite. No zero-guard on the divide: a zero
  diagonal is a singularity symptom and should surface, not be masked.
- A thin wrapper `AbstractLinearSolver` that delegates init/compute/
  transpose/conj to an inner `lx.CG`, injecting
  `options={"preconditioner": ...}` — lineax takes the preconditioner as
  an approximation of the INVERSE operator; verify that convention and
  the option name against the installed lineax at implementation time.
  Also verify optimistix's Newton doesn't already pass options that need
  merging (plan 001 found two such quirks; expect one here).
- `linear_solver=` override behavior unchanged: an explicit solver is the
  user's whole choice — no Jacobi injection into it. The same wrapper
  instance goes to both `optx.Newton` and `optx.ImplicitAdjoint`, so the
  adjoint solve is preconditioned identically (symmetric: same solver).

### __init__.py

Exports grow by exactly what the new tests import: `P2`, `ds`, `disk`.
Nothing that raises NotImplementedError.

## 3. Build order (each step lands with its tests)

1. **1D rules + facet tables** (existing P0/P1). Tests: 1D exactness on
   monomials up to the stated degree; embedded facet points lie on the
   correct reference edge in CCW order; partition of unity per edge;
   exactly the supported columns are nonzero per edge.

2. **P2 volume tables.** Tests: Kronecker-delta property at the 6 nodes
   (vertices + midpoints, the ordering pin); partition of unity and
   gradient-sum-zero at every quad point; a quadratic (e.g. x² + xy)
   interpolated at the nodes is reproduced exactly — values and gradients
   — at all quad points; the P2 facet-table column fact from step 1 now
   covers 3 nonzero columns.

3. **space.py: P2 dofmap, dof_coords, facet_dofs.** Tests:
   `n_dofs == n_verts + n_edges` (edge count already pinned by Euler in
   plan 001); neighbouring cells agree on their shared edge dof; dofmap
   in range; FunctionSpace still hashable and leafless; `dof_coords`
   midpoints by hand on a two-cell mesh; `facet_dofs` on unit_square
   returns each side's vertices plus (P2) its edge dofs.

4. **constraints.py via facet_dofs.** Parametrize plan 001's round-trip
   and adjointness hypothesis tests over {P1, P2}. New: a tagged side of
   unit_square fixes the right count (nx+1 vertices + nx edge dofs); a
   callable BC evaluated at midpoint positions matches the function
   there; the conflicting-corner error still fires with P2.

5. **Surface assembly** (form.py FacetMeasure/ds + assemble.py facet
   pipeline — one seam, one step). Tests:
   - `facet_geometry`: outward normals on all four unit_square sides,
     `x_q` on the segment, `ds_w` sums to the side length; under a random
     affine map of the mesh, normals stay outward-orthogonal to the
     mapped edge (the transpose-trap analogue for facets).
   - field-free surface functionals: `w = 1` over one side integrates to
     its length; `w = q.n @ e_x` style kernels return the right signed
     values per side (q.n is live and correctly oriented).
   - shape derivative: `jax.grad` of the perimeter functional w.r.t.
     coords matches central finite differences (facet normals/lengths are
     pure functions of coords — §4 made testable).
   - **grad-consistency including a surface term** (THE invariant,
     extended): volume Dirichlet energy + Robin surface energy on a
     randomly perturbed mesh; `grad(assemble_scalar ∘ prolong) ==
     residual` to 1e-13.
   - Robin exact: on unit_square, u(0)=0 Dirichlet left, Robin energy
     `0.5*α*u² − α*u_env*u` on the right, natural top/bottom → exact
     solution `u = α·u_env/(1+α)·x` is in P1 → solve matches to ~1e-12.
   - Neumann MMS: plan 001's `sin(πx)sin(πy)` with the top side switched
     from Dirichlet to the energy `-g*u`, `g = ∂u/∂n`; same ~4× error
     shrink per halving.
   - determinism: repeated surface residuals bitwise identical; facet
     scatter equals a naive `.at[].add()` bitwise (corner cells with two
     boundary facets covered by unit_square's corners).
   - a Problem holding a FacetMeasure passes through jit without
     retracing on the second call.

6. **P2 end-to-end.** Tests: grad-consistency on the perturbed mesh with
   P2 (1e-13); Poisson MMS with P2 — max nodal error over all dofs shrinks
   ≥ ~6× per halving, 8→16 (theory says 8× for O(h³); structured-mesh
   superconvergence may beat it — assert the floor, not the folklore);
   AD-vs-FD through a P2 solve w.r.t. a material constant.

7. **disk builder.** Tests as in §2.

8. **Jacobi.** Tests:
   - `_jacobi_diag` equals the diagonal of the dense
     `jax.jacfwd(residual)` on a small mesh — volume-only, and
     volume+Robin (surface terms contribute to the diagonal too).
   - preconditioned default solve equals a `linear_solver=lx.CG(...)`
     override solve to tight tolerance.
   - effectiveness, tested at the lineax level (optx hides iteration
     stats): build the free-dof Jacobian operator, solve with plain CG
     and with the Jacobi wrapper on plan 001's two-region problem at
     PerRegion contrast ~1e4; assert `stats["num_steps"]` strictly drops.
   - gradients unaffected: AD-vs-FD w.r.t. nu through the preconditioned
     solve (the `stop_gradient` is load-bearing; this is its test).

9. **Wire acceptance** (`tests/test_wire.py`) — EXAMPLE.py minus gmsh and
   probes, on `disk({"wire": 0.01, "air": 0.1}, n_theta=32,
   n_rings={"wire": 4, "air": 12})`, parametrized over {P1, P2}:
   `w_mag` over wire and air, `w_source` over wire only (split-source),
   `nu` a plain constant, `J` a plain constant scoped by the measure,
   Dirichlet 0 at `"outer"`, default solve (spd → Jacobi CG).
   - center value: `A[0]` vs analytic
     `μ0·I/(4π) + μ0·I·ln(R/a)/(2π)` to 2% relative — the dominant error
     is the inscribed-polygon wire (n_theta=32 → ~0.6% area deficit), so
     don't chase tighter with h.
   - reaction balance, machine-tight: sum of `residual_full` rows over the
     fixed outer dofs equals −(discrete wire current), computed as a
     field-free `assemble_scalar` of `w = J` over the wire measure (the
     plan 001 pattern, now on real physics).
   - Ampère as a surface functional: `assemble_scalar` of
     `-nu * (grad_A[0] @ q.n)` over `ds("outer")` ≈ the discrete current
     to ~5% — this is the surface-scalar-with-gradients-and-normals path
     earning its keep.
   - differentiability: `jax.grad` of `A[0]` w.r.t. `J` equals `A[0]/J`
     (linear problem) to ~1e-10 relative.
   - P2 beats P1: center-value error strictly smaller on the same mesh.

## 4. Acceptance criteria

- `uv run pytest` green; `uv run ruff check .`, `ruff format --check`,
  and `uv run ty check` clean. Suite stays under ~90 s on CPU.
- Every plan 001 invariant test passes unmodified.
- The new invariants exist and pass: grad-consistency with surface terms
  and with P2; facet-scatter determinism; `_jacobi_diag` == dense
  Jacobian diagonal; the wire reaction balance.
- The default spd route is Jacobi-preconditioned CG; an explicit
  `linear_solver=` still bypasses it untouched.
- `formax.__init__` grows by exactly `P2`, `ds`, `disk`; importing formax
  still performs no config mutation, no work beyond definitions, and
  pulls in no adapters.

## 5. Explicitly not in this plan

gmsh/meshio ingestion and `Probes` (plan 003 — together they finish
EXAMPLE.py verbatim), `Spatial`/`FieldData` lowering, periodic and
`fix_constant` constraints, `on_fail="nan"`, Saddle/MINRES routing,
`interface()`, flux-term coverage, frozen-measure tests, the two-level
P1-in-P2 preconditioner, `project`/`norm`, `edge_vertex_incidence`, and
everything in SKETCH sections [10]–[11].
