# Plan 003 — gmsh/meshio ingestion and Probes

Goal: after this plan, EXAMPLE.py runs verbatim — the only edits being the
import line (`sketch` → `formax`) and asserts where it prints: build the
wire model in a live gmsh session, ingest it through `from_gmsh_model`,
locate a probe at (0.05, 0), solve, read `|B|(0.05)` off `probes.grads`,
and `jax.grad` the whole pipeline w.r.t. the drive current. On the way it
lands exactly the two items plans 001/002 deferred here: the mesh adapters
(gmsh primary, meshio secondary) and `Probes`. Nothing else.

Everything here is a subset of SKETCH.py. Where this plan defers something,
SKETCH.py stays the record of the full seam; nothing lands that would need
undoing to reach it.

Style, unchanged: when in doubt, choose "grog" solutions; the ideal snippet
could pass as one of Norvig's pytudes; Google-style docstrings; simple
language, jargon only where specificity earns it. Plan 001's and 002's
invariant tests (grad-consistency incl. surface terms and P2, bitwise
determinism, one-step Newton, MMS orders, AD-vs-FD through the
preconditioned solve, the wire reaction balance) must stay green,
untouched, throughout.

---

## 1. Scope

**In:** `adapters.py` — `from_gmsh_model` (primary), `from_gmsh_file`,
`from_meshio` (secondary), all thin front-ends over one shared finisher
(orientation repair, tagged-line → (cell, local_facet) matching, dim-0
point groups, periodic node pairs, loud diagnostics); `probes.py` —
`Probes.locate` / `.values` / `.grads`; gmsh + meshio as an optional
extra and dev-group dependencies (never core); the EXAMPLE.py acceptance
test.

**Out (and where it goes):** `Spatial`/`FieldData` lowering, periodic and
`fix_constant` **constraints** (ingestion of periodic pairs is in — see the
judgement call below — but `Constraints.build` still refuses them),
`on_fail="nan"`, Saddle/MINRES routing, `interface()` (interior tagged
lines refuse loudly, naming it), flux-term coverage, frozen-measure tests,
the two-level P1-in-P2 preconditioner, `project`/`norm`,
`edge_vertex_incidence`, in-trace point location via a spatial hash
(particle tracing; `Probes.locate` is phase-1 brute force on purpose),
`rebuild`/probe relocation, VTK export through meshio, and SKETCH sections
[10]–[11] — later plans, in roughly that order.

## 2. Module changes

Two new modules — the first since plan 001, both sanctioned by its layout
note: "adapters come later and live in a separate module when they do";
"a module is created when its first working function lands". Judgement
calls, stated:

- **One `adapters.py`, gmsh and meshio imported inside the functions.**
  `formax.__init__` re-exports the three adapter functions, so the
  function-local imports are what keep "import formax pulls in no
  adapters" true (plan-001 acceptance, now tested by subprocess rather
  than by not shipping the code). A user without gmsh installed gets a
  plain `ModuleNotFoundError` at the call, which names the fix well
  enough; no custom wrapper.
- **`Probes` gets its own `probes.py`, not a slot in `assemble.py`.**
  SKETCH files it under section [8], but point evaluation is not assembly
  — no measures, no scatter, no chunking; it consumes only
  `physical_grads` and the element tables. A 407-line `assemble.py` does
  not need a fourth concern.
- **`Probes` stores derived static tables** (basis values/gradients at the
  located reference points, the owning cells' vertex and dof rows) beyond
  SKETCH's three fields. All phase-1 products of (space, cell, ref_coords)
  — additive, cheap, and they keep `values`/`grads` to one einsum each.
- **Periodic node-pair ingestion is in; periodic constraints stay out.**
  The adapter's job is to be complete against MeshData's existing schema
  so the future periodic-constraints plan is core-only. ~15 lines,
  directly testable (matched coordinates differ by the declared offset).
- **Interior tagged lines are a loud NotImplementedError** naming
  `interface()` as the seam. `ds()` is exterior-only today; silently
  picking a side would be a wrong answer waiting to happen.
- **gmsh/meshio land as `formax[io]`** (optional extra) and in the dev
  group so the suite always exercises them. Core `dependencies` unchanged.

### pyproject.toml

    uv add --optional io gmsh meshio
    uv add --dev gmsh meshio

README gains one line: adapters need `formax[io]` (or the dev group).
Environment note, checked at step 1 before anything depends on it: the
gmsh wheel links GL libraries even headless; on a bare WSL/CI image
`import gmsh` can fail wanting `libglu1-mesa` — if it does, record the
apt line in README rather than working around it.

### adapters.py

One private finisher both adapters call — orientation repair and facet
matching are written once:

    _finish(points, cells, cell_groups, tagged_lines, point_groups,
            periodic) -> MeshData

1. **Planarity + dtype**: points arrive (n, 3) from both sources; assert
   `|z| ≤ tol` loudly, drop the column. Cells to int64, points to float64.
2. **Orientation repair**: signed area per cell (the plan-001 by-hand
   cross product); swap columns 1↔2 where negative; area == 0 → loud
   error with the cell id. No warning on flips — gmsh orientation is
   arbitrary and repair is this function's stated job.
3. **Facet matching, after repair by construction**: tagged lines arrive
   as vertex pairs; sort each pair and look it up in the sorted unique
   edge table built from the *repaired* cells (same `LOCAL_FACET_VERTS`
   construction as `mesh._boundary_facets` — reuse the module's helpers,
   don't re-derive). Each boundary edge has exactly one (cell,
   local_facet) owner; matching by sorted vertex pair is
   orientation-independent, which is what makes SKETCH's "step 4 MUST run
   after step 2" pin automatic here. Edge used by two cells → the
   `interface()` refusal; pair not an edge at all → loud error ("tagged
   line is not an edge of any cell — was the mesh regenerated after
   tagging?").
4. **Diagnostics**: no cell groups at all → loud error (physical groups
   are the API's whole vocabulary; say `addPhysicalGroup`); cells in no
   group → `warnings.warn` naming the `Mesh.SaveAll` footgun (a file
   written without SaveAll silently drops them); boundary facets in no
   facet group → warn with the count (EXAMPLE tags the full rim, so the
   acceptance path is warning-free).

`from_gmsh_model(model) -> MeshData` — reads a live session, never
initializes or finalizes it, mutates nothing:

- nodes via `mesh.getNodes()`; gmsh node tags are 1-based and possibly
  non-contiguous — build tag → row map, keep only nodes referenced by
  corner connectivity (midpoint stripping orphans the rest), compact in
  ascending-tag order.
- 2D elements via `mesh.getElements(2)`: type 2 (3-node triangle) taken
  as-is; type 9 (6-node) → first three nodes per element, one
  `warnings.warn` ("second-order mesh: midpoints stripped; formax P2
  re-derives midpoints from straight edges"). No 2D elements → loud error
  ("generate the mesh first").
- groups: `getPhysicalGroups(d)` for d in {2, 1, 0} + `getPhysicalName` +
  `getEntitiesForPhysicalGroup` + per-entity `getElements`/`getNodes`;
  element tags → cell rows via a tag → row map. Unnamed physical group →
  loud error (names are the only vocabulary downstream). Dim 1 → vertex
  pairs for the finisher; dim 0 → point_groups (SKETCH's magnet example
  reads `groups.points["sensors"]`).
- periodic: for each 1D entity, `mesh.getPeriodicNodes(1, tag)` →
  `(master_tag, node_tags, master_node_tags, transform)`; nonempty →
  `PeriodicPair(name, master, slave)` with name = the physical name of
  the slave curve if it has one, else `f"periodic_{tag}"` — stated in the
  docstring, revisited when periodic constraints land.
- Verify the exact API signatures against the installed gmsh at
  implementation time (plans 001/002 each found one such quirk; budget
  for one here — likely candidates: `getElements` return nesting,
  `getPeriodicNodes` arity across gmsh versions).

`from_gmsh_file(path) -> MeshData` — owns a private session:
initialize (guarded by `gmsh.isInitialized()` — gmsh is a process-global
singleton), `gmsh.open(path)`, delegate to `from_gmsh_model`, finalize in
a `finally`. A `.msh` with no 2D elements hits the same loud error.

`from_meshio(mesh) -> MeshData` — secondary path, no gmsh session:
points; triangle blocks concatenated; `cell_data["gmsh:physical"]` per
block for tags; `field_data` (name → [tag, dim]) inverted for names; line
blocks + tags → tagged pairs; vertex blocks → point_groups. No periodic
(meshio does not carry gmsh's periodic correspondences — one docstring
sentence). Everything after extraction is `_finish`, shared by
construction.

### probes.py

    class Probes(eqx.Module):            # fully static, hashable, leafless
        space: FunctionSpace             # static
        cell: StaticArray                # (n_p,)
        ref_coords: StaticArray          # (n_p, 2)
        shape_vals: StaticArray          # (n_p, n_b)   basis at ref_coords
        grads_ref: StaticArray           # (n_p, n_b, 2)
        verts: StaticArray               # (n_p, 3)     owning cells' vertices
        dofs: StaticArray                # (n_p, n_b)   owning cells' dof rows

- `locate(space, coords0, points)` — phase-1 numpy. Barycentric
  coordinates of every point w.r.t. every cell (n_p × n_cells; brute
  force is the grog solution — probes are few and this runs once; the
  in-trace spatial hash stays a SKETCH note). Owner = argmax over cells
  of the minimum barycentric coordinate (the most-interior cell —
  deterministic for points on shared edges/vertices). Require that
  maximum ≥ −1e-9: barycentric units, hence scale-free; below it, loud
  error listing the offending point's index and coordinates. Then
  tabulate `_TABLES[element.name]` at the located reference points and
  gather the owners' vertex and dofmap rows — the derived static fields.
  Docstring carries SKETCH's two usage notes verbatim: grad at a mesh
  node depends on the arbitrary owning cell (place B sensors interior to
  air cells), and under shape optimisation a probe moves with the mesh.
- `values(coords, dofs) -> (n_p, 1)`: `einsum("pb,pb->p", shape_vals,
  dofs[probe_dofs])`, vec axis appended. `coords` is accepted and unused
  — Lagrange point values at fixed reference coordinates don't depend on
  geometry; the argument stays for API uniformity and the isoparametric
  seam (one docstring sentence).
- `grads(coords, dofs) -> (n_p, 1, 2)`: gather `x_e = coords[verts]`
  (n_p, 3, 2); per-probe Jacobian from the constant P1 geometry gradients
  (`_BARY_GRADS`, matching `cell_geometry`'s J convention); guard
  `eqx.error_if(det <= 0)` — loud-and-early, consistent with
  `cell_geometry`'s default; no `on_fail` dial until a sweep needs one
  (in an `on_fail="nan"` sweep the solve has already poisoned the
  member). Physical gradients through the existing `physical_grads`
  einsum with n_p standing in for the quad axis — the transpose trap is
  already tested once; reuse, don't restate. Normals-free, measure-free:
  this is why probes are not assembly.

### __init__.py

Exports grow by exactly `Probes`, `from_gmsh_model`, `from_gmsh_file`,
`from_meshio`. Nothing that raises NotImplementedError.

## 3. Build order (each step lands with its tests)

1. **Dependencies.** The two `uv add`s; `import gmsh, meshio` smoke test
   (this is where a missing `libglu1-mesa` surfaces — resolve/document
   before anything builds on it). Expect `ty` to be quiet — gmsh/meshio
   are installed in the dev env, so the function-local imports resolve;
   if their untyped surfaces trip it, scope the ignore to `adapters.py`
   (the plan-001 ruff pattern applied again).

2. **probes.py** — needs no gmsh; built-in meshes only. Tests:
   - locate: points at known centroids of `unit_square(2, 2)` land in the
     right cells with the right ref_coords; a point outside raises
     listing its coordinates; a point exactly at a shared vertex gets a
     deterministic owner and (values being continuous) still evaluates
     exactly.
   - exactness: a linear field's nodal interpolant on P1 — `values` and
     `grads` exact at random interior points; quadratic (x² + xy) on P2
     likewise (the P2 tables are already pinned; this pins the probe
     path through them).
   - static purity: Probes is hashable and leafless
     (`jax.tree_util.tree_leaves == []`); jitted `values`/`grads` don't
     retrace on a second call; repeated evaluations bitwise identical.
   - AD, both arguments: `jax.grad` of a probe value w.r.t. `dofs` is
     the interpolation row (compare against `shape_vals` scattered into
     the dof vector); w.r.t. `coords` matches central finite differences
     (`grads` depends on coords through invJ — the probe-moves-with-mesh
     fact made testable, §4 again).
   - through the solve: on a coarse `disk`, `jax.grad` of
     `probes.grads(...)`-built `|B|` w.r.t. a material constant matches
     central FD to ~1e-6 relative — the acceptance test's derivative
     path on a mesh that compiles fast.

3. **`_finish` + `from_meshio`** — the finisher is fully testable via
   hand-built `meshio.Mesh` objects, no gmsh session. Tests:
   - orientation repair: a two-triangle mesh with one CW cell →
     `build_space` accepts the result; a zero-area cell → loud error.
   - the after-repair pin: tag a boundary line of the CW cell; the
     returned (cell, local_facet) row selects exactly that edge's
     vertices via `facet_vertices` *after* the flip.
   - refusals: an interior tagged line raises naming `interface()`; a
     tagged pair that is no edge raises; no cell groups raises naming
     `addPhysicalGroup`; unnamed group raises.
   - warnings: an untagged cell warns naming `Mesh.SaveAll`; an untagged
     boundary facet warns with the count.
   - non-planar points (z ≠ 0) raise.

4. **`from_gmsh_model` + `from_gmsh_file`.** A conftest fixture owns
   initialize/finalize (guarded by `isInitialized`, finalizing in
   teardown — gmsh is process-global; tests must not leak sessions).
   Tests, on EXAMPLE.py's `make_wire_model` transcribed as a test helper:
   - groups: cell groups {wire, air} partition all cells; facet group
     {outer} nonempty; every outer facet's vertices at radius R to 1e-12;
     outer facets form a closed loop (each rim vertex appears exactly
     twice).
   - geometry: group areas sum to the polygon-deficit-corrected disk
     areas (~sinc² factor, the plan-002 number); `build_space` passes
     (CCW everywhere) for P1 and P2.
   - second order: `mesh.setOrder(2)` on the same model → identical
     corner topology to the order-1 read, and the stripping warning
     fires.
   - `from_gmsh_file`: `gmsh.write` the wire model to a tmp `.msh`, read
     it back → same points (allclose), same group names, same facet sets.
     Also: written *without* `Mesh.SaveAll` after deliberately leaving a
     region untagged → the missing-cells symptom is caught by the
     diagnostics (this is the footgun test, on the file path where it
     actually bites).
   - periodic: a gmsh rectangle with `setPeriodic` left→right → one
     PeriodicPair; matched node coordinates differ by exactly the
     declared x-offset, y equal to 1e-12.
   - cross-adapter: `meshio.read` of the written `.msh` through
     `from_meshio` equals the `from_gmsh_model` MeshData (points
     allclose; identical groups up to row order) — the shared-finisher
     guarantee, tested rather than asserted.
   - purity of the import graph: a subprocess runs
     `import formax; assert "gmsh" not in sys.modules and "meshio" not
     in sys.modules`.

5. **EXAMPLE acceptance** (`tests/test_example.py`) — EXAMPLE.py verbatim:
   same `make_wire_model(h=0.004)`, same Terms, same `B_mag`, prints
   replaced by asserts, parametrized over {P1, P2} (EXAMPLE uses P1; the
   P2 leg exercises the P2 dofmap and probe gradients on a genuinely
   unstructured mesh for the first time):
   - `|B|(0.05)` vs exact `μ0·I/(2π·0.05)` = 4e-6 T: P1 to 5% (piecewise-
     constant gradient at h/r ≈ 0.08 — assert the budget, record the
     actual in the status report), P2 to 2%.
   - P2 beats P1 on the same mesh, strictly.
   - `jax.grad(B_mag)(I)` equals `B/I` to 1e-8 relative — linearity
     through gmsh mesh, preconditioned solve, and probe, in one line.
   - two runs bitwise identical (the determinism invariant riding along
     on the new ingestion path).

## 4. Acceptance criteria

- `uv run pytest` green; `uv run ruff check .`, `ruff format --check`,
  and `uv run ty check` clean. Suite stays under ~160 s on CPU (002
  landed at ~122 s; the additions are meshing seconds and two wire-sized
  solves — if the budget breaks, the recorded levers remain pytest-xdist
  or JAX's persistent compilation cache, a deliberate dev-env change,
  not test trimming).
- Every plan 001 and 002 invariant test passes unmodified.
- The EXAMPLE test differs from EXAMPLE.py only in the import line and
  print→assert — checked by eye at review, stated in the test docstring.
- `formax.__init__` grows by exactly `Probes`, `from_gmsh_model`,
  `from_gmsh_file`, `from_meshio`; the subprocess test proves importing
  formax pulls in neither gmsh nor meshio; core `dependencies` in
  pyproject are unchanged.
- Probes is static (hashable, leafless), and its `grads` shape derivative
  is AD-vs-FD verified.

## 5. Explicitly not in this plan

`Spatial`/`FieldData` lowering, periodic and `fix_constant` constraints
(the ingested PeriodicPairs wait), `on_fail="nan"`, Saddle/MINRES,
`interface()`, flux-term coverage, frozen-measure tests, the two-level
P1-in-P2 preconditioner, `project`/`norm`, `edge_vertex_incidence`,
in-trace point location, `rebuild`/probe relocation, VTK export, and
everything in SKETCH sections [10]–[11].
