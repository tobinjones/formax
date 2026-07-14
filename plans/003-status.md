# Plan 003 — status report

**Outcome: complete.** Implemented 2026-07-14 on `dev`. All acceptance
criteria met except the suite-runtime estimate by a hair (deviation 5):
175 tests green (was 141), `ruff check`, `ruff format --check`, and
`ty check` clean, every plan-001/002 invariant test passing unmodified,
and EXAMPLE.py running verbatim — gmsh session → `from_gmsh_model` →
probe at (0.05, 0) → Jacobi-CG solve → `|B|` and `jax.grad` w.r.t. the
drive current.

## What landed

Two new modules, both sanctioned by plan 001's layout notes:

| Module | Contents |
|---|---|
| `adapters.py` | `from_gmsh_model` (live session, read-only), `from_gmsh_file` (owns/borrows a session, restores the caller's model), `from_meshio` (duck-typed — meshio itself is never imported); one shared `_finish` doing planarity, node compaction, orientation repair, sorted-pair facet matching, and the loud diagnostics |
| `probes.py` | `Probes.locate` (phase-1 brute-force most-interior-cell location, scale-free barycentric tolerance) and `values`/`grads` (one einsum each over phase-1 derived static tables; `grads` reuses `physical_grads`) |
| `__init__.py` | grew by exactly `Probes`, `from_gmsh_model`, `from_gmsh_file`, `from_meshio` |

gmsh + meshio landed as the `formax[io]` optional extra plus dev-group
entries; core `dependencies` unchanged; a subprocess test proves
`import formax` pulls in neither.

## The EXAMPLE numbers (h = 0.004: 8,072 cells, 4,116 vertices)

- `|B|(0.05)` vs exact 4e-6 T: P1 −3.23% (budget 5%, from the
  piecewise-constant gradient at h/r ≈ 0.08), P2 −0.49% (budget 2%).
  P2 strictly beats P1.
- `jax.grad(B_mag)(I)` equals `B/I` to 2e-9 relative — one grad through
  gmsh mesh, preconditioned solve, and probe.
- Two runs bitwise identical.

## Findings and deviations

1. **gmsh 4.15 needed no GL shim**: headless import and meshing work on
   this WSL image out of the box, so the plan's `libglu1-mesa` README
   caveat was not needed and was not written.
2. **Node ordering is not an adapter contract.** `getNodes` returns
   nodes in entity-traversal order, so an order-2 read of the same model
   compacts to a different node numbering than the order-1 read. The
   second-order and round-trip tests therefore compare canonicalized
   meshes (sorted points, per-group cell-centroid and facet-midpoint
   multisets), not raw arrays.
3. **Node compaction moved into `_finish`** (the plan had it as a gmsh
   step): meshio second-order meshes orphan midpoints too, and an orphan
   node would be a zero residual row *and* a zero Jacobi diagonal
   downstream. One implementation, both adapters, plus a loud error when
   a tagged entity references a dropped node.
4. **The SaveAll footgun is tested on the file path where it bites**: an
   untagged region warns on the live read, and after `gmsh.write` the
   round-trip visibly loses those cells while the hole's rim trips the
   untagged-boundary-facet warning.
5. **Suite runtime: ~163 s, against the plan's ~160 s budget** (002 was
   ~122 s). The additions are meshing seconds and two 8k-cell solves.
   Nothing was trimmed; pytest-xdist or JAX's persistent compilation
   cache remain the recorded levers if the loop needs to be faster.
6. **Probes stores derived static tables** beyond SKETCH's three fields
   (basis at the located points, owner vertex/dof rows), as planned —
   `values`/`grads` are one einsum each and need no in-trace basis
   evaluation. `values` takes and ignores `coords` (Lagrange values at
   fixed reference coordinates are geometry-free; the argument stays for
   API uniformity and the isoparametric seam).
7. **`ty` needed one fix, not a config change**: the EXAMPLE test's
   module cache holds a MeshData and per-element closures, so its
   annotation is `dict[str, Any]`. The gmsh/meshio function-local
   imports resolved fine (both are installed in the dev env).
8. The plan-001 public-surface test (`__all__` == what test_endtoend
   imports) grew by exactly the four new names, and `test_example.py`
   picked up the `test_wire.py` ruff ignore pattern (`E741`/`N8xx` — I,
   A, and B_mag are EXAMPLE.py's one true names).

## Not done (and where it goes)

Exactly the plan's exclusions: `Spatial`/`FieldData` lowering, periodic
and `fix_constant` constraints (the ingested PeriodicPairs wait),
`on_fail="nan"`, Saddle/MINRES, `interface()` (interior tagged lines
refuse loudly, naming it), flux-term coverage, frozen-measure tests, the
two-level P1-in-P2 preconditioner, `project`/`norm`,
`edge_vertex_incidence`, in-trace point location, `rebuild`/probe
relocation, VTK export, and SKETCH sections [10]–[11].

## Numbers

- ~2,100 lines of source (+450), ~2,300 of tests (+600), 175 tests,
  ~163 s suite runtime (CPU, compile-dominated).
