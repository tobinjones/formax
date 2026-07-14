# Plan 002 — status report

**Outcome: complete.** Implemented 2026-07-14 on `dev`. All acceptance
criteria met except the suite-runtime estimate (deviation 5 below):
141 tests green (was 73), `ruff check`, `ruff format --check`, and
`ty check` clean, every plan-001 invariant test passing unmodified, and
the wire problem — EXAMPLE.py's physics minus gmsh and probes — solving,
checking against the analytics, and differentiating through the
Jacobi-preconditioned solve.

## What landed

No new modules, as planned:

| Module | Change |
|---|---|
| `elements.py` | 1D Gauss rules (deg 1/3/5); P2 tables (edge dof 3+k on facet k, pinned by a Kronecker-delta test); facet tables on ReferenceElement for P0/P1/P2, full n_b columns |
| `mesh.py` | `disk(regions, n_theta, n_rings)` — polar disk, center = vertex 0, exact ring region boundaries, `"outer"` facet group |
| `space.py` | P2 dofmap (the `onp.unique(..., return_inverse=True)` inverse reshapes straight into edge-dof columns — no searchsorted needed); P2 `dof_coords`; `facet_dofs` helper |
| `constraints.py` | `facet_dofs` replaces the P1-only vertex logic; P2 curves fix vertex + edge dofs; `dirichlet` takes `Mapping` (ty invariance, the plan-001 lesson applied again) |
| `form.py` | `FacetMeasure`, `ds()`, `Term.measure` widened, `_plan` gathers scatter rows by `facet_cell` |
| `assemble.py` | `facet_geometry`, `_facet_kernel_inputs`; refactored so `_gather` / `_local_rows_fn` / `_scatter_rows` are shared by the residual, the scalar assembler, and `_jacobi_diag` (one prologue, three consumers); volume path bitwise-unchanged (chunked/vmap tests still exact) |
| `solver.py` | default spd route = CG + Jacobi via a `_Preconditioned` wrapper solver; `jacobi_preconditioner` public; explicit `linear_solver=` bypasses untouched |
| `__init__.py` | grew by exactly `P2`, `ds`, `disk` |

## The wire numbers (n_theta=32, 4 wire + 12 air rings)

- A(0): P1 −1.10%, P2 −0.66% vs analytic — the P2 floor is the inscribed-
  polygon geometry error (~0.64%), exactly as budgeted in the plan.
- Reaction balance: `residual_full` rows at the rim sum to minus the
  discrete wire current to 6.7e-16 (machine exact); the discrete current
  is 0.9936·I — the sinc(2π/32) polygon deficit, on the nose.
- Ampère surface functional: P1 +3.90% (plan predicted ~3.8% from the
  one-sided log-gradient), P2 +1.83%.
- `jax.grad` of A(0) w.r.t. J equals A(0)/J through the preconditioned
  solve to <1e-6 relative.
- Jacobi under 1e4 material contrast: 112 → 7 CG iterations (lineax-level
  test; optimistix hides stats).

## Findings and deviations

1. **The preconditioner wiring worked as designed, with one confirmation
   needed:** optimistix's Newton calls `lx.linear_solve(jac, fx, solver)`
   with NO options, so the `_Preconditioned` wrapper (injecting
   `options["preconditioner"]` into init/compute/transpose/conj) is the
   right seam; lineax's CG takes the preconditioner as an approximation
   of the *inverse*, applied `z = M r`, and requires it tagged positive
   (semi)definite. On the transpose path the wrapper re-injects the
   untransposed operator — fine for a diagonal, noted in the docstring.
2. **`vmap` broadcasts constant outputs**, so field-free surface kernels
   (`w = 1`, `w = q.n[0]`) need no special-casing in the scalar path.
3. **The P2 edge-dof lookup is free:** `onp.unique(edge_pairs, axis=0,
   return_inverse=True)`'s inverse is already in (cell, local-facet)
   order; `reshape(n_cells, 3)` is the whole dofmap column block.
4. **ty narrowing:** `Measure | FacetMeasure` unions want
   `isinstance(m, Measure)` branches rather than `locs is None` — same
   code, checkable types. The plan's `test_p2_beats_p1` on the center
   value alone would have been geometry-noise-limited; it is asserted
   alongside the robustly order-separated Ampère comparison.
5. **Suite runtime: ~122 s, over the plan's ~90 s estimate.** The cost is
   JIT compiles, spread evenly (slowest single test 8 s): 68 new tests,
   and the default solve now traces `_jacobi_diag` too. Nothing was
   trimmed to chase the estimate — the candidate savings were the
   invariant tests themselves. If the loop needs to be faster, the
   options are pytest-xdist or jax's persistent compilation cache, both
   deliberate dev-env changes for a later plan.

## Not done (and where it goes)

Exactly the plan's exclusions: gmsh/meshio ingestion and `Probes` (plan
003 — together they finish EXAMPLE.py verbatim), `Spatial`/`FieldData`
lowering, periodic and `fix_constant` constraints, `on_fail="nan"`,
Saddle/MINRES, `interface()`, flux-term coverage, frozen-measure tests,
the two-level P1-in-P2 preconditioner, `project`/`norm`,
`edge_vertex_incidence`, and SKETCH sections [10]–[11].

## Numbers

- ~1,700 lines of source (+600), ~1,700 of tests (+800), 141 tests,
  ~122 s suite runtime (CPU, compile-dominated).
