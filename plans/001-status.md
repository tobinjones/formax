# Plan 001 — status report

**Outcome: complete.** Implemented 2026-07-14, committed as `6a546df` on
`dev`. All acceptance criteria met: 73 tests green, `ruff check` and
`ruff format` clean, `ty check` clean, public API is exactly what the
end-to-end test imports, `import formax` mutates nothing and pulls in no
adapters.

## What landed

The eight modules as planned, one-to-one with SKETCH.py sections:

| Module | Contents | Notes vs plan |
|---|---|---|
| `statics.py` | StaticArray | hash(bytes) instead of sha1 — simpler, same property |
| `elements.py` | P0/P1 tables, Gauss rules deg 1–4 | degree 3 served by the 6-point degree-4 rule (no negative-weight rule kept); facet table slots deferred entirely rather than stubbed |
| `mesh.py` | MeshData, Groups, unit_square | boundary facets found generically by edge-use counting, then classified by side |
| `space.py` | FunctionSpace, build_space | CCW check included (loud error); P2 dofmap raises |
| `constraints.py` | Constraints.build, prolong, restrict | scalar + callable Dirichlet; tuples (vec > 1) raise NotImplementedError |
| `form.py` | Measure/dx, Q, markers, Terms, Problem | added `field_space`/`field_cons` narrowing helpers (typing + loud global-field refusal) |
| `assemble.py` | geometry, lowering, chunking, residuals, scalars | straight transcription of the sketch's implemented parts |
| `solver.py` | Newton + CG solve | named `solver.py`, not `solve.py`, so `formax.solve` (the function) doesn't shadow a submodule |

Dependencies added: jax, equinox, lineax, optimistix, jaxtyping, numpy.
Nothing else.

## The invariant tests (what later plans must keep green)

- **Grad-consistency** (`test_grad_consistency_on_a_perturbed_mesh`):
  `grad(assemble_scalar ∘ prolong) == residual` on a randomly perturbed
  mesh — exact to 1e-13 (and bitwise 0.0 on the structured smoke case).
- **Determinism**: chunked assembly == plain vmap **bitwise**, including
  the padding path (72 cells, batch 7); repeated residuals and repeated
  solves bitwise-identical; sorted scatter == naive accumulation exactly.
- **One-step Newton** (`test_newton_converges_in_one_step_on_affine_residuals`):
  the solve equals a single hand-computed dense Newton step from zero,
  and `max_steps=2` suffices (see findings for why 2, not 1).
- **MMS**: nodal error shrinks 4× per mesh halving (8→16).
- **Gradients through the solve**: AD vs central finite differences w.r.t.
  a material constant (rel err ~2e-10), PerRegion values, and `coords`
  (directional derivative, ~1e-10 absolute agreement).
- **Reaction balance**: Σ residual_full rows at the solution equals the
  discrete −∫f computed by a *field-free* Term through assemble_scalar —
  this also exercises the `fields=()` path the barrier will use.

## Findings and deviations

1. **Optimistix Newton takes a mandatory confirming step.** Its
   termination never fires before step 2 (there's a TODO in their source
   about the affine case), and its kappa-based termination divides 0/0
   when started at the exact solution — the default Cauchy termination
   handles both, so we use it. Consequence: the design doc's "converges
   in one step" is tested as *the step-1 iterate is the solution* plus
   *max_steps=2 succeeds*, not as `num_steps == 1`.

2. **SPD declaration is cleaner than expected.** No wrapper solver needed:
   `optx.root_find(tags=frozenset({lx.positive_semidefinite_tag}))`
   threads the tag into both the Newton Jacobian operator and
   `ImplicitAdjoint`, so `Problem(structure="spd")` maps directly onto a
   lineax operator tag. Matrix-free CG forward and adjoint, as designed.

3. **jaxtyping vs ruff.** Shape strings trip F722/F821; per its FAQ these
   are ignored, scoped to `src/formax/**` only (ty still catches real
   undefined names). Tests get a scoped `ARG` ignore because the closed
   kernel convention fixes signatures.

4. **numpy 2 removed 2-D `cross`** — signed areas computed by hand in the
   CCW check.

5. **ty's `callable()` narrowing** can't prove a `float | Callable` union
   safe to call; narrowing on `isinstance(spec, float | int)` first
   satisfies it. Also, `Problem.__init__` takes `Mapping` (dict is
   invariant in its value type) and stores dicts.

6. **Chunked == vmap held bitwise on CPU** with no tolerance needed. If a
   GPU backend ever breaks this, the test is the tripwire — loosen it
   consciously, not silently.

## Not done (and where it goes)

Exactly the plan's exclusions, no scope creep: surface assembly (`ds`,
facet tables, `facet_geometry`), P2, Jacobi preconditioner — **front of
plan 002**, which together unlock EXAMPLE.py's wire problem as the next
acceptance test. Then gmsh ingestion, `Spatial`/`FieldData` lowering,
periodic constraints, `on_fail="nan"`, probes, Saddle routing, frozen
measures (the `stop_gradient` hook is already in `_cell_kernel_inputs`,
untested), and the shape stack.

## Numbers

- ~1,100 lines of source, ~900 of tests, 73 tests, ~33 s suite runtime
  (CPU, includes JIT compiles).
- Poisson sanity: 4×4 mesh center value 0.0703125 vs exact ≈ 0.07367 —
  consistent with P1 at h = 1/4.
