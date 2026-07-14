# Design Philosophy

*A differentiable finite element library for JAX. Working title: formax

**Mission.** Solve PDEs — 2D magnetostatics first — as pure JAX functions, so
that shape optimisation, inverse problems, and batched/ML workflows compose
with `grad`, `jit`, and `vmap` instead of fighting them.

This document states the principles. If a code change violates a principle,
either the change or this document must be amended — never silently both.

---

## 1. Scope and non-goals

**v1 scope.** 2D scalar/small-vector problems on triangle meshes; Lagrange
P0/P1/P2 (P0 for material maps and reference geometric data carried as
params); volume and exterior-boundary integrals; Dirichlet / Neumann / Robin /
(anti-)periodic conditions; gmsh ingestion with physical groups; boundary-fitted 
shape optimisation with fixed topology; matrix-free Newton–Krylov solves with 
pluggable solver backends; VTK-style export through the meshio adapter.

**Explicitly out of scope for v1.** Stiff plasticity-grade robustness; interior-facet
terms (`dS`, hence DG); CutFEM / level-set topology optimisation
(boundary-fitted morphing is a deliberate choice, trade-off stated); curved
(isoparametric) geometry; 3D; H(div)/H(curl) elements; MPI distribution.
Kernels are pointwise: nonlocal couplings (integral constraints beyond
circuit globals, BEM/radiation coupling, convolution terms) are outside the
expressiveness ceiling of the kernel model. Rotary machines with full-revolution
sliding-band or remesh-per-angle coupling.

Some of these out-of-scope items nonetheless deserve thought so that we're not locked
out of an upgrade path to address them in the future.

**The near future (v2)**
After getting v1 to a usable state, the next step will be to turn to 3D magnetostatics.
This requires very different performance/memory characteristics. It's worth keeping
this in mind during v1 so the upgrade path is not a total surprise. 


## 2. The two-phase rule

Everything is either **setup** (phase 1: impure, host-side, runs once — mesh
I/O, orientation repair, index-set construction, sparsity, tag resolution) or
**solve** (phase 2: pure, traced — everything that depends on coordinates,
parameters, or the solution). No object mutates after phase 1. No traced code
performs data-dependent indexing whose *shape* depends on values.
Value-dependent *indices* with static shapes (e.g. in-trace point location
through a phase-1 spatial hash, needed for particle tracing) are permitted;
value-dependent shapes are not.

Corollaries:
- Region/boundary/probe selection is **topological**: resolved once on the
  reference configuration, never re-evaluated as the shape moves.
- Remeshing, retagging, or growing a partition is a phase-1 event: it breaks
  the differentiation chain and recompiles.

## 3. Topology is static, coordinates are dynamic

The **solution is a dict of named fields** (`{"A": ..., "V": ...}`; pytree,
sorted-by-key ordering, deterministic); single-field is the degenerate
one-entry dict, and space-less entries are reserved for circuit globals.
Connectivity, dofmaps, facet incidence, and tags live in fully static
(hashable, leafless) objects; `coords` is **the** dynamic geometry object,
passed as an explicit argument to every phase-2 function and never embedded
in library objects. Consequences, which are the point: `grad` w.r.t.
coordinates and `vmap` over batches of deformed geometries work by
construction and unambiguously (exactly one geometry leaf exists per call);
changing topology changes the trace.

**The static-baking caveat (pre-decided escape hatch).** Leafless-by-design
is the architecture FEAX shipped and then had to retrofit away from at
scale: mesh-sized arrays baked as compile-time constants triggered XLA
constant-folding blowups, long compiles, and per-shape cache bloat. Baking
is therefore **two-tier**: pure-topology arrays (cells, dofmap, edges,
facet incidence) stay baked; **large derived index arrays** — the sorted
scatter permutations (§7), any future CSR slot maps, and the 3D
edge-sign/Piola bookkeeping — are the named candidates to move to traced
but never-differentiated leaves. The tripwire is the compile-time budget on
a synthetic many-region mesh in CI; the move is written down now so it is
an ordinary change, not a v2 emergency.

The set of unknowns is written down exactly once — the `fields` dict passed
to `Problem`. `Problem` construction is the only place fields and measures
meet: it tabulates per-field reference tables (cached per element/degree),
asserts shared topology, and validates that every field has physics.
Measures themselves are field-agnostic and cannot go stale.

## 4. Geometry is a pure function of coordinates

Jacobians, quadrature weights (JxW), physical shape gradients, facet normals
and lengths, and higher-order dof positions are computed **inside the trace**
from `coords`. Nothing geometric is cached as state. Shape differentiability
is therefore a corollary of the architecture, not a feature.

**Frozen regions.** `frozen=True` on a measure applies `stop_gradient` to
that measure's gathered coordinates: geometry *values* always track the live
mesh (a frozen region that moves still integrates correctly); only its
contribution to shape gradients — and the corresponding AD tape memory — is
dropped. Memoised geometry values are not offered, because coords0 grants two
different licences: **a preconditioner may use stale values (only convergence
depends on them); geometry may not (the answer does).** The saving is
per-measure by construction — each measure is its own trace region. Per-cell
freezing inside one batched vmap would be mask-then-discard: invisible
cotangent sparsity, no saving. If a batched shape sweep ever hits a memory
wall on a *provably static* region, the recorded successor is hoisting that
region's geometry to an explicit `constants` argument (`in_axes=None`, never
differentiated). Ordering is pre-decided: remat inside fixed-shape chunked
assembly (§7) lands **first** — it bounds the same coords-cotangent tape
unconditionally, everywhere — and the successor stays a recorded sentence
until a measured memory wall names it.

## 5. One way to say the physics

A weak form is a tuple of integral Terms built by exactly two constructors —
`energy(w, dμ)` and `flux(k, dμ)` — over volume or facet measures:
**{energy, flux} × {volume, surface}** and nothing else.

The **kernel calling convention is closed**, with one arity rule for volume
and surface alike:

    (u_1, Du_1, ..., u_k, Du_k, q, params)

- `flux`:   returns `((f_1, F_1), ..., (f_k, F_k))` meaning `Σᵢ ∫ fᵢ·vᵢ + Fᵢ:Dvᵢ dμ`
- `energy`: returns the pointwise density `w`, lowered by one canonical AD
  rule `(fᵢ, Fᵢ) = (∂w/∂uᵢ, ∂w/∂Duᵢ)` per declared slot — surface energies
  (Robin `½αu²`, Nitsche) included verbatim.

`q` is the pointwise geometric context. **Policy: pointwise geometric state
lives on `q`** (`q.x` always; `q.n` on facets; `q.detJ` on volumes; `h` and
detJ-ratios may be added — additively, never changing any kernel's arity);
**quadrature weights and basis functions never do** — scaling by the measure
and pairing with test functions is assembly's job, not physics'. `fields=()`
is legal: a purely geometric integrand `(q, params)`; the inversion barrier
is an ordinary library energy density under this rule, reading its reference
volume `detJ₀` as an ordinary P0 `FieldData` param.

Terms **declare the named fields they touch** (`fields=("A", "V")`, static);
kernels receive `(uᵢ, Duᵢ)` slots in declared order — coupling sparsity and
the block Jacobian are automatic. `energy` is the **recommended default** for
self-adjoint problems: symmetry by construction and the grad-consistency
invariant (§10). Multi-field energy forms include *saddle points* (symmetric,
indefinite): declare them (§9). Complex dtypes are supported through `flux`
kernels only — differentiating a complex-valued energy density carries
holomorphy fine print we refuse to ship. The test function is never
materialised; Jacobians are never hand-written; there is no third kernel
style and no style introspection. Missing physics is a loud error, never a
silent zero — a field touched by no term is rejected at `Problem`
construction. Quadrature degree is a property of the **Measure**, not the
element. The **geometry basis is distinct from the field basis** (separate
tables on `ReferenceElement`): sub-parametric P1 now. The isoparametric seam
is wider than that one slot: it comprises the geometry tables,
`cell_geometry`, `facet_geometry` (straight-edge normals), and `dof_coords`
(straight-edge midpoints) — recorded so a future implementer upgrades all
four, not one.

## 6. Parameters are arguments

There is no `set_params`, no internal state, no protocol sniffing. `params`
is a pytree argument threaded explicitly to every kernel. Exactly three
parameter kinds exist, all **explicit marker types**: a constant leaf
(`PerRegion` for per-region constants resolved by measure name — a pytree
whose values are leaves, so inverse material identification comes for free;
zeros are stated, never assumed); `Spatial(fn)`, a spatial callable evaluated
at quadrature points (the assembler never tests leaves for callability); and
`FieldData(dofs, space)`, known dof data lowered to a **(value, gradient)
pair** at quadrature points before the kernel runs — values are pure
reference-space interpolation, only gradients touch `coords`. The space is
required, may differ from the unknowns' spaces, and must share topology
(in-trace point location would violate §2). `FieldData` is also the mechanism
for previous-timestep fields, quadrature-point state, and reference
geometric data (`detJ₀`).

**The split-source corollary.** Zero-enumeration is a symptom of kernel
style, not of the marker: a kernel that reads a source over every region
forces a value for every region. The idiomatic fix is the Term model itself
— give the source its own term over its own measure
(`energy(w_source, dx_coil, fields=("A",))`), and the source parameter
needs exactly one region, or is a plain constant scoped by the measure
restriction. The missing-region error names this pattern. There is
deliberately no `default=`: a freshly added region silently inheriting zero
ν or J is precisely the silent-physics bug class §10 exists to kill.

## 7. Everything is a static index set + a pure function

Measures (tagged cell subsets), facet measures (facet incidence — one type;
exterior `ds()` and one-sided internal `interface()` differ only in which
facets the phase-1 builder selects), Dirichlet sets, periodic pairings,
frozen/active partitions, probe locations, and the signed edge–vertex
incidence `G` (the discrete gradient — consumed by tree-cotree gauging,
divergence projection, and auxiliary-space preconditioner components) are all
the same shape of thing: a phase-1 static index structure consumed by phase-2
pure functions. Gmsh physical groups are the canonical *producer* of these
index sets; the gmsh adapter is exactly that and nothing more (no gmsh import
in the core). This uniformity is what keeps future extensions (interior
facets, H(curl) edge elements, isoparametric geometry as an alternative
geometry function) additive rather than surgical.

Two assembly commitments live here because they are phase-1 index products.
**Deterministic scatter:** every `segment_sum` target vector — per-term
residual rows, `restrict`, the Jacobi diagonal — is argsorted in phase 1
into a `(perm, sorted_ids)` product per consumer, so the hot path is
`segment_sum(v[perm], sorted_ids, indices_are_sorted=True)`:
bitwise-deterministic on GPU, no atomics, no runtime sort. The per-kernel
adjoint dot-product CI tests assume a bitwise-stable forward; this is what
makes their tolerances hard rather than soft. (Adopted from FEAX's
assembler, where it is a solved problem; it costs nothing under this
section's discipline.) **Chunked assembly is fixed-shape:** the leading
axis is padded to a multiple of `batch_size` so exactly one batch shape is
compiled and peak memory is mesh-size-independent, with `jax.checkpoint` on
the batch body — that remat is precisely where the coords-cotangent tape is
bounded for shape optimisation, saved everywhere and unconditionally. The
sorted scatter perms are also first on the §3 escape-hatch list: they are
the arrays that leave the static pytree if the compile budget demands it.

## 8. Assembly of non-residuals is first-class

Functionals (energy, flux linkage, force via the envelope theorem — at the
solution `∂Π/∂u = 0`, so `F = −∂Π/∂coords` with Π the total potential,
`Π = −coenergy` at constant current), point probes, L2 projection, and error
norms go through the **same** differentiable assembly machinery as residuals
— same geometry functions, same chunking, same partitions; the per-cell
prologue is one function with two consumers. Objectives are compositions of
library verbs, not hand-written array code. The unrestricted residual
(`residual_full`) is public: its fixed-dof rows are the Dirichlet reactions —
total flux/current/force through constrained boundaries.

## 9. Solvers: a pure operator, pluggable backends, one adjoint

**The differentiable contract is smaller than "everything is pure."** What
differentiability requires is that the *operator* (the residual and its JVPs)
is a pure matrix-free function, and that `solve` differentiates by the
implicit function theorem — one adjoint solve, agnostic to how any solve is
performed. Accordingly: the operator is pure; the Krylov loop and
preconditioner are **pluggable backends** that may be impure, provided they
satisfy the backend contract — solve to a stated tolerance, a transpose
solve (free for symmetric structures), shared failure semantics (§11), a
declared transform-capability row (§10), setup/factorisation state in an
explicitly named third lifetime (host-side cache in the backend object,
invisible to the trace, explicit refresh policy), whole-solve granularity,
no mutation, declared determinism. **Adjoint machinery lives once, above the
backends; backends are gradient-oblivious.** The bundled Lineax CG/MINRES
path is one backend among others — distinguished only by carrying the full
transform row (native `vmap`).

**The design-loop idiom is a choice, made now.** Batched design evaluation
is central to the mission, and the transform-capability row makes `vmap` a
*per-backend property*, never an API guarantee: a `pure_callback` backend
(3D curl-curl behind external AMS) degrades `vmap` to a sequential host
loop. Nothing in coords-as-argument prefers `vmap`, so the canonical
batched sweep is stated **both** ways and both are shipped as documented
examples: `jax.vmap(objective)(thetas)` where the chosen backend's
transform row permits, and a jitted `lax.map`/`scan` over candidates
otherwise — which survives every backend, 2D and 3D alike.
`on_fail="nan"` member rejection is CI-tested under both idioms. The 2D
API and its documentation must never harden around the idiom that dies
in 3D.

**Structure is a declaration.** Symmetry is structural (inspectable from
all-energy terms); *convexity is a property of the formulation the user
chose* — not inspectable from a jitted kernel, and known to the user for
free. `Problem(structure=...)`: `"spd"` (inferred default for all-energy
problems) routes to CG + the default Jacobi preconditioner;
`Saddle(primal=..., dual=...)` routes to MINRES + block preconditioning and
*is* the block interface (the dict solution preserves exactly the field
partition the blocks need); non-energy problems carry no guarantee and
require an explicit solver, loudly. `linear_solver=` always overrides. A
wrong declaration costs a failed solve and a pointed error via the post-solve
residual check — never a silent wrong answer. Inf-sup stability is the user's
element-pair choice; the guardrail is an MMS test per shipped formulation.

`solve` is always Newton (Optimistix root-find, implicit differentiation over
dict pytrees natively): on an affine residual Newton converges in one step at
the identical cost of a dedicated linear path, so no linear flag exists. The
Jacobi/diagonal preconditioner (per-cell Hessian diagonals, periodic
cross-terms ignored and stated, assembled in `stop_gradient` — the stale-
values licence of §4) is the default, not an option. Roadmap: matrix-free
two-level P1-in-P2 preconditioner; promotion governed by the CI iteration
budget.

**Ecosystem citizenship.** Core dependencies: Equinox (modules/pytrees),
Lineax (linear solves), Optimistix (root-finding + implicit differentiation),
jaxtyping (shapes as documentation and runtime checks). We do not write our
own Newton. No import-time side effects, no global config mutation.


## 10. Errors are loud and early

**One failure-semantics dial**, `OnFail = "error" | "nan"`, shared by
inverted-element checks (per measure), Newton convergence (per solve), and
solver backends. `"error"` is the default everywhere. `"nan"` exists because
a hard error from one transiently-inverted or non-converged candidate would
poison a whole vmapped design batch or pre-empt line-search backtracking;
NaN rejects that step/member alone, and composes with the barrier term the
same way. Detection never substitutes for non-existence: where a bug class
can be made unrepresentable (frozen geometry, §4), it is.

Unknown tags → error listing available names. Boundary facets covered by no
group → warning (opt-in `strict=True` → error). Conflicting Dirichlet values
at shared nodes → error; equal values merge. A field with no physics → error
at `Problem` construction. A non-energy problem with no chosen solver →
error at `solve`, naming the fix. Names, not positions: fields, groups, and
measures are dict-keyed by name. Kernel, BC, and integrand callables in
static fields must be **identity-stable for the program lifetime** (a
closure built once in phase 1 is fine; a lambda re-created per call
retriggers compilation).

## 11. The shape stack is a subsystem, not a utility

Everything downstream of "differentiate through coords" — the pipeline
θ → boundary displacement → extension → `coords` — is where shape
optimisation succeeds or fails, and it carries contracts of its own. It is
also the part of this library no neighbouring library supplies, which makes
it the part that must be designed hardest, not least.

**Regularization lives in the map, not on the gradient.** θ is
low-dimensional over a smooth control basis (normal offsets on the design
boundary through, e.g., a clamped B-spline in boundary arc-length):
boundary-velocity smoothness is a *property of the parametrization*, never
a filter applied to gradients afterwards. That is the deliberate answer to
"who owns design regularization" — the library does, inside the θ → coords
maps it ships. Raw per-node coordinate gradients remain available (`coords`
is just an argument) but are flagged, not blessed: unfiltered node
gradients produce jagged boundaries, and that route owns its own smoothing.

**The extension operator is a contract with a stated failure mode.**
`extend_harmonic` — volume displacement from boundary displacement by
scalar Laplace solves through the library's own `solve` (matrix-free,
in-trace, implicit differentiation for free) — is the v1 default:
displacement prescribed on the moving group, zero on the fixed group,
natural elsewhere. Its known limit is stated, not discovered: harmonic
extension controls no cell quality and tangles under moderate-to-large
boundary displacement. The recorded successor is pseudo-elastic extension
with detJ-based stiffening (soft far field, stiff near the moving wall) —
an ordinary energy Term through the same solve machinery, promoted when the
validation ladder below shows harmonic quality collapse, not before.

**Step control is not a mechanism.** The inversion-barrier Term plus
`on_fail="nan"` line-search rejection *is* the step control; no separate
trust region is designed. Mesh quality is measurable in-trace
(`mesh_quality`: min detJ/detJ₀ and a worst-angle proxy, assembled through
the ordinary scalar machinery) — it is the remesh trigger below and the CI
metric for the extension-operator ladder.

**Remesh has a designed loop, not a policy footnote.** Remesh remains a
phase-1 event (§2) — the recompile is paid — but nothing else is lost,
because the loop is structured so state never lives in the mesh: θ
parametrizes the *design*, not the mesh, so optimizer state (moments,
Hessian approximations) survives in θ-space; groups re-resolve **by tag**
on the new mesh (topological selection is what makes this well-defined);
probes relocate by **physical coordinates** against the new reference
configuration; a `rebuild` helper re-runs phase 1 from a mesher callback.
Small-angle rotor sweeps never hit this branch; pole and slot shaping will.

**Validation.** MMS per shipped formulation (§9) is necessary, not
sufficient: the end-to-end credibility benchmark for this stack is
**TEAM 25** (die-press shape optimisation) — a canonical magnetostatics
*shape* problem that exercises parametrization, extension, barrier, and
gradient flow together.

---

## Appendix 1. Decision log

**These questions have been considered, and decisions penciled in.**
All are subject to change if they turn out to be problematic!

- Kernel convention `(u_1, Du_1, ..., u_k, Du_k, q, params)`, closed; one
  arity rule for volume and surface; pointwise geometric state on `q`,
  weights/bases never; `fields=()` legal.
- Operator pure and matrix-free; Krylov loop and preconditioner are
  pluggable backends under the §9 contract; adjoints once, above backends;
  Lineax path is the reference oracle; regimes assigned by benchmark ladder.
- `structure` declared on `Problem`: `"spd"` (all-energy default) |
  `Saddle(primal, dual)` | none (explicit solver required). One `Problem`
  class; structure is data, not a class hierarchy.
- Solve is always Newton; no linear flag (affine residuals converge in one
  step at identical cost).
- Frozen geometry = `stop_gradient` on a measure's gathered coordinates;
  values always live; no memoised geometry (stale-values licence belongs to
  preconditioners only); per-measure granularity; `constants`-argument hoist
  recorded as the budget-triggered successor for provably static regions in
  batched sweeps.
- Complex dtype: `flux` kernels only; `energy` densities are real.
- Three parameter kinds, three explicit marker types (`PerRegion`,
  `Spatial`, `FieldData` with required space); no leaf sniffing.
- Coordinates are never embedded in objects: `FunctionSpace`/`Problem` are
  fully static (hashable, leafless); `coords` is a single explicit argument
  to every phase-2 function. One geometry leaf, one place, by construction.
- The fields dict is written once, at `Problem`; measures are field-agnostic;
  per-field tables tabulated at `Problem` construction (cached per element/
  degree); `Problem` validates field coverage loudly.
- A weak form is a tuple of `Term(integrand, measure)` — kernels bound to
  measures at declaration, no name-matched parallel registries. Functionals
  are the same `Term` type assembled as scalars. `Measure.name` is what
  `PerRegion` resolves against.
- Constraints are ONE affine prolongation `u = P u_free + g(coords, params)`
  in gather+sign form; `restrict = Pᵀ`; reduced Jacobian `PᵀJP` (SPD
  preserved). Covers Dirichlet, (anti-)periodic tying, constant-fixing.
  `residual_full` is public (Dirichlet reactions).
- Periodic vs **anti**-periodic sign is physics, not mesh data:
  `Constraints.build` takes `periodic={tag: ±1}`.
- Dirichlet value signature pinned for vec > 1: scalar = all components;
  tuple with `None` gaps = per-component; callable = `(x, params)`.
- `vec = 1` in v1; node-major (interleaved) dof layout pinned — it touches
  dofmap, constraints, and scatter indexing at once.
- One `FacetMeasure` type; `ds()` / `interface()` are phase-1 builders that
  differ in facet selection; the interface side-choice convention is fixed
  at the builder when built.
- One `OnFail` enum across detJ checks, Newton convergence, and backends.
- Inversion barrier is an ordinary field-free energy Term; `detJ₀` is a P0
  `FieldData` param (P0 in v1 scope).
- Jacobi preconditioner is the default: per-cell Hessian diagonals, periodic
  cross-terms ignored (stated), assembled in `stop_gradient`.
- Signed edge–vertex incidence `G` is a phase-1 static product (tree-cotree,
  divergence projection, auxiliary-space seam).
- Element ≠ Space; geometry basis ≠ field basis; fields are named pytree
  slots; restricted supports will be spec'd, not lazy-pinned.
- Per-measure chunked assembly is **fixed-shape**: pad the leading axis to
  a multiple of `batch_size` (one compiled batch shape; peak memory
  mesh-size-independent), `jax.checkpoint` on the batch body. Lands before
  any frozen-region successor — it bounds the same coords-cotangent tape
  unconditionally.
- Gmsh live-API ingestion primary; `from_meshio` secondary and v1 scope;
  gmsh footguns are product surface the documentation owns.
- Solver rule: all-energy and declared convex → CG; declared saddle →
  MINRES + block preconditioning over the declared partition; otherwise
  choose.
- Extension operator: matrix-free in-trace solve (implicit diff) is the default
- No `u0` sugar: initial guesses are the dict, always.
- Deterministic scatter everywhere `segment_sum` appears (per-term residual
  rows, `restrict`, the Jacobi diagonal): phase-1 `(perm, sorted_ids)`
  products; hot path runs `indices_are_sorted=True` — no atomics, no
  runtime sort. Required for bitwise-stable adjoint dot-product CI.
  (FEAX's assembler, adopted.)
- Static baking is two-tier (the FEAX `TracedStructure` lesson):
  pure-topology arrays stay baked; large *derived* index arrays — scatter
  perms first, any future CSR maps, 3D edge-sign/Piola tables — are the
  pre-decided candidates to become traced, never-differentiated leaves.
  Tripwire: compile-time budget on a synthetic many-region mesh in CI.
- Design-loop idiom decided before the 2D API hardens: the canonical
  batched sweep is stated both as `vmap(objective)` (backend transform row
  permitting) and as a jitted `lax.map`/`scan` over candidates (survives
  every backend, 3D included); both documented, both CI-tested including
  `on_fail="nan"` member rejection.
- The shape stack is a subsystem (§11): regularization lives in the
  θ → coords map (smooth low-dimensional control basis); raw per-node
  gradients available but flagged; `extend_harmonic` v1 with pseudo-elastic
  detJ-stiffened extension as the recorded successor; barrier + NaN
  line-search *is* step control; `mesh_quality` is the remesh trigger.
- Remesh outer loop: optimizer state lives in θ-space and survives the
  recompile; groups re-resolve by tag; probes relocate by physical
  coordinates; `rebuild` re-runs phase 1 from a mesher callback.
- Sources split into their own terms over their own measures is the
  idiomatic `PerRegion` pattern; `PerRegion` still has no `default=` — the
  missing-region error names the pattern instead.
- Surface assembly is v1 critical path, built alongside the volume path
  (Robin/Neumann are v1 scope; the virtual-work force CI cross-check is a
  Maxwell-stress *surface* integral).
- Validation ladder: MMS per formulation **plus TEAM 25 end-to-end** for
  the shape stack. The H(curl) shape-gradient claim is structural until a
  numerical spike (runnable in an existing 3D code) validates it —
  scheduled before any v2 architecture commitment.

## Appendix 2. Deferred decisions and vague thoughts

- Matrix-free two-level P1-in-P2 preconditioner (restriction is pure static topology; the coarse level needs
its own smoother/solve)
- a fused per-cell-material assembly path for many-region meshes (one term over a region union, `PerRegion` lowered to a
per-cell gather) if the compile-time budget demands it.
- cross-field constraint ties (representable as a joint prolongation over concatenated fields; no
consumer yet).
- The differentiation contract of non-variational global rows that read `assemble_scalar` outputs (designed when circuit coupling is built).
- Tree-cotree vs external AMS routing in 3D.

## Appendix 3: Future formulations

These five formulations should be checked against the architecture; we prefer to 
keep these structurally possible.

**3D magnetostatics, H(curl).** Edge dofs reuse the sorted-edge enumeration;
per-cell edge signs are one more phase-1 static product entering as
multiplications on gather and scatter; Piola transforms live inside the
geometry function, so shape differentiability carries to 3D *structurally*
untouched — a structural claim, not yet a numerical one: gradients pushed
through a gauged, badly-conditioned curl-curl solve may be noisy even when
architecturally free, so a numerical spike (runnable in any existing 3D
code) is scheduled before v2 commits (App. 1); the
geometry ≠ field basis split lets geometry stay P1-on-vertices while the
field lives on edges. Kernels become `(A, curl A)` under the `(u, Du)`
contract. Honest cost — solver, not structure: ungauged curl-curl is
singular; tree-cotree gauging (a spanning tree over `G`, i.e. just another
prolongation) is in-architecture but badly conditioned; production-grade
means external auxiliary-space AMG through the backend contract, with `vmap`
degrading to a sequential host loop — a documented regime boundary.

**Time-harmonic eddy currents.** Near-free in 2D: `jωσA` is an f-slot entry
in an existing flux kernel — no new protocol, and flux-only is exactly the
complex-dtype policy. The system is complex-symmetric, not Hermitian — CG
excluded by the structure rule. Time-domain needs nothing new (`lax.scan` +
`FieldData` for the previous step). 3D eddy currents compound H(curl) with
multi-field (A–V), the largest anticipated-but-undesigned item.

**Homogenized multi-turn conductor.** The solution generalises to (named
fields, circuit globals); flux linkage *is* `assemble_scalar` over the coil
measure; the bordered field–circuit Jacobian falls out of JVPs of the
composed residual with no block bookkeeping. Current-driven coupling is
variational; voltage-driven is indefinite → declared structure, GMRES/MINRES.

**Reduced/total scalar potential.** Consumes the `interface()` builder and
interface-dof doubling tied through the affine prolongation with offsets
`g(x, params)` (the jump depends on Biot–Savart line integrals of the source
field — the reason the offset takes params). `Spatial` source fields are
differentiable w.r.t. coil geometry for free. The high-μ cancellation thorn
is physics, not architecture; 

**Differentiable particle tracing.** Diffrax supplies the ODE solve and
adjoints; point location is in-trace via a phase-1 spatial hash with
fixed-size candidate lists — value-dependent indices with static shapes,
permitted by §2. Two requirements: project B into a continuous space before
tracing (curl of P2 is cell-discontinuous; raw B degrades integrator order
and makes trajectory gradients noisy), and give the hash a safety margin
exceeding max mesh displacement (usually moot — particles fly through the
frozen air gap).

Across all five, the two genuinely hard items are curl-curl preconditioning
and multi-field space design 
