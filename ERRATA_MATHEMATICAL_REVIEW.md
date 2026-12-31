# Mathematical Errata to the `ceec822` Review Package

Scope: independent verification of four external findings, against
`src/dimensional_typography/evaluate.py` and `dual.py` at HEAD
`ceec82253d56967f0c6df81366c6df1b56de2dd0`. No code was changed, no
experiment was run, and no historical score was rewritten. The
original bundle `dimensional_typography_review_ceec822.zip` is
preserved untouched; this file is a separate correction layer.
Corrected statements refer to `MATHEMATICS.md` (§3.2, §5),
`EVALUATION_AUDIT.md` (§1), and `GENERALIZABILITY.md` (§2, §4) inside
that bundle.

Taxonomy used below: **IMPOSSIBLE** (proved, assumptions stated);
**POSSIBLE-BUT-DIFFICULT** (definable, no impossibility proof, search
expensive); **UNIMPLEMENTED** (definable, simply not built);
**UNKNOWN** (no evidence either way); **DEGENERATE/TRIVIAL**
(construction exists but collapses to a known/trivial object).

## 1. The Minkowski-sum corollary is conditional, not universal

**What is correct.** For linear `L : R⁴ → R³` with marginals
`L_A, L_B`, `L(A × B) = L_A(A) + L_B(B)`, and orthographic projection
commutes with Minkowski sums. This part of `MATHEMATICS.md` §3.2 is
sound.

**What was overclaimed.** The corollary "silhouette along `d_A`
equals A ⇒ `L_B(B)` lies in a line parallel to `d_A`; two such
independent directions ⇒ planar image" is valid only under
additional assumptions that were not stated:

1. **Marginal-alone equality.** `π_{d_A} ∘ L_A` alone (not the sum)
   equals the target glyph A, up to translation and a *fixed* scale
   and dihedral symmetry. If only the sum `π(L_A(A)) + π(L_B(B))`
   equals A, the conclusion does not follow.
2. **Fixed scale.** If a free scale is allowed, a shrunken copy of
   A plus a nontrivial summand can fill A (e.g. a smaller square
   plus a segment).
3. **Spanning glyphs.** To infer `L_B(R²) ⊆ span{d_A}` from
   "`π_{d_A} ∘ L_B` is constant on B", B must span R² (true for
   filled glyphs, false for degenerate inputs).
4. **Exact continuous set equality**, not rasterized IoU. The
   implemented metric compares triangle-filled pixel silhouettes
   under 8 dihedral symmetries; no exact-equality hypothesis is
   ever tested.

**Counterexamples (no new experiments; pure construction).**

- *Nontrivial sum equals a glyph.* Take A, B unit segments and
  `L(x₁,x₂,y₁,y₂) = (x₁, y₂, 0)`. Then `L(A×B)` is the unit square
  in the `z=0` plane, and its silhouette along `z` is the square —
  a Minkowski sum of two nontrivial segments, not a degenerate
  point. A filled target can therefore be a nontrivial Minkowski
  sum.
- *Two exact silhouettes, non-planar image.* Take A = B = unit
  square `[0,1]²` and `L(x,y,u,v) = (x, y, u)` (rank 3). Along `z`,
  `π_z(L_A(A)) = A` and `π_z(L_B(B))` is a point, so the silhouette
  is exactly A. Along `x`, `π_x(L_A(A))` is a vertical segment and
  `π_x(L_B(B))` a horizontal segment; their sum is exactly B.
  Both silhouettes are exact, yet the image is the 3D cube
  `[0,1]³`, not a plane. The original corollary's antecedent
  ("each marginal collapses") fails for the second view, because
  only the *sum* was required to equal B.

**Corrected statement.** Under assumptions 1–4, exact marginal-alone
views along two linearly independent directions force `rank L ≤ 2`.
Without assumption 1 there is no universal impossibility: exact
silhouettes are possible whenever the target is a Minkowski sum of
the projected marginals. The review's looser claim that linear
embeddings "cannot fuse" is therefore **not proved**; what is
proved is the conditional theorem above. Partial recognizability
(IoU 0.3–0.5) was never ruled out by the theorem.

## 2. `dual_view_score`: `d` and `−d` are mirror-equivalent; the
angle is oriented, not an axis angle

**Basis check** (`evaluate.py`, `_orthonormal_basis`). For both `u`
and `−u` the reference vector `a` is identical (it depends only on
`|u₀|`), so `e₁(−u) = −e₁(u)` and `e₂(−u) = cross(−u, −e₁) = e₂(u)`.
Hence the projection along `−d` is the horizontal mirror of the
projection along `d`. Since `silhouette_similarity` maximizes over
all 8 dihedral variants (including `fliplr`), the two directions
give **the same similarity in the continuous model**.

**Rasterization caveat.** Bit-exact equality is *not* guaranteed:
`silhouette_grid` computes pixel indices with truncating
`.astype(int)`, and `floor((grid−1) − t)` differs from
`grid−1 − floor(t)` by one pixel whenever `t` is non-integer. So
`−d` produces the mirror image shifted by ≤1 pixel in `x`; scores
are equal up to that discretization, not provably identical.

**Angle correction.** `dual_view_score` reports
`angle_between_best_deg = arccos(d₁·d₂) ∈ [0°, 180°]` and accepts a
pair when `d₁·d₂ ≤ cos(min_angle)` (default 60°). This is an
*oriented* angle. For unoriented viewing axes the correct quantity
is `θ_axis = arccos(|d₁·d₂|) ∈ [0°, 90°]`, and axis separation of
at least 60° requires `|d₁·d₂| ≤ 0.5`. The current test admits
antipodal pairs (`d₁·d₂ ≈ −1`, axis angle ≈ 0°) as "separated".

**Implications for historical scores (do not rewrite).**

- `best_A` / `best_B` are independent maxima; antipodal duplicates
  cannot change them.
- `dual_pair` under the corrected `|dot|` constraint ranges over a
  strictly smaller feasible set, so it can only stay the same or
  decrease. All published `dual_pair` values are therefore
  upper bounds with respect to the axis-angle definition; they
  remain valid as records of the metric as implemented.
- The default dual's structural views have `d_A · d_B = cos φ`
  (≈ 0.087 at φ = 85°), so oriented and axis angles coincide
  (≈ 85°) and the headline 0.707 is not affected by this issue.
  Any recomputation must be labeled a new metric version, not a
  correction of the old numbers.

## 3. Dual-extrusion projection guarantee: clipping is by
first-coordinate extent only

**Ideal model.** Let `S = {p : f_A(π_A(p)) ≤ 0 ∧ f_B(π_B(p)) ≤ 0}`
with `π_A(p) = (x, y)` and
`π_B(p) = (sₓ·x + oₓ, s_y·(cos φ·y + sin φ·z) + o_y)`, and
`f ≤ 0` identifying the filled glyph. The review's phrase "A minus
the part clipped by B" is imprecise. For `sin φ ≠ 0`, fixing
`(x, y)` and varying `z` sweeps the second coordinate of `π_B` over
all of R, so the B-condition is satisfiable iff the first
coordinate lies in B's projection:

```
π_A(S) = { (x, y) ∈ A :  sₓ·x + oₓ ∈ proj₁(B) }
π_B(S) = { (u, v) ∈ B :  (u − oₓ)/sₓ ∈ proj₁(A) }
```

That is, the A-view is clipped only by B's *first-coordinate
extent* (an x-strip), not by B's 2D shape; symmetrically for the
B-view. Full preservation holds iff
`sₓ·proj₁(A) + oₓ = proj₁(B)` (as sets). For `sin φ = 0`
(φ = 0° or 180°) the kernels coincide and the projection is the
genuine 2D intersection
`A ∩ { (x,y) : (sₓx+oₓ, ±s_y y+o_y) ∈ B }`.

**Implemented mesh ≠ ideal S.** `dual_intersect_mesh` evaluates
`max(f_A, f_B)` only on the finite cube `[-1,1]³`, with
`sample_sdf` returning `cval = 1e3` outside `[-1,1]²`, pixel EDT
SDFs bilinearly interpolated, Gaussian smoothing (σ = 0.7), and
marching cubes at `res3`. The structural guarantee above applies
to the ideal, unsmoothed S only. Empirical `best_A`/`best_B < 1`
therefore reflect smoothing, voxelization, SDF discretization,
and metric rasterization — not a structural failure — whenever
the x-extent alignment condition holds. The returned kernel
directions (`views["A"]`, `views["B"]`) are correct; full-glyph
preservation is **parameter- and glyph-dependent, not structural**.

## 4. Generalizability: reclassification of N-fold constructions

The previous `BLOCKED` / `EXTRA` labels conflated impossibility,
cost, and absence of code. Corrected:

| Construction | Status | Basis |
|---|---|---|
| N-fold product, linear embedding | **UNIMPLEMENTED** (definable) | A linear `R^{2n} → R³` always exists; no impossibility. |
| N-fold product, marginal-alone exact views | **IMPOSSIBLE for n ≥ 3** | View `i` exact by marginal alone forces `L_j(R²) ⊆ span{d_i}` for all `j ≠ i`; two independent views force `L_j = 0` for `j ∉ {i,k}`. Requires spanning glyphs and independent `d_i`. |
| N-fold product, sum-only exact silhouettes | **UNKNOWN** in general; possible for decomposable glyphs | The §1 cube example generalizes (segments → box). Arbitrary glyphs require each target to be a Minkowski sum of `n` projected marginals — a strong, glyph-dependent condition. No general impossibility proof exists. |
| N-fold product, recognizable (IoU ≥ threshold) fusion | **UNKNOWN**, **POSSIBLE-BUT-DIFFICULT** | Orthogonal-projection search lives on `Gr(3, 2n)` (dimension `3(2n−3)`), not S³; nonlinear reductions are **UNIMPLEMENTED** for `R^{2n}`. |
| N-fold product, hyperplane sections | **UNIMPLEMENTED**, **POSSIBLE-BUT-DIFFICULT** | Needs `2n−3` simultaneous constraints; definable, never attempted. |
| N-fold inverse (dual) intersection | **UNIMPLEMENTED** (definable) | Intersect `n` extruded sets; each frame is a point of `Gr(2,3)` (2 DoF) plus scale/offset. |
| N-fold inverse, full-silhouette preservation | **Not impossible** | All `n` planes can share the x-axis (the n = 2 "specialness" claim was wrong: any number of planes contain a line). With a shared spine and aligned scaled x-projections, §3's argument gives unclipped projections for all `n`. Non-emptiness and recognizability for arbitrary glyphs remain **UNKNOWN**; choosing `φ_i`/scales to keep the solid non-degenerate is **POSSIBLE-BUT-DIFFICULT**. |
| Dual extrusion in R² / R⁴ targets | **DEGENERATE/TRIVIAL**, not impossible | In R² the intersection is `A ∩ (linear preimage of B)`; in R⁴ with complementary frames it is the product itself. |

In particular, `GENERALIZABILITY.md` §2's "BLOCKED (as implemented)"
for N-fold products and "expect rapid degradation" for N-fold dual
extrusion are **withdrawn**: the first was an implementation
limitation, the second was speculation — with aligned x-projections
the ideal projections are unclipped for every `n`, so any
degradation would come from emptiness/thinning or kernel crowding,
not from clipping.

## What changes, what does not

- Changed: the Minkowski corollary is conditional (§1); angles and
  pair constraints in `dual_view_score` are oriented, with the
  axis-angle correction stated (§2); the dual guarantee is
  x-extent clipping of the ideal set, not shape clipping (§3);
  N-fold labels are reclassified (§4).
- Unchanged: all historical scores, models, renders, and the
  original review bundle. The headline dual result
  (φ = 85°, `dual_pair` 0.707 at `n_dirs=80, grid=36`) stands as a
  record of the implemented metric; under the corrected axis-angle
  definition its `dual_pair` can only be equal or lower.
- No code was modified and no experiment was run for this errata.
