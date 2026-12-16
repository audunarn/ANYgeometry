# Quadratic (T6/Q8) material source cells: owner design

Status: implemented in `source_cell_complex.certify_source_cells` (15 Dec 2026).
Requirement note: `ANYmesher/docs/QUADRATIC_MATERIAL_CONTRACT.md`. Linear T3/Q4 behaviour is unchanged
(bit-identical code path; every new branch is gated on `len(node_ids) in (6, 8)`).

## Contract (literal rows)

* `CurvilinearMaterialCell` with 3/4 ids is linear. 6 ids = T6, 8 ids = Q8; any other count is refused.
* Canonical corner-first order: T6 `(c0,c1,c2,m01,m12,m20)`, Q8 `(c0..c3,m01,m12,m23,m30)`;
  `m_k` is the midside of corner side `k -> k+1`. uv/xyz rows follow the same order.
* Ring: `c0,m0,c1,m1,...`; **half-side** `h` (0..2n-1) joins ring positions `h, h+1`.
  A quadratic boundary side is bound by **two** `boundary_intervals` references `(h, chord_index, forward)`,
  one per half, with the same `(side, index, forward)` shape as the linear contract; `h` is a half-side id.
  Both halves must be present or both absent; they must lie on one edge, chain through the midside station
  (same direction, `end(first) == start(second)`) and each is checked as a linear side is (literal uv/xyz equal
  the chord literal targets, orientation against the owner material cycle, unique owner occurrence).
* Reversing a neighbour: shares corner pair `(a,b)` reversed and the same midside id. A shared corner pair
  with different midside ids, a midside id used as corner anywhere (or the reverse), a midside shared by
  two unrelated corner pairs, a face mixing linear and quadratic cells, all refuse.
* Midside source parameters are reported: `boundary_correspondence` rows carry one record per half
  `(face, edge, (t0,t1), identities)`; the midside node appears in `node_records` with its true source-station identity (for example `('chart_point', checksum, u, v)`).
  Coverage per edge is checked over **both half intervals** by the existing gap/overlap sweep.

## Certified quantities (exact `Fraction` / outward interval, no sampling)

1. Reference map `F: ref -> uv` (T6 basis; serendipity Q8) from the literal uv rows. Strict
   `orientation * det dF > 0` over the whole closed element by recursive subdivision with exact interval
   polynomial evaluation (cross terms included). Fold / zero / reversed Jacobian refuses.
2. Complex topology: the corner-only complex goes through the existing `_manifold` (oriented disk/holed disk,
   no pinches). Boundary sides must be **straight in source uv** (`SourceSide`, `curve is None`) and the
   literal midside uv must lie **exactly** on that segment (exact Fraction collinearity; a rounded slanted midside is refused) with
   position fraction in (1/4,3/4) so the quadratic side parametrisation is monotone. Then the F-image of the
   complex boundary is the owner boundary exactly, every cell has positive degree, so the images tile the
   material region with degree 1 (no gap, no overlap) by the same degree argument as the linear complex.
   The linear straight-chord `_skeleton` is not applicable to curved internal sides and is skipped.
3. Physical approximation: `G(xi) = X(xi) - S(F(xi))` with `X` the quadratic through the literal xyz rows.
   Mean-value bound on each reference sub-box: `|G(c)| + sum_k sup|dG/dxi_k| h_k`, derivative enclosure
   `X_k - (S_u F_{u,k} + S_v F_{v,k})` from the same `derivative_intervals` as the linear proof; split until
   `<= surface_error - transport`. Node residuals and endpoint transport keep the linear checks.
   uv enclosures are clamped to the chart box only after the Jacobian proof (image lies in the chart by 2).
4. A certified lower bound of `|G|` at the cell centroid above the allocated ceiling raises
   `SourceCellRefinementRequired` (mesher refines); an undecided box at the depth limit raises `GeometryError`.
5. Local approximation field: one UV footprint (clamped interval enclosure of `F` over the reference root box,
   repeated once per ring side, conservative) goes to `local_limit_query`; same allocation key `(face_id, tuple(node_ids))`.
6. Physical regularity: each proof box also requires `(X_x x X_y) . (S_x x S_y) > 0` (interval), so a
   quadratic physical map folded or singular relative to the source normal is refused even when `F` is regular.
7. Submission-wide: midside id per corner pair and corner/midside node roles are checked across all faces
   (linear cells contribute corner roles); one midside node may bind only one source station.
8. Two-model transfer (`prepared_material_source_transfer`) maps half-side ring positions to storage indices
   with `ring_storage`.

## Binding / transport

The receipt keeps the existing `_CELLS` registry authentication (literal signature includes all 6/8 ids,
uv, xyz, boundary_intervals). Mutating any row, a clone, a serialised copy or a promoted copy is a different
literal / unissued object and needs a fresh `validate_prepared_material_curvilinear_cells` call.
Cancellation: `check()` per proof box, as in the linear proof.

## Limits (see owner questions in the final report)

* Curved (non-straight) trim sides in uv are refused for quadratic cells.
* One reference per half-side (two per quadratic boundary side) is the chosen reference shape.
* Mixed linear/quadratic cells on one face are refused.

## Added after review rounds 1-2

* Boundary literal rows must lie inside the true source station box (no rounding allowance): the F-image of the complex
  boundary is then the owner boundary exactly. A station whose true coordinate is not binary-representable is refused
  (fail closed; owner question).
* Faces sharing an owner edge that carries any quadratic cell must use the same ordered station partition
  (a linear neighbour of a quadratic face on a shared edge is refused). Transfer re-applies the node-role,
  shared-midside and partition checks over the union of receipts.
* `SourceCellRefinementRequired` accepts 6/8 ids and is issued only after a fresh chord-binding validation.
