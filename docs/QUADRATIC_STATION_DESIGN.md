# Quadratic cells: true rational stations beside rounded literal rows (design)

Status on main: implemented and merged in PR 76 (merge `a166660`, 2026-12-16); owner decisions 136 (nearest
binary64 rounding, confined to the quadratic route) and 139 (`station_correspondence` on the receipt). The questions
below are kept as asked; see "Implementation status". Original status: design only (15 Dec 2026), base `8ef8d5c`. Request: ANYmesher reply 2026-12-15, item 1.
Extends `QUADRATIC_MATERIAL_CONTRACT_DESIGN.md`; curved UV sides stay refused.

## Problem

`certify_source_cells` refuses a quadratic boundary node unless its literal uv row lies inside the true
station box (`'quadratic boundary station row is not inside its true source station'`). For an offset
plate (edge 9) and an offset patch opening (edge 5) the edge endpoints sit on a binary grid with an odd
step count (`offsetProof/out.log`: v in [7566047373982433/2^55, 6034823500676465/2^53]), so the midside
station at any dyadic t has no binary64 v. The true station is an exact rational; the published row cannot be.

## 1. API shape: derive from the chord receipt, publish the correspondence

* **No new input field.** The true station is already authenticated evidence: each half-side reference
  `(h, chord_index, forward)` names a `MaterialBoundaryChord` whose `edge` and exact `parameter_range`
  (Fractions) define the station `('edge_station', edge_id, t)`; the true point comes from the owner
  (`PlaneReference.node` / `source_node`), exactly as today. A caller-supplied side table or cell field
  would be a second, possibly inconsistent source of the same fact; it adds refusal paths and no information.
* **True row** `U*(node)`: for a boundary node whose true box is a point (`lo == hi`, every Plane straight
  station and every degree-1 unweighted `CurveOnSurface` station), `U*` is that exact rational point. For any
  other node (interior nodes; non-point boxes such as intersection-curve or plate-joint stations) `U*` is the
  literal row and the existing rule (literal inside the box) is kept unchanged.
* **Literal correspondence rule.** The literal uv row must equal the chord literal target (existing check)
  **and** be the correctly rounded binary64 of `U*` per component: `Q(float(u*)) == Q(u_lit)` (exact). This is
  what "mismatched midpoint" violates. `delta_uv(node) = |U_lit - U*|_inf` is then an exact Fraction <= half-ulp.
* **Published evidence.** New additive field on `PreparedMaterialCurvilinearCells`:
  `station_correspondence: tuple = ()`, rows `(face, node, edge_id, t, U* (Fractions), U_lit, delta_uv)`,
  sorted by `(face.id, node)`. Empty for linear cells and for quadratic cells with all `delta_uv == 0`, so
  existing receipts stay bit-identical. It is a dataclass field, so it enters `_literal(result)` and the `_CELLS`
  registry signature: a mutated, cloned, serialized or promoted receipt is unissued and needs a fresh
  `validate_prepared_material_curvilinear_cells`; transfer (`prepared_material_source_transfer`) re-derives
  the stations from the chords and refuses a receipt whose correspondence differs.

## 2. Certified correspondence and which rows build F

* `F*` (the proof map) is built from the **true rows** `U*` with exact Fraction coefficients.
  `F_lit` (from the literal rows) is never used in a proof step; it is only the published chart target.
* `D(xi) = F_lit(xi) - F*(xi) = sum_i N_i(xi) (U_lit_i - U*_i)`: an exact polynomial; `d_cell = sup|D|` by
  the existing exact interval evaluation over the reference root (<= Lebesgue constant x max delta_uv).
* Physical map `X` stays the quadratic through the **literal xyz rows** (the published element); the proof
  certifies `G*(xi) = X(xi) - S(F*(xi))` exactly as today. Node residuals (literal xyz vs `S(true box)` <=
  `world_tolerance` and <= surface_error) are unchanged.

## 3. Tiling, degree and the chart clamp run on the true rows

* Straight-side checks use `U*`: the midside is exactly collinear (rational station on a straight side) and
  the position fraction in (1/4, 3/4) is checked exactly; `t` monotone along both halves as today.
* `certify_orientation` (strict `orientation * det dF* > 0`), `_quadratic_structure`, `_manifold`, the
  coverage sweep and the partition check all use `F*` / rational `t`. The F*-image of the complex boundary is
  the owner boundary exactly, so the degree-1 tiling argument is the existing one with no allowance.
* Shared rounded nodes: every cell containing node `n` uses the same `U*(n)` (one true identity per node,
  existing check), so shared internal sides of neighbouring cells coincide exactly under `F*`, including a
  cell that touches the boundary only at a rounded corner. The earlier unsound pattern (charging only the
  boundary-owning cell for a literal displacement) cannot arise: no proof step sees a literal boundary row.
* Derivatives: `certify_error` uses `F*` derivatives with `derivative_intervals(S, clamp(F* box))`; true and
  literal derivatives are never mixed. The clamp to `[0,1]^2` is sound for `F*` enclosures because the tiling
  places `F*(element)` in the material region, hence in the chart.
* `F_lit` enclosures (needed only for the charge in section 4 and the local-limit footprint) are
  `clamp(F* box) (+) [-d_cell, d_cell]` **without** clamping; on a NURBS support, if that box leaves the chart
  domain the cell is refused (fail closed; does not occur when the boundary is not on a chart edge, and a
  chart edge coordinate is exact so delta_uv = 0 there).

## 4. Error budget

Per cell `c`, with `transport` as today:

* `chi_c = sup ||(S_u, S_v)|| * d_c` over the enlarged box above (`norm_upper` of `derivative_intervals`;
  exact frame Jacobian on a Plane). `chi_c = 0` when `d_c = 0` (bit-identical path).
* Charged to **every cell containing any node with delta_uv != 0** (`N_i` is nonzero over each such cell).
* Gate: `transport + chi_c <= world_tolerance` (precision contract, `GeometryError`) and
  `transport + chi_c < surface_error` (else `GeometryError`; refinement cannot reduce rounding).
* `allocated = surface_error - transport - chi_c`; `certify_error(..., allocated)` on `G*`; published bound
  `error + transport + chi_c`. It then covers both readings: `|X - S(F*)|` and `|X - S(F_lit)|`.
* Local field: `local_limit_query` gets the enlarged footprint; the refinement witness
  (`SourceCellRefinementRequired`) uses `F*(centroid)` against `allocated`. `world_tolerance`, the requested
  ceiling and the local limits are unchanged; `chi_c` is ~1e-16 x |dS|, far below `world_tolerance`.

## 5. Shared stations and conforming partition

Station identity is `('edge_station', edge_id, t)` with exact rational `t`; `global_station_nodes`,
"one midside binds one station", `partition_conformity` and the gap/overlap sweep already compare exact
Fractions and stay as they are. Across faces, each face derives its own `U*` from its own chart at the same
`t`; the shared node must have one literal xyz (existing) and its per-face literal uv must be the rounding of
that face's `U*`. A neighbour declaring a different `t`, a different midside id, or a linear partition refuses.

## 6. Refusals and tests (tests first; each fails on `8ef8d5c` or pins unchanged behaviour)

New refusals: literal uv not the correctly rounded true station; F_lit box leaves a NURBS chart;
`transport + chi_c` over `world_tolerance` or not below surface_error; transfer correspondence mismatch.

Tests in `tests/test_quadratic_source_cells.py` (fixtures from `seamProbes/test_exact_offset.py`:
`assembly("graded")` plate edge 9, `holes_model([(.23,.21,.38,.46)])` patch edge 5):

1. Offset plate T6 and Q8 accepted; `station_correspondence` row has the exact `t`, rational `U*`,
   `delta_uv > 0` and <= half-ulp (old code: station refusal).
2. Offset NURBS-patch opening T6/Q8 accepted (hole loop), same assertions.
3. Reversed traversal (`forward=False` halves, opposite cell orientation) accepted, same station identity.
4. Mismatched midpoint: midside uv one ulp off the nearest rounding refuses; a far-off midside refuses;
   midside xyz differing from the chord target refuses (existing message).
5. Two faces sharing the offset edge: same rational partition accepted; different midside `t` or id refuses.
6. Neighbour cell touching the boundary only at a rounded corner gets `chi_c > 0` in its bound.
7. Receipt mutation of `station_correspondence`, `copy`, pickle round trip and promotion are unissued.
8. Unchanged: all existing representable cases give identical receipts (compare bounds and records by
   value); curved UV side and non-point box with literal outside refuse with the old messages.
9. Precision gate: monkeypatched tiny `world_tolerance` refuses on `chi_c`; transfer re-derivation refuses
   a doctored correspondence.

## Owner-level questions (as asked; questions 1 and 4 decided by 136 and 139)

1. **Rounding rule.** Require correct (nearest-even) rounding of `U*`, or accept any faithful rounding
   (either neighbour) / any row within `chord.chart_error`? *Default: nearest; confirm the chord publisher
   already emits nearest (test 1 asserts it), else fix the publisher rather than widen the rule.*
2. **Literal-chart reading in the bound.** Charge `chi_c` so the published bound also covers `S(F_lit)`, or
   certify only `X - S(F*)` and report `delta_uv` separately? *Default: charge (conservative, ~1e-16).*
3. **Scope.** Apply the true-row mechanism to every point-box boundary node (corners too), not just
   midsides? *Default: yes; non-point boxes keep today's rule.*
4. **Contract surface.** Add `station_correspondence` to the receipt (additive, signed) and have ANYmesher
   read the true station from it? *Default: yes; no new input field on `CurvilinearMaterialCell`.*
5. **Rounding charge failure.** Rounding charge over budget: `GeometryError` (precision) rather than
   `SourceCellRefinementRequired`? *Default: `GeometryError`, since refinement cannot reduce it.*

## Implementation status (owner decisions 136 and 139)

* Rounding rule: **nearest binary64** of the exact true station, one predicate
  `_quadratic_source_cells.is_nearest_binary64` (no neighbour tolerance). The earlier provisional faithful rule is
  superseded: the translated-plane case (origin (3,0,0), t = 813797257177/1099511627776) is 2.4 ulp off with the
  float chord publisher, so faithful rounding could not hold.
* The quadratic route requests the chords with `query_prepared_material_boundary_chords(..., exact_stations=True)`.
  The flag (default False) makes the publisher derive the literal uv and xyz of every interior station with a
  point true box from the exact rational station and round ONCE to nearest binary64 (Plane: `ExactPlane.world`,
  NurbsSurface: `exact_point`). Without the flag the published rows of every request are unchanged.
* The rounding charge is `|S_u|*d_u + |S_v|*d_v` (componentwise exact displacement bounds, `displacement_bounds`),
  on the tight union-of-pieces footprint, charged to every cell whose nodes carry a delta and published in its bound.
* `station_correspondence` rows are sorted by (face, node) with one canonical incident edge per node (smallest
  (edge, t)). Linear and all-representable receipts carry `()`, so only the signature of every receipt gains the
  field name. Transfer authenticates the issued receipt; it does not independently re-derive the correspondence
  (known limit, not implemented).
