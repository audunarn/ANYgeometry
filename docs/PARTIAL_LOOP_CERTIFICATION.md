# Partial material loops in bounded projection and intersection planning

## Owner questions (answer yes/no)

1. Extend decision 26 ("loop spans enclose the evaluator's published output") to CIC spans on partial charts? **Recommend yes**: it is what makes the five probe cases certifiable; full-turn charts keep the refusal.
2. Accept the one-sided `meeting=True` read at 1/2 with the fold-continuity check (anchors must meet within min(band, the 2^-50-ulp cap of the last section x scale))? **Recommend yes**; the alternative (require stored anchors to agree) would refuse legitimate binary64 anchors.
3. Accept the fail-closed removal of the G26-G28 retry after a bound walk cannot decide (rare: radical vanishing at a sector edge)? **Recommend yes**: the retry answered from an unbound enclosure.
4. Accept the unconditional neighbour-sector turn lift (unique whole-turn representative, else refusal)? **Recommend yes**: planning needs it; old behaviour was a refusal.
5. Keep carriers outside the native contract (translated along the common axis) on the old `no published-output bound` refusal and fallbacks? **Recommend yes**; widen only with its own proof.
6. Accept the evaluator id-keyed cache limit on in-place carrier mutation (bound loops are reused only for the same objects with bitwise-equal storage)? **Recommend yes**; fix belongs at evaluator level.
7. Leave the slow `closest_edge_point` for in-hole projections (pre-existing) for a separate task? **Recommend yes**.
8. Is "a fold gap up to the requested tolerance is accepted, a larger one refuses at any query offset" the contract you want for fold continuity (a property of the loop, not of the query)? **Recommend yes**.

Status on main: implemented and merged in PR 73 (merge `64a89eb`, 2026-12-16), with the fold-continuity rework in
[PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md](PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md). No numbered owner decision
records this slice; the review section below says "All 7 owner questions: yes". Original status: design and acceptance
criteria for slice GAP1 (2026-12-15). Requirement:
ANYmesher integration note, priority 1 ("certify partial material loops"). Base: `origin/main` 1372aae
(R4 merged). Nothing here changes a default: the new route is reached only where the old code
already refused with `partial_trim_source`.

## What a partial material loop is here

A face on a `Cylinder` whose sweep is below one turn (`sweep_angle < tau`) and whose boundary loops
contain at least one `CylinderIntersectionCurve` (CIC) edge: rounded slots (`both_sine` caps joined
by straight generators), saddles (`linear` CIC rim), pierced tubes (`left_square` / `right_square`
quarter curves), branch windows (two `linear` CIC branches). `MaterialDomain.from_model` binds such a
face to a certificate in `_default_partial_trim`. `AuthoredAngularLoops` is the admitted certificate
for authored angular loops; it needs one `AngularLoop` per boundary loop, and
`AngularLoop._bind` refused every CIC span ("no published-output bound", owner decision 26). So
the face got `(None, boundaries)` and every membership query raised `partial_trim_source`
(`_partial_trim_certificate`), after the G21/G26-G28 main-route fallbacks (point queries: only for
a `linear` CIC span and only when `_cic_span_state` could prove it; station queries: only when the
query curve was itself a span of the loop) also returned `None`.

Diagnosis on the seven probe decisions (R4 base `bdfb23b`, same on `1372aae`):

| case | old refusal | cause |
| --- | --- | --- |
| long, pair (slots) | `partial_trim_source` | hole loops hold `both_sine` CIC spans: no span bind; G27 fallback is `linear` only |
| pierced, branch (closed), saddle | `partial_trim_source` | CIC spans in the outer loop: no span bind; station queries of the neighbouring sector's curves have no certified fallback |
| web (priority 4) | `ruling_count` | not a partial loop; separate task |
| strict (priority 3) | `spatial_index_inconsistent` | not a partial loop; separate task |

## Evidence that certifies membership

Reuse of the existing `AngularLoop` walk, which already decides `Interior`/`Boundary`/`Exterior` of
a chart point or a station against a bound loop using exact (`Fraction`/`Canonical` interval)
enclosures and a certified band. The walk needs three facts about a CIC span that were missing:

1. **Binding.** A CIC span of a partial chart binds when its stored data is binary64 and in the
   supported range (`_cylinder_storage`, owner decision 46) and its carrier is the face's own
   cylinder (`_cylinder_branch`; existing). The span keeps its `source` so that
   non-projected queries enclose the evaluator's published output (owner decision 26) with
   `cylinder_published_range`, hulled with the exact branch; its radial distance from the support is
   the span's radial error. Projected point queries (decisions 28, 60) use the exact trim (`source`
   dropped), as for every other span kind.
2. **`both_sine` boxes across 1/2.** The stored binary64 anchors need not give the same point at 1/2 (the
   two anchored radicals differ by their rounding), so the exact enclosure of a parameter box that holds 1/2 is
   the hull of the start-anchored piece `[lo, 1/2]` and the end-anchored piece `[1/2, hi]`
   (`fold_ranges(..., meeting=True)` reads a box that starts at 1/2 on the end anchor and is one-sided on its
   own; `_cylinder_fold` always adds the start-anchor piece). Only the new loop binding uses it
   (`cylinder_uv(split_fold=True)`); other callers keep their refusal. The published-output bound has its own
   treatment of the halves.
3. **Stations on the periodic neighbour.** A station of another sector's curve is expressed in
   angles a whole number of turns away. For a partial chart the representative within half a turn
   of the chart centre (strictly: the box lies in `(centre - pi, centre + pi)` after shifting by a
   certified whole number of turns) is its lift; a box that holds none refuses
   (`angular_loop_station`). A station inside the chart range is unchanged (bit-identical).

Full-turn charts keep the old refusal for CIC spans (no seam lift of the published points yet).

Stale inputs: the bound loop is cached by identity plus a bitwise snapshot of every stored field.
`stored_geometry` now snapshots CIC curves (angles, transform, both carriers), so a mutated
curve or carrier is a stale bind and is re-bound (or refused) instead of reusing the old enclosure.

## Acceptance criteria

A. (point membership) `project_to_face_many(face, [(cos(pi/8), sin(pi/8), z)])` on `_slots(LONG)`
   and `_slots(PAIR)`: z = .6 (below all openings) and z = 1.6 on PAIR (the narrow web between the
   slots) are accepted at the query point, with the chart point (0.5, ...). Points in an opening
   (z = 1.6 on LONG, 1.25 on PAIR) are not material: they do not project as interior material; they
   never return the query as a material point.
B. (planning) `plan_intersections(model, all faces, "connect")` is accepted for the closed saddle,
   pierced and branch-window assemblies. The plan holds one arrangement per authored face, no
   contact, no new edge; the eight shared generators keep their single incidence per owner.
C. Both edge orientations: the generators alternate orientation in the fixtures; the slot caps run
   backwards (`OrientedEdge(..., False)`); a copy of each fixture with every loop reversed gives the
   same decisions.
D. Refusals stay: a CIC span with non-binary64 storage, a mutated carrier after bind (stale), a
   full-turn chart, a station whose angle box straddles the chart's antipode, a query within the
   band of a span the enclosure cannot separate.
E. Ordinary behaviour: no result changes outside the old `partial_trim_source` /
   `angular_loop_source (no published-output bound)` refusals; the full suite equals the base
   failure set by test id.

## Owner questions

* Decision 26/61 wording: this slice extends "loop spans enclose their evaluator's published
  output" to CIC spans on partial charts. The owner confirms (or restates) that as decision 26's
  intended scope.
* `meeting=True` is one-sided; the caller hulls the start-anchor point at 1/2. Whether the stored anchors
  should be required to agree (a refusal) instead is the owner's call.
* In-place mutation of a carrier after the evaluator's id-keyed constants were cached is an evaluator-level
  limit; the bound loop is reused only for the same carrier objects with bitwise equal storage.
* Carriers outside the native-carrier contract (translated origin along the common axis) keep the old
  `no published-output bound` refusal, so the G26-G28 fallbacks still answer them.
* Fail-closed change (round 3): a CIC loop that binds but whose walk cannot decide a query (for example
  a radical vanishing at a sector edge) now refuses with its typed reason instead of retrying through
  the G26-G28 route. This is a changed result versus 1372aae in that rare case; the retry was removed
  because it could answer from an unbound enclosure.
* Neighbour-sector station lift (round 4): `contains_cylinder_station` always lifts by whole turns
  (`_turn_lift`, unique representative only, else a refusal), since planning clips neighbour-sector CIC
  traces against every adjacent face. Previously such stations refused.
* The `both_sine` continuity check caps its band at `2^-50 * (1 + max|coord|)` (plus an angle term, see the last section) regardless of the requested
  or query-offset-widened tolerance, so a widened band cannot admit an open fold.

## Fold-continuity cap: Opus review and the angle factor (2026-12-16)

Opus review of the design (owner-requested): sound. `limit = min(margin, rounding)` bounds any admitted fold
gap by the (radial-error-reduced) band whatever the offset, radius or widened tolerance, so the earlier
Highs were a contract question, not a fail-open. All 7 owner questions: yes.

Its one Medium (M1) is fixed: the cap `2^-50 * scale` ignored the angle magnitude, but the gap between the
anchored halves is about R*dtheta and dtheta grows with |theta| (ulp 8.9e-16 at 2*pi, 1.8e-15 at 4*pi), so
legitimate slot caps at ordinary scale on a cylinder with a large axis angle were refused (about 2% of random
caps for |C| < 13). The cap is now `2^-50 * ((1 + max|coord|) + (1 + max|x,y|) * max(1, |start|, |start+sweep|))` (coordinate rounding plus angular rounding through the radius only, so a large angle does not amplify an axial offset; Codex confirmation Medium), still under
`min(margin, .)`, so soundness is unchanged. Regressions: `test_both_sine_halves_meet_to_the_rounding_of_a_large_angle`
(both orientations, C = -5.697369953321067) and `test_fold_gap_is_refused_at_a_large_angle_too`.

### Final design of the fold-continuity check (supersedes the ulp caps above)

Codex's last confirmation found that any ulp-based rounding cap is a heuristic: a coordinate-ulp cap admits
anchor mismatches of millions of angular ulps at a large axial offset (High), and refuses legitimate
ill-conditioned loops, e.g. a tool nearly parallel to the main axis, whose anchors are correctly rounded
but whose gap is amplified by the intersection conditioning (Medium; not independently reproduced here).
The cap is therefore removed. The check is: the anchored halves meet within the band (tolerance less the radial
errors). A query off the support widens the band its walk is handed by its offset, so `QueryTrim._verdict` first
calls `AngularLoop.require_fold_continuity(requested tolerance)` for every loop (projected measure); the walk's
own check at the widened band is then redundant. Consequence for the contract: a fold gap up to the requested
tolerance is accepted as the band's (as every other closure gap in the walk), a larger one is an open fold.
Direct `contains_uv` callers pass their tolerance unwidened. Tests: `test_open_fold_is_refused_at_the_requested_tolerance_not_the_query_widened_band`,
the large-angle slot (both orientations) and the 4096/524288/2e6 offsets.

### Findings of the last Codex confirmation round (on 13a414a)

Resolved by the rework in `PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md` (contract C1-C4, design-reviewed): H1 (authored
anchors through reversal), M1 and M3 (closure at the requested tolerance on every pass), M2 (fold continuity on the
unbound routes; their connector closure is a documented limit), L1 (storage re-checked), L2 (bound
`QueryTrim.verdict` regressions), and the ANYmesher L9 chart regression. The list below is kept as found.

* **H1 (regression vs 2da75e0):** reversing an edge (`subcurve(1., 0.)`) re-rounds the end angle of a `both_sine`
  CIC and recomputes the sweep, so the reversed curve's fold gap can differ from the authored one (1.24e-9
  forward, 1.79e-10 reversed at tolerance 1e-9): the forward loop refuses, the reversed one is admitted. Needs
  the authored anchors preserved through orientation changes. Reproducer (strict xfail):
  `test_open_fold_refusal_survives_reversal[True]`.
* **M1:** when the widened pass returns Boundary, the narrow pass re-checks the fold at `tolerance - offset`, so a
  legitimate tilted slot (k = 0.05, gap 1.5e-13) is refused for a query 9.999e-10 off the support. The
  requested tolerance must reach both passes. Reproducer (strict xfail):
  `test_tilted_slot_keeps_the_requested_fold_tolerance_in_the_narrow_pass`.
* **M2 (pre-existing):** the G26-G28 unsupported-source fallbacks (full-turn chart, translated first carrier)
  bypass fold validation: a curve-identity station answers Boundary.
* **M3 (pre-existing):** ordinary endpoint closure (`declared consecutive endpoints cannot close`) is still decided
  at the widened band; only the fold is now decided at the requested tolerance.
* **L1:** `require_fold_continuity` does not re-validate bound storage after a mutating `check` callback.
* **L2:** the new tests call `require_fold_continuity` directly; none would fail if the `_verdict` call site
  disappeared. A bound `QueryTrim.verdict` regression is still to add.
