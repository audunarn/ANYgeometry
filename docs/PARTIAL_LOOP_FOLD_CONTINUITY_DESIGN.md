# Partial loops: fold continuity and loop closure (design, GAP1 rework)

Status on main: merged with PR 73 (merge `64a89eb`, 2026-12-16); the reversed-curve part (section 13, option B) was
merged in PR 77 (merge `f239304`, 2026-12-16; owner decisions 140-142). Still open: owner question 9 (BezierQuadricCurve
and QuadricIntersectionCurve), owner question 11 (no document record for `reversal_of`) and deciding the reversed
non-intersection paths on the authored curve. Original status: design for review (2026-12-16). Supersedes the "Final design of the fold-continuity check" section of
`PARTIAL_LOOP_CERTIFICATION.md` and answers its open findings H1, M1, M2, M3, L1, L2 and the ANYmesher L9
regression. Base: branch `claude/partial-loops-20261215` merged with `origin/main` c328fff. Owner choice: design
first; exact authored anchors preserved through orientation reversal; one per-loop contract in every pass and
fallback.

Function names proposed here that the code does not have (`register_reversal`, `_register_reversals`,
`_check_fold_continuity`) are historical; the code records a `reversal_of` link.

## 1. Background (what is wrong now)

A `both_sine` `CylinderIntersectionCurve` (CIC) publishes the anchored branch: for `t <= 1/2` it subtracts the
discriminant at the stored start angle `s`, for `t > 1/2` at the end angle `s + w` (exact sum of the two stored
binary64 values; `r4_fold_station`). Both halves give the same angle `s + w/2` at `t = 1/2` but, because the stored
anchors are not exactly the folds, not the same axial height: the curve can jump at 1/2 (the *fold gap* `g`).
A walk box across 1/2 hulls both halves (`_cylinder_fold`), so the walk is sound for the hulled set at any band; the
fold check is a *contract* check (is the declared loop closed), exactly like the connector closure check: the walk
treats connector boxes as boundary pieces and needs no relation between gap and band for soundness
(`_classify`: a connector that is not clear either yields Boundary at an end or refuses).

* **H1.** `MaterialDomain.from_model` orients a reversed use by `curve.subcurve(1., 0.)`. For a CIC that stores
  `s' = fl(s+w)` and `w' = fl(s - s')`: new anchors, so a different exact curve with a different fold gap
  (1.24e-9 forward vs 1.79e-10 reversed in the reproducer). The same edge refuses in one orientation and is
  admitted in the other. The authored curve is the truth (it is the model edge); the reversed copy is a
  representation that lost the authored anchors.
* **M1.** `QueryTrim._verdict` checks the fold at the requested tolerance `tau`, but the narrow pass
  (`tau - offset`) re-checks it inside the walk at its own band and refuses a legitimate slot (gap 1.5e-13,
  band 1e-13).
* **M3.** Connector closure (`_check_closure`) is decided at whatever band the walk is given: `tau + offset` in
  the wide pass, `tau - offset` in the narrow pass, `tau` elsewhere. Closure is a loop property, not a query one.
* **M2.** Routes that answer without a bound walk never look at the fold: the curve-identity station shortcut
  (`_exact_station_membership.state`) and the G26-G28 fallbacks entered on `_LOOP_SPAN_UNBOUND` (full-turn chart,
  translated first carrier).
* **L9 (ANYmesher).** `query_trimmed_surface_charts` on a cylinder sector with one `both_sine` slot passes on main
  (the arrangement's angular route refused at the loop bind, `_LOOP_SPAN_UNBOUND`, and `_with_main_fallback` ran
  main's route) and refuses on this branch: the loop now binds, so hole ownership runs `certified_left_probe`, whose
  probe spans (`_curve_spans`) are bound without the fold split. Every box `[1/2, x]` of a `both_sine` span then
  raises in `fold_ranges` (one-sided read), so the cap can never be cleared, even 0.5 chart units away
  (diagnosed: the five step sizes all fail on the cap span only). Confirmed fix (diagnostic run, reverted): probe
  spans take `split=True`; the chart result then equals main's apart from the run-dependent model id and checksum.

## 2. Contract

**C1 (fold continuity, a property of the authored curve).** A `both_sine` CIC span is *continuous at `tau`* iff the
exact world points of its two anchored halves at `t = 1/2` (start-anchored `fold_ranges([1/2,1/2])`, end-anchored
`fold_ranges([1/2, 1/2+2^-100], meeting=True)`) are proved within world distance `tau`: the squared distance
between the two world boxes `side[2]` themselves (no `_local_point`, no metric factor, no station error),
compared exactly; a comparison that is not proved (the distance interval straddles `tau`) refuses. Proved farther
or undecided: typed refusal `angular_loop_closure` ("both_sine halves cannot meet within the
band"). Not enclosable (`fold_ranges` refuses: node-treated chart, non-identity transform, evaluator-rejected
anchors, undecided radicand sign): typed refusal `angular_loop_closure` ("both_sine halves cannot be enclosed at
1/2"). The measure is the world distance of the curve's own points: no chart lift, no radial-error subtraction, no
query offset, no station error. It therefore does not depend on the chart, the query, the pass or the route.
(Change from the current code: the projected / radial-reduced measures of `_check_fold_continuity` are replaced by
this one measure; on a native carrier both points lie on the support up to the anchor residual, so the measures
differ by at most that residual.)

**C2 (connector closure).** Unchanged measure (`_check_closure`: projected for point queries, radial-reduced
otherwise, at `tau` less the station error as today), but always decided at the requested tolerance `tau`, never
at a query-widened or narrowed band (QueryTrim offset, station error, radial projection, publication error).

**C3 (loop closed at `tau`).** A loop is closed at `tau` iff every connector satisfies C2 and every `both_sine` CIC
span of the loop satisfies C1. Every decision on a loop at requested tolerance `tau` first requires the loop closed
at `tau` (memoized per loop, `tau` and measure). Walk bands are free to differ from `tau` (wide `tau+offset`,
narrow `tau-offset`); they decide Boundary/clearance only.

**C4 (authored anchors).** A loop path that is the reversal of an authored CIC binds the authored curve traversed
backwards (span parameter `t` reads the authored curve at `1-t`); its enclosure also hulls the published output of
the reversed copy (both evaluators' outputs are enclosed, decision 26 read conservatively). C1 is evaluated on the
authored curve. Forward and reversed uses of one edge therefore have the same exact curve and the same C1 verdict.

What is certified: Interior / Exterior / Boundary of a query against the hulled exact authored boundary (exact
branch hulled with the published output, connectors and fold gaps closed by their hull boxes), for loops closed at
`tau`. The walk's soundness does not need the band to exceed a gap (design review L-1: an uncleared connector or
split box yields Boundary at an end or refuses); a gap wider than a narrow band only costs availability near the gap
chord. What is typed-refused: an open loop at `tau` (C1/C2), an unenclosable fold, everything refused today.

**Curve identity (design review M-A).** The distance-zero shortcut "the query curve is a span of the loop" holds
only for the authored curve of the path (`_authored(chart, path)[0] is curve`; for a reversed path the station parameter
maps to `1-t`). A query on the reversed copy (the alias) of a path with provenance is not on the authored boundary
and takes the walk.

**Limit of the unbound routes (design review M-C).** The curve-identity shortcut and the `_LOOP_SPAN_UNBOUND`
fallback (G26-G28) build no polygon and decide no connector closure today; they get C1, not C2. Their answers on a
loop holding a `both_sine` CIC are Boundary only (distance to a boundary piece; `_cic_span_state` is undecided for
every fold chart), which does not depend on connector closure. Stated as a documented limit (owner question 4).

## 3. Mechanism

**Reversal provenance (C4), revised after design re-review (High-1, Medium-1, Medium-2 against a path field).**
Provenance is kept off `ArrangementPath` (no definition, equality, checksum, canary or plan-codec change). It is a
property of the domain that made the reversed copy: `MaterialDomain` gets `_reversals` (default `None`, kw-only,
`compare=False, hash=False, repr=False, metadata={"definition": False}`, the pattern of `_default_partial_trim`): a
tuple of `(alias, authored)` pairs, set by `from_model` only for reversed CIC uses on a partial `Cylinder` support.
Every such domain already carries a non-`None` `_default_partial_trim`, so planning qualification and transport of
these domains are unchanged; every other domain keeps `None` and is bit-identical. `replace(domain, ...)` keeps it.
The chart carries the lookup: `StoredChart` gets `_reversals: dict` (like `_binds`; `id(alias) -> (alias,
authored)`, holding the alias so its id cannot be reused), filled when `MaterialDomain._stored_angular_chart()`
builds the chart and on the chart `from_model` builds for `AuthoredAngularLoops`. Provenance is keyed on the alias
OBJECT, so `replace(path, curve=piece)` (clipped pieces, subcurves, translations) cannot carry stale provenance: a
new curve object simply has none. Helper `r4_angular_loop._authored(chart, path) -> (curve, reversed)`: the
registered authored curve when `path.curve` is a registered alias (and the bitwise consistency check
`stored_geometry(X.subcurve(1., 0.)) == stored_geometry(path.curve)` holds; else typed refusal `angular_loop_source`
"reversed span lost its authored anchors", which can only follow an in-place mutation), else `(path.curve, False)`
exactly as today. The bind snapshot includes the registered authored curves (in-place change = stale bind).
Documented limits: (a) a reversed copy made elsewhere (arrangement cycles in `_chain_loop`, a domain rebuilt
without `from_model`, a transported domain) has no provenance and binds its own curve, i.e. today's behaviour;
an alias-only cycle loop can cost availability but cannot admit an open authored fold: every cycle that hole
ownership (`_float_material_cells`) sees was retained by `_float_cycle`, which classified the authored outer
and hole loops (with provenance) at the same `tau`; (b)
`_authored` may raise inside the curve-identity shortcut (a typed refusal).

**Span reversal.** `_Span` gets `reverse: bool = False` and `alias: object = None` (`compare=False`; the reversed
copy, for its published output). Only `kind == "cylinder_branch"` uses them, in `_cylinder_box`: the box `t` is
mapped to `1 - t` FIRST, then the exact branch (`cylinder_uv`, with the fold split applied to the mapped box: a span
box `[x, 1/2]` maps to `[1/2, 1-x]`) and the authored published range are read on it; the alias published range is
read over `t`; all hulled. Consequence (design review L-4): near the fold the reversed span's boxes are wider by the
alias's own published offset, so a query near the fold can decide in one orientation and refuse in the other;
verdicts away from the fold agree. The walk, the end/connector code and `witnessed` keep
reading span parameters (a binary64 `t` is a published parameter of the alias; the box always holds the exact
authored point at `1-t`, a true boundary point). `AngularLoop._bind` and the probe pieces (`_loop_pieces`) bind
through `_authored`.

**One closure entry point (C3).** `AngularLoop.require_closed(tau, *, projected, check=None)`: storage check before
and after (L1), then C1 for every fold span (on its authored curve), then C2 at `tau` (memoized, the existing
`("closed", ...)` and `("fold continuity", ...)` keys). `classify(uv, band, ..., closure=None)`: `closure` is the
requested tolerance (default: `band`, so every direct caller is bit-identical); `_classify` calls
`require_closed(closure)` instead of deciding closure at the walk band. When `closure != band` the far-run
`certified` set is not used for closure (far runs are off for projected walks anyway). `QueryTrim._verdict` calls
`require_closed(tau, projected=True)` for every loop first, then passes `closure=tau` to the wide and narrow walks
and to `_boundary_witness` (whose clause (b) now calls `require_closed(tau)`). This fixes M1 (narrow pass) and M3.

Every other caller that widens or narrows the band passes the requested tolerance too (design review M-B):
`_within_error` (station error, radial projection: `tau -+ error`), `_main_station_answer` (`bound -+ radial`),
`_exact_station_membership`, `contains_uv` / `certificate.classify` (`AuthoredAngularLoops`), the fallback entry,
the ownership probes. During the change `closure` is made a required keyword so that every call site is visited;
the final code keeps the default `closure=band` only for callers whose band is the requested tolerance. For
ordinary loops (connector gaps at rounding level) the verdict is unchanged, since closure passes at both values.

**C1 off the bound walk (M2).** A module function `require_fold_continuity(chart, paths, tau)` (C1 over the
`both_sine` CIC paths, authored via `_authored`; a no-op for loops without one) is the single implementation; the
bound loop calls it, and so do the two unbound routes: the curve-identity shortcut of
`_exact_station_membership.state` (before answering Boundary) and the `_LOOP_SPAN_UNBOUND` fallback entry (before
`_bindable_spans_state`). Both take the requested tolerance of their caller (not a station-widened band).
Consequence: loops without a `both_sine` CIC are untouched on every route.

**L9.** `_curve_spans` binds cylinder branches with `split=True` (hull of the anchored halves across 1/2; a superset
of the exact curve, so clearance stays sound) and through `_authored`.

## 4. Changed results (expected; to be measured)

* Reversed CIC uses on partial cylinders: decided on the authored curve (H1). Before: on the re-rounded copy.
* Off-support point queries (`offset > 0`) on a loop whose connector gap lies in `(tau, tau+offset]`: new
  `angular_loop_closure` refusal (the loop is open at `tau`); gap in `(tau-offset, tau]`: narrow pass now decides
  instead of refusing. Ordinary loops close by vertex identity (gaps at rounding level, far below `tau >= 1e-9` at
  coordinates <= 1e3): no change expected; checked by the full suite and the planning digests.
* Loops with a `both_sine` CIC reaching the curve-identity shortcut or the G26-G28 fallback: refuse when the fold is
  open at `tau` or cannot be enclosed (new, M2). Risk: an ordinary loop with an unenclosable fold (node-treated
  chart) answered by main's fallback today would refuse. Measured by the full suite and digests before merge; if any
  ordinary case changes, M2's unenclosable branch goes back to the owner instead of shipping.
* L9 and its family (partial cylinder, `both_sine` hole, arrangement): accepted by the certified route; chart result
  equal to main's (diagnostic run).

## 5. Tests (failing first)

H1 `test_open_fold_refusal_survives_reversal[True]` and a QueryTrim.verdict pair (forward/reversed same verdict on
an admitted slot); M1 `test_tilted_slot_keeps_the_requested_fold_tolerance_in_the_narrow_pass`; M2 a full-turn slot
with an open fold: curve-identity station refuses; M3 a loop with a connector gap between `tau` and `tau+offset`
refuses for the off-support query and an equal on-support query; L2 the `_verdict` call site exercised through
`QueryTrim.verdict`; L9 the ANYmesher chart reproducer. Each is shown failing on 48d39a5 (the merged branch head)
with `-o pythonpath=` and an explicit `PYTHONPATH`.

## 6. Owner questions

1. C1 measure: world distance of the anchored halves at 1/2 within `tau` (chart-, query- and route-independent)?
   **Recommend yes.**
2. C4: bind the authored curve for reversed CIC paths and hull both evaluators' published outputs? **Recommend yes.**
3. M2: refuse an unenclosable `both_sine` fold on the unbound routes too (fail closed), subject to the measured
   no-change on ordinary inputs? **Recommend yes**, with the fallback stated in section 4. (Design review L-7: the
   remaining risk is a non-identity transform or a node strictly inside a `both_sine` chart; anchors at a node drop
   the node treatment, so split equal-radius tees stay enclosable.)
4. Unbound routes (G26-G28, curve identity) get C1 but not C2 (they decide no connector closure and answer only
   Boundary on fold loops)? **Recommend yes** as a documented limit.
5. C1 checks the authored halves only; the reversed copy's own published halves can jump by more than `tau` while
   the loop is admitted (sound: they are enclosed, but the published boundary is then open at `tau`). Accept?
   **Recommend yes.**

## 7. Design review (Opus, 2026-12-16, on 4ec0b31)

No High; Mediums M-A (curve identity under C4), M-B (closure at `tau` on every direct caller), M-C (C2 on unbound
routes) and Lows L-1..L-8 are folded in above (sections 2, 3, 6).

Re-review (Opus, on deeec9a): M-A, M-B, M-C resolved; the path-field provenance raised High-1 (definition
checksums and the planner canary golden), Medium-1 (plan codec) and Medium-2 (stale provenance under
`replace(path, curve=...)`). All three are removed by moving provenance to the domain and chart, keyed on the
alias object (section 3). Also adopted: a guard that refuses any non-Boundary answer of the unbound routes on a
loop holding a `both_sine` CIC, so the M-C limit fails closed if G27 ever decides fold charts; regression tests
for the M-C limit and for a clipped reversed CIC piece (binds its own curve, no refusal).

Third review (Opus, on 699d755): no High or Medium. Adopted Lows: L1 (the ownership argument above, plus a
regression: a reversed `both_sine` hole with an open authored fold refuses); L2 (editing `material_arrangement.py`
re-pins its planning source pins, routine); L3 (`_chain_loop` traverses a registered alias backwards as its
registered authored curve instead of a double reversal); L4 (when an r3 `parameter_source` is present, `_authored`
requires it to read the same authored curve, else `angular_loop_source`).

## 8. Codex review round 1 (GPT-6.3 Astra, on 47866e2)

1 High, 4 Medium, 1 Low; each reproduced first as a regression that fails on 47866e2:
* High: main's route (an arrangement retry, `contains_loop` on `"main"`) answered by float parity without C1. Now
  `_require_main_folds` requires C1 for a Cylinder loop holding a `both_sine` CIC; main's parity is otherwise kept
  and its connector closure stays a documented limit of that route.
* M2: the angular-window Exterior returned before the connector closure; it now requires C2 at the requested
  tolerance first (closed loops unchanged).
* M3: the bind cache ignored a changed r3 parameter source of a registered path; the snapshot carries it.
* M4: the arrangement re-made unsplit edges with `subcurve(0., 1.)`, losing the registered copy; an unsplit
  registered copy keeps its object.
* M5: double reversals dropped the copy's published output, and probes started on the copy; every registered copy
  keeps its published output (`alias`), and probes start on the authored curve (left side reversed when read
  backwards).
* Low (not changed): a reversed linear CIC near its branch transition is decided on the authored curve, which can
  differ from the re-rounded copy by more than the tolerance at ordinary scale. That is C4 by design; main refused
  every CIC loop bind, so this is no change against main.

## 9. Codex review round 2 (GPT-6.3 Astra, on ce1aad8)

Two High, four Medium, one Low. Fixed in the next commit, each with a regression that fails on ce1aad8:

* High 1 and 2: main's route now answers a loop holding a `both_sine` CIC, on any support (a Cone with equal radii
  too), only when its bound walk proves it closed at the requested tolerance (C1, C2: `require_closed`); a loop
  that does not bind refuses (typed). This supersedes the section 8 limit (main's connector closure).
* M6: `AngularLoop.require_closed` drops enclosures formed from a changed storage on refusal and cancellation (the
  `classify` discipline).
* M3: the float cycle probe and the float hole-ownership probe read the authored curve of a registered reversed copy
  or double reversal (`_probe_station`).
* L7: the bind snapshot records the direction of each registered path.

Open, owner decision (owner question 6): M4 (junction ordering jets read the arrangement copy) and M5 (an unsplit
forward CIC becomes `subcurve(0., 1.)`, whose anchors can differ in the last bit; a cycle that traverses it backwards
makes an unregistered reversal). Both extend C4 from the authored loop's own uses to every arrangement traversal.
Neither is a change against main (main read the copies on these paths too). Fixing them changes arrangement
topology inputs (ordering endpoints, edge curve objects), so it is result-changing beyond this gap and is left for
the owner: either C4 covers arrangement traversals (keep authored CIC objects through the arrangement, register
cycle reversals, resolve ordering endpoints through the registry), or C4 stays membership-only and these remain
documented limits. This is the third review round in which provenance gaps of this kind were found.

## 10. Closure on every route and angular support (owner decision 2026-12-16, Codex round 3)

Owner decision: option (b) for the round 3 High (register reversals on Cones too) and the round 3 Medium in the
same slice. The three-attempt count restarts for this contract.

**Contract (replaces the Boundary-only and main-route limits of sections 2, 8 and 9).** A loop holding a both_sine
CylinderIntersectionCurve is accepted by any route only when it is closed at the REQUESTED tolerance:

* by its bound walk (`AngularLoop.require_closed`: C1 and C2), when the stored-chart walk binds it; or
* when the walk does not bind it (`_LOOP_SPAN_UNBOUND`: full-turn Cylinders, Cones), by the world measure
  `require_world_closure`. C1 is the authored folds. C2 is every connector: the exact end of a path and the exact
  start of the next, read on authored curves, enclosed as chart-local boxes. Anchored CICs (left_square,
  right_square, both_sine) use `fold_ranges`; other CICs (`linear` interior pieces) use `_curve_station`; other curves
  use `_station_point`. A connector is accepted when `squared chart gap <= (1 - e) * band^2`, where e is the frame's
  metric error and band = tolerance - station error (as `require_closed`). The world distance d of a chart gap g
  obeys d^2 <= g^2/(1-e).

Proved open, undecided or not enclosable: typed refusal `angular_loop_closure`. The check lives in
`_require_main_folds(domain, loop, tolerance, chart)`.

**Provenance (C4) on every angular support.** `from_model` registers reversed CIC uses on partial and full-turn
Cylinders and on Cones (it was partial Cylinders only). `_chain_loop` and the probes use the registry on Cones too.
Other supports have none of these routes: every route predicate is restricted to Cylinder/Cone.

**Route x support matrix** (tests `test_matrix_*`, partial Cylinder / full-turn Cylinder / Cone, both orientations,
H1 open fold 1.24e-9 at 1e-9 and the tilted slot with a 5e-10 connector):

| Route | Check now | Supports |
|---|---|---|
| Main's route, `contains_loop` (forced retry) | `_require_main_folds` | all three |
| Standalone fallback G25-G28 (`_main_loop_answer`) | bound: `classify` closure; unbound: `_require_main_folds`, still Boundary-only answers | all three |
| Curve-identity shortcut (`_exact_station_membership`) | `_require_main_folds` (was C1 only) | Cylinders; never a Cone route (G14 carrier identity) |
| QueryTrim narrow pass | bound walk `require_closed` (section 8) | partial Cylinder; QueryTrim refuses the others |
| Angular-window Exterior | `classify` closure first | bound loops only |
| Generated cycles on main's route (`_float_cycle`) | `_require_main_folds` on every non-negligible cycle | all three |

**Not covered here.** On the R4-certificate route (`_r4_trim_certificate`, contexts on), generated cycles are
decided by the certificate's probe; their own closure is not checked by this slice. A cycle that traverses a trace
backwards reads the arrangement's reversed copy (the M5 limit, out of scope).

**Measured impact.** See the gap1 report: ordinary-scale battery, full suite against base_bdfb23b, and digests.

**Design review (Opus, 2026-12-16, on section 10 and its uncommitted code).** One High, two Medium, two Low.

* F1 High: a closed loop holding a `linear` CIC next to a both_sine one was refused ("a connector cannot be
  enclosed": `fold_ranges` covers anchored CICs only). Fixed (`_curve_station`), with regression
  `test_matrix_closed_loop_with_a_linear_piece_is_not_refused`; full-turn and Cone failed before the fix.
* F2 Medium: `(1+e)*gap <= tol^2` does not bound the world distance (it needs `gap <= (1-e)*tol^2`; the size is
  about e^2, near 1e-32 for binary64 frames, and nothing when e = 0). Fixed in `require_world_closure`. The same
  form in `_check_closure` and the `sqrt(1+e)` scales is pre-existing and open (owner question 7): changing it
  is result-changing at the band edge only.
* F3 Medium: registering reversals on full-turn Cylinders and Cones moves those faces' probes and clearance pieces
  onto the authored curve. That is not bit-identical by construction: measured by the digests, the full suite and
  the battery (gap1 report).
* F4 Low: the world measure now uses tolerance less the station error, as `require_closed`. F5 Low: the duplicate
  fold check was removed; world closure is not memoized (performance only).

**Codex review round 4 (GPT-6.3 Astra, on d4e854a; the one focused round for this slice).** It found 1 High,
2 Medium and 1 Low; both round 3 findings are resolved on their reported paths.

* M1 fixed: generated cycles are checked on every route without the R4 certificate, including admitted partial
  faces with contexts off (`_float_cycle`).
* M2 fixed: when main's station proof fails, the station falls back to the default route in its own frame.
  Before, the interval chart point reached main's float parity and raised an untyped `TypeError`. This was
  exposed once closed unbound loops passed the guard.
* Low fixed: `require_world_closure` gives each connector its own arithmetic budget (`_renewed`).
* High, open (owner question 8): reversed NON-CIC paths (a `LinePath.subcurve(1., 0.)` copy re-rounds its start,
  e.g. 5.8e-11 for a generator from 2**21 to 2**-34) are measured on the copy, not the authored curve. Fixing it
  (exact endpoint swap for lines, authored provenance for re-rounding reversals such as `EllipticArc`) changes
  ordinary reversed-line geometry, so it is result-changing beyond this slice.

Regressions: `test_generated_cycle_requires_closure_on_an_admitted_partial_face`,
`test_main_route_station_fallback_takes_the_default_route`, `test_world_closure_does_not_depend_on_subdivision`
(each fails on d4e854a). These fixes were not reviewed by Codex again; the owner allowed one round.

## 11. Every reversed path is decided on its authored curve (owner decision 2026-12-16, owner question 8)

The owner decided this in the slice after Codex round 4. The three-attempt count restarts for this contract.

**Contract.** On Cylinder and Cone faces, a path that `from_model` reverses is decided on its authored curve read
backwards, for every path type. This covers membership, closure, fold, probe and native-partial reads.

**Inventory of reversal copies and the readers that make decisions from them:**

| Path type | `subcurve(1., 0.)` | Now |
|---|---|---|
| LinePath | re-evaluates the start: `start + 1*(end - start)` can move it (2**21 -> 2**-34 gives 0) | `from_model` stores the exact reversal `LinePath(end, start)`, the authored segment itself; every reader reads authored geometry |
| EllipticArc | re-rounds the start angle `fl(s + w)` | registered (`register_reversal`, like a CIC) and read backwards: `_Span.reverse` maps t -> 1-t in `_enclose`, `alias_span` hulls the copy's published output; probes (`_curve_spans`, `_left_probe_segment`, `_probe_station`), world closure (`_path_end`), G26 spans (`_bindable_spans_state`) and `NativePartialLoop` (`_edge_error` with the direction reversed) |
| CylinderIntersectionCurve | re-anchors | registered (sections 3, 9, 10); G26/G27 now also reads the authored branch, its piece reversed |
| BezierPath | exact (controls reversed) | unchanged |
| LineRange | exact (rational domain) | unchanged |
| BezierQuadricCurve, QuadricIntersectionCurve | re-anchor | **limit, owner question 9**: `stored_geometry` has no snapshot for them, so the registry's in-place-change check (`_authored`) cannot hold. Their reversed copies are read as before. |

**Unchanged:**
* Other supports (Plane, NURBS) have none of these routes.
* Arrangement copies (`_chain_loop` reversals of arrangement edges, unsplit forward pieces, ordering jets): M4/M5, out of scope.
* `_registered_alias`, which keeps an unsplit registered copy in the arrangement, stays CIC-only (M5).

**Changed results (by construction):**
* A reversed LinePath use on a Cylinder or Cone face now has its exact authored end where `start + (end - start)`
  rounds away from `end`. Size: the two roundings of that sum. That is up to an ulp of the larger coordinate (for
  example 5.8e-11 at 2**21, or 2**-52 for start 1.75 and end -1.25 + 2**-52), and more in a massive cancellation.
  (Codex r5 Low corrected the earlier half-ulp claim.)
* A reversed EllipticArc's spans enclose the authored arc and the copy (the hull), never the copy alone.

Measured: digests, full suite and battery (gap1 report).

**Regressions:**
* `test_reversed_line_copy_is_the_authored_segment` (3 supports)
* `test_reversed_line_connector_is_decided_on_the_authored_segment` (open authored connector at 2**-35, closed
  copy)
* `test_reversed_arc_is_bound_on_the_authored_arc`
* `test_reversed_arc_span_reads_the_authored_arc_backwards`

All but the last fail on 1db5877.

**Design review (Opus, on c886a40).** One High, one Medium, three Low.

* F1 High fixed. `_far_record` read a reversed arc span's authored source forwards (its ends swapped). Such a span is now walked
  (`_far_record` returns None). Regression `test_reversed_arc_span_has_no_forward_far_record`, which fails on
  c886a40. Cost: reversed rim arcs lose far-run grouping (performance only).
* F2 Medium fixed. The QueryTrim float witness (`_float_span`) now guesses on the authored arc read backwards. Regression
  `test_reversed_arc_rim_point_keeps_the_boundary_answer` passes on c886a40 too (coverage: classify decided).
* F3 Low (limit): `witnessed` and the `_loop_pieces` fold-side order are further blockers to registering
  BezierQuadricCurve. Those classes are frozen, but their supports may hold mutable arrays.
* F4 Low (limit): probe pieces bind the authored arc without hulling the copy's published output (ulp level).
* F5 Low (changed results): `_chain_loop` registers EllipticArc double reversals. `_float_cycle` now passes a chart
  for faces whose only reversals are arcs. `_probe_station` reads the authored arc at 1/2, a few ulps from the copy.
  Two earlier tests now pick the CIC registry entries (the registry also holds arcs).

**Codex review round 5 (GPT-6.3 Astra, on b213b91; the one round for this slice).** One High, three Medium, one
Low.

* The round-4 M1, M2 and Low fixes are confirmed. The exact LinePath reversal, the EllipticArc span mapping and hull,
  the probes, G26-G28, NativePartialLoop, `_far_record` and the float guess are confirmed.
* M1 fixed (after the round): the projected (exact) spans kept the reversed copy's hull, a new conservative refusal.
  `alias_span` is now cleared there. Regression `test_projected_exact_spans_drop_the_reversed_copy` fails on b213b91.
* Low fixed: the LinePath displacement statement above.
* **Open, owner question 10.** Reversed copies still reach three more reader families:
  * High: main's float parity (`_contains_loop_main`) and the cylinder admission check read `path.curve`. Example:
    a reversed EllipticArc authored with start 2**-53 and sweep 1 (copy start fl(s+w) = 1) answers Boundary outside
    the authored sector on the forced main route.
  * Medium: original-boundary clipping, incidence, decomposition-seam admission and junctions
    (`_clip_intervals`, `curve_junctions`).
  * Medium: area and conservation quadrature (`area_loop`, `_float_material_cells`).

  None of these is an arrangement copy (M4/M5). Fixing them means resolving authored geometry in main's float
  route and in the arrangement's boundary predicates, which changes results there for reversed arcs and CICs.
  This is the first round under the section 11 contract.

## 12. Split and merge readiness (owner decision 2026-12-16)

The owner split owner question 10 (reversed copies in main's float parity, in clipping/incidence/junctions and in
area/conservation quadrature) into its own slice, to start after this branch merges. All three were measured as
pre-existing on main 6009337; none was found newly reachable through this branch.

After merging main 6009337 (a2696c2) the full suite found three regressions from c886a40: the native partial-loop
bind measured a reversed EllipticArc with a negated traversal direction. Fixed in e9e44b4 and 3be2ea7.

* **Changed against main:** an EllipticArc in a loop traversed against the native template is no longer certified by
  `NativePartialLoop` (`_edge_error` returns None, the caller falls back). On main the angular derivative and the
  sweep are both negated there, so the bound accepts the opposite semicircle at bind level (Codex High on e9e44b4).
  Admitting backward arc loops natively is a separate slice. Regression:
  `test_native_rim_error_separates_the_two_semicircles`.
* **Pre-existing limit:** a thin cylinder loop (h = 0.1, sector [0, pi]) with swapped rims can bind natively with
  boundary error 0.222 and then refuse membership instead of falling back (Codex Medium on 3be2ea7). Main 6009337
  gives the same class, error and message.

Measured on 3be2ea7: full suite 29 failed, 15052 passed. Against main's baseline (27 failed, 17eb99b lineage) five
ids differ, all in `test_planning_cancellation_process`; all five pass alone on the branch. Source pins 70/0 drifted.
Digests rings8 930925cb0953487d, pipes6 e3075f70e029fb9d, unchanged.

## 13. A reversed curve names its authored curve (owner question 10, option B, owner decision 2026-12-16)

Reversing an EllipticArc or a CylinderIntersectionCurve makes a re-rounded copy. Its start is `fl(s + w)` and its
far end `fl(fl(s + w) - w)`; on the tilted slot it is a re-anchored branch about 2e-13 away. Section 11 sent readers
back to the authored curve through a per-chart registry, one reader at a time. Three reader families still read the
copy (owner question 10). A first attempt (025193a) made the copy evaluate its authored curve. Codex review r1 found
two defect classes in it. Some decisions mixed stored-angle and authored reads, which can give a wrong answer. And
`fl(1 - t)` cannot resolve parameters near the copy's end. The owner chose option B.

**Contract (option B).**
* A reversed copy evaluates exactly as on main. Its stored fields, `evaluate`, `derivative`, `second_derivative`,
  `bounds` and its document are main's, bit for bit.
* `EllipticArc` and `CylinderIntersectionCurve` have a provenance field `reversal_of`: the curve this one reads
  backwards (t -> 1 - t), or None. This field replaces section 11's per-chart registry.
* Three reader families decide on the authored curve, each in its own terms: F1 main's float parity and the
  cylinder admission, F2 clipping, junctions, incidence and seam admission, and F3 the area and conservation
  quadrature.
* No other reader changes.

**Representation.**
* `subcurve(lower, upper)` returns main's stored piece. A backward piece (`upper < lower`) reads the forward piece
  `subcurve(upper, lower)` backwards, which is the curve itself for `1 .. 0`. A forward piece of a reversed curve
  reads the reflected piece of its source, `source.subcurve(1 - upper, 1 - lower)`, backwards. The reflection must
  be exact: `1 - t` must be representable at both ends.
* The provenance is normalized onto the authored curve (Codex B r1 L2), so a chain is at most two deep however
  often a curve is reversed. A curve that reads its authored curve backwards holds that curve in `reversal_of`. A
  curve that reads it forwards (a double reversal, which keeps main's re-re-rounded fields) holds the authored
  curve's reversal. `authored_reading(curve)` returns the authored curve and the direction.
* Construction enforces the traversal invariant (Codex r1 M1). The type and carrier must match the source, the
  sweeps must have opposite signs, and the exact stored end angles must match the source's swapped ends within a
  rounding slack of `2**-44 (1 + |angles|)`. On a branch, the regularized (square or sine) ends must match swapped.
  `replace(arc, reversal_of=arc)` and a copy with an edited angle are refused.
* A piece whose reflection is not exact is main's copy without provenance, read on its stored geometry as on main.
  Examples: `copy.subcurve(2**-55, 1.)`, where `fl(1 - 2**-55)` is 1, on a both_sine branch (Codex r1 H3) and on a
  linear branch (B r1 M1).
* The carrier of an EllipticArc subclass is the ellipse's (B r1 L1).
* `reversal_of` takes part in equality, hashing, the definition checksum (`omit_none`, so a forward curve's
  checksum is unchanged), the bind snapshot (`stored_geometry`) and both planning codecs. Arrangement shortcuts
  skip it.
* Transformations transform the source.

**Readers.**
* Section 11's loop readers (`_registered`, `_authored`; spans, probes, closure, NativePartialLoop) resolve the
  chain instead of the chart registry. Retired: `register_reversal`, the chart's `_reversals` dict,
  `_register_reversals`, and the `_chain_loop` double-reversal bookkeeping. `_probe_station` and
  `_registered_alias` keep main's gating by the domain's own reversals. An R3 parameter source (the model's curve,
  which may itself be a reversal) must read the same authored curve, in the direction its anchors state (B r1 M2).
  `station_uv` and `_Span.bind` read the
  stored fields, as on main, so a station and its publication error are always on the same curve (Codex r1 H1-H3).
* F1. On a Cylinder or Cone support, main's float ray parity reads each reversed path through a reader-local
  backward view, `BackwardReading(authored)`. Its roots, points and tangents are the authored curve's. It has no
  stored angles, so a reader of them fails instead of mixing two curves. `plane_roots` and `point_parameters` of a
  view are the authored curve's, reflected. A reflected root is refused when its point misses the authored contact
  by more than the tolerance in world distance (Codex r1 H4). The whole displacement is measured, not its normal
  component (B r1 H1). The reflected root must also lie within the scalar band of the plane (B r2 M1). Both checks
  are exact rational comparisons on the binary64 (or float32) values of the points, normal, offset and tolerance:
  |d|^2 |n|^2 <= tol^2 and |n.p - offset| <= tol, with no rounded difference, division, norm or dot product (B r2 L1,
  B r3 M1, M2, L1). A non-finite value is not near. `_cylinder_loop_admitted` takes a reversed arc's stations on the
  authored arc at the exact
  parameters 1, 1/2 and 0, with its direction reversed.
* F2. `curve_junctions` and `point_parameters` decide a reversed curve on its authored curve. Main's answer on the
  copy is kept, bit for bit, when it is the authored answer: the same number of contacts, each within the tolerance
  of the authored contact. Otherwise the authored contacts are returned, reflected onto the copy. Each returned
  contact must identify an authored contact, otherwise the predicate refuses (H4: the contact at 2**-55 reflects to
  the copy's end, 7.45e-9 away). Identifying means two things. Each curve's point is within the tolerance of the
  authored curve's point (B r2 H2). And the predicate holds on the returned parameters: for `point_parameters` the
  distance to the query point, for `curve_junctions` the distance between the two curves' points (B r1 H2). Every
  such distance is compared exactly, |p - q|^2 <= tol^2 in rationals (B r3 L2: an underflowing norm; B r3 L3: a
  float32 tolerance). Main's
  answer is kept only when it identifies the authored contacts in this sense (B r2 H1: main's copy answer lay 1.5
  tolerances from the query). This covers `_clip_intervals`, incidence and seam admission.
* F3. On a Cylinder or Cone support, a reversed path contributes the negated Green integral of its authored curve
  (`_integrate_loop`, `orient`). The other paths are summed as before.

**Changed results** (only where a reversed arc or branch is decided on its authored curve):
* F1: main's forced float parity and the G25 float answer near a reversed curve's end. On the Codex r5 face, a
  point 2**-30 + 2**-54 outside the authored start is no longer Boundary.
* F2: a junction or point incidence within tolerance of the copy but not of the authored curve is dropped, and the
  reverse case is added. A contact whose reflection misses becomes a typed refusal.
* F3: the area of a loop or cycle with reversed paths is measured on the authored curves (6.9e-18 on the tilted
  slot).
* Section 11's loop readers now resolve every reversed EllipticArc or CylinderIntersectionCurve, not only those
  registered by `from_model` and `_chain_loop`. This also covers the arrangement's backward edges and pieces.
* The definition checksum of a reversed curve now includes its source.

Measured: see the PR (corpus digests, paired full suite).

**Limits and open follow-ups.**
* **Open (follow-up):** the authored-geometry contract for reversed paths off these three families, which
  includes every non-intersection path family. About 45 modules read the stored angles (support construction,
  display, generated events, the stored-chart station and published-output models). They read the copy as on
  main.
* The document schema has no record for `reversal_of` (owner question 11). A reversed curve is written with its
  stored fields and reads back without provenance.
* A piece with an unfaithful reflection (above) has no provenance.
* BezierQuadricCurve and QuadricIntersectionCurve are unchanged (owner question 9). LinePath, BezierPath and
  LineRange reversals are exact.
* `_cylinder_loop_admitted` now reads the authored arc, but no verdict difference was found on the r5 face. Its
  regression checks which curve it reads.

**Codex review of option B, round 1 (GPT-6.3 Astra, high, on 67d0369).** Two High, two Medium and two Low
findings, all reproduced and all fixed in the next commit. Each has a regression that fails on 67d0369.
* H1: `test_reflected_plane_root_is_checked_in_world_distance` and
  `test_forced_parity_keeps_the_boundary_of_a_wide_reversed_arc[True]` (the reversed orientation had answered
  Outside where main answers Boundary).
* H2: `test_reflected_contacts_satisfy_the_tolerance_on_the_returned_parameters`.
* M1: `test_a_linear_piece_with_an_inexact_reflection_has_no_provenance`.
* M2: `test_a_reversed_model_curve_keeps_its_r3_source_identity`.
* L1: `test_a_subclass_arc_reverses`.
* L2: `test_repeated_reversal_keeps_a_short_chain`.

**Codex review of option B, round 2 (on 28e0d7d).** The six round-1 reproducers are fixed. It found two High,
one Medium and one Low, all on the tolerance contract of reflected answers, and all fixed in the next commit. Each
has a regression that fails on 28e0d7d:
* H1 (main's answer kept without the predicate check):
  `test_main_answer_on_a_reversed_arc_is_kept_only_within_the_tolerance`.
* H2 (two reflected curves agreeing away from the authored contact):
  `test_two_reversed_curves_meet_at_their_authored_contact`.
* M1 (plane residual): `test_reflected_plane_root_lies_on_the_plane`.
* L1 (an underflowing normal norm): `test_reflected_plane_root_of_a_tiny_normal`.

**Codex review of option B, round 3 (on 1c6774f).** The four round-2 reproducers are fixed. It found two Medium
and three Low, all one class: float rounding inside the contract checks (a dot product far from the origin, a
float32 offset, a band rounded up by two divisions, a norm that underflows, a float32 tolerance). The class fix
makes every contract check an exact rational comparison. Each has a regression that fails on 1c6774f:
* M1: `test_reflected_plane_root_far_from_the_origin_lies_on_the_plane`.
* M2: `test_reflected_plane_root_with_a_float32_offset_lies_on_the_plane`.
* L1: `test_reflected_plane_root_stays_within_the_exact_world_band`.
* L2: `test_contacts_far_below_the_float_range_of_a_norm_are_decided_exactly`.
* L3: `test_a_float32_tolerance_is_compared_exactly`.

**Codex review of option B, round 4 (on 9a1f7a3), and contract A (owner decision 2026-12-16).** The round-3
reproducers are fixed. It found three Medium and one Low on how the exact checks read their inputs: an int above
2**53 or a Fraction query was rounded to binary64, a Fraction tolerance with NumPy int64 parts overflowed, and a
non-finite tolerance or a malformed point raised a raw Python error. Main rounds every input to binary64 on
ordinary curves (measured on a line: an int offset 2**53+1 is accepted, a Fraction query is rounded, a NaN
tolerance gives no root, an infinite one every root). The owner chose contract A: a reversed curve's checks are
exact on the same binary64-rounded inputs main computes with (int, Fraction and NumPy numbers rounded once with
`float`), main's candidate search on a reversed curve runs on the binary64 tolerance, and a reversed curve refuses
a non-finite tolerance and a query point or plane that is not three finite coordinates (GeometryError). Ordinary
curves keep main's handling bit for bit. Regressions that fail on 9a1f7a3:
`test_a_fraction_tolerance_with_numpy_parts_is_rounded_to_binary64` (M3),
`test_a_non_finite_tolerance_on_a_reversed_curve_refuses[nan|inf|-inf]` and
`test_a_malformed_point_on_a_reversed_curve_refuses` (Low). `test_contract_inputs_are_the_binary64_values_main_computes_with`
records M1 and M2 as the contract.

**Codex re-check of contract A, round 5 (on 15e7b82).** M3 and the non-finite tolerance are fixed; no new
regression. One Medium and one Low completed contract A: a backward view's plane search ran on the caller's raw
normal and offset (an unsigned offset overflowed and lost the root, a float16 normal underflowed into a false
coincidence), and a non-finite point or a (1, 3) normal raised a raw Python error. The view now hands the authored
search the binary64 normal, offset and tolerance, and a query point or normal that is not three finite binary64
coordinates, or an offset that is not a finite number, refuses (GeometryError). Regressions that fail on 15e7b82:
`test_a_reflected_plane_search_runs_on_the_binary64_plane`,
`test_a_non_finite_or_malformed_point_on_a_reversed_curve_refuses`, `test_a_malformed_plane_on_a_reversed_view_refuses`.

**Codex re-check, round 6 (on 8b6d035).** The round-5 findings are fixed. A Medium (a complex normal lost its
imaginary NaN in the binary64 conversion and answered) and a Low (a text tolerance raised ValueError) were one more
case of the same class, so every input of a reversed curve now passes one gate, `_real_binary64`: real numbers only
(bool, int, float, Fraction, NumPy reals), rounded once to binary64 with warnings and floating-point errors raised,
finite and of the expected shape; anything else refuses with GeometryError. Regression that fails on 8b6d035:
`test_every_reversed_curve_input_is_a_finite_real` (complex, NumPy complex, text, None, ragged, an int beyond the
binary64 range; NaN already refused); `test_real_inputs_of_every_kind_are_accepted_on_a_reversed_curve` guards the
accepted kinds.

**Codex re-check, round 7 (on 71be8e7), and owner decision 141 (2026-12-16): a strict allowlist.** Two Medium: a
NumPy masked array lost its mask in the gate and answered from the hidden value, and a `timedelta64` (a NumPy
integer subclass; NaT too) passed as a number. The gate is now an allowlist: an exact Python bool, int, float or
Fraction; a NumPy scalar of dtype kind bool, integer or floating (by kind, so timedelta and datetime refuse); a
plain `np.ndarray` (exact type, never a subclass) of such a dtype; or a tuple or list of allowed numbers. Anything
else refuses with GeometryError. Regressions that fail on d480599:
`test_a_scalar_outside_the_allowlist_refuses_on_a_reversed_curve` (masked) and
`test_a_point_outside_the_allowlist_refuses_on_a_reversed_curve` (masked, object array, timedelta in a tuple).
`test_what_the_mesher_passes_stays_accepted_on_a_reversed_curve` confirms that what the mesher passes (Python float
and int, NumPy float64 scalars and arrays, tuples and lists of them) is answered as the binary64 values.

**Codex re-check, round 8 (on d95464b).** The round-7 defects are fixed. One Medium: the allowlist admitted a
foreign object (a `weakref.proxy` of a float64 subclass passed `isinstance(np.generic)`; a metaclass claiming
equality with `float` passed `type(x) in (...)`). The allowlist now compares exact types by identity
(`type(x) is T`) against an explicit list: Python bool, int, float, Fraction and the NumPy bool, integer and
floating scalar types; a plain array's dtype type must be one of them. Two Low: `curve_junctions` on a reader-local
backward view now passes the same input gate, and the mesher-input test now requires answers (it fails when the
gate refuses everything). Regressions that fail on d95464b: `test_a_foreign_number_refuses_on_a_reversed_curve`,
`test_junctions_on_a_backward_view_use_the_same_input_gate`; `test_the_mesher_inputs_get_answers_on_a_reversed_curve`
guards the accepted inputs.

**Codex re-check, round 9 (on cd289d9).** The round-8 findings are fixed. One Medium and one Low were paths
outside the gate: `plane_roots` on a reversed copy (not a backward view), and the public junction helpers
`line_curve_junctions`, `ellipse_curve_junctions` and `ellipse_on_branch_supports` called directly. Every public
predicate of `arrangement_geometry` that takes a curve now passes the gate when any of its curves is reversed (a
backward view or a curve with `reversal_of`); a reversed copy's plane search then runs on the binary64 normal,
offset and tolerance and otherwise evaluates as on main. Regressions that fail on cd289d9:
`test_plane_roots_on_a_reversed_copy_gates_its_inputs`, `test_the_junction_helpers_gate_a_reversed_curve`.

**Codex re-check, round 10 (on 31c1a2d).** The round-9 findings are fixed. One Medium: the round-9 gate on a
reversed copy's `plane_roots` handed main converted values, and `astype(float)` of a negatively strided float64
normal made a contiguous copy on which main's dot product rounded differently and lost a root; a Low: an int
tolerance above 2**53 was rounded. On a reversed copy and in the public junction helpers the gate now only
validates, and main runs on the caller's own values, so a reversed copy computes exactly as on main (option B).
The binary64 rewrite stays where contract A decides it: the reflected-answer checks, the backward view's search,
and the F2 decisions of `point_parameters` and `curve_junctions`. A second Low: the gate now recognises a backward
view by isinstance, so a subclass passes it. Regressions that fail on 31c1a2d:
`test_plane_roots_on_a_reversed_copy_computes_as_main[strided]` and `[huge-int-tolerance]`,
`test_a_backward_view_subclass_passes_the_gate`.

The two `test_decision_sites` failures new on the branch (71be8e7 against main 0cbea47) came from the wrapper:
main's endpoint-identity tolerance compare moved into `_point_parameters_main`, and the inventory anchor B3
(`tools/decision_audit.py`) now follows it.

**Regressions** (`tests/test_reversed_curve_source.py`). These fail on main 64a89eb:
* F1: `test_main_float_parity_reads_the_authored_arc[True]`, `test_cylinder_admission_reads_the_authored_arc[True]`.
* F2: `test_junctions_on_a_reversed_arc_read_the_authored_arc[-T+s/2]`,
  `test_clipping_a_trace_agrees_in_both_orientations[-T+s/2]`,
  `test_point_on_a_reversed_arc_is_decided_on_the_authored_arc`.
* F3: `test_area_of_a_reversed_branch_loop_is_the_negated_area`.
* Representation (no such field on main): the provenance, piece, branch, M1, H3 and codec tests.

These pass on main and guard the contract: the other orientation of each F test, and
`test_reflected_contact_that_misses_refuses` (H4). `test_reversed_arc_document_is_unchanged` records the schema
limit.
