# Partial loops: fold continuity and loop closure (design, GAP1 rework)

Status: design for review (2026-12-16). Supersedes the "Final design of the fold-continuity check" section of
`PARTIAL_LOOP_CERTIFICATION.md` and answers its open findings H1, M1, M2, M3, L1, L2 and the ANYmesher L9
regression. Base: branch `claude/partial-loops-20261215` merged with `origin/main` c328fff. Owner choice: design
first; exact authored anchors preserved through orientation reversal; one per-loop contract in every pass and
fallback.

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
`fold_ranges([1/2, 1/2+2^-100], meeting=True)`) are proved within world distance `tau` (exact interval enclosure,
squared comparison). Proved farther: typed refusal `angular_loop_closure` ("both_sine halves cannot meet within the
band"). Not enclosable (`fold_ranges` refuses: node-treated chart, non-identity transform, evaluator-rejected
anchors, undecided radicand sign): typed refusal `angular_loop_closure` ("both_sine halves cannot be enclosed at
1/2"). The measure is the world distance of the curve's own points: no chart lift, no radial-error subtraction, no
query offset, no station error. It therefore does not depend on the chart, the query, the pass or the route.
(Change from the current code: the projected / radial-reduced measures of `_check_fold_continuity` are replaced by
this one measure; on a native carrier both points lie on the support up to the anchor residual, so the measures
differ by at most that residual.)

**C2 (connector closure).** Unchanged measure (`_check_closure`: projected for point queries, radial-reduced
otherwise), but always decided at the requested tolerance `tau`, never at a query-widened or narrowed band.

**C3 (loop closed at `tau`).** A loop is closed at `tau` iff every connector satisfies C2 and every `both_sine` CIC
span of the loop satisfies C1. Every decision on a loop at requested tolerance `tau` first requires the loop closed
at `tau` (memoized per loop, `tau` and measure). Walk bands are free to differ from `tau` (wide `tau+offset`,
narrow `tau-offset`); they decide Boundary/clearance only.

**C4 (authored anchors).** A loop path that is the reversal of an authored CIC binds the authored curve traversed
backwards (span parameter `t` reads the authored curve at `1-t`); its enclosure also hulls the published output of
the reversed copy (both evaluators' outputs are enclosed, decision 26 read conservatively). C1 is evaluated on the
authored curve. Forward and reversed uses of one edge therefore have the same exact curve and the same C1 verdict.

What is certified: Interior / Exterior / Boundary of a query against the hulled exact authored boundary (exact
branch hulled with the published output), for loops closed at `tau`. What is typed-refused: an open loop at `tau`
(C1/C2), an unenclosable fold, everything refused today.

## 3. Mechanism

**Reversal provenance (C4).** `ArrangementPath` gets one field, `reversal_of` (default `None`, kw-only,
`compare=False, hash=False, repr=False, metadata={"definition": False}`, the pattern of `event`): the curve `X` with
`path.curve == X.subcurve(1., 0.)`. Set only where a path is built that way for a CIC: `MaterialDomain.from_model`
(reversed uses; only on partial `Cylinder` supports, the only charts where CIC spans bind, so full-turn domains and
every non-CIC path keep `None` and stay bit-identical, including planning qualification), and `_chain_loop`
(arrangement cycles). `r3.bound_path` propagates it like `event`. A new helper
`r4_angular_loop._authored(path) -> (curve, reversed)` returns `(X, True)` only if `type(X) is type(path.curve) is
CIC` and `stored_geometry(X.subcurve(1., 0.)) == stored_geometry(path.curve)` (bitwise; recomputed, so a stale
or substituted field is ignored and the path's own curve is the authored one, as for every path without provenance).
The bind snapshot (`_snapshot`) includes the `reversal_of` curves, so an in-place change of the authored curve is a
stale bind.

**Span reversal.** `_Span` gets `reverse: bool = False` and `alias: object = None` (the reversed copy, for its
published output). Only `kind == "cylinder_branch"` uses them, in `_cylinder_box`: exact branch and authored published
range over `1 - t`, alias published range over `t`, hulled. The walk, the end/connector code and `witnessed` keep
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
   no-change on ordinary inputs? **Recommend yes**, with the fallback stated in section 4.
