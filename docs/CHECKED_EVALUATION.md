# Checked evaluation of intersection curves (contract C)

Owner decisions 184 and 185 (2026-12-20). Module: `anygeometry.checked_evaluation`.

`curve.evaluate_checked(t, tolerance)` exists on `CylinderIntersectionCurve`,
`QuadricIntersectionCurve` and `BezierQuadricCurve`. It returns exactly what
`curve.evaluate(t)` returns (an owned copy, equal bit for bit, same shape, scalar or array `t`; the three library classes only, not subclasses), but only after
every returned point has been checked directly against the curve's stored data. A point that
fails or cannot be decided raises `CheckedEvaluationRefusal` (a `GeometryError`) with `reason`,
`parameter`, `point`, `tolerance`, `reach` and an informative `measured` distance. An invalid
tolerance, a subclass or another curve type raises a plain `GeometryError`; an error `evaluate()` itself
raises for a parameter (for example `OverflowError` for `10**1000`) propagates unchanged.

`evaluate()` was not changed by this call. It is still used for planning and everywhere else; this slice only
adds the checked call (using it where points leave the kernel is a later slice).

## What is promised

For each point `p` handed out:

1. `p` is within `tolerance` of the first support and within `tolerance` of the second support
   (Euclidean distance to the support surface given by the stored binary64 data, read as exact
   rationals). A support here is the unbounded carrier surface: the zero set of the quadric
   (a cylinder or cone without its length limits), or a Bezier wall over its directrix
   parameters `[0, 1]` extruded without bound along its direction.
2. `p` is on this curve's branch piece in the sense of decision 185: within `reach` of a point of
   the exact branch over the curve's stored chart, where
   - `reach = 4*sqrt(r_small*tolerance)` on a fold chart (parameterization other than
     `'linear'`), `r_small` the smallest radius of the two supports;
   - `reach = tolerance` on a linear chart, or when neither support has a radius.

   A point of the other branch is refused (unless the two branches are closer than `reach`).

Reasons: `first_support` / `second_support` (proved more than `tolerance` away; only on curves
without a transform), `undecided_first_support` / `undecided_second_support` (not shown within
`tolerance`, not proved beyond; also a Bezier wall with no witness found), `branch_piece` (no
point of the piece found within `reach`; not a proof that the point is off), `undecidable` (an
exact step overflowed or ran out of budget), `nonsymmetric_support` (a support stored with a
nonsymmetric matrix: the stored plan expands it as if symmetric, so the stored curve is not the
supports' intersection; refused as in the member-support certificate), `nonfinite`.

"The exact branch over the stored chart" is the branch defined by the stored ruling data read
exactly (for two cylinders: the first cylinder's axis, radial direction and their float cross
product), with the second support's exact equation, over the exact chart interval
`[start, start + sweep]`, for a Bezier wall intersected with its directrix domain `[0, 1]`.
Rounding in the stored ruling rows can put that branch a few ulps of the radius away from the
exact intersection of the two support surfaces; the support distances in item 1 are checked
against the surfaces themselves.

## What is not promised

- **Nothing between checked points.** A chord, mesh edge or any curve point at a parameter that
  was not passed to `evaluate_checked` is not covered.
- Nothing about `evaluate()`. Until December 2026 `QuadricIntersectionCurve.evaluate` returned points far off
  the supports (hundreds of units and more in the rotated sample and the adversarial family) where a fold lies on
  the base curve of the first support. That is corrected apart from the limits in
  [quadric intersections](QUADRIC_INTERSECTIONS.md), and no point of the samples below is off a support any
  more; that is a measurement, not a promise. `evaluate_checked` refuses such a point; it does not repair it.
- Past a fold, "on the branch piece" means within `4*sqrt(r_small*tolerance)`, not within
  `tolerance` (the float fold anchor is not the exact fold).

## The existing certificates are exact-curve statements

`roots_on` of `QuadricIntersectionCurve` and `BezierQuadricCurve`, and the member-support
certificate (`r4_legacy_member_support`), prove statements about the exact curve (the exact
branch over the stored chart), not about the float points `evaluate()` returns. Their docstrings
now say so. Only `evaluate_checked` makes a numerical promise about handed-out points.

## How it is decided

- **Quadric supports** (cylinder, cone, plane, extruded ellipse): pass when
  `|Q(p)| + |M| tol^2 <= tol |grad Q(p)|` for `Q(y) = y'My + 2l'y + c` (`|M|` the row-sum norm),
  fail when `|Q(p)| - |M| tol^2 > tol |grad Q(p)|`. A float filter with a forward-error
  allowance decides first; exact rational arithmetic decides the rest; a point in the band
  between pass and fail is refused.
- **Bezier extrusion support**: a float Newton witness `(t*, s*)` is checked exactly,
  `|p - P(t*) - s* D| <= tol`. Finding no witness is a refusal (not a proof that `p` is off).
- **Branch piece**: a cheap float bound first (identity transform, nonlinear second support:
  the root along the ruling through `p`'s nearest ruling point, linearised with a margin), then
  a proved upper bound from interval enclosures of exact branch points at parameters inside the
  chart (`p`'s own ruling parameter, Newton corrections, the chart ends).
- **Affine images**: `p` is pulled back exactly; `tolerance` and `reach` are divided by an upper
  bound of the largest singular value of the linear part (conservative).

The float filters' error allowances are running error bounds (`64 eps` times the same expression
in absolute values), argued in the code but not machine-checked; the branch-piece filter assumes
`math.cos` and `math.sin` are within one ulp.

## Measured (contract-C sample sets, 16 parameters per curve)

`py -3.14 tools/checked_evaluation_samples.py SET`. Same counts as the measurement
(geometry-programme `contract-c-probe/RESULT.md`):

| Set | points | refused at 1e-10 | refused at 1e-12 |
|---|---|---|---|
| ordinary | 43648 | 0 | 0 |
| placed | 12896 | 0 | 0 |
| walls | 3200 | 0 | 32 (16 curves), `branch_piece` |
| rotated | 25200 | 0 (502 off a support before the evaluator fix) | 0 (584) |
| adversarial | 2656 | 0 (123 off a support before the evaluator fix) | 0 (145) |

Every accepted value equals `evaluate(t)` bit for bit. The adversarial set had 1888 points in the
measurement; since PR 86 the cylinder-pair builder also builds 48 curves (8 joints) it refused
before, adding 768 points, all accepted.

## Cost (known limit, owner decision 188)

The curve's exact data (support forms, ruling rows) is built once per call, about 0.3-0.4 ms on
ordinary joints, and is not cached (no module state, owner decision 188): the planner's callable
manifest reaches this module through the curve methods and declines qualified planning when
module state holds a lock or cached curves. Measured on ordinary joints at 1e-10 (16 parameters
per curve, shared machine, not a quiet run): scalar calls median 455 us per point (with the
removed per-curve cache it was 45-48 us); in one array call of 16 the mean is about 360 us per
point, dominated by the few fold-end points that need the exact interval test (about 1 ms each).

**Callers must pass all parameters of an edge in one call** (an array), so one build serves all
of them; the hand-out slice (S2) does so. A cheaper per-call build is a separate later slice.

## Known limit

Tall or wide Bezier walls against a pipe at `tolerance=1e-12`: `reach` is still too small at
some fold-end points, which are refused as `branch_piece` although they are within `tolerance`
of both supports (32 points on 16 curves of the wall sample). At `1e-10` all wall points pass.
