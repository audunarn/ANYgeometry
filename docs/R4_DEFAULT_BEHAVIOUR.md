# R4: default behaviour on main

Status: living document, written 2026-12-17 against `main` `f52f1bf` (pull request 79,
local approximation clearance) on top of `00f4062` (pull request 78, owner decisions 150
and 151), which added the ordinary-joint answers below. Before `00f4062`, main refused
those joints. This is the one place the other documents point to
for R4 default behaviour.

## What R4 is

R4 (pull requests 70-77, merged 2026-12-15 and 2026-12-16) adds certified decisions for
cylinder and cone faces: trim membership, angular patches, stored ruling joins and
source-station identity. The full R4 routes are opt-in context managers, off by
default:

- `anygeometry.r4_trim_membership.experimental_trim_membership()`
- `anygeometry.r4_angular_patch.experimental_angular_patch()`
- `anygeometry.r4_stored_ruling_join.experimental_stored_ruling_join()`
- `anygeometry.r3_source_stations.experimental_source_station_identity()`
- `anygeometry.r4_legacy_plane_cylinder.experimental_sector_endpoint_incidence()` (PR 71)

These names are not exported from the `anygeometry` package root. Below, "every opt-in off"
means that none of angular patch, trim membership and sector endpoint incidence is active;
"an opt-in on" means that at least one of them is.

## Default answers that changed

R4 is not switched on as a whole, but some default answers changed with it (owner
decisions 111 and 112):

- Projection and `face_contains_uv` on cylinder and cone faces use the certified
  route by default where it applies (decision 112); some cases still take other
  routes. Points within the tolerance band near a
  boundary can get a different answer than before R4.
- Some inputs are refused when the intersections are planned. Most ordinary joints
  answer again with every opt-in off (next section); the limits are listed there.

Default cone and cylinder projection measured about 6-8 times slower than before R4
(about 0.65-0.71 ms per call against about 0.1 ms, on the PR 75 benchmark; the tests do not
check timings), after PR 75 made it 4.7-7 times
faster than at the PR 70 merge (owner decision 131: merge and document the slowdown).

## Ordinary joints

### With every opt-in off

Where an R4 support certificate refuses a plane/cylinder or cylinder/cylinder pair,
ANYgeometry publishes the record that the pre-R4 route gives for that pair, but only in
these cases (`anygeometry/r4_unproved_answer.py`):

- the certificate found no exact contact for the one contact the record publishes
  (reasons `isolated_correspondence`, `ruling_count` or `record_count`, each with
  "published 1, exact 0"), or the exact parallel verdict is a radial or axial gap within
  the tolerance; **and** the record is a single point or a single ruling of nonzero length,
  and that point, or both ends of the ruling, lie within the tolerance of both stored
  supports. "Within the tolerance" is decided on an exact upper bound of the distance (to
  the plane through its exact normal; for the cylinder with its frame drift, height range
  and angular window). Points between the two ends of a ruling are not checked separately;
- or the cylinder pair runs a descending full turn. This fallback was already on
  `f239304` (decision 111) and has no nearness check; it refuses only under an R4 context
  (angular patch or trim membership).

**These answers are tolerance-based, not proved.** Code that needs a proof must call the
certificate itself. Inside `anygeometry.runtime_diagnostics.collect_runtime_diagnostics()`
each such answer increments the counter `r4_unproved_main_answers`.

Also with every opt-in off, as before R4:

- there is no plane/cylinder seam precondition in the face/face query or in planning;
- where the angular outgoing order at a tangent junction cannot separate the rays
  (`TrimMembershipRefusal`, predicate `outgoing_order`), the pre-R4 order decides it.
  A cone apex junction that mixes regular and collapsed endpoints still refuses;
- input-range code `B2` does not apply its lower bound of 2^-64 to coordinates (a
  coordinate such as `-2.25e-33` is rounding residue of a zero). Lengths and the tolerance
  keep both bounds, and coordinates keep the upper bound.

Nonparallel cylinder pairs (owner decision 187): with every opt-in off, a `node_identity` refusal
is retried with the cylinders swapped; if that order certifies, its record is published (its curves
are parameterised on the second cylinder), otherwise the refusal stands. Batch planning also answers
a near-miss mitre that passes the scale, axis-angle and residual gates with a two-ellipse support,
within `tolerance*|a1 x a2|` of both cylinders, clipped to both faces. With an opt-in on, both
refusals stand.

Every other refusal stands.

Typical joints that answer again: a plate tangent to a pipe, a plate centred on a pipe's
sector seam, touching pipes (side by side or end to end), and the node of equal pipes.
Pipes across a real gap (1e-8 or 1e-6) are not joined, and coaxial pipes whose radii are
equal only within tolerance (1 against 1+1e-10 or 1+1e-12) still refuse.

`tests/test_ordinary_joint_answers.py` runs 105 pipe, plate and cone joints at 4, 8 and
12 segments through planning and, where planning answers, applying. 98 of them give the
face, edge and vertex counts that `a9698fc` (the test's pre-R4 baseline) gave. One answers differently from `a9698fc`: a branch pipe of
radius 0.3 at offset 0.5 and exactly 90 degrees on 4-segment pipes gives 13 faces, 36 edges
and 40 vertices (one face with one hole), where `a9698fc` split the pipe face around the
branch into 18 faces, 49 edges and 56 vertices. The other 6 refuse (next section but one).

### With an opt-in on

Behaviour is that of `f239304`: the certificate refusals, the seam precondition and the
full input range apply. As on `f239304`, the descending-full-turn fallback still applies
under sector endpoint incidence alone. The single-pair `query_intersection` never applies the sector
endpoint incidence convention, on any path; when the caller has opted in, it keeps main's
refusals as well.

### Known limits (owner decision 150)

- Six 12-segment pipe joints still refuse with `cut_not_inside_a_piece`: branch radius 0.5
  at 90 degrees (exact and rounded axis), 60, 45 and 30 degrees, and an offset branch
  (radius 0.3, offset 0.2, exact 90 degrees). The pre-R4 record ends a curve at a fold about
  1e-16 rad beyond the stored window and leaves material of the other branch uncovered, so
  it is not the answer of the pair with its windows widened by their rounding.
- On a cylinder with a partial angular window, the nearness bound allows for libm `cos` and
  `sin` errors of about `radius * 2^-51`. Where the tolerance is not much larger than that
  (for example radius 2^18 and tolerance 1e-10), a contact that main answered before R4 can
  be refused (not every such contact: the allowance is zero where the angle used is zero).

### Tests whose expectations changed

The owner accepted these changes (decision 150). Each test still expects the refusal under
an R4 context and now expects the answer with every opt-in off:

- a plate tangent to a pipe: a plate 2^-55 clear of the pipe answers one tangent ruling; a
  plate 2^-55 into it (two exact rulings) still refuses;
- a plate centred on a pipe's sector seam, including a fin at a strip's window end; with
  every opt-in off the single-pair query now classifies the sector faces that `f239304`
  left `UNCLASSIFIED` as `CROSS`;
- touching pipes side by side (a radial gap of 2^-40 gives one segment) and end to end (an
  axial gap of 2^-40 joins);
- three `B2` tests in `tests/test_r4_input_range.py`, for the coordinate floor above.

## Planar spline boundaries (owner decisions 164 and 165)

Not part of R4; on by default: a polynomial `Spline` boundary edge of a
`Plane` face is qualified exactly (no tolerance, no root-finding) by the material boundary sampling, chord,
curvilinear cell and source-transfer queries, when every control point lies exactly in the face's plane at
any tilt (`N . X == offset` on the stored binary64 positions), its loops pass an exact embedding,
regularity and hole-nesting certificate, and the face has only straight companion edges. Interior stations
have the identity key `('plane_spline_station', plane_checksum, edge_id, t)`; spline ends reuse the vertex
key. Typed `GeometryError` refusals: control points not exactly in the plane; a spline joined with a
plane x NURBS section curve or a `LineRange`; a split spline or unknown edge lineage; a world `NurbsCurve`
edge on a plane; a zero derivative; crossing, touching or not strictly nested loops; a certificate that
exceeds its finite work budget (65,536 examined boxes, for example nearly parallel pieces).
The cancellation check is polled every 256 examined boxes.

Degree cap (decision 166): splines of degree 2 to 7 (the kernel's NURBS degree limit, `nurbs.MAX_DEGREE`)
are qualified; a higher degree refuses with "planar spline degree N is above the qualified cap 7" before any
spline work (admission, control conversion, certificate, area). Measured on the worst path (a nearly
parallel spline that runs the certificate to its work budget, Python 3.14 on the main PC), the longest
stretch between two cancellation checks was 20 ms at degree 4, 26 ms at degree 6 and 33 ms at degree 8
(75 ms at degree 12); the cap keeps it to tens of milliseconds. Degrees 2, 3, 4 and 7 are tested.

Callback contract (decision 165): a caller's cancellation callback is trusted not to rebind module code
(functions, classes, aliases, default values) or write private state; monkeypatching is not defended, as
in the solver. No calculator tripwire is kept (decision 170): rebinding module code is outside the
contract, as it is for every other route.

Known limits: splines above degree 7 refuse (see the degree cap above). A spline edge copied into another model without its replacement history (for example by
`extract_model_closure`) is qualified as the authored spline it is; recording split provenance across
copies would need a schema decision.

Cancellation latency is best effort (owner decision 167). The stretches measured above are bounded; outside
them, work that grows with the size of the input can run between two cancellation checks:

- the chord and sampling queries revalidate the selected regions (material area and spline control points)
  before the degree cap is checked, so a spline above degree 7 can still cost that revalidation before it
  refuses;
- spline admission copies the model's whole edge replacement history before its first check;
- control nets, the loop closure check and the exact spline area are built over every edge of a face's loops
  without a check, so a long boundary or many holes lengthen that stretch;
- source transfer, on a cold cache, revalidates the cell receipt (including the spline area) before its first
  check.

Ordinary faces on main do the same kind of region and receipt revalidation, and other work that grows with the
model, without a check. None of these can produce a false certificate: a late cancellation still raises and
returns no receipt, and every refusal and certificate is unchanged.

## New typed refusals

All are subclasses of `GeometryError`, so code that catches `GeometryError` still
catches them.

| Class | Module |
| --- | --- |
| `TrimMembershipRefusal` | `anygeometry.r4_trim_membership` |
| `PartialCapIncidenceRefusal` (a `TrimMembershipRefusal`) | `anygeometry.r4_cylinder_ordering` |
| `AngularPatchRefusal` | `anygeometry.r4_angular_patch` |
| `R4SupportRefusal` | `anygeometry.r4_support_events` |
| `RoundCylinderRefusal` (an `R4SupportRefusal`) | `anygeometry.r4_round_cylinder` |
| `LegacyPlaneCylinderRefusal`, `ParallelCylinderCertificateRefusal`, `NonparallelCylinderCertificateRefusal` (each a `RoundCylinderRefusal`) | `anygeometry.r4_legacy_plane_cylinder`, `r4_legacy_parallel_cylinders`, `r4_legacy_nonparallel_cylinders` |

A cylinder or cone outside the R4 supported input range is refused with
`TrimMembershipRefusal`, predicate `input_range`, and a reason code
(`r4_trim_membership.py`):

| Code | Requirement |
| --- | --- |
| `B1` | binary64 storage (Python `float` / NumPy `float64` values and native float64 arrays of shape (3,)) |
| `B2` | finite values; every nonzero length in [2^-64, 2^64] in magnitude, and the tolerance in [2^-64, 2^64]; every coordinate at most 2^64 in magnitude, and, with an opt-in on, every nonzero coordinate at least 2^-64 in magnitude |
| `B3` | the largest checked coordinate or length magnitude at most 2^52 tolerances |
| `B4` | radius (a cone's larger end radius) and height magnitude at least 8 tolerances |
| `B5` | start angle at most 64 in magnitude |
| `B6` | sweep magnitude greater than 0 and at most one turn |

Partial material loops that PR 73 does not admit can still refuse, for example with the
predicates `angular_loop_closure`, `angular_loop_source` or `partial_trim_source`. PR 77 refuses a non-finite tolerance
and any input type outside the allowlist on the reversed-curve checks (exact Python
`bool`, `int`, `float` and `Fraction`, NumPy bool, integer and floating scalars, tuples and
lists of those, and plain arrays of those dtypes).

## History: the audit of `f239304`

An audit on 2026-12-17 (owner's working files, not in this repository) ran 99 small joint
models through intersection planning on a pre-R4 source tree and on `f239304`, before the
ordinary-joint fix. 53 answered on both, 40 answered before R4 and were refused on
`f239304`, and 6 were refused on both. The 40 were pipe/pipe T joints at 90 degrees and
eccentric pipes (`input_range: B2`), pipe/pipe T joints at 60, 45 and 30 degrees
(`isolated_correspondence`, and `cut_not_inside_a_piece` for branch radius 0.5 at 12
segments), plate/pipe axial joints (`ruling_count`), touching parallel pipes
(`record_count`) and pipe/cone T joints (`outgoing_order`). The fix above addresses these
classes; the 12-segment cases are among the known limits. That no answer changed apart
from refusals held for those 99 cases only (see the 4-segment offset branch above).
