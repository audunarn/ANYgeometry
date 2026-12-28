# Cone supports and quadric intersection branches

Development head (not yet requalified for release). A Cone face now meets Planes, Cylinders and Cones
through the same exact material-arrangement engine as Plane and Cylinder faces. The intersection of a
cone with a cylinder at an angle (for example 10 degrees off the perpendicular) is not a conic, so the
engine gets one new exact curve family instead of a sampled fit.

## Supported pairs

| Pair | Exact result |
| --- | --- |
| Cone x Plane | Perpendicular plane or ellipse: `EllipticArc`. Parabola and hyperbola branches: `QuadricIntersectionCurve`. Plane through the apex: the generators it contains as line segments (or the apex as a point contact). Tangent plane: its generator |
| Cone x Cylinder | Coaxial: circles (`EllipticArc`). Otherwise `QuadricIntersectionCurve` charts, folded or closed, at any angle and offset |
| Cone x Cone | Coaxial: rings. Same surface (any patch): coincident, boundary traces only. Otherwise `QuadricIntersectionCurve` charts |
| Elliptic extrusion (an oblique circular tube) or quadratic Bezier extrusion (a spline wall) x Cylinder, Cone or elliptic extrusion | `QuadricIntersectionCurve` charts, with the elliptic and parabolic cylinders as quadric kinds of their own (a parabolic cylinder only as the second support); see [extruded surfaces](EXTRUDED_SURFACES.md) |
| Bezier extrusion of degree three or more (a cubic spline wall) x Cylinder, Cone or quadric extrusion | `BezierQuadricCurve` charts, the polynomial-chart counterpart of `QuadricIntersectionCurve`; see [Bezier walls against quadrics](BEZIER_QUADRIC_INTERSECTIONS.md) |
| Beam or other member axis x Cone | Exact line/curve roots on the cone's implicit equation |

`query_intersection(face, face)` still answers cone faces through the established certified (sampled)
engine, exactly as it does for cylinder faces; the exact results above are the
`plan_intersections` / `apply_intersections` / `query_trimmed_surface_charts` workflow.

## `QuadricIntersectionCurve`

Root-exported, immutable. One real branch of the ruling equation over an angular chart. The first
support (a Cylinder or Cone) supplies the angle `t` about its axis and is ruled, `S(t, s) = P(t) + s D(t)`;
the second is any quadric (Plane, Cylinder, Cone, an elliptic cylinder or a general quadric). Substituting the ruling into the
second implicit equation gives `A(t) s^2 + B(t) s + C(t) = 0` with trigonometric coefficients of degree at
most two, so a branch is `s = (-B +- sqrt(B^2 - 4AC)) / (2A)` (a single rational branch against a plane).

* The first support may also be an elliptic cylinder (`EllipticRuledSupport`: the ellipse `origin + u cos t +
  v sin t` swept along a unit `axis`); its record names `origin`, `u_vector`, `v_vector` and `axis`.
* Fields: the two supports, `start_angle`, `sweep_angle`, `branch` (`-1` or `1`), `parameterization` and an
  affine `transform` (an affine image is kept exactly).
* Charts never contain a fold or a double contact of the discriminant in their interior. A chart end at a
  simple fold uses a square (`left_square`, `right_square`) or sine (`both_sine`) reparametrization so the
  curve, its first and its second derivative stay regular there.
* Operations: `evaluate`, `derivative`, `second_derivative`, `bounds` (interval enclosure), `subcurve`
  (including reversal), `transformed`, `roots_on(surface)` (exact, with `None` when the chart lies on the
  surface) and `parameters_of(point)`.
* Known limit: on some fold charts `evaluate` returns points far off the supports. `evaluate_checked(t,
  tolerance)` checks each returned point and raises on those; see [checked evaluation](CHECKED_EVALUATION.md).
* Known limit (owner decision 244): for a curve on a cone, the exact work reads the stored cone axis as a unit
  vector. A tilted axis is only a unit vector up to rounding, so near the tip of a long cone `evaluate` can be
  slightly off the stored cone: up to 2.1e-8 was measured (cone height 100, pipe radius 0.0002). An axis stored
  exactly as plus or minus x, y or z is not affected. An axis given as a vector shorter than about 1e-155 is not
  normalised correctly, and the error can then be much larger. A search of about 80 near-tip
  joints found no applied model outside the tolerance of 1e-10; it is a search, not a proof.
* Serialization: a document is written at the lowest schema that holds its records. A
  `QuadricIntersectionCurve` needs schema 6, so a reader below 6 refuses it; a document with no record that
  needs schema 6 or later stays schema 5. Main reads schemas 1-14 (table in [MIGRATION.md](../MIGRATION.md)).

## How a support pair is solved

* All exact work depends on the support pair only and is shared by every facet (`quadric_algebra.Plan`,
  keyed by the two supports without their patches): the homogenized integer polynomials in `x = tan(t/2)`
  for `A`, `B`, `C`, the discriminant and the resultants with patch boundaries, their real roots by Sturm
  isolation and multiplicities by squarefree decomposition, all in integer pseudo-remainder sequences
  (every Sturm row is the primitive integer polynomial of its Fraction counterpart, so isolations are
  unchanged). A cone's apex is an exact rational point, which
  halves the degree of the resultants.
* Events that cut a chart: simple folds, double contacts (nodes), poles of the branch, the axial patch
  heights, and the boundary planes of the other patch. Each interval is kept when its midpoint lies in both
  native rectangles.
* Contact of third or higher order (a cusp of the discriminant) is refused with a typed error.
* Exact classification follows the stored doubles, as for plane/cylinder: a plane that is parallel to a
  generator in the stored data is a parabola, one off by an ulp is an ellipse or a hyperbola.

## Material charts

A cone's area element grows with its radius, so its material area is `-integral(F(v) du)` over the exact
boundary loops with `F` the antiderivative of the radius, never a native-area estimate times a constant.
Applying a cut turns each rectangular piece of a cone facet (rings and generators) into its own exact smaller
`Cone` patch, as it does for a Cylinder; general trims keep the parent support with native-chart loops.

Loop areas use Gauss rules of doubling size and stop at the rounding noise of their own sums; when a branch
point just outside a path makes them converge slowly, bisection toward it resolves the same integral.

## Apexes and shared generators

A cone's apex is a singular point of its angular chart. Pointed cones (a radius of zero, so triangular
facets) are material charts like any other: the azimuth of an apex endpoint is the limit along the curve
that reaches it, edges meeting at the apex are ordered by azimuth (the apex is the collapsed edge `v = 0`
of the chart), and a face stored clockwise in its chart, as pointed facets are, keeps its sense when a cut
splits it so its neighbours still agree with it.

* An apex that lies on the other support leaves no zero-length curve (the branch `s = 0` of the rulings is
  the apex for every angle); it is reported as a point contact, unless a curve ends there.
* Generators that lie wholly on the other support (all of `A`, `B`, `C` vanish at that angle, found by the
  exact polynomial gcd) are components by themselves: cones sharing an apex meet along their common
  generators, clipped to both patches and listed once for a full turn's seam.
* A cone tip touching a plate or a cylinder wall, a plate through the apex (generators or the apex alone) and
  a tangent plane (its generator) are all handled exactly.
* Contact of third or higher order between the supports, for example two cones tangent along a generator,
  is still refused with a typed error.

## Tangential and degenerate contacts

A trace that touches a facet boundary tangentially splits into a pair of crossings as far apart as the
square root of the data's rounding, many times the tolerance. Junction pairs that are close along both curves
while the curves coincide within tolerance are merged into one contact (the curve end, else the mean). A
boundary arc rebuilt from its end points can carry a centre error far above an ulp; its containment in its
own support is bounded on the arc's angular range rather than over the full circle.

## Planes near the apex, planes parallel to a ruling, and member ends

An empty answer means "proved apart". Four places answered "nothing" without that proof (2026-12-28).

**Which route answers.** `section_by_angle` is the route by ellipse or angular charts that always was. It goes first. Its
curves and contacts are the answer, unchanged, if they pass the completeness check of "What two faces hold of it": they
hold every part that both faces hold, reach the rims to the tolerance, and lie inside both faces and on the cone. The new
routes run only where that proof fails.

**A plane that nearly holds the apex.** The corners of a radial plate are rounded, so its plane misses the apex by
`c` = 1e-16 or so. The section is then a hyperbola whose arms follow the rulings: the angle hardly moves while the
station `s` (distance from the apex along the axis) runs over the whole patch. `charts_support` parametrises by angle.
It skipped such an arm as an empty interval, or dropped its ends because one rounding of the angle moved them.
Ordinary planes leave by a float test (`_resolved_by_angle`: a step in angle moves the section by at most 4096 times
that step). For the others `_with_steep_arms` decides from the exact plane, in rational arithmetic, which ends of the
patch the section crosses (`B = c/s + b0`, crossed when `B^2 < A^2`). For each arm:

1. a chart that holds the arm and ends within the tolerance of its two ends is kept, unchanged;
2. otherwise the arm is the straight line between its two exact ends, if that is proved to be within the pair
   tolerance, less the rounding of the coordinates. With `Q = A^2 s^2 - (c + b0 s)^2` the error is at most
   `slope A c^2 (ds)^2 / (8 min(Q)^(3/2))`, compared squared and exactly, station by station, so it bounds the distance
   both ways. The line is cut at the seams of the patch in metres, not in angle;
3. a complete chart that is only rounded, where no line is certified, is kept;
4. anything else is the refusal `NEAR_APEX_REFUSAL`.

**What two faces hold of it.** A chart takes `B` from a sum that cancels, so near the ruling direction one rounding, of
the angle, of the sum or of a coordinate, moves its points along the ruling by `eps * size * |s/c|`: 1e-8 m for a plane
1e-7 m from tangent. The crossings with a face edge are then lost although the chart holds the section. When eight such
roundings exceed the tolerance, `_checked_steep_section` follows the *whole* section with chords proved to a quarter of
the tolerance (`section_chords`) and clips them to both faces. A stretch that no face edge comes near, by the certified
clearance tests, is judged as a whole, so only the surroundings of edges are refined. The parts that both faces hold must
be held, from end to end and up to the rims, by the clipped curves of the answer: first the curves as they are, then the ellipse, then the
certified lines. When none does, curves that miss a rim by no more than the rounding of a chart point there are kept, and
otherwise the pair is refused. The same check decides when the supports themselves were refused:
nothing in both faces is proof of no crossing. A part too short for a curve is a point contact, and where an edge touches
the section all that both faces hold around the touch is one contact. A contact beside a curve or beside a contact that the
first route gave is not a new one.

**A section that turns round on an edge.** The clipping keeps an interval when its middle is in the face. A section that
only touches an edge with its turning point has that middle on the edge and both sides outside, and passed whole, up to
1 m beyond the face. Where the middle lies on a boundary the quarter points are asked too (`_within_both`).

**Touching.** A plane that comes within the tolerance of both rims, and cuts them by no more than a few ulp of the
coordinates, touches the cone along the ruling between the two nearest points. The last digit of a stored corner decides
whether such a plane cuts, touches or misses the cone, so that ruling is the answer in all three cases
(`tangent_ruling`). A deeper plane has two arms of its own beside that ruling. A rim
touched from outside gives a point (`rim_touches`), and so does a corner of a face that touches the section. Two faces
that are tangent along the straight edge they both end on, and stay within the tolerance of each other from there to the
section, share that edge and nothing else (`_beside_edges`): no line is added, as before. Both faces must hold the strip between.

**Points on a steep chart.** `QuadricIntersectionCurve.parameters_of` places a point by its angle about the axis. By the
same measure, where eight roundings exceed the tolerance and a rounded angle explains the difference, it now takes the
nearest point of the chart instead.

**A plane parallel to a ruling.** It cuts a parabola; one rounding makes it an ellipse with a far away centre, and
`_plane_cone_ellipse` found nothing, missed an end or left the cone. `_ellipse_holds` compares its arcs with the cone
and with the exact crossings of the rims and seams. When they differ the section comes from `charts_support`, which
has no centre.

**A member that ends on a pipe or cone.** Its contacts were the roots of the exact support equation between its two
ends. A stored end is one rounding short of the pipe as often as not (1e-13 at 1000 m), and then there is no root.
`_with_touching_ends` adds an end that is proved, from the stored numbers, to lie within the pair tolerance of the
support and in the face, unless the whole stretch to the next contact stays within the tolerance too. That is decided in
exact numbers for lines and Bezier curves (Bernstein coefficients of the distance conditions), and for arcs from
trigonometric polynomials with exact coefficients, to the last digits of their evaluation. For other curves, and round an
apex, an end is a contact of its own where one of 257 points in between is proved to leave the tolerance. The crossings
found are never put in doubt, and nothing is refused here. Straight members against plates have always had this rule, arcs against plates
get it here. The route with the R4 contexts is unchanged.

No tolerance, limit or default is new. Not covered: a member that runs along the wall from outside and ends on the rim
(its line lies on the support, and `_clip` drops the single point); cone/cone, cone/cylinder and elliptic pairs that nearly share a
ruling still go through `charts_support` alone.

## Cost

The exact solve is per support pair, so a shell pair costs one plan plus a dictionary lookup per facet pair.
Exact curve/quadric roots are remembered, lines are solved by their exact discriminant, and a plane meets an
ellipse (every ring and plane test) through the half-angle quadratic instead of Sturm isolation of an
equivalent quartic. Measured on this machine (12 x 8 facets, 10 degrees off the perpendicular; best of three
runs with the support plans emptied before each), the first plan of the cone/cylinder pair takes 0.6 s against
1.5 s for the equivalent cylinder/cylinder pair, before applying.

## Evidence

`tests/test_quadric_intersection_curve.py` (curve contract), `tests/test_quadric_supports.py` (independent
contour oracle, conic classification, coaxial/coincident pairs, shared plans),
`tests/test_cone_intersections_engine.py` (whole shells through plan/apply: topology, exact area
conservation, joint-edge residuals, tangent and folding contacts, beams) and
`tests/test_serialization_quadric.py` (schema policy).
