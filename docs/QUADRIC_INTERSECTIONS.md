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
* A fold on the base curve of the first support has `b = c = 0`, and `c/q` next to it is the ratio of two rounding
  residues. Within 2^-10 rad of such a fold `evaluate` takes the root as `(-b + branch*radical)/(2a)`
  (`quadric_curves.base_fold`: `b` at the fold within 2^-26 of the size of the coefficients, the discriminant with a slope
  there, and `b^2/slope`, the angle by which the edge of a patch can come before the fold, no more than rounding). Not on a
  cone, not where the rulings are nearly parallel to the second support, and not where the supports touch or almost
  touch (slope below 2^-30 of the size): there `c/q` stays, and such an end point can still be far off.
  The support builder takes an edge of a patch for the fold when it lies within its tolerance of it. The curve is then
  off the second surface by up to about that tolerance, as before, and `bounds` widens to hold the points it publishes.
  `evaluate` carries no promise about the distance to the supports; `evaluate_checked(t, tolerance)` checks each
  returned point and raises on one that is off. See [checked evaluation](CHECKED_EVALUATION.md).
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

## Plates that the search by angle misses, and member ends

`cone_support` finds the section of a plane and a cone, and its crossings with the edges of the faces, by the angle about
the axis. That fails without a message where the section runs along the rulings: the corners of a radial plate are
rounded, so its plane misses the apex by 1e-16 or so and cuts a hyperbola whose arms have no angular width. A plane
parallel to a ruling cuts a parabola, which one rounding turns into an ellipse with a far away centre.

**Which route answers.** The ordinary route runs first, and whatever it finds for a pair of faces, a curve, a point or a
refusal, is the answer, unchanged. Only where a plate and a cone patch get nothing at all, `_steep_curves` runs. It ends in
one of three ways: curves proved to be all that both faces hold of the section, nothing where the two are proved to be
apart, or a refusal (`NEAR_APEX_REFUSAL`). Where the ordinary route finds a part of the section, that part stays the whole answer.

**No pair is taken for ordinary.** Whether an empty answer of the ordinary route is proof depends on what its smallest angle
means in metres on that section, so every such pair takes the exact search. For such a pair that costs about 107 ms
(median of 35 models), up to 3.5 s where a spline edge has a cusp or a fold, and once 14 s in a model 1 km from the
origin. In ordinary models no pair comes here: the faces have a crossing, or their boxes are apart. A plate square to the
axis is the exception (`level`): it cuts a circle, on which the ordinary route drops less than the tolerance. Where rounding puts
a deck just outside the end of the cone there is no circle; a rim that is within the tolerance of the deck all the way,
by the largest and the smallest height of the drawn arc, is then the answer, as far as the deck holds it.

**Lines** (`SteepSection.lines`). The section is `B(t) s + c = 0` with the station `s` from the apex; its numbers are exact.
Rational arithmetic decides which ends of the cone it crosses; a section that reaches neither end nor turns round in
between is proved to miss the cone. An arm is the line between its two exact ends if that is proved to be
within the pair tolerance, less the rounding of the coordinates: the error is at most
`slope A c^2 (ds)^2 / (8 min(Q)^(3/2))` with `Q = A^2 s^2 - (c + b0 s)^2`, compared squared and exactly, station by station, so
it bounds the distance both ways. On a cone that ends in its tip the two chords to the tip have a bound of their own. A
plane that comes within the tolerance of both rims and cuts them by no more than a few ulp touches the cone along the
ruling between the two nearest points; the last digit of a corner decides whether it cuts, touches or misses, and the
ruling is the answer in all three cases. The two arms of a plate that cuts are then 1e-7 m or so beside it. What both faces
hold of the arms, by the chords below, they must hold of the ruling too; where an edge runs between them the pair is
refused (`_ruling_holds`). The lines are cut at the edges of both faces like any other line.

**Charts.** Where no line is certified, `chords` follows the *whole* section with chords proved to a quarter of the tolerance.
A stretch that no face edge comes near, by the certified clearance tests, is judged by its middle, so only the
surroundings of edges are refined. No part in both faces is proof of no crossing. Otherwise the clipped charts of
`charts_support` are the answer if they hold the same stretches of the section as the chords (`_same_stretches`): one
chart, or several that join, for each stretch, past the same middle and with the same two ends to three quarters of the
tolerance in metres. Angles are not compared: along a ruling a rounding of the angle can be any length. A chart across a
notch of the plate fails that, and so does one that misses a rim.

**Points.** A rim touched from outside within the tolerance, a tip, and a corner of a face that touches the section are
point contacts. A corner or a straight edge that the two faces share is no contact of its own, and two faces that are
tangent to each other along the straight edges they both end on do not cross there.

**Nothing only by proof** (`_apart`). Two faces can come within the tolerance without a crossing that both hold: an edge
may end a plate up to some 1e-4 m beside the ruling or the rim it touches. So "nothing" is never the outcome of a search.
The cone patch is halved, in angle or along its rulings, until each cell is clear: all of it is further than the tolerance from
the plane, or it is off one of the two faces, because no edge of that face comes near and one point is off it. A cell that
both faces hold, or that stays open, ends in a refusal. What lies beside a line, a contact or a joint that is already known is
not counted, up to 1e-4 m or so (more for a plate nearly square to the axis). The same proof stands behind lines along rulings
and behind contacts. Charts do not need it: the chords have followed all of the section. A plate 1 mm beside the axis that ends
1e-6 m before the wall would need thousands of such cells: only a thin slanted strip of each is near the plane. So a cell is
clear too when that strip is off a face; `SteepSection.strip` gives a chord along it and bounds how far from it the strip runs.
The proof covers the edges of the cone face as they were drawn, also where they reach beyond the nominal cone.

What it does not promise: a touch in a point, or a line under 1e-6 m, in the tolerance band around the wall, a rim or an edge can
be left out (one contact stands for its surroundings), and a plate that is clear by less than 1e-6 m can be refused.

**One distance.** Every contact and every curve that this route gives, from end to end, and every member end it adds, lies
within the tolerance of the finite faces (`on_face`, `_held_throughout`): the distance in space to the nearest point of the
trimmed face. The distance to the support and the distance beyond an edge, each within the tolerance, can add up to 1.4 times it.

**Distances to curved edges are proved** (`_closest`, `_clear_of`, `_beside`). An edge can have a cusp or a fold between any two
samples. So a distance to an edge is a bound from below: an arc or a Bezier curve lies within an eighth of its largest second
derivative times the square of the step from its chord, any other curve in the box that it gives for itself, and it is
halved until what is left cannot be nearer. Samples only choose where to look first. Some crossings of plates
whose spline edge has a cusp or a fold are refused as not certified (`NEAR_APEX_REFUSAL`), more often 1 km from the
origin; the ordinary route finds nothing for them.

**A trace that is no ruling.** `_steep_trace_seam` extends such a line itself where the decomposition of a cone face would
draw a ruling beside it, far closer than any edge is long. Only plans ask for it (`plan_trace_seams`): there a straight
trace of two faces on a cone always comes from a plane that cuts it. A direct call of `arrange_material` keeps the ruling.

**A member that ends on a pipe or cone.** Its contacts were the roots of the exact support equation between its two
ends. A stored end is one rounding short of the pipe as often as not (1e-13 at 1000 m), and then there is no root.
`_with_touching_ends` adds an end that is proved, from the stored numbers, to lie within the pair tolerance of the
finite face, unless the whole stretch to the next contact stays within the tolerance too. A member that stays on the wall
from end to end crosses it nowhere and has no contact, on the wall and beside it alike. That is decided in
exact numbers for lines and Bezier curves (Bernstein coefficients of the distance conditions), and for arcs from
trigonometric polynomials with exact coefficients, to the last digits of their evaluation. A curve of any other kind stays
where the boxes of its pieces prove it, to twice the tolerance; a long one is not proved, and its end is a contact of its
own. An end also is one where the member leaves the edges of the face in between, over a notch say, also one of 1e-8 m
(`_passes_an_edge`), or where that cannot be decided. The crossings found are never put in doubt. Members that end on a flat
plate, and plans with either of the R4 contexts, are as before.

No tolerance, limit or default is new. Not covered: answers of the ordinary route that hold a part of the section only; a
member that runs along the wall from outside and ends on the rim (its line lies on the support, and `_clip` drops the
single point); cone/cone, cone/cylinder and elliptic pairs that nearly share a ruling, which still go through
`charts_support` alone.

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
