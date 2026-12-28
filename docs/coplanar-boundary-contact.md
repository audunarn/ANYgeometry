# Flat plates in one plane that touch along their edges

Applies to two flat faces with straight edges whose planes the support predicate has found to be the same (`COINCIDENT`), in
`query_intersection`, `plan_imprint`, `plan_intersections` and `survey_intersections`. Code: `planar_exact.coplanar_contacts`,
called from `intersections._query_planar_faces`. Tests: `tests/test_coplanar_boundary_contact.py`.

## The fault (until 2026-12-28)

The answer was the polygon overlay of the two outlines (shapely), which has no tolerance. The stored points of a plate that is
turned out of the axes are rounded, so an edge of one plate and a longer edge of another that carries it are not on exactly one
line: they are 1e-16 to 1e-13 m apart, or over each other, or cross. The overlay was then empty, or a point, or a sliver over a
part of the edge. The planner took it as it was. A joint of two plates was connected along a part of its length, or not at all,
without a message. A whole common edge with the same end points in both plates was not affected in a plan. The query of one pair
was also wrong for plates along the axes, because it uses the axes of the first face, which need not be those of the model.

## The rule

Each corner of one face is compared with each edge of the other, in space, with the length tolerance that the faces already have
(`TolerancePolicy.effective_length`: 1e-9 m for a plate up to 1000 m, 1e-12 of the size over that). If the two differ, it is the
smaller one, as for nearly coplanar plates: each face is divided with its own tolerance, so a line has to be on both. All is
decided in whole numbers on the stored points, so rounding decides nothing.

1. A corner **touches** an edge if it is at most the tolerance away.
2. Two edges touch **along a line** if they are side by side for more than the tolerance of both plates, at least
   two of their four ends touch the other edge, more than that from each other, and the two plates lie on opposite sides. The
   line goes from the first to the last of these corners.
3. A corner that touches and is on no such line is a **point** of contact. A plan makes no connection of it, as before.

The overlay is still asked first. Its answer is kept, to the last bit, if every line of the rule is in one line of it, every
point is in it, and all its lines are longer than the tolerance of both plates. Otherwise the answer is made of all lines and points of the rule, between the
stored points themselves; a shorter line is then a point, and a line that the overlay has in pieces is one line. The overlay is made in the chart of the first face. If that does not
give the stored corners back within the tolerance (axes that are parallel but for 1e-8, or an origin some 1e6 m away), the overlay is of
other outlines than the stored ones, and lines and points are those of the rule alone. An area over the area tolerance is
refused before that.

**Why no wrong connection follows.** The distance to a straight edge is a convex function along a line. Both ends of the line are
within the tolerance of both edges, so every point between them is too. Nothing is connected over a larger distance, and plates
that lie over each other along the edge are not taken for neighbours.

**Edges that part slowly.** A line goes between corners only; no point is made where the distance passes the tolerance. Two edges
that touch in one corner and are more than the tolerance apart at their next corners are a point contact. If a side is
made of several edges in a row, each edge is judged alone: edges that are within the tolerance at both ends are common,
and the next ones are not. So a side that parts by 2e-9 m over 4 m is a point as one edge, and has 1 m in common if it has a corner
there, where the distance is 0.5e-9 m. Which of two points that are closer than the tolerance is kept in the model is decided
when the plan is applied, as before.

**Refused, with `coplanar_contact_unresolved`** (`UNCLASSIFIED` in a query):

- the overlay lacks a part of the contact, and has something that is not at a contact of the rule;
- it lacks a part, and two edges touch with both plates on the same side: the plates overlap in a strip, or one is thinner than the
  tolerance;
- the overlay has no area, but a line or a point that is not at a contact of the rule.

## What is as it was

- An overlap with more area than `TolerancePolicy.effective_area` is a region, and a plan refuses it
  (`positive-area overlap requires an explicit ownership policy`), also if it is thinner than the length tolerance. Small plates far
  from the origin meet this: a common edge of 0.4 m plates at 1 km can overlap by more than that area by rounding alone.
- An overlap with less area than that is not reported if the rule finds nothing missing (see the open defects in
  [coplanar-edge-joined.md](coplanar-edge-joined.md)).
- A gap over the tolerance is no contact. The rule for planes that are not quite parallel
  ([coplanar-edge-joined.md](coplanar-edge-joined.md)) is another one, and is not changed: it joins common model edges only.
- Faces with a curved edge go through the material arrangement, which has the tolerance.

## What changed for models along the axes

Plans are the same to the last bit unless an answer was incomplete: at slanted edges, which are rounded there too, and at gaps of
at most the tolerance, which are contacts now. Pair queries are corrected as described above.

## Known, not changed here

`query_intersection` and `plan_imprint` of two plates that meet **at an angle**, one with its edge on the other, clip the
exact line of the two planes without a tolerance. In turned models the answer can be a part of the edge, or `DISJOINT`.
`strict_audit` clips in the same way and can leave out `face_face_crossing` there; it still names the edges and corners.
`plan_intersections` clips with the tolerance and is right.

The overlay still compares areas and lengths in the units of the chart, so a chart that is scaled by 1e10 gives wrong kinds (see
the open defects in [coplanar-edge-joined.md](coplanar-edge-joined.md)). `plan_imprint` lists the creation of an edge also for a pair
that touches in a point only. With a chart that is skewed by 1e-8 the points of the answer are right, but its parameters in that
chart are only as exact as the chart is.

A plan can leave a contact open, without a message, that the query of the pair finds. Both cases are in models without any gap too:

- plates of kilometres that are apart by some 1e-9 m across their plane: the planner takes the tolerance for the two planes from the
  charts of the faces (1e-9 m for unit axes), and the query takes it from the plates (4e-9 m for 4 km);
- two joints on one edge that end closer to each other than the tolerance of that plate, but not of the others (2.5e-6 m on a plate
  of 8 m, with a relative tolerance of 1e-6; or a joint of 2e-9 m with the default). One plate then has one point where the other has two.

A check in the planner that both faces have received each joint would turn these into refusals. It is not a part of this change.
