# Changelog

All notable user-visible changes to ANYgeometry are documented here.

## Unreleased

- **New (opt-in): the seam policy `"shared_vertex"`** of `IntersectionBatchPolicy`. On a flat plate every beam that comes onto it
  starts two seams across the whole plate. With the policy a beam whose end is, as a stored point, also the end of a section
  line on the plate starts none: the stiffeners of a stiffened column on its base plate, whose seams only cut slivers there. The
  two are matched by their common stored point, never by their distance, and no coordinate is moved. The layout is used only if every contact and every corner
  of the plate keeps a vertex within the tolerance; otherwise the plate gets the seams it had (an edge shared with a plate that has fewer seams has fewer parts). The default and `"ring_split"` are
  unchanged. Limits, as with `"ring_split"`: no closed cuts of domes (`closed_section_cuts`) under the policy, and baseline seams under a
  predicate or pair budget. Planned on the serial route, also when a parallel switch is set.
- **New:** `anygeometry.joined_plates.join_plates(plates, box)` joins flat plates with thickness into the one body that they form in a box: convex cells,
  outer surfaces by plate, kind and box side, volume between bounds, and how each plate edge was understood. In this first step one plate and plates that
  end on another one at 14.5 degrees or more; plates that lie in one plane are refused (`UNSUPPORTED_JOINT`). Read-only, not stored in a model and not in the package root. See `docs/JOINED_PLATES.md`.
- **Fixed (refusal):** the attachment of a beam end to the corner or side of a plate in the plane of the beam (see the missed joint below) refused a few models that were answered before it. One
  kind is ordinary: a plate from a file with about nine digits has corners some nanometres off its own stored plane, so it cannot be laid out (`material domain input off its support`), and that was not needed before. Where
  such a plate cannot be laid out with these ends, it is planned without them: the model is answered, and the beam ends stay without an attachment to that plate and without a message, as before. The other kind: ends of two beams and a corner less
  than the tolerance apart, where the corner moved the joint of the beams (`attachment union does not cover its participating member range`); the beams now have their record at the joint. **Still refused** and
  answered before: two beams that meet in several points less than the tolerance apart, near a corner (1 of 400 models with every point moved at random by up to 0.9 nm; none of 4,800 turned models written with 9, 12 or 15 digits).
- **Fixed (end off its column):** such a beam end that is on a plane, cylinder or cone within the tolerance, but not exactly, is not joined to the corner of a plate in its plane when that
  corner is itself off that face by more than the tolerance. The end could take the place of the corner: two steps within 1e-9 m, together for example 1.13e-9 m off the column. It keeps its column
  and is not attached to the plate with the corner, as before. For the same reason two items that join a beam end at one point and so take it
  off such a face are refused by name; for two joined beams that was the error `no vertex N`. **Not changed:** a beam at an angle to the plate with the corner can still end that far off; on other surfaces (extruded
  walls, NURBS) it is not checked. Nor is it for a plate so large (about 700 m or more) that
  its own tolerance is wider than 1e-9 m, where the end is farther than that from it. A beam end that is between the corners of two plates more than the tolerance apart gets one of them at most, and none if that plate cannot be laid out. Only places that differ by more than a thousandth of the tolerance are concerned.
- **New: a deck that goes through a dome is cut in any call.** `plan_intersections` with the intent `CONNECT` now also cuts a NURBS
  face by flat plates when beams, bulkheads or further decks are in the same call, if every such cut closes inside both faces and
  comes to no edge. The dome keeps its edges undivided and the cut becomes common edges of the pieces. Before, only the two faces
  alone were cut. **Changed result:** such calls give a plan instead of the refusal `a crossing in the interior of a curved face is not
  supported together with other operands` or `analytic cylinder intersection needs two Cylinders`; the same for a dome and a deck alone
  that were refused for another reason. A call that was planned before is planned the same. A call that is still refused can have a reason
  added to its message. Still refused: a dome that shares an edge with another face of the call, a member or face across the cut, a plate with
  curved edges. See "Closed cuts" in `docs/general_intersections.md`.
- **New:** `anygeometry.flat_plates.flat_plate(model, face_id)` measures how far points are from a flat plate
  (`nearest`), and where a straight line first comes onto one with straight sides and arcs (`first_contact`; an arc stored as an `EllipticArc` is refused by name). It reads the outline itself: an arc or a spline counts as it is, and the
  plate needs no stored plane and no face parameters. `CurvedPlate(model, face_id)` does the same (`nearest`) for a face on any surface: never more than the distance from its sides, and on
  a cylinder, a cone or an extruded wall by the foot of the perpendicular and the outline as it is, without the slow projection; `box` is the box around it, also where it is cut from a larger surface. What needs that projection is refused where it refuses, such as a cone with one rim.
  `project_to_face_many` is unchanged; it divides arcs into chords, and on a wall extruded at a slant goes along the plane of the profile. Read-only; not in the package root.
- **Fixed (missed joint):** a straight member (a line, or a spline with its control points on one) that lies in the plane of a flat plate, and starts or ends exactly on a side or a corner of it without
  running over it, is now attached to the plate (owner decision 339, 2026-12-31). It got no attachment and no message, while a member at an angle to
  the plate at the same place was attached. "Exactly" is the model's own length tolerance (1e-9 m unless the model sets another): an end farther off
  stays where it is, and no end is moved farther than that (one that is joined there to another beam's end: twice that). Such an end gets the attachment that a member at an angle gets there, one for a sheet and
  one for every plate without a sheet when all is connected in one go, and, in most cases where a sheet or a second member is there as well, a junction; the side gets a vertex there, and an end with a point of its
  own on a corner and the corner become one point. The survey lists the same contacts. The records of the other members there stay as they were; one
  junction has them all. Such members share a point afterwards, so connecting the model again can add a record of their joint; it takes none away. **Changed results** also at such a place: members with end points of their own there get a common point; connecting pair by
  pair can attach a member that runs over one plate up to a shared side to the plate on the other side too, as plates without a stored plane had it. A
  few models that ended in the error `no vertex N` are now answered. **Same as before:** a member that runs over the plate, or over one joined to it,
  up to that place; in a folded sheet, a member that meets another plate of the sheet at an angle there; curved members and curved plates; a member
  whose edge goes on past a corner that it only touches; plans with the experimental source stations. **Without a record:** where the plate has no
  face parameters for the place (the stored axes do not reach it, as in a tapered plate from `add_plate` or a SAT plate with unit axes; or a triangle
  drawn from its lines), `apply_intersections` gives member and side their common vertex, which joins them in a mesh, but no attachment and no
  junction with the plate. A member at an angle there is refused, as before, and `apply_imprint` still refuses the triangle.
- **Decided now (was refused):** a straight member that ends where it only touches a cylinder, when its stored line has the exact contact a
  little before the end (0.3 micrometres for an arm of the tripod). A beam's end may stand for a contact up to `2*sqrt(2*R*tolerance)`
  away when the whole stretch between them lies on the surface within the tolerance, so no stub is left. The distance is never more than
  0.1 mm. The formula is the length of a touch inside the tolerance of the model: 0.03 mm for a radius of 0.1 m and 1e-9 m, 0.09 mm for
  1 m; from 1.25 m on, and with a larger tolerance, the 0.1 mm decides. It is converted to the units of the model (m, mm, cm, in or ft; in
  other units the member is refused as before). Only where the exact proof refuses, where the line, also continued past its end, is nowhere
  deeper in the cylinder than the tolerance, and where all its contacts are that close to the end. **Added:** such a contact in
  `IntersectionPlan.contacts` is a `member_arrangements.MemberEndContact`, and `stands_for_distance` is the distance in metres; it is 0 for
  every other contact. Plans made before are the same, with the same checksums.
  **Still refused:** a station of another face, edge or member between the two; an edge of the face itself that the member crosses more
  than the tolerance before its end, or that it runs beside, closer than the tolerance, on the way from the contact to its end; and such a
  contact at a node between two edges of a member. A station counts wherever applying the plan
  would divide the edge of the member: also where the edge is the side of a plate that something else divides, and where a station is within
  the tolerance of the face but not of the beam. The survey leaves the end out in the same
  cases, also for a hit at a warped plate, which is approximate. Where the member ends on an edge of the face and the exact contact is past
  that edge, coordinates of about 700 m or more can be too coarse for the proof, and it is refused. Also refused: an end that is on the
  face within the tolerance of the pair, but not within that of the face, which is less for a face smaller than the member is long (applying
  the plan would leave the member loose there); and, with an end that stands for a contact, any edit of the model by a callback while
  the plan or the survey is made, also one that is rolled back (`GeometryError`).
  **Known limit:** a beam that leaves a corner or an edge of a plate at about 15 or 30 degrees, with its contact only a few nanometres
  before the end (4.7 and 9.1 nm in the cases found), is refused as before: the allowance for rounding covers the rest of the way.
  **Not saved for reuse:** `encode_intersection_plan` refuses a plan with such a contact, so the plan is made again the next time.
- **Corrected:** the stations of a straight member that touches a cylinder at its end are now its exact contacts where the calculated ones
  could not be proved. A calculated station farther than the tolerance from every exact contact is not moved there: the member is refused,
  unless its end stands for the contact by the rule above.
- **Changed result, and marked:** `measure` says how good a distance and a face's normal are, in the new fields `Measurement.accuracy`
  (`"exact"` or `"approximate"`) and `Measurement.note` (why it is only approximate). For all other quantities `accuracy` is
  `None`, which means "not stated", not "exact".
  - *Exact*, to `max(length tolerance, 1e-12 * largest coordinate)`: the distance between vertices, straight and circular edges, and flat
    faces bounded by those, holes included; and the normal of such a face without a display map: on a stored plane whatever its
    edges, and without a stored surface only where each of its four sides is one straight edge. The distance was the smallest distance between 65 samples per edge or a 17 x 17 grid of a face's `(u, v)` square, which ignored trims and
    holes: two crossing lines measured 0.03, a point on a 4 x 3 m plate on a stored `Plane` with unit axes 1.118 instead of 0.
  - *Approximate*: everything else (splines, NURBS and intersection curves; cylinder, cone, warped, ruled, extruded and NURBS faces; arcs that are nearly equally close along a length). The nearest samples are now refined, and a face is sampled
    inside its trim as far as the trim is sampled. The real distance can be smaller and, against a face or an intersection curve, also
    larger; the note says which. From a vertex to a cylinder or cone face bounded by circles about its axis and straight generators the
    distance is calculated on the surface itself, not from samples, but it is not claimed to be exact; so is the normal of such a face, and
    that of a flat face with a display map on the same plane, or without a stored surface and with several edges or an arc on a side.
  - A face without a stored surface is measured where its own edges put it, whatever display map it has: a flat face shown on a map 2e-7 off
    it measured that map. Where the points on a stored surface were taken from its display map, the note says so.
  - A normal has the point it is taken at as its witness (none before). It is taken at the `(u, v)` middle as before where that is on the face, and
    otherwise at another point of the face. On cylinders and cones the calculated normal differs from the old one by up to about 3e-6, the error of the
    difference it was read by. It is the normal of the stored surface; where a display map differs from that, it is marked approximate or
    refused. Where such a map does not tell which side of the face is up, the note says that the side is uncertain.
- **New:** the MCP server answers the distance to a face, with the mark and its reason in words. It refused it while the number ignored the trim.
- **New refusals:** `measure` raises `GeometryError` for a distance too large for a number, and for the distance to or the normal of a face
  whose trim cannot be sampled (such as a tube closed by rings without a seam against an edge) or whose display map cannot be shown to
  follow its stored surface; also for the distance to an intersection curve that evaluates off the two surfaces it is the cut of. Two
  vertices so far apart that the square of their distance overflows measured `inf` and now measure their distance.
- **Fixed (refusal):** an opening over the edge of a plate was refused (`unsupported curve type EllipticArc`) when the model had, anywhere, an edge of one of ten
  types of curves: lines from cuts through cylinders, cones, NURBS and extruded walls, ellipses, and ranges of lines and cylinder curves. For the same reason a feature that copies such an
  edge stopped with an error. Both now take every type of curve that a file can hold, and a change of such an edge without a feature is found, if the file holds what was changed (to nine decimals). Stored checksums keep their value.
- **Faster, same results:** the general proof of a mesh cell on a NURBS face with straight sides. Floating-point numbers with a proven error radius
  decide for many boxes at once whether the exact bound is within the permitted error. Boxes too close to tell, the largest accepted bound and the
  bound of a refusal are calculated exactly as before. Same bounds, receipts, refusals, order and charged work.
- **Faster, same results:** the proofs behind a mesh on a NURBS face. The bound of a quad on a face of degree 1 or 2 is calculated once for its
  four parts again (since 2026-10-28 it was calculated four times), and in whole numbers. The guard of the boundary sampling's anchor
  looks first whether anything it reads has changed at all, and reads it all only then. The enclosure of a box no longer checks an unchanged control net again.
  Same nodes, elements, receipts, refusals and charged work.
- **Fixed (wrong result, refusal):** a flat plate through a cone that ends in a point was refused, or could lose cone tips without a message, when the
  cone is stored from its rim to its point, as `generators.cone(2, 0, 2)` makes it. With four panels and a deck at half height 15.55 of 17.77 m2 were
  left; with 3, 6, 12 or 16 panels the cut was refused. The angle jumps at the point, and the area of a piece left that jump out. Such cones are now cut like those stored from
  the point. Cuts less than about 1 cm below the point may be refused. The section with a plate is calculated from the point, which can change the
  last digits of a cut that was right before.
- **Fixed (wrong result):** a plate whose plane passes within four tolerances (4e-9 m) of the point of a cone stored from its rim to its point could
  leave the cone uncut without a message. Its two cuts are now looked for, or the plate is refused. For cones stored from the point nothing changes, and there such a cut can still be missed.
- **Fixed (wrong result):** the area of one face round a whole cone, bounded by its rim alone and stored from its rim to its point, was 0
  (`MaterialDomain.original_world_area`).
- **Added:** `plate_fields` has the shape `curved strip`: a field on one cylinder with two straight sides along the axis and ends that are cut in
  any other way, such as a panel at a mitre. It has `arc_width`, `angle` and `axis`, and the new `side_lengths` and `ends`: the least and the greatest
  position of each end along the axis, which hold the whole end. **Changed result:** these fields had the shape `curved`. A program that compares with that
  word must accept both new names, or ask for `field.curved`. All other fields are unchanged.
- **Changed result (was refused):** `apply_sketch_cut`, and the feature `geometry.sketch.cut`, now take a drawn opening that crosses an edge of a flat plate, or
  of a hole in it, and cut only the part on the plate. The outline has lines and circular arcs. One piece keeps the number of the face; an opening right across gives several
  faces that replace it (outputs `face/0`, `face/1`, ...), with its properties, tags and groups, each loose part of a sheet in a sheet of its own. Edges are split for the plates
  and members on them; each part in the opening has the tag `cut_opening_edge`, and one with the number of the cut. Refused by name: other curves over an edge, an opening
  that cuts nothing, covers the whole plate or touches an edge only in a point. An edited sketch can move the opening between inside, over an edge and right across.
  A piece keeps its number as long as it holds the plate of the piece before (or, where nothing is in common, lies beside the same lines of
  the opening); a piece that an edit divides leads to all its parts, and pieces that hold much of several old ones join them. Refused by name: an edit that joins pieces on unlike sheets or
  with unlike metadata, and one after which it is not certain what a tag, group or member on a part of an edge belongs to (`it is not certain what tag 'x' is on after the edit`).
  Such a part is followed where its edge, or side of the opening, was one part, has the same parts in openings of the same cuts, or where the part has not moved;
  what is on all parts stays on all. An edit that makes the plate again from its first state is refused when it would lose something that was given or added later. A cut over an edge cannot get another plate.
  A model with a cut over an edge stores a checksum of what each feature has made (`shapes`, in the first of these cuts); an edit is refused when something that it makes again was changed without a feature since (a moved point, a hole, a divided edge), which the replay would undo.
  Copies, mirrors and patterns of the plate, and what later features make of them, are made again with it; an edit is refused when a later feature is made from a part that is gone.
  What is on a wall that is made from the parts of a divided edge stays on its part, or the edit is refused. A cut that has divided the plate stores in its parameters (`pieces`) what each piece lies beside.
  An opening inside the plate gives the same model as before, byte for byte. A slot in some directions, whose smooth corner was taken for a crossing, is no longer refused.
- **Changed result (now refused):** `trim_face` refuses a hole that reaches over the outline of a flat plate by more than the length tolerance (`hole 0 is not
  strictly inside face 1: ...`), for lines and circular arcs. Circles over an edge could be accepted before, when no sampled point of them lay outside the plate.
  `punch_hole` has the same check; it accepted holes up to 10 mm over a slanted edge. Other faces and curves keep the check of sampled points.
- **Added:** `plate_fields` has the shape `curved rectangle`: a field on one cylinder with two straight sides along the axis and two arcs
  across it, also where an arc is divided in pieces or the field goes over several plates. Such a field has `axial_length`, `arc_width` (radius times
  angle), `angle` and `axis`. `length` and `width` stay empty on curved fields. **Changed result:** these fields had the shape `curved`. A program
  that compares with that word must accept both, or ask for `field.curved`. Cones, openings, bands round the axis and fields
  with a doubt stay `curved`. Flat fields are unchanged.
- **Fixed (wrong coordinates):** the end of an intersection curve on a cylinder or an extruded wall that lies where the curve turns back
  (a fold) and on the base curve of the first surface: the circle or profile its lengths are measured from. There the point was calculated as
  the ratio of two rounding errors and could lie anywhere along the first surface; up to 8 km was measured. Met by `charts_support` with the larger
  cylinder first, and by a turned elliptic or other extruded pipe crossed by a cylinder centred on its profile plane, about one end in thirty of the
  random pairs tried. **Changed result:** those ends, and the points within 0.001 rad of them, are now on both surfaces to rounding. All other points
  keep every bit. The exact proofs that repeat this calculation follow it.
  **Changed result:** `connect` and `imprint` that were refused only because of these points (`computed points of its intersection curve do not lie
  on both support surfaces`) are now applied: seen for an elliptic wall and a pipe whose axis lies in the plane of the wall's profile. The refusal
  itself is unchanged.
  `bounds()` of a curve whose fold lies on or close to that base curve now holds the points of the curve to about 1e-12 of its size; it
  could miss the end. The same goes for a `QuadricIntersectionCurve` or `BezierQuadricCurve` that `transformed` has carried back from
  far away: its box missed points by up to 4e-9 at 16,000 km. Boxes of ordinary curves keep every bit.
  **Not corrected:** a first surface that is a cone, one whose straight lines are nearly parallel to the second surface,
  and two surfaces that touch, or almost touch (within about 1e-9 of their size), at that point.
- **Corrected (was a wrong "clean"):** a plate and a NURBS shell that cuts through itself. The strict audit took the section of
  the shell to be free of crossings in space, so it missed a shell that comes back through its own joint and more than the
  allowed 8 tolerances into the plate.
  Such a pair is no longer clean. Other verdicts are unchanged; the audit examines some more boxes (`boxes_examined`).
- **Contract stated:** where a section leaves a plate at a corner of about 166 degrees or more (a T-joint, a notch), the strict
  audit guarantees a distance from the shared vertex, not one separating direction. See `section_audit`. No verdict changes.
- **Decided now (was "not decided"):** the strict audit of faces trimmed by the common curve of two NURBS surfaces, such as half a bow split by half a deck. The
  audit could not bound the curve, so such a model never audited clean. It now does when the faces share the whole curve as a declared joint, also after save and
  reload. The meaning of "clean" is unchanged, and pairs that were clean stay clean with the same work counts. **Still refused:** plates beside such faces; a curve that
  crosses a crease of a surface, as a curved bulkhead at the knuckle of a bow; curves that are stored without boxes (height fields, some flat pairs, closed curves);
  surfaces that cross at less than about 7 degrees, or up to about 30 where the curve ends slantwise at the side of a surface; a second crossing beside the
  trims. **Time:** half a bow and half a deck take about 4.5 s on one processor.
- **Decided now (was "not decided"):** the strict audit of flat plates cut against one NURBS shell. It had no rule for two pieces of one shell, two pieces of one
  plate, or an edge and a face on one plane or one NURBS surface, so such a model never audited clean. It now does when every joint is declared, also after save and
  reload. The meaning of "clean" is unchanged: two faces may come within the tolerance only within 8 tolerances of a vertex or edge they share. Pairs that were clean
  stay clean, with the same work counts. **Still refused:** edges that meet at less than about 15 degrees, such as a deck running out flatly along the shell (the finding
  now names the vertex and the angle in its `details`); plates that lie diagonally across the shell and meet it at less than about 30 degrees; an edge that ends in the
  middle of a straight side of a face in its plane; gaps and pieces only 10 to 100 tolerances wide. **Time:** 6 frames take about 10 s on a small shell, 11 s on
  a ship's side and 28 s on a bow, on one processor.
- **Fixed (wrong answer, missed joint):** short joints along an arc. A plate that dips a little past the end of a cylinder or cone wall, or whose
  side pokes a little through it, touches it along a short arc, and a member or a seam can end close to another cut. `apply_intersections` could
  leave wall and plate without a common edge there, or the wall loose from its neighbour on the rim, without a message (seen from 0.1 to 142 mm on
  walls of about a metre). Three causes: the end of a short arc was found twice, as the end and as a station beside it, and was taken for a
  crossing; a short circular joint was compared through the circle of three rounded points, which is another circle, and was stored twice; the same
  for a short piece of a divided rim. **Changed result:** these contacts are joined, also many that were refused with `arrangement contains an
  unresolved bridge`. A new joint so short that three points do not give its circle is stored as an `EllipticArc` instead of an `Arc`. The same for a plate that
  passes inside the rim of a hole closer than the tolerance: between the two points where its joint meets the rim it now uses the edge of the
  rim (it had an edge of its own there, 3 to 90 micrometres long). **Refused:**
  a contact that would still be left out of a face, which was returned undivided or with a hole beside the joint: `arrangement contains an
  unresolved bridge`, `a cell beside a joint is too small for the tolerances of this face` (joints of a millimetre on a face of kilometres, or in
  a model in millimetres on a face of metres) or `a joint did not become one edge of both of its faces`
  (also where a joint stops and goes on, and its two faces hold different edges on the place between).
- **Fixed (error):** a flat plate against a cylinder, where the distance to the curve could not be bounded next to a fold, ended in a
  `TypeError` (`multiple values for argument 'reason'`). It is now the refusal that was meant, `unproved_evaluation`, with
  `cause: fold_distance_unproved` in its details.
- **Changed limits, same results:** the planner's record of its own code may hold up to 120,000 objects, and as many references between them,
  instead of 100,000 of each (owner decision 333, 2026-12-30). The model's incidence, which is part of the record, has a bound of its own of
  120,000 and is no longer counted with the code (owner decision 336, 2026-12-31). When the record needs more, a plan that was asked to use worker processes is made without
  them. Measured with a plate and straight members of one axis edge: 2,000 members fit, before up to 45. For still larger models the limit
  of the model state walk (100,000) comes first.
- **Changed, same names and results:** `import anygeometry` loads 126 submodules instead of 174. The other 48 are loaded on the first use of one of
  their names: `anygeometry.NAME`, `from anygeometry import NAME` and `anygeometry.MODULE` work as before and give the same objects. They are the
  prepared and authored data queries, sketches, editing, overlaps and similar, which the planner's own processes never need. A planning process takes a
  census of all loaded modules before it starts workers; it now has 99,666 objects to look at instead of 119,844 (limit 160,000). The import is
  faster, and the first use of such a name takes the time that its module needs to load. **Seen only by code that looks
  without asking for the name (`vars(anygeometry)`, `sys.modules`, `inspect.getattr_static`):** such a name or module is not there before its first use; after it, the name stays bound.
- **Faster, same results:** `plan_intersections(..., reuse=store)` now also remembers the pairs of neighbouring patches of one cylinder,
  cone or extruded wall. They were calculated again on every call, because their answer depends on whether the two faces are on one sheet;
  that is now part of the key. After a small edit of a pipe with 240 patches and 54 members the plan takes 2.4 s instead of 68 s. The first
  plan takes as long as before. Still calculated each time: two flat plates in one plane, and two rectangular patches of one cylinder that
  meet along a side and are not on one sheet. Bytes stored by an earlier version are refused, as after any change of the package.
  A store can change how often and when the cancellation callback is asked.
- **Fixed (wrong answer, missed contact):** a `Cylinder` or `Cone` face whose outline goes past the stored height or sweep of its surface, as
  the walls of a SAT import do (stored height 1). The stored patch was taken for the face: a plate crossing past it was missed without a message
  or cut partly, `query_intersection` said `DISJOINT`, and `project_to_face` was wrong by the distance to the patch. The planner, the queries,
  the projections, containment, the sampled trim, the survey, the volume cut, the plate fields and the trimmed charts now decide such a face over what its outline
  encloses. The stored face is not changed by a question; faces cut by the planner get a fitting patch as before. **Changed result:** parameters of
  such a face past its patch lie outside 0..1 (`face_support_point` of them is the point), and `support` of its trimmed chart is the surface that reaches round
  the outline. **Refused** (`outline_past_patch`): an outline past the tip of the cone or more than once round a partial sweep, a face with another chart than its
  surface, a saved contact inside the face, and outlines whose reach cannot be decided. With the
  experimental trim options on such a face is refused too, unless the answer names the end where the contact is cut. Faces within their
  stored patch are decided as before, to the last bit.
- **Fixed (wrong coordinates):** the contact of a straight member with a flat face that goes on past the unit square of its `Plane`. The point was right, its
  face parameters were those of the nearest point of the unit square ((1, 1) for (2, 1.5, 0) on unit axes). **Changed result:** they are those of the point, as
  for an edge. An attachment still holds 0..1, and such a station is still refused with `AttachmentStationMismatch`.
- **Fixed (refused):** `Cone.local_uv` and `project_to_face` at the tip of a cone whose axis is tilted. The tip lies off the axis by the
  rounding of its coordinates, and the direction of that rounding could not be certified: `the reported turn of the azimuth is not
  certified`. Every azimuth names the tip, so none is asked for there. Points beside the tip are decided as before. **Not changed:** a
  wedge with the tip of its cone as a corner is still refused by the boundary walk (`angular_loop_membership`, `angular_loop_lift`)
  where the tip is rounded off the axis or the end of the cone, mostly away from the origin.
- **Fixed (wrong answer):** `project_to_face`, `project_to_face_many`, `closest_point`, `face_contains_uv`, `face_trim_loops_uv` and
  `punch_hole` on a flat face that goes on past the unit square of its stored `Plane`: a face made by `add_face` with unit axes, or with
  the axes that a SAT or GeniE import gives it, and a plate of `add_plate` whose four corners are no parallelogram. They answered only
  inside the parallelogram of the two axes: the point (2, 1.5, 0) of a 4 x 3 m plate with unit axes had the distance 1.5 m. A hole of such a
  face now follows the right piece when the face is split. **Changed result:** the coordinates of a point of such a face past the unit
  square lie outside 0..1 (`face_point` of them is the point); they were cut off there. `face_local_uv` is bounded as before, and faces
  within the unit square of their `Plane` have the same answers to the last bit. **Refused:** a point of such a face whose
  axes are so nearly parallel that no pair of coordinates names it within the tolerance.
- **Fixed (wrong answer):** `face_normal` at `u` or `v` above 1 pointed to the other side of the face: its difference step turned back to 1.
  Such coordinates name points of a face that goes on past the unit square of its surface. Within 0..1 nothing changes.
- **Added:** several flat plates that do not cross each other can be cut against one NURBS shell in one call of `plan_intersections`
  and `apply_intersections`. Before, two or more plates with a NURBS face were refused. The plates end inside the shell; each cut is
  continued to the edge of the shell, as for one plate. The result does not depend on the order of the plates, and a plate that meets
  nothing is left as it is. Refused by name: plates that touch or cross (or are within the length tolerance of each other), plates in one
  plane, a plate that reaches past the edge of the shell or into a hole of it, a plate with a closed cut inside it, cuts that would meet
  on the shell when continued to its edge, more than one NURBS face, and a shell that was cut before.
  `plan_imprint` and `query_intersection` take two faces and are unchanged.
- **Faster, same results:** everything that uses the exact section of a plane and a NURBS face. The exact arithmetic now uses whole numbers
  with one common denominator. The numbers, the refusals and the work counted against a limit are the same. One plate against a
  NURBS shell takes a quarter to a third of the time.
- **Faster, same results:** `plan_intersections` and `apply_intersections` with a NURBS face. One call looked at every face again
  each time it looked at the model, up to 64 times. A face that was found valid is now not checked again in the same call, as long as
  the face, its edges, their end points, the tolerance and the work limits are the same. One frame in a 12 x 6 m shell takes about
  half of the time. A call that was refused only because these repeated checks used up its work limit can now pass. `plan_imprint`,
  queries, calls with two NURBS faces and calls without a NURBS face are unchanged.
- **Faster, same results:** `project_to_face` and `project_to_face_many` on trimmed `Cylinder` and `Cone` faces whose
  edges are cut by a cylinder, a cone or a plane. Each point was decided by an exact walk along the whole boundary, 17 to
  190 ms per call. The pieces of the boundary that the walk halves are now kept with the face, with outward-rounded bounds,
  and a point that is clear of all of them gets the walk's own answer by comparing numbers, usually in well under 1 ms. Points
  close to an edge, every refusal and every doubt still go to the walk, and the first point on a face always does.
- **Fixed (wrong answer):** `plan_intersections` and `apply_intersections` no longer miss, without a message, a flat plate that crosses
  a cone through or near its axis (a radial stiffener, a diaphragm), parallel to a straight line of its wall, or along its rim. Rounding of the
  corners turns the straight lines of such a section into very sharp curves, which were dropped. Where the calculation used so far
  finds nothing for a plate and a cone, a second one gives the whole line within the pair tolerance (1e-9 m), or nothing if the
  two are proved to be apart, or a refusal: `a plane that passes close to the apex of a cone meets it in a curve that is not
  certified at this tolerance`. A member that ends within the tolerance of the wall of a pipe or cone has its contact; it was
  missing when the stored end was a rounding short of the wall. No tolerance is new. What was found before for a plate and a cone
  is unchanged. **Changed result:** a member with both ends on a curved wall has two contacts where it often had one. **Newly refused:** some
  models that got no line or contact before, when a later check does not accept the new one (more often 1 km from the
  origin), plates that come within 1e-6 m of a cone without a crossing, and some crossings of plates whose spline edge
  has a cusp or a fold. **Not found, as before:** touches in a point
  and lines under 1e-6 m at the edge of the tolerance, and the rest of a line of which a part was found.
  See [Plates that the search by angle misses](docs/QUADRIC_INTERSECTIONS.md#plates-that-the-search-by-angle-misses-and-member-ends).
- **Added:** `anygeometry.oriented_normals`, a module imported by its own name. `oriented_face_normal` gives the normal of a face at local
  coordinates, on the side that the face has in its middle. It is for plates between four sides, whose map can fold at an inward corner:
  there `face_normal` turns over although the plate does not. `flat_face_normal` tells whether a face is flat and gives its one normal.
  Both raise `GeometryError` for some faces and places. What they answer, when they refuse and what they do not look for is in the text
  of the module. `face_normal` is unchanged.
- **Added:** `IntersectionSurvey.approximate_lines` and `.approximate_contacts` say which lines in `loose` and which `contacts` were
  calculated for display only (warped and NURBS plates): `(face_id, path_index)` for the path `dict(survey.loose)[face_id][path_index]`, and
  indices into `contacts`. They are also there for a pair that was given up
  later and is in `refused` alone. A line or contact that is not named is exact. Everything else in a survey is as before, and plans
  are not touched.
- **Added:** `anygeometry.plate_fields`: the fields of the plates between the lines where other plates and members meet them, from an
  intersection plan or survey. Each field has its cells, outline, openings, sides, shape and size, what ends inside it, and codes for
  what is not known. Helper cuts and seams within one surface are removed. The module is imported by its own name;
  `import anygeometry` and the planners do not load it, and their results are unchanged. See [Plate fields](docs/PLATE_FIELDS.md).
- **Added:** `anygeometry.plate_openings`: flat rectangular plate fields with rectangular openings, sharp or rounded, are divided into the
  rectangles between the edges of the openings, extended along the main direction. Each side of a part says which lines of the model
  lie on it, or that it is open there, and each part has what of each plate is in it as polygons. Any other field with openings is
  returned undivided, with a reason. The module is imported by its own name.
  See [Plate fields](docs/PLATE_FIELDS.md#rectangles-round-openings).
- **Fixed (wrong answer):** two flat plates in one plane that meet along a part of an edge are connected along all of it, also in
  models that are turned out of the axes and at slanted edges. Rounding of the points made the polygon overlay lose a part of
  the contact or all of it, so `plan_intersections` connected a part of the joint, or nothing, without a message, and
  `query_intersection` gave a shorter line, `TOUCH_POINT` or `DISJOINT`. Edges count as touching within the length tolerance
  of both plates (1e-9 m; 1e-12 of the size for a plate over 1000 m), decided in exact arithmetic; no tolerance is new. Plans
  that had the whole contact are bit-identical. So are queries, unless the line was in pieces (it is one line now), was not longer
  than the tolerance (it is a point), or the chart of a face does not give its corners back within the tolerance. **Changed
  result:** a gap of at most that tolerance is a contact now; it was left open without a message. What cannot be decided is
  refused with `coplanar_contact_unresolved`. See [Flat plates in one plane](docs/coplanar-boundary-contact.md).
- **Changed result, was silently wrong:** `plan_intersections` with members, or with other operands than one flat plate and
  one NURBS face or two NURBS faces alone, looked for contacts of a curved face only near its edges. A plate or shell
  that crosses a NURBS shell in its bulge, and a plate or beam that crosses a cone face with its apex above the rim, was
  left out without a word: the plan was made and applied, nothing was cut. Such a plan is now refused and the error names
  both faces, or the face and the edge of the beam. (Two NURBS shells alone have a route of their own, which cut such a
  crossing correctly in the pairs tried, before as now.) The same goes for a face on a cylinder, a cone or an
  extruded surface with one rim that goes round and no second one: it counts as the whole stored surface (a cone stored up
  to its apex as the part from the rim to the apex, another cone also on to the place of its apex; on a profile that closes only
  in a part of it that part, whatever `u_range` the surface is stored with).
  Neighbours that only come near are still planned when they are proved apart: a flat plate down to 0.001 mm, also one that
  goes round the curved face with a notch or an opening, a curved panel, sleeve or skirt round it, two shells
  beside each other down to about 3 mm (4 m shells) or 10 mm (12 m) when they rise by 20 % of their width, and 7 or 20 mm
  at 40 %. **Refused although nothing touches:** what comes nearer than that, what touches the stored length of a pipe wall or closed
  extruded surface with one rim on the side of the rim where the face is not, and anything between a cone band with one rim and the place of its apex.
  A proof counts as one candidate pair and one predicate, if the policy limits them. `survey_intersections` named the
  pairs of NURBS faces already and now names those of the other faces too. Models of planes, ruled surfaces, and
  pipes, cones without their apex and extruded surfaces that have two rims or a seam are planned exactly as before. See
  [General intersection contract](docs/general_intersections.md). **Known limit:** for a wall whose spline profile has two
  separate loops, a plate on the other loop or on the stretch between can be refused although it is clear.
- **Changed result, was silently wrong:** `plan_volume_cut` left a curved face out of a submodel when only its interior
  reaches the box. It is now refused with `VOLUME_SURFACE_UNSUPPORTED`. A box that a curved patch between four
  curves, or a closed ruled surface beyond its trim, only comes near can be refused as well. So is a flat four-sided patch
  whose samples are so uneven that it goes beyond its straight edges and into the box, when the box round all its edges misses the
  volume. Not corrected: when that box meets it, such a patch still counts as the plate within its outline. A cylinder, cone or
  extruded face with a single rim was left out too. **Known limit:** a completely flat ring stored as a closed ruled surface
  with only its inner rim as edge can still be left out by the volume cut and counted clean by the strict audit, as before;
  the planner and the survey refuse such surfaces.
- **Fixed:** `strict_audit` called a model clean when a cone face was crossed between its rim and its apex, or a cylinder
  or extruded surface with a single rim beyond that rim, also by a curved patch between four curves, and when a flat four-sided patch with uneven
  samples meets such a face beyond its own straight edges. (Beside any other face that part of such a patch is still not seen, nor is it by the
  planner: a known limit, see [General intersection contract](docs/general_intersections.md).) The component partition called two parts independent then, for
  the cone and the cylinder (it refuses extruded surfaces, as before).
- **Fixed:** faces that lie side by side on one NURBS surface can be planned and applied together with members, also
  when faces of other surfaces are among the operands (`plan_intersections`, `apply_intersections`), so a plate that is divided along its stiffeners can
  be prepared. Such a plan was refused with `analytic cylinder intersection needs two Cylinders`. The faces need what they
  need without members: whole shared edges, and under `CONNECT` one Sheet or a declared joint; the refusal now names what
  is missing. Faces and edges stay as they are, and a member on a shared edge gets the one attachment that it gets on the
  edge of an undivided plate. Overlapping faces, faces that meet only at a vertex, and members that touch a NURBS face
  away from its edges are refused as before. See [General intersection contract](docs/general_intersections.md).
- **Fixed:** `apply_intersections` on a clone from `clone_prepared_geometry` keeps the clone's source lineage when the
  plan leaves every face as it was, for example when it only attaches a member to a plate edge.
  `query_prepared_material_source_transfer` refused such a clone with `no current authenticated immediate source/clone
  lineage`, so a NURBS plate with a member on its edge could not be meshed. Edges keep their source route only where
  their definition is identical. The query refuses as before after a plan that changes or replaces a face, with a changed
  source or clone, after a change inside a caller's transaction, and when a face, such as a cone or an extruded curve, has no
  complete native definition to compare. A later application or clone of such a clone no longer refuses with `source
  transport requires committed models` while an earlier source has an open transaction: that source's route is left out,
  and the query refuses for it. Applications and their geometry are unchanged. See
  [General intersection contract](docs/general_intersections.md).
- **New:** a face on a NURBS surface may be trimmed by the intersection curves of two NURBS surfaces together with straight
  edges of its chart, also with holes. Such a face was refused unless its loop was one closed curve, or its only hole was one
  in the full chart square. It is checked with certified boxes and rational arithmetic: edges that cross, touch or come
  closer than the chart tolerance, a hole that is outside or turns the same way as the outer loop, and everything that
  is not decided, are refused with the reason. `GeometryModel.face_contains_uv` answers for it with exact numbers, and
  refuses within the chart tolerance of a trim. **Not available yet, and refused with
  `nurbs_curve_faces.CurveTrimmedFaceUnavailable` (a `GeometryError`):** points and normals of the face, splitting its edges, projection,
  `measure`, material regions and charts for the mesh, moments, closed shells, sketch planes and intersections. A query
  of an intersection gives `UNCLASSIFIED`, a survey lists the face as refused, and an audit names it and is never clean.
  Display, volume cuts, shell details and certified hydrostatics refuse with their own error types, as for other surfaces.
  A selection by box, area or centroid leaves the face, and a sheet or part that contains it, out and names them as undecided
  in its diagnostics (`undecided` in the MCP provider's `select`); a command that selects in this way is refused, and so is a
  selection by distance. Only when the certified bounds of the face are clear of the region asked for by a millionth of the
  largest coordinate and size involved is the face left out without a word. Volume cuts follow the same margin. By centroid a
  sheet or part with such a face stays undecided also when the face itself is far away, because its centre depends on the face.
  Models without such faces keep their answers. Files with such a face cannot be loaded by older versions.
- **Fixed (wrong answer):** a hole of a flat plate cut by a NURBS shell could be given to the wrong piece, and
  `validate_topology` accepted it, when an edge of the hole was level with a joint of the cut to within the joint's own
  gap (about 1e-12 m; at most the length tolerance). At a joint the edges end within the tolerance of each other, not at
  one point; the ray that decides on which side a point lies passed through that gap. Rays are now counted against the
  closed boundary, or the next ray is used. The same count was wrong in the validation of plane faces with section
  curves, and in the point queries of NURBS faces trimmed by section curves; both are corrected. Where main refused such
  a model ("hole is not strictly inside the outer loop") it is now cut.
  Now refused, where main gave an answer that was not certified: a face with a straight side that passes through the
  joint of two other sides, and a cut of a NURBS face that passes through a joint of its boundary. The strict audit no
  longer certifies two plane faces as clear when they cross through a joint. Known limit, as
  before: a line that touches a section curve exactly at a knot of the shell is not reported as a contact. All other
  results are unchanged.
- **Added:** `survey_intersections` now shows, for display only, where a warped four-point plate crosses a flat plate or
  a straight beam, and where a NURBS face crosses a flat plate. The lines are in `loose` under the warped or NURBS face,
  with both faces as owners; a side of a warped plate that lies on a flat one is in the arrangement of that one. They are
  approximate and not claimed to be complete: the new field `IntersectionSurvey.approximate` names every such pair that was
  calculated, with or without a line, unless the two are certainly apart. A pair whose calculation or check fails stays in
  `refused`. **An empty `refused` therefore no longer means that every crossing was found:** ask `IntersectionSurvey.undecided`,
  which holds both. Plans and their refusals are unchanged. See
  [General intersection contract](docs/general_intersections.md#looking-at-a-model-that-is-refused).
- **Fixed:** a path or a tolerance of integers or single floats, given directly (models hold floats), could leave its answer for the equal
  path of floats. `QuadricSupport` and the supports of a `CylinderIntersectionCurve` keep all their numbers as floats, and the
  kind as a plain string. Only a curve whose support was rebuilt with numbers of another type is affected: its plan has another
  `content_checksum`, and a packet of it from before is refused.
- **Faster, same results:** the final certification of curvilinear mesh cells on NURBS surfaces. The hull of a surface
  patch (`NurbsSurface.knot_patch_hull`), the derivative intervals and, for quadrilateral cells, the finite-element
  map and the bilinear part of the source map are calculated in integers, and the hull from the controls of the active
  knot spans only. Every number, receipt and refusal is the one of before. In the measured case, a 12 x 6 m cubic
  panel with 622 cells, the certification takes about 3.5 times less time. Surfaces with repeated interior knots gain
  less, because their enclosure keeps its general route: 1.4 times for constructed cells on a closed conical tube.
- **Fixed:** the slope of a NURBS x NURBS intersection curve (`chart_derivative` and its bounds) was refused on some segments
  with "continuous derivative denominator is not separated from zero", although the curve is smooth there, and with it every
  face trimmed by such a curve. The bounds are now contracted a second time, about the local origin the segment was
  proved with. Values that were given before are the same bit for bit.
- **Changed result:** `measure` gives the area and centroid of a face as it is trimmed, holes taken out. A four-sided
  face without holes was integrated over the whole `(u, v)` square of its surface, so the trim was ignored: a 4 x 3 m
  plate on a stored `Plane` with unit axes measured 1, a half bow cut at the deck measured 40.52 m2 instead of 29.75,
  and each half of a split face with a stored ruled surface measured the area of the whole. Other faces were measured
  as the polygon of their sampled loops: an L-shaped plate without a stored surface measured 15.0 m2 instead of 7, a
  curved trim on a cylinder or NURBS surface was flattened. Areas that were right move by the old sampling error, up
  to about 4e-4 of the value (the whole bow 40.5217 to 40.5265 m2, a cylinder plate of 30 degrees by 1.1e-5);
  rectangles and polygons that were right are the same to rounding. Straight-edged, cylinder and cone plates are 20 to
  800 times faster (0.4 to 4 ms each); faces trimmed by plane-section curves take up to 0.9 s, against 0.3 s before,
  and finely sampled stored surfaces some seconds.
- **New refusals:** `measure` raises `GeometryError` for the area and centroid of a face it cannot measure: a curved
  loop without four sides and without a surface; a warped plate with holes; a boundary that lies off the face's
  surface by more than the model's tolerance, or by more than 1e-5 of the face's width; a curved part of a stored
  Coons or ruled surface without a display map of that part; a four-sided mapped face whose edges are not the sides of
  its `(u, v)` square to within 1e-8 of its size; a NURBS surface that is folded or cannot be integrated within the
  trim's `(u, v)` box; a stored surface with several hundred unevenly spaced samples per side; a loop that goes round
  a cylinder or cone without a seam edge; loops that leave no area; a face too thin, or too far from the origin for its
  width, for its coordinates to carry an area. A four-sided face without holes that is warped by more than 1e-9 of its
  width is measured as warped even within the model's tolerance. Selection by `area` leaves a refused face out, and
  ordering by `area` puts it last. The values are refined quadrature, not certified bounds. The distance to a face and
  its normal still read the `(u, v)` square.
- **Known limits of the new `measure`:** some constructed faces that measured about right before are now refused:
  straight edges stored as NURBS curves on a sliver 0.1 mm wide or less some 8000 km from the origin (edges from
  `add_line` measure); a flat trim on a stored ruled or Coons surface bent by about 1e-7 m that far out; a stored ruled
  or Coons surface with several hundred unevenly spaced samples per side, or with a notch that the trim passes by; a
  NURBS surface folded or steeply curved inside the trim's `(u, v)` box but outside the trim; and, with a model
  tolerance set far looser than the default, a support that is inset from or off its trim by about that much. Two
  constructed cases give a slightly wrong value without a refusal: a slightly perturbed display map on a slender stored
  ruled surface some 8000 km out (area wrong by 5e-8 of its value, centroid by up to about 1e-6 m), and a peak of a few
  nanometres inside a flat face without four corners (centroid off by 2e-9 m). A curved part of a stored ruled or Coons
  surface, such as a half left by splitting a twisted one, has no route yet.
- **Changed result:** one plate against one NURBS shell (`plan_intersections`, `apply_intersections`) is no longer refused
  because of the size of the model. Where the cut starts or ends at a plate edge, or where one of its pieces ends at an
  edge or knot line of the shell, the point was located to a fixed share of the length of the cut or of the patch, and
  its joint has the fixed size of the length tolerance: from a cut of about 1 to 6 m on (a 12 x 6 m shell) the plan was
  refused ("the intended joint is not inside a strictly interior component of its neighbourhood", "a contact with the
  joint neighbourhood is tangent, ambiguous or on an edge", "edges ... not certified disjoint", "not certified simple")
  or used up its box budget. Such a point is now located more closely, only where a check would otherwise refuse and
  inside the same limits; an extra attempt that fails, and the refined validation of plane faces, are not counted, up to
  one more budget. No default, tolerance or check changed; a model that was applied gets the same result for at most
  the same work. Long thin plane faces with such edges can now be validated as well. `query_intersection` and
  `plan_imprint` follow: such a pair is `CROSS` where it was `UNCLASSIFIED`. Where the crossing runs through the start
  of a closed section curve the query raises "wrapped or noncontiguous native query component needs a composite curve
  definition", as it already did for small models.
- **Added:** `share_intersection_steps(model, operands, policy=..., reuse=store, stage=..., share=...)` lets several
  processes calculate the steps of one intersection plan, with `IntersectionReuse.take_new()` and `merge(data)` to
  exchange them. The plan and every refusal are those of one process that plans with the same steps in its store. See
  [General intersection contract](docs/general_intersections.md#planning-with-several-processes).
- **Changed result:** `derivative`, `chart_derivative` and `chart_derivative_witness` of a NURBS x NURBS intersection
  curve (`NurbsSurfaceIntersectionCurve`) follow the curve. Speeds were taken from the middle of the box in which each
  station of the curve had been proved, and such a box can be some per cent of its segment: in the measured cases
  speeds were up to 9 % and rates on the second chart up to 12 % wrong, without a warning, and an area inside such a
  curve up to 0.8 %. The stations are now narrowed first. A derivative that is not known to 2**-40 of its largest
  component is refused; in the measured cases the error was at most 2e-16 of the length of the vector,
  and 2e-14 for the advisory witness.
- **Changed result:** the same derivatives at the stations between segments, where the speed jumps. All three give the
  next segment of the stored curve, and at the end of a piece the last segment that belongs to it. An edge that ended
  at such a station had the speed of the segment after its end, and `chart_derivative` gave a value between the two
  sides. A float that is the rounded value of a station, as `breakpoints()` gives them, is read as that station by
  these methods; the side depended on the way it was rounded. Only 0 and 1 are always the ends of the piece. The bounds
  read a float as it is. Points, chart positions, bounds and saved curves are unchanged. A derivative
  moves by about as much as it was wrong: one that was right to rounding is the same or differs in the last bits. The
  certified intervals of `chart_derivative_bounds` were and are true; they are as wide as before.
- **Added:** `closest_point_normals(model, face_id, points)` gives the unit normals at the closest points of many positions
  in one call, bit for bit those of `project_to_face` and `face_normal` for one position, and says for which positions.
  It answers feet inside a `Plane` face and inside a trimmed full-turn `Cylinder` face; everything else, and every
  refusal, stays with the single calls. No existing answer changes.
- **Added:** `survey_intersections(model, operands, policy=...)` finds, for display only, every crossing it can in a
  model whose plan is refused, and names the operands that it could not calculate. It is no plan and cannot be applied;
  `plan_intersections` refuses as before. `IntersectionReuse.send_interim(callback, seconds)` gives out the finished
  steps while a plan is calculated, so that a calculation that is stopped does not lose them. See
  [General intersection contract](docs/general_intersections.md#looking-at-a-model-that-is-refused).
- **Fixed:** the cuts of cones, extruded faces and pipes keep the signs of the zeros (`0.0`, `-0.0`) of their own
  supports. The kernel shared one plan between supports that are equal but for such signs, so a cut, and the
  `content_checksum`, could depend on what the process, or the same call, had calculated before. The result is now that
  of a fresh process; in a model where equal supports have other signs of zero, each cut has its own.
- **Added:** `IntersectionReuse` also remembers the steps on patches of cones and on extruded faces (splines, oblique
  extrusions, equal-arc lofts), and those of beams on a spline. Until now they were calculated on every call. After an
  edit beside a cone of 12 patches through 12 decks a plan with the store takes 2.3 s instead of 6.1 s (16 s without a
  store).
- **Added (opt-in):** `plan_intersections(..., reuse=store)` with an `IntersectionReuse` recalculates only the steps
  that an edit touched. The plan, or the refusal, is the one of a call without the store. `IntersectionReuse.to_bytes`
  and `from_bytes` carry the store to another process of the same installation. See
  [General intersection contract](docs/general_intersections.md#planning-again-after-an-edit).
- **Fixed:** the exact area of a flat face with round sides no longer takes over the caller's `decimal` settings (traps,
  rounding, exponent limits), and a cut between a plate and a pipe keeps the signs of its own zeros (`0.0`, `-0.0`)
  instead of those of an equal pipe met earlier in the process. With Python's default settings no value changes.
- **Faster, same results:** the beam step of `plan_intersections` selects its candidate pairs by arrays. A cancellation
  callback is asked once for each group of pairs left out (at most 4096), as the face step does, not once for each pair.
- Finding the closest point on the boundary of a face with elliptical sides is faster (`project_to_face`, and meshing
  of cylinders cut by plates): an `EllipticArc` whose box is farther away than the best point so far is not searched, as
  an `Arc` already was not. The answers are the same bit for bit. A side that cannot hold the answer no longer refuses
  the whole question when its own search refuses.
- **Changed result:** a flat face now ends at its round sides (arcs, elliptic arcs, splines) for an edge or member that
  meets it, not at the 16 chords by which each side was sampled (owner decision 290). A contact in the strip between
  a chord and the side was wrong: beside a round hole a member that ends or passes there, up to 0.5 % of the radius
  inside the opening (for a half circle a side), was certified as touching the plate; on a plate with a round outer side
  a contact as close to the rim was missed. This concerned straight members, arcs and splines alike. A plate without a
  stored plane, whose chart can fold out over a round notch, no longer counts a place in the notch as plate.
  A `Straight` edge at such a face is now settled like a curve: contacts within tolerance of a side are found, with the
  diagnostic `plate_contact_within_tolerance`. A `LineRange` edge and an arc that is drawn off its circle (see below)
  have no search at the sides: their samples there go by the tolerance, with the same diagnostic. That is no promise of
  every such contact: at a plate without a stored plane one just beside a side can still be missed, or be reported twice.
  Contacts between a round outer side and its chords carry the diagnostic too: the connection planner still goes by the
  chords, and connecting such a member attaches it or stops with an error.
- **Added:** `extract_model_closure(..., model_id=...)` names the working model's UUID, so that two processes extracting
  the same source state get the same working document and one can adopt the intersection plan the other made. Without it
  every extraction still gets a random UUID.
- **Changed result:** a `Spline`, arc or `EllipticArc` edge that ends on a side or a corner of a flat face is no longer
  certified `disjoint` from it (owner decision 287). The trim of the face knows no tolerance, so rounding decided:
  about a third of such ends had no contact. Where the curve has no contact with the face at an end or at a passage
  through its plane, the distance in space to the closed face now decides. Also found: a curve that ends beside a side
  and comes within tolerance of it further on, and a curve that goes through the plane beside a side and grazes it.
  This holds for rounded bilge arcs that end on a side too; what already had a contact there keeps its answer. On a plate
  with a round outer side it also finds the contacts just inside that side, in the strip that the chords of the trim cut
  off (up to about 0.2 % of the radius). Such a contact carries the diagnostic `plate_contact_within_tolerance`:
  connecting the member attaches it to that plate or stops with an error. Refused (`curve_plane_contact_refused`)
  instead of certified clear is a curve whose distance differs from the tolerance by no more than rounding, about 1e-14
  of its coordinates, of the radius of an arc or of the size of the plate, and one that keeps within some tolerances beside a curved side for a
  long way. Only for sides that are lines, `LineRange`s, splines, arcs or elliptic arcs. A curve that keeps within
  tolerance of the plane of the face for its whole length, outside the face, and ends on its side is still answered
  `disjoint`.
- **Changed result:** a contact of a curve beside a flat face, within tolerance of its material, now has the distance to
  the material as residual in the component and in both certificates, not the smaller distance to the plane. This also
  holds for the grazing touches that were found before. The face parameter names the foot of the contact on the plane,
  which there is up to the tolerance outside the material (or the nearest place of a chart that ends sooner).
- **Known fault, not changed:** some arcs are drawn a little off the circle through their three points: very flat ones,
  and some with two points very close together. Near the origin that is counted from about 2.3e-13 on: some arcs with a
  radius over 500 units and all over about 1000 (a rise of 1/500 of a span of 20), not ordinary camber. Farther than 64
  units out it starts at a radius of about 16 times the largest coordinate. Such an arc
  keeps the answers it had against a flat face: at a side of the plate it can still be certified `disjoint` though it
  is in contact, and a contact beside a side keeps the distance to the plane as residual. So does every curve at a
  plate with a side that is drawn off its circle by more than the margin of that side. Both are judged at nine places
  along the arc and by its radius, not by a proven bound: an arc or side that is slightly over the limit only between
  those places is treated as any other, and gets the new answer. At a plate with a round side both now have the contacts
  of their samples to the tolerance (first entry); at a plate with straight sides only the fault stands.
- Connecting a face or sheet to a member, in that order, no longer raises `ValueError` where the member meets the plate
  within tolerance only, and an attachment of the member to another plate there no longer hides that it is loose.
- **Changed result:** the area of a loop across the seam of a full-turn `Cylinder` or `Cone` chart is right. Neighbouring
  edges could be read on different copies of the chart; `MaterialDomain.area_loop` was then off by a multiple of the
  height, at times with the wrong sign, and `arrange_material` answered with a wrong area or refused the face ("hole
  probe has no unique certified material owner"). Such faces are now answered with their area. A loop round the axis,
  for which there is no area, is refused by `area_loop` itself. Loops off the seam keep their
  areas bit for bit. A `GeometryModel` never accepted a face across the seam ("self-intersects") and still does not.
- The material area of a trimmed `Cylinder` or `Cone` face that nothing cuts (`query_trimmed_surface_charts`,
  `arrange_material`) is found faster: 432 faces of a tripod in about 13 s instead of 36 s. The stored loop is one simple
  loop there, so the sign of its area tells the material side and no test point is needed. Areas and cells are
  unchanged, and loops that cross or touch themselves, are open or run round the axis are refused as before.
  Only loops of straight and elliptic edges are answered so.
  **Changed result:** a valid face with a part only a few tolerances wide, beside which no test point could be placed,
  is now answered; it was refused ("probe step crosses or cannot clear another boundary", "hole probe has no unique
  certified material owner" or a walk that gave up). Faces of very small area and arrangements with an explicit
  `max_predicates` work as before.
- **Changed result:** a `Spline`, arc or `EllipticArc` edge that starts or ends on a flat face, leaves it and comes back
  through it within 1/256 of its parameter range now has both contacts, in both directions (owner decision 279). It
  could be answered with the contact at its end alone, for example an arc of radius 10 m that is back after 0.2 m.
  The rule is the one for cylinders and cones below: the second contact is left out only while the curve stays within
  1000 tolerances of the face (0.01 mm at the default; up to twice that beside a side or over a hole). Within that,
  as rounded coordinates of a bilge arc cause it, the answers are unchanged: the second crossing can be reported in
  one direction and not in the other, and so are those of a curve that comes back later. Beside a hole or a side the distance to the material counts only when all
  sides of the face are lines, `LineRange`s, splines, arcs or elliptic arcs; otherwise only the height does. Where
  that distance would take too long to find, the second contact is reported.
  One kind of contact past a hole or notch is still missed, as before: that of a curve that has not left the tolerance
  of the plane when it gets there.
- The side of an edge on which the material of a trimmed `Cylinder` face lies is proved faster on faces with many
  boundary edges. An edge certainly apart from the whole step to the test point, in height or in angle, is told by
  comparing kept boxes of the edges instead of by an exact walk each time, so the long first step is also used on such
  faces. Cells are unchanged. **Changed result:** where the exact walk gave up on an edge that is in fact apart, the step
  is now accepted, so a refusal ("probe step crosses or cannot clear another boundary") can become a proved answer.
  An arrangement with an explicit `max_predicates` works as before.
- **Changed result:** a straight member or edge is no longer certified `disjoint` from a flat plate that it touches
  within tolerance (owner decision 279). The exact clip decides without a tolerance, so a member through a point on a
  plate's side was outside it whenever rounding said so: 30 of 60 such members. Now found: members through a side or a
  corner, also those up to a tolerance outside it; members that end within tolerance of the plate at a flat angle,
  also on a quad whose corners are 1e-8 out of plane; members that run along a side, which were missed or reported for
  a part only (the rest may be a component of its own); and the other teeth of a notched plate where a member that
  crosses one tooth stays within tolerance of the plane. Such a contact has the kind `TOUCH_POINT`, or that of an
  overlap, a member query carries the diagnostic `plate_contact_within_tolerance`, and `tolerance_used` is the plate's
  own where that is larger (plates of more than 1000 m). Contacts that were reported before keep their place, and
  every answer for a member that clearly crosses or clearly misses the plate is the same bit for bit. Two things
  remain: a stretch in the plate's plane still ends where the member crosses the side, although what follows may be
  within tolerance too, and a touch in a single point is not reported beside a stretch. An edge query against a plate
  that carries its own boundary map answers with the contact, where it raised `GeometryError`. **Changed refusals:** a
  member just outside the tolerance is refused (`plate_contact_within_tolerance_undecided`) where the rounding of the
  coordinates decides it, a band of 1 % of the tolerance 1e4 m from the origin and all of it at 2e6 m, or where the
  corners of the plate lie off its plane by more than the member's distance beyond the tolerance. It is answered all
  the same where the contact would be part of one that is reported, with this plate or another. `connect` and
  `imprint` of one member and one sheet stop with an error and leave the model as it was when such a contact is not
  attached, or a stretch not in full: often for a member that ends within tolerance at a flat angle or runs just
  outside an oblique side. Queries of members that cross or miss the plate take 0 to 5 % longer, of members in or
  almost in its plane up to 10 %, and of members along a side 20 to 40 %, where the answer used to be incomplete.
- Planning intersections with trimmed full-turn `Cylinder` faces is faster: whether a point of a curve lies in the face
  is answered from kept boxes about the face's boundary (as `project_to_face` already does for its points), and the
  exact walk along the boundary runs only for points close to it that the boxes do not decide. The boxes are proved in
  exact arithmetic, now also for a point outside the face and for a point on its edge, and for every point within the
  rounding error of the curve's own point. They are used after one exact walk of the face has given an answer they agree
  with. Of 13,809 questions of a tripod model 91 % need no walk. The point itself is formed once per question instead of
  twice. Answers are unchanged. **Changed result:** a point that the walk refused at its work limit can now be answered,
  when the boxes prove it.
- **Changed result:** a straight line, `LineRange`, arc or `EllipticArc` edge against a `Cylinder` or `Cone` face, and
  a `Spline` edge against a `Cone` face, no longer answers `DISJOINT` when it passes through the face, dips into it
  or touches it between two samples (owner decision 267). A long line through a narrow tube was often missed. The
  places where the curve is within tolerance of the surface are now found as roots of a polynomial, and cut by the
  real sides and holes of the face, so `DISJOINT` is proved. It is answered without sampling, with the algorithm
  `curve_quadric_roots`. A dip that stays within tolerance is one `TANGENT`, a deeper one both crossings. A curve
  that ends on the face is one `TOUCH_POINT` at its end, in both directions, also where it leaves the face
  tangentially; such an end was reported as `CROSS`, as `TANGENT`, several times or not at all. That one contact
  also stands for a crossing or touch near the end, as rounded coordinates cause it: within 1/256 of the curve's
  parameter range, and only while the curve stays within 1000 tolerances of the face (0.01 mm at the default, but no
  more than a hundredth of the face's least radius, and no less than two tolerances; up to twice that where it passes
  beside a side or over a hole). A curve that goes further away in between, such as a member that starts on a pipe and
  leaves through its far wall, or one that passes a hole, has both contacts reported. A curve that only
  grazes the face and goes through the surface beside it is `TANGENT`; on a flat face it is still `CROSS`. What
  cannot be settled is `UNCLASSIFIED` with `curve_quadric_contact_refused` and a reason, and so is a member with such
  a curved edge. That is a contact that only the very edge of the face comes within tolerance of; one at the tolerance
  itself, within rounding; a curve that runs
  close along a side for a long way, or next to very many or very complex sides; one that comes too close to the tip
  of a cone; a radius below 16 tolerances; one that meets a face whose sides reach beyond the height range of its
  cylinder or cone, out there; and a spline of degree above 20 for which the samples find no contact. Far
  from the origin, where rounding exceeds a hundredth of the tolerance (beyond about 1e5 units at the default 1e-8),
  it is also a contact whose kind or number that rounding could change, such as a touch next to a side, or one that
  rounding could put beyond the tolerance; and where it exceeds an eighth, everything but a clean crossing and an
  end that is certainly within the tolerance.
  At a weld line, where a side of the face is the intersection curve of two pipes or of a pipe and a cone, the side is
  followed by chords with a proved margin, from how strongly the two surfaces bend and the angle between them. So a
  member that ends on the weld line and leaves along it is decided like any other. Only where that gives no margin, as
  on the intersection curve with a Bezier wall or an extruded ellipse, or right where two pipes of equal radius touch,
  is the side known by boxes alone. A curve that runs along such a side is then answered from samples if they find
  contacts, with the diagnostic `curve_quadric_contact_sampled_not_proved` and the reason: such an answer can count
  one contact as two or miss one. If they find none, the curve is `UNCLASSIFIED`, never `DISJOINT`.
  A crossing that was reported once and rightly named keeps its numbers. A member with a curved edge that touches such
  a face is still answered `CROSS`, now also where the touch was missed; `connect` then attaches it at that point or
  refuses.
- **Changed result:** a `Spline` edge against a `Cylinder` face now follows the same rule. It was answered only from the
  exact places where the curve passes through the endless cylinder. So an end on the pipe was found only if rounding
  put it on the right side, a touch within tolerance was `DISJOINT` or two crossings, and a spline that runs along the
  pipe within tolerance was `DISJOINT`. Such an end is now one `TOUCH_POINT`, in both directions, such a touch one
  `TANGENT`. A curve that stays within tolerance of the pipe over its whole length and meets the face is `UNCLASSIFIED`,
  unless the one place where it passes through is its only contact. Splines of degree 4 to 20, and splines against a face
  with a weld line, were always refused and are now answered; a higher degree is still refused. The reasons to refuse are
  those above, reached sooner for a spline that runs along a weld line, and samples never answer for it. An answer that already had these contacts,
  rightly named, is unchanged. A spline that meets a cylinder face at one of its sides is a `TOUCH_POINT` there, as
  before, now for every degree and position of the pipe; other curves, and splines on a cone, are `CROSS` there.
  A proved contact of a spline with a cylinder or cone is no longer refused where the spline has no direction, as at a
  cusp or an end with a repeated control point.
- **Changed result:** the intersection of two NURBS surfaces may now also end where an edge meets an inner knot line, of
  the other surface or of its own: half a bow against a deck or bulkhead over the full width with a knot in the centre
  plane, or a quarter pipe against a half pipe. Such a pair was `UNCLASSIFIED`; now it is `CERTIFIED`, and
  `query_intersection` answers `CROSS`, when the surfaces have only that one point in common across the knot line. It
  stays refused when a second piece starts there (`two curve pieces end in the same point where an edge meets a knot
  line`) or when no curve ends there (`an edge meets a knot line in a point that no certified curve contains`). A pair
  that stays refused for another reason can take longer than before, because the query goes on where it used to stop: 14
  of 1,500 queries with random partial pipes needed 2.0 to 7.1 s instead of 0.06 to 2.3 s. Of the 252 that are now
  certified, 48 needed 2.0 to 6.2 s. All 1,500 together: median 0.63 s instead of 0.41 s, total 1,274 s instead of 928
  s. The search goes on for at most 750 cells past the first such point; then the pair is refused with `the search was
  stopped 750 cells after a point where an edge meets a knot line`. Fine surfaces can reach this limit: pairs with a
  surface of 16 x 16 spans were certified, some with 32 x 32 spans are refused. Pairs that were certified or disjoint
  give the same result bit for bit (compared: 1,200 random queries, of which 715 had an answer before).
- **Changed result:** some certified intersection curves of NURBS surfaces could not be evaluated, saved or loaded, and
  `query_intersection` answered `UNCLASSIFIED` for them. This happened when a surface with a cropped parameter range
  ended the curve inside a knot span ("the box of segment ... passes a knot line"), and when the box of an end point was
  wide ("station ... is not proved to be one point"). Both now work. Example: a curve that ends on the edge 0.5 of a
  surface with the range 0 to 0.5 and its inner knot at 0.875. Curves that could be used before are unchanged.
- Planning intersections with trimmed `Cylinder` faces is faster: that a plate's cut of the cylinder lies within a thin
  band about a plane is now proved once for the whole curve, from the rulings of the plate, instead of by many halvings.
  Where the short proof does not decide, the halvings run as before. Results are unchanged. **Changed result:** a cut
  that the halvings could not prove within their limits, and that was refused, can now be proved.
- **Changed result:** the intersection of two NURBS surfaces may now end where an edge of one surface meets an edge of
  the other, or in a corner of a surface. Such a pair was `UNCLASSIFIED`; now it can be `CERTIFIED`, and
  `query_intersection` on two such faces answers `CROSS` with the curve. Examples: a bow against a cambered half deck
  or a half bulkhead whose centre edge lies on the bow's own centre edge, or a pipe that begins on another pipe's
  edge. An end lies on two edges only when that is proved exactly; of two edges 1e-16 m apart, the inner one ends the
  curve. Pairs that were certified or disjoint before give the same result bit for bit (compared: 24 certified results
  of the design's case list, every query of the existing tests and random pairs), and saved files keep their format.
  Imprints and connections still refuse such curves. Still refused: a curve that touches an edge without crossing it,
  an edge that lies on the other surface, and an end that also lies on two knot lines. **Changed
  refusals:** four reasons are new: `the surfaces touch in a single point where edges meet`, `the surfaces meet in a
  single point, and which edges and knot lines pass through it is not decided`, `the curve ends where two edges or
  knot lines meet or almost meet, and which one ends it is not decided`, and `an edge meets a knot line in a point of
  both surfaces, and whether a curve ends there is not decided`. A refusal can take longer than before, because the
  query goes on where it used to stop at such an end: up to 0.5 s in the measured cases, except two pipes of equal
  radius whose curves cross each other (2.8 s instead of 0.6 s in one order).
- Planning the intersections of flat plates with cylinders is faster. Whether the cut of a flat plate lies in a given
  plane is now first proved once for the whole cut, by an exact bound from the plate's own straight lines (2,452 such
  questions of a tripod model: 0.3 ms each instead of 49 ms). Where that does not prove it, the stepwise proof decides
  as before. Answers are unchanged. **Changed result:** a cut for which the stepwise proof reached its work limit
  ("not proved within the tolerance band") can now be proved to lie in the plane.
- Trimmed `Cylinder` and `Cone` faces are qualified faster (`query_trimmed_surface_charts`: 432 cylinder faces of a
  tripod model take less than a third of the time). The side of an edge on which the material lies is first proved
  with a point far from the edge, which needs far fewer halvings than one 32 tolerances away; it starts at the longest
  straight or level edge of the boundary and must be proved clear of every edge, its own included. A face with one
  loop that nothing cuts is asked once per direction instead of twice, and integrated once. Cells and areas are
  unchanged bit for bit in 432 tripod faces and in every random face that was answered before. **Changed result:** a
  face whose first edge does not admit a point close beside it (some cylinder-cylinder intersection curves: "left-hand
  probe cannot be certified") is now answered when another edge of the same boundary proves the side; the answer is
  the one given before when the loop started at that edge. More generally a refusal of the close points may become a
  proven answer, and a refusal that came only from the arrangement's copy of an uncut loop (equal to the stored one to
  rounding) is gone.
- **Changed result:** `GeometryModel.face_normal` is right just before the upper end of `u` or `v`, between 1 - 1e-8
  and 1 (owner decision 270). Points on a face's edge that are projected with `project_to_face` often come back
  there. The forward step shrank to rounding noise, so 7 % of 7,040 edge points on 160 random four-sided panels gave a
  normal more than 0.1 degree wrong, up to 180 degrees, or raised "degenerate normal". The exact derivatives of
  `face_normal_many` are taken there now, and the largest error on those points is 4.3e-5 degrees. A NURBS face, a
  surface type of your own and a derivative that is only rounding take the full backward step used at exactly 1.
  Normals at every other `u` and `v`, exactly 1 included, are unchanged bit for bit. What remains: next to a collapsed
  side (a cone's tip, a NURBS sphere's pole) a normal can still be wrong or refused. A single point there that was right may
  now be wrong; none was found in 27,000. Next to a corner where a side stops with zero speed, the normal now follows
  the surface at that very point; before, it could be that of the surface about 1e-6 further in. With coordinates far
  larger than the face it may be refused there, where it was 10 degrees or more wrong. Less than 1e-6 before a joint of
  a folded side, the normal is that of the plate the point lies on, not of the next one.
- **Changed result:** a member query now answers a straight edge against faces that straight-line clipping
  refused, and no longer leaves them out of a complete answer. Answered: a `Plane` face with arc, spline or
  elliptic arc trim; a `Cylinder` face bounded by rulings and circles about its axis; a ruled or Coons face with
  four straight sides. Where another face of the sheet gave a contact, these faces were dropped and the answer
  was certified complete without their crossings; a ruled or warped face then stayed unattached after `connect`.
  Where no other face gave a contact, or the target was such a face alone, the answer was `UNSUPPORTED` and is
  now the contacts or `DISJOINT`. A member lying in a curved-edged plate reports the stretch it covers and keeps
  the contacts with the other faces.
- **Changed result:** whatever still cannot be answered stays visible on every sheet, not only on sheets with a
  NURBS face. This covers cone, extruded and curved-sided ruled or Coons faces that the member may meet,
  contacts close to a touch, members running in a ruled or Coons face, and curved members a face refuses. The
  contacts found are kept, the certificate is incomplete (`classified` is false, `member_material_incomplete`),
  and imprint, connect and contact-only refuse the result. Sheets of planes and cylinders that connected before
  because the batch planner did not need the refused face are refused too.
- **Changed file format and changed refusals:** a saved curve between two NURBS surfaces that was found by the general
  route is now proved from its own data when it is used; it no longer has to match what the current engine would
  compute (owner decisions 252 and 266). A later change to the engine's subdivision therefore no longer makes saved
  curves unreadable. Such a curve is written as `anygeometry.nurbs-intersection-curve.v2`: the fields of v1, plus
  which segment each station was computed from. Points, derivatives and bounds are bit-identical after loading.
  Files in v1 still load; their stations are the same exact points, and a published point can differ in the last
  digit (at most 3.6e-15 m measured). An older ANYgeometry refuses v2 with `unsupported curve encoding`. Data that
  does not prove itself is refused with `this saved intersection curve cannot be proved from its own data (...);
  compute the intersection again`, where the brackets name the claim that fails; damaged data used to be refused
  with other words. A file may state the curve in either direction; a reversed one used to be refused. Loading
  shows that the curve is complete from end to end, or closed. It does not show that the two surfaces have no other
  common curve: queries, imprints, connections and contact transport ask the engine for that, as before. Curves of
  the scalar route, which are all that an imprint creates today, keep v1 and their files byte for byte.
- `project_to_face` is faster for points on the edges of a full-turn `Cylinder` face trimmed by straight edges and
  plane cuts (40,880 such points of a tripod model: 175 s to 14 s in four processes): a point within half the
  tolerance of a vertex, or of one edge and clear of the others, is proved not to be inside without an exact walk
  of the whole trim. Points, parameters and distances are unchanged bit for bit. **Changed result:** as for points
  inside (below), such a point may now be answered where the exact walk gives up at its work limit. None was found
  in 10,480 random points.
- **Changed behaviour:** `origin` and `normal` of a `BezierDirectrix` or `EllipseDirectrix`, and so `profile_origin`
  and `profile_normal` of an `ExtrudedSurface`, are read-only in every model, new ones included (owner decision
  261). A direct write now raises `ValueError: assignment destination is read-only`. It used to pass silently and
  changed the extrusion coordinate of every point (for an ellipse also the curve itself), with no new revision
  and no call of a change hook. Results are the same.
- **Changed behaviour:** a point or a face's surface can no longer be written in place in a model that has been
  through one of these (owner decision 257): a rolled-back transaction; `restore_topology`, `restore_design`
  or `clone`; an undone or replayed feature; `apply_intersections`, `apply_plane_split` or `apply_volume_cut`;
  `clone_prepared_geometry`, `set_prepared_face_corners` or `declare_prepared_sheet`; a translational ring
  imprint and its prepared copy; `copy_entities`, `insert_model`, `mirror_entities` or a pattern. The arrays
  are read-only there, as in every other model: such a write now raises
  `ValueError: assignment destination is read-only`. It used to pass silently and moved the geometry with no
  new revision and no call of a change hook. After `restore_model_transfer` the same holds for two derived
  arrays of an extruded surface; the others were read-only already. After a rollback the model holds the same
  records as before the transaction, not copies. Results are the same.
- **Changed result:** a `Spline`, arc or `EllipticArc` edge against a flat face (a `Plane`, or a four-sided
  topology patch whose sides lie in one plane) no longer answers `DISJOINT` when it touches the face or dips
  through it between two samples, as it did for most positions of a touch and some of the dips up to 1e-6 m. The
  height above the plane is now examined at its turning points: a dip that stays within tolerance gives one
  `TANGENT` contact, with the diagnostic `curve_touches_flat_face`, and a deeper one both crossings. One touch
  is no longer reported as two or three crossings a few nanometres apart. A contact that cannot be settled, such
  as a touch within rounding of the plate's edge, is `UNCLASSIFIED` with `curve_plane_contact_refused`, and so
  is a member with such an edge. The certificate's `separation_bound` can be smaller than before. A curve that
  ends on the plate, such as a bilge arc running out on it, keeps its answer around that end: with rounded
  coordinates such an arc can dip a few micrometres through the plate and come back some millimetres from its
  end, and that second crossing is still missed where it was missed before. The exception is an arc that ends
  exactly on a plate's edge and is evaluated a rounding error outside it: 7 of 1,400 random rounded bilge arcs,
  all about 100 m from the origin, go from `DISJOINT` to one contact at the arc's end, the answer the same arc
  already had when stored in the opposite direction, and `connect` then accepts the member instead of raising.
  Of 482 ordinary curve and flat face queries, one changed its contacts (a crossing reported twice is now
  reported once) and 57 changed only in a smaller `separation_bound`. Faces that are not flat also keep
  their answers, and there a miss between samples is still possible. An elliptic arc against a four-sided patch
  no longer raises `AttributeError`. `plan_imprint` refuses to connect a member at a touch unless the connection
  planner places it exactly once, which it seldom does; before, it connected nothing, or at two points.
- With the sector endpoint incidence opt-in active (`experimental_sector_endpoint_incidence`, off by default),
  a cylinder or cone face queried before with the opt-in off could still answer where a fresh model refuses
  (`input_range`: a nonzero coordinate below 2^-64). The kept trim of a face is no longer reused under the
  opt-in, so both refuse. Nothing changes with the opt-in off.
- `project_to_face` is faster for many points on one face of a full-turn `Cylinder` trimmed by straight edges
  and plane cuts (no holes; not when an edge is extremely steep or there are dozens of edges): after the first
  point found inside, points clearly inside are answered from kept boxes around the trim instead of an exact
  walk of it (8-20 ms a point before). Points, parameters and distances are unchanged bit for bit.
  **Changed result:** where the exact walk gives up at its limit of 4096 steps (`angular_loop_membership`), such
  a point may now be answered, with the proved answer, after an earlier point of the face was found inside; on an
  unchanged model a first question still refuses. Found only on extreme shapes, for example a cylinder more than
  1000 radii long that is tilted against the world axes.
- A change hook that is a method of an object keeps working after an `apply_intersections` on a preparation
  epoch has failed (owner decision 242). The epoch was restored with a copy of the object, so the object
  itself heard of no later edit, and `remove_change_hook` did not find the hook. The epoch also gets its
  own vertices, edges and faces back, not copies whose coordinates could be written. An interrupt at the very
  end of such an application also gives back the right to a first preparation; the same plan applied
  again left the epoch without its preimages.
- After an interrupt (Ctrl-C) an edit is either undone, or it stays and the change hooks receive it (owner
  decision 242). This holds for `transaction()`, `set_document_settings`, edits of the feature history,
  `restore_topology`, `restore_design` and the hooks of `apply_intersections`. Undoing it also puts
  `last_change_set` and `last_structural_validation_diagnostics` back and drops a spatial index that the
  commit had begun to change; it is built again when needed. An interrupt between the commit and the hooks,
  or between two hooks, no longer skips hooks, and one just before the first hook no longer leaves the model
  refusing every later edit. An interrupt as the hooks end no longer makes later saves in the thread refuse
  models outside the supported input range. The interrupt still reaches the caller. As before, an interrupt
  inside a hook skips the hooks after it, as can a second interrupt. `restore_topology` and `restore_design`
  also finish what they had begun to install when an interrupt comes. An ordinary `apply_intersections` that
  is interrupted in its hooks still has no receipts afterwards. Not covered: plane splits, translational
  ring imprints, bounded NURBS joints, prepared sheets and existing material call the hooks as before; and a
  hook that is a built-in function, such as `list.append`, can keep the hooks after it from being called.
  Known limit, as before: when the interrupt comes as `apply_intersections` or a feature replay ends its
  publication, a save made while the interrupt is still being handled can refuse such a model; it works
  again afterwards.
- `face_moments`, `enclosed_volume` and `hydrostatics` added a hole stored in the outer loop's direction instead of subtracting it
  (area 1.25 instead of 0.75 for a unit square with a hole of 0.25). The direction is now decided exactly, or certified for loops with
  section edges, and either one gives the same moments; an undecided direction is refused. `closed_shell` reads holes the same way:
  a shell whose bore walls, or the plate that closes a hole, face into the material is reported as inconsistently oriented (a bored
  box of 48 had the volume 80; with a closing plate two errors cancelled and the volume was right, and is now refused), and a
  shell whose cap holes are merely stored the other way is accepted. A shell in which a face with holes has an arc, a spline, a
  retained line or another edge or surface without moments is read as stored, as before. Holes stored against their
  outer loops give bit-identical results. The first moments of a face with section edges and a hole take up to about a second longer
  (the direction is then kept).
- **Changed result:** `hydrostatics` and `float_at` no longer use the shell of another state of the model
  when a transaction is open or was rolled back (decision 234 (coordinator)). The model revision is the same in
  all three states, and the shell cache was keyed by it: a valid 0.5 m3 box gave -0.5 m3 inside a
  transaction that mirrored it, or after its rollback. The cache is now neither read nor written while a
  transaction is open; calls outside a transaction still use the cache and, unless a wrong entry
  was left there, give the same numbers; calls inside one compute the shell every time.
- **Changed result:** plans are made and applied on committed geometry only. `propose_repair`,
  `validate_repair_plan` and `apply_repair` of the cleaner refuse with a `GeometryError` while a
  transaction is open, and a review made inside one gives no right to a plan afterwards. `plan_commands`
  refuses with `STALE_REVISION` and `apply_plan` with `STALE_PLAN`. Before, a plan made from rolled-back
  geometry was accepted: a snap limited to 0.01 moved a point by 0.6, and a "delete edges up to 1.5 m"
  batch deleted a 3 m edge. `apply_plan` inside a transaction used to end in `INTERNAL_ERROR` after
  it had changed the model.
- **Changed result:** `find_coplanar_overlaps` inside a transaction finds the overlaps of the edited
  geometry; it searched the index of the committed geometry and could miss them. `audit_changed_region`
  inside a transaction is a blocker (`CHECK_FAILED`), not a clean report on the last commit; change
  hooks run after the commit and audit as before. `strict_audit` and `audit` inside a transaction still list
  their findings, but always with a blocker (`CHECK_FAILED`, `open_transaction`): a clean report on geometry
  that is rolled back later has the revision of the committed model and looked valid for it. They no longer
  report `SPATIAL_INDEX_INCONSISTENT` because the committed index does not follow the edit yet.
  `strict_audit_parallel` runs in one process there; its process pool refused the model and lost the findings.
- **Changed result:** a `KeyboardInterrupt` or `SystemExit` raised by a change hook still reaches the caller,
  but no longer undoes the committed edit of a `transaction()` (decision 235 (coordinator)). Before, the model
  went back to the old revision after hooks had seen the new one, and the next edit got the same revision
  number for other geometry; a spatial index built earlier kept the undone edit. Ordinary exceptions in
  hooks, exceptions inside the transaction and refused commits behave as before.
- **Changed result:** `apply_intersections` on a preparation epoch that is new, or whose provenance is still current,
  calls the change hooks last, after its receipts (owner decision 242). A step that fails still restores the
  epoch, but no hook has seen the new revision by then. A hook that is interrupted no longer undoes the
  application, nor anything the hook itself did, such as adding or removing a hook or clearing the
  replacement log; this is as for a hook that returns or raises an ordinary exception. The face and edge
  preimage queries and `set_prepared_face_corners` refuse inside a hook as before, the last with another
  message. If the application covered every face with `face_connections` on, the same plan applied again and
  `has_current_intersection_preparation` see the finished application there, and `clone_prepared_geometry`
  copies its face preimages, but not its edge preimages. A hook that changes the document, for example with `reserve_id_state`, makes these
  receipts stale; before, the application failed. Other applications keep their order.
- NURBS x NURBS queries: the published numbers are now checked, not only the proof boxes behind them. A point on
  an intersection curve is accepted only when the point and the (u, v) on BOTH surfaces, as the float64 numbers
  returned, agree within the tolerance in exact arithmetic. Before, one (u, v) could be wrong while the stated
  residual was near zero (measured: 3.4e-5 m on a bow crossed by a cambered deck). Changed results: such points
  are corrected; `query_intersection` now answers `cross` for certified crossings that it refused with
  "two-support witness enclosure exceeds the model length tolerance"; a point whose parameters float64 cannot
  place accurately enough (seen on a 3e8 m strip, and at coordinates of 5e6 m, where neighbouring float64
  numbers are almost the tolerance apart) is refused; `max_residual` covers the point and both surface points at
  the published parameters, against each other and against the certified box, and `max_enclosure_width` is the
  width of the certified point box instead of a copy of the residual, also in the certificate of the whole
  result; `bounds(t, t)` returns a box within the tolerance where one is reachable; a point no longer depends on
  the other points requested in the same call. A point at a float station that was right when asked alone is
  unchanged or, at coordinates of several 1e6 m, can be refused, because the numbers must agree with the whole
  certified box and not only with the true point. One asked together with others now equals the one asked alone,
  which can be less refined than before but always within the tolerance. So a policy with `curve_fit_residual`
  far below 1e-9 may now find a curve end asked in a batch too coarse where it passed by chance before.
  Known limit, unchanged: `evaluate` and `chart` of a saved curve read every station as float64. A `Fraction` or
  `Decimal` that float64 cannot hold is rounded first, which can miss the requested station by more than the
  tolerance on a very long curve (5.6e-9 m on 3e8 m). The prepared shape of a curve reads such stations exactly.
- A member on a sheet with a `NurbsSurface` face is no longer reported as completely answered when one of
  the faces it may meet refused. `query_intersection` used to drop that face whenever another face gave a
  contact and return `CROSS` (or another contact kind) with a complete certificate, and imprint or connect
  then attached the member without the missing contact. The found components and kind are kept; the
  certificate is now incomplete (`classified` is false), the diagnostics add `member_material_incomplete`
  with the refusals, and imprint, connect and contact-only refuse the result. A refused face does not
  count when its bounds are known to hold it and are separated from the member; a face whose bounds cannot
  be relied on (for example a Coons face with a curved edge in a side of several edges) always counts.
- Batch planning bounded a NURBS face by its boundary curves when pairing it with members, and silently
  skipped a member that met only the interior of a bulging patch; apply then connected the sheet without
  that contact. It now uses the same reach test as the member query, so such a plan is refused (`curve
  contacts on this NURBS support are not certified`). A member inside the face's bounds is refused even
  when it does not touch it, and a `NurbsSurface` subclass face is never ruled out.
- Automation `imprint` refuses an answer that is not classified (`UNCLASSIFIED`) while planning.
- A face on a subclass of `NurbsSurface` was bounded by its boundary alone, so a query could answer
  `DISJOINT` for a curve meeting its interior. Its bounds now cover the patch.
- NURBS x NURBS queries refuse and exclude faster. The search stops at the first cell that can no longer be
  split, because from there only a refusal is possible; the reason now says how many cells were not examined
  (an edge lying on a shell, equal pipes and touching surfaces: under 1 s, before up to an estimated 90
  minutes). Many close surfaces without contact are proved apart by separating planes, decided in exact
  arithmetic on the control points (10 mm apart over 4 m: `disjoint` in 2 s, before no answer in 20 s); some
  much smaller gaps between curved surfaces are still refused. Certified curves and their saved form are unchanged.
- A face on a `NurbsSurface` support no longer ends in `AttributeError: 'NurbsSurface' object has no
  attribute 'local_uv'`. `query_intersection` of such a face with a face that the certified plane x NURBS
  route does not take (a planar face without a stored `Plane`, such as one built from four lines; ruled,
  Coons and cylinder faces; a face sharing an edge with it) now returns `UNCLASSIFIED` with
  `nurbs_support_face_pair_not_certified`, and an edge query that reaches the missing inverse returns
  `UNCLASSIFIED` with `curve_surface_projection_failed` and `curve_face_support_without_local_inverse`;
  a member with an arc or `Spline` edge that reaches this refusal is `UNCLASSIFIED` as a whole. Straight and
  NURBS-curve edges are refused before it and are aggregated as before. The audits still block such face pairs and attachments and now name
  this refusal instead of the captured `AttributeError`. `face_local_uv`, `face_support_local_uv`, `face_local_uv_many` and
  `project_to_face` raise `GeometryError`. No call that returned a geometric answer before changes.
- New `anygeometry.mcp_provider`: the `geometry` domain for the `anyxmcp` host, registered as an
  `anyxmcp.providers` entry point. It wraps the automation protocol.
- `select_entities` compares a requested cardinality with the number of entities found, not with the number
  left after the cut at 1000.
- Plane faces trimmed by lines and curves of NURBS surfaces that lie in the plane (`CurveOnSurface` edges, e.g. a bulkhead along
  an iso-curve of the hull patch) are now certified in exact arithmetic, besides the check at 17 points per edge they had, and have
  face moments; so the starboard half of the curved bow example has an enclosed volume and hydrostatics. **Changed
  results:** such a face is now refused when its boundary crosses or comes within the length tolerance of itself, leaves the
  plane by more than the surface residual, has an end farther than the length tolerance from its vertex, or cannot be decided (work
  limits). Models holding such faces no longer load. Moments also need every such curve exactly in the plane (a model rotated by a
  general angle validates but has no moments). Faces that also have arcs, splines or world
  NURBS curves are sampled as before and have no moments. `strict_audit` reports a coplanar face pair with an in-plane curve as
  unclassified unless the boxes about their vertices and control points overlap by no more than the length and area tolerances.
`pyproject.toml` on main says version 0.4.7. Neither 0.4.6 nor 0.4.7 has been tagged or
published; the latest release is 0.4.5. The entries below are on main only.

- **Changed result:** `apply_intersections` (and `apply_imprint` through it) now refuses, with a
  `GeometryError` and an unchanged model, a `connect` or `imprint` application whose new
  `QuadricIntersectionCurve` edge computes a point off one of its two supports, or not finite (owner
  decision 220). Next to a fold the evaluator can lose precision: such imprints were applied with
  edge points up to 134 units away from the pipe. In the sample jobs 8 of 523 applied imprints
  were refused when this was made (such points at a fold on the base curve of the wall are corrected since, see the "wrong
  coordinates" entry at the top). The test is a sample of 16 parameters, clustered at the ends, against
  `TolerancePolicy.effective_surface_residual`. Known limits: it does not show that an accepted edge
  is right, since a point displaced along the curve next to a fold can lie on both surfaces; other
  curve classes are not checked; `query_intersection` and `evaluate` are unchanged.

- Exact branch stations (owner decisions 207 and 213). Where the stations that the float finder proposes on an
  intersection-curve branch do not correspond to the exact contacts, `roots_on` and planning now publish the
  exact contacts, each point proved within the tolerance of the curve's supports and of the other support,
  instead of raising "published stations do not correspond to the exact roots within the bound". Spline-wall
  joints with pipes and cones that have refused since PR 70, some only on computers without AVX-512, are
  answered again. A contact outside the curve's range never makes a station; a curve end is published for one
  only when the float finder proposed that end. Unproved cases still refuse, and inputs that were answered
  before are unchanged. Known limit: a pipe lying in the wall's base plane still refuses, now with
  `angular_loop_membership`.

- Checked evaluation (contract C, owner decisions 184 and 185). `evaluate_checked(t, tolerance)`
  on `CylinderIntersectionCurve`, `QuadricIntersectionCurve` and `BezierQuadricCurve` returns
  `evaluate(t)` bit for bit after checking each returned point: within `tolerance` of both
  supports and on its branch piece (within `tolerance`, or `4*sqrt(r_small*tolerance)` past a
  fold); otherwise it raises `CheckedEvaluationRefusal` (a `GeometryError`). Nothing is promised
  between checked points. `evaluate()` and planning are unchanged; the `roots_on` and
  member-support certificates are now documented as statements about the exact curve. Known
  limit: tall or wide Bezier walls against a pipe at tolerance 1e-12 have fold-end points that
  are refused although within tolerance (32 points on 16 curves of the sample). Cost (known
  limit): the curve's exact data is built in each call (no cache), so a scalar call costs about
  0.45 ms per point (median, ordinary joints at 1e-10); pass all parameters of an edge in one
  array call. Details: [Checked evaluation](docs/CHECKED_EVALUATION.md).

- Known limit of `evaluate()` (see the checked evaluation entry above; corrected since, see the "wrong coordinates" entry at the top): on some fold charts
  of the intersection curves it returns points far off the supports (hundreds of units and more
  in the repository samples). `evaluate_checked` is the opt-in check: it returns only points it
  has shown to be within the given tolerance of both (unbounded) supports, and raises otherwise.
  `CheckedEvaluationRefusal` is imported from `anygeometry.checked_evaluation`; it is not
  re-exported from `anygeometry`.
- Floating envelope (`anygeometry.floating_envelope.build_envelope`, PR 91): each face now
  contributes its actual straight outer loop instead of its four mapped corners, so unmapped
  triangles and polygons are admitted and intermediate edge vertices are kept (vertices, faces,
  volume and `identity` can change). New `planar_boundary_vertex_ids(geometry, face_id)`.
  Faces with holes (before, closed over) or curved edges, discontinuous loops and face selectors
  that are not positive integers of exact type `int` or a NumPy integer type (booleans and
  `int` subclasses such as `IntEnum` included) are refused with `GeometryError`. Unchanged limits: a
  self-intersecting shell is not detected, the volume is an uncertified binary64 sum, and face
  supports are not checked for flatness between the trims.
- Tripod face 51 (PR 89, owner decisions 192-196): `roots_on` now answers one case where a
  simple contact was published twice and it refused with `R4MemberSupportRefusal`, by dropping
  one fold-end or grazing station under strict proof conditions (not specific to the tripod).
  Known limit: a station seeded from a contact beyond the chart end and moved more than 16
  tolerances can be dropped.
- Nonparallel cylinder mitres refused since R4 are partly answered again (PR 86, owner decision
  187), only with every opt-in off and only where further conditions hold: some `node_identity`
  refusals are retried in the swapped order (returned curves are then parameterised on the second
  cylinder), and batch planning answers some near-miss mitres with a two-ellipse support. See
  [R4 default behaviour](docs/R4_DEFAULT_BEHAVIOUR.md).
- Fewer refusals (PR 84): two proofs, for an oblique plane support of an affine ruled branch and
  for a full-turn cylinder station just past the stored chart end, now succeed in some cases
  that were refused. Others still refuse.
- Fix (PR 85): the curve-face query could certify `DISJOINT` for an edge whose end lies on the
  face; on the sampled contact path it now keeps such an end as a contact, including on the upper
  and right sides of topology Coons faces (holes still excluded). Some built-in straight-sided
  Coons inversions are faster with the same results (measured workloads using them were
  3.4-4.5x faster, one run each).
- Planar polynomial `Spline` boundaries (PR 82, owner decisions 164-170), on by default: the
  material boundary sampling, chord, curvilinear cell and source-transfer queries can now qualify
  a `Spline` edge of a `Plane` face whose control points lie exactly in the face plane (degrees
  2-7). Further exactness, lineage and budget conditions apply; input outside them is refused
  with `GeometryError`. See [R4 default behaviour](docs/R4_DEFAULT_BEHAVIOUR.md), "Planar spline
  boundaries".
- Speed of cylinder certificates (PR 88) and structural preparation (PRs 90, 92), with matching
  outputs (after rebinding fresh model IDs): with PR 88 already in, PRs 90 and 92 took the tripod preparation of the ANYfem example
  from 65 min 13 s to 16 min 16 s (one run per build). Known limit: the full tripod GUI mesh is admitted but still exceeds the
  consumer's time limit (3,714 s against its default 1,000 s cap, one run). See
  [the measurement](reports/tripod_preparation_followup_20261221.md).
- R4 certified cylinder and cone decisions (PR 70, final fixes PR 72). The full R4 routes are
  opt-in context managers, off by default, but some default answers changed and some inputs
  are refused with typed errors (`TrimMembershipRefusal`, `AngularPatchRefusal`,
  `R4SupportRefusal` and its subclasses; all are `GeometryError`). Default cone and cylinder
  projection is slower than before R4. Geometry documents gain
  records that need schema versions 9-14 (interior edges 9, `rational_conic_span` 10,
  `retained_cylinder_branch` 11, `algebraic_trim_span` 12, interior-edge provenance
  `cone_cylinder_graph` 13 and `tangent_generator` 14). A document is still written at the
  lowest version that holds its records, so documents without them keep their earlier version.
  Details: [R4 default behaviour](docs/R4_DEFAULT_BEHAVIOUR.md).
- Ordinary joints answer again with every opt-in off (owner decision 150). Where an R4
  certificate refuses a plane/cylinder or cylinder/cylinder pair because it found no exact
  contact for the one published, or because the exact parallel verdict is a gap within the
  tolerance, the pre-R4 record is published if it is a single point or a ruling of nonzero
  length whose point or two ends lie within the tolerance of both stored supports (or the
  pair runs a descending full turn, as before). These answers are tolerance-based, not
  proved; the diagnostics counter `r4_unproved_main_answers` counts them. With every opt-in
  off there is also no plane/cylinder seam precondition, an undecided outgoing order falls
  back to the pre-R4 order, and `B2` no longer refuses coordinates below 2^-64. With any
  opt-in on, behaviour is as before this change. Of 105 test joints, 98 give the pre-R4 counts and one
  (a 4-segment offset branch) keeps the one-hole answer it has had since R4; six
  12-segment pipe joints still refuse, and with very tight tolerances at large radii on a
  partial window a contact can be refused. Pipes across a real gap and coaxial radii equal only within tolerance still
  do not join. See [R4 default behaviour](docs/R4_DEFAULT_BEHAVIOUR.md).
- Strict audit (owner decision 143): a vertex is excused as an edge end only when it is
  within the vertex coincidence tolerance of that end, in metres. An unshared vertex near an
  edge end but farther from it than that tolerance, and within the edge's incidence tolerance,
  is now reported as `AuditCode.VERTEX_EDGE_T_JUNCTION`, or as
  `AuditCode.INTENTIONAL_COINCIDENCE` where an ownership intent declares it (before, a vertex 9e-9 m from the end of a 100 m edge at a 1e-9 m
  tolerance was certified). `audit_changed_region` also reports the vertex pair the excuse
  relies on. The change can add findings and removes none.
- `query_same_support_material_disjoint_interiors` (owner decision 145): a hole bounded by
  quadratic pcurves (for example a circular opening next to a material seam) is admitted when
  exact control-hull tests prove it simple, strictly inside its outer loop and clear of the
  other holes; before, the query did not decide such faces. An admitted hole is left out of
  the decision: material of the other face inside it does not make the faces disjoint, so the
  answer can still be `False`. Curved outer loops, cubic
  pcurves, partial pcurve domains, curved holes that touch or overlap the outer loop or each
  other, and curved holes that share a vertex with anything else in either face stay
  undecided.
- Local approximation clearance (`query_local_approximation_field`, owner decision 144, PR 79). Spline
  (`BezierPath`) trim edges on planar faces get exact local bounds, so such selections can now certify. When selected
  faces share a trim edge, its occurrences count once if they are proved to be one curve (identical definitions, or
  the same exact Bezier control net up to reversal); junctions are decided by source vertex, not by coincident
  position, and each (own, branch) pair at a junction is certified separately. New typed refusals
  (`LocalApproximationNotCertified`), among them: shared source edge occurrences that are not proved one curve or
  disagree at an endpoint, an ambiguous endpoint correspondence, trim graph curves that meet at a point that is not
  one source vertex, and a face whose own loops and shared edges do not join two visits to one source vertex. Selections with straight trims and no shared edges keep their results, except
  where the earlier float box of a straight boundary tile missed an exact endpoint. Faces joined along an edge that
  pass the trim stage can still refuse, now in the later spatial stage (`whole-tile sheet/contact clearance
  unresolved`).
- Local approximation field, shared edges (owner decisions 153, 157, 163). Plane faces on exactly one plane that
  share a trim edge are joined exactly and no longer refuse at the spatial stage (same-plane rule, on by default;
  ledger kind `same_plane_shared_edge`). A plane meeting a single-span polynomial patch at an angle along one shared
  boundary edge can be admitted with an explicit slope, band and reach (`JointWedge`, ledger kind `joint_wedge`),
  but only inside `_local_joint_wedge.experimental_joint_wedge()`: opt-in, default off, and recorded in each issued
  record (`acknowledgement`). With it off, such joints refuse as before.
- Sector endpoint incidence for plane/cylinder rulings (PR 71):
  `r4_legacy_plane_cylinder.experimental_sector_endpoint_incidence()`, opt-in, default off
  (owner decisions 134, 137). Default answers are unchanged. Process-parallel planning workers
  run with it off, so a parallel plan can refuse where a serial plan with the opt-in answers.
  See [sector endpoint incidence](docs/SECTOR_ENDPOINT_INCIDENCE.md).
- Partial material loops (slots, saddles, pierced tubes, branch windows) on cylinders are
  certified and planned where they were refused before (PR 73). Loops it does not admit can
  still refuse (for example predicates `angular_loop_closure`, `angular_loop_source`, `partial_trim_source`); full-turn charts keep their earlier
  refusal. See [partial loop certification](docs/PARTIAL_LOOP_CERTIFICATION.md).
- Arc control after `split_edge` (PR 74): splitting an arc whose via point was authored
  retires that control role (`VertexRole.RETIRED_CONTROL`, `GeometryModel.retired_controls`)
  and keeps the point and any other role it has; authored points are never deleted (owner decisions 135, 138). The
  record is stored as the kernel extension `anygeometry:retired_controls`, with no schema
  change. Models that never split an arc are unchanged. See
  [arc control ownership](docs/ARC_CONTROL_OWNERSHIP.md).
- Faster default cone and cylinder projection (PR 75): bit-identical on 48,778 results,
  cone 7.0x and cylinder 4.7x faster than at the PR 70 merge, still about 6-8x slower than
  before R4.
- Reversed curves (PR 77): a reversed curve keeps a link to its authored curve
  (`reversal_of`, not stored in documents) and the planning paths decide reversed copies on
  the authored curve; other paths read the reversed copy as before. The reversed-curve checks
  refuse a non-finite tolerance and any input type outside an allowlist (exact Python
  `bool`/`int`/`float`/`Fraction` and NumPy bool, integer and floating scalars; tuples and lists of those; plain
  arrays of those dtypes) with a typed error (owner decisions 140, 141).
- New public `declare_prepared_sheet(model, face_ids, *, source, ...)` (owner decision 148): adds a structural sheet to
  an exact `clone_prepared_geometry(geometry)` clone and keeps the clone's owner source lineage. Opt-in, sheets only;
  epoch clones are refused and `GeometryModel.add_sheet` still invalidates the lineage. A refusal or a failure before
  publication undoes the declaration's own changes (an edit that caller code makes during the call is not undone); change hooks run after publication, and an edit a hook makes is a later edit
  that makes the lineage stale. Member declarations, epoch clones and lineage through `apply_intersections` are not
  covered. See [prepared sheet declaration](docs/PREPARED_SHEET_DECLARATION.md).
- Known limits on main:
  - Strict audit, declared junctions (owner decision 158): a declaration covers relations within
    max(the parameter floor, 1e-10 by default, of the member length; the effective length tolerance) along each member, so a second, undeclared
    crossing that close can be hidden (5 nm on a 50 m member, 50 nm on 500 m). Unchanged since before R4.
  - Opted-in parallel planning can fall back to serial on Python 3.14 after code has read
    `GeometryError.__annotations__` (any `@dataclass` subclass does): the host's code pin then differs from a fresh
    worker's. This affects speed only; results are the same.
- Python 3.14 or newer is required (`requires-python = ">=3.14"`, PR 65); 0.4.5 supported
  3.11 and newer. The compiled core wheel is `cp314-abi3`.
- `psutil>=5.9` and `threadpoolctl>=3.1` are required dependencies (used by the planner),
  in addition to NumPy.

- Quadratic route stations: `query_prepared_material_boundary_chords(..., exact_stations=True)` publishes interior
  station literals (uv and xyz) as the single nearest binary64 of the exact rational station; quadratic certification
  requires exactly that rounding. Default requests are unchanged.
- Quadratic material source cells: `certify_source_cells` (via `validate_prepared_material_curvilinear_cells`) now certifies literal
  T6 (6 ids) and serendipity Q8 (8 ids) cells, corner-first order with one shared midside per side, each quadratic boundary side
  bound by two half-interval references and checked for coverage over both halves; the whole quadratic reference map (strict
  Jacobian) and the physical approximation (existing error ceiling, local field, source binding) are certified by exact
  interval proof over the element. Straight-uv boundary sides only; curved trim sides, mixed linear/quadratic faces and
  periodic seams are refused. Linear T3/Q4 behaviour and results are unchanged. Design: `docs/QUADRATIC_MATERIAL_CONTRACT_DESIGN.md`.
- R4 supported input range: a cylinder or cone outside it is refused at entry
  (`TrimMembershipRefusal`, predicate `input_range`, reason `B1`-`B6`): binary64 storage; lengths, coordinates and
  tolerance in [2^-64, 2^64] (with every opt-in off a coordinate may be smaller, see the ordinary-joint entry); largest
  checked coordinate or length at most 2^52 tolerances; radius and height magnitude at least 8 tolerances; start angle
  at most 64 in magnitude; sweep magnitude greater than 0 and at most one turn.
- Fix: parallel planning was declined (and ran serially) since RS-1, because two constant lookups in
  `exact_predicates` were module dicts the planning ledger does not register. They are now immutable; no
  planning-layer change and no result change.
- Known limit (accepted 2026-12-02): a function cache of some thousand entries would make the package worker
  ledger decline (about 21 ledger identities per `sincos` and 15 per `atan` entry against 80,000; 3,000 `sincos`
  entries pass, 5,000 decline). No reachable path is known: the ledger is built only in the planner and worker
  children, and reuse is refused there once it exists; `tests/test_planning_function_cache_process.py` checks the
  cache stays small and closed for its fixture model.
- RS-1 exact canonical function reuse (`exact_predicates`): engines that carry `planar_arcs` node memos
  (`_num_memo`/`_num_alive`) now reuse pi through a cache of their own holding copies (before, they declined reuse
  and about 10,000 pi series per floating-tripod mesh were recomputed; every other engine sees the original pi cache
  unchanged), and `Canonical.sincos`/`Canonical.atan` share completed series between engines, keyed by precision,
  function, argument interval and the engine's pi state, replaying the series' own charges (and making the engine's pi
  at the same point) so values, exceptions, operation counts, budget exhaustion and `_pi` equal the uncached series; a
  hit whose pi the engine would now get differently runs the series instead. Results unchanged (floating-tripod mesh
  digest identical). Measured on the bench PC (2+2 runs): floating-tripod
  ring_split 102.1 -> 69.7 s, wall 696.3 -> 667.9 s; on the second reference model (N2c) essentially no gain
  (ring_split 95.9 -> 92.6 s, wall 902.4 -> 900.9 s). Owner contract (2026-12-01, C1 + C2 + C2b + C4): a `Canonical` engine is used by one thread at a time;
  callers do not write or delete private state of `Fraction` or `Box` objects; an engine's `__dict__` is the plain dict
  Python made for it (no dict subclass installed or replaced) and its attributes hold plain `Box`/`Fraction` values; no trace, profile or signal callback runs exact predicates on a thread while a
  series is open on it (C4).
  Engines that decline reuse (subclasses, instance hooks, changed namespaces, non-plain arguments) run the original
  code.

- N3 face lift (N3a plane, N3b cylinder, N3c cone): new public `display_tessellation.face_display_mesh(model, face_id, tol)`
  returning a frozen `FaceDisplayMesh` (points, triangles, chart, ring_vertex_count, source, sense, face_tolerance,
  deviation_bound, trim_sag_bound, degenerate_count) or a typed `DisplayTrimRefused`: the N2 chart mesh of the face's N1
  rings lifted by index onto its `Plane`, `Cylinder` or `Cone`, ring vertices the N1 samples bit for bit, cut points on
  the 3D N1 chords (T-vertices, crack-free to rounding), every certificate exact or closed-form (combinatorial coverage,
  footprint orientation, paired deviation `<= T_face`); the analytic trim is approximated by the N1 chords
  (`trim_sag_bound`), not covered. Owner decisions (2026-11-26, recommended options): T_face `tol.sag`, else
  `surface_residual` (plane), else `r_max (angle + a)^2 / 8 + surface_residual`; trim distance always reported, enforced
  only with `tol.sag`; `REFUSAL_CODES` unchanged (`TRIM_INVALID` with distinct fixed texts); D1-D4, E1 (deviation over
  the ring vertices a cut stands for, exact edge maxima), E2 (azimuths within rounding joined; never two N1 samples:
  `TRIM_INVALID`), E3 (at most 8 bisection rounds, then `TRIM_INVALID`). Cone (N3c): the mixed angle-height term as
  `|k| |Cov(theta, h)|` with an exact maximum over each triangle; a trim reaching the apex is `OUT_OF_DOMAIN`. Not
  re-exported from `anygeometry`. No change to N1 or N2 results; the N3c speed work keeps the plane and cylinder lifts
  bit-identical to 57dc038 (400-face cylinder lift-only 255 -> 219 ms). See docs/DISPLAY_TESSELLATION.md, "Face lift
  (N3)".
- N3 Codex round 1 (owner decisions H1, M1-M4, L1, recommended options): a D1 merge and the boundary-edge
  cancellation it allows must hold in 3D (the merge distance plus the cancelled length is added to `trim_sag_bound` and
  must be at most T_face, else `TRIM_INVALID`); a rounding-thin triangle is exempt only with an exactly zero normal (or,
  on a curved support, a sign undecidable within the support normal's rounding), otherwise its orientation is decided
  from the exact normal of the stored points (a fold is `TRIM_INVALID` at any world position); the cut points' rounding
  is counted in `trim_sag_bound`; planar, cylinder and cone deviation bounds fall back to origin-relative magnitudes
  (and, on a plane, an exact rational decision) where the world-scaled bound exceeds T_face; N2's ring-point and ring
  caps are enforced while the rings are sampled (`OUT_OF_DOMAIN`, N2's text). Changed results: `trim_sag_bound` of faces
  with cut points, `degenerate_count` (exempt triangles only), planar faces whose thin triangles truly fold through
  slab lines an ulp from a vertex (refused), far-from-origin faces refused by rounding alone (accepted); points and
  triangles of every other accepted face unchanged.
- N3 Codex round 2 (owner decisions H1, H2, M1-M3, L1-L3, P1, recommended options): a D1 identification and the
  chain cancellation it allows are accepted only within the rounding allowance `A_face` (Q8 wins: no accepted mesh has
  a boundary gap beyond rounding; `TRIM_INVALID`, new text); on a cylinder or cone the rings' unwrapped azimuth extent
  must be certifiably below 2 pi (`TRIM_WINDS_SUPPORT`, new text: a zero-winding loop over more than a turn covered the
  support twice); a magnitude domain for the lift (every nonzero ring-point coordinate and support parameter at least
  `2**-200`, else `OUT_OF_DOMAIN`), underflow-safe bound norms, exact orientation decisions without absolute floors
  (the exact normal scaled by a power of two) for every triangle the float filters cannot certify, and exact-to-binary64
  bounds rounded up; the E2 azimuth join threshold from support-frame magnitudes plus the stored coordinates'
  representation projected onto the radial plane (an axial translation changes no decision); the exact plane decision
  by exact squared comparison (a vertex exactly T_face off the plane is accepted); the test oracles admit an exempt
  triangle only under the module's exact rule; N2's ring and coedge budgets before the seam scan; the planar exact
  orientation behind a vectorised tight filter. No change on the bit-identity sets vs 8cb91bc (planar 1200-face fuzz
  and corpus, 1000 cylinder and 600 cone fuzz faces, every corpus plane, cylinder and cone face at both steps).
- N3 Codex round 3 (owner contract decisions C1-C3, 2026-11-27, replacing the r1/r2 H1 and M1/M3 rules where they
  conflict): C1 identifications are exact: a D1 merge only of cut points whose lifted 3D points are bitwise equal, a
  chain cancellation only with both lifted ends bitwise equal, coedge ends meeting bitwise; otherwise `TRIM_INVALID`
  (new text); the `A_face`-based `d + L` gate is removed and `trim_sag_bound` carries no identification term. C2
  translation invariance is not a requirement (a placement-dependent refusal is allowed; known limit: tripod skins
  moved by 1e4 or more are partly refused). C3 no orientation margin: a lifted triangle is kept only if certifiably
  positive over its footprint (exact normal; on a cylinder or cone a rational enclosure of the support normal with
  fixed-point cosine/sine enclosures), a triangle with an exactly zero normal is DROPPED from `triangles` and counted
  in `degenerate_count` (field meaning changed; dropped only when the kept triangles cover it, else `TRIM_INVALID`,
  new text), anything else is a fold. The ring cap is checked before the ring list is built. Changed results vs
  692e819: the grid-aligned polygon400_holes20 (both steps) and 7 of the 1200 planar fuzz faces (all in the private
  ulp-slab "extra" mode) are refused; 59 planar, 37 cylinder and 20 cone fuzz faces lose their zero-area triangles from
  `triangles` (everything else identical); tripod skins, the 400-face cylinder and every other corpus face unchanged.
- N3 Codex round 4 (owner standing approval, recommended option): a global injectivity certificate of the lift
  replaces chart-only reasoning for 3D non-overlap (Codex r4 H1: a notch narrower than the chord deviation, accepted
  with two lifted triangles covering one patch). A projection P back to the chart (plane: the float frame's linear
  projection; cylinder and cone: azimuth and axial coordinate in the float axis frame, all as exact rationals) must
  map the published mesh injectively: every published triangle's P-image positively oriented (on a cone `n . c`,
  not the support normal), the P-image of the lifted boundary a set of disjoint simple closed curves (exact
  predicates on the projected curves after a bounding-box sweep), exactly one loop positive. Otherwise `TRIM_INVALID`
  (new texts: "the lifted boundary is not simple", "not nested as the trim's", "a lifted triangle's projection back
  to the chart is not positively oriented", a point too close to the axis). The cylinder and cone test oracles check
  P-image overlap exactly. No change on the bit-identity sets vs 5c4d38c (planar fuzz and corpus, cylinder and cone
  fuzz, every corpus plane, cylinder and cone face at both steps; tripod skins and the 400-face cylinder accepted).

- N3 Codex round 5 (owner standing approval, recommended option): the lift's magnitude domain is symmetric (Codex r5
  H1: a cone of height `float max` overflowed `height |axis|`, its slope became 0, and a face was accepted with an
  understated `deviation_bound` and a folded triangle). Every ring-point coordinate and stored support number (origin,
  axis, plane vectors, stored frame directions, radii, height, sweep, start angle) must be finite and at most `2**200`
  in magnitude, else `OUT_OF_DOMAIN` ("a coordinate or support parameter is above 2**200 in magnitude, or not finite
  (the lift's domain)"); a non-finite or underflowed cone slope or face tolerance is `OUT_OF_DOMAIN` too ("a derived
  quantity of the lift is not finite, ..."; the docs' audit table shows every derived float quantity finite inside
  the domain, the largest below `2**894`). Speed of the round-4 injectivity certificate restored without changing
  any output: a scalar path for faces of at most 40 mesh points, exact normals shared between Q7 and the projection
  check, Q7's tight filter and a separating-axis filter on planes. No change on the
  bit-identity sets vs 75c52fc (planar, cylinder and cone fuzz and every corpus face at both steps; tripod skins and the
  400-face cylinder accepted). Timing vs 5c4d38c (loaded PC, totals): 400-face cylinder +5 / +6 %, polygon400 +12 / +2
  %, tripod +10 / +10 % (round 4: +13 / +16, +19 / +8, +8 / +13 %).
- N3 Codex round 8 (owner decision, option A): the lift runs only for a support of exact type `Plane`, `Cylinder` or
  `Cone` (a subclass is `SUPPORT_UNSUPPORTED`, also for the supports beside the face's edges, which N1 reads), whose
  declared fields (and a cylinder's or cone's `_circumferential`) are read once and are exactly `float` or a
  float64 array of shape (3,), else `OUT_OF_DOMAIN`; no conversion (Codex r8 H1 copy hook certified another plane,
  M1/M2 raw `TypeError`, L1 mislabelled `TRIM_INVALID`). The r7 normalisation and the `TypeError` catch are
  removed. Changed results vs 06db3c5: int, `Fraction`, NumPy-scalar and list fields (accepted in r7) are
  `OUT_OF_DOMAIN`; subclasses are `SUPPORT_UNSUPPORTED`; ordinarily built supports unchanged.
- N3 Codex round 9 (owner decision, recommended option): the exact-type test of a support compares classes by
  identity (a subclass with an unhashable metaclass is `SUPPORT_UNSUPPORTED`, not a raw `TypeError`); the
  incident-face preflight calls the model under N1's own model error state, and a failing model lookup there is
  `SUPPORT_UNSUPPORTED`. Hostile `GeometryModel` subclasses are outside the contract, like hostile supports.
  Round 10: a lazy lookup is materialised inside that call. No change for ordinary models and supports.
- N3 tests on fixed inputs (2026-12-02): the two C1 tests of the aligned 400-vertex polygon failed on macos-15-intel
  (accepted there). Not a lift defect: that runner's fixture vertices (libm `cos` / `sin`) and N1 arc samples differ by
  rounding, no two of its cut points coincide (nothing is merged), and the mesh is certified; the lift reproduces its
  points bit for bit on Windows from the recorded inputs. The tests now use recorded inputs (refused by C1: the Windows
  inputs; accepted without merges and certified, points and triangles pinned: the macos-15-intel inputs). No source or
  result change.
- N3 full-suite fix (2026-11-27): every three-term dot in the lift is written out left to right (`_dot3`), so
  none goes through BLAS (Accelerate's dot is not repeatable across memory offsets on Intel macOS: main's 0.4.7
  quadrature gate flagged the cylinder `reach`); the round-2 L2 test reads its old module from a vendored copy
  (`tests/data/display_lift_ee0bc2c.py.txt`), not git history. Bit-identical on this platform (fuzz and corpus).
- N3 Codex round 7 (owner standing approval, recommended option): the magnitude guard covers exactly the declared
  fields of the base support class (Plane, Cylinder, Cone), not every attribute of the instance (Codex r7 M1/L1: a
  ragged stored attribute of a subclass raised a raw `ValueError`; `2**201` or a number beside a string bypassed
  the guard); a subclass's extra attributes are never read and cannot change the outcome. Each guarded field is
  converted to binary64 first (int, Fraction, NumPy scalars; an int too large for a float, ragged, string, `None`,
  complex or object fields are `OUT_OF_DOMAIN` with fixed text, never a raw exception); the lift's handler also
  catches `TypeError`. Audit table of caller-data conversions in the docs. Changed results vs 6f2cfa7: none on
  the bit-identity sets; Codex's subclass faces are accepted as the plain plane.
- N3 Codex round 6 (owner standing approval, recommended option): the scalar fast path of the injectivity
  certificate gives exactly the array path's decision and values (Codex r6 M1: the stdlib `hypot` was an ulp above
  `np.hypot` at the strict near-axis cutoff, so one path accepted and the other refused the same face): hypot,
  atan2, round, cos and sin use NumPy's primitives on one short array, the dot products are explicit in both paths;
  a differential test and script (fast path on and off) show 0 mismatches over every fuzz and corpus face. The
  upper magnitude guard covers every stored numeric field of Plane, Cylinder and Cone, derived from the instance
  (Codex r6 L1: `Cylinder.height` `2**201` was accepted; now `OUT_OF_DOMAIN`). Changed results vs 17c0de7: the Codex
  M1 face is refused (`TRIM_INVALID`) on both paths; no other face of the bit-identity sets changes.
- N2 round 8 (docs and tests only; supersedes the N3 wording of rounds 3-7 below): N2's contract states only what N2 guarantees (certified 2D
  mesh, closure coverage, `cut_ends`/`cut_fraction` as provenance, input/trust model, refusals,
  area, budgets) plus one sentence: lifting onto a support is N3's contract and N3 must not rely on
  `cut_fraction` reconstruction (two documented counterexamples). The detailed N3 obligations of
  rounds 4-7 (domain/map, orientation, seams, parametric deviation, `T_face`) are removed from the
  docs; they live as open questions in the evidence note `N3-LIFT-INPUTS.md`. Form-refusal memory
  is O(number of rings): cap 16,666 rings (50_000 // 3), 135,355 bytes traced.
- N2 round 6: every integer formatted into a display refusal message (model ids included) uses a
  fixed text above 10**18; coverage and allocation wording scoped.
- Private `anygeometry._slab_triangulation.triangulate_rings`: exact-coverage slab (trapezoid)
  triangulation of trim rings with holes, pure NumPy (not yet used by any public display mesh).
  Owner decisions (N2 round 1, the recommended options): simple rings only (holes strictly
  inside and disjoint, no shared point or edge; the even-odd wording is dropped), decided with
  exact predicates independent of the extra slab lines, else `TRIM_INVALID`; the declared
  numeric domain (real finite, `|c| <= 1e9`), a preflight budget `MAX_SLAB_INCIDENCES = 200000`
  and unresolvable rounding are `OUT_OF_DOMAIN`; canonical cut interpolation (lower-x endpoint
  first, `cut_ends` in that order); triangle orientation from the slab geometry, so no
  positive-area piece is dropped.
  Round 2 (owner decisions, the recommended options): cut fractions and ordinates are the exact
  interpolation CORRECTLY ROUNDED (a certified float filter on an error-free residual, exact
  integers where it cannot certify), so ties of distinct boundaries are accepted (their pieces
  are exactly degenerate and dropped) and a fraction of 0 or 1 at an interior x is accepted; the
  former "slab too narrow" and "feature below display resolution" refusals are gone (a reversal
  check stays as an unreachable fail-closed guard). The preflight counts everything allocated:
  `MAX_SLAB_RING_POINTS = 50000` input points (duplicates and vertical-side points included),
  `MAX_SLAB_INCIDENCES = 200000`, and `MAX_SLAB_OUTPUT = 600000` on the triangle bound
  `I + 2 (N + cuts)`. Every numeric section runs under `np.errstate(all="ignore")` with explicit
  finiteness checks, so results do not depend on the caller's `np.seterr`. Input values must be
  exactly representable in binary64 (a wider `np.longdouble` value or an integer above 2**53 that
  does not round-trip is `OUT_OF_DOMAIN` before compression and the domain check). The area floor
  is one exact rule on both paths.
  Round 3 (owner decisions, the recommended options): the certified product is the 2D mesh;
  `cut_ends` and `cut_fraction` are provenance metadata only (lift obligations are deferred to the
  N3 slice; a fraction-based lift of a valid mesh inverted a triangle, kept as a test). Every size cap is checked from
  shapes and lengths before any conversion, copy or scan (a broadcast view of a million points is
  refused with under 1 MB traced); rings and `extra_x` must be ndarrays or sequences (generators
  and iterators are `TRIM_INVALID`); masked arrays are `TRIM_INVALID` ("masked input not
  supported"), other ndarray subclasses are read as stored. The covered `area` is accumulated
  without underflow (power-of-two scaling, bit-identical where nothing underflows). In
  `display_tessellation`, `edge_display_samples` and `display_rounding_allowance` run their own
  arithmetic under a local `np.errstate(all="ignore")` (model calls under NumPy's default state),
  so a subnormal ellipse component no longer raises under a caller's `np.seterr(all="raise")`;
  default-state results are unchanged (N1 corpus bit-identical).
  Round 4 (owner decisions, the recommended options): a STRICT input contract replaces the
  permissive input handling, checked first from types and shapes only: `rings` a list or tuple of
  1 to `MAX_SLAB_RINGS` exact `np.ndarray` float64 `(n, 2)` arrays (`n >= 3`), `extra_x` None or an
  exact float64 1-D ndarray; anything else is `TRIM_INVALID` ("input must be a list/tuple of
  float64 (n, 2) ndarrays"), with no conversion and no iteration of foreign containers (Codex r4:
  an empty stacked array and wide-string points allocated 14-17 MB, `range(10**40)` raised
  `OverflowError`, a stacked ndarray subclass meshed a unit square to area 4; all refused now with
  under 100 kB traced). The conversion code (binary64 round trip, masked handling, sequence walks)
  is deleted. Changed results: lists of points, integer, float32, bool, complex and object arrays,
  stacked arrays, sequence or scalar `extra_x` and every ndarray subclass are now `TRIM_INVALID`
  (some were converted, some `OUT_OF_DOMAIN`). `area` is the correctly rounded exact area of the emitted
  triangles, bit-identical on the fast and general paths (changed by at most 3 ulps on 2543 of
  6000 ordinary calls; a subnormal area no longer rounds to 0 with extra cuts). In
  `display_tessellation`, invalid public arguments are a `GeometryError`, never a raw exception:
  `DisplayTolerance` takes real numbers only (not bool or strings; `10**400` raised
  `OverflowError`), the public calls take a `GeometryModel` and an integer edge id (a NaN edge id
  raised `ValueError`; a float id such as `3.0` is now refused), an unknown refusal code raises
  `GeometryError` (a `ValueError` subclass, it was a plain `ValueError`); N1 corpus bit-identical
  (5744 results, 0 changes).
  Round 5 (owner decisions, the recommended options): a declared TRUST MODEL (callers are
  in-process library code passing ordinary values; every input outside the accepted types is a
  typed refusal decided by EXACT CONCRETE TYPE checks, never a `numbers` ABC, `isinstance` on a
  caller value, foreign attribute, `str`/`repr`/`format` or `__name__`); every refusal message is
  fixed text plus module-produced values (16 messages changed in the audit of all 77 raise sites,
  2 new). Codex r5: a metaclass `__name__` escaped as a raw `RuntimeError` and a long dtype field
  name allocated about 6 MB during refusal (now `TRIM_INVALID`, under 100 kB traced); `np.timedelta64`
  (an `Integral` and `Real` to NumPy) raised raw `TypeError` or was accepted as an edge id or angle,
  and `10**5000` raised raw `ValueError` (now `GeometryError`). Edge ids: `int` (not bool) or exactly
  `np.int8`..`np.uint64`, `|id| < 2**63`; tolerances: exactly `float`, `int` (bounded before
  `float()`), `np.float32`, `np.float64`. Changed results: `Fraction`, `Decimal` and NumPy-integer
  tolerances (accepted in round 4) are refused; ordinary calls are bit-identical (N1 corpus, 5744
  results, 0 changes, refusal messages included). Docs: the 2D mesh covers exactly the closure of
  the positive-area interior of the rounded trim (zero-width parts, such as a hole edge and an outer
  edge rounded onto one segment, are not covered); `area` is the correctly rounded exact area,
  which may round to 0 for subnormal-scale trims.
- New `anygeometry.display_tessellation` (not re-exported from `anygeometry`): display edge
  samples shared by every face using an edge (`edge_display_samples`, `DisplayTolerance`,
  `EdgeSamples`, typed `DisplayTrimRefused`). Narrow contract: lines, circles and ellipses on
  plane, cylinder and cone faces only, each divided in closed form (tangent angle, support
  azimuth, the exact chord sag); any other curve or incident support is refused with a typed
  code. Declared numeric domain: coordinates up to 1e9, stored angles up to 1e6 rad, distance
  from a support axis at least 1e-9 x max(1, |coordinate|) (an end exactly on the axis
  excepted), ellipse aspect x max(1, |stored angle|) at most 1e4 (1e6 before round 6); outside it
  `DisplayDomainRefused` (`OUT_OF_DOMAIN`). Circles and ellipses are divided in their local
  angle, lines from their exact evaluated ends; a line has constant azimuth only when its ends
  are collinear with the axis point; the end chords' sag bound includes the vertex offsets;
  counts are plain ceilings. Round-2 stability audit: the azimuth ray inverse and the singular
  values are formed without cancellation; the aspect x stored-angle bound also applies to an
  arc's projection across each cylinder or cone axis, and one closest-approach rule covers
  cylinder and cone arcs; lines project their exact end difference (a ruling on a tilted axis no
  longer raises), an end within 8 eps of an axis is on it, a line on the axis is
  `OUT_OF_DOMAIN`; circles need orthogonal equal axes to 8 eps; the two-interval rule counts
  vertex offsets; every count is checked before any division is built; no raw arithmetic error
  escapes. Corpus counts unchanged, parameters moved by at most 2.2e-16. Round 3: lines take
  each end's radius from its own projection (no `A' + P(b - a)` reconstruction), check the
  segment's interior closest approach before any end shortcut, and admit an end on the axis
  only at a cone's apex (a cylinder or frustum end there is `OUT_OF_DOMAIN`); the radius bound of
  a line point uses the scale of the edge's definition points. One public
  `display_rounding_allowance` (`DisplayRoundingAllowance(angle, sag, axis_floor)`) defines
  "to rounding", counting the evaluator's stored-angle rounding and the projected inverse's
  aspect amplification; a request for which it exceeds 2 % of the angle (`OUT_OF_DOMAIN`) or of
  the sag allowance (`EDGE_UNSUPPORTED`) is refused; the summed division counts are checked
  against the 4096 cap before any division is built. All corpus results unchanged bit for bit.
  Round 4 (owner decision, the recommended option): a `LineRange` is supported only when its
  carrier IS the edge's segment (exact domain `[0, 1]`, carrier endpoints the evaluated ends
  within `model.tolerance.length`); a range drawn over part of its carrier is now
  `EDGE_UNSUPPORTED` (it was divided from its rounded ends, which can lie off the exact carrier
  beyond both bounds). The line terms of the rounding allowance add each evaluated end's
  absolute coordinate rounding (`eps x max |coordinate|`). The two-interval rule decides on the
  drawn chord (measured vertex offsets, never zeroed, plus the evaluator's rounding). An end on a
  support axis is an apex only on a cone with an exactly zero radius and within
  `model.tolerance.length` of the apex point (a frustum with a tiny radius, or a tip off the
  apex along the axis, is `OUT_OF_DOMAIN`). All 5744 corpus results unchanged bit for bit.
  Round 5 (owner decisions, the recommended options): a projected frame that is a similarity
  to 8 eps (a circle seen along its axis) has aspect exactly 1; a conic's closest approach is
  checked at its documented scale (definition points and stored-angle term, no longer the
  support origin) and, separately, against `64 eps |c - o|`; `DisplayRoundingAllowance` adds
  `axis_floors`, each incident support's own floor, which the dense oracle now uses; a
  `LineRange`'s carrier endpoints must also be the edge's topology vertices within
  `model.tolerance.length` (else `EDGE_UNSUPPORTED`); a nondegenerate ellipse beyond the aspect
  bound is `OUT_OF_DOMAIN` before the parallel-axes test. All 5744 corpus results unchanged bit
  for bit; 168 rounding allowances moved by at most 3.5e-16 relative.
  Round 6 (owner decision, the recommended option): the bound on aspect x max(1, |stored
  angle|), the conic's own and its projected frame's, is lowered from 1e6 to 1e4 (still
  `OUT_OF_DOMAIN` beyond; conic rounding amplified by the aspect had been measured beyond the
  published bound within a factor ~1e2 of the old one), and compared inclusively with a 4 eps
  relative slack; on a cylinder or cone a circle's stored angles are therefore bounded by 1e4.
  The in-plane frame's small diagonal is the residual's norm (it was `v'.e2`, a relative error
  of eps x aspect^2). `axis_floor` is documented as a summary only; callers measuring support
  turning use `axis_floors`. No corpus case is newly refused and no refusal code or rounding
  allowance changed. Near-duplicate cuts of different divisions are merged when the dropped cut
  lies, in its own division's angle, within that division's headroom of the published
  allowance (never below the former 64 eps rule), keeping the stricter division's cut: no
  sliver intervals (the `steep_cuts` ellipses had one, 1.04e-14). Against 2427aa3 every corpus
  count and refusal code is unchanged and 205 parameter arrays moved by at most 7.0e-15.
  Round 7: the union is "merge, then verify with exact forward maps; restore on failure":
  every merged interval is checked against every published bound (each division's angle span
  from its own forward map plus its rounding term; a circle's exact sag) and an interval that
  fails gets original cuts back (never a new one), at worst the no-merge union; the ends and
  the minimum-two-interval split are mandatory (a tangent interval turning 0.8000606 rad against
  0.8000418, a circle chord above its sag and a one-chord result are fixed). Against 9efd08e
  every corpus count, refusal code and allowance is unchanged; 2 parameter arrays (`tripod_skins`
  circles) moved by at most 2.2e-16; no sliver kept.
  Round 8 (owner decision, the recommended option): a new domain bound `MIN_DISPLAY_SWEEP =
  1e-8` rad on `|sweep|` of every `EllipticArc` and `Arc` (inclusive), checked before any
  division, `OUT_OF_DOMAIN` below it (zero sweep included; it was `EDGE_UNSUPPORTED`): with stored
  angles up to 1e4 their float spacing is at most 1.8e-12 rad, four orders below it. Both
  round-8 reproductions (1e-16 and 5e-11 rad) are now `OUT_OF_DOMAIN`. A forced two-interval
  split whose cut rounds onto an end uses the parametric midpoint, verified after the union; the
  azimuth branch keeps its sign when both end values snap to zero (decided from the unsnapped
  values and the midpoint). Tests pin the 2 % rounding-share cutoffs. Against 5f69ccb all 5744
  corpus results and allowances are unchanged bit for bit; no new refusal.
  Round 9 (owner decision, the recommended option): the azimuth branch of a conic on a
  cylinder or cone is decided from `g = 1 + z.w` only with margin. Every "snap `g` to zero at an
  end" rule is gone: `|g|` at both ends, every interior extreme and the midpoint must exceed a
  rigorous rounding bound (`g_bound`: input, inverse and evaluation terms, stated in the
  stability table), else the edge is `OUT_OF_DOMAIN` ("azimuth near-stationary: branch not
  decidable"). Both round-9 reproductions (a strictly monotone edge refused as a turnback and a
  real 1.8e-10 rad turnback drawn) are now `OUT_OF_DOMAIN`. Changed result: an arc whose azimuth
  is exactly stationary at an end (round 1 #6) and the round-8 internal both-ends-in-band case
  were drawn and are now `OUT_OF_DOMAIN`. Against 5bc1cd8 all 5744 corpus results and
  allowances are unchanged bit for bit; no new refusal.
  Round 10 (owner decision, the recommended option): the support azimuth (normal turning,
  branch decisions, `g` and its bound) is computed in the module's OWN orthonormal frame about
  the support's unit axis (`e1` from the axis crossed with its least-aligned basis vector,
  normalised; `e2 = axis x e1`), never by projecting onto the stored radial / circumferential
  directions; turning is independent of the frame's phase. A `Cylinder` or `Cone` whose stored
  frame is self-inconsistent (`|axis . radial|`, `|axis . circumferential|` or
  `||radial| - 1|` above 1e-9, absolute) is refused `OUT_OF_DOMAIN` ("support frame not
  orthonormal"), its own `evaluate()` disagreeing with its declared axis. (First version 8 eps:
  it refused 65 of 20,000 random ordinary cylinders, worst 117 eps; corrected to a sanity check,
  since a stored frame's rounding enters no bound; 0 of 20,000 random cylinders and cones
  refused, worst stored-frame error 1.8e-11.) Against c52a325 the corpus is unchanged bit for bit.
  Round 11: the stored axis need not be unit (a finite seed whose squared norm is subnormal
  stored it 0.9999999995 or 1.125 long). `_axis_frame` normalises the axis itself, and the 1e-9
  sanity check covers the lengths of axis, radial and circumferential directions and all three
  pairwise dot products. The 0.9999999995 support (cylinder and cone) is admitted and drawn
  within the bound (it was one interval 2e-11 rad over it); the 1.125 support is refused
  `OUT_OF_DOMAIN`. A cone's apex keeps the stored axis (it is the support's own point). Both round-10 reproductions (a radial seed
  nearly along the axis, stored 2.2e-5 off orthogonal: an arc with an interior turnback drawn,
  a strictly monotone arc refused) are now `OUT_OF_DOMAIN`; with the orthogonal seed `(1, -1, 0)`
  the turnback is refused and the monotone arc drawn. The projection error budgets carry the
  module frame's deviation (4 eps). Changed results against 3f066d2: 318 of 5744 corpus results
  move by at most 9.4e-16 in parameter (the frame's phase rounding; no count or code change, no
  new refusal); 2016 rounding allowances grow (at most 91 % relative, the line and projection
  error terms; the largest share of the angle and sag is unchanged).
  See `docs/DISPLAY_TESSELLATION.md` (stability table, rounding allowance). No existing module
  changes.

- Prepare version 0.4.7 for bounded B1 curved-hull hydrostatics point queries,
  including independently verified volume, body-origin first moments and raw
  waterplane moments. Results bind the model, displacement boundary, installed
  implementation, exact half-space and accuracy policy. Unsupported or
  unresolved cases refuse explicitly; event intervals, equilibrium, GZ and
  tanks remain outside this delivery. See `docs/CH3E_DELIVERY.md` for the pinned
  delivery and verification procedure; consumer admission is a separate gate.

- Add the certified-hydrostatics provider and independent verifier for closed
  planar shells (`anygeometry.certified_hydrostatics`): exact rational volume,
  first volume moments and waterplane quantities for a half-space, with
  one-sided limits at degenerate planes, binary64/decimal enclosures, canonical
  proofs and a separate verifier. This was the planar scope introduced in
  version 0.4.6; bounded curved support is added by the 0.4.7 work above.

- Add NURBS definitions (`anygeometry.nurbs`: `NurbsCurve` for 3D curves and 2D
  pcurves, `NurbsSurface`, `CurveOnSurface`) with validation (degree <= 7,
  clamped knots, weight ratio <= 1e6, numeric ranges), evaluation and strict
  records. Their records (`nurbs_curve`, `nurbs_pcurve`, `nurbs_surface`,
  `curve_on_surface`) are schema 7; readers accept schema 7 and ordinary
  documents are unchanged. No engine route uses NURBS yet.

- Add an optional compiled core (`anygeometry._core`, C++17, CPython stable
  ABI, one `cp311-abi3` wheel per platform) behind `anygeometry.backend`, with
  pure-Python references, `ANYGEOMETRY_DISABLE_NATIVE` /
  `ANYGEOMETRY_REQUIRE_NATIVE` and `anygeometry.backend_info()`. The native
  build is opt-in (`ANYGEOMETRY_BUILD_NATIVE=1`); default installs are
  unchanged. See `docs/NATIVE_CORE.md`.

- Add a read-only authored-root constraint/reference inventory bound to complete
  original/current geometry snapshots. It exposes trace incidence, neighbours
  and typed references without granting parameter remapping or mesh publication.

- Add public chart-definition fingerprints so consumers can retain the original
  chart/region content across callbacks. These read-only tokens supplement live
  owner validation; they do not certify geometry or permit meshing.

- Keep extrusion coordinates bitwise consistent between scalar and batch queries
  across BLAS kernels, preserving the existing inversion accuracy requirements.

- Resolve isolated tangent junctions of parallel Bezier walls on a shared
  quadric through exact projected-directrix elimination. Preserve seam-independent
  plane/pipe generator contacts and valid parameters at small elliptic-arc ends.
- Explicitly remap attachments, owning-member references and planned contacts
  when subsequent cuts split existing joints, including regularized child charts.
  Direct edge splitting opts in with `remap_attachments=True`; ambiguous mappings
  still fail atomically. Add portable schema-6 consumer fixtures.
- Validate Bezier branch fold endpoints and domain bounds; keep inversion caches
  out of analytic plan binding. Polish globally certified branch projections so
  exact boundary stations survive trim-aware face projection.
- Separate automatic development checks from explicitly dispatched full
  platform/installed-consumer qualification; retain every qualification job and
  budget. Add conservative local test selection and per-test CI timings. See
  [testing guidance](docs/testing.md).
- Faster general-intersection preparation, with identical plans, applied models
  and cancellation polls (runtime change; not yet requalified for release).
  Root isolation reuses Sturm counts across bisection nodes and, inside
  `plan_intersections`/`apply_intersections` only, shares identical isolations
  (cancellation polls are replayed). Topology validation filters segment pairs
  with a conservative vectorized test before the unchanged exact predicate.
  Applying a plan finds nearby shared vertices through a uniform grid and the
  boundary-event synchronization tests bounding boxes in one vectorized step.
  Measured on this machine: 6 cylinders through a plate 9.6 s to 4.6 s, an
  8 x 8 stiffened panel 2.4 s to 1.5 s.
  `tests/test_intersection_performance_equivalence.py` keeps the previous
  algorithms as oracles.
- Cone x Plane, Cone x Cylinder and Cone x Cone in `plan_intersections` /
  `apply_intersections` and `query_trimmed_surface_charts`, including a cone
  meeting a cylinder at any angle (for example 10 degrees off the
  perpendicular), which is not a conic. New root-exported immutable
  `QuadricIntersectionCurve` stores one exact branch of the ruling equation over
  an angular chart (evaluation, first and second derivatives, bounds,
  projection, splitting and affine copying, regular fold ends); circles,
  ellipses and coaxial rings stay `EllipticArc`. Cone material areas are exact
  and rectangular cone children of a cut become exact smaller `Cone` patches.
  Pointed cones, cone tips on planes and walls and cones with a common apex are
  supported; a face stored clockwise in its chart keeps its sense when split.
  `insert_model` now copies neutral faces that have no mapped corners.
  **Geometry documents are written at the lowest schema that can express them:
  schema 6 only when a document stores a `QuadricIntersectionCurve`**; every
  other document stays schema 5 (schemas 1-6 are read). See
  [cone and quadric intersections](docs/QUADRIC_INTERSECTIONS.md).
- Faster arrangement predicates without changing results beyond rounding: a
  plane meets an ellipse through the exact half-angle quadratic instead of
  Sturm isolation of an equivalent quartic, exact curve/quadric roots are
  remembered, and loop areas stop at their rounding-noise floor. Measured on
  this machine, the first plan of a 12 x 8 facet cone/cylinder pair 10 degrees
  off the perpendicular takes 0.6 s against 1.5 s for the equivalent cylinder
  pair (best of three, support plans emptied before each run).

- Extruded polycurve faces in `plan_intersections` / `apply_intersections` and
  `query_trimmed_surface_charts`: a face made by `GeometryModel.extrude` from a
  spline or an oblique circular arc is recognised as an exact translational
  surface. New root-exported `ExtrudedSurface`, `BezierDirectrix` and
  `EllipseDirectrix`. A plane meets it in an exact Bezier of the same degree
  (or an ellipse arc, or generators); extrusions of one direction meet in
  generators; an elliptic extrusion (an oblique circular tube) and a quadratic
  Bezier extrusion (a spline wall with one control point, a parabolic cylinder)
  meet cylinders, cones and elliptic extrusions through the quadric branch
  engine, including rulings parallel up to rounding, exact tangency and
  coincidence. A Bezier extrusion of degree three or more against a cylinder,
  a cone or an extrusion of another direction, and two quadratic extrusions of
  different directions, were refused with a typed error (see the next entry for the polynomial charts
  that take them). Children of a split keep their exact
  support, and so does a face whose boundary edge a contact splits. `query_intersection`
  classifies a pair that includes an extrusion with the exact engine first (one exact curve
  where the certified subdivision returned many sampled pieces) and falls back to the
  established query only where the exact engine refuses; a convex support that
  strictly contains a wall's edge keeps its established CONTAINED result and quadratic
  CONNECT partition. **A wall edge in a non-convex or trimmed support, formerly an explicit
  `UNCLASSIFIED` refusal, is now classified exactly** (the pinned fail-closed test of
  `tests/test_boundary_curve_connect.py` was replaced by checks of the exact curve, the
  planned imprint, topology and material conservation). Schema 6 is now also
  written for a document that stores an `ExtrudedSurface`. See
  [extruded surfaces](docs/EXTRUDED_SURFACES.md).
- Bezier walls of degree three and more in `plan_intersections` /
  `apply_intersections` / `query_trimmed_surface_charts` and the public query and
  imprint workflow: a spline wall made by `GeometryModel.extrude` meets cylinders,
  cones and elliptic or quadratic extrusions of any other direction, and two
  quadratic walls of different directions meet each other, through new exact curves.
  New root-exported immutable `BezierQuadricCurve` stores one exact branch of
  `A s^2 + B(t) s + C(t) = 0` (a constant `A`) over a chart of the directrix
  parameter, with the square and sine charts of `QuadricIntersectionCurve` at its
  folds (evaluation, first and second derivatives, bounds, projection, splitting and
  affine copying). The branch polynomials are evaluated in the Bernstein basis: in the
  power basis a degree-seven discriminant is wrong by 8e-10 and a degree-eight one by
  9e-9, the Bernstein form stays at 3e-14 (`docs/BEZIER_QUADRIC_INTERSECTIONS.md`
  gives the table), which also takes a quartic wall through whole models. Its junctions
  with lines, ellipses, Bezier paths, quadric branches and other Bezier branches are
  exact eliminations, or a certified box subdivision for two walls cutting one pipe
  (curves that never meet are proved disjoint, crossings are bracketed to the
  tolerance, a tangential or overlapping contact is refused). Roots and point inversions
  near a fold are polished in the chart parameter; before, a crossing within 1e-8 of a
  fold was dropped and a wall piece failed its material-conservation check (a pipe
  whose axis lies in the wall's base plane). Two non-parallel walls of degree three and
  more are still refused with a typed error. **Schema 6 is now also written for a
  document that stores a `BezierQuadricCurve`.** Measured on this machine, a cubic
  wall cut by one 8-facet pipe plans in 0.99 s and applies in 0.58 s (best of three,
  plans and memos emptied), against 0.63 s and 0.38 s for the quadratic wall of the
  angular engine. See
  [Bezier walls against quadrics](docs/BEZIER_QUADRIC_INTERSECTIONS.md).
- Faster exact root isolation without changing any isolated interval: Sturm
  rows, the square-free part, Yun classes and polynomial gcds use integer
  pseudo-remainder sequences instead of Fractions (every row is the same
  primitive integer polynomial; `tests/test_intersection_performance_equivalence.py`
  keeps the Fraction versions as oracles). Measured on this machine, the first
  plan of an oblique tube (4 arcs) through an 8-facet pipe takes 0.65 s against
  1.07 s, and of a cylinder pair 10 degrees off the perpendicular (12 x 8
  facets) 1.52 s against 1.71 s.
- Faster applying and planning for walls of straight chart edges: the
  conservative segment-pair filter of topology validation also rejects
  collinear stretches whose bounding boxes are apart, and the Bezier directrix
  inversion reuses its sample table and evaluates in the power basis. Measured
  on this machine, a spline wall cut by four plates applies in 0.31 s against
  0.82 s and plans in 0.36 s against 0.54 s.

## 0.4.5 — 2026-10-01

General intersections and coordinated meshing (accepted in the documented configurations):

- Root-exported immutable `EllipticArc` and `CylinderIntersectionCurve`
  definitions, with evaluation, derivatives, bounds, projection, splitting and
  affine copying. Analytic support intersections retain exact curves and isolate
  finite-height, angular seam and branch-transition events.
- Geometry schema 5 stores the new edge definitions and reads schemas 1–4.
  Automation remains protocol 1. Readers limited to schema 4 must update before
  reading documents written by this development head.
- `plan_intersections` / `apply_intersections` prepare a complete original
  operand set with revision and content binding, atomic application, shared
  topology, source lineage and explicit cancellation/resource budgets. Default
  batch preparation has no operand or intersection count cap.
- `query_trimmed_surface_charts` exposes bound Plane/Cylinder material domains,
  exact trim definitions, holes and batched owner evaluation. Changed source or
  evidence invalidates previously qualified chart bindings.
- Member pair CONNECT/IMPRINT plans prepare all occurrences and clipped
  material intervals through the batch engine. Relation-only policies retain
  all occurrences without changing topology; reuse requires every matching
  parent interval. Failed relation creation rolls back exactly.
- Changed generator output roles can retain existing structural owners and
  authored axis parameters when their topology correspondence is unambiguous.
  Ambiguous role changes remain atomic failures.
- Coordinated mesher/FEM integration passes sixteen installed meshes each on
  Windows, Linux and Apple silicon, including the exact replay at 0.5/0.25 and
  a 260-sector cylinder. The full 32-job platform matrix passes. Direct API
  recovery remains opt-in; default admission uses the qualified 15-degree
  floor, with caller-supplied stricter policies retained. Published as 0.4.5
  through the exact-artifact ledger/OIDC gate; consumer packages remain
  unpublished. See [the release evidence and consumer gates](docs/general_intersections_release_handoff.md).

The previously recorded projection and cylinder-atlas improvements below are
bit-for-bit identical to 0.4.4 within their recorded scope, including atlas
certificates, work counts, cancellation callbacks and budget refusals. Those
records do not qualify the new general-intersection capabilities above.

- Ruled and Coons surfaces evaluate without per-call NumPy scalar clipping.
  `face_local_uv_many` and `face_trim_loops_uv` invert explicit ruled and
  Coons patches for all points at once. The batch runs the same Gauss-Newton
  steps as `closest_uv`, row for row.
- Cylinders and cones compute their circumferential direction once.
- `face_trim_loops_uv` reuses loops computed at the same committed revision
  for the same `Face`. Nothing is cached inside a transaction, callers receive
  copies, and clone/deserialization start empty.
- Point-in-trim tests for small batches evaluate all edges at once.
- Topology-backed Coons evaluation reuses its four corner points at the same
  committed revision (same rule as trim loops), reuses boundary-chain length
  arrays keyed by the exact edge lengths, and blends per component in the
  former operation order. Curved face-face qualification on hole-punched
  plates, which calls this evaluation millions of times, is several times
  faster.
- The cylinder-atlas interval engine uses exact integer rounding for
  addition and multiplication. Repeated pure interval operations within one
  proof are memoized and replay their recorded work charges. Every query and
  binding validation still requalifies from scratch.
- `tests/test_projection_equivalence.py` keeps the 0.4.4 implementations as
  bit-exact oracles.

## 0.4.4 - 2026-09-28

- Add public, read-only model/world point and vector conversion helpers while
  preserving document units, metadata and automation protocol 1 behavior.
- Add explicit macOS Apple silicon/Intel and minimum-dependency CI coverage,
  installed-wheel smoke checks, and isolated consumer compatibility checks.
- Correct current contract documentation and add compatibility and owner
  handoff records. Newly configured CI coverage is not a historical qualification.
- Add qualified, batched surface-chart evaluation and a public proof contract
  for connected two-sector open-cylinder components, retaining the separate
  full-period cylinder atlas contract.
- Keep the schema 4 document format and automation protocol 1 while adding
  public affine coordinate-conversion helpers and cross-platform consumer
  compatibility coverage. The earlier maintenance evidence is retained in the
  [maintenance record](docs/MAINTENANCE_20260922.md).

## 0.4.3 - 2026-09-16

Overlap safety and strict bookkeeping. Published release evidence is linked
from [the compatibility record](docs/COMPATIBILITY.md).

- Require explicit `OverlapOwnershipPolicy.FIRST_SELECTED` for planar
  fragmentation and newly authored overlap features. Add immutable,
  revision-bound preview/apply APIs documenting owner and label consequences.
  Legacy saved overlap features retain their recorded first-selected semantics.
- Stop using sampled curved boundaries to return overlap/disjoint decisions.
  Incomplete curved qualification or unavailable certified region area raises
  `OverlapQualificationError`; no partial result is returned.
- Reject noncanonical Sheet/fragmentation IDs before allocation, freeze overlap
  result mappings, and avoid empty inherited tag entries.
- Limit fragmentation edge searches to incident/output topology and batch label
  propagation. Reuse projected polygons within overlap queries.
- Share dimensional planar segment checks between validation paths, including
  tiny plates and unequal-length near-parallel crossings. Preserve original
  Sheet/FaceUse orientation, labels, and both-source lineage during CONNECT.
- Keep cache invalidation kind-bound: deleting or rolling back a face/vertex
  no longer clears an unrelated edge cache with the same integer ID.
- Keep geometry schema 4, automation protocol 1, and MPL-2.0 unchanged.

See [0.4.3 compatibility notes](docs/OVERLAP_SAFETY_043.md) for migration examples
and the intentionally conservative curved/dependency boundaries.

- Add public feature-topology roles and exact `feature_entity_owners()`
  resolution so consumers can present composite generators as lightweight
  intent objects without duplicating feature-kind policy or changing topology.

## 0.4.2 - 2026-09-03

- Change the license for ANYgeometry source code distributed from this release
  onward from GPL-3.0-or-later to MPL-2.0. Earlier published versions retain
  the license terms under which they were released.
- License original project documentation under CC BY 4.0, preserve distinct
  terms for code snippets and third-party material, and add explicit copyright
  and third-party dependency notices.
- Add deterministic licensing validation to CI and release builds, including
  package-metadata, dependency-inventory, wheel, and source-archive gates.
- Keep geometry serialization schema 4 and automation protocol version 1
  unchanged.

## 0.4.1 - 2026-08-29

- Fix corner-to-corner planar imprinting by snapping qualified intersection
  endpoints to existing trim vertices before polygonization.
- Harden immutable release-ledger verification and the hosted distribution
  qualification workflow.

## 0.4.0 - 2026-08-24

- Add a shared NumPy-only qualified intersection engine for every unordered
  Straight/Arc/Spline pair and every curve/face and face/face combination of
  Plane, Cylinder, Cone, RuledSurface, and CoonsSurface. Public results carry
  bounded-work certificates, oriented parameter ranges, parameter-space
  paths/regions, residuals, enclosure widths, and typed certified traces.
- Route curved strict and changed-region audit candidates through the same
  public engine. Incomplete work, singularity, nonfinite arithmetic, and
  resource exhaustion remain blocking and fail closed; audit metrics expose
  boxes, subdivisions, trace segments, spatial work, and affected structural
  closure size.
- Add atomic multi-component curved imprinting and qualified full/contained
  coincident-region CONNECT while preserving Sheet/FaceUse/Coedge ownership,
  support and parameterization, semantic lineage, and structural relations.
  Reapplication is idempotent and rollback restores live state and derived
  caches without reusing provisional IDs.
- Add translation/scale, trim/hole/nonconvex, ownership-remap, locality,
  rollback, and complete built-in family matrices. Geometry document schema 4
  and automation protocol version 1 remain unchanged.

## 0.3.0 - 2026-08-24

- Add dependency-free automation protocol version 1 under
  `anygeometry.automation`. It provides strict immutable request/response
  records, JSON Schema/tool discovery, model-bound descriptions, bounded
  declarative selectors, explicit units/frames, measurements, and qualified
  intersection queries without parsing prompts or executing generated code.
- Add revision-bound `CommandBatch` planning and canonical SHA-256 `EditPlan`
  application. Symbolic point/edge/owned-plate construction, transforms,
  copies, mirrors, patterns, groups/tags, dependency-safe deletion, and
  explicit imprint policies commit through one outer kernel transaction.
  Planning and failed/stale/tampered application preserve revision, identity
  allocator high-water marks, and caches.
- Add the separate `ANYgeometry-mcp` reference package. It exposes exactly
  seven MCP tools against one startup-bound document, isolates session retry
  receipts, requires explicit mutation approval, and makes write-back both a
  startup capability and a per-call opt-in. The kernel has no MCP dependency.
- Keep persistent geometry document schema 4 unchanged. Automation protocol
  version 1 is a separate transport contract.

## 0.2.4 - 2026-08-22

- Add atomic exact `FeatureHistory.adopt_frozen(...)` for imported, scripted,
  unavailable-executor and committed mesh-partition materializations. Adoption
  validates active outputs and structural topology, persists a canonical
  closure checksum, and never follows lineage or geometric proximity.
- Preserve stable prefix outputs during additive feature regeneration and make
  dirty suffix replay fail closed on incompatible structural ownership.
- Add oriented Sheet ownership, deterministic structural intersection
  contracts, and the boundary-curve support required by ANYmesher 0.2.5.

## 0.2.2 - 2026-08-21

- Qualify exact face/face CONNECT when a complete topology-owned straight,
  circular-arc, or Bezier boundary of a nonplanar face lies strictly inside a
  convex hole-free planar support. Reuse the original Edge and persist shared
  FaceUse/Coedge ownership without sampled or coordinate-inferred topology.
- Keep partial, ambiguous, holed, nonconvex, trim-touching, and general
  nonplanar intersections typed and fail-closed.
- Make the release workflow artifact-building only; PyPI publication remains
  an explicit manual Twine operation.
- Added owner-aware `FeatureHistory.adopt_frozen(...)` for trusted importers
  and script features. It binds exact active output IDs, computes and persists
  the canonical materialization checksum, optionally verifies a caller's
  expected checksum, and rolls back without publication on any failure.
- Made additive feature regeneration start at the earliest dirty record on a
  working clone of the live materialization. Clean-prefix IDs remain active;
  dirty outputs are matched only by stable output key plus exact complete
  closure, and changed outputs allocate above the previous high-water mark.
  Appending an unrelated feature and editing or undoing a suffix therefore no
  longer invalidates raw IDs belonging to unchanged upstream outputs.
- Qualified the package-owner boundary for crossing Sheets, Member/Sheet
  relations, and Member/Member connections. Queries and plans remain strictly
  read-only; topology and structural ownership change only through an explicit
  `apply_imprint(...)` with declared connection intent. No proximity welding is
  inferred or restored.
- Kept geometry document schema 4 and feature-history schema 1 unchanged;
  0.2.2 is an API and contract-hardening release.

## 0.2.1 - 2026-08-12

- Added the mesher-facing `ModelClosure` extractor with model-bound
  bidirectional handle maps, complete structural parents, preserved document
  settings, and deterministic vectorized edge/face evaluation and projection.
- Added typed `query_intersection` / `plan_imprint` / `apply_imprint` APIs,
  multi-component and coplanar planar imprinting, explicit connection intent,
  qualified member/member and member/sheet relations, persisted face/face
  shell-sheet T-junctions under explicit `CONNECT`, and idempotent reuse.
- Made `REUSE_EXISTING` strictly non-creative, preflighted invalid pair/policy
  combinations, preserved endpoint and Sheet-specific relationship kinds, and
  made disjoint/same-parent/point-only face operations fail closed before edit.
- Canonicalized straight sketch-extrusion walls to exact Plane support and
  aligned arc walls to Cylinder support; genuine non-planar Coons walls remain
  typed unsupported.
- Added batched analytic closest projection for Plane, Cylinder, and Cone,
  one-time trim preparation, deterministic sweep-boundary behavior, and
  bounded-memory spline evaluation.
- Added construction/control vertex roles, optional face parameterization
  separate from authoritative support, Member orientation references,
  structural split lineage, richer Attachment/Junction evidence, and complete
  local reverse-incidence queries.
- Added changed-region non-certifying audit, richer audit evidence, indexed
  overlap selectors and nearest queries, local-scope batch/bounds paths, and
  pair-local tolerance scaling.
- Advanced geometry writing to strict checksummed schema 4. The 0.2.1 reader
  accepts schemas 1–4 and migrates 1–3 one-way; schema-3 attachment evidence
  becomes explicitly `UNVERIFIED` and cannot certify. Older 0.2.0 readers fail
  closed on schema-4 documents despite the compatible Python version range.

## 0.2.0 - 2026-08-12

- Added model-bound UUID entity handles, monotonic non-reused geometry and
  structural IDs, immutable public records/stores, and revisioned document
  settings.
- Made feature-history edits owner-observed and revisioned, published feature
  regeneration atomically with topology, prohibited snapshot mutation from
  change hooks, and preserved coedge identity across orientation-only edits.
- Replaced whole-model edit snapshots with nested delta transactions,
  deterministic change sets, incremental reverse incidence, and a maintained
  dynamic AABB index for changed-region work.
- Added persistent parts, sheets, face uses, coedges, physical members,
  member-edge uses, beam/plate attachments, and beam/beam junctions, including
  split/copy/reversal/lifecycle bookkeeping and batched member construction.
- Added a model-owned scale- and translation-stable tolerance policy, typed
  qualified line/plane/cylinder and segment predicates, multi-interval planar
  face clipping, and explicit mutation policies for welding and imprinting.
- Added deterministic fail-closed full-model auditing for duplicates,
  crossings, overlaps, T-junctions, manifoldness, ownership, member intent,
  face intersections, spatial-index consistency, and unsupported candidates.
- Added schema-v3 checksummed serialization for model identity, revision,
  coordinate settings, tolerance, allocator high-water marks, all structural
  ownership and relationships, semantics, extensions, and feature history.
  Schema 1 and 2 documents migrate conservatively; certified output requires
  a clean strict audit.
- Added a persistent, dependency-aware, suppressible feature history with
  extensible namespaced executors, stable feature-output references, atomic
  regeneration, and replacement-lineage preservation.
- Added atomic model insertion, deep cloning, topology/structural-closure
  copying, mirroring, linear and circular patterns, orientation reversal, and
  typed geometry measurements.
- Added qualification benchmarks, hostile regression tests, package typing
  verification, and a public kernel architecture/report set. ANYmesher and
  downstream analysis packages remain unchanged in this release.

## 0.1.0 - 2026-08-08

- Established ANYgeometry as the single lightweight geometry authority for the
  ANY ecosystem.
- Extracted persistent `GeometryModel`, `Vertex`, `Edge`, `Face`, `EntityRef`,
  curve, topology, evaluation, and general editing behavior from ANYmesher.
- Added semantic groups, tags, stable replacement history, and stale-reference
  resolution across geometry edits.
- Added explicit plane, cylinder, cone, ruled, and Coons surface support,
  projection and closest-point queries, transforms, trimming, holes, and
  fragmentation.
- Added analytical line/plane/cylinder intersections, planar shell
  intersection imprinting, and a deterministic numerical surface fallback.
- Added atomic transverse plane-cylinder closed-ring imprinting for qualified
  conformal shell bands. Exact shared arcs fragment the plane and every
  cylinder patch while preserving IDs, replacement history, groups, tags, and
  serializable surface definitions.
- Added neutral plate, stiffened-panel, cylinder, cone, shell, frame,
  bulkhead, girder, and stiffener generators with semantic geometry groups.
- Added versioned JSON and gzip geometry serialization that preserves topology,
  entity IDs, ID counters, surfaces, groups, tags, holes, metadata, and lineage.
- Hardened general edits so face splitting, trimming, hole punching,
  fragmentation, and qualified intersection imprinting either complete with
  valid topology or restore the exact pre-edit model. Splits retain intact
  holes deterministically and reject cuts that touch or cross a trim.
- Made topology snapshots repeatably restore mutable point/edge state, nested
  metadata, explicit surfaces, semantic groups, tags, ID counters, and
  replacement history; public deletion now records explicit empty lineage.
- Added strict topology, surface-boundary, trim-containment, overlap,
  self-intersection, degenerate-curve, replacement-graph, and serialized-ID
  validation. Triangular planar fragments remain evaluable after edits.
- Preserved cylinder and cone evaluation under reflected uniform transforms by
  correcting parameter handedness and sweep direction, and made public normal
  evaluation boundary-safe for ruled surfaces.
- Added a typed-package marker and a lightweight `python -m anygeometry` CLI.
- Kept NumPy as the only core runtime dependency; Shapely is an optional
  backend for planar clipping and qualification workflows.
