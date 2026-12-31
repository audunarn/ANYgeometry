# General intersection contract

The geometry implementation is published as 0.4.5 (the latest release). Main has
moved on since: it requires Python 3.14, writes schemas 5-14 and, after R4, refuses
some cylinder and cone inputs that 0.4.5 answers (see
[compatibility status](COMPATIBILITY.md) and
[R4 default behaviour](R4_DEFAULT_BEHAVIOUR.md)); the evidence on this page was not
rerun for main. Use the
[release and consumer handoff](general_intersections_release_handoff.md) for
exact commits, wheel hashes, current qualification and outstanding consumer
gates. The development evidence below retains its original source scope;
it does not establish Qt parity or acceptance of the broader FEM scientific
gate. Existing release ledgers, artifacts and specialized cylinder
qualification records retain their original scope.
The [living implementation record](../reports/general_intersections/task.md)
contains the reproduction, decisions, failed experiments and current evidence.

## Geometry owner API

`EllipticArc` represents an affine elliptic arc, including an oblique
plane/cylinder cut. `CylinderIntersectionCurve` retains immutable cylinder
supports, a certified real branch chart and an affine copying transform.
Evaluation/display witnesses do not define the intersection. Analytic support
equations, exact rational root counts, branch transitions, seams and finite
material clipping determine its components.

The root-exported batch API is:

```python
from anygeometry import ConnectionIntent, plan_intersections, apply_intersections

operands = (
    *(model.handle("face", identifier) for identifier in model.faces),
    *(model.handle("member", identifier) for identifier in model.members),
)
plan = plan_intersections(model, operands, policy=ConnectionIntent.CONNECT)
application = apply_intersections(model, plan, policy=ConnectionIntent.CONNECT)
```

Planning is read-only and binds model identity, revision, complete persisted
content and immutable plan definitions. Applying is atomic and deterministic;
reapplying an accepted plan reuses its result. A stale, changed, wrong-model,
cancelled or exhausted plan raises `GeometryError` without an accepted partial
topology. `IntersectionBatchPolicy` supplies optional predicate/pair budgets and
a cancellation callback. Its defaults impose no operand/intersection count cap.

### Planning again after an edit

```python
from anygeometry import IntersectionReuse

store = IntersectionReuse()              # keep it as long as the model is edited
plan = plan_intersections(model, operands, policy=ConnectionIntent.CONNECT, reuse=store)
# ... edit the model ...
plan = plan_intersections(model, operands, policy=ConnectionIntent.CONNECT, reuse=store)
store.report                             # steps reused and calculated, or why the store was not used
```

The store remembers four steps by their complete input: two faces, a beam axis and a face, two beam axes, and the
arrangement of one face. The plan is the plan of a call without the store, or the same refusal: the same values, the
same `content_checksum`, and the same `encode_intersection_plan` bytes where a plan can be encoded (one with cuts of
cones, splines or oblique extrusions cannot). Candidate search, synchronisation, checks and checksums always run. The
promise holds for a process that has only calculated with the usual processor settings (rounding to nearest, denormal
numbers kept). There are three differences, none of them in a value:

- A cancellation callback is asked less often (once for a reused step).
- With hundreds of plates almost parallel to a pipe or cone the plan can share other objects, with the same values.
- With a NumPy error set to "raise" (`np.seterr`), a table that is built when first needed can raise in one call and not
  in another, depending on what was calculated or reused before.

Plates, patches of cylinders and cones, and faces extruded from a line, an arc or a spline (also equal-arc lofts) are
covered, also when they are cut or have holes, and so are beams on lines, arcs and splines. Steps on a pipe that is one
closed face and on NURBS faces, and pairs of coplanar plates or of patches of one cylinder or cone are calculated on
every call. A policy with a budget, topology-certified planning, the thread and process routes, planning in an epoch and
the experimental R3/R4 contexts do not use the store; `store.report.declined` gives the reason.

The identifiers of plates and of their edges and beams are part of most inputs, so an edit that renumbers them gives
a nearly full calculation once. `max_bytes` (default 128 MiB) bounds the store; the results used longest ago go first. `store.to_bytes()` and
`IntersectionReuse.from_bytes(data)` carry it to another process on the same machine. Data that are damaged or come
from another ANYgeometry source, NumPy or interpreter raise `IntersectionReuseRefused`. The bytes are not protected
against forgery: read only what your own program wrote. `store.send_interim(callback, seconds)`
gives the same bytes to `callback` every few seconds during a planning call, with the steps finished so far.

### Planning with several processes

Other processes can calculate steps before the plan is made. Each has the same model and a store of its own:

```python
for stage in ("crossings", "arrangements"):
    share_intersection_steps(model, operands, policy=policy, reuse=store, stage=stage, share=share)
    mine = store.take_new()              # bytes for the others, or None
    ...                                  # exchange them, and store.merge(data) with those of every other process
plan = plan_intersections(model, operands, policy=policy, reuse=store)
```

`share(costs)` gets the keys of the missing steps with a rough time for each, and returns an iterable of the keys that
this process is to calculate. Processes with the same settings (NumPy's error state is one) and the same steps in
their stores list the same keys, and the next key is asked for when a step is done, so they can be handed out from one queue. The plan, or the refusal, is the one of a
single process with a store, as described above (also for cancellation): a step that is missing is calculated there. ANYgeometry starts no process itself. It helps models with pipes; a model of flat plates gains little.

## Looking at a model that is refused

`plan_intersections` gives a whole plan or a refusal: one pair of overlapping plates, and there is no plan. To show the
other crossings anyway, use

```python
survey = survey_intersections(model, operands, policy=policy, reuse=store)
survey.arrangements, survey.contacts, survey.face_contacts     # as in a plan
survey.loose                             # lines of faces whose arrangement was refused, not divided, and those below
survey.refused                           # what could not be calculated: operands ((kind, id), ...) and reason
survey.approximate                       # pairs whose lines or contacts are approximate, see below; the same items
survey.undecided                         # both: only when it is empty was every crossing of the operands decided
```

It takes the steps of the exact serial planner and goes on after a refused one. Without a refusal the arrangements and
the contacts at faces are those of the plan; contacts between two beams are never part of a survey. It is for display:
it has no checksums and nothing can apply it. Budgets, topology-certified planning, planning in an epoch and the
experimental R3/R4 contexts are not supported.

Three kinds of crossings that the exact serial planner refuses are shown as well. (For a NURBS face and a flat plate alone,
`plan_intersections` and `plan_imprint` have a route of their own, which can give a plan.)

| Crossing | Method | Where it is |
| --- | --- | --- |
| warped four-point plate x flat plate | closed form (`LinePath`, or `NurbsCurve` pieces of a hyperbola) | `loose` |
| warped four-point plate x straight beam | closed form | `contacts` |
| NURBS face x flat plate | section of the whole patch, cut at both outlines (`PlaneNurbsCurve`) | `loose` |

The lines are listed under the warped or NURBS face and have both faces as `owners`. The arrangement of the flat plate
does not contain them, with one exception: when a warped plate stands on the flat one with a whole side, that side is in the
arrangement of the flat plate, exactly as in the plan (within the tolerance of the model, with none of the checks below), and `loose`
has no line. The pair is in
`approximate` all the same.

These lines and contacts are **approximate**: calculated in floating point, for display, with no claim that they are complete.
Every pair that was calculated is in `approximate`, also when nothing was found. A viewer should mark such
lines. What is shown is judged by its distance alone: **every place of a line, and every contact, is within 1e-4 of the size of the
warped or NURBS face (the diagonal of the box around its outline) of both parts**, plus two length tolerances. A part is its material: a hole or a notch is
outside it. Three things follow, and none of them is an error:

- A line can go straight on across a slot or a notch that is narrower than about 2e-4 of the size.
- It can go on where two parts pass each other closer than that without a contact. If they are almost parallel there, or a side of one
  curves away slowly, such a stretch can be long: one face with an edge that rises 0.3 micrometres above a plate has a line across a gap of 7 mm.
- Where two parts are almost parallel, a tiny change of height moves their crossing far. The line is in one of the places where they
  are that close, not always where the surfaces as stated in the model cross.

Nothing that calculates may rely on such a line, nor on there being none; no plan reads them.

Before a line in `loose` is shown it is checked at nine points: they are on both surfaces and inside both outlines, within
1e-6 of the size of the pair (the sum of the diagonals of the two boxes) plus two tolerances (and 1e-14 of the largest
coordinate, for its rounding, which only counts far from the origin); beside a curved side of a NURBS face that is inside the chords
described below. Between these points the rule of the distance above is proved from one end of
the line to the other: a bound of its bend tells how far each piece of it can be from its chord, and pieces that could still be too far
outside one of the outlines are halved. A line that fails, or that needs too many pieces, is dropped,
and the pair is in `refused` with what is left. Distances from the trim of a NURBS face are bounded in space, not measured in its
parameters, so uneven knots do not matter. A curved side of that trim is replaced by chords: a bound from its control points keeps
them within 5e-5 of the size of the face for certain, and samples, or the bound itself where it reaches a knot of the surface, within
1e-6. A side that needs more than 4096 chords for that, with very uneven weights and knots, makes the pair refused, and so does one
at knots so close together that the rounding of a parameter could move it by more than 1e-6 of the size. So does a surface whose sizes differ by
more than 1e10: the largest distance of a control point from the origin from the size of the face, times its largest weight from the smallest,
or its largest knot from the shortest interval of knots or from the interval of parameters that the surface states (`u_range`, `v_range`). The parts of the surface that the face does not use count too. The same goes for a
calculation that fails: two that lie almost in one plane, a
beam along a line of the plate, a section that touches an edge of the patch, a plate with a stated surface that
is not the one of its outline, or an overflow. A place within the length tolerance of a side of one of the two plates is on that side, as in
the plan: a line that runs along a side at up to about that distance can be drawn whole, or up to where it leaves the side.

Most lines and contacts that depend on rounding are refused too. For lines, the calculation is repeated with one part moved by the rounding of the
coordinates (or by a stated surface that is beside the outline by as little), and with the curved sides of a NURBS face moved by
their distance from the chords; if an end of a line is then more than 1e-4 of the size away, or no line is left, the pair is refused. Only the
ends are compared, so a closed line can come or go unnoticed, and lines that are clearly steeper than that and clear of all sides are not calculated again. For
a contact, the heights of the plate 1e-4 of the size before and after it along the beam have to be larger than that rounding. This
is a precaution, not a promise: it does not find every such line, and those that it lets through still obey the rule above.

A model can state a surface for a plate (a `Plane`, or a `CoonsSurface` with sides of its own) that differs from its outline within
the tolerance of the model. If the two differ by more than the rounding of the coordinates (1e-12 of the largest, 1.4e-14 for sides of
its own, or a tenth of the length tolerance where that is less), or if such a Coons surface has uneven points on a side, or a corner of a flat one points
inwards (it can then fold out of its outline), or if the vectors of a stated plane are so long and almost parallel that a place in its
parameters is not known to 1e-6 of the size, nothing of the
table above is calculated or drawn for this plate: each warped or NURBS face near it if it is flat, and each face and beam near it if it
is warped, is named in `refused` with it. A warped plate with uneven points on a side has no known surface at all, and is in
`refused` alone. A side of it that lies on another plate, and a beam along its own edge, are no exceptions.
Flat plates and beams among themselves are as in the plan. Whether a plate is flat or warped is decided as in the plan too: one that
is warped by less than the tolerance for a flat plate counts as flat in both, and a contact at a height within that is not named.

The ends of a line on a NURBS face are found from samples, with a bound from the control points for how far the line can be from the chords
between them: samples are added until that is less than 2.5e-5 of the size, or no side is as close as that. If a line is cut in a wrong
place all the same, the proof finds that it is too far outside, and it is not shown. Neither the check nor the proof says anything of a line that was not found at
all. They are not made for contacts of beams, which are compared with the plate where they are found, nor for the side of a warped plate that
is in an arrangement.

A pair of these kinds is in neither list only when it is certainly apart: the boxes of the two do not meet, or all corners
(control points of a NURBS face) are on one side of the flat plate. The margin is 1e-6 of the size of the pair plus the
tolerance, so a small gap is named. (It is compared in floating point: a gap that is narrower than the margin by a few millionths of it
can go unnamed. The two are apart then all the same.) Plates that have one corner or one side in common in the model are not named when all other
corners or control points of the warped or NURBS face are on one side of the flat plate by that margin, and so far that nothing
beyond the plate is more than a tenth of the tolerance from the common corner or side. For a NURBS face that corner must be a
corner of its net of control points, and the side a whole side of it, exactly by their parameters; places that are only
close in space do not count, and the pair is named. A beam that is an edge of a
warped plate in the model is not named when the plate leads away from it; one of its own that only lies there is.

Not calculated, so in `refused` when near: two warped plates, a warped plate with a curved plate or beam, a flat plate that has a
side that is neither straight nor round, and a NURBS face with anything but a flat plate. A face with a box too large for its
diagonal to be a number is refused alone. `cancellation_check` is asked before each of these calculations and between its parts.

## Curved faces that reach past their edges

A face on a plane, a cylinder or an extruded surface lies inside the box of its edges. A NURBS shell can bulge past them,
and so does a cone face that holds the apex. (Closed ruled surfaces and patches between four curves can do so too, but no
intersection is planned for them; for a volume cut see its contract.) The same goes for a face on a cylinder, a cone or an extruded
surface whose only trim is one rim that goes round: nothing says where it ends, so it counts as the whole stored surface,
from one end to the other. A profile goes round where it comes back to a place, at its ends or between them, also when the
surface is stored with another part of it (`u_range`): the model takes a face anywhere on the profile. The face counts as the part that
closes then, not as the rest of the profile. Known limit: this does not hold for a profile with two separate loops. A wall
round one loop counts from the first loop to the last, so a plate on the other loop or on the stretch between can be refused although it is clear. A cone that is stored up to its apex is taken from the rim to the apex: that
side has no other border. A cone that is stored only as far as a second radius counts from one end of the stored cone to
the other and on to the place of its apex, because such a trim can close there; so a deck above a cone band with one rim is
refused, with a second rim it is not. A pipe with two rims, or with a seam, lies inside its edges. Planning with
members, or with other faces than one flat plate and one NURBS face, does not cut such a face in its interior, except for
*closed cuts*, see below. Two NURBS
faces alone are an exception: they have a route of their own, without the proof below, which cut a crossing in the bulge
correctly in the pairs tried. Where another
face or a member is near the whole face, but not near its edges, the planner therefore has to prove that they are apart;
otherwise the plan is refused and the error names both (a member by its edge). Such a proof counts as one candidate pair
and one predicate where the policy limits them. At a face with a single rim that proof is asked near the rim as
well. Members at a NURBS face are decided from the box of the whole face, without that proof. Faces that share edges on
one NURBS surface are proved to need no line between them on that surface, not in space, so a narrow strip between two
of them is no obstacle.

**Closed cuts.** `plan_intersections` with the intent `CONNECT` cuts a NURBS face by flat plates in a call with any other
faces and members when every such cut is a closed line inside both faces that comes to no edge of either: a deck through a
dome, with beams, bulkheads and further decks. The dome keeps its own edges, undivided; the cut becomes common edges of the
four pieces beside it. It is asked only after the planner has refused the call, so whatever it plans without closed cuts stays
as it is. The call is still refused

- when the cut comes nearer than the tolerance to an edge, an opening or another cut, or the plate ends inside the curved
  face: the reason stands in brackets after the refusal;
- when a member, or another face, comes near the cut or meets the NURBS face away from its edges: a pillar through the dome,
  a bulkhead across the ring;
- when the NURBS face shares an edge with another face of the call (a wall under the dome). Leave that wall out of the call:
  it keeps its edge;
- when a plate with a closed cut has a curved edge, or is also cut along a curve, as by a pipe through the same deck;
- when a piece of the cut turns a whole quarter within one patch, so that its length does not converge, or when the area inside the
  cut is not certified, which every stored piece needs. Both concern domes that lie at an angle to the axes of their own patches;
- when the deck has the coordinates of its four sides (`CoonsSurface()` as parameterization) and is no parallelogram, or carries
  interior edges or a joint along a line.

Points that are fastened to the deck or to its sheet (columns, brackets) go to the piece that holds them, at the same place; one
exactly on a common edge goes to every piece there, for a sheet to the first. Their residual is measured anew when rounding
moves them, and the cut is refused if that is more than the tolerance of the joint. What is fastened to the dome is refused.

It is not used with `plan_imprint`, `plan_volume_cut`, the planning mode `topology_certified`, the seam policy `ring_split`, inside a
planning epoch, or with the experimental planners. Such a plan can be applied only as it was given out, to the model it was made
for, and not inside an open transaction. As with the two faces alone, a second place where the plate comes within the tolerance of
the bulge without cutting it is not named when another cut of the same pair is certain.

`survey_intersections` names every such pair. A NURBS shell with a flat plate is in `approximate`, with the lines that
were found, or in `refused`, as described above. A NURBS shell with any other face is in `refused` when the boxes meet,
without the proof, so a harmless neighbour can be named as well. The other faces of this section are in `refused` with
what the proof leaves.

The proof compares pieces of the curved face, halved up to a fixed amount of work, with the hull of the edges of the
other face. A flat plate whose hull is too near is compared by its real material: its outline without its openings, divided
exactly into strips, with bent edges in the hulls of 64 pieces per edge (of an arc per quarter turn). So a plate may go round
a curved face with a notch or an opening. An outline that crosses itself stays filled. An edge or beam that is bent is
compared by such pieces too. For a flat plate or a member beside a shell of 4 or 12 m it holds down to 0.001 mm in the measured cases.
Two curved shells that run beside each other need about 3 mm at 4 m and 10 mm at 12 m when they rise by 20 % of their
width, 7 and 20 mm at 40 %.

A curved neighbour counts with its material as well, once the hull of its edges is too near. So a sleeve, a panel, a half shell or
a skirt may go round the curved face, a pipe may stand round the top of a dome, and the face may pass through an opening of a
curved neighbour. How each kind is held then:

| Neighbour | Held by | Openings |
| --- | --- | --- |
| Cylinder, cone, extruded surface | strips along its lines, 64 (then 256) per quarter turn, or 256 (then 1024) per spline, and one more at each corner, from edge to edge | open |
| NURBS surface | the cells of a grid in the chart, 16 by 16 and more at its edges, that the edges come into or go round, halved as needed | open; filled in a face trimmed by an intersection curve |
| Warped plate with four straight sides | halves of the surface between the sides | has none |
| Sampled ruled surface (strict audit only) | the surface between its samples, within the box of the edges | filled |
| Patch between four curves (strict audit only) | 32 by 32 cells or more | filled; open in a flat one with straight sides that are run through evenly |

An opening is left out only where it is certain which side of its edges the material is on. Everything else counts as filled, however
narrow it is, and a strip of a round surface is used only up to a quarter turn; where that leaves nothing, the hull decides. A wall
with a single rim is held by the same strips over its whole stored length, so what stands inside it and does not touch it is
apart from it.

A
cone with its apex needs a distance of about 0.01 mm per metre of rim radius on its outer side, a pipe wall with one rim
about 0.1 mm per metre of its radius, one on a closed spline about 0.2 mm per metre of its width; beyond that the proof holds for flat and other convex neighbours outside, however
they are turned. A round opening or notch that goes round such a wall needs as much again for its own radius. For a
neighbour that starts at a corner of the single rim, what meets within a thousand tolerances of that corner (1e-6 to 1e-5 m
by default) counts as the joint at the corner, and the rest is proved apart from the wall. That holds for a flat plate or a
beam that leaves on the outside of a wall that is round outwards there, wherever on the rim the corner lies; at the inside
of a bend it can stay undecided, and is refused then.
An edge of the neighbour that is an intersection curve, or runs slantwise over a NURBS surface, is only known by boxes round
its parts: it adds a few hundredths of its length to the distance needed, for a flat plate only within the plane of the plate.

Known limit: a surface may lie off its edges by the effective surface residual of the model's tolerance (by default
1e-8 m, or 1e-12 of the size of the face where that is more, so for faces over 10 km), and
twice that in the middle of a flat four-sided patch with sampled sides. A face that its edges enclose is held by those
edges, so a contact within that strip only is not noticed.

Known limit: the planner takes a flat four-sided patch for the plate within its outline. A stated surface with straight sides that
are run through unevenly (samples at other distances along a side than evenly) can go beyond that outline, by decimetres on a plate of 3 m. What
meets it only there is not in the plan, and `survey_intersections` does not name it. `strict_audit` finds it only beside a face that itself
reaches past its edges (a wall with one rim, a cone with its apex, a closed ruled surface), and is clean otherwise. `plan_volume_cut` refuses only when the
box round all edges of the patch misses the volume; when that box meets it, also where no edge does, the patch is cut or left out as
the plate within its outline. Only a surface that is given with its samples, by a caller or in a stored document, can be so: a patch
that takes its sides from its edges runs evenly along straight ones.

Known limit of the volume cut: a warped plate with two sides that meet both split into several straight pieces can be
refused when the box comes near it at extreme distance from the origin (seen 0.05 mm above a 2 m plate at 1.7e10 m; at
1e6 m and less the cut is as before).

`has_current_intersection_preparation(model)` checks a local owner receipt from
a complete successful batch. The receipt binds model identity, revision,
complete checksum, covered faces and immutable plan content; partial batches
and disabled face classification provide no exemption. It is not serialized.
`clone_prepared_geometry(model)` carries that proof only across an exact,
independently mutable mesh-attempt copy after verifying both checksums.
Ordinary clones, document loading and edits require fresh classification.
Consumers use these owner APIs to avoid arranging prepared descendants again.

A clone from `clone_prepared_geometry` also holds a live source route for
`query_prepared_material_source_transfer`. `apply_intersections` carries it when
the plan leaves every face, the edges and vertices of every face, their tags and
groups, all sheets and all native supports identical and the source is unchanged,
as when it only attaches a member to a plate edge. Other edges keep their route only with an identical
definition. (A plan of the bounded NURBS route, which splits faces, carries its
own face and edge mapping.) After any other plan that changes the clone, and
after a change inside a caller's transaction, the route is stale and the query
refuses; a plan that changes nothing leaves it as it was. The route is also stale
when an earlier split is part of it, and when the clone or that source has a face
whose native definition is not captured completely (for example a cone, a Bezier
extrusion or a face with a separate parameterization), since a change of it could
not be seen. A source with an open transaction counts as changed when a prepared
clone is cloned, split or prepared again: its route is dropped. Change hooks can run before the route is carried; it is current when
`apply_intersections` returns, unless a hook has edited the source or the clone.

Faces on one identical NURBS surface, such as a shell plate divided along its
stiffeners, are never cut by each other. The planner proves instead that they
only touch along whole shared edges: exactly, in the parameters of the surface,
for every pair of such faces as soon as two of them are close; each pair counts
as a candidate pair. This holds alone and together with members, also when faces
of other surfaces are planned too. Plates and NURBS faces without any member are
still planned by the bounded route, which refuses such faces. CONNECT needs each of
the faces in a Sheet and a declared joint where a shared edge joins two Sheets.
Refused are faces that overlap, meet only at a vertex (four panels round one
point), or store the shared edge twice. A face of another surface is refused too
when the boundaries are apart but the boxes round the whole surfaces are not, as
for a plate through the bulge of the shell. The shared edges are among the `joint_edges` of
the application. The number of pairs grows with the square of the number of
faces: 20 strips take some 15 s, 40 strips some 100 s, with and without members.

Single-pair Member CONNECT and IMPRINT plans use the same arrangement engine
for every qualified occurrence and material interval. CONTACT_ONLY and
KEEP_DISCONNECTED preserve topology and retain all qualified relations.
REUSE_EXISTING requires compatible relations at every parent interval; a
same-owner relation at another station is insufficient. Intent tags, unowned
face attachments and rollback are retained. Legacy relation-only plans remain
revision-bound; repeat their read-only planning after a successful edit.

The engine arranges original operands before fragmentation. Shared physical
joints and material decomposition seams retain separate provenance. Source
lineage, Sheet/Member identity, FaceUse orientation and labels remain owner
data. Positive-area overlaps require an explicit ownership operation and are
not silently removed or accepted by the default batch policy.

`query_trimmed_surface_charts(model, operands=None, *, expected_revision=None,
cancellation_check=None)` accepts Faces, FaceUses and Sheets; omission selects
all faces. Plane charts use their stored affine basis and Cylinder charts their
angular/axial basis. Exact boundary loops include all holes and seam sides.
`evaluate_trimmed_surface_chart` accepts finite arrays shaped `(..., 2)` and
returns shape-preserving world positions. `require_material=True` rejects void
samples. `validate_trimmed_surface_charts_binding` rejects changed source,
occurrences, definitions, tolerance or area evidence. Reused qualification is
bound to complete content, including direct persisted-data edits.

Geometry documents now write **schema 5** and read all previously supported
schemas 1–4. Readers supporting only schema 4 must reject new documents clearly.
Coordinate units, transforms and automation protocol 1 retain their established
semantics. CAD export and CRS reprojection are separate work.

## Acceptance and compatibility

The [final hosted matrix](https://github.com/audunarn/ANYgeometry/actions/runs/36829763205)
passes **32 of 32 jobs**. Its [installed evidence](../reports/general_intersections/installed-qualification-36829763205.json)
binds geometry commit `9e61831b72f01c9beccfce67b8752117bb87e4b8`
(source unchanged from `f7b0a05e9a4a414c6de336431929f2e34969bdea`),
mesher `e21c0fc93662776762430e14450d54ac9192e2e8` and
FEM `83f3d6c81e405ca45f5b7edd7cb7c2afd32804c4` to exact wheel hashes,
resolved dependencies, package byte checks and installed origins.

| Configuration or case | Accepted evidence |
| --- | --- |
| Windows, Linux, macOS 15 Apple silicon and macOS 15 Intel; Python 3.11–3.14 | Full geometry kernel matrix passes; local Python 3.14 suite has 1,095 passes |
| Linux/Python 3.11 minimum dependencies | NumPy 1.26.0 and Shapely 2.0.0 gate passes |
| Installed universal geometry wheel; Python 3.13 on all four platforms | CLI, schema, typing, serialization, representative operations and optional-Shapely boundaries pass |
| Installed public and pinned SDK-2 MCP consumers | Established Windows/Linux/Apple-silicon consumer gates pass; all imports remain outside source checkouts |
| Windows/Python 3.13 full compiled mesher suite | 1,943 pass, 66 explicit skips, clean process completion |
| Windows/Python 3.13 full FEM suite | 1,044 pass, 130 explicit GUI/optional skips, clean process completion |
| Installed generalized FEM; Windows/Linux/Apple silicon, Python 3.13 | Sixteen accepted meshes per platform, forty-eight total; all expected solver admissions pass |
| Exact supplied command replay; target sizes 0.5 and 0.25 | Automatic linear policy; cylinder undo/replacement, requested segment/spacing parameters, all six owner-pair joints, material, source identity/content, downstream references, save/load, undo/redo and regeneration pass |
| Parallel, perpendicular, skew and tangent finite cylinders | Complete shared-node interfaces and analytic material checks; skew fixture checks all four branches with independent eliminated equations, 70-digit residuals and finite-height interval coverage |
| Oblique ellipse; one circular plus two elliptic cuts on one plate | Closed joint-loop coverage, exact material conservation and source/save-load pass |
| Concave two-hole plate, three walls and two beams | Complete material intervals, T-junctions, shared node sequences, source preservation and save/load pass |
| Growing fixtures with 1, 8 and 25 interior-ended cuts | Default automatic meshes pass complete shared-node and material checks without a model-count exception |
| Cylinder material with 1, 2 and 4 holes | General physical charts pass exact cylinder residuals, independent unrolled material areas and source/save-load checks |
| 260-sector cylinder beyond historical atlas scope | Frontal native linear mesh, target 0.05: exact area 2pi and all 260 shared panel interfaces pass; kernel-bound dispatch also covers 257 sectors and a boundary beyond historical patch occurrence limits |

The [current local evidence](../reports/general_intersections/final-user-policy-evidence.json)
records exact source/log hashes and sixteen installed Windows meshes in two
isolated environments with byte-identical wheels. The already passing capacity
check is reused rather than repeated. GUI skips and optional-tool skips are
explicit; they do not establish GUI execution coverage. Intel native consumer
coverage is not inferred from its kernel or wheel checks.

Candidate versions remain geometry 0.4.4, mesher 0.5.1 and FEM 0.4.1.
This is coordinated unpublished development: filenames and version numbers
alone cannot identify the required artifacts. The released comparison uses
geometry 0.4.3, mesher 0.5.0 and FEM 0.4.1; the original replay fails in
structural preparation with source unchanged. Mesher 0.5.0 lacks the later
recovery API, so that comparison uses its released application defaults.

Following the user's clarification, default direct calls use the existing
15-degree admission floor and keep recovery opt-in. A conforming diagonal
beam in a 2-by-1 plate imposes a 26.565-degree corner and now meshes directly.
An explicit caller-supplied 30-degree policy still rejects it atomically.
The historical preferred S3 repair target remains 30 degrees, without becoming
a default rejection threshold. Other numerical and quality limits remain
unchanged. Favorable parameter-chart angles cannot override physical quality.

Primary cylinder dispatch selects general material charts for holes and for
components beyond historical atlas/patch cardinality scope before invoking
historical qualification. Direct historical APIs retain their fixed evidence
scope; a failed historical certificate never becomes a general acceptance.

Equivalent and unambiguous feature output-role changes retain structural owners,
sections, loads, supports and authored parameters. Ambiguous bay-count changes
require an explicit semantic role remap and remain atomic refusals. Attachments
without an exact source axis, point or edge remapping definition are also refused
atomically. These refused inputs have no accepted-coverage claim. Positive-area
overlaps still require an explicit ownership operation.

## Retained earlier evidence

These records retain their original source/artifact scope and conclusions.
They do not qualify later changes. Complete logs and artifacts remain attached
to each hosted run; compact records retain failed and unaccepted configurations.

| Hosted record | Original outcome |
| --- | --- |
| [36795873823](../reports/general_intersections/installed-qualification-36795873823.json) | Earlier installed cylinder checks pass; overall matrix fails five planar-area gates |
| [36798593408](../reports/general_intersections/installed-qualification-36798593408.json) | All 32 jobs pass the earlier six-case consumer scope |
| [36809696642](../reports/general_intersections/installed-qualification-36809696642.json) | 31/32; Windows and Apple silicon twelve meshes each; Linux four before skew timeout |
| [36814130573](../reports/general_intersections/installed-qualification-36814130573.json) | 30/32; Apple silicon twelve meshes; Windows/Linux four each before skew timeout |
| [36818408300](../reports/general_intersections/installed-qualification-36818408300.json) | 29/32; all three native jobs accept four meshes each before skew timeout |
| [36823318546](../reports/general_intersections/installed-qualification-36823318546.json) | 29/32; seven meshes per platform before incorrect Sheet-target preflight lookup |
| [36825533614](../reports/general_intersections/installed-qualification-36825533614.json) | 31/32; Linux/Apple silicon fifteen meshes each; Windows four before skew timeout, with S3 preparation complete at 879 seconds |

The local [previous candidate](../reports/general_intersections/final-local-evidence.json)
passes fifteen meshes and its recorded full suites. The current candidate adds
capacity/default-policy coverage and passes the final complete matrix, preserving
the same 900-second per-command budget. Earlier failures remain failures in
their original evidence. Released 0.4.3/0.4.4 and specialized cylinder records
in [compatibility](compatibility.md) also retain their historical scope.

## Consumer handoff

The implementation is reviewable in four stages. Follow-up corrections stay
on the same development branches and retain the failed evidence above.

| Stage | Initial review checkpoint | Final owner binding |
| --- | --- | --- |
| Exact curves and schema 5 | [Geometry b2e20bd](https://github.com/audunarn/ANYgeometry/commit/b2e20bd) | Geometry source f7b0a05; schema-5 codecs and analytic curve regressions |
| Original-operand arrangements, batch preparation and material charts | [Geometry 6557b2c](https://github.com/audunarn/ANYgeometry/commit/6557b2c) | Geometry source f7b0a05; complete content binding, exact prepared copies and rollback |
| Mesher and FEM integration | [Mesher dda50e4](https://github.com/audunarn/ANYmesh/commit/dda50e4), [FEM fa7e666](https://github.com/audunarn/ANYfem/commit/fa7e666) | Mesher e21c0fc and FEM 83f3d6c; detached preparation, owner targets and physical material charts |
| Installed qualification and compatibility handoffs | [Geometry 11b989a](https://github.com/audunarn/ANYgeometry/commit/11b989a) | Sixteen-mesh installed gate per native platform; hashes and outcomes in the current evidence |

The [owner handoff table](general_intersections_owner_handoffs.md) records the
schema, exact-curve, coordinate and preparation contracts for other consumers.
These commits do not merge or publish a new package. Candidate versions alone
cannot identify this unpublished coordinated development; use source commits
and wheel hashes.

- ANYmesher/ANYfem use the batch preparation contract on detached design copies,
  then remap accepted mesh associations through source lineage. Geometry owns
  intersection/topology truth; consumers own discretization and quality gates.
- ANY3dView evaluates schema-5 curves through geometry owner APIs. Exact-curve
  decoding/evaluation checks pass on Windows/Python 3.13; the Python 3.14 local
  viewport check skipped because its triangulation extra was unavailable.
- ANYfileio/native document readers should delegate schema-5 decoding to the
  matching geometry owner. Preserve semantic dependency failures when that
  owner is missing. Older readers must not reinterpret new curves as circles
  or polylines.
- ANYfileio-occt/CAD owners must preserve the elliptic basis and the two analytic
  cylinder supports/branch definitions when defining a future export contract.
  Any approximation needs an explicit separate error contract. This work does
  not activate CAD export.
- ANYgeometry-mcp discovery/schema resources and ANYopenSoft capability ledgers
  need new evidence before claiming generalized capability. Frozen release and
  specialized cylinder entries remain historical; this development report
  cannot replace their acceptance records.
