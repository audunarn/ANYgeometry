# Submodel volume cut contract (C0, proposed)

Status: proposed contract for owner review, 2026-10-09. Slice S2a (planar and cylindrical shells
without members, axis-aligned or rigidly placed boxes) is implemented in
`src/anygeometry/volume_cut.py` on branch `claude/submodel-s2a` (section 9); no existing
intersection code is changed.
Plan: `C:/Github/ANYfem/docs/handoff/submodelling-20261009/PLAN.md` (revision 3, gaps G1a-G1c).

ANYgeometry owns cutting a user-given volume out of a structural model: the imprint of its
boundary, the inside/outside classification, the partition of attached members, the bounded
extraction and the geometric part of the identity map. Names below are proposals.

## 1. Volume

`BoxVolume(lower, upper, transform: AffineTransform | None = None)`: a closed box in the
model frame, optionally placed by an affine transform. Containment uses the model's
`TolerancePolicy`. Cylinders and spheres are later candidates.

## 2. Plan and apply

- `plan_volume_cut(model, volume, *, policy) -> VolumeCutPlan` is read-only and bound to
  the model id and revision. It lists the faces and members the boundary crosses, the
  expected changes, and any typed refusal before anything mutates.
- `apply_volume_cut(model, plan, *, policy) -> VolumeCutResult` runs on a detached clone and
  never on the user's document. It applies the plan in one change and returns:
  - `working_model` and `change_set`;
  - a classification of every descendant face, edge and member span as `INSIDE`, `OUTSIDE`
    or `ON` the boundary;
  - `cut_edges`, the new edges created on the volume boundary (artificial cuts), kept
    separate from `original_boundary_edges`, the pre-existing free or loaded edges inside;
  - the lineage needed for the identity map (section 5).
- Route (informative): imprint the box planes through the existing batch intersection
  workflow with `ConnectionIntent.IMPRINT`, either by inserting temporary cutting faces into
  the clone or through a native plane operand (an open decision; S0 did not need it).
  Classify each descendant by a point strictly inside it, or a member span by its midpoint.

## 3. Members across the boundary (G1b)

`split_member` refuses members with attachments or junctions (`model.py:3998-4003`). The cut
needs a qualified remap: partition the member at the boundary parameter, remap its
attachments and junctions onto the inside and outside descendants, and record structural
lineage. A member whose relations cannot be remapped is a typed refusal, never a silent
detachment.

## 4. Bounded extraction (G1c)

`extract_model_closure` expands dependencies: members bring edge uses, attachments bring
both parents, and junctions bring members, sheets and attachments (`closure.py:377-413`). It
can therefore reintroduce outside structure. The cut needs
`extract_bounded_closure(working_model, inside_handles, volume)` with these rules:

- No face, edge or member span classified `OUTSIDE` enters the result.
- A relation (attachment, junction) whose parents are not all inside is remapped onto inside
  descendants when its own geometric support lies inside or on the volume. Otherwise it is
  listed as `straddling`, and the caller must refuse.
- After extraction, every retained face sample and member span is verified inside or on the
  volume.

## 5. Identity map (geometry part)

Per entity kind (vertex, edge, face, sheet, part, member, attachment, junction): source handle,
then clone handle, then descendants through the replacement history, then submodel handle
through the closure map. Each step is explicit. Anything that cannot be resolved goes into an
`unresolved` set and is never dropped silently. ANYfem composes this with its own attribute
bindings.

## 6. Refusals (typed)

- The volume contains no structure.
- A boundary plane coincides with, or is tangent to, a model face within tolerance
  (a zero-thickness slab).
- An unsupported surface family for the plane imprint, or a missing planar-overlay capability.
- A member with attachments or junctions when the qualified remap (section 3) is unavailable.
- A straddling relation without a remap.

## 7. Related findings from S0

Cut geometry that contains holes depends on two owner routes that fail on HEAD
(`s0/repro_hole_routes.py`): `punch_circular_hole` patches carry no qualified surface support
for structural preparation, and a neutral trimmed hole fails the mesher's qualified-S3 repair.
An O-grid on an explicit `Plane` surface works. Both failures are flagged separately.

## 8. Open for owner review

- Cutting faces inserted into the clone versus a native plane-imprint operand.
- Whether the classification should be returned per descendant or as a region query.
- The containment tolerance on the box boundary (`ON` versus `INSIDE`).

## 9. Implementation (slice S2a)

- API: `BoxVolume(lower, upper, transform=None)` (a 4x4 proper rigid transform),
  `plan_volume_cut(model, volume) -> VolumeCutPlan` (read-only, bound to model id, revision and
  checksum) and `apply_volume_cut(model, plan) -> VolumeCutResult`. Typed refusals are
  `VolumeCutError.code`: `VOLUME_INVALID`, `VOLUME_EMPTY`, `VOLUME_COINCIDENT`,
  `VOLUME_SURFACE_UNSUPPORTED`, `VOLUME_CURVE_UNSUPPORTED`, `VOLUME_MEMBERS_UNSUPPORTED` and
  `VOLUME_RELATIONS_UNSUPPORTED` (seam members are partitioned since S2b, section 10; the rest is slice
  S2b), `VOLUME_STALE_PLAN`, `VOLUME_IMPRINT_FAILED`, `VOLUME_SOURCE_INTERSECTION`,
  `VOLUME_FACE_DEGENERATE`, `VOLUME_LEAK`, `VOLUME_LINEAGE`.
- **A face counts as a whole, not only its edges.** Edges enclose a face on a plane, a cylinder, an extruded or an open
  ruled surface, and a patch with two opposite straight sides. A NURBS plate, a cone with its apex, a face on a closed
  ruled surface (judged by the whole surface), a face on a cylinder, cone or extruded surface with a single rim that
  goes round (judged by the whole stored surface, on a profile that closes only in a part by that part; a cone stored up to its apex from the rim to the
  apex, another cone also on to where its apex would be) and a patch between four curves can reach the box with their edges outside it: then the plan is refused with `VOLUME_SURFACE_UNSUPPORTED`, unless the face is proved clear of the box.
  Known limit, as before: this does not hold for a completely flat ring stored as a closed ruled surface with only its inner rim as edge. It can still be left out of the cut,
  and `strict_audit` can call the model clean. The planner and the survey refuse such surfaces.
  Known limit: where the edges enclose the face, a surface that lies off its edges within the effective surface
  residual of the model's tolerance (by default 1e-8 m, or 1e-12 of the size of the face where that is more; twice that in the middle of a flat patch with sampled sides) is not seen in that
  strip. For NURBS the proof holds down to about 0.001 mm, for a cone to about 0.01 and a wall with one rim to about 0.1 mm per metre of the radius; for a patch
  between four curves its enclosing box decides, which can be larger than the patch by about the rise of its sides, and
  at extreme distance from the origin by the rounding there (0.24 mm at 1.7e10 m). That box also decides for a warped
  plate when two sides that meet both consist of several straight pieces. A flat patch whose sides are run through unevenly (stored samples at uneven distances) can go
  beyond its straight edges: the plan is refused when that part may reach the box and the box round all edges of the patch does not. Known
  limit: when that one reaches the box, also where no single edge does, the patch counts as the plate within its outline, and
  what it has beyond that is missing from the extract without a word.
- **Extents are conservative**, never sampled: exact per box axis for straight edges, circular
  arcs and elliptic arcs (the sinusoid extremes on the sweep), the control hull for Bezier
  splines, and the curve's own outward enclosure for the other exact curve families
  (transformed into the box frame through its corners); other curves refuse. Only the exact
  ones may decide box-side membership and containment: a loose bound that cannot prove either
  refuses as `VOLUME_CURVE_UNSUPPORTED` rather than as an intersection or a leak. A planar or cylindrical face's extent is its boundary's:
  a planar face lies in the convex hull of its boundary, and on a cylinder a linear function of
  position is linear in the axial coordinate along each generator, so its extremes over the
  face lie on the boundary.
- **Plan**: selects the faces whose extent reaches the box; refuses surfaces other than planes,
  cylinders and planar four-sided (Coons) patches with straight coplanar boundaries (ANYfem's
  default plate); refuses a planar face with material in a box plane, found by points verified
  strictly inside its material domain (`MaterialDomain`, holes respected; an overlap too small
  to be found there is still refused by the imprint itself); refuses members that reach the
  box unless the caller declares them droppable (`droppable_members`: members that carry no
  structure, such as those with no beam section; they are left out of the extract and listed in
  `dropped_members`, and still refuse if they have attachments or junctions), attachments that
  target a selected face or one of its edges, and junctions that involve a sheet using a
  selected face.
- **Apply**: clones the model, adds the six box faces with explicit `Plane` surfaces as
  temporary cutting faces (section 8's first option), and imprints them with
  `plan_intersections`/`apply_intersections` and `ConnectionIntent.IMPRINT` (member
  connections off). The batch also pairs source faces with one another; the slice requires
  them to be prepared already, and refuses (`VOLUME_SOURCE_INTERSECTION`) if the imprint traces
  any new edge on a source face away from the box. Only descendants of the plan's faces are
  classified (every other face's conservative extent misses the box). Each one is classified by a
  point **verified strictly inside its material** (candidates from a scanline of its boundary
  in the face's chart, checked with `MaterialDomain.contains_loop`; none verified refuses).
- **Bounded extraction**: `extract_model_closure` of the inside faces with geometry only (the
  structural closure follows coedges across the shared cut edges and keeps sheets complete, so
  it would pull the outside parts of split faces back in). Parts and sheets are rebuilt in the
  extract from their inside face uses (same name, topology policy and orientations); a sheet
  declaring non-manifold edges inside the box refuses. The returned `ModelClosure` is then
  completed: every rebuilt part, sheet, face use and coedge is mapped one to one to its
  counterpart in the working clone, so the maps are bijective over every extracted entity and
  `to_transport()` round-trips. Refused if the closure maps any outside or cutting face, or if
  any extracted face's extent leaves the box.
- **Cut edges**: an extracted edge is an artificial cut when material was removed beside it:
  it is new, or its source edge had more face uses in the source than it has in the extract.
  A pre-existing free edge lying on a box side is therefore an original boundary, not a cut.
  Every cut edge must lie on a box side (grouped `x0` to `z1`; an edge on a box edge is in
  both groups).
- **Lineage**: `lineage[(kind, extracted id)] -> source ids`, through the closure to the
  working clone and from there to the source: the replacement history for faces, edges and
  vertices; ids for sheets and parts; for face uses (not in the replacement history) the source
  use of the same sheet whose face is an ancestor; for coedges the source coedge of that use on
  an ancestor edge. Extracted entities without a
  source are `created` when they are the cut's own (on the box, the via vertex of an arc the
  imprint split or traced, or a point where the imprint split a source edge: shared by exactly
  two extracted edges descending from the same source edge) and `unresolved` otherwise;
  nothing is dropped.
- Evidence (`tests/test_volume_cut.py`, 27 cases): a plate through the box (area, lineage, cut
  sides, source checksum unchanged), a rotated box, a box past one plate edge, a plate edge
  lying on a box side (not a cut), a T-junction (one shared inside junction edge used by three
  faces, not a cut), an O-grid plate with a hole inside the box and crossing it, a cylinder
  patch across the seam of two cylinder faces, a cylinder cut by a box tilted 20 degrees about a
  transverse axis (elliptic traces), a disc whose x-extreme lies half a 129-sample step off the
  samples (a sampled extent would miss the box at x >= 0.99999; the cut finds it), sheets and
  parts with lineage and a complete, transportable closure, a box plane inside a hole of a face
  lying in that plane (not coincident), a distant non-planar Coons face (not classified),
  crossing unprepared faces, relations and members near the box, and the other refusals.
  Containment is checked independently by maximizing each box coordinate along every extracted
  edge (grid plus golden-section refinement) against the unenlarged box. Audit provenance is
  checked finding by finding: each extracted finding exists right after the imprint and lifts
  through the lineage to a source finding of the same code (cut-made entities standing in for
  removed material), except the finding below.
- **Finding for the intersection owner.** When the imprint splits an arc (a hole boundary) or
  traces a plane on a cylinder, the new arcs' via vertices are reported `VERTEX_FACE_INTERIOR`
  by the strict audit. The finding is present in the working model straight after
  `apply_intersections`, before extraction; the volume cut does not change it.

## 10. Seam members (slice S2b)

Branch `claude/submodel-s2b`. Members that reach the box are partitioned at it when they are
**seam members** there; free-standing members still refuse.

- **Plan**: a member reaches the box when the extent of one of its axis edges does. A
  droppable member is dropped as in S2a. Any other reaching member is listed in
  `partitioned_members` when every reaching axis edge is an edge of a face the plan selected
  (a seam member: the imprint splits that edge together with its face). Otherwise the cut
  refuses with `VOLUME_MEMBERS_UNSUPPORTED`. An attachment or a junction on a dropped or
  partitioned member refuses with `VOLUME_RELATIONS_UNSUPPORTED`, and so does an attachment of
  any member whose target is near the box: a selected face, one of its edges or vertices, a sheet
  using a selected face, or a dropped or partitioned member (an outside member resting on a
  stiffener inside the box would otherwise lose its attachment silently).
- **Apply**: the imprint has already split and re-ranged the member's edge uses in the working
  clone. A partitioned member's uses on extracted edges are its inside part:
  - They must be one contiguous run of the axis. A member entering the box more than once
    refuses with `VOLUME_MEMBERS_UNSUPPORTED`.
  - Every use left out must lie outside the box, judged by the midpoint of its edge. Otherwise
    the cut refuses with `VOLUME_MEMBERS_UNSUPPORTED`.
  - An orientation reference must itself have been extracted. Otherwise the cut refuses with
    `VOLUME_RELATIONS_UNSUPPORTED`.
  - A member that only touches the box is not carried.
- **The new member** is built in the extract over the run:
  - It keeps the clone's edge orientations, name and metadata, and each edge use keeps its
    working use's metadata (which the imprint carries through the split).
  - It belongs to the rebuilt part of its part, or to a new part with the same name.
  - The member and each of its edge uses map one to one onto their counterparts in the working
    clone, so the completed closure stays bijective and transportable.
  - The new member's own edge-use ranges are re-normalized over its run (arc-length, as
    `add_member` does).
  - `member_ranges[new member] = (source member, (start, end))` gives the source member's
    parameter interval it covers.
- **Lineage**:
  - A member maps to its source member.
  - A member edge use (not in the replacement history) maps to the source use of the same
    member whose edge is an ancestor of its edge.
  - `source_members` lists the member entries.
- Evidence (`tests/test_volume_cut.py`, 8 more cases, 35 in total):
  - A 2 x 3 face grid with three stiffeners on its seams: one partly outside on both sides; one
    ending inside the box; one transverse with reversed axis edges. Checked: ranges, axis
    continuity and end points, that the members stay seam members, use lineage, one part,
    a complete transportable closure, and audit provenance.
  - Determinism.
  - A member outside the box is not carried.
  - Refusals: a U-shaped member entering twice; an orientation reference outside the box; an
    attachment on a partitioned member; an outside member's attachment targeting a partitioned
    member (review round 1).
  - Member edge use metadata survives the split and the rebuild (review round 1).
  - ANYfem's `generator.stiffened_panel` with beam groups assigned was also cut with the
    box (0.5, 0.2, -0.1)-(1.5, 0.8, 0.1). This was a probe, not a test in this repository. It
    carried the two stiffeners inside the box with ranges (0.25, 0.75) and (0.2, 0.8), and
    nothing was unresolved.

## 11. Orientation (review of S4b, round 3)

- Every extracted face must keep its source face's surface normal. It is compared at a point
  verified inside the extracted face, against each source face at that point. A dot product
  below 0.99 refuses with `VOLUME_ORIENTATION`.
- A planar rectangular split uses the source plane to orient the rebuilt chart. Both loop
  windings retain the physical plate side used for beam offsets and shell transfer.
- `test_imprinted_rectangular_piece_keeps_source_plane_side` exercises both windings and
  independently injects a contradictory face normal to exercise the typed extraction guard.
