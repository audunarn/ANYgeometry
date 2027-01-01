# Route-written face stations outside the face chart are refused

Status: implemented on `claude/route-station-refusal-20261205` (owner decision 2026-12-05, "narrow to the defect").

## Defect

`GeometryModel.face_local_uv` clips a support's chart inverse to the unit square, and a `Plane` frame need
not cover its face. The batch route (`apply_intersections`, `member_joints.declare_member_contacts`) and the
pairwise route (`apply_imprint`, member-face / member-sheet relations in `intersections.py`) stored such a
clipped inverse as the attachment's face parameters. The record then named another point of the support
(a member foot at (8, 5, 0) on a 10 m plate with a 5 m frame was stored as uv (1, 1) = (5, 5, 0), 3 m away),
and ANYmesh coupled the member there silently.

## Behaviour

Where the route computes a face station, `attachment_stations.require_route_station` takes the route's own
world point and the support's unclipped chart inverse of it. Only when that inverse lies outside the unit
square, and the stored parameters evaluate (on the same support) farther from it than the route's tolerance,
the route raises `AttachmentStationMismatch` (a `GeometryError`) before the record is written; the enclosing
edit is rolled back. Nothing is repaired.

- Stations whose inverse lies in the unit square are not evaluated, so ordinary records are written exactly
  as before (bit-identical).
- The measure is the in-plane separation between the stored parameters evaluated on the support and the
  world point the route computed (review dc3dc57: rebuilding that point from its unclipped inverse let
  roundoff flip the verdict near tolerance both ways). The normal offset of a witness lying off the plane
  within the route's tolerance is not counted; no member sampling, no residual (`max_residual` does not
  widen the tolerance).
- Only ordinary faces are checked, in both routes: a `Plane` support and no separate parameterization
  (owner, 2026-12-05: "cover ordinary faces only"). There `face_local_uv` and every route detector invert the
  same chart, the support itself.
- Pairwise tolerance: the relation's `tolerance_used`, floored at `TolerancePolicy.length`. Batch tolerance:
  the contact's qualified world tolerance.

- A member that lies in the plane of a flat plate and only touches its outline (2026-12-31) is not refused where the
  plate has no parameters for the place: `outline_station` gives None, the common vertex of member and outline is the
  joint, and no record is written. Beside a notch of a face without a stored plane, where the iteration of
  `face_local_uv` can end at another place, it looks for the parameters in the whole chart.

## Not covered (documented gaps and follow-ups)

- Faces with a separate parameterization are not checked at all, in either route: a clipped station there is
  still stored as on 62ac2f4 (known gap; the detectors write uv in either the parameterization or the support
  chart, so one guard chart can falsely refuse, as review r1 showed for an arc on a 10 m `Plane` support with a
  1 m parameterization). Pinned by the strict-xfail tests `test_known_gap_*_outside_a_parameterization_*`.
- Faces on other supports (cylinders, cones, ruled, Coons, NURBS, no support) are not checked.

- Hand-declared records (`GeometryModel.add_attachment` / `ensure_attachment` called directly) are not checked.
- `restore_topology` and `from_dict` do not check stored stations.
- Attachment remaps (`intersections._remap_face_attachments`, `attachment_remapping`,
  `edge_attachment_remapping`) still map through the clipped `face_local_uv`.
- The batch `VERTEX_ON_FACE` route already refuses a clipped station through its face-contact residual
  check (plain `GeometryError`, unchanged).
- No frame repair: a face whose chart does not cover it still cannot carry stations outside the chart.
- Vertex-merge drift (review r1, documented limit): a later batch contact can merge an earlier
  `VERTEX_ON_FACE` source vertex (`intersections._merge_vertex`, about line 822), rewriting `source_id` but
  keeping the earlier checked uv; the reviewer measured 1.5e-9 m from the stored station against the record's
  1e-9 m tolerance in a three-plate batch. `_merge_vertex` and the `VERTEX_ON_FACE` write are unchanged by
  this branch, so 62ac2f4 takes the same path (not separately reproduced here).
- A refused edit is rolled back (entities, records, revision), but ID allocators that advanced inside the
  edit are not: the next attachment ID after a refusal can be higher than without the refused edit, which
  changes the serialized checksum of later models (review r1, documented limit).
- Edge rounding on extreme frames (documented limit): the check fires only when the support's inverse of the
  route's point lies outside the unit square. On a very large frame (e.g. a 1e8 m basis) the inverse of a
  point about 3e-9 m outside the frame edge rounds onto the edge (exactly 1.0), so nothing is clipped as far
  as the check can see and the station is stored without refusal, although it lies beyond the 1e-9 m
  tolerance from the stored point.

## Tests

`tests/test_attachment_station_refusal.py`: the batch and pairwise reproducers (refused and rolled back),
in-frame controls with unchanged parameters, a station clipped within tolerance that is not refused, an arc
station on a parameterized `Plane` that is stored as on 62ac2f4, and two strict-xfail known-gap tests (batch
and pairwise clipped stations on parameterized faces, not checked; they show as XFAIL, not as passes).
