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
- Both points are evaluated on the same support, so the measure contains only the clipping: no member
  sampling, no residual (`max_residual` does not widen the tolerance), and equivalent seam coordinates
  evaluate to the same point.
- Supports without an unclipped inverse (no support, boundary-less Coons charts handled by the topology
  inverse, supports without `local_uv` such as `NurbsSurface`) are not checked; those inverses are not
  clipped by `face_local_uv`.
- Pairwise tolerance: the relation's `tolerance_used`, floored at `TolerancePolicy.length`. Batch tolerance:
  the contact's qualified world tolerance.

## Not covered (follow-ups)

- Hand-declared records (`GeometryModel.add_attachment` / `ensure_attachment` called directly) are not checked.
- `restore_topology` and `from_dict` do not check stored stations.
- Attachment remaps (`intersections._remap_face_attachments`, `attachment_remapping`,
  `edge_attachment_remapping`) still map through the clipped `face_local_uv`.
- The batch `VERTEX_ON_FACE` route already refuses a clipped station through its face-contact residual
  check (plain `GeometryError`, unchanged).
- No frame repair: a face whose chart does not cover it still cannot carry stations outside the chart.

## Tests

`tests/test_attachment_station_refusal.py`: the batch and pairwise reproducers (refused and rolled back),
in-frame controls with unchanged parameters, and a station clipped within tolerance that is not refused.
