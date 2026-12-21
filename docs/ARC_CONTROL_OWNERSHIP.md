# Arc control ownership after splitting

Status on main: implemented and merged in PR 74 (merge `426c4fe`, 2026-12-16). Owner decisions 135 (the split retires
the replaced control role and keeps the point) and 138 (all four questions below answered as recommended).

## Owner questions (answered yes by owner decision 138)

1. Keep the retired-control record as a kernel extension (`anygeometry:retired_controls`, no schema bump)? **Yes.** A schema-15 attempt changed the version of existing cone/pipe models.
2. Reuse of a retired point ends its retirement for good (the point-to-edge link is dropped; the edge's replacements stay in `replacement_history`)? **Yes.**
3. Leave splines, the r4 split sites and model insertion/copy without retirement for now? **Yes** (follow-up slice if the mesher needs them).
4. Accept that documents are not authenticated: a hand-crafted, re-signed record is only checked structurally and geometrically (point lies on the live replacing arcs), and an older kernel that edits a file cannot end a retirement it does not know (a point reused and unused again by an older writer can be re-instated on load)? **Yes**; the geometric gate is the safeguard, a stronger proof would need the original arc stored.

## Problem

`GeometryModel.split_edge` replaces an arc by two arcs and creates two new via
points, which it marks as kernel-owned construction vertices
(`mark_construction_vertices`). `vertex_role` counted that mark as a second
"use" next to the single arc-control use and returned `MIXED`. The strict audit
treats only `curve_control`/`construction` as control-only
(`_StrictAuditState._is_control_only_vertex`), so the new via points were audited as
topological vertices and produced `vertex_face_interior` issues. The same seam
authored directly as two arcs has plain (unmarked) via points: role
`curve_control`, strict audit passes.

## Decisions

1. **Role.** Ownership applies only to via points that `split_edge` itself created.
   The split records each new via with its arc (`GeometryModel.split_controls`).
   Such a point reads `CURVE_CONTROL` while it is construction-marked, is the via
   of its recorded arc and has no other edge, attachment or orientation use; any
   other use, or unmarking, ends the record for good. Every other
   construction-marked control (authored and marked later, imprint-made, spline
   controls including those of a spline split) stays `MIXED`, as before. A model
   that never splits an arc has no record and is unchanged in role, audit,
   incremental audit and serialization. Copies (`extract_model_closure`, entity
   copies) carry a still-valid record to the copied via and arc.
2. **Audit.** `_is_control_only_vertex` follows the role. An incremental audit
   revisits a vertex on a vertex ownership change only if the vertex has a split
   record.
3. **Retirement of the replaced via point (owner decision 135).** The split
   operation retires the replaced arc's control role and keeps provenance; it
   never deletes an authored point (deletion stays with the model author).
   - `GeometryModel.retired_controls`: vertex id -> ids of the replaced edges it
     controlled. The edge's replacements stay in `replacement_history()`.
   - `VertexRole.RETIRED_CONTROL`; the strict audit treats it as control-only,
     so a split model audits like the directly authored two-arc seam.
   - Only arcs; only when the old via has no other edge use, attachment or
     orientation member and is not construction-marked (kernel-owned vias are
     still deleted by `_retire_unreferenced_owned_control`). Position, id, tags
     and groups are untouched.
   - Any later edge use of the point ends the retirement permanently (it is then
     `topological`/`curve_control`/`mixed` from its real uses and audited as
     such; deleting that edge does not re-retire it). The author may still
     `remove_vertex` it, which drops the record. The cleaner never removes it.
   - Persistence: a kernel extension `anygeometry:retired_controls` (`{"kernel":
     "anygeometry.split_edge/1", "records": [{"vertex_id", "replaced_edges"}],
     "split_controls": [{"vertex_id", "edge_id"}], "ended": [vertex ids]}`; `ended`
     lists points whose record has ended, so incremental audits revisit them after
     a reload too) written only when an effective
     record exists. A payload of that name without the kernel marker is somebody
     else's extension and round-trips untouched (writing is refused only if the
     model also has records to store); no schema-version bump, so models whose splits retire a via keep
     their version (a first attempt at schema 15 changed the version of existing
     cone/pipe models and was dropped). An older reader keeps the extension
     opaque and audits the old point again (fail closed). Loading rejects
     duplicates, missing vertices, vertices with uses, live/unknown/unrecorded
     replaced edges, non-arc or off-arc provenance.
   - The role is a derived gate: `RETIRED_CONTROL` only while the point is clean
     (no edge, attachment or orientation use) and still lies on live arcs that
     descend from the replaced edge. If the seam is edited or the point moved the
     record is inert (role `topological`, audited again) and is not written to
     documents. Commit and restore validate structure (uses, uniqueness,
     replacement record, allocated ids); document load also validates the geometry.
   - A later split of an arc that the point controls again records the new
     replaced edge (re-retirement is deliberate: the point is again the control
     of a replaced arc).
   - Limits: insertion/copy into another model carries no retirement (the replaced
     edge is not copied; the point arrives as a plain authored point); splines and
     the r4 split sites are not covered; an attachment removal exposes a point to
     incremental audit via a vertex ownership change.

## Owner questions (answered by decision 138; kept as asked)

- Extension record (chosen) versus a schema-version bump: the extension adds a key
  to the document of every model that splits an arc with an authored via (extensions
  object only; topology and version unchanged).
- Reuse ends retirement for good and loses the via-to-edge link (the edge's
  replacement stays in `replacement_history`).
- Splines, the r4 split sites and model insertion/copy are not covered (see limits above).

## Acceptance criteria

- `tests/test_arc_control_ownership.py`: split arcs and directly authored arcs
  give identical roles and strict-audit results in both orientations, with and
  without a save/reload round trip; the retired old via keeps id, position, tags, groups
  and a provenance record, and the audit passes with no caller action.
- Control that is also an endpoint, construction mark on an endpoint, and a
  genuinely unshared vertex still error / stay `MIXED`/`TOPOLOGICAL`.
- Models that never split an arc are bit-identical to main in roles, strict audit,
  incremental audit and serialized document. The only changed results are for via
  points created by `split_edge` on an arc (and their copies) and for the authored
  via such a split retires. Changed test expectation: one, in
  `test_volume_cut.py::test_a_plate_with_a_hole` (split-made vias: no `VERTEX_FACE_INTERIOR`).
