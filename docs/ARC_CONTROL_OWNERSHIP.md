# Arc control ownership after splitting

## Problem

`GeometryModel.split_edge` replaces an arc by two arcs and creates two new via
points, which it marks as kernel-owned construction vertices
(`mark_construction_vertices`). `vertex_role` counted that mark as a second
"use" next to the single arc-control use and returned `MIXED`. The strict audit
treats only `curve_control`/`construction` as control-only
(`StrictAudit._is_control_only_vertex`), so the new via points were audited as
topological vertices and produced `vertex_face_interior` issues. The same seam
authored directly as two arcs has plain (unmarked) via points: role
`curve_control`, strict audit passes.

## Decisions

1. **Role.** A construction mark records *ownership*, not a geometric use.
   `vertex_role` returns `MIXED` only when a topological use (edge endpoint)
   combines with a control use or a construction mark. Control use plus
   construction mark, without topological use, is `CURVE_CONTROL`. Construction
   alone stays `CONSTRUCTION`; control alone stays `CURVE_CONTROL`; topological
   plus control (a control that is also an endpoint) stays `MIXED` and is
   still audited as a vertex, so the error is preserved.
2. **Audit.** `_is_control_only_vertex` is unchanged; it follows the role.
   A genuinely unshared vertex (no control use) remains `TOPOLOGICAL` and is
   audited.
3. **Retirement of the replaced via point.** The kernel does not delete
   user-authored data: the original via point of the replaced arc is not
   construction-marked, so it is retained as an isolated point. An isolated
   point lying on a seam is a real T-junction/interior-vertex ambiguity, so the
   strict audit keeps reporting it (fail closed). The caller that authored the
   point owns its retirement: record `via_vertex` before splitting, then
   `remove_vertex` it on its own (disposable) model once
   `edges_using_vertex` and `control_edges_using_vertex` are empty.
   Kernel-owned via points are retired by the existing
   `_retire_unreferenced_owned_control` path.

## Owner question (open)

Should `split_edge` offer an opt-in (e.g. `retire_released_controls=True`)
that removes the replaced arc's original via point when it is unused, untagged,
ungrouped and unattached? Default stays "retain"; nothing is implemented.

## Acceptance criteria

- `tests/test_arc_control_ownership.py`: split arcs and directly authored arcs
  give identical roles and strict-audit results in both orientations, with and
  without a save/reload round trip, once the caller retired its own old via.
- Control that is also an endpoint, construction mark on an endpoint, and a
  genuinely unshared vertex still error / stay `MIXED`/`TOPOLOGICAL`.
- Ordinary results bit-identical: an instrumented full-suite run records every
  `vertex_role` call; the only changed results are construction+control calls
  without a topological use.
