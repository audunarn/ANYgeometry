# R4: default behaviour on main

Status: living document, written 2026-12-17 against `main` `f239304`. **Whether the
default refusals below stay is an open owner decision.** This is the one place the
other documents point to; change this file when the decision is made.

## What R4 is

R4 (pull requests 70-77, merged 2026-12-15 and 2026-12-16) adds certified decisions for
cylinder and cone faces: trim membership, angular patches, stored ruling joins and
source-station identity. The full R4 routes are opt-in context managers, off by
default:

- `anygeometry.r4_trim_membership.experimental_trim_membership()`
- `anygeometry.r4_angular_patch.experimental_angular_patch()`
- `anygeometry.r4_stored_ruling_join.experimental_stored_ruling_join()`
- `anygeometry.r3_source_stations.experimental_source_station_identity()`
- `anygeometry.r4_legacy_plane_cylinder.experimental_sector_endpoint_incidence()` (PR 71)

These names are not exported from the `anygeometry` package root.

## Default answers that changed

R4 is not switched on as a whole, but some default answers changed with it (owner
decisions 111 and 112):

- Projection and `face_contains_uv` on cylinder and cone faces use the certified
  route by default (decision 112). Points within the tolerance band near a
  boundary can get a different answer than before R4.
- Some inputs that earlier code answered, or failed on later, are now refused when
  the intersections are planned (next sections).

A per-case list of changed answers was made before the final R4 fixes and has not
been re-checked against main, so it is not repeated here.

Default cone and cylinder projection is about 6-8 times slower than before R4
(about 0.65-0.71 ms per call against about 0.1 ms), after PR 75 made it 4.7-7 times
faster than at the PR 70 merge (owner decision 131: merge and document the slowdown).

## New typed refusals

All are subclasses of `GeometryError`, so code that catches `GeometryError` still
catches them.

| Class | Module |
| --- | --- |
| `TrimMembershipRefusal` | `anygeometry.r4_trim_membership` |
| `PartialCapIncidenceRefusal` (a `TrimMembershipRefusal`) | `anygeometry.r4_cylinder_ordering` |
| `AngularPatchRefusal` | `anygeometry.r4_angular_patch` |
| `R4SupportRefusal` | `anygeometry.r4_support_events` |
| `RoundCylinderRefusal` (an `R4SupportRefusal`) | `anygeometry.r4_round_cylinder` |
| `LegacyPlaneCylinderRefusal`, `ParallelCylinderCertificateRefusal`, `NonparallelCylinderCertificateRefusal` (each a `RoundCylinderRefusal`) | `anygeometry.r4_legacy_plane_cylinder`, `r4_legacy_parallel_cylinders`, `r4_legacy_nonparallel_cylinders` |

A cylinder or cone outside the R4 supported input range is refused with
`TrimMembershipRefusal`, predicate `input_range`, and a reason code
(`r4_trim_membership.py`):

| Code | Requirement |
| --- | --- |
| `B1` | binary64 storage (Python `float` / NumPy `float64` values and native float64 arrays of shape (3,)) |
| `B2` | finite values; every nonzero length or coordinate, and the tolerance, in [2^-64, 2^64] |
| `B3` | model extent at most 2^52 tolerances |
| `B4` | radius (a cone's larger end radius) and height at least 8 tolerances |
| `B5` | start angle at most 64 in magnitude |
| `B6` | sweep greater than 0 and at most one turn |

PR 73 adds the refusal reasons `angular_loop_closure` and `angular_loop_source` for
partial material loops. PR 77 refuses a non-finite tolerance and any input type
outside the allowlist on the reversed-curve checks (Python `float`/`int`, NumPy
`float64`, tuples and lists of those).

## Ordinary joints that main refuses

An audit on 2026-12-17 (owner's working files, not in this repository) ran 99
small joint models (pipes, plates and cones at 4, 8 and 12 segments) through
intersection planning on a pre-R4 source tree and on `f239304`. Results: 53 answer on both (identical results),
40 answered before R4 and are refused on main, 6 were refused before and still are
(with different reasons), and none was refused before and answers now. The 40:

| Joint | Cases | Refusal on main |
| --- | --- | --- |
| pipe/pipe T at 90 degrees, branch radius 0.3, 0.5, 0.8, 1.0 | 12 | `TrimMembershipRefusal`, `input_range: B2` |
| pipe/pipe eccentric | 3 | `TrimMembershipRefusal`, `input_range: B2` |
| pipe/pipe T at 60, 45, 30 degrees, branch radius 1.0 | 9 | `GeometryError`: nonparallel cylinder certificate refused, `isolated_correspondence` |
| pipe/pipe T at 60, 45, 30 degrees, branch radius 0.5 (12 segments) | 3 | `GeometryError`: nonparallel cylinder certificate refused, `cut_not_inside_a_piece` |
| plate/pipe axial | 7 | `GeometryError`: plane/cylinder support certificate refused, `ruling_count` |
| two parallel pipes touching | 3 | `GeometryError`: parallel cylinder support certificate refused, `record_count` |
| pipe/cone T | 3 | `GeometryError`: R4 trim membership, `outgoing_order` (tangent or signed curvature tie not separable) |

The cause of each refusal is not established in this document. Until the owner
decides, consumers should expect these joints to refuse with a typed error rather
than return a result. Ordinary inputs on planar, Bezier-wall and other non-quadric
faces were not part of this audit.
