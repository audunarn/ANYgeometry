# ANYgeometry documentation index

Index written 2026-12-17 against main `f239304`; checked evaluation added and the known limits
updated on 2026-12-22 against `75317b3`. No document was moved or deleted; this page only
sorts them. Start with the repository [README](../README.md), the [changelog](../CHANGELOG.md) and
[MIGRATION.md](../MIGRATION.md).

## Living documents

Meant to be kept in line with main. On 2026-12-17 their version, Python, schema and workflow statements
were checked against the source; behaviour descriptions were checked only where they concern R4. Evidence
sections that name a release or a date keep that scope.

| Document | Subject |
| --- | --- |
| [ARC_CONTROL_OWNERSHIP.md](ARC_CONTROL_OWNERSHIP.md) | Arc control ownership after split_edge |
| [ATTACHMENT_STATION_REFUSAL.md](ATTACHMENT_STATION_REFUSAL.md) | Route-written face stations outside the chart |
| [AUTOMATION_PROTOCOL.md](AUTOMATION_PROTOCOL.md) | Automation protocol 1 |
| [BEZIER_QUADRIC_INTERSECTIONS.md](BEZIER_QUADRIC_INTERSECTIONS.md) | Bezier walls against quadrics |
| [CHECKED_EVALUATION.md](CHECKED_EVALUATION.md) | `evaluate_checked`: points checked against both supports; limits of `evaluate()` |
| [COMPATIBILITY.md](COMPATIBILITY.md) | Current release, main status, platform coverage |
| [COORDINATES.md](COORDINATES.md) | Model-local and world coordinates |
| [DISPLAY_CAPS.md](DISPLAY_CAPS.md) | Box-volume display caps |
| [DISPLAY_TESSELLATION.md](DISPLAY_TESSELLATION.md) | Display tessellation |
| [EXTRUDED_SURFACES.md](EXTRUDED_SURFACES.md) | Extruded polycurve faces and elliptic cylinders |
| [LICENSE.md](LICENSE.md) | Documentation license |
| [NATIVE_CORE.md](NATIVE_CORE.md) | Optional compiled core and backend selection |
| [PARTIAL_LOOP_CERTIFICATION.md](PARTIAL_LOOP_CERTIFICATION.md) | Partial material loops (R4) |
| [PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md](PARTIAL_LOOP_FOLD_CONTINUITY_DESIGN.md) | Partial loops: fold continuity, reversed curves (R4) |
| [PLATE_FIELDS.md](PLATE_FIELDS.md) | Fields of plates between the lines where plates and members meet them |
| [JOINED_PLATES.md](JOINED_PLATES.md) | Flat plates with thickness joined into one solid body in a box |
| [QUADRATIC_MATERIAL_CONTRACT_DESIGN.md](QUADRATIC_MATERIAL_CONTRACT_DESIGN.md) | Quadratic (T6/Q8) material source cells |
| [QUADRATIC_STATION_DESIGN.md](QUADRATIC_STATION_DESIGN.md) | Quadratic cells: rational stations |
| [QUADRIC_INTERSECTIONS.md](QUADRIC_INTERSECTIONS.md) | Cone supports and quadric intersection branches |
| [R4_DEFAULT_BEHAVIOUR.md](R4_DEFAULT_BEHAVIOUR.md) | R4 default answers, ordinary joints with every opt-in off, known limits and typed refusals |
| [SECTOR_ENDPOINT_INCIDENCE.md](SECTOR_ENDPOINT_INCIDENCE.md) | Sector endpoint incidence (R4, opt-in) |
| [general_intersections.md](general_intersections.md) | General intersection contract (evidence for 0.4.5) |
| [loft.md](loft.md) | Ruled loft construction |
| [solid_regions.md](solid_regions.md) | Native closed solid regions |
| [test-structure.md](test-structure.md) | Test profiles (unit, integration, qualification, full) and evidence |
| [testing.md](testing.md) | Local checks, development CI and full qualification |

## Feature contracts and designs

Each describes one feature or owner contract as of its last change. They were not all re-checked
against main on 2026-12-17; where one disagrees with the code or a living document, the code and the
living document win.

| Document | Title |
| --- | --- |
| [AUTHORED_CHILD_COVERAGE.md](AUTHORED_CHILD_COVERAGE.md) | Literal prepared-child coverage in original coordinates |
| [AUTHORED_CONSTRAINT_SCOPE.md](AUTHORED_CONSTRAINT_SCOPE.md) | Authored-root constraint and reference inventory |
| [AUTHORED_INTERNAL_STATIONS.md](AUTHORED_INTERNAL_STATIONS.md) | Authenticated straight planar internal stations |
| [AUTHORED_MATERIAL_STATIONS.md](AUTHORED_MATERIAL_STATIONS.md) | Current material trace stations in original Plane UV |
| [AUTHORED_PARTITION_COVERAGE.md](AUTHORED_PARTITION_COVERAGE.md) | Complete straight planar authored partitions |
| [AUTHORED_SURFACE_EVALUATION.md](AUTHORED_SURFACE_EVALUATION.md) | Original support evaluation and curve stations |
| [CANONICAL_SOURCE_REFERENCE.md](CANONICAL_SOURCE_REFERENCE.md) | The source-cell and prepared-boundary pipeline resolves one canonical owner |
| [CHART_DEFINITION_FINGERPRINT.md](CHART_DEFINITION_FINGERPRINT.md) | Pinning a chart definition across callbacks |
| [CI_POSITIVE_HOST_SCOPE.md](CI_POSITIVE_HOST_SCOPE.md) | Required planner positives use fresh host interpreters |
| [CYLINDER_ANGULAR_LIFTS.md](CYLINDER_ANGULAR_LIFTS.md) | Cylinder Angular Lifts (experimental singleton and batch producer) |
| [CYLINDER_BOUNDARY_CORRESPONDENCE.md](CYLINDER_BOUNDARY_CORRESPONDENCE.md) | Cylinder projected-boundary correspondence |
| [CYLINDER_PATCH_CONTRACT.md](CYLINDER_PATCH_CONTRACT.md) | Standalone Cylinder patch contract |
| [EXACT_SOURCE_CELL_COVERAGE.md](EXACT_SOURCE_CELL_COVERAGE.md) | Exact material containment of XYZ cells |
| [FUTURE_MESHER_KERNEL_CONTRACT.md](FUTURE_MESHER_KERNEL_CONTRACT.md) | Future mesher-kernel contract |
| [INTERSECTION_AND_OVERLAP_POLICY.md](INTERSECTION_AND_OVERLAP_POLICY.md) | Intersection and overlap policy |
| [LOCAL_AFFINE_KNOT_PARTITION.md](LOCAL_AFFINE_KNOT_PARTITION.md) | The local exact curve-geometry service partitions an already admitted affine CurveOnSurface pcurve at exact preimages of the support knot lines. It does not add a curve family, sampled fit, inverse root search or floating parameter snap. |
| [MATERIAL_SURFACE_REGIONS.md](MATERIAL_SURFACE_REGIONS.md) | Exact material regions for discretization |
| [MIXED_PLATE_BEAM_TOPOLOGY.md](MIXED_PLATE_BEAM_TOPOLOGY.md) | Mixed plate-beam topology |
| [NATIVE_ARC_STATION_INCIDENCE.md](NATIVE_ARC_STATION_INCIDENCE.md) | Prepared native Arc station incidence |
| [NATIVE_ATTACHMENT_REFERENCE_SCOPE.md](NATIVE_ATTACHMENT_REFERENCE_SCOPE.md) | Original attachment and Junction relation maps |
| [NATIVE_CURVED_PLANAR_MATERIAL.md](NATIVE_CURVED_PLANAR_MATERIAL.md) | Curved planar document material |
| [NATIVE_MATERIAL_REFERENCE_SCOPE.md](NATIVE_MATERIAL_REFERENCE_SCOPE.md) | Prepared native material and geometry references |
| [PARALLEL_COMPONENT_HANDOFF.md](PARALLEL_COMPONENT_HANDOFF.md) | Geometry component handoff |
| [PERFORMANCE_ARCHITECTURE.md](PERFORMANCE_ARCHITECTURE.md) | Performance architecture |
| [PLANAR_NETWORK_BOUNDS.md](PLANAR_NETWORK_BOUNDS.md) | Planar member/Sheet receipt conservative bounds index |
| [PLANNER_PRIVATE_IPC.md](PLANNER_PRIVATE_IPC.md) | Private planner IPC on Windows |
| [POLYNOMIAL_EXTRUSION_SUPPORT.md](POLYNOMIAL_EXTRUSION_SUPPORT.md) | Stored polynomial extrusion support correspondence |
| [PREPARATION_EPOCH.md](PREPARATION_EPOCH.md) | Explicit preparation epochs |
| [PREPARED_MEMBER_SHEET_COMPONENT.md](PREPARED_MEMBER_SHEET_COMPONENT.md) | Bounded member-bearing prepared component |
| [PREPARED_MEMBER_SHEET_NETWORK.md](PREPARED_MEMBER_SHEET_NETWORK.md) | Prepared boundary-member Sheet networks |
| [PREPARED_MIXED_SHEET_NETWORK.md](PREPARED_MIXED_SHEET_NETWORK.md) | Prepared mixed Sheet network receipt |
| [PREPARED_MODEL_SCOPE.md](PREPARED_MODEL_SCOPE.md) | Complete persisted owner-input scope |
| [PREPARED_PLANAR_MEMBER_SHEET_NETWORK.md](PREPARED_PLANAR_MEMBER_SHEET_NETWORK.md) | Prepared planar Member/Sheet network |
| [PREPARED_SHEET_DECLARATION.md](PREPARED_SHEET_DECLARATION.md) | `declare_prepared_sheet`: a sheet on a prepared clone that keeps source lineage |
| [PREPARED_SHEET_JOINT_COMPONENT.md](PREPARED_SHEET_JOINT_COMPONENT.md) | Prepared Sheet joint component |
| [PREPARED_VERTEX_PREIMAGES.md](PREPARED_VERTEX_PREIMAGES.md) | Prepared vertex identity ancestry |
| [REFERENCE_AND_IDENTITY_MODEL.md](REFERENCE_AND_IDENTITY_MODEL.md) | Reference and identity model |
| [SHARED_AUTHORED_BOUNDARY_CORRESPONDENCE.md](SHARED_AUTHORED_BOUNDARY_CORRESPONDENCE.md) | Shared authored boundary correspondence |
| [SUBMODEL_VOLUME_CUT_CONTRACT.md](SUBMODEL_VOLUME_CUT_CONTRACT.md) | Submodel volume cut contract (C0, proposed) |
| [SWEEP_LOCAL_BOUNDARY_TRANSPORT.md](SWEEP_LOCAL_BOUNDARY_TRANSPORT.md) | Local boundary allocation queries use a freshly derived source sweep chart for |
| [TRANSACTIONS_AND_CHANGESETS.md](TRANSACTIONS_AND_CHANGESETS.md) | Transactions and ChangeSets |
| [TRANSLATIONAL_PROFILE_INTERFACES.md](TRANSLATIONAL_PROFILE_INTERFACES.md) | `query_translational_profile_interfaces(model, face_ids, expected_revision=..., cancellation_check=...)` returns a fresh immutable description for a complete selection of canonical raw topology-Coons rational translations. Invalid/stale selections and cancellation/source mutation raise owner errors; unsupported geometry/pairs return None. A returned description binds source model ID, revision and full checksum. It is not a persisted preparation stamp or reusable admission authority. |
| [TRIM_DOMAIN_CONTRACT.md](TRIM_DOMAIN_CONTRACT.md) | Bounded trimmed-domain owner query |
| [coplanar-edge-joined.md](coplanar-edge-joined.md) | Cancellation boundary (owner decision 25, 2026-11-21, after Codex z6) |
| [plane-prepass-soundness.md](plane-prepass-soundness.md) | Plane x NURBS exact pre-pass: soundness argument (proposal 10, narrow slice) |
| [solid_volume_contract.md](solid_volume_contract.md) | Solid volume handoff v1 |

## Historical records

Task records, checkpoints, evidence, release handoffs and blocked-slice notes. They describe the state
at the time they were written and are not updated; versions and statuses in them are not current.

| Document | Title |
| --- | --- |
| [AUTHORED_CURVE_FOLD_EVIDENCE.md](AUTHORED_CURVE_FOLD_EVIDENCE.md) | Double-fold station fixture |
| [CH3E_DELIVERY.md](CH3E_DELIVERY.md) | CH3e public delivery and installed pilot |
| [CI-R10-MATH-REPAIRS.md](CI-R10-MATH-REPAIRS.md) | R10 correctness and regression repairs |
| [COMMON_MAIN_BASE.md](COMMON_MAIN_BASE.md) | Common geometry main base — 2026-10-06 |
| [CYLINDER_ATLAS_CONTRACT.md](CYLINDER_ATLAS_CONTRACT.md) | Cylinder sector occurrence atlas (candidate owner contract) |
| [KERNEL_UPDATE_OVERVIEW.md](KERNEL_UPDATE_OVERVIEW.md) | ANYgeometry strict-kernel update and gap-closure overview |
| [LARGE_CONNECTED_MODELS.md](LARGE_CONNECTED_MODELS.md) | Large connected model development checks |
| [MAINTENANCE_20260922.md](MAINTENANCE_20260922.md) | Maintenance implementation completion — 2026-09-22 |
| [OVERLAP_SAFETY_043.md](OVERLAP_SAFETY_043.md) | ANYgeometry 0.4.3 overlap safety |
| [OWNER_HANDOFFS.md](OWNER_HANDOFFS.md) | Maintenance owner handoffs |
| [PARALLEL_PREPARATION_EVIDENCE.md](PARALLEL_PREPARATION_EVIDENCE.md) | Parallel handoff development evidence |
| [PP1-TASK.md](PP1-TASK.md) | PP1: conservative purity prerequisites |
| [PP1b-CONTRACT.md](PP1b-CONTRACT.md) | PP1b engineering admission contract (second release) |
| [PP1c-TASK.md](PP1c-TASK.md) | PP1c, third release |
| [PP1d-TASK.md](PP1d-TASK.md) | PP1d fourth release |
| [PP1e-TASK.md](PP1e-TASK.md) | PP1e fifth release: bounded store classification |
| [PP1f-TASK.md](PP1f-TASK.md) | PP1f, sixth release |
| [PP1g-CONTRACT.md](PP1g-CONTRACT.md) | PP1g: RISK-ACCEPTED QUALIFICATION, not a purity proof |
| [PP1h-CONTRACT.md](PP1h-CONTRACT.md) | PP1h — risk-accepted qualification, not a purity proof |
| [PP1i-CONTRACT.md](PP1i-CONTRACT.md) | PP1i review fixes: plan and acceptance |
| [PP2-CONTRACT.md](PP2-CONTRACT.md) | PP2 owned planner skeleton (release history and current contract) |
| [PP5-BLOCKED.md](PP5-BLOCKED.md) | PP5 first release: blocked at real-model admission |
| [PP5B-BLOCKED.md](PP5B-BLOCKED.md) | PP5b / PP5 release 2: blocked on unrestricted outside-alias admission |
| [PP5C-CONTRACT.md](PP5C-CONTRACT.md) | PP5c bounded constructor-state qualification |
| [PP5C-PART1-EVIDENCE.md](PP5C-PART1-EVIDENCE.md) | PP5c Part 1 verification handoff |
| [PP5C-PART2-HANDOFF.md](PP5C-PART2-HANDOFF.md) | PP5c Part 2 blocked handoff |
| [PP5D-WORK.md](PP5D-WORK.md) | PP5d sole-worker completion record |
| [WORKFLOW_2_PROJECT.md](WORKFLOW_2_PROJECT.md) | Workflow 2 project record |
| [general_intersections_owner_handoffs.md](general_intersections_owner_handoffs.md) | General-intersection consumer handoffs |
| [general_intersections_release_handoff.md](general_intersections_release_handoff.md) | General intersections: release and consumer handoff |
| [geometry_full_gate_checkpoint.md](geometry_full_gate_checkpoint.md) | Workflow 2 full geometry gate checkpoint — 2026-10-28 |
| [geometry_implementation_checkpoint.md](geometry_implementation_checkpoint.md) | Workflow 2 geometry implementation checkpoint |

## Folders

- [agent_plans/](agent_plans/): programme plans and design notes (generality, certified hydrostatics); historical planning records.
- [release/](release/): immutable release ledgers for 0.4.1-0.4.5.
- [verification/](verification/): the 2026-09-22 maintenance evidence.
- [historical-planning-tests/](historical-planning-tests/): archived planning-test records.
- [nurbs-extension/](nurbs-extension/): NURBS restart task records (historical).
- [coplanar-edge-joined-probes/](coplanar-edge-joined-probes/): probe scripts for [coplanar-edge-joined.md](coplanar-edge-joined.md).
