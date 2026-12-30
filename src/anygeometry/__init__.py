"""Lightweight structural-surface geometry shared by the ANY ecosystem."""

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from .backend import backend_info
from .plane_split import PlaneSplitPlan, PlaneSplitApplication, plan_plane_split, apply_plane_split
from .prepared_material_curvilinear import (
    BoundaryChordOccurrence, MaterialBoundaryChord, PreparedMaterialBoundaryChords,
    CurvilinearMaterialCell, PreparedMaterialCurvilinearCells,
    query_prepared_material_boundary_chords, validate_prepared_material_boundary_chords_binding,
    validate_prepared_material_curvilinear_cells,
    validate_prepared_material_curvilinear_cells_binding,
    PreparedMaterialBoundarySampling, query_prepared_material_boundary_sampling,
    validate_prepared_material_boundary_sampling_binding,
)
from .curves import Arc, ArcFrame, CurveShape, DegenerateArcError, Spline, Straight, LineRange
from .exact_curves import EllipticArc, CylinderIntersectionCurve
from .quadric_curves import QuadricIntersectionCurve
from .branch_curves import BezierQuadricCurve
from .batch_intersections import (
    IntersectionBatchPolicy, IntersectionPlan, IntersectionApplication,
    plan_intersections, apply_intersections, has_current_intersection_preparation, clone_prepared_geometry,
    set_prepared_face_corners,
)
from .intersection_reuse import IntersectionReuse, IntersectionReuseRefused
from .source_tensor_chart import source_tensor_chart
from .trimmed_charts import (
    TrimmedSurfaceChart, TrimmedSurfaceCharts, query_trimmed_surface_charts,
    validate_trimmed_surface_charts_binding, evaluate_trimmed_surface_chart,
)
from .joint_edges import JointEdge, query_joint_edge
from .material_regions import (
    MaterialSurfaceRegion, MaterialSurfaceRegions, query_material_surface_regions,
    validate_material_surface_regions_binding, evaluate_material_surface_region,
)
from .cylinder_charts import (
    CylinderAtlasStatus, CylinderAtlasErrorCode, CylinderAtlasError,
    CylinderAtlasPolicy, CylinderAtlasCertificate, CylinderSectorChart,
    CylinderOccurrence, CylinderInterface, CylinderBoundaryCycle,
    CylinderAtlasResult, CylinderOccurrenceRequest, CylinderOccurrenceSample,
    CylinderOccurrenceEvaluation, query_cylinder_atlas,
    validate_cylinder_atlas_binding, evaluate_cylinder_occurrences,
)
from .closure import ModelClosure, extract_model_closure
from .closure import model_closure_to_dict, model_closure_from_dict
from .cancellation import CancellationSignal, is_cancellation_signal
from .trimmed_charts import (
    TrimmedSurfaceChartQueryResult, TrimmedSurfaceChartQueryResults,
    query_trimmed_surface_charts_by_face,
)
from .entities import Edge, EntityKind, EntityRef, Face, OrientedEdge, Vertex, VertexRole
from .errors import GeometryError, GeometryTopologyError, SourceCellRefinementRequired, SourceCellApproximationInconclusive
from .attachment_stations import AttachmentStationMismatch
from .features import (
    FeatureExecution,
    FeatureExecutor,
    FeatureHistory,
    FeatureInputRef,
    FeatureOutputRef,
    FeatureRecord,
    FeatureRegistry,
    FeatureResult,
    FeatureStatus,
    FeatureTopologyRole,
    RegenerationReport,
    builtin_feature_registry,
    feature_entity_owners,
)
from .intersections import (
    ExpectedImprintChange,
    FaceIntersection,
    ImprintApplication,
    ImprintOperation,
    ImprintPlan,
    apply_imprint,
    clip_line_to_face,
    intersect_faces,
    intersect_surfaces,
    line_cylinder,
    line_line,
    line_plane,
    numerical_surface_intersection,
    plane_cylinder,
    plane_plane,
    plan_imprint,
    query_intersection,
)
from .model import GeometryModel
from .identity import EntityHandle, Resolution, ResolutionStatus
from .transactions import AABBChange, ChangeSet, TopologyTransaction
from .tolerance import DEFAULT_TOLERANCE_POLICY, TolerancePolicy, feature_extent
from .transforms import AffineTransform
from .predicates import (
    CertifiedCurveTrace,
    DEFAULT_INTERSECTION_QUALIFICATION_POLICY,
    IntersectionCertificate,
    IntersectionComponent,
    IntersectionDimension,
    IntersectionKind,
    IntersectionQualificationPolicy,
    IntersectionQuality,
    IntersectionResult,
    ParameterLoop,
    ParameterRange as IntersectionParameterRange,
    ParameterRegion,
    qualified_line_line,
    qualified_line_cylinder,
    qualified_line_plane,
    qualified_plane_plane,
    qualified_segment_segment,
)
from .policies import MutationPolicy
from .spatial import (
    AABB,
    AABBTree,
    IndexDiagnostics,
    IndexUpdate,
    IndexUpdateKind,
    NearestQueryResult,
)
from .audit import (
    AuditEvidenceQuality,
    AuditEntity,
    AuditCode,
    AuditIssue,
    AuditMetrics,
    AuditPolicy,
    AuditReport,
    AuditScope,
    AuditSeverity,
    AuditWitness,
    BroadPhaseDiagnostics,
)
from .strict_audit import audit_changed_region, strict_audit
from .structural import (
    Attachment,
    AttachmentEvidence,
    AttachmentKind,
    AttachmentTargetKind,
    BoundaryPolicy,
    Coedge,
    ConnectivityPolicy,
    ConnectionIntent,
    FaceUse,
    FrozenMetadata,
    Junction,
    JunctionKind,
    JunctionMemberUse,
    Member,
    MemberEdgeUse,
    NonManifoldPolicy,
    Orientation,
    ParameterRange,
    Part,
    Sheet,
    SheetTopologyPolicy,
)
from .operations import (
    closest_point,
    fragment_face,
    project,
    punch_hole,
    split_face,
    split_face_at,
    split_face_between,
    strip_face,
    surface_point,
    transform,
    trim_face,
)
from .serialization import from_dict, read_geometry, to_dict, write_geometry
from .extrusions import BezierDirectrix, EllipseDirectrix
from .surfaces import (
    CoonsSurface,
    Cone,
    Cylinder,
    ExtrudedSurface,
    Plane,
    RuledSurface,
    Surface,
    SurfaceProtocol,
    closest_uv,
    surface_normal,
)

__all__ = [
    "ClosedSolidRegion", "SolidRegionSnapshot",
    "backend_info",
    "model_to_world_points",
    "world_to_model_points",
    "model_to_world_vectors",
    "world_to_model_vectors",
    "CylinderPatchStatus", "CylinderPatchErrorCode", "CylinderPatchError",
    "CylinderPatchPolicy", "CylinderPatchCertificate", "CylinderPatchOccurrence",
    "CylinderPatchLoop", "CylinderPatchResult", "CylinderPatchOccurrenceRequest",
    "CylinderPatchSample", "CylinderPatchEvaluation", "query_cylinder_patch",
    "validate_cylinder_patch_binding", "evaluate_cylinder_patch_occurrences",
    "CylinderAtlasStatus", "CylinderAtlasErrorCode", "CylinderAtlasError",
    "CylinderAtlasPolicy", "CylinderAtlasCertificate", "CylinderSectorChart",
    "CylinderOccurrence", "CylinderInterface", "CylinderBoundaryCycle",
    "CylinderAtlasResult", "CylinderOccurrenceRequest", "CylinderOccurrenceSample",
    "CylinderOccurrenceEvaluation", "query_cylinder_atlas",
    "validate_cylinder_atlas_binding", "evaluate_cylinder_occurrences",
    "TrimBoundaryContact", "TrimDomainError", "TrimDomainErrorCode",
    "TrimDomainResult", "TrimInteriorRelation", "query_trim_domain_relation",
    "validate_trim_domain_binding",
    "AABB",
    "AABBChange",
    "AABBTree",
    "AffineTransform",
    "Arc",
    "EllipticArc",
    "IntersectionBatchPolicy",
    "IntersectionReuse",
    "IntersectionReuseRefused",
    "IntersectionSurvey",
    "RefusedIntersection",
    "share_intersection_steps",
    "survey_intersections",
    "IntersectionPlan",
    "IntersectionApplication",
    "plan_intersections",
    "apply_intersections",
    "has_current_intersection_preparation",
    "PreparedFacePreimages",
    "PreparedModelScope",
    "PreparedVertexPreimages",
    "query_prepared_vertex_preimages",
    "validate_prepared_vertex_preimages_binding",
    "PreparedSheetJointComponent",
    "PreparedMemberSheetJointComponent",
    "query_prepared_member_sheet_joint_component",
    "validate_prepared_member_sheet_joint_component_binding",
    "PreparedMemberSheetJointNetwork",
    "query_prepared_member_sheet_joint_network",
    "PreparedPlanarMemberSheetNetwork",
    "query_prepared_planar_member_sheet_network",
    "validate_prepared_planar_member_sheet_network_binding",
    "validate_prepared_member_sheet_joint_network_binding",
    "PreparedMixedSheetJointNetwork",
    "query_prepared_mixed_sheet_joint_network",
    "validate_prepared_mixed_sheet_joint_network_binding",
    "require_prepared_mixed_sheet_authored_material_coverage",
    "require_prepared_mixed_sheet_reference_parameter_mapping",
    "query_prepared_sheet_joint_component",
    "validate_prepared_sheet_joint_component_binding",
    "validate_prepared_sheet_joint_component_selection",
    "validate_prepared_authored_face_child_triangles",
    "validate_prepared_authored_face_partition",
    "query_prepared_model_scope",
    "validate_prepared_model_scope_binding",
    "PreparedAuthoredConstraintScope",
    "query_prepared_authored_constraint_scope",
    "validate_prepared_authored_constraint_scope_binding",
    "AuthoredFaceDefinition",
    "query_prepared_face_preimages",
    "query_prepared_authored_face_definition",
    "validate_prepared_face_preimages_binding",
    "PolynomialEdgeDefinition",
    "PolynomialEdgeAncestor",
    "EdgeSubcurvePreimage",
    "PreparedEdgeSubcurvePreimages",
    "query_prepared_edge_subcurve_preimages",
    "validate_prepared_edge_subcurve_preimages_binding",
    "NativeArcParameterMapError",
    "NativeArcParameterMapPolicy",
    "NativeArcFrame",
    "NativeArcParameterMap",
    "PreparedNativeArcParameterMaps",
    "query_prepared_native_arc_parameter_maps",
    "validate_prepared_native_arc_parameter_maps_binding",
    "NativeArcStationIncidenceError",
    "NativeArcStationIncidencePolicy",
    "NativeArcStation",
    "NativeArcStationIncidence",
    "PreparedNativeArcStationIncidence",
    "query_prepared_native_arc_station_incidence",
    "validate_prepared_native_arc_station_incidence_binding",
    "NativeMaterialScopeRow",
    "PreparedNativeMaterialReferenceScope",
    "query_prepared_native_material_reference_scope",
    "validate_prepared_native_material_reference_scope_binding",
    "clone_prepared_geometry",
    "declare_prepared_sheet",
    "set_prepared_face_corners",
    "TrimmedSurfaceChart",
    "TrimmedSurfaceCharts",
    "query_trimmed_surface_charts",
    "source_tensor_chart",
    "validate_trimmed_surface_charts_binding",
    "evaluate_trimmed_surface_chart",
    "MaterialSurfaceRegion",
    "MaterialSurfaceRegions",
    "query_material_surface_regions",
    "validate_material_surface_regions_binding",
    "chart_definition_fingerprint",
    "validate_material_surface_region_triangles",
    "validate_material_surface_region_triangles_xyz",
    "AuthoredBoundaryCorrespondence",
    "query_prepared_authored_boundary_correspondence",
    "validate_prepared_authored_boundary_correspondence_binding",
    "validate_prepared_authored_face_triangles",
    "AuthoredBoundaryStations",
    "query_prepared_authored_boundary_stations",
    "validate_prepared_authored_boundary_station_coordinates",
    "evaluate_prepared_authored_face",
    "AuthoredCurveStations",
    "AuthoredInternalStations",
    "query_prepared_authored_internal_stations",
    "validate_prepared_authored_internal_station_coordinates",
    "AuthoredMaterialStations",
    "query_prepared_authored_material_stations",
    "validate_prepared_authored_material_station_coordinates",
    "query_prepared_authored_curve_stations",
    "validate_prepared_authored_curve_station_coordinates",
    "evaluate_material_surface_region",
    "JointEdge",
    "query_joint_edge",
    "CylinderIntersectionCurve",
    "QuadricIntersectionCurve",
    "BezierQuadricCurve",
    "ArcFrame",
    "Attachment",
    "AttachmentEvidence",
    "AttachmentKind",
    "AttachmentTargetKind",
    "AuditCode",
    "AuditEntity",
    "AuditEvidenceQuality",
    "AuditIssue",
    "AuditMetrics",
    "AuditPolicy",
    "AuditReport",
    "AuditScope",
    "AuditSeverity",
    "AuditWitness",
    "BoundaryPolicy",
    "BroadPhaseDiagnostics",
    "ChangeSet",
    "CertifiedCurveTrace",
    "Coedge",
    "ConnectivityPolicy",
    "ConnectionIntent",
    "CoonsSurface",
    "Cone",
    "CurveShape",
    "Cylinder",
    "DegenerateArcError",
    "DEFAULT_INTERSECTION_QUALIFICATION_POLICY",
    "Edge",
    "EntityKind",
    "EntityHandle",
    "EntityRef",
    "ExpectedImprintChange",
    "Face",
    "FaceIntersection",
    "FaceOverlap",
    "FaceUse",
    "FeatureExecution",
    "FeatureExecutor",
    "FeatureHistory",
    "FeatureInputRef",
    "FeatureOutputRef",
    "FeatureRecord",
    "FeatureRegistry",
    "FeatureResult",
    "FeatureStatus",
    "FeatureTopologyRole",
    "GeometryError",
    "SourceCellRefinementRequired",
    "SourceCellApproximationInconclusive",
    "GeometryModel",
    "GeometryTopologyError",
    "AttachmentStationMismatch",
    "FrozenMetadata",
    "IndexDiagnostics",
    "IndexUpdate",
    "IndexUpdateKind",
    "ImprintApplication",
    "ImprintOperation",
    "ImprintPlan",
    "IntersectionComponent",
    "IntersectionCertificate",
    "IntersectionDimension",
    "IntersectionKind",
    "IntersectionQualificationPolicy",
    "IntersectionParameterRange",
    "IntersectionQuality",
    "IntersectionResult",
    "ParameterLoop",
    "InsertResult",
    "Measurement",
    "Member",
    "MemberEdgeUse",
    "ModelClosure",
    "MutationPolicy",
    "NearestQueryResult",
    "NonManifoldPolicy",
    "Orientation",
    "OrientedEdge",
    "OverlapFragmentation",
    "OverlapFragmentationPlan",
    "OverlapOwnershipPolicy",
    "OverlapQualificationError",
    "plan_coplanar_fragmentation",
    "apply_coplanar_fragmentation",
    "Plane",
    "PatternResult",
    "ParameterRange",
    "ParameterRegion",
    "Part",
    "RegenerationReport",
    "Resolution",
    "ResolutionStatus",
    "RuledSurface",
    "ExtrudedSurface",
    "BezierDirectrix",
    "EllipseDirectrix",
    "SketchConstraint",
    "SketchEntity", "SketchWire", "SketchSolveResult", "upgrade_sketch",
    "solve_sketch_edit", "sample_sketch_entity", "sketch_entity_radius",
    "set_sketch_radius", "round_sketch_corner", "sketch_wire_edge_keys",
    "validate_sketch_cut", "apply_sketch_cut",
    "SketchDefinition",
    "SketchPlane",
    "Sheet",
    "SheetTopologyPolicy",
    "Spline",
    "Straight",
    "LineRange",
    "Surface",
    "SurfaceProtocol",
    "TolerancePolicy",
    "TopologyTransaction",
    "Vertex",
    "VertexRole",
    "apply_imprint",
    "audit_changed_region",
    "closest_point",
    "clip_line_to_face",
    "closest_uv",
    "copy_entities",
    "copy_rotated",
    "copy_translated",
    "circular_pattern",
    "edge_tangent_many",
    "evaluate_edge_many",
    "evaluate_face_many",
    "extract_model_closure",
    "model_closure_to_dict",
    "model_closure_from_dict",
    "IndependentComponent",
    "ComponentMergeReason",
    "ComponentRefusal",
    "ComponentPartition",
    "plan_independent_components",
    "validate_component_partition_binding",
    "TrimmedSurfaceChartQueryResult",
    "TrimmedSurfaceChartQueryResults",
    "query_trimmed_surface_charts_by_face",
    "face_derivatives_many",
    "closest_point_normals",
    "face_normal_many",
    "fragment_face",
    "fragment_coplanar_overlaps",
    "feature_entity_owners",
    "face_sketch_plane",
    "materialize_sketch_on_plane",
    "plane_sketch_plane",
    "from_dict",
    "find_coplanar_overlaps",
    "feature_extent",
    "intersect_faces",
    "intersect_surfaces",
    "insert_model",
    "line_cylinder",
    "line_line",
    "line_plane",
    "qualified_line_line",
    "qualified_line_cylinder",
    "qualified_line_plane",
    "qualified_plane_plane",
    "qualified_segment_segment",
    "linear_pattern",
    "measure",
    "materialize_sketch",
    "mirror_entities",
    "move_entities",
    "numerical_surface_intersection",
    "pattern_entities",
    "plane_cylinder",
    "plane_plane",
    "plan_imprint",
    "query_intersection",
    "project",
    "project_to_face_many",
    "punch_hole",
    "read_geometry",
    "rectangular_pattern",
    "reverse_edge",
    "reverse_face",
    "rotate_entities",
    "split_face",
    "split_face_at",
    "split_face_between",
    "strip_face",
    "strict_audit",
    "solve_sketch",
    "surface_normal",
    "surface_point",
    "to_dict",
    "transform",
    "translate_entities",
    "trim_face",
    "write_geometry",
    "builtin_feature_registry",
    "DEFAULT_TOLERANCE_POLICY",
    "Junction",
    "JunctionKind",
    "JunctionMemberUse",
]

from .solid_regions import ClosedSolidRegion, SolidRegionSnapshot
__version__ = "0.4.7"

from .prepared_material_source_transfer import (PreparedMaterialSourceTransfer,
    query_prepared_material_source_transfer, validate_prepared_material_source_transfer_binding)
__all__ += ["ReferenceLink", "SketchReference", "SketchReferenceError", "bind_references",
            "capture_reference_link", "capture_sketch_reference", "reference_links_from_parameters",
            "reference_links_to_parameters", "reference_source_signature",
            "resolve_reference_source", "surviving_reference_links"]
__all__ += ["PreparedMaterialSourceTransfer", "query_prepared_material_source_transfer",
            "validate_prepared_material_source_transfer_binding"]
__all__ += ["SourceStationTransportRow", "PreparedSourceStationTransport",
            "query_prepared_source_station_transport", "validate_prepared_source_station_transport_binding"]
from .same_support_material_relation import query_same_support_material_disjoint_interiors
__all__ += ["query_prepared_partition_disjoint_interiors"]
__all__ += ["query_same_support_material_disjoint_interiors"]
__all__ += ["PlaneSplitPlan", "PlaneSplitApplication", "plan_plane_split", "apply_plane_split"]
__all__ += ["SignedClip", "clip_triangle_positive", "clip_polygon_positive"]

__all__ += ["ApproximationSourceBinding", "TrimEnclosureScale", "query_approximation_source_binding",
    "validate_approximation_source_binding", "query_trim_enclosure_scale", "validate_trim_enclosure_scale_binding"]
from ._translational_pairs import query_translational_profile_interfaces
__all__ += ["query_translational_profile_interfaces"]

__all__ += ["MappingLimits", "PanelProjection", "PanelProjectionError", "PanelProjectionCancelled",
            "prepare_panel_projection", "validate_panel_geometry"]

# Planning code imports these two inside functions, and only modules of the table below load them otherwise.
from . import bezier_intersections as _bezier_intersections, cylinder_curve_events as _cylinder_curve_events

# Modules that planning intersections never needs are loaded on the first use of one of their names. They were loaded
# with the package, and the census that a planning process takes of the loaded modules
# (``_planning_purity.inventory``) counted them all. ``anygeometry.NAME``, ``from anygeometry import NAME`` and
# ``anygeometry.MODULE`` work as for the names above. Only a module that no planning process can reach may be listed: a
# worker refuses an import during a task. A tuple, not a dictionary: the planner refuses mutable module state.
# tests/test_package_first_use_20261230.py checks this, and says what to do with a new name.
_FIRST_USE = (
    ("approximation_scale", (
        "ApproximationSourceBinding", "TrimEnclosureScale", "query_approximation_source_binding",
        "validate_approximation_source_binding", "query_trim_enclosure_scale",
        "validate_trim_enclosure_scale_binding")),
    ("authored_boundary_correspondence", (
        "AuthoredBoundaryCorrespondence", "query_prepared_authored_boundary_correspondence",
        "validate_prepared_authored_boundary_correspondence_binding")),
    ("authored_boundary_stations", (
        "AuthoredBoundaryStations", "query_prepared_authored_boundary_stations",
        "validate_prepared_authored_boundary_station_coordinates")),
    ("authored_child_coverage", ("validate_prepared_authored_face_child_triangles",)),
    ("authored_constraint_scope", (
        "PreparedAuthoredConstraintScope", "query_prepared_authored_constraint_scope",
        "validate_prepared_authored_constraint_scope_binding")),
    ("authored_curve_stations", (
        "AuthoredCurveStations", "query_prepared_authored_curve_stations",
        "validate_prepared_authored_curve_station_coordinates")),
    ("authored_domain_coverage", ("validate_prepared_authored_face_triangles",)),
    ("authored_internal_stations", (
        "AuthoredInternalStations", "query_prepared_authored_internal_stations",
        "validate_prepared_authored_internal_station_coordinates")),
    ("authored_material_stations", (
        "AuthoredMaterialStations", "query_prepared_authored_material_stations",
        "validate_prepared_authored_material_station_coordinates")),
    ("authored_partition_coverage", ("validate_prepared_authored_face_partition",)),
    ("authored_surface_evaluation", ("evaluate_prepared_authored_face",)),
    ("chart_fingerprints", ("chart_definition_fingerprint",)),
    ("closest_normals", ("closest_point_normals",)),
    ("closure_source", ("qualify_model_closure_source",)),
    ("component_partition", (
        "IndependentComponent", "ComponentMergeReason", "ComponentRefusal", "ComponentPartition",
        "plan_independent_components", "validate_component_partition_binding")),
    ("coordinates", (
        "model_to_world_points", "world_to_model_points", "model_to_world_vectors",
        "world_to_model_vectors")),
    ("cylinder_open_component", (
        "CylinderOpenComponentErrorCode", "CylinderOpenComponentError",
        "CylinderOpenComponentResult", "CylinderOpenComponentEvaluation",
        "query_cylinder_open_component", "validate_cylinder_open_component_binding",
        "evaluate_cylinder_open_component_occurrences")),
    ("cylinder_patch", (
        "CylinderPatchStatus", "CylinderPatchErrorCode", "CylinderPatchError",
        "CylinderPatchPolicy", "CylinderPatchCertificate", "CylinderPatchOccurrence",
        "CylinderPatchLoop", "CylinderPatchResult", "CylinderPatchOccurrenceRequest",
        "CylinderPatchSample", "CylinderPatchEvaluation", "query_cylinder_patch",
        "validate_cylinder_patch_binding", "evaluate_cylinder_patch_occurrences")),
    ("edge_subcurve_preimages", (
        "PolynomialEdgeDefinition", "PolynomialEdgeAncestor", "EdgeSubcurvePreimage",
        "PreparedEdgeSubcurvePreimages", "query_prepared_edge_subcurve_preimages",
        "validate_prepared_edge_subcurve_preimages_binding")),
    ("editing", (
        "InsertResult", "Measurement", "PatternResult", "circular_pattern", "copy_entities",
        "copy_rotated", "copy_translated", "insert_model", "linear_pattern", "measure",
        "mirror_entities", "move_entities", "pattern_entities", "rectangular_pattern",
        "reverse_edge", "reverse_face", "rotate_entities", "translate_entities")),
    ("evaluation", (
        "edge_tangent_many", "evaluate_edge_many", "evaluate_face_many", "face_derivatives_many",
        "face_normal_many", "project_to_face_many")),
    ("face_measures", ()),
    ("floating_overlap", ()),
    ("intersection_shares", ("share_intersection_steps",)),
    ("intersection_survey", ("IntersectionSurvey", "RefusedIntersection", "survey_intersections")),
    ("material_cell_coverage", (
        "validate_material_surface_region_triangles",
        "validate_material_surface_region_triangles_xyz")),
    ("native_arc_parameter_maps", (
        "NativeArcParameterMapError", "NativeArcParameterMapPolicy", "NativeArcFrame",
        "NativeArcParameterMap", "PreparedNativeArcParameterMaps",
        "query_prepared_native_arc_parameter_maps",
        "validate_prepared_native_arc_parameter_maps_binding")),
    ("native_arc_station_incidence", (
        "NativeArcStationIncidenceError", "NativeArcStationIncidencePolicy", "NativeArcStation",
        "NativeArcStationIncidence", "PreparedNativeArcStationIncidence",
        "query_prepared_native_arc_station_incidence",
        "validate_prepared_native_arc_station_incidence_binding")),
    ("native_material_reference_scope", (
        "NativeMaterialScopeRow", "PreparedNativeMaterialReferenceScope",
        "query_prepared_native_material_reference_scope",
        "validate_prepared_native_material_reference_scope_binding")),
    ("overlaps", (
        "FaceOverlap", "OverlapFragmentation", "OverlapFragmentationPlan", "OverlapOwnershipPolicy",
        "OverlapQualificationError", "plan_coplanar_fragmentation", "apply_coplanar_fragmentation",
        "find_coplanar_overlaps", "fragment_coplanar_overlaps")),
    ("panel_pressure_projection", (
        "MappingLimits", "PanelProjection", "PanelProjectionError", "PanelProjectionCancelled",
        "prepare_panel_projection", "validate_panel_geometry")),
    ("prepared_face_preimages", (
        "PreparedFacePreimages", "AuthoredFaceDefinition", "query_prepared_face_preimages",
        "query_prepared_authored_face_definition", "validate_prepared_face_preimages_binding")),
    ("prepared_member_sheet_component", (
        "PreparedMemberSheetJointComponent", "query_prepared_member_sheet_joint_component",
        "validate_prepared_member_sheet_joint_component_binding")),
    ("prepared_member_sheet_network", (
        "PreparedMemberSheetJointNetwork", "query_prepared_member_sheet_joint_network",
        "validate_prepared_member_sheet_joint_network_binding")),
    ("prepared_mixed_sheet_network", (
        "PreparedMixedSheetJointNetwork", "query_prepared_mixed_sheet_joint_network",
        "validate_prepared_mixed_sheet_joint_network_binding",
        "require_prepared_mixed_sheet_authored_material_coverage",
        "require_prepared_mixed_sheet_reference_parameter_mapping")),
    ("prepared_model_scope", (
        "PreparedModelScope", "query_prepared_model_scope", "validate_prepared_model_scope_binding")),
    ("prepared_partition_relation", ("query_prepared_partition_disjoint_interiors",)),
    ("prepared_planar_member_sheet_network", (
        "PreparedPlanarMemberSheetNetwork", "query_prepared_planar_member_sheet_network",
        "validate_prepared_planar_member_sheet_network_binding")),
    ("prepared_sheet_declaration", ("declare_prepared_sheet",)),
    ("prepared_sheet_joint_component", (
        "PreparedSheetJointComponent", "query_prepared_sheet_joint_component",
        "validate_prepared_sheet_joint_component_binding",
        "validate_prepared_sheet_joint_component_selection")),
    ("prepared_vertex_preimages", (
        "PreparedVertexPreimages", "query_prepared_vertex_preimages",
        "validate_prepared_vertex_preimages_binding")),
    ("sketch", (
        "SketchConstraint", "SketchDefinition", "SketchPlane", "face_sketch_plane",
        "materialize_sketch", "materialize_sketch_on_plane", "plane_sketch_plane", "solve_sketch")),
    ("sketch_cut", ("validate_sketch_cut", "apply_sketch_cut")),
    ("sketch_entities", (
        "SketchEntity", "SketchWire", "SketchSolveResult", "upgrade_sketch", "solve_sketch_edit",
        "sample_sketch_entity", "sketch_entity_radius", "set_sketch_radius", "round_sketch_corner",
        "sketch_wire_edge_keys")),
    ("sketch_references", (
        "ReferenceLink", "SketchReference", "SketchReferenceError", "bind_references",
        "capture_reference_link", "capture_sketch_reference", "reference_links_from_parameters",
        "reference_links_to_parameters", "reference_source_signature", "resolve_reference_source",
        "surviving_reference_links")),
    ("source_station_transport", (
        "SourceStationTransportRow", "PreparedSourceStationTransport",
        "query_prepared_source_station_transport",
        "validate_prepared_source_station_transport_binding")),
    ("trim_domains", (
        "TrimBoundaryContact", "TrimDomainError", "TrimDomainErrorCode", "TrimDomainResult",
        "TrimInteriorRelation", "query_trim_domain_relation", "validate_trim_domain_binding")),
    ("wave_surface_clipping", ("SignedClip", "clip_triangle_positive", "clip_polygon_positive")),
)

if TYPE_CHECKING:       # never run: the imports as type checkers, editors and program packers read them
    from .sketch_references import (
        ReferenceLink, SketchReference, SketchReferenceError, bind_references,
        capture_reference_link, capture_sketch_reference, reference_links_from_parameters,
        reference_links_to_parameters, reference_source_signature, resolve_reference_source,
        surviving_reference_links,
    )
    from .intersection_shares import share_intersection_steps
    from .intersection_survey import IntersectionSurvey, RefusedIntersection, survey_intersections
    from .prepared_face_preimages import (
        PreparedFacePreimages, AuthoredFaceDefinition, query_prepared_face_preimages,
        query_prepared_authored_face_definition,
        validate_prepared_face_preimages_binding,
    )
    from .prepared_model_scope import (
        PreparedModelScope, query_prepared_model_scope, validate_prepared_model_scope_binding,
    )
    from .authored_constraint_scope import (
        PreparedAuthoredConstraintScope, query_prepared_authored_constraint_scope,
        validate_prepared_authored_constraint_scope_binding,
    )
    from .prepared_vertex_preimages import (
        PreparedVertexPreimages, query_prepared_vertex_preimages,
        validate_prepared_vertex_preimages_binding,
    )
    from .prepared_sheet_joint_component import (
        PreparedSheetJointComponent, query_prepared_sheet_joint_component,
        validate_prepared_sheet_joint_component_binding,
        validate_prepared_sheet_joint_component_selection,
    )
    from .prepared_member_sheet_component import (
        PreparedMemberSheetJointComponent, query_prepared_member_sheet_joint_component,
        validate_prepared_member_sheet_joint_component_binding,
    )
    from .prepared_planar_member_sheet_network import (
        PreparedPlanarMemberSheetNetwork, query_prepared_planar_member_sheet_network,
        validate_prepared_planar_member_sheet_network_binding,
    )
    from .prepared_member_sheet_network import (
        PreparedMemberSheetJointNetwork, query_prepared_member_sheet_joint_network,
        validate_prepared_member_sheet_joint_network_binding,
    )
    from .prepared_mixed_sheet_network import (
        PreparedMixedSheetJointNetwork, query_prepared_mixed_sheet_joint_network,
        validate_prepared_mixed_sheet_joint_network_binding,
        require_prepared_mixed_sheet_authored_material_coverage,
        require_prepared_mixed_sheet_reference_parameter_mapping,
    )
    from .authored_child_coverage import validate_prepared_authored_face_child_triangles
    from .authored_partition_coverage import validate_prepared_authored_face_partition
    from .edge_subcurve_preimages import (
        PolynomialEdgeDefinition, PolynomialEdgeAncestor, EdgeSubcurvePreimage,
        PreparedEdgeSubcurvePreimages, query_prepared_edge_subcurve_preimages,
        validate_prepared_edge_subcurve_preimages_binding,
    )
    from .native_arc_parameter_maps import (
        NativeArcParameterMapError, NativeArcParameterMapPolicy, NativeArcFrame, NativeArcParameterMap,
        PreparedNativeArcParameterMaps, query_prepared_native_arc_parameter_maps,
        validate_prepared_native_arc_parameter_maps_binding,
    )
    from .native_arc_station_incidence import (
        NativeArcStationIncidenceError, NativeArcStationIncidencePolicy, NativeArcStation,
        NativeArcStationIncidence, PreparedNativeArcStationIncidence,
        query_prepared_native_arc_station_incidence,
        validate_prepared_native_arc_station_incidence_binding,
    )
    from .native_material_reference_scope import (
        NativeMaterialScopeRow, PreparedNativeMaterialReferenceScope,
        query_prepared_native_material_reference_scope,
        validate_prepared_native_material_reference_scope_binding,
    )
    from .chart_fingerprints import chart_definition_fingerprint
    from .material_cell_coverage import (
        validate_material_surface_region_triangles,
        validate_material_surface_region_triangles_xyz,
    )
    from .authored_boundary_correspondence import (
        AuthoredBoundaryCorrespondence, query_prepared_authored_boundary_correspondence,
        validate_prepared_authored_boundary_correspondence_binding,
    )
    from .authored_domain_coverage import validate_prepared_authored_face_triangles
    from .authored_boundary_stations import (
        AuthoredBoundaryStations, query_prepared_authored_boundary_stations,
        validate_prepared_authored_boundary_station_coordinates,
    )
    from .authored_surface_evaluation import evaluate_prepared_authored_face
    from .authored_curve_stations import (
        AuthoredCurveStations, query_prepared_authored_curve_stations,
        validate_prepared_authored_curve_station_coordinates,
    )
    from .authored_internal_stations import (
        AuthoredInternalStations, query_prepared_authored_internal_stations,
        validate_prepared_authored_internal_station_coordinates,
    )
    from .authored_material_stations import (
        AuthoredMaterialStations, query_prepared_authored_material_stations,
        validate_prepared_authored_material_station_coordinates,
    )
    from .coordinates import (
        model_to_world_points, world_to_model_points,
        model_to_world_vectors, world_to_model_vectors,
    )
    from .closure_source import qualify_model_closure_source
    from .prepared_sheet_declaration import declare_prepared_sheet
    from .component_partition import (
        IndependentComponent, ComponentMergeReason, ComponentRefusal, ComponentPartition,
        plan_independent_components, validate_component_partition_binding,
    )
    from .cylinder_patch import (
        CylinderPatchStatus, CylinderPatchErrorCode, CylinderPatchError,
        CylinderPatchPolicy, CylinderPatchCertificate, CylinderPatchOccurrence,
        CylinderPatchLoop, CylinderPatchResult, CylinderPatchOccurrenceRequest,
        CylinderPatchSample, CylinderPatchEvaluation, query_cylinder_patch,
        validate_cylinder_patch_binding, evaluate_cylinder_patch_occurrences,
    )
    from .cylinder_open_component import (
        CylinderOpenComponentErrorCode, CylinderOpenComponentError,
        CylinderOpenComponentResult, CylinderOpenComponentEvaluation,
        query_cylinder_open_component, validate_cylinder_open_component_binding,
        evaluate_cylinder_open_component_occurrences,
    )
    from .editing import (
        InsertResult,
        Measurement,
        PatternResult,
        circular_pattern,
        copy_entities,
        copy_rotated,
        copy_translated,
        insert_model,
        linear_pattern,
        measure,
        mirror_entities,
        move_entities,
        pattern_entities,
        rectangular_pattern,
        reverse_edge,
        reverse_face,
        rotate_entities,
        translate_entities,
    )
    from .closest_normals import closest_point_normals
    from .evaluation import (
        edge_tangent_many,
        evaluate_edge_many,
        evaluate_face_many,
        face_derivatives_many,
        face_normal_many,
        project_to_face_many,
    )
    from .trim_domains import (
        TrimBoundaryContact, TrimDomainError, TrimDomainErrorCode, TrimDomainResult,
        TrimInteriorRelation, query_trim_domain_relation, validate_trim_domain_binding,
    )
    from .overlaps import (
        FaceOverlap,
        OverlapFragmentation,
        OverlapFragmentationPlan,
        OverlapOwnershipPolicy,
        OverlapQualificationError,
        plan_coplanar_fragmentation,
        apply_coplanar_fragmentation,
        find_coplanar_overlaps,
        fragment_coplanar_overlaps,
    )
    from .sketch_entities import (SketchEntity, SketchWire, SketchSolveResult, upgrade_sketch,
        solve_sketch_edit, sample_sketch_entity, sketch_entity_radius, set_sketch_radius,
        round_sketch_corner, sketch_wire_edge_keys)
    from .sketch_cut import validate_sketch_cut, apply_sketch_cut
    from .sketch import (
        SketchConstraint,
        SketchDefinition,
        SketchPlane,
        face_sketch_plane,
        materialize_sketch,
        materialize_sketch_on_plane,
        plane_sketch_plane,
        solve_sketch,
    )
    from .source_station_transport import (SourceStationTransportRow, PreparedSourceStationTransport,
        query_prepared_source_station_transport, validate_prepared_source_station_transport_binding)
    from .prepared_partition_relation import query_prepared_partition_disjoint_interiors
    from .wave_surface_clipping import SignedClip, clip_triangle_positive, clip_polygon_positive
    from .approximation_scale import (ApproximationSourceBinding, TrimEnclosureScale,
        query_approximation_source_binding, validate_approximation_source_binding,
        query_trim_enclosure_scale, validate_trim_enclosure_scale_binding)
    from .panel_pressure_projection import (
        MappingLimits, PanelProjection, PanelProjectionError, PanelProjectionCancelled, prepare_panel_projection,
        validate_panel_geometry,
    )


del TYPE_CHECKING


def __getattr__(name):
    """The name or module ``name`` of ``_FIRST_USE``, which is loaded now and then stays bound here."""
    for module, names in _FIRST_USE:
        if name == module or name in names:
            try:
                owner = _import_module("." + module, __name__)
            except AttributeError as error:         # as it is, this would read as "no such name"
                raise ImportError(f"anygeometry.{module} cannot be loaded: {error}") from error
            if name == module:
                return owner
            value = globals()[name] = getattr(owner, name)
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *(name for module, names in _FIRST_USE for name in (module, *names))})
