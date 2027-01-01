"""Analytical structural-surface intersections and lightweight fallback."""

from __future__ import annotations

import functools
import math
import operator
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Sequence
from uuid import UUID

import numpy as np

from ._curve_plane_contacts import PLATE_CONTACT_WITHIN_TOLERANCE
from .curves import Arc, Spline, Straight, arc_frame
from .curved_intersections import (
    qualified_curve_curve,
    qualified_curve_face,
    qualified_face_face,
)
from .entities import EntityRef, OrientedEdge
from .errors import GeometryError
from .attachment_stations import require_route_station
from .exact_predicates import Outcome, canonical_extent, correctly_rounded_sqrt, exact, exact_dot, exact_vector
from .planar_exact import (ExactLine, ExactPlane, canonical_face_plane, clip_line_to_region, coplanar_contacts, plane_plane_line,
                           point_in_region, region_is_simple, to_float)
from .identity import (
    EntityHandle,
    ResolutionStatus,
    validate_entity_kind,
    validate_local_id,
)
from .model import GeometryModel
from .policies import MutationPolicy
from .predicates import (
    DEFAULT_INTERSECTION_QUALIFICATION_POLICY,
    CertifiedCurveTrace,
    IntersectionCertificate,
    IntersectionComponent,
    IntersectionDimension,
    IntersectionKind,
    IntersectionQualificationPolicy,
    IntersectionQuality,
    IntersectionResult,
    ParameterRange as IntersectionParameterRange,
    qualified_line_plane,
    qualified_plane_plane,
    qualified_segment_segment,
)
from .transactions import ChangeSet
from .surfaces import Cone, CoonsSurface, Cylinder, Plane, RuledSurface, SurfaceProtocol
from .structural import ParameterRange as StructuralParameterRange

__all__ = [
    "ExpectedImprintChange", "FaceIntersection", "ImprintApplication",
    "ImprintOperation", "ImprintPlan", "apply_imprint", "clip_line_to_face",
    "intersect_faces", "intersect_surfaces", "line_cylinder", "line_line",
    "line_plane", "numerical_surface_intersection", "plane_cylinder",
    "plane_plane", "plan_imprint", "query_intersection",
]


def clip_line_to_face(
    geometry: GeometryModel,
    face_id: int,
    line_point_value: Sequence[float],
    line_direction: Sequence[float],
) -> IntersectionResult:
    """Return every material interval of a line clipped by a planar face.

    Holes are subtracted by the polygon backend, so concave faces and multiple
    disconnected material intervals are preserved.  Curved trim edges and
    non-planar supports fail closed instead of being sampled into topology.
    Line parameters are signed physical distances.
    """

    return _clip_line_to_face(geometry, face_id, line_point_value, line_direction, [])


def _clip_line_to_face(geometry: GeometryModel, face_id: int, line_point_value, line_direction,
                       support: list) -> IntersectionResult:
    """``clip_line_to_face``, which also leaves the plane that it found for the face in ``support``."""

    face_id = validate_local_id(face_id, name="face ID")
    face = geometry.faces.get(face_id)
    if face is None:
        raise GeometryError(f"no face {face_id}")
    face_handle = geometry.handle("face", face_id)
    tolerance_used = geometry.tolerance.effective_length(
        _face_length_scale(geometry, face_id)
    )
    try:
        # Capability gate of planar workflows (the planar extra); the exact
        # decisions below no longer use the polygon backend.
        import shapely  # noqa: F401
    except ImportError:  # pragma: no cover - optional dependency
        return IntersectionResult(
            IntersectionKind.CAPABILITY_MISSING,
            diagnostics=("planar_backend_unavailable",),
            second_parent=face_handle,
            tolerance_used=tolerance_used,
        )
    try:
        plane = _qualified_face_plane(geometry, face_id)
        support.append(plane)
    except GeometryError:
        return IntersectionResult(
            IntersectionKind.UNSUPPORTED,
            diagnostics=("face_line_clipping_requires_a_planar_support",),
            second_parent=face_handle,
            tolerance_used=tolerance_used,
        )
    for loop in (face.loop,) + face.holes:
        if any(not isinstance(geometry.edges[item.edge].curve, Straight) for item in loop):
            return IntersectionResult(
                IntersectionKind.UNSUPPORTED,
                diagnostics=("curved_planar_trim_requires_a_qualified_curve_backend",),
                second_parent=face_handle,
                tolerance_used=tolerance_used,
            )

    point = _point(line_point_value, "line_point")
    raw_direction = _point(line_direction, "line_direction")
    if not any(raw_direction):
        return IntersectionResult(
            IntersectionKind.UNCLASSIFIED,
            diagnostics=("degenerate_line_direction",),
            second_parent=face_handle,
            tolerance_used=tolerance_used,
        )
    # Exact unit direction (correctly rounded; no underflow for subnormal components).
    direction = np.asarray(_exact_unit(exact_vector(raw_direction)))
    support_result = qualified_line_plane(point, direction, plane).with_context(
        second_parent=face_handle, tolerance_used=tolerance_used
    )
    if not support_result.classified:
        return support_result
    if support_result.kind is IntersectionKind.DISJOINT:
        return support_result

    # Every membership decision below is exact (robust-predicate slice R1a):
    # the face loops are mapped to exact chart coordinates of the stored
    # vertices, the line is the exact line of the given doubles, and the
    # region tests are exact rational ray parity. Floats are outputs only.
    exact_plane, report_plane = _exact_face_support(geometry, face_id, plane)
    region = _exact_face_region(geometry, face, exact_plane)
    if not region_is_simple(region):
        return IntersectionResult(
            IntersectionKind.UNCLASSIFIED,
            diagnostics=("invalid_planar_face_polygon",),
            second_parent=face_handle,
            tolerance_used=tolerance_used,
        )
    line = ExactLine.from_floats(point, raw_direction)
    squared_speed = line.squared_speed()

    def component_for_station(parameter, *, on_plane=False) -> IntersectionComponent:
        world = line.at(parameter)
        if on_plane:                                   # coplanar: reported on the support plane, as before
            world = report_plane.world(*report_plane.uv(world))
        uv = to_float(report_plane.uv(world))
        distance = _physical(parameter, squared_speed)
        return IntersectionComponent(
            (to_float(world),),
            IntersectionQuality.VERIFIED_APPROXIMATE,
            first_parameter=(distance,),
            second_parameter=uv,
            first_parameter_path=((distance,),),
            second_parameter_path=(uv,),
            second_subparent=face_handle,
        )

    if support_result.kind is IntersectionKind.CROSS:
        parameter = line.plane_parameter(exact_plane)
        if parameter is None:
            return IntersectionResult(
                IntersectionKind.UNCLASSIFIED,
                diagnostics=("line_exactly_parallel_to_face_support",),
                second_parent=face_handle,
                tolerance_used=tolerance_used,
            )
        membership = point_in_region(exact_plane.uv(line.at(parameter)), region)
        if membership is Outcome.BELOW:
            return IntersectionResult(
                IntersectionKind.DISJOINT,
                diagnostics=("line_plane_hit_outside_face_material",),
                second_parent=face_handle,
                tolerance_used=tolerance_used,
            )
        kind = IntersectionKind.TOUCH_POINT if membership is Outcome.EQUAL else IntersectionKind.CROSS
        return IntersectionResult(
            kind,
            (component_for_station(parameter),),
            second_parent=face_handle,
            tolerance_used=tolerance_used,
        )

    # The line lies in the support plane (within tolerance): clip its exact
    # chart image against the exact region.
    intervals, points = clip_line_to_region(
        exact_plane.uv(line.anchor), exact_plane.uv_direction(line.direction), region
    )
    unit_direction = tuple(float(item) for item in direction)
    line_components = []
    for lower, upper in intervals:
        # As before, coplanar witnesses are reported on the support plane
        # (the line itself may lie off it within tolerance).
        worlds = tuple(report_plane.world(*report_plane.uv(line.at(end))) for end in (lower, upper))
        line_parameters = (_physical(lower, squared_speed), _physical(upper, squared_speed))
        line_components.append(
            IntersectionComponent(
                tuple(to_float(world) for world in worlds),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter_range=IntersectionParameterRange(*line_parameters),
                first_parameter_path=tuple((value,) for value in line_parameters),
                second_parameter_path=tuple(to_float(report_plane.uv(world)) for world in worlds),
                direction=unit_direction,
                second_subparent=face_handle,
            )
        )
    if line_components:
        return IntersectionResult(
            IntersectionKind.OVERLAP_CURVE,
            tuple(line_components),
            diagnostics=("planar_material_intervals",),
            second_parent=face_handle,
            tolerance_used=tolerance_used,
        )
    if points:
        return IntersectionResult(
            IntersectionKind.TOUCH_POINT,
            tuple(component_for_station(parameter, on_plane=True) for parameter in points),
            second_parent=face_handle,
            tolerance_used=tolerance_used,
        )
    return IntersectionResult(
        IntersectionKind.DISJOINT,
        diagnostics=("coplanar_line_misses_face_material",),
        second_parent=face_handle,
        tolerance_used=tolerance_used,
    )


def _exact_face_support(geometry: GeometryModel, face_id: int, plane: Plane) -> tuple:
    """``(decision_plane, report_plane)`` for the exact planar route.

    * A stored ``Plane``: decided exactly on it; reported in its chart.
    * An inferred support (``plane`` = the fitted plane ``_qualified_face_plane``
      accepted) whose stored loop vertices lie **exactly** on the canonical
      vertex plane (rational test): decided on that exact plane (certified);
      reported in the fitted chart, as before.
    * An inferred support that is only approximately planar: decided exactly on
      the fitted plane's stored doubles, as main decided on it. The fitted plane
      comes from an SVD, so this case is outside the certified gate (reported,
      not refused, to keep main's answers).
    """
    face = geometry.faces[face_id]
    if isinstance(face.surface, Plane):
        exact_plane = ExactPlane.from_plane(face.surface)
        return exact_plane, exact_plane
    fitted = ExactPlane.from_plane(plane)
    points = [geometry.vertices[geometry.oriented_start_vertex(item)].position
              for loop in (face.loop,) + face.holes for item in loop]
    canonical = canonical_face_plane([geometry.vertices[geometry.oriented_start_vertex(item)].position
                                      for item in face.loop])
    if canonical is not None and all(
            exact_dot(canonical.normal, exact_vector(point)) == canonical.offset() for point in points):
        return canonical, fitted
    return fitted, fitted

def _exact_unit(vector) -> tuple:
    """Correctly rounded unit vector of an exact non-zero vector (no underflow)."""
    squared = exact_dot(vector, vector)
    return tuple((1.0 if value > 0 else -1.0) * correctly_rounded_sqrt(value * value / squared) if value else 0.0
                 for value in vector)


def _physical(parameter, squared_speed) -> float:
    """Correctly rounded signed length ``parameter * |direction|`` from exact values."""
    magnitude = correctly_rounded_sqrt(parameter * parameter * squared_speed)
    return -magnitude if parameter < 0 else magnitude


def _exact_sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _exact_face_clip(geometry: GeometryModel, face_id: int, exact_plane: "ExactPlane", line: "ExactLine"):
    """Exact parameter intervals and touch points of ``line`` on a straight-trimmed planar face.

    Returns ``(intervals, points)`` in the line's own parameter, or an
    ``IntersectionResult`` when the face is outside the exact route (curved
    trims, missing planar capability), with the diagnostics of
    ``clip_line_to_face``.
    """
    try:
        import shapely  # noqa: F401  (capability gate of planar workflows)
    except ImportError:  # pragma: no cover - optional dependency
        return IntersectionResult(IntersectionKind.CAPABILITY_MISSING, diagnostics=("planar_backend_unavailable",))
    face = geometry.faces[face_id]
    for loop in (face.loop,) + face.holes:
        if any(not isinstance(geometry.edges[item.edge].curve, Straight) for item in loop):
            return IntersectionResult(
                IntersectionKind.UNSUPPORTED,
                diagnostics=("curved_planar_trim_requires_a_qualified_curve_backend",),
            )
    region = _exact_face_region(geometry, face, exact_plane)
    if not region_is_simple(region):
        return IntersectionResult(IntersectionKind.UNCLASSIFIED, diagnostics=("invalid_planar_face_polygon",))
    return clip_line_to_region(exact_plane.uv(line.anchor), exact_plane.uv_direction(line.direction), region)


def _exact_face_region(geometry: GeometryModel, face, exact_plane: "ExactPlane") -> list:
    """Exact chart coordinates of the stored vertices of every loop (outer first, then holes)."""
    return [
        [exact_plane.uv(geometry.vertices[geometry.oriented_start_vertex(item)].position) for item in loop]
        for loop in (face.loop,) + face.holes
    ]


def _point(value: Sequence[float], name: str) -> np.ndarray:
    made = np.asarray(value, dtype=float)
    if made.shape != (3,) or not np.all(np.isfinite(made)):
        raise GeometryError(f"{name} must be a finite 3-vector")
    return made


def line_line(
    first_point: Sequence[float], first_direction: Sequence[float],
    second_point: Sequence[float], second_direction: Sequence[float], *, tolerance: float = 1e-9,
) -> np.ndarray | None:
    """Intersection of two 3D lines, or ``None`` for skew/parallel lines."""

    p, q = _point(first_point, "first_point"), _point(second_point, "second_point")
    a, b = _point(first_direction, "first_direction"), _point(second_direction, "second_direction")
    if float(np.linalg.norm(a)) <= 0.0 or float(np.linalg.norm(b)) <= 0.0:
        raise GeometryError("line directions must be non-zero")
    if float(np.linalg.norm(np.cross(a, b))) <= tolerance * float(np.linalg.norm(a)) * float(np.linalg.norm(b)):
        return None
    matrix = np.column_stack((a, -b))
    parameters, *_ = np.linalg.lstsq(matrix, q - p, rcond=None)
    first = p + parameters[0] * a
    second = q + parameters[1] * b
    # Residual scaling is local to the participating lines.  Translating both
    # lines by a large world offset must not change the classification.
    scale = max(
        float(np.linalg.norm(q - p)),
        float(np.linalg.norm(first - p)),
        float(np.linalg.norm(second - q)),
        1.0,
    )
    return 0.5 * (first + second) if float(np.linalg.norm(first-second)) <= tolerance*scale else None


def line_plane(
    line_point_value: Sequence[float], line_direction: Sequence[float], plane: Plane,
    *, tolerance: float = 1e-12,
) -> np.ndarray | None:
    point, direction = _point(line_point_value, "line_point"), _point(line_direction, "line_direction")
    if float(np.linalg.norm(direction)) <= 0.0:
        raise GeometryError("line direction must be non-zero")
    denominator = float(plane.normal @ direction)
    if abs(denominator) <= tolerance * max(float(np.linalg.norm(direction)), 1.0):
        return None
    parameter = float(plane.normal @ (plane.origin - point)) / denominator
    return point + parameter * direction


def plane_plane(first: Plane, second: Plane, *, tolerance: float = 1e-12) -> tuple[np.ndarray, np.ndarray] | None:
    """Return a point and unit direction for two non-parallel planes."""

    direction = np.cross(first.normal, second.normal)
    squared = float(direction @ direction)
    if squared <= tolerance:
        return None
    offsets = np.array([first.normal @ first.origin, second.normal @ second.origin, 0.0])
    matrix = np.vstack((first.normal, second.normal, direction))
    point = np.linalg.solve(matrix, offsets)
    return point, direction / np.sqrt(squared)


def line_cylinder(
    line_point_value: Sequence[float], line_direction: Sequence[float], cylinder: Cylinder,
    *, bounded: bool = True, tolerance: float = 1e-12,
) -> tuple[np.ndarray, ...]:
    """Analytical line/cylinder intersections, optionally clipped axially."""

    point, direction = _point(line_point_value, "line_point"), _point(line_direction, "line_direction")
    if float(np.linalg.norm(direction)) <= 0.0:
        raise GeometryError("line direction must be non-zero")
    offset = point - cylinder.origin
    radial_direction = direction - float(direction @ cylinder.axis)*cylinder.axis
    radial_offset = offset - float(offset @ cylinder.axis)*cylinder.axis
    coefficients = (
        float(radial_direction @ radial_direction),
        2.0*float(radial_offset @ radial_direction),
        float(radial_offset @ radial_offset) - cylinder.radius**2,
    )
    a, b, c = coefficients
    if abs(a) <= tolerance:
        return ()
    discriminant = b*b - 4*a*c
    if discriminant < -tolerance:
        return ()
    roots = [-b/(2*a)] if abs(discriminant) <= tolerance else [(-b-np.sqrt(discriminant))/(2*a), (-b+np.sqrt(discriminant))/(2*a)]
    made = []
    for root in roots:
        candidate = point + root*direction
        if bounded:
            _u, v = cylinder.local_uv(candidate)
            if not -tolerance <= v <= 1.0+tolerance:
                continue
        made.append(candidate)
    return tuple(made)


def plane_cylinder(
    plane: Plane, cylinder: Cylinder, *, samples: int = 129, tolerance: float = 1e-12,
) -> tuple[np.ndarray, ...]:
    """Analytical sampled curve(s) for a bounded plane/cylinder intersection."""

    denominator = float(plane.normal @ cylinder.axis)
    angles = cylinder.start_angle + np.linspace(0.0, cylinder.sweep_angle, max(int(samples), 3))
    radial = np.cos(angles)[:,None]*cylinder.radial_direction + np.sin(angles)[:,None]*cylinder.circumferential_direction
    bases = cylinder.origin + cylinder.radius*radial
    if abs(denominator) > tolerance:
        axial = ((plane.origin-bases) @ plane.normal) / denominator
        keep = (axial >= min(0.0, cylinder.height)-tolerance) & (axial <= max(0.0, cylinder.height)+tolerance)
        points = bases[keep] + axial[keep,None]*cylinder.axis
        return (points,) if len(points) else ()
    signed = (bases-plane.origin) @ plane.normal
    crossings = []
    def signed_at(angle: float) -> float:
        radial_direction = (
            np.cos(angle) * cylinder.radial_direction
            + np.sin(angle) * cylinder.circumferential_direction
        )
        return float(
            (cylinder.origin + cylinder.radius * radial_direction - plane.origin)
            @ plane.normal
        )

    for index in range(len(signed)-1):
        if abs(float(signed[index])) <= tolerance:
            angle = angles[index]
        elif signed[index]*signed[index+1] > 0.0:
            continue
        else:
            lower, upper = float(angles[index]), float(angles[index + 1])
            lower_value = float(signed[index])
            for _ in range(64):
                angle = 0.5 * (lower + upper)
                value = signed_at(angle)
                if abs(value) <= tolerance:
                    break
                if lower_value * value <= 0.0:
                    upper = angle
                else:
                    lower = angle
                    lower_value = value
        base = cylinder.origin + cylinder.radius*(np.cos(angle)*cylinder.radial_direction + np.sin(angle)*cylinder.circumferential_direction)
        crossings.append(np.vstack((base, base+cylinder.height*cylinder.axis)))
    return tuple(crossings)


def numerical_surface_intersection(
    first: SurfaceProtocol, second: SurfaceProtocol, *, samples: int = 41, tolerance: float = 1e-4,
) -> np.ndarray:
    """Deterministic lightweight fallback for supported parametric patches.

    This is intentionally a qualification-friendly sampling fallback, not a
    replacement for a CAD kernel.  Returned points are ordered by the first
    surface parameters and are suitable for preview or subsequent refinement.
    """

    parameters = np.linspace(0.0, 1.0, max(int(samples), 3))
    second_points = np.asarray([second.evaluate(float(u), float(v)) for u in parameters for v in parameters])
    matches = []
    scale = max(float(np.ptp(second_points, axis=0).max()), 1.0)
    for u in parameters:
        for v in parameters:
            point = np.asarray(first.evaluate(float(u), float(v)))
            distances = np.linalg.norm(second_points-point, axis=1)
            if float(distances.min()) <= tolerance*scale:
                matches.append(point)
    if not matches:
        return np.empty((0,3), dtype=float)
    unique = []
    for point in matches:
        if not unique or min(float(np.linalg.norm(point-other)) for other in unique) > tolerance*scale:
            unique.append(point)
    return np.asarray(unique)


def intersect_surfaces(
    first: SurfaceProtocol,
    second: SurfaceProtocol,
    *,
    samples: int = 129,
    tolerance: float = 1.0e-5,
) -> tuple[np.ndarray, ...]:
    """Dispatch qualified analytical pairs, then use the numerical fallback."""

    if isinstance(first, Plane) and isinstance(second, Cylinder):
        return plane_cylinder(first, second, samples=samples)
    if isinstance(first, Cylinder) and isinstance(second, Plane):
        return plane_cylinder(second, first, samples=samples)
    if isinstance(first, Plane) and isinstance(second, Plane):
        line = plane_plane(first, second)
        if line is None:
            return ()
        point, direction = line
        intersections = []
        for surface in (first, second):
            corners = [
                surface.evaluate(u, v)
                for u, v in ((0.0,0.0),(1.0,0.0),(1.0,1.0),(0.0,1.0))
            ]
            parameters = []
            for start, end in zip(corners, corners[1:]+corners[:1]):
                hit = line_line(point, direction, start, end-start)
                if hit is not None:
                    along = float((hit-start) @ (end-start)) / max(float((end-start) @ (end-start)), 1e-30)
                    if -tolerance <= along <= 1.0+tolerance:
                        parameters.append(float((hit-point) @ direction))
            if len(parameters) < 2:
                return ()
            interval = (min(parameters), max(parameters))
            intersections.append(interval)
        lower = max(item[0] for item in intersections)
        upper = min(item[1] for item in intersections)
        return (np.vstack((point+lower*direction, point+upper*direction)),) if upper > lower+tolerance else ()
    points = numerical_surface_intersection(
        first, second, samples=max(3, int(np.sqrt(samples))), tolerance=tolerance
    )
    return (points,) if len(points) else ()


@dataclass(frozen=True)
class FaceIntersection:
    """Topology produced by imprinting a shared face intersection."""

    edge: EntityRef
    first_faces: tuple[EntityRef, ...]
    second_faces: tuple[EntityRef, ...]
    edges: tuple[EntityRef, ...] = ()

    def __post_init__(self) -> None:
        """Keep ``edge`` as the compatible primary-edge accessor."""

        shared = tuple(self.edges) if self.edges else (self.edge,)
        if not shared or shared[0] != self.edge:
            raise GeometryError("the primary intersection edge must be first")
        if len(set(shared)) != len(shared) or any(
            reference.kind != "edge" for reference in shared
        ):
            raise GeometryError("intersection edges must be unique edge references")
        object.__setattr__(self, "edges", shared)


class ImprintOperation(StrEnum):
    """Closed set of deterministic actions represented by an imprint plan."""

    FACE_IMPRINT = "face_imprint"
    MEMBER_CONNECTION = "member_connection"
    MEMBER_SHEET_RELATION = "member_sheet_relation"
    NO_TOPOLOGY = "no_topology"


@dataclass(frozen=True, slots=True)
class ExpectedImprintChange:
    """One deterministic, declarative change expected from an imprint plan."""

    action: str
    entity_kind: str
    parents: tuple[EntityHandle, ...] = ()

    def __post_init__(self) -> None:
        action = str(self.action).strip()
        entity_kind = str(self.entity_kind).strip()
        parents = tuple(self.parents)
        if not action or not entity_kind:
            raise GeometryError("expected imprint changes need an action and entity kind")
        if any(not isinstance(item, EntityHandle) for item in parents):
            raise GeometryError("expected imprint change parents must be EntityHandle values")
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "entity_kind", entity_kind)
        object.__setattr__(self, "parents", tuple(sorted(parents)))


@dataclass(frozen=True, slots=True)
class ImprintPlan:
    """Immutable non-mutating plan tied to one model revision and query."""

    model_id: UUID
    revision: int
    first_parent: EntityHandle
    second_parent: EntityHandle
    result: IntersectionResult
    policy: object
    operation: ImprintOperation | str
    expected_changes: tuple[ExpectedImprintChange, ...] = ()
    affected: tuple[EntityHandle, ...] = ()
    qualification: IntersectionQualificationPolicy = (
        DEFAULT_INTERSECTION_QUALIFICATION_POLICY
    )
    batch_plan: object | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, UUID) or self.model_id.int == 0:
            raise GeometryError("imprint plan model_id must be a non-nil UUID")
        if isinstance(self.revision, bool) or int(self.revision) < 0:
            raise GeometryError("imprint plan revision must be non-negative")
        if self.first_parent.model_id != self.model_id or self.second_parent.model_id != self.model_id:
            raise GeometryError("imprint plan parents must belong to its model")
        if self.result.first_parent != self.first_parent or self.result.second_parent != self.second_parent:
            raise GeometryError("imprint plan query parents do not match the plan")
        try:
            operation = ImprintOperation(self.operation)
        except (TypeError, ValueError) as error:
            raise GeometryError("invalid imprint operation") from error
        changes = tuple(self.expected_changes)
        if any(not isinstance(item, ExpectedImprintChange) for item in changes):
            raise GeometryError("expected changes must be ExpectedImprintChange values")
        affected = tuple(sorted(set(self.affected)))
        if any(item.model_id != self.model_id for item in affected):
            raise GeometryError("affected handles must belong to the imprint model")
        if not isinstance(self.qualification, IntersectionQualificationPolicy):
            raise GeometryError(
                "imprint qualification must be IntersectionQualificationPolicy"
            )
        object.__setattr__(self, "revision", int(self.revision))
        object.__setattr__(self, "operation", operation)
        object.__setattr__(self, "expected_changes", changes)
        object.__setattr__(self, "affected", affected)
        if self.batch_plan is not None:
            from .batch_intersections import IntersectionPlan
            if (not isinstance(self.batch_plan,IntersectionPlan)
                    or self.batch_plan.model_id != self.model_id
                    or self.batch_plan.revision != self.revision
                    or not {self.first_parent,self.second_parent} <= set(self.batch_plan.operands)
                    or _policy_name(self.batch_plan.policy.intent) != _policy_name(self.policy)
                    or operation not in (ImprintOperation.FACE_IMPRINT,ImprintOperation.MEMBER_CONNECTION,
                                         ImprintOperation.MEMBER_SHEET_RELATION)):
                raise GeometryError("imprint batch plan does not match its public pair binding")


@dataclass(frozen=True, slots=True)
class ImprintApplication:
    """Committed outcome of applying a verified :class:`ImprintPlan`."""

    plan: ImprintPlan
    result: IntersectionResult
    change_set: ChangeSet
    relations: tuple[EntityHandle, ...] = ()
    face_intersection: FaceIntersection | None = None
    reused: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.plan, ImprintPlan):
            raise GeometryError("imprint application needs an ImprintPlan")
        if not isinstance(self.result, IntersectionResult):
            raise GeometryError("imprint application needs an IntersectionResult")
        if not isinstance(self.change_set, ChangeSet):
            raise GeometryError("imprint application needs a ChangeSet")
        relations = tuple(sorted(set(self.relations)))
        if any(item.model_id != self.plan.model_id for item in relations):
            raise GeometryError("imprint relations must belong to the plan model")
        object.__setattr__(self, "relations", relations)
        object.__setattr__(self, "reused", bool(self.reused))


def _face_plane(geometry: GeometryModel, face_id: int) -> Plane:
    face = geometry.faces[face_id]
    if isinstance(face.surface, Plane):
        return face.surface
    points = np.asarray([geometry.vertex_position(geometry.oriented_start_vertex(item)) for item in face.loop])
    origin = points.mean(axis=0)
    _u, singular, vectors = np.linalg.svd(points-origin)
    extent = float(np.linalg.norm(np.ptp(points, axis=0)))
    if singular[-1] > geometry.tolerance.effective_surface_residual(extent):
        raise GeometryError(f"face {face_id} is not planar")
    u_vector = vectors[0]
    v_vector = np.cross(vectors[-1], u_vector)
    return Plane(origin, u_vector, v_vector)


def _qualified_face_plane(geometry: GeometryModel, face_id: int) -> Plane:
    """Return an exact planar support without reinterpreting curved faces.

    Partitioning a planar plate produces topology-backed Coons patches.  Four
    straight coplanar boundaries define an exactly planar Coons surface, even
    though its serialization intentionally retains the generic support kind.
    Recognising that identity lets structural line clipping remain on the
    public query/plan/apply path.  Explicit curved Coons boundaries and every
    other curved support continue to fail closed.
    """

    face = geometry.faces[face_id]
    if isinstance(face.surface, Plane):
        return face.surface
    if face.surface is None:
        return _face_plane(geometry, face_id)
    if not isinstance(face.surface, CoonsSurface):
        raise GeometryError(f"face {face_id} has a non-planar support")
    if any(
        not isinstance(geometry.edges[item.edge].curve, Straight)
        for loop in (face.loop,) + face.holes
        for item in loop
    ):
        raise GeometryError(f"face {face_id} has curved Coons boundaries")

    plane = _face_plane(geometry, face_id)
    if face.surface.has_boundaries:
        samples = np.vstack(
            (
                face.surface.bottom,
                face.surface.right,
                face.surface.top,
                face.surface.left,
            )
        )
        residual = np.abs((samples - plane.origin) @ plane.normal)
        extent = float(np.linalg.norm(np.ptp(samples, axis=0)))
        if float(np.max(residual)) > geometry.tolerance.effective_surface_residual(
            extent
        ):
            raise GeometryError(f"face {face_id} has a non-planar Coons support")
    return plane


def _face_length_scale(geometry: GeometryModel, face_id: int) -> float:
    """Translation-invariant characteristic extent for one bounded face."""

    face = geometry.faces[int(face_id)]
    if all(isinstance(geometry.edges[item.edge].curve, Straight)
           for loop in (face.loop,) + face.holes for item in loop):
        # Straight trims: the bounds are exactly the stored vertex coordinates
        # (no evaluated surface samples), so the tolerance derived from them is
        # a deterministic function of stored data (robust-predicate R1a, X3).
        points = [geometry.vertices[geometry.oriented_start_vertex(item)].position
                  for loop in (face.loop,) + face.holes for item in loop]
        lower = [min(point[k] for point in points) for k in range(3)]
        upper = [max(point[k] for point in points) for k in range(3)]
        extent = canonical_extent(lower, upper)
        if isinstance(face.surface, Cylinder):
            extent = max(extent, face.surface.radius, abs(face.surface.height))
        return max(extent, 1.0)
    bounds = geometry._entity_bounds(("face", int(face_id)))  # noqa: SLF001
    extent = 0.0
    if bounds is not None:
        # Canonical derivation (robust-predicate R1a, inventory X3): exact
        # differences and squares, correctly rounded root. The tolerance that
        # follows is a deterministic function of the stored bounds.
        extent = canonical_extent(bounds[:3], bounds[3:])
    surface = geometry.faces[int(face_id)].surface
    if isinstance(surface, Cylinder):
        extent = max(extent, surface.radius, abs(surface.height))
    return max(extent, 1.0)


def _boundary_vertex(geometry: GeometryModel, face_id: int, point: np.ndarray) -> int:
    face = geometry.faces[face_id]
    scale = _face_length_scale(geometry, face_id)
    length_tolerance = geometry.tolerance.effective_length(scale)
    parameter_tolerance = geometry.tolerance.effective_parameter(scale, scale)
    for loop in (face.loop,) + face.holes:
        for item in loop:
            for vertex_id in (
                geometry.oriented_start_vertex(item),
                geometry.oriented_end_vertex(item),
            ):
                if (
                    float(
                        np.linalg.norm(
                            geometry.vertex_position(vertex_id) - point
                        )
                    )
                    <= length_tolerance
                ):
                    return vertex_id
    best = None
    for loop in (face.loop,) + face.holes:
        for item in loop:
            _candidate, parameter, distance = geometry.closest_edge_point(
                item.edge, point
            )
            if best is None or distance < best[0]:
                best = (distance, item.edge, parameter)
    assert best is not None
    if best[0] > geometry.tolerance.effective_surface_residual(scale):
        raise GeometryError("intersection endpoint is not on the face boundary")
    vertex, _edges = geometry.split_edge(
        best[1],
        min(max(best[2], parameter_tolerance), 1.0 - parameter_tolerance),
    )
    geometry.move_point(vertex, *point)
    return vertex


def _merge_vertex(geometry: GeometryModel, old: int, new: int) -> None:
    if old == new:
        return
    # Reverse incidence gives the exact changed closure.  Replace records via
    # the journal owner so vertex-edge incidence is detached and reattached
    # before the obsolete vertex is retired.
    for edge_id in tuple(geometry.edges_using_vertex(old)):
        edge = geometry.edges[edge_id]
        curve = edge.curve
        if isinstance(curve, Arc) and curve.via_vertex == old:
            curve = Arc(new)
        elif isinstance(curve, Spline) and old in curve.control_vertices:
            curve = Spline(
                tuple(
                    new if vertex == old else vertex
                    for vertex in curve.control_vertices
                )
            )
        geometry._put_entity(  # noqa: SLF001
            "edge",
            replace(
                edge,
                start=new if edge.start == old else edge.start,
                end=new if edge.end == old else edge.end,
                curve=curve,
            ),
        )
    # Preserve structural references to the canonical point before retiring
    # the duplicate. Replacement lineage propagates groups/tags afterwards.
    for attachment_id in tuple(geometry._source_attachments.get(('vertex',old),())):
        attachment=geometry.attachments[attachment_id]
        geometry._put_structural('attachment',replace(attachment,source_id=new,
            lineage=tuple(dict.fromkeys((*attachment.lineage,('vertex',old))))))
    for attachment_id in tuple(geometry._target_attachments.get(('vertex',old),())):
        attachment=geometry.attachments[attachment_id]
        geometry._put_structural('attachment',replace(attachment,target_id=new,
            lineage=tuple(dict.fromkeys((*attachment.lineage,('vertex',old))))))
    for member_id in tuple(geometry._orientation_members.get(('vertex',old),())):
        member=geometry.members[member_id]
        geometry._put_structural('member',replace(member,orientation_reference=('vertex',new)))
    geometry.remove_vertex(old, record=False)
    geometry.record_replacement(EntityRef("vertex", old), (EntityRef("vertex", new),))


def _capture_face_attachments(geometry: GeometryModel, face_id: int):
    snapshots = []
    for attachment_id in sorted(
        geometry._target_attachments.get(("face", face_id), ())  # noqa: SLF001
    ):
        attachment = geometry.attachments[attachment_id]
        if len(attachment.target_parameters) != 2:
            raise GeometryError(
                f"attachment {attachment_id} has no face parameter rectangle"
            )
        first_range, second_range = attachment.target_parameters
        # Include the centre and edge midpoints.  A split can place the four
        # corners in different descendants, and retaining only corners would
        # lose a thin but valid attachment fragment.
        first_values = tuple(
            sorted(
                set(
                    (
                        first_range.start,
                        0.5 * (first_range.start + first_range.end),
                        first_range.end,
                    )
                )
            )
        )
        second_values = tuple(
            sorted(
                set(
                    (
                        second_range.start,
                        0.5 * (second_range.start + second_range.end),
                        second_range.end,
                    )
                )
            )
        )
        samples_uv = tuple(
            (first, second)
            for first in first_values
            for second in second_values
        )
        world_samples = tuple(
            geometry.face_point(face_id, first, second)
            for first, second in samples_uv
        )
        snapshots.append(("target", attachment, world_samples))
    for attachment_id in sorted(
        geometry._source_attachments.get(("face", face_id), ())  # noqa: SLF001
    ):
        if attachment_id not in {
            item[1].id for item in snapshots
        }:
            snapshots.append(("source", geometry.attachments[attachment_id], ()))
    return tuple(snapshots)


def _remap_face_attachments(
    geometry: GeometryModel,
    old_face,
    descendants: Sequence[int],
    snapshots,
) -> None:
    """Retarget or split qualified face attachments across descendants."""

    for role, attachment, world_samples in snapshots:
        attachment_id = attachment.id
        if role == "source":
            made_ids: list[int] = []
            lineage = tuple(
                dict.fromkeys((*attachment.lineage, ("face", old_face.id)))
            )
            for index, face_id in enumerate(sorted(descendants)):
                if index == 0:
                    geometry._put_structural(  # noqa: SLF001
                        "attachment",
                        replace(
                            attachment,
                            source_id=face_id,
                            lineage=lineage,
                        ),
                    )
                    made_ids.append(attachment_id)
                else:
                    made_ids.append(
                        geometry.add_attachment(
                            attachment.member_id,
                            attachment.kind,
                            attachment.target_kind,
                            attachment.target_id,
                            attachment.member_range,
                            attachment.target_parameters,
                            connection_intent=attachment.connection_intent,
                            evidence=attachment.evidence,
                            max_residual=attachment.max_residual,
                            tolerance_used=attachment.tolerance_used,
                            part_id=attachment.part_id,
                            sheet_id=attachment.sheet_id,
                            provenance=attachment.provenance,
                            lineage=lineage,
                            source_kind="face",
                            source_id=face_id,
                            metadata=attachment.metadata,
                        )
                    )
            if len(made_ids) > 1:
                for junction_id in tuple(
                    sorted(geometry._attachment_junctions.get(attachment_id, ()))  # noqa: SLF001
                ):
                    junction = geometry.junctions[junction_id]
                    expanded: list[int] = []
                    for identifier in junction.attachment_ids:
                        expanded.extend(
                            made_ids if identifier == attachment_id else (identifier,)
                        )
                    geometry._put_structural(  # noqa: SLF001
                        "junction",
                        replace(
                            junction,
                            attachment_ids=tuple(dict.fromkeys(expanded)),
                        ),
                    )
            continue
        candidates: list[tuple[int, tuple[tuple[float, float], ...]]] = []
        for face_id in sorted(descendants):
            mapped = tuple(
                tuple(float(value) for value in geometry.face_local_uv(face_id, point))
                for point in world_samples
            )
            retained = tuple(
                uv for uv in mapped if geometry.face_contains_uv(face_id, uv)
            )
            if retained:
                candidates.append((face_id, retained))
        if not candidates:
            raise GeometryError(
                f"attachment {attachment_id} cannot be mapped to a face fragment"
            )
        made_ids: list[int] = []
        lineage = tuple(
            dict.fromkeys((*attachment.lineage, ("face", old_face.id)))
        )
        for index, (face_id, mapped) in enumerate(candidates):
            u_values = [item[0] for item in mapped]
            v_values = [item[1] for item in mapped]
            parameters = (
                StructuralParameterRange(min(u_values), max(u_values)),
                StructuralParameterRange(min(v_values), max(v_values)),
            )
            if index == 0:
                geometry._put_structural(  # noqa: SLF001
                    "attachment",
                    replace(
                        attachment,
                        target_id=face_id,
                        target_parameters=parameters,
                        lineage=lineage,
                    ),
                )
                made_ids.append(attachment_id)
                continue
            made_ids.append(
                geometry.add_attachment(
                    attachment.member_id,
                    attachment.kind,
                    attachment.target_kind,
                    face_id,
                    attachment.member_range,
                    parameters,
                    connection_intent=attachment.connection_intent,
                    evidence=attachment.evidence,
                    max_residual=attachment.max_residual,
                    tolerance_used=attachment.tolerance_used,
                    part_id=attachment.part_id,
                    sheet_id=attachment.sheet_id,
                    provenance=attachment.provenance,
                    lineage=lineage,
                    source_kind=attachment.source_kind,
                    source_id=attachment.source_id,
                    metadata=attachment.metadata,
                )
            )
        if len(made_ids) > 1:
            for junction_id in tuple(
                sorted(geometry._attachment_junctions.get(attachment_id, ()))  # noqa: SLF001
            ):
                junction = geometry.junctions[junction_id]
                expanded: list[int] = []
                for identifier in junction.attachment_ids:
                    expanded.extend(made_ids if identifier == attachment_id else (identifier,))
                geometry._put_structural(  # noqa: SLF001
                    "junction",
                    replace(junction, attachment_ids=tuple(dict.fromkeys(expanded))),
                )


def _fragment_with_edge(geometry: GeometryModel, face_id: int, start: int, end: int, edge_id: int) -> tuple[int,int]:
    from .operations import _partition_face_holes, _split_loop  # internal topology primitives

    face = geometry.faces[face_id]
    first_chain, second_chain = _split_loop(face, start, end, geometry)
    first_holes, second_holes = _partition_face_holes(
        geometry, face, first_chain, second_chain, start, end
    )
    surface = face.surface
    parameterization = face.parameterization
    metadata, tags = dict(face.metadata), geometry.tags_for(face.ref)
    attachment_snapshots = _capture_face_attachments(geometry, face_id)
    geometry._delete_entity("face", face_id)  # noqa: SLF001
    made = []
    for loop, holes in zip(
        (
            tuple(first_chain) + (OrientedEdge(edge_id, False),),
            tuple(second_chain) + (OrientedEdge(edge_id, True),),
        ),
        (first_holes, second_holes),
    ):
        corners = geometry._detect_corners(loop) if len(loop) >= 4 else None  # noqa: SLF001
        identifier = geometry.add_face_from_loop(loop, corners, surface=surface)
        geometry._put_entity(  # noqa: SLF001
            "face",
            replace(
                geometry.faces[identifier],
                holes=holes,
                metadata=dict(metadata),
                surface=surface,
                parameterization=parameterization,
            ),
        )
        geometry.tag(EntityRef("face",identifier), *tags)
        made.append(identifier)
    _remap_face_attachments(geometry, face, made, attachment_snapshots)
    geometry.record_replacement(EntityRef("face",face_id), tuple(EntityRef("face",item) for item in made))
    return made[0], made[1]


def _fragment_with_edge_chain(
    geometry: GeometryModel,
    face_id: int,
    start: int,
    end: int,
    edge_ids: Sequence[int],
) -> tuple[int, int]:
    """Split one face by an oriented, shared multi-edge curve chain."""

    from .operations import _partition_face_holes, _split_loop

    made_edges = tuple(validate_local_id(item, name="imprint edge ID") for item in edge_ids)
    if not made_edges:
        raise GeometryError("an imprint chain needs at least one edge")
    current = start
    for edge_id in made_edges:
        edge = geometry.edges[edge_id]
        if edge.start != current:
            raise GeometryError("imprint edge chain is not continuously oriented")
        current = edge.end
    if current != end:
        raise GeometryError("imprint edge chain does not reach its end vertex")
    face = geometry.faces[face_id]
    first_chain, second_chain = _split_loop(face, start, end, geometry)
    first_holes, second_holes = _partition_face_holes(
        geometry, face, first_chain, second_chain, start, end
    )
    reverse_path = tuple(OrientedEdge(edge_id, False) for edge_id in reversed(made_edges))
    forward_path = tuple(OrientedEdge(edge_id, True) for edge_id in made_edges)
    surface = face.surface
    parameterization = face.parameterization
    metadata, tags = dict(face.metadata), geometry.tags_for(face.ref)
    attachment_snapshots = _capture_face_attachments(geometry, face_id)
    geometry._delete_entity("face", face_id)  # noqa: SLF001
    made = []
    for loop, holes in zip(
        (tuple(first_chain) + reverse_path, tuple(second_chain) + forward_path),
        (first_holes, second_holes),
    ):
        corners = geometry._detect_corners(loop) if len(loop) >= 4 else None  # noqa: SLF001
        identifier = geometry.add_face_from_loop(loop, corners, surface=surface)
        geometry._put_entity(  # noqa: SLF001
            "face",
            replace(
                geometry.faces[identifier],
                holes=holes,
                metadata=dict(metadata),
                surface=surface,
                parameterization=parameterization,
            ),
        )
        geometry.tag(EntityRef("face", identifier), *tags)
        made.append(identifier)
    _remap_face_attachments(geometry, face, made, attachment_snapshots)
    geometry.record_replacement(
        EntityRef("face", face_id),
        tuple(EntityRef("face", item) for item in made),
    )
    return made[0], made[1]


def _fragment_with_closed_chain(
    geometry: GeometryModel,
    face_id: int,
    edge_ids: Sequence[int | OrientedEdge],
) -> tuple[int, int]:
    """Split a face into an outer remainder and an inner curved region."""

    ring = tuple(
        item
        if isinstance(item, OrientedEdge)
        else OrientedEdge(validate_local_id(item, name="imprint edge ID"), True)
        for item in edge_ids
    )
    if len(ring) < 3:
        raise GeometryError("a closed imprint chain needs at least three edges")
    current = geometry.oriented_start_vertex(ring[0])
    start = current
    for oriented in ring:
        if geometry.oriented_start_vertex(oriented) != current:
            raise GeometryError("closed imprint chain is discontinuous")
        current = geometry.oriented_end_vertex(oriented)
    if current != start:
        raise GeometryError("closed imprint chain is not closed")
    face = geometry.faces[face_id]
    surface = face.surface
    parameterization = face.parameterization
    metadata, tags = dict(face.metadata), geometry.tags_for(face.ref)
    if _loop_signed_area(geometry, face_id, face.loop) * _loop_signed_area(
        geometry, face_id, ring
    ) < 0.0:
        ring = _reverse_loop(ring)
    attachment_snapshots = _capture_face_attachments(geometry, face_id)
    geometry._delete_entity("face", face_id)  # noqa: SLF001
    outer = geometry.add_face_from_loop(face.loop, face.corners, surface=surface)
    geometry._put_entity(  # noqa: SLF001
        "face",
        replace(
            geometry.faces[outer],
            holes=tuple(face.holes) + (_reverse_loop(ring),),
            metadata=dict(metadata),
            surface=surface,
            parameterization=parameterization,
        ),
    )
    inner = geometry.add_face_from_loop(ring, surface=surface)
    geometry._put_entity(  # noqa: SLF001
        "face",
        replace(
            geometry.faces[inner],
            metadata=dict(metadata),
            surface=surface,
            parameterization=parameterization,
        ),
    )
    for identifier in (outer, inner):
        geometry.tag(EntityRef("face", identifier), *tags)
    _remap_face_attachments(
        geometry, face, (outer, inner), attachment_snapshots
    )
    geometry.record_replacement(
        EntityRef("face", face_id),
        (EntityRef("face", outer), EntityRef("face", inner)),
    )
    return outer, inner


def _point_segment_distance_value(
    point: np.ndarray, start: np.ndarray, end: np.ndarray
) -> float:
    direction = end - start
    length_squared = float(direction @ direction)
    if length_squared <= np.finfo(float).tiny:
        return float(np.linalg.norm(point - start))
    parameter = float(np.clip((point - start) @ direction / length_squared, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + parameter * direction)))


def _region_boundary_matches_loop(
    geometry: GeometryModel,
    loop: Sequence[OrientedEdge],
    boundary: Sequence[Sequence[float]],
    tolerance: float,
) -> bool:
    """Whether one certified path is exactly one model trim loop."""

    points = tuple(np.asarray(point, dtype=float) for point in boundary)
    if len(points) < 3:
        return False
    for point in points:
        distance = min(
            geometry.closest_edge_point(item.edge, point)[2]
            for item in loop
        )
        if distance > tolerance:
            return False
    for item in loop:
        point = geometry.vertex_position(geometry.oriented_start_vertex(item))
        if min(float(np.linalg.norm(point - candidate)) for candidate in points) > tolerance:
            return False
    return True


def _region_boundary_matches_face(
    geometry: GeometryModel,
    face_id: int,
    boundaries: Sequence[Sequence[Sequence[float]]],
    tolerance: float,
) -> bool:
    face = geometry.faces[face_id]
    if len(boundaries) != 1 + len(face.holes):
        return False
    if not _region_boundary_matches_loop(
        geometry, face.loop, boundaries[0], tolerance
    ):
        return False
    unused = set(range(1, len(boundaries)))
    for hole in face.holes:
        matches = [
            index
            for index in sorted(unused)
            if _region_boundary_matches_loop(
                geometry, hole, boundaries[index], tolerance
            )
        ]
        if len(matches) != 1:
            return False
        unused.remove(matches[0])
    return not unused


def _connect_contained_curved_region(
    geometry: GeometryModel,
    first_face: int,
    second_face: int,
    component: IntersectionComponent,
    tolerance: float,
) -> tuple[EntityHandle, ...]:
    """Connect a certified coincident region equal to one parent's material."""

    if not component.boundary_paths:
        raise GeometryError("coincident region has no certified boundary path")
    boundaries = component.boundary_paths
    first_matches = _region_boundary_matches_face(
        geometry, first_face, boundaries, tolerance
    )
    second_matches = _region_boundary_matches_face(
        geometry, second_face, boundaries, tolerance
    )
    if first_matches == second_matches:
        raise GeometryError(
            "partial curved coincident region is not a single contained face"
        )
    contained = first_face if first_matches else second_face
    containing = second_face if first_matches else first_face
    contained_face = geometry.faces[contained]
    containing_face = geometry.faces[containing]
    if _region_boundary_matches_loop(
        geometry, containing_face.loop, boundaries[0], tolerance
    ):
        overlap = containing
    else:
        _outside, overlap = _fragment_with_closed_chain(
            geometry,
            containing,
            contained_face.loop,
        )
    for hole in contained_face.holes:
        overlap, _hole_material = _fragment_with_closed_chain(
            geometry, overlap, hole
        )
    return _connect_fully_coincident_faces(geometry, contained, overlap)


def _face_accepts_component_endpoints(
    geometry: GeometryModel,
    face_id: int,
    endpoints: tuple[np.ndarray, np.ndarray],
) -> bool:
    scale = _face_length_scale(geometry, face_id)
    tolerance = geometry.tolerance.effective_surface_residual(scale)
    face = geometry.faces[face_id]
    for point in endpoints:
        best = min(
            (
                geometry.closest_edge_point(oriented.edge, point)[2]
                for loop in (face.loop,) + face.holes
                for oriented in loop
            ),
            default=float("inf"),
        )
        if best > tolerance:
            return False
    return True


def _component_boundary_edge(
    geometry: GeometryModel,
    face_id: int,
    endpoints: tuple[np.ndarray, np.ndarray],
    tolerance: float,
) -> int | None:
    candidates: list[int] = []
    face = geometry.faces[face_id]
    for oriented in tuple(item for loop in (face.loop,) + face.holes for item in loop):
        edge = geometry.edges[oriented.edge]
        start = geometry.vertex_position(edge.start)
        end = geometry.vertex_position(edge.end)
        direct = (
            float(np.linalg.norm(start - endpoints[0])) <= tolerance
            and float(np.linalg.norm(end - endpoints[1])) <= tolerance
        )
        reversed_match = (
            float(np.linalg.norm(start - endpoints[1])) <= tolerance
            and float(np.linalg.norm(end - endpoints[0])) <= tolerance
        )
        if direct or reversed_match:
            candidates.append(edge.id)
    return min(candidates) if candidates else None


def _trace_vertices_and_edges(
    geometry: GeometryModel,
    first_face: int,
    second_face: int,
    witnesses: Sequence[Sequence[float]],
    *,
    closed: bool,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    points = [np.asarray(point, dtype=float) for point in witnesses]
    tolerance = max(
        geometry.tolerance.effective_curve_fit_residual(
            max(_face_length_scale(geometry, first_face), _face_length_scale(geometry, second_face))
        ),
        geometry.tolerance.length,
    )
    compact: list[np.ndarray] = []
    for point in points:
        if not compact or float(np.linalg.norm(point - compact[-1])) > tolerance:
            compact.append(point)
    if closed and len(compact) > 1 and float(np.linalg.norm(compact[0] - compact[-1])) <= tolerance:
        compact.pop()
    minimum = 3 if closed else 2
    if len(compact) < minimum:
        raise GeometryError("qualified imprint trace has too few distinct points")
    # Preserve exact primitive topology whenever the certified trace lies on
    # one line or circle.  This covers the analytical and common
    # Cylinder/Cone ring cases without replacing them by tolerance-sensitive
    # sampled chords.
    if not closed:
        chord = compact[-1] - compact[0]
        chord_length = float(np.linalg.norm(chord))
        if chord_length > 0.0:
            line_error = max(
                float(
                    np.linalg.norm(
                        (point - compact[0])
                        - float((point - compact[0]) @ chord / (chord_length * chord_length)) * chord
                    )
                )
                for point in compact
            )
            if line_error <= tolerance:
                first_vertices = [
                    _boundary_vertex(geometry, first_face, compact[0]),
                    _boundary_vertex(geometry, first_face, compact[-1]),
                ]
                second_vertices = [
                    _boundary_vertex(geometry, second_face, compact[0]),
                    _boundary_vertex(geometry, second_face, compact[-1]),
                ]
                for old, new in zip(second_vertices, first_vertices):
                    _merge_vertex(geometry, old, new)
                edge_id = geometry.add_line(*first_vertices)
                return tuple(first_vertices), (edge_id,)
        if len(compact) >= 3:
            middle_index = len(compact) // 2
            try:
                frame = arc_frame(compact[0], compact[middle_index], compact[-1])
            except (ValueError, GeometryError):
                frame = None
            if frame is not None:
                circle_error = max(
                    max(
                        abs(float(np.linalg.norm(point - frame.center)) - frame.radius),
                        abs(float((point - frame.center) @ frame.normal)),
                    )
                    for point in compact
                )
                if circle_error <= tolerance:
                    first_vertices = [
                        _boundary_vertex(geometry, first_face, compact[0]),
                        _boundary_vertex(geometry, first_face, compact[-1]),
                    ]
                    second_vertices = [
                        _boundary_vertex(geometry, second_face, compact[0]),
                        _boundary_vertex(geometry, second_face, compact[-1]),
                    ]
                    for old, new in zip(second_vertices, first_vertices):
                        _merge_vertex(geometry, old, new)
                    via = geometry.add_point(*compact[middle_index])
                    edge_id = geometry.add_arc(first_vertices[0], via, first_vertices[1])
                    return (first_vertices[0], via, first_vertices[1]), (edge_id,)
    elif len(compact) >= 6:
        half = len(compact) // 2
        quarter = max(1, half // 2)
        three_quarter = min(len(compact) - 1, half + max(1, (len(compact) - half) // 2))
        try:
            first_frame = arc_frame(compact[0], compact[quarter], compact[half])
            second_frame = arc_frame(compact[half], compact[three_quarter], compact[0])
            circle_error = max(
                max(
                    abs(float(np.linalg.norm(point - first_frame.center)) - first_frame.radius),
                    abs(float((point - first_frame.center) @ first_frame.normal)),
                )
                for point in compact
            )
        except (ValueError, GeometryError):
            first_frame = second_frame = None
            circle_error = float("inf")
        if first_frame is not None and second_frame is not None and circle_error <= tolerance:
            start_vertex = geometry.add_point(*compact[0])
            middle_vertex = geometry.add_point(*compact[half])
            first_via = geometry.add_point(*compact[quarter])
            second_via = geometry.add_point(*compact[three_quarter])
            edges = (
                geometry.add_arc(start_vertex, first_via, middle_vertex),
                geometry.add_arc(middle_vertex, second_via, start_vertex),
            )
            return (start_vertex, first_via, middle_vertex, second_via), edges
    if closed:
        endpoint_indices = list(range(0, len(compact), 2))
        vertices = [geometry.add_point(*compact[index]) for index in endpoint_indices]
        edges: list[int] = []
        for position, start_index in enumerate(endpoint_indices):
            end_position = (position + 1) % len(endpoint_indices)
            end_index = endpoint_indices[end_position]
            middle_index = (start_index + 1) % len(compact)
            if end_position == 0 and middle_index == 0:
                control_point = 0.5 * (compact[start_index] + compact[end_index])
            else:
                middle_point = compact[middle_index]
                control_point = (
                    2.0 * middle_point
                    - 0.5 * (compact[start_index] + compact[end_index])
                )
            control = geometry.add_point(*control_point)
            edges.append(
                geometry.add_spline(
                    vertices[position],
                    (control,),
                    vertices[end_position],
                )
            )
        return tuple(vertices), tuple(edges)
    else:
        first_vertices = [
            _boundary_vertex(geometry, first_face, compact[0]),
            _boundary_vertex(geometry, first_face, compact[-1]),
        ]
        second_vertices = [
            _boundary_vertex(geometry, second_face, compact[0]),
            _boundary_vertex(geometry, second_face, compact[-1]),
        ]
        for old, new in zip(second_vertices, first_vertices):
            _merge_vertex(geometry, old, new)
        endpoint_indices = list(range(0, len(compact), 2))
        if endpoint_indices[-1] != len(compact) - 1:
            endpoint_indices.append(len(compact) - 1)
        vertices = [first_vertices[0]]
        vertices.extend(
            geometry.add_point(*compact[index])
            for index in endpoint_indices[1:-1]
        )
        vertices.append(first_vertices[1])
        edges: list[int] = []
        for position, (start_index, end_index) in enumerate(
            zip(endpoint_indices, endpoint_indices[1:])
        ):
            if end_index - start_index == 2:
                middle_point = compact[start_index + 1]
                control_point = (
                    2.0 * middle_point
                    - 0.5 * (compact[start_index] + compact[end_index])
                )
            else:
                control_point = 0.5 * (
                    compact[start_index] + compact[end_index]
                )
            control = geometry.add_point(*control_point)
            edges.append(
                geometry.add_spline(
                    vertices[position],
                    (control,),
                    vertices[position + 1],
                )
            )
        return tuple(vertices), tuple(edges)


def _imprint_components(
    geometry: GeometryModel,
    first_face: int,
    second_face: int,
    components: Sequence[IntersectionComponent],
) -> FaceIntersection:
    """Atomically imprint every certified open/closed curved trace."""

    with geometry.transaction():
        first_active = [first_face]
        second_active = [second_face]
        relation_edges: list[int] = []
        for component in components:
            witnesses = tuple(np.asarray(point, dtype=float) for point in component.witnesses)
            if len(witnesses) < 2:
                raise GeometryError("curved face imprint needs complete trace witnesses")
            scale = max(
                _face_length_scale(geometry, first_active[0]),
                _face_length_scale(geometry, second_active[0]),
            )
            tolerance = geometry.tolerance.effective_curve_fit_residual(scale)
            closed = len(witnesses) >= 3 and float(np.linalg.norm(witnesses[0] - witnesses[-1])) <= tolerance
            if closed:
                first_target = next(
                    (
                        face_id
                        for face_id in first_active
                        if geometry.face_contains_uv(
                            face_id,
                            geometry._face_trim_local_uv(face_id, witnesses[0]),  # noqa: SLF001
                        )
                    ),
                    None,
                )
                second_target = next(
                    (
                        face_id
                        for face_id in second_active
                        if geometry.face_contains_uv(
                            face_id,
                            geometry._face_trim_local_uv(face_id, witnesses[0]),  # noqa: SLF001
                        )
                    ),
                    None,
                )
            else:
                endpoints = (witnesses[0], witnesses[-1])
                first_target = next(
                    (face_id for face_id in first_active if _face_accepts_component_endpoints(geometry, face_id, endpoints)),
                    None,
                )
                second_target = next(
                    (face_id for face_id in second_active if _face_accepts_component_endpoints(geometry, face_id, endpoints)),
                    None,
                )
            if first_target is None or second_target is None:
                raise GeometryError("imprint component does not map to one active face descendant")
            if not closed:
                endpoints = (witnesses[0], witnesses[-1])
                first_boundary = _component_boundary_edge(
                    geometry, first_target, endpoints, tolerance
                )
                second_boundary = _component_boundary_edge(
                    geometry, second_target, endpoints, tolerance
                )
                boundary_edge = first_boundary or second_boundary
                if boundary_edge is not None:
                    edge = geometry.edges[boundary_edge]
                    edge_points = (
                        geometry.vertex_position(edge.start),
                        geometry.vertex_position(edge.end),
                    )
                    if first_boundary is None:
                        made_vertices = tuple(
                            _boundary_vertex(geometry, first_target, point)
                            for point in edge_points
                        )
                        for old, new in zip(made_vertices, (edge.start, edge.end)):
                            _merge_vertex(geometry, old, new)
                        first_children = _fragment_with_edge_chain(
                            geometry,
                            first_target,
                            edge.start,
                            edge.end,
                            (boundary_edge,),
                        )
                        first_active.remove(first_target)
                        first_active.extend(first_children)
                    if second_boundary is None:
                        made_vertices = tuple(
                            _boundary_vertex(geometry, second_target, point)
                            for point in edge_points
                        )
                        for old, new in zip(made_vertices, (edge.start, edge.end)):
                            _merge_vertex(geometry, old, new)
                        second_children = _fragment_with_edge_chain(
                            geometry,
                            second_target,
                            edge.start,
                            edge.end,
                            (boundary_edge,),
                        )
                        second_active.remove(second_target)
                        second_active.extend(second_children)
                    relation_edges.append(boundary_edge)
                    continue
            _vertices, edges = _trace_vertices_and_edges(
                geometry,
                first_target,
                second_target,
                witnesses,
                closed=closed,
            )
            relation_edges.extend(edges)
            if closed:
                first_children = _fragment_with_closed_chain(geometry, first_target, edges)
                second_children = _fragment_with_closed_chain(geometry, second_target, edges)
            else:
                first_children = _fragment_with_edge_chain(
                    geometry,
                    first_target,
                    geometry.edges[edges[0]].start,
                    geometry.edges[edges[-1]].end,
                    edges,
                )
                second_children = _fragment_with_edge_chain(
                    geometry,
                    second_target,
                    geometry.edges[edges[0]].start,
                    geometry.edges[edges[-1]].end,
                    edges,
                )
            first_active.remove(first_target)
            first_active.extend(first_children)
            second_active.remove(second_target)
            second_active.extend(second_children)
        errors = geometry.validate_topology()
        if errors:
            raise GeometryError(
                "multi-component curved imprint produced invalid topology: "
                + "; ".join(errors)
            )
        # A component can already be a boundary edge of both participating
        # descendants.  Keep the first deterministic occurrence while
        # avoiding duplicate references in the public result.
        references = tuple(
            EntityRef("edge", edge_id)
            for edge_id in dict.fromkeys(relation_edges)
        )
        if not references:
            raise GeometryError("curved imprint produced no relation edges")
        return FaceIntersection(
            references[0],
            tuple(EntityRef("face", item) for item in sorted(first_active)),
            tuple(EntityRef("face", item) for item in sorted(second_active)),
            references,
        )


def _imprint_segment(
    geometry: GeometryModel,
    first_face: int,
    second_face: int,
    endpoints: tuple[np.ndarray, np.ndarray],
) -> FaceIntersection:
    with geometry.transaction():
        first_vertices = [_boundary_vertex(geometry, first_face, endpoint) for endpoint in endpoints]
        second_vertices = [_boundary_vertex(geometry, second_face, endpoint) for endpoint in endpoints]
        for old, new in zip(second_vertices, first_vertices):
            _merge_vertex(geometry, old, new)
        edge = geometry.add_line(*first_vertices)
        first_made = _fragment_with_edge(geometry, first_face, *first_vertices, edge)
        second_made = _fragment_with_edge(geometry, second_face, *first_vertices, edge)
        errors = geometry.validate_topology()
        if errors:
            raise GeometryError(
                "intersection imprint produced invalid topology: "
                + "; ".join(errors)
            )
        return FaceIntersection(
            EntityRef("edge", edge),
            tuple(EntityRef("face", item) for item in first_made),
            tuple(EntityRef("face", item) for item in second_made),
        )


def _axial_plane_cylinder_segment(
    geometry: GeometryModel,
    plane_face: int,
    cylinder_face: int,
) -> tuple[np.ndarray, np.ndarray]:
    plane = geometry.faces[plane_face].surface
    past = geometry._past_patch(cylinder_face)
    cylinder = geometry.faces[cylinder_face].surface if past is None else past[1].surface
    assert isinstance(plane, Plane) and isinstance(cylinder, Cylinder)
    if abs(float(plane.normal @ cylinder.axis)) > geometry.tolerance.angular:
        raise GeometryError(
            "topology imprint supports axial plane-cylinder lines and exactly "
            "transverse closed rings; use intersect_surfaces to query an "
            "oblique intersection"
        )
    candidates = []
    for curve in plane_cylinder(plane, cylinder):
        if curve.shape != (2,3):
            continue
        inside = True
        for face_id in (plane_face, cylinder_face):
            for point in curve:
                projected, uv, distance = geometry.project_to_face(face_id, point)
                scale = max(
                    _face_length_scale(geometry, plane_face),
                    _face_length_scale(geometry, cylinder_face),
                )
                if (
                    distance
                    > geometry.tolerance.effective_surface_residual(scale)
                    or not geometry.face_contains_uv(face_id, uv)
                ):
                    inside = False
                    break
            if not inside:
                break
        if inside:
            candidates.append((curve[0],curve[1]))
    if len(candidates) != 1:
        raise GeometryError(
            "the bounded plane/cylinder faces must share exactly one axial "
            f"intersection segment, found {len(candidates)}"
        )
    return candidates[0]


def _reverse_loop(loop: Sequence[OrientedEdge]) -> tuple[OrientedEdge, ...]:
    return tuple(
        OrientedEdge(item.edge, not item.forward) for item in reversed(loop)
    )


def _loop_signed_area(
    geometry: GeometryModel, face_id: int, loop: Sequence[OrientedEdge]
) -> float:
    points = np.asarray(
        [
            geometry.face_support_local_uv(
                face_id,
                geometry.vertex_position(geometry.oriented_start_vertex(item))
            )
            for item in loop
        ],
        dtype=float,
    )
    following = np.roll(points, -1, axis=0)
    return 0.5 * float(
        np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1])
    )


def _same_cylinder_band(
    candidate: Cylinder, reference: Cylinder, *, tolerance: float
) -> bool:
    scale = max(abs(reference.height), reference.radius, 1.0)
    return (
        float(np.linalg.norm(candidate.origin - reference.origin))
        <= tolerance * scale
        and float(np.linalg.norm(candidate.axis - reference.axis)) <= tolerance
        and float(
            np.linalg.norm(
                candidate.radial_direction - reference.radial_direction
            )
        )
        <= tolerance
        and abs(candidate.radius - reference.radius) <= tolerance * scale
        and abs(candidate.height - reference.height) <= tolerance * scale
    )


def _angular_distance(first: float, second: float) -> float:
    period = 2.0 * np.pi
    return abs((first - second + np.pi) % period - np.pi)


def _boundary_edge_at_point(
    geometry: GeometryModel, face_id: int, point: np.ndarray
) -> int:
    face = geometry.faces[face_id]
    ranked = []
    for item in face.loop:
        _candidate, _parameter, distance = geometry.closest_edge_point(
            item.edge, point
        )
        ranked.append((distance, item.edge))
    distance, edge_id = min(ranked)
    scale = _face_length_scale(geometry, face_id)
    if distance > geometry.tolerance.effective_surface_residual(scale):
        raise GeometryError(
            f"cylinder face {face_id} is not bounded by its surface patch"
        )
    return edge_id


def _transverse_cylinder_band(
    geometry: GeometryModel,
    plane_face: int,
    cylinder_face: int,
    *,
    tolerance: float | None = None,
    allow_boundary: bool = False,
) -> tuple[tuple[int, ...], float, np.ndarray]:
    """Preflight one complete conformal cylindrical band without mutation."""

    plane = geometry.faces[plane_face].surface
    reference = geometry.faces[cylinder_face].surface
    assert isinstance(plane, Plane) and isinstance(reference, Cylinder)
    scale = max(reference.radius, abs(reference.height), 1.0)
    length_tolerance = (
        geometry.tolerance.effective_length(scale)
        if tolerance is None
        else float(tolerance)
    )
    parameter_tolerance = geometry.tolerance.effective_parameter(
        max(abs(reference.height), reference.radius), scale
    )
    angular_tolerance = geometry.tolerance.angular
    alignment = abs(float(plane.normal @ reference.axis))
    if abs(alignment - 1.0) > angular_tolerance:
        raise GeometryError(
            "closed plane-cylinder imprint requires a transverse plane whose "
            "normal is parallel to the cylinder axis"
        )
    if reference.height <= 0.0:
        raise GeometryError(
            "closed plane-cylinder imprint currently requires positive "
            "cylinder height"
        )
    denominator = float(plane.normal @ reference.axis)
    axial = float(plane.normal @ (plane.origin - reference.origin)) / denominator
    fraction = axial / reference.height
    if allow_boundary:
        if (
            fraction < -parameter_tolerance
            or fraction > 1.0 + parameter_tolerance
        ):
            raise GeometryError(
                "the transverse plane lies outside the cylinder height"
            )
        if abs(fraction) <= parameter_tolerance:
            fraction = 0.0
        elif abs(fraction - 1.0) <= parameter_tolerance:
            fraction = 1.0
    elif not parameter_tolerance < fraction < 1.0 - parameter_tolerance:
        raise GeometryError(
            "the transverse plane must cut strictly inside the cylinder height"
        )

    candidates: list[tuple[float, int, Cylinder]] = []
    period = 2.0 * np.pi
    for face_id, face in geometry.faces.items():
        surface = face.surface
        if not isinstance(surface, Cylinder) or not _same_cylinder_band(
            surface, reference, tolerance=max(angular_tolerance, length_tolerance / scale)
        ):
            continue
        if face.holes:
            raise GeometryError(
                "closed plane-cylinder imprint requires cylinder faces "
                "without existing holes"
            )
        if not angular_tolerance < surface.sweep_angle < period - angular_tolerance:
            raise GeometryError(
                "closed plane-cylinder imprint requires open cylindrical "
                "patches with positive sweeps below 2*pi"
            )
        candidates.append((surface.start_angle % period, face_id, surface))
    candidates.sort(key=lambda item: (item[0], item[1]))
    if len(candidates) < 3:
        raise GeometryError(
            "a closed cylinder band needs at least three conformal surface patches"
        )
    if abs(sum(item[2].sweep_angle for item in candidates) - period) > angular_tolerance:
        raise GeometryError(
            "the selected cylinder face does not belong to one complete band"
        )
    for current, following in zip(candidates, candidates[1:] + candidates[:1]):
        end_angle = current[0] + current[2].sweep_angle
        if _angular_distance(end_angle, following[0]) > angular_tolerance:
            raise GeometryError(
                "the selected cylinder band has an angular gap or overlap"
            )
        current_end = current[2].evaluate(1.0, fraction)
        following_start = following[2].evaluate(0.0, fraction)
        if float(np.linalg.norm(current_end - following_start)) > length_tolerance:
            raise GeometryError("adjacent cylinder patches do not meet exactly")
        if _boundary_edge_at_point(
            geometry, current[1], current_end
        ) != _boundary_edge_at_point(geometry, following[1], following_start):
            raise GeometryError(
                "the cylinder band is geometrically coincident but not "
                "topologically conformal"
            )

    plane_data = geometry.faces[plane_face]
    if plane_data.holes:
        raise GeometryError(
            "closed plane-cylinder imprint currently requires a plane face "
            "without existing holes"
        )
    if any(
        not isinstance(geometry.edges[item.edge].curve, Straight)
        for item in plane_data.loop
    ):
        raise GeometryError(
            "closed plane-cylinder imprint currently requires a straight-edged "
            "plane boundary"
        )
    polygon = np.asarray(
        [
            plane.local_uv(
                geometry.vertex_position(geometry.oriented_start_vertex(item))
            )
            for item in plane_data.loop
        ],
        dtype=float,
    )
    turns = []
    for previous, current, following in zip(
        np.roll(polygon, 1, axis=0), polygon, np.roll(polygon, -1, axis=0)
    ):
        first = current - previous
        second = following - current
        cross = float(first[0] * second[1] - first[1] * second[0])
        if abs(cross) > angular_tolerance:
            turns.append(np.sign(cross))
    if not turns or min(turns) != max(turns):
        raise GeometryError(
            "closed plane-cylinder imprint currently requires a convex plane face"
        )
    centre = reference.origin + axial * reference.axis
    centre_uv = plane.local_uv(centre)
    if not geometry.face_contains_uv(plane_face, centre_uv):
        raise GeometryError("the cylinder axis does not pass inside the plane face")
    boundary_distance = min(
        geometry.closest_edge_point(item.edge, centre)[2]
        for item in plane_data.loop
    )
    if boundary_distance <= reference.radius + length_tolerance:
        raise GeometryError(
            "the complete intersection ring must lie strictly inside the plane face"
        )
    return tuple(item[1] for item in candidates), fraction, centre


def _transverse_ring_curve(
    geometry: GeometryModel, face_ids: Sequence[int], fraction: float
) -> np.ndarray:
    pieces = []
    for face_id in face_ids:
        surface = geometry.faces[face_id].surface
        assert isinstance(surface, Cylinder)
        points = np.asarray(
            [surface.evaluate(float(u), fraction) for u in np.linspace(0.0, 1.0, 17)]
        )
        pieces.append(points[:-1])
    return np.vstack((*pieces, pieces[0][0][None, :]))


def _cylinder_fragment_surface(
    surface: Cylinder, fraction: float, *, upper: bool
) -> Cylinder:
    return Cylinder(
        surface.origin + (fraction * surface.height * surface.axis if upper else 0.0),
        surface.axis,
        surface.radial_direction,
        surface.radius,
        surface.height * ((1.0 - fraction) if upper else fraction),
        surface.start_angle,
        surface.sweep_angle,
    )


def _fragment_cylinder_transverse(
    geometry: GeometryModel,
    face_id: int,
    start: int,
    end: int,
    edge_id: int,
    fraction: float,
) -> tuple[int, int]:
    from .operations import _split_loop  # internal topology primitive

    face = geometry.faces[face_id]
    surface = face.surface
    assert isinstance(surface, Cylinder)
    first_chain, second_chain = _split_loop(face, start, end, geometry)
    metadata, tags = dict(face.metadata), geometry.tags_for(face.ref)
    parameterization = face.parameterization
    attachment_snapshots = _capture_face_attachments(geometry, face_id)
    geometry._delete_entity("face", face_id)  # noqa: SLF001
    made = []
    for chain, oriented_ring in (
        (first_chain, OrientedEdge(edge_id, False)),
        (second_chain, OrientedEdge(edge_id, True)),
    ):
        loop = tuple(chain) + (oriented_ring,)
        corners = geometry._detect_corners(loop) if len(loop) >= 4 else None  # noqa: SLF001
        identifier = geometry.add_face_from_loop(loop, corners)
        axial_values = [
            float(
                (
                    geometry.vertex_position(geometry.oriented_start_vertex(item))
                    - surface.origin
                )
                @ surface.axis
            )
            / surface.height
            for item in chain
        ]
        geometry._put_entity(  # noqa: SLF001
            "face",
            replace(
                geometry.faces[identifier],
                metadata=dict(metadata),
                surface=_cylinder_fragment_surface(
                    surface,
                    fraction,
                    upper=float(np.mean(axial_values)) > fraction,
                ),
                parameterization=parameterization,
            ),
        )
        geometry.tag(EntityRef("face", identifier), *tags)
        made.append(identifier)
    _remap_face_attachments(geometry, face, made, attachment_snapshots)
    geometry.record_replacement(
        EntityRef("face", face_id),
        tuple(EntityRef("face", item) for item in made),
    )
    return made[0], made[1]


def _fragment_plane_with_ring(
    geometry: GeometryModel, plane_face: int, edge_ids: Sequence[int]
) -> tuple[int, int]:
    face = geometry.faces[plane_face]
    surface = face.surface
    assert isinstance(surface, Plane)
    metadata, tags = dict(face.metadata), geometry.tags_for(face.ref)
    parameterization = face.parameterization
    outer_loop, corners = face.loop, face.corners
    ring_loop = tuple(OrientedEdge(edge_id, True) for edge_id in edge_ids)
    if _loop_signed_area(geometry, plane_face, outer_loop) * _loop_signed_area(
        geometry, plane_face, ring_loop
    ) < 0.0:
        ring_loop = _reverse_loop(ring_loop)
    attachment_snapshots = _capture_face_attachments(geometry, plane_face)
    geometry._delete_entity("face", plane_face)  # noqa: SLF001
    annulus = geometry.add_face_from_loop(outer_loop, corners, surface=surface)
    geometry._put_entity(  # noqa: SLF001
        "face",
        replace(
            geometry.faces[annulus],
            holes=(_reverse_loop(ring_loop),),
            metadata=dict(metadata),
            parameterization=parameterization,
        ),
    )
    disk = geometry.add_face_from_loop(ring_loop, surface=surface)
    geometry._put_entity(  # noqa: SLF001
        "face",
        replace(
            geometry.faces[disk],
            metadata=dict(metadata),
            parameterization=parameterization,
        ),
    )
    for identifier in (annulus, disk):
        geometry.tag(EntityRef("face", identifier), *tags)
    _remap_face_attachments(
        geometry, face, (annulus, disk), attachment_snapshots
    )
    geometry.record_replacement(
        EntityRef("face", plane_face),
        (EntityRef("face", annulus), EntityRef("face", disk)),
    )
    return annulus, disk


def _imprint_transverse_plane_cylinder(
    geometry: GeometryModel,
    plane_face: int,
    cylinder_face: int,
    *,
    fragment: bool,
) -> FaceIntersection | np.ndarray:
    face_ids, fraction, _centre = _transverse_cylinder_band(
        geometry, plane_face, cylinder_face, allow_boundary=True
    )
    if not fragment:
        return _transverse_ring_curve(geometry, face_ids, fraction)

    with geometry.transaction():
        if fraction in (0.0, 1.0):
            edges = [
                _boundary_edge_at_point(
                    geometry,
                    face_id,
                    geometry.faces[face_id].surface.evaluate(0.5, fraction),
                )
                for face_id in face_ids
            ]
            vertices = [
                (geometry.edges[edge_id].start, geometry.edges[edge_id].end)
                for edge_id in edges
            ]
            for current, following in zip(vertices, vertices[1:] + vertices[:1]):
                if current[1] != following[0]:
                    raise GeometryError(
                        "the existing cylinder ring is not a continuous topology loop"
                    )
            plane_faces = _fragment_plane_with_ring(geometry, plane_face, edges)
            errors = geometry.validate_topology()
            if errors:
                raise GeometryError(
                    "existing plane-cylinder ring imprint produced invalid topology: "
                    + "; ".join(errors)
                )
            references = tuple(EntityRef("edge", edge_id) for edge_id in edges)
            return FaceIntersection(
                references[0],
                tuple(EntityRef("face", item) for item in plane_faces),
                tuple(EntityRef("face", item) for item in face_ids),
                references,
            )

        vertices: list[tuple[int, int]] = []
        edges = []
        for face_id in face_ids:
            surface = geometry.faces[face_id].surface
            assert isinstance(surface, Cylinder)
            start = _boundary_vertex(
                geometry, face_id, surface.evaluate(0.0, fraction)
            )
            end = _boundary_vertex(
                geometry, face_id, surface.evaluate(1.0, fraction)
            )
            via = geometry.add_point(*surface.evaluate(0.5, fraction))
            edge_id = geometry.add_arc(start, via, end)
            vertices.append((start, end))
            edges.append(edge_id)
        for current, following in zip(vertices, vertices[1:] + vertices[:1]):
            if current[1] != following[0]:
                raise GeometryError(
                    "the imprinted cylinder ring is not a continuous topology loop"
                )
        cylinder_faces = []
        for face_id, (start, end), edge_id in zip(face_ids, vertices, edges):
            cylinder_faces.extend(
                _fragment_cylinder_transverse(
                    geometry, face_id, start, end, edge_id, fraction
                )
            )
        plane_faces = _fragment_plane_with_ring(geometry, plane_face, edges)
        errors = geometry.validate_topology()
        if errors:
            raise GeometryError(
                "closed plane-cylinder imprint produced invalid topology: "
                + "; ".join(errors)
            )
        references = tuple(EntityRef("edge", edge_id) for edge_id in edges)
        return FaceIntersection(
            references[0],
            tuple(EntityRef("face", item) for item in plane_faces),
            tuple(EntityRef("face", item) for item in cylinder_faces),
            references,
        )


def intersect_faces(
    geometry: GeometryModel,
    first_face: int,
    second_face: int,
    *,
    fragment: bool = True,
    policy: MutationPolicy | str | None = None,
) -> FaceIntersection | tuple[np.ndarray, np.ndarray] | np.ndarray:
    """Compatibility adapter over the query/plan/apply workflow.

    New code should call those stages directly.  ``fragment=False`` keeps the
    historical array/endpoint return shape while using the same trim-aware
    typed query and therefore never collapses concave or holed material to one
    artificial min/max interval.
    """

    if first_face == second_face:
        raise GeometryError("two distinct faces are required")
    result = query_intersection(
        geometry,
        geometry.handle("face", int(first_face)),
        geometry.handle("face", int(second_face)),
    )
    if not result.classified:
        raise GeometryError(
            "face intersection is not qualified: " + "; ".join(result.diagnostics)
        )
    if not fragment:
        if result.kind is IntersectionKind.DISJOINT:
            raise GeometryError("faces do not intersect")
        first_surface = geometry.faces[first_face].surface
        second_surface = geometry.faces[second_face].surface
        if (
            isinstance(first_surface, Plane)
            and isinstance(second_surface, Cylinder)
            and abs(abs(float(first_surface.normal @ second_surface.axis)) - 1.0)
            <= geometry.tolerance.angular
        ):
            return _transverse_ring_curve(
                geometry,
                *_transverse_cylinder_band(
                    geometry, first_face, second_face
                )[:2],
            )
        if (
            isinstance(first_surface, Cylinder)
            and isinstance(second_surface, Plane)
            and abs(abs(float(second_surface.normal @ first_surface.axis)) - 1.0)
            <= geometry.tolerance.angular
        ):
            face_ids, fraction, _centre = _transverse_cylinder_band(
                geometry, second_face, first_face
            )
            return _transverse_ring_curve(geometry, face_ids, fraction)
        if len(result.components) != 1 or len(result.components[0].witnesses) < 2:
            raise GeometryError(
                "legacy face query cannot represent multiple intersection components; "
                "use query_intersection"
            )
        return (
            np.asarray(result.components[0].witnesses[0], dtype=float),
            np.asarray(result.components[0].witnesses[-1], dtype=float),
        )
    if policy is None:
        raise GeometryError(
            "topology-changing face intersection requires an explicit mutation policy"
        )
    normalized = _normalize_intersection_policy(policy)
    policy_value = _policy_name(normalized)
    if policy_value == "reject":
        raise GeometryError("intersection mutation rejected by policy")
    if policy_value in (
        "keep_separate_part",
        "keep_disconnected",
        "contact_only",
    ):
        return intersect_faces(
            geometry, first_face, second_face, fragment=False
        )
    if policy_value != "imprint":
        raise GeometryError(
            f"{policy_value} is not qualified for face imprinting"
        )
    plan = plan_imprint(geometry, result, policy=policy)
    application = apply_imprint(geometry, plan, policy=policy)
    if application.face_intersection is None:
        raise GeometryError("face imprint did not produce shared topology")
    return application.face_intersection


# ---------------------------------------------------------------------------
# Qualified public query / plan / apply workflow
# ---------------------------------------------------------------------------


def _normalize_operand(
    geometry: GeometryModel,
    value: EntityHandle | EntityRef | tuple[str, int] | int,
) -> EntityHandle:
    if isinstance(value, EntityHandle):
        resolution = geometry.resolve_handle(value)
        if resolution.status is ResolutionStatus.ACTIVE:
            return value
        if resolution.status is ResolutionStatus.REPLACED and len(resolution.resolved) == 1:
            return resolution.resolved[0]
        raise GeometryError(
            f"intersection operand {value} is not one active entity: "
            f"{resolution.status.value}"
        )
    if isinstance(value, EntityRef):
        return geometry.handle(
            validate_entity_kind(value.kind),
            validate_local_id(value.id, name="intersection operand ID"),
        )
    if isinstance(value, tuple) and len(value) == 2:
        return geometry.handle(
            validate_entity_kind(value[0]),
            validate_local_id(value[1], name="intersection operand ID"),
        )
    try:
        identifier = validate_local_id(value, name="intersection face ID")
    except GeometryError as error:
        raise GeometryError(
            "intersection operands must be handles, local refs, keys, or "
            "positive integer face IDs"
        ) from error
    # Compatibility with the historical face/face API.  New cross-kind
    # callers should always pass handles, which cannot be ambiguous.
    return geometry.handle("face", identifier)


def _qualified_result(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    kind: IntersectionKind,
    components: Sequence[IntersectionComponent] = (),
    *,
    diagnostics: Sequence[str] = (),
    dimension: IntersectionDimension | None = None,
    tolerance_used: float | None = None,
) -> IntersectionResult:
    return IntersectionResult(
        kind,
        tuple(components),
        tuple(diagnostics),
        dimension,
        first,
        second,
        geometry.tolerance.length if tolerance_used is None else tolerance_used,
    )


def _face_polygon_in_plane(
    geometry: GeometryModel,
    face_id: int,
    plane: Plane,
):
    try:
        from shapely.geometry import Polygon
    except ImportError:  # pragma: no cover - optional dependency
        return None
    face = geometry.faces[face_id]
    if any(
        not isinstance(geometry.edges[item.edge].curve, Straight)
        for loop in (face.loop,) + face.holes
        for item in loop
    ):
        raise GeometryError("curved planar trim overlay is unsupported")

    def points(loop: Sequence[OrientedEdge]) -> list[tuple[float, float]]:
        return [
            tuple(
                float(item)
                for item in plane.local_uv(
                    geometry.vertex_position(geometry.oriented_start_vertex(edge_use))
                )
            )
            for edge_use in loop
        ]

    return Polygon(points(face.loop), [points(loop) for loop in face.holes])


def _overlay_components(
    value,
    first_plane: Plane,
    second_plane: Plane,
    first: EntityHandle,
    second: EntityHandle,
) -> tuple[IntersectionComponent, ...]:
    components: list[IntersectionComponent] = []

    def collect(item) -> None:
        if item.is_empty:
            return
        geometry_type = item.geom_type
        if geometry_type == "Polygon":
            coordinates = tuple(item.exterior.coords)[:-1]
        elif geometry_type == "LineString":
            coordinates = tuple(item.coords)
        elif geometry_type == "Point":
            coordinates = (tuple(item.coords)[0],)
        else:
            for child in getattr(item, "geoms", ()):  # deterministic backend order
                collect(child)
            return
        if not coordinates:
            return
        witnesses = tuple(
            tuple(
                float(component)
                for component in first_plane.evaluate(float(uv[0]), float(uv[1]))
            )
            for uv in coordinates
        )
        second_parameters = tuple(
            tuple(
                float(component)
                for component in second_plane.local_uv(np.asarray(point, dtype=float))
            )
            for point in witnesses
        )
        components.append(
            IntersectionComponent(
                witnesses,
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter=(float(coordinates[0][0]), float(coordinates[0][1])),
                second_parameter=second_parameters[0],
                first_parameter_path=tuple(
                    (float(uv[0]), float(uv[1])) for uv in coordinates
                ),
                second_parameter_path=second_parameters,
                first_subparent=first,
                second_subparent=second,
            )
        )

    collect(value)
    components.sort(key=lambda item: (item.witnesses[0], len(item.witnesses)))
    return tuple(components)


def _whole_boundary_contact(
    geometry: GeometryModel, first: EntityHandle, second: EntityHandle, first_plane: Plane, second_plane: Plane,
    polygons, components: tuple[IntersectionComponent, ...], overlaps: bool, tolerance: float,
) -> tuple[tuple[IntersectionComponent, ...], bool] | None:
    """All of the contact of two coplanar faces and whether that has a line, or None if ``components`` has it already."""
    loops = [
        [
            [geometry.vertices[geometry.oriented_start_vertex(item)].position for item in loop]
            for loop in (geometry.faces[handle.id].loop,) + geometry.faces[handle.id].holes
        ]
        for handle in (first, second)
    ]
    # A contact is within the tolerance of each face, and a line of it is longer than both: an arrangement has the
    # tolerance of its own face, by its real size. That of the pair is not less, and counts a small face as 1 m.
    strict = shortest = tolerance
    if tolerance > geometry.tolerance.length:
        extents = [canonical_extent(*([pick(values) for values in zip(*(point for loop in region for point in loop))]
                                      for pick in (min, max))) for region in loops]
        strict, shortest = sorted(geometry.tolerance.effective_length(extent) for extent in extents)
    if components:
        axes = [tuple(map(float, vector)) for vector in (first_plane.origin, first_plane.u_vector, first_plane.v_vector)]

        def moved(point, uv):
            """Whether the chart moves a stored point along the plane by more than the tolerance when it gives it back."""
            off = [o + uv[0] * a + uv[1] * b - value for value, o, a, b in zip(point, *axes)]
            if math.hypot(*off) <= strict:
                return False
            normal = first_plane.normal.tolist()
            height = sum(map(operator.mul, off, normal))
            return math.hypot(*(value - height * n for value, n in zip(off, normal))) > strict

        from shapely import get_coordinates

        chart = iter(get_coordinates(polygons).tolist())
        closed = [point for region in loops for loop in region for point in (*loop, loop[0])]
        if any(map(moved, closed, chart)):
            # The chart is so skewed that the overlay is of other outlines than the stored ones: it is not used.
            found = coplanar_contacts(*loops, first_plane, strict, shortest=shortest) or ((), ())
        else:
            found = coplanar_contacts(
                *loops, first_plane, strict, [component.witnesses for component in components], overlaps, shortest
            )
    else:
        found = coplanar_contacts(*loops, first_plane, strict, shortest=shortest)
    if found is None:
        return None
    lines, points = found
    rings = [(polygon.exterior, *polygon.interiors) for polygon in polygons]
    made = []
    for names in (*lines, *((name,) for name in points)):
        witnesses = tuple(tuple(map(float, loops[side][loop][index])) for side, loop, index in names)
        path = tuple(tuple(map(float, rings[side][loop].coords[index][:2])) for side, loop, index in names)
        other = tuple(tuple(map(float, second_plane.local_uv(np.asarray(point)))) for point in witnesses)
        residual = max(math.dist(point, support.evaluate(*uv).tolist())
                       for support, uvs in ((first_plane, path), (second_plane, other)) for point, uv in zip(witnesses, uvs))
        made.append(IntersectionComponent(
            witnesses, IntersectionQuality.VERIFIED_APPROXIMATE, first_parameter=path[0], second_parameter=other[0],
            max_residual=residual,
            first_parameter_path=path, second_parameter_path=other, first_subparent=first, second_subparent=second,
        ))
    made.sort(key=lambda item: (item.witnesses[0], len(item.witnesses)))
    return tuple(made), bool(lines)


def _query_planar_faces(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    first_plane: Plane,
    second_plane: Plane,
) -> IntersectionResult:
    scale = max(
        _face_length_scale(geometry, first.id),
        _face_length_scale(geometry, second.id),
    )
    tolerance = geometry.tolerance.effective_length(scale)
    supports = qualified_plane_plane(
        first_plane,
        second_plane,
        policy=geometry.tolerance,
        characteristic_length=scale,
    )
    if supports.kind is IntersectionKind.DISJOINT:
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.DISJOINT,
            diagnostics=("parallel_face_supports",),
            tolerance_used=tolerance,
        )
    if supports.kind is IntersectionKind.COINCIDENT:
        try:
            first_polygon = _face_polygon_in_plane(
                geometry, first.id, first_plane
            )
            second_polygon = _face_polygon_in_plane(
                geometry, second.id, first_plane
            )
        except GeometryError as error:
            return _qualified_result(
                geometry,
                first,
                second,
                IntersectionKind.UNSUPPORTED,
                diagnostics=(str(error),),
                tolerance_used=tolerance,
            )
        if first_polygon is None or second_polygon is None:
            return _qualified_result(
                geometry,
                first,
                second,
                IntersectionKind.CAPABILITY_MISSING,
                diagnostics=("planar_backend_unavailable",),
                tolerance_used=tolerance,
            )
        if (
            first_polygon.is_empty
            or second_polygon.is_empty
            or not first_polygon.is_valid
            or not second_polygon.is_valid
        ):
            return _qualified_result(
                geometry,
                first,
                second,
                IntersectionKind.UNCLASSIFIED,
                diagnostics=("invalid_planar_face_polygon",),
                tolerance_used=tolerance,
            )
        overlap = first_polygon.intersection(second_polygon)
        components = _overlay_components(
            overlap, first_plane, second_plane, first, second
        )
        area_tolerance = geometry.tolerance.effective_area(scale)
        line = None
        if float(overlap.area) <= area_tolerance:
            # Edges that touch are apart, or overlap in a sliver, by the rounding of their points. The overlay has no
            # tolerance, so it can have a part of the contact only, or nothing (docs/coplanar-boundary-contact.md).
            try:
                whole = _whole_boundary_contact(
                    geometry, first, second, first_plane, second_plane, (first_polygon, second_polygon), components,
                    bool(overlap.area), tolerance,
                )
            except GeometryError as error:
                return _qualified_result(
                    geometry,
                    first,
                    second,
                    IntersectionKind.UNCLASSIFIED,
                    diagnostics=(str(error),),
                    tolerance_used=tolerance,
                )
            if whole is not None:
                components, line = whole
        if not components:
            return _qualified_result(
                geometry,
                first,
                second,
                IntersectionKind.DISJOINT,
                diagnostics=("coplanar_faces_disjoint",),
                tolerance_used=tolerance,
            )
        if float(overlap.area) > area_tolerance:
            symmetric_area = float(first_polygon.symmetric_difference(second_polygon).area)
            first_remainder = float(first_polygon.difference(second_polygon).area)
            second_remainder = float(second_polygon.difference(first_polygon).area)
            if symmetric_area <= area_tolerance:
                kind = IntersectionKind.COINCIDENT
            elif first_remainder <= area_tolerance or second_remainder <= area_tolerance:
                kind = IntersectionKind.CONTAINED
            else:
                kind = IntersectionKind.OVERLAP_REGION
            return _qualified_result(
                geometry,
                first,
                second,
                kind,
                components,
                diagnostics=("coplanar_face_overlay",),
                dimension=IntersectionDimension.REGION,
                tolerance_used=tolerance,
            )
        length = float(getattr(overlap, "length", 0.0))
        if length > tolerance if line is None else line:
            return _qualified_result(
                geometry,
                first,
                second,
                IntersectionKind.OVERLAP_CURVE,
                components,
                diagnostics=("coplanar_boundary_overlap",),
                dimension=IntersectionDimension.CURVE,
                tolerance_used=tolerance,
            )
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.TOUCH_POINT,
            components,
            diagnostics=("coplanar_point_touch",),
            tolerance_used=tolerance,
        )
    if supports.kind is not IntersectionKind.CROSS or not supports.components:
        return _qualified_result(
            geometry,
            first,
            second,
            supports.kind,
            diagnostics=supports.diagnostics,
            tolerance_used=tolerance,
        )

    support_component = supports.components[0]
    point = np.asarray(support_component.witnesses[0], dtype=float)
    direction = np.asarray(support_component.direction, dtype=float)
    # Decisions (robust-predicate slice R1a): the support line is the exact
    # intersection line of the two plane records (generated-curve definition),
    # each face is clipped against it exactly, and every interval comparison
    # with the tolerance is exact. The rounded witness and unit direction of
    # the support predicate only define the reported line parameters.
    first_exact, _ = _exact_face_support(geometry, first.id, first_plane)
    second_exact, second_report = _exact_face_support(geometry, second.id, second_plane)
    line = plane_plane_line(first_exact, second_exact)
    if line is None:
        return _qualified_result(
            geometry, first, second, IntersectionKind.UNCLASSIFIED,
            diagnostics=("crossing_planes_exactly_parallel",), tolerance_used=tolerance,
        )
    clips = []
    for handle, exact_plane in ((first, first_exact), (second, second_exact)):
        clip = _exact_face_clip(geometry, handle.id, exact_plane, line)
        if isinstance(clip, IntersectionResult):
            return _qualified_result(
                geometry, first, second, clip.kind, diagnostics=clip.diagnostics, tolerance_used=tolerance,
            )
        clips.append(clip)
    (first_intervals, first_points), (second_intervals, second_points) = clips
    speed2 = line.squared_speed()
    tolerance2 = exact(tolerance) ** 2
    witness_exact, unit_exact = exact_vector(point), exact_vector(direction)
    base = exact_dot(_exact_sub(line.anchor, witness_exact), unit_exact)
    rate = exact_dot(line.direction, unit_exact)

    def reported(parameter) -> float:
        return float(base + parameter * rate)

    def gap_exceeds(difference) -> bool:
        """``difference * |direction| > tolerance`` exactly (difference in line parameter units)."""
        return difference > 0 and difference * difference * speed2 > tolerance2

    def exact_within(difference) -> bool:
        """``|difference| * |direction| <= tolerance`` exactly."""
        return difference * difference * speed2 <= tolerance2

    intersections: list[IntersectionComponent] = []
    touches: list[IntersectionComponent] = []
    touch_parameters: list = []

    def append_touch(parameter) -> None:
        if any(exact_within(parameter - existing) for existing in touch_parameters):
            return
        touch_parameters.append(parameter)
        witness = line.at(parameter)
        touches.append(
            IntersectionComponent(
                (to_float(witness),),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter=(reported(parameter),),
                second_parameter=to_float(second_report.uv(witness)),
                first_subparent=first,
                second_subparent=second,
            )
        )

    for first_lower, first_upper in first_intervals:
        for second_lower, second_upper in second_intervals:
            lower, upper = max(first_lower, second_lower), min(first_upper, second_upper)
            if gap_exceeds(lower - upper):
                continue
            if not gap_exceeds(upper - lower):
                append_touch((lower + upper) / 2)
                continue
            ends = (lower, upper) if rate > 0 else (upper, lower)      # increasing reported parameter
            witnesses = tuple(line.at(end) for end in ends)
            parameters = tuple(reported(end) for end in ends)
            intersections.append(
                IntersectionComponent(
                    tuple(to_float(witness) for witness in witnesses),
                    IntersectionQuality.VERIFIED_APPROXIMATE,
                    first_parameter_range=IntersectionParameterRange(*parameters),
                    first_parameter_path=tuple((value,) for value in parameters),
                    second_parameter_path=tuple(to_float(second_report.uv(witness)) for witness in witnesses),
                    direction=tuple(float(item) for item in direction),
                    first_subparent=first,
                    second_subparent=second,
                )
            )
    for parameter in first_points:
        if any(not gap_exceeds(lower - parameter) and not gap_exceeds(parameter - upper)
               for lower, upper in second_intervals) or any(exact_within(parameter - other) for other in second_points):
            append_touch(parameter)
    for parameter in second_points:
        if any(not gap_exceeds(lower - parameter) and not gap_exceeds(parameter - upper)
               for lower, upper in first_intervals):
            append_touch(parameter)
    if intersections:
        intersections.sort(key=lambda item: item.first_parameter_range.lower)  # type: ignore[union-attr]  # coordinate-only: output order of exactly separated intervals
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.CROSS,
            intersections,
            diagnostics=("bounded_face_crossing",),
            dimension=IntersectionDimension.CURVE,
            tolerance_used=tolerance,
        )
    if touches:
        touches.sort(key=lambda item: item.witnesses)  # coordinate-only: output order of exactly separated touch points
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.TOUCH_POINT,
            touches,
            diagnostics=("bounded_face_touch",),
            tolerance_used=tolerance,
        )
    return _qualified_result(
        geometry,
        first,
        second,
        IntersectionKind.DISJOINT,
        diagnostics=("face_material_intervals_disjoint",),
        tolerance_used=tolerance,
    )


def _curve_definition_points(
    geometry: GeometryModel, edge_id: int
) -> tuple[np.ndarray, ...]:
    edge = geometry.edges[edge_id]
    vertex_ids = [edge.start]
    if isinstance(edge.curve, Arc):
        vertex_ids.append(edge.curve.via_vertex)
    elif isinstance(edge.curve, Spline):
        vertex_ids.extend(edge.curve.control_vertices)
    vertex_ids.append(edge.end)
    return tuple(geometry.vertex_position(vertex_id) for vertex_id in vertex_ids)


def _angle_on_arc_sweep(angle: float, sweep: float, angular_tolerance: float) -> bool:
    for offset in range(-2, 3):
        candidate = angle + offset * 2.0 * np.pi
        if sweep >= 0.0:
            if -angular_tolerance <= candidate <= sweep + angular_tolerance:
                return True
        elif sweep - angular_tolerance <= candidate <= angular_tolerance:
            return True
    return False


def _certified_curve_inside_convex_support(
    geometry: GeometryModel,
    support_face_id: int,
    edge_id: int,
    *,
    tolerance: float,
) -> tuple[bool, str]:
    """Certify a complete existing curve strictly inside a planar face.

    Straight segments and Bezier curves use their defining-point convex hull;
    circular arcs use analytical half-space extrema over their actual sweep.
    The certificate is deliberately sufficient rather than permissive, and no
    sampled curve is ever promoted into persistent topology.
    """

    face = geometry.faces[support_face_id]
    surface = face.surface
    if not isinstance(surface, Plane):
        return False, "boundary_curve_support_requires_plane"
    if face.holes:
        return False, "boundary_curve_support_holes_are_unsupported"
    if len(face.loop) < 3 or any(
        not isinstance(geometry.edges[item.edge].curve, Straight)
        for item in face.loop
    ):
        return False, "boundary_curve_support_requires_straight_convex_trim"

    boundary = np.asarray(
        [
            surface.local_uv(
                geometry.vertex_position(geometry.oriented_start_vertex(item))
            )
            for item in face.loop
        ],
        dtype=float,
    )
    vectors = np.roll(boundary, -1, axis=0) - boundary
    lengths = np.linalg.norm(vectors, axis=1)
    if np.any(lengths <= tolerance):
        return False, "boundary_curve_support_has_degenerate_trim"
    area_twice = float(
        np.sum(
            boundary[:, 0] * np.roll(boundary[:, 1], -1)
            - boundary[:, 1] * np.roll(boundary[:, 0], -1)
        )
    )
    area_tolerance = geometry.tolerance.effective_area(
        _face_length_scale(geometry, support_face_id)
    )
    if abs(area_twice) <= area_tolerance:
        return False, "boundary_curve_support_has_degenerate_trim"
    orientation = 1.0 if area_twice > 0.0 else -1.0
    turns = orientation * np.asarray(
        [
            vectors[index, 0] * vectors[(index + 1) % len(vectors), 1]
            - vectors[index, 1] * vectors[(index + 1) % len(vectors), 0]
            for index in range(len(vectors))
        ],
        dtype=float,
    )
    if np.any(turns < -area_tolerance):
        return False, "boundary_curve_support_must_be_convex"
    inward = orientation * np.column_stack((-vectors[:, 1], vectors[:, 0]))
    inward /= lengths[:, None]

    definition_points = _curve_definition_points(geometry, edge_id)
    residual_tolerance = geometry.tolerance.effective_surface_residual(
        _face_length_scale(geometry, support_face_id)
    )
    if any(
        abs(float((point - surface.origin) @ surface.normal)) > residual_tolerance
        for point in definition_points
    ):
        return False, "boundary_curve_is_not_coplanar_with_support"

    edge = geometry.edges[edge_id]
    if isinstance(edge.curve, Arc):
        frame = arc_frame(
            definition_points[0], definition_points[1], definition_points[2]
        )
        center_uv = np.asarray(surface.local_uv(frame.center), dtype=float)
        e1_uv = (
            np.asarray(surface.local_uv(frame.center + frame.e1), dtype=float)
            - center_uv
        )
        e2_uv = (
            np.asarray(surface.local_uv(frame.center + frame.e2), dtype=float)
            - center_uv
        )
        for origin, normal in zip(boundary, inward):
            constant = float(normal @ (center_uv - origin))
            cosine = float(frame.radius * (normal @ e1_uv))
            sine = float(frame.radius * (normal @ e2_uv))
            angles = [0.0, frame.sweep]
            minimum_angle = float(np.arctan2(sine, cosine) + np.pi)
            for offset in range(-2, 3):
                candidate = minimum_angle + offset * 2.0 * np.pi
                if _angle_on_arc_sweep(
                    candidate, frame.sweep, geometry.tolerance.angular
                ):
                    angles.append(candidate)
            minimum = min(
                constant + cosine * np.cos(angle) + sine * np.sin(angle)
                for angle in angles
            )
            if minimum <= tolerance:
                return False, "boundary_curve_touches_or_leaves_support_trim"
        return True, "arc_sweep_halfspace_certificate"

    definition_uv = np.asarray(
        [surface.local_uv(point) for point in definition_points], dtype=float
    )
    margins = np.asarray(
        [
            inward[index] @ (definition_uv - boundary[index]).T
            for index in range(len(boundary))
        ]
    )
    if np.any(margins <= tolerance):
        return False, "boundary_curve_control_hull_touches_or_leaves_support_trim"
    certificate = (
        "bezier_control_hull_certificate"
        if isinstance(edge.curve, Spline)
        else "straight_endpoint_certificate"
    )
    return True, certificate


def _boundary_curve_component(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    *,
    plane_face_id: int,
    edge_id: int,
    first_is_plane: bool,
) -> IntersectionComponent:
    edge = geometry.edges[edge_id]
    endpoints = tuple(
        tuple(float(value) for value in geometry.vertex_position(vertex_id))
        for vertex_id in (edge.start, edge.end)
    )
    plane = geometry.faces[plane_face_id].surface
    assert isinstance(plane, Plane)
    plane_path = tuple(
        tuple(float(value) for value in plane.local_uv(point)) for point in endpoints
    )
    edge_path = ((0.0,), (1.0,))
    edge_handle = geometry.handle("edge", edge_id)
    return IntersectionComponent(
        endpoints,
        IntersectionQuality.EXACT,
        first_parameter_path=plane_path if first_is_plane else edge_path,
        second_parameter_path=edge_path if first_is_plane else plane_path,
        first_subparent=first if first_is_plane else edge_handle,
        second_subparent=edge_handle if first_is_plane else second,
    )


def _r4_range_refused(result: IntersectionResult) -> bool:
    """A stored-support refusal of the planar boundary shortcut is final (decision 99): no fallback decides."""
    return any(diagnostic.startswith("r4_face_pair_refused:") for diagnostic in result.diagnostics)


def _query_planar_support_boundary_curve(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    *,
    plane_face_id: int,
    curved_face_id: int,
    first_is_plane: bool,
) -> IntersectionResult:
    scale = max(
        _face_length_scale(geometry, plane_face_id),
        _face_length_scale(geometry, curved_face_id),
    )
    tolerance = geometry.tolerance.effective_length(scale)
    plane_edges = {
        item.edge
        for loop in (geometry.faces[plane_face_id].loop,)
        + geometry.faces[plane_face_id].holes
        for item in loop
    }
    curved_edges = tuple(
        sorted(
            {
                item.edge
                for loop in (geometry.faces[curved_face_id].loop,)
                + geometry.faces[curved_face_id].holes
                for item in loop
            }
        )
    )
    shared = tuple(edge_id for edge_id in curved_edges if edge_id in plane_edges)
    if len(shared) == 1:
        component = _boundary_curve_component(
            geometry,
            first,
            second,
            plane_face_id=plane_face_id,
            edge_id=shared[0],
            first_is_plane=first_is_plane,
        )
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.OVERLAP_CURVE,
            (component,),
            diagnostics=("existing_shared_boundary_curve",),
            dimension=IntersectionDimension.CURVE,
            tolerance_used=tolerance,
        )
    if len(shared) > 1:
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.UNSUPPORTED,
            diagnostics=("multiple_shared_boundary_curves_are_unsupported",),
            tolerance_used=tolerance,
        )

    certified: list[tuple[int, str]] = []
    rejections: list[str] = []
    for edge_id in curved_edges:
        accepted, diagnostic = _certified_curve_inside_convex_support(
            geometry,
            plane_face_id,
            edge_id,
            tolerance=tolerance,
        )
        if accepted:
            certified.append((edge_id, diagnostic))
        else:
            rejections.append(f"edge_{edge_id}:{diagnostic}")
    if len(certified) != 1:
        diagnostic = (
            "multiple_complete_boundary_curves_on_planar_support"
            if len(certified) > 1
            else "no_complete_boundary_curve_on_planar_support"
        )
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.UNSUPPORTED,
            diagnostics=(diagnostic, *rejections),
            tolerance_used=tolerance,
        )
    edge_id, certificate = certified[0]
    from .r4_trim_membership import require_supported_input, trim_membership_enabled
    if trim_membership_enabled() and type(geometry.faces[curved_face_id].surface) in (Cylinder, Cone):
        # A certified boundary curve is a geometric decision about the stored support (decision 99).
        try:
            require_supported_input(geometry, curved_face_id)
        except GeometryError as error:
            return _qualified_result(geometry, first, second, IntersectionKind.UNCLASSIFIED,
                                     diagnostics=(f"r4_face_pair_refused:{error}",), tolerance_used=tolerance)
    component = _boundary_curve_component(
        geometry,
        first,
        second,
        plane_face_id=plane_face_id,
        edge_id=edge_id,
        first_is_plane=first_is_plane,
    )
    return _qualified_result(
        geometry,
        first,
        second,
        IntersectionKind.CONTAINED,
        (component,),
        diagnostics=(
            "certified_nonplanar_boundary_curve_on_planar_support",
            certificate,
            f"boundary_edge:{edge_id}",
        ),
        dimension=IntersectionDimension.CURVE,
        tolerance_used=tolerance,
    )


def _query_plane_cylinder_faces(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    plane_face: int,
    cylinder_face: int,
    *,
    first_is_plane: bool,
    plane: Plane | None = None,
) -> IntersectionResult:
    if plane is None:
        candidate = geometry.faces[plane_face].surface
        plane = candidate if isinstance(candidate, Plane) else None
    cylinder = geometry.faces[cylinder_face].surface
    assert plane is not None and isinstance(cylinder, Cylinder)
    scale = max(
        _face_length_scale(geometry, plane_face),
        _face_length_scale(geometry, cylinder_face),
    )
    tolerance = geometry.tolerance.effective_surface_residual(scale)
    raw_curves = plane_cylinder(plane, cylinder, samples=257)
    components: list[IntersectionComponent] = []
    for raw_curve in raw_curves:
        points = np.asarray(raw_curve, dtype=float)
        if points.ndim != 2 or points.shape[1:] != (3,) or len(points) == 0:
            continue
        material: list[np.ndarray] = []
        for point in points:
            keep = True
            for face_id in (plane_face, cylinder_face):
                _projected, uv, distance = geometry.project_to_face(face_id, point)
                if distance > tolerance or not geometry.face_contains_uv(face_id, uv):
                    keep = False
                    break
            if keep:
                material.append(point)
        if not material:
            continue
        # The analytical plane/cylinder generator is parameter ordered.  Split
        # holes/gaps instead of reconnecting non-adjacent retained samples.
        runs: list[list[np.ndarray]] = []
        current: list[np.ndarray] = []
        maximum_step = max(
            4.0 * scale / max(len(points) - 1, 1),
            16.0 * tolerance,
        )
        for point in material:
            if current and float(np.linalg.norm(point - current[-1])) > maximum_step:
                runs.append(current)
                current = []
            current.append(point)
        if current:
            runs.append(current)
        for run in runs:
            witnesses_array = (run[0],) if len(run) == 1 else (run[0], run[-1])
            plane_path = tuple(
                tuple(float(item) for item in plane.local_uv(point))
                for point in witnesses_array
            )
            cylinder_path = tuple(
                tuple(float(item) for item in cylinder.local_uv(point))
                for point in witnesses_array
            )
            components.append(
                IntersectionComponent(
                    tuple(
                        tuple(float(item) for item in point)
                        for point in witnesses_array
                    ),
                    IntersectionQuality.VERIFIED_APPROXIMATE,
                    first_parameter_path=(plane_path if first_is_plane else cylinder_path),
                    second_parameter_path=(cylinder_path if first_is_plane else plane_path),
                    max_residual=tolerance,
                    first_subparent=first,
                    second_subparent=second,
                )
            )
    if not components:
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.DISJOINT,
            diagnostics=("bounded_plane_cylinder_material_disjoint",),
            tolerance_used=tolerance,
        )
    components.sort(key=lambda item: item.witnesses)
    point_only = all(len(component.witnesses) == 1 for component in components)
    return _qualified_result(
        geometry,
        first,
        second,
        IntersectionKind.TOUCH_POINT if point_only else IntersectionKind.CROSS,
        components,
        diagnostics=("analytical_plane_cylinder",),
        dimension=(
            IntersectionDimension.POINT
            if point_only
            else IntersectionDimension.CURVE
        ),
        tolerance_used=tolerance,
    )


# An explicit refusal: a complete boundary curve on a planar support outside the qualified CONNECT domain.
BOUNDARY_CURVE_REFUSAL = "planar_boundary_curve_material_qualification_unresolved"


def _exact_extrusion_result(
    geometry: GeometryModel, first: EntityHandle, second: EntityHandle
) -> IntersectionResult | None:
    """The exact engine's classification of a pair that includes an extruded face, else ``None``.

    A face made by ``extrude`` from a spline or an oblique arc is an exact translational surface (stored or
    recognised from its topology); such a pair is classified by the exact material engine, which returns one
    exact curve where the certified subdivision returns many sampled pieces. A pair the exact engine cannot
    classify falls back to the established query.
    """
    from .extruded_supports import extruded_support
    from .material_pair import query_exact_pair

    if all(extruded_support(geometry, handle.id) is None for handle in (first, second)):
        return None
    try:
        result = query_exact_pair(geometry, first, second)
    except GeometryError:
        return None
    return result if result.classified else None


def _same_face_admission(surface: object) -> str | None:
    """Decision 107: the same-face shortcut applies the decision-104 admission of the face-pair path (a no-op with
    both R4 contexts off); the refusal message, or None when admitted."""
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled

    if not (angular_patch_enabled() or trim_membership_enabled()) or not isinstance(surface, (Cylinder, Cone)):
        return None
    from .r4_support_events import admit_r4_inputs
    try:
        admit_r4_inputs((surface, surface), what="query pair", with_tolerance=False)
    except GeometryError as error:
        return str(error)
    return None


def _query_face_face(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    qualification: IntersectionQualificationPolicy = DEFAULT_INTERSECTION_QUALIFICATION_POLICY,
) -> IntersectionResult:
    if first.id == second.id:
        refusal = _same_face_admission(geometry.faces[first.id].surface)              # decision 107
        if refusal is not None:
            return _qualified_result(geometry, first, second, IntersectionKind.UNCLASSIFIED,
                                     diagnostics=("r4_support_precondition", refusal))
        component = IntersectionComponent(
            (
                tuple(
                    float(item)
                    for item in geometry.vertex_position(
                        geometry.oriented_start_vertex(
                            geometry.faces[first.id].loop[0]
                        )
                    )
                ),
            ),
            IntersectionQuality.EXACT,
            first_subparent=first,
            second_subparent=second,
        )
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.COINCIDENT,
            (component,),
            diagnostics=("same_face_identity",),
            dimension=IntersectionDimension.REGION,
        )
    first_surface = geometry.faces[first.id].surface
    second_surface = geometry.faces[second.id].surface
    from .r4_angular_patch import angular_patch_enabled, patch_frame_coordinates
    from .r4_trim_membership import trim_membership_enabled
    if angular_patch_enabled() or trim_membership_enabled():
        try:
            surfaces = (first_surface, second_surface)
            if (all(isinstance(s, (Plane, Cylinder, Cone)) for s in surfaces)       # subclasses too (decision 107)
                    and any(isinstance(s, (Cylinder, Cone)) for s in surfaces)):
                from .r4_support_events import admit_r4_inputs
                admit_r4_inputs(surfaces, what="query pair", with_tolerance=False)             # decision 104
            for surface in (first_surface, second_surface) if angular_patch_enabled() else ():
                if type(surface) in (Cylinder, Cone):
                    patch_frame_coordinates(surface, surface.origin,
                                            entities=tuple(sorted((first.id, second.id))))
        except GeometryError as error:
            return _qualified_result(geometry, first, second, IntersectionKind.UNCLASSIFIED,
                                     diagnostics=("r4_support_precondition", str(error)))
    exact_tried = False
    try:
        first_plane = _qualified_face_plane(geometry, first.id)
    except GeometryError:
        first_plane = None
    try:
        second_plane = _qualified_face_plane(geometry, second.id)
    except GeometryError:
        second_plane = None
    if first_plane is not None and second_plane is not None:
        return _query_planar_faces(
            geometry, first, second, first_plane, second_plane
        )
    from .r4_trim_membership import trim_membership_enabled
    if angular_patch_enabled() and trim_membership_enabled():
        if type(first_surface) is Cylinder and type(second_surface) is Cylinder:
            from .exact_predicates import exact_cross, exact_vector
            if any(exact_cross(exact_vector(first_surface.axis),exact_vector(second_surface.axis))):
                from .r4_nonparallel_cylinders import query_nonparallel
                return query_nonparallel(geometry,first,second,qualification)
            from .r4_coincident_cylinders import query_coincident_rectangles
            coincident = query_coincident_rectangles(geometry,first,second,qualification)
            if coincident is not None:
                return coincident
            from .r4_cylinder_tangent_point import query_cylinder_tangent
            tangent = query_cylinder_tangent(geometry,first,second,qualification)
            if tangent is not None:
                return tangent
        if {type(first_surface),type(second_surface)} == {Plane,Cylinder}:
            from .r4_cylinder_tangent_point import query_plane_tangent
            tangent = query_plane_tangent(geometry,first,second,qualification)
            if tangent is not None:
                return tangent
        from .curved_intersections import _query_r4_cap
        cap = None
        if first_plane is not None and type(second_surface) is Cylinder:
            cap = _query_r4_cap(geometry, first, second, first.id, second.id, qualification)
        elif second_plane is not None and type(first_surface) is Cylinder:
            cap = _query_r4_cap(geometry, first, second, second.id, first.id, qualification)
        if cap is not None:
            return cap
    from .r4_default_ordering import require_plane_seam
    from .r4_angular_patch import AngularPatchRefusal
    from .r4_unproved_answer import opt_in_on

    planes = ((first_plane, second_surface), (second_plane, first_surface))
    try:
        for plane, angular in planes:
            if plane is not None and type(angular) is Cylinder and opt_in_on():
                require_plane_seam(plane, angular, geometry.tolerance.length,
                                   tuple(sorted((first.id, second.id))), incident=False)
    except AngularPatchRefusal as error:
        return _qualified_result(geometry, first, second, IntersectionKind.UNCLASSIFIED,
                                 diagnostics=("r4_support_precondition", str(error)))
    if first_plane is not None and second_surface is not None:
        boundary = _query_planar_support_boundary_curve(
            geometry,
            first,
            second,
            plane_face_id=first.id,
            curved_face_id=second.id,
            first_is_plane=True,
        )
        if boundary.kind not in (
            IntersectionKind.UNSUPPORTED,
            IntersectionKind.UNCLASSIFIED,
            IntersectionKind.CAPABILITY_MISSING,
        ) or _r4_range_refused(boundary):
            return boundary
        exact, exact_tried = _exact_extrusion_result(geometry, first, second), True
        if exact is not None:
            return exact
        if isinstance(second_surface, (RuledSurface, CoonsSurface)) and any(
            marker in diagnostic
            for diagnostic in boundary.diagnostics
            for marker in (
                "must_be_convex",
                "holes_are_unsupported",
                "curved_trim",
                "touches_or_leaves_support_trim",
            )
        ):
            return _qualified_result(
                geometry,
                first,
                second,
                IntersectionKind.UNCLASSIFIED,
                diagnostics=(
                    BOUNDARY_CURVE_REFUSAL,
                    *boundary.diagnostics,
                ),
            )
    elif second_plane is not None and first_surface is not None:
        boundary = _query_planar_support_boundary_curve(
            geometry,
            first,
            second,
            plane_face_id=second.id,
            curved_face_id=first.id,
            first_is_plane=False,
        )
        if boundary.kind not in (
            IntersectionKind.UNSUPPORTED,
            IntersectionKind.UNCLASSIFIED,
            IntersectionKind.CAPABILITY_MISSING,
        ) or _r4_range_refused(boundary):
            return boundary
        exact, exact_tried = _exact_extrusion_result(geometry, first, second), True
        if exact is not None:
            return exact
        if isinstance(first_surface, (RuledSurface, CoonsSurface)) and any(
            marker in diagnostic
            for diagnostic in boundary.diagnostics
            for marker in (
                "must_be_convex",
                "holes_are_unsupported",
                "curved_trim",
                "touches_or_leaves_support_trim",
            )
        ):
            return _qualified_result(
                geometry,
                first,
                second,
                IntersectionKind.UNCLASSIFIED,
                diagnostics=(
                    BOUNDARY_CURVE_REFUSAL,
                    *boundary.diagnostics,
                ),
            )
    if not exact_tried:
        exact = _exact_extrusion_result(geometry, first, second)
        if exact is not None:
            return exact
    # Every built-in curved support pair, including Plane/curved pairs, is
    # routed through the shared certified engine used by strict and local
    # audit.  Legacy sampled special cases remain private compatibility
    # helpers; they no longer classify the public query workflow.
    return qualified_face_face(geometry, first, second, qualification)


def _member_parameter(use, edge_parameter: float) -> float:
    from .structural import Orientation

    local = (
        edge_parameter
        if use.orientation is Orientation.FORWARD
        else 1.0 - edge_parameter
    )
    return use.parent_range.start + local * use.parent_range.length


def _component_on_members(
    geometry: GeometryModel,
    component: IntersectionComponent,
    first_use,
    second_use,
    first_edge: EntityHandle,
    second_edge: EntityHandle,
) -> IntersectionComponent:
    first_parameter = (
        None
        if component.first_parameter is None
        else (_member_parameter(first_use, component.first_parameter[0]),)
    )
    second_parameter = (
        None
        if component.second_parameter is None
        else (_member_parameter(second_use, component.second_parameter[0]),)
    )
    first_range = None
    if component.first_parameter_range is not None:
        first_range = IntersectionParameterRange(
            _member_parameter(first_use, component.first_parameter_range.start),
            _member_parameter(first_use, component.first_parameter_range.end),
        )
    second_range = None
    if component.second_parameter_range is not None:
        second_range = IntersectionParameterRange(
            _member_parameter(second_use, component.second_parameter_range.start),
            _member_parameter(second_use, component.second_parameter_range.end),
        )
    return replace(
        component,
        first_parameter=first_parameter,
        second_parameter=second_parameter,
        first_parameter_range=first_range,
        second_parameter_range=second_range,
        first_parameter_path=(
            () if first_parameter is None else (first_parameter,)
        ),
        second_parameter_path=(
            () if second_parameter is None else (second_parameter,)
        ),
        first_subparent=first_edge,
        second_subparent=second_edge,
    )


def _canonical_member_point_components(
    geometry: GeometryModel,
    first_member_id: int,
    second_member_id: int,
    components: Sequence[IntersectionComponent],
    tolerance: float,
) -> tuple[IntersectionComponent, ...]:
    """Collapse edge-use duplicates of one physical Member intersection.

    A Member parameter is continuous across its ordered edge-use chain.  When
    two already-fragmented Members meet at a shared internal vertex, every
    adjacent edge-use pair reports the same point.  Those reports are one
    connected intersection component, not separate physical crossings.

    Parent parameters are part of the equivalence test so distinct visits to
    the same world point (for example, on a self-intersecting Member) remain
    distinct and therefore fail closed in the current single-junction planner.
    """

    def member_parameter_tolerance(member_id: int) -> float:
        member = geometry.members[member_id]
        length = sum(
            geometry.edge_length(geometry.member_edge_uses[use_id].edge_id)
            for use_id in member.edge_use_ids
        )
        return geometry.tolerance.effective_parameter(length, length)

    first_parameter_tolerance = member_parameter_tolerance(first_member_id)
    second_parameter_tolerance = member_parameter_tolerance(second_member_id)

    def witness_distance(
        first_witness: Sequence[float], second_witness: Sequence[float]
    ) -> float:
        distance = math.dist(first_witness, second_witness)
        if distance == 0.0 and tuple(first_witness) != tuple(second_witness):
            return math.nextafter(0.0, math.inf)
        return distance

    def equivalent(
        first_component: IntersectionComponent,
        second_component: IntersectionComponent,
    ) -> bool:
        if (
            len(first_component.witnesses) != 1
            or len(second_component.witnesses) != 1
            or first_component.first_parameter is None
            or second_component.first_parameter is None
            or first_component.second_parameter is None
            or second_component.second_parameter is None
            or len(first_component.first_parameter) != 1
            or len(second_component.first_parameter) != 1
            or len(first_component.second_parameter) != 1
            or len(second_component.second_parameter) != 1
        ):
            return False
        return (
            abs(
                first_component.first_parameter[0]
                - second_component.first_parameter[0]
            )
            <= first_parameter_tolerance
            and abs(
                first_component.second_parameter[0]
                - second_component.second_parameter[0]
            )
            <= second_parameter_tolerance
            and witness_distance(
                first_component.witnesses[0], second_component.witnesses[0]
            )
            <= tolerance
        )

    # Threshold equivalence is symmetric but not transitive.  A greedy
    # single-link cluster can therefore join two distinct visits through an
    # intermediate component, and the outcome can change when the operands
    # (and hence the parameter sort order) are swapped.  Build the complete
    # equivalence graph instead.  A connected component is collapsed only
    # when it is a clique; an ambiguous chain is kept component-by-component
    # so the single-junction planner continues to fail closed.
    adjacency = [{index} for index in range(len(components))]
    for first_index in range(len(components)):
        for second_index in range(first_index + 1, len(components)):
            if equivalent(components[first_index], components[second_index]):
                adjacency[first_index].add(second_index)
                adjacency[second_index].add(first_index)

    visited: set[int] = set()
    group_indices: list[tuple[int, ...]] = []
    for seed in range(len(components)):
        if seed in visited:
            continue
        pending = [seed]
        connected: list[int] = []
        while pending:
            current = pending.pop()
            if current in visited:
                continue
            visited.add(current)
            connected.append(current)
            pending.extend(sorted(adjacency[current] - visited, reverse=True))
        connected.sort()
        is_clique = all(
            second_index in adjacency[first_index]
            for position, first_index in enumerate(connected)
            for second_index in connected[position + 1 :]
        )
        if is_clique:
            group_indices.append(tuple(connected))
        else:
            group_indices.extend((index,) for index in connected)
    group_indices.sort(key=lambda group: group[0])
    groups = [
        [components[index] for index in indices] for indices in group_indices
    ]

    quality_rank = {
        IntersectionQuality.EXACT: 0,
        IntersectionQuality.VERIFIED_APPROXIMATE: 1,
        IntersectionQuality.UNVERIFIED: 2,
    }

    def parent_key(parameter, subparent) -> tuple[tuple[float, ...], tuple]:
        return (
            () if parameter is None else tuple(parameter),
            ("", -1, -1) if subparent is None else subparent.sort_key,
        )

    def representative_key(component: IntersectionComponent) -> tuple:
        parents = tuple(
            sorted(
                (
                    parent_key(
                        component.first_parameter, component.first_subparent
                    ),
                    parent_key(
                        component.second_parameter, component.second_subparent
                    ),
                )
            )
        )
        return (component.witnesses, parents)

    canonical: list[IntersectionComponent] = []
    for group in groups:
        if len(group) == 1:
            canonical.append(group[0])
            continue
        representative = min(group, key=representative_key)
        certificates = tuple(item.certificate for item in group)
        canonicalization_displacements = tuple(
            witness_distance(representative.witnesses[0], item.witnesses[0])
            for item in group
        )
        non_identical_witnesses = any(
            item.witnesses != representative.witnesses for item in group
        )
        maximum_residual = max(
            displacement
            + max(
                item.max_residual,
                0.0 if certificate is None else certificate.max_residual,
            )
            for item, certificate, displacement in zip(
                group, certificates, canonicalization_displacements
            )
        )
        maximum_enclosure_width = max(
            displacement
            + (
                0.0
                if certificate is None
                else certificate.max_enclosure_width
            )
            for certificate, displacement in zip(
                certificates, canonicalization_displacements
            )
        )
        merged_quality = max(
            (
                *(item.quality for item in group),
                *(
                    (IntersectionQuality.VERIFIED_APPROXIMATE,)
                    if non_identical_witnesses
                    else ()
                ),
            ),
            key=quality_rank.__getitem__,
        )
        certificate = IntersectionCertificate(
            "canonical_member_point_component",
            max(
                tolerance,
                maximum_residual,
                *(
                    item.tolerance
                    for item in certificates
                    if item is not None
                ),
            ),
            max_residual=maximum_residual,
            max_enclosure_width=maximum_enclosure_width,
            boxes_examined=sum(
                item.boxes_examined for item in certificates if item is not None
            ),
            subdivisions=sum(
                item.subdivisions for item in certificates if item is not None
            ),
            trace_segments=sum(
                item.trace_segments for item in certificates if item is not None
            ),
            complete=all(
                item is not None and item.complete for item in certificates
            ),
        )
        canonical.append(
            replace(
                representative,
                quality=merged_quality,
                max_residual=maximum_residual,
                certificate=certificate,
            )
        )
    return tuple(canonical)


def _query_same_circle_arcs(
    geometry: GeometryModel,
    first_edge_id: int,
    second_edge_id: int,
) -> IntersectionResult:
    first_frame = geometry.arc_frame(first_edge_id)
    second_frame = geometry.arc_frame(second_edge_id)
    scale = max(first_frame.radius, second_frame.radius, 1.0)
    tolerance = geometry.tolerance.effective_length(scale)
    if (
        float(np.linalg.norm(first_frame.center - second_frame.center)) > tolerance
        or abs(first_frame.radius - second_frame.radius) > tolerance
        or abs(float(first_frame.normal @ second_frame.normal))
        < 1.0 - geometry.tolerance.angular
    ):
        return IntersectionResult(
            IntersectionKind.UNSUPPORTED,
            diagnostics=("non_coincident_arc_supports",),
            tolerance_used=tolerance,
        )

    samples = geometry.sample_edge(second_edge_id, np.asarray((0.0, 0.5, 1.0)))
    angles = np.unwrap(
        np.asarray(
            [
                np.arctan2(
                    float((point - first_frame.center) @ first_frame.e2),
                    float((point - first_frame.center) @ first_frame.e1),
                )
                for point in samples
            ]
        )
    )
    best: tuple[float, float, float] | None = None
    first_lower, first_upper = sorted((0.0, first_frame.sweep))
    for shift in range(-2, 3):
        shifted = angles + shift * 2.0 * np.pi
        lower = max(first_lower, float(min(shifted[0], shifted[-1])))
        upper = min(first_upper, float(max(shifted[0], shifted[-1])))
        overlap = upper - lower
        if best is None or overlap > best[0]:
            best = (overlap, lower, upper)
    assert best is not None
    angular_tolerance = tolerance / max(first_frame.radius, tolerance)
    if best[0] < -angular_tolerance:
        return IntersectionResult(
            IntersectionKind.DISJOINT,
            diagnostics=("same_circle_arcs_disjoint",),
            tolerance_used=tolerance,
        )
    lower, upper = best[1], best[2]
    if upper - lower <= angular_tolerance:
        first_parameter = float(np.clip(0.5 * (lower + upper) / first_frame.sweep, 0.0, 1.0))
        witness = geometry.sample_edge(first_edge_id, np.asarray((first_parameter,)))[0]
        _other, second_parameter, residual = geometry.closest_edge_point(
            second_edge_id, witness
        )
        return IntersectionResult(
            IntersectionKind.TOUCH_POINT,
            (
                IntersectionComponent(
                    (tuple(float(item) for item in witness),),
                    IntersectionQuality.VERIFIED_APPROXIMATE,
                    first_parameter=(first_parameter,),
                    second_parameter=(second_parameter,),
                    max_residual=residual,
                ),
            ),
            tolerance_used=tolerance,
        )
    first_parameters = tuple(
        float(np.clip(value / first_frame.sweep, 0.0, 1.0))
        for value in (lower, upper)
    )
    witnesses = tuple(
        geometry.sample_edge(first_edge_id, np.asarray((parameter,)))[0]
        for parameter in first_parameters
    )
    second_parameters = tuple(
        geometry.closest_edge_point(second_edge_id, witness)[1]
        for witness in witnesses
    )
    first_full = min(first_parameters) <= geometry.tolerance.parameter and max(first_parameters) >= 1.0 - geometry.tolerance.parameter
    second_full = min(second_parameters) <= geometry.tolerance.parameter and max(second_parameters) >= 1.0 - geometry.tolerance.parameter
    kind = (
        IntersectionKind.COINCIDENT
        if first_full and second_full
        else (
            IntersectionKind.CONTAINED
            if first_full != second_full
            else IntersectionKind.OVERLAP_CURVE
        )
    )
    return IntersectionResult(
        kind,
        (
            IntersectionComponent(
                tuple(tuple(float(item) for item in witness) for witness in witnesses),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter_range=IntersectionParameterRange(*first_parameters),
                second_parameter_range=IntersectionParameterRange(*second_parameters),
                first_parameter_path=tuple((value,) for value in first_parameters),
                second_parameter_path=tuple((value,) for value in second_parameters),
                max_residual=max(
                    geometry.closest_edge_point(second_edge_id, witness)[2]
                    for witness in witnesses
                ),
            ),
        ),
        tolerance_used=tolerance,
    )


def _query_member_member(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    qualification: IntersectionQualificationPolicy = DEFAULT_INTERSECTION_QUALIFICATION_POLICY,
) -> IntersectionResult:
    first_member = geometry.members[first.id]
    second_member = geometry.members[second.id]
    components: list[tuple[IntersectionKind, IntersectionComponent]] = []
    unresolved: list[tuple[int, int, IntersectionResult]] = []
    local_certificates: list[IntersectionCertificate] = []
    tolerance = geometry.tolerance.length
    for first_use_id in first_member.edge_use_ids:
        first_use = geometry.member_edge_uses[first_use_id]
        first_edge = geometry.edges[first_use.edge_id]
        for second_use_id in second_member.edge_use_ids:
            second_use = geometry.member_edge_uses[second_use_id]
            second_edge = geometry.edges[second_use.edge_id]
            local = _query_edge_edge(
                geometry,
                geometry.handle("edge", first_edge.id),
                geometry.handle("edge", second_edge.id),
                qualification,
            )
            tolerance = max(tolerance, local.tolerance_used or 0.0)
            if local.certificate is not None:
                local_certificates.append(local.certificate)
            if local.kind in (
                IntersectionKind.UNSUPPORTED,
                IntersectionKind.CAPABILITY_MISSING,
                IntersectionKind.UNCLASSIFIED,
            ):
                unresolved.append((first_edge.id, second_edge.id, local))
                continue
            for component in local.components:
                components.append(
                    (
                        local.kind,
                        _component_on_members(
                            geometry,
                            component,
                            first_use,
                            second_use,
                            geometry.handle("edge", first_edge.id),
                            geometry.handle("edge", second_edge.id),
                        ),
                    )
                )
    if unresolved:
        unresolved_kinds = {local.kind for _, _, local in unresolved}
        unresolved_kind = next(
            kind
            for kind in (
                IntersectionKind.CAPABILITY_MISSING,
                IntersectionKind.UNSUPPORTED,
                IntersectionKind.UNCLASSIFIED,
            )
            if kind in unresolved_kinds
        )
        diagnostics = {"member_axis_edge_pair_incomplete"}
        for first_edge_id, second_edge_id, local in unresolved:
            diagnostics.add(
                f"member_axis_edge_pair {first_edge_id}/{second_edge_id} "
                f"{local.kind.value}"
            )
            diagnostics.update(local.diagnostics)
        maximum_residual = max(
            (item.max_residual for item in local_certificates), default=0.0
        )
        return IntersectionResult(
            unresolved_kind,
            diagnostics=tuple(sorted(diagnostics)),
            first_parent=first,
            second_parent=second,
            tolerance_used=tolerance,
            certificate=IntersectionCertificate(
                "member_axis_edge_pair_incomplete",
                max(
                    tolerance,
                    maximum_residual,
                    *(item.tolerance for item in local_certificates),
                ),
                max_residual=maximum_residual,
                max_enclosure_width=max(
                    (item.max_enclosure_width for item in local_certificates),
                    default=0.0,
                ),
                boxes_examined=sum(
                    item.boxes_examined for item in local_certificates
                ),
                subdivisions=sum(
                    item.subdivisions for item in local_certificates
                ),
                trace_segments=sum(
                    item.trace_segments for item in local_certificates
                ),
                complete=False,
            ),
        )
    if not components:
        return _qualified_result(
            geometry,
            first,
            second,
            IntersectionKind.DISJOINT,
            diagnostics=("member_axes_disjoint",),
            tolerance_used=tolerance,
        )
    components.sort(
        key=lambda item: (
            (item[1].first_parameter_range.lower,)
            if item[1].first_parameter_range is not None
            else item[1].first_parameter or (),
            (item[1].second_parameter_range.lower,)
            if item[1].second_parameter_range is not None
            else item[1].second_parameter or (),
        )
    )
    kinds = {item[0] for item in components}
    precedence = (
        IntersectionKind.COINCIDENT,
        IntersectionKind.CONTAINED,
        IntersectionKind.OVERLAP_CURVE,
        IntersectionKind.CROSS,
        IntersectionKind.TOUCH_POINT,
        IntersectionKind.TANGENT,
    )
    kind = next(item for item in precedence if item in kinds)
    selected = tuple(component for component_kind, component in components if component_kind is kind)
    if kind in (
        IntersectionKind.CROSS,
        IntersectionKind.TOUCH_POINT,
        IntersectionKind.TANGENT,
    ):
        selected = _canonical_member_point_components(
            geometry,
            first.id,
            second.id,
            selected,
            tolerance,
        )
    return _qualified_result(
        geometry,
        first,
        second,
        kind,
        selected,
        diagnostics=("member_axis_components",),
        tolerance_used=tolerance,
    )


def _sheet_face_ids(geometry: GeometryModel, sheet_id: int) -> tuple[int, ...]:
    sheet = geometry.sheets[sheet_id]
    return tuple(
        sorted(geometry.face_uses[use_id].face_id for use_id in sheet.face_use_ids)
    )


def _component_on_member_material(component, use, edge, face):
    """Map the curve operand's stations and traces to its owning member use."""
    def lift_path(path):
        return tuple((_member_parameter(use,value[0]),) for value in path if value)

    point = component.first_parameter
    interval = component.first_parameter_range
    return replace(
        component,
        first_parameter=None if point is None else (_member_parameter(use,point[0]),),
        first_parameter_range=(None if interval is None else IntersectionParameterRange(
            _member_parameter(use,interval.start),_member_parameter(use,interval.end))),
        first_parameter_path=lift_path(component.first_parameter_path),
        curve_traces=tuple(replace(trace,first_parameter_path=lift_path(trace.first_parameter_path))
                           for trace in component.curve_traces),
        first_subparent=edge,
        second_subparent=face,
    )


def _member_endpoint_key(use, use_index, edge, face_id, edge_endpoint):
    """Identify one exact vertex visit in the oriented member chain."""
    from .member_arrangements import member_endpoint_visit

    vertex = edge.end if edge_endpoint else edge.start
    return face_id,vertex,member_endpoint_visit(use,use_index,edge_endpoint)


def _refused_face_contacts(geometry, face_id, start, end, refused: IntersectionResult) -> IntersectionResult | None:
    """Contacts of a straight segment with a face that ``clip_line_to_face`` refused, in its form, or ``None``."""

    from ._straight_face_contacts import straight_face_contacts

    length = float(np.linalg.norm(end - start))
    # The clip's tolerance is the face's; a longer member widens it.
    tolerance = max(refused.tolerance_used or 0.0, geometry.tolerance.effective_length(length))
    found = straight_face_contacts(geometry, face_id, start, end, tolerance)
    if found is None:
        return None
    return _straight_contact_result(geometry, face_id, start, end, found, tolerance, refused.tolerance_used)


def _straight_contact_result(geometry, face_id, start, end, found, tolerance, tolerance_used, kept=(), crossed=False):
    """Items of ``_straight_face_contacts`` in the form of ``clip_line_to_face``, with components it gave itself."""

    length = float(np.linalg.norm(end - start))
    face_handle = geometry.handle("face", face_id)
    components = list(kept)
    for item in found:
        parameters = item[1:3] if item[0] == "range" else item[1:2]
        witnesses = tuple(tuple(float(value) for value in start + parameter * (end - start))
                          for parameter in parameters)
        stations = tuple(float(parameter) * length for parameter in parameters)
        where = ({"first_parameter_range": IntersectionParameterRange(*stations)} if item[0] == "range"
                 else {"first_parameter": stations})
        components.append(IntersectionComponent(
            witnesses, IntersectionQuality.VERIFIED_APPROXIMATE, max_residual=tolerance,
            second_subparent=face_handle, **where))
    kind = (IntersectionKind.DISJOINT if not components
            else IntersectionKind.OVERLAP_CURVE if any(item.first_parameter_range is not None for item in components)
            else IntersectionKind.TOUCH_POINT if not crossed and all(item[2] == "on" for item in found)
            else IntersectionKind.CROSS)
    return IntersectionResult(kind, tuple(components), second_parent=face_handle, tolerance_used=tolerance_used)


_BINARY64_EPSILON = float(np.finfo(float).eps)
PLATE_CONTACT_UNDECIDED = "plate_contact_within_tolerance_undecided"


def _clip_segment_to_face(geometry: GeometryModel, face_id: int, start, end, length: float, beyond
                          ) -> tuple[IntersectionResult, tuple[IntersectionComponent, ...]]:
    """``clip_line_to_face`` for a segment, with the contacts within tolerance that the exact clip leaves out.

    The clip decides without a tolerance (R1a), so a member through a point on a side of the plate is outside it
    whenever rounding says so. A contact it does report on the segment stays as it is; ``beyond(tolerance)`` is
    how far past the segment's ends the caller still accepts one, given the clip's tolerance.
    The second value holds the components that the clip did not give; with an undecided answer, the points where
    there may be a contact, if there can be no other and the clip gave none.
    """

    planes: list[Plane] = []
    clipped = _clip_line_to_face(geometry, face_id, start, (end - start) / length, planes)
    if clipped.kind not in (IntersectionKind.DISJOINT, IntersectionKind.CROSS, IntersectionKind.TOUCH_POINT,
                            IntersectionKind.OVERLAP_CURVE):
        return clipped, ()
    past = beyond(clipped.tolerance_used)
    kept = []
    for component in clipped.components:
        place = component.first_parameter_range
        low, high = (place.lower, place.upper) if place is not None else component.first_parameter * 2
        if high >= -past and low <= length + past:
            kept.append((component, max(0.0, low / length), min(1.0, high / length)))
    plane = planes[0]
    # A crossing hides no other contact, unless it is so flat that the member stays within tolerance of the plane
    # for a thousand tolerances to either side: then another tooth of the plate may be in reach.
    if kept and clipped.kind is IntersectionKind.CROSS and abs(float((end - start) @ plane.normal)) > 1.0e-3 * length:
        return clipped, ()

    face = geometry.faces[face_id]
    loops = [[geometry.vertices[geometry.oriented_start_vertex(item)].position for item in loop]
             for loop in (face.loop,) + face.holes]
    first, second = start.tolist(), end.tolist()
    tolerance = max(clipped.tolerance_used, geometry.tolerance.effective_length(length))
    # Half a unit in the last place for each coordinate of two points, one on either side.
    rounding = 2.0 * _BINARY64_EPSILON * max(map(abs, (*first, *second)))
    spans = [(min(values), max(values)) for values in zip(*(corner for loop in loops for corner in loop))]
    margin = tolerance + rounding + geometry.tolerance.effective_surface_residual(sum(high - low for low, high in spans))
    for one, other, (low, high) in zip(first, second, spans):
        if one > high + margin and other > high + margin or one < low - margin and other < low - margin:
            return clipped, ()

    from ._straight_face_contacts import UndecidedPlateContact, contacts_the_clip_misses

    support = (plane.origin.tolist(), plane.normal.tolist())

    @functools.cache
    def exact_plane():
        return _exact_face_support(geometry, face_id, plane)[0]

    def region():
        made = _exact_face_region(geometry, face, exact_plane())
        if not region_is_simple(made):
            raise UndecidedPlateContact
        return made

    def holds(point) -> bool:
        return point_in_region(exact_plane().uv(point), region()) is not Outcome.BELOW

    def clip():
        line = ExactLine.from_floats(first, _exact_sub(exact_vector(second), exact_vector(first)))
        ranges, points = clip_line_to_region(exact_plane().uv(line.anchor), exact_plane().uv_direction(line.direction),
                                             region())
        return ([(float(max(low, 0)), float(min(high, 1))) for low, high in ranges if low <= 1 and high >= 0],
                [float(item) for item in points if 0 <= item <= 1])

    try:
        missed = contacts_the_clip_misses(
            loops, support, not isinstance(face.surface, Plane), first, second, tolerance, rounding,
            [item[1:] for item in kept],
            "parallel" if "line_parallel_to_plane" in clipped.diagnostics
            else "in plane" if clipped.kind is IntersectionKind.OVERLAP_CURVE
            or "coplanar_line_misses_face_material" in clipped.diagnostics else "", holds, clip)
    except UndecidedPlateContact as undecided:
        refused = IntersectionResult(IntersectionKind.UNCLASSIFIED, diagnostics=(PLATE_CONTACT_UNDECIDED,),
                                     second_parent=clipped.second_parent, tolerance_used=clipped.tolerance_used)
        warp = max(float(np.max(np.abs((np.asarray(loop) - plane.origin) @ plane.normal))) for loop in loops)
        if warp > tolerance and isinstance(face.surface, CoonsSurface):     # its own surface may settle it
            refused = _refused_face_contacts(geometry, face_id, start, end, refused) or refused
        places = undecided.places
        if kept or refused.kind is not IntersectionKind.UNCLASSIFIED or any(item[0] == "range" for item in places):
            return refused, ()
        return refused, _straight_contact_result(geometry, face_id, start, end, places, tolerance, None).components
    if not missed:
        return clipped, ()
    result = _straight_contact_result(geometry, face_id, start, end, missed, tolerance, clipped.tolerance_used,
                                      [item[0] for item in kept], clipped.kind is IntersectionKind.CROSS and bool(kept))
    return result, result.components[len(kept):]


def _near_plate(geometry: GeometryModel, face_id: int, point, tolerance: float) -> bool:
    """Whether a point is within tolerance of a flat plate with straight sides; False for any other face."""

    from ._straight_face_contacts import _off_side

    face = geometry.faces[face_id]
    loops = (face.loop,) + face.holes
    if any(not isinstance(geometry.edges[item.edge].curve, Straight) for loop in loops for item in loop):
        return False
    try:
        plane = _qualified_face_plane(geometry, face_id)
    except GeometryError:
        return False
    for loop in loops:
        corners = [geometry.vertices[geometry.oriented_start_vertex(item)].position for item in loop]
        if any(_off_side(point, point, 0.0, side) <= tolerance for side in zip(corners, corners[1:] + corners[:1])):
            return True
    if abs(float((np.asarray(point) - plane.origin) @ plane.normal)) > tolerance:
        return False
    exact_plane = _exact_face_support(geometry, face_id, plane)[0]
    region = _exact_face_region(geometry, face, exact_plane)
    return region_is_simple(region) and point_in_region(exact_plane.uv(point), region) is not Outcome.BELOW


def _reported_elsewhere(geometry: GeometryModel, item: IntersectionComponent, reported, tolerance: float) -> bool:
    """Whether a contact within tolerance lies where the clip already gives one with another plate or edge."""

    reach = 4.0 * tolerance
    ranges = sorted((other.first_parameter_range.lower, other.first_parameter_range.upper)
                    for other in reported if other.first_parameter_range is not None)
    place = item.first_parameter_range
    if place is None:
        station = item.first_parameter[0]
        here = item.witnesses[0]
        if (any(low <= station <= high for low, high in ranges)
                or any(math.dist(here, witness) <= reach for other in reported for witness in other.witnesses)):
            return True
        # A flat member stays within tolerance for longer. It is one contact when it does so with the other plate.
        return any(_near_plate(geometry, other.second_subparent.id, place, tolerance)
                   for other in reported if other.first_parameter_range is None
                   and (other.first_subparent, other.second_subparent) != (item.first_subparent, item.second_subparent)
                   for place in [[0.5 * (a + b) for a, b in zip(here, other.witnesses[0])]]
                   if _near_plate(geometry, other.second_subparent.id, here, tolerance))
    slack = reach * (place.upper - place.lower) / math.dist(*item.witnesses)
    covered = place.lower
    for low, high in ranges:
        if low <= covered + slack:
            covered = max(covered, high)
    return covered >= place.upper - slack


def _query_member_material(
    geometry: GeometryModel,
    member: EntityHandle,
    target: EntityHandle,
    face_ids: Sequence[int],
    qualification: IntersectionQualificationPolicy = DEFAULT_INTERSECTION_QUALIFICATION_POLICY,
) -> IntersectionResult:
    from ._curve_plane_contacts import CURVE_PLANE_CONTACT_REFUSED, CURVE_TOUCHES_FLAT_FACE
    from ._curve_quadric_contacts import CURVE_QUADRIC_CONTACT_REFUSED, CURVE_QUADRIC_CONTACT_SAMPLED
    from .curved_intersections import CURVE_FACE_WITHOUT_INVERSE, edge_clear_of_face
    from .nurbs import NurbsSurface
    from .r4_trim_membership import trim_membership_enabled

    member_record = geometry.members[member.id]
    angular_faces = ({face_id for face_id in face_ids
                      if type(geometry.faces[face_id].surface) in (Cylinder,Cone)}
                     if trim_membership_enabled() else set())
    components: list[IntersectionComponent] = []
    point_endpoints = {}
    covered_endpoints = set()
    point_kinds: list[IntersectionKind] = []
    unsupported: list[str] = []
    refused: list[tuple[int, int | None]] = []   # (edge, face) pairs that gave no answer
    face_without_inverse = False
    touch: tuple[str, ...] = ()
    added: list[tuple[IntersectionComponent, IntersectionKind | None]] = []     # contacts the exact clip missed
    possible: list[tuple[int, int, tuple[str, ...], list[IntersectionComponent]]] = []      # undecided ones
    sampled: tuple[str, ...] = ()
    from_refused_face = False
    tolerance = geometry.tolerance.length
    for use_index,use_id in enumerate(member_record.edge_use_ids):
        use = geometry.member_edge_uses[use_id]
        edge = geometry.edges[use.edge_id]
        straight = isinstance(edge.curve,Straight)
        edge_handle = geometry.handle("edge",edge.id)
        if straight:
            edge_start = geometry.vertex_position(edge.start)
            edge_end = geometry.vertex_position(edge.end)
            vector = edge_end - edge_start
            length = float(np.linalg.norm(vector))
            if length <= 0.0:
                unsupported.append(f"member_edge_{edge.id}_degenerate")
                refused.append((edge.id, None))
                continue
            direction = vector / length
        for face_id in face_ids:
            face_handle = geometry.handle("face",face_id)
            if not straight or face_id in angular_faces:
                exact_endpoints = [] if face_id in angular_faces else None
                local = _query_edge_face(
                    geometry, edge_handle, face_handle, qualification, exact_endpoints=exact_endpoints
                )
                tolerance = max(tolerance, local.tolerance_used or 0.0)
                if local.kind in (
                    IntersectionKind.UNSUPPORTED,
                    IntersectionKind.CAPABILITY_MISSING,
                    IntersectionKind.UNCLASSIFIED,
                ):
                    unsupported.extend(local.diagnostics)
                    refused.append((edge.id, face_id))
                    # A face without a (u, v) inverse was never answered at all: the
                    # contacts with the other faces must not stand as the result.
                    # The same holds for a contact with a flat, cylinder or cone face that was not settled.
                    if not {CURVE_FACE_WITHOUT_INVERSE, CURVE_PLANE_CONTACT_REFUSED,
                            CURVE_QUADRIC_CONTACT_REFUSED}.isdisjoint(local.diagnostics):
                        face_without_inverse = True
                    continue
                for item in (CURVE_TOUCHES_FLAT_FACE, PLATE_CONTACT_WITHIN_TOLERANCE):
                    if item in local.diagnostics:
                        touch = tuple(dict.fromkeys((*touch, item)))
                if CURVE_QUADRIC_CONTACT_SAMPLED in local.diagnostics:
                    sampled = (CURVE_QUADRIC_CONTACT_SAMPLED,)
                for index,component in enumerate(local.components):
                    if exact_endpoints:
                        keys = tuple(_member_endpoint_key(use,use_index,edge,face_id,end)
                                     for end in exact_endpoints[index] if end is not None)
                        if component.first_parameter_range is not None:
                            covered_endpoints.update(keys)
                        elif keys:
                            point_endpoints[len(components)] = keys[0]
                    components.append(_component_on_member_material(component,use,edge_handle,face_handle))
                    if component.first_parameter_range is None:
                        point_kinds.append(local.kind)
                continue
            clipped, beside = _clip_segment_to_face(
                geometry, face_id, edge_start, edge_end, length, lambda own: max(tolerance, own)  # noqa: B023
            )
            if (clipped.kind is IntersectionKind.UNSUPPORTED
                    and not isinstance(geometry.faces[face_id].surface, NurbsSurface)):
                # Curved trim, or a support that is not a plane (decision 243): answer what can be proved.
                answer = _refused_face_contacts(geometry, face_id, edge_start, edge_end, clipped)
                if answer is not None:
                    clipped = answer
                    from_refused_face = from_refused_face or any(
                        item.first_parameter_range is not None for item in answer.components)
                elif edge_clear_of_face(geometry, edge.id, face_id):
                    continue
            tolerance = max(tolerance, clipped.tolerance_used or 0.0)
            if clipped.kind in (
                IntersectionKind.UNSUPPORTED,
                IntersectionKind.CAPABILITY_MISSING,
                IntersectionKind.UNCLASSIFIED,
            ):
                if beside:
                    possible.append((edge.id, face_id, clipped.diagnostics, [
                        replace(item, first_subparent=edge_handle, first_parameter=(
                            _member_parameter(use, item.first_parameter[0] / length),)) for item in beside]))
                    continue
                unsupported.extend(clipped.diagnostics)
                refused.append((edge.id, face_id))
                continue
            for component in clipped.components:
                new = any(component is item for item in beside)
                if component.first_parameter_range is not None:
                    lower = max(0.0, component.first_parameter_range.lower)
                    upper = min(length, component.first_parameter_range.upper)
                    if upper < lower - tolerance:
                        continue
                    first_edge_parameter = float(np.clip(lower / length, 0.0, 1.0))
                    second_edge_parameter = float(np.clip(upper / length, 0.0, 1.0))
                    first_member_parameter = _member_parameter(
                        use, first_edge_parameter
                    )
                    second_member_parameter = _member_parameter(
                        use, second_edge_parameter
                    )
                    witnesses = tuple(
                        edge_start + parameter * vector
                        for parameter in (first_edge_parameter, second_edge_parameter)
                    )
                    face = geometry.faces[face_id]
                    if face.surface is None:
                        unsupported.append(f"face_{face_id}_missing_support")
                        refused.append((edge.id, face_id))
                        continue
                    uv_path = tuple(
                        _member_contact_uv(geometry, face_id, point)
                        for point in witnesses
                    )
                    components.append(
                        IntersectionComponent(
                            tuple(
                                tuple(float(item) for item in point)
                                for point in witnesses
                            ),
                            IntersectionQuality.VERIFIED_APPROXIMATE,
                            first_parameter_range=IntersectionParameterRange(
                                first_member_parameter, second_member_parameter
                            ),
                            first_parameter_path=(
                                (first_member_parameter,),
                                (second_member_parameter,),
                            ),
                            second_parameter_path=uv_path,
                            direction=tuple(float(item) for item in direction),
                            max_residual=component.max_residual,
                            first_subparent=edge_handle,
                            second_subparent=face_handle,
                        )
                    )
                    if new:
                        added.append((components[-1], None))
                    continue
                if component.first_parameter is None:
                    continue
                physical = component.first_parameter[0]
                if physical < -tolerance or physical > length + tolerance:
                    continue
                edge_parameter = float(np.clip(physical / length, 0.0, 1.0))
                member_parameter = _member_parameter(use, edge_parameter)
                witness = edge_start + edge_parameter * vector
                face = geometry.faces[face_id]
                if face.surface is None:
                    unsupported.append(f"face_{face_id}_missing_support")
                    refused.append((edge.id, face_id))
                    continue
                uv = _member_contact_uv(geometry, face_id, witness)
                components.append(
                    IntersectionComponent(
                        (tuple(float(item) for item in witness),),
                        IntersectionQuality.VERIFIED_APPROXIMATE,
                        first_parameter=(member_parameter,),
                        second_parameter=uv,
                        first_parameter_path=((member_parameter,),),
                        second_parameter_path=(uv,),
                        max_residual=component.max_residual,
                        first_subparent=edge_handle,
                        second_subparent=face_handle,
                    )
                )
                if new:
                    added.append((components[-1], clipped.kind))
                else:
                    point_kinds.append(clipped.kind)
    for edge_id, face_id, diagnostics, places in possible:
        # Whether the member also touches this plate matters only where it meets the sheet with no other.
        if not all(_reported_elsewhere(geometry, item, components, max(tolerance, item.max_residual))
                   for item in places):
            unsupported.extend(diagnostics)
            refused.append((edge_id, face_id))
    if face_without_inverse:
        return _qualified_result(geometry,member,target,IntersectionKind.UNCLASSIFIED,
                                 diagnostics=tuple(sorted(set(unsupported))),tolerance_used=tolerance)
    if unsupported and (angular_faces or not components):
        if "planar_backend_unavailable" in unsupported:
            kind = IntersectionKind.CAPABILITY_MISSING
        elif angular_faces:
            kind = IntersectionKind.UNCLASSIFIED
        else:
            kind = IntersectionKind.UNSUPPORTED
        return _qualified_result(geometry,member,target,kind,diagnostics=tuple(sorted(set(unsupported))),
                                 tolerance_used=tolerance)
    incomplete = (bool(refused) and bool(components)
                  and any(face_id is None or not edge_clear_of_face(geometry, edge_id, face_id)
                          for edge_id, face_id in refused))

    def answered(result: IntersectionResult) -> IntersectionResult:
        if not incomplete:
            return result
        # What was found stays; the certificate says it is not the whole answer.
        return replace(
            result,
            diagnostics=tuple(dict.fromkeys(
                (*result.diagnostics, "member_material_incomplete", *sorted(set(unsupported))))),
            certificate=IntersectionCertificate(
                "member_material_incomplete",
                max(tolerance, result.certificate.tolerance),
                max_residual=result.certificate.max_residual,
                complete=False,
            ),
        )

    if not components:
        return _qualified_result(
            geometry,
            member,
            target,
            IntersectionKind.DISJOINT,
            diagnostics=("member_outside_target_material",),
            tolerance_used=tolerance,
        )
    if point_endpoints:
        retained = []
        for index,item in enumerate(components):
            source = point_endpoints.get(index)
            if source not in covered_endpoints:
                retained.append(item)
                if source is not None:
                    covered_endpoints.add(source)
        components = retained
    if added:
        reported = [item for item in components if not any(item is other for other, _kind in added)]
        for item, kind in added:
            if _reported_elsewhere(geometry, item, reported, max(tolerance, item.max_residual)):
                # On a seam: the member meets the sheet there with the plate the clip chose.
                components = [other for other in components if other is not item]
                continue
            touch = tuple(dict.fromkeys((*touch, PLATE_CONTACT_WITHIN_TOLERANCE)))
            tolerance = max(tolerance, item.max_residual)       # a very large plate has a larger one than the member
            if kind is not None:
                point_kinds.append(kind)
    components.sort(
        key=lambda item: (
            item.first_parameter_range.lower
            if item.first_parameter_range is not None
            else item.first_parameter[0] if item.first_parameter else -math.inf,
            item.second_subparent.sort_key if item.second_subparent else (),
        )
    )
    interval_components = tuple(
        item for item in components if item.first_parameter_range is not None
    )
    if interval_components:
        ranges = sorted(
            (
                item.first_parameter_range.lower,
                item.first_parameter_range.upper,
            )
            for item in interval_components
        )
        cursor = 0.0
        complete = True
        parameter_tolerance = geometry.tolerance.parameter
        for lower, upper in ranges:
            if lower > cursor + parameter_tolerance:
                complete = False
                break
            cursor = max(cursor, upper)
        complete = complete and cursor >= 1.0 - parameter_tolerance
        return answered(_qualified_result(
            geometry,
            member,
            target,
            IntersectionKind.CONTAINED if complete else IntersectionKind.OVERLAP_CURVE,
            # An interval on a face that clipping refused does not replace the contacts with other faces.
            components if angular_faces or from_refused_face else interval_components,
            diagnostics=("member_material_intervals", *touch, *sampled),
            dimension=IntersectionDimension.CURVE,
            tolerance_used=tolerance,
        ))
    kind = (
        IntersectionKind.TOUCH_POINT
        if point_kinds and all(item is IntersectionKind.TOUCH_POINT for item in point_kinds)
        else IntersectionKind.CROSS
    )
    if angular_faces and IntersectionKind.CROSS not in point_kinds and IntersectionKind.TANGENT in point_kinds:
        kind = IntersectionKind.TANGENT
    return answered(_qualified_result(
        geometry,
        member,
        target,
        kind,
        components,
        diagnostics=("member_material_points", *touch, *sampled),
        tolerance_used=tolerance,
    ))


def _query_edge_edge(
    geometry: GeometryModel,
    first: EntityHandle,
    second: EntityHandle,
    qualification: IntersectionQualificationPolicy = DEFAULT_INTERSECTION_QUALIFICATION_POLICY,
) -> IntersectionResult:
    first_edge = geometry.edges[first.id]
    second_edge = geometry.edges[second.id]
    if isinstance(first_edge.curve, Straight) and isinstance(second_edge.curve, Straight):
        result = qualified_segment_segment(
            geometry.vertex_position(first_edge.start),
            geometry.vertex_position(first_edge.end),
            geometry.vertex_position(second_edge.start),
            geometry.vertex_position(second_edge.end),
            policy=geometry.tolerance,
        )
    elif isinstance(first_edge.curve, Arc) and isinstance(second_edge.curve, Arc):
        result = _query_same_circle_arcs(geometry, first.id, second.id)
        if result.kind is IntersectionKind.UNSUPPORTED:
            result = qualified_curve_curve(geometry, first, second, qualification)
    else:
        result = qualified_curve_curve(geometry, first, second, qualification)
    scale = max(geometry.edge_length(first.id), geometry.edge_length(second.id))
    return result.with_context(
        first_parent=first,
        second_parent=second,
        tolerance_used=(
            result.tolerance_used
            if result.tolerance_used is not None
            else geometry.tolerance.effective_length(scale)
        ),
    )


def _member_contact_uv(geometry: GeometryModel, face_id: int, point) -> tuple[float, ...]:
    """The face's own coordinates of a point of a member, those of ``face_trim_loops_uv``.

    A flat face past the unit square of its ``Plane`` keeps them past it; ``face_local_uv`` stays within.
    """

    found = tuple(float(item) for item in geometry.face_local_uv(face_id, point))
    face = geometry.faces[face_id]
    chart = face.surface if face.parameterization is None else face.parameterization
    if isinstance(chart, Plane) and (0.0 in found or 1.0 in found):
        return geometry._face_trim_local_uv(face_id, point)  # noqa: SLF001
    return found


def _stations_within_chart(geometry: GeometryModel, edge_handle, face_id: int, path):
    """The coordinates of ``_member_contact_uv`` as a record holds them, within 0..1 as those of ``face_local_uv``.

    ``require_route_station`` refuses a station that this moves.
    """

    face = geometry.faces[face_id]
    chart = face.surface if face.parameterization is None else face.parameterization
    if edge_handle is None or not isinstance(chart, Plane) or not isinstance(geometry.edges[edge_handle.id].curve, Straight):
        return path
    return tuple(tuple(min(1.0, max(0.0, float(item))) for item in uv) for uv in path)


def _edge_contact_uv(geometry: GeometryModel, face_id: int, point) -> tuple[float, ...]:
    """The face's own coordinates of a point; a plate that takes its shape from its edges is inverted by the model."""

    surface = geometry.faces[face_id].surface
    if isinstance(surface, CoonsSurface) and not surface.has_boundaries:
        return geometry.face_local_uv(face_id, point)
    return tuple(float(item) for item in surface.local_uv(point))


def _query_edge_face(
    geometry: GeometryModel,
    edge: EntityHandle,
    face: EntityHandle,
    qualification: IntersectionQualificationPolicy = DEFAULT_INTERSECTION_QUALIFICATION_POLICY,
    *,
    exact_endpoints=None,
) -> IntersectionResult:
    edge_record = geometry.edges[edge.id]
    if not isinstance(edge_record.curve, Straight):
        return qualified_curve_face(geometry, edge, face, qualification, exact_endpoints=exact_endpoints)
    start = geometry.vertex_position(edge_record.start)
    end = geometry.vertex_position(edge_record.end)
    vector = end - start
    length = float(np.linalg.norm(vector))
    tolerance = geometry.tolerance.effective_length(length)
    if length <= tolerance:
        return _qualified_result(
            geometry,
            edge,
            face,
            IntersectionKind.UNCLASSIFIED,
            diagnostics=("degenerate_edge",),
            tolerance_used=tolerance,
        )
    if type(geometry.faces[face.id].surface) in (Cylinder, Cone):
        from .r4_trim_membership import trim_membership_enabled
        if trim_membership_enabled():
            return qualified_curve_face(geometry, edge, face, qualification, exact_endpoints=exact_endpoints)
    own_tolerance = tolerance
    clipped, added = _clip_segment_to_face(geometry, face.id, start, end, length, lambda _own: own_tolerance)
    if PLATE_CONTACT_UNDECIDED in clipped.diagnostics:
        return _qualified_result(geometry, edge, face, clipped.kind, diagnostics=clipped.diagnostics,
                                 tolerance_used=clipped.tolerance_used)
    if clipped.kind in (
        IntersectionKind.UNSUPPORTED,
        IntersectionKind.CAPABILITY_MISSING,
        IntersectionKind.UNCLASSIFIED,
    ):
        if clipped.kind is IntersectionKind.CAPABILITY_MISSING:
            return _qualified_result(
                geometry,
                edge,
                face,
                clipped.kind,
                diagnostics=clipped.diagnostics,
                tolerance_used=clipped.tolerance_used,
            )
        # The built-in engine can also qualify the remaining supports and trims.
        return qualified_curve_face(geometry, edge, face, qualification)
    components: list[IntersectionComponent] = []
    for component in clipped.components:
        if component.first_parameter_range is not None:
            lower = max(0.0, component.first_parameter_range.lower)
            upper = min(length, component.first_parameter_range.upper)
            if upper < lower - tolerance:
                continue
            parameters = (lower / length, upper / length)
            witnesses = tuple(start + parameter * vector for parameter in parameters)
            surface = geometry.faces[face.id].surface
            if surface is None:
                return _qualified_result(
                    geometry,
                    edge,
                    face,
                    IntersectionKind.UNSUPPORTED,
                    diagnostics=("face_missing_support",),
                    tolerance_used=tolerance,
                )
            components.append(
                IntersectionComponent(
                    tuple(tuple(float(item) for item in point) for point in witnesses),
                    IntersectionQuality.VERIFIED_APPROXIMATE,
                    first_parameter_range=IntersectionParameterRange(*parameters),
                    first_parameter_path=tuple((value,) for value in parameters),
                    second_parameter_path=tuple(
                        _edge_contact_uv(geometry, face.id, point)
                        for point in witnesses
                    ),
                    direction=tuple(float(item) for item in vector / length),
                    max_residual=component.max_residual,
                    first_subparent=edge,
                    second_subparent=face,
                )
            )
            continue
        if component.first_parameter is None:
            continue
        physical = component.first_parameter[0]
        if physical < -tolerance or physical > length + tolerance:
            continue
        parameter = float(np.clip(physical / length, 0.0, 1.0))
        witness = start + parameter * vector
        surface = geometry.faces[face.id].surface
        if surface is None:
            return _qualified_result(
                geometry,
                edge,
                face,
                IntersectionKind.UNSUPPORTED,
                diagnostics=("face_missing_support",),
                tolerance_used=tolerance,
            )
        uv = _edge_contact_uv(geometry, face.id, witness)
        components.append(
            IntersectionComponent(
                (tuple(float(item) for item in witness),),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter=(parameter,),
                second_parameter=uv,
                first_parameter_path=((parameter,),),
                second_parameter_path=(uv,),
                max_residual=component.max_residual,
                first_subparent=edge,
                second_subparent=face,
            )
        )
    tolerance = max(tolerance, *(item.max_residual for item in added)) if added else tolerance
    if not components:
        return _qualified_result(
            geometry,
            edge,
            face,
            IntersectionKind.DISJOINT,
            diagnostics=("bounded_edge_outside_face_material",),
            tolerance_used=tolerance,
        )
    components.sort(
        key=lambda item: (
            (item.first_parameter_range.lower,)
            if item.first_parameter_range is not None
            else item.first_parameter or ()
        )
    )
    intervals = tuple(
        item for item in components if item.first_parameter_range is not None
    )
    if intervals:
        complete = any(
            item.first_parameter_range.lower <= geometry.tolerance.parameter
            and item.first_parameter_range.upper >= 1.0 - geometry.tolerance.parameter
            for item in intervals
        )
        return _qualified_result(
            geometry,
            edge,
            face,
            IntersectionKind.CONTAINED if complete else IntersectionKind.OVERLAP_CURVE,
            intervals,
            diagnostics=("edge_material_intervals",),
            dimension=IntersectionDimension.CURVE,
            tolerance_used=tolerance,
        )
    kind = (
        IntersectionKind.TOUCH_POINT
        if clipped.kind is IntersectionKind.TOUCH_POINT
        else IntersectionKind.CROSS
    )
    return _qualified_result(
        geometry,
        edge,
        face,
        kind,
        components,
        diagnostics=("bounded_edge_face_point",),
        tolerance_used=tolerance,
    )


def _swap_component_parents(component: IntersectionComponent) -> IntersectionComponent:
    return replace(
        component,
        first_parameter=component.second_parameter,
        second_parameter=component.first_parameter,
        first_parameter_range=component.second_parameter_range,
        second_parameter_range=component.first_parameter_range,
        first_parameter_path=component.second_parameter_path,
        second_parameter_path=component.first_parameter_path,
        first_region=component.second_region,
        second_region=component.first_region,
        first_subparent=component.second_subparent,
        second_subparent=component.first_subparent,
        curve_traces=tuple(
            CertifiedCurveTrace(
                trace.points,
                trace.second_parameter_path,
                trace.first_parameter_path,
                trace.certificate,
                closed=trace.closed,
            )
            for trace in component.curve_traces
        ),
    )


def _query_admission(geometry: GeometryModel, handles: tuple[EntityHandle, ...]) -> str | None:
    """Decision 107 (Codex round): the decision-104 admission for every query that names a cylindrical or conical
    face (or a sheet holding one), before any shortcut. A no-op with both R4 contexts off; the refusal message, or
    None when admitted."""
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled

    if not (angular_patch_enabled() or trim_membership_enabled()):
        return None
    face_ids = []
    for handle in handles:
        if handle.kind == "face":
            face_ids.append(handle.id)
        elif handle.kind == "sheet" and handle.id in geometry.sheets:
            face_ids.extend(_sheet_face_ids(geometry, handle.id))
    surfaces = tuple(geometry.faces[i].surface for i in face_ids if i in geometry.faces)
    if not any(isinstance(s, (Cylinder, Cone)) for s in surfaces):
        return None
    from .r4_support_events import admit_r4_inputs
    try:
        admit_r4_inputs(tuple(s for s in surfaces if isinstance(s, (Plane, Cylinder, Cone))), what="query pair",
                        with_tolerance=False)
    except GeometryError as error:
        return str(error)
    return None


def query_intersection(
    geometry: GeometryModel,
    first: EntityHandle | EntityRef | tuple[str, int] | int,
    second: EntityHandle | EntityRef | tuple[str, int] | int,
    *,
    qualification: IntersectionQualificationPolicy | None = None,
) -> IntersectionResult:
    """Query a qualified intersection without mutating model state.

    New callers should pass model-bound handles.  Local refs/keys and bare
    face IDs remain accepted compatibility forms and are normalized before
    dispatch.  Unsupported operand pairs return a typed fail-closed result.
    """
    # The single-pair classifier never applies the sector endpoint incidence convention (docs/SECTOR_ENDPOINT_INCIDENCE.md)
    # on any path; an opted-in caller still gets main's refusals instead of the default route's unproved answers.
    from .r4_unproved_answer import single_pair_scope
    with single_pair_scope():
        return _query_intersection(geometry, first, second, qualification=qualification)


def _undecided_operands(geometry, first, second) -> IntersectionResult | None:
    """The answer when an operand is, or has, a face trimmed by surface intersection curves; else ``None``."""
    from .nurbs_intersection_faces import CurveTrimmedFaceUnavailable
    try:
        _require_ordinary_operands(geometry, (first, second))
    except CurveTrimmedFaceUnavailable as unavailable:
        return _qualified_result(geometry, first, second, IntersectionKind.UNCLASSIFIED, diagnostics=(str(unavailable),))
    return None


def _require_ordinary_operands(geometry, handles) -> None:
    """Refuse before any route starts when an operand is, or has, a face trimmed by surface intersection curves."""
    from .nurbs_intersection_faces import require_not_curve_trimmed
    for handle in handles:
        for face_id in ((handle.id,) if handle.kind == "face"
                        else _sheet_face_ids(geometry, handle.id) if handle.kind == "sheet" else ()):
            require_not_curve_trimmed(geometry, geometry.faces[face_id], "an intersection")


def _reaches_past_patch(geometry, handles) -> bool:
    """Whether a face of the operands goes on past the stored patch of its cylinder or cone."""
    for handle in handles:
        if handle.kind == "face":
            face_ids = (handle.id,)
        elif handle.kind == "sheet":
            face_ids = [geometry.face_uses[use].face_id for use in geometry.sheets[handle.id].face_use_ids]
        else:
            continue
        if any(geometry._past_patch(face_id, keep=True) is not None for face_id in face_ids):
            return True
    return False


def _ends_named(geometry, first, second) -> bool:
    """Whether the pair is answered as the angular patch and candidate trim decisions together answer it.

    They take a wall on its stored patch alone. A cap that ends with the patch says so (a ``native`` end), and only such
    an answer is given for a wall that goes on past it (``_only_named_ends``).
    """
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    return (first.kind == second.kind == "face" and first != second and angular_patch_enabled() and trim_membership_enabled()
            and _reaches_past_patch(geometry, (first, second)))


def _only_named_ends(geometry, result):
    if result.components and all(item.cap_event is not None and any(end.kind == "native" for end in item.cap_event.endpoints)
                                 for item in result.components):
        return result
    return _qualified_result(geometry, result.first_parent, result.second_parent, IntersectionKind.UNCLASSIFIED,
                             diagnostics=("r4_support_precondition", _CANDIDATE_TRIMS_PAST))


_CANDIDATE_TRIMS_PAST = "outline_past_patch: a face goes on past its stored patch, and the candidate trim decisions do not follow it"


def _require_plan_past_patch(geometry, handles) -> None:
    """A plan of candidate trim decisions with a wall past its patch: every pair with it is one with named ends."""
    for index, first in enumerate(handles):
        for second in handles[index + 1:]:
            if _reaches_past_patch(geometry, (first, second)) and not (
                    _ends_named(geometry, first, second) and query_intersection(geometry, first, second).classified):
                _require_default_trims()


def _require_default_trims() -> None:
    """The candidate trim decisions take a face that goes on past its stored patch on the patch alone, or refuse it."""
    from .r4_trim_membership import trim_membership_enabled
    if trim_membership_enabled():
        raise GeometryError(_CANDIDATE_TRIMS_PAST)


# The operand pairs of ``_query_intersection`` that hold a face.
_COVERED_PAIRS = (("face",), ("edge", "face"), ("face", "member"), ("member", "sheet"))


def _on_covers(geometry, first, second, ask):
    """``ask(model)`` of a pair of which a face goes on past its stored patch, with the parameters of the stored surfaces.

    ``None`` when both are ordinary; a refusal is an unclassified result.
    """
    def refused(error):
        return _qualified_result(geometry, first, second, IntersectionKind.UNCLASSIFIED,
                                 diagnostics=("r4_support_precondition", str(error)))
    if first == second or tuple(sorted({first.kind, second.kind})) not in _COVERED_PAIRS:
        return None                         # a face is itself on any patch; other pairs have no answer on any
    with geometry._undisturbed():
        try:
            if not _reaches_past_patch(geometry, (first, second)):
                return None
            _require_default_trims()
            if first.kind == second.kind == "face":
                from .curved_intersections import _pinned_axial_end
                pinned = _pinned_axial_end(geometry, first, second)
                if pinned is not None:
                    return pinned
            made, stored = geometry._covered_query(first, second)
        except GeometryError as error:
            return refused(error)
        return stored(ask(made))


def _query_intersection(geometry, first, second, *, qualification=None):
    if not isinstance(geometry, GeometryModel):
        raise TypeError("query_intersection needs a GeometryModel")
    qualified_policy = (
        DEFAULT_INTERSECTION_QUALIFICATION_POLICY
        if qualification is None
        else qualification
    )
    if not isinstance(qualified_policy, IntersectionQualificationPolicy):
        raise GeometryError(
            "qualification must be IntersectionQualificationPolicy"
        )
    revision = geometry.revision
    first_handle = _normalize_operand(geometry, first)
    second_handle = _normalize_operand(geometry, second)
    pair = (first_handle.kind, second_handle.kind)
    undecided = _undecided_operands(geometry, first_handle, second_handle)
    if undecided is not None:
        return undecided
    refusal = _query_admission(geometry, (first_handle, second_handle))
    try:
        with_ends = refusal is None and _ends_named(geometry, first_handle, second_handle)
    except GeometryError as error:                      # a wall past its patch that no other patch holds
        with_ends, refusal = False, str(error)
    if refusal is None and not with_ends:
        covered = _on_covers(geometry, first_handle, second_handle, lambda made: _query_intersection(
            made, first_handle, second_handle, qualification=qualified_policy))
        if covered is not None:
            return covered
    if refusal is not None:
        result = _qualified_result(geometry, first_handle, second_handle, IntersectionKind.UNCLASSIFIED,
                                   diagnostics=("r4_support_precondition", refusal))
    elif pair == ("face", "face"):
        from .bounded_nurbs import handles_bounded, query_pair
        bounded = handles_bounded(geometry, (first_handle, second_handle))
        result = (query_pair(geometry, first_handle, second_handle, qualified_policy) if bounded else
                  _query_face_face(geometry, first_handle, second_handle, qualified_policy))
        from .curved_intersections import NURBS_FACE_PAIR_REFUSAL
        r4_refused = ("r4_support_precondition" in result.diagnostics
                      or (result.certificate is not None and result.certificate.algorithm.startswith("r4_")))
        # The exact pair engine has no NurbsSurface family: it would replace the reason with another one.
        if (not bounded and not result.classified and not r4_refused
                and BOUNDARY_CURVE_REFUSAL not in result.diagnostics
                and NURBS_FACE_PAIR_REFUSAL not in result.diagnostics):
            from .material_pair import domains_for_pair, query_exact_pair
            try:
                domains_for_pair(geometry, first_handle, second_handle)
            except GeometryError:
                pass
            else:
                from .r4_legacy_plane_cylinder import sector_endpoint_incidence_suspended
                with sector_endpoint_incidence_suspended():
                    result = query_exact_pair(geometry,first_handle,second_handle)
    elif pair == ("edge", "edge"):
        result = _query_edge_edge(
            geometry, first_handle, second_handle, qualified_policy
        )
    elif pair == ("edge", "face"):
        result = _query_edge_face(
            geometry, first_handle, second_handle, qualified_policy
        )
    elif pair == ("face", "edge"):
        from ._r4_curve_face import CONE_CURVE_TRIM_ALGORITHMS, CYLINDER_CURVE_TRIM_ALGORITHMS

        forward = _query_edge_face(
            geometry, second_handle, first_handle, qualified_policy
        )
        components = tuple(_swap_component_parents(item) for item in forward.components)
        if (forward.certificate is not None
                and forward.certificate.algorithm in (*CYLINDER_CURVE_TRIM_ALGORITHMS, *CONE_CURVE_TRIM_ALGORITHMS)):
            result = replace(forward, first_parent=first_handle, second_parent=second_handle,
                             components=components)
        else:
            result = _qualified_result(
                geometry,
                first_handle,
                second_handle,
                forward.kind,
                components,
                diagnostics=forward.diagnostics,
                dimension=forward.dimension,
                tolerance_used=forward.tolerance_used,
            )
    elif pair == ("member", "member"):
        result = _query_member_member(
            geometry, first_handle, second_handle, qualified_policy
        )
    elif pair in (("member", "face"), ("member", "sheet")):
        face_ids = (
            (second_handle.id,)
            if second_handle.kind == "face"
            else _sheet_face_ids(geometry, second_handle.id)
        )
        result = _query_member_material(
            geometry,
            first_handle,
            second_handle,
            face_ids,
            qualified_policy,
        )
    elif pair in (("face", "member"), ("sheet", "member")):
        face_ids = (
            (first_handle.id,)
            if first_handle.kind == "face"
            else _sheet_face_ids(geometry, first_handle.id)
        )
        forward = _query_member_material(
            geometry,
            second_handle,
            first_handle,
            face_ids,
            qualified_policy,
        )
        components = tuple(_swap_component_parents(item) for item in forward.components)
        result = _qualified_result(
            geometry,
            first_handle,
            second_handle,
            forward.kind,
            components,
            diagnostics=forward.diagnostics,
            dimension=forward.dimension,
            tolerance_used=forward.tolerance_used,
        )
        if forward.certificate is not None and not forward.certificate.complete:
            result = replace(result, certificate=forward.certificate)
    else:
        result = _qualified_result(
            geometry,
            first_handle,
            second_handle,
            IntersectionKind.UNSUPPORTED,
            diagnostics=(
                f"intersection operand pair {first_handle.kind}/{second_handle.kind} "
                "is unsupported",
            ),
        )
    if geometry.revision != revision:
        raise RuntimeError("intersection query unexpectedly mutated the geometry model")
    return _only_named_ends(geometry, result) if with_ends else result


def _normalize_intersection_policy(policy: object) -> object:
    if policy is None:
        raise GeometryError("imprint planning requires an explicit policy")
    from .structural import ConnectionIntent

    if isinstance(policy, (MutationPolicy, ConnectionIntent)):
        return policy
    for enum_type in (MutationPolicy, ConnectionIntent):
        try:
            return enum_type(policy)  # type: ignore[call-arg]
        except (TypeError, ValueError):
            continue
    raise GeometryError(f"invalid intersection policy {policy!r}")


def _policy_name(policy: object) -> str:
    value = getattr(policy, "value", policy)
    return str(value)


def _intersection_pair_family(
    first_parent: EntityHandle, second_parent: EntityHandle
) -> str:
    pair = (first_parent.kind, second_parent.kind)
    if pair == ("face", "face"):
        return "face_face"
    if pair == ("member", "member"):
        return "member_member"
    if set(pair) == {"member", "face"} or set(pair) == {"member", "sheet"}:
        return "member_material"
    raise GeometryError(
        f"intersection planning does not support operand pair "
        f"{first_parent.kind}/{second_parent.kind}"
    )


def _preflight_intersection_policy(
    first_parent: EntityHandle,
    second_parent: EntityHandle,
    policy: object,
) -> str:
    """Validate a policy against the persistent operation for one pair."""

    family = _intersection_pair_family(first_parent, second_parent)
    policy_value = _policy_name(policy)
    allowed = {
        "face_face": frozenset(("reject", "reuse_existing", "imprint", "connect")),
        "member_member": frozenset(
            (
                "reject",
                "reuse_existing",
                "connect",
                "keep_disconnected",
                "contact_only",
                "imprint",
            )
        ),
        "member_material": frozenset(
            (
                "reject",
                "reuse_existing",
                "connect",
                "keep_disconnected",
                "contact_only",
                "imprint",
            )
        ),
    }[family]
    if policy_value not in allowed:
        raise GeometryError(
            f"policy {policy_value!r} is not valid for intersection pair "
            f"{first_parent.kind}/{second_parent.kind}"
        )
    return family


def _touches_placed_once(geometry, result: IntersectionResult, batch_plan) -> bool:
    """Whether the batch plan has exactly the point contacts of a member/material query, face by face."""

    if batch_plan is None or result.dimension is not IntersectionDimension.POINT:
        return False
    placed = [contact for contact in batch_plan.contacts if contact.face_id is not None]
    for component in result.components:
        faces = {part.id for part in (component.first_subparent, component.second_subparent)
                 if part is not None and part.kind == "face"}
        near = [contact for contact in placed if contact.face_id in faces
                and math.dist(contact.position, component.witnesses[0]) <= geometry.tolerance.merge_length]
        if len(near) != 1:
            return False
        placed.remove(near[0])
    return not placed


def _left_loose(geometry, member_id: int, material, components, *, member_first: bool) -> bool:
    """Whether some contact of a member with a plate has no attachment to that plate, or a stretch only in part."""

    resolved = geometry.resolve_handle(material).resolved
    faces = {item.id for item in resolved if item.kind == "face"}
    sheets = {item.id for item in resolved if item.kind == "sheet"}
    faces.update(geometry.face_uses[use].face_id for sheet in sheets for use in geometry.sheets[sheet].face_use_ids)

    def on_plate(item):
        kind, target = item.target_kind.value, item.target_id
        return (kind == "face" and target in faces or kind == "sheet" and target in sheets
                or kind == "edge" and not faces.isdisjoint(geometry.faces_using_edge(target))
                or kind == "vertex" and any(target in (geometry.edges[side.edge].start, geometry.edges[side.edge].end)
                                            for face in faces for loop in (geometry.faces[face].loop,
                                                                           *geometry.faces[face].holes) for side in loop))

    length = sum(geometry.edge_length(geometry.member_edge_uses[use].edge_id)
                 for use in geometry.members[member_id].edge_use_ids)
    slack = 4.0 * geometry.tolerance.merge_length / length
    attached = sorted((item.member_range.start, item.member_range.end) for item in geometry.attachments.values()
                      if item.source_kind == "member" and item.source_id == member_id and on_plate(item))
    for component in components:
        place = _range_from_component(component, first=member_first)
        low, high = place.start, place.end
        reached = low if any(start <= low + slack and end >= low - slack for start, end in attached) else -math.inf
        for start, end in attached:
            if start <= reached + slack:
                reached = max(reached, end)
        if reached < high - slack:
            return True
    return False


def _unsupported_imprint_result(
    result: IntersectionResult, diagnostic: str
) -> IntersectionResult:
    """Preserve a valid query while making a mutation limitation explicit."""

    return IntersectionResult(
        IntersectionKind.UNSUPPORTED,
        diagnostics=(*result.diagnostics, str(diagnostic)),
        first_parent=result.first_parent,
        second_parent=result.second_parent,
        tolerance_used=result.tolerance_used,
    )


def _face_imprint_limitation(
    geometry: GeometryModel, result: IntersectionResult
) -> str | None:
    """Return a typed pre-plan limitation for unsupported semantic remaps."""

    assert result.first_parent is not None and result.second_parent is not None
    face_ids = (result.first_parent.id, result.second_parent.id)
    for face_id in face_ids:
        attachments = geometry.attachments_for_face(face_id)
        if attachments and result.dimension is IntersectionDimension.REGION:
            return (
                f"face {face_id} has attachments {list(attachments)} whose "
                "region-fragment parameters require an explicit remap"
            )
        face = geometry.faces[face_id]
        for edge_id in sorted(
            {item.edge for loop in (face.loop,) + face.holes for item in loop}
        ):
            member_ids = geometry.members_using_edge(edge_id)
            edge_attachments = tuple(
                sorted(geometry._target_attachments.get(("edge", edge_id), ()))  # noqa: SLF001
            )
            if edge_attachments or (
                result.dimension is IntersectionDimension.REGION and member_ids
            ):
                return (
                    f"face {face_id} boundary edge {edge_id} has member owners "
                    f"{list(member_ids)} or attachments {list(edge_attachments)} "
                    "whose parameters require an explicit remap"
                )
    return None


def _require_persistent_face_stations(result: IntersectionResult) -> None:
    if result.certificate is None:
        return
    if (result.certificate.algorithm == "r4_certified_coincident_rectangles"
            and result.dimension is IntersectionDimension.REGION):
        raise GeometryError("positive-area overlap requires an explicit ownership policy")
    if result.certificate.algorithm == "r4_certified_radical_parallel_crossing":
        raise GeometryError("transverse generator lacks exact rational stations for a persistent face edit")


def plan_imprint(
    geometry: GeometryModel,
    result_or_first: IntersectionResult | EntityHandle | EntityRef | tuple[str, int] | int,
    second: EntityHandle | EntityRef | tuple[str, int] | int | None = None,
    *,
    policy: object,
    qualification: IntersectionQualificationPolicy | None = None,
) -> ImprintPlan:
    """Create an immutable deterministic plan without changing the model."""

    revision = geometry.revision
    qualified_policy = (
        DEFAULT_INTERSECTION_QUALIFICATION_POLICY
        if qualification is None
        else qualification
    )
    if not isinstance(qualified_policy, IntersectionQualificationPolicy):
        raise GeometryError(
            "qualification must be IntersectionQualificationPolicy"
        )
    normalized_policy = _normalize_intersection_policy(policy)
    if isinstance(result_or_first, IntersectionResult):
        if second is not None:
            raise GeometryError("second operand cannot accompany an IntersectionResult")
        result = result_or_first
        if result.first_parent is None or result.second_parent is None:
            raise GeometryError("an imprint query result needs model-bound parents")
        first_parent, second_parent = result.first_parent, result.second_parent
        for parent in (first_parent, second_parent):
            resolution = geometry.resolve_handle(parent)
            if resolution.status is not ResolutionStatus.ACTIVE:
                raise GeometryError("imprint plan parents must still be active")
        if _reaches_past_patch(geometry, (first_parent, second_parent)):
            # An answer for the stored patch alone (of an earlier release, or made by hand) is not one for the face,
            # nor is one given before either operand was changed.
            def contacts(answer):
                return (answer.kind, answer.dimension, [np.asarray(item.witnesses, dtype=float).tolist() for item in answer.components])
            fresh = query_intersection(geometry, first_parent, second_parent, qualification=qualified_policy)
            if contacts(fresh) != contacts(result):
                raise GeometryError("the given result is not that of a face that goes on past its stored patch")
            result = fresh
    else:
        if second is None:
            raise GeometryError("plan_imprint needs two operands or a qualified result")
        result = query_intersection(
            geometry, result_or_first, second, qualification=qualified_policy
        )
        assert result.first_parent is not None and result.second_parent is not None
        first_parent, second_parent = result.first_parent, result.second_parent

    policy_value = _policy_name(normalized_policy)
    family = _preflight_intersection_policy(
        first_parent, second_parent, normalized_policy
    )
    if policy_value in ("connect", "imprint", "reuse_existing"):
        _require_persistent_face_stations(result)
    if (policy_value in ("connect", "imprint") and result.certificate is not None
            and result.certificate.algorithm == "r4_nonparallel_cylinder_source_events"
            and result.dimension in (IntersectionDimension.CURVE,IntersectionDimension.POINT)):
        from .batch_intersections import plan_intersections
        operands = tuple(sorted((first_parent, second_parent)))
        batch = plan_intersections(geometry,operands,policy=normalized_policy,_closed_cuts=False)
        if not batch.skew_contacts:
            raise GeometryError("nonparallel cylinder imprint lacks a persistent source graph")
        fresh = query_intersection(geometry,first_parent,second_parent,qualification=qualified_policy)
        if not fresh.classified or fresh.dimension is not result.dimension:
            raise GeometryError("nonparallel cylinder imprint query is no longer certified")
        return ImprintPlan(geometry.model_id,revision,first_parent,second_parent,fresh,normalized_policy,
                           ImprintOperation.FACE_IMPRINT,
                           (ExpectedImprintChange("create_or_reuse",
                            "edge" if fresh.dimension is IntersectionDimension.CURVE else "vertex",operands),),
                           operands,qualified_policy,batch)
    same_parent = first_parent == second_parent
    no_geometric_intersection = result.kind is IntersectionKind.DISJOINT
    pair = {first_parent.kind, second_parent.kind}
    batch_plan = None
    from .bounded_nurbs import handles_bounded, plan_bounded
    if (policy_value in ('connect', 'imprint')
            and handles_bounded(geometry, (first_parent, second_parent))):
        # The bounded owner requalifies the literal source definitions.  A
        # caller-supplied query is never geometric authority for publication.
        batch_plan = plan_bounded(geometry, tuple(sorted((first_parent, second_parent))),
                                  normalized_policy, qualified_policy, check_faces_once=False)
        fresh = query_intersection(geometry, first_parent, second_parent,
                                   qualification=qualified_policy)
        if not fresh.classified:
            raise GeometryError('bounded imprint query is not certified')
        return ImprintPlan(geometry.model_id, revision, first_parent, second_parent,
                           fresh, normalized_policy, ImprintOperation.FACE_IMPRINT,
                           (), tuple(sorted((first_parent, second_parent))),
                           qualified_policy, batch_plan)
    if same_parent or no_geometric_intersection:
        operation = ImprintOperation.NO_TOPOLOGY
        changes = ()
    elif first_parent.kind == second_parent.kind == "face":
        # A qualified face/face curve with CONNECT intent is the persistent
        # shell/sheet T-junction operation.  It uses the same B-rep imprint as
        # explicit IMPRINT, including FaceUse/Coedge replacement, so callers
        # never need to infer shell coupling from coincident coordinates.
        connect_geometry = (
            policy_value == "connect"
            and result.classified
            and result.dimension in (
                IntersectionDimension.POINT,
                IntersectionDimension.CURVE,
                IntersectionDimension.REGION,
            )
        )
        if (
            policy_value == "connect"
            and result.classified
            and result.dimension not in (
                IntersectionDimension.POINT,
                IntersectionDimension.CURVE,
                IntersectionDimension.REGION,
            )
        ):
            result = _unsupported_imprint_result(
                result,
                "face-face CONNECT requires a qualified point, curve or coincident "
                "region intersection",
            )
        if (
            policy_value == "imprint"
            and result.classified
            and result.dimension not in (
                IntersectionDimension.POINT,
                IntersectionDimension.CURVE,
                IntersectionDimension.REGION,
            )
        ):
            result = _unsupported_imprint_result(
                result,
                "face-face IMPRINT requires a qualified curve or region; "
                "point-only contact creates no persistent face topology",
            )
        reuse_components = (
            _shared_edges_for_components(
                geometry,
                first_parent.id,
                second_parent.id,
                result.components,
                result.tolerance_used or geometry.tolerance.length,
            )
            if policy_value == "reuse_existing"
            and result.classified
            and result.dimension is IntersectionDimension.CURVE
            else ()
        )
        wants_face_imprint = (
            policy_value == "imprint"
            or connect_geometry
            or len(reuse_components) == len(result.components) > 0
        )
        if wants_face_imprint and result.classified:
            from .material_pair import classified_by_exact_engine, domains_for_pair, recovered_extrusion
            try:
                pair_domains = domains_for_pair(geometry, first_parent, second_parent)
            except GeometryError:
                general_domains = False
            else:
                general_domains = result.dimension in (IntersectionDimension.POINT,IntersectionDimension.CURVE)
                if general_domains and any(recovered_extrusion(geometry, domain) for domain in pair_domains):
                    # A wall recovered from extrude() topology keeps the established imprint planning wherever the
                    # established query classified the pair; the exact engine plans only what it classified itself.
                    general_domains = classified_by_exact_engine(result)
            if general_domains and policy_value in ('connect','imprint'):
                from .batch_intersections import plan_intersections
                from .material_pair import pair_plan_operands
                batch_plan = plan_intersections(geometry,pair_plan_operands(geometry,first_parent,second_parent),
                                                 policy=normalized_policy,_closed_cuts=False)
            limitation = None if batch_plan is not None else _face_imprint_limitation(geometry, result)
            if limitation is not None:
                result = _unsupported_imprint_result(result, limitation)
        operation = (
            ImprintOperation.FACE_IMPRINT
            if wants_face_imprint and result.classified
            else ImprintOperation.NO_TOPOLOGY
        )
        changes = (
            (
                ExpectedImprintChange(
                    "create_or_reuse", "edge", (first_parent, second_parent)
                ),
                ExpectedImprintChange("fragment", "face", (first_parent,)),
                ExpectedImprintChange("fragment", "face", (second_parent,)),
            )
            if operation is ImprintOperation.FACE_IMPRINT
            else ()
        )
    elif pair == {"member"}:
        general_points=(policy_value in ('connect','imprint') and result.classified
                        and result.dimension is IntersectionDimension.POINT
                        and bool(result.components))
        if general_points and len(result.components)>1:
            fresh=query_intersection(geometry,first_parent,second_parent)
            consistent=(len(fresh.components)==len(result.components) and all(
                np.allclose(original.first_parameter,current.first_parameter,
                            rtol=0.,atol=geometry.tolerance.parameter)
                and np.allclose(original.second_parameter,current.second_parameter,
                                rtol=0.,atol=geometry.tolerance.parameter)
                and np.allclose(original.witnesses,current.witnesses,
                                rtol=0.,atol=result.tolerance_used)
                for original,current in zip(result.components,fresh.components)))
            if not consistent:
                general_points=False
        if general_points:
            from .batch_intersections import plan_intersections
            batch_plan=plan_intersections(geometry,(first_parent,second_parent),policy=normalized_policy,_closed_cuts=False)
        general_relations = (policy_value in ('contact_only','keep_disconnected','reuse_existing')
                             and result.classified and bool(result.components))
        existing_relation = None
        if policy_value != "reject" and result.classified:
            existing_relation = (
                _reuse_existing_member_junction(
                    geometry, first_parent.id, second_parent.id, result
                )
                if policy_value == "reuse_existing"
                else _existing_member_junction(
                    geometry,
                    first_parent.id,
                    second_parent.id,
                    normalized_policy,
                    _junction_kind_for_result(result),
                    result=result,
                )
            )
        if policy_value == "reuse_existing" and existing_relation is None:
            operation = ImprintOperation.NO_TOPOLOGY
            changes = ()
        else:
            if (
                existing_relation is None
                and policy_value != "reject"
                and result.classified
                and len(result.components) != 1
                and not general_points and not general_relations
            ):
                result = _unsupported_imprint_result(
                    result,
                    "member connection planning currently requires exactly one "
                    "qualified intersection component",
                )
            elif (
                existing_relation is None
                and policy_value in ("connect", "imprint")
                and result.classified
                and result.dimension is not IntersectionDimension.POINT
            ):
                result = _unsupported_imprint_result(
                    result,
                    "connected member overlap requires an explicit qualified "
                    "overlap-topology operation",
                )
            operation = (
                ImprintOperation.NO_TOPOLOGY
                if policy_value == "reject" or not result.classified
                else ImprintOperation.MEMBER_CONNECTION
            )
            changes = (
                ExpectedImprintChange(
                    "create_or_reuse", "junction", (first_parent, second_parent)
                ),
            )
            if policy_value in ("connect", "imprint"):
                changes = (
                    ExpectedImprintChange("split_or_reuse", "edge", (first_parent, second_parent)),
                    *changes,
                )
    elif "member" in pair and pair & {"face", "sheet"}:
        from .r4_trim_membership import trim_membership_enabled

        material = second_parent if first_parent.kind == "member" else first_parent
        material_faces = ((material.id,) if material.kind == "face" else tuple(
            geometry.face_uses[identifier].face_id
            for identifier in geometry.sheets[material.id].face_use_ids))
        batch_surfaces = (Plane,Cylinder,Cone) if trim_membership_enabled() else (Plane,Cylinder)
        shared_material = (policy_value in ("connect", "imprint") and result.classified
                           and bool(result.components)
                           and result.dimension in (IntersectionDimension.POINT,IntersectionDimension.CURVE)
                           and all(isinstance(geometry.faces[identifier].surface,batch_surfaces)
                                   for identifier in material_faces))
        if shared_material:
            from .batch_intersections import plan_intersections
            batch_plan=plan_intersections(geometry,(first_parent,second_parent),policy=normalized_policy,_closed_cuts=False)
        from ._curve_plane_contacts import CURVE_TOUCHES_FLAT_FACE

        if (policy_value in ("connect", "imprint") and CURVE_TOUCHES_FLAT_FACE in result.diagnostics
                and not _touches_placed_once(geometry, result, batch_plan)):
            # The batch roots are exact zeros: rounding turns a touch into none (nothing would be
            # connected) or into two a few nanometres apart (the face would be split at both).
            batch_plan = None
            result = _unsupported_imprint_result(
                result, "member touches a flat face and the connection planner does not place that touch once")
        classification_limitation = (
            _member_sheet_preflight_supported(
                geometry, first_parent, second_parent, result
            )
            if result.classified and result.components and batch_plan is None
            else None
        )
        if classification_limitation is not None:
            result = _unsupported_imprint_result(
                result, classification_limitation
            )
            operation = ImprintOperation.NO_TOPOLOGY
            changes = ()
        elif not result.classified:
            operation = ImprintOperation.NO_TOPOLOGY
            changes = ()
        elif len(result.components) == 0:
            operation = ImprintOperation.NO_TOPOLOGY
            changes = ()
        elif policy_value == "reuse_existing":
            provisional = ImprintPlan(
                geometry.model_id,
                revision,
                first_parent,
                second_parent,
                result,
                normalized_policy,
                ImprintOperation.MEMBER_SHEET_RELATION,
            )
            existing_relations = _existing_member_sheet_relations(
                geometry, provisional, result
            )
            operation = (
                ImprintOperation.MEMBER_SHEET_RELATION
                if existing_relations is not None
                else ImprintOperation.NO_TOPOLOGY
            )
            changes = ()
        else:
            operation = (
                ImprintOperation.NO_TOPOLOGY
                if policy_value == "reject"
                else ImprintOperation.MEMBER_SHEET_RELATION
            )
            changes = (
                ExpectedImprintChange(
                    "create_or_reuse", "attachment", (first_parent, second_parent)
                ),
            )
    else:  # pragma: no cover - pair family is closed by preflight
        raise GeometryError(f"unsupported intersection planning family {family}")
    affected = {
        first_parent,
        second_parent,
        *(
            parent
            for component in result.components
            for parent in (component.first_subparent, component.second_subparent)
            if parent is not None
        ),
    }
    plan = ImprintPlan(
        geometry.model_id,
        revision,
        first_parent,
        second_parent,
        result,
        normalized_policy,
        operation,
        tuple(changes),
        tuple(sorted(affected)),
        qualified_policy,
        batch_plan,
    )
    if geometry.revision != revision:
        raise RuntimeError("imprint planning unexpectedly mutated the geometry model")
    return plan


def _resolve_plan_parent(
    geometry: GeometryModel, handle: EntityHandle
) -> EntityHandle:
    resolution = geometry.resolve_handle(handle)
    if resolution.status is not ResolutionStatus.ACTIVE:
        raise GeometryError(
            f"imprint plan is stale: {handle.kind}{handle.id} is "
            f"{resolution.status.value}"
        )
    return handle


def _active_handle_for_subparent(
    geometry: GeometryModel, handle: EntityHandle | None
) -> EntityHandle | None:
    if handle is None:
        return None
    resolution = geometry.resolve_handle(handle)
    if resolution.status is ResolutionStatus.ACTIVE:
        return handle
    if resolution.status is ResolutionStatus.REPLACED:
        return next(
            (item for item in resolution.resolved if item.kind == handle.kind),
            None,
        )
    return None


def _junction_kind_for_result(result: IntersectionResult):
    from .structural import JunctionKind

    if result.kind in (
        IntersectionKind.COINCIDENT,
        IntersectionKind.CONTAINED,
        IntersectionKind.OVERLAP_CURVE,
    ):
        return JunctionKind.OVERLAP
    if (
        result.dimension is IntersectionDimension.POINT
        and len(result.components) == 1
        and _member_component_has_endpoint(result.components[0])
    ):
        return JunctionKind.ENDPOINT
    return JunctionKind.CROSSING


def _parameter_is_endpoint(value: float) -> bool:
    return value <= 0.0 or value >= 1.0


def _member_component_has_endpoint(component: IntersectionComponent) -> bool:
    """Whether either participating Member meets at one of its endpoints."""

    for value in (component.first_parameter, component.second_parameter):
        if value is not None and len(value) == 1 and _parameter_is_endpoint(
            float(value[0])
        ):
            return True
    return False


def _member_component_result(result,component):
    point=(component.first_parameter is not None and component.second_parameter is not None
           and component.first_parameter_range is None and component.second_parameter_range is None)
    return replace(result,components=(component,),
        dimension=IntersectionDimension.POINT if point else IntersectionDimension.CURVE,
        kind=(IntersectionKind.TOUCH_POINT if _member_component_has_endpoint(component)
              else IntersectionKind.CROSS) if point else IntersectionKind.OVERLAP_CURVE)


def _member_relation_matches(geometry,junction,first,second,result):
    from .structural import JunctionKind
    if len(result.components)!=1:
        return False
    if result.dimension is IntersectionDimension.POINT:
        if junction.kind not in (JunctionKind.ENDPOINT,JunctionKind.CROSSING,JunctionKind.MULTI_WAY):
            return False
    elif junction.kind is not JunctionKind.OVERLAP:
        return False
    component=result.components[0]
    tolerance=geometry.tolerance.parameter
    for member,is_first in ((first,True),(second,False)):
        expected=_range_from_component(component,first=is_first)
        if not any(use.member_id==member
                   and abs(use.member_range.start-expected.start)<=tolerance
                   and abs(use.member_range.end-expected.end)<=tolerance
                   for use in junction.member_uses):
            return False
    return True


def _reuse_existing_member_junction(
    geometry: GeometryModel,
    first_member: int,
    second_member: int,
    result: IntersectionResult,
):
    """Return any compatible pre-existing member relation, regardless intent."""

    if len(result.components)>1:
        matches=tuple(_reuse_existing_member_junction(geometry,first_member,second_member,
                      _member_component_result(result,component)) for component in result.components)
        return matches[0] if all(item is not None for item in matches) else None

    from .structural import JunctionKind

    required_kind = _junction_kind_for_result(result)
    candidate_ids = set(
        geometry._member_junctions.get(first_member, ())  # noqa: SLF001
    )
    candidate_ids.intersection_update(
        geometry._member_junctions.get(second_member, ())  # noqa: SLF001
    )
    compatible = {
        JunctionKind.ENDPOINT: frozenset((JunctionKind.ENDPOINT,)),
        JunctionKind.CROSSING: frozenset((JunctionKind.CROSSING,)),
        JunctionKind.OVERLAP: frozenset((JunctionKind.OVERLAP,)),
    }[required_kind]
    return next(
        (
            geometry.junctions[junction_id]
            for junction_id in sorted(candidate_ids)
            if set(geometry.junctions[junction_id].member_ids)
            == {first_member, second_member}
            and _member_relation_matches(geometry,geometry.junctions[junction_id],
                                          first_member,second_member,result)
        ),
        None,
    )


def _range_from_component(
    component: IntersectionComponent,
    *,
    first: bool,
):
    from .structural import ParameterRange

    interval = (
        component.first_parameter_range
        if first
        else component.second_parameter_range
    )
    parameter = (
        component.first_parameter if first else component.second_parameter
    )
    if interval is not None:
        lower = float(np.clip(interval.lower, 0.0, 1.0))
        upper = float(np.clip(interval.upper, 0.0, 1.0))
        return ParameterRange(lower, upper)
    if parameter is None:
        raise GeometryError("intersection component is missing parent parameters")
    return ParameterRange.point(float(np.clip(parameter[0], 0.0, 1.0)))


def _existing_member_junction(
    geometry: GeometryModel,
    first_member: int,
    second_member: int,
    intent: object,
    kind: object,
    *, result=None,
):
    if result is not None and len(result.components)>1:
        matches=tuple(_existing_member_junction(geometry,first_member,second_member,intent,
                      _junction_kind_for_result(selected),result=selected)
                      for component in result.components
                      for selected in (_member_component_result(result,component),))
        return matches[0] if all(item is not None for item in matches) else None
    intent_value = _policy_name(intent)
    candidate_ids = set(geometry._member_junctions.get(first_member, ()))  # noqa: SLF001
    candidate_ids.intersection_update(
        geometry._member_junctions.get(second_member, ())  # noqa: SLF001
    )
    for junction_id in sorted(candidate_ids):
        junction = geometry.junctions[junction_id]
        if set(junction.member_ids) != {first_member, second_member}:
            continue
        if result is None and junction.kind != kind:
            continue
        if result is not None and not _member_relation_matches(geometry,junction,
                                                    first_member,second_member,result):
            continue
        existing_intent = getattr(junction, "connection_intent", None)
        if existing_intent is None:
            existing_intent = junction.metadata.to_dict().get("connection_intent")
        if _policy_name(existing_intent) == intent_value:
            return junction
    return None


def _member_connection_application(
    geometry: GeometryModel,
    plan: ImprintPlan,
    revalidated: IntersectionResult,
) -> tuple[tuple[EntityHandle, ...], bool]:
    from .structural import (
        AttachmentEvidence,
        AttachmentKind,
        AttachmentTargetKind,
        ConnectionIntent,
        JunctionKind,
        JunctionMemberUse,
    )

    def relation_handles(junction) -> tuple[EntityHandle, ...]:
        return tuple(
            (
                *(geometry.handle("attachment", item) for item in junction.attachment_ids),
                geometry.handle("junction", junction.id),
            )
        )

    first, second = plan.first_parent, plan.second_parent
    if first.kind != "member" or second.kind != "member":
        raise GeometryError("member connection plan requires two Members")
    if not revalidated.components:
        raise GeometryError("member connection needs a qualified component")
    intent = ConnectionIntent(_policy_name(plan.policy))
    if intent is ConnectionIntent.REJECT:
        raise GeometryError("intersection mutation rejected by policy")
    if len(revalidated.components)>1:
        relations=set()
        reused=True
        for component in revalidated.components:
            selected=_member_component_result(revalidated,component)
            made,was_reused=_member_connection_application(geometry,plan,selected)
            relations.update(made)
            reused=reused and was_reused
        return tuple(sorted(relations)),reused
    if intent is ConnectionIntent.REUSE_EXISTING:
        existing = _reuse_existing_member_junction(
            geometry, first.id, second.id, revalidated
        )
        if existing is None:
            raise GeometryError(
                "REUSE_EXISTING requires a compatible existing member junction"
            )
        return relation_handles(existing), True
    junction_kind = _junction_kind_for_result(revalidated)
    existing = _existing_member_junction(
        geometry, first.id, second.id, intent, junction_kind, result=revalidated
    )
    if existing is not None:
        return relation_handles(existing), True
    component = revalidated.components[0]
    if intent in (ConnectionIntent.CONNECT, ConnectionIntent.IMPRINT):
        if revalidated.dimension is not IntersectionDimension.POINT:
            raise GeometryError(
                "connected member overlap is unsupported; use an explicit "
                "disconnected/contact policy or qualified overlap operation"
            )
        edge_handles = (
            _active_handle_for_subparent(geometry, component.first_subparent),
            _active_handle_for_subparent(geometry, component.second_subparent),
        )
        parameters = (component.first_parameter, component.second_parameter)
        if any(item is None for item in edge_handles) or any(
            item is None for item in parameters
        ):
            raise GeometryError("connected member crossing lacks edge parameters")
        shared_vertex: int | None = None
        for edge_handle, parameter in zip(edge_handles, parameters):
            assert edge_handle is not None and parameter is not None
            edge = geometry.edges[edge_handle.id]
            edge_parameter = float(parameter[0])
            # Component parent parameters are member parameters.  Convert by
            # locating the participating use preserved in the subparent.
            use = next(
                item
                for item in geometry.member_edge_uses.values()
                if item.edge_id == edge_handle.id
                and item.member_id in (first.id, second.id)
                and item.parent_range.contains(edge_parameter, tolerance=geometry.tolerance.parameter)
            )
            local = (
                (edge_parameter - use.parent_range.start)
                / use.parent_range.length
            )
            from .structural import Orientation

            if use.orientation is Orientation.REVERSED:
                local = 1.0 - local
            if local <= geometry.tolerance.parameter:
                vertex_id = edge.start
            elif local >= 1.0 - geometry.tolerance.parameter:
                vertex_id = edge.end
            else:
                vertex_id, _children = geometry.split_edge(edge.id, local)
            if shared_vertex is None:
                shared_vertex = vertex_id
            elif vertex_id != shared_vertex:
                _merge_vertex(geometry, vertex_id, shared_vertex)
        assert shared_vertex is not None
    uses = (
        JunctionMemberUse(first.id, _range_from_component(component, first=True)),
        JunctionMemberUse(second.id, _range_from_component(component, first=False)),
    )
    attachment_ids: tuple[int, ...] = ()
    if junction_kind is JunctionKind.ENDPOINT:
        first_range, second_range = uses[0].member_range, uses[1].member_range
        if first_range.is_point and _parameter_is_endpoint(first_range.start):
            source, target = first, second
            source_range, target_range = first_range, second_range
        elif second_range.is_point and _parameter_is_endpoint(second_range.start):
            source, target = second, first
            source_range, target_range = second_range, first_range
        else:  # pragma: no cover - guarded by endpoint junction classification
            raise GeometryError("endpoint junction lacks an endpoint parameter")
        attachment_id = geometry.ensure_attachment(
            source.id,
            AttachmentKind.MEMBER_ENDPOINT_ON_MEMBER,
            AttachmentTargetKind.MEMBER,
            target.id,
            source_range,
            (target_range,),
            connection_intent=intent,
            evidence=AttachmentEvidence(component.quality.value),
            max_residual=component.max_residual,
            tolerance_used=revalidated.tolerance_used or 0.0,
            part_id=geometry.members[source.id].part_id,
            provenance={
                "classification": revalidated.kind.value,
                "source_member": source.id,
                "target_member": target.id,
            },
            lineage=(("member", source.id), ("member", target.id)),
            metadata={
                "connection_intent": intent.value,
                "classification": revalidated.kind.value,
            },
        )
        attachment_ids = (attachment_id,)
    metadata = {
        "connection_intent": intent.value,
        "classification": revalidated.kind.value,
        "tolerance_used": revalidated.tolerance_used or 0.0,
        "max_residual": revalidated.max_residual,
    }
    junction_id = geometry.ensure_junction(
        junction_kind,
        uses,
        attachment_ids=attachment_ids,
        connection_intent=intent,
        metadata=metadata,
        provenance={
            "classification": revalidated.kind.value,
            "first_member": first.id,
            "second_member": second.id,
        },
    )
    return relation_handles(geometry.junctions[junction_id]), False


def _sheet_for_face(geometry: GeometryModel, face_id: int) -> int | None:
    matches = sorted(
        geometry.face_uses[use_id].sheet_id
        for use_id in geometry._face_structural_uses.get(face_id, ())  # noqa: SLF001
    )
    return matches[0] if matches else None


def _member_and_target(plan: ImprintPlan) -> tuple[EntityHandle, EntityHandle, bool]:
    if plan.first_parent.kind == "member":
        return plan.first_parent, plan.second_parent, True
    if plan.second_parent.kind == "member":
        return plan.second_parent, plan.first_parent, False
    raise GeometryError("member-sheet plan has no Member")


def _component_face_handle(
    geometry: GeometryModel,
    component: IntersectionComponent,
    *,
    member_is_first: bool,
    face_ids: Sequence[int],
) -> EntityHandle:
    face_handle = (
        component.second_subparent
        if member_is_first
        else component.first_subparent
    )
    if face_handle is not None and face_handle.kind == "face":
        return face_handle
    if len(face_ids) != 1:
        raise GeometryError("member-sheet component lacks face sequence")
    return geometry.handle("face", face_ids[0])


def _member_sheet_component_kind(
    geometry: GeometryModel,
    member_id: int,
    face_id: int,
    member_range,
    component: IntersectionComponent,
    *,
    member_is_first: bool = True,
    target_is_sheet: bool = False,
):
    """Return a precise persistent member/face relation or fail closed."""

    from .structural import AttachmentKind, JunctionKind

    member_subparent = (
        component.first_subparent
        if member_is_first
        else component.second_subparent
    )

    if member_range.is_point:
        at_endpoint = _parameter_is_endpoint(member_range.start)
        if at_endpoint:
            return (
                AttachmentKind.MEMBER_ENDPOINT_ON_SHEET
                if target_is_sheet
                else AttachmentKind.MEMBER_THROUGH_FACE,
                JunctionKind.ENDPOINT,
            )
        if component.witnesses:
            witness = np.asarray(component.witnesses[0], dtype=float)
            face = geometry.faces[face_id]
            boundary_distance = min(
                (
                    geometry.closest_edge_point(item.edge, witness)[2]
                    for loop in (face.loop,) + face.holes
                    for item in loop
                ),
                default=float("inf"),
            )
            member_record = geometry.members[member_id]
            member_extent = sum(
                geometry.edge_length(
                    geometry.member_edge_uses[use_id].edge_id
                )
                for use_id in member_record.edge_use_ids
            )
            tolerance = geometry.tolerance.effective_length(member_extent)
            if boundary_distance <= tolerance:
                return (
                    AttachmentKind.MEMBER_ON_FACE_BOUNDARY,
                    JunctionKind.CROSSING,
                )
        return (
            AttachmentKind.MEMBER_CROSS_SHEET
            if target_is_sheet
            else AttachmentKind.MEMBER_THROUGH_FACE,
            JunctionKind.CROSSING,
        )

    face_edges = {
        item.edge
        for loop in (geometry.faces[face_id].loop,) + geometry.faces[face_id].holes
        for item in loop
    }
    if member_subparent is not None and member_subparent.kind == "edge":
        edge_id = member_subparent.id
        if edge_id in face_edges:
            return AttachmentKind.MEMBER_ON_FACE_BOUNDARY, JunctionKind.OVERLAP
        edge_sheets = set(geometry.sheets_using_edge(edge_id))
        target_sheets = {
            geometry.face_uses[face_use_id].sheet_id
            for face_use_id in geometry._face_structural_uses.get(face_id, ())  # noqa: SLF001
        }
        if edge_sheets and (
            not target_sheets or not edge_sheets.isdisjoint(target_sheets)
        ):
            return AttachmentKind.MEMBER_ON_SHEET_INTERSECTION, JunctionKind.OVERLAP
    return (
        AttachmentKind.MEMBER_ON_SHEET
        if target_is_sheet
        else AttachmentKind.MEMBER_ON_FACE,
        JunctionKind.OVERLAP,
    )


def _existing_member_sheet_relations(
    geometry: GeometryModel,
    plan: ImprintPlan,
    result: IntersectionResult,
) -> tuple[EntityHandle, ...] | None:
    """Resolve a complete compatible relation set without creating records."""

    from .structural import AttachmentKind, AttachmentTargetKind

    member, target, member_is_first = _member_and_target(plan)
    face_ids = (
        (target.id,)
        if target.kind == "face"
        else _sheet_face_ids(geometry, target.id)
    )
    relations: list[EntityHandle] = []
    for component in result.components:
        member_range = _range_from_component(component, first=member_is_first)
        face_handle = _component_face_handle(
            geometry,
            component,
            member_is_first=member_is_first,
            face_ids=face_ids,
        )
        attachment_kind, _junction_kind = _member_sheet_component_kind(
            geometry,
            member.id,
            face_handle.id,
            member_range,
            component,
            member_is_first=member_is_first,
            target_is_sheet=target.kind == "sheet",
        )
        attachment_target_kind = (
            AttachmentTargetKind.SHEET
            if attachment_kind
            in {
                AttachmentKind.MEMBER_ENDPOINT_ON_SHEET,
                AttachmentKind.MEMBER_CROSS_SHEET,
                AttachmentKind.MEMBER_ON_SHEET,
            }
            else AttachmentTargetKind.EDGE
            if attachment_kind
            in {
                AttachmentKind.MEMBER_ON_FACE_BOUNDARY,
                AttachmentKind.MEMBER_ON_SHEET_INTERSECTION,
            }
            else AttachmentTargetKind.FACE
        )
        member_subparent = (
            component.first_subparent
            if member_is_first
            else component.second_subparent
        )
        attachment_target_id = (
            target.id
            if attachment_target_kind is AttachmentTargetKind.SHEET
            else member_subparent.id
            if attachment_target_kind is AttachmentTargetKind.EDGE
            and member_subparent is not None
            else face_handle.id
        )
        attachment = next(
            (
                item
                for item in geometry.attachments.values()
                if item.member_id == member.id
                and item.target_kind is attachment_target_kind
                and item.target_id == attachment_target_id
                and item.member_range == member_range
                and item.kind is attachment_kind
            ),
            None,
        )
        if attachment is None:
            return None
        relations.append(geometry.handle("attachment", attachment.id))
        sheet_id = (
            target.id
            if target.kind == "sheet"
            else _sheet_for_face(geometry, face_handle.id)
        )
        if sheet_id is not None:
            junction = next(
                (
                    item
                    for item in geometry.junctions.values()
                    if item.member_ids == (member.id,)
                    and item.sheet_ids == (sheet_id,)
                    and attachment.id in item.attachment_ids
                ),
                None,
            )
            if junction is not None:
                relations.append(geometry.handle("junction", junction.id))
    return tuple(sorted(set(relations)))


def _member_sheet_preflight_supported(
    geometry: GeometryModel,
    first_parent: EntityHandle,
    second_parent: EntityHandle,
    result: IntersectionResult,
) -> str | None:
    """Return why a member/material result cannot be persistently classified."""

    from .structural import ConnectionIntent

    synthetic = ImprintPlan(
        geometry.model_id,
        geometry.revision,
        first_parent,
        second_parent,
        result,
        ConnectionIntent.CONTACT_ONLY,
        ImprintOperation.MEMBER_SHEET_RELATION,
    )
    member, target, member_is_first = _member_and_target(synthetic)
    face_ids = (
        (target.id,)
        if target.kind == "face"
        else _sheet_face_ids(geometry, target.id)
    )
    try:
        for component in result.components:
            member_range = _range_from_component(
                component, first=member_is_first
            )
            face_handle = _component_face_handle(
                geometry,
                component,
                member_is_first=member_is_first,
                face_ids=face_ids,
            )
            _member_sheet_component_kind(
                geometry,
                member.id,
                face_handle.id,
                member_range,
                component,
                member_is_first=member_is_first,
                target_is_sheet=target.kind == "sheet",
            )
    except GeometryError as error:
        return str(error)
    return None


def _member_sheet_application(
    geometry: GeometryModel,
    plan: ImprintPlan,
    revalidated: IntersectionResult,
) -> tuple[tuple[EntityHandle, ...], bool]:
    from .structural import (
        AttachmentKind,
        AttachmentTargetKind,
        ConnectionIntent,
        JunctionKind,
        JunctionMemberUse,
        ParameterRange,
    )

    member, target, member_is_first = _member_and_target(plan)
    intent = ConnectionIntent(_policy_name(plan.policy))
    if intent is ConnectionIntent.REJECT:
        raise GeometryError("intersection mutation rejected by policy")
    if not revalidated.components:
        raise GeometryError("member-sheet relation needs a qualified component")
    if intent is ConnectionIntent.REUSE_EXISTING:
        existing = _existing_member_sheet_relations(
            geometry, plan, revalidated
        )
        if existing is None:
            raise GeometryError(
                "REUSE_EXISTING requires compatible existing member-sheet relations"
            )
        return existing, True
    relations: list[EntityHandle] = []
    reused = True
    face_ids = (
        (target.id,) if target.kind == "face" else _sheet_face_ids(geometry, target.id)
    )
    for component in revalidated.components:
        member_range = _range_from_component(
            component, first=member_is_first
        )
        face_handle = _component_face_handle(
            geometry,
            component,
            member_is_first=member_is_first,
            face_ids=face_ids,
        )
        parameter_path = (
            component.second_parameter_path
            if member_is_first
            else component.first_parameter_path
        )
        if not parameter_path:
            point = (
                component.second_parameter
                if member_is_first
                else component.first_parameter
            )
            if point is None:
                raise GeometryError("member-sheet component lacks face parameters")
            parameter_path = (point,)
        parameter_path = _stations_within_chart(
            geometry, component.first_subparent if member_is_first else component.second_subparent, face_handle.id, parameter_path)
        u_values = tuple(float(item[0]) for item in parameter_path)
        v_values = tuple(float(item[1]) for item in parameter_path)
        target_parameters = (
            ParameterRange(min(u_values), max(u_values)),
            ParameterRange(min(v_values), max(v_values)),
        )
        attachment_kind, relation_junction_kind = _member_sheet_component_kind(
            geometry,
            member.id,
            face_handle.id,
            member_range,
            component,
            member_is_first=member_is_first,
            target_is_sheet=target.kind == "sheet",
        )
        attachment_target_kind = (
            AttachmentTargetKind.SHEET
            if attachment_kind
            in {
                AttachmentKind.MEMBER_ENDPOINT_ON_SHEET,
                AttachmentKind.MEMBER_CROSS_SHEET,
                AttachmentKind.MEMBER_ON_SHEET,
            }
            else AttachmentTargetKind.EDGE
            if attachment_kind
            in {
                AttachmentKind.MEMBER_ON_FACE_BOUNDARY,
                AttachmentKind.MEMBER_ON_SHEET_INTERSECTION,
            }
            else AttachmentTargetKind.FACE
        )
        member_subparent = (
            component.first_subparent
            if member_is_first
            else component.second_subparent
        )
        attachment_target_id = (
            target.id
            if attachment_target_kind is AttachmentTargetKind.SHEET
            else member_subparent.id
            if attachment_target_kind is AttachmentTargetKind.EDGE
            and member_subparent is not None
            else face_handle.id
        )
        existing = next(
            (
                item
                for item in geometry.attachments.values()
                if item.member_id == member.id
                and item.target_kind is attachment_target_kind
                and item.target_id == attachment_target_id
                and item.member_range == member_range
                and _policy_name(
                    getattr(item, "connection_intent", item.metadata.to_dict().get("connection_intent"))
                )
                == intent.value
            ),
            None,
        )
        if existing is not None:
            attachment_id = existing.id
        else:
            reused = False
            if attachment_target_kind in (AttachmentTargetKind.FACE, AttachmentTargetKind.SHEET) and len(
                component.witnesses
            ) == len(parameter_path):
                # Each stored station is checked where the route computed it: a
                # station outside the face chart was clipped and names another point.
                station_tolerance = max(
                    revalidated.tolerance_used or 0.0, geometry.tolerance.length
                )
                for witness, uv in zip(component.witnesses, parameter_path):
                    require_route_station(
                        geometry,
                        face_handle.id,
                        witness,
                        uv,
                        station_tolerance,
                        member_id=member.id,
                    )
            metadata = {
                "connection_intent": intent.value,
                "classification": revalidated.kind.value,
                "tolerance_used": revalidated.tolerance_used or 0.0,
                "max_residual": component.max_residual,
                "face_sequence": [face_handle.id],
            }
            attachment_id = geometry.ensure_attachment(
                member.id,
                attachment_kind,
                attachment_target_kind,
                attachment_target_id,
                member_range,
                target_parameters,
                connection_intent=intent,
                evidence=component.quality.value,
                max_residual=component.max_residual,
                tolerance_used=revalidated.tolerance_used or 0.0,
                part_id=geometry.members[member.id].part_id,
                sheet_id=(target.id if target.kind == "sheet" else None),
                provenance={
                    "classification": revalidated.kind.value,
                    "face_id": face_handle.id,
                },
                lineage=(("member", member.id), ("face", face_handle.id)),
                metadata=metadata,
            )
        relations.append(geometry.handle("attachment", attachment_id))

        sheet_id = target.id if target.kind == "sheet" else _sheet_for_face(
            geometry, face_handle.id
        )
        if sheet_id is not None:
            existing_junction = next(
                (
                    item
                    for item in geometry.junctions.values()
                    if item.member_ids == (member.id,)
                    and item.sheet_ids == (sheet_id,)
                    and attachment_id in item.attachment_ids
                    and _policy_name(
                        getattr(item, "connection_intent", item.metadata.to_dict().get("connection_intent"))
                    )
                    == intent.value
                ),
                None,
            )
            needs_junction = member_range.is_point or intent in (
                ConnectionIntent.CONNECT,
                ConnectionIntent.IMPRINT,
            )
            if existing_junction is None and needs_junction:
                reused = False
                junction_id = geometry.ensure_junction(
                    relation_junction_kind,
                    (JunctionMemberUse(member.id, member_range),),
                    sheet_ids=(sheet_id,),
                    attachment_ids=(attachment_id,),
                    connection_intent=intent,
                    metadata={"connection_intent": intent.value},
                    provenance={
                        "classification": revalidated.kind.value,
                        "face_id": face_handle.id,
                    },
                )
            elif existing_junction is not None:
                junction_id = existing_junction.id
            else:
                junction_id = None
            if junction_id is not None:
                relations.append(geometry.handle("junction", junction_id))
    return tuple(relations), reused


def _world_key(point: Sequence[float], quantum: float) -> tuple[int, int, int]:
    return tuple(
        int(round(float(component) / quantum)) for component in point
    )  # type: ignore[return-value]


def _point_on_segment(
    point: np.ndarray,
    start: np.ndarray,
    end: np.ndarray,
    tolerance: float,
) -> bool:
    vector = end - start
    squared = float(vector @ vector)
    if squared <= tolerance * tolerance:
        return float(np.linalg.norm(point - start)) <= tolerance
    parameter = float((point - start) @ vector / squared)
    projected = start + np.clip(parameter, 0.0, 1.0) * vector
    return (
        -tolerance <= parameter <= 1.0 + tolerance
        and float(np.linalg.norm(point - projected)) <= tolerance
    )


def _shared_edges_for_components(
    geometry: GeometryModel,
    first_face: int,
    second_face: int,
    components: Sequence[IntersectionComponent],
    tolerance: float,
) -> tuple[int, ...]:
    first_edges = {
        item.edge
        for loop in (geometry.faces[first_face].loop,) + geometry.faces[first_face].holes
        for item in loop
    }
    second_edges = {
        item.edge
        for loop in (geometry.faces[second_face].loop,) + geometry.faces[second_face].holes
        for item in loop
    }
    shared = tuple(sorted(first_edges & second_edges))
    matched: list[int] = []
    for component in components:
        if len(component.witnesses) < 2:
            return ()
        exact_subparents = tuple(
            parent.id
            for parent in (component.first_subparent, component.second_subparent)
            if parent is not None and parent.kind == "edge" and parent.id in shared
        )
        if len(exact_subparents) == 1:
            matched.append(exact_subparents[0])
            continue
        endpoints = tuple(
            np.asarray(point, dtype=float)
            for point in (component.witnesses[0], component.witnesses[-1])
        )
        match = next(
            (
                edge_id
                for edge_id in shared
                if all(
                    min(
                        float(np.linalg.norm(sample - endpoint))
                        for sample in geometry.sample_edge(
                            edge_id, np.asarray((0.0, 1.0))
                        )
                    )
                    <= tolerance
                    for endpoint in endpoints
                )
            ),
            None,
        )
        if match is None:
            return ()
        matched.append(match)
    return tuple(dict.fromkeys(matched))


def _boundary_edge_for_curved_face_component(
    geometry: GeometryModel,
    result: IntersectionResult,
    curved_face_id: int,
) -> int | None:
    if len(result.components) != 1:
        return None
    curved_edges = {
        item.edge
        for loop in (geometry.faces[curved_face_id].loop,)
        + geometry.faces[curved_face_id].holes
        for item in loop
    }
    candidates = tuple(
        parent.id
        for parent in (
            result.components[0].first_subparent,
            result.components[0].second_subparent,
        )
        if parent is not None and parent.kind == "edge" and parent.id in curved_edges
    )
    return candidates[0] if len(candidates) == 1 else None


def _imprint_planar_support_with_boundary_curve(
    geometry: GeometryModel,
    *,
    plane_face_id: int,
    curved_face_id: int,
    edge_id: int,
    plane_is_first: bool,
    tolerance: float,
) -> FaceIntersection:
    edge = geometry.edges[edge_id]
    endpoints = tuple(
        geometry.vertex_position(vertex_id) for vertex_id in (edge.start, edge.end)
    )
    vertex_by_key = {
        _world_key(point, tolerance): vertex_id
        for point, vertex_id in zip(endpoints, (edge.start, edge.end))
    }
    edge_by_vertices = {tuple(sorted((edge.start, edge.end))): edge_id}
    plane_children, relation_edges = _fragment_planar_face_by_segments(
        geometry,
        plane_face_id,
        ((endpoints[0], endpoints[1]),),
        vertex_by_key,
        edge_by_vertices,
        tolerance=tolerance,
    )
    if edge_id not in relation_edges:
        raise GeometryError(
            "planar boundary-curve imprint did not reuse the certified edge"
        )
    errors = geometry.validate_topology()
    if errors:
        raise GeometryError(
            "boundary-curve imprint produced invalid topology: " + "; ".join(errors)
        )
    edge_reference = EntityRef("edge", edge_id)
    plane_faces = tuple(EntityRef("face", item) for item in plane_children)
    curved_faces = (EntityRef("face", curved_face_id),)
    return FaceIntersection(
        edge_reference,
        plane_faces if plane_is_first else curved_faces,
        curved_faces if plane_is_first else plane_faces,
        (edge_reference,),
    )


def _fragment_planar_face_by_segments(
    geometry: GeometryModel,
    face_id: int,
    segments: Sequence[tuple[np.ndarray, np.ndarray]],
    vertex_by_key: dict[tuple[int, int, int], int],
    edge_by_vertices: dict[tuple[int, int], int],
    *,
    tolerance: float,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Fragment one straight-trimmed planar face by every material segment.

    Interior segment endpoints receive deterministic nearest-boundary seams so
    the existing loop topology can represent a conforming T-junction without
    extending the physical intersection relation itself.
    """

    try:
        from shapely.geometry import LineString, Point
        from shapely.ops import nearest_points, polygonize, unary_union
    except ImportError as error:  # pragma: no cover - preflight guards this
        raise GeometryError("planar_backend_unavailable") from error

    face = geometry.faces[face_id]
    surface = face.surface
    if not isinstance(surface, Plane):
        raise GeometryError("multi-component topology fragmentation requires Plane support")

    # A T-junction commonly terminates with the complete boundary edge of one
    # participating shell face already representing the qualified curve. If
    # that edge was selected as the canonical relation by the caller, retain
    # the face and its FaceUse/Coedge identity instead of needlessly rebuilding
    # an identical polygon (which could disturb an otherwise connected Sheet).
    boundary_edges = {
        item.edge for loop in (face.loop,) + face.holes for item in loop
    }
    existing_relation_edges: list[int] = []
    for start, end in segments:
        start_vertex = vertex_by_key.get(_world_key(start, tolerance))
        end_vertex = vertex_by_key.get(_world_key(end, tolerance))
        if start_vertex is None or end_vertex is None:
            break
        edge_id = edge_by_vertices.get(
            tuple(sorted((start_vertex, end_vertex)))
        )
        if edge_id is None or edge_id not in boundary_edges:
            break
        edge = geometry.edges.get(edge_id)
        if edge is None or not isinstance(edge.curve, Straight):
            break
        endpoints = geometry.sample_edge(edge_id, np.asarray((0.0, 1.0)))
        if not (
            (
                float(np.linalg.norm(endpoints[0] - start)) <= tolerance
                and float(np.linalg.norm(endpoints[1] - end)) <= tolerance
            )
            or (
                float(np.linalg.norm(endpoints[1] - start)) <= tolerance
                and float(np.linalg.norm(endpoints[0] - end)) <= tolerance
            )
        ):
            break
        existing_relation_edges.append(edge_id)
    if len(existing_relation_edges) == len(segments):
        return (face_id,), tuple(dict.fromkeys(existing_relation_edges))

    polygon = _face_polygon_in_plane(geometry, face_id, surface)
    if polygon is None:
        raise GeometryError("planar_backend_unavailable")
    if polygon.is_empty or not polygon.is_valid:
        raise GeometryError("invalid planar face polygon")

    # Certified predicates may return a witness a few ulps inside an existing
    # trim corner (for example 1.9999999999999996 for an exact coordinate of
    # 2.0).  Passing that value to polygonize leaves a microscopic dangling
    # segment instead of noding the cut into the boundary, so the valid split
    # is silently reconstructed as one cell.  Snap only to existing trim
    # vertices within the participating model tolerance, before any UV
    # linework is created.  Distance then vertex ID provides a deterministic
    # choice if a tolerance-sized model contains more than one candidate.
    trim_vertex_ids = tuple(
        sorted(
            {
                vertex_id
                for loop in (face.loop,) + face.holes
                for item in loop
                for vertex_id in (
                    geometry.edges[item.edge].start,
                    geometry.edges[item.edge].end,
                )
            }
        )
    )
    trim_vertices = tuple(
        (vertex_id, geometry.vertex_position(vertex_id))
        for vertex_id in trim_vertex_ids
    )

    def snap_endpoint(point: np.ndarray) -> np.ndarray:
        raw = np.asarray(point, dtype=float)
        if not trim_vertices:
            return raw
        distance, vertex_id, exact = min(
            (
                float(np.linalg.norm(raw - position)),
                candidate_id,
                position,
            )
            for candidate_id, position in trim_vertices
        )
        if distance > tolerance:
            return raw
        vertex_by_key[_world_key(raw, tolerance)] = vertex_id
        vertex_by_key[_world_key(exact, tolerance)] = vertex_id
        return exact

    segments = tuple(
        (snap_endpoint(start), snap_endpoint(end)) for start, end in segments
    )

    direction = segments[0][1] - segments[0][0]
    direction_length = float(np.linalg.norm(direction))
    if direction_length <= tolerance:
        raise GeometryError("planned face cut contains a degenerate segment")
    direction /= direction_length
    canonical_index = int(np.argmax(np.abs(direction)))
    if direction[canonical_index] < 0.0:
        direction *= -1.0
    ordered_segments = []
    for raw_start, raw_end in segments:
        start, end = raw_start, raw_end
        if float(start @ direction) > float(end @ direction):
            start, end = end, start
        ordered_segments.append((start, end))
    ordered_segments.sort(
        key=lambda item: (
            float(item[0] @ direction),
            float(item[1] @ direction),
        )
    )

    cut_lines = []
    seam_lines = []
    boundary_world: list[np.ndarray] = []
    ordered_uv: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for start, end in ordered_segments:
        start_uv = tuple(float(item) for item in surface.local_uv(start))
        end_uv = tuple(float(item) for item in surface.local_uv(end))
        ordered_uv.append((start_uv, end_uv))
        cut = LineString((start_uv, end_uv))
        material = cut.intersection(polygon)
        if material.is_empty:
            raise GeometryError("planned face cut no longer lies in face material")
        cut_lines.append(cut)
        for point_uv, point_world in ((start_uv, start), (end_uv, end)):
            if float(Point(point_uv).distance(polygon.boundary)) <= tolerance:
                boundary_world.append(point_world)

    # Gaps between disjoint material components are construction seams.  On a
    # face with a hole they lie outside material; on the other participating
    # face they make the actual intersection stubs part of a complete split
    # line instead of leaving unrepresentable dangling interior edges.
    for (_start, previous_end), (following_start, _end) in zip(
        ordered_uv, ordered_uv[1:]
    ):
        seam_lines.append(LineString((previous_end, following_start)))
    endpoint_extensions = (
        (ordered_uv[0][0], ordered_uv[0][1]),
        (ordered_uv[-1][1], ordered_uv[-1][0]),
    )
    minimum_x, minimum_y, maximum_x, maximum_y = polygon.bounds
    extension_length = 4.0 * max(
        math.hypot(maximum_x - minimum_x, maximum_y - minimum_y),
        1.0,
    )
    for point_uv, interior_uv in endpoint_extensions:
        point = Point(point_uv)
        if float(point.distance(polygon.boundary)) <= tolerance:
            continue
        away = np.asarray(point_uv, dtype=float) - np.asarray(
            interior_uv, dtype=float
        )
        away_length = float(np.linalg.norm(away))
        if away_length <= tolerance:
            raise GeometryError("planned face cut has no endpoint direction")
        far_uv = np.asarray(point_uv, dtype=float) + (
            extension_length / away_length
        ) * away
        ray = LineString((point_uv, tuple(float(item) for item in far_uv)))
        crossing = ray.intersection(polygon.boundary)
        if crossing.is_empty:
            _source, boundary = nearest_points(point, polygon.boundary)
        else:
            # Continue the qualified intersection direction to the trim.  A
            # nearest-boundary seam can fold back onto the material segment at
            # a concave T-junction and fail to partition an otherwise valid
            # face.
            _source, boundary = nearest_points(point, crossing)
        boundary_uv = tuple(boundary.coords)[0]
        seam_lines.append(LineString((point_uv, boundary_uv)))
        boundary_world.append(
            np.asarray(
                surface.evaluate(float(boundary_uv[0]), float(boundary_uv[1])),
                dtype=float,
            )
        )

    # Split every touched trim edge before replacing the face.  Its resulting
    # subedges can then be reused exactly by the polygonized cells.
    for point in boundary_world:
        _boundary_vertex(geometry, face_id, point)
    face = geometry.faces[face_id]
    for loop in (face.loop,) + face.holes:
        for item in loop:
            edge = geometry.edges[item.edge]
            for vertex_id in (edge.start, edge.end):
                vertex_by_key.setdefault(
                    _world_key(geometry.vertex_position(vertex_id), tolerance),
                    vertex_id,
                )
            if isinstance(edge.curve, Straight):
                edge_by_vertices.setdefault(
                    tuple(sorted((edge.start, edge.end))), edge.id
                )

    linework = unary_union((polygon.boundary, *cut_lines, *seam_lines))
    cells = tuple(
        sorted(
            (
                cell
                for cell in polygonize(linework)
                if polygon.covers(cell.representative_point())
                and float(cell.area) > geometry.tolerance.effective_area(
                    _face_length_scale(geometry, face_id)
                )
            ),
            key=lambda cell: (
                round(float(cell.centroid.x), 14),
                round(float(cell.centroid.y), 14),
                round(float(cell.area), 14),
            ),
        )
    )
    if not cells:
        raise GeometryError("planar imprint produced no material cells")
    metadata = face.metadata.to_dict()
    parameterization = face.parameterization
    tags = geometry.tags_for(face.ref)
    attachment_snapshots = _capture_face_attachments(geometry, face_id)
    geometry._delete_entity("face", face_id)  # noqa: SLF001
    cut_edge_ids: set[int] = set()

    def vertex(uv: Sequence[float]) -> int:
        world = np.asarray(surface.evaluate(float(uv[0]), float(uv[1])), dtype=float)
        key = _world_key(world, tolerance)
        existing = vertex_by_key.get(key)
        if existing is not None and existing in geometry.vertices:
            return existing
        made = geometry.add_point(*world)
        vertex_by_key[key] = made
        return made

    def loop(coordinates) -> tuple[OrientedEdge, ...]:
        points = list(coordinates)[:-1]
        vertices = [vertex(point) for point in points]
        made: list[OrientedEdge] = []
        for start_vertex, end_vertex in zip(
            vertices, vertices[1:] + vertices[:1]
        ):
            key = tuple(sorted((start_vertex, end_vertex)))
            edge_id = edge_by_vertices.get(key)
            if edge_id is None or edge_id not in geometry.edges:
                edge_id = geometry.add_line(start_vertex, end_vertex)
                edge_by_vertices[key] = edge_id
            edge = geometry.edges[edge_id]
            made.append(OrientedEdge(edge_id, edge.start == start_vertex))
            start_world = geometry.vertex_position(start_vertex)
            end_world = geometry.vertex_position(end_vertex)
            if any(
                _point_on_segment(start_world, cut_start, cut_end, tolerance)
                and _point_on_segment(end_world, cut_start, cut_end, tolerance)
                for cut_start, cut_end in segments
            ):
                cut_edge_ids.add(edge_id)
        return tuple(made)

    children: list[int] = []
    for cell in cells:
        outer = loop(cell.exterior.coords)
        holes = tuple(loop(ring.coords) for ring in cell.interiors)
        corners = geometry._detect_corners(outer) if len(outer) == 4 else None  # noqa: SLF001
        child = geometry.add_face_from_loop(outer, corners, surface=surface)
        geometry._put_entity(  # noqa: SLF001
            "face",
            replace(
                geometry.faces[child],
                holes=holes,
                metadata=metadata,
                surface=surface,
                parameterization=parameterization,
            ),
        )
        geometry.tag(EntityRef("face", child), *tags)
        children.append(child)
    _remap_face_attachments(
        geometry, face, children, attachment_snapshots
    )
    geometry.record_replacement(
        EntityRef("face", face_id),
        tuple(EntityRef("face", child) for child in children),
    )
    return tuple(children), tuple(sorted(cut_edge_ids))


def _canonicalize_coincident_boundary_edges(
    geometry: GeometryModel,
    candidates: Sequence[int],
    *,
    tolerance: float,
) -> int:
    """Make certified coincident face-boundary edges share one identity.

    Separate sketch extrusions can create the same physical shell junction with
    independent vertices and edges. A CONNECT imprint needs one topological
    relation, so retire duplicates after rewiring their faces to the lowest-ID
    edge. Structural member uses and attachments fail closed because they need
    their own intent-preserving remap.
    """

    edge_ids = tuple(sorted(set(candidates)))
    if not edge_ids:
        raise GeometryError("coincident boundary canonicalization needs an edge")
    canonical_id = edge_ids[0]
    canonical = geometry.edges[canonical_id]
    canonical_points = geometry.sample_edge(
        canonical_id, np.asarray((0.0, 1.0))
    )

    for duplicate_id in edge_ids[1:]:
        duplicate = geometry.edges[duplicate_id]
        duplicate_points = geometry.sample_edge(
            duplicate_id, np.asarray((0.0, 1.0))
        )
        direct = (
            float(np.linalg.norm(duplicate_points[0] - canonical_points[0]))
            <= tolerance
            and float(np.linalg.norm(duplicate_points[1] - canonical_points[1]))
            <= tolerance
        )
        reverse = (
            float(np.linalg.norm(duplicate_points[0] - canonical_points[1]))
            <= tolerance
            and float(np.linalg.norm(duplicate_points[1] - canonical_points[0]))
            <= tolerance
        )
        if not (direct or reverse):
            raise GeometryError("candidate boundary edges are not coincident")
        if geometry.members_using_edge(duplicate_id) or geometry._target_attachments.get(  # noqa: SLF001
            ("edge", duplicate_id), ()
        ):
            raise GeometryError(
                "cannot canonicalize a coincident boundary edge with structural "
                "member use or attachments"
            )

        endpoint_pairs = (
            ((duplicate.start, canonical.start), (duplicate.end, canonical.end))
            if direct
            else ((duplicate.start, canonical.end), (duplicate.end, canonical.start))
        )
        for old_vertex, new_vertex in endpoint_pairs:
            _merge_vertex(geometry, old_vertex, new_vertex)

        for face_id in tuple(geometry.faces_using_edge(duplicate_id)):
            face = geometry.faces[face_id]

            def replace_loop(loop: Sequence[OrientedEdge]) -> tuple[OrientedEdge, ...]:
                return tuple(
                    OrientedEdge(
                        canonical_id,
                        item.forward if direct else not item.forward,
                    )
                    if item.edge == duplicate_id
                    else item
                    for item in loop
                )

            geometry._put_entity(  # noqa: SLF001
                "face",
                replace(
                    face,
                    loop=replace_loop(face.loop),
                    holes=tuple(replace_loop(loop) for loop in face.holes),
                ),
            )
        geometry.remove_edge(duplicate_id, record=False)
        geometry.record_replacement(
            EntityRef("edge", duplicate_id), (EntityRef("edge", canonical_id),)
        )

    return canonical_id


def _sheet_ids_for_face(geometry: GeometryModel, face_id: int) -> tuple[int, ...]:
    return tuple(
        sorted(
            {
                geometry.face_uses[use_id].sheet_id
                for use_id in geometry._face_structural_uses.get(face_id, ())  # noqa: SLF001
            }
        )
    )


def _ensure_face_used_by_sheet(
    geometry: GeometryModel, face_id: int, sheet_id: int
) -> EntityHandle | None:
    """Add one persistent FaceUse when a shared region gains another Sheet owner."""

    existing_use_ids = tuple(
        sorted(geometry._face_structural_uses.get(face_id, ()))  # noqa: SLF001
    )
    for use_id in existing_use_ids:
        if geometry.face_uses[use_id].sheet_id == sheet_id:
            return None
    for use_id in existing_use_ids:
        existing = geometry.face_uses[use_id]
        geometry._put_structural(  # noqa: SLF001
            "face_use",
            replace(
                existing,
                metadata={
                    **dict(existing.metadata),
                    "anygeometry.shared_region": True,
                },
            ),
        )
    sheet = geometry.sheets[sheet_id]
    use_id = geometry._allocate_structural("face_use")  # noqa: SLF001
    made = geometry._new_face_use(  # noqa: SLF001
        use_id,
        sheet_id,
        face_id,
        metadata={"anygeometry.shared_region": True},
    )
    geometry._put_structural("face_use", made)  # noqa: SLF001
    geometry._put_structural(  # noqa: SLF001
        "sheet", replace(sheet, face_use_ids=(*sheet.face_use_ids, use_id))
    )
    return geometry.handle("face_use", use_id)


def _share_planar_overlap_ownership(
    geometry: GeometryModel,
    overlap_faces: Sequence[EntityRef],
    sheet_ids: Sequence[int],
) -> tuple[EntityHandle, ...]:
    relations: list[EntityHandle] = []
    for face_ref in sorted(overlap_faces, key=lambda item: item.id):
        relations.append(geometry.handle("face", face_ref.id))
        for sheet_id in sorted(set(sheet_ids)):
            made = _ensure_face_used_by_sheet(geometry, face_ref.id, sheet_id)
            if made is not None:
                relations.append(made)
    return tuple(relations)


def _connect_fully_coincident_faces(
    geometry: GeometryModel,
    first_face: int,
    second_face: int,
) -> tuple[EntityHandle, ...]:
    """Represent full curved coincidence as one face used by every owner Sheet."""

    if first_face == second_face:
        return (geometry.handle("face", first_face),)
    canonical, retired = sorted((first_face, second_face))
    canonical_face = geometry.faces[canonical]
    retired_face = geometry.faces[retired]
    if canonical_face.holes and retired_face.holes:
        oriented_holes: list[tuple[OrientedEdge, ...]] = []
        changed_holes = False
        for canonical_hole in canonical_face.holes:
            matching = next(
                (
                    retired_hole
                    for retired_hole in retired_face.holes
                    if {item.edge for item in retired_hole}
                    == {item.edge for item in canonical_hole}
                ),
                None,
            )
            if matching is not None:
                oriented_holes.append(tuple(matching))
                changed_holes = changed_holes or tuple(matching) != tuple(canonical_hole)
            else:
                oriented_holes.append(tuple(canonical_hole))
        if changed_holes:
            geometry._put_entity(  # noqa: SLF001
                "face",
                replace(canonical_face, holes=tuple(oriented_holes)),
            )
    retired_uses = tuple(
        geometry.face_uses[use_id]
        for use_id in sorted(geometry._face_structural_uses.get(retired, ()))  # noqa: SLF001
    )
    snapshots = _capture_face_attachments(geometry, retired)
    geometry._delete_entity("face", retired)  # noqa: SLF001
    relation_handles: list[EntityHandle] = [geometry.handle("face", canonical)]
    for old_use in retired_uses:
        made = _ensure_face_used_by_sheet(geometry, canonical, old_use.sheet_id)
        if made is not None:
            relation_handles.append(made)
        for coedge_id in old_use.coedge_ids:
            if coedge_id in geometry.coedges:
                geometry._delete_structural("coedge", coedge_id)  # noqa: SLF001
        geometry._delete_structural("face_use", old_use.id)  # noqa: SLF001
        sheet = geometry.sheets[old_use.sheet_id]
        retained = tuple(item for item in sheet.face_use_ids if item != old_use.id)
        geometry._put_structural(  # noqa: SLF001
            "sheet", replace(sheet, face_use_ids=retained)
        )
    _remap_face_attachments(
        geometry, retired_face, (canonical,), snapshots
    )
    geometry.record_replacement(
        EntityRef("face", retired), (EntityRef("face", canonical),)
    )
    errors = geometry.validate_topology()
    if errors:
        raise GeometryError(
            "coincident-region connection produced invalid topology: "
            + "; ".join(errors)
        )
    return tuple(relation_handles)


def _face_imprint_application(
    geometry: GeometryModel,
    plan: ImprintPlan,
    revalidated: IntersectionResult,
) -> tuple[FaceIntersection | None, tuple[EntityHandle, ...], bool]:
    if _policy_name(plan.policy) not in (
        MutationPolicy.IMPRINT.value,
        "connect",
        "reuse_existing",
    ):
        raise GeometryError(
            "face topology operation requires IMPRINT, CONNECT, or REUSE_EXISTING policy"
        )
    if revalidated.kind in (
        IntersectionKind.UNSUPPORTED,
        IntersectionKind.CAPABILITY_MISSING,
        IntersectionKind.UNCLASSIFIED,
    ):
        raise GeometryError(
            "face imprint cannot apply an unqualified intersection: "
            + "; ".join(revalidated.diagnostics)
        )
    _require_persistent_face_stations(revalidated)
    if revalidated.dimension is IntersectionDimension.REGION:
        first_face, second_face = plan.first_parent.id, plan.second_parent.id
        first_surface = geometry.faces[first_face].surface
        second_surface = geometry.faces[second_face].surface
        if (
            revalidated.kind is IntersectionKind.COINCIDENT
            and not (
                isinstance(first_surface, Plane)
                and isinstance(second_surface, Plane)
            )
        ):
            with geometry.transaction():
                relations = _connect_fully_coincident_faces(
                    geometry, first_face, second_face
                )
            return None, relations, False
        if not (
            isinstance(first_surface, Plane)
            and isinstance(second_surface, Plane)
        ):
            if len(revalidated.components) != 1:
                raise GeometryError(
                    "curved coincident-region connection needs one certified cell"
                )
            with geometry.transaction():
                relations = _connect_contained_curved_region(
                    geometry,
                    first_face,
                    second_face,
                    revalidated.components[0],
                    revalidated.tolerance_used or geometry.tolerance.length,
                )
            return None, relations, False
        from .overlaps import OverlapOwnershipPolicy, fragment_coplanar_overlaps

        sheet_ids = tuple(
            sorted(
                set(
                    (*_sheet_ids_for_face(geometry, first_face),
                     *_sheet_ids_for_face(geometry, second_face))
                )
            )
        )
        source_sheets = {identifier: geometry.sheets[identifier] for identifier in sheet_ids}
        source_uses = {}
        source_normals = {}
        source_labels = {
            face_id: (
                tuple(name for name, refs in geometry.groups.items() if EntityRef("face", face_id) in refs),
                geometry.tags_for(EntityRef("face", face_id)),
            ) for face_id in (first_face, second_face)
        }
        for face_id in (first_face, second_face):
            for use_id in sorted(geometry._face_structural_uses.get(face_id, ())):
                use = geometry.face_uses[use_id]
                if use.sheet_id not in source_uses:
                    source_uses[use.sheet_id] = use
                    source_normals[use.sheet_id] = geometry.face_normal(face_id, 0.5, 0.5)
        fragmented = fragment_coplanar_overlaps(
            geometry, (first_face, second_face),
            ownership_policy=OverlapOwnershipPolicy.FIRST_SELECTED,
        )
        # FIRST_SELECTED retires an owner with no exclusive material. CONNECT
        # instead retains that exact Sheet identity for shared-region uses.
        for sheet_id, sheet in source_sheets.items():
            if sheet_id not in geometry.sheets:
                face_id = fragmented.overlap_faces[0]
                for use_id in tuple(geometry._face_structural_uses.get(face_id, ())):
                    use = geometry.face_uses[use_id]
                    geometry._put_structural("face_use", replace(
                        use, metadata={**use.metadata, "anygeometry.shared_region": True},
                    ))
                original_use = source_uses[sheet_id]
                use_id = original_use.id
                made = geometry._new_face_use(use_id, sheet_id, face_id,
                                              orientation=original_use.orientation,
                                              metadata={**original_use.metadata, "anygeometry.shared_region": True})
                geometry._put_structural("face_use", made)
                geometry._put_structural("sheet", replace(sheet, face_use_ids=(use_id,)))
                part = geometry.parts[sheet.part_id]
                geometry._put_structural("part", replace(
                    part, sheet_ids=tuple(sorted((*part.sheet_ids, sheet_id))),
                ))
        relation_handles = _share_planar_overlap_ownership(
            geometry,
            tuple(EntityRef("face", item) for item in fragmented.overlap_faces),
            sheet_ids,
        )
        # A new shared use retains the source owner's orientation/metadata,
        # expressed relative to the canonical fragment's geometric normal.
        from .structural import Orientation
        for face_id in fragmented.overlap_faces:
            normal = geometry.face_normal(face_id, 0.5, 0.5)
            for use_id in tuple(geometry._face_structural_uses.get(face_id, ())):
                use = geometry.face_uses[use_id]
                original_use = source_uses[use.sheet_id]
                sign = 1 if float(normal @ source_normals[use.sheet_id]) > 0 else -1
                geometry._put_structural("face_use", replace(
                    use, orientation=Orientation(int(original_use.orientation) * sign),
                    metadata={**original_use.metadata, "anygeometry.shared_region": True},
                ))
        # CONNECT material belongs to both sources, unlike FIRST_SELECTED
        # fragmentation. Extend lineage and semantic memberships accordingly;
        # face metadata itself still comes only from the canonical owner.
        common_refs = tuple(EntityRef("face", i) for i in fragmented.overlap_faces)
        for face_id in (first_face, second_face):
            old = EntityRef("face", face_id)
            previous = geometry._replacement_history[old]
            descendants = tuple(sorted(set((*previous, *common_refs)), key=lambda ref: ref.id))
            geometry._capture_mapping("replacement", old, previous)
            geometry._replacement_history[old] = descendants
            for index in range(len(geometry._replacements) - 1, -1, -1):
                if geometry._replacements[index][0] == old:
                    geometry._replacements[index] = (old, descendants)
                    break
            group_names, tags = source_labels[face_id]
            for name in group_names:
                geometry.add_to_group(name, common_refs)
            if tags:
                for ref in common_refs:
                    geometry.tag(ref, *tags)
        return None, relation_handles, False
    if revalidated.kind is IntersectionKind.DISJOINT:
        detail = "; ".join(revalidated.diagnostics)
        if "parallel_face_supports" in revalidated.diagnostics:
            raise GeometryError("faces are parallel or coplanar; no unique intersection line")
        raise GeometryError(
            "disjoint faces cannot be imprinted" + (f": {detail}" if detail else "")
        )
    if revalidated.dimension is not IntersectionDimension.CURVE:
        raise GeometryError("point-only face contact cannot be imprinted as an edge")

    first_face, second_face = plan.first_parent.id, plan.second_parent.id
    first_surface = geometry.faces[first_face].surface
    second_surface = geometry.faces[second_face].surface
    plane_is_first = isinstance(first_surface, Plane)
    plane_is_second = isinstance(second_surface, Plane)
    if isinstance(first_surface, Plane) and isinstance(second_surface, Cylinder):
        alignment = abs(float(first_surface.normal @ second_surface.axis))
        if abs(alignment - 1.0) <= geometry.tolerance.angular:
            made = _imprint_transverse_plane_cylinder(
                geometry, first_face, second_face, fragment=True
            )
            assert isinstance(made, FaceIntersection)
            return made, (), False
    if isinstance(first_surface, Cylinder) and isinstance(second_surface, Plane):
        alignment = abs(float(second_surface.normal @ first_surface.axis))
        if abs(alignment - 1.0) <= geometry.tolerance.angular:
            made = _imprint_transverse_plane_cylinder(
                geometry, second_face, first_face, fragment=True
            )
            assert isinstance(made, FaceIntersection)
            return (
                FaceIntersection(
                    made.edge,
                    made.second_faces,
                    made.first_faces,
                    made.edges,
                ),
                (),
                False,
            )
    tolerance = revalidated.tolerance_used or geometry.tolerance.length
    shared_edges = _shared_edges_for_components(
        geometry,
        first_face,
        second_face,
        revalidated.components,
        tolerance,
    )
    if len(shared_edges) == len(revalidated.components):
        references = tuple(EntityRef("edge", edge_id) for edge_id in shared_edges)
        return (
            FaceIntersection(
                references[0],
                (EntityRef("face", first_face),),
                (EntityRef("face", second_face),),
                references,
            ),
            (),
            True,
        )
    if plane_is_first != plane_is_second:
        plane_face = first_face if plane_is_first else second_face
        curved_face = second_face if plane_is_first else first_face
        curved_surface = second_surface if plane_is_first else first_surface
        if curved_surface is not None and not isinstance(curved_surface, Cylinder):
            boundary_edge = _boundary_edge_for_curved_face_component(
                geometry, revalidated, curved_face
            )
            if boundary_edge is not None:
                made = _imprint_planar_support_with_boundary_curve(
                    geometry,
                    plane_face_id=plane_face,
                    curved_face_id=curved_face,
                    edge_id=boundary_edge,
                    plane_is_first=plane_is_first,
                    tolerance=tolerance,
                )
                return made, (), False
    if _policy_name(plan.policy) == "reuse_existing":
        raise GeometryError(
            "REUSE_EXISTING requires a compatible shared face-intersection edge"
        )

    segments: list[tuple[np.ndarray, np.ndarray]] = []
    for component in revalidated.components:
        if len(component.witnesses) < 2:
            raise GeometryError("face imprint curve needs two endpoint witnesses")
        segments.append(
            (
                np.asarray(component.witnesses[0], dtype=float),
                np.asarray(component.witnesses[-1], dtype=float),
            )
        )
    if isinstance(first_surface, Plane) and isinstance(second_surface, Plane):
        vertex_by_key: dict[tuple[int, int, int], int] = {}
        edge_by_vertices: dict[tuple[int, int], int] = {}

        # Prefer an already-existing full boundary edge as the canonical
        # shared relation. This is the exact shell-wall case produced by a
        # straight sketch extrusion: the wall owns the curve already, while
        # the supporting sheet needs to be imprinted with it.
        for start, end in segments:
            candidates: list[int] = []
            for face_id in (first_face, second_face):
                face = geometry.faces[face_id]
                for loop in (face.loop,) + face.holes:
                    for item in loop:
                        edge = geometry.edges[item.edge]
                        if not isinstance(edge.curve, Straight):
                            continue
                        endpoints = geometry.sample_edge(
                            edge.id, np.asarray((0.0, 1.0))
                        )
                        if (
                            float(np.linalg.norm(endpoints[0] - start)) <= tolerance
                            and float(np.linalg.norm(endpoints[1] - end)) <= tolerance
                        ) or (
                            float(np.linalg.norm(endpoints[1] - start)) <= tolerance
                            and float(np.linalg.norm(endpoints[0] - end)) <= tolerance
                        ):
                            candidates.append(edge.id)
            if candidates:
                edge_id = _canonicalize_coincident_boundary_edges(
                    geometry, candidates, tolerance=tolerance
                )
                edge = geometry.edges[edge_id]
                for vertex_id in (edge.start, edge.end):
                    vertex_by_key[_world_key(
                        geometry.vertex_position(vertex_id), tolerance
                    )] = vertex_id
                edge_by_vertices[
                    tuple(sorted((edge.start, edge.end)))
                ] = edge_id
        first_children, first_edges = _fragment_planar_face_by_segments(
            geometry,
            first_face,
            segments,
            vertex_by_key,
            edge_by_vertices,
            tolerance=tolerance,
        )
        second_children, second_edges = _fragment_planar_face_by_segments(
            geometry,
            second_face,
            segments,
            vertex_by_key,
            edge_by_vertices,
            tolerance=tolerance,
        )
        relation_edges = tuple(sorted(set(first_edges) & set(second_edges)))
        if not relation_edges:
            raise GeometryError("planar imprint did not create a shared relation edge")
        references = tuple(EntityRef("edge", edge_id) for edge_id in relation_edges)
        return (
            FaceIntersection(
                references[0],
                tuple(EntityRef("face", item) for item in first_children),
                tuple(EntityRef("face", item) for item in second_children),
                references,
            ),
            (),
            False,
        )
    return (
        _imprint_components(
            geometry, first_face, second_face, revalidated.components
        ),
        (),
        False,
    )


def apply_imprint(
    geometry: GeometryModel,
    plan: ImprintPlan,
    *,
    policy: object,
) -> ImprintApplication:
    """Atomically apply a fresh verified plan with repeated explicit intent."""

    if not isinstance(plan, ImprintPlan):
        raise TypeError("apply_imprint needs an ImprintPlan")
    normalized_policy = _normalize_intersection_policy(policy)
    if _policy_name(normalized_policy) != _policy_name(plan.policy):
        raise GeometryError("apply policy does not match the planned policy")
    if geometry.model_id != plan.model_id:
        raise GeometryError("imprint plan belongs to another geometry model")
    if plan.batch_plan is not None:
        from .batch_intersections import apply_intersections
        from .material_pair import pair_plan_operands
        if geometry.revision == plan.revision and set(plan.batch_plan.operands) != set(
                pair_plan_operands(geometry,plan.first_parent,plan.second_parent)):
            raise GeometryError("imprint batch operand binding changed")
        accept = None
        if (plan.operation is ImprintOperation.MEMBER_SHEET_RELATION
                and PLATE_CONTACT_WITHIN_TOLERANCE in plan.result.diagnostics):
            def accept(candidate):
                # The planner has its own tolerant decisions and may not connect such a contact: never leave the
                # member loose without a word.
                member, plate, member_first = _member_and_target(plan)
                if _left_loose(candidate, member.id, plate, plan.result.components, member_first=member_first):
                    raise GeometryError("member meets a plate within tolerance and the connection planner does not "
                                        "place that contact")
        application = apply_intersections(geometry,plan.batch_plan,policy=normalized_policy,_accept=accept)
        if plan.operation is ImprintOperation.MEMBER_SHEET_RELATION:
            member=plan.first_parent if plan.first_parent.kind=='member' else plan.second_parent
            material=plan.second_parent if plan.first_parent.kind=='member' else plan.first_parent
            resolved=geometry.resolve_handle(material).resolved
            face_ids={item.id for item in resolved if item.kind=='face'}
            sheets={item.id for item in resolved if item.kind=='sheet'}
            face_ids.update(geometry.face_uses[use].face_id for sheet in sheets
                            for use in geometry.sheets[sheet].face_use_ids)
            sheets.update(sheet for face in face_ids for sheet in _sheet_ids_for_face(geometry,face))
            attachments={item.id for item in geometry.attachments.values()
                         if item.source_kind=='member' and item.source_id==member.id and (
                             item.sheet_id in sheets
                             or (item.target_kind.value=='face' and item.target_id in face_ids)
                             or (item.target_kind.value=='edge' and
                                 set(geometry.faces_using_edge(item.target_id)) & face_ids))}
            junctions={item.id for item in geometry.junctions.values()
                       if member.id in item.member_ids and set(item.sheet_ids) & sheets}
            attachments.update(identifier for junction in junctions
                               for identifier in geometry.junctions[junction].attachment_ids)
            relations=tuple(sorted({geometry.handle('attachment',identifier) for identifier in attachments}
                                   | {geometry.handle('junction',identifier) for identifier in junctions}))
            return ImprintApplication(plan,plan.result,application.change_set,relations,
                                      None,application.reused)
        if plan.operation is ImprintOperation.MEMBER_CONNECTION:
            from .structural import ConnectionIntent
            participants={plan.first_parent.id,plan.second_parent.id}
            selected=[joint for joint in geometry.junctions.values()
                if participants<=set(joint.member_ids)
                and joint.connection_intent is ConnectionIntent(_policy_name(normalized_policy))]
            relations=tuple(sorted({geometry.handle('junction',joint.id) for joint in selected}
                | {geometry.handle('attachment',identifier) for joint in selected
                   for identifier in joint.attachment_ids}))
            return ImprintApplication(plan,plan.result,application.change_set,relations,
                                      None,application.reused)
        def faces(parent):
            other=plan.second_parent if parent==plan.first_parent else plan.first_parent
            selected=(parent,*[operand for operand in plan.batch_plan.operands
                               if operand not in (parent,other)])
            # Expanded operands belong to the cylinder side, identified by
            # their original immutable material arrangement supports.
            support=next((item.support for item in plan.batch_plan.arrangements
                          if item.face_id==parent.id),
                         geometry.faces[parent.id].surface if parent.id in geometry.faces else None)
            if not isinstance(support,Cylinder):
                selected=(parent,)
            return tuple(EntityRef('face',item.id) for operand in selected
                         for item in geometry.resolve_handle(operand).resolved
                         if item.kind == 'face')
        edges = tuple(EntityRef('edge',edge.id) for edge in application.joint_edges)
        face_intersection = (FaceIntersection(edges[0],faces(plan.first_parent),
                            faces(plan.second_parent),edges) if edges else None)
        return ImprintApplication(plan,plan.result,application.change_set,(),
                                  face_intersection,application.reused)
    if geometry.revision != plan.revision:
        reused_application = _reuse_stale_face_plan(geometry, plan)
        if reused_application is not None:
            return reused_application
        raise GeometryError(
            f"imprint plan is stale: planned revision {plan.revision}, "
            f"current revision {geometry.revision}"
        )
    _resolve_plan_parent(geometry, plan.first_parent)
    _resolve_plan_parent(geometry, plan.second_parent)
    if not plan.result.classified:
        raise GeometryError(
            "unqualified intersection plan cannot be applied: "
            + "; ".join(plan.result.diagnostics)
        )
    revalidated = query_intersection(
        geometry,
        plan.first_parent,
        plan.second_parent,
        qualification=plan.qualification,
    )
    if (
        revalidated.kind != plan.result.kind
        or revalidated.dimension != plan.result.dimension
        or len(revalidated.components) != len(plan.result.components)
    ):
        raise GeometryError("intersection changed since imprint planning")
    if not revalidated.classified:
        raise GeometryError(
            "unqualified intersection cannot be applied: "
            + "; ".join(revalidated.diagnostics)
        )
    policy_value = _policy_name(normalized_policy)
    if policy_value == "reject":
        raise GeometryError("intersection mutation rejected by policy")
    if policy_value == "reuse_existing" and plan.operation is ImprintOperation.NO_TOPOLOGY:
        raise GeometryError(
            "REUSE_EXISTING requires compatible existing topology or relations"
        )
    if plan.operation is ImprintOperation.NO_TOPOLOGY:
        if (
            plan.result.kind is IntersectionKind.DISJOINT
            and "parallel_face_supports" in plan.result.diagnostics
        ):
            raise GeometryError(
                "faces are parallel or coplanar; no unique intersection line"
            )
        raise GeometryError(
            f"policy {policy_value} has no applicable persistent operation for "
            f"{plan.first_parent.kind}/{plan.second_parent.kind}"
        )

    relations: tuple[EntityHandle, ...] = ()
    face_intersection: FaceIntersection | None = None
    reused = False
    revision_before = geometry.revision
    with geometry.transaction():
        if plan.operation is ImprintOperation.FACE_IMPRINT:
            face_intersection, relations, reused = _face_imprint_application(
                geometry, plan, revalidated
            )
        elif plan.operation is ImprintOperation.MEMBER_CONNECTION:
            relations, reused = _member_connection_application(
                geometry, plan, revalidated
            )
        elif plan.operation is ImprintOperation.MEMBER_SHEET_RELATION:
            if PLATE_CONTACT_WITHIN_TOLERANCE in plan.result.diagnostics:
                geometry._transaction_journal.exact_allocator_rollback = True   # a failure is to leave no trace
            relations, reused = _member_sheet_application(
                geometry, plan, revalidated
            )
        else:  # pragma: no cover - closed enum guard
            raise GeometryError(f"unsupported imprint operation {plan.operation.value}")
    change_set = geometry.last_change_set
    if geometry.revision == revision_before:
        change_set = ChangeSet(revision_before, revision_before)
        reused = True
    return ImprintApplication(
        plan,
        revalidated,
        change_set,
        relations,
        face_intersection,
        reused,
    )


def _reuse_stale_face_plan(
    geometry: GeometryModel, plan: ImprintPlan
) -> ImprintApplication | None:
    """Recognize an already-applied face plan without weakening stale checks."""

    if plan.operation is not ImprintOperation.FACE_IMPRINT:
        return None
    first_resolution = geometry.resolve_handle(plan.first_parent)
    second_resolution = geometry.resolve_handle(plan.second_parent)
    if (
        first_resolution.status is not ResolutionStatus.REPLACED
        or second_resolution.status is not ResolutionStatus.REPLACED
    ):
        return None
    first_faces = tuple(
        item for item in first_resolution.resolved if item.kind == "face"
    )
    second_faces = tuple(
        item for item in second_resolution.resolved if item.kind == "face"
    )
    if not first_faces or not second_faces:
        return None
    current_revision = geometry.revision
    empty_change = ChangeSet(current_revision, current_revision)
    if plan.result.dimension is IntersectionDimension.REGION:
        source_ids = {plan.first_parent.id, plan.second_parent.id}
        relations = tuple(
            sorted(
                {
                    handle
                    for handle in (*first_faces, *second_faces)
                    if source_ids.issubset(
                        set(
                            geometry.faces[handle.id].metadata.to_dict().get(
                                "source_faces", ()
                            )
                        )
                    )
                }
            )
        )
        if not relations:
            return None
        return ImprintApplication(
            plan,
            plan.result,
            empty_change,
            relations=relations,
            reused=True,
        )

    first_edges = {
        item.edge
        for handle in first_faces
        for loop in (geometry.faces[handle.id].loop,) + geometry.faces[handle.id].holes
        for item in loop
    }
    second_edges = {
        item.edge
        for handle in second_faces
        for loop in (geometry.faces[handle.id].loop,) + geometry.faces[handle.id].holes
        for item in loop
    }
    shared = tuple(sorted(first_edges & second_edges))
    tolerance = plan.result.tolerance_used or geometry.tolerance.length
    matches: list[int] = []
    for component in plan.result.components:
        if len(component.witnesses) < 2:
            return None
        endpoints = tuple(
            np.asarray(point, dtype=float)
            for point in (component.witnesses[0], component.witnesses[-1])
        )
        edge_id = next(
            (
                candidate
                for candidate in shared
                if all(
                    min(
                        float(np.linalg.norm(sample - endpoint))
                        for sample in geometry.sample_edge(
                            candidate, np.asarray((0.0, 1.0))
                        )
                    )
                    <= tolerance
                    for endpoint in endpoints
                )
            ),
            None,
        )
        if edge_id is None:
            return None
        matches.append(edge_id)
    references = tuple(
        EntityRef("edge", edge_id) for edge_id in dict.fromkeys(matches)
    )
    if not references:
        return None
    return ImprintApplication(
        plan,
        plan.result,
        empty_change,
        face_intersection=FaceIntersection(
            references[0],
            tuple(EntityRef("face", item.id) for item in first_faces),
            tuple(EntityRef("face", item.id) for item in second_faces),
            references,
        ),
        reused=True,
    )
