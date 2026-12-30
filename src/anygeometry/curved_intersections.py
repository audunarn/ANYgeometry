"""Deterministic qualified intersections for built-in curves and surfaces.

The public query/plan/apply workflow lives in :mod:`anygeometry.intersections`.
This module is the shared, model-bound narrow phase used by that workflow and
by audit.  It deliberately has no optional geometry dependency: built-in
curves are bounded analytically and general roots are isolated by deterministic
parameter subdivision followed by residual-qualified Newton refinement.

The implementation is fail closed.  A subdivision budget or singular solve
never becomes an empty intersection; it becomes ``UNCLASSIFIED``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import atan2, ceil, comb, floor, pi
import heapq
from typing import Iterable, Sequence

import numpy as np

from .curves import Arc, Spline, Straight, _wrapped_angle
from .errors import GeometryError
from .model import NoLocalInverseError
from .exact_curves import EXACT_CURVES, EllipticArc, CylinderIntersectionCurve
from .line_ranges import LineRange
from .nurbs import CurveOnSurface, NurbsCurve
from .identity import EntityHandle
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
    ParameterLoop,
    ParameterRange,
    ParameterRegion,
)
from .surfaces import CoonsSurface, Cone, Cylinder, ExtrudedSurface, Plane, RuledSurface, _surface_derivatives_many
from .tolerance import feature_extent
from .r4_trim_membership import TrimMembershipRefusal
from ._curve_plane_contacts import (
    CURVE_PLANE_CONTACT_REFUSED, CURVE_TOUCHES_FLAT_FACE, PLATE_CONTACT_WITHIN_TOLERANCE, CurveTouchRefusal, FlatTrim,
    flat_trim, settle)
from ._curve_quadric_contacts import (
    CURVE_QUADRIC_CONTACT_REFUSED, CURVE_QUADRIC_CONTACT_SAMPLED, MAX_DEGREE, CurveQuadricBoxRefusal,
    CurveQuadricRefusal, quadric_contacts)


@dataclass(frozen=True, slots=True)
class _Bounds:
    lower: np.ndarray
    upper: np.ndarray

    @property
    def diagonal(self) -> float:
        return float(np.linalg.norm(self.upper - self.lower))

    def distance(self, other: "_Bounds", widen: float = 0.0) -> float:
        """Box distance, each axis gap reduced by ``widen`` (boxes grown by that in total)."""
        gap = np.maximum(np.maximum(self.lower - other.upper, other.lower - self.upper) - widen, 0.0)
        return float(np.linalg.norm(gap))


@dataclass(frozen=True, slots=True)
class _CurveBox:
    lower: float
    upper: float
    depth: int
    bounds: _Bounds


def _certificate(
    algorithm: str,
    tolerance: float,
    *,
    residual: float = 0.0,
    enclosure: float = 0.0,
    separation: float | None = None,
    boxes: int = 0,
    subdivisions: int = 0,
    trace_segments: int = 0,
) -> IntersectionCertificate:
    return IntersectionCertificate(
        algorithm,
        tolerance,
        max_residual=residual,
        max_enclosure_width=enclosure,
        separation_bound=separation,
        boxes_examined=boxes,
        subdivisions=subdivisions,
        trace_segments=trace_segments,
        complete=True,
    )


def _result(
    first: EntityHandle,
    second: EntityHandle,
    kind: IntersectionKind,
    components: Sequence[IntersectionComponent] = (),
    *,
    tolerance: float,
    algorithm: str,
    diagnostics: Sequence[str] = (),
    dimension: IntersectionDimension | None = None,
    boxes: int = 0,
    subdivisions: int = 0,
    separation: float | None = None,
) -> IntersectionResult:
    normalized_components: list[IntersectionComponent] = []
    for component in components:
        if (
            not component.curve_traces
            and len(component.witnesses) >= 2
            and len(component.first_parameter_path) == len(component.witnesses)
            and len(component.second_parameter_path) == len(component.witnesses)
            and component.certificate is not None
            and component.certificate.complete
        ):
            closed = (
                len(component.witnesses) >= 3
                and float(
                    np.linalg.norm(
                        np.asarray(component.witnesses[0])
                        - np.asarray(component.witnesses[-1])
                    )
                )
                <= tolerance
            )
            component = replace(
                component,
                curve_traces=(
                    CertifiedCurveTrace(
                        component.witnesses,
                        component.first_parameter_path,
                        component.second_parameter_path,
                        component.certificate,
                        closed=closed,
                    ),
                ),
            )
        normalized_components.append(component)
    components = tuple(normalized_components)
    residual = max((item.max_residual for item in components), default=0.0)
    enclosure = max(
        (
            item.certificate.max_enclosure_width
            for item in components
            if item.certificate is not None
        ),
        default=0.0,
    )
    trace_segments = sum(
        item.certificate.trace_segments
        for item in components
        if item.certificate is not None
    )
    certificate = None
    if kind is IntersectionKind.UNCLASSIFIED:
        certificate = IntersectionCertificate(
            algorithm,
            tolerance,
            max_residual=residual,
            max_enclosure_width=enclosure,
            separation_bound=separation,
            boxes_examined=boxes,
            subdivisions=subdivisions,
            trace_segments=trace_segments,
            complete=False,
        )
    elif kind not in (
        IntersectionKind.UNSUPPORTED,
        IntersectionKind.CAPABILITY_MISSING,
    ):
        certificate = _certificate(
            algorithm,
            tolerance,
            residual=residual,
            enclosure=enclosure,
            separation=separation,
            boxes=boxes,
            subdivisions=subdivisions,
            trace_segments=trace_segments,
        )
    return IntersectionResult(
        kind,
        tuple(components),
        tuple(str(item) for item in diagnostics),
        dimension=dimension,
        first_parent=first,
        second_parent=second,
        tolerance_used=tolerance,
        certificate=certificate,
    )


def _edge_points(model, edge_id: int, parameters: Sequence[float]) -> np.ndarray:
    return np.asarray(model.evaluate_edge_many(edge_id, np.asarray(parameters, dtype=float)), dtype=float)


def _bezier_subcurve(points: np.ndarray, lower: float, upper: float) -> np.ndarray:
    if lower <= 0.0 and upper >= 1.0:
        return np.asarray(points, dtype=float)
    left, _right = _split_bezier(points, upper)
    if lower <= 0.0:
        return left
    relative = lower / upper if upper > 0.0 else 0.0
    _discard, selected = _split_bezier(left, relative)
    return selected


def _split_bezier(points: np.ndarray, parameter: float) -> tuple[np.ndarray, np.ndarray]:
    levels = [np.asarray(points, dtype=float)]
    while len(levels[-1]) > 1:
        previous = levels[-1]
        levels.append((1.0 - parameter) * previous[:-1] + parameter * previous[1:])
    return (
        np.asarray([level[0] for level in levels]),
        np.asarray([level[-1] for level in reversed(levels)]),
    )


def _angle_candidates(start: float, end: float, phase: float) -> Iterable[float]:
    lower, upper = sorted((start, end))
    first = int(ceil((lower - phase) / pi))
    last = int(floor((upper - phase) / pi))
    for index in range(first, last + 1):
        yield phase + index * pi


def _curve_bounds(model, edge_id: int, lower: float, upper: float) -> _Bounds:
    edge = model.edges[edge_id]
    if isinstance(edge.curve, Straight):
        points = _edge_points(model, edge_id, (lower, upper))
    elif isinstance(edge.curve, Spline):
        points = _bezier_subcurve(model._spline_points(edge), lower, upper)  # noqa: SLF001
    elif isinstance(edge.curve, Arc):
        frame = model.arc_frame(edge_id)
        start = lower * frame.sweep
        end = upper * frame.sweep
        parameters = [lower, upper]
        for coordinate in range(3):
            phase = atan2(float(frame.e2[coordinate]), float(frame.e1[coordinate]))
            for angle in _angle_candidates(start, end, phase):
                if frame.sweep != 0.0:
                    parameters.append(float(np.clip(angle / frame.sweep, lower, upper)))
        points = _edge_points(model, edge_id, parameters)
    elif isinstance(edge.curve, EXACT_CURVES):
        low, high = edge.curve.bounds(lower, upper)
        return _Bounds(low, high)
    else:  # pragma: no cover - closed built-in curve algebra
        raise GeometryError(f"unsupported curve {type(edge.curve).__name__}")
    low = np.nextafter(points.min(axis=0), -np.inf)
    high = np.nextafter(points.max(axis=0), np.inf)
    return _Bounds(low, high)


def _curve_derivative(model, edge_id: int, parameter: float) -> np.ndarray:
    edge = model.edges[edge_id]
    if isinstance(edge.curve, Straight):
        return model.vertex_position(edge.end) - model.vertex_position(edge.start)
    if isinstance(edge.curve, Arc):
        frame = model.arc_frame(edge_id)
        angle = parameter * frame.sweep
        return frame.radius * frame.sweep * (
            -np.sin(angle) * frame.e1 + np.cos(angle) * frame.e2
        )
    if isinstance(edge.curve, EXACT_CURVES):
        return edge.curve.derivative(float(parameter))
    assert isinstance(edge.curve, Spline)
    points = model._spline_points(edge)  # noqa: SLF001
    derivative = (len(points) - 1) * (points[1:] - points[:-1])
    if len(derivative) == 1:
        return derivative[0]
    work = np.asarray(derivative, dtype=float)
    for _ in range(1, len(derivative)):
        work = (1.0 - parameter) * work[:-1] + parameter * work[1:]
    return work[0]


def _newton_curve_pair(
    model,
    first_edge: int,
    second_edge: int,
    first_parameter: float,
    second_parameter: float,
    policy: IntersectionQualificationPolicy,
) -> tuple[float, float, np.ndarray, float]:
    first_t = float(np.clip(first_parameter, 0.0, 1.0))
    second_t = float(np.clip(second_parameter, 0.0, 1.0))
    for _ in range(policy.max_newton_iterations):
        first_point = _edge_points(model, first_edge, (first_t,))[0]
        second_point = _edge_points(model, second_edge, (second_t,))[0]
        difference = first_point - second_point
        jacobian = np.column_stack(
            (
                _curve_derivative(model, first_edge, first_t),
                -_curve_derivative(model, second_edge, second_t),
            )
        )
        if not np.all(np.isfinite(jacobian)) or np.linalg.matrix_rank(jacobian) < 2:
            break
        delta, *_ = np.linalg.lstsq(jacobian, -difference, rcond=None)
        next_first = float(np.clip(first_t + delta[0], 0.0, 1.0))
        next_second = float(np.clip(second_t + delta[1], 0.0, 1.0))
        if max(abs(next_first - first_t), abs(next_second - second_t)) <= model.tolerance.parameter:
            first_t, second_t = next_first, next_second
            break
        first_t, second_t = next_first, next_second
    first_point = _edge_points(model, first_edge, (first_t,))[0]
    second_point = _edge_points(model, second_edge, (second_t,))[0]
    return first_t, second_t, 0.5 * (first_point + second_point), float(
        np.linalg.norm(first_point - second_point)
    )


def _same_bezier_overlap(model, first_edge: int, second_edge: int, tolerance: float):
    first = model.edges[first_edge]
    second = model.edges[second_edge]
    if not isinstance(first.curve, Spline) or not isinstance(second.curve, Spline):
        return None
    first_points = model._spline_points(first)  # noqa: SLF001
    second_points = model._spline_points(second)  # noqa: SLF001
    if first_points.shape != second_points.shape:
        return None
    direct = float(np.max(np.linalg.norm(first_points - second_points, axis=1)))
    reverse = float(np.max(np.linalg.norm(first_points - second_points[::-1], axis=1)))
    if min(direct, reverse) > tolerance:
        return None
    reversed_second = reverse < direct
    witnesses = _edge_points(model, first_edge, (0.0, 1.0))
    certificate = _certificate(
        "bezier_control_polygon_identity",
        tolerance,
        residual=min(direct, reverse),
    )
    return IntersectionComponent(
        tuple(tuple(float(value) for value in point) for point in witnesses),
        IntersectionQuality.VERIFIED_APPROXIMATE,
        first_parameter_range=ParameterRange(0.0, 1.0),
        second_parameter_range=ParameterRange(1.0, 0.0) if reversed_second else ParameterRange(0.0, 1.0),
        first_parameter_path=((0.0,), (1.0,)),
        second_parameter_path=((1.0,), (0.0,)) if reversed_second else ((0.0,), (1.0,)),
        max_residual=min(direct, reverse),
        certificate=certificate,
    )


def _bezier_power_coefficients(points: np.ndarray) -> np.ndarray:
    degree = len(points) - 1
    coefficients = np.zeros((degree + 1, 3), dtype=float)
    for index, point in enumerate(points):
        scale = float(comb(degree, index))
        for power in range(degree - index + 1):
            coefficients[index + power] += (
                scale
                * float(comb(degree - index, power))
                * ((-1.0) ** power)
                * point
            )
    return coefficients


def _line_spline_intersection(
    model,
    first: EntityHandle,
    second: EntityHandle,
    tolerance: float,
    parameter_tolerance: float,
) -> IntersectionResult | None:
    first_edge = model.edges[first.id]
    second_edge = model.edges[second.id]
    if isinstance(first_edge.curve, Straight) and isinstance(second_edge.curve, Spline):
        line_handle, spline_handle, line_first = first, second, True
    elif isinstance(first_edge.curve, Spline) and isinstance(second_edge.curve, Straight):
        line_handle, spline_handle, line_first = second, first, False
    else:
        return None
    line = model.edges[line_handle.id]
    origin = model.vertex_position(line.start)
    direction = model.vertex_position(line.end) - origin
    length_squared = float(direction @ direction)
    if length_squared <= tolerance * tolerance:
        return None
    control = model._spline_points(model.edges[spline_handle.id])  # noqa: SLF001
    coefficients = _bezier_power_coefficients(control)
    cross_coefficients = np.cross(direction[None, :], coefficients)
    coordinate = int(
        np.argmax(np.linalg.norm(cross_coefficients, axis=0))
    )
    polynomial = cross_coefficients[:, coordinate]
    coefficient_scale = max(
        float(np.max(np.linalg.norm(cross_coefficients, axis=1))),
        tolerance,
    )
    while len(polynomial) > 1 and abs(float(polynomial[-1])) <= np.finfo(float).eps * coefficient_scale:
        polynomial = polynomial[:-1]
    if len(polynomial) <= 1:
        return None
    roots = np.roots(polynomial[::-1])
    imaginary_tolerance = max(np.sqrt(parameter_tolerance), 32.0 * np.finfo(float).eps)
    candidates = sorted(
        float(np.clip(root.real, 0.0, 1.0))
        for root in roots
        if abs(float(root.imag)) <= imaginary_tolerance
        and -parameter_tolerance <= float(root.real) <= 1.0 + parameter_tolerance
    )
    accepted: list[tuple[float, float, np.ndarray, float]] = []
    for spline_parameter in candidates:
        point = _edge_points(model, spline_handle.id, (spline_parameter,))[0]
        line_parameter = float((point - origin) @ direction / length_squared)
        projected = origin + line_parameter * direction
        residual = float(np.linalg.norm(point - projected))
        if (
            residual > tolerance
            or line_parameter < -parameter_tolerance
            or line_parameter > 1.0 + parameter_tolerance
        ):
            continue
        made = (
            line_parameter,
            spline_parameter,
            0.5 * (point + projected),
            residual,
        )
        if accepted and abs(spline_parameter - accepted[-1][1]) <= imaginary_tolerance:
            if residual < accepted[-1][3]:
                accepted[-1] = made
        else:
            accepted.append(made)
    if not accepted:
        return _result(
            first,
            second,
            IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="line_bezier_polynomial",
            diagnostics=("certified_line_spline_disjoint",),
            boxes=len(roots),
        )
    components = []
    kinds = []
    for line_parameter, spline_parameter, point, residual in accepted:
        spline_tangent = _curve_derivative(
            model, spline_handle.id, spline_parameter
        )
        tangent = float(np.linalg.norm(np.cross(direction, spline_tangent))) <= (
            model.tolerance.angular
            * float(np.linalg.norm(direction))
            * float(np.linalg.norm(spline_tangent))
        )
        endpoint = min(
            line_parameter,
            spline_parameter,
            1.0 - line_parameter,
            1.0 - spline_parameter,
        ) <= parameter_tolerance
        kind = (
            IntersectionKind.TANGENT
            if tangent and not endpoint
            else IntersectionKind.TOUCH_POINT
            if tangent or endpoint
            else IntersectionKind.CROSS
        )
        kinds.append(kind)
        first_parameter = line_parameter if line_first else spline_parameter
        second_parameter = spline_parameter if line_first else line_parameter
        certificate = _certificate(
            "line_bezier_polynomial",
            tolerance,
            residual=residual,
            boxes=len(roots),
        )
        components.append(
            IntersectionComponent(
                (tuple(float(value) for value in point),),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter=(first_parameter,),
                second_parameter=(second_parameter,),
                first_parameter_path=((first_parameter,),),
                second_parameter_path=((second_parameter,),),
                max_residual=residual,
                certificate=certificate,
                first_subparent=first,
                second_subparent=second,
            )
        )
    kind = next(
        item
        for item in (
            IntersectionKind.CROSS,
            IntersectionKind.TANGENT,
            IntersectionKind.TOUCH_POINT,
        )
        if item in kinds
    )
    return _result(
        first,
        second,
        kind,
        components,
        tolerance=tolerance,
        algorithm="line_bezier_polynomial",
        dimension=IntersectionDimension.POINT,
        boxes=len(roots),
    )


def qualified_curve_curve(
    model,
    first: EntityHandle,
    second: EntityHandle,
    qualification: IntersectionQualificationPolicy | None = None,
    *,
    box_margin: float = 0.0,
) -> IntersectionResult:
    """Qualify one bounded built-in curve pair in deterministic parameter order.

    ``box_margin`` widens the pruning test only (the two curves' rounding
    margins summed); subdivision order and termination use the unwidened boxes.
    """

    policy = qualification or DEFAULT_INTERSECTION_QUALIFICATION_POLICY
    first_bounds = _curve_bounds(model, first.id, 0.0, 1.0)
    second_bounds = _curve_bounds(model, second.id, 0.0, 1.0)
    extent = feature_extent(np.vstack((first_bounds.lower, first_bounds.upper, second_bounds.lower, second_bounds.upper)))
    tolerance = model.tolerance.effective_length(extent)
    parameter_tolerance = max(
        model.tolerance.effective_parameter(model.edge_length(first.id), extent),
        model.tolerance.effective_parameter(model.edge_length(second.id), extent),
    )

    same = _same_bezier_overlap(model, first.id, second.id, tolerance)
    if same is not None:
        return _result(
            first,
            second,
            IntersectionKind.COINCIDENT,
            (same,),
            tolerance=tolerance,
            algorithm="bezier_control_polygon_identity",
            dimension=IntersectionDimension.CURVE,
        )
    line_spline = _line_spline_intersection(
        model, first, second, tolerance, parameter_tolerance
    )
    if line_spline is not None:
        return line_spline

    queue: list[tuple[float, float, int, _CurveBox, _CurveBox]] = [
        (
            0.0,
            0.0,
            0,
            _CurveBox(0.0, 1.0, 0, first_bounds),
            _CurveBox(0.0, 1.0, 0, second_bounds),
        )
    ]
    heapq.heapify(queue)
    serial = 1
    roots: list[tuple[float, float, np.ndarray, float, float]] = []
    boxes = 0
    subdivisions = 0
    unresolved = False
    minimum_separation = float("inf")
    while queue:
        _first_key, _second_key, _serial, first_box, second_box = heapq.heappop(queue)
        boxes += 1
        if boxes > policy.max_boxes_per_pair:
            unresolved = True
            break
        separation = first_box.bounds.distance(second_box.bounds, box_margin)
        minimum_separation = min(minimum_separation, separation)
        if separation > tolerance:
            continue
        first_span = first_box.upper - first_box.lower
        second_span = second_box.upper - second_box.lower
        enclosure = max(first_box.bounds.diagonal, second_box.bounds.diagonal)
        terminal = (
            max(first_box.depth, second_box.depth) >= policy.max_subdivision_depth
            or (
                first_span <= parameter_tolerance
                and second_span <= parameter_tolerance
            )
            or enclosure <= 2.0 * tolerance
        )
        if terminal:
            first_t, second_t, witness, residual = _newton_curve_pair(
                model,
                first.id,
                second.id,
                0.5 * (first_box.lower + first_box.upper),
                0.5 * (second_box.lower + second_box.upper),
                policy,
            )
            if residual <= tolerance:
                roots.append((first_t, second_t, witness, residual, enclosure))
            elif enclosure > 8.0 * tolerance and max(first_box.depth, second_box.depth) >= policy.max_subdivision_depth:
                unresolved = True
            continue
        first_straight = isinstance(model.edges[first.id].curve, Straight)
        second_straight = isinstance(model.edges[second.id].curve, Straight)
        split_first = (
            False
            if first_straight and not second_straight
            else True
            if second_straight and not first_straight
            else first_box.bounds.diagonal * first_span
            >= second_box.bounds.diagonal * second_span
        )
        if split_first:
            middle = 0.5 * (first_box.lower + first_box.upper)
            children = (
                _CurveBox(first_box.lower, middle, first_box.depth + 1, _curve_bounds(model, first.id, first_box.lower, middle)),
                _CurveBox(middle, first_box.upper, first_box.depth + 1, _curve_bounds(model, first.id, middle, first_box.upper)),
            )
            for child in children:
                heapq.heappush(
                    queue,
                    (child.lower, second_box.lower, serial, child, second_box),
                )
                serial += 1
        else:
            middle = 0.5 * (second_box.lower + second_box.upper)
            children = (
                _CurveBox(second_box.lower, middle, second_box.depth + 1, _curve_bounds(model, second.id, second_box.lower, middle)),
                _CurveBox(middle, second_box.upper, second_box.depth + 1, _curve_bounds(model, second.id, middle, second_box.upper)),
            )
            for child in children:
                heapq.heappush(
                    queue,
                    (first_box.lower, child.lower, serial, first_box, child),
                )
                serial += 1
        subdivisions += 1

    if unresolved:
        return _result(
            first,
            second,
            IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="curve_curve_subdivision",
            diagnostics=("curve_pair_subdivision_not_complete",),
            boxes=boxes,
            subdivisions=subdivisions,
        )

    roots.sort(key=lambda item: (item[0], item[1], tuple(item[2])))
    unique: list[tuple[float, float, np.ndarray, float, float]] = []
    for root in roots:
        if unique and (
            abs(root[0] - unique[-1][0]) <= parameter_tolerance
            and abs(root[1] - unique[-1][1]) <= parameter_tolerance
        ):
            if root[3] < unique[-1][3]:
                unique[-1] = root
            continue
        unique.append(root)
    if len(unique) > policy.max_components:
        return _result(
            first,
            second,
            IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="curve_curve_subdivision",
            diagnostics=("curve_pair_component_limit_exceeded",),
            boxes=boxes,
            subdivisions=subdivisions,
        )
    if not unique:
        separation = minimum_separation if np.isfinite(minimum_separation) else tolerance
        return _result(
            first,
            second,
            IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="curve_curve_subdivision",
            diagnostics=("certified_curve_pair_disjoint",),
            boxes=boxes,
            subdivisions=subdivisions,
            separation=max(0.0, separation),
        )

    components: list[IntersectionComponent] = []
    kinds: list[IntersectionKind] = []
    for first_t, second_t, witness, residual, enclosure in unique:
        first_derivative = _curve_derivative(model, first.id, first_t)
        second_derivative = _curve_derivative(model, second.id, second_t)
        first_length = float(np.linalg.norm(first_derivative))
        second_length = float(np.linalg.norm(second_derivative))
        tangent = (
            first_length <= tolerance
            or second_length <= tolerance
            or float(np.linalg.norm(np.cross(first_derivative, second_derivative)))
            <= model.tolerance.angular * first_length * second_length
        )
        endpoint = min(first_t, second_t, 1.0 - first_t, 1.0 - second_t) <= parameter_tolerance
        kind = IntersectionKind.TANGENT if tangent and not endpoint else (
            IntersectionKind.TOUCH_POINT if endpoint else IntersectionKind.CROSS
        )
        kinds.append(kind)
        certificate = _certificate(
            "curve_curve_subdivision",
            tolerance,
            residual=residual,
            enclosure=enclosure,
            boxes=boxes,
            subdivisions=subdivisions,
        )
        components.append(
            IntersectionComponent(
                (tuple(float(value) for value in witness),),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter=(first_t,),
                second_parameter=(second_t,),
                first_parameter_path=((first_t,),),
                second_parameter_path=((second_t,),),
                max_residual=residual,
                certificate=certificate,
                first_subparent=first,
                second_subparent=second,
            )
        )
    precedence = (IntersectionKind.CROSS, IntersectionKind.TANGENT, IntersectionKind.TOUCH_POINT)
    kind = next(candidate for candidate in precedence if candidate in kinds)
    return _result(
        first,
        second,
        kind,
        components,
        tolerance=tolerance,
        algorithm="curve_curve_subdivision",
        dimension=IntersectionDimension.POINT,
        boxes=boxes,
        subdivisions=subdivisions,
    )


def _surface_point_derivatives(model, face_id: int, uv: Sequence[float]):
    face = model.faces[face_id]
    surface = face.surface
    if surface is None:
        raise GeometryError(f"face {face_id} has no authoritative support")
    u, v = float(uv[0]), float(uv[1])
    if isinstance(surface, CoonsSurface) and not surface.has_boundaries:
        return model._topology_face_point_and_derivatives(face_id, u, v)  # noqa: SLF001
    point = np.asarray(surface.evaluate(u, v), dtype=float)
    du, dv = _surface_derivatives_many(surface, np.asarray(((u, v),), dtype=float))
    return point, du[0], dv[0]


class _PlaneChart:
    """How the support uv of one face may be treated by this module.

    A ``Plane`` is an unbounded affine chart: its stored frame is free and
    need not cover the face (the ANYfem webs store frames whose unit square
    misses most of the face).  Clipping such uv to ``[0, 1]^2`` evaluates the
    support metres away from the queried point and certifies real crossings
    as disjoint.  ``unbounded`` is True only for an exact ``Plane`` support
    whose frame is not proven to cover the face; every other support, and a
    Plane whose frame provably covers the face, keeps the historical bounded
    treatment bit for bit.  ``box`` is the face's conservative support-uv
    box ``((u_min, v_min), (u_max, v_max))`` or ``None`` when no conservative
    box is available for its trim curves.
    """

    __slots__ = ("unbounded", "box")

    def __init__(self, unbounded: bool, box: np.ndarray | None = None) -> None:
        self.unbounded = unbounded
        self.box = box


_BOUNDED_CHART = _PlaneChart(False)


_COVER_PIECE_BUDGET = 4096
_COVER_MAX_DEPTH = 48
# Rounding pads of the covering test (S0g round 4, Codex R3 P1).
_UNIT_ROUNDOFF = 2.0 ** -53
_PAD_GAMMA = 16.0 * _UNIT_ROUNDOFF
_PAD_SAFETY = 2.0
_PAD_MEANINGFUL = 0.25


def _round_up(value: Fraction) -> float:
    """The smallest double not below a non-negative rational."""

    result = float(value)
    if Fraction(result) < value:
        result = float(np.nextafter(result, np.inf))
    return result


class _ExactPlaneUV:
    """The exact support uv of a ``Plane``: ``uv(p) = R p - c`` over the rationals.

    ``R = (A^T A)^-1 A^T`` with ``A = [u_vector, v_vector]`` and ``c = R origin``
    is the least-squares ``Plane.local_uv`` evaluated without rounding on the
    stored doubles.  ``rows`` / ``offset`` are ``R`` / ``c`` rounded to nearest
    once (relative error at most the unit roundoff per entry).
    """

    __slots__ = ("exact_rows", "exact_offset", "rows", "offset", "abs_rows", "abs_offset")

    def __init__(self, plane: Plane) -> None:
        u = tuple(Fraction(float(x)) for x in plane.u_vector)
        v = tuple(Fraction(float(x)) for x in plane.v_vector)
        o = tuple(Fraction(float(x)) for x in plane.origin)
        uu = sum(a * a for a in u)
        uv = sum(a * b for a, b in zip(u, v))
        vv = sum(b * b for b in v)
        det = uu * vv - uv * uv
        if det <= 0:
            raise GeometryError("plane frame is degenerate")
        first = tuple((vv * a - uv * b) / det for a, b in zip(u, v))
        second = tuple((uu * b - uv * a) / det for a, b in zip(u, v))
        self.exact_rows = (first, second)
        self.exact_offset = tuple(sum(r * x for r, x in zip(row, o)) for row in self.exact_rows)
        self.rows = np.asarray([[float(r) for r in row] for row in self.exact_rows], dtype=float)
        self.offset = np.asarray([float(c) for c in self.exact_offset], dtype=float)
        self.abs_rows = np.abs(self.rows)
        self.abs_offset = np.abs(self.offset)

    def exact_uv(self, point) -> tuple[Fraction, Fraction]:
        p = tuple(x if isinstance(x, Fraction) else Fraction(float(x)) for x in point)
        return tuple(
            sum(r * x for r, x in zip(row, p)) - c for row, c in zip(self.exact_rows, self.exact_offset)
        )

    def exactly_inside(self, points, lower_limit, upper_limit) -> bool:
        """Exact test that every point's uv lies in the (double) limits."""

        lows = tuple(Fraction(float(x)) for x in lower_limit)
        highs = tuple(Fraction(float(x)) for x in upper_limit)
        for point in points:
            for value, low, high in zip(self.exact_uv(point), lows, highs):
                if not low <= value <= high:
                    return False
        return True


_ARC_MAX_SCALE = 1.0e5


def _sqrt_bounds(value: Fraction) -> tuple[float, float]:
    """Doubles ``lo <= sqrt(value) <= hi`` for a non-negative rational."""

    root = float(np.sqrt(float(value)))
    lo = hi = root
    while lo > 0.0 and Fraction(lo) * Fraction(lo) > value:
        lo = float(np.nextafter(lo, 0.0))
    while Fraction(hi) * Fraction(hi) < value:
        hi = float(np.nextafter(hi, np.inf))
    return lo, hi


def _fraction_cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _exact_circumcircle(points):
    """Exact circle through three stored points (the same formula as ``arc_frame``, in rationals).

    Returns ``(h, a - h, r^2, n, |n|^2)`` with ``n = ab x ac``, or ``None`` for
    collinear points.
    """

    a, b, c = (tuple(Fraction(float(x)) for x in point) for point in points)
    ab = tuple(q - p for p, q in zip(a, b))
    ac = tuple(q - p for p, q in zip(a, c))
    normal = _fraction_cross(ab, ac)
    normal_sq = sum(x * x for x in normal)
    if normal_sq == 0:
        return None
    ab_sq = sum(x * x for x in ab)
    ac_sq = sum(x * x for x in ac)
    first = _fraction_cross(ac, normal)
    second = _fraction_cross(normal, ab)
    h = tuple(p + (ab_sq * f + ac_sq * s) / (2 * normal_sq) for p, f, s in zip(a, first, second))
    radial = tuple(p - q for p, q in zip(a, h))
    return h, radial, sum(x * x for x in radial), normal, normal_sq


def _exact_arc_disc(points, exact):
    """Conservative uv box of the exact circle through three stored points, or ``None``.

    ``uv_k(X) = uv_k(h) + R_k (X - h)`` and ``|R_k (X - h)| <= |R_k|_2 r``.
    """

    if not all(np.all(np.isfinite(np.asarray(point, dtype=float))) for point in points):
        return None
    circle = _exact_circumcircle(points)
    if circle is None:
        return None
    h, _radial, radius_sq, _normal, _normal_sq = circle
    _r_lo, r_hi = _sqrt_bounds(radius_sq)
    centre = exact.exact_uv(h)
    lower, upper = np.zeros(2), np.zeros(2)
    for k in range(2):
        _n_lo, n_hi = _sqrt_bounds(sum(x * x for x in exact.exact_rows[k]))
        reach = Fraction(r_hi) * Fraction(n_hi)
        lower[k] = -_round_up(reach - centre[k])
        upper[k] = _round_up(centre[k] + reach)
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        return None
    return lower, upper


def _arc_construction_bound(start, via, end, frame):
    """How far the rounded ``arc_frame`` can sit from the exact arc of its stored points.

    The arc's definition is the exact circle through the stored doubles
    ``a`` (start), ``b`` (via) and ``c`` (end), from ``a`` through ``b`` to
    ``c``; ``model.arc_frame`` is a rounded construction of it (centre ``c~``,
    radius ``rho``, axes ``e1, e2``, sweep ``s~``).  With the exact centre ``h``
    and exact axes ``r e1^ = a - h``, ``r e2^ = n^ x (a - h)`` (``n = ab x ac``),
    the exact arc point ``X(t) = h + r (cos t e1^ + sin t e2^)`` and the frame
    point ``F(t) = c~ + rho (cos t e1 + sin t e2)`` differ componentwise by at
    most ``dev = |h - c~| + |r e1^ - rho e1| + |r e2^ - rho e2|``; every term is
    measured in rationals from the stored points (``|n|`` enclosed by
    outward-rounded square roots) and rounded up, so this is an a-posteriori
    bound of the construction error rather than an a-priori conditioning
    estimate.  The exact sweep ``S`` differs from ``s~``: an angle of a point
    ``p`` on the circle (p = b, c) moves by at most ``(pi/2) sqrt2 eps / r``
    with ``eps = 3 |dev|_1 + 8 u rho + 8 u (|p|_1 + |c~|_1)`` (centre, axis and
    radius deviations plus the rounding of the frame's own dot products),
    plus ``128 u`` for arctan2 and the wrap.  Returns ``(dev, sweep_error)``,
    or ``None`` (decline: the caller does not prove coverage) when the arc is
    ill-conditioned: a non-finite intermediate, collinear points, radius
    above 1e5 m, ``sqrt2 eps > r / 2``, ``|dev|_1 > r / 10``, or when the via
    or end angle lies within its error of the wrap or of each other (the
    frame might then sweep the complementary arc).
    """

    points = [np.asarray(item, dtype=float) for item in (start, via, end)]
    center = np.asarray(frame.center, dtype=float)
    e1 = np.asarray(frame.e1, dtype=float)
    e2 = np.asarray(frame.e2, dtype=float)
    rho = float(frame.radius)
    values = np.concatenate(points + [center, e1, e2, np.asarray((rho, float(frame.sweep)))])
    if not np.all(np.isfinite(values)) or not 0.0 < rho <= _ARC_MAX_SCALE:
        return None
    circle = _exact_circumcircle(points)
    if circle is None:
        return None
    h, radial, radius_sq, normal, normal_sq = circle
    r_lo, r_hi = _sqrt_bounds(radius_sq)
    if not (0.0 < r_lo and r_hi <= _ARC_MAX_SCALE):
        return None
    n_lo, n_hi = _sqrt_bounds(normal_sq)
    if not n_lo > 0.0:
        return None
    axis = _fraction_cross(normal, radial)
    deviation = np.zeros(3)
    for j in range(3):
        rho_e1 = Fraction(rho) * Fraction(float(e1[j]))
        rho_e2 = Fraction(rho) * Fraction(float(e2[j]))
        ends = (axis[j] / Fraction(n_hi), axis[j] / Fraction(n_lo))
        deviation[j] = (
            _round_up(abs(h[j] - Fraction(float(center[j]))))
            + _round_up(abs(radial[j] - rho_e1))
            + _round_up(max(abs(end - rho_e2) for end in ends))
        )
    deviation = deviation * (1.0 + 4.0 * _UNIT_ROUNDOFF)
    total = float(deviation.sum())
    if not (np.isfinite(total) and total <= 0.1 * r_lo):
        return None

    def angle_error(point):
        eps = 3.0 * total + 8.0 * _UNIT_ROUNDOFF * (rho + float(np.abs(point).sum()) + float(np.abs(center).sum()))
        if not np.sqrt(2.0) * eps <= 0.5 * r_lo:
            return None
        return (np.pi / 2.0) * np.sqrt(2.0) * eps / r_lo * (1.0 + 1.0e-6) + 128.0 * _UNIT_ROUNDOFF

    via_error = angle_error(points[1])
    end_error = angle_error(points[2])
    if via_error is None or end_error is None:
        return None
    theta_via = _wrapped_angle(points[1] - center, e1, e2)
    theta_end = _wrapped_angle(points[2] - center, e1, e2)
    period = 2.0 * np.pi
    if not (
        via_error < theta_via < period - via_error
        and end_error < theta_end < period - end_error
        and abs(theta_via - theta_end) > via_error + end_error
    ):
        return None
    return deviation, end_error + 64.0 * _UNIT_ROUNDOFF


def _plane_face_uv_extent(model, face_id: int, plane: Plane, slack: np.ndarray):
    """Conservative support-uv box of a face on an exact ``Plane`` support,
    and whether the stored frame provably covers the face.

    ``Plane.local_uv`` is affine, so the uv image of the face lies in the
    convex hull of the uv images of its trim curves.  Straight edges map to
    their endpoints and arcs to their exact angular extrema (as in the model's
    spatial bounds).  Bezier splines are bounded by their control polygons and
    exact curves by the interval image of their conservative ``bounds``; both
    are subdivided adaptively (de Casteljau / parameter halving) until every
    piece is proven inside ``[-slack, 1 + slack]^2``, a curve point is found
    outside it, or the piece budget is spent.  Returns ``(box, covers)``:
    ``box`` is ``None`` for a curve type without conservative bounds;
    ``covers`` is True only when coverage is proven.

    Rounding (S0g round 4).  "Proven" refers to the exact uv of the stored
    doubles (``_ExactPlaneUV``), never to rounded values: every floating uv
    bound below carries an outward pad ``E_k`` (k = u, v) that bounds its
    rounding error, and coverage is claimed only when the padded bound lies
    inside the limits or an exact rational test of exact data proves it.
    With ``g = 16 u`` (u = 2^-53 the unit roundoff), ``|R~_k|`` the absolute
    row k of the rounded ``R``, ``|c~_k|`` its offset and ``P`` a point:

    * points evaluated as ``R~ p - c~``: ``E_k(p) = g (|R~_k| |p| + |c~_k|)``
      (the rounding of ``R`` and ``c`` to nearest, a three-term dot product
      and one subtraction need at most ``5 u (1 + u)``);
    * arc points ``q~ = c + r (cos t e1 + sin t e2)`` add the world error
      ``g (|c| + r (|e1| + |e2|))`` mapped by ``|R~_k|``, plus
      ``r a_k d^2 / 2`` for the extremum missed by an angle error ``d``.
      The arc is the exact circle through its stored start/via/end points,
      not the rounded ``model.arc_frame`` (S0g round 5, Codex R4 P2): the
      construction deviation ``dev`` and sweep error of
      ``_arc_construction_bound`` add ``2 |R~_k| dev`` and enter ``d``, and
      the exact end vertices join the candidates.  An ill-conditioned arc
      (no meaningful bound, radius above 1e5 m) or a frame vector above
      1e5 m never proves coverage; such an arc is boxed by its exact disc;
    * de Casteljau pieces at depth ``m`` of a degree-``n`` spline add the
      world error ``m n u max|P|`` (each midpoint is one rounding; averaging
      does not amplify earlier errors) mapped by ``|R~_k|``;
    * exact curves bounded in the frame (``curve.transformed(to_frame)``, the
      route Codex R3 P1 broke at 1e8 m): the transformed data differ from the
      exact uv of the original data by ``dM_k |P| + dt_k + g (|T_k| |P| +
      |t_k|)`` per datum, where ``dM_k = ||T_k - R_k||_1`` and ``dt_k =
      |t_k + c_k|`` are measured exactly between the float ``to_frame`` rows
      ``(T_k, t_k)`` and ``(R_k, -c_k)``; a curve point is a combination of
      its data with absolute coefficient sum at most ``L`` (1 for NURBS
      curves and curves on NURBS supports, convex hull with positive weights,
      and for line ranges; 1 + sqrt 2 < 3 for elliptic arcs).  Curves stored
      as a 4x4 ``transform`` of a reference chart instead use ``|C~_k - (T
      M)_k| |x_ref| + dM_k |w| + dt_k`` with the composed-matrix error
      measured exactly, ``|x_ref|`` from the reference chart's bounds and
      ``|w|`` from the curve's world bounds.  Other exact curves use the
      world-box route, padded by ``E_k`` of its centre plus the rounding of
      ``|R~| half``.

    All pads are multiplied by ``_PAD_SAFETY`` = 2 for the rounding of their
    own evaluation; the returned box is padded too.  A pad that is not
    finite or exceeds ``_PAD_MEANINGFUL`` (the bound no longer means
    anything at this coordinate scale) never proves coverage: the face takes
    the fail-closed unbounded path.  Exact data are tested exactly (straight
    edge vertices, a spline's own control polygon, a line range's exact end
    points, a NURBS curve's control points), so exact-fit frames keep their
    covering decision at every scale.
    """

    face = model.faces[face_id]
    try:
        exact = _ExactPlaneUV(plane)
    except (GeometryError, ZeroDivisionError, ValueError, OverflowError):
        return None, False
    rows, offset, abs_rows, abs_offset = exact.rows, exact.offset, exact.abs_rows, exact.abs_offset
    if not (np.all(np.isfinite(rows)) and np.all(np.isfinite(offset))):
        return None, False
    # World -> (u, v, n) affine map; the normal is orthogonal to the frame, so
    # its first two coordinates are the least-squares Plane.local_uv.
    to_frame = np.eye(4)
    to_frame[:3, :3] = np.linalg.inv(np.column_stack((plane.u_vector, plane.v_vector, plane.normal)))
    to_frame[:3, 3] = -to_frame[:3, :3] @ np.asarray(plane.origin, dtype=float)
    if not np.all(np.isfinite(to_frame)):
        return None, False
    # Exact distance of the float frame map's uv rows from (R, -c).
    frame_rows = tuple(tuple(Fraction(float(x)) for x in to_frame[k]) for k in range(2))
    frame_dm = np.asarray(
        [
            _round_up(sum(abs(t - r) for t, r in zip(frame_rows[k][:3], exact.exact_rows[k])))
            for k in range(2)
        ],
        dtype=float,
    )
    frame_dt = np.asarray(
        [_round_up(abs(frame_rows[k][3] + exact.exact_offset[k])) for k in range(2)], dtype=float
    )
    frame_abs = np.abs(to_frame[:2, :3]).sum(axis=1)
    frame_abs_t = np.abs(to_frame[:2, 3])
    lower_limit = -slack
    upper_limit = 1.0 + slack
    frame_scale = float(max(np.linalg.norm(plane.u_vector), np.linalg.norm(plane.v_vector)))
    state = {"lower": np.full(2, np.inf), "upper": np.full(2, -np.inf), "covers": True, "pieces": 0}

    def uv_of(point) -> np.ndarray:
        return rows @ np.asarray(point, dtype=float) - offset

    def point_pad(point) -> np.ndarray:
        return _PAD_GAMMA * (abs_rows @ np.abs(np.asarray(point, dtype=float)) + abs_offset)

    def padded(lower, upper, pad):
        pad = _PAD_SAFETY * np.asarray(pad, dtype=float)
        return lower - pad, upper + pad, pad

    def inside(lower, upper, pad) -> bool:
        if not (np.all(np.isfinite(pad)) and np.all(pad <= _PAD_MEANINGFUL)):
            return False
        return bool(np.all(lower >= lower_limit) and np.all(upper <= upper_limit))

    def outside(uv) -> bool:
        return bool(np.any(uv < lower_limit) or np.any(uv > upper_limit))

    def include(lower, upper) -> None:
        state["lower"] = np.minimum(state["lower"], lower)
        state["upper"] = np.maximum(state["upper"], upper)

    def include_points(points, world_pads=None, extra=None, exact_points=None) -> None:
        points = [np.asarray(point, dtype=float) for point in points]
        values = np.asarray([uv_of(point) for point in points], dtype=float)
        pads = np.asarray([point_pad(point) for point in points], dtype=float)
        if world_pads is not None:
            pads = pads + np.asarray([abs_rows @ item for item in world_pads], dtype=float)
        if extra is not None:
            pads = pads + extra
        pad = pads.max(axis=0)
        lower, upper, pad = padded(values.min(axis=0), values.max(axis=0), pad)
        include(lower, upper)
        if inside(lower, upper, pad):
            return
        if exact_points is not None and exact.exactly_inside(exact_points, lower_limit, upper_limit):
            return
        state["covers"] = False

    def refine(pieces, hull, on_curve, split, exact_proof=None) -> None:
        # pieces: list of (piece, depth); hull(piece, depth) -> padded uv box
        # (lower, upper, pad); on_curve(piece) -> uv of points on the curve;
        # split(piece) -> two pieces; exact_proof(piece, depth) -> True when
        # exact data prove the piece inside.
        while pieces:
            piece, depth = pieces.pop()
            lower, upper, pad = hull(piece, depth)
            if inside(lower, upper, pad) or (
                exact_proof is not None and exact_proof(piece, depth)
            ):
                include(lower, upper)
                continue
            state["pieces"] += 1
            if (
                not state["covers"]
                or depth >= _COVER_MAX_DEPTH
                or state["pieces"] > _COVER_PIECE_BUDGET
                or any(outside(uv) for uv in on_curve(piece))
            ):
                # Not proven inside: keep the conservative hull, stop refining.
                state["covers"] = False
                include(lower, upper)
                continue
            first, second = split(piece)
            pieces.extend(((second, depth + 1), (first, depth + 1)))

    def local_pad(curve, local_curve):
        """Pad of the frame-local bounds of an exact curve, or None (world route)."""

        if local_curve is None:
            return None
        transform = getattr(curve, "transform", None)
        local_transform = getattr(local_curve, "transform", None)
        if isinstance(curve, CurveOnSurface):
            if not np.array_equal(np.asarray(local_transform, dtype=float), np.eye(4)) or not np.array_equal(
                np.asarray(transform, dtype=float), np.eye(4)
            ):
                return None
            data, coefficient = np.asarray(curve.support.controls, dtype=float), 1.0
        elif isinstance(curve, NurbsCurve):
            data, coefficient = np.asarray(curve.controls, dtype=float), 1.0
        elif isinstance(curve, LineRange):
            data, coefficient = np.asarray((curve.a, curve.b), dtype=float), 1.0
        elif isinstance(curve, EllipticArc):
            data, coefficient = np.asarray((curve.center, curve.u_vector, curve.v_vector), dtype=float), 3.0
        elif transform is not None and local_transform is not None:
            original = np.asarray(transform, dtype=float)
            composed = np.asarray(local_transform, dtype=float)
            if (
                original.shape != (4, 4)
                or composed.shape != (4, 4)
                or not np.array_equal(original[3], (0.0, 0.0, 0.0, 1.0))
                or not np.all(np.isfinite(composed))
            ):
                return None
            error = np.zeros((2, 4))
            for k in range(2):
                for i in range(4):
                    product = sum(frame_rows[k][j] * Fraction(float(original[j, i])) for j in range(3))
                    if i == 3:
                        product += frame_rows[k][3]
                    error[k, i] = _round_up(abs(Fraction(float(composed[k, i])) - product))
            try:
                world_lower, world_upper = curve.bounds(0.0, 1.0)
                world = float(np.max(np.abs(np.concatenate((world_lower, world_upper)))))
                if np.any(error[:, :3]):
                    reference = getattr(curve, "_reference_copy", None)
                    if reference is None:
                        return None
                    ref_lower, ref_upper = reference().bounds(0.0, 1.0)
                    scale = float(np.max(np.abs(np.concatenate((ref_lower, ref_upper)))))
                else:
                    scale = 0.0
            except (GeometryError, ValueError, TypeError, AttributeError, np.linalg.LinAlgError):
                return None
            return error[:, :3].sum(axis=1) * scale + error[:, 3] + frame_dm * world + frame_dt
        else:
            return None
        scale = float(np.max(np.abs(data))) if data.size else 0.0
        return coefficient * (
            frame_dm * scale + frame_dt + _PAD_GAMMA * (frame_abs * scale + frame_abs_t)
        )

    for loop in (face.loop,) + face.holes:
        for oriented in loop:
            edge = model.edges[oriented.edge]
            curve = edge.curve
            if isinstance(curve, Straight):
                ends = (model.vertex_position(edge.start), model.vertex_position(edge.end))
                include_points(ends, exact_points=ends)
            elif isinstance(curve, Arc):
                frame = model.arc_frame(oriented.edge)
                center = np.asarray(frame.center, dtype=float)
                e1 = np.asarray(frame.e1, dtype=float)
                e2 = np.asarray(frame.e2, dtype=float)
                radius = float(frame.radius)
                sweep = float(frame.sweep)
                spread = abs_rows @ (np.abs(e1) + np.abs(e2))
                amplitude = np.hypot(rows @ e1, rows @ e2)
                # Angle error of each computed extremum: the phase from R~
                # rows (dot products of relative error g), arctan2 and the
                # sweep-membership test.
                with np.errstate(divide="ignore", invalid="ignore"):
                    phase_error = np.where(
                        amplitude > 1.0e3 * _PAD_GAMMA * spread,
                        4.0 * _PAD_GAMMA * spread / amplitude + 4.0 * _UNIT_ROUNDOFF,
                        np.pi,
                    )
                ends = (
                    model.vertex_position(edge.start),
                    model.vertex_position(edge.curve.via_vertex),
                    model.vertex_position(edge.end),
                )
                try:
                    construction = _arc_construction_bound(*ends, frame)
                except (ValueError, OverflowError, ZeroDivisionError, FloatingPointError):
                    construction = None
                if construction is None:
                    # Ill-conditioned arc (or no rigorous bound): never prove
                    # coverage; box the exact circle by its full disc.
                    try:
                        disc = _exact_arc_disc(ends, exact)
                    except (ValueError, OverflowError, ZeroDivisionError):
                        disc = None
                    if disc is None:
                        return None, False
                    include(*disc)
                    state["covers"] = False
                    continue
                deviation, sweep_error = construction
                # The exact arc's extremum may sit within the sweep error of
                # an end the frame excludes (flat there: quadratic term); the
                # frame and exact arcs differ by `deviation` at equal angles,
                # once for the curve and once for the exact end vertices.
                angle_error = phase_error + sweep_error + 8.0 * _UNIT_ROUNDOFF * (1.0 + abs(sweep))
                extremum = radius * (amplitude + _PAD_GAMMA * spread) * angle_error**2 / 2.0
                extremum = extremum + 2.0 * (abs_rows @ deviation) * (1.0 + _PAD_GAMMA)
                angles = [0.0, sweep]
                for row in rows:
                    phase = float(np.arctan2(float(row @ e2), float(row @ e1)))
                    for candidate in (phase, phase + np.pi):
                        if model._angle_on_arc_sweep(candidate, frame.sweep):  # noqa: SLF001
                            angles.append(candidate)
                world_pad = _PAD_GAMMA * (np.abs(center) + radius * (np.abs(e1) + np.abs(e2)))
                include_points(
                    [center + radius * (np.cos(angle) * e1 + np.sin(angle) * e2) for angle in angles]
                    + [ends[0], ends[2]],
                    world_pads=[world_pad] * len(angles) + [np.zeros(3), np.zeros(3)],
                    extra=extremum,
                )
                if frame_scale > _ARC_MAX_SCALE:
                    # Fail closed on frames above 1e5 m (owner rule, S0g round 5).
                    state["covers"] = False
            elif isinstance(curve, Spline):
                control = np.asarray(model._spline_points(edge), dtype=float)  # noqa: SLF001
                degree = len(control) - 1
                magnitude = np.max(np.abs(control), axis=0)

                def spline_hull(points, depth, degree=degree, magnitude=magnitude):
                    values = np.asarray([uv_of(point) for point in points], dtype=float)
                    pad = np.max([point_pad(point) for point in points], axis=0)
                    pad = pad + abs_rows @ (depth * degree * _UNIT_ROUNDOFF * 1.01 * magnitude)
                    return padded(values.min(axis=0), values.max(axis=0), pad)

                refine(
                    [(control, 0)],
                    spline_hull,
                    lambda points: (uv_of(points[0]), uv_of(points[-1])),
                    lambda points: model._split_bezier(points, 0.5),  # noqa: SLF001
                    lambda points, depth: depth == 0
                    and exact.exactly_inside(points, lower_limit, upper_limit),
                )
            elif isinstance(curve, EXACT_CURVES):
                # Bound the curve in the frame's own (u, v, n) coordinates when
                # it supports an affine transform, so the uv box keeps the
                # correlation of the coordinates (a world box mapped by |pinv|
                # does not); otherwise map its world box conservatively.
                try:
                    local_curve = curve.transformed(to_frame)
                except (GeometryError, ValueError, TypeError, AttributeError, np.linalg.LinAlgError):
                    local_curve = None
                try:
                    curve_pad = local_pad(curve, local_curve)
                except (GeometryError, ValueError, TypeError, AttributeError, ZeroDivisionError, OverflowError):
                    curve_pad = None
                if curve_pad is not None and not np.all(np.isfinite(curve_pad)):
                    curve_pad = None

                def exact_hull(interval, depth, curve=curve, local_curve=local_curve, curve_pad=curve_pad):
                    if curve_pad is not None:
                        try:
                            box_lower, box_upper = local_curve.bounds(*interval)
                        except (GeometryError, ValueError, np.linalg.LinAlgError):
                            pass
                        else:
                            return padded(
                                np.asarray(box_lower, dtype=float)[:2],
                                np.asarray(box_upper, dtype=float)[:2],
                                curve_pad,
                            )
                    box_lower, box_upper = curve.bounds(*interval)
                    box_lower = np.asarray(box_lower, dtype=float)
                    box_upper = np.asarray(box_upper, dtype=float)
                    middle = 0.5 * (box_lower + box_upper)
                    # The box lies in middle +- half (each difference rounded
                    # once); |R| <= |R~| (1 + u) and the dot product adds g.
                    half = np.maximum(box_upper - middle, middle - box_lower) * (1.0 + 4.0 * _UNIT_ROUNDOFF)
                    radius = (abs_rows @ half) * (1.0 + _PAD_GAMMA)
                    center = uv_of(middle)
                    return padded(center - radius, center + radius, point_pad(middle))

                def exact_points(interval, edge_id=oriented.edge):
                    return tuple(uv_of(point) for point in _edge_points(model, edge_id, interval))

                def exact_proof(interval, depth, curve=curve):
                    if depth != 0:
                        return False
                    if isinstance(curve, LineRange):
                        ends = (curve.exact_point(0), curve.exact_point(1))
                        return exact.exactly_inside(ends, lower_limit, upper_limit)
                    if isinstance(curve, NurbsCurve) and len(curve.controls[0]) == 3:
                        # Positive weights (validated): the curve lies in the
                        # convex hull of its control points.
                        return exact.exactly_inside(curve.controls, lower_limit, upper_limit)
                    return False

                refine(
                    [((0.0, 1.0), 0)],
                    exact_hull,
                    exact_points,
                    lambda interval: (
                        (interval[0], 0.5 * (interval[0] + interval[1])),
                        (0.5 * (interval[0] + interval[1]), interval[1]),
                    ),
                    exact_proof,
                )
            else:
                return None, False
    lower, upper = state["lower"], state["upper"]
    if not (np.all(np.isfinite(lower)) and np.all(np.isfinite(upper))):
        return None, False
    return np.vstack((lower, upper)), bool(state["covers"])


def _plane_chart(model, face_id: int) -> _PlaneChart:
    """Classify a face's support chart (see ``_PlaneChart``)."""

    face = model.faces[face_id]
    plane = face.surface
    if type(plane) is not Plane:
        return _BOUNDED_CHART
    from .nurbs_sweep_chart import has_sweep_chart
    if has_sweep_chart(face):
        return _BOUNDED_CHART
    # Covering is decided with a slack far below the length tolerance:
    # clipping inside it moves a point by at most 1e-3 * tolerance.length.
    slack = 1.0e-3 * model.tolerance.length / np.asarray(
        (np.linalg.norm(plane.u_vector), np.linalg.norm(plane.v_vector)), dtype=float
    )
    box, covers = _plane_face_uv_extent(model, face_id, plane, slack)
    if covers:
        return _BOUNDED_CHART
    return _PlaneChart(True, box)


def _support_projection(
    model,
    face_id: int,
    point: np.ndarray,
    seeds: Sequence[Sequence[float]] = (),
    chart: _PlaneChart | None = None,
):
    face = model.faces[face_id]
    surface = face.surface
    if surface is None:
        raise GeometryError(f"face {face_id} has no authoritative support")
    if chart is None:
        chart = _plane_chart(model, face_id)
    # An unbounded Plane chart is never clipped: the exact orthogonal
    # projection is the answer wherever the frame happens to lie.
    bound = (lambda uv: uv) if chart.unbounded else (lambda uv: np.clip(uv, 0.0, 1.0))
    candidates: list[np.ndarray] = []
    try:
        local = model.face_support_local_uv(face_id, point)
        candidates.append(bound(np.asarray(local, dtype=float)))
    except NoLocalInverseError:
        raise
    except (GeometryError, ValueError, np.linalg.LinAlgError):
        pass
    candidates.extend(bound(np.asarray(item, dtype=float)) for item in seeds)
    if not isinstance(surface, (Plane, Cylinder, Cone)):
        candidates.extend(
            np.asarray(item, dtype=float)
            for item in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0), (0.5, 0.5))
        )
    best = None
    for seed in candidates:
        uv = seed.copy()
        for _ in range(24):
            current, du, dv = _surface_point_derivatives(model, face_id, uv)
            jacobian = np.column_stack((du, dv))
            if not np.all(np.isfinite(jacobian)) or np.linalg.matrix_rank(jacobian) < 2:
                break
            delta, *_ = np.linalg.lstsq(jacobian, point - current, rcond=None)
            next_uv = bound(uv + delta)
            if float(np.linalg.norm(next_uv - uv)) <= model.tolerance.parameter:
                uv = next_uv
                break
            uv = next_uv
        projected, du, dv = _surface_point_derivatives(model, face_id, uv)
        residual = float(np.linalg.norm(projected - point))
        candidate = (residual, float(uv[0]), float(uv[1]), projected, du, dv)
        if best is None or candidate[:3] < best[:3]:
            best = candidate
    assert best is not None
    residual, u, v, projected, du, dv = best
    normal = np.cross(du, dv)
    length = float(np.linalg.norm(normal))
    if length <= 0.0 or not np.isfinite(length):
        raise GeometryError(f"face {face_id} has a degenerate support normal")
    return projected, np.asarray((u, v), dtype=float), residual, normal / length


def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
    inside = False
    previous = polygon[-1]
    for current in polygon:
        if (
            (float(current[1]) > float(point[1]))
            != (float(previous[1]) > float(point[1]))
        ):
            crossing = (
                (float(previous[0]) - float(current[0]))
                * (float(point[1]) - float(current[1]))
                / (float(previous[1]) - float(current[1]))
                + float(current[0])
            )
            if float(point[0]) < crossing:
                inside = not inside
        previous = current
    return inside


def _support_trim_loops(model, face_id: int) -> tuple[np.ndarray, ...]:
    face = model.faces[face_id]
    loops: list[np.ndarray] = []
    pending_loops = (face.loop,) + face.holes
    if (
        isinstance(face.surface, CoonsSurface)
        and not face.surface.has_boundaries
        and len(face.corners) == 4
    ):
        counts = tuple(
            2 if isinstance(model.edges[item.edge].curve, Straight) else 17
            for item in face.loop
        )
        loops.append(model._topology_coons_outer_loop_uv(face_id, counts))  # noqa: SLF001
        pending_loops = face.holes
    for loop in pending_loops:
        points: list[tuple[float, float]] = []
        for oriented in loop:
            count = 2 if isinstance(model.edges[oriented.edge].curve, Straight) else 17
            parameters = np.linspace(0.0, 1.0, count)
            if not oriented.forward:
                parameters = parameters[::-1]
            samples = _edge_points(model, oriented.edge, parameters)
            for sample in samples[:-1]:
                points.append(tuple(float(value) for value in model.face_support_local_uv(face_id, sample)))
        loops.append(np.asarray(points, dtype=float))
    return tuple(loops)


def _inside_face(model, face_id: int, uv: np.ndarray, loops: tuple[np.ndarray, ...] | None = None, point=None) -> bool:
    if point is not None and isinstance(loops, FlatTrim):
        return loops.holds(point)
    polygons = _support_trim_loops(model, face_id) if loops is None else loops
    if not polygons or not _point_in_polygon(uv, polygons[0]):
        return False
    return not any(_point_in_polygon(uv, hole) for hole in polygons[1:])


def _on_patch_side(model, face_id: int, uv, loops) -> bool:
    """Whether ``uv`` is on the upper or right side of a topology patch, which ray parity leaves out.

    Its outer loop is exactly the closed unit square (see _support_trim_loops). Keeps the usual hole exclusions.
    """

    target = model.faces[face_id]
    return (isinstance(target.surface, CoonsSurface) and not target.surface.has_boundaries
            and len(target.corners) == 4 and 0.0 <= uv[0] <= 1.0 and 0.0 <= uv[1] <= 1.0
            and (uv[0] == 1.0 or uv[1] == 1.0)
            and not any(_point_in_polygon(uv, hole) for hole in loops[1:]))


def _query_trim(model, face_id: int):
    """Certified membership binding for a Cylinder/Cone face (R4 E4), else None."""
    from .r4_query_trim import QueryTrim, applies

    return QueryTrim(model, face_id) if applies(model, face_id) else None


def _inside_material_face(model, face_id, uv, loops, query_trim, world_point, tolerance, *, project=False) -> bool:
    """Closed trim membership: certified from a world point on Cylinder/Cone faces.

    A point within ``tolerance`` of a trim boundary is in the closed material
    (owner decision 2026-12-09). With ``project`` the world point is a trace
    chord midpoint and the witness is its exact radial projection onto the
    support (QueryTrim.contains_trace), never a seeded projection, a float
    inversion or a uv average, so no chart copy changes the decision. A TrimMembershipRefusal
    propagates to the caller, which reports it.
    """
    if query_trim is None:
        return _inside_face(model, face_id, uv, loops, world_point)
    if project:
        return query_trim.contains_trace(world_point, tolerance)
    return query_trim.contains(world_point, tolerance)


def _query_trim_refused(first, second, tolerance, algorithm, error):
    return _result(
        first, second, IntersectionKind.UNCLASSIFIED,
        tolerance=tolerance,
        algorithm=algorithm,
        diagnostics=(f"r4_query_trim_refused:{error}",),
    )


def _curve_surface_samples(model, edge_id: int, face_id: int, count: int, chart: _PlaneChart | None = None):
    parameters = np.linspace(0.0, 1.0, count)
    points = _edge_points(model, edge_id, parameters)
    records = []
    seed = None
    if chart is None:
        chart = _plane_chart(model, face_id)
    for parameter, point in zip(parameters, points):
        seeds = () if seed is None else (seed,)
        projected, uv, residual, normal = _support_projection(model, face_id, point, seeds, chart)
        seed = uv
        signed = float((point - projected) @ normal)
        records.append((float(parameter), point, uv, residual, signed))
    return records


def _curve_exactly_on_support(
    model,
    edge_id: int,
    face_id: int,
    tolerance: float,
) -> bool:
    """Prove that a complete built-in curve lies on an analytic support.

    This is deliberately a one-way predicate: ``False`` means that the
    bounded subdivision path must still decide the relation.  It never uses
    sampled agreement as proof.  Besides avoiding unnecessary Newton solves,
    the exact cases make shared cylindrical/conical boundary qualification
    independent of sampling density.
    """

    edge = model.edges[edge_id]
    surface = model.faces[face_id].surface
    if surface is None:
        return False

    if isinstance(edge.curve, Straight):
        start = model.vertex_position(edge.start)
        end = model.vertex_position(edge.end)
        direction = end - start
        direction_length = float(np.linalg.norm(direction))
        if not np.isfinite(direction_length) or direction_length <= tolerance:
            return False
        if isinstance(surface, Plane):
            normal = surface.normal
            return max(
                abs(float((start - surface.origin) @ normal)),
                abs(float((end - surface.origin) @ normal)),
            ) <= tolerance
        if isinstance(surface, Cylinder):
            unit_direction = direction / direction_length
            if float(np.linalg.norm(np.cross(unit_direction, surface.axis))) > model.tolerance.angular:
                return False
            offset = start - surface.origin
            radial = offset - float(offset @ surface.axis) * surface.axis
            return abs(float(np.linalg.norm(radial)) - surface.radius) <= tolerance
        if isinstance(surface, Cone):
            offset = start - surface.origin
            axial = float(offset @ surface.axis)
            radial = offset - axial * surface.axis
            delta_axial = float(direction @ surface.axis)
            delta_radial = direction - delta_axial * surface.axis
            slope = (surface.radius_end - surface.radius_start) / surface.height
            radius = surface.radius_start + slope * axial
            radius_delta = slope * delta_axial
            coefficients = (
                float(radial @ radial) - radius * radius,
                2.0 * (float(radial @ delta_radial) - radius * radius_delta),
                float(delta_radial @ delta_radial) - radius_delta * radius_delta,
            )
            scale = max(
                surface.radius_start,
                surface.radius_end,
                float(np.linalg.norm(radial)),
                float(np.linalg.norm(radial + delta_radial)),
                tolerance,
            )
            implicit_tolerance = tolerance * (2.0 * scale + tolerance)
            if max(abs(value) for value in coefficients) > implicit_tolerance:
                return False
            radii = (radius, radius + radius_delta)
            return min(radii) >= -tolerance
        return False

    if isinstance(edge.curve, Spline):
        if not isinstance(surface, Plane):
            return False
        points = model._spline_points(edge)  # noqa: SLF001
        residuals = np.abs((points - surface.origin) @ surface.normal)
        return bool(np.all(np.isfinite(residuals)) and float(np.max(residuals)) <= tolerance)

    if isinstance(edge.curve, EllipticArc):
        if not isinstance(surface, (Plane, Cylinder)):
            return False
        curve = edge.curve
        offset = np.asarray(curve.center)-surface.origin
        u, v = np.asarray(curve.u_vector), np.asarray(curve.v_vector)
        if isinstance(surface, Plane):
            return (abs(float(offset @ surface.normal))+abs(float(u @ surface.normal))
                    + abs(float(v @ surface.normal))) <= tolerance
        if isinstance(surface, Cylinder):
            project = np.eye(3)-np.outer(surface.axis, surface.axis)
            q0, qc, qs = project @ offset, project @ u, project @ v
            coefficients = (
                float(q0 @ q0+.5*(qc @ qc+qs @ qs)-surface.radius**2),
                float(2*q0 @ qc), float(2*q0 @ qs),
                float(.5*(qc @ qc-qs @ qs)), float(qc @ qs))
            return sum(abs(value) for value in coefficients) <= tolerance*(2*surface.radius+tolerance)
        return False
    if isinstance(edge.curve, CylinderIntersectionCurve):
        if not isinstance(surface, Cylinder) or not np.array_equal(edge.curve.transform, np.eye(4)):
            return False
        for support in (edge.curve.first, edge.curve.second):
            axis = np.asarray(support.axis)
            offset = np.asarray(support.origin)-surface.origin
            if (np.linalg.norm(np.cross(axis, surface.axis)) <= model.tolerance.angular
                    and np.linalg.norm(offset-float(offset @ surface.axis)*surface.axis) <= tolerance
                    and abs(support.radius-surface.radius) <= tolerance):
                return True
        return False
    if not isinstance(edge.curve, Arc):
        return False
    frame = model.arc_frame(edge_id)
    if isinstance(surface, Plane):
        defining = np.vstack(
            (
                model.vertex_position(edge.start),
                model.vertex_position(edge.curve.via_vertex),
                model.vertex_position(edge.end),
            )
        )
        residuals = np.abs((defining - surface.origin) @ surface.normal)
        return bool(np.all(np.isfinite(residuals)) and float(np.max(residuals)) <= tolerance)
    if not isinstance(surface, (Cylinder, Cone)):
        return False
    if abs(float(frame.normal @ surface.axis)) < 1.0 - model.tolerance.angular:
        return False
    center_offset = frame.center - surface.origin
    axial = float(center_offset @ surface.axis)
    center_radial = center_offset - axial * surface.axis
    if float(np.linalg.norm(center_radial)) > tolerance:
        return False
    expected_radius = (
        surface.radius
        if isinstance(surface, Cylinder)
        else surface.radius_start
        + (surface.radius_end - surface.radius_start) * axial / surface.height
    )
    return expected_radius >= -tolerance and abs(frame.radius - expected_radius) <= tolerance


def _refine_curve_surface_root(
    model,
    edge_id: int,
    face_id: int,
    lower: float,
    upper: float,
    policy,
    chart: _PlaneChart | None = None,
):
    if chart is None:
        chart = _plane_chart(model, face_id)
    left_point = _edge_points(model, edge_id, (lower,))[0]
    _projected, left_uv, _residual, normal = _support_projection(model, face_id, left_point, (), chart)
    left_value = float((left_point - _projected) @ normal)
    best = None
    for _ in range(max(24, policy.max_newton_iterations * 2)):
        middle = 0.5 * (lower + upper)
        point = _edge_points(model, edge_id, (middle,))[0]
        projected, uv, residual, normal = _support_projection(model, face_id, point, (left_uv,), chart)
        value = float((point - projected) @ normal)
        candidate = (residual, middle, point, uv)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
        if residual <= model.tolerance.length and upper - lower <= model.tolerance.parameter:
            break
        if left_value == 0.0 or left_value * value <= 0.0:
            upper = middle
        else:
            lower = middle
            left_value = value
            left_uv = uv
    assert best is not None
    return best[1], best[2], best[3], best[0]


def _certified_edge_endpoint(model, edge, parameter, witness, world_error):
    if world_error == 0 and parameter.lo == parameter.hi and parameter.lo in (0,1):
        record = model.edges[edge.id]
        vertex = record.end if parameter.lo else record.start
        if tuple(model.vertex_position(vertex)) == witness:
            return int(parameter.lo)
    return None


def _r4_certified_curve_face(model, edge, face, tolerance, extent, policy, exact_endpoints=None, notes=None):
    """A finite curve/face query on source-bound cylinder and cone trims.

    ``notes`` gets ``"on_surface"`` for a curve in the surface, else ``"kinds"``, the kind of each component.
    """
    from .r4_trim_membership import certificate_for, classify_point, trim_membership_enabled

    target = model.faces[face.id]
    surface = target.surface
    source = model.edges[edge.id]
    curve_type = type(source.curve)
    experimental = trim_membership_enabled()
    if (type(surface) not in (Cylinder, Cone)
            or (not experimental and (type(surface) is not Cylinder or curve_type is not Spline))):
        return None

    from ._r4_curve_face import (
        ARC_CYLINDER_TRIM_ALGORITHM, BEZIER_CYLINDER_TRIM_ALGORITHM, CONIC_CYLINDER_TRIM_ALGORITHM,
        ELLIPTIC_CYLINDER_TRIM_ALGORITHM, GRAPH_CYLINDER_TRIM_ALGORITHM,
        LINE_CYLINDER_TRIM_ALGORITHM, NURBS_CYLINDER_TRIM_ALGORITHM,
        CoincidentCurveSupport,
        CurveFaceRootRefusal, bezier_endpoint_window,
        curve_endpoint_window, ruled_arc_roots, ruled_bezier_roots, ruled_conic_roots,
        ruled_line_roots, root_endpoint, root_witness,
    )
    from .rational_conic_span import RationalConicSpan
    from .quadric_curves import QuadricIntersectionCurve

    algorithm = {
        Spline: BEZIER_CYLINDER_TRIM_ALGORITHM, RationalConicSpan: CONIC_CYLINDER_TRIM_ALGORITHM,
        Arc: ARC_CYLINDER_TRIM_ALGORITHM, NurbsCurve: NURBS_CYLINDER_TRIM_ALGORITHM,
        EllipticArc: ELLIPTIC_CYLINDER_TRIM_ALGORITHM,
        QuadricIntersectionCurve: GRAPH_CYLINDER_TRIM_ALGORITHM,
    }.get(curve_type, LINE_CYLINDER_TRIM_ALGORITHM)
    if type(surface) is Cone:
        algorithm = algorithm.replace('_cylinder_trim', '_cone_trim')
    boxes = 0

    def spend(count=1):
        nonlocal boxes
        boxes += count
        if boxes > policy.max_boxes_per_pair:
            raise CurveFaceRootRefusal("curve/face root budget is exhausted")
        return False

    try:
        if not experimental and target.parameterization is not None and target.parameterization is not surface:
            from .r4_angular_patch import same_native_cylinder_chart

            if not same_native_cylinder_chart(surface, target.parameterization):
                raise CurveFaceRootRefusal("separate face parameterization has no certified trim binding")
        if curve_type is QuadricIntersectionCurve:
            from .r4_cone_interior import saved_graph_interval
            saved = saved_graph_interval(model,source,face.id,tolerance,spend)
            if saved is None:
                raise CurveFaceRootRefusal(f"no finite root certificate for this curve/{type(surface).__name__.lower()} source")
            trim,intervals = saved
            return _r4_coincident_curve_face(model,source,edge,face,trim,tolerance,policy,algorithm,spend,
                                              lambda:boxes,intervals=intervals,exact_endpoints=exact_endpoints)
        trim = certificate_for(model, face.id, material_holes=True)
        if trim is None:
            raise CurveFaceRootRefusal(f"face {face.id} has no authored {type(surface).__name__.lower()} trim certificate")
        intervals = ()
        if curve_type is Spline:
            controls = model._spline_points(source)
            roots = ruled_bezier_roots(controls, surface, spend)
            endpoint_tolerance = bezier_endpoint_window(controls, model.tolerance, extent) if roots else None
        elif curve_type is RationalConicSpan:
            roots = ruled_conic_roots(source.curve, surface, spend)
            endpoint_tolerance = (bezier_endpoint_window(source.curve._bezier_controls(0, 1), model.tolerance, extent)
                                  if roots else None)
        elif curve_type is Arc:
            points = tuple(model.vertex_position(vertex) for vertex in (source.start, source.curve.via_vertex, source.end))
            roots, length = ruled_arc_roots(_exact_circumcircle(points), points[-1], surface, spend)
            endpoint_tolerance = curve_endpoint_window(length, model.tolerance, extent) if roots else None
        elif curve_type is Straight:
            roots = ruled_line_roots(model.vertex_position(source.start),
                                        model.vertex_position(source.end), surface)
            boxes = len(roots)
            endpoint_tolerance = model.tolerance.effective_parameter(model.edge_length(edge.id), extent)
        elif curve_type is LineRange:
            endpoints = (source.curve.exact_point(0),source.curve.exact_point(1))
            roots = ruled_line_roots(*endpoints,surface)
            boxes = len(roots)
            endpoint_tolerance = bezier_endpoint_window(endpoints,model.tolerance,extent) if roots else None
        elif curve_type is NurbsCurve:
            from .r4_nurbs_curve import nurbs_curve_contacts
            roots, intervals, endpoint_tolerance = nurbs_curve_contacts(
                source.curve,trim,tolerance,model.tolerance,extent,spend,
            )
        elif curve_type is EllipticArc:
            from .r4_elliptic_curve import elliptic_curve_contacts
            roots, intervals, endpoint_tolerance = elliptic_curve_contacts(
                source.curve,trim,tolerance,model.tolerance,extent,spend,
            )
        else:
            raise CurveFaceRootRefusal(f"no finite root certificate for this curve/{type(surface).__name__.lower()} source")
        if boxes > policy.max_boxes_per_pair or len(roots)+len(intervals) > policy.max_components:
            raise CurveFaceRootRefusal("curve/face root budget is exhausted")
        kinds, components, finite_endpoints = [], [], []
        for root in roots:
            decision = classify_point(trim, root.point, tolerance)
            if decision.state == "Exterior":
                continue
            if decision.state not in ("Interior", "Boundary"):
                raise CurveFaceRootRefusal("trim membership did not certify the curve root")
            endpoint = root_endpoint(root.parameter, endpoint_tolerance)
            parameter, world, output_error = root_witness(root, tolerance)
            from .r4_cylinder_projection import chart_witness
            uv = chart_witness(trim, world)
            if not all(np.isfinite(value) for value in uv):
                raise CurveFaceRootRefusal("output root chart is not finite")
            if endpoint or decision.state == "Boundary":
                kind = IntersectionKind.TOUCH_POINT
            else:
                kind = IntersectionKind.TANGENT if root.tangent else IntersectionKind.CROSS
            kinds.append(kind)
            components.append(IntersectionComponent(
                (world,), IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter=(parameter,), second_parameter=uv,
                first_parameter_path=((parameter,),), second_parameter_path=(uv,),
                max_residual=output_error,
                certificate=_certificate(algorithm, tolerance, residual=output_error,
                                         enclosure=output_error, boxes=1),
                first_subparent=edge, second_subparent=face,
            ))
            if exact_endpoints is not None:
                finite_endpoints.append((_certified_edge_endpoint(model,edge,root.parameter,world,output_error),))
    except CoincidentCurveSupport:
        if notes is not None:
            notes["on_surface"] = True
        return _r4_coincident_curve_face(model,source,edge,face,trim,tolerance,policy,algorithm,spend,
                                        lambda: boxes,exact_endpoints=exact_endpoints)
    except (GeometryError, ValueError, OverflowError) as error:
        return _result(edge, face, IntersectionKind.UNCLASSIFIED, tolerance=tolerance,
                       algorithm=algorithm, diagnostics=(f"r4_curve_face_refused:{error}",))
    order = (IntersectionKind.CROSS, IntersectionKind.TANGENT, IntersectionKind.TOUCH_POINT)
    kind = next((value for value in order if value in kinds), IntersectionKind.DISJOINT)
    if intervals:
        return _r4_coincident_curve_face(model,source,edge,face,trim,tolerance,policy,algorithm,spend,lambda: boxes,
                                         intervals=intervals,finite_components=components,finite_kind=kind,
                                         exact_endpoints=exact_endpoints,finite_endpoints=finite_endpoints)
    if exact_endpoints is not None:
        exact_endpoints.extend(finite_endpoints)
    if notes is not None:
        notes["kinds"] = tuple(kinds)
    return _result(edge, face, kind, components, tolerance=tolerance, algorithm=algorithm,
                   dimension=IntersectionDimension.POINT if components else IntersectionDimension.NONE,
                   boxes=boxes)


def _r4_coincident_curve_face(model, source, edge, face, trim, tolerance, policy, algorithm, spend, examined,
                              *, intervals=None, finite_components=(), finite_kind=IntersectionKind.DISJOINT,
                              exact_endpoints=None, finite_endpoints=()):
    from ._r4_curve_face import root_witness
    from .r4_coincident_curve import clip_coincident_curve
    from .r4_cylinder_projection import chart_witness
    from .r4_support_events import _distinct_output_stations

    try:
        if intervals is None:
            intervals = clip_coincident_curve(model,source,trim,tolerance,spend)
        if len(intervals)+len(finite_components)>policy.max_components:
            raise GeometryError("coincident curve/face component budget is exhausted")
        _distinct_output_stations((root.parameter.lo,root.parameter.hi) for interval in intervals for root in interval)
        components = list(finite_components)
        component_endpoints = list(finite_endpoints)
        curves = 0
        for interval in intervals:
            spend()
            stations = tuple(root_witness(root,tolerance) for root in interval)
            residual = max(row[2] for row in stations)
            witnesses = tuple(row[1] for row in stations)
            uv = tuple(chart_witness(trim, point) for point in witnesses)
            if len(stations)==2:
                curves += 1
                # The range belongs to the original source curve. The
                # endpoint witnesses do not certify a straight chord.
                parameters = dict(first_parameter_range=ParameterRange(stations[0][0],stations[1][0]),
                                  second_parameter_path=uv)
            else:
                parameters = dict(first_parameter=(stations[0][0],),second_parameter=uv[0])
            components.append(IntersectionComponent(
                witnesses,IntersectionQuality.VERIFIED_APPROXIMATE,first_subparent=edge,second_subparent=face,
                max_residual=residual,certificate=_certificate(algorithm,tolerance,residual=residual,
                                                               enclosure=residual,boxes=1),**parameters,
            ))
            if exact_endpoints is not None:
                component_endpoints.append(tuple(_certified_edge_endpoint(model,edge,root.parameter,station[1],station[2])
                                                 for root,station in zip(interval,stations,strict=True)))
        if finite_components:
            def parameter(index):
                item = components[index]
                return item.first_parameter_range.start if item.first_parameter_range is not None else item.first_parameter[0]

            order = sorted(range(len(components)),key=parameter)
            components = [components[index] for index in order]
            if exact_endpoints is not None:
                component_endpoints = [component_endpoints[index] for index in order]
    except (GeometryError,ValueError,OverflowError) as error:
        return _result(edge,face,IntersectionKind.UNCLASSIFIED,tolerance=tolerance,
                       algorithm=algorithm,diagnostics=(f"r4_curve_face_refused:{error}",),boxes=examined())
    if exact_endpoints is not None:
        exact_endpoints.extend(component_endpoints)
    if curves:
        full = (len(components)==1 and intervals[0][0].parameter.hi==0 and intervals[0][1].parameter.lo==1)
        kind = IntersectionKind.CONTAINED if full else IntersectionKind.OVERLAP_CURVE
        dimension = IntersectionDimension.CURVE
    elif components:
        kind = finite_kind if finite_components else IntersectionKind.TOUCH_POINT
        dimension = IntersectionDimension.POINT
    else:
        kind,dimension = IntersectionKind.DISJOINT,IntersectionDimension.NONE
    return _result(edge,face,kind,components,tolerance=tolerance,algorithm=algorithm,dimension=dimension,
                   boxes=examined())


def edge_clear_of_face(geometry: GeometryModel, edge_id: int, face_id: int) -> bool:
    """Whether an edge and a face are certainly apart, so that they cannot meet.

    Used by the member query and by batch pairing: the DISJOINT test of ``qualified_curve_face``, but only where
    the two boxes are known to hold their geometry. Anything else is never clear:

    - faces: exactly a Plane, Cylinder, Cone, RuledSurface, CoonsSurface, ExtrudedSurface or NurbsSurface.
      A Coons face without
      stored boundaries builds its box from the vertices, so it allows for how far its curves' ends miss them,
      and is never clear with a curved edge in a side of several (evaluated past that edge's end);
    - edges: exactly a straight, arc, spline or one of ``EXACT_CURVES``. An arc allows for how far its
      computed circle can sit from the authored one, and none if that has no bound; an elliptic arc far round
      its angle loses its extrema.
    """
    from .line_ranges import LineRange
    from .nurbs import NurbsSurface
    from .nurbs_intersection_faces import is_curve_trimmed_face

    face = geometry.faces[face_id]
    if is_curve_trimmed_face(geometry, face):
        return False
    support = face.support_surface
    if type(support) not in (Plane, Cylinder, Cone, RuledSurface, CoonsSurface, ExtrudedSurface, NurbsSurface):
        return False
    boundary = [use.edge for loop in (face.loop, *face.holes) for use in loop]
    from_vertices = type(support) is CoonsSurface and not support.has_boundaries
    try:
        if from_vertices and any(len(side) > 1 and any(type(geometry.edges[use.edge].curve) not in (Straight, LineRange)
                                                       for use in side) for side in face.sides()):
            return False
        slack = misfit = 0.0
        if from_vertices:
            for item in boundary:
                edge = geometry.edges[item]
                for point, vertex in zip(geometry.evaluate_edge_many(item, [0.0, 1.0]), (edge.start, edge.end)):
                    misfit = max(misfit, float(np.linalg.norm(point - geometry.vertex_position(vertex))))
        for item in (edge_id, *boundary):
            edge = geometry.edges[item]
            if type(edge.curve) not in (Straight, Arc, Spline, *EXACT_CURVES):
                return False
            if type(edge.curve) is EllipticArc:
                if abs(edge.curve.start_angle) + abs(edge.curve.sweep_angle) > 64.0 * np.pi:
                    return False
            if type(edge.curve) is Arc:
                frame = geometry.arc_frame(item)
                error = _arc_construction_bound(*(geometry.vertex_position(vertex) for vertex in
                                                  (edge.start, edge.curve.via_vertex, edge.end)), frame)
                if error is None:
                    return False
                deviation, sweep_error = error
                slack = max(slack, float(np.linalg.norm(deviation)) + sweep_error * float(frame.radius))
        edge_box = _curve_bounds(geometry, edge_id, 0.0, 1.0)
        raw = geometry.conservative_face_bounds(face_id)
        if raw is None:
            return False
        face_box = _Bounds(np.asarray(raw[:3]), np.asarray(raw[3:]))
        corners = np.vstack((edge_box.lower, edge_box.upper, face_box.lower, face_box.upper))
        extent = feature_extent(corners)
        magnitude = float(np.max(np.abs(corners)))
        if isinstance(support, (Cylinder, Cone)):
            radius = max(getattr(support, name, 0.0) for name in ("radius", "radius_start", "radius_end"))
            magnitude = max(magnitude, float(radius) + float(np.linalg.norm(support.origin)))
        limit = (max(geometry.tolerance.effective_length(extent),
                     geometry.tolerance.effective_surface_residual(extent))
                 + slack + 2.0 * misfit + 64.0 * float(np.finfo(float).eps) * magnitude)
        return bool(edge_box.distance(face_box) > limit)
    except (AttributeError, ArithmeticError, GeometryError, ValueError):
        return False


def qualified_curve_face(
    model,
    edge: EntityHandle,
    face: EntityHandle,
    qualification: IntersectionQualificationPolicy | None = None,
    *,
    exact_endpoints=None,
) -> IntersectionResult:
    """Return complete bounded curve/material point or contained intervals."""

    from .intersections import _on_covers, _undecided_operands
    undecided = _undecided_operands(model, edge, face)
    if undecided is None:
        undecided = _on_covers(model, edge, face, lambda made: qualified_curve_face(
            made, edge, face, qualification, exact_endpoints=exact_endpoints))
    if undecided is not None:
        return undecided
    policy = qualification or DEFAULT_INTERSECTION_QUALIFICATION_POLICY
    edge_bounds = _curve_bounds(model, edge.id, 0.0, 1.0)
    face_bounds_raw = model.conservative_face_bounds(face.id)
    if face_bounds_raw is None:
        return _result(
            edge, face, IntersectionKind.UNCLASSIFIED,
            tolerance=model.tolerance.length,
            algorithm="curve_surface_subdivision",
            diagnostics=("face_has_no_conservative_bounds",),
        )
    face_bounds = _Bounds(np.asarray(face_bounds_raw[:3]), np.asarray(face_bounds_raw[3:]))
    extent = feature_extent(np.vstack((edge_bounds.lower, edge_bounds.upper, face_bounds.lower, face_bounds.upper)))
    tolerance = model.tolerance.effective_surface_residual(extent)
    from .r4_trim_membership import trim_membership_enabled

    separation = edge_bounds.distance(face_bounds)
    if trim_membership_enabled() or not separation > tolerance:
        notes: dict = {}
        certified_trim = _r4_certified_curve_face(model, edge, face, tolerance, extent, policy, exact_endpoints, notes)
        if certified_trim is not None and not trim_membership_enabled() and "on_surface" not in notes:
            # A spline against a cylinder: its exact roots know neither the tolerance nor a curve that ends there.
            certified_trim = _spline_cylinder_result(model, edge, face, certified_trim, notes.get("kinds", ()),
                                                     tolerance, extent)
        if certified_trim is not None:
            return certified_trim
    if separation > tolerance:
        return _result(
            edge, face, IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="curve_surface_bounds",
            diagnostics=("curve_outside_face_bounds",),
            separation=separation,
        )
    curve = model.edges[edge.id].curve
    from .nurbs import CurveOnSurface, NurbsCurve
    from .support_curves import PlaneNurbsCurve
    if isinstance(curve, (NurbsCurve, CurveOnSurface, PlaneNurbsCurve)):
        # The sampled root search below is not complete for arbitrary knot
        # vectors (a spike between samples is missed); NURBS curve x face
        # qualification arrives with the certified plane x NURBS route (A4).
        return _result(
            edge, face, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="curve_surface_subdivision",
            diagnostics=("nurbs_curve_face_not_certified",),
        )
    count = 65 if isinstance(curve, Straight) else 257
    count = min(count, policy.max_trace_segments + 1)
    exact_on_support = _curve_exactly_on_support(
        model, edge.id, face.id, tolerance
    )
    # Against a cylinder or cone the contacts of these curves are known exactly, so "clear" needs no samples.
    exact, exact_refusal = None, None
    if not exact_on_support:
        try:
            exact = quadric_contacts(model, edge.id, face.id, tolerance)
        except CurveQuadricRefusal as error:
            exact_refusal = error
        if exact is not None and not exact.contacts:
            return _result(
                edge, face, IntersectionKind.DISJOINT,
                tolerance=tolerance,
                algorithm="curve_quadric_roots",
                diagnostics=("certified_curve_face_disjoint",),
                separation=exact.separation,
            )
    try:
        chart = _plane_chart(model, face.id)
        trim_loops = flat_trim(model, edge.id, face.id, _support_trim_loops(model, face.id), tolerance)
        query_trim = _query_trim(model, face.id)
        samples = (
            []
            if exact_on_support
            else _curve_surface_samples(model, edge.id, face.id, count, chart)
        )
    except (GeometryError, ValueError, np.linalg.LinAlgError) as error:
        return _result(
            edge, face, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="curve_surface_subdivision",
            diagnostics=(f"curve_surface_projection_failed:{error}",
                         *((CURVE_FACE_WITHOUT_INVERSE,) if isinstance(error, NoLocalInverseError) else ())),
        )
    parameter_tolerance = model.tolerance.effective_parameter(model.edge_length(edge.id), extent)

    # A curve lying on the support is clipped exactly at qualified trim-edge
    # intersections, so holes and disconnected intervals do not collapse to a
    # sampled min/max range.
    if exact_on_support or (
        samples and max(item[3] for item in samples) <= tolerance
    ):
        breakpoints = [0.0, 1.0]
        # Trim-edge events are resolved to each relation's own tolerance; on a
        # Cylinder/Cone face the interval membership below uses the smallest of
        # them as its band, so a sub-interval without an event stays outside
        # that band of every trim edge unless it follows one (R4 E4).
        event_bands: list[float] = []
        followed: list[tuple[float, float]] = []
        deviations: list = []
        # The edges' stored-arc rounding margins, kept for this query only (no module-level cache).
        margins: dict = {}
        if query_trim is not None:
            # Owner decision 2026-12-09 (trim-event tolerance): the band is the
            # trim events' tolerance, narrowed by exact bounds of how far the
            # query curve and the authored trim edges lie off the stored
            # support patch, so every approach of the curve to the projected
            # trim within the band is a trim event (Arc/Straight on a Cylinder;
            # else refused). The scope check runs before any trim relation, so
            # a relation's own failure cannot mask it (Codex r6).
            from .r4_query_trim import event_box_margin, support_deviation_bound

            support = model.faces[face.id].surface
            trim_edges = tuple(
                oriented.edge for loop in (model.faces[face.id].loop,) + model.faces[face.id].holes for oriented in loop
            )
            deviations = [support_deviation_bound(model, item, support, margins) for item in (edge.id, *trim_edges)]
            if any(item is None for item in deviations):
                return _query_trim_refused(edge, face, tolerance, "curve_on_surface_trim", TrimMembershipRefusal(
                    face.id, "curve_on_support_band", "no exact support deviation bound for the curve or a trim edge"))
        for loop in (model.faces[face.id].loop,) + model.faces[face.id].holes:
            for oriented in loop:
                boundary = model.handle("edge", oriented.edge)
                if boundary == edge:
                    breakpoints.extend((0.0, 1.0))
                    followed.append((0.0, 1.0))
                    continue
                # The arc boxes are built from rounded samples: prune with
                # the stored-arc rounding margins (owner decision 39).
                relation = qualified_curve_curve(
                    model, edge, boundary, policy,
                    box_margin=0.0 if query_trim is None else event_box_margin(model, edge.id, oriented.edge, margins),
                )
                event_bands.append(
                    float(relation.tolerance_used) if relation.tolerance_used is not None else tolerance
                )
                if not relation.classified:
                    return _result(
                        edge, face, IntersectionKind.UNCLASSIFIED,
                        tolerance=tolerance,
                        algorithm="curve_surface_trim",
                        diagnostics=("trim_curve_intersection_not_classified", *relation.diagnostics),
                    )
                for component in relation.components:
                    if component.first_parameter is not None:
                        breakpoints.append(component.first_parameter[0])
                    if component.first_parameter_range is not None:
                        breakpoints.extend((component.first_parameter_range.start, component.first_parameter_range.end))
                        followed.append(tuple(sorted((float(component.first_parameter_range.start),
                                                      float(component.first_parameter_range.end)))))
        band = tolerance
        if query_trim is not None:
            exact_band = Fraction(min(event_bands, default=tolerance)) - deviations[0] - max(deviations[1:], default=0)
            if exact_band < 0:
                return _query_trim_refused(edge, face, tolerance, "curve_on_surface_trim", TrimMembershipRefusal(
                    face.id, "curve_on_support_band", "curve or trim lies off the support beyond the trim-event band"))
            band = exact_band
        ordered = sorted(set(float(np.clip(item, 0.0, 1.0)) for item in breakpoints))
        intervals: list[IntersectionComponent] = []
        for lower, upper in zip(ordered, ordered[1:]):
            if upper - lower <= parameter_tolerance:
                continue
            middle = 0.5 * (lower + upper)
            middle_point = _edge_points(model, edge.id, (middle,))[0]
            if exact_on_support:
                support = model.faces[face.id].surface
                assert isinstance(support, (Plane, Cylinder, Cone))
                middle_uv = np.asarray(support.local_uv(middle_point), dtype=float)
                # Owner decision 58: an exact-on-support interval witness reports
                # max_residual 0.0. On this path max_residual excludes witness rounding
                # (up to 1.22e-13 measured; same as main).
                residual = 0.0
            else:
                _projected, middle_uv, residual, _normal = _support_projection(
                    model, face.id, middle_point, (), chart
                )
            try:
                if query_trim is None:
                    inside = _inside_face(model, face.id, middle_uv, trim_loops, middle_point)
                else:
                    state, decided = query_trim.verdict(middle_point, band)
                    inside = state != "Exterior"
                    if inside and not (state == "Interior" and decided) and not any(
                        start - parameter_tolerance <= lower and upper <= end + parameter_tolerance
                        for start, end in followed
                    ):
                        raise TrimMembershipRefusal(
                            face.id, "curve_on_support_band",
                            "interval meets a trim edge's band without a trim-edge event",
                        )
            except TrimMembershipRefusal as error:
                return _query_trim_refused(edge, face, tolerance, "curve_on_surface_trim", error)
            if not inside:
                continue
            parameters = (lower, upper)
            points = _edge_points(model, edge.id, parameters)
            if exact_on_support:
                uvs = tuple(
                    np.asarray(support.local_uv(point), dtype=float)
                    for point in points
                )
                # Witness rounding is excluded here too (owner decision 58, above).
                endpoint_residuals = (0.0, 0.0)
            else:
                projected_endpoints = tuple(
                    _support_projection(model, face.id, point, (), chart) for point in points
                )
                uvs = tuple(item[1] for item in projected_endpoints)
                endpoint_residuals = tuple(float(item[2]) for item in projected_endpoints)
            certificate = _certificate(
                "curve_on_surface_trim",
                tolerance,
                residual=max(residual, *endpoint_residuals),
                boxes=1 if exact_on_support else count,
            )
            intervals.append(
                IntersectionComponent(
                    tuple(tuple(float(value) for value in point) for point in points),
                    IntersectionQuality.VERIFIED_APPROXIMATE,
                    first_parameter_range=ParameterRange(lower, upper),
                    first_parameter_path=((lower,), (upper,)),
                    second_parameter_path=tuple(tuple(float(value) for value in uv) for uv in uvs),
                    boundary_paths=(tuple(tuple(float(value) for value in point) for point in points),),
                    max_residual=certificate.max_residual,
                    certificate=certificate,
                    first_subparent=edge,
                    second_subparent=face,
                )
            )
        if intervals:
            full = (
                intervals[0].first_parameter_range is not None
                and intervals[-1].first_parameter_range is not None
                and intervals[0].first_parameter_range.lower <= parameter_tolerance
                and intervals[-1].first_parameter_range.upper >= 1.0 - parameter_tolerance
                and all(
                    previous.first_parameter_range is not None
                    and current.first_parameter_range is not None
                    and current.first_parameter_range.lower - previous.first_parameter_range.upper <= parameter_tolerance
                    for previous, current in zip(intervals, intervals[1:])
                )
            )
            return _result(
                edge,
                face,
                IntersectionKind.CONTAINED if full else IntersectionKind.OVERLAP_CURVE,
                intervals,
                tolerance=tolerance,
                algorithm="curve_on_surface_trim",
                diagnostics=("certified_material_intervals",),
                dimension=IntersectionDimension.CURVE,
                boxes=1 if exact_on_support else count,
            )
        return _result(
            edge,
            face,
            IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="curve_on_surface_trim",
            diagnostics=("curve_outside_face_material",),
            boxes=1 if exact_on_support else count,
        )

    # Next to an intersection curve, known to the exact rule by boxes alone, a sampled contact is better than none.
    sampled_only = isinstance(exact_refusal, CurveQuadricBoxRefusal)
    refused = None if exact_refusal is None else _result(
        edge, face, IntersectionKind.UNCLASSIFIED,
        tolerance=tolerance,
        algorithm="curve_quadric_roots",
        diagnostics=(CURVE_QUADRIC_CONTACT_REFUSED, str(exact_refusal)),
        boxes=count,
    )
    if refused is not None and not sampled_only:
        return refused
    candidates: list[tuple[float, np.ndarray, np.ndarray, float]] = []
    for previous, current in zip(samples, samples[1:]):
        sign_change = previous[4] == 0.0 or current[4] == 0.0 or previous[4] * current[4] < 0.0
        near = min(previous[3], current[3]) <= tolerance
        if not sign_change and not near:
            continue
        refined = _refine_curve_surface_root(
            model, edge.id, face.id, previous[0], current[0], policy, chart
        )
        candidates.append(refined)
        # Midpoint refinement can discard an exact endpoint contact. Include
        # one-sided minima, comparing against the refined point too so a
        # shallow crossing near an endpoint does not gain a second witness.
        if previous[0] == 0.0 and previous[3] <= min(tolerance, current[3], refined[3]):
            candidates.append(previous[:4])
        if current[0] == 1.0 and current[3] <= min(tolerance, previous[3], refined[3]):
            candidates.append(current[:4])
    for before, current, after in zip(samples, samples[1:], samples[2:]):
        if current[3] <= tolerance and current[3] <= before[3] and current[3] <= after[3]:
            candidates.append((current[0], current[1], current[2], current[3]))
    candidates.sort(key=lambda item: item[0])
    if exact is not None:
        return _quadric_result(model, edge, face, exact, candidates, trim_loops, query_trim, chart,
                               tolerance, parameter_tolerance, count)
    # Samples can step over a touch or a shallow pair of crossings. Against a
    # flat face the contacts of these curves are proved instead.
    try:
        settled = settle(model, edge.id, face.id, candidates, trim_loops, chart, tolerance, parameter_tolerance)
    except CurveTouchRefusal as error:
        return _result(
            edge, face, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="curve_surface_subdivision",
            diagnostics=(CURVE_PLANE_CONTACT_REFUSED, str(error)),
            boxes=count,
        )
    if settled is None and isinstance(trim_loops, FlatTrim):
        # A curve of another kind, a `LineRange` or NURBS edge for one, has no search at the sides: its samples decide.
        trim_loops.within = tolerance
    touches, placed = (frozenset(), frozenset()) if settled is None else (settled.touches, settled.placed)
    if settled is not None:
        candidates = settled.candidates
    unique = []
    for candidate in candidates:
        if candidate[3] > tolerance:
            continue
        try:
            inside = candidate[0] in placed or _inside_material_face(
                model, face.id, candidate[2], trim_loops, query_trim, candidate[1], tolerance
            )
        except TrimMembershipRefusal as error:
            return refused if sampled_only else _query_trim_refused(
                edge, face, tolerance, "curve_surface_subdivision", error)
        if not inside and query_trim is None and candidate[0] in (0.0, 1.0):
            inside = _on_patch_side(model, face.id, candidate[2], trim_loops)
        if not inside:
            continue
        if unique and abs(candidate[0] - unique[-1][0]) <= parameter_tolerance:
            if candidate[3] < unique[-1][3]:
                unique[-1] = candidate
            continue
        unique.append(candidate)
    if not unique:
        if sampled_only:
            return refused
        if isinstance(curve, Spline) and type(model.faces[face.id].surface) in (Cylinder, Cone):
            # Too high a degree for the exact rule, and samples alone do not show that a curve is clear.
            return _result(
                edge, face, IntersectionKind.UNCLASSIFIED,
                tolerance=tolerance,
                algorithm="curve_surface_subdivision",
                diagnostics=(CURVE_QUADRIC_CONTACT_REFUSED, f"no contact found, not proved above degree {MAX_DEGREE}"),
                boxes=count,
            )
        minimum = min(item[3] for item in samples)
        return _result(
            edge,
            face,
            IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="curve_surface_subdivision",
            diagnostics=("certified_curve_face_disjoint",),
            boxes=count,
            separation=max(0.0, min(minimum - tolerance, np.inf if settled is None else settled.separation)),
        )
    result = _point_contacts(model, edge, face, unique, touches, tolerance, parameter_tolerance, count)
    if settled is not None and any(item[0] in settled.sides for item in unique) or isinstance(trim_loops, FlatTrim) and any(
            trim_loops.is_beside(item[1]) or not _inside_face(model, face.id, item[2], trim_loops) for item in unique):
        # Between a side and its sampled chords the planner may not place a contact either: it still goes by the chords.
        result = replace(result, diagnostics=(*result.diagnostics, PLATE_CONTACT_WITHIN_TOLERANCE))
    if not sampled_only:
        return result
    if not result.classified:
        return refused
    return replace(result, diagnostics=(*result.diagnostics, CURVE_QUADRIC_CONTACT_SAMPLED, str(exact_refusal)))


def _spline_cylinder_result(model, edge, face, certified, kinds, tolerance, extent):
    """The answer for a spline and a cylinder face; samples do not answer for it.

    ``certified`` is the answer from the exact places where the curve passes through the cylinder, ``kinds`` names each.
    It stands if it has the proved contacts, each once and rightly named. A contact at a side of the face is a
    ``TOUCH_POINT`` for a spline, as that route has it.
    """

    try:
        exact, reason = quadric_contacts(model, edge.id, face.id, tolerance), None
    except CurveQuadricRefusal as error:
        exact, reason = None, str(error)
    if exact is None and reason is None:
        return certified                    # its degree is too high for the exact rule
    if exact is not None and not exact.contacts and certified.components:
        exact, reason = None, "the curve passes through the face where no contact was proved"

    def refused(reason):
        return _result(
            edge, face, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="curve_quadric_roots",
            diagnostics=(CURVE_QUADRIC_CONTACT_REFUSED, reason),
        )

    if exact is None:
        return refused(reason)
    if not exact.contacts:
        return certified if certified.kind is IntersectionKind.DISJOINT else _result(
            edge, face, IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="curve_quadric_roots",
            diagnostics=("certified_curve_face_disjoint",),
            separation=exact.separation,
        )
    parameter_tolerance = model.tolerance.effective_parameter(model.edge_length(edge.id), extent)
    found = sorted(zip((item.first_parameter[0] for item in certified.components), kinds, certified.components,
                       strict=True), key=lambda item: item[0])
    contacts, stands = [], len(found) == len(exact.contacts)
    for contact in exact.contacts:
        reach = parameter_tolerance if contact.kind is IntersectionKind.TOUCH_POINT else 0.0
        here = [name for at, name, _item in found if contact.lower - reach <= at <= contact.upper + reach]
        if here == [IntersectionKind.TOUCH_POINT] if len(here) == 1 else contact.at_side:
            contact = replace(contact, kind=IntersectionKind.TOUCH_POINT)
        stands = stands and here == [contact.kind]
        contacts.append(contact)
    if stands:
        return certified
    if _follows_cylinder(model, edge, face, tolerance):
        return refused("the curve runs along the cylinder within tolerance")
    exact = replace(exact, contacts=tuple(contacts))
    try:
        chart = _plane_chart(model, face.id)
        trim_loops, query_trim = _support_trim_loops(model, face.id), _query_trim(model, face.id)
        if query_trim is not None and not certified.classified:
            # The exact route has not certified the sides. That takes no point, and one is slow near a weld line.
            query_trim.certify(tolerance)
    except TrimMembershipRefusal as error:
        return _query_trim_refused(edge, face, tolerance, "curve_quadric_roots", error)
    except (GeometryError, ValueError, np.linalg.LinAlgError) as error:
        return refused(f"the sides of the face could not be read: {error}")
    candidates = [(at, np.asarray(item.witnesses[0]), np.asarray(item.second_parameter), item.max_residual)
                  for at, _name, item in found]
    return _quadric_result(model, edge, face, exact, candidates, trim_loops, query_trim, chart, tolerance,
                           parameter_tolerance, len(candidates) + 1, {at: name for at, name, _item in found})


def _follows_cylinder(model, edge, face, tolerance) -> bool:
    """Whether a whole spline is within tolerance of the endless cylinder, as far as more points tell than its distance
    can have zeros."""

    surface = model.faces[face.id].surface
    away = _edge_points(model, edge.id, np.linspace(0.0, 1.0, 65)) - surface.origin
    away = away - (away @ surface.axis)[:, None] * surface.axis
    return bool(np.all(np.abs(np.linalg.norm(away, axis=1) - surface.radius) <= tolerance))


def _quadric_result(model, edge, face, exact, candidates, trim_loops, query_trim, chart, tolerance,
                    parameter_tolerance, count, names=None):
    """The exact contacts with a cylinder or cone face; one that was sampled once, and named rightly, keeps its sample.

    ``names`` are the kinds of ``candidates`` that were not sampled but certified, by parameter; so are the sides then.
    """

    def refused(reason):
        return _result(
            edge, face, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="curve_quadric_roots",
            diagnostics=(CURVE_QUADRIC_CONTACT_REFUSED, reason),
            boxes=count,
        )

    sampled = [item for item in candidates if item[3] <= tolerance]
    unique, kinds = [], []
    for contact in exact.contacts:
        reach = parameter_tolerance if contact.kind is IntersectionKind.TOUCH_POINT else 0.0
        here = []
        for item in sampled:
            if not contact.lower - reach <= item[0] <= contact.upper + reach:
                continue
            if here and abs(item[0] - here[-1][0]) <= parameter_tolerance:
                if item[3] < here[-1][3]:
                    here[-1] = item
            else:
                here.append(item)
        if len(here) != 1 or contact.kind is not (
                _contact_kind(model, edge, face, here[0], parameter_tolerance) if names is None else names[here[0][0]]):
            point = _edge_points(model, edge.id, (contact.parameter,))[0]
            try:
                _projected, uv, residual, _normal = _support_projection(model, face.id, point, (), chart)
            except (GeometryError, ValueError, np.linalg.LinAlgError):
                return refused("a proved contact could not be projected on the face")
            if residual > tolerance:
                return refused("a contact is at the tolerance itself, within rounding" if residual <= 1.02 * tolerance
                               else "a proved contact could not be projected on the face")
            here = [(contact.parameter, point, uv, residual)]
        unique.append(here[0])
        kinds.append(contact.kind)
    # The other samples must lie beside the material. One point is asked in any case: a face whose sides cannot be
    # certified is refused.
    other = [item for item in sampled if not any(lower <= item[0] <= upper for lower, upper in exact.taken)]
    for item in other or unique[:1 if names is None else 0]:
        try:
            inside = _inside_material_face(model, face.id, item[2], trim_loops, query_trim, item[1], tolerance)
        except TrimMembershipRefusal as error:
            if error.predicate == "query_trim_offset":
                break           # too close to a side for that route, and slow to find out; the exact rule has decided it
            return _query_trim_refused(edge, face, tolerance, "curve_quadric_roots", error)
        if inside and other:
            return refused("a sampled contact belongs to no exact one")
    return _point_contacts(model, edge, face, unique, frozenset(), tolerance, parameter_tolerance, count, kinds)


def _contact_kind(model, edge, face, contact, parameter_tolerance, touches=frozenset()):
    """The kind of a sampled contact by the curve's direction there, ``None`` where it has none."""

    parameter, _point, uv, _residual = contact
    tangent = _curve_derivative(model, edge.id, parameter)
    _surface_point, du, dv = _surface_point_derivatives(model, face.id, uv)
    normal = np.cross(du, dv)
    tangent_length = float(np.linalg.norm(tangent))
    normal_length = float(np.linalg.norm(normal))
    if (
        not np.isfinite(tangent_length)
        or not np.isfinite(normal_length)
        or tangent_length <= np.finfo(float).tiny
        or normal_length <= np.finfo(float).tiny
    ):
        return None
    tangential = abs(float(tangent @ normal)) <= (
        model.tolerance.angular * tangent_length * normal_length
    )
    endpoint = min(parameter, 1.0 - parameter) <= parameter_tolerance
    return IntersectionKind.TANGENT if parameter in touches or tangential and not endpoint else (
        IntersectionKind.TOUCH_POINT if tangential or endpoint else IntersectionKind.CROSS
    )


def _point_contacts(model, edge, face, unique, touches, tolerance, parameter_tolerance, count, proved=None):
    """The point answer for a list of contacts; ``proved`` gives their kinds where they are known."""

    components = []
    kinds = []
    for index, (parameter, point, uv, residual) in enumerate(unique):
        # A proved kind also holds where the curve has no direction, as at a cusp.
        kind = _contact_kind(model, edge, face, unique[index], parameter_tolerance,
                             touches) if proved is None else proved[index]
        if kind is None:
            return _result(
                edge,
                face,
                IntersectionKind.UNCLASSIFIED,
                tolerance=tolerance,
                algorithm="curve_surface_subdivision",
                diagnostics=("curve_surface_tangent_is_ill_conditioned",),
                boxes=count,
                subdivisions=count - 1,
            )
        kinds.append(kind)
        certificate = _certificate(
            "curve_surface_subdivision",
            tolerance,
            residual=residual,
            enclosure=tolerance,
            boxes=count,
            subdivisions=count - 1,
        )
        components.append(
            IntersectionComponent(
                (tuple(float(value) for value in point),),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter=(parameter,),
                second_parameter=tuple(float(value) for value in uv),
                first_parameter_path=((parameter,),),
                second_parameter_path=(tuple(float(value) for value in uv),),
                max_residual=residual,
                certificate=certificate,
                first_subparent=edge,
                second_subparent=face,
            )
        )
    precedence = (IntersectionKind.CROSS, IntersectionKind.TANGENT, IntersectionKind.TOUCH_POINT)
    kind = next(item for item in precedence if item in kinds)
    return _result(
        edge,
        face,
        kind,
        components,
        tolerance=tolerance,
        algorithm="curve_surface_subdivision",
        diagnostics=(CURVE_TOUCHES_FLAT_FACE,) if any(item[0] in touches for item in unique) else (),
        dimension=IntersectionDimension.POINT,
        boxes=count,
        subdivisions=count - 1,
    )


def _polygon_area(points: np.ndarray) -> float:
    shifted = np.roll(points, -1, axis=0)
    return 0.5 * float(
        np.sum(points[:, 0] * shifted[:, 1] - shifted[:, 0] * points[:, 1])
    )


def _canonical_polygon(points: Sequence[Sequence[float]], tolerance: float) -> np.ndarray:
    made = np.asarray(points, dtype=float)
    if len(made) > 1 and float(np.linalg.norm(made[0] - made[-1])) <= tolerance:
        made = made[:-1]
    if len(made) < 3:
        raise GeometryError("intersection region boundary needs three points")
    if _polygon_area(made) < 0.0:
        made = made[::-1]
    start = min(
        range(len(made)),
        key=lambda index: (float(made[index, 0]), float(made[index, 1]), index),
    )
    return np.vstack((made[start:], made[:start]))


def _convex_polygon(points: np.ndarray, tolerance: float) -> bool:
    signs = []
    for index in range(len(points)):
        first = points[(index + 1) % len(points)] - points[index]
        second = points[(index + 2) % len(points)] - points[(index + 1) % len(points)]
        cross = float(first[0] * second[1] - first[1] * second[0])
        if abs(cross) > tolerance:
            signs.append(cross > 0.0)
    return not signs or all(item == signs[0] for item in signs)


def _line_intersection_2d(
    first: np.ndarray,
    second: np.ndarray,
    clip_first: np.ndarray,
    clip_second: np.ndarray,
) -> np.ndarray:
    direction = second - first
    clip_direction = clip_second - clip_first
    denominator = float(
        direction[0] * clip_direction[1] - direction[1] * clip_direction[0]
    )
    if abs(denominator) <= np.finfo(float).eps:
        return 0.5 * (first + second)
    offset = clip_first - first
    parameter = float(
        (offset[0] * clip_direction[1] - offset[1] * clip_direction[0])
        / denominator
    )
    return first + parameter * direction


def _convex_intersection(subject: np.ndarray, clip: np.ndarray, tolerance: float) -> np.ndarray:
    output = [np.asarray(item, dtype=float) for item in subject]
    orientation = 1.0 if _polygon_area(clip) >= 0.0 else -1.0
    for index, clip_first in enumerate(clip):
        clip_second = clip[(index + 1) % len(clip)]
        incoming = output
        output = []
        if not incoming:
            break

        def inside(point: np.ndarray) -> bool:
            edge = clip_second - clip_first
            offset = point - clip_first
            return orientation * float(edge[0] * offset[1] - edge[1] * offset[0]) >= -tolerance

        previous = incoming[-1]
        previous_inside = inside(previous)
        for current in incoming:
            current_inside = inside(current)
            if current_inside:
                if not previous_inside:
                    output.append(
                        _line_intersection_2d(previous, current, clip_first, clip_second)
                    )
                output.append(current)
            elif previous_inside:
                output.append(
                    _line_intersection_2d(previous, current, clip_first, clip_second)
                )
            previous = current
            previous_inside = current_inside
    return np.asarray(output, dtype=float).reshape((-1, 2))


def _cross_2d(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _oriented_material_loops(
    loops: Sequence[np.ndarray], tolerance: float
) -> tuple[np.ndarray, ...]:
    made: list[np.ndarray] = []
    for index, loop in enumerate(loops):
        polygon = _canonical_polygon(loop, tolerance)
        if index > 0:
            polygon = polygon[::-1]
        made.append(polygon)
    return tuple(made)


def _point_on_polygon_boundary(
    point: np.ndarray, polygon: np.ndarray, tolerance: float
) -> bool:
    for index, start in enumerate(polygon):
        end = polygon[(index + 1) % len(polygon)]
        direction = end - start
        length_squared = float(direction @ direction)
        if length_squared <= np.finfo(float).tiny:
            if float(np.linalg.norm(point - start)) <= tolerance:
                return True
            continue
        parameter = float(
            np.clip((point - start) @ direction / length_squared, 0.0, 1.0)
        )
        if float(np.linalg.norm(point - (start + parameter * direction))) <= tolerance:
            return True
    return False


def _inside_material(
    point: np.ndarray, loops: Sequence[np.ndarray], tolerance: float
) -> bool:
    if not loops:
        return False
    if _point_on_polygon_boundary(point, loops[0], tolerance):
        return True
    if not _point_in_polygon(point, loops[0]):
        return False
    for hole in loops[1:]:
        if _point_on_polygon_boundary(point, hole, tolerance):
            return True
        if _point_in_polygon(point, hole):
            return False
    return True


def _segment_breaks(
    first_start: np.ndarray,
    first_end: np.ndarray,
    second_start: np.ndarray,
    second_end: np.ndarray,
    tolerance: float,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    first_direction = first_end - first_start
    second_direction = second_end - second_start
    denominator = _cross_2d(first_direction, second_direction)
    offset = second_start - first_start
    first_values: list[float] = []
    second_values: list[float] = []
    scale = max(
        float(np.linalg.norm(first_direction)),
        float(np.linalg.norm(second_direction)),
        1.0,
    )
    if abs(denominator) > tolerance * scale:
        first_parameter = _cross_2d(offset, second_direction) / denominator
        second_parameter = _cross_2d(offset, first_direction) / denominator
        if -tolerance <= first_parameter <= 1.0 + tolerance and -tolerance <= second_parameter <= 1.0 + tolerance:
            first_values.append(float(np.clip(first_parameter, 0.0, 1.0)))
            second_values.append(float(np.clip(second_parameter, 0.0, 1.0)))
        return tuple(first_values), tuple(second_values)
    if abs(_cross_2d(offset, first_direction)) > tolerance * scale:
        return (), ()
    first_length = float(first_direction @ first_direction)
    second_length = float(second_direction @ second_direction)
    if first_length <= np.finfo(float).tiny or second_length <= np.finfo(float).tiny:
        return (), ()
    for point in (second_start, second_end):
        value = float((point - first_start) @ first_direction / first_length)
        if -tolerance <= value <= 1.0 + tolerance:
            first_values.append(float(np.clip(value, 0.0, 1.0)))
    for point in (first_start, first_end):
        value = float((point - second_start) @ second_direction / second_length)
        if -tolerance <= value <= 1.0 + tolerance:
            second_values.append(float(np.clip(value, 0.0, 1.0)))
    return tuple(first_values), tuple(second_values)


def _material_intersection_loops(
    first_loops: Sequence[np.ndarray],
    second_loops: Sequence[np.ndarray],
    tolerance: float,
) -> tuple[np.ndarray, ...] | None:
    """Return directed boundary loops of two polygonal material domains."""

    first = _oriented_material_loops(first_loops, tolerance)
    second = _oriented_material_loops(second_loops, tolerance)
    first_segments = [
        (start, loop[(index + 1) % len(loop)])
        for loop in first
        for index, start in enumerate(loop)
    ]
    second_segments = [
        (start, loop[(index + 1) % len(loop)])
        for loop in second
        for index, start in enumerate(loop)
    ]
    first_breaks = [[0.0, 1.0] for _ in first_segments]
    second_breaks = [[0.0, 1.0] for _ in second_segments]
    for first_index, (first_start, first_end) in enumerate(first_segments):
        for second_index, (second_start, second_end) in enumerate(second_segments):
            made_first, made_second = _segment_breaks(
                first_start,
                first_end,
                second_start,
                second_end,
                tolerance,
            )
            first_breaks[first_index].extend(made_first)
            second_breaks[second_index].extend(made_second)

    pieces: list[tuple[np.ndarray, np.ndarray]] = []
    for segments, breaks, other in (
        (first_segments, first_breaks, second),
        (second_segments, second_breaks, first),
    ):
        for (start, end), values in zip(segments, breaks):
            ordered = sorted(set(float(np.clip(value, 0.0, 1.0)) for value in values))
            direction = end - start
            for lower, upper in zip(ordered, ordered[1:]):
                if upper - lower <= tolerance:
                    continue
                piece_start = start + lower * direction
                piece_end = start + upper * direction
                midpoint = 0.5 * (piece_start + piece_end)
                if _inside_material(midpoint, other, tolerance):
                    pieces.append((piece_start, piece_end))
    if not pieces:
        return ()

    quantum = max(tolerance, 64.0 * np.finfo(float).eps)

    def key(point: np.ndarray) -> tuple[int, int]:
        return tuple(int(round(float(value) / quantum)) for value in point)  # type: ignore[return-value]

    unique: dict[tuple[tuple[int, int], tuple[int, int]], tuple[np.ndarray, np.ndarray]] = {}
    for start, end in pieces:
        start_key, end_key = key(start), key(end)
        if start_key == end_key:
            continue
        direct = (start_key, end_key)
        reverse = (end_key, start_key)
        if reverse in unique:
            unique.pop(reverse)
        else:
            unique.setdefault(direct, (start, end))
    if not unique:
        return ()
    outgoing: dict[tuple[int, int], list[tuple[tuple[int, int], np.ndarray, np.ndarray]]] = {}
    for (start_key, end_key), (start, end) in unique.items():
        outgoing.setdefault(start_key, []).append((end_key, start, end))
    for values in outgoing.values():
        values.sort(key=lambda item: item[0])

    unused = set(unique)
    loops: list[np.ndarray] = []
    while unused:
        start_edge = min(unused)
        current = start_edge
        points: list[np.ndarray] = []
        for _ in range(len(unique) + 1):
            if current not in unused:
                if current[0] == start_edge[0]:
                    break
                return None
            unused.remove(current)
            segment = unique[current]
            if not points:
                points.append(segment[0])
            points.append(segment[1])
            if current[1] == start_edge[0]:
                break
            candidates = [
                item for item in outgoing.get(current[1], ())
                if (current[1], item[0]) in unused
            ]
            if not candidates:
                return None
            incoming = segment[1] - segment[0]
            chosen = max(
                candidates,
                key=lambda item: (
                    float(
                        np.arctan2(
                            _cross_2d(incoming, item[2] - item[1]),
                            float(incoming @ (item[2] - item[1])),
                        )
                    ),
                    tuple(-value for value in item[0]),
                ),
            )
            current = (current[1], chosen[0])
        if len(points) < 4 or key(points[0]) != key(points[-1]):
            return None
        polygon = np.asarray(points[:-1], dtype=float)
        if abs(_polygon_area(polygon)) > tolerance * tolerance:
            loops.append(polygon)
    return tuple(
        sorted(
            loops,
            key=lambda loop: (
                _polygon_area(loop) < 0.0,
                float(np.min(loop[:, 0])),
                float(np.min(loop[:, 1])),
                -abs(_polygon_area(loop)),
            ),
        )
    )


def _coincident_face_region(model, first: EntityHandle, second: EntityHandle, tolerance: float):
    first_loops = _support_trim_loops(model, first.id)
    second_loops = _support_trim_loops(model, second.id)
    if not first_loops or not second_loops:
        return None
    parameter_tolerance = model.tolerance.parameter
    first_material = _oriented_material_loops(first_loops, parameter_tolerance)
    second_on_first: list[np.ndarray] = []
    for index, loop in enumerate(second_loops):
        world = np.asarray(
            [
                model.face_support_point(second.id, float(u), float(v))
                for u, v in loop
            ],
            dtype=float,
        )
        mapped = _canonical_polygon(
            [model.face_support_local_uv(first.id, point) for point in world],
            parameter_tolerance,
        )
        if index > 0:
            mapped = mapped[::-1]
        second_on_first.append(mapped)
    intersection_loops = _material_intersection_loops(
        first_material,
        tuple(second_on_first),
        parameter_tolerance,
    )
    if intersection_loops is None:
        return None
    if not intersection_loops:
        return ()

    outers = [loop for loop in intersection_loops if _polygon_area(loop) > 0.0]
    holes = [loop for loop in intersection_loops if _polygon_area(loop) < 0.0]
    if not outers:
        return None
    grouped_holes: list[list[np.ndarray]] = [[] for _ in outers]
    for hole in holes:
        owners = [
            index for index, outer in enumerate(outers)
            if _point_in_polygon(hole[0], outer)
        ]
        if len(owners) != 1:
            return None
        grouped_holes[owners[0]].append(hole)

    first_area = abs(_polygon_area(first_material[0])) - sum(
        abs(_polygon_area(loop)) for loop in first_material[1:]
    )
    second_area = abs(_polygon_area(second_on_first[0])) - sum(
        abs(_polygon_area(loop)) for loop in second_on_first[1:]
    )
    overlap_area = sum(abs(_polygon_area(loop)) for loop in outers) - sum(
        abs(_polygon_area(loop)) for loop in holes
    )
    area_tolerance = model.tolerance.effective_area(max(first_area, second_area, 1.0))
    kind = (
        IntersectionKind.COINCIDENT
        if abs(overlap_area - first_area) <= area_tolerance
        and abs(overlap_area - second_area) <= area_tolerance
        else IntersectionKind.CONTAINED
        if abs(overlap_area - min(first_area, second_area)) <= area_tolerance
        else IntersectionKind.OVERLAP_REGION
    )
    components: list[IntersectionComponent] = []
    for outer, region_holes in zip(outers, grouped_holes):
        parameter_loops = (outer, *sorted(region_holes, key=lambda item: tuple(item[0])))
        world_loops = tuple(
            np.asarray(
                [
                    model.face_support_point(first.id, float(u), float(v))
                    for u, v in loop
                ],
                dtype=float,
            )
            for loop in parameter_loops
        )
        second_parameter_loops = tuple(
            np.asarray(
                [model.face_support_local_uv(second.id, point) for point in loop],
                dtype=float,
            )
            for loop in world_loops
        )
        residual = max(
            float(
                np.linalg.norm(
                    model.face_support_point(second.id, float(uv[0]), float(uv[1]))
                    - point
                )
            )
            for world_loop, second_loop in zip(world_loops, second_parameter_loops)
            for point, uv in zip(world_loop, second_loop)
        )
        if residual > tolerance:
            return None
        certificate = _certificate(
            "coincident_support_parameter_arrangement",
            tolerance,
            residual=residual,
            boxes=sum(len(loop) for loop in (*first_material, *second_on_first)),
            subdivisions=sum(len(loop) for loop in intersection_loops),
        )
        components.append(
            IntersectionComponent(
                (tuple(float(value) for value in world_loops[0].mean(axis=0)),),
                IntersectionQuality.VERIFIED_APPROXIMATE,
                boundary_paths=tuple(
                    tuple(tuple(float(value) for value in point) for point in loop)
                    for loop in world_loops
                ),
                first_region=ParameterRegion(
                    ParameterLoop(tuple(tuple(float(value) for value in uv) for uv in outer)),
                    tuple(
                        ParameterLoop(tuple(tuple(float(value) for value in uv) for uv in hole))
                        for hole in region_holes
                    ),
                ),
                second_region=ParameterRegion(
                    ParameterLoop(
                        tuple(tuple(float(value) for value in uv) for uv in second_parameter_loops[0])
                    ),
                    tuple(
                        ParameterLoop(tuple(tuple(float(value) for value in uv) for uv in hole))
                        for hole in second_parameter_loops[1:]
                    ),
                ),
                max_residual=residual,
                certificate=certificate,
                first_subparent=first,
                second_subparent=second,
            )
        )
    return kind, tuple(components)


def _supports_coincident(model, first_id: int, second_id: int, tolerance: float) -> bool:
    first_surface = model.faces[first_id].surface
    second_surface = model.faces[second_id].surface
    if isinstance(first_surface, Cylinder) and isinstance(second_surface, Cylinder):
        axis_alignment = abs(float(first_surface.axis @ second_surface.axis))
        offset = second_surface.origin - first_surface.origin
        perpendicular = offset - float(offset @ first_surface.axis) * first_surface.axis
        return (
            1.0 - axis_alignment <= model.tolerance.angular
            and float(np.linalg.norm(perpendicular)) <= tolerance
            and abs(first_surface.radius - second_surface.radius) <= tolerance
        )
    if isinstance(first_surface, Cone) and isinstance(second_surface, Cone):
        first_slope = (first_surface.radius_end - first_surface.radius_start) / first_surface.height
        second_slope = (second_surface.radius_end - second_surface.radius_start) / second_surface.height
        if abs(first_slope) <= np.finfo(float).tiny or abs(second_slope) <= np.finfo(float).tiny:
            return False
        first_apex = first_surface.origin - (
            first_surface.radius_start / first_slope
        ) * first_surface.axis
        second_apex = second_surface.origin - (
            second_surface.radius_start / second_slope
        ) * second_surface.axis
        return (
            abs(abs(float(first_surface.axis @ second_surface.axis)) - 1.0)
            <= model.tolerance.angular
            and float(np.linalg.norm(first_apex - second_apex)) <= tolerance
            and abs(abs(first_slope) - abs(second_slope))
            <= model.tolerance.angular * max(abs(first_slope), abs(second_slope), 1.0)
        )
    if isinstance(first_surface, RuledSurface) and isinstance(second_surface, RuledSurface):
        variants = (
            (second_surface.first_boundary, second_surface.second_boundary),
            (second_surface.first_boundary[::-1], second_surface.second_boundary[::-1]),
            (second_surface.second_boundary, second_surface.first_boundary),
            (second_surface.second_boundary[::-1], second_surface.first_boundary[::-1]),
        )
        for first_boundary, second_boundary in variants:
            if (
                first_boundary.shape == first_surface.first_boundary.shape
                and second_boundary.shape == first_surface.second_boundary.shape
                and float(np.max(np.linalg.norm(first_boundary - first_surface.first_boundary, axis=1))) <= tolerance
                and float(np.max(np.linalg.norm(second_boundary - first_surface.second_boundary, axis=1))) <= tolerance
            ):
                return True
    if (
        isinstance(first_surface, CoonsSurface)
        and isinstance(second_surface, CoonsSurface)
        and first_surface.has_boundaries
        and second_surface.has_boundaries
    ):
        assert first_surface.bottom is not None and first_surface.right is not None
        assert first_surface.top is not None and first_surface.left is not None
        assert second_surface.bottom is not None and second_surface.right is not None
        assert second_surface.top is not None and second_surface.left is not None
        first_boundaries = (
            first_surface.bottom,
            first_surface.right,
            first_surface.top,
            first_surface.left,
        )
        second_boundaries = (
            second_surface.bottom,
            second_surface.right,
            second_surface.top,
            second_surface.left,
        )
        if all(
            left.shape == right.shape
            and float(np.max(np.linalg.norm(left - right, axis=1))) <= tolerance
            for left, right in zip(first_boundaries, second_boundaries)
        ):
            return True
    charts = {first_id: _plane_chart(model, first_id), second_id: _plane_chart(model, second_id)}
    projection_charts = charts
    if any(chart.unbounded for chart in charts.values()):
        # An unbounded Plane is sampled over its whole face; a covering Plane
        # target is then projected unclipped too, because those samples may
        # leave the target's own face (pairs of two covering frames keep the
        # historical clipped check bit for bit).
        projection_charts = {
            face_id: (
                _PlaneChart(True, chart.box) if type(model.faces[face_id].surface) is Plane else chart
            )
            for face_id, chart in charts.items()
        }
    for source, target in ((first_id, second_id), (second_id, first_id)):
        u_values, v_values = _chart_axes(charts[source], 17)
        parameters = np.asarray(
            tuple((float(u), float(v)) for u in u_values for v in v_values),
            dtype=float,
        )
        for uv in parameters:
            point, source_du, source_dv = _surface_point_derivatives(model, source, uv)
            projected, _target_uv, residual, target_normal = _support_projection(
                model, target, point, (), projection_charts[target]
            )
            if residual > tolerance:
                return False
            source_normal = np.cross(source_du, source_dv)
            source_length = float(np.linalg.norm(source_normal))
            if source_length <= 0.0:
                return False
            alignment = abs(float((source_normal / source_length) @ target_normal))
            if alignment < 1.0 - model.tolerance.angular:
                return False
            if float(np.linalg.norm(projected - point)) > tolerance:
                return False
    return True


def _chart_axes(chart: _PlaneChart, count: int) -> tuple[np.ndarray, np.ndarray]:
    """Sample axes of a support chart: the unit square, or the face's uv box."""

    if not chart.unbounded:
        parameters = np.linspace(0.0, 1.0, count)
        return parameters, parameters
    if chart.box is None:
        # Fail closed: without a conservative box the face is not covered.
        raise GeometryError("plane support chart has no conservative face uv box")
    return (
        np.linspace(float(chart.box[0][0]), float(chart.box[1][0]), count),
        np.linspace(float(chart.box[0][1]), float(chart.box[1][1]), count),
    )


def _surface_grid(model, face_id: int, count: int, chart: _PlaneChart | None = None):
    if chart is None:
        chart = _plane_chart(model, face_id)
    u_values, v_values = _chart_axes(chart, count)
    uv = np.asarray(tuple((float(u), float(v)) for v in v_values for u in u_values), dtype=float)
    points = np.asarray(
        [model.face_support_point(face_id, float(item[0]), float(item[1])) for item in uv],
        dtype=float,
    )
    return uv.reshape((count, count, 2)), points.reshape((count, count, 3))


def _contour_crossing(
    first_uv: np.ndarray,
    first_value: float,
    second_uv: np.ndarray,
    second_value: float,
) -> np.ndarray | None:
    if first_value == 0.0:
        return first_uv.copy()
    if second_value == 0.0:
        return second_uv.copy()
    if first_value * second_value > 0.0:
        return None
    denominator = first_value - second_value
    if denominator == 0.0:
        return 0.5 * (first_uv + second_uv)
    fraction = float(np.clip(first_value / denominator, 0.0, 1.0))
    return first_uv + fraction * (second_uv - first_uv)


def _refine_surface_pair(
    model,
    first_id: int,
    second_id: int,
    first_uv,
    second_uv,
    policy,
    first_chart: _PlaneChart | None = None,
    second_chart: _PlaneChart | None = None,
):
    if first_chart is None:
        first_chart = _plane_chart(model, first_id)
    if second_chart is None:
        second_chart = _plane_chart(model, second_id)

    # A bounded chart is refined in its own parameters, clipped to the unit
    # square, exactly as before.  An unbounded Plane is refined unclipped in
    # its face-box chart (uv = lower + w * (upper - lower)), so the
    # minimum-norm Newton steps do not depend on the stored frame's scale.
    def chart_map(chart):
        if not chart.unbounded:
            return None
        if chart.box is None:
            return np.zeros(2), np.ones(2)
        span = np.asarray(chart.box[1] - chart.box[0], dtype=float)
        span = np.where(span > 0.0, span, 1.0)
        return np.asarray(chart.box[0], dtype=float), span

    first_map = chart_map(first_chart)
    second_map = chart_map(second_chart)

    def to_work(mapping, uv):
        uv = np.asarray(uv, dtype=float)
        return np.clip(uv, 0.0, 1.0) if mapping is None else (uv - mapping[0]) / mapping[1]

    def to_uv(mapping, work):
        return work if mapping is None else mapping[0] + work * mapping[1]

    def bound(mapping, work):
        return np.clip(work, 0.0, 1.0) if mapping is None else work

    def derivatives(face_id, mapping, work):
        point, du, dv = _surface_point_derivatives(model, face_id, to_uv(mapping, work))
        if mapping is not None:
            du, dv = du * mapping[1][0], dv * mapping[1][1]
        return point, du, dv

    first_parameters = to_work(first_map, first_uv)
    second_parameters = to_work(second_map, second_uv)
    for _ in range(policy.max_newton_iterations):
        first_point, first_du, first_dv = derivatives(first_id, first_map, first_parameters)
        second_point, second_du, second_dv = derivatives(second_id, second_map, second_parameters)
        difference = first_point - second_point
        jacobian = np.column_stack(
            (first_du, first_dv, -second_du, -second_dv)
        )
        if not np.all(np.isfinite(jacobian)) or np.linalg.matrix_rank(jacobian) < 3:
            break
        delta, *_ = np.linalg.lstsq(jacobian, -difference, rcond=None)
        next_first = bound(first_map, first_parameters + delta[:2])
        next_second = bound(second_map, second_parameters + delta[2:])
        if max(
            float(np.linalg.norm(next_first - first_parameters)),
            float(np.linalg.norm(next_second - second_parameters)),
        ) <= model.tolerance.parameter:
            first_parameters, second_parameters = next_first, next_second
            break
        first_parameters, second_parameters = next_first, next_second
    first_parameters = to_uv(first_map, first_parameters)
    second_parameters = to_uv(second_map, second_parameters)
    first_point, _du, _dv = _surface_point_derivatives(model, first_id, first_parameters)
    second_point, _du, _dv = _surface_point_derivatives(model, second_id, second_parameters)
    return (
        0.5 * (first_point + second_point),
        first_parameters,
        second_parameters,
        float(np.linalg.norm(first_point - second_point)),
    )


def _trace_segments(segments, quantum: float):
    def key(point: np.ndarray):
        return tuple(int(round(float(value) / quantum)) for value in point)

    adjacency: dict[tuple[int, int, int], list[int]] = {}
    for index, segment in enumerate(segments):
        for endpoint in (segment[0][0], segment[1][0]):
            adjacency.setdefault(key(endpoint), []).append(index)
    unused = set(range(len(segments)))
    paths = []
    while unused:
        seed = min(unused)
        candidates = []
        for endpoint_index in (0, 1):
            endpoint_key = key(segments[seed][endpoint_index][0])
            if len(adjacency.get(endpoint_key, ())) == 1:
                candidates.append(endpoint_index)
        start_index = min(candidates) if candidates else 0
        current_segment = seed
        current_endpoint = start_index
        path = []
        while current_segment in unused:
            unused.remove(current_segment)
            segment = segments[current_segment]
            first = segment[current_endpoint]
            second = segment[1 - current_endpoint]
            if not path:
                path.append(first)
            path.append(second)
            endpoint_key = key(second[0])
            following = sorted(item for item in adjacency.get(endpoint_key, ()) if item in unused)
            if not following:
                break
            current_segment = following[0]
            current_endpoint = 0 if key(segments[current_segment][0][0]) == endpoint_key else 1
        paths.append(path)
    return paths


# Default (contexts-off) axial-end refusals pinned by tests/test_r4_parallel_crossing.py
# (an axial gap within the pair tolerance; authored bounds beyond the native support).
_PINNED_AXIAL_END_REFUSALS = (
    "axial cylinder gap reaches the pair tolerance",
    "authored axial bounds leave finite cylinder support",
)


def _pinned_axial_end(model, first, second):
    """The refusal of two parallel cylinders of which one goes past its stored height, the stored heights of which do not
    overlap. It stays as it is (owner decisions 112 and 326), also where a fitting patch would show the contact."""
    if not type(model.faces[first.id].surface) is type(model.faces[second.id].surface) is Cylinder:
        return None
    from .r4_parallel_crossing import query_parallel_crossing
    crossing = query_parallel_crossing(model, first, second, DEFAULT_INTERSECTION_QUALIFICATION_POLICY, axial_ends_only=True)
    if crossing is None or not any(_PINNED_AXIAL_END_REFUSALS[1] in diagnostic for diagnostic in crossing.diagnostics):
        return None
    return crossing


def _query_r4_cap(model, first, second, plane_id, cylinder_id, policy):
    """Return a finite axis-normal intersection with its certified stations."""
    from ._r4_curve_face import world_witness
    from .analytic_supports import plane_cylinder_support
    from .batch_intersections import _face_arrangement_tolerance
    from .material_arrangement import MaterialDomain
    from .plane_ruled import qualify_plane_cylinder_result
    from .r4_generated_event import CapIntersectionComponent, axis_normal_source, clip_axis_normal_cap_sections

    algorithm = "r4_certified_plane_cylinder_cap"
    tolerance = model.tolerance.length
    examined = 0

    def check():
        nonlocal examined
        examined += 1
        if examined > policy.max_boxes_per_pair:
            raise GeometryError("cap query exceeds its predicate budget")

    try:
        plane = MaterialDomain.from_model(model, plane_id)
        cylinder = MaterialDomain.from_model(model, cylinder_id)
        if type(plane.support) is not Plane or cylinder._r4_trim_certificate() is None:
            return None
        source = axis_normal_source(plane.support, cylinder.support)
        if source is None:
            return None
        tolerance = min(_face_arrangement_tolerance(model, domain) for domain in (plane, cylinder))
        pair = (plane_id, cylinder_id)
        support = plane_cylinder_support(plane.support, cylinder.support, tolerance=tolerance,
                                         cancellation_check=lambda: (check() or False), face_pair=pair)
        qualify_plane_cylinder_result(support, plane.support, cylinder.support, tolerance, pair)
        sections = clip_axis_normal_cap_sections(plane, cylinder, support.cap_source, tolerance, check, allow_partial=True)
        if not sections:
            return _result(first, second, IntersectionKind.DISJOINT, tolerance=tolerance,
                           algorithm=algorithm, dimension=IntersectionDimension.NONE, boxes=examined)
        if len(sections) > policy.max_components:
            raise GeometryError("cap query exceeds its component budget")
        components = []
        for curve, event in sections:
            witnesses = [world_witness(box, tolerance) for box in event.endpoint_boxes]
            residual = max(_round_up(event.curve_error), *(error for _, error in witnesses))
            if residual > tolerance:
                raise GeometryError("cap output exceeds its world tolerance")
            components.append(CapIntersectionComponent(
                tuple(point for point, _ in witnesses), IntersectionQuality.VERIFIED_APPROXIMATE,
                analytic_curve=curve, first_subparent=first, second_subparent=second,
                cap_event=event,
                max_residual=residual, certificate=_certificate(algorithm, tolerance, residual=residual,
                                                                enclosure=residual, boxes=examined),
            ))
    except (GeometryError, ValueError, OverflowError) as error:
        return _result(first, second, IntersectionKind.UNCLASSIFIED, tolerance=tolerance,
                       algorithm=algorithm, diagnostics=(str(error),), boxes=examined)
    return _result(first, second, IntersectionKind.CROSS, components, tolerance=tolerance,
                   algorithm=algorithm, dimension=IntersectionDimension.CURVE, boxes=examined)


NURBS_FACE_PAIR_REFUSAL = "nurbs_support_face_pair_not_certified"
# A whole diagnostic of its own, so that no error message can be mistaken for it.
CURVE_FACE_WITHOUT_INVERSE = "curve_face_support_without_local_inverse"


def qualified_face_face(
    model,
    first: EntityHandle,
    second: EntityHandle,
    qualification: IntersectionQualificationPolicy | None = None,
) -> IntersectionResult:
    """Qualified fallback for every built-in curved support pair."""

    from .intersections import _on_covers, _undecided_operands
    undecided = _undecided_operands(model, first, second)
    if undecided is None:
        undecided = _on_covers(model, first, second, lambda made: qualified_face_face(made, first, second, qualification))
    if undecided is not None:
        return undecided
    try:
        return _qualified_face_face(model, first, second, qualification)
    except NoLocalInverseError:
        # Raised where the route first needs the missing inverse; every answer
        # reached before that point is unchanged.
        return _result(first, second, IntersectionKind.UNCLASSIFIED, tolerance=model.tolerance.length,
                       algorithm="surface_surface_subdivision", diagnostics=(NURBS_FACE_PAIR_REFUSAL,))


def _qualified_face_face(model, first, second, qualification):

    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import certificate_for, trim_membership_enabled

    active_trim = trim_membership_enabled()
    active_angular = angular_patch_enabled()
    cylinders = type(model.faces[first.id].surface) is type(model.faces[second.id].surface) is Cylinder
    r4_cylinders = cylinders and active_trim and active_angular
    default_cylinders = cylinders and not active_trim and not active_angular
    if r4_cylinders or default_cylinders:
        from .r4_parallel_crossing import query_parallel_crossing

    policy = qualification or DEFAULT_INTERSECTION_QUALIFICATION_POLICY
    if default_cylinders:
        # Surface bounds and sampled traces can miss a singleton cap contact.
        crossing = query_parallel_crossing(model, first, second, policy, axial_ends_only=True)
        if crossing is not None and (crossing.kind is not IntersectionKind.UNCLASSIFIED or any(
                pinned in diagnostic for diagnostic in crossing.diagnostics for pinned in _PINNED_AXIAL_END_REFUSALS)):
            return crossing
        # Owner decision 111: with both R4 contexts off a refusal of the R4
        # producer (unsupported trims, generator, budget) falls back to main's
        # route; only the pinned axial-end refusals above stay (decision 112).

    first_raw = model.conservative_face_bounds(first.id)
    second_raw = model.conservative_face_bounds(second.id)
    if first_raw is None or second_raw is None:
        return _result(
            first, second, IntersectionKind.UNCLASSIFIED,
            tolerance=model.tolerance.length,
            algorithm="surface_surface_subdivision",
            diagnostics=("face_pair_has_no_conservative_bounds",),
        )
    first_bounds = _Bounds(np.asarray(first_raw[:3]), np.asarray(first_raw[3:]))
    second_bounds = _Bounds(np.asarray(second_raw[:3]), np.asarray(second_raw[3:]))
    extent = feature_extent(np.vstack((first_bounds.lower, first_bounds.upper, second_bounds.lower, second_bounds.upper)))
    tolerance = model.tolerance.effective_surface_residual(extent)
    separation = first_bounds.distance(second_bounds)
    if separation > tolerance:
        if r4_cylinders:
            # The arrangement length tolerance can exceed surface residual.
            crossing = query_parallel_crossing(model, first, second, policy)
            if crossing is not None:
                return crossing
        return _result(
            first, second, IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="surface_surface_bounds",
            diagnostics=("face_bounds_disjoint",),
            separation=separation,
        )
    from ._translational_pairs import separated_sweep_connectors, topology_boundary_uv
    sweep_connectors = separated_sweep_connectors(model, first.id, second.id)
    if sweep_connectors == ():
        return _result(
            first, second, IntersectionKind.DISJOINT, tolerance=tolerance,
            algorithm="exact_translational_nurbs_profiles",
            diagnostics=("rational_profile_hulls_disjoint",),
        )
    first_edges = {
        oriented.edge
        for loop in (model.faces[first.id].loop,) + model.faces[first.id].holes
        for oriented in loop
    }
    second_edges = {
        oriented.edge
        for loop in (model.faces[second.id].loop,) + model.faces[second.id].holes
        for oriented in loop
    }
    shared_edges = tuple(sorted(first_edges & second_edges))
    if shared_edges:
        components = []
        for edge_id in shared_edges:
            curve = model.edges[edge_id].curve
            count = 2 if isinstance(curve, Straight) else 17
            parameters = np.linspace(0.0, 1.0, count)
            points = _edge_points(model, edge_id, parameters)
            def boundary_path(face_id):
                result = []
                for parameter, point in zip(parameters, points):
                    uv = (topology_boundary_uv(model, face_id, edge_id, parameter)
                          if sweep_connectors is not None and edge_id in sweep_connectors
                          else None)
                    if uv is None:
                        uv = model.face_support_local_uv(face_id, point)
                    result.append(tuple(float(value) for value in uv))
                return tuple(result)
            first_path = boundary_path(first.id)
            second_path = boundary_path(second.id)
            certificate = _certificate(
                "shared_topology_edge",
                tolerance,
                boxes=count,
            )
            components.append(
                IntersectionComponent(
                    tuple(tuple(float(value) for value in point) for point in points),
                    IntersectionQuality.EXACT,
                    first_parameter_path=first_path,
                    second_parameter_path=second_path,
                    boundary_paths=(
                        tuple(tuple(float(value) for value in point) for point in points),
                    ),
                    certificate=certificate,
                    first_subparent=model.handle("edge", edge_id),
                    second_subparent=model.handle("edge", edge_id),
                )
            )
        return _result(
            first,
            second,
            IntersectionKind.OVERLAP_CURVE,
            components,
            tolerance=tolerance,
            algorithm="shared_topology_edge",
            diagnostics=("shared_face_boundary_topology",),
            dimension=IntersectionDimension.CURVE,
            boxes=sum(len(item.witnesses) for item in components),
        )
    if active_trim:
        if r4_cylinders:
            crossing = query_parallel_crossing(model, first, second, policy)
            if crossing is not None:
                return crossing
        angular = tuple(handle for handle in (first, second)
                        if isinstance(model.faces[handle.id].surface, (Cylinder, Cone)))
        if angular:
            try:
                admitted = tuple(certificate_for(model, handle.id, material_holes=True) for handle in angular)
            except GeometryError as error:
                diagnostic = f"r4_face_pair_refused:{error}"
            else:
                diagnostic = ("r4_face_pair_trim_certificate_missing" if any(item is None for item in admitted)
                              else "r4_face_pair_midpoint_has_no_certified_branch_and_lift")
            return _result(first, second, IntersectionKind.UNCLASSIFIED, tolerance=tolerance,
                           algorithm="r4_sampled_face_pair", diagnostics=(diagnostic,))

    try:
        if _supports_coincident(model, first.id, second.id, tolerance):
            region = _coincident_face_region(model, first, second, tolerance)
            if region == ():
                return _result(
                    first, second, IntersectionKind.DISJOINT,
                    tolerance=tolerance,
                    algorithm="coincident_support_parameter_overlay",
                    diagnostics=("coincident_support_trim_regions_disjoint",),
                    separation=0.0,
                )
            if region is None:
                return _result(
                    first, second, IntersectionKind.UNCLASSIFIED,
                    tolerance=tolerance,
                    algorithm="coincident_support_parameter_overlay",
                    diagnostics=("coincident_region_requires_a_certifiable_common_parameter_overlay",),
                )
            kind, components = region
            return _result(
                first,
                second,
                kind,
                components,
                tolerance=tolerance,
                algorithm="coincident_support_parameter_overlay",
                diagnostics=("certified_coincident_region",),
                dimension=IntersectionDimension.REGION,
            )
    except NoLocalInverseError:
        raise
    except (GeometryError, ValueError, np.linalg.LinAlgError) as error:
        return _result(
            first, second, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="surface_surface_subdivision",
            diagnostics=(f"surface_coincidence_qualification_failed:{error}",),
        )

    count = min(33, max(9, int(np.sqrt(policy.max_trace_segments)) // 8 + 1))
    try:
        first_chart = _plane_chart(model, first.id)
        second_chart = _plane_chart(model, second.id)
    except NoLocalInverseError:
        raise
    except (GeometryError, ValueError, np.linalg.LinAlgError) as error:
        return _result(
            first, second, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="surface_surface_subdivision",
            diagnostics=(f"plane_support_chart_failed:{error}",),
        )
    if any(chart.unbounded and chart.box is None for chart in (first_chart, second_chart)):
        return _result(
            first, second, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="surface_surface_subdivision",
            diagnostics=("plane_support_chart_has_no_conservative_face_uv_box",),
        )
    # An unbounded Plane is sampled over its face's uv box, not over the
    # unit square of an arbitrary stored frame.
    first_uv_grid, first_points = _surface_grid(model, first.id, count, first_chart)
    second_seed_uv, second_seed_points = _surface_grid(model, second.id, 9, second_chart)
    flat_seeds = second_seed_uv.reshape((-1, 2))
    flat_seed_points = second_seed_points.reshape((-1, 3))
    signed = np.empty((count, count), dtype=float)
    residuals = np.empty((count, count), dtype=float)
    projected_uv = np.empty((count, count, 2), dtype=float)
    try:
        for row in range(count):
            for column in range(count):
                point = first_points[row, column]
                nearest = int(np.argmin(np.linalg.norm(flat_seed_points - point, axis=1)))
                projected, uv, residual, normal = _support_projection(
                    model, second.id, point, (flat_seeds[nearest],), second_chart
                )
                signed[row, column] = float((point - projected) @ normal)
                residuals[row, column] = residual
                projected_uv[row, column] = uv
    except NoLocalInverseError:
        raise
    except (GeometryError, ValueError, np.linalg.LinAlgError) as error:
        return _result(
            first, second, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="surface_surface_subdivision",
            diagnostics=(f"surface_projection_failed:{error}",),
        )
    first_trim = _support_trim_loops(model, first.id)
    second_trim = _support_trim_loops(model, second.id)
    first_query_trim = _query_trim(model, first.id)
    second_query_trim = _query_trim(model, second.id)
    segments = []
    edge_indices = ((0, 1), (1, 2), (2, 3), (3, 0))
    for row in range(count - 1):
        for column in range(count - 1):
            corners = (
                (row, column),
                (row, column + 1),
                (row + 1, column + 1),
                (row + 1, column),
            )
            crossings = []
            for first_index, second_index in edge_indices:
                first_corner = corners[first_index]
                second_corner = corners[second_index]
                crossing = _contour_crossing(
                    first_uv_grid[first_corner],
                    signed[first_corner],
                    first_uv_grid[second_corner],
                    signed[second_corner],
                )
                if crossing is not None:
                    point = model.face_support_point(first.id, float(crossing[0]), float(crossing[1]))
                    projected, uv_second, residual, _normal = _support_projection(
                        model, second.id, point, (), second_chart
                    )
                    world, crossing, uv_second, residual = _refine_surface_pair(
                        model,
                        first.id,
                        second.id,
                        crossing,
                        uv_second,
                        policy,
                        first_chart,
                        second_chart,
                    )
                    if residual <= tolerance:
                        crossings.append((world, crossing, uv_second, residual))
            deduplicated = []
            for crossing in crossings:
                if not any(float(np.linalg.norm(crossing[0] - item[0])) <= tolerance for item in deduplicated):
                    deduplicated.append(crossing)
            if len(deduplicated) == 2:
                midpoint_first = 0.5 * (deduplicated[0][1] + deduplicated[1][1])
                midpoint_second = 0.5 * (deduplicated[0][2] + deduplicated[1][2])
                midpoint_world = 0.5 * (deduplicated[0][0] + deduplicated[1][0])
                try:
                    inside = _inside_material_face(
                        model, first.id, midpoint_first, first_trim, first_query_trim, midpoint_world, tolerance,
                        project=True,
                    ) and _inside_material_face(
                        model, second.id, midpoint_second, second_trim, second_query_trim, midpoint_world, tolerance,
                        project=True,
                    )
                except TrimMembershipRefusal as error:
                    return _query_trim_refused(first, second, tolerance, "surface_surface_subdivision", error)
                if inside:
                    segments.append((deduplicated[0], deduplicated[1]))
            elif len(deduplicated) == 4:
                remaining = list(deduplicated)
                while remaining:
                    start = remaining.pop(0)
                    nearest = min(range(len(remaining)), key=lambda index: float(np.linalg.norm(start[0] - remaining[index][0])))
                    end = remaining.pop(nearest)
                    if first_query_trim is not None or second_query_trim is not None:
                        # A saddle cell pairs its crossings by distance; on a
                        # Cylinder/Cone face each pair still needs the
                        # certified membership the two-crossing cells get.
                        # Only the Cylinder/Cone side is checked: other
                        # supports keep the unchecked saddle pairing.
                        midpoint_world = 0.5 * (start[0] + end[0])
                        try:
                            inside = all(
                                _inside_material_face(
                                    model, face_id, None, None, query_trim, midpoint_world, tolerance, project=True,
                                )
                                for face_id, query_trim in ((first.id, first_query_trim), (second.id, second_query_trim))
                                if query_trim is not None
                            )
                        except TrimMembershipRefusal as error:
                            return _query_trim_refused(first, second, tolerance, "surface_surface_subdivision", error)
                        if not inside:
                            continue
                    segments.append((start, end))
            if len(segments) > policy.max_trace_segments:
                return _result(
                    first, second, IntersectionKind.UNCLASSIFIED,
                    tolerance=tolerance,
                    algorithm="surface_surface_subdivision",
                    diagnostics=("surface_trace_segment_limit_exceeded",),
                )
    if not segments:
        minimum = float(np.min(residuals))
        return _result(
            first,
            second,
            IntersectionKind.DISJOINT,
            tolerance=tolerance,
            algorithm="surface_surface_subdivision",
            diagnostics=("certified_face_material_disjoint",),
            boxes=(count - 1) ** 2,
            subdivisions=(count - 1) ** 2,
            separation=max(0.0, minimum - tolerance),
        )
    quantum = max(tolerance, extent * 1.0e-10, np.finfo(float).eps)
    paths = _trace_segments(segments, quantum)
    components = []
    kinds = []
    for path in paths:
        if len(path) < 2:
            continue
        worlds = tuple(tuple(float(value) for value in item[0]) for item in path)
        first_path = tuple(tuple(float(value) for value in item[1]) for item in path)
        second_path = tuple(tuple(float(value) for value in item[2]) for item in path)
        residual = max(float(item[3]) for item in path)
        middle = path[len(path) // 2]
        _point_first, first_du, first_dv = _surface_point_derivatives(model, first.id, middle[1])
        _point_second, second_du, second_dv = _surface_point_derivatives(model, second.id, middle[2])
        first_normal = np.cross(first_du, first_dv)
        second_normal = np.cross(second_du, second_dv)
        alignment = abs(float(first_normal @ second_normal)) / max(float(np.linalg.norm(first_normal) * np.linalg.norm(second_normal)), np.finfo(float).tiny)
        kind = IntersectionKind.TANGENT if alignment >= 1.0 - model.tolerance.angular else IntersectionKind.CROSS
        kinds.append(kind)
        certificate = _certificate(
            "surface_surface_subdivision",
            tolerance,
            residual=residual,
            enclosure=max(first_bounds.diagonal, second_bounds.diagonal) / (count - 1),
            boxes=(count - 1) ** 2,
            subdivisions=(count - 1) ** 2,
            trace_segments=max(0, len(path) - 1),
        )
        components.append(
            IntersectionComponent(
                worlds,
                IntersectionQuality.VERIFIED_APPROXIMATE,
                first_parameter_path=first_path,
                second_parameter_path=second_path,
                boundary_paths=(worlds,),
                max_residual=residual,
                certificate=certificate,
                first_subparent=first,
                second_subparent=second,
            )
        )
    if not components:
        return _result(
            first, second, IntersectionKind.UNCLASSIFIED,
            tolerance=tolerance,
            algorithm="surface_surface_subdivision",
            diagnostics=("surface_trace_connectivity_unresolved",),
        )
    kind = IntersectionKind.CROSS if IntersectionKind.CROSS in kinds else IntersectionKind.TANGENT
    return _result(
        first,
        second,
        kind,
        components,
        tolerance=tolerance,
        algorithm="surface_surface_subdivision",
        diagnostics=("certified_curved_face_components",),
        dimension=IntersectionDimension.CURVE,
        boxes=(count - 1) ** 2,
        subdivisions=(count - 1) ** 2,
    )


__all__ = ["qualified_curve_curve", "qualified_curve_face", "qualified_face_face"]
