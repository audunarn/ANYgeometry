"""The neutral structural-surface topology and geometry model.

Modelling is bottom-up and point-driven, which is the paradigm the mapped
mesher wants anyway:

    points  ->  lines between points  ->  faces bounded by line loops
                                      ->  beams carried on lines

Faces may carry explicit planar, cylindrical, conical or ruled surfaces, or a
four-boundary Coons patch.  Four mapped corners remain optional compatibility
metadata; they are not a restriction on neutral face topology.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from fractions import Fraction
import math
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import lru_cache, wraps
from types import MappingProxyType
from typing import Any, Dict, Hashable, Iterable, Iterator, List, Mapping, Sequence, Set, Tuple
from uuid import UUID, uuid4

import numpy as np
from ._planning_runtime_anchor import OWNER as _RUNTIME_OPERATION_OWNER

from .curves import (
    Arc,
    ArcFrame,
    CurveShape,
    Spline,
    Straight,
    arc_frame,
    arc_tangent,
    sample_arc,
    sample_straight,
    sample_spline,
    spline_tangent,
    straight_tangent,
)
from .errors import GeometryError
from .exact_curves import EXACT_CURVES, EllipticArc, analytic_curve_length, project_analytic_curve
from .entities import Edge, EntityRef, Face, OrientedEdge, Vertex, VertexRole
from .features import FeatureHistory, FeatureRegistry, RegenerationReport
from .surfaces import (
    CoonsSurface,
    Cone,
    Cylinder,
    ExtrudedSurface,
    Plane,
    RuledSurface,
    Surface,
    _EXACT_DERIVATIVE_SURFACES,
    _bounded_closest_uv,
    _clamp01,
    _closest_uv_many,
    _evaluate_surface_many,
    _surface_copy,
    _surface_derivatives_many,
    _vector3,
    closest_uv,
)
from .transactions import (
    _Announcement,
    AABBChange,
    ChangeHook,
    ChangeSet,
    EntityKey,
    TopologyTransaction,
    _MISSING,
    _TransactionJournal,
)
from .identity import (
    EntityHandle,
    Resolution,
    ResolutionStatus,
    canonical_model_id,
    validate_entity_kind,
    validate_local_id,
)
from .tolerance import DEFAULT_TOLERANCE_POLICY, TolerancePolicy, feature_extent
from .predicates import IntersectionKind, IntersectionResult, qualified_segment_segment
from .structural import (
    Attachment,
    AttachmentEvidence,
    AttachmentKind,
    AttachmentTargetKind,
    Coedge,
    ConnectionIntent,
    FaceUse,
    FrozenMetadata,
    Junction,
    JunctionMemberUse,
    Member,
    MemberEdgeUse,
    Orientation,
    ParameterRange,
    Part,
    Sheet,
    SheetTopologyPolicy,
    replace_member_edge_use,
    validate_structural_topology,
)

# GeometryError is re-exported for temporary compatibility imports.
__all__ = ["GeometryError", "GeometryModel", "StructuralValidationDiagnostics"]

# Unit roundoff of IEEE binary64 (u = eps/2), exact.
_UNIT_ROUNDOFF = Fraction(1, 2**53)
# Largest absolute error of a binary64 product or quotient that underflows (2^-1075), exact.
_HALF_SMALLEST_SUBNORMAL = Fraction(1, 2**1075)


def _chain_local_parameter(lengths, total, cumulative, count, fraction):
    """Edge index and local edge parameter of a chain fraction (the ``_chain_eval`` arithmetic).

    Same operations, in the same order, as the inline arithmetic it replaces;
    ``_chain_local_rounding_bound`` bounds its rounding error.
    """

    target = _clamp01(fraction) * total
    index = min(int(np.searchsorted(cumulative, target, side="right") - 1), count - 1)
    return index, (target - cumulative[index]) / lengths[index]


def _chain_local_rounding_bound(count: int, total: float, length: float) -> Fraction:
    """Proven bound on the rounding error of the local edge parameter of ``_chain_local_parameter``.

    Exact (rational). ``count`` = n edges in the chain, ``total`` = the computed sum T^ of the stored
    lengths, ``length`` = the stored length L of the selected edge. To first order the bound is
    ``eps * ((n - 1) * T^/L + 1)``.

    Rounding-error analysis (binary64 with gradual underflow, round to nearest, u = eps/2,
    h = 2^-1075 = half the smallest subnormal, gamma_m = m u / (1 - m u), gamma_0 = 0; Higham,
    Accuracy and Stability of Numerical Algorithms, 2nd ed., sec. 2.1 and 4.2). Model of one
    operation: fl(x + y) = (x + y)(1 + d) (an addition or subtraction is exact when it underflows);
    fl(x * y) = x y (1 + d) + e and fl(x / y) = (x / y)(1 + d) + e, |d| <= u, |e| <= h, d e = 0.
    The stored lengths L_0..L_{n-1} > 0 (finite T^) are the exact inputs; S = sum L_i and
    S_k = sum_{i<k} L_i are their exact sums, so the real-arithmetic local parameter of edge k at
    fraction c is (c S - S_k) / L_k, which lies in [0, 1] for the edge that brackets c S.
    1. T^ = fl(sum L_i) in any summation order (NumPy uses pairwise sums): |T^ - S| <=
       gamma_{n-1} S, hence S <= T^ / (1 - gamma_{n-1}). The cumulative sums are sequential,
       C^_0 = 0, C^_1 = L_0 exactly, C^_k = fl(C^_{k-1} + L_{k-1}): |C^_k - S_k| <=
       gamma_{k-1} S_k <= gamma_{n-2} S for k <= n - 1.
    2. t = fl(c T^) with c = clamp(fraction, 0, 1) <= 1: t <= T^ (monotone rounding), and
       |t - c S| <= (u + (1 + u) gamma_{n-1}) S + h (h: the product may underflow).
    3. searchsorted(side="right") - 1, capped at n - 1, selects k with C^_k <= t, so
       D = fl(t - C^_k) >= 0 and local = fl(D / L_k) >= 0: the computed parameter never falls
       below 0 (a reversed edge's 1 - local is negative only when local > 1).
       Overshoot past 1: if k < n - 1, t < C^_{k+1} = (C^_k + L_k)(1 + d), so
       t - C^_k < L_k + u (1 + gamma_{n-2}) S; if k = n - 1, t - C^_k <= T^ - C^_{n-1} =
       L_{n-1} + (T^ - S) - (C^_{n-1} - S_{n-1}) <= L_{n-1} + (gamma_{n-1} + gamma_{n-2}) S.
       With a = gamma_{n-1} + gamma_{n-2} (>= u (1 + gamma_{n-2}) for n >= 2) and the roundings
       of the subtraction and the division: local - 1 <= (1 + a S/L)(1 + u)^2 + h - 1
       = a S/L + eta (1 + a S/L) + h, eta = 2u + u^2.
    4. Error against the real-arithmetic value of the selected edge k:
       |local - (c S - S_k)/L| <= |(t - C^_k) - (c S - S_k)|/L + eta |t - C^_k|/L + h
       <= (u + (1 + u) gamma_{n-1} + gamma_{n-2}) S/L + h/L + eta (1 + a S/L) + h, by steps 1-3.
    The returned bound is the step-4 expression with S/L replaced by its upper bound
    R = T^ / ((1 - gamma_{n-1}) L); it also covers step 3. The underflow terms h/L + h are below
    1e-290 for any L >= 1e-18. It depends on the arithmetic only, not on the curve kind, so a larger
    excursion is not rounding of this evaluation and keeps its refusal. Inputs outside the analysis
    (non-finite or non-positive T^ or L, n < 1, n u >= 1/2) get the bound 0, i.e. no snap.
    """

    u = _UNIT_ROUNDOFF
    if (count < 1 or count * u >= Fraction(1, 2) or not (math.isfinite(total) and math.isfinite(length))
            or total <= 0.0 or length <= 0.0):
        return Fraction(0)

    def gamma(m: int) -> Fraction:
        return m * u / (1 - m * u) if m > 0 else Fraction(0)

    g1, g2 = gamma(count - 1), gamma(count - 2)
    exact_length = Fraction(length)
    ratio = Fraction(total) / ((1 - g1) * exact_length)
    eta = 2 * u + u * u
    underflow = _HALF_SMALLEST_SUBNORMAL * (1 + 1 / exact_length)
    return (u + (1 + u) * g1 + g2) * ratio + eta * (1 + (g1 + g2) * ratio) + underflow


def _snap_chain_local_rounding(parameter: float, bound: Fraction) -> float | None:
    """The nearest end of [0, 1] for an excursion past it within the rounding ``bound``, else ``None``."""

    if not math.isfinite(parameter):
        return None
    if parameter > 1.0 and Fraction(parameter) - 1 <= bound:
        return 1.0
    if parameter < 0.0 and -Fraction(parameter) <= bound:
        return 0.0
    return None



from ._budget_provenance import FACE_CHECKS, denial_mark, note_entry


class NoLocalInverseError(GeometryError):
    """A face support without ``local_uv`` (a NurbsSurface) was asked for (u, v).

    Sampling routes must let it through rather than continue from other seeds.
    """


def _budget_entry_count():
    from .plane_nurbs import CURRENT_WORK
    return getattr(CURRENT_WORK.get(), 'failed_entries', None)


def _flag_budget_refusal(counted, problems):
    """Mark the plan's Work when EVERY reported problem came from a check that observed a budget denial."""
    from .plane_nurbs import CURRENT_WORK
    work = CURRENT_WORK.get()
    if counted is not None and work.failed_entries - counted == len(problems):
        work.budget_refusal = True


@dataclass(frozen=True, slots=True)
class StructuralValidationDiagnostics:
    """Bounded work performed by the most recent committed validation.

    ``visited_keys`` contains only the dependency closure inspected for that
    transaction.  It is intentionally an immutable diagnostic rather than a
    certification result; :meth:`GeometryModel.strict_audit` remains the
    complete-model qualification API.
    """

    visited_keys: tuple[EntityKey, ...] = ()
    expanded_sheets: tuple[int, ...] = ()
    full_model: bool = False

    @property
    def visited_count(self) -> int:
        return len(self.visited_keys)


def _arc_arithmetic_is_silent(frame, target: np.ndarray) -> bool:
    """Whether numpy evaluates distances from ``target`` to the arc without raising or warning.

    Underflow must be ignored (numpy's default) and the magnitudes must exclude
    overflow and invalid operations.  Outside this, an arc is evaluated by numpy
    as written, so the caller's ``np.errstate`` sees every operation, and no arc
    search is skipped.
    """

    if np.geterr()["under"] != "ignore":
        return False
    values = (*frame.center, *frame.e1, *frame.e2, frame.radius, frame.sweep, *target)
    return all(abs(float(value)) < 1e100 for value in values)


@lru_cache(maxsize=16384)
def _ellipse_box(center, u_vector, v_vector, start_angle, sweep_angle):
    """``(low, high, reach)`` of an elliptical arc on Python floats, or ``None`` where its box is not to be trusted.

    ``EllipticArc.bounds`` holds every point the arc is evaluated to, up to the rounding of the angle: at most about
    ``1e6 x 2e-16`` of the axes with the angles admitted here."""

    if not (all(abs(value) < 1e100 for value in (*center, *u_vector, *v_vector))
            and abs(start_angle) <= 1e6 and abs(sweep_angle) <= 1e6):
        return None
    with np.errstate(all="ignore"):                   # the caller did not ask for this arithmetic
        low, high = EllipticArc(center, u_vector, v_vector, start_angle, sweep_angle).bounds()
    reach = sum(math.hypot(*vector) for vector in (center, u_vector, v_vector))
    return tuple(map(float, low)), tuple(map(float, high)), reach


def _ellipse_distance_bound(curve: EllipticArc, target: np.ndarray) -> float | None:
    """A rigorous lower bound of the distance from ``target`` to the elliptical arc, or ``None``: search this arc.

    The distance to the arc's box, reduced by a margin of 1e-6 of the geometry's scale (rounding is below 1e-9 of it).
    It neither warns nor raises whatever the caller's ``np.errstate`` is."""

    if np.geterr()["under"] != "ignore":
        return None                                   # as for an arc: the caller sees every operation
    place = tuple(map(float, target))
    if not all(abs(value) < 1e100 for value in place):
        return None                                   # also for a value that is not a number
    box = _ellipse_box(curve.center, curve.u_vector, curve.v_vector, curve.start_angle, curve.sweep_angle)
    if box is None:
        return None
    low, high, reach = box
    gap = math.hypot(*(max(0.0, a - value, value - b) for a, value, b in zip(low, place, high)))
    return max(gap - 1e-6 * (1.0 + math.hypot(*place) + reach), 0.0)


def _array_fingerprint(value) -> Any:
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, value.tobytes())
    if type(value) in (float, int, bool):
        return (type(value), value)
    if isinstance(value, np.generic):
        return (value.dtype.str, value.tobytes())
    return None


def _material_domain_inputs(model, face: Face) -> Any:
    """Content of the arrays a quadric face's material domain reads, or ``None`` if not reusable.

    Stored arrays can change in place without a revision (their dtype can be
    reassigned although they are read-only), so identity is not enough.
    """

    surface = face.surface
    if type(surface) not in (Cylinder, Cone):
        return None
    if face.parameterization is not None and face.parameterization is not surface:
        return None
    parts = []
    for item in fields(surface):
        made = _array_fingerprint(getattr(surface, item.name))
        if made is None:
            return None
        parts.append(made)
    for loop in (face.loop, *face.holes):
        for use in loop:
            edge = model._edges[use.edge]
            curve = edge.curve
            if type(curve) is Arc:
                vertices = (edge.start, edge.end, curve.via_vertex)
                # The domain freezes the edge through the cached circle, whose arrays are public.
                resolved = model._arc_cache.get(edge.id)
                if resolved is None:
                    parts.append((edge.id, None))
                else:
                    frame = resolved[1]
                    circle = tuple(_array_fingerprint(getattr(frame, item.name)) for item in fields(frame))
                    if None in circle:
                        return None
                    parts.append((edge.id, resolved[0], circle))
            elif type(curve) is Straight:
                vertices = (edge.start, edge.end)
            else:
                return None
            for vertex in vertices:
                parts.append((vertex, _array_fingerprint(model._vertices[vertex].position)))
    return tuple(parts)


def _leaves_unit_square(loops) -> bool:
    """Whether a trim loop has a coordinate outside 0..1. Short loops as plain numbers, which is quicker."""
    for loop in loops:
        if loop.size > 64:
            if loop.min() < 0.0 or loop.max() > 1.0:
                return True
        elif loop.size:
            values = loop.ravel().tolist()
            if min(values) < 0.0 or max(values) > 1.0:
                return True
    return False


def _plane_steps(surface: Plane, uv, points) -> np.ndarray:
    """The last steps of the numbers of points of a plane, and of the products that make them, for each coordinate."""

    products = np.abs(uv) @ np.abs(np.vstack((surface.u_vector, surface.v_vector)))
    return np.spacing(np.maximum(np.abs(points), np.abs(surface.origin))) + 2.0 * np.finfo(float).eps * products


def _named_on_plane(surface: Plane, point: np.ndarray, tolerance: float):
    """The coordinates that name a point of a plane best, solved exactly and rounded once; ``None`` if they miss it.

    With axes at a small angle the coordinates are large numbers that nearly cancel. Then the plain inverse is some steps
    off, and the steps themselves can be coarser than the tolerance: no pair of numbers names the point.
    """

    axes = [[Fraction(float(value)) for value in axis] for axis in (surface.u_vector, surface.v_vector)]
    way = [Fraction(float(p)) - Fraction(float(o)) for p, o in zip(point, surface.origin)]

    def dot(a, b):
        return sum(x * y for x, y in zip(a, b))
    (a, b, c), e, f = (dot(axes[0], axes[0]), dot(*axes), dot(axes[1], axes[1])), dot(axes[0], way), dot(axes[1], way)
    size = a * c - b * b
    if not size:
        return None
    u, v = float((c * e - b * f) / size), float((a * f - b * e) / size)
    best = None
    for pair in ((u, v), (u, float((f - b * Fraction(u)) / c)), (float((e - b * Fraction(v)) / a), v)):
        gap = surface.evaluate(*pair) - point
        length = float(np.linalg.norm(gap - float(gap @ surface.normal) * surface.normal))
        if best is None or length < best[0]:
            best = length, pair
    largest = max(float(np.max(np.abs(point))), float(np.max(np.abs(surface.origin))), float(np.linalg.norm(point - surface.origin)))
    return best[1] if best[0] <= max(tolerance, 2.0 * float(np.spacing(largest))) else None


def _goes_past_square(surface: Plane, points: np.ndarray, tolerance: float) -> bool:
    """Whether a point of a flat face lies past the parallelogram of its axes, by more than the tolerance and its last steps.

    Measured in space: with axes at a small angle a point on a side has a coordinate well past 0 or 1 by rounding alone.
    """

    raw = np.asarray([surface.local_uv(point) for point in points], dtype=float).reshape((-1, 2))
    outside = np.any((raw < 0.0) | (raw > 1.0), axis=1)
    if not np.any(outside):
        return False
    raw, points = raw[outside], points[outside]
    first = surface.u_vector / np.linalg.norm(surface.u_vector)
    frame = np.column_stack((first, np.cross(surface.normal, first)))
    places = (points - surface.origin) @ frame
    u, v = surface.u_vector @ frame, surface.v_vector @ frame
    nearest, gaps = np.full(len(places), np.inf), np.zeros((len(places), 2))
    for start, along in ((np.zeros(2), u), (np.zeros(2), v), (u, v), (v, u)):
        offset = places - start
        share = np.clip(offset @ along / float(along @ along), 0.0, 1.0)
        gap = offset - share[:, None] * along
        length = np.linalg.norm(gap, axis=1)
        nearer = length < nearest
        nearest[nearer], gaps[nearer] = length[nearer], gap[nearer]
    # The last steps count along the overrun only: large numbers along the plate say nothing about its width.
    steps = np.sum(np.abs(gaps @ frame.T) * _plane_steps(surface, raw, points), axis=1)
    return bool(np.any((nearest > tolerance) & (nearest * nearest > steps)))


def _within_patch(surface, uv) -> np.ndarray:
    """Which rows lie strictly within the stored patch of a cylinder or cone (all round, for a full turn)."""

    if len(uv) == 1:
        (u, v), = uv.tolist()
        return np.array((0.0 < v < 1.0 and (0.0 < u < 1.0 or (abs(surface.sweep_angle) >= math.tau and 0.0 <= u <= 1.0)),))
    u, v = uv[:, 0], uv[:, 1]
    return (0.0 < v) & (v < 1.0) & ((0.0 < u) & (u < 1.0) | (abs(surface.sweep_angle) >= math.tau) & (0.0 <= u) & (u <= 1.0))


class _NotedEdits:
    """See ``GeometryModel._noting_edits``.

    The function may be asked after the end of the context too: the parallel planner checks its samples when the plan is
    made. Then it tells an edit that began before the end, and one since that is not rolled back."""

    __slots__ = ("model", "store", "token", "journal", "revision", "entered", "ended")

    def __init__(self, model, store):
        self.model, self.store, self.token = model, store, ("building", object())
        self.journal, self.revision = model._transaction_journal, model._revision
        self.entered = None if self.journal is None else self.journal.entered
        self.ended = None                               # after the end: whether the store was cleared before it

    def __enter__(self):
        self.store[self.token] = self.token             # an edit that begins clears the store
        return self.edited

    def __exit__(self, kind, _error, _trace):
        self.ended = self.store.pop(self.token, None) is not self.token

    def edited(self):
        model, journal = self.model, self.journal
        cleared = self.store.get(self.token) is not self.token if self.ended is None else self.ended
        return (cleared or model._transaction_journal is not journal
                or model._revision != self.revision or journal is not None and journal.entered != self.entered)


class _OneState:
    """See ``GeometryModel._one_state``."""

    __slots__ = ("model", "face_id", "asked", "store", "token")

    def __init__(self, model, face_id, asked):
        self.model, self.face_id, self.asked = model, face_id, asked

    def __enter__(self):
        if self.asked[2] is not None:
            self.token, self.store = ("building", self), self.model._noted_edits()
            self.store[self.token] = self               # an edit that begins clears the store

    def __exit__(self, kind, _error, _trace):
        face, _chart, records = self.asked
        if records is None:
            return
        model = self.model
        untouched = self.store.pop(self.token, None) is self
        journal = model._transaction_journal
        if kind is None and not (untouched and journal is records[2] and model._revision == records[3]
                                 and (journal is None or journal.entered == records[4])
                                 and model._faces.get(self.face_id) is face):
            model._require_ordinary_through_edit(self.face_id, self.asked)


def _trim_candidates_on() -> bool:
    """Whether the candidate trim decisions are asked for, which refuse material past the stored patch themselves."""

    from .r4_trim_membership import trim_membership_enabled
    return trim_membership_enabled()


def _default_r4_ambient() -> bool:
    """Whether every R4/R3 context and recorder is at its default (what a material domain is reused under)."""

    from . import material_arrangement as ma, r3_source_stations as r3, r4_stored_ruling_join as srj
    from . import r4_trim_membership as tm
    from .r4_angular_patch import angular_patch_enabled
    from .r4_unproved_answer import opt_in_on

    # Sector endpoint incidence makes the input range of a domain build stricter (``_unsupported_bound``).
    return not (
        opt_in_on() or tm.trim_membership_enabled() or angular_patch_enabled() or r3.enabled() or srj.enabled()
        or tm._coverage.get() is not None or tm._persisting.get() is not None
        or ma._CONTEXTS_OFF_ROUTE.get() is not None or ma._MAIN_ANSWERS.get() is not None
        or ma._PREDICATE_LEDGER.get() is not None
    )


def _r4_model_contexts_on() -> bool:
    """Whether an opt-in R4 context (trim membership or angular patch) is active.

    With both contexts off, a route the R4 projection does not support falls
    back to main's sampled trim polygons (owner decision 111).
    """

    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled

    return bool(trim_membership_enabled() or angular_patch_enabled())


def _rotate_about_axis(
    point: np.ndarray,
    origin: np.ndarray,
    direction: np.ndarray,
    angle: float,
) -> np.ndarray:
    """Rotate a point about an arbitrary axis (Rodrigues' formula)."""

    offset = np.asarray(point, dtype=float) - origin
    cosine = float(np.cos(angle))
    sine = float(np.sin(angle))
    return (
        origin
        + offset * cosine
        + np.cross(direction, offset) * sine
        + direction * float(direction @ offset) * (1.0 - cosine)
    )


def _records_equal(first: object, second: object) -> bool:
    """NumPy-safe equality for the small records captured by a delta journal."""

    if first is second:
        return True
    if isinstance(first, np.ndarray) or isinstance(second, np.ndarray):
        try:
            return bool(np.array_equal(first, second))
        except (TypeError, ValueError):
            return False
    if type(first) is not type(second):
        return False
    if is_dataclass(first) and not isinstance(first, type):
        return all(
            _records_equal(getattr(first, item.name), getattr(second, item.name))
            for item in fields(first)
        )
    if isinstance(first, Mapping):
        return (
            first.keys() == second.keys()  # type: ignore[union-attr]
            and all(_records_equal(first[key], second[key]) for key in first)  # type: ignore[index]
        )
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(  # type: ignore[arg-type]
            _records_equal(left, right)
            for left, right in zip(first, second)  # type: ignore[arg-type]
        )
    try:
        return bool(first == second)
    except (TypeError, ValueError):
        return False


def _transactional(method):
    """Join the current model transaction or create one for a public edit."""

    @wraps(method)
    def wrapped(self: "GeometryModel", *args, **kwargs):
        with self.transaction():
            return method(self, *args, **kwargs)

    return wrapped


class _ReadOnlySetMapping(Mapping):
    """Live mapping view whose set values cannot mutate owner state."""

    __slots__ = ("_source",)

    def __init__(self, source: Mapping[Hashable, Set[object]]) -> None:
        self._source = source

    def __getitem__(self, key: Hashable) -> frozenset[object]:
        return frozenset(self._source[key])

    def __iter__(self) -> Iterator[Hashable]:
        return iter(self._source)

    def __len__(self) -> int:
        return len(self._source)


_EPS_AREA = float(np.finfo(float).eps)


def _setup_slot_eligible(model, face, domain) -> bool:
    """Whether the freshly built ``domain`` of ``face`` may carry the model's angular setup proof slot.

    Deliberately narrow (the loop module checks every input again before it replays anything): exactly a
    ``GeometryModel`` with no open transaction and no change hook running, an exact ``Face`` of one loop of 4 to 6
    exact ``OrientedEdge`` uses (two ``Straight`` and two to four ``EllipticArc`` edges, no hole) on an exact
    ``Cylinder`` whose stored sweep is binary64 ``float`` or ``np.float64`` 2 pi. Only types, sizes and the plain
    ``_edges`` dictionary are read: no method of the model and no code of a foreign object runs."""

    if (type(model) is not GeometryModel or model._transaction_journal is not None or model._notifying_hooks is not False
            or type(model._material_domain_cache) is not dict or type(model._edges) is not dict
            or type(face) is not Face or type(face.surface) is not Cylinder or domain.support is not face.surface
            or (face.parameterization is not None and face.parameterization is not face.surface)
            or type(face.loop) is not tuple or type(face.holes) is not tuple
            or face.holes or not 4 <= len(face.loop) <= 6):
        return False
    sweep = domain.support.sweep_angle
    if (type(sweep) is not float and type(sweep) is not np.float64) or abs(float(sweep)) != math.tau:
        return False
    lines = arcs = 0
    for use in face.loop:
        if type(use) is not OrientedEdge or type(use.edge) is not int:
            return False
        edge = model._edges.get(use.edge)
        if type(edge) is not Edge:
            return False
        lines += type(edge.curve) is Straight
        arcs += type(edge.curve) is EllipticArc
    return lines == 2 and 2 <= arcs <= 4 and lines + arcs == len(face.loop)


class GeometryModel:
    """A container of vertices, edges and faces with persistent IDs."""

    def __init__(
        self,
        *,
        model_id: UUID | str | None = None,
        tolerance: TolerancePolicy = DEFAULT_TOLERANCE_POLICY,
    ) -> None:
        self._model_id = canonical_model_id(uuid4() if model_id is None else model_id)
        if not isinstance(tolerance, TolerancePolicy):
            raise TypeError("tolerance must be a TolerancePolicy")
        self._tolerance = tolerance
        self._revision = 0
        self._units = "m"
        self._local_origin = np.zeros(3, dtype=float)
        self._local_origin.flags.writeable = False
        self._coordinate_transform: np.ndarray | None = None
        self._crs_metadata = FrozenMetadata()

        # Private stores are the only mutation authority. Public access is a
        # live read-only view over immutable entity records.
        self._vertices: Dict[int, Vertex] = {}
        self._edges: Dict[int, Edge] = {}
        self._faces: Dict[int, Face] = {}
        self._solid_regions = {}
        self.solid_regions = MappingProxyType(self._solid_regions)
        self._interior_edges = {}
        self._interior_edges_view = MappingProxyType(self._interior_edges)
        self._interior_face_edges: Dict[int, Set[int]] = {}
        self.vertices: Mapping[int, Vertex] = MappingProxyType(self._vertices)
        self.edges: Mapping[int, Edge] = MappingProxyType(self._edges)
        self.faces: Mapping[int, Face] = MappingProxyType(self._faces)
        self._next_id: Dict[str, int] = {"vertex": 1, "edge": 1, "face": 1}
        self._arc_cache: Dict[int, Tuple[int, ArcFrame]] = {}
        self._edge_length_cache: Dict[int, Tuple[int, float]] = {}
        # (face ID, curve samples) -> (revision, Face, loops). Written only in
        # committed state; see ``face_trim_loops_uv``.
        self._trim_loops_cache: Dict[
            Tuple[int, int], Tuple[int, Face, Tuple[np.ndarray, ...]]
        ] = {}
        # face ID -> (revision, Face, sides, corners) of a topology Coons map;
        # same validity rule as ``_trim_loops_cache``.
        self._topology_corner_cache: Dict[int, Tuple[int, Face, Any, Any]] = {}
        # face ID -> (key, Face, MaterialDomain); see ``_material_domain``. The one other key, -1 (never a face
        # id), holds (revision, tolerance, Face, proof slot) of the last angular setup proof, so its entry is a
        # 4-tuple, not a 3-tuple.
        self._material_domain_cache: Dict[int, Tuple[Any, ...]] = {}
        # Exact edge-length tuple -> (lengths, total, cumulative) arrays.
        self._chain_arrays: Dict[
            Tuple[float, ...], Tuple[np.ndarray, float, np.ndarray]
        ] = {}
        self._entity_versions: Dict[EntityKey, int] = {}
        self._vertex_edges: Dict[int, Set[int]] = {}
        self._vertex_topology_edges: Dict[int, Set[int]] = {}
        self._vertex_control_edges: Dict[int, Set[int]] = {}
        self._edge_faces: Dict[int, Set[int]] = {}
        self._spatial_index = None
        self._parts: Dict[int, Part] = {}
        self._sheets: Dict[int, Sheet] = {}
        self._face_uses: Dict[int, FaceUse] = {}
        self._coedges: Dict[int, Coedge] = {}
        self._members: Dict[int, Member] = {}
        self._member_edge_uses: Dict[int, MemberEdgeUse] = {}
        self._attachments: Dict[int, Attachment] = {}
        self._junctions: Dict[int, Junction] = {}
        self.parts: Mapping[int, Part] = MappingProxyType(self._parts)
        self.sheets: Mapping[int, Sheet] = MappingProxyType(self._sheets)
        self.face_uses: Mapping[int, FaceUse] = MappingProxyType(self._face_uses)
        self.coedges: Mapping[int, Coedge] = MappingProxyType(self._coedges)
        self.members: Mapping[int, Member] = MappingProxyType(self._members)
        self.member_edge_uses: Mapping[int, MemberEdgeUse] = MappingProxyType(
            self._member_edge_uses
        )
        self.attachments: Mapping[int, Attachment] = MappingProxyType(
            self._attachments
        )
        self.junctions: Mapping[int, Junction] = MappingProxyType(self._junctions)
        self._next_structural_id: Dict[str, int] = {
            "part": 1,
            "sheet": 1,
            "face_use": 1,
            "coedge": 1,
            "member": 1,
            "member_edge_use": 1,
            "attachment": 1,
            "junction": 1,
        }
        self._edge_member_uses: Dict[int, Set[int]] = {}
        self._face_structural_uses: Dict[int, Set[int]] = {}
        self._edge_coedges: Dict[int, Set[int]] = {}
        self._sheet_attachments: Dict[int, Set[int]] = {}
        self._member_attachments: Dict[int, Set[int]] = {}
        self._target_attachments: Dict[EntityKey, Set[int]] = {}
        self._source_attachments: Dict[EntityKey, Set[int]] = {}
        self._member_junctions: Dict[int, Set[int]] = {}
        self._sheet_junctions: Dict[int, Set[int]] = {}
        self._attachment_junctions: Dict[int, Set[int]] = {}
        self._orientation_members: Dict[EntityKey, Set[int]] = {}
        self._construction_vertices: Dict[int, int | None] = {}
        # Owner decision 135: a split retires the replaced arc's authored via point
        # as a control (never deleted); vertex -> ids of the edges it controlled.
        # A construction-marked key is a via point split_edge itself created, mapped to
        # its arc. An empty value is an ended record (in memory only).
        self._retired_controls: Dict[int, Tuple[int, ...]] = {}
        self._structural_replacement_history: Dict[
            EntityKey, Tuple[EntityKey, ...]
        ] = {}
        self._transaction_journal: _TransactionJournal | None = None
        self._last_structural_validation_diagnostics = (
            StructuralValidationDiagnostics()
        )
        self._pending_structural_validation_diagnostics: (
            StructuralValidationDiagnostics | None
        ) = None
        self._notifying_hooks = False
        self._last_change_set = ChangeSet(0, 0)
        self._change_hooks: List[ChangeHook] = []
        # What each removed entity was replaced by, so attributes attached to
        # it can follow.  Splitting a line that carries a load must not throw
        # the load away.
        self._replacements: List[Tuple[EntityRef, Tuple[EntityRef, ...]]] = []
        self._replacement_history: Dict[EntityRef, Tuple[EntityRef, ...]] = {}
        self._groups: Dict[str, Set[EntityRef]] = {}
        self._tags: Dict[EntityRef, Set[str]] = {}
        self._group_view = _ReadOnlySetMapping(self._groups)
        self._tag_view = _ReadOnlySetMapping(self._tags)
        # Persistent design intent is separate from the materialized topology,
        # but travels with its owner so a geometry document cannot silently
        # lose its editable feature tree.
        self._features = FeatureHistory()
        self._features._bind_owner(self)  # noqa: SLF001

    @property
    def model_id(self) -> UUID:
        """Stable document identity; it cannot change while handles exist."""

        return self._model_id

    @property
    def revision(self) -> int:
        """Monotonic committed document revision."""

        return self._revision

    @property
    def tolerance(self) -> TolerancePolicy:
        return self._tolerance

    @property
    def units(self) -> str:
        return self._units

    @property
    def local_origin(self) -> np.ndarray:
        return self._local_origin

    @property
    def coordinate_transform(self) -> np.ndarray | None:
        return self._coordinate_transform

    @property
    def crs_metadata(self) -> FrozenMetadata:
        """Optional dependency-free coordinate reference system metadata."""

        return self._crs_metadata

    @property
    def construction_vertices(self) -> Mapping[int, int | None]:
        """Read-only mapping from construction vertex to optional owning part."""

        return MappingProxyType(self._construction_vertices)

    @property
    def retired_controls(self) -> Mapping[int, Tuple[int, ...]]:
        """Read-only: authored points whose arc-control role a split retired."""

        return MappingProxyType({
            vertex_id: edges for vertex_id, edges in self._retired_controls.items()
            if edges and vertex_id not in self._construction_vertices
        })

    @property
    def split_controls(self) -> Mapping[int, int]:
        """Read-only: via points that ``split_edge`` created, with the arc each controls."""

        return MappingProxyType({
            vertex_id: edges[0] for vertex_id, edges in self._retired_controls.items()
            if self._split_control_is_effective(vertex_id)
        })

    @property
    def last_structural_validation_diagnostics(
        self,
    ) -> StructuralValidationDiagnostics:
        """Work set used by the last successfully committed local validator."""

        return self._last_structural_validation_diagnostics

    @property
    def features(self) -> FeatureHistory:
        """Owner-bound persistent feature history."""

        return self._features

    def _install_feature_history(self, history: FeatureHistory) -> None:
        """Install decoded history on an unpublished/staged model."""

        if not isinstance(history, FeatureHistory):
            raise TypeError("features must be a FeatureHistory")
        history.validate()
        history._bind_owner(self)  # noqa: SLF001
        self._features = history

    def _feature_history_will_change(self, history: FeatureHistory) -> None:
        """Guard the start of one owner-aware history edit."""

        if history is not self._features:
            raise GeometryError("feature history is not owned by this model")
        if self._transaction_journal is not None:
            raise GeometryError("feature history cannot change inside a topology transaction")
        if self._notifying_hooks:
            raise GeometryError("change hooks are read-only observers")

    def _feature_history_did_change(self, history: FeatureHistory) -> None:
        """Publish one successfully validated feature-history edit."""

        if history is not self._features:
            raise GeometryError("feature history is not owned by this model")
        history.validate()
        revision_before = self._revision
        change_set = ChangeSet(
            revision_before,
            revision_before + 1,
            feature_history_changed=True,
        )
        announcement = _Announcement(self._change_hooks, change_set)
        self._revision = change_set.revision_after
        self._last_change_set = change_set
        try:
            announcement.send(self)
        except BaseException:
            announcement.finish(self)
            raise

    def set_document_settings(
        self,
        *,
        tolerance: TolerancePolicy | None = None,
        units: str | None = None,
        local_origin: Sequence[float] | None = None,
        coordinate_transform: object = _MISSING,
        crs_metadata: object = _MISSING,
    ) -> None:
        """Atomically update revisioned coordinate/tolerance document state."""

        if self._transaction_journal is not None or self._notifying_hooks:
            raise GeometryError("document settings cannot change during a transaction or hook")
        made_tolerance = self._tolerance if tolerance is None else tolerance
        if not isinstance(made_tolerance, TolerancePolicy):
            raise TypeError("tolerance must be a TolerancePolicy")
        made_units = self._units if units is None else str(units)
        if self.solid_regions and made_units != "m":
            raise GeometryError("solid regions require SI metres")
        if not made_units or "\x00" in made_units:
            raise GeometryError("units must be a non-empty string without NUL")
        made_origin = (
            self._local_origin
            if local_origin is None
            else np.asarray(local_origin, dtype=float)
        )
        if made_origin.shape != (3,) or not np.all(np.isfinite(made_origin)):
            raise GeometryError("local_origin must be a finite 3-vector")
        made_origin = np.array(made_origin, dtype=float, copy=True)
        made_origin.flags.writeable = False
        if coordinate_transform is _MISSING:
            made_transform = self._coordinate_transform
        elif coordinate_transform is None:
            made_transform = None
        else:
            made_transform = np.asarray(coordinate_transform, dtype=float)
            if (
                made_transform.shape != (4, 4)
                or not np.all(np.isfinite(made_transform))
                or not np.allclose(made_transform[3], (0.0, 0.0, 0.0, 1.0))
                or abs(float(np.linalg.det(made_transform[:3, :3])))
                <= np.finfo(float).eps
            ):
                raise GeometryError("coordinate_transform must be a finite invertible affine 4x4 matrix")
            made_transform = np.array(made_transform, dtype=float, copy=True)
            made_transform.flags.writeable = False
        if crs_metadata is _MISSING:
            made_crs = self._crs_metadata
        elif crs_metadata is None:
            made_crs = FrozenMetadata()
        elif isinstance(crs_metadata, Mapping):
            made_crs = FrozenMetadata(crs_metadata)
        else:
            raise GeometryError("crs_metadata must be a mapping or None")
        same_transform = (
            (made_transform is None and self._coordinate_transform is None)
            or (
                made_transform is not None
                and self._coordinate_transform is not None
                and np.array_equal(made_transform, self._coordinate_transform)
            )
        )
        if (
            made_tolerance == self._tolerance
            and made_units == self._units
            and np.array_equal(made_origin, self._local_origin)
            and same_transform
            and made_crs == self._crs_metadata
        ):
            return
        self._arc_cache.clear()
        self._edge_length_cache.clear()
        change_set = ChangeSet(
            self._revision,
            self._revision + 1,
            document_settings_changed=True,
        )
        announcement = _Announcement(self._change_hooks, change_set)
        # Assignments only from here to the hooks: no interrupt comes in between.
        self._tolerance = made_tolerance
        self._units = made_units
        self._local_origin = made_origin
        self._coordinate_transform = made_transform
        self._crs_metadata = made_crs
        self._spatial_index = None
        self._revision = change_set.revision_after
        self._last_change_set = change_set
        try:
            announcement.send(self)
        except BaseException:
            announcement.finish(self)
            raise

    @property
    def groups(self) -> Mapping[str, frozenset[EntityRef]]:
        """Live read-only semantic groups."""

        return self._group_view  # type: ignore[return-value]

    @property
    def tags(self) -> Mapping[EntityRef, frozenset[str]]:
        """Live read-only entity tags."""

        return self._tag_view  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # delta transactions and changed-region state
    # ------------------------------------------------------------------
    def transaction(self) -> TopologyTransaction:
        """Return a nested delta transaction context for public mutation."""

        return TopologyTransaction(self)

    def handle(self, kind: str, identifier: int) -> EntityHandle:
        """Return a model-bound public handle after local existence checking."""

        key = (validate_entity_kind(kind), validate_local_id(identifier))
        if not self._contains_entity(*key):
            raise GeometryError(f"no {kind} {identifier}")
        return EntityHandle(self.model_id, key[0], key[1])

    def _normalize_geometry_key(
        self,
        reference: EntityRef | EntityHandle | EntityKey | None,
        *,
        name: str,
    ) -> EntityKey | None:
        if reference is None:
            return None
        if isinstance(reference, EntityHandle):
            if reference.model_id != self.model_id:
                raise GeometryError(f"{name} belongs to another model")
            key = reference.key
        elif isinstance(reference, EntityRef):
            key = (reference.kind, reference.id)
        else:
            try:
                kind, identifier = reference
            except (TypeError, ValueError) as error:
                raise GeometryError(f"{name} must be an entity reference") from error
            key = (str(kind), validate_local_id(identifier, name=f"{name} ID"))
        if key[0] not in ("vertex", "edge", "face"):
            raise GeometryError(f"{name} must reference geometry")
        if not self._contains_entity(*key):
            raise GeometryError(f"{name} references missing {key[0]} {key[1]}")
        return key

    def resolve_handle(self, handle: EntityHandle) -> Resolution:
        """Resolve a public handle with an explicit status."""

        if not isinstance(handle, EntityHandle):
            raise TypeError("resolve_handle needs an EntityHandle")
        if handle.model_id != self.model_id:
            return Resolution.terminal(
                handle,
                ResolutionStatus.WRONG_MODEL,
                model_id=self.model_id,
                diagnostic="handle belongs to another geometry model",
            )
        if handle.kind in ("vertex", "edge", "face"):
            local = EntityRef(handle.kind, handle.id)  # type: ignore[arg-type]
            current = self.resolve_ref(local)
            if self._contains_entity(handle.kind, handle.id):
                return Resolution.active(handle)
            if current:
                return Resolution.replaced(
                    handle,
                    (
                        EntityHandle(self.model_id, item.kind, item.id)
                        for item in current
                    ),
                )
            if local in self._replacement_history:
                return Resolution.terminal(handle, ResolutionStatus.DELETED)
        elif self._contains_entity(handle.kind, handle.id):
            return Resolution.active(handle)
        elif (handle.kind, handle.id) in self._structural_replacement_history:
            descendants = self.resolve_structural_key((handle.kind, handle.id))
            if descendants:
                return Resolution.replaced(
                    handle,
                    (
                        EntityHandle(self.model_id, kind, identifier)
                        for kind, identifier in descendants
                    ),
                )
            return Resolution.terminal(handle, ResolutionStatus.DELETED)
        elif (
            handle.kind in self._next_structural_id
            and handle.id < self._next_structural_id[handle.kind]
        ):
            return Resolution.terminal(handle, ResolutionStatus.DELETED)
        return Resolution.terminal(handle, ResolutionStatus.UNKNOWN)

    def structural_replacement_history(
        self,
    ) -> Dict[EntityKey, Tuple[EntityKey, ...]]:
        return dict(self._structural_replacement_history)

    def resolve_structural_key(self, key: EntityKey) -> Tuple[EntityKey, ...]:
        """Resolve one structural key through explicit split/removal lineage."""

        kind = validate_entity_kind(key[0])
        identifier = validate_local_id(key[1])
        if kind not in self._next_structural_id:
            raise GeometryError("structural resolution needs a structural entity kind")
        pending = [(kind, identifier)]
        resolved: List[EntityKey] = []
        seen: Set[EntityKey] = set()
        while pending:
            current = pending.pop(0)
            if current in seen:
                continue
            seen.add(current)
            descendants = self._structural_replacement_history.get(current)
            if descendants is None:
                if self._contains_entity(*current):
                    resolved.append(current)
            else:
                pending.extend(descendants)
        return tuple(sorted(resolved))

    def _record_structural_replacement(
        self, old: EntityKey, descendants: Sequence[EntityKey]
    ) -> None:
        made = tuple(descendants)
        if old[0] not in self._next_structural_id:
            raise GeometryError("structural replacement requires a structural kind")
        if self._contains_entity(*old):
            raise GeometryError("cannot replace a surviving structural entity")
        if old in self._structural_replacement_history:
            raise GeometryError("structural replacement is already recorded")
        if any(item[0] != old[0] for item in made):
            raise GeometryError("structural replacement cannot change entity kind")
        if any(not self._contains_entity(*item) for item in made):
            raise GeometryError("structural replacement descendant is not active")
        self._capture_mapping(
            "structural_replacement",
            old,
            self._structural_replacement_history.get(old, _MISSING),
        )
        self._structural_replacement_history[old] = made
        assert self._transaction_journal is not None
        self._transaction_journal.member_changes.add(old)

    @property
    def last_change_set(self) -> ChangeSet:
        return self._last_change_set

    def add_change_hook(self, hook: ChangeHook) -> None:
        """Subscribe to committed changes without creating a package dependency."""

        if not callable(hook):
            raise TypeError("a change hook must be callable")
        if hook not in self._change_hooks:
            self._change_hooks.append(hook)


    def remove_change_hook(self, hook: ChangeHook) -> None:
        try:
            self._change_hooks.remove(hook)
        except ValueError:
            pass

    def _enter_transaction(self) -> None:
        if self._notifying_hooks:
            raise GeometryError("change hooks are read-only observers")
        journal = self._transaction_journal
        if journal is None:
            journal = _TransactionJournal(
                revision_before=self.revision,
                replacement_log_start=len(self._replacements),
                spatial_index_before=self._spatial_index,
                allocator_state_before=(dict(self._next_id),dict(self._next_structural_id)),
                published_before=(self._last_change_set,
                                  self._last_structural_validation_diagnostics),
            )
            self._transaction_journal = journal
        # A material domain still being built may read this edit's
        # intermediate state; see ``_material_domain``. So may a query
        # of an open transaction that an edit runs into (``_undisturbed``).
        self._material_domain_cache.clear()
        journal.depth += 1
        journal.entered += 1

    def _exit_transaction(self, error: BaseException | None) -> None:
        journal = self._transaction_journal
        if journal is None or journal.depth <= 0:
            raise RuntimeError("transaction exit without a matching entry")
        journal.depth -= 1
        if journal.depth:
            if error is not None:
                # The exception continues through the outer context, which
                # owns rollback.  No nested savepoint is implied.
                journal.failure = error
                return
            return
        try:
            failure = error if error is not None else journal.failure
            if failure is not None:
                self._rollback_transaction(journal)
                if error is None:
                    raise GeometryError(
                        "transaction cannot commit after a nested edit failed"
                    ) from failure
                return
            try:
                self._capture_direct_mutations(journal)
                # Every public edit, including a pure addition, must publish a
                # valid committed state.  Standalone vertices and edges are
                # valid neutral geometry; new faces additionally receive the
                # same changed-closure trim/surface checks as edited faces.
                validates_commit = bool(journal.entity_before) or bool(
                    journal.structural_before
                    or journal.group_changes
                    or journal.tag_changes
                    or journal.ownership_changes
                    or journal.member_changes
                    or journal.attachment_changes
                )
                validates_commit = validates_commit or any(
                    ns in ("solid_region", "interior_edge") for ns, _ in journal.mapping_before
                )
                if validates_commit:
                    from .solid_regions import validate_regions
                    counted = _budget_entry_count()
                    problems = (*self._validate_incremental(journal), *validate_regions(self))
                    if problems:
                        _flag_budget_refusal(counted, problems)
                        raise GeometryError("; ".join(problems))
                    self._validate_interior_edges()
                self._commit_transaction(journal)
            except BaseException:
                # The edit is published when the commit detaches the journal; the hooks run after that.
                # An interrupt raised there reaches the caller, but the published revision stays
                # (decision 235 (coordinator)).
                if self._transaction_journal is journal:
                    self._rollback_transaction(journal)
                else:
                    journal.announcement.finish(self)       # the hooks that have not heard of it yet
                raise
        finally:
            self._transaction_journal = None

    def _entity_store(self, kind: str) -> Dict[int, object]:
        try:
            return {
                "vertex": self._vertices,
                "edge": self._edges,
                "face": self._faces,
            }[kind]
        except KeyError:
            raise GeometryError(f"unknown entity kind {kind!r}") from None

    def _contains_entity(self, kind: str, identifier: int) -> bool:
        """Check one compact key without materializing the whole key set."""

        if kind in ("vertex", "edge", "face"):
            return int(identifier) in self._entity_store(kind)
        try:
            return int(identifier) in self._structural_store(kind)
        except KeyError:
            return False

    def _entity_bounds(self, key: EntityKey) -> tuple[float, ...] | None:
        kind, identifier = key
        if kind == "vertex":
            vertex = self._vertices.get(identifier)
            if vertex is None:
                return None
            point = np.asarray(vertex.position, dtype=float)
            return (*point, *point)
        if kind == "edge":
            edge = self._edges.get(identifier)
            if edge is None:
                return None
            if isinstance(edge.curve, Arc):
                frame = self._arc_frame(edge)
                angles = [0.0, frame.sweep]
                for coordinate in range(3):
                    phase = float(
                        np.arctan2(frame.e2[coordinate], frame.e1[coordinate])
                    )
                    for candidate in (phase, phase + np.pi):
                        if self._angle_on_arc_sweep(candidate, frame.sweep):
                            angles.append(candidate)
                samples = np.asarray(
                    [
                        frame.center
                        + frame.radius
                        * (
                            np.cos(angle) * frame.e1
                            + np.sin(angle) * frame.e2
                        )
                        for angle in angles
                    ]
                )
            elif isinstance(edge.curve, EXACT_CURVES):
                lower, upper = edge.curve.bounds()
                return (*lower, *upper)
            elif isinstance(edge.curve, Spline):
                # A Bezier curve is contained in the convex hull of its
                # control polygon, so this bound is analytic and conservative.
                samples = self._spline_points(edge)
            else:
                samples = np.asarray(
                    (
                        self._vertices[edge.start].position,
                        self._vertices[edge.end].position,
                    )
                )
            lower, upper = np.min(samples, axis=0), np.max(samples, axis=0)
            return (*lower, *upper)
        if kind == "face":
            return self.conservative_face_bounds(identifier)
        return None

    def conservative_face_bounds(self, face_id: int) -> tuple[float, ...] | None:
        """Return a conservative AABB for the authoritative physical face.

        Trim edges are always included.  Known support families add an
        analytical bound for their complete normalized patch, so a curved
        interior can never escape the maintained spatial index.  Optional
        meshing/display parameterization is deliberately ignored when it
        differs from the authoritative ``Face.surface``.
        """

        face = self._faces.get(int(face_id))
        if face is None:
            return None
        edge_bounds = [
            self._entity_bounds(("edge", item.edge))
            for loop in (face.loop,) + face.holes
            for item in loop
            if item.edge in self._edges
        ]
        bounds = [item for item in edge_bounds if item is not None]
        if not bounds:
            return None

        def add_points(points: Iterable[Sequence[float]]) -> None:
            array = np.asarray(tuple(points), dtype=float)
            if array.ndim != 2 or array.shape[1:] != (3,) or not np.all(np.isfinite(array)):
                raise GeometryError(f"face {face.id} support has invalid bound points")
            lower, upper = np.min(array, axis=0), np.max(array, axis=0)
            bounds.append((*lower, *upper))

        def add_box(lower: Sequence[float], upper: Sequence[float]) -> None:
            bounds.append((*tuple(lower), *tuple(upper)))

        support = face.support_surface
        from .nurbs import NurbsSurface
        from .nurbs_sweep_chart import has_sweep_chart, chart_model
        chart_owner = self
        if has_sweep_chart(face):
            chart_owner = chart_model(self, face.id)
            support = chart_owner.support
        if isinstance(support, Plane):
            add_points(
                support.evaluate(u, v)
                for u, v in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
            )
        elif isinstance(support, (Cylinder, Cone)):
            radial = support.radial_direction
            circumferential = support.circumferential_direction
            start = float(support.start_angle)
            sweep = float(support.sweep_angle)
            period = 2.0 * float(np.pi)
            angles = [start, start + sweep]

            def include(angle: float) -> None:
                if abs(sweep) >= period - self.tolerance.angular:
                    delta = (angle - start) % period
                elif sweep > 0.0:
                    delta = (angle - start) % period
                    if delta > sweep + self.tolerance.angular:
                        return
                else:
                    delta = -((start - angle) % period)
                    if delta < sweep - self.tolerance.angular:
                        return
                angles.append(start + delta)

            for axis in range(3):
                phase = float(np.arctan2(circumferential[axis], radial[axis]))
                include(phase)
                include(phase + float(np.pi))
            parameters = tuple((angle - start) / sweep for angle in angles)
            add_points(
                support.evaluate(parameter, v)
                for parameter in parameters
                for v in (0.0, 1.0)
            )
        elif isinstance(support, ExtrudedSurface):
            lower, upper = support.bounds()
            add_box(lower, upper)
        elif isinstance(support, NurbsSurface):
            # The chart box of the trim pcurves (their sound boxes, clipped to the
            # chart), enclosed by the support's exact sub-patch hull (A3a).
            from .surface_capabilities import capabilities
            from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
            curves = (chart_owner.edges[item.edge].curve for loop in (face.loop,) + face.holes for item in loop)
            curves = (curve.for_support(support) if isinstance(curve,NurbsSurfaceIntersectionCurve) else curve
                      for curve in curves)
            boxes = [curve.chart_bounds() if hasattr(curve, "chart_bounds") else curve.pcurve.bounds()
                     for curve in curves]                 # section edges: B1-P4c
            low = np.clip(np.min([box[0] for box in boxes], axis=0), 0.0, 1.0)
            high = np.clip(np.max([box[1] for box in boxes], axis=0), 0.0, 1.0)
            enclosure = capabilities(support).enclosure(((float(low[0]), float(high[0])),
                                                         (float(low[1]), float(high[1]))))
            add_box(enclosure.lower, enclosure.upper)
        elif isinstance(support, RuledSurface):
            add_points(np.vstack((support.first_boundary, support.second_boundary)))
        elif isinstance(support, CoonsSurface):
            if support.has_boundaries:
                assert (
                    support.bottom is not None
                    and support.right is not None
                    and support.top is not None
                    and support.left is not None
                )
                bottom_top = np.vstack((support.bottom, support.top))
                left_right = np.vstack((support.left, support.right))
                corners = np.asarray(
                    (
                        support.bottom[0], support.bottom[-1],
                        support.top[0], support.top[-1],
                    )
                )
                first_min, first_max = bottom_top.min(axis=0), bottom_top.max(axis=0)
                second_min, second_max = left_right.min(axis=0), left_right.max(axis=0)
                corner_min, corner_max = corners.min(axis=0), corners.max(axis=0)
            elif len(face.corners) == 4:
                sides = face.sides()

                def side_box(indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
                    selected = [
                        self._entity_bounds(("edge", oriented.edge))
                        for index in indices
                        for oriented in sides[index]
                    ]
                    array = np.asarray([value for value in selected if value is not None])
                    return array[:, :3].min(axis=0), array[:, 3:].max(axis=0)

                first_min, first_max = side_box((0, 2))
                second_min, second_max = side_box((1, 3))
                corner_points = np.asarray(
                    [self.vertex_position(value) for value in self.face_corner_vertices(face.id)]
                )
                corner_min, corner_max = corner_points.min(axis=0), corner_points.max(axis=0)
            else:
                raise GeometryError(
                    f"face {face.id} has an unbounded topology-backed Coons surface"
                )
            add_box(
                first_min + second_min - corner_max,
                first_max + second_max - corner_min,
            )

        array = np.asarray(bounds, dtype=float)
        lower = array[:, :3].min(axis=0)
        upper = array[:, 3:].max(axis=0)
        return (*lower, *upper)

    @staticmethod
    def _angle_on_arc_sweep(angle: float, sweep: float) -> bool:
        period = 2.0 * np.pi
        if sweep >= 0.0:
            delta = float(angle % period)
            return delta <= sweep + 1.0e-14
        delta = float((-angle) % period)
        return delta <= -sweep + 1.0e-14

    def _spatial(self):
        """Return the lazily materialized deterministic entity AABB tree."""

        if self._spatial_index is None:
            from .spatial import AABB, AABBTree

            items = []
            for key in sorted(self.entity_keys()):
                bounds = self._entity_bounds(key)
                if bounds is not None:
                    items.append((key, AABB(bounds[:3], bounds[3:])))
            self._spatial_index = AABBTree(
                items,
                fat_margin=float(self.tolerance.aabb_padding),
                relative_margin=self.tolerance.relative_length,
            )
        return self._spatial_index

    def spatial_candidates(
        self,
        lower: Sequence[float],
        upper: Sequence[float],
        *,
        kinds: Iterable[str] | None = None,
    ) -> tuple[EntityKey, ...]:
        """Return stable candidate keys intersecting a world-space box."""

        from .spatial import AABB

        allowed = None if kinds is None else frozenset(str(item) for item in kinds)
        region = AABB(tuple(lower), tuple(upper))
        journal = self._transaction_journal
        if journal is not None and journal.changed:
            # Queries made by a compound edit must observe provisional owner
            # writes.  Use a changed-key overlay on the committed tree: stale
            # hits are rechecked against current exact bounds and provisional
            # additions/moves are tested explicitly.  This remains O(log n+k+c)
            # for a local edit with c changed records.
            committed = set(self._spatial().query(region).keys)
            changed = set(journal.changed) | set(journal.spatial_updates)
            committed.difference_update(changed)
            for key in changed:
                bounds = self._entity_bounds(key)
                if bounds is not None and region.intersects(
                    AABB(bounds[:3], bounds[3:])
                ):
                    committed.add(key)
            made = tuple(sorted(committed))
        else:
            made = self._spatial().query(region).keys
        return tuple(
            key for key in made if allowed is None or key[0] in allowed
        )

    def _set_solid_region(self, region_id, record):
        self._capture_mapping("solid_region", region_id, self._solid_regions.get(region_id, _MISSING))
        if record is None:
            self._solid_regions.pop(region_id, None)
        else:
            self._solid_regions[region_id] = record

    @_transactional
    def add_solid_prism(self, profile, vector, *, offset=0, name=None):
        """Create a capped convex normal prism atomically, returning its UUID."""
        from .solid_regions import add_prism
        return add_prism(self, profile, vector, offset=offset, name=name)

    @_transactional
    def add_solid_box(self, lower, upper, *, name=None):
        """Create an axis-aligned closed box from strictly ordered SI bounds."""
        lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or np.any(hi <= lo):
            raise GeometryError("solid box requires finite strictly ordered 3D bounds")
        x,y,z = lo
        a,b,c = hi
        return self.add_solid_prism(((x,y,z),(a,y,z),(a,b,z),(x,b,z)), (0,0,c-z), name=name)

    def solid_region_snapshot(self, region_id):
        """Detach a validated immutable closed-region snapshot."""
        if self._transaction_journal is not None:
            raise GeometryError("solid snapshots require committed geometry")
        from .solid_regions import region_snapshot
        return region_snapshot(self, region_id)

    def validate_solid_region_snapshot(self, snapshot):
        """Refuse reuse after owner, revision or source content changes."""
        from .solid_regions import SolidRegionSnapshot
        if not isinstance(snapshot, SolidRegionSnapshot):
            raise GeometryError("expected a solid region snapshot")
        current = self.solid_region_snapshot(snapshot.region_id)
        if (snapshot.model_id, snapshot.revision, snapshot.source_signature) != (current.model_id, current.revision, current.source_signature):
            raise GeometryError("stale or foreign solid region snapshot")
        if (not np.array_equal(snapshot.coordinates, current.coordinates)
                or snapshot.face_loops != current.face_loops or snapshot.face_refs != current.face_refs
                or snapshot.face_groups != current.face_groups or snapshot.volume != current.volume
                or snapshot.bounds != current.bounds or snapshot.provenance != current.provenance
                or snapshot.schema_version != current.schema_version or snapshot.units != current.units
                or snapshot.geometry_class != current.geometry_class):
            raise GeometryError("solid snapshot content differs from its source")

    @_transactional
    def regenerate_solid_prism(self, region_id, profile, vector, *, offset=0):
        """Update a prism while preserving existing topology and selections."""
        from .solid_regions import regenerate_prism
        return regenerate_prism(self, region_id, profile, vector, offset=offset)

    @_transactional
    def set_solid_face_group(self, region_id, name, face_refs):
        """Bind a named selection of whole owner-bound region faces."""
        region = self.solid_regions.get(region_id)
        if region is None:
            raise GeometryError("unknown solid region")
        groups = dict(region.face_groups)
        groups[name] = tuple(face_refs)
        record = replace(region, face_groups=groups)
        if record != region:
            self._set_solid_region(region_id, record)

    def strict_audit(self, *, policy=None, qualification=None):
        """Run deterministic, fail-closed full-model qualification."""

        from .strict_audit import strict_audit

        return strict_audit(
            self, policy=policy, qualification=qualification
        )

    def audit(self, *, policy=None):
        """Run a complete-model audit (compatibility name for strict audit)."""

        return self.strict_audit(policy=policy)

    def audit_changed_region(
        self, change_set: ChangeSet, *, policy=None, qualification=None
    ):
        """Audit one committed changed region without claiming certification."""

        from .strict_audit import audit_changed_region

        return audit_changed_region(
            self,
            change_set,
            policy=policy,
            qualification=qualification,
        )

    def _capture_entity(self, kind: str, identifier: int) -> None:
        journal = self._transaction_journal
        if journal is None or journal.rolling_back:
            return
        key = (kind, int(identifier))
        if kind == "edge":
            self._capture_edge_caches(int(identifier))
        elif kind == "vertex":
            for edge_id in self._vertex_edges.get(int(identifier), ()):
                self._capture_edge_caches(edge_id)
        store = self._entity_store(kind)
        current = store.get(int(identifier), _MISSING)
        if key not in journal.entity_before:
            journal.bounds_before[key] = self._entity_bounds(key)
            journal.versions_before[key] = self._entity_versions.get(key, _MISSING)
            # The record itself, not a copy: records are frozen and an edit replaces them, while the arrays
            # of a deep copy can be written after a rollback.
            journal.capture_entity(key, current)
        else:
            journal.changed.add(key)
        journal.invalidated_caches.add(key)

    def _capture_edge_caches(self, edge_id: int) -> None:
        """Journal one derived-cache entry before a transaction changes it."""

        journal = self._transaction_journal
        if journal is None or journal.rolling_back:
            return
        edge_id = int(edge_id)
        journal.arc_cache_before.setdefault(
            edge_id, self._arc_cache.get(edge_id, _MISSING)
        )
        journal.edge_length_cache_before.setdefault(
            edge_id, self._edge_length_cache.get(edge_id, _MISSING)
        )

    def _detach_entity(self, kind: str, value: object) -> None:
        if kind == "edge":
            edge = value
            assert isinstance(edge, Edge)
            topological = {edge.start, edge.end}
            control = set(
                (edge.curve.via_vertex,)
                if isinstance(edge.curve, Arc)
                else edge.curve.control_vertices
                if isinstance(edge.curve, Spline)
                else ()
            )
            for vertex_id in topological | control:
                uses = self._vertex_edges.get(vertex_id)
                if uses is not None:
                    uses.discard(edge.id)
                    if not uses:
                        self._vertex_edges.pop(vertex_id, None)
            for mapping, vertices in (
                (self._vertex_topology_edges, topological),
                (self._vertex_control_edges, control),
            ):
                for vertex_id in vertices:
                    uses = mapping.get(vertex_id)
                    if uses is not None:
                        uses.discard(edge.id)
                        if not uses:
                            mapping.pop(vertex_id, None)
        elif kind == "face":
            face = value
            assert isinstance(face, Face)
            for edge_id in {item.edge for loop in (face.loop,) + face.holes for item in loop}:
                uses = self._edge_faces.get(edge_id)
                if uses is not None:
                    uses.discard(face.id)
                    if not uses:
                        self._edge_faces.pop(edge_id, None)

    def _attach_entity(self, kind: str, value: object) -> None:
        if kind == "edge":
            edge = value
            assert isinstance(edge, Edge)
            vertices = {edge.start, edge.end}
            control: Set[int] = set()
            if isinstance(edge.curve, Arc):
                control.add(edge.curve.via_vertex)
            elif isinstance(edge.curve, Spline):
                control.update(edge.curve.control_vertices)
            for vertex_id in vertices | control:
                self._vertex_edges.setdefault(vertex_id, set()).add(edge.id)
            for vertex_id in vertices:
                self._vertex_topology_edges.setdefault(vertex_id, set()).add(edge.id)
            for vertex_id in control:
                self._vertex_control_edges.setdefault(vertex_id, set()).add(edge.id)
        elif kind == "face":
            face = value
            assert isinstance(face, Face)
            for edge_id in {item.edge for loop in (face.loop,) + face.holes for item in loop}:
                self._edge_faces.setdefault(edge_id, set()).add(face.id)

    def _rebuild_incidence(self) -> None:
        """Rebuild reverse incidence after trusted document materialization."""

        self._vertex_edges.clear()
        self._vertex_topology_edges.clear()
        self._vertex_control_edges.clear()
        self._edge_faces.clear()
        for edge in self._edges.values():
            self._attach_entity("edge", edge)
        for face in self._faces.values():
            self._attach_entity("face", face)

    def _put_entity(self, kind: str, value: Vertex | Edge | Face) -> None:
        identifier = int(value.id)
        self._capture_entity(kind, identifier)
        if self._transaction_journal is not None:
            self._transaction_journal.owner_writes.add((kind, identifier))
        store = self._entity_store(kind)
        previous = store.get(identifier)
        if previous is not None:
            self._detach_entity(kind, previous)
        store[identifier] = value
        self._attach_entity(kind, value)
        if kind == "face" and isinstance(value, Face):
            self._synchronize_face_uses(value)
        key = (kind, identifier)
        self._entity_versions[key] = self._entity_versions.get(key, 0) + 1
        if kind == "vertex":
            for edge_id in self._vertex_edges.get(identifier, ()):
                self._arc_cache.pop(edge_id, None)
                self._edge_length_cache.pop(edge_id, None)
                if self._transaction_journal is not None:
                    self._transaction_journal.invalidated_caches.add(("edge", edge_id))
        elif kind == "edge":
            self._arc_cache.pop(identifier, None)
            self._edge_length_cache.pop(identifier, None)
            if self._retired_controls and isinstance(value, Edge):
                # Owner decision 135: any new use of a retired point ends its
                # retirement for good (fail closed: audited as a real vertex).
                for used in self._edge_vertex_ids(value):
                    record = self._retired_controls.get(used)
                    if record and not (
                        used in self._construction_vertices and record == (value.id,)
                    ):
                        self._drop_retired_control(used)

    def _edge_vertex_ids(self, edge: Edge) -> Tuple[int, ...]:
        used = [edge.start, edge.end]
        if isinstance(edge.curve, Arc):
            used.append(edge.curve.via_vertex)
        elif isinstance(edge.curve, Spline):
            used.extend(edge.curve.control_vertices)
        return tuple(int(v) for v in used)

    def _drop_retired_control(self, vertex_id: int) -> None:
        self._capture_mapping(
            "retired_control", vertex_id, self._retired_controls.get(vertex_id, _MISSING)
        )
        # kept as an empty (ended) record, so incremental audits revisit this vertex
        self._retired_controls[vertex_id] = ()
        if self._transaction_journal is not None:
            self._transaction_journal.ownership_changes.add(("vertex", vertex_id))

    def _retired_control_errors(self, vertex_id: int, *, geometric: bool = False) -> List[str]:
        errors: List[str] = []
        if vertex_id not in self.vertices:
            return [f"retired control references missing vertex {vertex_id}"]
        edges = self._retired_controls[vertex_id]
        if not edges:
            return []
        if vertex_id in self._construction_vertices:
            # a split-created control that no longer qualifies is inert; only a
            # document claiming one is rejected
            if geometric and not self._split_control_is_effective(vertex_id):
                return [f"split control vertex {vertex_id} is not the sole-use via of arc {edges}"]
            return []
        if not self._retired_control_is_clean(vertex_id):
            errors.append(
                f"retired control vertex {vertex_id} is used by an edge, attachment or orientation"
            )
        for other, other_edges in self._retired_controls.items():
            if (other != vertex_id and other not in self._construction_vertices
                    and set(other_edges) & set(edges)):
                errors.append(
                    f"retired control vertices {vertex_id} and {other} claim the same replaced edge"
                )
        if len(set(edges)) != len(edges):
            errors.append(f"retired control vertex {vertex_id} has invalid replaced edges")
        for edge_id in edges:
            if edge_id < 1 or edge_id in self.edges or edge_id >= self._next_id["edge"]:
                errors.append(
                    f"retired control vertex {vertex_id} names live or unallocated edge {edge_id}"
                )
            elif not self._replacement_history.get(EntityRef("edge", edge_id)):
                errors.append(
                    f"retired control vertex {vertex_id} names edge {edge_id} with no replacement record"
                )
            elif geometric:
                errors.extend(self._retired_provenance_errors(vertex_id, edge_id))
        return errors

    def _split_control_is_effective(self, vertex_id: int) -> bool:
        """A split-created via that still serves its own arc and nothing else."""

        record = self._retired_controls.get(vertex_id, ())
        if len(record) != 1 or vertex_id not in self._construction_vertices:
            return False
        edge = self.edges.get(record[0])
        if edge is None or not isinstance(edge.curve, Arc) or edge.curve.via_vertex != vertex_id:
            return False
        key = ("vertex", vertex_id)
        return not (
            self._vertex_topology_edges.get(vertex_id)
            or set(self._vertex_control_edges.get(vertex_id, ())) != {record[0]}
            or self._source_attachments.get(key)
            or self._target_attachments.get(key)
            or self._orientation_members.get(key)
        )

    def _adopt_split_control(
        self, source: "GeometryModel", source_vertex: int, vertex_id: int,
        edge_id_for: Callable[[int], int | None],
    ) -> None:
        """Carry a source model's split-created control record onto its copy."""

        if not source._retired_controls or not source._split_control_is_effective(source_vertex):
            return
        edge_id = edge_id_for(source._retired_controls[source_vertex][0])
        if edge_id is None:
            return
        self._capture_mapping(
            "retired_control", vertex_id, self._retired_controls.get(vertex_id, _MISSING)
        )
        self._retired_controls[vertex_id] = (int(edge_id),)

    def _retired_control_is_effective(self, vertex_id: int) -> bool:
        """Clean and still on the live arcs that replaced its edge (else inert, audited)."""

        if vertex_id in self._construction_vertices or not self._retired_control_is_clean(vertex_id):
            return False
        edges = self._retired_controls.get(vertex_id, ())
        return bool(edges) and all(
            not self._retired_provenance_errors(vertex_id, edge_id) for edge_id in edges
        )

    def _retired_provenance_errors(self, vertex_id: int, edge_id: int) -> List[str]:
        """The replaced edge must trace to live arcs that the retired point lies on."""

        if not self._replacement_history.get(EntityRef("edge", edge_id)):
            return [
                f"retired control vertex {vertex_id} names edge {edge_id} with no replacement record"
            ]
        leaves: List[int] = []
        stack = [EntityRef("edge", edge_id)]
        seen: Set[EntityRef] = set()
        while stack:
            ref = stack.pop()
            if ref in seen:
                continue
            seen.add(ref)
            if ref.id in self.edges and ref.kind == "edge":
                leaves.append(ref.id)
            else:
                stack.extend(self._replacement_history.get(ref, ()))
        if any(not isinstance(self.edges[leaf].curve, Arc) for leaf in leaves):
            return [
                f"retired control vertex {vertex_id} names edge {edge_id}, which was not an arc"
            ]
        if not leaves:
            return [
                f"retired control vertex {vertex_id}: no live arc remains from edge {edge_id}"
            ]
        position = self.vertex_position(vertex_id)
        for leaf in leaves:
            tolerance = self.tolerance.effective_length(self.edge_length(leaf))
            if self._point_within_bounded_arc(leaf, position, tolerance):
                return []
        return [
            f"retired control vertex {vertex_id} does not lie on the arcs that replaced edge {edge_id}"
        ]

    def _point_within_bounded_arc(
        self, edge_id: int, point: Sequence[float], tolerance: float
    ) -> bool:
        """Whether ``point`` is within ``tolerance`` of the arc through the stored points.

        Decided in exact rational arithmetic: a float circle loses the answer by
        cancellation on shallow arcs and tight tolerances.
        """

        def exact(values: Sequence[float]) -> Tuple[Fraction, ...]:
            return tuple(Fraction(float(value)) for value in values)

        def sub(x, y):
            return tuple(i - j for i, j in zip(x, y))

        def dot(x, y):
            return sum(i * j for i, j in zip(x, y))

        def cross(x, y):
            return (x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0])

        edge = self.edges[edge_id]
        start = exact(self.vertex_position(edge.start))
        via = exact(self.vertex_position(edge.curve.via_vertex))
        end = exact(self.vertex_position(edge.end))
        target = exact(point)
        limit = Fraction(float(tolerance)) ** 2
        for corner in (start, end):
            gap = sub(target, corner)
            if dot(gap, gap) <= limit:
                return True
        u, v = sub(via, start), sub(end, start)
        normal = cross(u, v)
        nn = dot(normal, normal)
        if not nn:
            return False
        uu, vv = dot(u, u), dot(v, v)
        to_center = tuple(
            value / (2 * nn)
            for value in cross(tuple(uu * j - vv * i for i, j in zip(u, v)), normal)
        )
        radial = sub(sub(target, start), to_center)
        axial = dot(radial, normal)
        radial = tuple(i - axial * j / nn for i, j in zip(radial, normal))
        radial_sq, radius_sq = dot(radial, radial), dot(to_center, to_center)
        if radial_sq:
            # is the nearest circle point on the via's side of the chord?
            alpha = dot(cross(v, to_center), normal)
            beta = dot(cross(v, radial), normal)
            scale = radius_sq / radial_sq
            if alpha <= 0 and beta <= 0:
                inside = True
            elif alpha > 0 and beta > 0:
                inside = False
            elif alpha <= 0:
                inside = beta * beta * scale <= alpha * alpha
            else:
                inside = beta * beta * scale >= alpha * alpha
            if not inside:
                return False  # the nearest arc point is an endpoint, rejected above
        # (sqrt(radial_sq) - sqrt(radius_sq))**2 <= remaining, without square roots
        remaining = limit - axial * axial / nn
        if remaining < 0:
            return False
        excess = radial_sq + radius_sq - remaining
        return excess <= 0 or excess * excess <= 4 * radial_sq * radius_sq

    def _retired_control_is_clean(self, vertex_id: int) -> bool:
        """A retired point stays retired only while nothing else uses it."""

        key = ("vertex", vertex_id)
        return not (
            self._vertex_edges.get(vertex_id)
            or self._source_attachments.get(key)
            or self._target_attachments.get(key)
            or self._orientation_members.get(key)
        )

    def _capture_direct_mutations(self, journal: _TransactionJournal) -> None:
        """Discover legacy direct field/store writes before commit.

        Core operations are migrating to ``_put_entity``.  During that
        migration, older qualified edit code still assigns dataclass fields
        directly.  Comparing the first-write baseline lets the transaction
        maintain incidence and rollback correctness without a full-model
        snapshot; only records already touched by the operation are checked.
        """

        for key, before in tuple(journal.entity_before.items()):
            if before is _MISSING or key in journal.owner_writes:
                continue
            after = self._entity_store(key[0]).get(key[1], _MISSING)
            if after is _MISSING:
                continue
            changed = not _records_equal(before, after)
            if changed:
                self._detach_entity(key[0], before)
                self._attach_entity(key[0], after)
                journal.changed.add(key)

    def _delete_entity(self, kind: str, identifier: int) -> object:
        store = self._entity_store(kind)
        try:
            previous = store[int(identifier)]
        except KeyError:
            raise GeometryError(f"no {kind} {identifier}") from None
        self._capture_entity(kind, int(identifier))
        if self._transaction_journal is not None:
            self._transaction_journal.owner_writes.add((kind, int(identifier)))
        self._detach_entity(kind, previous)
        del store[int(identifier)]
        key = (kind, int(identifier))
        self._entity_versions[key] = self._entity_versions.get(key, 0) + 1
        if kind == "edge":
            self._arc_cache.pop(int(identifier), None)
            self._edge_length_cache.pop(int(identifier), None)
        return previous

    def _set_entity_unjournalled(
        self, kind: str, identifier: int, value: object
    ) -> None:
        store = self._entity_store(kind)
        current = store.pop(identifier, None)
        if current is not None:
            self._detach_entity(kind, current)
        if value is not _MISSING:
            store[identifier] = value
            self._attach_entity(kind, value)
        if kind == "edge":
            self._arc_cache.pop(identifier, None)
            self._edge_length_cache.pop(identifier, None)

    def _capture_mapping(self, namespace: str, key: object, value: object) -> None:
        journal = self._transaction_journal
        if journal is not None and not journal.rolling_back:
            journal.capture_mapping(namespace, key, value)

    def _rollback_transaction(self, journal: _TransactionJournal) -> None:
        journal.rolling_back = True
        self._pending_structural_validation_diagnostics = None
        # Remove current changed records from dependency-rich to foundational
        # order, then reattach originals in the inverse order.
        for kind in ("face", "edge", "vertex"):
            for current_kind, identifier in sorted(journal.entity_before, reverse=True):
                if current_kind == kind:
                    self._set_entity_unjournalled(kind, identifier, _MISSING)
        for kind in ("vertex", "edge", "face"):
            for (current_kind, identifier), original in sorted(journal.entity_before.items()):
                if current_kind == kind and original is not _MISSING:
                    self._set_entity_unjournalled(kind, identifier, original)
        for key, original in journal.versions_before.items():
            if original is _MISSING:
                self._entity_versions.pop(key, None)
            else:
                self._entity_versions[key] = int(original)

        for (namespace, key), original in reversed(tuple(journal.mapping_before.items())):
            mapping = {
                "group": self._groups,
                "tag": self._tags,
                "replacement": self._replacement_history,
                "structural_replacement": self._structural_replacement_history,
                "construction_vertex": self._construction_vertices,
                "retired_control": self._retired_controls,
                "solid_region": self._solid_regions,
                "interior_edge": self._interior_edges,
            }.get(namespace)
            if mapping is None:
                continue
            if original is _MISSING:
                mapping.pop(key, None)
            else:
                if isinstance(original, (set, dict, list)):
                    original = deepcopy(original)
                mapping[key] = original
        for (kind, identifier), original in reversed(
            tuple(journal.structural_before.items())
        ):
            store = self._structural_store(kind)
            if original is _MISSING:
                store.pop(identifier, None)
            else:
                store[identifier] = original
        self._rebuild_member_incidence()
        self._rebuild_interior_incidence()
        del self._replacements[journal.replacement_log_start :]
        if journal.exact_allocator_rollback and journal.allocator_state_before is not None:
            self._next_id=dict(journal.allocator_state_before[0])
            self._next_structural_id=dict(journal.allocator_state_before[1])
        # Restore every cache entry that was invalidated or populated while
        # provisional geometry was live.  The maintained tree is not edited
        # before commit; restoring its original pointer also discards a tree
        # that may have been lazily materialized from provisional state.
        for edge_id, original in journal.arc_cache_before.items():
            if original is _MISSING:
                self._arc_cache.pop(edge_id, None)
            else:
                self._arc_cache[edge_id] = original  # type: ignore[assignment]
        for edge_id, original in journal.edge_length_cache_before.items():
            if original is _MISSING:
                self._edge_length_cache.pop(edge_id, None)
            else:
                self._edge_length_cache[edge_id] = original  # type: ignore[assignment]
        self._spatial_index = (
            None
            if journal.spatial_index_before is _MISSING
            else journal.spatial_index_before
        )
        self._last_change_set, self._last_structural_validation_diagnostics = journal.published_before
        # High-water marks deliberately remain at their highest allocation.
        self._revision = journal.revision_before
        journal.rolling_back = False

    def _validate_incremental(self, journal: _TransactionJournal) -> tuple[str, ...]:
        from .r4_trim_membership import stored_face_validation

        self._pending_structural_validation_diagnostics = (
            StructuralValidationDiagnostics()
        )
        keys = set(journal.changed) | set(journal.invalidated_caches)
        for kind, identifier in tuple(keys):
            if kind == "vertex":
                keys.update(("edge", edge) for edge in self._vertex_edges.get(identifier, ()))
            if kind == "edge":
                keys.update(("face", face) for face in self._edge_faces.get(identifier, ()))
        for kind, identifier in tuple(keys):
            if kind == "edge":
                keys.update(("face", face) for face in self._edge_faces.get(identifier, ()))

        errors: List[str] = []
        for kind, identifier in sorted(keys):
            if kind == "vertex":
                vertex = self._vertices.get(identifier)
                if vertex is not None and (
                    vertex.id != identifier
                    or np.asarray(vertex.position).shape != (3,)
                    or not np.all(np.isfinite(vertex.position))
                ):
                    errors.append(f"vertex {identifier} has invalid coordinates or identity")
            elif kind == "edge":
                edge = self._edges.get(identifier)
                if edge is None:
                    continue
                if edge.id != identifier:
                    errors.append(f"edge key {identifier} does not match ID {edge.id}")
                    continue
                if edge.start not in self._vertices or edge.end not in self._vertices:
                    errors.append(f"edge {identifier} references a missing endpoint")
                    continue
                if edge.start == edge.end:
                    errors.append(f"edge {identifier} has coincident topology endpoints")
                    continue
                start = self._vertices[edge.start].position
                end = self._vertices[edge.end].position
                length = float(np.linalg.norm(end - start))
                if length <= self.tolerance.effective_length(length):
                    errors.append(f"edge {identifier} has zero geometric length")
                    continue
                if isinstance(edge.curve, Arc):
                    if edge.curve.via_vertex not in self._vertices:
                        errors.append(f"arc edge {identifier} references a missing via vertex")
                    else:
                        try:
                            self._arc_frame(edge)
                        except (ValueError, GeometryError) as exc:
                            errors.append(f"arc edge {identifier} is invalid: {exc}")
                elif isinstance(edge.curve, EXACT_CURVES):
                    try:
                        expected = edge.curve.evaluate(np.asarray((0., 1.)))
                        scale = float(np.linalg.norm(expected[1]-expected[0]))
                        if np.any(np.linalg.norm(expected-(start, end), axis=1) > self.tolerance.effective_curve_fit_residual(scale)):
                            errors.append(f"analytic edge {identifier} endpoints disagree with its definition")
                    except GeometryError as exc:
                        errors.append(f"analytic edge {identifier} is invalid: {exc}")
                elif isinstance(edge.curve, Spline):
                    missing = [item for item in edge.curve.control_vertices if item not in self._vertices]
                    if missing:
                        errors.append(f"spline edge {identifier} has missing control vertices {missing}")
            elif kind == "face":
                face = self._faces.get(identifier)
                if face is None:
                    continue
                if face.id != identifier:
                    errors.append(f"face key {identifier} does not match ID {face.id}")
                    continue
                loops = (face.loop,) + face.holes
                for loop in loops:
                    if len(loop) < 3:
                        errors.append(f"face {identifier} has a loop with fewer than three edges")
                        continue
                    if any(item.edge not in self._edges for item in loop):
                        errors.append(f"face {identifier} references a missing edge")
                        continue
                    for current, following in zip(loop, loop[1:] + loop[:1]):
                        if self.oriented_end_vertex(current) != self.oriented_start_vertex(following):
                            errors.append(f"face {identifier} has a discontinuous loop")
                            break
                if not errors:
                    with stored_face_validation(self, identifier):
                        checks = FACE_CHECKS.get()
                        errors.extend(self._validate_face_geometry(identifier) if checks is None
                                      else checks.problems(self, identifier))

        for name in sorted(journal.group_changes):
            for reference in self._groups.get(name, ()):
                if not self._contains_entity(reference.kind, reference.id):
                    errors.append(f"group {name!r} references missing entity {reference}")
        for kind, identifier in sorted(journal.tag_changes):
            reference = EntityRef(kind, identifier)  # type: ignore[arg-type]
            if reference in self._tags and not self._contains_entity(kind, identifier):
                errors.append(f"tags reference missing entity {kind}{identifier}")
        structural_mapping_change = any(
            namespace in ("construction_vertex", "structural_replacement", "retired_control")
            for namespace, _key in journal.mapping_before
        )
        geometry_removal = any(
            self._entity_store(kind).get(identifier) is None
            for kind, identifier in journal.entity_before
        )
        if journal.structural_before or structural_mapping_change or geometry_removal:
            errors.extend(self._validate_structural_changed(journal))
        return tuple(dict.fromkeys(errors))

    def _commit_transaction(self, journal: _TransactionJournal) -> None:
        from .spatial import AABB

        added: List[EntityKey] = []
        removed: List[EntityKey] = []
        modified: List[EntityKey] = []
        aabbs: List[AABBChange] = []
        for key, before in sorted(journal.entity_before.items()):
            after = self._entity_store(key[0]).get(key[1], _MISSING)
            if before is _MISSING and after is not _MISSING:
                added.append(key)
            elif before is not _MISSING and after is _MISSING:
                removed.append(key)
            elif before is not _MISSING and after is not _MISSING:
                modified.append(key)
            before_bounds = journal.bounds_before.get(key)
            after_bounds = self._entity_bounds(key)
            if before_bounds != after_bounds:
                aabbs.append(AABBChange(key, before_bounds, after_bounds))

        spatial_updates: Set[EntityKey] = set(journal.spatial_updates)
        if self._spatial_index is not None:
            # The lazy tree may have been materialized from provisional state
            # by a read-your-writes query.  Reconcile every locally touched
            # geometry key, including net-zero add/remove or move/move-back
            # edits whose committed before/after bounds compare equal.
            reconcile = {
                *(change.entity for change in aabbs),
                *journal.changed,
                *journal.spatial_updates,
            }
            # The tree is edited in place: after a rollback from here on it is built again.
            journal.spatial_index_before = None
            for key in sorted(reconcile):
                after_bounds = self._entity_bounds(key)
                if after_bounds is None:
                    self._spatial_index.discard(key)
                else:
                    self._spatial_index.upsert(
                        key, AABB(after_bounds[:3], after_bounds[3:])
                    )
                spatial_updates.add(key)

        semantic_change = bool(
            any(ns in ("solid_region", "interior_edge") for ns, _ in journal.mapping_before)
            or journal.structural_before
            or journal.group_changes
            or journal.tag_changes
            or journal.ownership_changes
            or journal.member_changes
            or journal.attachment_changes
            or len(self._replacements) != journal.replacement_log_start
        )
        changed = bool(added or removed or modified or semantic_change)
        revision_after = self.revision + (1 if changed else 0)
        change_set = ChangeSet(
            revision_before=journal.revision_before,
            revision_after=revision_after,
            added=tuple(added),
            removed=tuple(removed),
            modified=tuple(modified),
            replacements=tuple(self._replacements[journal.replacement_log_start :]),
            ownership_changes=tuple(sorted(journal.ownership_changes)),
            member_changes=tuple(sorted(journal.member_changes)),
            attachment_changes=tuple(sorted(journal.attachment_changes)),
            group_changes=tuple(sorted(journal.group_changes)),
            tag_changes=tuple(sorted(journal.tag_changes)),
            affected_aabbs=tuple(aabbs),
            invalidated_caches=tuple(sorted(journal.invalidated_caches)),
            spatial_updates=tuple(sorted(spatial_updates)),
        )
        journal.announcement = _Announcement(self._change_hooks, change_set)
        self._revision = revision_after
        self._last_change_set = change_set
        if self._pending_structural_validation_diagnostics is not None:
            self._last_structural_validation_diagnostics = (
                self._pending_structural_validation_diagnostics
            )
        self._pending_structural_validation_diagnostics = None
        if changed:
            # Detach the committed journal before notifying downstream
            # observers.  Hooks are deliberately read-only: allowing one to
            # join the just-committed journal recursively corrupts revision
            # and ChangeSet boundaries.
            self._transaction_journal = None
            journal.announcement.send(self)

    # ------------------------------------------------------------------
    # replacement log
    # ------------------------------------------------------------------
    def begin_replacement_log(self) -> None:
        """Start recording what replaces what, for the duration of an edit."""

        self._replacements = []

    def replacement_log(self) -> List[Tuple[EntityRef, Tuple[EntityRef, ...]]]:
        """Entities removed during the current edit, and what took their place."""

        return list(self._replacements)

    def record_replacement(
        self, old: EntityRef, new: Sequence[EntityRef]
    ) -> None:
        """Note that one entity has been superseded, propagating its labels."""
        self._record_replacement(old, new)

    @_transactional
    def _record_replacement(
        self, old: EntityRef, new: Sequence[EntityRef], *, _propagate_labels: bool = True
    ) -> None:
        """Note that one entity has been superseded by others."""

        replacements = tuple(new)
        if (
            old.kind not in self._next_id
            or old.id <= 0
            or old.id >= self._next_id[old.kind]
        ):
            raise GeometryError(f"replacement history references missing entity {old}")
        if self._contains_entity(old.kind, old.id):
            raise GeometryError(
                f"cannot record replacement for surviving entity {old}"
            )
        if any(reference.kind not in self._next_id for reference in replacements):
            raise GeometryError("replacement history contains an invalid entity kind")
        if any(reference.kind != old.kind for reference in replacements):
            raise GeometryError("replacement history cannot change entity kind")
        if old in replacements:
            raise GeometryError("an entity cannot replace itself")
        if old in self._replacement_history:
            raise GeometryError(f"replacement history already exists for {old}")
        for reference in replacements:
            if reference.id <= 0 or reference.id >= self._next_id[reference.kind]:
                raise GeometryError(
                    f"replacement history references missing entity {reference}"
                )
            if (
                not self._contains_entity(reference.kind, reference.id)
                and reference not in self._replacement_history
            ):
                raise GeometryError(
                    f"replacement history has an unresolved descendant {reference}"
                )

        def reaches_old(reference: EntityRef, seen: Set[EntityRef]) -> bool:
            if reference == old:
                return True
            if reference in seen:
                return False
            seen.add(reference)
            return any(
                reaches_old(descendant, seen)
                for descendant in self._replacement_history.get(reference, ())
            )

        if any(reaches_old(reference, set()) for reference in replacements):
            raise GeometryError(f"replacement history contains a cycle at {old}")
        self._capture_mapping(
            "replacement",
            old,
            self._replacement_history.get(old, _MISSING),
        )
        self._replacements.append((old, replacements))
        self._replacement_history[old] = replacements
        if old.kind == "face":
            self._replace_structural_face_ownership(
                old.id,
                tuple(reference.id for reference in replacements),
            )
        if _propagate_labels:
            self._propagate_replacement_labels(((old, replacements),))

    def _propagate_replacement_labels(self, entries) -> None:
        """Update a local replacement batch with one pass over group membership."""
        replacements_by_old = dict(entries)
        old_refs = set(replacements_by_old)
        for name, members in self._groups.items():
            affected = old_refs.intersection(members)
            if affected:
                self._capture_mapping("group", name, set(members))
                assert self._transaction_journal is not None
                self._transaction_journal.group_changes.add(name)
                members.difference_update(affected)
                for old in affected:
                    members.update(replacements_by_old[old])
        for old, replacements in replacements_by_old.items():
            if old not in self._tags:
                continue
            inherited = set(self._tags[old])
            self._capture_mapping("tag", old, inherited)
            del self._tags[old]
            if not inherited:
                continue
            if self._transaction_journal is not None:
                self._transaction_journal.tag_changes.add((old.kind, old.id))
            for replacement in replacements:
                existing = self._tags.get(replacement, set())
                if inherited.issubset(existing):
                    continue
                self._capture_mapping(
                    "tag", replacement,
                    set(existing) if replacement in self._tags else _MISSING,
                )
                self._tags.setdefault(replacement, set()).update(inherited)
                if self._transaction_journal is not None:
                    self._transaction_journal.tag_changes.add((replacement.kind, replacement.id))

    @_transactional
    def record_replacements_atomic(
        self,
        entries: Iterable[Tuple[EntityRef, Sequence[EntityRef]]],
    ) -> None:
        """Append a complete replacement graph atomically.

        Regeneration may need to reconnect a retained historical graph and a
        set of old-materialization to new-materialization transitions in one
        operation.  Adding those arcs one at a time can temporarily leave a
        descendant unresolved even though the final batch is valid, so this
        method validates and commits the combined graph as a unit.
        """

        normalized: List[Tuple[EntityRef, Tuple[EntityRef, ...]]] = []
        supplied: Dict[EntityRef, Tuple[EntityRef, ...]] = {}
        for old, descendants in entries:
            made = tuple(descendants)
            previous = supplied.get(old)
            if previous is not None and previous != made:
                raise GeometryError(f"conflicting replacement entries for {old}")
            supplied[old] = made
        for old, descendants in supplied.items():
            current = self._replacement_history.get(old)
            if current is not None:
                if current != descendants:
                    raise GeometryError(
                        f"replacement history already exists for {old}"
                    )
                continue
            if self._contains_entity(old.kind, old.id):
                raise GeometryError(
                    f"cannot record replacement for surviving entity {old}"
                )
            if (
                old.kind not in self._next_id
                or old.id <= 0
                or old.id >= self._next_id[old.kind]
            ):
                raise GeometryError(
                    f"replacement history references missing entity {old}"
                )
            if any(item.kind != old.kind for item in descendants):
                raise GeometryError("replacement history cannot change entity kind")
            if old in descendants:
                raise GeometryError("an entity cannot replace itself")
            normalized.append((old, descendants))

        previous_history = dict(self._replacement_history)
        previous_log = list(self._replacements)
        previous_groups = {
            name: set(items) for name, items in self._groups.items()
        }
        previous_tags = {
            reference: set(values) for reference, values in self._tags.items()
        }
        try:
            for old, _descendants in normalized:
                self._capture_mapping(
                    "replacement",
                    old,
                    self._replacement_history.get(old, _MISSING),
                )
            self._replacement_history.update(normalized)
            errors = self._validate_replacement_history()
            if errors:
                raise GeometryError("; ".join(errors))
            for old, _descendants in normalized:
                if old.kind == "face" and self._face_structural_uses.get(old.id):
                    resolved = tuple(
                        reference.id
                        for reference in self.resolve_ref(old)
                        if reference.kind == "face"
                    )
                    self._replace_structural_face_ownership(old.id, resolved)
            for old, descendants in normalized:
                self._replacements.append((old, descendants))
            self._propagate_replacement_labels(
                (old, self.resolve_ref(old)) for old, _descendants in normalized
            )
        except Exception:
            self._replacement_history = previous_history
            self._replacements = previous_log
            self._groups.clear()
            self._groups.update(previous_groups)
            self._tags.clear()
            self._tags.update(previous_tags)
            raise

    def replacement_history(self) -> Dict[EntityRef, Tuple[EntityRef, ...]]:
        """Complete supersession map retained across edit transactions."""

        return dict(self._replacement_history)

    def resolve_ref(self, reference: EntityRef) -> Tuple[EntityRef, ...]:
        """Resolve a stale reference to its current surviving descendants."""

        pending = [reference]
        resolved: List[EntityRef] = []
        seen: Set[EntityRef] = set()
        while pending:
            current = pending.pop(0)
            if current in seen:
                continue
            seen.add(current)
            replacements = self._replacement_history.get(current)
            if replacements is None:
                if self._contains_entity(current.kind, current.id):
                    resolved.append(current)
            else:
                pending.extend(replacements)
        return tuple(resolved)

    @_transactional
    def add_to_group(self, name: str, references: Iterable[EntityRef]) -> None:
        """Add checked entities to a persistent semantic group."""

        key = str(name)
        self._capture_mapping(
            "group", key, set(self._groups[key]) if key in self._groups else _MISSING
        )
        group = self._groups.setdefault(key, set())
        for reference in references:
            self.entity_ref(reference.kind, reference.id)
            group.add(reference)
        if self._transaction_journal is not None:
            self._transaction_journal.group_changes.add(key)

    @_transactional
    def remove_group(self, name: str) -> None:
        """Remove a semantic group without exposing its mutable backing set."""

        key = str(name)
        if key not in self._groups:
            return
        self._capture_mapping("group", key, set(self._groups[key]))
        self._groups.pop(key)
        assert self._transaction_journal is not None
        self._transaction_journal.group_changes.add(key)

    @_transactional
    def untag(self, reference: EntityRef, *values: str) -> None:
        """Remove selected tags, or every tag when no values are supplied."""

        current = self._tags.get(reference)
        if current is None:
            return
        self._capture_mapping("tag", reference, set(current))
        if values:
            current.difference_update(str(value) for value in values)
            if not current:
                self._tags.pop(reference, None)
        else:
            self._tags.pop(reference, None)
        assert self._transaction_journal is not None
        self._transaction_journal.tag_changes.add((reference.kind, reference.id))

    def group(self, name: str, *, resolve: bool = True) -> Tuple[EntityRef, ...]:
        members = self._groups.get(str(name), set())
        if not resolve:
            return tuple(sorted(members, key=lambda ref: (ref.kind, ref.id)))
        current = {item for member in members for item in self.resolve_ref(member)}
        return tuple(sorted(current, key=lambda ref: (ref.kind, ref.id)))

    @_transactional
    def tag(self, reference: EntityRef, *values: str) -> None:
        self.entity_ref(reference.kind, reference.id)
        self._capture_mapping(
            "tag",
            reference,
            set(self._tags[reference]) if reference in self._tags else _MISSING,
        )
        self._tags.setdefault(reference, set()).update(str(value) for value in values)
        if self._transaction_journal is not None:
            self._transaction_journal.tag_changes.add((reference.kind, reference.id))

    def tags_for(self, reference: EntityRef) -> Tuple[str, ...]:
        return tuple(sorted(self._tags.get(reference, set())))

    # ------------------------------------------------------------------
    # identity
    # ------------------------------------------------------------------
    def _allocate(self, kind: str) -> int:
        entity_id = self._next_id[kind]
        store = {"vertex": self.vertices, "edge": self.edges, "face": self.faces}[kind]
        if entity_id in store:
            raise GeometryError(
                f"{kind} ID {entity_id} is already in use; the ID counter and "
                "the model have gone out of step"
            )
        self._next_id[kind] = entity_id + 1
        return entity_id

    def id_state(self) -> Dict[str, int]:
        """Return allocator high-water marks; gaps are intentional and valid."""

        return dict(self._next_id)

    def restore_id_state(self, state: Mapping[str, int]) -> None:
        """Raise allocator floors without permitting public identity rewind.

        The historical method name is retained for schema-1/2 loaders.  It no
        longer means that public undo may reuse a committed identifier.
        """

        normalized: Dict[str, int] = {}
        for kind in ("vertex", "edge", "face"):
            if kind not in state:
                raise GeometryError(f"missing {kind} ID counter")
            value = int(state[kind])
            if value < self._next_id[kind]:
                raise GeometryError(
                    f"cannot rewind committed {kind} ID high-water mark"
                )
            normalized[kind] = value
        self._next_id.update(normalized)

    def reserve_id_state(self, state: Mapping[str, int]) -> None:
        """Raise allocator floors without ever moving a counter backwards."""

        for kind in ("vertex", "edge", "face"):
            if kind not in state:
                raise GeometryError(f"missing {kind} ID counter")
            value = int(state[kind])
            if value < 1:
                raise GeometryError(f"{kind} ID counter must be positive")
            self._next_id[kind] = max(self._next_id[kind], value)

    def topology_snapshot(self) -> Dict[str, object]:
        """Return an explicit, expensive compatibility snapshot for undo.

        New kernel edits use delta transactions. This full-model form remains
        temporarily for feature/history compatibility while those callers
        migrate.
        """

        return {
            "vertices": dict(self.vertices),
            "edges": dict(self.edges),
            "faces": dict(self.faces),
            "vertex_state": {
                vertex_id: vertex.position.copy()
                for vertex_id, vertex in self.vertices.items()
            },
            "edge_state": {
                edge_id: (edge.start, edge.end, edge.curve)
                for edge_id, edge in self.edges.items()
            },
            "face_state": {
                face_id: (
                    face.loop,
                    face.corners,
                    deepcopy(face.metadata),
                    face.holes,
                    deepcopy(face.surface),
                    deepcopy(face.parameterization),
                )
                for face_id, face in self.faces.items()
            },
            "ids": dict(self._next_id),
            "groups": {name: set(members) for name, members in self.groups.items()},
            "tags": {reference: set(values) for reference, values in self.tags.items()},
            "replacement_history": dict(self._replacement_history),
            "structural_replacement_history": dict(
                self._structural_replacement_history
            ),
            "construction_vertices": dict(self._construction_vertices),
            **({"retired_controls": dict(self._retired_controls)} if self._retired_controls else {}),
            "replacements": list(self._replacements),
            "structural": {
                "parts": dict(self.parts),
                "sheets": dict(self.sheets),
                "face_uses": dict(self.face_uses),
                "coedges": dict(self.coedges),
                "members": dict(self.members),
                "member_edge_uses": dict(self.member_edge_uses),
                "attachments": dict(self.attachments),
                "junctions": dict(self.junctions),
            },
            "structural_ids": dict(self._next_structural_id),
            "solid_regions": dict(self.solid_regions),
            **({"interior_edges": dict(self.interior_edges)} if self.interior_edges else {}),
        }

    def design_snapshot(self) -> Dict[str, object]:
        """Snapshot topology and persistent feature definitions for undo."""

        return {
            "topology": self.topology_snapshot(),
            "features": self.features.snapshot(),
        }

    def restore_topology(self, snapshot: Mapping[str, object]) -> None:
        """Atomically restore a compatibility snapshot and publish the change.

        Decoding happens in an unpublished staging model.  A malformed or
        stale snapshot therefore cannot partially clear the live topology.
        Allocator high-water marks remain monotonic, even when the snapshot is
        older than the current model.
        """

        if self._transaction_journal is not None or self._notifying_hooks:
            raise GeometryError(
                "topology snapshots cannot be restored inside a transaction or change hook"
            )
        previous_replacements = dict(self._replacement_history)
        candidate = GeometryModel(model_id=self.model_id, tolerance=self.tolerance)
        candidate._next_id.update(self._next_id)
        candidate._next_structural_id.update(self._next_structural_id)
        try:
            candidate._restore_topology_unchecked(snapshot)
        except GeometryError:
            raise
        except (KeyError, TypeError, ValueError) as error:
            raise GeometryError(f"invalid topology snapshot: {error}") from error
        if candidate.solid_regions and self._units != "m":
            raise GeometryError("solid regions require SI metres; cannot restore them into a "
                                f"{self._units!r} document")
        from .solid_regions import validate_regions
        from .r4_trim_membership import persisting_document
        with persisting_document(candidate):
            problems = (*candidate.validate_topology(), *candidate._validate_structural(), *validate_regions(candidate))
        if problems:
            raise GeometryError("invalid topology snapshot: " + "; ".join(problems))

        geometry_kinds = ("vertex", "edge", "face")
        old_records = {
            (kind, identifier): value
            for kind in geometry_kinds
            for identifier, value in self._entity_store(kind).items()
        }
        new_records = {
            (kind, identifier): value
            for kind in geometry_kinds
            for identifier, value in candidate._entity_store(kind).items()
        }
        old_keys, new_keys = set(old_records), set(new_records)
        added = tuple(sorted(new_keys - old_keys))
        removed = tuple(sorted(old_keys - new_keys))
        modified = tuple(
            sorted(
                key
                for key in old_keys & new_keys
                if not _records_equal(old_records[key], new_records[key])
            )
        )
        changed_geometry = set(added) | set(removed) | set(modified)
        bounds_before = {
            key: self._entity_bounds(key) for key in changed_geometry
        }

        structural_changes: Dict[str, Set[EntityKey]] = {
            "ownership": set(),
            "member": set(),
            "attachment": set(),
        }
        for kind in self._next_structural_id:
            before = self._structural_store(kind)
            after = candidate._structural_store(kind)
            category = (
                "member"
                if kind in ("member", "member_edge_use")
                else "attachment"
                if kind == "attachment"
                else "ownership"
            )
            for identifier in set(before) | set(after):
                if (
                    identifier not in before
                    or identifier not in after
                    or not _records_equal(before[identifier], after[identifier])
                ):
                    structural_changes[category].add((kind, identifier))
        for vertex_id in (
            set(self._construction_vertices) | set(candidate._construction_vertices)
        ):
            if self._construction_vertices.get(vertex_id, _MISSING) != candidate._construction_vertices.get(vertex_id, _MISSING):
                structural_changes["ownership"].add(("vertex", vertex_id))
        for vertex_id in set(self._retired_controls) | set(candidate._retired_controls):
            if self._retired_controls.get(vertex_id, _MISSING) != candidate._retired_controls.get(vertex_id, _MISSING):
                structural_changes["ownership"].add(("vertex", vertex_id))
        for key in (
            set(self._structural_replacement_history)
            | set(candidate._structural_replacement_history)
        ):
            if self._structural_replacement_history.get(key) != candidate._structural_replacement_history.get(key):
                structural_changes["member"].add(key)

        group_changes = tuple(
            sorted(
                name
                for name in set(self._groups) | set(candidate._groups)
                if self._groups.get(name) != candidate._groups.get(name)
            )
        )
        tag_changes = tuple(
            sorted(
                ((reference.kind, reference.id) for reference in set(self._tags) | set(candidate._tags)
                 if self._tags.get(reference) != candidate._tags.get(reference)),
            )
        )
        semantic_change = bool(
            structural_changes["ownership"]
            or structural_changes["member"]
            or structural_changes["attachment"]
            or group_changes
            or tag_changes
            or self._replacement_history != candidate._replacement_history
            or self._structural_replacement_history
            != candidate._structural_replacement_history
            or self._solid_regions != candidate._solid_regions
            or self._interior_edges != candidate._interior_edges
            or self._construction_vertices != candidate._construction_vertices
            or self._retired_controls != candidate._retired_controls
        )
        if not changed_geometry and not semantic_change:
            return

        revision_before = self.revision
        versions = {key: self._entity_versions.get(key, 0) + 1 for key in changed_geometry}

        def install():
            """Take over the candidate; it can be repeated when an interrupt has cut it short."""
            for kind in geometry_kinds:
                destination = self._entity_store(kind)
                destination.clear()
                destination.update(candidate._entity_store(kind))
            for kind in self._next_structural_id:
                destination = self._structural_store(kind)
                destination.clear()
                destination.update(candidate._structural_store(kind))
            self._groups.clear()
            self._groups.update(candidate._groups)
            self._tags.clear()
            self._tags.update(candidate._tags)
            self._replacement_history = dict(candidate._replacement_history)
            self._structural_replacement_history = dict(
                candidate._structural_replacement_history
            )
            self._solid_regions.clear()
            self._solid_regions.update(candidate._solid_regions)
            self._interior_edges.clear()
            self._interior_edges.update(candidate._interior_edges)
            self._rebuild_interior_incidence()
            self._construction_vertices = dict(candidate._construction_vertices)
            self._retired_controls = dict(candidate._retired_controls)
            self._replacements = list(candidate._replacements)
            self._next_id.update(candidate._next_id)
            self._next_structural_id.update(candidate._next_structural_id)
            self._rebuild_incidence()
            self._rebuild_structural_incidence()
            self._arc_cache.clear()
            self._edge_length_cache.clear()
            self._spatial_index = None
            self._entity_versions.update(versions)

            aabbs = []
            for key in sorted(changed_geometry):
                before = bounds_before[key]
                after = self._entity_bounds(key)
                if before != after:
                    aabbs.append(AABBChange(key, before, after))
            change_set = ChangeSet(
                revision_before,
                revision_before + 1,
                added=added,
                removed=removed,
                modified=modified,
                replacements=tuple(sorted(
                    ((old, descendants) for old, descendants in self._replacement_history.items()
                     if previous_replacements.get(old) != descendants),
                    key=lambda item: (item[0].kind, item[0].id),
                )),
                ownership_changes=tuple(sorted(structural_changes["ownership"])),
                member_changes=tuple(sorted(structural_changes["member"])),
                attachment_changes=tuple(sorted(structural_changes["attachment"])),
                group_changes=group_changes,
                tag_changes=tag_changes,
                affected_aabbs=tuple(aabbs),
                invalidated_caches=tuple(sorted(changed_geometry)),
                spatial_updates=tuple(sorted(changed_geometry)),
            )
            announcement = _Announcement(self._change_hooks, change_set)
            self._revision = change_set.revision_after
            self._last_change_set = change_set
            return announcement

        announcement = None
        try:
            announcement = install()
            announcement.send(self)
        except BaseException as error:
            if announcement is None and not isinstance(error, Exception):
                announcement = install()
            if announcement is not None:
                announcement.finish(self)
            raise

    def _restore_topology_unchecked(self, snapshot: Mapping[str, object]) -> None:
        """Decode into an unpublished staging model."""

        self._solid_regions.clear()
        self._solid_regions.update({key: region.rebound(self.model_id) for key, region in snapshot.get("solid_regions", {}).items()})
        self._interior_edges.clear()
        self._interior_edges.update(snapshot.get("interior_edges", {}))
        self._rebuild_interior_incidence()
        vertex_state = snapshot.get("vertex_state", {})
        self._vertices.clear()
        for vertex_id, vertex in snapshot["vertices"].items():  # type: ignore[union-attr]
            position = vertex_state.get(vertex_id, vertex.position)  # type: ignore[union-attr]
            self._vertices[int(vertex_id)] = replace(vertex, position=position)
        edge_state = snapshot.get("edge_state", {})
        self._edges.clear()
        for edge_id, edge in snapshot["edges"].items():  # type: ignore[union-attr]
            start, end, curve = edge_state.get(  # type: ignore[union-attr]
                edge_id, (edge.start, edge.end, edge.curve)
            )
            self._edges[int(edge_id)] = replace(
                edge, start=start, end=end, curve=deepcopy(curve)
            )
        face_state = snapshot.get("face_state", {})
        self._faces.clear()
        for face_id, face in snapshot["faces"].items():  # type: ignore[union-attr]
            state = face_state.get(  # type: ignore[union-attr]
                face_id,
                (
                    face.loop,
                    face.corners,
                    face.metadata,
                    face.holes,
                    face.surface,
                    face.parameterization,
                ),
            )
            if len(state) == 5:
                loop, corners, metadata, holes, surface = state
                parameterization = face.parameterization
            elif len(state) == 6:
                loop, corners, metadata, holes, surface, parameterization = state
            else:
                raise GeometryError("face snapshot state must contain five or six fields")
            self._faces[int(face_id)] = replace(
                face,
                loop=loop,
                corners=corners,
                metadata=metadata,
                holes=holes,
                surface=_surface_copy(surface),
                parameterization=_surface_copy(parameterization),
            )
        saved_ids = dict(snapshot["ids"])  # type: ignore[arg-type]
        for kind in self._next_id:
            self._next_id[kind] = max(self._next_id[kind], int(saved_ids[kind]))
        self._groups.clear()
        self._groups.update(
            {name: set(members) for name, members in snapshot.get("groups", {}).items()}  # type: ignore[union-attr]
        )
        self._tags.clear()
        self._tags.update(
            {reference: set(values) for reference, values in snapshot.get("tags", {}).items()}  # type: ignore[union-attr]
        )
        self._replacement_history = dict(snapshot.get("replacement_history", {}))  # type: ignore[arg-type]
        self._structural_replacement_history = dict(  # type: ignore[arg-type]
            snapshot.get("structural_replacement_history", {})
        )
        self._construction_vertices = dict(  # type: ignore[arg-type]
            snapshot.get("construction_vertices", {})
        )
        def _integral(value: object) -> int:
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise GeometryError(f"retired control id {value!r} is not an integer")
            return int(value)

        self._retired_controls = {
            _integral(vertex): tuple(_integral(edge) for edge in edges)
            for vertex, edges in dict(snapshot.get("retired_controls", {})).items()  # type: ignore[arg-type]
        }
        self._replacements = list(snapshot.get("replacements", []))  # type: ignore[arg-type]
        structural = snapshot.get("structural", {})
        if isinstance(structural, Mapping):
            for name, store in (
                ("parts", self._parts),
                ("sheets", self._sheets),
                ("face_uses", self._face_uses),
                ("coedges", self._coedges),
                ("members", self._members),
                ("member_edge_uses", self._member_edge_uses),
                ("attachments", self._attachments),
                ("junctions", self._junctions),
            ):
                store.clear()
                store.update(structural.get(name, {}))  # type: ignore[arg-type]
        saved_structural_ids = snapshot.get("structural_ids", {})
        if isinstance(saved_structural_ids, Mapping):
            for kind in self._next_structural_id:
                if kind in saved_structural_ids:
                    self._next_structural_id[kind] = max(
                        self._next_structural_id[kind],
                        int(saved_structural_ids[kind]),
                    )
        self._arc_cache.clear()
        self._edge_length_cache.clear()
        self._rebuild_incidence()
        self._rebuild_member_incidence()
        self._spatial_index = None

    def restore_design(self, snapshot: Mapping[str, object]) -> None:
        """Restore topology and feature intent as one staged publication."""

        if self._transaction_journal is not None or self._notifying_hooks:
            raise GeometryError(
                "design snapshots cannot be restored inside a transaction or change hook"
            )
        if not isinstance(snapshot, Mapping):
            raise GeometryError("design snapshot must be a mapping")
        try:
            topology = snapshot["topology"]
            feature_snapshot = snapshot["features"]
        except KeyError as error:
            raise GeometryError(f"design snapshot is missing {error.args[0]!r}") from error
        if not isinstance(topology, Mapping) or not isinstance(feature_snapshot, Mapping):
            raise GeometryError("design snapshot topology/features must be mappings")

        staged_features = FeatureHistory()
        try:
            # restore already validates the detached candidate before return.
            staged_features.restore(feature_snapshot)
        except (GeometryError, TypeError, ValueError, AttributeError) as error:
            raise GeometryError(f"invalid feature snapshot: {error}") from error

        feature_changed = not _records_equal(
            self.features._state_view(), staged_features._state_view()
        )
        events: list[ChangeSet] = []
        original_hooks = self._change_hooks
        revision_before = self.revision
        features_after = staged_features._state_view()  # noqa: SLF001

        def install():
            """The second half; it can be repeated when an interrupt has cut it short."""
            # Keep the owner-bound history object stable so previously acquired
            # read handles cannot become a detached mutable design history.
            self._features._restore_unchecked(features_after)  # noqa: SLF001
            if events:
                change_set = replace(events[0], feature_history_changed=feature_changed)
            else:
                change_set = ChangeSet(
                    revision_before,
                    revision_before + 1,
                    feature_history_changed=True,
                )
            made = _Announcement(original_hooks, change_set)
            self._revision = change_set.revision_after
            self._last_change_set = change_set
            return made

        announcement, installing = None, False
        try:
            self._change_hooks = [events.append]
            try:
                self.restore_topology(topology)
            finally:
                self._change_hooks = original_hooks
            if events or feature_changed:
                installing = True
                # Feature intent is outside compact topology key space, but it is
                # still one document mutation.  Publish the already-committed
                # ChangeSet exactly once after both halves are installed.
                announcement = install()
                announcement.send(self)
        except BaseException as error:
            if announcement is None and (events or installing) and not isinstance(error, Exception):
                announcement = install()
            if announcement is not None:
                announcement.finish(self)
            raise

    def __copy__(self):
        """Refuse a shallow copy: it would share every private store but not the units."""

        raise TypeError("GeometryModel cannot be shallow-copied (the copy would share its "
                        "topology and solid-region stores); use clone()")

    def clone(self, *, include_features: bool = True, preserve_identity: bool = False) -> "GeometryModel":
        """Return a deep, independently mutable geometry copy."""

        # Publicly committed models already satisfy the kernel invariants.
        # Cloning through the JSON codec repeated full schema conversion and
        # validation, which dominated feature staging for generated shells.
        # The compatibility snapshot path performs the same detached copies
        # directly and keeps serialization out of in-memory transactions.
        made = GeometryModel(model_id=self.model_id if preserve_identity else None, tolerance=self.tolerance)
        made._restore_topology_unchecked(self.topology_snapshot())
        made._revision = self._revision
        made._trim_loops_cache.clear()
        made._topology_corner_cache.clear()
        made._material_domain_cache.clear()
        made._entity_versions = dict(self._entity_versions)
        made._units = self._units
        made._local_origin = np.array(self._local_origin, dtype=float, copy=True)
        made._local_origin.flags.writeable = False
        made._coordinate_transform = (
            None
            if self._coordinate_transform is None
            else np.array(self._coordinate_transform, dtype=float, copy=True)
        )
        if made._coordinate_transform is not None:
            made._coordinate_transform.flags.writeable = False
        made._crs_metadata = deepcopy(self._crs_metadata)
        # Extensions participate in the document fingerprint and must survive
        # detached planning/application copies without sharing mutable payloads.
        made._serialization_extensions = deepcopy(getattr(self, '_serialization_extensions', {}))
        if include_features:
            made._features._restore_unchecked(self.features._state_view())  # noqa: SLF001
        return made

    def insert_model(
        self,
        source: "GeometryModel",
        *,
        matrix: Sequence[Sequence[float]] | None = None,
        group_prefix: str | None = None,
    ):
        """Insert a flattened topology copy with fresh destination IDs."""

        from .editing import insert_model

        if source.interior_edges:
            raise GeometryError("insert_model cannot remap certified interior edge incidence")
        return insert_model(
            self, source, matrix=matrix, group_prefix=group_prefix
        )

    def extract_model_closure(
        self,
        handles: Iterable[EntityHandle | EntityRef | EntityKey],
        *,
        include_structural_closure: bool = True,
        include_features: bool = False,
        model_id: UUID | str | None = None,
    ):
        """Extract a detached identity-mapped model dependency closure."""

        from .closure import extract_model_closure

        return extract_model_closure(
            self,
            handles,
            include_structural_closure=include_structural_closure,
            include_features=include_features,
            model_id=model_id,
        )

    def regenerate_features(
        self, registry: FeatureRegistry | None = None
    ) -> RegenerationReport:
        """Replay persistent features with neutral executors by default."""

        if registry is None:
            from .features import builtin_feature_registry

            registry = builtin_feature_registry()
        return self.features.regenerate(self, registry)

    def regenerate_features_detached(
        self, registry: FeatureRegistry | None = None, *,
        appended_feature_ids: Sequence[int] = (),
    ) -> RegenerationReport:
        """Regenerate a caller-owned disposable staging model.

        The caller must own an isolated model and discard it after a failed
        report or exception. This method may change that model before failure;
        use :meth:`regenerate_features` for atomic live-model regeneration.

        ``appended_feature_ids`` identifies only features newly appended by
        this staging operation. A matching, unmaterialized additive suffix can
        reuse staging topology; existing, suppressed and mutating features
        retain the normal atomic replay path. All execution/history validation
        remains enabled. Publishing the stage into a live model still requires
        the normal validated design restoration.
        """
        if self._transaction_journal is not None or self._notifying_hooks:
            raise GeometryError("detached feature regeneration requires an exclusively owned staging model")
        if registry is None:
            from .features import builtin_feature_registry
            registry=builtin_feature_registry()
        return self.features._regenerate(
            self,registry,appended_feature_ids=tuple(appended_feature_ids)
        )

    def entity_keys(self) -> Set[Tuple[str, int]]:
        """Every entity in the model, as ``(kind, id)`` pairs."""

        return (
            {("vertex", key) for key in self.vertices}
            | {("edge", key) for key in self.edges}
            | {("face", key) for key in self.faces}
            | {("part", key) for key in self.parts}
            | {("sheet", key) for key in self.sheets}
            | {("face_use", key) for key in self.face_uses}
            | {("coedge", key) for key in self.coedges}
            | {("member", key) for key in self.members}
            | {("member_edge_use", key) for key in self.member_edge_uses}
            | {("attachment", key) for key in self.attachments}
            | {("junction", key) for key in self.junctions}
        )

    def _allocate_structural(self, kind: str) -> int:
        identifier = self._next_structural_id[kind]
        self._next_structural_id[kind] = identifier + 1
        return identifier

    def _structural_store(self, kind: str) -> Dict[int, object]:
        return {
            "part": self._parts,
            "sheet": self._sheets,
            "face_use": self._face_uses,
            "coedge": self._coedges,
            "member": self._members,
            "member_edge_use": self._member_edge_uses,
            "attachment": self._attachments,
            "junction": self._junctions,
        }[kind]

    def _put_structural(self, kind: str, value: object) -> None:
        identifier = int(value.id)  # type: ignore[attr-defined]
        store = self._structural_store(kind)
        key = (kind, identifier)
        journal = self._transaction_journal
        if journal is not None and key not in journal.structural_before:
            journal.structural_before[key] = store.get(identifier, _MISSING)
            if kind in ("member", "member_edge_use"):
                journal.member_changes.add(key)
            elif kind == "attachment":
                journal.attachment_changes.add(key)
            else:
                journal.ownership_changes.add(key)
        previous = store.get(identifier)
        if previous is not None:
            self._detach_structural_incidence(kind, previous)
        store[identifier] = value
        self._attach_structural_incidence(kind, value)
        if self._retired_controls:
            # any new attachment/orientation use ends a retirement (fail closed)
            keys = ()
            if kind == "attachment" and isinstance(value, Attachment):
                keys = (value.target_key, value.source_key)
            elif kind == "member" and isinstance(value, Member):
                keys = (value.orientation_reference,)
            for ref in keys:
                if ref is not None and ref[0] == "vertex" and ref[1] in self._retired_controls:
                    self._drop_retired_control(int(ref[1]))

    def _delete_structural(self, kind: str, identifier: int) -> object:
        store = self._structural_store(kind)
        if identifier not in store:
            raise GeometryError(f"no {kind} {identifier}")
        journal = self._transaction_journal
        key = (kind, int(identifier))
        if journal is not None and key not in journal.structural_before:
            journal.structural_before[key] = store[identifier]
            if kind in ("member", "member_edge_use"):
                journal.member_changes.add(key)
            elif kind == "attachment":
                journal.attachment_changes.add(key)
            else:
                journal.ownership_changes.add(key)
        previous = store.pop(identifier)
        self._detach_structural_incidence(kind, previous)
        if journal is not None and self._retired_controls:
            # a vertex that loses an attachment or orientation use may change role
            # (retired controls included): let incremental audits revisit it
            keys = ()
            if kind == "attachment" and isinstance(previous, Attachment):
                keys = (previous.source_key, previous.target_key)
            elif kind == "member" and isinstance(previous, Member):
                keys = (previous.orientation_reference,)
            for ref in keys:
                if ref is not None and ref[0] == "vertex" and ref[1] in self._retired_controls:
                    journal.ownership_changes.add(("vertex", int(ref[1])))
        return previous

    def _detach_structural_incidence(self, kind: str, value: object) -> None:
        """Remove one immutable structural record from maintained reverse incidence."""

        if kind == "face_use":
            assert isinstance(value, FaceUse)
            uses = self._face_structural_uses.get(value.face_id)
            if uses is not None:
                uses.discard(value.id)
                if not uses:
                    self._face_structural_uses.pop(value.face_id, None)
        elif kind == "coedge":
            assert isinstance(value, Coedge)
            uses = self._edge_coedges.get(value.edge_id)
            if uses is not None:
                uses.discard(value.id)
                if not uses:
                    self._edge_coedges.pop(value.edge_id, None)
        elif kind == "member_edge_use":
            assert isinstance(value, MemberEdgeUse)
            uses = self._edge_member_uses.get(value.edge_id)
            if uses is not None:
                uses.discard(value.id)
                if not uses:
                    self._edge_member_uses.pop(value.edge_id, None)
        elif kind == "member":
            assert isinstance(value, Member)
            if value.orientation_reference is not None:
                uses = self._orientation_members.get(value.orientation_reference)
                if uses is not None:
                    uses.discard(value.id)
                    if not uses:
                        self._orientation_members.pop(
                            value.orientation_reference, None
                        )
        elif kind == "attachment":
            assert isinstance(value, Attachment)
            target = self._target_attachments.get(value.target_key)
            if target is not None:
                target.discard(value.id)
                if not target:
                    self._target_attachments.pop(value.target_key, None)
            source = self._source_attachments.get(value.source_key)
            if source is not None:
                source.discard(value.id)
                if not source:
                    self._source_attachments.pop(value.source_key, None)
            if value.member_id is not None:
                member = self._member_attachments.get(value.member_id)
                if member is not None:
                    member.discard(value.id)
                    if not member:
                        self._member_attachments.pop(value.member_id, None)
            if value.sheet_id is not None:
                sheet = self._sheet_attachments.get(value.sheet_id)
                if sheet is not None:
                    sheet.discard(value.id)
                    if not sheet:
                        self._sheet_attachments.pop(value.sheet_id, None)
        elif kind == "junction":
            assert isinstance(value, Junction)
            for member_id in value.member_ids:
                uses = self._member_junctions.get(member_id)
                if uses is not None:
                    uses.discard(value.id)
                    if not uses:
                        self._member_junctions.pop(member_id, None)
            for sheet_id in value.sheet_ids:
                uses = self._sheet_junctions.get(sheet_id)
                if uses is not None:
                    uses.discard(value.id)
                    if not uses:
                        self._sheet_junctions.pop(sheet_id, None)
            for attachment_id in value.attachment_ids:
                uses = self._attachment_junctions.get(attachment_id)
                if uses is not None:
                    uses.discard(value.id)
                    if not uses:
                        self._attachment_junctions.pop(attachment_id, None)

    def _attach_structural_incidence(self, kind: str, value: object) -> None:
        """Add one immutable structural record to maintained reverse incidence."""

        if kind == "face_use":
            assert isinstance(value, FaceUse)
            self._face_structural_uses.setdefault(value.face_id, set()).add(value.id)
        elif kind == "coedge":
            assert isinstance(value, Coedge)
            self._edge_coedges.setdefault(value.edge_id, set()).add(value.id)
        elif kind == "member_edge_use":
            assert isinstance(value, MemberEdgeUse)
            self._edge_member_uses.setdefault(value.edge_id, set()).add(value.id)
        elif kind == "member":
            assert isinstance(value, Member)
            if value.orientation_reference is not None:
                self._orientation_members.setdefault(
                    value.orientation_reference, set()
                ).add(value.id)
        elif kind == "attachment":
            assert isinstance(value, Attachment)
            self._target_attachments.setdefault(value.target_key, set()).add(value.id)
            self._source_attachments.setdefault(value.source_key, set()).add(value.id)
            if value.member_id is not None:
                self._member_attachments.setdefault(value.member_id, set()).add(value.id)
            if value.sheet_id is not None:
                self._sheet_attachments.setdefault(value.sheet_id, set()).add(value.id)
        elif kind == "junction":
            assert isinstance(value, Junction)
            for member_id in value.member_ids:
                self._member_junctions.setdefault(member_id, set()).add(value.id)
            for sheet_id in value.sheet_ids:
                self._sheet_junctions.setdefault(sheet_id, set()).add(value.id)
            for attachment_id in value.attachment_ids:
                self._attachment_junctions.setdefault(attachment_id, set()).add(
                    value.id
                )

    @staticmethod
    def _records_from_before(
        journal: _TransactionJournal,
        kind: str,
    ) -> Iterator[object]:
        """Yield active and pre-edit records for one changed structural kind."""

        for (changed_kind, identifier), before in journal.structural_before.items():
            if changed_kind != kind:
                continue
            if before is not _MISSING:
                yield before

    def _validate_structural_changed(
        self, journal: _TransactionJournal
    ) -> tuple[str, ...]:
        """Validate only the committed dependency closure touched by ``journal``.

        Member edits expand complete member axes.  Shell edits expand complete
        affected sheets because connectivity, radial incidence and manifold
        policy are sheet-wide invariants.  Attachments and junctions expand
        their explicit participants through maintained reverse incidence.
        Unchanged Part records are projected to the local slice so selecting a
        member cannot accidentally validate every sibling in the same Part.
        """

        direct = set(journal.structural_before)
        changed_parts = {identifier for kind, identifier in direct if kind == "part"}
        changed_sheets = {identifier for kind, identifier in direct if kind == "sheet"}
        changed_members = {identifier for kind, identifier in direct if kind == "member"}

        parts: Set[int] = set(changed_parts)
        sheets: Set[int] = set(changed_sheets)
        members: Set[int] = set(changed_members)
        face_uses: Set[int] = {
            identifier for kind, identifier in direct if kind == "face_use"
        }
        coedges: Set[int] = {
            identifier for kind, identifier in direct if kind == "coedge"
        }
        member_uses: Set[int] = {
            identifier for kind, identifier in direct if kind == "member_edge_use"
        }
        attachments: Set[int] = {
            identifier for kind, identifier in direct if kind == "attachment"
        }
        junctions: Set[int] = {
            identifier for kind, identifier in direct if kind == "junction"
        }

        # Both sides of a replacement are dependencies: deleting a use must
        # validate the previous parent as well as the new active record.
        for record in self._records_from_before(journal, "sheet"):
            assert isinstance(record, Sheet)
            sheets.add(record.id)
            parts.add(record.part_id)
        for record in self._records_from_before(journal, "face_use"):
            assert isinstance(record, FaceUse)
            sheets.add(record.sheet_id)
            face_uses.add(record.id)
        for record in self._records_from_before(journal, "coedge"):
            assert isinstance(record, Coedge)
            coedges.add(record.id)
            use = self.face_uses.get(record.face_use_id)
            if use is not None:
                sheets.add(use.sheet_id)
        for record in self._records_from_before(journal, "member"):
            assert isinstance(record, Member)
            members.add(record.id)
            parts.add(record.part_id)
        for record in self._records_from_before(journal, "member_edge_use"):
            assert isinstance(record, MemberEdgeUse)
            members.add(record.member_id)
            member_uses.add(record.id)
        for record in self._records_from_before(journal, "attachment"):
            assert isinstance(record, Attachment)
            attachments.add(record.id)
            if record.member_id is not None:
                members.add(record.member_id)
            if record.part_id is not None:
                parts.add(record.part_id)
            if record.sheet_id is not None:
                sheets.add(record.sheet_id)
            junctions.update(self._attachment_junctions.get(record.id, ()))
        for record in self._records_from_before(journal, "junction"):
            assert isinstance(record, Junction)
            junctions.add(record.id)
            members.update(record.member_ids)
            sheets.update(record.sheet_ids)
            attachments.update(record.attachment_ids)

        # Geometry removals can invalidate compact structural references even
        # when no structural record was deliberately edited.
        for kind, identifier in journal.entity_before:
            if kind == "edge":
                member_uses.update(self._edge_member_uses.get(identifier, ()))
                coedges.update(self._edge_coedges.get(identifier, ()))
            elif kind == "face":
                face_uses.update(self._face_structural_uses.get(identifier, ()))
            attachments.update(self._source_attachments.get((kind, identifier), ()))
            attachments.update(self._target_attachments.get((kind, identifier), ()))
            members.update(self._orientation_members.get((kind, identifier), ()))

        # A changed Part must validate every child it explicitly lists; an
        # unchanged owner Part is projected later and does not pull siblings.
        for part_id in tuple(changed_parts):
            part = self.parts.get(part_id)
            if part is not None:
                sheets.update(part.sheet_ids)
                members.update(part.member_ids)

        previous_state: tuple[int, ...] | None = None
        while True:
            state = tuple(
                len(values)
                for values in (
                    parts, sheets, members, face_uses, coedges, member_uses,
                    attachments, junctions,
                )
            )
            if state == previous_state:
                break
            previous_state = state

            for use_id in tuple(member_uses):
                use = self.member_edge_uses.get(use_id)
                if use is not None:
                    members.add(use.member_id)
            for member_id in tuple(members):
                member = self.members.get(member_id)
                if member is None:
                    continue
                parts.add(member.part_id)
                member_uses.update(member.edge_use_ids)
                attachments.update(self._member_attachments.get(member_id, ()))
                junctions.update(self._member_junctions.get(member_id, ()))

            for use_id in tuple(face_uses):
                use = self.face_uses.get(use_id)
                if use is not None:
                    sheets.add(use.sheet_id)
                    coedges.update(use.coedge_ids)
            for coedge_id in tuple(coedges):
                coedge = self.coedges.get(coedge_id)
                if coedge is not None:
                    face_uses.add(coedge.face_use_id)
            for sheet_id in tuple(sheets):
                sheet = self.sheets.get(sheet_id)
                if sheet is None:
                    continue
                parts.add(sheet.part_id)
                # Sheet policy is global over radial incidence/connectivity.
                face_uses.update(sheet.face_use_ids)
                attachments.update(self._sheet_attachments.get(sheet_id, ()))
                attachments.update(self._target_attachments.get(("sheet", sheet_id), ()))
                junctions.update(self._sheet_junctions.get(sheet_id, ()))

            for attachment_id in tuple(attachments):
                attachment = self.attachments.get(attachment_id)
                if attachment is None:
                    continue
                if attachment.member_id is not None:
                    members.add(attachment.member_id)
                if attachment.part_id is not None:
                    parts.add(attachment.part_id)
                if attachment.sheet_id is not None:
                    sheets.add(attachment.sheet_id)
                if attachment.source_kind == "member":
                    members.add(attachment.source_id)  # type: ignore[arg-type]
                elif attachment.source_kind == "sheet":
                    sheets.add(attachment.source_id)  # type: ignore[arg-type]
                if attachment.target_kind is AttachmentTargetKind.MEMBER:
                    members.add(attachment.target_id)
                elif attachment.target_kind is AttachmentTargetKind.SHEET:
                    sheets.add(attachment.target_id)
                junctions.update(self._attachment_junctions.get(attachment_id, ()))
            for junction_id in tuple(junctions):
                junction = self.junctions.get(junction_id)
                if junction is None:
                    continue
                members.update(junction.member_ids)
                sheets.update(junction.sheet_ids)
                attachments.update(junction.attachment_ids)

        # Materialize only active records. Deleted roots remain represented by
        # their still-active dependencies; a dangling live reference therefore
        # remains visible to the shared validator.
        local_sheets = {
            identifier: self.sheets[identifier]
            for identifier in sorted(sheets)
            if identifier in self.sheets
        }
        local_face_uses = {
            identifier: self.face_uses[identifier]
            for identifier in sorted(face_uses)
            if identifier in self.face_uses
        }
        local_coedges = {
            identifier: self.coedges[identifier]
            for identifier in sorted(coedges)
            if identifier in self.coedges
        }
        local_members = {
            identifier: self.members[identifier]
            for identifier in sorted(members)
            if identifier in self.members
        }
        local_member_uses = {
            identifier: self.member_edge_uses[identifier]
            for identifier in sorted(member_uses)
            if identifier in self.member_edge_uses
        }
        local_attachments = {
            identifier: self.attachments[identifier]
            for identifier in sorted(attachments)
            if identifier in self.attachments
        }
        local_junctions = {
            identifier: self.junctions[identifier]
            for identifier in sorted(junctions)
            if identifier in self.junctions
        }

        local_parts: Dict[int, Part] = {}
        for part_id in sorted(parts):
            part = self.parts.get(part_id)
            if part is None:
                continue
            if part_id in changed_parts:
                local_parts[part_id] = part
            else:
                local_parts[part_id] = replace(
                    part,
                    sheet_ids=tuple(
                        identifier
                        for identifier in part.sheet_ids
                        if identifier in local_sheets
                    ),
                    member_ids=tuple(
                        identifier
                        for identifier in part.member_ids
                        if identifier in local_members
                    ),
                )

        edge_ids: Set[int] = set()
        face_ids: Set[int] = set()
        vertex_ids: Set[int] = set()
        for use in local_member_uses.values():
            edge_ids.add(use.edge_id)
        for coedge in local_coedges.values():
            edge_ids.add(coedge.edge_id)
        for use in local_face_uses.values():
            face_ids.add(use.face_id)
        for member in local_members.values():
            if member.orientation_reference is not None:
                kind, identifier = member.orientation_reference
                {"vertex": vertex_ids, "edge": edge_ids, "face": face_ids}[kind].add(
                    identifier
                )
        for attachment in local_attachments.values():
            for kind, identifier in (attachment.source_key, attachment.target_key):
                if kind == "vertex" and identifier in self.vertices:
                    vertex_ids.add(identifier)
                elif kind == "edge" and identifier in self.edges:
                    edge_ids.add(identifier)
                elif kind == "face" and identifier in self.faces:
                    face_ids.add(identifier)

        edge_vertices: Dict[int, tuple[int, int]] = {}
        for edge_id in sorted(edge_ids):
            edge = self.edges.get(edge_id)
            if edge is not None:
                edge_vertices[edge_id] = (edge.start, edge.end)
                vertex_ids.update((edge.start, edge.end))

        errors = list(
            validate_structural_topology(
                parts=local_parts,
                sheets=local_sheets,
                face_uses=local_face_uses,
                coedges=local_coedges,
                members=local_members,
                member_edge_uses=local_member_uses,
                attachments=local_attachments,
                junctions=local_junctions,
                interior_face_edges=self._interior_face_edges,
                edge_ids=edge_ids,
                face_ids=face_ids,
                vertex_ids=vertex_ids,
                edge_vertices=edge_vertices,
                parameter_tolerance=self.tolerance.parameter,
            )
        )

        # Alignment and reverse-incidence checks stay local to the expanded
        # records. Extra stale entries in any visited bucket are also rejected.
        for face_use in local_face_uses.values():
            face = self.faces.get(face_use.face_id)
            if face is None:
                continue
            expected = tuple(
                tuple(
                    (
                        item.edge,
                        Orientation.FORWARD if item.forward else Orientation.REVERSED,
                    )
                    for item in loop
                )
                for loop in (face.loop,) + face.holes
            )
            actual = tuple(
                tuple(
                    (self.coedges[coedge_id].edge_id, self.coedges[coedge_id].orientation)
                    for coedge_id in loop
                    if coedge_id in self.coedges
                )
                for loop in face_use.loops
            )
            if actual != expected:
                errors.append(
                    f"face use {face_use.id} coedges do not match face "
                    f"{face.id} trim loops"
                )

        def check_bucket(
            mapping: Mapping[Hashable, Set[int]],
            bucket: Hashable,
            expected: Set[int],
            message: str,
        ) -> None:
            if set(mapping.get(bucket, ())) != expected:
                errors.append(message)

        expected_face_uses_by_face: Dict[int, Set[int]] = {}
        for use in local_face_uses.values():
            expected_face_uses_by_face.setdefault(use.face_id, set()).add(use.id)
        expected_member_uses_by_edge: Dict[int, Set[int]] = {}
        for use in local_member_uses.values():
            expected_member_uses_by_edge.setdefault(use.edge_id, set()).add(use.id)
        expected_coedges_by_edge: Dict[int, Set[int]] = {}
        for coedge in local_coedges.values():
            expected_coedges_by_edge.setdefault(coedge.edge_id, set()).add(coedge.id)
        for face_id in face_ids:
            expected = expected_face_uses_by_face.get(face_id, set())
            actual = set(self._face_structural_uses.get(face_id, ()))
            if not expected.issubset(actual) or any(
                use_id not in self.face_uses
                or self.face_uses[use_id].face_id != face_id
                for use_id in actual
            ):
                errors.append(f"face {face_id} structural reverse incidence is stale")
        for edge_id in edge_ids:
            expected_members = expected_member_uses_by_edge.get(edge_id, set())
            actual_members = set(self._edge_member_uses.get(edge_id, ()))
            if not expected_members.issubset(actual_members) or any(
                use_id not in self.member_edge_uses
                or self.member_edge_uses[use_id].edge_id != edge_id
                for use_id in actual_members
            ):
                errors.append(f"edge {edge_id} member reverse incidence is stale")
            expected_coedges = expected_coedges_by_edge.get(edge_id, set())
            actual_coedges = set(self._edge_coedges.get(edge_id, ()))
            if not expected_coedges.issubset(actual_coedges) or any(
                use_id not in self.coedges
                or self.coedges[use_id].edge_id != edge_id
                for use_id in actual_coedges
            ):
                errors.append(f"edge {edge_id} coedge reverse incidence is stale")
        for attachment in local_attachments.values():
            if attachment.id not in self._source_attachments.get(attachment.source_key, ()):
                errors.append(
                    f"attachment {attachment.id} source reverse incidence is stale"
                )
            if attachment.id not in self._target_attachments.get(attachment.target_key, ()):
                errors.append(
                    f"attachment {attachment.id} target reverse incidence is stale"
                )
        for junction in local_junctions.values():
            for attachment_id in junction.attachment_ids:
                if junction.id not in self._attachment_junctions.get(attachment_id, ()):
                    errors.append(
                        f"junction {junction.id} attachment reverse incidence is stale"
                    )

        for namespace, key in journal.mapping_before:
            if namespace == "retired_control" and int(key) in self._retired_controls:
                errors.extend(self._retired_control_errors(int(key)))
        construction_keys = {
            key
            for namespace, key in journal.mapping_before
            if namespace == "construction_vertex"
        }
        for raw_vertex_id in construction_keys:
            vertex_id = int(raw_vertex_id)
            part_id = self._construction_vertices.get(vertex_id)
            if vertex_id in self._construction_vertices and vertex_id not in self.vertices:
                errors.append(
                    f"construction geometry references missing vertex {vertex_id}"
                )
            if part_id is not None and part_id not in self.parts:
                errors.append(
                    f"construction vertex {vertex_id} references missing part {part_id}"
                )

        for member in local_members.values():
            if (
                member.orientation_reference is not None
                and not self._contains_entity(*member.orientation_reference)
            ):
                errors.append(f"member {member.id} orientation reference is missing")

        replacement_roots = {
            key
            for namespace, key in journal.mapping_before
            if namespace == "structural_replacement"
        }
        if replacement_roots:
            errors.extend(
                self._validate_structural_replacement_subset(replacement_roots)
            )

        visited: Set[EntityKey] = {
            *(("part", identifier) for identifier in local_parts),
            *(("sheet", identifier) for identifier in local_sheets),
            *(("face_use", identifier) for identifier in local_face_uses),
            *(("coedge", identifier) for identifier in local_coedges),
            *(("member", identifier) for identifier in local_members),
            *(("member_edge_use", identifier) for identifier in local_member_uses),
            *(("attachment", identifier) for identifier in local_attachments),
            *(("junction", identifier) for identifier in local_junctions),
            *(("vertex", identifier) for identifier in vertex_ids),
            *(("edge", identifier) for identifier in edge_ids),
            *(("face", identifier) for identifier in face_ids),
        }
        total = sum(
            len(store)
            for store in (
                self.parts, self.sheets, self.face_uses, self.coedges,
                self.members, self.member_edge_uses, self.attachments,
                self.junctions, self.vertices, self.edges, self.faces,
            )
        )
        self._pending_structural_validation_diagnostics = (
            StructuralValidationDiagnostics(
                tuple(sorted(visited)),
                tuple(sorted(local_sheets)),
                full_model=bool(visited) and len(visited) >= total,
            )
        )
        return tuple(sorted(set(errors)))

    def _validate_structural_replacement_subset(
        self, roots: Iterable[EntityKey]
    ) -> tuple[str, ...]:
        """Validate changed structural lineage without walking unrelated roots."""

        errors: List[str] = []
        visiting: Set[EntityKey] = set()
        visited: Set[EntityKey] = set()

        def visit(key: EntityKey) -> None:
            if key in visited:
                return
            if key in visiting:
                errors.append(f"structural replacement contains a cycle at {key}")
                return
            descendants = self._structural_replacement_history.get(key)
            if descendants is None:
                return
            visiting.add(key)
            kind, identifier = key
            if kind not in self._next_structural_id:
                errors.append(f"structural replacement has unknown kind {kind!r}")
            elif identifier <= 0 or identifier >= self._next_structural_id[kind]:
                errors.append(f"structural replacement references unknown {kind} {identifier}")
            if self._contains_entity(kind, identifier):
                errors.append(f"structural replacement supersedes surviving {kind} {identifier}")
            for descendant in descendants:
                if descendant[0] != kind:
                    errors.append("structural replacement cannot change entity kind")
                elif (
                    not self._contains_entity(*descendant)
                    and descendant not in self._structural_replacement_history
                ):
                    errors.append(
                        f"structural replacement has unresolved descendant {descendant}"
                    )
                visit(descendant)
            visiting.remove(key)
            visited.add(key)

        for root in sorted(roots):
            visit(root)
        return tuple(sorted(set(errors)))

    def _validate_structural(self) -> tuple[str, ...]:
        errors = list(validate_structural_topology(
            parts=self.parts,
            interior_face_edges=self._interior_face_edges,
            sheets=self.sheets,
            face_uses=self.face_uses,
            coedges=self.coedges,
            members=self.members,
            member_edge_uses=self.member_edge_uses,
            attachments=self.attachments,
            junctions=self.junctions,
            edge_ids=tuple(self.edges),
            face_ids=tuple(self.faces),
            vertex_ids=tuple(self.vertices),
            edge_vertices={
                edge.id: (edge.start, edge.end) for edge in self.edges.values()
            },
        ))
        for vertex_id in sorted(self._retired_controls):
            errors.extend(self._retired_control_errors(vertex_id))
        for vertex_id, part_id in sorted(self._construction_vertices.items()):
            if vertex_id not in self.vertices:
                errors.append(
                    f"construction geometry references missing vertex {vertex_id}"
                )
            if part_id is not None and part_id not in self.parts:
                errors.append(
                    f"construction vertex {vertex_id} references missing part {part_id}"
                )
        for member in self.members.values():
            if (
                member.orientation_reference is not None
                and not self._contains_entity(*member.orientation_reference)
            ):
                errors.append(
                    f"member {member.id} orientation reference is missing"
                )
        errors.extend(self._validate_structural_replacement_history())
        for face_use in self.face_uses.values():
            face = self.faces.get(face_use.face_id)
            if face is None:
                continue
            expected = tuple(
                tuple(
                    (
                        item.edge,
                        Orientation.FORWARD
                        if item.forward
                        else Orientation.REVERSED,
                    )
                    for item in loop
                )
                for loop in (face.loop,) + face.holes
            )
            try:
                actual = tuple(
                    tuple(
                        (
                            self.coedges[coedge_id].edge_id,
                            self.coedges[coedge_id].orientation,
                        )
                        for coedge_id in loop
                    )
                    for loop in face_use.loops
                )
            except KeyError:
                continue
            if actual != expected:
                errors.append(
                    f"face use {face_use.id} coedges do not match face "
                    f"{face.id} trim loops"
                )
        expected_face_incidence: Dict[int, Set[int]] = {}
        for use in self.face_uses.values():
            expected_face_incidence.setdefault(use.face_id, set()).add(use.id)
        if expected_face_incidence != self._face_structural_uses:
            errors.append("face structural reverse incidence is stale")
        expected_member_incidence: Dict[int, Set[int]] = {}
        for use in self.member_edge_uses.values():
            expected_member_incidence.setdefault(use.edge_id, set()).add(use.id)
        if expected_member_incidence != self._edge_member_uses:
            errors.append("member-edge reverse incidence is stale")
        expected_coedge_incidence: Dict[int, Set[int]] = {}
        for use in self.coedges.values():
            expected_coedge_incidence.setdefault(use.edge_id, set()).add(use.id)
        if expected_coedge_incidence != self._edge_coedges:
            errors.append("coedge reverse incidence is stale")
        expected_target_attachments: Dict[EntityKey, Set[int]] = {}
        expected_source_attachments: Dict[EntityKey, Set[int]] = {}
        expected_member_attachments: Dict[int, Set[int]] = {}
        expected_sheet_attachments: Dict[int, Set[int]] = {}
        for attachment in self.attachments.values():
            expected_target_attachments.setdefault(attachment.target_key, set()).add(
                attachment.id
            )
            expected_source_attachments.setdefault(attachment.source_key, set()).add(
                attachment.id
            )
            if attachment.member_id is not None:
                expected_member_attachments.setdefault(attachment.member_id, set()).add(
                    attachment.id
                )
            if attachment.sheet_id is not None:
                expected_sheet_attachments.setdefault(attachment.sheet_id, set()).add(
                    attachment.id
                )
        if expected_target_attachments != self._target_attachments:
            errors.append("attachment-target reverse incidence is stale")
        if expected_source_attachments != self._source_attachments:
            errors.append("attachment-source reverse incidence is stale")
        if expected_member_attachments != self._member_attachments:
            errors.append("member-attachment reverse incidence is stale")
        if expected_sheet_attachments != self._sheet_attachments:
            errors.append("sheet-attachment reverse incidence is stale")
        expected_member_junctions: Dict[int, Set[int]] = {}
        expected_sheet_junctions: Dict[int, Set[int]] = {}
        expected_attachment_junctions: Dict[int, Set[int]] = {}
        for junction in self.junctions.values():
            for member_id in junction.member_ids:
                expected_member_junctions.setdefault(member_id, set()).add(junction.id)
            for sheet_id in junction.sheet_ids:
                expected_sheet_junctions.setdefault(sheet_id, set()).add(junction.id)
            for attachment_id in junction.attachment_ids:
                expected_attachment_junctions.setdefault(attachment_id, set()).add(
                    junction.id
                )
        if expected_member_junctions != self._member_junctions:
            errors.append("member-junction reverse incidence is stale")
        if expected_sheet_junctions != self._sheet_junctions:
            errors.append("sheet-junction reverse incidence is stale")
        if expected_attachment_junctions != self._attachment_junctions:
            errors.append("attachment-junction reverse incidence is stale")
        expected_orientation_members: Dict[EntityKey, Set[int]] = {}
        for member in self.members.values():
            if member.orientation_reference is not None:
                expected_orientation_members.setdefault(
                    member.orientation_reference, set()
                ).add(member.id)
        if expected_orientation_members != self._orientation_members:
            errors.append("orientation-reference reverse incidence is stale")
        return tuple(sorted(set(errors)))

    def _validate_structural_replacement_history(self) -> List[str]:
        errors: List[str] = []
        for old, descendants in sorted(self._structural_replacement_history.items()):
            kind, identifier = old
            if kind not in self._next_structural_id:
                errors.append(f"structural replacement has unknown kind {kind!r}")
                continue
            if identifier <= 0 or identifier >= self._next_structural_id[kind]:
                errors.append(f"structural replacement references unknown {kind} {identifier}")
            if self._contains_entity(kind, identifier):
                errors.append(f"structural replacement supersedes surviving {kind} {identifier}")
            for descendant in descendants:
                if descendant[0] != kind:
                    errors.append("structural replacement cannot change entity kind")
                elif (
                    not self._contains_entity(*descendant)
                    and descendant not in self._structural_replacement_history
                ):
                    errors.append(
                        f"structural replacement has unresolved descendant {descendant}"
                    )
        visiting: Set[EntityKey] = set()
        visited: Set[EntityKey] = set()

        def visit(key: EntityKey) -> None:
            if key in visited or key not in self._structural_replacement_history:
                return
            if key in visiting:
                errors.append(f"structural replacement contains a cycle at {key}")
                return
            visiting.add(key)
            for child in self._structural_replacement_history[key]:
                visit(child)
            visiting.remove(key)
            visited.add(key)

        for key in self._structural_replacement_history:
            visit(key)
        return errors

    def _rebuild_structural_incidence(self) -> None:
        self._face_structural_uses.clear()
        for use in self.face_uses.values():
            self._face_structural_uses.setdefault(use.face_id, set()).add(use.id)
        self._edge_member_uses.clear()
        for use in self.member_edge_uses.values():
            self._edge_member_uses.setdefault(use.edge_id, set()).add(use.id)
        self._edge_coedges.clear()
        for use in self.coedges.values():
            self._edge_coedges.setdefault(use.edge_id, set()).add(use.id)
        self._target_attachments.clear()
        self._source_attachments.clear()
        self._member_attachments.clear()
        self._sheet_attachments.clear()
        self._member_junctions.clear()
        self._sheet_junctions.clear()
        self._attachment_junctions.clear()
        self._orientation_members.clear()
        for member in self.members.values():
            self._attach_structural_incidence("member", member)
        for attachment in self.attachments.values():
            self._attach_structural_incidence("attachment", attachment)
        for junction in self.junctions.values():
            self._attach_structural_incidence("junction", junction)

    def _rebuild_member_incidence(self) -> None:
        """Compatibility alias for internal callers predating face-use incidence."""

        self._rebuild_structural_incidence()

    def _synchronize_face_uses(self, face: Face) -> None:
        """Keep persistent coedges aligned with one replaced face trim."""

        for face_use_id in tuple(sorted(self._face_structural_uses.get(face.id, ()))):
            face_use = self.face_uses[face_use_id]
            available: Dict[int, List[int]] = {}
            for coedge_id in face_use.coedge_ids:
                coedge = self.coedges.get(coedge_id)
                if coedge is not None:
                    available.setdefault(coedge.edge_id, []).append(coedge_id)

            loops: List[tuple[int, ...]] = []
            reused: Set[int] = set()
            for loop in (face.loop,) + face.holes:
                made: List[int] = []
                for item in loop:
                    orientation = (
                        Orientation.FORWARD
                        if item.forward
                        else Orientation.REVERSED
                    )
                    candidates = [
                        identifier
                        for identifier in available.get(item.edge, ())
                        if identifier not in reused
                    ]
                    exact = [
                        identifier
                        for identifier in candidates
                        if self.coedges[identifier].orientation is orientation
                    ]
                    if len(exact) == 1:
                        coedge_id = exact[0]
                        reused.add(coedge_id)
                    elif len(candidates) == 1:
                        # Reversing an edge or a complete face changes only
                        # the use orientation/order.  The underlying edge ID
                        # still identifies the same persistent coedge
                        # unambiguously, so update that record in place rather
                        # than retiring its public identity.
                        coedge_id = candidates[0]
                        reused.add(coedge_id)
                        coedge = self.coedges[coedge_id]
                        if coedge.orientation is not orientation:
                            self._put_structural(
                                "coedge",
                                replace(coedge, orientation=orientation),
                            )
                    else:
                        coedge_id = self._allocate_structural("coedge")
                        self._put_structural(
                            "coedge",
                            Coedge(
                                coedge_id,
                                face_use.id,
                                item.edge,
                                orientation,
                            ),
                        )
                    made.append(coedge_id)
                loops.append(tuple(made))

            target = tuple(loops)
            if target != face_use.loops:
                self._put_structural(
                    "face_use", replace(face_use, loops=target)
                )
            for coedge_id in set(face_use.coedge_ids) - reused:
                if coedge_id in self.coedges and all(
                    coedge_id not in loop for loop in target
                ):
                    self._delete_structural("coedge", coedge_id)

    def _new_face_use(
        self,
        face_use_id: int,
        sheet_id: int,
        face_id: int,
        *,
        orientation: Orientation = Orientation.FORWARD,
        metadata: Mapping[str, object] | object | None = None,
    ) -> FaceUse:
        face = self._require_face(face_id)
        loops: List[tuple[int, ...]] = []
        for loop in (face.loop,) + face.holes:
            made: List[int] = []
            for item in loop:
                coedge_id = self._allocate_structural("coedge")
                self._put_structural(
                    "coedge",
                    Coedge(
                        coedge_id,
                        face_use_id,
                        item.edge,
                        Orientation.FORWARD
                        if item.forward
                        else Orientation.REVERSED,
                    ),
                )
                made.append(coedge_id)
            loops.append(tuple(made))
        return FaceUse(
            face_use_id,
            sheet_id,
            face_id,
            tuple(loops),
            orientation=orientation,
            metadata={} if metadata is None else metadata,  # type: ignore[arg-type]
        )

    def _replace_structural_face_ownership(
        self, old_face_id: int, new_face_ids: Sequence[int]
    ) -> None:
        """Transfer a sheet face use across one geometry replacement event."""

        replacements = tuple(int(identifier) for identifier in new_face_ids)
        if len(set(replacements)) != len(replacements):
            raise GeometryError("face replacement contains duplicate descendants")
        for face_id in replacements:
            self._require_face(face_id)
        owners = tuple(
            self.face_uses[identifier]
            for identifier in sorted(
                self._face_structural_uses.get(old_face_id, ())
            )
        )
        shared_region_owners = bool(owners) and all(
            owner.metadata.get("anygeometry.shared_region") is True
            for owner in owners
        ) and len({owner.sheet_id for owner in owners}) == len(owners)
        if len(owners) > 1 and not shared_region_owners:
            raise GeometryError(
                f"face {old_face_id} has multiple structural owners"
            )
        attachments = sorted(
            self._target_attachments.get(("face", old_face_id), ())
        )
        if attachments:
            raise GeometryError(
                f"cannot replace face {old_face_id}: attachments {attachments} "
                "require an explicit parameter remap"
            )
        if not owners:
            return
        conflicts = sorted(
            use_id
            for face_id in replacements
            for use_id in self._face_structural_uses.get(face_id, ())
        )
        if conflicts:
            raise GeometryError(
                "cannot transfer face ownership: replacement face(s) are "
                f"already owned by face uses {conflicts}"
            )
        for old_use in owners:
            sheet = self.sheets[old_use.sheet_id]
            replacement_use_ids: List[int] = []
            if replacements:
                first_face = replacements[0]
                self._put_structural(
                    "face_use", replace(old_use, face_id=first_face)
                )
                self._synchronize_face_uses(self._require_face(first_face))
                replacement_use_ids.append(old_use.id)
                for face_id in replacements[1:]:
                    use_id = self._allocate_structural("face_use")
                    made = self._new_face_use(
                        use_id,
                        sheet.id,
                        int(face_id),
                        orientation=old_use.orientation,
                        metadata=old_use.metadata,
                    )
                    self._put_structural("face_use", made)
                    replacement_use_ids.append(use_id)
            else:
                for coedge_id in old_use.coedge_ids:
                    self._delete_structural("coedge", coedge_id)
                self._delete_structural("face_use", old_use.id)

            retained = [
                identifier
                for identifier in sheet.face_use_ids
                if identifier != old_use.id
            ]
            retained.extend(replacement_use_ids)
            if retained:
                self._put_structural(
                    "sheet", replace(sheet, face_use_ids=tuple(retained))
                )
            else:
                part = self.parts[sheet.part_id]
                self._delete_structural("sheet", sheet.id)
                self._put_structural(
                    "part",
                    replace(
                        part,
                        sheet_ids=tuple(
                            value
                            for value in part.sheet_ids
                            if value != sheet.id
                        ),
                    ),
                )

    @_transactional
    def add_part(
        self,
        *,
        name: str = "",
        metadata: Mapping[str, object] | None = None,
    ) -> int:
        identifier = self._allocate_structural("part")
        self._put_structural(
            "part", Part(identifier, name=name, metadata=metadata or {})
        )
        return identifier

    @_transactional
    def add_member(
        self,
        edge_ids: Sequence[int | OrientedEdge],
        *,
        part_id: int | None = None,
        name: str = "",
        metadata: Mapping[str, object] | None = None,
        orientation_reference: EntityRef | EntityHandle | EntityKey | None = None,
    ) -> int:
        """Create one persistent physical member over an ordered edge chain."""

        if not edge_ids:
            raise GeometryError("a member needs at least one axis edge")
        if part_id is None:
            part_id = self.add_part()
        if part_id not in self.parts:
            raise GeometryError(f"no part {part_id}")
        member_id = self._stage_member(
            edge_ids,
            part_id=part_id,
            name=name,
            metadata=metadata,
            orientation_reference=orientation_reference,
        )
        part = self.parts[part_id]
        self._put_structural(
            "part",
            replace(part, member_ids=tuple((*part.member_ids, member_id))),
        )
        return member_id

    def _stage_member(
        self,
        edge_ids: Sequence[int | OrientedEdge],
        *,
        part_id: int,
        name: str = "",
        metadata: Mapping[str, object] | None = None,
        orientation_reference: EntityRef | EntityHandle | EntityKey | None = None,
    ) -> int:
        """Materialize one member without repeatedly copying its owning part."""

        if not edge_ids:
            raise GeometryError("a member needs at least one axis edge")
        oriented: List[tuple[int, Orientation]] = []
        previous_end: int | None = None
        for raw in edge_ids:
            if isinstance(raw, OrientedEdge):
                edge_id = raw.edge
                orientation = Orientation.FORWARD if raw.forward else Orientation.REVERSED
            else:
                edge_id = validate_local_id(raw, name="member axis edge ID")
                edge = self._require_edge(edge_id)
                if previous_end is None or edge.start == previous_end:
                    orientation = Orientation.FORWARD
                elif edge.end == previous_end:
                    orientation = Orientation.REVERSED
                else:
                    raise GeometryError("member axis edges are not continuous")
            edge = self._require_edge(edge_id)
            start = edge.start if orientation is Orientation.FORWARD else edge.end
            end = edge.end if orientation is Orientation.FORWARD else edge.start
            if previous_end is not None and start != previous_end:
                raise GeometryError("member axis edges are not continuous")
            previous_end = end
            oriented.append((edge_id, orientation))

        member_id = self._allocate_structural("member")
        lengths = [self.edge_length(edge_id) for edge_id, _ in oriented]
        total = sum(lengths)
        if total <= 0.0:
            raise GeometryError("member axis has zero total length")
        uses: List[int] = []
        station = 0.0
        for index, ((edge_id, orientation), length) in enumerate(zip(oriented, lengths)):
            use_id = self._allocate_structural("member_edge_use")
            end = 1.0 if index == len(oriented) - 1 else station + length / total
            use = MemberEdgeUse(
                use_id,
                member_id,
                edge_id,
                ParameterRange(station, end),
                orientation,
            )
            self._put_structural("member_edge_use", use)
            uses.append(use_id)
            station = end
        self._put_structural(
            "member",
            Member(
                member_id,
                part_id,
                tuple(uses),
                name=name,
                metadata=metadata or {},
                orientation_reference=self._normalize_geometry_key(
                    orientation_reference,
                    name="member orientation reference",
                ),
            ),
        )
        return member_id

    @_transactional
    def add_members(
        self,
        edge_chains: Iterable[Sequence[int | OrientedEdge]],
        *,
        part_id: int | None = None,
        names: Iterable[str] | None = None,
        metadata: Iterable[Mapping[str, object] | None] | None = None,
        orientation_references: Iterable[
            EntityRef | EntityHandle | EntityKey | None
        ]
        | None = None,
    ) -> List[int]:
        """Create many members with one part update and one outer validation.

        This is the construction path for large beam lattices.  It avoids the
        quadratic tuple copying and repeated whole-structure validation that
        would result from committing each member separately.
        """

        chains = tuple(tuple(chain) for chain in edge_chains)
        if not chains:
            return []
        made_names = (
            ("",) * len(chains)
            if names is None
            else tuple(str(value) for value in names)
        )
        made_metadata = (
            (None,) * len(chains) if metadata is None else tuple(metadata)
        )
        made_orientation = (
            (None,) * len(chains)
            if orientation_references is None
            else tuple(orientation_references)
        )
        if (
            len(made_names) != len(chains)
            or len(made_metadata) != len(chains)
            or len(made_orientation) != len(chains)
        ):
            raise GeometryError("member names/metadata must match the number of chains")
        if part_id is None:
            part_id = self.add_part()
        if part_id not in self.parts:
            raise GeometryError(f"no part {part_id}")
        member_ids = [
            self._stage_member(
                chain,
                part_id=part_id,
                name=name,
                metadata=item_metadata,
                orientation_reference=orientation_reference,
            )
            for chain, name, item_metadata, orientation_reference in zip(
                chains, made_names, made_metadata, made_orientation
            )
        ]
        part = self.parts[part_id]
        self._put_structural(
            "part",
            replace(part, member_ids=tuple((*part.member_ids, *member_ids))),
        )
        return member_ids

    @_transactional
    def add_sheet(
        self,
        face_ids: Sequence[int],
        *,
        part_id: int | None = None,
        name: str = "",
        policy: SheetTopologyPolicy = SheetTopologyPolicy(),
        orientations: Sequence[Orientation | int] | None = None,
    ) -> int:
        """Create an oriented structural sheet and persistent loop coedges.

        ``orientations`` expresses each face use relative to the underlying
        geometric face without changing that face's topology or normal.  It
        is therefore the safe owner-level API for joining independently
        authored faces whose boundary loops do not already have a consistent
        sheet traversal.  Omitting it retains the historical all-forward
        behaviour.
        """

        if not face_ids:
            raise GeometryError("a sheet needs at least one face")
        made_face_ids = tuple(validate_local_id(face_id, name="face ID") for face_id in face_ids)
        if len(set(made_face_ids)) != len(made_face_ids):
            raise GeometryError("a sheet cannot repeat a face ID")
        for face_id in made_face_ids:
            self._require_face(face_id)
        if part_id is not None:
            part_id = validate_local_id(part_id, name="part ID")
            if part_id not in self.parts:
                raise GeometryError(f"no part {part_id}")
        if orientations is None:
            made_orientations = (Orientation.FORWARD,) * len(made_face_ids)
        else:
            if isinstance(orientations, (str, bytes)):
                raise GeometryError(
                    "sheet orientations must be an ordered sequence with one "
                    "entry per face"
                )
            try:
                raw_orientations = tuple(orientations)
            except TypeError as error:
                raise GeometryError(
                    "sheet orientations must be an ordered sequence with one "
                    "entry per face"
                ) from error
            if len(raw_orientations) != len(made_face_ids):
                raise GeometryError(
                    "sheet orientations must contain exactly one entry per face"
                )
            try:
                if any(isinstance(value, bool) for value in raw_orientations):
                    raise ValueError
                made_orientations = tuple(
                    Orientation(value) for value in raw_orientations
                )
            except (TypeError, ValueError) as error:
                raise GeometryError(
                    "sheet orientation must be FORWARD or REVERSED"
                ) from error
        if part_id is None:
            part_id = self.add_part()
        if part_id not in self.parts:
            raise GeometryError(f"no part {part_id}")
        sheet_id = self._allocate_structural("sheet")
        use_ids: List[int] = []
        for face_id, orientation in zip(made_face_ids, made_orientations):
            face = self._require_face(face_id)
            use_id = self._allocate_structural("face_use")
            loop_ids: List[tuple[int, ...]] = []
            for loop in (face.loop,) + face.holes:
                made: List[int] = []
                for item in loop:
                    coedge_id = self._allocate_structural("coedge")
                    self._put_structural(
                        "coedge",
                        Coedge(
                            coedge_id,
                            use_id,
                            item.edge,
                            Orientation.FORWARD if item.forward else Orientation.REVERSED,
                        ),
                    )
                    made.append(coedge_id)
                loop_ids.append(tuple(made))
            self._put_structural(
                "face_use",
                FaceUse(
                    use_id,
                    sheet_id,
                    face.id,
                    tuple(loop_ids),
                    orientation=orientation,
                ),
            )
            use_ids.append(use_id)
        self._put_structural(
            "sheet", Sheet(sheet_id, part_id, tuple(use_ids), policy, name=name)
        )
        part = self.parts[part_id]
        self._put_structural(
            "part",
            replace(part, sheet_ids=tuple(sorted((*part.sheet_ids, sheet_id)))),
        )
        return sheet_id

    @_transactional
    def add_attachment(
        self,
        member_id: int | None,
        kind: AttachmentKind | str,
        target_kind: AttachmentTargetKind | str,
        target_id: int,
        member_range: ParameterRange,
        target_parameters: Sequence[ParameterRange],
        *,
        connection_intent: ConnectionIntent | str = ConnectionIntent.CONNECT,
        evidence: AttachmentEvidence | str = AttachmentEvidence.UNVERIFIED,
        max_residual: float = 0.0,
        tolerance_used: float = 0.0,
        part_id: int | None = None,
        sheet_id: int | None = None,
        provenance: Mapping[str, object] | None = None,
        lineage: Sequence[EntityKey] = (),
        source_kind: str | None = None,
        source_id: int | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> int:
        identifier = self._allocate_structural("attachment")
        self._put_structural(
            "attachment",
            Attachment(
                identifier,
                member_id,
                kind,
                target_kind,
                target_id,
                member_range,
                tuple(target_parameters),
                metadata or {},
                connection_intent,
                evidence,
                max_residual,
                tolerance_used,
                part_id,
                sheet_id,
                provenance or {},
                tuple(lineage),
                source_kind,
                source_id,
            ),
        )
        from .preparation_epochs import _record_created_attachment
        _record_created_attachment(self,identifier)
        return identifier

    @_transactional
    def ensure_attachment(
        self,
        member_id: int | None,
        kind: AttachmentKind | str,
        target_kind: AttachmentTargetKind | str,
        target_id: int,
        member_range: ParameterRange,
        target_parameters: Sequence[ParameterRange],
        **kwargs: object,
    ) -> int:
        """Create an attachment once; exact repeated intent is idempotent."""

        candidate = Attachment(
            1,
            member_id,
            kind,
            target_kind,
            target_id,
            member_range,
            tuple(target_parameters),
            kwargs.get("metadata") or {},
            kwargs.get("connection_intent", ConnectionIntent.CONNECT),
            kwargs.get("evidence", AttachmentEvidence.UNVERIFIED),
            kwargs.get("max_residual", 0.0),
            kwargs.get("tolerance_used", 0.0),
            kwargs.get("part_id"),
            kwargs.get("sheet_id"),
            kwargs.get("provenance") or {},
            tuple(kwargs.get("lineage", ())),  # type: ignore[arg-type]
            kwargs.get("source_kind"),  # type: ignore[arg-type]
            kwargs.get("source_id"),  # type: ignore[arg-type]
        )
        target_candidates = set(self._target_attachments.get(candidate.target_key, ()))
        if candidate.member_id is not None:
            target_candidates.intersection_update(
                self._member_attachments.get(candidate.member_id, ())
            )
        for attachment_id in sorted(target_candidates):
            attachment = self.attachments[attachment_id]
            if replace(attachment, id=1) == candidate:
                return attachment.id
        return self.add_attachment(
            member_id,
            kind,
            target_kind,
            target_id,
            member_range,
            target_parameters,
            **kwargs,
        )

    @_transactional
    def add_junction(
        self,
        kind: str,
        member_uses: Sequence[JunctionMemberUse],
        *,
        sheet_ids: Sequence[int] = (),
        attachment_ids: Sequence[int] = (),
        connection_intent: ConnectionIntent | str = ConnectionIntent.CONNECT,
        provenance: Mapping[str, object] | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> int:
        identifier = self._allocate_structural("junction")
        self._put_structural(
            "junction",
            Junction(
                identifier,
                kind,
                tuple(member_uses),
                tuple(sheet_ids),
                tuple(attachment_ids),
                metadata or {},
                connection_intent,
                provenance or {},
            ),
        )
        return identifier

    @_transactional
    def ensure_junction(
        self,
        kind: str,
        member_uses: Sequence[JunctionMemberUse],
        *,
        sheet_ids: Sequence[int] = (),
        attachment_ids: Sequence[int] = (),
        connection_intent: ConnectionIntent | str = ConnectionIntent.CONNECT,
        provenance: Mapping[str, object] | None = None,
        metadata: Mapping[str, object] | None = None,
    ) -> int:
        """Create a Junction once; repeated qualified intent reuses its ID."""

        candidate = Junction(
            1,
            kind,
            tuple(member_uses),
            tuple(sheet_ids),
            tuple(attachment_ids),
            metadata or {},
            connection_intent,
            provenance or {},
        )
        candidate_ids: Set[int] | None = None
        for member_id in candidate.member_ids:
            current = set(self._member_junctions.get(member_id, ()))
            candidate_ids = current if candidate_ids is None else candidate_ids & current
        for sheet_id in candidate.sheet_ids:
            current = set(self._sheet_junctions.get(sheet_id, ()))
            candidate_ids = current if candidate_ids is None else candidate_ids & current
        if candidate_ids is None:
            candidate_ids = set()
        for junction_id in sorted(candidate_ids):
            junction = self.junctions[junction_id]
            if replace(junction, id=1) == candidate:
                return junction.id
        return self.add_junction(
            kind,
            member_uses,
            sheet_ids=sheet_ids,
            attachment_ids=attachment_ids,
            connection_intent=connection_intent,
            provenance=provenance,
            metadata=metadata,
        )

    @_transactional
    def remove_junction(self, junction_id: int) -> None:
        """Remove an explicit connection intent record."""

        if junction_id not in self.junctions:
            raise GeometryError(f"no junction {junction_id}")
        self._delete_structural("junction", junction_id)

    @_transactional
    def remove_attachment(self, attachment_id: int) -> None:
        """Remove an attachment that is not still used by a junction."""

        if attachment_id not in self.attachments:
            raise GeometryError(f"no attachment {attachment_id}")
        junctions = sorted(self._attachment_junctions.get(attachment_id, ()))
        if junctions:
            raise GeometryError(
                f"cannot remove attachment {attachment_id}: junction(s) "
                f"{junctions} still reference it"
            )
        self._delete_structural("attachment", attachment_id)

    @_transactional
    def remove_member(self, member_id: int) -> None:
        """Remove a member and its owned axis uses when externally unreferenced."""

        member = self.members.get(member_id)
        if member is None:
            raise GeometryError(f"no member {member_id}")
        attachments = sorted(self._member_attachments.get(member_id, ()))
        junctions = sorted(self._member_junctions.get(member_id, ()))
        if attachments or junctions:
            raise GeometryError(
                f"cannot remove member {member_id}: attachments {attachments} "
                f"or junctions {junctions} still reference it"
            )
        for use_id in member.edge_use_ids:
            self._delete_structural("member_edge_use", use_id)
        self._delete_structural("member", member_id)
        part = self.parts[member.part_id]
        self._put_structural(
            "part",
            replace(
                part,
                member_ids=tuple(
                    value for value in part.member_ids if value != member_id
                ),
            ),
        )

    @_transactional
    def reverse_member(self, member_id: int) -> None:
        """Reverse a member axis while preserving its persistent identity."""

        member = self.members.get(member_id)
        if member is None:
            raise GeometryError(f"no member {member_id}")
        reversed_ids = tuple(reversed(member.edge_use_ids))
        for use_id in reversed_ids:
            use = self.member_edge_uses[use_id]
            self._put_structural(
                "member_edge_use",
                replace(
                    use,
                    parent_range=ParameterRange(
                        1.0 - use.parent_range.end,
                        1.0 - use.parent_range.start,
                    ),
                    orientation=(
                        Orientation.REVERSED
                        if use.orientation is Orientation.FORWARD
                        else Orientation.FORWARD
                    ),
                ),
            )
        self._put_structural(
            "member", replace(member, edge_use_ids=reversed_ids)
        )
        for attachment_id in self.attachments_for_member(member_id):
            attachment = self.attachments[attachment_id]
            self._put_structural(
                "attachment",
                replace(
                    attachment,
                    member_range=ParameterRange(
                        1.0 - attachment.member_range.end,
                        1.0 - attachment.member_range.start,
                    ),
                ),
            )
        for junction_id in sorted(self._member_junctions.get(member_id, ())):
            junction = self.junctions[junction_id]
            uses = tuple(
                replace(
                    use,
                    member_range=ParameterRange(
                        1.0 - use.member_range.end,
                        1.0 - use.member_range.start,
                    ),
                )
                if use.member_id == member_id
                else use
                for use in junction.member_uses
            )
            self._put_structural("junction", replace(junction, member_uses=uses))

    @_transactional
    def split_member(
        self,
        member_id: int,
        parameter: float,
        *,
        names: Sequence[str] | None = None,
    ) -> Tuple[int, int]:
        """Explicitly replace one clean Member with two lineage descendants.

        Geometry is subdivided first when needed, without changing member
        identity.  The structural replacement then creates two new member
        identities.  Relationships spanning that new structural boundary
        require an intersection/imprint plan and therefore fail closed here.
        """

        member = self.members.get(member_id)
        if member is None:
            raise GeometryError(f"no member {member_id}")
        made = float(parameter)
        if not np.isfinite(made) or not 0.0 < made < 1.0:
            raise GeometryError("member split parameter must be strictly between 0 and 1")
        attachment_ids = self.attachments_for_member(member_id)
        junction_ids = tuple(sorted(self._member_junctions.get(member_id, ())))
        if attachment_ids or junction_ids:
            raise GeometryError(
                "member split with attachments/junctions requires a qualified remap plan"
            )
        tolerance = self.tolerance.parameter
        containing = next(
            (
                self.member_edge_uses[use_id]
                for use_id in member.edge_use_ids
                if self.member_edge_uses[use_id].parent_range.start + tolerance
                < made
                < self.member_edge_uses[use_id].parent_range.end - tolerance
            ),
            None,
        )
        if containing is not None:
            span = containing.parent_range.length
            local = (made - containing.parent_range.start) / span
            edge_parameter = (
                local
                if containing.orientation is Orientation.FORWARD
                else 1.0 - local
            )
            self.split_edge(containing.edge_id, edge_parameter)
            member = self.members[member_id]

        left_uses = tuple(
            self.member_edge_uses[use_id]
            for use_id in member.edge_use_ids
            if self.member_edge_uses[use_id].parent_range.end <= made + tolerance
        )
        right_uses = tuple(
            self.member_edge_uses[use_id]
            for use_id in member.edge_use_ids
            if self.member_edge_uses[use_id].parent_range.start >= made - tolerance
        )
        if not left_uses or not right_uses or len(left_uses) + len(right_uses) != len(member.edge_use_ids):
            raise GeometryError("member split did not resolve to an axis-use boundary")
        made_names = (
            (member.name, member.name)
            if names is None
            else tuple(str(value) for value in names)
        )
        if len(made_names) != 2:
            raise GeometryError("member split names must contain exactly two values")
        child_ids = (
            self._allocate_structural("member"),
            self._allocate_structural("member"),
        )

        def child(
            child_id: int,
            uses: Sequence[MemberEdgeUse],
            start: float,
            scale: float,
            name: str,
        ) -> Member:
            new_use_ids: List[int] = []
            for position, use in enumerate(uses):
                use_id = self._allocate_structural("member_edge_use")
                lower = (use.parent_range.start - start) / scale
                upper = (use.parent_range.end - start) / scale
                if position == 0:
                    lower = 0.0
                if position == len(uses) - 1:
                    upper = 1.0
                self._put_structural(
                    "member_edge_use",
                    MemberEdgeUse(
                        use_id,
                        child_id,
                        use.edge_id,
                        ParameterRange(lower, upper),
                        use.orientation,
                        use.metadata,
                    ),
                )
                new_use_ids.append(use_id)
            return Member(
                child_id,
                member.part_id,
                tuple(new_use_ids),
                name=name,
                metadata=member.metadata,
                orientation_reference=member.orientation_reference,
            )

        children = (
            child(child_ids[0], left_uses, 0.0, made, made_names[0]),
            child(child_ids[1], right_uses, made, 1.0 - made, made_names[1]),
        )
        for made_member in children:
            self._put_structural("member", made_member)
        for use_id in member.edge_use_ids:
            self._delete_structural("member_edge_use", use_id)
        self._delete_structural("member", member_id)
        part = self.parts[member.part_id]
        position = part.member_ids.index(member_id)
        replacement_ids = (
            part.member_ids[:position]
            + child_ids
            + part.member_ids[position + 1 :]
        )
        self._put_structural("part", replace(part, member_ids=replacement_ids))
        self._record_structural_replacement(
            ("member", member_id),
            (("member", child_ids[0]), ("member", child_ids[1])),
        )
        return child_ids

    @_transactional
    def remove_sheet(self, sheet_id: int) -> None:
        """Remove a sheet and its owned face uses/coedges when unreferenced."""

        sheet = self.sheets.get(sheet_id)
        if sheet is None:
            raise GeometryError(f"no sheet {sheet_id}")
        junctions = sorted(self._sheet_junctions.get(sheet_id, ()))
        if junctions:
            raise GeometryError(
                f"cannot remove sheet {sheet_id}: junction(s) {junctions} "
                "still reference it"
            )
        for face_use_id in sheet.face_use_ids:
            face_use = self.face_uses[face_use_id]
            for coedge_id in face_use.coedge_ids:
                self._delete_structural("coedge", coedge_id)
            self._delete_structural("face_use", face_use_id)
        self._delete_structural("sheet", sheet_id)
        part = self.parts[sheet.part_id]
        self._put_structural(
            "part",
            replace(
                part,
                sheet_ids=tuple(
                    value for value in part.sheet_ids if value != sheet_id
                ),
            ),
        )

    @_transactional
    def remove_part(self, part_id: int) -> None:
        """Remove an empty ownership boundary without cascading physical data."""

        part = self.parts.get(part_id)
        if part is None:
            raise GeometryError(f"no part {part_id}")
        if part.sheet_ids or part.member_ids:
            raise GeometryError(
                f"cannot remove non-empty part {part_id}: sheets "
                f"{list(part.sheet_ids)} or members {list(part.member_ids)} remain"
            )
        self._delete_structural("part", part_id)

    # ------------------------------------------------------------------
    # dependencies and removal
    # ------------------------------------------------------------------
    def edges_using_vertex(self, vertex_id: int) -> List[int]:
        """All edges depending on a vertex, including curve-control uses."""

        self._require_vertex(vertex_id)
        return sorted(self._vertex_edges.get(vertex_id, ()))

    def topological_edges_using_vertex(self, vertex_id: int) -> Tuple[int, ...]:
        """Edges structurally incident to a vertex through an endpoint only."""

        self._require_vertex(vertex_id)
        return tuple(sorted(self._vertex_topology_edges.get(vertex_id, ())))

    def control_edges_using_vertex(self, vertex_id: int) -> Tuple[int, ...]:
        """Edges that own this point solely as arc/spline control geometry."""

        self._require_vertex(vertex_id)
        return tuple(sorted(self._vertex_control_edges.get(vertex_id, ())))

    def vertex_role(self, vertex_id: int) -> VertexRole:
        """Classify topological/control/construction use without conflating them."""

        self._require_vertex(vertex_id)
        topological = bool(self._vertex_topology_edges.get(vertex_id))
        control = bool(self._vertex_control_edges.get(vertex_id))
        construction = vertex_id in self._construction_vertices
        if sum((topological, control, construction)) > 1:
            # Only a via point that split_edge itself created reads as an authored
            # control point; every other construction-marked control stays mixed.
            if construction and self._split_control_is_effective(vertex_id):
                return VertexRole.CURVE_CONTROL
            return VertexRole.MIXED
        if control:
            return VertexRole.CURVE_CONTROL
        if construction:
            return VertexRole.CONSTRUCTION
        if vertex_id in self._retired_controls and self._retired_control_is_effective(vertex_id):
            return VertexRole.RETIRED_CONTROL
        return VertexRole.TOPOLOGICAL

    def orphan_control_vertices(self) -> Tuple[int, ...]:
        """Explicit kernel-owned control points no longer owned by a curve."""

        return tuple(
            vertex_id
            for vertex_id in sorted(self._construction_vertices)
            if not self._vertex_control_edges.get(vertex_id)
            and not self._vertex_topology_edges.get(vertex_id)
        )

    @_transactional
    def mark_construction_vertices(
        self, vertex_ids: Iterable[int], *, part_id: int | None = None
    ) -> None:
        """Declare construction/reference points with optional Part ownership."""

        if part_id is not None and part_id not in self.parts:
            raise GeometryError(f"no part {part_id}")
        for vertex_id in tuple(int(value) for value in vertex_ids):
            self._require_vertex(vertex_id)
            if self._retired_controls.get(vertex_id) and vertex_id not in self._construction_vertices:
                raise GeometryError(
                    f"vertex {vertex_id} is a retired arc control of authored data; "
                    "it cannot become kernel-owned construction geometry"
                )
            self._capture_mapping(
                "construction_vertex",
                vertex_id,
                self._construction_vertices.get(vertex_id, _MISSING),
            )
            self._construction_vertices[vertex_id] = part_id
            assert self._transaction_journal is not None
            self._transaction_journal.ownership_changes.add(("vertex", vertex_id))

    @_transactional
    def unmark_construction_vertices(self, vertex_ids: Iterable[int]) -> None:
        for vertex_id in tuple(int(value) for value in vertex_ids):
            self._require_vertex(vertex_id)
            if vertex_id in self._construction_vertices:
                self._capture_mapping(
                    "construction_vertex", vertex_id, self._construction_vertices[vertex_id]
                )
                del self._construction_vertices[vertex_id]
                if self._retired_controls.get(vertex_id):
                    self._drop_retired_control(vertex_id)
                assert self._transaction_journal is not None
                self._transaction_journal.ownership_changes.add(("vertex", vertex_id))

    def construction_owner(self, vertex_id: int) -> int | None:
        self._require_vertex(vertex_id)
        if vertex_id not in self._construction_vertices:
            raise GeometryError(f"vertex {vertex_id} is not construction geometry")
        return self._construction_vertices[vertex_id]

    def faces_using_edge(self, edge_id: int) -> List[int]:
        self._require_edge(edge_id)
        return sorted(self._edge_faces.get(edge_id, ()))

    def _rebuild_interior_incidence(self) -> None:
        self._interior_face_edges.clear()
        for edge_id, record in self._interior_edges.items():
            for face_id in record.face_ids:
                self._interior_face_edges.setdefault(face_id, set()).add(edge_id)

    @property
    def interior_edges(self):
        """Live read-only view of the persisted interior incidences by edge ID."""
        return self._interior_edges_view

    def _validate_interior_edges(self) -> None:
        if self._interior_edges or self._interior_face_edges:
            from .interior_edges import validate_interior_edges
            validate_interior_edges(self)

    @_transactional
    def add_interior_edge(self, edge_id: int, face_ids: Iterable[int], provenance):
        """Attach a source-qualified finite edge without changing its owners' boundaries."""
        from .interior_edges import bind_interior_edge
        record = bind_interior_edge(self, edge_id, face_ids, provenance)
        old = self._interior_edges.get(edge_id, _MISSING)
        if old == record:
            return record
        if old is not _MISSING:
            raise GeometryError("interior edge already has different bound ownership or stations")
        self._capture_mapping("interior_edge", edge_id, old)
        self._interior_edges[edge_id] = record
        for face_id in record.face_ids:
            self._interior_face_edges.setdefault(face_id, set()).add(edge_id)
        self._transaction_journal.ownership_changes.add(("edge", edge_id))
        return record

    @_transactional
    def remove_interior_edge(self, edge_id: int) -> None:
        """Detach a persisted interior incidence without removing the edge."""
        self._require_edge(edge_id)
        record = self._interior_edges.get(edge_id)
        if record is None:
            raise GeometryError(f"edge {edge_id} has no interior incidence")
        self._capture_mapping("interior_edge", edge_id, record)
        del self._interior_edges[edge_id]
        self._rebuild_interior_incidence()
        self._transaction_journal.ownership_changes.add(("edge", edge_id))

    def interior_edges_for_face(self, face_id: int) -> Tuple[int, ...]:
        self._require_face(face_id)
        return tuple(sorted(self._interior_face_edges.get(face_id, ())))

    def faces_using_interior_edge(self, edge_id: int) -> Tuple[int, ...]:
        self._require_edge(edge_id)
        record = self._interior_edges.get(edge_id)
        return record.face_ids if record is not None else ()

    def coedges_using_edge(self, edge_id: int) -> Tuple[int, ...]:
        self._require_edge(edge_id)
        return tuple(sorted(self._edge_coedges.get(edge_id, ())))

    def face_uses_using_edge(self, edge_id: int) -> Tuple[int, ...]:
        uses = {self.coedges[value].face_use_id for value in self.coedges_using_edge(edge_id)}
        for face_id in self.faces_using_interior_edge(edge_id):
            uses.update(self._face_structural_uses.get(face_id, ()))
        return tuple(sorted(uses))

    def sheets_using_edge(self, edge_id: int) -> Tuple[int, ...]:
        return tuple(
            sorted({self.face_uses[value].sheet_id for value in self.face_uses_using_edge(edge_id)})
        )

    def members_using_edge(self, edge_id: int) -> Tuple[int, ...]:
        self._require_edge(edge_id)
        return tuple(
            sorted(
                {
                    self.member_edge_uses[use_id].member_id
                    for use_id in self._edge_member_uses.get(edge_id, ())
                }
            )
        )

    def members_meeting_at_vertex(self, vertex_id: int) -> Tuple[int, ...]:
        return tuple(
            sorted(
                {
                    member_id
                    for edge_id in self.topological_edges_using_vertex(vertex_id)
                    for member_id in self.members_using_edge(edge_id)
                }
            )
        )

    def sheets_containing_vertex(self, vertex_id: int) -> Tuple[int, ...]:
        return tuple(
            sorted(
                {
                    sheet_id
                    for edge_id in self.topological_edges_using_vertex(vertex_id)
                    for sheet_id in self.sheets_using_edge(edge_id)
                }
            )
        )

    def attachments_for_member(self, member_id: int) -> Tuple[int, ...]:
        if member_id not in self.members:
            raise GeometryError(f"no member {member_id}")
        return tuple(sorted(self._member_attachments.get(member_id, ())))

    def attachments_for_source(self, kind: str, identifier: int) -> Tuple[int, ...]:
        kind = validate_entity_kind(kind)
        identifier = validate_local_id(identifier)
        if not self._contains_entity(kind, identifier):
            raise GeometryError(f"no {kind} {identifier}")
        return tuple(sorted(self._source_attachments.get((kind, identifier), ())))

    def attachments_for_face(self, face_id: int) -> Tuple[int, ...]:
        self._require_face(face_id)
        return tuple(sorted(self._target_attachments.get(("face", face_id), ())))

    def attachments_for_sheet(self, sheet_id: int) -> Tuple[int, ...]:
        sheet = self.sheets.get(sheet_id)
        if sheet is None:
            raise GeometryError(f"no sheet {sheet_id}")
        result = set(self._sheet_attachments.get(sheet_id, ()))
        result.update(self._target_attachments.get(("sheet", sheet_id), ()))
        for face_use_id in sheet.face_use_ids:
            result.update(
                self._target_attachments.get(
                    ("face", self.face_uses[face_use_id].face_id), ()
                )
            )
        return tuple(sorted(result))

    def members_attached_to_face(self, face_id: int) -> Tuple[int, ...]:
        return tuple(
            sorted(
                {
                    attachment.member_id
                    for attachment_id in self.attachments_for_face(face_id)
                    if (attachment := self.attachments[attachment_id]).member_id is not None
                }
            )
        )

    def members_attached_to_sheet(self, sheet_id: int) -> Tuple[int, ...]:
        return tuple(
            sorted(
                {
                    attachment.member_id
                    for attachment_id in self.attachments_for_sheet(sheet_id)
                    if (attachment := self.attachments[attachment_id]).member_id is not None
                }
            )
        )

    def nonmanifold_face_uses(self, edge_id: int) -> Tuple[int, ...]:
        uses = self.face_uses_using_edge(edge_id)
        return uses if len(uses) > 2 else ()

    def radial_face_uses(self, edge_id: int) -> Tuple[int, ...]:
        """Face uses ordered geometrically around an intersection edge."""

        edge = self._require_edge(edge_id)
        uses = self.face_uses_using_edge(edge_id)
        if len(uses) < 2:
            return uses
        tangent = self.edge_tangent(edge.id, 0.5)
        axes = np.eye(3)
        reference = axes[int(np.argmin(np.abs(axes @ tangent)))]
        reference -= float(reference @ tangent) * tangent
        reference /= float(np.linalg.norm(reference))
        second = np.cross(tangent, reference)

        def angle(face_use_id: int) -> tuple[float, int]:
            face_id = self.face_uses[face_use_id].face_id
            try:
                normal = self.face_normal(face_id, 0.5, 0.5)
                radial = normal - float(normal @ tangent) * tangent
                length = float(np.linalg.norm(radial))
                if length <= self.tolerance.angular:
                    return (0.0, face_use_id)
                radial /= length
                made = float(np.arctan2(radial @ second, radial @ reference))
                return (made % (2.0 * np.pi), face_use_id)
            except GeometryError:
                return (0.0, face_use_id)

        return tuple(sorted(uses, key=angle))

    def owner_part(self, kind: str, identifier: int) -> int | None:
        """Return structural Part ownership, or ``None`` for neutral geometry."""

        if kind == "part":
            return self.parts[identifier].id
        if kind == "sheet":
            return self.sheets[identifier].part_id
        if kind == "face_use":
            return self.sheets[self.face_uses[identifier].sheet_id].part_id
        if kind == "coedge":
            use = self.face_uses[self.coedges[identifier].face_use_id]
            return self.sheets[use.sheet_id].part_id
        if kind == "member":
            return self.members[identifier].part_id
        if kind == "member_edge_use":
            return self.members[self.member_edge_uses[identifier].member_id].part_id
        if kind == "attachment":
            attachment = self.attachments[identifier]
            if attachment.part_id is not None:
                return attachment.part_id
            if attachment.member_id is not None:
                return self.members[attachment.member_id].part_id
            return None
        if kind == "junction":
            owners = {
                self.members[member_id].part_id
                for member_id in self.junctions[identifier].member_ids
            }
            return next(iter(owners)) if len(owners) == 1 else None
        if kind == "vertex":
            self._require_vertex(identifier)
            return self._construction_vertices.get(identifier)
        if kind in ("edge", "face"):
            if not self._contains_entity(kind, identifier):
                raise GeometryError(f"no {kind} {identifier}")
            return None
        raise GeometryError(f"unknown entity kind {kind!r}")

    @_transactional
    def remove_face(self, face_id: int, *, record: bool = True) -> None:
        self._require_face(face_id)
        structural_uses = sorted(self._face_structural_uses.get(face_id, ()))
        attachments = sorted(self._target_attachments.get(("face", face_id), ()))
        # ``record=False`` is the internal retirement half of an atomic
        # replacement.  The enclosing operation creates the replacement
        # faces and calls ``record_replacement`` before commit, which moves
        # each persistent FaceUse to the descendants.  A public deletion
        # (``record=True``) must never leave either ownership or intent
        # dangling, and attachments are not yet geometrically remapped by a
        # face split, so they remain blocking in both modes.
        if (record and structural_uses) or attachments:
            raise GeometryError(
                f"cannot remove face {face_id}: structural face uses "
                f"{structural_uses} or attachments {attachments} still reference it"
            )
        self._delete_entity("face", face_id)
        if record:
            self.record_replacement(EntityRef("face", face_id), ())

    @_transactional
    def remove_edge(self, edge_id: int, *, record: bool = True) -> None:
        self._require_edge(edge_id)
        users = self.faces_using_edge(edge_id)
        if users:
            raise GeometryError(
                f"cannot remove edge {edge_id}: it bounds face(s) {sorted(users)}"
            )
        member_uses = sorted(self._edge_member_uses.get(edge_id, ()))
        attachments = sorted(self._target_attachments.get(("edge", edge_id), ()))
        if member_uses or attachments:
            raise GeometryError(
                f"cannot remove edge {edge_id}: structural member uses "
                f"{member_uses} or attachments {attachments} still reference it"
            )
        self._delete_entity("edge", edge_id)
        self._arc_cache.pop(edge_id, None)
        if record:
            self.record_replacement(EntityRef("edge", edge_id), ())

    @_transactional
    def remove_vertex(self, vertex_id: int, *, record: bool = True) -> None:
        self._require_vertex(vertex_id)
        users = self.edges_using_vertex(vertex_id)
        if users:
            raise GeometryError(
                f"cannot remove point {vertex_id}: it is used by edge(s) "
                f"{sorted(users)}"
            )
        if vertex_id in self._construction_vertices:
            self.unmark_construction_vertices((vertex_id,))
        if vertex_id in self._retired_controls:
            self._capture_mapping(
                "retired_control", vertex_id, self._retired_controls[vertex_id]
            )
            del self._retired_controls[vertex_id]
        self._delete_entity("vertex", vertex_id)
        if record:
            self.record_replacement(EntityRef("vertex", vertex_id), ())

    @_transactional
    def remove_entities(self, keys: Iterable[Tuple[str, int]]) -> None:
        """Remove a set of entities, innermost dependency last."""

        remaining = list(keys)
        order = {"face": 0, "edge": 1, "vertex": 2}
        for kind, entity_id in sorted(remaining, key=lambda k: (order[k[0]], -k[1])):
            if kind == "face":
                self.remove_face(entity_id)
            elif kind == "edge":
                self.remove_edge(entity_id)
            else:
                self.remove_vertex(entity_id)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    @_transactional
    def add_point(self, x: float, y: float, z: float = 0.0) -> int:
        """Place a point and return its vertex ID."""

        position = np.asarray((x, y, z), dtype=float)
        if position.shape != (3,) or not np.all(np.isfinite(position)):
            raise GeometryError("point coordinates must be a finite 3-vector")
        vertex_id = self._allocate("vertex")
        self._put_entity("vertex", Vertex(id=vertex_id, position=position))
        return vertex_id

    @_transactional
    def add_points(self, positions: Iterable[Sequence[float]]) -> List[int]:
        """Place several points with one validated allocation pass."""

        try:
            made = np.asarray(tuple(positions), dtype=float)
        except (TypeError, ValueError) as error:
            raise GeometryError("positions must be a finite (n, 3) array") from error
        if made.size == 0:
            return []
        if made.ndim != 2 or made.shape[1] not in (2, 3) or not np.all(np.isfinite(made)):
            raise GeometryError("positions must be a finite (n, 2) or (n, 3) array")
        if made.shape[1] == 2:
            made = np.column_stack((made, np.zeros(len(made))))
        identifiers = [self._allocate("vertex") for _ in range(len(made))]
        for identifier, position in zip(identifiers, made):
            self._put_entity("vertex", Vertex(identifier, position))
        return identifiers

    @_transactional
    def add_line(self, start: int, end: int) -> int:
        """Connect two points with a straight line."""

        self._require_vertex(start)
        self._require_vertex(end)
        if start == end:
            raise GeometryError("a line needs two distinct points")
        if float(
            np.linalg.norm(
                self.vertices[end].position - self.vertices[start].position
            )
        ) <= 0.0:
            raise GeometryError("a line needs two spatially distinct points")
        return self._add_edge(start, end, Straight())

    @_transactional
    def add_lines(self, endpoint_pairs: Iterable[Sequence[int]]) -> List[int]:
        """Create validated straight edges in one transaction."""

        pairs = tuple(
            tuple(validate_local_id(value, name="straight-edge endpoint ID") for value in pair)
            for pair in endpoint_pairs
        )
        for pair in pairs:
            if len(pair) != 2:
                raise GeometryError("each straight-edge pair requires two vertex IDs")
            start, end = pair
            self._require_vertex(start)
            self._require_vertex(end)
            if start == end or float(
                np.linalg.norm(self.vertices[end].position - self.vertices[start].position)
            ) <= 0.0:
                raise GeometryError("a line needs two spatially distinct points")
        return [self._add_edge(start, end, Straight()) for start, end in pairs]

    @_transactional
    def add_arc(self, start: int, via: int, end: int) -> int:
        """Connect two points with a circular arc through a third point."""

        self._require_vertex(start)
        self._require_vertex(via)
        self._require_vertex(end)
        if len({start, via, end}) != 3:
            raise GeometryError("an arc needs three distinct points")
        # Resolve now so a bad arc is rejected at modelling time rather than
        # at mesh time, where the diagnostic would be far from the cause.
        arc_frame(
            self.vertices[start].position,
            self.vertices[via].position,
            self.vertices[end].position,
        )
        return self._add_edge(start, end, Arc(via_vertex=via))

    @_transactional
    def add_spline(
        self, start: int, control_vertices: Sequence[int], end: int
    ) -> int:
        """Connect two vertices with a lightweight Bezier spline."""

        self._require_vertex(start)
        self._require_vertex(end)
        controls = tuple(int(vertex) for vertex in control_vertices)
        for vertex in controls:
            self._require_vertex(vertex)
        if start == end or len({start, *controls, end}) < 2:
            raise GeometryError("a spline needs two distinct end points")
        return self._add_edge(start, end, Spline(controls))

    @_transactional
    def add_polyline(self, vertex_ids: Sequence[int], close: bool = False) -> List[int]:
        """Connect a run of points with straight lines."""

        ids = list(vertex_ids)
        if len(ids) < 2:
            raise GeometryError("a polyline needs at least two points")
        pairs = list(zip(ids, ids[1:]))
        if close:
            pairs.append((ids[-1], ids[0]))
        return [self.add_line(a, b) for a, b in pairs]

    def _add_edge(self, start: int, end: int, curve: CurveShape) -> int:
        edge_id = self._allocate("edge")
        self._put_entity(
            "edge", Edge(id=edge_id, start=start, end=end, curve=curve)
        )
        return edge_id

    def _check_plane_nurbs_ends(self, start_point, end_point, curve) -> None:
        """The ends of a plane x NURBS curve are certified section roots (algebraic): each vertex
        must lie within the tolerance of every point of its end root's world enclosure (sound,
        B1-P2; also checked when a document is loaded, B1-P3)."""
        for vertex, which in ((np.asarray(start_point, dtype=float), 0), (np.asarray(end_point, dtype=float), 1)):
            low, high = curve.end_box(which)
            corners = np.array([[low[k] if (index >> k) & 1 == 0 else high[k] for k in range(3)]
                                for index in range(8)])
            scale = float(np.linalg.norm(high - low)) + float(np.linalg.norm(vertex))
            tolerance = self.tolerance.effective_curve_fit_residual(max(scale, 1.0))
            if float(np.max(np.linalg.norm(corners - vertex, axis=1))) > tolerance:
                raise GeometryError("plane x NURBS curve ends do not match topology vertices")

    @_transactional
    def add_curve(self, start: int, end: int, curve: CurveShape) -> int:
        """Add an analytic curve with topology endpoints matching its definition."""
        start_point, end_point = self.vertex_position(start), self.vertex_position(end)
        if not isinstance(curve, EXACT_CURVES):
            raise GeometryError("add_curve expects an EllipticArc, CylinderIntersectionCurve, QuadricIntersectionCurve, "
                                "BezierQuadricCurve or NurbsCurve")
        from .nurbs import CurveOnSurface, NurbsCurve
        from .support_curves import PlaneNurbsCurve
        from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
        if isinstance(curve, (PlaneNurbsCurve,NurbsSurfaceIntersectionCurve)):
            self._check_plane_nurbs_ends(start_point, end_point, curve)
            return self._add_edge(start, end, curve)
        if isinstance(curve, (NurbsCurve, CurveOnSurface)):
            # Edge ends are topology and must coincide with the curve's ends: decided exactly on
            # the stored vertices and the exact rational curve ends (architecture 3.4, T1).
            if curve.dimension != 3:
                raise GeometryError("a model edge needs a 3D NURBS curve")
            ends = (curve.exact_point(0), curve.exact_point(1))
            scale = math.sqrt(float(sum((b - a) ** 2 for a, b in zip(*ends))))
            tolerance = Fraction(self.tolerance.effective_curve_fit_residual(scale))
            for vertex, point in zip((start_point, end_point), ends):
                if sum((Fraction(float(v)) - c) ** 2 for v, c in zip(vertex, point)) > tolerance * tolerance:
                    raise GeometryError("NURBS curve ends do not match topology vertices")
            return self._add_edge(start, end, curve)
        expected = curve.evaluate(np.asarray((0., 1.)))
        scale = float(np.linalg.norm(expected[1]-expected[0]))
        if np.any(np.linalg.norm(expected-(start_point, end_point), axis=1) > self.tolerance.effective_curve_fit_residual(scale)):
            raise GeometryError("analytic curve endpoints do not match topology vertices")
        return self._add_edge(start, end, curve)

    @_transactional
    def add_face(
        self,
        edge_ids: Sequence[int],
        corners: Sequence[int] | None = None,
        *,
        surface: Surface | None = None,
    ) -> int:
        """Create a plate bounded by a closed loop of edges.

        The edges may be given in any order and any direction; the loop is
        ordered here.  ``corners`` optionally overrides the four loop indices
        where the sides begin, for faces whose corners are not obvious from
        boundary turn angle.
        """

        loop = self._order_loop(edge_ids)
        if corners is None:
            resolved = self._detect_corners(loop) if len(loop) >= 4 else ()
        else:
            resolved = self._validate_corners(tuple(int(c) for c in corners), len(loop))
        return self._add_face_from_loop(loop, resolved, surface=surface)

    @_transactional
    def add_faces(
        self,
        edge_loops: Iterable[Sequence[int]],
        *,
        corners: Iterable[Sequence[int] | None] | None = None,
        surfaces: Iterable[Surface | None] | None = None,
    ) -> List[int]:
        """Create many faces with one outer commit and deterministic ordering."""

        loops = tuple(
            tuple(validate_local_id(value, name="face edge ID") for value in loop)
            for loop in edge_loops
        )
        made_corners = (None,) * len(loops) if corners is None else tuple(corners)
        made_surfaces = (None,) * len(loops) if surfaces is None else tuple(surfaces)
        if len(made_corners) != len(loops) or len(made_surfaces) != len(loops):
            raise GeometryError("face corners/surfaces must match the number of loops")
        return [
            self.add_face(loop, item_corners, surface=surface)
            for loop, item_corners, surface in zip(loops, made_corners, made_surfaces)
        ]

    def entity_bounds_many(
        self, keys: Iterable[EntityKey]
    ) -> Tuple[tuple[float, ...] | None, ...]:
        """Return conservative bounds for many geometry keys in input order."""

        made: List[EntityKey] = []
        for raw in keys:
            try:
                kind, identifier = raw
            except (TypeError, ValueError) as error:
                raise GeometryError("bounding-box keys must be (kind, ID) pairs") from error
            kind = validate_entity_kind(kind)
            identifier = validate_local_id(identifier, name="bounding-box entity ID")
            if kind not in ("vertex", "edge", "face"):
                raise GeometryError("bounding boxes require geometry entity keys")
            if not self._contains_entity(kind, identifier):
                raise GeometryError(f"no {kind} {identifier}")
            made.append((kind, identifier))
        return tuple(self._entity_bounds(key) for key in made)

    def bounds(self, keys: Iterable[EntityKey] | None = None) -> tuple[float, ...] | None:
        """Union AABB for selected geometry, or the complete model."""

        selected = (
            tuple(
                (kind, identifier)
                for kind in ("vertex", "edge", "face")
                for identifier in self._entity_store(kind)
            )
            if keys is None
            else tuple(keys)
        )
        values = [value for value in self.entity_bounds_many(selected) if value is not None]
        if not values:
            return None
        array = np.asarray(values, dtype=float)
        return (*array[:, :3].min(axis=0), *array[:, 3:].max(axis=0))

    def order_loop(self, edge_ids: Sequence[int]) -> Tuple[OrientedEdge, ...]:
        """Order an unordered edge set into a closed, oriented boundary loop."""

        return self._order_loop(edge_ids)

    @_transactional
    def add_face_from_loop(
        self,
        loop: Sequence[OrientedEdge],
        corners: Sequence[int] | None = None,
        *,
        surface: Surface | None = None,
    ) -> int:
        """Create a face from an explicit oriented loop and corner positions.

        Used by the decomposition tools, which know exactly where the corners
        belong and must not leave it to turn-angle detection.
        """

        ordered = tuple(loop)
        if len(ordered) < 3:
            raise GeometryError("a face needs at least three edges")
        for item in ordered:
            self._require_edge(item.edge)
        for current, following in zip(ordered, ordered[1:] + ordered[:1]):
            if self.oriented_end_vertex(current) != self.oriented_start_vertex(
                following
            ):
                raise GeometryError(
                    f"loop is not continuous at edge {following.edge}"
                )
        return self._add_face_from_loop(
            ordered,
            () if corners is None else self._validate_corners(
                tuple(int(c) for c in corners), len(ordered)
            ),
            surface=surface,
        )

    def _require_nurbs_face_loops(self, surface, loops) -> None:
        """Architecture 3.3: every edge of a NURBS face is a curve on that support, chained in the chart.

        Each oriented edge's curve is a ``CurveOnSurface`` on this support with
        the identity transform, and consecutive edges meet at the same exact
        chart point (pcurve ends compared in exact arithmetic); otherwise the
        face is refused (4.9: NURBS-face edge without an exact chart curve).
        """
        from .nurbs import CurveOnSurface, _IDENTITY
        from .support_curves import PlaneNurbsCurve
        for loop in loops:
            from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
            if any(isinstance(self.edges[item.edge].curve,NurbsSurfaceIntersectionCurve) for item in loop):
                for item in loop:
                    curve = self.edges[item.edge].curve
                    if isinstance(curve,NurbsSurfaceIntersectionCurve):
                        curve.for_support(surface)
                    elif not isinstance(curve,CurveOnSurface) or curve.support != surface or curve.transform != _IDENTITY:
                        raise GeometryError('intersection trim loop has an unsupported boundary curve')
                continue
            if any(isinstance(self.edges[item.edge].curve, PlaneNurbsCurve) for item in loop):
                # loops with plane x NURBS section edges: the curves must be on this support; their
                # chart continuity (algebraic section ends) is decided in validation (B1-P4c)
                for item in loop:
                    curve = self.edges[item.edge].curve
                    if isinstance(curve, PlaneNurbsCurve) and curve.surface != surface:
                        raise GeometryError(f"edge {item.edge} of a NURBS face is a section curve of another "
                                            "surface")
                continue
            charts = []
            for oriented in loop:
                curve = self.edges[oriented.edge].curve
                if (not isinstance(curve, CurveOnSurface) or curve.support != surface
                        or curve.transform != _IDENTITY):
                    raise GeometryError(f"edge {oriented.edge} of a NURBS face is not an exact chart curve "
                                        "on the face's support")
                first, last = curve.pcurve.exact_point(0), curve.pcurve.exact_point(1)
                charts.append((first, last) if oriented.forward else (last, first))
            for (_start, end), (start, _end) in zip(charts, charts[1:] + charts[:1]):
                if end != start:
                    raise GeometryError("the trim loop of a NURBS face is not continuous in the chart")

    def _add_face_from_loop(
        self,
        loop: Tuple[OrientedEdge, ...],
        corners: Tuple[int, ...],
        *,
        surface: Surface | None = None,
    ) -> int:
        from .nurbs import NurbsSurface
        if isinstance(surface, NurbsSurface):
            self._require_nurbs_face_loops(surface, (loop,))
        face_id = self._allocate("face")
        self._put_entity(
            "face",
            Face(
                id=face_id,
                loop=loop,
                corners=corners,
                surface=surface or (CoonsSurface() if len(corners) == 4 else None),
            ),
        )
        return face_id

    @_transactional
    def add_plate(self, vertex_ids: Sequence[int]) -> int:
        """Create a plate directly from an ordered ring of points.

        Convenience for the common case: the lines are created too.
        """

        edge_ids = self.add_polyline(vertex_ids, close=True)
        face_id = self.add_face(edge_ids)
        corners = [self.vertex_position(vertex_id) for vertex_id in vertex_ids[:4]]
        if len(corners) >= 3:
            origin = corners[0]
            u_vector = corners[1] - origin
            v_vector = corners[-1] - origin
            if float(np.linalg.norm(np.cross(u_vector, v_vector))) > 1.0e-14:
                self._put_entity(
                    "face",
                    replace(
                        self.faces[face_id],
                        surface=Plane(origin, u_vector, v_vector),
                    ),
                )
        return face_id

    def validate_topology(self) -> Tuple[str, ...]:
        """Return deterministic topology errors without mutating the model."""

        from .r4_trim_membership import replay_interior_edges, stored_face_validation

        errors: List[str] = []
        for vertex_id, vertex in sorted(self.vertices.items()):
            if vertex.id != vertex_id:
                errors.append(f"vertex key {vertex_id} does not match ID {vertex.id}")
            if vertex.position.shape != (3,) or not np.all(np.isfinite(vertex.position)):
                errors.append(f"vertex {vertex_id} has invalid coordinates")
        for edge_id, edge in sorted(self.edges.items()):
            if edge.id != edge_id:
                errors.append(f"edge key {edge_id} does not match ID {edge.id}")
            for vertex_id in (edge.start, edge.end):
                if vertex_id not in self.vertices:
                    errors.append(f"edge {edge_id} references missing vertex {vertex_id}")
            if edge.start == edge.end:
                errors.append(f"edge {edge_id} has coincident topology endpoints")
            if edge.start in self.vertices and edge.end in self.vertices:
                start = self.vertices[edge.start].position
                end = self.vertices[edge.end].position
                length = float(np.linalg.norm(end - start))
                if length <= self.tolerance.effective_length(length):
                    errors.append(f"edge {edge_id} has zero geometric length")
            if isinstance(edge.curve, Arc) and edge.curve.via_vertex not in self.vertices:
                errors.append(
                    f"edge {edge_id} references missing arc via vertex {edge.curve.via_vertex}"
                )
            elif (
                isinstance(edge.curve, Arc)
                and edge.start in self.vertices
                and edge.end in self.vertices
                and edge.curve.via_vertex in self.vertices
            ):
                try:
                    arc_frame(
                        self.vertices[edge.start].position,
                        self.vertices[edge.curve.via_vertex].position,
                        self.vertices[edge.end].position,
                    )
                except (ValueError, GeometryError) as error:
                    errors.append(f"edge {edge_id} has invalid arc geometry: {error}")
            if isinstance(edge.curve, EXACT_CURVES) and edge.start in self.vertices and edge.end in self.vertices:
                try:
                    expected = edge.curve.evaluate(np.asarray((0., 1.)))
                    actual = np.asarray((self.vertex_position(edge.start), self.vertex_position(edge.end)))
                    scale = float(np.linalg.norm(expected[1]-expected[0]))
                    if np.any(np.linalg.norm(expected-actual, axis=1) > self.tolerance.effective_curve_fit_residual(scale)):
                        errors.append(f"edge {edge_id} analytic endpoints disagree with topology")
                except GeometryError as error:
                    errors.append(f"edge {edge_id} has invalid analytic geometry: {error}")
            if isinstance(edge.curve, Spline):
                for vertex_id in edge.curve.control_vertices:
                    if vertex_id not in self.vertices:
                        errors.append(
                            f"edge {edge_id} references missing spline control vertex {vertex_id}"
                        )
        for face_id, face in sorted(self.faces.items()):
            if face.id != face_id:
                errors.append(f"face key {face_id} does not match ID {face.id}")
            if face.corners:
                if (
                    len(face.corners) != 4
                    or len(set(face.corners)) != 4
                    or tuple(sorted(face.corners)) != face.corners
                    or any(index < 0 or index >= len(face.loop) for index in face.corners)
                ):
                    errors.append(f"face {face_id} has invalid mapped corners")
            loops = (face.loop,) + tuple(face.holes)
            for loop_index, loop in enumerate(loops):
                if not loop:
                    errors.append(f"face {face_id} has an empty loop {loop_index}")
                    continue
                minimum = 3 if loop_index == 0 else 2
                if len(loop) < minimum:
                    errors.append(
                        f"face {face_id} loop {loop_index} needs at least "
                        f"{minimum} edges"
                    )
                for item in loop:
                    if item.edge not in self.edges:
                        errors.append(f"face {face_id} references missing edge {item.edge}")
                if len({item.edge for item in loop}) != len(loop):
                    errors.append(f"face {face_id} loop {loop_index} repeats an edge")
                existing = [item for item in loop if item.edge in self.edges]
                for current, following in zip(existing, existing[1:] + existing[:1]):
                    if self.oriented_end_vertex(current) != self.oriented_start_vertex(following):
                        errors.append(f"face {face_id} loop {loop_index} is discontinuous")
                        break
            all_edges = [item.edge for loop in loops for item in loop]
            if len(set(all_edges)) != len(all_edges):
                errors.append(
                    f"face {face_id} reuses an edge across outer and inner loops"
                )
            if not any(
                message.startswith(f"face {face_id} ") for message in errors
            ):
                with stored_face_validation(self, face_id):
                    checks = FACE_CHECKS.get()
                    errors.extend(self._validate_face_geometry(face_id) if checks is None
                                  else checks.problems(self, face_id))
        keys = self.entity_keys()
        for name, members in sorted(self.groups.items()):
            for reference in sorted(members, key=lambda item: (item.kind, item.id)):
                if (reference.kind, reference.id) not in keys and reference not in self._replacement_history:
                    errors.append(f"group {name!r} references missing entity {reference}")
        for reference in sorted(self.tags, key=lambda item: (item.kind, item.id)):
            if (reference.kind, reference.id) not in keys and reference not in self._replacement_history:
                errors.append(f"tags reference missing entity {reference}")
        errors.extend(self._validate_replacement_history())
        from .solid_regions import validate_regions
        errors.extend(validate_regions(self))
        try:
            replay_interior_edges(self, self._validate_interior_edges)
        except GeometryError as error:
            errors.append(str(error))
        return tuple(errors)

    @staticmethod
    def _segments_intersect_2d(
        first_start: np.ndarray,
        first_end: np.ndarray,
        second_start: np.ndarray,
        second_end: np.ndarray,
        tolerance: float,
    ) -> bool:
        """Whether two bounded planar segments touch or cross."""

        def cross(first: np.ndarray, second: np.ndarray) -> float:
            return float(first[0] * second[1] - first[1] * second[0])

        first = first_end - first_start
        second = second_end - second_start
        first_length = float(np.linalg.norm(first))
        second_length = float(np.linalg.norm(second))
        if not np.all(np.isfinite((first_length, second_length, tolerance))) or tolerance < 0:
            return True
        if first_length <= tolerance or second_length <= tolerance:
            # Degenerate validation segments cannot establish a valid boundary.
            return True
        denominator = cross(first, second)
        offset = second_start - first_start
        first_slack = tolerance / first_length
        second_slack = tolerance / second_length
        # Cross products have units of length squared; parameter slack is
        # dimensionless. Mixing these previously rejected tiny valid plates.
        if abs(denominator) <= tolerance * max(first_length, second_length):
            start_side = cross(offset, first)
            end_side = cross(second_end - first_start, first)
            side_tolerance = tolerance * first_length
            if ((start_side > side_tolerance and end_side > side_tolerance)
                    or (start_side < -side_tolerance and end_side < -side_tolerance)):
                return False
            axis = int(np.argmax(np.abs(first)))
            if abs(float(first[axis])) <= tolerance:
                return float(np.linalg.norm(first_start - second_start)) <= tolerance
            interval = sorted(
                (
                    float((second_start[axis] - first_start[axis]) / first[axis]),
                    float((second_end[axis] - first_start[axis]) / first[axis]),
                )
            )
            return max(0.0, interval[0]) <= min(1.0, interval[1]) + first_slack
        first_parameter = cross(offset, second) / denominator
        second_parameter = cross(offset, first) / denominator
        return (
            -first_slack <= first_parameter <= 1.0 + first_slack
            and -second_slack <= second_parameter <= 1.0 + second_slack
        )

    @staticmethod
    def _segment_pairs_possible(
        first_start: np.ndarray,
        first_end: np.ndarray,
        second_start: np.ndarray,
        second_end: np.ndarray,
        tolerance: float,
    ) -> np.ndarray:
        """Pairs that :meth:`_segments_intersect_2d` might report as touching.

        Rows are segment pairs. The mask is only a filter: a ``False`` entry is
        a pair the exact predicate certainly rejects, by one of three margins
        wide enough to absorb floating-point error: well-conditioned
        crossings whose bounding boxes are farther apart than the tolerance
        allows, parallel-branch pairs whose bounding boxes are apart (the
        collinear stretches of one sampled straight edge) and parallel-branch
        pairs wholly on one side of the first line. Everything else, including
        degenerate, non-finite and near-parallel pairs, stays ``True`` for the
        exact predicate.
        """
        keep = np.ones(len(first_start), dtype=bool)
        if not (np.isfinite(tolerance) and tolerance > 0.0) or not len(keep):
            return keep
        with np.errstate(all="ignore"):
            everything = np.vstack((first_start, first_end, second_start, second_end))
            extent = float(np.max(np.ptp(everything, axis=0)))
            # Margins below assume coordinate differences carry relative error
            # of a few ulp; otherwise leave every pair to the exact predicate.
            if not np.isfinite(extent) or 64.0 * np.finfo(float).eps * extent > 0.01 * tolerance:
                return keep
            first = first_end - first_start
            second = second_end - second_start
            first_length = np.hypot(first[:, 0], first[:, 1])
            second_length = np.hypot(second[:, 0], second[:, 1])
            longest = np.maximum(first_length, second_length)
            denominator = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
            measurable = (
                np.isfinite(first_length)
                & np.isfinite(second_length)
                & (first_length > 1.02 * tolerance)
                & (second_length > 1.02 * tolerance)
            )
            # Well-conditioned crossing: intersections of the supporting lines
            # lie within one tolerance of both segments, so the segment boxes
            # can be at most two tolerances apart (plus rounding).
            crossing = (
                measurable
                & (denominator > 1.02 * tolerance * longest)
                & (denominator > 1.0e-3 * first_length * second_length)
            )
            low_first = np.minimum(first_start, first_end)
            high_first = np.maximum(first_start, first_end)
            low_second = np.minimum(second_start, second_end)
            high_second = np.maximum(second_start, second_end)
            gap = np.max(
                np.maximum(low_second - high_first, low_first - high_second), axis=1
            )
            margin = 4.0 * tolerance + 1.0e-11 * extent
            keep &= ~(crossing & (gap > margin))
            # Parallel branch: the exact predicate touches two such segments
            # only when they overlap along their direction within the
            # tolerance, which separated bounding boxes exclude.
            parallel = measurable & (denominator <= 0.98 * tolerance * longest)
            keep &= ~(parallel & (gap > margin))
            # Both ends of the second segment strictly beyond the side
            # tolerance of the first line, on the same side.
            start_side = (
                (second_start[:, 0] - first_start[:, 0]) * first[:, 1]
                - (second_start[:, 1] - first_start[:, 1]) * first[:, 0]
            )
            end_side = (
                (second_end[:, 0] - first_start[:, 0]) * first[:, 1]
                - (second_end[:, 1] - first_start[:, 1]) * first[:, 0]
            )
            side_tolerance = 1.01 * tolerance * first_length
            keep &= ~(
                parallel
                & (
                    ((start_side > side_tolerance) & (end_side > side_tolerance))
                    | ((start_side < -side_tolerance) & (end_side < -side_tolerance))
                )
            )
        return keep

    @classmethod
    def _polygon_self_intersects(
        cls, polygon: np.ndarray, tolerance: float = 1.0e-10
    ) -> bool:
        count = len(polygon)
        if count >= 6:
            first_index, second_index = np.triu_indices(count, k=2)
            keep = ~((first_index == 0) & (second_index == count - 1))
            first_index, second_index = first_index[keep], second_index[keep]
            following = np.roll(polygon, -1, axis=0)
            possible = cls._segment_pairs_possible(
                polygon[first_index], following[first_index],
                polygon[second_index], following[second_index], tolerance,
            )
            for first, second in zip(
                first_index[possible].tolist(), second_index[possible].tolist()
            ):
                if cls._segments_intersect_2d(
                    polygon[first],
                    following[first],
                    polygon[second],
                    following[second],
                    tolerance,
                ):
                    return True
            return False
        for first in range(count):
            first_next = (first + 1) % count
            for second in range(first + 1, count):
                second_next = (second + 1) % count
                if (
                    first == second
                    or first_next == second
                    or second_next == first
                ):
                    continue
                if cls._segments_intersect_2d(
                    polygon[first],
                    polygon[first_next],
                    polygon[second],
                    polygon[second_next],
                    tolerance,
                ):
                    return True
        return False

    def _validation_loop_points(
        self, loop: Sequence[OrientedEdge]
    ) -> np.ndarray:
        points: List[np.ndarray] = []
        for item in loop:
            edge = self.edges[item.edge]
            # Circular arcs are analytical and four quarter-parameter spans
            # are sufficient to qualify their trim winding and residual on an
            # analytical support.  Keep the denser fallback for splines,
            # whose shape is not fixed by three defining vertices.
            count = (
                3
                if isinstance(edge.curve, Straight)
                else 5
                if isinstance(edge.curve, Arc)
                else 17
            )
            samples = self.sample_edge(item.edge, np.linspace(0.0, 1.0, count))
            if not item.forward:
                samples = samples[::-1]
            points.extend(samples[:-1])
        return np.asarray(points, dtype=float)

    def _topology_coons_outer_loop_uv(
        self, face_id: int, samples_per_edge: Sequence[int]
    ) -> np.ndarray:
        """Exact construction UV for a four-side topology Coons outer loop.

        Side fractions use the same cumulative edge-length convention as
        :meth:`_chain_point_and_derivative`.  Values are then restored to the
        original ``Face.loop`` order because the first mapped corner need not
        be loop position zero.
        """

        face = self._require_face(face_id)
        if len(face.corners) != 4:
            raise GeometryError(
                f"face {face_id} has no four-side topology parameterization"
            )
        counts = tuple(int(value) for value in samples_per_edge)
        if len(counts) != len(face.loop) or any(value < 2 for value in counts):
            raise GeometryError("topology Coons sampling must cover every edge")

        count = len(face.loop)
        sides = face.sides()
        position_by_edge = {
            item.edge: position for position, item in enumerate(face.loop)
        }
        if len(position_by_edge) != count:
            raise GeometryError("topology Coons outer loop reuses an edge")
        by_position: List[np.ndarray | None] = [None] * count
        for side_index, side in enumerate(sides):
            positions = tuple(position_by_edge[item.edge] for item in side)
            if any(
                face.loop[position] != item
                for position, item in zip(positions, side)
            ):
                raise GeometryError("topology Coons sides do not match the outer loop")
            lengths = np.asarray(
                [self.edge_length(item.edge) for item in side],
                dtype=float,
            )
            total = float(lengths.sum())
            if (
                not np.all(np.isfinite(lengths))
                or np.any(lengths <= 0.0)
                or not np.isfinite(total)
                or total <= 0.0
            ):
                raise GeometryError("topology Coons side has invalid edge lengths")

            cumulative = 0.0
            for position, length in zip(positions, lengths):
                local = np.linspace(0.0, 1.0, counts[position])[:-1]
                fraction = (cumulative + local * float(length)) / total
                zeros = np.zeros_like(fraction)
                ones = np.ones_like(fraction)
                if side_index == 0:
                    values = np.column_stack((fraction, zeros))
                elif side_index == 1:
                    values = np.column_stack((ones, fraction))
                elif side_index == 2:
                    values = np.column_stack((1.0 - fraction, ones))
                else:
                    values = np.column_stack((zeros, 1.0 - fraction))
                by_position[position] = values
                cumulative += float(length)

        if any(values is None for values in by_position):
            raise GeometryError("topology Coons sides do not cover the outer loop")
        return np.vstack(by_position)  # type: ignore[arg-type]

    def _straight_loop_self_intersects_3d(self, points: np.ndarray) -> bool:
        """Fail-closed qualified intersection check for a straight 3D loop."""

        try:
            made = np.asarray(points, dtype=float)
            if (
                made.ndim != 2
                or made.shape[1:] != (3,)
                or len(made) < 3
                or not np.all(np.isfinite(made))
            ):
                return True
            extent = feature_extent(made)
            distance_tolerance = self.tolerance.effective_length(extent)
            if not np.isfinite(distance_tolerance) or distance_tolerance <= 0.0:
                return True
            count = len(made)
            for first in range(count):
                first_next = (first + 1) % count
                for second in range(first + 1, count):
                    second_next = (second + 1) % count
                    if (
                        first == second
                        or first_next == second
                        or second_next == first
                    ):
                        continue
                    result = qualified_segment_segment(
                        made[first],
                        made[first_next],
                        made[second],
                        made[second_next],
                        policy=self.tolerance,
                        characteristic_length=extent,
                    )
                    # DISJOINT is deliberately the sole accepting outcome.
                    # Every intersection, uncertainty, malformed result, and
                    # future result-algebra extension rejects fail closed.
                    if (
                        not isinstance(result, IntersectionResult)
                        or result.kind is not IntersectionKind.DISJOINT
                    ):
                        return True
            return False
        except Exception:
            return True

    def _validate_face_geometry(self, face_id: int) -> List[str]:
        """Validate trim geometry after its topology references are known valid."""

        face = self.faces[face_id]
        if type(face.surface) in (Cylinder,Cone):
            from .r4_periodic_chart import validate_authored_angular_face
            verdict = validate_authored_angular_face(self,face_id)
            if verdict is not None:
                return verdict
        loops = (face.loop,) + tuple(face.holes)
        from .nurbs import NurbsSurface
        from .nurbs_sweep_chart import has_sweep_chart, chart_model
        if has_sweep_chart(face):
            try:
                view = chart_model(self, face_id)
                from .nurbs_section_faces import has_section_edges, validate_nurbs_section_face
                if has_section_edges(view, view.faces[face_id]):
                    return validate_nurbs_section_face(view, face_id)
                GeometryModel._require_nurbs_face_loops(view, view.support, loops)
                return GeometryModel._validate_nurbs_trims(view, face_id, view.support, loops)
            except GeometryError as error:
                return [f'face {face_id}: {error}']
        if isinstance(face.surface, NurbsSurface):
            from .nurbs_intersection_faces import has_intersection_edges, validate_intersection_face
            if has_intersection_edges(self,face):
                return validate_intersection_face(self,face_id)
            # Chart polygons straight from the pcurves (no world inversion, architecture 4.6).
            from .nurbs_section_faces import has_section_edges as _nurbs_sections, validate_nurbs_section_face
            if _nurbs_sections(self, face):
                return validate_nurbs_section_face(self, face_id)        # B1-P4c
            try:
                self._require_nurbs_face_loops(face.surface, loops)
            except GeometryError as error:
                return [f"face {face_id}: {error}"]
            return self._validate_nurbs_trims(face_id, face.surface, loops)
        from .section_faces import has_section_edges, validate_plane_section_face
        if has_section_edges(self, face):
            # plane faces trimmed by plane x NURBS section curves: certified, no sampling (B1-P4b)
            if not isinstance(face.surface, Plane):
                return [f"face {face_id} has plane x NURBS section edges but no plane or NURBS support"]
            return validate_plane_section_face(self, face_id)
        from .curves import has_certified_boundary
        if has_certified_boundary(self, face):
            from .in_plane_curves import validate_in_plane_face
            # plane faces trimmed by lines and curves of NURBS surfaces in the plane: certified, and the sampled check below
            # as for other curves, so it still refuses what it did (such as samples closer than the length tolerance on a fold)
            problems = validate_in_plane_face(self, face_id)
            if problems:
                return problems
        if isinstance(face.surface, Plane) and all(
            isinstance(self.edges[item.edge].curve, Straight)
            for loop in loops
            for item in loop
        ):
            if len(loops) == 1 and len(face.loop) == 4:
                return self._validate_planar_straight_quad_geometry(face_id)
            return self._validate_planar_straight_face_geometry(face_id)
        points_3d = [self._validation_loop_points(loop) for loop in loops]
        if any(len(points) < 3 for points in points_3d):
            return []

        combined = np.vstack(points_3d)
        origin = combined.mean(axis=0)
        _values, singular, vectors = np.linalg.svd(combined - origin)
        extent = float(np.linalg.norm(np.ptp(combined, axis=0)))
        planar = len(singular) < 3 or float(singular[-1]) <= self.tolerance.effective_surface_residual(extent)
        surface = face.surface
        support_uv: np.ndarray | None = None
        if surface is not None and not (
            isinstance(surface, CoonsSurface) and not surface.has_boundaries
        ):
            try:
                if isinstance(surface, (Plane, Cylinder, Cone)):
                    support_uv = self._builtin_local_uv_many(surface, combined)
                    if isinstance(surface, Cone):
                        support_uv = self._regularize_apex_uv(
                            surface, support_uv, [len(points) for points in points_3d]
                        )
                    projected = _evaluate_surface_many(surface, support_uv)
                elif isinstance(surface, ExtrudedSurface):
                    support_uv = surface.local_uv_many(combined)
                    projected = surface.evaluate_many(support_uv)
                else:
                    support_uv = np.asarray(
                        [surface.local_uv(point) for point in combined],
                        dtype=float,
                    )
                    projected = np.asarray(
                        [surface.evaluate(*uv) for uv in support_uv],
                        dtype=float,
                    )
                if np.any(
                    np.linalg.norm(projected - combined, axis=1)
                    > self.tolerance.effective_surface_residual(extent)
                ):
                    return [
                        f"face {face_id} boundary is inconsistent with its explicit surface"
                    ]
            except (ValueError, GeometryError, np.linalg.LinAlgError) as error:
                return [f"face {face_id} has invalid surface geometry: {error}"]
        if planar:
            polygons = [
                np.column_stack(
                    ((points - origin) @ vectors[0], (points - origin) @ vectors[1])
                )
                for points in points_3d
            ]
        elif surface is not None and not (
            isinstance(surface, CoonsSurface) and not surface.has_boundaries
        ):
            try:
                if support_uv is None:
                    support_uv = np.asarray(
                        [surface.local_uv(point) for point in combined],
                        dtype=float,
                    )
                boundaries = np.cumsum([len(points) for points in points_3d])[:-1]
                polygons = list(np.split(support_uv, boundaries))
            except (ValueError, GeometryError, np.linalg.LinAlgError) as error:
                return [f"face {face_id} has invalid surface geometry: {error}"]
        elif (
            isinstance(surface, CoonsSurface)
            and not surface.has_boundaries
            and len(face.corners) == 4
            and not face.holes
            and all(
                isinstance(self.edges[item.edge].curve, Straight)
                for item in face.loop
            )
        ):
            if self._straight_loop_self_intersects_3d(points_3d[0]):
                return [f"face {face_id} loop 0 self-intersects"]
            try:
                polygons = [
                    self._topology_coons_outer_loop_uv(
                        face_id, (3,) * len(face.loop)
                    )
                ]
            except (ValueError, GeometryError, np.linalg.LinAlgError) as error:
                return [f"face {face_id} has invalid Coons geometry: {error}"]
        elif len(face.corners) == 4:
            try:
                polygons = [
                    self._validation_face_local_uv_many(face_id, points)
                    for points in points_3d
                ]
            except (ValueError, GeometryError, np.linalg.LinAlgError) as error:
                return [f"face {face_id} has invalid Coons geometry: {error}"]
        else:
            return [f"face {face_id} is non-planar and has no explicit surface"]

        return self._validate_trim_polygons(face_id, polygons, planar=planar)

    def _validate_nurbs_trims(self, face_id: int, surface, loops) -> List[str]:
        """Exact trim validation of a NURBS face in its chart (review A3b B-S2: sampled checks were wrong both ways).

        Within a loop, adjacent pcurves share exactly their joint and other
        pairs share nothing, and every pair is certified to meet only at those
        shared ends (``nurbs_audit``, exact chart hulls); hole pcurves share
        nothing with the outer loop or other holes; each hole lies strictly
        inside the outer loop and outside the other holes (exact containment of
        one of its chart vertices, ``nurbs_domain``). The loop's chart area must
        not vanish. Anything not certified is reported (the face is refused).
        """
        from .material_arrangement import ArrangementPath, MaterialDomain
        from .nurbs_audit import certify_only_shared_ends, certify_simple
        result: List[str] = []
        pcurves = [[self.edges[item.edge].curve.pcurve for item in loop] for loop in loops]
        ends = [[(pcurve.exact_point(0), pcurve.exact_point(1)) for pcurve in loop] for loop in pcurves]

        def shared(first, second):
            return {point for point in first if point in second}

        for index, loop in enumerate(pcurves):
            count = len(loop)
            for i, pcurve in enumerate(loop):
                mark = denial_mark()
                if certify_simple(pcurve) is not True:
                    note_entry(mark)
                    result.append(f"face {face_id} loop {index} edge {i} is not certified simple")
            for i in range(count):
                for j in range(i + 1, count):
                    adjacent = j == i + 1 or (i == 0 and j == count - 1)
                    common = shared(ends[index][i], ends[index][j])
                    if (len(common) != 1 if adjacent and count > 2 else bool(common) and not adjacent):
                        result.append(f"face {face_id} loop {index} self-intersects")
                        continue
                    mark = denial_mark()
                    if not certify_only_shared_ends(loop[i], loop[j]):
                        note_entry(mark)
                        result.append(f"face {face_id} loop {index} is not certified simple")
        for first in range(len(pcurves)):
            for second in range(first + 1, len(pcurves)):
                for a, pcurve_a in enumerate(pcurves[first]):
                    for b, pcurve_b in enumerate(pcurves[second]):
                        mark = denial_mark()
                        if shared(ends[first][a], ends[second][b]) or not certify_only_shared_ends(pcurve_a, pcurve_b):
                            if not shared(ends[first][a], ends[second][b]):
                                note_entry(mark)
                            result.append(f"face {face_id} loops {first} and {second} are not certified disjoint")
        if result:
            return result
        domain = MaterialDomain(face_id, surface, tuple(
            tuple(ArrangementPath(self.edges[item.edge].curve if item.forward
                                  else self.edges[item.edge].curve.subcurve(1.0, 0.0)) for item in loop)
            for loop in loops))
        tolerance = self.tolerance.length
        for index, loop in enumerate(domain.boundaries):
            corners = np.asarray([[float(value) for value in point] for pair in ends[index] for point in pair])
            extent = float(np.linalg.norm(np.ptp(corners, axis=0))) or 1.0
            area = domain.area_loop(loop, 1e-3 * extent * extent * _EPS_AREA)
            # Purely relative to the loop's chart extent: chart units are not model units
            # (review A3b round 3: a model-unit floor refused a large face on a scaled support).
            if abs(area) <= 1e-12 * extent * extent:
                result.append(f"face {face_id} loop {index} has zero area")
        for index in range(1, len(loops)):
            point = ends[index][0][0]                       # exact chart vertex (Fractions)
            if not domain.contains_loop(domain.boundaries[0], point, tolerance, boundary=False):
                result.append(f"face {face_id} hole {index} is not strictly inside the outer loop")
            for other in range(1, len(loops)):
                if other != index and domain.contains_loop(domain.boundaries[other], point, tolerance):
                    result.append(f"face {face_id} holes {index} and {other} overlap")
        return result

    def _nurbs_chart_loop_points(self, loop: Sequence[OrientedEdge], count: int = 17) -> np.ndarray:
        """Chart samples of a NURBS face loop from its pcurves (``count`` per edge, as other curved trims)."""
        points: List[np.ndarray] = []
        for item in loop:
            samples = self.edges[item.edge].curve.chart(np.linspace(0.0, 1.0, count))
            if not item.forward:
                samples = samples[::-1]
            points.extend(samples[:-1])
        return np.asarray(points, dtype=float)

    def _validate_trim_polygons(self, face_id: int, polygons, *, planar: bool) -> List[str]:
        """Zero-area, self-intersection and hole checks of trim polygons (planar or chart coordinates)."""
        result: List[str] = []
        for index, polygon in enumerate(polygons):
            following = np.roll(polygon, -1, axis=0)
            area = 0.5 * abs(
                float(
                    np.sum(
                        polygon[:, 0] * following[:, 1]
                        - following[:, 0] * polygon[:, 1]
                    )
                )
            )
            extent = float(np.linalg.norm(np.ptp(polygon, axis=0)))
            if area <= self.tolerance.effective_area(extent):
                result.append(f"face {face_id} loop {index} has zero area")
            if self._polygon_self_intersects(
                polygon, self.tolerance.effective_length(extent) if planar else self.tolerance.parameter
            ):
                result.append(f"face {face_id} loop {index} self-intersects")

        outer = polygons[0]
        for index, hole in enumerate(polygons[1:], start=1):
            if not all(
                self._point_in_polygon(point, outer, include_boundary=False)
                for point in hole
            ):
                result.append(
                    f"face {face_id} hole {index} is not strictly inside the outer loop"
                )
            if self._polygons_intersect(outer, hole):
                result.append(f"face {face_id} hole {index} intersects the outer loop")
        for first in range(1, len(polygons)):
            for second in range(first + 1, len(polygons)):
                if (
                    self._polygons_intersect(polygons[first], polygons[second])
                    or self._point_in_polygon(
                        polygons[first][0], polygons[second], include_boundary=True
                    )
                    or self._point_in_polygon(
                        polygons[second][0], polygons[first], include_boundary=True
                    )
                ):
                    result.append(
                        f"face {face_id} holes {first} and {second} overlap"
                    )
        return result

    @classmethod
    def _polygons_intersect(
        cls, first: np.ndarray, second: np.ndarray
    ) -> bool:
        if len(first) * len(second) >= 16:
            first_index = np.repeat(np.arange(len(first)), len(second))
            second_index = np.tile(np.arange(len(second)), len(first))
            first_following = np.roll(first, -1, axis=0)
            second_following = np.roll(second, -1, axis=0)
            possible = cls._segment_pairs_possible(
                first[first_index], first_following[first_index],
                second[second_index], second_following[second_index], 1.0e-10,
            )
            return any(
                cls._segments_intersect_2d(
                    first[a], first_following[a], second[b], second_following[b], 1.0e-10
                )
                for a, b in zip(
                    first_index[possible].tolist(), second_index[possible].tolist()
                )
            )
        for first_index in range(len(first)):
            for second_index in range(len(second)):
                if cls._segments_intersect_2d(
                    first[first_index],
                    first[(first_index + 1) % len(first)],
                    second[second_index],
                    second[(second_index + 1) % len(second)],
                    1.0e-10,
                ):
                    return True
        return False

    def _validate_replacement_history(self) -> List[str]:
        errors: List[str] = []
        keys = self.entity_keys()
        for old, replacements in sorted(
            self._replacement_history.items(),
            key=lambda item: (str(item[0].kind), item[0].id),
        ):
            if old.kind not in self._next_id or old.id <= 0 or old.id >= self._next_id[old.kind]:
                errors.append(f"replacement history references missing entity {old}")
                continue
            if (old.kind, old.id) in keys:
                errors.append(f"replacement history supersedes surviving entity {old}")
            for replacement in replacements:
                if replacement.kind != old.kind:
                    errors.append(
                        f"replacement history changes entity kind from {old} to {replacement}"
                    )
                    continue
                if (
                    replacement.id <= 0
                    or replacement.id >= self._next_id[replacement.kind]
                ):
                    errors.append(
                        f"replacement history references missing entity {replacement}"
                    )
                elif (
                    (replacement.kind, replacement.id) not in keys
                    and replacement not in self._replacement_history
                ):
                    errors.append(
                        "replacement history has an unresolved descendant "
                        f"{replacement}"
                    )

        visiting: Set[EntityRef] = set()
        visited: Set[EntityRef] = set()

        def visit(reference: EntityRef) -> None:
            if reference in visited or reference not in self._replacement_history:
                return
            if reference in visiting:
                errors.append(
                    f"replacement history contains a cycle at {reference}"
                )
                return
            visiting.add(reference)
            for descendant in self._replacement_history[reference]:
                visit(descendant)
            visiting.remove(reference)
            visited.add(reference)

        for reference in self._replacement_history:
            visit(reference)
        return errors

    # ------------------------------------------------------------------
    # operations
    # ------------------------------------------------------------------
    @_transactional
    def loft(self, first_edges, second_edges, *, reverse_first=False, reverse_second=False,
             first_start=0, second_start=0, flip_normal=False, cancellation_check=None):
        """Join ordered profiles on a canonical NURBS support, atomically.

        Unsupported or uncertifiable mappings refuse without changing topology.
        """
        from .loft import build_loft
        return build_loft(self, first_edges, second_edges, reverse_first=reverse_first,
                          reverse_second=reverse_second, first_start=first_start,
                          second_start=second_start, flip_normal=flip_normal,
                          cancellation_check=cancellation_check)

    @_transactional
    def extrude(
        self, edge_ids: Sequence[int], vector: Sequence[float]
    ) -> List[int]:
        """Sweep edges along a vector, producing one face per edge.

        Shared points between consecutive edges produce shared swept lines, so
        extruding a chain gives a strip of faces that is conformal by
        construction rather than by coincident-node merging.

        Curved profiles retain exact translated boundaries. The topology-backed
        Coons map between a curve and its translate is exactly C(u) + v*vector;
        no sampled ruled surface or planar corner approximation is introduced.
        """

        offset = np.asarray(vector, dtype=float)
        if offset.shape != (3,):
            raise GeometryError("extrusion vector must be a 3 component vector")
        from .nurbs import CurveOnSurface
        from .support_curves import PlaneNurbsCurve
        if any(isinstance(self._require_edge(edge_id).curve, (CurveOnSurface, PlaneNurbsCurve)) for edge_id in edge_ids):
            raise GeometryError("extruding an edge on a NURBS support is not supported (plan A3b B-S1)")
        if float(np.linalg.norm(offset)) <= 0.0:
            raise GeometryError("extrusion vector must be non-zero")

        swept_vertex: Dict[int, int] = {}
        swept_line: Dict[int, int] = {}

        def translated(vertex_id: int) -> int:
            if vertex_id not in swept_vertex:
                position = self.vertices[vertex_id].position + offset
                swept_vertex[vertex_id] = self.add_point(*position)
            return swept_vertex[vertex_id]

        def connector(vertex_id: int) -> int:
            if vertex_id not in swept_line:
                swept_line[vertex_id] = self.add_line(
                    vertex_id, translated(vertex_id)
                )
            return swept_line[vertex_id]

        face_ids: List[int] = []
        for edge_id in edge_ids:
            edge = self._require_edge(edge_id)
            start_top = translated(edge.start)
            end_top = translated(edge.end)
            if isinstance(edge.curve, Arc):
                via_top = translated(edge.curve.via_vertex)
                top_edge = self.add_arc(start_top, via_top, end_top)
            elif isinstance(edge.curve, Spline):
                controls = tuple(translated(vertex) for vertex in edge.curve.control_vertices)
                top_edge = self.add_spline(start_top, controls, end_top)
            elif isinstance(edge.curve, EXACT_CURVES):
                matrix = np.eye(4)
                matrix[:3, 3] = offset
                top_edge = self.add_curve(start_top, end_top, edge.curve.transformed(matrix))
            else:
                top_edge = self.add_line(start_top, end_top)

            loop = (
                OrientedEdge(edge_id, True),
                OrientedEdge(connector(edge.end), True),
                OrientedEdge(top_edge, False),
                OrientedEdge(connector(edge.start), False),
            )
            support: Surface | None = None
            if isinstance(edge.curve, Straight):
                origin = self.vertices[edge.start].position
                support = Plane(
                    origin,
                    self.vertices[edge.end].position - origin,
                    offset,
                )
            elif isinstance(edge.curve, Arc):
                frame = self._arc_frame(edge)
                height = float(np.linalg.norm(offset))
                axis = offset / height
                alignment = float(axis @ frame.normal)
                if abs(abs(alignment) - 1.0) <= self.tolerance.angular:
                    orientation = 1.0 if alignment >= 0.0 else -1.0
                    support = Cylinder(
                        frame.center,
                        axis,
                        frame.e1,
                        frame.radius,
                        height,
                        0.0,
                        orientation * frame.sweep,
                    )
            face_ids.append(
                self._add_face_from_loop(
                    loop, (0, 1, 2, 3), surface=support
                )
            )
        return face_ids

    @_transactional
    def revolve(
        self,
        edge_ids: Sequence[int],
        axis_point: Sequence[float],
        axis_direction: Sequence[float],
        angle: float,
        segments: int | None = None,
    ) -> List[int]:
        """Sweep edges about an axis, producing one face per edge per segment.

        The swept boundaries are true arcs, so a revolved profile is exact
        rather than faceted.  The sweep is cut into segments of at most a
        quarter turn, which keeps every arc well conditioned.
        """

        origin = np.asarray(axis_point, dtype=float)
        direction = np.asarray(axis_direction, dtype=float)
        norm = float(np.linalg.norm(direction))
        if origin.shape != (3,) or direction.shape != (3,):
            raise GeometryError("the revolve axis needs a point and a direction")
        if norm <= 0.0:
            raise GeometryError("the revolve axis direction must be non-zero")
        direction = direction / norm
        if not np.isfinite(angle) or angle == 0.0:
            raise GeometryError("the revolve angle must be non-zero")

        profile = list(dict.fromkeys(int(e) for e in edge_ids))
        for edge_id in profile:
            self._require_edge(edge_id)
        self._reject_on_axis(profile, origin, direction)

        if segments is None:
            segments = max(1, int(np.ceil(abs(angle) / (0.5 * np.pi) - 1.0e-9)))
        segments = int(segments)
        if segments < 1:
            raise GeometryError("a revolve needs at least one segment")
        step = float(angle) / segments

        # A full turn must land back on the profile it started from, otherwise
        # the result is a slit cylinder with a seam of coincident-but-separate
        # points rather than a closed one.
        closes = abs(abs(float(angle)) - 2.0 * np.pi) <= 1.0e-9
        start_edges = list(profile)
        start_vertices = {edge_id: edge_id for edge_id in profile}
        edge_origin = {edge_id: edge_id for edge_id in profile}
        vertex_origin: Dict[int, int] = {}
        from .nurbs import CurveOnSurface, NurbsCurve
        from .support_curves import PlaneNurbsCurve
        if any(isinstance(self.edges[edge_id].curve, (NurbsCurve, CurveOnSurface, PlaneNurbsCurve))
               for edge_id in profile):
            raise GeometryError("revolving a NURBS profile edge is not supported: its swept surface "
                                "is not representable as a face surface yet")
        for edge_id in profile:
            edge = self.edges[edge_id]
            controls = (
                (edge.curve.via_vertex,)
                if isinstance(edge.curve, Arc)
                else edge.curve.control_vertices
                if isinstance(edge.curve, Spline)
                else ()
            )
            for vertex_id in (edge.start, edge.end, *controls):
                vertex_origin[vertex_id] = vertex_id
        del start_vertices

        face_ids: List[int] = []
        for index in range(segments):
            closing = closes and index == segments - 1
            profile, made, edge_origin, vertex_origin = self._revolve_once(
                profile,
                origin,
                direction,
                step,
                edge_origin=edge_origin,
                vertex_origin=vertex_origin,
                closing=closing,
            )
            face_ids.extend(made)
        del start_edges
        return face_ids

    def _revolve_once(
        self,
        profile: Sequence[int],
        origin: np.ndarray,
        direction: np.ndarray,
        step: float,
        *,
        edge_origin: Dict[int, int],
        vertex_origin: Dict[int, int],
        closing: bool = False,
    ) -> Tuple[List[int], List[int], Dict[int, int], Dict[int, int]]:
        swept_vertex: Dict[int, int] = {}
        swept_arc: Dict[int, int] = {}

        def rotated(vertex_id: int) -> int:
            if closing:
                # Land back on the point this one was swept from.
                return vertex_origin[vertex_id]
            if vertex_id not in swept_vertex:
                position = _rotate_about_axis(
                    self.vertices[vertex_id].position, origin, direction, step
                )
                swept_vertex[vertex_id] = self.add_point(*position)
            return swept_vertex[vertex_id]

        def connector(vertex_id: int) -> int:
            if vertex_id not in swept_arc:
                midpoint = _rotate_about_axis(
                    self.vertices[vertex_id].position,
                    origin,
                    direction,
                    0.5 * step,
                )
                via = self.add_point(*midpoint)
                swept_arc[vertex_id] = self.add_arc(
                    vertex_id, via, rotated(vertex_id)
                )
            return swept_arc[vertex_id]

        next_profile: List[int] = []
        face_ids: List[int] = []
        next_edge_origin: Dict[int, int] = {}
        next_vertex_origin: Dict[int, int] = {}

        for edge_id in profile:
            edge = self.edges[edge_id]
            start_top = rotated(edge.start)
            end_top = rotated(edge.end)
            if closing:
                top_edge = edge_origin[edge_id]
            elif isinstance(edge.curve, Arc):
                top_edge = self.add_arc(
                    start_top, rotated(edge.curve.via_vertex), end_top
                )
            elif isinstance(edge.curve, Spline):
                top_edge = self.add_spline(
                    start_top,
                    tuple(rotated(vertex) for vertex in edge.curve.control_vertices),
                    end_top,
                )
            elif isinstance(edge.curve, EXACT_CURVES):
                matrix = np.eye(4)
                matrix[:3, :3] = np.column_stack([
                    _rotate_about_axis(basis, np.zeros(3), direction, step)
                    for basis in np.eye(3)
                ])
                matrix[:3, 3] = origin - matrix[:3, :3] @ origin
                top_edge = self.add_curve(start_top, end_top, edge.curve.transformed(matrix))
            else:
                top_edge = self.add_line(start_top, end_top)

            loop = (
                OrientedEdge(edge_id, True),
                OrientedEdge(connector(edge.end), True),
                OrientedEdge(top_edge, False),
                OrientedEdge(connector(edge.start), False),
            )
            face_ids.append(self._add_face_from_loop(loop, (0, 1, 2, 3)))
            next_profile.append(top_edge)

            next_edge_origin[top_edge] = edge_origin[edge_id]
            next_vertex_origin[start_top] = vertex_origin[edge.start]
            next_vertex_origin[end_top] = vertex_origin[edge.end]
            if isinstance(edge.curve, Arc) and not closing:
                via_top = rotated(edge.curve.via_vertex)
                next_vertex_origin[via_top] = vertex_origin[edge.curve.via_vertex]
            elif isinstance(edge.curve, Spline) and not closing:
                for control in edge.curve.control_vertices:
                    control_top = rotated(control)
                    next_vertex_origin[control_top] = vertex_origin[control]

        return next_profile, face_ids, next_edge_origin, next_vertex_origin

    def _reject_on_axis(
        self,
        edge_ids: Sequence[int],
        origin: np.ndarray,
        direction: np.ndarray,
        tolerance: float = 1.0e-9,
    ) -> None:
        """A point on the axis would sweep into itself, not into an arc."""

        checked: set[int] = set()
        for edge_id in edge_ids:
            edge = self.edges[edge_id]
            vertices = [edge.start, edge.end]
            if isinstance(edge.curve, Arc):
                vertices.append(edge.curve.via_vertex)
            elif isinstance(edge.curve, Spline):
                vertices.extend(edge.curve.control_vertices)
            for vertex_id in vertices:
                if vertex_id in checked:
                    continue
                checked.add(vertex_id)
                offset = self.vertices[vertex_id].position - origin
                radial = offset - float(offset @ direction) * direction
                if float(np.linalg.norm(radial)) <= tolerance:
                    raise GeometryError(
                        f"point {vertex_id} lies on the revolve axis, so it "
                        "would sweep into itself rather than into an arc. "
                        "Move it off the axis, or model the apex region "
                        "separately."
                    )

    # ------------------------------------------------------------------
    # splitting
    # ------------------------------------------------------------------
    @_transactional
    def split_edge(
        self, edge_id: int, t: float = 0.5, *, remap_attachments: bool = False
    ) -> Tuple[int, Tuple[int, int]]:
        """Split a line or arc at parameter ``t``, keeping every face valid.

        Returns the new point and the two replacement edges.  Faces that used
        the original edge have it swapped for the pair in traversal order, and
        their corner indices shift to match, so a side that was one edge simply
        becomes a chain of two.  This is the primitive behind imprinting.
        ``remap_attachments=True`` explicitly maps retained point/interval
        relations into the exact child charts, atomically; otherwise attached
        targets retain the historical refusal.
        """

        if remap_attachments:
            from .edge_attachment_remapping import split_edge_attachments
            self._transaction_journal.exact_allocator_rollback = True
            return split_edge_attachments(self, edge_id, float(t))
        return self._split_edge_impl(edge_id, t)

    def _split_edge_impl(self, edge_id, t, _ruling_station=None):
        """Split inside the caller's transaction, optionally at a source-certified station."""
        edge = self._require_edge(edge_id)
        for face_id in self.faces_using_edge(edge.id):
            self._require_ordinary_trims(self._require_face(face_id), "splitting an edge")
        old_controls = (
            (edge.curve.via_vertex,)
            if isinstance(edge.curve, Arc)
            else edge.curve.control_vertices
            if isinstance(edge.curve, Spline)
            else ()
        )
        edge_attachments = sorted(
            self._target_attachments.get(("edge", edge_id), ())
        )
        if edge_attachments:
            raise GeometryError(
                f"cannot split edge {edge_id}: attachments {edge_attachments} "
                "require an explicit parameter remap"
            )
        member_use_ids = tuple(sorted(self._edge_member_uses.get(edge_id, ())))
        if not 0.0 < float(t) < 1.0:
            raise GeometryError(
                f"split parameter must be strictly between 0 and 1, got {t}"
            )

        source_parameter = t
        if _ruling_station is None:
            position = self.sample_edge(edge_id, np.array([t]))[0]
        else:
            from .r4_interior_batch import RulingStation
            if type(_ruling_station) is not RulingStation:
                raise GeometryError("split lacks a representable source ruling station")
            source_parameter = _ruling_station.descendant_parameter(self,edge_id)
            if (float(source_parameter)!=float(t)
                    or any(Fraction(float(x)) != x for x in _ruling_station.world)):
                raise GeometryError("split lacks a representable source ruling station")
            position = tuple(map(float, _ruling_station.world))
        new_vertex = self.add_point(*position)
        if isinstance(edge.curve, Arc):
            first_via = self.add_point(
                *self.sample_edge(edge_id, np.array([0.5 * t]))[0]
            )
            second_via = self.add_point(
                *self.sample_edge(edge_id, np.array([0.5 * (1.0 + t)]))[0]
            )
            self.mark_construction_vertices((first_via, second_via))
            first = self.add_arc(edge.start, first_via, new_vertex)
            second = self.add_arc(new_vertex, second_via, edge.end)
            for via_vertex, arc_id in ((first_via, first), (second_via, second)):
                self._capture_mapping("retired_control", via_vertex, _MISSING)
                self._retired_controls[via_vertex] = (int(arc_id),)
        elif isinstance(edge.curve, EXACT_CURVES):
            from .line_ranges import LineRange
            from .rational_conic_span import RationalConicSpan
            parameter = source_parameter if isinstance(edge.curve,LineRange) else (
                t if isinstance(edge.curve,RationalConicSpan) else float(t))
            first = self.add_curve(edge.start, new_vertex, edge.curve.subcurve(0, parameter))
            second = self.add_curve(new_vertex, edge.end, edge.curve.subcurve(parameter, 1))
        elif isinstance(edge.curve, Spline):
            points = self._spline_points(edge)
            left, right = self._split_bezier(points, float(t))
            left_controls = tuple(self.add_point(*point) for point in left[1:-1])
            right_controls = tuple(self.add_point(*point) for point in right[1:-1])
            self.mark_construction_vertices((*left_controls, *right_controls))
            first = self.add_spline(edge.start, left_controls, new_vertex)
            second = self.add_spline(new_vertex, right_controls, edge.end)
        else:
            first = self.add_line(edge.start, new_vertex)
            second = self.add_line(new_vertex, edge.end)

        for face_id in self.faces_using_edge(edge_id):
            self._put_entity(
                "face",
                self._replace_edge_in_loop(
                    self.faces[face_id], edge_id, first, second
                ),
            )

        self._delete_entity("edge", edge_id)
        for control_vertex in old_controls:
            if not self._retire_unreferenced_owned_control(control_vertex):
                if isinstance(edge.curve, Arc):
                    self._retire_replaced_control(control_vertex, edge_id)
        for use_id in member_use_ids:
            original_use = self.member_edge_uses[use_id]
            member = self.members[original_use.member_id]
            use_ids = (
                self._allocate_structural("member_edge_use"),
                self._allocate_structural("member_edge_use"),
            )
            span = original_use.parent_range.end - original_use.parent_range.start
            forward = original_use.orientation is Orientation.FORWARD
            split_fraction = float(t) if forward else 1.0 - float(t)
            split_parent = original_use.parent_range.start + split_fraction * span
            axes = (first, second) if forward else (second, first)
            children = (
                MemberEdgeUse(
                    use_ids[0],
                    member.id,
                    axes[0],
                    ParameterRange(original_use.parent_range.start, split_parent),
                    original_use.orientation,
                    original_use.metadata,
                ),
                MemberEdgeUse(
                    use_ids[1],
                    member.id,
                    axes[1],
                    ParameterRange(split_parent, original_use.parent_range.end),
                    original_use.orientation,
                    original_use.metadata,
                ),
            )
            self._put_structural("member", replace_member_edge_use(member, original_use, children))
            for child in children:
                self._put_structural("member_edge_use", child)
            self._delete_structural("member_edge_use", original_use.id)
        self.record_replacement(
            EntityRef("edge", edge_id),
            (EntityRef("edge", first), EntityRef("edge", second)),
        )
        return new_vertex, (first, second)

    def _retire_replaced_control(self, vertex_id: int, edge_id: int) -> None:
        """Retire an authored via point of a replaced arc; never delete it."""

        if vertex_id not in self.vertices or vertex_id in self._construction_vertices:
            return
        if not self._retired_control_is_clean(vertex_id):
            return
        self._capture_mapping(
            "retired_control", vertex_id, self._retired_controls.get(vertex_id, _MISSING)
        )
        self._retired_controls[vertex_id] = (
            *self._retired_controls.get(vertex_id, ()), int(edge_id)
        )
        assert self._transaction_journal is not None
        self._transaction_journal.ownership_changes.add(("vertex", vertex_id))

    def _retire_unreferenced_owned_control(self, vertex_id: int) -> bool:
        """Retire an explicitly owned, now-unreferenced control point safely."""

        if vertex_id not in self._construction_vertices:
            return False
        if self._vertex_edges.get(vertex_id):
            return False
        reference = EntityRef("vertex", vertex_id)
        if reference in self._tags or any(
            reference in values for values in self._groups.values()
        ):
            return False
        if self._source_attachments.get(("vertex", vertex_id)) or self._target_attachments.get(
            ("vertex", vertex_id)
        ):
            return False
        if self._orientation_members.get(("vertex", vertex_id)):
            return False
        for feature in self.features.records:
            if reference in feature.outputs.values() or any(
                reference == value
                for values in feature.inputs.values()
                for value in values
                if isinstance(value, EntityRef)
            ):
                return False
        self.remove_vertex(vertex_id, record=False)
        return True

    @staticmethod
    def _replace_edge_in_loop(
        face: Face, edge_id: int, first: int, second: int
    ) -> Face:
        corners = face.corners

        def replaced(
            loop: Tuple[OrientedEdge, ...], *, update_corners: bool
        ) -> Tuple[OrientedEdge, ...]:
            nonlocal corners
            positions = [
                index for index, item in enumerate(loop) if item.edge == edge_id
            ]
            for position in reversed(positions):
                item = loop[position]
                if item.forward:
                    replacement = (
                        OrientedEdge(first, True),
                        OrientedEdge(second, True),
                    )
                else:
                    # Traversed backwards, the far half comes first.
                    replacement = (
                        OrientedEdge(second, False),
                        OrientedEdge(first, False),
                    )
                loop = loop[:position] + replacement + loop[position + 1 :]
                if update_corners:
                    # A corner sitting on the split edge still starts where it
                    # did; everything after it moves along by one.
                    corners = tuple(
                        corner + 1 if corner > position else corner
                        for corner in corners
                    )
            return loop

        loop = replaced(face.loop, update_corners=True)
        holes = tuple(replaced(item, update_corners=False) for item in face.holes)
        return replace(
            face,
            loop=loop,
            corners=corners,
            holes=holes,
        )

    @_transactional
    def set_face_corners(self, face_id: int, corners: Sequence[int]) -> None:
        """Override which loop positions begin each of the four sides."""

        face = self._require_face(face_id)
        self._put_entity(
            "face",
            replace(
                face,
                corners=self._validate_corners(
                    tuple(int(c) for c in corners), len(face.loop)
                ),
            ),
        )

    @_transactional
    def set_face_surface(self, face_id: int, surface: Surface | None) -> None:
        """Replace a face support surface through the transaction owner."""

        face = self._require_face(face_id)
        from .nurbs import NurbsSurface
        if isinstance(surface, NurbsSurface):
            self._require_nurbs_face_loops(surface, (face.loop, *face.holes))
        self._put_entity("face", replace(face, surface=surface))

    set_face_support_surface = set_face_surface

    def trim_loops_uv_certified(self, face_id: int, tolerance: float):
        """Chart polylines of a NURBS face's trim loops with a certified world chord bound (A3b, architecture 3.3).

        Returns ``(loops, bound)``: one closed chart polyline per loop (outer
        first, each vertex once, in loop order) and the largest world deviation
        between a mapped polyline piece and its trim curve; ``bound <= tolerance``.
        """
        from .nurbs import NurbsSurface
        from .nurbs_domain import certified_chart_polyline
        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a trim polyline")
        from .nurbs_sweep_chart import has_sweep_chart, chart_model
        owner = chart_model(self, face_id) if has_sweep_chart(face) else self
        face = owner.faces[face_id]
        if not isinstance(face.surface, NurbsSurface):
            raise GeometryError("certified trim polylines are defined for NURBS faces")
        if not (math.isfinite(tolerance) and tolerance > 0):
            raise GeometryError("tolerance must be finite and positive")
        from .support_curves import PlaneNurbsCurve
        loops, worst = [], 0.0
        for loop in (face.loop,) + tuple(face.holes):
            points = []
            for item in loop:
                curve = owner.edges[item.edge].curve
                from .nurbs_intersection_curve import NurbsSurfaceIntersectionCurve
                if isinstance(curve,NurbsSurfaceIntersectionCurve):
                    from .intersection_chart import IntersectionChart
                    polyline,bound = IntersectionChart(curve.for_support(face.surface)).certified_polyline(tolerance)
                    worst = max(worst,bound)
                    points.extend((polyline if item.forward else polyline[::-1])[:-1])
                    continue
                if isinstance(curve, PlaneNurbsCurve):
                    from .section_chart import SectionChart
                    if curve.surface != face.surface:
                        raise GeometryError('trim section belongs to another support')
                    polyline, bound = SectionChart(curve).certified_polyline(tolerance)
                else:
                    polyline, bound = certified_chart_polyline(face.surface, curve.pcurve, tolerance)
                worst = max(worst, bound)
                points.extend((polyline if item.forward else polyline[::-1])[:-1])
            loops.append(np.asarray(points))
        return tuple(loops), worst

    @_transactional
    def set_face_parameterization(
        self, face_id: int, parameterization: Surface | None
    ) -> None:
        """Set an optional display/meshing map without replacing support."""

        face = self._require_face(face_id)
        self._put_entity(
            "face", replace(face, parameterization=parameterization)
        )

    @_transactional
    def set_face_metadata(
        self, face_id: int, metadata: Mapping[str, object]
    ) -> None:
        """Replace immutable face metadata with a checked JSON mapping."""

        face = self._require_face(face_id)
        self._put_entity("face", replace(face, metadata=metadata))

    @_transactional
    def update_face_metadata(
        self, face_id: int, **values: object
    ) -> None:
        """Return a face to committed state with selected metadata updates."""

        face = self._require_face(face_id)
        metadata = face.metadata.to_dict()  # type: ignore[union-attr]
        metadata.update(values)
        self._put_entity("face", replace(face, metadata=metadata))

    def face_side_lengths(self, face_id: int) -> Tuple[float, float, float, float]:
        face = self._require_face(face_id)
        return tuple(  # type: ignore[return-value]
            self.side_length(side) for side in face.sides()
        )

    # ------------------------------------------------------------------
    # evaluation
    # ------------------------------------------------------------------
    def vertex_position(self, vertex_id: int) -> np.ndarray:
        return self._require_vertex(vertex_id).position

    def sample_edge(self, edge_id: int, t: np.ndarray) -> np.ndarray:
        """Sample points along an edge in its own direction.

        ``t`` runs from 0 at the start vertex to 1 at the end vertex.  Uniform
        ``t`` gives uniform arc length for both straight lines and arcs.
        """

        return self._sample_edge_object(self._require_edge(edge_id), t)

    def _sample_edge_object(self, edge: Edge, t: np.ndarray) -> np.ndarray:
        """``sample_edge`` for an already resolved edge."""

        start = self.vertices[edge.start].position
        end = self.vertices[edge.end].position
        if isinstance(edge.curve, Arc):
            return sample_arc(self._arc_frame(edge), t)
        if isinstance(edge.curve, Spline):
            return sample_spline(self._spline_points(edge), t)
        if isinstance(edge.curve, EXACT_CURVES):
            return edge.curve.evaluate(t)
        return sample_straight(start, end, t)

    def evaluate_edge_many(
        self, edge_id: int, parameters: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """Vectorized deterministic edge evaluation with shape ``(n, 3)``."""

        values = np.asarray(parameters, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise GeometryError("edge parameters must be a finite one-dimensional array")
        if np.any((values < 0.0) | (values > 1.0)):
            raise GeometryError("edge parameters must lie in [0, 1]")
        result = np.asarray(self.sample_edge(edge_id, values), dtype=float)
        return result.reshape((-1, 3))

    def edge_tangent_many(
        self, edge_id: int, parameters: Sequence[float] | np.ndarray
    ) -> np.ndarray:
        """Vectorized deterministic unit tangents with shape ``(n, 3)``."""

        values = np.asarray(parameters, dtype=float)
        if values.ndim == 0:
            values = values.reshape(1)
        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise GeometryError("edge parameters must be a finite one-dimensional array")
        if np.any((values < 0.0) | (values > 1.0)):
            raise GeometryError("edge parameters must lie in [0, 1]")
        edge = self._require_edge(edge_id)
        if isinstance(edge.curve, Arc):
            frame = self._arc_frame(edge)
            angles = values * frame.sweep
            tangents = frame.sweep * (
                -np.sin(angles)[:, None] * frame.e1
                + np.cos(angles)[:, None] * frame.e2
            )
        elif isinstance(edge.curve, EXACT_CURVES):
            tangents = edge.curve.derivative(values)
        elif isinstance(edge.curve, Spline):
            points = self._spline_points(edge)
            derivative = (len(points) - 1) * (points[1:] - points[:-1])
            tangents = (
                np.repeat(derivative, len(values), axis=0)
                if len(derivative) == 1
                else sample_spline(derivative, values)
            )
        else:
            tangent = straight_tangent(
                self.vertices[edge.start].position,
                self.vertices[edge.end].position,
            )
            return np.repeat(tangent[None, :], len(values), axis=0)
        lengths = np.linalg.norm(tangents, axis=1)
        if np.any(lengths <= 0.0):
            raise GeometryError(f"edge {edge_id} has a degenerate tangent")
        return tangents / lengths[:, None]

    def edge_length(self, edge_id: int) -> float:
        edge = self._require_edge(edge_id)
        version = self._entity_versions.get(("edge", edge_id), 0)
        cached = self._edge_length_cache.get(edge_id)
        if cached is not None and cached[0] == version:
            return cached[1]
        if isinstance(edge.curve, Arc):
            result = self._arc_frame(edge).length
        elif isinstance(edge.curve, EXACT_CURVES):
            lo, hi = edge.curve.bounds()
            result = analytic_curve_length(edge.curve, self.tolerance.effective_curve_fit_residual(float(np.linalg.norm(hi-lo))))
        elif isinstance(edge.curve, Spline):
            samples = sample_spline(
                self._spline_points(edge), np.linspace(0.0, 1.0, 65)
            )
            result = float(np.linalg.norm(np.diff(samples, axis=0), axis=1).sum())
        else:
            start = self.vertices[edge.start].position
            end = self.vertices[edge.end].position
            result = float(np.linalg.norm(end - start))
        self._capture_edge_caches(edge_id)
        self._edge_length_cache[edge_id] = (version, result)
        return result

    def _validate_planar_straight_quad_geometry(self, face_id: int) -> List[str]:
        """Exact allocation-light validation for the dominant plate cell."""

        face = self.faces[face_id]
        surface = face.surface
        assert isinstance(surface, Plane)
        world = tuple(
            self.vertices[self.oriented_start_vertex(item)].position
            for item in face.loop
        )
        minimum = np.minimum(np.minimum(world[0], world[1]), np.minimum(world[2], world[3]))
        maximum = np.maximum(np.maximum(world[0], world[1]), np.maximum(world[2], world[3]))
        extent = float(np.linalg.norm(maximum - minimum))
        normal_value = np.cross(surface.u_vector, surface.v_vector)
        normal_length = float(np.linalg.norm(normal_value))
        if not np.isfinite(normal_length) or normal_length <= 0.0:
            return [f"face {face_id} has invalid surface geometry"]
        normal = normal_value / normal_length
        residual_tolerance = self.tolerance.effective_surface_residual(extent)
        if any(
            abs(float((point - surface.origin) @ normal)) > residual_tolerance
            for point in world
        ):
            return [
                f"face {face_id} boundary is inconsistent with its explicit surface"
            ]

        first_axis = surface.u_vector / float(np.linalg.norm(surface.u_vector))
        second_axis = np.cross(normal, first_axis)
        points = tuple(
            (
                float((point - world[0]) @ first_axis),
                float((point - world[0]) @ second_axis),
            )
            for point in world
        )
        area_twice = abs(
            sum(
                points[index][0] * points[(index + 1) % 4][1]
                - points[(index + 1) % 4][0] * points[index][1]
                for index in range(4)
            )
        )
        min_x = min(point[0] for point in points)
        max_x = max(point[0] for point in points)
        min_y = min(point[1] for point in points)
        max_y = max(point[1] for point in points)
        local_extent = float(np.hypot(max_x - min_x, max_y - min_y))
        result: List[str] = []
        if 0.5 * area_twice <= self.tolerance.effective_area(local_extent):
            result.append(f"face {face_id} loop 0 has zero area")

        # Share the dimensional predicate with the general planar validator.
        if self._polygon_self_intersects(
            np.asarray(points), self.tolerance.effective_length(local_extent)
        ):
            result.append(f"face {face_id} loop 0 self-intersects")
        return result

    def _validate_planar_straight_face_geometry(self, face_id: int) -> List[str]:
        """Validate a straight-trimmed plane without sampling or per-face SVD.

        This exact common path keeps full geometric validation linear in the
        trim size for large plate grids.  Curved trims and non-planar supports
        continue through the general sampled/residual-qualified path above.
        """

        face = self.faces[face_id]
        surface = face.surface
        assert isinstance(surface, Plane)
        loops = (face.loop,) + tuple(face.holes)
        points_3d = [
            np.asarray(
                [
                    self.vertices[self.oriented_start_vertex(item)].position
                    for item in loop
                ],
                dtype=float,
            )
            for loop in loops
        ]
        if any(len(points) < 3 for points in points_3d):
            return []

        combined = np.vstack(points_3d)
        extent = float(np.linalg.norm(np.ptp(combined, axis=0)))
        normal = np.cross(surface.u_vector, surface.v_vector)
        normal_length = float(np.linalg.norm(normal))
        if not np.isfinite(normal_length) or normal_length <= 0.0:
            return [f"face {face_id} has invalid surface geometry"]
        normal = normal / normal_length
        residuals = np.abs((combined - surface.origin) @ normal)
        if float(np.max(residuals, initial=0.0)) > self.tolerance.effective_surface_residual(extent):
            return [
                f"face {face_id} boundary is inconsistent with its explicit surface"
            ]

        first_axis = surface.u_vector / float(np.linalg.norm(surface.u_vector))
        second_axis = np.cross(normal, first_axis)
        polygons = [
            np.column_stack(
                (
                    (points - combined[0]) @ first_axis,
                    (points - combined[0]) @ second_axis,
                )
            )
            for points in points_3d
        ]

        result: List[str] = []
        for index, polygon in enumerate(polygons):
            following = np.roll(polygon, -1, axis=0)
            area = 0.5 * abs(
                float(
                    np.sum(
                        polygon[:, 0] * following[:, 1]
                        - following[:, 0] * polygon[:, 1]
                    )
                )
            )
            local_extent = float(np.linalg.norm(np.ptp(polygon, axis=0)))
            if area <= self.tolerance.effective_area(local_extent):
                result.append(f"face {face_id} loop {index} has zero area")
            if self._polygon_self_intersects(polygon, self.tolerance.effective_length(local_extent)):
                result.append(f"face {face_id} loop {index} self-intersects")

        outer = polygons[0]
        for index, hole in enumerate(polygons[1:], start=1):
            if not all(
                self._point_in_polygon(point, outer, include_boundary=False)
                for point in hole
            ):
                result.append(
                    f"face {face_id} hole {index} is not strictly inside the outer loop"
                )
            if self._polygons_intersect(outer, hole):
                result.append(f"face {face_id} hole {index} intersects the outer loop")
        for first in range(1, len(polygons)):
            for second in range(first + 1, len(polygons)):
                if (
                    self._polygons_intersect(polygons[first], polygons[second])
                    or self._point_in_polygon(
                        polygons[first][0], polygons[second], include_boundary=True
                    )
                    or self._point_in_polygon(
                        polygons[second][0], polygons[first], include_boundary=True
                    )
                ):
                    result.append(
                        f"face {face_id} holes {first} and {second} overlap"
                    )
        return result

    def edge_tangent(self, edge_id: int, t: float) -> np.ndarray:
        """Unit tangent along the edge's own direction at parameter ``t``."""

        edge = self._require_edge(edge_id)
        if isinstance(edge.curve, Arc):
            return arc_tangent(self._arc_frame(edge), t)
        if isinstance(edge.curve, Spline):
            return spline_tangent(self._spline_points(edge), t)
        if isinstance(edge.curve, EXACT_CURVES):
            tangent = edge.curve.derivative(float(t))
            norm = float(np.linalg.norm(tangent))
            if norm == 0:
                raise GeometryError("analytic curve has a degenerate tangent")
            return tangent/norm
        return straight_tangent(
            self.vertices[edge.start].position, self.vertices[edge.end].position
        )

    def closest_edge_point(
        self, edge_id: int, point: Sequence[float]
    ) -> Tuple[np.ndarray, float, float]:
        """Closest point, edge parameter and distance on a bounded curve."""

        edge = self._require_edge(edge_id)
        target = np.asarray(point, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise GeometryError("point must be a finite 3-vector")
        if isinstance(edge.curve, EXACT_CURVES):
            lo, hi = edge.curve.bounds()
            return project_analytic_curve(edge.curve, target, self.tolerance.effective_length(float(np.linalg.norm(hi-lo))))
        if isinstance(edge.curve, Straight):
            start = self.vertex_position(edge.start)
            vector = self.vertex_position(edge.end) - start
            denominator = float(vector @ vector)
            if denominator <= 0.0:
                raise GeometryError(f"edge {edge_id} has zero length")
            parameter = float(np.clip((target-start) @ vector / denominator, 0.0, 1.0))
            made = start + parameter*vector
            return made, parameter, float(np.linalg.norm(made-target))
        parameters = np.linspace(0.0, 1.0, 65)
        # The edge and (for an arc) its resolved circle are fixed for this
        # search: resolve them once instead of in each of the ~100 evaluations
        # (the same ``sample_arc`` / ``_sample_edge_object`` calls, same bits).
        if isinstance(edge.curve, Arc):
            frame = self._arc_frame(edge)

            def sample(values: np.ndarray) -> np.ndarray:
                return sample_arc(frame, values)
        else:
            def sample(values: np.ndarray) -> np.ndarray:
                return self._sample_edge_object(edge, values)

        samples = sample(parameters)
        index = int(np.argmin(np.linalg.norm(samples-target, axis=1)))
        lower = float(parameters[max(0, index-1)])
        upper = float(parameters[min(len(parameters)-1, index+1)])
        ratio = 0.5*(np.sqrt(5.0)-1.0)
        first = upper-ratio*(upper-lower)
        second = lower+ratio*(upper-lower)

        if isinstance(edge.curve, Arc) and _arc_arithmetic_is_silent(frame, target):
            # The same IEEE operations as ``sample(np.asarray([parameter]))[0] - target``
            # (``sample_arc``: angle = t*sweep, center + radius*(cos*e1 + sin*e2)), one
            # correctly rounded product or sum at a time and in the same order, on
            # Python floats instead of 1x3 arrays; cos and sin still come from numpy's
            # own loop on a one-element array and the dot product from ``@`` on a
            # contiguous (3,) float64 array, so every objective value has the same bits.
            cx, cy, cz = (float(value) for value in frame.center)
            ax, ay, az = (float(value) for value in frame.e1)
            bx, by, bz = (float(value) for value in frame.e2)
            radius, sweep = frame.radius, frame.sweep
            tx, ty, tz = (float(value) for value in target)
            cos, sin, array = np.cos, np.sin, np.array

            def objective(parameter: float) -> float:
                angle = array((parameter*sweep,), dtype=float)
                c, s = float(cos(angle)[0]), float(sin(angle)[0])
                offset = array((cx + radius*(c*ax + s*bx) - tx,
                                cy + radius*(c*ay + s*by) - ty,
                                cz + radius*(c*az + s*bz) - tz), dtype=float)
                return float(offset @ offset)
        else:
            def objective(parameter: float) -> float:
                offset = sample(np.asarray([parameter]))[0]-target
                return float(offset @ offset)

        first_value, second_value = objective(first), objective(second)
        for _ in range(48):
            if first_value <= second_value:
                upper, second, second_value = second, first, first_value
                first = upper-ratio*(upper-lower)
                first_value = objective(first)
            else:
                lower, first, first_value = first, second, second_value
                second = lower+ratio*(upper-lower)
                second_value = objective(second)
        parameter = 0.5*(lower+upper)
        made = sample(np.asarray([parameter]))[0]
        return made, parameter, float(np.linalg.norm(made-target))

    def arc_frame(self, edge_id: int) -> ArcFrame:
        """The resolved circle of an arc edge: centre, radius, axes and sweep.

        Public because a mesh backend that rebuilds the model in another kernel
        needs the circle, not just samples along it.  Raises for a straight edge
        rather than returning a degenerate frame.
        """

        edge = self._require_edge(edge_id)
        if not isinstance(edge.curve, Arc):
            raise GeometryError(f"edge {edge_id} is not an arc")
        return self._arc_frame(edge)

    def _arc_frame(self, edge: Edge) -> ArcFrame:
        """Resolve and cache an arc's circle, invalidated when points move."""

        assert isinstance(edge.curve, Arc)
        stamp = self._geometry_stamp(edge)
        cached = self._arc_cache.get(edge.id)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        frame = arc_frame(
            self.vertices[edge.start].position,
            self.vertices[edge.curve.via_vertex].position,
            self.vertices[edge.end].position,
        )
        self._capture_edge_caches(edge.id)
        self._arc_cache[edge.id] = (stamp, frame)
        return frame

    def _geometry_stamp(self, edge: Edge) -> int:
        assert isinstance(edge.curve, Arc)
        return hash(
            (
                self.vertices[edge.start].position.tobytes(),
                self.vertices[edge.curve.via_vertex].position.tobytes(),
                self.vertices[edge.end].position.tobytes(),
            )
        )

    @_transactional
    def move_point(self, vertex_id: int, x: float, y: float, z: float = 0.0) -> None:
        """Move a point; every curve referencing it follows."""

        vertex = self._require_vertex(vertex_id)
        position = np.asarray((x, y, z), dtype=float)
        if not np.all(np.isfinite(position)):
            raise GeometryError("point coordinates must be finite")
        if np.array_equal(vertex.position, position):
            return
        affected_edges = tuple(self.edges_using_vertex(vertex_id))
        affected_faces = {
            face_id
            for edge_id in affected_edges
            for face_id in self.faces_using_edge(edge_id)
        }
        assert self._transaction_journal is not None
        # A face AABB is derived through its boundary edges.  Capture every
        # dependent bound while the original vertex is still live; capturing
        # it later from an unchanged immutable Face record would already see
        # the new point and lose the old changed region.
        for face_id in sorted(affected_faces):
            face_key = ("face", face_id)
            self._transaction_journal.bounds_before.setdefault(
                face_key, self._entity_bounds(face_key)
            )
            self._transaction_journal.spatial_updates.add(face_key)
        self._put_entity("vertex", replace(vertex, position=position))
        if affected_edges:
            for edge_id in affected_edges:
                edge_key = ("edge", edge_id)
                if edge_key not in self._transaction_journal.bounds_before:
                    # Reconstruct the previous bound from the journalled point
                    # without copying unrelated geometry.
                    current = self._vertices[vertex_id]
                    self._vertices[vertex_id] = vertex
                    try:
                        self._transaction_journal.bounds_before[edge_key] = (
                            self._entity_bounds(edge_key)
                        )
                    finally:
                        self._vertices[vertex_id] = current
                self._transaction_journal.spatial_updates.add(edge_key)
        for edge_id in affected_edges:
            edge = self._edges[edge_id]
            if isinstance(edge.curve, Arc):
                try:
                    self._arc_frame(edge)
                except (ValueError, GeometryError) as exc:
                    raise GeometryError(
                        f"moving point {vertex_id} creates invalid arc geometry: {exc}"
                    ) from exc

        # A point-wise edit is not, in general, a rigid transform of an
        # analytical surface.  Boundary-backed Coons faces remain exact.
        # Non-mapped faces keep a still-valid explicit surface, or receive a
        # deterministic fitted plane when their edited boundary remains
        # planar; otherwise the transaction fails closed.
        for face_id in sorted(affected_faces):
            face = self.faces[face_id]
            if len(face.corners) == 4:
                self._put_entity(
                    "face", replace(face, surface=CoonsSurface())
                )
                continue
            if face.surface is not None and self._face_matches_surface(
                face_id, face.surface
            ):
                continue
            fitted = self._fit_face_plane(face_id)
            if fitted is None:
                raise GeometryError(
                    f"moving point {vertex_id} would leave face {face_id} "
                    "without a valid evaluable surface"
                )
            self._put_entity("face", replace(face, surface=fitted))

    def _face_matches_surface(self, face_id: int, surface: object) -> bool:
        if isinstance(surface, CoonsSurface) and not surface.has_boundaries:
            return True
        face = self.faces[face_id]
        if surface is face.surface and type(surface) in (Cylinder, Cone):
            from .r4_periodic_chart import validate_authored_angular_face

            verdict = validate_authored_angular_face(self, face_id)
            if verdict is not None:
                return not verdict
        try:
            for loop in (face.loop,) + face.holes:
                for point in self._validation_loop_points(loop):
                    uv = surface.local_uv(point)  # type: ignore[union-attr]
                    projected = np.asarray(surface.evaluate(*uv), dtype=float)  # type: ignore[union-attr]
                    extent = float(
                        np.linalg.norm(
                            np.ptp(self._validation_loop_points(loop), axis=0)
                        )
                    )
                    if float(np.linalg.norm(projected - point)) > self.tolerance.effective_surface_residual(extent):
                        return False
        except (AttributeError, ValueError, GeometryError, np.linalg.LinAlgError):
            return False
        return True

    def _fit_face_plane(self, face_id: int) -> Plane | None:
        face = self.faces[face_id]
        points = np.vstack(
            [
                self._validation_loop_points(loop)
                for loop in (face.loop,) + face.holes
            ]
        )
        centre = points.mean(axis=0)
        _values, singular, vectors = np.linalg.svd(points - centre)
        extent = float(np.linalg.norm(np.ptp(points, axis=0)))
        if len(singular) >= 3 and float(singular[-1]) > self.tolerance.effective_surface_residual(extent):
            return None
        coordinates = np.column_stack(
            ((points - centre) @ vectors[0], (points - centre) @ vectors[1])
        )
        minimum = coordinates.min(axis=0)
        maximum = coordinates.max(axis=0)
        spans = maximum - minimum
        if np.any(spans <= self.tolerance.effective_length(extent)):
            return None
        origin = centre + minimum[0] * vectors[0] + minimum[1] * vectors[1]
        return Plane(origin, spans[0] * vectors[0], spans[1] * vectors[1])

    def _spline_points(self, edge: Edge) -> np.ndarray:
        assert isinstance(edge.curve, Spline)
        ids = (edge.start,) + edge.curve.control_vertices + (edge.end,)
        return np.asarray([self.vertices[item].position for item in ids])

    @staticmethod
    def _split_bezier(points: np.ndarray, t: float) -> Tuple[np.ndarray, np.ndarray]:
        levels = [np.asarray(points, dtype=float)]
        while len(levels[-1]) > 1:
            previous = levels[-1]
            levels.append((1.0 - t) * previous[:-1] + t * previous[1:])
        left = np.asarray([level[0] for level in levels])
        right = np.asarray([level[-1] for level in reversed(levels)])
        return left, right

    # ------------------------------------------------------------------
    # oriented traversal helpers
    # ------------------------------------------------------------------
    def oriented_start_vertex(self, oriented: OrientedEdge) -> int:
        edge = self._require_edge(oriented.edge)
        return edge.start if oriented.forward else edge.end

    def oriented_end_vertex(self, oriented: OrientedEdge) -> int:
        edge = self._require_edge(oriented.edge)
        return edge.end if oriented.forward else edge.start

    def oriented_start_tangent(self, oriented: OrientedEdge) -> np.ndarray:
        if oriented.forward:
            return self.edge_tangent(oriented.edge, 0.0)
        return -self.edge_tangent(oriented.edge, 1.0)

    def oriented_end_tangent(self, oriented: OrientedEdge) -> np.ndarray:
        if oriented.forward:
            return self.edge_tangent(oriented.edge, 1.0)
        return -self.edge_tangent(oriented.edge, 0.0)

    def face_corner_vertices(self, face_id: int) -> Tuple[int, ...]:
        """The four corner points of a face, in loop order."""

        face = self._require_face(face_id)
        return tuple(  # type: ignore[return-value]
            self.oriented_start_vertex(face.loop[index]) for index in face.corners
        )

    def side_length(self, side: Sequence[OrientedEdge]) -> float:
        return float(sum(self.edge_length(item.edge) for item in side))

    def face_point(self, face_id: int, u: float, v: float) -> np.ndarray:
        """Evaluate the explicit parameterization, then support, then topology."""

        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a point of the face")
        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        if evaluable is not None and (
            not isinstance(evaluable, CoonsSurface) or evaluable.has_boundaries
        ):
            return np.asarray(evaluable.evaluate(float(u), float(v)), dtype=float)
        return self._topology_face_point(face_id, float(u), float(v))

    def face_support_point(self, face_id: int, u: float, v: float) -> np.ndarray:
        """Evaluate the authoritative support surface specifically."""

        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a point of the face")
        from .nurbs_sweep_chart import has_sweep_chart, chart_model
        if has_sweep_chart(face):
            return np.asarray(chart_model(self, face_id).support.evaluate(float(u), float(v)), dtype=float)
        if face.surface is None:
            raise GeometryError(f"face {face_id} has no authoritative support surface")
        if isinstance(face.surface, CoonsSurface) and not face.surface.has_boundaries:
            # A topology-backed Coons marker is itself explicitly the support
            # map; evaluate through the boundary-aware compatibility path.
            return self._topology_face_point(face_id, float(u), float(v))
        return np.asarray(face.surface.evaluate(float(u), float(v)), dtype=float)

    def face_boundary_uv(self, face_id: int, edge_id: int, parameters):
        """Known boundary parameters in a qualified topology-Coons chart.

        Returns ``None`` for unsupported charts. Invalid references or edge
        parameters raise GeometryError. This uses declared edge identity,
        never a closest-point or coordinate-based association.
        """
        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "an edge in local coordinates")
        self._require_edge(edge_id)
        if edge_id not in {use.edge for loop in (face.loop, *face.holes) for use in loop}:
            raise GeometryError(f"edge {edge_id} is not on face {face_id} boundary")
        values = np.asarray(parameters, dtype=float)
        if values.ndim > 1 or not np.all(np.isfinite(values)) or np.any((values < 0.) | (values > 1.)):
            raise GeometryError("boundary parameters must be finite and in [0, 1]")
        from .nurbs_sweep_chart import has_sweep_chart, chart_model
        from .nurbs import NurbsSurface
        if isinstance(face.surface, NurbsSurface) or has_sweep_chart(face):
            owner = chart_model(self, face_id) if has_sweep_chart(face) else self
            from .nurbs_domain import chart_curve_of
            from .material_arrangement import MaterialDomain
            domain = self._material_domain(face_id)
            curve = owner.edges[edge_id].curve
            chart_curve_of(domain, curve)
            return np.asarray(curve.chart(values), dtype=float).reshape(values.shape+(2,))
        from ._translational_pairs import _sweep, topology_boundary_uv
        if _sweep(self, face_id) is None:
            return None
        rows = [topology_boundary_uv(self, face_id, edge_id, value) for value in values.reshape(-1)]
        if any(row is None for row in rows):
            return None
        return np.asarray(rows, dtype=float).reshape(values.shape + (2,))

    def _topology_face_point(self, face_id: int, u: float, v: float) -> np.ndarray:
        point, _du, _dv = self._topology_face_point_and_derivatives(
            face_id, float(u), float(v), _point_only=True
        )
        return point

    def _topology_face_point_and_derivatives(
        self, face_id: int, u: float, v: float, *, _point_only: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate a topology Coons patch and exact chain derivatives.

        All blending is performed relative to the first corner. This avoids
        cancellation when a small structural patch is expressed in very large
        projected coordinates.

        ``_point_only`` is internal to point evaluation: it preserves the point
        arithmetic while leaving the two unused derivative results unspecified.
        """

        face = self._require_face(face_id)
        if len(face.corners) != 4:
            raise GeometryError(
                f"face {face_id} has no four-side topology parameterization"
            )
        # Sides, their chain data and the four corners are fixed for a
        # committed revision and Face (the ``face_trim_loops_uv`` rule); a
        # miss evaluates in the original order, so errors surface as before.
        committed = self._transaction_journal is None
        cached = self._topology_corner_cache.get(int(face_id)) if committed else None
        if cached is not None and cached[0] == self._revision and cached[1] is face:
            data = cached[2]
            point_a, derivative_a = self._chain_eval(data[0], u, _point_only=_point_only)
            point_b, derivative_b = self._chain_eval(data[1], v, _point_only=_point_only)
            point_c, derivative_c_raw = self._chain_eval(data[2], 1.0 - u, _point_only=_point_only)
            point_d, derivative_d_raw = self._chain_eval(data[3], 1.0 - v, _point_only=_point_only)
            corners = tuple(corner.copy() for corner in cached[3])
        else:
            sides = face.sides()
            first = self._chain_data(sides[0])
            point_a, derivative_a = self._chain_eval(first, u, _point_only=_point_only)
            second = self._chain_data(sides[1])
            point_b, derivative_b = self._chain_eval(second, v, _point_only=_point_only)
            third = self._chain_data(sides[2])
            point_c, derivative_c_raw = self._chain_eval(third, 1.0 - u, _point_only=_point_only)
            fourth = self._chain_data(sides[3])
            point_d, derivative_d_raw = self._chain_eval(fourth, 1.0 - v, _point_only=_point_only)
            corners = (
                self._chain_eval(first, 0.0, _point_only=True)[0],
                self._chain_eval(first, 1.0, _point_only=True)[0],
                self._chain_eval(third, 0.0, _point_only=True)[0],
                self._chain_eval(third, 1.0, _point_only=True)[0],
            )
            if committed:
                self._topology_corner_cache[int(face_id)] = (
                    self._revision, face, (first, second, third, fourth),
                    tuple(corner.copy() for corner in corners),
                )
        derivative_c = -derivative_c_raw
        derivative_d = -derivative_d_raw
        corner_00, corner_10, corner_11, corner_01 = corners

        # Per-component float arithmetic in exactly the order of the former
        # NumPy (3,)-vector expressions: element-wise IEEE operations, no
        # fusion, so every component is bit-for-bit unchanged.
        anchor = corner_00.tolist()

        def rel(vector: np.ndarray) -> List[float]:
            return [x - a for x, a in zip(vector.tolist(), anchor)]

        pa, pb, pc, pd = rel(point_a), rel(point_b), rel(point_c), rel(point_d)
        c00, c10, c11, c01 = rel(corner_00), rel(corner_10), rel(corner_11), rel(corner_01)
        da, db = derivative_a.tolist(), derivative_b.tolist()
        dc, dd = derivative_c.tolist(), derivative_d.tolist()
        w00, w10 = (1.0 - u) * (1.0 - v), u * (1.0 - v)
        w11, w01 = u * v, (1.0 - u) * v
        mu, mv = 1.0 - u, 1.0 - v
        point_values, du_values, dv_values = [], [], []
        for k in range(3):
            blend = w00 * c00[k] + w10 * c10[k] + w11 * c11[k] + w01 * c01[k]
            blend_du = -mv * c00[k] + mv * c10[k] + v * c11[k] - v * c01[k]
            blend_dv = -mu * c00[k] - u * c10[k] + u * c11[k] + mu * c01[k]
            point_values.append(
                anchor[k] + (mv * pa[k] + v * pc[k] + mu * pd[k] + u * pb[k] - blend)
            )
            du_values.append(mv * da[k] + v * dc[k] - pd[k] + pb[k] - blend_du)
            dv_values.append(-pa[k] + pc[k] + mu * dd[k] + u * db[k] - blend_dv)
        point = np.asarray(point_values, dtype=float)
        du = np.asarray(du_values, dtype=float)
        dv = np.asarray(dv_values, dtype=float)
        return point, du, dv

    @staticmethod
    def _uv_array(values: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        made = np.asarray(values, dtype=float)
        if made.ndim == 1 and made.size == 0:
            made = made.reshape(0, 2)
        if made.ndim == 1 and made.shape == (2,):
            made = made.reshape(1, 2)
        if made.ndim != 2 or made.shape[1] != 2 or not np.all(np.isfinite(made)):
            raise GeometryError("face coordinates must be a finite (n, 2) array")
        return made

    def evaluate_face_many(
        self, face_id: int, uv: Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Vectorized deterministic face evaluation with shape ``(n, 3)``."""

        values = self._uv_array(uv)
        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a point of the face")
        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        if evaluable is not None and (
            not isinstance(evaluable, CoonsSurface) or evaluable.has_boundaries
        ):
            return _evaluate_surface_many(evaluable, values).reshape((-1, 3))
        if self._batch_topology_supported(face):
            return self._topology_face_points_many(face_id, values)
        return np.asarray(
            [self._topology_face_point(face_id, float(u), float(v)) for u, v in values],
            dtype=float,
        ).reshape((-1, 3))

    def supports_topology_face_batch(self, face_id: int) -> bool:
        """Whether committed topology has the exact scalar-equivalent batch path.

        This is a computation capability, not a broader surface admission or
        meshing guarantee. Explicit parameterizations and custom models are
        excluded; callers must recheck after model/protocol changes.
        """
        face = self._require_face(face_id)
        return bool(face.parameterization is None
                    and (face.surface is None or
                         (type(face.surface) is CoonsSurface and not face.surface.has_boundaries))
                    and self._batch_topology_supported(face))

    def _batch_topology_supported(self, face, *, _validation=False):
        from .nurbs import NurbsCurve
        from .exact_curves import EllipticArc
        return (type(self) is GeometryModel
                and (self._transaction_journal is None or _validation)
                and len(face.corners) == 4
                and all(len(side) == 1 and type(self.edges[side[0].edge].curve) in (NurbsCurve, Straight, EllipticArc)
                        for side in face.sides()))

    def _topology_face_points_many(self, face_id, values, *, _derivatives=False):
        """Same Coons point arithmetic, batching only independent chain rows."""
        if not len(values):
            empty = np.empty((0, 3), dtype=float)
            return (empty, empty.copy(), empty.copy()) if _derivatives else empty
        face = self._require_face(face_id)
        if self._transaction_journal is not None:
            # Validation also runs before a transaction commits. Build only
            # call-local data there: a revision cache cannot identify edits
            # within the transaction, and must neither be read nor written.
            data = tuple(self._chain_data(side) for side in face.sides())
            corners = (self._chain_eval(data[0], 0., _point_only=True)[0],
                       self._chain_eval(data[0], 1., _point_only=True)[0],
                       self._chain_eval(data[2], 0., _point_only=True)[0],
                       self._chain_eval(data[2], 1., _point_only=True)[0])
        else:
            cached = self._topology_corner_cache.get(int(face_id))
            if cached is None or cached[0] != self._revision or cached[1] is not face:
                self._topology_face_point(face_id, float(values[0, 0]), float(values[0, 1]))
                cached = self._topology_corner_cache[int(face_id)]
            data, corners = cached[2], cached[3]

        def points(chain_data, fractions):
            chain, lengths, total, cumulative, edges = chain_data
            # The admission guard guarantees one edge per side. Keep the
            # original multiply/subtract/divide order for identical rounding.
            local = (np.clip(fractions, 0., 1.) * total-cumulative[0])/lengths[0]
            parameters = local if chain[0].forward else 1.-local
            edge = edges[0]
            if isinstance(edge.curve, Straight):
                made = self._sample_edge_object(edge, parameters)
                if not _derivatives:
                    return made
                tangent = np.broadcast_to(
                    self.vertices[edge.end].position-self.vertices[edge.start].position,
                    (len(fractions), 3)).copy()
            else:
                # Reuse only exactly equal parameters, without quantization.
                unique, inverse = np.unique(parameters, return_inverse=True)
                made = self._sample_edge_object(edge, unique)[inverse]
                if not _derivatives:
                    return made
                tangent = np.asarray(edge.curve.derivative(unique), dtype=float)[inverse]
            tangent *= total/lengths[0]
            if not chain[0].forward:
                tangent *= -1.
            return made, tangent

        u, v = values[:, 0], values[:, 1]
        anchor = corners[0]
        if _derivatives:
            (a, da), (b, db), (c, dc), (d, dd) = (
                points(data[0], u), points(data[1], v),
                points(data[2], 1.-u), points(data[3], 1.-v))
            pa, pb, pc, pd = a-anchor, b-anchor, c-anchor, d-anchor
            dc, dd = -dc, -dd
        else:
            pa, pb, pc, pd = (points(data[0], u)-anchor, points(data[1], v)-anchor,
                              points(data[2], 1.-u)-anchor, points(data[3], 1.-v)-anchor)
        c00, c10, c11, c01 = (corner-anchor for corner in corners)
        w00, w10 = (1.-u)*(1.-v), u*(1.-v)
        w11, w01 = u*v, (1.-u)*v
        mu, mv = 1.-u, 1.-v
        blend = (w00[:, None]*c00 + w10[:, None]*c10
                 + w11[:, None]*c11 + w01[:, None]*c01)
        point = anchor + (mv[:, None]*pa + v[:, None]*pc
                          + mu[:, None]*pd + u[:, None]*pb - blend)
        if not _derivatives:
            return point
        blend_du = (-mv[:, None]*c00 + mv[:, None]*c10 + v[:, None]*c11 - v[:, None]*c01)
        blend_dv = (-mu[:, None]*c00 - u[:, None]*c10 + u[:, None]*c11 + mu[:, None]*c01)
        du = mv[:, None]*da + v[:, None]*dc - pd + pb - blend_du
        dv = -pa + pc + mu[:, None]*dd + u[:, None]*db - blend_dv
        return point, du, dv

    def face_derivatives_many(
        self, face_id: int, uv: Sequence[Sequence[float]] | np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return deterministic ``(du, dv)`` arrays, each shaped ``(n, 3)``."""

        values = self._uv_array(uv)
        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a derivative")
        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        if evaluable is not None and (
            not isinstance(evaluable, CoonsSurface) or evaluable.has_boundaries
        ):
            return _surface_derivatives_many(evaluable, values)

        if self._batch_topology_supported(face):
            _, du, dv = self._topology_face_points_many(face_id, values, _derivatives=True)
            return du, dv

        derivatives = tuple(
            self._topology_face_point_and_derivatives(
                face_id, float(u), float(v)
            )[1:]
            for u, v in values
        )
        du = np.asarray([item[0] for item in derivatives], dtype=float).reshape((-1, 3))
        dv = np.asarray([item[1] for item in derivatives], dtype=float).reshape((-1, 3))
        return du, dv

    def face_normal_many(
        self, face_id: int, uv: Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Vectorized deterministic unit normals with shape ``(n, 3)``."""

        du, dv = self.face_derivatives_many(face_id, uv)
        normals = np.cross(du, dv)
        lengths = np.linalg.norm(normals, axis=1)
        if np.any(lengths <= 0.0):
            raise GeometryError(f"face {face_id} has a degenerate normal")
        return normals / lengths[:, None]

    def face_local_uv(
        self, face_id: int, point: Sequence[float]
    ) -> Tuple[float, float]:
        """Return bounded closest local coordinates on a face."""

        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a local coordinate")
        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        if evaluable is not None and (
            not isinstance(evaluable, CoonsSurface) or evaluable.has_boundaries
        ):
            if not hasattr(evaluable, "local_uv"):
                raise NoLocalInverseError(f"face {face_id}: a {type(evaluable).__name__} support has no local (u, v) inverse")
            local = evaluable.local_uv(point)
            return (
                float(np.clip(local[0], 0.0, 1.0)),
                float(np.clip(local[1], 0.0, 1.0)),
            )

        if (self._batch_topology_supported(face)
                and getattr(self.face_point, '__func__', None) is GeometryModel.face_point):
            target = _vector3(point, "point")
            uv = _closest_uv_many(None, target.reshape(1, 3),
                _evaluate=lambda values: self._topology_face_points_many(face_id, values),
                _batch_samples=True)[0]
            return float(uv[0]), float(uv[1])

        model = self

        class _TopologySurface:
            def evaluate(self, u: float, v: float) -> np.ndarray:
                return model.face_point(face_id, u, v)

            def local_uv(self, candidate: object) -> Tuple[float, float]:
                return closest_uv(self, candidate)

        return closest_uv(_TopologySurface(), point)

    def _plane_trim_uv(self, surface: Plane, points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        """Coordinates of a flat face's own points in its frame, which need not reach round the face.

        A ``Plane`` is ``origin + u*u_vector + v*v_vector`` without an end: a face made with unit axes, with the
        axes of an importer, or with more than a parallelogram between its corners goes on past ``0 <= u, v <= 1``.
        Its coordinates there are the plain inverse, as in ``face_support_local_uv``. Only what lies past the unit
        square by rounding, or by no more than the length tolerance, is put on its side, as ``face_local_uv`` does.
        """

        values = np.asarray(points, dtype=float).reshape((-1, 3))
        raw = np.asarray([surface.local_uv(point) for point in values], dtype=float).reshape((-1, 2))
        made = np.clip(raw, 0.0, 1.0)
        past = np.abs(raw - made)
        if np.any(past):
            # Each coordinate by itself, with the last step of the numbers that go into it: a long axis says nothing about
            # the other one.
            axes = np.column_stack((surface.u_vector, surface.v_vector))
            sizes = np.linalg.norm(axes, axis=0)
            with np.errstate(all="ignore"):
                rows = np.abs(np.linalg.pinv(axes / sizes))
                rounding = (np.spacing(np.maximum(np.abs(values), np.abs(surface.origin)))
                            + 2.0 * np.finfo(float).eps * np.abs(values - surface.origin)) @ rows.T
                beyond = ~(past * sizes <= self.tolerance.length + rounding)
            made[beyond] = raw[beyond]
            # Two coordinates, each put on its side, can move the point farther than the tolerance together.
            moved = np.linalg.norm((made - raw) @ axes.T, axis=1) > self.tolerance.length
            made[moved] = raw[moved]
        return made

    def _face_trim_local_uv(self, face_id: int, point: Sequence[float]) -> Tuple[float, float]:
        """Coordinates of a point of the face in the chart of ``face_trim_loops_uv``.

        ``face_local_uv`` stays inside the unit square; this one follows a flat face past the square of its ``Plane``, and
        there names the point in space within the tolerance or its last steps, or refuses.
        """

        face = self._require_face(face_id)
        evaluable = face.parameterization if face.parameterization is not None else face.surface
        if not isinstance(evaluable, Plane):
            asked = self._asked_outline(face_id)
            evaluable = asked[1]
            with self._one_state(face_id, asked):
                found = self.face_local_uv(face_id, point)
                if (type(evaluable) in (Cylinder, Cone) and not _trim_candidates_on()
                        and not _within_patch(evaluable, np.reshape(found, (1, 2)))[0]):
                    with self._undisturbed():
                        past = self._past_patch(face_id)
                        if past is not None:
                            u, v = past[1].to_stored(past[0].face_local_uv(face_id, point))
                            found = float(u), float(v)
            return found
        self._require_ordinary_trims(face, "a local coordinate")
        point = _vector3(point, "point")
        raw = np.array(evaluable.local_uv(point))
        found = np.clip(raw, 0.0, 1.0)
        if not np.array_equal(found, raw):
            def away(uv):
                gap = evaluable.evaluate(*uv) - point
                return gap - float(gap @ evaluable.normal) * evaluable.normal
            limit = self.tolerance.length
            distance = float(np.linalg.norm(away(found)))
            if distance > limit and self._flat_face_goes_past(face_id, face, evaluable):
                # Two coordinates put on their sides, or one of two axes at a small angle, can name a point farther off.
                for uv in (self._plane_trim_uv(evaluable, point)[0], raw):
                    if float(np.linalg.norm(away(uv))) <= limit:
                        return float(uv[0]), float(uv[1])
                return self._require_named(face_id, evaluable, point)
        return float(found[0]), float(found[1])

    def _require_named(self, face_id: int, surface: Plane, point: np.ndarray) -> Tuple[float, float]:
        found = _named_on_plane(surface, point, self.tolerance.length)
        if found is None:
            raise GeometryError(f"face {face_id}: the axes of its Plane are so nearly parallel that no coordinates name "
                                "a point of it within the tolerance")
        return found

    def _flat_face_goes_past(self, face_id: int, face: Face, surface: Plane) -> bool:
        """Whether the outline goes past the parallelogram of the ``Plane``, also between its sampled points."""

        if _leaves_unit_square(self.face_trim_loops_uv(face_id)):
            return True
        if all(isinstance(self.edges[use.edge].curve, Straight) for loop in (face.loop, *face.holes) for use in loop):
            return False
        from ._covering_patch import goes_past_sides
        return goes_past_sides(self, face, surface)

    def _validation_face_local_uv_many(self, face_id, points):
        """Project validation samples without caching uncommitted geometry."""
        face = self._require_face(face_id)
        evaluable = face.parameterization if face.parameterization is not None else face.surface
        if (self._transaction_journal is not None
                and self._batch_topology_supported(face, _validation=True)
                and (evaluable is None or
                     type(evaluable) is CoonsSurface and not evaluable.has_boundaries)
                and getattr(self.face_point, '__func__', None) is GeometryModel.face_point):
            return _closest_uv_many(None, np.asarray(points, dtype=float),
                _evaluate=lambda uv: self._topology_face_points_many(face_id, uv),
                _batch_samples=True)
        return self.face_local_uv_many(face_id, points)

    def face_local_uv_many(
        self, face_id: int, points: Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """Return bounded local coordinates for finite points, shaped ``(n, 2)``.

        Built-in analytic surfaces use the same inverse as scalar ``local_uv``;
        other surfaces retain the scalar owner implementation.
        """
        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a local coordinate")
        values = np.asarray(points, dtype=float)
        if values.size == 0:
            if values.ndim != 2 or values.shape[1] != 3:
                raise GeometryError("face local UV points must have shape (n, 3)")
            return np.empty((0, 2), dtype=float)
        if values.ndim != 2 or values.shape[1] != 3 or not np.all(np.isfinite(values)):
            raise GeometryError("face local UV points must be finite (n, 3) coordinates")
        evaluable = face.parameterization if face.parameterization is not None else face.surface
        if isinstance(evaluable, (Plane, Cylinder, Cone)):
            return np.clip(self._builtin_local_uv_many(evaluable, values), 0.0, 1.0)
        if isinstance(evaluable, ExtrudedSurface):
            return np.clip(evaluable.local_uv_many(values), 0.0, 1.0)
        return self._face_local_uv_rows(face_id, values)

    def _face_local_uv_rows(
        self, face_id: int, points: Sequence[Sequence[float]] | np.ndarray
    ) -> np.ndarray:
        """``face_local_uv`` for each point, row for row, shaped ``(n, 2)``.

        Explicit ruled and Coons patches run the scalar Gauss-Newton inverse
        for all points at once (``_closest_uv_many`` is identical per row);
        every other surface uses the scalar call.
        """
        face = self._require_face(face_id)
        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        if type(evaluable) is RuledSurface or (
            type(evaluable) is CoonsSurface and evaluable.has_boundaries
        ):
            targets = np.asarray(
                [_vector3(point, "point") for point in points], dtype=float
            ).reshape((-1, 3))
            return np.clip(_closest_uv_many(evaluable, targets), 0.0, 1.0)
        if ((evaluable is None or (type(evaluable) is CoonsSurface and not evaluable.has_boundaries))
                and self._batch_topology_supported(face)):
            targets = np.asarray(points, dtype=float).reshape((-1, 3))
            return _closest_uv_many(None, targets,
                _evaluate=lambda uv: self._topology_face_points_many(face_id, uv),
                _batch_samples=True)
        return np.asarray(
            [self.face_local_uv(face_id, point) for point in points], dtype=float,
        ).reshape((-1, 2))

    def face_support_local_uv(
        self, face_id: int, point: Sequence[float]
    ) -> Tuple[float, float]:
        """Invert the authoritative support without consulting parameterization."""

        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a local coordinate")
        if face.surface is None:
            raise GeometryError(f"face {face_id} has no authoritative support surface")
        if not isinstance(face.surface, CoonsSurface) or face.surface.has_boundaries:
            if not hasattr(face.surface, "local_uv"):
                raise NoLocalInverseError(f"face {face_id}: a {type(face.surface).__name__} support has no local (u, v) inverse")
            local = face.surface.local_uv(point)
            return float(local[0]), float(local[1])
        model = self

        class _Support:
            def evaluate(self, u: float, v: float) -> np.ndarray:
                return model._topology_face_point(face_id, u, v)

            def local_uv(self, candidate: object) -> Tuple[float, float]:
                return closest_uv(self, candidate)

        # Only the committed, built-in straight-sided patch has no
        # external evaluator whose repeated calls could be observable.
        if (type(self) is GeometryModel and type(face.surface) is CoonsSurface
                and self._transaction_journal is None and len(face.corners) == 4
                and all(len(side) == 1 and type(self.edges[side[0].edge].curve) is Straight
                        for side in face.sides())):
            return _bounded_closest_uv(_Support(), point, (0.5, 0.5), 30, fixed_point=True)
        return closest_uv(_Support(), point)

    def project_to_face(
        self, face_id: int, point: Sequence[float]
    ) -> Tuple[np.ndarray, Tuple[float, float], float]:
        """Project a point to a face and return point, UV and distance.

        ``face_point`` of the UV is the point. Where the unit square of a
        ``Plane``, or the stored height or sweep of a ``Cylinder`` or ``Cone``,
        does not reach round the face, a UV can lie outside ``0..1``.
        """

        face_id = validate_local_id(face_id, name="face ID")
        target = np.asarray(point, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise GeometryError("projection point must be a finite 3-vector")
        asked = self._asked_outline(face_id)
        face = asked[0]
        self._require_ordinary_trims(face, "a nearest point")
        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        from .r4_angular_patch import require_trim_decision_frame
        require_trim_decision_frame(evaluable, face_id)
        if isinstance(evaluable, Cone) or isinstance(face.surface, Cylinder) or type(face.surface) is Cone:
            from .r4_trim_membership import trim_membership_enabled
            if trim_membership_enabled():
                from .r4_cone_trim import project, model_certificate
                if type(face.surface) is Cone and not isinstance(evaluable, Cone):
                    # A stored cone answers through its other parameterization, inside the range only (decision 99).
                    from .r4_trim_membership import require_supported_input
                    require_supported_input(self, face_id, face)
                    certificate = None
                else:
                    with self._one_state(face_id, asked):
                        certificate = model_certificate(self, face_id, evaluable)
                        found = None if certificate is None else project(certificate, target, self.tolerance.length)
                if certificate is not None:
                    return found
        trim_loops = None if type(evaluable) in (Cylinder, Cone) else self.face_trim_loops_uv(face_id)
        if isinstance(evaluable, (Plane, Cylinder, Cone)):
            with self._one_state(face_id, asked):
                projected, uv, distances = self._project_builtin_face_many(
                    face_id, evaluable, target.reshape(1, 3), trim_loops
                )
            return projected[0], (float(uv[0, 0]), float(uv[0, 1])), float(distances[0])
        return self._project_to_face_with_trim(face_id, target, trim_loops)

    def _project_to_face_with_trim(
        self,
        face_id: int,
        target: np.ndarray,
        trim_loops: Tuple[np.ndarray, ...],
    ) -> Tuple[np.ndarray, Tuple[float, float], float]:
        """Scalar qualified fallback using already-computed trim coordinates."""

        uv = self._untrimmed_face_projection_uv(face_id, target)
        projected = self.face_point(face_id, *uv)
        if not self._face_contains_uv_polygons(np.asarray(uv), trim_loops):
            projected = self._closest_face_boundary_point(face_id, target)
            uv = self.face_local_uv(face_id, projected)
        distance = float(np.linalg.norm(projected - target))
        return projected, uv, distance

    def _untrimmed_face_projection_uv(
        self, face_id: int, target: np.ndarray
    ) -> Tuple[float, float]:
        """Return a deterministic closest candidate on the untrimmed patch."""

        face = self._require_face(face_id)
        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        if isinstance(evaluable, (Plane, Cylinder, Cone)):
            uv, _inside_domain = self._builtin_projection_uv_many(
                evaluable, target.reshape(1, 3)
            )
            return float(uv[0, 0]), float(uv[0, 1])
        uv = self.face_local_uv(face_id, target)
        return (
            float(np.clip(uv[0], 0.0, 1.0)),
            float(np.clip(uv[1], 0.0, 1.0)),
        )

    def _angular_projection_many(
        self,
        surface: Cylinder | Cone,
        offsets: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Closest bounded sweep parameters and their radial unit vectors."""

        radial_x = offsets @ surface.radial_direction
        radial_y = offsets @ surface.circumferential_direction
        radial_length = np.hypot(radial_x, radial_y)
        angles = np.arctan2(radial_y, radial_x)
        sweep = float(surface.sweep_angle)
        extent = abs(sweep)
        direction = 1.0 if sweep > 0.0 else -1.0
        period = 2.0 * float(np.pi)
        directed_delta = np.mod(direction * (angles - surface.start_angle), period)
        covers_direction = (
            directed_delta <= extent + self.tolerance.angular
        ) | (extent >= period - self.tolerance.angular)
        inside_u = np.clip(directed_delta / extent, 0.0, 1.0)

        end_angle = surface.start_angle + sweep
        start_distance = 1.0 - np.cos(angles - surface.start_angle)
        end_distance = 1.0 - np.cos(angles - end_angle)
        endpoint_u = np.where(start_distance <= end_distance, 0.0, 1.0)
        u = np.where(covers_direction, inside_u, endpoint_u)
        # On the axis every angular parameter is exactly tied. Choose the
        # lowest normalized parameter to keep the result deterministic.
        u = np.where(radial_length <= np.finfo(float).tiny, 0.0, u)
        made_angles = surface.start_angle + u * sweep
        radial = (
            np.cos(made_angles)[:, None] * surface.radial_direction
            + np.sin(made_angles)[:, None] * surface.circumferential_direction
        )
        return u, radial

    def _builtin_projection_uv_many(
        self,
        surface: Plane | Cylinder | Cone,
        targets: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Batch closest candidates on normalized built-in surface patches."""

        offsets = targets - surface.origin
        if isinstance(surface, Plane):
            matrix = np.column_stack((surface.u_vector, surface.v_vector))
            raw_uv = np.linalg.lstsq(matrix, offsets.T, rcond=None)[0].T
            inside_domain = np.all((raw_uv >= 0.0) & (raw_uv <= 1.0), axis=1)
            return np.clip(raw_uv, 0.0, 1.0), inside_domain

        u, radial = self._angular_projection_many(surface, offsets)
        if isinstance(surface, Cylinder):
            v = np.clip((offsets @ surface.axis) / surface.height, 0.0, 1.0)
        else:
            radial_slope = surface.radius_end - surface.radius_start
            directions = radial_slope * radial + surface.height * surface.axis
            denominator = radial_slope * radial_slope + surface.height * surface.height
            if denominator <= 0.0:
                raise GeometryError("cone has a degenerate generator direction")
            origins = surface.origin + surface.radius_start * radial
            v = np.clip(
                np.einsum("ij,ij->i", targets - origins, directions) / denominator,
                0.0,
                1.0,
            )
        return np.column_stack((u, v)), np.ones(len(targets), dtype=bool)

    @staticmethod
    def _regularize_apex_uv(surface: Cone, support_uv: np.ndarray, loop_sizes: List[int]) -> np.ndarray:
        """Give a cone's apex (where the azimuth is undefined) the mean azimuth of its loop neighbours."""

        radius = (1.0 - support_uv[:, 1]) * surface.radius_start + support_uv[:, 1] * surface.radius_end
        apex = np.abs(radius) <= 1e-12 * max(surface.radius_start, surface.radius_end)
        if not np.any(apex):
            return support_uv
        result = np.array(support_uv, copy=True)
        start = 0
        for size in loop_sizes:
            for offset in range(size):
                index = start + offset
                if apex[index]:
                    before, after = start + (offset - 1) % size, start + (offset + 1) % size
                    if not apex[before] and not apex[after]:
                        result[index, 0] = 0.5 * (support_uv[before, 0] + support_uv[after, 0])
            start += size
        return result

    @staticmethod
    def _builtin_local_uv_many(
        surface: Plane | Cylinder | Cone,
        targets: np.ndarray,
    ) -> np.ndarray:
        """Vectorized, unbounded equivalent of built-in ``local_uv`` calls."""

        offsets = np.asarray(targets, dtype=float) - surface.origin
        if isinstance(surface, Plane):
            matrix = np.column_stack((surface.u_vector, surface.v_vector))
            return np.linalg.lstsq(matrix, offsets.T, rcond=None)[0].T

        axial = offsets @ surface.axis
        radial = offsets - axial[:, None] * surface.axis
        angles = np.arctan2(
            radial @ surface.circumferential_direction,
            radial @ surface.radial_direction,
        )
        raw = angles - surface.start_angle
        period = 2.0 * float(np.pi)
        if surface.sweep_angle > 0.0:
            delta = np.mod(raw, period)
            endpoint = np.abs(delta - period)
        else:
            delta = -np.mod(-raw, period)
            endpoint = np.abs(delta + period)
        tolerance = 64.0 * np.finfo(float).eps * np.maximum.reduce(
            (
                np.ones_like(raw),
                np.abs(angles),
                np.full_like(raw, abs(surface.start_angle)),
                np.full_like(raw, abs(surface.sweep_angle)),
            )
        )
        delta = np.where((np.abs(raw) <= tolerance) | (endpoint <= tolerance), 0.0, delta)
        if surface.sweep_angle > 0.0:
            before = delta - period
            delta = np.where((delta > surface.sweep_angle) & (-before < delta - surface.sweep_angle), before, delta)
        else:
            before = delta + period
            delta = np.where((delta < surface.sweep_angle) & (before < surface.sweep_angle - delta), before, delta)
        return np.column_stack(
            (delta / surface.sweep_angle, axial / surface.height)
        )

    def _noted_edits(self) -> dict:
        """The store that an edit clears as it begins. A subclass may shut its cache within a transaction: then an empty one,
        and the edits are those the journal counts."""

        return self._material_domain_cache if type(self) is GeometryModel or self._transaction_journal is None else {}

    def _noting_edits(self):
        """A context that gives a function: whether an edit began since, also one that was rolled back.

        A plain method, as ``transaction``: the qualified planner can select and check it."""

        return _NotedEdits(self, self._noted_edits())

    @contextmanager
    def _undisturbed(self):
        """Raise at the end when an edit began meanwhile, also one that was rolled back: what was made may mix two states."""

        with self._noting_edits() as edited:
            yield
            if edited():
                raise GeometryError("the model changed while a question about it was answered")

    def _asked_outline(self, face_id: int):
        """``(face, chart, asked)``: the face with its chart, and for a wall the immutable records of its outline, of one state."""

        for _ in range(8):
            journal, revision = self._transaction_journal, self._revision
            entered = None if journal is None else journal.entered
            face = self._require_face(face_id)
            chart = face.surface if face.parameterization is None else face.parameterization
            if type(chart) not in (Cylinder, Cone):
                return face, chart, None
            asked = self._outline_records(face)
            if (asked is not None and self._faces.get(face_id) is face and self._revision == revision
                    and self._transaction_journal is journal and (journal is None or journal.entered == entered)):
                return face, chart, (*asked, journal, revision, entered)
        raise GeometryError("the model changed while a question about it was answered")

    def _outline_records(self, face):
        edges, vertices, every, points = {}, {}, self._edges, self._vertices
        try:
            for loop in (face.loop, *face.holes):
                for use in loop:
                    edge = edges[use.edge] = every[use.edge]
                    vertices[edge.start], vertices[edge.end] = points[edge.start], points[edge.end]
                    if type(edge.curve) in (Arc, Spline):
                        for vertex in getattr(edge.curve, "control_vertices", None) or (edge.curve.via_vertex,):
                            vertices[vertex] = points[vertex]
        except KeyError:                                # an edit is taking the outline away
            return None
        return edges, vertices

    def _one_state(self, face_id: int, asked):
        """Raise at the end when an edit began meanwhile, and the wall goes past its patch as it was asked about or as it is now.

        ``asked``: what ``_asked_outline`` gave. What was made may mix two states, also where the chart is the same. A wall
        within its patch before and after such an edit keeps its answer, and so does a flat face.
        """

        return _OneState(self, face_id, asked)

    def _require_ordinary_through_edit(self, face_id: int, asked) -> None:
        from ._covering_patch import covering
        from .r4_trim_membership import TrimMembershipRefusal
        face, chart, records = asked
        now = self._require_face(face_id)
        before = GeometryModel(tolerance=self._tolerance)
        for kind, kept in zip(("edge", "vertex"), records):
            for identifier, record in kept.items():
                before._set_entity_unjournalled(kind, identifier, record)
        try:
            past = (covering(self, now) is not None
                    or covering(before, replace(face, surface=chart, parameterization=None)) is not None)
        except (TrimMembershipRefusal, KeyError):
            past = True
        if past:
            raise GeometryError("the model changed while a question about it was answered")

    def _covered_query(self, first, second):
        """``_covering_patch.covered_query``. A method, as ``_past_patch``: a query names no model class of its own."""

        from ._covering_patch import covered_query
        return covered_query(self, first, second)

    def _past_patch(self, face_id: int, keep: bool = False):
        """``(model, Covering)`` of a cylinder or cone face whose outline goes past its stored patch, else ``None``.

        The model holds only that face, on a surface whose patch ends with the outline (``_covering_patch``); its
        coordinates are those of the ``Covering``. Kept while the committed document is unchanged; that a face is an
        ordinary one is kept for ``keep``.
        """

        face = self._require_face(face_id)
        if type(face.surface) not in (Cylinder, Cone):
            return None
        held, revision, committed = self._kept_past_patch(face), self._revision, self._transaction_journal is None
        if held is not None:
            return held[3]
        from ._covering_patch import covered_model
        with self._undisturbed():
            made = covered_model(self, (face_id,))
            found = None if made is None else (made[0], made[1][face_id])
        if (committed and self._transaction_journal is None and self._revision == revision
                and self._faces.get(face_id) is face and _default_r4_ambient() and (found is not None or keep)):
            self._material_domain_cache["past", int(face_id)] = revision, self._tolerance, face, found
        return found

    def _kept_past_patch(self, face):
        """The entry ``_past_patch`` keeps for this face of the committed document, if it still holds."""

        if self._transaction_journal is not None:
            return None
        held = self._material_domain_cache.get(("past", int(face.id)))
        if (held is not None and held[2] is face and held[0] == self._revision and held[1] is self._tolerance
                and self._transaction_journal is None and _default_r4_ambient()):
            return held                                 # in another context the stored face may not be supported input
        return None

    def _material_domain(self, face_id: int):
        """``MaterialDomain.from_model``, reused for default users while nothing it reads changed.

        The domain is a function of the committed model and the ambient R4
        state.  It is reused only outside a transaction, with every R4/R3
        context, opt-in and recorder at its default (those record coverage, ledgers or
        main answers while building), for the same Face object at the same
        revision, tolerance and per-edge decomposition-seam tags (``tag`` does
        not advance the revision).  A refusal is never cached.
        """

        from . import material_arrangement as ma
        if self._transaction_journal is not None or not _default_r4_ambient():
            return ma.MaterialDomain.from_model(self, ma.StoredPatchOf(face_id))
        face = self._require_face(face_id)
        from .entities import EntityRef
        def current_key():
            # ``None`` means "do not reuse"; that includes a model another
            # caller is changing under this read, so nothing is raised here.
            try:
                inputs = _material_domain_inputs(self, face)
                if inputs is None:
                    return None
                return (self._revision, self._tolerance, inputs, tuple(
                    "intersection_decomposition_seam" in self._tags.get(EntityRef("edge", use.edge), ())
                    for loop in (face.loop, *face.holes) for use in loop))
            except Exception:
                return None

        cache = self._material_domain_cache
        cached = cache.get(int(face_id))
        if cached is not None and cached[1] is face and cached[0] == current_key():
            return cached[2]
        # Kept only if the key reads the same before and after the build (so
        # a build that first resolves an arc's cached circle is not kept) and no transaction was open or began meanwhile (an edit
        # that rolls back restores the key): the token is stored before the
        # journal is read, and a transaction that begins later clears it.
        building, token = ("building", int(face_id)), object()
        cache[building] = token
        committed = self._transaction_journal is None
        before = current_key()
        try:
            domain = ma.MaterialDomain.from_model(self, ma.StoredPatchOf(face_id))
            after = current_key()
        finally:
            undisturbed = cache.pop(building, None) is token
        if committed and undisturbed and before is not None and before == after:
            cache[int(face_id)] = (before, face, domain)
        elif (committed and undisturbed and before is None and after is None and type(domain) is ma.MaterialDomain
                and _setup_slot_eligible(self, face, domain)):
            # A domain of a shape the model keeps no domain for (an elliptic boundary) is never reused, but the
            # setup of its first angular walk is query independent: one model-wide slot (key -1, never a face id,
            # cleared with the cache at edits) carries the last completed one to the next freshly built domain, which
            # validates every input itself (``r4_angular_loop._SetupProof``). Only after a committed, undisturbed build
            # of a native full-turn Cylinder face of one loop (``_setup_slot_eligible``): never inside a transaction,
            # a change hook or a subclass of the model.
            held = cache.get(-1)
            if (type(held) is tuple and len(held) == 4 and type(held[0]) is int and held[0] == self._revision
                    and held[1] is self._tolerance and held[2] is face and type(held[3]) is list
                    and len(held[3]) == 1):
                slot = held[3]
            else:
                slot = [None]
                cache[-1] = (self._revision, self._tolerance, face, slot)
            object.__setattr__(domain, "_angular_setup_proof", slot)
        return domain

    def _project_past_patch(self, face_id, surface, targets, within, past):
        """Nearest points of a face that goes on past its stored patch.

        A foot within the stored patch is the foot on the whole surface, and is decided there as for any other face.
        The others were clipped to the patch and are found on the surface that reaches round the face.
        """

        projected, uv, distances = np.empty((len(targets), 3)), np.empty((len(targets), 2)), np.empty(len(targets))
        if np.any(within):
            projected[within], uv[within], distances[within] = self._project_builtin_face_many(
                face_id, surface, targets[within], None)        # its caller compares the charts
        if not np.all(within):
            made, rows, lengths = past[0].project_to_face_many(face_id, targets[~within])
            projected[~within], uv[~within], distances[~within] = made, past[1].to_stored(rows), lengths
        return projected, uv, distances

    def _project_builtin_face_many(
        self,
        face_id: int,
        surface: Plane | Cylinder | Cone,
        targets: np.ndarray,
        trim_loops: Tuple[np.ndarray, ...] | None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Admit built-in candidates against their material trims."""

        uv, inside_domain = self._builtin_projection_uv_many(surface, targets)
        if type(surface) in (Cylinder, Cone) and not _trim_candidates_on():
            # A foot at an end of the stored patch may have been clipped to it, and the face may go on there.
            within = _within_patch(surface, uv)
            if not np.all(within):
                with self._undisturbed():
                    past = self._past_patch(face_id)
                    if past is not None:
                        now = self._require_face(face_id)
                        if (now.surface if now.parameterization is None else now.parameterization) is not surface:
                            # The feet are on the chart from before an edit, and what follows would be on that after it.
                            raise GeometryError("the model changed while a question about it was answered")
                        return self._project_past_patch(face_id, surface, targets, within, past)
        projected = _evaluate_surface_many(surface, uv).reshape((-1, 3))
        cover = pieces = None
        known = [None]*len(uv)
        if trim_loops is None:
            if type(surface) is Cylinder and _default_r4_ambient():
                from .r4_loop_cover import CoverUse
                cover = CoverUse.of(self, face_id)
                if cover is not None and cover.all_inside(uv):
                    # Every foot is proved inside by the boxes an earlier walk on the same bits left.
                    return projected, uv, np.linalg.norm(projected - targets, axis=1)
            if type(surface) in (Cylinder, Cone):
                from .r4_walk_tree import TreeUse
                pieces = TreeUse.of(self, face_id)
                if pieces is not None:
                    # The walk's own answers, from the boundary pieces kept for this content of the face.
                    known = pieces.known(uv, cover)
        if trim_loops is None and None in known:
            from .material_arrangement import MaterialDomain
            from .r4_trim_membership import TrimMembershipRefusal

            domain = self._material_domain(face_id) if pieces is None or pieces.domain is None else pieces.domain
            if domain.support is not surface and not _r4_model_contexts_on():
                # An equal copy of the chart (document round trip, replace())
                # is unsupported here; with both R4 contexts off it keeps
                # main's sampled-trim route (decision 111, A1/D5).
                trim_loops = self.face_trim_loops_uv(face_id)
            elif domain.support is not surface:
                raise TrimMembershipRefusal(face_id, "projection_chart", "projection and material charts are not identical")
        if trim_loops is None:
            # A foot in the boundary band goes to the bounded edge search.
            # The band alone cannot certify the foot's material side.
            inside_trim = np.empty(len(uv), dtype=bool)
            for index, candidate in enumerate(uv):
                if cover is not None and cover.inside(float(candidate[0]), float(candidate[1])):
                    inside_trim[index] = True
                    continue
                if cover is not None and cover.on_edge(float(candidate[0]), float(candidate[1])):
                    inside_trim[index] = False
                    continue
                if known[index] is not None:
                    inside_trim[index] = known[index]
                    if known[index] and cover is not None:
                        cover.walked(True, None, self.tolerance.length)     # as after the walk, in the order of the points
                    continue
                inside_trim[index] = domain.contains_uv(candidate, self.tolerance.length, boundary=False)
                if cover is not None:
                    cover.walked(bool(inside_trim[index]), domain, self.tolerance.length)
                if pieces is not None:
                    pieces.walked(domain)
        else:
            if isinstance(surface, Plane) and _leaves_unit_square(trim_loops):
                # The face goes on past the unit square of its frame: only its trim bounds it.
                uv = self._builtin_local_uv_many(surface, targets)
                projected = _evaluate_surface_many(surface, uv).reshape((-1, 3))
                inside_domain = np.ones(len(uv), dtype=bool)
                gaps = targets - projected
                gaps -= np.outer(gaps @ surface.normal, surface.normal)
                for index in np.flatnonzero(np.linalg.norm(gaps, axis=1) > self.tolerance.length):
                    foot = targets[index] - float((targets[index] - surface.origin) @ surface.normal) * surface.normal
                    uv[index] = self._require_named(face_id, surface, foot)
                    projected[index] = surface.evaluate(*uv[index])
                inside_trim = self._points_round_trim(uv, trim_loops)
            else:
                inside_trim = self._points_in_face_trim(uv, trim_loops)
        boundary_indices = np.flatnonzero(~(inside_domain & inside_trim))
        for index in boundary_indices:
            boundary = self._closest_face_boundary_point(face_id, targets[index])
            projected[index] = boundary
            uv[index] = np.asarray(self._face_trim_local_uv(face_id, boundary), dtype=float)
        distances = np.linalg.norm(projected - targets, axis=1)
        return projected, uv, distances

    def _projection_from_uv(
        self,
        face_id: int,
        target: np.ndarray,
        uv: Sequence[float],
        trim_loops: Tuple[np.ndarray, ...],
    ) -> Tuple[np.ndarray, Tuple[float, float], float]:
        made_uv = np.asarray(uv, dtype=float)
        if made_uv.shape != (2,) or not np.all(np.isfinite(made_uv)):
            raise GeometryError("face coordinates must be a finite pair")
        made_uv = np.clip(made_uv, 0.0, 1.0)
        projected = self.face_point(face_id, float(made_uv[0]), float(made_uv[1]))
        if not self._face_contains_uv_polygons(made_uv, trim_loops):
            projected = self._closest_face_boundary_point(face_id, target)
            made_uv = np.asarray(self.face_local_uv(face_id, projected), dtype=float)
        return (
            projected,
            (float(made_uv[0]), float(made_uv[1])),
            float(np.linalg.norm(projected - target)),
        )

    def _project_to_face_seeded(
        self,
        face_id: int,
        point: np.ndarray,
        initial_uv: Sequence[float],
        trim_loops: Tuple[np.ndarray, ...],
        baseline: Tuple[np.ndarray, Tuple[float, float], float],
    ) -> Tuple[np.ndarray, Tuple[float, float], float]:
        """Deterministic seeded Gauss-Newton projection for nonlinear maps."""

        uv = np.asarray(initial_uv, dtype=float).copy()
        if uv.shape != (2,) or not np.all(np.isfinite(uv)):
            raise GeometryError("initial face coordinates must be a finite pair")
        uv[:] = np.clip(uv, 0.0, 1.0)
        target = np.asarray(point, dtype=float)
        for _ in range(30):
            current = self.evaluate_face_many(face_id, uv[None, :])[0]
            du, dv = self.face_derivatives_many(face_id, uv[None, :])
            jacobian = np.column_stack((du[0], dv[0]))
            delta, *_ = np.linalg.lstsq(jacobian, target - current, rcond=None)
            next_uv = np.clip(uv + delta, 0.0, 1.0)
            if float(np.linalg.norm(next_uv - uv)) <= self.tolerance.parameter:
                uv = next_uv
                break
            uv = next_uv
        seeded = self._projection_from_uv(face_id, target, uv, trim_loops)
        # A seed is an optimization hint, never permission to return a worse
        # stationary point. Stable UV ordering makes equal-distance choices
        # deterministic.
        return min(
            (baseline, seeded),
            key=lambda value: (
                value[2], value[1][0], value[1][1]
            ),
        )

    def project_to_face_many(
        self,
        face_id: int,
        xyz: Sequence[Sequence[float]] | np.ndarray,
        initial_uv: Sequence[Sequence[float]] | np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized projection returning points, UVs, and distances."""

        face_id = validate_local_id(face_id, name="face ID")
        asked = self._asked_outline(face_id)
        face = asked[0]
        self._require_ordinary_trims(face, "a nearest point")
        points = np.asarray(xyz, dtype=float)
        if points.ndim == 1 and points.size == 0:
            points = points.reshape(0, 3)
        if points.ndim == 1 and points.shape == (3,):
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3 or not np.all(np.isfinite(points)):
            raise GeometryError("projection points must be a finite (n, 3) array")
        initials: np.ndarray | None = None
        if initial_uv is not None:
            initials = self._uv_array(initial_uv)
            if len(initials) != len(points):
                raise GeometryError("initial_uv must match the number of projection points")
        if len(points) == 0:
            return np.empty((0, 3)), np.empty((0, 2)), np.empty(0)

        evaluable = (
            face.parameterization
            if face.parameterization is not None
            else face.surface
        )
        from .r4_angular_patch import require_trim_decision_frame
        require_trim_decision_frame(evaluable, face_id)
        if isinstance(evaluable, Cone) or isinstance(face.surface, Cylinder) or type(face.surface) is Cone:
            from .r4_trim_membership import trim_membership_enabled
            if trim_membership_enabled():
                from .r4_cone_trim import project, model_certificate
                if type(face.surface) is Cone and not isinstance(evaluable, Cone):
                    # A stored cone answers through its other parameterization, inside the range only (decision 99).
                    from .r4_trim_membership import require_supported_input
                    require_supported_input(self, face_id, face)
                    certificate = None
                else:
                    with self._one_state(face_id, asked):
                        certificate = model_certificate(self, face_id, evaluable)
                        rows = None if certificate is None else [
                            project(certificate, point, self.tolerance.length) for point in points]
                if certificate is not None:
                    return tuple(np.asarray(column) for column in zip(*rows))
        trim_loops = None if type(evaluable) in (Cylinder, Cone) else self.face_trim_loops_uv(face_id)
        if isinstance(evaluable, (Plane, Cylinder, Cone)):
            # Exact analytical projection does not need an iterative seed. A
            # supplied seed is still validated above, but cannot alter the
            # deterministic closest result.
            with self._one_state(face_id, asked):
                answer = self._project_builtin_face_many(
                    face_id, evaluable, points, trim_loops
                )
            return answer

        if initials is None and not face.holes and self._batch_topology_supported(face):
            uv = self.face_local_uv_many(face_id, points)
            projected = self.evaluate_face_many(face_id, uv)
            inside = self._points_in_face_trim(uv, trim_loops)
            for index in np.flatnonzero(~inside):
                # Preserve the scalar trim-boundary decision and its inverse.
                projected[index] = self._closest_face_boundary_point(face_id, points[index])
                uv[index] = self.face_local_uv(face_id, projected[index])
            distances = np.asarray([float(np.linalg.norm(point-target))
                                    for point, target in zip(projected, points)])
            return projected, uv, distances

        baselines = [
            self._project_to_face_with_trim(face_id, point, trim_loops)
            for point in points
        ]
        results = (
            baselines
            if initials is None
            else [
                self._project_to_face_seeded(
                    face_id,
                    point,
                    initials[index],
                    trim_loops,
                    baselines[index],
                )
                for index, point in enumerate(points)
            ]
        )
        return (
            np.asarray([value[0] for value in results], dtype=float).reshape((-1, 3)),
            np.asarray([value[1] for value in results], dtype=float).reshape((-1, 2)),
            np.asarray([value[2] for value in results], dtype=float),
        )

    def face_contains_uv(self, face_id: int, uv: Sequence[float]) -> bool:
        """Whether local coordinates lie in the outer trim and outside holes."""

        face = self._require_face(face_id)
        from .nurbs_intersection_faces import is_curve_trimmed_face
        if is_curve_trimmed_face(self, face):
            from .nurbs_curve_faces import curve_trimmed_face_contains
            return curve_trimmed_face_contains(self, face.id, uv)       # the exact numbers of the caller
        candidate = np.asarray(uv, dtype=float)
        if candidate.shape != (2,):
            raise GeometryError("local coordinates must contain u and v")

        from .r4_angular_patch import require_trim_decision_frame
        evaluable = face.parameterization if face.parameterization is not None else face.surface
        require_trim_decision_frame(evaluable, face_id)
        if (type(evaluable) in (Cylinder, Cone) and not _trim_candidates_on()
                and not _within_patch(evaluable, candidate.reshape(1, 2))[0]):
            with self._undisturbed():
                past = self._past_patch(face_id)
                if past is not None:
                    return past[0].face_contains_uv(face_id, past[1].to_cover(candidate))
        if isinstance(evaluable, Cone) or isinstance(face.surface, Cylinder) or type(face.surface) is Cone:
            from .r4_trim_membership import (
                ConeTrim, CylinderTrim, TrimMembershipRefusal, certificate_for, trim_membership_enabled,
            )
            if trim_membership_enabled():
                from .r4_cone_trim import model_certificate, native_chart_contains
                if type(face.surface) is Cone and not isinstance(evaluable, Cone):
                    # A stored cone answers through its other parameterization, inside the range only (decision 99).
                    from .r4_trim_membership import require_supported_input
                    require_supported_input(self, face_id, face)
                    certificate = None
                else:
                    certificate = model_certificate(self, face_id, evaluable)
                if certificate is not None:
                    return native_chart_contains(certificate, uv, self.tolerance.length)
            elif (type(evaluable) in (Cylinder, Cone) and evaluable is face.surface
                    and not face.holes and len(face.loop) == 4):
                # Default admission is limited to a proven native rectangular
                # chart. The source-binding attempt does not classify a query.
                try:
                    certificate = certificate_for(self, face_id)
                except TrimMembershipRefusal as refusal:
                    if refusal.predicate == "input_range":
                        raise
                    certificate = None
                if type(certificate) in (CylinderTrim, ConeTrim):
                    from .r4_cone_trim import native_chart_contains

                    if not np.all(np.isfinite(candidate)):
                        return False
                    return native_chart_contains(certificate, uv, self.tolerance.length)
        if type(evaluable) in (Cylinder, Cone) and evaluable is face.surface:
            from .material_arrangement import MaterialDomain

            if not np.all(np.isfinite(candidate)):
                return False
            domain = self._material_domain(face_id)
            tolerance = self.tolerance.length
            return domain.contains_uv(candidate, tolerance)
        loops = self.face_trim_loops_uv(face_id)
        if type(evaluable) is Plane and _leaves_unit_square(loops):
            if not np.all(np.isfinite(candidate)):
                return False
            if self._points_round_trim(candidate.reshape(1, 2), loops)[0]:
                return True
            place = np.asarray(evaluable.evaluate(float(candidate[0]), float(candidate[1])), dtype=float)
            return float(np.linalg.norm(self._closest_face_boundary_point(face_id, place) - place)) <= self.tolerance.length
        return self._face_contains_uv_polygons(candidate, loops)

    def _points_round_trim(self, candidates: np.ndarray, polygons: Tuple[np.ndarray, ...]) -> np.ndarray:
        """Which points of a plane the loops go round, without a band along them.

        ``_points_in_face_trim`` takes a band of 1e-10 in the units of the chart as material, centimetres on a large frame.
        For a face past the unit square of its frame the distance in the model decides next to an edge instead.
        """

        inside = np.zeros(len(candidates), dtype=bool)
        if polygons and len(polygons[0]) >= 3 and all(np.all(np.isfinite(loop)) for loop in polygons):
            x, y = candidates[:, 0], candidates[:, 1]
            for number, loop in enumerate(polygons):
                crossed = np.zeros(len(candidates), dtype=bool)
                for (x1, y1), (x2, y2) in zip(np.roll(loop, 1, axis=0).tolist(), loop.tolist()):
                    if y1 != y2:
                        # On which side of the edge: a product keeps the sign that the quotient of the crossing can lose.
                        side = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
                        crossed ^= ((y1 > y) != (y2 > y)) & ((side > 0.0) == (y2 > y1))
                inside = crossed if number == 0 else inside & ~crossed
        return inside

    def _face_contains_uv_polygons(
        self, candidate: np.ndarray, polygons: Tuple[np.ndarray, ...]
    ) -> bool:
        return bool(self._points_in_face_trim(candidate.reshape(1, 2), polygons)[0])

    def _points_in_face_trim(
        self, candidates: np.ndarray, polygons: Tuple[np.ndarray, ...]
    ) -> np.ndarray:
        """Vectorized face-trim membership for already-computed UV loops."""

        if not polygons:
            return np.zeros(len(candidates), dtype=bool)
        inside = self._points_in_polygon(candidates, polygons[0])
        for hole in polygons[1:]:
            inside &= ~self._points_in_polygon(
                candidates, hole, include_boundary=False
            )
        return inside

    @staticmethod
    def _points_in_polygon(
        points: np.ndarray,
        polygon: np.ndarray,
        *,
        include_boundary: bool = True,
    ) -> np.ndarray:
        """Vectorized counterpart of :meth:`_point_in_polygon`."""

        if len(polygon) < 3:
            return np.zeros(len(points), dtype=bool)
        if len(points) * len(polygon) <= 65536 and np.all(np.isfinite(polygon)):
            return GeometryModel._points_in_polygon_block(
                points, polygon, include_boundary=include_boundary
            )
        x = points[:, 0]
        y = points[:, 1]
        inside = np.zeros(len(points), dtype=bool)
        on_boundary = np.zeros(len(points), dtype=bool)
        previous = polygon[-1]
        for current in polygon:
            x1, y1 = float(previous[0]), float(previous[1])
            x2, y2 = float(current[0]), float(current[1])
            segment_x, segment_y = x2 - x1, y2 - y1
            offset_x, offset_y = x - x1, y - y1
            cross = np.abs(segment_x * offset_y - segment_y * offset_x)
            on_boundary |= (
                (cross <= 1.0e-10)
                & (x >= min(x1, x2) - 1.0e-10)
                & (x <= max(x1, x2) + 1.0e-10)
                & (y >= min(y1, y2) - 1.0e-10)
                & (y <= max(y1, y2) + 1.0e-10)
            )
            if segment_y != 0.0:
                crosses = (y1 > y) != (y2 > y)
                crossing_x = x1 + (y - y1) * segment_x / segment_y
                inside ^= crosses & (x < crossing_x)
            previous = current
        return np.where(on_boundary, include_boundary, inside)

    @staticmethod
    def _points_in_polygon_block(
        points: np.ndarray,
        polygon: np.ndarray,
        *,
        include_boundary: bool,
    ) -> np.ndarray:
        """``_points_in_polygon`` with points x edges evaluated at once.

        The same per-edge element-wise expressions as the edge loop; the
        on-boundary flag is their OR and the crossing parity their XOR.
        Degenerate horizontal edges never contribute a crossing.
        """

        x = points[:, 0][:, None]
        y = points[:, 1][:, None]
        current = np.asarray(polygon, dtype=float)
        previous = np.roll(current, 1, axis=0)
        x1, y1 = previous[:, 0][None, :], previous[:, 1][None, :]
        x2, y2 = current[:, 0][None, :], current[:, 1][None, :]
        segment_x, segment_y = x2 - x1, y2 - y1
        offset_x, offset_y = x - x1, y - y1
        cross = np.abs(segment_x * offset_y - segment_y * offset_x)
        on_boundary = np.any(
            (cross <= 1.0e-10)
            & (x >= np.minimum(x1, x2) - 1.0e-10)
            & (x <= np.maximum(x1, x2) + 1.0e-10)
            & (y >= np.minimum(y1, y2) - 1.0e-10)
            & (y <= np.maximum(y1, y2) + 1.0e-10),
            axis=1,
        )
        sloped = segment_y != 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing_x = x1 + (y - y1) * segment_x / segment_y
        crosses = sloped & ((y1 > y) != (y2 > y)) & (x < crossing_x)
        inside = (np.count_nonzero(crosses, axis=1) % 2).astype(bool)
        return np.where(on_boundary, include_boundary, inside)

    def face_trim_loops_uv(
        self, face_id: int, *, curve_samples: int = 17
    ) -> Tuple[np.ndarray, ...]:
        """Return outer and hole trim loops in the face's local UV plane.

        This is the authoritative public bridge for trim-aware tessellation,
        hit testing, and planar export. Curves are sampled deterministically;
        straight segments contribute only their start vertex. On a ``Plane``
        whose unit square does not reach round the face the coordinates go
        below 0 and above 1 (``origin + u*u_vector + v*v_vector`` has no end),
        and so they do on a ``Cylinder`` or ``Cone`` whose stored height or
        sweep does not reach round it.
        """

        face = self._require_face(face_id)
        self._require_ordinary_trims(face, "a sampled trim")
        count = int(curve_samples)
        if count < 3:
            raise GeometryError("trim curve sampling needs at least three points")

        # Projection asks for the same loops on every call.  A committed
        # revision identifies the whole document state (the owner contract
        # also used by atlas and meshing staleness checks), so reuse loops
        # computed at this revision for the same Face object.  Nothing is
        # cached inside a transaction; callers receive copies.
        key = (int(face_id), count)
        committed = self._transaction_journal is None
        if committed:
            cached = self._trim_loops_cache.get(key)
            if cached is not None and cached[0] == self._revision and cached[1] is face:
                return tuple(loop.copy() for loop in cached[2])
        # The guard of ``_material_domain``: an edit that began meanwhile clears the token, also when it was rolled back.
        store, building, token = self._noted_edits(), ("building", "trim", int(face_id)), object()
        revision = self._revision
        if committed:
            store[building] = token
            committed = self._transaction_journal is None
        try:
            loops = self._compute_face_trim_loops_uv(face_id, face, count)
            evaluable = face.parameterization if face.parameterization is not None else face.surface
            # Past the patch they are decided in the context of each call, and kept by the model of the cover.
            if (committed and not (type(evaluable) in (Cylinder, Cone) and self._past_patch(face_id) is not None)
                    and store.get(building) is token and self._revision == revision):
                self._trim_loops_cache[key] = (
                    revision, face, tuple(loop.copy() for loop in loops)
                )
        finally:
            if store.get(building) is token:
                store.pop(building, None)
        return loops

    def _compute_face_trim_loops_uv(
        self, face_id: int, face: Face, count: int
    ) -> Tuple[np.ndarray, ...]:
        from .nurbs import NurbsSurface
        if isinstance(face.surface, NurbsSurface) and face.parameterization is None:
            # the chart is a NURBS face's uv: chart samples of its trims (pcurves, section curves); the
            # world-inversion route below has no NURBS local_uv (it raised AttributeError, B1-P4c). An
            # explicit parameterization defines the face's uv instead: the route below inverts it.
            return tuple(self._nurbs_chart_loop_points(loop, count) for loop in (face.loop,) + tuple(face.holes))
        if (
            isinstance(face.surface, CoonsSurface)
            and not face.surface.has_boundaries
            and len(face.corners) == 4
            and face.parameterization is None
            and not face.holes
        ):
            sample_counts = tuple(
                2
                if isinstance(self.edges[item.edge].curve, Straight)
                else count
                for item in face.loop
            )
            return (
                self._topology_coons_outer_loop_uv(face_id, sample_counts),
            )

        evaluable = face.parameterization if face.parameterization is not None else face.surface
        if type(evaluable) in (Cylinder, Cone):
            with self._undisturbed():
                past = self._past_patch(face_id)
                if past is not None:
                    return tuple(past[1].to_stored(loop) if len(loop) else loop
                                 for loop in past[0].face_trim_loops_uv(face_id, curve_samples=count))

        def polygon(loop: Sequence[OrientedEdge]) -> np.ndarray | List[np.ndarray]:
            points: List[np.ndarray] = []
            for item in loop:
                edge = self.edges[item.edge]
                samples = self.sample_edge(
                    item.edge,
                    np.linspace(
                        0.0,
                        1.0,
                        2 if isinstance(edge.curve, Straight) else count,
                    ),
                )
                if not item.forward:
                    samples = samples[::-1]
                points.extend(samples[:-1])
            if not points:
                return np.asarray([], dtype=float)
            if isinstance(evaluable, Plane):
                placed.extend(points)
                return self._plane_trim_uv(evaluable, points)
            return self._face_local_uv_rows(face_id, points)

        placed: List[np.ndarray] = []
        made = tuple(polygon(loop) for loop in (face.loop,) + tuple(face.holes))
        if placed and _leaves_unit_square(made) and not _goes_past_square(evaluable, np.asarray(placed), self.tolerance.length):
            return tuple(np.clip(loop, 0.0, 1.0) for loop in made)      # past it by rounding only
        return made

    @staticmethod
    def _point_in_polygon(
        point: np.ndarray, polygon: np.ndarray, *, include_boundary: bool = True
    ) -> bool:
        if len(polygon) < 3:
            return False
        x, y = float(point[0]), float(point[1])
        inside = False
        previous = polygon[-1]
        for current in polygon:
            x1, y1 = float(previous[0]), float(previous[1])
            x2, y2 = float(current[0]), float(current[1])
            segment = np.asarray((x2 - x1, y2 - y1))
            offset = np.asarray((x - x1, y - y1))
            cross = abs(float(segment[0] * offset[1] - segment[1] * offset[0]))
            if cross <= 1.0e-10 and min(x1, x2)-1e-10 <= x <= max(x1, x2)+1e-10 and min(y1, y2)-1e-10 <= y <= max(y1, y2)+1e-10:
                return include_boundary
            if (y1 > y) != (y2 > y):
                crossing = x1 + (y-y1)*(x2-x1)/(y2-y1)
                if x < crossing:
                    inside = not inside
            previous = current
        return inside

    def _closest_face_boundary_point(
        self, face_id: int, point: Sequence[float]
    ) -> np.ndarray:
        target = np.asarray(point, dtype=float)
        face = self._require_face(face_id)
        # Same winner as visiting the edges in loop order and keeping the first
        # strictly nearest.  An arc is searched only if the distance from the
        # point to its full circle (a lower bound of every distance the arc
        # search can return, less a margin far above rounding) does not exceed
        # the best distance found so far, an elliptical arc (searched exactly,
        # the slowest) only if the distance to its box does not; the other edges
        # go first.  A distance that is not a number has no order: then every edge
        # is visited in loop order.  The search of an arc with a bound never gives
        # one (its numbers are below 1e100), so none is missed on an arc left out.
        items = [item for loop in (face.loop,) + face.holes for item in loop]
        best = None                                   # (distance, order, point)
        deferred = []
        for order, item in enumerate(items):
            edge = self._require_edge(item.edge)
            if isinstance(target, np.ndarray) and target.shape == (3,):
                bound = None
                if isinstance(edge.curve, Arc):
                    bound = self._arc_circle_distance_bound(edge, target)
                elif type(edge.curve) is EllipticArc:
                    bound = _ellipse_distance_bound(edge.curve, target)
                if bound is not None:
                    deferred.append((bound, order, item))
                    continue
            candidate, _parameter, distance = self.closest_edge_point(item.edge, target)
            if distance != distance:
                return self._first_nearest_boundary_point(items, target)
            if best is None or (distance, order) < best[:2]:
                best = (distance, order, candidate)
        for bound, order, item in sorted(deferred, key=lambda entry: (entry[0], entry[1])):
            if best is not None and bound > best[0]:
                break                                 # sorted: no later arc can win either
            candidate, _parameter, distance = self.closest_edge_point(item.edge, target)
            if distance != distance:
                return self._first_nearest_boundary_point(items, target)
            if best is None or (distance, order) < best[:2]:
                best = (distance, order, candidate)
        if best is None:
            raise GeometryError(f"face {face_id} has no boundary")
        return best[2]

    def _first_nearest_boundary_point(self, items: Sequence[OrientedEdge], target: np.ndarray) -> np.ndarray:
        """The point of the first strictly nearest edge, every edge searched in the given order."""

        best = None
        for item in items:
            candidate, _parameter, distance = self.closest_edge_point(item.edge, target)
            if best is None or distance < best[0]:
                best = (distance, candidate)
        return best[1]

    def _arc_circle_distance_bound(self, edge: Edge, target: np.ndarray) -> float | None:
        """A rigorous lower bound of the distance from ``target`` to the arc, or ``None``.

        The distance to the full circle of the arc's orthonormal frame (or to the
        nearer endpoint when the query's angle is clearly outside the sweep),
        reduced by a margin of 1e-6 of the geometry's scale (rounding is ~1e-16)."""

        frame = self._arc_frame(edge)
        e1, e2 = frame.e1, frame.e2
        if not _arc_arithmetic_is_silent(frame, target):
            return None
        if not (abs(float(e1 @ e1) - 1.0) < 1e-12 and abs(float(e2 @ e2) - 1.0) < 1e-12
                and abs(float(e1 @ e2)) < 1e-12 and np.isfinite(frame.radius) and frame.radius > 0.0):
            return None
        offset = target - frame.center
        x, y = float(offset @ e1), float(offset @ e2)
        out_of_plane_squared = max(float(offset @ offset) - x * x - y * y, 0.0)
        scale = float(np.linalg.norm(offset)) + float(frame.radius) + 1.0 + float(np.linalg.norm(frame.center))
        bound =float(np.sqrt(out_of_plane_squared + (np.hypot(x, y) - float(frame.radius)) ** 2))
        if not np.isfinite(bound):
            return None
        # Along the circle the squared distance is h^2 + rho^2 + R^2 - 2 rho R cos(theta - phi):
        # it grows with the angular distance from the query's angle phi.  When phi lies
        # clearly outside the swept range [min(0, sweep), max(0, sweep)] (by more than
        # 1e-6 rad, far above the rounding of phi while rho >= 1e-6 x scale), the nearest
        # arc point is an endpoint, so the nearer endpoint is a lower bound as well.
        radial = float(np.hypot(x, y))
        sweep = float(frame.sweep)
        margin = 1e-6
        full = 2.0 * float(np.pi)
        if radial >= 1e-6 * scale and abs(sweep) + 2.0 * margin < full:
            phi = float(np.arctan2(y, x))
            low, high = min(0.0, sweep) - margin, max(0.0, sweep) + margin
            if not any(low <= phi + turn * full <= high for turn in (-2, -1, 0, 1, 2)):
                end = float(frame.radius) * (np.cos(sweep) * e1 + np.sin(sweep) * e2)
                start = float(frame.radius) * e1
                nearest = min(float(np.linalg.norm(offset - start)), float(np.linalg.norm(offset - end)))
                if np.isfinite(nearest):
                    bound = max(bound, nearest)
        # out_of_plane_squared is a difference of squares: allow its cancellation error too.
        return max(bound - 1e-6 * scale, 0.0)

    def _exact_face_normal(self, face_id: int, u: float, v: float) -> np.ndarray | None:
        """The normal of ``face_derivatives_many``, or ``None`` where that is not exact, refused, degenerate or noise.

        A parameter not next to an end is moved 1e-10 up: at a joint of two edges of a folded face, that is the side
        the forward step of ``face_normal`` takes.
        """

        for name in ("face_point", "_topology_face_point"):
            # An own evaluator of the model decides the shape of its faces.
            if getattr(getattr(self, name), "__func__", None) is not getattr(GeometryModel, name):
                return None
        face = self._require_face(face_id)
        evaluable = face.parameterization if face.parameterization is not None else face.surface
        if evaluable is not None and type(evaluable) not in _EXACT_DERIVATIVE_SURFACES:
            return None
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            return None
        side = tuple(t + 1.0e-10 if 1.0e-8 < t <= 1.0 - 1.0e-8 else t for t in (u, v))
        try:
            du, dv = (item[0] for item in self.face_derivatives_many(face_id, (side,)))
            if evaluable is None or type(evaluable) is CoonsSurface:
                # A patch derivative sums differences of points. Where a side starts or ends with zero speed, or is
                # collapsed, that sum can be nothing but the rounding of the coordinates.
                size = float(np.max(np.abs(self.face_point(face_id, u, v)))) + float(np.linalg.norm(du) + np.linalg.norm(dv))
                if min(float(np.linalg.norm(du)), float(np.linalg.norm(dv))) <= 1024.0 * np.finfo(float).eps * size:
                    return None
        except GeometryError:
            return None
        normal = np.cross(du, dv)
        length = float(np.linalg.norm(normal))
        return normal / length if 0.0 < length < np.inf else None

    def face_normal(self, face_id: int, u: float, v: float) -> np.ndarray:
        """Deterministic unit normal, including topology-backed Coons faces."""

        self._require_ordinary_trims(self._require_face(face_id), "a normal")
        step = 1.0e-6
        # Just before the upper end the forward step shrinks to rounding noise. The exact derivatives are taken there,
        # or the full backward step of the end itself where the face has none. The backward step is only second
        # choice: at a corner where a side runs tangentially into an arc its chord error turns the normal over.
        last = 1.0 - 1.0e-8
        u0, v0 = float(u), float(v)
        if last < u0 < 1.0 or last < v0 < 1.0:
            exact = self._exact_face_normal(face_id, u0, v0)
            if exact is not None:
                return exact
        point = self.face_point(face_id, u0, v0)
        # A plane, a cylinder and a cone go on past 0..1, and a face with them: the step is an ordinary one there. Any
        # other surface stays at its end.
        goes_on = False
        if not (0.0 <= u0 <= 1.0 and 0.0 <= v0 <= 1.0):
            face = self._faces[face_id]
            goes_on = type(face.parameterization if face.parameterization is not None else face.surface) in (Plane, Cylinder, Cone)
        du = self.face_point(face_id, u0 + step if goes_on and u0 > 1.0 else min(1.0, u0 + step), v0) - point
        dv = self.face_point(face_id, u0, v0 + step if goes_on and v0 > 1.0 else min(1.0, v0 + step)) - point
        if last < u0 < 1.0 or float(np.linalg.norm(du)) <= 0.0:
            du = point - self.face_point(face_id, u0 - step if goes_on and u0 < 0.0 else max(0.0, u0 - step), v0)
        if last < v0 < 1.0 or float(np.linalg.norm(dv)) <= 0.0:
            dv = point - self.face_point(face_id, u0, v0 - step if goes_on and v0 < 0.0 else max(0.0, v0 - step))
        normal = np.cross(du, dv)
        length = float(np.linalg.norm(normal))
        if length <= 0.0:
            raise GeometryError(f"face {face_id} has a degenerate normal")
        return normal / length

    def closest_face(
        self, point: Sequence[float], face_ids: Iterable[int] | None = None
    ) -> Tuple[int, np.ndarray, Tuple[float, float], float]:
        """Find the closest face with deterministic ID tie-breaking."""

        target = np.asarray(point, dtype=float)
        if target.shape != (3,) or not np.all(np.isfinite(target)):
            raise GeometryError("point must be a finite 3-vector")
        active = self._transaction_journal
        if face_ids is None and not (
            active is not None and active.changed
        ):
            made_by_key: Dict[
                EntityKey, Tuple[np.ndarray, Tuple[float, float], float]
            ] = {}

            def exact_distance(key: EntityKey) -> float:
                result = self.project_to_face(key[1], target)
                made_by_key[key] = result
                return result[2]

            nearest = self._spatial().nearest(
                target, exact_distance, kinds=("face",)
            )
            if nearest.key is None:
                raise GeometryError("closest_face needs at least one face")
            projected, uv, distance = made_by_key[nearest.key]
            return nearest.key[1], projected, uv, distance
        candidates = sorted(self.faces if face_ids is None else set(face_ids))
        if not candidates:
            raise GeometryError("closest_face needs at least one face")
        ranked = []
        for face_id in candidates:
            projected, uv, distance = self.project_to_face(face_id, target)
            ranked.append((distance, face_id, projected, uv))
        distance, face_id, projected, uv = min(ranked, key=lambda item: (item[0], item[1]))
        return face_id, projected, uv, distance

    def _chain_point(self, chain: Sequence[OrientedEdge], fraction: float) -> np.ndarray:
        return self._chain_point_and_derivative(chain, fraction)[0]

    def _edge_parameter_derivative(self, edge_id: int, parameter: float) -> np.ndarray:
        """Derivative with respect to the edge's normalized parameter."""

        return self._edge_parameter_derivative_object(
            self._require_edge(edge_id), parameter
        )

    def _edge_parameter_derivative_object(
        self, edge: Edge, parameter: float
    ) -> np.ndarray:
        if isinstance(edge.curve, EXACT_CURVES):
            return np.asarray(edge.curve.derivative(float(parameter)), dtype=float)
        if isinstance(edge.curve, Arc):
            frame = self._arc_frame(edge)
            angle = float(parameter) * frame.sweep
            return frame.radius * frame.sweep * (
                -np.sin(angle) * frame.e1 + np.cos(angle) * frame.e2
            )
        if isinstance(edge.curve, Spline):
            points = self._spline_points(edge)
            controls = (len(points) - 1) * (points[1:] - points[:-1])
            if len(controls) == 1:
                return controls[0]
            return sample_spline(controls, np.asarray((parameter,)))[0]
        return (
            self.vertices[edge.end].position
            - self.vertices[edge.start].position
        )

    def _chain_point_and_derivative(
        self, chain: Sequence[OrientedEdge], fraction: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        return self._chain_eval(self._chain_data(chain), fraction)

    def _chain_data(self, chain: Sequence[OrientedEdge]) -> Tuple[Any, ...]:
        """Length arrays and resolved edges of a boundary chain."""

        if not chain:
            raise GeometryError("cannot evaluate an empty boundary chain")
        # The arrays depend only on the exact edge lengths; reuse them.
        key = tuple(self.edge_length(item.edge) for item in chain)
        arrays = self._chain_arrays.get(key)
        if arrays is None:
            lengths = np.asarray(list(key))
            cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
            arrays = (lengths, float(lengths.sum()), cumulative)
            if len(self._chain_arrays) >= 4096:
                self._chain_arrays.clear()
            self._chain_arrays[key] = arrays
        lengths, total, cumulative = arrays
        if total <= 0.0:
            raise GeometryError("cannot evaluate a zero-length boundary chain")
        edges = tuple(self._require_edge(item.edge) for item in chain)
        return tuple(chain), lengths, total, cumulative, edges

    def _chain_eval(
        self, data: Tuple[Any, ...], fraction: float, *, _point_only: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        chain, lengths, total, cumulative, edges = data
        index, local = _chain_local_parameter(lengths, total, cumulative, len(chain), fraction)
        item = chain[index]
        parameter = local if item.forward else 1.0 - local
        edge = edges[index]
        # Closest-point inversion requests many point samples. Those retain
        # exactly the same point arithmetic without computing unused analytic
        # derivatives (the inverse computes its own finite differences).
        try:
            point = self._sample_edge_object(edge, np.asarray([parameter]))[0]
            derivative = np.zeros(3) if _point_only else self._edge_parameter_derivative_object(edge, parameter)
        except GeometryError:
            # The unchanged evaluation runs first, so every call that worked before is
            # bit-identical. Only a refusal at an excursion past [0, 1] within the proven
            # rounding bound of the arithmetic above is retried at the nearest end; anything
            # else re-raises the original error.
            snapped = _snap_chain_local_rounding(
                parameter, _chain_local_rounding_bound(len(chain), total, float(lengths[index])))
            if snapped is None:
                raise
            parameter = snapped
            point = self._sample_edge_object(edge, np.asarray([parameter]))[0]
            derivative = np.zeros(3) if _point_only else self._edge_parameter_derivative_object(edge, parameter)
        derivative *= total / lengths[index]
        if not item.forward:
            derivative *= -1.0
        return point, derivative

    # ------------------------------------------------------------------
    # loop ordering and corner detection
    # ------------------------------------------------------------------
    def _order_loop(self, edge_ids: Sequence[int]) -> Tuple[OrientedEdge, ...]:
        remaining = list(dict.fromkeys(int(e) for e in edge_ids))
        if len(remaining) < 3:
            raise GeometryError(
                "a face needs at least three edges forming a closed loop"
            )
        for edge_id in remaining:
            self._require_edge(edge_id)

        first = remaining.pop(0)
        loop = [OrientedEdge(first, True)]
        start_vertex = self.edges[first].start
        current = self.edges[first].end

        while remaining:
            for index, edge_id in enumerate(remaining):
                edge = self.edges[edge_id]
                if edge.start == current:
                    loop.append(OrientedEdge(edge_id, True))
                    current = edge.end
                elif edge.end == current:
                    loop.append(OrientedEdge(edge_id, False))
                    current = edge.start
                else:
                    continue
                remaining.pop(index)
                break
            else:
                raise GeometryError(
                    "edges do not form a single closed loop: "
                    f"no edge continues from vertex {current}"
                )

        if current != start_vertex:
            raise GeometryError(
                "edges do not form a closed loop: the chain ends at vertex "
                f"{current} but starts at vertex {start_vertex}"
            )
        return tuple(loop)

    def _detect_corners(
        self, loop: Tuple[OrientedEdge, ...]
    ) -> Tuple[int, int, int, int]:
        """Pick the four sharpest boundary turns as the mapped-face corners."""

        count = len(loop)
        if count < 4:
            raise GeometryError(
                f"a mapped face needs at least four edges, got {count}; "
                "split the boundary so it forms four sides"
            )
        if count == 4:
            return (0, 1, 2, 3)

        deviations = []
        for index in range(count):
            incoming = self.oriented_end_tangent(loop[index - 1])
            outgoing = self.oriented_start_tangent(loop[index])
            cosine = float(np.clip(incoming @ outgoing, -1.0, 1.0))
            deviations.append(float(np.arccos(cosine)))

        sharpest = sorted(
            sorted(range(count), key=lambda i: (-deviations[i], i))[:4]
        )
        return self._validate_corners(tuple(sharpest), count)

    @staticmethod
    def _validate_corners(
        corners: Tuple[int, ...], loop_length: int
    ) -> Tuple[int, int, int, int]:
        if len(corners) != 4:
            raise GeometryError("a mapped face needs exactly four corners")
        if len(set(corners)) != 4:
            raise GeometryError("face corners must be four distinct loop positions")
        if any(not 0 <= c < loop_length for c in corners):
            raise GeometryError("face corner index outside the boundary loop")
        if list(corners) != sorted(corners):
            raise GeometryError("face corners must be given in loop order")
        return tuple(corners)  # type: ignore[return-value]

    # ------------------------------------------------------------------
    # lookup
    # ------------------------------------------------------------------
    def _require_vertex(self, vertex_id: int) -> Vertex:
        vertex_id = validate_local_id(vertex_id, name="vertex ID")
        try:
            return self.vertices[vertex_id]
        except KeyError:
            raise GeometryError(f"no vertex {vertex_id}") from None

    def _require_edge(self, edge_id: int) -> Edge:
        edge_id = validate_local_id(edge_id, name="edge ID")
        try:
            return self.edges[edge_id]
        except KeyError:
            raise GeometryError(f"no edge {edge_id}") from None

    def _require_face(self, face_id: int) -> Face:
        face_id = validate_local_id(face_id, name="face ID")
        try:
            return self.faces[face_id]
        except KeyError:
            raise GeometryError(f"no face {face_id}") from None

    def _require_ordinary_trims(self, face: Face, what: str) -> None:
        """Refuse what is not available yet for a face trimmed by surface intersection curves."""
        if face.surface is None or type(face.surface) in (Plane, Cylinder, Cone):
            return
        from .nurbs_intersection_faces import require_not_curve_trimmed
        require_not_curve_trimmed(self, face, what)

    def entity_ref(self, kind: str, entity_id: int) -> EntityRef:
        """Build a reference after checking the entity exists."""

        if kind == "vertex":
            self._require_vertex(entity_id)
        elif kind == "edge":
            self._require_edge(entity_id)
        elif kind == "face":
            self._require_face(entity_id)
        else:
            raise GeometryError(f"unknown entity kind {kind!r}")
        return EntityRef(kind, entity_id)  # type: ignore[arg-type]

    def __repr__(self) -> str:  # pragma: no cover - display only
        return (
            f"GeometryModel(vertices={len(self.vertices)}, "
            f"edges={len(self.edges)}, faces={len(self.faces)})"
        )
