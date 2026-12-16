"""Plan transport: a closed codec for intersection plans and the owner's verified adoption of one.

Design A of the verified-adoption note (2026-11-11): a worker process *plans only*; the owner process
decodes the plan with this closed codec, checks it against its **own** model, operands and policy, and
then runs the ordinary, unchanged ``apply_intersections``. The owner's preparation, application and
preimage receipts are therefore minted by the existing owner path in the owner process. This module
adds **no receipt-writing and no registry-writing path**: it never sets a receipt attribute and never
touches ``preparation_epochs`` / existing-material / bounded registries.

Guarantee (and its limit). Adoption gives *fresh owner application of a trusted plan*. The checks bind
the plan to the owner's model id, revision, freshly computed source checksum, normalised operands and
policy, and recompute its content checksum. They do NOT re-derive the planner's arrangement: a
self-consistent wrong plan (a wrong arrangement with a correctly recomputed content checksum) is applied
and certified. Trust in the planner's execution rests on the caller's runtime checks (same source digest,
runtime lock, smoke digest). Out of scope: a malicious worker or a local attacker who can write the
worker's output or the package itself.

The wire is canonical JSON (UTF-8). Grammar: primitives, finite floats as IEEE-754 hex, NumPy float64 /
int64 / bool scalars, C-contiguous finite float64 arrays, tuples, lists, ``UUID``, ``ConnectionIntent``,
the policy's plain fields, and an exact-type record registry (declared init fields in source order).
No pickle, no import by name, no callable. Shared objects keep their sharing (ordinal references);
cycles, unknown types, unknown or missing fields, non-empty unknown caches, overlapping array memory and
any non-canonical packet refuse. Decoding reconstructs through the ordinary constructors and must
re-encode to the identical bytes.
"""
import hashlib
import json
import math
import struct
from dataclasses import fields
from fractions import Fraction
from uuid import UUID

import numpy as np

from .errors import GeometryError

__all__ = ("PlanAdoptionRefused", "encode_intersection_plan", "adopt_intersection_plan",
           "PLAN_CODEC_FORMAT", "PLAN_CODEC_VERSION")

PLAN_CODEC_FORMAT = "anygeometry.intersection-plan"
PLAN_CODEC_VERSION = 2
_R4_CODEC_VERSION = 3
_MAX_RATIONAL_DIGITS = 1234
_MAX_PACKET_BYTES = 64_000_000
_MAX_NODES = 5_000_000
# Bound on the plan's EXPANDED weight (every shared reference counted at its full size; one unit per node
# plus one per 8 payload bytes of a string or array): the owner's content hash, constructors and the apply
# walk the expansion, so a small packet of nested shared references to small or large payloads must not
# expand without bound. Measured real plans (sector60 / r7 / N2c-size surrogate) weigh far less (see the
# A0/A1 reports); a plan beyond the bound is refused and planned serially.
_MAX_EXPANDED = 2_000_000
_CONTAINERS = frozenset(('t', 'l', 'a', 'p', 'R'))
# Every atomic wire value has a bounded payload: integers (values and array shapes) are signed 64-bit;
# floats, NumPy scalars and UUIDs have a fixed size; strings and arrays carry their payload weight.
_INT_MIN, _INT_MAX = -(1 << 63), (1 << 63) - 1


def _children(node):
    return node[3] if node[0] == 'R' else node[2] if node[0] in ('t', 'l', 'p') else ()


def _weight(node, sizes):
    """Expanded weight of a well-formed wire node whose container ordinals are already in ``sizes``."""
    tag = node[0]
    if tag == 'r' or tag in _CONTAINERS:
        return sizes[node[1]]
    if tag == 's':
        return 1 + len(node[1]) // 8
    if tag == 'q':
        return 1 + (len(node[1]) + len(node[2])) // 8
    return 1


def _array_weight(shape, hex_text):
    """Payload units plus every nested row a list conversion (the content hash) builds, saturating early."""
    weight, rows = 1 + len(hex_text) // 16, 1
    for extent in shape[:-1]:
        rows *= extent
        weight += rows
        if weight > _MAX_EXPANDED:
            return weight
    return weight


class PlanAdoptionRefused(GeometryError):
    """A plan packet was refused; the caller runs the ordinary serial planner instead.

    ``reason`` is a stable short code (see ``REASONS``); the message adds detail. A refusal never
    changes the model, its receipts or any owner registry.
    """

    REASONS = ("argument", "journaled_model", "epoch_model", "registry_route", "packet",
               "codec", "record_type", "content", "route", "operands", "model", "revision",
               "source", "policy", "job", "encode")

    def __init__(self, reason, message):
        if reason not in self.REASONS:
            raise ValueError(f"unknown plan adoption refusal reason {reason!r}")
        super().__init__(f"plan adoption refused ({reason}): {message}")
        self.reason = reason


class _Refuse(Exception):
    def __init__(self, reason, message):
        super().__init__(message)
        self.reason = reason


# --------------------------------------------------------------------------------------------- registry

def _registry():
    """Exact record classes and their declared init field names, in source order (the wire table)."""
    from .batch_intersections import IntersectionPlan, TopologyCertifiedPlan, FacePointContact
    from .identity import EntityHandle
    from .member_arrangements import MemberAxisArrangement, MemberPointContact
    from .surfaces import Plane, Cylinder
    from .arrangement_geometry import LinePath
    from .material_arrangement import ArrangementPath, ArrangementPoint, ArrangementCell, MaterialArrangement
    from .exact_curves import EllipticArc, CylinderIntersectionCurve, _CylinderSupport
    from .branch_curves import BezierQuadricCurve
    from .quadric_algebra import QuadricSupport
    from .plane_ruled import PlaneRuledSupport
    return (IntersectionPlan, TopologyCertifiedPlan, FacePointContact, EntityHandle, MemberAxisArrangement,
            MemberPointContact, Plane, Cylinder, LinePath, ArrangementPath, ArrangementPoint, ArrangementCell,
            MaterialArrangement, EllipticArc, CylinderIntersectionCurve, _CylinderSupport, BezierQuadricCurve,
            QuadricSupport, PlaneRuledSupport)


_PLAN_FIELDS = ('model_id', 'revision', 'source_checksum', 'operands', 'policy', 'arrangements', 'axes',
                'contacts', 'content_checksum', 'face_contacts')
# Field order is copied from the owner declarations; a changed declaration disables the codec (refusal),
# it never silently re-maps a field.
_ROUTE_FIELDS = ('planning_mode', 'route_checksum', 'certificate_version', 'r_max',
                 'r_pairs', 'route_tolerance', 'seam_policy', 'seam_policy_version')
_RECORD_FIELDS = (
    ('IntersectionPlan', _PLAN_FIELDS),
    ('TopologyCertifiedPlan', _PLAN_FIELDS + _ROUTE_FIELDS),
    ('FacePointContact', ('face_ids', 'position', 'world_tolerance')),
    ('EntityHandle', ('model_id', 'kind', 'id')),
    ('MemberAxisArrangement', ('edge_id', 'member_ids', 'curve', 'split_parameters', 'world_tolerance')),
    ('MemberPointContact', ('face_id', 'position', 'member_parameters', 'edge_ids', 'world_tolerance')),
    ('Plane', ('origin', 'u_vector', 'v_vector')),
    ('Cylinder', ('origin', 'axis', 'radial_direction', 'radius', 'height', 'start_angle', 'sweep_angle')),
    ('LinePath', ('start', 'end')),
    ('ArrangementPath', ('curve', 'source_edge', 'owners', 'decomposition', 'member_ids')),
    ('ArrangementPoint', ('position', 'member_ids')),
    ('ArrangementCell', ('outer', 'holes')),
    ('MaterialArrangement', ('face_id', 'paths', 'cells', 'area', 'world_tolerance', 'native_area_tolerance',
                             'support', 'orientation', 'certified')),
    ('EllipticArc', ('center', 'u_vector', 'v_vector', 'start_angle', 'sweep_angle', 'reversal_of')),
    ('CylinderIntersectionCurve', ('first', 'second', 'start_angle', 'sweep_angle', 'branch', 'parameterization',
                                   'transform', 'reversal_of')),
    ('_CylinderSupport', ('origin', 'axis', 'radial_direction', 'radius', 'height', 'start_angle', 'sweep_angle')),
    ('BezierQuadricCurve', ('first', 'second', 'start', 'sweep', 'branch', 'parameterization', 'transform')),
    ('QuadricSupport', ('kind', 'origin', 'axis', 'radius', 'slope', 'matrix', 'linear', 'constant', 'u_vector',
                        'v_vector')),
    ('PlaneRuledSupport', ('base', 'directrix_vector', 'ruling', 't0', 'length')),
)
# Policy plain fields; ``cancellation_check`` (a process-local callable) never crosses.
_POLICY_FIELDS = ('intent', 'max_predicates', 'max_candidate_pairs', 'face_connections', 'member_connections',
                  'member_face_connections', 'planning_mode', 'seam_policy')
# Derived state that is not transmitted: (class name, attribute, kind). "recomputed" values are checked
# bit-equal to a fresh constructor product at encode; "memo" is a pure answer cache started empty.
_DERIVED = {'Plane': {'normal': 'recomputed'}, 'Cylinder': {'_circumferential': 'recomputed'}}
_R4_DERIVED = {'Cone': {'_circumferential': 'recomputed'}}
_INIT_FALSE = {'BezierQuadricCurve': {'_inversions': 'memo'}}


_SOURCE_PLAN_FIELDS = ('interior_contacts', 'cone_interior_contacts', 'existing_cap_edges',
                       'coincident_contacts', 'skew_contacts')
_CAP_EVENT_FIELDS = ('source', 'face_id', 'plane_face_id', 'endpoints', 'level', 'decision_tolerance',
                     'curve_error', 'curve_digest', 'curve', 'joined_from')
_CAP_ENDPOINT_FIELDS = ('kind', 'ray', 'native_parameter', 'source_parameter', 'angle', 'world',
                        'authored_vertex', 'membership', 'station_key')
_R4_RECORD_FIELDS = (
    ('_InteriorContactPlan', _PLAN_FIELDS + _SOURCE_PLAN_FIELDS),
    ('_SourceBoundRoutePlan', _PLAN_FIELDS + _ROUTE_FIELDS + _SOURCE_PLAN_FIELDS),
    ('CoincidentBoundaryContact', ('face_ids', 'kind', 'source_id', 'world_tolerance')),
    ('CapTraceEvent', _CAP_EVENT_FIELDS),
    ('AxisNormalSource', ('cylinder_digest', 'plane_digest', 'plane_equation', 'height', 'source_angles', 'plane')),
    ('CapEndpoint', _CAP_ENDPOINT_FIELDS),
    ('ExactRay', ('x', 'y')),
    ('Box', ('lo', 'hi')),
    ('MemberJunctionArrangement', ('face_id', 'paths', 'cells', 'area', 'world_tolerance', 'native_area_tolerance',
                                   'support', 'orientation', 'certified', 'nodes', 'ends', 'original_edges',
                                   'root_edge', 'root_node')),
    ('MemberRootContact', ('face_id', 'position', 'member_parameters', 'edge_ids', 'world_tolerance', 'event')),
    ('MemberRootEvent', ('edge_id', 'member_ids', 'curve', 'trim', 'root', 'state', 'tolerance', 'arc_vertices')),
    ('CurveSupportRoot', ('parameter', 'point', 'tangent')),
    ('CylinderTrim', ('face_id', 'support', 'origin', 'frame', 'sides', 'heights', 'radius', 'boundary_error',
                      'lower_cap_via', 'holes')),
    ('NurbsCurve', ('degree', 'knots', 'controls', 'weights', 'domain')),
    ('InteriorContact', ('event', 'stations', 'cylinder_boundary', 'plate_stations')),
    ('RulingStation', ('edge_id', 'parameter', 'world', 'start_world', 'end_world')),
    ('PartialPlateCapTrace', _CAP_EVENT_FIELDS + ('plate_sides',)),
    ('PlateCapEndpoint', _CAP_ENDPOINT_FIELDS + ('plate_station',)),
    ('PlateEdgeStation', ('edge', 'start', 'end', 'parameter')),
    ('PlateSide', ('edge', 'start', 'end', 'inward')),
    ('ConeInteriorContact', ('cone', 'cylinder', 'curve', 'tolerance')),
    ('Cone', ('origin', 'axis', 'radial_direction', 'radius_start', 'radius_end', 'height',
              'start_angle', 'sweep_angle')),
    ('RuledSupport', ('origin', 'axis', 'radial_direction', 'radius', 'slope')),
    ('QuadricIntersectionCurve', ('first', 'second', 'start_angle', 'sweep_angle', 'branch',
                                  'parameterization', 'transform')),
    ('SkewContact', ('faces', 'tolerance', 'curves', 'isolated', 'ports', 'existing')),
    ('Port', ('key', 'point', 'vertex_id', 'rulings')),
    ('RetainedCylinderBranch', ('branch', 'fold_orders', 'domain', 'affine')),
    ('Branch', ('start', 'end', 'tolerance')),
    ('Station', ('chart', 'root', 'branch', 'fold', 'polynomial')),
    ('Chart', ('quarter', 'base', 'axis', 'a', 'b', 'discriminant', 'gates')),
    ('Gate', ('linear', 'slope', 'squared')),
    ('IsolatedRoot', ('lower', 'upper')),
    ('AlgebraicCut', ('edge_id', 'carrier', 'station')),
    ('LineRange', ('a', 'b', 'domain')),
    ('RationalConicSpan', ('center', 'radial', 'tangent', 'domain')),
    ('TrimStation', ('polynomial', 'lower', 'upper')),
)


def _r4_registry():
    from ._r4_curve_face import CurveSupportRoot
    from .algebraic_trim_span import TrimStation
    from .analytic_roots import IsolatedRoot
    from .batch_intersections import _InteriorContactPlan, _SourceBoundRoutePlan
    from .cylinder_angular_lifts import ExactRay
    from .exact_predicates import Box
    from .line_ranges import LineRange
    from .member_arrangements import MemberRootContact, MemberRootEvent
    from .nurbs import NurbsCurve
    from .quadric_algebra import RuledSupport
    from .quadric_curves import QuadricIntersectionCurve
    from .r4_algebraic_ports import AlgebraicCut
    from .r4_coincident_cylinders import CoincidentBoundaryContact
    from .r4_cone_interior import ConeInteriorContact
    from .r4_generated_event import AxisNormalSource, CapEndpoint, CapTraceEvent, PlateSide
    from .r4_interior_batch import InteriorContact, RulingStation
    from .r4_member_decomposition import MemberJunctionArrangement
    from .r4_nonparallel_cylinders import Branch, Chart, Gate, Station
    from .r4_partial_plate_cap import PartialPlateCapTrace, PlateCapEndpoint, PlateEdgeStation
    from .r4_skew_incidence import Port, SkewContact
    from .r4_trim_membership import CylinderTrim
    from .rational_conic_span import RationalConicSpan
    from .retained_cylinder_branch import RetainedCylinderBranch
    from .surfaces import Cone
    return (_InteriorContactPlan, _SourceBoundRoutePlan, CoincidentBoundaryContact,
            CapTraceEvent, AxisNormalSource, CapEndpoint, ExactRay, Box,
            MemberJunctionArrangement, MemberRootContact, MemberRootEvent, CurveSupportRoot,
            CylinderTrim, NurbsCurve, InteriorContact, RulingStation,
            PartialPlateCapTrace, PlateCapEndpoint, PlateEdgeStation, PlateSide,
            ConeInteriorContact, Cone, RuledSupport, QuadricIntersectionCurve,
            SkewContact, Port, RetainedCylinderBranch, Branch, Station, Chart, Gate, IsolatedRoot,
            AlgebraicCut, LineRange, RationalConicSpan, TrimStation)


def _wire_fields(r4):
    if not r4:
        return _RECORD_FIELDS
    return tuple((name, names + ('event',) if name == 'ArrangementPath' else names)
                 for name, names in _RECORD_FIELDS) + _R4_RECORD_FIELDS


def _schema(*, r4=False):
    from .batch_intersections import IntersectionBatchPolicy
    classes = _registry() + (_r4_registry() if r4 else ())
    runtime = tuple((cls.__name__, tuple(f.name for f in fields(cls) if f.init)) for cls in classes)
    # The ordinary format checks the declaration of event but never encodes it.
    expected = _wire_fields(True)
    if not r4:
        expected = expected[:-len(_R4_RECORD_FIELDS)]
    if runtime != expected:
        raise _Refuse("codec", "an owner record declaration changed; the plan codec is disabled")
    for cls in classes:
        unknown = {f.name for f in fields(cls) if not f.init} - set(_INIT_FALSE.get(cls.__name__, {}))
        if unknown:
            raise _Refuse("codec", f"{cls.__name__} has undeclared derived fields {sorted(unknown)}")
    if tuple(f.name for f in fields(IntersectionBatchPolicy)) != (
            _POLICY_FIELDS[:3] + ('cancellation_check',) + _POLICY_FIELDS[3:]):
        raise _Refuse("codec", "the intersection policy declaration changed; the plan codec is disabled")
    derived = _DERIVED | _R4_DERIVED if r4 else _DERIVED
    profile = [_wire_fields(r4), _POLICY_FIELDS, sorted(derived), sorted(_INIT_FALSE),
               f"plan-codec-{_R4_CODEC_VERSION if r4 else PLAN_CODEC_VERSION}"]
    if r4:
        profile.append(_MAX_RATIONAL_DIGITS)
    digest = hashlib.sha256(_canonical(profile)).hexdigest()
    return {cls.__name__: cls for cls in classes}, digest


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


# ------------------------------------------------------------------------------------------------ equality

def _same(a, b):
    """Bit-exact structural equality used for the constructor-idempotency check."""
    t = type(a)
    if t is not type(b):
        return False
    if a is b and t is not float and t is not np.float64:
        return True
    if t is float:
        return struct.pack('!d', a) == struct.pack('!d', b)
    if t in (np.float64, np.int64, np.bool_):
        return a.tobytes() == b.tobytes()
    if t is np.ndarray:
        return (a.dtype == b.dtype and a.shape == b.shape and a.flags.c_contiguous == b.flags.c_contiguous
                and a.tobytes() == b.tobytes())
    if t in (tuple, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if t in (str, int, bool, type(None), UUID, Fraction):
        return a == b
    from .structural import ConnectionIntent
    if t is ConnectionIntent:
        return a is b
    if hasattr(t, '__dataclass_fields__'):
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a) if f.init)
    return False


# ------------------------------------------------------------------------------------------------- encode

def _is_value_tuple(v, cache):
    """A tuple of immutable scalars (nested tuples allowed): its identity carries no meaning.

    Owner constructors rebuild such tuples (e.g. ``BezierQuadricCurve.transform``), so a decoded plan
    cannot reproduce the producer's aliasing of them. They are always encoded inline, never by back-reference;
    mutable lists, arrays and records keep their sharing. ``cache`` (id -> bool, one per encode call; the
    plan keeps every classified object alive) makes the classification linear in DISTINCT objects, so a
    deeply shared tuple cannot make it exponential before the node limit applies.
    """
    key = id(v)
    if key not in cache:
        cache[key] = all(type(x) in (float, int, bool, str, type(None)) or
                         (type(x) is tuple and _is_value_tuple(x, cache)) for x in v)
    return cache[key]


def _encode_tree(plan, classes, *, r4=False):
    from .batch_intersections import IntersectionBatchPolicy
    from .structural import ConnectionIntent
    names = {cls: name for name, cls in classes.items()}
    record_fields = dict(_wire_fields(r4))
    memo, active, spans, sizes = {}, set(), [], {}
    value_cache = {}
    counter = [0]          # every container takes an ordinal; only shareable objects are memoised
    nodes = 0

    def float_hex(value):
        if not math.isfinite(value):
            raise _Refuse("encode", "non-finite float")
        return struct.pack('!d', value).hex()

    def encode(v):
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_NODES:
            raise _Refuse("encode", "plan node limit")
        node = _encode_node(v)
        if node[0] in _CONTAINERS:
            # Records are bounded before their constructor runs (below); the plan itself is a record.
            sizes[node[1]] = (_array_weight(node[2], node[3]) if node[0] == 'a' else
                              1 + sum(_weight(child, sizes) for child in _children(node)))
        return node

    def _encode_node(v):
        t = type(v)
        if v is None:
            return ['n']
        if t is bool:
            return ['b', v]
        if t is int:
            if not _INT_MIN <= v <= _INT_MAX:
                raise _Refuse("encode", "integer outside the signed 64-bit range")
            return ['i', v]
        if t is str:
            return ['s', v]
        if r4 and t is Fraction:
            if max(v.numerator.bit_length(), v.denominator.bit_length()) > 4 * _MAX_RATIONAL_DIGITS:
                raise _Refuse("encode", "exact rational exceeds the plan field limit")
            numerator, denominator = str(v.numerator), str(v.denominator)
            if max(len(numerator), len(denominator)) > _MAX_RATIONAL_DIGITS:
                raise _Refuse("encode", "exact rational exceeds the plan field limit")
            return ['q', numerator, denominator]
        if t is float:
            return ['f', float_hex(v)]
        if t is np.float64:
            if not np.isfinite(v):
                raise _Refuse("encode", "non-finite NumPy scalar")
            return ['f8', v.tobytes().hex()]
        if t is np.int64:
            return ['i8', v.tobytes().hex()]
        if t is np.bool_:
            return ['b1', v.tobytes().hex()]
        if t is UUID:
            return ['u', str(v)]
        if t is ConnectionIntent:
            return ['e', v.value]
        if t not in (tuple, list, np.ndarray, IntersectionBatchPolicy) and t not in names:
            raise _Refuse("encode", f"unsupported plan value type {t.__module__}.{t.__qualname__}")
        if id(v) in active:
            raise _Refuse("encode", "cyclic plan value")
        value_tuple = t is tuple and _is_value_tuple(v, value_cache)
        if not value_tuple and id(v) in memo:
            return ['r', memo[id(v)]]
        ordinal = counter[0]
        counter[0] += 1
        if not value_tuple:
            memo[id(v)] = ordinal
        active.add(id(v))
        try:
            if t in (tuple, list):
                return ['t' if t is tuple else 'l', ordinal, [encode(x) for x in v]]
            if t is np.ndarray:
                if v.dtype != np.dtype('<f8') or not v.flags.c_contiguous or not np.all(np.isfinite(v)):
                    raise _Refuse("encode", "array schema (finite C-contiguous float64 only)")
                if v.nbytes:
                    start = v.__array_interface__['data'][0]
                    spans.append((start, start + v.nbytes))
                return ['a', ordinal, list(v.shape), v.tobytes().hex(), bool(v.flags.writeable)]
            if t is IntersectionBatchPolicy:
                # Plain fields only: the process-local cancellation callable never crosses.
                return ['p', ordinal, [encode(getattr(v, name)) for name in _POLICY_FIELDS]]
            name = names[t]
            if not r4 and name == 'ArrangementPath' and v.event is not None:
                raise _Refuse("encode", "plan codec does not transport an arrangement path event")
            declared = record_fields[name]
            values = {key: getattr(v, key) for key in declared}
            args = [encode(values[key]) for key in declared]
            if 1 + sum(_weight(x, sizes) for x in args) > _MAX_EXPANDED:
                raise _Refuse("encode", "plan expanded size limit")
            _check_record_state(v, name, t, values)
            return ['R', ordinal, name, args]
        finally:
            active.discard(id(v))

    tree = encode(plan)
    spans.sort()
    for (_, end), (start, _) in zip(spans, spans[1:]):
        if start < end:
            raise _Refuse("encode", "distinct plan arrays share memory")
    return tree


def _check_record_state(value, name, cls, values):
    """The record is a pure constructor product: re-construction is bit-identical; derived state is known."""
    try:
        if name == "NurbsCurve":
            value._require_prepared_binding()
        fresh = cls(**values)
    except Exception as exc:
        raise _Refuse("encode", f"{name} does not re-construct: {type(exc).__name__}") from exc
    if not _same(value, fresh):
        raise _Refuse("encode", f"{name} constructor changes its fields")
    extra = set(getattr(value, '__dict__', ()))
    extra -= set(f.name for f in fields(cls))
    allowed = _DERIVED.get(name, _R4_DERIVED.get(name, {}))
    if extra - set(allowed):
        raise _Refuse("encode", f"{name} carries unknown state {sorted(extra - set(allowed))}")
    for key in extra:
        if not _same(getattr(value, key), getattr(fresh, key)):
            raise _Refuse("encode", f"{name}.{key} differs from its recomputation")
    for f in fields(cls):
        if not f.init:
            current = getattr(value, f.name)
            if _INIT_FALSE.get(name, {}).get(f.name) != 'memo' or type(current) is not dict:
                raise _Refuse("encode", f"{name}.{f.name} is not a known answer memo")


def _plan_route(plan):
    """The producer's resolved (planning mode, seam policy), bound in the envelope beside the record type."""
    from .batch_intersections import TopologyCertifiedPlan
    if isinstance(plan, TopologyCertifiedPlan):
        return [plan.planning_mode, plan.seam_policy]
    return ["exact", "baseline"]


def encode_intersection_plan(plan, *, job_id=None):
    """Encode an owner-made intersection plan as canonical bytes (closed codec, no pickle).

    ``job_id`` (a non-empty string) binds the packet to one worker job; ``adopt_intersection_plan``
    refuses a packet whose job id differs from the caller's. Plans issued by a registry route
    (existing-material, bounded, epoch native binding) cannot be transported and refuse.
    Raises ``PlanAdoptionRefused`` (reason ``encode`` or ``codec``).
    """
    return _encode_plan(plan, job_id=job_id, r4=False)


def _check_codec_context(r4):
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled

    angular, trim = angular_patch_enabled(), trim_membership_enabled()
    if r4 and not (angular and trim):
        raise _Refuse("route", "R4 plan transport requires both active angular contexts")
    if not r4 and (angular or trim):
        raise _Refuse("registry_route", "active R4 plans require the owner process under version 2")


def _r4_interior_replay(plan):
    ids = plan.existing_cap_edges
    return (bool(ids) and all(type(edge) is int and edge > 0 for edge in ids)
            and tuple(sorted(set(ids))) == ids
            and not any((plan.arrangements, plan.axes, plan.contacts, plan.face_contacts,
                         plan.interior_contacts, plan.cone_interior_contacts, plan.coincident_contacts,
                         plan.skew_contacts)))


def _validate_r4_skew_scope(plan):
    from .algebraic_trim_span import TrimStation
    from .line_ranges import LineRange
    from .r4_algebraic_ports import AlgebraicCut
    from .r4_interior_batch import RulingStation
    from .r4_nonparallel_cylinders import Station
    from .r4_skew_incidence import Port, SkewContact
    from .rational_conic_span import RationalConicSpan
    from .retained_cylinder_branch import RetainedCylinderBranch

    if any((plan.arrangements, plan.axes, plan.contacts, plan.face_contacts, plan.interior_contacts,
            plan.cone_interior_contacts, plan.coincident_contacts)):
        raise _Refuse("record_type", "R4 skew transport requires an isolated skew plan")
    for contact in plan.skew_contacts:
        if (type(contact) is not SkewContact or len(contact.faces) != 2
                or any(type(face) is not int or face < 1 for face in contact.faces)
                or contact.faces[0] >= contact.faces[1]
                or type(contact.tolerance) is not Fraction or contact.tolerance <= 0
                or not (contact.curves or contact.isolated)
                or any(type(curve) is not RetainedCylinderBranch for curve in contact.curves)
                or any(type(point) is not Station for point in contact.isolated)):
            raise _Refuse("record_type", "R4 skew transport requires typed branch and station proofs")
        if contact.existing:
            if (contact.ports or contact.isolated or len(contact.existing) != len(contact.curves)
                    or any(type(edge) is not int or edge < 1 for edge in contact.existing)
                    or len(set(contact.existing)) != len(contact.existing)):
                raise _Refuse("record_type", "R4 skew replay cannot carry new ports or incomplete branches")
        elif not contact.ports or any(type(port) is not Port for port in contact.ports):
            raise _Refuse("record_type", "R4 skew transport requires typed source ports")
        for port in contact.ports:
            for source in port.rulings:
                if type(source) is RulingStation:
                    continue
                if (type(source) is not AlgebraicCut or type(source.station) is not TrimStation
                        or type(source.carrier) not in (LineRange, RationalConicSpan)):
                    raise _Refuse("record_type", "R4 skew transport requires native rulings or algebraic cuts")


def _r4_saved_skew_replay(model, plan):
    from .r4_skew_incidence import SkewEdgeProvenance

    groups = {}
    for edge, record in model.interior_edges.items():
        if type(record.provenance) is SkewEdgeProvenance:
            groups.setdefault(record.face_ids, set()).add(edge)
    return bool(plan.skew_contacts) and all(
        contact.existing and set(contact.existing) == groups.get(contact.faces)
        for contact in plan.skew_contacts
    )


def _r4_interior_contact(contact):
    from .r4_generated_event import CapEndpoint, CapTraceEvent, PlateSide
    from .r4_interior_batch import InteriorContact, RulingStation
    from .r4_partial_plate_cap import PartialPlateCapTrace, PlateCapEndpoint, PlateEdgeStation

    if (type(contact) is not InteriorContact or type(contact.cylinder_boundary) is not bool
            or len(contact.stations) != 2
            or any(station is not None and type(station) is not RulingStation for station in contact.stations)):
        return False
    event = contact.event
    if type(event) is CapTraceEvent:
        return not contact.plate_stations and contact.cylinder_boundary == all(
            station is not None for station in contact.stations)
    if (type(event) is not PartialPlateCapTrace or contact.cylinder_boundary
            or len(contact.plate_stations) != 2 or len(event.endpoints) != 2
            or not any(contact.plate_stations)
            or not all(type(side) is PlateSide for side in event.plate_sides)):
        return False
    return all(
        (type(endpoint) is PlateCapEndpoint and type(endpoint.plate_station) is PlateEdgeStation
         and type(plate) is RulingStation and ruling is None)
        or (type(endpoint) is CapEndpoint and endpoint.kind == "authored_ruling"
            and plate is None and type(ruling) is RulingStation)
        for endpoint, ruling, plate in zip(event.endpoints, contact.stations, contact.plate_stations, strict=True)
    )


def _validate_r4_scope(plan):
    from .arrangement_geometry import LinePath
    from .member_arrangements import MemberRootContact
    from .nurbs import NurbsCurve
    from .quadric_curves import QuadricIntersectionCurve
    from .r4_coincident_cylinders import CoincidentBoundaryContact
    from .r4_cone_interior import ConeInteriorContact
    from .r4_generated_event import CapTraceEvent
    from .r4_member_decomposition import MemberJunctionArrangement
    from .r4_trim_membership import CylinderTrim
    from .surfaces import Cone

    if plan.existing_cap_edges:
        if not _r4_interior_replay(plan):
            raise _Refuse("record_type", "R4 interior replay cannot carry additional geometry edits")
        return
    if plan.skew_contacts:
        _validate_r4_skew_scope(plan)
        return

    events = tuple(path.event for arrangement in plan.arrangements for path in arrangement.paths
                   if path.event is not None)
    junctions = tuple(arrangement for arrangement in plan.arrangements
                      if type(arrangement) is MemberJunctionArrangement)
    roots = tuple(contact for contact in plan.contacts if type(contact) is MemberRootContact)
    if (not (events or plan.coincident_contacts or junctions or plan.interior_contacts or plan.cone_interior_contacts)
            or any(type(event) is not CapTraceEvent for event in events)
            or any(type(record) is not CoincidentBoundaryContact for record in plan.coincident_contacts)):
        raise _Refuse("record_type", "R4 plan transport requires a supported source proof")
    if any(not _r4_interior_contact(contact) for contact in plan.interior_contacts):
        raise _Refuse("record_type", "R4 plan transport requires typed and complete interior cap stations")
    if any(type(contact) is not ConeInteriorContact or type(contact.curve) is not QuadricIntersectionCurve
           or type(contact.tolerance) is not Fraction or contact.tolerance <= 0
           for contact in plan.cone_interior_contacts):
        raise _Refuse("record_type", "R4 cone transport requires typed interior graph contacts")
    cone_contacts = {contact.cone: contact for contact in plan.cone_interior_contacts}
    cone_arrangements = {arrangement.face_id: arrangement for arrangement in plan.arrangements
                         if type(arrangement.support) is Cone}
    arranged_faces = {arrangement.face_id for arrangement in plan.arrangements}
    if (len(cone_contacts) != len(plan.cone_interior_contacts) or cone_contacts.keys() != cone_arrangements.keys()
            or any(type(path.curve) is QuadricIntersectionCurve and arrangement.face_id not in cone_contacts
                   for arrangement in plan.arrangements for path in arrangement.paths)
            or any(contact.cylinder in arranged_faces or len(cone_arrangements[cone].cells) != 2
                   or not any(type(path.curve) is QuadricIntersectionCurve
                              and set(path.owners) == {cone, contact.cylinder}
                              for path in cone_arrangements[cone].paths)
                   for cone, contact in cone_contacts.items())):
        raise _Refuse("record_type", "R4 cone transport requires paired cone cells and an intact cylinder owner")
    if (tuple((record.face_id, record.event.edge_id) for record in roots)
            != tuple((arrangement.face_id, arrangement.root_edge) for arrangement in junctions)
            or any(type(root.event.curve) is not LinePath or type(root.event.trim) is not CylinderTrim
                   for root in roots)):
        raise _Refuse("record_type", "R4 member plan transport requires paired straight-member source proofs")
    if any(type(path.curve) is NurbsCurve and type(arrangement) is not MemberJunctionArrangement
           for arrangement in plan.arrangements for path in arrangement.paths):
        raise _Refuse("record_type", "R4 plan transport admits NURBS caps only for certified member junctions")


def _encode_r4_intersection_plan(plan, *, job_id):
    """Encode the private opt-in R4 whole-plan format for a trusted planner."""
    return _encode_plan(plan, job_id=job_id, r4=True)


def _encode_plan(plan, *, job_id, r4):
    from .batch_intersections import (IntersectionPlan, TopologyCertifiedPlan, _InteriorContactPlan,
                                      _SourceBoundRoutePlan, _plan_content)
    try:
        plan_types = (IntersectionPlan, TopologyCertifiedPlan)
        if r4:
            plan_types += (_InteriorContactPlan, _SourceBoundRoutePlan)
        if type(plan) not in plan_types:
            raise _Refuse("encode", "not an IntersectionPlan or TopologyCertifiedPlan")
        _check_codec_context(r4)
        if job_id is not None and (type(job_id) is not str or not job_id):
            raise _Refuse("argument", "job_id must be a non-empty string")
        from .existing_material_preparation import is_existing_plan
        from .bounded_nurbs import is_bounded_plan
        from .preparation_epochs import _plan_bindings
        if is_existing_plan(plan) or is_bounded_plan(plan) or id(plan) in _plan_bindings:
            raise _Refuse("encode", "registry-issued plans cannot be transported")
        if r4:
            _validate_r4_scope(plan)
        classes, schema = _schema(r4=True) if r4 else _schema()
        # Check size and cycle limits before computing any plan content hash.
        tree = _encode_tree(plan, classes, r4=True) if r4 else _encode_tree(plan, classes)
        if plan.content_checksum != _plan_content(plan):
            raise _Refuse("encode", "plan content checksum does not recompute")
        body = _canonical(tree)
        return _canonical({"format": PLAN_CODEC_FORMAT, "version": _R4_CODEC_VERSION if r4 else PLAN_CODEC_VERSION,
                           "schema": schema,
                           "job_id": job_id, "route": _plan_route(plan),
                           "plan_sha256": hashlib.sha256(body).hexdigest(), "plan": tree})
    except _Refuse as exc:
        raise PlanAdoptionRefused(exc.reason, str(exc)) from None
    except PlanAdoptionRefused:
        raise
    except (GeometryError, TypeError, ValueError, AttributeError, KeyError, OverflowError, RecursionError) as exc:
        raise PlanAdoptionRefused("encode", f"{type(exc).__name__}: {exc}") from None


# ------------------------------------------------------------------------------------------------- decode

def _hex_bytes(text, size=None):
    if type(text) is not str:
        raise _Refuse("packet", "byte field is not a string")
    raw = bytes.fromhex(text)
    if raw.hex() != text or (size is not None and len(raw) != size):
        raise _Refuse("packet", "non-canonical byte field")
    return raw


def _decode_tree(tree, classes, *, r4=False):
    from .batch_intersections import IntersectionBatchPolicy
    from .structural import ConnectionIntent
    record_fields = dict(_wire_fields(r4))
    memo, sizes = [], []
    nodes = 0

    def bound(children):
        # Expanded size of a container from its already decoded children; checked BEFORE any constructor.
        size = 1 + sum(_weight(c, sizes) for c in children)
        if size > _MAX_EXPANDED:
            raise _Refuse("packet", "plan expanded size limit")
        return size

    def decode(p):
        nonlocal nodes
        nodes += 1
        if nodes > _MAX_NODES:
            raise _Refuse("packet", "plan node limit")
        if type(p) is not list or not p or type(p[0]) is not str:
            raise _Refuse("packet", "malformed value")
        tag, n = p[0], len(p)
        if tag == 'n' and n == 1:
            return None
        if tag == 'b' and n == 2 and type(p[1]) is bool:
            return p[1]
        if tag == 'i' and n == 2 and type(p[1]) is int:
            if not _INT_MIN <= p[1] <= _INT_MAX:
                raise _Refuse("packet", "integer outside the signed 64-bit range")
            return p[1]
        if tag == 's' and n == 2 and type(p[1]) is str:
            return p[1]
        if r4 and tag == 'q' and n == 3:
            numerator, denominator = p[1:]
            if any(type(part) is not str or len(part) > _MAX_RATIONAL_DIGITS for part in (numerator, denominator)):
                raise _Refuse("packet", "exact rational exceeds the plan field limit")
            value = Fraction(int(numerator), int(denominator))
            if (str(value.numerator), str(value.denominator)) != (numerator, denominator):
                raise _Refuse("packet", "noncanonical exact rational")
            return value
        if tag == 'f' and n == 2:
            value = struct.unpack('!d', _hex_bytes(p[1], 8))[0]
            if not math.isfinite(value):
                raise _Refuse("packet", "non-finite float")
            return value
        if tag in ('f8', 'i8', 'b1') and n == 2:
            dtype = {'f8': np.float64, 'i8': np.int64, 'b1': np.bool_}[tag]
            value = np.frombuffer(_hex_bytes(p[1], np.dtype(dtype).itemsize), dtype=dtype)[0]
            if type(value) is not dtype or (tag == 'f8' and not np.isfinite(value)):
                raise _Refuse("packet", "scalar schema")
            if tag == 'b1' and p[1] not in ('00', '01'):
                raise _Refuse("packet", "non-canonical NumPy bool")
            return value
        if tag == 'u' and n == 2 and type(p[1]) is str:
            value = UUID(p[1])
            if str(value) != p[1]:
                raise _Refuse("packet", "non-canonical UUID")
            return value
        if tag == 'e' and n == 2 and type(p[1]) is str:
            return ConnectionIntent(p[1])
        if tag == 'r' and n == 2 and type(p[1]) is int:
            if not 0 <= p[1] < len(memo) or memo[p[1]] is None:
                raise _Refuse("packet", "invalid reference")
            return memo[p[1]]
        if n < 3 or type(p[1]) is not int or p[1] != len(memo):
            raise _Refuse("packet", "object ordinal")
        ordinal = len(memo)
        memo.append(None)
        sizes.append(None)
        if tag in ('t', 'l') and n == 3 and type(p[2]) is list:
            items = [decode(x) for x in p[2]]
            sizes[ordinal] = bound(p[2])
            value = tuple(items) if tag == 't' else items
        elif tag == 'a' and n == 5 and type(p[2]) is list and type(p[4]) is bool:
            if len(p[2]) > 32 or any(type(k) is not int or not 0 <= k <= _INT_MAX for k in p[2]):
                raise _Refuse("packet", "array shape")
            sizes[ordinal] = _array_weight(p[2], p[3])
            if sizes[ordinal] > _MAX_EXPANDED:
                raise _Refuse("packet", "plan expanded size limit (array shape)")
            value = np.frombuffer(_hex_bytes(p[3]), dtype='<f8').copy().reshape(p[2])
            if not np.all(np.isfinite(value)):
                raise _Refuse("packet", "non-finite array")
            value.flags.writeable = p[4]
        elif tag == 'p' and n == 3 and type(p[2]) is list and len(p[2]) == len(_POLICY_FIELDS):
            items = [decode(x) for x in p[2]]
            sizes[ordinal] = bound(p[2])
            value = IntersectionBatchPolicy(**dict(zip(_POLICY_FIELDS, items)))
        elif tag == 'R' and n == 4 and type(p[2]) is str and p[2] in classes and type(p[3]) is list:
            declared = record_fields[p[2]]
            if len(p[3]) != len(declared):
                raise _Refuse("packet", f"{p[2]} field count")
            items = [decode(x) for x in p[3]]
            sizes[ordinal] = bound(p[3])
            value = classes[p[2]](**dict(zip(declared, items)))
            if type(value) is not classes[p[2]]:
                raise _Refuse("record_type", f"{p[2]} constructor returned another type")
        else:
            raise _Refuse("packet", f"unknown value tag {tag!r}")
        memo[ordinal] = value
        return value

    return decode(tree)


def _decode_packet(packet, classes, schema, *, r4=False):
    from .batch_intersections import (IntersectionPlan, TopologyCertifiedPlan, _InteriorContactPlan,
                                      _SourceBoundRoutePlan)
    if type(packet) is not bytes:
        raise _Refuse("argument", "packet must be bytes")
    if len(packet) > _MAX_PACKET_BYTES:
        raise _Refuse("packet", "packet size limit")
    try:
        envelope = json.loads(packet.decode('ascii'))
    except (UnicodeDecodeError, ValueError) as exc:
        raise _Refuse("packet", f"not canonical JSON: {type(exc).__name__}") from None
    if (type(envelope) is not dict or
            set(envelope) != {"format", "version", "schema", "job_id", "route", "plan_sha256", "plan"}):
        raise _Refuse("packet", "envelope fields")
    if envelope["format"] != PLAN_CODEC_FORMAT or type(envelope["version"]) is not int or \
            envelope["version"] != (_R4_CODEC_VERSION if r4 else PLAN_CODEC_VERSION):
        raise _Refuse("packet", "format or version")
    if envelope["schema"] != schema:
        raise _Refuse("codec", "codec schema differs between producer and owner")
    if hashlib.sha256(_canonical(envelope["plan"])).hexdigest() != envelope["plan_sha256"]:
        raise _Refuse("packet", "plan body digest mismatch")
    if _canonical(envelope) != packet:
        raise _Refuse("packet", "non-canonical packet")
    plan = _decode_tree(envelope["plan"], classes, r4=True) if r4 else _decode_tree(envelope["plan"], classes)
    plan_types = (IntersectionPlan, TopologyCertifiedPlan)
    if r4:
        plan_types += (_InteriorContactPlan, _SourceBoundRoutePlan)
    if type(plan) not in plan_types:
        raise _Refuse("record_type", "packet does not hold an intersection plan")
    if envelope["route"] != _plan_route(plan):
        raise _Refuse("route", "the plan's record type or route fields differ from the producer's route")
    # The reconstruction must be canonical: the owner's own encoding of the decoded plan is the packet.
    encoded = _encode_tree(plan, classes, r4=True) if r4 else _encode_tree(plan, classes)
    if _canonical(encoded) != _canonical(envelope["plan"]):
        raise _Refuse("codec", "decoded plan does not re-encode to the packet")
    return plan, envelope["job_id"], envelope["route"]


# -------------------------------------------------------------------------------------------------- adopt

def _expected_stored_policy(policy, mode):
    """The policy the ordinary planner stores in a plan of a non-registry route (callable excluded)."""
    from dataclasses import replace
    return replace(policy, cancellation_check=None, seam_policy=None,
                   planning_mode=(policy.planning_mode if mode == "topology_certified" else None))


def adopt_intersection_plan(model, packet, *, policy, operands, job_id, expected_source_checksum):
    """Decode a worker's plan packet and verify it against this process's own model; return the plan.

    The caller then runs the ordinary ``apply_intersections(model, plan, policy=policy)`` with the SAME
    ``policy`` object, which mints every receipt through the unchanged owner path. This function reads
    only: it writes no receipt attribute and no owner registry, and it does not change the model.

    Checks, all against the owner's objects: argument types; refusal of journaled models, epoch models and
    operands selected by the existing-material or bounded routes (decided from the model and operands,
    never from the plan); canonical closed decode with exact record types; job id; content checksum
    recomputed; route carrier and route/mode/seam agreement; ``plan.operands`` == the normalised
    ``operands``; model id, revision and freshly computed source checksum == ``expected_source_checksum``
    == ``plan.source_checksum``; the stored policy's plain fields == the caller's (``cancellation_check``
    excluded: callables never cross).

    Version 2 cannot identify active R4 contexts. Its admission therefore declines
    those contexts before decoding, so callers can fall back to owner planning.

    Raises ``PlanAdoptionRefused`` (a ``GeometryError``) with a stable ``reason``.
    """
    return _adopt_plan(model, packet, policy=policy, operands=operands, job_id=job_id,
                       expected_source_checksum=expected_source_checksum, r4=False)


def _adopt_r4_intersection_plan(model, packet, *, policy, operands, job_id, expected_source_checksum):
    """Verify the private R4 packet in the owner before ordinary application."""
    return _adopt_plan(model, packet, policy=policy, operands=operands, job_id=job_id,
                       expected_source_checksum=expected_source_checksum, r4=True)


def _adopt_plan(model, packet, *, policy, operands, job_id, expected_source_checksum, r4):
    try:
        return _adopt(model, packet, policy=policy, operands=operands, job_id=job_id,
                      expected_source_checksum=expected_source_checksum, r4=r4)
    except _Refuse as exc:
        raise PlanAdoptionRefused(exc.reason, str(exc)) from None
    except PlanAdoptionRefused:
        raise
    except (GeometryError, TypeError, ValueError, AttributeError, KeyError, IndexError, OverflowError,
            RecursionError, ZeroDivisionError) as exc:
        raise PlanAdoptionRefused("packet", f"{type(exc).__name__}: {exc}") from None


def _adopt(model, packet, *, policy, operands, job_id, expected_source_checksum, r4=False):
    from .batch_intersections import (IntersectionBatchPolicy, _check_policy_in_place, _plan_content,
                                      _validate_policy, resolve_planning_mode, resolve_seam_policy)
    from .model import GeometryModel
    from .serialization import _decision_document as to_dict
    from .intersections import _normalize_operand
    if not isinstance(model, GeometryModel):
        raise _Refuse("argument", "model must be a GeometryModel")
    if type(policy) is not IntersectionBatchPolicy:
        raise _Refuse("argument", "policy must be an IntersectionBatchPolicy object")
    try:
        _check_policy_in_place(policy)
    except GeometryError as exc:
        raise _Refuse("argument", f"policy: {exc}") from None
    if type(job_id) is not str or not job_id:
        raise _Refuse("argument", "job_id must be a non-empty string")
    if (type(expected_source_checksum) is not str or len(expected_source_checksum) != 64 or
            any(c not in '0123456789abcdef' for c in expected_source_checksum)):
        raise _Refuse("argument", "expected_source_checksum must be a SHA-256 hex digest")
    if type(packet) is not bytes:
        raise _Refuse("argument", "packet must be bytes")
    # Owner-side refusals, decided from the owner's model and operands only.
    if model._transaction_journal is not None:
        raise _Refuse("journaled_model", "the model has an active transaction journal")
    from .preparation_epochs import _epoch_plan_required
    if _epoch_plan_required(model):
        raise _Refuse("epoch_model", "epoch models plan in the owner process (v1)")
    _check_codec_context(r4)
    handles = tuple(sorted(set(_normalize_operand(model, value) for value in tuple(operands))))
    from .existing_material_preparation import eligible
    from .bounded_nurbs import handles_bounded
    if eligible(model, handles) or handles_bounded(model, handles):
        raise _Refuse("registry_route", "the operands select an owner-issued (registry) planning route")
    if r4:
        classes, schema = _schema(r4=True)
        plan, packet_job, route = _decode_packet(packet, classes, schema, r4=True)
        _validate_r4_scope(plan)
        if model.interior_edges or plan.existing_cap_edges or any(c.existing for c in plan.skew_contacts):
            cap_replay = _r4_interior_replay(plan) and all(edge in model.interior_edges
                                                          for edge in plan.existing_cap_edges)
            if not cap_replay and not _r4_saved_skew_replay(model, plan):
                raise _Refuse("registry_route", "R4 transport with saved interior edges requires pure live-edge replay")
    else:
        classes, schema = _schema()
        plan, packet_job, route = _decode_packet(packet, classes, schema)
    if packet_job != job_id:
        raise _Refuse("job", "the packet belongs to another job")
    if route != [resolve_planning_mode(policy), resolve_seam_policy(policy)]:
        raise _Refuse("route", "the producer's planning mode / seam policy differ from the owner's")
    if plan.content_checksum != _plan_content(plan):
        raise _Refuse("content", "plan content checksum does not recompute")
    if plan.operands != handles or any(type(h) is not type(k) for h, k in zip(plan.operands, handles)):
        raise _Refuse("operands", "the plan's operands are not the requested operands")
    if plan.model_id != model.model_id:
        raise _Refuse("model", "the plan belongs to another model")
    if type(plan.revision) is not int or plan.revision != model.revision:
        raise _Refuse("revision", "the plan was made at another model revision")
    current = to_dict(model)["checksum"]["value"]
    if not (current == expected_source_checksum == plan.source_checksum):
        raise _Refuse("source", "the model source changed (stale plan or stale job)")
    if plan.policy != _expected_stored_policy(policy, resolve_planning_mode(policy)):
        raise _Refuse("policy", "the plan's stored policy differs from the owner's policy")
    try:
        # The owner's own validator: route carrier (state T), mode / seam agreement, content (state E).
        _validate_policy(plan, policy, model)
    except GeometryError as exc:
        raise _Refuse("route", str(exc)) from None
    if model._transaction_journal is not None or model.revision != plan.revision:
        raise _Refuse("model", "the model changed during adoption")
    return plan
