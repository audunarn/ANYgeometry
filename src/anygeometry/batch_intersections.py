"""Atomic intersection preparation over original operand material domains.

Planning completes every narrow phase and arrangement before mutation begins.
Application journals all edge splits, canonicalization and face replacements in
one transaction. A resource refusal never returns partially accepted topology.

Planning mode (ADR-T2 v2, T2-1b; opt-in, default exact). ``IntersectionBatchPolicy.planning_mode``
is ``None`` (the default sentinel), ``"exact"`` or ``"topology_certified"``. With the sentinel the
environment variable ``ANYGEOMETRY_PLANNING_MODE`` may select the mode; an invalid value raises
``GeometryError``. A host application (ANYfem) passes its project setting explicitly through this
policy field: that is the parameter hook. Budgets (``max_predicates``/``max_candidate_pairs``) and
non-default planning context variables force the exact mode. The effective mode is resolved once
per planning call. Exact mode is the unchanged Tier-1 route and produces an ``IntersectionPlan``
without any route field (plan state E). ``topology_certified`` is
topology-certified planning (experimental): it produces a ``TopologyCertifiedPlan`` (state T) whose
``content_checksum`` keeps its meaning and whose ``route_checksum`` binds the mode. Applying a state-T plan persists its route
identity (mode, r_max, certificate version, tolerance, both checksums) in a
``TopologyCertifiedChangeSet`` and in the model document record ``anygeometry:intersection_planning``;
exact applications write neither.

Seam policy (RING-SPLIT RS-0; opt-in, default baseline). ``IntersectionBatchPolicy.seam_policy`` is
``None`` (the default sentinel), ``"baseline"``, ``"ring_split"`` or ``"shared_vertex"`` (a member's contact that
is the end of a trace by their common source vertex starts no seam; see ``shared_vertex_seams``; planned
on the serial route); a separate axis, independent of ``planning_mode`` (all combinations are valid). With the sentinel ``ANYGEOMETRY_SEAM_POLICY``
may select the policy (an invalid value raises ``GeometryError``); budgets and non-default planning
context variables force ``"baseline"``. The policy is resolved once per planning call and reaches only
the main arrangement loop's exact planar seams (``arrange_material(..., seam_policy=...)``). Plan
state E is exact mode with baseline seams and carries no route field. Every other combination gives a
route plan (``TopologyCertifiedPlan``, the one route-carrier type) carrying ``seam_policy`` and
``seam_policy_version`` and a ``route_checksum`` over (content_checksum, planning_mode,
certificate_version, r_max, seam_policy, seam_policy_version); the certificate fields are None in
exact mode.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from enum import Enum
from itertools import combinations
import math
import os
import contextvars
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import is_dataclass
from uuid import UUID

import numpy as np
from .runtime_diagnostics import _timed_phase, _increment

from ._cross3 import _cross3
from .analytic_roots import root_isolation_memo
from .analytic_supports import plane_cylinder_support, cylinder_cylinder_support, undecidable_contact
from .arrangement_geometry import (LinePath, BezierPath, freeze_edge,
                                   point_parameters, curve_junctions, _junction_bounds_policy)
from .entities import EntityRef, OrientedEdge
from .curves import Arc, DegenerateArcError, Straight, arc_frame
from .errors import GeometryError
from .exact_curves import EllipticArc, CylinderIntersectionCurve
from .extruded_supports import extruded_support
from .branch_curves import BezierQuadricCurve
from .quadric_curves import QuadricIntersectionCurve
from ._imprint_surface_check import quadric_edges, require_new_edges_on_supports
from .identity import EntityHandle
from . import r3_source_stations
from .material_arrangement import (ArrangementPath, ArrangementPoint, ArrangementCell, MaterialDomain,
                                   MaterialArrangement, arrange_material, on_face, plan_trace_seams, segment_on_support,
                                   _beside, _chord_bound, _clear_of, _clip, _clip_intervals, _closest, _foot,
                                   _inside_edges, _nearest_on)
from .member_arrangements import (MemberAxisArrangement, MemberEndContact, MemberPointContact, require_attached_end, require_clear_ends,
                                  plan_member_arrangements)
from .predicates import IntersectionDimension, IntersectionKind, qualified_plane_plane
from .serialization import _decision_document as to_dict, _serialized_model_state, _qualified_model_state
from .structural import ConnectionIntent, Orientation
from .surfaces import CoonsSurface, Cone, Cylinder, ExtrudedSurface, Plane
from .transactions import AABBChange, ChangeSet, _Announcement
from .definition_binding import definition_checksum


PLANNING_MODES = ("exact", "topology_certified")
PLANNING_MODE_ENVIRONMENT = "ANYGEOMETRY_PLANNING_MODE"
SEAM_POLICIES = ("baseline", "ring_split", "shared_vertex")
SEAM_POLICY_ENVIRONMENT = "ANYGEOMETRY_SEAM_POLICY"
#: The supported version of each seam policy's algorithm (route identity; RS-0).
SEAM_POLICY_VERSIONS = {"baseline": "seam-baseline-1", "ring_split": "seam-ring-split-1",
                        "shared_vertex": "seam-shared-vertex-1"}


def _check_seam_policy_value(value):
    if value is not None and (type(value) is not str or value not in SEAM_POLICIES):
        raise GeometryError(f"intersection seam_policy must be one of {SEAM_POLICIES} or None")


def _check_planning_mode_value(value):
    if value is not None and (type(value) is not str or value not in PLANNING_MODES):
        raise GeometryError(f"intersection planning_mode must be one of {PLANNING_MODES} or None")


@dataclass(frozen=True, slots=True)
class IntersectionBatchPolicy:
    intent: ConnectionIntent = ConnectionIntent.CONNECT
    max_predicates: int | None = None
    max_candidate_pairs: int | None = None
    cancellation_check: object = None
    face_connections: bool = True
    member_connections: bool = True
    member_face_connections: bool = True
    # ADR-T2 v2 section 1: None is the default sentinel (environment variable, else exact). The
    # field is outside the definition expansion and, when None, outside the pickled state, so a
    # default policy (and every exact plan holding one) serializes exactly as before T2-1b.
    planning_mode: str | None = field(default=None, metadata={"definition": False})
    # RS-0: the seam policy axis, the same sentinel and serialization rule as planning_mode: outside
    # the definition expansion and, when None, outside the pickled state (trailing unset items are
    # omitted), so a default policy pickles exactly as before T2-1b and a mode-only one as on T2-1b.
    seam_policy: str | None = field(default=None, metadata={"definition": False})

    def __getstate__(self):
        values = [getattr(self, item.name) for item in fields(self)]
        if self.seam_policy is not None:
            return values
        return values[:-2] if self.planning_mode is None else values[:-1]

    def __setstate__(self, state):
        names = [item.name for item in fields(self)]
        state = list(state)
        if len(state) in (len(names)-2, len(names)-1):
            state.extend([None]*(len(names)-len(state)))
        if len(state) != len(names):
            raise GeometryError("intersection batch policy state is malformed")
        for name, value in zip(names, state):
            object.__setattr__(self, name, value)
        _check_planning_mode_value(self.planning_mode)
        _check_seam_policy_value(self.seam_policy)

    def __post_init__(self):
        _check_planning_mode_value(self.planning_mode)
        _check_seam_policy_value(self.seam_policy)
        object.__setattr__(self, "intent", ConnectionIntent(self.intent))
        _check_policy_fields(self)


def _check_policy_fields(policy):
    """The field checks of ``IntersectionBatchPolicy.__post_init__`` after its intent coercion."""
    if policy.intent not in (ConnectionIntent.CONNECT,ConnectionIntent.IMPRINT,
                             ConnectionIntent.REUSE_EXISTING):
        raise GeometryError("batch preparation requires connect, imprint or reuse_existing intent")
    if policy.max_predicates is not None and (type(policy.max_predicates) is not int or policy.max_predicates < 1):
        raise GeometryError("intersection predicate budget must be a positive integer")
    if policy.max_candidate_pairs is not None and (
            type(policy.max_candidate_pairs) is not int or policy.max_candidate_pairs < 1):
        raise GeometryError("intersection candidate pair budget must be a positive integer")
    if policy.cancellation_check is not None and not callable(policy.cancellation_check):
        raise GeometryError("intersection cancellation check must be callable")
    for name in ("face_connections", "member_connections", "member_face_connections"):
        if type(getattr(policy,name)) is not bool:
            raise GeometryError(f"intersection {name} policy must be boolean")


def _check_policy_in_place(policy):
    """Every ``__post_init__`` check on an existing policy object, without copying or coercing it.

    For routes that must keep the caller's object (identity) yet may receive one changed after
    construction (``object.__setattr__``, or a state restored by ``__setstate__``, which checks only
    the mode): a noncanonical intent is refused here instead of being normalised by a copy."""
    _check_planning_mode_value(policy.planning_mode)
    _check_seam_policy_value(policy.seam_policy)
    if type(policy.intent) is not ConnectionIntent:
        raise GeometryError("intersection policy intent is noncanonical (not a ConnectionIntent)")
    _check_policy_fields(policy)


@dataclass(frozen=True, slots=True)
class FacePointContact:
    face_ids: tuple[int, ...]
    position: tuple[float, float, float]
    world_tolerance: float


@dataclass(frozen=True, slots=True, weakref_slot=True)
class IntersectionPlan:
    model_id: UUID
    revision: int
    source_checksum: str
    operands: tuple[EntityHandle, ...]
    policy: IntersectionBatchPolicy
    arrangements: tuple[MaterialArrangement, ...]
    axes: tuple[MemberAxisArrangement, ...] = ()
    contacts: tuple[MemberPointContact, ...] = ()
    content_checksum: str = ''
    face_contacts: tuple[FacePointContact, ...] = ()

    @property
    def interior_contacts(self):
        return ()

    @property
    def existing_cap_edges(self):
        return ()

    @property
    def cone_interior_contacts(self):
        return ()

    @property
    def coincident_contacts(self):
        return ()

    @property
    def skew_contacts(self):
        return ()

    @property
    def closed_cuts(self):
        return None


@dataclass(frozen=True, slots=True, kw_only=True)
class _InteriorContactPlan(IntersectionPlan):
    """Exact-mode plan carrying source-certified interior incidences."""
    interior_contacts: tuple = field(default=(), repr=False)
    cone_interior_contacts: tuple = field(default=(), repr=False)
    existing_cap_edges: tuple[int, ...] = field(default=(), repr=False)
    coincident_contacts: tuple = field(default=(), repr=False)
    skew_contacts: tuple = field(default=(), repr=False)


@dataclass(frozen=True, slots=True)
class IntersectionApplication:
    plan: IntersectionPlan
    change_set: ChangeSet
    joint_edges: tuple[EntityHandle, ...]
    reused: bool = False


@dataclass(frozen=True, slots=True)
class TopologyCertifiedPlan(IntersectionPlan):
    """A route plan (ADR-T2 v2 section 7, generalised by RING-SPLIT RS-0): a plan made with any
    non-default axis -- ``topology_certified`` mode (state T) and/or a non-baseline ``seam_policy``.

    ``content_checksum`` is the unchanged geometry identity. ``route_checksum`` binds the route:
    definition_checksum((content_checksum, planning_mode, certificate_version, r_max, seam_policy,
    seam_policy_version)). In exact mode (a ring_split plan) ``certificate_version``, ``r_max`` and
    ``route_tolerance`` are None and ``r_pairs`` is empty; ``planning_mode`` is then stored as "exact".
    ``r_pairs`` holds ``(first_face_id, second_face_id, r_pair)`` of every certified pair in
    candidate order (diagnostics; validated against ``r_max``). ``route_tolerance`` is the model
    length tolerance the certificate used: r_max must be its contract value (tol/1000 rounded down)
    at load, and it must equal the model's tolerance at apply. Exact plans are never of this type
    and carry no route field (state E). Construction, unpickling and apply validate every field
    with the one route-carrier validator (``_validate_route_carrier``; section 7 rows 5-12 and 14).
    """
    planning_mode: str | None = None
    route_checksum: str | None = None
    certificate_version: str | None = None
    r_max: float | None = None
    r_pairs: tuple = ()
    route_tolerance: float | None = None
    seam_policy: str | None = None
    seam_policy_version: str | None = None

    def __post_init__(self):
        _validate_route_carrier(self)

    def __setstate__(self, state):
        _restore_route_carrier(self, state)


@dataclass(frozen=True, slots=True, kw_only=True)
class _SourceBoundRoutePlan(TopologyCertifiedPlan):
    """Serial sealed route carrying the same source proofs as the exact planner."""
    interior_contacts: tuple = field(default=(), repr=False)
    cone_interior_contacts: tuple = field(default=(), repr=False)
    existing_cap_edges: tuple[int, ...] = field(default=(), repr=False)
    coincident_contacts: tuple = field(default=(), repr=False)
    skew_contacts: tuple = field(default=(), repr=False)

    def __post_init__(self):
        from .r4_source_route import validate_source_route
        validate_source_route(self)

    def __setstate__(self, state):
        _restore_route_carrier(self, state, validator=self.__post_init__)


@dataclass(frozen=True, slots=True)
class TopologyCertifiedApplication(IntersectionApplication):
    """Application of a state-T plan: carries the route identity of the applied plan.

    ADR section 7 row 3: the mode, r_max and certificate version are also written into the change
    set (``change_set`` is a ``TopologyCertifiedChangeSet``, the same object that
    ``model.last_change_set`` holds and change hooks receive) and into the model document record
    (``intersection_planning_record``). Construction and unpickling validate every field (row 14):
    the identity is exactly the plan's and the change set's.
    """
    planning_mode: str | None = None
    r_max: float | None = None
    certificate_version: str | None = None
    seam_policy: str | None = None
    seam_policy_version: str | None = None

    def __post_init__(self):
        _validate_route_carrier(self)

    def __setstate__(self, state):
        _restore_route_carrier(self, state)


@dataclass(frozen=True, slots=True)
class TopologyCertifiedChangeSet(ChangeSet):
    """The ChangeSet of a topology-certified application (ADR section 7 row 3, matrix row 14).

    Exact applications keep the plain ``ChangeSet`` (byte-identical pickles). Every field is checked
    at construction and at unpickling by the one route-carrier validator, with the same section-7 row
    checks as a state-T plan (rows 12, 11, 10, 5, 7, 8, 6, 14): missing, malformed or mismatched
    fields are rejected.
    """
    planning_mode: str | None = None
    certificate_version: str | None = None
    r_max: float | None = None
    route_tolerance: float | None = None
    content_checksum: str | None = None
    route_checksum: str | None = None
    seam_policy: str | None = None
    seam_policy_version: str | None = None

    def __post_init__(self):
        _validate_route_carrier(self)

    def __setstate__(self, state):
        _restore_route_carrier(self, state)


@dataclass(frozen=True, slots=True)
class _RecordEntry:
    """One publication entry of the model record, validated as a route carrier."""
    planning_mode: object
    certificate_version: object
    r_max: object
    route_tolerance: object
    content_checksum: object
    route_checksum: object
    seam_policy: object
    seam_policy_version: object
    source_revision: object
    source_checksum: object


INTERSECTION_PLANNING_EXTENSION = "anygeometry:intersection_planning"
_RECORD_FORMAT = 2                  # RS-0: entries carry seam_policy and seam_policy_version
_ROUTE_IDENTITY_FIELDS = ("planning_mode", "certificate_version", "r_max", "route_tolerance", "content_checksum",
                          "route_checksum", "seam_policy", "seam_policy_version")
_RECORD_ENTRY_FIELDS = tuple(item.name for item in fields(_RecordEntry))
_RECORD_FIELDS = frozenset(_RECORD_ENTRY_FIELDS)


def _record_fields(entry):
    """Matrix row 14, entry structure: a dict with exactly the record fields (their values are
    checked by the route-carrier validator)."""
    if type(entry) is not dict or set(entry) != _RECORD_FIELDS:
        raise GeometryError("an entry does not have exactly the record fields")


def _record_entry(entry):
    _record_fields(entry)
    _validate_route_carrier(_RecordEntry(*(entry.get(name) for name in _RECORD_ENTRY_FIELDS)))
    return entry


def validate_intersection_planning_record(value):
    """Load check of the model document record (matrix row 14); returns the entries, or raises
    ``GeometryError``. Called by ``from_dict`` whenever the record is present."""
    try:
        if type(value) is not dict or set(value) != {"format", "publications"}:
            raise GeometryError("the record must have exactly 'format' and 'publications'")
        if type(value["format"]) is not int or value["format"] != _RECORD_FORMAT:
            raise GeometryError(f"the record format must be {_RECORD_FORMAT}")
        publications = value["publications"]
        if type(publications) is not list or not publications:
            raise GeometryError("the record must list at least one publication")
        return tuple(_record_entry(entry) for entry in publications)
    except GeometryError as exc:
        raise GeometryError(f"intersection planning record: {exc}") from None


def intersection_planning_record(model):
    """The validated topology-certified publications recorded on ``model`` (oldest first), or ``()``.

    Each entry holds the route identity of one applied route plan (planning_mode, certificate_version,
    r_max, route_tolerance, content_checksum, route_checksum, seam_policy, seam_policy_version) and its
    source binding (source_revision, source_checksum). State-E applications never write an entry."""
    extensions = getattr(model, "_serialization_extensions", {})
    if INTERSECTION_PLANNING_EXTENSION not in extensions:
        return ()
    return tuple(dict(entry) for entry in validate_intersection_planning_record(
        extensions[INTERSECTION_PLANNING_EXTENSION]))


def _record_publication(model, plan):
    """Append the route identity of the applied state-T ``plan`` to the model document record."""
    extensions = getattr(model, "_serialization_extensions", {})
    if not isinstance(extensions, dict):
        raise GeometryError("model document extensions are malformed")
    previous = (validate_intersection_planning_record(extensions[INTERSECTION_PLANNING_EXTENSION])
                if INTERSECTION_PLANNING_EXTENSION in extensions else ())
    entry = {name: getattr(plan, name) for name in _ROUTE_IDENTITY_FIELDS}
    entry.update(source_revision=plan.revision, source_checksum=plan.source_checksum)
    _record_entry(entry)
    made = dict(extensions)
    made[INTERSECTION_PLANNING_EXTENSION] = {"format": _RECORD_FORMAT,
                                             "publications": [*(dict(item) for item in previous), entry]}
    model._serialization_extensions = made


def _certified_change_set(change_set, plan):
    if isinstance(change_set, TopologyCertifiedChangeSet):
        return change_set
    values = {item.name: getattr(change_set, item.name) for item in fields(ChangeSet)}
    return TopologyCertifiedChangeSet(**values, **{name: getattr(plan, name) for name in _ROUTE_IDENTITY_FIELDS})


def _refuse_journaled_route(plan):
    """A state-T plan is applied only through the committed owner path: its route record is document
    state outside the topology journal, so a rolled-back caller transaction would keep a record of a
    publication that never happened."""
    if isinstance(plan, TopologyCertifiedPlan):
        raise GeometryError("a topology-certified intersection plan is applied only through the committed owner "
                            "path (its route record cannot join the caller's transaction)")


def _publish_topology(model, snapshot, plan):
    """``model.restore_topology(snapshot)``; for a state-T plan the route record is written and the
    committed change set is a ``TopologyCertifiedChangeSet`` (stored and sent to the change hooks)."""
    if not isinstance(plan, TopologyCertifiedPlan):
        model.restore_topology(snapshot)
        return
    # As GeometryModel.restore_design: collect the committed change set, complete the publication,
    # then notify the owner's hooks once with the final change set.
    events, announcement = [], None
    extensions = getattr(model, "_serialization_extensions", None)
    hooks = model._change_hooks
    model._change_hooks = [events.append]
    try:
        try:
            model.restore_topology(snapshot)
        finally:
            model._change_hooks = hooks
        _record_publication(model, plan)
        if not events:
            return
        change_set = _certified_change_set(events[0], plan)
        model._last_change_set = change_set
        announcement = _Announcement(hooks, change_set)
        announcement.send(model)
    except BaseException as error:
        if announcement is not None:
            announcement.finish(model)
        elif events and not isinstance(error, Exception):
            # Interrupted between the publication and the hooks: the edit stays, so they must hear of it.
            if getattr(model, "_serialization_extensions", None) is extensions:
                _record_publication(model, plan)
            model._last_change_set = _certified_change_set(events[0], plan)
            _Announcement(hooks, model._last_change_set).send(model)
        raise


def _context_forces_exact():
    """Whether a planning context variable is at a non-default value (exact mode is kept then)."""
    from .arrangement_geometry import _JUNCTION_BOUNDS
    from .cylinder_charts import _binding_budget
    from .exact_predicates import _TRACE
    from .curve_parameter_matching import _ACTIVE_WORK
    return (_JUNCTION_BOUNDS.get() is not False or _binding_budget.get() is not None
            or _TRACE.get() != () or _ACTIVE_WORK.get() is not None)


def resolve_planning_mode(policy):
    """The effective planning mode of ``policy`` (ADR-T2 v2 section 1), resolved once per call.

    The policy field wins; with the ``None`` sentinel ``ANYGEOMETRY_PLANNING_MODE`` applies when
    it is set (an invalid value, including an empty one, raises ``GeometryError``); otherwise
    ``"exact"``. Budgets and non-default planning context variables give ``"exact"``.
    """
    policy = _policy(policy)
    mode = policy.planning_mode
    if mode is None:
        raw = os.environ.get(PLANNING_MODE_ENVIRONMENT)
        if raw is None:
            mode = "exact"
        elif raw in PLANNING_MODES:
            mode = raw
        else:
            raise GeometryError(f"{PLANNING_MODE_ENVIRONMENT}={raw!r} is not one of {PLANNING_MODES}")
    if mode != "exact" and (policy.max_predicates is not None or policy.max_candidate_pairs is not None
                            or _context_forces_exact()):
        return "exact"
    return mode


def resolve_seam_policy(policy):
    """The effective seam policy of ``policy`` (RS-0), resolved once per planning call.

    The policy field wins; with the ``None`` sentinel ``ANYGEOMETRY_SEAM_POLICY`` applies when it is
    set (an invalid value, including an empty one, raises ``GeometryError``); otherwise
    ``"baseline"``. Budgets and non-default planning context variables give ``"baseline"``.
    """
    policy = _policy(policy)
    seam = policy.seam_policy
    if seam is None:
        raw = os.environ.get(SEAM_POLICY_ENVIRONMENT)
        if raw is None:
            seam = "baseline"
        elif raw in SEAM_POLICIES:
            seam = raw
        else:
            raise GeometryError(f"{SEAM_POLICY_ENVIRONMENT}={raw!r} is not one of {SEAM_POLICIES}")
    if seam != "baseline" and (policy.max_predicates is not None or policy.max_candidate_pairs is not None
                               or _context_forces_exact()):
        return "baseline"
    return seam


def _mode_agnostic(policy):
    """The policy the mode-agnostic routes (existing-material, bounded) STORE in their plans: no
    mode. It is never the object those routes check or call back through: they receive the
    caller's policy itself (identity preserved, so their policy pins see a change made during the
    call) and this copy only as ``stored_policy``. On apply they validate with the separate
    ``planning_mode="exact"`` override (an explicit "exact" also overrides the environment). The
    override also means baseline seams: these routes make no material arrangement seams (RS-0)."""
    if policy.planning_mode is None and policy.seam_policy is None:
        return policy
    return replace(policy, planning_mode=None, seam_policy=None)


def _route_binding(content_checksum, planning_mode, certificate_version, r_max, seam_policy, seam_policy_version):
    return definition_checksum((content_checksum, planning_mode, certificate_version, r_max, seam_policy,
                                seam_policy_version))


def _route_checksum(carrier):
    return _route_binding(carrier.content_checksum, carrier.planning_mode, carrier.certificate_version,
                          carrier.r_max, carrier.seam_policy, carrier.seam_policy_version)


def _normal_positive_float(value):
    return type(value) is float and math.isfinite(value) and value >= 2.2250738585072014e-308


# ------------------------------------------------------------------------------------------------
# The route-carrier validator (fix round 5, review R6: one validator, every field, every path).
#
# Route carriers: TopologyCertifiedPlan, TopologyCertifiedChangeSet, TopologyCertifiedApplication and
# _RecordEntry (one publication of the model record). ``_validate_route_carrier`` is the only entry:
# construction (__post_init__), unpickling (__setstate__ via _restore_route_carrier), apply
# (_route_state), document load (validate_intersection_planning_record from from_dict), record read
# and record write. It runs the section-7 row checks of the carrier's type, in a fixed order; each
# field is owned by exactly one row (route_checksum by rows 5 and 6):
#   12 content_checksum   11/10 planning_mode   5/6 route_checksum   7 certificate_version
#   8 r_max, route_tolerance (finite normal floats, consistent)   9 r_pairs (plans)
#   15 seam_policy, seam_policy_version (RS-0: a supported policy and exactly its version)
# In exact mode (a route carrier made only by a non-baseline seam policy) rows 7, 8 and 9 require the
# certificate fields to be None / empty.
#   14 every other field (exact type and form, _CARRIER_FIELDS; an application's identity is its plan's).
# Types are exact (bool is not an int, numpy scalars are not floats); every checksum is a SHA-256
# hex digest, the form of definition_checksum and of the document checksum. A dataclass carrier's
# state must have exactly its fields (_restore_route_carrier); a record entry exactly the record
# fields (_record_fields).

_CHECKSUM_DIGITS = frozenset("0123456789abcdef")


def _is_checksum(value):
    return type(value) is str and len(value) == 64 and _CHECKSUM_DIGITS.issuperset(value)


def _is_revision(value):
    return type(value) is int and value >= 0


def _is_tuple_of(value, valid):
    return type(value) is tuple and all(valid(item) for item in value)


def _of_type(kind):
    return lambda value: type(value) is kind


def _tuple_of_type(kind):
    return lambda value: _is_tuple_of(value, _of_type(kind))


def _is_entity_key(value):
    return type(value) is tuple and len(value) == 2 and type(value[0]) is str and type(value[1]) is int


def _is_replacement(value):
    return (type(value) is tuple and len(value) == 2 and type(value[0]) is EntityRef
            and _is_tuple_of(value[1], _of_type(EntityRef)))


def _is_application_plan(value):
    if type(value) is TopologyCertifiedPlan:
        return True
    from .r4_source_route import is_source_route
    return is_source_route(value)


_ENTITY_KEYS = lambda value: _is_tuple_of(value, _is_entity_key)
# Row 14: the fields of each carrier that are not owned by rows 5-12.
_CARRIER_FIELDS = {
    TopologyCertifiedPlan: {
        "model_id": _of_type(UUID), "revision": _is_revision, "source_checksum": _is_checksum,
        "operands": _tuple_of_type(EntityHandle), "policy": _of_type(IntersectionBatchPolicy),
        "arrangements": _tuple_of_type(MaterialArrangement), "axes": _tuple_of_type(MemberAxisArrangement),
        "contacts": lambda value: _is_tuple_of(value, lambda item: type(item) in (MemberPointContact, MemberEndContact)),
        "face_contacts": _tuple_of_type(FacePointContact)},
    TopologyCertifiedChangeSet: {
        "revision_before": _is_revision, "revision_after": _is_revision,
        "added": _ENTITY_KEYS, "removed": _ENTITY_KEYS, "modified": _ENTITY_KEYS,
        "replacements": lambda value: _is_tuple_of(value, _is_replacement),
        "ownership_changes": _ENTITY_KEYS, "member_changes": _ENTITY_KEYS, "attachment_changes": _ENTITY_KEYS,
        "group_changes": _tuple_of_type(str), "tag_changes": _ENTITY_KEYS,
        "affected_aabbs": _tuple_of_type(AABBChange), "invalidated_caches": _ENTITY_KEYS,
        "spatial_updates": _ENTITY_KEYS, "feature_history_changed": _of_type(bool),
        "document_settings_changed": _of_type(bool)},
    _RecordEntry: {"source_revision": _is_revision, "source_checksum": _is_checksum},
    TopologyCertifiedApplication: {
        "plan": _is_application_plan,
        "change_set": _of_type(TopologyCertifiedChangeSet),
        "joint_edges": _tuple_of_type(EntityHandle), "reused": _of_type(bool)},
}
_IDENTITY_ROWS = (12, 11, 10, 15, 5, 7, 8, 6, 14)  # persisted route identities carry no r_pairs
_CARRIER_ROWS = {TopologyCertifiedPlan: (12, 11, 10, 15, 5, 7, 8, 9, 6, 14),
                 TopologyCertifiedChangeSet: _IDENTITY_ROWS,
                 _RecordEntry: _IDENTITY_ROWS,
                 TopologyCertifiedApplication: (14,)}


def _validate_route_carrier(carrier):
    """THE validator of every route carrier (see the section comment); raises ``GeometryError``."""
    rows = _CARRIER_ROWS.get(type(carrier))
    if rows is None:
        from .r4_source_route import is_source_route, validate_source_route
        if is_source_route(carrier):
            validate_source_route(carrier)
            return
        raise GeometryError(f"{type(carrier).__name__} is not a topology-certified route carrier")
    checks = globals()             # looked up at call time: each row has its own unsound test double
    for row in rows:
        checks[f"_route_row_{row}"](carrier)


def _restore_route_carrier(carrier, state, *, validator=None):
    """Unpickling of a dataclass route carrier: exactly its fields, then the validator."""
    names = [item.name for item in fields(carrier)]
    state = list(state) if type(state) in (list, tuple) else None
    if state is None or len(state) != len(names):
        raise GeometryError(f"{type(carrier).__name__} state is malformed")
    for name, value in zip(names, state, strict=True):
        object.__setattr__(carrier, name, value)
    if validator is None:
        _validate_route_carrier(carrier)
    else:
        validator()


# ADR section 7 matrix: one function per row, each with its own unsound test double (review R5).
# They are looked up by name at call time, in the order of _CARRIER_ROWS (rows 11-6 keep the order
# of the checks before fix round 4, so the first failing row and its message are unchanged).

def _route_row_12(carrier):
    """Row 12: content_checksum is a SHA-256 hex digest; a plan's recomputes from its content."""
    value = carrier.content_checksum
    if isinstance(carrier, IntersectionPlan):
        try:
            bound = _is_checksum(value) and value == _plan_content(carrier)
        except (GeometryError, TypeError, ValueError, AttributeError):     # content that cannot be bound
            bound = False
        if not bound:
            raise GeometryError("intersection plan analytic content binding changed")
    elif not _is_checksum(value):
        raise GeometryError("topology-certified route content_checksum is not a SHA-256 hex digest")


def _same_value(first, second):
    return type(first) is type(second) and first == second


def _route_row_14(carrier, *, field_rules=None):
    """Row 14: every field not owned by rows 5-12 has its exact type and form; an application's
    identity is exactly its plan's (mode, r_max, version) and its change set's (all six fields)."""
    rules = _CARRIER_FIELDS[type(carrier)] if field_rules is None else field_rules
    for name, valid in rules.items():
        if not valid(getattr(carrier, name)):
            raise GeometryError(f"topology-certified route carrier field {name} is malformed")
    if type(carrier) is TopologyCertifiedChangeSet and carrier.revision_after < carrier.revision_before:
        raise GeometryError("topology-certified route carrier field revision_after is malformed")
    if type(carrier) is TopologyCertifiedApplication:
        for name in ("planning_mode", "r_max", "certificate_version", "seam_policy", "seam_policy_version"):
            if not _same_value(getattr(carrier, name), getattr(carrier.plan, name)):
                raise GeometryError(f"topology-certified route carrier field {name} is malformed")
        for name in _ROUTE_IDENTITY_FIELDS:
            if not _same_value(getattr(carrier.change_set, name), getattr(carrier.plan, name)):
                raise GeometryError("topology-certified route carrier field change_set is malformed")

def _non_baseline_seams(carrier):
    return type(carrier.seam_policy) is str and carrier.seam_policy != "baseline"


def _exact_route(carrier):
    """An exact-mode route carrier (RS-0): planning_mode "exact" with a non-baseline seam policy."""
    return type(carrier.planning_mode) is str and carrier.planning_mode == "exact"


def _route_row_11(plan):
    """Row 11: route fields without planning_mode, or planning_mode = "exact" stored explicitly on a
    carrier whose seam axis is baseline (state E never carries route fields; RS-0: an exact-mode route
    carrier exists only for a non-baseline seam policy)."""
    mode = plan.planning_mode
    if mode is None:
        raise GeometryError("intersection plan carries route fields without planning_mode")
    if type(mode) is str and mode == "exact" and not _non_baseline_seams(plan):
        raise GeometryError("an exact intersection plan carries no route fields")


def _route_row_15(plan):
    """Row 15 (RS-0): seam_policy a supported policy and seam_policy_version exactly its version."""
    seam = plan.seam_policy
    if type(seam) is not str or seam not in SEAM_POLICIES:
        raise GeometryError(f"intersection plan seam_policy {seam!r} is not supported")
    version = plan.seam_policy_version
    if type(version) is not str or version != SEAM_POLICY_VERSIONS[seam]:
        raise GeometryError("intersection plan has an unsupported seam_policy_version")


def _route_row_10(plan):
    """Row 10: planning_mode with any other value."""
    mode = plan.planning_mode
    if type(mode) is not str or mode not in PLANNING_MODES:
        raise GeometryError(f"intersection plan planning_mode {mode!r} is not supported")


def _route_row_5(plan):
    """Row 5: route_checksum missing, empty or not a SHA-256 hex digest."""
    if not _is_checksum(plan.route_checksum):
        raise GeometryError("topology-certified intersection plan has no route_checksum (SHA-256 hex digest)")


def _route_row_7(plan):
    """Row 7: certificate_version missing or not in the supported set."""
    if _exact_route(plan):
        if plan.certificate_version is not None:
            raise GeometryError("an exact-mode route plan carries no certificate_version")
        return
    from .separating_plane_certificate import CERTIFICATE_VERSION
    if type(plan.certificate_version) is not str or plan.certificate_version != CERTIFICATE_VERSION:
        raise GeometryError("topology-certified intersection plan has an unsupported certificate_version")


def _route_row_8(plan):
    """Row 8 (load side): r_max a positive normal float, bit-equal to the contract value of the
    stored route tolerance (tol/1000 rounded down). An exact-mode route carries neither (RS-0)."""
    if _exact_route(plan):
        if plan.r_max is not None or plan.route_tolerance is not None:
            raise GeometryError("an exact-mode route plan carries no r_max or route tolerance")
        return
    if not _normal_positive_float(plan.r_max):
        raise GeometryError("topology-certified intersection plan r_max is not a positive normal float")
    if not _normal_positive_float(plan.route_tolerance) or plan.r_max != _contract_r_max(plan.route_tolerance):
        raise GeometryError("topology-certified intersection plan r_max is not the contract value")


def _route_row_8_model(plan, model):
    """Row 8 (apply side): the route tolerance is the model's length tolerance and r_max its
    contract value (addendum A13: r_max is per plan)."""
    if plan.route_tolerance != model.tolerance.length or plan.r_max != _plan_r_max(model):
        raise GeometryError("topology-certified intersection plan r_max is not the contract value")


def _route_row_9(plan):
    """Row 9: every recorded r_pair present, finite and <= r_max (exact float comparison); none in an
    exact-mode route plan (RS-0)."""
    if type(plan.r_pairs) is not tuple or (_exact_route(plan) and plan.r_pairs != ()):
        raise GeometryError("topology-certified intersection plan r_pair diagnostics are malformed")
    for item in plan.r_pairs:
        if (type(item) is not tuple or len(item) != 3 or type(item[0]) is not int or type(item[1]) is not int
                or item[0] < 1 or item[1] < 1
                or type(item[2]) is not float or not math.isfinite(item[2]) or not 0. <= item[2] <= plan.r_max):
            raise GeometryError("topology-certified intersection plan r_pair is missing, non-finite or above r_max")


def _route_row_6(plan):
    """Row 6: the route checksum recomputes from (content_checksum, mode, version, r_max, seam_policy,
    seam_policy_version)."""
    try:
        binding = _route_checksum(plan)
    except (TypeError, ValueError):                 # unbindable values (only reachable with row 8 removed)
        binding = None
    if binding is None or plan.route_checksum != binding:
        raise GeometryError("topology-certified intersection plan route binding changed")


def _route_state(plan):
    """``"E"`` or ``"T"`` (a route plan: any non-default axis); a malformed route plan raises
    ``GeometryError`` (the route-carrier validator: ADR section 7 rows 5-12, 14 and RS-0 row 15)."""
    if not isinstance(plan, TopologyCertifiedPlan):
        return "E"
    _validate_route_carrier(plan)
    return "T"


def _validate_route(plan, state, policy, model=None, *, planning_mode=None):
    """Mode/state and seam-policy agreement (ADR section 7, RS-0) for a plan of ``state`` (from
    ``_route_state``); with ``model``, r_max against the model tolerance. ``planning_mode``
    (internal: the mode-agnostic routes pass "exact") replaces the policy's resolved mode without
    copying the policy; with it the seam policy is baseline (those routes make no seams)."""
    if planning_mode is None:
        mode = resolve_planning_mode(policy)
        seam = resolve_seam_policy(policy)
    elif type(planning_mode) is str and planning_mode in PLANNING_MODES:
        mode, seam = planning_mode, "baseline"
    else:
        raise GeometryError(f"intersection planning_mode override must be one of {PLANNING_MODES}")
    if state == "E":
        if mode != "exact":
            raise GeometryError("an exact intersection plan cannot be applied in topology_certified mode")
        if seam != "baseline":
            raise GeometryError(f"a baseline-seam intersection plan cannot be applied with seam_policy {seam!r}")
    if state == "T":
        if plan.planning_mode == "topology_certified" and mode != "topology_certified":
            raise GeometryError("a topology-certified intersection plan is never applied as exact")
        if plan.planning_mode == "exact" and mode != "exact":
            raise GeometryError("an exact intersection plan cannot be applied in topology_certified mode")
        if plan.seam_policy != seam:
            raise GeometryError(f"a {plan.seam_policy!r}-seam intersection plan cannot be applied with "
                                f"seam_policy {seam!r}")
        if model is not None and plan.planning_mode == "topology_certified":
            _route_row_8_model(plan, model)
    return state


def _contract_r_max(tolerance):
    from .separating_plane_certificate import contract_r_max, SPRefusal
    try:
        return contract_r_max(tolerance)
    except SPRefusal as exc:
        raise GeometryError(f"topology_certified r_max is unavailable for this tolerance: {exc}") from None


def _plan_r_max(model):
    """The per-plan contract bound: tol/1000 of the model length tolerance, rounded down."""
    return _contract_r_max(model.tolerance.length)


def _policy(value):
    if isinstance(value, IntersectionBatchPolicy):
        return value
    try:
        return IntersectionBatchPolicy(ConnectionIntent(value))
    except (TypeError, ValueError) as exc:
        raise GeometryError("intersection batch needs an explicit connection policy") from exc


def _plan_content(plan):
    contents = (plan.operands,plan.policy.intent,
        plan.policy.face_connections,plan.policy.member_connections,plan.policy.member_face_connections,
        plan.arrangements,plan.axes,plan.contacts,plan.face_contacts)
    if plan.interior_contacts:
        contents += (plan.interior_contacts,)
    if plan.existing_cap_edges:
        contents += (("existing_cap_edges",plan.existing_cap_edges),)
    if plan.cone_interior_contacts:
        contents += (("cone_interior_contacts",plan.cone_interior_contacts),)
    if plan.coincident_contacts:
        contents += (("coincident_contacts",plan.coincident_contacts),)
    if plan.skew_contacts:
        contents += (("skew_contacts",plan.skew_contacts),)
    events = tuple((arrangement.face_id, index, path.event)
                   for arrangement in plan.arrangements
                   for index, path in enumerate(arrangement.paths)
                   if path.event is not None)
    if events:
        contents += (("arrangement_path_events", events),)
    return definition_checksum(contents)


def _validate_policy(plan, policy, model=None, *, planning_mode=None):
    # A state-T plan is first validated field by field by the route-carrier validator (row 12 is its
    # content binding), so the comparisons below read validated fields; a state-E plan does no work here.
    # ``planning_mode`` is the mode-agnostic routes' explicit override (see _validate_route): the
    # caller's policy object itself is validated, never a copy of it.
    state = _route_state(plan)
    if any(getattr(policy,name) != getattr(plan.policy,name) for name in (
        'intent','face_connections','member_connections','member_face_connections')):
        raise GeometryError("apply policy does not match intersection planning")
    if state == "E" and plan.content_checksum != _plan_content(plan):
        raise GeometryError("intersection plan analytic content binding changed")
    _validate_route(plan, state, policy, model, planning_mode=planning_mode)


def _event_subpath(path, start, end, *, source_parameters=False):
    from . import r3_source_stations as r3
    from .material_arrangement import SourceStationPath
    if r3.enabled() and isinstance(path,SourceStationPath):
        if path.event is not None and (start,end)!=(0.,1.):
            raise r3.StationRefusal("cap subdivision requires a certified inherited root station")
        curve=path.curve if path.event is not None else path.curve.subcurve(start,end)
        return r3.bound_path(path,curve,r3.path_station(path,start,parameter_is_source=source_parameters),
                             r3.path_station(path,end,parameter_is_source=source_parameters),span=(start,end))
    if getattr(path,"event",None) is not None:
        if start == 0 and end == 1:
            return path
        from .r4_support_events import R4SupportRefusal
        raise R4SupportRefusal("a generated cap requires an exact inherited interior split station")
    return replace(path,curve=path.curve.subcurve(start,end))


def _takes_place_of(first, second, tolerance):
    """Whether a straight piece and an arc (or another straight piece) have the same ends and lie within the tolerance.

    An arc of less than half a turn is C + cos(h) M + sin(h) N, h from -H to H: no point is farther from its chord
    than its middle is from the middle of the chord, (1 - cos H) |M|. With ends e and middles m apart the curves are
    then within m + 2e of each other. Other pairs of curves have no such bound here and are not decided."""
    line, other = (first, second) if type(first) is LinePath else (second, first)
    if type(line) is not LinePath or not (
            type(other) is LinePath or type(other) is EllipticArc and abs(other.sweep_angle) <= 3.):
        return False
    one, two = (curve.evaluate(np.asarray((0., 1., .5))) for curve in (line, other))
    return bool(np.linalg.norm(one[2]-two[2])+2*min(
        np.linalg.norm(one[:2]-ends, axis=1).max() for ends in (two[:2], two[1::-1])) <= tolerance)


def _runs_on(curve, corner, toward):
    """Whether a curve that ends at ``corner`` goes on there, about, in the direction ``toward``."""
    end, before = curve.evaluate(np.asarray((0., .01) if np.linalg.norm(curve.evaluate(0.)-corner)
                                            <= np.linalg.norm(curve.evaluate(1.)-corner) else (1., .99)))
    return bool((end-before) @ toward > .9*np.linalg.norm(end-before)*np.linalg.norm(toward))


def _farthest(first, lower, upper, second, start, end):
    """A length that every point of ``first`` between two parameters is proved to have to ``second`` at most.

    ``second`` counts between the parameters ``start`` and ``end`` that belong to ``lower`` and ``upper``, in either
    order. The bound goes to the distance of the ends as the piece gets shorter.

    A line and a curve: a curve stays within its hull, and the distance to a segment is largest at a corner of it. Seen
    from the line, the curve passes every height between its ends, so the point beside each is as near as the curve is to
    the line. Two Bezier curves of one degree, or two arcs: the difference of the points at the same share of both pieces.
    It is a Bezier curve, or leaves its chord by an eighth of its largest second derivative times the square of the step.
    Other pairs: each stays near its chord (:func:`_chord_bound`), and two chords are farthest apart at an end."""
    def hull(curve, a, b):
        """Corners of a hull of a piece, and what the piece may be outside of them."""
        if type(curve) is BezierPath:
            corners = np.asarray(curve.subcurve(min(a, b), max(a, b)).controls)
            return corners if a <= b else corners[::-1], 0.
        return np.asarray(curve.evaluate(np.asarray((a, b)))), _chord_bound(curve, min(a, b), max(a, b))[2]

    points, others = (curve.evaluate(np.asarray(at)) for curve, at in ((first, (lower, upper)), (second, (start, end))))
    ends = float(np.linalg.norm(points-others, axis=1).max())
    size = max(float(np.abs((curve.center, curve.u_vector, curve.v_vector)).sum(axis=0).max())
               if type(curve) is EllipticArc else float(np.abs(hull(curve, 0., 1.)[0]).max()) for curve in (first, second))
    rounding = 64*np.finfo(float).eps*size
    if LinePath in (type(first), type(second)):
        line, (corners, out) = ((others, hull(first, lower, upper)) if type(second) is LinePath else
                                (points, hull(second, start, end)))
        along = line[1]-line[0]
        share = (corners-line[0]) @ along/max(float(along @ along), np.finfo(float).tiny)
        if type(second) is LinePath:
            share = np.clip(share, 0., 1.)
        return max(ends, float(np.linalg.norm(line[0]+share[:, None]*along-corners, axis=1).max())+out)+rounding
    if type(first) is type(second) is BezierPath and len(first.controls) == len(second.controls):
        one, two = hull(first, lower, upper)[0], hull(second, start, end)[0]
        return float(np.linalg.norm(one-two, axis=1).max())+rounding
    if type(first) is type(second) is EllipticArc:
        turns = [curve.sweep_angle*(b-a) for curve, a, b in ((first, lower, upper), (second, start, end))]
        rays = []
        for curve, middle, turn in ((first, (lower+upper)/2, turns[0]), (second, (start+end)/2, turns[1])):
            angle = curve.start_angle+curve.sweep_angle*middle
            u, v = np.asarray(curve.u_vector), np.asarray(curve.v_vector)
            rays.append((turn**2*(u*math.cos(angle)+v*math.sin(angle)),
                         turn*abs(turn)*(v*math.cos(angle)-u*math.sin(angle))))
        turned = abs(abs(turns[1])-abs(turns[0]))/2
        bend = sum(float(np.linalg.norm(a-b)) for a, b in zip(*rays))+turned*sum(float(np.linalg.norm(b)) for b in rays[1])
        return ends+bend/8+rounding
    return ends+_chord_bound(first, lower, upper)[2]+_chord_bound(second, min(start, end), max(start, end))[2]+rounding


def _refuse_loose_joints(model, joints, planned_faces, tolerances, check):
    """Refuse where the joint of two faces stops at one vertex and goes on from another in the same direction, and in
    between, on the curve of the joint, each face has edges of its own that are proved to stay within the tolerance of
    those of the other: the faces are loose there. Without that proof the answer stands: a rim that leaves the joint is
    no fault. There is a proof for lines, arcs, ellipses and Bezier curves, not for other edges.

    Each side is one set of edges, so it does not matter how it is divided. A face that uses edges of both sides has a
    thin cell between them; that is not loose. Edges that are only near each other, as the ends of two faces between
    two joints side by side, are no joint."""
    from .material_arrangement import _closest

    def curve(edge_id):
        try:
            return freeze_edge(model, edge_id)
        except DegenerateArcError:
            edge = model.edges[edge_id]
            return LinePath(tuple(model.vertex_position(edge.start)), tuple(model.vertex_position(edge.end)))

    def place(vertex):
        return np.asarray(model.vertex_position(vertex))

    ends = {}
    for edge_id, owners in joints:
        for ref in ((edge_id,) if edge_id in model.edges else
                    (item.id for item in model.resolve_ref(EntityRef("edge", edge_id)))):
            for pair in ((a, b) for a in owners for b in owners if a < b and a in tolerances and b in tolerances):
                for corner in (model.edges[ref].start, model.edges[ref].end):
                    ends.setdefault(pair, {}).setdefault(corner, []).append(ref)

    def side(start, own, other, corners, joint):
        """The edges of one face alone that run on from the joint or from each other, and the vertices they reach."""
        found, reached, todo = {}, set(), [(start, None)]
        while todo:
            vertex, last = todo.pop()
            for edge_id in model.topological_edges_using_vertex(vertex):
                check()
                faces = planned_faces(edge_id)
                if edge_id in found or own not in faces or other in faces:
                    continue
                edge = model.edges[edge_id]
                far = edge.end if edge.start == vertex else edge.start
                if any(_runs_on(item, place(at), place(far)-place(vertex)) for item, at in (
                        *((item, start) for item in joint), *(((last, vertex),) if last is not None else ()))):
                    found[edge_id] = (vertex, far)
                    if far not in reached:
                        reached.add(far)
                        if far not in corners:
                            todo.append((far, curve(edge_id)))
        return found, reached

    def spread(items, along):
        """Curves, and about the part of the gap that each covers, seen in the direction of the gap."""
        heights = np.array([item.evaluate(np.linspace(0., 1., 5)) @ along for item in items])
        slack = np.ptp(heights, axis=1)/8
        return along, items, heights.min(axis=1)-slack, heights.max(axis=1)+slack

    def near(edge_id, others, tolerance):
        """Whether an edge is proved to stay within the tolerance of other curves.

        Each piece of it is compared with one other curve, between the points nearest to its ends (:func:`_farthest`).
        It is halved until the bound is within the tolerance, or an end is not."""
        item, (along, items, lows, highs) = curve(edge_id), others
        proved = (LinePath, EllipticArc, BezierPath)
        if type(item) not in proved:
            return False

        def at(t):
            """A point of the edge, and for each curve beside it the parameter and the distance of its nearest point."""
            check()
            point = item.evaluate(float(t))
            height, beside = float(point @ along), {}
            for k in np.flatnonzero((lows-tolerance <= height) & (height <= highs+tolerance)):
                if type(items[k]) in proved:
                    u = _closest(items[k], point)[0]
                    beside[k] = u, float(np.linalg.norm(items[k].evaluate(float(u))-point))
            return t, beside

        cuts = {0., 1.}
        heights = np.sort(item.evaluate(np.asarray((0., 1.))) @ along)
        for k in np.flatnonzero((lows <= heights[1]) & (highs >= heights[0])):
            for end in items[k].evaluate(np.asarray((0., 1.))) if math.isfinite(lows[k]) else ():
                check()
                cuts.add(float(_closest(item, end)[0]))        # where one of the others takes over from the next
        stations = [at(t) for t in sorted(cuts)]
        todo, left = list(zip(stations, stations[1:])), 256+4*len(stations)
        while todo:
            (low, before), (high, after) = todo.pop()
            if min((d for _, d in before.values()), default=math.inf) > tolerance:
                return False
            if min((d for _, d in after.values()), default=math.inf) > tolerance:
                return False
            if any(_farthest(item, low, high, items[k], before[k][0], after[k][0]) <= tolerance
                   for k in before.keys() & after.keys()):
                continue
            left -= 1
            middle = at((low+high)/2)
            if left < 0 or not low < middle[0] < high:
                return False
            todo += ((low, before), middle), (middle, (high, after))
        return True

    def connects(edges, start, goal):
        beside, seen, todo = {}, {start}, [start]
        for one, two in edges.values():
            beside.setdefault(one, set()).add(two)
            beside.setdefault(two, set()).add(one)
        while todo:
            new = beside.get(todo.pop(), set())-seen
            seen |= new
            todo.extend(new)
        return goal in seen

    for (a, b), corners in ends.items():
        tolerance = min(tolerances[a], tolerances[b])
        for start in sorted(corners):
            joint = [curve(edge_id) for edge_id in corners[start]]
            first, there = side(start, a, b, corners, joint)
            if not first or there.isdisjoint(corners):
                continue
            second, too = side(start, b, a, corners, joint)
            for goal in sorted((there & too & corners.keys())-{start}):
                check()
                beyond = [curve(edge_id) for edge_id in corners[goal]]
                if not any(_runs_on(item, place(goal), place(start)-place(goal)) for item in beyond):
                    continue
                along = place(goal)-place(start)
                along = along/np.linalg.norm(along)
                sides = [first, second]
                known = [item for item in (*joint, *beyond) if type(item) in (LinePath, EllipticArc)]
                if len(known) == len(joint)+len(beyond):    # the curve of the joint goes on through the gap
                    known = [whole for item in known for whole in (
                        (LinePath(tuple(place(start)), tuple(place(goal))),) if type(item) is LinePath else
                        (replace(item, start_angle=item.start_angle+turn, sweep_angle=math.tau) for turn in (0., math.pi)))]
                    known = along, known, np.full(len(known), -math.inf), np.full(len(known), math.inf)
                    sides = [{edge_id: at for edge_id, at in edges.items() if near(edge_id, known, tolerance)}
                             for edges in sides]
                one, two = sides
                for _ in range(2):    # each side against the other
                    beside = spread([curve(other) for other in two], along) if two else None
                    one, two = two, {edge_id: at for edge_id, at in one.items() if two and near(edge_id, beside, tolerance)}
                if (connects(one, start, goal) and connects(two, start, goal)
                        and not {face for edge_id in one for face in model.faces_using_edge(edge_id)}
                        & {face for edge_id in two for face in model.faces_using_edge(edge_id)}):
                    raise GeometryError("a joint did not become one edge of both of its faces")


def _normalise_cells(arrangement):
    # Kernel loops have at least three edges. Analytic lenses and circles can
    # have two mathematical edges; split one chart without adding a seam.
    split, sides = set(), dict.fromkeys(range(len(arrangement.paths)), 0)
    for cell in arrangement.cells:
        for loop in (cell.outer, *cell.holes):
            for index, _ in loop:
                sides[index] += 1
            if len(loop) == 2:
                first,second = (index for index,_ in loop)
                # A certified cap carries the same source interval on both
                # owners. Split the other side if it has no bound cap event.
                if arrangement.paths[first].event is not None and arrangement.paths[second].event is None:
                    first = second
                split.add(first)
    # A cell too small for the area tolerance of its face is left out. Beside a joint the face then has a hole, or
    # no joint at all, without a message: every joint and member line inside a face has a cell on both sides,
    # or nothing is planned. (Seams join nothing; a rebuilt cap names no source edge.) One cell is right where the
    # path takes the place of a piece of the boundary, as a plate does that touches the rim of a round plate.
    counted = tuple(zip(arrangement.paths, sides.values(), strict=True))
    for path, count in counted:
        if (count != 2 and path.source_edge is None and (path.owners or path.member_ids)
                and not (count and any(_takes_place_of(path.curve, rim.curve, arrangement.world_tolerance)
                                       for rim, left in counted if not left and rim.source_edge is not None))):
            raise GeometryError(f"intersection material arrangement face:{arrangement.face_id}: "
                                "a cell beside a joint is too small for the tolerances of this face")
    if not split:
        return arrangement
    paths, mapping = [], {}
    for index, path in enumerate(arrangement.paths):
        indices = []
        for a, b in (((0., .5), (.5, 1.)) if index in split else ((0., 1.),)):
            indices.append(len(paths))
            paths.append(_event_subpath(path, a, b,source_parameters=True))
        mapping[index] = tuple(indices)
    def loop(old):
        result = []
        for index, forward in old:
            result.extend((child, forward) for child in (mapping[index] if forward else mapping[index][::-1]))
        return tuple(result)
    return replace(arrangement, paths=tuple(paths), cells=tuple(
        ArrangementCell(loop(cell.outer), tuple(loop(hole) for hole in cell.holes))
        for cell in arrangement.cells))


def _synchronize_boundary_events(arrangements, check, intact_caps=()):
    """Propagate decomposition ports across all exact shared boundaries.

    A construction seam is local to one domain, but its endpoint splits the
    physical boundary used by every incident domain. Synchronize those events
    after every original-operand arrangement, before any face is rebuilt.
    """
    from .material_arrangement import _parameters
    by_edge, by_face = {}, {}
    for arrangement in arrangements:
        events=[]
        for path in arrangement.paths:
            endpoints=(path.curve.evaluate(0.),path.curve.evaluate(1.))
            events.extend(endpoints)
            if path.source_edge is not None:
                by_edge.setdefault(path.source_edge,[]).extend(endpoints)
        by_face[arrangement.face_id]=events
    result=[]
    for arrangement in arrangements:
        paths,mapping=[],{}
        for index,path in enumerate(arrangement.paths):
            if path.source_edge in intact_caps:
                mapping[index]=(len(paths),)
                paths.append(path)
                continue
            values={0.,1.}
            events=list(by_edge.get(path.source_edge,()))
            if len(path.owners)>1:
                events.extend(point for owner in path.owners for point in by_face.get(owner,()))
            lo,hi=path.curve.bounds()
            if events:
                # One vectorized box test; the same elementwise comparisons
                # as testing each point separately, in the same order.
                points=np.asarray(events)
                outside=(np.any(points<lo-arrangement.world_tolerance,axis=1)
                         | np.any(points>hi+arrangement.world_tolerance,axis=1))
                events=[events[index] for index in np.flatnonzero(~outside)]
            for point in events:
                check()
                values.update(point_parameters(path.curve,point,tolerance=arrangement.world_tolerance))
            parameters=_parameters(values,arrangement.world_tolerance,path.curve)
            children=[]
            for start,end in zip(parameters,parameters[1:]):
                children.append(len(paths))
                paths.append(_event_subpath(path,start,end))
            mapping[index]=tuple(children)
        def loop(old):
            return tuple((child,forward) for index,forward in old
                         for child in (mapping[index] if forward else mapping[index][::-1]))
        result.append(replace(arrangement,paths=tuple(paths),cells=tuple(
            ArrangementCell(loop(cell.outer),tuple(loop(hole) for hole in cell.holes))
            for cell in arrangement.cells)))
    return tuple(result)


def _synchronize_member_events(arrangements, axes, check):
    """Split member axes at ports introduced while decomposing incident faces."""
    from .material_arrangement import _parameters
    by_member = {}
    values = [set(axis.split_parameters) for axis in axes]
    for index, axis in enumerate(axes):
        for member in axis.member_ids:
            by_member.setdefault(member, []).append(index)
    for arrangement in arrangements:
        for path in arrangement.paths:
            indices = sorted({index for member in path.member_ids
                              for index in by_member.get(member, ())})
            if not indices:
                continue
            for parameter in (0., 1.):
                point = path.curve.evaluate(parameter)
                for index in indices:
                    check()
                    axis = axes[index]
                    values[index].update(point_parameters(
                        axis.curve, point, tolerance=axis.world_tolerance))
    return tuple(replace(axis, split_parameters=_parameters(
        values[index], axis.world_tolerance, axis.curve))
        for index, axis in enumerate(axes))


def _domain_bounds(domain):
    boxes = [path.curve.bounds() for loop in domain.boundaries for path in loop]
    return np.min([box[0] for box in boxes], axis=0), np.max([box[1] for box in boxes], axis=0)


def _coons_box(surface):
    """A box that holds a sampled Coons surface: the bilinear surface of its corners, and at each point at most the
    largest distance of the one pair of sides from their chords plus that of the other pair."""
    a, b, c, d = corners = np.array((surface.bottom[0], surface.bottom[-1], surface.top[-1], surface.top[0]))
    def off(side, start, end):         # the ends of left and right may be a rounding away from these corners
        return np.max(np.abs(side-np.linspace(start, end, len(side))), axis=0)
    reach = (np.maximum(off(surface.bottom, a, b), off(surface.top, d, c))
             + np.maximum(off(surface.left, a, d), off(surface.right, b, c)))
    return np.min(corners, axis=0)-reach, np.max(corners, axis=0)+reach


class CoplanarEdgeJoin(str, Enum):
    """Typed verdict of the near-coplanar edge rule (owner decision 12, docs/coplanar-edge-joined.md)."""

    EDGE_JOINED = "coplanar_edge_joined"
    NO_SHARED_EDGE = "near_coplanar_without_shared_edge"
    OUTSIDE_FACE_TOLERANCE = "near_coplanar_outside_face_tolerance"
    UNBOUNDED_BOUNDARY = "near_coplanar_boundary_not_bounded"
    SCALE_ABOVE_ABSOLUTE_TOLERANCE = "near_coplanar_scale_above_absolute_tolerance"
    TRACE_OFF_BOUNDARY = "near_coplanar_trace_off_boundary"
    COORDINATES_ABOVE_FENCE = "near_coplanar_coordinates_above_fence"
    OVERLAP_UNRESOLVED = "near_coplanar_overlap_unresolved"
    SHARED_EDGE_NOT_IDENTICAL = "near_coplanar_shared_edge_not_identical"
    CONTACT_OFF_SHARED_EDGE = "near_coplanar_contact_off_shared_edge"
    SEGMENT_SHORTER_THAN_ZONE = "near_coplanar_segment_shorter_than_zone"
    ANGLE_OUTSIDE_BAND = "near_coplanar_angle_outside_band"
    ANGLE_BELOW_BAND = "near_coplanar_angle_below_band"
    LOOPS_INVALID_IN_PROJECTION = "near_coplanar_loops_invalid_in_projection"
    SAME_SIDE_OF_SHARED_EDGE = "near_coplanar_same_side_of_shared_edge"


def _sqrt_up(value):
    """A float >= sqrt(value) for a non-negative Fraction (correctly rounded steps, each rounded outward)."""
    square = float(value)
    if square < value:
        square = math.nextafter(square, math.inf)
    return math.nextafter(math.sqrt(square), math.inf)


def _plane_distance_bound(curve, plane):
    """A float upper bound of the distance from EVERY point of ``curve`` (any parameter sub-range) to the
    exact plane of the ``Plane`` record (normal = exact u x v of its stored axes), or None for a curve family
    without a proven bound. Distances are computed exactly (rationals) and rounded outward.

    LinePath: the distance is affine along the segment, so the endpoints give the maximum.
    EllipticArc: ``d(c) + (N.u) cos t + (N.v) sin t`` over |N| is bounded by ``|d(c)| + hypot(N.u, N.v)/|N|``.
    BezierPath and NurbsCurve (positive weights, enforced by NurbsCurve): the curve lies in the convex hull
    of its control points, so the largest control distance bounds it.
    """
    from .exact_predicates import exact_dot, exact_vector
    from .nurbs import NurbsCurve
    from .planar_exact import ExactPlane
    extra = []
    if isinstance(curve, LinePath):
        points = (curve.start, curve.end)
    elif isinstance(curve, EllipticArc):
        points = (curve.center,)
        extra = (curve.u_vector, curve.v_vector)
    elif isinstance(curve, (BezierPath, NurbsCurve)):
        points = tuple(curve.controls)
        if getattr(curve, "weights", None) is not None and min(curve.weights) <= 0.:
            return None
    else:
        return None
    if not points or any(len(point) != 3 for point in (*points, *extra)):
        return None
    try:
        exact_plane = ExactPlane.from_plane(plane)
        normal, offset = exact_plane.normal, exact_plane.offset()
        scale = exact_dot(normal, normal)
        distances = [_sqrt_up((exact_dot(normal, exact_vector(point)) - offset) ** 2 / scale) for point in points]
        bound = max(distances)
        if extra:
            bound = math.nextafter(bound + _sqrt_up(sum(exact_dot(normal, exact_vector(vector)) ** 2
                                                        for vector in extra) / scale), math.inf)
    except (GeometryError, TypeError, ValueError, OverflowError):
        return None
    return bound if math.isfinite(bound) else None


def _domain_plane_distance_bound(domain, plane, check):
    bounds = []
    for loop in domain.boundaries:
        for path in loop:
            check()
            bounds.append(_plane_distance_bound(path.curve, plane))
    if not bounds or any(value is None for value in bounds):
        return None
    return max(bounds)


#: Owner decisions 12a/22: the edge-joined rule applies to faces whose extent (bounding-box diagonal) is at most
#: this, and refuses ``near_coplanar_scale_above_absolute_tolerance`` above.
EDGE_JOINED_MAX_EXTENT = 1000.
#: Owner decisions 18/22 (absolute-coordinate fence): every stored coordinate of both faces' trims is below this in
#: magnitude (strict), else ``near_coplanar_coordinates_above_fence``. The zone contract decides nothing on floats,
#: so the fence is kept only to keep the accepted scope unchanged (decision 22).
EDGE_JOINED_MAX_COORDINATE = 2.**16
#: Owner decision 21: zone radius r = c*t around each end of a shared edge (zone contract, decision 20).
EDGE_JOINED_ZONE = 4.
#: The band's upper sine, sqrt(eps) = 2^-26, applied to the EXACT stored planes (Codex z1 M3): the float predicate's
#: diagnostic alone can enter the band with an exact sine above it.
EDGE_JOINED_MAX_SINE = 2.**-26


def _domain_extent(domain):
    low, high = _domain_bounds(domain)
    return float(np.linalg.norm(np.asarray(high, float) - np.asarray(low, float)))


class _ExactStoredPlane:
    """The exact plane of a stored ``Plane`` record (normal = exact u x v of its stored axes, as in the
    coplanarity certificate) with exact orthogonal projection and an exact affine 2D chart (drop the largest
    normal component; a bijection of the plane, so parity and order are preserved; distances are always
    measured in world units on the plane, never in this chart)."""

    def __init__(self, plane):
        from .planar_exact import ExactPlane
        exact = ExactPlane.from_plane(plane)
        self.normal, self.offset = tuple(exact.normal), exact.offset()
        self.scale = sum(n*n for n in self.normal)
        self.drop = max(range(3), key=lambda k: abs(self.normal[k]))
        if self.normal[self.drop] == 0:
            raise GeometryError(f"ill_conditioned_plane_plane; {CoplanarEdgeJoin.OVERLAP_UNRESOLVED.value}")
        self._memo = {}

    def project(self, point):
        """Exact orthogonal projection of a float point (memoized)."""
        from fractions import Fraction
        key = tuple(float(x) for x in point)
        if key not in self._memo:
            p = [Fraction(x) for x in key]
            step = (sum(n*x for n, x in zip(self.normal, p)) - self.offset) / self.scale
            self._memo[key] = tuple(x - step*n for x, n in zip(p, self.normal))
        return self._memo[key]

    def chart(self, point):
        return tuple(point[k] for k in range(3) if k != self.drop)


def _segment_distance_squared_exact(point, start, end):
    """Exact squared world distance from a rational point to the closed rational segment ``start``-``end``."""
    from fractions import Fraction
    d, s = [point[k]-start[k] for k in range(3)], [end[k]-start[k] for k in range(3)]
    length = sum(x*x for x in s)
    t = Fraction(0) if length == 0 else min(max(sum(d[k]*s[k] for k in range(3)) / length, Fraction(0)), Fraction(1))
    return sum((d[k]-t*s[k])**2 for k in range(3))


def _parity_inside(chart_point, chart_segments):
    """Exact even-odd membership of a 2D rational point not on any segment (the caller certified a positive
    world clearance), by the half-open upward-ray crossing rule on exact rationals."""
    x, y = chart_point
    inside = False
    for (ax, ay), (bx, by) in chart_segments:
        if (ay > y) != (by > y):
            if ax + (y - ay)*(bx - ax)/(by - ay) > x:
                inside = not inside
    return inside


def _segments_distance_squared_exact(a0, a1, b0, b1, plane):
    """Exact squared world distance between two closed rational segments on ``plane`` (an ``_ExactStoredPlane``):
    0 when they meet (exact orientation signs in the plane's affine chart, which preserves incidence), else the
    smallest of the four end-point distances (the minimum of two disjoint coplanar segments is at an end)."""
    p, q, r, w = (plane.chart(x) for x in (a0, a1, b0, b1))

    def orient(u, v, x):
        value = (v[0] - u[0])*(x[1] - u[1]) - (v[1] - u[1])*(x[0] - u[0])
        return (value > 0) - (value < 0)

    def within(u, v, x):
        return min(u[0], v[0]) <= x[0] <= max(u[0], v[0]) and min(u[1], v[1]) <= x[1] <= max(u[1], v[1])

    o1, o2, o3, o4 = orient(p, q, r), orient(p, q, w), orient(r, w, p), orient(r, w, q)
    if (o1*o2 < 0 and o3*o4 < 0) or any(o == 0 and within(u, v, x) for o, u, v, x in (
            (o1, p, q, r), (o2, p, q, w), (o3, r, w, p), (o4, r, w, q))):
        return 0
    return min(_segment_distance_squared_exact(a0, b0, b1), _segment_distance_squared_exact(a1, b0, b1),
               _segment_distance_squared_exact(b0, a0, a1), _segment_distance_squared_exact(b1, a0, a1))


def _sqrt_up_exact(value, bits=64):
    """A rational >= sqrt(value) within a relative 2^-bits, for a non-negative Fraction (integer square root of
    the scaled numerator times denominator, rounded up; exact at any magnitude, subnormal included)."""
    from fractions import Fraction
    value = Fraction(value)
    if value == 0:
        return Fraction(0)
    scaled = value.numerator*value.denominator << (2*bits)
    root = math.isqrt(scaled)
    root += root*root < scaled
    return Fraction(root, value.denominator << bits)


def _zone_point(vertex, other, r2):
    """The exact rational point of vertex-other at distance in [r, r (1 + 2^-60)] from ``vertex`` (r = sqrt(r2)),
    or the midpoint when the segment is exactly 2r long; None when the segment is shorter than 2r."""
    from fractions import Fraction
    length2 = sum((y - x)**2 for x, y in zip(vertex, other))
    s = _sqrt_up_exact(r2/length2)
    if s > Fraction(1, 2):
        if length2 < 4*r2:
            return None
        s = Fraction(1, 2)
    return tuple(x + s*(y - x) for x, y in zip(vertex, other))


def _stored_plane_sine2(first, second):
    """Exact squared sine of the angle between two stored planes (exact normals u x v of their stored axes)."""
    n, m = _ExactStoredPlane(first).normal, _ExactStoredPlane(second).normal
    cross = (n[1]*m[2] - n[2]*m[1], n[2]*m[0] - n[0]*m[2], n[0]*m[1] - n[1]*m[0])
    return sum(x*x for x in cross) / (sum(x*x for x in n)*sum(x*x for x in m))


def _projected_loops_valid(loops, plane, check):
    """Each face's loops, projected onto P, are simple, pairwise disjoint, the holes (loops after the first)
    strictly inside the outer loop and outside one another, and no loop has zero area (decision 23)."""
    segments = [(index, position, p, q) for index, loop in enumerate(loops) for position, (_, p, q) in enumerate(loop)]
    for i, (li, pi, p0, p1) in enumerate(segments):
        check()
        for lj, pj, q0, q1 in segments[i + 1:]:
            size = len(loops[li])
            adjacent = li == lj and (pj - pi) % size in (1, size - 1)
            if adjacent:
                # Consecutive segments meet only in their common vertex: neither far end lies on the other.
                common = {p0, p1} & {q0, q1}
                if len(common) != 1:
                    return False
                x = p1 if p0 in common else p0
                y = q1 if q0 in common else q0
                if (_segment_distance_squared_exact(x, q0, q1) == 0
                        or _segment_distance_squared_exact(y, p0, p1) == 0):
                    return False
            elif _segments_distance_squared_exact(p0, p1, q0, q1, plane) == 0:
                return False
    charts = [[(plane.chart(p), plane.chart(q)) for _, p, q in loop] for loop in loops]
    for loop in charts:
        check()
        points = [p for p, _ in loop]
        if sum(p[0]*q[1] - q[0]*p[1] for p, q in zip(points, points[1:] + points[:1])) == 0:
            return False
    for index in range(1, len(loops)):
        check()
        vertex = charts[index][0][0]
        if not _parity_inside(vertex, charts[0]) or any(
                _parity_inside(vertex, charts[other]) for other in range(1, len(loops)) if other != index):
            return False
    return True


def _edge_joined_zones(first, second, tolerance, model, provenance, check):
    """Traces of an edge-joined pair by the zone contract (owner decisions 20-22, docs/coplanar-edge-joined.md
    "Zone contract"). Every decision is exact on the exact projections of the STORED model vertex doubles behind
    each boundary path onto the first face's stored exact plane P; projection onto P is 1-Lipschitz, so a projected
    distance > t is a world distance > t. Each path must be its model loop's use of a straight model edge.

    1. The shared edges S (model edges both faces use; the same stored segment by identity) are each used once per
       face. Z = their model vertices, r = EDGE_JOINED_ZONE * t.
    2. For each segment pair (a of A, b of B), except a shared edge with itself: with no common model vertex in Z the
       segments are more than t apart; for each common end point V in Z, a point of a at distance >= r from V (at
       parameter <= 1/2 from V, else refused) is more than t from b, and the same with a and b swapped. The
       distance to b is convex along a, so a's contact with b is an interval from V ending before that point.
    3. On each shared edge the two faces' material lies on opposite sides.
    4. The midpoint of every non-shared segment lies outside the other face (exact even-odd parity; by 2 it is
       more than t from the other boundary).
    Then the interiors are disjoint and the boundaries meet only in S (proof in the doc). S is emitted (same-sheet
    decomposition seams suppressed, as ``_coplanar_traces`` does); anything else refuses typed."""
    from fractions import Fraction
    from .intersections import _sheet_ids_for_face

    def refuse(verdict):
        return GeometryError(f"ill_conditioned_plane_plane; {verdict.value}")
    domains = (first, second)
    if not all(type(path.curve) is LinePath for domain in domains for loop in domain.boundaries for path in loop):
        raise refuse(CoplanarEdgeJoin.OVERLAP_UNRESOLVED)
    # The rule reads the stored model topology and vertex doubles behind each domain path (the domain's reversed
    # paths are re-evaluated curves, up to an ulp off the stored vertex). Each path must be its model loop's use of a
    # straight model edge, in the same order; loops close by vertex identity; no edge has equal end vertices.
    from .curves import Straight
    uses = []
    drift2 = Fraction(0)
    for domain in domains:
        face = model.faces[domain.face_id]
        model_loops = (face.loop, *face.holes)
        if len(model_loops) != len(domain.boundaries):
            raise refuse(CoplanarEdgeJoin.OVERLAP_UNRESOLVED)
        face_uses = []
        for model_loop, loop in zip(model_loops, domain.boundaries):
            if len(model_loop) != len(loop) or any(
                    path.source_edge != use.edge or not isinstance(model.edges[use.edge].curve, Straight)
                    for use, path in zip(model_loop, loop)):
                raise refuse(CoplanarEdgeJoin.OVERLAP_UNRESOLVED)
            ends = [(model.oriented_start_vertex(use), model.oriented_end_vertex(use)) for use in model_loop]
            if any(start == end for start, end in ends) or any(
                    ends[index][1] != ends[(index + 1) % len(ends)][0] for index in range(len(ends))):
                raise refuse(CoplanarEdgeJoin.OVERLAP_UNRESOLVED)
            face_uses.append([(path, use.edge, start, end) for path, use, (start, end) in zip(loop, model_loop, ends)])
        uses.append(face_uses)
        # Codex z1 M2 / z3 M1: the domain paths the planner arranges lie up to an ulp off the stored vertices (a
        # reversed path is re-evaluated). The largest offset is measured exactly and enters the separation margin
        # (decision 23); more than t/8 refuses typed.
        for loop in face_uses:
            for path, _, start, end in loop:
                check()
                for point, vertex in ((path.curve.start, start), (path.curve.end, end)):
                    drift2 = max(drift2, sum((Fraction(float(x)) - Fraction(float(y)))**2
                                             for x, y in zip(point, model.vertex_position(vertex))))
    if drift2 > (Fraction(float(tolerance))/8)**2:
        raise refuse(CoplanarEdgeJoin.OVERLAP_UNRESOLVED)
    vertices = {vertex for face in uses for loop in face for _, _, start, end in loop for vertex in (start, end)}
    position = {vertex: tuple(float(x) for x in model.vertex_position(vertex)) for vertex in vertices}
    if not max(abs(x) for point in position.values() for x in point) < EDGE_JOINED_MAX_COORDINATE:
        raise refuse(CoplanarEdgeJoin.COORDINATES_ABOVE_FENCE)
    edge_sets = [{edge for loop in face for _, edge, _, _ in loop} for face in uses]
    shared = edge_sets[0] & edge_sets[1]
    shared_uses = {}
    for edge in shared:
        check()
        # The same model edge in both faces: one stored LinePath by construction (identity, not geometry).
        found = [[item for loop in face for item in loop if item[1] == edge] for face in uses]
        if any(len(item) != 1 for item in found):
            raise refuse(CoplanarEdgeJoin.SHARED_EDGE_NOT_IDENTICAL)
        shared_uses[edge] = (found[0][0], found[1][0])

    plane = _ExactStoredPlane(first.support)
    t = Fraction(float(tolerance))
    r2 = Fraction(EDGE_JOINED_ZONE)**2*t*t
    # Decision 23 (full margin; Codex z2 M, z3 M1): rule 2 separates the projected stored geometry by more than
    #   t + sigma (t + d) + 2 d,
    # d the measured drift (bounded exactly from above). The arranged geometry (domain paths) is within d of the
    # stored vertices on each face (2 d between faces); the material (B's trims projected onto B's own plane) is
    # within sigma * (distance to that plane <= t + d, the admission bound read the domain curves) of the stored
    # projection, sigma >= the exact sine (gate in _pair_paths_exact). A's material is exactly its projection.
    sigma, drift = Fraction(EDGE_JOINED_MAX_SINE), _sqrt_up_exact(drift2)
    separation2 = (t + sigma*(t + drift) + 2*drift)**2
    exact = {vertex: plane.project(point) for vertex, point in position.items()}
    loops = [[[(path, exact[start], exact[end]) for path, _, start, end in loop] for loop in face] for face in uses]
    if not all(_projected_loops_valid(face, plane, check) for face in loops):
        raise refuse(CoplanarEdgeJoin.LOOPS_INVALID_IN_PROJECTION)
    segments = [[item for loop in face for item in loop] for face in uses]
    zone = {vertex for edge in shared for vertex in shared_uses[edge][0][2:]}

    def zone_point(vertex, other):
        point = _zone_point(vertex, other, r2)
        if point is None:
            raise refuse(CoplanarEdgeJoin.SEGMENT_SHORTER_THAN_ZONE)
        return point

    for _, a_edge, a0, a1 in segments[0]:
        check()
        for _, b_edge, b0, b1 in segments[1]:
            if a_edge == b_edge:
                continue
            # A common end point is a common model VERTEX of a shared edge (identity); equal positions of distinct
            # vertices are not common and so must be more than t apart (they are not: refused).
            common = [vertex for vertex in (a0, a1) if vertex in zone and vertex in (b0, b1)]
            if not common:
                if _segments_distance_squared_exact(exact[a0], exact[a1], exact[b0], exact[b1], plane) <= separation2:
                    raise refuse(CoplanarEdgeJoin.CONTACT_OFF_SHARED_EDGE)
                continue
            for vertex in common:
                for (p0, p1), (q0, q1) in (((a0, a1), (b0, b1)), ((b0, b1), (a0, a1))):
                    point = zone_point(exact[vertex], exact[p1 if p0 == vertex else p0])
                    if _segment_distance_squared_exact(point, exact[q0], exact[q1]) <= separation2:
                        raise refuse(CoplanarEdgeJoin.CONTACT_OFF_SHARED_EDGE)

    def area(loop):
        points = [plane.chart(start) for _, start, _ in loop]
        return sum(p[0]*q[1] - q[0]*p[1] for p, q in zip(points, points[1:] + points[:1]))

    def material_left(face, path):
        """Whether the face's material lies left of ``path`` (its traversal direction) in the chart: left of a
        positively oriented outer loop, right of a positively oriented hole (loops valid in projection, checked
        above: the outer loop is the first, holes nested directly inside it)."""
        index, loop = next((index, loop) for index, loop in enumerate(loops[face])
                           if any(item is path for item, _, _ in loop))
        return (area(loop) > 0) == (index == 0)

    for edge, (a_use, b_use) in shared_uses.items():
        check()
        same_direction = a_use[2] == b_use[2]
        left = material_left(1, b_use[0])
        if material_left(0, a_use[0]) == (left if same_direction else not left):
            raise refuse(CoplanarEdgeJoin.SAME_SIDE_OF_SHARED_EDGE)

    for face in (0, 1):
        charts = [(plane.chart(exact[p]), plane.chart(exact[q])) for _, _, p, q in segments[1 - face]]
        for _, edge, p, q in segments[face]:
            check()
            if edge in shared:
                continue
            middle = tuple((x + y)/2 for x, y in zip(exact[p], exact[q]))
            if _parity_inside(plane.chart(middle), charts):
                raise GeometryError("positive-area overlap requires an explicit ownership policy")

    same_sheet = bool(set(_sheet_ids_for_face(model, first.face_id)) &
                      set(_sheet_ids_for_face(model, second.face_id)))
    result = []
    for edge, (a_use, b_use) in sorted(shared_uses.items()):
        if same_sheet and a_use[0].decomposition and b_use[0].decomposition:
            continue
        # The model edge's own stored segment (its stored vertex doubles).
        result.append(LinePath(position[model.edges[edge].start], position[model.edges[edge].end]))
        provenance.append(edge)
    return tuple(result)


def _near_coplanar_edge_join(first, second, strict_tolerance, check):
    """Decide a plane-plane pair the support predicate called ill-conditioned (docs/coplanar-edge-joined.md).

    EDGE_JOINED needs BOTH: (1) a topological edge used by both faces' boundaries (source edge identity,
    never geometric proximity) and (2) a certificate that every material point of each face lies within
    ``strict_tolerance`` (the strictest owning-face arrangement tolerance) of the OTHER face's plane. A material
    point x of a face lies on its own plane P, in the region bounded by the projection onto P of its boundary
    curves; the distance to the other plane Q is affine on P, so its maximum over the region is reached on the
    projected boundary, and for a boundary point p, |d_Q(proj_P p)| <= |d_Q(p)| + |d_P(p)|.
    """
    edges = {path.source_edge for loop in first.boundaries for path in loop if path.source_edge is not None}
    if not edges & {path.source_edge for loop in second.boundaries for path in loop}:
        return CoplanarEdgeJoin.NO_SHARED_EDGE
    for domain, other in ((first, second), (second, first)):
        off_other = _domain_plane_distance_bound(domain, other.support, check)
        off_own = _domain_plane_distance_bound(domain, domain.support, check)
        if off_other is None or off_own is None:
            return CoplanarEdgeJoin.UNBOUNDED_BOUNDARY
        if not off_other + off_own <= strict_tolerance:
            return CoplanarEdgeJoin.OUTSIDE_FACE_TOLERANCE
    return CoplanarEdgeJoin.EDGE_JOINED


def _point_segment_distance_squared(point, start, end):
    """Exact (rational) squared distance from ``point`` to the closed segment ``start``-``end``."""
    from fractions import Fraction
    p, a, b = ([Fraction(float(x)) for x in value] for value in (point, start, end))
    d, s = [p[k]-a[k] for k in range(3)], [b[k]-a[k] for k in range(3)]
    length = sum(x*x for x in s)
    t = Fraction(0) if length == 0 else min(max(sum(d[k]*s[k] for k in range(3)) / length, Fraction(0)), Fraction(1))
    return sum((d[k]-t*s[k])**2 for k in range(3))


def _certify_edge_joined_traces(traces, provenance, first, second, strict_tolerance, check):
    """Owner decision 12, option A: every emitted trace lies within ``strict_tolerance`` of BOTH faces' stored
    boundaries, or the pair refuses (typed). A trace cut from a source path whose model edge both faces use lies
    exactly on both boundaries. Any other trace must be a LinePath with both endpoints within the tolerance of
    ONE stored LinePath boundary path of each face (exact distances); the distance to a segment is convex, so
    the endpoints certify the whole trace. Anything else is not certified."""
    from fractions import Fraction
    shared = ({path.source_edge for loop in first.boundaries for path in loop if path.source_edge is not None}
              & {path.source_edge for loop in second.boundaries for path in loop})
    limit = Fraction(float(strict_tolerance)) ** 2

    def on_boundary(trace, domain):
        return any(isinstance(path.curve, LinePath) and all(
            _point_segment_distance_squared(point, path.curve.start, path.curve.end) <= limit
            for point in (trace.start, trace.end)) for loop in domain.boundaries for path in loop)

    for trace, edge in zip(traces, provenance, strict=True):
        check()
        if edge is not None and edge in shared:
            continue
        if not (isinstance(trace, LinePath) and on_boundary(trace, first) and on_boundary(trace, second)):
            raise GeometryError(f"ill_conditioned_plane_plane; {CoplanarEdgeJoin.TRACE_OFF_BOUNDARY.value}")


def _on_one_sheet(model, first, second):
    """Whether two faces are uses of one sheet. A stored pair step knows it (``intersection_reuse._PairModel``)."""
    from .intersection_reuse import _PairModel
    if type(model) is _PairModel:
        return model.one_sheet
    from .intersections import _sheet_ids_for_face
    return bool(set(_sheet_ids_for_face(model, first.face_id)) & set(_sheet_ids_for_face(model, second.face_id)))


def _coplanar_traces(first, second, tolerance, check, model):
    same_sheet = _on_one_sheet(model, first, second)
    shared_seams = {path.source_edge: path.curve for loop in first.boundaries for path in loop
                    if path.decomposition and path.source_edge is not None} if same_sheet else {}
    shared_seams = {path.source_edge: shared_seams[path.source_edge]
                    for loop in second.boundaries for path in loop
                    if path.decomposition and path.source_edge in shared_seams}
    def physical(curve):
        # Source edge identity proves shared topology, not just common Sheet
        # ownership. For affine paths, endpoint containment certifies the
        # complete interval; other curve families remain conservatively kept.
        return not (isinstance(curve, LinePath) and any(
            isinstance(seam, LinePath) and
            all(point_parameters(seam, point, tolerance=tolerance)
                for point in (curve.start, curve.end))
            for seam in shared_seams.values()))
    if isinstance(first.support, Plane) and isinstance(second.support, Plane) and all(
        isinstance(path.curve, LinePath) for domain in (first, second)
        for loop in domain.boundaries for path in loop):
        # The established polygon predicate is exact for straight trim
        # segments. Reuse its robust point/interval/area distinction; no
        # sampled curved boundary enters this backend.
        from .intersections import _query_planar_faces
        result = _query_planar_faces(model, model.handle("face", first.face_id),
                                    model.handle("face", second.face_id), first.support, second.support)
        if not result.classified:
            raise GeometryError("; ".join(result.diagnostics))
        if result.dimension is IntersectionDimension.REGION:
            raise GeometryError("positive-area overlap requires an explicit ownership policy")
        if result.dimension is not IntersectionDimension.CURVE:
            return ()
        return tuple(LinePath(component.witnesses[0], component.witnesses[-1])
                     for component in result.components if len(component.witnesses) >= 2
                     and physical(LinePath(component.witnesses[0], component.witnesses[-1])))
    # Partition original material by the other domain's complete boundary.
    # Classify cells in both domains; positive-area ownership stays explicit.
    owners = (first.face_id,second.face_id)
    from .r4_trim_membership import trim_membership_enabled
    if r3_source_stations.enabled() and trim_membership_enabled():
        from .r4_retained_caps import retained_plane_overlay
        traces,reused = retained_plane_overlay(model,first,second,owners,same_sheet)
    else:
        traces = tuple(ArrangementPath(path.curve,owners=owners) for loop in second.boundaries for path in loop)
        reused = set()
    arranged = arrange_material(first, traces, tolerance=tolerance, cancellation_check=lambda: (check() or False))
    for cell in arranged.cells:
        index, forward = cell.outer[0]
        path = arranged.paths[index]
        curve = path.curve if forward else path.curve.subcurve(1., 0.)
        uv = first.uv(curve, .5)
        tangent = first.tangent(curve, .5)
        point = first.support.evaluate(*first.left_probe(uv, tangent, 2*tolerance))
        probe = LinePath(tuple(point), tuple(point))
        if second.contains(probe, .5, tolerance, boundary=False):
            raise GeometryError("positive-area overlap requires an explicit ownership policy")
    # Only common boundary intervals remain. Retain each exact interval in
    # both material domains; point-only contact is not an implicit weld.
    result = []
    for loop in first.boundaries:
        for path in loop:
            if path.source_edge in reused:
                continue
            for part in _clip(second, path.curve, tolerance, check):
                if any(point_parameters(boundary.curve, part.evaluate(.5), tolerance=tolerance)
                       for boundary_loop in second.boundaries for boundary in boundary_loop):
                    result.append(part)
    return tuple(curve for curve in result if physical(curve))


def _rectangular_cylinder(domain, tolerance):
    """Prove a native rectangle from analytic boundary definitions."""
    if not isinstance(domain.support, Cylinder) or len(domain.boundaries) != 1:
        return False
    support = domain.support
    import collections
    import itertools
    from fractions import Fraction
    from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot, exact_vector
    from .r4_angular_loop import station_uv
    from .r4_angular_patch import certified_support_patch_frame
    from .r4_trim_membership import TrimMembershipRefusal

    bound = exact(tolerance)
    bound_squared = bound**2

    def refuse(reason):
        raise TrimMembershipRefusal(domain.face_id, "rectangle_side", reason)

    # Owner decision 22 (2026-12-09): a cap or ruling is on a rectangle side only if its exact distance to that side
    # (the cap circle, the ruling line) is within the tolerance; radius, centre, tilt and direction errors are not
    # checked one by one (they added up). Distances are computed in the stored chart's local frame (the support is
    # x^2 + y^2 = R^2 there, the caps z = 0 and z = height, the side rulings at the start and end angles) and carried
    # to world length by the stored frame's metric: |F x|^2 lies within (1 -+ metric)|x|^2 (Gershgorin bound of the
    # Gram matrix of the stored radial, transverse and axis vectors; 0 for an exact rotation).
    # Curve kinds (coordinator decision, 2026-12-09, as main): a cap side is an elliptic arc and a side ruling a
    # straight line. A straight chord within the tolerance of a cap circle is judged as a ruling only, so it is not
    # a cap: the boundary is not a native rectangle (False), even where the distance contract alone would admit it.
    frame, inverse = certified_support_patch_frame(support, entities=(domain.face_id,))
    metric = max(sum(abs(exact_dot(a, b)-(i == j)) for j, b in enumerate(frame)) for i, a in enumerate(frame))
    if metric >= Fraction(1, 2):
        refuse("the support frame is not metric")
    origin = exact_vector(support.origin)
    if not all(math.isfinite(value) for value in (support.radius, support.height, support.start_angle,
                                                    support.sweep_angle)):
        refuse("the support is not finite")
    radius, height = exact(support.radius), exact(support.height)
    if radius <= 0 or height == 0 or exact(support.sweep_angle) == 0:
        refuse("the support is degenerate")

    def local_vector(vector):
        return tuple(exact_dot(vector, row) for row in inverse)

    def local_point(point):
        return local_vector([a-b for a, b in zip(exact_vector(point), origin)])

    def accepted(squared_distance):
        """A local squared distance whose world length is certified within the tolerance."""
        return (1+metric)*squared_distance <= bound_squared

    def rejected(squared_distance):
        """A local squared distance whose world length is certified beyond the tolerance."""
        return (1-metric)*squared_distance > bound_squared

    def root(value, bits=320):
        """Rational lo <= sqrt(value) <= hi."""
        if value <= 0:
            return Fraction(0), Fraction(0)
        shift = max(0, bits-(value.numerator.bit_length()-value.denominator.bit_length())//2)
        floor = math.isqrt((value.numerator << 2*shift)//value.denominator)
        low = Fraction(floor, 1 << shift)
        return low, (low if low*low == value else Fraction(floor+1, 1 << shift))

    def scaled(box, factor):
        return Box(min(box.lo*factor, box.hi*factor), max(box.lo*factor, box.hi*factor))

    def shifted(box, value):
        return Box(box.lo+value, box.hi+value)

    def plus(first, second):
        return Box(first.lo+second.lo, first.hi+second.hi)

    def magnitude(box):
        """(min, max) of |x| over ``box``."""
        return (Fraction(0) if box.lo <= 0 <= box.hi else min(abs(box.lo), abs(box.hi))), max(abs(box.lo), abs(box.hi))

    def sincos(angle):
        """Enclosures of (sin, cos) of an exact angle, at increasing precision; empty when none is certified."""
        for level in range(1, L_MAX+1):
            try:
                yield Canonical(level).sincos(angle)
            except _BudgetExhausted:
                continue

    def cap_distance(arc, first, sweep, z0):
        """True/False/None: every point of the arc (parameter angles first .. first + sweep) is within the tolerance
        of the cap circle z = z0 / a point of it is certified beyond / undecided.

        Over the whole circle of the arc's basis the axial offset is at most |c_z - z0| + |(u_z, v_z)| and the
        distance from the axis lies within sqrt(lmin) - |c_xy| .. sqrt(lmax) + |c_xy| (lmin, lmax the eigenvalues
        of the Gram matrix of the planar parts of u, v): beyond the tolerance everywhere is a definite False. On the
        arc's own range (Codex review of decision 22: a whole-circle acceptance and three rejection stations made
        partial caps depend on how they were split) the distance is bisected: at a piece's midpoint it is enclosed
        exactly (interval sine and cosine), and over the piece it moves by at most rate * half-width, where rate
        bounds |d/dtheta| of the axial offset (|(u_z, v_z)|) and of the distance from the axis
        (|q.q'|/|q| <= (|(c.u, c.v)| + |(u.v, (|v|^2 - |u|^2)/2)|)/sqrt(lmin) - |c_xy|, planar parts). A midpoint
        beyond the tolerance is a definite False; undecided pieces are halved within a budget, then None.
        True also needs the arc's circle to be near-circular (its whole circle within R/16 of radius R): the chart
        copy test below derives the azimuth from the parameter sweep."""
        (cx, cy, cz), (ux, uy, uz), (vx, vy, vz) = arc
        offset = abs(cz-z0)
        swing_squared = uz*uz+vz*vz
        _, swing = root(swing_squared)
        a, b, d = ux*ux+uy*uy, ux*vx+uy*vy, vx*vx+vy*vy
        _, split = root((a-d)**2+4*b*b)
        _, widest = root((a+d+split)/2)
        narrowest, _ = root(max(Fraction(0), (a+d-split)/2))
        _, off_axis = root(cx*cx+cy*cy)
        near, far = max(Fraction(0), narrowest-off_axis), widest+off_axis
        circular = 16*max(radius-near, far-radius) <= radius
        if rejected(max(Fraction(0), offset-swing)**2+max(Fraction(0), near-radius, radius-far)**2):
            return False, circular
        if circular and accepted((offset+swing)**2+max(radius-near, far-radius)**2):
            return True, circular   # the whole circle is within the tolerance (the ordinary case: one evaluation)
        rate = None
        if near > 0:
            _, centre_rate = root((cx*ux+cy*uy)**2+(cx*vx+cy*vy)**2)
            _, shape_rate = root(b*b+((d-a)/2)**2)
            _, rate = root(swing_squared+((centre_rate+shape_rate)/near)**2)
        # Breadth first (Codex review of decision 22, round 2: depth first spent the budget next to a point at
        # exactly the tolerance before visiting a violating half).
        pieces, budget = collections.deque([tuple(sorted((first, first+sweep)))]), 256
        while pieces:
            low, high = pieces.popleft()
            budget -= 1
            if budget < 0:
                return None, circular
            middle, half = (low+high)/2, (high-low)/2
            # The first certified enclosure of (sin, cos) is used; a finer one would not decide what halving cannot.
            for sine, cosine in itertools.islice(sincos(middle), 1):
                x, y, z = (plus(shifted(scaled(cosine, p), c), scaled(sine, q))
                           for c, p, q in ((cx, ux, vx), (cy, uy, vy), (cz, uz, vz)))
                (x_low, x_high), (y_low, y_high) = magnitude(x), magnitude(y)
                inner, _ = root(x_low**2+y_low**2)
                _, outer = root(x_high**2+y_high**2)
                axial_low, axial_high = magnitude(shifted(z, -z0))
                if rejected(axial_low**2+max(Fraction(0), inner-radius, radius-outer)**2):
                    return False, circular
                _, distance = root(axial_high**2+max(radius-inner, outer-radius)**2)
                if rate is not None and accepted((distance+rate*half)**2):
                    break
            else:
                pieces += [(low, middle), (middle, high)]
        return (True if circular else None), circular

    def line_distance(point, angle):
        """True/False/None: the local point is within / certified beyond / undecided the tolerance of the side line
        at ``angle`` (the support ruling through (R cos, R sin, *)); a straight ruling's distance to a line is convex,
        so its two ends decide."""
        x, y, _ = point
        for sine, cosine in sincos(angle):
            low_x, high_x = magnitude(Box(x-radius*cosine.hi, x-radius*cosine.lo))
            low_y, high_y = magnitude(Box(y-radius*sine.hi, y-radius*sine.lo))
            if accepted(high_x**2+high_y**2):
                return True
            if rejected(low_x**2+low_y**2):
                return False
        return None

    def all_true(verdicts):
        verdicts = list(verdicts)
        return False if False in verdicts else (True if all(verdicts) else None)

    start_angle = exact(support.start_angle)
    side_angles = (start_angle, start_angle+exact(support.sweep_angle))
    # Coverage along a side in chart units: 1 chart u is an arc of length R*|sweep| on the cap circle, 1 chart v is the
    # height on a ruling (local metric). A length within the tolerance in world units is a chart length within
    # tol/(L (1 + metric)); one beyond it exceeds tol/(L (1 - metric)) (sqrt(1 +- m) lies between 1 - m and 1 + m).
    side_length = {0: abs(height), 1: abs(height), 2: radius*abs(exact(support.sweep_angle)),
                   3: radius*abs(exact(support.sweep_angle))}
    limits = {side: (bound/(length*(1+metric)), bound/(length*(1-metric))) for side, length in side_length.items()}
    if any((1-metric)*length <= 2*bound for length in side_length.values()):
        # A side no longer than twice the tolerance (Codex review of decision 22, round 2: a missing seam ruling
        # and rulings crossing in the chart passed as rectangles): every point of it is within the tolerance of
        # both of its ends, so coverage cannot tell its paths apart. Typed refusal.
        refuse("a rectangle side is not longer than twice the tolerance")

    def within(box, centre, side):
        """True/False when every/no value of ``box`` lies within the tolerance of ``centre`` (chart units of
        ``side``); None when undecided."""
        inside, outside = limits[side]
        low, high = box.lo-centre, box.hi-centre
        if max(abs(low), abs(high)) <= inside:
            return True
        return False if (0 if low <= 0 <= high else min(abs(low), abs(high))) > outside else None

    full_turn = abs(support.sweep_angle) == math.tau

    def interval(first, second):
        return (Box(min(first.lo, second.lo), min(first.hi, second.hi)),
                Box(max(first.lo, second.lo), max(first.hi, second.hi)))

    def advance(first, second):
        return Box(second.lo-first.hi, second.hi-first.lo)

    def oriented(advances):
        """Whether the sides are traversed in one orientation (Codex review of decision 22, round 2: coverage
        alone admitted two full-turn caps in the same angular direction, winding 2). In the chart, a positive
        rectangle runs bottom +u, side u = 1 +v, top -u, side u = 0 -v; a full turn's two seam rulings run in
        opposite directions. True, False (certified otherwise) or None (a net advance of undetermined sign)."""
        def sign(boxes):
            total = Box(sum(box.lo for box in boxes), sum(box.hi for box in boxes))
            return 1 if total.lo > 0 else (-1 if total.hi < 0 else None)
        if full_turn:
            signs = [sign([box]) for box in advances[0]] + [sign(advances[2]), -sign(advances[3])
                                                           if sign(advances[3]) is not None else None]
            if None in signs:
                return None
            return len(advances[0]) == 2 and signs[0] == -signs[1] and signs[2] == signs[3]
        signs = [sign(advances[2]), sign(advances[1])] + [None if sign(advances[side]) is None else -sign(advances[side])
                                                          for side in (3, 0)]
        if None in signs:
            return None
        return len(set(signs)) == 1

    def judge(covered, anchored, period_ends):
        return _rectangle_side_judge(covered, anchored, period_ends, full_turn=full_turn, limits=limits,
                                     side_length=side_length, within=within, rejected=rejected, refuse=refuse)

    seam = []       # full-turn seam rulings: chart v intervals
    records = []    # other paths: (side verdicts, coordinate, interval, copy anchored, own-azimuth interval)

    for path in domain.boundaries[0]:
        curve = path.curve
        # Side verdicts (low side, high side) by exact distance (decision 22), before the chart lifts so that a
        # definite rejection stays a rejection.
        if isinstance(curve, LinePath):
            ends_local = (local_point(curve.start), local_point(curve.end))
            table = [[line_distance(point, angle) for point in ends_local] for angle in side_angles]
            sides = [all_true(row) for row in table]
            coordinate, varying = 0, 1
        elif isinstance(curve, EllipticArc):
            arc = (local_point(curve.center), local_vector(exact_vector(curve.u_vector)),
                   local_vector(exact_vector(curve.v_vector)))
            verdicts = [cap_distance(arc, exact(curve.start_angle), exact(curve.sweep_angle), z0)
                        for z0 in (Fraction(0), height)]
            sides = [verdict for verdict, _ in verdicts]
            if not verdicts[0][1] and sides != [False, False]:
                # The chart copy test below derives the arc's azimuth from its parameter sweep, which needs the
                # near-circularity premise (Codex review of decision 22, round 2: an undecided non-circular piece
                # ruled out the valid side assignment through a phantom overlap).
                refuse("a cap arc is not circular enough for its azimuth to follow its parameter")
            coordinate, varying = 1, 0
        else:
            return False
        if sides == [False, False] and not (full_turn and coordinate == 0):
            return False
        # The exact station charts of the stored support (a typed refusal where none is certified): the legacy
        # float chart snaps angles within 64 eps and cuts the circle at a rounded position. Shape checks come
        # first so a definite rejection stays a rejection.
        chart = domain._stored_angular_chart()
        start, end = (station_uv(chart, curve, t) for t in (0., 1.))
        copy_anchored = False
        if coordinate == 1:
            # An arc's two ends are lifted separately; both must be on the arc's own chart copy: the
            # difference of the lifted u equals the arc's signed sweep over the support's sweep.
            normal_sign = exact_dot(exact_cross(exact_vector(curve.u_vector), exact_vector(curve.v_vector)),
                                    exact_vector(support.axis))
            axis_radial = exact_cross(exact_vector(support.axis), exact_vector(support.radial_direction))
            handed = exact_dot(axis_radial, exact_vector(support.circumferential_direction))
            if handed == 0:
                refuse("the support's angle orientation is not exact")
            handedness = 1 if handed > 0 else -1
            if normal_sign == 0 or exact(curve.sweep_angle) == 0:
                refuse("the arc orientation is not exact")
            delta = (1 if normal_sign > 0 else -1)*handedness*exact(curve.sweep_angle)/exact(support.sweep_angle)
            shift = Box(end[0].lo-start[0].hi-delta, end[0].hi-start[0].lo-delta)
            # A copy mismatch shifts by a whole period, tau/|sweep| > 6/|sweep| chart units. An arc accepted on a
            # side has its whole circle within R/16 of the radius (cap_distance): in the local chart its centre is
            # within R/16 of the axis, its planar basis lengths within R -+ R/16 and |u.v| <= R^2/8, which moves the
            # azimuth advance from the parameter sweep by well under 1 rad, i.e. 1/|sweep| units: the half period
            # 3/|sweep| separates the two. An arc not accepted on any side gives no True below.
            # DOCUMENTED REFUSAL (owner decision 2026-12-09, a changed result vs main): a cap arc on a support whose
            # radius is below 16 tolerances has no azimuth the copy bound can vouch for; a tilted or off-centre cap
            # could cross the half period. Fail closed instead of widening the bound.
            if 16*bound > exact(support.radius):
                refuse("the tolerance is too coarse for the arc's azimuth to be defined")
            half_period = Fraction(3)/abs(exact(support.sweep_angle))
            if not (-half_period < shift.lo and shift.hi < half_period):
                # Different copies: anchor the arc at either end; exactly one anchoring must lie in the chart.
                slack = Fraction(1, 10**9)+limits[2][1]

                def spans(first, second):
                    low, high = min(first.lo, second.lo), max(first.hi, second.hi)
                    return -slack <= low and high <= 1+slack

                from_start = (start[0], Box(start[0].lo+delta, start[0].hi+delta))
                from_end = (Box(end[0].lo-delta, end[0].hi-delta), end[0])
                fits = [anchored for anchored in (from_start, from_end) if spans(*anchored)]
                if len(fits) != 1:
                    refuse("the ends of an arc are lifted onto different chart copies")
                # The anchored end is moved by the arc's parameter sweep, which differs from its own azimuth by
                # the arc's azimuth error (Codex review of decision 24: that error flipped a single arc's end check
                # either way). The same end shifted by a whole period P = 2 pi/|sweep| keeps its own azimuth; the
                # side end checks below must agree for both (owner decision C-cap keeps the delta anchoring for the
                # coverage; a disagreement is a typed refusal).
                pi = Canonical(1).pi()
                period = Box(2*pi.lo/abs(exact(support.sweep_angle)), 2*pi.hi/abs(exact(support.sweep_angle)))

                def by_period(original, target):
                    shifts = (Box(original.lo-period.hi, original.hi-period.lo),
                              Box(original.lo+period.lo, original.hi+period.hi))
                    middle = (target.lo+target.hi)/2
                    return min(shifts, key=lambda box: abs((box.lo+box.hi)/2-middle))

                if fits[0] is from_start:
                    own = (start[0], by_period(end[0], from_start[1]))
                else:
                    own = (by_period(start[0], from_end[0]), end[0])
                start, end = (fits[0][0], start[1]), (fits[0][1], end[1])
                copy_anchored = True
        if full_turn and coordinate == 0:
            # A full turn identifies its chart sides: the seam is the support ruling at the start angle or the one
            # at start + sweep (a binary64 sweep is not exactly 2 pi). Both ends within the tolerance of the SAME
            # line put the straight ruling within it (convexity), whichever chart copy its ends lift to.
            # Owner decision C (2026-12-09): ends each near a seam line but not near the same one are a typed
            # refusal, not a verdict (False would depend on how the boundary is split, Codex A5 round 2).
            if True not in sides:
                if any(all(row[index] is False for row in table) for index in range(2)):
                    return False
                refuse("a boundary path is not decided on a rectangle side within the tolerance")
            seam.append((interval(start[varying], end[varying]), advance(start[varying], end[varying])))
            continue
        records.append((sides, coordinate, interval(start[varying], end[varying]), copy_anchored,
                        interval(*own) if copy_anchored else None, advance(start[varying], end[varying])))

    # Side assignment (Codex review of decision 22): a path within the tolerance of both of its candidate sides
    # (a sweep within 2 tol / R of 0 or of a full turn, a height within 2 tol), or proved on one and undecided on
    # the other, has no side of its own. Every assignment to a side not ruled out is judged: True when one
    # assignment has every path proved on its side and the coverage rules hold; False when every assignment fails
    # the coverage rules; otherwise a typed refusal.
    options = [[side for side in (0, 1) if sides[side] is not False] for sides, *_ in records]
    if sum(len(choice) > 1 for choice in options) > 6:
        refuse("too many boundary paths are within the tolerance of two rectangle sides")
    outcomes = []
    for assignment in itertools.product(*options):
        covered = {side: [] for side in range(4)}
        covered[0].extend(span for span, _ in seam)
        advances = {side: [] for side in range(4)}
        advances[0].extend(step for _, step in seam)
        anchored, period_ends = set(), {}
        for choice, (sides, coordinate, span, copy_anchored, own, step) in zip(assignment, records):
            side = 2*coordinate+choice
            covered[side].append(span)
            advances[side].append(step)
            if copy_anchored:
                anchored.add(side)
                period_ends.setdefault(side, []).append(own)
        try:
            verdict = judge(covered, anchored, period_ends)
            if verdict is True and not oriented(advances):
                refuse("the rectangle sides are not traversed in one orientation")
        except TrimMembershipRefusal as error:
            verdict = error
        if verdict is True and all(sides[choice] is True for choice, (sides, *_) in zip(assignment, records)):
            return True
        outcomes.append(None if verdict is True else verdict)
    if all(verdict is False for verdict in outcomes):
        return False
    refusals = [verdict for verdict in outcomes if verdict is not False]
    if all(verdict is not None for verdict in refusals):
        raise refusals[0]
    refuse("a boundary path is not decided on a rectangle side within the tolerance")


def _rectangle_side_judge(covered, anchored, period_ends, *, full_turn, limits, side_length, within, rejected,
                          refuse):
    """The coverage rules of ``_rectangular_cylinder`` for one assignment of boundary paths to sides: True, False,
    or a typed refusal (raised)."""
    from .exact_predicates import Box, exact
    if not full_turn and any(len(covered[side]) > 1 for side in anchored):
        # Owner decision 24 (C-cap extension, 2026-12-09): a cap side of several pieces in which a piece's ends lift
        # to different chart copies is a typed refusal. Such a piece is anchored by its parameter sweep, which is
        # off by the arc's azimuth error; in a split side that error entered the summed gap and repeat measures and
        # made the verdict depend on how the cap is split (Codex review of C-cap, round 2); a full turn refuses any
        # split cap below (decision C-cap). Single-arc caps keep the anchoring with per-end checks; pieces lifted on
        # one copy have exact azimuths and are unchanged.
        refuse("a split cap has a piece lifted onto two chart copies")
    chains = list(covered.items())
    if full_turn:
        if len(covered[2]) > 1 or len(covered[3]) > 1:
            # Owner decision C-cap (2026-12-09): a full turn cap must be ONE arc piece; a split cap is a typed
            # refusal (tolerance measures on a side that wraps through the period are not stable under splitting,
            # Codex review of the one-cover rule, round 2).
            refuse("a full turn cap is split into several pieces")
        # The seam rulings (all in covered[0]) traverse the one seam line twice, once per rectangle side: every
        # point of [0, 1] must be covered EXACTLY twice (overlaps within the tolerance aside); fewer is a gap, more
        # is a retrace or an excursion past a cap (Codex, A5 round 1). Decided by multiplicity, not by building
        # chains: in order of the lower ends, the points just before the next lower end L are covered by the
        # intervals already seen that reach L, the points just after it by those reaching beyond L plus the new
        # one; so the SECOND-largest reach so far must equal L within the tolerance (two virtual reaches at 0 make
        # the start the same test). The second-largest of boxes is enclosed by the second-largest lower and upper
        # bounds. Caps (sides 2, 3): one cover each, unchanged.
        if len(covered[0]) > 2:
            # Owner decision C (2026-12-09): a seam traversal split into several pieces is a typed refusal. Per-piece
            # tolerance decisions are not stable under splitting (Codex A5 round 2: a retrace of 4 tolerances cut
            # into tolerance-long pieces passed every junction test).
            refuse("a full turn seam traversal is split into several pieces")
        if not covered[0]:
            if rejected(side_length[0]**2):
                return False
            refuse("a rectangle side has no boundary path")
        first_reach = second_reach = Box(exact(0), exact(0))
        for lower, upper in sorted(covered[0], key=lambda pair: (pair[0].lo, pair[0].hi)):
            meets = within(Box(second_reach.lo-lower.hi, second_reach.hi-lower.lo), 0, 0)
            if meets is False:
                return False
            if meets is None:
                refuse("a coverage gap is not decided within the tolerance")
            los = sorted((first_reach.lo, second_reach.lo, upper.lo))
            his = sorted((first_reach.hi, second_reach.hi, upper.hi))
            first_reach, second_reach = Box(los[2], his[2]), Box(los[1], his[1])
        verdicts = [within(first_reach, 1, 0), within(second_reach, 1, 0)]
        if False in verdicts:
            return False
        if None in verdicts:
            refuse("the coverage end is not decided within the tolerance")
        chains = [(2, covered[2]), (3, covered[3])]
    for side, intervals in chains:
        inside, outside = limits[side]
        if not intervals:
            # A side with no boundary path (Codex review of decision 22: a short empty side crashed).
            if rejected(side_length[side]**2):
                return False
            refuse("a rectangle side has no boundary path")
        right = gaps = Box(exact(0), exact(0))
        for index, (lower, upper) in enumerate(sorted(intervals, key=lambda pair: (pair[0].lo, pair[0].hi))):
            if lower.lo > right.hi+outside:
                return False
            if lower.hi > right.lo+inside:
                refuse("a coverage gap is not decided within the tolerance")
            if index:
                # Internal gaps are summed (Codex review of the one-cover rule: gaps each within the tolerance hid
                # a retrace from the length test below). The leading and trailing parts are added further down.
                gaps = Box(gaps.lo+max(lower.lo-right.hi, 0), gaps.hi+max(lower.hi-right.lo, 0))
                right = Box(max(right.lo, upper.lo), max(right.hi, upper.hi))
            else:
                # The reach starts at the first piece, not at 0: a piece below 0 must not hide the gap after it.
                right = upper
        closed = within(right, 1, side)
        if side in period_ends and len(intervals) == 1 and within(period_ends[side][0][1], 1, side) != closed:
            closed = None
        if closed is None:
            refuse("the coverage end is not decided within the tolerance")
        if not closed:
            return False
        # One cover, not just coverage (Codex, review of decision C): the side must start at 0 and end at 1, each
        # end within the tolerance on its own (as before); the summed internal gaps and the measure covered more
        # than once (total length minus the covered measure) are each at most the tolerance. A retrace, a wrap or an
        # excursion beyond a side end adds length however the pieces are split. The side ends are NOT summed into
        # the missing measure (Codex review of C-cap: with the parameter-sweep copy anchoring a split cap's ends
        # move by the arc's azimuth error, and a summed shortfall rejected a valid split cap).
        lowest = Box(min(lower.lo for lower, _ in intervals), min(lower.hi for lower, _ in intervals))
        begins = within(lowest, 0, side)
        if side in period_ends and len(intervals) == 1 and within(period_ends[side][0][0], 0, side) != begins:
            begins = None
        if begins is None:
            refuse("the coverage start is not decided within the tolerance")
        if not begins:
            return False
        if gaps.lo > outside:
            return False
        if gaps.hi > inside:
            refuse("the missing measure of a rectangle side is not decided within the tolerance")
        total = Box(sum(upper.lo-lower.hi for lower, upper in intervals),
                    sum(upper.hi-lower.lo for lower, upper in intervals))
        excess = Box(total.lo-(right.hi-lowest.lo)+gaps.lo, total.hi-(right.lo-lowest.hi)+gaps.hi)
        if excess.lo > outside:
            return False
        if excess.hi > inside:
            refuse("the multiplicity of a rectangle side is not decided within the tolerance")
    return True


def _same_path_curve(first, second):
    """Exact field-by-field identity. Values are compared as Python numbers (never through a numpy
    conversion, which would round an integer coordinate beyond 2**53 onto a neighbouring float)."""
    if type(first) is not type(second):
        return False
    if is_dataclass(first):
        return all(_same_path_curve(getattr(first, f.name), getattr(second, f.name)) for f in fields(first))
    if isinstance(first, np.ndarray):
        return first.shape == second.shape and _same_path_curve(first.tolist(), second.tolist())
    if isinstance(first, (tuple, list)):
        return len(first) == len(second) and all(map(_same_path_curve, first, second))
    return bool(first == second)


def _authored_rectangles(model, *domains):
    """True when every domain is exactly one authored cylinder rectangle the certified route can bind:
    its boundary paths are the face loop's own frozen edges and the face binds to a plain CylinderTrim."""
    from .r4_trim_membership import (CylinderTrim, TrimMembershipRefusal, certificate_for,
                                     experimental_trim_membership, oblique_trim_bound)
    try:
        with experimental_trim_membership():
            for domain in domains:
                owner, face = model, model.faces[domain.face_id]
                if domain.support is not face.surface:
                    from ._covering_patch import owner_of
                    owner = owner_of(model, domain)
                    face = owner.faces[domain.face_id]
                if (domain.support is not face.surface or len(domain.boundaries) != 1
                        or len(domain.boundaries[0]) != len(face.loop)):
                    return False
                for path, use in zip(domain.boundaries[0], face.loop, strict=True):
                    curve = freeze_edge(model, use.edge)
                    if not use.forward:
                        curve = curve.subcurve(1., 0.)
                    if path.source_edge != use.edge or not _same_path_curve(path.curve, curve):
                        return False
                certificate = certificate_for(owner, domain.face_id)
                if type(certificate) is not CylinderTrim or oblique_trim_bound(certificate):
                    return False
            return True
    except (TrimMembershipRefusal, KeyError, GeometryError):
        return False


def _certified_empty_or(legacy, first, second, model, tolerance, check):
    """E9 (narrow, owner decision 2026-12-09): the tolerance route's answer for two exactly coincident authored
    cylinder rectangles is kept unless the certified route proves there is no contact at all. The certified
    route's contact objects (cap splits, ruling splits, rational caps, corner contacts) are not consumable on
    the default pipeline: those pairs keep the tolerance answer (open limit until the cap-event default)."""
    if not legacy:
        return legacy
    return () if _certified_empty(first, second, model, tolerance, check) else legacy


def _certified_empty(first, second, model, tolerance, check):
    """True only when both domains are exactly coincident authored cylinder rectangles and the certified route
    proves that they do not meet (exact extent disjointness; no paths, no point contacts). Any refusal of the
    certified route is False; a cancellation raised by the caller's check propagates."""
    from .r4_coincident_cylinders import certified_rectangle_paths, exact_coincident_supports
    from .r4_trim_membership import TrimMembershipRefusal
    if not exact_coincident_supports(first.support, second.support):
        return False
    if not _authored_rectangles(model, first, second):
        return False
    outer = contextvars.copy_context()
    points, raised, disjoint = [], [], []

    def caller_check():
        try:
            return outer.run(check)
        except BaseException as error:      # cancellation / budget raised by the caller's check must propagate
            raised.append(error)
            raise
    try:
        with _certified_rectangle_contexts():
            certified = certified_rectangle_paths(first, second, model, tolerance,
                check=caller_check, point_contacts=points, bind_missing=True, disjoint=disjoint)
    except (TrimMembershipRefusal, GeometryError):
        if raised:
            raise
        return False
    # Only the exact disjointness proof counts: a same-sheet seam or connected corner is also answered by ``()``
    # (suppressed existing topology), which is not a proof that the faces do not meet (Codex review, merge fix).
    return certified == () and not points and disjoint == [True]


@contextmanager
def _certified_rectangle_contexts():
    """The certified route runs with its trim and angular contexts; restore the caller's afterwards."""
    from .r4_angular_patch import angular_patch_enabled, experimental_angular_patch
    from .r4_trim_membership import experimental_trim_membership, trim_membership_enabled
    with ExitStack() as stack:
        if not trim_membership_enabled():
            stack.enter_context(experimental_trim_membership())
        if not angular_patch_enabled():
            stack.enter_context(experimental_angular_patch())
        yield


def _coincident_cylinder_rectangles(first, second, model, tolerance):
    """Exact angular/axial interval intersection, including periodic seams."""
    a, b = first.support, second.support
    orientation = 1 if float(a.axis @ b.axis) > 0 else -1
    phase = math.atan2(float(b.radial_direction @ a.circumferential_direction),
                       float(b.radial_direction @ a.radial_direction))
    alo, ahi = sorted((a.start_angle, a.start_angle+a.sweep_angle))
    blo, bhi = sorted((phase+orientation*b.start_angle,
                      phase+orientation*(b.start_angle+b.sweep_angle)))
    second_z = float((b.origin-a.origin) @ a.axis)
    zlo = max(min(0., a.height), min(second_z, second_z+orientation*b.height))
    zhi = min(max(0., a.height), max(second_z, second_z+orientation*b.height))
    if zhi < zlo-tolerance:
        return ()
    angle_tolerance = tolerance/a.radius
    paths = []
    same_sheet = _on_one_sheet(model, first, second)
    for turn in range(math.ceil((alo-bhi-angle_tolerance)/math.tau),
                      math.floor((ahi-blo+angle_tolerance)/math.tau)+1):
        lower, upper = max(alo, blo+turn*math.tau), min(ahi, bhi+turn*math.tau)
        if upper < lower-angle_tolerance:
            continue
        if upper-lower > angle_tolerance and zhi-zlo > tolerance:
            raise GeometryError("positive-area overlap requires an explicit ownership policy")
        if same_sheet:
            # Existing chart boundaries of one source Sheet are decomposition
            # seams. They are already connected by their source topology.
            continue
        if upper-lower <= angle_tolerance and zhi-zlo > tolerance:
            angle = .5*(lower+upper)
            base = a.origin+a.radius*(math.cos(angle)*a.radial_direction+math.sin(angle)*a.circumferential_direction)
            paths.append(LinePath(tuple(base+zlo*a.axis), tuple(base+zhi*a.axis)))
        elif upper-lower > angle_tolerance:
            center = a.origin+.5*(zlo+zhi)*a.axis
            paths.append(EllipticArc(center, a.radius*a.radial_direction, a.radius*a.circumferential_direction,
                                     lower, upper-lower))
    return tuple(paths)


def _face_arrangement_tolerance(model, domain):
    """EXACTLY the planner's per-face arrangement tolerance: ``effective_length(norm(hi - lo))`` of the domain bounds."""
    lo, hi = _domain_bounds(domain)
    return model.tolerance.effective_length(float(np.linalg.norm(hi - lo)))


def _owning_tolerance(tolerance, face_tolerances):
    """The strictest of the pair tolerance and BOTH owning faces' arrangement tolerances.

    The pair tolerance is the one of the LONGER face, so it can exceed either owner's; each face's arrangement
    later uses its own limit, so supports are qualified at the strictest.
    """
    return min(float(tolerance), *(float(v) for v in face_tolerances))


def _mark_coincident(shadow):
    if shadow is not None:
        shadow["coincident"] = True


def _short_reason(reason):
    return ":".join(str(reason).split(":")[:2])


class _TopologyRoute:
    """The T2b route of one topology_certified planning call (ADR-T2 v2 sections 4, 5; addendum A9).

    Per candidate pair, in candidate order: the exact separating-plane certificate on records of
    the planner's own domains (cached per domain object, never by face id); on CERTIFIED the full
    exact support stage runs in shadow (refusal parity: the same code, arguments and point in the
    loop, including production's coincidence test and its overlap check); the stored shared topology
    is output only if production's coincidence decision agrees with the certificate's and, for a
    coincident pair, the supports are identical including the radial direction and the faces have
    equal orientation signs. Anything else returns None: the unchanged exact path for the pair.
    """

    def __init__(self, model, certificate_policy=None):
        from .separating_plane_certificate import SPCertifier, CERTIFICATE_VERSION
        self.model = model
        self.tolerance = model.tolerance.length
        self.r_max = _plan_r_max(model)
        self.version = CERTIFICATE_VERSION
        self.certifier = SPCertifier(certificate_policy)
        self.r_pairs = []
        self._records = {}
        self._orientations = {}

    # --- inputs -------------------------------------------------------------------------------
    def _record(self, domain):
        hit = self._records.get(id(domain))
        if hit is not None and hit[0] is domain:
            return hit[1]
        from .separating_plane_certificate import face_record_from_model, SPRefusal
        try:
            value = face_record_from_model(self.model, domain.face_id, domain=domain)
        except SPRefusal as exc:
            value = "record:" + str(exc)
        except Exception as exc:                            # no callback runs here: no cancellation
            value = "record:" + type(exc).__name__
        self._records[id(domain)] = (domain, value)
        return value

    def _orientation(self, domain):
        """Production's orientation sign of a face (MaterialArrangement.orientation: the sign of the
        outer loop's chart area from ``area_loop``), or None unless |area| exceeds the face's area
        tolerance."""
        hit = self._orientations.get(id(domain))
        if hit is not None and hit[0] is domain:
            return hit[1]
        lo, hi = _domain_bounds(domain)
        area_tolerance = self.model.tolerance.effective_area(float(np.linalg.norm(hi-lo)))
        try:
            area = float(domain.area_loop(domain.boundaries[0], area_tolerance*.05))
        except (GeometryError, ArithmeticError, ValueError):
            area = math.nan
        sign = None if not math.isfinite(area) or abs(area) <= area_tolerance else (1 if area > 0 else -1)
        self._orientations[id(domain)] = (domain, sign)
        return sign

    # --- decision -----------------------------------------------------------------------------
    @staticmethod
    def started():
        _increment("planning_mode:topology_certified")

    def _fallback(self, reason):
        _increment("t2b_fallback:" + _short_reason(reason))
        return None

    def _certify(self, first, second, check):
        _increment("t2b_pairs")
        records = (self._record(first), self._record(second))
        for record in records:
            if isinstance(record, str):
                return self._fallback(record)
        raised = []

        def guarded():
            try:
                check()
            except BaseException as error:              # noqa: BLE001 - recorded, then re-raised
                raised.append(error)
                raise
        try:
            with _timed_phase('t2b_certificate'):
                verdict = self.certifier.certify(records[0], records[1], self.tolerance, check=guarded)
        except Exception as error:
            if any(error is item for item in raised):
                raise                                   # CANCELLED: the callback's exception, unchanged
            return self._fallback("internal:" + type(error).__name__)
        if not verdict.certified:
            return self._fallback(verdict.reason)
        return verdict

    def _coincident_eligible(self, first, second):
        """Section 4.4 prerequisites for coincident supports (A9 items 2-3): identical stored
        cylinder data including the radial direction, and equal orientation signs."""
        from .separating_plane_certificate import CylinderSupport
        from fractions import Fraction
        r1, r2 = self._record(first), self._record(second)
        if isinstance(r1, str) or isinstance(r2, str):
            return False
        s1, s2 = r1.support, r2.support
        if type(s1) is not CylinderSupport or type(s2) is not CylinderSupport:
            return False

        def exact(support):
            return (tuple(map(Fraction, support.origin)), tuple(map(Fraction, support.axis)),
                    Fraction(support.radius), tuple(map(Fraction, support.radial_direction)))
        if exact(s1) != exact(s2):
            return False
        o1, o2 = self._orientation(first), self._orientation(second)
        return o1 is not None and o1 == o2

    def pair(self, first, second, model, tolerance, check, point_contacts, face_tolerances, *, cap_events=False):
        """The certified pair's traces (point contacts appended), or None for the exact path."""
        verdict = self._certify(first, second, check)
        if verdict is None:
            return None
        shadow = {}
        with _timed_phase('t2b_support_shadow'):
            output = _pair_paths_exact(first, second, model, tolerance, check, face_tolerances=face_tolerances,
                                       _shadow=shadow, **({"cap_events": True} if cap_events else {}))
        production = shadow.get("coincident", False) is True
        flagged = verdict.evidence.get("coincident_support") is True
        if production != flagged:
            _increment("t2b_coincidence_mismatch")
        if production:
            # Production's coincident branch returns before clipping, so the shadow has already
            # run the exact path completely for this pair, overlap check included: its output IS
            # the exact output and is returned unchanged (identical to exact mode, same-sheet seam
            # rule untouched). A disagreeing certificate flag or an ineligible pair (radial
            # direction, orientation signs) is recorded as a fallback; the output is the same.
            if production != flagged:
                self._fallback("coincidence_mismatch")
            elif not self._coincident_eligible(first, second):
                self._fallback("coincident_support_ineligible:radial_or_orientation")
            else:
                _increment("t2b_coincident_exact_output")
            return tuple(output)
        if flagged:
            return self._fallback("coincidence_mismatch")
        return self._emit(verdict, first, second, tolerance, point_contacts)

    def _emit(self, verdict, first, second, tolerance, point_contacts):
        """T_out: each shared edge's stored curve (in the first face's loop order) as a trace, each
        shared vertex not on a shared edge as a point contact (ADR section 4.3, D1)."""
        r1, r2 = self._record(first), self._record(second)
        uses1 = [use for loop in r1.loops for use in loop]
        shared = {use.edge for use in uses1} & {use.edge for loop in r2.loops for use in loop}
        traces, seen, on_edges = [], set(), set()
        for use in uses1:
            if use.edge in shared and use.edge not in seen:
                seen.add(use.edge)
                on_edges.update((use.start_vertex, use.end_vertex))
                traces.append(use.edge_curve if use.edge_curve is not None else use.curve)
        positions1, ids2 = dict(r1.vertices), {vid for vid, _position in r2.vertices}
        if point_contacts is not None:
            emitted = set()
            for use in uses1:
                # One point per shared vertex IDENTITY: the certified bound r_pair << tol does not
                # allow merging distinct vertices within the pair tolerance.
                vertex = use.start_vertex
                if vertex in ids2 and vertex not in on_edges and vertex not in emitted:
                    emitted.add(vertex)
                    point_contacts.append(tuple(float(x) for x in positions1[vertex]))
        self.r_pairs.append((first.face_id, second.face_id, float(verdict.r_pair)))
        _increment("t2b_certified")
        return tuple(traces)

    def seal(self, plan, seam_policy="baseline"):
        carrier, values = _route_plan_fields(plan)
        version = SEAM_POLICY_VERSIONS[seam_policy]
        route_checksum = _route_binding(plan.content_checksum, "topology_certified", self.version, self.r_max,
                                        seam_policy, version)
        return carrier(**values, planning_mode="topology_certified", route_checksum=route_checksum,
                                     certificate_version=self.version, r_max=self.r_max,
                                     r_pairs=tuple(self.r_pairs), route_tolerance=float(self.tolerance),
                                     seam_policy=seam_policy, seam_policy_version=version)


UNDECIDABLE_CONTACT = ("cylinder pair fold contact is undecidable at stored precision and no stored shared "
                       "edge passes through its contact point")
UNSUPPORTED_CONTACT = ("cylinder pair fold contact is undecidable at stored precision and is not an admitted "
                       "equal-radius mitre")


def _stored_edge_through(first, second, point, tolerance):
    """Whether an edge stored in both domains' boundaries (same source edge) passes through ``point``: a parameter
    of its curve evaluates within ``tolerance`` of it (checked on the evaluated point, so a parameter clamped to the
    curve's end does not count unless that end is itself within tolerance). R4 E6 contract A slice 5 (Codex predicate
    probe at 2^-27): the distance is compared exactly (rational square of the evaluated doubles), one-sided."""
    shared = ({path.source_edge for loop in first.boundaries for path in loop if path.source_edge is not None}
              & {path.source_edge for loop in second.boundaries for path in loop if path.source_edge is not None})
    point = np.asarray(point, dtype=float)
    if not np.all(np.isfinite(point)):
        return False  # no witness for a non-finite contact point (Codex r12: the inversion raised ValueError)
    for loop in first.boundaries:
        for path in loop:
            if path.source_edge not in shared:
                continue
            for parameter in point_parameters(path.curve, point, tolerance=tolerance):
                if _exactly_within(path.curve.evaluate(parameter), point, tolerance):
                    return True
            if _stored_edge_recovered(path.curve, point, tolerance):
                return True
    return False


def _stored_edge_recovered(curve, point, tolerance):
    """A stored ``LinePath`` that :func:`point_parameters` can lose, decided on the exact clamped minimum distance of
    its stored segment (Codex r8 medium: with ``d = 2^-46`` the valid root ``t = d`` of
    ``LinePath((1, d, 0), (1, d - 1, 0))`` at the origin, tolerance 1, was snapped to the end ``t = 0``, which lies
    at exact distance ``sqrt(1 + d^2) > 1``). Only the segment itself certifies a witness: an unsnapped parameter
    whose evaluation rounds onto the ball is no proof (Codex r12 high), so it is not tried. Reached only where the
    snapped candidates found nothing, so a True there is unchanged. Other curve types recover nothing: a candidate
    their inversion loses stays False, where the caller refuses typed (:data:`UNDECIDABLE_CONTACT`)."""
    from fractions import Fraction
    if not isinstance(curve, LinePath):
        return False
    values = [float(v) for value in (curve.start, curve.end, point) for v in value]+[float(tolerance)]
    return (all(math.isfinite(v) for v in values) and values[-1] >= 0
            and _point_segment_distance_squared(point, curve.start, curve.end) <= Fraction(values[-1])**2)


def _exactly_within(evaluated, point, tolerance):
    """``|evaluated - point| <= tolerance`` decided exactly on the doubles (False for non-finite values)."""
    from fractions import Fraction
    values = [float(v) for v in np.asarray(evaluated, dtype=float)]+[float(v) for v in point]+[float(tolerance)]
    if not all(math.isfinite(v) for v in values) or values[-1] < 0:
        return False
    a, p = values[:3], values[3:6]
    return sum((Fraction(x)-Fraction(y))**2 for x, y in zip(a, p)) <= Fraction(values[-1])**2


def _corner_witness(first, second, point, radius, tolerance):
    """Whether both faces have a stored convex corner at ``point`` that is certified, in exact and outward-rounded
    arithmetic, to be the only place where the faces meet within ``radius`` (claims C1/C2 and their proof in
    :mod:`anygeometry._corner_contact_certificate`). Anything not proven is no witness: the pair refuses as main."""
    from ._corner_contact_certificate import corner_contact_certificate
    return corner_contact_certificate(first, second, point, radius, tolerance) is not None


#: Interval budget per curve of the K6 boundary near test; exhausting it counts as within (conservative).
_BOUNDARY_SUBDIVISION_BUDGET = 4096


def _boundary_within(domain, point, radius):
    """Whether some boundary curve of ``domain`` comes within ``radius`` of ``point``. Float tests establish NEAR
    only (:func:`_float_curve_within`); a curve they pass over counts as FAR only when it is certified farther than
    ``radius`` (:func:`_curve_clear_of_ball`: exact for a ``LinePath``, outward-rounded interval subdivision with the
    Lipschitz bound for an ``EllipticArc``), else as within (conservative; any other curve type included).

    R4 E6 contract A slice 5, Codex r8 HIGH 2 and the MEDIUM float-FAR class: the 1.25 chord allowance of the
    subdivision, the float segment projection, the float norm at the box and sample exits each reported FAR where
    the curve passes within ``radius``. Every float NEAR is kept as before."""
    point = np.asarray(point, dtype=float)
    ball = None
    for loop in domain.boundaries:
        for path in loop:
            try:
                if _float_curve_within(path.curve, point, radius):
                    return True
            except Exception:                       # noqa: BLE001 - an undecided float hint is not FAR (Codex r9)
                return True
            if ball is None:
                ball = _Ball(tuple(float(x) for x in point), float(radius), "FAR")
            if not _curve_clear_of_ball(path.curve, ball, _BOUNDARY_SUBDIVISION_BUDGET):
                return True
    return False


def _float_curve_within(curve, point, radius):
    """Main's float near test of one curve (unchanged): True when it finds the curve within ``radius`` (or stays
    undecided at the depth limit or after the work budget); False is NOT a certified FAR. Each curve is cut into
    intervals, and an interval is passed over when ``(d0 + d1 - arc) / 2 > radius`` (``d`` the endpoint distances,
    ``arc`` a 1.25x allowance over the two half-chords through its midpoint), else halved. Straight edges use the
    closed-form nearest point."""
    from .arrangement_geometry import LinePath
    if isinstance(curve, LinePath):
        # Closed form (Codex K6 R5 M2: subdividing a straight edge that just misses the cutoff stalls).
        start, end = np.asarray(curve.start, dtype=float), np.asarray(curve.end, dtype=float)
        direction = end-start
        length2 = float(direction @ direction)
        t = 0. if length2 == 0 else min(1., max(0., float((point-start) @ direction)/length2))
        return float(np.linalg.norm(np.asarray(curve.evaluate(t), dtype=float)-point)) <= radius
    lo, hi = (np.asarray(value, dtype=float) for value in curve.bounds())
    if float(np.linalg.norm(np.maximum(0., np.maximum(lo-point, point-hi)))) > radius:
        return False
    # Quick exact-pass check (the projection's tolerance capped by the curve's extent: point_parameters is
    # meant for small tolerances); the subdivision below decides the rest.
    quick = min(radius, max(float(np.linalg.norm(hi-lo)), 1e-300))
    if any(float(np.linalg.norm(np.asarray(curve.evaluate(t), dtype=float)-point)) <= radius
           for t in point_parameters(curve, point, tolerance=quick)):
        return True
    distance = lambda t: float(np.linalg.norm(np.asarray(curve.evaluate(t), dtype=float)-point))
    samples = np.linspace(0., 1., 65)
    values = [distance(float(t)) for t in samples]
    if min(values) <= radius:
        return True
    stack = [(float(samples[k]), float(samples[k+1]), values[k], values[k+1], 0) for k in range(64)]
    budget = _BOUNDARY_SUBDIVISION_BUDGET
    while stack:
        budget -= 1
        if budget < 0:
            return True                  # undecided within the work budget: conservative
        t0, t1, d0, d1, depth = stack.pop()
        tm = .5*(t0+t1)
        pm = np.asarray(curve.evaluate(tm), dtype=float)
        dm = float(np.linalg.norm(pm-point))
        if dm <= radius:
            return True
        p0, p1 = (np.asarray(curve.evaluate(t), dtype=float) for t in (t0, t1))
        arc = 1.25*(float(np.linalg.norm(pm-p0))+float(np.linalg.norm(p1-pm)))
        if .5*(d0+d1-arc) > radius:
            continue
        if depth >= 60 or tm <= t0 or tm >= t1:
            return True
        stack.append((t0, tm, d0, dm, depth+1))
        stack.append((tm, t1, dm, d1, depth+1))
    return False


def _requires_witness(domain, point, reach, tolerance):
    """Inside the K6 gates: the contact point lies in ``domain`` or within ``_REACH_MARGIN`` reaches of its boundary
    curves (a conservative geometric test inside the gates, not a proof)."""
    from .analytic_supports import _REACH_MARGIN
    from .arrangement_geometry import LinePath
    point = tuple(float(value) for value in point)
    if domain.contains(LinePath(point, point), 0., tolerance):
        return True
    return _boundary_within(domain, point, max(_REACH_MARGIN*reach, tolerance))


def _undecidable_contact_support(first, second, tolerance):
    """K6 policy (owner decisions 2026-11-19: F550 option B with the stored-edge check; near test option 1).

    None when no fold of the pair is undecidable at stored precision (every ordinary pair). Otherwise a contact
    point that both faces may reach must be decided by the B-rep: an edge stored in both boundaries passes through
    it, else the pair refuses (:data:`UNDECIDABLE_CONTACT`); and the pair must be an admitted equal-radius mitre,
    whose double-contact intersection is the two certified bisector ellipses, else it refuses
    (:data:`UNSUPPORTED_CONTACT`). Inside the scale gates (``UndecidableContact.admitted``) a face reaches a point
    when the point lies in it or within ``_REACH_MARGIN`` reaches of its boundary curves; outside them, when the
    point is within max(r / 4, tolerance) of its boundary box (r the smaller radius; the tolerance floor can only
    add a refusal). Returns the ellipse support when some point requires a witness, and None when none does (the contacts lie away from at least one face, where both
    geometries agree within tolerance: main's path). Runs in the T2b shadow as well.

    S1: unchanged from main (601baa9) except that the required points are factored into
    :func:`_required_contact_points` (same calls, same order). Its ``raise GeometryError(UNDECIDABLE_CONTACT)`` is
    the one refusal S1 may witness (:func:`_mains_contact_refusal`)."""
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    if contact is None:
        return None
    required = _required_contact_points(first, second, contact, tolerance)
    if not required:
        return None
    if not all(_stored_edge_through(first, second, point, tolerance) for point, _reach in required):
        raise GeometryError(UNDECIDABLE_CONTACT)
    if contact.support is None:
        raise GeometryError(UNSUPPORTED_CONTACT)
    return contact.support


def _refused_mitre_support(first, second, tolerance):
    """Owner decision 187 (B2, tripod arm-2/arm-3 mitres): the K6 mitre support of a pair whose nonparallel
    certificate refused, or None (the refusal stands).

    :func:`_undecidable_contact_support` returns the admitted mitre support only where a contact point must be
    witnessed; elsewhere it sends the pair to main's path, assuming main answers there. Since R4 E6 slice 3b main's
    path is the certificate, which refuses the legacy record of such a near miss (the record crosses the O(ulp) gap
    where the exact branch is absent). The pair then takes the same support the contact path takes: the two bisector
    ellipses K6 certifies within ``tolerance |a1 x a2|`` of both cylinders (canonical order, the same in both
    orders), clipped to both faces below like every support. With an opt-in on every certificate refusal stands; a
    failure inside K6 keeps the refusal (fail closed; K6 reads no caller callback)."""
    from .r4_unproved_answer import opt_in_on
    if opt_in_on():
        return None
    try:
        contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    except Exception:
        return None
    if contact is None or not contact.admitted or contact.support is None:
        return None
    return contact.support


def _outward_curve_box(curve):
    """An axis box certified to contain ``curve`` (its stored doubles, real arithmetic), or None. A ``LinePath``: the
    float box joined with its stored ends (the segment is their convex hull). An ``EllipticArc``: the float box
    widened by ``(|u| + |v|) 8 eps (|start| + |sweep| + 1)`` per coordinate, which covers the rounding of the end
    angles ``start + sweep t`` (the coordinate is ``|u| + |v|``-Lipschitz in the angle; its 16 eps evaluation margin
    and the extremal angles, where the derivative vanishes, are the float box's own). Other curve types: None
    (Codex r9: the stored end of a line and the end angle of a far-out arc fell outside the float box)."""
    from .arrangement_geometry import LinePath
    lo, hi = (np.array(value, dtype=float) for value in curve.bounds())
    if type(curve) is LinePath:
        ends = np.array([curve.start, curve.end], dtype=float)
        return np.minimum(lo, ends.min(axis=0)), np.maximum(hi, ends.max(axis=0))
    if type(curve) is EllipticArc:
        eps = float(np.finfo(float).eps)
        angle = 8*eps*(abs(float(curve.start_angle))+abs(float(curve.sweep_angle))+1.)
        margin = np.nextafter((np.abs(np.asarray(curve.u_vector, dtype=float))
                               + np.abs(np.asarray(curve.v_vector, dtype=float)))*angle*(1+4*eps), np.inf)
        return np.nextafter(lo-margin, -np.inf), np.nextafter(hi+margin, np.inf)
    return None


def _outward_domain_box(domain):
    """The join of :func:`_outward_curve_box` over the boundary curves of ``domain``, or None when one is None or
    any bound is not finite."""
    boxes = [_outward_curve_box(path.curve) for loop in domain.boundaries for path in loop]
    if not boxes or any(box is None for box in boxes):
        return None
    lo, hi = np.min([box[0] for box in boxes], axis=0), np.max([box[1] for box in boxes], axis=0)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
        return None
    return lo, hi


def _box_certified_far(lo, hi, point, limit):
    """Whether the exact distance from ``point`` to the box ``[lo, hi]`` (stored doubles) exceeds ``limit``; any
    non-finite value needed is not certified."""
    from fractions import Fraction
    limit = float(limit)
    if not math.isfinite(limit) or limit < 0:
        return False
    total = Fraction(0)
    for low, high, value in zip(map(float, lo), map(float, hi), map(float, point)):
        if not math.isfinite(value):
            return False
        if value < low:
            if not math.isfinite(low):
                return False
            total += (Fraction(low)-Fraction(value))**2
        elif value > high:
            if not math.isfinite(high):
                return False
            total += (Fraction(value)-Fraction(high))**2
    return total > Fraction(limit)**2


def _required_contact_points(first, second, contact, tolerance):
    """Main's K6 gate: the ``(point, reach)`` of ``contact`` that both faces reach, by main's float tests (inside the
    scale gates :func:`_requires_witness`, outside them the boundary box within ``near_radius``)."""
    def near_box(domain, point):
        # R4 E6 contract A slice 5 (Codex r8 MEDIUM, box exit): the float distance establishes NEAR only; FAR also
        # needs the exact distance from the point to an outward box beyond the limit. Codex r10: an exception (a
        # curve whose bounds() refuses) is not FAR either.
        try:
            lo, hi = _domain_bounds(domain)
            point = np.asarray(point, dtype=float)
            limit = max(contact.near_radius, tolerance)
            if float(np.linalg.norm(np.maximum(0., np.maximum(lo-point, point-hi)))) <= limit:
                return True
            box = _outward_domain_box(domain)
            return box is None or not _box_certified_far(*box, point, limit)
        except Exception:                           # noqa: BLE001 - undecided: the witness is required
            return True

    if contact.admitted:
        return [(point, reach) for point, reach in zip(contact.points, contact.reaches)
                if all(_requires_witness(domain, point, reach, tolerance) for domain in (first, second))]
    return [(point, None) for point in contact.points if all(near_box(domain, point) for domain in (first, second))]


# ------------------------------------------------------------------ S1: corner witness with one checked return
#
# R4 design revision 3 (sections 3-5) with the round-3 fixes and Codex code round 1. A pair main refuses only
# because a K6 contact point has no stored shared edge may be WITNESSED: every contact point of the fold is
# classified exactly as a certified CORNER (:func:`anygeometry._corner_contact_certificate.corner_witness`) or as
# certified FAR from one face (:func:`anygeometry._corner_contact_certificate.far_behind_half_cylinder`), or the pair
# refuses. Once classified, a witness candidate does not consult the T2b route again; every exception
# of its classification and of its return check is the typed refusal (:class:`_WitnessRefusal`). Its only way out
# of :func:`_pair_paths` is :func:`_checked_return`, which enforces claim K3 on the FINAL caller list for every
# ball: (i) no returned curve meets the ball; (ii) the list holds no point inside the ball except, for a CORNER
# ball with a list, the stored corner C_k exactly once (bit for bit); (iii) C_k is a stored LinePath end with
# |C_k - P_k| <= e_k. Claimed: localization at the pair return only (not that the faces meet only at a point).
#
# Every pair runs main's path first, unchanged (route, then exact stage; main's calls, counts, exceptions and
# order). The witness is tried only AFTER main itself has raised its K6 refusal for the pair: the exception must be
# the plain ``GeometryError(UNDECIDABLE_CONTACT)`` raised by :func:`_undecidable_contact_support` on main's own chain
# (:func:`_mains_contact_refusal`), for a planner call (``corner_witness=True``). Anything else propagates as main.
# With the real T2b route the refusal arises before the route can emit (it declines, or its shadow runs main's gate
# before emitting), so a witnessed pair has no route output and leaves only through :func:`_checked_return`.

@dataclass(frozen=True)
class _Ball:
    """One contact point of the fold: B(point, radius), closed; ``kind`` "CORNER" (with the emitted stored point
    ``corner`` and the bound ``error`` >= |corner - point|) or "FAR"."""
    point: tuple
    radius: float
    kind: str
    corner: tuple | None = None
    error: object = None


@dataclass(frozen=True)
class _CornerPlan:
    """A witnessed pair: the mitre support and one ball per contact point of ``undecidable_contact``."""
    support: object
    balls: tuple


def _witness_family(a, b):
    """Whether ``_pair_paths_exact`` takes its cylinder-cylinder branch for these supports (the only branch with a
    K6 gate), with both supports stored ``Cylinder`` records."""
    return (type(a) is Cylinder and type(b) is Cylinder
            and not isinstance(a, (Plane, ExtrudedSurface, Cone)) and not isinstance(b, (Plane, ExtrudedSurface, Cone)))


class _WitnessRefusal(GeometryError):
    """``UNDECIDABLE_CONTACT`` from S1 (main's code for every pair S1 decides); ``reasons``: ``(point, radius,
    message)`` of the certificate's refusal for every contact point that is not CORNER, when the classification
    refused (diagnostic only)."""

    def __init__(self, reasons=()):
        super().__init__(UNDECIDABLE_CONTACT)
        self.reasons = tuple(reasons)


def _corner_witness_plan(first, second, tolerance):
    """S1 classification (R4 rev. 3, 3.3), called only after main's own refusal (:func:`_pair_paths`): ``None``
    (no witness: main's refusal stands), a :class:`_CornerPlan`, or ``_WitnessRefusal``.

    1-2. Main's gate, recomputed as :func:`_undecidable_contact_support` (same calls, same order, same short-circuit). It must
         again reach main's refusal (a required point without a stored edge); an exception, no contact, no required
         point, or a stored edge through every required point -> ``None`` and main's refusal propagates.
    3-5. S1 decides (:func:`_classify_witness`, exact only); every exception from here on is the typed refusal."""
    if not _witness_family(first.support, second.support):
        return None
    try:
        contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
        if contact is None:
            return None
        required = _required_contact_points(first, second, contact, tolerance)
        if not required:
            return None
        missing = next((k for k, (point, _reach) in enumerate(required)
                        if not _stored_edge_through(first, second, point, tolerance)), None)
        if missing is None:
            return None
    except Exception:                               # noqa: BLE001 - not main's refusal state: main's refusal stands
        return None
    try:
        if not contact.admitted or contact.support is None:
            raise _WitnessRefusal()
        edges = [True]*missing + [False] + [_stored_edge_through(first, second, point, tolerance)
                                           for point, _reach in required[missing+1:]]
        return _classify_witness(first, second, contact, edges, tolerance)
    except _WitnessRefusal:
        raise
    except Exception as error:                      # noqa: BLE001 - an undecided or internal error is the refusal
        raise _WitnessRefusal() from error


def _classify_witness(first, second, contact, edges, tolerance):
    """Steps 3-5 (exact; no float membership query). ``edges``: stored-edge flags of the required points."""
    from .analytic_supports import _REACH_MARGIN
    from . import _corner_contact_certificate as certificate
    if not contact.admitted or contact.support is None:
        raise _WitnessRefusal()
    if any(edges):                                  # mixed pair: a stored edge at one required point
        raise _WitnessRefusal()
    points = [tuple(float(x) for x in point) for point in contact.points]
    radii = [float(max(_REACH_MARGIN*reach, tolerance)) for reach in contact.reaches]
    witnesses, reasons = {}, {}
    for k, (point, radius) in enumerate(zip(points, radii)):    # every CORNER first (round-3 finding 3)
        witness, reason = certificate.corner_witness(first, second, point, radius, tolerance, tolerance)
        if witness is None:
            reasons[k] = reason
        else:
            witnesses[k] = witness
    refused = [(points[k], radii[k], reasons[k]) for k in sorted(reasons)]
    if not witnesses:
        raise _WitnessRefusal(refused)
    balls = []
    for k, (point, radius) in enumerate(zip(points, radii)):
        if k in witnesses:
            balls.append(_Ball(point, radius, "CORNER", witnesses[k].corner, witnesses[k].corner_error))
        elif any(certificate.far_behind_half_cylinder(domain.support, points[j], point, radius)
                 for domain in (first, second) for j in witnesses):
            balls.append(_Ball(point, radius, "FAR"))
        else:
            raise _WitnessRefusal(refused)
    return _CornerPlan(contact.support, tuple(balls))


#: Interval evaluations per returned arc and ball in :func:`_checked_return`; exhausting it refuses.
_RETURN_SUBDIVISION_BUDGET = 4096


def _exact_point(point):
    from fractions import Fraction
    return tuple(Fraction(*float(x).as_integer_ratio()) for x in point)


def _bits(point):
    """The stored doubles of a point, bit for bit (signed zero kept)."""
    return tuple(float(x).hex() for x in point)


def _within_ball(point, ball):
    """Whether the stored doubles of ``point`` lie in the closed ball (exact squared distance)."""
    from fractions import Fraction
    centre, radius = _exact_point(ball.point), Fraction(*float(ball.radius).as_integer_ratio())
    return sum((x - c)**2 for x, c in zip(_exact_point(point), centre)) <= radius*radius


def _curve_clear_of_ball(curve, ball, budget=None):
    """Whether every point of ``curve`` is certified farther than the ball's radius from its centre: exact for a
    ``LinePath``; interval subdivision with a fixed budget for an ``EllipticArc``; any other curve type, and any
    exception (an undecided interval operation included), is not certified."""
    from fractions import Fraction
    from .exact_curves import EllipticArc
    from . import _corner_contact_certificate as certificate
    if type(curve) not in (LinePath, EllipticArc):
        return False
    saved = certificate._SUBDIVISION_BUDGET
    try:
        record = certificate._Curve(curve)
        centre, radius = _exact_point(ball.point), Fraction(*float(ball.radius).as_integer_ratio())
        if record.line:
            return certificate._far(None, record, centre, radius)
        certificate._SUBDIVISION_BUDGET = _RETURN_SUBDIVISION_BUDGET if budget is None else budget
        return certificate._far(certificate._Arith(), record, centre, radius)
    except Exception:                               # noqa: BLE001 - not certified
        return False
    finally:
        certificate._SUBDIVISION_BUDGET = saved


def _checked_return(curves, private_contacts, plan, point_contacts, tolerance):
    """The one return of a witnessed pair (R4 rev. 3, 3.3, I1-I3; Codex code round 1): K3 is checked on the final
    caller list for every ball, CORNER and FAR alike, or ``_WitnessRefusal`` is raised (also for every undecided or
    internal exception) and the caller's list is unchanged.

    I1 every curve certified outside every ball. I2 a private candidate inside any ball is dropped; outside all it
    is forwarded with main's dedupe. I3 each distinct corner C_k is added unless the identical stored triple (bit
    for bit) is already in the list. K3 on the final list: inside a CORNER ball exactly one point, bit-equal to
    C_k (when a list is passed); inside a FAR ball no point."""
    try:
        return _checked_return_body(curves, private_contacts, plan, point_contacts, tolerance)
    except _WitnessRefusal:
        raise
    except Exception as error:                      # noqa: BLE001 - an undecided or internal error is the refusal
        raise _WitnessRefusal() from error


def _checked_return_body(curves, private_contacts, plan, point_contacts, tolerance):
    for curve in curves:                                                    # I1
        for ball in plan.balls:
            if not _curve_clear_of_ball(curve, ball):
                raise _WitnessRefusal()
    if point_contacts is None:
        return curves
    if type(point_contacts) is not list:            # no overridable method of a caller subclass is ever called
        raise _WitnessRefusal()
    held, added = list(point_contacts), []
    for candidate in private_contacts:                                      # I2
        point = tuple(candidate)
        if any(_within_ball(point, ball) for ball in plan.balls):
            continue
        if any(np.linalg.norm(np.asarray(point, dtype=float)-np.asarray(old, dtype=float)) <= tolerance
               for old in held + added):
            continue
        added.append(point)
    corners = sorted({_bits(ball.corner): ball.corner for ball in plan.balls if ball.kind == "CORNER"}.items())
    for bits, corner in corners:                                            # I3
        if not any(_bits(old) == bits for old in held + added):
            added.append(corner)
    final = held + added
    for ball in plan.balls:                                                 # K3 (ii), (iii) on the final list
        inside = [point for point in final if _within_ball(point, ball)]
        if ball.kind == "CORNER":
            if not (_within_ball(ball.corner, ball) and len(inside) == 1 and _bits(inside[0]) == _bits(ball.corner)):
                raise _WitnessRefusal()
        elif inside:
            raise _WitnessRefusal()
    point_contacts.extend(added)
    return curves


def _pair_paths(first, second, model, tolerance, check, *, point_contacts=None, face_tolerances=None, route=None,
                corner_witness=False, cap_events=False):
    """Pair-stage traces of two domains. ``route`` (topology_certified mode only) may replace the
    clipping stage of a certified pair by its stored shared topology (ADR-T2 v2 section 4, T2b);
    without a route this is the unchanged exact path.

    ``corner_witness`` (S1; only the planner's own pair sites pass True): main's path runs first, unchanged. Only
    when it raises main's own K6 refusal (:func:`_mains_contact_refusal`) may the pair be witnessed
    (:func:`_corner_witness_plan`); a witnessed pair leaves only through :func:`_checked_return` or with
    ``_WitnessRefusal``, and the route is not consulted again. Where no witness is attempted, or the recomputed gate
    does not reach main's refusal, main's refusal propagates (the same exception object)."""
    supports = (first.support, second.support)
    if ({type(s) for s in supports} <= {Plane, Cylinder, Cone}
            and any(type(s) in (Cylinder, Cone) for s in supports)):
        from .r4_support_events import admit_r4_inputs
        admit_r4_inputs(supports, tolerance, what="planner pair")         # decision 104; no-op with R4 off
    try:
        if not cap_events and {type(first.support), type(second.support)} == {Plane, Cylinder}:
            from .r4_default_ordering import require_plane_seam
            from .r4_unproved_answer import opt_in_on

            if opt_in_on():            # with every opt-in off there is no seam precondition, as before R4
                plane, cylinder = (first, second) if type(first.support) is Plane else (second, first)
                require_plane_seam(plane.support, cylinder.support, model.tolerance.length,
                                   tuple(sorted((first.face_id, second.face_id))))
        if cap_events and route is not None and {type(first.support),type(second.support)} == {Plane,Cylinder}:
            from .r4_generated_event import axis_normal_source
            plane, cylinder = (first,second) if type(first.support) is Plane else (second,first)
            if axis_normal_source(plane.support,cylinder.support) is not None:
                # Only the exact pair stage carries the source event. The
                # topology shortcut emits bare edge records.
                route = None
        if route is not None:
            traces = route.pair(first, second, model, tolerance, check, point_contacts, face_tolerances,
                                **({"cap_events": True} if cap_events else {}))
            if traces is not None:
                return traces
        return _pair_paths_exact(first, second, model, tolerance, check, point_contacts=point_contacts,
                                 face_tolerances=face_tolerances, **({"cap_events": True} if cap_events else {}))
    except GeometryError as refusal:
        if not (corner_witness and _mains_contact_refusal(refusal)):
            raise
        if point_contacts is not None and type(point_contacts) is not list:
            raise _WitnessRefusal() from refusal    # a caller list subclass is never witnessed (list unchanged)
        plan = _corner_witness_plan(first, second, tolerance)
        if plan is None:
            raise
        return _witnessed_pair(first, second, model, tolerance, check, plan, point_contacts, face_tolerances)


def _witnessed_pair(first, second, model, tolerance, check, plan, point_contacts, face_tolerances):
    """The witnessed path under ONE guard: the exact stage with the plan (into a private list) and the checked
    return. Main's X1 exits pass unchanged: a ``GeometryError`` from the support or the clip, and the caller's own
    cancellation (any exception raised by ``check``). Every other exception is the typed refusal; the caller's list
    is changed only by a successful return."""
    cancellations = []

    def watched():
        try:
            return check()
        except BaseException as error:
            cancellations.append(error)
            raise
    try:
        private = []
        curves = _pair_paths_exact(first, second, model, tolerance, watched, point_contacts=private,
                                   face_tolerances=face_tolerances, _witness=plan)
        return _checked_return(curves, private, plan, point_contacts, tolerance)
    except GeometryError:
        raise
    except BaseException as error:
        if not isinstance(error, Exception) or any(error is cancel for cancel in cancellations):
            raise
        raise _WitnessRefusal() from error


def _is_end_tip(surface):
    return type(surface) is Cone and surface.radius_end == 0. and surface.radius_start > 0.


def _end_tip_section(plane, cone, tolerance):
    """The :class:`~.quadric_supports.SteepSection` of a plane and a cone stored from its rim to its tip, else None."""
    if not _is_end_tip(cone):
        return None
    from .quadric_supports import steep_section
    return steep_section(plane, cone, tolerance)


def _read_from_tip(plane, cone, tolerance):
    """A cone stored from its rim to its tip as the same cone from its tip to its rim; any other cone as it is.

    A section close to the tip is lost in the rounding of a radius that is counted down from the rim: 1e-4 m from the tip
    the two faces no longer share its edges, a few nanometres from it the section ends on no edge. A plane exactly through
    the tip has its rulings from exact arithmetic on the cone as it is stored (``quadric_supports._plane_through_apex``)."""
    section = _end_tip_section(plane, cone, tolerance)
    if section is None or not section.c:
        return cone
    full = abs(cone.sweep_angle) == math.tau
    return Cone(cone.origin + cone.height * cone.axis, -cone.axis, cone.radial_direction, 0., cone.radius_start,
                cone.height, -cone.start_angle if full else -(cone.start_angle + cone.sweep_angle), cone.sweep_angle)


def _beside_end_tip(plane, cone, tolerance):
    """Whether a plane passes the tip of a cone stored from its rim to its tip within reach, but not exactly through it:
    None, or whether only :func:`_steep_curves` may answer, which proves its cuts or refuses (decided in exact numbers).

    A steep plane cuts two arms there. The ordinary route can find the tip alone and miss them, or answer with a curve that
    is off by more than the tolerance. A flatter plane cuts a ring round the tip, which is the business of the ordinary route,
    unless it lies past the tip or no point of the ring is farther from the tip than the tolerance: then it cuts nothing."""
    section = _end_tip_section(plane, cone, tolerance)
    if section is None or not 0 < abs(section.c) <= 4 * tolerance * float(np.linalg.norm(plane.normal)):
        return None
    flat = float(section.b0 * section.b0 - section.a2)
    return flat <= 0 or section.c * section.b0 * cone.height < 0 or bool(
        section.lean * abs(float(section.c)) * (abs(float(section.b0)) + math.sqrt(float(section.a2))) <= tolerance * flat)


def _require_whole_cuts(faces, curves, tolerance):
    """Refuse a cut of a cone stored from its rim to its tip that is not on both faces from edge to edge.

    A plate parallel to the wall but for its last digits cuts an ellipse without end, which the ordinary route draws up to
    centimetres off. Such a curve ends on no edge and cuts nothing off: the pieces would stay whole without a message."""
    from .quadric_supports import NEAR_APEX_REFUSAL
    edges = [path.curve for face in faces for loop in face.boundaries for path in loop]
    for index, curve in enumerate(curves):
        points = [tuple(map(float, curve.evaluate(t / 8))) for t in range(9)]
        whole = type(curve) is EllipticArc and abs(curve.sweep_angle) >= math.tau
        others = [*edges, *(other for k, other in enumerate(curves) if k != index)]
        if not all(on_face(face, point, tolerance) for face in faces for point in points) or not whole and not all(
                any(point_parameters(other, end, tolerance=tolerance) for other in others) for end in (points[0], points[-1])):
            raise GeometryError(NEAR_APEX_REFUSAL)


def _side_crossings(support, side, tolerance):
    """Where a straight side passes through a plane, a cylinder or a cone by more than a touch, as points."""
    from .exact_predicates import exact, exact_dot, exact_vector
    start, end = (exact_vector(point) for point in (side.start, side.end))
    along = [b - a for a, b in zip(start, end)]
    if isinstance(support, Plane):
        normal = exact_vector(support.normal)
        first, last = (exact_dot(normal, [x - o for x, o in zip(point, exact_vector(support.origin))]) for point in (start, end))
        stations = [first / (first - last)] if first * last < 0 else []
    else:
        axis, slope = exact_vector(support.axis), 0
        away, radius = [x - o for x, o in zip(start, exact_vector(support.origin))], exact(
            support.radius if isinstance(support, Cylinder) else support.radius_start)
        if isinstance(support, Cone):
            slope = (exact(support.radius_end) - radius) / exact(support.height)
        # (length of w)**2 - (w . axis)**2 = (radius + slope * (w . axis))**2 along the side; the axis is one long to a rounding
        unit = exact_dot(axis, axis)
        w, d = exact_dot(away, axis), exact_dot(along, axis)
        square = exact_dot(along, along) - d * d / unit - (slope * d) ** 2

        def section(wide):
            """linear, rest and root of square*t**2 + 2*linear*t + rest = 0 for the wall that is ``wide`` at the start of the side."""
            linear = exact_dot(away, along) - w * d / unit - wide * slope * d
            rest = exact_dot(away, away) - w * w / unit - wide ** 2
            return linear, rest, linear * linear - square * rest

        wide = radius + slope * w
        linear, rest, root = section(wide)
        if root <= 0:
            return
        stem = -(float(linear) + math.copysign(math.sqrt(float(root)), float(linear)))
        stations = [float(rest) / stem if stem else 0., *([stem / float(square)] if square else [])]
        if square > 0:      # between the crossings the side is behind the wall: a touch unless it also enters the wall moved in by the tolerance
            turn = 1 if wide - linear / square * slope * d > 0 else -1       # the half of the cone it is in; the radius there is not zero
            inner = wide - turn * exact(tolerance)
            linear, _, root = section(inner)
            if root <= 0 or turn * (inner - linear / square * slope * d) <= 0:
                return
    for station in stations:
        if 0 < station < 1:
            yield tuple(float(a + exact(station) * d) for a, d in zip(start, along))


def _require_cut_at_every_side(other, panel, curves, tolerance):
    """Refuse when a side of a cone panel passes through another face and no curve goes through that point.

    A straight side is a ruling. Where it passes through a plate, a pipe or a cone, the cut goes on into the panel from there:
    without a curve it was lost, such as a small ring round the tip that is cut in pieces, each too short to be kept.
    Within the tolerance of an end of the side or of an edge of the other face, the two may only touch."""
    from .quadric_supports import NEAR_APEX_REFUSAL
    for side in (path.curve for loop in panel.boundaries for path in loop):
        for point in _side_crossings(other.support, side, tolerance) if type(side) is LinePath else ():
            if min(math.dist(point, side.start), math.dist(point, side.end)) <= tolerance or any(
                    point_parameters(path.curve, point, tolerance=tolerance) for loop in other.boundaries for path in loop):
                continue
            if on_face(other, point, tolerance) and not any(point_parameters(c, point, tolerance=tolerance) for c in curves):
                raise GeometryError(NEAR_APEX_REFUSAL)


def _steep_curves(first, second, clip, candidates, tolerance, check, shared=()):
    """The curves of a plate and a cone patch for which the ordinary route found nothing at all.

    That route looks for the section and its ends by the angle about the axis. Where the section runs along the rulings
    (a plane past the apex at a rounding, or parallel to a ruling) it can miss all of it. This one answers with lines
    or charts proved to be all that both faces hold of the section, with nothing where the faces are proved to be apart
    (:func:`_apart`), or with a typed refusal. Point contacts are added to ``candidates``. ``shared`` are the corners
    that the two faces have in common."""
    from .quadric_supports import NEAR_APEX_REFUSAL, charts_support, steep_section
    plane, cone = (first, second) if isinstance(first.support, Plane) else (second, first)
    section = steep_section(plane.support, cone.support, tolerance, [path.curve for loop in cone.boundaries for path in loop])
    if section is None:
        return ()
    touches = list(section.touches())
    edges = [[path for loop in face.boundaries for path in loop] for face in (plane, cone)]
    common = {path.source_edge for path in edges[0]} - {None}
    joints = [path.curve for path in edges[1] if path.source_edge in common]

    def clipped(curves):
        return tuple(part for curve in curves for whole in clip(first, curve) for part in clip(second, whole))

    def published(curves, points=(), known=(), followed=None):
        """The answer, where every curve from end to end and every contact lies on both finite faces by one distance in
        space, and the faces are proved to be apart away from it, from the curves ``known`` and from what they have in
        common. Not so where chords have ``followed`` the section, up to a quarter of the tolerance from it, and have found
        all of it that both faces hold: then those stand for the curves."""
        faces = first, second
        held = (all(_held_throughout(face, curve, tolerance, check) for curve in curves for face in faces) if followed is None
                else all(on_face(face, curve.evaluate(t), tolerance) for curve in curves for t in (0., 1.) for face in faces)
                and all(_held_throughout(face, part, .75 * tolerance, check) for part in followed for face in faces))
        if not held:
            raise GeometryError(NEAR_APEX_REFUSAL)
        candidates[:] = [point for point in (*touches, *candidates, *points)
                         if all(on_face(face, point, tolerance) for face in faces)]
        near = [*curves, *known, *joints, *(LinePath(tuple(point), tuple(point)) for point in (*shared, *candidates))]
        if candidates and not section.level():
            near.append(LinePath(*section.lowest_ruling()))
        if followed is None and not _apart(section, plane, cone, near, tolerance, check):
            raise GeometryError(NEAR_APEX_REFUSAL)
        return tuple(curves)

    if section.level():
        # No circle was found. A rim within the tolerance of the plate all the way stands for it.
        return published([held for path in edges[1] if path.source_edge not in common and type(path.curve) is not LinePath
                          and _off_plane(path.curve, plane.support) <= tolerance
                          for held in _clip(plane, path.curve, tolerance, check)])
    lines = section.lines()
    if lines is not None:
        curves = clipped(LinePath(start, end) for start, end in lines)
        # Two faces that have an edge in common are joined there already. So are two that are tangent to each other along
        # the straight edge they both end on: they do not cross.
        joined = [[one.curve, other.curve] for one in edges[0] for other in edges[1]
                  if type(one.curve) is LinePath and type(other.curve) is LinePath and (
                      section.tangent or one.source_edge is not None and one.source_edge == other.source_edge)]
        free = lambda curves: [curve for curve in curves if not any(
            all(point_parameters(edge, curve.evaluate(t), tolerance=2 * tolerance) for edge in pair for t in (0., 1.))
            for pair in joined)]
        kept = free(curves)
        if section.tangent and (kept or curves and not joints) and section.width() > tolerance and not _ruling_holds(
                section, curves, kept, free(_parts_in_both(section, first, second, tolerance, check)[0]), tolerance):
            raise GeometryError(NEAR_APEX_REFUSAL)
        return published(kept, known=curves)
    parts, corners, cut = _parts_in_both(section, first, second, tolerance, check)
    if not parts:                                            # at most corners of a face that touch the section
        return published((), corners)
    candidates.clear()
    curves = clipped(charts_support(_read_from_tip(plane.support, cone.support, tolerance), plane.support, tolerance=tolerance,
                                    cancellation_check=lambda: (check() or False)).curves)
    if _same_stretches(section, curves, parts, tolerance) and all(
            any(math.dist(corner, point) <= tolerance for point in candidates)
            or any(point_parameters(curve, corner, tolerance=tolerance) for curve in curves) for corner in corners):
        return published(curves, followed=cut)
    raise GeometryError(NEAR_APEX_REFUSAL)


def _off_plane(curve, plane):
    """How far a curve can be from a plane at most, from its coefficients; infinite where it gives none."""
    normal = np.asarray(plane.normal) / np.linalg.norm(plane.normal)
    height = lambda point: float((np.asarray(point) - np.asarray(plane.origin)) @ normal)
    if type(curve) is EllipticArc:
        level, p, q = height(curve.center), float(normal @ curve.u_vector), float(normal @ curve.v_vector)
        angles = [curve.start_angle, curve.start_angle + curve.sweep_angle]
        low, high = min(angles), max(angles)
        angles += [t for k in (0, 1) for t in [low + (math.atan2(q, p) + k * math.pi - low) % math.tau] if t < high]
        return max(abs(level + p * math.cos(t) + q * math.sin(t)) for t in angles)
    if type(curve) in (LinePath, BezierPath):
        return max(abs(height(point)) for point in (curve.controls if type(curve) is BezierPath else (curve.start, curve.end)))
    return math.inf


def _held_throughout(face, curve, tolerance, check):
    """Whether a curve is proved to lie within the tolerance of a trimmed face from end to end, by one distance in space.

    A piece of it does so where no edge comes nearer to it than twice its distance from the support, so that it is inside
    the edges as its middle is; or where it stays beside one edge; or where its middle lies on the face with half its length
    to spare. Else it is halved, down to a small part of the tolerance."""
    support, edges = face.support, [path.curve for loop in face.boundaries for path in loop]
    near_support = ((lambda slack: segment_on_support(support, curve.start, curve.end, slack)) if type(curve) is LinePath
                    else (lambda slack: type(support) is Plane and _off_plane(curve, support) <= slack))
    slack = next((slack for slack in (tolerance / 64, tolerance / 4, tolerance) if near_support(slack)), None)
    tip = min(.25, tolerance / 4 / max(tolerance, float(np.linalg.norm(np.subtract(curve.evaluate(1.), curve.evaluate(0.))))))
    todo = [(0., tip), (tip, 1 - tip), (1 - tip, 1.)]        # most lines end on an edge and are clear of all in between
    for _ in range(1024):
        if not todo:
            return True
        check()
        lower, upper = todo.pop()
        a, b, off = _chord_bound(curve, lower, upper)
        middle, half = (lower + upper) / 2, float(np.linalg.norm(b - a)) / 2
        point, close = np.asarray(curve.evaluate(middle), dtype=float), edges
        if slack is not None:
            chord = LinePath(tuple(a), tuple(b))
            close = [edge for edge in edges if not _clear_of(chord, edge, off + 2 * slack)]
            if not close:                                    # all of it is inside, or all of it outside beside an edge
                if _inside_edges(face, _foot(support, point), tolerance):
                    continue
                close = edges
        if any(_beside(curve, lower, upper, edge, tolerance) for edge in close):
            continue
        room = tolerance - half - 2 * off
        try:
            if room > 0 and on_face(face, point, room):
                continue
        except GeometryError:                                # a band under the rounding of the face decides nothing
            pass
        if half + off <= tolerance / 256 or not lower < middle < upper or not on_face(face, point, tolerance):
            return False
        todo += [(lower, middle), (middle, upper)]
    return False


def _apart(section, plane, cone, known, tolerance, check):
    """Whether a plate and a cone patch are proved to come no nearer to each other than the tolerance.

    Not counted is what lies beside a curve or a point that is ``known``: up to twice as far as the
    plane stays within the tolerance of a rim beside the point where it touches it (1e-4 m on a radius of 2 m for a plate
    along the wall, more for one that is nearly square to the axis).

    The patch is halved, in angle or along its rulings, until each cell is clear: all of it is further than the tolerance
    from the plane, or it is off one of the two faces, because no edge of that face comes near and one point is off it. For
    a slanted cell it is enough that the strip of it near the plane is off (:meth:`SteepSection.strip`). A cell that both
    faces hold ends it, and so does a cell that stays open."""
    support, rim = cone.support, abs(float(section.slope))
    steep = 1 / section.lean if section.level() else math.sqrt(float(section.a2)) / rim
    beside = 2 * math.sqrt(2 * tolerance * rim * max(abs(float(s)) for s in section.ends) / steep)
    margin = 2 * max(tolerance, section.rounding)
    normal, origin = np.asarray(plane.support.normal), np.asarray(plane.support.origin)
    normal = normal / np.linalg.norm(normal)
    curves = [[path.curve for loop in face.boundaries for path in loop] for face in (plane, cone)]
    # a ball around a straight edge or a Bezier curve; nothing is known so fast of the others
    middles = [np.array([curve.evaluate(.5) for curve in own], dtype=float) for own in curves]
    halves = [np.array([math.dist(curve.start, curve.end) / 2 if type(curve) is LinePath
                        else max(math.dist(point, middle) for point in curve.controls) if type(curve) is BezierPath
                        else math.inf for curve, middle in zip(own, centres)]) for own, centres in zip(curves, middles)]
    edges = [np.arange(len(own)) for own in curves]

    def close(i, chord, reach, own):
        """The edges among ``own`` that may be as near to a chord as ``reach``."""
        centre, half = np.asarray(chord.evaluate(.5)), math.dist(chord.start, chord.end) / 2
        far = reach * (1 + 1e-9) + half + 1e-12 * float(np.abs(centre).max() + half)
        return [k for k in np.asarray(own)[np.linalg.norm(middles[i][own] - centre, axis=1) - halves[i][own] <= far]
                if not _clear_of(chord, curves[i][k], reach)]

    def clear(chord, point, bound):
        """Whether the points of the cone within ``bound`` of a chord and within the tolerance of the plane are all off one
        of the faces, as ``point`` is. On the way from it to them no foot on the plane passes an edge that is further from
        the chord than ``bound`` and the height of that way."""
        height = float((point - origin) @ normal)
        for i, face, foot, reach in ((0, plane, point - height * normal, bound + max(abs(height), tolerance)),
                                     (1, cone, point, bound)):
            if edges[i] is not None and not close(i, chord, reach + 2 * section.rounding, everything[i]) and not (
                    face.contains(LinePath(tuple(foot), tuple(foot)), 0., tolerance)):
                return True
        return False

    everything = edges
    todo = [(*section.angles, *section.ends, edges)]
    for _ in range(1024):
        if not todo:
            return True
        check()
        begin, end, s0, s1, edges = todo.pop()
        least, most, turning, along = section.heights(begin, end, s0, s1)
        if least > tolerance + section.rounding or most < -tolerance - section.rounding:
            continue
        angle, station = (begin + end) / 2, (s0 + s1) / 2
        radius, wide = rim * float(max(abs(s0), abs(s1))), abs(end - begin)
        length, middle = abs(float(s1 - s0)) * section.lean, np.asarray(section._on_cone(angle, station))
        if wide > 2:                                         # no chord stands for so much of a turn
            todo += [(begin, angle, s0, s1, edges), (angle, end, s0, s1, edges)]
            continue
        split = None                                         # in angle, or along the rulings
        if radius * wide <= beside or length <= beside:
            around = [np.asarray(section._on_cone(t, s)) for t in (begin, angle, end) for s in (s0, station, s1)]
            by = [np.reshape([np.linalg.norm(_nearest_on(curve, p) - p) <= beside for p in around], (3, 3)) for curve in known]
            passed = [around[k] for k in ((1, 4, 7) if radius * wide > length else (3, 4, 5))]
            if any(own.all() and _runs_along(curve, passed, beside) for curve, own in zip(known, by)):
                continue
            if any(own.all(axis=1).any() for own in by) and radius * wide > beside / 4:           # up to some angle
                split = True
            elif any(own.all(axis=0).any() for own in by) and length > beside / 4:                # up to some station
                split = False
        if radius * wide <= length:
            chord, bound = LinePath(section._on_cone(angle, s0), section._on_cone(angle, s1)), radius * wide / 2
        else:
            chord = LinePath(section._on_cone(begin, station), section._on_cone(end, station))
            bound = radius * wide * wide / 8 + length / 2
        # an edge that is twice as far as the cell reaches is no matter for its halves either
        reach = 2 * bound + margin
        edges = [own if own is None else close(i, chord, reach, own) for i, own in enumerate(edges)]
        height, off = float((middle - origin) @ normal), False
        for i, (face, point) in enumerate(((plane, middle - height * normal), (cone, middle))):
            if not off and edges[i] == [] and (face is cone or abs(height) <= bound + margin):
                edges[i] = None                              # held, and so are its halves
                off = not face.contains(LinePath(tuple(point), tuple(point)), 0., tolerance)
        strip = None if off or not any(edges) else section.strip(begin, end, s0, s1)
        if off or strip is not None and clear(LinePath(*strip[:2]), np.asarray(strip[2]), strip[3]) or (
                bound <= tolerance and any(edges) and clear(chord, middle, bound)):
            continue
        if edges == [None, None] and max(turning, along) <= tolerance:
            return False
        fine = [size <= tolerance / 16 for size in (radius * wide, length)]
        if all(fine):
            return False
        # an edge along the cell needs a narrower one, an edge across it a shorter
        outer = [chord.subcurve(0., .25), chord.subcurve(.75, 1.)]
        across = lambda: any(_clear_of(part, curves[i][k], reach) for i in (0, 1) for k in edges[i] or () for part in outer)
        if split is not None:
            pass
        elif radius * wide <= min(beside / 4, length) and known and across() or strip is not None and not known:
            split = False                                    # the strip gets shorter
        elif (least < -tolerance or most > tolerance) and not turning / 2 <= along <= 2 * turning:
            split = turning > along
        else:
            split = (radius * wide > length) == (not any(edges) or across())
        if fine[0 if split else 1]:
            split = not split
        todo += ([(begin, angle, s0, s1, edges), (angle, end, s0, s1, edges)] if split
                 else [(begin, end, s0, station, edges), (begin, end, station, s1, edges)])
    return False


def _runs_along(curve, points, beside):
    """Whether a curve that passes near the start, the middle and the end of a cell does so without leaving in between.

    A line does. Any other could reach the next point round the other side of the cone: so each part of it is proved to
    stay in a ball that has no room for that."""
    if type(curve) is LinePath:
        return True
    stations = [_closest(curve, point)[0] for point in points]
    for p, q, lower, upper in zip(points, points[1:], stations, stations[1:]):
        centre, reach = (p + q) / 2, float(np.linalg.norm(q - p)) + 2 * beside
        todo = [(min(lower, upper), max(lower, upper))]
        for _ in range(64):
            if not todo:
                break
            low, high = todo.pop()
            a, b, off = _chord_bound(curve, low, high)
            ends = max(float(np.linalg.norm(a - centre)), float(np.linalg.norm(b - centre)))
            if ends + off > reach:
                if low == high or ends - off > reach:
                    return False
                todo += [(low, (low + high) / 2), ((low + high) / 2, high)]
        if todo:
            return False
    return True


def _parts_in_both(section, first, second, tolerance, check):
    """What both faces hold of a :class:`SteepSection`: the parts of chords proved to follow all of it within a quarter
    of the tolerance, the points where a corner of a face only touches it, and those of the parts that end at an edge."""
    from .quadric_supports import NEAR_APEX_REFUSAL
    faces = first, second
    edges = [[path.curve for loop in face.boundaries for path in loop] for face in faces]
    fine = tolerance / 4 - section.rounding
    coarse = fine <= 0                                       # chords can then only prove that the faces are apart

    def judge(start, end, middle, bound):
        """Whether both faces hold a stretch. Where no edge of a face comes near, all of it is like its middle there."""
        chord, reach, held = LinePath(start, end), bound + 2 * max(tolerance, section.rounding), True
        if not bound < math.dist(start, end):
            return None
        for face, own in zip(faces, edges):
            if not all(_clear_of(chord, edge, reach) for edge in own):
                held = None
            elif not face.contains(LinePath(middle, middle), 0., tolerance):
                return False
        return held

    parts, touches, cut = [], [], []
    for start, end, *whole in section.chords(4 * section.rounding if coarse else fine, lambda: (check() or False), judge):
        chord = LinePath(start, end)
        if coarse:
            if whole or judge(start, end, start, 0.) is not False:
                raise GeometryError(NEAR_APEX_REFUSAL)
        elif whole:
            parts.append(chord)
        elif math.dist(start, end) <= tolerance:             # too short to cut: a point
            touches.append(start)
        else:
            for a, b in _clip_intervals(first, chord, tolerance, check, isolated_contacts=touches):
                piece = chord.subcurve(a, b)
                held = [piece.subcurve(u, v) for u, v in _clip_intervals(
                    second, piece, tolerance, check, isolated_contacts=touches)]
                parts += held
                cut += held
    # a part too short for a curve is a point, and an end that two chords share is none of its own
    touches += [part.evaluate(.5) for part in parts if math.dist(part.start, part.end) <= tolerance]
    parts = [part for part in parts if math.dist(part.start, part.end) > tolerance]
    corners = []
    for point in touches:
        if (not any(math.dist(point, corner) <= 4 * tolerance for corner in corners)
                and not any(point_parameters(part, point, tolerance=2 * tolerance) for part in parts)
                and all(on_face(face, point, tolerance) for face in faces)):
            corners.append(tuple(map(float, point)))
    return parts, corners, [part for part in cut if math.dist(part.start, part.end) > tolerance]


def _ruling_holds(section, curves, kept, parts, tolerance):
    """Whether the ruling along which a plate is tangent stands for ``parts``: what both faces hold of the section.

    A plate deeper by a last digit has two arms beside that ruling, up to 1e-7 m or so from it. What both faces hold of
    an arm they must hold of the ruling, up to that distance at an end. An edge of a face that runs between the two
    fails that. A ruling that is not ``kept``, because it runs along an edge of both, stands for no arm."""
    ends = lambda pieces: [sorted(float(section.first.axial(np.asarray(piece.evaluate(t)))) for t in (0., 1.))
                           for piece in pieces]
    slack, held, arms = 2 * section.width() + 4 * tolerance, ends(curves), ends(parts)
    return not (arms and len(kept) < len(curves)) and all(
        any(low - slack <= a and b <= high + slack for low, high in held) for a, b in arms)


def _same_stretches(section, curves, parts, tolerance):
    """Whether charts and chords hold the same stretches of a :class:`SteepSection`, by the ends of each in metres.

    Angles do not tell: along a ruling a step in angle of one rounding can be a step of any length. A chord may be a
    quarter of the tolerance off the section, so three quarters are left for each end and gap."""
    near = .75 * tolerance

    def chained(items):
        chains = []
        for item in items:
            chain = [*(tuple(map(float, item.evaluate(t))) for t in (0., 1.)), [item]]
            for other in chains[:]:
                for a, b in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    if math.dist(chain[a], other[b]) <= near:
                        chain = [chain[1 - a], other[1 - b], chain[2] + other[2]]
                        chains = [kept for kept in chains if kept is not other]
                        break
            chains.append(chain)
        return chains

    def holds(part, point):
        """Whether a chord follows the section past ``point``. A stretch taken as a whole is no close chord: by station."""
        low, high, station = (float(section.first.axial(np.asarray(p))) for p in (part.start, part.end, point))
        return bool(point_parameters(part, point, tolerance=tolerance)) or (
            min(low, high) < station < max(low, high) and math.dist(section.beside(point), section.beside(
                part.evaluate((station - low) / (high - low)))) <= tolerance)

    charts, stretches = chained(curves), chained(parts)
    if len(charts) != len(stretches):
        return False
    for start, end, own in charts:
        middle = max(own, key=lambda curve: math.dist(curve.evaluate(0.), curve.evaluate(1.))).evaluate(.5)
        for stretch in stretches:
            if any(holds(part, middle) for part in stretch[2]) and any(
                    math.dist(start, stretch[a]) <= near and math.dist(end, stretch[1 - a]) <= near for a in (0, 1)):
                stretches = [kept for kept in stretches if kept is not stretch]
                break
        else:
            return False
    return True


def _pair_paths_exact(first, second, model, tolerance, check, *, point_contacts=None, face_tolerances=None,
                      _shadow=None, _witness=None, cap_events=False):
    """The exact pair stage. With ``_shadow`` (a dict) it runs only the support stage, in full and
    with production's own coincidence test and overlap check, records ``_shadow["coincident"]``
    and returns None before clipping (the D3 / section 5 shadow of a certified pair)."""
    a, b = first.support, second.support
    family = ('plane_plane' if isinstance(a, Plane) and isinstance(b, Plane) else
              'plane_cylinder' if isinstance(a, (Plane, Cylinder)) and isinstance(b, (Plane, Cylinder))
              and (isinstance(a, Plane) or isinstance(b, Plane)) else
              'cylinder_cylinder' if isinstance(a, Cylinder) and isinstance(b, Cylinder) else 'other')
    _increment('intersection_pair_' + family)
    if isinstance(a, Plane) and isinstance(b, Plane):
        result = qualified_plane_plane(a, b, policy=model.tolerance)
        if not result.classified and result.diagnostics == ("ill_conditioned_plane_plane",):
            # Owner decision 12 (docs/coplanar-edge-joined.md): decided by edge, never by angle alone.
            # Decision 23: the band is decided on the EXACT stored planes (the diagnostic is a float classification).
            from fractions import Fraction
            sine2 = _stored_plane_sine2(a, b)
            if sine2 > Fraction(EDGE_JOINED_MAX_SINE)**2:
                raise GeometryError(f"ill_conditioned_plane_plane; {CoplanarEdgeJoin.ANGLE_OUTSIDE_BAND.value}")
            if not sine2 > Fraction(model.tolerance.angular)**2:
                # Codex z3 M2: exactly (within the policy angle) parallel stored planes are below the band. Main's
                # COINCIDENT route cannot take them either (its polygon backend re-runs the float predicate and
                # refuses the same pair), so they refuse typed, as main refused them untyped.
                raise GeometryError(f"ill_conditioned_plane_plane; {CoplanarEdgeJoin.ANGLE_BELOW_BAND.value}")
            if face_tolerances is None:
                face_tolerances = (_face_arrangement_tolerance(model, first),
                                   _face_arrangement_tolerance(model, second))
            strict = _owning_tolerance(tolerance, face_tolerances)
            if (max(float(tolerance), *(float(value) for value in face_tolerances)) > model.tolerance.length
                    or max(_domain_extent(first), _domain_extent(second)) > EDGE_JOINED_MAX_EXTENT):
                # Option A: only where every participating tolerance is the absolute one (default: faces up
                # to length/relative_length = 1000 m); the shared coplanar route is not certified above it.
                verdict = CoplanarEdgeJoin.SCALE_ABOVE_ABSOLUTE_TOLERANCE
            else:
                verdict = _near_coplanar_edge_join(first, second, strict, check)
            if verdict is not CoplanarEdgeJoin.EDGE_JOINED:
                raise GeometryError(f"ill_conditioned_plane_plane; {verdict.value}")
            # Zone contract (decisions 20-22): decided exactly on the projections of the stored trims onto the
            # first face's stored plane; the shared edges are emitted from the first face's stored curves.
            _mark_coincident(_shadow)
            provenance = []
            traces = _edge_joined_zones(first, second, strict, model, provenance, check)
            _certify_edge_joined_traces(traces, provenance, first, second, strict, check)
            # Owner decision 24 (polling contract): a cancelled or budget-exhausted batch never returns success from
            # this rule, whatever ran since the last face-loop poll: one unconditional check immediately before it.
            check()
            _increment('plane_plane_coplanar_edge_joined')
            return traces
        if not result.classified:
            raise GeometryError("; ".join(result.diagnostics))
        if result.kind is IntersectionKind.DISJOINT:
            return ()
        if result.kind is IntersectionKind.COINCIDENT:
            _mark_coincident(_shadow)
            return _coplanar_traces(first, second, tolerance, check, model)
        component = result.components[0]
        point, direction = np.asarray(component.witnesses[0]), np.asarray(component.direction)
        boxes = (_domain_bounds(first), _domain_bounds(second))
        extent = max(np.linalg.norm(lo-point)+np.linalg.norm(hi-point) for lo, hi in boxes)+1.
        paths = (LinePath(tuple(point-extent*direction), tuple(point+extent*direction)),)
    elif isinstance(a, ExtrudedSurface) or isinstance(b, ExtrudedSurface):
        from .extruded_pair_supports import extruded_pair_support
        result = extruded_pair_support(a, b, tolerance=tolerance, cancellation_check=lambda: (check() or False))
        if result.coincident:
            _mark_coincident(_shadow)
            return _coplanar_traces(first, second, tolerance, check, model)
        paths = (*result.curves, *(LinePath(start, end) for start, end in result.segments))
    elif isinstance(a, Cone) or isinstance(b, Cone):
        from .quadric_supports import SupportIntersection, cone_support
        plane, cone = (a, b) if isinstance(a, Plane) else (b, a)
        beside_tip = _beside_end_tip(plane, cone, tolerance) if isinstance(plane, Plane) else None
        try:
            if beside_tip and point_contacts is not None:
                result = SupportIntersection()              # ``_steep_curves`` alone answers
            elif isinstance(plane, Plane):
                result = cone_support(plane, _read_from_tip(plane, cone, tolerance), tolerance=tolerance,
                                      cancellation_check=lambda: (check() or False))
            else:
                result = cone_support(a, b, tolerance=tolerance, cancellation_check=lambda: (check() or False))
        except (np.linalg.LinAlgError, ZeroDivisionError):
            if not isinstance(a, Plane) and not isinstance(b, Plane):
                raise
            result = SupportIntersection()                   # a parabola to rounding has no ellipse: ``_steep_curves``
        if result.coincident:
            _mark_coincident(_shadow)
            return _coplanar_traces(first, second, tolerance, check, model)
        paths = (*result.curves, *(LinePath(start, end) for start, end in result.segments))
    elif (isinstance(a, Plane) and isinstance(b, Cylinder)) or (isinstance(a, Cylinder) and isinstance(b, Plane)):
        plane, cylinder = (a, b) if isinstance(a, Plane) else (b, a)
        pair = (first.face_id, second.face_id)
        # Supports are qualified per pair, before anything is accumulated, with the STRICTEST owning-face tolerance
        # (never larger than the pair tolerance) against the stored plane and cylinder.
        if face_tolerances is None:
            face_tolerances = (_face_arrangement_tolerance(model, first), _face_arrangement_tolerance(model, second))
        strict = _owning_tolerance(tolerance, face_tolerances)
        result = plane_cylinder_support(plane, cylinder, tolerance=strict,
                                        cancellation_check=lambda: (check() or False), face_pair=pair)
        from .plane_ruled import qualify_plane_cylinder_result
        qualify_plane_cylinder_result(result, plane, cylinder, strict, pair)
        if _shadow is None and getattr(result,"cap_source",None) is not None:
            from .r4_trim_membership import trim_membership_enabled
            if trim_membership_enabled():
                from .r4_generated_event import clip_axis_normal_cap, clip_axis_normal_cap_sections
                plate, side = (first,second) if isinstance(a, Plane) else (second,first)
                if cap_events:
                    sections = clip_axis_normal_cap_sections(plate,side,result.cap_source,strict,check,allow_partial=True)
                    return tuple(event for _,event in sections)
                clipped = clip_axis_normal_cap(plate,side,result.cap_source,strict,check)
                if clipped is None:
                    return ()
                curve,event = clipped
                return (event if cap_events else curve,)
        paths = (*result.curves, *(LinePath(start, end) for start, end in result.segments))
    else:
        # The policy runs in the T2b shadow too (refusal parity: a contact exact planning refuses is refused there);
        # the shadow then only records coincidence, which an admitted mitre never is.
        # S1: a witnessed pair (``_witness``, only from :func:`_witnessed_pair`) takes its plan's support.
        from .r4_trim_membership import TrimMembershipRefusal, trim_membership_enabled
        from .r4_angular_patch import angular_patch_enabled
        if angular_patch_enabled() and type(a) is Cylinder and type(b) is Cylinder:
            from .exact_predicates import exact_cross, exact_vector
            if any(exact_cross(exact_vector(a.axis),exact_vector(b.axis))):
                raise TrimMembershipRefusal(min(first.face_id,second.face_id),"native_cylinder_trace",
                                            "finite face placement requires the authored branch graph")
        r4_cylinders = trim_membership_enabled() and type(a) is Cylinder and type(b) is Cylinder
        if r4_cylinders:
            from .r4_coincident_cylinders import certified_rectangle_paths, exact_coincident_supports
            if exact_coincident_supports(a, b):
                if _witness is not None:
                    raise _WitnessRefusal()
                check()
                _mark_coincident(_shadow)
                return certified_rectangle_paths(first, second, model, tolerance,
                    check=check, source_contacts=cap_events, point_contacts=point_contacts)
        result = (_undecidable_contact_support(first, second, tolerance) if _witness is None
                  else _witness.support)
        if result is None:
            from .r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
            caller_failed = []

            def tracked():
                # Codex tripod r2: a failure of the planner's own check, whatever its type, is never rescued.
                try:
                    return bool(check())        # Codex tripod r3: the truth value is the caller's too
                except BaseException:
                    caller_failed.append(True)
                    raise
            try:
                result = cylinder_cylinder_support(a, b, tolerance=tolerance, cancellation_check=tracked,
                                                   _missing_contacts=False)
            except NonparallelCylinderCertificateRefusal as refusal:
                if caller_failed:
                    raise
                result = _refused_mitre_support(first, second, tolerance)
                if result is None:
                    from .r4_unproved_answer import opt_in_on
                    if refusal.reason != "isolated_correspondence" or opt_in_on():
                        raise
                    # Owner decision 207 (1): last, so every pair the mitre support answers keeps that answer.
                    result = cylinder_cylinder_support(a, b, tolerance=tolerance, cancellation_check=tracked)
        if result.coincident and _witness is not None:
            raise _WitnessRefusal()                 # S1 exit X2: a witnessed pair never takes the coincident route
        if result.coincident:
            if r4_cylinders:
                pair = tuple(sorted((first.face_id, second.face_id)))
                raise TrimMembershipRefusal(pair[0], "coincident_rectangle",
                                            f"faces {pair}: support coincidence is tolerance-only")
            _mark_coincident(_shadow)
            try:
                rectangles = _rectangular_cylinder(first, tolerance) and _rectangular_cylinder(second, tolerance)
            except TrimMembershipRefusal:
                # A typed shape refusal (e.g. the R/16 copy bound, owner decision 9) stands unless the certified
                # route, which binds the authored trims and does not use the tolerance shape check, proves that
                # the two authored rectangles have no contact at all.
                if _certified_empty(first, second, model, tolerance, check):
                    return ()
                raise
            if rectangles:
                legacy = _coincident_cylinder_rectangles(first, second, model, tolerance)
                return _certified_empty_or(legacy, first, second, model, tolerance, check)
            return _coplanar_traces(first, second, tolerance, check, model)
        paths = (*result.curves, *(LinePath(start, end) for start, end in result.segments))
    if _shadow is not None:
        return None
    candidates=list(getattr(result,'points',()))
    def clip(domain,curve):
        if point_contacts is None:
            return _clip(domain,curve,tolerance,check)
        return tuple(curve.subcurve(a,b) for a,b in _clip_intervals(
            domain,curve,tolerance,check,isolated_contacts=candidates))
    with _timed_phase('intersection_clipping'):
        curves=tuple(part for path in paths for clipped in clip(first,path)
                     for part in clip(second,clipped))
    def record(proved=False):
        """Add the points that both faces hold, or are ``proved`` to hold; whether there are any."""
        held=False
        for point in () if point_contacts is None else candidates:
            check()
            station=LinePath(tuple(point),tuple(point))
            if proved or first.contains(station,0.,tolerance) and second.contains(station,0.,tolerance):
                held=True
                if (not any(point_parameters(curve,point,tolerance=tolerance) for curve in curves)
                        and not any(np.linalg.norm(np.asarray(point)-old)<=tolerance for old in point_contacts)):
                    point_contacts.append(tuple(point))
        return held
    end_tip = [(other, face) for other, face in ((first, second), (second, first))
               if _is_end_tip(face.support) and type(other.support) in (Plane, Cylinder, Cone)]
    if curves and end_tip:
        _require_whole_cuts((first, second), curves, tolerance)
    # (without a list for contacts the ordinary answer stands: a contact in it could not be told)
    pointed = not curves and point_contacts is not None and {type(a), type(b)} == {Plane, Cone}
    if pointed and beside_tip is not None or not record() and pointed:
        candidates.clear()
        with _timed_phase('intersection_clipping'):
            used=[{vertex for loop in face.boundaries for path in loop if path.source_edge is not None
                   for vertex in (model.edges[path.source_edge].start,model.edges[path.source_edge].end)}
                  for face in (first,second)]
            shared=[tuple(map(float,model.vertices[vertex].position)) for vertex in used[0] & used[1]]
            curves=_steep_curves(first,second,clip,candidates,tolerance,check,shared)
        # a corner that the two faces share is no contact of its own
        candidates[:]=[point for point in candidates if not any(math.dist(point,corner)<=2*tolerance for corner in shared)]
        record(proved=True)
    for other, panel in end_tip:
        _require_cut_at_every_side(other, panel, curves, tolerance)
    return curves


#: S1: the code objects of main's own call chains from ``_pair_paths`` to the K6 refusal, bound at import: directly
#: through the exact stage, or through the real T2b route's shadow. A replaced, wrapped or overridden link (a route
#: double, an instance ``pair``, a monkeypatched stage) is not main's chain, and its refusal is not witnessed.
_MAIN_REFUSAL_CHAINS = (
    (_pair_paths.__code__, _pair_paths_exact.__code__, _undecidable_contact_support.__code__),
    (_pair_paths.__code__, _TopologyRoute.pair.__code__, _pair_paths_exact.__code__,
     _undecidable_contact_support.__code__),
)


def _mains_contact_refusal(error):
    """Whether ``error``, caught in :func:`_pair_paths`, is main's own K6 refusal for this call's pair: exactly
    ``GeometryError(UNDECIDABLE_CONTACT)``, raised in :func:`_undecidable_contact_support` and propagated along one of main's own
    call chains (:data:`_MAIN_REFUSAL_CHAINS`, every frame of the traceback). A refusal-shaped exception from the
    caller's ``check``, a nested query or a route double is not, and propagates unchanged."""
    if type(error) is not GeometryError:
        return False
    codes, frame = [], error.__traceback__
    while frame is not None:
        codes.append(frame.tb_frame.f_code)
        frame = frame.tb_next
    if not any(len(codes) == len(chain) and all(code is link for code, link in zip(codes, chain))
               for chain in _MAIN_REFUSAL_CHAINS):
        return False
    # Contents only after provenance: a foreign error's args may not support ``==`` (an array, say).
    return len(error.args) == 1 and type(error.args[0]) is str and error.args[0] == UNDECIDABLE_CONTACT


class _ThreadRouteFailure(GeometryError):
    """A refusal raised by the opt-in thread route itself (never by geometry): typed for the caller, and never a
    plain refusal for any boundary of the route, so it cannot lead to a serial repeat. Defined here, not in the
    route module, so that "the route could not be loaded" carries the same provenance."""


def _thread_switch_set():
    """Whether the opt-in thread route is asked for (``ANYGEOMETRY_PLANNING_THREADS`` neither unset, empty nor 0)."""
    try:
        return os.environ.get('ANYGEOMETRY_PLANNING_THREADS') not in (None, '', '0')
    except Exception as exc:
        raise _ThreadRouteFailure("the thread planning switch (ANYGEOMETRY_PLANNING_THREADS) could not be read") from exc


def _thread_route(name):
    """A function of the opt-in thread route (``ANYGEOMETRY_PLANNING_THREADS``). The route module is loaded here
    and nowhere else, so that a failure to load it is a typed refusal instead of a raw import error."""
    try:
        from importlib import import_module
        return getattr(import_module('._planning_threads', __package__), name)
    except Exception as exc:
        raise _ThreadRouteFailure("the thread planning route (ANYGEOMETRY_PLANNING_THREADS) could not be loaded; "
                                  "unset the switch to plan on the serial route") from exc


def plan_intersections(model, operands, *, policy, reuse=None, _parallel_control=None, _closed_cuts=True):
    """Plan intersections between the complete original operand set, read-only.

    ``reuse`` (opt-in): an :class:`~anygeometry.intersection_reuse.IntersectionReuse` that remembers finished steps
    from call to call. The plan, or the refusal, is the one of a call without it.
    ``_closed_cuts=False``: for callers inside the package that cannot use a plan of ``closed_section_cuts``."""
    operands = tuple(operands)
    if reuse is not None:
        import sys
        # Without an import of the module: the parallel planner follows the imports of this function to all code that
        # a worker can run, and a worker never runs the store. Who has a store has loaded its module.
        owner = sys.modules.get('anygeometry.intersection_reuse')
        if owner is None or type(reuse) is not owner.IntersectionReuse:
            raise GeometryError("reuse must be an IntersectionReuse or None")
        reuse._opened()
    if _thread_switch_set():
        # The thread switch is validated here, before any route is chosen, so an unsupported value or both
        # parallel switches refuse identically on the existing-material, bounded and general routes.
        _thread_route('validate_switches')()
    from .bounded_nurbs import call_note
    from .intersections import _normalize_operand, _require_ordinary_operands
    handles = tuple(sorted(set(_normalize_operand(model, value) for value in operands)))
    _require_ordinary_operands(model, handles)
    from .r4_trim_membership import trim_membership_enabled
    if trim_membership_enabled():
        from .intersections import _reaches_past_patch, _require_plan_past_patch
        if _reaches_past_patch(model, handles):
            _require_plan_past_patch(model, handles)
    effective = _policy(policy)
    mode = resolve_planning_mode(effective)         # once per planning call (ADR-T2 v2 section 1)
    seam = resolve_seam_policy(effective)           # once per planning call (RS-0)
    # Made here: the parallel planner takes it only from the code of this function (_planning_host._stage_descriptor).
    preparation = lambda:dict(operands=[list(h.key) for h in handles],seam=seam,
        policy={name:(effective.intent.value if name=='intent' else getattr(effective,name))
            for name in ('intent','face_connections','member_connections','member_face_connections','planning_mode','seam_policy')})
    note = None
    if (_closed_cuts and _parallel_control is None and not _thread_switch_set() and not _r4_routes_active()
            and not r3_source_stations.enabled() and os.environ.get('ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING') != '1'):
        note = call_note(model, operands, handles, effective, mode, seam)
    # With closed cuts the plan may take a second attempt: no edit may begin from the first one on (see ``unedited``).
    with nullcontext() if note is None else model._noting_edits() as edited:
        try:
            return _plan_by_route(model, operands, handles, policy, effective, mode, seam, reuse, _parallel_control, note,
                                  preparation)
        except GeometryError as refusal:
            plan = None if note is None or not note.open else _closed_cut_plan(model, note, refusal, reuse)
            if plan is None:
                raise
            if any(type(contact) is MemberEndContact for contact in plan.contacts) and edited():
                raise GeometryError("geometry changed during intersection planning")
            return plan


def _closed_cut_plan(model, note, refusal, reuse):
    """After a refusal: the plan with closed cuts of NURBS faces, or ``None``. The module is loaded here and in apply only."""
    from importlib import import_module
    plan = import_module('.closed_section_cuts', __package__).plan_after_refusal(
        model, note.handles, note.copy, note, refusal, lambda cuts: _plan_intersections(
            model, note.handles, policy=note.copy, _note=note, _rings=cuts))
    if plan is not None and reuse is not None and not note.stored:
        reuse._decline("the route for closed cuts")
    return plan


def _plan_by_route(model, operands, handles, policy, effective, mode, seam, reuse, _parallel_control, note, preparation):
    """The plan of the first route that takes the call. ``note``: see ``bounded_nurbs.CallNote``."""
    from .preparation_epochs import _epoch_plan_required,_issue_native_plan
    from .native_support_snapshots import capture_native_supports
    from .bounded_nurbs import handles_bounded, plan_bounded
    # The existing-material and bounded routes are mode-agnostic: they plan (and apply) exactly as
    # in exact mode and return state-E plans without any mode in their stored policy.
    # They check and call back through the caller's policy object (identity preserved); only the
    # plan they store gets the mode-free copy.
    stored = _mode_agnostic(effective)
    from .existing_material_preparation import try_plan_existing
    existing = try_plan_existing(model, handles, effective, stored_policy=stored)
    if existing is not None:
        if reuse is not None:
            reuse._decline("the existing-material route")
        return existing
    native=capture_native_supports(model) if _epoch_plan_required(model) else None
    if effective.face_connections and handles_bounded(model, handles):
        plan = plan_bounded(model, handles, effective, stored_policy=stored, **({} if note is None else {'note': note}))
        if native is not None:
            if capture_native_supports(model) != native:
                raise GeometryError('bounded epoch source native geometry changed during planning')
        if reuse is not None:
            reuse._decline("the bounded NURBS route")
        return plan
    if native is not None and any(kind not in ('plane','cylinder') for _,kind,_ in native):
        raise GeometryError('epoch planning native support binding is unavailable')
    junction_policy = _junction_bounds_policy(False) if effective.max_predicates is not None else nullcontext()
    # The shared-vertex seams are decided on the model, which a stage of a parallel route does not have.
    serial = seam == "shared_vertex"
    parallel = not serial and os.environ.get('ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING') == '1'
    if reuse is not None and (parallel or not serial and _thread_switch_set()):
        reuse._decline("a parallel planning route")     # they transport their own stages; the store stays as it is
        reuse = None
    with root_isolation_memo(), _timed_phase('intersection_planning'), junction_policy:
        # Parallel remains experimental and explicitly opt-in.
        if parallel:
            from ._planning_document_scope import _plan_intersections as scoped_plan
            from ._planning_host import qualified_plan
            plan=qualified_plan(model,_parallel_control,
                lambda:_plan_intersections(model,operands,policy=policy,_planning_mode=mode,_seam_policy=seam),
                lambda stages:scoped_plan(model,operands,policy=policy,_planning_mode=mode,_seam_policy=seam,_stages=stages),
                policy=effective,mode=mode,eligible=native is None,
                serial_replay=lambda poll:_plan_intersections(model,operands,policy=policy,_planning_mode=mode,_seam_policy=seam,_replay_poll=poll),
                preparation=preparation)
        elif not serial and _thread_switch_set():
            # Opt-in in-process thread dispatch of the pair and face stages (prototype). The route decides
            # everything inside its one boundary: planning stays on the serial call (stages None) whenever
            # the call is not eligible; a threaded attempt that ends with a plain geometry refusal is
            # discarded whole and planning is repeated serially; any other failure of the route is a typed
            # GeometryError.
            plan=_thread_route('route')(model,effective,mode,native,
                lambda stages:_plan_intersections(model, operands, policy=policy, _planning_mode=mode,
                                                  _seam_policy=seam, _stages=stages))
        elif reuse is not None:
            plan=reuse._plan(model,effective,mode,native,
                lambda session:_plan_intersections(model, operands, policy=policy, _planning_mode=mode,
                                                   _seam_policy=seam, _reuse=session, _note=note), note=note)
        else:
            plan=_plan_intersections(model, operands, policy=policy, _planning_mode=mode, _seam_policy=seam, _note=note)
    if native is not None:
        if (capture_native_supports(model)!=native or model.model_id!=plan.model_id or
                model.revision!=plan.revision or to_dict(model)['checksum']['value']!=plan.source_checksum):
            raise GeometryError('geometry or native support changed during epoch planning')
        _issue_native_plan(plan,native)
    return plan


def _preparation_policy(policy, seam_policy):
    policy = _policy(policy)
    if type(seam_policy) is not str or seam_policy not in SEAM_POLICIES:
        raise GeometryError(f"intersection seam policy {seam_policy!r} is not supported")
    if policy.seam_policy is not None:
        # State E stores the seam axis only in route fields.
        policy = replace(policy, seam_policy=None)
    return policy


def _plan_intersections(model, operands, *, policy, _planning_mode="exact", _certificate_policy=None,
                        _seam_policy="baseline", _stages=None, _replay_poll=None, _reuse=None, _note=None, _rings=None):
    policy = _preparation_policy(policy, _seam_policy)
    route = None
    if _planning_mode == "topology_certified":
        route = _TopologyRoute(model, _certificate_policy)
        route.started()
    elif _planning_mode != "exact":
        raise GeometryError(f"intersection planning mode {_planning_mode!r} is not supported")
    with model._noting_edits() as edited:
        return _prepare_intersections(model, operands, policy=policy, route=route,
                                      _seam_policy=_seam_policy, _stages=_stages, _replay_poll=_replay_poll,
                                      _edited=edited, _reuse=_reuse, _note=_note, _rings=_rings)


def _plan_exact_intersections(model, operands, *, policy, _seam_policy, _stages):
    # The qualified candidate enters the same planner frame as the serial call (main's route).
    return _plan_intersections(model, operands, policy=policy, _planning_mode="exact",
                               _seam_policy=_seam_policy, _stages=_stages)


def _r4_routes_active():
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    return trim_membership_enabled() or angular_patch_enabled()


def _prepare_intersections(model, operands, *, policy, route,
                           _seam_policy, _stages, _replay_poll, _edited, _reuse=None, _note=None, _rings=None):
    # ``_rings``: the closed cuts of NURBS faces that ``closed_section_cuts`` has proved; their pairs are passed over here.
    from .intersections import _normalize_operand

    if route is None and policy.planning_mode is not None:
        # State E carries no route field anywhere, including the stored policy.
        policy = replace(policy, planning_mode=None)
    if policy.intent not in (ConnectionIntent.CONNECT, ConnectionIntent.IMPRINT, ConnectionIntent.REUSE_EXISTING):
        raise GeometryError("intersection preparation requires CONNECT, IMPRINT or REUSE_EXISTING intent")
    revision, checksum, units = model.revision, to_dict(model)["checksum"]["value"], model.units
    handles = tuple(sorted(set(_normalize_operand(model, item) for item in operands)))
    faces, members = set(), set()
    for handle in handles:
        if handle.kind == "face":
            faces.add(handle.id)
        elif handle.kind == "sheet":
            faces.update(model.face_uses[use_id].face_id for use_id in model.sheets[handle.id].face_use_ids)
        elif handle.kind == "member":
            members.add(handle.id)
        else:
            raise GeometryError("intersection batch operands must be faces, sheets or members")
    from .boundary_contacts import bilinear_boundary, plane_boundary_contacts
    from .r4_angular_patch import AngularPatchRefusal
    from .r4_trim_membership import TrimMembershipRefusal
    from ._covering_patch import PAST_WITH_OTHER_CHART
    from .material_arrangement import StoredPatchOf
    domains, boundary_only, other_chart = {}, {}, None
    for face_id in sorted(faces):
        try:
            domains[face_id] = MaterialDomain.from_model(model, face_id)
        except TrimMembershipRefusal as refusal:
            if refusal.predicate != "outline_past_patch" or refusal.reason != PAST_WITH_OTHER_CHART:
                raise
            # Refused in any case, after what the stored patch itself refuses first.
            domains[face_id], other_chart = MaterialDomain.from_model(model, StoredPatchOf(face_id)), other_chart or refusal
        except AngularPatchRefusal:
            raise
        except GeometryError:
            boundary_only[face_id] = bilinear_boundary(model, face_id)
    from .nurbs import NurbsSurface
    # Faces on one identical NURBS surface: no trace between them, but a proof that they need none.
    neighbours = {}
    if policy.face_connections:
        from .existing_material_preparation import neighbour_groups, prove_neighbours
        neighbours = {face_id: group for group in neighbour_groups(model, [
            face_id for face_id, domain in domains.items() if type(domain.support) is NurbsSurface])
            for face_id in group}
    read_faces = {face_id: model.faces[face_id] for face_id in sorted(faces)} if neighbours else {}
    if getattr(_stages,'in_process',False):
        # Thread route: only audited effective domains reach a stage (otherwise the serial route).
        _stages.admit_domains(domains,boundary_only)
    traces = {face_id: [] for face_id in faces}
    points = {face_id: [] for face_id in faces}
    face_contacts=[]
    examined = 0
    candidate_pairs = 0
    if _rings is not None:                  # one account for both tries
        if checksum != _rings.source:
            raise GeometryError("geometry changed during intersection planning")
        examined, candidate_pairs = _note.counts()
    if _note is not None:
        _note.source, _note.counts = checksum, lambda: (examined, candidate_pairs)
    # Decision 102: with an R4 context on, the planned faces as read here; a poll whose callback edits one of them
    # (committed, or inside an open transaction, where the revision does not move) ends the plan.
    r4_faces = {face_id: model.faces[face_id] for face_id in faces} if _r4_routes_active() else None
    has_stand_in = False
    def unedited(stand_in=False):
        # A member's end that stands for a contact is decided on the model itself, so no edit may begin during the
        # request, also none that is rolled back. Every other plan keeps the source check at the end.
        nonlocal has_stand_in
        has_stand_in = has_stand_in or stand_in
        if has_stand_in and _edited():
            raise GeometryError("geometry changed during intersection planning")
    def check_cancellation():
        poll()
        unedited()
    def poll():
        if _stages is not None:
            # Host-only polling wraps caller errors so they cannot become a
            # qualification refusal/serial replay. The policy itself is retained.
            _stages.check_deadline()
        elif _replay_poll is not None:
            # Host fallback retains its original absolute deadline and passive
            # signal; numerical counters and the caller policy are unchanged.
            _replay_poll()
        elif policy.cancellation_check is not None:
            question = policy.cancellation_check if _note is None else lambda: _note.truth(_note.ask(policy.cancellation_check))
            if (question() if _reuse is None else _reuse.poll(question)):
                raise GeometryError("intersection planning cancelled")
            if _rings is not None:
                _rings.asked(model, _note)
            if r4_faces is not None and (model.revision != revision or any(
                    face_id not in model.faces or model.faces[face_id] is not face
                    for face_id, face in r4_faces.items())):
                # The R4 routes read live model faces: end here, with the final source check's error, instead of
                # failing on a missing face.
                raise GeometryError("geometry changed during intersection planning")
    def check_pair():
        nonlocal candidate_pairs
        check()
        candidate_pairs += 1
        if policy.max_candidate_pairs is not None and candidate_pairs > policy.max_candidate_pairs:
            raise GeometryError(
                f"intersection planning exceeds maximum_candidate_pairs={policy.max_candidate_pairs}")
    def check():
        nonlocal examined
        examined += 1
        check_cancellation()
        if policy.max_predicates is not None and examined > policy.max_predicates:
            raise GeometryError("intersection planning predicate budget exhausted")
    domain_bounds = {face_id: _domain_bounds(domain) for face_id, domain in domains.items()}
    lengths = {face_id: float(np.linalg.norm(hi-lo))
               for face_id, (lo, hi) in domain_bounds.items()}
    if policy.face_connections:
        for face_id, corners in boundary_only.items():
            lo1, hi1 = np.min(corners, axis=0), np.max(corners, axis=0)
            for other_id, domain in domains.items():
                check()
                lo2, hi2 = domain_bounds[other_id]
                tolerance = model.tolerance.effective_length(max(
                    float(np.linalg.norm(hi1-lo1)), lengths[other_id]))
                if np.any(hi1 < lo2-tolerance) or np.any(hi2 < lo1-tolerance):
                    continue
                check_pair()
                traces[other_id].extend(plane_boundary_contacts(
                    model, face_id, corners, domain, tolerance, check))
        for first, second in combinations(sorted(boundary_only), 2):
            a, b = np.asarray(boundary_only[first]), np.asarray(boundary_only[second])
            tolerance = model.tolerance.effective_length(max(
                float(np.linalg.norm(np.ptp(a, axis=0))), float(np.linalg.norm(np.ptp(b, axis=0)))))
            if np.all(a.max(axis=0) >= b.min(axis=0)-tolerance) and np.all(b.max(axis=0) >= a.min(axis=0)-tolerance):
                check_pair()
                raise GeometryError("intersecting nonplanar Coons supports require a qualified surface predicate")
    if members and policy.member_face_connections and boundary_only:
        # These compatibility surfaces have no general axis/support predicate.
        # Never silently omit a requested beam/shell relation.
        raise GeometryError("member intersections with nonplanar Coons supports are unsupported")
    from .runtime_diagnostics import _increment
    ordered_faces = sorted(domains)

    def account_skipped(count):
        """Preserve logical predicate charges; poll cancellation in bounded chunks."""
        nonlocal examined
        while count > 0:
            step = min(count, 4096)
            examined += step
            check_cancellation()
            if policy.max_predicates is not None and examined > policy.max_predicates:
                raise GeometryError("intersection planning predicate budget exhausted")
            count -= step

    def candidate_face_pairs():
        """The pairs of ``combinations(sorted(domains), 2)`` that can pass the final box predicate, in that order.

        A conservative sorted sweep with the WIDEST pair tolerance (the pair
        tolerance is monotone in the longer face's length, so it never rejects a pair the exact predicate keeps).
        Rejected pairs are charged to the logical predicate budget and the cancellation poll as before; the exact
        per-pair predicate below is unchanged and decides every candidate, so the candidate sequence equals the
        exhaustive one.
        """
        if not policy.face_connections or len(ordered_faces) < 2:
            return
        # Explicit ceilings retain lazy traversal and its refusal order;
        # building a dense candidate list must not precede a small budget.
        if policy.max_predicates is not None or policy.max_candidate_pairs is not None:
            yield from combinations(ordered_faces, 2)
            return
        longest, shortest = max(lengths.values()), min(lengths.values())
        wide = max(model.tolerance.effective_length(longest), model.tolerance.effective_length(shortest))
        count = len(ordered_faces)
        _increment("batch_face_pairs_total", count * (count - 1) // 2)
        from .intersection_candidates import swept_face_pairs
        def poll():
            check_cancellation()
        positions = {face: i for i, face in enumerate(ordered_faces)}
        last_ordinal = -1
        with _timed_phase('intersection_candidates'):
            selected_pairs = swept_face_pairs(domain_bounds, wide, poll=poll)
        for first, second in selected_pairs:
            i, j = positions[first], positions[second]
            ordinal = i * (2 * count - i - 1) // 2 + j - i - 1
            account_skipped(ordinal - last_ordinal - 1)
            last_ordinal = ordinal
            _increment("batch_face_pairs_candidates")
            yield first, second
        account_skipped(count * (count - 1) // 2 - last_ordinal - 1)

    stage_pairs=[]
    from .r4_angular_patch import angular_patch_enabled
    from .r4_trim_membership import trim_membership_enabled
    cap_events_enabled = angular_patch_enabled() and trim_membership_enabled()
    from . import r4_stored_ruling_join as stored_ruling_join

    join_rulings = stored_ruling_join.enabled()
    if join_rulings and (not cap_events_enabled or not r3_source_stations.enabled() or _stages is not None):
        raise GeometryError("stored ruling join needs the serial R3 and R4 certified routes")
    existing_pairs = {}
    existing_cap_edges = set()
    coincident_contacts = []
    skew_contacts = []
    tangent_faces, tangent_ports = set(), set()
    if cap_events_enabled and model.interior_edges:
        from .r4_interior_batch import existing_cap_pairs
        existing_pairs = existing_cap_pairs(model,domains,check)
    if cap_events_enabled and model.sheets:
        from .r4_retained_caps import existing_retained_cap_pairs
        existing_pairs.update(existing_retained_cap_pairs(model,domains,check))
    def arrangement_trace(value, owners):
        if cap_events_enabled:
            from .r4_cap_contact_split import CoincidentCapSplit
            from .r4_coincident_cylinders import CoincidentBoundaryContact
            from .r4_generated_event import CapTraceEvent
            from .r4_ruling_contact_split import is_ruling_split
            if type(value) in (CoincidentBoundaryContact, CoincidentCapSplit) or is_ruling_split(value):
                coincident_contacts.append(value)
                return None
            if isinstance(value,CapTraceEvent):
                path = ArrangementPath(value.curve,owners=owners,event=value)
                if r3_source_stations.enabled() and all(point is not None for point in value.source_vertices):
                    stations = tuple(map(r3_source_stations.Station.stored,value.source_vertices))
                    return r3_source_stations.bound_path(path,value.curve,*stations,cap_source=value)
                return path
        return ArrangementPath(value,owners=owners)

    proved_neighbours = set()

    def prove_group(group):
        """Every pair of the group, also those with boundary boxes apart: a face can lie in the bulge of another.
        For the same reason a face of another support must be clear of the whole faces, not of their boundary."""
        def current(step=check):
            step()
            if model.revision != revision or any(model.faces.get(face_id) is not face
                                                 for face_id, face in read_faces.items()):
                raise GeometryError("geometry changed during intersection planning")
        prove_neighbours(model, group, policy.intent, current, lambda: current(check_pair))
        def apart(first, second, tolerance):
            return bool(np.any(first[1] < second[0]-tolerance) or np.any(second[1] < first[0]-tolerance))
        def boxes(face_id):
            """The box of the boundary and one of the whole face, which holds what the surface may be off its edges."""
            box = domain_bounds[face_id] if face_id in domains else (
                np.min(boundary_only[face_id], axis=0), np.max(boundary_only[face_id], axis=0))
            low, high = box
            # The stored surface: a nearly flat Coons face is planned as a plane, but its middle can be further off.
            # Only on a plane does the boundary box hold the face; a cone can have its apex inside one rim.
            surface = read_faces[face_id].surface
            if type(surface) is CoonsSurface and surface.has_boundaries:
                bounds = _coons_box(surface)
                low, high = np.minimum(low, bounds[0]), np.maximum(high, bounds[1])
            elif face_id in domains and type(surface) is not Plane:
                bounds = np.asarray(model.conservative_face_bounds(face_id))
                low, high = np.minimum(low, bounds[:3]), np.maximum(high, bounds[3:])
            residual = model.tolerance.effective_surface_residual(float(np.linalg.norm(high-low)))
            return box, (low-residual, high+residual)
        found = {face_id: boxes(face_id) for face_id in read_faces}
        for face_id in group:
            for other_id in read_faces:
                if other_id in group:
                    continue
                current()
                (first, enclosure), (second, other) = found[face_id], found[other_id]
                tolerance = model.tolerance.effective_length(max(float(np.linalg.norm(hi-lo))
                                                                 for lo, hi in (first, second)))
                if not apart(enclosure, other, tolerance) and apart(first, second, tolerance):
                    raise GeometryError(f"intersection batch face:{face_id}/face:{other_id}: a contact inside the "
                                        "boundary of a curved NURBS face is not certified")

    for first_id, second_id in candidate_face_pairs():
        check()
        if _rings is not None and _rings.passes(first_id, second_id):
            continue
        first, second = domains[first_id], domains[second_id]
        tolerance = model.tolerance.effective_length(max(lengths[first_id], lengths[second_id]))
        lo1, hi1 = domain_bounds[first_id]; lo2, hi2 = domain_bounds[second_id]
        if np.any(hi1 < lo2-tolerance) or np.any(hi2 < lo1-tolerance):
            continue
        group = neighbours.get(first_id)
        if group is not None and second_id in group:
            if group not in proved_neighbours:
                prove_group(group)
                proved_neighbours.add(group)
            continue
        check_pair()
        if (first_id,second_id) in existing_pairs:
            existing_cap_edges.update(existing_pairs[first_id,second_id])
            continue
        if cap_events_enabled and type(first.support) is Cylinder and type(second.support) is Cylinder:
            from .exact_predicates import exact_cross, exact_vector
            if any(exact_cross(exact_vector(first.support.axis),exact_vector(second.support.axis))):
                if _stages is not None:
                    raise GeometryError("planner stages cannot transport a source-bound skew cylinder graph")
                from .r4_skew_incidence import make_contact
                strict = min(model.tolerance.effective_length(lengths[face]) for face in (first_id,second_id))
                contact = make_contact(model,(first_id,second_id),strict,check)
                if contact.curves or contact.isolated:
                    skew_contacts.append(contact)
                continue
        if cap_events_enabled and {type(first.support),type(second.support)} in ({Cylinder},{Plane,Cylinder}):
            from .r4_cylinder_tangent_point import tangent_contact
            tangent = tangent_contact(model,(first_id,second_id),tolerance,check,include_spans=True)
            if tangent == ():
                continue
            if tangent is not None:
                if _stages is not None:
                    raise GeometryError("planner stages cannot transport a source-bound cylinder tangency")
                if not isinstance(tangent,FacePointContact):
                    coincident_contacts.append(tangent)
                    continue
                for port in tangent.ports:
                    if port is not None:
                        if port.edge in tangent_ports:
                            raise GeometryError("tangent point has competing edge split stations")
                        tangent_ports.add(port.edge)
                face_contacts.append(tangent)
                tangent_faces.update(tangent.face_ids)
                continue
        if _stages is not None:
            if cap_events_enabled and not getattr(_stages,"in_process",False) and {type(first.support),type(second.support)} == {Plane,Cylinder}:
                from .r4_generated_event import axis_normal_source
                from .r4_support_events import R4SupportRefusal
                plane,side = (first,second) if type(first.support) is Plane else (second,first)
                if axis_normal_source(plane.support,side.support) is not None:
                    raise R4SupportRefusal("process-stage transport lacks a source-bound cap record")
            stage_pairs.append(dict(kind='pair',first=first_id,second=second_id,tolerance=tolerance,
                face_tolerances=[model.tolerance.effective_length(lengths[first_id]),model.tolerance.effective_length(lengths[second_id])],
                cost=float(1+sum(map(len,first.boundaries))*sum(map(len,second.boundaries)))))
            continue
        try:
            face_tolerances=(model.tolerance.effective_length(lengths[first_id]),
                             model.tolerance.effective_length(lengths[second_id]))
            pair_step=lambda source,found: _pair_paths(first, second, source, tolerance, check, point_contacts=found,
                                                       face_tolerances=face_tolerances, route=route,
                                                       corner_witness=True, cap_events=cap_events_enabled)
            with _timed_phase('intersection_support_and_clipping'):
                if _reuse is None:
                    pair_points=[]
                    pair_paths = pair_step(model,pair_points)
                else:
                    pair_paths, pair_points = _reuse.face_pair(first, second, model, tolerance, face_tolerances,
                                                               check, pair_step)
        except GeometryError as exc:
            raise GeometryError(f"intersection batch face:{first_id}/face:{second_id}: {exc}") from exc
        for curve in pair_paths:
            path = arrangement_trace(curve, (first_id, second_id))
            if path is None:
                continue
            if r3_source_stations.enabled() and not cap_events_enabled and len(pair_paths)==1:
                owner_tolerance=min(model.tolerance.effective_length(lengths[i]) for i in path.owners)
                path=r3_source_stations.certify_axis_normal_trace(model,domains,path,min(tolerance,owner_tolerance),check)
            traces[first_id].append(path); traces[second_id].append(path)
        for point in pair_points:
            face_contacts.append(FacePointContact((first_id,second_id),point,tolerance))
            for face_id in (first_id,second_id):
                points[face_id].append(ArrangementPoint(point))
    if other_chart is not None:
        raise other_chart
    if _stages is not None:
        def serial_pair(task,check=check):
            found=[]
            paths=_pair_paths(domains[task['first']],domains[task['second']],model,task['tolerance'],check,
                point_contacts=found,face_tolerances=tuple(task['face_tolerances']),route=route,corner_witness=True,
                cap_events=cap_events_enabled)
            return paths,found
        for task,(paths,found) in zip(stage_pairs,_stages.run('pair',stage_pairs,serial_pair)):
            first_id,second_id=task['first'],task['second'];tolerance=task['tolerance']
            for curve in paths:
                path=arrangement_trace(curve,(first_id,second_id))
                if path is not None:
                    traces[first_id].append(path);traces[second_id].append(path)
            for point in found:
                face_contacts.append(FacePointContact((first_id,second_id),point,tolerance))
                for face_id in (first_id,second_id):points[face_id].append(ArrangementPoint(point))
    from ._whole_face_reach import refusal, unproved_contacts
    for unproved in unproved_contacts(
            domains, boundary_only,
            {**domain_bounds, **{face_id: (np.min(corners, axis=0), np.max(corners, axis=0))
                                 for face_id, corners in boundary_only.items()}},
            lambda: ({use.edge_id: freeze_edge(model, use.edge_id) for use in model.member_edge_uses.values()
                      if use.member_id in members} if policy.member_face_connections else {}),
            model.tolerance, faces=policy.face_connections, near=check_pair,
            poll=check_cancellation, settled=proved_neighbours if _rings is None else (*proved_neighbours, *_rings.passed),
            stored=lambda edge: (model.edges[edge], freeze_edge(model, edge))):
        raise GeometryError("intersection batch " + "/".join(f"{kind}:{item}" for kind, item in unproved)
                            + ": " + refusal(*unproved, len(faces) + len(members) > 2))
    paired_endpoint_roots = []
    axes, contacts = plan_member_arrangements(model, members, domains, traces, points, check,
        include_axis_axis=policy.member_connections, include_axis_face=policy.member_face_connections,
        check_pair=check_pair, domain_bounds=domain_bounds, paired_endpoint_roots=paired_endpoint_roots,
        # As for the face pairs: explicit ceilings keep the one-by-one traversal and its refusal point.
        skipped=account_skipped if policy.max_predicates is None and policy.max_candidate_pairs is None else None,
        reuse=_reuse, units=units, unedited=unedited,
        clear=None if _rings is None else lambda edge, face: _rings.beam_apart(edge, face, check))
    interior_contacts = cone_interior_contacts = ()
    if cap_events_enabled:
        for face_id in domains:
            if model.interior_edges_for_face(face_id) and (traces[face_id] or points[face_id]):
                raise GeometryError("new traces on an interior-edge owner need certified remapping of existing contacts")
        if join_rulings:
            stored_ruling_join.bind_cap_paths(model, domains, traces, points, check)
        else:
            from .r4_interior_batch import extract_interior_contacts
            interior_contacts = extract_interior_contacts(model, domains, traces, points, check)
            from .r4_cone_interior import extract_cone_interior_contacts
            cone_interior_contacts = extract_cone_interior_contacts(model,domains,traces,points,check)
    arrangements = []
    # RS-0 (Codex RS R1 P3): the default call is unchanged; the keyword only for a non-baseline policy
    seam_options = {} if _seam_policy in ("baseline", "shared_vertex") else {"seam_policy": _seam_policy}
    shared_vertices = None
    if _seam_policy == "shared_vertex":
        from importlib import import_module
        shared_vertices = import_module('.shared_vertex_seams', __package__).trace_vertices
    stage_faces=[]
    if getattr(_stages,'in_process',False):
        # Thread route: pair traces, member inputs and points of every face are of audited exact types.
        _stages.admit_face_inputs(traces,points)
    for face_id, domain in domains.items():
        if not traces[face_id] and not points[face_id]:
            continue
        if getattr(_stages,'in_process',False):
            # Same-process stage: the task function reads the host inputs directly.
            stage_faces.append(dict(kind='face',face=face_id,tolerance=model.tolerance.effective_length(lengths[face_id]),
                area_tolerance=model.tolerance.effective_area(lengths[face_id]),
                cost=float(len(traces[face_id])**2+len(points[face_id])+1)))
            continue
        if _stages is not None:
            from ._planning_values import encode_value
            stage_faces.append(dict(kind='face',face=face_id,inputs=encode_value((traces[face_id],points[face_id])),support=encode_value(domain.support),
                tolerance=model.tolerance.effective_length(lengths[face_id]),
                area_tolerance=model.tolerance.effective_area(lengths[face_id]),seam=_seam_policy,
                cost=float(len(traces[face_id])**2+len(points[face_id])+1)))
            continue
        try:
            with _timed_phase('intersection_arrangements'):
                face_tolerance = model.tolerance.effective_length(lengths[face_id])
                area_tolerance = model.tolerance.effective_area(lengths[face_id])
                stopped = []
                def polled():
                    try:
                        check()
                    except BaseException:
                        stopped.append(True)
                        raise
                def face_step():
                    return arrange_material(domain, traces[face_id], tolerance=face_tolerance,
                                            area_tolerance=area_tolerance, points=points[face_id],
                                            cancellation_check=lambda: (polled() or False), **seam_options,
                                            **plan_trace_seams(domain))
                def laid_out():
                    step_policy = _seam_policy
                    if shared_vertices is not None:
                        step_policy, shared = shared_vertices(model, domain, traces[face_id], points[face_id], contacts,
                                                              face_tolerance, polled)
                        seam_options.clear()
                        seam_options.update(shared)
                    return face_step() if _reuse is None else _reuse.arrangement(
                        domain, traces[face_id], points[face_id], face_tolerance, area_tolerance, step_policy, polled,
                        face_step)
                try:
                    arrangement = laid_out()
                except r3_source_stations.StationRefusal:
                    raise
                except GeometryError:
                    from .member_arrangements import without_touching
                    rest = None if stopped else without_touching(
                        face_id, contacts, points[face_id], {axis.edge_id: axis.curve for axis in axes}, domain.support, check)
                    if rest is None:
                        raise
                    contacts, points[face_id] = rest
                    if not traces[face_id] and not points[face_id]:
                        continue
                    arrangement = laid_out()
        except r3_source_stations.StationRefusal:
            raise
        except GeometryError as exc:
            raise GeometryError(f"intersection material arrangement face:{face_id}: {exc}") from exc
        arrangements.append(_normalise_cells(arrangement))
    if _stages is not None:
        def serial_face(task,check=check):
            face_id=task['face']
            value=arrange_material(domains[face_id],traces[face_id],points=points[face_id],
                tolerance=task['tolerance'],area_tolerance=task['area_tolerance'],
                cancellation_check=lambda:(check() or False),**seam_options,**plan_trace_seams(domains[face_id]))
            # Same-process stage: normalise inside the task, directly after this face's arrangement as in
            # serial (its diagnostics are then published in task order with the arrangement's).
            return _normalise_cells(value) if in_process else value
        in_process=bool(getattr(_stages,'in_process',False))
        values=_stages.run('face',stage_faces,serial_face)
        arrangements.extend(values if in_process else (_normalise_cells(value) for value in values))
    if model.revision != revision or _qualified_model_state(model)["checksum"]["value"] != checksum:
        if _note is not None:
            _note.open = False
        raise GeometryError("geometry changed during intersection planning")
    if _rings is not None:
        def ring_tolerances(face_id):
            return model.tolerance.effective_length(lengths[face_id]), model.tolerance.effective_area(lengths[face_id])
        arrangements = list(_rings.start(model, arrangements, domains, ring_tolerances))
    member_junction = False
    if trim_membership_enabled():
        from .r4_member_decomposition import MemberJunctionArrangement
        member_junction = any(type(item) is MemberJunctionArrangement for item in arrangements)
    if member_junction:
        if len(arrangements) != 1:
            raise GeometryError("certified member ruling needs an isolated member/face arrangement")
        arrangement, = arrangements
        if len(axes) != 1 and not any(
                root.face_id == arrangement.face_id and root.event.edge_id == arrangement.root_edge
                for root in paired_endpoint_roots):
            raise GeometryError("certified member ruling needs an isolated member/face arrangement")
        arrangements = tuple(arrangements)
    else:
        intact_caps=()
        if cap_events_enabled:
            from .r4_child_support import intact_strip_caps
            intact_caps=intact_strip_caps(model,arrangements,check)
        arrangements=_synchronize_boundary_events(arrangements,check,intact_caps)
    axes=_synchronize_member_events(arrangements,axes,check)
    if _rings is not None:
        arrangements = _rings.insert(model, arrangements, ring_tolerances, check)
    # after the closed cuts, whose paths count between a contact and its end too
    require_clear_ends(axes,contacts,[(item.face_id,item.paths,item.world_tolerance) for item in arrangements],model.tolerance.length)
    for contact in contacts:
        if type(contact) is MemberEndContact:
            require_attached_end(contact,next((item for item in arrangements if item.face_id == contact.face_id),None))
    unedited()
    plan_type, options = IntersectionPlan, {}
    if coincident_contacts and any(traces[face] or points[face]
                                   for contact in coincident_contacts for face in contact.face_ids):
        raise GeometryError("coincident cylinder contact requires certified boundary remapping for other edits")
    skew_owners = [face for contact in skew_contacts for face in contact.faces]
    if (len(skew_owners) != len(set(skew_owners))
            or any(traces[face] or points[face] for face in skew_owners)
            or any(set(contact.face_ids).intersection(skew_owners) for contact in coincident_contacts)):
        raise GeometryError("skew cylinder contacts need a common source arrangement for competing owner edits")
    cone_owners = {face for contact in cone_interior_contacts for face in (contact.cone,contact.cylinder)}
    cap_owners = {face for item in interior_contacts for face in (item.event.face_id,item.event.plane_face_id)}
    if tangent_faces and (any(traces[face] or points[face] for face in tangent_faces)
            or tangent_faces.intersection(cone_owners|cap_owners|set(skew_owners))
            or any(tangent_faces.intersection(contact.face_ids) for contact in coincident_contacts)):
        raise GeometryError("cylinder tangent points with competing edits need certified boundary remapping")
    if (cone_owners.intersection(cap_owners) or cone_owners.intersection(skew_owners) or any(
            cone_owners.intersection(contact.face_ids) for contact in coincident_contacts)):
        raise GeometryError("paired cone graph needs isolated material owners for certified remapping")
    if (interior_contacts or cone_interior_contacts or existing_cap_edges or coincident_contacts or skew_contacts
            or tangent_faces and (route is not None or _seam_policy != "baseline")):
        plan_type = _InteriorContactPlan
        options = dict(interior_contacts=interior_contacts,cone_interior_contacts=cone_interior_contacts,
                       existing_cap_edges=tuple(sorted(existing_cap_edges)),
                       coincident_contacts=tuple(coincident_contacts),skew_contacts=tuple(skew_contacts))
    if _rings is not None:
        if plan_type is not IntersectionPlan or route is not None or _seam_policy != "baseline":
            raise GeometryError("closed cuts are planned on the ordinary route only")
        plan_type, options = _rings.plan_type, dict(closed_cuts=_rings.shown())
    plan = plan_type(model.model_id,revision,checksum,handles,policy,arrangements,axes,contacts,
                     face_contacts=tuple(face_contacts),**options)
    plan=replace(plan,content_checksum=_plan_content(plan))
    if route is not None:
        return route.seal(plan, _seam_policy)
    if _seam_policy != "baseline":
        return _seal_exact_route(plan, _seam_policy)
    return plan


def _route_plan_fields(plan):
    from .r4_source_route import source_route_fields
    source = source_route_fields(plan)
    if source is not None:
        return source
    return TopologyCertifiedPlan, {item.name: getattr(plan, item.name) for item in fields(IntersectionPlan)}


def _seal_exact_route(plan, seam_policy):
    """The route plan of an exact-mode planning call with a non-baseline seam policy (RS-0): no
    certificate fields, ``planning_mode`` stored as "exact"."""
    carrier, values = _route_plan_fields(plan)
    version = SEAM_POLICY_VERSIONS[seam_policy]
    route_checksum = _route_binding(plan.content_checksum, "exact", None, None, seam_policy, version)
    return carrier(**values, planning_mode="exact", route_checksum=route_checksum,
                                 seam_policy=seam_policy, seam_policy_version=version)


def _coincident(first, second, tolerance):
    if isinstance(first, LinePath) and isinstance(second, LinePath):
        return True  # Caller already established both matching endpoints.
    if isinstance(first, EllipticArc) and isinstance(second, EllipticArc):
        inverse = np.linalg.pinv(np.column_stack((first.u_vector, first.v_vector)))
        normal = _cross3(first.u_vector, first.v_vector)
        normal /= np.linalg.norm(normal)
        center = np.asarray(second.center)-first.center
        u, v = inverse @ second.u_vector, inverse @ second.v_vector
        return (abs(float(normal @ center)) <= tolerance and np.linalg.norm(inverse @ center) <= tolerance
                and abs(float(u @ u)-1) <= tolerance and abs(float(v @ v)-1) <= tolerance
                and abs(float(u @ v)) <= tolerance
                and bool(point_parameters(first, second.evaluate(.5), tolerance=tolerance)))
    if isinstance(first, BezierPath) and isinstance(second, BezierPath):
        a, b = np.asarray(first.controls), np.asarray(second.controls)
        return a.shape == b.shape and min(np.max(np.linalg.norm(a-b, axis=1)), np.max(np.linalg.norm(a-b[::-1], axis=1))) <= tolerance
    if isinstance(first, QuadricIntersectionCurve) or isinstance(second, QuadricIntersectionCurve):
        from .quadric_events import branch_supports, curve_quadric_roots
        branch, other = (first, second) if isinstance(first, QuadricIntersectionCurve) else (second, first)
        return (all(curve_quadric_roots(other, support, tolerance=tolerance) is None
                    for support in branch_supports(branch))
                and bool(point_parameters(branch, other.evaluate(.5), tolerance=tolerance)))
    if isinstance(first, CylinderIntersectionCurve) and isinstance(second, CylinderIntersectionCurve):
        from .cylinder_curve_events import cylinder_roots
        return (all(cylinder_roots(first,support,transform=second.transform,tolerance=tolerance) is None
                    for support in (second.first,second.second))
                and bool(point_parameters(first,second.evaluate(.5),tolerance=tolerance)))
    if isinstance(first,CylinderIntersectionCurve) and isinstance(second,EllipticArc):
        from .arrangement_geometry import ellipse_on_branch_supports
        return (ellipse_on_branch_supports(second,first,tolerance)
                and bool(point_parameters(first,second.evaluate(.5),tolerance=tolerance)))
    if isinstance(first,EllipticArc) and isinstance(second,CylinderIntersectionCurve):
        return _coincident(second,first,tolerance)
    if isinstance(first, BezierQuadricCurve) or isinstance(second, BezierQuadricCurve):
        from .branch_events import world_quadric
        from .quadric_events import curve_quadric_roots
        branch, other = (first, second) if isinstance(first, BezierQuadricCurve) else (second, first)
        # the other curve lies on the branch's quadric and on its wall (every sample is a point of the branch)
        return (curve_quadric_roots(other, world_quadric(branch), tolerance=tolerance) is None
                and all(point_parameters(branch, other.evaluate(float(t)), tolerance=tolerance)
                        for t in np.linspace(0., 1., 9)))
    return False


def _canonicalize_member_edges(model, curves, axes, joint_ids, check):
    """Share qualified axis/boundary definitions without losing owner records."""
    selected = {member for axis in axes for member in axis.member_ids}
    candidates = sorted({use.edge_id for use in model.member_edge_uses.values()
                         if use.member_id in selected})
    for axis_id in candidates:
        check()
        if axis_id not in model.edges:
            continue
        axis = model.edges[axis_id]
        tolerance = model.tolerance.effective_length(model.edge_length(axis_id))
        duplicates = [identifier for identifier in model.edges_using_vertex(axis.start)
                      if identifier != axis_id and
                      {model.edges[identifier].start, model.edges[identifier].end} == {axis.start, axis.end}
                      and _coincident(curves[axis_id], curves[identifier], tolerance)]
        if not duplicates:
            continue
        canonical_id = min(axis_id, *duplicates)
        canonical = model.edges[canonical_id]
        for duplicate_id in sorted({axis_id, *duplicates}-{canonical_id}):
            if duplicate_id not in model.edges:
                continue
            duplicate = model.edges[duplicate_id]
            direct = duplicate.start == canonical.start
            for use_id in tuple(model._edge_member_uses.get(duplicate_id, ())):
                use = model.member_edge_uses[use_id]
                model._put_structural("member_edge_use", replace(use, edge_id=canonical_id,
                    orientation=use.orientation if direct else (
                        Orientation.REVERSED if use.orientation is Orientation.FORWARD else Orientation.FORWARD)))
            for face_id in tuple(model.faces_using_edge(duplicate_id)):
                face = model.faces[face_id]
                def loop(values):
                    return tuple(OrientedEdge(canonical_id, item.forward == direct)
                                 if item.edge == duplicate_id else item for item in values)
                model._put_entity("face", replace(face, loop=loop(face.loop),
                    holes=tuple(loop(hole) for hole in face.holes)))
            from .structural import ParameterRange
            for attachment_id in tuple(model._target_attachments.get(("edge", duplicate_id), ())):
                attachment = model.attachments[attachment_id]
                parameters = attachment.target_parameters if direct else tuple(
                    ParameterRange(1-value.end, 1-value.start) for value in attachment.target_parameters)
                model._put_structural("attachment", replace(attachment,
                    target_id=canonical_id, target_parameters=parameters))
            for member_id in tuple(model._orientation_members.get(("edge", duplicate_id), ())):
                member = model.members[member_id]
                model._put_structural("member", replace(member, orientation_reference=("edge", canonical_id)))
            for attachment in tuple(model.attachments.values()):
                if attachment.source_kind == "edge" and attachment.source_id == duplicate_id:
                    model._put_structural("attachment", replace(attachment, source_id=canonical_id))
            model._delete_entity("edge", duplicate_id)
            model.record_replacement(EntityRef("edge", duplicate_id), (EntityRef("edge", canonical_id),))
            joint_ids.discard(duplicate_id)
        joint_ids.add(canonical_id)


def _extruded_child_support(model, support, outer, tolerance):
    """Rebase a rectangular child of an extruded surface onto its own parameter ranges (no new geometry)."""
    domain=MaterialDomain(0,support,(tuple(ArrangementPath(freeze_edge(model,use.edge)
                if use.forward else freeze_edge(model,use.edge).subcurve(1.,0.)) for use in outer),))
    rows=[domain.uv(path.curve,0.) for path in domain.boundaries[0]]
    lower,upper=np.min(rows,axis=0),np.max(rows,axis=0)
    (u0,u1),(v0,v1)=support.u_range,support.v_range
    t=u0+np.linspace(0.,1.,33)*(u1-u0)
    speed=min(float(np.max(np.linalg.norm(support.directrix.derivative(t),axis=1)))*abs(u1-u0),
              float(np.linalg.norm(support.vector))*abs(v1-v0))
    native_tolerance=tolerance/speed
    rectangular=all((abs(row[0]-lower[0])<=native_tolerance or abs(row[0]-upper[0])<=native_tolerance)
                    or (abs(row[1]-lower[1])<=native_tolerance or abs(row[1]-upper[1])<=native_tolerance)
                    for row in rows)
    for path in domain.boundaries[0]:
        first,middle,last=domain.uv(path.curve,0.),domain.uv(path.curve,.5),domain.uv(path.curve,1.)
        if isinstance(path.curve,LinePath):
            rectangular &= abs(first[0]-last[0]) <= native_tolerance and abs(first[0]-middle[0]) <= native_tolerance
        else:
            rectangular &= abs(first[1]-last[1]) <= native_tolerance and abs(first[1]-middle[1]) <= native_tolerance
    if not rectangular or not np.all(upper-lower>native_tolerance):
        return outer,support,None,None
    index=min((i for i,row in enumerate(rows) if abs(row[1]-lower[1])<=native_tolerance),key=lambda i:rows[i][0])
    outer=outer[index:]+outer[:index]
    child=support.subpatch((lower[0],upper[0]),(lower[1],upper[1]))
    return outer,child,None,model._detect_corners(outer) if len(outer) >= 4 else None


def _store_extruded_support(model, face_id, support, check):
    """Store the exact support of a recovered extrusion whose loop is no longer four edges.

    A contact that splits a boundary edge leaves the face as one cell with a longer loop, which topology
    recognition cannot recover. The stored support is the same surface in the chart of its own directrix,
    so attachments are remapped by position exactly as for the children of a split.
    """
    from .attachment_remapping import capture_face_attachments, remap_face_attachments
    face = model.faces[face_id]
    if (isinstance(support, ExtrudedSurface) and not isinstance(face.surface, ExtrudedSurface)
            and face.parameterization is None and extruded_support(model, face_id) is None):
        snapshots = capture_face_attachments(model, face_id, check)
        model._put_entity('face', replace(face, surface=support, corners=()))
        remap_face_attachments(model, face, (face_id,), snapshots, check)


def _snapped_chart_bounds(lower, upper, lengths, tolerance):
    """Chart bounds of a rectangular child, with each bound physically within ``tolerance`` of the
    parent's own bound 0 or 1 (``lengths``: physical length of each chart direction) set to it.

    The snaps are taken only together and only when the worst chart corner, which can move in both
    directions, moves at most ``tolerance`` (bounded by the sum of the two directions' moves);
    otherwise the float bounds are returned unchanged.
    """
    moves=[[abs(lower[k])*lengths[k],abs(upper[k]-1.)*lengths[k]] for k in (0,1)]
    moves=[[move if move<=tolerance else 0. for move in pair] for pair in moves]
    if max(moves[0])+max(moves[1])>tolerance:
        return lower,upper
    lower,upper=np.array(lower,dtype=float),np.array(upper,dtype=float)
    for k in (0,1):
        if abs(lower[k])*lengths[k]<=tolerance:
            lower[k]=0.
        if abs(upper[k]-1.)*lengths[k]<=tolerance:
            upper[k]=1.
    return lower,upper


def _exact_child_rectangle(domain, native_tolerance, support, tolerance):
    """Decide the rectangular-child tests of ``_child_support`` on exact station boxes.

    Returns ``(rectangular, extent_exceeds_tolerance, lowest_corner_index)``; raises ``TrimMembershipRefusal``
    where a comparison cannot be decided (a decided False is returned as such).
    """
    from .exact_predicates import exact
    from .r4_trim_membership import TrimMembershipRefusal

    bound = exact(native_tolerance)

    def refuse(reason):
        raise TrimMembershipRefusal(domain.face_id, "child_support", reason)

    paths = domain.boundaries[0]
    if not all(isinstance(path.curve, (LinePath, EllipticArc)) for path in paths):
        return False, False, None        # decided by the curve types alone, before any station is bound
    chart = domain._stored_angular_chart()
    if abs(support.sweep_angle) == math.tau:
        # The retained float values of a full turn use the curve-aware periodic lift: decide on the same copy.
        from .r4_default_ordering import periodic_coordinates as station_uv
    else:
        from .r4_angular_loop import station_uv
    stations = [(station_uv(chart, path.curve, 0.), station_uv(chart, path.curve, 1.)) for path in paths]
    rows = [pair[0] for pair in stations]

    def distance(first, second):
        """Box of |first-second|."""
        low, high = first.lo-second.hi, first.hi-second.lo
        if low <= 0 <= high:
            return 0, max(-low, high)
        return (low, high) if low > 0 else (-high, -low)

    def within(first, second):
        """True / False / None for |first-second| <= bound over the boxes."""
        low, high = distance(first, second)
        return True if high <= bound else (False if low > bound else None)

    def any_of(verdicts):
        return True if True in verdicts else (None if None in verdicts else False)

    def all_of(verdicts):
        return False if False in verdicts else (None if None in verdicts else True)

    def extreme(coordinate, pick):
        """Box of the true minimum / maximum of the coordinate over the rows."""
        boxes = [row[coordinate] for row in rows]
        return type(boxes[0])(pick(box.lo for box in boxes), pick(box.hi for box in boxes))

    lower = [extreme(k, min) for k in (0, 1)]
    upper = [extreme(k, max) for k in (0, 1)]
    # per row: on a u side or on a v side
    per_row = [any_of([any_of([within(row[0], lower[0]), within(row[0], upper[0])]),
                       any_of([within(row[1], lower[1]), within(row[1], upper[1])])]) for row in rows]
    flags = [all_of(per_row)]
    for path, (first, last) in zip(paths, stations):
        if isinstance(path.curve, LinePath):
            flags.append(within(first[0], last[0]))
        elif isinstance(path.curve, EllipticArc):
            shape = (abs(float(np.asarray(path.curve.u_vector) @ support.axis)) <= tolerance
                     and abs(float(np.asarray(path.curve.v_vector) @ support.axis)) <= tolerance)
            flags.append(all_of([within(first[1], last[1]), shape]))
        else:
            flags.append(False)
    rectangular = all_of(flags)
    if rectangular is None:
        refuse("a rectangular-child comparison is not decided on the station charts")
    if not rectangular:
        return False, False, None
    tall = []
    for k in (0, 1):
        gap_low, gap_high = upper[k].lo-lower[k].hi, upper[k].hi-lower[k].lo
        tall.append(True if gap_low > bound else (False if gap_high <= bound else None))
    tall = all_of(tall)
    if tall is None:
        refuse("the extent of a rectangular child is not decided against the tolerance")
    if not tall:
        return True, False, None
    candidates = [i for i, row in enumerate(rows) if within(row[1], lower[1]) is not False]
    decided = [i for i in candidates if within(rows[i][1], lower[1]) is True]
    if len(decided) != len(candidates) or not decided:
        refuse("the lowest axial level of a rectangular child is not decided")
    # The lowest corner is the row whose angular box is not provably above another candidate's; a tie between
    # rows that cannot be told apart is a refusal (rows provably above the minimum do not matter).
    possible = [i for i in decided if not any(rows[j][0].hi < rows[i][0].lo for j in decided)]
    if len(possible) != 1 and not all(rows[i][0].lo == rows[i][0].hi == rows[possible[0]][0].lo for i in possible):
        refuse("the lowest angular corner of a rectangular child is not decided")
    best = possible[0]
    return True, True, best


def _child_support(model, face, outer, holes, tolerance):
    """Rebase a proven rectangular support; general trims stay native charts.

    A mapped child must not evaluate the untrimmed parent's whole unit square.
    This changes the parameter extent, never the underlying physical surface.
    """
    support=face.surface
    if isinstance(support, (Cylinder, Cone)):
        from .r4_trim_membership import TrimMembershipRefusal, trim_membership_enabled
        if trim_membership_enabled():
            raise TrimMembershipRefusal(face.id, "child_support", "angular child requires a certified source arrangement")
    if holes or not isinstance(support,(Plane,Cylinder,Cone,ExtrudedSurface)):
        return outer,support,face.parameterization,None
    if isinstance(support,ExtrudedSurface):
        return _extruded_child_support(model,support,outer,tolerance)
    points=[model.vertex_position(model.oriented_start_vertex(use)) for use in outer]
    if isinstance(support,(Cylinder,Cone)):
        domain=MaterialDomain(0,support,(tuple(ArrangementPath(freeze_edge(model,use.edge)
                    if use.forward else freeze_edge(model,use.edge).subcurve(1.,0.)) for use in outer),))
        rows=[domain.uv(path.curve,0.) for path in domain.boundaries[0]]
        lower,upper=np.min(rows,axis=0),np.max(rows,axis=0)
        widest=max(support.radius_start,support.radius_end) if isinstance(support,Cone) else support.radius
        native_tolerance=tolerance/min(widest*abs(support.sweep_angle),support.height)
        # The float rows stay the VALUES of the child; every decision (rectangular sides, a non-degenerate
        # extent, the lowest corner) is taken on the exact station boxes of the same stored chart, with a typed
        # refusal where a comparison is undecided (R4 default route, inventory _child_support).
        rectangular,tall,index=_exact_child_rectangle(domain,native_tolerance,support,tolerance)
        if rectangular and tall:
            outer=outer[index:]+outer[:index]
            # A bound physically within tolerance of the parent's own bound is that bound: the float
            # local_uv of an unmoved boundary can differ from 0 or 1 by a few ulps between
            # platforms' libm, which must not move the carrier's serialized origin/extent. Each
            # chart direction uses its own physical length (widest arc; slant for a Cone), so a
            # real cut on the longer direction is never snapped away. A chart corner can move in both
            # directions at once: the snaps are taken only when the worst corner's movement, bounded
            # by the sum of the two directions' moves (a path along each), is within tolerance.
            if isinstance(support,Cone):
                axial=math.hypot(support.height,support.radius_end-support.radius_start)
            else:
                axial=support.height
            lower,upper=_snapped_chart_bounds(lower,upper,(widest*abs(support.sweep_angle),axial),tolerance)
            origin=support.origin if lower[1]==0. else support.origin+lower[1]*support.height*support.axis
            height=(upper[1]-lower[1])*support.height
            start=support.start_angle if lower[0]==0. else support.start_angle+lower[0]*support.sweep_angle
            sweep=(upper[0]-lower[0])*support.sweep_angle
            if isinstance(support,Cone):
                def radius(v):
                    return (1-v)*support.radius_start+v*support.radius_end
                support=Cone(origin,support.axis,support.radial_direction,radius(lower[1]),radius(upper[1]),
                             height,start,sweep)
            else:
                support=Cylinder(origin,support.axis,support.radial_direction,support.radius,height,start,sweep)
            return outer,support,None,model._detect_corners(outer) if len(outer) >= 4 else None
        return outer,support,None,None
    corners=model._detect_corners(outer) if len(outer)>=4 else ()
    if len(corners)==4 and all(isinstance(model.edges[use.edge].curve,Straight) for use in outer):
        p0,p1,p2,p3=(points[index] for index in corners)
        if np.linalg.norm(p0+p2-p1-p3)<=tolerance:
            u, v = p1 - p0, p3 - p0
            if np.cross(u, v) @ support.normal < 0.0:
                u, v = v, u
            return outer, Plane(p0, u, v), None, corners
    return outer,support,None,None


def _face_contact_residual(model, face, point, uv):
    """Residual of a canonical face-point contact station on ``face`` at its stored ``uv``.

    ``uv`` comes from ``model.face_local_uv`` (bounded to [0, 1]).
    """
    target=model.faces[face]
    if target.parameterization is None:
        # Unchanged: uv is in the support's own frame.
        return float(np.linalg.norm(target.surface.evaluate(*uv)-point))
    # face_local_uv inverted the parameterization, so the stored uv is checked with
    # face_point in that frame. That residual alone can be self-confirming (a topology
    # Coons map contains its own merged boundary stations), so the station must ALSO lie
    # on the authoritative support, measured with the support's own inverse and evaluator.
    support_uv=target.surface.local_uv(point)
    if type(target.surface) is not Plane:
        # Bounded charts: the fix1 formula, clipped to the unit square, bit for bit.
        support_uv=np.clip(support_uv,0.,1.)
    # A Plane is unbounded and its stored frame need not cover the face (the tripod web
    # planes), so its uv are NOT clipped: the term is the distance to the plane itself.
    # It is an on-support check only. The face_point term at the clipped uv rejects
    # stations outside the parameterization's patch; trim holes inside the patch are
    # not checked here (as before S0f) and rest on the planned contact itself.
    return max(
        float(np.linalg.norm(model.face_point(face,*uv)-point)),
        float(np.linalg.norm(target.surface.evaluate(
            float(support_uv[0]),float(support_uv[1]))-point)))


def _apply_intersections_in_place(model, plan, *, policy, _edge_preimage_draft=None, _accept=None, _rings=None):
    """Atomically apply a model/revision-bound material arrangement. ``_rings``: ``closed_section_cuts._Application``."""
    from .intersections import _merge_vertex
    from .attachment_remapping import capture_face_attachments, remap_face_attachments
    from .edge_attachment_remapping import split_edge_attachments, _member_parameter
    from .member_arrangements import MemberRootContact, bezier_contact_split_parameter
    outer_journal=model._transaction_journal
    def keys():
        return {(kind,identifier) for kind in model._next_id for identifier in model._entity_store(kind)} | {
            (kind,identifier) for kind in model._next_structural_id for identifier in model._structural_store(kind)}
    before_keys=keys() if outer_journal is not None else set()
    if not isinstance(plan, IntersectionPlan):
        raise TypeError("apply_intersections needs an IntersectionPlan")
    if (plan.closed_cuts is None) != (_rings is None):
        raise GeometryError("a plan with closed cuts is applied only through apply_intersections")
    policy = _policy(policy)
    _validate_policy(plan,policy,model)
    if model.model_id != plan.model_id:
        raise GeometryError("intersection plan belongs to another model")
    if model.revision != plan.revision:
        raise GeometryError("intersection plan is stale")
    if _qualified_model_state(model)["checksum"]["value"] != plan.source_checksum:
        raise GeometryError("intersection plan source binding changed")
    tolerances_by_face = {item.face_id: item.world_tolerance for item in plan.arrangements}
    tolerance = model.tolerance.length
    joint_ids = set(plan.existing_cap_edges)
    examined = 0
    def check_cancelled():
        if policy.cancellation_check is not None and policy.cancellation_check():
            raise GeometryError("intersection application cancelled")
    def check():
        nonlocal examined
        examined += 1
        check_cancelled()
        if policy.max_predicates is not None and examined > policy.max_predicates:
            raise GeometryError("intersection application budget exhausted")
    # REUSE_EXISTING publishes no new topology and keeps its own refusal.
    checked_supports = policy.intent is not ConnectionIntent.REUSE_EXISTING
    joined = ()
    if policy.face_connections:
        from .existing_material_preparation import neighbour_edges
        planned = {operand.id for operand in plan.operands if operand.kind == "face"}
        for operand in plan.operands:
            if operand.kind == "sheet":
                planned.update(model.face_uses[use].face_id for use in model.sheets[operand.id].face_use_ids)
        joined = neighbour_edges(model, planned)
    earlier_quadric_edges = quadric_edges(model) if checked_supports else {}
    with model.transaction():
        check()
        if plan.skew_contacts:
            from .r4_skew_incidence import validate_contacts as validate_skew_contacts
            validate_skew_contacts(model,plan,check)
        ruling_splits, embedded_tangents = (), ()
        if plan.coincident_contacts:
            from .r4_coincident_cylinders import validate_contacts
            from .r4_ruling_contact_split import is_ruling_split
            from .r4_tangent_embedded import is_embedded_tangent
            validate_contacts(model, plan, check)
            embedded_tangents = tuple(contact for contact in plan.coincident_contacts if is_embedded_tangent(contact))
            ruling_splits = tuple(contact for contact in plan.coincident_contacts
                                  if is_ruling_split(contact))
        tangent_points = ()
        if plan.face_contacts:
            from .r4_cylinder_tangent_point import CylinderTangentPointContact, validate_tangent_points
            tangent_points = tuple(contact for contact in plan.face_contacts
                                   if type(contact) is CylinderTangentPointContact)
            if tangent_points:
                validate_tangent_points(model,plan,tangent_points,check)
        from fractions import Fraction
        from .r4_child_support import (NotchedSource, ObliqueSource, StripSource, prepare_strips, rebase_strip,
                                       retained_ruling_edge, retained_strip_caps, retained_strip_rulings,
                                       retained_strip_sections, section_key)
        from .r4_generated_event import CapTraceEvent
        strip_sources = prepare_strips(model,plan,check)
        retained_caps = retained_strip_caps(strip_sources,plan.arrangements,check)
        retained_rulings = retained_strip_rulings(model,plan.arrangements,strip_sources)
        retained_sections = (retained_strip_sections(model,plan.arrangements,strip_sources,retained_caps,check,
                                                     rulings=retained_rulings)
                             if retained_caps or retained_rulings else {})
        retained_strip_curves = {}
        for key,section in retained_sections.items():
            retained_strip_curves.setdefault(key[0],set()).add(section.curve)
        notched_caps = {}
        interior = None
        cone_interiors = {contact.cone:contact for contact in plan.cone_interior_contacts}
        if plan.existing_cap_edges:
            from .r4_interior_batch import validate_reuse
            validate_reuse(model, plan, check)
        if plan.interior_contacts:
            from .r4_interior_batch import prepare_interior_application
            interior = prepare_interior_application(model, plan.interior_contacts, plan.arrangements, check)
        contact_ranges = {
            (member, parameter): next(model.member_edge_uses[use_id].parent_range
                for use_id in model.members[member].edge_use_ids
                if model.member_edge_uses[use_id].parent_range.contains(parameter,
                    tolerance=model.tolerance.parameter))
            for contact in plan.contacts for member, parameter in contact.member_parameters}
        bezier_contacts = {
            (contact.event.edge_id, contact.event.root.parameter.lo): contact.event
            for contact in plan.contacts
            if type(contact) is MemberRootContact and type(contact.event.curve) is BezierPath
        }
        if policy.intent is ConnectionIntent.CONNECT:
            # Declare physical owners before fragmentation. Creating one
            # owner for each descendant would turn decomposition seams into
            # artificial multi-Sheet joints in downstream mesh preparation.
            owners = dict.fromkeys(arrangement.face_id for arrangement in plan.arrangements)
            for item in plan.interior_contacts:
                owners.update(dict.fromkeys((item.event.face_id, item.event.plane_face_id)))
            for contact in cone_interiors.values():
                owners.update(dict.fromkeys((contact.cone,contact.cylinder)))
            for contact in plan.coincident_contacts:
                owners.update(dict.fromkeys(contact.face_ids))
            for contact in plan.skew_contacts:
                owners.update(dict.fromkeys(contact.faces))
            for owner in owners:
                if not any(use.face_id == owner for use in model.face_uses.values()):
                    model.add_sheet((owner,), name=f"intersection owner for face {owner}")
        # Split original trim edges globally before rebuilding any face. This
        # also updates untouched face loops and MemberEdgeUse parent intervals.
        fractions = {}
        originals = {}
        if interior is not None:
            for edge_id, stations in interior.by_ruling.items():
                originals[edge_id] = freeze_edge(model, edge_id)
                fractions[edge_id] = set(stations)
        for axis in plan.axes:
            if axis.edge_id in retained_caps:
                raise GeometryError("retained strip cap has a competing member split")
            originals[axis.edge_id] = axis.curve
            fractions[axis.edge_id] = set(axis.split_parameters)
        oblique_sources = {face:source for face,source in strip_sources.items() if isinstance(source,ObliqueSource)}
        section_bindings = {**retained_sections,**{source.section.key:source.section for source in oblique_sources.values()}}
        exact_splits = {}
        section_vertices = {}
        from .r4_stored_ruling_join import split_bindings

        joined_rulings, joined_station_owners = split_bindings(model, plan.arrangements, check)
        joined_vertices = {}
        for edge_id, stations in joined_rulings.items():
            if edge_id in fractions:
                raise GeometryError("stored ruling join has a competing edge split")
            owner = min(model.faces_using_edge(edge_id))
            originals[edge_id] = freeze_edge(model, edge_id)
            fractions[edge_id] = set(stations)
            exact_splits[edge_id] = (owner, {p: (item.world, item) for p, item in stations.items()})
        for (face_id,_,_),source in section_bindings.items():
            for world,vertex in source.vertices:
                if section_vertices.setdefault((face_id,world),vertex)!=vertex:
                    raise GeometryError("certified section port has competing authored vertices")
            for edge_id,parameter,world,ruling in source.splits:
                check()
                if edge_id not in exact_splits:
                    if edge_id in fractions:
                        raise GeometryError("certified section edge has another active split route")
                    exact_splits[edge_id] = (face_id,{})
                    originals[edge_id] = freeze_edge(model,edge_id)
                    fractions[edge_id] = set()
                owner,stations = exact_splits[edge_id]
                if owner!=face_id or parameter in stations:
                    raise GeometryError("certified section edge has competing exact split stations")
                stations[parameter] = (world,ruling)
                fractions[edge_id].add(parameter)
        section_descendants = {}
        for arrangement in plan.arrangements:
            for path_index, path in enumerate(arrangement.paths):
                if path.source_edge is None:
                    continue
                edge_id = path.source_edge
                if _rings is not None and _rings.keeps(edge_id, arrangement.face_id):
                    continue
                if edge_id in retained_caps:
                    if edge_id in fractions:
                        raise GeometryError("retained strip cap has a competing split route")
                    continue
                if edge_id in exact_splits:
                    allowed = (model.faces_using_edge(edge_id) if edge_id in joined_rulings
                               else (exact_splits[edge_id][0],))
                    if arrangement.face_id not in allowed:
                        raise GeometryError("certified section edge also belongs to another planned arrangement")
                    continue
                if edge_id in retained_rulings:
                    if edge_id in fractions or not isinstance(strip_sources.get(arrangement.face_id),StripSource):
                        raise GeometryError("retained strip ruling has a competing split route")
                    continue
                original = originals.setdefault(edge_id, freeze_edge(model, edge_id))
                for parameter in (0., 1.):
                    point = path.curve.evaluate(parameter)
                    bound = interior.parameter(arrangement.face_id,path_index,int(parameter)) if interior is not None else None
                    fractions.setdefault(edge_id, set()).update(
                        (bound,) if bound is not None else point_parameters(original, point, tolerance=tolerance))
        split_arcs = {}
        for edge_id, values in sorted(fractions.items()):
            tolerance = min((tolerances_by_face[face_id] for face_id in model.faces_using_edge(edge_id)
                             if face_id in tolerances_by_face),
                            default=next((axis.world_tolerance for axis in plan.axes
                                          if axis.edge_id == edge_id), model.tolerance.length))
            current, previous = edge_id, 0.
            through_points = isinstance(model.edges[edge_id].curve, Arc)
            exact_stations = exact_splits[edge_id][1] if edge_id in exact_splits else {}
            original = originals[edge_id]
            unique = []
            for fraction in sorted(values):
                point = original.evaluate(fraction)
                if min(np.linalg.norm(point-original.evaluate(0.)),
                       np.linalg.norm(point-original.evaluate(1.))) <= tolerance:
                    if fraction in exact_stations:
                        raise GeometryError("certified section station lies within the endpoint clearance band")
                    continue
                if unique and np.linalg.norm(point-original.evaluate(unique[-1])) <= tolerance:
                    if fraction in exact_stations:
                        raise GeometryError("distinct certified section stations cannot be coalesced")
                    if interior is not None and (fraction in interior.by_ruling.get(edge_id, {}) or
                                                unique[-1] in interior.by_ruling.get(edge_id, {})):
                        raise GeometryError(f"ruling {edge_id} parameters {unique[-1]!r}, {fraction!r} cannot be coalesced with an interior station")
                    continue
                unique.append(fraction)
            for fraction in unique:
                check()
                # Earlier children can use different regularized charts; invert
                # the original station on the current exact descendant.
                station = interior.by_ruling.get(edge_id, {}).get(fraction) if interior is not None else None
                if fraction in exact_stations:
                    world,station = exact_stations[fraction]
                    stations = ((fraction-Fraction(previous))/(1-Fraction(previous)),) if station is None else (
                        station.descendant_parameter(model,current),)
                elif station is not None and all(float(x) == x for x in station.world):
                    stations = (float(station.descendant_parameter(model, current)),)
                elif (event := bezier_contacts.get((edge_id, fraction))) is not None:
                    station = None
                    descendant = freeze_edge(model, current)
                    stations = (bezier_contact_split_parameter(event, descendant, previous),)
                else:
                    station = None
                    current_curve = freeze_edge(model, current)
                    stations = point_parameters(current_curve, original.evaluate(fraction), tolerance=tolerance)
                if len(stations) != 1:
                    raise GeometryError("split station has no unique descendant parameter")
                parent_definition = None
                if _edge_preimage_draft is not None:
                    from .edge_subcurve_preimages import _edge_ancestry_definition
                    parent_definition = _edge_ancestry_definition(model, current)
                if station is None:
                    _vertex, (left, right) = split_edge_attachments(model, current, stations[0], check)
                else:
                    _vertex, (left, right) = split_edge_attachments(
                        model, current, float(stations[0]), check, ruling_station=station)
                if fraction in exact_stations:
                    if tuple(map(Fraction,model.vertex_position(_vertex)))!=world:
                        raise GeometryError("certified split did not preserve its exact authored endpoint")
                    section_vertices[exact_splits[edge_id][0],world] = _vertex
                    section_descendants.setdefault(edge_id,set()).add(left)
                    if edge_id in joined_rulings:
                        for face_id in joined_station_owners[station]:
                            if joined_vertices.setdefault((face_id, world), _vertex) != _vertex:
                                raise GeometryError("stored ruling stations share competing authored vertices")
                if interior is not None and fraction in interior.by_ruling.get(edge_id, {}):
                    interior.vertices[interior.by_ruling[edge_id][fraction]] = _vertex
                if _edge_preimage_draft is not None:
                    from .edge_subcurve_preimages import (_drop_edge_subcurve_records,
                        _record_edge_subcurve_split, _SubcurveEnclosureUnavailable)
                    try:
                        _record_edge_subcurve_split(_edge_preimage_draft, current, stations[0],
                            (left, right), tolerance, model=model,
                            parent_definition=parent_definition)
                    except _SubcurveEnclosureUnavailable as exc:
                        if _edge_preimage_draft.enclosure_failure is not exc:
                            raise  # Never reinterpret a callback exception.
                        # Optional approximation proof is absent; geometry keeps
                        # its established acceptance. Requested proof queries
                        # must explicitly refuse these unqualified children, and
                        # the dead parent's captured occurrences are dropped with
                        # its primary record instead of lingering unsealed.
                        _drop_edge_subcurve_records(_edge_preimage_draft,
                            (current, left, right))
                if through_points:      # the circle through three rounded points of a short piece is another one
                    split_arcs[left] = original.subcurve(float(previous), float(fraction))
                    split_arcs[right] = original.subcurve(float(fraction), 1.)
                current, previous = right, fraction
            if exact_stations:
                section_descendants[edge_id].add(current)

        edge_curves = {edge_id: split_arcs.get(edge_id) or freeze_edge(model, edge_id) for edge_id in model.edges}
        used_vertices = {vertex for edge in model.edges.values() for vertex in (edge.start, edge.end)}
        vertex_sources = {identifier: {
            *[("face", face_id) for edge_id in model.edges_using_vertex(identifier)
              for face_id in model.faces_using_edge(edge_id)],
            *[("member", member_id) for edge_id in model.edges_using_vertex(identifier)
              for member_id in model.members_using_edge(edge_id)]}
            for identifier in used_vertices}
        exact_incidence = {}
        protected_source_vertices = set(section_vertices.values())
        protected_source_vertices.update(joined_vertices.values())
        protected_source_vertices.update(v for contact in (*ruling_splits,*embedded_tangents)
                                         for v in contact.source_vertices)
        if tangent_points:
            from .r4_cylinder_tangent_point import protected_vertices
            protected_source_vertices.update(protected_vertices(model,tangent_points))
        protected_source_vertices.update(v for edge_id in retained_caps
                                         for v in (model.edges[edge_id].start,model.edges[edge_id].end))
        protected_source_vertices.update(v for edge_id in retained_rulings
            for child in section_descendants.get(edge_id,(edge_id,))
            for v in (model.edges[child].start,model.edges[child].end))
        if section_bindings:
            from .r4_oblique_cuts import section_incidence
            exact_incidence = section_incidence(plan.arrangements,section_bindings,section_vertices,check)
            for (face_id,_,_),vertex_id in exact_incidence.items():
                vertex_sources[vertex_id].add(("face",face_id))
        canonical = []
        canonical_bounded = [True]
        # Uniform grids over the used vertices (one per tolerance in force) so
        # a point is compared only with vertices in the 27 neighbouring cells.
        # Cells are twice the tolerance, so every vertex within tolerance of a
        # point lies in one of them; the exact predicate below is unchanged.
        grids = {}
        def cell(size, position):
            return tuple(math.floor(float(value)/size) for value in position)
        def grid_for(size):
            grid = grids.get(size)
            if grid is None:
                grid = {}
                for identifier in used_vertices:
                    if identifier in model.vertices:
                        grid.setdefault(cell(size, model.vertex_position(identifier)), []).append(identifier)
                grids[size] = grid
            return grid
        def nearby(point):
            size = 2*tolerance
            if not (math.isfinite(size) and size > 0. and np.all(np.isfinite(point))):
                return sorted(used_vertices)
            try:
                grid = grid_for(size)
                x, y, z = cell(size, point)
            except (ValueError, OverflowError):
                return sorted(used_vertices)
            found = []
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        found.extend(grid.get((x+dx, y+dy, z+dz), ()))
            return sorted(identifier for identifier in found if identifier in used_vertices)
        from . import r3_source_stations as r3
        exact_identity=r3.enabled()
        generated_stations={}
        merged_into={}
        def merge_existing_vertex(duplicate, chosen):
            vertex_sources[chosen].update(vertex_sources.get(duplicate, ()))
            prior_definitions = {}
            if _edge_preimage_draft is not None:
                from .edge_subcurve_preimages import _edge_ancestry_definition
                prior_definitions = {edge: _edge_ancestry_definition(model, edge)
                    for edge in model.edges_using_vertex(duplicate)}
            _merge_vertex(model, duplicate, chosen)
            merged_into[duplicate] = chosen
            if _edge_preimage_draft is not None:
                from .edge_subcurve_preimages import _rebind_edge_subcurve_incidence
                _rebind_edge_subcurve_incidence(_edge_preimage_draft, prior_definitions, model=model)
            used_vertices.discard(duplicate)

        def vertex(point, sources, proof=None):
            if exact_identity:
                if proof is None:
                    raise r3.StationRefusal("batch vertex lacks a certified source station")
                point=np.asarray(r3.output(proof,tolerance))
            grid_exhaustive = (canonical_bounded[0] and 1e-100 < tolerance < 1e100
                               and type(point) is np.ndarray and point.shape == (3,) and point.dtype == np.float64
                               and np.geterr()["under"] == "ignore"
                               and all(math.isfinite(float(value)) and abs(float(value)) < 1e150 for value in point))
            if exact_identity:
                candidates=[]
                for identifier in sorted(used_vertices):
                    if identifier not in model.vertices or not vertex_sources.get(identifier,set()) & sources:
                        continue
                    other=generated_stations.get(identifier)
                    if other is None:
                        other=r3.Station.stored(model.vertex_position(identifier))
                    if r3.within(proof,other,tolerance):
                        candidates.append(identifier)
                    elif np.array_equal(model.vertex_position(identifier),point):
                        raise r3.StationRefusal("distinct applied stations have identical output coordinates")
            else:
                candidates = [identifier for identifier in nearby(point) if identifier in model.vertices
                          and vertex_sources.get(identifier, set()) & sources
                          and np.linalg.norm(model.vertex_position(identifier)-point) <= tolerance]
            if candidates:
                protected = protected_source_vertices.intersection(candidates)
                if len(protected)>1:
                    raise GeometryError("distinct certified source vertices cannot be coalesced")
                chosen = next(iter(protected)) if protected else candidates[0]
                if protected and any(not np.array_equal(model.vertex_position(chosen),model.vertex_position(other))
                                     for other in candidates if other!=chosen):
                    raise GeometryError("certified source vertex would coalesce with a different stored point")
                vertex_sources[chosen].update(sources)
                for duplicate in candidates:
                    if duplicate==chosen:
                        continue
                    merge_existing_vertex(duplicate, chosen)
                return chosen
            for identifier in (() if exact_identity else canonical):
                # Canonical vertices still in used_vertices were offered by
                # nearby() and rejected above, provided its 2*tolerance grid
                # sees every vertex the norm test can accept (no underflow or
                # overflow at a moderate tolerance and point scale).
                if identifier in used_vertices and grid_exhaustive:
                    continue
                if identifier in model.vertices and vertex_sources[identifier] & sources and np.linalg.norm(model.vertex_position(identifier)-point) <= tolerance:
                    vertex_sources[identifier].update(sources)
                    return identifier
            identifier = model.add_point(*point)
            if exact_identity:
                generated_stations[identifier]=proof
            canonical.append(identifier); used_vertices.add(identifier)
            # The canonical skip above is exhaustive only while every stored
            # canonical vertex is also of moderate size (no overflowing norm).
            if not all(abs(float(value)) < 1e150 for value in model.vertex_position(identifier)):
                canonical_bounded[0] = False
            vertex_sources[identifier] = set(sources)
            for size, grid in grids.items():
                grid.setdefault(cell(size, model.vertex_position(identifier)), []).append(identifier)
            return identifier

        exact_section_edges = {}
        planned_as = {}

        def planned_faces(edge_id):         # a face that is cut already counts as the face of the plan
            return {planned_as.get(face_id, face_id) for face_id in model.faces_using_edge(edge_id)}

        def edge(path, face_id, path_index):
            check()
            if _rings is not None:
                own = _rings.edge(path, face_id, path_index)
                if own is not None:
                    if path.owners:
                        joint_ids.add(own.edge)
                    return own
            curve = path.curve
            if path.source_edge in retained_rulings:
                descendants = section_descendants.get(path.source_edge,(path.source_edge,))
                return retained_ruling_edge(model,retained_rulings[path.source_edge],descendants,
                                            strip_sources[face_id].path_endpoints[path_index])
            if path.source_edge in retained_caps:
                edge_id = path.source_edge
                authored = model.edges[edge_id]
                if authored.curve!=retained_caps[edge_id]:
                    raise GeometryError("retained strip cap carrier changed during application")
                return OrientedEdge(edge_id,curve==authored.curve)
            if section_bindings and type(path.event) is CapTraceEvent:
                key = section_key(path.event)
                binding = section_bindings.get(key)
                if binding is not None:
                    section = binding.curve
                    endpoints = tuple(section.exact_point(t) for t in (0,1))
                    ids = tuple(section_vertices[path.event.face_id,p] for p in endpoints)
                    if any(v not in model.vertices for v in ids):
                        raise GeometryError("shared section lost an exact source vertex")
                    forward = path.event.source_vertices==endpoints
                    if not forward and path.event.source_vertices!=endpoints[::-1]:
                        raise GeometryError("section occurrence differs from its certified endpoints")
                    if key not in exact_section_edges:
                        if binding.authored_via is None:
                            edge_id = model.add_curve(*ids,section)
                        else:
                            via = model.add_point(*map(float,binding.authored_via))
                            model.mark_construction_vertices((via,))
                            edge_id = model.add_arc(ids[0],via,ids[1])
                        exact_section_edges[key] = edge_id
                        edge_curves[edge_id] = freeze_edge(model,edge_id)
                        joint_ids.add(edge_id)
                    return OrientedEdge(exact_section_edges[key],forward)
            if interior is not None:
                bound = interior.boundary_edge(model, path)
                if bound is not None:
                    edge_curves[bound] = curve
                    joint_ids.add(bound)
                    return OrientedEdge(bound,True)
            sources = {("face", owner) for owner in (face_id, *path.owners)}
            sources.update(("member", member) for member in path.member_ids)
            attached = tuple(exact_incidence.get((face_id,path_index,t)) for t in (0,1))
            joined_cap = type(path.event) is CapTraceEvent and path.event.joined_from is not None
            if joined_cap:
                try:
                    attached = tuple(joined_vertices[face_id, world] for world in path.event.source_vertices)
                except KeyError as error:
                    raise GeometryError("joined cap has no exact authored vertex on an owning face") from error
            if exact_identity:
                if face_id in strip_sources:
                    pair=strip_sources[face_id].path_endpoints[path_index]
                    proofs=tuple(r3.Station.stored(v) for v in pair)
                else:
                    proofs=(r3.path_station(path,0),r3.path_station(path,1))
                start,end=(bound if bound is not None else vertex(None,sources,proof)
                           for bound,proof in zip(attached,proofs,strict=True))
            else:
                start,end=(bound if bound is not None else vertex(curve.evaluate(float(t)),sources)
                           for t,bound in enumerate(attached))
            incident = [edge_id for edge_id in model.edges_using_vertex(start)
                        if {model.edges[edge_id].start,model.edges[edge_id].end}=={start,end}]
            exact_cap = False
            if face_id in oblique_sources and path.source_edge is not None:
                from .rational_conic_span import RationalConicSpan
                exact_cap = type(curve) is RationalConicSpan
            if exact_cap:
                reverse = curve.subcurve(1,0)
                permitted = section_descendants.get(path.source_edge,{path.source_edge})
                candidates = [edge_id for edge_id in incident
                              if edge_id in permitted and edge_curves[edge_id] in (curve,reverse)]
                if not candidates:
                    raise GeometryError("oblique cap path lacks its original rational edge or split descendant")
            else:
                candidates = [edge_id for edge_id in incident if _coincident(curve,edge_curves[edge_id],tolerance)]
            seam = path.decomposition
            if seam and not candidates:
                # The rim of another face can pass a joint closer than the tolerance: the joint of the two faces stops
                # at the rim and goes on behind it, and the seam between lies on the rim. It is that edge, or the faces
                # would be loose there. No other edge that happens to be near is taken, and no seam across two joints.
                candidates = [edge_id for edge_id in incident if _takes_place_of(curve,edge_curves[edge_id],tolerance)]
                if candidates:
                    here,there = (np.asarray(model.vertex_position(v)) for v in (start,end))
                    joined = set.intersection(*({owner for other in arrangement.paths for t in (0.,1.) if other.owners
                        and np.linalg.norm(other.curve.evaluate(t)-corner) <= tolerance
                        and _runs_on(other.curve,corner,goal-corner) for owner in other.owners}
                        for corner,goal in ((here,there),(there,here))))-{face_id}
                    candidates = [edge_id for edge_id in candidates if joined & planned_faces(edge_id)
                                  and face_id not in planned_faces(edge_id)]
                seam = not candidates
            if candidates:
                edge_id = min(candidates)
                if _edge_preimage_draft is not None and len(candidates) > 1:
                    # Canonical shared-edge reuse: capture every participating
                    # authenticated occurrence before the duplicates orphan.
                    from .edge_subcurve_preimages import _record_edge_subcurve_unification
                    _record_edge_subcurve_unification(_edge_preimage_draft, edge_id,
                        tuple(candidate for candidate in candidates if candidate != edge_id),
                        model=model)
            elif isinstance(curve, LinePath):
                edge_id = model.add_line(start, end)
            elif isinstance(curve, BezierPath):
                controls = tuple(model.add_point(*point) for point in curve.controls[1:-1])
                model.mark_construction_vertices(controls)
                edge_id = model.add_spline(start, controls, end)
            elif isinstance(curve, EllipticArc) and (
                abs(np.linalg.norm(curve.u_vector)-np.linalg.norm(curve.v_vector)) <= tolerance
                and abs(float(np.asarray(curve.u_vector) @ curve.v_vector)) <= tolerance):
                if joined_cap:
                    midpoint = r3.output(r3.Station.on_curve(curve, Fraction(1, 2)), tolerance)
                else:
                    midpoint = curve.evaluate(.5)
                # The circle through three stored points of a short arc has a rounded center and radius (or none). Where it
                # is not the circle of the plan, by the least tolerance of the joined faces (.99: rounding), the arc is
                # stored as it is. But an end moved to a vertex farther than a curve may end from it keeps the three points.
                corners = np.asarray((model.vertex_position(start), model.vertex_position(end)))
                ends = curve.evaluate(np.asarray((0., 1.)))
                moved = np.any(np.linalg.norm(ends-corners, axis=1) > model.tolerance.effective_curve_fit_residual(
                    float(np.linalg.norm(ends[1]-ends[0]))))
                least = min(tolerances_by_face.get(owner, tolerance) for owner in (face_id, *path.owners))
                try:
                    frame = arc_frame(corners[0], midpoint, corners[1])
                    stored = moved or _coincident(curve, EllipticArc(
                        frame.center, frame.radius*frame.e1, frame.radius*frame.e2, 0., frame.sweep), .99*least)
                except DegenerateArcError:
                    stored = False
                if stored:
                    via = model.add_point(*midpoint)
                    model.mark_construction_vertices((via,))
                    edge_id = model.add_arc(start, via, end)
                    edge_curves[edge_id] = curve            # the other face finds the arc of the plan
                else:
                    edge_id = model.add_curve(start, end, curve)
            else:
                edge_id = model.add_curve(start, end, curve)
            edge_curves.setdefault(edge_id, freeze_edge(model, edge_id))
            if path.owners or path.decomposition and not seam:
                joint_ids.add(edge_id)
            if seam:
                model.tag(EntityRef("edge", edge_id), "intersection_decomposition_seam")
            return OrientedEdge(edge_id, model.edges[edge_id].start == start)

        from .r4_member_decomposition import MemberJunctionArrangement, prepare_junction, retire_caps
        if _rings is not None:                  # after the look at the used vertices: those of a ring are never merged
            _rings.prepare(model)
        exact_contacts = {}
        certified_cells = []
        joint_faces = {}
        for arrangement in plan.arrangements:
            check()
            tolerance = arrangement.world_tolerance
            face = model.faces[arrangement.face_id]
            retired_caps = {}
            if type(arrangement) is MemberJunctionArrangement:
                bound, retired_caps, root_id = prepare_junction(model,arrangement,check)
                mapping = dict(enumerate(bound))
                exact_contacts[(arrangement.face_id,arrangement.root_edge)] = root_id
            else:
                mapping = {index: edge(path, arrangement.face_id,index) for index, path in enumerate(arrangement.paths)}
            held = {mapping[index].edge for cell in arrangement.cells for loop in (cell.outer, *cell.holes) for index, _ in loop}
            for index, path in enumerate(arrangement.paths):
                if path.owners:
                    joint_faces.setdefault(mapping[index].edge, (path.owners, set()))[1].add(arrangement.face_id)
                if mapping[index].edge not in held and set(model.faces_using_edge(mapping[index].edge)) - {face.id}:
                    # This face takes another edge in its place, and would come loose from its neighbour.
                    raise GeometryError("a joint did not become one edge of both of its faces")
            strip = strip_sources.get(face.id)
            if isinstance(strip,NotchedSource):
                for index, use in mapping.items():
                    check()
                    start,end = model.oriented_start_vertex(use),model.oriented_end_vertex(use)
                    actual = tuple(tuple(map(Fraction,model.vertex_position(vertex))) for vertex in (start,end))
                    if actual!=strip.path_endpoints[index]:
                        raise GeometryError("notched cylinder path differs from its exact source endpoints")
            for index,path in enumerate(arrangement.paths):
                if type(path.event) is not CapTraceEvent:
                    continue
                key=section_key(path.event)
                if key not in section_bindings and not isinstance(strip_sources.get(path.event.face_id),NotchedSource):
                    continue
                check()
                edge_id=mapping[index].edge
                incidence=notched_caps.setdefault(key,{})
                if (incidence and edge_id not in incidence.values()) or face.id in incidence:
                    raise GeometryError("notched cap section does not use one edge on both owners")
                incidence[face.id]=edge_id
            def loop(values):
                return tuple(OrientedEdge(mapping[index].edge, mapping[index].forward == forward) for index, forward in values)
            loops = [(loop(cell.outer), tuple(loop(hole) for hole in cell.holes)) for cell in arrangement.cells]
            flat = arrangement if _rings is None else _rings.base(arrangement)      # without the closed cuts
            if getattr(flat, "certified", False):
                # T-b/D8 E2a (S10): certified after the whole batch's vertex mapping (below).
                from .material_arrangement import expected_cell_signatures
                certified_cells.append((arrangement.support,
                    [([(item.edge, item.forward) for item in outer],
                      [[(item.edge, item.forward) for item in hole] for hole in holes]) for outer, holes in (loops if flat is arrangement
                         else [(loop(cell.outer), [loop(hole) for hole in cell.holes]) for cell in flat.cells])],
                    expected_cell_signatures(flat)))
            if arrangement.orientation < 0:
                # The arrangement walks counterclockwise in the support chart; a face stored clockwise
                # (a pointed cone's facets are) keeps its sense so its neighbours still agree with it.
                def reverse(values):
                    return tuple(OrientedEdge(item.edge, not item.forward) for item in reversed(values))
                loops = [(reverse(outer), tuple(reverse(hole) for hole in holes)) for outer, holes in loops]
            if len(loops) == 1 and {item.edge for item in loops[0][0]} == {item.edge for item in face.loop} and (
                    {tuple(sorted(item.edge for item in hole)) for hole in loops[0][1]} ==
                    {tuple(sorted(item.edge for item in hole)) for hole in face.holes}):
                _store_extruded_support(model,face.id,arrangement.support,check)
                continue
            if len(loops) == 1:
                # A one-cell, area-conserving arrangement only updates trim
                # ports and canonical boundary edges. Keep its face identity
                # and support parameter frame, including existing attachments.
                outer,holes=loops[0]
                corners=model._detect_corners(outer)
                model._put_entity('face',replace(face,loop=outer,holes=holes,
                    corners=corners if len(corners)==4 else face.corners))
                _store_extruded_support(model,face.id,arrangement.support,check)
                continue
            snapshots = capture_face_attachments(model, face.id,check)
            child_definition = (replace(face,surface=arrangement.support,parameterization=None)
                                if not isinstance(face.surface,(Plane,Cylinder)) else face)
            model._delete_entity("face", face.id)
            children = []
            for outer, holes in loops:
                if isinstance(strip,NotchedSource):
                    support,parameterization,corners=face.surface,face.parameterization,None
                elif type(arrangement) is MemberJunctionArrangement:
                    # The rational cap pieces bind both trims in the authored cylinder chart.
                    support,parameterization,corners=face.surface,None,None
                elif face.id in cone_interiors:
                    support,parameterization,corners=arrangement.support,None,None
                elif _rings is not None and _rings.is_shell(face.id):
                    support,parameterization,corners=face.surface,face.parameterization,None
                elif strip is not None:
                    outer,support,parameterization,corners=rebase_strip(
                        model,child_definition,outer,holes,tolerance,strip,
                        exact_caps=retained_strip_curves.get(face.id,()))
                else:
                    outer,support,parameterization,corners=_child_support(model,child_definition,outer,holes,tolerance)
                    if _rings is not None and _rings.has(face.id) and support is face.surface:
                        parameterization=_rings.coordinates(face.id)
                if corners is not None and len(corners)!=4:
                    corners=None
                child = model.add_face_from_loop(outer, corners, surface=support)
                model._put_entity("face", replace(model.faces[child], holes=holes,
                    metadata=face.metadata, parameterization=parameterization))
                if isinstance(strip,NotchedSource) or face.id in retained_strip_curves:
                    from .r4_trim_membership import (CylinderTrim, OrthogonalCylinderTrim, certificate_for,
                                                     classify_point, oblique_trim_bound)
                    certificate=certificate_for(model,child,material_holes=True)
                    if (not oblique_trim_bound(certificate) if isinstance(strip,ObliqueSource) else
                            type(certificate) not in (CylinderTrim,OrthogonalCylinderTrim)):
                        raise GeometryError("published notched child lacks its closed cylinder trim proof")
                    for loop in (outer,*holes):
                        for use in loop:
                            check()
                            point=model.vertex_position(model.oriented_start_vertex(use))
                            if classify_point(certificate,point,tolerance).state!="Boundary":
                                raise GeometryError("published notched child has an unqualified boundary vertex")
                children.append(child)
            planned_as.update(dict.fromkeys(children, face.id))
            if retired_caps:
                retire_caps(model,retired_caps)
            if _rings is not None:
                _rings.record(model, face.id, loops, children, check)
            remap_face_attachments(model, face, children, snapshots,check,**({} if _rings is None or not _rings.has(face.id)
                else dict(locate=lambda *joint: _rings.locate(model, face.id, children, *joint, check), station=_rings.station,
                          carried=_rings.carried)))
            model.record_replacement(face.ref, tuple(EntityRef("face", child) for child in children))
            cone_contact = cone_interiors.pop(face.id,None)
            if cone_contact is not None:
                from .r4_cone_interior import apply_cone_interior_contact
                joint_ids.add(apply_cone_interior_contact(model,cone_contact,children,check))
        if any(owner in tolerances_by_face and owner not in used for owners, used in joint_faces.values() for owner in owners):
            raise GeometryError("a joint did not become one edge of both of its faces")
        if cone_interiors:
            raise GeometryError("paired cone graph is missing its two-cell arrangement")
        if any(set(owners)!={pair[0],pair[1]} for pair,owners in notched_caps.items()):
            raise GeometryError("notched cap section lacks one of its two material owners")
        if interior is not None:
            joint_ids.update(interior.finish(model, check, _edge_preimage_draft))
        from .member_arrangements import only_touches
        curves={axis.edge_id: axis.curve for axis in plan.axes}
        supports={item.face_id: item.support for item in plan.arrangements}
        crossing,touching=[],[]
        for contact in plan.contacts:
            (touching if only_touches(contact,curves,supports,check) else crossing).append(contact)
        member_contacts=[]
        # First the contacts that do not only touch: their stations are those of the joints without the others.
        def merged(station):
            while station not in model.vertices and station in merged_into:
                station = merged_into[station]
            return station
        own_stations=()
        for row, contact in enumerate((*crossing, *touching)):
            check()
            if row == len(crossing):
                own_stations=[merged(station) for _contact, station in member_contacts]
            tolerance = contact.world_tolerance
            sources = {("member", member) for member, _parameter in contact.member_parameters}
            if contact.face_id is not None:
                sources.add(("face", contact.face_id))
            exact_vertex = exact_contacts.get((contact.face_id,contact.edge_ids[0])) if len(contact.edge_ids)==1 else None
            if exact_vertex is not None:
                if tuple(model.vertex_position(exact_vertex)) != contact.position:
                    raise GeometryError("applied member junction differs from its source station")
                member_contacts.append((contact,exact_vertex))
            else:
                member_contacts.append((contact,vertex(np.asarray(contact.position), sources)))
        if not touching:
            own_stations=[merged(station) for _contact, station in member_contacts]
        # A later contact at the same place can merge the vertex of an earlier one. Each step is within the tolerance; together
        # they can take a member off the face of the earlier contact.
        for contact, station in member_contacts:
            if station not in model.vertices and type(supports.get(contact.face_id)) in (Plane, Cylinder, Cone):
                point = model.vertex_position(merged(station))
                if not segment_on_support(supports[contact.face_id], point, point,
                                          contact.world_tolerance*1.001+8*math.ulp(float(np.abs(point).max()))):
                    raise GeometryError(
                        f"members {', '.join(str(member) for member, _value in contact.member_parameters)}: the common point with the "
                        f"other items there is off face:{contact.face_id} by more than the tolerance")
        member_contacts=[(contact, merged(station)) for contact, station in member_contacts]
        # Where a contact that only touches moved a joint to a corner, its other contacts are there as well, at the ends of the
        # members. Anywhere else the place of the plan decides as it is; the two are one to the rounding.
        touched={station for _contact, station in member_contacts[len(crossing):]}
        def place_of(contact, station):
            position, vertex_place = np.asarray(contact.position), model.vertex_position(station)
            moved = station in touched and np.linalg.norm(vertex_place-position) > contact.world_tolerance*1e-3
            return vertex_place if moved else position
        _canonicalize_member_edges(model, edge_curves, plan.axes, joint_ids, check)
        # A later physical trace can coincide with a previously artificial
        # seam. Reconcile after all faces and member edges are canonicalized:
        # another face's old boundary must not restore the artificial marker.
        for edge_id in sorted(joint_ids):
            check()
            reference = EntityRef("edge", edge_id)
            if "intersection_decomposition_seam" in model.tags_for(reference):
                model.untag(reference, "intersection_decomposition_seam")
        # Contacts in the immutable plan use the original axis coordinates.
        # Resolve their retained world stations after every split/canonicalization.
        member_contacts = [(contact if (len(contact.edge_ids)==1 and
            (contact.face_id,contact.edge_ids[0]) in exact_contacts) else replace(contact, member_parameters=tuple(
            (member, _member_parameter(model, member, place_of(contact, station),
                contact_ranges[member, parameter], contact.world_tolerance))
            for member, parameter in contact.member_parameters)), station)
            for contact, station in member_contacts]
        existing_points = []
        if plan.skew_contacts:
            from .r4_skew_incidence import apply_contact as apply_skew_contact
            for contact in plan.skew_contacts:
                joint_ids.update(apply_skew_contact(model,contact,check,_edge_preimage_draft,intent=policy.intent))
        for contact in plan.coincident_contacts:
            check()
            from .r4_cap_contact_split import CoincidentCapSplit, apply_split
            if contact in embedded_tangents:
                from .r4_tangent_embedded import apply_embedded_tangent
                shared,points = apply_embedded_tangent(model,contact,check,_edge_preimage_draft,merge_existing_vertex)
                joint_ids.update(shared)
                existing_points.extend(points)
                continue
            if contact in ruling_splits:
                if not contact.incident(model):
                    raise GeometryError("coincident cylinder ruling source changed during application")
                for duplicate, chosen in contact.aliases:
                    merge_existing_vertex(duplicate, chosen)
                from .r4_ruling_contact_split import apply_ruling_split
                joint_ids.update(apply_ruling_split(model, contact, check, _edge_preimage_draft))
                continue
            if type(contact) is CoincidentCapSplit:
                if not contact.incident(model):
                    raise GeometryError("coincident cylinder cap source changed during application")
                joint_ids.add(apply_split(model, contact, check, _edge_preimage_draft))
                continue
            if not contact.incident(model):
                raise GeometryError("coincident cylinder source incidence changed during application")
            if contact.kind == "edge":
                joint_ids.add(contact.source_id)
            else:
                position = tuple(map(float, model.vertex_position(contact.source_id)))
                existing_points.append((FacePointContact(contact.face_ids, position, contact.world_tolerance),
                                        contact.source_id,None))
        for contact, source_vertex, interior_owners in (*((item,None,None) for item in plan.face_contacts), *existing_points):
            check()
            tolerance=contact.world_tolerance
            prebound = interior_owners is not None
            tangent = prebound or contact in tangent_points
            if tangent and not prebound:
                from .r4_cylinder_tangent_point import live_tangent_vertices, split_tangent_ports
                ports = sorted(set(live_tangent_vertices(model,contact)))
                station = ports[0] if ports else model.add_point(*contact.position)
                for duplicate in ports[1:]:
                    merge_existing_vertex(duplicate,station)
                split_tangent_ports(model,contact,station,check,_edge_preimage_draft)
            else:
                station = source_vertex if source_vertex is not None else vertex(
                    np.asarray(contact.position), {('face',face) for face in contact.face_ids})
            if policy.intent is ConnectionIntent.CONNECT:
                from .joint_edges import query_joint_edge
                incident={face for edge_id in model.edges_using_vertex(station)
                          for face in model.faces_using_edge(edge_id)}
                if prebound:
                    incident.update(interior_owners)
                owners={sheet for face in incident for use_id in model._face_structural_uses.get(face,())
                        for sheet in (model.face_uses[use_id].sheet_id,)}
                selected_owners={sheet for parent in contact.face_ids
                    for ref in model.resolve_ref(EntityRef('face',parent)) if ref.id in incident
                    for use_id in model._face_structural_uses.get(ref.id,())
                    for sheet in (model.face_uses[use_id].sheet_id,)}
                connected={owner:{owner} for owner in owners}
                for edge_id in model.edges_using_vertex(station):
                    joint=query_joint_edge(model,edge_id)
                    if joint.declared:
                        edge_owners={owner.id for owner in joint.sheets}
                        for owner in edge_owners:
                            connected.setdefault(owner,{owner}).update(edge_owners)
                reached=set();pending=list(sorted(selected_owners)[:1])
                while pending:
                    owner=pending.pop()
                    if owner in reached:continue
                    reached.add(owner);pending.extend(connected.get(owner,{owner})-reached)
                if selected_owners and selected_owners<=reached:
                    # Existing declared incident joints also connect their
                    # common station. Descendant point pairs must not add
                    # redundant relations on every idempotent batch replay.
                    continue
                from .structural import AttachmentKind,AttachmentTargetKind,AttachmentEvidence,ParameterRange
                for parent in contact.face_ids:
                    for face in sorted(ref.id for ref in model.resolve_ref(EntityRef('face',parent))
                                       if ref.id in incident):
                        point=model.vertex_position(station)
                        if tangent:
                            from .attachment_stations import certified_tangent_attachment_station
                            uv,residual = certified_tangent_attachment_station(model,face,point,tolerance)
                        elif source_vertex is not None:
                            from .r4_coincident_cylinders import source_vertex_attachment_station
                            uv,residual = source_vertex_attachment_station(model,face,point,tolerance)
                        else:
                            uv=model.face_local_uv(face,point)
                            residual=_face_contact_residual(model,face,point,uv)
                        if residual>tolerance:
                            raise GeometryError('canonical face contact exceeds its qualified tolerance')
                        target_parameters = tuple(ParameterRange(float(value),float(value)) for value in uv)
                        provenance = {'contract':'ANYGEOMETRY_ANALYTIC_FACE_POINT_JOINT_V1'}
                        if prebound:
                            from .attachment_stations import has_qualified_vertex_attachment
                            if has_qualified_vertex_attachment(model,station,face,target_parameters,residual,tolerance):
                                continue
                        model.ensure_attachment(None,AttachmentKind.VERTEX_ON_FACE,
                            AttachmentTargetKind.FACE,face,ParameterRange(0.,0.),
                            target_parameters,
                            source_kind='vertex',source_id=station,connection_intent=ConnectionIntent.CONNECT,
                            evidence=AttachmentEvidence.EXACT,max_residual=residual,tolerance_used=tolerance,
                            provenance=provenance)
        if policy.intent in (ConnectionIntent.CONNECT, ConnectionIntent.IMPRINT):
            from .member_joints import declare_member_contacts, declare_member_boundaries
            declare_member_contacts(model,[(*item,own) for item,own in zip(member_contacts,own_stations)],check,
                                    sheet_target_ids={operand.id for operand in plan.operands if operand.kind=='sheet'},
                                    intent=policy.intent,
                                    touching=member_contacts[len(own_stations):])
            declare_member_boundaries(model,(member for axis in plan.axes for member in axis.member_ids),check,
                                      intent=policy.intent)
        if policy.intent is ConnectionIntent.CONNECT:
            from .joint_edges import declare_joint_edge
            for edge_id in sorted(joint_ids):
                declare_joint_edge(model,edge_id,
                    model.tolerance.effective_length(model.edge_length(edge_id)))
        # Whatever the cause, and after every merge of vertices and edges.
        _refuse_loose_joints(model, ((edge_id, owners) for edge_id, (owners, _) in joint_faces.items()),
                             planned_faces, tolerances_by_face, check)
        if certified_cells:
            # T-b/D8 E2a (S10): every vertex of the batch is mapped now (later arrangements, member and
            # face contacts can merge vertices of earlier faces); the persisted cells of every
            # certified arrangement must still form its planar subdivision, else the detached
            # candidate is refused before publication.
            from .material_arrangement import certify_persisted_cells
            for support, cells, expected in certified_cells:
                certify_persisted_cells(support, cells,
                                        lambda edge: (model.edges[edge].start, model.edges[edge].end),
                                        model.vertex_position, check, expected=expected)
        # Decision 220: the detached candidate (or the caller's transaction) is refused when a new quadric
        # edge computes points off its supports. Last, so every split and replaced edge is seen. It honours
        # cancellation and spends none of the predicate budget.
        if checked_supports:
            require_new_edges_on_supports(model, earlier_quadric_edges, check_cancelled)
        if _rings is not None:
            _rings.verify(model, check)
        if _accept is not None:
            _accept(model)
        check()
    # Neighbouring NURBS faces: the edges that already join them, as from the faces-only route. Reported, not edited.
    joint_ids.update(ref.id for edge_id in joined for ref in model.resolve_ref(EntityRef("edge", edge_id)))
    change_set=model.last_change_set
    reused=model.revision == plan.revision
    if outer_journal is not None:
        after_keys=keys()
        added=tuple(sorted(after_keys-before_keys)); removed=tuple(sorted(before_keys-after_keys))
        updated=tuple(sorted((set(outer_journal.changed)|set(outer_journal.structural_before)) &
                             before_keys & after_keys))
        change_set=ChangeSet(plan.revision,model.revision,added=added,removed=removed,modified=updated)
        reused=not (added or removed or updated)
    return IntersectionApplication(plan, change_set,
        tuple(model.handle("edge", identifier) for identifier in sorted(joint_ids)), reused)


def apply_intersections(model, plan, *, policy, _accept=None):
    """Apply on a detached candidate, then publish one complete owner change.

    Failed or cancelled candidates never consume live allocator IDs. This is
    stronger than the normal edit transaction's monotonic allocation rule.
    ``_accept(candidate)`` raises when the caller cannot use the outcome of a plan with members.
    """
    junction_policy = _junction_bounds_policy(False) if _policy(policy).max_predicates is not None else nullcontext()
    with root_isolation_memo(), _timed_phase('intersection_application'), junction_policy:
        result = _apply_intersections(model, plan, policy=policy, _accept=_accept)
    if isinstance(plan, TopologyCertifiedPlan) and type(result) is IntersectionApplication:
        # Only reached after _validate_policy accepted the state-T plan (matrix row 3). A committed
        # publication already carries a TopologyCertifiedChangeSet; an unchanged or cached one gets it here.
        result = TopologyCertifiedApplication(result.plan, _certified_change_set(result.change_set, plan),
                                              result.joint_edges, result.reused,
                                              plan.planning_mode, plan.r_max, plan.certificate_version,
                                              plan.seam_policy, plan.seam_policy_version)
    return result


def _apply_intersections(model, plan, *, policy, _accept=None, _rings=None):
    if not isinstance(plan, IntersectionPlan):
        raise TypeError("apply_intersections needs an IntersectionPlan")
    if plan.closed_cuts is not None and _rings is None:
        from importlib import import_module
        return import_module('.closed_section_cuts', __package__)._apply_plan(
            model, plan, _policy(policy), lambda rings: _apply_intersections(
                model, plan, policy=policy, _accept=_accept, _rings=rings))
    effective = _policy(policy)
    resolve_planning_mode(effective)                # an invalid mode is refused on every route
    resolve_seam_policy(effective)                  # so is an invalid seam policy (RS-0)
    if isinstance(plan, TopologyCertifiedPlan):
        # A state-T plan is validated before any route dispatch (matrix rows 3-11).
        _validate_policy(plan, effective, model)
    from .material_arrangement import SourceStationPath
    if not r3_source_stations.enabled() and any(
            isinstance(path,SourceStationPath) for arrangement in plan.arrangements for path in arrangement.paths):
        raise r3_source_stations.StationRefusal("a source-station plan requires its active application context")
    from .existing_material_preparation import is_existing_plan, eligible, apply_existing
    # Mode-agnostic routes: the caller's policy object is passed through unchanged (their policy
    # pins and callbacks must see a change made during the apply); the mode is a separate override.
    if is_existing_plan(plan):
        return apply_existing(model, plan, effective, planning_mode="exact")
    if effective.face_connections and eligible(model, plan.operands):
        raise GeometryError('same-chart material preparation plan is not owner-issued')
    from .bounded_nurbs import is_bounded_plan, handles_bounded, apply_bounded
    active_faces = all(h.kind == 'face' and h.id in model.faces for h in plan.operands)
    if _rings is None and (is_bounded_plan(plan) or (active_faces and handles_bounded(model, plan.operands))):
        return apply_bounded(model, plan, effective, planning_mode="exact")
    _validate_policy(plan,effective,model)
    if model.model_id != plan.model_id:
        raise GeometryError("intersection plan belongs to another model")
    if model.revision != plan.revision:
        receipt = getattr(model, "_intersection_application_receipt", None)
        if (receipt is not None and receipt[0] is plan and receipt[1] == model.revision
                and receipt[2] == to_dict(model)["checksum"]["value"]):
            from .preparation_epochs import _seals
            face_receipt=getattr(model,'_prepared_face_preimages_receipt',None)
            epoch_bound=model in _seals or (face_receipt is not None and
                getattr(face_receipt[0],'attachment_source_ids',None) is not None)
            epoch_digest=None
            if epoch_bound:
                from .prepared_face_preimages import _current_receipt,_binding_checksum
                from .native_support_snapshots import capture_native_supports
                binding=_current_receipt(model)
                if (binding.attachment_source_ids is None or binding.current_native_supports is None or
                        any(kind not in ('plane','cylinder') for _,kind,_ in binding.current_native_supports) or
                        capture_native_supports(model)!=binding.current_native_supports):
                    raise GeometryError('cached epoch native support binding is unavailable or changed')
                epoch_digest=_binding_checksum(binding)
            if effective.cancellation_check is not None and effective.cancellation_check():
                raise GeometryError("intersection application cancelled")
            # A callback can perform unrelated authoring; refuse the cached
            # result without rolling back that authoring.
            if (getattr(model,'_intersection_application_receipt',None) is not receipt or
                    model.revision!=receipt[1] or _qualified_model_state(model)['checksum']['value']!=receipt[2]):
                raise GeometryError('geometry changed during intersection reuse')
            if epoch_bound:
                binding=_current_receipt(model)
                if (_binding_checksum(binding)!=epoch_digest or
                        capture_native_supports(model)!=binding.current_native_supports):
                    raise GeometryError('native support or epoch source binding changed during cached application')
            return IntersectionApplication(plan, ChangeSet(model.revision, model.revision),
                tuple(model.handle("edge", identifier) for identifier in receipt[3]), True)
        raise GeometryError("intersection plan is stale")
    if to_dict(model)["checksum"]["value"] != plan.source_checksum:
        raise GeometryError("intersection plan source binding changed")
    from .preparation_epochs import _epoch_plan_required,_native_plan_supports
    if _epoch_plan_required(model):
        from .native_support_snapshots import capture_native_supports
        if capture_native_supports(model)!=_native_plan_supports(plan):
            raise GeometryError('epoch intersection plan native support binding changed')
    if model._transaction_journal is not None:
        _refuse_journaled_route(plan)
        from .preparation_epochs import _has_epoch_permit
        if _has_epoch_permit(model):
            raise GeometryError('first preparation of a new epoch requires the committed owner path')
        # Join the caller's atomic transaction. Snapshot adoption is forbidden
        # while a journal is active; ordinary owner writes participate in that
        # journal and its complete rollback instead.
        if effective.intent is ConnectionIntent.REUSE_EXISTING:
            candidate=model.clone(preserve_identity=True)
            outcome=_apply_intersections_in_place(candidate,plan,policy=effective,_accept=_accept)
            if candidate.revision != plan.revision:
                raise GeometryError("REUSE_EXISTING requires compatible existing topology")
            return IntersectionApplication(plan,ChangeSet(model.revision,model.revision),
                                           outcome.joint_edges,True)
        model._transaction_journal.exact_allocator_rollback=True
        return _apply_intersections_in_place(model,plan,policy=effective,_accept=_accept)
    from .prepared_face_preimages import (_capture_application_preimages,
        _compose_application_preimages, _publish_application_preimages)
    from .edge_subcurve_preimages import (_capture_edge_subcurve_preimages,
        _finalize_edge_subcurve_preimages, _publish_edge_subcurve_preimages)

    def provenance_check(*_stage):
        if effective.cancellation_check is not None and effective.cancellation_check():
            raise GeometryError("intersection edge provenance cancelled")

    authored_preimages = _capture_application_preimages(model, allow_seed=effective.face_connections)
    from .native_support_snapshots import capture_native_supports
    epoch_native_source=capture_native_supports(model) if authored_preimages is not None and authored_preimages.attachment_source_ids is not None else None
    edge_draft = _capture_edge_subcurve_preimages(model, allow_seed=effective.face_connections,
        cancellation_check=provenance_check)
    candidate = model.clone(preserve_identity=True)
    from .preparation_epochs import (_begin_attachment_draft, _finish_attachment_draft,
                                    _discard_attachment_draft, _consume_epoch)
    _begin_attachment_draft(candidate,authored_preimages)
    try:
        outcome = _apply_intersections_in_place(candidate, plan, policy=policy,
            _edge_preimage_draft=edge_draft, _accept=_accept, _rings=_rings)
        recorded = isinstance(plan, TopologyCertifiedPlan) and candidate.revision != plan.revision
        if recorded:
            # Row 3: the route record is part of the sealed candidate document; _publish_topology
            # writes the same record on the owner, so both documents stay equal. An application that
            # changes nothing publishes nothing and records nothing.
            _record_publication(candidate, plan)
        finished_sources=_finish_attachment_draft(candidate)
        attachment_sources,derived_sources=finished_sources if finished_sources is not None else (None,None)
    finally:
        _discard_attachment_draft(candidate)
    authored_preimages = _compose_application_preimages(candidate, authored_preimages,
        outcome.change_set.replacements,attachment_source_ids=attachment_sources,epoch_derived_attachment_ids=derived_sources)
    edge_preimages = _finalize_edge_subcurve_preimages(candidate, edge_draft,
        cancellation_check=provenance_check)
    epoch_native_candidate=capture_native_supports(candidate) if epoch_native_source is not None else None
    sealed_candidate_checksum = (edge_preimages.binding.source_checksum if edge_preimages is not None
        else authored_preimages.source_checksum if authored_preimages is not None
        else to_dict(candidate)["checksum"]["value"])
    if effective.intent is ConnectionIntent.REUSE_EXISTING and candidate.revision != plan.revision:
        raise GeometryError("REUSE_EXISTING requires compatible existing topology")
    if effective.cancellation_check is not None and effective.cancellation_check():
        raise GeometryError("intersection application cancelled before commit")
    if model.revision != plan.revision or _qualified_model_state(model)["checksum"]["value"] != plan.source_checksum:
        raise GeometryError("geometry changed before intersection commit")
    # The last policy callback must not alter the detached result after its
    # topology/provenance proofs. No callback follows this preflight before the
    # committed snapshot is adopted.
    if _qualified_model_state(candidate)["checksum"]["value"] != sealed_candidate_checksum:
        raise GeometryError("intersection candidate changed before commit")
    if epoch_native_source is not None and (capture_native_supports(model)!=epoch_native_source or
            capture_native_supports(candidate)!=epoch_native_candidate):
        raise GeometryError('native geometry changed before epoch commit')
    from .prepared_material_source_transfer import (_prepare_unchanged_face_lineage, _publish_unchanged_face_lineage,
                                                    _restore_source_lineage)
    lineage = _prepare_unchanged_face_lineage(model, candidate)
    before = model.revision
    original_faces = set(model.faces)
    covered_faces = {operand.id for operand in plan.operands if operand.kind == "face"}
    for operand in plan.operands:
        if operand.kind == "sheet":
            covered_faces.update(model.face_uses[use].face_id
                                 for use in model.sheets[operand.id].face_use_ids)
    complete_material = effective.face_connections and original_faces <= covered_faces
    staged_epoch=authored_preimages is not None and authored_preimages.attachment_source_ids is not None
    if staged_epoch:
        _publish_application_preimages(candidate,authored_preimages,
            tuple(sorted(candidate.faces)) if complete_material else (),sealed_candidate_checksum)
        import weakref
        if edge_preimages is not None and edge_preimages.owner() is not model:
            raise GeometryError('epoch edge provenance belongs to another owner')
        staged_edges=replace(edge_preimages,owner=weakref.ref(candidate)) if edge_preimages is not None else None
        _publish_edge_subcurve_preimages(candidate,staged_edges,sealed_candidate_checksum)
        candidate._intersection_preparation_receipt=(plan,candidate.revision,sealed_candidate_checksum,
            tuple(sorted(candidate.faces)) if complete_material else ())
    if staged_epoch:
        saved_state=dict(model.__dict__)
        # Keep the original store/view and feature-owner objects. Snapshot only
        # mutable containers changed by adoption, and restore them in place. Adoption replaces their
        # contents and edits no record, so shallow copies suffice, as in _publish_qualified. Deep copies
        # gave back copies of the hooks' objects, and records whose arrays could be written.
        hooks=model._change_hooks
        saved_containers=[(value,value.copy()) for value in saved_state.values()
                          if type(value) in (dict,list,set)]
        from .preparation_epochs import _permits,_seals
        saved_seal,saved_permit=_seals.get(model),_permits.get(model)
    announcement=None
    try:
        if staged_epoch:
            # The hooks are called last: a step that fails restores the owner, revision included, so
            # no hook may have seen the new revision by then (decision 237 (coordinator)).
            model._change_hooks=[]
        from .r4_trim_membership import deciding_document
        with deciding_document():           # publishing a plan, not a load
            _publish_topology(model, candidate.topology_snapshot(), plan if recorded else None)
        result = IntersectionApplication(plan,
            model.last_change_set if model.revision != before else ChangeSet(before, before),
            tuple(model.handle("edge", edge.id) for edge in outcome.joint_edges), model.revision == before)
        # Bind the exact committed result, including an unchanged/idempotent batch.
        # Only complete original-face classification certifies material ownership.
        checksum = to_dict(model)["checksum"]["value"]
        if staged_epoch:
            from .native_support_snapshots import capture_native_supports
            if capture_native_supports(model)!=capture_native_supports(candidate):
                raise GeometryError('native geometry changed during epoch publication')
        if model.revision != before:
            model._intersection_application_receipt = (plan, model.revision,
                checksum, tuple(edge.id for edge in result.joint_edges))
        model._intersection_preparation_receipt = (plan, model.revision, checksum,
            tuple(sorted(model.faces)) if complete_material else ())
        if staged_epoch:
            _publish_application_preimages(model,authored_preimages,
                model._intersection_preparation_receipt[3],checksum)
            _publish_edge_subcurve_preimages(model,edge_preimages,checksum)
        else:
            _publish_application_preimages(model, authored_preimages,
                                          model._intersection_preparation_receipt[3], checksum)
            _publish_edge_subcurve_preimages(model, edge_preimages, checksum)
        if staged_epoch:
            model._change_hooks=hooks
            if model.revision!=before:
                announcement=_Announcement(hooks,model._last_change_set)
        _publish_unchanged_face_lineage(model, lineage)
        if authored_preimages is not None and edge_preimages is not None:
            _consume_epoch(model)
    except BaseException:
        if staged_epoch:
            _restore_source_lineage(model, lineage)
            for container,contents in saved_containers:
                if type(container) is list:container[:]=contents
                else:container.clear();container.update(contents)
            model.__dict__.clear();model.__dict__.update(saved_state)
            if saved_seal is None:_seals.pop(model,None)
            else:_seals[model]=saved_seal
            if saved_permit is None:_permits.pop(model,None)
            else:_permits[model]=saved_permit
        raise
    if announcement is not None:
        try:
            announcement.send(model)
        except BaseException:
            announcement.finish(model)
            raise
    return result



def has_current_intersection_preparation(model, *, face_ids=None):
    """Whether the owner has a current, complete material-preparation receipt.

    This read-only query certifies a previous complete batch, not arbitrary
    existing topology. Receipts are local, revision/checksum bound and excluded
    from documents. Edits, clone/load/undo and partial batches require fresh
    classification. Invalid requested faces raise GeometryError.
    """
    from .intersections import _normalize_operand
    from .serialization import _serialized_model_state
    selected = set(model.faces) if face_ids is None else set()
    if face_ids is not None:
        for value in face_ids:
            operand = _normalize_operand(model, value)
            if operand.kind != "face":
                raise GeometryError("preparation binding requires face operands")
            selected.add(operand.id)
    receipt = getattr(model, "_intersection_preparation_receipt", None)
    if receipt is None:
        return False
    plan, revision, checksum, coverage = receipt
    eligible = bool(coverage and selected <= set(coverage)
                and model.revision == revision
                and model.model_id == plan.model_id
                and plan.content_checksum == _plan_content(plan))
    if not eligible:
        return False
    if _serialized_model_state(model)["checksum"]["value"] == checksum:
        return True
    # A changed raw state no longer has prior qualification. Preserve the
    # public invalid-topology error before reporting a valid stale receipt.
    # Exact unchanged content keeps the fingerprint-only read path above.
    to_dict(model)
    return False


def clone_prepared_geometry(model, *, new_preparation_epoch=False):
    """Detach an exact mesh-attempt copy, preserving a valid local owner proof.

    Ordinary unprepared copies retain normal clone behavior. Prepared copies
    preserve logical document identity and their complete bound receipt only
    after verifying the source and copy have identical committed checksums.
    The source stays unchanged; edits to either copy invalidate its binding.
    """
    if type(new_preparation_epoch) is not bool:
        raise GeometryError('new_preparation_epoch must be a plain boolean')
    if new_preparation_epoch:
        if model._transaction_journal is not None:
            raise GeometryError('a new preparation epoch requires committed source geometry')
        from .native_support_snapshots import capture_native_supports
        before=to_dict(model);native=capture_native_supports(model)
        made=model.clone(preserve_identity=False)
        copied=to_dict(made)
        from .serialization import _clone_content_payload
        source_payload=_clone_content_payload(before)
        clone_payload=_clone_content_payload(copied)
        if (made.model_id==model.model_id or source_payload!=clone_payload or
                capture_native_supports(made)!=native or capture_native_supports(model)!=native or to_dict(model)!=before):
            raise GeometryError('preparation epoch clone changed source or native geometry')
        from .preparation_epochs import _issue_epoch
        _issue_epoch(made)
        from .prepared_material_source_transfer import _register_source_clone
        _register_source_clone(model, made)
        return made
    prepared = has_current_intersection_preparation(model)
    receipt = getattr(model, "_intersection_preparation_receipt", None)
    made = model.clone(preserve_identity=prepared)
    if prepared:
        checksum = receipt[2]
        if (to_dict(model)["checksum"]["value"] != checksum
                or to_dict(made)["checksum"]["value"] != checksum):
            raise GeometryError("prepared geometry changed during detached copying")
        made._intersection_preparation_receipt = receipt
        from .prepared_face_preimages import _copy_current_preimages
        _copy_current_preimages(model, made)
        from .edge_subcurve_preimages import _copy_current_edge_subcurve_preimages
        _copy_current_edge_subcurve_preimages(model, made)
    from .prepared_material_source_transfer import _register_source_clone
    _register_source_clone(model, made)
    return made


def set_prepared_face_corners(model, updates):
    """Atomically change corner indices without losing a current material proof.

    Only explicit analytic supports without a separate parameterization qualify:
    their material is defined by the unchanged support and trim loops, not corner
    indices. A stale or partial preparation, topology-backed map, nested transaction
    or any other document change is rejected. This does not refresh application
    receipts or make old plans applicable after an edit.

    Change hooks precede publication of the new receipt. The proof query is
    fail-closed during hooks and current on return.
    """
    if model._transaction_journal is not None:
        raise GeometryError("prepared corner editing requires no active transaction")
    if not has_current_intersection_preparation(model):
        raise GeometryError("prepared corner editing requires a current complete preparation")
    original = to_dict(model)
    receipt = model._intersection_preparation_receipt
    from .prepared_face_preimages import _current_receipt, _publish_application_preimages
    from .edge_subcurve_preimages import (_capture_edge_subcurve_preimages,
        _finalize_edge_subcurve_preimages, _publish_edge_subcurve_preimages)
    edge_draft = _capture_edge_subcurve_preimages(model, allow_seed=False)
    try:
        authored_preimages = _current_receipt(model)
    except GeometryError:
        authored_preimages = None
    try:
        requested = {key: tuple(value) for key, value in updates.items()}
    except (AttributeError, TypeError) as exc:
        raise GeometryError("prepared corner updates must map face IDs to corner indices") from exc
    for identifier in requested:
        if type(identifier) is not int or identifier not in model.faces:
            raise GeometryError("prepared corner update references an invalid face")
        face = model.faces[identifier]
        if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
               for value in requested[identifier]):
            raise GeometryError("prepared corner indices must be integers")
        if (type(face.surface) not in (Plane, Cylinder, Cone, ExtrudedSurface)
                or face.parameterization is not None):
            raise GeometryError("prepared corner editing requires an explicit corner-independent support")
    candidate = clone_prepared_geometry(model)
    with candidate.transaction():
        for identifier in sorted(requested):
            candidate.set_face_corners(identifier, requested[identifier])
    actual = to_dict(candidate)
    # Compare the entire certified document, not only the edited faces. Even
    # derived feature/ownership changes must fail this narrow operation closed.
    expected = dict(original)
    expected['faces'] = [dict(face, corners=list(candidate.faces[face['id']].corners))
                         if face['id'] in requested else face for face in original['faces']]
    expected['revision'], expected['checksum'] = actual['revision'], actual['checksum']
    if actual != expected:
        raise GeometryError("prepared corner update changed fields other than corner indices")
    if to_dict(model) != original:
        raise GeometryError("geometry changed during prepared corner editing")
    if actual == original:
        return
    edge_preimages = _finalize_edge_subcurve_preimages(candidate, edge_draft)
    from .r4_trim_membership import deciding_document
    with deciding_document():           # publishing a preparation, not a load
        model.restore_topology(candidate.topology_snapshot())
    plan, _revision, _checksum, coverage = receipt
    model._intersection_preparation_receipt = (
        plan, model.revision, to_dict(model)['checksum']['value'], coverage)
    _publish_application_preimages(model, authored_preimages, coverage,
                                  model._intersection_preparation_receipt[2])
    _publish_edge_subcurve_preimages(model, edge_preimages,
                                   model._intersection_preparation_receipt[2])
