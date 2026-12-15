"""Opt-in face splitting at source-qualified eight-sector ruling stations."""
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace
from fractions import Fraction as F
from math import inf, nextafter, pi, ulp

from .curves import Straight
from .definition_binding import definition_checksum
from .exact_predicates import Canonical, L_MAX, exact_cross, exact_dot, exact_vector
from .r4_support_events import R4SupportRefusal


# None (off) when idle: the planning ledger requires an idle context variable to be None.
_enabled = ContextVar("experimental_stored_ruling_join", default=None)
_step = F(pi / 4)
_starts = tuple(F(float(_step) * i) for i in range(8))


@contextmanager
def experimental_stored_ruling_join():
    """Enable only the proved eight-sector topology route."""
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)


def enabled():
    return _enabled.get() is True


def _refuse(reason):
    raise R4SupportRefusal(f"stored_ruling_join:{reason}")


def _vector_sub(a, b):
    return tuple(x - y for x, y in zip(a, b, strict=True))


def _max_abs(box):
    return max(abs(box.lo), abs(box.hi))


def _distance_squared(world, point):
    return sum(max(abs(box.lo - p), abs(box.hi - p)) ** 2
               for box, p in zip(world, point, strict=True))


def _round_budget(magnitude):
    return F(ulp(nextafter(float(magnitude), inf))) / 2


def _sector_index(trim, event):
    from .r4_trim_membership import CylinderTrim

    if type(trim) is not CylinderTrim or trim.holes or F(trim.support.sweep_angle) != _step:
        _refuse("source does not have the audited eight-sector trim")
    for axis in trim.frame:
        if sum(abs(x) for x in axis) != 1 or any(x not in (-1, 0, 1) for x in axis):
            _refuse("source frame is outside the audited signed coordinate axes")
    if any(exact_dot(a, b) for a, b in zip(trim.frame, (*trim.frame[1:], trim.frame[0]), strict=True)):
        _refuse("source frame is not orthogonal")
    try:
        return _starts.index(event.source_angles[0])
    except ValueError:
        _refuse("source start angle does not follow the audited schedule")


def _prove_bound(engine, trim, center, i, p, original, world):
    radius = trim.radius
    radial, tangent, axis = trim.frame
    phase = engine.mul(engine.pi(), F(i + p, 4))
    authored_index = (i + p) % 8
    authored_phase = engine.mul(engine.pi(), F(authored_index, 4))
    authored_error = radius * _max_abs(engine.sub(_starts[authored_index], authored_phase))
    diag = engine.sqrt(F(1, 2))
    zero, one, negative = (engine.box(v) for v in (0, 1, -1))
    minus_diag = engine.neg(diag)
    sine, cosine = (
        (zero, one), (diag, diag), (one, zero), (diag, minus_diag),
        (zero, negative), (minus_diag, minus_diag), (negative, zero), (minus_diag, diag),
    )[authored_index]
    ideal = tuple(engine.add(o, engine.mul(radius, engine.add(engine.mul(u, cosine), engine.mul(v, sine))))
                  for o, u, v in zip(center, radial, tangent, strict=True))
    transverse = [j for j in range(3) if not axis[j]]
    product_limit = radius * (1 + F(2) ** -52)
    product_round = _round_budget(product_limit)
    cartesian = sum(product_round + _round_budget(abs(center[j]) + product_limit + product_round)
                    for j in transverse)
    authored_budget = authored_error + 2 * radius * F(2) ** -52 + cartesian
    if _distance_squared(ideal, world) > authored_budget**2:
        _refuse("authored ruling exceeds the certified octant budget")
    if original.kind != "native":
        return
    native_phase = _starts[i] + p * _step
    if original.native_parameter != p or original.angle.lo != native_phase or original.angle.hi != native_phase:
        _refuse("native endpoint is not the corresponding finite source station")
    saved = tuple(F(float(v)) for v in world)
    write_error = engine.sqrt(sum((a - b) ** 2 for a, b in zip(world, saved, strict=True))).hi
    budget = radius * _max_abs(engine.sub(native_phase, phase)) + authored_budget + write_error
    # Recompute the native station at the guard's fixed refinement level.
    sine, cosine = engine.sincos(native_phase)
    native = tuple(engine.add(o, engine.mul(radius, engine.add(engine.mul(u, cosine), engine.mul(v, sine))))
                   for o, u, v in zip(center, radial, tangent, strict=True))
    if _distance_squared(native, saved) > budget**2:
        _refuse("native endpoint exceeds the separation bound")


def joined_event(original, trim, worlds, check):
    """Build a topological cap while retaining the independently bound finite event."""
    from .r4_generated_event import _endpoint, _lifts, _output_curve

    if not enabled() or original.joined_from is not None:
        _refuse("a joined cap needs its original event and active context")
    index = _sector_index(trim, original)
    if original.curve.sweep_angle < 0:
        base = joined_event(original.reversed(), trim, worlds[::-1], check)
        return base.reversed()
    engine = Canonical(L_MAX)
    center = tuple(x + original.height * u for x, u in zip(trim.origin, trim.frame[2], strict=True))
    angles = _lifts(engine, trim.sides, sum(original.source_angles) / 2)
    endpoints = []
    for p, (endpoint, angle, ray, world) in enumerate(zip(original.endpoints, angles, trim.sides, worlds, strict=True)):
        check()
        if endpoint.kind != "native" and (endpoint.ray != ray or endpoint.authored_vertex != world):
            _refuse("authored source endpoint has a different ruling station")
        _prove_bound(engine, trim, center, index, p, endpoint, world)
        parameter = endpoint.native_parameter if endpoint.kind != "native" else None
        endpoints.append(_endpoint(engine, (ray, angle, parameter), trim, original.source,
                                   original.plane_face_id, center, world, original.decision_tolerance))
    curve, error = _output_curve(trim, center, angles, original.source_angles,
                                 original.decision_tolerance - trim.boundary_error)
    if error + trim.boundary_error > original.decision_tolerance:
        _refuse("topological cap curve exceeds its output error allowance")
    return replace(original, endpoints=tuple(endpoints), level=L_MAX, curve=curve, curve_error=error,
                   curve_digest=definition_checksum(curve), joined_from=original)


def _ruling_stations(model, trim, event):
    from .r4_interior_batch import RulingStation

    face = model.faces[event.face_id]
    if len(face.loop) != 4 or tuple(use.forward for use in face.loop) != (True, True, False, False):
        _refuse("source loop does not identify its two authored endpoint rulings")
    normal, offset = event.plane_equation
    axis = trim.frame[2]
    entries = []
    for use in (face.loop[3], face.loop[1]):
        edge = model.edges[use.edge]
        if type(edge.curve) is not Straight or type(model.faces[event.plane_face_id].surface) is not type(event.source.plane):
            _refuse("join operands require a straight edge and an original plane")
        a, b = (exact_vector(model.vertex_position(v)) for v in (edge.start, edge.end))
        direction = _vector_sub(b, a)
        denominator = exact_dot(normal, direction)
        if not denominator or any(exact_cross(axis, direction)):
            _refuse("ruling does not have one exact transverse station")
        parameter = (offset - exact_dot(normal, a)) / denominator
        if not 0 < parameter < 1:
            _refuse("plate station is outside the finite unsplit ruling")
        world = tuple(v + parameter * d for v, d in zip(a, direction, strict=True))
        entries.append(RulingStation(edge.id, parameter, world, a, b))
    return tuple(entries)


def bind_cap_paths(model, domains, traces, points, check):
    """Require a complete band of shared ruling identities before changing paths."""
    from .material_arrangement import ArrangementPath
    from .r3_source_stations import Station, bound_path
    from .r4_generated_event import CapTraceEvent, validate_event

    if any(points.values()):
        _refuse("cap cluster has competing point incidences")
    paths = {id(path): path for group in traces.values() for path in group}
    if not paths:
        return
    groups = defaultdict(dict)
    for path in paths.values():
        event = path.event
        if (type(event) is not CapTraceEvent or event.curve.sweep_angle <= 0
                or set(path.owners) != {event.face_id, event.plane_face_id}):
            _refuse("cap cluster has a competing or unsupported path")
        trim = domains[event.face_id]._r4_trim_certificate()
        validate_event(event, trim, event.curve, event.decision_tolerance, check)
        sector = _sector_index(trim, event)
        key = event.plane_face_id, trim.origin, trim.frame, trim.radius, trim.heights
        if sector in groups[key]:
            _refuse("cap cluster has more than one trace for a sector")
        groups[key][sector] = (path, trim, _ruling_stations(model, trim, event))
    replacements = {}
    for sectors in groups.values():
        if set(sectors) != set(range(8)):
            _refuse("cap cluster does not contain eight incident sectors")
        for i, (path, trim, stations) in sectors.items():
            other, _, next_stations = sectors[(i + 1) % 8]
            if stations[1] != next_stations[0]:
                _refuse("adjacent sectors lack the same authored ruling station")
            owner_ids = {path.event.face_id, other.event.face_id}
            if set(model.faces_using_edge(stations[1].edge_id)) != owner_ids:
                _refuse("authored ruling has another incidence")
            worlds = tuple(station.world for station in stations)
            event = joined_event(path.event, trim, worlds, check)
            joined = ArrangementPath(event.curve, owners=path.owners, event=event)
            replacements[id(path)] = bound_path(joined, event.curve, *map(Station.stored, worlds),
                                                cap_source=event)
    for face, group in traces.items():
        traces[face] = [replacements[id(path)] for path in group]


def split_bindings(model, arrangements, check):
    """Recover the same shared source stations from the model before apply."""
    from .material_arrangement import ArrangementPath, MaterialDomain
    from .r4_generated_event import CapTraceEvent

    originals, approved = defaultdict(list), {}
    for arrangement in arrangements:
        for path in arrangement.paths:
            event = path.event
            if type(event) is not CapTraceEvent or event.joined_from is None:
                continue
            if arrangement.face_id != event.face_id:
                continue
            check()
            original = event.joined_from
            pair = event.face_id, event.plane_face_id
            if pair in approved:
                _refuse("join has a duplicate cylinder occurrence")
            approved[pair] = event
            topology = ArrangementPath(original.curve, owners=pair, event=original)
            for face in pair:
                originals[face].append(topology)
    if not approved:
        return {}, {}
    domains = {face: MaterialDomain.from_model(model, face) for face in originals}
    bind_cap_paths(model, domains, originals, {}, check)
    splits, source_owners = defaultdict(dict), defaultdict(set)
    for (face, plate), event in approved.items():
        replay, = (path.event for path in originals[face] if path.event.plane_face_id == plate)
        if replay != event:
            _refuse("apply no longer proves the planned ruling join")
        trim = domains[face]._r4_trim_certificate()
        for station in _ruling_stations(model, trim, event):
            check()
            if splits[station.edge_id].setdefault(station.parameter, station) != station:
                _refuse("one ruling parameter has competing source station proofs")
            source_owners[station].update((face, plate))
    return splits, source_owners
