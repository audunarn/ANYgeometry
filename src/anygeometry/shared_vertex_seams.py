"""The seam policy ``"shared_vertex"``: a beam's contact that is already the end of a trace needs no seam.

A point contact inside a flat face starts two seams across the whole face, so that the face falls into cells. Where the
contact is the lower end of a stiffener line on the joint of two shell strips, the section arcs of the strips end in the
same source vertex, and the seams only cut slivers. The two are computed on different ways and can differ by rounding,
so they are matched by that vertex (:func:`trace_vertices`) and never by their distance; no coordinate is moved.

:func:`attempt` lays the face out without those seams and keeps the result only if every contact and every corner of the
face still has a vertex within the tolerance (:func:`keeps_every_vertex`). Otherwise the face gets the baseline seams. (An
edge that it shares with a neighbour is divided where either of them needs it, so it can have fewer parts than in a
baseline plan, when the neighbour has fewer seams.)
Opt-in: nothing here is loaded for another policy.
"""
from dataclasses import fields, is_dataclass

import numpy as np

from . import planar_stations as stations
from .arrangement_geometry import curve_junctions, freeze_edge
from .errors import GeometryError
from .exact_predicates import exact_vector
from .member_arrangements import MemberPointContact, _member_parameters
from .r4_trim_membership import TrimMembershipRefusal
from .surfaces import Plane


def trace_vertices(model, domain, traces, points, contacts, tolerance, check):
    """``(name, options)``: the name of this face's seams for a store, and the keywords for ``arrange_material``.

    A contact counts when its station is an end of its own member edge, so that it is that end's vertex, and a trace of the face ends in that
    vertex: the trace has its end station at the end station of an edge of its other face, and that end is the vertex.
    A contact at the same place with a vertex of its own does not count; where both are of the same members, neither does."""
    chosen = ()
    if isinstance(domain.support, Plane) and traces:
        try:                                        # everything that is read from the model, before the first poll
            corners, places = _corners(model, domain.face_id), _places(model, domain.face_id, contacts)
            edges = _edges(model, domain.face_id, traces, set().union(*(ends for _, ends in places)))
        except LookupError:                         # a callback has removed something since the planning began
            raise GeometryError("geometry changed during intersection planning") from None
        found = _ended_at(traces, edges, tolerance, check)
        good = {key for key, ends in places if ends & found} - {key for key, ends in places if not ends & found}
        chosen = tuple(index for index, point in enumerate(points)
                       if (_floats(point.position), tuple(point.member_ids)) in good)
    if not chosen:
        return "shared_vertex", {}
    # The stored corners are no part of the domain, so the name of the step has them too.
    return f"shared_vertex:{chosen}:{corners}", {"trace_vertices": chosen, "corners": corners}


def _corners(model, face_id):
    face = model.faces[face_id]
    return tuple(_floats(model.vertex_position(vertex)) for vertex in dict.fromkeys(
        vertex for loop in (face.loop, *face.holes) for use in loop
        for vertex in (model.edges[use.edge].start, model.edges[use.edge].end)))


def _places(model, face_id, contacts):
    """Of each contact on the face: the key of its point, and the vertices it is stored at."""
    places = []
    for contact in contacts:
        if type(contact) is MemberPointContact and contact.face_id == face_id:
            members = tuple(sorted({member for member, _ in contact.member_parameters}))
            places.append(((_floats(contact.position), members), {
                vertex for item in contact.edge_ids
                for station, vertex in ((0., model.edges[item].start), (1., model.edges[item].end))
                if _member_parameters(model, item, station, members) == contact.member_parameters}))
    return places


def _edges(model, face_id, traces, wanted):
    """Of each other face of the traces: its edges with an end in ``wanted``, each with the ends that are wanted or None."""
    edges = {}
    for owner in dict.fromkeys(owner for trace in traces for owner in trace.owners if owner != face_id):
        face = model.faces[owner]
        edges[owner] = [
            (freeze_edge(model, item), tuple(end if end in wanted else None for end in ends)) for item in dict.fromkeys(
                use.edge for loop in (face.loop, *face.holes) for use in loop)
            for ends in ((model.edges[item].start, model.edges[item].end),) if not wanted.isdisjoint(ends)]
    return edges


def _ended_at(traces, edges, tolerance, check):
    """The wanted vertices in which a trace ends by its other face's own edges."""
    found = set()
    for trace in traces:
        for owner in trace.owners:
            for curve, ends in edges.get(owner, ()):
                check()
                try:
                    hits = curve_junctions(trace.curve, curve, tolerance=tolerance)
                except GeometryError:
                    continue                        # not decided: the contact keeps its seams
                found.update(ends[int(there)] for here, there in hits if here in (0, 1) and there in (0, 1))
    return found - {None}


def attempt(arrange, domain, points, chosen, corners, tolerance, cancellation_check):
    """The arrangement without the seams of the points ``chosen``, or None where it is refused or loses a vertex.

    ``corners``: the stored corners of the face; a curve can end beside them."""
    from .runtime_diagnostics import _increment
    raised = []

    def poll():
        # The caller's own error or answer always passes, also where a step of the layout takes it for its own refusal.
        try:
            answer = bool(cancellation_check())
        except BaseException as error:
            raised.append(error)
            raise
        if answer:
            raised.append(GeometryError("intersection arrangement cancelled"))
        return answer
    record = {}
    try:
        arrangement = arrange(record=record, trace_vertices=chosen,
                              cancellation_check=None if cancellation_check is None else poll)
    except GeometryError as error:
        if raised and error is not raised[0]:
            raise raised[0] from None
        if raised or isinstance(error, TrimMembershipRefusal) or str(error).endswith("cancelled"):
            raise
        if cancellation_check is not None and cancellation_check():
            raise GeometryError("intersection arrangement cancelled") from None
        _increment("shared_vertex_refused")
        return None
    if not keeps_every_vertex(domain, arrangement, [*(_floats(point.position) for point in points), *corners],
                              record.get("ends"), tolerance, cancellation_check):
        _increment("shared_vertex_vertex_lost")
        return None
    _increment("shared_vertex_accepted")
    return arrangement


def keeps_every_vertex(domain, arrangement, wanted, ends, tolerance, cancellation_check):
    """Whether every place ``wanted`` and every corner of the face has a vertex of the cells within ``tolerance``.

    A vertex counts with its resolved position and with the evaluated end of every cell edge that meets there, because
    the application reads the evaluated ends: all of them must be within the tolerance (exact distances). The limit is a
    hundredth and some roundings of the largest number of its curves (a coordinate or a radius) below it: an edge shared with another face and a cell of two
    edges are divided once more afterwards, which moves the evaluated ends by rounding."""
    if ends is None or len(ends[0]) != len(arrangement.paths) or any(
            first is not second for first, second in zip(ends[0], arrangement.paths)):
        return False                                # the layout was changed after its vertices were resolved
    places, largest = {}, 0.
    for index in sorted({index for cell in arrangement.cells for loop in (cell.outer, *cell.holes) for index, _ in loop}):
        path = arrangement.paths[index]
        largest = max(largest, _largest(path.curve))
        for vertex, station, (start, end) in zip(ends[1][index], (0., 1.), ((0., .5), (.5, 1.))):
            group = places.setdefault(vertex, {_floats(ends[2][vertex])})
            # Also as the end of a half: an edge of a cell of two edges is cut at its middle afterwards.
            group.update(_floats(curve.evaluate(station)) for curve in (path.curve, path.curve.subcurve(start, end)))
    size, reach = 2 * tolerance, .99 * tolerance - 16 * float(np.spacing(largest))
    if not reach > 0.:
        return False
    limit = exact_vector((reach,))[0] ** 2

    def cell(place):
        return tuple(float(np.floor(value / size)) for value in place)
    grid = {}
    for vertex, group in places.items():
        grid.setdefault(cell(ends[2][vertex]), []).append([exact_vector(place) for place in group])
    targets = dict.fromkeys([*wanted] + [
        _floats(path.curve.evaluate(station)) for loop in domain.boundaries for path in loop for station in (0., 1.)])
    for target in targets:
        if cancellation_check is not None and cancellation_check():
            raise GeometryError("intersection arrangement cancelled")
        x, y, z = cell(target)
        exact = exact_vector(target)
        if not any(all(stations.distance2(exact, place) <= limit for place in group)
                   for key in {(x + i, y + j, z + k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)}
                   for group in grid.get(key, ())):
            return False
    return True


def _largest(value):
    """The largest absolute number in a curve: its points, its centre, its axes."""
    if is_dataclass(value):
        value = [getattr(value, field.name) for field in fields(value)]
    if isinstance(value, np.ndarray):
        return float(np.max(np.abs(value), initial=0.)) if value.dtype.kind in "iuf" else 0.
    if isinstance(value, (tuple, list)):
        return max(map(_largest, value), default=0.)
    return abs(float(value)) if isinstance(value, (int, float)) else 0.


def _floats(place):
    return tuple(float(value) for value in place)
