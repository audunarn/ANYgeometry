"""The seam policy ``"shared_vertex"``: a beam's contact that is already the end of a trace needs no seam.

A point contact inside a flat face starts two seams across the whole face, so that the face falls into cells. Where the
contact is the lower end of a stiffener line on the joint of two shell strips, the section arcs of the strips end in the
same source vertex, and the seams only cut slivers. The two are computed on different ways and can differ by rounding,
so they are matched by that vertex (:func:`trace_vertices`) and never by their distance; no coordinate is moved.

:func:`attempt` lays the face out without those seams and keeps the result only if every contact and every corner of the
face still has a vertex within the tolerance (:func:`keeps_every_vertex`). Otherwise the face gets the baseline seams.
Opt-in: nothing here is loaded for another policy.
"""
import numpy as np

from . import planar_stations as stations
from .arrangement_geometry import curve_junctions, freeze_edge
from .errors import GeometryError
from .exact_predicates import exact_vector
from .member_arrangements import MemberPointContact
from .r4_trim_membership import TrimMembershipRefusal
from .surfaces import Plane


def trace_vertices(model, domain, traces, points, contacts, tolerance, check):
    """``(name, options)``: the name of this face's seams for a store, and the keywords for ``arrange_material``.

    A contact counts when it is stored at an end vertex of its own member edge and a trace of the face ends in that
    vertex: the trace has its end station at the end station of an edge of its other face, and that end is the vertex."""
    chosen = ()
    if isinstance(domain.support, Plane) and traces:
        wanted = {}
        for contact in contacts:
            if type(contact) is MemberPointContact and contact.face_id == domain.face_id:
                for edge_id in contact.edge_ids:
                    edge = model.edges[edge_id]
                    for vertex in (edge.start, edge.end):
                        if tuple(map(float, model.vertex_position(vertex))) == tuple(contact.position):
                            wanted[vertex] = tuple(contact.position)
        found = {wanted[vertex] for vertex in _ended_at(model, domain.face_id, traces, wanted, tolerance, check)}
        chosen = tuple(index for index, point in enumerate(points) if tuple(point.position) in found)
    return "shared_vertex:" + ",".join(map(str, chosen)), {"trace_vertices": chosen} if chosen else {}


def _ended_at(model, face_id, traces, wanted, tolerance, check):
    """The vertices of ``wanted`` in which a trace ends by its other face's own edges."""
    edges = {}                                      # of a face: its edges with an end that is wanted
    found = set()
    for trace in traces:
        for owner in trace.owners:
            if owner == face_id or owner not in model.faces:
                continue
            if owner not in edges:
                face = model.faces[owner]
                edges[owner] = [
                    (freeze_edge(model, item), ends) for item in dict.fromkeys(
                        use.edge for loop in (face.loop, *face.holes) for use in loop)
                    for ends in ((model.edges[item].start, model.edges[item].end),) if not wanted.keys().isdisjoint(ends)]
            for curve, ends in edges[owner]:
                check()
                try:
                    hits = curve_junctions(trace.curve, curve, tolerance=tolerance)
                except GeometryError:
                    continue                        # not decided: the contact keeps its seams
                found.update(ends[int(there)] for here, there in hits
                             if here in (0, 1) and there in (0, 1) and ends[int(there)] in wanted)
    return found


def attempt(arrange, domain, points, chosen, tolerance, cancellation_check):
    """The arrangement without the seams of the points ``chosen``, or None where it is refused or loses a vertex."""
    from .runtime_diagnostics import _increment
    raised = []

    def poll():
        try:
            return cancellation_check()
        except BaseException:
            raised.append(True)                     # the caller's own: it always passes
            raise
    record = {}
    try:
        arrangement = arrange(record=record, trace_vertices=chosen,
                              cancellation_check=None if cancellation_check is None else poll)
    except GeometryError as error:
        if raised or isinstance(error, TrimMembershipRefusal) or str(error).endswith("cancelled"):
            raise
        if cancellation_check is not None and cancellation_check():
            raise GeometryError("intersection arrangement cancelled") from None
        _increment("shared_vertex_refused")
        return None
    if not keeps_every_vertex(domain, arrangement, points, record.get("ends"), tolerance, cancellation_check):
        _increment("shared_vertex_vertex_lost")
        return None
    _increment("shared_vertex_accepted")
    return arrangement


def keeps_every_vertex(domain, arrangement, points, ends, tolerance, cancellation_check):
    """Whether every point and every corner of the face has a vertex of the cells within ``tolerance``.

    A vertex counts with its resolved position and with the evaluated end of every cell edge that meets there, because
    the application reads the evaluated ends: all of them must be within the tolerance (exact distances)."""
    if ends is None or len(ends[0]) != len(arrangement.paths) or any(
            first is not second for first, second in zip(ends[0], arrangement.paths)):
        return False                                # the layout was changed after its vertices were resolved
    places = {}
    for index in sorted({index for cell in arrangement.cells for loop in (cell.outer, *cell.holes) for index, _ in loop}):
        curve = arrangement.paths[index].curve
        for vertex, station in zip(ends[1][index], (0., 1.)):
            places.setdefault(vertex, {_floats(ends[2][vertex])}).add(_floats(curve.evaluate(station)))
    size, limit = 2 * tolerance, exact_vector((tolerance,))[0] ** 2

    def cell(place):
        return tuple(float(np.floor(value / size)) for value in place)
    grid = {}
    for vertex, group in places.items():
        grid.setdefault(cell(ends[2][vertex]), []).append([exact_vector(place) for place in group])
    targets = dict.fromkeys([_floats(point.position) for point in points] + [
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


def _floats(place):
    return tuple(float(value) for value in place)
