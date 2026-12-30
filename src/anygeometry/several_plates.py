"""Several flat plates that do not cross, cut against one NURBS face in one call.

One plate has its own route (``bounded_cut_graph.stage_bounded``), which is not changed by this module. Here all events of
all plates are found first; then every face is built once.

1. **Events.** Where a section curve meets an edge of the NURBS face (``section_segment_events``) or of its plate
   (``plate_roots``): isolated simple crossings, each with an interval on both curves. Curves of different plates have no
   event with each other, which is certified, and the plates themselves are apart by more than the length tolerance.
2. **Neighbourhoods.** One event is stored as one vertex, so the stored edges end near the exact crossing, not at it. The
   neighbourhood of an event is its certified enclosure, grown by the length tolerance on every side. The neighbourhoods
   are disjoint; no other curve, edge, plate or vertex comes into one; each of the two curves passes through it once; the
   stored vertex and the stored end of both curves lie in it, on that passage. So with every neighbourhood shrunk to a
   point, the stored and the exact picture have the same edges, vertices and order. Anything not certified is refused.
3. **Pieces.** Each curve is split at its events, and the pieces of each face are read off by ``cut_walk``. The two edges at
   a joint can run past their crossing and form a small loop there. The certified area of a walk must be larger than all
   these loops together, or its direction is not known. A hole goes to its piece by the containment tests that the face
   checks use as well (``nurbs_section_faces.contains_chart_curves``, ``plane_section_plate._witness_inside``): they close the
   boundary at each joint and count these closing pieces. The stored and the exact boundary are the same outside the
   boxes of the joints, and in a box each can be moved to the other, so the side of a point outside all boxes is the same
   for both, also when a ray passes through a box. That the point is outside is asked first.

As for one plate, the whole section curve of a plate that is cut divides the NURBS face: a cut is continued along it to the
edge of the face, or, where the curve is closed, round to the other end of the cut. What lies outside the plate is an
auxiliary edge. Refused by name: plates that touch or cross, cuts that meet on the NURBS face, plates that reach past
its edge or hold a closed section, plates in one plane, more than one NURBS face, and a NURBS face with other trims than
its authored straight chart segments.
"""
from dataclasses import dataclass, field, replace
from fractions import Fraction as Q
from itertools import combinations, product

from .cut_walk import pieces
from .entities import EntityRef, OrientedEdge
from .errors import GeometryError


class SeveralPlatesRefused(GeometryError):
    """These plates are not cut against the NURBS face in one call."""


@dataclass
class _Plate:
    """One plate and its complete section with the NURBS face."""
    face: int
    normal: tuple
    offset: Q
    frame: object
    loops: tuple
    slack: Q                                            # how far the stored boundary can be from ``loops``
    section: object
    curves: list
    ledgers: dict = field(default_factory=dict)
    roots: dict = field(default_factory=dict)           # path: its crossings with the plate's edges
    blocks: list = field(default_factory=list)          # stretches of the curves in the NURBS face's material


@dataclass
class _Event:
    """One crossing: its enclosure in space, on which curve and on which edge, and what is stored for it."""
    plate: _Plate
    path: int
    edge: int
    on: tuple                                           # its interval on the section curve
    along: tuple                                        # its interval on the edge
    lower: tuple
    upper: tuple
    parameter: float                                    # where the stored section edges end
    trim: object = None                                 # the NURBS face's edge curve; None: an edge of the plate
    carrier: object = None                              # exact parameter of the vertex on the plate's edge
    position: tuple = None
    chart: tuple = None                                 # chart rectangle of the crossing on the NURBS face
    vertex: int = None
    stored: tuple = None                                # stored end of the split edge: chart point or world point


@dataclass(frozen=True)
class _Block:
    path: int
    lo: Q
    hi: Q
    start: tuple
    end: tuple


# ---------------------------------------------------------------------------------------------- the plates


def _each(rows, check):
    """The rows, with a question before each. For every loop whose steps look at a curve or change the model."""
    for row in rows:
        check()
        yield row


def _slack(model, face, frame, loops, check):
    """How far the stored edges and vertices of a plate can be from the polygon ``loops``, which joins the start points
    of the edges in the plate's plane. An edge kept from an earlier cut can end beside the start of the next one."""
    from .line_ranges import LineRange
    found = Q(0)
    for loop, corners in zip((face.loop, *face.holes), loops):
        placed = [tuple(frame.world(*uv)) for uv in corners]
        for use, first, last in zip(loop, placed, placed[1:]+placed[:1]):
            check()
            edge = model.edges[use.edge]
            ends = [_exact(model.vertex_position(vertex)) for vertex in (edge.start, edge.end)]
            near = list(zip(ends, (first, last) if use.forward else (last, first)))
            if type(edge.curve) is LineRange:
                near += [(tuple(edge.curve.exact_point(t)), corner) for t, (_end, corner) in enumerate(near)]
            found = max(found, *(sum(abs(x-y) for x, y in zip(point, corner)) for point, corner in near))
    return found


def _edges_join(model, face, frame, check):
    """Whether every stored edge ends exactly where the next one starts, so that ``loops`` is the stored boundary."""
    from .plane_section_plate import _line_endpoints
    for loop in (face.loop, *face.holes):
        ends = [_line_endpoints(model, use, frame) for use in _each(loop, check)]
        if any(ends[i-1][1] != ends[i][0] for i in range(len(ends))):
            return False
    return True


def _require_clear_of_section(plate, check):
    """A plate whose edges do not join exactly has two boundaries, the stored one and ``loops``: crossings are found on one
    and sides on the other. It can be left as it is, when its box is clear of its whole section, but it is not cut."""
    points = [point for edge in _world_edges(plate) for point in edge]
    lower = tuple(min(point[k] for point in points)-plate.slack for k in range(3))
    upper = tuple(max(point[k] for point in points)+plate.slack for k in range(3))
    if not all(_curve_clear_of_box(curve, lower, upper, check) for curve in plate.curves):
        raise SeveralPlatesRefused('a plate whose edges from an earlier cut do not join exactly is not cut together with other '
                                   'plates')


def _plate_record(model, face_id, support, qualification, check):
    from .bounded_cut_graph import plane_equation, plate_roots
    from .plane_nurbs import plane_nurbs_section
    from .plane_section_plate import plate_loops
    from .support_curves import PlaneNurbsCurve
    face = model.faces[face_id]
    section = plane_nurbs_section(face.surface, support)
    if section.coincident or len(section.paths) > qualification.max_components:
        raise GeometryError('bounded section component budget or coincident support refused')
    frame, loops = plate_loops(model, face)
    curves = [PlaneNurbsCurve.from_plane(face.surface, support, i)
              for i in _each(range(len(section.paths)), check)]
    plate = _Plate(face_id, *plane_equation(face.surface), frame, loops, _slack(model, face, frame, loops, check),
                   section, curves)
    if not _edges_join(model, face, frame, check):
        _require_clear_of_section(plate, check)
    for i, curve in enumerate(_each(curves, check)):
        ledger = plate_roots(model, face_id, face.surface, frame, curve, i, check, issue_ledger=True)
        plate.ledgers[i] = ledger
        plate.roots[i] = [root for root in ledger.rows if root.on_segment]
    return plate


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b))


def _minus(a, b):
    return tuple(x-y for x, y in zip(a, b))


def _point_segment2(point, a, b):
    e, w = _minus(b, a), _minus(point, a)
    t = min(Q(1), max(Q(0), _dot(w, e)/_dot(e, e)))
    gap = tuple(x-t*y for x, y in zip(w, e))
    return _dot(gap, gap)


def _segments2(a, b, c, d):
    """Exact squared distance of two segments in space."""
    found = [_point_segment2(a, c, d), _point_segment2(b, c, d), _point_segment2(c, a, b), _point_segment2(d, a, b)]
    e, f, w = _minus(b, a), _minus(d, c), _minus(a, c)
    ee, ef, ff, ew, fw = _dot(e, e), _dot(e, f), _dot(f, f), _dot(e, w), _dot(f, w)
    determinant = ee*ff-ef*ef
    if determinant:
        s, t = (ef*fw-ff*ew)/determinant, (ee*fw-ef*ew)/determinant
        if 0 <= s <= 1 and 0 <= t <= 1:
            gap = tuple(x+s*y-t*z for x, y, z in zip(w, e, f))
            found.append(_dot(gap, gap))
    return min(found)


def _world_edges(plate):
    loops = [[tuple(plate.frame.world(*uv)) for uv in loop] for loop in plate.loops]
    return [(a, b) for loop in loops for a, b in zip(loop, loop[1:]+loop[:1])]


def require_plates_apart(first, second, tolerance, check):
    """Refuse two plates that touch, cross or come within the tolerance of each other. Exact, on the plates' material:
    the distance of the polygons must be larger than the tolerance and what the stored boundaries can be beside them.
    ``check()`` is asked before each comparison of an edge with the other plate or with one of its edges."""
    from .plane_section_plate import in_polygon
    refusal = 'plates that touch or cross each other are not yet cut against a NURBS face in one call'
    n, m = first.normal, second.normal
    parallel = all(n[i]*m[j] == n[j]*m[i] for i, j in ((0, 1), (0, 2), (1, 2)))
    if parallel and _dot(n, second.frame.origin) == first.offset:
        raise SeveralPlatesRefused('two plates in one plane are not cut against a NURBS face in one call')
    limit = (Q(tolerance)+first.slack+second.slack)**2
    edges = _world_edges(first), _world_edges(second)
    low, high = zip(*((tuple(min(a[k] for a, _b in side) for k in range(3)),
                       tuple(max(a[k] for a, _b in side) for k in range(3))) for side in edges))
    if sum(max(low[0][k]-high[1][k], low[1][k]-high[0][k], Q(0))**2 for k in range(3)) > limit:
        return
    for one, other in product(*edges):
        check()
        if _segments2(*one, *other) <= limit:
            raise SeveralPlatesRefused(refusal)
    # the boundaries are apart, so an edge can only pass through the middle of the other plate or lie over it
    for own, other in ((edges[0], second), (edges[1], first)):
        size = _dot(other.normal, other.normal)

        def inside(point):
            return in_polygon(other.frame.uv(point), other.loops, check)
        for a, b in own:
            check()
            at, to = _dot(other.normal, a)-other.offset, _dot(other.normal, b)-other.offset
            if at*to <= 0 and at != to and inside(tuple(x+at/(at-to)*(y-x) for x, y in zip(a, b))) or (
                    at*at <= limit*size and inside(a)):
                raise SeveralPlatesRefused(refusal)


def _plate_clear(plate, lower, upper, check):
    """Whether the box is certified clear of the plate's material."""
    from .plane_section_plate import _box, _line_box_clear, in_polygon
    lower, upper = tuple(x-plate.slack for x in lower), tuple(x+plate.slack for x in upper)
    heights = [_dot(plate.normal, corner)-plate.offset for corner in product(*zip(lower, upper))]
    if min(heights) > 0 or max(heights) < 0:
        return True
    box = _box(plate.frame, (lower, upper))
    return (not any(check() or not _line_box_clear(a, b, box)
                    for loop in plate.loops for a, b in zip(loop, loop[1:]+loop[:1]))
            and not in_polygon(tuple((lo+hi)/2 for lo, hi in box), plate.loops, check))


# ---------------------------------------------------------------------------------------------- the events


def _trims(model, face, check):
    """``{edge: curve}`` of the NURBS face: its authored straight chart segments only."""
    from .nurbs import CurveOnSurface, _IDENTITY
    result = {}
    for loop in (face.loop, *face.holes):
        for use in _each(loop, check):
            curve = model.edges[use.edge].curve
            if (type(curve) is not CurveOnSurface or curve.support != face.surface or curve.transform != _IDENTITY
                    or curve.pcurve.degree != 1 or len(curve.pcurve.controls) != 2 or use.edge in result):
                raise SeveralPlatesRefused('several plates are cut against a NURBS face in one call only when its edges are '
                                           'its own straight chart segments')
            result[use.edge] = curve
    return result


def _exact(values):
    return tuple(Q(float(value)) for value in values)


def _span(lo, hi):
    from .nurbs import _float_down, _float_up
    return max(0., _float_down(lo)), min(1., _float_up(hi))


def _trim_events(plate, trims, check):
    from ._canonical_plate_joint import _certified_world_bounds
    from .section_events import section_segment_events
    for path, curve in enumerate(plate.curves):
        for edge, trim in trims.items():
            check()
            for number, event in enumerate(section_segment_events(
                    curve, trim, cancellation_check=lambda: check() and False)):
                check()
                if plate.section.paths[path].closed and event.section_interval[0] in (0, 1):
                    raise SeveralPlatesRefused('a closed section starts exactly on an edge of the NURBS face')
                lower, upper = map(_exact, _certified_world_bounds(trim, *_span(*event.segment_interval)))
                yield ('event', plate.face, path, edge, number), _Event(
                    plate, path, edge, event.section_interval, event.segment_interval, lower, upper,
                    float(sum(event.section_interval)/2), trim=trim, chart=event.chart_enclosure)


def _plate_events(model, plate, tolerance, check):
    from .bounded_cut_graph import _station
    for path, roots in plate.roots.items():
        for root in roots:
            check()
            position, along = _station(model, model.edges[root.plate_edge], plate.frame, plate.normal, plate.offset,
                                       root.lower, root.upper, tolerance)
            yield ('plate', plate.face, path, root.plate_edge, root.index), _Event(
                plate, path, root.plate_edge, root.isolator, root.segment_interval, root.lower, root.upper,
                float(sum(root.isolator)/2), carrier=along, position=position)


def _grouped(rows, key):
    """``{key(row): [row, ...]}``, in the order of the rows."""
    result = {}
    for row in rows:
        result.setdefault(key(row), []).append(row)
    return result


def _stations(plate, path, events):
    """``[(parameter, key, interval)]`` along one section curve: its ``events`` (key, event) and arc joints, certified
    apart."""
    count = len(plate.section.paths[path].arcs)
    closed = plate.section.paths[path].closed
    rows = [(Q(0), ('arc', plate.face, path, 0), (Q(0), Q(0))),
            (Q(1), ('arc', plate.face, path, 0 if closed else count), (Q(1), Q(1)))]
    rows += [(Q(t), ('arc', plate.face, path, k+1), (Q(t), Q(t))) for k, t in enumerate(plate.curves[path].breakpoints())]
    rows += [(Q(event.parameter), key, event.on) for key, event in events]
    rows.sort(key=lambda row: (row[2], row[1][0] == 'arc'))
    result = []
    for row in rows:
        if result and row[2] == result[-1][2] and row[2][0] == row[2][1] and row[1][0] == 'arc' != result[-1][1][0]:
            continue                                    # the event is exactly at the end of an arc
        if result and result[-1][2][1] >= row[2][0]:
            raise GeometryError('section event cannot be separated from another station')
        if not row[2][0] <= row[0] <= row[2][1]:
            raise GeometryError('a station of a section curve is not representable in its interval')
        result.append(row)
    return result


def _material_blocks(model, face, plate, events, check):
    """The stretches between stations that lie in the NURBS face; a crossing of its edge, and nothing else, ends them."""
    from .nurbs_plane_arrangement import _inside
    from .nurbs_section_faces import _Chart, _corners
    chart, loops = _Chart(face.surface), (face.loop, *face.holes)
    on_path = _grouped(events.items(), lambda row: row[1].path)
    for path, curve in enumerate(_each(plate.curves, check)):
        rows, before = _stations(plate, path, on_path.get(path, ())), None
        found = []
        for (_lo, start, first), (_hi, end, last) in zip(rows, rows[1:]):
            check()
            witness = float((first[1]+last[0])/2)
            if not first[1] < Q(witness) < last[0]:
                raise GeometryError('section interval has no representable certified gap witness')
            point = tuple(map(Q, curve.chart(witness)))
            rect = chart.rect(*curve.chart_enclosure(witness))
            radius = max(sum(abs(p[i]-point[i]) for i in (0, 1)) for p in _corners(rect))
            material = _inside(model, loops, point, radius, check)
            if material is None:
                raise GeometryError('section material interval is not certified')
            if before is not None and (before != material) != (start[0] == 'event'):
                raise GeometryError('a section curve changes between inside and outside other than at an edge')
            before = material
            found.append((material, _Block(path, _lo, _hi, start, end)))
        if plate.section.paths[path].closed and found[0][0] != found[-1][0]:
            raise GeometryError('a section curve changes between inside and outside other than at an edge')
        plate.blocks.extend(block for material, block in found if material)


def _in_plate(plate, blocks, events, check):
    """The blocks inside the plate. Every cut must run from edge to edge of the plate."""
    from .bounded_cut_graph import _gap_inside
    inside, ends = [], {}
    for block in blocks:
        check()
        lo = events[block.start].on[1] if block.start in events else block.lo
        hi = events[block.end].on[0] if block.end in events else block.hi
        # the interval of a crossing with the NURBS face's edge holds no crossing with the plate's edges
        found = bool(_gap_inside(plate.ledgers[block.path], plate.curves[block.path], plate.frame, plate.loops, lo, hi,
                                 check, each=check))
        if found:
            inside.append(block)
        for key in (block.start, block.end):
            ends.setdefault(key, []).append(found)
    for key, sides in ends.items():
        if key[0] == 'plate' and (len(sides) != 2 or sides[0] == sides[1]):
            raise GeometryError('a plate-boundary station does not change the inside/outside status')
        if key[0] != 'plate' and any(sides) and sides != [True, True]:
            raise SeveralPlatesRefused('a plate that reaches past an edge of the NURBS face is not yet cut together with '
                                       'other plates')
    crossed = {key[2] for key in ends if key[0] == 'plate'}
    if any(block.path not in crossed for block in inside):
        raise SeveralPlatesRefused('a plate with a closed section inside it is not yet cut together with other plates')
    return inside


# ---------------------------------------------------------------------------------------------- the neighbourhoods


def _curve_clear_of_box(curve, lower, upper, check):
    from ._canonical_plate_joint import _edge_piece_clear, _fine_world_bounds
    from .branch_predicates import attempt
    from .support_curves import PlaneNurbsCurve
    return (_edge_piece_clear(curve, lower, upper, Q(0), Q(1), check)
            or type(curve) is PlaneNurbsCurve
            and attempt(lambda: _edge_piece_clear(curve, lower, upper, Q(0), Q(1), check, _fine_world_bounds)))


def _run_by_monotony(curve, stored, lower, upper, bounds, known, check):
    """The same as ``_run_in_box`` at a fraction of the work, where one world coordinate is monotone along the whole curve:
    once it is certified to have left the box on one side, it stays out. ``None``: use the general way."""
    ends = [tuple(map(_exact, bounds(curve, t, t))) for t in (0., 1.)]
    axis = max(range(3), key=lambda k: abs(ends[1][0][k]-ends[0][0][k]))
    key = id(curve), axis
    if key not in known:
        known[key] = _monotone(curve, (Q(0), Q(1)), axis)
    if not known[key]:
        return None
    rising, run = ends[1][0][axis] > ends[0][0][axis], []
    for end in (0, 1):
        for exponent in _each(range(44, -4, -4), check):
            t = stored+(end-stored)*Q(1, 2**exponent) if exponent >= 0 else Q(end)
            t = Q(float(t))
            low, high = (_exact(side)[axis] for side in bounds(curve, float(t), float(t)))
            if t != stored and (high < lower[axis] if rising == (end == 0) else low > upper[axis]):
                break
        else:
            t = Q(end)                                  # the curve ends in the box
        run.append(t)
    return tuple(run)


def _run_in_box(curve, lower, upper, bounds, check):
    """The one parameter interval outside which the curve is certified clear of the box, or ``None``."""
    from .plane_nurbs import charge_split, depth_limit
    small = max(hi-lo for lo, hi in zip(lower, upper))/4
    kept, pending = [], [(Q(0), Q(1), 0)]
    while pending:
        check()
        lo, hi, depth = pending.pop()
        low, high = map(_exact, bounds(curve, *_span(lo, hi)))
        if any(h < a or l > b for l, h, a, b in zip(low, high, lower, upper)):
            continue
        if depth >= depth_limit(48) or all(h-l <= small for l, h in zip(low, high)):
            if kept and kept[-1][1] == lo:              # the left half is always taken first
                kept[-1] = kept[-1][0], hi
            else:
                kept.append((lo, hi))
            if len(kept) > 1:
                return None
            continue
        charge_split()
        middle = (lo+hi)/2
        pending += (middle, hi, depth+1), (lo, middle, depth+1)
    return kept[0] if kept else None


def _monotone(curve, run, axis):
    """Whether one world coordinate is certified strictly monotone along the curve over the interval."""
    from .branch_predicates import projection_monotone
    from .nurbs_metric import _trace_derivative_intervals, add, scale
    from .support_curves import PlaneNurbsCurve
    if type(curve) is PlaneNurbsCurve:
        unit = tuple(Q(k == axis) for k in range(3))
        return projection_monotone(replace(curve, domain=_span(*run)), unit) is not None
    ends = [curve.pcurve.exact_point(t) for t in (0, 1)]
    at = [curve.pcurve.exact_point(t) for t in _span(*run)]
    slopes = _trace_derivative_intervals(curve.support, tuple(sorted(pair) for pair in zip(*at)))
    low, high = add(*(scale(slope[axis], b-a) for slope, a, b in zip(slopes, *ends)))
    return low > 0 or high < 0


def _in_plane(low, high, normal, offset):
    """The box made smaller around its points in the plane: each coordinate follows from the other two."""
    result = [], []
    for axis, n in enumerate(normal):
        if not n:
            result[0].append(low[axis])
            result[1].append(high[axis])
            continue
        ends = [sorted((-m*low[k]/n, -m*high[k]/n)) for k, m in enumerate(normal) if k != axis]
        result[0].append(max(low[axis], offset/n+sum(least for least, _most in ends)))
        result[1].append(min(high[axis], offset/n+sum(most for _least, most in ends)))
    return result


def _passes_once(curve, event_interval, stored, lower, upper, check, known, plane=None):
    """Whether the curve is in the box over one interval only, which holds the event and the stored end.

    Outside one interval the curve is clear of the box. On that interval each world coordinate is monotone, or never
    leaves the box: the parameters in the box are then an intersection of intervals. ``plane``: the normal and the offset
    of the plane that a section curve lies in; across it the curve does not move, which boxes alone do not show.
    ``known``: a dictionary for this call, which keeps the monotone coordinates of whole curves.
    """
    from ._canonical_plate_joint import _certified_world_bounds, _fine_world_bounds
    from .branch_predicates import attempt

    def certified(bounds):
        run = (_run_by_monotony(curve, stored, lower, upper, bounds, known, check)
               or _run_in_box(curve, lower, upper, bounds, check))
        if run is None or not (run[0] <= min(event_interval[0], stored) and max(event_interval[1], stored) <= run[1]):
            return False
        low, high = map(_exact, bounds(curve, *_span(*run)))
        if plane is not None:
            low, high = _in_plane(low, high, *plane)
        return all(lo < l and h < hi or _monotone(curve, run, axis)
                   for axis, (l, h, lo, hi) in enumerate(zip(low, high, lower, upper)))

    def end_inside(bounds):
        low, high = map(_exact, bounds(curve, *_span(stored, stored)))
        return all(lo <= l and h <= hi for l, h, lo, hi in zip(low, high, lower, upper))
    return ((end_inside(_certified_world_bounds) or attempt(lambda: end_inside(_fine_world_bounds)))
            and (certified(_certified_world_bounds) or attempt(lambda: certified(_fine_world_bounds))))


def _grown(event, tolerance):
    return tuple(x-tolerance for x in event.lower), tuple(x+tolerance for x in event.upper)


def _boxes_meet(first, second):
    return all(max(a, c) <= min(b, d) for a, b, c, d in zip(*first, *second))


def _certify_neighbourhoods(model, parent, trims, cut, plates, events, tolerance, check):
    """Point 2 of the module text for the events of the plates that are cut (``cut``), against all ``plates``."""
    from .bounded_cut_graph import clearance_gate
    from ._canonical_plate_joint import _certified_world_bounds
    tol = Q(float(tolerance))
    boxes, known = {key: _grown(event, tol) for key, event in events.items()}, {}
    for (first, box), (second, other) in combinations(boxes.items(), 2):
        check()
        if _boxes_meet(box, other):
            raise SeveralPlatesRefused('two crossings are not certified farther apart than the length tolerance')
    for plate in cut:
        # against the plate's own edges and curves and the edges of the NURBS face, as for one plate
        clearance_gate(model, plate.face, plate.frame, plate.curves, plate.roots, tolerance, check,
                       closed=[path.closed for path in plate.section.paths], parent=parent, each=check)
    for key, event in events.items():
        check()
        lower, upper = boxes[key]
        others = [plate for plate in plates if plate is not event.plate or event.trim is not None]
        if not all(_plate_clear(plate, lower, upper, check) for plate in others):
            raise SeveralPlatesRefused('a plate is not certified clear of a crossing of another edge or plate')
        for plate in cut:
            for path, curve in enumerate(plate.curves):
                check()
                own = plate is event.plate
                if own and (path == event.path or event.trim is None):
                    continue
                if not _curve_clear_of_box(curve, lower, upper, check):
                    raise SeveralPlatesRefused('a crossing is not certified clear of another section curve')
            for path, curve in enumerate(plate.curves):
                for t in curve.breakpoints():
                    check()
                    low, high = map(_exact, _certified_world_bounds(curve, t, t))
                    if _boxes_meet((lower, upper), (low, high)):
                        raise SeveralPlatesRefused('a crossing is not certified clear of a joint of a section curve')
        if event.trim is None:
            if not all(lo <= x <= hi for x, lo, hi in zip(_exact(event.position), lower, upper)):
                raise GeometryError('the stored vertex is not in the neighbourhood of its crossing')
            continue
        if not all(_curve_clear_of_box(trim, lower, upper, check) for edge, trim in trims.items() if edge != event.edge):
            raise SeveralPlatesRefused('a crossing is not certified clear of another edge of the NURBS face')
        if not _passes_once(event.plate.curves[event.path], event.on, Q(event.parameter), lower, upper, check, known,
                            (event.plate.normal, event.plate.offset)):
            raise SeveralPlatesRefused('a section curve is not certified to pass once through its crossing with an edge of '
                                       'the NURBS face')


def _certify_cuts_apart(cut, check):
    """The curves of different plates do not meet in the material of the NURBS face."""
    from .nurbs_section_faces import _Chart, _piece_rect, _rect_gap2
    from .plane_nurbs import PlaneNurbsNotCertified
    from .section_events import section_section_events
    runs = []
    for plate in cut:
        chart = _Chart(plate.curves[0].surface)
        for path, blocks in sorted(_grouped(plate.blocks, lambda block: block.path).items()):
            curve, spans = plate.curves[path], []
            for block in blocks:
                if spans and spans[-1][1] == block.lo:
                    spans[-1] = spans[-1][0], block.hi
                else:
                    spans.append((block.lo, block.hi))
            for lo, hi in spans:
                check()
                piece = curve.subcurve(float(lo), float(hi))
                runs.append((plate, piece, _piece_rect(piece, chart, 0., 1.)))
    for (first, one, rect), (second, other, box) in combinations(runs, 2):
        check()
        if first is second:
            continue                                    # the paths of one regular section do not meet
        if _rect_gap2(rect, box) > 0:
            continue
        try:
            apart = not section_section_events(one, other, cancellation_check=lambda: check() and False)
        except PlaneNurbsNotCertified as error:
            raise SeveralPlatesRefused('cuts of two plates are not certified apart on the NURBS face, when continued to its '
                                       f'edge: {error}') from error
        if not apart:
            raise SeveralPlatesRefused('cuts of two plates that meet on the NURBS face, when continued to its edge, are not '
                                       'yet made in one call')


# ---------------------------------------------------------------------------------------------- the build


def _split_trim(model, edge_id, rows, edge_draft, source_draft, check):
    """Split one edge of the NURBS face at its events, as ``fragment_nurbs_plane`` does. ``[(edge, start, end)]``."""
    from .edge_subcurve_preimages import _edge_ancestry_definition, _record_edge_subcurve_split
    from .prepared_material_source_transfer import _before_edge_partition_split, _record_edge_partition_split
    domain = tuple(map(Q, model.edges[edge_id].curve.pcurve.domain))
    rows = sorted(rows, key=lambda event: event.along)
    current, previous, result = edge_id, Q(0), []
    for index, event in enumerate(rows):
        check()
        parameter = sum(event.along)/2
        local = float((parameter-previous)/(1-previous))
        if not 0 < local < 1:
            raise GeometryError('trim root station is not representable')
        definition = _edge_ancestry_definition(model, current) if edge_draft is not None else None
        before = _before_edge_partition_split(source_draft, model, current)
        event.vertex, (left, right) = model.split_edge(current, local)
        _record_edge_partition_split(source_draft, model, current, local, (left, right), before)
        if edge_draft is not None:
            _record_edge_subcurve_split(edge_draft, current, local, (left, right), model.tolerance.effective_length(1.),
                                        model=model, parent_definition=definition)
        pcurve = model.edges[left].curve.pcurve
        represented = (Q(pcurve.domain[1])-domain[0])/(domain[1]-domain[0])
        low = rows[index-1].along[1] if index else Q(0)
        high = rows[index+1].along[0] if index+1 < len(rows) else Q(1)
        if not low < represented < high:
            raise GeometryError('rounded source station changes certified event order')
        event.along = min(event.along[0], represented), max(event.along[1], represented)
        event.stored = pcurve.exact_point(1)
        event.represented = represented
        result.append(left)
        current, previous = right, represented
    return [*result, current]


def _split_plate_edges(model, events, edge_draft, source_draft, check):
    """Split the plates' edges at their stations. ``{edge: its pieces}``."""
    from .bounded_cut_cells import split_edge_at_vertex
    result = {}
    for edge_id, rows in sorted(_grouped(events, lambda event: event.edge).items()):
        rows = sorted(rows, key=lambda event: event.carrier)
        if any(a.along[1] >= b.along[0] for a, b in zip(rows, rows[1:])):
            raise GeometryError('plate-edge stations are not separated along their edge')
        current, previous, done = edge_id, Q(0), []
        for event in rows:
            check()
            local = (event.carrier-previous)/(1-previous)
            if not 0 < local < 1:
                raise GeometryError('certified plate station is not interior to its plate edge')
            first, current = split_edge_at_vertex(model, current, event.vertex, local, edge_draft, source_draft)
            curve = model.edges[first].curve
            event.stored = tuple(curve.exact_point(1)) if hasattr(curve, 'exact_point') else _exact(event.position)
            done.append(first)
            previous = event.carrier
        result[edge_id] = [*done, current]
    return result


def _directed(model, loops, areas):
    """``[(use, start, end)]`` of the loops with the material to the left; the first loop is the outer one."""
    result = []
    for index, (loop, area) in enumerate(zip(loops, areas)):
        if (area > 0) != (index == 0):
            loop = tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop))
        result.extend((use, model.oriented_start_vertex(use), model.oriented_end_vertex(use)) for use in loop)
    return result


def _hull(*boxes):
    return tuple((min(box[i][0] for box in boxes), max(box[i][1] for box in boxes)) for i in (0, 1))


def _size(box):
    return (box[0][1]-box[0][0])*(box[1][1]-box[1][0])


def loop_at_joint(curve_box, joint_box):
    """An upper bound of the area of the small loop that the two stored edges can form at one joint.

    From the exact crossing one runs along the section curve to its stored end, over to the stored end of the other edge
    and back along that one, which is straight. The stretch of the curve is a graph over one direction (it passes once),
    so between it and its chord lies at most its own box; the rest is a triangle in the box of the whole joint.
    """
    return _size(curve_box)+_size(joint_box)/2


def with_joints(area, gaps, loops, origin):
    """The area of a walk, closed at its joints, that is certain whatever the small loops at the joints are.

    ``area``: the interval over the stored edges alone. ``gaps``: the boxes where one edge ends and the next one starts.
    """
    from .nurbs_metric import mul, sub
    low, high = area
    for end, start in gaps:
        if end == start and all(lo == hi for lo, hi in end):
            continue
        a, b = (tuple((lo-o, hi-o) for (lo, hi), o in zip(box, origin)) for box in (end, start))
        term = sub(mul(a[0], b[1]), mul(a[1], b[0]))
        low, high = low+term[0]/2, high+term[1]/2
    spread = sum(loops)
    return low-spread, high+spread


def _segments_area(ends):
    """Exact: what straight stored edges with these end points add to the signed area. (The polygon through their start
    points is another one where an edge ends beside the start of the next.)"""
    return sum(a[0]*b[1]-a[1]*b[0] for a, b in ends)/2


def _chart_area(model, chart, loop, level, known, check):
    """An interval that holds what the edges of a loop on the NURBS face add to its signed area in the chart.

    In rational numbers, no rounding. A section curve is taken in pieces, each a graph over one chart direction: the area
    between a piece and its chord is at most its box, and the end points of the chords are the certified boxes of the
    exact points of the curve. ``known`` keeps the terms of the curves: two pieces of the face use each.
    """
    from .nurbs_metric import mul, sub
    from .nurbs_section_faces import _piece_rect, _section_pieces
    from .support_curves import PlaneNurbsCurve
    low = high = Q(0)
    for use in loop:
        check()
        curve = model.edges[use.edge].curve
        if not isinstance(curve, PlaneNurbsCurve):
            ends = tuple(tuple(curve.pcurve.exact_point(t)) for t in (0, 1))
            term = _segments_area([ends if use.forward else ends[::-1]])
            low, high = low+term, high+term
            continue
        if (use.edge, level) not in known:
            spans = _section_pieces(curve, level)
            points = [chart.rect(*curve.chart_enclosure(t)) for t in _each((spans[0][0], *(hi for _lo, hi in spans)), check)]
            least = most = Q(0)
            for (lo, hi), a, b in zip(spans, points, points[1:]):
                check()
                chord, beside = sub(mul(a[0], b[1]), mul(a[1], b[0])), _size(_piece_rect(curve, chart, lo, hi))
                least, most = least+chord[0]/2-beside, most+chord[1]/2+beside
            known[use.edge, level] = least, most
        least, most = known[use.edge, level]
        low, high = (low+least, high+most) if use.forward else (low-most, high-least)
    return low, high


def _outside_joints(boxes, point, check):
    """The side of a point says the side of its hole only outside the boxes that hold the stored ends at a joint."""
    if any(check() or all(lo <= p[1] and p[0] <= hi for (lo, hi), p in zip(box, point)) for box in boxes):
        raise GeometryError('the point that places a hole is not certified clear of a joint')


def _build_face(model, face, found, reverse, check):
    """Replace the face by its pieces."""
    children = []
    for outer, inner in _each(found, check):
        if reverse:
            outer, *inner = (tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop))
                             for loop in (outer, *inner))
        child = model.add_face_from_loop(outer, surface=face.surface)
        model._put_entity('face', replace(model.faces[child], holes=tuple(inner), metadata=dict(face.metadata),
                                          parameterization=face.parameterization))
        model.tag(EntityRef('face', child), *model.tags_for(face.ref))
        children.append(child)
    model._delete_entity('face', face.id)
    model.record_replacement(face.ref, tuple(EntityRef('face', child) for child in children))
    return tuple(children)


def _stored_span(event):
    return min(event.on[0], Q(event.parameter)), max(event.on[1], Q(event.parameter))


def _nurbs_pieces(model, parent, cuts, events, check):
    from .nurbs_plane_arrangement import _inside
    from .nurbs_section_faces import _Chart, _center, _corners, _ends, _piece_rect
    from .support_curves import PlaneNurbsCurve
    face = model.faces[parent]
    chart, loops = _Chart(face.surface), (face.loop, *face.holes)
    small, joined, known = {}, {}, {}
    for event in _each(events, check):
        curve_box = _piece_rect(event.plate.curves[event.path], chart, *_span(*_stored_span(event)))
        extra = [tuple((x, x) for x in event.stored)] if event.trim is not None else []
        joined[event.vertex] = _hull(curve_box, *extra, *([event.chart] if event.chart else []))
        small[event.vertex] = loop_at_joint(curve_box, joined[event.vertex])

    def area(walk):
        ends = [_ends(model, use, chart) for use in _each(walk, check)]
        joints = [small[vertex] for use in walk if (vertex := model.oriented_start_vertex(use)) in small
                  and vertex in at_trim]
        for level in (2, 4, 6, 8):
            found = with_joints(_chart_area(model, chart, walk, level, known, check),
                                [(ends[i-1][1], ends[i][0]) for i in range(len(ends))], joints, (Q(0), Q(0)))
            if found[0] > 0 or found[1] < 0:
                break
        return found

    def contains(outer, walk):
        check()
        curve, radius = model.edges[walk[0].edge].curve, Q(0)
        if isinstance(curve, PlaneNurbsCurve):
            box = chart.rect(*curve.chart_enclosure(.5))
            point = _center(box)
            radius = max(sum(abs(p[i]-point[i]) for i in (0, 1)) for p in _corners(box))
        else:
            point = tuple(curve.pcurve.exact_point(Q(1, 2)))
            box = tuple((x, x) for x in point)
        _outside_joints(joined.values(), box, check)
        answer = _inside(model, (outer,), point, radius, check)
        if answer is None:
            raise GeometryError('plane arrangement hole owner is not uniquely certified')
        return answer
    # where the plate's edge meets the curve inside the NURBS face, two pieces of ONE curve end at the same parameter
    at_trim = {event.vertex for event in events if event.trim is not None}
    source = [_chart_area(model, chart, loop, 0, known, check) for loop in loops]
    total = [sum(row[i] if (sum(row) > 0) == (index == 0) else -row[1-i] for index, row in enumerate(source)) for i in (0, 1)]
    found = pieces(_directed(model, loops, [sum(row) for row in source]), cuts, len(face.holes), total, area, contains, check)
    return _build_face(model, face, found, sum(source[0]) < 0, check)


def _plate_pieces(model, plate, cuts, events, check):
    from .plane_section_plate import _box, _curve_box, _line_endpoints, _witness_inside, loop_area
    from .support_curves import PlaneNurbsCurve
    face, frame = model.faces[plate.face], plate.frame
    loops, small, joined = (face.loop, *face.holes), {}, {}
    for event in _each(events, check):
        curve = plate.curves[event.path]
        curve_box = _box(frame, curve.bounds(*_span(*_stored_span(event))))
        ends = [tuple((x, x) for x in frame.uv(point)) for point in (event.position, event.stored)]
        joined[event.vertex] = _hull(curve_box, *ends, _box(frame, (event.lower, event.upper)))
        small[event.vertex] = loop_at_joint(curve_box, joined[event.vertex])

    def end_boxes(use):
        if isinstance(model.edges[use.edge].curve, PlaneNurbsCurve):
            boxes = [_curve_box(model, use.edge, frame, t, t) for t in (0., 1.)]
            return boxes if use.forward else boxes[::-1]
        return [tuple((x, x) for x in point) for point in _line_endpoints(model, use, frame)]

    def area(walk):
        ends = [end_boxes(use) for use in _each(walk, check)]
        joints = [small[vertex] for use in walk if (vertex := model.oriented_start_vertex(use)) in small]
        if any(isinstance(model.edges[use.edge].curve, PlaneNurbsCurve) for use in walk):
            alone = loop_area(model, walk, frame, check)
        else:
            alone = (_segments_area([_line_endpoints(model, use, frame) for use in _each(walk, check)]),)*2
        return with_joints(alone, [(ends[i-1][1], ends[i][0]) for i in range(len(ends))], joints, (Q(0), Q(0)))

    def contains(outer, walk):
        check()
        box = _curve_box(model, walk[0].edge, frame, .5, .5)
        _outside_joints(joined.values(), box, check)
        return _witness_inside(model, outer, box, frame, check, check)
    areas = []
    for loop in loops:
        ends = [_line_endpoints(model, use, frame) for use in _each(loop, check)]
        areas.append(_segments_area(ends+[(ends[i-1][1], ends[i][0]) for i in range(len(ends))]))
    total = abs(areas[0])-sum(map(abs, areas[1:]))
    found = pieces(_directed(model, loops, areas), cuts, len(face.holes), (total, total), area, contains, check)
    return _build_face(model, face, found, areas[0] < 0, check)


def _require_one_shell(model, parents):
    from .nurbs import NurbsSurface
    face = model.faces[parents[0]]
    if len(parents) != 1 or not isinstance(face.surface, NurbsSurface) or (
            face.parameterization is not None and face.parameterization != face.surface):
        raise SeveralPlatesRefused('several plates are cut in one call only against one NURBS face')
    return face


def stage_several(model, plate_faces, parents, qualification, check, edge_draft, source_draft):
    """Cut the plates and the NURBS face in the caller's transaction.

    Returns ``(mappings, physical edges, auxiliary edges)``. Without physical edges nothing has been changed that the
    caller may keep.
    """
    from .bounded_cut_cells import split_generated_edge
    from .nurbs_intersection_faces import require_not_curve_trimmed
    from .prepared_material_source_transfer import _mark_generated_edges
    for face_id in _each((*plate_faces, *parents), check):
        require_not_curve_trimmed(model, model.faces[face_id], 'an intersection')
    face = _require_one_shell(model, parents)
    parent, tolerance = face.id, model.tolerance.effective_length(1.)
    trims = _trims(model, face, check)
    plates = [_plate_record(model, face_id, face.surface, qualification, check) for face_id in plate_faces]
    for first, second in combinations(plates, 2):
        check()
        require_plates_apart(first, second, tolerance, check)
    cut, events, inside = [], {}, {}
    for plate in plates:
        own = dict(_trim_events(plate, trims, check))
        own.update(_plate_events(model, plate, tolerance, check))
        _material_blocks(model, face, plate, own, check)
        inside[plate.face] = _in_plate(plate, plate.blocks, own, check)
        if inside[plate.face]:
            cut.append(plate)
            events.update(own)
    if not cut:
        return [], (), ()
    _certify_neighbourhoods(model, parent, trims, cut, plates, events, tolerance, check)
    _certify_cuts_apart(cut, check)
    used = {key for plate in cut for block in plate.blocks for key in (block.start, block.end)}
    if any(event.trim is not None and key not in used for key, event in events.items()):
        raise GeometryError('a crossing of an edge of the NURBS face has no material beside it')
    events = {key: event for key, event in events.items() if key in used}

    tol, known = Q(float(tolerance)), {}
    on_trim = _grouped((event for event in events.values() if event.trim is not None), lambda event: event.edge)
    on_plate_edge = _grouped((event for event in events.values() if event.trim is None), lambda event: event.plate.face)
    for edge in trims:
        rows = on_trim.get(edge, [])
        if rows:
            _split_trim(model, edge, rows, edge_draft, source_draft, check)
        for event in _each(rows, check):
            lower, upper = _grown(event, tol)
            if not all(lo <= x <= hi for x, lo, hi in zip(_exact(model.vertex_position(event.vertex)), lower, upper)):
                raise GeometryError('the stored vertex is not in the neighbourhood of its crossing')
            if not _passes_once(event.trim, event.along, event.represented, lower, upper, check, known):
                raise SeveralPlatesRefused('an edge of the NURBS face is not certified to pass once through its crossing with '
                                           'a section curve')
    vertices = {}
    for key, event in _each(events.items(), check):
        if event.trim is None:
            event.vertex = model.add_point(*event.position)
        vertices[key] = event.vertex
    physical, auxiliary, on_face, on_plate = [], [], [], {}
    for plate in cut:
        cuts = {(block.path, block.start, block.end) for block in inside[plate.face]}
        sheets = bool(model._face_structural_uses.get(plate.face) or model._face_structural_uses.get(parent))
        for block in plate.blocks:
            check()
            curve = plate.curves[block.path]
            for t, key in _each(((block.lo, block.start), (block.hi, block.end)), check):
                if key not in vertices:
                    vertices[key] = model.add_point(*curve.evaluate(float(t)))
            edge = model.add_curve(vertices[block.start], vertices[block.end], curve.subcurve(float(block.lo), float(block.hi)))
            _mark_generated_edges(source_draft, (edge,))
            made = [edge]
            if (block.path, block.start, block.end) in cuts:
                if sheets and block.start[0] == block.end[0] == 'plate' and block.start[3] == block.end[3]:
                    made = list(split_generated_edge(model, edge, source_draft))  # a loop of a sheet needs three edges
                physical += made
                on_plate.setdefault(plate.face, []).extend(made)
            else:
                auxiliary += made
            on_face += made
        if len(physical)+len(auxiliary) > qualification.max_trace_segments:
            raise GeometryError('plane split trace qualification budget exhausted')
    _split_plate_edges(model, [event for event in events.values() if event.trim is None], edge_draft, source_draft,
                       check)

    def ends(edges):
        return [(edge, model.edges[edge].start, model.edges[edge].end) for edge in edges]
    mappings = [(parent, _nurbs_pieces(model, parent, ends(on_face), list(events.values()), check))]
    for plate in plates:
        mappings.append((plate.face, _plate_pieces(model, plate, ends(on_plate[plate.face]),
                                                   on_plate_edge.get(plate.face, []), check)
                         if inside[plate.face] else (plate.face,)))
    return mappings, tuple(physical), tuple(auxiliary)
