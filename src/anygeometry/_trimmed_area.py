"""Chart rectangles that a trimmed NURBS face does not reach (strict audit).

``section_audit`` compares a point, a line or a plane with a face over the whole chart box of the face. Where a plate cuts the shell
obliquely, the box also holds parts of the shell beyond the trim, and another plate may stand there. This tells such parts apart.
"""
from __future__ import annotations

from fractions import Fraction

_LEVELS = 16                            # an edge is halved so often to tell it from a rectangle


def _edge_rect(model, edge_id, chart, a, b):
    from ._audit_memory import curve_value
    from .nurbs_section_faces import _piece_rect
    from .support_curves import PlaneNurbsCurve
    curve = model.edges[edge_id].curve
    if isinstance(curve, PlaneNurbsCurve):
        return curve_value('chart', curve, (a, b), lambda: _piece_rect(curve, chart, a, b))
    ends = [curve.pcurve.exact_point(t) for t in (a, b)]                # a straight pcurve
    return tuple(tuple(sorted(pair)) for pair in zip(*ends))


def outside_face(model, face, rect, tolerance, work) -> bool:
    """Whether no point of the closed chart rectangle is in the face (called with the charges going to ``work``).

    No boundary edge, and no straight piece between the ends of two consecutive ones, meets the rectangle, and its centre
    is outside the face; so all of it is."""
    from .nurbs_section_faces import _Chart, _center, _chart_tolerance, _ends, _inside, _is_segment_pcurve, _rect_gap2
    from .support_curves import PlaneNurbsCurve
    chart = _Chart(face.surface)
    rect = tuple(tuple(Fraction(value) for value in span) for span in rect)
    loops = (face.loop,) + tuple(face.holes)
    if any(type(model.edges[item.edge].curve).__name__ == 'NurbsSurfaceIntersectionCurve' for loop in loops for item in loop):
        return False                                    # the place of such a trim in the chart is not read here
    pending = []
    for loop in loops:
        for item, after in zip(loop, tuple(loop[1:]) + (loop[0],)):
            curve = model.edges[item.edge].curve
            if not isinstance(curve, PlaneNurbsCurve) and not _is_segment_pcurve(curve):
                return False
            own = curve.surface if isinstance(curve, PlaneNurbsCurve) else curve.support
            if own is not face.surface and own != face.surface:
                return False
            end, start = _ends(model, item, chart)[1], _ends(model, after, chart)[0]
            joint = tuple((min(p[0], q[0]), max(p[1], q[1])) for p, q in zip(end, start))
            if not work.take() or _rect_gap2(joint, rect) <= 0:
                return False
            pending.append((item.edge, 0., 1., 0))
    while pending:
        edge_id, a, b, level = pending.pop()
        if not work.take():
            return False
        if _rect_gap2(_edge_rect(model, edge_id, chart, a, b), rect) > 0:
            continue
        if level >= min(_LEVELS, work.max_depth):
            return False
        work.subdivisions += 1
        middle = .5 * (a + b)
        pending += [(edge_id, a, middle, level + 1), (edge_id, middle, b, level + 1)]
    limit = _chart_tolerance(face.surface, float(tolerance))
    if _inside(model, loops[0], _center(rect), chart, limit) is False:
        return True
    return any(_inside(model, hole, _center(rect), chart, limit) is True for hole in loops[1:])
