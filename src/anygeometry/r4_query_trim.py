"""Certified query-side trim membership on cylinder and cone faces (R4 E4).

The default query fallback in ``curved_intersections`` used to decide whether a
root, interval midpoint or trace midpoint lies in a cylinder or cone face by
float ray parity on a sampled uv polygon (17 samples per curved trim edge). The
chord sag of a curved trim, the seam wrap of a projected u and the projection
seed could all change that decision. This module decides it from the world
point instead, with no uv projection:

1. the authored trim certificate (``r4_trim_membership.certificate_for`` and
   ``classify_point``), when the face binds one; else
2. the closed angular loops of the face's stored chart
   (``r4_angular_loop.AngularLoop``), with the world point lifted by interval
   arithmetic; else
3. a typed refusal (``TrimMembershipRefusal``).

States are ``Interior``, ``Exterior`` and ``Boundary`` (within the tolerance of
a trim boundary).
"""

from __future__ import annotations

from .errors import GeometryError
from .exact_predicates import Box, Canonical, _BudgetExhausted, exact
from .r4_trim_membership import TrimMembershipRefusal, certificate_for, classify_point
from .surfaces import Cone, Cylinder


def applies(model, face_id) -> bool:
    return type(model.faces[face_id].surface) in (Cylinder, Cone)


class QueryTrim:
    """Per-query binding of one face; the binding is computed at most once."""

    __slots__ = ("model", "face_id", "_bound", "_certificate", "_loops", "_refusal")

    def __init__(self, model, face_id):
        self.model, self.face_id = model, face_id
        self._bound = False
        self._certificate = self._loops = self._refusal = None

    def _bind(self):
        if self._bound:
            return
        self._bound = True
        reasons = []
        try:
            self._certificate = certificate_for(self.model, self.face_id, material_holes=True)
        except TrimMembershipRefusal as error:
            reasons.append(f"{error.predicate}: {error.reason}")
        if self._certificate is not None:
            return
        try:
            self._loops = _angular_loops(self.model, self.face_id)
        except TrimMembershipRefusal as error:
            reasons.append(f"{error.predicate}: {error.reason}")
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            reasons.append(f"angular_loop_binding: {error}")
        if self._loops is None:
            self._refusal = TrimMembershipRefusal(self.face_id, "query_trim", "; ".join(reasons) or "no binding")

    def state(self, point, tolerance):
        """Certified state of the world ``point`` (three floats) or a TrimMembershipRefusal."""
        try:
            return self._state(point, tolerance)
        except TrimMembershipRefusal:
            raise
        except (GeometryError, ValueError, TypeError, OverflowError, ZeroDivisionError) as error:
            raise TrimMembershipRefusal(self.face_id, "query_trim", str(error)) from error

    def _state(self, point, tolerance):
        self._bind()
        if self._refusal is not None:
            raise self._refusal
        if self._certificate is not None:
            return classify_point(self._certificate, tuple(float(x) for x in point), tolerance).state
        chart, outer, holes = self._loops
        uv = _lift_point(chart, point)
        states = [outer.classify(uv, tolerance)] + [hole.classify(uv, tolerance) for hole in holes]
        if states[0] == "Exterior" or any(state == "Interior" for state in states[1:]):
            return "Exterior"
        if any(state == "Boundary" for state in states):
            return "Boundary"
        return "Interior"


def _angular_loops(model, face_id):
    from . import r4_angular_loop
    from .material_arrangement import MaterialDomain

    face = model.faces[face_id]
    if face.parameterization is not None and face.parameterization is not face.surface:
        raise TrimMembershipRefusal(face_id, "query_trim", "separate face parameterization has no angular chart")
    for loop in (face.loop, *face.holes):
        if any(model.oriented_end_vertex(a) != model.oriented_start_vertex(b)
               for a, b in zip(loop, loop[1:] + loop[:1], strict=True)):
            raise TrimMembershipRefusal(face_id, "angular_loop_closure", "authored boundary does not close by vertex identity")
    domain = MaterialDomain.from_model(model, face_id)
    if domain.support is not face.surface:
        raise TrimMembershipRefusal(face_id, "query_trim", "material domain does not bind the authored support")
    chart = domain._stored_angular_chart()  # noqa: SLF001
    outer, *holes = (r4_angular_loop.AngularLoop.bind(chart, loop) for loop in domain.boundaries)
    return chart, outer, tuple(holes)


def _lift_point(chart, point):
    from .r4_angular_loop import _beyond_apex, _lift
    from .r4_trim_membership import _local_point

    engine = Canonical(1)
    boxes = tuple(Box(exact(float(x)), exact(float(x))) for x in point)
    try:
        return _beyond_apex(engine, chart, _lift(engine, chart, _local_point(chart, boxes)))
    except _BudgetExhausted:
        chart.refuse("angular_loop_station", "query point has no unique angular lift")
