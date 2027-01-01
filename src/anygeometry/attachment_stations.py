"""Route-written face stations must name the point they record (owner: "narrow to the defect", 2026-12-05).

``GeometryModel.face_local_uv`` clips a support's chart inverse to the unit square, and a ``Plane``
frame need not cover its face. The batch and pairwise intersection routes stored such a clipped
station as the record's face parameters, so the record named another point of the support and
ANYmesh coupled the member there silently.

This check sits where those routes compute a station. When the support's unclipped inverse of the
route's world point lies outside the unit square (the station was clipped), it evaluates the stored
parameters on the support and measures their in-plane separation from that world point itself (no
rebuild of the point from the inverse, whose roundoff flips verdicts near tolerance; the normal offset
of a witness lying off the plane is not counted). It refuses only when that separation exceeds the
route's tolerance: no member sampling, no residual widening. Nothing is repaired, and stations whose
inverse lies in the unit square are not evaluated at all, so ordinary records are written exactly as
before.

Only ordinary faces are checked: a ``Plane`` support and no separate parameterization, and a cylinder
or cone face whose outline goes past the stored height or sweep. Out of scope
(documented gaps and follow-ups, see ``docs/ATTACHMENT_STATION_REFUSAL.md``): parameterized faces and
other supports, hand-declared records (``add_attachment``), ``restore_topology``, ``from_dict``, and
attachment remaps.
"""
import numpy as np

from .errors import GeometryError
from .surfaces import Plane

__all__ = ["AttachmentStationMismatch", "require_route_station"]


class AttachmentStationMismatch(GeometryError):
    """A route's face station lies outside the face chart and its clipped parameters name another point.

    Raised by the batch and pairwise intersection routes before the record is written; the
    enclosing edit is rolled back. Existing ``GeometryError`` handlers remain compatible.
    """

    def __init__(self, face_id, point, stored_point, distance, tolerance, member_id=None):
        self.face_id = int(face_id)
        self.member_id = None if member_id is None else int(member_id)
        self.point = tuple(float(value) for value in point)
        self.stored_point = tuple(float(value) for value in stored_point)
        self.distance = float(distance)
        self.tolerance = float(tolerance)
        owner = "" if self.member_id is None else f"member {self.member_id} "
        super().__init__(
            f"{owner}station {self.point} on face {self.face_id} lies outside the face chart's "
            f"parameter range; its clipped face parameters name {self.stored_point}, "
            f"{self.distance:.6g} away (tolerance {self.tolerance:.3g}); refused rather than stored "
            "as another point")


def _chart(model, face_id):
    """The ``Plane`` support of an ordinary face (no separate parameterization), else None.

    Only such faces are checked (owner, 2026-12-05: "cover ordinary faces only"): there
    ``face_local_uv`` and the route detectors invert the same chart, the support itself. Faces with a
    separate parameterization, and other supports, are not checked at all (documented gap).
    """
    face = model.faces[face_id]
    if face.parameterization is not None or not isinstance(face.surface, Plane):
        return None
    return face.surface


def require_route_station(model, face_id, point, stored_uv, tolerance, *, member_id=None):
    """Refuse ``stored_uv`` when it is a clipped inverse of ``point`` naming another point of the support."""
    chart = _chart(model, face_id)
    if chart is None:
        if model._past_patch(face_id) is not None:
            _require_station_on_patch(model, face_id, point, stored_uv, tolerance, member_id)
        return
    local = tuple(float(value) for value in chart.local_uv(point))
    if all(0.0 <= value <= 1.0 for value in local) or not all(np.isfinite(local)):
        return
    stored = tuple(float(value) for value in stored_uv)
    # Compare with the point the route computed, not a rebuild from ``local`` (whose roundoff flips the
    # verdict near tolerance). Only the in-plane separation is the clipping: a witness off the support
    # within the route's tolerance does not add its normal offset.
    stored_point = np.asarray(chart.evaluate(*stored), dtype=float)
    separation = stored_point - np.asarray(point, dtype=float)
    normal = chart.normal
    separation = separation - float(separation @ normal) * normal
    distance = float(np.linalg.norm(separation))
    if distance > tolerance:
        raise AttachmentStationMismatch(face_id, np.asarray(point, dtype=float), stored_point,
                                        distance, tolerance, member_id)



def outline_station(model, face_id, vertex, tolerance, searched):
    """The face parameters of a vertex on the outline of a flat face, or None where the face has none for it.

    The joint is the vertex that member and outline share; the record needs parameters as well. A stored ``Plane`` that
    does not reach the place, and a face without four sides and a plane, have none. On a face without a plane the sides
    of the outline are those of the chart, and a place on them is its share of the length of the side; on an opening,
    and in a chart of its own that gives other or no parameters for a point (NURBS, Coons), they are found from the nearest of some places all over the chart. ``searched`` keeps both for the next vertex."""
    face = model.faces[face_id]
    model._require_ordinary_trims(face, "a point on the outline of the face")
    point = np.asarray(model.vertex_position(vertex), dtype=float)

    def off(uv):
        return float(np.linalg.norm(np.asarray(model.face_point(face_id, *uv), dtype=float) - point))

    if _chart(model, face_id) is not None:
        uv = model.face_local_uv(face_id, point)
        return uv if off(uv) <= tolerance else None
    from .surfaces import CoonsSurface

    if face.parameterization is not None or not (
            face.surface is None or isinstance(face.surface, CoonsSurface) and not face.surface.has_boundaries):
        try:
            uv = model.face_local_uv(face_id, point)
            if off(uv) <= tolerance:
                return uv
        except GeometryError:
            pass
        searched.setdefault(face_id, {})
    elif len(face.corners) != 4:
        return None
    if face_id not in searched:
        searched[face_id] = {}
        for number, side in enumerate(face.sides()):
            chain, _lengths, total, starts, _edges = model._chain_data(side)
            for use, start in zip(chain, starts):
                share = float(start / total)
                searched[face_id].setdefault(model.oriented_start_vertex(use), (
                    (share, 0.0), (1.0, share), (1.0 - share, 1.0), (0.0, 1.0 - share))[number])
    if vertex in searched[face_id]:
        uv = searched[face_id][vertex]
        return uv if off(uv) <= tolerance else None
    for count in (9, 33):
        places = np.linspace(0.0, 1.0, count)
        if (face_id, count) not in searched:
            grid = np.stack(np.meshgrid(places, places, indexing="ij"), axis=-1).reshape(-1, 2)
            searched[face_id, count] = np.asarray(model.evaluate_face_many(face_id, grid))
        far = np.linalg.norm(searched[face_id, count] - point, axis=1).reshape(count, count)
        around = np.pad(far, 1, constant_values=np.inf)
        lowest = np.min([around[1 + a:count + 1 + a, 1 + b:count + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)], axis=0)
        dips = sorted(map(tuple, np.argwhere(far <= lowest)), key=lambda place: far[place])
        for row, column in dips:
            uv, step = np.array([places[row], places[column]]), 1e-6
            for _ in range(50):
                here = np.asarray(model.face_point(face_id, *uv), dtype=float)
                if np.linalg.norm(here - point) <= tolerance * 1e-3:
                    break
                ways = np.where(uv > 0.5, -step, step)
                slopes = np.column_stack([(np.asarray(model.face_point(face_id, *(uv + way)), dtype=float) - here) / way.sum()
                                          for way in np.diag(ways)])
                uv = np.clip(uv + np.linalg.lstsq(slopes, point - here, rcond=None)[0], 0.0, 1.0)
            if off(uv) <= tolerance:
                return tuple(map(float, uv))
    return None


def _has_native_angular_chart(face):
    surface, chart = face.surface, face.parameterization
    if chart is None or chart is surface:
        return True
    from .r4_angular_patch import same_native_cylinder_chart

    return same_native_cylinder_chart(surface, chart)


def certified_angular_attachment_station(model, face_id, point, tolerance):
    """Lift an authored member joint and bound the decoded target residual."""
    from .r4_cylinder_projection import chart_witness
    from .r4_trim_membership import TrimMembershipRefusal, certificate_for, classify_point

    face = model.faces[face_id]
    certificate = certificate_for(model, face_id, material_holes=True)
    if certificate is None or certificate.support is not face.surface or not _has_native_angular_chart(face):
        raise TrimMembershipRefusal(face_id, "attachment_station", "target has no bound authored chart")
    if classify_point(certificate, point, tolerance).state == "Exterior":
        raise TrimMembershipRefusal(face_id, "attachment_station", "joint is outside authored target material")

    uv = tuple(min(1., max(0., value)) for value in chart_witness(certificate, point))
    return uv, _certified_angular_target_residual(model, face_id, point, uv, tolerance)


def _certified_angular_target_residual(model, face_id, point, uv, tolerance):
    """Enclose the bound native support and its evaluated target station."""
    from math import inf, nextafter

    from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact, exact_vector
    from .r4_trim_membership import TrimMembershipRefusal
    from .surfaces import Cylinder

    surface = model.faces[face_id].surface
    target = exact_vector(point)
    decoded = exact_vector(model.face_point(face_id, *uv))
    decoded_squared = sum((x-y)**2 for x,y in zip(decoded, target, strict=True))
    u, v = map(exact, uv)
    angle = exact(surface.start_angle) + u*exact(surface.sweep_angle)
    height = v*exact(surface.height)
    radius = (exact(surface.radius) if type(surface) is Cylinder
              else (1-v)*exact(surface.radius_start) + v*exact(surface.radius_end))
    engine = Canonical(L_MAX)
    try:
        sine, cosine = engine.sincos(angle) if angle else (engine.box(0), engine.box(1))
        squared = engine.box(0)
        for origin, axis, radial, circumferential, expected in zip(
            exact_vector(surface.origin), exact_vector(surface.axis),
            exact_vector(surface.radial_direction), exact_vector(surface.circumferential_direction),
            target, strict=True,
        ):
            offset = engine.add(engine.mul(radial, cosine), engine.mul(circumferential, sine))
            delta = engine.add(origin + height*axis - expected, engine.mul(radius, offset))
            squared = engine.add(squared, engine.square(delta))
        upper = max(squared.hi, decoded_squared)
        if upper > exact(tolerance)**2:
            raise TrimMembershipRefusal(face_id, "attachment_station", "stored target exceeds contact tolerance")
        residual = float(engine.sqrt(upper).hi)
        if exact(residual)**2 < upper:
            residual = nextafter(residual, inf)
        return min(residual, tolerance)
    except _BudgetExhausted as error:
        raise TrimMembershipRefusal(face_id, "attachment_station",
                                    "stored target residual could not be enclosed") from error


def certified_tangent_attachment_station(model, face_id, point, tolerance):
    """Bind a point attachment to its authored plane or angular chart."""
    from math import inf, nextafter

    from .exact_predicates import correctly_rounded_sqrt, exact, exact_squared_distance, exact_vector
    from .planar_exact import ExactPlane
    from .r4_trim_membership import TrimMembershipRefusal

    face = model.faces[face_id]
    if type(face.surface) is not Plane:
        return certified_angular_attachment_station(model,face_id,point,tolerance)
    if face.parameterization is not None and face.parameterization is not face.surface:
        raise TrimMembershipRefusal(face_id,"attachment_station","planar point has no bound native chart")
    chart = ExactPlane.from_plane(face.surface)
    target = exact_vector(point)
    uv = tuple(float(min(1,max(0,value))) for value in chart.uv(target))
    squared = max(exact_squared_distance(chart.world(*uv),target),
                  exact_squared_distance(exact_vector(model.face_point(face_id,*uv)),target))
    if squared > exact(tolerance)**2:
        raise TrimMembershipRefusal(face_id,"attachment_station","stored planar point exceeds contact tolerance")
    residual = correctly_rounded_sqrt(squared)
    if exact(residual)**2 < squared:
        residual = nextafter(residual,inf)
    return uv,min(residual,tolerance)


def has_qualified_vertex_attachment(model, vertex, face, params, residual, tolerance):
    """Reuse a live point declaration when the newly proved chart still fits its bound."""
    from .structural import AttachmentEvidence, AttachmentKind, ConnectionIntent, ParameterRange

    for key in model._target_attachments.get(("face",face),()):
        attachment = model.attachments[key]
        if (attachment.kind is AttachmentKind.VERTEX_ON_FACE
                and attachment.source_kind=="vertex" and attachment.source_id==vertex
                and attachment.connection_intent is ConnectionIntent.CONNECT
                and attachment.evidence is AttachmentEvidence.EXACT
                and attachment.member_range==ParameterRange(0.,0.) and attachment.target_parameters==params
                and attachment.provenance.get("contract")=="ANYGEOMETRY_ANALYTIC_FACE_POINT_JOINT_V1"
                and residual<=attachment.max_residual<=min(tolerance,attachment.tolerance_used)):
            return True
    return False


def _require_station_on_patch(model, face_id, point, stored_uv, tolerance, member_id):
    """The same check on a cylinder or cone face that goes on past its stored patch."""
    surface = model.faces[face_id].surface
    point = np.asarray(point, dtype=float)
    local = tuple(float(value) for value in model.face_support_local_uv(face_id, point))
    if all(0.0 <= value <= 1.0 for value in local):
        return
    stored_point = np.asarray(surface.evaluate(*(float(value) for value in stored_uv)), dtype=float)
    # The point of the surface at the coordinates of the witness: its distance off the surface is not counted.
    distance = float(np.linalg.norm(stored_point - np.asarray(surface.evaluate(*local), dtype=float)))
    if not distance <= tolerance:
        raise AttachmentStationMismatch(face_id, point, stored_point, distance, tolerance, member_id)
