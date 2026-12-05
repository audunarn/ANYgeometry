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

Only ordinary faces are checked: a ``Plane`` support and no separate parameterization. Out of scope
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
