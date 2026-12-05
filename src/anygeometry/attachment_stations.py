"""Route-written face stations must name the point they record (owner: "narrow to the defect", 2026-12-05).

``GeometryModel.face_local_uv`` clips a support's chart inverse to the unit square, and a ``Plane``
frame need not cover its face. The batch and pairwise intersection routes stored such a clipped
station as the record's face parameters, so the record named another point of the support and
ANYmesh coupled the member there silently.

This check sits where those routes compute a station. It compares the stored parameters with the
route's own *unclipped* chart inverse of the same world point, both evaluated on the same support
(``evaluate``), so nothing but the clipping is measured: no member sampling, no residual widening,
no seam or convention ambiguity (equivalent coordinates evaluate to the same point). It refuses only
when that unclipped inverse lies outside the unit square and the stored parameters evaluate farther
from it than the route's tolerance. Nothing is repaired, and stations whose inverse lies in the unit
square are not evaluated at all, so ordinary records are written exactly as before.

Out of scope (follow-ups, see ``docs/ATTACHMENT_STATION_REFUSAL.md``): hand-declared records
(``add_attachment``), ``restore_topology``, ``from_dict``, and attachment remaps.
"""
import numpy as np

from .errors import GeometryError
from .surfaces import CoonsSurface, Plane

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
    """The support whose unclipped inverse ``face_local_uv`` clips, else None (no clipping there)."""
    face = model.faces[face_id]
    evaluable = face.parameterization if face.parameterization is not None else face.surface
    if evaluable is None or (isinstance(evaluable, CoonsSurface) and not evaluable.has_boundaries):
        return None
    if not (callable(getattr(evaluable, "local_uv", None)) and callable(getattr(evaluable, "evaluate", None))):
        return None
    return evaluable


def _plane_route_charts(model, face_id):
    """Charts a pairwise route may have written a station in, for a face on a ``Plane`` support.

    The pairwise detectors compute uv either through ``face_local_uv`` (parameterization first) or on
    the support itself (``face.surface``: the exact planar and curved routes), so both are candidates.
    Other supports are not checked on the pairwise route (their detectors may report in a fitted chart).
    """
    face = model.faces[face_id]
    if not isinstance(face.surface, Plane):
        return ()
    charts = [face.surface]
    parameterization = face.parameterization
    if (parameterization is not None and callable(getattr(parameterization, "local_uv", None))
            and callable(getattr(parameterization, "evaluate", None))
            and not (isinstance(parameterization, CoonsSurface) and not parameterization.has_boundaries)):
        charts.insert(0, parameterization)
    return tuple(charts)


def require_route_station(model, face_id, point, stored_uv, tolerance, *, member_id=None, any_plane_chart=False):
    """Refuse ``stored_uv`` when it is a clipped inverse of ``point`` naming another point of the support.

    By default the chart is the one ``face_local_uv`` inverts (the batch route). With
    ``any_plane_chart`` (the pairwise route, whose detectors use either chart) the station is refused
    only when no candidate chart explains it: in every chart the unclipped inverse lies outside the
    unit square and the stored parameters evaluate farther from it than ``tolerance``.
    """
    if any_plane_chart:
        charts = _plane_route_charts(model, face_id)
    else:
        chart = _chart(model, face_id)
        charts = () if chart is None else (chart,)
    if not charts:
        return
    stored = tuple(float(value) for value in stored_uv)
    refusal = None
    for chart in charts:
        local = tuple(float(value) for value in chart.local_uv(point))
        if all(0.0 <= value <= 1.0 for value in local) or not all(np.isfinite(local)):
            return
        true_point = np.asarray(chart.evaluate(*local), dtype=float)
        stored_point = np.asarray(chart.evaluate(*stored), dtype=float)
        distance = float(np.linalg.norm(stored_point - true_point))
        if distance <= tolerance:
            return
        if refusal is None:
            refusal = (stored_point, distance)
    raise AttachmentStationMismatch(face_id, np.asarray(point, dtype=float), refusal[0],
                                    refusal[1], tolerance, member_id)
