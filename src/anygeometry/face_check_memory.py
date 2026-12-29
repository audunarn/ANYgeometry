"""The memory of one plan or apply call with a NURBS face: a whole face whose check found nothing is not checked again.

Every look at the document of a model (``to_dict``) checks all faces, and one call looks many times. The check of a face
with section curves is a certificate in exact arithmetic and takes from a tenth of a second to seconds.

* **Scope.** ``checking_faces_once`` opens the memory for one call. It is held by a context variable only, so it ends
  with the call, and ``without_face_memory`` hides it while code of the caller runs (cancellation, change hooks).
* **Key.** Everything the check reads: the face, its edges, their end vertices, the tolerance policy and the work limits,
  by content and never by identity or revision. A changed vertex, neighbour, tolerance or limit is another key.
* **What is kept.** Only that a check found nothing. Not kept: a check with a message, one that raised (a cancellation),
  one during which the work limit was reached, and one during which the model changed.
* **When it is asked.** Not after the work limit has been reached, and not under a work object of someone else, which asks
  for cancellation while a face is checked: then every check runs as without the memory.
* **Which faces.** NURBS faces, and plane faces with section curves, with the edges listed in ``_EDGES``: their checks read
  nothing else (``tests/test_face_check_memory.py`` records what they read). All other faces are checked every time.
"""
from __future__ import annotations

from contextlib import contextmanager

from ._budget_provenance import FACE_CHECKS
from .curve_parameter_matching import _ACTIVE_WORK
from .curves import Straight
from .definition_binding import definition_checksum
from .line_ranges import LineRange
from .nurbs import CurveOnSurface, NurbsSurface
from .plane_nurbs import CURRENT_WORK
from .section_audit import Work
from .support_curves import PlaneNurbsCurve
from .surfaces import Plane

_EDGES = (Straight, LineRange, CurveOnSurface, PlaneNurbsCurve)


class FaceCheckMemory:
    """The keys of the faces that this call has checked and found nothing wrong with."""

    __slots__ = ("_accepted",)

    def __init__(self):
        self._accepted = set()

    def problems(self, model, face_id):
        """What ``model._validate_face_geometry(face_id)`` returns, from the memory where that is safe."""
        work = CURRENT_WORK.get()
        key = None
        if _ACTIVE_WORK.get() is None and (work is None or type(work) is Work and not work.denied):
            key = _key(model, face_id, work)
            if key in self._accepted:
                return []
        problems = model._validate_face_geometry(face_id)
        if (key is not None and not problems and (work is None or not work.denied)
                and _key(model, face_id, work) == key):
            self._accepted.add(key)
        return problems


def _key(model, face_id, work):
    """The content that the check of the face reads, or ``None`` for a face that is always checked."""
    face = model.faces[face_id]
    uses = [use for loop in (face.loop, *face.holes) for use in loop]
    edges = [model.edges[identifier] for identifier in sorted({use.edge for use in uses})]
    curves = {type(edge.curve) for edge in edges}
    if type(face.surface) not in (NurbsSurface, Plane) or not curves.issubset(_EDGES):
        return None
    if type(face.surface) is Plane and PlaneNurbsCurve not in curves:
        return None
    ends = [model.vertices[identifier] for identifier in sorted({end for edge in edges for end in (edge.start, edge.end)})]
    limits = None if work is None else (work.max_boxes, work.max_depth, getattr(work, "max_newton_iterations", None))
    try:
        return definition_checksum((face, edges, ends, model.tolerance, limits))
    except (TypeError, ValueError):             # content without a checksum (metadata of the caller)
        return None


@contextmanager
def checking_faces_once(model, handles):
    """One memory for the call in progress, if one of its operands is a NURBS face."""
    if not any(handle.kind == "face" and handle.id in model.faces
               and isinstance(model.faces[handle.id].surface, NurbsSurface) for handle in handles):
        yield
        return
    token = FACE_CHECKS.set(FaceCheckMemory())
    try:
        yield
    finally:
        FACE_CHECKS.reset(token)


@contextmanager
def without_face_memory():
    """Code of the caller runs: whatever it asks for is checked as outside the call."""
    token = FACE_CHECKS.set(None)
    try:
        yield
    finally:
        FACE_CHECKS.reset(token)
