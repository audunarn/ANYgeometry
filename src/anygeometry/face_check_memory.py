"""The memory of one plan or apply call with a NURBS face: a whole face whose check found nothing is not checked again.

Every look at the document of a model (``to_dict``) checks all faces, and one call looks many times. The check of a face
with section curves is a certificate in exact arithmetic and takes from a tenth of a second to seconds.

* **Scope.** ``checking_faces_once`` opens the memory for one call. It is held by a context variable only, so it ends
  with the call. It is hidden while code of the caller runs: ``caller_says`` for cancellation, and the change hooks.
  A call with two NURBS faces (``nurbs_pair_imprint``) has none: the faces it makes are not among those below. Nor has a
  call inside a work context of the caller (``bounded_section_work``), which runs their checkpoint while a face is checked,
  nor one whose policy, tolerance, surfaces or curves are of a class of the caller.
* **Key.** Everything the check reads: the loops and the surface of the face, its edges, their end vertices, the tolerance
  policy and the work limits, by content and never by identity or revision. A changed vertex, neighbour, tolerance or limit
  is another key. Metadata is not read, and is the caller's, so it is no part of the key.
* **What is kept.** Only that a check found nothing. Not kept: a check with a message, one that raised (a cancellation),
  one during which a box was denied (the work limit), and one during which the model changed.
* **When it is asked.** Not after a box has been denied, and not under a work object of someone else, which asks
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

_EDGES = {NurbsSurface: (Straight, CurveOnSurface, PlaneNurbsCurve),
          Plane: (Straight, CurveOnSurface, PlaneNurbsCurve, LineRange)}


class FaceCheckMemory:
    """The keys of the faces that this call has checked and found nothing wrong with."""

    __slots__ = ("_accepted", "_simple")

    def __init__(self):
        self._accepted = set()
        self._simple = None                    # for several plates: see ``simple_sections``

    def close(self):
        """The call is over. A context that was saved during it holds nothing any more."""
        self._accepted = self._simple = None

    def problems(self, model, face_id):
        """What ``model._validate_face_geometry(face_id)`` returns, from the memory where that is safe."""
        work = CURRENT_WORK.get()
        key = None
        if (self._accepted is not None and _ACTIVE_WORK.get() is None
                and (work is None or type(work) is Work and not work.denied)):
            key = _key(model, face_id, work)
            if key in self._accepted:
                return []
        problems = model._validate_face_geometry(face_id)
        if (key is not None and not problems and (work is None or not work.denied)
                and _key(model, face_id, work) == key):
            self._accepted.add(key)
        return problems

    def simple_sections(self, model, edges, tolerance, find):
        """``find()``: the pieces in which the section curves ``edges`` of a face are certified simple, and the joints
        that needed a refinement. The two pieces of a plate beside a cut have the same curves: they are certified once.
        For calls with several plates only; what is not certified is never kept. The limits are those that the result
        depends on: not the boxes left, which decide only whether it is reached."""
        work, key = CURRENT_WORK.get(), None
        limits = None if work is None else (work.max_depth, getattr(work, "max_newton_iterations", None))
        if (self._simple is not None and _ACTIVE_WORK.get() is None
                and (work is None or type(work) is Work and not work.denied)):
            key = _content(model, (tolerance,), edges, limits)
            if key in self._simple:
                spans, refined = self._simple[key]
                return ([], {edge: list(rows) for edge, rows in spans.items()}), list(refined)
        (loose, spans), refined = find()
        if (key is not None and not loose and (work is None or not work.denied)
                and _content(model, (tolerance,), edges, limits) == key):
            self._simple[key] = {edge: tuple(rows) for edge, rows in spans.items()}, tuple(refined)
        return (loose, spans), refined


def _content(model, more, names, limits):
    """The checksum of the edges, their end vertices, the tolerance policy, the ``limits`` and ``more``."""
    edges = [model.edges[name] for name in names]
    ends = [model.vertices[name] for name in sorted({end for edge in edges for end in (edge.start, edge.end)})]
    try:
        return definition_checksum((*more, edges, ends, model.tolerance, limits))
    except (TypeError, ValueError):            # content without a checksum, such as a value that is not finite
        return None


def _key(model, face_id, work):
    """The content that the check of the face reads, or ``None`` for a face that is always checked."""
    face = model.faces[face_id]
    names = sorted({use.edge for loop in (face.loop, *face.holes) for use in loop})
    if not all(name in model.edges for name in names):
        return None                            # a damaged model: the check itself says what is wrong
    edges = [model.edges[name] for name in names]
    curves = {type(edge.curve) for edge in edges}
    if type(face.surface) not in _EDGES or not curves.issubset(_EDGES[type(face.surface)]):
        return None
    if type(face.surface) is Plane and PlaneNurbsCurve not in curves:
        return None
    if not all(end in model.vertices for edge in edges for end in (edge.start, edge.end)):
        return None
    limits = None if work is None else (work.max_boxes, work.max_depth, getattr(work, "max_newton_iterations", None))
    return _content(model, (face.id, face.loop, face.holes, face.surface), names, limits)


def _of_the_library(model, policy):
    """Whether the records that the call reads have no code of the caller, such as a subclass with properties."""
    kinds = {type(policy), type(model.tolerance), *(type(edge.curve) for edge in model.edges.values())}
    kinds.update(type(shape) for face in model.faces.values() for shape in (face.surface, face.parameterization))
    return all(kind is type(None) or kind.__module__.partition('.')[0] == __package__ for kind in kinds)


@contextmanager
def checking_faces_once(model, handles, policy=None):
    """One memory for the call in progress, if it cuts a plane face and a NURBS face, outside any other work context."""
    surfaces = [model.faces[handle.id].surface for handle in handles if handle.kind == "face" and handle.id in model.faces]
    if not any(isinstance(surface, NurbsSurface) for surface in surfaces) or not any(
            type(surface) is Plane for surface in surfaces) or CURRENT_WORK.get() is not None or _ACTIVE_WORK.get() is not None or not _of_the_library(model, policy):
        yield
        return
    memory = FaceCheckMemory()
    if sum(type(surface) is Plane for surface in surfaces) > 1:
        memory._simple = {}
    token = FACE_CHECKS.set(memory)
    try:
        yield
    finally:
        FACE_CHECKS.reset(token)
        memory.close()


def caller_says(question) -> bool:
    """The truth of ``question()``, both code of the caller: what they ask of the library is checked as outside the call."""
    token = FACE_CHECKS.set(None)
    try:
        return bool(question())
    finally:
        FACE_CHECKS.reset(token)
