"""The memory of one station operation of the mesher: a plate joint that is proven is not proven again.

Every step of the boundary sampling builds the true source references of all its faces, and each reference proves the joints
at its section edges from the definitions (``_canonical_plate_joint.source_joint``: a tenth to a half second, about a
thousand boxes). One operation has many steps and one budget, which the same few proofs used up.

* **Scope.** ``proving_joints_once`` opens the memory for one operation, or for one query outside an operation. It is held by
  a context variable only and ends with it.
* **Key.** The model itself (the joint holds that model's own surface and path) and everything the proof reads, by
  content and never by revision: the edges at the vertex, the faces at
  those edges with their whole boundaries, the end vertices, the tolerance policy, and what decides how closely
  a root is isolated: the work limits, and for mesh cells the limit and the edges of their face. The boxes left are not in it: they decide only whether the proof is reached.
* **What is kept.** A joint that was proven, or that the vertex has none. Not kept: a refusal, a joint whose closer isolation
  failed (with more budget left it may succeed), a proof under a budget that has denied a box, one during which the
  model changed, and what an attempt (``branch_predicates.attempt``) proved whose work is not charged, because it failed, was refused
  at its end, or is free (``kept_if_charged``). A joint from the memory charges nothing.
* **Which joints.** Those of a ``GeometryModel`` whose faces at the vertex are planes and NURBS faces without a chart of their
  own, with the edges in ``_EDGES``. All others are proven every time.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

from .curves import LineRange, Straight
from .definition_binding import definition_checksum
from .nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from .plane_nurbs import CURRENT_WORK
from .support_curves import PlaneNurbsCurve
from .surfaces import Plane

_EDGES = (Straight, LineRange, NurbsCurve, CurveOnSurface, PlaneNurbsCurve)
_PROVEN = ContextVar('anygeometry_proven_plate_joints', default=None)


@contextmanager
def proving_joints_once(operation=False):
    """One memory for the operation in progress; a query inside it uses the same one, another operation has its own."""
    if not operation and _PROVEN.get() is not None:
        yield
        return
    proven = {}
    token = _PROVEN.set(proven)
    try:
        yield
    finally:
        _PROVEN.reset(token)
        proven.clear()


def kept_if_charged(run):
    """``run()`` is one attempt: its result, and whether its work was charged. If not, or if it ends in any error, the
    memory forgets what it proved, so that the operation goes on as if there had been none."""
    before, charged = frozenset(_PROVEN.get() or ()), False
    try:
        result, charged = run()
        return result
    finally:
        if not charged:
            proven = _PROVEN.get()
            for key in frozenset(proven or ()) - before:
                del proven[key]


def _denied(work):
    return getattr(getattr(work, 'local', work), 'denied', 0)


def _key(model, vertex, edge_id):
    from ._canonical_plate_joint import _FOR_CELLS
    from .model import GeometryModel
    if type(model) is not GeometryModel or edge_id not in model.edges:
        return None
    around = sorted(model.topological_edges_using_vertex(vertex))
    faces_at = [sorted(model.faces_using_edge(edge)) for edge in around]
    faces = [model.faces[face] for face in sorted({face for row in faces_at for face in row})]
    if any(face.parameterization is not None or type(face.surface) not in (Plane, NurbsSurface) for face in faces):
        return None
    names = {use.edge for face in faces for loop in (face.loop, *face.holes) for use in loop}
    edges = [model.edges[name] for name in sorted(names.union(around, (edge_id,)))]
    if any(type(edge.curve) not in _EDGES for edge in edges):
        return None
    ends = [model.vertices[name] for name in sorted({end for edge in edges for end in (edge.start, edge.end)}.union((vertex,)))]
    work = CURRENT_WORK.get()
    limits = _FOR_CELLS.get(), None if work is None else (work.max_depth, getattr(work, 'max_newton_iterations', None))
    try:
        return id(model), definition_checksum((vertex, edge_id, around, faces_at, [(face.id, face.loop, face.holes, face.surface)
                                    for face in faces], edges, ends, model.tolerance, limits))
    except (TypeError, ValueError):            # content without a checksum, such as a value that is not finite
        return None


def proven_joint(model, vertex, edge_id, check=None):
    """The joint at ``vertex`` for the section edge ``edge_id``, from the memory where that is safe, else proven here."""
    from ._canonical_plate_joint import _source_joint
    prove = lambda: _source_joint(model, vertex, edge_id, check)                # the joint, and whether it is final
    proven, work = _PROVEN.get(), CURRENT_WORK.get()
    if proven is None or _denied(work):
        return prove()[0]
    key = _key(model, vertex, edge_id)
    if key in proven:
        return proven[key][1]
    joint, final = prove()
    if final and key is not None and not _denied(work) and _key(model, vertex, edge_id) == key:
        proven[key] = model, joint                 # the model is held, so that its id stays its own
    return joint
