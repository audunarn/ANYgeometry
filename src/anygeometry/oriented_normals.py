"""The normal of a face at a place, on the side that the face has in its middle.

``GeometryModel.face_normal`` is the normal of the ``(u, v)`` map of a face. A map between four boundaries (``CoonsSurface``, stored
or from the edges of the face, and ``RuledSurface``) can fold, as it does at an inward corner of a plate: beyond the fold it runs
backwards, and its normal turns over although the plate does not. :func:`oriented_face_normal` is for a caller that needs one side of
the plate everywhere, such as the side that a stiffener stands on. Contract:

* **Side.** The side of a face is that of ``face_normal(face_id, 0.5, 0.5)``. A flat face or a map between boundaries that has no normal
  there, or for which the length of the normal overflows, is refused with a
  :class:`~anygeometry.GeometryError`, such as one without four sides, or so small and so far from the origin that rounding
  hides it. So is a face with trims for which ``face_normal`` refuses it.
  Where the middle itself is on a fold, ``face_normal`` takes one of the two sides, by its finite steps, and that is the side.
* **Flat faces** have one normal everywhere, that of the middle, to the last bit; also on a fold and at a corner, where
  ``face_normal`` has none. Flat are a ``Plane``, a ``NurbsSurface`` with its control points in one plane, and a map between boundaries
  that lie in one plane; but for ``FLATNESS`` (1e-9) of the width and the rounding of the coordinates. A face that is not wider than this
  rounding is not known to be flat. :func:`flat_face_normal` gives this normal, or ``None`` for any other face, also one of another kind
  of surface that happens to be flat.
* **A map between boundaries that is not flat** has the normal of the map, as in ``face_normal_many``, where that is within ``acos(NEAR)``
  (about 37 degrees) of that of the middle. This comes first, on every such plate. Only elsewhere it depends on whether the plate is gentle or steep.
* **A gentle plate**: neither a boundary nor the middle is steeper than 45 degrees against the mean plane of the boundary (that of its
  vector area). The normal of the map is turned to the side of the middle where the map runs backwards. Where it stands steeper than
  45 degrees against that plane, or there is none, the answer is the normal of the middle, whether the map folds there or not: between
  gentle boundaries it is the coordinates that stand on edge, as at and near an inward corner, and not the plate.
* **A steep plate** is any other. It has the normal of the map as it is if that is within 90.1 degrees of the middle's and the map does
  not fold: from each cell of a grid over it to the next, and to the place, the normal turns by less than 45 degrees. So a half cylinder
  has its normals, up to its edges. Anything else raises :class:`~anygeometry.GeometryError`: the side is not clear there.
* **What is looked at.** Each of the four sides in ``POINTS`` (65) points, and a grid of every fourth of them. For flatness: the points
  that define a line, a stored boundary or a NURBS surface, and ``POINTS`` points of each edge with any other curve.
  What lies between them is not seen.
* **All other surfaces** have ``face_normal`` as it is, with its refusals (such as the tip of a cone). The map of a cylinder or a
  cone does not fold. That of an extrusion or a NURBS surface that is not flat can: such a fold is not looked for.

Nothing in the model is changed; it may keep lengths and corners for later calls, as it does for ``face_normal``.
"""

from __future__ import annotations

import numpy as np

from .curves import Straight
from .errors import GeometryError
from .line_ranges import LineRange
from .model import GeometryModel
from .nurbs import NurbsSurface
from .surfaces import CoonsSurface, Plane, RuledSurface, _evaluate_surface_many

__all__ = ["FLATNESS", "NEAR", "POINTS", "flat_face_normal", "oriented_face_normal"]

FLATNESS = 1.0e-9
NEAR = 0.8
POINTS = 65
_SINE, _COSINE = 0.7072, 0.7070             # of 45 degrees, with room for rounding and for the finite steps of ``face_normal``
_SAME = 0.999                               # 2.6 degrees
_BEYOND = -0.0017453                        # the cosine of 90.1 degrees
_ROUNDING = 32.0 * float(np.finfo(float).eps)


def flat_face_normal(model: GeometryModel, face_id: int) -> np.ndarray | None:
    """The one unit normal of a flat face, or ``None``. See the module for the contract."""

    face, surface = _face_and_map(model, face_id)
    if surface is not None and not isinstance(surface, (Plane, CoonsSurface, RuledSurface, NurbsSurface)):
        return None
    if isinstance(surface, Plane) or _in_one_plane(_defining_points(model, face, surface)):
        return _middle_normal(model, face_id)
    return None


def oriented_face_normal(model: GeometryModel, face_id: int, u: float, v: float) -> np.ndarray:
    """Unit normal of a face at local coordinates, on the side of its middle. See the module for the contract."""

    face, surface = _face_and_map(model, face_id)
    try:
        inside = 0.0 <= float(u) <= 1.0 and 0.0 <= float(v) <= 1.0
    except (TypeError, ValueError, OverflowError):
        inside = False
    if not inside:
        raise GeometryError("local coordinates of a face are between 0 and 1")
    flat = flat_face_normal(model, face_id)
    if flat is not None:
        return flat
    if surface is not None and not isinstance(surface, (CoonsSurface, RuledSurface)):
        return model.face_normal(face_id, u, v)
    given = middle = _middle_normal(model, face_id)
    try:                                            # the same without finite steps, which are rough far from the origin
        exact = model.face_normal_many(face_id, ((0.5, 0.5),))[0]
        exact = exact if float(exact @ given) >= 0.0 else -exact
        middle = exact if float(exact @ given) >= _SAME else given      # else it is that of the other side of a crease
    except GeometryError:                           # the middle is on a fold
        pass
    try:
        normal = model.face_normal_many(face_id, ((u, v),))[0]
    except GeometryError:                           # on a fold
        normal = None
    if normal is not None and float(normal @ middle) >= NEAR:
        return normal
    sides = _boundaries(model, face, surface)
    mean = _mean_normal(sides)
    if mean is not None and abs(float(mean @ middle)) >= _COSINE:
        if normal is None or not abs(float(mean @ normal)) >= _COSINE:
            return given
        return normal if (float(mean @ normal) > 0.0) == (float(mean @ middle) > 0.0) else -normal
    if normal is not None and float(normal @ middle) >= _BEYOND and _does_not_fold(sides, (float(u), float(v)), normal):
        return normal
    raise GeometryError(f"face {face_id}: it is not clear which side of the face the normal there is on")


def _face_and_map(model, face_id):
    face = model._require_face(face_id)
    model._require_ordinary_trims(face, "a normal")
    return face, face.parameterization if face.parameterization is not None else face.surface


def _middle_normal(model, face_id) -> np.ndarray:
    normal = np.asarray(model.face_normal(face_id, 0.5, 0.5), dtype=float)
    if not abs(float(np.linalg.norm(normal)) - 1.0) <= 1.0e-6:
        raise GeometryError(f"face {face_id} has no unit normal in its middle")
    return normal


def _defining_points(model, face, surface) -> np.ndarray:
    """Points between which the whole surface lies, or points of its boundaries."""

    if isinstance(surface, NurbsSurface):
        return np.asarray(surface.controls, dtype=float).reshape(-1, 3)
    if isinstance(surface, RuledSurface):
        return np.vstack((surface.first_boundary, surface.second_boundary))
    if surface is not None and surface.has_boundaries:
        return np.vstack((surface.bottom, surface.right, surface.top, surface.left))
    points = []
    for item in face.loop:
        edge = model.edges[item.edge]
        if isinstance(edge.curve, Straight):
            points += [model.vertices[edge.start].position, model.vertices[edge.end].position]
        else:                                       # not what defines the curve: an arc can bow far out of three points that are close
            points += list(model.sample_edge(item.edge, np.linspace(0.0, 1.0, 2 if isinstance(edge.curve, LineRange) else POINTS)))
    return np.asarray(points, dtype=float)


def _in_one_plane(points: np.ndarray) -> bool:
    offsets = points - points.mean(axis=0)
    _left, _sizes, axes = np.linalg.svd(offsets, full_matrices=False)
    reach = np.max(np.abs(offsets @ axes.T), axis=0)
    rounding = _ROUNDING * float(np.max(np.abs(points)))
    return bool(reach[1] > rounding and reach[2] <= FLATNESS * reach[1] + rounding)


def _boundaries(model, face, surface) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Points of the map at v = 0, u = 1, v = 1 and u = 0, at equal steps of the other coordinate."""

    steps, none, one = np.linspace(0.0, 1.0, POINTS), np.zeros(POINTS), np.ones(POINTS)
    if surface is not None and (isinstance(surface, RuledSurface) or surface.has_boundaries):
        at = np.vstack([np.column_stack(pair) for pair in ((steps, none), (one, steps), (steps, one), (none, steps))])
        return tuple(np.split(_evaluate_surface_many(surface, at), 4))
    bottom, right, top, left = (_along(model, side, steps) for side in face.sides())
    return bottom, right, top[::-1], left[::-1]


def _along(model, side, steps) -> np.ndarray:
    chain, lengths, total, cumulative, _edges = model._chain_data(side)
    which = np.clip(np.searchsorted(cumulative, steps * total, side="right") - 1, 0, len(chain) - 1)
    local = np.clip((steps * total - cumulative[which]) / lengths[which], 0.0, 1.0)
    points = np.empty((len(steps), 3))
    for index, item in enumerate(chain):
        here = which == index
        if np.any(here):                            # a short edge can lie between two of the points
            points[here] = model.sample_edge(item.edge, local[here] if item.forward else 1.0 - local[here])
    return points


def _mean_normal(sides) -> np.ndarray | None:
    """Direction of the vector area of the boundary, if no part of it is steeper than 45 degrees against the plane of that area."""

    bottom, right, top, left = sides
    loop = np.vstack((bottom, right[1:], top[-2::-1], left[-2::-1]))
    loop = loop - loop.mean(axis=0)
    area, steps = np.sum(np.cross(loop[:-1], loop[1:]), axis=0), np.diff(loop, axis=0)
    size = float(np.linalg.norm(area))
    if not 0.0 < size < np.inf:
        return None
    return area / size if np.all(np.abs(steps @ (area / size)) <= _SINE * np.linalg.norm(steps, axis=1)) else None


def _does_not_fold(sides, place, normal) -> bool:
    bottom, right, top, left = (side[::4, None, :] for side in sides)
    steps = np.linspace(0.0, 1.0, len(bottom))
    u, v = steps[:, None, None], steps[None, :, None]
    right, left = right.swapaxes(0, 1), left.swapaxes(0, 1)
    points = ((1.0 - v) * bottom + v * top + (1.0 - u) * left + u * right
              - ((1.0 - u) * (1.0 - v) * bottom[0] + u * (1.0 - v) * bottom[-1] + u * v * top[-1] + (1.0 - u) * v * top[0]))
    cells = np.cross(points[1:, 1:] - points[:-1, :-1], points[:-1, 1:] - points[1:, :-1])
    lengths = np.linalg.norm(cells, axis=2)
    if not np.all(lengths > 0.0):
        return False
    cells /= lengths[:, :, None]
    i, j = (min(int(len(cells) * value), len(cells) - 1) for value in place)
    return bool(np.min(np.sum(cells[1:] * cells[:-1], axis=2)) >= _COSINE and np.min(np.sum(cells[:, 1:] * cells[:, :-1], axis=2)) >= _COSINE
                and float(cells[i, j] @ normal) >= _COSINE)
