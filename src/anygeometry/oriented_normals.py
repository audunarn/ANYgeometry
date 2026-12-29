"""The normal of a face at a place, on the side that the face has in its middle.

``GeometryModel.face_normal`` is the normal of the ``(u, v)`` map of a face. A map between four boundaries (``CoonsSurface``, stored
or from the edges of the face, and ``RuledSurface``) can fold, as it does at an inward corner of a plate: beyond the fold it runs
backwards, and its normal turns over although the plate does not. :func:`oriented_face_normal` is for a caller that needs one side of
the plate everywhere, such as the side that a stiffener stands on. Contract:

* **Side.** The side of a face is that of ``face_normal(face_id, 0.5, 0.5)``. A flat face or a map between boundaries that has no normal
  there, or for which the length of the normal overflows, is refused with a
  :class:`~anygeometry.GeometryError`, such as one without four sides, or so small and so far from the origin that rounding
  hides it. So is a face with trims for which ``face_normal`` refuses it.
  Where the middle itself is on a fold and ``face_normal`` gives a normal all the same, by its finite steps, that is the side.
* **Flat faces** have one normal everywhere, that of the middle, to the last bit; also on a fold and at a corner, where
  ``face_normal`` has none. Flat are a ``Plane``, a ``NurbsSurface`` with its control points in one plane, and a map between boundaries
  that lie in one plane: no point further than ``FLATNESS`` (1e-9) of the width and the rounding of the coordinates from the plane
  fitted to all of them by least squares. The width is the greatest distance of a point from the mean of the points, in the direction in
  the plane in which they spread least. A face that is not wider than this rounding is not known to be flat. :func:`flat_face_normal`
  gives this normal, or ``None`` for any other face, also one of another kind of surface that happens to be flat, and one that is not flat
  and has no normal in its middle.
* **A map between boundaries that is not flat** has the normal of the map, as in ``face_normal_many``, where that is within ``acos(NEAR)``
  (about 37 degrees) of that of the middle. This comes first, on every such plate. Only elsewhere it depends on whether
  the plate is gentle or steep.
* **A gentle plate**: neither a boundary nor the middle is steeper than 45 degrees against the mean plane of the boundary (that of its
  vector area). The normal of the map is turned to the side of the middle where the map runs backwards. Where it stands steeper than
  45 degrees against that plane, or there is none, the answer is the normal of the middle, whether the map folds there or not.
  Between gentle boundaries it is mostly the coordinates that stand on edge, as at and near an inward corner. A plate that is itself that
  steep in a place, as a strongly twisted one in a corner, has the direction of its middle there too.
* **A steep plate** is any other. It has the normal of the map as it is if that is within 90.1 degrees of the middle's (with or without
  the finite steps of ``face_normal``, if these agree within 2.6 degrees) and the map does not fold: from each cell of a grid over it to
  the next, and to the place, the normal turns by less than 45 degrees. So a half cylinder between two
  edges that are one ``Arc`` each has its normals, up to its edges, unless it is so small and so far from the origin that the finite
  steps are off by more.
  Anything else raises :class:`~anygeometry.GeometryError`: the side is not clear there.
* **Where the map has no normal.** On a fold and where the coordinates stand still: where a tangent, or its part across the other one, is
  not longer than the rounding of the coordinates (32 times 2.2e-16 times the largest absolute coordinate of the vertices of the
  face, so 7e-9 m at 1000 km); and at an end of a curve that has no tangent there, as some curves of surface intersections.
* **What is looked at.** The map in ``POINTS`` (65) points along each of its four sides, and in a grid of ``CELLS`` (16) by 16.
  For flatness: the points that define a line, a stored boundary or a NURBS surface, and ``POINTS`` points of each edge with any other
  curve. What lies between them is not seen.
* **The angles are approximate.** They tell clear cases from unclear ones and hold to about 0.1 degrees, or to what the rounding of the
  coordinates leaves of the steps between the points, if that is more. At a limit the answer can be the one for either side of it: the
  normal of the map on the side of the middle, that of the middle, or for a steep plate the refusal; never a normal on the other side.
* **All other surfaces** have ``face_normal`` as it is at finite coordinates, to the last bit, with its refusals (such as the tip of a cone) and
  its limits. The map of a cylinder or a cone does not fold. That of an extrusion or a NURBS surface that is not flat can:
  such a fold is not looked for.

Nothing in the model is changed; it may keep lengths and corners for later calls, as it does for ``face_normal``.
"""

from __future__ import annotations

import numpy as np

from .curves import Straight
from .errors import GeometryError
from .line_ranges import LineRange
from .model import GeometryModel
from .nurbs import NurbsSurface
from .surfaces import CoonsSurface, Plane, RuledSurface

__all__ = ["FLATNESS", "NEAR", "POINTS", "flat_face_normal", "oriented_face_normal"]

FLATNESS = 1.0e-9
NEAR = 0.8
POINTS = 65
CELLS = 16
_SINE, _COSINE = 0.7072, 0.7070             # of 45 degrees, with room for rounding and for the finite steps of ``face_normal``
_SAME = 0.999                               # 2.6 degrees
_BEYOND = -0.0017453                        # the cosine of 90.1 degrees
_ROUNDING = 32.0 * float(np.finfo(float).eps)




@np.errstate(over="ignore", invalid="ignore")            # a size that overflows is refused, also under strict settings
def flat_face_normal(model: GeometryModel, face_id: int) -> np.ndarray | None:
    """The one unit normal of a flat face, or ``None``. See the module for the contract."""

    face, surface = _face_and_map(model, face_id)
    if surface is not None and not isinstance(surface, (Plane, CoonsSurface, RuledSurface, NurbsSurface)):
        return None
    if isinstance(surface, Plane) or _in_one_plane(_defining_points(model, face, surface)):
        return _middle_normal(model, face_id)
    return None


@np.errstate(over="ignore", invalid="ignore")            # a size that overflows is refused, also under strict settings
def oriented_face_normal(model: GeometryModel, face_id: int, u: float, v: float) -> np.ndarray:
    """Unit normal of a face at local coordinates, on the side of its middle. See the module for the contract."""

    face, surface = _face_and_map(model, face_id)
    try:
        at = np.array((float(u), float(v)))
    except (TypeError, ValueError, OverflowError):
        at = np.full(2, np.nan)
    if not np.all(np.isfinite(at)):
        raise GeometryError("local coordinates of a face are two finite numbers")
    if (surface is None or isinstance(surface, (CoonsSurface, RuledSurface, NurbsSurface))) and not np.all((at >= 0.0) & (at <= 1.0)):
        raise GeometryError("local coordinates of this face are between 0 and 1")
    flat = flat_face_normal(model, face_id)
    if flat is not None:
        return flat
    if surface is not None and not isinstance(surface, (CoonsSurface, RuledSurface)):
        return model.face_normal(face_id, u, v)
    middle = _middle_normal(model, face_id)
    normal = _map_normal(model, face_id, face, u, v)
    if normal is not None and float(normal @ middle) >= NEAR:
        return normal
    around = _around(model, face_id, face, surface)
    mean = _mean_normal(around)
    if mean is not None and abs(float(mean @ middle)) >= _COSINE:
        if normal is None or not abs(float(mean @ normal)) >= _COSINE:
            return middle
        return normal if (float(mean @ normal) > 0.0) == (float(mean @ middle) > 0.0) else -normal
    if normal is not None and _not_beyond(model, face_id, middle, normal) and _does_not_fold(around, (float(u), float(v)), normal):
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


def _map_normal(model, face_id, face, u, v) -> np.ndarray | None:
    """As in ``face_normal_many``, or ``None`` on a fold, where only rounding is left of a tangent or of the angle between the two."""

    edges = [model.edges[item.edge] for item in face.loop]
    ends = [model.vertices[vertex].position for edge in edges for vertex in (edge.start, edge.end)]
    rounding = _ROUNDING * float(np.max(np.abs(ends)))
    try:
        du, dv = (tangent[0] for tangent in model.face_derivatives_many(face_id, ((u, v),)))
        if not float(np.linalg.norm(np.cross(du, dv))) > rounding * float(max(np.linalg.norm(du), np.linalg.norm(dv))):
            return None
        return model.face_normal_many(face_id, ((u, v),))[0]
    except GeometryError:                           # some curves have no tangent at an end
        return None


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


def _about_the_middle(points: np.ndarray) -> np.ndarray:
    near = points - points[0]                       # the mean of large coordinates has rounding that all points share
    return near - near.mean(axis=0)


def _in_one_plane(points: np.ndarray) -> bool:
    offsets = _about_the_middle(points)
    try:
        _left, _sizes, axes = np.linalg.svd(offsets, full_matrices=False)
    except np.linalg.LinAlgError:                   # the size of the face overflows
        return False
    reach = np.max(np.abs(offsets @ axes.T), axis=0)
    rounding = _ROUNDING * float(np.max(np.abs(points)))
    return bool(reach[1] > rounding and reach[2] <= FLATNESS * reach[1] + rounding)


def _around(model, face_id, face, surface) -> np.ndarray:
    """``POINTS`` points of the map along each side: up v = 0 and u = 1, back along v = 1 and u = 0. The corners are there once."""

    steps = np.linspace(0.0, 1.0, POINTS)
    if surface is not None and (isinstance(surface, RuledSurface) or surface.has_boundaries):
        none, one = np.zeros(POINTS), np.ones(POINTS)
        sides = ((steps, none), (one, steps), (steps[::-1], one), (none, steps[::-1]))
        return model.evaluate_face_many(face_id, np.vstack([np.column_stack(side)[min(index, 1):] for index, side in enumerate(sides)]))
    # All points of a side at once. Where curves end beside each other, the map goes from the ends of the sides u = 0 and u = 1.
    bottom, right, top, left = (_along(model, side, steps) for side in face.sides())
    bottom = bottom + (1.0 - steps)[:, None] * (left[-1] - bottom[0]) + steps[:, None] * (right[0] - bottom[-1])
    top = top + (1.0 - steps)[:, None] * (right[-1] - top[0]) + steps[:, None] * (left[0] - top[-1])
    return np.vstack((bottom, right[1:], top[1:], left[1:]))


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


def _mean_normal(loop) -> np.ndarray | None:
    """Direction of the vector area of the boundary, if no part of it is steeper than 45 degrees against the plane of that area."""

    loop = _about_the_middle(loop)
    loop = loop / max(float(np.max(np.abs(loop))), np.finfo(float).tiny)
    area, steps = np.sum(np.cross(loop[:-1], loop[1:]), axis=0), np.diff(loop, axis=0)
    size = float(np.linalg.norm(area))
    if not size > 0.0:
        return None
    return area / size if np.all(np.abs(steps @ (area / size)) <= _SINE * np.linalg.norm(steps, axis=1)) else None


def _not_beyond(model, face_id, middle, normal) -> bool:
    if float(normal @ middle) >= _BEYOND:
        return True
    try:                                            # the finite steps of the middle's normal are rough far from the origin
        exact = model.face_normal_many(face_id, ((0.5, 0.5),))[0]
    except GeometryError:                           # the middle is on a fold
        return False
    return float(exact @ middle) >= _SAME and float(normal @ exact) >= _BEYOND


def _does_not_fold(around, place, normal) -> bool:
    last = POINTS - 1
    bottom, right, top, left = (around[side * last:(side + 1) * last + 1:last // CELLS] for side in range(4))
    top, left = top[::-1], left[::-1]
    steps = np.linspace(0.0, 1.0, CELLS + 1)        # the points of a map between boundaries follow from those
    u, v = steps[:, None, None], steps[None, :, None]
    points = ((1.0 - v) * bottom[:, None] + v * top[:, None] + (1.0 - u) * left[None] + u * right[None]
              - ((1.0 - u) * (1.0 - v) * bottom[0] + u * (1.0 - v) * bottom[-1] + u * v * top[-1] + (1.0 - u) * v * top[0]))
    cells = np.cross(points[1:, 1:] - points[:-1, :-1], points[:-1, 1:] - points[1:, :-1])
    lengths = np.linalg.norm(cells, axis=2)
    if not np.all(lengths > 0.0):
        return False
    cells /= lengths[:, :, None]
    i, j = (min(int(len(cells) * value), len(cells) - 1) for value in place)
    return bool(np.min(np.sum(cells[1:] * cells[:-1], axis=2)) >= _COSINE and np.min(np.sum(cells[:, 1:] * cells[:, :-1], axis=2)) >= _COSINE
                and float(cells[i, j] @ normal) >= _COSINE)
