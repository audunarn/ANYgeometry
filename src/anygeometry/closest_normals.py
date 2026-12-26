"""Face normals at the closest points of many positions, bit for bit those of the calls for one position.

``project_to_face_many`` and ``face_normal_many`` answer the same questions with other operations (products of whole
arrays, exact derivatives), so their last digits may differ from ``project_to_face`` and ``face_normal``. A caller that
records the normals of the single calls uses :func:`closest_point_normals` instead.
"""

from __future__ import annotations

import numpy as np

from .errors import GeometryError
from .model import GeometryModel, _evaluate_surface_many
from .surfaces import Cone, Cylinder, Plane

__all__ = ["closest_point_normals"]


def closest_point_normals(model, face_id, points):
    """``(normals, known)`` for positions ``(n, 3)``.

    Where ``known[i]``, ``normals[i]`` has the bits of ``model.face_normal(face_id, *uv)`` with ``uv`` from
    ``model.project_to_face(face_id, points[i])``. Everything else is left to those calls, which then also give their own
    refusals: a closest point on the boundary of the face or too near the end of its chart, a position that is not
    finite, and every position of a face other than a ``Plane``, or a full-turn ``Cylinder`` whose trim has kept boxes
    (``r4_loop_cover``). Nothing is known where NumPy's error settings would report an operation, or without
    ``numpy.vecdot`` (NumPy 1).
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise GeometryError("closest_point_normals needs positions of shape (n, 3)")
    normals, known = np.zeros(points.shape), np.zeros(len(points), dtype=bool)
    face = model._require_face(face_id)
    surface = face.surface if face.parameterization is None else face.parameterization
    finite = np.isfinite(points).all(axis=1)
    if (type(model) is not GeometryModel or not hasattr(np, "vecdot") or not finite.any()
            or type(surface) not in (Plane, Cylinder)
            or (face.surface is not surface and isinstance(face.surface, (Cylinder, Cone)))):
        return normals, known
    route = _plane if type(surface) is Plane else _cylinder
    settings = np.geterr()
    try:
        # What the single calls would report, they report themselves.
        with np.errstate(divide="raise", over="raise", invalid="raise",
                         under="ignore" if settings["under"] == "ignore" else "raise"):
            uv, inside = route(model, face_id, surface, points[finite], settings)
            made, regular = _normals(surface, uv)
    except (FloatingPointError, GeometryError):
        return normals, known
    rows = np.flatnonzero(finite)[inside & regular]
    normals[rows] = made[inside & regular]
    known[rows] = True
    return normals, known


def _along(rows, direction):
    """``row @ direction`` for each row, by the same kernel. (``rows @ direction`` may round otherwise.)"""
    return np.vecdot(rows, direction)


def _lengths(rows):
    """``np.linalg.norm(row)`` for each row."""
    return np.sqrt(np.vecdot(rows, rows))


def _plane(model, face_id, surface, points, _settings):
    """Chart coordinates and whether the foot is material, as ``_project_builtin_face_many`` for one position."""
    loops = model.face_trim_loops_uv(face_id)
    matrix = np.column_stack((surface.u_vector, surface.v_vector))
    raw = np.empty((len(points), 2))
    for index, offset in enumerate(points - surface.origin):
        raw[index] = np.linalg.lstsq(matrix, offset[:, None], rcond=None)[0][:, 0]
    uv = np.clip(raw, 0.0, 1.0)
    return uv, np.all((raw >= 0.0) & (raw <= 1.0), axis=1) & model._points_in_face_trim(uv, loops)


def _cylinder(model, face_id, surface, points, settings):
    """Chart coordinates (``_angular_projection_many``) and whether the kept boxes prove the foot inside."""
    from .r4_loop_cover import CoverUse
    offsets = points - surface.origin
    x, y = _along(offsets, surface.radial_direction), _along(offsets, surface.circumferential_direction)
    angles, sweep, period = np.arctan2(y, x), float(surface.sweep_angle), 2.0 * float(np.pi)
    # A face with boxes makes the full turn, so every direction is covered.
    turn = np.mod((1.0 if sweep > 0.0 else -1.0) * (angles - surface.start_angle), period)
    u = np.where(np.hypot(x, y) <= np.finfo(float).tiny, 0.0, np.clip(turn / abs(sweep), 0.0, 1.0))
    v = np.clip(_along(offsets, surface.axis) / surface.height, 0.0, 1.0)
    uv, inside = np.column_stack((u, v)), np.zeros(len(points), dtype=bool)

    def ask(index):
        with np.errstate(**settings):
            model.project_to_face(face_id, points[index])       # its walk leaves what the boxes need
        return CoverUse.of(model, face_id)
    rows, cover = uv.tolist(), CoverUse.of(model, face_id)
    if cover is not None and cover.state is None:
        cover = ask(0)
    if cover is not None and cover.state:
        cover.inside(*rows[0])      # forms the boxes from the walk
        if cover.state and not cover.state.proved:
            # They serve once a walk has found a position inside: ask one that the boxes put there.
            first = next((index for index, row in enumerate(rows) if cover.state.inside(*row)), None)
            cover = None if first is None else ask(first)
    if cover is not None:
        inside[:] = [cover.inside(*row) for row in rows]
    return uv, inside


def _normals(surface, uv):
    """The differences of ``GeometryModel.face_normal`` for each row, and whether it takes just these."""
    step, last = 1.0e-6, 1.0 - 1.0e-8
    u, v = uv.T
    point = _evaluate_surface_many(surface, uv)
    du = _evaluate_surface_many(surface, np.column_stack((np.minimum(1.0, u + step), v))) - point
    dv = _evaluate_surface_many(surface, np.column_stack((u, np.minimum(1.0, v + step)))) - point
    normal = np.cross(du, dv)
    length = _lengths(normal)
    regular = (~((last < u) & (u < 1.0)) & ~((last < v) & (v < 1.0))
               & (_lengths(du) > 0.0) & (_lengths(dv) > 0.0) & (length > 0.0))
    return normal / np.where(regular, length, 1.0)[:, None], regular
