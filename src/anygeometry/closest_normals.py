"""Face normals at the closest points of many positions, bit for bit those of the calls for one position.

``project_to_face_many`` and ``face_normal_many`` answer the same questions with other operations (products of whole
arrays, exact derivatives), so their last digits may differ from ``project_to_face`` and ``face_normal``. A caller that
records the normals of the single calls uses :func:`closest_point_normals` instead.
"""

from __future__ import annotations

import numpy as np

from .errors import GeometryError
from .identity import validate_local_id
from .model import GeometryModel, _evaluate_surface_many
from .surfaces import Cone, Cylinder, Plane

__all__ = ["closest_point_normals"]


def closest_point_normals(model, face_id, points):
    """``(normals, known)`` for positions ``(n, 3)``.

    Where ``known[i]``, ``normals[i]`` has the bits of ``model.face_normal(face_id, *uv)`` with ``uv`` from
    ``model.project_to_face(face_id, points[i])``, the single calls being made in the order of the rows. (A cylinder face
    keeps the boxes of an earlier walk, so an earlier call can spare a later one its walk and that walk's refusal; that
    is so for single calls too.) Everything else is left to those calls, which then also give their own
    refusals: a closest point outside the trim of the face or too near the end of its chart, a position that is not
    finite, and every position of a face other than a ``Plane``, or a full-turn ``Cylinder`` whose trim has kept boxes
    (``r4_loop_cover``). Nothing is known where an operation, also one of a walk, overflows or is
    invalid, while the caller has NumPy report underflow, for positions that are not real numbers of at most 64 bits, or without ``numpy.vecdot``
    (NumPy 1).
    """
    with np.errstate(all="ignore"):         # rows of mixed types are widened here
        rows = np.asarray(points)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise GeometryError("closest_point_normals needs positions of shape (n, 3)")
    normals, known = np.zeros(rows.shape), np.zeros(len(rows), dtype=bool)
    if (type(model) is not GeometryModel or not hasattr(np, "vecdot") or np.geterr()["under"] != "ignore"
            or isinstance(points, np.ndarray) and type(points) is not np.ndarray
            or not (rows.dtype.kind in "iu" or rows.dtype.kind == "f" and rows.dtype.itemsize <= 8)):
        return normals, known
    face_id = validate_local_id(face_id, name="face ID")
    face = model._require_face(face_id)
    surface = face.surface if face.parameterization is None else face.parameterization
    finite = np.isfinite(rows).all(axis=1)
    if (not finite.any() or type(surface) not in (Plane, Cylinder)
            or (face.surface is not surface and isinstance(face.surface, (Cylinder, Cone)))):
        return normals, known
    points = rows[finite].astype(float)
    chart, material = (_plane_chart, _plane_material) if type(surface) is Plane else (
        _cylinder_chart, _cylinder_material)
    try:
        # What the single calls would report, they report themselves.
        with np.errstate(divide="raise", over="raise", invalid="raise"):
            uv, inside = chart(surface, points)
            if type(surface) is Cylinder:
                inside &= uv[:, 1] > 0.0        # clipped to the patch, where the face may go on; at 1 no step is left
            foot = _evaluate_surface_many(surface, uv)
            if not np.isfinite(_lengths(foot - points)).all():      # the distance of ``project_to_face``
                return normals, known
            made, regular = _normals(surface, uv, foot)
            regular &= inside
            regular &= material(model, face_id, uv, points)
    except (FloatingPointError, GeometryError):
        return normals, known
    rows = np.flatnonzero(finite)[regular]
    normals[rows] = made[regular]
    known[rows] = True
    return normals, known


def _along(rows, direction):
    """``row @ direction`` for each row, by the same kernel. (``rows @ direction`` may round otherwise.)"""
    return np.vecdot(rows, direction)


def _lengths(rows):
    """``np.linalg.norm(row)`` for each row."""
    return np.sqrt(np.vecdot(rows, rows))


def _plane_chart(surface, points):
    """``_builtin_projection_uv_many`` for one position after the other."""
    matrix = np.column_stack((surface.u_vector, surface.v_vector))
    raw = np.empty((len(points), 2))
    for index, offset in enumerate(points - surface.origin):
        raw[index] = np.linalg.lstsq(matrix, offset[:, None], rcond=None)[0][:, 0]
    return np.clip(raw, 0.0, 1.0), np.all((raw >= 0.0) & (raw <= 1.0), axis=1)


def _plane_material(model, face_id, uv, _points):
    loops = model.face_trim_loops_uv(face_id)
    if any(np.any((loop < 0.0) | (loop > 1.0)) for loop in loops):
        return np.zeros(len(uv), dtype=bool)        # past the unit square of its frame: decided by the single calls
    return model._points_in_face_trim(uv, loops)


def _cylinder_chart(surface, points):
    """``_builtin_projection_uv_many`` for a full turn (every face with boxes): every direction is covered."""
    offsets = points - surface.origin
    x, y = _along(offsets, surface.radial_direction), _along(offsets, surface.circumferential_direction)
    angles, sweep, period = np.arctan2(y, x), float(surface.sweep_angle), 2.0 * float(np.pi)
    turn = np.mod((1.0 if sweep > 0.0 else -1.0) * (angles - surface.start_angle), period)
    u = np.where(np.hypot(x, y) <= np.finfo(float).tiny, 0.0, np.clip(turn / abs(sweep), 0.0, 1.0))
    v = np.clip(_along(offsets, surface.axis) / surface.height, 0.0, 1.0)
    return np.column_stack((u, v)), np.ones(len(points), dtype=bool)


def _cylinder_material(model, face_id, uv, points):
    """Whether the kept boxes prove the foot inside. At most two walks are made for them."""
    from .r4_loop_cover import CoverUse

    def ask(index):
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
    if cover is None:
        return np.zeros(len(rows), dtype=bool)
    return np.array([cover.inside(*row) for row in rows], dtype=bool)


def _normals(surface, uv, point):
    """The differences of ``GeometryModel.face_normal`` for each row, and whether it takes just these."""
    step, last = 1.0e-6, 1.0 - 1.0e-8
    u, v = uv.T
    du = _evaluate_surface_many(surface, np.column_stack((np.minimum(1.0, u + step), v))) - point
    dv = _evaluate_surface_many(surface, np.column_stack((u, np.minimum(1.0, v + step)))) - point
    normal = np.cross(du, dv)
    length = _lengths(normal)
    regular = (~((last < u) & (u < 1.0)) & ~((last < v) & (v < 1.0))
               & (_lengths(du) > 0.0) & (_lengths(dv) > 0.0) & (length > 0.0))
    return normal / np.where(regular, length, 1.0)[:, None], regular
