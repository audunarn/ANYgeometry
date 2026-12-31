"""How far points are from a plate, and where a straight line first comes onto a flat one. Read-only.

:func:`flat_plate` gives a :class:`FlatPlate` for a face in one plane, whether or not it has a stored plane. The outline
itself is measured, not a polygon in it and not the parameters of the face, so an arc counts as an arc, a notch is a
notch, and the stored axes need not cover the plate. Straight sides and arcs are exact; other curves are read in
at least ``CURVE_POINTS`` places, and in finer steps where they are nearest.
``GeometryModel.project_to_face_many`` takes any face, but divides arcs into chords and needs parameters; for a face that is
not flat :class:`CurvedPlate` uses it."""
from __future__ import annotations

import math

import numpy as np

from ._whole_face_reach import beyond_edges
from .arrangement_geometry import freeze_edge
from .curves import Arc, Spline, Straight, sample_spline
from .errors import GeometryError
from .line_ranges import LineRange
from .surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane

__all__ = ["CURVE_POINTS", "CurvedPlate", "FlatPlate", "flat_plate"]

CURVE_POINTS = 257


def flat_plate(model, face_id):
    """The :class:`FlatPlate` of a face as the model is now, or None where it is not flat. A later edit does not change it."""
    face = model.faces[face_id]
    model._require_ordinary_trims(face, "the distance from the face")
    # A surface of its own can leave the plane of its outline; one that is made from the outline, or from curves in the plane, cannot.
    if not (face.surface is None or isinstance(face.surface, (Plane, CoonsSurface))):
        return None
    ends, arcs, curves = [], [], []
    for start, end, frame, curve in _sides(model, face):
        ends.append((start, end))
        arcs.append(frame)
        curves.append(curve)
    corners = [point for pair in ends for point in pair] + [point for curve in curves if curve is not None for point in curve[1]]
    if isinstance(face.surface, CoonsSurface) and face.surface.has_boundaries:
        corners += [*face.surface.bottom, *face.surface.right, *face.surface.top, *face.surface.left]
    corners += [frame.center + frame.radius * (math.cos(turn) * frame.e1 + math.sin(turn) * frame.e2)
                for frame in arcs if frame is not None for turn in (frame.sweep / 3, frame.sweep * 2 / 3)]
    corners = np.array(corners)
    origin = corners.mean(axis=0)
    axes = np.linalg.svd(corners - origin, full_matrices=False)[2]
    if np.abs((corners - origin) @ axes[2]).max() > model.tolerance.length:
        return None
    return FlatPlate(origin, axes, ends, arcs, model.tolerance.length, curves)


def _stations(model, side):
    """Parameters along a curve, the points there, and the curve: steps of the parameter, of each part of a spline, and no
    long ones."""
    curve = side.curve
    if isinstance(curve, Spline):
        controls = np.array([model.vertex_position(vertex) for vertex in (side.start, *curve.control_vertices, side.end)], dtype=float)

    def sample(places):
        return np.asarray(sample_spline(controls, places) if isinstance(curve, Spline) else curve.evaluate(places), dtype=float)

    breaks = np.array([0.0, *getattr(curve, "breakpoints", tuple)(), 1.0])
    breaks = np.unique(breaks[(breaks >= 0.0) & (breaks <= 1.0)])
    parts = [np.linspace(low, high, 17) for low, high in zip(breaks, breaks[1:])]
    stations = np.unique(np.concatenate([np.linspace(0.0, 1.0, CURVE_POINTS), *parts]))
    for _ in range(12):
        points = sample(stations)
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        long = np.flatnonzero(steps > 4.0 * steps.sum() / CURVE_POINTS)
        if not len(long):
            break
        stations = np.unique(np.concatenate([stations, (stations[long] + stations[long + 1]) / 2]))
    return stations, sample(stations), sample


def _sides(model, face):
    """The sides of a face: their ends, the frame of an arc, and the :func:`_stations` of a side that is neither straight nor an arc."""
    for use in (use for loop in (face.loop, *face.holes) for use in loop):
        side = model.edges[use.edge]
        yield (*(np.asarray(model.vertex_position(vertex), dtype=float) for vertex in (side.start, side.end)),
               model.arc_frame(side.id) if isinstance(side.curve, Arc) else None,
               None if isinstance(side.curve, (Straight, LineRange, Arc)) else _stations(model, side))


class CurvedPlate:
    """A face on any surface: its distance as ``project_to_face_many`` gives it, but never more than that from its sides.

    That projection goes along the plane of the profile of an extruded wall, which is not the nearest place beyond its end or
    where it slants; the foot is looked for there. What ``project_to_face_many`` refuses is refused. On a
    cylinder or cone the nearest place is the foot of the perpendicular or on a side: where the foot is outside the range
    of angle and height of the sides, or that range is the face, nothing is projected, which would take much longer."""

    def __init__(self, model, face_id):
        self._model, self._face, face = model, face_id, model.faces[face_id]
        model._require_ordinary_trims(face, "the distance from the face")
        self._surface, self._sides, self._range = face.surface, list(_sides(model, face)), None
        if isinstance(face.surface, (Cylinder, Cone)):
            loops = [[(freeze_edge(model, use.edge), use.forward) for use in loop] for loop in (face.loop, *face.holes)]
            # Only where the sides enclose the face: a cone with one rim goes on to its tip.
            if (all(curve is None for *_side, curve in self._sides)
                    and beyond_edges(face.surface, loops, model.tolerance.length, boxed=False) is None):
                self._range = self._angles_and_heights(face)

    def _angles_and_heights(self, face):
        """``(low, high, low, high, whole)`` of the outline, which must be of rings and rulings; ``whole``: the face is all of it."""
        axis = self._surface.axis
        small, places = self._model.tolerance.length, []
        for use, (start, end, frame, _curve) in zip(face.loop, self._sides):
            if not use.forward:
                start, end = end, start
            heights, angles = self._chart(np.array([start, end]))[:2]
            if frame is None:
                turn = math.remainder(angles[1] - angles[0], math.tau)
            else:
                off = frame.center - self._surface.origin
                if max(abs(frame.e1 @ axis), abs(frame.e2 @ axis)) > 1.0e-9 or np.linalg.norm(off - off @ axis * axis) > small:
                    return None
                turn = math.copysign(frame.sweep, frame.sweep * (np.cross(frame.e1, frame.e2) @ axis) * (1 if use.forward else -1))
            angle = angles[0] if not places else places[-1][1]
            places.append((angle, angle + turn, *heights))
        angles, heights = np.array(places)[:, :2], np.array(places)[:, 2:]
        low, high, bottom, top = angles.min(), angles.max(), heights.min(), heights.max()
        size = small / max(self._surface.radius if isinstance(self._surface, Cylinder) else max(self._surface.radius_start, self._surface.radius_end), small)
        if abs(places[-1][1] - places[0][0]) > 1.0e-9 or np.any((np.ptp(angles, axis=1) > size) & (np.ptp(heights, axis=1) > small)):
            return None
        # All of it, when each side runs along one of its four borders and they are met once: no step, no opening.
        on_border = [(max(abs(a - border), abs(b - border)) <= size) or (max(abs(c - level), abs(d - level)) <= small)
                     for a, b, c, d in places for border, level in ((low, bottom), (high, top))]
        whole = (not face.holes and all(one or other for one, other in zip(on_border[::2], on_border[1::2]))
                 and high - low < math.tau - 1.0e-9
                 and abs(np.abs(np.diff(angles, axis=1)).sum() - 2 * (high - low)) <= 1.0e-9
                 and abs(np.abs(np.diff(heights, axis=1)).sum() - 2 * (top - bottom)) <= len(places) * small)
        return low, high, bottom, top, whole

    def _chart(self, points):
        """The heights and angles of the feet of the perpendiculars onto the cylinder or cone, the feet, and their distances."""
        surface = self._surface
        relative = points - surface.origin
        heights, other = relative @ surface.axis, np.cross(surface.axis, surface.radial_direction)
        x, y = relative @ surface.radial_direction, relative @ other
        first, slope = ((surface.radius, 0.0) if isinstance(surface, Cylinder)
                        else (surface.radius_start, (surface.radius_end - surface.radius_start) / surface.height))
        out, angles = np.hypot(x, y), np.arctan2(y, x)
        feet = ((out - first) * slope + heights) / (1.0 + slope ** 2)
        radii = first + slope * feet
        places = (surface.origin + feet[:, None] * surface.axis
                  + radii[:, None] * (np.cos(angles)[:, None] * surface.radial_direction + np.sin(angles)[:, None] * other))
        return feet, angles, places, np.abs(out - first - slope * heights) / math.hypot(1.0, slope), radii

    def _known(self, points):
        """The nearest points and distances, and which of them are not decided: those are the nearest on a side."""
        best, away = np.zeros((len(points), 3)), np.full(len(points), np.inf)
        for start, end, frame, curve in self._sides if len(points) else ():
            arc = None if frame is None else (frame.center, frame.radius, frame.e1, frame.e2, frame.sweep, ())
            found = _on_side(points, start, end, arc) if curve is None else _on_curve(points, *curve)[0]
            distance = np.linalg.norm(found - points, axis=1)
            nearer = distance < away
            best[nearer], away[nearer] = found[nearer], distance[nearer]
        if self._range is None or not len(points):
            return best, away, np.ones(len(points), dtype=bool)
        low, high, bottom, top, whole = self._range
        heights, angles, feet, distance, radii = self._chart(points)
        inside = (bottom <= heights) & (heights <= top) & ((angles - low) % math.tau <= high - low) & (radii > 0)
        if whole:
            best[inside], away[inside] = feet[inside], distance[inside]
        return best, away, inside & (not whole)

    def at_least(self, points):
        """Distances that points have at least, at once; zero where nothing is known."""
        points, surface = np.asarray(points, dtype=float).reshape(-1, 3), self._surface
        if isinstance(surface, Plane):
            return np.abs((points - surface.origin) @ surface.normal)
        if not isinstance(surface, (Cylinder, Cone)):
            return np.zeros(len(points))
        _best, away, open_ = self._known(points)
        return np.where(open_, self._chart(points)[3], away)

    def nearest(self, points):
        """The nearest points of the face to ``points``, and the distances."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise GeometryError("the points must be finite")
        best, away, open_ = self._known(points)
        rest = np.flatnonzero(open_)
        if len(rest):
            found, uv, distance = self._model.project_to_face_many(self._face, points[rest])
            if isinstance(self._surface, ExtrudedSurface):
                found, distance = self._square(points[rest], found, uv, distance)
            nearer = distance < away[rest]
            best[rest[nearer]], away[rest[nearer]] = found[nearer], distance[nearer]
        return best, away


    def _square(self, points, found, uv, distance):
        """The feet on a wall that is extruded at a slant: its projection goes along the plane of the profile, not square to
        the wall. The place in the tangent plane that is square below a point is projected, until that is no nearer."""
        surface = self._surface
        if abs(surface.profile_rate) >= (1.0 - 1.0e-12) * np.linalg.norm(surface.vector):
            return found, distance
        for _ in range(50):
            normals = self._model.face_normal_many(self._face, uv)
            aside = points - found - ((points - found) * normals).sum(axis=1)[:, None] * normals
            if np.linalg.norm(aside, axis=1).max() <= self._model.tolerance.length:
                break
            other, other_uv, _distance = self._model.project_to_face_many(self._face, found + aside)
            away = np.linalg.norm(other - points, axis=1)
            nearer = away < distance
            if not nearer.any():
                break
            found, uv, distance = (np.where(nearer.reshape(-1, *[1] * (old.ndim - 1)), new, old)
                                   for new, old in ((other, found), (other_uv, uv), (away, distance)))
        return found, distance


def _on_curve(places, stations, points, sample, inside=False):
    """The nearest points of a curve, and with ``inside`` whether a place in the plane is between it and its chords.

    The nearest chord and its two neighbours are divided again and again; each time the places between the chord and its
    parts are those that a count of crossings of both finds, so that a place is judged by the finest of them. The same with
    the nearest chord elsewhere: the other branch of a notch can be nearer than its chord."""
    rows, last = np.arange(len(places)), len(stations) - 1
    a, way = points[:-1], np.diff(points, axis=0)
    apart = np.linalg.norm(_on_chords(places[:, None], a[None], way[None]) - places[:, None], axis=2)
    first = np.argmin(apart, axis=1)
    apart[np.abs(np.arange(last) - first[:, None]) < 3] = np.inf
    between, shares, answers = np.zeros(len(places), dtype=bool), np.linspace(0.0, 1.0, 9), []
    for cell in (first, np.argmin(apart, axis=1)):
        cells = stations[np.clip(cell[:, None] + np.arange(-1, 3), 0, last)]
        for _ in range(6):
            at = cells[:, :-1, None] * (1.0 - shares) + cells[:, 1:, None] * shares
            found = sample(at.ravel()).reshape(len(places), 3, 9, -1)
            a, b = found[:, :, :-1].reshape(len(places), 24, -1), found[:, :, 1:].reshape(len(places), 24, -1)
            if inside:
                between ^= _crossed(places[:, None], found[:, :, 0], found[:, :, -1]).sum(axis=1) % 2 == 1
                between ^= _crossed(places[:, None], a, b).sum(axis=1) % 2 == 1
            near = _on_chords(places[:, None], a, b - a)
            cell = np.argmin(np.linalg.norm(near - places[:, None], axis=2), axis=1)
            cuts = np.concatenate([at[:, :, :-1].reshape(-1, 24), at[:, -1:, -1]], axis=1)
            cells = np.take_along_axis(cuts, np.clip(cell[:, None] + np.arange(-1, 3), 0, 24), axis=1)
        answers.append(near[rows, cell])
    nearer = np.linalg.norm(answers[1] - places, axis=1) < np.linalg.norm(answers[0] - places, axis=1)
    return np.where(nearer[:, None], answers[1], answers[0]), between


def _on_chords(places, a, way):
    size = (way ** 2).sum(axis=-1)
    along = np.clip(((places - a) * way).sum(axis=-1) / np.where(size > 0, size, 1.0), 0.0, 1.0)
    return a + along[..., None] * way


def _crossed(places, a, b):
    """Whether the ray from a place in the direction x crosses the lines from ``a`` to ``b``."""
    y = places[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[..., 0] + (y - a[..., 1]) * (b[..., 0] - a[..., 0]) / (b[..., 1] - a[..., 1])
    return ((a[..., 1] > y) != (b[..., 1] > y)) & (places[..., 0] < at)


def _on_side(places, a, b, arc):
    """The nearest points of one side that is straight or an arc."""
    if arc is None:
        way = b - a
        along = np.clip((places - a) @ way / (way @ way), 0.0, 1.0)
        return a + along[:, None] * way
    center, radius, e1, e2, sweep, _pieces = arc
    x, y = (places - center) @ e1, (places - center) @ e2
    size = np.hypot(x, y)
    turn = np.arctan2(y, x) * math.copysign(1.0, sweep) % math.tau
    with np.errstate(divide="ignore", invalid="ignore"):
        on_arc = center + (x[:, None] * e1 + y[:, None] * e2) * (radius / size)[:, None]
    nearer = np.linalg.norm(places - a, axis=1) <= np.linalg.norm(places - b, axis=1)
    return np.where(((turn <= abs(sweep)) & (size > 0))[:, None], on_arc, np.where(nearer[:, None], a, b))


class FlatPlate:
    """The region of a flat plate: inside its outline and outside its openings, with their sides."""

    def __init__(self, origin, axes, ends, arcs, tolerance, curves=()):
        self.origin, self.axes, self.tolerance = origin, axes, tolerance
        self._sides, self._curves = [], []
        for (start, end), frame, curve in zip(ends, arcs, curves or [None] * len(ends)):
            if curve is not None:
                self._curves.append((curve[0], self._flat(curve[1]), lambda places, sample=curve[2]: self._flat(sample(places))))
                continue
            a, b = self._flat(start), self._flat(end)
            if frame is None:
                self._sides.append((a, b, None))
                continue
            center, e1, e2 = self._flat(frame.center), axes[:2] @ frame.e1, axes[:2] @ frame.e2
            # The arc in pieces that go only up or only down, for the count of crossings in ``_inside``.
            top = math.atan2(e2[1], e1[1])
            low, high = sorted((0.0, frame.sweep))
            turns = sorted({top + k * math.pi for k in range(-4, 5) if low < top + k * math.pi < high})
            turns = [0.0, *(turns if frame.sweep > 0 else turns[::-1]), frame.sweep]
            heights = [a[1], *(center[1] + frame.radius * (math.cos(t) * e1[1] + math.sin(t) * e2[1]) for t in turns[1:-1]), b[1]]
            pieces = [(y1, y2, math.copysign(1.0, math.cos((t1 + t2) / 2) * e1[0] + math.sin((t1 + t2) / 2) * e2[0]))
                      for y1, y2, t1, t2 in zip(heights, heights[1:], turns, turns[1:])]
            self._sides.append((a, b, (center, frame.radius, e1, e2, frame.sweep, pieces)))

    def _flat(self, point):
        return (np.asarray(point, dtype=float) - self.origin) @ self.axes[:2].T

    def _inside(self, places):
        x, y = places.T
        inside = np.zeros(len(places), dtype=bool)
        for a, b, arc in self._sides:
            if arc is None:
                crosses = (a[1] > y) != (b[1] > y)
                with np.errstate(divide="ignore", invalid="ignore"):
                    at = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                inside ^= crosses & (x < at)
                continue
            center, radius, _e1, _e2, _sweep, pieces = arc
            half = np.sqrt(np.maximum(radius ** 2 - (y - center[1]) ** 2, 0.0))
            for low, high, side in pieces:
                inside ^= ((low > y) != (high > y)) & (x < center[0] + side * half)
        for _stations, points, _sample in self._curves:
            inside ^= _crossed(places[:, None], points[:-1], points[1:]).sum(axis=1) % 2 == 1
        return inside

    @property
    def exact(self):
        """Whether all sides are straight or arcs."""
        return not self._curves

    def nearest(self, points):
        """The nearest points of the plate to ``points``, and the distances."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise GeometryError("the points must be finite")
        relative = points - self.origin
        places, heights = relative @ self.axes[:2].T, relative @ self.axes[2]
        inside, on_curves = self._inside(places), []
        for curve in self._curves if len(places) else ():
            found, between = _on_curve(places, *curve, inside=True)
            on_curves.append(found)
            inside ^= between
        best, away = places.copy(), np.where(inside, 0.0, np.inf)
        rest = np.flatnonzero(~inside)
        for found in (*(_on_side(places[rest], *side) for side in self._sides if len(rest)), *(found[rest] for found in on_curves)):
            distance = np.linalg.norm(found - places[rest], axis=1)
            nearer = distance < away[rest]
            best[rest[nearer]], away[rest[nearer]] = found[nearer], distance[nearer]
        return self.origin + best @ self.axes[:2], np.hypot(heights, away)

    def first_contact(self, start, end):
        """The length along the line from ``start`` to ``end`` at which it first is on the plate, within the length
        tolerance of the model; or None. For a plate with straight sides and arcs only."""
        if self._curves:
            raise GeometryError("the first contact needs straight sides and arcs")
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        length = float(np.linalg.norm(end - start))
        if not length:
            return 0.0 if self.nearest(start)[1][0] <= self.tolerance else None
        way = (end - start) / length
        a, flat_way = self._flat(start), self.axes[:2] @ way
        # It comes onto the plate where it goes through the plane, or in the plane where it crosses or touches a side.
        places = [0.0, length]
        with np.errstate(divide="ignore", invalid="ignore"):
            places.append(float(np.divide((self.origin - start) @ self.axes[2], way @ self.axes[2])))
            size = flat_way @ flat_way
            for b, c, arc in self._sides:
                places += [float(np.divide((point - a) @ flat_way, size)) for point in (b, c)]
                if arc is None:
                    side = c - b
                    places.append(float(np.divide((b[0] - a[0]) * side[1] - (b[1] - a[1]) * side[0],
                                                  flat_way[0] * side[1] - flat_way[1] * side[0])))
                    continue
                center, radius = arc[:2]
                middle = float(np.divide((center - a) @ flat_way, size))
                off = np.linalg.norm(a + middle * flat_way - center)
                # Rounding divides the one place where a line touches the circle into two that are far apart.
                inside = radius - off > 1.0e-14 * (radius + np.linalg.norm(center - a) + abs(middle))
                half = float(np.divide(math.sqrt(radius ** 2 - off ** 2), math.sqrt(size))) if inside else 0.0
                places += [middle, middle - half, middle + half]
        places = np.array(sorted(place for place in places if 0.0 <= place <= length))
        on_plate = np.flatnonzero(self.nearest(start + places[:, None] * way)[1] <= self.tolerance)
        return float(places[on_plate[0]]) if len(on_plate) else None
