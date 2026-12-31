"""How far points are from a flat plate, and where a straight line first comes onto it. Read-only.

:func:`flat_plate` gives a :class:`FlatPlate` for a face in one plane, whether or not it has a stored plane. The outline
itself is measured, not a polygon in it and not the parameters of the face, so an arc counts as an arc, a notch is a
notch, and the stored axes need not cover the plate. Straight sides and arcs are exact; other curves are read in
at least ``CURVE_POINTS`` places, and in finer steps where they are nearest.
``GeometryModel.project_to_face_many`` takes any face, but divides arcs into chords and needs parameters."""
from __future__ import annotations

import math

import numpy as np

from .curves import Arc, Spline, Straight, sample_spline
from .errors import GeometryError
from .surfaces import Cone, CoonsSurface, Cylinder, Plane

__all__ = ["CURVE_POINTS", "FlatPlate", "flat_plate", "support_distance"]

CURVE_POINTS = 257


def flat_plate(model, face_id):
    """The :class:`FlatPlate` of a face as the model is now, or None where it is not flat. A later edit does not change it."""
    face = model.faces[face_id]
    model._require_ordinary_trims(face, "the distance from the face")
    # A surface of its own can leave the plane of its outline; one that is made from the outline cannot.
    if not (face.surface is None or isinstance(face.surface, Plane)
            or isinstance(face.surface, CoonsSurface) and not face.surface.has_boundaries):
        return None
    sides = [model.edges[use.edge] for loop in (face.loop, *face.holes) for use in loop]
    ends = [tuple(np.asarray(model.vertex_position(vertex), dtype=float) for vertex in (side.start, side.end)) for side in sides]
    arcs = [model.arc_frame(side.id) if isinstance(side.curve, Arc) else None for side in sides]
    curves = [None if isinstance(side.curve, (Straight, Arc)) else _stations(model, side) for side in sides]
    corners = [point for pair in ends for point in pair] + [point for curve in curves if curve is not None for point in curve[1]]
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


def support_distance(model, face_id, points):
    """Distances that points at least have from a face, at once: from its ``Plane``, ``Cylinder`` or ``Cone`` without an end,
    and for the last two from the heights between which its outline lies, where that is of straight lines and arcs. Else None."""
    face = model.faces[face_id]
    model._require_ordinary_trims(face, "the distance from the face")
    points, surface = np.asarray(points, dtype=float).reshape(-1, 3), face.surface
    if isinstance(surface, Plane):
        return np.abs((points - surface.origin) @ surface.normal)
    if not isinstance(surface, (Cylinder, Cone)):
        return None
    heights = (points - surface.origin) @ surface.axis
    from_axis = np.linalg.norm(points - surface.origin - heights[:, None] * surface.axis, axis=1)
    # On a cylinder or cone no height has a highest or lowest point inside the face.
    lowest, highest = [], []
    for use in (use for loop in (face.loop, *face.holes) for use in loop):
        side = model.edges[use.edge]
        if isinstance(side.curve, Arc):
            frame = model.arc_frame(side.id)
            middle, half = (frame.center - surface.origin) @ surface.axis, frame.radius * math.hypot(frame.e1 @ surface.axis, frame.e2 @ surface.axis)
        elif isinstance(side.curve, Straight):
            low, high = ((np.asarray(model.vertex_position(vertex), dtype=float) - surface.origin) @ surface.axis for vertex in (side.start, side.end))
            middle, half = (low + high) / 2, abs(high - low) / 2
        else:
            middle, half = 0.0, math.inf
        lowest.append(middle - half)
        highest.append(middle + half)
    beyond = np.maximum(np.maximum(min(lowest) - heights, heights - max(highest)), 0.0)
    if isinstance(surface, Cylinder):
        return np.hypot(from_axis - surface.radius, beyond)
    slope = (surface.radius_end - surface.radius_start) / surface.height
    return np.maximum(np.abs(from_axis - surface.radius_start - slope * heights) / math.hypot(1.0, slope), beyond)


class FlatPlate:
    """The region of a flat plate: inside its outline and outside its openings, with their sides."""

    def __init__(self, origin, axes, ends, arcs, tolerance, curves=()):
        self.origin, self.axes, self.tolerance = origin, axes, tolerance
        self._sides, self._curves = [], []
        for (start, end), frame, curve in zip(ends, arcs, curves or [None] * len(ends)):
            if curve is not None:
                self._curves.append((curve[0], self._flat(curve[1]), curve[2]))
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
            inside ^= self._crossed(places[:, None], points[:-1], points[1:]).sum(axis=1) % 2 == 1
        return inside

    def _on_curve(self, places, stations, points, sample):
        """The nearest points of a side that is another curve, and whether a place is between it and its chords.

        The nearest chord and its two neighbours are divided again and again; each time the places between the chord and
        its parts are those that a count of crossings of both finds, so that a place is judged by the finest of them."""
        rows, last = np.arange(len(places)), len(stations) - 1
        a, way = points[:-1], np.diff(points, axis=0)
        cell = np.argmin(np.linalg.norm(self._on_chords(places[:, None], a[None], way[None]) - places[:, None], axis=2), axis=1)
        cells = stations[np.clip(cell[:, None] + np.arange(-1, 3), 0, last)]
        between, shares = np.zeros(len(places), dtype=bool), np.linspace(0.0, 1.0, 9)
        for _ in range(6):
            at = cells[:, :-1, None] * (1.0 - shares) + cells[:, 1:, None] * shares
            found = self._flat(np.asarray(sample(at.ravel()), dtype=float)).reshape(len(places), 3, 9, 2)
            between ^= self._crossed(places[:, None], found[:, :, 0], found[:, :, -1]).sum(axis=1) % 2 == 1
            a, b = found[:, :, :-1].reshape(-1, 24, 2), found[:, :, 1:].reshape(-1, 24, 2)
            between ^= self._crossed(places[:, None], a, b).sum(axis=1) % 2 == 1
            near = self._on_chords(places[:, None], a, b - a)
            cell = np.argmin(np.linalg.norm(near - places[:, None], axis=2), axis=1)
            stations = np.concatenate([at[:, :, :-1].reshape(-1, 24), at[:, -1:, -1]], axis=1)
            cells = np.take_along_axis(stations, np.clip(cell[:, None] + np.arange(-1, 3), 0, 24), axis=1)
        return near[rows, cell], between

    @staticmethod
    def _on_chords(places, a, way):
        size = (way ** 2).sum(axis=-1)
        along = np.clip(((places - a) * way).sum(axis=-1) / np.where(size > 0, size, 1.0), 0.0, 1.0)
        return a + along[..., None] * way

    @staticmethod
    def _crossed(places, a, b):
        """Whether the ray from a place in the direction x crosses the lines from ``a`` to ``b``."""
        y = places[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            at = a[..., 0] + (y - a[..., 1]) * (b[..., 0] - a[..., 0]) / (b[..., 1] - a[..., 1])
        return ((a[..., 1] > y) != (b[..., 1] > y)) & (places[..., 0] < at)

    @staticmethod
    def _on_side(places, a, b, arc):
        """The nearest points of one side."""
        if arc is None:
            way = b - a
            along = np.clip((places - a) @ way / (way @ way), 0.0, 1.0)
            return a + along[:, None] * way
        center, radius, e1, e2, sweep, _pieces = arc
        from_center = places - center
        size = np.linalg.norm(from_center, axis=1)
        turn = np.arctan2(from_center @ e2, from_center @ e1) * math.copysign(1.0, sweep) % math.tau
        with np.errstate(divide="ignore", invalid="ignore"):
            on_arc = center + from_center * (radius / size)[:, None]
        nearer = np.linalg.norm(places - a, axis=1) <= np.linalg.norm(places - b, axis=1)
        return np.where(((turn <= abs(sweep)) & (size > 0))[:, None], on_arc, np.where(nearer[:, None], a, b))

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
            found, between = self._on_curve(places, *curve)
            on_curves.append(found)
            inside ^= between
        best, away = places.copy(), np.where(inside, 0.0, np.inf)
        rest = np.flatnonzero(~inside)
        for found in (*(self._on_side(places[rest], *side) for side in self._sides if len(rest)), *(found[rest] for found in on_curves)):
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
