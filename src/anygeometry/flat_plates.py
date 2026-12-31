"""How far points are from a flat plate, and where a straight line first comes onto it. Read-only.

:func:`flat_plate` gives a :class:`FlatPlate` for a face in one plane, whether or not it has a stored plane. The outline
itself is measured, not a polygon in it and not the parameters of the face, so an arc counts as an arc, a notch is a
notch, and the stored axes need not cover the plate. Straight sides and arcs are exact; other curves are read in
``CURVE_POINTS`` steps, and those again in finer ones at the place that is nearest.
``GeometryModel.project_to_face_many`` takes any face, but divides arcs into chords and needs parameters."""
from __future__ import annotations

import math

import numpy as np

from .curves import Arc, Straight
from .errors import GeometryError
from .surfaces import CoonsSurface, Plane

__all__ = ["CURVE_POINTS", "FlatPlate", "flat_plate"]

CURVE_POINTS = 257


def flat_plate(model, face_id):
    """The :class:`FlatPlate` of a face as the model is now, or None where it is not flat."""
    face = model.faces[face_id]
    model._require_ordinary_trims(face, "the distance from the face")
    # A surface of its own can leave the plane of its outline; one that is made from the outline cannot.
    if not (face.surface is None or isinstance(face.surface, Plane)
            or isinstance(face.surface, CoonsSurface) and not face.surface.has_boundaries):
        return None
    sides = [model.edges[use.edge] for loop in (face.loop, *face.holes) for use in loop]
    ends = [tuple(np.asarray(model.vertex_position(vertex), dtype=float) for vertex in (side.start, side.end)) for side in sides]
    arcs = [model.arc_frame(side.id) if isinstance(side.curve, Arc) else None for side in sides]
    curves = [None if isinstance(side.curve, (Straight, Arc)) else
              np.asarray(model.sample_edge(side.id, np.linspace(0.0, 1.0, CURVE_POINTS)), dtype=float) for side in sides]
    corners = [point for pair in ends for point in pair] + [point for curve in curves if curve is not None for point in curve]
    corners += [frame.center + frame.radius * (math.cos(turn) * frame.e1 + math.sin(turn) * frame.e2)
                for frame in arcs if frame is not None for turn in (frame.sweep / 3, frame.sweep * 2 / 3)]
    corners = np.array(corners)
    origin = corners.mean(axis=0)
    axes = np.linalg.svd(corners - origin, full_matrices=False)[2]
    if np.abs((corners - origin) @ axes[2]).max() > model.tolerance.length:
        return None
    return FlatPlate(origin, axes, ends, arcs, model.tolerance.length,
                     [None if curve is None else (curve, lambda places, edge=side.id: model.sample_edge(edge, places))
                      for side, curve in zip(sides, curves)])


class FlatPlate:
    """The region of a flat plate: inside its outline and outside its openings, with their sides."""

    def __init__(self, origin, axes, ends, arcs, tolerance, curves=()):
        self.origin, self.axes, self.tolerance = origin, axes, tolerance
        self._sides, self._curves = [], []
        for (start, end), frame, curve in zip(ends, arcs, curves or [None] * len(ends)):
            if curve is not None:
                self._curves.append((self._flat(curve[0]), curve[1]))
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
        for points, _sample in self._curves:
            a, b = points[:-1], points[1:]
            crosses = (a[:, 1] > y[:, None]) != (b[:, 1] > y[:, None])
            with np.errstate(divide="ignore", invalid="ignore"):
                at = a[:, 0] + (y[:, None] - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
            inside ^= (crosses & (x[:, None] < at)).sum(axis=1) % 2 == 1
        return inside

    @staticmethod
    def _on_chords(places, points):
        """For each place its nearest chord of its own row of ``points``, how far along, and the nearest point."""
        a, way = points[:, :-1], np.diff(points, axis=1)
        size = (way ** 2).sum(axis=2)
        along = np.clip(((places[:, None] - a) * way).sum(axis=2) / np.where(size > 0, size, 1.0), 0.0, 1.0)
        near = a + along[..., None] * way
        chord = np.argmin(np.linalg.norm(near - places[:, None], axis=2), axis=1)
        rows = np.arange(len(places))
        return chord, along[rows, chord], near[rows, chord], way[rows, chord]

    def _on_curve(self, places, points, sample):
        """The nearest points of a side that is another curve, and whether a place is between it and its chord."""
        steps = len(points) - 1
        chord, along, near, way = self._on_chords(places, np.broadcast_to(points, (len(places), *points.shape)))
        low, high = np.maximum(chord - 1, 0) / steps, np.minimum(chord + 2, steps) / steps
        for _ in range(5):
            at = low[:, None] + (high - low)[:, None] * np.linspace(0.0, 1.0, 13)
            finer = self._flat(np.asarray(sample(at.ravel()), dtype=float)).reshape(len(places), 13, 2)
            chord, along, near, way = self._on_chords(places, finer)
            rows = np.arange(len(places))
            place = at[rows, chord] + along * (at[rows, chord + 1] - at[rows, chord])
            low, high = at[rows, np.maximum(chord - 1, 0)], at[rows, np.minimum(chord + 2, 12)]
        piece = np.minimum((place * steps).astype(int), steps - 1)
        coarse, off, side = points[piece + 1] - points[piece], places - points[piece], places - near
        return near, ((coarse[:, 0] * off[:, 1] > coarse[:, 1] * off[:, 0]) != (way[:, 0] * side[:, 1] > way[:, 1] * side[:, 0])) & (
            np.linalg.norm(side, axis=1) <= np.linalg.norm(coarse, axis=1))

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
        for points, sample in self._curves if len(places) else ():
            found, between = self._on_curve(places, points, sample)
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
                half = float(np.divide(math.sqrt(max(radius ** 2 - off ** 2, 0.0)), math.sqrt(size))) if off == off else math.nan
                places += [middle, middle - half, middle + half]
        places = np.array(sorted(place for place in places if 0.0 <= place <= length))
        on_plate = np.flatnonzero(self.nearest(start + places[:, None] * way)[1] <= self.tolerance)
        return float(places[on_plate[0]]) if len(on_plate) else None
