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
    sides = _sides(model, face)
    # A surface of its own can leave the plane of its outline; one that is made from the outline, or from curves in the plane, cannot.
    if not (face.surface is None or isinstance(face.surface, (Plane, CoonsSurface))):
        return None
    ends, arcs, curves = [], [], []
    for start, end, frame, curve in sides:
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


def _sides(model, face):
    """The sides of a face: their ends, the frame of an arc, and the :func:`_stations` of a side that is neither straight nor an arc."""
    model._require_ordinary_trims(face, "the distance from the face")
    sides = []
    for side in (model.edges[use.edge] for loop in (face.loop, *face.holes) for use in loop):
        curve, stations = side.curve, None
        ends = [np.asarray(model.vertex_position(vertex), dtype=float) for vertex in (side.start, side.end)]
        if isinstance(curve, Spline):
            controls = np.array([ends[0], *(model.vertex_position(vertex) for vertex in curve.control_vertices), ends[1]], dtype=float)
            stations = _stations(lambda places, controls=controls: sample_spline(controls, places))
        elif not isinstance(curve, (Straight, LineRange, Arc)):
            stations = _stations(curve.evaluate, getattr(curve, "breakpoints", tuple)())
        sides.append((*ends, model.arc_frame(side.id) if isinstance(curve, Arc) else None, stations))
    return sides


def _stations(sample, breaks=()):
    """Parameters along a curve, the points there, and the curve: steps of the parameter, of each part of a spline, and no
    long ones."""
    breaks = np.array([0.0, *breaks, 1.0])
    breaks = np.unique(breaks[(breaks >= 0.0) & (breaks <= 1.0)])
    parts = [np.linspace(low, high, 17) for low, high in zip(breaks, breaks[1:])]
    stations = np.unique(np.concatenate([np.linspace(0.0, 1.0, CURVE_POINTS), *parts]))
    for _ in range(12):
        points = np.asarray(sample(stations), dtype=float)
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        long = np.flatnonzero(steps > 4.0 * steps.sum() / CURVE_POINTS)
        if not len(long):
            break
        stations = np.unique(np.concatenate([stations, (stations[long] + stations[long + 1]) / 2]))
    return stations, np.asarray(sample(stations), dtype=float), sample


class CurvedPlate:
    """A face on any surface: its distance as ``project_to_face_many`` gives it, but never more than that from its sides.

    On a cylinder, a cone and an extruded wall the nearest place is the foot of the perpendicular or on a side. That
    projection takes long there, and on an extruded wall it is no perpendicular. So the foot is calculated, and where the
    range of the sides says whether it is on the face nothing is projected. What the projection refuses is refused."""

    def __init__(self, model, face_id):
        self._model, self._face, face = model, face_id, model.faces[face_id]
        self._sides, self._surface, self._range = _sides(model, face), face.surface, None
        if isinstance(face.surface, (Cylinder, Cone)):
            loops = [[(freeze_edge(model, use.edge), use.forward) for use in loop] for loop in (face.loop, *face.holes)]
            # Only where the sides enclose the face: a cone with one rim goes on to its tip.
            if (all(curve is None for *_side, curve in self._sides)
                    and beyond_edges(face.surface, loops, model.tolerance.length, boxed=False) is None):
                self._range = self._range_of(face, self._rings_and_rulings(face))
        elif isinstance(face.surface, ExtrudedSurface):
            wall, self._way = face.surface, np.asarray(face.surface.vector, dtype=float)
            along = self._way / np.linalg.norm(self._way)

            def seen(places):
                """The profile as it is seen along the extrusion, where the wall is a curve."""
                points = np.asarray(wall.directrix.point(wall.u_range[0] + np.asarray(places) * (wall.u_range[1] - wall.u_range[0])), dtype=float)
                return points - (points @ along)[:, None] * along

            self._profile = _stations(seen)
            self._range = self._range_of(face, self._profiles_and_rulings(face))
            corners = [point for start, end, _frame, curve in self._sides for point in ((start, end) if curve is None else curve[1])]
            if np.abs(wall.local_uv_many(np.array(corners)) - .5).max() > .5 + 1.0e-9:
                self._profile = self._range = None                 # an outline that goes past the stored wall

    def _range_of(self, face, sides):
        """``(low, high, low, high, whole)`` of the outer sides, each with ``(from, to, from, to)``; ``whole``: the face is all of it.
        None where a side is neither along the one nor the other parameter, or they do not close."""
        if sides is None:
            return None
        places, sizes = sides
        first, second = np.array(places)[:, :2], np.array(places)[:, 2:]
        low, high, bottom, top = first.min(), first.max(), second.min(), second.max()
        if np.any((np.ptp(first, axis=1) > sizes[0]) & (np.ptp(second, axis=1) > sizes[1])) or abs(first[-1, 1] - first[0, 0]) > sizes[0]:
            return None
        # All of it, when each side runs along one of its four borders and they are met once: no step, no opening.
        on_border = [(np.abs(first - border).max(axis=1) <= sizes[0]) | (np.abs(second - level).max(axis=1) <= sizes[1])
                     for border, level in ((low, bottom), (high, top))]
        whole = (not face.holes and (on_border[0] | on_border[1]).all()
                 and abs(np.abs(np.diff(first, axis=1)).sum() - 2 * (high - low)) <= len(places) * sizes[0]
                 and abs(np.abs(np.diff(second, axis=1)).sum() - 2 * (top - bottom)) <= len(places) * sizes[1])
        return low, high, bottom, top, bool(whole)

    def _rings_and_rulings(self, face):
        """Angles and heights of the outer sides of a cylinder or cone, and how near two of each are the same."""
        axis, small, places = self._surface.axis, self._model.tolerance.length, []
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
        radius = self._surface.radius if isinstance(self._surface, Cylinder) else max(self._surface.radius_start, self._surface.radius_end)
        return places, (small / max(radius, small), small)

    def _profiles_and_rulings(self, face):
        """The same of an extruded wall: the shares of its profile and of its vector."""
        wall, small, places = self._surface, self._model.tolerance.length, []
        sizes = small / np.linalg.norm(np.diff(self._profile[1], axis=0), axis=1).sum(), small / np.linalg.norm(self._way)
        if np.linalg.norm(self._profile[1][0] - self._profile[1][-1]) <= small:
            return None                                            # it goes round: its start is its end
        for use, (start, end, frame, curve) in zip(face.loop, self._sides):
            points = np.array([start, end]) if curve is None else curve[1][::16]
            if frame is not None:
                turns = np.linspace(0.0, frame.sweep, 17)[:, None]
                points = frame.center + frame.radius * (np.cos(turns) * frame.e1 + np.sin(turns) * frame.e2)
            shares = np.asarray(wall.local_uv_many(points), dtype=float)
            straight = np.ptp(shares, axis=0) <= sizes
            if not straight.any() or np.linalg.norm(wall.evaluate_many(shares) - points, axis=1).max() > small:
                return None
            shares = shares[[0, -1]] if use.forward else shares[[-1, 0]]
            places.append((*shares[:, 0], *shares[:, 1]))
        return places, sizes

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

    def _wall_feet(self, points, low, high):
        """The nearest places of an extruded wall between two shares of its vector: feet, distances, and which are there."""
        wall, (stations, seen, sample) = self._surface, self._profile
        size = np.linalg.norm(self._way)
        along = self._way / size
        across = points - (points @ along)[:, None] * along
        profile = np.asarray(wall.evaluate_many(np.column_stack([stations, np.zeros(len(stations))])), dtype=float)
        length = wall.v_range[1] - wall.v_range[0]
        # The share of the vector that is square to a point, at each place of the profile.
        shares = ((points @ along)[:, None] - profile @ along) / size / length
        fits = (np.minimum(shares[:, :-1], shares[:, 1:]) <= high) & (np.maximum(shares[:, :-1], shares[:, 1:]) >= low)
        at = _on_curve(across, stations, seen, sample, allowed=fits)[2]
        profile = np.asarray(wall.evaluate_many(np.column_stack([at, np.zeros(len(at))])), dtype=float)
        shares = ((points - profile) @ along) / size / length
        feet = np.asarray(wall.evaluate_many(np.column_stack([at, shares])), dtype=float)
        return feet, np.linalg.norm(feet - points, axis=1), (low <= shares) & (shares <= high), at

    def _known(self, points):
        """The nearest points and distances, and which of them are not decided: those are the nearest on a side."""
        best, away = np.zeros((len(points), 3)), np.full(len(points), np.inf)
        for start, end, frame, curve in self._sides if len(points) else ():
            arc = None if frame is None else (frame.center, frame.radius, frame.e1, frame.e2, frame.sweep, ())
            found = _on_side(points, start, end, arc) if curve is None else _on_curve(points, *curve)[0]
            _take(best, away, np.arange(len(points)), found, points)
        if not len(points) or self._range is None:
            return best, away, np.ones(len(points), dtype=bool)
        low, high, bottom, top, whole = self._range
        if isinstance(self._surface, ExtrudedSurface):
            feet, _distance, inside, at = self._wall_feet(points, bottom, top)
            inside &= (low <= at) & (at <= high)
        else:
            heights, angles, feet, _distance, radii = self._chart(points)
            inside = (bottom <= heights) & (heights <= top) & ((angles - low) % math.tau <= high - low) & (radii > 0)
        if whole:
            _take(best, away, np.flatnonzero(inside), feet[inside], points)
        return best, away, inside & (not whole)

    def at_least(self, points):
        """Distances that points have at least, at once; zero where nothing is known."""
        points, surface = np.asarray(points, dtype=float).reshape(-1, 3), self._surface
        if isinstance(surface, Plane):
            return np.abs((points - surface.origin) @ surface.normal)
        if isinstance(surface, ExtrudedSurface) and self._profile is None:
            return np.zeros(len(points))
        if isinstance(surface, ExtrudedSurface) and not (self._range and self._range[4]):
            return self._wall_feet(points, -np.inf, np.inf)[1]
        if not isinstance(surface, (Cylinder, Cone, ExtrudedSurface)):
            return np.zeros(len(points))
        _best, away, open_ = self._known(points)
        return np.where(open_, self._chart(points)[3], away) if open_.any() else away

    def nearest(self, points):
        """The nearest points of the face to ``points``, and the distances."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise GeometryError("the points must be finite")
        best, away, open_ = self._known(points)
        rest = np.flatnonzero(open_)
        if len(rest) and isinstance(self._surface, ExtrudedSurface) and self._profile is not None:
            feet, distance, inside, _at = self._wall_feet(points, 0.0, 1.0)
            rest = np.flatnonzero(inside & (distance < away))
            if len(rest):                                          # a foot counts where it is on the face
                on_face = self._model.project_to_face_many(self._face, feet[rest])[2] <= self._model.tolerance.length
                _take(best, away, rest[on_face], feet[rest[on_face]], points)
        elif len(rest):
            _take(best, away, rest, self._model.project_to_face_many(self._face, points[rest])[0], points)
        return best, away


def _take(best, away, rows, found, points):
    """Writes the places ``found`` for ``rows`` of ``points`` where they are nearer."""
    distance = np.linalg.norm(found - points[rows], axis=1)
    nearer = distance < away[rows]
    best[rows[nearer]], away[rows[nearer]] = found[nearer], distance[nearer]


def _on_curve(places, stations, points, sample, inside=False, allowed=None):
    """The nearest points of a curve; with ``inside`` whether a place in the plane is between it and its chords; and the
    parameters. ``allowed`` says for each place on which chords to look.

    The nearest chord and its two neighbours are divided again and again; each time the places between the chord and its
    parts are those that a count of crossings of both finds, so that a place is judged by the finest of them. The same with
    the nearest chord elsewhere: the other branch of a notch can be nearer than its chord."""
    rows, last = np.arange(len(places)), len(stations) - 1
    a, way = points[:-1], np.diff(points, axis=0)
    apart = np.linalg.norm(_on_chords(places[:, None], a[None], way[None]) - places[:, None], axis=2)
    if allowed is not None:
        apart[~allowed] = np.inf
    first = np.argmin(apart, axis=1)
    apart[np.abs(np.arange(last) - first[:, None]) < 3] = np.inf
    between, shares, answers = np.zeros(len(places), dtype=bool), np.linspace(0.0, 1.0, 9), []
    for cell in (first, np.argmin(apart, axis=1)):
        cells = stations[np.clip(cell[:, None] + np.arange(-1, 3), 0, last)]
        for _ in range(6):
            at = cells[:, :-1, None] * (1.0 - shares) + cells[:, 1:, None] * shares
            found = np.asarray(sample(at.ravel()), dtype=float).reshape(len(places), 3, 9, -1)
            a, b = found[:, :, :-1].reshape(len(places), 24, -1), found[:, :, 1:].reshape(len(places), 24, -1)
            if inside:
                between ^= _crossed(places[:, None], found[:, :, 0], found[:, :, -1]).sum(axis=1) % 2 == 1
                between ^= _crossed(places[:, None], a, b).sum(axis=1) % 2 == 1
            near = _on_chords(places[:, None], a, b - a)
            cell = np.argmin(np.linalg.norm(near - places[:, None], axis=2), axis=1)
            cuts = np.concatenate([at[:, :, :-1].reshape(-1, 24), at[:, -1:, -1]], axis=1)
            cells = np.take_along_axis(cuts, np.clip(cell[:, None] + np.arange(-1, 3), 0, 24), axis=1)
        size = np.linalg.norm(b[rows, cell] - a[rows, cell], axis=1)
        share = np.linalg.norm(near[rows, cell] - a[rows, cell], axis=1) / np.where(size > 0, size, 1.0)
        answers.append((near[rows, cell], cuts[rows, cell] + share * (cuts[rows, cell + 1] - cuts[rows, cell])))
    (first, at), (second, other) = answers
    nearer = np.linalg.norm(second - places, axis=1) < np.linalg.norm(first - places, axis=1)
    return np.where(nearer[:, None], second, first), between, np.where(nearer, other, at)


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
            found, between, _at = _on_curve(places, *curve, inside=True)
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
