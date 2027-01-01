"""How far points are from a plate, and where a straight line first comes onto a flat one. Read-only.

:func:`flat_plate` gives a :class:`FlatPlate` for a face in one plane, whether or not it has a stored plane. The outline
itself is measured, not a polygon in it and not the parameters of the face, so an arc counts as an arc, a notch is a
notch, and the stored axes need not cover the plate. Straight sides and arcs are exact; other curves are read in
at least ``CURVE_POINTS`` places, and in finer steps where they are nearest.
``GeometryModel.project_to_face_many`` takes any face, but divides arcs into chords and needs parameters; for a face that is
not flat or on a cylinder, a cone or an extruded wall :class:`CurvedPlate` uses it."""
from __future__ import annotations

import itertools
import math

import numpy as np

from ._whole_face_reach import beyond_edges
from .arrangement_geometry import freeze_edge
from .curves import Arc, Spline, Straight, sample_spline
from .errors import GeometryError
from .line_ranges import LineRange
from .nurbs import NurbsSurface
from .surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface

__all__ = ["CURVE_POINTS", "CurvedPlate", "FlatPlate", "flat_plate"]

CURVE_POINTS = 257


def flat_plate(model, face_id):
    """The :class:`FlatPlate` of a face as the model is now, or None where it is not flat. A later edit does not change it."""
    face = model.faces[face_id]
    sides = _sides(model, face)
    # A surface of its own can leave the plane of its outline.
    made_from = [_made_from(surface) for surface in (face.surface, face.parameterization)]
    if None in made_from:
        return None
    ends, arcs, curves = [], [], []
    for start, end, frame, curve in sides:
        ends.append((start, end))
        arcs.append(frame)
        curves.append(curve)
    corners = [point for pair in ends for point in pair] + [point for curve in curves if curve is not None for point in curve[1]]
    corners += [point for points in made_from for point in points]
    corners += [frame.center + frame.radius * (math.cos(turn) * frame.e1 + math.sin(turn) * frame.e2)
                for frame in arcs if frame is not None for turn in (frame.sweep / 3, frame.sweep * 2 / 3)]
    corners = np.array(corners)
    origin = corners.mean(axis=0)
    axes = np.linalg.svd(corners - origin, full_matrices=False)[2]
    if np.abs((corners - origin) @ axes[2]).max() > model.tolerance.length:
        return None
    return FlatPlate(origin, axes, ends, arcs, model.tolerance.length, curves)


def _made_from(surface):
    """Points of a surface that are in one plane only if all of it is; none for one made from the outline; None if it is never flat."""
    if surface is None or isinstance(surface, Plane) or isinstance(surface, CoonsSurface) and not surface.has_boundaries:
        return []
    if isinstance(surface, CoonsSurface):
        return [*surface.bottom, *surface.right, *surface.top, *surface.left]
    if isinstance(surface, RuledSurface):
        return [*surface.first_boundary, *surface.second_boundary]
    if isinstance(surface, NurbsSurface):
        return [point for row in surface.controls for point in row]
    return None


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
    stations = np.linspace(0.0, 1.0, CURVE_POINTS)
    if len(breaks):
        breaks = np.array([0.0, *breaks, 1.0])
        breaks = np.unique(breaks[(breaks >= 0.0) & (breaks <= 1.0)])
        stations = np.unique(np.concatenate([stations, *(np.linspace(low, high, 17) for low, high in zip(breaks, breaks[1:]))]))
    for _ in range(12):
        points = np.asarray(sample(stations), dtype=float)
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        long = np.flatnonzero(steps > 4.0 * steps.sum() / CURVE_POINTS)
        if not len(long):
            return stations, points, sample
        stations = np.unique(np.concatenate([stations, (stations[long] + stations[long + 1]) / 2]))
    return stations, np.asarray(sample(stations), dtype=float), sample


class CurvedPlate:
    """A face on any surface: its distance as ``project_to_face_many`` gives it, but never more than that from its sides.

    On a cylinder, a cone and an extruded wall the nearest place is the foot of a perpendicular or on a side. That
    projection takes long there, divides the sides into chords, and on an extruded wall is no perpendicular. So the foot is
    calculated, and the outline, laid out flat, says whether it is on the face. Only where the outline cannot be laid out, as
    for a cone with one rim, the projection decides, and what it refuses is refused."""

    def __init__(self, model, face_id):
        self._model, self._face, face = model, face_id, model.faces[face_id]
        self._sides, self._surface, self._outline, self._profile, self._around = _sides(model, face), face.surface, None, None, None
        self._plate, self._curves = None, _Curves(curve for *_side, curve in self._sides if curve is not None)
        if not isinstance(face.surface, (Cylinder, Cone, ExtrudedSurface)):
            self._plate = flat_plate(model, face_id)
            return
        if isinstance(face.surface, ExtrudedSurface):
            wall = self._surface = self._as_large_as_the_face(face.surface)
            self._way = np.asarray(wall.vector, dtype=float)
            along = self._way / np.linalg.norm(self._way)

            def seen(shares):
                """The profile as it is seen along the extrusion, where the wall is a curve."""
                shares = np.asarray(shares, dtype=float)
                points = np.asarray(wall.evaluate_many(np.column_stack([shares, 0 * shares])), dtype=float)
                return points - (points @ along)[:, None] * along

            stations, points, _sample = profile = _stations(seen)
            size = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
            self._sizes = np.array([size, abs(wall.v_range[1] - wall.v_range[0]) * np.linalg.norm(self._way)])
            self._around = size if np.linalg.norm(points[0] - points[-1]) <= model.tolerance.length else None
            shares = wall.local_uv_many(self._outline_points())
            if np.abs(shares - .5).max() > .5 + 1.0e-9:
                return                                             # an outline that goes past the profile
            self._profile = profile
        else:
            self._around = math.tau * self._radius()
        loops = [[(freeze_edge(model, use.edge), use.forward) for use in loop] for loop in (face.loop, *face.holes)]
        # Only where the sides enclose the face: a cone with one rim goes on to its tip.
        if beyond_edges(face.surface, loops, model.tolerance.length, boxed=False) is None:
            self._outline = self._laid_out(loops)

    @staticmethod
    def _sampled(side):
        """The stations of a side that it is known by, and the function that gives its points."""
        start, end, frame, curve = side
        if curve is not None:
            return curve[0], curve[2]
        if frame is None:
            return np.linspace(0.0, 1.0, 17), lambda places: start + np.asarray(places)[:, None] * (end - start)
        return np.linspace(0.0, 1.0, 17), lambda places: frame.center + frame.radius * (
            np.cos(frame.sweep * np.asarray(places))[:, None] * frame.e1 + np.sin(frame.sweep * np.asarray(places))[:, None] * frame.e2)

    def _outline_points(self):
        return np.concatenate([sample(stations) for stations, sample in map(self._sampled, self._sides)])

    def _as_large_as_the_face(self, wall):
        """The wall, or where the outline goes past what is stored of it, one that is long enough; the profile where it goes on."""
        points = self._outline_points()
        shares = np.asarray(wall.local_uv_many(points), dtype=float)
        low, high = np.minimum(shares.min(axis=0), 0.0), np.maximum(shares.max(axis=0), 1.0)
        row = 0
        for side in self._sides:
            stations, sample = self._sampled(side)
            part, row = shares[row:row + len(stations)], row + len(stations)
            if side[2] is None and side[3] is None:
                continue
            for way, sign in ((0, -1.0), (0, 1.0), (1, -1.0), (1, 1.0)):
                # The curve can go farther between two of the places than at any of them.
                places, at = stations, sign * part[:, way]
                for _ in range(5):
                    top = int(np.argmax(at))
                    places = np.linspace(places[max(top - 1, 0)], places[min(top + 1, len(places) - 1)], 17)
                    at = sign * np.asarray(wall.local_uv_many(sample(places)), dtype=float)[:, way]
                end = sign * at.max()
                low[way], high[way] = min(low[way], end), max(high[way], end)
        if low.min() >= -1.0e-9 and high.max() <= 1.0 + 1.0e-9:
            return wall
        ranges = [(start + a * (end - start), start + b * (end - start)) for (start, end), a, b in zip((wall.u_range, wall.v_range), low, high)]
        wider = ExtrudedSurface(wall.directrix, wall.vector, *ranges)
        off = np.asarray(wider.evaluate_many(wider.local_uv_many(points)), dtype=float) - points
        return wider if np.linalg.norm(off, axis=1).max() <= 1.0e-6 else wall

    def _radius(self):
        surface = self._surface
        return surface.radius if isinstance(surface, Cylinder) else max(surface.radius_start, surface.radius_end)

    def _flat(self, points):
        """Places of the surface laid out flat: along it and around it."""
        if isinstance(self._surface, ExtrudedSurface):
            return (np.asarray(self._surface.local_uv_many(points), dtype=float) * self._sizes)[:, ::-1]
        heights, angles, _feet, _distance, radii = self._chart(np.asarray(points, dtype=float))
        if radii.min() <= self._model.tolerance.length:
            raise ZeroDivisionError                                # the tip of a cone has no angle
        return np.column_stack([heights, angles * self._radius()])

    def _laid_out(self, loops):
        """The sides laid out flat, as :func:`_crossings` takes them; None where one meets a tip.

        The count of crossings goes along the surface, so a rim that goes round counts too."""
        small, sides, curves, row = self._model.tolerance.length, [], [], 0
        try:
            for loop in loops:
                first = at = None
                for number, (_curve, forward) in enumerate(loop):
                    curve = self._sides[row][3]
                    row += 1
                    sample = self._sampled(self._sides[row - 1])[1]
                    stations = np.linspace(0.0, 1.0, 65) if curve is None else curve[0]
                    places = self._flat(sample(stations))
                    if self._around:
                        places[:, 1] = np.unwrap(places[:, 1], period=self._around)
                    enters, leaves = (0, -1) if forward else (-1, 0)
                    if at is not None and self._around:
                        places[:, 1] += self._around * round((at[1] - places[enters, 1]) / self._around)
                    if first is None:
                        first = places[enters].copy()
                    else:
                        places[enters] = at                        # the same corner, or a ray can pass between the two
                    if number == len(loop) - 1:
                        turns = round((places[leaves, 1] - first[1]) / self._around) if self._around else 0
                        if abs(turns) > 1:
                            return None
                        places[leaves] = first + (0.0, turns * (self._around or 0.0))
                    at = places[leaves].copy()
                    if np.ptp(places, axis=0).min() <= small:
                        sides.append((places[0], places[-1], None))
                        continue

                    def laid(shares, sample=sample, stations=stations, known=places[:, 1].copy()):
                        found = self._flat(sample(shares))
                        if self._around:
                            found[:, 1] += self._around * np.round((np.interp(shares, stations, known) - found[:, 1]) / self._around)
                        return found

                    if curve is None:
                        stations, middle, _sample = _stations(laid)
                        middle[0], middle[-1] = places[0], places[-1]
                        places = middle
                    curves.append((stations, places, laid))
        except ZeroDivisionError:
            return None
        return sides, _Curves(curves)

    def box(self):
        """The corners of a box around the face, however large the surface is that it is cut from; None where that is not known.

        Along its axis the surface is straight, so the box around its curves at both ends of the outline has all of it."""
        if self._plate is not None or self._outline is None:
            return None
        sides, curves = self._outline
        places = np.array([place for side in sides for place in side[:2]] + [*curves.box()], dtype=float)
        (first, low), (last, high) = places.min(axis=0), places.max(axis=0)
        if isinstance(self._surface, ExtrudedSurface):
            low, high = low / self._sizes[0], high / self._sizes[0]
            if low < 0.0 or high > 1.0:
                low, high = (0.0, 1.0) if self._around else (max(low, 0.0), min(high, 1.0))
            stations = self._profile[0]
            shares = np.concatenate([[low], stations[(stations > low) & (stations < high)], [high]])
            rims = [self._surface.evaluate_many(np.column_stack([shares, np.full(len(shares), min(1.0, max(0.0, end / self._sizes[1])))]))
                    for end in (first, last)]
        else:
            surface, other = self._surface, np.cross(self._surface.axis, self._surface.radial_direction)
            angles = np.linspace(low, min(high, low + self._around), 257)[:, None] / self._radius()
            slope = 0.0 if isinstance(surface, Cylinder) else (surface.radius_end - surface.radius_start) / surface.height
            radius = surface.radius if isinstance(surface, Cylinder) else surface.radius_start
            rims = [surface.origin + end * surface.axis + (radius + slope * end) * (
                np.cos(angles) * surface.radial_direction + np.sin(angles) * other) for end in (first, last)]
        rims = np.array(rims, dtype=float)
        room = np.linalg.norm(np.diff(rims, axis=1), axis=2).max() + self._model.tolerance.length
        return rims.min(axis=(0, 1)) - room, rims.max(axis=(0, 1)) + room

    def _on_face(self, places):
        """Whether places of the surface laid out flat are inside the outline."""
        inside = np.zeros(len(places), dtype=bool)
        for turn in (-1, 0, 1) if self._around else (0,):
            there = places + (0.0, turn * (self._around or 0.0))
            inside ^= _crossings(there, *self._outline)
        return inside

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

    def _wall_feet(self, points, low, high, number=0):
        """The nearest places of an extruded wall between two shares of its vector: feet, distances, and their shares.
        With a ``number`` not the nearest of the whole profile but the one at its next nearest dip, and how near its chord is;
        without, that is endless where every place of the profile was allowed, as on a wall that stands square."""
        wall, (stations, seen, sample) = self._surface, self._profile
        size = np.linalg.norm(self._way)
        along = self._way / size
        across = points - (points @ along)[:, None] * along
        profile = np.asarray(wall.evaluate_many(np.column_stack([stations, np.zeros(len(stations))])), dtype=float)
        length = wall.v_range[1] - wall.v_range[0]
        # The share of the vector that is square to a point, at each place of the profile.
        shares = ((points @ along)[:, None] - profile @ along) / size / length
        # Between two places it can go farther than at both, by less than their shares bend there.
        bend = np.abs(np.diff(profile @ along, 2)) / size / length
        bend = np.maximum(np.append(bend[:1], bend), np.append(bend, bend[-1:])) + 1.0e-12 if len(bend) else 0.0
        fits = ((np.minimum(shares[:, :-1], shares[:, 1:]) - bend <= high) & (np.maximum(shares[:, :-1], shares[:, 1:]) + bend >= low))
        least = np.where(fits.all(axis=1), np.inf, 0.0)
        if number:
            apart = np.linalg.norm(_on_chords(across[:, None], seen[None, :-1], np.diff(seen, axis=0)[None]) - across[:, None], axis=2)
            apart[~fits] = np.inf
            wide = np.pad(apart, ((0, 0), (1, 1)), constant_values=np.inf)
            dips = np.where((apart <= wide[:, :-2]) & (apart <= wide[:, 2:]), apart, np.inf)
            cell = np.argsort(dips, axis=1, kind="stable")[:, min(number, dips.shape[1]) - 1]
            least = dips[np.arange(len(points)), cell]
            fits &= np.abs(np.arange(apart.shape[1]) - cell[:, None]) <= 1
        # Points above each other, as of a stiffener along the wall, are at one place of the profile.
        same = not number and len(points) > 1 and fits.all() and np.ptp(across, axis=0).max() <= 1.0e-13 * np.abs(points).max()
        rows = slice(1) if same else slice(None)
        at = np.broadcast_to(_on_curve(across[rows], stations, seen, sample, allowed=fits[rows])[2], len(points))
        profile = np.asarray(wall.evaluate_many(np.column_stack([at, np.zeros(len(at))])), dtype=float)
        shares = np.column_stack([at, ((points - profile) @ along) / size / length])
        feet = np.asarray(wall.evaluate_many(shares), dtype=float)
        return feet, np.linalg.norm(feet - points, axis=1), shares, least

    def _take_feet(self, points, best, away, rows, number, on_face):
        """Takes the feet on an extruded wall that are on the face: of ``number`` 0 the nearest ones, else the others that can be nearer
        than what is known. Gives the rows without, and those for which something else can be nearer."""
        while len(rows):
            feet, distance, shares, least = self._wall_feet(points[rows], 0.0, 1.0, number)
            nearer = distance < away[rows]
            taken = np.zeros(len(rows), dtype=bool)
            taken[nearer] = on_face(shares[nearer], feet[nearer])
            _take(best, away, rows[taken], feet[taken], points)
            if not number:
                return rows[~taken], rows[taken & np.isfinite(least)]
            rows, number = rows[least < away[rows]], number + 1
        return rows, rows

    def _known(self, points, on_face=None):
        """The nearest points and distances, and whether they are decided: if not, those are the nearest on a side."""
        best, away, rows = np.zeros((len(points), 3)), np.full(len(points), np.inf), np.arange(len(points))
        if self._outline is not None:
            on_face = lambda shares, _feet: self._on_face((shares * self._sizes)[:, ::-1])
        wall = isinstance(self._surface, ExtrudedSurface) and on_face is not None
        # A foot on a cylinder or cone that is on the face is the nearest place; only for the other points the sides are measured.
        # On a wall that does not stand square, a rim or another part of the profile can be nearer.
        if wall:
            without, other = self._take_feet(points, best, away, rows, 0, on_face)
            rows = np.concatenate([without, other])
        elif self._outline is not None and len(points):
            heights, angles, feet, _distance, radii = self._chart(points)
            taken = radii > 0
            taken[taken] = self._on_face(np.column_stack([heights, angles * self._radius()])[taken])
            _take(best, away, rows[taken], feet[taken], points)
            rows = rows[~taken]
        for start, end, frame, curve in self._sides if len(rows) else ():
            if curve is None:
                arc = None if frame is None else (frame.center, frame.radius, frame.e1, frame.e2, frame.sweep, ())
                _take(best, away, rows, _on_side(points[rows], start, end, arc), points)
        self._curves.take(best, away, rows, points)
        if wall:
            self._take_feet(points, best, away, without, 1, on_face)
            self._take_feet(points, best, away, other, 2, on_face)     # the first is the one they have
        return best, away, wall or self._outline is not None or not len(points)

    def at_least(self, points):
        """Distances that points have at least, at once; zero where nothing is known."""
        points, surface = np.asarray(points, dtype=float).reshape(-1, 3), self._surface
        if self._plate is not None:
            return self._plate.nearest(points)[1]
        if self._outline is not None:
            return self._known(points)[1]
        if self._profile is not None:
            return self._wall_feet(points, -np.inf, np.inf)[1]
        return self._chart(points)[3] if isinstance(surface, (Cylinder, Cone)) else np.zeros(len(points))

    @property
    def by_formula(self):
        """Whether distances need no search: a cylinder or cone with sides that are lines and arcs. Then many points cost little."""
        return self._plate is None and isinstance(self._surface, (Cylinder, Cone)) and self._outline is not None and not self._curves

    def off_line(self, start, end):
        """Whether a straight line stays off the cylinder or cone, however far that goes on, by more than the length tolerance.

        False where that is not known. Along the line, the square of its distance from the axis less that of the radius there is a
        quadratic function; without a zero the line is on one side."""
        surface = self._surface
        if not isinstance(surface, (Cylinder, Cone)):
            return False
        ends = np.array([start, end], dtype=float) - surface.origin
        heights = ends @ surface.axis
        across = np.column_stack([ends @ surface.radial_direction, ends @ np.cross(surface.axis, surface.radial_direction)])
        first, slope = ((surface.radius, 0.0) if isinstance(surface, Cylinder)
                        else (surface.radius_start, (surface.radius_end - surface.radius_start) / surface.height))
        radii = first + slope * heights
        if radii.min() <= 0.0:
            return False
        way, change = across[1] - across[0], radii[1] - radii[0]
        square, linear = way @ way - change ** 2, across[0] @ way - radii[0] * change
        places = [0.0, 1.0] + ([-linear / square] if square and 0.0 < -linear / square < 1.0 else [])
        values = np.array([np.sum((across[0] + at * way) ** 2) - (radii[0] + at * change) ** 2 for at in places])
        least = np.abs(values).min() / (np.linalg.norm(across, axis=1).max() + radii.max()) / math.hypot(1.0, slope)
        return bool(((values > 0).all() or (values < 0).all()) and least > 2.0 * self._model.tolerance.length)

    def nearest(self, points):
        """The nearest points of the face to ``points``, and the distances."""
        if self._plate is not None:
            return self._plate.nearest(points)
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise GeometryError("the points must be finite")
        best, away, decided = self._known(points, None if self._profile is None else lambda _shares, feet: (
            self._model.project_to_face_many(self._face, feet)[2] <= self._model.tolerance.length if len(feet) else []))
        if not decided:                                            # on an extruded wall a foot counts where the projection leaves it
            _take(best, away, np.arange(len(points)), self._model.project_to_face_many(self._face, points)[0], points)
        return best, away


def _crossings(places, sides, curves):
    """Whether places in the plane are inside sides that are lines or arcs, and :class:`_Curves`."""
    x, y = places.T
    inside = np.zeros(len(places), dtype=bool)
    for a, b, arc in sides:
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
    return inside ^ curves.crossed(places)


def _take(best, away, rows, found, points):
    """Writes the places ``found`` for ``rows`` of ``points`` where they are nearer."""
    distance = np.linalg.norm(found - points[rows], axis=1)
    nearer = distance < away[rows]
    best[rows[nearer]], away[rows[nearer]] = found[nearer], distance[nearer]


class _Curves:
    """Sides that are neither straight nor arcs, as :func:`_stations` gives them, and a box around each. What is far off is told by
    the boxes of all at once, so that other openings of a plate cost next to nothing."""

    def __init__(self, curves):
        self._items = list(curves)
        if self._items:
            self._steps = np.array([np.linalg.norm(np.diff(points, axis=0), axis=1).max() for _stations, points, _sample in self._items])
            self._lows = np.array([points.min(axis=0) for _stations, points, _sample in self._items]) - self._steps[:, None]
            self._highs = np.array([points.max(axis=0) for _stations, points, _sample in self._items]) + self._steps[:, None]
            self._ends = np.array([(points[0], points[-1]) for _stations, points, _sample in self._items])

    def __bool__(self):
        return bool(self._items)

    def box(self):
        """The corners of the box around all curves; nothing without curves."""
        return (self._lows.min(axis=0), self._highs.max(axis=0)) if self._items else ()

    def _off(self, points):
        """How far each curve is at least from the box around points."""
        return np.linalg.norm(np.maximum(0.0, np.maximum(self._lows - points.max(axis=0), points.min(axis=0) - self._highs)), axis=1)

    def _off_one(self, number, points):
        return np.linalg.norm(np.maximum(0.0, np.maximum(self._lows[number] - points, points - self._highs[number])), axis=1)

    def crossed(self, places):
        """Whether a ray from each place in the plane, in the direction x, crosses the curves an odd number of times."""
        odd = np.zeros(len(places), dtype=bool)
        if not self._items or not len(places):
            return odd
        far = self._off(places) > 0
        # Past the box a curve counts as the line between its ends.
        x, y = places[:, :1], places[:, 1:]
        ends = self._ends[far, :, 1]
        odd ^= (((ends[:, 0] > y) != (ends[:, 1] > y)) & (x < self._lows[far, 0])).sum(axis=1) % 2 == 1
        for number in np.flatnonzero(~far):
            stations, points, sample = self._items[number]
            odd ^= _crossed(places[:, None], points[:-1], points[1:]).sum(axis=1) % 2 == 1
            near = np.flatnonzero(self._off_one(number, places) == 0)
            if len(near):
                odd[near] ^= _on_curve(places[near], stations, points, sample, inside=True)[1]
        return odd

    def take(self, best, away, rows, points):
        """:func:`_take` for the nearest places of the curves, the near ones first; one that is further off is not measured."""
        if not self._items or not len(rows):
            return
        off = self._off(points[rows])
        for number in np.argsort(off, kind="stable"):
            if off[number] >= away[rows].max():
                return
            near = rows[self._off_one(number, points[rows]) < away[rows]]
            if len(near):
                _take(best, away, near, _on_curve(points[near], *self._items[number])[0], points)

    def clear_of(self, start, end):
        """Whether the line between two places is off every curve by more than some steps."""
        if not self._items:
            return True
        near = np.flatnonzero(self._off(np.array([start, end])) <= 3.0 * self._steps)
        return all(np.linalg.norm(_on_chords(self._items[number][1], start, (end - start)[None]) - self._items[number][1], axis=1).min()
                   > 4.0 * self._steps[number] for number in near)


def _on_curve(places, stations, points, sample, inside=False, allowed=None):
    """The nearest points of a curve; with ``inside`` whether a place in the plane is between it and its chords; and the
    parameters. ``allowed`` says for each place on which chords to look.

    The nearest chord and its two neighbours are divided again and again; each time the places between the chord and its
    parts are those that a count of crossings of both finds, so that a place is judged by the finest of them. The same with
    the nearest chord elsewhere, unless that is further off by more than its length: the other branch of a notch can be nearer
    than its chord."""
    last = len(stations) - 1
    a, way = points[:-1], np.diff(points, axis=0)
    apart = np.linalg.norm(_on_chords(places[:, None], a[None], way[None]) - places[:, None], axis=2)
    if allowed is not None:
        apart[~allowed] = np.inf
    cell, between, shares = np.argmin(apart, axis=1), np.zeros(len(places), dtype=bool), np.linspace(0.0, 1.0, 9)
    best, away, at_best = np.zeros(places.shape), np.full(len(places), np.inf), np.zeros(len(places))
    which = np.arange(len(places))
    for number in range(2):
        if number:
            apart[np.abs(np.arange(last) - cell[:, None]) < 3] = np.inf
            cell = np.argmin(apart, axis=1)
            least = apart[which, cell]
            which = np.flatnonzero(np.isfinite(least) & (least - np.linalg.norm(way, axis=1).max() <= away))
            if not len(which):
                break
        there, rows = places[which], np.arange(len(which))
        part = cell[which]
        cells = stations[np.clip(part[:, None] + np.arange(-1, 3), 0, last)]
        for _ in range(6):
            at = cells[:, :-1, None] * (1.0 - shares) + cells[:, 1:, None] * shares
            found = np.asarray(sample(at.ravel()), dtype=float).reshape(len(there), 3, 9, -1)
            a, b = found[:, :, :-1].reshape(len(there), 24, -1), found[:, :, 1:].reshape(len(there), 24, -1)
            if inside:
                between[which] ^= _crossed(there[:, None], found[:, :, 0], found[:, :, -1]).sum(axis=1) % 2 == 1
                between[which] ^= _crossed(there[:, None], a, b).sum(axis=1) % 2 == 1
            near = _on_chords(there[:, None], a, b - a)
            part = np.argmin(np.linalg.norm(near - there[:, None], axis=2), axis=1)
            cuts = np.concatenate([at[:, :, :-1].reshape(-1, 24), at[:, -1:, -1]], axis=1)
            cells = np.take_along_axis(cuts, np.clip(part[:, None] + np.arange(-1, 3), 0, 24), axis=1)
        a, b, near = a[rows, part], b[rows, part], near[rows, part]
        size, distance = np.linalg.norm(b - a, axis=1), np.linalg.norm(near - there, axis=1)
        share = np.linalg.norm(near - a, axis=1) / np.where(size > 0, size, 1.0)
        nearer = distance < away[which]
        best[which[nearer]], away[which[nearer]] = near[nearer], distance[nearer]
        at_best[which[nearer]] = (cuts[rows, part] + share * (cuts[rows, part + 1] - cuts[rows, part]))[nearer]
    return best, between, at_best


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
        self._sides, flat = [], []
        for (start, end), frame, curve in zip(ends, arcs, curves or [None] * len(ends)):
            if curve is not None:
                flat.append((curve[0], self._flat(curve[1]), lambda places, sample=curve[2]: self._flat(sample(places))))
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
        self._curves = _Curves(flat)
        ends = np.array([(b, c) if arc is None else (arc[0] - arc[1], arc[0] + arc[1]) for b, c, arc in self._sides], dtype=float).reshape(-1, 2, 2)
        self._lows, self._highs = ends.min(axis=1), ends.max(axis=1)

    def _flat(self, point):
        return (np.asarray(point, dtype=float) - self.origin) @ self.axes[:2].T

    def decides(self, start, end):
        """Whether :meth:`first_contact` can tell for a line: only straight sides and arcs are where it is near the plate."""
        heights = np.array([(np.asarray(point, dtype=float) - self.origin) @ self.axes[2] for point in (start, end)])
        a, b = self._flat(start), self._flat(end)
        if not self._curves or np.abs(heights).min() > self.tolerance and heights.prod() > 0:
            return True
        if abs(heights[1] - heights[0]) > self.tolerance:          # only the part of it that is so near the plane
            low, high = np.clip(np.sort((np.array([-1.0, 1.0]) * self.tolerance - heights[0]) / (heights[1] - heights[0])), 0.0, 1.0)
            a, b = a + low * (b - a), a + high * (b - a)
        return self._curves.clear_of(a, b)

    def nearest(self, points):
        """The nearest points of the plate to ``points``, and the distances."""
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        if not np.isfinite(points).all():
            raise GeometryError("the points must be finite")
        relative = points - self.origin
        places, heights = relative @ self.axes[:2].T, relative @ self.axes[2]
        inside = _crossings(places, self._sides, self._curves)
        best, away = places.copy(), np.where(inside, 0.0, np.inf)
        rest = np.flatnonzero(~inside)
        for side in self._sides if len(rest) else ():
            _take(best, away, rest, _on_side(places[rest], *side), places)
        self._curves.take(best, away, rest, places)
        return self.origin + best @ self.axes[:2], np.hypot(heights, away)

    def first_contact(self, start, end):
        """The length along the line from ``start`` to ``end`` at which it first is on the plate, within the length
        tolerance of the model; or None. Only where the line :meth:`decides`."""
        if not self.decides(start, end):
            raise GeometryError("the first contact needs straight sides and arcs near the line")
        start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
        length = float(np.linalg.norm(end - start))
        if not length:
            return 0.0 if self.nearest(start)[1][0] <= self.tolerance else None
        heights = (np.array([start, end]) - self.origin) @ self.axes[2]
        if abs(heights).min() > 2.0 * self.tolerance and heights.prod() > 0:
            return None
        way = (end - start) / length
        a, flat_way = self._flat(start), self.axes[:2] @ way
        # It comes onto the plate where it goes through the plane, or in the plane where it crosses or touches a side.
        places = [0.0, length]
        with np.errstate(divide="ignore", invalid="ignore"):
            places.append(float(np.divide((self.origin - start) @ self.axes[2], way @ self.axes[2])))
            size = flat_way @ flat_way
            # Only a side beside the stretch of the line that is near the plane can be crossed or touched there.
            slope, room = (heights[1] - heights[0]) / length, 2.0 * self.tolerance
            low, high = sorted(((-room - heights[0]) / slope, (room - heights[0]) / slope)) if slope else (0.0, length)
            stretch = a + np.clip([[low], [high]], 0.0, length) * flat_way
            room += 1.0e-12 * (np.abs(stretch).max() + length)
            near = ((self._highs >= stretch.min(axis=0) - room) & (self._lows <= stretch.max(axis=0) + room)).all(axis=1)
            for b, c, arc in itertools.compress(self._sides, near):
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
