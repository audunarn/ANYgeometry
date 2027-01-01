"""Plate fields: the parts of the plates between the lines where plates and members meet them.

A plan of :func:`~anygeometry.plan_intersections` divides each plate into cells and says what lies on each line. A field is
one cell, or several that only a helper cut of the planner, or a seam where the next plate continues in the same surface,
keeps apart. :func:`plate_fields` reads that from a plan or a survey; it searches for nothing in space and changes nothing.
What the fields mean, for strength or for a mesh, is for the caller to say. Contract:

* **Source.** An ``IntersectionPlan`` or ``IntersectionSurvey`` of this model at its present revision; anything else raises
  :class:`~anygeometry.GeometryError`, and so does a model with an open transaction. The content of the model is compared with
  that of a plan; a survey keeps only the revision, so give it the model that it was made from and no edited copy. The source
  should be made with every plate and member of the model, and with the connections between plates and of members with plates.
  What a plan leaves out makes every field undecided (``not_compared``); a survey does not name it, and this cannot be checked.
* **Validity.** Plates, edges and members are named by their ids. Cell numbers, line numbers and place numbers are those of this
  source: they mean nothing after an edit of the model, or beside another plan.
* **Plates without a division.** The planner leaves out a plate that nothing meets; it is one field in its outline. So is a plate
  whose division was refused, as an undecided field. A plate without an outline that can be used is in ``undivided``.
* **Directions.** Two directions are the same when the sine of their angle is at most ``DIRECTION_TOLERANCE`` (1e-7: .1 mm on
  1 km). This decides whether plates continue each other, whether lines make one straight side, and what a right angle is. Two
  plates continue each other when they are one surface at their common line: so near, with directions so equal and, on cylinders
  and cones, of one radius and slope there. Further from the line they may part as far as this angle takes them. All
  directions of a straight side, and all plates of a flat field, agree two by two, so that small angles cannot add up. Lines that
  turn by no more than this one after the other, but by more in all, are one side that is not ``straight``, as a curve is.
* **Places.** Points on one plate are one place when each coordinate agrees within ``PLACE_FACTOR`` (10) times the length
  tolerance that the planner used for that plate (:attr:`PlateDivision.tolerance`); all points of a place agree so with each other,
  in whatever order they come. Where plates in one surface are joined to a field, the largest of them decides which ends of its
  lines are one place. If that makes one place of two that are apart on their own plate, the outline of this field counts as open.
  Two surfaces are the same at a line only within the smaller tolerance of the two plates.
* **Short lines.** A line that is not certain to be larger than a place, on its plate, on one that continues it there or in its field, is
  too short to say what it does: whether it joins two plates, belongs to an opening or cuts off a corner. It joins nothing by itself, and
  where both of its ends are one place it is left out. Every field on either side of such a line says ``short_line`` and is not proven;
  what it gives is then the likely answer only, and may depend on how the lines there are divided.
* **Contacts** are points away from the lines of the fields: one within the tolerance of its own plate from a line of a field with
  that plate is on that line and is not listed. That is never the larger one of a plate beside it, which would hide contacts on a
  small plate. One on a seam within a field is listed for each of the two plates, once for each of them. What meets
  a plate in one place is one contact, with all of it. On a curved plate the field of a contact is that of the cells that the
  planner tied it to; a contact that is tied to none is listed for all fields of the plate, with a doubt.
* **Plates at a line** are those that the planner names there. Of plates that continue each other along it, that can be one only.
* **Curves.** A straight line has two points, any other ``CURVE_POINTS`` at equal steps of its parameter. However it is stored, a line
  is straight when it is certain to be nowhere further than the tolerance from the straight line between its ends, but for the
  rounding of its coordinates; that is the tolerance of its own plate, or a smaller one of a plate that meets it there, so that the
  plates agree. Each line is judged for itself, and one with both ends in one place is not straight. A curve stays one where another line
  of a cell is so near that the two could touch, or a narrow opening vanish, if it were given as a straight line; from a common corner
  that counts beyond half of its length, so that a curve that comes back to it within a tolerance before that is not noticed.
  ``straight_side`` says so, and also where it cannot be decided whether a line is straight.
  That a line is straight decides only how it is given here, and the shape, sides and lengths: places, contacts
  and the relation of two plates, which is judged at the middle of their line, are those of the line as it is stored.
  Lengths are those of the polylines.
  On which side of a curved line a contact lies is judged with the bounds of the curve itself; if they do not decide it, the
  contact is listed.
* **Rectangles** have four right angles between their lines. Length and width are how far the first two sides reach between the sides
  beside them, and differ by at most 1e-4 of the shorter one from the sides opposite. Plates may meet with little gaps or steps, within
  the tolerance that the planner allows; the length of a side is that of its lines without them.
* **Curved rectangles** are fields on one cylinder with one loop, two sides along the axis and two arcs across it. They have
  ``axial_length``, ``arc_width`` (radius times angle), ``angle`` and ``axis``; ``length`` and ``width`` are of flat rectangles only.

  - A line is judged by its height along the axis and its angle round it, not by the kind of its curve. It is along the axis when the ends
    of a straight line are at one angle, and an arc when it is certain to go one way between the heights of its ends, on the axis of its
    plate, and these are one height on the axis of the field. A bow or a way back within the tolerance of its plate does not count, as with
    a straight line. As for a flat rectangle, directions and right angles are equal to ``DIRECTION_TOLERANCE`` (1e-7 radians): 1e-7 of the
    length of the line, .4 micrometres on 4 m. The lines of a side agree so two by two, from end to end of each of them, and the two lines
    that meet at a corner are so at a right angle. Opposite sides differ by at most 1e-4 of the shorter one, in metres and in angle; the
    mean of the two is given.
  - An arc can be stored as a circle, an ellipse, a conic span or a spline; the planner gives the cuts of level planes as such too. A spline is
    judged by its control points, which hold it between them; if these do not decide it, it is no arc. Nor is any other curve: the
    general lines between two curved surfaces, and curves in the parameters of a surface. A straight line is an arc only where the
    arc between its ends is as good as straight.
  - Lines that go on in one of these ways are one side, however an arc is divided. ``sides`` has them as before: each line that is not
    straight within the tolerance is a side there, and its ``length`` is that of a polyline, .04 % too short for a quarter of a circle.
  - All plates of the field are on one axis, two by two: their radii within the smallest tolerance of them, the directions of their
    axes within 1e-7, and the axes themselves within that tolerance and 1e-7 of the radius, so that their normals agree as those of
    flat plates do. The lines are on the first cylinder within that tolerance and 1e-7 of the size of the field.
  - A plate on a cylinder is ``curved`` however shallow it is, and one on a plane never is: the surface decides, not the size of the bow. So a
    shallow field is a curved rectangle about as wide as the flat one, also where its arcs are given as straight lines. Only
    where the rounding of the coordinates, the radius among them, is more than the smallest tolerance are there no numbers: a plate of
    1 m with a radius of more than about 2000 km.
    What rounding can make of the direction of a short line is not counted against it.
  - The angle is below a full turn by more than a place. A field that goes on all round has two loops and is a band, also with one
    stiffener along it, which is then ``inside``.
  - A field with a doubt is none, unlike a flat rectangle; nor is one with an opening or a part of a cone. These are
    ``curved``, or ``unknown`` where the outline is not known, as before, without numbers. One with a slanted end is a curved strip.
    What ends inside or meets it in a point is listed and changes nothing, as on a flat field.
  - The radius has no sign. Where a field has one, :meth:`PlateDivision.normal` points away from the axis, so the hollow side is the one
    against it. The normal of the plate itself can point either way; compare the two for a pressure on one side of a plate.
* **Curved strips** are the other fields on one cylinder with one loop and two sides along the axis: the ends between these are cut in any
  way. They have ``arc_width``, ``angle`` and ``axis`` as a curved rectangle, no ``axial_length``, and ``side_lengths`` and ``ends``.

  - Surfaces, sides along the axis, tolerances and doubts are those of a curved rectangle. An end goes one way round the axis, on the
    cylinder, in any number of pieces of the curves that an arc can be; it can rise and fall. Its first and last place are corners.
  - ``ends`` says where each end is along the axis: its least and its greatest position from the point of ``axis`` in its direction. They
    hold the whole end and not only its corners or its points: those of an ellipse follow from its axes, and a spline lies between its
    control values. They are never inside the end, and at most the tolerance of its plate outside it.
  - Two ends can have positions in common, as on a short piece that is cut on a slope. Then, and where they are not a place apart, the numbers
    are given only when it is shown that at every angle the upper end is more than a place above the lower one, along the axis, with bounds that hold
    both. The search for that is limited, so that a very narrow gap can stay without
    numbers.
  - An end leans from the axis everywhere: it goes round by at least a hundredth of its rise (.6 degrees), but for parts that together are no
    longer than the tolerance. A line, or a part of a curve, between that and the 1e-7 of a side along the axis is neither, and the field stays
    ``curved``, as it does with a step in an end.
  - What is a curved rectangle is no strip. One with ends that lean by a little more than 1e-7 has the same numbers as a strip, but for that lean.
    The order of ``side_lengths``, and which way the axis points, say nothing.
* **Surfaces.** A cone of one radius is a cylinder, and so is an extruded ellipse that is a circle seen along the extrusion. Other
  extruded, ruled and free surfaces have no radius, and it is not known whether they continue each other, also if they happen to be flat.
* **What is not known** is said, never guessed: ``undecided`` of a field, ``unknown`` as a relation, ``unexplained`` as the kind
  of a line. A field of a survey is never ``proven``, also when nothing speaks against it. ``proven`` is about the source and what
  is read from it here: a crossing that the planner missed without a word is missing here too.
* **Outlines** are taken as they are: that of a plate without a division from the model, the lines of a division from the planner.
  Whether an outline crosses itself or one of its openings is for the model to refuse; it is not checked here.

Codes of :class:`FieldDoubt`, with the operands that they concern:

=========================  ==============================================================================================
``refused_crossing``       a crossing with this plate was refused, or the plate itself
``approximate_crossing``   a crossing with this plate is approximate, and may be incomplete
``not_compared``           a plate or member that was not compared with every plate, so that it may cross any of them
``special_contact``        a contact with a curved plate, new or already part of the model, that does not divide this one
``freeform_plates``        a plan does not say which crossings with the NURBS plates of the model it missed
``members_at_freeform``    a member can miss the outline of a plate that is no plane, cylinder or cone, and still meet the plate
``unknown_relation``       the angle to a plate at a line of the field is not known; the line says so too
``not_one_plane``          plates of the field continue each other two by two, but not all of them
``seam_mismatch``          the lines of a seam differ between its two plates, so that they could not be joined
``contact_field``          a contact on a curved plate with several fields, of which it is not known which one it is in
``straight_side``          a line round the field looks straight, but that is not certain, or another line is near; it is given as a curve
``short_line``             a line of the field, or of a plate that continues it there, is not certain to be larger than a place
``open_outline``           the lines round the field do not close, or meet each other in a place, or it is not certain which of them
                           are the outline; it then has no loops, sides or shape
=========================  ==============================================================================================
"""
from __future__ import annotations

import math
from bisect import bisect_right
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, count
from types import SimpleNamespace

import numpy as np

from .arrangement_geometry import BezierPath, LinePath
from .batch_intersections import IntersectionPlan, _face_arrangement_tolerance
from .branch_curves import BezierQuadricCurve
from .errors import GeometryError
from .exact_curves import EllipticArc
from .extrusions import EllipseDirectrix
from .intersection_survey import IntersectionSurvey
from .line_ranges import LineRange
from .material_arrangement import MaterialDomain
from .nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from .plane_ruled import PlaneRuledSupport
from .rational_conic_span import RationalConicSpan
from .serialization import to_dict
from .surfaces import Cone, Cylinder, ExtrudedSurface, Plane

__all__ = ("CURVE_POINTS", "DIRECTION_TOLERANCE", "PLACE_FACTOR", "FieldContact", "FieldDoubt", "FieldLine", "FieldSide", "LinePlate",
           "PlateDivision", "PlateField", "PlateFields", "plate_fields", "same_places")

#: Largest sine of the angle between two equal directions: far below any built plate, above the rounding of coordinates in a file.
DIRECTION_TOLERANCE = 1e-7
#: Points within this many of the planner's length tolerances are one place.
PLACE_FACTOR = 10
CURVE_POINTS = 17
_STATIONS = np.linspace(0., 1., CURVE_POINTS)
_STRIP = "curved strip"                             # the shape of a field between two lines along an axis, whatever its ends
_STEEP = .01                                        # an end of it leans at least so much from the axis: its arc over its rise


@dataclass(frozen=True, slots=True)
class LinePlate:
    """Another plate at a line of a plate."""
    face: int
    #: ``continues`` (in the same surface) | ``tangent`` (without an angle, but in another surface) | ``angle`` | ``unknown``
    relation: str
    #: Between the normals of the two surfaces, 0 to pi. A plane can be stored with either normal: for two flat plates ``a`` and
    #: ``pi - a`` are the same fold. None when unknown.
    angle: float | None


@dataclass(frozen=True, slots=True)
class FieldLine:
    """A line of the division of one plate. In a loop it runs along the loop; ``(face, number)`` stays the same."""
    face: int
    number: int                             # in ``PlateDivision.lines``
    #: ``joint``: a member, or a plate that does not simply continue this one | ``seam``: only plates that do | ``boundary``: an
    #: edge of the plate with nothing else on it | ``helper``: a cut that the planner needed | ``unexplained``: none of these
    kind: str
    points: tuple
    #: Place numbers: the same where lines of this plate, or of one that continues it, meet. In a field with, or beside, a plate so
    #: large that its tolerance makes one place of two here, the lines have numbers of the field alone.
    ends: tuple[int, int]
    edge: int | None = None                 # that the line came from
    members: tuple[int, ...] = ()
    plates: tuple[LinePlate, ...] = ()


@dataclass(frozen=True, slots=True)
class FieldSide:
    """Lines that go on in one direction, or one curved line."""
    lines: tuple[FieldLine, ...]
    length: float
    straight: bool
    start: tuple
    end: tuple


@dataclass(frozen=True, slots=True)
class FieldContact:
    """A point of a plate, on none of its lines, where members or other plates meet it."""
    face: int
    position: tuple
    members: tuple[int, ...]
    plates: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class FieldDoubt:
    """Why something about a field is not known; the codes are in the text of the module."""
    code: str
    face: int | None                        # the plate of the field that it concerns; None: the field as a whole
    operands: tuple[tuple[str, int], ...]   # ``(kind, id)``


@dataclass(frozen=True, slots=True)
class PlateField:
    cells: tuple[tuple[int, int], ...]      # ``(face, cell number)``
    #: The outline first, then the openings; empty when the outline does not close. On a cylinder or cone the loops that go round
    #: the axis come first: a band has two of them, and either can be the outline. On other curved surfaces what the planner has as
    #: an outline is first. The rest are about in the order of their size, on which nothing should depend.
    loops: tuple[tuple[FieldLine, ...], ...]
    sides: tuple[FieldSide, ...]            # of the first loop, in order
    curved: bool                            # not on a plane, or on a surface of which that is not known
    #: Flat: rectangle | triangle | quadrilateral | polygon | curved outline. Else: curved rectangle | curved strip | curved. Either: unknown
    shape: str
    length: float | None                    # of a rectangle, the longer side
    width: float | None
    radius: float | None                    # of a field on a cylinder, however it is stored; None if a part of it is a cone
    inside: tuple[FieldLine, ...]           # joints that end inside, once for each side of the line: the field is on both
    #: Inside the field. Of a flat one without loops, all of its plates: which field holds them is not known then.
    contacts: tuple[FieldContact, ...]
    undecided: tuple[FieldDoubt, ...]
    proven: bool                            # from a plan, and nothing is undecided
    axial_length: float | None = None       # of a curved rectangle, along the axis; also where that is the shorter way
    arc_width: float | None = None          # of that or a curved strip, along the arc: ``radius * angle``
    angle: float | None = None              # round the axis, above 0 and below 2 pi
    #: ``(point, unit direction)`` of the axis of a curved rectangle or strip, with the point at half of its length: of a strip, halfway
    #: between its lowest and its highest place. Which of the two ways along the axis the direction points says nothing.
    axis: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None
    side_lengths: tuple[float, float] | None = None     # of a curved strip: its two straight sides. Their order says nothing
    #: Of each end of a curved strip the least and the greatest position along ``axis``, from its point on: first the end that the
    #: direction of the axis comes from. They hold the whole end, and are at most the tolerance of its plate too wide.
    ends: tuple[tuple[float, float], tuple[float, float]] | None = None


@dataclass(frozen=True, slots=True)
class PlateDivision:
    """One plate with all lines of its division, also those that are no lines of a field."""
    face: int
    surface: object
    tolerance: float                        # points of the plate within this are one place
    lines: tuple[FieldLine, ...]
    cells: tuple                            # per cell its loops of ``(line number, forward)``, the outline first
    _facts: object = field(repr=False, compare=False)
    _curves: tuple = field(repr=False, compare=False)       # of the lines

    def normal(self, point):
        """The unit normal of the surface at a point of it; None when the surface is no plane, cylinder or cone.

        On a cylinder or cone it points away from the axis, whichever way the surface is stored: the hollow side is the other one. At
        a point on the axis, as the tip of a cone, it means nothing.
        The normal of the plate itself (``GeometryModel.face_normal``) can point to either side.
        """
        return self._facts.normal(point)


@dataclass(frozen=True, slots=True)
class PlateFields:
    model_id: object
    revision: int
    fields: tuple[PlateField, ...]
    plates: tuple[PlateDivision, ...]
    undivided: tuple[int, ...]              # plates without any field


def _unit(vector):
    length = math.sqrt(sum(value * value for value in vector))
    return tuple(value / length for value in vector) if length else None


def _step(a, b):
    return b[0] - a[0], b[1] - a[1], b[2] - a[2]


def _cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sine(a, b):
    return math.sqrt(sum(value * value for value in _cross(a, b)))


def _one_direction(directions):
    """Whether every two agree."""
    different = np.array(sorted(set(directions)))
    return all(np.linalg.norm(np.cross(different[index], different[index + 1:]), axis=1).max(initial=0.) <= DIRECTION_TOLERANCE
               for index in range(len(different) - 1))


_ROUNDING = 8 * float(np.finfo(float).eps)


def _plain(support):
    """A cylinder that is stored as a cone, or as an extruded ellipse that is a circle seen along the extrusion."""
    if isinstance(support, Cone) and support.radius_start == support.radius_end:
        return Cylinder(support.origin, support.axis, support.radial_direction, support.radius_start, support.height)
    if isinstance(support, ExtrudedSurface) and isinstance(support.directrix, EllipseDirectrix):
        one, two, along = (np.array(item, dtype=float) for item in (support.directrix.u_vector, support.directrix.v_vector, support.vector))
        axis, near = along / np.linalg.norm(along), _ROUNDING * max(np.linalg.norm(one), np.linalg.norm(two))
        one, two = one - (one @ axis) * axis, two - (two @ axis) * axis
        size, other = np.linalg.norm(one), np.linalg.norm(two)
        if abs(size - other) <= near < size and abs(one @ two) <= near * size:
            return Cylinder(support.directrix.center, tuple(along), tuple(one), float(size), float(np.linalg.norm(along)))
    return support


class _Surface:
    """Type, size and normal of a surface; the normal of a kind that is not listed here is unknown."""

    def __init__(self, support):
        support = _plain(support)
        self.kind = next((kind for kind in (Plane, Cylinder, Cone) if isinstance(support, kind)), None)
        self.flat, self.radius = self.kind is Plane, None
        if self.flat:
            self._normal, self.origin = _unit(tuple(map(float, support.normal))), tuple(map(float, support.origin))
        elif self.kind is not None:
            self.origin, self.axis = tuple(map(float, support.origin)), tuple(map(float, support.axis))
            if self.kind is Cylinder:
                self.radius = self.start = float(support.radius)
                self.slope = 0.
            else:
                self.start = float(support.radius_start)
                self.slope = (float(support.radius_end) - self.start) / float(support.height)

    def _radial(self, point):
        offset = _step(self.origin, point)
        along = _dot(offset, self.axis)
        return tuple(a - along * b for a, b in zip(offset, self.axis))

    def normal(self, point):
        if self.flat or self.kind is None:
            return self._normal if self.flat else None
        radial = _unit(self._radial(point))
        return None if radial is None else _unit(tuple(a - self.slope * b for a, b in zip(radial, self.axis)))

    def _rounding(self, point):
        """What the rounding of coordinates of this size can make of a distance from the surface."""
        size = [max(abs(a), abs(b)) for a, b in zip(self.origin, point)]
        if self.flat:                               # a coordinate along the plane does not count, however large
            return _ROUNDING * sum(abs(a) * b for a, b in zip(self._normal, size))
        across = [math.sqrt(max(0., 1. - a * a)) + abs(self.slope * a) for a in self.axis]
        return _ROUNDING * (self.start + sum(a * b for a, b in zip(across, size)))

    def _away(self, point):
        """Distance of a point from the surface; from a cone square to its axis."""
        offset = _step(self.origin, point)
        if self.flat:
            return abs(_dot(offset, self._normal))
        return abs(math.hypot(*self._radial(point)) - self.start - self.slope * _dot(offset, self.axis))

    def continues(self, other, point, near):
        """Whether two surfaces with one normal at a common point are the same there, and of one radius and slope."""
        if self.flat is not other.flat or None in (self.kind, other.kind):
            return False
        if any((away := item._away(point)) > near and away > near + item._rounding(point) for item in (self, other)):
            return False
        if self.flat:
            return True
        slope = math.copysign(other.slope, other.slope * _dot(self.axis, other.axis))             # along this axis
        one, two = (math.hypot(*item._radial(point)) for item in (self, other))
        return (abs(self.slope - slope) <= DIRECTION_TOLERANCE and (
                    abs(one - two) <= near or abs(one - two) <= near + sum((self._rounding(point), other._rounding(point))))
                and (None in (self.radius, other.radius) or abs(self.radius - other.radius) <= near)
                and _sine(self.axis, other.axis) <= DIRECTION_TOLERANCE)

    def at(self, face, other, point, near):
        """The plate ``face`` in the surface ``other`` as it leaves this one at ``point``."""
        one, two = (None, None) if other is None else (self.normal(point), other.normal(point))
        if one is None or two is None:
            return LinePlate(face, "unknown", None)
        sine, cosine = _sine(one, two), _dot(one, two)
        relation = ("angle" if sine > DIRECTION_TOLERANCE else
                    "continues" if (self.flat or cosine > 0) and self.continues(other, point, near) else "tangent")
        return LinePlate(face, relation, math.atan2(sine, cosine))


def plate_fields(model, source) -> PlateFields:
    """The fields of every plate of ``model``, from a plan or a survey of it. Read-only; the contract is that of the module."""
    if not isinstance(source, (IntersectionPlan, IntersectionSurvey)):
        raise GeometryError("plate fields need an intersection plan or an intersection survey")
    if model._transaction_journal is not None:
        raise GeometryError("plate fields cannot be read during a transaction of the model")
    if source.model_id != model.model_id or source.revision != model.revision or (
            isinstance(source, IntersectionPlan) and source.source_checksum != to_dict(model)["checksum"]["value"]):
        raise GeometryError("the intersection plan or survey is not of this model at its present revision")
    divided = _divided(model, source)
    surfaces = {face: _Surface(divided[face][2] if face in divided else item.surface) for face, item in model.faces.items()}
    plates, middles, coarse, numbers, straight = _divisions(model, divided, surfaces)
    curves = {face: plate._curves for face, plate in plates.items()}
    straight |= dict.fromkeys(_crowded(plates, curves, straight))
    cells, joined, unmatched = _joined(plates, middles, coarse, curves)
    short = _at_short_lines(plates, cells, curves)
    borders = [_border(item, plates, middles, joined, curves, coarse, numbers) for item in cells]
    touched, doubts = _touched(model, source, plates, surfaces, cells, borders, curves), _doubts(model, source, plates, surfaces)
    tied = _tied(plates, surfaces, touched, cells)
    proven = isinstance(source, IntersectionPlan)
    return PlateFields(source.model_id, source.revision, tuple(
        _field(item, *border, plates, not unmatched.isdisjoint(item), short, surfaces, touched, tied, doubts, proven, curves, straight)
        for item, border in zip(cells, borders)),
        tuple(_given(plate, straight) for plate in plates.values()),
        tuple(sorted(face for face in model.faces if face not in plates or not plates[face].cells)))


def _divided(model, source):
    """``(paths, cells, surface, length tolerance)`` per plate: of the source, or the outline."""
    found = {item.face_id: (item.paths, [(cell.outer, *cell.holes) for cell in item.cells], item.support, item.world_tolerance)
             for item in source.arrangements}
    for face in model.faces:
        if face in found:
            continue
        try:
            domain = MaterialDomain.from_model(model, face)
        except (GeometryError, ValueError, TypeError):
            continue                                # no outline on this kind of surface
        paths, loops = [], []
        for loop in domain.boundaries:
            loops.append(tuple((len(paths) + index, True) for index in range(len(loop))))
            paths += loop
        if loops:
            found[face] = paths, [tuple(loops)], domain.support, _face_arrangement_tolerance(model, domain)
    return found


def _given(plate, straight):
    """A plate with its lines as they are given: those that are straight with two points."""
    if not any(straight.get((plate.face, line.number)) for line in plate.lines):
        return plate
    return replace(plate, lines=tuple(_short(line, straight) for line in plate.lines))


def _short(line, straight):
    if len(line.points) == 2 or line.ends[0] == line.ends[1] or not straight[line.face, line.number]:
        return line
    return replace(line, points=(line.points[0], line.points[-1]))


def _points(curve):
    if isinstance(curve, (LinePath, LineRange)):
        points = (curve.start, curve.end) if isinstance(curve, LinePath) else np.asarray(curve.evaluate(_STATIONS[[0, -1]])).tolist()
        return tuple(tuple(map(float, point)) for point in points)
    return tuple(map(tuple, np.asarray(curve.evaluate(_STATIONS), dtype=float).tolist()))


def _straight(curve, points, tolerance):
    """Whether a curve is nowhere further than the tolerance from the line between its ends; None when that is not decided."""
    if len(points) == 2:
        return True
    chord, middle = _step(points[0], points[-1]), _step(points[0], points[len(points) // 2])
    far = 8 * _ROUNDING * max(abs(value) for point in (points[0], points[-1], middle) for value in point)
    if math.hypot(*_cross(chord, middle)) > (2 * tolerance + far) * math.hypot(*chord) > 0.:
        return False                                # as most curves are, and as what follows would find
    points = np.array(points)
    steps, rounding = points - points[0], _ROUNDING / 4 * np.max(np.abs(points), axis=0)
    long = math.hypot(*steps[-1])
    if not long:
        return False
    along = steps[-1] / long
    aside = np.array(_unit(_cross(along, np.eye(3)[np.argmin(np.abs(along))])))
    axes = np.array((along, aside, _cross(along, aside)))
    rounding = np.abs(axes) @ rounding              # a large coordinate counts only in its own direction

    def away(low, high):
        """The largest distance from the line that a box in these axes, at the start of the line, is certain to have."""
        return math.hypot(*np.maximum(0., np.maximum(-low, high - (long, 0., 0.)) - rounding))

    if any(away(step, step) > tolerance for step in steps @ axes.T):
        return False
    if isinstance(curve, EllipticArc) or isinstance(curve, BezierQuadricCurve) and isinstance(curve.first, PlaneRuledSupport):
        # A conic bends one way only. If both of its ends go ahead, its distance from the line rises and then falls, so that the one
        # at a middle point limits all others.
        ends, half = np.asarray(curve.derivative(np.array((0., 1.))), dtype=float) @ along, steps[len(steps) // 2]
        part = min(half @ along, long - half @ along) / long
        if np.min(ends) > 0. and part > 0. and away(axes @ half, axes @ half) <= part * tolerance:
            return True
    seen = _seen(curve, axes)
    if seen is None:
        return None
    left, count = deque([(0., 1.)]), 0
    while left:
        lower, upper = left.popleft()
        if away(*seen.bounds(lower, upper)) <= tolerance:
            continue
        middle, count = (lower + upper) / 2, count + 1
        at = np.asarray(seen.evaluate(middle), dtype=float).reshape(3)
        if away(at, at) > tolerance:
            return False
        if count > 200:
            return None
        left += [(lower, middle), (middle, upper)]
    return True


def _crowded(plates, curves, straight):
    """The curves that are straight for themselves, but with another line of a cell near them."""
    crowded = []
    for face, plate in plates.items():
        bent = {line.number for line in plate.lines if len(line.points) > 2 and straight[face, line.number]}
        if not bent:
            continue
        beside, size = defaultdict(set), plate.tolerance
        for loops in plate.cells:
            around = {index for loop in loops for index, _ahead in loop}
            for index in bent & around:
                beside[index] |= around - {index}
        used = sorted(set().union(*beside.values(), beside))
        boxes = np.array([_box(plate.lines[index], None if straight[face, index] else curves[face][index]) for index in used])
        for row, index in enumerate(used):
            if index in beside:                     # only those can be near whose boxes are
                near = np.all((boxes[:, 0] <= boxes[row, 1] + 4 * size) & (boxes[:, 1] >= boxes[row, 0] - 4 * size), axis=1)
                beside[index] &= {used[other] for other in np.flatnonzero(near).tolist()}
        crowded += [(face, index) for index, others in beside.items() if any(
            _near(plate.lines[index], plate.lines[other], None if straight[face, other] else curves[face][other], size)
            for other in sorted(others))]
    return crowded


def _box(line, curve):
    """The least and largest coordinates of the straight line between the ends of a line, or of its ``curve``."""
    if curve is None:
        return np.sort((line.points[0], line.points[-1]), axis=0)
    return np.array(curve.bounds(0., 1.), dtype=float)


def _near(line, other, curve, tolerance):
    """Whether two lines could touch if the first, and the other without ``curve``, become the straight lines between their ends.

    Neither moves by more than the tolerance. Where the straight lines are further apart than both can move, the lines never touch on
    the way there. Lines with a common corner go apart from there; it is enough that they have done so after half of the first one.
    """
    start, end = (np.array(line.points[index]) for index in (0, -1))
    long = math.dist(start, end)
    if not long:
        return True
    along = (end - start) / long
    aside = np.array(_unit(_cross(along, np.eye(3)[np.argmin(np.abs(along))])))
    axes = np.array((along, aside, _cross(along, aside)))
    first, last = (long / 2 if place in other.ends else 0. for place in line.ends)
    last = long - last
    if curve is None:
        if len(other.points) > 2:
            tolerance *= 2                          # it moves too
        one, two = ((np.array(point) - start) @ axes.T for point in (other.points[0], other.points[-1]))
        at = lambda part: one + part * (two - one)
        box = lambda lower, upper: (np.minimum(at(lower), at(upper)), np.maximum(at(lower), at(upper)))
    else:
        view = np.eye(4)
        view[:3, :3], view[:3, 3] = axes, -axes @ start
        try:
            seen = curve.transformed(view)
        except (GeometryError, AttributeError):
            return True
        at, box = lambda part: np.asarray(seen.evaluate(part), dtype=float).reshape(3), seen.bounds

    def away(low, high):
        """The least distance of a box from the line."""
        return math.hypot(max(0., low[0] - last, first - high[0]), *(max(0., low[axis], -high[axis]) for axis in (1, 2)))

    left, steps = deque([(0., 1.)]), 0
    while left:
        lower, upper = left.popleft()
        if away(*box(lower, upper)) > tolerance:
            continue
        middle, steps = (lower + upper) / 2, steps + 1
        point = at(middle)
        if steps > 200 or away(point, point) <= tolerance:
            return True
        left += [(lower, middle), (middle, upper)]
    return False


def _seen(curve, axes):
    """A curve in axes at its start: far from the origin its bounds in those of the model are much wider than a small curve."""
    view = np.eye(4)
    view[:3, :3] = axes
    view[:3, 3] = -axes @ np.asarray(curve.evaluate(0.), dtype=float)
    try:
        return curve.transformed(view)
    except (GeometryError, AttributeError):         # a curve that cannot be moved
        return None


def _divisions(model, divided, surfaces):
    """The :class:`PlateDivision` of each plate, per plate the place numbers of the middles of its lines (None: straight), the
    plates in one surface where the largest tolerance of them makes one place of two, numbers that are free, and for each line
    whether it is straight (None: not known). The lines are not yet as they are given: they have the points of a curve."""
    own = {face: {use.edge for loop in (item.loop, *item.holes) for use in loop} for face, item in model.faces.items()}
    faces_of, members_of = defaultdict(set), defaultdict(set)
    for face, edges in own.items():
        for edge in edges:
            faces_of[edge].add(face)
    for use in model.member_edge_uses.values():
        members_of[use.edge_id].add(use.member_id)
    flat, known, straight, wide = {}, {}, {}, {face: PLACE_FACTOR * float(item[3]) for face, item in divided.items()}
    for face, (paths, _cells, _surface, _tolerance) in divided.items():
        surface, known[face] = surfaces[face], []
        for path in paths:
            edge, others, members = path.source_edge, set(path.owners), set(path.member_ids)
            if edge is not None:                    # the planner does not repeat what already uses an edge of the plate
                members |= members_of.get(edge, set())
                if edge in own[face]:
                    others |= faces_of[edge]
            others.discard(face)
            points = _points(path.curve)
            straight[face, len(known[face])] = _straight(path.curve, points, min(wide[other] for other in (face, *others) if other in wide))
            if others:
                middle = points[CURVE_POINTS // 2] if len(points) > 2 else tuple((a + b) / 2 for a, b in zip(*points))
            met = []
            for other in sorted(others):
                item = flat.get((face, other))
                if item is None:
                    item = surface.at(other, surfaces.get(other), middle, min(wide[face], wide.get(other, wide[face])))
                    if item.relation == "angle" and surface.flat and surfaces[other].flat:
                        flat[face, other] = item    # the same along every line
                met.append(item)
            kind = ("joint" if members or any(item.relation != "continues" for item in met) else "seam" if met else
                    "boundary" if edge in own[face] else "helper" if path.decomposition else "unexplained")
            known[face].append((kind, points, edge, tuple(sorted(members)), tuple(met)))

    # Plates that continue each other share their places, with the largest tolerance of them. The others keep their own, so that
    # a large plate somewhere in the model changes nothing on a small one.
    parent = {face: face for face in known}
    for face, lines in known.items():
        for other in {item.face for line in lines for item in line[4] if item.relation == "continues"} & parent.keys():
            parent[_root(parent, face)] = _root(parent, other)
    group = {face: _root(parent, face) for face in known}
    tolerance, least = defaultdict(float), defaultdict(lambda: math.inf)
    for face, number in group.items():
        tolerance[number], least[number] = max(tolerance[number], wide[face]), min(least[number], wide[face])
    groups = [group[face] for face, lines in known.items() for _line in lines for _ in range(3)]
    places = [point for lines in known.values() for line in lines for point in (line[1][0], line[1][-1], line[1][len(line[1]) // 2])]
    found = same_places(places, [tolerance[number] for number in groups], groups)
    numbers = iter(found)
    plates, middles = {}, {}
    for face, lines in known.items():
        made, middles[face] = [], []
        for number, (kind, points, edge, members, met) in enumerate(lines):
            made.append(FieldLine(face, number, kind, points, (next(numbers), next(numbers)), edge, members, met))
            middle = next(numbers)
            middles[face].append(None if straight[face, number] else middle)
        plates[face] = PlateDivision(face, divided[face][2], wide[face], tuple(made), tuple(divided[face][1]), surfaces[face],
                                    tuple(path.curve for path in divided[face][0]))
    # Where the smallest tolerance of a group gives other places than the largest one.
    mixed = [index for index, number in enumerate(groups) if least[number] < tolerance[number]]
    sizes = defaultdict(lambda: (set(), set(), set()))
    for index, number in zip(mixed, same_places([places[index] for index in mixed], [least[groups[index]] for index in mixed],
                                                [groups[index] for index in mixed])):
        for known_, item in zip(sizes[groups[index]], (found[index], number, (found[index], number))):
            known_.add(item)
    coarse = {number for number, (one, two, both) in sizes.items() if not len(one) == len(two) == len(both)}
    return plates, middles, {face for face in known if group[face] in coarse}, count(max(found, default=0) + 1), straight


def same_places(points, tolerance, groups=None):
    """Numbers for points, equal only for points that all lie within ``tolerance`` of each other in every coordinate.

    Points of different ``groups`` are different places. ``tolerance`` may be a list, with one value per point: in a place the
    smallest one counts. The order of the points decides nothing.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    tolerance = np.broadcast_to(np.asarray(tolerance, dtype=float), len(points))
    numbers, count = np.zeros(len(points), dtype=np.int64) if groups is None else np.array(groups, dtype=np.int64), 0
    while len(points):
        for axis in range(3):                       # again until nothing changes: only points of one place may link two others
            order = np.lexsort((tolerance, points[:, axis], numbers))
            wide = tolerance[order]
            wide[1:] = np.minimum(wide[1:], wide[:-1])
            steps = ((np.diff(points[order, axis], prepend=points[order[:1], axis]) > wide)
                     | (np.diff(numbers[order], prepend=numbers[order[:1]]) > 0))
            numbers[order] = np.cumsum(steps)
        found = int(numbers.max()) + 1
        if found == count:
            break
        count = found
    # Points may still hang together in a chain that is longer than the tolerance.
    order = np.argsort(numbers, kind="stable")
    starts = np.flatnonzero(np.diff(numbers[order], prepend=-1))
    long = np.zeros(len(starts), dtype=bool)
    if len(starts):
        long = np.any(np.maximum.reduceat(points[order], starts) - np.minimum.reduceat(points[order], starts)
                      > np.minimum.reduceat(tolerance[order], starts)[:, None], axis=1)
    for group in np.flatnonzero(long).tolist():
        left = np.flatnonzero(numbers == group)
        ranks = []
        for axis in range(3):                       # what differs by rounding only counts as level, or it would decide the order
            order = np.argsort(points[left, axis])
            ranks.append(np.empty(len(left), dtype=np.int64))
            ranks[-1][order] = np.cumsum(np.diff(points[left, axis][order], prepend=-math.inf) > 1e-3 * np.min(tolerance[left]))
        left = left[np.lexsort((*points[left].T, *ranks, tolerance[left]))]
        while len(left):
            size, near = tolerance[left[0]], np.zeros(len(left), dtype=bool)                             # the least that is left
            low = high = points[left[0]]
            for index in np.flatnonzero(np.all(np.abs(points[left] - low) <= size, axis=1)).tolist():
                under, over = np.minimum(low, points[left[index]]), np.maximum(high, points[left[index]])
                if np.all(over - under <= size):
                    low, high, near[index] = under, over, True
            numbers[left[near]] = count
            left, count = left[~near], count + 1
    return numbers.tolist()


def _root(parent, item):
    while parent[item] != item:
        parent[item] = item = parent[parent[item]]
    return item


def _alike(one, two, middles, tolerance):
    """Whether two lines have the same ends and middle."""
    middles = [None if middles[line.face][line.number] is None else line.points[len(line.points) // 2] for line in (one, two)]
    near = lambda a, b: all(abs(x - y) <= tolerance for x, y in zip(a, b))
    return (middles[0] is None) == (middles[1] is None) and (middles[0] is None or near(*middles)) and any(
        near(one.points[0], points[0]) and near(one.points[-1], points[-1]) for points in (two.points, two.points[::-1]))


def _joined(plates, middles, coarse, curves):
    """The cells of each field with their lines, the lines that are none of it, and the cells at a seam that has no partner."""
    users, seams, parent = defaultdict(list), defaultdict(list), {}
    for face, plate in plates.items():
        for number, loops in enumerate(plate.cells):
            parent[face, number] = face, number
            for loop in loops:
                for index, _forward in loop:
                    users[face, index].append((face, number))
                    if plate.lines[index].kind == "seam":
                        seams[frozenset(plate.lines[index].ends), middles[face][index]].append((face, number))
    joined, unmatched, lines, little = set(), set(), defaultdict(list), []
    for (face, index), cells in users.items():
        line = plates[face].lines[index]
        if line.kind == "helper" and len(cells) == 2:
            parent[_root(parent, cells[0])] = _root(parent, cells[1])
            joined.add((face, index))
        elif line.kind == "seam":
            beyond = _continued(line, plates)
            if face in coarse:                      # the places are too large here: with the tolerance of the two plates alone
                others = [cell for other in beyond for item in plates[other].lines if item.kind == "seam" and _alike(
                    line, item, middles, max(plates[face].tolerance, plates[other].tolerance)) for cell in users.get((other, item.number), ())]
            else:
                others = [cell for cell in seams[frozenset(line.ends), middles[face][index]] if cell[0] in beyond]
            least, most = (of([plates[item].tolerance for item in (face, *beyond)]) for of in (min, max))
            if len(others) != 1 or len(cells) != 1:
                if not _within(line, curves, most):
                    unmatched.update(cells)
            elif _within(line, curves, least):
                little.append(((face, index), cells[0], others[0]))
            else:
                parent[_root(parent, cells[0])] = _root(parent, others[0])
                joined.add((face, index))
        for cell in cells:
            lines[cell].append((face, index))
    joined.update(key for key, one, other in little if _root(parent, one) == _root(parent, other))
    groups = defaultdict(dict)
    for cell in sorted(parent):
        groups[_root(parent, cell)][cell] = lines[cell]
    return list(groups.values()), joined, unmatched


def _continued(line, plates):
    """The plates that go on in the same surface at a line."""
    return {item.face for item in line.plates if item.relation == "continues" and item.face in plates}


def _at_short_lines(plates, cells, curves):
    """The cells on both sides of a line that is too short for a plate of a field there or one that continues it."""
    short, users = set(), defaultdict(list)
    for keys in cells:
        for cell, used in keys.items():
            for key in used:
                users[key].append(cell)
    for keys in cells:
        size = max(plates[face].tolerance for face, _number in keys)
        for used in keys.values():
            for face, index in used:
                line = plates[face].lines[index]; beyond = _continued(line, plates)
                if _within(line, curves, max([size, *(plates[other].tolerance for other in beyond)])):
                    short.update(users[face, index])
                    for other in beyond:            # a larger plate may not have this line
                        short.update(_beside(plates[other], line, curves))
    return short


def _beside(plate, line, curves):
    """The cells of a plate that a short line of another one touches; all of them if none is found."""
    ends, size = np.array((line.points[0], line.points[-1])), 2 * plate.tolerance
    near = {item.number for item in plate.lines if any(_passes(item, curves, end, size)[0] in (True, None) for end in ends)}
    every = {(plate.face, number): {index for loop in loops for index, _ahead in loop} for number, loops in enumerate(plate.cells)}
    return {cell for cell, lines in every.items() if not lines.isdisjoint(near)} or set(every)


def _touched(model, source, plates, surfaces, cells, borders, curves):
    """The contacts of each plate that no line of its fields reaches; the planner ties them to the outline with helper cuts."""
    contacts = [(contact.position, (contact.face_id,), tuple(sorted({member for member, _at in contact.member_parameters})))
                for contact in source.contacts]
    contacts += [(contact.position, contact.face_ids, ()) for contact in source.face_contacts]
    contacts += _corners(model, plates, surfaces)
    if not contacts:
        return {}
    lines = defaultdict(dict)
    for item, (border, inside, *_rest) in zip(cells, borders):
        for face in {face for face, _number in item}:
            lines[face].update(((line.face, line.number), line) for line in (*border, *inside))
    reached, touched = {}, defaultdict(list)
    for position, faces, members in contacts:
        for face in faces:
            if face not in plates:
                continue
            if face not in reached:
                reached[face] = np.array([line.points[end] for line in lines[face].values() for end in (0, -1)], dtype=float).reshape(-1, 3)
            at, tolerance = _onto(plates[face], position), plates[face].tolerance
            if np.any(np.all(np.abs(reached[face] - at) <= tolerance, axis=1)) or any(
                    _passes(line, curves, at, tolerance)[0] for line in lines[face].values()):
                continue
            touched[face].append((at, tuple(position), members, {other for other in faces if other != face}))
    made = {}
    for face, found in touched.items():
        places = defaultdict(list)
        for number, item in zip(same_places([item[0] for item in found], plates[face].tolerance), found):
            places[number].append(item)
        made[face] = [FieldContact(face, min(item[1] for item in place), *(tuple(sorted(set().union(*(item[index] for item in place))))
                                                                           for index in (2, 3))) for place in places.values()]
    return made


def _tied(plates, surfaces, touched, fields):
    """Per curved plate, for the position of each contact, the cells that the planner tied it to: with a line that ends there.
    Without any, all cells of a plate with one field; none otherwise."""
    found = {}
    for face, contacts in touched.items():
        if surfaces[face].flat:
            continue
        plate, users = plates[face], defaultdict(set)
        for number, loops in enumerate(plate.cells):
            for loop in loops:
                for index, _ahead in loop:
                    users[index].add((face, number))
        ends = np.array([plate.lines[index].points[end] for index in users for end in (0, -1)], dtype=float).reshape(-1, 3)
        cells, every = [item for item in users.values() for _end in (0, -1)], set().union(*users.values())
        alone = every if any(every <= item.keys() for item in fields) else set()
        found[face] = {contact.position: set().union(*(cells[index] for index in np.flatnonzero(
            np.all(np.abs(ends - contact.position) <= plate.tolerance, axis=1)).tolist())) or alone for contact in contacts}
    return found


def _onto(plate, point):
    """A contact in the plane of a flat plate: a corner of a large plate counts as on it from further away than the lines do."""
    normal, point = plate.normal(point) if isinstance(plate.surface, Plane) else None, np.asarray(point, dtype=float)
    return point if normal is None else point - np.dot(point - plate.surface.origin, normal) * np.array(normal)


def _passes(line, curves, point, tolerance):
    """``(whether a line passes through the place of a point, its points)``.

    The points lie so close together that the polyline passes the point on the same side as the line: each part of the curve is
    in a box that does not hold the point, and so is the chord of that part. None when that could not be reached.
    """
    if len(line.points) == 2:
        low, high = 0., 1.
        for a, b, at in zip(*line.points, point):
            if a == b:
                low = low if abs(at - a) <= tolerance else 2.
            else:
                one, two = sorted(((at - tolerance - a) / (b - a), (at + tolerance - a) / (b - a)))
                low, high = max(low, one), min(high, two)
        return low <= high, line.points
    curve, left, stations, open_ = curves[line.face][line.number], deque([(0., 1.)]), [0., 1.], False
    while left:
        lower, upper = left.popleft()
        low, high = curve.bounds(lower, upper)
        if np.any(point < low - tolerance) or np.any(point > high + tolerance):
            continue
        if np.all(low >= point - tolerance) and np.all(high <= point + tolerance):
            return True, ()
        middle = (lower + upper) / 2
        if len(stations) > 2000:
            return None, ()
        if np.all(high - low <= tolerance / 4096) or not lower < middle < upper:
            open_ = True                            # along the edge of the place; another part may still pass
            continue
        stations.append(middle)
        left += [(lower, middle), (middle, upper)]
    if open_:
        return None, ()
    points = np.asarray(curve.evaluate(np.array(sorted(stations))), dtype=float).tolist()
    ahead = math.dist(points[0], line.points[0]) <= math.dist(points[-1], line.points[0])       # in a loop it may run the other way
    return False, tuple(map(tuple, points if ahead else points[::-1]))


def _corners(model, plates, surfaces):
    """Corners of warped plates on flat ones.

    The planner has a warped plate with four straight sides only when it lies on one side of every flat plate. Then it can
    meet one along a side, which the plan gives, or in a corner, which it does not.
    """
    flat = [face for face in plates if surfaces[face].flat]
    warped = [face for face in model.faces if face not in plates]
    if not flat or not warped:
        return []
    normals = np.array([surfaces[face].normal(None) for face in flat])
    origins = np.array([plates[face].surface.origin for face in flat], dtype=float)
    near_flat, corners = np.array([plates[face].tolerance for face in flat]), defaultdict(list)
    for face in warped:
        ring = {vertex for use in model.faces[face].loop for vertex in (model.edges[use.edge].start, model.edges[use.edge].end)}
        size = np.ptp([model.vertices[vertex].position for vertex in ring], axis=0)
        near = PLACE_FACTOR * model.tolerance.effective_length(float(np.linalg.norm(size)))
        for vertex in ring:
            corners[vertex].append((near, face))
    found = []
    for vertex, there in sorted(corners.items()):
        point = tuple(map(float, model.vertices[vertex].position))
        away = np.abs(np.einsum("ij,ij->i", normals, point - origins))
        for index in np.flatnonzero(away <= np.maximum(near_flat, max(there)[0])):          # which of them reach the point is not known yet
            touching = tuple(face for near, face in there if away[index] <= max(near_flat[index], near))
            found.append((point, (flat[index], *touching), ()))
    return found


def _doubts(model, source, plates, surfaces):
    """The doubts about each plate, in the order in which they were met."""
    found, everywhere = {face: {} for face in plates}, {}

    def add(code, faces, operands):
        """``faces`` None: every plate."""
        if faces is None:
            if code not in everywhere:
                everywhere[code] = {}
                for codes in found.values():
                    codes[code] = everywhere[code]
            everywhere[code].update(dict.fromkeys(operands))
        else:
            for face in faces:
                if face in found:
                    found[face].setdefault(code, {}).update(dict.fromkeys(operands))

    if isinstance(source, IntersectionPlan):
        there = {item.key for item in source.operands}
        there |= {("face", model.face_uses[use].face_id) for kind, number in there if kind == "sheet" for use in model.sheets[number].face_use_ids}
        compared = {"face": source.policy.face_connections, "member": source.policy.member_face_connections}
        missing = [item for kind, numbers in (("face", model.faces), ("member", model.members)) for number in sorted(numbers)
                   if (item := (kind, number)) not in there or not compared[kind]]
        if missing:
            add("not_compared", None, missing)
    else:
        divided = {face for face, _paths in source.loose}
        for code, items in (("refused_crossing", source.refused), ("approximate_crossing", source.approximate)):
            for item in items:
                faces = [number for kind, number in item.operands if kind == "face"]
                add(code, faces, item.operands)
                # What is refused by itself was compared with no plate. Only a plate in ``loose`` was: it was refused afterwards.
                if len(item.operands) < 2 and divided.isdisjoint(faces):
                    add("not_compared", None, item.operands)
    for name in ("interior_contacts", "cone_interior_contacts", "coincident_contacts", "skew_contacts"):
        for contact in getattr(source, name, ()):
            faces = _contact_faces(contact)
            add("special_contact", faces or found, [("face", face) for face in sorted(faces or ())])
    stored = {edge: {*record.face_ids, *getattr(record.provenance, "cone_faces", ())} for edge, record in model.interior_edges.items()}
    for edge in sorted({*stored, *getattr(source, "existing_cap_edges", ())}):      # a new plan does not find these again
        faces = sorted(stored.get(edge, set()) | set(model.faces_using_edge(edge)))
        add("special_contact", [face for face in faces if face in plates and all(line.edge != edge for line in plates[face].lines)]
            if faces else None, [("face", face) for face in faces])
    freeform = [("face", face) for face, item in model.faces.items() if isinstance(item.surface, NurbsSurface)]
    if freeform and isinstance(source, IntersectionPlan):       # a survey names what it cannot calculate
        add("freeform_plates", None, freeform)
    members = sorted({("member", use.member_id) for use in model.member_edge_uses.values()})
    if members:
        add("members_at_freeform", [face for face in plates if surfaces[face].kind is None], members)
    whole = {id(operands): tuple(operands) for operands in everywhere.values()}
    return {face: tuple(FieldDoubt(code, face, whole.get(id(operands)) or tuple(operands)) for code, operands in codes.items())
            for face, codes in found.items()}


def _contact_faces(contact):
    """The plates of a special contact; None when it does not say."""
    found = {number for name in ("face_ids", "faces") for number in getattr(contact, name, None) or () if type(number) is int}
    for owner in (contact, getattr(contact, "event", None)):
        for name in ("face_id", "plane_face_id", "cone", "cylinder"):
            number = getattr(owner, name, None)
            if type(number) is int:
                found.add(number)
    return found or None


def _within(line, curves, tolerance):
    """Whether a line is within one place as a whole, or not certain to be larger."""
    if any(abs(a - b) > tolerance for a, b in zip(line.points[0], line.points[-1])):
        return False
    if len(line.points) == 2:
        return True
    curve, points = curves[line.face][line.number], np.array(line.points)
    moved = _seen(curve, np.eye(3))
    if moved is not None:
        curve, points = moved, points - np.asarray(curve.evaluate(0.), dtype=float)
    low, high = points.min(axis=0), points.max(axis=0)          # what it has at least
    parts = [(0., 1., *curve.bounds(0., 1.))]
    for _ in range(200):                            # the parts that make it widest are divided, until it is known
        under, over = (of([part[index] for part in parts], axis=0) for of, index in ((np.min, 2), (np.max, 3)))
        axis = int(np.argmax(over - under))
        if over[axis] - under[axis] <= tolerance:
            return True
        for lower, upper, *_box in {min(parts, key=lambda part: part[2][axis])[:2], max(parts, key=lambda part: part[3][axis])[:2]}:
            middle = (lower + upper) / 2
            at = np.asarray(curve.evaluate(np.array((lower, middle, upper))), dtype=float)
            low, high = np.minimum(low, at.min(axis=0)), np.maximum(high, at.max(axis=0))
            if np.any(high - low > tolerance):
                return False
            parts = [part for part in parts if part[:2] != (lower, upper)]
            parts += [(*ends, *curve.bounds(*ends)) for ends in ((lower, middle), (middle, upper))]
    return True


def _border(cells, plates, middles, joined, curves, coarse, numbers):
    """The lines round a field, those inside it, and whether the places are too large to tell its lines apart."""
    lines = {(face, index): (plates[face].lines[index], middles[face][index])
             for keys in cells.values() for face, index in keys if (face, index) not in joined}
    faces, merged = {face for face, _number in cells}, False
    size = max(plates[face].tolerance for face in faces)
    if not coarse.isdisjoint(faces) and lines:      # with the tolerance of the plates of this field alone
        names = defaultdict(lambda: next(numbers))
        found = iter([names[number] for number in same_places([point for line, _middle in lines.values() for point in (
            line.points[0], line.points[-1], line.points[len(line.points) // 2])], size)])
        for key, (line, middle) in lines.items():
            ends, centre = (next(found), next(found)), next(found)
            lines[key] = replace(line, ends=ends), None if middle is None else centre
        for face in faces:
            if plates[face].tolerance < size:
                own = [line for line, _middle in lines.values() if line.face == face]
                merged |= len(set(same_places([line.points[end] for line in own for end in (0, -1)], plates[face].tolerance))) > len(
                    {end for line in own for end in line.ends})
    sides_of, border, inside = defaultdict(list), [], []
    for keys in cells.values():
        for face, index in keys:
            if (face, index) not in joined:
                line, middle = lines[face, index]
                if line.ends[0] != line.ends[1] or not _within(plates[face].lines[index], curves, size):
                    # Each of two plates in one surface has its own copy of a line on their seam.
                    shared = any(item.relation == "continues" for item in line.plates)
                    sides_of[(frozenset(line.ends), middle) if shared else (face, index)].append(line)
    for near in sides_of.values():
        for index, line in enumerate(near):         # the other side of a line is in the field too, or not
            copies = sum(_one_line(line, other) for number, other in enumerate(near) if number != index)
            merged |= copies > 1
            if not copies:
                border.append(line)
            elif line.kind != "seam":
                inside.append(line)
    return border, tuple(inside), merged


def _one_line(one, two):
    """Whether two lines with the same places are the two sides of one: the same line, or those of two plates that name each other."""
    if one.face == two.face:
        return one.number == two.number
    return all(any(item.face == other.face and item.relation == "continues" for item in line.plates) for line, other in ((one, two), (two, one)))


def _field(cells, border, inside, merged, plates, unmatched, short, surfaces, touched, tied, doubts, proven, curves, straight):
    faces = sorted({face for face, _number in cells})
    curved = not all(surfaces[face].flat for face in faces)
    undecided, whole = [doubt for face in faces for doubt in doubts[face]], tuple(("face", face) for face in faces)
    for face in faces:
        unknown = {item.face for line in (*border, *inside) if line.face == face for item in line.plates if item.relation == "unknown"}
        if unknown:
            undecided.append(FieldDoubt("unknown_relation", face, tuple(("face", other) for other in sorted(unknown))))
    if len(faces) > 1 and not curved and not _one_direction(surfaces[face].normal(None) for face in faces):
        undecided.append(FieldDoubt("not_one_plane", None, whole))
    if unmatched:
        undecided.append(FieldDoubt("seam_mismatch", None, whole))
    size = max(plates[face].tolerance for face in faces)
    loops, sides, shape, length, width = None if merged else _loops(border), (), "unknown", None, None
    if loops:
        if len(loops) > 1:
            around = {(face, index) for face, number in cells for index, _ahead in plates[face].cells[number][0]}
            loops = _ranked(loops, surfaces[faces[0]], around, curves, size)
    if loops:
        loops = [tuple(_short(line, straight) for line in loop) for loop in loops]
        sides = _sides(loops[0])
        shape, length, width = ("curved", None, None) if curved else _shape(sides)
    else:
        undecided.append(FieldDoubt("open_outline", None, whole))
    undecided += [FieldDoubt("straight_side", face, (("face", face),)) for face in sorted({
        line.face for line in border if straight[line.face, line.number] is None})]
    undecided += [FieldDoubt("short_line", face, (("face", face),)) for face in sorted({cell[0] for cell in short.intersection(cells)})]
    undecided += [FieldDoubt("contact_field", face, (("face", face),)) for face in faces if not all(tied.get(face, {}).values())]

    def holds(face, position):                      # of this plate, not of the field: which of its plates is touched
        if face in tied:
            return not tied[face][position] or not tied[face][position].isdisjoint(cells)
        at, normal = _onto(plates[face], position), surfaces[face].normal(None)
        return not loops or any(_holds(_outline(plates[face], number), at, normal, curves, plates[face].tolerance)
                                for owner, number in cells if owner == face)

    radius = None if any(surfaces[face].radius is None for face in faces) else surfaces[faces[0]].radius
    rolled = ()
    if radius is not None and not undecided and len(loops) == 1:
        given = loops[0], cells, plates, [surfaces[face] for face in faces], curves, size
        rolled = _rolled(*given)
        shape = "curved rectangle" if rolled else shape
        if not rolled:
            rolled = _rolled(*given, square=False)
            shape = _STRIP if rolled else shape
    contacts = tuple(contact for face in faces for contact in touched.get(face, ()) if holds(face, contact.position))
    return PlateField(tuple(cells), tuple(loops or ()), sides, curved, shape, length, width, radius,
                      tuple(_short(line, straight) for line in inside), contacts, tuple(undecided), proven and not undecided, *rolled)


def _turned(line):
    return FieldLine(line.face, line.number, line.kind, line.points[::-1], line.ends[::-1], line.edge, line.members, line.plates)


def _outline(plate, number):
    """The loops of a cell."""
    return [[plate.lines[index] if ahead else _turned(plate.lines[index]) for index, ahead in loop] for loop in plate.cells[number]]


def _loops(lines):
    """Closed loops of lines, each along its loop; None when a place does not have exactly two line ends."""
    at = defaultdict(list)
    for index, line in enumerate(lines):
        for end in line.ends:
            at[end].append(index)
    if any(len(ends) != 2 for ends in at.values()):
        return None
    left, loops = set(range(len(lines))), []
    for first in range(len(lines)):
        if first not in left:
            continue
        left.discard(first)
        loop, (start, place) = [lines[first]], lines[first].ends
        while place != start:
            index = next(item for item in at[place] if item in left)
            left.discard(index)
            line = lines[index]
            if line.ends[0] != place:
                line = _turned(line)
            loop.append(line)
            place = line.ends[1]
        loops.append(tuple(loop))
    return loops


def _ranked(loops, surface, around, curves, tolerance):
    """The loops in their order: those round the axis of a cylinder or cone, then the outline, then the others by size.

    The outline has only lines that are outlines of cells for the planner. If that is true of several loops, it is on a flat field the
    one that holds the others, and else the largest: the size is found with more and more points, until it is certain which one that
    is. None when it does not get so.
    """
    round_ = [surface.kind in (Cylinder, Cone) and abs(_turn(loop, surface, curves)) > math.pi for loop in loops]
    outer = [not turns and all((line.face, line.number) in around for line in loop) for loop, turns in zip(loops, round_)]
    if len(loops) == 2 and sum(outer) == 1 and not any(round_):
        return loops if outer[0] else loops[::-1]   # the sizes decide nothing
    sizes = [(0., 0.)] * 2                          # of two flat loops, one holds the other
    if len(loops) > 2 or not surface.flat:
        sizes = [_size(loop, None if turns else surface, curves, 4) for loop, turns in zip(loops, round_)]
    order = sorted(range(len(loops)), key=lambda index: (not round_[index], not outer[index], -sizes[index][0]))
    if sum(outer) > 1 and surface.flat:
        normal, able = surface.normal(None), [index for index in order if outer[index]]
        first = next((index for index in able if all(any(_side([loops[index]], np.array(line.points[0]), normal, curves, tolerance)
                                                         for line in loops[other]) for other in able if other != index)), None)
        if first is None:
            return None
        order.remove(first)
        order.insert(0, first)
    elif sum(outer) > 1 and surface.kind is not None and not any(round_):
        for power in range(4, 13):
            if power > 4:
                sizes = [_size(loop, surface, curves, power) if first else size for loop, first, size in zip(loops, outer, sizes)]
            (most, wrong), (next_, also), *_rest = sorted((size for size, first in zip(sizes, outer) if first), reverse=True)
            if most - next_ > 8 * max(wrong + also, *(doubt for (_size_, doubt), first in zip(sizes, outer) if first)):
                break
        else:
            return None
        order.sort(key=lambda index: (not outer[index], -sizes[index][0]))
    kept = max(1, sum(round_))                      # the others are openings, however they are made
    return [loops[index] for index in order[:kept] + sorted(order[kept:], key=lambda index: -sizes[index][0])]


def _traced(line, curves, power):
    """Points of a line along its loop, in parts without a knot: 2 ** power steps in each of them. A straight line has one step."""
    if len(line.points) == 2:
        return [np.array(line.points)]
    curve = curves[line.face][line.number]
    spline = curve.pcurve if isinstance(curve, CurveOnSurface) else curve
    stops = [0., 1.]
    if isinstance(spline, NurbsCurve):
        start, end = spline.domain
        stops = sorted({0., 1., *((knot - start) / (end - start) for knot in spline.knots if min(start, end) < knot < max(start, end))})
    if len(stops) == 2 and 2 ** power == CURVE_POINTS - 1:
        return [np.array(line.points)]
    steps = np.linspace(0., 1., 2 ** power + 1)
    at = np.concatenate([low + (high - low) * steps for low, high in zip(stops, stops[1:])])
    points, ends = np.asarray(curve.evaluate(at), dtype=float), np.asarray(curve.evaluate(_STATIONS[[1, -2]]), dtype=float)
    if math.dist(ends[1], line.points[1]) < math.dist(ends[0], line.points[1]):
        points = points[::-1]                       # in the loop the line runs the other way
    return np.split(points, len(stops) - 1)


def _turn(loop, surface, curves):
    """The angle of a loop round the axis."""
    radial = [[surface._radial(point) for point in part] for line in loop for part in _traced(line, curves, 4)]
    return sum(math.atan2(_dot(surface.axis, _cross(one, two)), _dot(one, two)) for steps in radial for one, two in zip(steps, steps[1:]))


def _size(loop, surface, curves, power):
    """``(area, how far it may be wrong)`` of a loop on a surface, or as it is seen where it is largest: with 2 ** power steps between
    the knots of its curves, extrapolated to steps without end. How far it may be wrong is the difference to half as many steps."""
    flat, start = surface is None or surface.kind in (Plane, None), loop[0].points[0]
    if flat and all(len(line.points) == 2 for line in loop):
        steps = [_step(start, line.points[0]) for line in loop]
        parts = [_cross(one, two) for one, two in zip(steps, steps[1:])]
        reach, far = max(abs(value) for step in steps for value in step), max(abs(value) for line in loop for value in line.points[0])
        return math.hypot(*(sum(part[axis] for part in parts) / 2 for axis in range(3))), _ROUNDING * len(loop) * reach * (reach + far)
    whole, wrong, start = 0., 0., np.array(start)
    for points in (part for line in loop for part in _traced(line, curves, power)):
        if flat:
            steps = points - start
            part = lambda step: np.cross(steps[:-1:step], steps[step::step]).sum(axis=0) / 2
        else:                                       # the area on the surface is the sum of height, weighted by the radius, times angle
            offset = points - surface.origin
            height = offset @ surface.axis
            radial, level = offset - np.outer(height, surface.axis), surface.start * height + surface.slope * height * height / 2
            angle = np.concatenate(([0.], np.cumsum(np.arctan2(np.cross(radial[:-1], radial[1:]) @ surface.axis,
                                                               np.einsum("ij,ij->i", radial[:-1], radial[1:])))))
            part = lambda step: np.array([(level[:-1:step] + level[step::step]) @ np.diff(angle[::step]) / 2])
        found, less = [part(2 ** order) for order in reversed(range((len(points) - 1).bit_length()))], None
        for order in range(1, len(found)):          # in the end ``less`` is what is found without the smallest steps
            less, found = found[0], [fine + (fine - rough) / (4 ** order - 1) for rough, fine in zip(found, found[1:])]
        whole = whole + found[0]
        wrong += 0. if less is None else float(np.linalg.norm(found[0] - less))
        wrong += _ROUNDING * float(np.max(np.abs(points)) * np.abs(np.diff(points, axis=0)).sum())
    return float(np.linalg.norm(whole)), wrong


def _sides(loop):
    ahead = [_unit(_step(*line.points)) if len(line.points) == 2 else None for line in loop]
    goes_on = [bool(one and two) and _sine(one, two) <= DIRECTION_TOLERANCE and _dot(one, two) > 0
               for one, two in zip(ahead[-1:] + ahead[:-1], ahead)]
    start = next((index for index, on in enumerate(goes_on) if not on), 0)
    groups = []
    for index in (*range(start, len(loop)), *range(start)):
        if groups and goes_on[index]:
            groups[-1].append(index)
        else:
            groups.append([index])
    found = []
    for group in groups:
        lines = tuple(loop[index] for index in group)
        found.append(FieldSide(
            lines, sum(math.dist(a, b) for line in lines for a, b in zip(line.points, line.points[1:])),
            len(lines[0].points) == 2 and (len(group) == 1 or _one_direction(ahead[index] for index in group)),
            lines[0].points[0], lines[-1].points[-1]))
    return tuple(found)


def _shape(sides):
    """Shape, length and width of a flat outline."""
    if not all(side.straight for side in sides):
        return "curved outline", None, None
    if len(sides) == 4:
        first, last = ([_unit(_step(*side.lines[index].points)) for side in sides] for index in (0, -1))
        if all(abs(_dot(first[i], last[i - 1])) <= DIRECTION_TOLERANCE for i in range(4)):
            lengths = [math.sqrt(_dot(step, step)) for step in (_step(side.start, side.end) for side in sides)]
            reach = [_dot(first[i], _step(sides[i - 1].end, sides[(i + 1) % 4].start)) for i in range(4)]
            if all(abs(reach[i] - reach[i + 2]) <= 1e-4 * min(reach[i], reach[i + 2]) for i in range(2)):
                # What differs by rounding only is the distance between the ends of the side.
                length, width = (one if abs(one - two) <= 1e-9 * two else two for one, two in zip(lengths[:2], reach))
                return "rectangle", max(length, width), min(length, width)
    return {3: "triangle", 4: "quadrilateral"}.get(len(sides), "polygon"), None, None


def _rolled(loop, cells, plates, surfaces, curves, size, square=True):
    """``(axial length, arc width, angle, axis)`` of an outline on a cylinder with two sides along the axis and two arcs across it.

    If not ``square``, of one with any two ends that go one way round the axis: without the length, but with the lengths of the sides and where
    the ends are.

    Empty when it is none, or when that is not certain. Lines are judged by their height along the axis and their angle round it,
    not by the kind of their curve; ``surfaces`` are those of the plates, ``size`` is the largest tolerance of these.
    """
    first, ends = surfaces[0], [point for line in loop for point in (line.points[0], line.points[-1])]
    along, heights = first.axis, [_dot(_step(first.origin, point), first.axis) for point in ends]
    height = (min(heights) + max(heights)) / 2
    middle = tuple(a + height * b for a, b in zip(first.origin, along))
    far = [max(map(abs, values)) for values in zip(*ends)]
    rounding = max(surface._rounding(far) for surface in surfaces)          # of a distance from the axis; the other one is of a height
    level = _ROUNDING * sum(abs(a) * max(most, abs(at)) for a, most, at in zip(along, far, first.origin))
    if rounding + level > min(plates[face].tolerance for face, _number in cells):
        return ()                                   # a radius so large, or a place so far away, that the numbers mean nothing
    axes = _frame(along)
    steps = [[_dot(step, axis) for axis in axes] for step in (_step(middle, point) for point in ends)]      # the last is the height
    turn = lambda one, two: math.atan2(one[0] * two[1] - one[1] * two[0], one[0] * two[0] + one[1] * two[1])

    def goes(line, way):
        """How far a line goes in a direction, from its ends alone, without what the rounding of their coordinates can make of that."""
        start, end = line.points[0], line.points[-1]
        found, much = _dot(_step(start, end), way), _ROUNDING * sum(abs(a) * max(abs(b), abs(c)) for a, b, c in zip(way, start, end))
        return math.copysign(max(0., abs(found) - much), found)

    # Per side whether it is an arc, which way it goes, its angle, its first and last end, how much each of its lines leans, and these.
    sides = []
    for line, one, two in zip(loop, steps[::2], steps[1::2]):
        across, rise = math.hypot(two[0] - one[0], two[1] - one[1]), _dot(_step(line.points[0], line.points[-1]), along)
        if len(line.points) == 2 and across <= DIRECTION_TOLERANCE * abs(rise) + rounding:
            arc, way, angle = False, rise > 0, 0.
            out = _unit(tuple(one[0] * a + one[1] * b for a, b in zip(*axes[:2])))
            lean = goes(line, _cross(along, out)) / rise, goes(line, out) / rise          # round the axis, and from it
        else:
            if square and abs(goes(line, along)) > 7. * DIRECTION_TOLERANCE * first.radius:
                return ()                           # it leans too much, whatever its angle is: that is below a full turn
            angle = _around(line, curves, axes, plates[line.face], square)        # also of a curve that looks straight
            if angle:
                angle = turn(one, two) + math.tau * round((angle - turn(one, two)) / math.tau)      # about the axis of the field
            if not angle:
                return ()
            arc, way = True, angle > 0
            lean = (goes(line, along) / first.radius / angle, 0.) if square else (0., 0.)
        if math.hypot(*lean) > DIRECTION_TOLERANCE:
            return ()
        if sides and sides[-1][:2] == [arc, way]:
            sides[-1][2:] = sides[-1][2] + angle, sides[-1][3], two, sides[-1][5] + [lean], sides[-1][6] + [line]
        else:
            sides.append([arc, way, angle, one, two, [lean], [line]])
    if len(sides) == 5 and sides[0][:2] == sides[4][:2]:        # the outline starts within a side
        _arc, _way, angle, one, _two, leans, lines = sides.pop()
        sides[0][2:4], sides[0][5:] = (sides[0][2] + angle, one), (leans + sides[0][5], lines + sides[0][6])
    if len(sides) != 4 or any(sides[i][0] == sides[i - 1][0] or sides[i][1] == sides[i - 2][1] for i in range(4)):
        return ()
    leans = [side[5] for side in sides]             # a corner differs from a right angle by the sum of the two that meet there
    if any(abs(leans[i - 1][-1][0] + leans[i][0][0]) > DIRECTION_TOLERANCE for i in range(4)) or any(
            math.dist(one, two) > DIRECTION_TOLERANCE for side in leans for one, two in combinations(sorted(set(side)), 2)):
        return ()
    lengths, angles = [], []
    for arc, _way, angle, one, two, _leans, _lines in sides:
        if arc:                                     # the pieces say how often it goes round, and its ends the rest
            angles.append(abs(turn(one, two) + math.tau * round((angle - turn(one, two)) / math.tau)))
        else:
            lengths.append(abs(two[2] - one[2]))
    if any(abs(one - two) > 1e-4 * min(one, two) for one, two in ((lengths, angles) if square else (angles,))):
        return ()
    length, angle, reach = sum(lengths) / 2, sum(angles) / 2, ()
    if not square:
        up = next(i for i, side in enumerate(sides) if side[:2] == [False, True])
        # So far a line can be from the first cylinder: on its own, and that of another plate with its radius and its axis (_one_cylinder).
        loose = size if len(surfaces) == 1 else 3 * size + DIRECTION_TOLERANCE * first.radius
        for _arc, way, *_more, lines in (sides[up - 1], sides[(up + 1) % 4]):               # the lower end, and the upper one
            found = [_heights(line, curves, along, middle, plates[line.face].tolerance) for line in lines]
            if not all(found) or not _across(
                    lines, way, curves, axes, middle, first.radius, min(plates[line.face].tolerance for line in lines)):
                return ()                           # not certain, or a part of an end is as good as along the axis
            reach += (min(low for low, _high in found), max(high for _low, high in found)),
        if reach[1][0] - reach[0][1] <= size and not _apart(
                sides[up - 1], sides[(up + 1) % 4], curves, axes, middle, size, first.radius, loose):
            return ()                               # the ends may meet
        lowest, highest = min(low for low, _high in reach), max(high for _low, high in reach)
        length, start = highest - lowest, middle
        middle = tuple(a + (lowest + highest) / 2 * b for a, b in zip(start, along))
        step = _step(start, middle); shift, doubt = _dot(step, along), _ROUNDING * (length + math.hypot(*step))
        reach = tuple((low - shift - doubt, high - shift + doubt) for low, high in reach)
    near = min(plates[face].tolerance for face, _number in cells) + DIRECTION_TOLERANCE * math.hypot(length, first.radius * angle)
    if first.radius * (math.tau - angle) <= size or any(abs(math.hypot(x, y) - first.radius) > near for x, y, _height in steps):
        return ()
    if len(surfaces) > 1 and not _one_cylinder(cells, plates, surfaces, middle, length, near):
        return ()
    if not square:
        return None, first.radius * angle, angle, (middle, along), tuple(lengths), reach
    return length, first.radius * angle, angle, (middle, along)


def _as_spline(curve, centre):
    """A conic span, an ellipse or a chord as the quadratic spline, or the line, that it is, with its places from ``centre``.

    None for a place too far away for a number. Any other curve is given as it is.
    """
    beside = lambda place: tuple((np.array(place) - centre).tolist())       # far away a place has fewer digits than its step from the axis
    if isinstance(curve, RationalConicSpan):        # exact
        a, b = curve.domain
        parts = [(a, 1), (1, b)] if min(a, b) < 1 < max(a, b) else [(a, b)]
        controls, weights = [], []
        for a, b in parts:                          # by quarter turns, the second one from its other end: weights from 1 to 2
            turned = max(a, b) > 1
            if turned:
                a, b = 1 / Fraction(a), 1 / Fraction(b)
            found = replace(curve, radial=tuple(-x for x in curve.radial) if turned else curve.radial, domain=(a, b))._bezier_controls(0, 1)
            skip = min(1, len(controls))            # the two have their common point once
            try:
                controls += [tuple(float(x - Fraction(c)) for x, c in zip(point, centre.tolist())) for point in found[skip:]]
            except OverflowError:                   # a place too far away for a number, also of a control point alone
                return None
            weights += list(map(float, (1 + a * a, 1 + a * b, 1 + b * b)))[skip:]
        return SimpleNamespace(degree=2, controls=controls, weights=weights, domain=(0., float(len(parts))),
                               knots=(0.,) * 3 + (1.,) * (2 * len(parts) - 2) + (float(len(parts)),) * 3)
    if isinstance(curve, EllipticArc):
        u, v, begin, sweep, middle = curve.u_vector, curve.v_vector, curve.start_angle, curve.sweep_angle, beside(curve.center)
        at = lambda turn, size=1.: [a + size * (math.cos(turn) * b + math.sin(turn) * c) for a, b, c in zip(middle, u, v)]
        count = math.ceil(abs(sweep) / (math.pi / 2)); half = sweep / count / 2
        return SimpleNamespace(
            degree=2, knots=(0., 0., 0., *(float(k) for k in range(1, count) for _twice in range(2)), *(float(count),) * 3), domain=(0., count),
            controls=[at(begin + k * half, 1. / math.cos(half) if k % 2 else 1.) for k in range(2 * count + 1)],
            weights=[math.cos(half) if k % 2 else 1. for k in range(2 * count + 1)])
    return curve


def _heights(line, curves, along, middle, tolerance):
    """The least and the greatest position of the whole line in the direction ``along`` from ``middle``, at most the tolerance too wide.

    Of an ellipse they follow from its axes. A spline lies between its control values, and is halved until these are near enough.
    None when they do not get so.
    """
    curve, ends = curves[line.face][line.number], [_step(middle, point) for point in (line.points[0], line.points[-1])]
    known, doubt = [_dot(step, along) for step in ends], _ROUNDING * max(math.hypot(*step) for step in ends)
    if isinstance(curve, EllipticArc):
        step = _step(middle, curve.center)
        level, a, b = (_dot(vector, along) for vector in (step, curve.u_vector, curve.v_vector))
        low, high = sorted((curve.start_angle, curve.start_angle + curve.sweep_angle)); top, size = math.atan2(b, a), math.hypot(a, b)
        known += [level + a * math.cos(turn) + b * math.sin(turn) for turn in (low, high)]
        # Its tops are half a turn apart. One beside an end, within rounding, is as high as that end.
        known += [level + (-size if half % 2 else size) for half in range(
            math.ceil((low - top) / math.pi - 1e-12), math.floor((high - top) / math.pi + 1e-12) + 1)]
        doubt += _ROUNDING * math.hypot(*step) + _unsure(curve)
    elif not isinstance(curve, (LinePath, LineRange)):              # of a chord they are at its ends
        parts, start = _parts(line, curves, _frame(along), middle), doubt
        if parts is None:
            return None
        least, most = min(known), max(known)
        while parts:
            values, wrong, halved = parts.pop()
            at = (values[:, 2] / values[:, 3]).tolist(); least, most = min(least, at[0], at[-1]), max(most, at[0], at[-1])
            if least - tolerance / 4 <= min(at) and max(at) <= most + tolerance / 4:
                known += min(at), max(at)
                doubt = max(doubt, start + wrong[1][0] + wrong[1][1] * halved)
            elif halved == 40:
                return None
            else:
                parts += [(half, wrong, halved + 1) for half in _halves(values)]
    return (min(known) - doubt, max(known) + doubt) if 4 * doubt <= tolerance else None


def _unsure(curve):
    """How wrong rounding can make the places of an ellipse: more, the further its angles are from 0. Nothing for another curve."""
    if not isinstance(curve, EllipticArc):
        return 0.
    size = math.hypot(*curve.u_vector) + math.hypot(*curve.v_vector)
    return _ROUNDING * size * (1. + abs(curve.start_angle) + abs(curve.sweep_angle))


def _across(lines, way, curves, axes, middle, radius, tolerance):
    """Whether an end leans from the axis everywhere: it goes one way round, by ``_STEEP`` of its rise or more, but for parts that are no longer
    than a tolerance together, in all lines of the end.

    A part does so when the control values of the one less ``_STEEP`` of the other are not below 0. Else it is halved. The way round is the
    angle times ``radius``. ``way`` is whether the lines go to larger angles, as the outline has them.
    """
    def gentle(curve):
        """Whether an ellipse is about a circle round the axis, as seen along it, and rises for its angle by less than half of what it may."""
        (a, b, rise), (c, d, more), centre = ([_dot(vector, axis) for axis in axes] for vector in (
            curve.u_vector, curve.v_vector, _step(middle, curve.center)))
        half, part = (a * a + b * b + c * c + d * d) / 2, math.hypot(a * a + b * b - c * c - d * d, 2 * (a * c + b * d)) / 2       # its axes squared
        wrong = max(abs(math.sqrt(max(0., size)) - radius) for size in (half + part, half - part)) + math.hypot(*centre[:2])
        return wrong <= radius / 100 and 2 * _STEEP * math.hypot(rise, more) <= radius

    left = []
    for line in lines:
        if not (isinstance(curves[line.face][line.number], EllipticArc) and gentle(curves[line.face][line.number])):
            parts = [values for values, _wrong, _halved in _parts(line, curves, axes, middle)]
            start, ends = [_dot(_step(middle, line.points[0]), axis) for axis in axes], [
                (value[:3] / value[3]).tolist() for value in (parts[0][0], parts[-1][-1])]
            turned = math.dist(start, ends[0]) > math.dist(start, ends[1])              # it is stored from its other end
            left += parts if turned != way else [values[::-1] for values in parts]

    def steep(values):
        """How long a part is at most, by its control points, or 0. when it leans."""
        rows, turns, rises = values.tolist(), *([0.] * (2 * len(values) - 2) for _which in range(2))
        base = rows[0][2] / rows[0][3]; heights = [row[2] / row[3] - base for row in rows]
        places = [(row[0] / row[3], row[1] / row[3], height) for row, height in zip(rows, heights)]
        # The product of a place and its step is the angle times the square of its distance from the axis: that is no more than of these.
        scale = radius / max(x * x + y * y for x, y, _height in places)
        for a, b, share in _product(len(rows) - 1, len(rows) - 2):
            p, q, r = rows[a], rows[b], rows[b + 1]
            turns[a + b] += share * scale * (p[0] * (r[1] - q[1]) - p[1] * (r[0] - q[0]))
            rises[a + b] += share * _STEEP * p[3] * (r[3] * (heights[b + 1] - heights[a]) - q[3] * (heights[b] - heights[a]))
        return 0. if all(abs(rise) <= turn for turn, rise in zip(turns, rises)) else sum(map(math.dist, places, places[1:]))

    left = [(steep(values), values) for values in left]
    for _part in range(2000):
        left = [part for part in left if part[0]]
        if sum(part[0] for part in left) <= tolerance:
            return True
        most = max(range(len(left)), key=lambda index: left[index][0])
        left += [(steep(half), half) for half in _halves(left.pop(most)[1])]
    return False


def _parts(line, curves, axes, middle):
    """The control values of each span of a line, as :func:`_in_frame` has them from ``middle``, how wrong rounding can make them, and 0.

    That is, over their weight, ``(at first, more for each time that they are halved)`` of what is across the axis and of the heights: only the
    change to ``axes`` mixes the two. None for a place too far away, or a weight that is not above 0.
    """
    curve = curves[line.face][line.number]
    if isinstance(curve, (LinePath, LineRange)):    # a chord
        curve = SimpleNamespace(degree=1, controls=(line.points[0], line.points[-1]), weights=None, knots=(0., 0., 1., 1.), domain=(0., 1.))
    middle = np.array(middle); spline = _as_spline(curve, middle)
    if spline is None:
        return None
    degree, knots, controls, spans = _in_frame(spline, np.array(axes), middle if spline is curve else np.zeros(3))
    if not controls[:, 3].min() > 0.:
        return None

    def sizes(rows):
        """The largest distance from the axis, and the largest height, of control values."""
        places = rows[:, :3] / rows[:, 3:]; return float(np.linalg.norm(places[:, :2], axis=1).max()), float(np.abs(places[:, 2]).max())

    found, unsure = [], _unsure(curve)
    for low, high, span in spans:
        values = _part(controls, knots, degree, low, high, span, exact=True); whole = sizes(controls[span - degree:span + 1])
        mixed, more = unsure + _ROUNDING * math.hypot(*whole), _ROUNDING * (degree + 1)             # each value takes 2 roundings per degree
        found.append((values, tuple((mixed + more * one, more * two) for one, two in zip(whole, sizes(values))), 0))
    return found


def _halves(values):
    """The control values of the two halves of a part. Means of values with positive weights keep their digits, however uneven these are."""
    low, high = [values[0]], [values[-1]]
    while len(values) > 1:
        values = (values[:-1] + values[1:]) / 2
        low.append(values[0]); high.append(values[-1])
    return np.array(low), np.array(high[::-1])


def _apart(lower, upper, curves, axes, middle, place, radius, loose):
    """Whether the two ends of a field on a cylinder are certain to be further apart than a place, the upper one above the lower one.

    Each part of a line lies within the angles and the heights of its control values. Two parts with angles in common are to have a place
    between their heights, or between what these are above a common slope; they are halved until they do. False when they get as small as a
    place, or are too many.
    """
    x, y = lower[3][:2]
    turn = lower[2] / 2; ahead = math.cos(turn) * x - math.sin(turn) * y, math.sin(turn) * x + math.cos(turn) * y         # half of the angle

    def box(values, wrong, halved):
        """``(size, least and greatest angle, least and greatest height, what it holds)``"""
        rows, much, found, points = values.tolist(), [first + more * halved for first, more in wrong], (0., 0., 0., 0.), ()
        (x, y, *_first), size = rows[0], math.inf
        if all(row[0] * x + row[1] * y > 0. for row in rows):       # else it is halved, whatever it is
            first = math.atan2(ahead[0] * y - ahead[1] * x, ahead[0] * x + ahead[1] * y)
            turns = [first + math.atan2(x * row[1] - y * row[0], x * row[0] + y * row[1]) for row in rows]
            heights = [row[2] / row[3] for row in rows]
            found = min(turns) - 2 * much[0] / radius, max(turns) + 2 * much[0] / radius, min(heights) - much[1], max(heights) + much[1]
            size = max(radius * (found[1] - found[0]), found[3] - found[2])
            points = [(row[0] / row[3], row[1] / row[3], z) for row, z in zip(rows, heights)]
        return size, *found, (values, wrong, halved), points, much

    def sloped(one, two):
        """Whether two parts are a place apart above a slope in the direction round the axis there, the mean of their own."""
        (x, y, _z), slope = one[6][0], 0.
        size = math.hypot(x, y); x, y = -y / size, x / size
        across = [[x * point[0] + y * point[1] for point in part[6]] for part in (one, two)]
        for part, at in zip((one, two), across):
            if at[0] == at[-1]:
                return False
            slope += (part[6][-1][2] - part[6][0][2]) / (at[-1] - at[0]) / 2
        # At one angle the two are as far from the axis but for ``loose`` each, which is something in this direction away from there.
        wide = min(1., one[2] - one[1] + two[2] - two[1])
        much = sum(part[7][1] + abs(slope) * part[7][0] for part in (one, two)) + place + 2 * loose * abs(slope) * wide
        below, above = ([point[2] - slope * t for point, t in zip(part[6], at)] for part, at in zip((one, two), across))
        return max(below) + much < min(above)

    ends = [[box(*part) for line in side[6] for part in _parts(line, curves, axes, middle)] for side in (lower, upper)]
    above, slack = np.array([part[:5] for part in ends[1]]), place / radius
    left = []
    for one in ends[0]:                             # those with angles in common; the same angle can be half a turn on either side
        away = np.abs((above[:, 1] + above[:, 2] - one[1] - one[2]) / 2 + math.pi) % math.tau - math.pi
        near = np.abs(away) <= (above[:, 2] - above[:, 1] + one[2] - one[1]) / 2 + 2 * slack
        left += [(one, ends[1][index]) for index in np.flatnonzero(near | ~np.isfinite(above[:, 0] + one[0]))]
    for _pair in range(len(left) + 20000):
        if not left:
            return True
        one, two = left.pop()
        if one[0] < math.inf and two[0] < math.inf and (one[4] + place < two[3] or all(
                one[2] + slack < two[1] + full or two[2] + full + slack < one[1] for full in (-math.tau, 0., math.tau)) or sloped(one, two)):
            continue
        larger = max(one, two, key=lambda item: item[0])
        if larger[0] <= place or larger[5][2] == 60:
            return False
        values, wrong, halved = larger[5]
        halves = [box(half, wrong, halved + 1) for half in _halves(values)]
        left += [(half, two) for half in halves] if larger is one else [(one, half) for half in halves]
    return False


@lru_cache(maxsize=32)
def _frame(along):
    """Two directions across this one, and itself."""
    least = min(range(3), key=lambda axis: abs(along[axis]))
    aside = _unit(_cross(along, tuple(float(axis == least) for axis in range(3))))
    return aside, _cross(along, aside), along


def _around(line, curves, axes, plate, level=True):
    """The angle of a line of a plate on a cylinder round the axis, the last of ``axes``.

    None when the line is not certain to stay on the cylinder, between the heights of its ends and to go one way, all within the tolerance.
    That is asked on the cylinder of its own plate, the axis of which may part a little from that of the field. If not ``level``, its heights
    are not asked.
    """
    curve, start, own, tolerance = curves[line.face][line.number], line.points[0], plate._facts, plate.tolerance
    if isinstance(curve, (LinePath, LineRange)):    # a chord: its ends and its point nearest to the axis are to be on the cylinder
        one, two = own._radial(start), own._radial(line.points[-1]); step = _step(one, two)
        part = min(1., max(0., -_dot(one, step) / (_dot(step, step) or 1.)))
        if any(abs(math.hypot(*at) - own.radius) > tolerance for at in (one, two, [a + part * b for a, b in zip(one, step)])):
            return None
        return math.atan2(_dot(_cross(one, two), axes[2]), _dot(one, two))
    if not isinstance(curve, (EllipticArc, RationalConicSpan, NurbsCurve, BezierPath)):
        return None
    centre = np.array(start) - own._radial(start)
    if isinstance(curve, EllipticArc):
        u, v, sweep = curve.u_vector, curve.v_vector, curve.sweep_angle
        rises = _dot(u, own.axis), _dot(v, own.axis)
        flat = [[a - rise * b for a, b in zip(vector, own.axis)] for vector, rise in zip((u, v), rises)]        # as seen along the axis
        wrong = math.hypot(*own._radial(curve.center)) + max(abs(math.hypot(*vector) - own.radius) for vector in flat) + abs(_dot(*flat)) / own.radius
        if max(wrong, 2 * math.hypot(*rises) if level else 0.) <= tolerance < own.radius / 100:       # a circle round the axis
            angle, middle = math.copysign(sweep, sweep * _dot(_cross(u, v), axes[2])), (np.array(curve.center) - centre).tolist()
            away = [math.dist((np.array(start) - centre).tolist(), [a + (math.cos(turn) * b + math.sin(turn) * c) for a, b, c in zip(middle, u, v)])
                    for turn in (curve.start_angle, curve.start_angle + sweep)]
            return angle if away[0] <= away[1] else -angle
        # An ellipse, or on a slanted plane, or a short arc with a centre from three rounded points: as the spline that it is.
    spline = _as_spline(curve, centre)
    if spline is None:
        return None
    if spline is not curve:
        start, centre = tuple((np.array(start) - centre).tolist()), np.zeros(3)
    if own.axis != axes[2]:
        axes = _frame(own.axis if _dot(own.axis, axes[2]) > 0. else tuple(-a for a in own.axis))
    return _spline_around(spline, np.array(axes), centre, own.radius, tolerance, start, level)


def _in_frame(curve, axes, centre):
    """``(degree, knots, controls, spans)`` of a spline: its control points in the three directions ``axes`` from ``centre``, times
    their weights, and these. A span is ``(low, high, index)`` between two knots."""
    if isinstance(curve, BezierPath):
        degree, knots, weights, domain = len(curve.controls) - 1, None, None, (0., 1.)
    else:
        degree, knots, weights, domain = curve.degree, curve.knots, curve.weights, curve.domain
    controls = np.ones((len(curve.controls), 4))
    controls[:, :3] = (np.array(curve.controls, dtype=float) - centre) @ axes.T
    if weights is not None:
        weights = np.array(weights, dtype=float)
        controls *= (weights / weights.max())[:, None]          # only their ratios count
    knots = knots or (0.,) * (degree + 1) + (1.,) * (degree + 1)
    low, high = sorted(domain)
    stops = [low, *sorted({knot for knot in knots if low < knot < high}), high]
    return degree, knots, controls, [(one, two, bisect_right(knots, one, 0, len(controls)) - 1) for one, two in zip(stops, stops[1:])]


def _part(controls, knots, degree, low, high, span, exact=False):
    """The control values between two parameters of one span; ``exact``: with all digits also of a weight much smaller than the next one."""
    if low == knots[span - degree + 1] == knots[span] and high == knots[span + 1] == knots[span + degree]:
        return controls[span - degree:span + 1]
    found = []
    for ahead in range(degree + 1):
        work = controls[span - degree:span + 1].copy()
        for level in range(degree):
            at, first = high if level < ahead else low, np.array(knots[span - degree + level + 1:span + 1])
            last = np.array(knots[span + 1:span + degree - level + 1]); share = ((at - first) / (last - first))[:, None]
            work = work[:-1] * ((last - at) / (last - first))[:, None] + share * work[1:] if exact else work[:-1] + share * (work[1:] - work[:-1])
        found.append(work[0])
    return np.array(found)


def _spline_around(curve, axes, centre, radius, tolerance, start, level=True):
    """The angle of a spline round the axis through ``centre``, the last of ``axes``, from its end at ``start`` on.

    None when it is not certain to stay on the cylinder, between the heights of its ends if ``level``, and to go one way, within the tolerance;
    all its ways back count together. A part of a spline between two knots is as many polynomials as it has coordinates, over a common one, and
    each of them lies between its control values, with their mean as its own.
    """
    degree, knots, controls, spans = _in_frame(curve, axes, centre)
    left = [(*span, 0) for span in spans]
    part = lambda *where: _part(controls, knots, degree, *where, exact=not level)
    ends = part(*left[0][:3])[0], part(*left[-1][:3])[-1]
    least, most = sorted(end[2] / end[3] for end in ends) if level else (-math.inf, math.inf)
    squares, turnings = _product(degree, degree), _product(degree, degree - 1)
    inner, outer = radius - tolerance, radius + tolerance
    if inner <= 0.:
        return None
    total, ways = 0., [0., 0.]                      # the angle, and how far at most it goes each way
    while left:
        one, two, span, halved = left.pop()
        values = part(one, two, span).tolist()
        first, last = values[0], values[-1]
        if abs(math.hypot(first[0], first[1]) / first[3] - radius) > tolerance or not least - tolerance <= first[2] / first[3] <= most + tolerance:
            return None
        away, over, turning = ([0.] * (2 * degree + more) for more in (1, 1, 0))
        for a, b, share in squares:
            p, q = values[a], values[b]
            away[a + b] += share * (p[0] * q[0] + p[1] * q[1])
            over[a + b] += share * p[3] * q[3]
        for a, b, share in turnings:
            p, q, r = values[a], values[b], values[b + 1]
            turning[a + b] += share * degree * (p[0] * (r[1] - q[1]) - p[1] * (r[0] - q[0]))
        if not min(over) > 0.:
            return None
        nearest = math.sqrt(max(inner * inner, min(a / b for a, b in zip(away, over)))) * min(value[3] for value in values) ** 2
        if not nearest:
            return None
        steps = [sum(max(0., way * value) for value in turning) / len(turning) / nearest for way in (1., -1.)]      # where it is
        ahead = [first[axis] / first[3] + last[axis] / last[3] for axis in (0, 1)]
        if (all(inner * inner * b <= a <= outer * outer * b for a, b in zip(away, over)) and (min(steps) <= 1e-3 * tolerance or halved == 8)
                and all(least - tolerance <= value[2] / value[3] <= most + tolerance for value in values)
                and all(value[0] * ahead[0] + value[1] * ahead[1] > 0. for value in values)):       # on one side of the axis
            total += math.atan2(first[0] * last[1] - first[1] * last[0], first[0] * last[0] + first[1] * last[1])
            ways = [a + b for a, b in zip(ways, steps)]
        elif halved == 8:
            return None
        else:
            left += [(one, (one + two) / 2, span, halved + 1), ((one + two) / 2, two, span, halved + 1)]
    if min(ways) > tolerance:
        return None
    one, two = (math.dist((axes @ (np.array(start) - centre)).tolist(), (end[:3] / end[3]).tolist()) for end in ends)
    return total if one <= two else -total


@lru_cache(maxsize=32)
def _product(one, two):
    """How the control values of two polynomials of these degrees make those of their product: ``(a, b, share)``, for the value ``a + b``."""
    return tuple((a, b, math.comb(one, a) * math.comb(two, b) / math.comb(one + two, a + b)) for a in range(one + 1) for b in range(two + 1))


def _one_cylinder(cells, plates, surfaces, middle, length, near):
    """Whether the plates of a field are parts of one cylinder, two by two, and the points of their lines are ``near`` the first one.

    The normals of two plates at one point differ by the distance of their axes over the radius, and may by no more than two equal
    directions do; so far from their common line they may part, as flat plates do.
    """
    first, least = surfaces[0], min(plates[face].tolerance for face, _number in cells)
    radii = [surface.radius for surface in surfaces]
    if max(radii) - min(radii) > least or not _one_direction(surface.axis for surface in surfaces):
        return False
    for end in (-length / 2, length / 2):           # where the axes pass the two ends of the field
        at = tuple(a + end * b for a, b in zip(middle, first.axis))
        places = np.array([surface._radial(at) for surface in surfaces])
        apart = least + DIRECTION_TOLERANCE * first.radius
        if np.linalg.norm(np.ptp(places, axis=0)) > apart and any(
                np.linalg.norm(places[index + 1:] - place, axis=1).max(initial=0.) > apart for index, place in enumerate(places)):
            return False
    steps = np.array([point for face, number in cells for loop in plates[face].cells[number] for index, _ahead in loop
                      for point in plates[face].lines[index].points]) - middle
    steps -= np.outer(steps @ first.axis, first.axis)
    return bool(np.abs(np.sqrt(np.einsum("ij,ij->i", steps, steps)) - first.radius).max() <= near)


def _holds(loops, point, normal, curves, tolerance):
    """Whether a flat outline with openings holds a point, or has it on a line; True when that cannot be decided."""
    return _side(loops, point, normal, curves, tolerance) is not False


def _side(loops, point, normal, curves, tolerance):
    """Whether a flat outline with openings holds a point; None when that cannot be decided, or the point is on a line."""
    drop = max(range(3), key=lambda axis: abs(normal[axis]))
    x, y = (axis for axis in range(3) if axis != drop)
    inside = False
    for loop in loops:
        points = []
        for line in loop:
            on, there = _passes(line, curves, point, tolerance)
            if on or on is None:
                return None
            points += there or line.points
        for a, b in zip(points, points[1:] + points[:1]):       # closed, also where two lines meet with a little gap
            if (a[y] > point[y]) != (b[y] > point[y]) and point[x] < a[x] + (point[y] - a[y]) * (b[x] - a[x]) / (b[y] - a[y]):
                inside = not inside
    return inside
