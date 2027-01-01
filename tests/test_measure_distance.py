"""``editing.measure`` gives the distance between the entities, and says whether it is exact.

Every reference value here is derived by hand; none is read from the kernel's
own distance code.
"""

from __future__ import annotations

from dataclasses import replace
import math
import warnings

import numpy as np
import pytest

from anygeometry import EntityRef, GeometryError, GeometryModel, Plane, TolerancePolicy, measure
from anygeometry.curves import Arc, LineRange, Spline, Straight
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import BezierDirectrix
from anygeometry.generators import cylinder as cylinder_shell
from anygeometry.nurbs import NurbsCurve, NurbsSurface
from anygeometry.operations import punch_hole, trim_face
from anygeometry.quadric_supports import charts_support
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, RuledSurface

from _curve_face_cases import Builder, SHEET2
from test_nurbs_curve_faces import circle_loop
from test_nurbs_section_faces import bow_below_deck, bow_surface, with_hole

XY = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
RECTANGLE = [(0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0)]
L_SHAPE = [(0, 0, 0), (4, 0, 0), (4, 1, 0), (1, 1, 0), (1, 4, 0), (0, 4, 0)]
SQUARE_HOLE = [(1, 1, 0), (2, 1, 0), (2, 2, 0), (1, 2, 0)]
Q, H = math.pi / 2, math.pi / 4


def _rotation():
    a, b = 0.7, -1.1
    x = np.array(((1, 0, 0), (0, math.cos(a), -math.sin(a)), (0, math.sin(a), math.cos(a))))
    z = np.array(((math.cos(b), -math.sin(b), 0), (math.sin(b), math.cos(b), 0), (0, 0, 1)))
    return z @ x


#: name -> (rotation, shift): the frames every configuration is repeated in.
FRAMES = {
    "as built": (np.eye(3), np.zeros(3)),
    "moved": (np.eye(3), np.array((13., -7., 5.))),
    "turned": (_rotation(), np.array((1., 2., 3.))),
    "far": (np.eye(3), np.array((3e6, -2e6, 1e6))),
    "far and turned": (_rotation(), np.array((-4e6, 1e6, 2e6))),
}


@pytest.fixture(params=list(FRAMES))
def frame(request):
    return FRAMES[request.param]


class _Built:
    """A model whose every point is placed by one rigid motion."""

    def __init__(self, frame=FRAMES["as built"]):
        self.turn, self.shift = frame
        self.model = GeometryModel()
        self.tol = max(1e-9, 1e-12 * (20. + float(np.abs(self.shift).max())))

    def at(self, point):
        return self.turn @ np.asarray(point, dtype=float) + self.shift

    def point(self, point):
        return self.model.add_point(*map(float, self.at(point)))

    def vertex(self, point):
        return EntityRef("vertex", self.point(point))

    def line(self, a, b):
        return EntityRef("edge", self.model.add_line(self.point(a), self.point(b)))

    def arc(self, a, via, b):
        return EntityRef("edge", self.model.add_arc(self.point(a), self.point(via), self.point(b)))

    def spline(self, controls):
        ids = [self.point(p) for p in controls]
        return EntityRef("edge", self.model.add_spline(ids[0], ids[1:-1], ids[-1]))

    def ring(self, centre, radius):
        """A full circle of four arcs on shared vertices."""

        c = np.asarray(centre, dtype=float)
        at = [self.point(c + radius * np.array((math.cos(k * H), math.sin(k * H), 0.))) for k in range(8)]
        return [self.model.add_arc(at[2 * k], at[2 * k + 1], at[(2 * k + 2) % 8]) for k in range(4)]

    def circle_arc(self, centre, radius, first, last):
        c = np.asarray(centre, dtype=float)

        def on(angle):
            return c + radius * np.array((math.cos(angle), math.sin(angle), 0.))

        return self.arc(on(first), on(0.5 * (first + last)), on(last))

    def loop(self, points):
        vertices = [self.point(p) for p in points]
        return [self.model.add_line(a, b) for a, b in zip(vertices, vertices[1:] + vertices[:1])]

    def plate(self, points, holes=(), stored=False, **arguments):
        if stored:
            arguments["surface"] = Plane(tuple(self.at((0, 0, points[0][2]))), tuple(self.turn @ (1., 0., 0.)),
                                         tuple(self.turn @ (0., 1., 0.)))
        face = self.model.add_face(self.loop(points), **arguments)
        if holes:
            trim_face(self.model, face, [[OrientedEdge(e, True) for e in self.loop(hole)] for hole in holes])
        return EntityRef("face", face)

    def check(self, a, b, expected, *, slack=1., accuracy="exact"):
        """The distance both ways round, and witnesses on the entities that far apart."""

        for first, second in ((a, b), (b, a)):
            made = measure(self.model, (first, second), quantity="distance")
            assert (made.kind, made.unit, made.accuracy) == ("distance", "m", accuracy), made.note
            assert made.value == pytest.approx(expected, rel=0., abs=slack * self.tol)
            p, q = (np.asarray(w) for w in made.witnesses)
            assert float(np.linalg.norm(p - q)) == pytest.approx(made.value, rel=0., abs=slack * self.tol)
            for reference, point in ((first, p), (second, q)):
                _assert_on(self.model, reference, point, slack * self.tol)
        return made


def _assert_on(model, reference, point, tol):
    """A witness is on its entity, and in the trim of a face: read as polygons round the axis or in the plane."""

    if reference.kind == "vertex":
        away = np.linalg.norm(point - model.vertex_position(reference.id))
    elif reference.kind == "edge":
        line = np.asarray(model.sample_edge(reference.id, np.linspace(0., 1., 2001)))
        start, step = line[:-1], np.diff(line, axis=0)
        t = np.clip(np.sum((point - start) * step, axis=1) / np.sum(step * step, axis=1), 0., 1.)
        away = np.linalg.norm(start + t[:, None] * step - point, axis=1).min()
        # Half the sagitta of one of the 2000 chords, and nothing for a straight line.
        tol = tol + np.linalg.norm(line[1000] - .5 * (line[999] + line[1001])) * 2.
    else:
        face = model.faces[reference.id]
        support = face.surface if isinstance(face.surface, (Cylinder, Cone)) else None
        loops = [np.vstack([model.sample_edge(use.edge, np.linspace(0., 1., 257))[::1 if use.forward else -1][:-1]
                            for use in loop]) for loop in (face.loop, *face.holes)]
        if support is None:
            middle = loops[0].mean(axis=0)
            axes = np.linalg.svd(loops[0] - middle, full_matrices=False)[2]
            away, chart = abs(axes[2] @ (point - middle)), lambda x: (x - middle) @ axes[:2].T
        else:
            r0 = getattr(support, "radius", None) or support.radius_start
            slope = (getattr(support, "radius_end", r0) - r0) / support.height
            offset = point - support.origin
            z = offset @ support.axis
            around = lambda x: np.arctan2(x @ support.circumferential_direction, x @ support.radial_direction)  # noqa: E731
            away = abs(np.linalg.norm(offset - z * support.axis) - (r0 + slope * z))
            zero = around(offset)

            def chart(x):               # the azimuth from the point's own, and the height; a loop is unwrapped
                x = np.atleast_2d(x) - support.origin
                turn = np.unwrap(np.mod(around(x) - zero + math.pi, math.tau) - math.pi)
                return np.column_stack((r0 * turn, x @ support.axis))
        turns = 0.
        near = math.inf
        for loop in loops:
            ring = chart(loop) - chart(point)
            if support is not None and abs(ring[0, 0] - ring[-1, 0]) > 3. * r0:
                turns = None            # a ring round the whole surface: only the heights are read
                heights = np.concatenate([(x - support.origin) @ support.axis for x in loops])
                assert heights.min() - tol <= z <= heights.max() + tol
                break
            following = np.roll(ring, -1, axis=0)
            turns += round(np.sum(np.arctan2(ring[:, 0] * following[:, 1] - ring[:, 1] * following[:, 0],
                                             np.sum(ring * following, axis=1))) / math.tau) % 2
            step = following - ring
            t = np.clip(-np.sum(ring * step, axis=1) / np.sum(step * step, axis=1), 0., 1.)
            near = min(near, np.linalg.norm(ring + t[:, None] * step, axis=1).min())
        size = np.linalg.norm(np.ptp(loops[0], axis=0))
        assert turns is None or turns == 1 or near <= tol + 1e-4 * size       # the polygons' own error
    assert away <= tol


def test_the_check_of_the_witnesses_sees_one_that_is_off_its_entity():
    build = _Built()
    for reference in (build.vertex((0, 0, 0)), build.line((0, 0, 0), (1, 0, 0)), build.plate(RECTANGLE)):
        _assert_on(build.model, reference, np.zeros(3), 1e-9)
        with pytest.raises(AssertionError):
            _assert_on(build.model, reference, np.array((0., 0., 1e-6)), 1e-9)
    plate = build.plate(RECTANGLE, [SQUARE_HOLE])
    model, patch = _quarter()
    _assert_on(build.model, plate, np.array((.5, .5, 0)), 1e-9)
    _assert_on(model, patch, np.array((math.sqrt(2.), math.sqrt(2.), .5)), 1e-9)
    for where, face, points in ((build.model, plate, ((1.5, 1.5, 0), (5, 1, 0))),
                                (model, patch, ((0, 0, 1), (-math.sqrt(2.), math.sqrt(2.), .5), (2, 0, 9)))):
        for point in points:
            with pytest.raises(AssertionError):
                _assert_on(where, face, np.array(point, dtype=float), 1e-9)


def test_the_check_of_the_witnesses_sees_one_beyond_the_end_of_a_tube():
    model, face = _tube()
    _assert_on(model, face, np.array((1., 0., .5)), 1e-9)
    with pytest.raises(AssertionError):
        _assert_on(model, face, np.array((1., 0., 2.)), 1e-9)


def _approximate(model, a, b, expected, slack=1e-6):
    """A sampled answer: marked, explained, and close to the hand-derived value on these smooth faces."""

    for first, second in ((a, b), (b, a)):
        made = measure(model, (first, second))
        sure = all(ref.kind == "vertex" or ref.kind == "edge" and isinstance(model.edges[ref.id].curve, (Straight, LineRange, Arc, Spline, EllipticArc))
                   for ref in (a, b))
        assert made.accuracy == "approximate"
        assert made.note.endswith("the real distance can be smaller" if sure else "the real distance can be smaller or larger")
        assert made.value == pytest.approx(expected, rel=0., abs=slack)
        p, q = (np.asarray(w) for w in made.witnesses)
        assert float(np.linalg.norm(p - q)) == pytest.approx(made.value, rel=0., abs=1e-9)
    return made


# ------------------------------------------------------------------ the "wrong today" table


@pytest.mark.parametrize("stored", [True, False])
def test_a_point_on_a_plate(frame, stored):
    made = _Built(frame)
    face = made.plate(RECTANGLE, stored=stored)
    for point in ((2., 1.5, 0.), (1.03, 1.01, 0.), (3.9, 2.9, 0.)):
        made.check(made.vertex(point), face, 0.)


@pytest.mark.parametrize("stored", [True, False])
def test_a_point_above_a_plate(frame, stored):
    made = _Built(frame)
    face = made.plate(RECTANGLE, stored=stored)
    for point in ((2.03, 1.51, 2.), (.01, .02, -2.), (3.3, 2.7, 2.)):
        made.check(made.vertex(point), face, 2.)


def test_a_point_on_a_line(frame):
    made = _Built(frame)
    line = made.line((0, 0, 0), (4, 0, 0))
    made.check(made.vertex((1.03, 0, 0)), line, 0.)


def test_two_crossing_lines(frame):
    made = _Built(frame)
    made.check(made.line((0, 0, 0), (4, 0, 0)), made.line((1.03, -2, 0), (1.03, 2.06, 0)), 0.)


# ------------------------------------------------------------------ points and curves


def test_two_vertices_are_unchanged():
    model = GeometryModel()
    a, b = model.add_point(.1, .2, .3), model.add_point(7.7, -3.1, 1e-3)
    pa, pb = model.vertex_position(a), model.vertex_position(b)
    made = measure(model, (EntityRef("vertex", a), EntityRef("vertex", b)))
    assert made.value == float(np.linalg.norm((pa[None, None, :] - pb[None, None, :]), axis=2)[0, 0])
    assert made.witnesses == (tuple(pa), tuple(pb))


def test_points_and_a_line(frame):
    made = _Built(frame)
    line = made.line((0, 0, 0), (4, 0, 0))
    made.check(made.vertex((2.01, 3, 4)), line, 5.)
    made.check(made.vertex((7, 4, 0)), line, 5.)
    made.check(made.vertex((-3, 0, 4)), line, 5.)


def test_points_and_an_arc(frame):
    made = _Built(frame)
    arc = made.circle_arc((0, 0, 0), 2., 0., Q)
    made.check(made.vertex((3, 3, 0)), arc, 3 * math.sqrt(2) - 2)
    made.check(made.vertex((.3, .4, 0)), arc, 1.5)
    made.check(made.vertex((3, -1, 0)), arc, math.sqrt(2))       # beyond the end
    made.check(made.vertex((0, 0, 0)), arc, 2.)                  # the centre
    made.check(made.vertex((0, 0, 1.5)), arc, 2.5)               # on the axis
    made.check(made.vertex((-2, 0, 0)), arc, math.sqrt(8))


def test_straight_edges(frame):
    made = _Built(frame)
    base = made.line((0, 0, 0), (4, 0, 0))
    made.check(base, made.line((1.3, -1, 2), (1.3, 1, 2)), 2.)                  # skew
    made.check(base, made.line((1, 3, 0), (9, 3, 0)), 3.)                       # parallel
    made.check(base, made.line((7, 4, 0), (7, 9, 0)), 5.)                       # ends
    made.check(base, made.line((4, 0, 0), (5, 2, 0)), 0.)                       # shared end
    made.check(base, made.line((1, 0, 0), (2, 0, 0)), 0.)                       # overlapping


def test_an_arc_and_a_line(frame):
    made = _Built(frame)
    arc = made.circle_arc((0, 0, 0), 2., 0., Q)
    made.check(arc, made.line((4, 0, 0), (0, 4, 0)), 2 * math.sqrt(2) - 2)
    made.check(arc, made.line((0, 0, 0), (3, 3.3, 0)), 0.)                      # crossing
    made.check(arc, made.line((4, 0, 1), (0, 4, 1)), math.hypot(2 * math.sqrt(2) - 2, 1.))


def test_two_arcs(frame):
    made = _Built(frame)
    left = made.circle_arc((0, 0, 0), 1., -H, H)
    made.check(left, made.circle_arc((5, 0, 0), 1., math.pi - H, math.pi + H), 3.)
    made.check(left, made.circle_arc((1.5, 0, 0), 1., math.pi - H - .3, math.pi + H), 0.)     # crossing
    made.check(made.circle_arc((0, 0, 0), 1., 0., Q), made.circle_arc((0, 0, 3), 1., 0., Q), 3.)


def test_concentric_arcs():
    made = _Built()
    made.check(made.circle_arc((0, 0, 0), 1., 0., Q), made.circle_arc((0, 0, 0), 2., 0., Q), 1.)


def test_coaxial_arcs(frame):
    made = _Built(frame)
    inner = made.circle_arc((0, 0, 0), 1., 0., H)
    made.check(inner, made.circle_arc((0, 0, 0), 2., Q, math.pi), math.sqrt(5 - 4 * math.cos(H)))
    made.check(inner, made.circle_arc((0, 0, 2), 1., .1, 1.), 2.)
    made.check(inner, made.circle_arc((0, 0, 0), 1., H, Q), 0.)


def test_a_round_hole_over_another(frame):
    made = _Built(frame)
    plates = []
    for z in (0., 2.):
        face = made.plate([(x, y, z) for x, y, _z in RECTANGLE])
        trim_face(made.model, face.id, [[OrientedEdge(edge, True) for edge in made.ring((2, 1.5, z), .5)]])
        plates.append(face)
    made.check(*plates, 2.)


def test_a_spline_edge(frame):
    made = _Built(frame)
    parabola = made.spline([(0, 0, 0), (2, 2, 0), (4, 0, 0)])      # y = 4 t (1 - t), x = 4 t
    for other, expected in ((made.vertex((2, 3, 0)), 2.), (made.line((0, 3, 0), (4, 3, 0)), 2.),
                            (made.line((2, -1, 0), (2, 3, 0)), 0.)):
        _approximate(made.model, other, parabola, expected)


# ------------------------------------------------------------------ flat faces


@pytest.mark.parametrize("stored", [True, False])
def test_beyond_the_sides_of_a_plate(frame, stored):
    made = _Built(frame)
    face = made.plate(RECTANGLE, stored=stored)
    made.check(made.vertex((5, 1.5, 0)), face, 1.)
    made.check(made.vertex((5, 4, 1)), face, math.sqrt(3))
    made.check(made.vertex((2.2, -3, 4)), face, 5.)


def test_a_square_hole(frame):
    made = _Built(frame)
    face = made.plate(RECTANGLE, [SQUARE_HOLE])
    made.check(made.vertex((1.5, 1.5, 1)), face, math.hypot(1, .5))
    made.check(made.vertex((1.2, 1.5, 0)), face, .2)
    made.check(made.vertex((.5, .5, 2)), face, 2.)


@pytest.mark.parametrize("stored", [True, False])
def test_a_round_hole(stored):
    made = _Built()
    face = made.plate(RECTANGLE, stored=stored)
    if stored:          # punch_hole refuses this plate (project_to_face, a separate fault)
        trim_face(made.model, face.id, [[OrientedEdge(edge, True) for edge in made.ring((1, 2, 0), .5)]])
    else:
        punch_hole(made.model, face.id, (1., 2., 0.), .5)
    made.check(made.vertex((1, 2, 2)), face, math.hypot(2, .5))
    made.check(made.vertex((1.2, 2, 0)), face, .3)
    made.check(made.vertex((3, 2, 2)), face, 2.)


@pytest.mark.parametrize("stored", [True, False])
def test_an_l_shaped_plate(frame, stored):
    made = _Built(frame)
    face = made.plate(L_SHAPE, stored=stored)
    made.check(made.vertex((3, 3, 0)), face, 2.)
    made.check(made.vertex((3, 3, 1)), face, math.sqrt(5))
    made.check(made.vertex((.5, 3.5, 1)), face, 1.)


def test_a_half_disc(frame):
    made = _Built(frame)
    a, b, top, centre = (made.point(p) for p in ((5, 0, 0), (-5, 0, 0), (0, 5, 0), (0, 0, 0)))
    face = EntityRef("face", made.model.add_face(
        [made.model.add_arc(a, top, b), made.model.add_line(b, centre), made.model.add_line(centre, a)]))
    made.check(made.vertex((0, 7, 0)), face, 2.)
    made.check(made.vertex((3, 3, 4)), face, 4.)
    made.check(made.vertex((4.8, 4.8, 0)), face, 4.8 * math.sqrt(2) - 5)


@pytest.mark.parametrize("stored", [True, False])
def test_edges_and_a_plate(frame, stored):
    made = _Built(frame)
    face = made.plate(RECTANGLE, [SQUARE_HOLE], stored=stored)
    made.check(made.line((3, 2, -1), (3.2, 2.2, 1)), face, 0.)                  # pierces it
    made.check(made.line((2.5, .5, .7), (3.5, 2.5, .7)), face, .7)              # parallel inside
    made.check(made.line((-3, 1, .7), (9, 1, .7)), face, .7)                    # parallel, running over
    made.check(made.line((1.5, 1.5, -1), (1.5, 1.5, 1)), face, .5)              # through the hole
    made.check(made.line((6, 1, -1), (6, 1, 1)), face, 2.)                      # crosses the plane outside
    made.check(made.line((3, 2, .4), (3.5, 2.5, 3)), face, .4)                  # an end inside
    made.check(made.line((8, 1, 2), (3, 1, -.5)), face, 0.)                     # tilted through


def test_arcs_and_a_plate(frame):
    made = _Built(frame)
    face = made.plate(RECTANGLE)
    made.check(made.arc((1, 1.5, 2), (2, 1.5, .5), (3, 1.5, 2)), face, .5)      # lowest point inside
    made.check(made.arc((1, 1.5, 1), (2, 1.5, -.5), (3, 1.5, 1)), face, 0.)     # dips through
    made.check(made.arc((5, 1.5, 1), (6, 1.5, -.5), (7, 1.5, 1)), face, _arc_to_point((6, 1), 1.5, (4, 0)))


def _arc_to_point(low, radius_unused, target):
    """The arc of ``test_arcs_and_a_plate``: circle through (-1, 1), (0, -0.5), (1, 1) about ``low``."""

    centre_z = (1. + 1. - .25) / (2 * 1.5)                  # 1 + (1 - c)^2 = (c + .5)^2
    radius = centre_z + .5
    return math.hypot(target[0] - low[0], target[1] - centre_z) - radius


def test_a_spline_edge_and_a_plate():
    made = _Built()
    face = made.plate(RECTANGLE)
    # z = 2 t^2 - 2 t + 1 has its least value 1/2 at t = 1/2.
    _approximate(made.model, made.spline([(1, 1, 1), (2, 1, 0), (3, 1, 1)]), face, .5)


@pytest.mark.parametrize("stored", [True, False])
def test_two_plates(frame, stored):
    made = _Built(frame)
    big = made.plate(RECTANGLE, stored=stored)
    over = made.plate([(1, 1, 2), (6, 1, 2), (6, 2, 2), (1, 2, 2)])
    made.check(big, over, 2.)
    inside = made.plate([(2, 1, 0), (3, 1, 0), (3, 2, 0)])
    made.check(big, inside, 0.)                                                 # coplanar containment
    above = made.plate([(2, 1, .3), (3, 1, .3), (3, 2, .3)])
    made.check(big, above, .3)                                                  # within the projection
    beside = made.plate([(5, 1, 0), (6, 1, 0), (6, 2, 0)])
    made.check(big, beside, 1.)
    crossing = made.plate([(2, .5, -1), (2, 2.5, -1), (2, 2.5, 1), (2, .5, 1)])
    made.check(big, crossing, 0.)                                               # only the small one's sides pierce
    made.check(big, big, 0.)


def test_a_plate_in_the_hole_of_another(frame):
    made = _Built(frame)
    holed = made.plate(RECTANGLE, [SQUARE_HOLE])
    plug = made.plate([(1.25, 1.3, 0), (1.75, 1.3, 0), (1.75, 1.6, 0), (1.25, 1.6, 0)])
    made.check(holed, plug, .25)
    pin = made.plate([(1.4, 1.5, -1), (1.6, 1.5, -1), (1.6, 1.5, 1), (1.4, 1.5, 1)])
    made.check(holed, pin, .4)


def test_a_square_in_the_notch_of_an_l(frame):
    made = _Built(frame)
    made.check(made.plate(L_SHAPE), made.plate([(2, 2.5, 0), (3, 2.5, 0), (3, 3.5, 0), (2, 3.5, 0)]), 1.)


def test_many_plates_are_measured_quickly():
    made = _Built()
    faces = [made.plate([(5 * k, 0, 0), (5 * k + 4, 0, 0), (5 * k + 4, 3, 0), (5 * k, 3, 0)]) for k in range(20)]
    vertex = made.vertex((2, 1, 1))
    for k, face in enumerate(faces):
        made.check(vertex, face, 1. if k == 0 else math.hypot(5 * k - 2, 1.))


@pytest.mark.parametrize("stored, off", [(True, 1e-8), (False, 1e-8), (False, 1e-6), (False, .1)])
def test_a_warped_plate_is_approximate(stored, off):
    made = _Built()
    corners = [(0, 0, 0), (4, 0, 0), (4, 3, off), (0, 3, 0)]
    face = EntityRef("face", made.model.add_face(made.loop(corners), surface=XY if stored else None))
    _approximate(made.model, made.vertex((2, 1.5, 2)), face, 2., slack=.3 * off + 1e-6)
    _approximate(made.model, made.vertex((5, 0, 0)), face, 1.)


def test_a_plate_with_a_spline_side():
    made = _Built()
    corners = [made.point(p) for p in ((0, 0, 0), (4, 0, 0), (4, 3, 0), (0, 3, 0))]
    side = made.model.add_spline(corners[1], [made.point((6, 1.5, 0))], corners[2])     # reaches x = 5
    edges = [made.model.add_line(corners[0], corners[1]), side, made.model.add_line(corners[2], corners[3]),
             made.model.add_line(corners[3], corners[0])]
    face = EntityRef("face", made.model.add_face(edges))
    _approximate(made.model, made.vertex((4.9, 1.5, 1)), face, 1.)                      # over the bulge
    _approximate(made.model, made.vertex((8, 1.5, 0)), face, 3.)


# ------------------------------------------------------------------ cylinders and cones


def _cylinder_face(model, support, r0, r1, loop, holes=()):
    height = support.height

    def edges(points):
        def point(angle, z):
            r = r0 + (r1 - r0) * z / height
            return (r * math.cos(angle), r * math.sin(angle), z)

        made = [None if (r0 + (r1 - r0) * z / height) == 0 else None for _a, z in points]
        ids = []
        for a, z in points:
            ids.append(model.add_point(*point(a, z)))
        made = []
        for k, (a, b) in enumerate(zip(points, points[1:] + points[:1])):
            first, last = ids[k], ids[(k + 1) % len(points)]
            if a[1] == b[1]:
                made.append(model.add_arc(first, model.add_point(*point((a[0] + b[0]) / 2, a[1])), last))
            else:
                made.append(model.add_line(first, last))
        return made

    face = model.add_face(edges(loop), surface=support)
    if holes:
        model._put_entity("face", replace(model.faces[face], holes=tuple(
            tuple(OrientedEdge(edge, True) for edge in edges(hole)) for hole in holes)))
    return EntityRef("face", face)


def _quarter(holes=(), sweep=2. * math.pi):
    model = GeometryModel()
    support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 3., 0., sweep)
    face = _cylinder_face(model, support, 2., 2., [(0., 0.), (Q, 0.), (Q, 3.), (0., 3.)], holes)
    return model, face


def _calculated(made):
    """On a cylinder or cone, or beside a display map: marked as approximate, but not from samples, and as near as an exact one."""
    return made.accuracy == "approximate" and "calculated" in made.note and "but not proved" in made.note


def _to(model, face, point, expected):
    vertex = EntityRef("vertex", model.add_point(*map(float, point)))
    for pair in ((vertex, face), (face, vertex)):
        made = measure(model, pair)
        assert _calculated(made), (made.accuracy, made.note)
        assert made.value == pytest.approx(expected, rel=0., abs=1e-9)
        p, q = (np.asarray(w) for w in made.witnesses)
        assert float(np.linalg.norm(p - q)) == pytest.approx(made.value, abs=1e-9)


def _polar(radius, angle, z):
    return (radius * math.cos(angle), radius * math.sin(angle), z)


def test_a_point_and_a_partial_cylinder():
    model, face = _quarter()
    _to(model, face, _polar(5., .5, 1.), 3.)
    _to(model, face, _polar(.5, 1.1, 1.3), 1.5)
    _to(model, face, _polar(2., .5, 1.), 0.)
    _to(model, face, (-5., 0., 1.), math.sqrt(29))               # the far side: the ruling at 90 degrees
    _to(model, face, _polar(2., H, 5.), 2.)                      # above the top arc
    _to(model, face, _polar(5., H, 5.), math.hypot(3., 2.))


def test_a_point_on_the_axis_of_a_cylinder():
    model, face = _quarter()
    _to(model, face, (0., 0., 1.), 2.)
    _to(model, face, (0., 0., 5.), math.sqrt(8))


def test_a_point_and_a_cylinder_with_a_hole():
    model, face = _quarter([[(.3, .5), (1.1, .5), (1.1, 2.5), (.3, 2.5)]])
    _to(model, face, _polar(2., .7, 1.5), 4. * math.sin(.2))     # the nearest ruling of the hole, 0.4 rad off
    _to(model, face, _polar(3., .2, 1.5), 1.)
    model, face = _quarter([[(.3, .5), (1.1, .5), (1.1, 2.5), (.3, 2.5)]])
    # On the axis at mid-height the circle meets the face beside the hole.
    _to(model, face, (0., 0., 1.5), 2.)


def test_a_point_and_full_turn_shells():
    model = cylinder_shell(2., 3.)
    faces = sorted(model.faces)
    step = 2. * math.pi / len(faces)
    values = []
    for index in faces:
        vertex = EntityRef("vertex", model.add_point(*_polar(5., .3 * step, 1.)))
        values.append(measure(model, (vertex, EntityRef("face", index))).value)
    assert min(values) == pytest.approx(3., abs=1e-9)


def _tube():
    model = GeometryModel()
    loops = []
    for z in (0., 1.):
        vertices = [model.add_point(math.cos(a), math.sin(a), z) for a in (0., 2 * math.pi / 3, 4 * math.pi / 3)]
        vias = [model.add_point(math.cos(a), math.sin(a), z) for a in (math.pi / 3, math.pi, 5 * math.pi / 3)]
        loops.append([model.add_arc(vertices[k], vias[k], vertices[(k + 1) % 3]) for k in range(3)])
    face = model.add_face(loops[0], surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 1.))
    model._put_entity("face", replace(model.faces[face], holes=(tuple(
        OrientedEdge(edge, True) for edge in loops[1]),)))
    return model, EntityRef("face", face)


def test_a_tube_closed_by_two_circles_without_a_seam():
    model, face = _tube()
    _to(model, face, (3., 0., .5), 2.)
    _to(model, face, (0., 0., .5), 1.)
    _to(model, face, (0., 0., 3.), math.sqrt(5))


def test_points_and_a_cone():
    model = GeometryModel()
    support = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 3., 1., 2.)
    face = _cylinder_face(model, support, 3., 1., [(0., 0.), (Q, 0.), (Q, 2.), (0., 2.)])
    middle = np.array(_polar(2., H, 1.))
    out = np.array((math.cos(H), math.sin(H), 1.)) / math.sqrt(2)
    _to(model, face, middle + 1.5 * out, 1.5)
    _to(model, face, middle - .5 * out, .5)
    _to(model, face, (0., 0., 3.), math.sqrt(2))                 # the top arc, radius 1 at z = 2


def test_a_point_beyond_the_apex_of_a_cone_sector():
    model = GeometryModel()
    base = [model.add_point(2, 0, 0), model.add_point(*_polar(2., H, 0.)), model.add_point(0, 2, 0)]
    apex = model.add_point(0, 0, 1)
    face = EntityRef("face", model.add_face(
        [model.add_arc(*base), model.add_line(base[2], apex), model.add_line(apex, base[0])],
        surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 0., 1.)))
    _to(model, face, (0., 0., 2.), 1.)
    _to(model, face, (-.1, -.1, 1.5), math.sqrt(.27))


# ------------------------------------------------------------------ refusals


def test_curved_faces_are_sampled_for_anything_but_a_point():
    model, face = _quarter()                                                    # radius 2, 0 to 90 degrees, z 0 to 3
    line = EntityRef("edge", model.add_line(model.add_point(5, 5, -1), model.add_point(5, 5, 4)))
    made = _approximate(model, line, face, 5. * math.sqrt(2.) - 2.)
    assert "calculated from a point only" in made.note and not _calculated(made)
    _approximate(model, face, face, 0.)
    flat = EntityRef("face", model.add_face([
        model.add_line(a, b) for a, b in _ring(model, [(4, 0, 0), (6, 0, 0), (6, 2, 0)])]))
    _approximate(model, flat, face, 2.)


def test_a_sampled_cylinder_face_respects_its_trim_and_hole():
    hole = [(.3, .2), (1.2, .2), (1.2, 2.8), (.3, 2.8)]
    model, face = _quarter([hole])
    # Along the azimuth .75 the hole is open from z .2 to 2.8: the nearest borders are the hole's upright sides.
    over = EntityRef("edge", model.add_line(model.add_point(*_polar(2.5, .75, 1.4)), model.add_point(*_polar(2.5, .75, 1.6))))
    expected = math.dist(_polar(2.5, .75, 1.5), _polar(2., .3, 1.5))
    _approximate(model, over, face, expected)


def test_a_tube_without_a_seam_is_refused_for_an_edge():
    """Its loops hold no area in the sampled trim: only its edges would be seen."""

    model, face = _tube()
    line = EntityRef("edge", model.add_line(model.add_point(3, 0, .4), model.add_point(3, 0, .6)))
    for pair in ((line, face), (face, line)):
        with pytest.raises(GeometryError, match="cannot measure the distance between .*the trim of face"):
            measure(model, pair)


def _ring(model, points):
    ids = [model.add_point(*map(float, p)) for p in points]
    return list(zip(ids, ids[1:] + ids[:1]))


def _face(model, points, **arguments):
    return EntityRef("face", model.add_face([model.add_line(a, b) for a, b in _ring(model, points)], **arguments))


WARPED = [(0, 0, 0), (4, 0, 0), (4, 3, 1), (0, 3, 0)]


def _bow():
    surface, build, face = bow_below_deck()
    return build.model, EntityRef("face", face)


def _ruled():
    model = GeometryModel()
    support = RuledSurface(np.array(((0., 0., 0.), (4., 0., 0.))), np.array(((0., 3., 0.), (4., 3., 1.))))
    return model, _face(model, WARPED, surface=support)


def _warped():
    model = GeometryModel()
    return model, _face(model, WARPED)


def _extruded():
    model = GeometryModel()
    controls = ((0., 0., 0.), (1., 0., 2.), (2., 0., 0.))
    support = ExtrudedSurface(BezierDirectrix(controls), (0., 1., 0.))
    a, b, c, d = (model.add_point(*p) for p in ((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)))
    low, high = model.add_point(1, 0, 2), model.add_point(1, 1, 2)
    edges = [model.add_spline(a, [low], b), model.add_line(b, c), model.add_spline(c, [high], d),
             model.add_line(d, a)]
    return model, EntityRef("face", model.add_face(edges, surface=support))


@pytest.mark.parametrize("make", [_ruled, _warped])
def test_a_warped_face_is_approximate(make):
    model, face = make()                        # S(u, v) = (4 u, 3 v, u v)
    normal = np.array((-.5 * 3., -.5 * 4., 12.))
    normal /= np.linalg.norm(normal)
    point = np.array((2., 1.5, .25)) + 2. * normal
    vertex = EntityRef("vertex", model.add_point(*map(float, point)))
    _approximate(model, vertex, face, 2.)
    _approximate(model, face, face, 0.)


def test_an_extruded_face_is_approximate():
    model, face = _extruded()                   # the parabola z = 2 x - x^2, highest at (1, y, 1)
    _approximate(model, EntityRef("vertex", model.add_point(1., .5, 3.)), face, 2.)
    line = EntityRef("edge", model.add_line(model.add_point(1, -1, 3), model.add_point(1, 2, 3)))
    _approximate(model, line, face, 2.)


def test_the_cut_bow_is_approximate_and_not_its_whole_surface():
    model, face = _bow()
    surface = model.faces[face.id].surface
    u = np.linspace(0., 1., 201)
    uv = np.column_stack((np.repeat(u, 201), np.tile(u, 201)))
    points = np.asarray(surface.evaluate_many(uv))
    for at in ((.5, .3), (.5, .98)):            # on the face, and on the part cut away
        spot = np.asarray(surface.evaluate_many(np.array([at])))[0]
        made = measure(model, (EntityRef("vertex", model.add_point(*map(float, spot))), face))
        assert made.accuracy == "approximate"
        kept = points[uv[:, 1] <= .75]          # the deck cuts the bow at v = 3/4
        sampled = float(np.linalg.norm(kept - spot, axis=1).min())
        assert made.value <= sampled + 1e-9 and (made.value > .1) == (sampled > .1)


# ------------------------------------------------------------------ the findings of the review of 632df750


def _to_face(model, point, face):
    return measure(model, (EntityRef("vertex", model.add_point(*point)), EntityRef("face", face)))


def test_a_gap_between_two_edge_ends_does_not_open_a_flat_face():
    """Finding 1: 0.5 for the centre of a unit square."""

    model = GeometryModel()
    a, b, c, d, e = (model.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (1, .5, 0), (1, 1, 0), (0, 1, 0)))
    knots = (0., 0., 1., 1.)
    low = model.add_curve(b, c, NurbsCurve(1, knots, ((1., 0., 0.), (1., .5 - 5e-10, 0.))))
    high = model.add_curve(c, d, NurbsCurve(1, knots, ((1., .5 + 5e-10, 0.), (1., 1., 0.))))
    face = model.add_face([model.add_line(a, b), low, high, model.add_line(d, e), model.add_line(e, a)], surface=XY)
    made = _to_face(model, (.5, .5, 0), face)
    assert made.accuracy == "approximate" and made.value <= 1e-6


def test_circular_edges_that_do_not_quite_meet_are_not_exact():
    """Finding 1 for the edges of the exact scope: the gap is over an eighth of the tolerance."""

    for gap, accuracy in ((0., "exact"), (5e-10, "approximate")):
        model = GeometryModel()
        a, b = model.add_point(1, 0, 0), model.add_point(-1, 0, 0)
        half = model.add_curve(a, b, EllipticArc((gap, 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.pi))
        middle = model.add_point(0, 0, 0)
        face = model.add_face([half, model.add_line(b, middle), model.add_line(middle, a)], surface=XY)
        made = _to_face(model, (0., .5, 0.), face)
        assert made.accuracy == accuracy and made.value <= 1e-6


def test_the_note_claims_no_more_than_is_known_of_the_two_points():
    """A sample on an edge is on it, one on a face only inside the trim as sampled: there the number can be too small."""

    model = GeometryModel()
    a, b, c, d = model.add_points(((0, 0, 0), (2, 1, 0), (4, 0, 0), (0, 3, 0)))
    bow = EntityRef("edge", model.add_spline(a, [b], c))
    corners = model.add_points(((0, 0, 5), (4, 0, 5), (4, 3, 6), (0, 3, 5)))
    warped = EntityRef("face", model.add_face([model.add_line(p, q) for p, q in zip(corners, corners[1:] + corners[:1])]))
    point = EntityRef("vertex", d)

    sure = measure(model, (point, bow)).note
    assert "both are on the entities, the real distance can be smaller" in sure and "larger" not in sure
    unsure = measure(model, (bow, warped)).note
    assert f"the point on face {warped.id} is inside its trim only as far as the trim was sampled" in unsure
    assert unsure.endswith("the real distance can be smaller or larger") and "both are on" not in unsure
    assert "only as far as the trim was sampled" in measure(model, warped, quantity="normal").note
    assert measure(model, bow, quantity="length").accuracy is None         # not stated, which is not "exact"


def test_a_nurbs_edge_is_what_it_evaluates_to():
    model = GeometryModel()
    a, b, p = model.add_points(((0, 0, 0), (1, 0, 0), (.5, 1, 0)))
    edge = model.add_curve(a, b, NurbsCurve(1, (0, 0, 1, 1), ((0, 0, 0), (1, 0, 0))))
    made = measure(model, (EntityRef("vertex", p), EntityRef("edge", edge)))
    assert made.value == 1. and made.note.endswith("both are on the entities, the real distance can be smaller")


@pytest.mark.parametrize("far", [1e155, 1e160, 1e300])
def test_a_sampled_distance_whose_square_overflows(far):
    """Refused, although the number can be written. An edge or a plate cannot be that long, a vertex can be that far."""

    model = GeometryModel()
    ids = model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, .1), (.5, -.2, 0)))
    line, bow, arc = model.add_line(*ids[:2]), model.add_spline(ids[0], [ids[4]], ids[1]), model.add_arc(ids[0], ids[4], ids[1])
    plate = model.add_face([line] + [model.add_line(a, b) for a, b in ((ids[1], ids[2]), (ids[2], ids[3]), (ids[3], ids[0]))])
    vertex = EntityRef("vertex", model.add_point(.3 * far, .4 * far, 0))
    for reference in (*(EntityRef("edge", edge) for edge in (line, bow, arc)), EntityRef("face", plate)):
        made = measure(model, (reference, vertex))
        assert made.accuracy == "approximate" and made.value == pytest.approx(.5 * far, rel=1e-12)


def test_samples_that_share_a_large_coordinate_are_told_apart():
    """The end, 1.41 away, was taken for the middle, 1 away."""

    model = GeometryModel()
    a, b, p = model.add_points(((1e200, 0, 0), (1e200, 2, 0), (1e200, 1, 1)))
    made = measure(model, (EntityRef("edge", model.add_line(a, b)), EntityRef("vertex", p)))
    assert made.accuracy == "approximate" and made.value == pytest.approx(1., abs=1e-9)


def test_samples_whose_distances_have_no_square_are_told_apart():
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-170))
    a, b, p = model.add_points(((0, 0, 0), (0, 2e-161, 0), (0, 1.25e-162, 1e-163)))
    made = measure(model, (EntityRef("edge", model.add_line(a, b)), EntityRef("vertex", p)))
    assert made.accuracy == "approximate" and made.value == pytest.approx(1e-163, rel=1e-6, abs=0.)


@pytest.mark.parametrize("height", [2.**-52, 2.**-43, 2.**-30, 2.**-10])
def test_a_point_on_a_shallow_cone_is_on_it(height):
    """0.5, and called exact: its height was read as that of the rim."""

    model = GeometryModel()
    cone = Cone((0, 0, 1), (0, 0, 1), (1, 0, 0), 0, 2, height)
    third = 2 * math.pi / 3
    arcs = [EllipticArc((0, 0, 1 + height), (2, 0, 0), (0, 2, 0), k * third, third) for k in range(3)]
    ids = [model.add_point(*arc.evaluate(0)) for arc in arcs]
    face = EntityRef("face", model.add_face([model.add_curve(a, b, c) for a, b, c in zip(ids, ids[1:] + ids[:1], arcs)], surface=cone))
    for station in (.75, .3, .99):
        vertex = EntityRef("vertex", model.add_point(*cone.evaluate(.1, station)))
        try:
            made = measure(model, (vertex, face))
        except GeometryError as error:
            assert "cannot measure the distance" in str(error) and height < 2.**-10
            continue
        assert made.value <= (1e-9 if _calculated(made) else 1e-2)
        assert made.accuracy == "approximate" and (_calculated(made) or height < 2.**-10)


@pytest.mark.parametrize("off", [0., 20., 100.])
def test_an_intersection_curve_is_not_exact(off, monkeypatch):
    """Finding 2: a raw curve point over 100 m off its own surfaces was taken as proof of a distance of 0.

    Two of these curves evaluated that far off at their end before the folds on the base curve were corrected. Now each ends on its surfaces
    and gives an approximate number. A curve that evaluates so far off is made here, and is still refused.
    """

    first = Cylinder((0, 0, 0), (0, 0, 1), (math.cos(.3), math.sin(.3), 0), 10, 20)
    second = Cylinder((-20, 0, 0), (1, 0, 0), (0, 1, 0), 2.5, 40)
    curves = charts_support(first, second).curves
    assert curves
    if off:
        right = type(curves[0]).evaluate
        monkeypatch.setattr(type(curves[0]), "evaluate",
                            lambda self, t: right(self, t) + off * (np.asarray(t, dtype=float)[..., None] > .999) * np.asarray((0., 0., 1.)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for curve in curves:
            ends = curve.evaluate(np.array((0., 1.)))
            model = GeometryModel()
            a, b = (EntityRef("vertex", model.add_point(*p)) for p in ends)
            edge = EntityRef("edge", model.add_curve(a.id, b.id, curve))
            assert (max(abs(np.hypot(ends[:, 1], ends[:, 2]) - 2.5)) > 1.) == bool(off)
            for vertex in (a, b):
                if off:
                    with pytest.raises(GeometryError, match="leaves the surfaces"):
                        measure(model, (vertex, edge))
                else:
                    made = measure(model, (vertex, edge))
                    assert made.accuracy == "approximate" and "QuadricIntersectionCurve" in made.note
                    assert "only as well as its curve can be evaluated" in made.note
                    assert made.note.endswith("the real distance can be smaller or larger")
                    assert made.value <= 1e-9


@pytest.mark.parametrize("cone", [True, False])
@pytest.mark.parametrize("radius, z", [(1., 0.), (1e-3, 1e3), (1e-5, 1e9)])
def test_a_ring_round_a_cone_or_cylinder_is_never_missed(cone, radius, z):
    """Finding 4: the ray was shifted past the whole surface."""

    model = GeometryModel()

    def ring(height):
        arcs = [EllipticArc((0, 0, z + height), (radius, 0, 0), (0, radius, 0), k * math.tau / 3, math.tau / 3)
                for k in range(3)]
        ids = [model.add_point(*arc.evaluate(0.)) for arc in arcs]
        return tuple(OrientedEdge(model.add_curve(ids[k], ids[(k + 1) % 3], arc), True) for k, arc in enumerate(arcs))

    frame = (0, 0, z), (0, 0, 1), (1, 0, 0)
    support = Cone(*frame, 0., radius, 1.) if cone else Cylinder(*frame, radius, 1.)
    face = EntityRef("face", model.add_face([use.edge for use in ring(1.)], surface=support))
    if not cone:
        model._put_entity("face", replace(model.faces[face.id], holes=(ring(0.),)))
    for height in (0., .5):
        at = (height * radius if cone else radius, 0, z + height)
        vertex = EntityRef("vertex", model.add_point(*at))
        try:
            made = measure(model, (vertex, face))
        except GeometryError as error:
            assert radius == 1e-5 and "cannot measure the distance" in str(error)
        else:
            assert _calculated(made) and made.value <= max(1e-9, 1e-12 * z)


def test_a_nearly_circular_ellipse_is_not_a_circle():
    """Finding 5: 5e-7 for a point on the arc, at a tolerance of 1e-9."""

    model = GeometryModel()
    r = 1e3
    for skew, accuracy in ((0., "exact"), (5e-7, "approximate")):
        curve = EllipticArc((-r, 0, 0), (r, 0, 0), (skew, r, 0), 0, 1e-1)
        for arc in (curve, curve.subcurve(.9, .1)):
            a, b = (model.add_point(*p) for p in arc.evaluate(np.array((0., 1.))))
            edge = EntityRef("edge", model.add_curve(a, b, arc))
            made = measure(model, (EntityRef("vertex", model.add_point(*arc.evaluate(.37))), edge))
            assert made.accuracy == accuracy
            assert made.value <= (1e-9 if accuracy == "exact" else 1e-6)


def test_a_slightly_warped_face_is_not_flattened():
    """Finding 6: 1.28e-8 for a point on the face, at a tolerance of 1e-9."""

    model = GeometryModel()
    face = _face(model, [(0, 0, 0), (1, 0, 0), (1, 1, 8e-8), (0, 1, 0)])
    made = _to_face(model, model.face_point(face.id, .1, .9), face.id)
    assert made.accuracy == "approximate" and "not flat" in made.note


@pytest.mark.parametrize("trap", ["ignore", "raise"])
def test_an_overflow_is_a_number_or_a_typed_refusal(trap):
    """Finding 8: ``inf``, or a raw ``FloatingPointError``."""

    model = GeometryModel()
    near, far, top, bottom = (EntityRef("vertex", model.add_point(x, 0, 0)) for x in (0, 1e200, 1.7e308, -1.7e308))
    with np.errstate(over=trap):
        for pair in ((near, far), (far, near)):
            made = measure(model, pair)
            assert (made.accuracy, made.value) == ("exact", 1e200)
        for pair in ((top, bottom), (bottom, top)):
            with pytest.raises(GeometryError, match="cannot measure the distance"):
                measure(model, pair)


# ------------------------------------------------------------------ first review of the exact and the sampled route


def _plate(model, points, surface=None):
    ids = [model.add_point(*map(float, p)) for p in points]
    return EntityRef("face", model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])],
                                            surface=surface))


def _quarter_shell(model, z=0., height=1.):
    """A quarter of the unit cylinder between 0 and ``height``; its support is stored at ``z``."""

    arcs = [EllipticArc((0, 0, k), (1, 0, 0), (0, 1, 0), 0, Q) for k in (0., height)]
    a, b, c, d = (model.add_point(*arc.evaluate(t)) for arc in arcs for t in (0., 1.))
    edges = [model.add_curve(a, b, arcs[0]), model.add_line(b, d), model.add_curve(c, d, arcs[1]), model.add_line(a, c)]
    return EntityRef("face", model.add_face(edges, surface=Cylinder((0, 0, z), (0, 0, 1), (1, 0, 0), 1, height, 0, Q)))


def test_an_arc_with_a_huge_start_angle_is_not_exact():
    """1.68 for a point on the arc: the phase is lost in the subtraction."""

    model = GeometryModel()
    curve = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 1e16 + 24, 6)
    a, b, on = (model.add_point(*curve.evaluate(t)) for t in (0., 1., .5))
    made = measure(model, (EntityRef("vertex", on), EntityRef("edge", model.add_curve(a, b, curve))))
    assert made.accuracy == "approximate" and made.value <= 1e-9 and "angles" in made.note


def test_huge_coordinates_are_not_exact():
    """1e80 for two lines that cross: the squares of cross products overflow."""

    model = GeometryModel()
    size = 1e80
    a, b = (EntityRef("edge", model.add_line(model.add_point(*(-size * np.array(way))), model.add_point(*(size * np.array(way)))))
            for way in ((1., 0., 0.), (0., 1., 0.)))
    for pair in ((a, b), (b, a)):
        made = measure(model, pair)
        assert made.accuracy == "approximate" and made.value <= 1e-9 * size


@pytest.mark.parametrize("z", [1e10, -1e10])
def test_a_cylinder_with_a_far_origin_is_not_exact(z):
    """4e-7 for a point on the face: the height above the stored origin is rounded."""

    model = GeometryModel()
    face, vertex = _quarter_shell(model, z), EntityRef("vertex", model.add_point(.6, .8, .5000004))
    try:
        made = measure(model, (vertex, face))
    except GeometryError as error:
        assert "cannot measure the distance" in str(error)
    else:
        assert made.accuracy == "approximate"


def test_a_witness_on_a_nearly_circular_ellipse_is_on_the_ellipse():
    """1e-10 off it, and called exact."""

    model = GeometryModel()
    curve = EllipticArc((0, 0, 0), (1, 0, 0), (0, 1 + 1e-10, 0), 0, Q)
    a, b = (model.add_point(*curve.evaluate(t)) for t in (0., 1.))
    made = measure(model, (EntityRef("vertex", b), EntityRef("edge", model.add_curve(a, b, curve))))
    x, y, _z = made.witnesses[1]
    assert made.accuracy == "approximate" and made.value <= 1e-15
    assert abs(x * x + (y / (1 + 1e-10)) ** 2 - 1.) <= 1e-14


def test_a_display_map_off_the_surface_is_not_measured():
    """5.9e-9 where the real gap is 0.4: the samples lay on the display map."""

    model = GeometryModel()
    face = _quarter_shell(model, 0., 100.)
    edge = EntityRef("edge", model.add_line(model.add_point(.84, 1.12, 49), model.add_point(.84, 1.12, 51)))
    before = measure(model, (edge, face))
    assert before.accuracy == "approximate" and abs(before.value - .4) <= 1e-6
    model.set_face_parameterization(face.id, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.4, 100, 0, Q))
    with pytest.raises(GeometryError, match="cannot measure the distance"):
        measure(model, (edge, face))
    # Too little for the edges to show, on a long face.
    model.set_face_parameterization(face.id, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.001, 100, 0, Q))
    with pytest.raises(GeometryError, match="display map"):
        measure(model, (edge, face))
    model.set_face_parameterization(face.id, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 100, 0, Q))
    assert abs(measure(model, (edge, face)).value - .4) <= 1e-6


def test_the_order_of_two_sampled_entities_does_not_matter():
    """0.5 one way and 0 the other: two samples were equally near, and only one was refined."""

    model = GeometryModel()

    def edge(points, knots):
        a, b = (model.add_point(*points[i]) for i in (0, -1))
        return EntityRef("edge", model.add_curve(a, b, NurbsCurve(1, knots, points)))

    a = edge(((0, 0, 0), (64, 0, 0)), (0, 0, 1, 1))
    b = edge(((63.5, -1, 0), (63.5, 1, 0), (0, .5, 0)), (0, 0, .5, 1, 1))
    one, other = measure(model, (a, b)), measure(model, (b, a))
    assert one.accuracy == "approximate" and one.value == other.value <= 1e-7
    assert one.witnesses == other.witnesses[::-1]


@pytest.mark.parametrize("h", [1e-7, 1e-9, 1e-5])
def test_a_slightly_warped_face_is_sampled_on_its_own_map(h):
    """1e-24, to a point of a fitted plane; the face is the saddle ``h (1 - 2 x)(1 - 2 y)``."""

    model = GeometryModel()
    face = _plate(model, [(0, 0, h), (1, 0, -h), (1, 1, h), (0, 1, -h)])
    made = measure(model, (EntityRef("vertex", model.add_point(.25, .25, 0)), face))
    x, y, z = made.witnesses[1]
    assert made.accuracy == "approximate" and abs(z - h * (1 - 2 * x) * (1 - 2 * y)) <= 1e-15
    assert abs(made.value - .25 * h) <= 1e-3 * h


@pytest.mark.parametrize("angle", [1e-6, 1e-8, 1e-10, 1e-13])
def test_nearly_parallel_lines_that_cross(angle):
    """9e-9 for two lines through the origin: the two parameters were rounded apart, each on its own."""

    model = GeometryModel()

    def line(way, low, high):
        a, b = (model.add_point(*(scale * x for x in way)) for scale in (low, high))
        return EntityRef("edge", model.add_line(a, b))

    way = np.array((-4.3, 4.7, -4.8))
    for k in range(30):
        beside = np.array((math.cos(k), math.sin(k), math.cos(3. * k)))
        a, b = line(way, -.25, .5), line(way + 8. * angle * beside, -.125, .5)
        for pair in ((a, b), (b, a)):
            made = measure(model, pair)
            assert made.accuracy == "exact" and made.value <= 1e-14


def test_a_short_piece_of_a_large_ellipse_is_not_a_circle():
    """1.9e-9 for the end of the arc: the ellipse was as good as a circle for its radius, not for its place."""

    model = GeometryModel()
    r, d = 35000., 1.9e-9
    curve = EllipticArc((0, -(r + d), 0), (r, 0, 0), (0, r + d, 0), Q, 1e-6)
    a, b = (model.add_point(*curve.evaluate(t)) for t in (0., 1.))
    made = measure(model, (EntityRef("vertex", a), EntityRef("edge", model.add_curve(a, b, curve))))
    assert made.accuracy == "approximate" and made.value <= 1e-9


def test_a_display_map_that_leaves_the_surface_between_the_samples_is_refused():
    """0 instead of 0.05: only the first samples were compared with the surface."""

    model = GeometryModel()
    ids = [model.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
    first = model.add_curve(*ids[:2], NurbsCurve(1, (0, 0, 1, 1), ((0, 0, 0), (1, 0, 0))))
    face = EntityRef("face", model.add_face([first] + [model.add_line(ids[k], ids[(k + 1) % 4]) for k in (1, 2, 3)],
                                            surface=RuledSurface(((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)))))
    vertex = EntityRef("vertex", model.add_point(49 / 96, .5, .05))
    assert abs(measure(model, (vertex, face)).value - .05) <= 1e-7
    model.set_face_parameterization(face.id, RuledSurface(
        *(tuple((i / 384, y, .05 if i == 196 else 0.) for i in range(385)) for y in (0., 1.))))
    assert abs(measure(model, (vertex, face)).value - .05) <= 1e-7         # in the plane of the face, without the map
    model = GeometryModel()
    face = _quarter_shell(model)
    at, count = 612, 1200               # between the samples, which are at odd multiples of 25
    vertex = EntityRef("vertex", model.add_point(1.05 * math.cos(Q * at / count), 1.05 * math.sin(Q * at / count), .5))
    model.add_line(vertex.id, model.add_point(2, 2, .5))
    edge = EntityRef("edge", max(model.edges))
    assert abs(measure(model, (edge, face)).value - .05) <= 1e-7
    radii = [1.05 if i == at else 1. for i in range(count + 1)]
    model.set_face_parameterization(face.id, RuledSurface(
        *(tuple((r * math.cos(Q * i / count), r * math.sin(Q * i / count), z) for i, r in enumerate(radii)) for z in (0., 1.))))
    with pytest.raises(GeometryError, match="display map of face"):
        measure(model, (edge, face))


def test_the_order_of_two_nearly_coaxial_arcs_does_not_matter():
    model = GeometryModel()
    edges = []
    for curve in (EllipticArc((0, 0, 0), (1, 0, 0), (0, 1, 0), 0, math.pi),
                  EllipticArc((0, 0, 2), (.5, 0, 5.5e-11), (0, .5, 0), 0, math.pi)):
        edges.append(EntityRef("edge", model.add_curve(*(model.add_point(*curve.evaluate(t)) for t in (0., 1.)), curve)))
    one, other = measure(model, edges), measure(model, edges[::-1])
    assert one.accuracy == other.accuracy == "exact" and one.value == other.value
    assert abs(one.value - math.hypot(.5, 2.)) <= 1e-9 and one.witnesses == other.witnesses[::-1]


def test_very_small_numbers_are_not_lost():
    """0 for two vertices 1e-200 apart, and 1e-82 for two lines that cross: the squares underflow."""

    model = GeometryModel(tolerance=TolerancePolicy(length=1e-220))
    made = measure(model, [EntityRef("vertex", model.add_point(x, 0, 0)) for x in (0., 1e-200)])
    assert (made.accuracy, made.value) == ("exact", 1e-200)
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-96))
    s = 1e-82
    made = measure(model, [EntityRef("edge", model.add_line(model.add_point(-x, -y, 0), model.add_point(x, y, 0)))
                           for x, y in ((s, 0), (0, s))])
    assert made.accuracy == "approximate"


@pytest.mark.parametrize("round_hole", [True, False])
def test_a_small_hole_in_a_large_sampled_plate(round_hole):
    """0 for a point in the hole: near the short sides of its polygon a point counted as on the plate."""

    size = 100.
    build = _Built()
    c = np.array((size * 12.5 / 24, size * 12.5 / 24, 0.))
    if round_hole:
        hole, expected = build.ring(c, .002), .002
    else:
        a, b = np.array((1., 1., 0.)) / math.sqrt(2.), np.array((-1., 1., 0.)) / math.sqrt(2.)
        hole = build.loop([c + s * a + t * b for s, t in ((-.066, -.0004), (.062, -.0004), (.062, .0004), (-.066, .0004))])
        expected = .0004
    corners = [(0, 0, 0), (size, 0, 0), (size, size, 0), (0, size, 0)]
    ids = [build.point(p) for p in corners]
    first = build.model.add_curve(*ids[:2], NurbsCurve(1, (0, 0, 1, 1), corners[:2]))
    face = build.model.add_face([first] + [build.model.add_line(ids[k], ids[(k + 1) % 4]) for k in (1, 2, 3)],
                                surface=Plane((0, 0, 0), (size, 0, 0), (0, size, 0)))
    trim_face(build.model, face, [[OrientedEdge(e, True) for e in hole]])
    _approximate(build.model, build.vertex(c), EntityRef("face", face), expected, slack=1e-9)


def test_nothing_between_a_round_hole_and_its_polygon_is_taken_for_the_plate():
    """0 instead of 0.002: the hole was as large as the polygon inside it."""

    build = _Built()
    size = 40.
    corners = [(0, 0, 0), (size, 0, 0), (size, size, 0), (0, size, 0)]
    ids = [build.point(p) for p in corners]
    first = build.model.add_curve(*ids[:2], NurbsCurve(1, (0, 0, 1, 1), corners[:2]))
    face = build.model.add_face([first] + [build.model.add_line(ids[k], ids[(k + 1) % 4]) for k in (1, 2, 3)],
                                surface=Plane((0, 0, 0), (size, 0, 0), (0, size, 0)))
    at = np.array((size * 12.5 / 24, size * 12.5 / 24, 0.))
    angle = math.pi / 128
    punch_hole(build.model, face, at - 9.998 * np.array((math.cos(angle), math.sin(angle), 0.)), 10.)
    for turn in np.linspace(0., math.pi / 2, 23):
        point = at - 9.998 * np.array((math.cos(angle) - math.cos(turn), math.sin(angle) - math.sin(turn), 0.))
        _approximate(build.model, build.vertex(point), EntityRef("face", max(build.model.faces)), .002, slack=1e-9)


def _skew_cylinder():
    """Directions that are 3e-6 from square: the radial one was given almost along the axis."""

    model = GeometryModel()
    support = Cylinder((0, 0, 0), (1, 1, 0), (1, 1, 1e-10), 1e-3, 2e-5, -Q, math.pi)
    v = 1e-3 * support.circumferential_direction
    arcs = [EllipticArc(z * support.axis, (0, 0, np.linalg.norm(v)), v, -Q, math.pi) for z in (0, support.height)]
    a, b, c, d = (model.add_point(*arc.evaluate(t)) for arc in arcs for t in (0., 1.))
    face = model.add_face([model.add_curve(a, b, arcs[0]), model.add_line(b, d), model.add_curve(c, d, arcs[1]),
                           model.add_line(c, a)], surface=support)
    return model, EntityRef("face", face), support


def test_a_cylinder_with_a_skew_frame_is_not_exact():
    """3.1e-9 for a point of the face."""

    model, face, support = _skew_cylinder()
    made = measure(model, (EntityRef("vertex", model.add_point(*support.evaluate(.5, .5))), face))
    assert made.accuracy == "approximate" and "not square" in made.note and made.value <= 1e-9


@pytest.mark.parametrize("round_face", [True, False])
def test_a_short_notch_between_the_samples_of_a_trim_is_not_lost(round_face):
    """2e-10 instead of 0.22: the notch takes a hundredth of the edge's parameter."""

    model = GeometryModel()
    knots, controls = (0, 0, .516, .52, .53, 1, 1), ((0, 0, 0), (.2, 0, 0), (.5, .6, 0), (.8, 0, 0), (1, 0, 0))
    if not round_face:
        ids = [model.add_point(*p) for p in ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))]
        face = model.add_face([model.add_curve(*ids[:2], NurbsCurve(1, knots, controls))]
                              + [model.add_line(ids[k], ids[(k + 1) % 4]) for k in (1, 2, 3)],
                              surface=RuledSurface(((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0))))
        _approximate(model, EntityRef("vertex", model.add_point(.5, .1, 0)), EntityRef("face", face),
                     .5 * .3 / math.hypot(.3, .6), slack=1e-9)
        return
    # The same on a cylinder patch, in chords that are within the tolerance of it.
    model = GeometryModel(tolerance=TolerancePolicy(length=1e-5, surface_residual=1e-5))
    t = np.concatenate((np.linspace(0, .2, 60)[:-1], np.linspace(.2, .8, 400), np.linspace(.8, 1, 60)[1:]))
    h = np.interp(t, (0, .2, .5, .8, 1), (0, 0, .6, 0, 0))
    points = np.column_stack((np.cos(Q * t), np.sin(Q * t), h))
    at = np.interp(t, (0, .2, .8, 1), (0, .5165, .5295, 1))
    curve = NurbsCurve(1, (0, *at, 1), tuple(map(tuple, points)))
    arc = EllipticArc((0, 0, 1), (1, 0, 0), (0, 1, 0), 0, Q)
    a, b, c, d = (model.add_point(*map(float, p)) for p in (points[0], points[-1], arc.evaluate(1.), arc.evaluate(0.)))
    face = model.add_face([model.add_curve(a, b, curve), model.add_line(b, c), model.add_curve(d, c, arc),
                           model.add_line(d, a)], surface=Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, Q))
    vertex = EntityRef("vertex", model.add_point(math.cos(Q / 2), math.sin(Q / 2), .1))
    try:
        made = measure(model, (vertex, EntityRef("face", face)))
    except GeometryError as error:
        assert "does not follow its edges" in str(error)
    else:
        assert made.accuracy == "approximate" and not _calculated(made) and made.value > .2


# ------------------------------------------------------------------ against an independent truth


def _gap(p, q):
    """The distance of two axis-parallel boxes ``(low, high)``."""

    return float(np.linalg.norm(np.maximum(0., np.maximum(p[0] - q[1], q[0] - p[1]))))


@pytest.mark.parametrize("frame", ["as built", "turned", "far and turned"], indirect=True)
def test_stepped_plates_agree_with_the_boxes_they_are_made_of(frame):
    """Random stepped plates on a lattice, in the three coordinate planes: touching, coplanar and crossing pairs."""

    rng = np.random.default_rng(20261230)
    made = _Built(frame)

    def plate():
        steps, corner, axis = rng.integers(1, 4, rng.integers(1, 5)), rng.integers(-3, 4, 3), int(rng.integers(3))

        def at(x, y):
            return corner + np.insert(np.array((x, y), dtype=float), axis, 0.)

        outline = [(0, 0), (len(steps), 0)]
        for k in reversed(range(len(steps))):
            outline += [(k + 1, steps[k]), (k, steps[k])]
        outline = [p for k, p in enumerate(outline) if p != outline[k - 1]]
        boxes = [(at(k, 0), at(k + 1, height)) for k, height in enumerate(steps)]
        return EntityRef("face", made.model.add_face(made.loop([at(*p) for p in outline]))), boxes

    plates = [plate() for _ in range(12)]
    dots = []
    for _ in range(12):
        point = rng.integers(-12, 18, 3) / 4
        dots.append((made.vertex(point), [(point, point)]))
    for k, (face, boxes) in enumerate(plates):
        for other, others in plates[k + 1:k + 5] + dots:
            made.check(other, face, min(_gap(p, q) for p in boxes for q in others))


# ------------------------------------------------------------------ display maps of a face without a stored surface (review round 11)


_SQUARE = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))


def _bare_square(corner=0.):
    model = GeometryModel()
    ids = model.add_points([(x, y, corner if x == y == 1 else 0.) for x, y, _z in _SQUARE])
    return model, EntityRef("face", model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])]))


def _raised(h):
    """Its sides leave those of the unit square by ``h`` in the middle."""

    return {
        "ruled": RuledSurface(((0, 0, 0), (.5, 0, h), (1, 0, 0)), ((0, 1, 0), (.5, 1, h), (1, 1, 0))),
        "coons": CoonsSurface(((0, 0, 0), (.5, 0, h), (1, 0, 0)), ((1, 0, 0), (1, 1, 0)),
                              ((0, 1, 0), (.5, 1, h), (1, 1, 0)), ((0, 0, 0), (0, 1, 0))),
        "nurbs": NurbsSurface(1, 1, (0, 0, .5, 1, 1), (0, 0, 1, 1),
                              tuple(((x, 0, z), (x, 1, z)) for x, z in ((0, 0), (.5, h), (1, 0)))),
        "plane": Plane((0, 0, h), (1, 0, 0), (0, 1, 0)),
    }


@pytest.mark.parametrize("kind", ["ruled", "coons", "nurbs", "plane"])
@pytest.mark.parametrize("h", [2e-7, 1e-3, .3])
def test_a_flat_face_is_not_where_its_display_map_is(kind, h):
    """0 instead of 2e-7 and a witness that much off the face: the edges are the face where no surface is stored."""

    model, face = _bare_square()
    model.set_face_parameterization(face.id, _raised(h)[kind])
    vertex = EntityRef("vertex", model.add_point(.5, .5, h))
    made = measure(model, (vertex, face))
    assert made.accuracy == "exact" and made.note == ""
    assert made.value == pytest.approx(h, abs=1e-15) and made.witnesses[1] == pytest.approx((.5, .5, 0.), abs=1e-15)
    bow = EntityRef("edge", model.add_spline(vertex.id, [model.add_point(.6, .6, 1)], model.add_point(.7, .5, 1)))
    made = measure(model, (bow, face))                  # sampled: the same face
    assert made.accuracy == "approximate" and made.value == pytest.approx(h, abs=1e-9)
    assert abs(made.witnesses[1][2]) <= 1e-15


@pytest.mark.parametrize("rise", [1e-6, 1e-3, .5])
@pytest.mark.parametrize("kind", ["ruled", "coons", "nurbs", "plane"])
def test_a_display_map_does_not_flatten_a_warped_face(kind, rise):
    """2.2e-10 instead of 6.25e-8: the face is z = rise * x * y, whatever it is shown on."""

    model, face = _bare_square(rise)
    below = EntityRef("vertex", model.add_point(.25, .25, 0))
    true = measure(model, (below, face))
    x, y, z = true.witnesses[1]
    assert true.value == pytest.approx(rise / 16, rel=.02) and z == pytest.approx(rise * x * y, abs=1e-12)
    normal = measure(model, face, quantity="normal")
    model.set_face_parameterization(face.id, _raised(0.)[kind])
    made = measure(model, (below, face))
    assert made.accuracy == "approximate" and made.value == pytest.approx(true.value, abs=1e-12)
    x, y, z = made.witnesses[1]
    assert z == pytest.approx(rise * x * y, abs=1e-12)
    made = measure(model, face, quantity="normal")
    assert made.accuracy == "approximate"
    (x, y, z), slope = made.witnesses[0], np.array((-rise * made.witnesses[0][1], -rise * made.witnesses[0][0], 1.))
    assert z == pytest.approx(rise * x * y, abs=1e-12)
    np.testing.assert_allclose(made.value, slope / np.linalg.norm(slope), atol=1e-9)
    np.testing.assert_allclose(made.value, normal.value, atol=1e-9)
    assert model.faces[face.id].parameterization is not None         # the model is as it was


def test_the_distance_to_a_flat_face_is_exact_whatever_it_is_shown_on():
    """The stored plane and the edges are the face; only the normal is not claimed to be exact with a display map."""

    for shown in (XY, Plane((0, 0, 1e-5), (1, 0, 0), (0, 1, 0)), Plane((0, 0, 0), (0, 1, 0), (1, 0, 0))):
        model = GeometryModel()
        ids = model.add_points(_SQUARE)
        face = EntityRef("face", model.add_face([model.add_line(a, b) for a, b in zip(ids, ids[1:] + ids[:1])], surface=XY))
        model.set_face_parameterization(face.id, shown)
        made = measure(model, (EntityRef("vertex", model.add_point(.5, .5, 1)), face))
        assert (made.accuracy, made.note) == ("exact", "") and made.value == 1. and made.witnesses[1] == (.5, .5, 0.)


def test_a_hole_cut_by_one_closed_intersection_curve_is_a_hole():
    """The one form of a face trimmed by such curves that keeps its answers: approximate, and nothing in the hole."""

    b = Builder(SHEET2)
    hole = [b.curve(s, p, q) for s, p, q, _ in circle_loop()]
    face = EntityRef("face", b.face(b.loop((0, 0), (1, 0), (1, 1), (0, 1)), hole))
    rim = np.vstack([b.model.sample_edge(edge, np.linspace(0, 1, 2001)) for edge, _forward in hole])
    middle = rim.mean(axis=0)
    for up in (0., 1.):
        vertex = EntityRef("vertex", b.model.add_point(*(middle + (.05, 0, up))))
        made = measure(b.model, (vertex, face))
        assert made.accuracy == "approximate" and "sampled" in made.note
        assert made.value == pytest.approx(np.linalg.norm(rim - middle - (.05, 0, up), axis=1).min(), abs=1e-6)
    made = measure(b.model, face, quantity="normal")
    (point,) = made.witnesses
    assert made.accuracy == "approximate" and np.linalg.norm(rim - point, axis=1).min() > .01
    assert not (np.all(np.array(point[:2]) > rim.min(axis=0)[:2]) and np.all(np.array(point[:2]) < rim.max(axis=0)[:2]))


def test_the_note_says_that_the_points_are_on_the_display_map():
    model = GeometryModel()
    face = _quarter_shell(model)
    edge = EntityRef("edge", model.add_line(model.add_point(1.05, 0, .5), model.add_point(2, 2, .5)))
    assert "display map" not in measure(model, (edge, face)).note
    model.set_face_parameterization(face.id, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 1., 0, Q))
    made = measure(model, (edge, face))
    assert made.accuracy == "approximate" and f"on the display map of face {face.id}" in made.note
