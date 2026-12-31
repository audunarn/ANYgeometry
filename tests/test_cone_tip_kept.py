"""A cut through a pointed cone keeps every tip, whichever end of the cone the point is stored at.

``cone(2, 0, 2)`` stores its panels from the rim to the point. The chart collapses there, at ``v = 1``, and the angle jumps
from one edge to the next. The area of a loop left that jump out: a tip piece got the area 0 or a wrong sign and was dropped,
and the check that no material is lost used the same sum. The expected areas are those of the unrolled cone.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
import pytest

from anygeometry import ConnectionIntent, GeometryModel, IntersectionBatchPolicy, apply_intersections, plan_intersections
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import _side_crossings
from anygeometry.curves import EllipticArc
from anygeometry.entities import OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.generators import cone
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.surfaces import Cone, Cylinder, Plane

POLICY = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
RADIUS = HEIGHT = 2.
SLANT = math.hypot(RADIUS, HEIGHT)
TIP = np.array((0., 0., HEIGHT))
RIM, POINT = "stored from the rim", "stored from the point"


def _cone(stored, panels):
    """The same cone in space, rim at z = 0 and point at z = 2."""
    if stored == RIM:
        return cone(RADIUS, 0., HEIGHT, circumferential_segments=panels)
    return cone(0., RADIUS, HEIGHT, circumferential_segments=panels, origin=TIP, axis=(0., 0., -1.))


def _plate(model, *corners):
    return model.add_plate(model.add_points(corners))


def _deck(model, height, rise=0.):
    return _plate(model, (-3., -3., height-rise), (3., -3., height+rise), (3., 3., height+rise), (-3., 3., height-rise))


def _connect(model):
    apply_intersections(model, plan_intersections(
        model, [model.handle("face", face) for face in sorted(model.faces)], policy=POLICY), policy=POLICY)
    assert model.validate_topology() == ()


def _pieces(model):
    """``(area, whether the piece ends in the point)`` of every piece of the cone, from its edges alone."""
    result = []
    for face in model.faces.values():
        if type(face.surface) is not Cone:
            continue
        assert not face.holes
        area, tip = 0., False
        for use in face.loop:
            points = np.asarray(model.sample_edge(use.edge, np.linspace(0., 1., 2001))) - TIP
            points = points if use.forward else points[::-1]
            tip = tip or min(np.linalg.norm(points[0]), np.linalg.norm(points[-1])) < 1e-9
            x, y = points[:, 0], points[:, 1]
            area += .5*float(np.sum(x[:-1]*y[1:]-x[1:]*y[:-1]))      # in plan view, where the slope is one factor
        result.append((abs(area)*SLANT/RADIUS, tip))
    return sorted(result)


def _true(model):
    return pytest.approx(sum(area for area, _ in _pieces(model)), abs=1e-5)


CASES = [(4, 1.)] + [(panels, height) for panels in (3, 4, 6, 8) for height in (.3, .6, .9, 1., 1.1, 1.4, 1.7)
                     if (panels, height) != (4, 1.)] + [(12, .6), (12, 1.), (16, 1.4)]


@pytest.mark.parametrize("panels, height", CASES)
def test_a_deck_keeps_both_pieces_of_every_panel(panels, height):
    model = _cone(RIM, panels)
    _deck(model, height)
    _connect(model)

    pieces = _pieces(model)
    radius = RADIUS*(1.-height/HEIGHT)
    slant = SLANT*radius/RADIUS
    # A chord sum of an arc of angle ``step`` is sin(step)/step of the sector; the sampled areas are corrected by it.
    step = math.tau/panels/2000
    chord = math.sin(step)/step
    tips = [area/chord for area, tip in pieces if tip]
    rings = [area/chord for area, tip in pieces if not tip]
    assert tips == pytest.approx([math.pi*radius*slant/panels]*panels, abs=1e-9)
    assert rings == pytest.approx([math.pi*(RADIUS+radius)*(SLANT-slant)/panels]*panels, abs=1e-9)
    users = Counter(len(model.faces_using_edge(edge)) for edge in model.edges)
    assert users[4] == panels                                         # two pieces of the cone and two of the deck
    assert all(face.surface.radius_end < face.surface.radius_start and face.surface.axis[2] == 1.
               for face in model.faces.values() if type(face.surface) is Cone)      # stored as before, from the rim


def _bracket(model):
    _plate(model, (.9, .1, .5), (3., .1, .5), (3., .1, 1.2), (.9, .1, 1.2))


def _through_the_point(model):
    _plate(model, (-3., 0., -1.), (3., 0., -1.), (3., 0., 3.), (-3., 0., 3.))


def _two_through_the_point(model):
    for x, y in ((3., 0.), (0., 3.)):
        _plate(model, (-x, -y, -1.), (x, y, -1.), (x, y, 3.), (-x, -y, 3.))


NEIGHBOURS = {
    "deck": lambda model: _deck(model, 1.),
    "two decks": lambda model: (_deck(model, .7), _deck(model, 1.3)),
    "sloping deck": lambda model: _deck(model, 1., .3),
    "small deck": lambda model: _plate(model, (.4, -.5, 1.1), (2.5, -.5, 1.1), (2.5, .5, 1.1), (.4, .5, 1.1)),
    "bracket": _bracket,
    "bulkhead": lambda model: _plate(model, (-3., .31, -1.), (3., .31, -1.), (3., .31, 3.), (-3., .31, 3.)),
    "bulkhead through the point": _through_the_point,
    "two bulkheads through the point": _two_through_the_point,
}


@pytest.mark.parametrize("neighbour", NEIGHBOURS)
def test_both_ways_of_storing_give_the_same_faces_and_joints(neighbour):
    answers = []
    for stored in (RIM, POINT):
        model = _cone(stored, 6)
        whole = _true(model)
        NEIGHBOURS[neighbour](model)
        _connect(model)
        pieces = _pieces(model)
        assert sum(area for area, _ in pieces) == whole
        users = Counter(len(model.faces_using_edge(edge)) for edge in model.edges)
        answers.append((len(model.faces), users, [tip for _, tip in pieces], [area for area, _ in pieces]))
    assert answers[0][:3] == answers[1][:3]
    assert answers[0][3] == pytest.approx(answers[1][3], abs=1e-9)


@pytest.mark.parametrize("panels", (3, 4, 12))
def test_the_area_of_a_panel_counts_the_jump_at_the_point(panels):
    exact = math.pi*RADIUS*SLANT/panels
    for stored in (RIM, POINT):
        model = _cone(stored, panels)
        for face in model.faces:
            domain = MaterialDomain.from_model(model, face)
            assert abs(domain.area_loop(domain.boundaries[0], 1e-11)) == pytest.approx(1., abs=1e-10)
            assert abs(domain.world_area_loop(domain.boundaries[0], 1e-11)) == pytest.approx(exact, abs=1e-9)
            assert domain.original_world_area(1e-11) == pytest.approx(exact, abs=1e-9)


@pytest.mark.parametrize("stored", (RIM, POINT))
def test_rulings_to_the_point_cut_a_panel_in_order(stored):
    model = _cone(stored, 6)
    domain = MaterialDomain.from_model(model, min(model.faces))
    cuts = (.2, .45, .85)
    traces = [ArrangementPath(LinePath(tuple(domain.support.evaluate(u, 0.)), tuple(domain.support.evaluate(u, 1.))))
              for u in cuts]
    arrangement = arrange_material(domain, traces, tolerance=1e-9)
    assert len(arrangement.cells) == 4 and arrangement.area == pytest.approx(1., abs=1e-10)
    areas = []
    for cell in arrangement.cells:
        assert len(cell.outer) == 3 and not cell.holes
        loop = tuple(ArrangementPath(arrangement.paths[edge].curve if forward
                                     else arrangement.paths[edge].curve.subcurve(1., 0.)) for edge, forward in cell.outer)
        areas.append(abs(domain.area_loop(loop, 1e-11)))
    assert sorted(areas) == pytest.approx(sorted((.2, .25, .4, .15)), abs=1e-9)


def _across(model, normal, off=0.):
    """A large square plate at the distance ``off`` from the point of the cone, to the rounding of its corners."""
    normal = np.asarray(normal, dtype=float)/np.linalg.norm(normal)
    first = np.cross(normal, (1., 0., 0.) if abs(normal[0]) < .7 else (0., 1., 0.))
    first /= np.linalg.norm(first)
    second = np.cross(normal, first)
    return _plate(model, *(tuple(map(float, TIP+off*normal+5.*(i*first+j*second)))
                           for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))))


REFUSED = re.compile("passes close to the apex|stored and nominal boundary verdicts do not agree|retained trace is not proved")


@pytest.mark.parametrize("panels", (4, 5, 6))
@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("off", (0., -1e-11, 3e-10))
def test_a_plate_beside_the_point_is_never_missed(panels, seed, off):
    """The plane was found to meet the cone in its point alone, and the two cuts were dropped without a message."""
    draw = np.random.default_rng(seed)
    angle, lean = draw.uniform(0., math.tau), draw.uniform(-.6, .6)
    normal = np.array((math.cos(angle), math.sin(angle), lean))       # flatter than a ruling: two cuts
    model = _cone(RIM, panels)
    whole = _true(model)
    _across(model, normal, off)
    try:
        _connect(model)
    except GeometryError as refusal:
        assert REFUSED.search(str(refusal)), str(refusal)
        assert (off, seed) not in ((0., 1), (0., 2)), "cut before"
        return
    pieces = _pieces(model)
    assert len(pieces) == panels+2
    assert sum(area for area, _ in pieces) == whole


def test_a_plate_beside_the_point_cuts_both_panels():
    """Review 1: 1e-11 m from the point, past its rounding: five whole panels came back without a message."""
    angle = 4.84890069456441
    model = _cone(RIM, 5)
    _across(model, (math.cos(angle), math.sin(angle), .770627771485355), -1e-11)
    _connect(model)
    assert len(_pieces(model)) == 7 and model.validate_topology() == ()


def _shared_cuts(model, normal, point):
    """``(cone faces, other faces)`` of every edge of the cone that lies in the plate's plane."""
    result = []
    for edge in model.edges:
        cones = [type(model.faces[face].surface) is Cone for face in model.faces_using_edge(edge)]
        if any(cones) and np.abs((np.asarray(model.sample_edge(edge, np.array((0., .5, 1.))))-point) @ normal).max() < 1e-9:
            result.append((sum(cones), len(cones)-sum(cones)))
    return result


@pytest.mark.parametrize("below", (.1, 1e-2, 1e-3, 1e-4, 1e-6))
def test_a_deck_close_under_the_point_shares_its_edges(below):
    """Review 2: 1e-4 m under the point the deck and the cone had an edge each in the same place, without a message."""
    model = _cone(RIM, 4)
    _deck(model, HEIGHT-below)
    _connect(model)
    assert len(_pieces(model)) == 8
    assert _shared_cuts(model, np.array((0., 0., 1.)), TIP-(0., 0., below)) == [(2, 2)]*4


@pytest.mark.parametrize("panels", (4, 5))
@pytest.mark.parametrize("depth", (2e-9, 3.9e-9, 6e-9, 1e-7, 1e-4, 1e-2))
def test_a_sloping_plate_under_the_point_cuts_every_panel_or_is_refused(panels, depth):
    """Nanometres under the point the cut was found 1e-8 m off and ended on no edge: some panels stayed whole."""
    normal = np.array((.05169537, .01268564, .99858233))
    normal /= np.linalg.norm(normal)
    model = _cone(RIM, panels)
    _across(model, normal, -depth)
    try:
        _connect(model)
    except GeometryError:
        assert depth < 1e-2
        return
    assert len(_pieces(model)) == 2*panels and _shared_cuts(model, normal, TIP-depth*normal) == [(2, 2)]*panels


@pytest.mark.parametrize("height", (1e-6, 1e-4, 1e-2))
@pytest.mark.parametrize("wide", (2e-8, 1e-6, 1e-3, .5))
def test_a_deck_under_the_point_of_a_shallow_cone_is_never_missed(height, wide):
    """Review 3: the point 1e-14 m above the deck, the ring it cuts 2e-8 m wide: the cone came back whole without a message."""
    model = _shallow(height)
    level = height*(1-wide/RADIUS)
    _plate(model, (-5., -5., level), (5., -5., level), (5., 5., level), (-5., 5., level))
    try:
        _connect(model)
    except GeometryError:
        assert wide < 1e-7
        return
    assert len(_pieces(model)) == 2
    cuts = _shared_cuts(model, np.array((0., 0., 1.)), np.array((0., 0., level)))
    assert [cut for cut in cuts if cut != (1, 0)] == [(2, 2)]         # (1, 0): sides of the lowest cone, within 1e-9 m of the deck


@pytest.mark.parametrize("below", (1e-7, 1e-5, 1e-3, 1e-1))
@pytest.mark.parametrize("digits", (1, 100, 10_000))
def test_a_plate_parallel_to_the_wall_but_for_its_last_digits_is_not_lost(below, digits):
    """Review 5: the ellipse was drawn beside the wall, ended on no edge and cut nothing: all pieces whole, no message."""
    model = _shallow(HEIGHT)
    plane = Plane((0., 0., HEIGHT - below), (1., 0., -(1. - digits * 2.**-53)), (0., 1., 0.))
    corners = model.add_points([plane.evaluate(x, y) for x, y in ((.1, 2e-8), (1.8, 2e-8), (1.8, 3.), (.1, 3.))])
    model.add_face([model.add_line(corners[k-1], corners[k]) for k in range(4)], surface=plane)
    with pytest.raises(GeometryError):                                # as before the repair of the tips
        _connect(model)


@pytest.mark.parametrize("panels,height,radius,half,answered", (
    (16, .1, 2e-9, 3., False),              # review 6: each arc too short to be kept, the cone stayed whole
    (8, 2., 1e-7, 3., True), (8, 2., 2.1e-6, 30., True), (8, .1, 1e-6, 3., True),   # plate and cone got an edge each
    (4, 8., 6.7e-8, 3., True), (4, 8., 6.7e-8, 300., False)))       # the big plate did not resolve the small ring
def test_a_small_ring_round_the_point_is_on_every_panel_and_the_plate_or_refused(panels, height, radius, half, answered):
    model = cone(2., 0., height, circumferential_segments=panels)
    level = height - radius * height / 2.
    model.add_plate(model.add_points([(x, y, level) for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))]))
    if not answered:
        with pytest.raises(GeometryError, match="passes close to the apex|a cell beside a joint is too small"):
            _connect(model)
        return
    _connect(model)
    users = [sorted(type(model.faces[face].surface).__name__ for face in model.faces_using_edge(edge)) for edge in model.edges]
    assert users.count(["Cone", "Cone", "Plane", "Plane"]) == panels
    assert len(_pieces(model)) == 2 * panels


def _round_wall(model, foot, axis, first, last, length, panels):
    """The wall of a pipe (one radius) or of a cone, panel by panel."""
    foot, axis = np.array(foot, float), np.array(axis, float)
    across = np.cross(axis, (0., 1., 0.))
    up, step = np.cross(axis, across), math.tau/panels
    def ring(centre, radius):
        if not radius:
            return [model.add_point(*centre)]*panels
        return [model.add_point(*(centre + radius*(math.cos(k*step)*across + math.sin(k*step)*up))) for k in range(panels)]
    ends = ((foot, first, ring(foot, first)), (foot + length*axis, last, ring(foot + length*axis, last)))
    sides = [model.add_line(*pair) for pair in zip(ends[0][2], ends[1][2])]
    for k in range(panels):
        arcs = [model.add_curve(points[k], points[(k+1) % panels], EllipticArc(centre, radius*across, radius*up, k*step, step))
                if radius else None for centre, radius, points in ends]
        loop = [OrientedEdge(arcs[0], True), OrientedEdge(sides[(k+1) % panels], True)]
        loop += ([OrientedEdge(arcs[1], False)] if last else []) + [OrientedEdge(sides[k], False)]
        support = (Cylinder(foot, axis, across, first, length, k*step, step) if first == last else
                   Cone(foot, axis, across, first, last, length, k*step, step))
        model.add_face_from_loop(loop, surface=support)


def test_a_lying_pipe_that_just_dips_the_point_is_not_missed():
    """Review 9: the ring round the point, 1.3e-9 m below it, was dropped without a message; the plates had a check for it, the pipes had none."""
    model = cone(2., 0., 2., circumferential_segments=8)
    _round_wall(model, (-3., 0., 2. - 1.3e-9 - 20.), (1., 0., 0.), 20., 20., 6., 3)
    with pytest.raises(GeometryError, match="passes close to the apex"):
        _connect(model)


@pytest.mark.parametrize("first,last", ((1e-6, 1e-6), (.02, .02), (.5, .5), (.3, .9), (.02, 0.)))
@pytest.mark.parametrize("panels", (4, 8))
def test_a_pipe_or_a_cone_round_the_point_shares_its_cut(first, last, panels):
    model = cone(2., 0., 2., circumferential_segments=panels)
    _round_wall(model, (0., 0., 1.), (0., 0., 1.), first, last, 2., 4)
    whole = sum(MaterialDomain.from_model(model, face).original_world_area(1e-10) for face in model.faces)
    _connect(model)
    users = Counter(len(model.faces_using_edge(edge)) for edge in model.edges)
    assert set(users) == {1, 2, 4} and users[4] == panels and not model.validate_topology()
    assert sum(MaterialDomain.from_model(model, face).original_world_area(1e-10) for face in model.faces) == pytest.approx(
        whole, abs=1e-8)


def test_where_a_side_passes_through_a_plate_a_pipe_or_a_cone():
    side = LinePath((-2., 0., .5), (2., 0., .5))
    pipe = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., 0., math.tau)
    funnel = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2., 1., 0., math.tau)
    plate = Plane((.25, 0., 0.), (0., 1., 0.), (0., 0., 1.))
    for support, stations in ((pipe, (-1., 1.)), (funnel, (-1.5, 1.5)), (plate, (.25,))):
        assert sorted(_side_crossings(support, side, 1e-9)) == pytest.approx([(x, 0., .5) for x in stations], abs=1e-12)
    # Review 10: the depth of a dip is measured with the radius where the side dips, not with that at its start.
    pointed = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 50., 0., 100., 0., math.tau)
    widening = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 6., 10., 0., math.tau)
    for wall, radius, slope, z in ((pointed, .5, -.5, 99.), (widening, 5., .5, 8.)):
        for depth, tilt, count in ((5e-10, 0., 0), (3e-9, 0., 2), (1e-6, 0., 2), (5e-10, .9*slope, 2)):     # tilted it goes deeper
            start, end = ((radius - depth, y, z + tilt*y) for y in (-2000., 30.))
            assert len(list(_side_crossings(wall, LinePath(start, end), 1e-9))) == count
    # Review 11: along a side that leans almost as much as the wall the deepest place is not in the middle: .95e-9 there, 1.67e-9 at the most.
    even = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 0., 2., 2., 0., math.tau)
    start, end = (.0050499981047974485, -6.17972828499514e-6, .00505000000000011), (1.9949499999952023, 6.17972828499514e-6, 1.9949499999999998)
    assert [point[2] for point in _side_crossings(even, LinePath(start, end), 1e-9)] == pytest.approx([.01, 1.99], abs=1e-3)
    for part, count in ((.999, 2), (1.001, 0)):         # the same side is 1.6651e-9 deep at the most
        assert len(list(_side_crossings(even, LinePath(start, end), part*1.6651078e-9))) == count
    # Where the radius is less than the tolerance the side can only touch; the wall moved in is then on the other half of the cone.
    for x, z in ((0., 1e-10), (2e-10, 5e-10), (0., -5e-10)):
        assert not list(_side_crossings(even, LinePath((x, -1., z), (x, 1., z)), 1e-9))
    assert len(list(_side_crossings(even, LinePath((0., -1., 3e-9), (0., 1., 3e-9)), 1e-9))) == 2
    steep = LinePath((1e-6, 0., 101.), (1e-6, 0., 99.))         # steeper than the wall: through it 2e-6 m from the point
    assert [point[2] for point in _side_crossings(pointed, steep, 1e-9)] == pytest.approx([100. + 2e-6, 100. - 2e-6], abs=1e-9)
    for height, count in ((1. - 1e-10, 0), (1. - 1e-7, 2), (1. + 1e-7, 0)):      # a touch, a chord, past the pipe
        assert len(list(_side_crossings(pipe, LinePath((-2., height, .5), (2., height, .5)), 1e-9))) == count


def test_a_plate_along_the_wall_beside_the_point_is_not_answered_with_a_coarse_curve():
    """Review 4: one last digit under the point and nearly tangent, the shared edge was 19 nm off the cut."""
    model = _shallow(HEIGHT)
    plane = Plane((0., 0., math.nextafter(HEIGHT, 0.)), (1., 0., -math.nextafter(1., 0.)), (0., 1., -1.3e-8))
    corners = model.add_points([plane.evaluate(x, y) for x, y in ((.1, 2e-8), (1.8, 2e-8), (1.8, 3.), (.1, 3.))])
    model.add_face([model.add_line(corners[k-1], corners[k]) for k in range(4)], surface=plane)
    with pytest.raises(GeometryError, match="passes close to the apex"):
        _connect(model)


def test_plate_and_cone_do_not_take_two_edges_for_one_cut():
    """Review 8: a loose arc 9e-9 m off the wall was taken for the cut by a 2 km deck alone, for its larger tolerance."""
    half, shear = 1000., 2e-7
    model, radius, turned, wide = GeometryModel(), 100., .78, .7
    def at(x, y, z):
        return x*math.cos(turned) - y*math.sin(turned), x*math.sin(turned) + y*math.cos(turned), z
    def deck():
        return model.add_plate(model.add_points([(x*half, y*half, radius) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    deck()
    along, across = radius*math.cos(wide), radius*math.sin(wide)
    first, second, third, fourth, tip = model.add_points([at(*point) for point in (
        (2*along, -2*across, 0.), (2*along, 2*across, 0.), (along, across, radius), (along, -across, radius), (0., 0., 2*radius))])
    rim = model.add_curve(first, second, EllipticArc((0., 0., 0.), at(2*radius, 0., 0.), at(0., 2*radius, 0.), -wide, 2*wide))
    model.add_face([rim, model.add_line(second, third), model.add_line(third, tip), model.add_line(tip, fourth),
                    model.add_line(fourth, first)],
                   surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2*radius, 0., 2*radius, turned - wide, 2*wide))
    model.add_curve(fourth, third, EllipticArc(at(0., -shear*math.cos(wide), radius), at(radius, shear, 0.), at(0., radius, 0.),
                                               -wide, 2*wide))
    with pytest.raises(GeometryError, match="a joint did not become one edge"):
        _connect(model)


def _shallow(height):
    model = GeometryModel()
    first, last, tip = model.add_points([(RADIUS, 0., 0.), (0., RADIUS, 0.), (0., 0., height)])
    rim = model.add_curve(first, last, EllipticArc((0., 0., 0.), (RADIUS, 0., 0.), (0., RADIUS, 0.), 0., math.pi/2))
    model.add_face([rim, model.add_line(last, tip), model.add_line(tip, first)],
                   surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), RADIUS, 0., height, 0., math.pi/2))
    return model


def test_the_area_of_a_thin_ring_and_cap_round_the_point():
    """Review 2: a thin sloping ellipse that just encloses the axis; the ring round it and the cap in it."""
    thin = 2e-7
    lean, middle = 1+thin, 1/(2+thin)
    long, short = lean*middle, math.sqrt(thin/(2+thin))
    def loop(center, u_vector, v_vector, first):
        return tuple(ArrangementPath(EllipticArc(center, u_vector, v_vector, first+k*math.pi/2, math.pi/2)) for k in range(4))
    rim = loop((0., 0., 0.), (2., 0., 0.), (0., 2., 0.), 0.)
    inner = loop((middle, 0., 2-(middle+thin)/lean), (long, 0., -long/lean), (0., short, 0.), math.pi/4)
    support = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 0., 2., 0., math.tau)
    cap = math.pi*math.sqrt(2)*long*short
    assert MaterialDomain(1, support, (inner,)).original_world_area(1e-11) == pytest.approx(cap, abs=1e-12)
    assert MaterialDomain(1, support, (rim, inner)).original_world_area(1e-11) == pytest.approx(
        4*math.pi*math.sqrt(2)-cap, abs=1e-10)


def test_a_full_turn_face_round_the_point_has_its_area():
    """Review 1: one face round the whole cone, bounded by its rim alone, had the area 0 when stored from the rim."""
    for first, last, level in ((RADIUS, 0., 0.), (0., RADIUS, HEIGHT)):
        model, at = GeometryModel(), lambda k: (RADIUS*math.cos(k*math.pi/4), RADIUS*math.sin(k*math.pi/4), level)
        points = model.add_points([at(k) for k in range(8)])
        rim = [OrientedEdge(model.add_arc(points[k], points[k+1], points[(k+2) % 8]), True) for k in (0, 2, 4, 6)]
        face = model.add_face_from_loop(rim, surface=Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), first, last, HEIGHT, 0., math.tau))
        area = MaterialDomain.from_model(model, face).original_world_area(1e-11)
        assert area == pytest.approx(math.pi*RADIUS*SLANT, abs=1e-9)


@pytest.mark.parametrize("panels", (4, 6, 8))
@pytest.mark.parametrize("slope", (0., .1, .35, .7))
@pytest.mark.parametrize("off", (1e-16, 1e-12, 3e-10, 9e-10, 2e-9, -1e-16, -1e-12))
def test_a_plate_that_passes_the_point_only_touches_it(panels, slope, off):
    """Flatter than the wall and past the point, or with its whole ring within the tolerance of it: nothing is cut."""
    model = _cone(RIM, panels)
    level = np.array((math.cos(.3), math.sin(.3), 0.))
    up = np.array((-math.sin(.3)*math.cos(slope), math.cos(.3)*math.cos(slope), math.sin(slope)))
    middle = np.array((0., 0., HEIGHT)) + off*np.cross(level, up)
    model.add_plate(model.add_points([tuple(middle + 4.*i*level + 4.*j*up) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    if (off, slope) == (9e-10, .7):                 # almost as steep as the wall, at the edge of the tolerance: refused on main too
        with pytest.raises(GeometryError, match="not closable"):
            _connect(model)
        return
    _connect(model)
    walls = {face for face, entry in model.faces.items() if type(entry.surface) is Cone}
    assert len(walls) == panels
    plates = model.faces.keys() - walls
    assert sum(MaterialDomain.from_model(model, face).original_world_area(1e-10) for face in plates) == pytest.approx(64., abs=1e-9)
    tip, = (vertex for vertex in model.vertices if math.dist(model.vertex_position(vertex), (0., 0., HEIGHT)) < 1e-12
            and any(walls & set(model.faces_using_edge(edge)) for edge in model.edges_using_vertex(vertex)))
    shared = any(plates & set(model.faces_using_edge(edge)) for edge in model.edges_using_vertex(tip))
    assert shared == (abs(off) <= 1e-9)


def test_a_deck_on_the_point_only_touches_it():
    model = _cone(RIM, 4)
    _deck(model, HEIGHT)
    plan = plan_intersections(model, [model.handle("face", face) for face in sorted(model.faces)], policy=POLICY)
    assert not any(path.source_edge is None for item in plan.arrangements for path in item.paths
                   if type(item.support) is Cone)
