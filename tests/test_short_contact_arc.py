"""A plate that dips a little past the end of a wall touches it along a short arc: both are joined along it, or the plan refuses.

The parameter error of a point on an arc grows as 1/sweep. The end of a short arc was found twice, as the end and as a
station beside it, so the free end of the arc in the plate was taken for a crossing and got no seams; the plate then
stayed whole, without a message, while the wall was cut along the arc.
"""
import math

import numpy as np
import pytest

from anygeometry import GeometryModel, apply_intersections, plan_intersections
from anygeometry.arrangement_geometry import LinePath, freeze_edge, point_parameters
from anygeometry.entities import OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.operations import punch_hole
from anygeometry.surfaces import Cone, Cylinder, Plane
from anygeometry.tolerance import TolerancePolicy

TOLERANCE = 1e-9
SLOPE = .2


def frame(seed):
    """A turned and shifted frame: the fault needs the rounding of ordinary coordinates."""
    rng = np.random.default_rng(seed)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    turn[:, 2] *= np.sign(np.linalg.det(turn))
    return turn, rng.normal(size=3)


def wall_and_plate(seed, *, cone=False, top=False, backwards=False, short=0., dip=1e-7, two=False):
    """A wall (or two that share a ruling inside the contact) and a plate that dips ``dip`` past its end."""
    turn, origin = frame(seed)
    radius, height, sweep = 1.3, 1.1, 1.7
    other = radius + (.35 if cone else 0.)
    at = .45 * sweep
    end = other if top else radius
    half = math.sqrt(2 * dip / (SLOPE * end))              # half the angle of the contact
    cuts = (0., at + .4 * half, sweep) if two else (0., sweep)

    def place(x, y, z):
        return tuple(map(float, origin + turn @ np.array((x, y, z))))

    def size(z):
        return radius + (other - radius) * z / height

    model = GeometryModel()
    points = {(i, z): model.add_point(*place(size(z) * math.cos(a), size(z) * math.sin(a), z))
              for i, a in enumerate(cuts) for z in (0., height)}
    rulings = [model.add_line(points[i, 0.], points[i, height]) for i in range(len(cuts))]
    walls = []
    for i, (first, last) in enumerate(zip(cuts, cuts[1:])):
        def arc(z):
            u, v = (tuple(map(float, turn[:, k] * size(z))) for k in (0, 1))
            if backwards:
                return model.add_curve(points[i + 1, z], points[i, z],
                                       EllipticArc(place(0, 0, z), u, v, last, first - last))
            return model.add_curve(points[i, z], points[i + 1, z],
                                   EllipticArc(place(0, 0, z), u, v, first, last - first))
        low, high = (0., height - short) if top else (short, height)
        chart = (place(0, 0, low), turn[:, 2], turn[:, 0])
        angles = (high - low, first, last - first)
        surface = Cone(*chart, size(low), size(high), *angles) if cone else Cylinder(*chart, radius, *angles)
        walls.append(model.add_face_from_loop([
            OrientedEdge(arc(0.), not backwards), OrientedEdge(rulings[i + 1], True),
            OrientedEdge(arc(height), backwards), OrientedEdge(rulings[i], False)], surface=surface))

    def corner(x, y):
        rise = dip + SLOPE * (x * math.cos(at) + y * math.sin(at) - end)
        return place(x, y, height - rise if top else rise)

    plate = model.add_plate(model.add_points([corner(x, y) for x, y in ((-9, -9), (9, -9), (9, 9), (-9, 9))]))
    return model, walls, plate


def joint(model, walls, plate):
    """The number of edges that a flat and a curved face share after the plan is applied."""
    handles = [model.handle("face", face) for face in (*walls, plate)]
    apply_intersections(model, plan_intersections(model, handles, policy="connect"), policy="connect")
    uses = {}
    for face in model.faces.values():
        for loop in (face.loop, *face.holes):
            for use in loop:
                uses.setdefault(use.edge, set()).add(type(face.surface) is Plane)
    return sum(len(kinds) == 2 for kinds in uses.values())


@pytest.mark.parametrize("sweep", [3e-2, 1e-3, 1e-5, 1e-7])
def test_the_end_of_a_short_arc_is_one_parameter(sweep):
    for seed in range(40):
        turn, origin = frame(seed)
        arc = EllipticArc(tuple(origin), tuple(1.3 * turn[:, 0]), tuple(1.3 * turn[:, 1]), .3 + .1 * seed, sweep)
        for end in (0., 1.):
            assert point_parameters(arc, arc.evaluate(end), tolerance=TOLERANCE) == (end,)
            assert point_parameters(arc.subcurve(1., 0.), arc.evaluate(end), tolerance=TOLERANCE) == (1. - end,)


def test_a_station_farther_than_the_tolerance_from_the_end_is_kept():
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 1e-3)
    for step in (2e-9, 1e-7):                              # lengths along the arc
        parameter = step / 1e-3
        found = point_parameters(arc, arc.evaluate(parameter), tolerance=TOLERANCE)
        assert len(found) == 1 and abs(found[0] - parameter) < 1e-9
    circle = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    assert point_parameters(circle, (1., 0., 0.), tolerance=TOLERANCE) == (0., 1.)   # the closed curve lies between


@pytest.mark.parametrize("options", [
    dict(), dict(backwards=True), dict(top=True), dict(short=1e-3), dict(cone=True), dict(cone=True, top=True),
    dict(cone=True, backwards=True, short=1e-3), dict(two=True), dict(two=True, cone=True, top=True),
], ids=lambda options: "-".join(options) or "fitting")
def test_a_short_contact_joins_wall_and_plate(options):
    for seed in range(2):
        for dip in (3e-8, 1e-7):
            model, walls, plate = wall_and_plate(seed, dip=dip, **options)
            assert joint(model, walls, plate) >= len(walls), (seed, dip)


@pytest.mark.parametrize("cone", [False, True])
def test_a_short_circular_joint_is_one_edge(cone):
    """The side of a level plate pokes through the middle of a wall. The joint is a circle, which is stored through three
    points; on a short arc they give another center, or none, and the plate then got an edge of its own on the same place."""
    for seed in range(3):
        for dip in (2e-8, 2e-7, 3e-5):
            model, (wall,), _plate = wall_and_plate(seed, cone=cone)
            turn, origin = frame(seed)
            surface = model.faces[wall].surface
            level, angle = .5, .7
            reach = 1.3 + (.35 * level / 1.1 if cone else 0.)
            out, along = (turn @ np.array(v) for v in ((math.cos(angle), math.sin(angle), 0.),
                                                       (-math.sin(angle), math.cos(angle), 0.)))
            center = origin + level * turn[:, 2]
            side = model.add_plate(model.add_points([tuple(map(float, center + x * out + y * along)) for x, y in (
                (reach - dip, -6.), (9., -6.), (9., 6.), (reach - dip, 6.))]))
            assert joint(model, (wall,), side) == 1, (seed, dip)
            shared = [edge for edge in model.edges if {type(model.faces[face].surface)
                                                       for face in model.faces_using_edge(edge)} == {Plane, type(surface)}]
            middle = turn.T @ (freeze_edge(model, shared[0]).evaluate(.5) - origin)
            assert abs(math.hypot(middle[0], middle[1]) - reach) < 1e-8 and abs(middle[2] - level) < 1e-8


def test_the_rim_stays_shared_with_the_wall_below():
    """A rim stored through three points is divided at the short contact; its short piece stays one edge of both walls."""
    for seed in range(6):
        turn, origin = frame(seed)

        def place(angle, z):
            return tuple(map(float, origin + turn @ np.array((1.3 * math.cos(angle), 1.3 * math.sin(angle), z))))

        model = GeometryModel()
        points = {(a, z): model.add_point(*place(a, z)) for a in (0., 1.7) for z in (-1., 0., 1.)}
        arcs = {z: model.add_arc(points[0., z], model.add_point(*place(.85, z)), points[1.7, z]) for z in (-1., 0., 1.)}
        lower, wall = (model.add_face_from_loop([
            OrientedEdge(arcs[z], True), OrientedEdge(model.add_line(points[1.7, z], points[1.7, z + 1.]), True),
            OrientedEdge(arcs[z + 1.], False), OrientedEdge(model.add_line(points[0., z], points[0., z + 1.]), False)],
            surface=Cylinder(place_axis(turn, origin, z), turn[:, 2], turn[:, 0], 1.3, 1., 0., 1.7)) for z in (-1., 0.))
        dip = 1e-7

        def corner(x, y):
            return tuple(map(float, origin + turn @ np.array((x, y, dip + SLOPE * (x * math.cos(.8) + y * math.sin(.8) - 1.3)))))

        plate = model.add_plate(model.add_points([corner(x, y) for x, y in ((-9, -9), (9, -9), (9, 9), (-9, 9))]))
        assert joint(model, (wall,), plate) >= 1, seed
        rim = [use.edge for use in model.faces[lower].loop
               if all(abs((np.array(model.vertex_position(v)) - origin) @ turn[:, 2]) < 1e-8
                      for v in (model.edges[use.edge].start, model.edges[use.edge].end))]
        assert len(rim) >= 3 and all(len(model.faces_using_edge(edge)) == 2 for edge in rim), seed


def place_axis(turn, origin, z):
    return tuple(map(float, origin + z * turn[:, 2]))


def test_an_edge_that_joins_nothing_is_refused(monkeypatch):
    """Whatever leaves a trace without seams, the face is not returned as if there were no trace."""
    from anygeometry import material_arrangement
    monkeypatch.setattr(material_arrangement, "_add_exact_planar_seams", lambda *arguments, **options: 0)
    corners = ((0., 0., 0.), (4., 0., 0.), (4., 4., 0.), (0., 4., 0.))
    outline = tuple(ArrangementPath(LinePath(a, b)) for a, b in zip(corners, (*corners[1:], corners[0])))
    domain = MaterialDomain(1, Plane((0., 0., 0.), (4., 0., 0.), (0., 4., 0.)), (outline,))
    trace = ArrangementPath(EllipticArc((2., 2., 0.), (1., 0., 0.), (0., 1., 0.), 0., .5), owners=(1, 2))
    with pytest.raises(GeometryError, match="unresolved bridge"):
        arrange_material(domain, (trace,), tolerance=TOLERANCE)


def level_plate(seed, *, sweep, size, corner=None, height=1., policy=None):
    """A wall of radius 1.3 and a level plate of half width ``size`` through its middle; ``corner``: a vertex that the
    side of the wall has so far above the end of the joint."""
    turn, origin = frame(seed)

    def place(x, y, z):
        return tuple(map(float, origin + turn @ np.array((x, y, z))))

    def rim(start, end, z):
        return model.add_curve(start, end, EllipticArc(place(0, 0, z), *(tuple(1.3 * turn[:, k]) for k in (0, 1)), 0., sweep))

    model = GeometryModel() if policy is None else GeometryModel(tolerance=policy)
    a, b, c, d = (model.add_point(*place(1.3 * math.cos(t), 1.3 * math.sin(t), z))
                  for t, z in ((0., 0.), (sweep, 0.), (sweep, height), (0., height)))
    side = [d, a] if corner is None else [d, model.add_point(*place(1.3, 0., .5 + corner)), a]
    wall = model.add_face_from_loop([
        OrientedEdge(rim(a, b, 0.), True), OrientedEdge(model.add_line(b, c), True), OrientedEdge(rim(d, c, height), False),
        *(OrientedEdge(model.add_line(*ends), True) for ends in zip(side, side[1:]))],
        surface=Cylinder(place(0, 0, 0), turn[:, 2], turn[:, 0], 1.3, height, 0., sweep))
    plate = model.add_plate(model.add_points([place(x * size, y * size, .5) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]))
    return model, wall, plate


def test_a_joint_whose_end_moves_to_a_corner_of_the_wall_is_one_edge():
    for seed in range(3):
        for corner in (5e-11, 5e-10):
            model, wall, plate = level_plate(seed, sweep=1e-2, size=9., corner=corner)
            assert joint(model, (wall,), plate) == 1, (seed, corner)


@pytest.mark.parametrize("sweep", [1.7, .1, 1e-2])
def test_an_end_moved_farther_than_a_curve_may_end_from_its_vertex(sweep):
    """The faces are large enough to move the end of the joint by 15 nm to a corner; a curve must end within 10 nm of its
    vertices. The arc through the vertices was kept as the joint, and must be."""
    policy = TolerancePolicy(relative_length=1e-9, surface_residual=1e-6, curve_fit_residual=1e-8)
    for seed in range(2):
        model, wall, plate = level_plate(seed, sweep=sweep, size=9., corner=1.5e-8, height=300., policy=policy)
        assert joint(model, (wall,), plate) >= 1, seed


@pytest.mark.parametrize("size", [1e4, 1e5])
def test_a_joint_too_small_for_a_large_plate_is_refused(size):
    """The cells beside the joint are below the area tolerance of the plate, which left them and the joint out."""
    for seed in range(3):
        model, wall, plate = level_plate(seed, sweep=1e-4, size=size)
        with pytest.raises(GeometryError, match="too small for the tolerances of this face"):
            joint(model, (wall,), plate)
    model, wall, plate = level_plate(0, sweep=1.7, size=size)
    assert joint(model, (wall,), plate) >= 1


def test_a_joint_that_apply_does_not_share_is_refused(monkeypatch):
    """Whatever keeps the second face from finding the edge of the first, the model is not returned with two edges."""
    from anygeometry import batch_intersections
    model, wall, plate = level_plate(0, sweep=1., size=9.)
    handles = [model.handle("face", face) for face in (wall, plate)]
    plan = plan_intersections(model, handles, policy="connect")
    real, edges = batch_intersections._coincident, len(model.edges)
    monkeypatch.setattr(batch_intersections, "_coincident", lambda first, second, tolerance: (
        isinstance(first, LinePath) and real(first, second, tolerance)))
    with pytest.raises(GeometryError, match="one edge of both of its faces"):
        apply_intersections(model, plan, policy="connect")
    assert len(model.edges) == edges                       # nothing was changed


def test_a_joint_that_leaves_the_rim_of_a_hole_open_is_refused():
    """A plate touches the rim of a hole. Over 10 micrometres rounding puts the joint inside the hole, within the tolerance of the
    rim: the plate with the hole keeps the rim there, the other its own edge, and the two are not joined."""
    turn, origin = frame(2)

    def place(x, y, z):
        return tuple(map(float, origin + turn @ np.array((x, y, z))))

    model = GeometryModel()
    holed = model.add_plate(model.add_points([place(x, y, 0.) for x, y in ((-3, -3), (3, -3), (3, 3), (-3, 3))]))
    punch_hole(model, holed, place(0., 0., 0.), 1.)
    model.add_plate(model.add_points([place(*p) for p in ((-4., 1., -1.), (4., 1., -1.), (4., 1., 1.), (-4., 1., 1.))]))
    handles = [model.handle("face", face) for face in sorted(model.faces)]
    with pytest.raises(GeometryError, match="too small for the tolerances of this face"):
        plan_intersections(model, handles, policy="connect")
