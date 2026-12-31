"""A plate that dips a little past the end of a wall touches it along a short arc: both are joined along it, or the plan refuses.

The parameter error of a point on an arc grows as 1/sweep. The end of a short arc was found twice, as the end and as a
station beside it, so the free end of the arc in the plate was taken for a crossing and got no seams; the plate then
stayed whole, without a message, while the wall was cut along the arc.
"""
import itertools
import math
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import GeometryModel, apply_intersections, plan_intersections
from anygeometry.arrangement_geometry import LinePath, freeze_edge, point_parameters
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.generators import cylinder
from anygeometry.joint_edges import query_joint_edge
from anygeometry.material_arrangement import (ArrangementCell, ArrangementPath, MaterialArrangement, MaterialDomain,
                                              arrange_material)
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


def round_plate_beside_a_joint(sweep, cells):
    """A plate with a side that is an arc, and a joint along the chord of the arc; ``cells`` are the paths of its cells."""
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., sweep)
    ends = [tuple(map(float, arc.evaluate(t))) for t in (0., 1.)]
    paths = (ArrangementPath(arc, source_edge=1), ArrangementPath(LinePath(*ends), owners=(1, 2)),
             ArrangementPath(LinePath(ends[1], (0., 0., 0.)), source_edge=2),
             ArrangementPath(LinePath((0., 0., 0.), ends[0]), source_edge=3))
    return MaterialArrangement(1, paths, tuple(ArrangementCell(tuple((k, True) for k in cell)) for cell in cells), 1.)


def test_a_joint_has_a_cell_on_both_sides_or_takes_the_place_of_a_rim():
    from anygeometry.batch_intersections import _normalise_cells
    replaced = round_plate_beside_a_joint(4e-5, [(1, 2, 3)])       # the arc lies 2e-10 from the joint
    assert _normalise_cells(replaced) is replaced
    for sweep, cells in ((4e-5, [(0, 2, 3)]),                      # the joint is in no cell
                         (1e-3, [(1, 2, 3)])):                     # the cell between joint and arc is missing: 1.2e-7 wide
        with pytest.raises(GeometryError, match="face:1: a cell beside a joint is too small"):
            _normalise_cells(round_plate_beside_a_joint(sweep, cells))


def test_a_replaced_piece_of_a_rim_that_a_neighbour_shares_is_refused(monkeypatch):
    """The neighbour would keep the piece, and come loose from the face that took another edge in its place."""
    from anygeometry import batch_intersections
    model = GeometryModel()
    a, b, c, d, e, f = model.add_points([(0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., 0.), (2., -1., 0.), (0., -1., 0.)])
    common = model.add_line(a, b)
    plate = model.add_face([common, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    model.add_face([common, model.add_line(b, e), model.add_line(e, f), model.add_line(f, a)])
    cross = model.add_plate(model.add_points([(-1., .5, -1.), (3., .5, -1.), (3., .5, 1.), (-1., .5, 1.)]))
    real = batch_intersections._normalise_cells

    def bowed(arrangement):
        index = next((k for k, path in enumerate(arrangement.paths) if path.source_edge == common), None)
        if index is None:
            return real(arrangement)
        radius, start = 1e3, arrangement.paths[index].curve.evaluate(0.)
        half = math.asin(1. / radius)                              # another edge with the same ends
        way = 1. if start[0] == 0. else -1.
        arc = EllipticArc((1., -radius * math.cos(half), 0.), (0., radius, 0.), (way * radius, 0., 0.), -half, 2 * half)
        assert np.linalg.norm(arc.evaluate(0.) - start) < 1e-10
        paths = (*arrangement.paths, ArrangementPath(arc))
        swap = lambda loop: tuple((len(paths) - 1 if k == index else k, forward) for k, forward in loop)
        return real(replace(arrangement, paths=paths, cells=tuple(
            ArrangementCell(swap(cell.outer), tuple(map(swap, cell.holes))) for cell in arrangement.cells)))

    monkeypatch.setattr(batch_intersections, "_normalise_cells", bowed)
    plan = plan_intersections(model, [model.handle("face", face) for face in (plate, cross)], policy="connect")
    with pytest.raises(GeometryError, match="one edge of both of its faces"):
        apply_intersections(model, plan, policy="connect")


def test_only_a_piece_with_a_proven_distance_takes_the_place_of_another():
    from anygeometry.batch_intersections import _takes_place_of
    arc = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 4e-5)            # 2e-10 from its chord
    chord = LinePath(tuple(arc.evaluate(0.)), tuple(arc.evaluate(1.)))
    assert _takes_place_of(arc, chord, TOLERANCE) and _takes_place_of(LinePath(chord.end, chord.start), arc, TOLERANCE)
    assert not _takes_place_of(arc, chord, 1e-10)                                    # too far
    assert not _takes_place_of(arc, LinePath(chord.start, (1., 1e-5, 0.)), TOLERANCE)     # another end
    assert not _takes_place_of(arc, arc, TOLERANCE)                                  # two arcs: no bound
    flat = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1e-10, 0.), -.1, 2.1)        # its middle is not over the middle of its chord
    assert not _takes_place_of(flat, LinePath(tuple(flat.evaluate(0.)), tuple(flat.evaluate(1.))), TOLERANCE)
    for height, taken in ((9e-10, True), (1.1e-9, False)):                          # up to the tolerance, not beyond
        bow = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., math.sqrt(8 * height))
        assert _takes_place_of(bow, LinePath(tuple(bow.evaluate(0.)), tuple(bow.evaluate(1.))), TOLERANCE) == taken
    turn = EllipticArc((0., 0., 0.), (1e-10, 0., 0.), (0., 1e-10, 0.), 0., 6.)
    assert not _takes_place_of(turn, LinePath(tuple(turn.evaluate(0.)), tuple(turn.evaluate(1.))), TOLERANCE)


def loose_edges(model):
    """Pairs of edges on one place, with the same ends, that no face uses both of."""
    users, spans = {}, {}
    for face in model.faces.values():
        for loop in (face.loop, *face.holes):
            for use in loop:
                users.setdefault(use.edge, set()).add(face.id)
    for edge in users:
        spans.setdefault(frozenset((model.edges[edge].start, model.edges[edge].end)), []).append(edge)
    return [(a, b) for same in spans.values() for i, a in enumerate(same) for b in same[:i] if not users[a] & users[b]
            and np.linalg.norm(freeze_edge(model, a).evaluate(.5) - freeze_edge(model, b).evaluate(.5)) <= TOLERANCE]


def plate_across_a_hole(seed, inside, *, start=-4., second_hole=False, first=None, last=None, member=None):
    """A plate whose joint runs ``inside`` within the rim of a hole of radius 1: the rim is nearer than the tolerance there."""
    turn, origin = frame(seed)

    def place(x, y, z):
        return tuple(map(float, origin + turn @ np.array((x, y, z))))

    model = GeometryModel()
    if first is not None:
        model.add_plate(model.add_points([place(*point) for point in first]))
    flat = model.add_plate(model.add_points([place(x, y, 0.) for x, y in ((-3, -3), (3, -3), (3, 3), (-3, 3))]))
    punch_hole(model, flat, place(0., 0., 0.), 1.)
    y = 1. - inside
    if second_hole:
        other = model.add_plate(model.add_points([place(x, y, z) for x, z in ((-3, -3), (3, -3), (3, 3), (-3, 3))]))
        punch_hole(model, other, place(0., y, 1.), y)
    else:
        model.add_plate(model.add_points([place(x, y, z) for x, z in ((start, -1), (4, -1), (4, 1), (start, 1))]))
    if last is not None:
        model.add_plate(model.add_points([place(*point) for point in last]))
    if member is not None:
        model.add_member([model.add_line(*model.add_points([place(*point) for point in member]))])
    return model


@pytest.mark.parametrize("inside, options", [(1e-11, {}), (6e-10, {}), (9e-10, {}), (1e-10, {"start": -.5}), (9e-10, {"start": -.5})])
def test_the_rim_of_a_hole_is_the_edge_of_a_plate_that_passes_within_the_tolerance(inside, options):
    """The joint stops where it meets the rim. Between these points (9 to 85 micrometre) the plate had a seam of its own."""
    joined = 0
    for seed in range(3):
        model = plate_across_a_hole(seed, inside, **options)
        try:
            apply_intersections(model, plan_intersections(model, [model.handle("face", f) for f in sorted(model.faces)], policy="connect"),
                                policy="connect")
        except GeometryError:
            continue
        assert not loose_edges(model)
        shared = [edge for edge in model.edges if len(model.faces_using_edge(edge)) == 3]
        for edge in shared:                       # it is a rim and a joint, not a seam that a mesher may take away
            assert "intersection_decomposition_seam" not in model.tags_for(EntityRef("edge", edge))
        joined += bool(shared)
    assert joined


def connect(model, faces):
    return apply_intersections(model, plan_intersections(model, [model.handle("face", f) for f in faces], policy="connect"), policy="connect")


def test_a_plate_farther_inside_the_hole_keeps_its_gap():
    """3e-9 inside the rim the two are apart: two joints, and an edge each between them."""
    model = plate_across_a_hole(2, 3e-9)
    result = connect(model, sorted(model.faces))
    assert not loose_edges(model) and len(result.joint_edges) == 2


def test_a_rim_that_closes_a_joint_is_declared_between_its_sheets():
    """It was one edge of three faces, but not in the answer, and not declared as a joint of the two sheets."""
    model = plate_across_a_hole(2, 9e-10)
    faces = sorted(model.faces)
    for face in faces:
        model.add_sheet((face,))
    result = connect(model, faces)
    rim, = (edge for edge in model.edges if len(model.faces_using_edge(edge)) == 3)
    assert rim in {handle.id for handle in result.joint_edges} and query_joint_edge(model, rim).declared


def test_only_the_rim_of_the_joined_face_closes_a_joint():
    """The axis of a member that is not in the plan has the same ends and is as near: it is not the edge of the plate."""
    model = plate_across_a_hole(2, 9e-10)
    faces = sorted(model.faces)
    plan = plan_intersections(model, [model.handle("face", f) for f in faces], policy="connect")
    ends = min((path.curve for path in plan.arrangements[0].paths if path.source_edge is not None),
               key=lambda curve: np.linalg.norm(curve.evaluate(1.) - curve.evaluate(0.)))
    middle = (ends.evaluate(0.) + ends.evaluate(1.)) / 2
    flat = model.faces[faces[0]]
    rim = next(use.edge for hole in flat.holes for use in hole
               if point_parameters(freeze_edge(model, use.edge), ends.evaluate(.5), tolerance=TOLERANCE))
    stations = sorted(point_parameters(freeze_edge(model, rim), ends.evaluate(t), tolerance=TOLERANCE)[0] for t in (0., 1.))
    first, (_, rest) = model.split_edge(rim, stations[0])
    second, (short, _) = model.split_edge(rest, (stations[1] - stations[0]) / (1. - stations[0]))
    a, b = (np.asarray(model.vertex_position(v)) for v in (first, second))
    centre = np.mean([model.vertex_position(use_end) for hole in model.faces[faces[0]].holes for use in hole
                      for use_end in (model.edges[use.edge].start,)], axis=0)
    across = centre - middle - (centre - middle) @ (b - a) / ((b - a) @ (b - a)) * (b - a)
    across /= np.linalg.norm(across)
    half, sweep = np.linalg.norm(b - a) / 2, 2.
    u = 6e-10 / (1. - math.cos(sweep / 2)) * across                                  # 6e-10 to the other side of the chord
    v = half / math.sin(sweep / 2) * (b - a) / np.linalg.norm(b - a)
    bowed = EllipticArc(tuple((a + b) / 2 - math.cos(sweep / 2) * u), tuple(u), tuple(v), -sweep / 2, sweep)
    built = GeometryModel()                                 # the same faces again, where the axis has a lower number than the rim
    at = {vertex: built.add_point(*model.vertex_position(vertex)) for vertex in model.vertices}
    axis = built.add_curve(at[first], at[second], bowed)
    built.add_member([axis])
    edges = {}
    for face in (model.faces[f] for f in faces):
        loops = []
        for loop in (face.loop, *face.holes):
            for use in loop:
                old = model.edges[use.edge]
                if use.edge not in edges:
                    curve, corners = freeze_edge(model, use.edge), (at[old.start], at[old.end])
                    edges[use.edge] = built.add_line(*corners) if type(curve) is LinePath else built.add_curve(*corners, curve)
            loops.append(tuple(OrientedEdge(edges[use.edge], use.forward) for use in loop))
        new = built.add_face_from_loop(loops[0], surface=face.surface)
        built._put_entity("face", replace(built.faces[new], holes=tuple(loops[1:])))
    connect(built, sorted(built.faces))
    assert not built.faces_using_edge(axis) and not loose_edges(built)
    assert len(built.faces_using_edge(edges[short])) == 3


def test_near_rims_that_are_no_joint_are_left_alone():
    """Two plates share two corners; their rims bow 6e-10 into each. A third plate cuts both elsewhere."""
    model = GeometryModel()
    a, b = model.add_points([(0., 0., 0.), (1e-3, 0., 0.)])
    faces = []
    for direction in ((0., 1., 0.), (0., 0., 1.)):
        radius = 1e-6 / (8 * 6e-10)
        half = math.asin(5e-4 / radius)
        into = np.asarray(direction)
        centre = np.array((5e-4, 0., 0.)) + (6e-10 - radius) * into
        rim = model.add_curve(a, b, EllipticArc(tuple(centre), (0., *(radius * into)[1:]), (radius, 0., 0.), -half, 2 * half))
        c, d = model.add_points([(1e-3, *(2 * into)[1:]), (0., *(2 * into)[1:])])
        faces.append(model.add_face_from_loop([OrientedEdge(rim, True), OrientedEdge(model.add_line(b, c), True),
            OrientedEdge(model.add_line(c, d), True), OrientedEdge(model.add_line(d, a), True)],
            surface=Plane((0., 0., 0.), (1., 0., 0.), direction)))
    faces.append(model.add_plate(model.add_points([(-1., -.5, 1.5), (1., -.5, 1.5), (1., 1.5, -.5), (-1., 1.5, -.5)])))
    connect(model, faces)
    assert sum(len(model.faces_using_edge(edge)) >= 3 for edge in model.edges) == 2


@pytest.mark.parametrize("inside", [1e-12, 1e-11, 1e-10, -3e-10])
def test_two_rims_that_pass_within_the_tolerance_are_never_loose(inside):
    """Two arcs in two planes: no bound is proven, so the call is refused where they do not become one edge."""
    refused = 0
    for seed in range(3):
        model = plate_across_a_hole(seed, inside, second_hole=True)
        before = model.revision
        try:
            apply_intersections(model, plan_intersections(model, [model.handle("face", f) for f in sorted(model.faces)], policy="connect"),
                                policy="connect")
        except GeometryError as error:
            refused += "did not become one edge" in str(error)
            assert model.revision == before
            continue
        assert not loose_edges(model)
    assert refused


CUTTER = ((0., .5, -.6), (0., 1.5, -.6), (0., 1.5, .6), (0., .5, .6))


@pytest.mark.parametrize("options", [
    {"last": CUTTER}, {"first": CUTTER}, {"last": tuple((1e-5, y, z) for _, y, z in CUTTER)},
    {"last": tuple((0., max(y, 1.), z) for _, y, z in CUTTER)}, {"last": tuple((0., min(y, 1.), z) for _, y, z in CUTTER)},
    {"last": tuple((x, 1. - 9e-10 + 1e-4 * x, z) for x, z in ((-.2, -.6), (.2, -.6), (.2, .6), (-.2, .6)))},
    {"member": ((0., .5, 0.), (0., 1.5, 0.))}, {"member": ((0., 1., -.5), (0., 1., .5))}, {"member": ((0., .5, -.01), (0., 1.5, .01))}],
    ids=["cutter", "cutter first", "beside the middle", "from the rim", "to the rim", "along the joint", "member", "member along the plate", "slanted member"])
@pytest.mark.parametrize("inside", [2e-10, 9e-10])
def test_a_divided_gap_in_a_joint_is_never_left_open(inside, options):
    """A third plate or a member divides the rim, the seam or both between the ends of the joint, some of them only when
    the vertices are merged at the end."""
    for seed in range(3):
        model = plate_across_a_hole(seed, inside, **options)
        try:
            apply_intersections(model, plan_intersections(model, [
                *(model.handle("face", f) for f in sorted(model.faces)), *(model.handle("member", f) for f in sorted(model.members))],
                policy="connect"), policy="connect")
        except GeometryError:
            continue
        assert not loose_edges(model)
        turn, origin = frame(seed)
        for edge in model.edges:                            # nothing short on the joint belongs to one face only
            ends = (freeze_edge(model, edge).evaluate(np.array((0., 1.))) - origin) @ turn
            if np.linalg.norm(ends[1] - ends[0]) < 1e-4 and np.abs(ends - (0., 1., 0.)).max() < 1e-4:
                assert len(model.faces_using_edge(edge)) != 1


@pytest.mark.parametrize("inside", [1e-11, 9e-10, 1.5e-9])
def test_a_plate_along_a_pipe_has_two_joints_and_no_more(inside):
    """The joints are two straight lines side by side, 9 to 110 micrometre apart. The end of the pipe between them is near
    the plate, but it does not continue a joint: it is not taken, and not refused."""
    turn, origin = frame(1)

    def place(x, y, z):
        return tuple(map(float, origin + turn @ np.array((x, y, z))))

    model = GeometryModel()
    model.insert_model(cylinder(1., 1., origin=place(0., 0., 0.), axis=tuple(map(float, turn[:, 2])),
                                radial_direction=tuple(map(float, turn @ np.array((math.cos(.6), math.sin(.6), 0.)))),
                                circumferential_segments=3))
    model.add_plate(model.add_points([place(x, 1. - inside, z) for x, z in ((-3, -1), (3, -1), (3, 2), (-3, 2))]))
    result = connect(model, sorted(model.faces))
    assert len(result.joint_edges) == 2 and len(model.faces) == 14


def plates_with_bowed_rims(angle, rim):
    """Two plates that meet along a line, except between two points of it, where each has a rim of its own."""
    model, faces = GeometryModel(), []
    for turned in (0., angle):
        up = np.array((0., math.cos(turned), math.sin(turned)))
        p = model.add_points([tuple(np.array((x, 0., 0.)) + y * up) for x, y in ((-3, -1), (-.01, 0), (.01, 0), (3, -1), (3, 2), (-3, 2))])
        faces.append(model.add_face_from_loop([
            OrientedEdge(rim(model, p[1], p[2], up) if i == 1 else model.add_line(p[i], p[(i + 1) % 6]), True) for i in range(6)],
            surface=Plane((0., 0., 0.), (1., 0., 0.), tuple(up))))
    return model, faces


def test_two_rims_beside_the_joint_are_left_alone():
    """Both rims bow 2e-7 away from the line of the joint. They are 2e-10 apart there, and not on the joint."""
    radius = (.01 ** 2 + 2e-7 ** 2) / (2 * 2e-7)
    half = math.asin(.01 / radius)
    model, faces = plates_with_bowed_rims(1e-3, lambda model, a, b, up: model.add_curve(
        a, b, EllipticArc(tuple((2e-7 - radius) * up), tuple(radius * up), (radius, 0., 0.), -half, 2 * half)))
    result = connect(model, faces)
    assert len(result.joint_edges) == 2 and len(model.faces) == 6


def test_a_rim_that_leaves_the_joint_between_two_stations_is_left_alone():
    """Each rim is 1.006e-9 from the line at its farthest point; at nine even stations it is .995e-9."""
    model, faces = plates_with_bowed_rims(.55, lambda model, a, b, up: model.add_spline(a, model.add_points(
        [tuple(np.array((x, 0., 0.)) + y * up) for x, y in ((-.01 / 3, 2.2635e-9), (.01 / 3, 0.))]), b))
    result = connect(model, faces)
    assert len(result.joint_edges) == 2 and len(model.faces) == 6


def test_a_rim_with_two_peaks_that_leaves_the_joint_is_left_alone():
    """Each rim is a curve of degree 16 with a peak of .87e-9 and a higher one of 1.18e-9, just over the tolerance. The
    rims are .64e-9 from each other, but they are not on the joint."""
    heights = {1: 3.1e-9, 8: 4.4e-9}
    model, faces = plates_with_bowed_rims(.55, lambda model, a, b, up: model.add_spline(a, model.add_points(
        [tuple(np.array((-.01 + .02 * k / 16, 0., 0.)) + heights.get(k, 0.) * up) for k in range(1, 16)]), b))
    result = connect(model, faces)
    assert len(result.joint_edges) == 2 and len(model.faces) == 6


def gap_in_a_joint(joint, rims):
    """Only the edges: two pieces of a joint of the faces 1 and 2, and between them a chain of edges for each of the two."""
    from anygeometry.batch_intersections import _refuse_loose_joints
    model, users = GeometryModel(), {}
    vertices = {}

    def edge(curve, owners):
        corners = [vertices.setdefault(tuple(np.round(curve.evaluate(t), 8)), None) or vertices.setdefault(
            tuple(np.round(curve.evaluate(t), 8)), None) or model.add_point(*curve.evaluate(t)) for t in (0., 1.)]
        for t, corner in zip((0., 1.), corners):
            vertices[tuple(np.round(curve.evaluate(t), 8))] = corner
        made = (model.add_line(*corners) if type(curve) is LinePath else model.add_curve(*corners, curve)
                if type(curve) is EllipticArc else
                model.add_spline(corners[0], model.add_points(curve.controls[1:-1]), corners[1]))
        users[made] = set(owners)
        return made

    joints = [(edge(curve, (1, 2)), (1, 2)) for curve in joint]
    for owner, chain in enumerate(rims, 1):
        for curve in chain:
            edge(curve, (owner,))
    checks = []
    try:
        _refuse_loose_joints(model, joints, users.__getitem__, {1: TOLERANCE, 2: TOLERANCE}, lambda: checks.append(1))
    except GeometryError:
        return True, len(checks)
    return False, len(checks)


@pytest.mark.parametrize("pieces", [1, 2, 3, 7])
@pytest.mark.parametrize("apart, loose", [(5e-10, True), (3e-9, False)])
def test_a_gap_in_a_curved_joint_is_found_however_it_is_divided(pieces, apart, loose):
    circle = EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), -.6, 1.2)
    bowed = EllipticArc((-apart * math.cos(.4) / (1 - math.cos(.4)), 0., 0.), (1. + apart / (1 - math.cos(.4)), 0., 0.), (0., 1., 0.), -.4, .8)
    cut = [k / pieces for k in range(pieces + 1)]
    rims = [[curve.subcurve(a, b) for a, b in zip(cut, cut[1:])] for curve in (circle.subcurve(1 / 6, 5 / 6), bowed)]
    assert gap_in_a_joint([circle.subcurve(0., 1 / 6), circle.subcurve(5 / 6, 1.)], rims)[0] == loose


def test_a_long_chain_costs_in_proportion_and_can_be_cancelled(monkeypatch):
    import anygeometry.material_arrangement as arrangement
    calls, original = [], arrangement._closest
    monkeypatch.setattr(arrangement, "_closest", lambda *a: calls.append(1) or original(*a))
    counts = []
    for pieces in (32, 64):
        calls.clear()
        x = np.linspace(0., 1e-3, pieces + 1)
        chains = [[LinePath((x[k], side * 2e-10 * (0 < k), 0.), (x[k + 1], side * 2e-10 * (k + 1 < pieces), 0.)) for k in range(pieces)]
                  for side in (-1, 1)]
        found, checks = gap_in_a_joint([LinePath((-1., 0., 0.), (0., 0., 0.)), LinePath((1e-3, 0., 0.), (1., 0., 0.))], chains)
        assert found and checks > len(calls) / 8
        counts.append(len(calls))
    assert counts[1] < 2.5 * counts[0]


@pytest.mark.parametrize("peaks", [(2,), (1, 8), (3, 7, 13), (1, 5, 10, 15)])
@pytest.mark.parametrize("highest, loose", [(.98e-9, True), (1.02e-9, False)])
def test_a_joint_is_open_only_where_both_rims_stay_on_it(peaks, highest, loose):
    """One rim is the line of the joint, the other rises to ``highest`` at one of its peaks, and less at the others."""
    from anygeometry.arrangement_geometry import BezierPath
    shape = np.zeros((17, 3))
    shape[:, 0] = np.linspace(0., .02, 17)
    for count, k in enumerate(peaks):
        shape[k, 1] = 1. + .4 * (count == len(peaks) // 2)
    shape[:, 1] *= highest / BezierPath(tuple(map(tuple, shape))).evaluate(np.linspace(0., 1., 20001))[:, 1].max()
    rims = [[LinePath((0., 0., 0.), (.02, 0., 0.))], [BezierPath(tuple(map(tuple, shape)))]]
    assert gap_in_a_joint([LinePath((-1., 0., 0.), (0., 0., 0.)), LinePath((.02, 0., 0.), (1., 0., 0.))], rims)[0] == loose


def test_the_bound_on_the_distance_of_two_pieces_holds():
    """Never less than the true distance, for every pair of kinds, and close to it for two curves that are alike."""
    from anygeometry.arrangement_geometry import BezierPath
    from anygeometry.batch_intersections import _farthest
    rng = np.random.default_rng(1)

    def some(kind, shift):
        """A curve about from the origin to (1, 0, 0), moved by ``shift`` in all of its numbers."""
        move = lambda *point: tuple(map(float, np.array(point) + shift * rng.normal(size=3)))
        if kind == "line":
            return LinePath(move(0., 0., 0.), move(1., 0., 0.))
        if kind == "arc":
            return EllipticArc(move(.5, -1., 0.), move(-.5, 1., 0.), move(1., .5, .2), 0., 1.)
        return BezierPath(tuple(move(k / (kind - 1), .3 * (k % 2), 0.) for k in range(kind)))

    def nearest_point(curve, point):
        low, high = 0., 1.
        for count in (401, *12 * (21,)):
            stations = np.linspace(low, high, count)
            away = np.linalg.norm(curve.evaluate(stations) - point, axis=1)
            best = int(away.argmin())
            low, high = stations[max(0, best - 1)], stations[min(count - 1, best + 1)]
        return float(stations[best]), float(away[best])

    kinds = ("line", "arc", 4, 5)
    for first in kinds:
        for second in kinds:
            for shift in (1e-9, 1e-3, .1, .3):
                for length in (.8, .1, .01):
                    for _ in range(8):
                        one, two = some(first, shift), some(second, shift)
                        a = rng.uniform(0., 1. - length)
                        points = one.evaluate(np.linspace(a, a + length, 9))
                        nearest = [nearest_point(two, point) for point in points]
                        bound = _farthest(one, a, a + length, two, nearest[0][0], nearest[-1][0])
                        assert bound >= max(away for _, away in nearest) * (1 - 1e-9), (first, second, shift, length)
    bowed = BezierPath(((0., 0., 0.), (.3, .4, 0.), (.7, .4, 0.), (1., 0., 0.)))          # the same ends, .3 apart between
    straight = BezierPath(tuple((k / 4, 0., 0.) for k in range(5)))
    round_ = EllipticArc((.5, 0., 0.), (-.5, 0., 0.), (0., .01, 0.), 0., math.pi)
    for one, two in itertools.permutations((bowed, straight, round_, LinePath((0., 0., 0.), (1., 0., 0.))), 2):
        away = max(nearest_point(two, point)[1] for point in one.evaluate(np.linspace(0., 1., 9)))
        assert _farthest(one, 0., 1., two, 0., 1.) >= away * (1 - 1e-9)
    for kind in ("arc", 4):    # two curves alike: the bound is about their distance, not their bend
        rng = np.random.default_rng(2)
        one = some(kind, 0.)
        two = some(kind, 1e-9)
        assert _farthest(one, .2, .8, two, .2, .8) < 2e-8
