"""One plate ending inside a NURBS shell: the geometry owner's answers to the mesher's station and cell queries.

The cut itself is right, but the queries that follow it refused: the finer retry of a failed check was switched off
under their work account, a plate outline of straight and section edges had no containment, the straight edges of a
leaning plate (``LineRange``) were unknown, and the joint's root was too wide for the cells at its end.
"""
import math
from fractions import Fraction as Q
from types import SimpleNamespace

import pytest

from anygeometry import Plane
from anygeometry._canonical_plate_joint import joints_for_cells
from anygeometry.arrangement_geometry import LinePath
from anygeometry.curves import LineRange
from anygeometry.errors import GeometryError
from anygeometry.member_arrangements import _support_roots
from anygeometry.nurbs import NurbsSurface
from anygeometry.plane_nurbs import CURRENT_WORK, charge_box, charge_split
from anygeometry.plane_source_reference import PlaneReference, contains_section_loop
from anygeometry.prepared_material_curvilinear import _SamplingWork, prepared_material_boundary_sampling_operation
from anygeometry.regular_source_reference import NurbsReference, parameter_transport_bound
from anygeometry.section_audit import Work
from anygeometry.support_curves import PlaneNurbsCurve
from test_plate_section_size import TURNED, applied, deck_plate, fixture, frame_plate, quadratic


class under:
    def __init__(self, work):
        self.work = work

    def __enter__(self):
        self.token = CURRENT_WORK.set(self.work)
        return self.work

    def __exit__(self, *exc):
        CURRENT_WORK.reset(self.token)


def use(boxes, result):
    for _ in range(boxes):
        charge_box()
        charge_split()
    return result


# ---------------------------------------------------------------- the finer retry under the station query's account


def test_the_finer_retry_runs_under_the_station_query_and_charges_every_account():
    from anygeometry.branch_predicates import attempt
    outer, middle, inner = Work(20, 32), Work(12, 32), Work(10, 32)
    for work in (middle, inner):
        work.max_newton_iterations = 8
    station = _SamplingWork(inner, _SamplingWork(middle, outer))
    counts = lambda: [(w.boxes, w.subdivisions, w.denied) for w in (outer, middle, inner)]
    with under(station):
        assert attempt(lambda: use(3, 'found')) == 'found'
        assert counts() == [(3, 3, 0)]*3
        assert attempt(lambda: use(4, False)) is None                           # a failure is not charged
        assert counts() == [(3, 3, 0)]*3
        assert attempt(lambda: (attempt(lambda: use(2, None)), use(1, None))[1]) is None
        assert [w.extra_boxes for w in (outer, middle, inner)] == [7]*3
        assert attempt(lambda: use(0, 'free'), charged=lambda result: result != 'free') == 'free'
        assert attempt(lambda: use(4, 'found')) is None                         # 3 are left of the extra budget
        assert counts() == [(3, 3, 0)]*3 and inner.extra_boxes == 10
        assert attempt(lambda: pytest.fail('more than one extra budget')) is None
        assert use(7, 'left') == 'left'                                         # the budget itself is untouched
        with pytest.raises(GeometryError, match='budget'):
            charge_box()


def test_the_retry_gets_what_the_smallest_account_has_left():
    from anygeometry.branch_predicates import attempt
    outer, inner = Work(5, 32), Work(100, 32)
    inner.max_newton_iterations = 8
    with under(_SamplingWork(inner, outer)):
        use(2, None)
        assert attempt(lambda: use(4, 'found')) is None
        assert (outer.boxes, inner.boxes) == (2, 2)
        assert attempt(lambda: use(2, 'found')) == 'found'                      # one extra budget of 5, 3 are spent
        assert (outer.boxes, inner.boxes) == (4, 4)


def test_a_station_query_inside_a_plain_attempt_gets_no_retry_of_its_own():
    from anygeometry.branch_predicates import attempt
    owner = Work(10, 32)
    owner.is_attempt = True
    local = Work(10, 32)
    local.max_newton_iterations = 8
    with under(_SamplingWork(local, owner)):
        assert attempt(lambda: pytest.fail('nobody would pay')) is None


def test_an_error_that_leaves_two_retries_is_counted_with_all_its_work():
    from anygeometry.branch_predicates import attempt

    def broken():
        use(4, None)
        raise KeyError('not a refusal')
    local = Work(10, 32)
    local.max_newton_iterations = 8
    with under(_SamplingWork(local)):
        for spent in (4, 8):
            with pytest.raises(KeyError):
                attempt(lambda: attempt(broken))
            assert local.extra_boxes == spent and local.boxes == 0
        assert attempt(lambda: attempt(broken)) is None                         # 2 are left: out of budget before the error
        assert local.extra_boxes == 10 and local.boxes == 0
        assert attempt(lambda: pytest.fail('more than one extra budget')) is None
    for levels in (1, 2):                                                       # the question whether to charge can fail too
        local = Work(10, 32)
        local.max_newton_iterations = 8

        def unsure(_result):
            raise KeyboardInterrupt
        with under(_SamplingWork(local)), pytest.raises(KeyboardInterrupt):
            action = lambda: attempt(lambda: use(4, True), charged=unsure)
            action() if levels == 1 else attempt(action)
        assert local.extra_boxes == 4 and local.boxes == 0
    for levels in (1, 2):                                                       # the question costs too, from the same budget
        local = Work(5, 32)
        local.max_newton_iterations = 8
        with under(_SamplingWork(local)):
            action = lambda: attempt(lambda: use(4, True), charged=lambda _result: use(2, True))
            assert (action() if levels == 1 else attempt(action)) is None
        assert local.boxes == 0 and local.extra_boxes == 5
    plain = Work(10, 32)
    with under(plain), pytest.raises(KeyError):                                 # outside a station query as before
        attempt(lambda: attempt(broken))
    assert plain.boxes == getattr(plain, 'extra_boxes', 0) == 0


def test_an_error_inside_the_retry_restores_the_account():
    from anygeometry.branch_predicates import attempt
    with prepared_material_boundary_sampling_operation():
        station = CURRENT_WORK.get()

        def broken():
            charge_box()
            raise KeyError('not a refusal')
        with pytest.raises(KeyError):
            attempt(broken)
        assert CURRENT_WORK.get() is station and station.boxes == 0
        assert station.local.extra_boxes == 1                                   # but it has had its extra work

        def broken_after_a_failed_one():
            assert attempt(lambda: use(3, None)) is None
            broken()
        with pytest.raises(KeyError):
            attempt(broken_after_a_failed_one)
        assert station.local.extra_boxes == 5 and station.boxes == 0


# ---------------------------------------------------------------- a plate outline of straight and section edges


LEVEL = Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.))    # cuts z = x**2 + y**2 in the circle of radius sqrt(1/2)


def half_disc(low, high, line):
    """The circle's arc ``low .. high`` closed by its chord, as frozen paths in one direction."""
    row, square = (-1., 0., 1.), (1., -1., 1.)
    bowl = NurbsSurface(2, 2, (0.,)*3+(1.,)*3, (0.,)*3+(1.,)*3, tuple(tuple(
        (row[i], row[j], square[i]+square[j]) for j in range(3)) for i in range(3)))
    arc = PlaneNurbsCurve.from_plane(LEVEL, bowl).subcurve(low, high)
    first, last = (tuple(float(x) for x in arc.evaluate(t)) for t in (0., 1.))
    return (SimpleNamespace(curve=arc), SimpleNamespace(curve=line(last, first))), first, last


@pytest.mark.parametrize('line', (LinePath, LineRange))
@pytest.mark.parametrize('low, high', ((.1, .55), (.2, .9), (.4, .6)))
def test_containment_in_an_outline_of_a_section_and_a_straight_edge(low, high, line):
    loop, first, last = half_disc(low, high, line)
    a, b = first[:2], last[:2]
    side = lambda x, y: (b[0]-a[0])*(y-a[1])-(b[1]-a[1])*(x-a[0])
    middle = loop[0].curve.evaluate(.5)
    inward = 1. if side(*middle[:2]) > 0 else -1.
    seen = set()
    for i in range(-8, 9, 3):
        for j in range(-8, 9, 2):
            x, y = i/10+.013, j/10-.007
            inside = x*x+y*y < .5 and inward*side(x, y) > 0
            if abs(x*x+y*y-.5) < 1e-3 or abs(side(x, y)) < 1e-3:
                continue
            seen.add(inside)
            for paths in (loop, loop[::-1]):
                assert contains_section_loop(LEVEL, paths, (Q(x), Q(y)), 1e-9) is inside
    assert seen == {True, False}


@pytest.mark.parametrize('line', (LinePath, LineRange))
def test_contact_with_the_straight_edge_is_decided_by_the_exact_distance(line):
    loop, first, last = half_disc(.1, .55, line)
    a, b = (tuple(map(Q, p[:2])) for p in (first, last))
    along = tuple(y-x for x, y in zip(a, b))
    length = float(along[0]**2+along[1]**2)**.5
    normal = -along[1]/Q(length), along[0]/Q(length)
    inside = {}
    for offset in (Q(9, 10**10), -Q(9, 10**10), Q(11, 10**10), -Q(11, 10**10)):
        point = tuple(x+d/3+offset*n for x, d, n in zip(a, along, normal))
        answers = [contains_section_loop(LEVEL, loop, point, 1e-9, boundary=boundary) for boundary in (True, False)]
        if abs(offset) < Q(1, 10**9):
            assert answers == [True, False]
        else:
            assert answers[0] is answers[1]
            inside[offset > 0] = answers[0]
    assert set(inside.values()) == {True, False}


@pytest.mark.parametrize('line', (LinePath, LineRange))
def test_contact_with_the_piece_that_closes_a_gap_between_two_ends(line):
    """The outline is closed by straight pieces between ends that do not meet; they are boundary as the edges are."""
    loop, first, last = half_disc(.1, .55, line)
    gap, away = 2**-20, Q(9, 10)*Q(1, 2**20)
    start = (last[0]+gap, last[1], last[2])
    loop = loop[0], SimpleNamespace(curve=line(start, (first[0]+gap, first[1], first[2])))
    a, b = (tuple(map(Q, p[:2])) for p in (last, start))
    answers = set()
    for i in range(-37, 44, 2):                 # up to 0.97 of the tolerance from the piece, some further from its ends
        point = (a[0]+b[0])/2, (a[1]+b[1])/2+away*Q(i, 40)
        far = min(sum((x-y)**2 for x, y in zip(point, end)) for end in (a, b)) > Q(gap)**2
        got = tuple(contains_section_loop(LEVEL, loop, point, gap, boundary=flag) for flag in (True, False))
        assert got == (True, False)
        answers.add(far)
    assert answers == {True, False}


def test_the_order_of_the_edges_does_not_decide_a_contact_with_a_straight_edge():
    loop, first, last = half_disc(.1, .55, LinePath)
    a, b = (tuple(map(Q, p[:2])) for p in (first, last))
    for near, other in ((a, b), (b, a)):
        point = tuple(x+Q(1, 2**31)*(y-x) for x, y in zip(near, other))
        for paths in (loop, loop[::-1]):
            assert [contains_section_loop(LEVEL, paths, point, 1e-9, boundary=flag) for flag in (True, False)] == [True, False]


def test_a_straight_edge_is_decided_before_the_section_edges_cost_anything(monkeypatch):
    from anygeometry import support_curves
    loop, first, last = half_disc(.1, .55, LineRange)
    middle = tuple((Q(a)+Q(b))/2 for a, b in zip(first[:2], last[:2]))
    for paths in (loop, loop[::-1]):
        monkeypatch.setattr(support_curves, '_SECTIONS', type(support_curves._SECTIONS)())        # the arcs are not built yet
        work = Work(1, 32)
        with under(work):
            assert contains_section_loop(LEVEL, paths, middle, 1e-9) is True
        assert work.boxes == 1


def test_an_outline_of_section_edges_alone_keeps_its_answer_at_a_gap():
    loop, _first, _last = half_disc(0., 1., LinePath)
    circle = loop[0].curve
    paths = tuple(SimpleNamespace(curve=circle.subcurve(*piece)) for piece in ((0., .25-2.**-29), (.25, 1.)))
    point = Q(0.500000011254298), Q(-0.5000000038037173)
    assert contains_section_loop(LEVEL, paths, point, 1.1091275841283038e-8) is False


def test_other_edge_families_are_still_refused_in_such_an_outline():
    loop, _first, _last = half_disc(.1, .55, LinePath)
    with pytest.raises(GeometryError, match='not qualified'):
        contains_section_loop(LEVEL, (loop[0], SimpleNamespace(curve=SimpleNamespace())), (Q(0), Q(0)), 1e-9)


# ---------------------------------------------------------------- the straight edges of a leaning plate


def test_a_retained_line_meets_a_plane_where_the_line_between_its_ends_does():
    plane = Plane((0., 0., .25), (1., 0., 0.), (0., 1., 0.))
    for a, b, domain, expected in (((0., 0., 0.), (1., 2., 1.), (Q(0), Q(1)), (.25,)),
                                   ((0., 0., 0.), (1., 2., 1.), (Q(1, 8), Q(5, 8)), (.25,)),
                                   ((0., 0., 0.), (1., 2., 1.), (Q(5, 8), Q(1, 8)), (.75,)),
                                   ((0., 0., 0.), (1., 2., 1.), (Q(1, 2), Q(1)), ()),
                                   ((0., 0., .25), (1., 2., .25), (Q(1, 8), Q(5, 8)), None)):
        curve = LineRange(a, b, domain)
        ends = [tuple(float(x) for x in curve.exact_point(t)) for t in (0, 1)]
        roots = _support_roots(curve, plane, 1e-9, lambda: None)
        assert roots == _support_roots(LinePath(*ends), plane, 1e-9, lambda: None)
        assert roots is None and expected is None or roots == pytest.approx(expected)


def test_a_retained_line_far_from_the_origin_is_not_rounded_onto_the_plane():
    far, step = 2.**30, Q(1, 2**26)             # the ends are 3e-8 from the plane, a rounding there is 2.4e-7
    plane = Plane((0., 0., far), (1., 0., 0.), (0., 1., 0.))
    line = lambda *domain: LineRange((0., 0., far-1), (2., 0., far+1), domain)
    half = Q(1, 2)
    assert _support_roots(line(half-step, half+step), plane, 1e-9, lambda: None) == (.5,)
    assert _support_roots(line(half+step, half+2*step), plane, 1e-9, lambda: None) == ()
    assert _support_roots(line(half-step/64, half+step/64), plane, 1e-9, lambda: None) is None


def test_the_normal_of_the_plane_is_not_rounded_either():
    plane = Plane((0., 0., 0.), (2., -1., 0.), (5., 0., -1.))                   # x + 2y + 5z = 0
    line = LineRange((5e9, 2e-7, -1e9), (5e9, 4e-7, -1e9))                      # 7.3e-8 to 1.5e-7 above it
    assert _support_roots(line, plane, 1e-9, lambda: None) == ()
    assert _support_roots(line, plane, 1e-7, lambda: None) == (0.,)
    assert _support_roots(line.subcurve(1, 0), plane, 1e-7, lambda: None) == (1.,)
    assert _support_roots(line, plane, 2e-7, lambda: None) is None


def test_a_meeting_point_that_rounds_away_from_the_plane_is_refused():
    level = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    ends = LineRange((0., 0., -1e16), (0., 0., .1))                             # the root 1-1e-17 rounds to the end
    assert _support_roots(ends, level, .2, lambda: None) == (1.,)
    skew = Plane((0., 0., 0.), (3., -1., 0.), (0., 7., -3.))                    # 3x + 9y + 21z = 0
    third = LineRange((1e9, 0., -1e9/7-1.), (1e9, 0., -1e9/7+1.))               # the place on it is no float
    for line, plane in ((ends, level), (third, skew), (third.subcurve(1, 0), skew)):
        with pytest.raises(GeometryError, match='cannot be stored within the tolerance'):
            _support_roots(line, plane, 1e-9, lambda: None)
    assert len(_support_roots(third, skew, 1e-6, lambda: None)) == 1
    along = LineRange((-2.**54, 0., -1.), (2.**55, 0., 2.))                     # crosses at 0, the stored place is at x = -1
    with pytest.raises(GeometryError, match='cannot be stored within the tolerance'):
        _support_roots(along, level, 1e-9, lambda: None)
    assert _support_roots(ends.subcurve(1, 0), level, 1e-9, lambda: None) == (pytest.approx(1e-17),)


def on_a_plate(corners, line):
    from anygeometry import GeometryModel
    from anygeometry.arrangement_geometry import freeze_edge
    from anygeometry.batch_intersections import MaterialDomain
    from anygeometry.member_arrangements import _face_hits
    from anygeometry.material_arrangement import ArrangementPath
    model = GeometryModel()
    face = model.faces[model.add_plate(model.add_points(corners))]
    side = lambda use: freeze_edge(model, use.edge) if use.forward else freeze_edge(model, use.edge).subcurve(1., 0.)
    hits = _face_hits(line, MaterialDomain(face.id, face.surface, (tuple(ArrangementPath(side(use)) for use in face.loop),)),
                      1e-9, lambda: None)
    return hits if hits is None else list(hits)


def test_a_retained_line_meets_a_face_where_the_line_between_its_ends_does():
    plate = (0., 0., 0.), (4., 0., 0.), (4., 3., 0.), (0., 3., 0.)
    for x, count in ((1., 1), (4., 1), (4.+5e-10, 1), (4.+2e-9, 0), (5., 0)):
        line = LineRange((x, 1., -1.), (x, 2., 1.), (Q(1, 3), Q(5, 7)))
        ends = LinePath(*(tuple(float(v) for v in line.exact_point(t)) for t in (0, 1)))
        found = on_a_plate(plate, line)
        assert len(found) == count and found == pytest.approx(on_a_plate(plate, ends))


def test_the_exact_place_decides_whether_it_is_on_the_face():
    m, u = 2.**22, 2.**-30
    square = (m-20, -20., 0.), (m, -20., 0.), (m, 20., 0.), (m-20, 20., 0.)
    for start, end, count in ((0., 2., 0), (0., 1., 1), (8., 10., 0), (-8., -6., 1)):     # 1.25 u is outside, stored at 1 u
        assert len(on_a_plate(square, LineRange((m+start*u, 0., -5.), (m+end*u, 0., 3.)))) == count
    t = 1e-180
    level = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
    from anygeometry.member_arrangements import _line_range_places
    (_root, stored, place), = _line_range_places(LineRange((.5, t, -1.), (.5, math.nextafter(t, 1.), 3.)), level, t)
    assert stored[1] == t < place[1]                                            # nothing vanishes in the exact place


def test_the_exact_place_decides_on_a_face_with_a_section_edge_too():
    from anygeometry.batch_intersections import MaterialDomain
    from anygeometry.member_arrangements import _face_hits
    loop, _first, _last = half_disc(0., .5, LinePath)
    domain = MaterialDomain(1, Plane((0., 2.**22, .5), (1., 0., 0.), (0., 1., 0.)), (loop,))
    across = lambda a, b: list(_face_hits(LineRange((0., a, 0.), (0., b, 1.5)), domain, 1e-9, lambda: None))
    side = 1. if across(-.2, -.2) == [] else -1.                                # on which side of the chord the disc lies
    assert across(side*-1.45e-9, side*-1.47e-9) == across(side*-2e-9, side*-2e-9) == []
    assert len(across(side*-.9e-9, side*-.9e-9)) == len(across(side*.2, side*.2)) == 1


def test_a_mixed_outline_is_not_decided_for_a_rounded_point():
    from anygeometry.batch_intersections import MaterialDomain
    from anygeometry.member_arrangements import _face_hits
    loop, _first, _last = half_disc(0., .5, LinePath)
    for point in ((0., .2), (Q(0), .2), (0., Q(1, 5))):
        with pytest.raises(GeometryError, match='mixed planar implicit containment is not qualified'):
            contains_section_loop(LEVEL, loop, point, 1e-9)
    domain = MaterialDomain(1, Plane((0., 2.**22, .5), (1., 0., 0.), (0., 1., 0.)), (loop,))
    for y in (1.45e-9, -1.45e-9, .2, -.2):                                      # its chart point is rounded to 1.40e-9
        with pytest.raises(GeometryError, match='mixed planar implicit containment is not qualified'):
            list(_face_hits(LinePath((0., y, 0.), (0., y, 1.)), domain, 1e-9, lambda: None))


def test_an_end_is_a_contact_by_its_distance_from_the_plane_and_not_by_the_parameter():
    plane = Plane((0., 0., 0.), (1., 0., 1.), (0., 1., 0.))                     # z = x
    for height, expected in ((5e-7, ()), (1.4e-9, (0.,)), (-5e-7, (pytest.approx(5e-10),)), (0., (0.,))):
        assert _support_roots(LineRange((0., 0., height), (0., 0., 1000.)), plane, 1e-9, lambda: None) == expected


# ---------------------------------------------------------------- the joint's root at the end of a cell


def section_sides(model):
    """Every section edge of every face as a cell side between its true end nodes, under the station query's limits."""
    for face_id in sorted(model.faces):
        face = model.faces[face_id]
        reference = (NurbsReference if type(face.surface) is NurbsSurface else PlaneReference)(model, face)
        for item in (model.edges[use.edge] for loop in (face.loop, *face.holes) for use in loop):
            if isinstance(item.curve, PlaneNurbsCurve):
                ends = reference.node(item.id, Q(0), item.start), reference.node(item.id, Q(1), item.end)
                yield face_id, item.id, ends, reference.side(item.id, (Q(0), Q(1)), *ends)


@pytest.mark.parametrize('points', (frame_plate(6.5), deck_plate(2.75), TURNED), ids=('frame', 'deck', 'turned'))
def test_the_joint_is_isolated_closely_enough_for_the_cells_at_its_end(points):
    model = applied(fixture(quadratic(.25), points, .25)[0])
    limit = Q(float(model.tolerance.effective_length(1.)))
    nodes = {}
    with under(Work()), joints_for_cells():
        sides = list(section_sides(model))
    assert len(sides) >= 6
    for face, edge, ends, side in sides:
        assert parameter_transport_bound(side) <= limit, (face, edge)
        for node, vertex in zip(ends, (model.edges[edge].start, model.edges[edge].end)):
            if node.path_interval is not None:
                nodes.setdefault(vertex, set()).add(node.path_interval)
    assert len(nodes) == 2 and all(len(found) == 1 for found in nodes.values())     # one root for all four faces


def test_a_joint_that_is_close_enough_is_not_touched():
    from anygeometry._canonical_plate_joint import plate_joint, source_joint
    model = applied(fixture(quadratic(.25), deck_plate(2.75), .25)[0])
    joints = 0
    with under(Work()), joints_for_cells():
        for edge in model.edges.values():
            if isinstance(edge.curve, PlaneNurbsCurve):
                for vertex in (edge.start, edge.end):
                    joint = plate_joint(model, vertex, edge.id)
                    assert source_joint(model, vertex, edge.id) == joint
                    joints += joint is not None
    assert joints


def test_every_other_question_gets_the_joint_as_it_is():
    from anygeometry._canonical_plate_joint import plate_joint, source_joint
    model = applied(fixture(quadratic(.25), frame_plate(6.5), .25)[0])
    closer = 0
    with under(Work()):
        for edge in model.edges.values():
            for vertex in (edge.start, edge.end) if isinstance(edge.curve, PlaneNurbsCurve) else ():
                joint = source_joint(model, vertex, edge.id)
                assert joint == plate_joint(model, vertex, edge.id)
                with joints_for_cells():
                    closer += source_joint(model, vertex, edge.id) != joint
    assert closer


def test_a_callback_of_the_cell_check_gets_the_joint_as_it_is():
    from anygeometry._canonical_plate_joint import source_joint
    from anygeometry.prepared_material_curvilinear import validate_prepared_material_curvilinear_cells
    from test_prepared_material_curvilinear import square_cells
    model = applied(fixture(quadratic(.25), frame_plate(6.5), .25)[0])
    ends = [(vertex, edge.id) for edge in model.edges.values() if isinstance(edge.curve, PlaneNurbsCurve)
            for vertex in (edge.start, edge.end)]
    ask = lambda: [source_joint(model, *end) for end in ends]
    with under(Work()):
        usual, during = ask(), []
        with joints_for_cells():
            assert ask() != usual
        square, regions, chords, cells = square_cells()

        def callback(*_args):
            if not during:
                during.append(ask())
        validate_prepared_material_curvilinear_cells(square, regions, chords, cells, surface_error=.01,
            cancellation_check=lambda message: callback() if message == 'curvilinear source-cell qualification' else None)
    assert during == [usual]


def test_a_finer_joint_keeps_the_identity_and_lies_inside_the_first_one():
    from anygeometry._canonical_plate_joint import plate_joint, source_joint
    model = applied(fixture(quadratic(.25), frame_plate(6.5), .25)[0])
    changed = 0
    with under(Work()), joints_for_cells():
        for edge in model.edges.values():
            if isinstance(edge.curve, PlaneNurbsCurve):
                for vertex in (edge.start, edge.end):
                    wide = plate_joint(model, vertex, edge.id)
                    if wide is None:
                        continue
                    close = source_joint(model, vertex, edge.id)
                    changed += close != wide
                    assert close.identity == wide.identity and close.proxies == wide.proxies
                    assert wide.isolator[0] <= close.isolator[0] < close.isolator[1] <= wide.isolator[1]
                    assert all(a <= c <= d <= b for a, b, c, d in zip(wide.lower, wide.upper, close.lower, close.upper))
    assert changed


# ---------------------------------------------------------------- the validity cache on a leaning plate


def test_the_straight_edges_of_a_leaning_plate_do_not_switch_the_validity_cache_off(monkeypatch):
    from anygeometry import prepared_material_curvilinear as owner, serialization
    model = applied(fixture(quadratic(.25), TURNED, .25)[0])
    lines = [edge.curve for edge in model.edges.values() if type(edge.curve) is LineRange]
    assert lines
    real, calls = serialization._qualify_document, []
    monkeypatch.setattr(serialization, '_qualify_document', lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    checksum = owner._checksum(model)
    warm = len(calls)
    assert owner._checksum(model) == checksum and len(calls) == warm
    line, domain = lines[0], lines[0].domain
    try:
        object.__setattr__(line, 'domain', (domain[0], (domain[0]+domain[1])/2))   # another piece of the line
        with pytest.raises(GeometryError):
            owner._checksum(model)
        assert len(calls) > warm
        object.__setattr__(line, 'domain', (float(domain[0]), domain[1]))          # not an exact definition
        with pytest.raises(GeometryError):
            owner._checksum(model)
    finally:
        object.__setattr__(line, 'domain', domain)
    assert owner._checksum(model) == checksum


def test_everything_a_retained_line_holds_is_in_the_key_of_the_validity_cache():
    """The cache skips the full validation while its key (document checksum, native snapshot) stays the same."""
    from dataclasses import fields, replace
    from anygeometry.native_support_snapshots import capture_native_supports
    from anygeometry.serialization import _qualified_model_state
    assert [f.name for f in fields(LineRange)] == ['a', 'b', 'domain'] and LineRange.__slots__ == ('a', 'b', 'domain')
    model = applied(fixture(quadratic(.25), TURNED, .25)[0])
    key = lambda: (_qualified_model_state(model)['checksum']['value'], capture_native_supports(model))
    old = next(edge for edge in model.edges.values() if type(edge.curve) is LineRange)
    line, before = old.curve, key()
    nudge = lambda point, k: tuple(x if i != k else x+2.**-40 for i, x in enumerate(point))
    changed = [replace(line, **{name: nudge(getattr(line, name), k)}) for name in ('a', 'b') for k in range(3)]
    start, end = line.domain
    inward = Q(1, 2**200) if start < end else -Q(1, 2**200)                      # far below what a float can hold
    changed += [replace(line, domain=(start+inward, end)), replace(line, domain=(start, end-inward))]
    for curve in changed:
        model._edges[old.id] = replace(old, curve=curve)
        try:
            assert key()[0] != before[0], curve
        except GeometryError:                                                   # refused by the key's own checks
            pass
    model._edges[old.id] = old
    assert key() == before


def test_the_boundary_of_a_leaning_plate_has_certified_chords():
    from anygeometry import query_material_surface_regions, query_prepared_material_boundary_chords
    model, _shell, plate = fixture(quadratic(.25), TURNED, .25)
    applied(model)
    face = next(f for f in sorted(model.faces) if type(model.faces[f].surface) is Plane)
    regions = query_material_surface_regions(model, (model.handle('face', face),))
    uses = [use for loop in (model.faces[face].loop, *model.faces[face].holes) for use in loop]
    lines = [use.edge for use in uses if type(model.edges[use.edge].curve) is LineRange]
    intervals = tuple((model.handle('edge', edge), i/8, (i+1)/8) for edge in lines for i in range(8))
    chords = query_prepared_material_boundary_chords(model, regions, intervals, chord_error=.01)
    assert len(chords.intervals) == len(intervals) and all(c.world_error <= .01 for c in chords.intervals)


# ---------------------------------------------------------------- one proof per joint in a station operation


@pytest.fixture
def proofs(monkeypatch):
    from anygeometry import _canonical_plate_joint as joints
    real, calls = joints.plate_joint, []
    monkeypatch.setattr(joints, 'plate_joint', lambda model, vertex, edge, check=None: (
        calls.append((vertex, edge)), real(model, vertex, edge, check))[1])
    return calls


def deck():
    model = applied(fixture(quadratic(.25), deck_plate(2.75), .25)[0])
    joint = next(edge for edge in model.edges.values() if isinstance(edge.curve, PlaneNurbsCurve)
                 and len(model.faces_using_edge(edge.id)) == 4)
    return model, joint.start, joint.id


def test_a_station_operation_proves_a_joint_once_and_charges_it_once(proofs):
    from anygeometry._canonical_plate_joint import source_joint
    model, vertex, edge = deck()
    with prepared_material_boundary_sampling_operation():
        work = CURRENT_WORK.get()
        first = source_joint(model, vertex, edge)
        charged = work.boxes
        assert source_joint(model, vertex, edge) is first and work.boxes == charged > 0 and len(proofs) == 1
    del proofs[:]
    with under(Work()):
        assert source_joint(model, vertex, edge) == source_joint(model, vertex, edge)       # nothing outside one
    assert len(proofs) == 2
    with prepared_material_boundary_sampling_operation():
        assert source_joint(model, vertex, edge) == first                                   # nothing from the last one
    assert len(proofs) == 3


def test_the_memory_takes_no_joint_from_a_caller():
    from inspect import signature
    from anygeometry.plate_joint_memory import proven_joint
    assert list(signature(proven_joint).parameters) == ['model', 'vertex', 'edge_id', 'check']


def test_an_operation_inside_another_has_a_memory_of_its_own(proofs):
    from anygeometry._canonical_plate_joint import source_joint
    model, vertex, edge = deck()
    with prepared_material_boundary_sampling_operation():
        with prepared_material_boundary_sampling_operation():
            source_joint(model, vertex, edge)
        assert len(proofs) == 1
        first = source_joint(model, vertex, edge)
        assert len(proofs) == 2                                                 # nothing from the inner one
        with prepared_material_boundary_sampling_operation():
            source_joint(model, vertex, edge)
        assert len(proofs) == 3 and source_joint(model, vertex, edge) is first and len(proofs) == 3


def test_everything_the_proof_reads_is_in_the_key(proofs):
    from dataclasses import replace
    from anygeometry._canonical_plate_joint import source_joint
    from anygeometry.plate_joint_memory import proving_joints_once

    def asked(model, vertex, edge):
        before = len(proofs)
        try:
            source_joint(model, vertex, edge)
        except GeometryError:
            pass
        return len(proofs)-before
    model, vertex, edge = deck()
    with proving_joints_once():
        with under(Work()):
            assert [asked(model, vertex, edge) for _ in range(2)] == [1, 0]
        with under(Work(max_depth=31)):
            assert [asked(model, vertex, edge) for _ in range(2)] == [1, 0]
        assert [asked(model, vertex, edge) for _ in range(2)] == [1, 0]                      # without limits
        faces = sorted(model.faces_using_edge(edge))
        near = sorted({use.edge for face in faces for use in model.faces[face].loop})
        ends = sorted({end for name in near for end in (model.edges[name].start, model.edges[name].end)})
        for name in ends:
            old = model.vertices[name]
            x, y, z = old.position
            model._vertices[name] = replace(old, position=(x, y+2**-40, z))
            assert asked(model, vertex, edge) == 1, name
            model._vertices[name] = old
        for name in near:
            old = model.edges[name]
            model._edges[name] = replace(old, start=old.end, end=old.start)
            assert asked(model, vertex, edge) == 1, name
            model._edges[name] = old
        for name in faces:
            old = model.faces[name]
            model._faces[name] = replace(old, loop=old.loop[1:]+old.loop[:1])
            assert asked(model, vertex, edge) == 1, name
            model._faces[name] = old
        old = model.tolerance
        model._tolerance = replace(old, length=old.length/2)
        assert asked(model, vertex, edge) == 1
        model._tolerance = old
        assert asked(model, vertex, edge) == 0


def test_a_refusal_is_not_remembered(proofs):
    from anygeometry._canonical_plate_joint import source_joint
    from anygeometry.plane_nurbs import PlaneNurbsNotCertified
    from anygeometry.plate_joint_memory import proving_joints_once
    model, vertex, edge = deck()
    with proving_joints_once():
        for _ in range(2):
            with under(Work(20)), pytest.raises((GeometryError, PlaneNurbsNotCertified)):
                source_joint(model, vertex, edge)
        with under(Work()):
            assert source_joint(model, vertex, edge) is not None
        assert len(proofs) == 3


def test_a_joint_that_could_not_be_isolated_closely_for_lack_of_budget_is_not_remembered():
    from anygeometry._canonical_plate_joint import plate_joint, source_joint
    from anygeometry.plate_joint_memory import proving_joints_once
    model = applied(fixture(quadratic(.25), frame_plate(6.5), .25)[0])
    for edge in (e for e in model.edges.values() if isinstance(e.curve, PlaneNurbsCurve)):
        for vertex in (edge.start, edge.end):
            with under(Work()) as work:
                wide, enough = plate_joint(model, vertex, edge.id), work.boxes
            with under(Work()), joints_for_cells():
                close = source_joint(model, vertex, edge.id)
            if wide is not None and close.isolator != wide.isolator:
                with proving_joints_once(), joints_for_cells():
                    with under(Work(enough)):
                        assert source_joint(model, vertex, edge.id).isolator == wide.isolator
                    with under(Work()), joints_for_cells():
                        assert source_joint(model, vertex, edge.id).isolator == close.isolator
                return
    pytest.fail('no joint of this model needs the closer isolation')


def test_two_equal_models_do_not_share_a_joint(proofs):
    from anygeometry._canonical_plate_joint import source_joint
    from anygeometry.plate_joint_memory import proving_joints_once
    (first, vertex, edge), (second, *_same) = deck(), deck()
    with under(Work()), proving_joints_once():
        joints = [source_joint(model, vertex, edge) for model in (first, second, first, second)]
        assert joints[0] is joints[2] and joints[1] is joints[3] and len(proofs) == 2
        for model, joint in zip((first, second), joints):
            assert joint.full_curve.surface is model.edges[edge].curve.surface
