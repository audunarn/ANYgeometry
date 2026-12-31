"""One plate ending inside a NURBS shell: the geometry owner's answers to the mesher's station and cell queries.

The cut itself is right, but the queries that follow it refused: the finer retry of a failed check was switched off
under their work account, a plate outline of straight and section edges had no containment, the straight edges of a
leaning plate (``LineRange``) were unknown, and the joint's root was too wide for the cells at its end.
"""
from fractions import Fraction as Q
from types import SimpleNamespace

import pytest

from anygeometry import Plane
from anygeometry._canonical_plate_joint import joints_for_cells
from anygeometry.arrangement_geometry import LinePath
from anygeometry.curves import LineRange
from anygeometry.errors import GeometryError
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


def test_whether_an_outline_edge_lies_in_the_plane_is_decided_by_its_exact_ends():
    from anygeometry.trimmed_charts import _on_plane
    far, step = 2.**30, Q(1, 2**26)             # the ends are 3e-8 from the plane, a rounding there is 2.4e-7
    level = Plane((0., 0., far), (1., 0., 0.), (0., 1., 0.))
    line = lambda *domain: LineRange((0., 0., far-1), (2., 0., far+1), domain)
    half = Q(1, 2)
    for a, b, expected in ((-step, step, False), (step, 2*step, False), (-step/64, step/64, True), (0, step, False), (step, 0, False)):
        assert _on_plane(line(half+a, half+b), level, 1e-9) is expected
    skew = Plane((0., 0., 0.), (2., -1., 0.), (5., 0., -1.))                    # x + 2y + 5z = 0
    line = LineRange((5e9, 2e-7, -1e9), (5e9, 4e-7, -1e9))                      # 7.3e-8 to 1.5e-7 above it
    assert [_on_plane(line, skew, limit) for limit in (1e-9, 1e-7, 2e-7)] == [False, False, True]


def test_a_beam_or_axis_along_a_retained_line_keeps_the_refusal_of_main():
    from anygeometry.member_arrangements import _face_hits, _support_roots
    from anygeometry.batch_intersections import MaterialDomain
    loop, _first, _last = half_disc(.1, .55, LinePath)
    for line in (LineRange((0., 0., -1.), (0., 0., 2.)), LineRange((0., 0., .5), (1., 0., .5))):
        with pytest.raises(GeometryError, match='arrangement plane predicate is unsupported'):
            list(_face_hits(line, MaterialDomain(1, LEVEL, (loop,)), 1e-9, lambda: None))
        with pytest.raises(GeometryError, match='arrangement plane predicate is unsupported'):
            _support_roots(line, LEVEL, 1e-9, lambda: None, certify_roots=False)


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


# ---------------------------------------------------------------- the joint's root at the end of a cell


def for_cells(model, face=None):
    """As in the check of one face's cells, here with the length limit of a face of size 1; without a face, all edges."""
    edges = model.edges if face is None else [use.edge for loop in (face.loop, *face.holes) for use in loop]
    return joints_for_cells(model.tolerance.effective_length(1.), edges)


def section_sides(model):
    """Every section edge of every face as a cell side between its true end nodes, under the station query's limits."""
    for face_id in sorted(model.faces):
        face = model.faces[face_id]
        with for_cells(model, face):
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
    with under(Work()):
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
    with under(Work()), for_cells(model):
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
                with for_cells(model):
                    closer += source_joint(model, vertex, edge.id) != joint
    assert closer


def cells_of_the_shell(relative):
    """The first shell face of the cut as one ring of triangles about its middle, four on every edge."""
    from dataclasses import replace
    from anygeometry.material_regions import query_material_surface_regions
    from anygeometry.prepared_material_curvilinear import CurvilinearMaterialCell, query_prepared_material_boundary_chords
    model = fixture(quadratic(.25), frame_plate(6.5), .25)[0]
    model._tolerance = replace(model.tolerance, relative_length=relative)
    face = next(f for f in sorted(applied(model).faces) if type(model.faces[f].surface) is NurbsSurface)
    regions, handle = query_material_surface_regions(model, [face]), model.handle('face', face)
    uses = model.faces[face].loop
    chords = query_prepared_material_boundary_chords(model, regions, tuple(
        (model.handle('edge', use.edge), i/4, (i+1)/4) for use in uses for i in range(4)), chord_error=.15)
    sides = []
    for use in uses:
        rows = sorted((c.parameter_range, k) for k, c in enumerate(chords.intervals) if c.edge.id == use.edge)
        for _range, k in rows if use.forward else rows[::-1]:
            chord, way = chords.intervals[k], 1 if use.forward else -1
            uv = next(o.uv for o in chord.occurrences if o.face == handle)
            sides.append((uv[::way], chord.xyz[::way], (0, k, use.forward)))
    n = len(sides)
    uv = tuple(sum(row[0][0][i] for row in sides)/n for i in (0, 1))
    xyz = tuple(map(float, model.faces[face].surface.evaluate(*uv)))
    return model, regions, chords, tuple(CurvilinearMaterialCell(handle, (i, (i+1) % n, n), (*a, uv), (*b, xyz), (c,))
                                         for i, (a, b, c) in enumerate(sides))


@pytest.mark.parametrize('relative', (5e-10, 1e-12), ids=('main accepts', 'main refuses'))
def test_only_a_joint_that_the_cells_would_refuse_is_isolated_more_closely(relative, monkeypatch):
    from anygeometry import _canonical_plate_joint as joints
    from anygeometry.prepared_material_curvilinear import validate_prepared_material_curvilinear_cells
    model, regions, chords, cells = cells_of_the_shell(relative)
    limit = regions.regions[0].sources[0].world_tolerance                       # 1.33e-9 of this face, else 1e-9
    assert (limit > 1.3e-9) == (relative == 5e-10)

    def check():
        with under(Work()) as work:
            receipt = validate_prepared_material_curvilinear_cells(model, regions, chords, cells, surface_error=.15)
        return work.boxes, receipt.reference_nodes, receipt.source_map_bounds
    with monkeypatch.context() as as_main:
        as_main.setattr(joints, '_source_joint', lambda model, vertex, edge, check: (joints.plate_joint(model, vertex, edge, check), True))
        if relative == 1e-12:
            with pytest.raises(GeometryError, match='endpoint transport exceeds'):
                check()
        else:
            usual = check()
    if relative == 1e-12:
        assert check()
    else:
        assert check() == usual


def test_a_callback_of_the_cell_check_gets_the_joint_as_it_is():
    from anygeometry._canonical_plate_joint import source_joint
    from anygeometry.prepared_material_curvilinear import validate_prepared_material_curvilinear_cells
    model = applied(fixture(quadratic(.25), frame_plate(6.5), .25)[0])
    ends = [(vertex, edge.id) for edge in model.edges.values() if isinstance(edge.curve, PlaneNurbsCurve)
            for vertex in (edge.start, edge.end)]
    ask = lambda: [source_joint(model, *end) for end in ends]
    with under(Work()):
        usual, during = ask(), []
        with for_cells(model):
            assert ask() != usual
        cut, regions, chords, cells = cells_of_the_shell(relative=1e-12)

        def callback(*_args):
            if not during:
                during.append(ask())
        validate_prepared_material_curvilinear_cells(cut, regions, chords, cells, surface_error=.15,
            cancellation_check=lambda message: callback() if message == 'curvilinear source-cell qualification' else None)
    assert during == [usual]


def test_a_callback_inside_the_reference_of_a_face_gets_the_joint_as_it_is(monkeypatch):
    from anygeometry import plane_source_reference as plane
    from anygeometry import _canonical_plate_joint as joints
    from anygeometry.prepared_material_curvilinear import validate_prepared_material_curvilinear_cells
    from test_prepared_material_curvilinear import square_cells
    square, regions, chords, cells = square_cells()
    from anygeometry import regular_source_reference as native
    asked, real = [], native.NurbsReference.node
    monkeypatch.setattr(native.NurbsReference, 'node', lambda self, *args: asked.append(joints._FOR_CELLS.get()) or real(self, *args))
    validate_prepared_material_curvilinear_cells(square, regions, chords, cells, surface_error=.01)
    assert asked and set(asked) == {None}


def test_a_finer_joint_keeps_the_identity_and_lies_inside_the_first_one():
    from anygeometry._canonical_plate_joint import plate_joint, source_joint
    model = applied(fixture(quadratic(.25), frame_plate(6.5), .25)[0])
    changed = 0
    with under(Work()), for_cells(model):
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


def test_an_attempt_refused_by_the_last_look_at_the_limits_is_counted():
    from anygeometry.branch_predicates import attempt
    outer, inner = Work(5, 32), Work(5, 32)
    inner.max_newton_iterations = 8
    station, ran = _SamplingWork(inner, outer), []

    def changing():
        ran.append(use(5, True))
        inner.max_boxes = 4
        return True
    with under(station):
        with pytest.raises(GeometryError, match='work limits changed'):
            attempt(changing)
        inner.max_boxes = 5
        assert [work.extra_boxes for work in (outer, inner)] == [5, 5]
        assert attempt(changing) is None and len(ran) == 1                      # there is no room for another one
    assert outer.boxes == inner.boxes == 0


def test_a_limit_given_exactly_is_not_rounded_up():
    from anygeometry.material_arrangement import MaterialDomain
    (arc, _chord), first, last = half_disc(.1, .55, LinePath)
    corners = (last, (1., -2., .5), (-1., -2., .5), first)
    loop = (arc, *(SimpleNamespace(curve=LinePath(a, b)) for a, b in zip(corners, corners[1:])))
    domain = MaterialDomain(1, LEVEL, (loop,))
    point, limit = (Q(0), -2-Q(1, 2**30)), Q(1, 2**30)
    assert float(limit-Q(1, 2**100)) == float(limit)
    assert domain.contains_loop(loop, point, limit, boundary=True)
    assert not domain.contains_loop(loop, point, limit-Q(1, 2**100), boundary=True)


def test_whole_numbers_of_numpy_are_read_as_exact_numbers():
    import numpy as np
    from anygeometry.material_arrangement import MaterialDomain
    loop, _, _ = half_disc(.1, .55, LinePath)
    domain = MaterialDomain(1, LEVEL, (loop,))
    for one in (1, np.int32(1), np.int64(1), np.uint64(1), np.float32(1), np.float64(1), Q(np.int64(1)), 1., Q(1)):
        assert domain.contains_loop(loop, (Q(0), Q(0)), one)
        assert not domain.contains_loop(loop, (Q(0), Q(2**40)), one)
        # a fraction keeps the number it is made of, and a product of two of numpy's can lose its leading digits without an error
        far = Q(np.int64(2**40)), Q(np.int64(2**40))
        assert not domain.contains_loop(loop, far, one)


def test_a_limit_that_is_not_an_exact_number_is_refused_in_a_mixed_outline():
    import numpy as np
    from decimal import Decimal
    from anygeometry.material_arrangement import MaterialDomain
    loop, _, _ = half_disc(.1, .55, LinePath)
    domain = MaterialDomain(1, LEVEL, (loop,))
    for other in (Decimal(1), np.array(1.), np.array(1), '1', 1+0j, np.complex128(1), True, np.bool_(True), None,
                  float('nan'), float('inf'), np.float64('nan'), np.float32('inf')):
        with pytest.raises(GeometryError):
            domain.contains_loop(loop, (Q(0), Q(0)), other)


def test_a_line_and_its_stations_keep_no_numbers_of_numpy():
    import numpy as np
    from anygeometry import query_material_surface_regions, query_prepared_material_boundary_chords
    from anygeometry.trimmed_charts import _on_plane
    ends = (1., -2., .5), (-1., -2., .5)
    line, plain = LineRange(*ends, (Q(0), Q(np.int64(1), np.int64(2**40)))), LineRange(*ends, (Q(0), Q(1, 2**40)))
    assert line == plain and all(type(n) is int for t in line.domain for n in (t.numerator, t.denominator))
    assert _on_plane(line, LEVEL, 1.e-9) and line.exact_point(1) == plain.exact_point(1)
    model, _shell, plate = fixture(quadratic(.25), TURNED, .25)
    applied(model)
    face = next(f for f in sorted(model.faces) if type(model.faces[f].surface) is Plane)
    regions = query_material_surface_regions(model, (model.handle('face', face),))
    uses = [use for loop in (model.faces[face].loop, *model.faces[face].holes) for use in loop]
    edge = model.handle('edge', next(use.edge for use in uses if type(model.edges[use.edge].curve) is LineRange))
    ours, theirs = (query_prepared_material_boundary_chords(model, regions, ((edge, *row),), chord_error=.01).intervals
                    for row in ((Q(1, 8), Q(1, 4)), (Q(np.int64(1), np.int64(8)), Q(np.int64(1), np.int64(4)))))
    assert ours == theirs


@pytest.mark.parametrize('unit', ('ns', 'D', 'Y'))
def test_a_length_of_time_is_not_a_number(unit):
    import numpy as np
    from anygeometry.exact_predicates import exact
    from anygeometry.material_arrangement import MaterialDomain
    from anygeometry import query_material_surface_regions, query_prepared_material_boundary_chords
    from anygeometry import query_prepared_material_boundary_sampling
    time = np.timedelta64(1, unit)                                              # a subclass of numpy's integers
    (arc, _chord), first, last = half_disc(.1, .55, LinePath)
    loop = arc, _chord
    domain = MaterialDomain(1, LEVEL, (loop,))
    model, _shell, _plate = fixture(quadratic(.25), TURNED, .25)
    applied(model)
    face = next(f for f in sorted(model.faces) if type(model.faces[f].surface) is Plane)
    regions = query_material_surface_regions(model, (model.handle('face', face),))
    edge = model.handle('edge', next(use.edge for use in model.faces[face].loop))
    for other in (time, Q(time)):
        path = LinePath(last, (other, *first[1:]))
        for ask in (lambda: exact(time),
                    lambda: domain.contains_loop(loop, (Q(0), Q(0)), other),
                    lambda: domain.contains_loop(loop, (Q(time), Q(0)), Q(0)),
                    lambda: domain.contains_loop((arc, SimpleNamespace(curve=path)), (Q(0), Q(0)), Q(0)),
                    lambda: LineRange((0, 0, 0), (1, 0, 0), (0, other)),
                    lambda: query_prepared_material_boundary_chords(model, regions, ((edge, 0, other),), chord_error=.01),
                    lambda: query_prepared_material_boundary_sampling(model, regions, ((edge, (0, other)),),
                                                                         chord_error=.01)):
            with pytest.raises(GeometryError):
                ask()


def test_every_straight_piece_is_read_before_an_outline_gives_an_answer():
    from decimal import Decimal
    from anygeometry.material_arrangement import MaterialDomain
    (arc, _chord), first, last = half_disc(.1, .55, LinePath)
    corners = last, (1., -2., .5), (-1., -2., .5), first

    def outline(*pieces):
        return arc, *(SimpleNamespace(curve=piece) for piece in pieces)
    good = [LinePath(a, b) for a, b in zip(corners, corners[1:])]
    unread = LinePath((Decimal(-1), -2., .5), first)
    outside = LineRange((-1., -2., .75), (first[0], first[1], .75))             # not in the plane of the outline
    for point in ((Q(0), Q(-3, 4)), (Q(0), Q(-2))):                 # each on an edge before the last one
        for pieces, right in ((good, True), ((*good[:2], unread), False), ((*good[:2], outside), False)):
            loop = outline(*pieces)
            for turn in range(len(loop)):
                turned = loop[turn:]+loop[:turn]
                domain = MaterialDomain(1, LEVEL, (turned,))
                if right:
                    assert domain.contains_loop(turned, point, Q(1, 8)) is True
                    assert domain.contains_loop(turned, point, Q(1, 8), boundary=False) is False
                else:
                    with pytest.raises(GeometryError):
                        domain.contains_loop(turned, point, Q(1, 8))


def test_a_limit_below_zero_is_refused_in_a_mixed_outline():
    from anygeometry.material_arrangement import MaterialDomain
    loop, _, _ = half_disc(.1, .55, LinePath)
    for limit in (-1, -1.e-9, Q(-1, 2**80)):
        with pytest.raises(GeometryError):
            MaterialDomain(1, LEVEL, (loop,)).contains_loop(loop, (Q(0), Q(0)), limit)


def test_the_ends_of_a_straight_piece_are_not_rounded():
    from anygeometry.material_arrangement import MaterialDomain
    (arc, _chord), first, last = half_disc(.1, .55, LinePath)
    low = -2-Q(1, 2**55)
    corners = (last, (Q(1), low, Q(1, 2)), (Q(-1), low, Q(1, 2)), first)
    loop = (arc, *(SimpleNamespace(curve=LinePath(a, b)) for a, b in zip(corners, corners[1:])))
    assert MaterialDomain(1, LEVEL, (loop,)).contains_loop(loop, (Q(0), Q(-2)), Q(0), boundary=False)


def test_what_a_failed_attempt_has_proven_is_forgotten(proofs):
    from anygeometry.branch_predicates import attempt
    from anygeometry._canonical_plate_joint import source_joint
    model, vertex, edge = deck()

    def failing(error):
        source_joint(model, vertex, edge)
        if error:
            raise KeyError('stop')
    with prepared_material_boundary_sampling_operation():
        work = CURRENT_WORK.get()
        for i, (action, nested) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
            run = lambda: attempt(lambda: failing(action))
            try:
                assert (attempt(lambda: run() or True) if nested else run()) is (True if nested else None)
            except KeyError:
                assert action
            assert len(proofs) == i+1
        assert work.boxes == 0
        # refused by the last look at the limits, and a success that is free: neither is charged
        limits = work.local.max_boxes

        def changing():
            work.local.max_boxes -= 1
            return source_joint(model, vertex, edge)
        with pytest.raises(GeometryError, match='work limits changed'):
            attempt(changing)
        work.local.max_boxes = limits
        assert attempt(lambda: source_joint(model, vertex, edge), charged=lambda result: False) is not None
        assert work.boxes == 0 and len(proofs) == 6
        kept = attempt(lambda: source_joint(model, vertex, edge))
        assert source_joint(model, vertex, edge) is kept is not None and len(proofs) == 7 and work.boxes > 0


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
            with under(Work()), for_cells(model):
                close = source_joint(model, vertex, edge.id)
            if wide is not None and close.isolator != wide.isolator:
                with proving_joints_once(), for_cells(model):
                    with under(Work(enough)):
                        assert source_joint(model, vertex, edge.id).isolator == wide.isolator
                    with under(Work()), for_cells(model):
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
