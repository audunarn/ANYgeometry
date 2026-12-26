"""One plate ending inside a NURBS shell, at ship size: the certificates of the section joints must not depend on
how long the section path is.

The engine isolates a root to a fixed share of the path's arc (the depth limit of 32), while a joint has the fixed
size of the length tolerance. From about 6 m the share is the larger one, and a model that was applied at a
quarter of the size was refused. The exact shell here is ``y = 5.4 (1 - x/12)**2 + 1.5 (z/6)**2`` over 12 x 6 m.
"""
from dataclasses import replace
from fractions import Fraction as Q
from types import SimpleNamespace

import pytest

from anygeometry import (ConnectionIntent, GeometryModel, IntersectionBatchPolicy, OrientedEdge, apply_intersections,
                         plan_intersections)
from anygeometry.bounded_cut_graph import clearance_gate, plate_roots
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.errors import GeometryError
from anygeometry.plane_nurbs import CURRENT_WORK, PlaneNurbsNotCertified, plane_nurbs_section
from anygeometry.plane_section_plate import plate_loops
from anygeometry.section_audit import Work
from anygeometry.support_curves import PlaneNurbsCurve

NOOP = lambda *_: None


def height(x, z):
    return 5.4*(1-x/12)**2 + 1.5*(z/6)**2


def quadratic(size, shift=0.):
    a, b = (5.4, 0., 0.), (0., 0., 1.5)
    return NurbsSurface(2, 2, (0.,)*3+(1.,)*3, (0.,)*3+(1.,)*3, tuple(
        tuple((size*6.*i, size*(a[i]+b[j])+shift, size*3.*j) for j in range(3)) for i in range(3)))


def cubic(size):
    """A flared bow panel, 7 x 5 poles (several Bezier patches, several arcs in one section path)."""
    knots = lambda n: (0.,)*4 + tuple(i/(n-3) for i in range(1, n-3)) + (1.,)*4
    flare = lambda u, v: 3.*(1.8*(1-u)**2 + .9*v*v*(.3+u))
    return NurbsSurface(3, 3, knots(7), knots(5), tuple(
        tuple((size*2.*i, size*flare(i/6, j/4), size*1.5*j) for j in range(5)) for i in range(7)))


def fixture(surface, points, size):
    model = GeometryModel()
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    curves = [CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (corners[i], corners[(i+1) % 4]))) for i in range(4)]
    vertices = [model.add_point(*curve.exact_point(0)) for curve in curves]
    shell = model.add_face([model.add_curve(vertices[i], vertices[(i+1) % 4], c) for i, c in enumerate(curves)],
                           surface=surface)
    plate = model.add_plate([model.add_point(*(size*x for x in p)) for p in points])
    return model, shell, plate


def frame_plate(x, lean=0.):
    return (x, -1., .5), (x+lean, 9., .5), (x+lean, 9., 5.5), (x, -1., 5.5)


def deck_plate(z):
    return (1., -1., z), (11., -1., z), (11., 9., z), (1., 9., z)


def applied(model):
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
    plan = plan_intersections(model, tuple(model.handle('face', f) for f in model.faces), policy=policy)
    apply_intersections(model, plan, policy=policy)
    return model


def certified_joints(surface, points, size, work=None):
    """The plate-edge joints alone: isolation, station size and local certificate (no split)."""
    model, shell, plate = fixture(surface, points, size)
    plane = model.faces[plate].surface
    token = CURRENT_WORK.set(work or Work())
    try:
        frame, _loops = plate_loops(model, model.faces[plate])
        paths = plane_nurbs_section(plane, surface).paths
        curves = [PlaneNurbsCurve.from_plane(plane, surface, i) for i in range(len(paths))]
        roots = {i: [r for r in plate_roots(model, plate, plane, frame, curve, i, lambda *_: None) if r.on_segment]
                 for i, curve in enumerate(curves)}
        clearance_gate(model, plate, frame, curves, roots, model.tolerance.effective_length(1.), lambda *_: None,
                       closed=[path.closed for path in paths], parent=shell)
    finally:
        CURRENT_WORK.reset(token)
    return curves, [root for rows in roots.values() for root in rows]


def turned_plate(centre, first, second):
    """A parallelogram about ``centre`` with the half diagonals' axes ``first`` and ``second``."""
    return tuple(tuple(c+a*p+b*q for c, p, q in zip(centre, first, second)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)))


def crossings(points):
    """Where the plate edges meet the shell y = height(x, z), by bisection along each edge (one sign change)."""
    found = []
    for p, q in zip(points, points[1:]+points[:1]):
        at = lambda t: tuple(a+t*(b-a) for a, b in zip(p, q))
        gap = lambda t: at(t)[1]-height(at(t)[0], at(t)[2])
        if gap(0.)*gap(1.) < 0:
            low, high = 0., 1.
            for _ in range(80):
                middle = (low+high)/2
                low, high = (middle, high) if gap(middle)*gap(0.) > 0 else (low, middle)
            found.append(at(low))
    return found


TURNED = turned_plate((3.417, 2.988, 2.3193), (0., 3.8185, -.2869), (.6391, .0487, -.2034))


@pytest.mark.parametrize('size', (1., 20.))
@pytest.mark.parametrize('points', (frame_plate(6.5), deck_plate(2.75), frame_plate(6.734, .4), TURNED),
                         ids=('frame', 'deck', 'leaning', 'turned'))
def test_a_plate_ending_inside_a_ship_size_shell_is_applied(points, size):
    """Shell: 4 corners + 2 path ends + 2 joints; 4 + 2 edges + 3 path pieces. Plate: 4 corners (the joints are
    shared); 4 + 2 edges. The path piece between the joints bounds two faces of each."""
    model, _shell, _plate = fixture(quadratic(size), points, size)
    assert len(model.vertices) == 8
    check_applied(applied(model), points, size)


def check_applied(model, points, size, shift=0.):
    assert (len(model.faces), len(model.edges), len(model.vertices)) == (4, 15, 12)
    assert not model.validate_topology()
    shared = [edge for edge in model.edges if len(model.faces_using_edge(edge)) == 4]
    assert len(shared) == 1
    edge, joints = model.edges[shared[0]], crossings(points)
    assert len(joints) == 2
    ends = [[(float(c)-d)/size for c, d in zip(model.vertex_position(v), (0., shift, 0.))] for v in (edge.start, edge.end)]
    for joint in joints:
        assert min(max(abs(a-b) for a, b in zip(joint, end)) for end in ends) < 1e-9 + 2**-50*shift


def test_a_shell_far_from_the_origin_is_applied():
    """At 2**18 m the rounding of an enclosure alone is more than a sixteenth of the length tolerance."""
    shift = 2.**18
    points = frame_plate(6.5)
    model, _shell, _plate = fixture(quadratic(1., shift), tuple((x, y+shift, z) for x, y, z in points), 1.)
    check_applied(applied(model), points, 1., shift)


def test_the_query_answers_the_same_at_any_size():
    from anygeometry import IntersectionKind, query_intersection
    for size in (.1, 1., 20.):
        model, *_ = fixture(quadratic(size), deck_plate(2.75), size)
        found = query_intersection(model, *(model.handle('face', f) for f in model.faces))
        assert found.kind is IntersectionKind.CROSS and len(found.components) == 1


@pytest.mark.parametrize('size', (.25, .5, 1., 2., 10., 200.))
@pytest.mark.parametrize('points', (frame_plate(6.031), frame_plate(5.3, .7), deck_plate(2.917)),
                         ids=('frame', 'leaning', 'deck'))
def test_joint_certificates_do_not_depend_on_the_shell_size(points, size):
    curves, roots = certified_joints(cubic(size), points, size)
    assert len(roots) == 2
    for root in roots:
        assert sum(high-low for low, high in zip(root.lower, root.upper)) <= Q(1.e-9)


def test_the_small_model_keeps_its_isolators():
    """No refinement where the engine's isolators already decide: the interval of the depth limit itself."""
    from anygeometry.branch_predicates import section_roots
    size = .25
    curves, roots = certified_joints(cubic(size), frame_plate(6.031), size)
    token = CURRENT_WORK.set(Work())
    try:
        for root in roots:
            assert root.isolator in [tuple(r.exact[0]) for r in section_roots(curves[0], *root.line)]
    finally:
        CURRENT_WORK.reset(token)


def test_refinement_respects_the_box_budget():
    for full in (Work(), Work()):                               # the second run finds the value caches filled
        certified_joints(cubic(1.), frame_plate(6.031), 1., full)
    with pytest.raises(GeometryError):
        certified_joints(cubic(1.), frame_plate(6.031), 1., Work(full.boxes-1))


def test_a_model_that_needs_no_refinement_is_charged_as_before():
    """2517 boxes on main 93a4b81f: an extra attempt may not use them up."""
    from anygeometry import query_intersection
    from anygeometry.intersections import IntersectionKind, IntersectionQualificationPolicy
    model, shell, plate = fixture(quadratic(.125), frame_plate(6.734, .4), .125)
    result = query_intersection(model, model.handle('face', shell), model.handle('face', plate),
                                qualification=IntersectionQualificationPolicy(max_boxes_per_pair=2517))
    assert result.kind is IntersectionKind.CROSS


def test_a_failed_attempt_leaves_no_trace_and_is_bounded():
    from anygeometry.branch_predicates import attempt
    from anygeometry.plane_nurbs import charge_box, charge_split

    def use(boxes, result):
        for _ in range(boxes):
            charge_box()
            charge_split()
        return result
    work = Work(10, 32)
    token = CURRENT_WORK.set(work)
    try:
        assert attempt(lambda: use(3, 'found')) == 'found' and (work.boxes, work.subdivisions) == (3, 3)
        assert attempt(lambda: use(4, False)) is None and (work.boxes, work.subdivisions) == (3, 3)
        assert attempt(lambda: (attempt(lambda: use(2, None)), use(1, None))[1]) is None
        assert (work.boxes, work.extra_boxes) == (3, 7)
        assert attempt(lambda: use(0, 'free'), charged=lambda result: result != 'free') == 'free'
        assert attempt(lambda: use(4, 'found')) is None                         # 3 are left of the extra budget
        assert (work.boxes, work.denied, work.extra_boxes) == (3, 0, 10)
        assert attempt(lambda: pytest.fail('more than one extra budget')) is None
        use(7, None)                                                            # the budget itself is untouched
        with pytest.raises(PlaneNurbsNotCertified, match='budget'):
            charge_box()
    finally:
        CURRENT_WORK.reset(token)
    with pytest.raises(ZeroDivisionError):                                      # only a missing certificate is a failure
        attempt(lambda: 1/0)


def test_a_failed_attempt_leaves_no_cached_values():
    from anygeometry.branch_predicates import attempt
    curve = level_section()
    arc = curve._arcs()[0]
    look = lambda: curve._tight_x(arc, Q(1, 4), Q(3, 4))
    work = Work()
    token = CURRENT_WORK.set(work)
    try:
        assert attempt(lambda: look() and None) is None and work.boxes == 0 and not work.tight_x_cache
        assert attempt(look) == look() and len(work.tight_x_cache) == 1 and work.boxes > 0
    finally:
        CURRENT_WORK.reset(token)


@pytest.mark.parametrize('gap, on', ((1e-8, True), (-1e-8, False)))
def test_a_crossing_next_to_a_plate_corner_is_placed(gap, on):
    """At size 20 the isolator of the crossing is about 5e-8 m long, wider than the distance to the corner."""
    y = float(height(6.5, .5))-gap/20.
    points = (6.5, y, .5), (6.5, 9., .5), (6.5, 9., 5.5), (6.5, -1., 5.5)
    model, _shell, plate = fixture(quadratic(20.), points, 20.)
    plane = model.faces[plate].surface
    token = CURRENT_WORK.set(Work())
    try:
        frame, loops = plate_loops(model, model.faces[plate])
        curve = PlaneNurbsCurve.from_plane(plane, quadratic(20.), 0)
        rows = [r for r in plate_roots(model, plate, plane, frame, curve, 0, NOOP) if r.plate_edge == model.faces[plate].loop[0].edge]
        assert [r.on_segment for r in rows] == [on]
    finally:
        CURRENT_WORK.reset(token)


# ------------------------------------------------------------------ the refinement itself


def circle_root():
    from anygeometry.branch_predicates import section_roots
    from test_bounded_nurbs_clipping import RECT, fixture as circle
    *_model, curve, _frame = circle(RECT)
    normal, offset = (Q(1), Q(0), Q(0)), Q(7, 20)               # x = .35 on the circle of radius sqrt(.5)
    return curve, normal, offset, section_roots(curve, normal, offset, refine=8)


def test_a_refined_root_is_the_same_root():
    from anygeometry.branch_predicates import holds_simple_root, refine_root
    curve, normal, offset, roots = circle_root()
    assert len(roots) == 2 and all(root.isolated for root in roots)
    for root in roots:
        low, high = root.exact[0]
        fine = refine_root(curve, normal, offset, root, lambda r: r.exact[0][1]-r.exact[0][0] < Q(1, 2**40))
        (a, b), = fine.exact
        assert fine.isolated and low <= a < b <= high and b-a < Q(1, 2**40)
        for k, true in ((0, .35), (2, .5)):
            assert fine.lower[k] <= true <= fine.upper[k]
        assert min(abs(y) for y in (fine.lower[1], fine.upper[1])) == pytest.approx((.5-.35**2)**.5, abs=1e-9)
        assert holds_simple_root(curve, normal, offset, root, (a, b))
        assert not holds_simple_root(curve, normal, offset, root, (low, a) if a > low else (b, high))
        assert not holds_simple_root(curve, normal, offset, root, (low-1, high))


def test_an_unreachable_or_unisolated_refinement_gives_nothing():
    from dataclasses import replace
    from anygeometry.branch_predicates import refine_root
    curve, normal, offset, roots = circle_root()
    seen = []
    assert refine_root(curve, normal, offset, roots[0], lambda r: seen.append(r)) is None
    assert 0 < len(seen) <= 48
    assert refine_root(curve, normal, offset, replace(roots[0], isolated=False), lambda r: True) is None
    token = CURRENT_WORK.set(Work(10**6, 3))
    try:
        seen.clear()
        assert refine_root(curve, normal, offset, roots[0], lambda r: seen.append(r)) is None
        assert len(seen) == 3                                   # the active depth limit bounds the halvings
    finally:
        CURRENT_WORK.reset(token)


def level_section(length=1.):
    """The section y = 0, z = .5 of the unit square, a path of one arc."""
    from anygeometry import Plane
    surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.), (((0., 0., 0.), (0., 0., 1.)), ((length, 0., 0.), (length, 0., 1.))))
    return PlaneNurbsCurve.from_plane(Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.)), surface, 0)


def test_the_callers_limits_bound_the_refinement_of_a_line_contact():
    from anygeometry.branch_predicates import certify_line_section
    from anygeometry.curve_parameter_matching import bounded_section_work
    from anygeometry.predicates import IntersectionQualificationPolicy
    from anygeometry.prepared_material_curvilinear import prepared_material_boundary_sampling_operation
    line = level_section(), (.300003, -1., .5), (.300003, 1., .5), [(.300003, 0., .5)]
    assert certify_line_section(*line, 1e-9) is True
    middle = level_section(), (.5, -1., .5), (.5, 1., .5), [(.5, 0., .5)]        # the root is not halved: thirds
    for tolerance in (1e-9, .21):
        assert certify_line_section(*line, tolerance, max_depth=1) is None
        assert certify_line_section(*middle, tolerance, max_depth=1) is None
    # work contexts of other owners answer as they did
    with bounded_section_work(max_work=20000, max_depth=1):
        assert certify_line_section(*line, 1e-9) is None
    token = CURRENT_WORK.set(Work(20000, 32))                                    # the default's value, set by the caller
    try:
        long = level_section(12.), (3.600036, -1., .5), (3.600036, 1., .5), [(3.600036, 0., .5)]
        assert certify_line_section(*long, 1e-9) is True
        assert certify_line_section(*long, 1e-9, max_depth=48) is None
    finally:
        CURRENT_WORK.reset(token)
    policy = IntersectionQualificationPolicy(max_boxes_per_pair=20000, max_subdivision_depth=1)
    with prepared_material_boundary_sampling_operation(qualification=policy):
        assert certify_line_section(*line, 1e-9) is None


def test_a_usable_isolator_survives_a_budget_that_ends_before_a_finer_one():
    from anygeometry._canonical_plate_joint import fine_root
    curve, normal, offset, roots = circle_root()
    size = lambda r: sum(Q(float(h))-Q(float(l)) for l, h in zip(r.lower, r.upper))
    tolerance = size(roots[0])/8
    work = Work()
    token = CURRENT_WORK.set(work)
    try:
        assert size(fine_root(curve, normal, offset, roots[0], tolerance, lambda r: size(r) <= tolerance)) <= tolerance/16
        needed = work.boxes
        work = Work(needed-1)
        CURRENT_WORK.set(work)
        usable = fine_root(curve, normal, offset, roots[0], tolerance, lambda r: size(r) <= tolerance)
        assert usable is not roots[0] and tolerance/16 < size(usable) <= tolerance
    finally:
        CURRENT_WORK.reset(token)


def test_overlapping_contacts_are_parted_and_equal_ones_are_not():
    from anygeometry._canonical_plate_joint import _separated
    from anygeometry.branch_predicates import section_roots
    curve, normal, offset, roots = circle_root()
    near = Q(7, 20)+Q(1, 4096)
    other = section_roots(curve, normal, near, refine=8)
    rows = [(roots[0], normal, offset), (other[0], normal, near)]
    assert max(r[0].exact[0][0] for r in rows) <= min(r[0].exact[0][1] for r in rows)      # they overlap
    first, second = _separated(curve, rows, NOOP)
    assert first[1] < second[0]
    first, second = _separated(curve, [rows[0], rows[0]], NOOP)                          # one root, twice
    assert first[1] >= second[0]


def test_the_envelope_accepts_only_a_part_that_holds_the_root():
    from anygeometry._canonical_plate_joint import JointRefused, local_certificate
    from anygeometry.branch_predicates import refine_root, section_roots
    curve, normal, offset, _roots = circle_root()
    root = section_roots(curve, normal, offset)[0]
    tolerance = Q(1, 1024)
    certify = lambda part: local_certificate(curve, part, tuple(map(Q, root.lower)), tuple(map(Q, root.upper)),
                                             normal, offset, tolerance, True)
    low, high = root.exact[0]
    fine = refine_root(curve, normal, offset, root, lambda r: low < r.exact[0][0] and r.exact[0][1] < high)
    (a, b), = fine.exact
    assert certify((low, high)) is True and certify((a, b)) is True
    for beside in ((low, a), (b, high)):
        with pytest.raises(JointRefused, match='exactly the intended'):
            certify(beside)


def test_a_path_through_the_very_edge_of_the_neighbourhood_stays_refused():
    """The circle passes exactly through (.7, .1), here an edge of the box: no refinement decides that contact."""
    from anygeometry._canonical_plate_joint import JointRefused, local_certificate
    from anygeometry.branch_predicates import section_roots
    from test_bounded_nurbs_clipping import RECT, fixture as circle
    *_model, curve, _frame = circle(RECT)
    normal, offset = (Q(1), Q(0), Q(0)), Q(33, 50)
    root = next(r for r in section_roots(curve, normal, offset) if r.lower[1] > 0)
    tolerance = Q(1, 1024)
    lower = (Q(31, 50), Q(1, 20), Q(1, 2))
    upper = (Q(7, 10)-tolerance, Q(2, 5), Q(1, 2))
    assert local_certificate(curve, root.exact[0], lower, upper, normal, offset, tolerance, True) is True
    with pytest.raises(JointRefused, match='on an edge'):
        local_certificate(curve, root.exact[0], (lower[0], Q(1, 10)+tolerance, lower[2]), upper, normal, offset,
                          tolerance, True)


# ------------------------------------------------------------------ enclosures next to the ends of a path's arcs


def across_knots(size):
    """A section path of three arcs; at 2/3 it passes the knot line u = 3/4 obliquely."""
    plate = turned_plate((7.7385, 1.2, 2.7076), (1.4697, 4.9525, 0.), (.35495, .33315, 1.3657))
    model, _shell, plate = fixture(cubic(size), plate, size)
    return PlaneNurbsCurve.from_plane(model.faces[plate].surface, cubic(size), 0)


def test_a_joint_at_the_end_of_an_arc_is_certified_at_ship_size():
    """``bounds`` is 15 nm wide at that knot line."""
    from anygeometry.entities import OrientedEdge
    from anygeometry.section_faces import _sections_simple
    curve, model = across_knots(25.), GeometryModel()
    vertices = [model.add_point(*map(float, curve.evaluate(t))) for t in (0., 2/3, 1.)]
    edges = [model.add_curve(vertices[k], vertices[k+1], curve.subcurve(a, b)) for k, (a, b) in enumerate(((0., 2/3), (2/3, 1.)))]
    token = CURRENT_WORK.set(Work())
    try:
        assert _sections_simple(model, (tuple(OrientedEdge(e, True) for e in edges),), 1e-9, refined=[])[0] == []
    finally:
        CURRENT_WORK.reset(token)


@pytest.mark.parametrize('slope', (-.15, -.17, -.45))
def test_a_chart_edge_and_a_section_meet_only_at_their_joint(slope):
    """The path ends on the chart edge v = 0, sliced along u: its v there is known to 2**-32 of the patch only."""
    from anygeometry import Plane
    from anygeometry.nurbs_section_faces import segment_section
    curve = PlaneNurbsCurve.from_plane(Plane((11.55, 0., 0.), (1., 0., slope), (0., 1., -.0751)), quadratic(1.), 0)
    token = CURRENT_WORK.set(Work())
    try:
        (low, high), v = curve.chart_enclosure(1.)
        assert v == (0, 0)
        joint = (Q(float((low+high)/2)), Q(0))
        for corner in ((Q(0), Q(0)), (Q(1), Q(0))):
            assert segment_section(curve.subcurve(.351, 1.), corner, joint, [joint], Q(4.04e-11)) is True
    finally:
        CURRENT_WORK.reset(token)


@pytest.mark.parametrize('size', (1., 4., 25.))
def test_the_movement_hull_next_to_an_arc_end_does_not_depend_on_the_size(size):
    from anygeometry._canonical_plate_joint import JointRefused, check_hull
    curve = across_knots(size)
    end = Q(2, 3)
    isolator = end-Q(5, 2**50), end-Q(3, 2**50)
    token = CURRENT_WORK.set(Work())
    try:
        check_hull(curve, (sum(isolator)/2,), isolator, 1e-9, NOOP)
        with pytest.raises(JointRefused, match='wider'):
            check_hull(curve, (end-Q(1, 2**20),), isolator, 1e-9, NOOP)
    finally:
        CURRENT_WORK.reset(token)


@pytest.mark.parametrize('size', (1., 4., 25.))
def test_a_gap_next_to_an_arc_end_is_classified_at_any_size(size):
    from anygeometry._canonical_plate_joint import JointRefused, _classify_gap
    curve = across_knots(size)
    a, b = Q(2, 3)-Q(5, 2**50), Q(2, 3)-Q(3, 2**50)
    middle = [Q(float(x)) for x in curve.evaluate(float((a+b)/2))]
    box = lambda r, shift=0: ([x-r+shift for x in middle], [x+r+shift for x in middle])
    token = CURRENT_WORK.set(Work())
    try:
        assert _classify_gap(curve, *box(Q(1, 10**9)), a, b, NOOP) == 'in'
        assert _classify_gap(curve, *box(Q(1, 10**9), Q(3, 10**9)), a, b, NOOP) == 'out'
        with pytest.raises(JointRefused, match='witness'):
            _classify_gap(curve, middle, middle, a, b, NOOP)
    finally:
        CURRENT_WORK.reset(token)


@pytest.mark.parametrize('size', (1., 4., 25.))
def test_a_curve_that_ends_beside_a_joint_box_is_clear_of_it_at_any_size(size):
    from anygeometry._canonical_plate_joint import _fine_world_bounds, edge_clear, JointRefused
    from anygeometry.bounded_cut_graph import _curve_clear
    curve = across_knots(size).subcurve(.6, float(Q(2, 3)-Q(3, 2**50)))          # ends just before a knot line
    end = [Q(float(x)) for x in curve.evaluate(1.)]
    nano = Q(1, 10**9)
    box = lambda shift: ([end[0]+shift-nano, *(x-nano for x in end[1:])], [end[0]+shift+nano, *(x+nano for x in end[1:])])
    model = SimpleNamespace(edges={1: SimpleNamespace(curve=curve)})
    token = CURRENT_WORK.set(Work())
    try:
        edge_clear(model, 1, *box(2*nano), NOOP)
        assert _curve_clear(curve, *box(2*nano), NOOP, _fine_world_bounds) is True
        assert _curve_clear(curve, *box(0), NOOP, _fine_world_bounds) is False
        with pytest.raises(JointRefused, match='not certified clear'):
            edge_clear(model, 1, *box(0), NOOP)
    finally:
        CURRENT_WORK.reset(token)


def test_a_failed_joint_attempt_teaches_the_next_one_nothing(monkeypatch):
    from anygeometry import branch_predicates, section_faces
    curve, calls, refined = across_knots(1.), [], []
    model = SimpleNamespace(edges={1: SimpleNamespace(curve=curve)})

    def roots(piece, n, d):
        calls.append(round(float(piece.evaluate(0.)[0]), 6))
        return [SimpleNamespace(t_lo=0., t_hi=1., first=calls[-1] == calls[0])]
    monkeypatch.setattr(branch_predicates, 'section_roots', roots)
    monkeypatch.setattr(branch_predicates, 'refine_root', lambda piece, n, d, root, accept: root.first or None)
    joint = (1, 0., .5), False, (1, .5, 1.), True, curve.evaluate(.5), curve.derivative(.5)
    assert section_faces._joint_ok(model, *joint, 1e-9, refined) is False and not refined
    first, second = dict.fromkeys(calls)
    assert calls == [first, second, second]                     # the ordinary pass, and each attempt for itself


@pytest.mark.parametrize('size', (1., 25.))
def test_fine_bounds_hold_the_curve_and_do_not_have_a_share_of_the_box(size):
    import numpy as np
    from anygeometry.branch_predicates import fine_bounds
    curve = across_knots(size)
    token = CURRENT_WORK.set(Work())
    try:
        assert len(curve._arcs()) == 3
        for t in (0., 1/3, .4, 2/3, 1.):
            for step in (0., 1e-12, 1e-9, 1e-3):
                a, b = max(0., t-step), min(1., t+step)
                (low, high), (lower, upper) = fine_bounds(curve, a, b), curve.bounds(a, b)
                assert np.all(lower <= low) and np.all(low <= high) and np.all(high <= upper)
                points = curve.evaluate(np.linspace(a, b, 9))
                assert np.all(low <= points) and np.all(points <= high)
                assert np.max(high-low) <= 100.*size*step + 1e-11
    finally:
        CURRENT_WORK.reset(token)


# ------------------------------------------------------------------ validation and winding share the pieces


@pytest.mark.parametrize('width', (.003, .012))
def test_a_thin_face_with_refined_joints_is_validated_and_wound(width):
    """A 5.7 m long strip, its one side a section edge: refined joints leave few pieces, the area needs many."""
    from anygeometry import Plane
    from anygeometry.face_moments import _winding_with_outer
    length = 4.
    plane = Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.))
    wall = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                        (((0., 0., 0.), (0., 0., 1.)), ((length, length, 0.), (length, length, 1.))))
    side = PlaneNurbsCurve.from_plane(plane, wall, 0)
    model = GeometryModel()
    (a, b) = (tuple(map(float, side.evaluate(t))) for t in (0., 1.))
    p, q, r, s = (model.add_point(*x) for x in (a, b, (b[0], b[1]+width, .5), (a[0], a[1]+width, .5)))
    token = CURRENT_WORK.set(Work())
    try:
        face = model.add_face([model.add_curve(p, q, side), model.add_line(q, r), model.add_line(r, s),
                               model.add_line(s, p)], surface=plane)
        assert not model.validate_topology()
        assert _winding_with_outer(model, model.faces[face]) == ()
    finally:
        CURRENT_WORK.reset(token)


def test_a_face_that_needs_no_refinement_is_not_charged_more():
    from anygeometry import Plane
    plane = Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.))
    wall = NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.), tuple(((x, x, 0.), (x, x, 6.)) for x in (0., 1., 3.1)))
    side = PlaneNurbsCurve.from_plane(plane, wall, 0).subcurve(.43, 1.)
    model = GeometryModel()
    a, b = (tuple(map(float, side.evaluate(t))) for t in (0., 1.))
    p, q, r, s = (model.add_point(*x) for x in (a, b, (b[0], b[1]+.012, .5), (a[0], a[1]+.012, .5)))
    token = CURRENT_WORK.set(Work())
    try:
        model.add_face([model.add_curve(p, q, side), model.add_line(q, r), model.add_line(r, s), model.add_line(s, p)],
                       surface=plane)
        work = Work()
        CURRENT_WORK.set(work)
        assert not model.validate_topology()
    finally:
        CURRENT_WORK.reset(token)
    assert work.boxes <= 2007                                   # what halving alone charged before


def test_a_cancelled_try_is_not_followed_by_another(monkeypatch):
    from anygeometry import section_faces
    from anygeometry._planning_executor import PlannerCancelled
    from anygeometry.face_moments import _winding_with_outer
    from anygeometry import Plane
    plane = Plane((0., 0., .5), (1., 0., 0.), (0., 1., 0.))
    wall = NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.), tuple(((x, x, 0.), (x, x, 6.)) for x in (0., 1., 3.1)))
    side = PlaneNurbsCurve.from_plane(plane, wall, 0).subcurve(.43, 1.)
    model = GeometryModel()
    a, b = (tuple(map(float, side.evaluate(t))) for t in (0., 1.))
    p, q, r, s = (model.add_point(*x) for x in (a, b, (b[0], b[1]+.012, .5), (a[0], a[1]+.012, .5)))
    real = section_faces.loop_area

    def cancelled(*args):
        raise PlannerCancelled('cancelled')
    token = CURRENT_WORK.set(Work())
    try:
        face = model.add_face([model.add_curve(p, q, side), model.add_line(q, r), model.add_line(r, s), model.add_line(s, p)],
                              surface=plane)
        hole = model.add_polyline([model.add_point(*x) for x in ((1.5, 1.504, .5), (1.7, 1.704, .5), (1.7, 1.708, .5),
                                                                 (1.5, 1.508, .5))], close=True)
        model._put_entity('face', replace(model.faces[face], holes=(tuple(OrientedEdge(e, True) for e in hole),)))
        for ask in (lambda: section_faces.validate_plane_section_face(model, face),
                    lambda: _winding_with_outer(model, model.faces[face])):
            CURRENT_WORK.set(Work())
            assert ask() in ([], (True,))
            calls = iter((cancelled,))
            monkeypatch.setattr(section_faces, 'loop_area', lambda *args: next(calls, real)(*args))
            CURRENT_WORK.set(Work())
            with pytest.raises(PlannerCancelled):
                ask()
            monkeypatch.setattr(section_faces, 'loop_area', real)
    finally:
        CURRENT_WORK.reset(token)


def test_undecided_areas_fall_back_to_the_pieces_of_halving_alone(monkeypatch):
    from anygeometry import section_faces
    from anygeometry.plane_nurbs import charge_box
    calls = []

    def simple(model, loops, tolerance, max_level=12, refined=None):
        calls.append(refined is not None)
        charge_box()
        if refined is not None:
            refined.append('joint')
            return [], {1: [(0., 1.)]}
        return [], {1: [(0., .5), (.5, 1.)]}
    monkeypatch.setattr(section_faces, '_sections_simple', simple)
    seen = []

    def decide(enough):
        def look(loose, area_pieces, final):
            counts = []
            for pieces in area_pieces():
                charge_box()
                counts.append(len(pieces[1]))
                if counts[-1] in enough:
                    break
            seen.append((final, counts))
            return counts[-1] in enough, counts[-1]
        return look
    for enough, result, boxes in (((256,), 256, 0), ((8,), 8, 3), ((), 128, 5)):
        work = Work()
        token = CURRENT_WORK.set(work)
        try:
            assert section_faces.decide_with_pieces(None, (), 1e-9, decide(enough)) == result
            assert work.boxes == boxes                          # as if there had been no refined pieces, or less
        finally:
            CURRENT_WORK.reset(token)
    assert seen == [(False, [1, 4, 16, 64, 256]), (False, [1, 4, 16, 64, 256, 1024]), (True, [2, 8]),
                    (False, [1, 4, 16, 64, 256, 1024]), (True, [2, 8, 32, 128])]
    assert calls == [True, True, False, True, False]
