"""R4 covered curve/face queries and explicitly refused sampled branches."""
from fractions import Fraction as F
import math

import pytest

from anygeometry import GeometryModel, from_dict, query_intersection, to_dict
from anygeometry import curved_intersections as query_engine
from anygeometry._r4_curve_face import CurveFaceRootRefusal, cylinder_line_roots, root_endpoint
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.line_ranges import LineRange
from anygeometry.nurbs import NurbsCurve
from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy
from anygeometry.rational_conic_span import RationalConicSpan
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.surfaces import Cylinder, RuledSurface


def _cylinder():
    return Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, math.atan2(3, 4))


def _face(model, support=None):
    xy = ((1., 0.), (24/25, 7/25), (4/5, 3/5))
    lower = model.add_points(tuple((x, y, 0.) for x, y in xy))
    upper = model.add_points(tuple((x, y, 1.) for x, y in xy))
    arc0, arc1 = model.add_arc(*lower), model.add_arc(*upper)
    side1 = model.add_line(lower[-1], upper[-1])
    side0 = model.add_line(lower[0], upper[0])
    loop = (OrientedEdge(arc0, True), OrientedEdge(side1, True),
            OrientedEdge(arc1, False), OrientedEdge(side0, False))
    face = model.add_face_from_loop(loop, (0, 1, 2, 3), surface=support or _cylinder())
    return model.handle("face", face)


def _line(model, start, end):
    edge = model.add_line(*model.add_points((start, end)))
    return model.handle("edge", edge)


def _holed_cylinder():
    from anygeometry.serialization import _checksum

    model = GeometryModel()

    def loop(rays, levels):
        a,b,c,d,e,f = model.add_points([(x,y,z) for z in levels for x,y in rays])
        return ((model.add_arc(a,b,c),True),(model.add_line(c,f),True),
                (model.add_arc(d,e,f),False),(model.add_line(a,d),False))

    outer = loop(((65,0),(39,52),(0,65)),(0,2))
    inner = loop(((60,25),(56,33),(25,60)),(.5,1.5))
    support = Cylinder((0,0,0),(0,0,1),(1,0,0),65,2,0,1.7)
    face = model.add_face_from_loop(tuple(OrientedEdge(*use) for use in outer),surface=support)
    document = to_dict(model)
    next(row for row in document["faces"] if row["id"]==face)["holes"] = [
        [[edge,not forward] for edge,forward in reversed(inner)]
    ]
    document["checksum"] = _checksum(document)
    return from_dict(document),face


def _plate_at(model, height):
    corners = [(-2, -2), (2, -2), (2, 2), (-2, 2)]
    vertices = model.add_points([(x, y, height) for x, y in corners])
    return model.handle("face", model.add_plate(vertices))


def test_transverse_cap_public_query_binds_an_analytic_curve_for_both_orders():
    model = GeometryModel()
    face = _face(model, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, -.01, .68))
    plate = _plate_at(model, .5)
    with experimental_angular_patch(), experimental_trim_membership():
        forward = query_intersection(model, face, plate)
        reverse = query_intersection(model, plate, face)
    for result in (forward, reverse):
        assert result.kind is IntersectionKind.CROSS, result.diagnostics
        assert result.certificate.algorithm == "r4_certified_plane_cylinder_cap"
        assert result.certificate.complete
        component, = result.components
        assert component.analytic_curve is not None
        assert all(point[2] == .5 for point in component.witnesses)
    assert forward.components[0].witnesses == reverse.components[0].witnesses


def test_near_cap_refusal_preserves_model_for_query_and_batch():
    from anygeometry import ConnectionIntent, GeometryError, plan_intersections, to_dict

    model = GeometryModel()
    face = _face(model)
    plate = _plate_at(model, model.tolerance.length / 2)
    original = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        result = query_intersection(model, face, plate)
        assert result.kind is IntersectionKind.UNCLASSIFIED, result.diagnostics
        assert result.certificate.algorithm == "r4_certified_plane_cylinder_cap"
        with pytest.raises(GeometryError):
            plan_intersections(model, [plate, face], policy=ConnectionIntent.CONNECT)
    assert to_dict(model) == original


def test_subtolerance_gap_to_ruling_does_not_extend_finite_cap():
    from anygeometry import ConnectionIntent, apply_intersections, plan_intersections, to_dict

    model = GeometryModel()
    native_end = math.nextafter(math.atan2(3, 4), 0)
    face = _face(model, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, 0, native_end))
    plate = _plate_at(model, .5)
    before = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        for pair in ((plate, face), (face, plate)):
            result = query_intersection(model, *pair)
            assert result.kind is IntersectionKind.CROSS, result.diagnostics
            component, = result.components
            start, end = component.cap_event.endpoints
            assert start.kind == "authored_ruling" and start.native_parameter == 0
            assert end.kind == "native" and end.native_parameter == 1
            assert end.angle.lo == end.angle.hi == F(native_end)
            assert end.authored_vertex is None and end.membership == "Boundary"
            assert component.cap_event.curve is component.analytic_curve
        plan = plan_intersections(model, [face, plate], policy=ConnectionIntent.CONNECT)
        assert to_dict(model) == before
        apply_intersections(model, plan, policy=ConnectionIntent.CONNECT)
    edge_id, = model.interior_edges
    assert set(model.faces_using_interior_edge(edge_id)) == {face.id, plate.id}


def test_finite_roots_are_exact_and_include_endpoints():
    roots = cylinder_line_roots((-1, 0, .5), (1, 0, .5), _cylinder())
    assert tuple((root.parameter.lo, root.parameter.hi) for root in roots) == ((0, 0), (1, 1))
    assert all(root_endpoint(root.parameter, 0) for root in roots)
    assert not any(root.tangent for root in roots)


@pytest.mark.parametrize("reverse", (False, True))
def test_native_cap_across_a_full_turn_keeps_both_station_identities(reverse):
    # The authored sector starts on +x. Its lift in this patch is at 2*pi.
    low, high = 2*math.pi - .1, 2*math.pi + .64
    origin, sweep = (high, low-high) if reverse else (low, high-low)
    model = GeometryModel()
    face = _face(model, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1, 1, origin, sweep))
    plate = _plate_at(model, .5)
    with experimental_angular_patch(), experimental_trim_membership():
        result = query_intersection(model, plate, face)
    assert result.kind is IntersectionKind.CROSS, result.diagnostics
    component, = result.components
    ordered = component.cap_event.endpoints
    authored, native = reversed(ordered) if reverse else ordered
    assert authored.kind == "authored_ruling" and (authored.ray.x, authored.ray.y) == (1, 0)
    assert F(628, 100) < authored.angle.lo <= authored.angle.hi < F(629, 100)
    assert native.kind == "native" and native.native_parameter == int(not reverse)
    assert native.angle.lo == native.angle.hi > authored.angle.hi


def test_nonsquare_root_has_a_proven_cartesian_enclosure():
    root, = cylinder_line_roots((0, F(3, 8), .5), (2, F(3, 8), .5), _cylinder())
    assert root.parameter.lo < root.parameter.hi
    x, y, z = root.point
    assert 0 < x.lo < x.hi
    assert x.lo*x.lo + y.lo*y.lo < 1 < x.hi*x.hi + y.hi*y.hi
    assert z.lo == z.hi == F(1, 2)


def test_tangency_and_coincident_support_are_distinct():
    root, = cylinder_line_roots((-1, 1, .5), (1, 1, .5), _cylinder())
    assert root.tangent and root.parameter.lo == root.parameter.hi == F(1, 2)
    with pytest.raises(CurveFaceRootRefusal, match="coincident ruling"):
        cylinder_line_roots((1, 0, .25), (1, 0, .75), _cylinder())


@pytest.mark.parametrize("y,expected", [(.25, IntersectionKind.CROSS), (-.25, IntersectionKind.DISJOINT)])
def test_public_query_uses_station_enclosure_before_the_chart(monkeypatch, y, expected):
    model = GeometryModel()
    face = _face(model)
    edge = _line(model, (.5, y, .5), (1.2, y, .5))

    def reject_sampled(*_args, **_kwargs):
        pytest.fail("admitted finite line reached the sampled trim route")

    monkeypatch.setattr(query_engine, "_support_trim_loops", reject_sampled)
    with experimental_trim_membership():
        first = query_intersection(model, edge, face)
        second = query_intersection(model, face, edge)
    assert first.kind is second.kind is expected
    assert first.certificate.complete and second.certificate.complete
    assert first.certificate.algorithm == second.certificate.algorithm == "r4_certified_line_cylinder_trim"
    if first.components:
        assert first.components[0].witnesses == second.components[0].witnesses


def test_coincident_ruling_is_contained_without_sampling(monkeypatch):
    model = GeometryModel()
    face = _face(model)
    edge = _line(model, (1, 0, .25), (1, 0, .75))
    monkeypatch.setattr(query_engine, "_support_trim_loops",
                        lambda *_args: pytest.fail("an admitted ruling reached sampled trim"))
    with experimental_trim_membership():
        result = query_intersection(model, edge, face)
    assert result.kind is IntersectionKind.CONTAINED and result.certificate.complete
    component, = result.components
    assert (component.first_parameter_range.start,component.first_parameter_range.end)==(0.,1.)


@pytest.mark.parametrize("y,expected", [(.25, IntersectionKind.CROSS), (-.25, IntersectionKind.DISJOINT)])
def test_public_bezier_query_classifies_algebraic_roots_before_sampling(monkeypatch, y, expected):
    model = GeometryModel()
    face = _face(model)
    start, control, end = model.add_points(((.5, y, .25), (1., y, 1.), (1.5, y, .75)))
    edge = model.handle("edge", model.add_spline(start, (control,), end))
    monkeypatch.setattr(query_engine, "_support_trim_loops",
                        lambda *_args: pytest.fail("a finite Bezier reached sampled trim"))
    with experimental_trim_membership():
        forward = query_intersection(model, edge, face)
        reverse = query_intersection(model, face, edge)
    assert forward.kind is reverse.kind is expected, forward.diagnostics
    assert forward.certificate == reverse.certificate
    assert forward.certificate.complete
    assert forward.certificate.algorithm == "r4_certified_bezier_cylinder_trim"
    if expected is IntersectionKind.CROSS:
        component, = forward.components
        t = math.sqrt(15)/4 - .5
        assert component.first_parameter == pytest.approx((t,))
        assert component.witnesses[0] == pytest.approx((.5+t, y, .25+1.5*t-t*t))
        assert component.witnesses == reverse.components[0].witnesses


def test_public_bezier_budget_refusal_contains_no_partial_roots_in_either_order():
    model = GeometryModel()
    face = _face(model)
    start, control, end = model.add_points(((.5, .25, .25), (1., .25, 1.), (1.5, .25, .75)))
    edge = model.handle("edge", model.add_spline(start, (control,), end))
    document = to_dict(model)
    policy = IntersectionQualificationPolicy(max_boxes_per_pair=1)
    with experimental_trim_membership():
        results = (query_intersection(model, edge, face, qualification=policy),
                   query_intersection(model, face, edge, qualification=policy))
    for result in results:
        assert result.kind is IntersectionKind.UNCLASSIFIED
        assert not result.certificate.complete and not result.components
        assert "curve/face root budget is exhausted" in result.diagnostics[0]
    assert results[0].certificate == results[1].certificate
    assert to_dict(model) == document


@pytest.mark.parametrize("y,expected", [(.25, IntersectionKind.CROSS), (-.25, IntersectionKind.DISJOINT)])
@pytest.mark.parametrize("reverse_domain", [False, True])
def test_retained_conic_query_after_reload(monkeypatch, y, expected, reverse_domain):
    model = GeometryModel()
    face_id = _face(model).id
    domain = (F(0), F(1, 2))
    span = RationalConicSpan((F(1, 2), F(y), F(1, 2)), (0, 0, F(-1, 4)), (1, 0, 0),
                            domain[::-1] if reverse_domain else domain)
    start, end = model.add_points([span.exact_point(t) for t in (0, 1)])
    edge_id = model.add_curve(start, end, span)
    document = to_dict(model)
    model = from_dict(document)
    edge, face = model.handle("edge", edge_id), model.handle("face", face_id)
    monkeypatch.setattr(query_engine, "_support_trim_loops",
                        lambda *_args: pytest.fail("a retained conic reached sampled trim"))
    with experimental_trim_membership():
        forward = query_intersection(model, edge, face)
        reverse = query_intersection(model, face, edge)
    assert forward.kind is reverse.kind is expected, forward.diagnostics
    assert forward.certificate == reverse.certificate
    assert forward.certificate.complete
    assert forward.certificate.algorithm == "r4_certified_rational_conic_cylinder_trim"
    if expected is IntersectionKind.CROSS:
        component, = forward.components
        x = math.sqrt(15)/4
        q = x - .5
        station = q/(1 + math.sqrt(1-q*q))
        t = 1-2*station if reverse_domain else 2*station
        z = .5-(1-station*station)/(4*(1+station*station))
        assert component.first_parameter == pytest.approx((t,))
        assert component.witnesses[0] == pytest.approx((x, y, z))
        assert component.witnesses == reverse.components[0].witnesses
    assert to_dict(model) == document


@pytest.mark.parametrize("reverse_arc", [False, True])
def test_public_major_arc_has_two_roots_with_native_curve_parameters(monkeypatch, reverse_arc):
    model = GeometryModel()
    face = _face(model)
    points = ((.25, .25, .5), (1.25, .25, .5), (.75, .25, 1.))
    edge = model.handle("edge", model.add_arc(*model.add_points(points[::-1] if reverse_arc else points)))
    monkeypatch.setattr(query_engine, "_support_trim_loops",
                        lambda *_args: pytest.fail("an authored arc reached sampled trim"))
    with experimental_trim_membership():
        forward = query_intersection(model, edge, face)
        reverse = query_intersection(model, face, edge)
    assert forward.kind is reverse.kind is IntersectionKind.CROSS, forward.diagnostics
    assert forward.certificate == reverse.certificate
    assert forward.certificate.complete
    x = math.sqrt(15)/4
    angle = math.acos(2*(.75-x))
    phases = (angle, 2*math.pi-angle)
    stations = tuple(phase/(1.5*math.pi) for phase in phases)
    points = tuple((x, .25, .5-.5*math.sin(phase)) for phase in phases)
    if reverse_arc:
        stations, points = tuple(1-t for t in stations[::-1]), points[::-1]
    assert len(forward.components) == len(reverse.components) == 2
    for first, second, station, point in zip(forward.components, reverse.components, stations, points, strict=True):
        assert first.first_parameter == pytest.approx((station,))
        assert first.witnesses[0] == pytest.approx(point)
        assert first.witnesses == second.witnesses


def test_arc_on_support_reports_its_finite_overlap_without_sampling(monkeypatch):
    model = GeometryModel()
    face = _face(model)
    points = ((1, 0, .5), (0, 1, .5), (-1, 0, .5))
    edge = model.handle("edge", model.add_arc(*model.add_points(points)))
    monkeypatch.setattr(query_engine, "_support_trim_loops",
                        lambda *_args: pytest.fail("a coincident authored arc reached sampled trim"))
    with experimental_trim_membership():
        result = query_intersection(model, edge, face)
    assert result.kind is IntersectionKind.OVERLAP_CURVE and result.certificate.complete
    component, = result.components
    assert component.first_parameter_range.start==0
    assert component.first_parameter_range.end==pytest.approx(math.atan2(3,4)/math.pi)


@pytest.mark.parametrize("family",["line","line_range","spline","arc","conic","major_arc"])
@pytest.mark.parametrize("reversed_source",[False,True])
def test_common_support_intervals_exclude_the_hole_after_reload(family, reversed_source, monkeypatch):
    model,face_id = _holed_cylinder()
    first_angle,last_angle = math.atan2(25,60),math.atan2(60,25)
    if family=="line":
        points = ((39,52,.25),(39,52,1.75))
        build = lambda vertices: model.add_line(*vertices)
        expected = ((0,1/6),(5/6,1))
    elif family=="line_range":
        bounds = (F(1,6),F(5,6))
        line = LineRange((39,52,0),(39,52,2),bounds[::-1] if reversed_source else bounds)
        points = (line.exact_point(int(reversed_source)),line.exact_point(1-int(reversed_source)))
        build = lambda vertices: model.add_curve(*vertices,line)
        expected = ((0,1/8),(7/8,1))
    elif family=="spline":
        points = ((39,52,.25),(39,52,2.25),(39,52,1.75))
        build = lambda vertices: model.add_spline(vertices[0],(vertices[1],),vertices[2])
        expected = ((0,(4-math.sqrt(13.5))/5),((4-math.sqrt(3.5))/5,1))
    elif family=="conic":
        domain = (1,0) if reversed_source else (0,1)
        span = RationalConicSpan((0,0,1),(65,0,0),(0,65,0),domain)
        points = ((65,0,1),(0,65,1))
        build = lambda vertices: model.add_curve(*vertices,span)
        expected = ((0,1/5),(2/3,1))
    elif family=="major_arc":
        points = ((-63,-16,1),(65,0,1),(0,65,1))
        build = lambda vertices: model.add_arc(*vertices)
        start = math.atan2(-16,-63)
        sweep = math.pi/2-start
        expected = ((-start/sweep,(first_angle-start)/sweep),((last_angle-start)/sweep,1))
    else:
        points = ((65,0,1),(39,52,1),(0,65,1))
        build = lambda vertices: model.add_arc(*vertices)
        expected = ((0,first_angle/(math.pi/2)),(last_angle/(math.pi/2),1))
    if reversed_source:
        points = points[::-1]
        expected = tuple((1-hi,1-lo) for lo,hi in reversed(expected))
    edge_id = build(model.add_points(points))
    model = from_dict(to_dict(model))
    edge,face = model.handle("edge",edge_id),model.handle("face",face_id)
    monkeypatch.setattr(query_engine,"_support_trim_loops",
                        lambda *_args: pytest.fail("a coincident source reached sampled trim"))
    with experimental_trim_membership():
        forward = query_intersection(model,edge,face)
        reverse = query_intersection(model,face,edge)
    assert forward.kind is reverse.kind is IntersectionKind.OVERLAP_CURVE,forward.diagnostics
    assert forward.certificate==reverse.certificate and forward.certificate.complete
    assert len(forward.components)==len(reverse.components)==2
    for item,swapped,want in zip(forward.components,reverse.components,expected,strict=True):
        assert item.first_parameter_range==swapped.second_parameter_range
        assert (item.first_parameter_range.start,item.first_parameter_range.end)==pytest.approx(want)
        assert item.witnesses==swapped.witnesses
        assert not item.curve_traces


def test_coincident_axial_spline_can_touch_a_single_hole_cap_station():
    model,face_id = _holed_cylinder()
    # z(t) = 1/2 + (t-1/4)^2 has one double root on the hole's lower cap.
    a,b,c = model.add_points(((39,52,.5625),(39,52,.3125),(39,52,1.0625)))
    edge = model.handle("edge",model.add_spline(a,(b,),c))
    face = model.handle("face",face_id)
    with experimental_trim_membership():
        result = query_intersection(model,edge,face)
    assert result.kind is IntersectionKind.TOUCH_POINT,result.diagnostics
    component, = result.components
    assert component.first_parameter==(.25,)
    assert component.witnesses==((39.,52.,.5),)


@pytest.mark.parametrize("height",[0,.5])
def test_coincident_arc_partly_follows_a_closed_trim_cap(height):
    model,face_id = _holed_cylinder()
    points = ((60,-25,height),(39,52,height),(-25,60,height))
    edge = model.handle("edge",model.add_arc(*model.add_points(points)))
    face = model.handle("face",face_id)
    offset = math.atan2(25,60)
    sweep = math.pi/2+2*offset
    with experimental_trim_membership():
        forward = query_intersection(model,edge,face)
        reverse = query_intersection(model,face,edge)
    assert forward.kind is reverse.kind is IntersectionKind.OVERLAP_CURVE,forward.diagnostics
    assert forward.certificate==reverse.certificate and forward.certificate.complete
    part, = forward.components
    swapped, = reverse.components
    assert part.first_parameter_range==swapped.second_parameter_range
    assert (part.first_parameter_range.start,part.first_parameter_range.end)==pytest.approx(
        (offset/sweep,(offset+math.pi/2)/sweep))


def _reloaded_curve_query(curve, *, qualification=None):
    model,face_id = _holed_cylinder()
    evaluate = curve.exact_point if type(curve) is NurbsCurve else curve.evaluate
    vertices = model.add_points([tuple(map(float,evaluate(t))) for t in (0,1)])
    edge_id = model.add_curve(*vertices,curve)
    model = from_dict(to_dict(model))
    operands = model.handle("edge",edge_id),model.handle("face",face_id)
    with experimental_trim_membership():
        first = query_intersection(model,*operands,qualification=qualification)
        second = query_intersection(model,*operands[::-1],qualification=qualification)
    assert first.kind is second.kind and first.certificate==second.certificate
    for component,swapped in zip(first.components,second.components,strict=True):
        assert component.witnesses==swapped.witnesses
        assert component.first_parameter==swapped.second_parameter
        assert component.first_parameter_range==swapped.second_parameter_range
    return first


@pytest.mark.parametrize("tangent",[False,True])
@pytest.mark.parametrize("domain",[(0.,1.),(.875,.25)])
def test_nurbs_interior_knot_uses_the_two_source_side_signs(tangent, domain):
    x = (60,48,39,48,62) if tangent else (20,30,39,50,60)
    curve = NurbsCurve(2,(0,0,0,.5,.5,1,1,1),tuple((value,52,.25) for value in x),(1,2,3,4,5),domain)
    expected_t = (.5-domain[0])/(domain[1]-domain[0])
    result = _reloaded_curve_query(curve)
    assert result.kind is (IntersectionKind.TANGENT if tangent else IntersectionKind.CROSS),result.diagnostics
    component, = result.components
    assert component.first_parameter==pytest.approx((expected_t,))
    assert component.witnesses==((39.,52.,.25),)


def test_nurbs_coincidence_through_hole_keeps_the_knot_as_a_trim_endpoint():
    points = tuple((39,52,z) for z in (.25,.375,.5,1.125,1.75))
    curve = NurbsCurve(2,(0,0,0,.5,.5,1,1,1),points)
    result = _reloaded_curve_query(curve)
    assert result.kind is IntersectionKind.OVERLAP_CURVE,result.diagnostics
    before,after = (component.first_parameter_range for component in result.components)
    assert (before.start,before.end,after.start,after.end)==pytest.approx((0,.5,.9,1))


@pytest.mark.parametrize("x,weights,expected_t", [((20,39,58),(1,2,1),.5),
                                                   (tuple(range(28,50,3)),None,11/21)])
def test_nurbs_finite_root_inside_a_homogeneous_span(x, weights, expected_t):
    knots = (0,)*len(x)+(1,)*len(x)
    curve = NurbsCurve(len(x)-1,knots,tuple((value,52,.25) for value in x),weights)
    result = _reloaded_curve_query(curve)
    assert result.kind is IntersectionKind.CROSS,result.diagnostics
    component, = result.components
    assert component.first_parameter==pytest.approx((expected_t,))
    assert component.witnesses[0]==pytest.approx((39,52,.25))


def test_nurbs_adjacent_coincident_spans_merge_only_at_their_shared_knot():
    points = ((39,52,.125),(39,52,.25),(39,52,.375))
    curve = NurbsCurve(1,(0,0,.25,1,1),points,(1,2,3))
    result = _reloaded_curve_query(curve)
    assert result.kind is IntersectionKind.CONTAINED,result.diagnostics
    contact, = result.components
    assert (contact.first_parameter_range.start,contact.first_parameter_range.end)==(0,1)
    assert contact.witnesses==(points[0],points[-1])


def test_nurbs_can_report_separate_overlap_and_finite_root_without_repeating_the_knot():
    points = ((39,52,.25),(39,52,.375),(50,52,.375),(20,52,.4375),(12,52,.4375))
    curve = NurbsCurve(1,(0,0,.25,.5,.75,1,1),points)
    result = _reloaded_curve_query(curve)
    assert result.kind is IntersectionKind.OVERLAP_CURVE,result.diagnostics
    overlap,crossing = result.components
    assert (overlap.first_parameter_range.start,overlap.first_parameter_range.end)==(0,.25)
    assert crossing.first_parameter==pytest.approx((71/120,))
    assert crossing.witnesses[0][:2]==(39.,52.)
    for policy in (IntersectionQualificationPolicy(max_components=1),
                   IntersectionQualificationPolicy(max_boxes_per_pair=1)):
        refusal = _reloaded_curve_query(curve,qualification=policy)
        assert refusal.kind is IntersectionKind.UNCLASSIFIED
        assert not refusal.components and not refusal.certificate.complete


@pytest.mark.parametrize("case",["finite","antipode","tangent","endpoint"])
@pytest.mark.parametrize("reverse",[False,True])
def test_elliptic_finite_cylinder_events_preserve_directed_parameters(case, reverse):
    if case=="finite":
        center,u,v,start,sweep = (39,26,.25),(0,0,.125),(0,52,0),0,1
        angle,kind = math.pi/6,IntersectionKind.CROSS
    elif case=="antipode":
        center,u,v,start,sweep = (39,52,.25),(0,0,.125),(0,1,0),2.5,1.25
        angle,kind = math.pi,IntersectionKind.CROSS
    else:
        center,u,v,start,sweep = (39,53,.25),(0,-1,0),(0,0,.125),-.5,1
        angle,kind = 0,IntersectionKind.TANGENT
        if case=="endpoint":
            sweep,kind = .5,IntersectionKind.TOUCH_POINT
    if reverse:
        start,sweep = start+sweep,-sweep
    curve = EllipticArc(center,u,v,start,sweep)
    parameter = (angle-start)/sweep
    result = _reloaded_curve_query(curve)
    assert result.kind is kind,result.diagnostics
    contact, = result.components
    assert contact.first_parameter==pytest.approx((parameter,))
    assert contact.witnesses[0]==pytest.approx(curve.evaluate(parameter))


@pytest.mark.parametrize("case",["hole","axial","seam","hole_cap"])
@pytest.mark.parametrize("reverse",[False,True])
def test_coincident_elliptic_curve_clips_in_its_stored_angular_domain(case, reverse):
    start,sweep = 0,1.625
    center,u,v = (0,0,1),(65,0,0),(0,65,0)
    enter,leave = math.atan2(25,60),math.atan2(60,25)
    end = math.pi/2
    if case=="axial":
        v = (0,65,1)
        leave = math.pi/6
    elif case=="seam":
        start,sweep = -1,2.25
        center,u,v = (0,0,.25),(39,52,0),(-52,39,0)
        phase = math.atan2(52,39)
        expected = ((-phase,math.pi/2-phase),)
    elif case=="hole_cap":
        center = (0,0,.5)
    if case!="seam":
        expected = ((0,end),) if case=="hole_cap" else ((0,enter),(leave,end))
    expected = tuple(((a-start)/sweep,(b-start)/sweep) for a,b in expected)
    if reverse:
        start,sweep = start+sweep,-sweep
        expected = tuple((1-b,1-a) for a,b in reversed(expected))
    curve = EllipticArc(center,u,v,start,sweep)
    result = _reloaded_curve_query(curve)
    assert result.kind is IntersectionKind.OVERLAP_CURVE,result.diagnostics
    assert len(result.components)==len(expected)
    for component,(a,b) in zip(result.components,expected,strict=True):
        limits = component.first_parameter_range
        assert (limits.start,limits.end)==pytest.approx((a,b))
        assert not component.curve_traces
    if len(expected)>1:
        limited = _reloaded_curve_query(curve,qualification=IntersectionQualificationPolicy(max_components=1))
        assert limited.kind is IntersectionKind.UNCLASSIFIED and not limited.components


def test_coincident_elliptic_curve_keeps_distinct_visits_across_a_turn():
    start,sweep = .2,6.15
    curve = EllipticArc((0,0,.25),(65,0,0),(0,65,0),start,sweep)
    result = _reloaded_curve_query(curve)
    assert result.kind is IntersectionKind.OVERLAP_CURVE,result.diagnostics
    first,second = (component.first_parameter_range for component in result.components)
    assert (first.start,first.end,second.start,second.end)==pytest.approx(
        (0,(math.pi/2-start)/sweep,(math.tau-start)/sweep,1))


@pytest.mark.parametrize("height,kind",[(.25,IntersectionKind.CONTAINED),(1,IntersectionKind.DISJOINT)])
def test_short_elliptic_source_inside_one_trim_event_cell(height, kind):
    curve = EllipticArc((0,0,height),(65,0,0),(0,65,0),.5,.125)
    result = _reloaded_curve_query(curve)
    assert result.kind is kind,result.diagnostics
    if kind is IntersectionKind.CONTAINED:
        contact, = result.components
        assert (contact.first_parameter_range.start,contact.first_parameter_range.end)==(0,1)
    else:
        assert not result.components


def test_coincident_arc_in_exterior_cap_band_refuses_without_overlap():
    model,face_id = _holed_cylinder()
    height = -2.**-40
    points = ((65,0,height),(39,52,height),(0,65,height))
    edge = model.handle("edge",model.add_arc(*model.add_points(points)))
    face = model.handle("face",face_id)
    with experimental_trim_membership():
        forward = query_intersection(model,edge,face)
        reverse = query_intersection(model,face,edge)
    assert forward.kind is reverse.kind is IntersectionKind.UNCLASSIFIED
    assert not forward.components and not reverse.components
    assert forward.certificate==reverse.certificate and not forward.certificate.complete
    assert any("no common authored and projected material verdict" in text for text in forward.diagnostics)


def test_coincident_interval_budget_refuses_without_partial_output():
    model,face_id = _holed_cylinder()
    edge = _line(model,(39,52,.25),(39,52,1.75))
    face = model.handle("face",face_id)
    policy = IntersectionQualificationPolicy(max_components=1)
    document = to_dict(model)
    with experimental_trim_membership():
        first = query_intersection(model,edge,face,qualification=policy)
        reverse = query_intersection(model,face,edge,qualification=policy)
    assert first.kind is reverse.kind is IntersectionKind.UNCLASSIFIED
    assert not first.components and not reverse.components
    assert first.certificate==reverse.certificate and not first.certificate.complete
    assert to_dict(model)==document


def test_common_support_intervals_use_a_reloaded_notched_boundary():
    from anygeometry.batch_intersections import apply_intersections, plan_intersections
    from anygeometry.entities import EntityRef
    from anygeometry.r4_trim_membership import OrthogonalCylinderTrim, certificate_for

    model,face = _holed_cylinder()
    plate = model.add_plate(model.add_points([(-80,-80,1),(80,-80,1),(80,80,1),(-80,80,1)]))
    with experimental_angular_patch(), experimental_trim_membership():
        apply_intersections(model,plan_intersections(model,(plate,face),policy="connect"),policy="connect")
        model = from_dict(to_dict(model))
        lower, = [ref.id for ref in model.resolve_ref(EntityRef("face",face))
                  if certificate_for(model,ref.id).heights[0]==0]
        assert type(certificate_for(model,lower)) is OrthogonalCylinderTrim
        line = _line(model,(39,52,.25),(39,52,.75))
        arc = model.handle("edge",model.add_arc(*model.add_points(((65,0,.75),(39,52,.75),(0,65,.75)))))
        first = query_intersection(model,line,model.handle("face",lower))
        second = query_intersection(model,arc,model.handle("face",lower))
    assert first.kind is second.kind is IntersectionKind.OVERLAP_CURVE
    assert first.certificate.complete and second.certificate.complete
    line_component, = first.components
    assert (line_component.first_parameter_range.start,line_component.first_parameter_range.end)==(0,.5)
    assert len(second.components)==2
    begin,end = (component.first_parameter_range for component in second.components)
    assert (begin.start,begin.end,end.start,end.end)==pytest.approx((0,math.atan2(25,60)/(math.pi/2),
                                                                    math.atan2(60,25)/(math.pi/2),1))


def test_sampled_pair_with_admitted_trim_refuses_before_marching(monkeypatch):
    model = GeometryModel()
    first = _face(model)
    ruled = RuledSurface(((.6, .1, .1), (1.4, .4, .2)), ((.6, .1, .9), (1.4, .4, .8)))
    corners = tuple(model.add_point(*ruled.evaluate(u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)))
    second = model.handle("face", model.add_face(model.add_polyline(corners, close=True), surface=ruled))
    monkeypatch.setattr(query_engine, "_surface_grid",
                        lambda *_args: pytest.fail("an admitted refusal reached surface sampling"))
    with experimental_trim_membership():
        first_result = query_intersection(model, first, second)
        reverse_result = query_intersection(model, second, first)
    assert first_result.kind is reverse_result.kind is IntersectionKind.UNCLASSIFIED
    assert not first_result.certificate.complete and not reverse_result.certificate.complete
    assert first_result.diagnostics == reverse_result.diagnostics == (
        "r4_face_pair_midpoint_has_no_certified_branch_and_lift",
    )


def test_r4_world_area_of_both_holed_cylinder_loops_uses_source_lift(monkeypatch):
    from math import atan2, pi
    from anygeometry import material_arrangement, surfaces
    from anygeometry.material_arrangement import MaterialDomain

    model,face = _holed_cylinder()

    def forbidden(*_args):
        pytest.fail("authored holed cylinder area reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbidden)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbidden)
    with experimental_angular_patch(),experimental_trim_membership():
        domain = MaterialDomain.from_model(model,face)
        signed = tuple(domain.world_area_loop(loop,1e-10) for loop in domain.boundaries)
    inner_angle = atan2(60,25)-atan2(25,60)
    assert signed == pytest.approx((65*pi,-65*inner_angle),abs=1e-10,rel=0)
