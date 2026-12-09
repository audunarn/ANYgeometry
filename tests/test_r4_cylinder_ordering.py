from dataclasses import replace
from fractions import Fraction as F
from math import atan2, inf, nextafter, pi, tau

import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, from_dict, plan_intersections, to_dict
from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_cylinder_ordering import Endpoint, PartialCapIncidenceRefusal, compare_endpoints
from anygeometry.r4_generated_event import axis_normal_source, clip_axis_normal_cap
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership
from anygeometry.tolerance import DEFAULT_TOLERANCE_POLICY, TolerancePolicy


def _sector(*, reverse=False, sweep_sign=1, height_sign=1, seam=False, full_turn=False,
            containing_patch=False, native_end_offsets=(0, 0), tolerance=DEFAULT_TOLERANCE_POLICY):
    model = GeometryModel(tolerance=tolerance)
    xy = ((4, -3), (5, 0), (4, 3)) if seam else ((5, 0), (4, 3), (0, 5))
    a, b, c, d, e, f = model.add_points([(x, y, z) for z in (0, 2) for x, y in xy])
    loop = tuple(OrientedEdge(edge, forward) for edge, forward in (
        (model.add_arc(a, b, c), True), (model.add_line(c, f), True),
        (model.add_arc(d, e, f), False), (model.add_line(a, d), False),
    ))
    if reverse:
        loop = tuple(OrientedEdge(use.edge, not use.forward) for use in reversed(loop))
    start, stop = (-atan2(3, 4), atan2(3, 4)) if seam else (0, pi/2)
    if containing_patch:
        start, stop = start-.05, stop+.05
    first_offset, last_offset = native_end_offsets
    start, stop = start+first_offset, stop-last_offset
    if sweep_sign < 0:
        start, stop = stop, start
    sweep = sweep_sign*tau if full_turn else stop-start
    origin = (0, 0, 0 if height_sign > 0 else 2)
    surface = Cylinder(origin, (0, 0, 1), (1, 0, 0), 5, 2*height_sign, start, sweep)
    return model, model.add_face_from_loop(loop, surface=surface)


@pytest.mark.parametrize("reverse,sweep_sign,height_sign", [(False, 1, 1), (True, -1, 1), (False, 1, -1)])
def test_normal_arrangement_uses_certified_half_edges(reverse, sweep_sign, height_sign, monkeypatch):
    model, face_id = _sector(reverse=reverse, sweep_sign=sweep_sign, height_sign=height_sign)
    revision = model.revision

    def float_order(*args):
        pytest.fail("admitted cylinder half-edge used a float tangent or curvature")

    monkeypatch.setattr(MaterialDomain, "tangent", float_order)
    monkeypatch.setattr(MaterialDomain, "curvature", float_order)
    with experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        arranged = arrange_material(domain, (), tolerance=1e-6, area_tolerance=1e-8)
        assert len(arranged.paths) == 4
        assert len(arranged.cells) == 1
        assert arranged.area == pytest.approx(1)
        assert coverage["decision:ordered_cylinder_vertex"] == 4
        assert coverage["admitted:authored_cylinder_cycles"] == 1
    assert model.revision == revision


def test_authored_cylinder_certifies_area_before_rounding(monkeypatch):
    model, face_id = _sector()

    def sampled_area(*args):
        pytest.fail("authored cylinder area fell through to numerical integration")

    monkeypatch.setattr(MaterialDomain, "area_loop", sampled_area)
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        # The stored sweep is the binary64 pi/2. The authored endpoint is
        # the exact north ray, so the native area is slightly above one.
        assert arrange_material(domain, (), tolerance=1.0).area == 1.0
        with pytest.raises(TrimMembershipRefusal, match="cycle_cover"):
            arrange_material(domain, (), tolerance=nextafter(1.0, inf))


def test_seam_crossing_minor_sector_uses_one_lift():
    model, face_id = _sector(seam=True)
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        cap = domain.boundaries[0][0].curve
        assert domain.uv(cap, 0) == pytest.approx((0, 0), abs=2e-15)
        assert domain.uv(cap, 1) == pytest.approx((1, 0), abs=2e-15)
        line = LinePath((5, 0, 0), (5, 0, 2))
        assert domain.uv(line, .5) == pytest.approx((.5, .5))
        assert len(arrange_material(domain, (), tolerance=1e-6, area_tolerance=1e-8).cells) == 1


def test_sub_float_window_rays_are_ordered_by_exact_determinant():
    model, face_id = _sector()
    with experimental_trim_membership():
        ordering = MaterialDomain.from_model(model, face_id)._r4_cylinder_ordering()
        point = (5, 0, 1)
        constant = Endpoint(ordering, LinePath(point, (5, 1, 1)), F(0), 1)
        upward = Endpoint(ordering, LinePath(point, (5, 1, 1+F(1, 2**60))), F(0), 1)
        arc = EllipticArc((0, 0, 1), (5, 0, 0), (0, 5, 0), 0, .5)
        # At a nonzero rational phase its tangent is enclosed, and strictly
        # horizontal in the cylinder chart because its second coordinate is constant.
        interval_ray = Endpoint(ordering, arc, F(1, 4), 1)
        assert compare_endpoints(constant, upward) == -1
        assert compare_endpoints(upward, constant) == 1
        assert compare_endpoints(interval_ray, upward) == -1


def test_exact_tangent_curvature_order_and_unresolved_ties():
    model, face_id = _sector()
    with experimental_trim_membership() as coverage:
        ordering = MaterialDomain.from_model(model, face_id)._r4_cylinder_ordering()
        a = Endpoint(ordering, BezierPath(((5, 0, 1), (5, 1, 1), (5, 2, 0))), F(0), 1)
        b = Endpoint(ordering, BezierPath(((5, 0, 1), (5, 2, 1), (5, 4, 2))), F(0), 1)
        assert compare_endpoints(a, b) == -1
        assert compare_endpoints(b, a) == 1
        assert coverage["decision:curvature_tie_separated"] == 2
        with pytest.raises(TrimMembershipRefusal, match="outgoing_order"):
            compare_endpoints(a, a)
        cusp = Endpoint(ordering, BezierPath(((5, 0, 1), (5, 0, 1), (5, 1, 1))), F(0), 1)
        with pytest.raises(TrimMembershipRefusal, match="outgoing_order"):
            compare_endpoints(cusp, a)


@pytest.mark.parametrize("seam",[False,True])
@pytest.mark.parametrize("reverse",[False,True])
@pytest.mark.parametrize("sweep_sign",[1,-1])
def test_full_turn_authored_sector_uses_one_continuous_chart_after_reload(seam, reverse, sweep_sign, monkeypatch):
    def legacy_uv(*args, **kwargs):
        pytest.fail("the active full-turn trim fell through to rounded chart inversion")

    monkeypatch.setattr(GeometryModel,"_builtin_local_uv_many",legacy_uv)
    with experimental_trim_membership(), experimental_angular_patch():
        offset = atan2(3,4)
        offsets = (offset,offset) if seam else (0,pi/2)
        model, face_id = _sector(seam=seam,full_turn=True,reverse=reverse,sweep_sign=sweep_sign,
                                 native_end_offsets=offsets)
        document = to_dict(model)
        model = from_dict(document)
        assert not model.validate_topology()
        domain = MaterialDomain.from_model(model, face_id)
        width = 2*offset if seam else pi/2
        arrangement = arrange_material(domain, (), tolerance=1e-6)
        cell, = arrangement.cells
        assert len(cell.outer)==4 and not cell.holes
        assert arrangement.area==pytest.approx(width/tau)
        assert model.face_contains_uv(face_id,(.01,.5)) is (sweep_sign>0 or seam)
        assert model.face_contains_uv(face_id,(.99,.5)) is (sweep_sign<0 or seam)
        assert not model.face_contains_uv(face_id,(.5,.5))
        start, end = ((4,-3),(4,3)) if seam else ((5,0),(0,5))
        ruling0 = LinePath((*start,0),(*start,2))
        ruling1 = LinePath((*end,0),(*end,2))
        first = domain.uv(ruling0,.5)
        last = domain.uv(ruling1,.5)
        assert first[1]==last[1]==.5
        assert (last[0]-first[0])*sweep_sign==pytest.approx(width/tau)
        if seam:
            assert first[0]*last[0]<0
        assert to_dict(model)==document


def test_full_turn_topology_preserves_the_model_loop_area_tolerance():
    offset = atan2(3,4)
    with experimental_trim_membership(), experimental_angular_patch():
        with pytest.raises(GeometryError,match="periodic loop area is below or overlaps the tolerance"):
            _sector(seam=True,full_turn=True,native_end_offsets=(offset,offset),
                    tolerance=TolerancePolicy(area=.3))


def test_unbound_split_refuses_atomically():

    model, face_id = _sector()
    revision = model.revision
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        trace = ArrangementPath(LinePath((3, 4, -1), (3, 4, 3)))
        with pytest.raises(TrimMembershipRefusal, match="junction_incidence"):
            arrange_material(domain, (trace,), tolerance=1e-6)
        with pytest.raises(GeometryError, match="predicate budget exhausted"):
            arrange_material(domain, (), tolerance=1e-6, max_predicates=1)
        with pytest.raises(GeometryError, match="cancelled"):
            arrange_material(domain, (), tolerance=1e-6, cancellation_check=lambda: True)
    assert model.revision == revision


def _plate(model, height):
    return model.add_plate(model.add_points(((-8, -8, height), (8, -8, height),
                                             (8, 8, height), (-8, 8, height))))


def _bound_trace(model, plate, cylinder, tolerance, *, reverse=False):
    plane = MaterialDomain.from_model(model, plate)
    source = axis_normal_source(plane.support, cylinder.support)
    curve, event = clip_axis_normal_cap(plane, cylinder, source, tolerance, lambda: None)
    if reverse:
        event = event.reversed()
        curve = event.curve
    return ArrangementPath(curve, owners=(plate, cylinder.face_id), event=event)


@pytest.mark.parametrize("reverse", [False, True])
def test_generated_cap_records_drive_normal_splits_and_cycles(reverse, monkeypatch):
    model, face_id = _sector(reverse=reverse, sweep_sign=-1 if reverse else 1, seam=True, containing_patch=True)
    low, high = _plate(model, .5), _plate(model, 1.25)
    revision = model.revision

    def rounded_decision(*args, **kwargs):
        pytest.fail("admitted generated cap fell through to rounded clipping or tangent ordering")

    monkeypatch.setattr(MaterialDomain, "uv", rounded_decision)
    monkeypatch.setattr(MaterialDomain, "tangent", rounded_decision)
    with experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        traces = (_bound_trace(model, high, domain, 1e-6, reverse=reverse),
                  _bound_trace(model, low, domain, 1e-6))
        result = arrange_material(domain, traces, tolerance=1e-6)
        assert result.area == pytest.approx(2*atan2(3, 4)/abs(domain.support.sweep_angle))
        assert len(result.cells) == 3
        assert len(result.paths) == 10
        assert tuple(path.event for path in result.paths if path.event is not None) == tuple(path.event for path in traces)
        heights, travels = [], []
        for cell in result.cells:
            assert len(cell.outer) == 4 and not cell.holes
            elevations = set()
            for index, forward in cell.outer:
                path = result.paths[index]
                elevations.update(path.curve.evaluate(float(t))[2] for t in (0, 1))
                if path.event is not None:
                    travels.append((path.event.height, forward))
            heights.append(tuple(sorted(elevations)))
        assert sorted(heights) == [(0, .5), (.5, 1.25), (1.25, 2)]
        assert sorted(travels) == [(F(1, 2), False), (F(1, 2), True), (F(5, 4), False), (F(5, 4), True)]
        assert coverage["admitted:generated_cylinder_embedding"] == 1
        assert coverage["decision:ordered_cylinder_vertex"] == 8
    assert model.revision == revision


@pytest.mark.parametrize("sweep_sign",[1,-1])
def test_transverse_cut_across_the_full_turn_seam_persists_its_source_arc(sweep_sign):
    from anygeometry import apply_intersections, query_intersection
    from anygeometry.entities import EntityRef
    from anygeometry.predicates import IntersectionKind

    offset = atan2(3,4)
    with experimental_angular_patch(), experimental_trim_membership():
        model,cylinder = _sector(seam=True,full_turn=True,sweep_sign=sweep_sign,
                                native_end_offsets=(offset,offset))
        plate = _plate(model,1)
        first,second = model.handle("face",cylinder),model.handle("face",plate)
        forward = query_intersection(model,first,second)
        reverse = query_intersection(model,second,first)
        assert forward.kind is reverse.kind is IntersectionKind.CROSS,forward.diagnostics
        component, = forward.components
        back, = reverse.components
        event = component.cap_event
        assert event==back.cap_event
        assert abs(event.curve.sweep_angle)==pytest.approx(2*offset)
        for endpoint in event.endpoints:
            assert 0 < endpoint.source_parameter.lo <= endpoint.source_parameter.hi < 1
        assert tuple(sorted(float(endpoint.source_parameter.lo) for endpoint in event.endpoints))==pytest.approx(
            (offset/tau,1-offset/tau))
        plan = plan_intersections(model,(cylinder,plate),policy="connect")
        apply_intersections(model,plan,policy="connect")
        saved = to_dict(model)
        model = from_dict(saved)
        assert not model.validate_topology()
        children = model.resolve_ref(EntityRef("face",cylinder))
        assert len(children)==2
        loops = [{use.edge for use in model.faces[child.id].loop} for child in children]
        cap, = loops[0]&loops[1]
        assert {tuple(model.vertex_position(vertex)) for vertex in (model.edges[cap].start,model.edges[cap].end)}=={
            (4.,-3.,1.),(4.,3.,1.)}
        assert all(abs(model.faces[child.id].surface.sweep_angle)==pytest.approx(2*offset) for child in children)
        assert to_dict(model)==saved


def test_rounded_substitution_and_close_exact_nodes_refuse_without_mutation():
    model, face_id = _sector(containing_patch=True)
    first, close = _plate(model, 1), _plate(model, 1 + 2**-22)
    revision = model.revision
    with experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face_id)
        path = _bound_trace(model, first, domain, 1e-6)
        missing = replace(path, curve=replace(path.curve))
        assert missing.curve == path.curve and missing.curve is not path.curve
        with pytest.raises(TrimMembershipRefusal, match="cap_event"):
            arrange_material(domain, (missing,), tolerance=1e-6)
        neighbor = _bound_trace(model, close, domain, 1e-6)
        assert path.event.height != neighbor.event.height
        with pytest.raises(TrimMembershipRefusal, match="distinct exact nodes"):
            arrange_material(domain, (neighbor, path), tolerance=1e-6)
        repeated = arrange_material(domain, (path, path), tolerance=1e-6)
        assert len(repeated.cells) == 2
        assert sum(item.event is not None for item in repeated.paths) == 1
        with pytest.raises(GeometryError, match="cancelled"):
            arrange_material(domain, (path,), tolerance=1e-6, cancellation_check=lambda: True)
    assert model.revision == revision


@pytest.mark.parametrize("native_count, reverse", [(1, False), (1, True), (2, False)])
def test_partial_cap_preserves_unjoined_endpoints_before_mutation(native_count, reverse):
    shift = 2**-34
    model, face_id = _sector(native_end_offsets=(shift if native_count == 2 else 0, shift))
    plate = _plate(model, 1)
    tolerance = model.tolerance.length
    before = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership() as coverage:
        domain = MaterialDomain.from_model(model, face_id)
        trace = _bound_trace(model, plate, domain, tolerance, reverse=reverse)
        ends = tuple(end for end in trace.event.endpoints if end.kind == "native")
        assert len(ends) == native_count
        assert all(end.membership == "Boundary" for end in ends)
        with pytest.raises(PartialCapIncidenceRefusal, match="partial_cap_incidence") as caught:
            arrange_material(domain, (trace,), tolerance=tolerance)
        error = caught.value
        assert error.plane_face_id == plate
        assert error.endpoint_keys == tuple(end.station_key for end in trace.event.endpoints)
        assert tuple(item.native_key for item in error.unjoined) == tuple(end.station_key for end in ends)
        assert all(item.native_key != item.authored_key for item in error.unjoined)
        assert all(0 < item.gap_squared.lo <= item.gap_squared.hi < F(tolerance)**2 for item in error.unjoined)
        assert coverage["refusal:partial_cap_incidence"] == 1
        assert coverage["admitted:generated_cylinder_embedding"] == 0

        plan = plan_intersections(model, (face_id, plate), policy="connect")
        assert plan.revision == model.revision
    assert to_dict(model) == before


@pytest.mark.parametrize("gap", [0., 2**-34])
def test_vertex_storage_round_trip_does_not_itself_weld_ids(gap):
    model = GeometryModel()
    first, second, top_first, top_second = model.add_points(((0, 0, 0), (gap, 0, 0), (0, 0, 1), (gap, 0, 1)))
    left, right = model.add_line(first, top_first), model.add_line(second, top_second)
    assert gap < model.tolerance.length
    restored = from_dict(to_dict(model))
    assert first != second
    assert restored.edges[left].start == first
    assert restored.edges[right].start == second
    assert tuple(restored.vertex_position(first)) == (0, 0, 0)
    assert tuple(restored.vertex_position(second)) == (gap, 0, 0)
