from dataclasses import replace
from fractions import Fraction
from math import atan2, tau

import pytest

from anygeometry import (Cylinder, GeometryError, GeometryModel, apply_imprint, apply_intersections, from_dict, plan_imprint,
                         plan_intersections, query_intersection, to_dict)
from anygeometry import material_arrangement, surfaces
from anygeometry.arrangement_geometry import LinePath, plane_roots
from anygeometry.batch_intersections import _pair_paths, _plan_content
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.exact_predicates import exact, exact_squared_distance
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.predicates import IntersectionKind
from anygeometry.joint_edges import query_joint_edge
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.rational_conic_span import RationalConicSpan
from anygeometry.r4_support_events import R4SupportRefusal
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership


QUARTER = ((5,0), (4,3), (0,5))
NEXT = ((0,5), (-3,4), (-5,0))
ACROSS_CUT = ((4,-3), (5,0), (4,3))


class Sectors:
    def __init__(self):
        self.model = GeometryModel()
        self.vertices = {}
        self.edges = {}

    def face(self, arc, heights=(0, 2), axis=(0,0,1), radial=(1,0,0), origin=(0,0,0), radius=5, reverse=False):
        def vertex(x, y, z):
            key = (x,y,z)
            if key not in self.vertices:
                self.vertices[key] = self.model.add_points((key,))[0]
            return self.vertices[key]
        def use(points):
            if points[::-1] in self.edges:
                return OrientedEdge(self.edges[points[::-1]], False)
            if points not in self.edges:
                add = self.model.add_line if len(points) == 2 else self.model.add_arc
                self.edges[points] = add(*points)
            return OrientedEdge(self.edges[points], True)
        bottom, top = [tuple(vertex(x,y,z) for x,y in arc) for z in heights]
        loop = (use(bottom), use((bottom[-1],top[-1])), use(top[::-1]), use((top[0],bottom[0])))
        if reverse:
            loop = tuple(OrientedEdge(item.edge, not item.forward) for item in reversed(loop))
        # The authored material rectangle can occupy only part of this chart.
        vx, vy = arc[1]
        rx, ry = radial[:2]
        middle = atan2(axis[2]*(rx*vy-ry*vx), rx*vx+ry*vy)
        support = Cylinder(origin, axis, radial, radius, 20, middle-1.4, 2.8)
        return self.model.add_face_from_loop(loop, surface=support)

    def paths(self, a, b, tol=.01):
        domains = tuple(MaterialDomain.from_model(self.model, face) for face in (a,b))
        return _pair_paths(*domains, self.model, tol, lambda: None)


OUTER = ((65,0),(56,33),(0,65))
INNER = ((63,16),(60,25),(39,52))
SHIFTED = ((39,52),(0,65),(-39,52))
SEPARATED = ((-39,52),(-56,33),(-65,0))


@pytest.mark.parametrize("right,first_heights,second_heights,expected",[
    (INNER,(0,4),(1,3),IntersectionKind.CONTAINED),
    (SHIFTED,(0,3),(1,4),IntersectionKind.OVERLAP_REGION),
    (OUTER,(0,4),(0,4),IntersectionKind.COINCIDENT),
    (SEPARATED,(0,4),(1,3),IntersectionKind.DISJOINT),
    (INNER,(0,1),(2,3),IntersectionKind.DISJOINT),
    (INNER,(0,2),(2,4),IntersectionKind.OVERLAP_CURVE),
    (INNER,(0,2),(2+2.**-40,4),IntersectionKind.UNCLASSIFIED),
])
def test_public_coincident_rectangle_uses_exact_extent(right,first_heights,second_heights,expected,monkeypatch):
    fixture = Sectors()
    model = fixture.model
    a = fixture.face(OUTER,first_heights,radius=65)
    b = fixture.face(right,second_heights,radius=65,reverse=right==OUTER)
    for face in (a,b):
        model.add_sheet((face,))
    handles = tuple(model.handle("face",face) for face in (a,b))
    before = to_dict(model)
    loaded = from_dict(before)

    def forbid_snap(*_args):
        pytest.fail("certified coincident rectangle reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        forward = query_intersection(model,*handles)
        reverse = query_intersection(model,*handles[::-1])
        assert forward.kind is reverse.kind is expected
        assert forward.diagnostics==reverse.diagnostics
        assert forward.certificate.algorithm=="r4_certified_coincident_rectangles"
        reloaded = query_intersection(loaded,*(loaded.handle("face",face) for face in (a,b)))
        assert reloaded.kind is expected
        if expected in (IntersectionKind.CONTAINED,IntersectionKind.OVERLAP_REGION,IntersectionKind.COINCIDENT):
            component, = forward.components
            other, = reverse.components
            assert component.witnesses==other.witnesses==reloaded.components[0].witnesses
            rays = (INNER[0],INNER[-1]) if expected is IntersectionKind.CONTAINED else (
                (SHIFTED[0],OUTER[-1]) if expected is IntersectionKind.OVERLAP_REGION else (OUTER[0],OUTER[-1]))
            low = max(first_heights[0],second_heights[0])
            high = min(first_heights[1],second_heights[1])
            assert set(component.witnesses)=={(*ray,h) for ray in rays for h in (low,high)}
            assert component.first_region==other.second_region and component.second_region==other.first_region
            assert len(component.first_region.outer.points)==len(component.second_region.outer.points)==4
            for policy in ("connect","imprint"):
                with pytest.raises(GeometryError,match="positive-area overlap requires an explicit ownership policy"):
                    plan_imprint(model,forward,policy=policy)
                with pytest.raises(GeometryError,match="positive-area overlap requires an explicit ownership policy"):
                    plan_intersections(model,handles,policy=policy)
        elif expected is IntersectionKind.DISJOINT:
            assert forward.certificate.separation_bound>=model.tolerance.length
        elif expected is IntersectionKind.OVERLAP_CURVE:
            component, = forward.components
            assert isinstance(component.analytic_curve,RationalConicSpan)
            assert set(component.witnesses)=={(*INNER[0],2),(*INNER[-1],2)}
            plan = plan_imprint(model,forward,policy="imprint")
            assert plan.operation.value=="face_imprint"
            application = apply_imprint(loaded,plan_imprint(loaded,reloaded,policy="imprint"),policy="imprint")
            joint = application.face_intersection.edge
            assert isinstance(loaded.edges[joint.id].curve,RationalConicSpan)
            assert not loaded.validate_topology()
            assert isinstance(from_dict(to_dict(loaded)).edges[joint.id].curve,RationalConicSpan)
        else:
            assert any("axial separation intersects the pair tolerance" in item for item in forward.diagnostics)
    assert to_dict(model)==before


@pytest.mark.parametrize("point_only",[False,True])
def test_public_coincident_ruling_or_point_matches_source_contact(point_only):
    fixture = Sectors()
    model = fixture.model
    a = fixture.face(INNER,(0,2),radius=65)
    b = fixture.face(SHIFTED,(2 if point_only else 1,4),radius=65)
    for face in (a,b):
        model.add_sheet((face,))
    handles = tuple(model.handle("face",face) for face in (a,b))
    before = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        result = query_intersection(model,*handles)
        assert result.kind is (IntersectionKind.TOUCH_POINT if point_only else IntersectionKind.OVERLAP_CURVE)
        component, = result.components
        assert set(component.witnesses)=={(*INNER[-1],h) for h in ((2,) if point_only else (1,2))}
        assert plan_intersections(model,handles,policy="connect").coincident_contacts
    assert to_dict(model)==before


def test_public_coincident_area_refuses_a_wrapping_native_chart():
    fixture = Sectors()
    model = fixture.model
    a = fixture.face(OUTER,(0,4),radius=65)
    b = fixture.face(INNER,(1,3),radius=65)
    surface = model.faces[b].surface
    handles = tuple(model.handle("face",face) for face in (a,b))
    with experimental_angular_patch(),experimental_trim_membership():
        model.set_face_surface(b,replace(surface,start_angle=.5,sweep_angle=tau))
        before = to_dict(model)
        for order in (handles,handles[::-1]):
            result = query_intersection(model,*order)
            assert result.kind is IntersectionKind.UNCLASSIFIED
            assert any("single bound native angular lift" in diagnostic for diagnostic in result.diagnostics)
        assert to_dict(model)==before


@pytest.mark.parametrize("opposite", (False, True))
def test_normal_dispatch_cross_sheet_ruling_in_relative_frames(opposite):
    fixture = Sectors()
    a = fixture.face(QUARTER)
    b = fixture.face(NEXT, (1,3), axis=(0,0,-1 if opposite else 1), radial=(0,1,0), origin=(0,0,7))
    with experimental_trim_membership() as coverage:
        expected = (LinePath((0.,5.,1.), (0.,5.,2.)),)
        assert fixture.paths(a,b) == fixture.paths(b,a) == expected
        assert coverage["admitted:coincident_rectangle_pair"] == 2


@pytest.mark.parametrize("reverse", (False, True))
def test_same_sheet_shared_ruling_suppressed(reverse):
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(NEXT, reverse=reverse)
    fixture.model.add_sheet((a,b), orientations=(1,-1 if reverse else 1))
    with experimental_trim_membership():
        assert fixture.paths(a,b) == ()


def test_same_sheet_shared_source_ruling_survives_radial_trim_error():
    fixture = Sectors()
    scale = 1+2**-34
    a, b = (fixture.face(tuple((scale*x, scale*y) for x,y in arc)) for arc in (QUARTER, NEXT))
    fixture.model.add_sheet((a,b))
    with experimental_trim_membership():
        first = MaterialDomain.from_model(fixture.model, a)
        assert first._r4_trim_certificate().boundary_error > 0
        assert fixture.paths(a,b) == fixture.paths(b,a) == ()


@pytest.mark.parametrize("scale", (1.0, 1.0 + 2**-34))
def test_same_sheet_corner_in_connected_fan_reuses_after_reload(scale):
    fixture = Sectors()
    first, second = (tuple((scale*x, scale*y) for x, y in arc) for arc in (QUARTER, NEXT))
    faces = tuple(fixture.face(sector, heights) for heights in ((0,2), (2,4)) for sector in (first, second))
    fixture.model.add_sheet(faces)
    with experimental_angular_patch(), experimental_trim_membership():
        restored = from_dict(to_dict(fixture.model))
        before = to_dict(restored)
        for operands in ((faces[0], faces[3]), faces):
            plan = plan_intersections(restored, operands, policy="connect")
            assert not plan.face_contacts and not plan.arrangements
            assert apply_intersections(restored, plan, policy="connect").reused
            assert to_dict(restored) == before


@pytest.mark.parametrize("share_vertex", (True, False))
def test_same_sheet_isolated_corner_refuses_without_a_connected_fan(share_vertex):
    fixture = Sectors()
    a = fixture.face(QUARTER)
    # Connect around the back of the cylinder, leaving two separate
    # neighborhoods at the point under test.
    third = ((-5,0), (-4,-3), (0,-5))
    fourth = ((0,-5), (3,-4), (5,0))
    bridge = (fixture.face(fourth), fixture.face(third), fixture.face(third, (2,4)))
    if not share_vertex:
        del fixture.vertices[0,5,2]
    b = fixture.face(NEXT, (2,4))
    fixture.model.add_sheet((a,*bridge,b))
    with experimental_angular_patch(), experimental_trim_membership():
        before = to_dict(fixture.model)
        message = "connected authored corner" if share_vertex else "exact shared source vertex"
        with pytest.raises(GeometryError, match=message):
            plan_intersections(fixture.model, (a,b), policy="connect")
        assert to_dict(fixture.model) == before


def test_same_sheet_shared_cap_suppressed_and_cross_sheet_arc_reuses_source():
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(QUARTER, (2,4))
    with experimental_trim_membership():
        assert len(fixture.paths(a,b)) == 1
        assert fixture.paths(a,b) == fixture.paths(b,a)
    fixture.model.add_sheet((a,b))
    with experimental_trim_membership():
        assert fixture.paths(a,b) == ()


@pytest.mark.parametrize("point_only", [False, True])
def test_cross_sheet_contact_uses_exact_existing_incidence_after_reload(point_only):
    fixture = Sectors()
    a = fixture.face(QUARTER)
    b = fixture.face(NEXT if point_only else QUARTER, (2,4))
    model = fixture.model
    with experimental_angular_patch(), experimental_trim_membership():
        operands = [model.handle("face", face) for face in (a,b)]
        plan = plan_intersections(model, operands, policy="connect")
        reverse = plan_intersections(model, operands[::-1], policy="connect")
        assert plan.coincident_contacts == reverse.coincident_contacts
        assert len(plan.coincident_contacts) == 1 and not plan.arrangements
        contact = plan.coincident_contacts[0]
        assert contact.kind == ("vertex" if point_only else "edge")
        vertices, edges = set(model.vertices), set(model.edges)
        applied = apply_intersections(model, plan, policy="connect")
        assert set(model.edges) == edges and set(model.vertices) == vertices
        assert tuple(edge.id for edge in applied.joint_edges) == (() if point_only else (contact.source_id,))

        loaded = from_dict(to_dict(model))
        assert contact.incident(loaded)
        if point_only:
            assert {a,b} == {attachment.target_id for attachment in loaded.attachments.values()
                            if attachment.source_kind == "vertex" and attachment.source_id == contact.source_id}
        else:
            assert query_joint_edge(loaded, contact.source_id).declared
        replay = plan_intersections(loaded, [loaded.handle("face", i) for i in (a,b)], policy="connect")
        assert replay.coincident_contacts == plan.coincident_contacts
        assert apply_intersections(loaded, replay, policy="connect").reused


@pytest.mark.parametrize("separate_chart,reload_before",[(False,False),(False,True),(True,False)])
def test_coincident_vertex_binds_equal_native_chart_after_clone_and_reload(separate_chart,reload_before,monkeypatch):
    fixture = Sectors()
    model = fixture.model
    faces = (fixture.face(QUARTER),fixture.face(NEXT,(2,4)))
    for face in faces:
        model.add_sheet((face,))
        support = model.faces[face].surface
        model.set_face_parameterization(face,replace(support) if separate_chart else support)
    if reload_before:
        model = from_dict(to_dict(model))

    def forbid_snap(*_args):
        pytest.fail("source-bound vertex reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        handles = tuple(model.handle("face",face) for face in faces)
        vertices,edges = set(model.vertices),set(model.edges)
        plan = plan_intersections(model,handles,policy="connect")
        contact, = plan.coincident_contacts
        assert contact.kind=="vertex" and not plan.arrangements
        for order in (handles,handles[::-1]):
            query = query_intersection(model,*order)
            assert query.kind is IntersectionKind.TOUCH_POINT
            assert query.components[0].witnesses == (tuple(model.vertex_position(contact.source_id)),)
        apply_intersections(model,plan,policy="connect")
        assert set(model.vertices)==vertices and set(model.edges)==edges
        assert {item.target_id for item in model.attachments.values()} == set(faces)
        assert len(model.attachments)==2
        for attachment in model.attachments.values():
            assert (attachment.source_kind,attachment.source_id)==("vertex",contact.source_id)
            uv = tuple(parameter.start for parameter in attachment.target_parameters)
            evaluated = model.face_point(attachment.target_id,*uv)
            assert exact_squared_distance(evaluated,model.vertex_position(contact.source_id)) <= exact(attachment.max_residual)**2
            assert attachment.max_residual <= attachment.tolerance_used
        document = to_dict(model)
        loaded = from_dict(document)
        assert loaded.attachments==model.attachments
        replay = plan_intersections(loaded,tuple(loaded.handle("face",face) for face in faces),policy="connect")
        assert replay.coincident_contacts == plan.coincident_contacts
        assert apply_intersections(loaded,replay,policy="connect").reused
        assert to_dict(loaded)==document


@pytest.mark.parametrize("changed_runtime",[False,True])
def test_coincident_vertex_refuses_a_different_display_chart(changed_runtime,monkeypatch):
    fixture = Sectors()
    model = fixture.model
    a,b = fixture.face(QUARTER),fixture.face(NEXT,(2,4))
    for face in (a,b):
        model.add_sheet((face,))
    support = model.faces[a].surface
    chart = replace(support) if changed_runtime else replace(support,start_angle=support.start_angle+.01)
    if changed_runtime:
        object.__setattr__(chart,"_circumferential",-chart.circumferential_direction)
    model.set_face_parameterization(a,chart)
    before = to_dict(model)

    def forbid_snap(*_args):
        pytest.fail("unbound display chart reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        handles = tuple(model.handle("face",face) for face in (a,b))
        plan = plan_intersections(model,handles,policy="connect")
        query = query_intersection(model,*handles)
        assert query.kind is IntersectionKind.UNCLASSIFIED
        assert any("no bound authored chart" in item for item in query.diagnostics)
        with pytest.raises(TrimMembershipRefusal,match="point has no bound native chart"):
            apply_intersections(model,plan,policy="connect")
    assert to_dict(model)==before and not model.attachments


def test_coincident_contact_rechecks_the_pair_tolerance_before_mutating():
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(QUARTER, (2,4))
    model = fixture.model
    baseline = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, [model.handle("face", i) for i in (a,b)], policy="connect")
        contact = plan.coincident_contacts[0]
        changed = replace(plan, coincident_contacts=(replace(contact, world_tolerance=0.),))
        changed = replace(changed, content_checksum=_plan_content(changed))
        with pytest.raises(TrimMembershipRefusal, match="source contact changed"):
            apply_intersections(model, changed, policy="connect")
    assert to_dict(model) == baseline


@pytest.mark.parametrize(("radius", "first", "second", "fraction"), (
    (5, QUARTER, ((4,3),(3,4),(-3,4)), Fraction(1,3)),
    (13, ((13,0),(5,12),(0,13)), ((12,5),(5,12),(-5,12)), Fraction(1,5)),
))
def test_partial_cap_connects_exactly_and_replays_after_reload(radius, first, second, fraction):
    fixture = Sectors()
    a = fixture.face(first, radius=radius)
    b = fixture.face(second, heights=(2,4), radius=radius)
    model = fixture.model
    original_caps = (model.faces[a].loop[2].edge, model.faces[b].loop[0].edge)
    with experimental_angular_patch(), experimental_trim_membership():
        operands = [model.handle("face", face) for face in (a,b)]
        plan = plan_intersections(model, operands, policy="connect")
        assert len(plan.coincident_contacts) == 1 and not plan.arrangements
        assert plan.coincident_contacts == plan_intersections(model, operands[::-1], policy="connect").coincident_contacts
        applied = apply_intersections(model, plan, policy="connect")
        assert len(applied.joint_edges) == 1
        shared = applied.joint_edges[0].id
        document = to_dict(model)
        assert document["version"] == 10
        loaded = from_dict(document)
        assert to_dict(loaded) == document
        assert query_joint_edge(loaded, shared).declared
        assert set(loaded.faces_using_edge(shared)) == {a,b}
        for original in original_caps:
            assert original not in loaded.edges
            descendants = {child.id for child in loaded.resolve_ref(EntityRef("edge", original))}
            assert len(descendants) == 2 and shared in descendants
        curves = [edge.curve for edge in loaded.edges.values() if type(edge.curve) is RationalConicSpan]
        assert len(curves) == 3 and any(curve.domain[1] == fraction for curve in curves)
        for curve in curves:
            x,y,z = curve.exact_point(Fraction(2,7))
            assert x*x+y*y == radius*radius and z == 2
            assert plane_roots(curve, (0.,0.,1.), 2.) is None
            assert plane_roots(curve, (0.,0.,1.), 3.) == ()
            assert plane_roots(curve, (1.,0.,0.), float(curve.exact_point(0)[0]))[0] == 0.
        shared_curve = loaded.edges[shared].curve
        target = shared_curve.evaluate(.5)
        for face in (a,b):
            projected, uv, distance = loaded.project_to_face(face, target)
            assert tuple(projected) == pytest.approx(tuple(target))
            assert distance <= loaded.tolerance.length and loaded.face_contains_uv(face, uv)
        replay = plan_intersections(loaded, [loaded.handle("face", k) for k in (a,b)], policy="connect")
        assert replay.coincident_contacts[0].source_id == shared
        assert apply_intersections(loaded, replay, policy="connect").reused


def test_partial_cap_failure_after_install_rolls_back_owner_and_allocators(monkeypatch):
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(((4,3),(3,4),(-3,4)), (2,4))
    model = fixture.model
    baseline = to_dict(model)
    add_curve = GeometryModel.add_curve

    def fail_after_add(candidate, start, end, curve):
        edge = add_curve(candidate, start, end, curve)
        if type(curve) is RationalConicSpan:
            raise GeometryError("injected cap publication failure")
        return edge

    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, [model.handle("face", i) for i in (a,b)], policy="connect")
        monkeypatch.setattr(GeometryModel, "add_curve", fail_after_add)
        with pytest.raises(GeometryError, match="injected cap publication failure"):
            apply_intersections(model, plan, policy="connect")
    assert to_dict(model) == baseline


def test_periodic_seam_overlap_requires_ownership_in_both_orders():
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(ACROSS_CUT)
    with experimental_trim_membership():
        for pair in ((a,b), (b,a)):
            with pytest.raises(TrimMembershipRefusal, match="positive-area overlap"):
                fixture.paths(*pair)


@pytest.mark.parametrize(("arc", "heights"), (
    (((-5,0), (-4,-3), (0,-5)), (0,2)),   # separated angularly
    (QUARTER, (3,4)),                        # separated axially
))
def test_separated_authored_rectangles(arc, heights):
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(arc, heights)
    with experimental_trim_membership():
        assert fixture.paths(a,b) == fixture.paths(b,a) == ()


def test_axial_gap_at_tolerance_refuses():
    fixture = Sectors()
    a,b = fixture.face(QUARTER),fixture.face(QUARTER, (2.125,4))
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="axial separation"):
        fixture.paths(a,b,tol=.125)


def test_projected_trim_alone_cannot_certify_contact():
    fixture = Sectors()
    scale = 1+2**-34
    a,b = fixture.face(QUARTER),fixture.face(tuple((scale*x, scale*y) for x,y in NEXT))
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="projected bounds"):
        fixture.paths(a,b)


def test_nearby_concentric_supports_do_not_enter_exact_coincidence():
    fixture = Sectors()
    a,b = fixture.face(QUARTER),fixture.face(NEXT, radius=5+2**-34)
    with experimental_trim_membership(), pytest.raises(R4SupportRefusal) as refusal:
        fixture.paths(a,b,tol=.01)              # the support stage refuses, before any trim is asked
    assert str(refusal.value) == "parallel cylinder support coincidence is tolerance-only"


def test_default_batch_dispatch_still_calls_legacy_rectangle_admission(monkeypatch):
    from anygeometry import batch_intersections as batch
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(NEXT)
    seen = []
    def admit(domain, tolerance):
        seen.append(domain.face_id)
        return True
    monkeypatch.setattr(batch, "_rectangular_cylinder", admit)
    monkeypatch.setattr(batch, "_coincident_cylinder_rectangles", lambda *args: ())
    assert fixture.paths(a,b) == ()
    assert seen == [a,b]

@pytest.mark.parametrize("heights,reverse,duplicate_ports",[
    ((1,3),False,False),((1,3),True,False),((.5,1.5),True,False),((0,2),False,True),
])
def test_cross_sheet_ruling_partitions_both_authored_edges(heights,reverse,duplicate_ports,monkeypatch):
    from anygeometry import surfaces
    from anygeometry import material_arrangement
    from anygeometry.r4_ruling_contact_split import CoincidentRulingSplit

    fixture = Sectors()
    left = fixture.face(QUARTER)
    if duplicate_ports:
        fixture.vertices.clear()
        fixture.edges.clear()
    right = fixture.face(NEXT,heights,reverse=reverse)
    model = fixture.model
    model.add_sheet((left,))
    model.add_sheet((right,))
    operands = tuple(model.handle("face",face) for face in (left,right))

    def legacy_angle(*_args):
        pytest.fail("coincident ruling reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",legacy_angle)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",legacy_angle)
    with experimental_angular_patch(),experimental_trim_membership():
        before = to_dict(model)["checksum"]
        plan = plan_intersections(model,operands[::-1],policy="connect")
        contact, = plan.coincident_contacts
        assert type(contact) is CoincidentRulingSplit
        assert not plan.arrangements and not plan.face_contacts
        assert plan_intersections(model,operands,policy="connect").coincident_contacts == (contact,)
        assert to_dict(model)["checksum"] == before

        bounds = max(0,heights[0]),min(2,heights[1])
        authored_endpoints = {(0.,5.,float(height)) for height in bounds}
        shared, = contact.shared
        retained, = contact.retained
        assert {tuple(model.vertex_position(v)) for v in (shared.start,shared.end)} == authored_endpoints
        original = {part.source_edge:tuple(tuple(model.vertex_position(v)) for v in
                    (model.edges[part.source_edge].start,model.edges[part.source_edge].end))
                    for part in contact.replacements}
        counts = {part.source_edge:len(part.pieces) for part in contact.replacements}
        corrupt = replace(plan,coincident_contacts=(replace(contact,world_tolerance=0.),))
        corrupt = replace(corrupt,content_checksum=_plan_content(corrupt))
        with pytest.raises(TrimMembershipRefusal,match="source contact changed"):
            apply_intersections(model,corrupt,policy="connect")
        assert to_dict(model)["checksum"] == before

        applied = apply_intersections(model,plan,policy="connect")
        joint, = applied.joint_edges
        assert model.validate_topology() == ()
        edge = model.edges[joint.id]
        if retained is not None:
            assert edge.id == retained[0]
        assert edge.start != edge.end and {edge.start,edge.end} == {shared.start,shared.end}
        assert set(model.faces_using_edge(edge.id)) == {left,right}
        assert query_joint_edge(model,edge.id).declared
        for source,(a,b) in original.items():
            resolved = model.resolve_ref(EntityRef("edge",source))
            assert len(resolved) == counts[source] and EntityRef("edge",joint.id) in resolved
            descendants = tuple(model.edges[ref.id] for ref in resolved)
            orders = tuple(sorted(float(model.vertex_position(v)[2]) for v in (e.start,e.end))
                           for e in descendants)
            if a[2] > b[2]:
                orders = tuple(interval[::-1] for interval in orders)
            assert orders[0][0] == a[2] and orders[-1][-1] == b[2]
            assert all(first[1] == second[0] for first,second in zip(orders,orders[1:]))
        for duplicate,chosen in contact.aliases:
            assert model.resolve_ref(EntityRef("vertex",duplicate)) == (EntityRef("vertex",chosen),)

        payload = to_dict(model)
        loaded = from_dict(payload)
        stored = loaded.edges[joint.id]
        assert (stored.start,stored.end) == (edge.start,edge.end)
        handles = tuple(loaded.handle("face",face) for face in (left,right))
        repeated = plan_intersections(loaded,handles,policy="connect")
        shared, = repeated.coincident_contacts
        assert shared.kind == "edge" and shared.source_id == joint.id
        assert apply_intersections(loaded,repeated,policy="connect").reused
        assert to_dict(loaded)["checksum"] == payload["checksum"]


def test_partial_ruling_preserves_edge_uses_it_cannot_remap():
    fixture = Sectors()
    left = fixture.face(QUARTER)
    right = fixture.face(NEXT,(1,3))
    model = fixture.model
    model.add_member((model.faces[left].loop[1].edge,))
    operands = tuple(model.handle("face",face) for face in (left,right))
    with experimental_angular_patch(),experimental_trim_membership():
        before = to_dict(model)["checksum"]
        with pytest.raises(GeometryError,match="source ruling requires an explicit use or attachment remap"):
            plan_intersections(model,operands,policy="connect")
        assert to_dict(model)["checksum"] == before


def test_partial_ruling_application_rolls_back_a_late_cancellation(monkeypatch):
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from anygeometry import r4_cap_contact_split as carrier

    fixture = Sectors()
    left = fixture.face(QUARTER)
    right = fixture.face(NEXT,(1,3))
    model = fixture.model
    operands = tuple(model.handle("face",face) for face in (left,right))
    original = carrier._apply_boundary_splits
    installed = []

    def observe(*args,**kwargs):
        result = original(*args,**kwargs)
        installed.append(result)
        return result

    monkeypatch.setattr(carrier,"_apply_boundary_splits",observe)
    with experimental_angular_patch(),experimental_trim_membership():
        plan = plan_intersections(model,operands,policy="connect")
        before = to_dict(model)
        with pytest.raises(GeometryError,match="cancelled"):
            apply_intersections(model,plan,policy=IntersectionBatchPolicy(cancellation_check=lambda: bool(installed)))
        assert installed
        assert to_dict(model) == before


def test_ruling_partition_producer_is_dormant_without_r4():
    from anygeometry.r4_ruling_contact_split import CoincidentRulingSplit, is_ruling_split, plan_split

    with pytest.raises(GeometryError,match="require active R4"):
        plan_split(None,None,None,None,None,None,None,None)
    record = CoincidentRulingSplit((1,2),(),(),0.,(),(),())
    assert not is_ruling_split(record)
    with experimental_trim_membership():
        assert is_ruling_split(record)



@pytest.mark.parametrize("source_kind",["ruling","cap"])
def test_coincident_split_preserves_each_owner_coedge_data_after_reload(source_kind):
    fixture = Sectors()
    left = fixture.face(QUARTER)
    if source_kind == "ruling":
        right = fixture.face(NEXT,(1,3))
        edge_indices = (1,3)
    else:
        right = fixture.face(((4,3),(3,4),(-3,4)),(2,4))
        edge_indices = (2,0)
    model = fixture.model
    originals = {}
    for face,index in zip((left,right),edge_indices,strict=True):
        model.add_sheet((face,))
        edge = model.faces[face].loop[index].edge
        occurrence, = model.coedges_using_edge(edge)
        original = model.coedges[occurrence]
        label = f"source occurrence {face}"
        with model.transaction():
            model._put_structural("coedge",replace(original,metadata={"origin":label}))
        ref = EntityRef("coedge",occurrence)
        edge_ref = EntityRef("edge",edge)
        model.add_to_group(label,(edge_ref,))
        model.tag(edge_ref,label)
        originals[ref] = (label,original.face_use_id,index,edge)

    with experimental_angular_patch(),experimental_trim_membership():
        operands = tuple(model.handle("face",face) for face in (left,right))
        plan = plan_intersections(model,operands,policy="connect")
        applied = apply_intersections(model,plan,policy="connect")
        joint, = applied.joint_edges
        assert model.validate_topology() == ()
        loaded = from_dict(to_dict(model))
        stored_source_occurrences = set()
        for ref,(label,face_use,index,edge) in originals.items():
            history = loaded.structural_replacement_history()[("coedge",ref.id)]
            descendants = tuple(EntityRef(*key) for key in history)
            assert len(descendants) == 2
            edge_descendants = loaded.resolve_ref(EntityRef("edge",edge))
            assert set(loaded.group(label)) == set(edge_descendants)
            assert all(label in loaded.tags_for(child) for child in edge_descendants)
            assert ("coedge",ref.id) not in loaded.entity_keys()
            occurrences = tuple(loaded.coedges[item.id] for item in descendants)
            assert tuple(item.id for item in occurrences) == loaded.face_uses[face_use].loops[0][index:index+2]
            assert {item.edge_id for item in occurrences} == {child.id for child in loaded.resolve_ref(EntityRef("edge",edge))}
            for item in occurrences:
                assert item.face_use_id == face_use and item.metadata["origin"] == label
                if item.edge_id == joint.id:
                    stored_source_occurrences.add(item.id)
        assert stored_source_occurrences == set(loaded.coedges_using_edge(joint.id))


@pytest.mark.parametrize("other_break,reverse",[(None,False),(1.25,True),(1.5,False)])
def test_coincident_ruling_respects_both_owners_authored_partitions(other_break,reverse,monkeypatch):
    from anygeometry import material_arrangement,surfaces
    from anygeometry.r4_ruling_contact_split import CoincidentRulingSplit

    fixture = Sectors()
    left = fixture.face(QUARTER)
    right = fixture.face(NEXT,(1,3),reverse=reverse)
    model = fixture.model
    def on_ruling(vertex):
        return tuple(model.vertex_position(vertex))[:2] == (0.,5.)

    def last_ruling(face):
        edge, = (model.edges[use.edge] for use in model.faces[face].loop
                 if on_ruling(model.edges[use.edge].start) and on_ruling(model.edges[use.edge].end))
        return edge

    def split_at(edge,height):
        start,end = (model.vertex_position(v)[2] for v in (edge.start,edge.end))
        return model.split_edge(edge.id,(height-start)/(end-start))

    l_station,l_parts = split_at(last_ruling(left),1.5)
    if other_break is not None:
        r_station,_ = split_at(last_ruling(right),other_break)
    model.add_sheet((left,))
    model.add_sheet((right,))
    original_edge = l_parts[-1]
    original_occurrence, = model.coedges_using_edge(original_edge)
    with model.transaction():
        before = model.coedges[original_occurrence]
        model._put_structural("coedge",replace(before,metadata={"origin":"whole retained left interval"}))
    original_coedge = model.coedges[original_occurrence]

    def legacy_angle(*_args):
        pytest.fail("coincident partitioned ruling reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",legacy_angle)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",legacy_angle)
    with experimental_angular_patch(),experimental_trim_membership():
        operands = tuple(model.handle("face",face) for face in (left,right))
        original = to_dict(model)
        plan = plan_intersections(model,operands[::-1],policy="connect")
        contact, = plan.coincident_contacts
        assert type(contact) is CoincidentRulingSplit and not plan.arrangements
        heights = sorted({1.,1.5,2.,*(() if other_break is None else (other_break,))})
        expected = list(zip(heights,heights[1:]))
        assert [tuple(float(model.vertex_position(v)[2]) for v in (part.start,part.end))
                for part in contact.shared] == expected
        assert to_dict(model) == original
        applied = apply_intersections(model,plan,policy="connect")
        joints = set(handle.id for handle in applied.joint_edges)
        assert len(joints) == len(expected)
        assert sorted(tuple(sorted(float(model.vertex_position(v)[2]) for v in
                                   (model.edges[edge].start,model.edges[edge].end))) for edge in joints) == expected
        assert all(set(model.faces_using_edge(edge)) == {left,right} for edge in joints)
        assert all(query_joint_edge(model,edge).declared for edge in joints)
        assert model.validate_topology() == ()
        assert original_edge in joints and model.coedges[original_occurrence] == original_coedge
        assert l_station in {v for edge in joints for v in (model.edges[edge].start,model.edges[edge].end)}
        if other_break == 1.5:
            assert model.resolve_ref(EntityRef("vertex",r_station)) == (EntityRef("vertex",l_station),)

        payload = to_dict(model)
        loaded = from_dict(payload)
        repeated = plan_intersections(loaded,tuple(loaded.handle("face",face) for face in (left,right)),policy="connect")
        saved, = repeated.coincident_contacts
        assert not saved.replacements and not saved.aliases
        assert {item[0] for item in saved.retained} == joints
        assert apply_intersections(loaded,repeated,policy="connect").reused
        assert to_dict(loaded) == payload


@pytest.mark.parametrize("mode,seam",[("topology_certified","baseline"),("exact","ring_split")])
def test_serial_sealed_route_carries_exact_partitioned_rulings(mode,seam):
    import pickle
    from anygeometry.batch_intersections import (INTERSECTION_PLANNING_EXTENSION,
        IntersectionBatchPolicy, TopologyCertifiedApplication, _SourceBoundRoutePlan, _route_binding)
    from anygeometry.plan_adoption import PlanAdoptionRefused, encode_intersection_plan

    fixture = Sectors()
    left = fixture.face(QUARTER)
    right = fixture.face(NEXT,(1,3),reverse=True)
    model = fixture.model
    model.split_edge(model.faces[left].loop[1].edge,.75)
    model.add_sheet((left,))
    model.add_sheet((right,))
    same = model.clone(preserve_identity=True)
    operands = tuple(model.handle("face",face) for face in (left,right))
    routed_policy = IntersectionBatchPolicy(planning_mode=mode,seam_policy=seam)
    with experimental_angular_patch(),experimental_trim_membership():
        exact = plan_intersections(same,operands,policy="connect")
        routed = plan_intersections(model,operands[::-1],policy=routed_policy)
        assert type(routed) is _SourceBoundRoutePlan
        assert routed.coincident_contacts == exact.coincident_contacts
        assert routed.content_checksum == exact.content_checksum
        assert pickle.loads(pickle.dumps(routed)) == routed
        with pytest.raises(PlanAdoptionRefused,match="not an IntersectionPlan or TopologyCertifiedPlan"):
            encode_intersection_plan(routed,job_id="serial-only")
        before = to_dict(model)
        good, = routed.coincident_contacts
        invalid = replace(good,world_tolerance=0.)
        with pytest.raises(GeometryError,match="analytic content binding changed"):
            replace(routed,coincident_contacts=(invalid,))
        # The exact producer's validated record is still checked against the live owning faces.
        changed_exact = replace(exact,coincident_contacts=(invalid,))
        changed_checksum = _plan_content(changed_exact)
        tampered = replace(routed,coincident_contacts=(invalid,),content_checksum=changed_checksum,
            route_checksum=_route_binding(changed_checksum,mode,routed.certificate_version,
                                          routed.r_max,seam,routed.seam_policy_version))
        with pytest.raises(TrimMembershipRefusal,match="source contact changed"):
            apply_intersections(model,tampered,policy=routed_policy)
        assert to_dict(model) == before
        applied = apply_intersections(model,pickle.loads(pickle.dumps(routed)),policy=routed_policy)
        reference = apply_intersections(same,exact,policy="connect")
        assert type(applied) is TopologyCertifiedApplication
        assert len(applied.joint_edges) == 2 and applied.joint_edges == reference.joint_edges
        assert pickle.loads(pickle.dumps(applied)).joint_edges == applied.joint_edges
        published = to_dict(model)
        entries = published["extensions"][INTERSECTION_PLANNING_EXTENSION]["publications"]
        assert len(entries) == 1 and entries[0]["planning_mode"] == mode and entries[0]["seam_policy"] == seam
        loaded = from_dict(published)
        replay = plan_intersections(loaded,operands,policy=routed_policy)
        assert apply_intersections(loaded,replay,policy=routed_policy).reused
        assert to_dict(loaded) == published
        routed_document = dict(published)
        exact_document = to_dict(same)
        routed_document["extensions"] = dict(published["extensions"])
        del routed_document["extensions"][INTERSECTION_PLANNING_EXTENSION]
        del routed_document["checksum"]
        del exact_document["checksum"]
        assert routed_document == exact_document
        packet = pickle.dumps(routed)
    with pytest.raises(GeometryError,match="source-bound topology routes require active R4"):
        pickle.loads(packet)


@pytest.mark.parametrize("arc,plate_first,mode",[
    (QUARTER,False,"exact"),(QUARTER,True,"topology_certified"),(ACROSS_CUT,False,"exact"),
])
def test_isolated_plate_cylinder_tangency_binds_and_splits_authored_edges(arc,plate_first,mode,monkeypatch):
    from anygeometry import material_arrangement,surfaces
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from anygeometry.line_ranges import LineRange
    from anygeometry.r4_cylinder_tangent_point import CylinderTangentPointContact

    fixture = Sectors()
    model = fixture.model

    def add_plate():
        return model.add_plate(model.add_points(((5,-1,-1),(5,1,-1),(5,1,0),(5,-1,0))))

    if plate_first:
        plate,cylinder = add_plate(),fixture.face(arc)
    else:
        cylinder,plate = fixture.face(arc),add_plate()
    for face in (plate,cylinder):
        model.add_sheet((face,))
    plate_top, = (edge for edge in model.edges.values() if
                  {tuple(model.vertex_position(vertex)) for vertex in (edge.start,edge.end)}
                  == {(5.,-1.,0.),(5.,1.,0.)})
    old_use, = model.coedges_using_edge(plate_top.id)
    with model.transaction():
        coedge = model.coedges[old_use]
        model._put_structural("coedge",replace(coedge,metadata={"source":"plate upper edge"}))

    def fail_snap(*_args):
        pytest.fail("certified tangent plate reached the angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",fail_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",fail_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        operands = tuple(model.handle("face",f) for f in (cylinder,plate))
        policy = IntersectionBatchPolicy(planning_mode=mode)
        before = to_dict(model)
        plan = plan_intersections(model,operands[::-1],policy=policy)
        contact, = plan.face_contacts
        assert type(contact) is CylinderTangentPointContact and not plan.arrangements
        assert contact.position == (5.,0.,0.)
        assert plan_intersections(model,operands,policy=policy).face_contacts == (contact,)
        index = contact.face_ids.index(plate)
        port = contact.ports[index]
        assert port.edge == plate_top.id
        assert all(type(curve) is LineRange for curve in port.curves)
        assert to_dict(model) == before
        if mode == "exact":
            forged = replace(contact,ports=contact.ports[::-1]) if arc == QUARTER else replace(contact,position=(5.,0.,.5))
            changed = replace(plan,face_contacts=(forged,))
            changed = replace(changed,content_checksum=_plan_content(changed))
            with pytest.raises(GeometryError,match="source changed"):
                apply_intersections(model,changed,policy=policy)
            assert to_dict(model) == before
        applied = apply_intersections(model,plan,policy=policy)
        assert not applied.joint_edges and not model.validate_topology()
        a,b = tuple(model.edges[ref.id] for ref in model.resolve_ref(EntityRef("edge",plate_top.id)))
        station = a.end
        assert (a.start,a.end,b.start,b.end) == (plate_top.start,station,station,plate_top.end)
        assert tuple(model.vertex_position(station)) == contact.position
        if arc == QUARTER:
            assert station == contact.vertices[1-index] and contact.ports[1-index] is None
        else:
            assert contact.vertices == (None,None) and contact.ports[1-index] is not None
        assert len(model.attachments) == 2
        assert {attachment.target_id for attachment in model.attachments.values()} == {cylinder,plate}
        assert {attachment.source_id for attachment in model.attachments.values()} == {station}
        for attachment in model.attachments.values():
            uv = tuple(item.start for item in attachment.target_parameters)
            assert model.face_point(attachment.target_id,*uv) == pytest.approx(contact.position,abs=attachment.tolerance_used,rel=0)
        saved = to_dict(model)
        loaded = from_dict(saved)
        children = loaded.structural_replacement_history()[("coedge",old_use)]
        assert len(children)==2
        assert all(loaded.coedges[id].metadata["source"] == "plate upper edge" for _,id in children)
        replay = plan_intersections(loaded,tuple(loaded.handle("face",f) for f in (plate,cylinder)),policy=policy)
        exact, = replay.face_contacts
        assert exact.vertices == (station,station) and exact.ports == (None,None)
        assert apply_intersections(loaded,replay,policy=policy).reused
        assert to_dict(loaded)==saved


@pytest.mark.parametrize("top",[-.25,.5])
def test_plane_tangent_point_certificate_distinguishes_gap_and_generator_span(top):
    from anygeometry.r4_cylinder_tangent_point import tangent_contact

    fixture = Sectors()
    cylinder = fixture.face(QUARTER)
    model = fixture.model
    plate = model.add_plate(model.add_points(((5,-1,-1),(5,1,-1),(5,1,top),(5,-1,top))))
    operands = tuple(model.handle("face",f) for f in (cylinder,plate))
    with experimental_angular_patch(),experimental_trim_membership():
        assert tangent_contact(model,(cylinder,plate),model.tolerance.length,lambda:None) is None
        before = to_dict(model)
        if top < 0:
            plan = plan_intersections(model,operands,policy="connect")
            assert not plan.arrangements and not plan.face_contacts
        assert to_dict(model) == before


@pytest.mark.parametrize("split,mode",[(False,"exact"),(True,"topology_certified")])
def test_tangent_plane_and_cylinder_share_certified_boundary_generator(split,mode,monkeypatch):
    from anygeometry import material_arrangement,surfaces
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from anygeometry.r4_ruling_contact_split import CoincidentRulingSplit

    fixture = Sectors()
    model = fixture.model
    cylinder = fixture.face(QUARTER)
    original = model.faces[cylinder].loop[3].edge
    if split:
        station,_ = model.split_edge(original,.5)
        assert tuple(model.vertex_position(station)) == (5.,0.,1.)
    plate = model.add_plate(model.add_points(((5,0,.5),(5,1,.5),(5,1,1.5),(5,0,1.5))))
    for owner in (cylinder,plate):
        model.add_sheet((owner,))
    source, = (edge for edge in model.edges.values() if
               {tuple(model.vertex_position(v)) for v in (edge.start,edge.end)}
               == {(5.,0.,.5),(5.,0.,1.5)})
    coedge, = model.coedges_using_edge(source.id)
    label = {"owner":"authored plate ruling"}
    with model.transaction():
        model._put_structural("coedge",replace(model.coedges[coedge],metadata=label))

    def reject_snap(*_args):
        pytest.fail("tangent plane boundary generator reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",reject_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",reject_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        operands = tuple(model.handle("face",owner) for owner in (cylinder,plate))
        policy = IntersectionBatchPolicy(planning_mode=mode)
        before = to_dict(model)
        plan = plan_intersections(model,operands[::-1],policy=policy)
        contact, = plan.coincident_contacts
        assert type(contact) is CoincidentRulingSplit
        assert not plan.arrangements and not plan.face_contacts
        assert to_dict(model) == before
        assert plan_intersections(model,operands,policy=policy).coincident_contacts == (contact,)
        if not split:
            changed = replace(plan,coincident_contacts=(replace(contact,world_tolerance=0.),))
            changed = replace(changed,content_checksum=_plan_content(changed))
            with pytest.raises(TrimMembershipRefusal,match="source contact changed"):
                apply_intersections(model,changed,policy=policy)
            assert to_dict(model) == before

        applied = apply_intersections(model,plan,policy=policy)
        joints = {handle.id for handle in applied.joint_edges}
        assert len(joints) == (2 if split else 1)
        assert set(model.faces) == {cylinder,plate} and model.validate_topology() == ()
        assert all(query_joint_edge(model,edge).declared for edge in joints)
        assert all(set(model.faces_using_edge(edge))=={cylinder,plate} for edge in joints)
        assert not model.interior_edges

        saved = to_dict(model)
        restored = from_dict(saved)
        if split:
            replacements = restored.structural_replacement_history()[("coedge",coedge)]
            assert len(replacements)==2
            assert all(restored.coedges[key].metadata["owner"]==label["owner"] for _,key in replacements)
        else:
            assert source.id in joints and restored.coedges[coedge].metadata["owner"]==label["owner"]
        for face in (cylinder,plate):
            edges = {use.edge for use in restored.faces[face].loop}
            assert joints <= edges
        endpoints = {tuple(restored.vertex_position(vertex)) for edge in joints for vertex in
                     (restored.edges[edge].start,restored.edges[edge].end)}
        assert endpoints == ({(5.,0.,.5),(5.,0.,1.5),(5.,0.,1.)} if split else {(5.,0.,.5),(5.,0.,1.5)})
        handles = tuple(restored.handle("face",owner) for owner in (plate,cylinder))
        replay = plan_intersections(restored,handles,policy=policy)
        assert apply_intersections(restored,replay,policy=policy).reused
        assert to_dict(restored)==saved


@pytest.mark.parametrize("arc,top",[(QUARTER,.5),(ACROSS_CUT,.5),(QUARTER,0.)])
def test_r4_query_reports_exact_tangent_generator_without_material_edits(arc,top,monkeypatch):
    from anygeometry import material_arrangement,query_intersection,surfaces
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.predicates import IntersectionDimension,IntersectionKind,IntersectionQualificationPolicy

    case = Sectors()
    cylinder = case.face(arc)
    model = case.model
    plate = model.add_plate(model.add_points(((5,-1,-1),(5,1,-1),(5,1,top),(5,-1,top))))
    before = to_dict(model)

    def fail_snap(*_args):
        pytest.fail("tangent plane/cylinder query reached the angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",fail_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",fail_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        forward = query_intersection(model,cylinder,plate)
        reverse = query_intersection(model,plate,cylinder)
        assert forward.kind is reverse.kind is (IntersectionKind.TANGENT if top else IntersectionKind.TOUCH_POINT)
        assert forward.dimension is (IntersectionDimension.CURVE if top else IntersectionDimension.POINT)
        assert forward.certificate.algorithm == "r4_certified_plane_cylinder_tangent"
        actual, = forward.components
        swapped, = reverse.components
        expected = ((5.,0.,0.),(5.,0.,top)) if top else ((5.,0.,0.),)
        assert actual.witnesses == swapped.witnesses == expected
        if top:
            assert type(actual.analytic_curve) is LinePath
            assert actual.analytic_curve.end == expected[-1]
            assert actual.first_parameter_path == swapped.second_parameter_path
            assert actual.second_parameter_path == swapped.first_parameter_path
            first,second = actual.first_parameter_path,actual.second_parameter_path
        else:
            assert actual.first_parameter == swapped.second_parameter
            assert actual.second_parameter == swapped.first_parameter
            first,second = (actual.first_parameter,),(actual.second_parameter,)
        for witness,uv,xy in zip(expected,first,second,strict=True):
            assert model.face_point(cylinder,*uv) == pytest.approx(witness,abs=forward.tolerance_used,rel=0)
            assert model.face_point(plate,*xy) == pytest.approx(witness,abs=forward.tolerance_used,rel=0)
        small = query_intersection(model,cylinder,plate,
                                   qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert small.kind is IntersectionKind.UNCLASSIFIED and not small.components
        assert any("predicate budget" in detail for detail in small.diagnostics)
    assert to_dict(model) == before


@pytest.mark.parametrize("arc,partitioned,mode,plate_boundary",[
    (QUARTER,False,"exact",False),(ACROSS_CUT,False,"topology_certified",False),
    (QUARTER,True,"exact",False),(ACROSS_CUT,False,"exact",True),
])
def test_embedded_tangent_generator_persists_actual_owner_masks(arc,partitioned,mode,plate_boundary,monkeypatch):
    from copy import deepcopy
    from anygeometry import material_arrangement,surfaces
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from anygeometry.r4_tangent_embedded import EmbeddedTangentContact,TangentGeneratorProvenance
    from anygeometry.serialization import _checksum

    case = Sectors()
    cylinder = case.face(arc)
    model = case.model
    if partitioned:
        edge = model.edges[model.faces[cylinder].loop[3].edge]
        start,end = (model.vertex_position(vertex)[2] for vertex in (edge.start,edge.end))
        node,_ = model.split_edge(edge.id,(.25-start)/(end-start))
        assert tuple(model.vertex_position(node)) == (5.,0.,.25)
    vertices = (((5,0,.5),(5,1,.5),(5,1,1.5),(5,0,1.5)) if plate_boundary
                else ((5,-1,-1),(5,1,-1),(5,1,.5),(5,-1,.5)))
    plate = model.add_plate(model.add_points(vertices))
    model.add_sheet((cylinder,))
    model.add_sheet((plate,))

    def fail_angle(*_args):
        pytest.fail("embedded tangent generator reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",fail_angle)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",fail_angle)
    with experimental_angular_patch(),experimental_trim_membership():
        policy = IntersectionBatchPolicy(planning_mode=mode)
        operands = tuple(model.handle("face",face) for face in (cylinder,plate))
        before = to_dict(model)
        plan = plan_intersections(model,operands[::-1],policy=policy)
        contact, = plan.coincident_contacts
        assert type(contact) is EmbeddedTangentContact and not plan.arrangements
        assert to_dict(model)==before
        result = apply_intersections(model,plan,policy=policy)
        joints = {edge.id for edge in result.joint_edges}
        assert len(joints) == (2 if partitioned else 1)
        assert set(model.faces) == {cylinder,plate} and model.validate_topology() == ()
        assert set(model.interior_edges)==joints
        for joint in joints:
            record = model.interior_edges[joint]
            assert type(record.provenance) is TangentGeneratorProvenance
            assert record.face_ids == ((plate,) if arc==QUARTER else
                                       (cylinder,) if plate_boundary else (cylinder,plate))
            assert model.faces_using_edge(joint) == ([cylinder] if arc==QUARTER else [plate] if plate_boundary else [])
            assert query_joint_edge(model,joint).declared
            assert record.vertex_ids[0] != record.vertex_ids[1]
        points = {tuple(model.vertex_position(v)) for edge in joints for v in
                  (model.edges[edge].start,model.edges[edge].end)}
        endpoints = {(5.,0.,.5),(5.,0.,1.5)} if plate_boundary else {(5.,0.,0.),(5.,0.,.5)}
        if partitioned:
            endpoints.add((5.,0.,.25))
        assert points == endpoints
        saved=to_dict(model)
        assert saved["version"]==14
        lower = deepcopy(saved)
        lower["version"] = 13
        lower["checksum"] = _checksum(lower)
        with pytest.raises(GeometryError,match="version"):
            from_dict(lower)
        wrong = deepcopy(saved)
        wrong["interior_edges"][0]["provenance"]["endpoint_keys"][0] = "0"*64
        wrong["checksum"] = _checksum(wrong)
        with pytest.raises(GeometryError,match="tangent span source or endpoints"):
            from_dict(wrong)
        if partitioned:
            missing = deepcopy(saved)
            missing["interior_edges"].pop()
            missing["checksum"] = _checksum(missing)
            with pytest.raises(GeometryError,match="do not cover the certified source intervals"):
                from_dict(missing)
        loaded = from_dict(saved)
        assert to_dict(loaded)==saved
        replay = plan_intersections(loaded,operands,policy=policy)
        again = apply_intersections(loaded,replay,policy=policy)
        assert again.reused and {edge.id for edge in again.joint_edges}==joints
        assert to_dict(loaded)==saved
    assert to_dict(from_dict(saved))==saved


@pytest.mark.parametrize("arc,footprint,route",[
    (QUARTER,"interior_span","exact"),
    (ACROSS_CUT,"interior_span","topology_certified"),
    (QUARTER,"boundary_span","exact"),
    (QUARTER,"isolated_only","exact"),
])
def test_tangent_generator_combines_spans_and_isolated_stations(arc,footprint,route,monkeypatch):
    from anygeometry import material_arrangement,query_intersection,surfaces
    from anygeometry.batch_intersections import IntersectionBatchPolicy
    from anygeometry.r4_tangent_embedded import EmbeddedTangentContact
    from anygeometry.surfaces import Plane

    fixture = Sectors()
    model = fixture.model
    cylinder = fixture.face(arc)
    start,stop = {"interior_span":(-1,-1),"boundary_span":(0,0),"isolated_only":(.25,0)}[footprint]
    outline = ((start,-1),(1,-1),(1,2),(0,1.5),(.5,.75),(.25,.25),(stop,.25))
    if footprint=="isolated_only":
        outline = (*outline[:-2],outline[-1])
    plate = model.add_plate(model.add_points((5,y,z) for y,z in outline))
    with model.transaction():
        model._put_entity("face",replace(model.faces[plate],surface=Plane((5,-1,-1),(0,2,0),(0,0,3))))
    for face in (cylinder,plate):
        model.add_sheet((face,))

    def forbid_snap(*_args):
        pytest.fail("mixed certified generator reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),experimental_trim_membership():
        policy = IntersectionBatchPolicy(planning_mode=route)
        owners = tuple(model.handle("face",face) for face in (cylinder,plate))
        before = to_dict(model)
        plan = plan_intersections(model,owners[::-1],policy=policy)
        mixed, = plan.coincident_contacts
        assert type(mixed) is EmbeddedTangentContact and not plan.face_contacts and not plan.arrangements
        positions = {(5.,0.,.25),(5.,0.,1.5)} if footprint=="isolated_only" else {(5.,0.,1.5)}
        assert {point.position for point,_ in mixed.isolated} == positions
        expected = () if footprint=="isolated_only" else (((5.,0.,0.),(5.,0.,.25)),)
        assert tuple(span.points for span in mixed.spans) == expected
        assert to_dict(model) == before

        if route=="exact":
            changed = replace(plan,coincident_contacts=(replace(mixed,isolated=()),))
            changed = replace(changed,content_checksum=_plan_content(changed))
            with pytest.raises(TrimMembershipRefusal,match="source contact changed"):
                apply_intersections(model,changed,policy=policy)
            assert to_dict(model) == before

        applied = apply_intersections(model,plan,policy=policy)
        assert len(applied.joint_edges) == len(expected)
        assert model.validate_topology() == () and set(model.faces) == {cylinder,plate}
        assert len(model.interior_edges) == int(footprint=="interior_span")
        relations = {point:[] for point in positions}
        for attachment in model.attachments.values():
            if attachment.source_kind=="vertex" and attachment.target_id in (cylinder,plate):
                xyz = tuple(model.vertex_position(attachment.source_id))
                assert xyz in positions
                relations[xyz].append(attachment)
        for point,attachments in relations.items():
            assert {item.target_id for item in attachments} == {cylinder,plate}
            assert len({item.source_id for item in attachments})==1
            for item in attachments:
                uv = tuple(value.start for value in item.target_parameters)
                assert model.face_point(item.target_id,*uv) == pytest.approx(point,abs=item.tolerance_used,rel=0)

        saved = to_dict(model)
        loaded = from_dict(saved)
        query = query_intersection(loaded,*owners)
        assert {item.witnesses[0] for item in query.components if len(item.witnesses)==1} == positions
        assert tuple(item.witnesses for item in query.components if len(item.witnesses)==2)==expected
        replay = plan_intersections(loaded,owners,policy=policy)
        again = apply_intersections(loaded,replay,policy=policy)
        assert again.reused and again.joint_edges==applied.joint_edges
        assert to_dict(loaded)==saved
