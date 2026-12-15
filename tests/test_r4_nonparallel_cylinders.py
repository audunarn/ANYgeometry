from fractions import Fraction
from math import atan2, pi, sqrt

import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, apply_imprint, from_dict, plan_imprint, query_intersection, to_dict
from anygeometry.algebraic_trim_span import AlgebraicTrimSpan
from anygeometry.entities import OrientedEdge
from anygeometry.exact_predicates import exact_cross, exact_dot, exact_vector
from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy
from anygeometry.joint_edges import query_joint_edge
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.rational_conic_span import RationalConicSpan


def _face(model, support, profile):
    def lift(yz, h):
        y,z = yz
        return tuple(o+h*a+y*u+z*v for o,a,u,v in zip(
            support.origin,support.axis,support.radial_direction,support.circumferential_direction,strict=True))

    def cap(h):
        points = tuple(lift(p,h) for p in profile)
        vertices = model.add_points(points)
        if len(vertices) == 3:
            edge = model.add_arc(*vertices)
        else:
            center = exact_vector(lift((0,0),h))
            radial, terminal = (tuple(x-o for x,o in zip(exact_vector(p),center,strict=True)) for p in points)
            tangent = exact_cross(exact_vector(support.axis),radial)
            end = exact_dot(tangent,terminal)/(Fraction(support.radius)**2+exact_dot(radial,terminal))
            edge = model.add_curve(*vertices,RationalConicSpan(center,radial,tangent,(0,end)))
        return edge, vertices[0], vertices[-1]

    low,a,b = cap(0)
    high,c,d = cap(support.height)
    edges = (low,model.add_line(b,d),high,model.add_line(a,c))
    return model.add_face_from_loop(tuple(OrientedEdge(e,f) for e,f in zip(edges,(True,True,False,False))),
                                    surface=support)


def _skew(offset, touch_only=False):
    model = GeometryModel()
    start = atan2(4,3) if touch_only else 0.
    first = Cylinder((0,0,-6),(0,0,1),(1,0,0),5,12,start,pi/2-start)
    angle = atan2(3,4)
    second = Cylinder((-8,offset,0),(1,0,0),(0,1,0),5,16,-angle,2*angle)
    a = _face(model,first,((3,4),(0,5)) if touch_only else ((5,0),(4,3),(0,5)))
    b = _face(model,second,((4,-3),(5,0),(4,3)))
    return model,a,b


@pytest.mark.parametrize("offset", (-1., -.5))
def test_authored_skew_fold_is_one_chain_with_shared_source_identity(offset):
    model,a,b = _skew(offset)
    snapshot = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        answer = query_intersection(model,a,b)
        reverse = query_intersection(model,b,a)
        assert answer.kind is reverse.kind is IntersectionKind.CROSS, answer.diagnostics
        assert len(answer.components) == len(reverse.components) == 1
        component = answer.components[0]
        assert len(component.branches) == 2 and reverse.components[0].branches == component.branches
        folds = [node for branch in component.branches for node in (branch.start,branch.end) if node.fold]
        assert len(folds) == 2 and folds[0].identity == folds[1].identity
        y = offset+5
        assert component.witnesses[1] == pytest.approx((sqrt(25-y*y),y,0))
        assert tuple(component.chain.evaluate(.5)) == component.witnesses[1]
        assert (folds[0].root.lower == folds[0].root.upper) == (offset == -1.)
        plan = plan_imprint(model,answer,policy="imprint")
        assert plan.batch_plan.skew_contacts
    assert to_dict(model) == snapshot


def test_connect_skew_fold_persists_one_joint_graph_and_exact_ruling_ports():
    model,a,b = _skew(-1.)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_imprint(model,a,b,policy="connect")
        applied = apply_imprint(model,plan,policy="connect")
        edges = tuple(sorted(model.interior_edges))
        assert len(edges) == 2 and applied.face_intersection is not None
        records = [model.interior_edges[edge] for edge in edges]
        assert all(record.face_ids == (a,b) for record in records)
        common, = set(records[0].vertex_ids) & set(records[1].vertex_ids)
        assert tuple(model.vertex_position(common)) == (3.,4.,0.)
        assert not any(model.faces_using_edge(edge) for edge in model.edges_using_vertex(common))
        for record in records:
            port, = set(record.vertex_ids)-{common}
            assert tuple(model.vertex_position(port)) in ((4.,3.,-3.),(4.,3.,3.))
            assert any(b in model.faces_using_edge(edge) for edge in model.edges_using_vertex(port))
            assert query_joint_edge(model,record.edge_id).declared
            curve = model.edges[record.edge_id].curve
            assert tuple(curve.derivative(1)) != (0.,0.,0.)
        assert len(model.faces[a].loop)==4 and len(model.faces[b].loop)==6
        saved = to_dict(model)
        loaded = from_dict(saved)
        assert to_dict(loaded) == saved and saved["version"] == 11
        assert query_intersection(loaded,b,a).kind is IntersectionKind.CROSS
        replay = plan_imprint(loaded,b,a,policy="connect")
        assert apply_imprint(loaded,replay,policy="connect").reused
        assert to_dict(loaded) == saved
        with pytest.raises(GeometryError,match="lacks complete source coverage"):
            loaded.remove_interior_edge(edges[0])
        assert to_dict(loaded) == saved


def test_connect_algebraic_fold_with_ports_on_both_owners_reloads_exact_source():
    model = GeometryModel()
    first = Cylinder((0,0,-9),(0,0,1),(1,0,0),5,18,0,pi/2)
    angle = atan2(6,8)
    second = Cylinder((-8,-8,0),(1,0,0),(0,1,0),10,16,-angle,2*angle)
    a = _face(model,first,((5,0),(4,3),(0,5)))
    b = _face(model,second,((8,-6),(10,0),(8,6)))
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_imprint(model,b,a,policy="connect")
        apply_imprint(model,plan,policy="connect")
        loaded = from_dict(to_dict(model))
        records = tuple(loaded.interior_edges.values())
        assert len(records)==2 and records[0].face_ids==(a,b)
        fold, = set(records[0].vertex_ids) & set(records[1].vertex_ids)
        assert tuple(loaded.vertex_position(fold)) == pytest.approx((sqrt(21),2,0))
        for record in records:
            curve = loaded.edges[record.edge_id].curve
            station = curve.branch.end
            assert station.fold and station.root.lower < station.root.upper
            assert curve.fold_orders == (0,1)
            port, = set(record.vertex_ids)-{fold}
            assert tuple(loaded.vertex_position(port)) in ((5.,0.,6.),(5.,0.,-6.))
            owners = {face for edge in loaded.edges_using_vertex(port) for face in loaded.faces_using_edge(edge)}
            assert owners == {a,b}
        replay = plan_imprint(loaded,a,b,policy="connect")
        assert apply_imprint(loaded,replay,policy="connect").reused


def _skew_ports(cap_ports):
    if cap_ports:
        model = GeometryModel()
        first = Cylinder((0,0,-1),(0,0,1),(1,0,0),5,2,0,pi/2)
        angle = atan2(3,4)
        second = Cylinder((-8,-1,0),(1,0,0),(0,1,0),5,16,-angle,2*angle)
        a = _face(model,first,((5,0),(4,3),(0,5)))
        b = _face(model,second,((4,-3),(5,0),(4,3)))
        boundary_owner = a
    else:
        model,a,b = _skew(-.5)
        boundary_owner = b
    return model,a,b,boundary_owner


@pytest.mark.parametrize("cap_ports", (False, True))
def test_skew_algebraic_trim_ports_preserve_carrier_and_identity(cap_ports, monkeypatch):
    model,a,b,boundary_owner = _skew_ports(cap_ports)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_imprint(model,a,b,policy="connect")
        apply_imprint(model,plan,policy="connect")
        saved = to_dict(model)
        loaded = from_dict(saved)
        assert saved["version"] == 12
        assert to_dict(loaded) == saved
        records = tuple(loaded.interior_edges.values())
        assert len(records) == 2
        def sampled_chart(*args):
            pytest.fail("a retained algebraic trim used a sampled UV loop")
        monkeypatch.setattr(GeometryModel,"face_trim_loops_uv",sampled_chart)
        domain = MaterialDomain.from_model(loaded,boundary_owner)
        fold, = set(records[0].vertex_ids) & set(records[1].vertex_ids)
        for record in records:
            port, = set(record.vertex_ids)-{fold}
            parts = [loaded.edges[edge].curve for edge in loaded.edges_using_vertex(port)
                     if boundary_owner in loaded.faces_using_edge(edge)]
            assert len(parts) == 2 and all(type(part) is AlgebraicTrimSpan for part in parts)
            assert parts[0].carrier == parts[1].carrier
            root, = set(parts[0].stations) & set(parts[1].stations)
            assert root.lower < root.upper
            point = parts[0].evaluate(.5)
            projected, uv, distance = loaded.project_to_face(boundary_owner,point)
            assert tuple(projected) == pytest.approx(tuple(point))
            assert distance <= loaded.tolerance.length and loaded.face_contains_uv(boundary_owner,uv)
            assert domain.contains(parts[0],.5,loaded.tolerance.length)
            assert not domain.contains(parts[0],.5,loaded.tolerance.length,boundary=False)
            assert query_joint_edge(loaded,record.edge_id).declared
        replay = plan_imprint(loaded,b,a,policy="connect")
        assert apply_imprint(loaded,replay,policy="connect").reused
        assert to_dict(loaded) == saved


def test_isolated_skew_fold_on_authored_boundary_and_bounded_failure():
    model,a,b = _skew(-1.,touch_only=True)
    with experimental_angular_patch(), experimental_trim_membership():
        answer = query_intersection(model,a,b)
        assert answer.kind is IntersectionKind.TOUCH_POINT, answer.diagnostics
        assert len(answer.components) == 1 and answer.components[0].witnesses == ((3.,4.,0.),)
        bounded = query_intersection(model,a,b,qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert bounded.kind is IntersectionKind.UNCLASSIFIED
        assert "predicate budget" in bounded.diagnostics[0]
        apply_imprint(model,plan_imprint(model,a,b,policy="connect"),policy="connect")
        loaded = from_dict(to_dict(model))
        contacts = [item for item in loaded.attachments.values()
                    if item.source_kind == "vertex" and item.target_kind.value == "face"]
        assert {item.target_id for item in contacts} == {a,b}
        joint, = {item.source_id for item in contacts}
        assert tuple(loaded.vertex_position(joint)) == (3.,4.,0.)
        assert apply_imprint(loaded,plan_imprint(loaded,b,a,policy="connect"),policy="connect").reused


def test_skew_axes_with_separation_beyond_both_radii_are_proved_disjoint():
    model,a,b = _skew(11.)
    with experimental_angular_patch(), experimental_trim_membership():
        answer = query_intersection(model,a,b)
    assert answer.kind is IntersectionKind.DISJOINT
    assert answer.certificate.algorithm == "r4_nonparallel_cylinder_source_events"


def test_unequal_skew_radii_preserve_the_fold_on_one_owners_ruling():
    model = GeometryModel()
    first = Cylinder((0,0,-4),(0,0,1),(1,0,0),5,8,0,pi/2)
    second = Cylinder((-10,1,0),(1,0,0),(0,1,0),3,20,0,pi/2)
    a = _face(model,first,((5,0),(4,3),(0,5)))
    b = _face(model,second,((3,0),(0,3)))
    with experimental_angular_patch(), experimental_trim_membership():
        answer = query_intersection(model,a,b)
    assert answer.kind is IntersectionKind.CROSS, answer.diagnostics
    component, = answer.components
    branch, = component.branches
    assert branch.end.fold and branch.end.root.lower == branch.end.root.upper == Fraction(1,2)
    assert component.witnesses[-1] == (3.,4.,0.)
    assert component.witnesses[0] == pytest.approx((sqrt(24),1.,3.))


def test_generated_skew_port_requires_its_own_support_incidence():
    from dataclasses import replace
    from fractions import Fraction

    from anygeometry.r4_algebraic_ports import binding_for_port
    from anygeometry.r4_nonparallel_cylinders import trace_intersection
    from anygeometry.r4_support_events import R4SupportRefusal
    from anygeometry.r4_trim_membership import certificate_for
    from test_plan_adoption import _cylinders

    model, _ = _cylinders()
    before = to_dict(model)
    trims = tuple(certificate_for(model, face) for face in (1, 5))
    assert all(trim.boundary_error > 0 for trim in trims)
    # Enumerate projected candidate stations independently of strict edit admission.
    projected = tuple(replace(trim, boundary_error=Fraction(0)) for trim in trims)
    check = lambda: None
    branches, isolated = trace_intersection(*projected, 1e-9, check)
    branch, = branches
    assert not isolated
    assert not branch.start.fold and branch.end.fold
    assert branch.start.boundary_gates(check) == ((1, 3),)
    assert branch.end.boundary_gates(check) == ((1, 2),)
    with pytest.raises(R4SupportRefusal, match="carrier leaves its exact owning cylinder"):
        binding_for_port(model, trims[1], trims[0], 3, branch.start, check)
    binding = binding_for_port(model, trims[1], trims[0], 2, branch.end, check)
    assert binding.edge_id in {use.edge for use in model.faces[trims[1].face_id].loop}
    assert to_dict(model) == before
