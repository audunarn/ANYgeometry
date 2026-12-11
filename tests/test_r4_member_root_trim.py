"""Source-root ownership at the public member/cylinder planning entry."""
from fractions import Fraction
import sys

import pytest

from anygeometry import GeometryError, plan_intersections
from anygeometry import batch_intersections, material_arrangement, r4_trim_membership, surfaces
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy
from test_r4_trim_membership import _sector


@pytest.mark.parametrize("cone",[False,True])
@pytest.mark.parametrize("reverse",[False,True])
def test_public_straight_member_maps_the_certified_angular_root(cone,reverse,monkeypatch):
    from anygeometry import apply_imprint, plan_imprint, query_intersection, to_dict
    from anygeometry.entities import OrientedEdge
    from test_r4_cone_trim import frustum

    model,face_id = frustum() if cone else _sector()
    x,y = (4.5,6.) if cone else (3.,4.)
    edge_id = model.add_line(*model.add_points(((x-1,y,1.),(x+3,y,1.))))
    member_id = model.add_member((OrientedEdge(edge_id,not reverse),))
    edge,member,face = (model.handle(kind,identifier) for kind,identifier
                        in (("edge",edge_id),("member",member_id),("face",face_id)))
    before = to_dict(model)
    monkeypatch.setitem(sys.modules,"shapely",None)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        source = query_intersection(model,edge,face)
        query = query_intersection(model,member,face)
        swapped = query_intersection(model,face,member)
        assert source.kind is query.kind is swapped.kind is IntersectionKind.CROSS
        expected, = source.components
        component, = query.components
        assert component.witnesses==expected.witnesses==((x,y,1.),)
        assert component.certificate==expected.certificate
        assert component.first_subparent==edge and component.second_subparent==face
        assert component.first_parameter==(.75 if reverse else .25,)
        assert swapped.components[0].second_parameter==component.first_parameter
        assert component.second_parameter==expected.second_parameter
        assert to_dict(model)==before
        if cone:
            with pytest.raises(GeometryError,match="cone_ordering"):
                plan_imprint(model,query,policy="connect")
            assert to_dict(model)==before
        else:
            plan = plan_imprint(model,query,policy="connect")
            assert plan.batch_plan is not None
            apply_imprint(model,plan,policy="connect")
            attachment, = model.attachments.values()
            assert attachment.member_range.start==component.first_parameter[0]
            assert model.validate_topology()==()


def test_public_member_mixed_sheet_reports_both_crossings_or_refuses(monkeypatch):
    from anygeometry import Plane, query_intersection, to_dict
    from anygeometry.entities import OrientedEdge

    model,face_id = _sector()
    member_id = model.add_member((model.add_line(*model.add_points(((-5.,4.,1.),(11.,4.,1.)))),))
    ruling = model.edges[model.faces[face_id].loop[-1].edge]
    c,d = model.add_points(((6.,4.,2.),(6.,4.,0.)))
    plane = model.add_face_from_loop(tuple(OrientedEdge(edge,True) for edge in
        (ruling.id,model.add_line(ruling.end,c),model.add_line(c,d),model.add_line(d,ruling.start))),
        surface=Plane((5.,0.,0.),(1.,4.,0.),(0.,0.,2.)))
    sheet_id = model.add_sheet((face_id,plane))
    member,sheet = model.handle("member",member_id),model.handle("sheet",sheet_id)
    before = to_dict(model)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        found = query_intersection(model,member,sheet)
        assert found.kind is IntersectionKind.CROSS
        assert [(item.first_parameter,item.witnesses,item.second_subparent.id) for item in found.components] == [
            ((.5,),((3.,4.,1.),),face_id),((11/16,),((6.,4.,1.),),plane),
        ]
        limited = query_intersection(model,member,sheet,qualification=IntersectionQualificationPolicy(max_boxes_per_pair=1))
        assert limited.kind is IntersectionKind.UNCLASSIFIED and not limited.components
        assert any("budget" in item for item in limited.diagnostics)
        monkeypatch.setitem(sys.modules,"shapely",None)
        missing = query_intersection(model,member,sheet)
        assert missing.kind is IntersectionKind.CAPABILITY_MISSING and not missing.components
    assert to_dict(model)==before


@pytest.mark.parametrize("reverse",[False,True])
def test_public_member_maps_the_bounded_angular_generator(reverse):
    from anygeometry import query_intersection
    from anygeometry.entities import OrientedEdge

    model,face_id = _sector()
    edge_id = model.add_line(*model.add_points(((3.,4.,-2.),(3.,4.,6.))))
    member_id = model.add_member((OrientedEdge(edge_id,not reverse),))
    member,face = model.handle("member",member_id),model.handle("face",face_id)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        result = query_intersection(model,member,face)
        assert result.kind is IntersectionKind.OVERLAP_CURVE
        component, = result.components
        assert component.witnesses==((3.,4.,0.),(3.,4.,2.))
        assert component.first_parameter_range.start==(.75 if reverse else .25)
        assert component.first_parameter_range.end==.5


@pytest.mark.parametrize("reverse",[False,True])
def test_public_member_retains_a_later_visit_to_the_same_cylinder_vertex(reverse):
    from anygeometry import query_intersection, to_dict
    from anygeometry.entities import OrientedEdge

    model,face_id = _sector()
    a,b,c,d = model.add_points(((3.,4.,-1.),(3.,4.,1.),(6.,4.,1.),(6.,7.,1.)))
    edges = (model.add_line(a,b),model.add_line(b,c),model.add_line(c,d),model.add_line(d,b))
    uses = tuple(OrientedEdge(edge,not reverse) for edge in (edges[::-1] if reverse else edges))
    member = model.handle("member",model.add_member(uses))
    face = model.handle("face",face_id)
    before = to_dict(model)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        for order in ((member,face),(face,member)):
            result = query_intersection(model,*order)
            assert result.kind is IntersectionKind.OVERLAP_CURVE
            assert len(result.components)==2
        interval,point = sorted(query_intersection(model,member,face).components,key=lambda item:len(item.witnesses),reverse=True)
        assert interval.witnesses==((3.,4.,0.),(3.,4.,1.))
        assert point.witnesses==((3.,4.,1.),)
        assert point.first_parameter==((0. if reverse else 1.),)
        assert point.first_subparent.id==edges[-1]
    assert to_dict(model)==before


def test_public_member_preserves_a_second_face_at_the_same_interval_endpoint():
    from anygeometry import query_intersection, to_dict
    from test_r4_coincident_cylinders import Sectors, QUARTER

    fixture = Sectors()
    model = fixture.model
    a,b = fixture.face(QUARTER,(0,1)),fixture.face(QUARTER,(1,2))
    sheet = model.handle("sheet",model.add_sheet((a,b)))
    start,join,end = model.add_points(((3.,4.,-1.),(3.,4.,1.),(6.,4.,1.)))
    member = model.handle("member",model.add_member((model.add_line(start,join),model.add_line(join,end))))
    before = to_dict(model)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        result = query_intersection(model,member,sheet)
        assert result.kind is IntersectionKind.OVERLAP_CURVE
        interval,point = result.components
        assert interval.second_subparent.id==a
        assert interval.witnesses==((3.,4.,0.),(3.,4.,1.))
        assert point.second_subparent.id==b and point.witnesses==((3.,4.,1.),)
        assert point.first_parameter==(interval.first_parameter_range.end,)
    assert to_dict(model)==before


def test_public_member_coalesces_point_hits_at_one_cylinder_visit():
    from anygeometry import query_intersection

    model,face_id = _sector()
    a,b,c = model.add_points(((2.,4.,1.),(3.,4.,1.),(4.,4.,1.)))
    edges = (model.add_line(a,b),model.add_line(b,c))
    member,face = model.handle("member",model.add_member(edges)),model.handle("face",face_id)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        result = query_intersection(model,member,face)
        assert result.kind is IntersectionKind.TOUCH_POINT
        component, = result.components
        assert component.witnesses==((3.,4.,1.),) and component.first_parameter==(.5,)


@pytest.mark.parametrize("reverse",[False,True])
def test_connect_shared_member_vertex_publishes_one_cylinder_attachment(reverse,monkeypatch):
    from anygeometry import apply_imprint, from_dict, plan_imprint, query_intersection, to_dict
    from anygeometry.entities import OrientedEdge
    from anygeometry.tolerance import TolerancePolicy

    model,face_id = _sector()
    model.set_document_settings(tolerance=TolerancePolicy(length=2.**-40,relative_length=2.**-33))
    start,vertex,end = model.add_points(((-9.,4.,1.),(3.,4.,1.),(7.,4.,1.)))
    edges = (model.add_line(start,vertex),model.add_line(vertex,end))
    uses = tuple(OrientedEdge(edge,not reverse) for edge in (edges[::-1] if reverse else edges))
    member_id = model.add_member(uses)
    member,face = model.handle("member",member_id),model.handle("face",face_id)
    member_use_ids = model.members[member_id].edge_use_ids
    before = to_dict(model)

    def forbid_snap(*_args):
        pytest.fail("exact joined member vertex reached the legacy angle snap")

    monkeypatch.setattr(surfaces,"_angle_on_sweep",forbid_snap)
    monkeypatch.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        result = query_intersection(model,member,face)
        point, = result.components
        assert point.witnesses==((3.,4.,1.),)
        parameter = .25 if reverse else .75
        assert point.first_parameter==(parameter,)
        plan = plan_imprint(model,result,policy="connect")
        contact, = (item for item in plan.batch_plan.contacts if item.face_id==face_id)
        assert contact.edge_ids==(edges[1],) and contact.member_parameters==((member_id,parameter),)
        assert to_dict(model)==before
        apply_imprint(model,plan,policy="connect")
        assert model.members[member_id].edge_use_ids==member_use_ids
        assert set(edges)<=set(model.edges)
        assert model.validate_topology()==()
        attachment, = model.attachments.values()
        junction, = model.junctions.values()
        assert attachment.member_id==member_id
        assert attachment.member_range.start==attachment.member_range.end==parameter
        assert attachment.id in junction.attachment_ids
        assert tuple(model.vertex_position(vertex))==(3.,4.,1.)
        incident = {face for edge in model.edges_using_vertex(vertex) for face in model.faces_using_edge(edge)}
        assert attachment.target_id in incident
        restored = from_dict(to_dict(model))
        assert restored.attachments==model.attachments and restored.junctions==model.junctions


@pytest.mark.parametrize("same_member",[False,True])
def test_connect_does_not_combine_distinct_member_visits(same_member):
    from anygeometry import to_dict

    model,face_id = _sector()
    a,b,c,d = model.add_points(((2.,4.,1.),(3.,4.,1.),(6.,4.,1.),(6.,7.,1.)))
    first,second = model.add_line(a,b),model.add_line(b,c)
    if same_member:
        members = (model.add_member((first,second,model.add_line(c,d),model.add_line(d,b))),)
    else:
        members = model.add_member((first,)),model.add_member((second,))
    operands = (*tuple(model.handle("member",member) for member in members),model.handle("face",face_id))
    before = to_dict(model)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        with pytest.raises(GeometryError,match="member ruling requires a single isolated face contact"):
            plan_intersections(model,operands,policy="connect")
    assert to_dict(model)==before


def test_connect_shared_member_vertex_refuses_an_unrelated_axis_in_the_batch():
    from anygeometry import to_dict

    model,face_id = _sector()
    a,b,c,d,e = model.add_points(((-9.,4.,1.),(3.,4.,1.),(7.,4.,1.),(20.,20.,1.),(21.,20.,1.)))
    joined = model.add_member((model.add_line(a,b),model.add_line(b,c)))
    unrelated = model.add_member((model.add_line(d,e),))
    operands = (model.handle("member",joined),model.handle("member",unrelated),model.handle("face",face_id))
    before = to_dict(model)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        with pytest.raises(GeometryError,match="certified member ruling needs an isolated member/face arrangement"):
            plan_intersections(model,operands,policy="connect")
    assert to_dict(model)==before


@pytest.mark.parametrize("reverse", (False, True))
def test_member_plan_checks_two_algebraic_world_roots_before_emitting_one_contact(monkeypatch,reverse):
    model, face = _sector()
    endpoints = [(-6., 1., 1.), (6., 1., 1.)]
    if reverse:
        endpoints.reverse()
    edge = model.add_line(*model.add_points(endpoints))
    member = model.add_member((edge,))
    operands = [model.handle("member", member), model.handle("face", face)]
    initial = model.revision
    classify = r4_trim_membership.classify_point
    observations = []
    def observed(certificate, point, tolerance):
        verdict = classify(certificate, point, tolerance)
        if certificate.face_id == face:
            observations.append((point, verdict.state))
        return verdict
    monkeypatch.setattr(r4_trim_membership, "classify_point", observed)
    contains = MaterialDomain.contains
    def guarded(self, curve, parameter, tolerance, **kwargs):
        if tuple(getattr(curve, "start", ())) == endpoints[0] and tuple(getattr(curve, "end", ())) == endpoints[1]:
            pytest.fail("member material classification inverted a rounded station")
        return contains(self, curve, parameter, tolerance, **kwargs)
    monkeypatch.setattr(MaterialDomain, "contains", guarded)
    service = batch_intersections.plan_member_arrangements
    captured = []
    def capture(*args, **kwargs):
        result = service(*args, **kwargs)
        captured.append((result, tuple(args[4][face])))
        return result
    monkeypatch.setattr(batch_intersections, "plan_member_arrangements", capture)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        # The subsequent arrangement does not yet carry a certified generated
        # junction station. It must still refuse that separate operation.
        with pytest.raises(GeometryError, match="junction_incidence: member root has no exact binary64"):
            plan_intersections(model, operands, policy="connect")
    assert model.revision == initial
    assert [state for _,state in observations].count("Exterior")==1
    assert [state for _,state in observations].count("Interior")==2
    assert all(x.lo < x.hi and y.lo==y.hi==z.lo==z.hi==1 for (x,y,z),_ in observations)
    ((axes, contacts), (point,)), = captured
    contact, = contacts
    assert contact.face_id==face and contact.edge_ids==(edge,)
    assert contact.event is point.event
    assert contact.event.edge_id==edge and contact.event.member_ids==(member,)
    assert contact.event.root.point==next(p for p,state in observations if state=="Interior")
    assert contact.position[0] > 0 and contact.position[1:] == (1.,1.)
    x = contact.event.root.point[0]
    assert x.lo*x.lo < 24 < x.hi*x.hi
    assert abs(Fraction(contact.position[0])-x.lo) <= Fraction(contact.world_tolerance)
    axis, = axes
    assert len(axis.split_parameters)==3 and axis.split_parameters[1]==contact.member_parameters[0][1]


def test_public_member_plan_excludes_both_exterior_cylinder_roots():
    model, face = _sector()
    edge = model.add_line(*model.add_points([(-6.,5.75,1.),(5.75,-6.,1.)]))
    member = model.add_member((edge,))
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership() as coverage:
        plan = plan_intersections(model,[model.handle("member",member),model.handle("face",face)],policy="connect")
    assert coverage["decision:world_point:Exterior"]==2
    assert not plan.contacts and tuple(plan.axes[0].split_parameters)==(0.,1.)


def test_banded_line_remains_a_clip_candidate_and_cancel_propagates():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.r4_support_events import line_member_face_hits
    model, fid = _sector()
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        domain = MaterialDomain.from_model(model,fid)
        line = LinePath((5.+2**-40,0.,0.),(5.+2**-40,0.,2.))
        assert line_member_face_hits(line,domain,1e-9,lambda:None) is None
        def stop():
            raise RuntimeError("owned cancellation")
        with pytest.raises(RuntimeError,match="owned cancellation"):
            line_member_face_hits(line,domain,1e-9,stop)

def test_uncertified_domain_and_collapsed_member_outputs_refuse():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.r4_support_events import R4SupportRefusal, line_member_face_hits
    model, fid = _sector()
    unbound = MaterialDomain.from_model(model,fid)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        certified = MaterialDomain.from_model(model,fid)
        diameter = LinePath((-6.,0.,1.),(6.,0.,1.))
        with pytest.raises(R4SupportRefusal,match="certified material trim"):
            line_member_face_hits(diameter,unbound,1e-9,lambda:None)
        for sign in (-1,1):
            diameter = LinePath((-sign*2**60,0.,1.),(sign*2**60,0.,1.))
            with pytest.raises(R4SupportRefusal,match="distinct cylinder roots"):
                line_member_face_hits(diameter,certified,1e-9,lambda:None)

@pytest.mark.parametrize("reverse",(False,True))
@pytest.mark.parametrize("reverse_face",(False,True))
def test_exact_member_ruling_survives_public_apply_and_reload(tmp_path,reverse,reverse_face,monkeypatch):
    from anygeometry import apply_intersections, from_dict, to_dict, EntityRef
    from anygeometry.nurbs import NurbsCurve
    import json
    model, face = _sector(reverse=reverse_face)
    endpoints = [(-6.,4.,1.),(6.,4.,1.)]
    if reverse:
        endpoints.reverse()
    edge = model.add_line(*model.add_points(endpoints))
    member = model.add_member((edge,))
    operands = [model.handle("member",member),model.handle("face",face)]
    via = {e.curve.via_vertex:tuple(model.vertex_position(e.curve.via_vertex))
           for e in model.edges.values() if hasattr(e.curve,"via_vertex")}
    before = to_dict(model)
    def forbid_snap(*_args):
        pytest.fail("certified cylinder member publication reached the legacy angle snap")

    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        plan = plan_intersections(model,operands,policy="connect")
        assert to_dict(model)==before
        with monkeypatch.context() as patches:
            patches.setattr(surfaces,"_angle_on_sweep",forbid_snap)
            patches.setattr(material_arrangement,"_angle_on_sweep",forbid_snap)
            apply_intersections(model,plan,policy="connect")
    path = tmp_path / "cylinder-joint.json"
    path.write_text(json.dumps(to_dict(model)), encoding="utf-8")
    loaded = from_dict(json.loads(path.read_text(encoding="utf-8")))
    for state in (model,loaded):
        assert state.validate_topology()==()
        root, = [v for v in state.vertices if tuple(state.vertex_position(v))==(3.,4.,1.)]
        seams = [e for e in state.edges_using_vertex(root)
                 if "intersection_decomposition_seam" in state.tags_for(EntityRef("edge",e))]
        assert len(seams)==2
        children = {ref.id for ref in state.resolve_ref(EntityRef("face",face))}
        assert len(children)==2 and all(set(state.faces_using_edge(e))==children for e in seams)
        assert len([e for e in state.edges_using_vertex(root) if member in state.members_using_edge(e)])==2
        assert sum(isinstance(e.curve,NurbsCurve) for e in state.edges.values())==4
        assert all(tuple(state.vertex_position(k))==p for k,p in via.items())
        attachment, = state.attachments.values()
        expected = .25 if reverse else .75
        assert attachment.member_id==member and attachment.target_id in children
        assert attachment.member_range.start==attachment.member_range.end==expected
        junction, = state.junctions.values()
        assert attachment.id in junction.attachment_ids
        assert all(use.member_id==member for use in junction.member_uses)
    # Tag changes cannot cause a reload to revert to rounded trim decisions.
    for e in loaded.edges.values():
        if isinstance(e.curve,NurbsCurve):
            loaded.untag(e.ref,"r4_member_rational_cap")
    child = min(children)
    second = loaded.add_line(*loaded.add_points([(-6.,3.,1.),(6.,3.,1.)]))
    other = loaded.add_member((second,))
    before = to_dict(loaded)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        operands = [loaded.handle("member",other),loaded.handle("face",child)]
        if reverse_face:
            # The included root has member station 5/6, outside the exact binary64 output contract.
            with pytest.raises(r4_trim_membership.TrimMembershipRefusal,match="junction_incidence: exact member parent station has no binary64 representation"):
                plan_intersections(loaded,operands,policy="connect")
        else:
            # Both line roots are exterior to this child, so no ordering or split is needed.
            plan = plan_intersections(loaded,operands,policy="connect")
            assert plan.contacts == () and plan.arrangements == ()
            assert tuple(plan.axes[0].split_parameters) == (0.,1.)
    assert to_dict(loaded)==before


def test_member_split_alone_roundtrips_but_supplies_no_face_incidence(tmp_path):
    """A stored split member axis is insufficient to persist the analytic joint."""
    import json
    from anygeometry import from_dict, to_dict
    from anygeometry.member_arrangements import MemberPointContact
    from anygeometry.member_joints import declare_member_contacts
    model, face = _sector()
    edge = model.add_line(*model.add_points([(-6.,4.,1.),(6.,4.,1.)]))
    member = model.add_member((edge,))
    vertex, children = model.split_edge(edge, .75)
    contact = MemberPointContact(face,(3.,4.,1.),((member,.75),),(edge,),1e-9)
    declare_member_contacts(model,((contact,vertex),),lambda:None)
    path = tmp_path / "member-split.json"
    path.write_text(json.dumps(to_dict(model)), encoding="utf-8")
    reloaded = from_dict(json.loads(path.read_text(encoding="utf-8")))
    for candidate in (model, reloaded):
        assert tuple(candidate.vertex_position(vertex)) == contact.position
        assert set(candidate.edges_using_vertex(vertex)) == set(children)
        assert all(face not in candidate.faces_using_edge(e) for e in children)
        assert not candidate.attachments and not candidate.junctions
        assert candidate.validate_topology() == ()

def test_exact_member_unqualified_cap_replacement_rolls_back_every_entity():
    from anygeometry import apply_intersections, to_dict
    model, face = _sector()
    cap = next(edge for edge in model.edges.values() if hasattr(edge.curve,"via_vertex"))
    model.tag(cap.ref,"retained-cap-data")
    edge = model.add_line(*model.add_points([(-6.,4.,1.),(6.,4.,1.)]))
    member = model.add_member((edge,))
    before = to_dict(model)
    with experimental_angular_patch(),r4_trim_membership.experimental_trim_membership():
        plan = plan_intersections(model,[model.handle("member",member),model.handle("face",face)],policy="connect")
        with pytest.raises(r4_trim_membership.TrimMembershipRefusal,match="retained edge data"):
            apply_intersections(model,plan,policy="connect")
    assert to_dict(model)==before



@pytest.mark.parametrize("reverse", [False, True])
def test_bezier_ruling_contact_refuses_unrepresentable_station_in_both_directions(reverse):
    from anygeometry import to_dict
    from anygeometry.tolerance import TolerancePolicy

    model, face = _sector()
    points = [(4., -1., 1.), (4., .5, 1.), (13., 2., 1.)]
    start, control, end = model.add_points(points[::-1] if reverse else points)
    edge = model.add_spline(start, (control,), end)
    member = model.add_member((edge,))
    model.set_document_settings(tolerance=TolerancePolicy(length=2.**-60, relative_length=2.**-72))
    before = to_dict(model)
    operands = model.handle("member", member), model.handle("face", face)
    # Decision 50, B3: this tolerance is outside the supported input range, so planning refuses at entry.
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership() as coverage:
        with pytest.raises(GeometryError, match="input_range: B3"):
            plan_intersections(model, operands, policy="connect")
    assert coverage["refusal:input_range"] >= 1
    assert to_dict(model) == before


@pytest.mark.parametrize("reverse", [False, True])
def test_bezier_interior_contact_carries_source_through_apply_and_reload(reverse):
    from anygeometry import apply_intersections, from_dict, to_dict

    model, face = _sector()
    points = [(1., 4., 1.), (2.5, 4., 1.), (6., 4., 1.)]
    start, control, end = model.add_points(points[::-1] if reverse else points)
    edge = model.add_spline(start, (control,), end)
    member = model.add_member((edge,))
    operands = model.handle("member", member), model.handle("face", face)
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership():
        plan = plan_intersections(model, operands, policy="connect")
        contact, = plan.contacts
        assert contact.event.root.parameter.lo == contact.event.root.parameter.hi == Fraction(1, 2)
        assert contact.position == (3., 4., 1.)
        apply_intersections(model, plan, policy="connect")

    reloaded = from_dict(to_dict(model))
    assert reloaded.validate_topology() == ()
    vertex, = [key for key in reloaded.vertices if tuple(reloaded.vertex_position(key)) == (3., 4., 1.)]
    children = reloaded.edges_using_vertex(vertex)
    assert sum(member in reloaded.members_using_edge(child) for child in children) == 2
    attachment, = reloaded.attachments.values()
    assert attachment.member_id == member
    assert attachment.member_range.start == attachment.member_range.end == .5



@pytest.mark.parametrize("source", ["authored_arc", "stored_ellipse"])
@pytest.mark.parametrize("reverse", [False, True])
def test_curved_member_tangent_reaches_storage_refusal_in_both_directions(source, reverse):
    from anygeometry import from_dict, to_dict
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.tolerance import TolerancePolicy

    model, face = _sector()
    if source == "authored_arc":
        points = ((6., -1., 1.), (5., 0., 1.), (7., 0., 1.))
        edge = model.add_arc(*model.add_points(points[::-1] if reverse else points))
    else:
        curve = EllipticArc((6., 0., 1.), (-1., 0., 0.), (0., 1., 0.),
                            1. if reverse else -.5, -1.5 if reverse else 1.5)
        edge = model.add_curve(*model.add_points([curve.evaluate(t) for t in (0., 1.)]), curve)
    member = model.add_member((edge,))
    model = from_dict(to_dict(model))
    model.set_document_settings(tolerance=TolerancePolicy(length=2.**-59, relative_length=2.**-72))
    samples = to_dict(model)
    operands = model.handle("member", member), model.handle("face", face)
    # Decision 50, B3: this tolerance is outside the supported input range, so planning refuses at entry.
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership() as coverage:
        with pytest.raises(GeometryError, match="input_range: B3"):
            plan_intersections(model, operands, policy="connect")
    assert coverage["refusal:input_range"] >= 1
    assert to_dict(model) == samples


def test_authored_member_arc_on_cylinder_stays_in_support_band():
    from anygeometry.arrangement_geometry import freeze_edge
    from anygeometry.r4_support_events import arc_member_roots

    model, face = _sector()
    vertices = model.add_points(((5., 0., 1.), (4., 3., 1.), (0., 5., 1.)))
    edge = model.add_arc(*vertices)
    source = tuple(tuple(model.vertex_position(vertex)) for vertex in vertices)
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership():
        assert arc_member_roots(freeze_edge(model, edge), model.faces[face].surface, 1e-9,
                                lambda: None, arc_vertices=source) is None
    def cancel():
        raise RuntimeError("cancelled by caller")
    with pytest.raises(GeometryError, match="requires? active R4 trim membership"):
        arc_member_roots(freeze_edge(model, edge), model.faces[face].surface, 1e-9,
                         lambda: None, arc_vertices=source)
    with r4_trim_membership.experimental_trim_membership():
        with pytest.raises(RuntimeError, match="cancelled by caller"):
            arc_member_roots(freeze_edge(model, edge), model.faces[face].surface, 1e-9,
                             cancel, arc_vertices=source)



@pytest.mark.parametrize("bezier", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_cone_member_reads_unrounded_boundary_root_before_storing_station(bezier, reverse):
    from anygeometry import to_dict
    from anygeometry.tolerance import TolerancePolicy
    from test_r4_cone_trim import frustum

    model, face = frustum()
    if bezier:
        points = ((6.5, -1., 1.), (6.5, .5, 1.), (15.5, 2., 1.))
        start, control, end = model.add_points(points[::-1] if reverse else points)
        edge = model.add_spline(start, (control,), end)
    else:
        points = ((5.5, -1., 1.), (11.5, 2., 1.))
        edge = model.add_line(*model.add_points(points[::-1] if reverse else points))
    member = model.add_member((edge,))
    model.set_document_settings(tolerance=TolerancePolicy(length=2.**-60, relative_length=2.**-72))
    before = to_dict(model)
    operands = model.handle("member", member), model.handle("face", face)
    # Decision 50, B3: this tolerance is outside the supported input range, so planning refuses at entry.
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership() as coverage:
        with pytest.raises(GeometryError, match="input_range: B3"):
            plan_intersections(model, operands, policy="connect")
    assert coverage["refusal:input_range"] >= 1
    assert to_dict(model) == before


def test_cone_member_support_band_disjointness_and_topology():
    from anygeometry.arrangement_geometry import LinePath
    from anygeometry.r4_support_events import cone_polynomial_member_face_hits
    from test_r4_cone_trim import frustum

    model, face = frustum()
    edge = model.add_line(*model.add_points(((5., 4.5, 1.), (7., 4.5, 1.))))
    member = model.add_member((edge,))
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership():
        domain = MaterialDomain.from_model(model, face)
        generator = LinePath((5., 0., 0.), (10., 0., 2.))
        near_generator = LinePath((5. + 2.**-40, 0., 0.), (10. + 2.**-40, 0., 2.))
        exterior = LinePath((5., -4.5, 1.), (7., -4.5, 1.))
        assert cone_polynomial_member_face_hits(generator, domain, 1.e-9, lambda: None) is None
        assert cone_polynomial_member_face_hits(near_generator, domain, 1.e-9, lambda: None) is None
        assert cone_polynomial_member_face_hits(exterior, domain, 1.e-9, lambda: None) == ()
        operands = model.handle("member", member), model.handle("face", face)
        with pytest.raises(GeometryError, match="cone_ordering:"):
            plan_intersections(model, operands, policy="connect")



@pytest.mark.parametrize("source", ["authored_arc", "stored_ellipse"])
@pytest.mark.parametrize("reverse", [False, True])
def test_cone_curved_member_tangent_is_not_lost_on_reversal(source, reverse):
    from anygeometry import from_dict, to_dict
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.tolerance import TolerancePolicy
    from test_r4_cone_trim import frustum

    model, face = frustum()
    if source == "authored_arc":
        points = ((8.5, -1., 1.), (7.5, 0., 1.), (9.5, 0., 1.))
        edge = model.add_arc(*model.add_points(points[::-1] if reverse else points))
    else:
        curve = EllipticArc((8.5, 0., 1.), (-1., 0., 0.), (0., 1., 0.),
                            1. if reverse else -.5, -1.5 if reverse else 1.5)
        edge = model.add_curve(*model.add_points([curve.evaluate(t) for t in (0., 1.)]), curve)
    member = model.add_member((edge,))
    model = from_dict(to_dict(model))
    model.set_document_settings(tolerance=TolerancePolicy(length=2.**-59, relative_length=2.**-72))
    before = to_dict(model)
    operands = model.handle("member", member), model.handle("face", face)
    # Decision 50, B3: this tolerance is outside the supported input range, so planning refuses at entry.
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership() as coverage:
        with pytest.raises(GeometryError, match="input_range: B3"):
            plan_intersections(model, operands, policy="connect")
    assert coverage["refusal:input_range"] >= 1
    assert to_dict(model) == before


def test_cone_arc_and_ellipse_support_band_uses_finite_carriers():
    from anygeometry.arrangement_geometry import freeze_edge
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.r4_support_events import arc_member_roots
    from test_r4_cone_trim import frustum

    model, face = frustum()
    vertices = model.add_points(((7.5, 0., 1.), (6., 4.5, 1.), (0., 7.5, 1.)))
    edge = model.add_arc(*vertices)
    source = tuple(tuple(model.vertex_position(vertex)) for vertex in vertices)
    radius = 7.5 + 2.**-40
    ellipse = EllipticArc((0., 0., 1.), (radius, 0., 0.), (0., radius, 0.), .2, .8)
    support = model.faces[face].surface
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership():
        assert arc_member_roots(freeze_edge(model, edge), support, 1e-9, lambda: None,
                                arc_vertices=source) is None
        assert arc_member_roots(ellipse, support, 1e-9, lambda: None) is None
        assert arc_member_roots(ellipse, support, 2.**-50, lambda: None) == ()



@pytest.mark.parametrize("reverse", [False, True])
def test_exact_member_face_attachment_decodes_to_the_joint_after_reload(reverse):
    from anygeometry import to_dict
    from anygeometry.tolerance import TolerancePolicy

    model, face = _sector()
    points = ((-6., 4., 1.), (6., 4., 1.))
    edge = model.add_line(*model.add_points(points[::-1] if reverse else points))
    member = model.add_member((edge,))
    operands = model.handle("member", member), model.handle("face", face)
    tolerance = 2.**-51
    model.set_document_settings(tolerance=TolerancePolicy(length=tolerance, relative_length=2.**-75))
    before = to_dict(model)
    # Decision 50, B3: this tolerance is outside the supported input range, so planning refuses at entry.
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership():
        with pytest.raises(GeometryError, match="input_range: B3"):
            plan_intersections(model, operands, policy="connect")
    assert to_dict(model) == before


@pytest.mark.parametrize("reverse", [False, True])
def test_exact_member_face_attachment_at_a_supported_tolerance_survives_reload(reverse):
    # The apply/reload expectations of the test above, at a tolerance inside the supported input range.
    from anygeometry import apply_intersections, from_dict, to_dict
    from anygeometry.tolerance import TolerancePolicy

    model, face = _sector()
    points = ((-6., 4., 1.), (6., 4., 1.))
    edge = model.add_line(*model.add_points(points[::-1] if reverse else points))
    member = model.add_member((edge,))
    operands = model.handle("member", member), model.handle("face", face)
    tolerance = 2.**-49
    model.set_document_settings(tolerance=TolerancePolicy(length=tolerance, relative_length=2.**-75))
    with experimental_angular_patch(), r4_trim_membership.experimental_trim_membership():
        plan = plan_intersections(model, operands, policy="connect")
    apply_intersections(model, plan, policy="connect")
    reloaded = from_dict(to_dict(model))
    for state in (model, reloaded):
        attachment, = state.attachments.values()
        uv = tuple(span.start for span in attachment.target_parameters)
        assert tuple(state.face_point(attachment.target_id, *uv)) == (3., 4., 1.)
        assert 0. < attachment.max_residual <= attachment.tolerance_used == tolerance
        assert sum(tuple(vertex.position) == (3., 4., 1.) for vertex in state.vertices.values()) == 1
