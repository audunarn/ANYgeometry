"""Source geometry, authored finite clipping, and plan-path provenance."""
from contextlib import nullcontext
from dataclasses import replace
from fractions import Fraction
from math import inf, nextafter, pi, sqrt, tau

import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel, from_dict, query_intersection, to_dict
from anygeometry.analytic_supports import plane_cylinder_support
from anygeometry.batch_intersections import _event_subpath, _pair_paths, apply_intersections, plan_intersections
from anygeometry.curves import Arc
from anygeometry.definition_binding import definition_checksum
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.nurbs import NurbsCurve
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_generated_event import clip_axis_normal_cap, validate_event
from anygeometry.r4_support_events import R4SupportRefusal
from anygeometry.r4_trim_membership import CylinderTrim, classify_point, experimental_trim_membership
from anygeometry.rational_conic_span import RationalConicSpan


def model_pair(*, endpoint_x=0., start=0., sweep=1.7, height=1., bounds=(-8., 8.), radial_scale=1., holed=False,
               upper_cap=None, plate_points=None):
    model = GeometryModel()
    points = [(radial_scale*x,radial_scale*y,z) for z in (0,2) for x,y in ((5,0),(4,3),(endpoint_x,5))]
    a,b,c,d,e,f = model.add_points(points)
    bottom,end_ruling = model.add_arc(a,b,c),model.add_line(c,f)
    top = model.add_arc(d,e,f) if upper_cap is None else model.add_curve(d,f,upper_cap)
    uses = tuple(OrientedEdge(edge,forward) for edge,forward in (
        (bottom,True),(end_ruling,True),(top,False),(model.add_line(a,d),False),
    ))
    cylinder = Cylinder((0,0,0), (0,0,1), (1,0,0), 5, 2, start, sweep)
    side = model.add_face_from_loop(uses, surface=cylinder)
    lo,hi = bounds
    if plate_points is None:
        plate_points = ((lo,lo,height),(hi,lo,height),(hi,hi,height),(lo,hi,height))
    plate = model.add_plate(model.add_points(plate_points))
    if holed:
        from anygeometry.serialization import _checksum

        a, b, c, d, e, f = model.add_points([
            (x, y, z) for z in (.5, 1.5) for x, y in ((4, 3), (sqrt(12.5), sqrt(12.5)), (3, 4))
        ])
        hole = [[model.add_line(a, d), True], [model.add_arc(d, e, f), True],
                [model.add_line(c, f), False], [model.add_arc(a, b, c), False]]
        document = to_dict(model)
        next(face for face in document["faces"] if face["id"] == side)["holes"] = [hole]
        document["checksum"] = _checksum(document)
        model = from_dict(document)
    return model, plate, side


def clipping(model, plate, side, check=lambda: None):
    plane, cylinder = (MaterialDomain.from_model(model,n) for n in (plate,side))
    result = plane_cylinder_support(plane.support,cylinder.support,tolerance=1e-8)
    return clip_axis_normal_cap(plane,cylinder,result.cap_source,1e-8,check),cylinder


def test_normal_plan_preserves_source_event_to_synchronized_arrangement():
    model, plate, side = model_pair()
    revision = model.revision
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, (plate,side), policy="connect")
        arrangement = next(a for a in plan.arrangements if a.face_id == side)
        path, = [p for p in arrangement.paths if p.event is not None]
        trim = MaterialDomain.from_model(model,side)._r4_trim_certificate()
        event = validate_event(path.event,trim,path.curve,arrangement.world_tolerance,lambda: None)
        assert event.height == 1
        assert event.source_vertices == ((5,0,1),(0,5,1))
        assert event.angles[0].lo == event.angles[0].hi == 0
        assert _event_subpath(path,0,1) is path
        with pytest.raises(R4SupportRefusal, match="interior split"):
            _event_subpath(path,0,.5)
    assert model.revision == revision


@pytest.mark.parametrize("cap_kind,reverse,exact_identity,levels,partition,ruling",[
    ("elliptic",False,False,(1,),False,None),
    ("nurbs",False,True,(1,),False,None),
    ("nurbs",True,False,(.5,1.5),False,None),
    ("nurbs",False,True,(1,),True,None),
    ("nurbs",True,False,(1,),True,Fraction(1,2)),
    ("nurbs",False,False,(1,),True,Fraction(1,4)),
])
def test_transverse_strip_retains_its_horizontal_cap_and_shares_an_exact_section(
        cap_kind,reverse,exact_identity,levels,partition,ruling):
    from anygeometry.r3_source_stations import experimental_source_station_identity

    cap = (EllipticArc((0,0,2),(5,0,0),(0,5,0),0,pi/2) if cap_kind=="elliptic" else
           NurbsCurve(2,(0,0,0,1,1,1),((5,0,2),(5,5,2),(0,5,2)),(1,1,2)))
    start,sweep = (1.7,-1.7) if reverse else (0,1.7)
    model,plate,side = model_pair(start=start,sweep=sweep,upper_cap=cap,height=levels[0])
    plates = (plate,*(model.add_plate(model.add_points(((-8,-8,z),(8,-8,z),(8,8,z),(-8,8,z)))) for z in levels[1:]))
    cap_edge = model.faces[side].loop[2].edge
    ruling_edge = model.faces[side].loop[1].edge
    cap_vertex = None
    edge_ids = (cap_edge,)
    if partition:
        cap_vertex,edge_ids = model.split_edge(cap_edge,Fraction(1,2))
    ruling_vertex = None
    if ruling is not None:
        ruling_vertex,_ = model.split_edge(ruling_edge,ruling)
    original = to_dict(model)
    source_edges = {edge:model.edges[edge] for edge in edge_ids}
    identity = experimental_source_station_identity() if exact_identity else nullcontext()
    with experimental_angular_patch(),experimental_trim_membership(),identity:
        operands = (*plates,side) if reverse else (side,*plates)
        plan = plan_intersections(model,operands,policy="connect")
        assert to_dict(model)==original
        strip, = [item for item in plan.arrangements if item.face_id==side]
        expected_counts = [4]*(len(levels)+1)
        if partition:
            expected_counts[-1] += 1
        if ruling is not None and ruling!=Fraction(1,2):
            expected_counts[sum(level<2*ruling for level in levels)] += 1
        assert sorted(len(cell.outer) for cell in strip.cells)==sorted(expected_counts)
        retained = {path.source_edge:path.curve for path in strip.paths if path.source_edge in source_edges}
        assert retained.keys()==source_edges.keys()
        assert all(retained[edge] in (source.curve,source.curve.subcurve(1,0)) for edge,source in source_edges.items())
        outcome = apply_intersections(model,plan,policy="connect")
        saved = to_dict(model)
        model = from_dict(saved)
        assert not model.validate_topology() and to_dict(model)==saved
        children = {ref.id for ref in model.resolve_ref(EntityRef("face",side))}
        plate_children = {z:{ref.id for ref in model.resolve_ref(EntityRef("face",parent))}
                          for z,parent in zip(levels,plates,strict=True)}
        assert all(model.edges[edge]==source for edge,source in source_edges.items())
        authored_child, = {child for edge in source_edges for child in model.faces_using_edge(edge)}
        assert authored_child in children and len(model.faces[authored_child].corners)==4
        if cap_vertex is not None:
            face = model.faces[authored_child]
            assert cap_vertex in {model.oriented_start_vertex(use) for use in face.loop}
            assert cap_vertex not in {model.oriented_start_vertex(face.loop[i]) for i in face.corners}
        joints = {model.edges[h.id].curve.center[2]:model.edges[h.id] for h in outcome.joint_edges
                  if type(model.edges[h.id].curve) is RationalConicSpan}
        assert set(joints)==set(levels)
        for z,joint in joints.items():
            assert joint.start!=joint.end
            assert {joint.curve.exact_point(t) for t in (0,1)}=={(5,0,z),(0,5,z)}
            assert {tuple(model.vertex_position(v)) for v in (joint.start,joint.end)}=={(5,0,z),(0,5,z)}
            if ruling==Fraction(1,2):
                assert ruling_vertex in (joint.start,joint.end)
            incident = set(model.faces_using_edge(joint.id))
            assert len(incident & children)==2 and len(incident & plate_children[z])==2
            for child in incident & children:
                proof = MaterialDomain.from_model(model,child)._r4_trim_certificate()
                assert type(proof) is CylinderTrim
                assert classify_point(proof,(3,4,z),1e-9).state=="Boundary"
        for child in children:
            proof = MaterialDomain.from_model(model,child)._r4_trim_certificate()
            assert type(proof) is CylinderTrim
            z = proof.origin[2]+sum(proof.heights)/2
            assert classify_point(proof,(3,4,z),1e-9).state=="Interior"


def test_transverse_strip_refuses_replacement_of_its_retained_cap_atomically():
    from anygeometry.batch_intersections import _plan_content

    cap = NurbsCurve(2,(0,0,0,1,1,1),((5,0,2),(5,5,2),(0,5,2)),(1,1,2))
    model,plate,side = model_pair(upper_cap=cap)
    original = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        plan = plan_intersections(model,(side,plate),policy="connect")
        strip, = [item for item in plan.arrangements if item.face_id==side]
        paths = tuple(replace(path,curve=path.curve.subcurve(0,.75)) if type(path.curve) is NurbsCurve else path
                      for path in strip.paths)
        forged = replace(plan,arrangements=tuple(replace(item,paths=paths) if item is strip else item
                                                for item in plan.arrangements))
        forged = replace(forged,content_checksum=_plan_content(forged))
        with pytest.raises(GeometryError,match="not its whole authored curve"):
            apply_intersections(model,forged,policy="connect")
    assert to_dict(model)==original


@pytest.mark.parametrize("native_split",[False,True])
def test_partitioned_native_arc_cap_certifies_membership_and_survives_a_transverse_cut(native_split,monkeypatch):
    # These rational circle stations are all exactly representable at radius 1105.
    radius = 1105
    model = GeometryModel()
    a,b,c = model.add_points(((radius,0,0),(663,884,0),(0,radius,0)))
    d,e,f,g,h = model.add_points(((radius,0,2),(975,520,2),(663,884,2),(425,1020,2),(0,radius,2)))
    caps = (model.add_arc(d,f,h),) if native_split else (model.add_arc(f,g,h),model.add_arc(d,e,f))
    uses = ((model.add_arc(a,b,c),True),(model.add_line(c,h),True),
            *((edge,False) for edge in caps),(model.add_line(a,d),False))
    if native_split:
        uses = tuple((edge,not forward) for edge,forward in reversed(uses))
    side = model.add_face_from_loop(tuple(OrientedEdge(*use) for use in uses),
                                    surface=Cylinder((0,0,0),(0,0,1),(1,0,0),radius,2,0,1.7))
    if native_split:
        _,caps = model.split_edge(caps[0],Fraction(1,2))
    model = from_dict(to_dict(model))
    source = {edge:model.edges[edge] for edge in caps}
    with experimental_angular_patch(),experimental_trim_membership():
        domain = MaterialDomain.from_model(model,side)
        proof = domain._r4_trim_certificate()
        assert type(proof) is CylinderTrim
        assert (proof.boundary_error>0) is native_split

        def inversion(*args):
            pytest.fail("partitioned Arc cap fell through to rounded UV membership")

        with monkeypatch.context() as scoped:
            scoped.setattr(MaterialDomain,"uv",inversion)
            for sign in (-1,1):
                station = RationalConicSpan((0,0,1),(radius,0,0),(0,sign*radius,0),(0,1))
                assert tuple(domain.contains(station,Fraction(1,2**48),Fraction(1,2**55),boundary=flag)
                             for flag in (False,True)) == (sign>0,sign>0)
        d = 2*radius
        plate = model.add_plate(model.add_points(((-d,-d,1),(d,-d,1),(d,d,1),(-d,d,1))))
        plan = plan_intersections(model,(plate,side),policy="connect")
        strip, = [item for item in plan.arrangements if item.face_id==side]
        assert sorted(len(cell.outer) for cell in strip.cells)==[4,5]
        apply_intersections(model,plan,policy="connect")
        saved = to_dict(model)
        model = from_dict(saved)
        assert to_dict(model)==saved and not model.validate_topology()
        assert all(model.edges[edge]==record for edge,record in source.items())
        children = [ref.id for ref in model.resolve_ref(EntityRef("face",side))]
        assert len(children)==2
        assert all(type(MaterialDomain.from_model(model,child)._r4_trim_certificate()) is CylinderTrim for child in children)


@pytest.mark.parametrize("height,hole_origin", [(.25, .25), (1.75, 0.)])
def test_full_transverse_cap_preserves_original_hole_after_reload(height, hole_origin):
    model, plate, side = model_pair(height=height, holed=True)
    hole_edge_ids = {use.edge for use in model.faces[side].holes[0]}
    operands = tuple(model.handle("face", face) for face in (plate, side))
    with experimental_angular_patch(), experimental_trim_membership():
        first = query_intersection(model, *operands)
        second = query_intersection(model, *operands[::-1])
        assert first.kind.value == second.kind.value == "cross", first.diagnostics
        assert len(first.components) == len(second.components) == 1
        plan = plan_intersections(model, (plate, side), policy="connect")
        source = next(a for a in plan.arrangements if a.face_id == side)
        assert sorted(len(cell.holes) for cell in source.cells) == [0, 1]
        apply_intersections(model, plan, policy="connect")
        document = to_dict(model)
        reloaded = from_dict(document)
        children = [reloaded.faces[ref.id] for ref in reloaded.resolve_ref(EntityRef("face", side))]
        with_hole, = [face for face in children if face.holes]
        assert len(children) == 2 and len(with_hole.holes) == 1
        assert with_hole.surface.origin[2] == hole_origin
        assert {use.edge for use in with_hole.holes[0]} == hole_edge_ids
        assert MaterialDomain.from_model(reloaded, with_hole.id)._r4_trim_certificate().holes
        assert not reloaded.validate_topology()
        assert to_dict(reloaded) == document


def test_full_cap_cannot_apply_a_hole_to_the_wrong_material_strip():
    from anygeometry.batch_intersections import _plan_content

    model, plate, side = model_pair(height=.25,holed=True)
    document = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model,(plate,side),policy="connect")
        arrangement = next(item for item in plan.arrangements if item.face_id==side)
        hole, = next(cell.holes for cell in arrangement.cells if cell.holes)
        cells = tuple(replace(cell,holes=() if cell.holes else (hole,)) for cell in arrangement.cells)
        forged = replace(plan,arrangements=tuple(replace(item,cells=cells) if item is arrangement else item
                                                for item in plan.arrangements))
        forged = replace(forged,content_checksum=_plan_content(forged))
        with pytest.raises(GeometryError,match="mapped strip does not retain the original holes"):
            apply_intersections(model,forged,policy="connect")
    assert to_dict(model)==document


def test_plane_cap_requires_its_planned_cylinder_occurrence():
    from anygeometry.batch_intersections import _plan_content

    model, plate, side = model_pair(height=.25,holed=True)
    document = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model,(plate,side),policy="connect")
        forged = replace(plan,arrangements=tuple(item for item in plan.arrangements if item.face_id!=side))
        forged = replace(forged,content_checksum=_plan_content(forged))
        with pytest.raises(GeometryError,match="plane cap path lacks its planned cylinder occurrence"):
            apply_intersections(model,forged,policy="connect")
    assert to_dict(model)==document


@pytest.mark.parametrize("start,sweep,exact_identity", [(0.,1.7,False),(1.7,-1.7,False),(0.,1.7,True),(0.,tau,False)])
def test_transverse_cap_through_hole_returns_two_source_bound_arcs(start, sweep, exact_identity):
    from anygeometry.predicates import IntersectionQualificationPolicy
    from anygeometry.r3_source_stations import experimental_source_station_identity
    from anygeometry.r4_trim_membership import OrthogonalCylinderTrim, classify_point

    model, plate, side = model_pair(start=start, sweep=sweep, holed=True)
    document = to_dict(model)
    operands = tuple(model.handle("face", face) for face in (plate, side))
    identity = experimental_source_station_identity() if exact_identity else nullcontext()
    with experimental_angular_patch(), experimental_trim_membership(), identity:
        trim = MaterialDomain.from_model(model,side)._r4_trim_certificate()
        first = query_intersection(model, *operands)
        second = query_intersection(model, *operands[::-1])
        limited = query_intersection(model, *operands, qualification=IntersectionQualificationPolicy(max_components=1))
        assert first.kind.value == second.kind.value == "cross", first.diagnostics
        assert limited.kind.value == "unclassified" and not limited.components
        assert not limited.certificate.complete
        assert first.certificate.complete and second.certificate.complete
        assert len(first.components) == len(second.components) == 2
        for component, swapped in zip(first.components,second.components,strict=True):
            event = component.cap_event
            assert validate_event(event,trim,component.analytic_curve,first.tolerance_used,lambda: None) is event
            assert event.source_vertices == swapped.cap_event.source_vertices
        expected = (((5,0,1),(4,3,1)),((3,4,1),(0,5,1)))
        if sweep<0:
            expected = tuple(span[::-1] for span in reversed(expected))
        assert tuple(component.cap_event.source_vertices for component in first.components) == expected
        plan = plan_intersections(model,(plate,side),policy="connect")
        assert to_dict(model) == document
        arrangement = next(a for a in plan.arrangements if a.face_id==side)
        assert sorted(len(cell.outer) for cell in arrangement.cells)==[8,8]
        assert not any(cell.holes for cell in arrangement.cells)
        applied = apply_intersections(model,plan,policy="connect")
        saved = to_dict(model)
        reloaded = from_dict(saved)
        cylinders = {ref.id for ref in reloaded.resolve_ref(EntityRef("face",side))}
        plates = {ref.id for ref in reloaded.resolve_ref(EntityRef("face",plate))}
        assert len(cylinders)==2
        sections = {frozenset(span) for span in expected}
        bound = []
        for handle in applied.joint_edges:
            edge_id = handle.id
            edge = reloaded.edges[edge_id]
            world = frozenset(tuple(reloaded.vertex_position(v)) for v in (edge.start,edge.end))
            if world in sections:
                owners = set(reloaded.faces_using_edge(edge_id))
                assert cylinders<=owners and owners.intersection(plates)
                bound.append(world)
        assert len(bound)==2 and set(bound)==sections
        for fid in cylinders:
            child = MaterialDomain.from_model(reloaded,fid)._r4_trim_certificate()
            assert type(child) is OrthogonalCylinderTrim
            low_child = child.heights[0]==0
            z_inside,z_in_notch = (.25,.75) if low_child else (1.75,1.25)
            assert classify_point(child,(3.5,3.5,z_inside),1e-8).state=="Interior"
            assert classify_point(child,(3.5,3.5,z_in_notch),1e-8).state=="Exterior"
            assert classify_point(child,(4.8,1.4,z_in_notch),1e-8).state=="Interior"
            assert classify_point(child,(4,3,z_in_notch),1e-8).state=="Boundary"
            projected,uv,distance = reloaded.project_to_face(fid,(sqrt(12.5),sqrt(12.5),z_in_notch))
            closest_height = .5 if low_child else 1.5
            assert tuple(projected)==pytest.approx((sqrt(12.5),sqrt(12.5),closest_height))
            assert distance==pytest.approx(.25)
            domain = MaterialDomain.from_model(reloaded,fid)
            assert domain.contains_loop(domain.boundaries[0],uv,1e-8)
            assert not domain.contains_loop(domain.boundaries[0],uv,1e-8,boundary=False)
        assert to_dict(reloaded)==saved
        assert not reloaded.validate_topology()


def test_two_caps_through_one_hole_separate_both_middle_material_components():
    from anygeometry.r4_trim_membership import classify_point

    model, lower, side = model_pair(height=.75,holed=True)
    upper = model.add_plate(model.add_points([(-8,-8,1.25),(8,-8,1.25),(8,8,1.25),(-8,8,1.25)]))
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model,(lower,side,upper),policy="connect")
        arrangement = next(a for a in plan.arrangements if a.face_id==side)
        assert sorted(len(cell.outer) for cell in arrangement.cells)==[4,4,8,8]
        apply_intersections(model,plan,policy="connect")
        reloaded = from_dict(to_dict(model))
        children = [MaterialDomain.from_model(reloaded,ref.id)._r4_trim_certificate()
                    for ref in reloaded.resolve_ref(EntityRef("face",side))]
        assert len(children)==4 and all(certificate is not None for certificate in children)
        for point in ((4.8,1.4,1.),(1.4,4.8,1.)):
            assert sum(classify_point(certificate,point,1e-8).state=="Interior" for certificate in children)==1
        assert all(classify_point(certificate,(3.5,3.5,1.),1e-8).state=="Exterior" for certificate in children)
        assert not reloaded.validate_topology()


def test_missing_through_hole_section_refuses_without_mutation():
    from anygeometry.batch_intersections import _plan_content
    from anygeometry.r4_generated_event import CapTraceEvent

    model, plate, side = model_pair(height=1.,holed=True)
    document = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model,(plate,side),policy="connect")
        cylinder = next(item for item in plan.arrangements if item.face_id==side)
        target = next(path.event for path in cylinder.paths if type(path.event) is CapTraceEvent)
        arrangements = tuple(replace(item,paths=tuple(
            replace(path,event=None) if type(path.event) is CapTraceEvent and path.event.rays==target.rays
            else path for path in item.paths)) for item in plan.arrangements)
        forged = replace(plan,arrangements=arrangements)
        forged = replace(forged,content_checksum=_plan_content(forged))
        with pytest.raises(GeometryError,match="notched cap differs from the live source section set"):
            apply_intersections(model,forged,policy="connect")
    assert to_dict(model)==document


@pytest.mark.parametrize("holed", [False, True])
@pytest.mark.parametrize("rehash", [False, True])
def test_all_cap_events_are_required_for_angular_application(holed, rehash, monkeypatch):
    from anygeometry import material_arrangement, surfaces
    from anygeometry.batch_intersections import _plan_content

    model, plate, side = model_pair(height=1., holed=holed)
    original = to_dict(model)

    def legacy_angle(*_args):
        pytest.fail("missing source proof reached the legacy angular child decision")

    monkeypatch.setattr(surfaces, "_angle_on_sweep", legacy_angle)
    monkeypatch.setattr(material_arrangement, "_angle_on_sweep", legacy_angle)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, (plate, side), policy="connect")
        assert sum(path.event is not None for arrangement in plan.arrangements
                   for path in arrangement.paths) == (4 if holed else 2)
        arrangements = tuple(replace(arrangement, paths=tuple(
            replace(path, event=None) if path.event is not None else path
            for path in arrangement.paths)) for arrangement in plan.arrangements)
        altered = replace(plan, arrangements=arrangements)
        assert _plan_content(altered) != plan.content_checksum
        if rehash:
            altered = replace(altered, content_checksum=_plan_content(altered))
            reason = "angular child requires a certified source arrangement"
        else:
            reason = "analytic content binding changed"
        with pytest.raises(GeometryError, match=reason):
            apply_intersections(model, altered, policy="connect")
    assert to_dict(model) == original


@pytest.mark.parametrize("height,sections,children_count", [(.25,1,2),(.75,2,3)])
def test_later_cut_reuses_the_reloaded_notched_boundary(height, sections, children_count):
    model, plate, side = model_pair(height=1.,holed=True)
    with experimental_angular_patch(), experimental_trim_membership():
        initial = apply_intersections(model,plan_intersections(model,(plate,side),policy="connect"),policy="connect")
        model = from_dict(to_dict(model))
        old_arcs = {handle.id for handle in initial.joint_edges if type(model.edges[handle.id].curve) is Arc}
        lower, = [ref.id for ref in model.resolve_ref(EntityRef("face",side))
                  if MaterialDomain.from_model(model,ref.id)._r4_trim_certificate().heights[0]==0]
        cutter = model.add_plate(model.add_points([(-8,-8,height),(8,-8,height),(8,8,height),(-8,8,height)]))
        result = query_intersection(model,model.handle("face",lower),model.handle("face",cutter))
        assert result.kind.value=="cross" and result.certificate.complete
        assert len(result.components)==sections
        plan = plan_intersections(model,(lower,cutter),policy="connect")
        arrangement = next(item for item in plan.arrangements if item.face_id==lower)
        assert len(arrangement.cells)==children_count
        apply_intersections(model,plan,policy="connect")
        saved = to_dict(model)
        model = from_dict(saved)
        new_children = model.resolve_ref(EntityRef("face",lower))
        assert len(new_children)==children_count
        assert len(old_arcs)==2 and old_arcs<=set(model.edges)
        assert all(MaterialDomain.from_model(model,child.id)._r4_trim_certificate() is not None for child in new_children)
        assert not model.validate_topology() and to_dict(model)==saved


@pytest.mark.parametrize("exact_identity", [False,True])
def test_original_cylinder_cap_replay_reuses_the_saved_declared_edges(exact_identity):
    from anygeometry.r3_source_stations import experimental_source_station_identity
    from anygeometry.r4_retained_caps import existing_retained_cap_pairs

    model, plate, side = model_pair(height=1.,holed=True)
    identity = experimental_source_station_identity() if exact_identity else nullcontext()
    with experimental_angular_patch(), experimental_trim_membership(), identity:
        initial = apply_intersections(model,plan_intersections(model,(plate,side),policy="connect"),policy="connect")
        saved = to_dict(model)
        model = from_dict(saved)
        plate_faces = tuple(ref.id for ref in model.resolve_ref(EntityRef("face",plate)))
        cylinder_faces = tuple(ref.id for ref in model.resolve_ref(EntityRef("face",side)))
        joints = sorted(handle.id for handle in initial.joint_edges)
        assert len(joints)==2
        peer = next(fid for fid in model.faces_using_edge(joints[0]) if fid in plate_faces)
        subset = {fid:MaterialDomain.from_model(model,fid) for fid in (*cylinder_faces,peer)}
        assert existing_retained_cap_pairs(model,subset,lambda: None)=={}
        for faces in ((*plate_faces,*cylinder_faces),(*reversed(cylinder_faces),*reversed(plate_faces))):
            replay = plan_intersections(model,faces,policy="connect")
            assert list(replay.existing_cap_edges)==joints
            outcome = apply_intersections(model,replay,policy="connect")
            assert outcome.reused
            assert sorted(handle.id for handle in outcome.joint_edges)==joints
            assert to_dict(model)==saved


def test_transverse_cap_on_hole_level_refuses_without_partial_sections():
    model, plate, side = model_pair(height=.5, holed=True)
    with experimental_angular_patch(), experimental_trim_membership():
        result = query_intersection(model,model.handle("face",plate),model.handle("face",side))
    assert result.kind.value == "unclassified" and not result.components
    assert "cylindrical hole's axial clearance band" in result.diagnostics[0]


def test_equal_rounded_curves_have_distinct_authored_endpoint_events():
    # The endpoint rays straddle the y-axis. Their angles differ by under
    # one binary64 ulp; both public records consequently end at the same
    # rounded angle, exactly as in the rounded-junction counterexample.
    with experimental_angular_patch(), experimental_trim_membership():
        left, original = clipping(*model_pair(endpoint_x=2.**-60))
        right, _ = clipping(*model_pair(endpoint_x=-2.**-60))
        ca,ea = left
        cb,eb = right
        assert ca is not cb and definition_checksum(ca) == definition_checksum(cb)
        assert ea.rays[1].x > 0 > eb.rays[1].x
        assert ea.angles[1].hi < eb.angles[1].lo
        assert ea != eb
        with pytest.raises(R4SupportRefusal, match="source binding"):
            validate_event(ea,original._r4_trim_certificate(),cb,1e-8,lambda: None)


def test_reversal_and_source_tampering():
    with experimental_angular_patch(), experimental_trim_membership():
        (curve,event), domain = clipping(*model_pair())
        reversed_event = event.reversed()
        trim = domain._r4_trim_certificate()
        validate_event(reversed_event,trim,reversed_event.curve,1e-8,lambda: None)
        assert reversed_event.rays == event.rays[::-1]
        assert reversed_event.source_vertices == event.source_vertices[::-1]
        changed = replace(event,source=replace(event.source,height=Fraction(3,2)))
        with pytest.raises(R4SupportRefusal, match="equation"):
            validate_event(changed,trim,curve,1e-8,lambda: None)
        changed = replace(event,endpoints=event.endpoints[::-1])
        with pytest.raises(R4SupportRefusal, match="endpoint"):
            validate_event(changed,trim,curve,1e-8,lambda: None)


def test_tiny_native_overhang_is_never_incidence():
    # Binary pi/2 lies strictly below the exact y-axis angle.
    model, plate, side = model_pair(sweep=pi/2)
    before = model.revision
    with experimental_angular_patch(), experimental_trim_membership():
        (curve,event), domain = clipping(model,plate,side)
        upper = event.endpoints[1]
        assert upper.kind == "native" and upper.native_parameter == 1
        assert upper.source_parameter.lo == upper.source_parameter.hi == 1
        assert upper.angle.lo == upper.angle.hi == Fraction(pi/2)
        assert upper.world[0].lo > 0 and upper.authored_vertex is None and upper.ray is None
        assert upper.membership == "Boundary"
        assert event.endpoints[0].kind == "authored_ruling" and event.endpoints[0].native_parameter == 0
        assert upper.station_key != event.endpoints[0].station_key
        validate_event(event,domain._r4_trim_certificate(),curve,1e-8,lambda: None)
        reversed_event = event.reversed()
        assert reversed_event.endpoints[0].station_key == upper.station_key
        validate_event(reversed_event,domain._r4_trim_certificate(),reversed_event.curve,1e-8,lambda: None)
    assert model.revision == before


@pytest.mark.parametrize(("start","sweep"), ((.25,1.), (1.25,-1.), (tau+.25,1.)))
def test_two_distinct_native_stations_have_exact_parameters_and_interior_membership(start,sweep):
    with experimental_angular_patch(), experimental_trim_membership():
        (curve,event), domain = clipping(*model_pair(start=start,sweep=sweep))
        assert event.rays == event.source_vertices == (None,None)
        assert tuple(p.native_parameter for p in event.endpoints) == (0,1)
        assert tuple(p.angle.lo for p in event.endpoints) == (Fraction(start),Fraction(start)+Fraction(sweep))
        assert all(p.membership == "Interior" and p.kind == "native" for p in event.endpoints)
        assert event.endpoints[0].station_key != event.endpoints[1].station_key
        changed = replace(event.endpoints[0],native_parameter=Fraction(1))
        with pytest.raises(R4SupportRefusal, match="endpoint"):
            validate_event(replace(event,endpoints=(changed,event.endpoints[1])),
                           domain._r4_trim_certificate(),curve,1e-8,lambda: None)


def test_disjoint_native_interval_and_zero_length_contact_are_distinct():
    with experimental_angular_patch(), experimental_trim_membership():
        assert clipping(*model_pair(start=-1.,sweep=.5))[0] is None
        with pytest.raises(R4SupportRefusal, match="point record"):
            clipping(*model_pair(start=-1.,sweep=1.))


def test_projected_native_endpoint_in_band_but_authored_ruling_outside_refuses():
    tolerance = Fraction(1e-8)
    theta = Fraction(1.95e-9)
    scale = 1 + 2.**-31
    radius, authored = Fraction(5), 5*Fraction(scale)
    # Projected distance is 2R*sin(theta/2) < R*theta. The actual
    # authored ruling has a radial displacement as well. A sine-series
    # lower bound proves its squared distance strictly exceeds tol².
    assert radius*theta < tolerance
    sine_lower = theta/2 - (theta/2)**3/6
    assert (authored-radius)**2 + 4*authored*radius*sine_lower**2 > tolerance**2
    model,plate,side = model_pair(start=float(theta),radial_scale=scale)
    before = model.revision
    with experimental_angular_patch(), experimental_trim_membership(), pytest.raises(
            R4SupportRefusal, match="no certified common") as caught:
        clipping(model,plate,side)
    assert caught.value.native_parameter == 0
    assert model.revision == before


def test_native_output_preference_is_conditional_on_the_clipped_curve_error():
    with experimental_angular_patch(), experimental_trim_membership():
        just_beyond = nextafter(pi/2, inf)
        (near,near_event), _ = clipping(*model_pair(sweep=just_beyond))
        assert near.sweep_angle == just_beyond
        assert near_event.angles[1].hi < Fraction(just_beyond)
        assert 0 < near_event.curve_error <= Fraction(1e-8)
        (far,_), _ = clipping(*model_pair(sweep=1.7))
        assert far.sweep_angle == pi/2


def test_strict_height_and_finite_plate_proof():
    with experimental_angular_patch(), experimental_trim_membership():
        with pytest.raises(R4SupportRefusal, match="axial end"):
            clipping(*model_pair(height=0.))
        assert clipping(*model_pair(height=-1.))[0] is None
        assert clipping(*model_pair(bounds=(7.,8.)))[0] is None
        with pytest.raises(R4SupportRefusal, match="partial plate"):
            clipping(*model_pair(bounds=(-1.,6.)))


@pytest.mark.parametrize("left,reverse_sweep",[(2,False),(3,False),(3,True)])
def test_partial_plate_queries_bind_the_finite_plate_side_in_both_operand_orders(left,reverse_sweep):
    from anygeometry.predicates import IntersectionKind
    from anygeometry.r4_partial_plate_cap import PartialPlateCapTrace, PlateCapEndpoint

    points = ((left,-8,1),(8,-8,1),(8,8,1),(left,8,1))
    start,sweep = (1.7,-1.7) if reverse_sweep else (0,1.7)
    model,plate,side = model_pair(start=start,sweep=sweep,plate_points=points)
    before = to_dict(model)
    model = from_dict(before)
    operands = model.handle("face",side),model.handle("face",plate)
    with experimental_angular_patch(),experimental_trim_membership():
        direct = query_intersection(model,*operands)
        reverse = query_intersection(model,*operands[::-1])
        assert direct.kind is reverse.kind is IntersectionKind.CROSS,direct.diagnostics
        component, = direct.components
        swapped, = reverse.components
        assert component.cap_event==swapped.cap_event and direct.certificate==reverse.certificate
        event = component.cap_event
        assert type(event) is PartialPlateCapTrace and event.curve_error<=Fraction(direct.tolerance_used)
        ruling,port = event.endpoints[::-1] if reverse_sweep else event.endpoints
        assert ruling.kind=="authored_ruling" and ruling.authored_vertex==(5,0,1)
        assert type(port) is PlateCapEndpoint and port.membership=="Interior"
        station = port.plate_station
        edge = model.edges[station.edge]
        assert station.edge in {use.edge for use in model.faces[plate].loop}
        assert {station.start,station.end}=={tuple(model.vertex_position(v)) for v in (edge.start,edge.end)}
        assert component.witnesses[0 if reverse_sweep else 1]==pytest.approx((left,sqrt(25-left**2),1))
        if left==3:
            assert station.parameter.lo==station.parameter.hi==Fraction(3,4)
            assert port.authored_vertex==(3,4,1)
            plan = plan_intersections(model,(side,plate),policy="connect")
            contact, = plan.interior_contacts
            assert contact.event==event and not plan.arrangements
        else:
            assert 0<station.parameter.lo<station.parameter.hi<1 and port.authored_vertex is None
            plan = plan_intersections(model,(side,plate),policy="connect")
            contact, = plan.interior_contacts
            assert contact.event==event and not plan.arrangements
    assert to_dict(model)==before


@pytest.mark.parametrize("reverse", [False, True])
def test_partial_plate_joint_keeps_both_boundary_vertex_ids_on_reload(reverse):
    from copy import deepcopy

    from anygeometry.serialization import _checksum

    start, sweep = (1.7, -1.7) if reverse else (0, 1.7)
    model, plate, side = model_pair(start=start, sweep=sweep,
        plate_points=((3,-8,1),(8,-8,1),(8,8,1),(3,8,1)))
    owners = tuple(sorted((side, plate)))
    operands = (plate, side) if reverse else (side, plate)
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(model, operands, policy="connect")
        assert set(model.faces)==set(owners)
        apply_intersections(model, plan, policy="connect")

    saved = to_dict(model)
    loaded = from_dict(saved)
    assert to_dict(loaded)==saved
    assert loaded.validate_topology()==()
    assert set(loaded.faces)==set(owners)
    edge, = loaded.interior_edges
    joint = loaded.interior_edges[edge]
    assert joint.face_ids==owners and len(set(joint.vertex_ids))==2
    curve = loaded.edges[edge].curve
    assert type(curve) is RationalConicSpan
    expected = ((3,4,1),(5,0,1)) if reverse else ((5,0,1),(3,4,1))
    assert tuple(curve.exact_point(t) for t in (0,1))==expected==joint.vertex_points
    for vertex, port in zip(joint.vertex_ids, joint.provenance.endpoint_stations, strict=True):
        owner = plate if port.plate_side is not None else side
        anchor = port.plate_side or port.ruling
        source = EntityRef("edge", anchor.edge_id)
        children = {ref.id for ref in loaded.resolve_ref(source)}
        assert len(children)==2
        assert children.issubset({use.edge for use in loaded.faces[owner].loop})
        assert all(vertex in (loaded.edges[child].start, loaded.edges[child].end) for child in children)
        other = side if owner==plate else plate
        assert all(vertex not in (loaded.edges[use.edge].start, loaded.edges[use.edge].end)
                   for use in loaded.faces[other].loop)
    with experimental_angular_patch(), experimental_trim_membership():
        repeat = plan_intersections(loaded, operands[::-1], policy="connect")
        assert repeat.existing_cap_edges==(edge,) and not repeat.interior_contacts
        apply_intersections(loaded, repeat, policy="connect")
    assert to_dict(loaded)==saved

    tampered = deepcopy(saved)
    endpoint, = (port for port in tampered["interior_edges"][0]["provenance"]["endpoints"]
                 if "plate_side" in port)
    endpoint["plate_side"]["parameter"] = "1/5"
    tampered["checksum"] = _checksum(tampered)
    with pytest.raises(GeometryError, match="does not replay from its original side"):
        from_dict(tampered)


@pytest.mark.parametrize("reverse", [False,True])
def test_algebraic_plate_joint_persists_the_shared_source_root(reverse):
    from copy import deepcopy

    from anygeometry.algebraic_trim_span import AlgebraicTrimSpan
    from anygeometry.joint_edges import query_joint_edge
    from anygeometry.serialization import _checksum

    start,sweep = (1.7,-1.7) if reverse else (0,1.7)
    model,plate,side = model_pair(start=start,sweep=sweep,
        plate_points=((2,-8,1),(8,-8,1),(8,8,1),(2,8,1)))
    with experimental_angular_patch(), experimental_trim_membership():
        forward = plan_intersections(model,(side,plate),policy="connect")
        swapped = plan_intersections(model,(plate,side),policy="connect")
        assert forward.interior_contacts==swapped.interior_contacts
        outcome = apply_intersections(model,swapped,policy="connect")
    handle, = outcome.joint_edges
    saved = to_dict(model)
    loaded = from_dict(saved)
    assert loaded.validate_topology()==() and to_dict(loaded)==saved
    assert set(loaded.faces)=={side,plate}
    joint = loaded.interior_edges[handle.id]
    assert query_joint_edge(loaded,handle.id).declared
    assert len(query_joint_edge(loaded,handle.id).sheets)==2 and len(set(joint.vertex_ids))==2
    index = 0 if reverse else 1
    vertex = joint.vertex_ids[index]
    x,y,z = joint.vertex_points[index]
    assert x==2 and z==1 and y*y!=21 and float(y)==pytest.approx(sqrt(21))
    anchor = joint.provenance.endpoint_stations[index].plate_side
    refs = loaded.resolve_ref(EntityRef("edge",anchor.edge_id))
    assert len(refs)==2
    for ref in refs:
        child = loaded.edges[ref.id]
        assert vertex in (child.start,child.end) and type(child.curve) is AlgebraicTrimSpan
        root = child.curve.stations[int(child.end==vertex)]
        assert root.polynomial==(43,-256,256)
    assert type(loaded.edges[handle.id].curve) is AlgebraicTrimSpan
    with experimental_angular_patch(), experimental_trim_membership():
        repeat = plan_intersections(loaded,(side,plate),policy="connect")
        assert repeat.existing_cap_edges==(handle.id,)
        assert apply_intersections(loaded,repeat,policy="connect").reused
    assert to_dict(loaded)==saved
    tampered = deepcopy(saved)
    tampered["interior_edges"][0]["provenance"]["endpoints"][index]["plate_side"]["station_binding"] = "0"*64
    tampered["checksum"] = _checksum(tampered)
    with pytest.raises(GeometryError,match="do not tile the bound source station"):
        from_dict(tampered)


@pytest.mark.parametrize("same_side,reverse", [(True,False),(True,True),(False,False)])
def test_partial_plate_joint_partitions_the_plate_at_two_exact_ports(same_side,reverse):
    from copy import deepcopy

    from anygeometry.joint_edges import query_joint_edge
    from anygeometry.serialization import _checksum

    model = GeometryModel()
    a,b,c,d,e,f = model.add_points([(x,y,z) for z in (0,2) for x,y in ((3,-4),(5,0),(3,4))])
    loop = (OrientedEdge(model.add_arc(a,b,c),True), OrientedEdge(model.add_line(c,f),True),
            OrientedEdge(model.add_arc(d,e,f),False), OrientedEdge(model.add_line(a,d),False))
    start,sweep = (1,-2) if reverse else (-1,2)
    side = model.add_face_from_loop(loop, surface=Cylinder((0,0,0),(0,0,1),(1,0,0),5,2,start,sweep))
    extent = (4,-8,8) if same_side else (3,-3,3)
    x,low,high = extent
    plate = model.add_plate(model.add_points(((x,low,1),(8,low,1),(8,high,1),(x,high,1))))
    expected = ((4,3,1),(4,-3,1)) if reverse else ((4,-3,1),(4,3,1))
    with experimental_angular_patch(), experimental_trim_membership():
        first = plan_intersections(model,(plate,side),policy="connect")
        second = plan_intersections(model,(side,plate),policy="connect")
        assert first.interior_contacts==second.interior_contacts
        outcome = apply_intersections(model,second,policy="connect")
    edge, = (handle.id for handle in outcome.joint_edges)
    saved = to_dict(model)
    loaded = from_dict(saved)
    assert loaded.validate_topology()==() and to_dict(loaded)==saved
    assert loaded.faces[side].loop==loop
    children = tuple(ref.id for ref in loaded.resolve_ref(EntityRef("face",plate)))
    assert len(children)==2 and set(children)==set(loaded.faces_using_edge(edge))
    assert set(loaded.faces)=={side,*children}
    uses = [use for child in children for use in loaded.faces[child].loop if use.edge==edge]
    assert {use.forward for use in uses}=={False,True} and len(uses)==2
    joint = loaded.interior_edges[edge]
    assert joint.face_ids==(side,) and joint.vertex_points==expected and len(set(joint.vertex_ids))==2
    assert query_joint_edge(loaded,edge).declared and len(query_joint_edge(loaded,edge).sheets)==2
    for vertex, port in zip(joint.vertex_ids,joint.provenance.endpoint_stations,strict=True):
        descendants = {ref.id for ref in loaded.resolve_ref(EntityRef("edge",port.plate_side.edge_id))}
        assert len(descendants)==(4 if same_side else 2)
        assert sum(vertex in (loaded.edges[child].start,loaded.edges[child].end) for child in descendants)==2
    with experimental_angular_patch(), experimental_trim_membership():
        plan = plan_intersections(loaded,(*children,side),policy="connect")
        assert plan.existing_cap_edges==(edge,)
        assert apply_intersections(loaded,plan,policy="connect").reused
    assert to_dict(loaded)==saved

    tampered = deepcopy(saved)
    tampered["interior_edges"][0]["provenance"]["endpoints"][0]["plate_side"]["parameter"] = "1/7"
    tampered["checksum"] = _checksum(tampered)
    with pytest.raises(GeometryError, match="does not replay from its original side"):
        from_dict(tampered)


def test_partial_plate_can_keep_two_arcs_on_one_cylinder_sector():
    from anygeometry.predicates import IntersectionKind, IntersectionQualificationPolicy

    # The finite plate edge x+y=6 meets the circle twice, excluding its center arc.
    points = ((-8,-8,1),(8,-8,1),(8,-2,1),(-8,14,1))
    model,plate,side = model_pair(plate_points=points)
    operands = model.handle("face",side),model.handle("face",plate)
    with experimental_angular_patch(),experimental_trim_membership():
        direct = query_intersection(model,*operands)
        reverse = query_intersection(model,*operands[::-1])
        assert direct.kind is reverse.kind is IntersectionKind.CROSS,direct.diagnostics
        assert len(direct.components)==len(reverse.components)==2
        assert tuple(c.cap_event for c in direct.components)==tuple(c.cap_event for c in reverse.components)
        first,second = direct.components
        high,low = (6+sqrt(14))/2,(6-sqrt(14))/2
        assert first.witnesses[1]==pytest.approx((high,low,1))
        assert second.witnesses[0]==pytest.approx((low,high,1))
        ports = first.cap_event.endpoints[1],second.cap_event.endpoints[0]
        assert ports[0].plate_station.edge==ports[1].plate_station.edge and ports[0].station_key!=ports[1].station_key
        limited = query_intersection(model,*operands,qualification=IntersectionQualificationPolicy(max_components=1))
        assert limited.kind is IntersectionKind.UNCLASSIFIED and not limited.components


@pytest.mark.parametrize("reverse", [False,True])
def test_partial_plate_persists_two_disjoint_joints_as_one_complete_section(reverse):
    from copy import deepcopy

    from anygeometry.joint_edges import query_joint_edge
    from anygeometry.serialization import _checksum

    start,sweep = (1.7,-1.7) if reverse else (0,1.7)
    model,plate,side = model_pair(start=start,sweep=sweep,
        plate_points=((-8,-8,1),(8,-8,1),(8,-1,1),(-8,15,1)))
    expected = (((5,0,1),(4,3,1)),((3,4,1),(0,5,1)))
    if reverse:
        expected = tuple(ends[::-1] for ends in expected[::-1])
    with experimental_angular_patch(), experimental_trim_membership():
        forward = plan_intersections(model,(side,plate),policy="connect")
        backward = plan_intersections(model,(plate,side),policy="connect")
        assert forward.interior_contacts==backward.interior_contacts
        assert len(forward.interior_contacts)==2 and not forward.arrangements
        outcome = apply_intersections(model,backward,policy="connect")
    ids = tuple(handle.id for handle in outcome.joint_edges)
    assert len(ids)==2
    saved = to_dict(model)
    loaded = from_dict(saved)
    assert loaded.validate_topology()==() and to_dict(loaded)==saved
    assert set(loaded.faces)=={side,plate}
    records = tuple(loaded.interior_edges[edge] for edge in ids)
    assert tuple(record.vertex_points for record in records)==expected
    vertex_ids = {vertex for record in records for vertex in record.vertex_ids}
    assert len(vertex_ids)==4
    assert all(record.face_ids==tuple(sorted((side,plate))) for record in records)
    assert records[0].provenance.section_group==records[1].provenance.section_group is not None
    assert all(query_joint_edge(loaded,edge).declared and len(query_joint_edge(loaded,edge).sheets)==2
               for edge in ids)
    ports = [(vertex,port.plate_side) for record in records
             for vertex,port in zip(record.vertex_ids,record.provenance.endpoint_stations,strict=True)
             if port.plate_side is not None]
    assert len(ports)==2 and ports[0][1].edge_id==ports[1][1].edge_id
    descendants = {ref.id for ref in loaded.resolve_ref(EntityRef("edge",ports[0][1].edge_id))}
    assert len(descendants)==3
    assert all(sum(vertex in (loaded.edges[edge].start,loaded.edges[edge].end) for edge in descendants)==2
               for vertex,_ in ports)
    with experimental_angular_patch(), experimental_trim_membership():
        repeat = plan_intersections(loaded,(side,plate),policy="connect")
        assert repeat.existing_cap_edges==ids and not repeat.interior_contacts
        assert apply_intersections(loaded,repeat,policy="connect").reused
    assert to_dict(loaded)==saved

    with pytest.raises(GeometryError,match="section group is incomplete"):
        loaded.remove_interior_edge(ids[0])
    assert to_dict(loaded)==saved
    tampered = deepcopy(saved)
    tampered["interior_edges"].pop()
    tampered["checksum"] = _checksum(tampered)
    with pytest.raises(GeometryError,match="section group is incomplete"):
        from_dict(tampered)


def test_partial_plate_disk_intersection_can_miss_the_finite_cylinder():
    from anygeometry.predicates import IntersectionKind

    model,plate,side = model_pair(plate_points=((-4,-8,1),(-1,-8,1),(-1,8,1),(-4,8,1)))
    with experimental_angular_patch(),experimental_trim_membership():
        result = query_intersection(model,model.handle("face",side),model.handle("face",plate))
        assert result.kind is IntersectionKind.DISJOINT and not result.components
        assert not plan_intersections(model,(side,plate),policy="connect").arrangements


def test_partial_plate_contact_at_an_existing_corner_requires_corner_incidence():
    from anygeometry.predicates import IntersectionKind

    model,plate,side = model_pair(plate_points=((3,-8,1),(8,-8,1),(8,4,1),(3,4,1)))
    before = to_dict(model)
    with experimental_angular_patch(),experimental_trim_membership():
        result = query_intersection(model,model.handle("face",side),model.handle("face",plate))
        assert result.kind is IntersectionKind.UNCLASSIFIED and not result.components
        assert any("authored side interior" in diagnostic for diagnostic in result.diagnostics)
    assert to_dict(model)==before


def test_pair_reversal_binds_same_plane_and_cylinder_and_cancellation_propagates():
    model, plate, side = model_pair()
    with experimental_angular_patch(), experimental_trim_membership():
        plane, cylinder = (MaterialDomain.from_model(model,n) for n in (plate,side))
        first, = _pair_paths(plane,cylinder,model,1e-8,lambda: None,cap_events=True)
        second, = _pair_paths(cylinder,plane,model,1e-8,lambda: None,cap_events=True)
        assert first == second
        def cancel():
            raise GeometryError("cancelled during cap clipping")
        with pytest.raises(GeometryError, match="cancelled during cap clipping"):
            clipping(model,plate,side,cancel)



def test_volume_cut_witness_uses_the_authored_cylinder_trim():
    from anygeometry.volume_cut import BoxVolume, _strictly_inside, apply_volume_cut, plan_volume_cut

    model, _plate, side = model_pair(sweep=pi / 2, height=9., holed=True)
    checksum = to_dict(model)["checksum"]
    with experimental_angular_patch(), experimental_trim_membership():
        domain = MaterialDomain.from_model(model, side)
        assert domain._r4_trim_certificate() is not None
        tolerance = 2.**-55
        offset = 5. * 2.**-47
        assert _strictly_inside(domain, (5., offset, 1.), tolerance)
        assert not _strictly_inside(domain, (5., -offset, 1.), tolerance)
        assert not _strictly_inside(domain, (5., 0., 1.), tolerance)
        assert not _strictly_inside(domain, (5.25, offset, 1.), tolerance)
        assert not _strictly_inside(domain, (3.6, sqrt(25. - 3.6**2), 1.), 1e-12)

        volume = BoxVolume((-1., -1., -1.), (6., 6., 3.))
        result = apply_volume_cut(model, plan_volume_cut(model, volume))
        (face,) = result.closure.working_model.faces.values()
        assert isinstance(face.surface, Cylinder)
        assert len(face.holes) == 1
    assert to_dict(model)["checksum"] == checksum
