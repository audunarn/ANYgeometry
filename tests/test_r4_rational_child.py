from dataclasses import replace
from fractions import Fraction as F
from math import atan2, dist, pi
import json

import pytest

from anygeometry import apply_intersections, from_dict, plan_intersections, to_dict
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_predicates import Canonical
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.nurbs import NurbsCurve
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import (
    TrimMembershipRefusal, certificate_for, classify_point, classify_station, experimental_trim_membership,
)
from test_r4_trim_membership import _sector


@pytest.fixture(params=(False, True))
def saved_document(request, tmp_path):
    model, face = _sector(reverse=request.param)
    edge = model.add_line(*model.add_points([(-6.,4.,1.),(6.,4.,1.)]))
    member = model.add_member((edge,))
    with experimental_trim_membership(), experimental_angular_patch():
        plan = plan_intersections(model,[model.handle("member",member),model.handle("face",face)],policy="connect")
        apply_intersections(model,plan,policy="connect")
    saved = tmp_path/"child.json"
    saved.write_text(json.dumps(to_dict(model)))
    return json.loads(saved.read_text())


def point(t):
    return 5*(1-t*t)/(1+t*t), 10*t/(1+t*t), F(1)


def upper_child(model, face):
    cap = next(model.edges[u.edge].curve for u in model.faces[face].loop
               if isinstance(model.edges[u.edge].curve,NurbsCurve))
    return min(cap.domain) == .5


def chart_oracle(u, upper, tolerance):
    # Independent exact enclosures for this saved sector, away from its other three boundaries.
    angle = F(u)*F(pi/2)
    for level in range(4):
        e = Canonical(level)
        si,co = e.sincos(angle)
        x,y = e.mul(5,co),e.mul(5,si)
        dd = e.add(e.square(e.sub(x,3)),e.square(e.sub(y,4)))
        side = e.sub(e.mul(3,y),e.mul(4,x))
        if dd.hi <= tolerance*tolerance:
            return "Boundary"
        if dd.lo > tolerance*tolerance and (side.lo > 0 or side.hi < 0):
            return "Interior" if (side.lo>0)==upper else "Exterior"
    raise AssertionError("oracle did not separate chart station")


def test_loaded_queries_both_sides_seam_tolerance_and_projection(saved_document, monkeypatch):
    model = from_dict(saved_document)
    for e in model.edges.values():
        if isinstance(e.curve,NurbsCurve):
            model.untag(e.ref,"r4_member_rational_cap")
    for name in ("face_trim_loops_uv","_project_builtin_face_many"):
        monkeypatch.setattr(type(model),name,lambda *a:pytest.fail("sampled trim route"))
    tight = F(1,2**55)
    with experimental_trim_membership(), experimental_angular_patch():
        for face in model.faces:
            upper = upper_child(model,face)
            domain = MaterialDomain.from_model(model,face)
            c = domain._r4_trim_certificate()
            inputs=[]; expected_points=[]
            for t in (F(1,4),F(1,2)-F(1,2**48),F(1,2),F(1,2)+F(1,2**48),F(3,4)):
                exact_point = point(t)
                expected = "Boundary" if t==F(1,2) else ("Interior" if (t>F(1,2))==upper else "Exterior")
                assert classify_point(c,exact_point,tight).state == expected
                xyz = tuple(map(float,exact_point))
                station=LinePath(xyz,(xyz[0],xyz[1],2.))
                flags = [domain.contains(station,0,tight,boundary=b) for b in (False,True)]
                assert flags == [expected=="Interior",expected!="Exterior"]
                uv = atan2(xyz[1],xyz[0])/c.support.sweep_angle,.5
                assert model.face_contains_uv(face,uv) == (chart_oracle(uv[0],upper,F(model.tolerance.length))!="Exterior")
                strict = chart_oracle(uv[0],upper,tight)
                assert domain.contains_loop(domain.boundaries[0],uv,tight) == (strict!="Exterior")
                q, _, d = model.project_to_face(face,xyz)
                if expected in ("Exterior","Boundary"):
                    assert tuple(q)==(3.,4.,1.)
                    assert d==dist(xyz,(3.,4.,1.))
                inputs.append(xyz); expected_points.append(tuple(q))
            batch = model.project_to_face_many(face,inputs)
            assert list(map(tuple,batch[0]))==expected_points
            with pytest.raises(TrimMembershipRefusal,match="rational_child_ordering"):
                domain._r4_cylinder_ordering()
            # A reversed cap retains its homogeneous definition and finite domain.
            path=next(p.curve for p in domain.boundaries[0] if isinstance(p.curve,NurbsCurve))
            for curve in (path,path.subcurve(1.,0.)):
                assert classify_station(c,curve,F(1,3),F(1,10**9)).state=="Boundary"


@pytest.mark.parametrize("mutation",["weight","control","domain","seam","hole","native_extent"])
def test_invalid_or_unqualified_saved_geometry_refuses(saved_document, mutation, monkeypatch):
    model=from_dict(saved_document)
    for saved_edge in model.edges.values():
        if isinstance(saved_edge.curve,NurbsCurve):
            model.untag(saved_edge.ref,"r4_member_rational_cap")
    fid=next(i for i in model.faces if upper_child(model,i))
    face=model.faces[fid]
    e=next(model.edges[u.edge] for u in face.loop if isinstance(model.edges[u.edge].curve,NurbsCurve))
    if mutation in ("weight","control","domain"):
        alter={"weight":{"weights":(1.,1.,1.)},
               "control":{"controls":(e.curve.controls[0],(4.99,5.,e.curve.controls[0][2]),e.curve.controls[-1])},
               "domain":{"domain":(.6,.9)}}[mutation]
        model._edges[e.id]=replace(e,curve=replace(e.curve,**alter))
    elif mutation=="seam":
        seam=next(model.edges[u.edge] for u in face.loop if tuple(model.vertex_position(model.edges[u.edge].end))==(3.,4.,1.))
        model._edges[seam.id]=replace(seam,end=e.start)
    elif mutation=="hole":
        model._faces[fid]=replace(face,holes=(face.loop,))
    else:
        model._faces[fid]=replace(face,surface=replace(face.surface,sweep_angle=.25))
    monkeypatch.setattr(type(model),"face_trim_loops_uv",lambda *a:pytest.fail("fallback"))
    with experimental_trim_membership():
        calls=[lambda:model.face_contains_uv(fid,(4.,.5)),lambda:model.project_to_face(fid,(0.,5.,1.)),
               lambda:model.project_to_face_many(fid,[(0.,5.,1.)])]
        if mutation!="native_extent":
            calls.append(lambda:certificate_for(model,fid))
        for call in calls:
            with pytest.raises(TrimMembershipRefusal,match="rational_(cap_membership|child_native_extent)"):
                call()
