"""Certified cylinder child chart rebasing, positivity and source validity."""
from dataclasses import replace
from fractions import Fraction as F
from math import pi,nextafter

import pytest
from anygeometry import GeometryError
from anygeometry.r4_child_support import StripSource,_angular_move,prepare_strips,rebase_strip
from anygeometry.r4_cylinder_ordering import _world_for_local
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.material_arrangement import MaterialDomain
from test_r4_generated_event import model_pair

def strip_model(reverse,sweep_sign,extent=pi/2):
    from test_r4_trim_membership import _sector
    from anygeometry.surfaces import Cylinder
    model,fid=_sector(reverse=reverse)
    face=model.faces[fid]
    if sweep_sign<0 or extent!=pi/2:
        s=face.surface
        surface=Cylinder(s.origin,s.axis,s.radial_direction,s.radius,s.height,
                         extent if sweep_sign<0 else 0.,sweep_sign*extent)
        model._put_entity("face",replace(face,surface=surface))
    face=model.faces[fid]
    with experimental_trim_membership():
        ordering=MaterialDomain.from_model(model,fid)._r4_cylinder_ordering()
    corners={}
    caps={}
    for use,native in zip(face.loop,ordering.native,strict=True):
        for point,key in zip(native.endpoints,native.keys(),strict=True):
            corners[_world_for_local(ordering,point)]=key
        if native.endpoints[0][2]==native.endpoints[1][2]:
            v=model.edges[use.edge].curve.via_vertex
            rays=frozenset(ray for ray,_ in native.keys())
            caps[native.endpoints[0][2],rays]=(use.edge,None,(v,tuple(map(F,model.vertex_position(v)))))
    move=_angular_move(ordering,F(1e-8),lambda:None)
    return model,face,StripSource(ordering,corners,ordering.trim.heights,caps,move)

@pytest.mark.parametrize("reverse",(False,True))
@pytest.mark.parametrize("sweep_sign",(1,-1))
def test_source_loop_rotation_preserves_angular_chart(reverse,sweep_sign):
    model,face,source=strip_model(reverse,sweep_sign)
    outer,support,_,corners=rebase_strip(model,face,face.loop,(),1e-8,source)
    assert support.start_angle==face.surface.start_angle and support.sweep_angle==face.surface.sweep_angle
    assert corners==(0,1,2,3)
    p=model.vertex_position(model.oriented_start_vertex(outer[0]))
    assert tuple(p)==((5.,0.,0.) if sweep_sign==1 else (0.,5.,0.))

def test_source_world_lookup_refuses_one_ulp_key_change():
    model,face,source=strip_model(False,1)
    corners=dict(source.corners)
    world,key=corners.popitem()
    changed=(F(nextafter(float(world[0]),float("inf"))),*world[1:])
    corners[changed]=key
    with pytest.raises(GeometryError,match="no exact source corner"):
        rebase_strip(model,face,face.loop,(),1e-8,replace(source,corners=corners))

def test_duplicate_cap_occurrence_and_negative_axial_carrier_refuse():
    from anygeometry import plan_intersections
    from anygeometry.r4_angular_patch import experimental_angular_patch
    from anygeometry.surfaces import Cylinder
    model,plate,fid=model_pair()
    with experimental_trim_membership(),experimental_angular_patch():
        plan=plan_intersections(model,(plate,fid),policy="connect")
        item=next(a for a in plan.arrangements if a.face_id==fid)
        path=next(p for p in item.paths if p.event is not None)
        duplicate=replace(item,paths=item.paths+(path,))
        with pytest.raises(GeometryError,match="duplicate cylinder cap occurrence"):
            prepare_strips(model,replace(plan,arrangements=(duplicate,)),lambda:None)
        def stop():
            raise RuntimeError("owned cancellation")
        with pytest.raises(RuntimeError,match="owned cancellation"):
            prepare_strips(model,plan,stop)
        face=model.faces[fid]
        s=face.surface
        reversed_height=Cylinder((0,0,2),s.axis,s.radial_direction,s.radius,-2.,s.start_angle,s.sweep_angle)
        model._put_entity("face",replace(face,surface=reversed_height))
        with pytest.raises(GeometryError,match="positive axial chart height"):
            prepare_strips(model,plan,lambda:None)

@pytest.mark.parametrize("sweep_sign",(1,-1))
def test_internal_authored_angular_cut_rebases_wider_carrier(sweep_sign):
    model,face,source=strip_model(False,sweep_sign,extent=1.7)
    _,child,_,_=rebase_strip(model,face,face.loop,(),1e-8,source)
    assert abs(child.sweep_angle)==pytest.approx(pi/2,abs=1e-15,rel=0)
    assert child.start_angle==pytest.approx(0. if sweep_sign>0 else pi/2,abs=1e-15,rel=0)
    assert abs(child.sweep_angle)<abs(face.surface.sweep_angle)
