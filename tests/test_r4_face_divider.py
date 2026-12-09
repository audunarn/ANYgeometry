"""Source-owned public face dividers on authored cylinders."""
from math import pi

import pytest

from anygeometry import Cylinder, GeometryModel, from_dict, to_dict
from anygeometry.curves import Straight
from anygeometry.entities import OrientedEdge
from anygeometry.operations import split_face_between
from anygeometry.rational_conic_span import RationalConicSpan
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership
from anygeometry.serialization import _checksum


def _cylinder(*, horizontal=False, hole=None):
    model = GeometryModel()
    levels = [model.add_points([(x,y,z) for x,y in ((65,0),(52,39),(39,52),(25,60),(0,65))])
              for z in (0,2)]
    a,b,c,d,e = levels[0]
    f,g,h,i,j = levels[1]
    if horizontal:
        left, right = model.add_points(((65,0,1),(0,65,1)))
        forward = (model.add_arc(a,b,c), model.add_arc(c,d,e),
                   model.add_line(e,right), model.add_line(right,j))
        backward = (model.add_arc(h,i,j), model.add_arc(f,g,h),
                    model.add_line(left,f), model.add_line(a,left))
        cut = left,right
    else:
        forward = (model.add_arc(a,b,c), model.add_arc(c,d,e), model.add_line(e,j))
        backward = (model.add_arc(h,i,j), model.add_arc(f,g,h), model.add_line(a,f))
        cut = c,h
    loop = tuple(OrientedEdge(edge,True) for edge in forward) + tuple(OrientedEdge(edge,False) for edge in backward)
    surface = Cylinder((0,0,0),(0,0,1),(1,0,0),65,2,0,pi/2)
    face = model.add_face_from_loop(loop,surface=surface)
    if hole is not None:
        x,y,z,u,v,w = model.add_points([(x,y,z) for z in (.5,1.5) for x,y in hole])
        edges = (model.add_line(x,u), model.add_arc(u,v,w), model.add_line(z,w), model.add_arc(x,y,z))
        raw = to_dict(model)
        next(value for value in raw["faces"] if value["id"]==face)["holes"] = [
            [[edge,k<2] for k,edge in enumerate(edges)]
        ]
        raw["checksum"] = _checksum(raw)
        model = from_dict(raw)
    return model,face,cut


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("horizontal", [False, True])
def test_exact_angular_divider_retains_one_shared_edge_after_reload(reverse,horizontal):
    model,face,cut = _cylinder(horizontal=horizontal)
    tolerance = 1e-8 if horizontal else 2.**-55
    with experimental_angular_patch(), experimental_trim_membership():
        edge,children = split_face_between(model,face,*(cut[::-1] if reverse else cut),tolerance=tolerance)
        assert type(model.edges[edge].curve) is (RationalConicSpan if horizontal else Straight)
        restored = from_dict(to_dict(model))
        assert restored.validate_topology() == ()
        assert set(restored.faces_using_edge(edge)) == set(children)
        assert {restored.edges[edge].start,restored.edges[edge].end} == set(cut)
        assert all(type(restored.faces[f].surface) is Cylinder for f in children)


def test_exact_ruling_divider_preserves_a_separate_hole_and_refuses_an_intersected_hole():
    model,face,cut = _cylinder(hole=((60,25),(56,33),(52,39)))
    with experimental_angular_patch(), experimental_trim_membership():
        _,children = split_face_between(model,face,*cut,tolerance=2.**-55)
        assert sorted(len(model.faces[f].holes) for f in children) == [0,1]
        assert from_dict(to_dict(model)).validate_topology() == ()

    model,face,cut = _cylinder(hole=((52,39),(39,52),(25,60)))
    with experimental_angular_patch(), experimental_trim_membership():
        before=to_dict(model)
        with pytest.raises(TrimMembershipRefusal,match="divider intersects"):
            split_face_between(model,face,*cut,tolerance=2.**-55)
        assert to_dict(model)==before


def test_diagonal_cylinder_divider_refuses_with_allocator_state_unchanged():
    model,face,cut = _cylinder()
    vertices = (model.oriented_start_vertex(use) for use in model.faces[face].loop)
    other = next(vertex for vertex in vertices if tuple(model.vertex_position(vertex)) == (0.,65.,2.))
    with experimental_angular_patch(), experimental_trim_membership():
        before=to_dict(model)
        with pytest.raises(TrimMembershipRefusal,match="neither a complete authored ruling"):
            split_face_between(model,face,cut[0],other)
        assert to_dict(model)==before



def test_horizontal_cylinder_divider_rejects_an_intersected_hole_atomically():
    model,face,cut = _cylinder(horizontal=True,hole=((60,25),(56,33),(52,39)))
    with experimental_angular_patch(), experimental_trim_membership():
        before=to_dict(model)
        with pytest.raises(TrimMembershipRefusal,match="divider intersects"):
            split_face_between(model,face,*cut)
        assert to_dict(model)==before
