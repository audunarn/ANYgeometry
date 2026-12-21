import numpy as np
import pytest
from anygeometry import GeometryModel,OrientedEdge,Plane
from anygeometry.floating_envelope import build_envelope,planar_boundary_vertex_ids


def test_unmapped_triangle_boundaries_make_a_closed_tetrahedron():
    g=GeometryModel();ids=g.add_points([(0,0,0),(1,0,0),(0,1,0),(0,0,1)])
    edges={};faces=[]
    with g.transaction():
        for ring in ((0,2,1),(0,1,3),(0,3,2),(1,2,3)):
            loop=[]
            for a,b in zip(ring,ring[1:]+ring[:1]):
                key=tuple(sorted((a,b)))
                if key not in edges:edges[key]=g.add_line(ids[a],ids[b])
                e=g.edges[edges[key]];loop.append(OrientedEdge(e.id,e.start==ids[a]))
            p=np.array([g.vertex_position(ids[i]) for i in ring])
            faces.append(g.add_face_from_loop(loop,surface=Plane(p[0],p[1]-p[0],p[2]-p[0])))
    assert all(not g.face_corner_vertices(f) for f in faces)
    assert all(len(planar_boundary_vertex_ids(g,f))==3 for f in faces)
    assert build_envelope(g,faces)['volume']==pytest.approx(1/6)
