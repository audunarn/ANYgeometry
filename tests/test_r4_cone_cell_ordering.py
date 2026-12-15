"""Source-bound graph cells on a finite authored cone sector."""

from collections import Counter
from math import atan2

import numpy as np
import pytest

from anygeometry import Cone,Cylinder,GeometryModel
from anygeometry.entities import OrientedEdge
from anygeometry.material_arrangement import ArrangementPath,MaterialDomain,_arrange_material_once
from anygeometry.r3_source_stations import experimental_source_station_identity,path_station
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_cone_support import certified_parallel_section
from anygeometry.r4_trim_membership import TrimMembershipRefusal,experimental_trim_membership


def _model(height,reverse):
    model = GeometryModel()
    a,b,c,d,e,f = model.add_points([(k*x,k*y,z) for k,z in ((1,0),(2,height))
                                    for x,y in ((65,0),(63,16),(60,25))])
    edges = model.add_arc(a,b,c),model.add_line(c,f),model.add_arc(d,e,f),model.add_line(a,d)
    loop = tuple(OrientedEdge(edge,forward) for edge,forward in zip(edges,(True,True,False,False),strict=True))
    if reverse:
        loop = tuple(OrientedEdge(use.edge,not use.forward) for use in reversed(loop))
    cone = Cone((0,0,0),(0,0,1),(1,0,0),65,130,height,0,atan2(25,60))
    face = model.add_face_from_loop(loop,surface=cone)
    return model,face


def _curves(domain,count,tolerance):
    for index,radius in enumerate((77.5,90.)[:count]):
        other = Cylinder((20,0,0),(0,0,1),(1,0,0),radius,domain.support.height,-atan2(3,4),2*atan2(3,4))
        result = certified_parallel_section(domain.support,other,tolerance,lambda:None)
        curve, = result.curves
        yield ArrangementPath(curve,owners=(domain.face_id,100+index))


@pytest.mark.parametrize("height",[-2.,2.])
@pytest.mark.parametrize("reverse",[False,True])
@pytest.mark.parametrize("count",[1,2])
def test_regular_cone_graphs_cover_ordered_cells_and_share_source_ports(height,reverse,count):
    tolerance = 2.**-34
    model,face = _model(height,reverse)
    with experimental_angular_patch(),experimental_trim_membership(),experimental_source_station_identity():
        domain = MaterialDomain.from_model(model,face)
        traces = tuple(_curves(domain,count,tolerance))
        arrangement = _arrange_material_once(domain,traces,tolerance=tolerance,area_tolerance=1e-7)
    assert len(arrangement.cells) == count+1
    assert arrangement.orientation == (-1 if reverse else 1)
    uses = Counter()
    for cell in arrangement.cells:
        assert not cell.holes
        assert len(cell.outer) == 4
        for left,right in zip(cell.outer,(*cell.outer[1:],cell.outer[0]),strict=True):
            a,af = left
            b,bf = right
            assert path_station(arrangement.paths[a],int(af)) == path_station(arrangement.paths[b],int(not bf))
            pa=arrangement.paths[a].curve.evaluate(float(af))
            pb=arrangement.paths[b].curve.evaluate(float(not bf))
            assert np.linalg.norm(pa-pb) <= tolerance
            uses[left] += 1
    for i,path in enumerate(arrangement.paths):
        total = uses[i,True]+uses[i,False]
        if path.source_edge is None:
            assert (uses[i,True],uses[i,False]) == (1,1)
        else:
            assert total == 1
    assert arrangement.area == pytest.approx(1.,abs=2.**-52)
    assert domain.material_world_area(arrangement) == pytest.approx(domain.original_world_area(1e-7),abs=1e-7)


def test_partial_traces_and_equal_cuts_require_incidence_or_ordering_proof():
    tolerance = 2.**-34
    model,face = _model(2.,False)
    with experimental_angular_patch(),experimental_trim_membership():
        domain = MaterialDomain.from_model(model,face)
        path, = _curves(domain,1,tolerance)
        partial = ArrangementPath(path.curve.subcurve(0.,0.75),owners=path.owners)
        with pytest.raises(TrimMembershipRefusal,match="differs from its source ruling port"):
            _arrange_material_once(domain,(partial,),tolerance=tolerance)
        with pytest.raises(TrimMembershipRefusal,match="lack|do not have strict axial order"):
            _arrange_material_once(domain,(path,path),tolerance=tolerance)
