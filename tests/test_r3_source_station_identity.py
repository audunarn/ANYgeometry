"""R3 source station classification and the two actual vertex consumers."""
from fractions import Fraction as F
import sys

import numpy as np
import pytest

from anygeometry import apply_intersections,from_dict,plan_intersections,to_dict
from anygeometry.arrangement_geometry import BezierPath,LinePath
from anygeometry.batch_intersections import _event_subpath
from anygeometry.material_arrangement import ArrangementPath
from anygeometry.nurbs import NurbsCurve
from anygeometry.r3_source_stations import (ParameterSource,Station,StationRefusal,bound_path,
    experimental_source_station_identity,first_fit,output,path_station,within)
from test_r4_generated_event import model_pair


def test_original_parameter_survives_rational_bezier_subdivision():
    curve=NurbsCurve(2,(0,0,0,1,1,1),((5,0,0),(5,5,0),(0,5,0)),(1,1,2))
    path=bound_path(ArrangementPath(curve),curve,Station.on_curve(curve,0),Station.on_curve(curve,1),
                    parameter_source=ParameterSource(curve))
    with experimental_source_station_identity():
        child=_event_subpath(path,0,.5,source_parameters=True)
        assert within(path_station(child,1),Station.stored((3,4,0)),0)
        assert path_station(child,1).curve is curve and path_station(child,1).parameter==F(1,2)
        assert within(path_station(child,F(1,2),parameter_is_source=True),Station.on_curve(curve,F(1,4)),0)
        with pytest.raises(StationRefusal,match="parameter proof"):
            _event_subpath(path,0,.5)
    polynomial=BezierPath(((0,0,0),(1,2,0),(2,0,0)))
    assert within(Station.on_curve(polynomial,F(1,2)),Station.stored((1,1,0)),0)


def test_source_distance_and_earlier_station_order():
    origin=Station.stored((0,0,0))
    for xyz,tol,expected in [
        ((np.nextafter(1.,0.),2.**-26,0.),1.,False),
        ((1e-170,0,0),1e-200,False),((1e200,0,0),1.1e200,True),
        (np.asarray((1.,2.**-13,0),dtype=np.float32),1.,False),((1,0,0),1.,True)]:
        assert within(origin,Station.stored(xyz),tol) is expected
    far,near=[Station.stored((x,0,0)) for x in (1.2e200,1.05e200)]
    assert first_fit((far,near),origin,1.1e200)==1
    assert first_fit((near,far),origin,1.1e200)==0
    with pytest.raises(StationRefusal,match="three"):
        Station.stored((0,0))
    line=LinePath((1e16,0.,0.),(1.,0.,0.))
    assert float(line.evaluate(1.)[0])==0.
    assert not within(Station.on_curve(line,1),origin,.25)
    assert output(Station.on_curve(line,1),.25)==(1.,0.,0.)


def test_live_public_consumers_and_reload():
    model,plate,side=model_pair()
    captured={}
    def collect(frame,event,arg):
        if event!="call" or frame.f_code.co_name!="vertex":return
        parent=frame.f_back
        while parent:
            fn=parent.f_locals.get("vertex")
            if callable(fn) and getattr(fn,"__code__",None) is frame.f_code:
                captured[frame.f_code.co_filename.rsplit("anygeometry",1)[-1].strip("/\\")]=fn;return
            parent=parent.f_back
    previous=sys.getprofile()
    with experimental_source_station_identity():
        source=to_dict(model)
        sys.setprofile(collect)
        try:
            plan=plan_intersections(model,(plate,side),policy="connect")
            assert to_dict(model)==source
            apply_intersections(model,plan,policy="connect")
        finally:
            sys.setprofile(previous)
        assert to_dict(from_dict(to_dict(model)))==to_dict(model)
        c1=captured["material_arrangement.py"];c2=captured["batch_intersections.py"]
        vars1=dict(zip(c1.__code__.co_freevars,c1.__closure__))
        vars2=dict(zip(c2.__code__.co_freevars,c2.__closure__))
        for i,(xyz,tol,merge) in enumerate((
                ((np.nextafter(1.,0.),2.**-26,0.),1.,False),
                ((1e-170,0,0),1e-200,False),((1e200,0,0),1.1e200,True),
                (np.asarray((1.,2.**-13,0),np.float32),1.,False))):
            for key in ("source_vertices","vertices","incidence","chart_index"):
                vars1[key].cell_contents.clear()
            vars1["tolerance"].cell_contents=tol
            vars2["tolerance"].cell_contents=tol
            sources={("probe",i)}
            a=Station.stored((0,0,0));b=Station.stored(xyz)
            assert (c1(None,proof=a)==c1(None,proof=b)) is merge
            assert (c2(None,sources,a)==c2(None,sources,b)) is merge


def test_near_coincident_cap_endpoints_cannot_claim_opposite_occurrences():
    from anygeometry.exact_curves import EllipticArc
    from anygeometry.r3_source_stations import unique_cap_endpoints
    curve=EllipticArc((0,0,0),(1,0,0),(0,1,0),0,1e-8)
    ends=[Station.on_curve(curve,t) for t in (0,1)]
    assert not unique_cap_endpoints(curve,ends,1e-8)
    assert unique_cap_endpoints(curve,ends,1e-11)
    assert not unique_cap_endpoints(curve,ends[::-1],1e-11)


def test_source_plan_refuses_silent_context_downgrade_transactionally():
    model,plate,side=model_pair()
    before=to_dict(model)
    with experimental_source_station_identity():
        plan=plan_intersections(model,(plate,side),policy="connect")
    with pytest.raises(StationRefusal,match="active application context"):
        apply_intersections(model,plan,policy="connect")
    assert to_dict(model)==before


def test_context_exits_on_its_entry_variable_if_reader_is_rebound(monkeypatch):
    from contextvars import ContextVar
    from anygeometry import r3_source_stations as r3
    original=r3._REGISTERED_CONTEXT
    with experimental_source_station_identity():
        assert original.get()
        monkeypatch.setattr(r3,"_ACTIVE",ContextVar("replacement",default=False))
    assert not original.get()
