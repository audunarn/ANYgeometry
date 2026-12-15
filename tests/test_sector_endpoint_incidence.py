"""Sector endpoint incidence of plane/cylinder rulings (docs/SECTOR_ENDPOINT_INCIDENCE.md)."""
import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, OrientedEdge, plan_intersections
from anygeometry.analytic_supports import plane_cylinder_support
from anygeometry.generators import cylinder
from anygeometry.operations import trim_face
from anygeometry.surfaces import Cylinder, Plane

SEGMENTS = 8
STEP = 2*np.pi/SEGMENTS


def _sector(i, sign=1):
    """Sector ``i`` exactly as the generator stores it (``start = 2 pi i / n``); ``sign=-1`` is the same physical
    interval walked the other way."""
    start, end = 2*np.pi*i/SEGMENTS, 2*np.pi*(i+1)/SEGMENTS
    if sign < 0:
        start, end = end, start
    return Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 2., start, end-start if sign > 0 else -STEP)


def _web(x, flipped=False):
    u, v = ((0., 1., 0.), (0., 0., 1.)) if not flipped else ((0., 0., 1.), (0., 1., 0.))
    return Plane((x, 0., 0.), u, v)


def _rulings(plane, sector):
    result = plane_cylinder_support(plane, sector)
    assert not result.curves and not result.points
    return result.segments


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("x", [0., 2.**-60, -2.**-60, 1e-17])
def test_shared_endpoint_is_incident_to_both_sectors(x, sign, flipped):
    # angle pi / 2 is the end of sector 1 and the start of sector 2
    plane = _web(x, flipped)
    for i in (1, 2):
        assert len(_rulings(plane, _sector(i, sign))) == 1
    for i in (0, 3, 4, 5, 6, 7):                     # the other ruling (270 degrees) belongs to sectors 5 and 6
        expected = 1 if i in (5, 6) else 0
        assert len(_rulings(plane, _sector(i, sign))) == expected


@pytest.mark.parametrize("flipped", [False, True])
@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("x", [1e-3, -1e-3, 1e-6, -1e-6])
def test_offsets_outside_the_band_have_one_owner(x, sign, flipped):
    # x > 0: the ruling is at an angle below pi / 2 (sector 1); x < 0: above (sector 2)
    plane = _web(x, flipped)
    owner = 1 if x > 0 else 2
    other = 3 - owner
    assert len(_rulings(plane, _sector(owner, sign))) == 1
    assert len(_rulings(plane, _sector(other, sign))) == 0


@pytest.mark.parametrize("x", [1e-12, -1e-12])
def test_in_tolerance_offset_beyond_the_storage_rounding_is_not_incident(x):
    # Outside the storage-rounding allowance the exact side alone owns the ruling (the planner still refuses it
    # below, because the sliver to the seam is smaller than the tolerance).
    owner = 1 if x > 0 else 2
    assert len(_rulings(_web(x), _sector(owner))) == 1
    assert len(_rulings(_web(x), _sector(3-owner))) == 0


def _centered_model(x=0., y=None):
    g = GeometryModel()
    deck = g.add_plate(g.add_points(((-2., -2., 0.), (2., -2., 0.), (2., 2., 0.), (-2., 2., 0.))))
    pts = g.add_points(((-.2, -.2, 0.), (.2, -.2, 0.), (.2, .2, 0.), (-.2, .2, 0.)))
    trim_face(g, deck, (tuple(OrientedEdge(e, True) for e in g.add_polyline(pts, close=True)),))
    g.insert_model(cylinder(1., 2., origin=(0, 0, -1), axis=(0, 0, 1), radial_direction=(1, 0, 0),
                            circumferential_segments=SEGMENTS))
    if y is None:
        web = g.add_plate(g.add_points(((x, -2., -1.), (x, 2., -1.), (x, 2., 1.), (x, -2., 1.))))
    else:
        web = g.add_plate(g.add_points(((-2., y, -1.), (2., y, -1.), (2., y, 1.), (-2., y, 1.))))
    return g, web


def _owned(plan, web):
    owners = {}
    for arrangement in plan.arrangements:
        for path in arrangement.paths:
            if path.source_edge is not None and web in path.owners:
                owners.setdefault(path.source_edge, set()).add(arrangement.face_id)
    return owners


def test_centered_web_plans_with_both_incident_owners():
    g, web = _centered_model()
    plan = plan_intersections(g, tuple(g.faces), policy="connect")
    owned = _owned(plan, web)
    assert sorted(map(sorted, owned.values())) == [[3, 4], [7, 8]]
    shared = {tuple(path.owners) for a in plan.arrangements if a.face_id == web for path in a.paths if len(path.owners) == 3}
    assert shared == {(3, 4, web), (7, 8, web)}


def test_web_through_the_angle_zero_seam_plans_with_both_incident_owners():
    # y = 0 contains angle 0 (sector 1 start, sector 8 end) and the stored pi (sectors 3 and 4, faces 5 and 6)
    g, web = _centered_model(y=0.)
    plan = plan_intersections(g, tuple(g.faces), policy="connect")
    assert sorted(map(sorted, _owned(plan, web).values())) == [[2, 9], [5, 6]]


@pytest.mark.parametrize("x", [.5, 1e-6, -1e-6, .3])
def test_off_seam_webs_keep_one_owner(x):
    g, web = _centered_model(x)
    plan = plan_intersections(g, tuple(g.faces), policy="connect")
    assert all(len(faces) == 1 for faces in _owned(plan, web).values()) or not _owned(plan, web)


def test_in_tolerance_planner_offset_still_refuses():
    for x in (1e-12, -1e-12):
        g, _ = _centered_model(x)
        with pytest.raises(GeometryError):
            plan_intersections(g, tuple(g.faces), policy="connect")
