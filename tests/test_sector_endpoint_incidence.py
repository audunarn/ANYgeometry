"""Sector endpoint incidence of plane/cylinder rulings (docs/SECTOR_ENDPOINT_INCIDENCE.md)."""
import math

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, OrientedEdge, plan_intersections
from anygeometry.analytic_supports import plane_cylinder_support
from anygeometry.generators import cylinder
from anygeometry.operations import trim_face
from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
from anygeometry.surfaces import Cylinder, Plane

SEGMENTS = 8


@pytest.fixture
def on():
    with experimental_sector_endpoint_incidence():
        yield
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
@pytest.mark.parametrize("x", [0., 2.**-60, -2.**-60, 1e-17, 2.**-52, -2.**-52])
def test_shared_endpoint_is_incident_to_both_sectors(x, sign, flipped, on):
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


def test_centered_web_plans_with_both_incident_owners(on):
    g, web = _centered_model()
    plan = plan_intersections(g, tuple(g.faces), policy="connect")
    owned = _owned(plan, web)
    assert sorted(map(sorted, owned.values())) == [[3, 4], [7, 8]]
    shared = {tuple(path.owners) for a in plan.arrangements if a.face_id == web for path in a.paths if len(path.owners) == 3}
    assert shared == {(3, 4, web), (7, 8, web)}


def test_web_through_the_angle_zero_seam_plans_with_both_incident_owners(on):
    # y = 0 contains angle 0 (sector 1 start, sector 8 end) and the stored pi (sectors 3 and 4, faces 5 and 6)
    g, web = _centered_model(y=0.)
    plan = plan_intersections(g, tuple(g.faces), policy="connect")
    assert sorted(map(sorted, _owned(plan, web).values())) == [[2, 9], [5, 6]]


@pytest.mark.parametrize("x", [.5, 1e-6, -1e-6, .3])
def test_off_seam_webs_keep_one_owner(x, on):
    g, web = _centered_model(x)
    plan = plan_intersections(g, tuple(g.faces), policy="connect")
    sectors = set(range(2, 10))
    tuples = {tuple(p.owners) for a in plan.arrangements for p in a.paths if web in p.owners}
    assert any(sectors & set(t) for t in tuples)                    # the web does meet the cylinder
    assert all(len(sectors & set(t)) <= 1 for t in tuples)          # and never at two sectors at once


def test_in_tolerance_planner_offset_still_refuses(on):
    for x in (1e-12, -1e-12):
        g, _ = _centered_model(x)
        with pytest.raises(GeometryError):
            plan_intersections(g, tuple(g.faces), policy="connect")


def test_default_off_keeps_the_exact_window_end_refusal():
    # Owner decision 2026-12-09 option A: without the opt-in the stored window ends are read exactly; with an R4
    # context on the centred web still refuses, as on main. Centred plate, owner decision 2026-12-17 (reverses the refusal
    # with every opt-in off): the pre-R4 rulings are published unproved and the model joins as before R4.
    from anygeometry import apply_intersections
    from anygeometry.r4_angular_patch import experimental_angular_patch
    g, _ = _centered_model()
    with experimental_angular_patch():
        with pytest.raises(GeometryError, match="uncertified_seam_ruling"):
            plan_intersections(g, tuple(g.faces), policy="connect")
    plan = plan_intersections(g, tuple(g.faces), policy="connect")
    apply_intersections(g, plan, policy="connect")
    assert (len(g.faces), len(g.edges), len(g.vertices)) == (30, 75, 68) and g.validate_topology() == ()


def test_near_complete_sweep_is_not_widened_into_periodic_copies(on):
    # Codex r1 finding 1: widening past one revolution must not certify a third ruling.
    cylinder_ = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2., 5e-16, math.nextafter(math.tau, 0))
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 0., 1.))
    try:
        result = plane_cylinder_support(plane, cylinder_, tolerance=7e-16)
    except GeometryError:
        return
    assert len(result.segments) <= 2


def test_near_tangent_plane_is_not_incident_by_a_distance_bound(on):
    # Codex r1 finding 2: the seam residual is tiny but the true ruling is 1.8e-12 rad away (500x the allowance).
    from anygeometry.r4_default_ordering import require_plane_seam
    from anygeometry.r4_angular_patch import AngularPatchRefusal
    sector = _sector(0)
    sector = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 2., 0., STEP)
    plane = Plane((1.+2.**-49, 0., 0.), (-1./1024, 1., 0.), (0., 0., 1.))
    with pytest.raises(AngularPatchRefusal):
        require_plane_seam(plane, sector, 1e-9, (1, 2), incident=True)


def test_closed_turn_is_never_incident(on):
    from anygeometry.r4_default_ordering import require_plane_seam
    from anygeometry.r4_angular_patch import AngularPatchRefusal
    closed = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 2., 0., math.tau)
    plane = Plane((0., 2.**-60, 0.), (1., 0., 0.), (0., 0., 1.))
    with pytest.raises(AngularPatchRefusal):
        require_plane_seam(plane, closed, 1e-9, (1, 2), incident=True)


def test_single_pair_query_never_gains_the_convention(on):
    # Codex r1/r3: the single-pair classifier never applies the convention. Owner decision 2026-12-17: with the opt-in
    # off the centred web's sector faces answer (CROSS, unproved); with it on, the answers are main's (f239304), where
    # the same faces refuse (UNCLASSIFIED) with and without the opt-in.
    from anygeometry import query_intersection
    g, web = _centered_model()
    answers = {face: query_intersection(g, face, web).kind.name for face in range(2, 10)}
    from anygeometry.r4_legacy_plane_cylinder import _INCIDENT
    token = _INCIDENT.set(None)
    try:
        default = {face: query_intersection(g, face, web).kind.name for face in range(2, 10)}
    finally:
        _INCIDENT.reset(token)
    main = {2: "DISJOINT", 3: "DISJOINT", 4: "UNCLASSIFIED", 5: "DISJOINT", 6: "DISJOINT", 7: "DISJOINT",
            8: "UNCLASSIFIED", 9: "DISJOINT"}
    assert answers == main
    assert default == {**main, 4: "CROSS", 8: "CROSS"}


def test_producer_root_coverage_matches_the_incident_proof(on):
    # Codex r3 M2: wherever the proof says incident, the producer's roots must cover it (else it is a refusal).
    from anygeometry.r4_legacy_plane_cylinder import start_edge_incident
    sector = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2., 5*math.pi/4, math.pi/4)
    plane = Plane((-0.7071067811865482, 0., 0.), (0., 1., 0.), (0., 0., 1.))
    incident = start_edge_incident(plane, sector, 1e-9)
    try:
        plane_cylinder_support(plane, sector, tolerance=1e-9)
        certified = True
    except GeometryError:
        certified = False
    assert certified or not incident


def test_idle_context_variable_is_none_for_the_planning_ledger():
    from anygeometry.r4_legacy_plane_cylinder import _INCIDENT
    assert _INCIDENT.get() is None


@pytest.mark.parametrize("offset", [2.**-49, -2.**-49])
def test_offsets_just_outside_the_allowance_are_consistent(offset, on):
    # Codex r1 finding 4: published and exact agree outside the allowance.
    owner = 1 if offset > 0 else 2
    assert len(_rulings(_web(offset), _sector(owner))) == 1
    assert len(_rulings(_web(offset), _sector(3-owner))) == 0


def test_allowance_never_exceeds_the_producer_root_slack(on):
    # Codex r2 finding M3: large radius / tiny tolerance shrink the producer slack; the allowance follows it.
    from anygeometry.r4_legacy_plane_cylinder import start_edge_incident
    radius = 1e6
    sector = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, 1., 0., math.pi/4)
    plane = Plane((0., -2*2.**-52*radius, 0.), (1., 0., 0.), (0., 0., 1.))
    incident = start_edge_incident(plane, sector, 1e-10)
    try:
        plane_cylinder_support(plane, sector, tolerance=1e-10)
        certified = True
    except GeometryError:
        certified = False
    assert certified or not incident


def test_other_r4_contexts_do_not_inherit_the_convention(on):
    # Codex r2 finding H1: the angular-patch support route does not implement it; it keeps its refusal.
    from anygeometry.r4_angular_patch import experimental_angular_patch
    g, web = _centered_model()
    with experimental_angular_patch(), pytest.raises(GeometryError):
        plan_intersections(g, (3, 4, web), policy="connect")


def test_single_pair_fallback_to_the_exact_pair_does_not_apply_the_opt_in(on):
    # Codex r4 Medium: a budgeted single-pair query falls back to query_exact_pair; it must keep default answers.
    from anygeometry import IntersectionQualificationPolicy, query_intersection
    from anygeometry.r4_legacy_plane_cylinder import _INCIDENT
    g, web = _centered_model()
    q = IntersectionQualificationPolicy(max_trace_segments=1)
    asked = [(web, 3), (3, web), (web, 4), (4, web)]
    enabled = [query_intersection(g, a, b, qualification=q).kind.name for a, b in asked]
    token = _INCIDENT.set(None)
    try:
        default = [query_intersection(g, a, b, qualification=q).kind.name for a, b in asked]
    finally:
        _INCIDENT.reset(token)
    # Owner decision 2026-12-17: the opt-in on gives main's (f239304) answers; default off answers.
    main = ["UNCLASSIFIED", "DISJOINT", "UNCLASSIFIED", "UNCLASSIFIED"]
    assert enabled == main
    assert default == ["CROSS", "DISJOINT", "CROSS", "CROSS"]
