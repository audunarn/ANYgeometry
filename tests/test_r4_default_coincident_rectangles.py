"""R4 E9 (narrow, owner decision 2026-12-09): on the default route the certified coincident-rectangle route may
only turn a tolerance-route contact into "no contact"; every other outcome keeps the tolerance answer.

No experimental context is on in these tests. ``_stub`` replaces the tolerance route's answer by a marker so the
decision of the certified check is visible.
"""
import pytest

from math import atan2

from anygeometry import Cylinder, GeometryModel, plan_intersections
from anygeometry import batch_intersections as batch
from anygeometry.arrangement_geometry import LinePath
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.r4_angular_patch import angular_patch_enabled
from anygeometry.r4_trim_membership import trim_membership_enabled
from test_r4_coincident_cylinders import INNER, NEXT, OUTER, QUARTER, SEPARATED, Sectors

MARKER = (LinePath((0., 0., 0.), (0., 0., 1.)),)


def _stub(monkeypatch):
    monkeypatch.setattr(batch, "_rectangular_cylinder", lambda *_args: True)
    monkeypatch.setattr(batch, "_coincident_cylinder_rectangles", lambda *_args: MARKER)


def _paths(fixture, a, b, tol=.01, check=lambda: None):
    assert not trim_membership_enabled() and not angular_patch_enabled()
    domains = tuple(MaterialDomain.from_model(fixture.model, face) for face in (a, b))
    return batch._pair_paths(*domains, fixture.model, tol, check)


def test_certified_no_contact_overrides_a_tolerance_contact(monkeypatch):
    _stub(monkeypatch)
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    assert _paths(fixture, a, b) == ()


def test_certified_contact_keeps_the_tolerance_answer(monkeypatch):
    _stub(monkeypatch)
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(NEXT)
    assert _paths(fixture, a, b) == MARKER


def test_certified_refusal_keeps_the_tolerance_answer(monkeypatch):
    _stub(monkeypatch)
    fixture = Sectors()
    a, b = fixture.face(QUARTER), fixture.face(QUARTER, (2.125, 4))
    assert _paths(fixture, a, b, .125) == MARKER


def test_certified_check_runs_without_the_experimental_flags_and_leaves_them_off(monkeypatch):
    _stub(monkeypatch)
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    seen = []
    assert _paths(fixture, a, b, check=lambda: seen.append((trim_membership_enabled(), angular_patch_enabled()))) == ()
    assert seen and set(seen) == {(False, False)}
    assert not trim_membership_enabled() and not angular_patch_enabled()


def test_domain_with_other_curves_than_its_face_keeps_the_tolerance_answer(monkeypatch):
    _stub(monkeypatch)
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    other = fixture.face(INNER, (1, 3), radius=65)
    first = MaterialDomain.from_model(fixture.model, a)
    second = MaterialDomain.from_model(fixture.model, b)
    swapped = MaterialDomain(b, second.support, MaterialDomain.from_model(fixture.model, other).boundaries)
    # same face id and the support of b, but the boundary curves of another face: not b's authored rectangle
    assert batch._pair_paths(first, swapped, fixture.model, .01, lambda: None) == MARKER


def test_domains_without_model_faces_keep_the_tolerance_answer(monkeypatch):
    _stub(monkeypatch)
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    domains = tuple(MaterialDomain.from_model(fixture.model, face) for face in (a, b))
    assert batch._pair_paths(*domains, GeometryModel(), .01, lambda: None) == MARKER


@pytest.mark.parametrize("second,heights", [(INNER, (2, 4)), (((56, 33), (39, 52), (0, 65)), (2, 4))])
def test_stacked_coincident_cap_contacts_still_plan(second, heights):
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 2), radius=65)
    b = fixture.face(second, heights, radius=65)
    for face in (a, b):
        fixture.model.add_sheet((face,))
    handles = tuple(fixture.model.handle("face", face) for face in (a, b))
    # Contact objects of the certified route are not consumable by the default arranger: the tolerance answer
    # stays (the certified check is not even asked, the tolerance route found no contact object here).
    assert len(plan_intersections(fixture.model, handles, policy="connect").arrangements) == 2


def test_cancellation_raised_by_the_callers_check_is_not_swallowed(monkeypatch):
    from anygeometry.errors import GeometryError

    class Cancelled(GeometryError):
        pass

    from anygeometry import r4_coincident_cylinders as certified

    def route_that_checks(*_args, check, **_kwargs):
        check()
        return ()

    monkeypatch.setattr(certified, "certified_rectangle_paths", route_that_checks)
    _stub(monkeypatch)
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    domains = tuple(MaterialDomain.from_model(fixture.model, face) for face in (a, b))
    inside = []

    def cancel():
        import traceback
        if any(frame.name == "route_that_checks" for frame in traceback.extract_stack()):
            inside.append(1)
            raise Cancelled("cancelled")
    with pytest.raises(Cancelled):
        batch._pair_paths(*domains, fixture.model, .01, cancel)
    assert inside


def test_unmocked_planner_drops_a_tolerance_contact_between_separated_authored_sectors():
    # Two authored sectors on one cylinder whose authored loops are apart (gap ~0.4 degree at radius 65*2**-10),
    # while the surface angular extents of the faces were widened by 0.007 rad so that they overlap within the
    # tolerance. The tolerance route admitted both rectangles and emitted one coincident ruling (base: 2
    # arrangements); the certified check proves there is no contact (changed result, owner decision 2026-12-09).
    from anygeometry.tolerance import TolerancePolicy
    scale = 2**-10
    tol = 6.5*scale
    s = Sectors()
    s.model = GeometryModel(tolerance=TolerancePolicy(length=tol))
    shapes = (((39, -52), (65, 0), (56, 33)), ((52, 39), (0, 65), (-33, 56)))
    ids = []
    for i, shape in enumerate(shapes):
        arc = tuple((scale*x, scale*y) for x, y in shape)
        face = s.face(arc, radius=65*scale)
        lo = atan2(arc[0][1], arc[0][0]) - (.007 if i else 0)
        hi = atan2(arc[-1][1], arc[-1][0]) + (.007 if not i else 0)
        s.model.set_face_surface(face, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 65*scale, 2, lo, hi-lo))
        s.model.add_sheet((face,))
        ids.append(face)
    plan = plan_intersections(s.model, tuple(s.model.handle("face", face) for face in ids), policy="connect")
    assert len(plan.arrangements) == 0
