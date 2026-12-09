"""R4 E9 (narrow, owner decision 2026-12-09): on the default route the certified coincident-rectangle route may
only turn a tolerance-route contact into "no contact"; every other outcome keeps the tolerance answer.

No experimental context is on in these tests. ``_stub`` replaces the tolerance route's answer by a marker so the
decision of the certified check is visible.
"""
import pytest

from anygeometry import GeometryModel, plan_intersections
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
    assert plan_intersections(fixture.model, handles, policy="connect") is not None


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
    calls = []

    def cancel():
        calls.append(1)
        if len(calls) > 1:                  # the first call is the planner's own, the second the route's
            raise Cancelled("cancelled")
    with pytest.raises(Cancelled):
        batch._pair_paths(*domains, fixture.model, .01, cancel)
