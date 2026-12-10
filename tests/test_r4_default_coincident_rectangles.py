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
    from anygeometry import r4_coincident_cylinders as certified
    inside = []

    def route_that_checks(*_args, check, **_kwargs):
        assert trim_membership_enabled() and angular_patch_enabled()     # the route itself runs with both
        check()
        _kwargs["disjoint"].append(True)                                   # the exact disjointness proof
        return ()

    def check():
        import traceback
        if any(frame.name == "route_that_checks" for frame in traceback.extract_stack()):
            inside.append((trim_membership_enabled(), angular_patch_enabled()))

    monkeypatch.setattr(certified, "certified_rectangle_paths", route_that_checks)
    _stub(monkeypatch)
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    assert _paths(fixture, a, b, check=check) == ()
    assert inside == [(False, False)]
    assert not trim_membership_enabled() and not angular_patch_enabled()


def test_certified_point_contact_keeps_the_tolerance_answer(monkeypatch):
    # An exact shared corner on separate sheets: the certified route returns () but records a point contact,
    # which is a real contact, so the tolerance answer is kept.
    _stub(monkeypatch)
    fixture = Sectors()
    a = fixture.face(QUARTER, (0, 2))
    b = fixture.face(NEXT, (2, 4))
    for face in (a, b):
        fixture.model.add_sheet((face,))
    assert _paths(fixture, a, b) == MARKER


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


def _tight_chart(fixture, face, arc, heights, radius):
    low = atan2(arc[0][1], arc[0][0])
    fixture.model.set_face_surface(face, Cylinder((0, 0, heights[0]), (0, 0, 1), (1, 0, 0), radius,
                                                  heights[1]-heights[0], low, atan2(arc[-1][1], arc[-1][0])-low))


@pytest.mark.parametrize("second", [INNER, ((56, 33), (39, 52), (0, 65))])
def test_stacked_coincident_cap_contacts_still_plan(second, monkeypatch):
    # Contact objects of the certified route are not consumable by the default arranger: the tolerance answer
    # stays. The charts match the authored rectangles, so the tolerance rectangle route (and E9) run.
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 2), radius=65)
    b = fixture.face(second, (2, 4), radius=65)
    _tight_chart(fixture, a, OUTER, (0, 2), 65)
    _tight_chart(fixture, b, second, (2, 4), 65)
    for face in (a, b):
        fixture.model.add_sheet((face,))
    asked = []
    original = batch._certified_empty_or
    monkeypatch.setattr(batch, "_certified_empty_or", lambda *args: asked.append(1) or original(*args))
    handles = tuple(fixture.model.handle("face", face) for face in (a, b))
    assert len(plan_intersections(fixture.model, handles, policy="connect").arrangements) == 2
    assert asked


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
    # Two authored sectors on one cylinder whose authored loops are apart (gap ~6.4 degrees at radius 65*2**-10),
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


def test_rectangle_shape_refusal_stands_when_the_certified_route_does_not_prove_disjointness():
    # Same radius and tolerance (16 tolerances exceed the radius: main's typed rectangle_side refusal, owner
    # decision 9), but the authored sectors overlap (the certified route refuses a positive-area overlap), so it does
    # not prove disjointness and main's refusal is kept.
    from anygeometry.errors import GeometryError
    from anygeometry.tolerance import TolerancePolicy
    scale = 2**-10
    s = Sectors()
    s.model = GeometryModel(tolerance=TolerancePolicy(length=6.5*scale))
    ids = []
    for shape in (((39, -52), (65, 0), (56, 33)), ((60, 25), (52, 39), (33, 56))):
        arc = tuple((scale*x, scale*y) for x, y in shape)
        face = s.face(arc, radius=65*scale)
        lo, hi = atan2(arc[0][1], arc[0][0]), atan2(arc[-1][1], arc[-1][0])
        s.model.set_face_surface(face, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 65*scale, 2, lo, hi-lo))
        s.model.add_sheet((face,))
        ids.append(face)
    with pytest.raises(GeometryError, match="rectangle_side: the tolerance is too coarse for the arc's azimuth"):
        plan_intersections(s.model, tuple(s.model.handle("face", face) for face in ids), policy="connect")


def test_rectangle_shape_refusal_stands_for_a_suppressed_same_sheet_cap():
    # Codex review of the merge fix (in range): two sectors on one sheet, stacked so they share a cap. The shape
    # check refuses (cap side shorter than twice the tolerance); the certified route answers () because the shared
    # seam is existing topology, which is not a proof that the faces do not meet: main's refusal stands.
    from anygeometry.errors import GeometryError
    from anygeometry.tolerance import TolerancePolicy
    k = 2**-20
    radius = 1048577*k
    s = Sectors()
    s.model = GeometryModel(tolerance=TolerancePolicy(length=3500*k))
    arc = tuple((k*x, k*y) for x, y in ((1048575, -2048), (1048577, 0), (1048575, 2048)))
    lo, hi = atan2(arc[0][1], arc[0][0]), atan2(arc[-1][1], arc[-1][0])
    ids = []
    for heights in ((0, radius), (radius, 2*radius)):
        face = s.face(arc, heights=heights, radius=radius)
        s.model.set_face_surface(face, Cylinder((0, 0, heights[0]), (0, 0, 1), (1, 0, 0), radius, radius, lo, hi-lo))
        ids.append(face)
    s.model.add_sheet(tuple(ids))
    with pytest.raises(GeometryError, match="rectangle_side"):
        plan_intersections(s.model, tuple(s.model.handle("face", face) for face in ids), policy="connect")


def test_path_curve_comparison_is_exact():
    first = LinePath((0., 0., float(2**53)), (0, 0, 1))
    second = LinePath((0., 0., 2**53+1), (0, 0, 1))
    assert not batch._same_path_curve(first, second)
    assert batch._same_path_curve(first, LinePath((0., 0., float(2**53)), (0, 0, 1)))
