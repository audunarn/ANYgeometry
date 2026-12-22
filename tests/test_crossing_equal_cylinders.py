"""Two cylinders of equal radius crossing with segmented walls (refused since PR #70: isolated_correspondence).

Neighbouring faces may share only one corner point. The refused record listed no contact there; it is now published
(owner decision 207, item 1)."""
import math

import pytest

from anygeometry import (GeometryError, IntersectionBatchPolicy, apply_intersections, plan_intersections,
                         query_trimmed_surface_charts)
from anygeometry.analytic_supports import SupportIntersection, cylinder_cylinder_support
from anygeometry.generators import cylinder
from anygeometry.r4_legacy_nonparallel_cylinders import NonparallelCylinderCertificateRefusal
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.surfaces import Cylinder


def _crossing(radius, first, second, degrees):
    angle = math.radians(degrees)
    axis = (0., 1., 0.) if degrees == 90 else (0., math.sin(angle), math.cos(angle))
    model = cylinder(radius, 3., origin=(0., 0., -1.5), circumferential_segments=first)
    model.insert_model(cylinder(radius, 3., origin=tuple(-1.5*x for x in axis), axis=axis,
                                radial_direction=(1., 0., 0.), circumferential_segments=second))
    return model


@pytest.mark.parametrize("radius,first,second,degrees,faces,joints", [
    (1., 8, 8, 90, 48, 32), (1., 4, 4, 90, 24, 16), (1., 8, 4, 90, 36, 32), (1., 5, 5, 90, 32, 20),
    (.7, 8, 8, 90, 48, 32), (1., 8, 8, 60, 48, 32), (1., 8, 8, 45, 40, 28)])
def test_equal_crossing_cylinders_are_planned_and_applied(radius, first, second, degrees, faces, joints):
    model = _crossing(radius, first, second, degrees)
    policy = IntersectionBatchPolicy()
    result = apply_intersections(model, plan_intersections(model, tuple(model.faces), policy=policy), policy=policy)
    assert (len(model.faces), len(result.joint_edges), model.validate_topology()) == (faces, joints, ())
    area = sum(chart.material_area for chart in query_trimmed_surface_charts(model).charts)
    assert area == pytest.approx(12*math.pi*radius, abs=1e-12)


def _walls():
    # Walls 0-45 and 45-90 degrees of two crossing unit cylinders: they share the corner (r, r, -r), r = sqrt(1/2).
    return (Cylinder((0., 0., -1.5), (0., 0., 1.), (1., 0., 0.), 1., 3., 0., math.pi/4),
            Cylinder((0., -1.5, 0.), (0., 1., 0.), (1., 0., 0.), 1., 3., math.pi/4, math.pi/4))


@pytest.mark.parametrize("swap", [False, True])
def test_the_shared_corner_is_published_once_and_exact(swap):
    pair = _walls()[::-1] if swap else _walls()
    result = cylinder_cylinder_support(*pair, tolerance=1e-9)
    assert (result.curves, result.segments, result.coincident) == ((), (), False)
    (point,) = result.points
    root = math.sqrt(.5)
    assert point == pytest.approx((root, root, -root), abs=2.**-52)
    # The unchanged certificate proves the record, and still refuses it without the point or with it twice.
    from anygeometry.r4_legacy_nonparallel_cylinders import certify_nonparallel_pair
    certify_nonparallel_pair(*pair, result, 1e-9, lambda: None)
    for points in ((), (point, point)):
        with pytest.raises(NonparallelCylinderCertificateRefusal, match="isolated_correspondence"):
            certify_nonparallel_pair(*pair, SupportIntersection(points=points), 1e-9, lambda: None)


def test_without_the_repair_or_with_an_opt_in_the_refusal_stands():
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="isolated_correspondence"):
        cylinder_cylinder_support(*_walls(), tolerance=1e-9, _missing_contacts=False)
    with experimental_trim_membership(), pytest.raises(NonparallelCylinderCertificateRefusal,
                                                       match="isolated_correspondence"):
        cylinder_cylinder_support(*_walls(), tolerance=1e-9)


def test_a_cancellation_at_any_poll_is_the_callers():
    class Stop(Exception):
        pass
    polls = []
    cylinder_cylinder_support(*_walls(), tolerance=1e-9, cancellation_check=lambda: polls.append(1))
    for stop in sorted({1, len(polls)//2, len(polls)-1, len(polls)}):
        seen = []

        def check():
            seen.append(1)
            if len(seen) == stop:
                raise Stop
        with pytest.raises(Stop):
            cylinder_cylinder_support(*_walls(), tolerance=1e-9, cancellation_check=check)


@pytest.mark.parametrize("start", [0., .25])
@pytest.mark.parametrize("swap", [False, True])
def test_a_full_turn_seam_is_not_an_edge(start, swap):
    # Codex r1: the contact (1, 0, .5) is inside the full-turn patch; its seam (start angle 0) is no edge of it.
    pair = (Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 2., start, math.tau),
            Cylinder((1., 0., 0.), (1., 0., 0.), (0., 0., 1.), .5, 1., -.5, 1.))
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="isolated_correspondence"):
        cylinder_cylinder_support(*(pair[::-1] if swap else pair), tolerance=1e-9)


@pytest.mark.parametrize("tolerance", [8e-7, 6.743492546193594e-7, 1e-9])
def test_two_omitted_contacts_keep_refusing(tolerance):
    # Codex r1, r2: contacts (0, 1, +-3.37e-7), closer and farther than the tolerance the batch merges points at.
    # Only one omitted corner is ever added.
    pair = (Cylinder((0., 0., -1.), (0., 0., 1.), (0., 1., 0.), 1., 2., 0., .5),
            Cylinder((0., 2.**-44, 0.), (1., 0., 0.), (0., 0., 1.), 1., 1., 3.5, 2.5))
    with pytest.raises(NonparallelCylinderCertificateRefusal, match="published 0, exact 2"):
        cylinder_cylinder_support(*pair, tolerance=tolerance)
    if tolerance < 8e-7:            # the producer itself publishes both in the other order, as before this change
        assert len(cylinder_cylinder_support(*pair[::-1], tolerance=tolerance).points) == 2


def test_a_contact_near_the_inside_of_a_curve_is_not_added():
    # Codex r2: the contact is .0082 from the inside of the record's curve at tolerance .0105, not at one of its ends.
    from anygeometry.r4_legacy_nonparallel_cylinders import certified_missing_contacts
    pair = (Cylinder((-.28, 1., -.96), (.28, 0., .96), (.96, 0., -.28), 2.**-8, 2., 0., 4.),
            Cylinder((0., 0., -1.), (0., 0., 1.), (0., 1., 0.), 1., 2., 0., .5))
    tolerance = .010463169642857142
    full = cylinder_cylinder_support(*pair, tolerance=tolerance)
    assert full.curves and full.points
    record = SupportIntersection(curves=full.curves)
    assert certified_missing_contacts(*pair, lambda: record, tolerance, lambda: None, None) is None


def test_with_an_opt_in_on_the_batch_does_not_retry(monkeypatch):
    # Codex r3: the refusal stands in the batch as on main: the pair is not computed a second time.
    import anygeometry.batch_intersections as batch
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence
    calls, original = [], batch.cylinder_cylinder_support

    def spy(*pair, **kwargs):
        calls.append(kwargs.get("_missing_contacts", True))
        return original(*pair, **kwargs)
    monkeypatch.setattr(batch, "cylinder_cylinder_support", spy)
    monkeypatch.setenv("ANYGEOMETRY_EXPERIMENTAL_PARALLEL_PLANNING", "0")
    model = _crossing(1., 8, 8, 90)
    with experimental_sector_endpoint_incidence(), pytest.raises(GeometryError, match="isolated_correspondence"):
        plan_intersections(model, (1, 10), policy="connect")
    assert calls == [False]
