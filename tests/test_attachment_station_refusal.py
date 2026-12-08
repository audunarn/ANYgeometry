"""Route-written face stations must name their point (owner: "narrow to the defect", 2026-12-05).

``GeometryModel.face_local_uv`` clips a chart inverse to the unit square, and a ``Plane`` frame need
not cover its face. The batch route stored the foot of a member at (8, 5, 0) on a 10 m plate with a
5 m frame as uv (1, 1) = (5, 5, 0), 3 m away, and ANYmesh coupled the beam there silently; the
pairwise route did the same. Both routes now refuse such a station with ``AttachmentStationMismatch``
and roll back; records whose station lies inside the chart are written exactly as before.
"""
import numpy as np
import pytest

from anygeometry import (AttachmentKind, AttachmentStationMismatch, AttachmentTargetKind,
                         ConnectionIntent, GeometryError, GeometryModel, IntersectionBatchPolicy,
                         ParameterRange, apply_imprint, apply_intersections, plan_imprint,
                         plan_intersections)
from anygeometry.member_joints import _member_point
from anygeometry.operations import punch_hole
from anygeometry.surfaces import Plane


def _holed_plate_with_member(frame, foot=(8., 5., 0.)):
    model = GeometryModel()
    corners = model.add_points(((0., 0., 0.), (10., 0., 0.), (10., 10., 0.), (0., 10., 0.)))
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                          surface=Plane((0., 0., 0.), (frame, 0., 0.), (0., frame, 0.)))
    punch_hole(model, face, (3., 3., 0.), 1.)
    x = foot[0]
    wall_points = model.add_points(((x, -1., -1.), (x, 13., -1.), (x, 13., 2.), (x, -1., 2.)))
    wall = model.add_face([model.add_line(a, b) for a, b in zip(wall_points, wall_points[1:] + wall_points[:1])],
                          surface=Plane((x, -1., -1.), (0., 14., 0.), (0., 0., 3.)))
    member = model.add_member((model.add_line(*model.add_points((foot, (foot[0] + 2., foot[1], 5.)))),))
    operands = (model.handle("face", face), model.handle("face", wall), model.handle("member", member))
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
    return model, member, lambda: apply_intersections(
        model, plan_intersections(model, operands, policy=policy), policy=policy)


def _station_error(model, attachment):
    face = int(attachment.metadata.to_dict().get("face_sequence", [attachment.target_id])[0])
    u, v = (item.start for item in attachment.target_parameters)
    return float(np.linalg.norm(model.face_point(face, u, v)
                                - _member_point(model, attachment.member_id, attachment.member_range.start)))


def test_batch_station_outside_the_plane_frame_is_refused_and_rolled_back():
    model, member, apply = _holed_plate_with_member(5.)
    revision, faces, edges = model.revision, dict(model.faces), dict(model.edges)
    with pytest.raises(AttachmentStationMismatch) as caught:
        apply()
    error = caught.value
    assert isinstance(error, GeometryError)
    assert error.member_id == member
    assert error.distance == pytest.approx(3.0) and error.distance > error.tolerance
    assert np.allclose(error.point, (8., 5., 0.)) and np.allclose(error.stored_point, (5., 5., 0.))
    assert model.revision == revision and dict(model.faces) == faces and dict(model.edges) == edges
    assert not model.attachments


def test_batch_station_inside_the_plane_frame_is_unchanged():
    model, member, apply = _holed_plate_with_member(20.)
    apply()
    attachments = [a for a in model.attachments.values() if a.member_id == member]
    assert len(attachments) == 2
    assert sorted(tuple(r.start for r in a.target_parameters) for a in attachments) == [(.4, .25), (1., 1.)]
    assert all(_station_error(model, a) <= 1e-12 for a in attachments)


def _unit_frame_plate(frame=1.):
    model = GeometryModel()
    corners = model.add_points(((0., 0., 0.), (10., 0., 0.), (10., 10., 0.), (0., 10., 0.)))
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                          surface=Plane((0., 0., 0.), (frame, 0., 0.), (0., frame, 0.)))
    return model, face


def _imprint(model, member, face):
    policy = ConnectionIntent.CONTACT_ONLY
    return apply_imprint(model, plan_imprint(model, model.handle("member", member), model.handle("face", face),
                                             policy=policy), policy=policy)


def test_pairwise_crossing_outside_the_plane_frame_is_refused_and_rolled_back():
    # On main the record stored uv (1, 1) = (1, 1, 0), 5.66 m from the crossing at (5, 5, 0).
    model, face = _unit_frame_plate()
    member = model.add_member((model.add_line(*model.add_points(((5., 5., -1.), (5., 5., 1.)))),))
    revision = model.revision
    with pytest.raises(AttachmentStationMismatch) as caught:
        _imprint(model, member, face)
    assert caught.value.distance == pytest.approx(np.hypot(4., 4.))
    assert np.allclose(caught.value.point, (5., 5., 0.)) and np.allclose(caught.value.stored_point, (1., 1., 0.))
    assert model.revision == revision and not model.attachments


def test_pairwise_crossing_inside_the_plane_frame_is_unchanged():
    model, face = _unit_frame_plate()
    member = model.add_member((model.add_line(*model.add_points(((.5, .25, -1.), (.5, .25, 1.)))),))
    application = _imprint(model, member, face)
    attachment = next(model.attachments[item.id] for item in application.relations if item.kind == "attachment")
    assert tuple((r.start, r.end) for r in attachment.target_parameters) == ((.5, .5), (.25, .25))


def test_pairwise_member_in_the_plate_beyond_the_frame_is_refused():
    # Coplanar member from (0.2, 0.2) to (4, 0.2): its far end clipped to u = 1 names (1, 0.2, 0), 3 m short.
    model, face = _unit_frame_plate()
    member = model.add_member((model.add_line(*model.add_points(((.2, .2, 0.), (4., .2, 0.)))),))
    with pytest.raises(AttachmentStationMismatch) as caught:
        _imprint(model, member, face)
    assert caught.value.distance == pytest.approx(3.0)
    assert not model.attachments


def test_pairwise_member_in_the_plate_inside_the_frame_is_unchanged():
    model, face = _unit_frame_plate(10.)
    member = model.add_member((model.add_line(*model.add_points(((2., 2., 0.), (8., 2., 0.)))),))
    application = _imprint(model, member, face)
    attachment = next(model.attachments[item.id] for item in application.relations if item.kind == "attachment")
    assert [v for r in attachment.target_parameters for v in (r.start, r.end)] == pytest.approx(
        [.2, .8, .2, .2], rel=0, abs=1e-12)


def test_station_just_outside_the_frame_within_tolerance_is_not_refused():
    # A station 1e-12 m beyond the frame edge is clipped by far less than the route tolerance.
    model, face = _unit_frame_plate(10.)
    x = 10. + 1e-12
    member = model.add_member((model.add_line(*model.add_points(((x, 5., -1.), (x, 5., 1.)))),))
    try:
        _imprint(model, member, face)
    except AttachmentStationMismatch:  # pragma: no cover - the regression this guards
        pytest.fail("a station clipped within tolerance was refused")
    except GeometryError:
        pass  # the route may classify a boundary touch differently; only the station refusal matters



def test_pairwise_arc_station_on_a_parameterized_plane_is_not_refused():
    # Review r1: the curved route computes uv on the 10 m support; a 1 m parameterization must not make the
    # guard read that correct station (0.45, 0.4) = (4.5, 4, 0) in the other chart (62ac2f4 stores it).
    model, face = _unit_frame_plate(10.)
    model.set_face_parameterization(face, Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    start, via, end = model.add_points(((4., 4., -1.), (4.5, 4., 0.), (4., 4., 1.)))
    member = model.add_member((model.add_arc(start, via, end),))
    application = _imprint(model, member, face)
    attachment = next(model.attachments[item.id] for item in application.relations if item.kind == "attachment")
    assert [v for r in attachment.target_parameters for v in (r.start, r.end)] == pytest.approx(
        [.45, .45, .4, .4], rel=0, abs=1e-12)


# Documented known gaps (owner, 2026-12-05: "cover ordinary faces only"). A face with a separate
# parameterization is not checked by either route, so a clipped station there is still stored as on 62ac2f4.
# The strict xfail states the wanted refusal; it is not a pass.
_PARAMETERIZED_GAP = pytest.mark.xfail(
    strict=True, raises=AssertionError,
    reason="known gap: faces with a separate parameterization are not checked (docs/ATTACHMENT_STATION_REFUSAL.md)")


@_PARAMETERIZED_GAP
def test_known_gap_batch_station_outside_a_parameterization_is_not_checked():
    model, member, apply = _holed_plate_with_member(20.)
    plate = min(model.faces)
    model.set_face_parameterization(plate, Plane((0., 0., 0.), (5., 0., 0.), (0., 5., 0.)))
    try:
        apply()
    except AttachmentStationMismatch:
        return
    raise AssertionError("not checked: the clipped station was stored as on 62ac2f4")


@_PARAMETERIZED_GAP
def test_known_gap_pairwise_station_outside_a_parameterization_is_not_checked():
    model, face = _unit_frame_plate()
    model.set_face_parameterization(face, Plane((0., 0., 0.), (2., 0., 0.), (0., 2., 0.)))
    member = model.add_member((model.add_line(*model.add_points(((5., 5., -1.), (5., 5., 1.)))),))
    try:
        _imprint(model, member, face)
    except AttachmentStationMismatch:
        return
    raise AssertionError("not checked: the station was stored as on 62ac2f4")


def _plate_on(surface):
    model = GeometryModel()
    corners = model.add_points([(x, y, 0.) for x, y in ((-5., -5.), (5., -5.), (5., 5.), (-5., 5.))])
    face = model.add_face([model.add_line(a, b) for a, b in zip(corners, corners[1:] + corners[:1])],
                          surface=surface)
    return model, face


def _crossing(model, face, point, offset=(0., 0., 0.)):
    point = np.asarray(point, dtype=float)
    ends = (point + np.asarray(offset) + (0., 0., -1.), point + np.asarray(offset) + (0., 0., 1.))
    member = model.add_member((model.add_line(*model.add_points(tuple(map(tuple, ends)))),))
    return member, _imprint(model, member, face)


def test_skew_plane_station_stored_exactly_is_not_refused():
    # Review dc3dc57: (0, 0, 0) is uv (1, 0.5) exactly; 62ac2f4 stores it. Rebuilding the witness from
    # local_uv (1 + 1 ulp) put it 1.86e-9 m away and refused the correct record.
    model, face = _plate_on(Plane((-1e7, -2e7, 0.), (0., 1e7, 0.), (2e7, 2e7, 0.)))
    _member, application = _crossing(model, face, (0., 0., 0.))
    attachment = next(model.attachments[item.id] for item in application.relations if item.kind == "attachment")
    assert tuple(r.start for r in attachment.target_parameters) == (1., .5)


def test_clip_beyond_tolerance_on_a_large_frame_is_refused():
    # Review dc3dc57: a 4e6 m frame ending at x = 0; the crossing at x = 1.3e-9 m was clipped to (0, 0, 0),
    # 1.3e-9 m away (tolerance 1e-9), but the rebuilt witness measured 9.31e-10 m and the clip was stored.
    k = 4e6
    model, face = _plate_on(Plane((-k, -k * .5, 0.), (k, 0., 0.), (0., k, 0.)))
    with pytest.raises(AttachmentStationMismatch) as caught:
        _crossing(model, face, (1.3e-9, 0., 0.))
    assert caught.value.distance == pytest.approx(1.3e-9, rel=1e-6) and caught.value.tolerance == 1e-9
    assert not model.attachments


def test_witness_slightly_off_the_plane_inside_the_frame_edge_is_not_refused():
    # Only the in-plane separation is the clipping; a witness off the support by less than the route's
    # tolerance must not add its normal offset to the measure. The station sits on the frame edge.
    from anygeometry.attachment_stations import require_route_station
    model, face = _plate_on(Plane((-5., -5., 0.), (10., 0., 0.), (0., 10., 0.)))
    require_route_station(model, face, (5. + 1e-13, 0., 8e-10), (1., .5), 1e-9)
    with pytest.raises(AttachmentStationMismatch):
        require_route_station(model, face, (5. + 2e-9, 0., 8e-10), (1., .5), 1e-9)
