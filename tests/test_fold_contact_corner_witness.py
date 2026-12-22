"""Tripod strip skins: an undecidable equal-radius mitre fold whose contact point is only a shared CORNER.

Fixture ``data/tripod_strip_corner_pair.json``: the floating tripod (ANYfem tripod builder with stiffener-strip
skins, webs_per_turn=24), arm 2: face 79 (column strip between two stiffener roots) and face 104 (the transition
strip of the next root pair). The supports (r = 6) are a mitre with axes in irrational directions, so the stored
doubles leave the double contact undecidable (K6). The faces meet only at the root vertex at the contact point:
each has a corner there, on opposite rays of the mitre ellipse, and no stored edge is shared. Main refuses with
UNDECIDABLE_CONTACT; the certified corner witness (``anygeometry._corner_contact_certificate``) accepts it because
the corner wedges are proven separated inside the reach ball. Every near miss below must refuse exactly as main.
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction
import json
import math
import pathlib

import numpy as np
import pytest

from anygeometry._corner_contact_certificate import corner_contact_certificate, corner_witness
from anygeometry.analytic_supports import _REACH_MARGIN, undecidable_contact
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import (UNDECIDABLE_CONTACT, _corner_witness, _pair_paths, _pair_paths_exact,
                                             _stored_edge_through)
import os
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cylinder

DATA = pathlib.Path(__file__).resolve().parent / "data" / "tripod_strip_corner_pair.json"


def _curve(record):
    if record["type"] == "line":
        return LinePath(tuple(record["start"]), tuple(record["end"]))
    return EllipticArc(tuple(record["center"]), tuple(record["u_vector"]), tuple(record["v_vector"]),
                       record["start_angle"], record["sweep_angle"])


def _domain(record):
    loops = tuple(tuple(ArrangementPath(_curve(item["curve"]), item["source_edge"], tuple(item["owners"]),
                                        item["decomposition"], tuple(item["member_ids"])) for item in loop)
                  for loop in record["boundaries"])
    return MaterialDomain(record["face_id"], Cylinder(**record["support"]), loops)


def _fixture():
    record = json.loads(DATA.read_text())
    first, second = (_domain(item) for item in record["faces"])
    return first, second, record["tolerance"]


def _required(first, second, tolerance):
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    assert contact.admitted and contact.support is not None
    corner = [(np.asarray(p), r) for p, r in zip(contact.points, contact.reaches)
              if np.linalg.norm(np.asarray(p)-first.boundaries[0][1].curve.evaluate(1.)) < 1e-12]
    assert len(corner) == 2                     # the contact of both support orders, at the root corner
    return corner


def _run(first, second, tolerance, contacts=None):
    return _pair_paths_exact(first, second, None, tolerance, lambda: None,
                             point_contacts=[] if contacts is None else contacts,
                             face_tolerances=(tolerance, tolerance))


def _witnessed(first, second, tolerance, contacts=None):
    """S1: the planner's pair entry with the corner witness (``_pair_paths(..., corner_witness=True)``)."""
    return _pair_paths(first, second, None, tolerance, lambda: None, point_contacts=contacts,
                       face_tolerances=(tolerance, tolerance), corner_witness=True)


#: The certificate's refusal message per near miss, recorded once on the fold branch 608a6ec (probe
#: ``s1_capture_reasons.py``, ``s1_fold_reasons_608a6ec.jsonl`` in the R4 notes): S1 must refuse for the same reason.
_PINNED_REASONS = {
    'test_a_chart_seam_near_the_corner_refuses': ["main's chart cut is not certified away from the face's half cylinder"],
    'test_a_chart_sweep_beyond_one_turn_refuses': ['support chart angles outside the certificate'],
    'test_a_contact_point_that_is_not_a_corner_still_refuses': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_corner_vertex_moved_off_the_contact_refuses[1e-07]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_corner_vertex_moved_off_the_contact_refuses[1e-08]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_corner_vertex_moved_off_the_contact_refuses[1e-09]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[0-axis-1e-07]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[0-axis-1e-08]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[0-axis-1e-09]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[1-normal-1e-07]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[1-normal-1e-08]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[1-normal-1e-09]': ['the meeting set is not within tolerance of the corner'],
    'test_a_face_boundary_perturbed_by_delta_refuses[1-random-1e-07]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[1-random-1e-08]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_face_boundary_perturbed_by_delta_refuses[1-random-1e-09]': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_stored_branch_ray_shared_by_both_corners_refuses': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_a_stored_gap_on_a_ray_level_of_the_ball_refuses': ['a stored junction lies on a ray level of the ball'],
    'test_an_edge_entering_the_reach_ball_refuses': ['a boundary vertex or gap other than the certified corner lies in the ball'],
    'test_each_contact_point_is_witnessed_with_its_own_reach': ['a boundary vertex or gap other than the certified corner lies in the ball', 'a stored junction lies on a ray level of the ball'],
}


def _r4_angular_loop_refusal(error):
    """An R4 angular-loop refusal: a boundary off its support beyond the band (owner decision 26)."""
    text = str(error.value)
    return text.startswith("R4 trim membership refused on face ") and ": angular_loop_" in text


def _refuses_as_main(first, second, tolerance, *, off_support=False):
    """Main's path refuses (UNDECIDABLE_CONTACT), and so does the S1 corner-witness entry, in both operand orders;
    where the fold branch recorded the certificate's reason, S1's reasons at the corner points are the same.

    ``off_support``: a face boundary moved off its support may instead refuse earlier, in R4 angular-loop
    membership (owner decision 26: loop spans keep their radial distance); still a refusal."""
    name = os.environ["PYTEST_CURRENT_TEST"].split("::")[-1].split(" ")[0]
    corner = np.asarray(first.boundaries[0][1].curve.end)
    for a, b in ((first, second), (second, first)):
        with pytest.raises(GeometryError) as error:
            _run(a, b, tolerance)
        if off_support and _r4_angular_loop_refusal(error):
            continue
        assert str(error.value) == UNDECIDABLE_CONTACT
        contacts = []
        with pytest.raises(GeometryError) as error:
            _witnessed(a, b, tolerance, contacts)
        assert str(error.value) == UNDECIDABLE_CONTACT and contacts == []
        if name in _PINNED_REASONS:
            reasons = {reason for point, _radius, reason in error.value.reasons
                       if np.linalg.norm(np.asarray(point)-corner) < 1e-3}
            assert reasons == set(_PINNED_REASONS[name])


_CLOSURE = "angular_loop_closure: declared consecutive endpoints cannot close within the band"


def _refuses_on_face_104(first, second, tolerance, reason):
    """Since PR 70 face 104's trim itself is refused, before the pair certificate is asked (decision 207 item 4):
    main's path and the S1 entry both raise that typed refusal, in both operand orders, and record no contact.
    The S1 witness no longer reached there is asked directly at the corner points: it still refuses the pair, for
    the reasons pinned for this test."""
    name = os.environ["PYTEST_CURRENT_TEST"].split("::")[-1].split(" ")[0]
    corner = np.asarray(first.boundaries[0][1].curve.end)
    for a, b in ((first, second), (second, first)):
        contacts = []
        for call in (lambda: _run(a, b, tolerance), lambda: _witnessed(a, b, tolerance, contacts)):
            with pytest.raises(TrimMembershipRefusal) as error:
                call()
            assert str(error.value) == f"R4 trim membership refused on face 104: {reason}"
        assert contacts == []
        contact, reasons = undecidable_contact(a.support, b.support, tolerance=tolerance), []
        for point, reach in zip(contact.points, contact.reaches):
            if np.linalg.norm(np.asarray(point)-corner) < 1e-3:
                witness, why = corner_witness(a, b, tuple(float(x) for x in point), max(_REACH_MARGIN*reach, tolerance),
                                              tolerance, tolerance)
                assert witness is None
                reasons.append(why)
        assert set(reasons) == set(_PINNED_REASONS[name])


def _map_curves(domain, change):
    """``domain`` with every boundary curve replaced by ``change(curve)``."""
    loops = tuple(tuple(replace(path, curve=change(path.curve)) for path in loop) for loop in domain.boundaries)
    return MaterialDomain(domain.face_id, domain.support, loops)


def _translated(curve, offset):
    offset = np.asarray(offset, dtype=float)
    if type(curve) is LinePath:
        return LinePath(tuple(np.asarray(curve.start)+offset), tuple(np.asarray(curve.end)+offset))
    return replace(curve, center=tuple(np.asarray(curve.center)+offset))


# ------------------------------------------------------------------------------------------ the tripod pair


def test_the_contact_point_is_a_corner_of_both_faces_and_no_stored_edge_is_shared():
    first, second, tolerance = _fixture()
    for point, _reach in _required(first, second, tolerance):
        assert not _stored_edge_through(first, second, point, tolerance)
        for domain in (first, second):
            ends = [np.linalg.norm(path.curve.evaluate(t)-point) for loop in domain.boundaries for path in loop
                    for t in (0., 1.)]
            assert sorted(ends)[1] < 1e-13          # two path ends (one corner) at the contact point


def test_separated_corners_witness_the_contact_and_the_pair_meets_only_there():
    """S1: main's path refuses; the corner-witness entry returns no curve and the one stored corner point (face 104's
    incoming corner line end, source edge 283), in both operand orders."""
    first, second, tolerance = _fixture()
    corner = next(path.curve.end for path in second.boundaries[0] if path.source_edge == 283)
    for a, b in ((first, second), (second, first)):
        with pytest.raises(GeometryError, match="no stored shared edge"):
            _run(a, b, tolerance, [])
        contacts = []
        assert _witnessed(a, b, tolerance, contacts) == ()
        assert [tuple(float(x).hex() for x in point) for point in contacts] == [tuple(x.hex() for x in corner)]


def test_the_certificate_bounds_and_operand_order():
    """Claims C1/C2 hold with margin: wedge gap just under the 67.5 degree mitre value (its bands removed), the
    meeting set within 1e-11 of the corner, the tolerance neighbourhoods within about tolerance / sin(gap)."""
    first, second, tolerance = _fixture()
    for point, reach in _required(first, second, tolerance):
        radius = max(_REACH_MARGIN*reach, tolerance)
        certificate = corner_contact_certificate(first, second, point, radius, tolerance)
        assert certificate is not None
        assert certificate == corner_contact_certificate(second, first, point, radius, tolerance)
        assert Fraction(116, 100) < certificate.gap < Fraction(math.radians(67.5))
        assert certificate.meet_radius < Fraction(1, 10**11)
        assert certificate.tolerance_meet_radius < Fraction(11, 10)*Fraction(tolerance)/Fraction(math.sin(1.16))
        assert certificate.graph_height < Fraction(1, 10**5)


def test_overlapping_corner_wedges_are_no_witness():
    """Fail closed: the same face twice has overlapping (identical) wedges."""
    first, _second, tolerance = _fixture()
    for point, reach in _required(first, _second, tolerance):
        assert not _corner_witness(first, first, point, max(_REACH_MARGIN*reach, tolerance), tolerance)


def test_a_contact_point_that_is_not_a_corner_still_refuses():
    """Fail closed: move face 104's corner 1 mm along its outgoing arc tangent: no corner at the contact point."""
    first, second, tolerance = _fixture()
    (point, _reach), _ = _required(first, second, tolerance)
    loop = list(second.boundaries[0])
    index = next(k for k, path in enumerate(loop) if np.linalg.norm(path.curve.evaluate(1.)-point) < 1e-12)
    incoming, outgoing = loop[index], loop[(index+1) % len(loop)]
    shift = 1e-3*(np.asarray(outgoing.curve.derivative(0.))/np.linalg.norm(outgoing.curve.derivative(0.)))
    line = incoming if type(incoming.curve) is LinePath else outgoing
    moved = LinePath(tuple(line.curve.start), tuple(np.asarray(line.curve.end)+shift)) if line is incoming else \
        LinePath(tuple(np.asarray(line.curve.start)+shift), tuple(line.curve.end))
    loop[loop.index(line)] = replace(line, curve=moved)
    broken = MaterialDomain(second.face_id, second.support, (tuple(loop),)+second.boundaries[1:])
    assert not _corner_witness(first, broken, point, 1e-3, tolerance)
    _refuses_on_face_104(first, broken, tolerance, _CLOSURE)


_DIRECTION = np.array([1., 2., 3.])/math.sqrt(14.)


@pytest.mark.parametrize("delta", [1e-9, 1e-8, 1e-7])
def test_a_corner_vertex_moved_off_the_contact_refuses(delta):
    """Face 104's corner end of its incoming line moved by ``delta``: the corner opens and leaves the contact."""
    first, second, tolerance = _fixture()
    (point, _reach), _ = _required(first, second, tolerance)
    loop = list(second.boundaries[0])
    index = next(k for k, path in enumerate(loop) if np.linalg.norm(path.curve.evaluate(1.)-point) < 1e-12)
    line = loop[index]
    assert type(line.curve) is LinePath
    loop[index] = replace(line, curve=LinePath(tuple(line.curve.start),
                                               tuple(np.asarray(line.curve.end)+delta*_DIRECTION)))
    broken = MaterialDomain(second.face_id, second.support, (tuple(loop),))
    if delta > tolerance:
        _refuses_on_face_104(first, broken, tolerance, _CLOSURE)        # the open corner is wider than the band
    else:
        _refuses_as_main(first, broken, tolerance)


@pytest.mark.parametrize("delta", [1e-9, 1e-8, 1e-7])
@pytest.mark.parametrize("which, along", [(1, "normal"), (0, "axis"), (1, "random")])
def test_a_face_boundary_perturbed_by_delta_refuses(delta, which, along):
    """A whole face's boundary translated by ``delta`` (off its support along the normal, along the strip, or in
    a fixed oblique direction): the corner is no longer at the contact point within the certificate's bound."""
    first, second, tolerance = _fixture()
    faces = [first, second]
    (point, _reach), _ = _required(first, second, tolerance)
    support = faces[which].support
    radial = np.asarray(point)-support.origin
    radial -= float(radial @ support.axis)*support.axis
    offset = {"normal": radial/np.linalg.norm(radial), "axis": np.asarray(support.axis),
              "random": _DIRECTION}[along]*delta
    faces[which] = _map_curves(faces[which], lambda curve: _translated(curve, offset))
    _refuses_as_main(*faces, tolerance, off_support=along != "axis")


def test_a_stored_branch_ray_shared_by_both_corners_refuses():
    """Face 104's corner arc reversed onto face 79's ray of the mitre ellipse: both faces carry the same stored
    branch out of the corner, and the stored gap closing 104's loop now spans the corner (its projection onto the
    support is not certified clear of the ball). No certificate: refused as main. (The clean shared-ray case,
    wedges touching along one branch, is the synthetic gap 0 case below.)"""
    first, second, tolerance = _fixture()
    (point, _reach), _ = _required(first, second, tolerance)
    loop = list(second.boundaries[0])
    index = next(k for k, path in enumerate(loop) if np.linalg.norm(path.curve.evaluate(0.)-point) < 1e-12)
    arc = loop[index].curve
    assert type(arc) is EllipticArc
    loop[index] = replace(loop[index], curve=replace(arc, sweep_angle=-arc.sweep_angle))
    touching = MaterialDomain(second.face_id, second.support, (tuple(loop),))
    assert not _corner_witness(first, touching, point, 5e-3, tolerance)
    _refuses_on_face_104(first, touching, tolerance, _CLOSURE)


def test_an_edge_entering_the_reach_ball_refuses():
    """A small hole in face 79 at half the reach radius from the corner, inside its wedge: refused as main."""
    first, second, tolerance = _fixture()
    (point, reach), _ = _required(first, second, tolerance)
    radius = _REACH_MARGIN*reach
    corner = np.asarray(point)
    down, along = np.array([0., 0., -1.]), np.array([-.5, .8660254037844386, 0.])   # face 79's strip side
    centre = corner+.5*radius*(down+along)/math.sqrt(2.)
    size = .05*radius
    triangle = [centre+size*down, centre+size*along, centre-size*(down+along)]
    hole = tuple(ArrangementPath(LinePath(tuple(a), tuple(b))) for a, b in zip(triangle, triangle[1:]+triangle[:1]))
    holed = MaterialDomain(first.face_id, first.support, first.boundaries+(hole,))
    assert not _corner_witness(holed, second, point, radius, tolerance)
    _refuses_as_main(holed, second, tolerance)


# --------------------------------------------------------------------- synthetic corners on one cylinder

_R, _TOL, _LENGTH = 5e-3, 1e-9, 5e-2
_CYLINDER = Cylinder(origin=(0., 0., -5.), axis=(0., 0., 1.), radial_direction=(1., 0., 0.), radius=6., height=10.,
                     start_angle=-math.pi/2, sweep_angle=math.pi)
_P = (6., 0., 0.)
# Planar angle phi in the certificate's frame at P: f1 = axis (z), f2 = n x f1 = -y.
_GATE = math.asin(1/16)


def _ray(phi, outgoing, length=_LENGTH):
    """A curve on the cylinder leaving P with planar angle ``phi``: the plane section through the axis point of P
    (an ellipse centred on the axis), as the outgoing path (starting at P) or the incoming one (ending at P)."""
    s, c = math.sin(phi), math.cos(phi)
    v = tuple(6/abs(s)*x for x in (0., -s, c))
    theta = length*abs(s)/6
    arc = EllipticArc((0., 0., 0.), (6., 0., 0.), v, 0., theta) if outgoing else \
        EllipticArc((0., 0., 0.), (6., 0., 0.), v, theta, -theta)
    return arc, tuple(float(x) for x in arc.evaluate(1. if outgoing else 0.))


def _convex_face(face_id, phi_out, phi_in, holes=()):
    """The curved triangle P -> X_out -> X_in -> P (its corner at P spans phi_out .. phi_in counter-clockwise)."""
    out, x_out = _ray(phi_out, True)
    back, x_in = _ray(phi_in, False)
    loop = (ArrangementPath(out), ArrangementPath(LinePath(x_out, x_in)), ArrangementPath(back))
    return MaterialDomain(face_id, _CYLINDER, (loop,)+tuple(holes))


def _reflex_face(face_id, phi_out, phi_in):
    """The dart P -> X_out -> Y -> X_in -> P, Y opposite the corner: the material side at P is the reflex one."""
    out, x_out = _ray(phi_out, True)
    back, x_in = _ray(phi_in, False)
    _arc, y = _ray(.5*(phi_out+phi_in)+math.pi, True, 2*_LENGTH)
    loop = (ArrangementPath(out), ArrangementPath(LinePath(x_out, y)), ArrangementPath(LinePath(y, x_in)),
            ArrangementPath(back))
    return MaterialDomain(face_id, _CYLINDER, (loop,))


def _hole_at(distance, phi, size):
    """A small triangle of chords around the cylinder point at ``distance`` from P along planar angle phi."""
    def at(u, w):
        return (math.sqrt(36.-w*w), -w, u)
    cu, cw = distance*math.cos(phi), distance*math.sin(phi)
    points = [at(cu+size, cw), at(cu, cw+size), at(cu-size, cw-size)]
    return tuple(ArrangementPath(LinePath(a, b)) for a, b in zip(points, points[1:]+points[:1]))


def _certify(first, second):
    return corner_contact_certificate(first, second, _P, _R, _TOL)


def test_synthetic_separated_corners_are_certified():
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _convex_face(2, math.radians(40), math.radians(120))
    certificate = _certify(a, b)
    assert certificate is not None and certificate == _certify(b, a)
    assert math.radians(57) < certificate.gap < math.radians(60)      # bands: about kappa s1 / 2 each
    assert certificate.meet_radius <= _TOL


@pytest.mark.parametrize("gap", [-.05, 0., 1e-12, 1e-9, 1e-6, 1e-3, .03, _GATE-1e-4])
def test_synthetic_nearly_touching_wedges_refuse(gap):
    """Overlapping, touching (gap 0: both corners on one stored branch ray), nearly touching and
    just-under-the-gate wedges: no certificate."""
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _convex_face(2, math.radians(-20)+gap, math.radians(100))
    assert _certify(a, b) is None
    assert _certify(b, a) is None


def test_synthetic_gap_above_the_gate_is_certified():
    """Positive control for the gate tests: a true gap of 0.1 rad (gate 0.0625) is certified."""
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _convex_face(2, math.radians(-20)+.1, math.radians(100))
    certificate = _certify(a, b)
    assert certificate is not None and _GATE < certificate.gap < .1


def test_synthetic_reflex_corner_refuses():
    """The same two rays, the material on the reflex side: refused (its convex twin is certified)."""
    b = _convex_face(2, math.radians(40), math.radians(120))
    assert _certify(_convex_face(1, math.radians(-100), math.radians(-20)), b) is not None
    assert _certify(_reflex_face(1, math.radians(-100), math.radians(-20)), b) is None


def test_synthetic_edge_entering_the_ball_refuses():
    """A hole whose edges come within the reach ball refuses; the same hole well outside it is certified."""
    b = _convex_face(2, math.radians(40), math.radians(120))
    phi = math.radians(-60)
    near = _convex_face(1, math.radians(-100), math.radians(-20), holes=(_hole_at(.5*_R, phi, .1*_R),))
    far = _convex_face(1, math.radians(-100), math.radians(-20), holes=(_hole_at(4*_R, phi, .1*_R),))
    assert _certify(near, b) is None
    assert _certify(far, b) is not None


def test_synthetic_corner_off_the_contact_point_refuses():
    """The corner 1e-9 .. 1e-7 away from the contact point (data perturbation): no certificate."""
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _convex_face(2, math.radians(40), math.radians(120))
    for delta in (1e-9, 1e-8, 1e-7):
        assert corner_contact_certificate(a, b, (6., 0., delta), _R, _TOL) is None


# ------------------------------------------------------------------ review round 2 (Astra on 835fdbb)


def _with_start_angle(domain, angle):
    return replace(domain, support=replace(domain.support, start_angle=angle))


def test_a_chart_seam_near_the_corner_refuses():
    """Main reads membership in the support's periodic chart; a seam 1.4 / 1.62 rad (P at pi/2) runs through
    the faces near the corner, where main finds interior points of both faces 0.002 from the corner."""
    first, second, tolerance = _fixture()
    first, second = _with_start_angle(first, 1.4), _with_start_angle(second, 1.62)
    for point, reach in _required(first, second, tolerance):
        assert corner_contact_certificate(first, second, point, _REACH_MARGIN*reach, tolerance) is None
    _refuses_as_main(first, second, tolerance)


def test_the_fixture_seam_is_far_from_the_corner():
    """Control: the stored seam (start -0.131 rad, about 97 degrees from P) keeps the certificate."""
    first, second, tolerance = _fixture()
    point, reach = _required(first, second, tolerance)[0]
    assert corner_contact_certificate(first, second, point, _REACH_MARGIN*reach, tolerance) is not None


def test_a_twice_wound_outer_loop_refuses():
    """Main's rule is nonzero winding: a rectangle traversed twice around the corner (joined by a retraced
    segment outside the ball) makes the reflex side material for main although its crossing parity is even."""
    a = _convex_face(1, math.radians(-100), math.radians(-20))
    b = _convex_face(2, math.radians(40), math.radians(120))
    loop = list(a.boundaries[0])
    v = loop[1].curve.start

    def surf(y, z):
        return (math.sqrt(36-y*y), y, z)
    rect = [surf(.09, .1), surf(-.09, .1), surf(-.09, -.1), surf(.09, -.1)]
    seq = [v]+rect*2+[rect[0], v]
    extra = [ArrangementPath(LinePath(x, y)) for x, y in zip(seq, seq[1:])]
    wound = replace(a, boundaries=(tuple(loop[:1]+extra+loop[1:]),))
    probe = (math.sqrt(36-.001**2), .001, .0001)                   # 0.001 from the corner, on the reflex side
    assert wound.contains(LinePath(probe, probe), 0., _TOL, boundary=False)
    assert _certify(wound, b) is None


def _translate_face(domain, offset):
    moved = _map_curves(domain, lambda curve: _translated(curve, offset))
    return replace(moved, support=replace(domain.support, origin=domain.support.origin+offset))


def test_each_contact_point_is_witnessed_with_its_own_reach():
    """Translated by (64, 64, 64) the two contact orders give the same point with reaches 0.00567 / 0.00510; a
    hole in face 79 between those radii must refuse in both face orders (a dict keyed by point kept only one)."""
    first, second, tolerance = _fixture()
    offset = np.array([64., 64., 64.])
    first, second = _translate_face(first, offset), _translate_face(second, offset)
    contact = undecidable_contact(second.support, first.support, tolerance=tolerance)
    corner = np.asarray(first.boundaries[0][1].curve.evaluate(1.))
    near = [(tuple(p), r) for p, r in zip(contact.points, contact.reaches) if np.linalg.norm(np.asarray(p)-corner) < 1e-10]
    assert len({p for p, _r in near}) == 1 and len({r for _p, r in near}) == 2
    radii = sorted(_REACH_MARGIN*r for _p, r in near)
    down, along = np.array([0., 0., -1.]), np.array([-.5, .8660254037844386, 0.])
    centre = corner+.5*(radii[0]+radii[1])*(down+along)/math.sqrt(2.)
    size = .02*(radii[1]-radii[0])
    triangle = [centre+size*down, centre+size*along, centre-size*(down+along)]
    hole = tuple(ArrangementPath(LinePath(tuple(a), tuple(b))) for a, b in zip(triangle, triangle[1:]+triangle[:1]))
    holed = MaterialDomain(first.face_id, first.support, first.boundaries+(hole,))
    _refuses_as_main(holed, second, tolerance)


def test_a_passing_corner_never_changes_mains_refusal_when_the_mitre_support_is_missing():
    """Face 104's radius 7 ULPs smaller: admitted, no certified mitre ellipses, a witness required at the corner.
    Main refuses with UNDECIDABLE_CONTACT (no stored edge); a passing corner must not turn that into
    UNSUPPORTED_CONTACT (reproduced at 835fdbb)."""
    first, second, tolerance = _fixture()
    found = replace(second, support=replace(second.support, radius=6.-7*np.spacing(6.)))
    contact = undecidable_contact(first.support, found.support, tolerance=tolerance)
    assert contact.admitted and contact.support is None
    _refuses_as_main(first, found, tolerance)


@pytest.mark.parametrize("key, value", [("start_angle", float("nan")), ("start_angle", float("inf")),
                                        ("start_angle", 1e308), ("radial_direction", (0., 1e308, 0.))])
def test_an_invalid_support_chart_refuses(key, value):
    with np.errstate(all="ignore"):
        support = replace(_CYLINDER, **{key: value})
    a = MaterialDomain(1, support, _convex_face(1, math.radians(-100), math.radians(-20)).boundaries)
    b = _convex_face(2, math.radians(40), math.radians(120))
    assert _certify(a, b) is None


@pytest.mark.parametrize("start, sweep, certified", [(-math.pi, math.pi, False), (-math.pi/2, math.pi, True),
                                                     (0., math.tau, False), (math.pi, math.tau, True)])
def test_main_chart_cut_must_be_far_from_the_corner(start, sweep, certified):
    """Main's chart cut sits at start + sweep/2 + pi (``_angle_on_sweep``); P is at azimuth 0 of _CYLINDER."""
    support = replace(_CYLINDER, start_angle=start, sweep_angle=sweep)
    a = MaterialDomain(1, support, _convex_face(1, math.radians(-100), math.radians(-20)).boundaries)
    b = MaterialDomain(2, support, _convex_face(2, math.radians(40), math.radians(120)).boundaries)
    assert (_certify(a, b) is not None) is certified


# ------------------------------------------------------------------ review round 3 (Codex re-review of cac0a12)


def _extended_104(sweep_start=None, sweep=None, gap_at=None):
    """Face 104 with its far chord replaced by a long detour of rulings and circles on its support (the round-3
    reviewer's construction); optionally a support chart change, or a stored gap of 4 t in one far axial edge at
    the axial offset ``gap_at`` from the corner."""
    first, second, tolerance = _fixture()
    point = np.array(_required(first, second, tolerance)[0][0])
    s = second.support
    base = (point-s.origin) @ s.axis

    def surf(dth, z):
        th = math.pi/2+dth
        return tuple(s.origin+(base+z)*s.axis+6*(math.cos(th)*s.radial_direction+math.sin(th)*s.circumferential_direction))
    loop = list(second.boundaries[0])
    chord = loop[1].curve
    steps = (.4, .65, .85, 1.10, 1.35)
    vs = ([tuple(chord.evaluate(0.))]+[surf(x, .65) for x in steps]+[surf(1.35, -.1), surf(1.45, -.1), surf(1.45, 1.8)]
          + [surf(x, 1.8) for x in reversed(steps)]+[tuple(chord.evaluate(1.))])
    paths = [ArrangementPath(LinePath(x, y)) for x, y in zip(vs, vs[1:])]
    if gap_at is not None:
        index = next(i for i, path in enumerate(paths) if path.curve.start == surf(1.45, -.1))
        paths[index:index+1] = [ArrangementPath(LinePath(surf(1.45, -.1), surf(1.45, gap_at-2*tolerance))),
                                ArrangementPath(LinePath(surf(1.45, gap_at+2*tolerance), surf(1.45, 1.8)))]
    support = s if sweep is None else replace(s, start_angle=sweep_start, sweep_angle=sweep)
    return first, replace(second, support=support, boundaries=(tuple(loop[:1]+paths+loop[2:]),)), tolerance


def test_a_chart_sweep_beyond_one_turn_refuses():
    """Sweep 7 rad: main wraps at the start (not at start + sweep/2 + pi) and the far boundary crosses it."""
    first, second, tolerance = _extended_104(math.pi/2+1.4, 7.)
    for point, reach in _required(first, second, tolerance):
        assert corner_contact_certificate(first, second, point, _REACH_MARGIN*reach, tolerance) is None
    _refuses_on_face_104(first, second, tolerance, "input_range: B6")   # sweeps beyond one turn (decision 50)


def test_a_stored_gap_on_a_ray_level_of_the_ball_refuses():
    """A 4 t gap in a far axial edge at an axial level of the reach ball: main's ray at that level sees no
    crossing there, so its membership is not the closed loop's winding inside the ball."""
    first, second, tolerance = _extended_104(gap_at=-.0018477590600099294)
    for point, reach in _required(first, second, tolerance):
        assert corner_contact_certificate(first, second, point, _REACH_MARGIN*reach, tolerance) is None
    _refuses_on_face_104(first, second, tolerance, _CLOSURE)


def test_the_extended_face_without_gap_or_chart_change_keeps_its_certificate():
    """Control for the two round-3 cases: the same detour, closed and in the stored chart, is certified."""
    first, second, tolerance = _extended_104()
    point, reach = _required(first, second, tolerance)[0]
    assert corner_contact_certificate(first, second, point, _REACH_MARGIN*reach, tolerance) is not None


def test_main_angle_snapping_on_a_huge_radius_refuses():
    """Radius 1e8, start 0, sweep 1: main snapped azimuths within 64 eps of the start (metres at this radius), so
    its boundary-inclusive membership put points 8e-7 from the corner in both faces. The probe is outside both
    (6.1e-7 and 1.4e-7 from their boundaries, tolerance 1e-9): face 1 answers so since PR 70, face 2 refuses, and
    the corner has no certificate."""
    r = 1e8
    support = replace(_CYLINDER, radius=r, start_angle=0., sweep_angle=1.)
    corner = (r, 0., 0.)

    def ray(phi, out):
        s, c = math.sin(phi), math.cos(phi)
        v = (0., -r*math.copysign(1., s), r*c/abs(s))
        h = .05*abs(s)/r
        arc = EllipticArc((0., 0., 0.), corner, v, 0. if out else h, h if out else -h)
        return arc, tuple(arc.evaluate(1. if out else 0.))

    def big(i, lo, hi):
        c, x = ray(math.radians(lo), True)
        d, y = ray(math.radians(hi), False)
        return MaterialDomain(i, support, ((ArrangementPath(c), ArrangementPath(LinePath(x, y)), ArrangementPath(d)),))
    a, b = big(1, -70, -50), big(2, -30, -10)
    probe = LinePath((r, 0., 8e-7), (r, 0., 8e-7))
    for domain, gap in ((a, 6.13e-7), (b, 1.39e-7)):
        # the distance of the probe to the face's triangle in (y, z), and that it is outside; the arcs' height
        # over their chords is below 1e-11 here
        arc, line = domain.boundaries[0][0].curve, domain.boundaries[0][1].curve
        triangle = [np.asarray(p)[1:] for p in (corner, line.start, line.end)]
        q = np.array((0., 8e-7))
        sides, distances = [], []
        for p, e in zip(triangle, triangle[1:]+triangle[:1]):
            sides.append((e[0]-p[0])*(q[1]-p[1])-(e[1]-p[1])*(q[0]-p[0]))
            distances.append(np.linalg.norm(q-p-np.clip((q-p) @ (e-p)/((e-p) @ (e-p)), 0., 1.)*(e-p)))
        assert not (min(sides) >= 0 or max(sides) <= 0)
        assert min(distances) == pytest.approx(gap, rel=1e-2) and min(distances) > 100*_TOL
        assert type(arc) is EllipticArc
    assert a.contains(probe, 0., _TOL) is False
    with pytest.raises(TrimMembershipRefusal) as error:
        b.contains(probe, 0., _TOL)
    assert str(error.value) == ("R4 trim membership refused on face 2: angular_loop_membership: lift, closure or "
                                "boundary band could not be certified")
    assert corner_contact_certificate(a, b, corner, _R, _TOL) is None
