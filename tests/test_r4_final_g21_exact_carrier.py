"""R4 final fix G21 (owner decisions 119-122, round 8, Task M of REDESIGN-SPEC.md; findings rev/out_7.txt 1-2,
out_6.txt, out_F.txt): with both R4 contexts off, main's float route on a Cylinder/Cone face (the contexts-off
fallback) answers a query station only once main's answer is proved for the exact station (its stored binary64
data read as rationals; no rounding allowance), and keeps a trace only once the whole trace is proved on the
face's surface within the tolerance (not a sampled midpoint)."""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, CylinderIntersectionCurve, GeometryError
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Plane


def _sector(shift=(0., 0., 0.), start=0.):
    """A unit z-axis cylinder sector (angles [start, start+.8], heights [0, 1]) moved by ``shift``, bounded by its own
    arcs and rulings, without an admitted partial-trim certificate (both R4 contexts off)."""
    x, y, z = shift
    support = Cylinder((x, y, z), (0, 0, 1), (1, 0, 0), 1, 1, start, .8)
    lower = EllipticArc((x, y, z), (1, 0, 0), (0, 1, 0), start, .8)
    upper = EllipticArc((x, y, z+1), (1, 0, 0), (0, 1, 0), start+.8, -.8)
    edges = (lower, LinePath(tuple(lower.evaluate(1)), tuple(upper.evaluate(0))), upper,
             LinePath(tuple(upper.evaluate(1)), tuple(lower.evaluate(0))))
    loops = (tuple(ArrangementPath(edge, index+1) for index, edge in enumerate(edges)),)
    return MaterialDomain(1, support, loops, _default_partial_trim=(None, loops))


def test_trace_off_the_face_between_its_sampled_stations_is_refused():
    # out_7 finding 1: both ends and the midpoint lie on the cylinder; the quarter stations are 9.42e-6 outside.
    domain = _sector(start=-.4)
    arc = EllipticArc((.5, 0, .5), (.5, 0, 0), (0, .7088841665643433, 0), -.2, .4)
    for t in (0., .5, 1.):
        point = np.asarray(arc.evaluate(t), dtype=float)
        assert abs(math.hypot(point[0], point[1])-1) < 1e-12
    quarter = np.asarray(arc.evaluate(.25), dtype=float)
    assert math.hypot(quarter[0], quarter[1])-1 > 9e-6
    with pytest.raises(TrimMembershipRefusal):
        arrange_material(domain, (ArrangementPath(arc),), tolerance=1e-8)      # was (afde2e3): 4 cells


def test_far_line_whose_evaluation_cancels_its_radial_offset_is_refused():
    # out_7 finding 2: the endpoint (1 + 2**-25, 0, .5) evaluates to radius 1; the whole segment is exterior.
    domain = _sector(start=-.4)
    line = LinePath((2.**30, 0, .5), (1+2.**-25, 0, .5))
    assert float(line.evaluate(1.)[0]) == 1.
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(line, 1., 1e-8)                                     # was (afde2e3): True


@pytest.mark.parametrize("face_first", [True, False], ids=["face_first", "face_second"])
def test_exact_station_under_a_large_axial_translation_is_answered_in_both_carrier_orders(face_first):
    # out_6 finding 2 (G20 documented limit, now resolved): the station (1, 0, 2**20 + .75) is exactly on the face.
    shift = (0., 0., 2.**20)
    domain = _sector(shift, start=-.4)
    other = Cylinder((0., 0., 2.**20+.5), (1, 0, 0), (0, 1, 0), .25, 1)
    branch = (CylinderIntersectionCurve(domain.support, other, 0., .1, 1) if face_first
              else CylinderIntersectionCurve(other, domain.support, math.pi/2, .1, 1))
    x, y, z = (float(value) for value in branch.evaluate(0.))
    assert (x, z) == (1., 2.**20+.75) and abs(y) < 1e-16
    assert domain.contains(branch, 0., 1e-8) is True                        # was (afde2e3): partial_trim_source


def test_axial_rounding_across_the_boundary_still_refuses():
    # out_6 finding 1: the float station rounds onto the upper boundary; the exact one is 5.96e-8 above it.
    shift = (0., 0., 2.**30)
    domain = _sector(shift, start=-.4)
    branch = CylinderIntersectionCurve(
        domain.support, Cylinder((0., 0., 2.**30+.5), (1, 0, 0), (0, 1, 0), .5+2.**-24, 1), 0., .1, 1)
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(branch, 0., 1e-8)


_SCALE_XY = ((2., 0., 0., 0.), (0., 2., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))


def _off_face_quadric():
    return QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 2, 1),
                                    Plane((0, 0, .5), (1, 0, 0), (0, 1, 0)), .35, .1)


@pytest.mark.parametrize("case", ["quadric", "arc", "far_x", "scaled_branch"])
def test_earlier_carrier_findings_still_refuse(case):
    domain = _sector()
    if case == "quadric":                                   # out_F finding 2
        curve = _off_face_quadric()
    elif case == "arc":
        curve = EllipticArc((0, 0, .5), (2, 0, 0), (0, 2, 0), .35, .1)
    elif case == "far_x":                                   # G16: a 2**40 radial-plane translation
        domain = _sector((2.**40, 0., 0.))
        curve = CylinderIntersectionCurve(domain.support, Cylinder((2.**40, 0, .5), (1, 0, 0), (0, 1, 0), .5, 1),
                                          .35, .1, 1)
    else:                                                   # an affine image of an on-face branch
        curve = CylinderIntersectionCurve(domain.support, Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), .5, 1),
                                          .35, .1, 1, transform=_SCALE_XY)
    with pytest.raises(TrimMembershipRefusal):
        domain.contains(curve, .5, 1e-8)
    if case in ("quadric", "arc"):
        with pytest.raises(GeometryError):
            arrange_material(domain, (ArrangementPath(curve),), tolerance=1e-8)


def _on_face_curves():
    arc = EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), .35, .1)
    ruling = LinePath((math.cos(.4), math.sin(.4), .2), (math.cos(.4), math.sin(.4), .8))
    edge = LinePath((1., 0., .2), (1., 0., .8))
    return {
        "arc": arc, "ruling": ruling, "edge": edge,
        "branch": CylinderIntersectionCurve(_sector().support, Cylinder((0, 0, .5), (1, 0, 0), (0, 1, 0), .5, 1),
                                            .35, .1, 1),
        "upper": EllipticArc((0, 0, 1.), (1, 0, 0), (0, 1, 0), .35, .1),
        "above": EllipticArc((0, 0, 1.5), (1, 0, 0), (0, 1, 0), .35, .1),
        "outside": EllipticArc((0, 0, .5), (1, 0, 0), (0, 1, 0), 1., .1),
        "long": EllipticArc((0, 0, .25), (1, 0, 0), (0, 1, 0), -.3, 1.4),
    }


# Main's answers (r4-fullreg/main, the same calls), compared literally.
_MAIN_CONTAINS = [("arc", .5, True, True), ("arc", 0., True, True), ("arc", 1., True, True),
                  ("ruling", .5, True, True), ("branch", .5, True, True), ("edge", .5, True, True),
                  ("edge", .5, False, False), ("upper", .5, True, True), ("upper", .5, False, False),
                  ("above", .5, True, False), ("outside", .5, True, False)]


@pytest.mark.parametrize("name, parameter, boundary, expected", _MAIN_CONTAINS)
def test_ordinary_on_face_queries_keep_mains_answer(name, parameter, boundary, expected):
    assert _sector().contains(_on_face_curves()[name], parameter, 1e-8, boundary=boundary) is expected


@pytest.mark.parametrize("names, cells", [(("arc",), 4), (("branch",), 4), (("ruling",), 2), (("long",), 2),
                                          (("long", "ruling"), 4)])
def test_ordinary_on_face_traces_keep_mains_arrangement(names, cells):
    curves = _on_face_curves()
    result = arrange_material(_sector(), tuple(ArrangementPath(curves[name]) for name in names), tolerance=1e-8)
    assert len(result.cells) == cells
