"""R4 final fix G29 (owner decisions 127-129, final-fix round 14; findings rev/out_13.txt 1-2): with both R4 contexts
off, main's fallback route accepts a linear quadric trace's published points only on exact evidence in the FACE's
frame: a transformed trace is never covered by the first-support (ruling-carrier) shortcut, because the transform
turns the evaluator's root error into displacement off the face (the face's function pulled back through the
transform is charged with its scale), and a second quadric equivalent to the face up to a NEGATIVE or non-unit factor
keeps main's answer (the error bound scales by ``|mu|``)."""
import math

import numpy as np
import pytest

from anygeometry import Cylinder
from anygeometry.material_arrangement import _clip_intervals
from anygeometry.quadric_algebra import QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from test_r4_final_g23_exact_station_and_branch import _sector


# Finding 1: the transform (x, y, z) -> (512 z, 512 y, x - 511) maps the branch onto the face A, but scales the
# evaluator's root error by 512 into radial displacement.

_SCALE = ((0, 0, 512, 0), (0, 512, 0, 0), (1, 0, 0, -511), (0, 0, 0, 1))


def _transformed_trace():
    domain = _sector((0, 0, 0), (0, 0, 1), (1, 0, 0), 512, 2, -1, 2)
    other = Cylinder((-2, 0, 0), (1, 0, 0), (0, 1, 0), 1, 4, -3.1, 6.2)
    return domain, QuadricIntersectionCurve(domain.support, other, -.0015, .003, 1, transform=_SCALE)


def test_transformed_trace_on_the_first_support_is_bounded_in_the_face_frame():
    domain, curve = _transformed_trace()
    quarter = np.asarray(curve.evaluate(.25), dtype=float)
    assert abs(math.hypot(quarter[0], quarter[1])-512) > 5e-9                     # the quarter station leaves A
    with pytest.raises(TrimMembershipRefusal):
        _clip_intervals(domain, curve, 1e-9, lambda: None)                        # was (4f5cceb): ((0., 1.),)


def test_transformed_trace_is_accepted_once_the_charged_bound_fits():
    domain, curve = _transformed_trace()
    assert _clip_intervals(domain, curve, 1e-6, lambda: None) == ((0., 1.),)     # main


# Finding 2: Q = 1 - y^2 - z^2 is the face B (y^2 + z^2 - 1) times mu = -1.

def _negated(factor):
    return QuadricSupport("general", matrix=(0, 0, 0, 0, -factor, 0, 0, 0, -factor), linear=(0, 0, 0),
                          constant=factor)


@pytest.mark.parametrize("factor,branch", [(1, -1), (1, 1), (2, -1), (.5, 1), (-1, 1), (-1, -1), (-2, 1)])
def test_equivalent_quadric_of_either_sign_keeps_mains_answer(factor, branch):
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), .5, 2, .5, 2)
    domain = _sector((-2, 0, 0), (1, 0, 0), (0, 1, 0), 1, 4, -3.1, 6.2)
    curve = QuadricIntersectionCurve(first, _negated(factor), -.4, .8, branch)
    assert _clip_intervals(domain, curve, 1e-9, lambda: None) == ((0., 1.),)     # main; was (4f5cceb) refused
