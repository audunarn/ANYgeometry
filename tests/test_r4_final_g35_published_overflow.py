"""R4 final fix G35 (final-fix round 20; finding rev/out_19.txt): the published-point proof
(``_clamped_radical_on_face(..., published=True)``, G30-G34 candidates) models the evaluator's rounding relative to
the magnitudes of the terms it sums, which holds only while no binary64 intermediate overflows. A trace whose
transform sums terms near ``DBL_MAX`` (``evaluate(.25)`` publishes ``inf`` although the endpoints are finite) was
accepted by the G34 plane candidate; any term-magnitude scale at or above ``2^1000`` now refuses."""
import math
import types

import numpy as np
import pytest

from anygeometry import Cylinder
from anygeometry import material_arrangement as _ma
from anygeometry.quadric_algebra import EllipticRuledSupport, QuadricSupport
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.r4_trim_membership import TrimMembershipRefusal

_FIRST = EllipticRuledSupport((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))      # the unit z-cylinder
_PLANE = QuadricSupport("plane", (0., 0., 0.), (1., 0., -1.))                  # z = x


def _curve(big):
    transform = ((big, big, -big, 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    return QuadricIntersectionCurve(_FIRST, _PLANE, 0., math.pi, 1, transform=transform)


def test_overflowing_transform_publishes_inf():
    with np.errstate(all="ignore"):
        assert not np.isfinite(_curve(1.4e308).evaluate(.25)).all()


def test_published_proof_refuses_an_overflowing_transform():
    face = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1, 1.5e308, -math.pi, 2*math.pi)
    with np.errstate(all="ignore"):
        assert not _ma._clamped_radical_on_face(_curve(1.4e308), face, 1e-8, published=True)   # f62ab39: True
        domain = types.SimpleNamespace(support=face, face_id=1, _default_partial_trim=(None, ()))
        with pytest.raises(TrimMembershipRefusal):
            _ma._require_trace_on_face(domain, _curve(1.4e308), 1e-8, lambda: None)


def test_the_same_shear_at_ordinary_scale_is_still_proved():
    """The x row of the transform only moves points along the face axis: at scale 2 the proof still holds."""
    face = Cylinder((-8, 0, 0), (1, 0, 0), (0, 1, 0), 1, 16, -math.pi, 2*math.pi)
    assert _ma._clamped_radical_on_face(_curve(2.), face, 1e-8, published=True)
