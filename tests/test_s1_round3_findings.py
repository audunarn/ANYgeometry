"""S1 (R4 design rev. 3, Codex round 3): regression tests for the round-3 findings, written before the fix.

1. FAR uses the certificate's actual projection (no extra |a|^4), tested with a stored axis |a| < 1.
2. The emitted contact is the stored end of face 104's incoming corner line (source edge 283), bit for bit.
3. All CORNER certificates are collected first; the classification does not depend on operand or point order.
4. A caller list already holding D != C within t of C refuses instead of suppressing the exact corner.
(5, the independent oracle, is ``test_s1_corner_oracle.py``; 6, the outer-return comparator, is the probe
``s1_outer_probe.py`` of the R4 notes folder.)
"""
from __future__ import annotations

from dataclasses import replace
from fractions import Fraction as Q
import json
import pathlib

import numpy as np
import pytest

from anygeometry import batch_intersections as bi
from anygeometry.analytic_supports import undecidable_contact
from anygeometry.batch_intersections import UNDECIDABLE_CONTACT, _corner_witness_plan, _pair_paths
from anygeometry._corner_contact_certificate import far_behind_half_cylinder
from anygeometry.errors import GeometryError
from anygeometry.surfaces import Cylinder

from test_fold_contact_corner_witness import _fixture

DATA = pathlib.Path(__file__).resolve().parent / "data" / "tripod_strip_corner_pair.json"


def _stored_corner_end():
    """Face 104 (canonically first: equal radii, smaller origin), its incoming corner line, source edge 283."""
    record = json.loads(DATA.read_text())
    face = next(item for item in record["faces"] if item["face_id"] == 104)
    item = next(path for loop in face["boundaries"] for path in loop if path["source_edge"] == 283)
    assert item["curve"]["type"] == "line"
    return tuple(float(x) for x in item["curve"]["end"])


def _hex(point):
    return tuple(float(x).hex() for x in point)


def _witnessed(first, second, tolerance, contacts=None, route=None):
    return _pair_paths(first, second, None, tolerance, lambda: None, point_contacts=contacts,
                       face_tolerances=(tolerance, tolerance), route=route, corner_witness=True)


# ------------------------------------------------------------------------------------------- finding 1


def _short_axis_cylinder():
    """A stored axis 2^-42 short of unit length (inside the certificate's 2^-40 frame check)."""
    cylinder = Cylinder(origin=(0., 0., 0.), axis=(0., 0., 1.), radial_direction=(1., 0., 0.), radius=6.,
                        height=10., start_angle=-np.pi/2, sweep_angle=np.pi)
    object.__setattr__(cylinder, "axis", np.array([0., 0., 1.-2.**-42]))
    return cylinder


@pytest.mark.parametrize("scale, far", [(1-Q(1, 2**43), False), (1+Q(1, 2**43), True)])
def test_far_uses_the_actual_projection_with_a_short_stored_axis(scale, far):
    """P_k at clearance c behind the half-cylinder plane of a CORNER at (6, 0, 0): FAR iff c > R. With
    c = R (1 - 2^-43), between R |a|^2 and R, the round-3 formula with |a|^4 would accept it."""
    cylinder = _short_axis_cylinder()
    radius = 0.005
    clearance = float(Q(radius)*scale)
    a2 = sum(Q(float(x))**2 for x in cylinder.axis)
    assert a2 < 1
    if not far:
        assert Q(radius)*a2 < Q(clearance) < Q(radius)     # the window the |a|^4 formula gets wrong
        n0, w = (Q(6), Q(0), Q(0)), (-Q(clearance), Q(0), Q(0))
        dot = sum(x*y for x, y in zip(w, n0))
        assert dot*dot > Q(radius)**2*sum(x*x for x in n0)*a2*a2   # the old formula: "FAR"
    corner, point = (6., 0., 0.), (-clearance, 0., 0.)
    assert far_behind_half_cylinder(cylinder, corner, point, radius) is far


def test_far_on_the_fixture_classifies_the_two_far_points():
    first, second, tolerance = _fixture()
    plan = _corner_witness_plan(first, second, tolerance)
    kinds = sorted(ball.kind for ball in plan.balls)
    assert kinds == ["CORNER", "CORNER", "FAR", "FAR"]


# ------------------------------------------------------------------------------------------- finding 2


@pytest.mark.parametrize("order", [0, 1])
def test_the_emitted_contact_is_the_stored_end_of_face_104_edge_283(order):
    first, second, tolerance = _fixture()
    a, b = (first, second) if order == 0 else (second, first)
    contacts = []
    assert _witnessed(a, b, tolerance, contacts) == ()
    assert [_hex(point) for point in contacts] == [_hex(_stored_corner_end())]
    # The oracle pins z = 3.4852813742385704 (not face 104's boundaries[0][1] end, z = 12.447...).
    assert contacts[0][2] == 3.4852813742385704


# ------------------------------------------------------------------------------------------- finding 3


def _signature(plan):
    return sorted((_hex(ball.point), float(ball.radius).hex(), ball.kind,
                   None if ball.corner is None else _hex(ball.corner)) for ball in plan.balls)


@pytest.mark.parametrize("permutation", [(0, 1, 2, 3), (3, 2, 1, 0), (1, 2, 0, 3), (2, 1, 3, 0)])
def test_the_classification_does_not_depend_on_operand_or_point_order(monkeypatch, permutation):
    """CORNER points are collected before any FAR test: a FAR point listed first still classifies."""
    first, second, tolerance = _fixture()
    reference = _signature(_corner_witness_plan(first, second, tolerance))
    assert reference == _signature(_corner_witness_plan(second, first, tolerance))
    real = undecidable_contact

    def permuted(*args, **kwargs):
        contact = real(*args, **kwargs)
        if contact is None:
            return None
        return replace(contact, points=tuple(contact.points[k] for k in permutation),
                       reaches=tuple(contact.reaches[k] for k in permutation))
    monkeypatch.setattr(bi, "undecidable_contact", permuted)
    for a, b in ((first, second), (second, first)):
        plan = _corner_witness_plan(a, b, tolerance)
        assert _signature(plan) == reference
        contacts = []
        assert _witnessed(a, b, tolerance, contacts) == ()
        assert [_hex(point) for point in contacts] == [_hex(_stored_corner_end())]


# ------------------------------------------------------------------------------------------- finding 4


@pytest.mark.parametrize("offset", [0.5, 0.99])
def test_a_caller_point_within_tolerance_of_the_corner_refuses(offset):
    """The list holds D != C with |D - C| <= t: main's dedupe would drop C; S1 refuses, list untouched."""
    first, second, tolerance = _fixture()
    corner = np.asarray(_stored_corner_end())
    held = tuple(float(x) for x in corner + offset*tolerance*np.array([1., 0., 0.]))
    assert held != tuple(corner)
    assert np.linalg.norm(np.asarray(held)-corner) <= tolerance
    contacts = [held]
    with pytest.raises(GeometryError) as error:
        _witnessed(first, second, tolerance, contacts)
    assert str(error.value) == UNDECIDABLE_CONTACT
    assert contacts == [held]


def test_a_caller_list_already_holding_the_exact_corner_is_not_duplicated():
    first, second, tolerance = _fixture()
    corner = _stored_corner_end()
    contacts = [corner]
    assert _witnessed(first, second, tolerance, contacts) == ()
    assert contacts == [corner]
