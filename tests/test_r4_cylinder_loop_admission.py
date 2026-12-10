"""R4 default route, inventory A2/A4 guard: ``_cylinder_loop_admitted`` reads exact station charts.

The legacy guard compared ``Cylinder.local_uv`` (``_angle_on_sweep``: 64-eps snap, rounded wrap) with the cut-free
window, so a loop one or two ulps beyond the window edge was admitted. The coordinates below are stored doubles
(hex literals, libm independent); the window edge is at u = high = 0x1.7ffffffffd1cep+0 for this support and scale.
"""
from __future__ import annotations

import math
from fractions import Fraction

import pytest

import anygeometry.r4_angular_loop as angular
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_predicates import Box
from anygeometry.material_arrangement import ArrangementPath, _cylinder_loop_admitted
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cylinder

_SUPPORT = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 3., -1.0, math.pi)
_SCALE = 10.


def _loop(start, end):
    return (ArrangementPath(LinePath(tuple(float.fromhex(v) for v in start), tuple(float.fromhex(v) for v in end))),)


_Z = "0x1.0000000000000p-1"
# End points at k = -2 (inside the window by ulps) and k = +1 (outside by ulps) from the window edge.
_INSIDE = _loop(("-0x1.feb7a9b2c8214p+0", "-0x1.21bd54fbced2bp-3", _Z),
                ("-0x1.aed548f09a9c6p+0", "-0x1.14a280fb41247p+0", _Z))
_OUTSIDE = _loop(("-0x1.feb7a9b2c8213p+0", "-0x1.21bd54fbced8bp-3", _Z),
                 ("-0x1.aed548f09a9bfp+0", "-0x1.14a280fb41251p+0", _Z))


def test_a_loop_inside_the_window_is_admitted():
    assert _cylinder_loop_admitted(_SUPPORT, _INSIDE, _SCALE, 3) is True


def test_a_loop_ulps_beyond_the_window_edge_is_not_admitted():
    """Fails on the legacy float chart (admitted True)."""
    assert _cylinder_loop_admitted(_SUPPORT, _OUTSIDE, _SCALE, 3) is False


def test_an_undecided_window_comparison_is_the_typed_refusal(monkeypatch):
    real = angular.station_uv

    def straddling(chart, curve, parameter):
        u, v = real(chart, curve, parameter)
        return Box(u.lo-Fraction(1, 2), u.hi+Fraction(1, 2)), v

    monkeypatch.setattr(angular, "station_uv", straddling)
    with pytest.raises(TrimMembershipRefusal, match="cylinder_loop_admission"):
        _cylinder_loop_admitted(_SUPPORT, _INSIDE, _SCALE, 3)


def test_the_refusal_is_not_swallowed_into_an_outside_scale(monkeypatch):
    """Codex review of the admission change: ``_measure_float_ray_scale`` turns ValueError-family admission errors
    into 'outside' (inf); the typed refusals derive from ValueError and must pass through."""
    import anygeometry.material_arrangement as arrangement
    from anygeometry.r4_angular_patch import AngularPatchRefusal

    domain = arrangement.MaterialDomain(3, _SUPPORT, (_INSIDE,))
    for error in (TrimMembershipRefusal(3, "cylinder_loop_admission", "undecided"),
                  AngularPatchRefusal("uncertified_stored_frame", (3,))):
        def refuse(*args, _error=error, **kwargs):
            raise _error
        monkeypatch.setattr(arrangement, "_cylinder_loop_admitted", refuse)
        with pytest.raises(type(error)):
            domain._measure_float_ray_scale(_INSIDE)
    monkeypatch.setattr(arrangement, "_cylinder_loop_admitted", lambda *args, **kwargs: (_ for _ in ()).throw(ValueError()))
    assert domain._measure_float_ray_scale(_INSIDE) == math.inf        # a plain conversion error stays 'outside'
