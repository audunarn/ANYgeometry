"""R4 default route, inventory ``_child_support``: rectangular-child decisions use exact station boxes.

The float rows of ``MaterialDomain.uv`` snap angles within 64 eps; a tolerance below the snap was decided by
the snap. The values of the child stay the float rows; the decisions come from the stored chart.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import batch_intersections
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_curves import EllipticArc
from anygeometry.surfaces import Cylinder


def _fixture(start, sweep, radius, height, slip=0.):
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), radius, height, start, sweep)

    def point(fraction, z, extra=0.):
        angle = start+fraction*sweep+extra
        return radius*math.cos(angle), radius*math.sin(angle), z

    def arc(z):
        u = (radius*math.cos(start), radius*math.sin(start), 0.)
        v = (-radius*math.sin(start), radius*math.cos(start), 0.)
        return EllipticArc((0., 0., z), u, v, 0., sweep)

    curves = [arc(0.), LinePath(point(1, 0.), point(1, height)), arc(height).subcurve(1., 0.),
              LinePath(point(0, height, slip), point(0, 0.))]
    uses = [SimpleNamespace(edge=index, forward=True) for index in range(4)]
    model = SimpleNamespace(
        edges={index: SimpleNamespace(curve=curve) for index, curve in enumerate(curves)},
        oriented_start_vertex=lambda use: use.edge, vertex_position=lambda vertex: curves[vertex].evaluate(0.),
        _detect_corners=lambda outer: (0, 1, 2, 3))
    return support, model, tuple(uses), curves


def _child(monkeypatch, tolerance, *geometry, slip=0.):
    support, model, uses, curves = _fixture(*geometry, slip)
    monkeypatch.setattr(batch_intersections, "freeze_edge", lambda _model, edge: curves[edge])
    face = SimpleNamespace(id=9, surface=support, parameterization=None)
    return support, batch_intersections._child_support(model, face, uses, (), tolerance)


@pytest.mark.parametrize("start", [0., .3, 5.9])
def test_ordinary_tolerance_still_rebases_the_child(monkeypatch, start):
    support, (outer, child, _, _) = _child(monkeypatch, 1e-9, start, 1., 2., 3.)
    assert child is not support and isinstance(child, Cylinder)


def test_a_tolerance_below_the_angle_snap_is_not_decided_by_the_snap(monkeypatch):
    """The side line's top end is 1e-17 rad off the chart start; the float chart snapped it onto the start
    (rectangular), the exact chart says the line is not along an axis within 1e-19."""
    support, (outer, child, _, _) = _child(monkeypatch, 1e-19, 0., 1., 1., 1., slip=1e-17)
    assert child is support


def test_an_undecided_station_comparison_is_a_typed_refusal(monkeypatch):
    from anygeometry import r4_angular_loop
    from anygeometry.exact_predicates import Box
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    real = r4_angular_loop.station_uv

    def widened(chart, curve, parameter):
        return tuple(Box(box.lo-1e-12, box.hi+1e-12) for box in real(chart, curve, parameter))

    monkeypatch.setattr(r4_angular_loop, "station_uv", widened)
    with pytest.raises(TrimMembershipRefusal):
        _child(monkeypatch, 1e-15, 0.3, 1., 2., 3.)


def _run(monkeypatch, support, curves, tolerance):
    uses = tuple(SimpleNamespace(edge=index, forward=True) for index in range(len(curves)))
    model = SimpleNamespace(
        edges={index: SimpleNamespace(curve=curve) for index, curve in enumerate(curves)},
        oriented_start_vertex=lambda use: use.edge, vertex_position=lambda vertex: curves[vertex].evaluate(0.),
        _detect_corners=lambda outer: tuple(range(len(outer))))
    monkeypatch.setattr(batch_intersections, "freeze_edge", lambda _model, edge: curves[edge])
    face = SimpleNamespace(id=9, surface=support, parameterization=None)
    outer, child, _, _ = batch_intersections._child_support(model, face, uses, (), tolerance)
    return [use.edge for use in outer], child


def _patch(support, a0, a1, z0, z1, split=None, rotate=0):
    """A rectangular child between angles ``a0 < a1`` and heights ``z0 < z1``; the right ruling can be split."""
    radius = support.radius

    def point(angle, z):
        return radius*math.cos(angle), radius*math.sin(angle), z

    def arc(z):
        u = (radius*math.cos(a0), radius*math.sin(a0), 0.)
        v = (-radius*math.sin(a0), radius*math.cos(a0), 0.)
        return EllipticArc((0., 0., z), u, v, 0., a1-a0)

    right = ([LinePath(point(a1, z0), point(a1, z1))] if split is None else
             [LinePath(point(a1, z0), point(a1, split)), LinePath(point(a1, split), point(a1, z1))])
    curves = [arc(z0), *right, arc(z1).subcurve(1., 0.), LinePath(point(a0, z1), point(a0, z0))]
    return curves[rotate:]+curves[:rotate]


def test_rows_tied_above_the_minimum_do_not_refuse(monkeypatch):
    """Codex review #4: a right ruling split inside the tolerance gives two bottom candidates whose angular boxes
    overlap; both are provably above the true lowest corner, so the lowest corner is still decided."""
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 10., 0., math.pi)
    curves = _patch(support, 0., math.pi, 1., 9., split=1.+1e-10, rotate=1)    # starts at the split ruling
    order, child = _run(monkeypatch, support, curves, 1e-9)
    assert child is not support and order[0] == 4          # the bottom arc is the lowest-corner start


def test_a_full_turn_child_ending_at_the_seam_keeps_the_float_value_chart(monkeypatch):
    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 1., -math.pi, math.tau)
    curves = _patch(support, math.pi-.5, math.pi, 0., 1.)
    order, child = _run(monkeypatch, support, curves, 1e-9)
    assert order == [0, 1, 2, 3] and child.start_angle == pytest.approx(math.pi-.5) and child.sweep_angle == pytest.approx(.5)


def test_two_lowest_corner_rows_that_cannot_be_told_apart_are_a_refusal(monkeypatch):
    """Owner decision 2026-12-09 (changed result vs main): a lowest ruling split inside the tolerance gives two
    bottom rows at the same azimuth whose boxes are not singletons; main picks the first, the exact route
    refuses because the start corner is not decided."""
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    support = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 2., 10., 0., math.pi)
    # the LEFT ruling (angle 0) is split: its two ends are bottom candidates with the same azimuth
    radius = support.radius
    def point(angle, z):
        return radius*math.cos(angle), radius*math.sin(angle), z
    u, v = (radius, 0., 0.), (0., radius, 0.)
    def arc(z):
        return EllipticArc((0., 0., z), u, v, 0., math.pi)
    curves = [arc(1.), LinePath(point(math.pi, 1.), point(math.pi, 9.)), arc(9.).subcurve(1., 0.),
              LinePath(point(0., 9.), point(0., 1.+1e-10)), LinePath(point(0., 1.+1e-10), point(0., 1.))]
    # start at the split ruling's lower part: rows (0, bottom+1e-10) and (0, bottom) tie in azimuth
    curves = curves[3:]+curves[:3]
    with pytest.raises(TrimMembershipRefusal):
        _run(monkeypatch, support, curves, 1e-9)
