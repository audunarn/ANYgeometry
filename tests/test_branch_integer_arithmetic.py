"""The exact arithmetic of section curves in integers gives the numbers of the formulas with rational numbers.

The formulas are written out here: restriction of a Bernstein polynomial to a rectangle, bisection for the zero of a
column, and the sign of a second polynomial there.
"""
from fractions import Fraction as Q
from itertools import product
from math import comb
import random

import pytest

from anygeometry import branch_predicates, support_curves


def value(coefficients, t):
    n = len(coefficients)-1
    return sum(comb(n, i)*t**i*(1-t)**(n-i)*c for i, c in enumerate(coefficients))


def restricted(coefficients, lo, hi):
    """Coefficients over [lo, hi]: the polar form at lo (n - i times) and hi (i times), by the recurrence."""
    n, result = len(coefficients)-1, []
    for i in range(n+1):
        row = list(coefficients)
        for t in [lo]*(n-i)+[hi]*i:
            row = [(1-t)*a+t*b for a, b in zip(row, row[1:])]
        result.append(row[0])
    return result


def rectangle(rows, u, v):
    rows = [restricted(row, *v) for row in rows]
    columns = [restricted([row[j] for row in rows], *u) for j in range(len(rows[0]))]
    flat = [x for column in columns for x in column]
    return min(flat), max(flat)


def number(source):
    return Q(source.randint(-9**9, 9**9), source.choice((1, 3, 2**30, 7*2**9))) if source.random() < .9 else Q(0)


def view(source, p, q, slicing):
    arc = branch_predicates._Arc.__new__(branch_predicates._Arc)
    arc.u_box, arc.v_box = ((low, low+abs(number(source))+Q(1, 7)) for low in (number(source), number(source)))
    arc.slicing, arc.x_box = slicing, (arc.v_box, arc.u_box)[slicing]
    arc.g1, arc.g2 = ([[number(source) for _ in range(q+1)] for _ in range(p+1)] for _ in range(2))
    return arc


def part(source, box):
    lo, hi = sorted(Q(source.randint(0, 99), 99) for _ in range(2))
    return tuple(box[0]+t*(box[1]-box[0]) for t in ((lo, hi) if source.random() < .8 else (lo, lo)))


@pytest.mark.parametrize('degrees', product(range(4), repeat=2))
def test_ranges_over_a_rectangle(degrees):
    source, (p, q) = random.Random(repr(degrees)), degrees
    for turn in range(12):
        arc = view(source, p, q, turn % 2)
        u, v = part(source, arc.u_box), part(source, arc.v_box)
        s, x = (u, v) if arc.slicing == 0 else (v, u)
        local = [tuple((t-box[0])/(box[1]-box[0]) for t in rows) for rows, box in ((u, arc.u_box), (v, arc.v_box))]
        for c in (arc.g1, arc.g2):
            assert arc.range_over(c, s, x) == rectangle(c, *local)
            du = [[p*(c[i+1][j]-c[i][j])/(arc.u_box[1]-arc.u_box[0]) for j in range(q+1)] for i in range(p)] or [[Q(0)]]
            dv = [[q*(row[j+1]-row[j])/(arc.v_box[1]-arc.v_box[0]) for j in range(q)] or [Q(0)] for row in c]
            assert arc.derivative_ranges(c, s, x) == (rectangle(du, *local), rectangle(dv, *local))


def bisection(column, halvings):
    lo, hi = Q(0), Q(1)
    for _ in range(halvings):
        middle = (lo+hi)/2
        at = value(column, middle)
        if at == 0:
            return middle, middle
        lo, hi = (middle, hi) if (at > 0) == (column[0] > 0) else (lo, middle)
    return lo, hi


@pytest.mark.parametrize('degree', range(1, 6))
def test_bisection_for_the_zero_of_a_column(degree):
    source = random.Random(degree)
    for turn in range(60):
        column = [source.randint(-2**60, 2**60) or 1 for _ in range(degree+1)]
        if turn % 4 == 0:                               # linear, zero at a binary fraction: a middle is hit exactly
            zero = Q(source.randint(1, 127), 128)
            column = [int((Q(i, degree)-zero)*128*degree) for i in range(degree+1)]
        if column[0]*column[-1] < 0:
            halvings = source.choice((0, 1, 5, 40))
            assert support_curves._bisected(list(column), halvings) == bisection(column, halvings)


@pytest.mark.parametrize('degrees', product(range(1, 4), repeat=2))
def test_bracket_and_sign_at_a_station(degrees):
    source = random.Random(repr(degrees)+'at')
    for turn in range(16):
        arc = view(source, *degrees, turn % 2)
        s_box, (x0, x1) = (arc.u_box, arc.v_box)[arc.slicing], arc.x_box
        s = part(source, s_box)[0]
        t, width = (s-s_box[0])/(s_box[1]-s_box[0]), (x1-x0)/source.choice((1, 3, 2**20))

        def column(c):
            return [value(list(row), t) for row in (zip(*c) if arc.slicing == 0 else c)]
        g1, g2 = column(arc.g1), column(arc.g2)
        if g1[0]*g1[-1] >= 0:
            continue
        halvings = 0
        while (x1-x0)/2**halvings > width:
            halvings += 1
        lo, hi = bisection(g1, halvings)
        assert arc.bracket(s, width) == (x0+lo*(x1-x0), x0+hi*(x1-x0))
        lo, hi = bisection(g1, 60)                      # far enough for these coefficients: g2 is not nearly zero there
        assert arc.sign_at(s) == (value(g2, lo) > 0)-(value(g2, lo) < 0)


def test_the_work_units_of_one_plate_are_those_of_main():
    """The public work limit counts the same steps as before the arithmetic in integers (numbers from main ce5e9dff).

    Evaluating a point counts one unit, and none for the bisection inside it; a bracket counts each halving."""
    from anygeometry import ConnectionIntent, GeometryModel, IntersectionBatchPolicy, apply_intersections, plan_intersections
    from anygeometry.curve_parameter_matching import bounded_section_work
    from anygeometry.nurbs import NurbsSurface
    from test_several_plates import add_face, add_plate, upright
    from anygeometry.support_curves import PlaneNurbsCurve
    model = GeometryModel()
    add_face(model, NurbsSurface(2, 2, (0.,)*3+(1.,)*3, (0.,)*3+(1.,)*3, tuple(
        tuple((x, y, z) for z, y in zip((0., 1.5, 3.), row)) for x, row in zip(
            (0., 2., 4.), ((0., .5, .25), (.25, 0., .5), (.5, .25, .125))))))
    add_plate(model, upright(1.625, (-1., 2.), (.3, 2.7), .1875))
    policy, used = IntersectionBatchPolicy(ConnectionIntent.CONNECT), []
    with bounded_section_work(max_work=10**9) as work:
        plan = plan_intersections(model, tuple(model.handle('face', i) for i in model.faces), policy=policy)
    used.append(work.work_used)
    apply_intersections(model, plan, policy=policy)
    curve = next(edge.curve for edge in model.edges.values() if type(edge.curve) is PlaneNurbsCurve)
    for ask in (lambda: curve.evaluate(.5), lambda: curve.evaluate(.4375), lambda: curve.derivative(.4375),
                lambda: curve.bounds(.125, .625), lambda: curve.chart_enclosure(.40625)):
        with bounded_section_work(max_work=10**9) as work:
            ask()
        used.append(work.work_used)
    assert used == [199204, 1, 1, 1, 25, 1]
