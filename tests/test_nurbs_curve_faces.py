"""The check of NURBS faces trimmed by surface intersection curves and straight chart edges (N4b)."""
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction as Q
import json
import math
import random
import sys

import numpy as np
import pytest

from _curve_face_cases import (LEFT, RIGHT, SHEET, SHEET2, Builder, Trims, curve, height, judge, opposite_parabola, parabola,
                               polygon, scalar_circle, scalar_parabola, segment, straight, too_close, turned, wall)
from anygeometry import GeometryError, GeometryModel, Plane, from_dict, to_dict
from anygeometry import nurbs_curve_faces as faces
from anygeometry.entities import OrientedEdge
from anygeometry.intersection_chart import IntersectionChartContactUndecided
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.nurbs_intersection_curve import intersection_curve_operation
from anygeometry.nurbs_intersection_faces import is_curve_trimmed_face, validate_intersection_face
from anygeometry.serialization import _checksum
from anygeometry.support_curves import PlaneNurbsCurve
from test_nurbs_pair_publication import bow_bulkhead, bow_full_deck, bow_half_deck, dome, knots, ruled

TAU = Q(1e-9)/2                 # length tolerance / (sqrt(2) sigma_max), with sigma_max = sqrt(2) at most on the unit sheet
ROUTES = {'general': (SHEET, parabola), 'scalar': (SHEET2, scalar_parabola)}


def test_the_refusal_is_found_where_the_changelog_names_it():
    from anygeometry import nurbs_intersection_faces
    assert faces.CurveTrimmedFaceUnavailable is nurbs_intersection_faces.CurveTrimmedFaceUnavailable


def check(model):
    """The messages of the check, as the model asks for them."""
    face = model.faces[1]
    assert is_curve_trimmed_face(model, face)
    return validate_intersection_face(model, 1)


def every_way(*loops):
    """The same loops as given, run through the other way, and starting elsewhere."""
    yield loops
    yield tuple(turned(loop) for loop in loops)
    yield tuple(loop[1:]+loop[:1] for loop in loops)


def refused(model, *words):
    problems = check(model)
    assert len(problems) == 1 and problems[0].startswith('face 1: '), problems
    assert all(word in problems[0] for word in words), problems[0]
    return problems[0]


def under(shape, surface, *corners):
    """The parabola from right to left, then straight through the corners back to its right end."""
    return [(shape, LEFT, RIGHT, False), *straight(surface, LEFT, *corners, RIGHT)]


# ------------------------------------------------------------------ valid faces and simple wrong ones


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('corners', [((0, 0), (1, 0)), ((0, 1), (1, 1)), ((0, 0), (.5, .2), (1, 0)), ((.5, .1),),
                                     ((0, 1), (.5, .3), (1, 1))])
def test_a_side_of_the_curve_is_accepted(route, corners):
    surface, make = ROUTES[route]
    for loops in every_way(under(make(), surface, *corners)):
        assert check(Trims(surface, *loops)) == []


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('corners, words', [
    (((0, 0), (1, 0), (.5, .9)), 'they cross'),                 # over the curve and back
    (((0, 0), (.5, .25), (1, 0)), 'vertex'),                    # a corner on the curve
    (((0, .25), (1, .25)), 'contact at tolerance scale'),       # an edge that touches it in the middle
    (((0, 1), (1, 0)), 'they cross'),
    (((.9, 0), (0, 0)), 'they cross'),                          # the straight edges cross each other as well
])
def test_a_wrong_trim_is_refused(route, corners, words):
    surface, make = ROUTES[route]
    for loops in every_way(under(make(), surface, *corners)):
        problem = refused(Trims(surface, *loops))
        assert words in problem or 'they meet' in problem


@pytest.mark.parametrize('route', ROUTES)
def test_holes(route):
    surface, make = ROUTES[route]
    outer = under(make(), surface, (0, 0), (1, 0))              # counter-clockwise when read from right to left above: +
    square = (.4, .05), (.4, .15), (.6, .15), (.6, .05)
    hole = polygon(surface, *square)
    good, bad = (hole, turned(hole))
    for loops in every_way(outer, good):
        assert check(Trims(surface, *loops)) == []
    refused(Trims(surface, outer, bad), 'hole 1 turns the same way as the outer loop')
    refused(Trims(surface, outer, polygon(surface, (.4, .5), (.4, .6), (.6, .6), (.6, .5))), 'hole 1 is not inside the outer loop')
    refused(Trims(surface, outer, polygon(surface, (.4, .1), (.4, .4), (.6, .4), (.6, .1))), 'not certified apart (they cross)')
    other = polygon(surface, (.1, .05), (.1, .15), (.2, .15), (.2, .05))
    assert check(Trims(surface, outer, good, other)) == []
    inner = polygon(surface, (.45, .08), (.45, .12), (.55, .12), (.55, .08))
    refused(Trims(surface, outer, good, inner), 'holes', 'overlap')
    refused(Trims(surface, outer, inner, good), 'holes', 'overlap')
    around = polygon(surface, (.05, .01), (.05, .2), (.95, .2), (.95, .01))
    refused(Trims(surface, outer, around, inner), 'holes', 'overlap')


@pytest.mark.parametrize('route', ROUTES)
def test_a_hole_with_a_corner_just_outside(route):
    """One corner lies 0.005 below the lower side v = 0.1."""
    surface, make = ROUTES[route]
    outer = under(make(), surface, (0, .1), (1, .1))
    assert check(Trims(surface, outer, polygon(surface, (.4, .2), (.6, .2), (.5, .105)))) == []
    refused(Trims(surface, outer, polygon(surface, (.4, .2), (.6, .2), (.5, .095))), 'they meet')


def circle_loop(parts=3):
    """The circle, which runs clockwise; ``turns_left`` states that where the direction decides."""
    shapes = [scalar_circle().subcurve(Q(i, parts), Q(i+1, parts)) for i in range(parts)]
    ends = [tuple(map(Q, shape.chart([0.])[0])) for shape in shapes]
    return [(shape, ends[i], ends[(i+1) % parts], True) for i, shape in enumerate(shapes)]


def turns_left(loop):
    (a, b, c) = (row[1] for row in loop[:3])
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]) > 0


@pytest.mark.parametrize('square', [((.1, .1), (.9, .1), (.9, .9), (.1, .9)), ((0, 0), (1, 0), (1, 1), (.5, .9), (0, 1))])
def test_a_closed_curve_as_hole_in_another_outer_loop(square):
    outer, hole = polygon(SHEET2, *square), circle_loop()
    assert not turns_left(hole)
    assert check(Trims(SHEET2, outer, hole)) == []
    assert check(Trims(SHEET2, turned(outer), turned(hole))) == []
    refused(Trims(SHEET2, outer, turned(hole)), 'hole 1 turns the same way as the outer loop')
    # the circle as outer loop with a square hole
    inner = polygon(SHEET2, (.4, .4), (.6, .4), (.6, .6), (.4, .6))
    assert check(Trims(SHEET2, turned(hole), turned(inner))) == []
    refused(Trims(SHEET2, turned(hole), inner), 'hole 1 turns the same way as the outer loop')
    refused(Trims(SHEET2, turned(hole), turned(polygon(SHEET2, (.05, .05), (.1, .05), (.1, .1), (.05, .1)))), 'not inside')


@pytest.mark.parametrize('square', [((0, 0), (1, 0), (1, 1), (0, 1)), ((.1, .1), (.9, .1), (.9, .9), (.1, .9))])
def test_a_long_closed_general_curve_as_hole(square):
    """The dome cut by a bilinear patch: 41 segments. Main refused it, also as a hole of the full square."""
    sheet, _ = dome()
    whole = curve(*dome()).for_support(sheet)
    parts = [whole.subcurve(Q(i, 3), Q(i+1, 3)) for i in range(3)]
    corners = [tuple(map(Q, part.chart(0.))) for part in parts]
    hole = [(part, corners[i], corners[(i+1) % 3], True) for i, part in enumerate(parts)]
    x, y = np.asarray(whole.chart(np.linspace(0., 1., 200))).T
    assert abs(float(np.sum(x*np.roll(y, -1)-np.roll(x, -1)*y))/2-.368) < 1e-3          # it runs counter-clockwise
    wrong, right = hole, turned(hole)
    assert check(Trims(sheet, polygon(sheet, *square), right)) == []
    refused(Trims(sheet, polygon(sheet, *square), wrong), 'hole 1 turns the same way as the outer loop')


def test_real_curves_of_the_bow():
    """The half bow, the deck inside it, the bow aft of a bulkhead, and curves that end on a knot line of the deck."""
    def side(pair, support, corners):
        shape = curve(*pair()).for_support(pair()[support])
        a, b = (tuple(map(Q, p)) for p in shape.chart([0., 1.]))
        if a > b if corners is not None and pair is not bow_bulkhead else a[1] > b[1]:
            a, b, forward = b, a, True
        else:
            forward = False
        return pair()[support], [(shape, a, b, forward) if not forward else (shape, b, a, True)], a, b
    for pair, support, corners in ((bow_half_deck, 0, ((0, 0), (1, 0))), (bow_half_deck, 0, ((0, 1), (1, 1))),
                                   (bow_half_deck, 1, ((0, 0),)), (bow_full_deck, 0, ((0, 0), (1, 0))),
                                   (bow_full_deck, 1, ((0, .5),)), (bow_bulkhead, 0, ((1, 0), (1, 1)))):
        surface, loop, a, b = side(pair, support, corners)
        loop += straight(surface, a, *corners, b)
        # the curve runs from b back to a
        assert [use[1:3] for use in loop][0] in ((a, b), (b, a))
        assert check(Trims(surface, loop)) == []
        assert check(Trims(surface, turned(loop))) == []


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('distance, answer', [(TAU/2, False), (3*TAU, True)])
def test_an_edge_that_passes_the_curve_between_its_ends(route, distance, answer):
    """The parabola is lowest at (1/2, 1/4); the edge runs there below it, and both its ends are far away."""
    surface, make = ROUTES[route]
    low = Q(1, 4)-distance
    model = Trims(surface, under(make(), surface, (0, 0), (.25, low), (.75, low), (1, 0)))
    assert check(model) == [] if answer else refused(model, 'contact at tolerance scale')


@pytest.mark.parametrize('route', ROUTES)
def test_the_direction_is_not_that_of_the_chords(route):
    """Between the parabola and two edges that lie above it but below its chord: the area is -5/96, that of the polygon with
    the chord +1/32."""
    surface, make = ROUTES[route]
    loop = [(make(), LEFT, RIGHT, False), *straight(surface, LEFT, (Q(1, 2), Q(5, 16)), RIGHT)]
    hole = polygon(surface, (.49, .27), (.51, .27), (.51, .28), (.49, .28))
    assert check(Trims(surface, loop, hole)) == []
    refused(Trims(surface, loop, turned(hole)), 'hole 1 turns the same way as the outer loop')
    model = Trims(surface, loop)
    with intersection_curve_operation():
        uses, = faces._prepare_loops(model, model.faces[1], (model.faces[1].loop,), faces._Work(), faces._Tolerance(TAU))
        pieces = {0: list(uses[0].item.pieces)}
        for _ in range(4):
            low, high = faces._path_area(uses, pieces)
            assert low <= Q(-5, 96) <= high
            pieces[0] = [half for piece in pieces[0] for half in uses[0].item.halves(piece)]
        assert high-low < .02


# ------------------------------------------------------------------ random faces against exact answers


def random_faces(count, seed):
    """Corners at 0.35 down to 1e-12 from the parabola on either side, sometimes in a wrong order or on the wrong side."""
    pick = random.Random(seed).random
    sizes = (.35, .35, .2, .1, .05, 1e-2, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12)
    while count:
        side = -1 if pick() < .5 else 1
        stations = sorted((.02+.96*pick() for _ in range(1+int(4*pick()))), reverse=pick() < .1)
        corners = [LEFT]
        for u in stations:
            v = float(height(Q(u)))+(side if pick() > .06 else -side)*sizes[int(len(sizes)*pick())]*(.3+.7*pick())
            corners.append((Q(u), Q(min(1., max(0., v)))))
        corners.append(RIGHT)
        holes = []
        if side < 0:
            corners[1:1], corners[-1:-1] = [(Q(0), Q(0))], [(Q(1), Q(0))]
        for _ in range(int(2.5*pick())):
            u, v, w = .1+.7*pick(), .05+.5*pick(), .01+.1*pick()
            hole = [(Q(u), Q(v)), (Q(u), Q(v+w/3)), (Q(u+w), Q(v+w/3)), (Q(u+w), Q(v))]
            holes.append(hole if pick() < .7 else hole[::-1])
        if len(corners) == 2 or len({*corners, *(p for hole in holes for p in hole)}) < len(corners)+4*len(holes):
            continue
        count -= 1
        yield corners, holes


@pytest.mark.parametrize('route, seed', [('general', 1), ('scalar', 2)])
def test_random_faces(route, seed):
    """No wrong or forbidden face is accepted, and every valid one that is not extremely thin is."""
    surface, make = ROUTES[route]
    accepted = wrong = close = clear = 0
    with intersection_curve_operation():
        for corners, holes in random_faces(100, seed):
            valid, clearance = judge(corners, holes)
            loop = [*straight(surface, *corners), (make(), LEFT, RIGHT, False)]
            problems = check(Trims(surface, loop, *(polygon(surface, *hole) for hole in holes)))
            accepted += not problems
            if not valid:
                wrong += 1
                assert problems, (corners, holes)
            elif too_close(corners, holes, TAU):
                close += 1
                assert problems, (corners, holes)
            elif clearance > 1e-4:
                clear += 1
                assert not problems, (corners, holes, problems)
    assert wrong >= 30 and close >= 3 and clear >= 8 and accepted >= clear      # the faces are of every kind


# ------------------------------------------------------------------ joints


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('slope, answer', [(1e-3, True), (1e-5, True), (0., False), (-1e-3, False)])
def test_an_edge_that_leaves_the_curve_at_a_small_angle(route, slope, answer):
    """At its left end the parabola has the slope -1/2 and then bends upwards; the edge starts just below it."""
    surface, make = ROUTES[route]
    corner = (Q(1, 8), Q(3, 8)-Q(1, 16)-Q(slope)/8)
    model = Trims(surface, under(make(), surface, corner, (.5, .05)))
    if answer:
        assert check(model) == []
    elif slope < 0:
        refused(model, 'they cross')
    else:
        refused(model, 'the direction at a joint is not separated')


@pytest.mark.parametrize('route', ROUTES)
def test_smooth_continuation_and_fold_back(route):
    surface, make = ROUTES[route]
    left, right = make().subcurve(0, Q(1, 2)), make().subcurve(Q(1, 2), 1)
    middle = tuple(map(Q, left.chart([1.])[0]))
    whole = [(left, LEFT, middle, True), (right, middle, RIGHT, True)]
    assert check(Trims(surface, whole+straight(surface, RIGHT, (1, 0), (0, 0), LEFT))) == []
    # the tangent at the middle goes on as an edge, or back along the curve
    slope = middle[0]-Q(1, 2)
    on, back = ((u, Q(float(middle[1]+slope*(u-middle[0])))) for u in (Q(3, 4), Q(1, 4)))
    assert check(Trims(surface, [whole[0], *straight(surface, middle, on, (.75, 0), (0, 0), LEFT)])) == []
    refused(Trims(surface, [whole[0], *straight(surface, middle, back, (.25, 0), (0, 0), LEFT)]), 'direction at a joint')
    refused(Trims(surface, [whole[0], *straight(surface, middle, (.25, .3125), (0, 0), LEFT)]), 'not certified apart')


def test_two_curves_of_one_face_meet_at_a_joint():
    """The parabola and a straight cut that ends on it, both stored as intersection curves."""
    cut = curve(SHEET, ruled((.25, -1., -.5), (.25, -1., .5), (.25, 2., -.5), (.25, 2., .5)))      # u = 1/4
    joint = (Q(1, 4), height(Q(1, 4)))
    low, high = sorted((cut.chart([t])[0][1], t) for t in (0., 1.))
    t = joint[1] if low[1] == 0. else 1-joint[1]
    lower = cut.subcurve(low[1], t)
    p = parabola()
    below, above = 0., 1.
    with intersection_curve_operation():
        for _ in range(50):                                     # the station of u = 1/4
            at = (below+above)/2
            below, above = (at, above) if p.chart([at])[0][0] < .25 else (below, at)
    rest = p.subcurve(at, 1)
    model = Trims(SHEET, [(lower, (Q(1, 4), Q(0)), joint, True), (rest, joint, RIGHT, True),
                          *straight(SHEET, RIGHT, (1, 0), (.25, 0))])
    assert check(model) == []
    beyond = p.subcurve(at-1e-3, 1)                             # the parabola starts on the other side of the cut
    start = tuple(map(Q, beyond.chart([0.])[0]))
    model = Trims(SHEET, [(cut.subcurve(low[1], high[1]), (Q(1, 4), Q(0)), (Q(1, 4), Q(1)), True),
                          *straight(SHEET, (.25, 1), (.1, 1), start), (beyond, start, RIGHT, True),
                          *straight(SHEET, RIGHT, (1, 0), (.25, 0))])
    refused(model, 'not certified apart')


def prepared(shape, surface):
    return faces._Curve(shape, surface, faces._Work())


def test_two_curves_that_share_both_ends():
    """Asked directly: a loop of a face has at least three edges, so there it cannot happen."""
    tolerance = faces._Tolerance(TAU)
    with intersection_curve_operation():
        for flip_a in (False, True):
            for flip_b in (False, True):
                a, b = parabola(), opposite_parabola()
                a, b = (c.subcurve(1, 0) if flip else c for c, flip in ((a, flip_a), (b, flip_b)))
                joints = [(flip_a, flip_b), (not flip_a, not flip_b)]
                faces._two_curves(prepared(a, SHEET), prepared(b, SHEET), joints, tolerance)
                with pytest.raises(GeometryError, match='contact|limit'):   # the second joint is not declared
                    faces._two_curves(prepared(a, SHEET), prepared(b, SHEET), joints[:1], tolerance)
        with pytest.raises(GeometryError, match='direction at a joint'):
            faces._two_curves(prepared(parabola(), SHEET), prepared(parabola(), SHEET), [(0, 0), (1, 1)], tolerance)


def test_a_curve_that_turns_back_through_the_end_piece_at_the_joint():
    """The second curve leaves the joint downwards, then turns and crosses the first piece of the parabola at u near 1/10."""
    hook = curve(SHEET, wall(((0., .375), (.1, -.3), (.1, .8))))
    with intersection_curve_operation():
        a, b = prepared(parabola(), SHEET), prepared(hook, SHEET)
        joint = [tuple(0 if shape.ends[0][0][0] < Q(1, 20) else 1 for shape in (a, b))]
        for first, second, pair in ((a, b, joint), (b, a, [joint[0][::-1]])):
            with pytest.raises(GeometryError, match='contact|limit'):
                faces._two_curves(first, second, pair, faces._Tolerance(TAU))


def test_the_same_part_of_a_curve_twice_is_refused():
    p = parabola()
    a, b = p.subcurve(0, Q(3, 5)), p.subcurve(Q(2, 5), 1)
    ends = [tuple(map(Q, c.chart([t])[0])) for c in (a, b) for t in (0., 1.)]
    model = Trims(SHEET, [(a, LEFT, ends[1], True), *straight(SHEET, ends[1], (.5, .9), ends[2]), (b, ends[2], RIGHT, True),
                          *straight(SHEET, RIGHT, (1, 0), (0, 0), LEFT)])
    refused(model, 'not certified clear of edge')


def test_a_curve_that_crosses_itself_in_the_chart_is_refused():
    """A sheet whose section with the plane is a loop: the curve is simple on that sheet, but not in the plane."""
    sheet = NurbsSurface(3, 1, knots(3), knots(1), tuple(
        ((x, y, -1.), (x, y, 1.)) for x, y in ((.2, .3), (1.3, .9), (-.3, .9), (.8, .3))))
    shape = curve(SHEET, sheet)
    a, b = (tuple(map(Q, p)) for p in shape.chart([0., 1.]))
    left, right = min(a, b), max(a, b)
    loop = [(shape, a, b, a == left), *straight(SHEET, right, (.9, .05), (.1, .05), left)]
    refused(Trims(SHEET, loop), 'is not certified simple')


# ------------------------------------------------------------------ faces that reviewers of the design found


@pytest.mark.parametrize('route', ROUTES)
@pytest.mark.parametrize('swap', [False, True])
def test_a_straight_edge_through_a_short_piece_of_a_curve(route, swap):
    """The edge from one end of the piece passes through its middle. The derivative of a reversed piece has the other sign."""
    surface, make = ROUTES[route]
    piece = make().subcurve(*((Q(2, 5), Q(3, 8)) if swap else (Q(3, 8), Q(2, 5))))
    a, m, b = (tuple(map(Q, p)) for p in piece.chart([0., .5, 1.]))
    beyond = tuple(Q(float(x+3*(y-x))) for x, y in zip(a, m))
    beyond2 = tuple(Q(float(x+3*(y-x))) for x, y in zip(b, m))
    outside = tuple((x+y)/2 for x, y in zip(a, b))
    below = (Q(float(m[0])), Q(float(m[1]-(outside[1]-m[1])*8)))
    for corner in (beyond, beyond2):
        for loops in every_way([(piece, a, b, True), *straight(surface, b, corner, a)]):
            refused(Trims(surface, *loops), 'not certified apart')
    assert check(Trims(surface, [(piece, a, b, True), *straight(surface, b, below, a)])) == []


@pytest.mark.parametrize('gap, answer', [(TAU/2, False), (TAU*3, False), (TAU*8, True)])
def test_holes_that_nearly_touch(gap, answer):
    outer = under(parabola(), SHEET, (0, 0), (1, 0))

    def square(u):
        return polygon(SHEET, *((Q(float(x)), Q(y)) for x, y in ((u, .05), (u, .15), (u+Q(1, 8), .15), (u+Q(1, 8), .05))))
    model = Trims(SHEET, outer, square(Q(1, 4)), square(Q(3, 8)+gap))
    if answer:
        assert check(model) == []
    else:
        refused(model, 'not certified clear of edge')


def test_a_third_edge_through_the_gap_at_a_joint():
    """Two curves end a little beside their vertex, and the third edge passes between the vertex and their ends."""
    h = Q(1, 2**34)
    p, m, r = (Q(.499755859375), Q(1, 2)), (Q(1, 2), Q(1, 2)), (Q(.50006103515625), Q(1, 2))
    loop = []
    for a, b, start, end in ((p, (Q(1, 2), Q(1, 2)+2*h), p, m), ((Q(1, 2), Q(1, 2)-h), r, m, r)):
        x, y = tuple(map(float, a)), tuple(map(float, b))
        shape = curve(SHEET, ruled((*x, -.5), (*x, .5), (*y, -.5), (*y, .5)))
        forward = abs(shape.for_support(SHEET).chart([0.])[0][0]-x[0]) < 1e-9
        loop.append((shape, start, end, True) if forward else (shape, end, start, False))
    refused(Trims(SHEET, loop+straight(SHEET, r, p)), 'not certified clear of edge')


@pytest.mark.parametrize('share, words', [(0, None), (Q(1, 4), None), (Q(999, 1000), 'direction at a joint'),
                                          (Q(1001, 1000), 'not continuous in the chart')])
@pytest.mark.parametrize('up', [-1, 1])
def test_a_gap_between_a_curve_and_the_next_edge(share, words, up):
    """The straight edge starts a part of tau beside the end of the curve."""
    start = (Q(0), Q(float(Q(3, 8)+up*share*TAU)))
    loop = [(parabola(), start, RIGHT, False), *straight(SHEET, start, (0, 0), (1, 0), RIGHT)]
    model = Trims(SHEET, loop)
    if words is None:
        assert check(model) == []
    else:
        refused(model, words)


@pytest.mark.parametrize('straight_second', [True, False])
def test_a_small_gap_at_a_sharp_joint(straight_second):
    """The second edge starts g below the first and rises by 1/8 per unit: they cross 8 g from the joint. With g = 0.23 tau this
    is 1.86 tau, although the gap itself is small."""
    def use(shape, p, q):
        rising = shape.for_support(SHEET).chart(0.)[0] < .5
        return (shape, p, q, True) if rising else (shape, q, p, False)
    for g, accepted in ((Q(1, 2**33), False), (Q(0), True)):
        a, b, c = (Q(1, 4), Q(1, 2)), (Q(3, 4), Q(1, 2)), (Q(3, 4), Q(9, 16)-g)
        first = use(curve(SHEET, wall(((.25, .5), (.5, .5), (.75, .5)))), a, b)
        low, high = float(Q(1, 2)-g), float(c[1])
        second = ((segment(SHEET, (.25, low), (.75, high)), a, c, True) if straight_second else
                  use(curve(SHEET, wall(((.25, low), (.5, (low+high)/2), (.75, high)))), a, c))
        loop = [*turned([second]), first, *straight(SHEET, b, c)]
        for way in (way[i:]+way[:i] for way in (loop, turned(loop)) for i in range(3)):
            model = Trims(SHEET, way)
            assert check(model) == [] if accepted else refused(model, 'direction at a joint')


def test_two_segments_must_join_exactly():
    near = (Q(0), Q(math.nextafter(.1, 1.)))
    loop = under(parabola(), SHEET, (0, .1), (1, 0))
    shape = segment(SHEET, near, (1, 0))
    loop[2] = (shape, loop[2][1], loop[2][2], True)
    refused(Trims(SHEET, loop), 'loop 0 is not continuous in the chart at edge 3')


# ------------------------------------------------------------------ vertices


def test_a_vertex_beside_the_end_of_its_edges():
    """Compared exactly: one float64 step above the limit is too much for a segment."""
    limit = Trims(SHEET, under(parabola(), SHEET, (0, 0), (1, 0))).tolerance.effective_curve_fit_residual(1.)
    for vertex, reach, answer in ((2, limit, True), (2, math.nextafter(limit, 1.), False),              # a corner
                                  (1, limit*(1-1e-6), True), (1, limit*(1+1e-6), False)):               # an end of the curve
        model = Trims(SHEET, under(parabola(), SHEET, (0, 0), (1, 0)))
        numbers = {tuple(p.position): v for v, p in model.vertices.items()}
        number = numbers[(0., 0., 0.) if vertex == 2 else (0., .375, 0.)]
        x, y, _ = model.vertices[number].position
        model.vertices[number].position = (x, y, reach)
        if answer:
            assert check(model) == []
        else:
            refused(model, 'the end of edge', f'does not match vertex {number}')


def far_sheet():
    """The flat unit sheet with knots at 2^18 and one span of 2^-12: float64 cannot place its parameters."""
    s, e = 2.**18, 2.**-12
    return NurbsSurface(1, 1, (s, s, s+.5, s+.5+e, s+1, s+1), knots(1), tuple(
        ((x, 0., 0.), (x, 1., 0.)) for x in (0., .25, .75, 1.)))


def test_a_moved_vertex_that_rounded_evaluation_does_not_see():
    """Two edges end at u, where the sheet has x = 0.5 + 6e-8. Rounded evaluation says 0.5 there, so the model takes a vertex
    at 0.5, although it is six times the limit away. The face is refused when added, when validated and when loaded."""
    sheet = far_sheet()
    round_u = .5+2.**-13
    u = round_u+2.**-35
    assert float(sheet.exact_point(Q(round_u), 1)[0]) == .5 and float(sheet.exact_point(Q(u), 1)[0]) == .5+2.**-24
    cut = curve(sheet, ruled((-1., .25, -.5), (-1., .25, .5), (2., .25, -.5), (2., .25, .5)))
    a, b = sorted(tuple(map(float, p)) for p in cut.for_support(sheet).chart([0., 1.]))

    def edges(made, at):
        with made.model.transaction():
            loop = [made.curve(cut, a, b), *made.chain(b, (1., 1.), (at, 1.), (0., 1.), a)]
            made.model.move_point(made.vertex((at, 1.)), .5, 1., 0.)
        return loop
    good = Builder(sheet)
    good.face(edges(good, round_u))
    assert good.model.validate_topology() == ()
    text = json.dumps(to_dict(good.model))
    assert to_dict(from_dict(json.loads(text))) == json.loads(text)

    bad = Builder(sheet)
    loop = edges(bad, u)
    assert bad.model.validate_topology() == ()
    with pytest.raises(GeometryError, match='the end of edge 3 does not match vertex'):
        bad.face(loop)
    with pytest.raises(GeometryError, match='the end of edge 3 does not match vertex'):
        with bad.model.transaction():
            made = bad.model.add_face_from_loop(tuple(OrientedEdge(*use) for use in loop), surface=sheet)
            problems = bad.model.validate_topology()
            assert problems == (f'face {made}: the end of edge 3 does not match vertex {bad.vertex((u, 1.))}',)
    assert text.count(repr(round_u)) == 2
    with pytest.raises(GeometryError, match='the end of edge 3 does not match vertex'):
        from_dict(json.loads(text.replace(repr(round_u), repr(u))))


# ------------------------------------------------------------------ structure


def test_what_else_may_not_trim_such_a_face():
    p = parabola()
    bent = CurveOnSurface(SHEET, NurbsCurve(2, knots(2), ((0., 0.), (.5, .1), (1., 0.))))
    loop = under(p, SHEET, (0, 0), (1, 0))
    loop[2] = (bent, *loop[2][1:])
    refused(Trims(SHEET, loop), 'edge 3', 'only straight chart edges')
    other = ruled((0., 0., 0.), (0., 1., 0.), (1., 0., 0.), (1., 1., 1.))
    loop = under(p, SHEET, (0, 0), (1, 0))
    loop[2] = (segment(other, (0, 0), (1, 0)), *loop[2][1:])
    refused(Trims(SHEET, loop), 'edge 3', 'on its own surface')
    section = PlaneNurbsCurve.from_plane(Plane((0., .125, 0.), (1., 0., 0.), (0., 0., 1.)), SHEET, 0)
    loop = under(p, SHEET, (0, .125), (1, .125))
    loop[2] = (section, *loop[2][1:]) if section.chart(0.)[0] < .5 else (section, loop[2][2], loop[2][1], False)
    refused(Trims(SHEET, loop), 'edge 3', 'only straight chart edges')
    refused(Trims(SHEET2, under(p, SHEET2, (0, 0), (1, 0))), 'edge has no uniquely identified pcurve on this support')
    refused(Trims(SHEET, [(p, LEFT, RIGHT, True), (opposite_parabola(), LEFT, RIGHT, False)]), 'loop 0 needs at least three edges')
    model = Trims(SHEET, under(p, SHEET, (0, 0), (1, 0)))
    model.faces[1].parameterization = SHEET
    refused(model, 'takes no separate parameterization')
    eight = under(p, SHEET, (0, 0), (.5, .1), (1, 0), (.9, .05), (.5, .1), (.1, .05))
    refused(Trims(SHEET, eight), 'pass a vertex more than once')
    loop = under(p, SHEET, (0, 0), (1, 0))
    refused(Trims(SHEET, loop[:2]+loop[3:]+[loop[2]]), 'loop 0 is not closed')


def test_a_curve_stored_with_the_other_surface():
    """Its chart is then that of the wall; the face still means its own."""
    p = parabola()
    beside = p.for_support(wall(((0., .375), (.5, .125), (1., .375))))
    assert beside.chart_support == 1
    model = Trims(SHEET, under(beside, SHEET, (0, 0), (1, 0)))
    assert check(model) == []
    assert faces.curve_trimmed_face_contains(model, 1, (.5, .2)) is True
    assert faces.curve_trimmed_face_contains(model, 1, (.5, .3)) is False


def test_which_faces_the_new_check_takes():
    square = (0, 0), (1, 0), (1, 1), (0, 1)
    split = (0, 0), (.5, 0), (1, 0), (1, 1), (0, 1)
    hole = circle_loop()

    def new(*loops, surface=SHEET2):
        model = Trims(surface, *loops)
        return is_curve_trimmed_face(model, model.faces[1])
    # the two forms with their own check, also with split sides and in either direction
    for outer in (square, split, split[::-1], split[2:]+split[:2]):
        assert not new(polygon(SHEET2, *outer), hole)
        assert not new(turned(polygon(SHEET2, *outer)), hole)
    assert not new(hole) and not new(turned(hole)) and not new(circle_loop(4))
    assert not new(polygon(SHEET2, *square))                                # no such curve at all
    # everything else
    assert new(polygon(SHEET2, (.1, 0), (1, 0), (1, 1), (0, 1)), hole)
    assert new(polygon(SHEET2, (0, 0), (1, 0), (1, 1)), hole)
    assert new(polygon(SHEET2, *square), hole, polygon(SHEET2, (.45, .45), (.55, .45), (.5, .55)))
    assert new(under(scalar_parabola(), SHEET2, (0, 0), (1, 0)))
    assert new(hole, polygon(SHEET2, (.45, .45), (.55, .45), (.5, .55)))
    back = polygon(SHEET2, (0, 0), (.5, 0), (.25, 0), (1, 0), (1, 1), (0, 1))
    assert new(back, hole)                                                  # runs back along a side


def test_the_two_old_forms_keep_their_answers_and_texts():
    square, split = [(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 0), (.5, 0), (1, 0), (1, 1), (0, 1)]
    hole = circle_loop()
    assert not turns_left(hole)

    def old(*loops):
        return validate_intersection_face(Trims(SHEET2, *loops), 1)
    assert old(polygon(SHEET2, *square), hole) == [] and old(hole) == [] and old(turned(hole)) == []
    assert old(polygon(SHEET2, *square), turned(hole)) == ['face 1: intersection hole orientation matches its outer boundary']
    assert old(polygon(SHEET2, *split), hole) == ['face 1: NURBS pair imprint requires an authored complete chart rectangle']
    # parts that leave out 1e-11 of the circle, less than the chart tolerance
    rows = [scalar_circle().subcurve(a, b) for a, b in ((Q(1, 10**11), Q(1, 3)), (Q(1, 3), Q(2, 3)), (Q(2, 3), 1))]
    corners = [tuple(map(Q, shape.chart([0.])[0])) for shape in rows]
    gap = [(shape, corners[i], corners[(i+1) % 3], True) for i, shape in enumerate(rows)]
    for loops in ((gap,), (polygon(SHEET2, *square), gap)):
        assert old(*loops) == ['face 1: intersection owner intervals overlap or omit a source interval']
    assert old(circle_loop(2)) == ['face 1: intersection loop must consist of at least three persistent owner intervals']


# ------------------------------------------------------------------ limits


@pytest.mark.parametrize('name, value, words', [
    ('MAX_PAIR_PIECES', 0, 'within the work limit'), ('MAX_FACE_PIECES', 2, 'within the work limit'),
    ('MAX_FACE_PIECES', 0, 'within the work limit'), ('MAX_JOINT_HALVINGS', 1, 'direction at a joint')])
def test_work_limits_refuse(monkeypatch, name, value, words):
    # just above the curve, in a direction that the curve also has somewhere: this takes a few halvings
    loop = under(scalar_parabola(), SHEET2, (Q(7, 8), height(Q(7, 8))+Q(1, 128)))
    assert check(Trims(SHEET2, loop)) == []
    monkeypatch.setattr(faces, name, value)
    refused(Trims(SHEET2, loop), words)


def test_a_cancelled_check_is_not_an_accepted_face():
    calls = []
    model = Trims(SHEET, under(parabola(), SHEET, (0, 0), (1, 0)))
    with intersection_curve_operation(lambda: calls.append(1)):
        assert check(model) == []
    for stop in (1, len(calls)//2, len(calls)):
        left = [stop]

        def cancel():
            left[0] -= 1
            return left[0] <= 0
        with intersection_curve_operation(cancel):
            refused(model, 'cancelled')


def test_many_straight_edges_ask_for_cancellation_and_stay_fast():
    corners = [(0, 0), *((Q(i, 96), 0) for i in range(1, 96)), (1, 0)]
    model, calls = Trims(SHEET, under(parabola(), SHEET, *corners)), []
    with intersection_curve_operation(lambda: calls.append(1)):
        assert check(model) == []
    assert len(calls) > len(model.edges)**2             # at least once per pair of edges, and per corner and edge
    left = [len(calls)-100]

    def cancel():
        left[0] -= 1
        return left[0] <= 0
    with intersection_curve_operation(cancel):
        refused(model, 'cancelled')


def test_a_cancelled_question_about_a_hole_says_so():
    hole = polygon(SHEET, (.4, .05), (.4, .15), (.6, .15), (.6, .05))
    model, calls = Trims(SHEET, under(parabola(), SHEET, (0, 0), (1, 0)), hole), []
    with intersection_curve_operation(lambda: calls.append(1)):
        assert check(model) == []
    left = [len(calls)-1]

    def cancel():
        left[0] -= 1
        return left[0] <= 0
    with intersection_curve_operation(cancel):
        refused(model, 'hole 1 lies inside loop 0', 'cancelled')


def test_containment_asks_for_cancellation_at_every_edge():
    corners = [(0, 0), *((Q(i, 96), 0) for i in range(1, 96)), (1, 0)]
    model, calls = Trims(SHEET, under(parabola(), SHEET, *corners)), []
    with intersection_curve_operation(lambda: calls.append(1)):
        assert faces.curve_trimmed_face_contains(model, 1, (.5, .1)) is True
    assert len(calls) > 2*len(model.edges)
    for back in (0, 50, 95):
        left = [len(calls)-back]

        def cancel():
            left[0] -= 1
            return left[0] <= 0
        with pytest.raises(GeometryError, match='cancelled'), intersection_curve_operation(cancel):
            faces.curve_trimmed_face_contains(model, 1, (.5, .1))


def test_the_limits_count_exactly(monkeypatch):
    """The parabola has five pieces, and one halving at a joint is one halving."""
    with intersection_curve_operation():
        work = faces._Work()
        work.made = faces.MAX_FACE_PIECES-5
        assert len(faces._Curve(parabola(), SHEET, work).pieces) == 5 and work.made == faces.MAX_FACE_PIECES
        work = faces._Work()
        work.made = faces.MAX_FACE_PIECES-4
        with pytest.raises(GeometryError, match='work limit'):
            faces._Curve(parabola(), SHEET, work)
        shape = prepared(scalar_parabola(), SHEET2)
        line = faces._Segment(segment(SHEET2, LEFT, (Q(7, 8), height(Q(7, 8))+Q(1, 128))))
        end = 0 if shape.ends[0][0][0] < Q(1, 2) else 1

        def joint():
            """The line leaves with slope -0.0536. The slopes of the curve on [0, 1/2^n] reach 1/2^n - 1/2: below it for n = 2."""
            faces._curve_and_segment(shape, line, [(end, 0)], faces._Tolerance(TAU))
        monkeypatch.setattr(faces, 'MAX_JOINT_HALVINGS', 2)
        joint()
        monkeypatch.setattr(faces, 'MAX_JOINT_HALVINGS', 1)
        with pytest.raises(GeometryError, match='direction at a joint'):
            joint()


# ------------------------------------------------------------------ containment


def test_containment_beside_the_trims():
    """Exactly known: below the parabola, outside the square hole. Down to 2 tau from a trim; closer is refused."""
    hole = polygon(SHEET, (.4, .05), (.4, .15), (.6, .15), (.6, .05))
    model = Trims(SHEET, under(parabola(), SHEET, (0, 0), (1, 0)), hole)
    assert check(model) == []

    def inside(u, v):
        return faces.curve_trimmed_face_contains(model, 1, (u, v))
    with intersection_curve_operation():
        for u in (1e-3, .1, .25, .4296875, .5, .61, .999):
            v = float(height(Q(u)))
            for d in (.03, 1e-3, 1e-6, 1e-8, 3e-9, 1.2e-9):         # the distance to the curve is at least d / sqrt(1.25)
                assert inside(u, v-d) is True and inside(u, v+d) is False
            for d in (0., 1e-10, -4e-10):
                with pytest.raises(IntersectionChartContactUndecided):
                    inside(u, v+d)
        assert inside(.5, .1) is False and inside(.39, .1) is True and inside(.5, .16) is True and inside(.5, .04) is True
        assert inside(.4-1e-9, .1) is True and inside(.4+1e-9, .1) is False
        for point in ((.4, .1), (.4, .05), (.5, 0.), (0., .2), (0., 0.), (1., .375), (.4+1e-10, .1)):
            with pytest.raises(IntersectionChartContactUndecided):
                inside(*point)
        assert inside(-.5, .1) is False and inside(.5, 7.) is False and inside(math.nan, .1) is False
        assert inside(.5, -math.inf) is False


def test_containment_beside_the_gap_of_a_joint():
    """The curve ends at u = 1/4, the edge before it 2e-10 to the left. Points over the middle of this gap are farther from
    both edges than from the straight piece that closes it."""
    shape = curve(SHEET, wall(((.25, .5), (.5, .5), (.75, .5))))
    a, b, c, d, e = (Q(1, 4), Q(1, 2)), (Q(3, 4), Q(1, 2)), (.75, .1), (.1, .1), (.1, .5)
    left = 2499999998e-10
    rising = shape.for_support(SHEET).chart(0.)[0] < .5
    model = Trims(SHEET, [(shape, a, b, True) if rising else (shape, b, a, False),
                          *straight(SHEET, b, c, d, e), (segment(SHEET, e, (left, .5)), e, a, True)])
    assert check(model) == []
    middle = (.25+left)/2
    for sign in (-1, 1):
        for distance in (.1, .5, .99):
            with pytest.raises(IntersectionChartContactUndecided):
                faces.curve_trimmed_face_contains(model, 1, (middle, .5+sign*distance*float(TAU)))
        assert faces.curve_trimmed_face_contains(model, 1, (middle, .5+sign*3*float(TAU))) is (sign < 0)


def test_containment_does_not_round_the_question():
    """The lower side is v = 3u/16. At u = 2/3 the nearest float64 numbers lie 7e-18 above it."""
    from anygeometry.tolerance import TolerancePolicy
    model = Trims(SHEET2, under(scalar_parabola(), SHEET2, (0, 0), (1, Q(3, 16))))
    model.tolerance = TolerancePolicy(length=1e-20, relative_length=1e-22)

    def inside(u, v):
        return faces.curve_trimmed_face_contains(model, 1, (u, v))
    with pytest.raises(IntersectionChartContactUndecided):
        inside(Q(2, 3), Q(1, 8))
    assert inside(Q(2, 3), Q(1, 8)-Q(1, 10**18)) is False and inside(Q(2, 3), Q(1, 8)+Q(1, 10**18)) is True
    model = Trims(SHEET2, under(scalar_parabola(), SHEET2, (0, 0), (1, 0)))
    model.tolerance = TolerancePolicy(length=math.nextafter(2.**-21, 1.))
    with pytest.raises(IntersectionChartContactUndecided):          # 2^-32 from the side u = 0; NumPy integers would overflow
        inside(Q(1, np.int64(2**32)), Q(1, 8))
    model = Trims(SHEET, under(parabola(), SHEET, (0, 0), (1, 0)))
    with pytest.raises(IntersectionChartContactUndecided):
        inside(1-Q(4999999995, 10**19), Q(1, 8))
    assert inside(np.float32(.5), np.int64(0)+.125) is True and inside(Q(10)**400, 0) is False
    assert inside(.5, Q(np.int64(1), np.int64(8))) is True
    assert faces.curve_trimmed_face_contains(model, 1, np.array([.5, .1])) is True


def test_containment_takes_two_real_numbers():
    model = Trims(SHEET2, under(scalar_parabola(), SHEET2, (0, 0), (1, 0)))
    for number in (math.nan, math.inf, -math.inf, np.float32('nan'), np.float32('inf'), np.longdouble('nan')):
        for point in ((number, .1), (.1, number), (number, number)):
            assert faces.curve_trimmed_face_contains(model, 1, point) is False
    for number in (.5, Q(1, 2), np.float16(.5), np.float32(.5), np.float64(.5), np.longdouble(.5)):
        for point in ((number, .1), [number, Q(1, 10)], np.array([number, .1])):
            assert faces.curve_trimmed_face_contains(model, 1, point) is True
    assert faces.curve_trimmed_face_contains(model, 1, (np.int64(3), 1)) is False
    strange = (None, Q(np.timedelta64(1, 'ns')) if sys.version_info >= (3, 14) else None, '1/2', b'1', .5+0j,
               np.complex128(.5), Decimal('.5'), Decimal('1e-1000000000'), Decimal('sNaN'), [.5],
               np.array(.5), np.ma.array(.5, mask=True), np.ma.masked, np.datetime64(2, 'ns'), np.timedelta64(2, 'ns'))
    for wrong in (*((x, y) for x in strange for y in (.1, math.nan)), *((.1, x) for x in strange),
                  (.5,), (.5, .1, .1), (), range(10**12), range(2), iter((.5, .1)), None, .5,
                  {.5: 'u', .1: 'v'}, {.1: 'v', .5: 'u'}, {.5, .1}, 'uv', b'12', memoryview(np.array([.5, .1])),
                  np.array(.5), np.ones((2, 1)), np.ma.array([.5, .1], mask=[True, False]), np.array(['1', '2']),
                  np.frombuffer(b'\xff'*8, dtype='<U1'), np.array([1, 2], dtype='m8[ns]')):
        with pytest.raises(GeometryError, match='must contain u and v'):
            faces.curve_trimmed_face_contains(model, 1, wrong)


def test_containment_after_a_change_of_the_tolerance():
    """Two holes 4e-9 apart, then a length tolerance of 1e-8. The region is the same; only the trims are refused farther out."""
    holes = [[(u, .05), (u, .15), (u+.125, .15), (u+.125, .05)] for u in (.25, .375000004)]
    model, face = built(SHEET, parabola(), (0., 0.), (1., 0.), holes=holes)

    def inside(u, v):
        return faces.curve_trimmed_face_contains(model, face, (u, v))
    assert inside(.25-2e-9, .1) is True and inside(.125, .125) is True and inside(.3, .1) is False
    model.set_document_settings(tolerance=replace(model.tolerance, length=1e-8))
    assert any('not certified clear' in problem for problem in model.validate_topology())
    assert inside(.125, .125) is True and inside(.3, .1) is False and inside(.45, .1) is False
    with pytest.raises(IntersectionChartContactUndecided):
        inside(.25-2e-9, .1)
    model.set_document_settings(tolerance=replace(model.tolerance, relative_length=sys.float_info.max))
    assert model.validate_topology()
    with pytest.raises(GeometryError, match='face 1: .*(?i:infinity)'):
        inside(.125, .125)


def test_containment_in_a_transaction_asks_whether_the_face_is_valid():
    model = Trims(SHEET, under(parabola(), SHEET, (0, 0), (1, 0), (.5, .9)))
    model._transaction_journal = object()
    with pytest.raises(GeometryError, match='they cross'):
        faces.curve_trimmed_face_contains(model, 1, (.5, .1))


# ------------------------------------------------------------------ whole models


def built(surface, shape, *corners, holes=()):
    made = Builder(surface)
    a, b = tuple(map(float, LEFT)), tuple(map(float, RIGHT))
    loop = [made.curve(shape, b, a), *made.chain(a, *corners, b)]
    return made.model, made.face(loop, *(made.loop(*hole) for hole in holes))


@pytest.mark.parametrize('route', ROUTES)
def test_add_save_load_and_remove(route):
    surface, make = ROUTES[route]
    model, face = built(surface, make(), (0., 0.), (1., 0.), holes=[((.4, .05), (.4, .15), (.6, .15), (.6, .05))])
    assert model.validate_topology() == ()
    record = to_dict(model)
    again = from_dict(json.loads(json.dumps(record)))
    assert to_dict(again) == record and again.validate_topology() == ()
    low, high = np.split(np.asarray(model.conservative_face_bounds(face)), 2)
    assert np.all(low <= (0., 0., 0.)) and np.all(high >= (1., .375, 0.))
    model.remove_face(face)
    assert model.validate_topology() == () and not model.faces


def test_a_wrong_face_is_refused_by_the_model_and_leaves_it_unchanged():
    made = Builder(SHEET)
    a, b = tuple(map(float, LEFT)), tuple(map(float, RIGHT))
    loop = [made.curve(parabola(), b, a), *made.chain(a, (0., 0.), (1., 0.), (.5, .9), b)]
    def content():
        return {key: value for key, value in to_dict(made.model).items() if key not in ('checksum', 'id_state')}
    before = content()
    with pytest.raises(GeometryError, match='they cross'):
        made.face(loop)
    assert content() == before and not made.model.faces


def test_a_damaged_file_is_refused():
    """The stored corner of an edge is moved across the curve; vertex and edge agree, so only the trims are wrong."""
    model, face = built(SHEET, parabola(), (0., 0.), (.5, .15625), (1., 0.))
    text = json.dumps(to_dict(model))
    assert text.count('0.15625') == 3                       # the vertex and the ends of two edges
    with pytest.raises(GeometryError, match='they cross|not certified clear'):
        damaged(json.loads(text.replace('0.15625', '0.65625')))


def damaged(record):
    """Load a changed record whose checksum is right again, so that what is refused is the damage."""
    record['checksum'] = _checksum(record)
    return from_dict(record)


def test_a_file_without_a_vertex_of_the_face_is_refused():
    record = to_dict(built(SHEET, parabola(), (0., 0.), (1., 0.))[0])
    for i in range(len(record['vertices'])):
        again = json.loads(json.dumps(record))
        again['vertices'].pop(i if isinstance(again['vertices'], list) else sorted(again['vertices'])[i])
        with pytest.raises(GeometryError, match='has no stored vertex at an end'):
            damaged(again)
    assert len(damaged(json.loads(json.dumps(record))).faces) == 1


def test_a_damaged_owner_is_refused():
    whole = scalar_circle()
    for wrong in ((), 1, None, 'scalar', ('scalar',), (1,)):
        for k in range(len(whole.owner.segments)):
            segments = whole.owner.segments[:k]+(wrong,)+whole.owner.segments[k+1:]
            wrong_curve = replace(whole, owner=replace(whole.owner, segments=segments))
            model = Trims(SHEET2, [(wrong_curve, *use[1:]) for use in circle_loop()])
            assert is_curve_trimmed_face(model, model.faces[1]) == (wrong != ('scalar',))
            if wrong != ('scalar',):                            # else it is an old form, with the old check
                problems = validate_intersection_face(model, 1)
                assert len(problems) == 1 and problems[0].startswith('face 1: ')
    loop = under(parabola(), SHEET, (0, 0), (1, 0))
    for wrong in ((('x',),), (('a', []),), ((),)):
        loop[0] = (replace(parabola(), qualification_values=wrong), *loop[0][1:])
        refused(Trims(SHEET, loop), 'edge 1')


def test_two_damages_in_one_file_are_refused():
    model = GeometryModel()
    shapes = [scalar_circle().subcurve(Q(i, 3), Q(i+1, 3)) for i in range(3)]
    made = Builder(SHEET2, model)
    ends = [tuple(map(float, shape.for_support(SHEET2).chart(0.))) for shape in shapes]
    made.face([made.curve(shape, ends[i], ends[(i+1) % 3]) for i, shape in enumerate(shapes)])
    record = json.loads(json.dumps(to_dict(model)))
    record['edges'][0]['curve']['owner']['segments'][0] = 1
    record['vertices'].pop(0)
    with pytest.raises(GeometryError, match='has no stored vertex at an end'):
        damaged(record)


def test_the_half_bow_is_built_and_loaded():
    bow = bow_half_deck()[0]
    shape = curve(*bow_half_deck()).for_support(bow)
    a, b = sorted(tuple(map(float, p)) for p in shape.chart([0., 1.]))
    made = Builder(bow)
    face = made.face([made.curve(shape, b, a), *made.chain(a, (0., 0.), (1., 0.), b)])
    record = to_dict(made.model)
    assert to_dict(from_dict(record)) == record
    low, high = np.split(np.asarray(made.model.conservative_face_bounds(face)), 2)
    points = shape.evaluate(np.linspace(0., 1., 9))
    assert np.all(points >= low) and np.all(points <= high)

