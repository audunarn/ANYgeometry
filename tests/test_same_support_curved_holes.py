"""Curved holes in the same-support material query (owner decision 145).

A hole bounded by quadratic pcurves is admitted only when its control hulls are
proved strictly inside the outer loop and clear of the other holes, and the hole
is proved simple. It is then left out of the disjointness decision, which is sound
because a hole only removes material. Everything else stays unknown (``False``).
"""
from dataclasses import replace
from fractions import Fraction

import pytest

from anygeometry import (GeometryError, GeometryModel,
    query_same_support_material_disjoint_interiors as query)
from anygeometry.entities import OrientedEdge
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
from anygeometry.same_support_material_relation import _Unsupported, _domain, _query_material_pair

K1, K2, K3 = (0., 0., 1., 1.), (0., 0., 0., 1., 1., 1.), (0., 0., 0., 0., 1., 1., 1., 1.)
SUPPORT = NurbsSurface(1, 1, K1, K1,
    (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))))
W = .5**.5


def circle(x, y, r):
    """Four rational quadratic quarters as (controls, weights) rows."""
    ends = [(x-r, y), (x, y+r), (x+r, y), (x, y-r)]
    return [((a, (a[0]+b[0]-x, a[1]+b[1]-y), b), (1., W, 1.))
            for a, b in zip(ends, ends[1:]+ends[:1])]


def segments(points):
    return [((a, b), None) for a, b in zip(points, points[1:]+points[:1])]


def rectangle(x0, x1, y0=0., y1=1.):
    return segments([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])


def reverse(rows):
    return [(controls[::-1], None if weights is None else weights[::-1])
            for controls, weights in rows[::-1]]


def face(model, outer, holes=(), pcurve=None):
    loops = []
    for rows in (outer, *holes):
        ids = model.add_points(tuple((*controls[0], 0.) for controls, _ in rows))
        edges = []
        for i, (controls, weights) in enumerate(rows):
            degree = len(controls)-1
            curve = (NurbsCurve(degree, {1: K1, 2: K2, 3: K3}[degree], controls, weights)
                     if pcurve is None else pcurve(controls, weights))
            edges.append(model.add_curve(ids[i], ids[(i+1) % len(rows)], CurveOnSurface(SUPPORT, curve)))
        loops.append(tuple(edges))
    identifier = model.add_face(loops[0], surface=SUPPORT)
    if holes:
        # Installed without model validation: most of the invalid holes below are
        # already refused there, and the query must not rely on that.
        object.__setattr__(model.faces[identifier], 'holes', tuple(
            tuple(OrientedEdge(edge, True) for edge in loop) for loop in loops[1:]))
    return identifier


def relation(holes, other_holes=(), *, outer=None, other=None, pcurve=None):
    model = GeometryModel()
    first = face(model, outer or rectangle(0., .5), holes, pcurve)
    second = face(model, other or rectangle(.5, 1.), other_holes)
    a, b = model.handle('face', first), model.handle('face', second)
    answer = query(model, a, b)
    assert query(model, b, a) is answer
    return answer


DISK = circle(.25, .5, .125)


def refused(holes):
    """The hole proof itself rejects the face, and the public query does not say True.

    ``_domain`` is called directly because the query already refuses a model with
    invalid topology before it looks at any loop.
    """
    model = GeometryModel()
    first = face(model, rectangle(0., .5), holes)
    second = face(model, rectangle(.5, 1.))
    try:
        _domain(model, model.faces[first], SUPPORT, lambda: None, lambda curve: None)
    except (_Unsupported, GeometryError):
        pass
    else:
        return False
    try:
        return query(model, model.handle('face', first), model.handle('face', second)) is False
    except GeometryError:
        return True


# ------------------------------------------------------------------ admitted


def test_circular_hole_next_to_the_seam():
    assert relation([DISK]) is True


def test_orientation_of_the_hole_does_not_matter():
    assert relation([reverse(DISK)]) is True


def test_curved_holes_on_both_faces():
    assert relation([DISK], [circle(.75, .5, .125)]) is True


def test_two_separate_curved_holes():
    assert relation([circle(.25, .25, .125), circle(.25, .75, .125)]) is True


def test_curved_and_polygonal_hole():
    assert relation([circle(.25, .25, .125), reverse(rectangle(.125, .375, .625, .875))]) is True


def test_hull_close_to_the_seam():
    assert relation([circle(.25, .5, .2421875)]) is True


def test_hole_of_quadratic_and_straight_edges():
    rows = DISK[:3] + [((DISK[3][0][0], DISK[3][0][2]), None)]
    assert relation([rows]) is True


# --------------------------------------- the decision itself is still made


def test_overlapping_outer_loops_stay_false_with_a_curved_hole():
    assert relation([DISK], other=rectangle(.4375, 1.)) is False


def test_material_of_the_other_face_inside_the_curved_hole_is_not_claimed():
    assert relation([DISK], other=rectangle(.21875, .28125, .46875, .53125)) is False


# ----------------------------------- the hole and the outer loop: refused


@pytest.mark.parametrize('centre,radius', [
    ((.375, .5), .125),      # touches the seam
    ((.4375, .5), .125),     # crosses the seam
    ((.75, .5), .125),       # entirely outside, in the other face
    ((.625, .5), .125),      # outside, touching the seam from the other side
    ((.25, .125), .125),     # touches the bottom of the outer loop
    ((.125, .125), .125),    # touches two sides
    ((.5, .5), .375),        # straddles the seam widely
], ids=['touch-seam', 'cross-seam', 'outside', 'outside-touching', 'touch-bottom', 'touch-corner', 'too-large'])
def test_hole_not_strictly_inside_is_refused(centre, radius):
    assert refused([circle(*centre, radius)])


def test_arc_inside_but_control_hull_outside_is_undecided():
    rows = list(DISK)
    (a, _, b), _weights = rows[1]
    rows[1] = ((a, (.5625, .625), b), (1., 2.**-10, 1.))     # the arc hugs its chord
    assert refused([rows])


def test_control_hull_touching_the_outer_loop_is_undecided():
    rows = list(DISK)
    (a, _, b), _weights = rows[1]
    rows[1] = ((a, (.5, .625), b), (1., 2.**-10, 1.))
    assert refused([rows])


def test_curved_outer_loop_is_refused():
    assert relation([], outer=DISK) is False is False


# ------------------------------------------ the hole by itself: refused


def test_overlapping_curved_holes():
    assert refused([circle(.25, .4375, .125), circle(.25, .5625, .125)])


def test_touching_curved_holes():
    assert refused([circle(.25, .25, .125), circle(.25, .5, .125)])


def test_nested_curved_holes():
    assert refused([DISK, circle(.25, .5, .03125)])


def test_polygonal_hole_inside_a_curved_hole():
    assert refused([DISK, reverse(rectangle(.21875, .28125, .46875, .53125))])


def test_curved_hole_overlapping_a_polygonal_hole():
    assert refused([DISK, reverse(rectangle(.3125, .4375, .4375, .5625))])


def test_self_intersecting_hole():
    w, e, n, s = (.125, .5), (.375, .5), (.25, .625), (.25, .375)
    rows = [((w, (.125, .625), n), (1., W, 1.)), ((n, (.25, .5), s), (1., W, 1.)),
            ((s, (.375, .375), e), (1., W, 1.)), ((e, (.25, .5), w), (1., W, 1.))]
    assert refused([rows])


def test_adjacent_hulls_that_overlap():
    rows = list(DISK)
    (a, _, b), weights = rows[1]
    rows[1] = ((a, (.1875, .5625), b), weights)     # folds back into the first quarter's hull
    assert refused([rows])


def test_arc_with_collinear_controls():
    rows = list(DISK)
    (a, _, b), weights = rows[1]
    rows[1] = ((a, ((a[0]+b[0])/2, (a[1]+b[1])/2), b), weights)
    assert refused([rows])


def test_two_edge_hole():
    w, e = (.125, .5), (.375, .5)
    assert refused([[((w, (.25, .625), e), (1., W, 1.)), ((e, (.25, .375), w), (1., W, 1.))]])


def test_cubic_pcurve_is_still_unsupported():
    rows = list(DISK)
    (a, c, b), _weights = rows[1]
    rows[1] = ((a, c, c, b), None)
    assert refused([rows])


def test_pcurve_on_a_sub_domain_is_refused():
    model = GeometryModel()
    first = face(model, rectangle(0., .5), [DISK])
    edge = model.edges[model.faces[first].holes[0][1].edge]
    object.__setattr__(edge, 'curve', CurveOnSurface(SUPPORT, replace(edge.curve.pcurve, domain=(0., .875))))
    with pytest.raises(_Unsupported):
        _domain(model, model.faces[first], SUPPORT, lambda: None, lambda curve: None)


# -------------------------------------------------- weights: fail closed


@pytest.mark.parametrize('weight', [0., -0., -W, float('nan'), float('inf'), float('-inf')])
def test_invalid_weights_cannot_be_constructed(weight):
    with pytest.raises(GeometryError):
        NurbsCurve(2, K2, DISK[0][0], (1., weight, 1.))


@pytest.mark.parametrize('weight', [0., -W, float('nan'), float('inf')])
def test_weights_changed_after_construction_are_refused(weight):
    model = GeometryModel()
    first = face(model, rectangle(0., .5), [DISK])
    second = face(model, rectangle(.5, 1.))
    pair = model.handle('face', first), model.handle('face', second)
    assert query(model, *pair) is True
    curve = model.edges[model.faces[first].holes[0][0].edge].curve.pcurve
    original = curve.weights
    object.__setattr__(curve, 'weights', (1., weight, 1.))
    try:
        # A zero weight reaches a division in topology validation before this
        # query looks at the curve (as on f239304), so that refusal is untyped.
        with pytest.raises((GeometryError, ZeroDivisionError) if weight == 0. else GeometryError):
            query(model, *pair)
    finally:
        object.__setattr__(curve, 'weights', original)


@pytest.mark.parametrize('weights', [(1., 0., 1.), (1., -W, 1.), (1., float('nan'), 1.),
                                     (1., float('inf'), 1.), (0., 1., 1.), (1., 1., -1.)])
def test_the_hull_proof_checks_the_weights_itself(weights):
    from anygeometry.same_support_material_relation import _positive_weights
    assert not _positive_weights(weights)


# ------------------------------------------------ contacts stay complete


def test_shared_seam_contacts_are_those_of_the_same_faces_without_the_hole():
    def ledger(holes):
        model = GeometryModel()
        uv = [(0., 0.), (.5, 0.), (1., 0.), (0., 1.), (.5, 1.), (1., 1.)]
        ids = model.add_points(tuple((*p, 0.) for p in uv))
        def edge(i, j):
            return model.add_curve(ids[i], ids[j], CurveOnSurface(SUPPORT, NurbsCurve(1, K1, (uv[i], uv[j]))))
        seam = edge(1, 4)
        left = model.add_face([edge(0, 1), seam, edge(4, 3), edge(3, 0)], surface=SUPPORT)
        right = model.add_face([edge(1, 2), edge(2, 5), edge(5, 4), seam], surface=SUPPORT)
        loops = []
        for rows in holes:
            vertices = model.add_points(tuple((*controls[0], 0.) for controls, _ in rows))
            loops.append(tuple(OrientedEdge(model.add_curve(vertices[i], vertices[(i+1) % len(rows)],
                CurveOnSurface(SUPPORT, NurbsCurve(2, K2, controls, weights))), True)
                for i, (controls, weights) in enumerate(rows)))
        if loops:
            with model.transaction():
                model._put_entity('face', replace(model.faces[left], holes=tuple(loops)))
        contacts = []
        answer = _query_material_pair(model, model.handle('face', left), model.handle('face', right),
                                      contact_ledger=contacts)
        return answer, contacts
    plain = ledger([])
    assert plain[0] is True and any(row[0] == 'edge' for row in plain[1])
    assert ledger([DISK]) == plain


# ------------------------------- found by independent review of b487ea3


class _LyingCurve(NurbsCurve):
    """Reports its first control as its start, whatever its domain says."""

    __slots__ = ()

    def exact_point(self, parameter):
        if parameter == 0:
            return tuple(Fraction(value) for value in self.controls[0])
        return NurbsCurve.exact_point(self, parameter)


def test_pcurve_subclass_cannot_vouch_for_its_own_endpoints():
    model = GeometryModel()
    first = face(model, rectangle(0., .5), [DISK])
    edge = model.edges[model.faces[first].holes[0][0].edge]
    controls, weights = DISK[0]
    curve = _LyingCurve(2, K2, controls, weights, (2.**-8, 1.))
    assert curve.exact_point(0) == tuple(map(Fraction, controls[0]))
    assert NurbsCurve.exact_point(curve, 0) != curve.exact_point(0)
    object.__setattr__(edge, 'curve', CurveOnSurface(SUPPORT, curve))
    with pytest.raises(_Unsupported):
        _domain(model, model.faces[first], SUPPORT, lambda: None, lambda curve: None)


@pytest.mark.parametrize('shared', [False, True], ids=['own-vertex', 'vertex-of-the-other-face'])
def test_hole_on_a_vertex_of_the_other_face_is_refused(shared):
    # The fit tolerance lets the hole's east point use a vertex 2e away from it.
    e = 2.**-29
    model = GeometryModel()
    second = face(model, rectangle(.5+e, 1., .5, 1.))
    corner = model.edges[model.faces[second].loop[0].edge].start
    rows = circle(.34375, .5, .15625-e)
    ids = list(model.add_points(tuple((*controls[0], 0.) for controls, _ in rows)))
    if shared:
        spare = ids[2]
        ids[2] = corner
        with model.transaction():
            model.remove_vertex(spare)
    edges = tuple(OrientedEdge(model.add_curve(ids[i], ids[(i+1) % 4],
        CurveOnSurface(SUPPORT, NurbsCurve(2, K2, controls, weights))), True)
        for i, (controls, weights) in enumerate(rows))
    first = face(model, rectangle(0., .5))
    with model.transaction():
        model._put_entity('face', replace(model.faces[first], holes=(edges,)))
    assert not model.validate_topology()
    contacts = []
    answer = _query_material_pair(model, model.handle('face', first), model.handle('face', second),
                                  contact_ledger=contacts)
    assert answer is (not shared)
    assert query(model, model.handle('face', second), model.handle('face', first)) is (not shared)


def test_hole_on_a_vertex_of_its_own_outer_loop_is_refused():
    model = GeometryModel()
    first = face(model, rectangle(0., .5), [DISK])
    loaded = model.faces[first]
    edge = model.edges[loaded.holes[0][0].edge]
    object.__setattr__(edge, 'start', model.edges[loaded.loop[0].edge].start)
    with pytest.raises(_Unsupported):
        _domain(model, loaded, SUPPORT, lambda: None, lambda curve: None)
