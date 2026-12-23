"""Plane faces trimmed by curves of NURBS surfaces that lie in the plane (bow probe, response 3).

``patch`` makes a NURBS surface whose chart row ``v = 0`` is a prescribed plane curve and which leaves the plane
in the direction ``rise``; its iso-curve ``v = 0`` is then an in-plane edge of a plane face."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, Plane
from anygeometry.entities import OrientedEdge
from anygeometry.face_moments import Frame, face_moments, waterplane_fields
from anygeometry.in_plane_curves import certified_boundary, curve_pieces, validate_in_plane_face
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface

FLAT = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.))
LINE = ((0., 0.), (1., 0.))


def patch(row, *, degree=None, knots=None, weights=None, rise=(0., 0., 1.)):
    row = [tuple(map(float, p)) for p in row]
    degree = degree or len(row) - 1
    knots = knots or (0.,) * (degree + 1) + (1.,) * (degree + 1)
    controls = tuple((p, tuple(a + b for a, b in zip(p, rise))) for p in row)
    weights = None if weights is None else tuple((w, w) for w in weights)
    return NurbsSurface(degree, 1, knots, (0., 0., 1., 1.), controls, weights)


def iso(surface, ends=LINE, transform=None):
    pcurve = NurbsCurve(1, (0., 0., 1., 1.), ends)
    return CurveOnSurface(surface, pcurve) if transform is None else CurveOnSurface(surface, pcurve, (), transform)


def face_model(edges, surface=FLAT, *, holes=(), start=None):
    """A face from a chain of ``(end point, curve or None)`` closed at ``start``, built without the validation
    that ``add_face`` runs, so that validation and moments can each be asked."""
    model = GeometryModel()

    def loop_of(chain, first):
        ids = [model.add_point(*first)] + [model.add_point(*p) for p, _c in chain[:-1]]
        made = [model.add_line(ids[k], ids[(k + 1) % len(ids)]) if curve is None else
                model.add_curve(ids[k], ids[(k + 1) % len(ids)], curve) for k, (_p, curve) in enumerate(chain)]
        return tuple(OrientedEdge(e, True) for e in made)
    outer = loop_of(edges, start or edges[-1][0])
    seed = [model.add_point(*p) for p in ((90., 0., 0.), (91., 0., 0.), (90., 1., 0.))]
    face = model.add_face([model.add_line(seed[k], seed[(k + 1) % 3]) for k in range(3)], surface=FLAT)
    model._faces[face] = replace(model.faces[face], loop=outer, corners=(), surface=surface,  # noqa: SLF001
                                 holes=tuple(loop_of(chain, chain[-1][0]) for chain in holes))
    return model, face


def bottom(row, **options):
    """The unit square above y = 0 with the plane curve ``row`` as its bottom edge (left to right)."""
    return face_model([((1., 0., 0.), iso(patch(row, **options))), ((1., 1., 0.), None), ((0., 1., 0.), None),
                       ((0., 0., 0.), None)])


def problems(model, face):
    return [text for text in model.validate_topology() if f"face {face}" in text]


def piece_point(net, s):
    """The exact point of a homogeneous Bezier net at ``s``."""
    while len(net) > 1:
        net = [tuple(x + s * (y - x) for x, y in zip(a, b)) for a, b in zip(net, net[1:])]
    return tuple(x / net[0][3] for x in net[0][:3])


def refused_by_sampling_only(model, face):
    """The exact check accepts the face; the sampled one, which also runs, refuses it as before this module (decision 246)."""
    return validate_in_plane_face(model, face) == [] and problems(model, face) != []



def area(model, face, order=24, frame=None):
    return face_moments(model, face, frame or Frame.world(), waterplane_fields, order)


BUMP = [(0., 0., 0.), (.5, .5, 0.), (1., 0., 0.)]                        # parabola: area 1/3 below it


def spike(height):
    """Degree 1 with a spike of width 0.002 at x = 0.53, between two of the seventeen samples main took."""
    xs = [0., .529, .53, .531, 1.]
    return dict(row=[(x, height if x == .53 else 0., 0.) for x in xs], degree=1, knots=(0., 0., .529, .53, .531, 1., 1.))


# ------------------------------------------------------------------ the exact pieces and the plane certificate


def test_the_pieces_are_the_exact_curve():
    from fractions import Fraction
    surface = patch([(0., 0., 0.), (.3, .4, .1), (.7, .1, 0.), (1., 0., .2), (1.5, .3, 0.)], degree=2,
                    knots=(0., 0., 0., .3, .7, 1., 1., 1.), weights=(1., 2., .5, 1., 3.))
    curve = iso(surface, ((.1, .25), (.9, .75)))                         # a slanted chart segment across two knots
    pieces = curve_pieces(curve)
    assert len(pieces) == 3 and all(len(net) == 4 for net in pieces)     # degree 2 + 1
    ends = [Fraction(0)] + [(k - Fraction(.1)) / (Fraction(.9) - Fraction(.1)) for k in map(Fraction, (.3, .7))] + [1]
    for net, a, b in zip(pieces, ends, ends[1:]):
        for t in (Fraction(k, 7) for k in range(8)):                       # more than twice the degree
            rows = list(net)
            while len(rows) > 1:
                rows = [tuple((1 - t) * x + t * y for x, y in zip(p, q)) for p, q in zip(rows, rows[1:])]
            s = a + t * (b - a)
            chart = [Fraction(p) + s * (Fraction(q) - Fraction(p)) for p, q in zip((.1, .25), (.9, .75))]
            assert tuple(x / rows[0][3] for x in rows[0][:3]) == tuple(surface.exact_point(*chart))


def test_a_transformed_curve_has_transformed_pieces():
    matrix = ((0., -1., 0., 3.), (1., 0., 0., 4.), (0., 0., 1., 5.), (0., 0., 0., 1.))
    surface = patch(BUMP)
    moved, stored = curve_pieces(iso(surface, transform=matrix)), curve_pieces(iso(surface))
    assert [[(-y + 3 * w, x + 4 * w, z + 5 * w, w) for x, y, z, w in net] for net in stored] == [list(net) for net in moved]


@pytest.mark.parametrize("weights", [None, (1., 3., .5)])
@pytest.mark.parametrize("rise", [(0., 0., 1.), (.3, -1., 0.)])
def test_an_in_plane_edge_is_certified(weights, rise):
    model, face = bottom(BUMP, weights=weights, rise=rise)
    assert problems(model, face) == []
    assert certified_boundary(model, model.faces[face]).exact


def test_one_ulp_off_the_plane_validates_but_has_no_moments():
    row = [BUMP[0], (.5, .5, 2. ** -54), BUMP[2]]
    model, face = bottom(row)
    assert problems(model, face) == [] and not certified_boundary(model, model.faces[face]).exact
    with pytest.raises(GeometryError, match="moments need it exactly in the plane"):
        area(model, face)


def test_beyond_the_surface_residual_is_refused():
    limit = 1e-8                                                          # the default surface residual
    assert problems(*bottom([BUMP[0], (.5, .5, .999 * limit), BUMP[2]])) == []
    # the middle control lies twice as far out as the curve gets
    assert problems(*bottom([BUMP[0], (.5, .5, 1.999 * limit), BUMP[2]])) == []
    assert "not certified in the plane" in problems(*bottom([BUMP[0], (.5, .5, 2.001 * limit), BUMP[2]]))[0]


def test_a_plane_with_parallel_vectors_is_refused():
    model, face = bottom(BUMP)
    broken = replace(model.faces[face], surface=Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    object.__setattr__(broken.surface, "v_vector", np.array([2., 0., 0.]))
    with pytest.raises(GeometryError, match="parallel"):
        certified_boundary(model, broken)


def test_an_elevated_or_slanted_pcurve_is_the_same_edge():
    """The same segment as a quadratic pcurve across a knot line, and a slanted chart segment on a flat patch."""
    kinked = patch([(0., 0., 0.), (.5, .25, 0.), (1., 0., 0.)], degree=1, knots=(0., 0., .5, 1., 1.))
    quadratic = CurveOnSurface(kinked, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.5, 0.), (1., 0.))))
    assert curve_pieces(quadratic) == curve_pieces(iso(kinked))
    flat = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                        (((0., 0., 0.), (0., 1., 0.)), ((1., 0., 0.), (1., 1., 0.))))
    diagonal = iso(flat, ((0., 0.), (1., 1.)))
    model, face = face_model([((1., 1., 0.), diagonal), ((0., 1., 0.), None), ((0., 0., 0.), None)])
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(.5, rel=1e-14)
    # not at constant speed, with an irrational crossing of the kink: the same edge
    curved = CurveOnSurface(kinked, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.7, 0.), (1., 0.))))
    model, face = square_on(curved)
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1. - .125, rel=1e-14)


# ------------------------------------------------------------------ what seventeen samples missed


def test_a_spike_across_the_opposite_edge_is_refused():
    assert problems(*bottom(**spike(.9))) == []                          # stops short of y = 1
    assert "meets itself or comes too close" in problems(*bottom(**spike(1.1)))[0]


def test_a_spike_within_the_tolerance_of_the_opposite_edge_is_refused():
    assert problems(*bottom(**spike(1. - 5e-9))) == []
    assert "comes too close" in problems(*bottom(**spike(1. - 5e-10)))[0]


def test_a_spike_out_of_the_plane_is_refused():
    options = spike(0.)
    options["row"][2] = (.53, 0., .5)
    assert "not certified in the plane" in problems(*bottom(**options))[0]


@pytest.mark.parametrize("gap, valid", [(5e-10, True), (5e-9, False)])
def test_the_joint_gap_is_the_length_tolerance(gap, valid):
    row = [(gap, 0., 0.), (.5, .5, 0.), (1., 0., 0.)]
    model, face = bottom(row)
    found = problems(model, face)
    assert found == [] if valid else "farther than the length tolerance" in found[0]
    with pytest.raises(GeometryError, match="closed to rounding level" if valid else "length tolerance"):
        area(model, face)


def test_a_curve_through_another_edges_joint_is_refused():
    # the bottom edge rises to within 5e-10 of the vertex (0.5, 1), where two straight edges meet
    row = [(0., 0., 0.), (.5, 2. - 1e-9, 0.), (1., 0., 0.)]                # its top is at y = 1 - 5e-10
    model, face = face_model([((1., 0., 0.), iso(patch(row))), ((1., 1., 0.), None), ((.5, 1., 0.), None),
                              ((0., 1., 0.), None), ((0., 0., 0.), None)])
    assert "comes too close" in problems(model, face)[0]


def test_a_partial_overlap_is_refused_and_a_collinear_neighbour_is_not():
    # bottom edge: along y = 0 to x = 1; then a straight edge continuing to x = 2: valid
    ok = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (1., 0., 0.)]))), ((2., 0., 0.), None), ((2., 1., 0.), None),
                     ((0., 1., 0.), None), ((0., 0., 0.), None)])
    assert problems(*ok) == []
    # the straight edge turns back along the curve
    back = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (1., 0., 0.)]))), ((.5, 0., 0.), None), ((.5, 1., 0.), None),
                       ((0., 1., 0.), None), ((0., 0., 0.), None)])
    assert problems(*back)


def test_a_remote_tangency_is_refused():
    row = [(0., 0., 0.), (.5, 2., 0.), (1., 0., 0.)]                       # touches y = 1 at x = 0.5
    assert "meets itself" in problems(*bottom(row))[0]


def test_a_two_edge_face_and_a_lens_of_two_curves():
    # (topology itself asks for three edges; the certificate does not need them)
    model, face = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (.5, -.5, 0.), (1., 0., 0.)]))), ((0., 0., 0.), None)])
    assert validate_in_plane_face(model, face) == [] and area(model, face)[0] == pytest.approx(1 / 6, rel=1e-14)
    lens = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (.5, -.5, 0.), (1., 0., 0.)]))),
                       ((0., 0., 0.), iso(patch([(1., 0., 0.), (.5, .5, 0.), (0., 0., 0.)])))])
    assert validate_in_plane_face(*lens) == [] and area(*lens)[0] == pytest.approx(1 / 3, rel=1e-14)


def test_other_curve_kinds_next_to_an_in_plane_curve_are_sampled_as_before():
    """A bulkhead with an arc, e.g. a manhole: outside the certificate, so validated by sampling as ever, without moments."""
    model, face = bottom(BUMP)
    a, via, b = (model.add_point(*p) for p in ((1., 1., 0.), (.5, 1.2, 0.), (0., 1., 0.)))
    del a, b
    top = model.faces[face].loop[2].edge
    from anygeometry.curves import Arc
    model._edges[top] = replace(model.edges[top], curve=Arc(via))  # noqa: SLF001
    assert problems(model, face) == [] and "only straight edges may trim" in validate_in_plane_face(model, face)[0]
    with pytest.raises(GeometryError, match="only straight and section edges"):
        area(model, face)


def test_the_work_limits_refuse():
    import anygeometry.in_plane_curves as module
    model, face = bottom(BUMP)
    for name, value in (("MAX_NET", 5), ("MAX_FACE_CONTROLS", 5), ("BOXES", 3)):
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(module, name, value)
            assert validate_in_plane_face(model, face), name
    assert validate_in_plane_face(model, face) == []


# ------------------------------------------------------------------ ordinary faces in unusual parametrisations (round 7)


def square_on(curve, start=(0., 0., 0.), end=(1., 0., 0.)):
    return face_model([(end, curve), ((1., 1., 0.), None), ((0., 1., 0.), None), (start, None)])


def flat_patch(knots_u=(0., 0., 1., 1.), size=1.):
    """The plane z = 0 as a NURBS surface with ``x = size * u, y = size * v``."""
    xs = knots_u[1:-1]
    return NurbsSurface(1, 1, knots_u, (0., 0., 1., 1.), tuple(((size * x, 0., 0.), (size * x, size, 0.)) for x in xs))


def test_an_edge_starting_with_zero_speed():
    model, face = square_on(iso(patch([(0., 0., 0.), (0., 0., 0.), (1., 0., 0.)])))           # x = t^2
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1., rel=1e-14)


@pytest.mark.parametrize("kink", [0., .25])
def test_a_short_span_between_two_long_ones(kink):
    row = [(0., 0., 0.), (.5, 0., 0.), (.5 + 2. ** -32, 0., 0.), (1., kink, 0.)]
    curve = iso(patch(row, degree=1, knots=(0., 0., .5, .6, 1., 1.)))
    model, face = square_on(curve, end=(1., kink, 0.))
    assert refused_by_sampling_only(model, face)                           # two samples lie 2**-33 apart


def test_a_curved_pcurve_near_and_across_an_inserted_knot():
    support = flat_patch((0., 0., .5, 1., 1.))
    for middle in (.6, 1.):                                               # hull across u = 0.5; the curve reaches 0.3 and 0.5
        curve = CurveOnSurface(support, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (middle, .5), (0., 1.))))
        model, face = face_model([((0., 1., 0.), curve), ((-1., 1., 0.), None), ((-1., 0., 0.), None), ((0., 0., 0.), None)])
        assert problems(model, face) == []
        assert area(model, face)[0] == pytest.approx(1. + middle / 3, rel=1e-14)
    across = CurveOnSurface(support, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.5, .8), (1., 0.))))
    assert all(len(net) == 5 for net in curve_pieces(across))             # degree 2 * (1 + 1)
    model, face = face_model([((1., 0., 0.), across), ((1., 1., 0.), None), ((0., 1., 0.), None), ((0., 0., 0.), None)])
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1. - 1.6 / 6, rel=1e-14)


def test_a_curved_pcurve_that_avoids_a_real_knot_line_only_by_its_shape():
    bent = NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.),
                        tuple(((x, 0., z), (x, 1., z)) for x, z in ((0., 0.), (.5, 0.), (1., .4))))
    curve = CurveOnSurface(bent, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.6, .5), (0., 1.))))
    model, face = face_model([((0., 1., 0.), curve), ((-1., 1., 0.), None), ((-1., 0., 0.), None), ((0., 0., 0.), None)])
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1.2, rel=1e-14)


def test_an_edge_against_its_pcurves_parameter():
    curve = CurveOnSurface(flat_patch(), NurbsCurve(1, (0., 0., 1., 1.), ((1., 0.), (0., 0.)), domain=(1., 0.)))
    model, face = square_on(curve)
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1., rel=1e-14)


@pytest.mark.parametrize("controls, expected", [
    (((7 / 16, 0.), (10 / 16, .5), (1 / 4, 1.)), 1. + (7 + 10 + 4) / 48),      # touches u = 0.5 at t = 1/3
    (((0., 0.), (1., .5), (0., 1.)), 1. + 1 / 3),                              # touches it at t = 1/2
])
def test_a_curved_pcurve_that_touches_a_real_knot_line(controls, expected):
    bent = NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.),
                        tuple(((x, 0., z), (x, 1., z)) for x, z in ((0., 0.), (.5, 0.), (1., .4))))
    curve = CurveOnSurface(bent, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), controls))
    (x0, _y0), (x1, _y1) = controls[0], controls[-1]
    model, face = face_model([((x1, 1., 0.), curve), ((-1., 1., 0.), None), ((-1., 0., 0.), None), ((x0, 0., 0.), None)])
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(expected, rel=1e-14)


def test_a_curved_pcurve_across_a_real_knot_line():
    """In the plane on both sides, with different polynomials: cut at the exact crossing, or joined at an irrational one."""
    kinked = NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.),
                          tuple(((x, 0., 0.), (x, 1., 0.)) for x in (0., .5, 2.)))
    curve = CurveOnSurface(kinked, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.5, .5), (1., .25))))
    pieces = curve_pieces(curve)
    assert len(pieces) == 2 and pieces[0][-1] == pieces[1][0]
    curve = CurveOnSurface(kinked, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.7, .5), (1., .25))))
    pieces = curve_pieces(curve)
    assert len(pieces) == 2 and tuple(x / pieces[0][-1][3] for x in pieces[0][-1]) == tuple(x / pieces[1][0][3] for x in pieces[1][0])
    model, face = face_model([((2., .25, 0.), curve), ((2., 1., 0.), None), ((0., 1., 0.), None), ((0., 0., 0.), None)])
    t = np.linspace(0., 1., 200001)                               # the area by a fine polygon, with the kink's error
    points = np.array([1.4 * t - .4 * t * t, t - .75 * t * t])
    x, y = np.where(points[0] < .5, points[0], 3 * points[0] - 1), points[1]
    under = float(np.sum((y[1:] + y[:-1]) / 2 * np.diff(x)))
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(2. - under, rel=1e-9)


def test_an_irrational_crossing_next_to_a_rational_root():
    """Round 9: rounding the crossing to the nearby root 1/2 missed the excursion out of the plane beyond it."""
    rows = ((0., 1.), (.5 - 2. ** -40, 1.), (.5, 0.), (1., 0.))
    support = NurbsSurface(1, 1, (0., 0., .5 - 2. ** -40, .5, 1., 1.), (0., 0., 1., 1.), tuple(((u, 0., z), (u, 1., z)) for u, z in rows))
    t = np.polynomial.Polynomial([-.5, 1.])
    u = (.5 + .75 * t * (np.polynomial.Polynomial([-.25 - 2. ** -27, 0., 1.]))).coef      # power basis in t
    b = [float(sum(math.comb(j, i) / math.comb(3, i) * u[i] for i in range(j + 1))) for j in range(4)]
    curve = CurveOnSurface(support, NurbsCurve(3, (0.,) * 4 + (1.,) * 4, tuple(zip(b, (0., 1 / 3, 2 / 3, 1.)))))
    start, end = curve.evaluate(0.), curve.evaluate(1.)
    model, face = face_model([(tuple(end), curve), ((1., 1., 0.), None), ((1., 0., 0.), None), (tuple(start), None)])
    assert validate_in_plane_face(model, face)


def test_a_rational_crossing_with_a_large_denominator():
    """Round 9: the crossing is at 33554432/67108865."""
    support = patch([(0., 0., 0.), (.375, 0., 0.), (1., 0., 0.)], degree=1, knots=(0., 0., .5, 1., 1.))
    curve = CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), LINE, weights=(1., 1. + 2. ** -25)))
    first, second = curve_pieces(curve)                                    # cut on the knot line: x = 0.375, exactly
    assert first[-1][0] == first[-1][3] * Fraction(3, 8) and first[-1] == second[0]
    cut = Fraction(33554432, 67108865)
    for s in (Fraction(1, 3), Fraction(3, 4)):                             # the curve itself, not only its chords
        assert piece_point(first, s) == curve.exact_point(cut * s)
        assert piece_point(second, s) == curve.exact_point(cut + (1 - cut) * s)
    model, face = square_on(curve)
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1., rel=1e-14)


def test_an_inserted_knot_does_not_hide_that_a_real_one_is_only_touched():
    bent = NurbsSurface(1, 1, (0., 0., .375, .5, 1., 1.), (0., 0., 1., 1.),
                        tuple(((x, 0., z), (x, 1., z)) for x, z in ((0., 0.), (.375, 0.), (.5, 0.), (1., .4))))
    curve = CurveOnSurface(bent, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((7 / 16, 0.), (10 / 16, .5), (1 / 4, 1.))))
    model, face = face_model([((.25, 1., 0.), curve), ((-1., 1., 0.), None), ((-1., 0., 0.), None), ((7 / 16, 0., 0.), None)])
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1. + 21 / 48, rel=1e-14)


@pytest.mark.parametrize("rise, valid", [(2. ** -29, False), (.25, True)])
def test_a_joint_gap_may_not_hide_a_crossing_away_from_the_joint(rise, valid):
    """Round 9: the stored line crosses the next edge 0.11 from their joint."""
    model, face = face_model([((1., rise, 0.), iso(patch([(0., -2. ** -32, 0.), (1., rise, 0.)]))), ((2., 1., 0.), None),
                              ((2., -1., 0.), None), ((1., -1., 0.), None), ((1., 0., 0.) if rise < .1 else (1., -.5, 0.), None),
                              ((0., 0., 0.), None)])
    assert (problems(model, face) == []) == valid


def test_a_stored_crossing_near_a_short_edge_is_refused():
    """Round 8: moving the curve's end by 2**-32 erased a crossing with the edge after a short one."""
    e = 2. ** -32
    row = [(-e, 0., 0.)] + [(k * e / 64, 2 * k / 7, 0.) for k in range(1, 7)] + [(1., 2., 0.)]
    ring = [(-1., 2., 0.), (-1., 1., 0.), (0., 1., 0.), (0., 1.2e-9, 0.), (0., 0., 0.)]
    assert problems(*face_model([((1., 2., 0.), iso(patch(row)))] + [(p, None) for p in ring]))


def test_a_small_hole_in_a_large_plate():
    c, h = 50., .5e-5
    hole = [((c + h, c - h, 0.), None), ((c + h, c + h, 0.), None), ((c - h, c + h, 0.), None), ((c - h, c - h, 0.), None)]
    outer = [((100., 0., 0.), iso(patch([(0., 0., 0.), (100., 0., 0.)]))), ((100., 100., 0.), None), ((0., 100., 0.), None),
             ((0., 0., 0.), None)]
    assert problems(*face_model(outer, holes=[hole])) == []


def test_a_face_far_from_the_worlds_origin():
    far = 2. ** 40
    row = [(far + 1., 0., 0.), (far + 1., .5, 0.), (far + 1., 1., 0.)]
    model, face = face_model([((far + 1., 1., 0.), iso(patch(row))), ((far, 1., 0.), None), ((far, 0., 0.), None),
                              ((far + 1., 0., 0.), None)])
    for order in (24, 48):
        value = area(model, face, order, Frame((far, 0., 0.), (1., 0., 0.), (0., 1., 0.)))
        assert value[0] == pytest.approx(1., rel=1e-13)
        assert value == pytest.approx([1., .5, .5, 1 / 3, 1 / 4, 1 / 3], rel=1e-13)


# ------------------------------------------------------------------ holes and moments


def hole_chain(along, *, curved=True):
    chain = [((.75, .5, 0.), (.25, .5, 0.)), ((.5, .75, 0.), (.75, .5, 0.)), ((.25, .5, 0.), (.5, .75, 0.))]
    if not along:
        chain = [(a, b) for b, a in reversed(chain)]
    return [(end, iso(patch([begin, end])) if curved and k == 0 else None) for k, (end, begin) in enumerate(chain)]


@pytest.mark.parametrize("along", [False, True])
def test_a_hole_is_subtracted_whichever_way_it_is_stored(along):
    outer = [((1., 0., 0.), iso(patch([(0., 0., 0.), (.5, -.5, 0.), (1., 0., 0.)]))), ((1., 1., 0.), None),
             ((0., 1., 0.), None), ((0., 0., 0.), None)]
    for chains in (outer, [(end, None) for end, _curve in outer]):         # curves on both loops, or on the hole only
        model, face = face_model(chains, holes=[hole_chain(along)])
        assert problems(model, face) == []
        whole = 1. + (1 / 6 if chains is outer else 0.)
        assert area(model, face)[0] == pytest.approx(whole - 1 / 16, rel=1e-13)


def test_a_hole_outside_or_crossing_is_refused():
    outer = [((1., 0., 0.), iso(patch(BUMP))), ((1., 1., 0.), None), ((0., 1., 0.), None), ((0., 0., 0.), None)]
    outside = [((3., 0., 0.), None), ((3., 1., 0.), None), ((2., 0., 0.), None)]
    assert "not strictly inside" in problems(*face_model(outer, holes=[outside]))[0]
    crossing = [((1.5, .5, 0.), None), ((1.5, .6, 0.), None), ((.8, .5, 0.), None)]
    assert problems(*face_model(outer, holes=[crossing]))


@pytest.mark.parametrize("order", [24, 48])
def test_the_moments_are_exact(order):
    # y from the parabola 2 x (1 - x) / 2 = x - x^2 to 1: area 1 - 1/6, int x = 1/2 - 1/12, int x^2 = 1/3 - 1/20
    model, face = bottom(BUMP)
    values = area(model, face, order)
    assert values[[0, 1, 3]] == pytest.approx([5 / 6, 5 / 12, 1 / 3 - 1 / 20], rel=1e-14)
    assert values[2] == pytest.approx(.5 - .5 * (1 / 3 - 1 / 2 + 1 / 5), rel=1e-14)


@pytest.mark.parametrize("options", [
    dict(weights=(1., 2. ** -19)),                                      # round 5: both orders agreed on a wrong value
    dict(weights=(2. ** -19, 1.)),
])
def test_extreme_weights_do_not_move_a_straight_edge(options):
    model, face = bottom([(0., 0., 0.), (1., 0., 0.)], **options)
    for order in (24, 48):
        assert area(model, face, order) == pytest.approx([1., .5, .5, 1 / 3, 1 / 4, 1 / 3], rel=1e-12)


def test_a_skew_parametrised_straight_edge():
    e = 2. ** -20                                                        # round 6
    model, face = bottom([(x, 0., 0.) for x in (0., e, 2 * e, 3 * e, 4 * e, 1.)], weights=(4., 4., 4., 4., 4., 1.))
    for order in (24, 48):
        assert area(model, face, order) == pytest.approx([1., .5, .5, 1 / 3, 1 / 4, 1 / 3], rel=1e-10)


def test_a_skew_edge_of_composed_degree_fourteen():
    """Round 7: weights within a factor 2, degree 7 x 2; the orders differed by 1.7e-7."""
    e = 2. ** -20
    support = patch([(k * e, 0., 0.) for k in range(7)] + [(1., 0., 0.)], weights=(2.,) * 7 + (1.,))
    for controls in (((0., 0.), (e, 0.), (1., 0.)), ((0., 0.), (.5, 0.), (1., 0.))):
        model, face = square_on(CurveOnSurface(support, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), controls)))
        for order in (24, 48):
            assert area(model, face, order) == pytest.approx([1., .5, .5, 1 / 3, 1 / 4, 1 / 3], rel=1e-12)


def test_a_narrow_span_next_to_a_wide_one():
    """Round 4: the float chart-to-knot map sent quadrature nodes of a narrow span into its neighbour."""
    step = 2. ** -38
    model, face = bottom([(0., 0., 0.), (.25, .5, 0.), (.75, .5, 0.), (1., 0., 0.)], degree=1,
                         knots=(0., 0., 1. - 2 * step, 1. - step, 1., 1.))
    for order in (24, 48):
        assert area(model, face, order)[0] == pytest.approx(1. - .375, rel=1e-13)


def test_shifted_knots_and_a_distorted_plane_frame():
    base = 2. ** 30
    model, face = bottom(BUMP, knots=(base,) * 3 + (base + 1.,) * 3)
    assert area(model, face)[0] == pytest.approx(5 / 6, rel=1e-13)
    far = replace(model.faces[face], surface=Plane((1e9, 0., 0.), (1e12, 0., 0.), (1., 1e-6, 0.)))
    model._faces[face] = far  # noqa: SLF001
    assert refused_by_sampling_only(model, face)                           # in floats the points miss such a plane
    assert area(model, face)[0] == pytest.approx(5 / 6, rel=1e-13)


@pytest.mark.parametrize("depth", [.5, .5 + 2. ** -53, .25, .5 - 2. ** -6, .75, 1. - 2. ** -40])
def test_a_clip_beside_a_knot(depth):
    """Clipped at x < depth by an oblique plane, beside the peak (0.5, 0.25) of the bottom edge, at a knot."""
    model, face = bottom([(0., 0., 0.), (.5, .25, 0.), (1., 0., 0.)], degree=1, knots=(0., 0., .5, 1., 1.))
    frame = Frame((depth, 0., 0.), (0., 1., 0.), (-1., 0., 1.))
    below = depth ** 2 / 4 if depth <= .5 else 1 / 16 + (.25 - (1 - depth) ** 2) / 4
    value = face_moments(model, face, frame, waterplane_fields, 24, clip=True)[0]
    assert value == pytest.approx((depth - below) / math.sqrt(2), rel=1e-13)


def test_two_cuts_that_round_to_one_double(monkeypatch):
    """The clip and a chart level cut the slanted edge at two exact parameters with one double: the
    interval between them is lost, and nothing else."""
    import anygeometry.face_moments as moments
    tiny = 2. ** -58
    corners = [(2., 1., 0.), (2., 0., 0.), (tiny, 0., 0.)]       # longest edge along x: that is the chart's first axis
    curved = face_model([((tiny, 1., 0.), iso(patch([(tiny, k / 4, 0.) for k in range(5)])))] + [(p, None) for p in corners])
    straight = face_model([((tiny, 1., 0.), None)] + [(p, None) for p in corners])
    frame = Frame((.75, 0., 0.), (1., -1., 0.), (1., 1., -2.))            # clip x + y < 0.75
    seen, stored = [], moments._exact_unit_roots                          # noqa: SLF001

    def roots(bernstein):
        if len(bernstein) == 5:
            seen.append((bernstein, stored(bernstein)))
        return stored(bernstein)
    monkeypatch.setattr(moments, "_exact_unit_roots", roots)
    values = [face_moments(*curved, frame, waterplane_fields, order, clip=True) for order in (24, 48)]
    assert all(b[k + 1] - b[k] == b[1] - b[0] for b, _found in seen for k in range(4))        # linear: one exact root each
    cuts = {-bernstein[0] / (bernstein[-1] - bernstein[0]): float(found[0])
            for bernstein, found in seen if found}
    assert len(cuts) > 1 and len(set(cuts.values())) == 1                 # different exact roots, one double
    reference = face_moments(*straight, frame, waterplane_fields, 24, clip=True)
    for value in values:
        assert value == pytest.approx(reference, abs=1e-15)


def test_a_vertex_slightly_off_the_plane_validates_but_has_no_moments():
    model, face = face_model([((1., 0., 0.), iso(patch(BUMP))), ((1., 1., 1e-10), None), ((0., 1., 0.), None),
                              ((0., 0., 0.), None)])
    assert problems(model, face) == []
    with pytest.raises(GeometryError, match="closed to rounding level"):
        area(model, face)


# ------------------------------------------------------------------ whole shells


def box(*, short=0., curved=True, hole=None):
    """The unit box; its four top edges are in-plane curves of the side faces' patches. ``short``: one of them starts
    that much after its vertex. ``hole``: a square bore, its loops on the caps stored ``along`` or against."""
    model = GeometryModel()
    corners = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    low = [model.add_point(x, y, 0.) for x, y in corners]
    high = [model.add_point(x, y, 1.) for x, y in corners]
    down = [model.add_line(low[k], low[(k + 1) % 4]) for k in range(4)]
    up = [model.add_line(low[k], high[k]) for k in range(4)]
    top = []
    for k in range(4):
        (x0, y0), (x1, y1) = corners[k], corners[(k + 1) % 4]
        if k == 0:
            x0 += short
        surface = NurbsSurface(1, 1, (0., 0., 1., 1.), (0., 0., 1., 1.),
                               (((x0, y0, 1.), (x0, y0, 0.)), ((x1, y1, 1.), (x1, y1, 0.))))
        top.append(model.add_curve(high[k], high[(k + 1) % 4], iso(surface)) if curved else
                   model.add_line(high[k], high[(k + 1) % 4]))

    def use(edge, forward=True):
        return OrientedEdge(edge, forward)
    caps = [([use(e) for e in top], Plane((0., 0., 1.), (1., 0., 0.), (0., 1., 0.))),
            ([use(e, False) for e in down[::-1]], Plane((0., 0., 0.), (0., 1., 0.), (1., 0., 0.)))]
    faces = [model.add_face_from_loop(loop, surface=surface) for loop, surface in caps]
    for k in range(4):
        j = (k + 1) % 4
        a, b = np.array(corners[k] + (0.,)), np.array(corners[j] + (0.,))
        faces.append(model.add_face_from_loop([use(down[k]), use(up[j]), use(top[k], False), use(up[k], False)],
                                              surface=Plane(a, b - a, (0., 0., 1.))))
    if hole is None:
        return model, faces
    inner = [(.25, .25), (.75, .25), (.75, .75), (.25, .75)]
    hl, hh = ([model.add_point(x, y, z) for x, y in inner] for z in (0., 1.))
    dl, dh = ([model.add_line(ring[k], ring[(k + 1) % 4]) for k in range(4)] for ring in (hl, hh))
    hu = [model.add_line(hl[k], hh[k]) for k in range(4)]
    for face, ring, with_outer in ((faces[0], dh, True), (faces[1], dl, False)):
        forward = with_outer if hole == "along" else not with_outer
        loop = tuple(use(e, forward) for e in (ring if forward else ring[::-1]))
        with model.transaction():
            model._put_entity("face", replace(model.faces[face], holes=(loop,)))  # noqa: SLF001
    for k in range(4):
        j = (k + 1) % 4
        a, b = np.array(inner[k] + (0.,)), np.array(inner[j] + (0.,))
        faces.append(model.add_face_from_loop([use(hu[k]), use(dh[k]), use(hu[j], False), use(dl[k], False)],
                                              surface=Plane(a, (0., 0., 1.), b - a)))
    return model, faces


HEEL = (.2, .35, 1.)


def test_the_twin_box_has_the_straight_boxes_hydrostatics():
    from anygeometry.hydrostatics import hydrostatics
    from anygeometry.shell_volume import enclosed_volume
    twin, plain = box(), box(curved=False)
    assert enclosed_volume(*twin)["volume"] == pytest.approx(1., rel=1e-14)
    for point, normal in (((.5, .5, .95), HEEL), ((.5, .5, .6), (0., 0., 1.)), ((.5, .5, .8), (-.5, .9, 1.))):
        a, b = (hydrostatics(*shell, point, normal) for shell in (twin, plain))
        for key in ("volume", "waterplane_area", "i_transverse", "i_longitudinal", "i_product"):
            assert a[key] == pytest.approx(b[key], rel=1e-12, abs=1e-13), key
        assert a["buoyancy_centre"] == pytest.approx(b["buoyancy_centre"], abs=1e-12)
        assert a["flotation_centre"] == pytest.approx(b["flotation_centre"], abs=1e-12)


@pytest.mark.parametrize("hole", ["along", "against"])
def test_a_bored_box_with_in_plane_top_edges(hole):
    from anygeometry.hydrostatics import hydrostatics
    from anygeometry.shell_volume import closed_shell, enclosed_volume
    model, faces = box(hole=hole)
    assert not model.validate_topology()
    assert closed_shell(model, faces) == []
    assert enclosed_volume(model, faces)["volume"] == pytest.approx(.75, rel=1e-13)
    assert hydrostatics(model, faces, (0., 0., .5))["volume"] == pytest.approx(.375, rel=1e-13)


def test_a_rounding_gap_at_a_joint_is_closed():
    """Round 6: an edge starting 2**-50 after its vertex gives the values of the box without the gap."""
    from anygeometry.hydrostatics import hydrostatics
    for point, normal in (((0., 0., 1.), (0., 0., 1.)), ((.5, .5, .9), HEEL)):
        gap, plain = (hydrostatics(*shell, point, normal) for shell in (box(short=2. ** -50), box(curved=False)))
        for key in ("volume", "waterplane_area", "i_transverse", "i_longitudinal"):
            assert gap[key] == pytest.approx(plain[key], rel=1e-14, abs=1e-15), key
    # more than rounding: the neighbouring faces, which keep their own data, would no longer match
    with pytest.raises(GeometryError, match="closed to rounding level"):
        hydrostatics(*box(short=2. ** -42), (0., 0., 1.), (0., 0., 1.))


# ------------------------------------------------------------------ the bow


@pytest.fixture(scope="module")
def bows():
    from test_bow_example import _closed_models
    return _closed_models()


def bow_flux(model, face, frame, fields, order=48, clip=True):
    return face_moments(model, face, frame, fields, order, clip)


def test_the_bow_plane_faces_validate(bows):
    from anygeometry.curves import has_in_plane_curves
    (full, full_faces, _edges), (half, faces) = bows
    assert not full.validate_topology() and not half.validate_topology()
    for model, ids in ((full, full_faces[3:]), (half, faces[2:])):
        for face in ids:
            assert has_in_plane_curves(model, model.faces[face])
            assert certified_boundary(model, model.faces[face]).exact


def test_the_bulkhead_and_centreline_areas(bows):
    _full, (half, faces) = bows
    # tilted frames: the area vector is along the faces' normals
    for face, normal, expected in ((faces[2], (1., 0., 0.), 13.75), (faces[3], (0., 1., 0.), 9.307932158514985)):
        frame = Frame((15., 0., 0.), np.cross(normal, (0., 0., 1.)), (0., 0., 1.), normal=normal)
        assert abs(face_moments(half, face, frame, waterplane_fields)[0]) == pytest.approx(expected, rel=1e-14)


def test_the_half_bow_volume_does_not_depend_on_the_frame(bows):
    from anygeometry.face_moments import shell_moments
    from anygeometry.shell_volume import enclosed_volume
    _full, (half, faces) = bows
    volume = enclosed_volume(half, faces)["volume"]
    assert volume == pytest.approx(37.562722895518945, rel=1e-14)          # = int y n_y dA over the bow face alone
    rng = np.random.default_rng(12)
    for _ in range(12):
        frame = Frame((16., 2., 1.), rng.normal(size=3), rng.normal(size=3))
        assert abs(shell_moments(half, faces, frame)[0]) == pytest.approx(volume, rel=1e-13)


@pytest.mark.parametrize("normal", [(.12, 0., 1.), (-.12, 0., 1.), (0., .3, 1.), (0., -.3, 1.), (.1, .3, .94)])
def test_trimmed_and_heeled_hydrostatics(bows, normal):
    """``V(n) + V(-n)`` is the whole (the clipped parts themselves: ``test_clipped_areas_against_dense_polygons``)."""
    from anygeometry.hydrostatics import hydrostatics
    _full, (half, faces) = bows
    point = (17., 2., 1.)
    below = hydrostatics(half, faces, point, normal)
    above = hydrostatics(half, faces, point, tuple(-x for x in normal))
    assert below["volume"] + above["volume"] == pytest.approx(37.562722895518945, rel=1e-13)
    assert below["waterplane_area"] == pytest.approx(above["waterplane_area"], rel=1e-9)


@pytest.mark.parametrize("normal", [(.2, .1, 1.), (-.2, .1, 1.), (.1, .3, .94), (.1, -.3, .94), (1., .5, .2)])
def test_clipped_areas_against_dense_polygons(bows, normal):
    """Independent of the exact pieces: each edge as 4000 chords of its own ``evaluate``, clipped point by point."""
    _full, (half, faces) = bows
    normal = np.array(normal) / np.linalg.norm(normal)
    first = np.cross(normal, (.3, .5, .7))
    frame = Frame((17., 2., 1.), first, np.cross(normal, first))
    for face in faces[2:]:
        points = []
        for item in half.faces[face].loop:
            edge = half.edges[item.edge]
            if isinstance(edge.curve, CurveOnSurface):
                chords = np.array([edge.curve.evaluate(t) for t in np.linspace(0., 1., 4001)])
            else:
                chords = np.array([half.vertices[k].position for k in (edge.start, edge.end)])
            points.extend((chords if item.forward else chords[::-1])[:-1])
        kept = []
        for a, b in zip(points, points[1:] + points[:1]):
            za, zb = ((x - np.array([17., 2., 1.])) @ normal for x in (a, b))
            if za < 0.:
                kept.append(a)
            if (za < 0.) != (zb < 0.):
                kept.append(a + za / (za - zb) * (b - a))
        kept = np.array(kept)
        vector = .5 * np.sum(np.cross(kept, np.roll(kept, -1, axis=0)), axis=0)
        value = face_moments(half, face, frame, waterplane_fields, 48, clip=True)[0]
        assert abs(value) > .01 and value == pytest.approx(vector @ normal, rel=1e-6)


def mirrored(half, faces):
    """The port half: the starboard model with y -> -y (exact), built afresh."""
    flip = np.array([1., -1., 1.])
    model = GeometryModel()
    points = {i: model.add_point(*(flip * v.position)) for i, v in half.vertices.items()}
    supports, edges = {}, {}

    def surface(s):
        if isinstance(s, Plane):
            return Plane(flip * s.origin, flip * s.u_vector, flip * s.v_vector)
        key = id(s)
        if key not in supports:
            net = tuple(tuple((x, -y, z) for x, y, z in row) for row in s.controls)
            supports[key] = NurbsSurface(s.degree_u, s.degree_v, s.knots_u, s.knots_v, net, s.weights, s.u_range, s.v_range)
        return supports[key]
    from anygeometry.support_curves import PlaneNurbsCurve
    for i, edge in half.edges.items():
        curve, start, end = edge.curve, points[edge.start], points[edge.end]
        if isinstance(curve, CurveOnSurface):
            edges[i] = model.add_curve(start, end, CurveOnSurface(surface(curve.support), curve.pcurve))
        elif isinstance(curve, PlaneNurbsCurve):
            cut = PlaneNurbsCurve.from_plane(Plane((0., 0., 2.5), (1., 0., 0.), (0., 1., 0.)), surface(curve.surface), 0)
            if np.linalg.norm(cut.evaluate(0.) - flip * half.vertices[edge.start].position) > 1e-6:
                cut = cut.subcurve(1., 0.)
            edges[i] = model.add_curve(start, end, cut)
        else:
            edges[i] = model.add_line(start, end)
    made = [model.add_face_from_loop([OrientedEdge(edges[u.edge], u.forward) for u in half.faces[f].loop],
                                     surface=surface(half.faces[f].surface)) for f in faces]
    return model, made


def test_the_port_half_mirrors_the_starboard_half(bows):
    from anygeometry.hydrostatics import hydrostatics
    _full, (half, faces) = bows
    port, port_faces = mirrored(half, faces)
    for heel in (-.4, .25):
        a = hydrostatics(half, faces, (17., 2., 1.), (.05, heel, 1.))
        b = hydrostatics(port, port_faces, (17., -2., 1.), (.05, -heel, 1.))
        assert a["volume"] == pytest.approx(b["volume"], rel=1e-10)
        assert a["buoyancy_centre"] * np.array([1., -1., 1.]) == pytest.approx(b["buoyancy_centre"], rel=1e-10)


def test_a_rotated_bow_validates_and_round_trips_but_has_no_moments():
    from anygeometry import from_dict, to_dict
    c, s = math.cos(.2), math.sin(.2)
    turn = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    row = [turn @ np.array(p) for p in ((3., 0., 0.), (3., 1., .5), (3., 2., 0.), (3., 2.5, 1.))]
    surface = patch(row, rise=turn @ np.array([1., .2, 0.]))
    plane = Plane(turn @ np.array([3., 0., 0.]), turn @ np.array([0., 1., 0.]), (0., 0., 1.))
    model = GeometryModel()
    a, b, top = (model.add_point(*p) for p in (row[0], row[-1], turn @ np.array([3., 0., 1.])))
    face = model.add_face([model.add_curve(a, b, iso(surface)), model.add_line(b, top), model.add_line(top, a)],
                          surface=plane)
    assert not model.validate_topology() and not certified_boundary(model, model.faces[face]).exact
    document = to_dict(model)
    assert to_dict(from_dict(document)) == document
    with pytest.raises(GeometryError, match="exactly in the plane"):
        area(model, face)


def test_the_half_bow_still_does_not_audit_clean(bows):
    """Validated is not audited: bow x bulkhead and bow x centreline need response 4."""
    _full, (half, _faces) = bows
    assert not half.strict_audit().clean


def coplanar_pair(height):
    """Two coplanar plates: a lower one whose top edge has a narrow spike of ``height`` between the audit's
    samples, and an upper one from y = 0.1 on, 0.1 clear of the rest of the edge."""
    options = spike(height)
    lower = [((0., 0., 0.), iso(patch(options["row"], degree=1, knots=options["knots"]), ((1., 0.), (0., 0.)))),
             ((0., -1., 0.), None), ((1., -1., 0.), None), ((1., 0., 0.), None)]
    model, face = face_model(lower)
    upper = [model.add_point(*p) for p in ((0., .1, 0.), (1., .1, 0.), (1., 1., 0.), (0., 1., 0.))]
    other = model.add_face([model.add_line(upper[k], upper[(k + 1) % 4]) for k in range(4)], surface=FLAT)
    return model, face, other


@pytest.mark.parametrize("height, clear", [(.05, True), (.5, False)])
def test_a_spike_into_a_coplanar_plate_is_not_audited_clean(height, clear):
    model, face, other = coplanar_pair(height)
    assert not model.validate_topology()
    assert audit_flags(model, face, other) != clear


def audit_flags(model, face, other):
    """Whether the pair is flagged for the planned reason (the audit also turns unexpected errors into issues)."""
    found = [issue for issue in model.strict_audit().issues
             if {("face", face), ("face", other)} <= {(e.kind, e.id) for e in issue.entities}]
    assert all("coplanar_in_plane_curve_trim" in repr(issue) for issue in found), found
    return bool(found)


@pytest.mark.parametrize("plane", [Plane((0., 0., 0.), (1., 0., 0.), (0., 1e-10, 0.)),
                                   Plane((2. ** 54, 0., 0.), (1., 0., 0.), (0., 1., 0.)),
                                   Plane((0., 0., 0.), (1., 3., 0.), (7 * 2. ** 100, 21 * 2. ** 100 + 2. ** 60, 0.))])
def test_a_coplanar_overlap_is_not_cleared_by_an_unusual_frame(plane):
    """Rounds 7 and 8: a tolerance wider than the faces, and an origin that rounds them away."""
    model, face = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (1., 0., 0.)]))), ((1., 1., 0.), None), ((0., 1., 0.), None),
                              ((0., 0., 0.), None)], plane)
    inner = [model.add_point(*p) for p in ((.25, .25, 0.), (.75, .25, 0.), (.75, .75, 0.), (.25, .75, 0.))]
    other = model.add_face([model.add_line(inner[k], inner[(k + 1) % 4]) for k in range(4)], surface=FLAT)
    assert audit_flags(model, face, other)


def test_a_coplanar_arc_between_the_audits_samples_is_not_cleared():
    model, face = face_model([((.5, 0., 0.), iso(patch([(-.5, 0., 0.), (.5, 0., 0.)]))), ((.5, .5, 0.), None),
                              ((-.5, .5, 0.), None), ((-.5, 0., 0.), None)])
    a, via, b, low = (model.add_point(*p) for p in ((math.sin(-.6), math.cos(-.6) - .9999, 0.), (0., 1. - .9999, 0.),
                                                     (math.sin(1.4), math.cos(1.4) - .9999, 0.), (.2, -.8, 0.)))
    other = model.add_face([model.add_arc(a, via, b), model.add_line(b, low), model.add_line(low, a)], surface=FLAT)
    assert not model.validate_topology() and audit_flags(model, face, other)


# ------------------------------------------------------------------ review round 10


def round_nine_skew_pair():
    plane = Plane((0., 0., 0.), (1., 3., 0.), (7 * 2. ** 100, 21 * 2. ** 100, 1.))
    at = lambda s, h: (s, 3. * s, h)                                                        # noqa: E731
    model, face = face_model([(at(1., 0.), iso(patch([at(0., 0.), at(1., 0.)], rise=(3., -1., 0.)))), (at(1., 1.), None),
                              (at(0., 1.), None), (at(0., 0.), None)], plane)
    inner = [model.add_point(*at(*p)) for p in ((.25, .25), (.75, .25), (.75, .75), (.25, .75))]
    return model, face, model.add_face([model.add_line(inner[k], inner[(k + 1) % 4]) for k in range(4)], surface=plane)


def test_a_contained_plate_is_flagged_with_nearly_parallel_plane_vectors():
    model, face, other = round_nine_skew_pair()
    assert refused_by_sampling_only(model, face) and audit_flags(model, face, other)


@pytest.mark.parametrize("top, clear", [(2. ** -31, False), (0., True), (-.1, True)])
def test_a_long_thin_coplanar_overlap_is_not_cleared(top, clear):
    """The overlap is narrower than the length tolerance, but its area is above the area tolerance. (The curve is the far
    edge: the audit of a curve and a line along it takes minutes, on main too.)"""
    plane = Plane((0., 0., 0.), (1., 1., 0.), (-1., 1., 0.))
    model, face = face_model([((0., 1., 0.), iso(patch([(1., 1., 0.), (0., 1., 0.)]))), ((0., 0., 0.), None), ((1., 0., 0.), None),
                              ((1., 1., 0.), None)], plane)
    low = [model.add_point(*p) for p in ((.25, -.5, 0.), (.75, -.5, 0.), (.75, top, 0.), (.25, top, 0.))]
    other = model.add_face([model.add_line(low[k], low[(k + 1) % 4]) for k in range(4)], surface=plane)
    assert not model.validate_topology() and audit_flags(model, face, other) != clear


@pytest.mark.parametrize("gap", [5e-10, 9.7e-10])
def test_an_end_gap_below_the_tolerance_validates(gap):
    model, face = face_model([((1., 0., 0.), iso(patch([(gap, 0., 0.), (1., 0., 0.)]))), ((1., 1., 0.), None), ((0., 1., 0.), None),
                              ((0., 0., 0.), None)])
    assert problems(model, face) == []


@pytest.mark.parametrize("knot, weight", [(.5 + 2. ** -52, 1. + 2. ** -52), (.5, 1. + 2. ** -52), (1 / 3, 1.7)])
def test_a_rational_crossing_with_any_denominator(knot, weight):
    support = patch([(0., 0., 0.), (.375, 0., 0.), (1., 0., 0.)], degree=1, knots=(0., 0., knot, 1., 1.))
    curve = CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), LINE, weights=(1., weight)))
    first, second = curve_pieces(curve)                                    # cut on the knot line, or 2**-50 from it
    assert abs(first[-1][0] / first[-1][3] - Fraction(3, 8)) <= Fraction(1, 2 ** 50)
    assert first[-1][0] / first[-1][3] == second[0][0] / second[0][3]
    cut = Fraction(knot) / (Fraction(weight) * (1 - Fraction(knot)) + Fraction(knot))
    for s in (Fraction(1, 3), Fraction(3, 4)):                             # the curve itself, not only its chords
        assert abs(piece_point(first, s)[0] - curve.exact_point(cut * s)[0]) <= Fraction(1, 2 ** 49)
        assert abs(piece_point(second, s)[0] - curve.exact_point(cut + (1 - cut) * s)[0]) <= Fraction(1, 2 ** 49)
    model, face = square_on(curve)
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1., rel=1e-14)


def test_a_knot_that_changes_the_surface_away_from_the_trim():
    u, v = (0., .375, 1.), (0., .75, 1.)
    support = NurbsSurface(1, 1, (0., 0., .375, 1., 1.), (0., 0., .75, 1., 1.),
                           tuple(tuple((a, b, 1. if (a, b) == (.375, 1.) else 0.) for b in v) for a in u))
    curve = CurveOnSurface(support, NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0.), (.125, 1.), (1., .5))))
    model, face = face_model([((1., .5, 0.), curve), ((1., 1., 0.), None), ((0., 1., 0.), None), ((0., 0., 0.), None)])
    # below the parabola x = t/4 + 3 t^2/4, y = 2 t - 3 t^2/2: integral of y dx = 1/2 + ... (exact, by fractions)
    from fractions import Fraction as Q
    x, y = (Q(1, 4), Q(3, 4)), (Q(2), Q(-3, 2))
    under = sum(y[i] * (j + 1) * x[j] / (i + j + 2) for i in range(2) for j in range(2))
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(float(1 - under), rel=1e-14)


@pytest.mark.parametrize("spans", [64, 128, 300])
@pytest.mark.parametrize("curved", [True, False])
def test_many_inserted_knots(spans, curved):
    row = [(k / spans, 0., 0.) for k in range(spans + 1)]
    support = patch(row, degree=1, knots=(0.,) + tuple(k / spans for k in range(spans + 1)) + (1.,))
    curve = CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), LINE, weights=(1., 2.) if curved else None))
    model, face = square_on(curve)
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1., rel=1e-13)


def test_coordinates_whose_squares_overflow_refuse_typed():
    stretch = ((1., 0., 0., 0.), (0., 1e155, 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    model, face = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (.5, 1., 0.), (1., 0., 0.)]), transform=stretch)), ((1., -1., 0.), None),
                              ((0., -1., 0.), None), ((0., 0., 0.), None)])
    assert validate_in_plane_face(model, face)


@pytest.mark.parametrize("corner", [(-.28, .1), (.05, .3), (.3, .3)])
def test_an_end_gap_does_not_disturb_the_corners_of_other_edges(corner):
    """The gap is at one end of the curve; the sharp corner far from it is between two straight edges."""
    model, face = face_model([((3., 0., 0.), iso(patch([(0., 9e-10, 0.), (3., 0., 0.)]))), ((2.9, .3, 0.), None),
                              ((*corner, 0.), None), ((0., 0., 0.), None)])
    assert problems(model, face) == []


@pytest.mark.parametrize("p, k", [(3, 5), (7, 3)])
def test_a_composed_edge_of_high_degree(p, k):
    grid = [i / p for i in range(p + 1)]
    knots = (0.,) * (p + 1) + (1.,) * (p + 1)
    support = NurbsSurface(p, p, knots, knots, tuple(tuple((a, b, 0.) for b in grid) for a in grid))
    controls = tuple((i / k, .3 * (i / k) * (1 - i / k)) for i in range(k + 1))
    model, face = square_on(CurveOnSurface(support, NurbsCurve(k, (0.,) * (k + 1) + (1.,) * (k + 1), controls)))
    expected = 1. - .3 * (k - 1) / k / 6                          # controls of .3 (k - 1) / k * x (1 - x)
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(expected, rel=1e-13)


def test_a_support_with_many_controls():
    knots = (0.,) + tuple(k / 129 for k in range(130)) + (1.,)
    support = NurbsSurface(1, 1, knots, knots, tuple(tuple((a / 129, 0., b / 129) for b in range(130)) for a in range(130)))
    model, face = square_on(iso(support))
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(1., rel=1e-13)


# ------------------------------------------------------------------ a face in, above or below the clip plane


def tilted_square(origin, u, v, lift=(1., 1.)):
    """The unit square lifted to ``z = lift . (x, y)``, its first edge an in-plane curve."""
    at = lambda x, y: (x, y, lift[0] * x + lift[1] * y)                                     # noqa: E731
    return face_model([(at(1., 0.), iso(patch([at(0., 0.), at(1., 0.)], rise=(0., 1., -3.)))), (at(1., 1.), None),
                       (at(0., 1.), None), (at(0., 0.), None)], Plane(origin, u, v))


@pytest.mark.parametrize("origin, u, v", [((0., 0., 0.), (1., 0., 1.), (0., 1., 1.)), ((0., 256., 256.), (1., 0., 1.), (0., 1., 1.)),
                                          ((28., -58., -30.), (-7., -9., -16.), (9., -1., 8.))])
@pytest.mark.parametrize("depth, wet", [(0., 0.), (-2. ** -54, 0.), (-1e-3, 0.), (1e-3, 1.), (2. ** -30, 1.)])
def test_a_face_parallel_to_the_clip_plane_is_wholly_dry_or_wet(origin, u, v, depth, wet):
    from anygeometry.hydrostatics import waterplane_frame
    model, face = tilted_square(origin, u, v)
    assert problems(model, face) == []
    n = np.array([-1., -1., 1.]) / math.sqrt(3.)
    for order in (24, 48):
        value = face_moments(model, face, waterplane_frame((0., 0., depth), n), waterplane_fields, order, True)
        assert abs(value[0]) == pytest.approx(wet * math.sqrt(3.), rel=1e-12, abs=1e-300)


@pytest.mark.parametrize("shift", [2. ** 20, 2. ** 30])
def test_a_shallow_wet_face_stays_wet_wherever_the_clip_plane_has_its_origin(shift):
    model, face = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (1., 0., 0.)]))), ((1., 1., 0.), None), ((0., 1., 0.), None),
                              ((0., 0., 0.), None)])
    frame = Frame.world((shift, -shift, 2. ** -20))
    assert abs(face_moments(model, face, frame, waterplane_fields, 24, True)[0]) == pytest.approx(1., rel=1e-14)


@pytest.mark.parametrize("normal", [(0., 0., 1.), (0., 0., -1.)])
@pytest.mark.parametrize("aside", [0., .3])
def test_a_box_that_touches_the_waterplane_with_its_in_plane_face(normal, aside):
    """The curved top lies in the waterplane: as for the plain box, wholly wet (with the top as waterplane) or wholly dry."""
    from anygeometry.hydrostatics import hydrostatics
    model, faces = box()
    state = hydrostatics(model, faces, (.5 + aside, .5, 1.), normal)
    plain = hydrostatics(*box(curved=False), (.5 + aside, .5, 1.), normal)
    for key in ("volume", "waterplane_area"):
        assert state[key] == pytest.approx(1. if normal[2] > 0 else 0., abs=1e-14)
        assert state[key] == pytest.approx(plain[key], abs=1e-14)


# ------------------------------------------------------------------ review round 11


def test_a_stored_curve_that_folds_over_itself_is_refused_although_its_moved_end_unfolds_it():
    eps = 2. ** -31                                                        # both ends within the length tolerance of their vertices
    fold = iso(patch([(eps, 0., 0.), (0., 19 / 16, 0.), (0., 6 / 16, 0.), (eps, 9 / 16, 0.)]))
    assert np.allclose(fold.evaluate(.25), fold.evaluate(.75), rtol=0, atol=1e-16)            # meets itself 0.56 from either end
    model, face = face_model([((eps, 9 / 16, 0.), fold), ((1., 9 / 16, 0.), None), ((1., -1., 0.), None), ((0., -1., 0.), None),
                              ((0., 0., 0.), None)])
    assert any("not certified simple" in problem for problem in problems(model, face))


def uneven(knot, weight, controls, v_knots=(0., 0., 1., 1.)):
    """A curved pcurve on a flat patch whose first row weighs ``weight``: composed control weights can be zero or negative,
    although the weight function is positive everywhere."""
    rows = tuple(tuple((x, y, 0.) for y in sorted(set(v_knots))) for x in (0., knot, 1.))
    support = NurbsSurface(1, 1, (0., 0., knot, 1., 1.), v_knots, rows,
                           tuple((w,) * len(rows[0]) for w in (weight, 1., 1.)))
    return CurveOnSurface(support, NurbsCurve(2, (0.,) * 3 + (1.,) * 3, controls))


@pytest.mark.parametrize("knot, weight, controls, v_knots", [
    (43 / 64, 44., ((.5, 1.), (1., .5), (0., 2. ** -100)), (0., 0., .5, 1., 1.)),            # weight exactly zero, at a crossing
    (.46, 60., ((0., 0.), (.9, .5), (0., 1.)), (0., 0., 1., 1.))])                             # a negative one
def test_nonpositive_control_weights_of_a_positive_weight_function(knot, weight, controls, v_knots):
    curve = uneven(knot, weight, controls, v_knots)
    assert all(h[3] > 0 for net in curve_pieces(curve) for h in net)
    start, end = (tuple(curve.evaluate(t)) for t in (0., 1.))
    model, face = face_model([(end, curve), ((-1., end[1], 0.), None), ((-1., start[1], 0.), None), (start, None)])
    assert problems(model, face) == []
    t = np.linspace(0., 1., 20001)
    x, y = np.array([curve.evaluate(value)[:2] for value in t]).T
    dense = abs(float(np.sum((x[1:] + x[:-1]) / 2 * np.diff(y)))) + abs(end[1] - start[1])
    assert abs(area(model, face)[0]) == pytest.approx(dense, rel=1e-6)


def test_a_clip_plane_given_by_a_far_point_is_the_same_plane():
    """The same plane, 2**-14 above the face, from a point at the face and one 2**40 away along the plane: there the
    rounding of a unit normal is worth more than that depth, so the caller's own normal decides."""
    from anygeometry.hydrostatics import waterplane_frame
    model, face = tilted_square((0., 0., 0.), (1., 0., 1.), (0., 1., 1.))
    wet, far = (waterplane_frame((shift, -shift, 2. ** -14), (-1., -1., 1.)) for shift in (0., 2. ** 40))
    for frame in (wet, far):
        assert abs(face_moments(model, face, frame, waterplane_fields, 24, True)[0]) == pytest.approx(math.sqrt(3.), rel=1e-12)


# ------------------------------------------------------------------ review round 12


@pytest.mark.parametrize("steps", [0, 1, 2, 5, -1, -2])
@pytest.mark.parametrize("normal", [(0., 0., 1.), (0., 0., 3e-7)])
def test_a_box_submerged_by_the_last_places_has_no_waterplane(steps, normal):
    from anygeometry.hydrostatics import hydrostatics
    state = hydrostatics(*box(), (.5, .5, 1. + steps * 2. ** -52), normal)
    assert state["volume"] == pytest.approx(1., abs=1e-14)
    assert state["waterplane_area"] == pytest.approx(1. if steps <= 0 else 0., abs=1e-14)


@pytest.mark.parametrize("along", [0., 2. ** 30, 2. ** 48])
def test_a_clipped_area_does_not_depend_on_where_the_clip_plane_is_given(along):
    from anygeometry.hydrostatics import waterplane_frame
    model, face = bottom([(0., 0., 0.), (1., 0., 0.)])
    frame = waterplane_frame((along, -along, .05), (1., 1., 1.))
    exact = (Fraction(.05) ** 2) / 2                                       # x + y < 0.05 on z = 0
    for order in (24, 48):
        value = face_moments(model, face, frame, waterplane_fields, order, True)[0]
        assert value == pytest.approx(float(exact) / math.sqrt(3.), rel=1e-13)


def test_a_shift_of_the_waterplane_is_exact_too():
    from anygeometry.hydrostatics import hydrostatics
    for shift, waterplane in ((0., 1.), (2. ** -60, 0.), (-2. ** -60, 1.)):
        assert hydrostatics(*box(), (.5, .5, 1.), shift=shift)["waterplane_area"] == pytest.approx(waterplane, abs=1e-14)


def test_a_stored_curve_that_retraces_itself_midway_is_refused():
    """The fold is shorter than the length tolerance, but half a metre from either end."""
    d, gap = 6 * 2. ** -26, 2. ** -31
    heights = (3 * d, 1. + d, -d, 1. - 3 * d)
    curve = iso(patch([(0., y, 0.) for y in heights]))
    a, b = (-gap, heights[0], 0.), (0., heights[-1], 0.)
    model, face = face_model([(b, curve), ((-1., b[1], 0.), None), ((-1., a[1], 0.), None), (a, None)])
    assert any("not certified" in problem for problem in problems(model, face))


def test_stored_edges_may_cross_only_near_their_joint():
    """Within the length tolerance (1e-9) plus twice the end's gap; at this slope they cross four gaps from the vertex."""
    for gap, accepted in ((.55e-9, False), (.45e-9, True)):
        curve = iso(patch([(0., -gap, 0.), (1., .25, 0.)]))
        model, face = face_model([((1., .25, 0.), curve), ((1., 0., 0.), None), ((0., 0., 0.), None)])
        assert (problems(model, face) == []) is accepted


def test_the_distance_from_a_joint_is_measured_in_space_not_in_its_projection():
    """The same crossing on a plane at 45 degrees, where two of the three coordinates show 1/sqrt(2) of a length."""
    at = lambda x, y: (x / math.sqrt(2.), y, x / math.sqrt(2.))                               # noqa: E731
    for gap, accepted in ((.55e-9, False), (.45e-9, True)):
        curve = iso(patch([at(0., -gap), at(1., .25)], rise=(-1., 0., 1.)))
        model, face = face_model([(at(1., .25), curve), (at(1., 0.), None), (at(0., 0.), None)],
                                 Plane((0., 0., 0.), (1., 0., 1.), (0., 1., 0.)))
        assert (problems(model, face) == []) is accepted


def test_a_corner_that_tapers_to_a_tangent():
    parabola = [(0., 0., 0.), (.5, 0., 0.), (1., 1., 0.)]                    # y = x**2
    model, face = face_model([((1., 1., 0.), iso(patch(parabola))), ((1., 0., 0.), None), ((0., 0., 0.), None)])
    assert problems(model, face) == [] and abs(area(model, face)[0]) == pytest.approx(1 / 3, rel=1e-14)
    # two curves on either side of their common tangent
    below = [(1., -1., 0.), (.5, 0., 0.), (0., 0., 0.)]
    model, face = face_model([((1., 1., 0.), iso(patch(parabola))), ((1., -1., 0.), None), ((0., 0., 0.), iso(patch(below)))])
    assert problems(model, face) == [] and abs(area(model, face)[0]) == pytest.approx(2 / 3, rel=1e-14)
    # and one that crosses its tangent, or runs back along it
    for row in ([(0., 0., 0.), (.5, 0., 0.), (.7, .3, 0.), (1., -.2, 0.)], [(0., 0., 0.), (.5, 0., 0.), (1., 0., 0.)]):
        model, face = face_model([(row[-1], iso(patch(row))), ((1., -1., 0.), None), ((2., -1., 0.), None), ((2., 0., 0.), None),
                                  ((0., 0., 0.), None)])
        assert problems(model, face) != []


def weighted_edge(weight, holes=()):
    """An edge with y = t and x between 0 and 1/4 on a flat patch whose last row weighs ``weight``."""
    rows = tuple(((x, 0., 0.), (x, 1., 0.)) for x in (-1., 0., 1.))
    support = NurbsSurface(1, 1, (0., 0., .5, 1., 1.), (0., 0., 1., 1.), rows, ((1., 1.), (1., 1.), (weight, weight)))
    curve = CurveOnSurface(support, NurbsCurve(2, (0.,) * 3 + (1.,) * 3, ((.625, 0.), (.25, .5), (1., 1.))))
    a, b = (tuple(curve.evaluate(t)) for t in (0., 1.))
    return face_model([(b, curve), ((-1., 1., 0.), None), ((-1., 0., 0.), None), (a, None)], holes=holes)


@pytest.mark.parametrize("weight", [9. - 2. ** -45, 9., 524289., 1e6])
def test_uneven_weights_do_not_blow_up_the_control_points(weight):
    from anygeometry.in_plane_curves import chart_box
    hole = [((x, y, 0.), None) for x, y in ((-.25, .25), (-.25, .75), (-.75, .75), (-.75, .25))]
    model, face = weighted_edge(weight, (hole,))
    assert max(abs(x) for ends in chart_box(model, model.faces[face], FLAT) for x in ends) < 20
    assert problems(model, face) == []


def test_a_light_far_control_point_does_not_widen_the_audits_rounding():
    row = [(20., 1., 0.), (10., 1e6, 0.), (0., 1., 0.)]
    model, face = face_model([(row[-1], iso(patch(row, weights=(1., 2. ** -19, 1.)))), ((0., 0., 0.), None),
                              ((20., 0., 0.), None), (row[0], None)])
    ids = [model.add_point(x, y, 0.) for x, y in ((.1, -1.), (19.9, -1.), (19.9, 1e-10), (.1, 1e-10))]
    other = model.add_face([model.add_line(ids[k], ids[(k + 1) % 4]) for k in range(4)], surface=FLAT)
    assert not model.validate_topology() and audit_flags(model, face, other)


def test_the_audit_clears_a_plate_beside_a_bulkhead_with_a_manhole():
    from anygeometry.curves import Arc
    ring = [((.6, .5, 0.), None), ((.5, .6, 0.), None), ((.4, .5, 0.), None), ((.5, .4, 0.), None)]
    model, face = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (1., 0., 0.)]))), ((1., 1., 0.), None), ((0., 1., 0.), None),
                              ((0., 0., 0.), None)], holes=[ring[::-1]])
    for item in model.faces[face].holes[0]:
        edge = model.edges[item.edge]
        middle = model.vertices[edge.start].position + model.vertices[edge.end].position - np.array([.5, .5, 0.])
        middle = np.array([.5, .5, 0.]) + (middle - np.array([.5, .5, 0.])) * (.1 / np.linalg.norm(middle - np.array([.5, .5, 0.])))
        model._edges[item.edge] = replace(edge, curve=Arc(model.add_point(*middle)))  # noqa: SLF001
    assert model.validate_topology() == ()
    for left, flagged in ((1., False), (.9, True)):
        ids = [model.add_point(x, y, 0.) for x, y in ((left, .1), (2., .1), (2., .9), (left, .9))]
        other = model.add_face([model.add_line(ids[k], ids[(k + 1) % 4]) for k in range(4)], surface=FLAT)
        assert bool(audit_flags(model, face, other)) is flagged


def test_a_plane_with_an_extreme_origin_is_a_typed_refusal():
    model, face = bottom([(0., 0., 0.), (1., 0., 0.)])
    model._faces[face] = replace(model.faces[face], surface=Plane((1.7e308, 1.7e308, 0.), (1., -2., 0.), (0., 0., 1.)))
    assert problems(model, face) != []
    with pytest.raises(GeometryError):
        area(model, face)


# ------------------------------------------------------------------ review round 13


@pytest.mark.parametrize("d, gap", [(6 * 2. ** -8, 2. ** -53), (2. ** -52, 0.)])
def test_a_retrace_is_not_hidden_by_an_end_moved_by_rounding(d, gap):
    ys = (3 * d, 1. + d, -d, 1. - 3 * d)                                   # through (0, 1/2) three times
    curve = iso(patch([(0., y, 0.) for y in ys]))
    start = -6 * d if gap == 0. else ys[0]
    model, face = face_model([((0., ys[-1], 0.), curve), ((-1., ys[-1], 0.), None), ((-1., start, 0.), None), ((-gap, start, 0.), None)])
    assert any("not certified" in problem for problem in problems(model, face))


def on_slope(x, y):
    return x, y, y                                                          # an isometry in x, a stretch by sqrt(2) in y


def test_lengths_on_a_tilted_plate_are_lengths_in_space():
    """Clearance of a hole and distance of a crossing from its joint, both 1.13 to 1.3 times the tolerance or so in space
    but not in a projection."""
    from anygeometry.tolerance import TolerancePolicy
    plane = Plane((0., 0., 0.), (1., 0., 0.), (0., 1., 1.))
    corners = [on_slope(*p) for p in ((1., 0.), (1., 1.), (0., 1.), (0., 0.))]
    for gap, valid in ((.0008, True), (.0006, False)):                      # 1.13 mm and 0.85 mm for a tolerance of 1 mm
        hole = [(on_slope(*p), None) for p in ((.2, gap), (.2, .6), (.8, .6), (.8, gap))]
        model, face = face_model([(corners[0], iso(patch([corners[3], corners[0]]))), *((c, None) for c in corners[1:])], plane,
                                 holes=(hole,))
        model._tolerance = TolerancePolicy(length=.001)
        assert (problems(model, face) == []) is valid
    g = 2. ** -32
    curve = iso(patch([on_slope(0., -g), on_slope(1., .18)]))               # crosses y = 0 at x = 1.29e-9
    model, face = face_model([(on_slope(1., .18), curve), (corners[0], None), (corners[3], None)], plane)
    assert problems(model, face) == []


@pytest.mark.parametrize("slope", [0., .25])
def test_a_straight_edge_that_pauses_between_dyadic_parameters(slope):
    """x = ((3 t - 1)**3 + 1) / 8 stops for an instant at t = 1/3 and goes on: strictly monotone, though no halving shows it."""
    row = [(x / 8, slope * x / 8, 0.) for x in (0., 3., -3., 9.)]
    end = row[-1]
    model, face = face_model([(end, iso(patch(row))), ((end[0], 1., 0.), None), ((0., 1., 0.), None),
                              ((0., 0., 0.), None)])
    expected = end[0] * (1. - end[1] / 2)
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(expected, rel=1e-13)


def test_a_curve_that_turns_back_between_dyadic_parameters_is_refused():
    row = [(x, 0., 0.) for x in (1., -1., 2., 4.)]                          # x has a minimum inside: a straight edge run over twice
    model, face = face_model([(row[-1], iso(patch(row))), ((4., 1., 0.), None), ((1., 1., 0.), None), (row[0], None)])
    assert any("stop or turn back" in problem for problem in problems(model, face))


def test_a_curve_that_touches_the_surface_residual_between_dyadic_parameters():
    residual = 2. ** -26
    for factor, valid in ((1., True), (1. + 2. ** -40, False)):
        model, face = bottom([(0., 0., 0.), (.25, 0., 9 * residual / 4 * factor), (.75, 0., 0.), (1., 0., 0.)])     # its height peaks at t = 1/3
        model.set_document_settings(tolerance=replace(model.tolerance, surface_residual=residual))
        assert (problems(model, face) == []) is valid


def test_the_knot_line_limit_counts_knot_lines():
    grid = [0., *(k / 2048 for k in range(1, 514)), 1.]                     # 513 lines, each crossed twice
    curve = CurveOnSurface(flat_patch((0., *grid, 1.)), NurbsCurve(2, (0.,) * 3 + (1.,) * 3, ((0., 0.), (1., .5), (0., 1.))))
    model, face = face_model([((0., 1., 0.), curve), ((-1., 1., 0.), None), ((-1., 0., 0.), None), ((0., 0., 0.), None)])
    assert problems(model, face) == [] and area(model, face)[0] == pytest.approx(4 / 3, rel=1e-12)


def test_control_points_beyond_binary64_are_bounded_exactly():
    from anygeometry.in_plane_curves import chart_box
    stretch = ((1e308, 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    model, face = face_model([((0., 1., 0.), iso(patch([(0., 0., 0.), (2.5, .5, 0.), (0., 1., 0.)]), transform=stretch)),
                              ((-1., 1., 0.), None), ((-1., 0., 0.), None), ((0., 0., 0.), None)])
    assert problems(model, face) != []
    (low, high), _across = chart_box(model, model.faces[face], FLAT)
    assert low == -1 and high == Fraction(5, 2) * Fraction(1e308)                  # above the largest binary64


def test_a_long_overlap_above_a_tight_area_tolerance_is_not_cleared():
    from anygeometry.tolerance import TolerancePolicy
    long, width = 1000., 2e-12
    model, face = face_model([((long, 0., 0.), iso(patch([(0., 0., 0.), (long, 0., 0.)]))), ((long, 2., 0.), None), ((0., 2., 0.), None),
                              ((0., 0., 0.), None)])
    model._tolerance = TolerancePolicy(relative_area=1e-18)
    ids = [model.add_point(x, y, 0.) for x, y in ((.1, -1.), (long - .1, -1.), (long - .1, width), (.1, width))]
    other = model.add_face([model.add_line(ids[k], ids[(k + 1) % 4]) for k in range(4)], surface=FLAT)
    # the pair alone: the whole audit takes minutes on an edge that runs along a curve
    from anygeometry.audit import AuditCollector, AuditContext, AuditScope
    from anygeometry.strict_audit import _StrictAuditState
    key = model.model_id, model.revision
    state = _StrictAuditState(model, AuditContext(*key, AuditScope.FULL_MODEL), AuditCollector(*key))
    assert not model.validate_topology() and not state.classify_face_face(("face", face), ("face", other)).classified


def test_a_frame_moved_after_it_was_made_clips_where_it_is():
    from anygeometry.hydrostatics import waterplane_frame
    model, faces = box()
    point = np.array([0., 0., .5])
    frame = waterplane_frame(point)
    assert face_moments(model, faces[0], frame, waterplane_fields, 24, True)[0] == 0.
    point[2] = 1.5                                                         # the frame shares this array, as it always did
    assert frame.zeta([[0., 0., 1.]])[0] == -.5
    assert abs(face_moments(model, faces[0], frame, waterplane_fields, 24, True)[0]) == pytest.approx(1., rel=1e-14)


def test_a_clipped_flux_does_not_depend_on_where_the_clip_plane_is_given():
    from anygeometry.face_moments import volume_fields
    from anygeometry.hydrostatics import waterplane_frame
    model, face = bottom([(0., 0., 0.), (1., 0., 0.)])
    near, far = (face_moments(model, face, waterplane_frame((a, -a, .05), (1., 1., 1.)), volume_fields, 24, True)[0]
                 for a in (0., 2. ** 52))
    assert near == pytest.approx(-.05 ** 3 / 18, rel=1e-12) and far == pytest.approx(near, rel=1e-12)


def test_an_extreme_clip_plane():
    from anygeometry.hydrostatics import waterplane_frame
    model, face = bottom([(0., 0., 0.), (1., 0., 0.)])
    frame = waterplane_frame((1.1e308, 1.1e308, 0.), (1., 1., 1.))
    value = face_moments(model, face, frame, lambda local: np.ones((len(local), 1)), 24, True)[0]
    assert value == pytest.approx(1 / math.sqrt(3.), rel=1e-14)


def test_a_waterplane_normal_may_be_an_iterator():
    from anygeometry.hydrostatics import waterplane_frame
    assert waterplane_frame((0., 0., 0.), iter((0., 0., 1.))).normal.tolist() == [0., 0., 1.]


# ------------------------------------------------------------------ review round 14


def cusped(first, second, factor=1., root=3.):
    """The cubic ``q**2 first + q**3 second`` for ``q = root t - 1``: a cusp at ``t = 1 / root``, tangent to ``first``."""
    q2, q3 = np.array([1., -2 * root, root ** 2, 0.]), np.array([-1., 3 * root, -3 * root ** 2, root ** 3])
    power = np.outer(q2, first) + np.outer(q3, second)
    return [tuple(sum(math.comb(j, i) / math.comb(3, i) * power[i] for i in range(j + 1)) * factor) + (0.,) for j in range(4)]


def test_an_edge_with_a_cusp_between_dyadic_parameters():
    """Both coordinates turn back at t = 1/3; the branches lie on the two sides of their common tangent."""
    row = [(1., .5, 0.), (-1., 0., 0.), (0., -2., 0.), (4., 8., 0.)]        # x = q**2, y = q**2 + q**3 / 2 with q = 3 t - 1
    assert np.allclose(cusped((1., 1.), (0., .5)), row)
    model, face = face_model([(row[-1], iso(patch(row))), ((6., 8., 0.), None), ((6., .5, 0.), None), (row[0], None)])
    assert problems(model, face) == []
    q = np.polynomial.Polynomial([-1., 3.])
    x, y = q ** 2, q ** 2 + q ** 3 / 2
    left = (x * y.deriv()).integ()
    assert abs(area(model, face)[0]) == pytest.approx(6 * 7.5 - (left(1.) - left(0.)), rel=1e-13)
    # both branches on one line: run over twice, refused
    same = [(1., 0., 0.), (-1., 0., 0.), (0., 0., 0.), (4., 0., 0.)]        # x = q**2
    model, face = face_model([(same[-1], iso(patch(same))), ((4., -1., 0.), None), ((1., -1., 0.), None), (same[0], None)])
    assert problems(model, face) != []


def test_common_roots_are_found_and_checked():
    from anygeometry.in_plane_curves import _common_root, _derivative, _product
    for root in (Fraction(1, 3), Fraction(5, 7), Fraction(123456789, 987654321)):
        factor = [-root, 1 - root]                                         # t - root
        square = _product(factor, factor)
        assert _common_root(square, _derivative(square)) == root
        assert _common_root(_product(square, [Fraction(2), Fraction(3)]), _product(factor, [Fraction(1), Fraction(5)])) == root
        assert _common_root(factor, [Fraction(1), Fraction(2)]) is None
    both = _product([-Fraction(1, 3), Fraction(2, 3)], [-Fraction(3, 5), Fraction(2, 5)])
    square = _product(both, both)
    assert _common_root(square, _derivative(square)) in (Fraction(1, 3), Fraction(3, 5))
    outside = _product([Fraction(1), Fraction(3)], [Fraction(1), Fraction(3)])                # double root at t = -1/2
    assert _common_root(outside, _derivative(outside)) is None


def test_an_offset_from_the_plane_does_not_widen_a_joint():
    """A curve's end off the plane, elsewhere: in the plane its end has not moved, and the crossing at the sharp corner is refused."""
    from anygeometry.tolerance import TolerancePolicy
    for height in (0., 2. ** -11):
        model = GeometryModel()
        model.set_document_settings(tolerance=TolerancePolicy(length=.001, surface_residual=.001))
        a, b, c = (model.add_point(*p) for p in ((0., 0., 0.), (1., .07, 0.), (1., 0., 0.)))
        loop = [OrientedEdge(e, True) for e in (model.add_curve(a, b, iso(patch([(0., -2. ** -13, 0.), (1., .07, 0.)]))),
                                               model.add_curve(b, c, iso(patch([(1., .07, height), (1., 0., 0.)]))), model.add_line(c, a))]
        with pytest.raises(GeometryError, match="away from the vertices"):
            model.add_face_from_loop(loop, surface=FLAT)


def pair_result(model, face, other):
    from anygeometry.audit import AuditCollector, AuditContext, AuditScope
    from anygeometry.strict_audit import _StrictAuditState
    key = model.model_id, model.revision
    return _StrictAuditState(model, AuditContext(*key, AuditScope.FULL_MODEL), AuditCollector(*key)).classify_face_face(
        ("face", face), ("face", other))


@pytest.mark.parametrize("x, y, clear", [(2., 2., True), (2., 0., True), (.5, .5, False), (1., 1., True)])
def test_the_audit_of_plates_apart_in_one_or_both_directions(x, y, clear):
    model, face = face_model([((1., 0., 0.), iso(patch([(0., 0., 0.), (1., 0., 0.)]))), ((1., 1., 0.), None), ((0., 1., 0.), None),
                              ((0., 0., 0.), None)])
    ids = [model.add_point(x + i, y + j, 0.) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))]
    other = model.add_face([model.add_line(ids[k], ids[(k + 1) % 4]) for k in range(4)], surface=FLAT)
    assert pair_result(model, face, other).classified is clear


def test_the_audit_of_a_curve_beyond_the_exact_degree_is_unclassified_not_an_error():
    from anygeometry.curves import Arc
    k = (0.,) * 8 + (1.,) * 8
    support = NurbsSurface(7, 7, k, k, tuple(tuple((i / 7, 0., (j - i) / 7) for j in range(8)) for i in range(8)))
    curve = CurveOnSurface(support, NurbsCurve(5, (0.,) * 6 + (1.,) * 6, tuple((x, x) for x in (0., .1, .2, .4, .7, 1.))))
    model, face = square_on(curve)
    side = model.faces[face].loop[1].edge
    model._edges[side] = replace(model.edges[side], curve=Arc(model.add_point(1.2, .5, 0.)))  # noqa: SLF001
    ids = [model.add_point(x, y, 0.) for x, y in ((.2, -1.), (.8, -1.), (.8, 0.), (.2, 0.))]
    other = model.add_face([model.add_line(ids[k], ids[(k + 1) % 4]) for k in range(4)], surface=FLAT)
    assert not model.validate_topology() and not pair_result(model, face, other).classified


@pytest.mark.parametrize("far", [0., 2. ** 20, 2. ** 40])
def test_clipped_moments_far_from_the_worlds_origin(far):
    from anygeometry.hydrostatics import waterplane_frame
    a, b, c, d = ((x, far + y, 0.) for x, y in ((0., 0.), (2., 0.), (2., 1.), (0., 1.)))
    model, face = face_model([(b, iso(patch([a, b]))), (c, None), (d, None), (a, None)])
    for order in (24, 48):
        value = face_moments(model, face, waterplane_frame((0., far, .3), (1., 1., 1.)), waterplane_fields, order, True)
        assert value[0] == pytest.approx(.045 / math.sqrt(3.), rel=1e-13)
    assert face_moments(model, face, Frame.world(a), waterplane_fields, 48) == pytest.approx([2., 2., 1., 8 / 3, 1., 2 / 3], rel=1e-13)


# ------------------------------------------------------------------ review round 15


def on_line(row, **options):
    """A plate below y = 1 whose bottom edge is the curve ``row`` along the x axis."""
    a, b = (tuple(map(float, row[k])) for k in (0, -1))
    return face_model([(b, iso(patch(row, **options))), ((b[0], 1., 0.), None), ((a[0], 1., 0.), None), (a, None)])


def test_an_edge_that_pauses_at_several_places_between_dyadic_parameters():
    """x' is proportional to (3 t - 1)**4 (64 t - 21)**2: increasing, with two pauses."""
    model, face = on_line([(x / 4096, 0., 0.) for x in (0, 6615, -6720, 20161, -34025, 75199, -144961, 298799)])
    assert problems(model, face) == []
    assert abs(area(model, face)[0]) == pytest.approx(298799 / 4096, rel=1e-13)


def test_an_edge_that_touches_the_residual_at_several_places():
    limit = 2. ** -20
    heights = (26460, -53340, 107524, -216744, 436896, -880640, 1775040)       # limit - height * 2**-42: at the limit twice
    for excess, valid in ((0., True), (2. ** -40, False)):
        row = [(k, 0., limit - z * 2. ** -42 + excess) for k, z in enumerate(heights)]
        model, face = on_line(row)
        model.set_document_settings(tolerance=replace(model.tolerance, length=1e-6, surface_residual=limit))
        assert (problems(model, face) == []) is valid


def test_several_common_roots_are_all_found():
    from anygeometry.in_plane_curves import _common_root, _derivative, _product
    roots = {Fraction(1, 3), Fraction(5, 7), Fraction(123456789, 987654321), Fraction(1234567, 7654321)}
    square = [Fraction(1)]
    for root in roots:
        square = _product(square, _product([-root, 1 - root], [-root, 1 - root]))
    irrational = [Fraction(-1), Fraction(-1), Fraction(1)]                     # 2 t**2 - 1
    square = _product(square, _product(irrational, irrational))
    left = square
    while roots:
        root = _common_root(left, _derivative(left))
        assert root in roots
        roots.remove(root)
        for _ in range(2):                                                    # divide by t - root, in powers
            from anygeometry.exact_levels import _bernstein_to_power
            power, quotient, carry = _bernstein_to_power(list(left)), [], Fraction(0)
            for x in reversed(power[1:]):
                carry = x + carry * root
                quotient.insert(0, carry)
            n = len(quotient) - 1
            left = [sum(Fraction(math.comb(k, i), math.comb(n, i)) * quotient[i] for i in range(k + 1)) for k in range(n + 1)]
    assert _common_root(left, _derivative(left)) is None


def test_a_knot_whose_denominator_is_divisible_by_the_prime():
    row = [(float(x), 0., 0.) for x in (0, 3, -3, 9, 10, 11, 12)]
    surface = replace(patch(row, degree=3, knots=(-1.,) * 4 + (-2. ** -521,) * 3 + (1.,) * 4), u_range=(-1., -.5))
    curve = iso(surface)
    a, b = (tuple(map(float, curve.exact_point(k))) for k in (0, 1))
    model, face = face_model([(b, curve), ((b[0], 1., 0.), None), ((a[0], 1., 0.), None), (a, None)])
    assert problems(model, face) == []


def test_a_dry_face_far_away_is_zero():
    from anygeometry.hydrostatics import waterplane_frame
    x = 1e308
    corners = [(x, 0., 0.), (x, 1., 0.), (x, 1., 1.), (x, 0., 1.)]
    move = ((1., 0., 0., x), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    edge = iso(patch([(0., 0., 0.), (0., 1., 0.)], rise=(1., 0., 0.)), transform=move)
    model, face = face_model([(corners[1], edge), (corners[2], None), (corners[3], None), (corners[0], None)],
                             Plane(corners[0], (0., 1., 0.), (0., 0., 1.)))
    frame = waterplane_frame((-x, 0., 0.), (1., 0., 0.), (0., 1., 0.))
    assert not face_moments(model, face, frame, waterplane_fields, clip=True).any()
    with pytest.raises(GeometryError, match="out of the binary64 range"), np.errstate(over="raise"):
        face_moments(model, face, waterplane_frame((-x, 0., 0.), (-1., 0., 0.), (0., 1., 0.)), waterplane_fields, clip=True)


def rectangle(model, x0, x1, y0, y1):
    ids = [model.add_point(x, y, 0.) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]
    return model.add_face([model.add_line(ids[k - 1], ids[k]) for k in range(4)], surface=FLAT)


@pytest.mark.parametrize("north", [0., 2. ** 23, 2. ** 40])
def test_the_audit_sees_a_small_overlap_far_from_the_origin(north):
    """The trim protrudes by 7.8e-9 m2, 78 times the area tolerance; flat, the plates only touch."""
    move = ((1., 0., 0., 0.), (0., 1., 0., north), (0., 0., 1., 0.), (0., 0., 0., 1.))
    for rise, clear in ((2. ** -32, False), (0., True)):
        curve = iso(patch([(0., 0., 0.), (50., rise, 0.), (100., 0., 0.)]), transform=move)
        model, face = face_model([((100., north, 0.), curve), ((100., north - 1, 0.), None), ((0., north - 1, 0.), None),
                                  ((0., north, 0.), None)])
        assert pair_result(model, face, rectangle(model, 0., 100., north, north + 1)).classified is clear


def test_the_audit_sees_a_vertex_beyond_the_ends_of_its_curves():
    x, up = 2. ** 22, 2. ** -34
    corners = [(x, -1., 0.), (x + 100, -1., 0.), (x + 100, 0., 0.), (x, 0., 0.)]
    model = GeometryModel()
    ids = [model.add_point(a, b or up, c) for a, b, c in corners]
    face = model.add_face([model.add_curve(ids[k - 1], ids[k], iso(patch([corners[k - 1], corners[k]]))) for k in range(4)],
                          surface=FLAT)
    assert not pair_result(model, face, rectangle(model, x, x + 100, up / 2, 1.)).classified
    assert pair_result(model, face, rectangle(model, x, x + 100, up, 1.)).classified


def test_the_audit_sees_a_vertex_within_a_wide_length_tolerance():
    from anygeometry.tolerance import TolerancePolicy
    up, corners = .0005, [(0., -1., 0.), (100., -1., 0.), (100., 0., 0.), (0., 0., 0.)]
    model = GeometryModel()
    model.set_document_settings(tolerance=TolerancePolicy(length=.001, curve_fit_residual=.001))
    ids = [model.add_point(a, b or up, c) for a, b, c in corners]
    face = model.add_face([model.add_curve(ids[k - 1], ids[k], iso(patch([corners[k - 1], corners[k]]))) for k in range(4)],
                          surface=FLAT)
    assert problems(model, face) == []
    assert not pair_result(model, face, rectangle(model, 0., 100., up / 2, 1.)).classified           # 0.025 m2


@pytest.mark.parametrize("angle, shift", [(.3, (0., 0.)), (1.1, (17.3, -4.1)), (2.9, (-40.7, 33.3)), (4.4, (5.5, 48.1))])
def test_a_cusp_survives_ends_moved_by_rounding(angle, shift):
    """Turned and shifted, the curve's exact ends round to the vertices; moved with the whole curve, they would undo the cusp."""
    c, s = math.cos(angle), math.sin(angle)
    move = ((c, -s, 0., shift[0]), (s, c, 0., shift[1]), (0., 0., 1., 0.), (0., 0., 0., 1.))
    row = [(1., .5, 0.), (-1., 0., 0.), (0., -2., 0.), (4., 8., 0.)]
    curve = iso(patch(row), transform=move)
    at = lambda x, y: tuple((np.array(move) @ [x, y, 0., 1.])[:3].tolist())  # noqa: E731
    start, end = (tuple(map(float, curve.exact_point(k))) for k in (0, 1))
    assert any(Fraction(a) != b for a, b in zip(start + end, (*curve.exact_point(0), *curve.exact_point(1))))
    model, face = face_model([(end, curve), (at(6., 8.), None), (at(6., .5), None), (start, None)])
    assert problems(model, face) == []
    left = (np.polynomial.Polynomial([-1., 3.]) ** 2 * (np.polynomial.Polynomial([-1., 3.]) ** 2
            + np.polynomial.Polynomial([-1., 3.]) ** 3 / 2).deriv()).integ()
    assert abs(area(model, face)[0]) == pytest.approx(6 * 7.5 - (left(1.) - left(0.)), rel=1e-12)


ORDINARY_PROBE = r"""
import sys
from uuid import UUID
import numpy as np
from anygeometry import GeometryModel, plan_intersections
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.face_moments import Frame, face_moments, waterplane_fields
from anygeometry.generators import cylinder
model = GeometryModel(model_id=UUID(int=20261223))
model.insert_model(cylinder(1., 6., origin=(-3., 0., 0.), axis=(1., 0., 0.), radial_direction=(0., 1., 0.),
                            circumferential_segments=4))
plate = lambda x: model.add_plate(model.add_points(((x, -2., .2), (x + 2., -2., .2), (x + 2., 2., .2), (x, 2., .2))))
plate(-2.5)
plan_intersections(model, sorted(model.faces), policy=IntersectionBatchPolicy())
plate(-1.5)                                                     # overlaps the first: the audit compares their trims
model.strict_audit()
face_moments(model, max(model.faces), Frame(np.zeros(3), np.eye(3)[0], np.eye(3)[1], np.eye(3)[2]), waterplane_fields)
print(' '.join(sorted(n for n in sys.modules if n.startswith('anygeometry'))))
"""


def test_ordinary_models_do_not_load_the_in_plane_route():
    """Decision 168(b): a planning process, a moment or an audit without such curves loads neither module of this route."""
    import os
    import pathlib
    import subprocess
    import sys

    import anygeometry
    env = dict(os.environ, PYTHONPATH=str(pathlib.Path(anygeometry.__file__).resolve().parents[1]))
    result = subprocess.run([sys.executable, "-c", ORDINARY_PROBE], capture_output=True, text=True, timeout=600, env=env)
    assert result.returncode == 0, result.stderr[-2000:]
    loaded = set(result.stdout.split())
    assert {"anygeometry.face_moments", "anygeometry.strict_audit"} <= loaded
    assert not loaded & {"anygeometry.in_plane_curves", "anygeometry._planar_spline_embedding"}


def fold(h, tolerance):
    """A smooth trim that runs down 3 m, turns and comes back beside itself; its arms are about ``2.4 h`` apart."""
    from anygeometry.tolerance import TolerancePolicy
    curve = iso(patch([((1 - 7 * h) * (-1) ** (i + 1) + (2 * i - 7) * h, -i * (7 - i) / 4, 0.) for i in range(8)]))
    model, face = face_model([((1., 0., 0.), curve), ((1., 1., 0.), None), ((-1., 1., 0.), None), ((-1., 0., 0.), None)])
    if tolerance:
        model.set_document_settings(tolerance=TolerancePolicy(length=tolerance))
    return model, face


@pytest.mark.parametrize("h", [2. ** -12, 2. ** -14, 2. ** -20, 2. ** -32])
def test_a_fold_with_samples_closer_than_the_length_tolerance_is_refused(h):
    """Review round 16: neighbouring pieces were only kept from crossing at their joint, not from running side by side."""
    assert problems(*fold(h, .001)) != []


@pytest.mark.parametrize("h, tolerance", [(2. ** -6, .001), (2. ** -10, .001), (2. ** -14, None), (2. ** -20, None)])
def test_a_fold_wider_than_the_length_tolerance_is_accepted(h, tolerance):
    assert problems(*fold(h, tolerance)) == []


def test_a_full_boundary_cache_serves_threads_at_once(monkeypatch):
    """Review round 16: two misses on a full cache evicted the same entry twice (``KeyError``). Threads are switched as often
    as possible; the overlap is not forced."""
    import sys
    from concurrent.futures import ThreadPoolExecutor
    from anygeometry import in_plane_curves as module
    models = [bottom(BUMP) for _ in range(4)]
    monkeypatch.setattr(module, "certified_boundary", lambda model, face: face.id)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        with ThreadPoolExecutor(4) as pool:
            for _ in range(300):
                module._CERTIFIED.clear()
                module._CERTIFIED.update(dict.fromkeys(range(4096)))
                assert list(pool.map(lambda pair: module._cached_boundary(pair[0], pair[0].faces[pair[1]]), models)) \
                    == [face for _model, face in models]
                assert len(module._CERTIFIED) == 4096
    finally:
        sys.setswitchinterval(interval)
        module._CERTIFIED.clear()


def test_a_waterplane_point_may_be_a_one_row_array():
    """Review round 16: as before this module."""
    from anygeometry.hydrostatics import waterplane_frame
    model, face = bottom(BUMP)
    values = [face_moments(model, face, frame, waterplane_fields, clip=True) for point in ((.5, 0., 0.), [[.5, 0., 0.]])
              for frame in (waterplane_frame(point, (1., 0., 1.)), Frame(point, (0., 1., 0.), (-1., 0., 1.)))]
    assert values[0].any() and np.array_equal(values[0], values[2]) and np.array_equal(values[1], values[3])


def bored_box(*, curved, along=(False, False), bore_out=True):
    """A box 4 x 4 x 4 with a bore 2 x 2 along z: volume 48. The caps' holes run along their outer loops where ``along``; the
    bore walls' normals point into the bore (out of the material) or not. ``curved``: which edges are iso-curves of patches."""
    model, lines = GeometryModel(), {}
    ring = lambda low, high, z: [(low, low, z), (high, low, z), (high, high, z), (low, high, z)]  # noqa: E731
    corners = {name: [model.add_point(*map(float, p)) for p in ring(*spec)]
               for name, spec in {"o0": (0, 4, 0), "o1": (0, 4, 4), "i0": (1, 3, 0), "i1": (1, 3, 4)}.items()}
    position = lambda v: tuple(model.vertices[v].position.tolist())  # noqa: E731

    def edge(a, b, name):
        key = frozenset((a, b))
        if key not in lines:
            bend = iso(patch([position(a), position(b)], rise=(0., 0., 1.))) if name in curved else None
            lines[key] = model.add_line(a, b) if bend is None else model.add_curve(a, b, bend)
        return OrientedEdge(lines[key], model.edges[lines[key]].start == a)

    def ring_loop(name, forward):
        ids = corners[name] if forward else corners[name][::-1]
        return [edge(ids[k], ids[(k + 1) % 4], (name, frozenset((ids[k], ids[(k + 1) % 4])) == frozenset(corners[name][:2])))
                for k in range(4)]
    faces = []
    for name, z, up in (("0", 0., False), ("1", 4., True)):                # outward: the top anticlockwise from above
        hole = ring_loop("i" + name, up if along[int(name)] else not up)
        cap = model.add_face_from_loop(ring_loop("o" + name, up), surface=Plane((0., 0., z), (1., 0., 0.), (0., 1., 0.)))
        model._faces[cap] = replace(model.faces[cap], holes=(tuple(hole),))  # noqa: SLF001
        faces.append(cap)
    for wall, out in (("o", True), ("i", not bore_out)):
        low, high = corners[wall + "0"], corners[wall + "1"]
        for k in range(4):
            m = (k + 1) % 4
            loop = [edge(low[k], low[m], (wall + "0", k == 0)), edge(low[m], high[m], None),
                    edge(high[m], high[k], (wall + "1", k == 0)), edge(high[k], low[k], None)]
            if not out:
                loop = [OrientedEdge(item.edge, not item.forward) for item in reversed(loop)]
            at = [np.array(position(v)) for v in (low[k], low[m], high[k])]
            faces.append(model.add_face_from_loop(loop, surface=Plane(at[0], at[1] - at[0], at[2] - at[0])))
    return model, faces


@pytest.mark.parametrize("curved", [(), (("o1", True),), (("i1", True),), (("o1", True), ("i1", True)), (("i0", True), ("o1", True))])
@pytest.mark.parametrize("along", [(False, False), (True, False), (False, True), (True, True)])
def test_a_bored_box_with_in_plane_curves_reads_its_holes_one_way(curved, along):
    """Moments and ``closed_shell`` take a hole's direction from the same place, also where only one cap has such curves."""
    from anygeometry.hydrostatics import hydrostatics
    from anygeometry.shell_volume import closed_shell, enclosed_volume
    model, faces = bored_box(curved=curved, along=along)
    assert not model.validate_topology() and closed_shell(model, faces) == []
    assert enclosed_volume(model, faces)["volume"] == pytest.approx(48., rel=1e-12)
    assert hydrostatics(model, faces, (0., 0., 1.))["volume"] == pytest.approx(12., rel=1e-12)
    model, faces = bored_box(curved=curved, along=along, bore_out=False)
    assert any("inconsistent orientation" in text for text in closed_shell(model, faces))
    with pytest.raises(GeometryError, match="not a closed shell"):
        enclosed_volume(model, faces)


@pytest.mark.parametrize("along", [False, True])
def test_a_hole_of_an_in_plane_face_is_subtracted_below_a_clip_plane_too(along):
    from anygeometry.face_moments import winding_with_outer
    outer = [((1., 0., 0.), iso(patch([(0., 0., 0.), (.5, -.5, 0.), (1., 0., 0.)]))), ((1., 1., 0.), None),
             ((0., 1., 0.), None), ((0., 0., 0.), None)]
    model, face = face_model(outer, holes=[hole_chain(along)])
    frame = Frame((0., .5, 0.), (1., 0., 0.), (0., 1., -1.))               # zeta = (y - 1/2 + z) / sqrt(2): y < 1/2 is below
    whole = Frame((0., 5., 0.), (1., 0., 0.), (0., 1., -1.))
    # the hole lies above y = 1/2; below it are the half square and the bulge of 1/6
    assert abs(face_moments(model, face, frame, waterplane_fields, clip=True)[0]) == pytest.approx((1 / 2 + 1 / 6) / math.sqrt(2.))
    assert abs(face_moments(model, face, whole, waterplane_fields, clip=True)[0]) == pytest.approx((7 / 6 - 1 / 16) / math.sqrt(2.))
    across = Frame((0., .625, 0.), (1., 0., 0.), (0., 1., -1.))            # y < 5/8: the hole's lower part, 3/64, is cut out
    assert abs(face_moments(model, face, across, waterplane_fields, clip=True)[0]) == pytest.approx((5 / 8 + 1 / 6 - 3 / 64) / math.sqrt(2.))
    assert winding_with_outer(model, model.faces[face]) == (along,)
    hole = model.faces[face].holes[0]
    flipped = tuple(OrientedEdge(item.edge, not item.forward) for item in reversed(hole))
    model._faces[face] = replace(model.faces[face], holes=(flipped,))  # noqa: SLF001
    assert winding_with_outer(model, model.faces[face]) == (not along,)


def test_a_crossing_beside_a_corner_is_refused_by_the_exact_check():
    """Review round 17: the last piece crosses the neighbouring straight edge at (1, 0.0166), between the seventeen samples."""
    row = [(0., 0., 0.), (.5, -.3, 0.), (.99, .02, 0.), (1.02, .012, 0.), (1., 0., 0.)]
    model, face = bottom(row, degree=2, knots=(0., 0., 0., 31 / 32, 31 / 32, 1., 1., 1.))
    assert "meets itself or comes too close" in problems(model, face)[0]


def test_a_hole_in_a_notch_between_the_samples_is_refused():
    """Review round 17: the hole lies in the notch, outside the face; the seventeen samples do not see the notch."""
    outer = [((1., 0., 0.), iso(patch(**spike(.8)))), ((1., 1., 0.), None), ((0., 1., 0.), None), ((0., 0., 0.), None)]
    hole = [((.53, .4003, 0.), None), ((.5298, .4, 0.), None), ((.5302, .4, 0.), None)]
    assert "hole 1 is not strictly inside the outer loop" in problems(*face_model(outer, holes=[hole]))[0]
