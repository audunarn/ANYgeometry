"""Extruded ellipses (oblique circular or elliptic tubes) in the exact quadric intersection engine.

An extrusion of an ellipse along a vector that leaves its plane is an elliptic cylinder: a ruled quadric. These
tests cover its exact support (the rulings, the implicit form, the stored-double exactness), its intersection
with Cylinders, Cones and other tubes (residuals on both supports, an independent grid oracle, the same set
from either role), the degenerate cases (rulings parallel up to rounding, exact tangency, coincidence) and
whole models through plan/apply and the document round trip.
"""

from __future__ import annotations

import collections
import math
import warnings

import numpy as np
import pytest

from anygeometry import (ConnectionIntent, GeometryError, GeometryModel, apply_intersections, from_dict,
                         plan_intersections, query_intersection, query_trimmed_surface_charts, to_dict)
from anygeometry.branch_supports import bezier_quadric_support
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.extruded_pair_supports import extruded_pair_support
from anygeometry.extrusions import BezierDirectrix, EllipseDirectrix
from anygeometry.generators import cylinder
from anygeometry.predicates import IntersectionKind
from anygeometry.quadric_algebra import EllipticRuledSupport, QuadricSupport, ruled_support
from anygeometry.quadric_supports import charts_support
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_trim_membership import experimental_trim_membership
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface
from anygeometry.tolerance import TolerancePolicy

from test_r4_trim_membership import _sector

TWO_PI = 2 * math.pi


def tube(center=(0., 0., 0.), a=1., b=1., vector=(.6, 0., 2.), start=0., sweep=TWO_PI, v_range=(0., 1.),
         u=(1., 0., 0.), v=(0., 1., 0.), u_range=(0., 1.)):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return ExtrudedSurface(EllipseDirectrix(tuple(center), tuple(a * u), tuple(b * v), start, sweep), vector,
                           u_range, v_range)


def unit(vector):
    return tuple(np.asarray(vector, float) / np.linalg.norm(vector))


def cylinder_x(radius=.5, z=1., y=0., height=6., **angles):
    return Cylinder((-3., y, z), (1., 0., 0.), (0., 1., 0.), radius, height, **angles)


# ------------------------------------------------------------------------------------------------ the support


def test_the_support_describes_the_extruded_ellipse_exactly_in_its_stored_doubles():
    surface = tube(a=1.3, b=.7, vector=(.4, -.3, 1.7), center=(.2, -.1, .5))
    support = ruled_support(surface)
    quadric = QuadricSupport.from_surface(surface)
    assert isinstance(support, EllipticRuledSupport) and quadric.kind == "elliptic"
    rng = np.random.default_rng(3)
    uv = np.column_stack((rng.random(200), rng.random(200)))
    points = surface.evaluate_many(uv)
    assert np.abs(quadric.value(points)).max() < 1e-13                                   # the surface lies on its quadric
    assert np.abs(quadric.value(points + 0.05 * np.asarray(support.axis)) ).max() < 1e-13     # and so does every ruling
    scaled = tube(a=1.5 * 1.3, b=1.5 * .7, vector=(.4, -.3, 1.7), center=(.2, -.1, .5)).evaluate_many(uv)
    assert np.allclose(quadric.value(scaled), 1.5 ** 2 - 1, atol=1e-12)               # the value is |(x, y)|^2 - 1 in the ellipse frame
    # the ruling parameter is the height along the unit axis and the angle is the ellipse parameter
    t = uv[:, 0] * TWO_PI
    assert np.allclose(support.axial(points), uv[:, 1] * np.linalg.norm(surface.vector), atol=1e-13)
    wrapped = (support.angle_of(points) - t + math.pi) % TWO_PI - math.pi
    assert np.abs(wrapped).max() < 1e-12
    assert support.angle_of(points[0]) == pytest.approx(support.angle_of(points)[0])         # a single point too


def test_the_unit_axis_survives_reconstruction_bit_for_bit_so_the_document_round_trips_exactly():
    support = ruled_support(tube(vector=(-2.2, 2.1, 2.4)))          # normalizing this unit vector again changes its bits
    again = EllipticRuledSupport(support.origin, support.u_vector, support.v_vector, support.axis)
    assert again == support and again.axis == support.axis


def test_the_ruling_must_leave_the_plane_of_the_ellipse():
    with pytest.raises(GeometryError):
        EllipticRuledSupport((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), (1., 1., 0.))
    with pytest.raises(GeometryError):
        EllipticRuledSupport((0., 0., 0.), (1., 0., 0.), (2., 0., 0.), (0., 0., 1.))


def test_the_elliptic_quadric_is_exactly_a_cylinder_for_a_circle_and_a_perpendicular_ruling():
    elliptic = QuadricSupport.from_surface(tube(vector=(0., 0., 2.)))
    cylinder_form = QuadricSupport("cylinder", (0., 0., 0.), (0., 0., 1.), 1.)
    exact = elliptic.exact_relative((0., 0., 0.))
    assert exact == cylinder_form.exact_relative((0., 0., 0.))


# --------------------------------------------------------------------------------------- the curves


def chart_polyline(curve, surface, samples=600):
    return surface.local_uv_many(np.asarray(curve.evaluate(np.linspace(0., 1., samples))))


def slice_crossings(polylines, level):
    found = []
    for uv in polylines:
        d = uv[:, 1] - level
        for i in np.nonzero(d[:-1] * d[1:] < 0)[0]:
            w = d[i] / (d[i] - d[i + 1])
            found.append(uv[i, 0] + w * (uv[i + 1, 0] - uv[i, 0]))
    return sorted(found)


def grid_crossings(first, second, level, columns=3000):
    u = np.linspace(0., 1., columns + 1)
    values = QuadricSupport.from_surface(second).value(first.evaluate_many(np.column_stack((u, np.full_like(u, level)))))
    return [u[i] + values[i] / (values[i] - values[i + 1]) * (u[i + 1] - u[i])
            for i in np.nonzero(values[:-1] * values[1:] < 0)[0]]


def inside_patch(second, point):
    if isinstance(second, ExtrudedSurface):
        u, v = second.local_uv(point)
        return -1e-9 <= u <= 1 + 1e-9 and -1e-9 <= v <= 1 + 1e-9
    z = float((np.asarray(point) - second.origin) @ second.axis)
    return min(0., second.height) - 1e-9 <= z <= max(0., second.height) + 1e-9


FULL_SECOND = {
    "a cylinder through the tube": cylinder_x(),
    "a cylinder 10 degrees off perpendicular":
        Cylinder((-3., 0., 1.), (math.cos(math.radians(10)), 0., math.sin(math.radians(10))), (0., 1., 0.), .5, 6.),
    "a skew cylinder": Cylinder((.3, -3., 1.), (0., 1., 0.), (1., 0., 0.), .4, 6.),
    "a cone": Cone((-3., 0., 1.), (1., 0., 0.), (0., 1., 0.), .2, 1.2, 6.),
    "another oblique tube": tube(center=(0., -2., 1.), a=.5, b=.5, vector=(0., 2., .5), v=(0., 0., 1.)),
    "an elliptic tube": tube(center=(.2, 0., .8), a=1.2, b=.6, vector=(-.5, .1, 1.5)),
}


@pytest.mark.parametrize("name", FULL_SECOND)
def test_a_tube_meets_a_ruled_quadric_on_both_supports_with_the_topology_of_a_grid_oracle(name):
    first, second = tube(), FULL_SECOND[name]
    result = extruded_pair_support(first, second)
    assert result.curves and not result.coincident
    quadric = QuadricSupport.from_surface(second)
    for curve in result.curves:
        points = np.asarray(curve.evaluate(np.linspace(0., 1., 101)))
        assert np.abs(first.evaluate_many(first.local_uv_many(points)) - points).max() < 1e-12
        assert (np.abs(quadric.value(points)) / quadric.gradient_norm(points)).max() < 1e-12
    polylines = [chart_polyline(curve, first) for curve in result.curves]
    for level in np.linspace(.0137, .9871, 13):               # slices of the first chart; never a split height
        exact = slice_crossings(polylines, level)
        grid = [u for u in grid_crossings(first, second, level)
                if inside_patch(second, first.evaluate_many(np.array([[u, level]]))[0])]
        assert len(exact) == len(grid), (name, float(level))
        assert np.allclose(exact, grid, atol=2e-3), (name, float(level))


def curve_set(result, samples=600):
    points = [np.asarray(curve.evaluate(np.linspace(0., 1., samples))) for curve in result.curves]
    steps = [np.linalg.norm(np.diff(p, axis=0), axis=1) for p in points]
    length = sum(float(s.sum()) for s in steps)
    return (np.vstack(points) if points else np.empty((0, 3))), length, max((float(s.max()) for s in steps), default=0.)


def one_sided(p, q):
    return float(np.sqrt(((p[:, None, :] - q[None, :, :]) ** 2).sum(-1)).min(axis=1).max())


CUT = tube(start=.4, sweep=2.2, v_range=(.2, .9))
SWAPPED = {
    "full tube, full cylinder": (tube(), cylinder_x()),
    "half tube": (tube(sweep=math.pi), cylinder_x()),
    "tube patch cut in both ranges": (CUT, cylinder_x()),
    "an angular sub-range of the tube": (tube(u_range=(.05, .45), v_range=(.1, .95)), cylinder_x()),
    "tube against a partial cylinder": (tube(), cylinder_x(start_angle=.3, sweep_angle=3.0)),
    "two cut patches": (tube(start=-1.5, sweep=2.4, v_range=(.2, .9)),
                        tube(center=(0., -2., 1.), a=.5, b=.5, vector=(0., 2., .5), v=(0., 0., 1.), start=-.5,
                             sweep=4.0, v_range=(.3, .9))),
    "cut tube against a cone": (CUT, FULL_SECOND["a cone"]),
    "cone with its apex almost on the tube": (tube(), Cone((-3., 0., 1.), (1., 0., 0.), (0., 1., 0.), .02, 1., 6.)),
}


@pytest.mark.parametrize("name", SWAPPED)
def test_either_role_gives_the_same_curve_set(name):
    """The patch cuts act as the first support's chart or as the second support's boundary planes."""
    a, b = SWAPPED[name]
    forward, backward = charts_support(a, b), charts_support(b, a)
    p, length, spacing_p = curve_set(forward)
    q, other, spacing_q = curve_set(backward)
    assert len(p) and len(q)
    assert length == pytest.approx(other, rel=1e-5)                             # polylines of 600 points
    # a point of one curve is within half a sample step of the other's samples when the curves coincide
    assert one_sided(p, q) <= .5 * spacing_q + 1e-9 and one_sided(q, p) <= .5 * spacing_p + 1e-9


def test_the_vectorized_patch_test_agrees_with_the_scalar_one():
    from anygeometry.quadric_supports import _inside_patch, _inside_patch_many
    rng = np.random.default_rng(5)
    for surface in (CUT, tube(u_range=(.15, .7), v_range=(.1, .95)), tube(sweep=math.pi)):
        uv = np.column_stack((rng.uniform(-.3, 1.3, 400), rng.uniform(-.3, 1.3, 400)))      # beyond every edge of the patch
        points = surface.evaluate_many(uv)
        many = _inside_patch_many(surface, points, 1e-8)
        assert many.tolist() == [_inside_patch(surface, p, 1e-8) for p in points]
        assert 20 < many.sum() < 380                                                       # both outcomes are exercised


def test_a_pair_with_nothing_in_common_is_empty():
    assert not extruded_pair_support(tube(), cylinder_x(radius=1.5)).curves        # the tube lies inside the cylinder
    short = cylinder_x(height=1.1).__class__((-.4, 0., 1.), (1., 0., 0.), (0., 1., 0.), .5, 1.1)
    assert not extruded_pair_support(tube(), short).curves                         # the contact lies beyond its end


# -------------------------------------------------------------------------------- degenerate configurations


def test_rulings_parallel_up_to_rounding_meet_in_generators():
    axis = unit((.6, 0., 2.))                         # the same direction as the tube's vector, normalized separately
    for x in (.2, 1.1):
        with warnings.catch_warnings():
            warnings.simplefilter("error")                # a pole of the branch chart is no reason for a floating warning
            result = extruded_pair_support(tube(), Cylinder((x, 0., -1.), axis, (0., 1., 0.), .5, 8.))
        assert not result.curves and len(result.segments) == 2
        for start, end in result.segments:
            direction = np.asarray(end) - np.asarray(start)
            assert np.linalg.norm(np.cross(direction, axis)) < 1e-12 * np.linalg.norm(direction)
            assert tube().evaluate_many(tube().local_uv_many(np.array([start, end])))[0] == pytest.approx(start, abs=1e-12)
            assert 0. <= float(start[2]) < 1e-9 and float(end[2]) == pytest.approx(2., abs=1e-9)   # the tube's two ends
    assert not extruded_pair_support(tube(), Cylinder((4., 0., -1.), axis, (0., 1., 0.), .5, 8.)).segments
    # a direction whose normalized copy has a float cross product of exactly zero is still not exactly parallel
    steep = (.3, 0., 2.)
    result = extruded_pair_support(tube(vector=steep), Cylinder((1.1, 0., -1.), unit(steep), (0., 1., 0.), .5, 8.))
    assert not result.curves and len(result.segments) == 2


@pytest.mark.parametrize("gap", [-2.**-49, -2.**-40, 2.**-49])
def test_r4_mixed_generator_limits_respect_the_model_tolerance(gap):
    model, pipe = _sector()
    model.set_document_settings(tolerance=TolerancePolicy(
        length=2.**-55, relative_length=2.**-65, area=2.**-100, relative_area=2.**-110
    ))
    low, high = 2. + gap, 4.
    profile = EllipseDirectrix((3., 0., 0.), (0., 4., 0.), (-5., 0., 0.), -math.pi/6, math.pi/3)
    extrusion = ExtrudedSurface(profile, (0., 0., 2.), v_range=(low/2, high/2))
    arcs = tuple(EllipticArc((3., 0., z), profile.u_vector, profile.v_vector,
                             profile.start_angle, profile.sweep_angle) for z in (low, high))
    a, b, c, d = model.add_points(tuple(arc.evaluate(t) for arc in arcs for t in (0., 1.)))
    edges = (model.add_curve(a, b, arcs[0]), model.add_line(b, d),
             model.add_curve(c, d, arcs[1]), model.add_line(a, c))
    wall = model.add_face_from_loop(tuple(OrientedEdge(edge, forward)
                                         for edge, forward in zip(edges, (True, True, False, False), strict=True)),
                                   surface=extrusion)
    original = to_dict(model)
    with experimental_angular_patch(), experimental_trim_membership():
        for pair in ((pipe, wall), (wall, pipe)):
            result = query_intersection(model, *pair)
            # Owner decisions 50 and 78: tolerance 2**-55 is outside the supported input range (B3).
            assert result.kind is IntersectionKind.UNCLASSIFIED, result.diagnostics
            assert not result.components
            diagnostic, = result.diagnostics
            assert diagnostic.startswith("r4_face_pair_refused:") and diagnostic.endswith("input_range: B3")
        assert to_dict(model) == original


def test_shared_generators_are_cut_by_the_patch_of_either_support():
    axis = unit((.6, 0., 2.))
    pipe = Cylinder((.2, 0., -1.), axis, (0., 1., 0.), .5, 8.)             # runs from z = -1 to z = 6.66 along the rulings
    cut = tube(v_range=(.2, .9))                                           # the tube between z = .4 and z = 1.8
    for a, b in ((cut, pipe), (pipe, cut)):
        result = charts_support(a, b)
        assert len(result.segments) == 2
        for start, end in result.segments:
            assert sorted((start[2], end[2])) == pytest.approx([.4, 1.8], abs=1e-9)
    short = Cylinder((.2, 0., -1.), axis, (0., 1., 0.), .5, 1.5)           # its end cap is perpendicular to the rulings
    for a, b in ((tube(), short), (short, tube())):
        result = charts_support(a, b)
        assert len(result.segments) == 2
        for start, end in result.segments:
            low, high = sorted((np.asarray(start), np.asarray(end)), key=lambda p: p[2])
            assert low[2] == pytest.approx(0., abs=1e-9)                                     # the tube's lower end
            assert (high - short.origin) @ short.axis == pytest.approx(1.5, abs=1e-9)        # the pipe's end cap


def test_a_cylinder_touching_the_tube_at_one_point_gives_that_point_in_either_role():
    first, second = tube(), cylinder_x(y=1.5)                                    # tangent at (0.3, 1, 1)
    for a, b in ((first, second), (second, first)):
        result = charts_support(a, b)
        assert not result.curves and len(result.points) == 1
        assert np.allclose(result.points[0], (.3, 1., 1.), atol=1e-12)


def test_a_cylinder_equal_to_the_tube_or_another_patch_of_it_is_coincident():
    assert extruded_pair_support(tube(vector=(0., 0., 2.)),
                                 Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)).coincident
    assert extruded_pair_support(tube(), tube(v_range=(.5, 1.5))).coincident


def test_the_other_pairs_of_extruded_surfaces_keep_their_established_behavior():
    # parallel extrusions still meet in generators through the crossings of their directrices
    parallel = extruded_pair_support(tube(), tube(center=(.8, 0., 0.), a=.6, b=.6))
    assert parallel.segments and not parallel.curves
    # a Bezier of degree three or more is not a quadric: against one it is the polynomial-chart engine's pair, and two
    # such walls of different directions stay unsupported
    controls = ((0., 0., 0.), (1., 1., 0.), (2., -1., 0.), (3., 0., 0.))
    bezier = ExtrudedSurface(BezierDirectrix(controls), (.3, 0., 2.))
    assert extruded_pair_support(bezier, cylinder_x()).curves
    assert extruded_pair_support(bezier, tube()).curves
    with pytest.raises(GeometryError, match="unsupported"):
        extruded_pair_support(bezier, ExtrudedSurface(BezierDirectrix(controls), (0., .5, 2.)))


# ------------------------------------------------------------------------------------------- whole models


def arcs_around(model, center, radius, vector, segments=4, u=(1., 0., 0.), v=(0., 1., 0.)):
    u, v, c = np.asarray(u, float), np.asarray(v, float), np.asarray(center, float)
    at = lambda k: tuple(c + radius * (math.cos(TWO_PI * k / segments) * u + math.sin(TWO_PI * k / segments) * v))
    ids = model.add_points([at(k) for k in range(segments)])
    via = model.add_points([at(k + .5) for k in range(segments)])
    arcs = [model.add_arc(ids[k], via[k], ids[(k + 1) % segments]) for k in range(segments)]
    return list(model.extrude(arcs, vector))


def tube_with_a_pipe(radius=.5, y=0.):
    model = GeometryModel()
    faces = arcs_around(model, (0., 0., 0.), 1., (.6, 0., 2.))
    before = set(model.faces)
    model.insert_model(cylinder(radius, 6., origin=(-3., y, 1.), axis=(1., 0., 0.), radial_direction=(0., 1., 0.),
                                circumferential_segments=8))
    return model, faces + sorted(set(model.faces) - before)


def material_area(model):
    return sum(chart.material_area for chart in query_trimmed_surface_charts(model).charts)


def joint_residual(model):
    owners = collections.defaultdict(set)
    for face_id, face in model.faces.items():
        for use in (*face.loop, *(e for hole in face.holes for e in hole)):
            owners[use.edge].add(face_id)
    worst = 0.
    for edge_id, faces in owners.items():
        points = model.sample_edge(edge_id, np.linspace(0., 1., 25))
        for face_id in faces:
            surface = model.faces[face_id].surface
            if isinstance(surface, (Cylinder, Cone, ExtrudedSurface)) and not isinstance(
                    getattr(surface, "directrix", None), BezierDirectrix):
                support = QuadricSupport.from_surface(surface)
                worst = max(worst, float((np.abs(support.value(points)) / support.gradient_norm(points)).max()))
    return worst


def run_plan(model, faces):
    plan = plan_intersections(model, [model.handle("face", f) for f in faces], policy=ConnectionIntent.CONNECT)
    apply_intersections(model, plan, policy=ConnectionIntent.CONNECT)


def test_a_pipe_through_an_oblique_tube_conserves_material_and_round_trips_through_the_document():
    model, faces = tube_with_a_pipe()
    before = material_area(model)
    run_plan(model, faces)
    assert model.validate_topology() == ()
    assert abs(material_area(model) - before) <= 1e-12 * before
    assert joint_residual(model) < 1e-12
    kinds = collections.Counter(type(edge.curve).__name__ for edge in model.edges.values())
    assert kinds["QuadricIntersectionCurve"] >= 8
    document = to_dict(model)
    assert document["version"] == 6
    records = [edge["curve"] for edge in document["edges"] if edge["curve"]["type"] == "quadric_intersection"]
    assert any(r["first"]["kind"] == "elliptic" or r["second"]["kind"] == "elliptic" for r in records)
    for record in records:                                    # the elliptic quadric is written by its defining vectors
        assert ({"u_vector", "v_vector"} <= set(record["second"])) == (record["second"]["kind"] == "elliptic")
    back = from_dict(document)
    assert back.validate_topology() == ()
    for edge_id, edge in model.edges.items():
        if type(edge.curve).__name__ == "QuadricIntersectionCurve":
            assert np.array_equal(back.sample_edge(edge_id, np.linspace(0., 1., 9)),
                                  model.sample_edge(edge_id, np.linspace(0., 1., 9)))


@pytest.mark.parametrize("pipe", [{"radius": .5, "y": .3}, {"radius": .2, "y": .5}])
def test_pipes_in_other_positions_keep_the_topology_valid_and_the_material_conserved(pipe):
    model, faces = tube_with_a_pipe(**pipe)                   # an offset pipe, and a narrow one meeting the tube twice
    before = material_area(model)
    run_plan(model, faces)
    assert model.validate_topology() == () and joint_residual(model) < 1e-12
    assert abs(material_area(model) - before) <= 1e-12 * before


# -------------------------------------------------------------------------------- folds on the base curve


def _frame(name):
    if name == "along the axes":
        return np.eye(3)
    q, _ = np.linalg.qr(np.random.default_rng(int(name.split()[-1])).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def _off(surface, point):
    """Distance of a point from the pipe (a circular one here), without the engine's own implicit form."""
    if isinstance(surface, Cylinder):
        origin, axis, radius = np.asarray(surface.origin), np.asarray(surface.axis), surface.radius
    else:
        origin, axis = np.asarray(surface.directrix.center), np.asarray(surface.vector)
        axis, radius = axis / np.linalg.norm(axis), float(np.linalg.norm(surface.directrix.u_vector))
    rest = point - origin
    return abs(float(np.linalg.norm(rest - (rest @ axis) * axis)) - radius)


@pytest.mark.parametrize("name", ["along the axes", *(f"turned {seed}" for seed in range(12))])
@pytest.mark.parametrize("extruded", [False, True])
def test_a_curve_ends_on_both_pipes_where_its_fold_lies_on_the_base_curve(name, extruded):
    """A branch pipe centred on the plane the main pipe is drawn in: at the folds B and C of the ruling quadratic both
    vanish, and the end point was a ratio of two rounding residues, up to 100 m from the pipes."""
    x, y, z = _frame(name).T
    start = tuple(math.cos(.3) * x + math.sin(.3) * y)
    main = (tube((0., 0., 0.), 10., 10., tuple(20. * z), u=x, v=y, v_range=(-1., 1.)) if extruded
            else Cylinder((0., 0., 0.), tuple(z), start, 10., 20.))
    branch = Cylinder(tuple(-20. * x), tuple(x), tuple(y), 2.5, 40.)
    curves = [curve for curve in charts_support(main, branch).curves if curve.parameterization != "linear"]
    assert curves
    stations = (0., 1e-17, 1e-12, 1e-9, .5, 1 - 1e-9, 1 - 1e-12, 1 - 2.**-53, 1.)
    for curve in curves:
        batch = curve.evaluate(np.asarray(stations))
        for t, together in zip(stations, batch):
            for point in (curve.evaluate(t), together):
                assert max(_off(main, point), _off(branch, point)) < 1e-12
        lo, hi = curve.bounds()
        assert np.all(batch >= lo - 1e-9) and np.all(batch <= hi + 1e-9)


@pytest.mark.parametrize("height", (.3, 5., 1e-3))
def test_a_curve_whose_folds_lie_beside_the_base_curve_keeps_its_bits(height, monkeypatch):
    """The direct form is taken only beside a fold on the base curve; every other curve keeps the quotient."""
    import anygeometry.quadric_curves as module
    main, branch = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 10., 20.), Cylinder((-20., 0., height), (1., 0., 0.), (0., 1., 0.), 2.5, 40.)
    curves, stations = charts_support(main, branch).curves, np.linspace(0., 1., 33)
    assert any(curve.parameterization != "linear" for curve in curves)
    points = [(curve.evaluate(stations), [curve.evaluate(float(t)) for t in stations], curve.bounds(0., .25)) for curve in curves]
    monkeypatch.setattr(module, "base_fold", lambda fs, anchor: False)
    module._cached_bounds.cache_clear()
    for curve, (batch, single, box) in zip(curves, points):
        assert np.array_equal(batch, curve.evaluate(stations)) and np.array_equal(box, curve.bounds(0., .25))
        assert all(np.array_equal(point, curve.evaluate(float(t))) for point, t in zip(single, stations))


@pytest.mark.parametrize("factor", (1e-24, 1e-12, 1., 1e12))
@pytest.mark.parametrize("large, small", ((10., 2.5), (1000., 300.), (.01, .004)))
def test_a_fold_on_the_base_curve_does_not_depend_on_the_factor_of_the_equation(large, small, factor):
    """The second pipe as a general quadric stored times ``factor``: near its folds the curve stays on it."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    first = Cylinder((0, 0, 0), (0, 0, 1), (math.cos(.3), math.sin(.3), 0.), large, 2*large)
    second = Cylinder((-2*large, 0, 0), (1., 0, 0), (0, 1, 0), small, 4*large)
    stored = QuadricSupport("general", matrix=tuple(factor*v for v in (0., 0., 0., 0., 1., 0., 0., 0., 1.)),
                            linear=(0., 0., 0.), constant=-factor*small*small)
    curves = [c for c in charts_support(first, second).curves if c.parameterization != "linear"]
    assert curves
    near = np.geomspace(1e-10, .3, 40)
    for c in curves:
        curve = QuadricIntersectionCurve(first, stored, c.start_angle, c.sweep_angle, c.branch, c.parameterization)
        for t in (0., *near, *(1-near), 1.):
            assert abs(math.hypot(*curve.evaluate(float(t))[1:])-small) < 1e-14*large


def _general(diagonal, linear, constant):
    matrix = [0.] * 9
    matrix[0], matrix[4], matrix[8] = diagonal
    return QuadricSupport("general", matrix=tuple(matrix), linear=linear, constant=constant)


def test_a_small_root_that_is_not_a_residue_keeps_the_quotient():
    """The rulings are nearly parallel to the second surface (A = 2**-120): the direct form has no digits there."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    e = 2.**-54
    curve = QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 4.),
                                     _general((e, -e, 2.**-120), (-e/2, -.5, 2.**-60), 1.), 0., math.pi/2, 1, "left_square")
    assert curve.evaluate(1.)[2] == curve.evaluate(np.array([1.]))[0, 2] == 32.
    lo, hi = curve.bounds(1-2.**-32, 1.)
    assert lo[2] <= 32. <= hi[2]


@pytest.mark.parametrize("height", (0., 1e-13, -1e-10, 1e-7, 1e-3))
def test_a_curve_does_not_jump_beside_a_fold_near_the_base_curve(height):
    """Neighbouring parameters give neighbouring points, one by one and as an array, also where the form changes."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    curve = QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 4.),
                                     Cylinder((-2., 0., height), (1, 0, 0), (0, 1, 0), .6, 4.),
                                     0., math.asin(.6), 1, "right_square")
    stations = 1 - np.geomspace(1e-12, .5, 400)
    beside = np.nextafter(stations, 0.)
    here, there = (np.array([curve.evaluate(float(t)) for t in tau]) for tau in (stations, beside))
    assert np.max(np.abs(here - there)) < 2e-12
    assert np.max(np.abs(here - curve.evaluate(stations))) < 2e-12
    assert np.max(np.abs(np.hypot(here[:, 1], here[:, 2] - height) - .6)) < 1e-12
    lo, hi = curve.bounds(.5, 1.)
    assert np.all(here >= lo) and np.all(here <= hi)


def test_bounds_hold_the_points_of_a_fold_beside_the_base_curve():
    """Q = (z + b)^2 + x with b just below 2**-13, and a small leading coefficient where the quotient has to stay."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    pipe = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 4.)
    b = math.nextafter(2.**-13, 0.)
    curve = QuadricIntersectionCurve(pipe, _general((0., 0., 1.), (.5, 0., b), b*b), math.pi/2 - 2.**-41, .25, 1, "left_square")
    for t in (2.**-53, 2.**-40, 2.**-20):
        lo, hi = curve.bounds(0., t)
        assert np.all(lo <= curve.evaluate(t)) and np.all(curve.evaluate(t) <= hi)
    a = 2.**-30
    matrix = (0., 0., 0., 0., 0., -(1 - 2*a)/2, 0., -(1 - 2*a)/2, a)
    curve = QuadricIntersectionCurve(pipe, QuadricSupport("general", matrix=matrix, linear=(.5, 0., .5), constant=a),
                                     math.pi/2, .25, 1, "left_square")
    t = float.fromhex("0x1.0000000000001p-67")
    assert abs(curve.evaluate(t)[2] - curve.evaluate(math.nextafter(t, 1.))[2]) < 1e-15


def test_only_the_points_beside_a_fold_on_the_base_curve_change(monkeypatch):
    import anygeometry.quadric_curves as module
    main, branch = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 10., 20.), Cylinder((-20., 0., 0.), (1., 0., 0.), (0., 1., 0.), 2.5, 40.)
    curves = [curve for curve in charts_support(main, branch).curves if curve.parameterization != "linear"]
    stations = np.linspace(0., 1., 201)
    new = [curve.evaluate(stations) for curve in curves]
    monkeypatch.setattr(module, "base_fold", lambda fs, anchor: False)
    changed = 0
    for curve, points in zip(curves, new):
        same = np.all(points == curve.evaluate(stations), axis=1)
        far = np.abs(curve._chart(stations)[3]) > module.BASE_SPAN
        assert np.all(same[far]) and np.any(far)
        changed += int(np.sum(~same))
    assert changed


def test_the_direct_form_is_not_taken_where_it_is_the_worse_one():
    """A fold on the base curve, but: overflowing coefficients with a tiny A, a cone, and a curve that ends in c = 0 far
    from its fold. All three published their exact end point and still do."""
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    pipe = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 4.)

    def curve(first, xx, xy, xz, zz, linear, start, sweep):
        matrix = (xx, xy/2, xz/2, xy/2, 0., 0., xz/2, 0., zz)
        return QuadricIntersectionCurve(first, QuadricSupport("general", matrix=matrix, linear=linear, constant=0.),
                                        start, sweep, 1, "left_square")
    none, start = (0., 0., 0.), -math.pi/2 + 2.**-41
    assert curve(pipe, 0., 2.**1020, 2.**-10, 2.**-1046, none, start, -start).evaluate(1.)[2] == 0.
    assert curve(pipe, 0., 1., 2.**-24, 1., none, -math.pi/2, math.pi/2).evaluate(1.)[2] == 0.
    cone, start = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2., 1.), -math.pi - 2.**-42
    assert np.array_equal(curve(cone, 0., 0., 0., 1., (0., .5, 0.), start, -start).evaluate(1.), (1., 0., 0.))


def test_bounds_hold_both_forms_of_a_chart_with_two_different_folds():
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    b = 2.**-14
    support = QuadricSupport("general", matrix=(0., -.5, 0., -.5, b*b/4, b/2, 0., b/2, 1.), linear=(0., 0., 0.), constant=0.)
    curve = QuadricIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 4.), support, 0., math.pi/2 - 1e-13, 1,
                                     "both_sine")
    for low, high in ((math.nextafter(1., 0.), 1.), (0., 1.), (0., 1e-9), (.4, .6)):
        lo, hi = curve.bounds(low, high)
        for t in np.linspace(low, high, 50):
            assert np.all(lo <= curve.evaluate(float(t))) and np.all(curve.evaluate(float(t)) <= hi)


def _crossing(centre, start, sweep):
    """The curves of a unit pipe, ``sweep`` of it from ``start``, with a pipe of radius .6 along x through ``centre``."""
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 4., start, sweep)
    second = Cylinder((-2., *centre), (1, 0, 0), (0, 1, 0), .6, 4.)
    return [curve for curve in charts_support(first, second).curves if curve.parameterization != "linear"]


@pytest.mark.parametrize("height", (-2.**-18, -2.**-23, -2.**-25, -2.**-27, -2.**-30))
def test_a_chart_clipped_just_before_its_fold_ends_at_the_edge_of_the_patch(height):
    """The patch ends height**2 before the fold, 1.5e-11 rad and less, and its end point is the lower edge, z = 0.
    From about sqrt(eps) of the size on, the edge and the fold are one point to rounding."""
    curves = _crossing((0., height), 0., math.asin(math.sqrt(.36 - height**2)))
    ends = [curve.evaluate(1.)[2] for curve in curves if curve.parameterization == "right_square"]
    assert ends and min(abs(z) for z in ends) < 2e-8 and min(ends) > -4e-9


@pytest.mark.parametrize("height", (-2.**-18, -2.**-29, 0.))
def test_bounds_hold_the_first_points_past_the_span(height):
    from anygeometry.quadric_curves import BASE_SPAN, base_fold
    curves = _crossing((0., height), float.fromhex("0x1.702cb6d2eb6b0p-4"), float.fromhex("0x1.1b7363580c80bp-1"))
    t = float.fromhex("0x1.ea7f03db22d0ep-1")
    assert curves
    for curve in curves:
        direct = base_fold(curve.plan().floats(), curve.start_angle + curve.sweep_angle)
        assert direct == (height > -2.**-20)
        far = [abs(float(curve._chart(np.asarray([t + k * 2.**-53]))[3][0])) > BASE_SPAN for k in (-6, 6)]
        assert far == [True, False] or not direct
        for low in (t, *(t + k * 2.**-53 for k in range(-6, 7))):
            lo, hi = curve.bounds(low, math.nextafter(low, 1.))
            assert np.all(lo <= curve.evaluate(low)) and np.all(curve.evaluate(low) <= hi)


@pytest.mark.parametrize("height", (0., -1e-10))
def test_nearly_tangent_pipes_and_their_slices_end_at_the_fold(height):
    """The folds lie 1.4e-4 rad beside the tangent ruling; a slice that keeps the fold keeps its point."""
    curves = _crossing((.4 - 1e-8, height), -.4, 2.)
    assert curves
    for curve in curves:
        for end in ((1.,) if curve.parameterization == "right_square" else (0., 1.) if curve.parameterization == "both_sine" else (0.,)):
            point = curve.evaluate(end)
            assert abs(math.hypot(point[1] - .4 + 1e-8, point[2] - height) - .6) < 1e-14
            if abs(point[1]) > .5:
                assert abs(point[2] - height) < 1e-7
            for cut in (.3, .9, .999):
                part = curve.subcurve(end, 1 - cut if end == 0. else cut)
                assert np.max(np.abs(part.evaluate(0.) - point)) < 1e-14


@pytest.mark.parametrize("radius,height,tolerance", ((5*2.**-26, -3*2.**-26, 2e-8), (9e-9, -5e-9, 2e-9), (2.**-21, -2.**-27, 1e-9)))
def test_a_small_pipe_clipped_beside_the_base_curve_ends_on_both_supports(radius, height, tolerance):
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 4., 0., math.asin(math.sqrt(radius**2 - height**2)))
    curves = charts_support(first, Cylinder((-2., 0., height), (1, 0, 0), (0, 1, 0), radius, 4.), tolerance=tolerance).curves
    ends = [curve.evaluate_checked(1., 1e-10) for curve in curves if curve.parameterization == "right_square"]
    assert ends and all(abs(end[2]) < 1e-15 for end in ends)


def test_the_edge_of_a_patch_beside_a_fold_of_a_much_smaller_pipe_ends_on_both_supports():
    """The edge lies 1.7e-10 rad before the fold; b^2 and 4ac are both rounding there."""
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2., math.asin(.75), math.asin(.75 + 1.1e-6 - 1.125e-10) - math.asin(.75))
    curves = charts_support(first, Cylinder((-1., .75, -5.3e-9), (1, 0, 0), (0, 1, 0), 1.1e-6, 3.), tolerance=2e-9).curves
    ends = [curve.evaluate_checked(1., 1e-10) for curve in curves if curve.parameterization == "right_square"]
    assert ends


@pytest.mark.parametrize("height", (-2e-8, -1e-7, 1e-7, 1e-6, -2e-6))
@pytest.mark.parametrize("clipped", (False, True))
def test_bounds_hold_the_end_of_a_curve_whose_fold_lies_beside_the_base_curve(height, clipped):
    sweep = math.asin(math.sqrt(.36 - height**2)) if clipped else 1.2
    curves = _crossing((0., height), -.1, sweep + .1)
    assert curves
    for curve in curves:
        for low, high in ((0., 1.), (0., 2.**-37), (1 - 2.**-37, 1.), (0., 1e-9), (1 - 1e-9, 1.), (0., 1e-3), (.999, 1.)):
            lo, hi = curve.bounds(low, high)
            points = curve.evaluate(np.linspace(low, high, 9))
            assert np.all(lo <= points) and np.all(points <= hi)
            assert high - low > .5 or np.all(hi - lo < .1)


@pytest.mark.parametrize("gap", (1e-15, 1e-13, 1e-12, 1e-11))
def test_a_patch_that_ends_just_before_a_fold_on_the_base_curve_gives_an_end_on_both_supports(gap):
    """The builder takes an edge within the tolerance of a fold for the fold; the end is off by no more than that."""
    curves = _crossing((0., 0.), 0., math.asin(.6) - gap)
    ends = [curve.evaluate(1.) for curve in curves if curve.parameterization == "right_square"]
    assert ends and all(abs(math.hypot(end[1], end[2]) - .6) <= gap + 1e-15 for end in ends)


def test_bounds_hold_a_coarsely_clipped_curve_and_are_not_needlessly_wide():
    def curve(radius, height, sweep, **options):
        first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2., 0., sweep)
        curves = charts_support(first, Cylinder((-1., 0., height), (1, 0, 0), (0, 1, 0), radius, 3.), **options).curves
        return [curve for curve in curves if curve.parameterization == "right_square"]
    # (radius, height, sweep, options, span, widest box allowed in z)
    for radius, height, sweep, options, low, width in (
            (.6, -.0005, math.asin(math.sqrt(.36 - .0005**2)), dict(tolerance=1e-6), .999, .01),   # tolerance above the gap
            (.55, -1e-9, 1.4, {}, 0., .8),                                                         # crosses the end of the span
            (.6, -1e-10, math.asin(.6) - 5e-11, {}, 1 - 2.**-37, 1e-9)):                           # only the direct root
        curves = curve(radius, height, sweep, **options)
        assert curves
        for item in curves:
            lo, hi = item.bounds(low, 1.)
            points = item.evaluate(np.linspace(low, 1., 101))
            assert np.all(lo <= points) and np.all(points <= hi)
            assert hi[2] - lo[2] < width


def test_bounds_hold_the_points_of_an_array_and_of_clipped_patches():
    def curves(radius, height, start, stop, tolerance):
        first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2., start, stop - start)
        found = charts_support(first, Cylinder((-1., 0., height), (1, 0, 0), (0, 1, 0), radius, 3.), tolerance=tolerance).curves
        return [curve for curve in found if curve.parameterization != "linear"]
    cases = ((curves(.1, -7e-9, 0., math.asin(.1) - 1e-13, 1e-6), 1 - 1e-12),
             (curves(.6, .00035, math.asin(.6) - .00035**2/2.4, math.asin(.6) - 4e-14, 1e-9), .999999),
             (curves(.1, -2e-8, 0., math.asin(.1) - 1e-8, 1e-6), 0.))
    for found, low in cases:
        assert found
        for curve in found:
            lo, hi = curve.bounds(low, 1.)
            stations = np.linspace(low, 1., 33)
            for points in (curve.evaluate(stations), np.array([curve.evaluate(float(t)) for t in stations])):
                assert np.all(lo - 1e-12 <= points) and np.all(points <= hi + 1e-12)
            assert hi[2] - lo[2] < .15


def test_bounds_of_one_point_hold_it_one_by_one_and_as_an_array():
    first = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 2., 0., math.asin(.1) - 1e-13)
    curves = charts_support(first, Cylinder((-1., 0., -7e-9), (1, 0, 0), (0, 1, 0), .1, 3.), tolerance=1e-6).curves
    curves = [curve for curve in curves if curve.parameterization == "right_square"]
    assert curves
    for curve in curves:
        lo, hi = curve.bounds(1., 1.)
        for point in (curve.evaluate(1.), curve.evaluate(np.array([1.]))[0]):
            assert np.all(lo <= point) and np.all(point <= hi)


def _moved_back(origin, angle=.3):
    matrix = np.eye(4)
    matrix[:2, :2] = [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    matrix[:3, 3] = -matrix[:3, :3] @ np.asarray(origin)
    return matrix


def _assert_bounds_hold(curve, parameters, spans):
    for lower, upper in [(t, t) for t in parameters] + spans:
        lo, hi = curve.bounds(lower, upper)
        inside = np.linspace(lower, upper, 9)
        for points in ([curve.evaluate(float(t)) for t in inside], curve.evaluate(inside),
                       curve.evaluate(np.concatenate(([0.], inside)))[1:]):
            assert np.all(lo <= points) and np.all(points <= hi), (lower, upper)


def _far_curves(u):
    second = Cylinder((u - 1, u, u), (1, 0, 0), (0, 1, 0), .6, 3.)
    wall = ExtrudedSurface(BezierDirectrix(((u + 2, u - 1, u - 1), (u, u, u - 1), (u + 2, u + 1, u - 1))), (0., 0., 4.))
    return [*charts_support(Cylinder((u, u, u), (0, 0, 1), (1, 0, 0), 1., 2., 0., .7), second, tolerance=1e-6).curves,
            *bezier_quadric_support(wall, second, tolerance=1e-6).curves]


@pytest.mark.parametrize("exponent", (14, 20, 26))
def test_bounds_of_a_curve_moved_back_from_far_away_hold_its_points(exponent):
    # The curve keeps its first frame, so the rounding of the large coordinates stays in the small ones.
    u = 2. ** exponent
    curves = _far_curves(u)
    assert {type(curve).__name__ for curve in curves} >= {"QuadricIntersectionCurve", "BezierQuadricCurve"}
    stations = [0., 1., 1 - 2. ** -16, .37] + [float(t) for t in np.random.default_rng(5).random(60)]
    for curve in curves:
        _assert_bounds_hold(curve.transformed(_moved_back((u, u, u))), stations, [(t, min(1., t + 1e-3)) for t in stations[4:]])


@pytest.mark.parametrize("scale, shift, shear", ((2. ** 1009, -2. ** 1023, 0.), (1., 1e-300, 0.), (1., 0., 1e-300)))
def test_the_margin_of_a_carried_curve_neither_overflows_nor_warns(scale, shift, shear):
    matrix = np.eye(4)
    matrix[0, 0], matrix[0, 3], matrix[0, 1] = scale, shift, shear
    for curve in _far_curves(2. ** 14):
        for span in ((.37, .37), (.37, .371)):
            with np.errstate(all="raise"):
                assert np.all(np.isfinite(curve.transformed(matrix).bounds(*span)))


def test_the_second_evaluation_of_a_single_point_reports_nothing():
    matrix = np.eye(4)
    matrix[1] = 2.9711804337531495e-308, -3.4951697914501357e-308, 0., 1.2874782103050748e-201
    curve = _far_curves(1.)[0].transformed(matrix)                                   # an array underflows here, the point does not
    with np.errstate(all="raise"):
        assert np.all(np.isfinite(curve.bounds(.37, .37)))


def test_a_carried_curve_without_a_finite_box_gives_no_further_warning():
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    pole = QuadricSupport("general", matrix=(0., 0., .5, 0., 0., 0., .5, 0., 0.), linear=(0., 0., 0.), constant=-1.)    # x z = 1
    first = ruled_support(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 1., 1.))
    curve = QuadricIntersectionCurve(first, pole, 0., math.nextafter(math.pi / 2, 0.))
    assert np.all(np.isinf(curve.bounds()))
    matrix = np.eye(4)
    matrix[2, 3] = 1.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        curve.transformed(matrix).bounds()
    assert len(caught) <= 2                                                          # those of carrying the infinite box itself
