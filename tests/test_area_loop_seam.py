"""``MaterialDomain.area_loop`` across the seam of a full-turn cylinder or cone: one loop, one continuous lift.

Every edge is lifted to the chart copy of its own middle. Where neighbours are on different copies the area was off by a
multiple of the joint's height, with the wrong sign at times, and ``arrange_material`` answered with it. The true areas
here are shoelace sums of the outline's corners in the unrolled chart, which knows no seam."""
import math
import random

import numpy as np
import pytest

from anygeometry import CylinderIntersectionCurve, GeometryModel, material_arrangement
from anygeometry.arrangement_geometry import LinePath
from anygeometry.entities import OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import authored_reading
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cone, Cylinder
from test_probe_long_step import arc

HEIGHT, TURN = 3., math.tau
NOTCHED = [(-.7, .3), (.9, .3), (.9, 2.), (.4, 2.), (.4, .9), (-.7, .9)]
SLANT = math.hypot(HEIGHT, 1.2)


def radius(kind, z):
    return 2.-.4*z if kind == "cone" else 2.


def support(kind, seam, sweep=TURN):
    frame = (0, 0, 0), (0, 0, 1), (1, 0, 0)
    return Cone(*frame, 2., .8, HEIGHT, seam, sweep) if kind == "cone" else Cylinder(*frame, 2., HEIGHT, seam, sweep)


def loop_of(kind, points, backwards=lambda k: False):
    """Closed loop of rulings and circles through ``(angle, height)``; ``backwards(k)``: arc ``k`` is a reversed copy."""
    edges = []
    for k, ((a, z), (b, w)) in enumerate(zip(points, [*points[1:], points[0]], strict=True)):
        if z == w:
            edge = arc(radius(kind, z), b, a, z).subcurve(1., 0.) if backwards(k) else arc(radius(kind, z), a, b, z)
        else:
            edge = LinePath(*((radius(kind, h)*math.cos(t), radius(kind, h)*math.sin(t), h) for t, h in ((a, z), (b, w))))
        edges.append(ArrangementPath(edge))
    return tuple(edges)


def shoelace(points):
    """Signed area in ``angle * height``."""
    return .5*sum(a*w-b*z for (a, z), (b, w) in zip(points, [*points[1:], points[0]], strict=True))


def native(points, sweep=TURN):
    return shoelace(points)/(sweep*HEIGHT)


def world(kind, points):
    """Signed physical area: the integral of ``-R(z) d(angle)`` along the outline, ``R`` the antiderivative of the radius."""
    primitive = (lambda z: (2.*z-.2*z*z)*SLANT/HEIGHT) if kind == "cone" else (lambda z: 2.*z)
    return -sum(primitive(z)*(b-a) for (a, z), (b, w) in zip(points, [*points[1:], points[0]], strict=True) if z == w)


def starts(points):
    """The outline from every edge, both ways round."""
    for way in (points, points[::-1]):
        for k in range(len(way)):
            yield way[k:]+way[:k]


def staircase(r, *, width=None):
    a, n = r.uniform(-3., 3.), r.randint(1, 5)
    w = r.uniform(.2, 1.) if width is None else width/n
    points = [(a+w*(k+side), z) for k in range(n) for z in (r.uniform(.1, 1.2),) for side in (0, 1)]
    tops = [r.uniform(1.4, 2.9) for _ in range(r.randint(2 if n*w > 3. else 1, 3))]
    step = n*w/len(tops)
    points += [(a+step*(k+side), tops[k]) for k in reversed(range(len(tops))) for side in (1, 0)]
    points = points[::-1] if r.random() < .5 else points
    k = r.randrange(len(points))
    return points[k:]+points[:k]


def arranged(kind, seam, loops, traces=(), sweep=TURN):
    domain = MaterialDomain(1, support(kind, seam, sweep), tuple(loops))
    return domain, arrange_material(domain, traces, tolerance=1e-7, area_tolerance=1e-8)


KINDS = pytest.mark.parametrize("kind", ["cylinder", "cone"])


@KINDS
@pytest.mark.parametrize("sweep", [TURN, -TURN])
@pytest.mark.parametrize("backwards", [False, True])
def test_the_area_is_that_of_the_outline_from_every_start_edge(kind, sweep, backwards):
    """The seam outside, inside, on a corner and on either side of an edge's middle."""
    for seam in (2., 0., .4, -.7, .9, .1-1e-9, .1+1e-9, -.15, .65):
        face = support(kind, seam, sweep)
        for points in starts(NOTCHED):
            loop = loop_of(kind, points, lambda k: backwards)
            domain = MaterialDomain(1, face, (loop,))
            assert domain.area_loop(loop, 1e-10) == pytest.approx(native(points, sweep), abs=1e-12)
            sign = 1. if sweep > 0 else -1.
            assert domain.world_area_loop(loop, 1e-9) == pytest.approx(sign*world(kind, points), abs=1e-10)


@KINDS
def test_random_uncut_outlines_have_the_right_area_and_side(kind):
    r = random.Random(11)
    for _ in range(40):
        points, seam = staircase(r), r.uniform(0., TURN)
        domain, found = arranged(kind, seam, [loop_of(kind, points, lambda k: r.random() < .5)])
        assert len(found.cells) == 1
        assert found.area == pytest.approx(abs(native(points)), abs=1e-10)
        assert (found.orientation > 0) == (native(points) > 0)
        assert domain.material_world_area(found) == pytest.approx(abs(world(kind, points)), abs=1e-8)
        assert domain.original_world_area(1e-9) == pytest.approx(abs(world(kind, points)), abs=1e-8)


@KINDS
def test_the_notched_outline_of_the_finding(kind):
    """Three quarters of a turn wide and the seam at zero: 0.0577 of the chart was answered, 0.4773 is true."""
    points = [(.5+3.2*k, .4) for k in range(2)]+[(3.7, 1.9), (2.9, 1.9), (2.9, .9), (1.6, .9), (1.6, 1.9), (.5, 1.9)]
    for turn in (0., 2.4, 3.5):
        moved = [(a-turn, z) for a, z in points]
        for way in starts(moved):
            _, found = arranged(kind, 0., [loop_of(kind, way)])
            assert found.area == pytest.approx(abs(native(way)), abs=1e-10)


@KINDS
def test_cut_faces_with_holes_conserve_the_right_area(kind):
    """The rings and the ruling cut the face through the seam; each cell's own area is right as well."""
    r = random.Random(5)
    for _ in range(12):
        a, width, seam = r.uniform(-3., 3.), r.uniform(1., 2.9), r.uniform(0., TURN)
        outer = [(a, .1), (a+width, .1), (a+width, 2.9), (a, 2.9)]
        x, w = a+width*r.uniform(.05, .3), width*r.uniform(.2, .6)
        hole = [(x, .4), (x+w, .4), (x+w, .8), (x+.4*w, .8), (x+.4*w, 1.1), (x, 1.1)]
        outer, hole = (r.choice(list(starts(points))) for points in (outer, hole))
        at = a+width*r.uniform(.1, .9)
        ruling = loop_of(kind, [(at, 1.5), (at, 2.9)])[0]
        cuts = [ArrangementPath(arc(radius(kind, 1.5), a, a+width, 1.5)), ruling]
        domain, found = arranged(kind, seam, [loop_of(kind, outer), loop_of(kind, hole)], cuts)
        assert found.area == pytest.approx(abs(native(outer))-abs(native(hole)), abs=1e-10)
        assert (found.orientation > 0) == (native(outer) > 0)
        areas = sorted(abs(domain.area_loop([ArrangementPath(found.paths[e].curve if forward else
                                                             found.paths[e].curve.subcurve(1., 0.))
                                             for e, forward in cell.outer], 1e-10))*TURN*HEIGHT for cell in found.cells)
        assert areas == pytest.approx(sorted([width*1.4, (at-a)*1.4, (a+width-at)*1.4]), abs=1e-8)
        assert sorted(len(cell.holes) for cell in found.cells) == [0, 0, 1]


def test_an_oblique_section_across_the_seam():
    """The top is ``2 + .3 cos(angle)``: not constant in height along the edge the seam cuts."""
    for first, last in ((-1., 1.2), (-2.5, .4), (-.2, 2.6)):
        low, high = arc(2., first, last, .5), arc(2., first, last, 2., .3/2.)
        ends = [tuple(edge.evaluate(t)) for edge, t in ((low, 1.), (high, 1.), (high, 0.), (low, 0.))]
        edges = [low, LinePath(*ends[:2]), high.subcurve(1., 0.), LinePath(*ends[2:])]
        true = (1.5*(last-first)+.15*(math.sin(last)-math.sin(first)))/(TURN*HEIGHT)
        for k in range(4):
            loop = tuple(ArrangementPath(edge) for edge in edges[k:]+edges[:k])
            for seam in (0., .1, 3.):
                _, found = arranged("cylinder", seam, [loop])
                assert found.area == pytest.approx(true, abs=1e-9) and found.orientation == 1


def test_exact_cylinder_curves_across_the_seam():
    """Edges of an exact cylinder pair, arranged on main's route: the area is the same wherever the seam is."""
    second = Cylinder((0, -1.5, 0), (0, 1, 0), (1, 0, 0), 1, 3)
    for seam in (1., 5., 5.6, 5.9, 6.2):
        face = Cylinder((0, 0, -1.5), (0, 0, 1), (1, 0, 0), 1, 3, seam, TURN)
        lower, upper = (CylinderIntersectionCurve(face, second, 7*math.pi/4, .24*math.pi, side) for side in (-1, 1))
        edges = [LinePath(tuple(upper.evaluate(0.)), tuple(lower.evaluate(0.))), lower.subcurve(0., .5),
                 lower.subcurve(.5, 1.), LinePath(tuple(lower.evaluate(1.)), tuple(upper.evaluate(1.))),
                 upper.subcurve(1., .5), upper.subcurve(.5, 0.)]
        true = 2.*(math.cos(.01*math.pi)-math.cos(math.pi/4))/(TURN*HEIGHT)
        for k in range(len(edges)):
            loop = tuple(ArrangementPath(edge) for edge in edges[k:]+edges[:k])
            domain = MaterialDomain(1, face, (loop,))
            found = material_arrangement._run_in_frame(domain, "main", lambda: domain.area_loop(loop, 1e-10))
            assert abs(found) == pytest.approx(true, abs=1e-9)


@KINDS
@pytest.mark.parametrize("count", [1, 2, 3])
def test_a_whole_tube_along_its_seam_edge(kind, count):
    """The seam edge is walked up and down: its two uses are a turn apart."""
    for seam in (0., .3):
        low, high = ([arc(radius(kind, z), seam+TURN*k/count, seam+TURN*(k+1)/count, z) for k in range(count)]
                     for z in (0., 3.))
        up = LinePath(tuple(low[0].evaluate(0.)), tuple(high[0].evaluate(0.)))
        for down in (up.subcurve(1., 0.), LinePath(up.end, up.start)):
            tube = [*low, up, *(edge.subcurve(1., 0.) for edge in reversed(high)), down]
            for k in range(len(tube)):
                loop = tuple(ArrangementPath(edge) for edge in tube[k:]+tube[:k])
                assert MaterialDomain(1, support(kind, seam), (loop,)).area_loop(loop, 1e-10) == pytest.approx(1., abs=1e-12)


@KINDS
def test_a_loop_round_the_axis_has_no_area(kind):
    ring = [(.5, 1.), (2., 1.), (2., 2.), (4., 2.), (4., 1.), (.5+TURN, 1.)]
    for points in (ring, ring[::-1]):
        loop = loop_of(kind, points)[:-1]
        for k in range(len(loop)):
            turned = loop[k:]+loop[:k]
            domain = MaterialDomain(1, support(kind, .2), (turned,))
            with pytest.raises(TrimMembershipRefusal, match="winds around the full-turn chart"):
                domain.area_loop(turned, 1e-9)
            with pytest.raises(GeometryError):
                arrange_material(domain, (), tolerance=1e-7, area_tolerance=1e-8)
    circle = (ArrangementPath(arc(radius(kind, 1.), .3, .3+TURN, 1.)),)
    with pytest.raises(TrimMembershipRefusal, match="winds around the full-turn chart"):
        MaterialDomain(1, support(kind, 0.), (circle,)).area_loop(circle, 1e-9)


@KINDS
def test_edges_that_do_not_meet_are_not_lifted(kind):
    """A gap of a quarter turn or more does not say which copy the next edge is on."""
    def area(gap):
        loop = loop_of(kind, NOTCHED[:2])[:1]+loop_of(kind, [(.9+gap, 2.), (-.7, 2.)])[:1]
        return MaterialDomain(1, support(kind, 2.), (loop,)).area_loop(loop, 1e-9)
    assert math.isfinite(area(.2*TURN))
    for gap in (.3*TURN, .5*TURN):
        with pytest.raises(TrimMembershipRefusal, match="cannot close within the band"):
            area(gap)


def test_a_chart_point_that_is_not_a_number_is_refused(monkeypatch):
    loop = loop_of("cylinder", NOTCHED)
    domain = MaterialDomain(1, support("cylinder", 2.), (loop,))
    original = MaterialDomain.uv
    monkeypatch.setattr(MaterialDomain, "uv", lambda self, curve, t: (
        (math.nan, .5) if curve is loop[2].curve and t == 1. else original(self, curve, t)))
    with pytest.raises(TrimMembershipRefusal, match="cannot close within the band"):
        domain.area_loop(loop, 1e-9)


@pytest.mark.parametrize("radii", [(0., 2.), (2., 0.)])
def test_the_tip_of_a_cone_takes_up_the_turns(radii):
    """The angle is free at the tip; the seam changes nothing about a loop through it, also not a wide one."""
    base, tip = (3., 0.) if radii[0] == 0. else (0., 3.)
    for width in (1.6, 2.9, 5.5):
        edge = arc(2., -.6, -.6+width, base)
        ends = [tuple(edge.evaluate(t)) for t in (1., 0.)]
        loop = [edge, LinePath(ends[0], (0., 0., tip)), LinePath((0., 0., tip), ends[1])]
        for k in range(3):
            turned = tuple(ArrangementPath(e) for e in loop[k:]+loop[:k])
            def area(seam, turned=turned):
                cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), *radii, HEIGHT, seam, TURN)
                return MaterialDomain(1, cone, (turned,)).area_loop(turned, 1e-10)
            if tip == 0.:
                assert area(-.7) == pytest.approx(-width/TURN, abs=1e-12)
            for seam in (0., .3, -.6+.5*width-.01, -.6+.5*width+.01, width-.7):
                assert area(seam) == pytest.approx(area(-.7), abs=1e-12)


def test_a_loop_through_the_tip_runs_at_most_once_round():
    """The tip does not hide a loop that goes round the axis and on; the whole slit cone is still one face."""
    def area(first, *angles):
        rim = [arc(2., a, b, 3.) for a, b in zip((first, *angles), angles)]
        ends = [tuple(edge.evaluate(t)) for edge, t in ((rim[0], 0.), (rim[-1], 1.))]
        loop = [LinePath((0., 0., 0.), ends[0]), *rim, LinePath(ends[1], (0., 0., 0.))]
        results = []
        for k in range(len(loop)):
            turned = tuple(ArrangementPath(edge) for edge in loop[k:]+loop[:k])
            cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0., 2., HEIGHT, 0., TURN)
            results.append(MaterialDomain(1, cone, (turned,)).area_loop(turned, 1e-10))
        return results
    for first in (0., .3):
        assert area(first, first+4., first+TURN) == pytest.approx([-1.]*4, abs=1e-12)
        assert area(first, first+4., first+6.) == pytest.approx([-6./TURN]*4, abs=1e-12)
        for more in (.01, 1., 3.):
            with pytest.raises(TrimMembershipRefusal, match="winds around the full-turn chart"):
                area(first, first+4., first+TURN+more)


def test_the_physical_area_of_a_cone_reads_no_chart_point(monkeypatch):
    """It needs no lift, so an edge that has none on a full turn does not take its answer away."""
    monkeypatch.setattr(MaterialDomain, "uv", lambda *a: pytest.fail("a chart point was read"))
    loop = loop_of("cone", NOTCHED)
    assert MaterialDomain(1, support("cone", 0.), (loop,)).world_area_loop(loop, 1e-9) == pytest.approx(
        world("cone", NOTCHED), abs=1e-10)


def plain_area(domain, loop, tolerance):
    """The integral with the ends as they are lifted, no joint looked at."""
    face = domain.support

    def integrand(curve, parameters):
        point, rate = curve.evaluate(parameters)-face.origin, curve.derivative(parameters)
        v = point @ face.axis/face.height
        if type(face) is Cylinder:
            v = np.asarray([face.local_uv(p)[1] for p in curve.evaluate(parameters)])
        x, y = point @ face.radial_direction, point @ face.circumferential_direction
        dx, dy = rate @ face.radial_direction, rate @ face.circumferential_direction
        return -v*((x*dy-y*dx)/(x*x+y*y)/face.sweep_angle)

    def boundary(curve):
        first, last = domain.uv(curve, 0.), domain.uv(curve, 1.)
        return .5*(last[0]*last[1]-first[0]*first[1])
    return material_arrangement._integrate_loop(loop, boundary, integrand, tolerance, orient=authored_reading)


@KINDS
def test_loops_off_the_seam_keep_their_bits(kind):
    r = random.Random(2)
    for sweep in (TURN, -TURN, 2.9, -4.):
        for _ in range(10):
            points = staircase(r, width=min(2.5, .9*abs(sweep)))
            low, high = min(a for a, _ in points), max(a for a, _ in points)
            loop = loop_of(kind, points, lambda k: r.random() < .5)
            domain = MaterialDomain(1, support(kind, low-.05 if sweep > 0 else high+.05, sweep), (loop,))
            found = domain.area_loop(loop, 1e-10)
            assert float(found).hex() == float(plain_area(domain, loop, 1e-10)).hex()
            assert found == pytest.approx(native(points, sweep), abs=1e-12)


@pytest.mark.parametrize("route", ["build", "set_face_surface"])
def test_a_model_still_refuses_a_face_across_the_seam(route):
    """The model's own check of a face is as it was (whether to accept such a face is another decision)."""
    model, corners = GeometryModel(), [(-.7, .3), (.9, .3), (.9, 2.), (-.7, 2.)]
    def at(a, z):
        return model.add_point(2.*math.cos(a), 2.*math.sin(a), z)
    vertices = [at(*point) for point in corners]
    edges = [model.add_arc(vertices[0], at(.1, .3), vertices[1]), model.add_line(vertices[1], vertices[2]),
             model.add_arc(vertices[2], at(.1, 2.), vertices[3]), model.add_line(vertices[3], vertices[0])]
    loop = [OrientedEdge(edge, True) for edge in edges]
    with pytest.raises(GeometryError, match="self-intersects"):
        if route == "build":
            model.add_face_from_loop(loop, surface=support("cylinder", 0.))
        else:
            face = model.add_face_from_loop(loop, surface=support("cylinder", -1., 2.5))
            model.set_face_surface(face, support("cylinder", 0.))
