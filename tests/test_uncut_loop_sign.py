"""An uncut stored loop of a cylinder or cone face: the sign of its area tells the material side, no probe is made.

The probe could only confirm the sign or not decide. These tests pin which faces only the probe refused (valid ones with a
part a few tolerances wide), that every faulty loop is still refused by a check that is not the probe, and that a loop
across the seam of its chart, whose area ``area_loop`` can get wrong in size and sign, is left to the probe."""
import math
import random

import pytest

from anygeometry import material_arrangement, r4_angular_loop
from anygeometry.arrangement_geometry import LinePath
from anygeometry.errors import GeometryError
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.surfaces import Cone, Cylinder
from test_probe_long_step import FACES, arc, box, counted, holed, plate, sector

RADIUS, HEIGHT, TOLERANCE = 2., 3., 1e-6


def outline(points):
    """Closed loop of rulings and circular arcs through chart points ``(angle, height)``."""
    edges = []
    for (a, z), (b, w) in zip(points, [*points[1:], points[0]], strict=True):
        edges.append(arc(RADIUS, a, b, z) if z == w else
                     LinePath((RADIUS*math.cos(a), RADIUS*math.sin(a), z), (RADIUS*math.cos(b), RADIUS*math.sin(b), w)))
    return tuple(ArrangementPath(edge) for edge in edges)


def starts(points):
    """The outline from every edge, in both directions."""
    for way in (points, points[::-1]):
        for k in range(len(way)):
            yield outline(way[k:]+way[:k])


def answer(loop, *, tolerance=TOLERANCE, start=0., **options):
    domain = MaterialDomain(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), RADIUS, HEIGHT, start, math.tau), (loop,))
    try:
        result = arrange_material(domain, (), tolerance=tolerance, area_tolerance=1e-8, **options)
    except GeometryError as error:
        return "refused", str(error)
    return "cells", len(result.cells), result.area, result.orientation


@pytest.fixture
def as_main(monkeypatch):
    def run(function, *arguments, **options):
        with monkeypatch.context() as patch:
            patch.setattr(material_arrangement, "_SIGN_AREA", math.inf)
            return function(*arguments, **options)
    return run


@pytest.fixture
def probes(monkeypatch):
    """Every probe asked for, also one that refuses."""
    calls, original = [], r4_angular_loop.certified_left_probe
    monkeypatch.setattr(r4_angular_loop, "certified_left_probe",
                        lambda *arguments, **options: calls.append(arguments) or original(*arguments, **options))
    return calls


@pytest.mark.parametrize("name", ["plate", "oblique", "clockwise", "cone", "full turn", "wide sector"])
def test_an_uncut_loop_is_answered_without_a_probe(name, probes, monkeypatch, as_main):
    def run():
        domain, traces = FACES[name]()
        result = arrange_material(domain, traces, tolerance=1e-8, area_tolerance=1e-8)
        return result.cells, result.area.hex(), result.orientation
    expected = as_main(run)
    assert len(probes) == 2
    del probes[:]
    questions = counted(monkeypatch, r4_angular_loop.AngularLoop, "classify")
    assert run() == expected
    assert probes == questions == []


def test_the_sign_is_shown_once_for_both_directions(monkeypatch):
    lifts = counted(monkeypatch, material_arrangement, "_one_lift")
    closed = counted(monkeypatch, r4_angular_loop.AngularLoop, "require_closed")
    assert answer(plate().boundaries[0])[0] == "cells"
    assert len(lifts) == len(closed) == 1


@pytest.mark.parametrize("name", ["holes", "cuts"])
def test_faces_with_holes_or_cuts_are_probed(name, probes):
    domain, traces = FACES[name]()
    arrange_material(domain, traces, tolerance=1e-8, area_tolerance=1e-8)
    assert len(probes) >= 4


D = 1e-3
FAULTY = {
    "eight": ([(.5, .4), (1.5, .4), (1.5, 1.4), (.8, 1.4), (.8, .1), (.5, .1)], "material conservation"),
    "eight, tiny lobe": ([(.5, .4), (1.5, .4), (1.5, 1.4), (.8, 1.4), (.8, .4-D), (.5, .4-D)], "material conservation"),
    "tiny lobe at a corner": ([(.5, .4), (1.5, .4), (1.5, 1.4), (.5-D, 1.4), (.5-D, .4+D), (.7, .4+D), (.7, .2), (.5, .2)],
                              "material conservation"),
    "touches a corner": ([(.5, .4), (1.5, .4), (1.5, 1.), (1., 1.), (1., 1.6), (2., 1.6), (2., 1.), (1.5, 1.), (1.5, 2.),
                          (.5, 2.)], "material conservation"),
    "doubles back": ([(.5, .4), (1.5, .4), (1.5, 1.4), (2., 1.4), (1.5, 1.4), (.5, 1.4)], "unresolved bridge"),
    "touches along an edge": ([(.5, .3), (2.5, .3), (2.5, 1.), (1., 1.), (2.5, 1.), (2.5, 2.), (.5, 2.)],
                              "unresolved bridge"),
    "nearer to itself than the tolerance": ([(.5, .3), (2.5, .3), (2.5, 1.), (1., 1.), (1., 1.+.5*TOLERANCE),
                                             (2.5, 1.+.5*TOLERANCE), (2.5, 2.), (.5, 2.)], "degenerate arrangement line"),
}


@pytest.mark.parametrize("name", FAULTY)
def test_a_loop_that_meets_itself_is_refused_from_every_start(name):
    points, reason = FAULTY[name]
    for loop in starts(points):
        kind, message, *_ = answer(loop)
        assert kind == "refused" and reason in message


def test_a_loop_round_the_axis_is_refused_as_before(probes, as_main):
    for first, height in ((.3, .5), (2., 1.7), (5., 1.)):
        loop = tuple(ArrangementPath(edge) for edge in (arc(RADIUS, first, first+3., height),
                                                        arc(RADIUS, first+3., first+math.tau, height)))
        now = answer(loop)
        assert now[0] == "refused" and "winds around the full-turn chart" in now[1]
        assert answer(loop) == as_main(answer, loop)


def test_an_open_loop_is_refused_as_before(as_main):
    for gap in (3*TOLERANCE, 1e-3):
        edges = list(outline([(.5, .4), (1.5, .4), (1.5, 1.4), (.5, 1.4)]))
        edges[3] = ArrangementPath(LinePath(edges[3].curve.start, (*edges[3].curve.end[:2], .4+gap)))
        now = answer(tuple(edges))
        assert now[0] == "refused" and now == as_main(answer, tuple(edges))


THIN = {
    "strip": lambda g: ([(.5, .4), (1.8, .4), (1.8, .4+g), (.5, .4+g)], 1.3*g),
    "narrow": lambda g: ([(.5, .4), (.5+g/RADIUS, .4), (.5+g/RADIUS, 2.), (.5, 2.)], 1.6*g/RADIUS),
    "neck": lambda g: ([(.5, .3), (2.5, .3), (2.5, 1.), (1., 1.), (1., 1.+g), (2.5, 1.+g), (2.5, 2.), (.5, 2.)],
                       2.*1.7-1.5*g),
    "notch": lambda g: ([(.5, .3), (2.5, .3), (2.5, 2.), (1.5+g/RADIUS, 2.), (1.5+g/RADIUS, .9), (1.5, .9), (1.5, 2.),
                         (.5, 2.)], 2.*1.7-1.1*g/RADIUS),
}


@pytest.mark.parametrize("name", THIN)
def test_a_valid_face_with_a_thin_part_is_answered(name, as_main):
    """CHANGED RESULT: some of these the probe refused; the area is that of the outline, in either direction."""
    before = set()
    for width in (1.5, 4.):
        points, area = THIN[name](width*TOLERANCE)
        for loop in starts(points):
            kind, cells, found, _ = answer(loop)
            assert (kind, cells) == ("cells", 1)
            assert math.isclose(found, area/(math.tau*HEIGHT), rel_tol=1e-6, abs_tol=1e-12)
            before.add(as_main(answer, loop)[0])
    assert "refused" in before


def signed(points):
    """The outline's area in the unit chart, from its corners alone."""
    pairs = zip(points, [*points[1:], points[0]], strict=True)
    return .5*sum(a*w-b*z for (a, z), (b, w) in pairs)/(math.tau*HEIGHT)


def test_a_loop_across_the_seam_is_probed_as_before(probes, monkeypatch, as_main):
    """The seam of the full turn anywhere: the sign is used only for an area that is right; the rest is main's answer.

    ``area_loop`` is off by a multiple of the height where neighbouring edges are lifted to different copies of the
    chart. The probe refuses the wrong sign; a wrong size with the right sign is main's answer too (known fault)."""
    r, seen = random.Random(1), {"sign": 0, "probe": 0, "refused": 0}
    lifts = counted(monkeypatch, material_arrangement, "_one_lift")
    for _ in range(40):
        a, w, n = r.uniform(-3., 3.), r.uniform(.2, 1.), r.randint(1, 5)
        points = [(a+w*(k+side), z) for k in range(n) for z in (r.uniform(.1, 1.2),) for side in (0, 1)]
        points += [(a+w*n, 2.), (a, 2.)]
        if r.random() < .5:
            points.reverse()
        k, seam = r.randrange(len(points)), r.uniform(0., math.tau)
        points = points[k:]+points[:k]
        loop = outline(points)
        expected = as_main(answer, loop, start=seam)
        del probes[:], lifts[:]
        found = answer(loop, start=seam)
        assert found == expected
        if probes:
            assert not any(result for _, _, result in lifts)
            seen["probe" if found[0] == "cells" else "refused"] += 1
        else:
            seen["sign"] += 1
            assert found[0] == "cells" and math.isclose(found[2], abs(signed(points)), rel_tol=1e-9)
            assert (found[3] > 0) == (signed(points) > 0)
    assert min(seen.values()) >= 3


def test_an_end_half_a_turn_from_the_middle_of_its_edge_is_not_placed():
    """Which copy of a full turn it is on is then a matter of rounding."""
    def lift(sweep):
        loop = outline([(.5, .4), (.5+sweep, .4), (.5+sweep, 2.), (.5, 2.)])
        support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), RADIUS, HEIGHT, .49, math.tau)
        return material_arrangement._one_lift(MaterialDomain(1, support, (loop,)), loop)
    assert lift(1.5) and lift(.95*math.tau) and not lift(.985*math.tau)


@pytest.mark.parametrize("ends, one", [
    (((.1, .4), (.4, .4), (.4, .1), (.1, .1)), True),
    (((.1, .4), (1.4, 1.4), (1.4, 1.1), (1.1, 1.1)), False),                     # the second joint and the last
    (((.1, .4), (.4, .7), (.7, 1.1)), False),                                    # only the last: once round
    (((.1, .4), (.4, .4), (.4, .1), (.1, math.nan)), False),
    (((.1, .595, .1), (.595, .1, .595)), False), (((.1, .595, .595), (.595, .1, .1)), False)])   # either end of an edge
def test_every_joint_and_both_ends_of_an_edge_are_compared(ends, one):
    """Edges stand for their two chart angles and, when it is not halfway, that of their middle."""
    from types import SimpleNamespace

    class Edge:
        def __init__(self, first, last, middle=None):
            self.ends, self.middle = (first, last), .5*(first+last) if middle is None else middle

        def evaluate(self, t):
            assert t == .5
            return self.middle
    domain = SimpleNamespace(uv=lambda curve, t: (curve.ends[int(t)], .5),
                             support=SimpleNamespace(sweep_angle=math.tau, local_uv=lambda point: (point, .5)))
    assert material_arrangement._one_lift(domain, [SimpleNamespace(curve=Edge(*pair)) for pair in ends]) is one


def test_a_very_small_face_is_probed(probes):
    side = 20*TOLERANCE
    answer(outline([(.5, .4), (.5+side, .4), (.5+side, .4+side), (.5, .4+side)]))
    assert len(probes) == 2


def test_an_area_within_the_area_tolerance_is_probed(probes):
    domain = plate()
    arrange_material(domain, (), tolerance=1e-8, area_tolerance=.9*domain.area_jacobian)
    assert len(probes) == 2


def test_an_explicit_predicate_budget_works_as_before(probes, as_main):
    loop = plate().boundaries[0]
    for budget in (1, 5, 10**6):
        expected = as_main(answer, loop, max_predicates=budget)
        count = len(probes)
        assert answer(loop, max_predicates=budget) == expected
        assert len(probes) == 2*count
        del probes[:]


def test_the_closure_check_can_be_cancelled(monkeypatch):
    class Stop(Exception):
        pass

    def stop(self, tolerance, check=None, **options):
        assert check is not None
        raise Stop
    monkeypatch.setattr(r4_angular_loop.AngularLoop, "require_closed", stop)
    with pytest.raises(Stop):
        answer(plate().boundaries[0])


def test_random_outlines_are_answered_as_before_or_were_refused(as_main):
    r, kinds = random.Random(3), {}
    for _ in range(24):
        a, low = r.uniform(.1, 6.), r.uniform(.1, 1.)
        steps, points, top = r.randint(1, 4), [], []
        for k in range(steps):
            left, right, base = a+.5*k, a+.5*(k+1), low+r.uniform(0., .6)
            points += [(left, base), (right, base)]
            top += [(left, base+r.choice((.2, .7, 3*TOLERANCE))+.6), (right, 0.)]
        points = [p for k, p in enumerate(points) if k == 0 or p != points[k-1]]
        points += [(points[-1][0], 2.5), (points[0][0], 2.5)]
        if r.random() < .5:
            points.reverse()
        k = r.randrange(len(points))
        loop = outline(points[k:]+points[:k])
        now, main = answer(loop), as_main(answer, loop)
        assert now == main or (main[0], now[0]) == ("refused", "cells")
        kinds[now[0]] = kinds.get(now[0], 0)+1
    assert kinds["cells"] >= 15


def test_holed_and_part_faces_still_agree_with_main(as_main):
    for domain in (holed(), sector(box(0., 2., 0., 3.)), sector(box(.2, 1.7, .3, 2.6, clockwise=True))):
        def run(domain=domain):
            result = arrange_material(domain, (), tolerance=1e-8, area_tolerance=1e-8)
            return result.cells, result.area.hex(), result.orientation
        assert run() == as_main(run)


def reversed_edges(loop):
    """The loop the other way round, every arc a reversed copy that knows its authored curve."""
    edges = tuple(ArrangementPath(path.curve.subcurve(1., 0.)) for path in reversed(loop))
    assert any(getattr(edge.curve, "reversal_of", None) is not None for edge in edges)
    return edges


@pytest.mark.parametrize("name", FAULTY)
def test_a_loop_of_reversed_edges_that_meets_itself_is_refused(name):
    points, reason = FAULTY[name]
    for loop in starts(points):
        kind, message, *_ = answer(reversed_edges(loop))
        assert kind == "refused" and reason in message


def test_a_simple_loop_of_reversed_edges_is_answered_by_the_sign(probes):
    points = [(.5, .3), (2.5, .3), (2.5, 2.), (1.5, 2.), (1.5, .9), (.5, .9)]
    for loop in starts(points):
        kind, cells, area, orientation = answer(reversed_edges(loop))
        assert (kind, cells, orientation) == ("cells", 1, -answer(loop)[3])
        assert math.isclose(area, abs(signed(points)), rel_tol=1e-9)
    assert probes == []


def cone_outline(points):
    """Closed loop of rulings and circles of a cone of radius ``2 - .2 z`` through ``(angle, height)``."""
    edges, radius = [], lambda z: 2.-.2*z
    for (a, z), (b, w) in zip(points, [*points[1:], points[0]], strict=True):
        edges.append(arc(radius(z), a, b, z) if z == w else
                     LinePath((radius(z)*math.cos(a), radius(z)*math.sin(a), z),
                              (radius(w)*math.cos(b), radius(w)*math.sin(b), w)))
    return tuple(ArrangementPath(edge) for edge in edges)


def on_cone(loop, sweep):
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 1.4, 3., 0., sweep)
    result = arrange_material(MaterialDomain(1, cone, (loop,)), (), tolerance=TOLERANCE, area_tolerance=1e-8)
    return len(result.cells), result.area, result.orientation


@pytest.mark.parametrize("sweep", [3., math.tau])
@pytest.mark.parametrize("name", FAULTY)
def test_a_loop_on_a_cone_that_meets_itself_is_refused(name, sweep):
    points = FAULTY[name][0]
    for way in (points, points[::-1]):
        for k in range(len(way)):
            loop = cone_outline(way[k:]+way[:k])
            with pytest.raises(GeometryError):
                on_cone(reversed_edges(loop) if k % 2 else loop, sweep)


@pytest.mark.parametrize("sweep", [3., math.tau])
def test_a_simple_loop_on_a_cone_is_answered_by_the_sign(probes, sweep):
    points = [(.5, .3), (2.5, .3), (2.5, 2.), (1.5, 2.), (1.5, .9), (.5, .9)]
    for way, sign in ((points, 1), (points[::-1], -1)):
        cells, area, orientation = on_cone(cone_outline(way), sweep)
        assert (cells, orientation) == (1, sign)
        assert math.isclose(area, abs(signed(points))*math.tau/sweep, rel_tol=1e-9)
    assert probes == []


def test_an_edge_that_could_meet_itself_is_probed():
    """The arrangement compares each edge with the others only."""
    from types import SimpleNamespace

    class Other(LinePath):
        pass
    domain, loop = plate(), plate().boundaries[0]
    area = domain.area_loop(loop, 1e-9)
    def decides(loop, area=area, tolerance=TOLERANCE, native=1e-8):
        return material_arrangement._sign_decides(domain, loop, area, tolerance, native)
    assert decides(loop) and decides(loop, -area)
    line = next(path.curve for path in loop if type(path.curve) is LinePath)
    for curve in (Other(line.start, line.end), SimpleNamespace(evaluate=line.evaluate)):
        assert not decides(tuple(ArrangementPath(curve) if path.curve is line else path for path in loop))


def test_the_least_area_grows_with_the_edges_and_the_tolerance():
    domain, loop = plate(), plate().boundaries[0]
    def decides(area, tolerance=1e-12, native=0.):
        return material_arrangement._sign_decides(domain, loop, area, tolerance, native)
    assert decides(2.**-29) and not decides(2.**-30) and not decides(math.nan)
    assert not decides(2.**-29, native=2.**-29)
    merged = 4*1e-4**2/domain.area_jacobian
    assert decides(1.01*merged, tolerance=1e-4) and not decides(.99*merged, tolerance=1e-4)


def test_intersection_curves_are_probed_as_before(probes, monkeypatch):
    import test_material_arrangement as other
    before = len(probes)
    other.test_cylinder_tip_ray_has_one_half_open_crossing_and_complete_area()
    assert len(probes) == before+2


@pytest.mark.parametrize("start, sweep", [(3., -3.), (math.tau, -math.tau), (.2, 2.6)])
def test_negative_and_part_sweeps_agree_with_the_probe(probes, as_main, start, sweep):
    cylinder = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), RADIUS, HEIGHT, start, sweep)
    for loop in starts([(.5, .3), (2.5, .3), (2.5, 2.), (1.5, 2.), (1.5, .9), (.5, .9)]):
        def run(loop=loop):
            result = arrange_material(MaterialDomain(1, cylinder, (loop,)), (), tolerance=TOLERANCE, area_tolerance=1e-8)
            return result.cells, result.area.hex(), result.orientation
        expected = as_main(run)
        del probes[:]
        assert run() == expected and probes == []


def test_a_loop_through_the_tip_of_a_cone_agrees_with_the_probe(as_main):
    cone = Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 0., 3., 0., 3.)
    base = arc(2., .5, 2.1, 0.)
    corners = [tuple(base.evaluate(1.)), (0., 0., 3.), tuple(base.evaluate(0.))]
    loop = (ArrangementPath(base), ArrangementPath(LinePath(*corners[:2])), ArrangementPath(LinePath(*corners[1:])))
    for k in range(3):
        for form in (loop[k:]+loop[:k], reversed_edges(loop[k:]+loop[:k])):
            def run(form=form):
                try:
                    result = arrange_material(MaterialDomain(1, cone, (form,)), (), tolerance=TOLERANCE,
                                              area_tolerance=1e-8)
                except GeometryError as error:
                    return "refused", str(error)
                return result.cells, result.area.hex(), result.orientation
            assert run() == as_main(run)


def test_a_loop_round_a_cone_is_refused():
    loop = tuple(ArrangementPath(edge) for edge in (arc(1.8, .3, 3.3, 1.), arc(1.8, 3.3, .3+math.tau, 1.)))
    with pytest.raises(GeometryError):
        on_cone(loop, math.tau)
