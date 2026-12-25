"""The long first step of ``certified_left_probe`` and the reuse of an uncut stored loop: same answers, less work."""
import math
import random

import numpy as np
import pytest

from anygeometry import material_arrangement, r4_angular_loop
from anygeometry.arrangement_geometry import LinePath
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain, arrange_material
from anygeometry.r4_trim_membership import TrimMembershipRefusal
from anygeometry.surfaces import Cone, Cylinder

TOLERANCE = 1e-8


def arc(radius, first, last, height, tilt=0.):
    c, s = math.cos(first), math.sin(first)
    return EllipticArc((0., 0., height), (radius*c, radius*s, tilt*c), (-radius*s, radius*c, -tilt*s), 0., last-first)


def box(first, last, low, high, *, radius=2., top=None, tilt=0., clockwise=False):
    """Chart rectangle; ``tilt`` makes the top an oblique section, ``top`` is the radius there."""
    lower, upper = arc(radius, first, last, low), arc(radius if top is None else top, first, last, high, tilt)
    edges = [lower, LinePath(tuple(lower.evaluate(1.)), tuple(upper.evaluate(1.))), upper.subcurve(1., 0.),
             LinePath(tuple(upper.evaluate(0.)), tuple(lower.evaluate(0.)))]
    if clockwise:
        edges = [edge.subcurve(1., 0.) for edge in reversed(edges)]
    return tuple(ArrangementPath(edge) for edge in edges)


def sector(*loops, radius=2., height=3., start=0., sweep=2.):
    return MaterialDomain(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), radius, height, start, sweep), loops)


def plate(**options):
    return sector(box(.2, 1.7, .3, 2.6, **options))


def holed():
    return sector(box(.1, 1.9, .1, 2.9), box(.4, .8, .5, 1.4, clockwise=True), box(1.1, 1.6, 1.2, 2.5, clockwise=True))


def cut(count=2):
    domain = sector(box(0., 2., 0., 3.))
    return domain, [ArrangementPath(arc(2., 0., 2., 3.*k/(count+1), .1)) for k in range(1, count+1)]


def outcome(domain, traces=(), tolerance=TOLERANCE):
    try:
        result = arrange_material(domain, traces, tolerance=tolerance, area_tolerance=1e-8)
    except TrimMembershipRefusal as refusal:
        return "refused", refusal.predicate, str(refusal)
    return "cells", result.cells, float(result.area).hex(), result.orientation, len(result.paths)


@pytest.fixture
def as_before(monkeypatch):
    """Run something without the long step and without the reuse."""
    def run(function, *arguments, **options):
        with monkeypatch.context() as patch:
            patch.setattr(r4_angular_loop, "_long_probe", lambda *a: None)
            patch.setattr(material_arrangement, "_uncut_boundary", lambda *a: False)
            return function(*arguments, **options)
    return run


def counted(monkeypatch, owner, name):
    calls, original = [], getattr(owner, name)

    def wrapper(*arguments, **options):
        result = original(*arguments, **options)
        calls.append((arguments, options, result))
        return result
    monkeypatch.setattr(owner, name, wrapper)
    return calls


FACES = {
    "plate": lambda: (plate(), ()),
    "oblique": lambda: (plate(tilt=.15), ()),
    "clockwise": lambda: (plate(clockwise=True), ()),
    "holes": lambda: (holed(), ()),
    "cuts": cut,
    "cone": lambda: (MaterialDomain(1, Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 2., 1.4, 3., 0., 2.),
                                    (box(.2, 1.7, 0., 3., top=1.4),)), ()),
    "full turn": lambda: (sector(box(2.5, 4., .5, 2.), sweep=math.tau), ()),
    "wide sector": lambda: (sector(box(0., 6., 0., 3.), sweep=6.), ()),
}


@pytest.mark.parametrize("name", FACES)
def test_the_cells_and_the_area_are_those_of_the_short_steps(name, as_before):
    expected = as_before(lambda: outcome(*FACES[name]()))
    assert expected[0] == "cells"
    assert outcome(*FACES[name]()) == expected


def test_random_faces_are_arranged_as_before(as_before):
    r, kinds = random.Random(7), set()
    for _ in range(25):
        height, tolerance = r.uniform(.4, 6.), 10**r.uniform(-9, -4)
        def build(seed=r.random()):
            q = random.Random(seed)
            loops, count = [box(.1, 1.9, .02*height, .98*height, clockwise=q.random() < .2)], q.choice((0, 0, 1, 2))
            for k in range(count):
                gap = q.choice((.05, q.uniform(1, 60)*tolerance, q.uniform(.6, 1.5)*tolerance))
                low, high = sorted(q.uniform(.1, .9)*height for _ in range(2))
                loops.append(box(.1+.9*k+gap, 1.+.9*k-gap, low, high, clockwise=True))
            traces = [ArrangementPath(arc(2., .1, 1.9, q.uniform(.05, .95)*height)) for _ in range(q.choice((0, 0, 1, 3)))]
            return sector(*loops, height=height), traces
        expected = as_before(lambda: outcome(*build(), tolerance))
        assert outcome(*build(), tolerance) == expected
        kinds.add(expected[0])
    assert kinds == {"cells", "refused"}


@pytest.fixture
def by_probe(monkeypatch):
    """Uncut loops are asked by the probe, as those of very small area are."""
    monkeypatch.setattr(material_arrangement, "_SIGN_AREA", math.inf)


def test_an_uncut_loop_is_asked_once_per_direction_and_integrated_once(monkeypatch, by_probe):
    steps = counted(monkeypatch, r4_angular_loop, "_left_probe_segment")
    questions = counted(monkeypatch, r4_angular_loop.AngularLoop, "classify")
    areas = counted(monkeypatch, MaterialDomain, "area_loop")
    domain = plate()
    assert outcome(domain)[0] == "cells"
    assert [result for _, _, result in questions] == ["Interior", "Exterior"]
    assert len(areas) == 1
    assert len(steps) == 2 and all(arguments[3] >= r4_angular_loop._LONG_STEP_LEAST for arguments, _, _ in steps)


@pytest.mark.parametrize("name", ["holes", "cuts"])
def test_other_arrangements_keep_both_questions(name, monkeypatch):
    questions = counted(monkeypatch, r4_angular_loop.AngularLoop, "classify")
    areas = counted(monkeypatch, MaterialDomain, "area_loop")
    walks = counted(monkeypatch, material_arrangement, "_float_cycle")
    assert outcome(*FACES[name]())[0] == "cells"
    assert all(options["uncut"] is None for _, options, _ in walks)
    assert len(questions) >= 2*len(walks) and len(areas) > len(walks)


# The reuse is taken only for a copy that is the stored loop to rounding.

def test_a_straight_copy_may_differ_by_rounding_only():
    stored = LinePath((1., 2., 3.), (1., 2., 700.))
    def moved(by, end=2):
        return LinePath(stored.start, (1., 2., 700.+by) if end == 2 else (1.+by, 2., 700.))
    same = material_arrangement._same_path
    assert same(moved(0.), stored, 1e-6) and same(moved(4e-13), stored, 1e-6) and same(moved(4e-13, 0), stored, 1e-6)
    assert not same(moved(1e-12), stored, 1e-6) and not same(moved(1e-12, 0), stored, 1e-6)
    assert not same(moved(4e-13), stored, 4e-10)                 # rounding must be far below the tolerance
    assert not same(LinePath(stored.end, stored.start), stored, 1e-6)
    assert not same(moved(math.nan), stored, 1e-6)
    assert not same(arc(2., 0., 1., 0.), stored, 1e-6)


def test_a_curved_copy_has_the_stored_bytes_and_origin():
    same, stored = material_arrangement._same_path, arc(2., .1, 1.3, .5, .2)
    assert same(stored.subcurve(0., 1.), stored, 1e-6)
    assert not same(arc(2., .1, np.nextafter(1.3, 2.), .5, .2), stored, 1e-6)
    backwards = stored.subcurve(1., 0.)
    assert backwards.reversal_of is not None
    assert same(backwards.subcurve(0., 1.), backwards, 1e-6)
    assert not same(backwards, stored, 1e-6)
    from dataclasses import replace
    assert not same(replace(backwards, reversal_of=None), backwards, 1e-6)


def test_a_moved_copy_is_asked_itself(monkeypatch, as_before):
    """An arrangement edge off its stored path by more than rounding: both questions, main's answer."""
    original = LinePath.subcurve

    def nudged(self, first, last):
        path = original(self, first, last)
        return path if (first, last) != (0., 1.) else LinePath(path.start, tuple(np.asarray(path.end)+(0., 0., 1e-11)))
    monkeypatch.setattr(LinePath, "subcurve", nudged)
    expected = as_before(outcome, plate())
    walks = counted(monkeypatch, material_arrangement, "_float_cycle")
    assert outcome(plate()) == expected
    assert walks and all(options["uncut"] is None for _, options, _ in walks)


def test_only_the_whole_loop_walked_both_ways_counts_as_uncut():
    domain, tolerance = plate(), 1e-6
    edges, uncut = list(domain.boundaries[0]), material_arrangement._uncut_boundary
    forth, back = tuple((k, True) for k in range(4)), tuple((k, False) for k in (0, 3, 2, 1))
    assert uncut(domain, edges, [forth, back], tolerance) and uncut(domain, edges, [back, forth], tolerance)
    assert not uncut(domain, edges, [forth], tolerance)
    assert not uncut(domain, edges, [forth, back, forth], tolerance)
    assert not uncut(domain, edges, [forth, forth], tolerance)
    assert not uncut(domain, edges[1:]+edges[:1], [forth, back], tolerance)
    assert not uncut(domain, edges[:3], [forth[:3], ((0, False), (2, False), (1, False))], tolerance)
    assert not uncut(holed(), list(holed().boundaries[0]), [forth, back], tolerance)


# The long step can only add a proven decision.

def probe(decide, pieces=None, curve=None, *, tolerance=TOLERANCE, source=0, domain=None, check=None):
    domain = plate() if domain is None else domain
    chart, loop = domain._stored_angular_chart(), domain.boundaries[0]
    pieces = r4_angular_loop.probe_boundaries(chart, [(range(len(loop)), loop)]) if pieces is None else pieces
    return r4_angular_loop.certified_left_probe(chart, loop[0].curve if curve is None else curve, pieces, source,
                                                tolerance, decide, check=check)


def long(steps):
    """A choice of the long step: this many tolerances from the walked cycle's first edge."""
    return lambda chart, boundaries, cycle, tolerance: (*cycle[0], steps)


def heights(points):
    return [float(v.lo) for _, v in points]


@pytest.fixture
def walk_every_piece(monkeypatch):
    """The walk itself is watched here: no piece is cleared by its kept box instead (``_FarPieces``)."""
    monkeypatch.setattr(r4_angular_loop._FarPieces, "at", lambda self, segment: None)


def test_a_long_step_that_does_not_decide_is_forgotten(monkeypatch, as_before, walk_every_piece):
    chart = plate()._stored_angular_chart()

    def refusing(seen):
        def decide(point):
            seen.append(point)
            chart.refuse("angular_loop_membership", str(heights([point])))
        return decide
    with_long, without = [], []
    with pytest.raises(TrimMembershipRefusal) as expected:
        as_before(probe, refusing(without))
    with pytest.raises(TrimMembershipRefusal) as raised:
        probe(refusing(with_long))
    assert str(raised.value) == str(expected.value)              # the 32-tolerance step's own refusal
    assert len(with_long) == len(without)+1 == 6 and heights(with_long[1:]) == heights(without)
    assert heights(with_long)[0] > heights(without)[0]
    with pytest.raises(TrimMembershipRefusal, match="no unique certified material owner"):
        probe(lambda point: None)
    # Cleared by the long step alone: still the clearance refusal of the others.
    clear = r4_angular_loop._piece_clear
    monkeypatch.setattr(r4_angular_loop, "_piece_clear",
                        lambda *a: clear(*a) if len(a) == 7 else False)
    with pytest.raises(TrimMembershipRefusal, match="crosses or cannot clear"):
        probe(refusing([]))


def test_a_long_step_that_cannot_be_formed_or_cleared_is_forgotten(monkeypatch):
    chart = plate()._stored_angular_chart()
    segment, clear = r4_angular_loop._left_probe_segment, r4_angular_loop._piece_clear
    expected = []
    with monkeypatch.context() as patch:
        patch.setattr(r4_angular_loop, "_long_probe", lambda *a: None)
        assert probe(lambda point: expected.append(point) or "answer") == "answer"
    for fail in ("form", "clear"):
        seen = []

        def formed(*arguments, **options):
            if options.get("short_turn") and fail == "form":
                chart.refuse("angular_loop_station", "long step")
            return segment(*arguments, **options)
        with monkeypatch.context() as patch:
            patch.setattr(r4_angular_loop, "_left_probe_segment", formed)
            patch.setattr(r4_angular_loop, "_piece_clear", lambda *a: clear(*a) if len(a) == 5 or fail == "form" else False)
            assert probe(lambda point: seen.append(point) or "answer") == "answer"
        assert heights(seen) == heights(expected)

    def refused(*arguments, **options):
        chart.refuse("angular_loop_station", "long" if options.get("short_turn") else "short")
    monkeypatch.setattr(r4_angular_loop, "_left_probe_segment", refused)
    with pytest.raises(TrimMembershipRefusal, match="short$"):
        probe(lambda point: "answer")


def test_the_long_step_clears_every_other_edge(monkeypatch):
    """The estimate is not trusted: a step chosen across a neighbour, a hole or out of the face is not cleared."""
    seen, domain = [], sector(box(.2, 1.7, .3, 2.6), box(.8, 1.1, .5, 2., clockwise=True))
    chart = domain._stored_angular_chart()
    pieces = r4_angular_loop.probe_boundaries(chart, [((0, 1, 2, 3), domain.boundaries[0]),
                                                      ((4, 5, 6, 7), domain.boundaries[1])])
    for steps, first in ((1 << 23, .3+(1 << 23)*TOLERANCE), (1 << 25, .3+32*TOLERANCE), (1 << 28, .3+32*TOLERANCE)):
        monkeypatch.setattr(r4_angular_loop, "_long_probe", long(steps))
        seen.clear()
        assert probe(lambda point: seen.append(point) or "answer", pieces, domain=domain) == "answer"
        assert heights(seen)[0]*3. == pytest.approx(first, abs=1e-12)


def test_the_long_step_turns_by_less_than_a_quarter(monkeypatch):
    domain = sector(box(.5, 5.5, .5, 2.5), sweep=6.)
    seen, up = [], domain.boundaries[0][1].curve
    pieces = r4_angular_loop.ProbePieces([])
    for turn, formed in ((1.4, True), (1.7, False)):
        steps = round(2*turn/TOLERANCE)
        monkeypatch.setattr(r4_angular_loop, "_long_probe", long(steps))
        seen.clear()
        assert probe(lambda point: seen.append(point) or "answer", pieces, up, domain=domain) == "answer"
        assert 5.5-6.*float(seen[0][0].lo) == pytest.approx(turn if formed else 0., abs=1e-6)


def test_the_length_of_the_long_step():
    domain = plate()
    chart, loop = domain._stored_angular_chart(), domain.boundaries[0]
    pieces, bottom = r4_angular_loop.probe_boundaries(chart, [(range(4), loop)]), [(0, loop[0].curve)]

    def step(cycle, pieces, tolerance):
        found = r4_angular_loop._long_probe(chart, pieces, cycle, tolerance)
        assert found is None or found[:2] == cycle[0]
        return found and found[2]
    chosen = step(bottom, pieces, TOLERANCE)
    assert 3./16 < chosen*TOLERANCE <= 3./8 and chosen & chosen-1 == 0                # an eighth of 3 m
    room = r4_angular_loop.ProbePieces(pieces)
    room.__dict__["_curves"] = (*pieces.__dict__["_curves"], (9, arc(2., .2, 1.7, .4)))
    assert .025/2 < step(bottom, room, TOLERANCE)*TOLERANCE <= .025                    # a quarter of the 0.1 m of room
    assert step(bottom, room, 2e-5) == 1 << 10 and step(bottom, room, 3e-5) is None
    for tolerance in (0., math.nan, math.inf):
        assert step(bottom, pieces, tolerance) is None
    assert step(bottom, list(pieces), TOLERANCE) is None                               # pieces without their curves
    assert step([(7, object())], pieces, TOLERANCE) is None and step([], pieces, TOLERANCE) is None


def test_the_long_step_starts_at_the_longest_ruling_or_level_edge():
    for options, longest in (({}, {0, 2}), ({"tilt": .4}, {0}), ({"radius": 1.}, {1, 3})):
        domain = plate(**options)
        chart, loop = domain._stored_angular_chart(), domain.boundaries[0]
        pieces = r4_angular_loop.probe_boundaries(chart, [(range(4), loop)])
        cycle = [(edge, path.curve) for edge, path in enumerate(loop)]
        source, curve, _ = r4_angular_loop._long_probe(chart, pieces, cycle, TOLERANCE)
        assert source in longest and curve is cycle[source][1]
        assert r4_angular_loop._long_probe(chart, pieces, cycle[2:3], TOLERANCE) is None if "tilt" in options else True
    walked = material_arrangement._cycle_curves(((3, False), (1, True)), domain.boundaries[0][:2])
    assert walked == [(3, domain.boundaries[0][0].curve), (1, domain.boundaries[0][1].curve)]


def notched():
    """A clockwise block on a full turn whose first edge is a deep notch: a long step across it is inside again."""
    r, h, start = 0.5674460859990781, 10.82399344396751, 0.8751803619332683
    notch = EllipticArc((0., 0., 168.70804981826802), (0.4540616045815957, 0.3403279591224614, -159.43565889335665),
                        (-0.3403279591224614, 0.4540616045815957, -28.284486870527246), 0., 0.39419102014495633)
    top, bottom = 10.63692094592182, 0.18707249804567855
    right = (0.2885316894731656, 0.4886149042809008, 0.), (-0.4886149042809008, 0.2885316894731656, 0.)
    left = (0.36866092856927907, -0.43137475617160315, 0.), (0.43137475617160315, 0.36866092856927907, 0.)
    edges = [notch, EllipticArc((0., 0., top), *right, 0., 1.5068204018597604), None,
             EllipticArc((0., 0., bottom), *left, 3.407831823864477, -3.407831823864477), None,
             EllipticArc((0., 0., 9.272390924911377), *left, 0., 1.5068204018597604)]
    for k in (2, 4):
        edges[k] = LinePath(tuple(edges[k-1].evaluate(1.)), tuple(edges[k+1].evaluate(0.)))
    return MaterialDomain(1, Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), r, h, start, math.tau),
                          (tuple(ArrangementPath(edge) for edge in edges),))


def test_a_long_step_does_not_cross_its_own_edge(monkeypatch):
    domain, tolerance = notched(), 3.1668961660529615e-07
    chart, loop, seen = domain._stored_angular_chart(), domain.boundaries[0], []
    monkeypatch.setattr(r4_angular_loop, "_long_probe", long(1 << 19))
    steps = counted(monkeypatch, r4_angular_loop, "_left_probe_segment")
    assert probe(lambda point: seen.append(point) or "answer", tolerance=tolerance, domain=domain) == "answer"
    assert [arguments[3] for arguments, _, _ in steps] == [1 << 19, 32]                # not cleared, then the next
    walked, inside = steps[0][2][1], r4_angular_loop.AngularLoop.bind(chart, loop)
    assert tuple(inside.classify(point, tolerance) for point in (walked, seen[0])) == \
        ("Interior", "Exterior")                                                       # it had crossed the notch


def test_no_cycle_of_a_notched_block_is_kept_for_the_wrong_side(monkeypatch, as_before):
    """CHANGED RESULT: the seam is inside the block; it was refused for its area, which was wrong in size and sign."""
    expected = as_before(outcome, notched(), (), 3.1668961660529615e-07)
    walks = counted(monkeypatch, material_arrangement, "_float_cycle")
    for choose in (r4_angular_loop._long_probe, long(1 << 19)):
        monkeypatch.setattr(r4_angular_loop, "_long_probe", choose)
        assert outcome(notched(), (), 3.1668961660529615e-07) == expected
    kept = [result for _, _, result in walks if result is not None]
    assert len(walks) == 4 and len(kept) == 2 and all(area > 0 for _, _, area in kept)      # one of the two ways round
    turned, heights = [], []                        # the area of the outline itself, unrolled in small steps
    for path in notched().boundaries[0]:
        points = path.curve.evaluate(np.linspace(0., 1., 20001))
        turned.append(np.arctan2(points[:, 1], points[:, 0]))
        heights.append(points[:, 2])
    turned, heights = np.unwrap(np.concatenate(turned)), np.concatenate(heights)
    true = .5*np.sum(turned*np.roll(heights, -1)-np.roll(turned, -1)*heights)/(math.tau*notched().support.height)
    assert expected[0] == "cells" and len(expected[1]) == 1 and expected[3] == -1
    assert true < 0 and float.fromhex(expected[2]) == pytest.approx(-true, abs=1e-7)


def test_the_long_step_needs_room_where_the_usual_steps_start():
    """A hole within two tolerances of the first edge's station: refused as before, though another edge has room."""
    domain = sector(box(.2, 1.7, .3, 2.6), box(.8, 1.1, .3+1.5*TOLERANCE, 1., clockwise=True))
    chart, loops = domain._stored_angular_chart(), domain.boundaries
    pieces = r4_angular_loop.probe_boundaries(chart, [((0, 1, 2, 3), loops[0]), ((4, 5, 6, 7), loops[1])])
    cycle = [(edge, path.curve) for edge, path in enumerate(loops[0])]
    choose = r4_angular_loop._long_probe
    assert choose(chart, pieces, cycle, TOLERANCE) is None
    assert choose(chart, pieces, cycle[1:]+cycle[:1], TOLERANCE)[0] in (1, 2, 3)


def test_the_box_of_a_straight_edge_holds_its_points():
    r = random.Random(3)
    for k in range(40):
        radius, height, start = 10**r.uniform(-2, 2), 10**r.uniform(-1, 2), r.uniform(-3, 3)
        sweep = math.tau if k % 2 else r.uniform(.5, 6)
        support = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), radius, height, start, sweep)
        chart = MaterialDomain(1, support, ((),))._stored_angular_chart()
        first = r.uniform(.05, .95)
        last = first if k % 3 else first+r.uniform(-.04, .04)
        line = LinePath(*(tuple(map(float, support.evaluate(u, r.uniform(0, 1)))) for u in (first, last)))
        for _, span in r4_angular_loop._loop_pieces(chart, [0], [ArrangementPath(line)]):
            if type(span) is not r4_angular_loop._Span:
                assert r4_angular_loop._line_box(span) is None
                continue
            for copy in (0, 1):
                engine = r4_angular_loop.Canonical(4)
                span = r4_angular_loop.replace(span, copy=copy)
                found = r4_angular_loop._line_box(span)
                for t in (0, 1, *(r4_angular_loop.Fraction(r.random()) for _ in range(6))):
                    for part, whole in zip(span.uv(engine, engine.box(t)), found, strict=True):
                        assert whole.lo <= part.hi and part.lo <= whole.hi and part.hi-part.lo < 1e-12
                        assert part.lo > whole.lo-1e-12 and part.hi < whole.hi+1e-12
                for t in (0., 1., *(r.random() for _ in range(6))):                     # and every published point
                    local = r4_angular_loop._coordinates(tuple(map(float, line.evaluate(t))), chart.origin, chart.frame)
                    published = r4_angular_loop.replace(span, copy=0)._lifted(engine, tuple(map(engine.box, local)))
                    if copy:
                        published = (r4_angular_loop.interval._add(published[0], r4_angular_loop._period(engine, chart)),
                                     published[1])
                    for part, whole in zip(published, found, strict=True):
                        assert whole.lo <= part.lo and part.hi <= whole.hi
                if first == last:
                    assert (found[0].hi-found[0].lo)*sweep < 1e-13                      # a ruling: no width to split


def test_a_line_across_more_than_a_sector_and_a_curve_have_no_box():
    chart = plate()._stored_angular_chart()
    def spans(curve):
        return [r4_angular_loop._Span.bind(chart, curve)]
    def across(turn):
        return LinePath((2*math.cos(1-turn/2), 2*math.sin(1-turn/2), 1.), (2*math.cos(1+turn/2), 2*math.sin(1+turn/2), 1.))
    assert all(r4_angular_loop._line_box(span) is None for span in spans(across(3.1)))
    assert all(r4_angular_loop._line_box(span) is not None for span in spans(across(2.9)))
    assert all(r4_angular_loop._line_box(span) is None for span in spans(arc(2., .1, .5, 1.)))


def test_only_the_probed_edge_may_touch_the_segment_near_the_station():
    domain = plate()
    chart, curve, steps = domain._stored_angular_chart(), domain.boundaries[0][0].curve, 1 << 20
    station, end = r4_angular_loop._left_probe_segment(chart, curve, TOLERANCE, steps, short_turn=True)
    clearance = r4_angular_loop.AngularLoop(chart, (), r4_angular_loop._metric_error(chart.support))
    for far, answers in ((1., (True, False, False)), (3., (False, False, False))):
        level = r4_angular_loop.Fraction(station[1].lo)+r4_angular_loop.exact(far*TOLERANCE)/chart.height
        piece = station[0], r4_angular_loop.Box(level, level)                           # crosses the segment there
        assert answers == tuple(r4_angular_loop._long_step_clear(clearance, station, end, steps, [(owner, piece)], 0, None)
                                for owner in (0, 1, None))


def test_a_straight_edge_of_an_inclined_cylinder_is_cleared_at_once():
    """Its world coordinates all vary along the line, so a walk that splits it needs hundreds of boxes."""
    support = Cylinder((0, 0, 0), (.36, .48, .8), (.8, -.6, 0.), 6., 40., 0., 5.)
    chart, polls = MaterialDomain(1, support, ((),))._stored_angular_chart(), [0]
    line = LinePath(*(tuple(map(float, support.evaluate(.4, v))) for v in (.1, .9)))

    def check():
        polls[0] += 1
    clearance = r4_angular_loop.AngularLoop(chart, (), r4_angular_loop._metric_error(support))
    segment = r4_angular_loop._left_probe_segment(chart, line, TOLERANCE, 1 << 24, short_turn=True)
    pieces = [(0, r4_angular_loop._Span.bind(chart, line))]
    assert r4_angular_loop._long_step_clear(clearance, *segment, 1 << 24, pieces, 0, check)
    assert polls[0] <= 4


def test_an_error_of_the_long_walk_is_forgotten_but_not_one_of_the_caller(monkeypatch):
    clear, error = r4_angular_loop._piece_clear, GeometryError("axis")

    def walk(*arguments):
        if len(arguments) == 7:
            raise error
        return clear(*arguments)
    seen = []
    with monkeypatch.context() as patch:
        patch.setattr(r4_angular_loop, "_piece_clear", walk)
        assert probe(lambda point: seen.append(point) or "answer") == "answer"
    assert heights(seen)[0]*3. == pytest.approx(.3+32*TOLERANCE, abs=1e-12)
    polls = [0]

    def check():
        polls[0] += 1
        if polls[0] == 12:
            raise error
    with pytest.raises(GeometryError) as raised:
        probe(lambda point: pytest.fail("decided"), check=check)
    assert raised.value is error and polls[0] == 12


def test_the_work_of_a_failed_long_step_is_bounded(monkeypatch, walk_every_piece):
    calls = counted(monkeypatch, r4_angular_loop, "_piece_clear")
    polls = [0]

    def check():
        polls[0] += 1
    monkeypatch.setattr(r4_angular_loop, "_long_probe", long(1 << 28))      # across the opposite edge
    assert probe(lambda point: "answer", check=check) == "answer"
    assert [result for arguments, _, result in calls if len(arguments) == 7].count(False) == 1
    with_failure = polls[0]
    monkeypatch.setattr(r4_angular_loop, "_long_probe", lambda *a: None)
    polls[0] = 0
    assert probe(lambda point: "answer", check=check) == "answer"
    assert with_failure-polls[0] <= 2*r4_angular_loop._LONG_STEP_VISITS
    # Many edges in the way: not walked at all.
    calls.clear()
    monkeypatch.setattr(r4_angular_loop, "_long_probe", long(1 << 24))
    monkeypatch.setattr(r4_angular_loop, "_LONG_STEP_PIECES", 2)
    assert probe(lambda point: "answer") == "answer"
    assert calls and all(len(arguments) == 5 for arguments, _, _ in calls)


def test_cancellation_during_the_long_step_comes_through():
    class Cancelled(Exception):
        pass
    for stop in (1, 5, 12):
        polls = [0]

        def check():
            polls[0] += 1
            if polls[0] == stop:
                raise Cancelled
        with pytest.raises(Cancelled):
            probe(lambda point: pytest.fail("decided"), check=check)
        assert polls[0] == stop


def test_only_the_other_steps_say_whether_a_probe_was_formed(monkeypatch):
    chart, segment = plate()._stored_angular_chart(), r4_angular_loop._left_probe_segment

    def formed(*arguments, **options):
        if options.get("short_turn"):
            return segment(*arguments, **options)
        chart.refuse("angular_loop_station", "short")
    monkeypatch.setattr(r4_angular_loop, "_left_probe_segment", formed)
    monkeypatch.setattr(r4_angular_loop, "_piece_clear", lambda *a: False)
    with pytest.raises(TrimMembershipRefusal, match="short$"):
        probe(lambda point: "answer")


@pytest.mark.parametrize("wrong", ["Exterior", "Boundary", "Interior"])
def test_a_probe_on_the_wrong_side_of_its_own_loop_does_not_decide(monkeypatch, by_probe, wrong):
    """Whatever the clearance proves, a probe off the own side is not decisive: the next step is asked."""
    expected, answers = outcome(plate()), []
    classify = r4_angular_loop.AngularLoop.classify

    def first_wrong(self, *arguments, **options):
        answers.append(classify(self, *arguments, **options))
        return wrong if answers.count(answers[-1]) == 1 and answers[-1] != wrong else answers[-1]
    monkeypatch.setattr(r4_angular_loop.AngularLoop, "classify", first_wrong)
    assert outcome(plate()) == expected
    assert len(answers) == (4 if wrong == "Boundary" else 3)
