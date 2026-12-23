"""The long first step of ``certified_left_probe`` and the reuse of an uncut stored loop: same answers, less work."""
import math
import random

import numpy as np
import pytest

from anygeometry import material_arrangement, r4_angular_loop
from anygeometry.arrangement_geometry import LinePath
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
            patch.setattr(r4_angular_loop, "_long_probe_step", lambda *a: None)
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


def test_an_uncut_loop_is_asked_once_per_direction_and_integrated_once(monkeypatch):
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


def heights(points):
    return [float(v.lo) for _, v in points]


def test_a_long_step_that_does_not_decide_is_forgotten(monkeypatch, as_before):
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
                        lambda *a: clear(*a) if len(a) == 6 else False)
    with pytest.raises(TrimMembershipRefusal, match="crosses or cannot clear"):
        probe(refusing([]))


def test_a_long_step_that_cannot_be_formed_or_cleared_is_forgotten(monkeypatch):
    chart = plate()._stored_angular_chart()
    segment, clear = r4_angular_loop._left_probe_segment, r4_angular_loop._piece_clear
    expected = []
    with monkeypatch.context() as patch:
        patch.setattr(r4_angular_loop, "_long_probe_step", lambda *a: None)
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
        monkeypatch.setattr(r4_angular_loop, "_long_probe_step", lambda *a, steps=steps: steps)
        seen.clear()
        assert probe(lambda point: seen.append(point) or "answer", pieces, domain=domain) == "answer"
        assert heights(seen)[0]*3. == pytest.approx(first, abs=1e-12)


def test_the_long_step_turns_by_less_than_a_quarter(monkeypatch):
    domain = sector(box(.5, 5.5, .5, 2.5), sweep=6.)
    seen, up = [], domain.boundaries[0][1].curve
    pieces = r4_angular_loop.ProbePieces([])
    for turn, long in ((1.4, True), (1.7, False)):
        steps = round(2*turn/TOLERANCE)
        monkeypatch.setattr(r4_angular_loop, "_long_probe_step", lambda *a, steps=steps: steps)
        seen.clear()
        assert probe(lambda point: seen.append(point) or "answer", pieces, up, domain=domain) == "answer"
        assert 5.5-6.*float(seen[0][0].lo) == pytest.approx(turn if long else 0., abs=1e-6)


def test_the_length_of_the_long_step():
    domain = plate()
    chart, loop = domain._stored_angular_chart(), domain.boundaries[0]
    pieces = r4_angular_loop.probe_boundaries(chart, [(range(4), loop)])
    step = r4_angular_loop._long_probe_step
    chosen = step(loop[0].curve, pieces, 0, TOLERANCE)
    assert 3./16 < chosen*TOLERANCE <= 3./8 and chosen & chosen-1 == 0                # an eighth of 3 m
    room = r4_angular_loop.ProbePieces(pieces)
    room.__dict__["_curves"] = (*pieces.__dict__["_curves"], (9, arc(2., .2, 1.7, .4)))
    assert .025/2 < step(loop[0].curve, room, 0, TOLERANCE)*TOLERANCE <= .025          # a quarter of the 0.1 m of room
    assert step(loop[0].curve, room, 0, 2e-5) == 1 << 10 and step(loop[0].curve, room, 0, 3e-5) is None
    for tolerance in (0., math.nan, math.inf):
        assert step(loop[0].curve, pieces, 0, tolerance) is None
    assert step(loop[0].curve, list(pieces), 0, TOLERANCE) is None                     # pieces without their curves
    assert step(object(), pieces, 0, TOLERANCE) is None


def test_the_work_of_a_failed_long_step_is_bounded(monkeypatch):
    calls = counted(monkeypatch, r4_angular_loop, "_piece_clear")
    polls = [0]

    def check():
        polls[0] += 1
    monkeypatch.setattr(r4_angular_loop, "_long_probe_step", lambda *a: 1 << 28)      # across the opposite edge
    assert probe(lambda point: "answer", check=check) == "answer"
    assert [result for arguments, _, result in calls if len(arguments) == 6].count(False) == 1
    with_failure = polls[0]
    monkeypatch.setattr(r4_angular_loop, "_long_probe_step", lambda *a: None)
    polls[0] = 0
    assert probe(lambda point: "answer", check=check) == "answer"
    assert with_failure-polls[0] <= 2*r4_angular_loop._LONG_STEP_VISITS
    # Many edges in the way: not walked at all.
    calls.clear()
    monkeypatch.setattr(r4_angular_loop, "_long_probe_step", lambda *a: 1 << 24)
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
def test_a_probe_on_the_wrong_side_of_its_own_loop_does_not_decide(monkeypatch, wrong):
    """A long step may cross the probed edge itself, which is not cleared: the next step is asked."""
    expected, answers = outcome(plate()), []
    classify = r4_angular_loop.AngularLoop.classify

    def first_wrong(self, *arguments, **options):
        answers.append(classify(self, *arguments, **options))
        return wrong if answers.count(answers[-1]) == 1 and answers[-1] != wrong else answers[-1]
    monkeypatch.setattr(r4_angular_loop.AngularLoop, "classify", first_wrong)
    assert outcome(plate()) == expected
    assert len(answers) == (4 if wrong == "Boundary" else 3)
