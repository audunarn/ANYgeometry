"""A memoised plan depends on the bits of its input, not on the equal supports that the process met before.

``0.0 == -0.0``: equal supports can differ in the signs of their zeros, and cuts hold the supports of their plan.
"""
from dataclasses import fields, is_dataclass, replace
import enum
from fractions import Fraction
import functools
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
import pytest

import anygeometry
from anygeometry import GeometryError, IntersectionReuse, plan_intersections
from anygeometry import (_curve_plane_contacts, arrangement_geometry, branch_algebra, branch_curves, model as model_module,
                         quadric_algebra, quadric_curves, quadric_events, quadric_supports,
                         r4_legacy_nonparallel_cylinders)
from anygeometry.analytic_supports import cylinder_cylinder_support
from anygeometry.arrangement_geometry import BezierPath, LinePath
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.branch_algebra import BezierRuledSupport, directrix_of, get_poly_plan
from anygeometry.exact_curves import EllipticArc
from anygeometry.extruded_pair_supports import extruded_pair_support
from anygeometry.extrusions import BezierDirectrix, EllipseDirectrix
from anygeometry.plane_ruled import PlaneRuledSupport
from anygeometry.quadric_algebra import (EllipticRuledSupport, QuadricSupport, RuledSupport, get_plan, number_bits,
                                         ruled_support)
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface
from _exact_plan_comparison import exact_projection
from test_intersection_reuse import (_cone_and_web, _CURVED, _operands, _outcome, _pipe_and_plates, _sha, _sharing,
                                     _two_webs)

SRC = Path(anygeometry.__file__).resolve().parent


def _forget():
    """The memos of a fresh process: every ``lru_cache`` of the package, and its dictionaries of plans and roots."""
    for name, module in list(sys.modules.items()):
        if name.startswith("anygeometry"):
            for value in list(vars(module).values()):
                if type(value) is functools._lru_cache_wrapper:
                    value.cache_clear()
    quadric_supports._FIRST_CHOICE.clear()
    quadric_events._MEMO.clear()
    r4_legacy_nonparallel_cylinders._MEMO.clear()


@pytest.fixture(autouse=True)
def _fresh_memos():
    _forget()
    yield
    _forget()


def _bits(value):
    """A value with every float as its bits; tuples, arrays and records by their parts."""
    if isinstance(value, float):
        return struct.pack("d", value)
    if isinstance(value, np.ndarray):
        return value.shape, value.tobytes()
    if isinstance(value, tuple):
        return tuple(map(_bits, value))
    if is_dataclass(value):
        return type(value).__name__, tuple(_bits(getattr(value, field.name)) for field in fields(value) if field.compare)
    return value


def _flips(value):
    """Every value that differs from ``value`` in the sign of one zero, and the one with all of them turned."""
    places = [0]

    def turned(item, chosen):
        if type(item) is float and item == 0.:
            places[0] += 1
            return -item if chosen in (None, places[0]) else item
        if type(item) is tuple:
            return tuple([turned(part, chosen) for part in item])
        if isinstance(item, np.ndarray):
            return np.array([turned(part, chosen) for part in item.tolist()])
        if is_dataclass(item):
            made = object.__new__(type(item))
            for field in fields(item):
                object.__setattr__(made, field.name, turned(getattr(item, field.name), chosen))
            return made
        return item
    everything = turned(value, None)
    found = [everything]
    for chosen in range(1, places[0] + 1):
        places[0] = 0
        found.append(turned(value, chosen))
    return found


_SUPPORTS = [
    RuledSupport((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), .4, .2), RuledSupport((0., 0., 0.), (0., 1., 0.), (1., 0., 0.), .5),
    RuledSupport((0., 0., 0.), (0., 1., 0.), (1., 0., 0.), 0., .5),
    EllipticRuledSupport((0., 0., 0.), (.5, 0., 0.), (0., .4, 0.), (0., 0., 1.)),
    BezierRuledSupport(((0., 0., 0.), (1., 1., 0.), (2., 0., 0.)), (0., 0., 1.)),
    BezierRuledSupport(((0., 0., 0.), (1., 1., 0.), (2., -1., 0.), (3., 0., 0.)), (0., 0., 1.)),
    PlaneRuledSupport((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 0., 2.)]
_QUADRICS = [
    QuadricSupport("plane", (0., .2, 0.), (0., 1., 0.)), QuadricSupport("cylinder", (0., 0., 0.), (0., 1., 0.), .3),
    QuadricSupport("cone", (0., 0., 0.), (1., 0., 0.), 0., .5), QuadricSupport.sphere((0., .1, 0.), 1.),
    QuadricSupport("elliptic", (0., 0., 0.), (0., 1., 0.), u_vector=(.5, 0., 0.), v_vector=(0., 0., .4)),
    QuadricSupport("parabolic", (0., 0., 0.), (0., 1., 0.), u_vector=(1., 0., 1.), v_vector=(2., 0., 0.))]


@pytest.mark.parametrize("support", [*_SUPPORTS, *_QUADRICS], ids=lambda support: getattr(support, "kind", type(support).__name__))
def test_every_number_of_a_support_is_in_its_bits(support):
    def flat(value):
        return [value] if type(value) is float else [x for part in value for x in flat(part)] if type(value) is tuple else []
    assert sorted(support.numbers()) == sorted(x for field in fields(support) for x in flat(getattr(support, field.name)))
    twins = _flips(support)
    assert len(twins) > 2 and all(twin == support for twin in twins)
    assert len({number_bits(item) for item in (support, *twins)}) == len({_bits(item) for item in (support, *twins)}) >= 3


@pytest.mark.parametrize("first", _SUPPORTS, ids=lambda support: type(support).__name__)
def test_a_plan_holds_the_supports_it_was_asked_for(first):
    asked = get_plan if type(first) in (RuledSupport, EllipticRuledSupport) else get_poly_plan
    for second in _QUADRICS:
        plan = asked(first, second)
        assert asked(replace(first), replace(second)) is plan                       # equal bits: one shared plan
        for other in _flips(first):
            made = asked(other, second)
            assert made is not plan and _bits((made.first, made.second)) == _bits((other, second))
        for other in _flips(second):
            made = asked(first, other)
            assert made is not plan and _bits((made.first, made.second)) == _bits((first, other))
        assert asked(first, second) is plan


def test_a_directrix_has_the_control_points_it_was_asked_for():
    for support in _SUPPORTS:
        if type(support) is BezierRuledSupport:
            directrix = directrix_of(support, number_bits(support))
            assert directrix_of(replace(support), number_bits(support)) is directrix
            for other in _flips(support):
                assert _bits(directrix_of(other, number_bits(other)).controls) == _bits(other.controls)


def _surfaces(rng):
    """Two surfaces with many zeros among their numbers."""
    def number():
        return float(rng.choice((0., 0., 0., .5, 1., -1., .3)))

    def one():
        while True:
            origin, kind = [number() for _ in range(3)], rng.integers(4)
            axis, radial = np.eye(3)[rng.permutation(3)[:2]]*rng.choice((-1., 1.))
            turn = float(rng.choice((0., .5))), float(rng.choice((math.tau, 1.5, -1.5)))
            try:
                if kind == 0:
                    return Cylinder(origin, axis, radial, float(rng.choice((.5, .7))), 2., *turn)
                if kind == 1:
                    return Cone(origin, axis, radial, float(rng.choice((.5, 0.))), .8, 2., *turn)
                if kind == 2:
                    return ExtrudedSurface(EllipseDirectrix(origin, .5*radial, .4*np.cross(axis, radial), *turn), 2*axis)
                controls = [[number() for _ in range(3)] for _ in range(rng.integers(3, 5))]
                return ExtrudedSurface(BezierDirectrix(tuple(map(tuple, controls))), 2*axis)
            except GeometryError:
                continue
    return one(), one()


def _cuts(one, two):
    kinds = {type(one), type(two)}
    support = (extruded_pair_support if ExtrudedSurface in kinds else quadric_supports.cone_support if Cone in kinds else
               cylinder_cylinder_support)
    try:
        return support(one, two).curves[:2]
    except GeometryError:
        return ()


def test_the_other_memos_give_equal_supports_equal_answers():
    """These keys still take 0.0 for -0.0. Their answers come from exact numbers, or have no place for such a sign:
    the same bits (or the same refusal) for every equal input."""
    memos = {
        "own form": quadric_algebra._own_form, "ruling": branch_algebra._cached_ruling_integers,
        "quadric": branch_algebra._cached_quadric_integers, "bounds": quadric_curves._cached_bounds,
        "polynomial bounds": branch_curves._cached_bounds, "enclosure": arrangement_geometry._cached_enclosure,
        "cylinder box": arrangement_geometry._cylinder_box_cached, "setup": arrangement_geometry._curve_setup_benign,
        "ellipse box": model_module._ellipse_box, "arc": _curve_plane_contacts._exact_arc,
        "first": quadric_supports._prefer_first, "roots": quadric_events.curve_quadric_roots}
    asked, rng = dict.fromkeys(memos, 0), np.random.default_rng(7)

    def answer(name, inputs):
        _forget()
        try:
            return _bits(memos[name](*inputs))
        except GeometryError as error:
            return type(error), str(error)

    def ask(name, *inputs):
        asked[name] += 1
        twin = _flips(inputs)[0]
        assert answer(name, inputs) == answer(name, twin), (name, inputs)
    for _ in range(60):
        one, two = _surfaces(rng)
        quadrics = []
        for surface in (one, two):
            directrix = getattr(surface, "directrix", None)
            if type(directrix) is BezierDirectrix:
                ask("ruling", BezierRuledSupport.from_surface(surface))
                ask("quadric", _QUADRICS[rng.integers(6)], directrix.controls[0])
            if type(directrix) is not BezierDirectrix or directrix.degree == 2:
                quadrics.append(QuadricSupport.from_surface(surface))
                if quadrics[-1].kind in ("elliptic", "parabolic"):
                    ask("own form", quadrics[-1])
        if {type(one), type(two)} <= {Cone, Cylinder}:
            ask("first", one, two)
        points = [tuple(map(float, row)) for row in rng.choice((0., 0., 1., -.5), (3, 3))]
        curves = [LinePath(*points[:2]), BezierPath(tuple(points)), *_cuts(one, two)]
        ask("arc", *points)
        if np.linalg.norm(np.cross(*points[1:])):
            curves.append(EllipticArc(*points, 0., float(rng.choice((math.tau, -2.)))))
            ask("ellipse box", *points, 0., 2.)
            ask("enclosure", curves[-1], 0., 1.)
        for curve in curves:
            name = {"QuadricIntersectionCurve": "bounds", "BezierQuadricCurve": "polynomial bounds",
                    "CylinderIntersectionCurve": "cylinder box"}.get(type(curve).__name__)
            if name:
                ask(name, curve, 0., .25)
                ask("enclosure", curve, 0., .25)
                ask("setup", curve)
            for quadric in (*quadrics[:1], _QUADRICS[0]):
                ask("roots", curve, quadric)
    assert min(asked.values()) >= 3, asked


# ------------------------------------------------------------------------------------------------------------- plans

def _twin(build):
    """The model of ``build`` with the other sign for every zero of its surfaces: an equal model."""
    model = build()
    model = model[0] if type(model) is tuple else model
    for face_id, face in list(model.faces.items()):
        surface = face.surface
        if type(surface) is ExtrudedSurface:
            directrix = surface.directrix
            held = ("controls",) if type(directrix) is BezierDirectrix else ("center", "u_vector", "v_vector")
            made = ExtrudedSurface(replace(directrix, **{name: _flips(getattr(directrix, name))[0] for name in held}),
                                   _flips(np.asarray(surface.vector))[0], surface.u_range, surface.v_range)
        elif surface is not None:
            made = replace(surface, **{field.name: _flips(getattr(surface, field.name))[0] for field in fields(surface)
                                       if isinstance(getattr(surface, field.name), np.ndarray)})
        else:
            continue
        model._put_entity("face", replace(face, surface=made))
    return model


def _one(build):
    model = build()
    return model[0] if type(model) is tuple else model


_MODELS = {**{name: _CURVED[name] for name in ("cone", "cone_pipe", "parabolas", "ellipses")},
           "pipe": _pipe_and_plates}


@pytest.mark.parametrize("name", _MODELS)
def test_a_plan_does_not_depend_on_an_equal_model_planned_before(name):
    own, other = _one(_MODELS[name]), _twin(_MODELS[name])
    other._model_id = own._model_id
    fresh = []
    for model in (own, other):
        _forget()
        fresh.append(_outcome(model))
    assert not isinstance(fresh[0][0], type)
    assert _outcome(own) == fresh[0] and _outcome(other) == fresh[1]                 # after each other, both ways
    assert name == "pipe" or fresh[0] != fresh[1]                                    # else this shows nothing


def test_the_plan_of_a_fresh_process(tmp_path):
    """The other tests empty the memos instead of starting a process: that is the same."""
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import test_intersection_reuse as t; "
            "zero = float(sys.argv[2]); print(json.dumps(t._sha(t._outcome(t._cone_and_web(zero)))))")
    found = {zero: _sha(_outcome(_cone_and_web(float(zero)))) for zero in ("0.0", "-0.0")}
    for zero, digest in found.items():
        done = subprocess.run([sys.executable, "-c", code, str(Path(__file__).parent), zero], capture_output=True,
                              text=True, env=dict(os.environ, PYTHONPATH=str(SRC.parent)), timeout=100)
        assert done.returncode == 0, done.stderr
        assert json.loads(done.stdout) == digest
    assert len(set(found.values())) == 2


@pytest.mark.parametrize("reused", ["no store", "an empty store", "a full store"])
@pytest.mark.parametrize("poll", [1, 3, 8, 40])
def test_a_plan_made_inside_a_callback_changes_nothing(poll, reused):
    own, other = _cone_and_web(0.), _cone_and_web(-0.)

    def values(model, check=None, store=None):
        """Of the plan without its policy, which holds the callback."""
        plan = plan_intersections(model, _operands(model), policy=IntersectionBatchPolicy(cancellation_check=check),
                                  **({} if store is None else {"reuse": store}))
        parts = plan.arrangements, plan.axes, plan.contacts
        return exact_projection(parts), _sharing(parts)
    clean = values(own), values(other)
    for cancel in (False, True):
        store = None if reused == "no store" else IntersectionReuse()
        if reused == "a full store":
            values(own, store=store)
        _forget()
        polls = itertools.count(1)

        def check():
            if next(polls) == poll:
                assert values(other) == clean[1]
                return cancel
            return False
        if cancel:
            with pytest.raises(GeometryError, match="cancelled"):
                values(own, check, store)
        else:
            assert values(own, check, store) == clean[0]
        assert next(polls) > poll
        assert (values(other), values(own, store=store)) == clean[::-1]              # after a cancelled call, too


def test_a_plan_does_not_depend_on_which_plans_a_full_memo_dropped():
    own, other = _cone_and_web(0.), _cone_and_web(-0.)
    clean = _outcome(own)
    _forget()
    _outcome(other)
    first = RuledSupport((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .5, .25)
    for level in range(1, 512):
        get_plan(first, QuadricSupport("plane", (0., 0., float(level)), (0., 0., 1.)))
    info = quadric_algebra._cached_plan.cache_info()
    assert info.currsize == info.maxsize == 512
    assert _outcome(own) == clean


def test_two_webs_on_one_plane_keep_their_own_zeros():
    """One call with equal supports: each cut has the zeros of its own plate, whichever comes first."""
    def cuts(model):
        plan = plan_intersections(model, _operands(model), policy="connect")
        found = {}
        for arrangement in plan.arrangements:
            for item in _walk(arrangement):
                if type(item).__name__ == "QuadricIntersectionCurve" and item.second.kind == "plane":
                    found.setdefault(_bits(item.second), 0)
        return set(found)

    def _walk(value):
        if isinstance(value, tuple):
            for part in value:
                yield from _walk(part)
        elif is_dataclass(value):
            yield value
            for field in fields(value):
                yield from _walk(getattr(value, field.name))
    seen = []
    for zeros in ((0., -0.), (-0., 0.)):
        model = _two_webs(zeros)
        _forget()
        seen.append(cuts(model))
    assert seen[0] == seen[1] and len(seen[0]) == 2


def test_supports_hold_floats_and_a_plain_kind():
    """``1 == 1.0`` too: an equal support of other numbers must not leave another value in a memo."""
    whole = [RuledSupport((0, 0, -1), (0, 0, 1), (1, 0, 0), 2, 1), EllipticRuledSupport((0, 0, 0), (2, 0, 0), (0, 1, 0), (0, 0, 1)),
             BezierRuledSupport(((-1, 0, 0), (0, 1, 0), (1, 0, 0)), (0, 0, 2)), PlaneRuledSupport((0, 0, 0), (1, 0, 0), (0, 1, 0), 0, 2),
             QuadricSupport("plane", (0, 0, 0), (0, 0, 1), matrix=(0,) * 9, linear=(0,) * 3, u_vector=(1, 0, 0), constant=0),
             QuadricSupport("cone", (0, 0, 0), (0, 0, 1), radius=1, slope=1, constant=0),
             replace(QuadricSupport.sphere((0, 0, 0), 1), u_vector=(0, 1, Fraction(0)))]
    for support in whole:
        assert {type(number) for number in support.numbers()} == {float}, support
    assert type(QuadricSupport(np.str_("cylinder"), (0, 0, 0), (0, 0, 1), 1).kind) is str
    named = enum.Enum("Kind", {"cone": "cone"}, type=str).cone
    assert type(QuadricSupport(named, (0, 0, 0), (0, 0, 1), 3, -1).kind) is str and QuadricSupport(named, (0, 0, 0), (0, 0, 1), 3, -1).kind == "cone"


def test_a_curve_of_two_cylinders_holds_floats_however_it_is_made():
    """The numbers of a review: with this radius in single precision the curve and the cone do not meet."""
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.quadric_events import curve_quadric_roots
    single = np.float32(1.1)
    curve = CylinderIntersectionCurve(Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), .8, 2.), Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), float(single), 2.), .1, .9, 1)
    other = replace(curve, second=replace(curve.second, radius=single, origin=(0, 0, 0)))
    assert other == curve and type(other.second.radius) is float and {type(x) for x in other.second.origin} == {float}
    assert {type(x) for x in curve.second.origin} == {np.float64}          # as the surface has them: stored packets tell them apart
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1.5, .5, 1.5)
    quadric_events._MEMO.clear(); one = curve_quadric_roots(other, cone, tolerance=1e-9)
    quadric_events._MEMO.clear(); assert repr(one) == repr(curve_quadric_roots(curve, cone, tolerance=1e-9)) and len(one) == 1


_STEP = 2**-21
_PATHS = {"integers": (BezierPath, int, ((-5, 0, 1), (-4, 0, 2), (-3, 0, 3)), (1., 0., 0.)),
          "single floats": (BezierPath, np.float32, ((-5, 0, 1), (-4 + _STEP, 0, 2 + _STEP), (-3, 0, 3)), (1., 0., 0.)),
          "unsigned integers": (lambda points: LinePath(*points), np.uint8, ((5, 0, 1), (3, 0, 3)), (-1., 0., 0.))}


@pytest.mark.parametrize("name", _PATHS)
def test_a_path_of_other_numbers_leaves_nothing_for_the_equal_path_of_floats(name):
    """Such a path calculates in its own type, so it has other points than the path of floats that it is equal to."""
    from anygeometry.quadric_events import curve_quadric_roots
    make, kind, points, radial = _PATHS[name]
    other = make(tuple(map(tuple, np.array(points, kind).tolist() if kind is int else np.array(points, kind))))
    floats = make(tuple(tuple(map(float, point)) for point in points))
    cone = Cone((0., 0., 0.), (0., 0., 1.), radial, 6 + 1e-12, 2 + 1e-12, 4.)
    assert other == floats and hash(other) == hash(floats)
    quadric_events._MEMO.clear(); expected = curve_quadric_roots(floats, cone, tolerance=1e-9)
    quadric_events._MEMO.clear(); curve_quadric_roots(other, cone, tolerance=1e-9); curve_quadric_roots(other, cone, tolerance=1e-9, certify_roots=False)
    assert not quadric_events._MEMO
    assert repr(curve_quadric_roots(floats, cone, tolerance=1e-9)) == repr(expected) and len(quadric_events._MEMO) == 1


@pytest.mark.parametrize("certify", [True, False])
@pytest.mark.parametrize("number", [2 ** 53, 2 ** 53 + 1])
def test_a_cylinder_curve_with_a_tuple_of_another_type_leaves_nothing_for_the_equal_one(number, certify):
    """The numbers of a review: NumPy reads other numbers from such a tuple than those it is compared with."""
    from anygeometry.exact_curves import CylinderIntersectionCurve
    from anygeometry.quadric_events import curve_quadric_roots

    class Shifted(tuple):
        def __array__(self, dtype=None, copy=None):
            return np.asarray(tuple(self), dtype=dtype or float) + (0., 0., 100.)

        def __add__(self, other):
            return np.asarray(self) + other

    base = CylinderIntersectionCurve(Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .8, 2.), Cylinder((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1.1, 2.), .1, .9, 1)
    plain, shifted = (replace(base, first=replace(base.first, origin=origin)) for origin in ((number, 0., 0.), Shifted((float(2 ** 53), 0., 0.))))
    assert plain == shifted and type(shifted.first.origin) is Shifted
    ask = lambda curve: curve_quadric_roots(curve, cone, tolerance=1e-9, certify_roots=certify)
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1.5, .5, 1.5)
    quadric_events._MEMO.clear(); ask(shifted); assert not quadric_events._MEMO
    ask(plain); assert len(quadric_events._MEMO) == 1
    assert arrangement_geometry.of_floats(plain) and not arrangement_geometry.of_floats(shifted)


@pytest.mark.parametrize("name", ["radius", "height", "start_angle", "sweep_angle"])
def test_a_cylinder_of_a_curve_takes_no_tuple_for_a_number(name):
    """The numbers of a review: it was equal to 1.1 and calculated as 1.5."""
    from anygeometry.exact_curves import CylinderIntersectionCurve

    class Number(tuple):
        __eq__, __hash__, __float__ = lambda self, other: other == 1.1, lambda self: hash(1.1), lambda self: 1.5

    curve = CylinderIntersectionCurve(Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), .8, 2.), Cylinder((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1.1, 2.), .1, .9, 1)
    held = getattr(replace(curve.second, **{name: Number((1.1,))}), name)
    assert type(held) is float and held == 1.5                          # the number that it calculates with
    with pytest.raises(TypeError):
        replace(curve.second, **{name: (1.1,)})


def test_a_tolerance_of_another_type_leaves_nothing_for_the_equal_float():
    """The numbers of a review: with the tolerance in single precision this spline does not lie on the cone."""
    from anygeometry.quadric_events import curve_quadric_roots
    tolerance = 19 * 2.**-20
    path = BezierPath(tuple((-5. + .5 * i + tolerance * (.125 + (3.20122208 / 6 if i == 2 else 0.)), 0., 1. + .5 * i) for i in range(5)))
    cone = Cone((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 6., 2., 4.)
    quadric_events._MEMO.clear(); single = curve_quadric_roots(path, cone, tolerance=np.float32(tolerance))
    assert not quadric_events._MEMO
    assert curve_quadric_roots(path, cone, tolerance=tolerance) is None and single is not None
