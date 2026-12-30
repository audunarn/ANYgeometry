"""Contract C sample sets for ``evaluate_checked`` (owner decisions 184, 185).

Counts accepted and refused points of ``curve.evaluate_checked(t, tol)`` over the joint sets of the
contract-C measurement (geometry-programme contract-c-probe/RESULT.md), at 16 parameters per curve
and tolerances 1e-10 and 1e-12, and checks every accepted value equals ``evaluate(t)`` bit for bit.

    py -3.14 tools/checked_evaluation_samples.py SET [SHARD NSHARDS] [--tol 1e-10]

SET = ordinary | placed | walls | rotated | adversarial.  Expected at 1e-10 (RESULT.md, reach
4*sqrt(r_small*tol)): every point accepted: ordinary 43648, placed 12896, walls 3200, rotated 25200,
adversarial 2656 (before the evaluator was corrected at folds on the base curve, 502 rotated and 123
adversarial points were proved off a support).
"""

import argparse
import collections
import math
import os
import random
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))

from anygeometry.branch_supports import bezier_quadric_support  # noqa: E402
from anygeometry.checked_evaluation import CheckedEvaluationRefusal  # noqa: E402
from anygeometry.extrusions import BezierDirectrix  # noqa: E402
from anygeometry.quadric_supports import charts_support  # noqa: E402
from anygeometry.analytic_supports import cylinder_cylinder_support  # noqa: E402
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface  # noqa: E402

PARAMS = [0.0, 1e-15, 1e-9, 1e-6, 1e-3, .125, .25, .5, .5 + 2 ** -52, .75, .875, 1 - 1e-3, 1 - 1e-6,
          1 - 1e-9, 1 - 1e-15, 1.0]


def ordinary():
    z, x = (0, 0, 1), (1, 0, 0)
    for r1 in (1., .5, 2., .1):
        for ratio in (.25, .5, .8, .99):
            for angle in (30, 45, 60, 90):
                for off in (0., .3, .6):
                    a = math.radians(angle)
                    r2 = r1 * ratio
                    d = (round(math.sin(a), 12) if angle == 90 else math.sin(a), 0., 0. if angle == 90 else math.cos(a))
                    if angle == 45:
                        d = (math.sqrt(.5), 0., math.sqrt(.5))
                    o = (-3 * r1 * d[0], off * r1, -3 * r1 * d[2])
                    yield ('cyl', r1, ratio, angle, off), Cylinder((0, 0, -4 * r1), z, x, r1, 8 * r1), \
                        Cylinder(o, d, (0., 1., 0.), r2, 6 * r1)
    for r in (1., .3):
        for angle in (10, 30, 60):
            for r2 in (.4, .9):
                for off in (0., .25):
                    a = math.radians(angle)
                    d = (math.cos(a), 0., math.sin(a))
                    yield ('cone', r, angle, r2, off), \
                        Cone((0, 0, -2 * r), z, x, r, r * (1 + math.tan(math.radians(15)) * 4), 4 * r), \
                        Cylinder((-3 * r * d[0], off * r, -3 * r * d[2]), d, (0, 1, 0), r * r2, 6 * r)


def placed():
    """Rotated reference frames, origins far along an axis, whole joints moved from the world origin."""
    for r2 in (.8, math.sqrt(.5), .4):
        for phi in (0., 22.5, 45., 100.):
            for along in (0., 100., 10000.):
                for move in (0., 1000.):
                    a = math.radians(phi)
                    d = (.6, 0., -.8)
                    m = (move, move * .5, -move * .25)
                    add = lambda u, v: tuple(i + j for i, j in zip(u, v))
                    first = Cylinder(add((0, 0, -1), m), (0, 0, 1), (math.cos(a), math.sin(a), 0.), 1., 4.)
                    origin = add(add((-1.5, 0, 2), m), tuple(-along * v for v in d))
                    yield ('placed', r2, phi, along, move), first, Cylinder(origin, d, (0, 1, 0), r2, 2 * along + 6.)


def walls():
    """Quadratic and cubic Bezier walls (up to 1000 wide) against a pipe."""
    for width in (1., 10., 50., 100., 1000.):
        for at in (.5, .8, .2):
            for r in (.025, .1, .5):
                for bulge in (.05, .3):
                    x0 = -width * at
                    for key, pts in ((('wall2', width, at, r, bulge),
                                      ((x0, 0, -1), (x0 + width / 2, width * bulge, -1), (x0 + width, 0, -1))),
                                     (('wall3', width, at, r, bulge),
                                      ((x0, 0, -1), (x0 + width / 3, width * bulge, -1),
                                       (x0 + 2 * width / 3, -width * bulge, -1), (x0 + width, 0, -1)))):
                        if at != .5 and r != .1:
                            continue
                        wall = ExtrudedSurface(BezierDirectrix(tuple(pts)), (0, 0, 2))
                        yield key, wall, Cylinder((0, -4 * max(1., width * bulge), 0), (0, 1, 0), (1, 0, 0), r,
                                                  8 * max(1., width * bulge))


def _motion(seed):
    if seed == 0:
        same = lambda v: tuple(float(x) for x in v)
        return same, same
    g = random.Random(seed)
    q = np.array([g.gauss(0, 1) for _ in range(4)])
    w, x, y, z = q / np.linalg.norm(q)
    rot = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                    [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                    [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    shift = np.array([g.uniform(-20, 20) for _ in range(3)])
    return (lambda v: tuple(float(a) for a in rot @ np.asarray(v, float) + shift),
            lambda v: tuple(float(a) for a in rot @ np.asarray(v, float)))


def rotated():
    """Rotated reference directions and randomly placed, oriented frames."""
    z, x, y = (0, 0, 1), (1, 0, 0), (0, 1, 0)
    for r1 in (1., .5, 10.):
        for ratio in (.25, .92, .5):
            for phi in (0., .3, 1.1, 2.5):
                for tilt in (90, 60):
                    for seed in (0, 1, 2):
                        P, V = _motion(seed)
                        a = math.radians(tilt)
                        d = (math.sin(a), 0., 0. if tilt == 90 else math.cos(a))
                        first = Cylinder(P((0, 0, 0)), V(z), V((math.cos(phi), math.sin(phi), 0.)), r1, 2 * r1)
                        second = Cylinder(P(tuple(-2 * r1 * c for c in d)), V(d), V(y), r1 * ratio, 4 * r1)
                        yield ('cyl', r1, ratio, phi, tilt, seed), first, second
    for width in (1., 10., 100.):
        for r in (.025, .3):
            for bulge in (.05, .3):
                for seed in (0, 1, 2, 3):
                    P, V = _motion(seed)
                    pts = ((-width * .6, 0, -1), (-width * .1, width * bulge, -1), (width * .4, 0, -1))
                    wall = ExtrudedSurface(BezierDirectrix(tuple(P(p) for p in pts)), V((0, 0, 2)))
                    pipe = Cylinder(P((0, 0, 0)), V(y), V(x), r, 4 * max(1., width * bulge))
                    yield ('wall', width, r, bulge, seed), wall, pipe


def adversarial():
    """The parked branch's "124 off" family: rotated reference direction, pipe through a large pipe."""
    for phi in (.3, 1.1, 2.5, 3.0):
        for r1, r2 in ((10., 2.5), (10., 10.), (1., .25), (1., 1.), (1., .92), (10., 9.2)):
            first = Cylinder((0, 0, 0), (0, 0, 1), (math.cos(phi), math.sin(phi), 0.), r1, 2 * r1)
            yield ('two', phi, r1, r2), first, Cylinder((-2 * r1, 0, 0), (1., 0, 0), (0, 1, 0), r2, 4 * r1)


SETS = {'ordinary': ordinary, 'placed': placed, 'walls': walls, 'rotated': rotated, 'adversarial': adversarial}


def producers(first, second):
    """Curve builders of one joint: (name, builder)."""
    if isinstance(first, ExtrudedSurface):
        yield 'bezier', lambda: bezier_quadric_support(first, second).curves
    else:
        yield 'charts', lambda: charts_support(first, second).curves
        if type(first) is Cylinder and type(second) is Cylinder:
            yield 'cylpair', lambda: cylinder_cylinder_support(first, second).curves


def curves(name, shard=0, shards=1):
    """(key, producer, index, curve) of every buildable chart curve of the set's shard."""
    for i, (key, first, second) in enumerate(SETS[name]()):
        if i % shards != shard:
            continue
        for producer, build in producers(first, second):
            try:
                built = [c for c in build() if hasattr(c, 'parameterization') and hasattr(c, 'branch')]
            except Exception:                       # typed construction refusal: not counted (as RESULT.md)
                continue
            for j, curve in enumerate(built):
                yield key, producer, j, curve


def run(name, tolerances=(1e-10, 1e-12), shard=0, shards=1, params=PARAMS):
    counts = collections.Counter()
    refused_curves = {tol: set() for tol in tolerances}
    times = []
    for key, producer, j, curve in curves(name, shard, shards):
        for tau in params:
            try:
                value = curve.evaluate(tau)
            except Exception:
                counts['evaluate raises'] += 1
                continue
            for tol in tolerances:
                start = time.perf_counter()
                try:
                    checked = curve.evaluate_checked(tau, tol)
                except CheckedEvaluationRefusal as refusal:
                    counts[(tol, 'refused ' + refusal.reason)] += 1
                    refused_curves[tol].add((key, producer, j))
                    continue
                finally:
                    times.append(time.perf_counter() - start)
                counts[(tol, 'accepted')] += 1
                if checked.tobytes() != np.asarray(value).tobytes() or checked.shape != np.shape(value):
                    counts[(tol, 'VALUE DIFFERS')] += 1
    return counts, {tol: len(v) for tol, v in refused_curves.items()}, times


def timing_batched(name, tol=1e-10, repeats=3):
    """Per-point cost of the check in one array call of the 16 parameters (exact data built once per call):
    min over repeats of (evaluate_checked(array) - evaluate(array)) / 16, per curve."""
    costs = []
    params = np.array(PARAMS)
    for _key, _producer, _j, curve in curves(name):
        try:
            curve.evaluate_checked(params, tol)
        except Exception:
            continue
        best_checked = best_plain = math.inf
        for _ in range(repeats):
            start = time.perf_counter()
            curve.evaluate_checked(params, tol)
            middle = time.perf_counter()
            curve.evaluate(params)
            end = time.perf_counter()
            best_checked = min(best_checked, middle - start)
            best_plain = min(best_plain, end - middle)
        costs.append((best_checked - best_plain) / len(params))
    costs.sort()
    return costs


def timing(name, tol=1e-10, repeats=5):
    """Per-point cost of a scalar call (exact data built in each call): min over repeats of
    (evaluate_checked - evaluate)."""
    costs = []
    for _key, _producer, _j, curve in curves(name):
        for tau in PARAMS:
            try:
                curve.evaluate_checked(tau, tol)
            except Exception:
                continue
            best_checked = best_plain = math.inf
            for _ in range(repeats):
                start = time.perf_counter()
                curve.evaluate_checked(tau, tol)
                middle = time.perf_counter()
                curve.evaluate(tau)
                end = time.perf_counter()
                best_checked = min(best_checked, middle - start)
                best_plain = min(best_plain, end - middle)
            costs.append(best_checked - best_plain)
    costs.sort()
    return costs


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('set', choices=sorted(SETS))
    parser.add_argument('shard', nargs='?', type=int, default=0)
    parser.add_argument('shards', nargs='?', type=int, default=1)
    parser.add_argument('--tol', type=float, action='append')
    parser.add_argument('--time', action='store_true', help='per-point check cost (warm), one tolerance')
    args = parser.parse_args(argv)
    warnings.filterwarnings('ignore')
    if args.time:
        tol = (args.tol or [1e-10])[0]
        for label, costs in (('array call of 16, per point', timing_batched(args.set, tol)),
                             ('scalar call', timing(args.set, tol))):
            if not costs:
                print('%s tol %g, %s: no accepted samples' % (args.set, tol, label))
                continue
            pick = lambda f: 1e6 * costs[min(len(costs) - 1, int(f * len(costs)))]
            print('%s tol %g, %s: %d samples, check cost median %.1f us, p90 %.1f us, p99 %.1f us, mean %.1f us'
                  % (args.set, tol, label, len(costs), pick(.5), pick(.9), pick(.99), 1e6 * sum(costs) / len(costs)))
        return 0
    counts, refused, times = run(args.set, tuple(args.tol or (1e-10, 1e-12)), args.shard, args.shards)
    for k in sorted(counts, key=str):
        print(args.set, k, counts[k])
    print(args.set, 'curves with a refused point', refused)
    if times:
        times.sort()
        print(args.set, 'checked call: median %.1f us, p99 %.1f us (includes evaluate)'
              % (1e6 * times[len(times) // 2], 1e6 * times[int(.99 * len(times))]))
    return 1 if any('DIFFERS' in str(k) for k in counts) else 0


if __name__ == '__main__':
    sys.exit(main())
