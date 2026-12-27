"""Processor time of the check of NURBS faces trimmed by surface intersection curves (N4b).

    python benchmarks/nurbs_curve_faces.py [runs]

Prints the median per face, with its number of pieces. Each run proves the curves of the face anew, as a separate operation
does. The limit for valid faces is 3 s on a quiet computer; faces that are refused may take 5 s.
"""
from fractions import Fraction as Q
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'tests')]

from _curve_face_cases import SHEET, Trims, curve, polygon, straight, turned, wall        # noqa: E402
from anygeometry import nurbs_curve_faces as faces        # noqa: E402
from test_nurbs_pair_publication import bow_bulkhead, bow_full_deck, bow_half_deck, dome, knots        # noqa: E402
from anygeometry.nurbs import NurbsSurface        # noqa: E402

FULL, SMALL = ((0, 0), (1, 0), (1, 1), (0, 1)), ((.1, .1), (.9, .1), (.9, .9), (.1, .9))


def beside(pair, support, *corners, holes=(), drop=None):
    """The face between a curve and straight edges through the corners, which start at the end with the lower u + 2 v."""
    surface = pair()[support]
    shape = curve(*pair()).for_support(surface)
    a, b = (tuple(map(Q, p)) for p in shape.chart([0., 1.]))
    middle = shape.chart(.5)
    corners = [(middle[0], middle[1]-drop) if corner is None else corner for corner in corners]
    loop = ([(shape, a, b, True), *straight(surface, b, *corners, a)] if a[0]+2*a[1] > b[0]+2*b[1] else
            [(shape, a, b, False), *straight(surface, a, *corners, b)])
    return Trims(surface, loop, *(polygon(surface, *hole) for hole in holes))


def round_hole(square):
    sheet, _ = dome()
    whole = curve(*dome()).for_support(sheet)
    parts = [whole.subcurve(Q(i, 3), Q(i+1, 3)) for i in range(3)]
    corners = [tuple(map(Q, part.chart(0.))) for part in parts]
    hole = [(part, corners[i], corners[(i+1) % 3], True) for i, part in enumerate(parts)]
    return Trims(sheet, polygon(sheet, *square), turned(hole))          # the curve runs counter-clockwise


def loop_in_the_chart():
    """The section of the sheet with this strip crosses itself."""
    strip = NurbsSurface(3, 1, knots(3), knots(1), tuple(((x, y, -1.), (x, y, 1.))
                                                         for x, y in ((.2, .3), (1.3, .9), (-.3, .9), (.8, .3))))
    shape = curve(SHEET, strip)
    a, b = (tuple(map(Q, p)) for p in shape.for_support(SHEET).chart([0., 1.]))
    left, right = sorted((a, b))
    return Trims(SHEET, [(shape, a, b, a == left), *straight(SHEET, right, (.9, .05), (.1, .05), left)])


CASES = {
    'half bow below the deck': (True, lambda: beside(bow_half_deck, 0, (0, 0), (1, 0))),
    'half bow above the deck': (True, lambda: beside(bow_half_deck, 0, (0, 1), (1, 1))),
    'deck inside the bow': (True, lambda: beside(bow_half_deck, 1, (0, 0))),
    'half bow, corner 1e-6 from the deck': (True, lambda: beside(bow_half_deck, 0, (0, 0), None, (1, 0), drop=1e-6)),
    'half bow, corner on the deck': (False, lambda: beside(bow_half_deck, 0, (0, 0), None, (1, 0), drop=0.)),
    'half bow with a hole': (True, lambda: beside(bow_half_deck, 0, (0, 0), (1, 0),
                                                  holes=[((.4, .3), (.4, .5), (.6, .5), (.6, .3))])),
    'bow to a knot line of the deck': (True, lambda: beside(bow_full_deck, 0, (0, 0), (1, 0))),
    'deck from its knot line': (True, lambda: beside(bow_full_deck, 1, (0, .5))),
    'bow aft of a bulkhead': (True, lambda: beside(bow_bulkhead, 0, (1, 0), (1, 1))),
    'hole of 41 segments, full square': (True, lambda: round_hole(FULL)),
    'hole of 41 segments, smaller square': (True, lambda: round_hole(SMALL)),
    'curve that crosses itself': (False, loop_in_the_chart),
}


def main(runs):
    late = False
    for name, (valid, make) in CASES.items():
        model, made, times = make(), [], []

        class Work(faces._Work):
            def __init__(self):
                super().__init__()
                made.append(self)
        original, faces._Work = faces._Work, Work
        try:
            for _ in range(runs):
                start = time.process_time()
                problems = faces.validate_curve_trimmed_face(model, 1)
                times.append(time.process_time()-start)
        finally:
            faces._Work = original
        median = statistics.median(times)
        late |= median > (3. if valid else 5.) or (not problems) != valid
        print(f'{name:38} {median:5.2f} s  {made[-1].made:4} pieces  {problems[0] if problems else "valid"}', flush=True)
    return late


if __name__ == '__main__':
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 5))
