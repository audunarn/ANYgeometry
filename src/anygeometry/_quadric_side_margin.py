"""How far an intersection curve of two quadrics leaves the chords between points on it, proved.

The curve is where two quadrics ``f`` and ``g`` vanish. Its curvature is at most
``(|Hf| |grad g| + |Hg| |grad f|) / |grad f x grad g|``, whatever its parameter, so also at a fold. In a ball around a
point in which the gradients turn little against the angle between them, the common zeros are one arc without a loop.
A piece of the curve inside such a ball is therefore no longer than the arc of a circle of that curvature on the same
chord (Schur), and it lies in the ellipse around the ends of the chord that this length allows.
"""

from __future__ import annotations

import numpy as np

from .exact_curves import _CylinderSupport
from .quadric_algebra import QuadricSupport, RuledSupport

_EPS = float(np.finfo(float).eps)


class _Form:
    """``f(x) = y.A y + 2 b.y + c`` with ``y = x - origin``."""

    def __init__(self, support, transform) -> None:
        axis, radius, slope = np.asarray(support.axis), float(support.radius), float(support.slope)
        if support.kind == "plane":
            matrix, linear, constant = np.zeros((3, 3)), 0.5 * axis, 0.0
        else:
            axis = axis / np.linalg.norm(axis)
            matrix = np.eye(3) - (1.0 + slope * slope) * np.outer(axis, axis)
            linear, constant = -radius * slope * axis, -radius * radius
        transform = np.asarray(transform)
        back = np.linalg.inv(transform[:3, :3])
        self.origin = transform[:3, :3] @ np.asarray(support.origin) + transform[:3, 3]
        self.matrix, self.linear, self.constant = back.T @ matrix @ back, back.T @ linear, constant
        self.size = float(np.linalg.norm(self.matrix, 2))
        self.hessian = 2.0 * self.size * (1.0 + 1.0e-12)

    def at(self, points):
        """Value, its possible rounding, and gradient."""

        away = points - self.origin
        turned = away @ self.matrix
        gradient = 2.0 * (turned + self.linear)
        value = np.sum(away * (turned + 2.0 * self.linear), axis=1) + self.constant
        far, steep = np.linalg.norm(away, axis=1), np.linalg.norm(gradient, axis=1)
        rounding = 16.0 * _EPS * (far * (far * self.size + float(np.linalg.norm(self.linear))) + abs(self.constant)
                                  + steep * (np.linalg.norm(points, axis=1) + float(np.linalg.norm(self.origin))))
        return value, rounding, gradient, steep


def forms(curve):
    """The two quadrics of a curve, or ``None`` when one of them has no simple form here."""

    found = []
    if np.linalg.cond(np.asarray(curve.transform)[:3, :3]) > 10.0:
        return None             # the rounding of the changed coordinates is not counted
    for support in (curve.first, curve.second):
        if type(support) is RuledSupport:
            support = support.quadric()
        elif type(support) is not QuadricSupport:
            if type(support) is not _CylinderSupport:
                return None
            support = QuadricSupport.from_surface(support.surface())
        if support.kind not in ("plane", "cylinder", "cone"):
            return None
        found.append(_Form(support, curve.transform))
    return found


def margins(pair, points, balls=None):
    """For the pieces between consecutive ``points``: how far each may leave its chord, and the ends' own share of it.

    ``balls`` are radii around the first point of each piece that hold the whole piece. Without them all the points lie,
    in their order, on one arc that was proved before. Infinite where nothing is proved.

    With ``n`` and ``m`` the unit gradients at the first point, ``sine`` the sine of the angle between them and ``turn``
    the most they change per length:

    - A zero of both quadrics lies within ``2 step`` of a computed point (Newton-Kantorovich: the inverse is at most
      ``sqrt(2) / sine``, the first step at most ``step``).
    - In a ball with ``turn * ball <= sine / 4`` the two quadrics and the place along the tangent are coordinates: the
      least singular value of the unit gradients is at least ``sine / sqrt(2)``. So the common zeros are one arc.
    - Its curvature there is at most ``bend``. The bound on ``ball`` makes ``bend * ball`` less than 1/2: the arc leaves
      the ball before it could turn back.
    - Then a piece with a chord ``c``, ``x = bend c / 2 <= 1/2``, has a length of at most ``2 asin(x) / bend``. It leaves
      its chord by at most half the root of the difference of the squares of the two: ``asin(x) - x <= 0.189 x^3``
      makes that ``0.156 c^2 bend``.
    """

    (f, wrong, one, steep), (g, off, other, sheer) = (form.at(points) for form in pair)
    first, second = (form.hessian for form in pair)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        sine = np.linalg.norm(np.cross(one, other), axis=1) / (steep * sheer)
        turn = first / steep + second / sheer
        step = ((np.abs(f) + wrong) / steep + (np.abs(g) + off) / sheer) / sine
        near = np.where(turn * step <= 0.1 * sine, 2.0 * step, np.inf)
        ends = np.maximum(near[:-1], near[1:])
        chord = np.linalg.norm(points[1:] - points[:-1], axis=1) + 2.0 * ends
        # 2 asin(x) / bend is at most 1.05 c, also for a part of an arc with x up to 0.53.
        ball = (1.06 * chord if balls is None else balls) + ends
        steep, sheer, sine, turn = steep[:-1], sheer[:-1], sine[:-1], turn[:-1]
        across = steep * sheer * sine - ball * (first * sheer + second * steep) - ball * ball * first * second
        bend = (first * (sheer + second * ball) + second * (steep + first * ball)) / across
        proved = (turn * ball <= 0.25 * sine) & (across > 0.0) & (chord * bend <= 1.0)
        margin = np.where(proved, 0.158 * chord * chord * bend + ends, np.inf)
    lost = ~np.isfinite(margin)
    margin[lost], ends[lost] = np.inf, np.inf
    return margin, ends
