"""Closest point on the authored angular sectors of an R4 cylinder."""
from math import dist, isfinite

import numpy as np

from .cylinder_angular_lifts import exact_ray
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact
from .r4_cone_trim import (
    _rounded_rows, _sector_refusal, projection_within_tolerance, require_native_extent,
)
from .r4_trim_membership import OrthogonalCylinderTrim, _coordinates, _det, _endpoint_squared, _linear, _ray_dot, _sqrt


def _candidates(cert, ray, height):
    if isinstance(cert,OrthogonalCylinderTrim):
        from .r4_orthogonal_trim import projection_candidates
        return projection_candidates(cert,ray,height)
    low, high = cert.heights
    axial = max(low, min(high, height))
    left, right = cert.sides
    if _det(left, ray) < 0 or _det(ray, right) < 0:
        return ((left, axial), (right, axial))
    for hole in cert.holes:
        bottom, top = hole.heights
        first, last = hole.sides
        if bottom < axial < top and _det(first, ray) > 0 and _det(ray, last) > 0:
            return ((first, axial), (last, axial), (ray, bottom), (ray, top))
    return ((ray, axial),)


def _nearest(engine, candidates, radius, target):
    if len(candidates) == 1:
        return candidates[0]
    x, y, z = target
    # Minimize the two transverse chord terms and the finite axial residual.
    bounds = tuple(engine.add(_endpoint_squared(engine, x, y, radius, ray), (z-height)**2)
                   for ray, height in candidates)
    index = min(range(len(bounds)), key=lambda i: bounds[i].hi)
    if any(other.lo <= bounds[index].hi for i, other in enumerate(bounds) if i != index):
        raise _BudgetExhausted()
    return candidates[index]


def _chart_coordinates(engine, support, ray, height):
    return chart_coordinates(engine,support,ray.x,ray.y,height)


def chart_coordinates(engine, support, x, y, height):
    start, sweep = exact(support.start_angle), exact(support.sweep_angle)
    center = start + sweep/2
    angle = engine.atan2(y,x)
    period = engine.mul(2, engine.pi())
    turns = engine.div(engine.add(engine.sub(center, angle), engine.pi()), period)
    turn = turns.lo // 1
    if turn != turns.hi // 1:
        raise _BudgetExhausted()
    if turn:
        angle = engine.add(angle, engine.mul(turn, period))
    return _rounded_rows((engine.div(engine.sub(angle, start), sweep),
                          engine.div(height, exact(support.height))))


def chart_witness(cert, point):
    """Express a Cartesian report witness in the authored support chart."""
    x, y, height = _coordinates(point, cert.origin, cert.frame)
    if x or y:
        for level in range(L_MAX + 1):
            try:
                return chart_coordinates(Canonical(level), cert.support, x, y, height)
            except _BudgetExhausted:
                continue
    raise _sector_refusal(cert, "chart_lift", "witness chart lift is unresolved")


def project_cylinder(cert, point, tolerance, *, incidence=False):
    target = _coordinates(point, cert.origin, cert.frame)
    x, y, z = target
    if not (x or y):
        raise _sector_refusal(cert, "projection", "axis has multiple nearest azimuths")
    candidates = _candidates(cert, exact_ray(x, y), z)
    for level in range(L_MAX + 1):
        engine = Canonical(level)
        try:
            ray, height = _nearest(engine, candidates, cert.radius, target)
            selected = tuple(engine.box(value) for value in (ray.x, ray.y, height))
            norm = _sqrt(engine, _ray_dot(ray, ray))
            local = (*[engine.div(cert.radius*component, norm) for component in (ray.x, ray.y)],
                     selected[2])
            if incidence and not projection_within_tolerance(
                engine, target, local, tolerance, cert.boundary_error
            ):
                return None
            require_native_extent(engine, cert, selected, tolerance)
            world = tuple(engine.add(origin, _linear(local, basis))
                          for origin, basis in zip(cert.origin, zip(*cert.frame), strict=True))
            projected = np.asarray(_rounded_rows(world))
            uv = _chart_coordinates(engine, cert.support, ray, height)
            distance = dist(projected, point)
            if not isfinite(distance):
                raise _sector_refusal(cert, "projection", "closest-point distance exceeds binary64 output range")
            return projected, uv, distance
        except _BudgetExhausted:
            continue
    raise _sector_refusal(cert, "projection", "nearest point or chart lift is unresolved")
