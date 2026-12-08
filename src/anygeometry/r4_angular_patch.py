"""Experimental coordinate membership for angular support-root candidates (A2/A4).

The caller owns support incidence and provenance of the world coordinate. The
candidate slack here is the native-chart rule of the analytic/quadric callers.
This predicate does not classify material loops or measure a face boundary band.
"""

from contextlib import contextmanager
from contextvars import ContextVar

from .definition_binding import definition_checksum, definition_value
from .errors import GeometryError
from .exact_predicates import Box, Outcome, _BudgetExhausted, certified_compare, exact, exact_vector
from .surfaces import Cone, Cylinder


_ENABLED = ContextVar("r4_experimental_angular_patch", default=False)


def angular_patch_enabled():
    return _ENABLED.get()


@contextmanager
def experimental_angular_patch():
    token = _ENABLED.set(True)
    try:
        yield
    finally:
        _ENABLED.reset(token)


class AngularPatchRefusal(GeometryError):
    """The supplied coordinate has no admitted angular patch representation."""

    def __init__(self, reason, entities):
        self.reason = reason
        self.entities = tuple(entities)
        super().__init__(f"{reason}; entities {self.entities}")


def _dot(a, b):
    return sum(x*y for x, y in zip(a, b, strict=True))


def _cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])


def same_native_cylinder_chart(surface, chart):
    """Compare separately stored cylinder maps and their live transverse frames."""
    if type(surface) is not Cylinder or type(chart) is not Cylinder:
        return False
    if definition_value(chart) != definition_value(surface):
        return False
    transverse = _cross(exact_vector(surface.axis), exact_vector(surface.radial_direction))
    return exact_vector(chart.circumferential_direction) == exact_vector(surface.circumferential_direction) == transverse


def _certified_axes(surface, entities):
    if not isinstance(surface, (Cylinder, Cone)):
        raise AngularPatchRefusal("unsupported_angular_support", entities)
    axis = exact_vector(surface.axis)
    radial = exact_vector(surface.radial_direction)
    transverse = exact_vector(surface.circumferential_direction)
    if (_dot(axis, axis) != 1 or _dot(radial, radial) != 1 or _dot(axis, radial) != 0
            or transverse != _cross(axis, radial)):
        raise AngularPatchRefusal("uncertified_stored_frame", entities)
    return radial, transverse, axis


def require_trim_decision_frame(surface, face_id):
    """In the angular experiment, a sampled trim cannot establish an oblique seam."""
    if angular_patch_enabled() and isinstance(surface, (Cylinder, Cone)):
        _certified_axes(surface, (face_id,))


def patch_frame_coordinates(surface, point, *, entities=()):
    """Exact radial x, transverse y, axial z in an admitted stored support frame."""
    radial, transverse, axis = _certified_axes(surface, entities)
    offset = tuple(p-o for p, o in zip(exact_vector(point), exact_vector(surface.origin), strict=True))
    return _dot(offset, radial), _dot(offset, transverse), _dot(offset, axis)


def _positive_radius(surface, x, y, z, entities):
    if x*x+y*y == 0:
        raise AngularPatchRefusal("azimuth_at_axis", entities)
    if isinstance(surface, Cone):
        first, last = exact(surface.radius_start), exact(surface.radius_end)
        if first+(last-first)*z/exact(surface.height) <= 0:
            raise AngularPatchRefusal("nonpositive_cone_radius", entities)


def lifted_patch_phase(engine, surface, point, reference, *, entities=()):
    """Enclose the coordinate phase within one half-turn of a supplied lift.

    The caller owns the reference lift and the source of the point. Use this
    with the canonical refinement schedule. An unresolved choice at the
    antipodal cut reports an undecidable level. It cannot select a seam side
    for an edge whose authored chart or topology carries that information.
    """
    x, y, z = patch_frame_coordinates(surface, point, entities=entities)
    _positive_radius(surface, x, y, z, entities)
    reference = exact(reference)
    scale = max(abs(x), abs(y))
    x, y = x/scale, y/scale
    if reference == 0:
        forward, lateral = engine.box(x), engine.box(y)
    else:
        sine, cosine = engine.sincos(reference)
        forward = engine.add(engine.mul(x, cosine), engine.mul(y, sine))
        lateral = engine.sub(engine.mul(y, cosine), engine.mul(x, sine))
    if forward.lo <= 0 and lateral.lo <= 0 <= lateral.hi:
        raise _BudgetExhausted()
    return engine.add(reference, engine.atan2(lateral, forward))


def _ray_cross(engine, angle, x, y):
    # Without this identity a rational sub-grid y would be rounded even
    # for the exact authored zero ray, which T3 compares exactly.
    if angle == 0:
        return engine.box(y)
    sine, cosine = engine.sincos(angle)
    return engine.sub(engine.mul(cosine, y), engine.mul(sine, x))


def require_single_turn(sweep, entities):
    """Prove the stored sweep is strictly shorter than the true period."""
    width = abs(sweep)
    if width <= 6:  # The rational bound 3 < pi covers ordinary minor sweeps cheaply.
        return
    result = certified_compare("r4.patch.native_period", lambda e: e.sub(width,e.mul(2,e.pi())),
                               0, entities=entities)
    if result is not Outcome.BELOW:
        raise AngularPatchRefusal("unbound_full_or_multiple_turn", entities)


def _enclosed_angular_contains(start, sweep, slack, ray, entities):
    # Compare the orientation against both rays of the lifted angular
    # interval. Their half-planes intersect on a minor sector and unite
    # on a major sector. No azimuth inversion or branch-cut snap is needed.
    lower, upper = sorted((start, start+sweep))
    lower -= slack
    upper += slack
    width = upper-lower

    def width_vs_pi(multiple):
        return certified_compare("r4.patch.angular_width",
                                 lambda e: e.sub(width, e.mul(multiple, e.pi())),
                                 0, entities=entities)

    if width_vs_pi(2) is not Outcome.BELOW:
        return True
    combine = max if width_vs_pi(1) is Outcome.ABOVE else min
    def signed_margin(engine):
        x, y = ray(engine)
        left = _ray_cross(engine, lower, x, y)
        right = engine.neg(_ray_cross(engine, upper, x, y))
        return Box(combine(left.lo, right.lo), combine(left.hi, right.hi))

    return certified_compare("r4.patch.angular_margin", signed_margin, 0,
                             entities=entities) is not Outcome.BELOW


def _angular_contains(start, sweep, slack, x, y, entities):
    # A positive scale preserves every orientation, including tiny radii.
    scale = max(abs(x), abs(y))
    return _enclosed_angular_contains(start, sweep, slack, lambda _engine: (x/scale, y/scale), entities)


def angular_patch_contains(surface, point, tolerance):
    """Inclusive native angular/axial candidate containment at a stored coordinate.

    The original support height, signed sweep, start and maximum end radius
    define the scale. The positive transverse radius admits an azimuth;
    uncertified frames and sweeps spanning the true period refuse before any exclusion.
    """
    point = exact_vector(point)
    tolerance = exact(tolerance)
    entities = (definition_checksum(surface), definition_checksum((point, tolerance)))
    x, y, z = patch_frame_coordinates(surface, point, entities=entities)
    if tolerance < 0:
        raise AngularPatchRefusal("negative_candidate_tolerance", entities)
    sweep = exact(surface.sweep_angle)
    height = exact(surface.height)
    require_single_turn(sweep,entities)
    axial_slack = abs(height)*tolerance/max(abs(height), tolerance)
    lower, upper = sorted((0, height))
    axial_margin = min(z-lower, upper-z)+axial_slack
    axial = certified_compare("r4.patch.axial_margin", axial_margin, 0, entities=entities)
    if axial is Outcome.BELOW:
        return False
    _positive_radius(surface, x, y, z, entities)
    if isinstance(surface, Cone):
        first, last = exact(surface.radius_start), exact(surface.radius_end)
        radius = max(first, last)
    else:
        radius = exact(surface.radius)
    angular_slack = abs(sweep)*tolerance/max(radius*abs(sweep), tolerance)
    return _angular_contains(exact(surface.start_angle), sweep, angular_slack, x, y, entities)


def both_patch_candidates(test, first, second, point, tolerance):
    """In the experiment, inspect both required patches in stable operand order."""
    if not angular_patch_enabled():
        return test(first, point, tolerance) and test(second, point, tolerance)
    a, b = sorted((first, second), key=definition_checksum)
    admitted_a = test(a, point, tolerance)
    admitted_b = test(b, point, tolerance)
    return admitted_a and admitted_b
