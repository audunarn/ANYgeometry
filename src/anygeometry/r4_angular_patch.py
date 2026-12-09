"""Certified coordinate membership for angular support-root candidates (A2/A4).

The caller owns support incidence and provenance of the world coordinate. The
candidate slack here is the native-chart rule of the analytic/quadric callers.
This predicate does not classify material loops or measure a face boundary band.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction

from .definition_binding import definition_checksum, definition_value
from .errors import GeometryError
from .exact_predicates import Box, Outcome, _BudgetExhausted, certified_compare, exact, exact_vector
from .surfaces import Cone, Cylinder


_ENABLED = ContextVar("r4_experimental_angular_patch", default=False)
_UNIT_ROUNDOFF = Fraction(1, 2**53)
_HALF_MIN_SUBNORMAL = Fraction(1, 2**1075)
# A three-component normalization or projection has at most seven rounded
# scalar operations along a component path. Check the stored residual even
# when cancellation in the original projection may have amplified it.
_FRAME_RESIDUAL = 7 * _UNIT_ROUNDOFF / (1 - 7 * _UNIT_ROUNDOFF)
_SQUARED_NORM_RESIDUAL = (1 + _FRAME_RESIDUAL)**2 - 1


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


def _stored_axes(surface, entities):
    if not isinstance(surface, (Cylinder, Cone)):
        raise AngularPatchRefusal("unsupported_angular_support", entities)
    try:
        frame = (exact_vector(surface.radial_direction), exact_vector(surface.circumferential_direction),
                 exact_vector(surface.axis))
    except (GeometryError, TypeError) as error:
        raise AngularPatchRefusal("uncertified_stored_frame", entities) from error
    if any(len(row) != 3 for row in frame):
        raise AngularPatchRefusal("uncertified_stored_frame", entities)
    return frame


def _exact_rotation(frame):
    radial, transverse, axis = frame
    return (_dot(axis, axis) == 1 and _dot(radial, radial) == 1 and _dot(axis, radial) == 0
            and transverse == _cross(axis, radial))


def _certified_axes(surface, entities):
    frame = _stored_axes(surface, entities)
    if not _exact_rotation(frame):
        raise AngularPatchRefusal("uncertified_stored_frame", entities)
    return frame


def require_trim_decision_frame(surface, face_id):
    """In the angular experiment, a sampled trim cannot establish an oblique seam."""
    if angular_patch_enabled() and isinstance(surface, (Cylinder, Cone)):
        _certified_axes(surface, (face_id,))


def patch_frame_coordinates(surface, point, *, entities=()):
    """Exact radial x, transverse y, axial z in an admitted stored support frame."""
    radial, transverse, axis = _certified_axes(surface, entities)
    offset = tuple(p-o for p, o in zip(exact_vector(point), exact_vector(surface.origin), strict=True))
    return _dot(offset, radial), _dot(offset, transverse), _dot(offset, axis)


def _stored_cross_agrees(axis, radial, transverse):
    # Each stored cross component comes from two products and a subtraction.
    # Include subnormal rounding in the bound for each floating operation.
    for i, j, k in ((0,1,2), (1,2,0), (2,0,1)):
        first, second = axis[j]*radial[k], axis[k]*radial[j]
        product_error = _UNIT_ROUNDOFF*(abs(first) + abs(second)) + 2*_HALF_MIN_SUBNORMAL
        component = first - second
        error = product_error + _UNIT_ROUNDOFF*(abs(component) + product_error) + _HALF_MIN_SUBNORMAL
        if abs(transverse[i] - component) > error:
            return False
    return True


def certified_support_patch_frame(surface, *, entities=()):
    """Return the certified stored affine frame and its rational inverse."""
    frame = _stored_axes(surface, entities)
    if _exact_rotation(frame):
        inverse = frame
    else:
        radial, transverse, axis = frame
        if (abs(_dot(axis, axis) - 1) > _SQUARED_NORM_RESIDUAL
                or abs(_dot(radial, radial) - 1) > _SQUARED_NORM_RESIDUAL
                or abs(_dot(axis, radial)) > _FRAME_RESIDUAL
                or not _stored_cross_agrees(axis, radial, transverse)):
            raise AngularPatchRefusal("uncertified_stored_frame", entities)
        cofactors = (_cross(transverse, axis), _cross(axis, radial), _cross(radial, transverse))
        determinant = _dot(radial, cofactors[0])
        if determinant <= 0:
            raise AngularPatchRefusal("uncertified_stored_frame", entities)
        inverse = tuple(tuple(value/determinant for value in row) for row in cofactors)
    return frame, inverse


def support_patch_coordinates(surface, point, *, entities=()):
    """Invert the exact affine frame used by the stored support patch."""
    _, inverse = certified_support_patch_frame(surface, entities=entities)
    offset = tuple(p-o for p, o in zip(exact_vector(point), exact_vector(surface.origin), strict=True))
    return tuple(_dot(offset, row) for row in inverse)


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


def angular_patch_contains(surface, point, tolerance, *, parameter_space=False):
    """Inclusive native angular/axial candidate containment at a stored coordinate.

    The original support height, signed sweep, start and maximum end radius
    define the scale. With parameter_space, tolerance is already measured
    in unit chart coordinates. The positive transverse radius admits an azimuth;
    uncertified frames and sweeps spanning the true period refuse before any exclusion.
    """
    tolerance = exact(tolerance)
    sweep = exact(surface.sweep_angle)
    height = exact(surface.height)
    if isinstance(surface, Cone):
        first, last = exact(surface.radius_start), exact(surface.radius_end)
        radius = max(first, last)
    else:
        radius = exact(surface.radius)
    axial_parameter_slack = tolerance if parameter_space else tolerance/max(abs(height), tolerance)
    angular_parameter_slack = tolerance if parameter_space else tolerance/max(radius*abs(sweep), tolerance)
    return _patch_contains(surface, point, abs(height)*axial_parameter_slack, abs(sweep)*angular_parameter_slack,
                           (tolerance, "parameter") if parameter_space else (tolerance,))


def angular_section_contains(surface, point, axial_slack, angular_slack):
    """Qualify a section witness with its axial distance and angular slack in radians."""
    axial, angular = exact(axial_slack), exact(angular_slack)
    return _patch_contains(surface, point, axial, angular, (axial, angular, "section"))


def _patch_contains(surface, point, axial_slack, angular_slack, operands):
    point = exact_vector(point)
    entities = (definition_checksum(surface), definition_checksum((point, *operands)))
    x, y, z = support_patch_coordinates(surface, point, entities=entities)
    if axial_slack < 0 or angular_slack < 0:
        raise AngularPatchRefusal("negative_candidate_tolerance", entities)
    sweep = exact(surface.sweep_angle)
    require_single_turn(sweep, entities)
    lower, upper = sorted((0, exact(surface.height)))
    axial_margin = min(z-lower, upper-z)+axial_slack
    if certified_compare("r4.patch.axial_margin", axial_margin, 0, entities=entities) is Outcome.BELOW:
        return False
    _positive_radius(surface, x, y, z, entities)
    return _angular_contains(exact(surface.start_angle), sweep, angular_slack, x, y, entities)


def both_patch_candidates(test, first, second, point, tolerance):
    """Inspect both required patches in stable operand order."""
    a, b = sorted((first, second), key=definition_checksum)
    admitted_a = test(a, point, tolerance)
    admitted_b = test(b, point, tolerance)
    return admitted_a and admitted_b
