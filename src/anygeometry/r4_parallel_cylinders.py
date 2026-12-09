"""Source-bound parallel cylinder/cylinder support events in the R4 experiment."""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt

from .definition_binding import definition_checksum
from .exact_predicates import Canonical, L_MAX, Outcome, _BudgetExhausted, certified_compare, exact, exact_cross, exact_dot, exact_vector
from .r4_angular_patch import angular_patch_contains, patch_frame_coordinates, require_single_turn
from .r4_support_events import R4SupportRefusal


def _sub(a, b):
    return tuple(x-y for x, y in zip(a, b, strict=True))


def _add_scaled(a, b, weight):
    return tuple(x+weight*y for x, y in zip(a, b, strict=True))


def _rational_root(value):
    n, d = isqrt(value.numerator), isqrt(value.denominator)
    return Fraction(n, d) if n*n == value.numerator and d*d == value.denominator else None


def _quadratic_value(engine, base, direction, root):
    if not direction:
        return engine.box(base)
    return engine.add(base, engine.mul(direction, root))


def _angular_station(surface, base, direction, square, rational_root, tolerance, entities):
    """Classify the original quadratic station, never its rounded witness."""
    if rational_root is not None:
        return angular_patch_contains(surface, _add_scaled(base, direction, rational_root), tolerance)

    sweep = exact(surface.sweep_angle)
    require_single_turn(sweep,entities)
    x, y, _ = patch_frame_coordinates(surface, base, entities=entities)
    dx = exact_dot(direction, exact_vector(surface.radial_direction))
    dy = exact_dot(direction, exact_vector(surface.circumferential_direction))
    radius = exact(surface.radius)
    center = exact(surface.start_angle)+sweep/2
    slack = abs(sweep)*tolerance/max(radius*abs(sweep), tolerance)
    half_span = abs(sweep)/2+slack
    # For a separated source circle intersection, the radial norm is
    # exactly radius. A dot product against the center ray classifies the
    # entire lifted interval for 0 < half_span < pi, including major arcs.
    width = certified_compare("r4.parallel.half_span", lambda e: e.sub(half_span, e.pi()), 0, entities=entities)
    if width is not Outcome.BELOW:
        return True

    def margin(engine):
        sine, cosine = engine.sincos(center)
        root = engine.sqrt(square)
        xx = _quadratic_value(engine, x, dx, root)
        yy = _quadratic_value(engine, y, dy, root)
        projected = engine.add(engine.mul(xx, cosine), engine.mul(yy, sine))
        return engine.sub(projected, engine.mul(radius, engine.cos(half_span)))

    return certified_compare("r4.parallel.angular_margin", margin, 0, entities=entities) is not Outcome.BELOW


def _witness(base, direction, square, rational_root, tolerance, check):
    for level in range(L_MAX+1):
        check()
        engine = Canonical(level)
        try:
            if rational_root is not None:
                boxes = tuple(engine.box(p) for p in _add_scaled(base, direction, rational_root))
            else:
                root = engine.sqrt(square)
                boxes = tuple(_quadratic_value(engine, p, v, root) for p, v in zip(base, direction, strict=True))
            lower = tuple(float(box.lo) for box in boxes)
            upper = tuple(float(box.hi) for box in boxes)
        except _BudgetExhausted:
            continue
        except OverflowError as error:
            raise R4SupportRefusal("parallel-cylinder output exceeds binary representation") from error
        if lower != upper or not all(map(isfinite, lower)):
            continue
        # One rounded binary record for every point of this enclosure. L1
        # bounds its Euclidean error; affine interpolation extends the end
        # bounds over an emitted straight segment.
        error = sum(max(abs(Fraction(x)-b.lo), abs(Fraction(x)-b.hi)) for x, b in zip(lower, boxes, strict=True))
        if error <= tolerance:
            return lower
    raise R4SupportRefusal("parallel-cylinder witness rounding or positional bound is unresolved")


def require_parallel_axes(first, second):
    if any(exact_cross(exact_vector(first.axis), exact_vector(second.axis))):
        raise R4SupportRefusal("nonparallel cylinder pair lacks jointly isolated fold, seam and cap events")


def refuse_separated_affine_pair(first, second, first_frame, second_frame):
    # The transverse center offset gives a normal orthogonal to both exact
    # axes. Their parallelism is required by the caller.
    axis = first_frame[2]
    offset = _sub(exact_vector(second.origin), exact_vector(first.origin))
    axis_squared, along = exact_dot(axis, axis), exact_dot(offset, axis)
    normal = tuple(axis_squared*d - along*a for d, a in zip(offset, axis, strict=True))
    separation = exact_dot(normal, offset)
    if separation <= 0:
        return

    def extent_squared(surface, frame):
        radial, transverse, _ = frame
        return exact(surface.radius)**2 * (
            exact_dot(normal, radial)**2 + exact_dot(normal, transverse)**2
        )

    first_extent = extent_squared(first, first_frame)
    second_extent = extent_squared(second, second_frame)
    margin = separation**2 - first_extent - second_extent
    # This tests separation > sqrt(first_extent) + sqrt(second_extent)
    # without evaluating square roots or treating exact contact as a gap.
    if margin > 0 and margin**2 > 4*first_extent*second_extent:
        raise R4SupportRefusal("affine parallel cylinder segment contradicts certified radial separation")


@dataclass(frozen=True, slots=True)
class ParallelRadialGap:
    distance_squared: Fraction
    radius_limit: Fraction
    external: bool

    def lower_bound(self, tolerance: Fraction) -> Fraction:
        distance = Canonical(L_MAX).sqrt(self.distance_squared)
        lower = distance.lo-self.radius_limit if self.external else self.radius_limit-distance.hi
        # The exact squared comparison already proves a gap above tolerance.
        return max(tolerance, lower)


def parallel_radial_gap(distance_squared, first_radius, second_radius, tolerance):
    radius_difference = abs(first_radius-second_radius)
    if tolerance >= radius_difference and distance_squared <= (tolerance-radius_difference)**2:
        raise R4SupportRefusal("parallel cylinder support coincidence is tolerance-only")
    radius_sum = first_radius+second_radius
    if distance_squared > radius_sum**2:
        if distance_squared > (radius_sum+tolerance)**2:
            return ParallelRadialGap(distance_squared, radius_sum, external=True)
        raise R4SupportRefusal("external cylinder gap reaches the pair tolerance")
    if distance_squared < radius_difference**2:
        if radius_difference > tolerance and distance_squared < (radius_difference-tolerance)**2:
            return ParallelRadialGap(distance_squared, radius_difference, external=False)
        raise R4SupportRefusal("nested cylinder gap reaches the pair tolerance")
    return None


def parallel_axial_gap(low, high, tolerance):
    if high >= low:
        return None
    gap = low-high
    if gap <= tolerance:
        raise R4SupportRefusal("axial cylinder gap reaches the pair tolerance")
    return gap


def parallel_cylinder_geometry(first, second, tolerance, check):
    from .analytic_supports import SupportIntersection

    check()
    first, second = sorted((first, second), key=definition_checksum)
    entities = tuple(map(definition_checksum, (first, second)))
    axis, other_axis = map(exact_vector, (first.axis, second.axis))
    require_parallel_axes(first, second)
    origin, other_origin = map(exact_vector, (first.origin, second.origin))
    for surface, center in ((first, origin), (second, other_origin)):
        patch_frame_coordinates(surface, center, entities=entities)
    tolerance = exact(tolerance)
    if tolerance < 0:
        raise R4SupportRefusal("negative cylinder pair tolerance")
    orientation = exact_dot(axis, other_axis)
    offset = _sub(other_origin, origin)
    z0 = exact_dot(offset, axis)
    displacement = _add_scaled(offset, axis, -z0)
    distance2 = exact_dot(displacement, displacement)
    r, s = map(exact, (first.radius, second.radius))
    radius_difference = abs(r-s)
    if not distance2 and not radius_difference:
        # Coincidence is a support result. A5/E9 decides the actual finite
        # faces' authored rectangle overlap and ownership in batch dispatch.
        return SupportIntersection(coincident=True)
    if parallel_radial_gap(distance2, r, s, tolerance) is not None:
        return SupportIntersection()

    first_low, first_high = sorted((0, exact(first.height)))
    second_low, second_high = sorted((z0, z0+orientation*exact(second.height)))
    low, high = max(first_low, second_low), min(first_high, second_high)
    if parallel_axial_gap(low, high, tolerance) is not None:
        return SupportIntersection()
    if 0 < high-low <= tolerance:
        raise R4SupportRefusal("positive axial overlap would collapse to a point under the pair tolerance")

    # |p|²=r², |p-d|²=s² gives p=w*d ± sqrt(k)*(axis x d).
    # d² is positive here; the internal/external tangent gives k=0 exactly.
    w = (r*r-s*s+distance2)/(2*distance2)
    square = r*r/distance2-w*w
    rational_root = _rational_root(square)
    base = _add_scaled(origin, displacement, w)
    across = exact_cross(axis, displacement)
    middle = _add_scaled(base, axis, (low+high)/2)
    segments, points = [], []
    for sign in ((1,) if not square else (-1, 1)):
        check()
        direction = tuple(sign*x for x in across)
        root_id = (*entities, str(sign), str(square))
        # Both operands are required, even when the first is exterior.
        admitted = [_angular_station(surface, middle, direction, square, rational_root, tolerance, root_id)
                    for surface in (first, second)]
        if not all(admitted):
            continue
        start = _witness(_add_scaled(base, axis, low), direction, square, rational_root, tolerance, check)
        if low == high:
            if start in points:
                raise R4SupportRefusal("distinct cylinder stations collapse to one point record")
            points.append(start)
            continue
        end = _witness(_add_scaled(base, axis, high), direction, square, rational_root, tolerance, check)
        segment = tuple(sorted((start, end)))
        if start == end or segment in segments:
            raise R4SupportRefusal("distinct finite cylinder stations collapse in segment records")
        segments.append(segment)
    return SupportIntersection(segments=tuple(sorted(segments)), points=tuple(sorted(points)))
