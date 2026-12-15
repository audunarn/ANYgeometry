"""Certified source lifts and junction order for default angular arrangements."""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from functools import cmp_to_key
from math import tau

from . import r4_cylinder_ordering as order
from .arrangement_geometry import LinePath
from .branch_curves import BezierQuadricCurve
from .exact_curves import EllipticArc
from .errors import GeometryError
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact, exact_dot, exact_vector
from .line_ranges import LineRange
from .surfaces import Cone
from .r4_angular_patch import certified_support_patch_frame
from .r4_trim_membership import TrimMembershipRefusal, _coordinates


@dataclass(frozen=True, slots=True)
class StoredChart:
    face_id: int
    support: object
    origin: tuple
    frame: tuple
    # ``AngularLoop.bind`` results on this chart by id(loop), holding the loop (its lifetime, not module state).
    _binds: dict = field(default_factory=dict, init=False, compare=False, hash=False, repr=False)

    @classmethod
    def bind(cls, face_id, support):
        _, inverse = certified_support_patch_frame(support, entities=(face_id,))
        return cls(face_id, support, exact_vector(support.origin), inverse)

    @property
    def sweep(self):
        return exact(self.support.sweep_angle)

    @property
    def height(self):
        return exact(self.support.height)

    @property
    def trim(self):
        return self

    def refuse(self, predicate, reason):
        raise TrimMembershipRefusal(self.face_id, predicate, reason)


def order_outgoing(chart, edges, outgoing, check):
    """Use the existing graph's incidence and certify its cyclic order."""
    for entries in outgoing:
        if len(entries) <= 2:
            continue
        check()
        endpoints = {
            (index, forward): order.Endpoint(chart, edges[index].curve, exact(0 if forward else 1),
                                             1 if forward else -1)
            for _, _, index, forward in entries
        }

        if type(chart.support) is Cone:
            apex = {key: _apex_endpoint(endpoint) for key, endpoint in endpoints.items()}
            if any(apex.values()):
                if not all(apex.values()):
                    chart.refuse("cone_ordering", "junction mixes regular and collapsed chart endpoints")
                entries.sort(key=cmp_to_key(lambda a, b: _compare_apex(endpoints[a[2:]], endpoints[b[2:]])))
                continue
        try:
            entries.sort(key=cmp_to_key(lambda a, b: order.compare_endpoints(endpoints[a[2:]], endpoints[b[2:]])))
        except TrimMembershipRefusal as refusal:
            # A ray on the +x cut whose side is not decidable (an axial rate that
            # is exactly 0 but only enclosed) leaves the linear order undecided,
            # not the cyclic one. Retry the whole junction from one cut in its
            # widest ray gap; the cycle walk reads only cyclic successors. Any
            # failure of the retry keeps the original refusal.
            try:
                cut = order.junction_cut(endpoints.values())
                if cut is not None:
                    entries.sort(key=cmp_to_key(
                        lambda a, b: order.compare_endpoints(endpoints[a[2:]], endpoints[b[2:]], cut)))
            except (GeometryError, ArithmeticError, ValueError):
                cut = None
            if cut is None:
                raise refusal from None


def _apex_endpoint(endpoint):
    chart = endpoint.ordering
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            (x, y, z), _, _ = order._world_jet(engine, chart, endpoint.curve, endpoint.parameter)
            support = chart.support
            radius = order._add(engine.box(exact(support.radius_start)),
                                order._scale(z, (exact(support.radius_end)-exact(support.radius_start))/chart.height))
            separate_axis = x.lo > 0 or x.hi < 0 or y.lo > 0 or y.hi < 0
            if radius.lo > 0 and separate_axis:
                return False
            if x.lo == x.hi == y.lo == y.hi == radius.lo == radius.hi == 0:
                return True
            if radius.hi < 0:
                break
        except _BudgetExhausted:
            continue
    if _apex_branch(endpoint) is not None:
        return True
    chart.refuse("cone_ordering", "endpoint has no proved regular or collapsed cone chart")


def _apex_branch(endpoint):
    """Exact data of a quadric branch that sits on this cone's apex at the endpoint, else None.

    A linear QuadricIntersectionCurve is ``T(O + s(theta)*D(theta))`` with
    ``theta = start + sweep*t`` and ``s`` the stored branch root of
    ``a*s**2 + b*s + c``. When its ruled support is a cone whose transformed
    apex is exactly the chart apex and the apex lies exactly on the second
    support (``c == 0`` in exact arithmetic), the roots are ``0`` and
    ``-b/a``; the stored branch takes ``0`` exactly where ``sign(b) ==
    branch``. A certified sign of ``b`` at the endpoint angle therefore
    proves the endpoint is the apex, although its interval station can
    never shrink to it.
    """
    from .quadric_algebra import build_hp
    from .quadric_curves import QuadricIntersectionCurve
    from .r4_quadric_station import _coefficients, _definition

    chart, curve = endpoint.ordering, endpoint.curve
    if (type(curve) is not QuadricIntersectionCurve or curve.parameterization != "linear"
            or curve.branch not in (1, -1) or build_hp(curve.first, curve.second)[0].is_zero()):
        return None
    try:
        origin, rows, quadric = _definition(curve)
    except GeometryError:
        return None
    apex, *harmonics = rows[0]
    if any(any(vector) for vector in harmonics):
        return None
    transform = tuple(exact_vector(row) for row in curve.transform[:3])
    world = tuple(row[3] + sum(r*(o+a) for r, o, a in zip(row[:3], origin, apex, strict=True))
                  for row in transform)
    matrix, linear, constant = quadric
    on_quadric = (constant + sum(apex[i]*matrix[i][j]*apex[j] for i in range(3) for j in range(3))
                  + 2*sum(p*q for p, q in zip(apex, linear, strict=True)))
    # The chart origin is the cone's apex only for a zero start radius.
    if exact(chart.support.radius_start) != 0 or world != tuple(chart.origin) or on_quadric != 0:
        return None
    theta = exact(curve.start_angle) + exact(curve.sweep_angle)*exact(endpoint.parameter)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            b = _coefficients(engine, rows, quadric, engine.box(theta))[4][1]
            if order._sign(b) == curve.branch:
                return rows, quadric, transform, theta
            return None
        except _BudgetExhausted:
            continue
    return None


def _departure_ray(engine, endpoint, data):
    """Chart ray along which the branch leaves the apex, from a certified angle bracket.

    The branch stays at the apex while ``sign(b) == branch`` and leaves on
    the first sign change of ``b``, where its root becomes ``-b/a`` with sign
    ``branch*sign(a)``. A certified opposite sign of ``b`` at ``theta_eps``
    brackets that first change in ``[theta0, theta_eps]``; over the bracket
    ``a`` keeps a certified sign and the outgoing ray is
    ``branch*sign(a)*T(D(theta))`` for some ``theta`` in the bracket.
    """
    from .r4_oblique_cone_section import section_sincos
    from .r4_quadric_station import _coefficients, _ruling_coefficients
    from .r4_trim_membership import _linear

    rows, quadric, transform, theta = data
    curve = endpoint.curve
    step = exact(curve.sweep_angle)*endpoint.oriented
    for power in range(64, 0, -4):
        far = theta + step/2**power
        b = _coefficients(engine, rows, quadric, engine.box(far))[4][1]
        if b.lo > 0 or b.hi < 0:
            if order._sign(b) == -curve.branch:
                break
    else:
        raise _BudgetExhausted()
    middle, radius = (theta+far)/2, abs(far-theta)/2
    sine, cosine = (type(value)(max(-1, value.lo-radius), min(1, value.hi+radius))
                    for value in section_sincos(engine, middle))
    _, d, _, _, (a, _, _), _ = _ruling_coefficients(engine, rows, quadric, sine, cosine)
    sign = curve.branch*order._sign(a)
    if not sign:
        raise _BudgetExhausted()
    world = tuple(order._scale(_dot_box(engine, row[:3], d), sign) for row in transform)
    return tuple(_linear(world, basis) for basis in endpoint.ordering.frame[:2])


def _dot_box(engine, row, vector):
    total = engine.box(0)
    for weight, value in zip(row, vector, strict=True):
        total = engine.add(total, engine.mul(weight, value))
    return total


def _apex_coordinate(engine, endpoint):
    chart = endpoint.ordering
    if abs(chart.sweep) == exact(tau):
        return periodic_coordinates(chart, endpoint.curve, endpoint.parameter)[0]
    branch = _apex_branch(endpoint)
    if branch is not None:
        ray = _departure_ray(engine, endpoint, branch)
    else:
        _, velocity, _ = order._world_jet(engine, chart, endpoint.curve, endpoint.parameter)
        ray = tuple(order._scale(value, endpoint.oriented) for value in velocity[:2])
    center = exact(chart.support.start_angle) + chart.sweep/2
    angle = _ray_phase(engine, ray, center)
    return order._add(engine.box(exact(.5)), order._scale(angle, 1/chart.sweep))


def _compare_apex(first, second):
    # At the collapsed endpoint the chart's counterclockwise embedding is
    # the descending order of the limiting angular coordinates.
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            difference = order._sub(_apex_coordinate(engine, second), _apex_coordinate(engine, first))
            sign = order._sign(difference)
            if sign:
                return sign
        except _BudgetExhausted:
            continue
    first.ordering.refuse("cone_ordering", "outgoing apex azimuths cannot be separated")


def _ray_phase(engine, ray, reference):
    """Enclose a ray angle relative to a given reference."""
    x, y = ray
    sine, cosine = order._sincos(engine, reference)
    along = order._add(order._product(x, cosine), order._product(y, sine))
    across = order._sub(order._product(y, cosine), order._product(x, sine))
    return engine.atan2(across, along)


def _arc_phase(chart, curve):
    """Exact phase of an arc whose transverse projection is a circle about the axis, else None."""
    center = _coordinates(curve.center, chart.origin, chart.frame)
    a, b = (tuple(exact_dot(vector, row) for row in chart.frame[:2])
            for vector in (curve.u_vector, curve.v_vector))
    determinant = a[0]*b[1] - a[1]*b[0]
    if (any(center[:2]) or not determinant or exact_dot(a, b)
            or exact_dot(a, a) != exact_dot(b, b)):
        return None
    orientation = 1 if determinant > 0 else -1
    start, sweep = exact(curve.start_angle), exact(curve.sweep_angle)
    return a, orientation*start, orientation*sweep


# Pieces a finite source curve may be cut into before its turn is refused.
_TURN_PIECES = 256


def _ellipse_source(chart, curve):
    """Chart-local enclosure of a finite source ellipse over a parameter interval."""
    from .r4_angular_loop import _trig

    center = _coordinates(curve.center, chart.origin, chart.frame)
    a, b = (tuple(exact_dot(vector, row) for row in chart.frame)
            for vector in (curve.u_vector, curve.v_vector))
    start, sweep = exact(curve.start_angle), exact(curve.sweep_angle)

    def enclose(engine, lower, upper):
        angle = order._add(engine.box(start), order._scale(order.Box(lower, upper), sweep))
        sine, cosine = _trig(engine, angle)
        return tuple(order._add(engine.box(c), order._add(order._scale(cosine, p), order._scale(sine, q)))
                     for c, p, q in zip(center, a, b, strict=True))

    def on_seam_ray(engine, parameter):
        """Whether the station is proved to lie on the exact +x ray of the local frame."""
        if not (center[1] or a[1] or b[1]):
            # The transverse ordinate vanishes identically.
            return enclose(engine, parameter, parameter)[0].lo > 0
        if start+parameter*sweep:
            return False
        # Only the zero angle has an exact rational sine and cosine.
        return center[1]+a[1] == 0 and center[0]+a[0] > 0
    return enclose, on_seam_ray


def _branch_source(chart, curve):
    """Chart-local enclosure of a stored polynomial branch over a parameter interval."""
    from .r4_branch_station import branch_jet
    from .r4_trim_membership import _local_point

    def enclose(engine, lower, upper):
        point, = branch_jet(engine, curve, order.Box(lower, upper), order=0)
        return _local_point(chart, point)
    return enclose, lambda engine, parameter: False


def _excludes_axis(point):
    return any(value.lo > 0 or value.hi < 0 for value in point[:2])


class _TurnBudget(_BudgetExhausted):
    """The piece budget ran out at this precision level."""


# Largest accepted width of a lifted chart coordinate from a source enclosure.
_LIFT_WIDTH = Fraction(1, 2**60)


def _source_turn(engine, chart, enclose, lower, upper):
    """Continuous azimuth change of the finite source curve from ``lower`` to ``upper``.

    Each accepted piece has a transverse enclosure that excludes the axis, so the
    piece lies in an open half-plane through the axis and its azimuth change is the
    principal angle between its end rays. A piece that cannot be separated from the
    axis, or whose enclosure or angle is not evaluable at this level, is split; a
    curve through the axis therefore exhausts the piece budget at every level.
    """
    if lower == upper:
        return order._ZERO
    if upper < lower:
        turn = _source_turn(engine, chart, enclose, upper, lower)
        return order.Box(-turn.hi, -turn.lo)
    # The end stations are probed first: one that is not evaluable at this
    # level goes to the next level rather than through the piece budget.
    for end in (lower, upper):
        enclose(engine, end, end)
    total = order._ZERO
    todo = [(lower, upper)]
    pieces = 0
    while todo:
        first, last = todo.pop()
        pieces += 1
        if pieces > _TURN_PIECES:
            raise _TurnBudget()
        try:
            separated = _excludes_axis(enclose(engine, first, last))
        except _BudgetExhausted:
            separated = False
        if separated:
            # An endpoint that is not evaluable at this level stays so after a
            # split; it goes to the next level instead.
            (px, py, _), (qx, qy, _) = (enclose(engine, t, t) for t in (first, last))
            along = order._add(order._product(px, qx), order._product(py, qy))
            across = order._sub(order._product(px, qy), order._product(py, qx))
            try:
                total = order._add(total, engine.atan2(across, along))
                continue
            except _BudgetExhausted:
                pass
        middle = (first+last)/2
        todo.extend(((middle, last), (first, middle)))
    return total


def _resolved(engine, chart, lifted, period, on_seam_ray, parameter):
    """The certified chart coordinate, or None while its seam side or width is open.

    ``lifted`` is the station's angle from the chart start; the chart seams are
    the whole turns ``k*period`` (period 2*pi), at coordinates ``k*period/sweep``,
    which for a binary64 sweep are not the integers. A lifted angle that meets a
    seam is accepted only when the station is proved to lie on the seam ray: the
    seam is the exact +x ray of the local frame (start angle zero) and the source
    proves the station on that ray; the coordinate is then that seam's. Otherwise
    the angle must exclude every seam, the coordinate be at most 2**-60 wide, and
    its float midpoint lie strictly between the floats of the neighbouring seams,
    so the float keeps the side.
    """
    turns = engine.div(lifted, period)
    lowest, highest = -((-turns.lo) // 1), turns.hi // 1
    if lowest <= highest:
        if lowest == highest and not exact(chart.support.start_angle) and on_seam_ray(engine, parameter):
            if not lowest:
                return order.Box(Fraction(0), Fraction(0))
            return engine.div(engine.mul(lowest, period), chart.sweep)
        return None
    coordinate = engine.div(lifted, chart.sweep)
    if coordinate.hi-coordinate.lo > _LIFT_WIDTH:
        return None
    seams = sorted(float(_midpoint_of(engine.div(engine.mul(k, period), chart.sweep))) for k in (highest, highest+1))
    middle = float((coordinate.lo+coordinate.hi)/2)
    return coordinate if seams[0] < middle < seams[1] else None


def _midpoint_of(box):
    return (box.lo+box.hi)/2


def _line_phase(chart, curve, parameter):
    endpoints = (curve.exact_point(0), curve.exact_point(1)) if type(curve) is LineRange else (curve.start, curve.end)
    (ax, ay, az), (bx, by, bz) = (_coordinates(p, chart.origin, chart.frame) for p in endpoints)
    dot = ax*bx + ay*by
    if ax*by == ay*bx and dot <= 0 and ((ax or ay) and (bx or by) or not (ax or ay or bx or by)):
        chart.refuse("seam_lift", "line crosses or lies on the azimuth axis")
    x, y, z = (ax+(bx-ax)*parameter, ay+(by-ay)*parameter, az+(bz-az)*parameter)
    middle = ((ax+bx)/2, (ay+by)/2)
    # A line endpoint on the axis inherits the limiting ray of the segment.
    return (x, y) if x or y else middle, middle, z


def periodic_coordinates(chart, curve, parameter):
    """Lift a finite source station to the chart copy occupied by the curve."""
    parameter = exact(parameter)
    if not 0 <= parameter <= 1 or abs(chart.sweep) != exact(tau):
        chart.refuse("seam_lift", "missing finite station or full-turn chart")
    start = exact(chart.support.start_angle)
    direction = 1 if chart.sweep > 0 else -1
    is_arc = False
    enclose = None
    if type(curve) is EllipticArc:
        circle = _arc_phase(chart, curve)
        if circle is None:
            # The finite source ellipse is not an exact circle about the axis:
            # lift it by its certified continuous azimuth instead.
            enclose, on_seam_ray = _ellipse_source(chart, curve)
        else:
            is_arc = True
            ray, phase, rate = circle
    elif type(curve) in (LinePath, LineRange):
        ray, anchor, z = _line_phase(chart, curve, parameter)
    elif type(curve) is BezierQuadricCurve:
        enclose, on_seam_ray = _branch_source(chart, curve)
    else:
        chart.refuse("seam_lift", f"unbound periodic source {type(curve).__name__}")

    failure = "copy"
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            period = engine.mul(2, engine.pi())
            if is_arc:
                base = engine.add(_ray_phase(engine, tuple(engine.box(v) for v in ray), start), phase)
                middle = engine.add(base, rate/2)
                station = engine.add(base, rate*parameter)
                point, _, _ = order._world_jet(engine, chart, curve, parameter)
                height = point[2]
            elif enclose is not None:
                half = exact(.5)
                ray = enclose(engine, half, half)
                if not _excludes_axis(ray):
                    raise _BudgetExhausted()
                middle = _ray_phase(engine, ray[:2], start)
                station = engine.add(middle, _source_turn(engine, chart, enclose, half, parameter))
                height = enclose(engine, parameter, parameter)[2]
            else:
                middle = _ray_phase(engine, tuple(engine.box(v) for v in anchor), start)
                along = exact_dot(anchor, ray)
                across = anchor[0]*ray[1] - anchor[1]*ray[0]
                station = engine.add(middle, engine.atan2(across, along))
                height = engine.box(z)
            winding = engine.div(engine.mul(direction, middle), period)
            turn = winding.lo // 1
            if winding.hi // 1 == turn:
                lifted = engine.sub(station, engine.mul(direction*turn, period))
                coordinates = engine.div(lifted, chart.sweep), engine.div(height, chart.height)
                if enclose is None:
                    return coordinates
                resolved = _resolved(engine, chart, lifted, period, on_seam_ray, parameter)
                if resolved is not None:
                    return resolved, coordinates[1]
                failure = "side"
            else:
                failure = "copy"
        except _TurnBudget:
            failure = "turn"
        except _BudgetExhausted:
            failure = "copy"
    # The finest level's outcome names the refusal.
    chart.refuse("seam_lift", {
        "turn": "source curve meets the azimuth axis or its turn is ambiguous",
        "side": "source station is not resolved to one side of the seam within 2**-60",
        "copy": "source midpoint does not select a unique chart copy"}[failure])


def require_plane_seam(plane, cylinder, tolerance, entities):
    """Refuse a candidate seam ruling whose planar incidence is uncertified."""
    from .exact_predicates import exact_cross
    from .r4_angular_patch import AngularPatchRefusal

    normal = exact_cross(exact_vector(plane.u_vector), exact_vector(plane.v_vector))
    normal_squared = exact_dot(normal, normal)
    limit_squared = exact(tolerance)**2 * normal_squared
    axial = exact_dot(cylinder.axis, normal)*exact(cylinder.height)
    if axial**2 > 4*limit_squared:
        return
    offset = tuple(a-b for a, b in zip(exact_vector(cylinder.origin), exact_vector(plane.origin), strict=True))
    constant = exact_dot(offset, normal)
    radial = exact_dot(cylinder.radial_direction, normal)*exact(cylinder.radius)
    transverse = exact_dot(cylinder.circumferential_direction, normal)*exact(cylinder.radius)
    start = exact(cylinder.start_angle)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        sine, cosine = order._sincos(engine, start)
        first = order._add(engine.box(constant),
                           order._add(order._scale(cosine, radial), order._scale(sine, transverse)))
        last = order._add(first, engine.box(axial))
        if any(box.lo > 0 and box.lo**2 > limit_squared or
               box.hi < 0 and box.hi**2 > limit_squared for box in (first, last)):
            return
        if first.lo == first.hi == last.lo == last.hi == 0:
            return
        if all(max(box.lo**2, box.hi**2) <= limit_squared for box in (first, last)):
            break
    # Sector endpoint incidence (docs/SECTOR_ENDPOINT_INCIDENCE.md): an exactly axial plane whose exact ruling lies
    # within the storage-rounding allowance of the stored start edge is incident to that closed end, the shared edge of
    # the adjacent sectors; the certificate accepts the same interval. The model tolerance does not enter.
    if axial == 0:
        from .r4_legacy_plane_cylinder import endpoint_allowance
        reach = exact(cylinder.radius)*endpoint_allowance(start)
        if all(max(box.lo**2, box.hi**2) <= reach**2*normal_squared for box in (first, last)):
            return
    raise AngularPatchRefusal("uncertified_seam_ruling", entities)
