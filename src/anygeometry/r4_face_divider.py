"""Source-certified dividers and hole ownership on authored cylinder sectors."""

from .errors import GeometryError
from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, exact
from .r4_cap_contact_split import _piece
from .r4_coincident_cylinders import _chord_exceeds
from .r4_cone_trim import require_native_extent
from .r4_trim_membership import (
    AlgebraicChildTrim, CylinderTrim, RationalChildTrim, TrimMembershipRefusal,
    _coordinates, _det, certificate_for, exact_ray, trim_membership_enabled,
)
from .surfaces import Cylinder


def _side(value):
    return (value > 0) - (value < 0)


def certified_divider(model, face, start, end, chains, tolerance):
    """Prove a finite ruling or a horizontal circular divider before mutation."""
    if not trim_membership_enabled():
        raise GeometryError("certified divider requires active R4 trim membership")

    def refuse(reason):
        raise TrimMembershipRefusal(face.id, "support_divider", reason)

    if type(face.surface) is not Cylinder:
        refuse("cone divider topology has no certified sector split")
    trim = certificate_for(model, face.id, material_holes=True)
    if type(trim) not in (CylinderTrim, RationalChildTrim, AlgebraicChildTrim):
        refuse("divider requires a bound authored rectangular cylinder trim")
    if len(trim.holes) != len(face.holes):
        refuse("divider requires source binding for every hole")

    def local(vertex):
        return _coordinates(model.vertex_position(vertex), trim.origin, trim.frame)

    first, last = a, b = local(start), local(end)
    if any(x*x + y*y != trim.radius**2 for x,y,_ in (a,b)):
        refuse("divider endpoint does not lie on the exact cylinder")
    rays = tuple(exact_ray(x,y) for x,y,_ in (a,b))
    low, high = trim.heights

    if rays[0] == rays[1] and tuple(sorted((a[2], b[2]))) == trim.heights:
        ray = rays[0]
        if _det(trim.sides[0], ray) <= 0 or _det(ray, trim.sides[1]) <= 0:
            refuse("ruling must lie strictly between the two authored sides")
        coordinate = lambda point: _det(ray, exact_ray(*point[:2]))
        curve = None
    elif a[2] == b[2] and low < a[2] < high and set(rays) == set(trim.sides):
        ray = None
        height = a[2]
        coordinate = lambda point: point[2] - height
        if _det(*rays) > 0:
            curve = _piece(model, trim, height, start, end).curve
        else:
            curve = _piece(model, trim, height, end, start).curve.subcurve(1, 0)
    else:
        refuse("divider is neither a complete authored ruling nor a horizontal section")

    length_tolerance = exact(tolerance)
    engine = Canonical(L_MAX)
    try:
        for endpoint in (first, last):
            require_native_extent(engine, trim, tuple(engine.box(value) for value in endpoint), length_tolerance)
    except _BudgetExhausted as error:
        raise TrimMembershipRefusal(face.id, "support_divider", "native cut extent is unresolved") from error

    child_sides = []
    for chain in chains:
        signs = {_side(coordinate(local(model.oriented_start_vertex(use)))) for use in chain} - {0}
        if len(signs) != 1:
            refuse("authored boundary chain does not lie on one side of the divider")
        child_sides.append(signs.pop())
    if child_sides[0] == child_sides[1]:
        refuse("divider does not separate the two authored chains")

    assigned = [[], []]
    for index, (loop, hole) in enumerate(zip(face.holes, trim.holes, strict=True), start=1):
        clearance = length_tolerance + hole.boundary_error
        if ray is not None:
            signs = {_side(_det(ray, side)) for side in hole.sides}
            separated = all(_chord_exceeds(ray, side, trim.radius, clearance) for side in hole.sides)
        else:
            signs = {_side(value-height) for value in hole.heights}
            separated = min(abs(value-height) for value in hole.heights) > clearance
        if len(signs) != 1 or 0 in signs or not separated:
            refuse(f"divider intersects, touches or cannot separate hole {index}")
        assigned[child_sides.index(signs.pop())].append(loop)
    return curve, tuple(assigned[0]), tuple(assigned[1])
