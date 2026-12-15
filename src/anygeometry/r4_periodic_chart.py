"""Continuous authored angular sectors and their native chart lifts."""

from fractions import Fraction
from itertools import combinations
from math import tau

from .errors import GeometryError
from .exact_predicates import L_MAX, Canonical, _BudgetExhausted, exact, exact_vector
from .r4_trim_membership import (AlgebraicChildTrim, ConeTrim, CylinderTrim, OrthogonalCylinderTrim, RationalChildTrim,
                                 TrimMembershipRefusal, _det, _ray_dot, certificate_for,
                                 oblique_trim_bound, trim_membership_enabled)
from .surfaces import Cone, Cylinder


def full_turn_sector(trim):
    return type(trim) is CylinderTrim and abs(trim.support.sweep_angle) == tau


def require_extent(trim, tolerance):
    """The native patch must cover the source wedge, including the seam gap."""
    support = trim.support
    height, width = exact(support.height), abs(exact(support.sweep_angle))
    low, high = sorted((0, height))
    if not low <= trim.heights[0] < trim.heights[1] <= high:
        raise TrimMembershipRefusal(trim.face_id, "angular_lift", "authored sector exceeds the native axial extent")
    tolerance = exact(tolerance)
    slack = width*tolerance/max(trim.radius*width, tolerance)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        period = engine.mul(2, engine.pi())
        if width+2*slack >= period.hi:
            return
        if width+2*slack < period.lo:
            break
    raise TrimMembershipRefusal(trim.face_id, "angular_lift", "native seam gap is not covered at the effective tolerance")


def validate_periodic_face(model, face_id):
    """Return a topology verdict when the active source proof covers this face."""
    if not trim_membership_enabled():
        return None
    surface = model.faces[face_id].surface
    if type(surface) is not Cylinder or abs(surface.sweep_angle) != tau:
        return None
    try:
        trim = certificate_for(model, face_id, material_holes=True)
        if not full_turn_sector(trim):
            return None
        require_extent(trim, model.tolerance.length)
        residual = exact(model.tolerance.effective_surface_residual())
        for sector in (trim,*trim.holes):
            if sector.boundary_error > residual:
                raise TrimMembershipRefusal(face_id, "angular_lift",
                                            "authored boundary exceeds the certified surface residual")
            _require_loop_area(sector,model.tolerance)
    except GeometryError as error:
        return [str(error)]
    return []


def _unqualified_trim_problems(surface, face_id, refusal=None):
    from .r4_angular_patch import AngularPatchRefusal, angular_patch_enabled, require_trim_decision_frame

    if not angular_patch_enabled():
        return None
    try:
        require_trim_decision_frame(surface, face_id)
    except AngularPatchRefusal:
        return None
    if refusal is None:
        refusal = TrimMembershipRefusal(face_id, "authored_trim_validation",
                                        "boundary has no certified authored trim")
    return [str(refusal)]


def validate_authored_angular_face(model, face_id):
    """Validate the complete admitted boundary in one continuous chart."""
    if not trim_membership_enabled():
        return None
    face = model.faces[face_id]
    if type(face.surface) is Cone and model.interior_edges:
        from .r4_cone_interior import validate_cone_graph_child
        verdict = validate_cone_graph_child(model,face)
        if verdict is not None:
            return verdict
    if type(face.surface) is Cylinder and abs(face.surface.sweep_angle)==tau:
        verdict = validate_periodic_face(model,face_id)
        if verdict is not None:
            return verdict
    try:
        face_trim = certificate_for(model,face_id,material_holes=True)
    except TrimMembershipRefusal as error:
        if error.predicate in ("rational_cap_membership", "input_range"):
            return [str(error)]
        return _unqualified_trim_problems(face.surface, face_id, error)
    oblique = oblique_trim_bound(face_trim)
    if not oblique and type(face_trim) not in (
        CylinderTrim, ConeTrim, OrthogonalCylinderTrim, RationalChildTrim, AlgebraicChildTrim
    ):
        return _unqualified_trim_problems(face.surface, face_id)
    sectors = (face_trim,*face_trim.holes) if type(face_trim) is CylinderTrim else (face_trim,)
    try:
        extent_squared = None
        policy = model.tolerance
        for sector in sectors:
            residual = exact(policy.surface_residual)
            if sector.boundary_error>residual:
                if extent_squared is None:
                    points = tuple(exact_vector(model.vertex_position(model.oriented_start_vertex(use)))
                                   for use in face.loop)
                    extent_squared = sum((max(row)-min(row))**2 for row in zip(*points,strict=True))
                if sector.boundary_error**2>exact(policy.relative_length)**2*extent_squared:
                    raise TrimMembershipRefusal(face_id,"surface_residual",
                                                "authored boundary exceeds the certified surface residual")
            if oblique:
                from .r4_oblique_trim import validate_model_chart
                validate_model_chart(model,sector,policy)
            elif type(sector) is OrthogonalCylinderTrim:
                _require_orthogonal_chart(sector,policy)
            else:
                if type(sector) is RationalChildTrim:
                    _require_rational_child_chart(sector, policy)
                _require_loop_area(sector,policy,partial=True)
        if len(sectors)>1:
            _require_hole_clearance(face_trim,policy)
    except GeometryError as error:
        return [str(error)]
    return []


def _require_rational_child_chart(trim, policy):
    from .r4_coincident_curve import _native_extent

    height = abs(exact(trim.support.height))
    if trim.shortest_ruling_span <= height*exact(policy.parameter):
        raise TrimMembershipRefusal(trim.face_id, "rational_child_clearance",
                                    "authored ruling segment is below the chart tolerance")
    _native_extent(trim, exact(policy.length))


def _require_orthogonal_chart(trim, policy):
    """Check area and clearance on the certified continuous angular chart."""
    loops = trim.projected_loops
    sweep,height = abs(exact(trim.support.sweep_angle)),abs(exact(trim.support.height))
    anchor = trim.sides[0]
    rays = {ray for loop in loops for segment in loop for ray,_ in segment}
    absolute = max(exact(policy.area),exact(policy.length)**2)
    relative = max(exact(policy.relative_area),exact(policy.relative_length)**2)
    separation = exact(policy.parameter)
    hole_separation = max(separation,exact(1.0e-10))
    failure = "orthogonal_area"
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            angles = {ray:engine.div(engine.atan2(_det(anchor,ray),_ray_dot(anchor,ray)),sweep)
                      for ray in rays}
            projected = tuple(tuple(((angles[a],lo/height),(angles[b],hi/height))
                                    for (a,lo),(b,hi) in loop) for loop in loops)
            if not all(_orthogonal_loop_area(engine,loop,absolute,relative) for loop in projected):
                continue
        except _BudgetExhausted:
            continue
        failure = "orthogonal_clearance"
        bounds = [(i,j,((min(a.lo,b.lo),max(a.hi,b.hi)),(min(c,d),max(c,d))))
                  for i,loop in enumerate(projected) for j,((a,c),(b,d)) in enumerate(loop)]
        for (i,j,first),(k,l,second) in combinations(bounds,2):
            if i==k and l-j in (1,len(projected[i])-1):
                continue
            clearance = separation if i==k else hole_separation
            if not any(max(left[0]-right[1],right[0]-left[1])>clearance
                       for left,right in zip(first,second,strict=True)):
                break
        else:
            return
    raise TrimMembershipRefusal(trim.face_id,failure,"exact projected loops do not clear the model chart tolerance")


def _orthogonal_loop_area(engine, loop, absolute, relative):
    vertices = tuple(pair[0] for pair in loop)
    width = max(u.hi for u,_ in vertices)-min(u.lo for u,_ in vertices)
    height = max(z for _,z in vertices)-min(z for _,z in vertices)
    threshold = max(absolute,relative*(width**2+height**2))
    signed = engine.box(0)
    # Green's formula integrates u dz, with horizontal edges contributing zero.
    for (u,a),(_,b) in loop:
        if a!=b:
            signed = engine.add(signed,engine.mul(u,b-a))
    return signed.lo>threshold or signed.hi<-threshold


def _require_hole_clearance(trim, policy):
    """Enclose the existing chart separation test on the exact trim rectangles."""
    sectors = (trim,*trim.holes)
    sweep,height = abs(exact(trim.support.sweep_angle)),abs(exact(trim.support.height))
    clearance = max(exact(policy.parameter),exact(1.0e-10))
    rays = tuple(ray for sector in sectors for ray in sector.sides)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            angles = tuple(engine.div(angle,sweep) for angle in ray_angles(engine,trim,rays))
        except _BudgetExhausted:
            continue
        rectangles = [(left,right,*(engine.box(value/height) for value in sector.heights))
                      for sector,left,right in zip(sectors,angles[::2],angles[1::2],strict=True)]
        outer,*holes = rectangles
        nesting = all(outer[0].hi+clearance<hole[0].lo and hole[1].hi+clearance<outer[1].lo
                      and outer[2].hi+clearance<hole[2].lo and hole[3].hi+clearance<outer[3].lo
                      for hole in holes)
        separated = all(
            a[1].hi+clearance<b[0].lo or b[1].hi+clearance<a[0].lo
            or a[3].hi+clearance<b[2].lo or b[3].hi+clearance<a[2].lo
            for a,b in combinations(holes,2))
        if nesting and separated:
            return
    raise TrimMembershipRefusal(trim.face_id,"hole_clearance","authored loops lack the required native chart clearance")


def _require_loop_area(sector, policy, *, partial=False):
    """Prove the ordinary loop-area threshold in the continuous normalized chart."""
    a, b = sector.sides
    axial = (sector.heights[1]-sector.heights[0])/abs(exact(sector.support.height))
    sweep = abs(exact(sector.support.sweep_angle))
    absolute = max(exact(policy.area),exact(policy.length)**2)
    relative = exact(policy.relative_area)
    separation = 0
    if partial:
        relative = max(relative,exact(policy.relative_length)**2)
        separation = exact(policy.parameter)
    for level in range(L_MAX+1):
        engine = Canonical(level)
        angular = engine.div(engine.atan2(_det(a,b),_ray_dot(a,b)),sweep)
        low, high = (max(absolute,relative*(width**2+axial**2)) for width in (angular.lo,angular.hi))
        if min(angular.lo,axial)>separation and angular.lo*axial>high:
            return
        if min(angular.hi,axial)<=separation or angular.hi*axial<=low:
            break
    reason = ("authored loop extent or area is below or overlaps the tolerance" if partial
              else "authored periodic loop area is below or overlaps the tolerance")
    raise TrimMembershipRefusal(sector.face_id,"cycle_cover",reason)


def anchor_direction(trim):
    """Find a rational direction in the wedge with positive dot to both limits."""
    a, b = trim.sides
    dot = _ray_dot(a, b)
    if dot >= 0:
        weight = Fraction(1)
    else:
        weight = (-dot/_ray_dot(b,b)+_ray_dot(a,a)/(-dot))/2
    return a.x+weight*b.x, a.y+weight*b.y


def _winding(revolutions):
    first, last = revolutions.lo//1, revolutions.hi//1
    if first != last:
        raise _BudgetExhausted()
    return first


def _native_delta(engine, trim, angle):
    start, sweep = exact(trim.support.start_angle), exact(trim.support.sweep_angle)
    period = engine.mul(2 if sweep > 0 else -2, engine.pi())
    delta = engine.sub(angle,start)
    winding = _winding(engine.div(delta,period))
    return engine.sub(delta,engine.mul(winding,period))


def anchor_chart(engine, trim, direction):
    """Choose the anchor's signed winding and an exact rational local frame."""
    x, y = direction
    delta = _native_delta(engine,trim,engine.atan2(y,x))
    offset = engine.div(delta,exact(trim.support.sweep_angle))
    return engine.box(y), engine.box(x), offset


def ray_angles(engine, trim, rays):
    """Lift exact incident rays into the anchor's common open semicircle."""
    if not trim_membership_enabled():
        raise GeometryError("periodic authored ray lifts require active R4 trim membership")
    x, y = anchor_direction(trim)
    start = exact(trim.support.start_angle)
    anchor = engine.add(start,_native_delta(engine,trim,engine.atan2(y,x)))
    period = engine.mul(2,engine.pi())
    angles = []
    for ray in rays:
        phase = engine.atan2(ray.y,ray.x)
        separation = engine.div(engine.sub(anchor,phase),period)
        winding = _winding(engine.add(separation,Fraction(1,2)))
        angles.append(engine.add(phase,engine.mul(winding,period)))
    return tuple(angles)


def native_parameter(engine, trim, ray):
    """Enclose the ray's own representative in the finite native parameter."""
    if not trim_membership_enabled():
        raise GeometryError("periodic native ray parameters require active R4 trim membership")
    delta = _native_delta(engine,trim,engine.atan2(ray.y,ray.x))
    parameter = engine.div(delta,exact(trim.support.sweep_angle))
    if not 0 <= parameter.lo <= parameter.hi <= 1:
        raise _BudgetExhausted()
    return parameter
