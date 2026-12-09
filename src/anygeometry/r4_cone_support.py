"""Source-certified native sections of a cone by a plane."""

from .analytic_supports import SupportIntersection
from .definition_binding import definition_checksum
from .errors import GeometryError
from .exact_predicates import Canonical, L_MAX, exact, exact_cross, exact_dot, exact_vector
from .r4_angular_patch import (
    AngularPatchRefusal, _certified_axes, _enclosed_angular_contains, angular_patch_enabled,
    require_single_turn,
)


def certified_plane_section(plane, cone, tolerance, check):
    """Return a certified native plane/cone section."""
    if not angular_patch_enabled():
        raise GeometryError("certified cone sections require the R4 angular context")
    from ._r4_curve_face import world_witness

    check()
    entities = (definition_checksum(plane), definition_checksum(cone))
    radial, transverse, axis = _certified_axes(cone, entities)
    origin = exact_vector(cone.origin)
    first, last, height = map(exact, (cone.radius_start, cone.radius_end, cone.height))
    if first == last:
        return None  # Retain the existing validation for equal-radius supports.
    slope = (last-first)/height
    normal = exact_cross(exact_vector(plane.u_vector), exact_vector(plane.v_vector))
    plane_origin = exact_vector(plane.origin)
    origin_offset = tuple(o-p for o,p in zip(origin,plane_origin,strict=True))
    offset = exact_dot(normal, origin_offset)
    axial = exact_dot(normal, axis)
    qc, qs = exact_dot(normal, radial), exact_dot(normal, transverse)
    if not (qc or qs):
        return _axis_normal_section(cone, origin, radial, transverse, axis, first, slope,
                                    -offset/axial, height, tolerance, entities)
    apex_height = -first/slope
    apex_offset = offset+apex_height*axial
    if apex_offset:
        frame, profile = (origin,radial,transverse,axis), (first,slope,height)
        coefficients = (offset,qc,qs,axial)
        if axial*axial > slope*slope*(qc*qc+qs*qs):
            from .r4_oblique_cone_section import ellipse_section

            return ellipse_section(cone,frame,profile,coefficients,tolerance,entities,check)
        from .r4_projective_cone_section import projective_section

        return projective_section(cone,frame,profile,coefficients,tolerance,entities,check)
    apex = tuple(o+apex_height*a for o,a in zip(origin,axis,strict=True))

    tolerance = exact(tolerance)
    if tolerance < 0:
        raise AngularPatchRefusal("negative_candidate_tolerance", entities)
    start, sweep = map(exact, (cone.start_angle, cone.sweep_angle))
    require_single_turn(sweep, entities)
    slack = abs(sweep)*tolerance/max(abs(sweep)*max(first,last), tolerance)
    low, high = sorted((0, height))
    a, b = slope*qc, slope*qs
    c = -exact_dot(normal,axis)
    norm_squared = a*a+b*b
    discriminant = norm_squared-c*c
    segments = []

    def ray_box(engine, sign):
        radical = engine.sqrt(discriminant)
        return (engine.div(engine.sub(c*a, engine.mul(sign*b, radical)), norm_squared),
                engine.div(engine.add(c*b, engine.mul(sign*a, radical)), norm_squared))

    if norm_squared and discriminant >= 0 and height*height+(last-first)**2 > tolerance**2:
        signs = (-1, 1) if discriminant > 0 else (0,)
        for sign in signs:
            check()
            ray = lambda engine: ray_box(engine, sign)
            if not _enclosed_angular_contains(start, sweep, slack, ray, entities):
                continue
            engine = Canonical(L_MAX)
            x,y = ray(engine)
            points = []
            for z in (low,high):
                radius = first+slope*z
                world = tuple(engine.add(o+z*az,engine.mul(radius,engine.add(engine.mul(u,x),engine.mul(v,y))))
                              for o,az,u,v in zip(origin,axis,radial,transverse,strict=True))
                point,_error = world_witness(world,tolerance)
                points.append(point)
            segment = tuple(points)
            if points[0] == points[1] or segment in segments:
                raise AngularPatchRefusal("cone_generators_share_an_output_station", entities)
            segments.append(segment)

    if not segments and low <= apex_height <= high:
        engine = Canonical(L_MAX)
        point,_error = world_witness(tuple(engine.box(value) for value in apex),tolerance)
        return SupportIntersection(points=(point,))
    return SupportIntersection(segments=tuple(segments))



def _axis_normal_section(cone, origin, radial, transverse, axis, first, slope,
                         station, height, tolerance, entities):
    from ._r4_curve_face import world_witness
    from .r4_plane_cylinder import _rounded_arc

    low, high = sorted((0, height))
    if not low <= station <= high:
        return SupportIntersection()
    tolerance = exact(tolerance)
    if tolerance < 0:
        raise AngularPatchRefusal("negative_candidate_tolerance", entities)
    engine = Canonical(L_MAX)
    center = tuple(o+station*a for o,a in zip(origin,axis,strict=True))
    radius = first+slope*station
    if not radius:
        point, _error = world_witness(tuple(engine.box(value) for value in center), tolerance)
        return SupportIntersection(points=(point,))

    start, sweep = map(exact, (cone.start_angle, cone.sweep_angle))
    require_single_turn(sweep, entities)
    u = tuple(radius*value for value in radial)
    v = tuple(radius*value for value in transverse)
    curve = _rounded_arc((center,u,v), engine.box(start), engine.box(start+sweep), tolerance)
    return SupportIntersection(curves=(curve,))



def certified_parallel_section(first, second, tolerance, check):
    """Bind certified parallel-axis sections to the R4 angular context."""
    if not angular_patch_enabled():
        raise GeometryError("certified cone sections require the R4 angular context")
    from .r4_coaxial_cone_section import coaxial_section

    section = coaxial_section(first,second,tolerance,check)
    if section is not None:
        return section
    from .r4_parallel_cone_chart import parallel_chart

    return parallel_chart(first,second,tolerance,check)
