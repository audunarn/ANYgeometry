"""Exact angular clipping and bounded public witnesses for a radical ruling."""

from dataclasses import dataclass
from fractions import Fraction
from math import inf, nextafter

from .exact_predicates import Canonical, L_MAX, _BudgetExhausted, correctly_rounded_sqrt, exact, exact_dot, exact_squared_distance, exact_vector
from .r4_angular_patch import same_native_cylinder_chart
from .r4_trim_membership import OrthogonalCylinderTrim, TrimMembershipRefusal, _coordinates, _det, exact_ray


QUERY_ALGORITHM = "r4_certified_radical_parallel_crossing"


@dataclass(frozen=True, slots=True)
class RadicalGenerator:
    anchor: tuple
    axis: tuple
    coefficient: tuple
    radicand: Fraction

    def local_coefficients(self, trim, parameter=0):
        point = tuple(a+parameter*v for a,v in zip(self.anchor,self.axis,strict=True))
        return (_coordinates(point,trim.origin,trim.frame),
                tuple(exact_dot(self.coefficient,v) for v in trim.frame))


def _sign(value):
    return (value>0)-(value<0)


def _radical_sign(constant, slope, radicand):
    a,b = _sign(constant),_sign(slope)
    if not a or not b or a==b:
        return a or b
    return a*_sign(constant**2-slope**2*radicand)


def radical_material_intervals(line, trim, tolerance, check):
    """Use the proved angular cell to select the exact axial material intervals."""
    from .r4_cylinder_tangent_point import axial_material_sections
    from .r4_orthogonal_cuts import ordered_rays

    (x,y,height),(u,v,_) = line.local_coefficients(trim)
    radicand = line.radicand
    direction = exact_dot(line.axis,trim.frame[2])

    def angular_sign(ray):
        return _radical_sign(ray.x*y-ray.y*x,ray.x*v-ray.y*u,radicand)

    if type(trim) is OrthogonalCylinderTrim:
        vertices = {ray for loop in trim.projected_loops for edge in loop for ray,_ in edge}
        rulings = {a for loop in trim.projected_loops for (a,_),(b,_) in loop if a==b}
    else:
        vertices = rulings = {ray for source in (trim,*trim.holes) for ray in source.sides}

    for ray in ordered_rays(rulings):
        check()
        constant,slope = ray.x*y-ray.y*x,ray.x*v-ray.y*u
        forward = _radical_sign(ray.x*x+ray.y*y,ray.x*u+ray.y*v,radicand)
        if forward<0 and trim.radius>tolerance:
            continue  # The closest point on the half-ray is its center.
        margin = constant**2+slope**2*radicand-tolerance**2*(ray.x**2+ray.y**2)
        if _radical_sign(margin,2*constant*slope,radicand)<=0:
            raise TrimMembershipRefusal(trim.face_id,"radical_crossing_clearance",
                                        "algebraic generator reaches an authored angular tolerance band")

    first,last = trim.sides
    if angular_sign(first)<0 or angular_sign(last)>0:
        return ()
    rays = ordered_rays(vertices | {first,last})
    signs = tuple(angular_sign(ray) for ray in rays)
    if 0 in signs:
        representative = rays[signs.index(0)]
    else:
        boundary = signs.index(-1)
        a,b = rays[boundary-1],rays[boundary]
        if _det(a,b)<=0 or signs[:boundary]!=(1,)*boundary or any(value!=-1 for value in signs[boundary:]):
            raise TrimMembershipRefusal(trim.face_id,"radical_crossing_cell","authored rays lack a unique angular cell")
        representative = exact_ray(a.x+b.x,a.y+b.y)
    sections = axial_material_sections(trim,representative)
    return tuple(sorted(tuple(sorted((value-height)/direction for value in interval)) for interval in sections))


def _upper_distance(first, second):
    return sum(max(abs(a.lo-b.hi),abs(a.hi-b.lo))**2 for a,b in zip(first,second,strict=True))


def _outward_norm(squared):
    value = correctly_rounded_sqrt(squared)
    return value if exact(value)**2>=squared else nextafter(value,inf)


def _rounded_station(model, line, trims, parameter, tolerance, check):
    from .r4_cone_trim import _rounded_rows, require_native_extent
    from .r4_cylinder_projection import chart_coordinates

    for level in range(L_MAX+1):
        check()
        engine = Canonical(level)
        root = engine.sqrt(line.radicand)
        try:
            world = tuple(engine.add(a+parameter*v,engine.mul(c,root))
                          for a,v,c in zip(line.anchor,line.axis,line.coefficient,strict=True))
            witness = _rounded_rows(world)
            rounded = tuple(engine.box(exact(value)) for value in witness)
            world_error = _upper_distance(world,rounded)
            residual = world_error
            charts = {}
            for trim in trims:
                base,slope = line.local_coefficients(trim,parameter)
                local = tuple(engine.add(c,engine.mul(d,root)) for c,d in zip(base,slope,strict=True))
                require_native_extent(engine,trim,local,exact(tolerance))
                cylinder = trim.support
                uv = tuple(min(1.,max(0.,value)) for value in chart_coordinates(engine,cylinder,*local))
                charts[trim.face_id] = uv

                u,v = map(exact,uv)
                angle = exact(cylinder.start_angle)+u*exact(cylinder.sweep_angle)
                height = v*exact(cylinder.height)
                sine,cosine = engine.sincos(angle) if angle else (engine.box(0),engine.box(1))
                exact_chart = tuple(engine.add(o+height*a,engine.mul(trim.radius,
                                                engine.add(engine.mul(r,cosine),engine.mul(t,sine))))
                                    for o,a,r,t in zip(trim.origin,trim.frame[2],trim.frame[0],trim.frame[1],strict=True))
                residual = max(residual,_upper_distance(rounded,exact_chart),
                               exact_squared_distance(witness,model.face_point(trim.face_id,*uv)))
            if residual<=exact(tolerance)**2:
                return witness,charts,_outward_norm(residual),_outward_norm(4*world_error)
        except _BudgetExhausted:
            continue
    raise TrimMembershipRefusal(trims[0].face_id,"radical_crossing_output",
                                "coordinate or native chart enclosure exceeds the available tolerance")


def radical_report(model, line, trims, bounds, tolerance, check):
    """Report bounded endpoint and chart coordinates without a rounded curve carrier."""
    for trim in trims:
        face = model.faces[trim.face_id]
        chart = face.parameterization
        if (face.surface is not trim.support
                or (chart is not None and chart is not face.surface
                    and not same_native_cylinder_chart(face.surface,chart))):
            raise TrimMembershipRefusal(face.id,"radical_crossing_chart","face has no single bound native chart")
    rows = [_rounded_station(model,line,trims,station,tolerance,check) for station in bounds]
    points = tuple(row[0] for row in rows)
    if len(points)==2 and points[0]==points[1]:
        raise TrimMembershipRefusal(trims[0].face_id,"radical_crossing_output",
                                    "distinct generator endpoints collapse to one rounded witness")
    charts = {trim.face_id:tuple(row[1][trim.face_id] for row in rows) for trim in trims}
    return points,charts,max(row[2] for row in rows),max(row[3] for row in rows)
