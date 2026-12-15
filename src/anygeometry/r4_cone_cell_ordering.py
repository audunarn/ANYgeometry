"""Source-ordered partitions of an authored cone sector by regular graphs."""

from dataclasses import dataclass, replace

from . import r3_source_stations as r3
from ._r4_curve_face import world_witness
from .arrangement_geometry import LinePath
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_dot, exact_vector
from .quadric_algebra import RuledSupport
from .quadric_curves import IDENTITY, QuadricIntersectionCurve
from .r4_oblique_cone_section import section_sincos
from .r4_quadric_station import _coefficients, _regular_root, _ruling_coefficients, station_from_definition
from .r4_trim_membership import ConeTrim, TrimMembershipRefusal, trim_membership_enabled


@dataclass(frozen=True, slots=True)
class _Trace:
    path: object
    rows: tuple
    quadric: tuple
    reach: object
    phases: tuple
    ports: tuple
    heights: tuple


def _phase(engine, x, y, reference):
    sine,cosine = section_sincos(engine,engine.box(reference))
    forward = engine.add(engine.mul(x,cosine),engine.mul(y,sine))
    across = engine.sub(engine.mul(y,cosine),engine.mul(x,sine))
    return engine.add(reference,engine.atan2(across,forward))


def _world(trim, local):
    return tuple(o+sum(a[j]*value for a,value in zip(trim.frame,local,strict=True))
                 for j,o in enumerate(trim.origin))


def _root(engine, curve, coefficients):
    root,_ = _regular_root(engine,curve,*coefficients[4])
    return root


def _trace(domain, trim, path, rulings, tolerance, check):
    curve = path.curve
    if (type(curve) is not QuadricIntersectionCurve or curve.parameterization != "linear"
            or curve.transform != IDENTITY or type(curve.first) is not RuledSupport
            or path.source_edge is not None or path.decomposition or path.member_ids
            or len(set(path.owners)) != 2 or domain.face_id not in path.owners):
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","unbound cone graph or generated ownership")
    first = curve.first
    slope = (exact(trim.support.radius_end)-exact(trim.support.radius_start))/exact(trim.support.height)
    if (exact_vector(first.origin) != trim.origin or exact_vector(first.axis) != trim.frame[2]
            or exact(first.radius) != exact(trim.support.radius_start) or exact(first.slope) != slope):
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","trace lacks the original cone carrier")
    radial,transverse = exact_vector(first.radial_direction),exact_vector(first.circumferential_direction)
    if (exact_dot(radial,radial) != 1 or exact_dot(transverse,transverse) != 1 or
            exact_dot(radial,transverse) or exact_dot(radial,trim.frame[2]) or exact_dot(transverse,trim.frame[2])):
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","trace frame lacks exact orthonormality")
    rows = first.exact_rows()
    quadric = curve.second.exact_relative(trim.origin)
    if any(quadric[0][i][j] != quadric[0][j][i] for i in range(3) for j in range(i)):
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","trace has a nonsymmetric stored quadric")
    start,sweep = map(exact,(curve.start_angle,curve.sweep_angle))
    reference = start+sweep/2
    ports,heights,phases = [],[],[]
    for side,ruling in enumerate(rulings):
        check()
        engine = Canonical(L_MAX)
        if abs(sweep) >= engine.pi().lo:
            raise TrimMembershipRefusal(domain.face_id,"cone_ordering","trace lacks a single minor chart lift")
        x,y,z = ruling.endpoints[0]
        radius = exact(trim.support.radius_start)+slope*z
        ray = tuple((x*u+y*v)/radius for u,v in zip(*trim.frame[:2],strict=True))
        cosine,sine = exact_dot(ray,radial),exact_dot(ray,transverse)
        phases.append(_phase(engine,cosine,sine,reference))
        coefficients = _ruling_coefficients(engine,rows[:2],quadric,engine.box(sine),engine.box(cosine))
        root = _root(engine,curve,coefficients)
        height = engine.sub(root,rows[2])
        if not trim.heights[0] < height.lo <= height.hi < trim.heights[1]:
            raise TrimMembershipRefusal(domain.face_id,"cone_ordering","ruling port is outside the open axial span")
        p,d = coefficients[:2]
        world = tuple(engine.add(o,engine.add(a,engine.mul(root,b)))
                      for o,a,b in zip(trim.origin,p,d,strict=True))
        parameter = side if sweep > 0 else 1-side
        stored,_ = station_from_definition(engine,curve,parameter)
        error = sum(max(abs(a.lo-b.hi),abs(a.hi-b.lo)) for a,b in zip(stored,world,strict=True))
        output = exact_vector(curve.evaluate(float(parameter)))
        output_error = sum(max(abs(value-box.lo),abs(value-box.hi))
                           for value,box in zip(output,world,strict=True))
        if max(error,output_error) > tolerance:
            raise TrimMembershipRefusal(domain.face_id,"cone_ordering","trace endpoint differs from its source ruling port")
        ports.append(r3.Station(enclosure=world))
        heights.append(height)
    if phases[0].hi >= phases[1].lo:
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","source ruling lifts are not strictly increasing")
    return _Trace(path,rows[:2],quadric,rows[2],tuple(phases),tuple(ports),tuple(heights))


def _cover(traces, low, high, begin, end, depth, check):
    check()
    engine = Canonical(L_MAX)
    heights = []
    try:
        for trace in traces:
            curve = trace.path.curve
            start,sweep = map(exact,(curve.start_angle,curve.sweep_angle))
            authored_lo,authored_hi = trace.phases
            first = min(authored_lo.lo,start,start+sweep)
            last = max(authored_hi.hi,start,start+sweep)
            # Certify ordering at common authored azimuths. A common offset
            # between traces is certified separately before this walk.
            theta = Box(first+(last-first)*begin,first+(last-first)*end)
            root = _root(engine,curve,_coefficients(engine,trace.rows,trace.quadric,theta))
            z = engine.sub(root,trace.reach)
            if z.hi <= low or z.lo >= high:
                return False
            heights.append(z)
        bounds = (engine.box(low),*heights,engine.box(high))
        if all(a.hi < b.lo for a,b in zip(bounds,bounds[1:])):
            return True
    except _BudgetExhausted:
        pass
    if depth >= 7:
        return False
    middle = (begin+end)/2
    return (_cover(traces,low,high,begin,middle,depth+1,check) and
            _cover(traces,low,high,middle,end,depth+1,check))


def arrange_cone_graphs(domain, traces, points, tolerance, area_tolerance, check):
    """Construct algebraically ordered cells for complete regular cone cuts."""
    if not trim_membership_enabled():
        raise GeometryError("cone cell certificates require the R4 material context")
    from fractions import Fraction
    from .material_arrangement import ArrangementCell, MaterialArrangement

    trim = domain._r4_trim_certificate()
    if type(trim) is not ConeTrim or points or not traces:
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","requires complete cuts of one authored cone sector")
    ordering = domain._r4_binding[2]
    if ordering is None or len(domain.boundaries) != 1 or len(ordering.native) != 4:
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","missing source ordering for cone boundaries")
    paths = list(domain.boundaries[0])
    low,high = trim.heights
    lower, = (i for i,edge in enumerate(ordering.native)
              if edge.endpoints[0][2] == edge.endpoints[1][2] == low)
    upper, = (i for i,edge in enumerate(ordering.native)
              if edge.endpoints[0][2] == edge.endpoints[1][2] == high)
    indices = tuple(next(i for i,edge in enumerate(ordering.native)
                         if i not in (lower,upper) and edge.keys()[0][0] == ray) for ray in trim.sides)
    rulings = tuple(ordering.native[i] for i in indices)
    try:
        length = exact(tolerance)
        graphs = sorted((_trace(domain,trim,path,rulings,length,check) for path in traces),
                        key=lambda item:item.heights[0].lo)
        first = graphs[0].path.curve
        if any((trace.path.curve.first.radial_direction,trace.phases) != (first.first.radial_direction,graphs[0].phases)
               or (trace.path.curve.start_angle,trace.path.curve.sweep_angle) != (first.start_angle,first.sweep_angle)
               for trace in graphs[1:]):
            raise TrimMembershipRefusal(domain.face_id,"cone_ordering","multiple cuts lack a common exact angular lift")
        if not _cover(graphs,low,high,Fraction(0),Fraction(1),0,check):
            raise TrimMembershipRefusal(domain.face_id,"cone_ordering","complete cone cuts do not have strict axial order")
        engine = Canonical(L_MAX)
        a,b = trim.sides
        span = engine.atan2(a.x*b.y-a.y*b.x,a.x*b.x+a.y*b.y)
        native = engine.mul(span,(high-low)/abs(ordering.height*ordering.sweep))
        area = float((native.lo+native.hi)/2)
        if max(abs(exact(area)-native.lo),abs(exact(area)-native.hi)) > exact(area_tolerance):
            raise TrimMembershipRefusal(domain.face_id,"cone_ordering","authored cone measure lacks a bounded output")

        tracks = []
        for side,index in enumerate(indices):
            edge = ordering.native[index]
            ends = tuple(r3.Station.stored(_world(trim,p)) for p in sorted(edge.endpoints,key=lambda p:p[2]))
            stations = (ends[0],*(trace.ports[side] for trace in graphs),ends[1])
            original = paths[index]
            ids = []
            for begin,end in zip(stations,stations[1:]):
                check()
                world = tuple(world_witness(station.bounds(L_MAX),length)[0] for station in (begin,end))
                if world[0] == world[1]:
                    raise TrimMembershipRefusal(domain.face_id,"cone_ordering","distinct ruling ports share output coordinates")
                part = LinePath(*world)
                path = replace(original,curve=part)
                if r3.enabled():
                    path = r3.bound_path(path,part,begin,end)
                if not ids:
                    paths[index] = path
                    ids.append(index)
                else:
                    ids.append(len(paths))
                    paths.append(path)
            tracks.append(tuple(ids))

        lower_forward = ordering.native[lower].direction[0]*ordering.sweep > 0
        upper_forward = ordering.native[upper].direction[0]*ordering.sweep > 0
        cuts = [(lower,lower_forward)]
        for trace in graphs:
            path = trace.path
            forward = path.curve.sweep_angle > 0
            if r3.enabled():
                ports = trace.ports if forward else trace.ports[::-1]
                path = r3.bound_path(path,path.curve,*ports)
            cuts.append((len(paths),forward))
            paths.append(path)
        cuts.append((upper,upper_forward))

        chart_positive = ordering.sweep*ordering.height > 0
        cells = []
        # The graph and positive cone density show a disjoint cover of the
        # closed source rectangle. Every cut appears on both adjacent cells
        # with opposite direction and every split boundary piece appears once.
        for i,((a,af),(b,bf)) in enumerate(zip(cuts,cuts[1:])):
            loop = ((a,af),(tracks[1][i],True),(b,not bf),(tracks[0][i],False))
            if not chart_positive:
                loop = tuple((edge,not forward) for edge,forward in reversed(loop))
            cells.append(ArrangementCell(loop))
    except _BudgetExhausted as error:
        raise TrimMembershipRefusal(domain.face_id,"cone_ordering","cone graph enclosure is unresolved") from error
    return MaterialArrangement(domain.face_id,tuple(paths),tuple(cells),area,tolerance,area_tolerance,
                               domain.support,1 if lower_forward==chart_positive else -1)
