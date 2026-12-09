"""Finite source events for two exactly framed, nonparallel cylinders."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import zip_longest

import numpy as np
from math import dist, isqrt

from .analytic_roots import IsolatedRoot, _exact_quotient, _integer_gcd, _integer_row, _square_free, _value, isolate_real_roots
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_cross, exact_dot
from .errors import GeometryError
from .predicates import IntersectionComponent, IntersectionDimension, IntersectionKind, IntersectionQuality
from .r4_support_events import R4SupportRefusal


_ROOT_WIDTH = Fraction(1, 2**128)
_DEN = (1, 0, 1)


def _add(a, b):
    return tuple(x+y for x,y in zip_longest(a,b,fillvalue=0))


def _scale(poly, scale):
    return tuple(scale*x for x in poly)


def _mul(a, b):
    coefficients = [0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            coefficients[i+j] += x*y
    return tuple(coefficients)


def _linear(a, b, x, y):
    return tuple(x*p+y*q for p,q in zip(a,b,strict=True))


def _subtract(a, b):
    return _linear(a,b,1,-1)


def _sign(x):
    return (x > 0)-(x < 0)


def _square_sum(a, b):
    return _add(_mul(a,a), _mul(b,b))


def _plane_gates(trim):
    u, v, axis = trim.frame
    first, last = trim.sides
    low, high = trim.heights
    return tuple((normal, exact_dot(normal, trim.origin)+height) for normal,height in (
        (axis, low), (tuple(-x for x in axis), -high),
        (_linear(u,v,-first.y,first.x), 0), (_linear(u,v,last.y,-last.x), 0),
    ))


@dataclass(frozen=True, slots=True)
class Gate:
    """Numerator k(t)+branch*slope*sqrt(discriminant), denominator positive."""
    linear: tuple
    slope: Fraction
    squared: tuple

    def sign(self, sign_at, branch, d):
        k = sign_at(self.linear)
        m = _sign(branch*self.slope)
        if d == 0 or not m:
            return k
        if not k or k == m:
            return m
        comparison = sign_at(self.squared)
        return comparison if k > 0 else -comparison


@dataclass(frozen=True, slots=True)
class Chart:
    quarter: int
    base: tuple
    axis: tuple
    a: Fraction
    b: tuple
    discriminant: tuple
    gates: tuple[Gate, ...]

    def admitted(self, branch, sign_at):
        d = sign_at(self.discriminant)
        return d >= 0 and all(gate.sign(sign_at,branch,d) >= 0 for gate in self.gates)


def plane_gate(chart, normal, offset):
    slope = exact_dot(normal,chart.axis)
    m = _add(tuple(exact_dot(column,normal) for column in zip(*chart.base,strict=True)),
             _scale(_DEN,-offset))
    k = _add(_scale(m,chart.a),_scale(chart.b,-slope))
    squared = _add(_mul(k,k),_scale(chart.discriminant,-slope*slope))
    return Gate(k,slope,squared)


def _chart(first, second, quarter, u, v, planes=None):
    base = tuple((p+first.radius*x, 2*first.radius*y, p-first.radius*x)
                 for p,x,y in zip(first.origin,u,v,strict=True))
    relative = tuple(_add(row,_scale(_DEN,-p)) for row,p in zip(base,second.origin,strict=True))
    x, y = (tuple(exact_dot(column, radial) for column in zip(*relative,strict=True))
            for radial in second.frame[:2])
    axis = first.frame[2]
    dx, dy = (exact_dot(axis, radial) for radial in second.frame[:2])
    a = dx*dx+dy*dy
    if not a:
        raise R4SupportRefusal("nonparallel event chart has a vanishing transverse axis")
    b = _linear(x,y,dx,dy)
    c = _add(_square_sum(x,y), _scale(_mul(_DEN,_DEN),-second.radius**2))
    discriminant = _add(_mul(b,b), _scale(c,-a))
    if not any(discriminant):
        raise R4SupportRefusal("entire nonparallel chart is a repeated fold")
    if planes is None:
        planes = (*_plane_gates(first), *_plane_gates(second))
    chart = Chart(quarter,base,axis,a,b,discriminant,())
    return Chart(quarter,base,axis,a,b,discriminant,
                 tuple(plane_gate(chart,normal,offset) for normal,offset in planes))


def _isolations(poly, interval, check):
    return isolate_real_roots(poly, interval=interval, tolerance=_ROOT_WIDTH,
                              cancellation_check=lambda: (check() or False))


def _events(chart, check, extra=()):
    polys = (chart.discriminant, *(p for gate in chart.gates for p in (gate.linear,gate.squared)), *extra)
    return unit_polynomial_events(polys,check)


def unit_polynomial_events(polys, check):
    # Collect the union exactly. Removing each gcd avoids repeating common
    # events without ever joining roots by the distance between witnesses.
    factors = {factor for p in polys if len(factor := _integer_row(p)) > 1}
    combined = (1,)
    for factor in sorted(factors):
        check()
        factor = _square_free(factor)
        increment = _exact_quotient(factor,_integer_gcd(factor,combined))
        combined = _mul(combined,increment)
    roots = _isolations(combined,(0,1),check) if len(combined) > 1 else ()
    retained = []
    for root in roots:
        # Recover small rational stations (e.g. 1/3) only by a substitution
        # in the defining polynomial inside this unique-root interval.
        candidate = ((root.lower+root.upper)/2).limit_denominator(2**32)
        if root.lower <= candidate <= root.upper and _value(combined,candidate) == 0:
            root = IsolatedRoot(candidate,candidate)
        if root.lower != root.upper or root.lower not in (0,1):
            retained.append(root)
    return (IsolatedRoot(Fraction(0),Fraction(0)), *retained, IsolatedRoot(Fraction(1),Fraction(1))), combined


def _sign_at_event(root, check):
    known = {}
    def sign_at(poly):
        if poly not in known:
            if not any(poly):
                answer = 0
            elif root.lower == root.upper:
                answer = _sign(_value(poly,root.lower))
            elif _isolations(poly,(root.lower,root.upper),check):
                answer = 0
            else:
                answer = _sign(_value(poly,root.lower))
            known[poly] = answer
        return known[poly]
    return sign_at


def _box_eval(engine, poly, t):
    value = engine.box(0)
    for coefficient in reversed(poly):
        value = engine.add(engine.mul(value,t),coefficient)
    return value


def _world(engine, chart, t, branch, fold=False):
    denominator = _box_eval(engine,_DEN,t)
    b = _box_eval(engine,chart.b,t)
    if fold:
        radical = engine.box(0)
    else:
        delta = _box_eval(engine,chart.discriminant,t)
        if delta.hi < 0:
            raise R4SupportRefusal("nonparallel station lies outside the real branch")
        radical = engine.sqrt(Box(max(0,delta.lo),delta.hi))
    axial = engine.div(engine.sub(engine.mul(branch,radical),b),engine.mul(chart.a,denominator))
    return tuple(engine.add(engine.div(_box_eval(engine,row,t),denominator),
                            engine.mul(value,axial))
                 for row,value in zip(chart.base,chart.axis,strict=True))


@dataclass(frozen=True, slots=True)
class Station:
    chart: Chart
    root: IsolatedRoot
    branch: int
    fold: bool
    polynomial: tuple

    @property
    def identity(self):
        side = 0 if self.fold else self.branch
        if self.root.lower == self.root.upper and self.root.lower in (0,1):
            return ("quarter", (self.chart.quarter+int(self.root.lower))%4, side)
        return ("event", self.chart.quarter, self.root.lower, self.root.upper, side)

    def point(self, tolerance):
        return _witness(self.chart, Box(self.root.lower,self.root.upper), self.branch, tolerance, self.fold)

    def rational_point(self):
        if self.root.lower != self.root.upper:
            return None
        t = self.root.lower
        d = _value(self.chart.discriminant,t)
        if d < 0:
            return None
        n,m = isqrt(d.numerator),isqrt(d.denominator)
        if n*n != d.numerator or m*m != d.denominator:
            return None
        denominator = _value(_DEN,t)
        axial = (self.branch*Fraction(n,m)-_value(self.chart.b,t))/(self.chart.a*denominator)
        return tuple(_value(row,t)/denominator+axis*axial
                     for row,axis in zip(self.chart.base,self.chart.axis,strict=True))

    def boundary_owners(self, check):
        return tuple(dict.fromkeys(owner for owner,_ in self.boundary_gates(check)))

    def boundary_gates(self, check):
        sign_at = _sign_at_event(self.root,check)
        d = sign_at(self.chart.discriminant)
        return tuple(divmod(index,4) for index,gate in enumerate(self.chart.gates)
                     if gate.sign(sign_at,self.branch,d)==0)


def _witness(chart, parameter, branch, tolerance, fold=False):
    from ._r4_curve_face import world_witness

    # Root enclosures are already narrower than an ordinary output spacing.
    # Escalate arithmetic precision if interval arithmetic cannot round them.
    for level in range(L_MAX+1):
        try:
            boxes = _world(Canonical(level),chart,parameter,branch,fold)
            return world_witness(boxes,tolerance)
        except _BudgetExhausted:
            continue
    raise R4SupportRefusal("nonparallel event witness is unresolved")


@dataclass(frozen=True, slots=True)
class Branch:
    """Source interval from the certified query, with no fitted geometry."""
    start: Station
    end: Station
    tolerance: float

    def coefficient_interval(self, parameter):
        t = exact(parameter)
        if not 0 <= t <= 1:
            raise R4SupportRefusal("nonparallel branch parameter is outside [0, 1]")
        first, last = self.start.root, self.end.root
        return Box((1-t)*first.lower+t*last.lower, (1-t)*first.upper+t*last.upper)

    def evaluate(self, parameters):
        values = np.asarray(parameters)
        points = []
        for value in values.flat:
            if value == 0:
                point, _ = self.start.point(self.tolerance)
            elif value == 1:
                point, _ = self.end.point(self.tolerance)
            else:
                point, _ = _witness(self.start.chart,self.coefficient_interval(value),
                                    self.start.branch,self.tolerance)
            points.append(point)
        return np.asarray(points).reshape(values.shape+(3,))


def trace_intersection(first, second, tolerance, check):
    """Classify all exact authored cells and retain endpoints for both branches."""
    if first.holes or second.holes or first.boundary_error or second.boundary_error:
        raise R4SupportRefusal("nonparallel events require exact authored cylinder rectangles")
    if not any(exact_cross(first.frame[2],second.frame[2])):
        raise R4SupportRefusal("nonparallel event solver requires distinct axis directions")
    u,v,_ = first.frame
    minus_u,minus_v = tuple(-x for x in u),tuple(-x for x in v)
    branches, stations, covered = [], {}, set()
    for quarter,(basis,tangent) in enumerate(((u,v),(v,minus_u),(minus_u,minus_v),(minus_v,u))):
        check()
        chart = _chart(first,second,quarter,basis,tangent)
        events, polynomial = _events(chart,check)
        at = tuple(_sign_at_event(root,check) for root in events)
        for branch in (-1,1):
            declared = []
            for root,sign_at in zip(events,at,strict=True):
                check()
                defining = ((-root.lower.numerator,root.lower.denominator)
                            if root.lower == root.upper else polynomial)
                station = Station(chart,root,branch,sign_at(chart.discriminant)==0,defining)
                declared.append(station)
                if chart.admitted(branch,sign_at):
                    stations.setdefault(station.identity,station)
            active = None
            for i,(start,end) in enumerate(zip(events,events[1:])):
                check()
                if start.upper >= end.lower:
                    raise R4SupportRefusal("distinct nonparallel events do not have separated intervals")
                sample = (start.upper+end.lower)/2
                if chart.admitted(branch,lambda p: _sign(_value(p,sample))):
                    if not chart.admitted(branch,at[i]) or not chart.admitted(branch,at[i+1]):
                        raise R4SupportRefusal("closed nonparallel interval lost a boundary event")
                    if active is None:
                        active = declared[i]
                    covered.update((declared[i].identity,declared[i+1].identity))
                    if declared[i+1].fold or declared[i+1].boundary_owners(check):
                        branches.append(Branch(active,declared[i+1],tolerance))
                        active = None
                elif active is not None:
                    branches.append(Branch(active,declared[i],tolerance))
                    active = None
            if active is not None:
                branches.append(Branch(active,declared[-1],tolerance))
    return tuple(branches), tuple(station for key,station in stations.items() if key not in covered)


@dataclass(frozen=True, slots=True)
class BranchChain:
    spans: tuple[tuple[Branch,bool], ...]

    def evaluate(self, parameters):
        values = np.asarray(parameters)
        rows = []
        count = len(self.spans)
        for value in values.flat:
            parameter = exact(value)
            if not 0 <= parameter <= 1:
                raise R4SupportRefusal("nonparallel chain parameter is outside [0, 1]")
            scaled = count*parameter
            index = min(count-1,scaled//1)
            branch, forward = self.spans[index]
            coordinate = scaled-index
            rows.append(branch.evaluate(coordinate if forward else 1-coordinate))
        return np.asarray(rows).reshape(values.shape+(3,))


@dataclass(frozen=True, slots=True)
class BranchComponent(IntersectionComponent):
    """A connected source graph. Only a degree-two graph has a single path."""
    branches: tuple[Branch, ...] = ()
    chain: BranchChain | None = None


def _components(branches, check):
    occurrences = {}
    for i,branch in enumerate(branches):
        for station in (branch.start,branch.end):
            occurrences.setdefault(station.identity,[]).append((i,station))
    unseen = set(occurrences)
    while unseen:
        check()
        seen, edges, pending = set(), set(), [min(unseen)]
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            for index,_ in occurrences[key]:
                edges.add(index)
                branch = branches[index]
                pending.extend((branch.start.identity,branch.end.identity))
        unseen.difference_update(seen)
        group = tuple(branches[i] for i in sorted(edges))
        if any(len(occurrences[key]) > 2 for key in seen):
            yield group, None, tuple(occurrences[key][0][1] for key in sorted(seen))
            continue
        start = min((key for key in seen if len(occurrences[key]) == 1), default=min(seen))
        current = start
        chain, stations = [], [occurrences[start][0][1]]
        remaining = set(edges)
        while remaining:
            index = next(index for index,_ in occurrences[current] if index in remaining)
            remaining.remove(index)
            branch = branches[index]
            forward = branch.start.identity == current
            chain.append((branch,forward))
            following = branch.end if forward else branch.start
            stations.append(following)
            current = following.identity
        yield group, BranchChain(tuple(chain)), tuple(stations)


def _native_coverage(trim, tolerance):
    from .r4_cone_trim import require_native_extent

    support = trim.support
    middle = exact(support.start_angle)+exact(support.sweep_angle)/2
    for level in range(L_MAX+1):
        engine = Canonical(level)
        try:
            sine, cosine = engine.sincos(middle)
            for ray in trim.sides:
                forward = engine.add(engine.mul(ray.x,cosine),engine.mul(ray.y,sine))
                if forward.lo <= 0:
                    raise _BudgetExhausted()
                for height in trim.heights:
                    x,y,z = (engine.box(value) for value in (ray.x,ray.y,height))
                    require_native_extent(engine,trim,(x,y,z),exact(tolerance))
            return
        except _BudgetExhausted:
            continue
    raise R4SupportRefusal("nonparallel source rectangle lacks a common finite native lift")


def _support_gap(first, second, tolerance):
    normal = exact_cross(first.frame[2],second.frame[2])
    distance = exact_dot(normal,_subtract(first.origin,second.origin))
    threshold = first.radius+second.radius+exact(tolerance)
    return distance**2 > threshold**2*exact_dot(normal,normal)


def query_nonparallel(model, first, second, policy):
    """Qualified read path for source-bound nonparallel intersections."""
    from .batch_intersections import _face_arrangement_tolerance
    from .curved_intersections import _certificate, _result, qualified_face_face
    from .interior_edges import _coalesced_trim
    from .material_arrangement import MaterialDomain
    from .r4_trim_membership import AlgebraicChildTrim, CylinderTrim

    def boundary_edges(face_id):
        face = model.faces[face_id]
        return {use.edge for loop in (face.loop, *face.holes) for use in loop}

    if boundary_edges(first.id) & boundary_edges(second.id):
        return qualified_face_face(model,first,second,policy)

    algorithm = "r4_nonparallel_cylinder_source_events"
    tolerance = model.tolerance.length
    examined = 0

    def check():
        nonlocal examined
        examined += 1
        if examined > policy.max_boxes_per_pair:
            raise R4SupportRefusal("nonparallel cylinder query exceeds its predicate budget")

    try:
        domains = tuple(MaterialDomain.from_model(model, handle.id)
                        for handle in sorted((first,second),key=lambda h: h.id))
        a,b = (domain._r4_trim_certificate() or _coalesced_trim(model,model.faces[domain.face_id])
               for domain in domains)
        if type(a) not in (CylinderTrim,AlgebraicChildTrim) or type(b) not in (CylinderTrim,AlgebraicChildTrim):
            raise R4SupportRefusal("nonparallel query lacks both authored cylinder rectangles")
        tolerance = min(_face_arrangement_tolerance(model,domain) for domain in domains)
        _native_coverage(a,tolerance)
        _native_coverage(b,tolerance)
        if _support_gap(a,b,tolerance):
            return _result(first,second,IntersectionKind.DISJOINT,tolerance=tolerance,
                           algorithm=algorithm,boxes=examined)
        branches, isolated = trace_intersection(a,b,tolerance,check)
        if not branches and not isolated:
            raise R4SupportRefusal("empty exact trace has no separate tolerance-clearance proof")
        if len(branches) > policy.max_trace_segments:
            raise R4SupportRefusal("nonparallel cylinder query exceeds its trace budget")
        components = []
        positions = {}
        identities = {}

        def witness(station):
            key = station.identity
            if key not in identities:
                record = station.point(tolerance)
                if positions.setdefault(record[0],key) != key:
                    raise R4SupportRefusal("distinct nonparallel events round to one world coordinate")
                identities[key] = record
            return identities[key]

        for group,chain,stations in _components(branches,check):
            records = tuple(witness(station) for station in stations)
            endpoints = tuple((witness(branch.start),witness(branch.end)) for branch in group)
            if any(dist(p,q) <= tolerance+ep+eq for ((p,ep),(q,eq)) in endpoints):
                raise R4SupportRefusal("distinct finite branch endpoints reach the output tolerance")
            error = max(item[1] for item in records)
            components.append(BranchComponent(witnesses=tuple(point for point,_ in records),
                quality=IntersectionQuality.VERIFIED_APPROXIMATE, chain=chain, branches=group,
                first_subparent=first, second_subparent=second, max_residual=error,
                certificate=_certificate(algorithm,tolerance,residual=error,enclosure=error,
                                         trace_segments=len(group))))
        for station in isolated:
            check()
            point,error = witness(station)
            components.append(BranchComponent(witnesses=(point,), quality=IntersectionQuality.VERIFIED_APPROXIMATE,
                first_subparent=first, second_subparent=second, max_residual=error,
                certificate=_certificate(algorithm,tolerance,residual=error,enclosure=error)))
        if len(components) > policy.max_components:
            raise R4SupportRefusal("nonparallel cylinder query exceeds its component budget")
    except (GeometryError,ValueError,OverflowError) as error:
        return _result(first,second,IntersectionKind.UNCLASSIFIED,tolerance=tolerance,
                       algorithm=algorithm,diagnostics=(str(error),),boxes=examined)
    kind = IntersectionKind.CROSS if branches else IntersectionKind.TOUCH_POINT
    dimension = IntersectionDimension.CURVE if branches else IntersectionDimension.POINT
    return _result(first,second,kind,components,tolerance=tolerance,
                   algorithm=algorithm,dimension=dimension,boxes=examined)
