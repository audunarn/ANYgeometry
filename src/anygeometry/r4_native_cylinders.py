"""Nonparallel finite support clipping from native angular sources."""
from __future__ import annotations

from dataclasses import dataclass, replace
from fractions import Fraction
from math import dist

from .analytic_roots import IsolatedRoot, _value
from .definition_binding import definition_checksum
from .errors import GeometryError
from .exact_predicates import Box, Canonical, L_MAX, _BudgetExhausted, exact, exact_dot, exact_vector
from .r4_angular_patch import _certified_axes, require_single_turn
from .r4_nonparallel_cylinders import (
    Branch, Station, _box_eval, _chart, _events, _sign, _sign_at_event, _support_gap, _world, plane_gate,
)
from .r4_support_events import R4SupportRefusal, finite_exact
from .retained_cylinder_branch import RetainedCylinderBranch


@dataclass(frozen=True, slots=True)
class Patch:
    origin: tuple
    frame: tuple
    radius: Fraction
    heights: tuple
    angles: tuple


@dataclass(frozen=True, slots=True)
class Seam:
    owner: int
    end: int
    angle: Fraction
    ruling_root: int | None


@dataclass(frozen=True, slots=True)
class Cut:
    root: IsolatedRoot
    polynomial: tuple
    seams: tuple[Seam, ...] = ()


@dataclass(frozen=True, slots=True)
class NativeCylinderCurve:
    """Native support output. Seam intervals retain their trigonometric source."""
    curve: RetainedCylinderBranch
    endpoint_seams: tuple

    def evaluate(self, parameters):
        return self.curve.evaluate(parameters)

    def derivative(self, parameters):
        return self.curve.derivative(parameters)

    def bounds(self, lower=0, upper=1):
        return self.curve.bounds(lower,upper)

    def subcurve(self, lower, upper):
        return replace(self,curve=self.curve.subcurve(lower,upper))


def _patch(support):
    entities = (definition_checksum(support),)
    frame = _certified_axes(support,entities)
    start,sweep = exact(support.start_angle),exact(support.sweep_angle)
    require_single_turn(sweep,entities)
    return Patch(exact_vector(support.origin),frame,exact(support.radius),
                 tuple(sorted((Fraction(0),exact(support.height)))),tuple(sorted((start,start+sweep))))


def _height_planes(patch):
    axis = patch.frame[2]
    lower,upper = patch.heights
    origin = exact_dot(axis,patch.origin)
    return ((axis,origin+lower),(tuple(-x for x in axis),-origin-upper))


def _quarters(patch):
    u,v,_ = patch.frame
    minus_u,minus_v = tuple(-x for x in u),tuple(-x for x in v)
    return ((u,v),(v,minus_u),(minus_u,minus_v),(minus_v,u))


def _trig(engine, angle):
    return (engine.box(0),engine.box(1)) if not angle else engine.sincos(angle)


def _radial(engine, patch, angle):
    sine,cosine = _trig(engine,angle)
    u,v,_ = patch.frame
    return tuple(engine.mul(patch.radius,engine.add(engine.mul(cosine,x),engine.mul(sine,y)))
                 for x,y in zip(u,v,strict=True))


def _locations(engine, first, quarters, relative):
    locations = []
    for index,(u,v) in enumerate(quarters):
        x,y = engine.dot(relative,u),engine.dot(relative,v)
        if x.lo < 0 or y.lo < 0:
            continue
        # On a cardinal ray the circle identity fixes the other coordinate
        # to +radius, even when its computed enclosure is not a singleton.
        if y.lo == y.hi == 0 and x.lo > 0:
            t = engine.box(0)
        elif x.lo == x.hi == 0 and y.lo > 0:
            t = engine.box(1)
        else:
            t = engine.div(y,engine.add(first.radius,x))
            if not 0 < t.lo <= t.hi < 1:
                continue
        locations.append((index,t))
    if not locations:
        raise _BudgetExhausted()
    return locations


def _line_hits(engine, first, second, angle):
    radial = _radial(engine,second,angle)
    base = tuple(engine.add(x,o-p) for x,o,p in zip(radial,second.origin,first.origin,strict=True))
    axis = second.frame[2]
    u,v,_ = first.frame
    dx,dy = exact_dot(axis,u),exact_dot(axis,v)
    a = dx*dx+dy*dy
    x,y = engine.dot(base,u),engine.dot(base,v)
    b = engine.add(engine.mul(dx,x),engine.mul(dy,y))
    c = engine.sub(engine.add(engine.square(x),engine.square(y)),first.radius**2)
    delta = engine.sub(engine.square(b),engine.mul(a,c))
    if delta.hi < 0:
        return ()
    if delta.lo < 0 or delta.lo == 0 < delta.hi:
        raise _BudgetExhausted()
    root = engine.sqrt(delta)
    hits = []
    for side in ((0,) if delta.hi == 0 else (-1,1)):
        depth = engine.div(engine.sub(engine.mul(side,root),b),a)
        point = tuple(engine.add(p,engine.mul(depth,n)) for p,n in zip(base,axis,strict=True))
        hits.append((side,point))
    return tuple(hits)


def _seams(engine, first, second, quarters, charts, orders, check):
    per_quarter = [[] for _ in quarters]
    for end,angle in enumerate(first.angles):
        check()
        source = Seam(0,end,angle,None)
        for quarter,t in _locations(engine,first,quarters,_radial(engine,first,angle)):
            per_quarter[quarter].append((None,Cut(IsolatedRoot(t.lo,t.hi),(),(source,))))
    for end,angle in enumerate(second.angles):
        check()
        for line_root,point in _line_hits(engine,first,second,angle):
            source = Seam(1,end,angle,line_root)
            for quarter,t in _locations(engine,first,quarters,point):
                chart = charts[quarter]
                root, polynomial = IsolatedRoot(t.lo,t.hi), ()
                exact_fold = False
                if angle == 0:
                    # Angle zero is a rational positive ruling. Its gate is
                    # already in the joint rational isolation polynomial.
                    # The true hit must be the unique root in this overlap.
                    rational, combined = orders[quarter]
                    matches = tuple(item for item in rational if item.lower <= t.hi and t.lo <= item.upper)
                    if len(matches) != 1:
                        raise _BudgetExhausted()
                    root, = matches
                    polynomial = combined
                    exact_fold = _sign_at_event(root,check)(chart.discriminant) == 0
                height = engine.dot(point,chart.axis)
                denominator = engine.add(1,engine.square(t))
                sign = engine.add(engine.mul(chart.a,engine.mul(height,denominator)),_box_eval(engine,chart.b,t))
                if exact_fold:
                    branch = None
                elif sign.lo > 0:
                    branch = 1
                elif sign.hi < 0:
                    branch = -1
                elif sign.lo == sign.hi == 0:
                    branch = None
                else:
                    raise _BudgetExhausted()
                per_quarter[quarter].append((branch,Cut(root,polynomial,(source,))))
    return tuple(tuple(values) for values in per_quarter)


def _ordered(rational, polynomial, events, side):
    ordered = [Cut(root,polynomial) for root in rational]
    ordered.extend(cut for branch,cut in events if branch is None or branch == side)
    merged = []
    for cut in sorted(ordered,key=lambda item:(item.root.lower,item.root.upper)):
        if not merged or merged[-1].root.upper < cut.root.lower:
            merged.append(cut)
            continue
        previous = merged[-1]
        same_polynomial = previous.polynomial and previous.polynomial == cut.polynomial
        if previous.root != cut.root or not (same_polynomial or cut.root.lower == cut.root.upper):
            raise _BudgetExhausted()
        merged[-1] = Cut(cut.root,previous.polynomial or cut.polynomial,(*previous.seams,*cut.seams))
    return tuple(merged)


def _angular(engine, patch, world, owner, sources):
    offset = tuple(engine.sub(value,base) for value,base in zip(world,patch.origin,strict=True))
    x,y = (engine.dot(offset,basis) for basis in patch.frame[:2])
    width = patch.angles[1]-patch.angles[0]
    pi = engine.pi()
    if pi.lo <= width <= pi.hi:
        raise _BudgetExhausted()
    signs = []
    for end,angle in enumerate(patch.angles):
        if any(seam.owner == owner and seam.end == end for seam in sources):
            signs.append(True)
            continue
        sine,cosine = _trig(engine,angle)
        margin = engine.sub(engine.mul(y,cosine),engine.mul(x,sine))
        if end:
            margin = engine.neg(margin)
        signs.append(True if margin.lo >= 0 else False if margin.hi < 0 else None)
    if width < pi.lo:
        return False if False in signs else True if None not in signs else None
    return True if True in signs else False if None not in signs else None


def _angular_admitted(engine, patches, chart, root, side, fold=False, sources=()):
    point = _world(engine,chart,Box(root.lower,root.upper),side,fold)
    verdicts = tuple(_angular(engine,patch,point,owner,sources) for owner,patch in enumerate(patches))
    if False in verdicts:
        return False
    if None in verdicts:
        raise _BudgetExhausted()
    return True


def _station_for_cut(chart, cut, side, check):
    # An irrational native seam is not a root of the rational cap/fold
    # polynomial. The event enclosure contains only that seam after ordering.
    if cut.polynomial:
        sign_at = _sign_at_event(cut.root,check)
        fold = sign_at(chart.discriminant) == 0
        return Station(chart,cut.root,side,fold,cut.polynomial),sign_at
    probe = (cut.root.lower+cut.root.upper)/2
    return Station(chart,cut.root,side,False,()),lambda p: _sign(_value(p,probe))


def _trace(patches, tolerance, check, level):
    first,second = patches
    quarters = _quarters(first)
    planes = (*_height_planes(first),*_height_planes(second))
    charts = tuple(_chart(first,second,i,u,v,planes) for i,(u,v) in enumerate(quarters))
    engine = Canonical(level)
    orders = []
    for chart in charts:
        extra = ()
        if 0 in second.angles:
            normal = second.frame[1]
            gate = plane_gate(chart,normal,exact_dot(normal,second.origin))
            extra = (gate.linear,) if not gate.slope else (gate.squared,)
        orders.append(_events(chart,check,extra))
    seams = _seams(engine,first,second,quarters,charts,orders,check)
    admitted, covered, curves = {},set(),[]
    witnesses, positions = {},{}

    def witness(station):
        key = station.identity
        if key not in witnesses:
            outcome = station.point(tolerance)
            if positions.setdefault(outcome[0],key) != key:
                raise R4SupportRefusal("distinct native cylinder events round to the same witness")
            witnesses[key] = outcome
        return witnesses[key]

    for chart,events,(rational,polynomial) in zip(charts,seams,orders,strict=True):
        for side in (-1,1):
            cuts = _ordered(rational,polynomial,events,side)
            stations = []
            for cut in cuts:
                check()
                station,sign_at = _station_for_cut(chart,cut,side,check)
                stations.append(station)
                if chart.admitted(side,sign_at) and _angular_admitted(
                    engine,patches,chart,station.root,side,station.fold,cut.seams
                ):
                    admitted.setdefault(station.identity,station)
            active = None
            for i,(left,right) in enumerate(zip(stations,stations[1:])):
                check()
                middle = (left.root.upper+right.root.lower)/2
                if not left.root.upper < middle < right.root.lower:
                    raise _BudgetExhausted()
                keep = chart.admitted(side,lambda poly:_sign(_value(poly,middle))) and _angular_admitted(
                    engine,patches,chart,IsolatedRoot(middle,middle),side
                )
                if keep:
                    if left.identity not in admitted or right.identity not in admitted:
                        raise _BudgetExhausted()
                    covered.update((left.identity,right.identity))
                    if active is None:
                        active = i
                if active is not None and (not keep or right.fold or cuts[i+1].seams or i+2 == len(stations)):
                    last = i+1 if keep else i
                    branch = Branch(stations[active],stations[last],float(tolerance))
                    a,ea = witness(branch.start)
                    b,eb = witness(branch.end)
                    if dist(a,b) <= float(tolerance)+ea+eb:
                        raise R4SupportRefusal("native cylinder interval reaches its endpoint output tolerance")
                    curve = RetainedCylinderBranch.from_source(branch)
                    _require_finite_bounds(curve)
                    curves.append(NativeCylinderCurve(curve,(cuts[active].seams,cuts[last].seams)))
                    active = None
    points = tuple(witness(station)[0] for key,station in admitted.items() if key not in covered)
    return tuple(curves),points


def _require_finite_bounds(curve):
    """Decision 102 (Codex r4): finite endpoint witnesses do not bound the published branch; its bounds() can still
    overflow near the binary range. Refuse typed then. An undecided bounds() is left to its consumers (unchanged)."""
    from math import isfinite

    try:
        lower, upper = curve.bounds()
    except (GeometryError, _BudgetExhausted):
        return
    if not all(isfinite(float(x)) for x in (*lower, *upper)):
        raise R4SupportRefusal("native cylinder branch bounds are not finite")


def _finite_boxes_clear(first, second, tolerance):
    def bounds(patch):
        u,v,axis = patch.frame
        low,high = patch.heights
        result = []
        for point,a,x,y in zip(patch.origin,axis,u,v,strict=True):
            radius = patch.radius*(abs(x)+abs(y))
            start,end = sorted((a*low,a*high))
            result.append((point+start-radius,point+end+radius))
        return result
    separation = sum(max(0,c-b,a-d)**2 for (a,b),(c,d) in zip(bounds(first),bounds(second),strict=True))
    return separation > tolerance**2


def native_nonparallel_geometry(first, second, tolerance, check):
    from .analytic_supports import SupportIntersection

    check()
    ordered = sorted((first,second),key=lambda patch:(-patch.radius,definition_checksum(patch)))
    patches = tuple(map(_patch,ordered))
    tolerance = finite_exact(exact(tolerance), "native cylinder tolerance")
    if tolerance < 0:
        raise R4SupportRefusal("negative native cylinder tolerance")
    if _support_gap(*patches,tolerance) or _finite_boxes_clear(*patches,tolerance):
        return SupportIntersection()
    if not tolerance:
        raise R4SupportRefusal("nonparallel native output requires a positive witness tolerance")
    for level in range(min(4,L_MAX),L_MAX+1):
        check()
        try:
            curves,points = _trace(patches,tolerance,check,level)
            if not curves and not points:
                raise R4SupportRefusal("empty native trace lacks an independent tolerance-clearance proof")
            return SupportIntersection(curves=curves,points=points)
        except _BudgetExhausted:
            continue
    raise R4SupportRefusal("nonparallel native fold, seam or cap event order remains unresolved")
