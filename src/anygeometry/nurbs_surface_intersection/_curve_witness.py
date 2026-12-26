"""Approximate FIRST-order chart witnesses for advisory numerical integration.

These are not enclosure/certification APIs. Points come from the fresh issued
owner context; literal derivative coefficients and a separated implicit minor
provide a first-order value without constructing Hessians or world jets.
"""
from fractions import Fraction
import math

from ._bernstein import derivative_grid,grid_ranges,subbox
from ._intervals import Interval
from ._source import NurbsSurfaceIntersectionRefused as Refused


class FirstOrderWitnessNotQualified(Refused):
    """This advisory shortcut cannot provide a regular finite numeric witness."""


def _unchecked():
    """The caller's own check runs between the steps, where nothing catches what it raises."""


def _divide(a,b):
    if not b.excludes_zero():
        raise FirstOrderWitnessNotQualified('derivative witness denominator is not separated from zero')
    return a*Interval(1/b.hi,1/b.lo)


class FirstOrderChartWitness:
    """Preparation cache owned ONLY by one freshly issued evaluation context."""
    def __init__(self,result,component_index,tick,stations=None):
        from ._curve_bounds import NarrowedStations
        self.result,self.component_index,self.tick = result,component_index,tick
        self.stations = NarrowedStations(result) if stations is None else stations
        self.scalar = {}
        self.sizes = tuple(Fraction(b)-Fraction(a) for a,b in
                           result.first_source.values[-2:]+result.second_source.values[-2:])

    def _chart(self,velocity):
        """Native rates in the parameters of the two charts, and whether they are known closely enough there."""
        from ._curve_bounds import known
        rates = tuple(v.scale(1/size) for v,size in zip(velocity,self.sizes))
        return rates,known(rates[:2]) and known(rates[2:])

    def _scalar(self,arc_index,point):
        from ._evaluate import _grid
        arc = self.result.components[self.component_index].arcs[arc_index]
        if arc_index not in self.scalar:
            box = self.result.boxes[arc.box_index]
            grid = _grid(box)  # [slicing][dependent], including native v slicing
            derivatives = tuple(derivative_grid(grid,k) for k in range(2))
            start,end = (self.stations.scalar(k,arc.slicing_axis,self.tick) for k in (arc.first_root,arc.second_root))
            native = (box.u_range,box.v_range)
            slicing = native[arc.slicing_axis]
            self.scalar[arc_index] = (native,derivatives,(end-start).scale(1/(slicing[1]-slicing[0])))
        native,derivatives,speed = self.scalar[arc_index]
        if not speed.excludes_zero():
            raise FirstOrderWitnessNotQualified('derivative witness endpoint order is not separated')
        local = tuple(((lo-a)/(b-a),(hi-a)/(b-a)) for (lo,hi),(a,b) in zip(point.native_box,native))
        if arc.slicing_axis == 1:
            local = local[::-1]
        ds,dx = (grid_ranges(subbox(g,*local[0],*local[1]))[0] for g in derivatives)
        dependent = -_divide(ds,dx)*speed
        velocity = (speed,dependent) if arc.slicing_axis == 0 else (dependent,speed)
        return tuple(v.scale(b-a) for v,(a,b) in zip(velocity,native))*2

    def _contracted_scalar(self,arc_index,station):
        """For a point box too wide for the slope, close to a tangency: contracted, as for the certified rates."""
        from ._curve_bounds import _bound_segment
        try:
            first,second,_world = _bound_segment(
                self.result,self.component_index,arc_index,(station,station),(station,station),
                _unchecked,self.stations.prepared,stations=self.stations)
        except Refused as error:
            raise FirstOrderWitnessNotQualified(str(error)) from error
        return first+second

    def _generic(self,arc_index,point,station):
        from ._curve_bounds import _contracted,solve
        arc = self.result.components[self.component_index].arcs[arc_index]
        graph = self.result.atlas.witnesses[arc.witness]
        free = graph.free_coordinate
        pair,knots = self.stations.prepared.pair(self.result,arc.witness)
        start,end = (self.stations.generic(k,free,self.tick) for k in (arc.first_root,arc.second_root))
        speed = (end-start).scale(1/(knots[free][1]-knots[free][0]))
        if not speed.excludes_zero():
            raise FirstOrderWitnessNotQualified('derivative witness endpoint order is not separated')
        columns = tuple(k for k in range(4) if k != free)
        at,(a,b) = start.scale(1-station)+end.scale(station),knots[free]
        phi = Interval((at.lo-a)/(b-a),(at.hi-a)/(b-a))
        region = tuple((phi.lo,phi.hi) if k == free else ((lo-a)/(b-a),(hi-a)/(b-a))
                       for k,((lo,hi),(a,b)) in enumerate(zip(point.native_box,knots)))
        # The world box of the point is the common part of two surface hulls. It can be small while the
        # parameters are not known well enough for a direction, so they are contracted where they are not.
        for step in range(17):
            self.tick()
            try:
                _value,jacobian = pair.value_and_jacobian(pair.enclose(region))
                dependent = solve([[row[k] for k in columns] for row in jacobian],
                                  [-row[free]*speed for row in jacobian])
                velocity = tuple((speed if k == free else dependent[columns.index(k)]).scale(b-a)
                                 for k,(a,b) in enumerate(knots))
                if step == 16 or self._chart(velocity)[1]:
                    break
                before = region
                region,pair = _contracted(pair,knots,free,phi,region,graph.region,_unchecked,1)
            except Refused as error:
                # These pure first-order steps have no callbacks or resource charges;
                # only their failure to separate the root becomes an advisory fallback.
                raise FirstOrderWitnessNotQualified(str(error)) from error
            if region == before:
                break
        return velocity

    def evaluate(self,arc_index,point,station):
        """Chart rates, as fractions, at the fraction ``station`` of a segment where ``point`` has been certified."""
        self.tick()
        velocity = (self._generic(arc_index,point,station) if self.result.algorithm == 'generic-atlas'
                    else self._scalar(arc_index,point))
        rates,closely = self._chart(velocity)
        if not closely and self.result.algorithm != 'generic-atlas':
            rates,closely = self._contracted_scalar(arc_index,station),True
        if not closely:
            raise FirstOrderWitnessNotQualified('derivative witness is not known closely enough')
        for rate in rates:
            try:
                lo,hi,witness = float(rate.lo),float(rate.hi),float(rate.mid)
            except (OverflowError,ValueError) as error:
                raise FirstOrderWitnessNotQualified('derivative witness is not numerically representable') from error
            if not all(math.isfinite(x) for x in (lo,hi,witness)):
                raise FirstOrderWitnessNotQualified('derivative witness is not finite')
            if witness == 0. and rate.excludes_zero():
                raise FirstOrderWitnessNotQualified('nonzero derivative witness underflows its numeric representation')
        self.tick()
        return tuple(rate.mid for rate in rates)
