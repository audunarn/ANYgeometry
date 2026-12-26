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


_WIDE = Fraction(1,1 << 38)    # of a knot span: on a wider box the direction is not known if the surfaces are curved


def _unchecked():
    """The caller's own check runs between the steps, where nothing catches what it raises."""


class FirstOrderChartWitness:
    """Preparation cache owned ONLY by one freshly issued evaluation context."""
    def __init__(self,result,component_index,tick,stations=None):
        from ._curve_bounds import NarrowedStations
        self.result,self.component_index,self.tick = result,component_index,tick
        self.stations = NarrowedStations(result) if stations is None else stations
        self.scalar = {}
        self.sizes = tuple(Fraction(b)-Fraction(a) for a,b in
                           result.first_source.values[-2:]+result.second_source.values[-2:])

    def _chart(self,velocity,support):
        """The native rates in the parameters of one chart, and whether they are known closely enough there."""
        from ._curve_bounds import known
        at = slice(2*support,2*support+2)
        rates = tuple(v.scale(1/size) for v,size in zip(velocity[at],self.sizes[at]))
        return rates,known(rates)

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
        if not dx.excludes_zero():
            return None                     # the box of the point is too wide
        dependent = -(ds*Interval(1/dx.hi,1/dx.lo))*speed
        velocity = (speed,dependent) if arc.slicing_axis == 0 else (dependent,speed)
        return tuple(v.scale(b-a) for v,(a,b) in zip(velocity,native))*2

    def _contracted_scalar(self,arc_index,station,support):
        """For a point box too wide for the slope, close to a tangency: contracted, as for the certified rates."""
        from ._curve_bounds import _bound_segment
        try:
            return _bound_segment(
                self.result,self.component_index,arc_index,(station,station),(station,station),
                _unchecked,self.stations.prepared,stations=self.stations)[support]
        except Refused as error:
            raise FirstOrderWitnessNotQualified(str(error)) from error

    def _generic(self,arc_index,point,station,support):
        from ._curve_bounds import _contracted,solve
        from ._filtered import prepared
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
        def rates(enclosed):
            _value,jacobian = pair.value_and_jacobian(enclosed)
            if type(jacobian[0][0]) is not Interval:
                jacobian = [[x.fraction() for x in row] for row in jacobian]
            dependent = solve([[row[k] for k in columns] for row in jacobian],
                              [-row[free]*speed for row in jacobian])
            return tuple((speed if k == free else dependent[columns.index(k)]).scale(b-a)
                         for k,(a,b) in enumerate(knots))
        # The world box of the point is the common part of two surface hulls. It can be small while the
        # parameters are not known well enough for a direction, so they are contracted where they are not.
        velocity,rounded = None,True
        for step in range(17):
            self.tick()
            try:
                if step and rounded:        # float64 bounds are enough for most contracted boxes
                    try:
                        velocity = rates(prepared(pair).enclose(region))
                        if self._chart(velocity,support)[1]:
                            break
                    except (Refused,ArithmeticError):
                        pass                # they decide nothing; the exact ones may
                if step == 16 or all(hi-lo <= _WIDE for lo,hi in region):
                    velocity = rates(pair.enclose(region))
                    if self._chart(velocity,support)[1]:
                        break
                before = region
                region,pair = _contracted(pair,knots,free,phi,region,graph.region,_unchecked,1,rounded=rounded)
            except Refused as error:
                # These pure first-order steps have no callbacks or resource charges;
                # only their failure to separate the root becomes an advisory fallback.
                raise FirstOrderWitnessNotQualified(str(error)) from error
            if region == before:
                if not rounded:
                    break
                rounded = False             # float64 gets no further, exact numbers may
        return velocity

    def evaluate(self,arc_index,point,station,support):
        """Rates of one chart, as fractions, at the fraction ``station`` of a segment where ``point`` was certified."""
        from ._curve_bounds import known
        self.tick()
        generic = self.result.algorithm == 'generic-atlas'
        velocity = self._generic(arc_index,point,station,support) if generic else self._scalar(arc_index,point)
        rates,closely = self._chart(velocity,support) if velocity is not None else (None,False)
        if not closely and not generic:
            rates = self._contracted_scalar(arc_index,station,support)
            closely = known(rates)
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
