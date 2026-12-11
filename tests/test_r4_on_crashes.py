"""R4 owner decision 102: with both opt-in contexts on, an undecided or unbound input is a typed refusal, never a crash.

Measured with both contexts forced on (r4-onmeasure-runs/cmp_on8_groups.txt): two library crashes, reproduced here
with the experimental context managers.
1. ``plane_cylinder_support``: a ruling root exactly at pi/4 (the quadrant boundary of every level's sine/cosine
   reduction) let the internal ``_BudgetExhausted`` escape from the finest-level point evaluation.
2. ``_pair_paths`` on coincident cylinders: domains whose faces are not in the given model raised ``KeyError`` in the
   authored-rectangle binding check (and in the retained-cap binding check of the same route).
Switches off: unchanged (the off routes do not reach either site).
"""
import math

import numpy as np
import pytest

from anygeometry import Cylinder, GeometryError, GeometryModel
from anygeometry import batch_intersections as batch
from anygeometry.analytic_supports import plane_cylinder_support
from anygeometry.material_arrangement import MaterialDomain
from anygeometry.r4_angular_patch import experimental_angular_patch
from anygeometry.r4_retained_caps import retained_cylinder_adjacency
from anygeometry.r4_trim_membership import TrimMembershipRefusal, experimental_trim_membership
from anygeometry.surfaces import Plane
from test_r4_coincident_cylinders import OUTER, SEPARATED, Sectors


def _axial_plane_at_a_quarter_turn():
    cylinder = Cylinder(np.zeros(3), (0., 0., 1.), (1., 0., 0.), 2., 3., 0., .5*np.pi)
    radial = np.asarray((1., 1., 0.))/math.sqrt(2.)
    return Plane(tuple(-3.*radial), tuple(6.*radial), (0., 0., 3.)), cylinder


def test_a_ruling_root_on_a_quadrant_boundary_refuses_typed():
    plane, cylinder = _axial_plane_at_a_quarter_turn()
    with experimental_angular_patch(), pytest.raises(GeometryError, match="undecided at the finest level"):
        plane_cylinder_support(plane, cylinder)
    assert len(plane_cylinder_support(plane, cylinder).segments) == 1      # context off: unchanged


def _foreign_domains():
    fixture = Sectors()
    a = fixture.face(OUTER, (0, 4), radius=65)
    b = fixture.face(SEPARATED, (1, 3), radius=65)
    return tuple(MaterialDomain.from_model(fixture.model, face) for face in (a, b))


def test_coincident_cylinder_domains_without_model_faces_refuse_typed():
    domains = _foreign_domains()
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="coincident_rectangle"):
        batch._pair_paths(*domains, GeometryModel(), .01, lambda: None)


def test_the_retained_cap_binding_refuses_domains_without_model_faces():
    domains = _foreign_domains()
    with experimental_trim_membership(), pytest.raises(TrimMembershipRefusal, match="retained_cap"):
        retained_cylinder_adjacency(GeometryModel(), domains, .01)
