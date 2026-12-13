"""R4 final fix G2: contexts-off routing in curved_intersections matches main (decision 111).

A4: the default (both R4 contexts off) parallel-cylinder axial-ends query refused a
truly disjoint pair because the R4 generator producer does not support its trims
(tangent_span_source). With the contexts off an unsupported producer falls back to
main's route; the pinned axial-gap and axial-bounds refusals
(tests/test_r4_parallel_crossing.py) are unchanged.
"""

import math

from anygeometry import Cylinder, GeometryModel, query_intersection, to_dict
from anygeometry.predicates import IntersectionKind
from anygeometry.r4_angular_patch import angular_patch_enabled
from anygeometry.r4_trim_membership import trim_membership_enabled


def _quarter(model, origin, radial, sweep):
    support = Cylinder(origin, (0, 0, 1), radial, 1, 1, 0, sweep)
    lower, upper = [[model.add_point(*support.evaluate(u, v)) for u in (0, .5, 1)] for v in (0, 1)]
    edges = [
        model.add_arc(*lower), model.add_line(lower[2], upper[2]),
        model.add_arc(*upper[::-1]), model.add_line(upper[0], lower[0]),
    ]
    return model.handle("face", model.add_face(edges, (0, 1, 2, 3), surface=support))


def test_a4_unsupported_axial_end_producer_falls_back_to_main_disjoint_route():
    assert not trim_membership_enabled() and not angular_patch_enabled()
    model = GeometryModel()
    first = _quarter(model, (0, 0, 0), (1, 0, 0), math.pi / 2)
    second = _quarter(model, (1, 0, 1), (-1, 0, 0), -math.pi / 2)
    before = to_dict(model)
    for operands in ((first, second), (second, first)):
        result = query_intersection(model, *operands)
        # Main (r4-fullreg/main): DISJOINT, certified_face_material_disjoint, surface_surface_subdivision.
        assert result.kind is IntersectionKind.DISJOINT, result.diagnostics
        assert result.diagnostics == ("certified_face_material_disjoint",)
        assert result.certificate.algorithm == "surface_surface_subdivision"
        assert not result.components
    assert to_dict(model) == before
