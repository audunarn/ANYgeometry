"""Default public chart queries for source-admitted angular rectangles."""
import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry import surfaces
from anygeometry.r4_trim_membership import trim_membership_enabled
from test_r4_cone_trim import frustum
from test_r4_trim_membership import _sector


@pytest.mark.parametrize("source", [_sector, frustum])
def test_default_native_uv_uses_the_certified_chart(source, monkeypatch):
    model, face = source()
    assert not trim_membership_enabled()
    parameters = ((.25, .5), (0., .5), (-.02, .5), (.25, 1.2))
    polygons = model.face_trim_loops_uv(face)
    expected = (True, True, False, False)
    assert tuple(model._face_contains_uv_polygons(np.array(uv), polygons)
                 for uv in parameters) == expected

    def forbidden(*args, **kwargs):
        pytest.fail("the admitted native chart used the sampled angular classifier")

    monkeypatch.setattr(GeometryModel, "face_trim_loops_uv", forbidden)
    monkeypatch.setattr(surfaces, "_angle_on_sweep", forbidden)
    assert tuple(model.face_contains_uv(face, uv) for uv in parameters) == expected
    assert not model.face_contains_uv(face, (float("nan"), .5))
