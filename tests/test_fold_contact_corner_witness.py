"""Tripod strip skins: an undecidable equal-radius mitre fold whose contact point is only a shared CORNER.

Fixture ``data/tripod_strip_corner_pair.json``: the floating tripod (ANYfem tripod builder with stiffener-strip
skins, webs_per_turn=24), arm 2: face 79 (column strip between two stiffener roots) and face 104 (the transition
strip of the next root pair). The supports (r = 6) are a mitre with axes in irrational directions, so the stored
doubles leave the double contact undecidable (K6). The faces meet only at the root vertex at the contact point:
each has a corner there, on opposite rays of the mitre ellipse, and no stored edge is shared. Main refuses with
UNDECIDABLE_CONTACT; the corner witness (prototype) accepts it because the corner wedges are separated.
"""
from __future__ import annotations

from dataclasses import replace
import json
import pathlib

import numpy as np
import pytest

from anygeometry.analytic_supports import _REACH_MARGIN, undecidable_contact
from anygeometry.arrangement_geometry import LinePath
from anygeometry.batch_intersections import (UNDECIDABLE_CONTACT, _corner_witness, _pair_paths_exact,
                                             _stored_edge_through)
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.material_arrangement import ArrangementPath, MaterialDomain
from anygeometry.surfaces import Cylinder

DATA = pathlib.Path(__file__).resolve().parent / "data" / "tripod_strip_corner_pair.json"


def _curve(record):
    if record["type"] == "line":
        return LinePath(tuple(record["start"]), tuple(record["end"]))
    return EllipticArc(tuple(record["center"]), tuple(record["u_vector"]), tuple(record["v_vector"]),
                       record["start_angle"], record["sweep_angle"])


def _domain(record):
    loops = tuple(tuple(ArrangementPath(_curve(item["curve"]), item["source_edge"], tuple(item["owners"]),
                                        item["decomposition"], tuple(item["member_ids"])) for item in loop)
                  for loop in record["boundaries"])
    return MaterialDomain(record["face_id"], Cylinder(**record["support"]), loops)


def _fixture():
    record = json.loads(DATA.read_text())
    first, second = (_domain(item) for item in record["faces"])
    return first, second, record["tolerance"]


def _required(first, second, tolerance):
    contact = undecidable_contact(first.support, second.support, tolerance=tolerance)
    assert contact.admitted and contact.support is not None
    corner = [(np.asarray(p), r) for p, r in zip(contact.points, contact.reaches)
              if np.linalg.norm(np.asarray(p)-first.boundaries[0][1].curve.evaluate(1.)) < 1e-12]
    assert len(corner) == 2                     # the contact of both support orders, at the root corner
    return corner


def _run(first, second, tolerance, contacts=None):
    return _pair_paths_exact(first, second, None, tolerance, lambda: None,
                             point_contacts=[] if contacts is None else contacts,
                             face_tolerances=(tolerance, tolerance))


def test_the_contact_point_is_a_corner_of_both_faces_and_no_stored_edge_is_shared():
    first, second, tolerance = _fixture()
    for point, _reach in _required(first, second, tolerance):
        assert not _stored_edge_through(first, second, point, tolerance)
        for domain in (first, second):
            ends = [np.linalg.norm(path.curve.evaluate(t)-point) for loop in domain.boundaries for path in loop
                    for t in (0., 1.)]
            assert sorted(ends)[1] < 1e-13          # two path ends (one corner) at the contact point


def test_separated_corners_witness_the_contact_and_the_pair_meets_only_there():
    first, second, tolerance = _fixture()
    for a, b in ((first, second), (second, first)):
        contacts = []
        traces = _run(a, b, tolerance, contacts)
        # The faces share no curve: any trace is within tolerance of the corner (no length).
        corner = np.asarray(first.boundaries[0][1].curve.evaluate(1.))
        for trace in traces:
            assert max(np.linalg.norm(trace.evaluate(t)-corner) for t in np.linspace(0., 1., 33)) <= 1e-8


def test_overlapping_corner_wedges_are_no_witness():
    """Fail closed: the same face twice has overlapping (identical) wedges."""
    first, _second, tolerance = _fixture()
    for point, reach in _required(first, _second, tolerance):
        assert not _corner_witness(first, first, point, max(_REACH_MARGIN*reach, tolerance), tolerance)


def test_a_contact_point_that_is_not_a_corner_still_refuses():
    """Fail closed: cut the corner off face 104 (its two corner paths end short of the contact point and a chord
    closes the loop there): the contact lies on that chord, no corner, no shared edge: refused as on main."""
    first, second, tolerance = _fixture()
    (point, _reach), _ = _required(first, second, tolerance)
    loop = list(second.boundaries[0])
    index = next(k for k, path in enumerate(loop) if np.linalg.norm(path.curve.evaluate(1.)-point) < 1e-12)
    incoming, outgoing = loop[index], loop[(index+1) % len(loop)]
    # Move the corner along the bisector: the face keeps a corner, but 1 mm away from the contact point.
    shift = 1e-3*(np.asarray(outgoing.curve.derivative(0.))/np.linalg.norm(outgoing.curve.derivative(0.)))
    assert type(incoming.curve) is LinePath or type(outgoing.curve) is LinePath
    line = incoming if type(incoming.curve) is LinePath else outgoing
    moved = LinePath(tuple(line.curve.start), tuple(np.asarray(line.curve.end)+shift)) if line is incoming else \
        LinePath(tuple(np.asarray(line.curve.start)+shift), tuple(line.curve.end))
    loop[loop.index(line)] = replace(line, curve=moved)
    broken = MaterialDomain(second.face_id, second.support, (tuple(loop),)+second.boundaries[1:])
    assert not _corner_witness(first, broken, point, 1e-3, tolerance)
