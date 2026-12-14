"""SI geometry for a straight-sided prism with linearly tapering ends.

Body axes are centred at mid-length on the keel. The reference plane in
world coordinates is z=0. No grid, network or solver is constructed here.
"""
from dataclasses import dataclass
from math import cos, isfinite, tan

import numpy as np

from .errors import GeometryError


def _real(value):
    return isinstance(value, (float, int, np.integer, np.floating)) and not isinstance(value, bool) and isfinite(value)


def _vector(value, shape):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise GeometryError(f"Expected finite real coordinates of shape {shape}")
    return np.frombuffer(a.astype(float).tobytes(), float).reshape(shape)


@dataclass(frozen=True, eq=False)
class WetPrism:
    """Physical shape and inclined waterline, independent of discretisation."""

    length: float
    beam: float
    taper: float
    draft: float
    slope_x: float
    slope_y: float
    rotation: np.ndarray
    origin: np.ndarray

    def __post_init__(self):
        if not all(_real(v) for v in (self.length, self.beam, self.taper, self.draft, self.slope_x, self.slope_y)):
            raise GeometryError("Prism dimensions and waterplane slopes must be finite")
        if not (0 < self.taper < self.length/2 and self.beam > 0 and self.draft > 0):
            raise GeometryError("Invalid taper, beam or draft for wet prism")
        r = _vector(self.rotation, (3, 3))
        o = _vector(self.origin, (3,))
        if (np.linalg.norm(r.T @ r - np.eye(3), ord=np.inf) > 1e-12
                or np.linalg.det(r) <= 0 or r[2, 2] <= 0):
            raise GeometryError("Expected a proper rotation with upward body z")
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "origin", o)
        # The plane height is affine on the convex plan. Checking every
        # corner checks the extrema, including both shoulders.
        for x, y in self.plan:
            self.waterline_height(x, y)

    @classmethod
    def at_attitude(cls, *, length, beam, taper, draft, heel, trim, rotation, origin):
        if not all(_real(a) and abs(a) < np.pi/2 for a in (heel, trim)):
            raise GeometryError("Heel and trim must be finite and strictly inside ±90 degrees")
        return cls(length, beam, taper, draft, -tan(trim)/cos(heel), -tan(heel), rotation, origin)

    @property
    def plan(self):
        l, b = self.length/2, self.beam/2
        s = l-self.taper
        return ((-l, 0.), (-s, -b), (s, -b), (l, 0.), (s, b), (-s, b))

    def section(self, station):
        """Body x and half breadth at a station measured from the aft tip."""
        if not _real(station) or not 0 <= station <= self.length:
            raise GeometryError("Station outside hull")
        return (station-self.length/2,
                self.beam/2*min(1., station/self.taper, (self.length-station)/self.taper))

    def waterline_height(self, x, y):
        if not _real(x) or not _real(y):
            raise GeometryError("Invalid waterline coordinates")
        height = self.draft+self.slope_x*x+self.slope_y*y
        if not isfinite(height) or height <= 0:
            raise GeometryError("Dry or degenerate section in fully immersed bottom model")
        residual = self.origin[2] + self.rotation[2] @ [x, y, height]
        scale = max(self.length, self.beam, self.draft, height)
        if not isfinite(residual) or abs(residual) > 128*np.finfo(float).eps*scale:
            raise GeometryError("Waterline and body frame disagree")
        return height

    def world(self, x, y, z):
        return self.origin + self.rotation @ [x, y, z]


def prism_boundary(outline, bottom, top):
    """Vertices and outward polygon loops of a convex vertical extrusion."""
    raw = np.asarray(outline)
    if (raw.ndim != 2 or raw.shape[1] != 2 or len(raw) < 3 or raw.dtype.kind not in 'fiu'
            or not np.isfinite(raw).all() or not _real(bottom) or not _real(top) or top <= bottom):
        raise GeometryError("A finite convex outline and positive extrusion height are required")
    ring = raw.astype(float)
    edge = np.roll(ring, -1, axis=0) - ring
    rel = ring[None, :, :] - ring[:, None, :]
    side = edge[:, None, 0]*rel[:, :, 1] - edge[:, None, 1]*rel[:, :, 0]
    tol = 64*np.finfo(float).eps*np.ptp(ring, axis=0).max()**2
    if (len(np.unique(ring, axis=0)) != len(ring) or (np.min(side) < -tol and np.max(side) > tol)
            or np.any(np.abs(side[np.arange(len(ring)), (np.arange(len(ring))+2)%len(ring)]) <= tol)):
        raise GeometryError("Expected distinct corners of a strictly convex plan in boundary order")
    if np.min(side) < -tol:
        ring = ring[::-1]
    n = len(ring)
    points = np.column_stack((np.tile(ring, (2, 1)), np.repeat([bottom, top], n)))
    loops = [(i, (i+1)%n, (i+1)%n+n, i+n) for i in range(n)]
    loops.extend(((0, *range(n-1, 0, -1)), tuple(range(n, 2*n))))
    return points, tuple(loops)


def rectangular_plan(x, y, length, width):
    """Counterclockwise corners of an axis-aligned compartment footprint."""
    if not all(_real(v) for v in (x, y, length, width)) or min(length, width) <= 0:
        raise GeometryError("Expected a finite centre and positive compartment dimensions")
    return tuple((x+i*length/2, y+j*width/2) for i, j in ((-1,-1),(1,-1),(1,1),(-1,1)))
