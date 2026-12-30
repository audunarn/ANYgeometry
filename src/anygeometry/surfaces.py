"""Lightweight parametric surfaces for structural shell geometry."""

from __future__ import annotations

import contextlib
import contextvars
import math
from copy import deepcopy
from dataclasses import dataclass, fields
from functools import cached_property
from typing import Protocol, Union, get_args, runtime_checkable

import numpy as np

from .errors import GeometryError
from .extrusions import BezierDirectrix, EllipseDirectrix

__all__ = [
    "CoonsSurface",
    "Cone",
    "Cylinder",
    "ExtrudedSurface",
    "Plane",
    "RuledSurface",
    "Surface",
    "SurfaceProtocol",
    "closest_uv",
    "surface_normal",
]


def _vector3(value: object, name: str) -> np.ndarray:
    vector = np.array(value, dtype=float, copy=True)
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise GeometryError(f"{name} must be a finite 3-vector")
    vector.flags.writeable = False
    return vector


def _clamp01(value: float) -> float:
    """``np.clip(float(value), 0.0, 1.0)`` without the NumPy scalar dispatch.

    Identical for every float, including signed zeros, infinities and NaN.
    """
    value = float(value)
    return 0.0 if value < 0.0 else (1.0 if value > 1.0 else value)


def _unit(value: object, name: str) -> np.ndarray:
    vector = _vector3(value, name)
    length = float(np.linalg.norm(vector))
    if length <= 0.0:
        raise GeometryError(f"{name} must be non-zero")
    result = vector / length
    result.flags.writeable = False
    return result


@runtime_checkable
class SurfaceProtocol(Protocol):
    """Structural contract shared by all explicit surface types."""

    def evaluate(self, u: float, v: float) -> np.ndarray: ...

    def local_uv(self, point: object) -> tuple[float, float]: ...


@dataclass(frozen=True)
class Plane:
    """Planar patch ``origin + u*u_vector + v*v_vector``."""

    origin: np.ndarray
    u_vector: np.ndarray
    v_vector: np.ndarray

    def __post_init__(self) -> None:
        origin = _vector3(self.origin, "origin")
        u_vector = _vector3(self.u_vector, "u_vector")
        v_vector = _vector3(self.v_vector, "v_vector")
        if float(np.linalg.norm(np.cross(u_vector, v_vector))) <= 1.0e-14:
            raise GeometryError("plane parameter vectors must be independent")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "u_vector", u_vector)
        object.__setattr__(self, "v_vector", v_vector)

    def evaluate(self, u: float, v: float) -> np.ndarray:
        return self.origin + float(u) * self.u_vector + float(v) * self.v_vector

    def local_uv(self, point: object) -> tuple[float, float]:
        offset = _vector3(point, "point") - self.origin
        matrix = np.column_stack((self.u_vector, self.v_vector))
        uv, *_ = np.linalg.lstsq(matrix, offset, rcond=None)
        return float(uv[0]), float(uv[1])

    @cached_property
    def normal(self) -> np.ndarray:
        return _unit(np.cross(self.u_vector, self.v_vector), "plane normal")


@dataclass(frozen=True)
class Cylinder:
    """Cylindrical patch parameterized by angle ``u`` and axial ``v``."""

    origin: np.ndarray
    axis: np.ndarray
    radial_direction: np.ndarray
    radius: float
    height: float
    start_angle: float = 0.0
    sweep_angle: float = 2.0 * np.pi

    def __post_init__(self) -> None:
        origin = _vector3(self.origin, "origin")
        axis = _unit(self.axis, "axis")
        radial = _vector3(self.radial_direction, "radial_direction")
        radial = radial - float(radial @ axis) * axis
        radial = _unit(radial, "radial_direction")
        radius = float(self.radius)
        height = float(self.height)
        sweep = float(self.sweep_angle)
        if not np.isfinite(radius) or radius <= 0.0:
            raise GeometryError("cylinder radius must be finite and positive")
        if not np.isfinite(height) or height == 0.0:
            raise GeometryError("cylinder height must be finite and non-zero")
        if not np.isfinite(sweep) or sweep == 0.0:
            raise GeometryError("cylinder sweep_angle must be finite and non-zero")
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "axis", axis)
        object.__setattr__(self, "radial_direction", radial)
        object.__setattr__(self, "radius", radius)
        object.__setattr__(self, "height", height)
        object.__setattr__(self, "start_angle", float(self.start_angle))
        object.__setattr__(self, "sweep_angle", sweep)
        # Derived, not a dataclass field: equality, repr and serialization
        # are unchanged.  Read on every evaluation, so compute it once.
        object.__setattr__(self, "_circumferential", np.cross(axis, radial))

    @property
    def circumferential_direction(self) -> np.ndarray:
        return self._circumferential.copy()

    def evaluate(self, u: float, v: float) -> np.ndarray:
        angle = self.start_angle + float(u) * self.sweep_angle
        radial = (
            np.cos(angle) * self.radial_direction
            + np.sin(angle) * self.circumferential_direction
        )
        return self.origin + self.radius * radial + float(v) * self.height * self.axis

    def local_uv(self, point: object) -> tuple[float, float]:
        return _angular_local_uv(self, point)


@dataclass(frozen=True)
class Cone:
    """Conical frustum with radii varying linearly along the axis."""

    origin: np.ndarray
    axis: np.ndarray
    radial_direction: np.ndarray
    radius_start: float
    radius_end: float
    height: float
    start_angle: float = 0.0
    sweep_angle: float = 2.0 * np.pi

    def __post_init__(self) -> None:
        cylinder = Cylinder(
            self.origin,
            self.axis,
            self.radial_direction,
            max(float(self.radius_start), float(self.radius_end), 1.0),
            self.height,
            self.start_angle,
            self.sweep_angle,
        )
        r0 = float(self.radius_start)
        r1 = float(self.radius_end)
        if not np.isfinite(r0) or not np.isfinite(r1) or min(r0, r1) < 0.0:
            raise GeometryError("cone radii must be finite and non-negative")
        if max(r0, r1) <= 0.0:
            raise GeometryError("at least one cone radius must be positive")
        object.__setattr__(self, "origin", cylinder.origin)
        object.__setattr__(self, "axis", cylinder.axis)
        object.__setattr__(self, "radial_direction", cylinder.radial_direction)
        object.__setattr__(self, "height", cylinder.height)
        object.__setattr__(self, "start_angle", cylinder.start_angle)
        object.__setattr__(self, "sweep_angle", cylinder.sweep_angle)
        object.__setattr__(self, "radius_start", r0)
        object.__setattr__(self, "radius_end", r1)
        object.__setattr__(
            self, "_circumferential", np.cross(cylinder.axis, cylinder.radial_direction)
        )

    @property
    def circumferential_direction(self) -> np.ndarray:
        return self._circumferential.copy()

    def evaluate(self, u: float, v: float) -> np.ndarray:
        v = float(v)
        radius = (1.0 - v) * self.radius_start + v * self.radius_end
        angle = self.start_angle + float(u) * self.sweep_angle
        radial = (
            np.cos(angle) * self.radial_direction
            + np.sin(angle) * self.circumferential_direction
        )
        return self.origin + radius * radial + v * self.height * self.axis

    def local_uv(self, point: object) -> tuple[float, float]:
        return _angular_local_uv(self, point)


@dataclass(frozen=True, eq=False)
class ExtrudedSurface:
    """A planar directrix swept along a vector: ``c(t) + s * vector`` over a rectangle of ``(t, s)``.

    The directrix ``c`` is a planar Bezier curve or ellipse (:mod:`anygeometry.extrusions`). The chart is
    ``(u, v)`` in ``[0, 1]^2`` with ``t = t0 + u (t1 - t0)`` and ``s = s0 + v (s1 - s0)`` for
    ``u_range = (t0, t1)`` and ``v_range = (s0, s1)``, so every patch cut from one surface shares one
    directrix and one vector and differs only in its ranges. Because the profile is planar the extrusion
    coordinate ``s = n . (p - o) / (n . vector)`` is linear in position: its level lines are plane sections
    (exactly like a Cylinder's rings) and the directrix parameter of a point is that of its projection
    ``p - s vector``.
    """

    directrix: object
    vector: object
    u_range: tuple = (0.0, 1.0)
    v_range: tuple = (0.0, 1.0)

    def __post_init__(self) -> None:
        if not isinstance(self.directrix, (BezierDirectrix, EllipseDirectrix)):
            raise GeometryError("an extruded surface needs a BezierDirectrix or EllipseDirectrix")
        vector = _vector3(self.vector, "vector")
        normal = np.asarray(self.directrix.normal)
        rate = float(normal @ vector)
        length = float(np.linalg.norm(vector))
        if length <= 0.0 or abs(rate) <= 1e-12 * length:
            raise GeometryError("the extrusion vector must leave the profile plane")
        ranges = []
        for name, value in (("u_range", self.u_range), ("v_range", self.v_range)):
            pair = tuple(float(x) for x in value)
            if len(pair) != 2 or not all(math.isfinite(x) for x in pair) or pair[0] == pair[1]:
                raise GeometryError(f"{name} must be two distinct finite numbers")
            ranges.append(pair)
        object.__setattr__(self, "vector", tuple(float(x) for x in vector))
        object.__setattr__(self, "u_range", ranges[0])
        object.__setattr__(self, "v_range", ranges[1])
        object.__setattr__(self, "_vector", vector)
        object.__setattr__(self, "_rate", rate)

    # ---------------------------------------------------------------- identity

    def support_key(self):
        """The surface itself, independent of the patch cut from it."""
        return (self.directrix._key(), self.vector)

    def _key(self):
        return (self.support_key(), self.u_range, self.v_range)

    def __eq__(self, other):
        return isinstance(other, ExtrudedSurface) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    # ---------------------------------------------------------------- the plane of the profile

    @property
    def profile_origin(self) -> np.ndarray:
        return np.asarray(self.directrix.origin)

    @property
    def profile_normal(self) -> np.ndarray:
        return np.asarray(self.directrix.normal)

    @property
    def profile_rate(self) -> float:
        """``normal . vector``: how fast the extrusion coordinate climbs per unit height above the profile plane."""
        return self._rate

    def extrusion_coordinate(self, points) -> np.ndarray:
        """``s`` of every point (exact for points on the surface): linear in position."""
        points = np.asarray(points, dtype=float)
        offset = points - self.directrix.origin
        normal = self.directrix.normal
        # BLAS may reduce a single row differently from a batch (including FMA).
        # Keep the three-term arithmetic identical for every query shape.
        return ((offset[..., 0] * normal[0] + offset[..., 1] * normal[1])
                + offset[..., 2] * normal[2]) / self._rate

    # ---------------------------------------------------------------- evaluation

    def _parameters(self, u, v):
        u0, u1 = self.u_range
        v0, v1 = self.v_range
        return u0 + np.asarray(u, dtype=float) * (u1 - u0), v0 + np.asarray(v, dtype=float) * (v1 - v0)

    def evaluate(self, u: float, v: float) -> np.ndarray:
        t, s = self._parameters(float(u), float(v))
        return self.directrix.point(t) + float(s) * self._vector

    def evaluate_many(self, uv) -> np.ndarray:
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        t, s = self._parameters(uv[:, 0], uv[:, 1])
        return self.directrix.point(t) + s[:, None] * self._vector

    def local_uv(self, point: object) -> tuple[float, float]:
        uv = self.local_uv_many(_vector3(point, "point")[None, :])[0]
        return float(uv[0]), float(uv[1])

    def local_uv_many(self, points) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points, dtype=float))
        s = self.extrusion_coordinate(points)
        t = self.directrix.invert(points - s[:, None] * self._vector)
        u0, u1 = self.u_range
        v0, v1 = self.v_range
        return np.column_stack(((t - u0) / (u1 - u0), (s - v0) / (v1 - v0)))

    def bounds(self):
        """A conservative box of the whole (untrimmed) surface patch."""
        lower, upper = self.directrix.bounds()
        s0, s1 = self.v_range
        shift = np.array([s0 * self._vector, s1 * self._vector])
        return lower + shift.min(axis=0), upper + shift.max(axis=0)

    def transformed(self, matrix) -> "ExtrudedSurface":
        matrix = np.asarray(matrix, dtype=float)
        return ExtrudedSurface(self.directrix.transformed(matrix), matrix[:3, :3] @ self._vector,
                               self.u_range, self.v_range)

    def subpatch(self, u_range, v_range) -> "ExtrudedSurface":
        """The same surface restricted to ``u_range``/``v_range`` given in this patch's own chart ``[0, 1]``."""
        (u0, u1), (v0, v1) = self.u_range, self.v_range
        a, b = (float(x) for x in u_range)
        c, d = (float(x) for x in v_range)
        return ExtrudedSurface(self.directrix, self._vector, (u0 + a * (u1 - u0), u0 + b * (u1 - u0)),
                               (v0 + c * (v1 - v0), v0 + d * (v1 - v0)))


@dataclass(frozen=True)
class RuledSurface:
    """Surface linearly joining two sampled boundary curves."""

    first_boundary: np.ndarray
    second_boundary: np.ndarray

    def __post_init__(self) -> None:
        first = np.array(self.first_boundary, dtype=float, copy=True)
        second = np.array(self.second_boundary, dtype=float, copy=True)
        if (
            first.ndim != 2
            or first.shape[1:] != (3,)
            or first.shape != second.shape
            or len(first) < 2
            or not np.all(np.isfinite(first))
            or not np.all(np.isfinite(second))
        ):
            raise GeometryError("ruled boundaries must be matching finite (n, 3) arrays")
        first.flags.writeable = False
        second.flags.writeable = False
        object.__setattr__(self, "first_boundary", first)
        object.__setattr__(self, "second_boundary", second)

    @staticmethod
    def _sample(points: np.ndarray, u: float) -> np.ndarray:
        parameter = _clamp01(u) * (len(points) - 1)
        index = min(math.floor(parameter), len(points) - 2)
        local = parameter - index
        return (1.0 - local) * points[index] + local * points[index + 1]

    def evaluate(self, u: float, v: float) -> np.ndarray:
        first = self._sample(self.first_boundary, u)
        second = self._sample(self.second_boundary, u)
        return (1.0 - float(v)) * first + float(v) * second

    def local_uv(self, point: object) -> tuple[float, float]:
        return closest_uv(self, point)


@dataclass(frozen=True)
class CoonsSurface:
    """Four-boundary Coons patch, or a topology-backed marker when empty.

    Explicit boundaries are matching sampled ``(n, 3)`` arrays in logical
    parameter directions: bottom/top increase with ``u`` and left/right with
    ``v``.  ``GeometryModel`` supplies those curves from topology when all
    four values are omitted.
    """

    bottom: np.ndarray | None = None
    right: np.ndarray | None = None
    top: np.ndarray | None = None
    left: np.ndarray | None = None

    def __post_init__(self) -> None:
        supplied = (self.bottom, self.right, self.top, self.left)
        if all(value is None for value in supplied):
            return
        if any(value is None for value in supplied):
            raise GeometryError("a Coons surface needs all four boundaries")
        arrays = tuple(np.array(value, dtype=float, copy=True) for value in supplied)
        if any(
            array.ndim != 2
            or array.shape[1:] != (3,)
            or len(array) < 2
            or not np.all(np.isfinite(array))
            for array in arrays
        ):
            raise GeometryError("Coons boundaries must be finite (n, 3) arrays")

        # Keep the public orientation contract explicit: bottom and top run
        # from left to right, while left and right run from bottom to top.
        # A relative tolerance based on the patch extent admits harmless
        # floating-point roundoff without making the result depend on an
        # arbitrary global coordinate offset.
        points = np.vstack(arrays)
        extent = float(np.linalg.norm(np.ptp(points, axis=0)))
        tolerance = max(1.0e-13, 1.0e-10 * extent)
        corner_pairs = (
            ("bottom[0]", arrays[0][0], "left[0]", arrays[3][0]),
            ("bottom[-1]", arrays[0][-1], "right[0]", arrays[1][0]),
            ("top[0]", arrays[2][0], "left[-1]", arrays[3][-1]),
            ("top[-1]", arrays[2][-1], "right[-1]", arrays[1][-1]),
        )
        for first_name, first, second_name, second in corner_pairs:
            gap = float(np.linalg.norm(first - second))
            if gap > tolerance:
                raise GeometryError(
                    "Coons boundaries have incompatible oriented corners: "
                    f"{first_name} and {second_name} differ by {gap:.6g} "
                    f"(tolerance {tolerance:.6g})"
                )
        for name, array in zip(("bottom", "right", "top", "left"), arrays):
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @property
    def has_boundaries(self) -> bool:
        return self.bottom is not None

    @staticmethod
    def _sample(points: np.ndarray, parameter: float) -> np.ndarray:
        scaled = _clamp01(parameter) * (len(points)-1)
        index = min(math.floor(scaled), len(points)-2)
        local = scaled-index
        return (1.0-local)*points[index] + local*points[index+1]

    def evaluate(self, u: float, v: float) -> np.ndarray:
        if not self.has_boundaries:
            raise GeometryError(
                "topology-backed Coons evaluation requires GeometryModel.face_point"
            )
        assert self.bottom is not None and self.right is not None and self.top is not None and self.left is not None
        bottom = self._sample(self.bottom, u)
        top = self._sample(self.top, u)
        left = self._sample(self.left, v)
        right = self._sample(self.right, v)
        corner_00, corner_10 = self.bottom[0], self.bottom[-1]
        corner_01, corner_11 = self.top[0], self.top[-1]
        return (
            (1.0-v)*bottom + v*top + (1.0-u)*left + u*right
            - ((1.0-u)*(1.0-v)*corner_00 + u*(1.0-v)*corner_10 + u*v*corner_11 + (1.0-u)*v*corner_01)
        )

    def local_uv(self, point: object) -> tuple[float, float]:
        if not self.has_boundaries:
            raise GeometryError(
                "topology-backed Coons inversion requires GeometryModel.face_local_uv"
            )
        return closest_uv(self, point)


Surface = Union[Plane, Cylinder, Cone, ExtrudedSurface, RuledSurface, CoonsSurface]


def _protect(record: object, *derived: str) -> None:
    """Make the arrays in the fields and in ``derived`` read-only and forget the cached properties."""
    own, names = vars(record), {*(item.name for item in fields(record)), *derived}
    for name, value in tuple(own.items()):
        if any(isinstance(vars(base).get(name), cached_property) for base in type(record).__mro__):
            del own[name]
        elif name in names and isinstance(value, np.ndarray):
            value.flags.writeable = False


def _surface_copy(surface: "Surface | None") -> "Surface | None":
    """An independent copy whose arrays are read-only where the constructors above make them so.

    A plain deep copy loses that protection. The arrays are those in dataclass fields and the derived ones
    ``_vector`` and, in a directrix, ``_array``, ``origin`` and ``normal``; the other derived arrays are private
    and writable in every surface. The value of a cached property is left out: the copy works it out again,
    protected as its getter makes it.
    A surface type of the caller is copied as it is, unless it is a subclass of one of these. The argument
    is a whole surface: a directrix on its own gets no protection.
    """
    made = deepcopy(surface)
    if isinstance(made, get_args(Surface)):
        _protect(made, "_vector")
        if isinstance(made, ExtrudedSurface):
            _protect(made.directrix, "_array", "origin", "normal")
    return made


def _piecewise_boundary_many(
    points: np.ndarray, parameters: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate a sampled polyline and its deterministic piecewise derivative."""

    raw = np.asarray(parameters, dtype=float).reshape(-1)
    clipped = np.clip(raw, 0.0, 1.0)
    scaled = clipped * (len(points) - 1)
    indices = np.minimum(np.floor(scaled).astype(int), len(points) - 2)
    local = scaled - indices
    values = (
        (1.0 - local)[:, None] * points[indices]
        + local[:, None] * points[indices + 1]
    )
    derivatives = (len(points) - 1) * (
        points[indices + 1] - points[indices]
    )
    derivatives[(raw < 0.0) | (raw > 1.0)] = 0.0
    return values, derivatives


def _evaluate_surface_many(surface: SurfaceProtocol, uv: np.ndarray) -> np.ndarray:
    """Allocation-conscious vector evaluation used by the model batch API."""

    values = np.asarray(uv, dtype=float)
    u, v = values[:, 0], values[:, 1]
    if isinstance(surface, Plane):
        return (
            surface.origin
            + u[:, None] * surface.u_vector
            + v[:, None] * surface.v_vector
        )
    if isinstance(surface, (Cylinder, Cone)):
        angles = surface.start_angle + u * surface.sweep_angle
        radial = (
            np.cos(angles)[:, None] * surface.radial_direction
            + np.sin(angles)[:, None] * surface.circumferential_direction
        )
        radius = (
            np.full(len(values), surface.radius, dtype=float)
            if isinstance(surface, Cylinder)
            else surface.radius_start
            + v * (surface.radius_end - surface.radius_start)
        )
        return (
            surface.origin
            + radius[:, None] * radial
            + (v * surface.height)[:, None] * surface.axis
        )
    if isinstance(surface, ExtrudedSurface):
        t, s = surface._parameters(u, v)
        return surface.directrix.point(t) + s[:, None] * surface._vector
    if isinstance(surface, RuledSurface):
        first, _first_derivative = _piecewise_boundary_many(
            surface.first_boundary, u
        )
        second, _second_derivative = _piecewise_boundary_many(
            surface.second_boundary, u
        )
        return (1.0 - v)[:, None] * first + v[:, None] * second
    if isinstance(surface, CoonsSurface):
        if not surface.has_boundaries:
            raise GeometryError(
                "topology-backed Coons batch evaluation requires GeometryModel"
            )
        assert (
            surface.bottom is not None
            and surface.right is not None
            and surface.top is not None
            and surface.left is not None
        )
        bottom, _bottom_derivative = _piecewise_boundary_many(surface.bottom, u)
        top, _top_derivative = _piecewise_boundary_many(surface.top, u)
        left, _left_derivative = _piecewise_boundary_many(surface.left, v)
        right, _right_derivative = _piecewise_boundary_many(surface.right, v)
        corner_00, corner_10 = surface.bottom[0], surface.bottom[-1]
        corner_01, corner_11 = surface.top[0], surface.top[-1]
        blend = (
            ((1.0 - u) * (1.0 - v))[:, None] * corner_00
            + (u * (1.0 - v))[:, None] * corner_10
            + (u * v)[:, None] * corner_11
            + ((1.0 - u) * v)[:, None] * corner_01
        )
        return (
            (1.0 - v)[:, None] * bottom
            + v[:, None] * top
            + (1.0 - u)[:, None] * left
            + u[:, None] * right
            - blend
        )
    return np.asarray(
        [surface.evaluate(float(first), float(second)) for first, second in values],
        dtype=float,
    ).reshape((-1, 3))


# The types ``_surface_derivatives_many`` answers with exact derivatives. For any other it takes finite differences.
_EXACT_DERIVATIVE_SURFACES = (Plane, Cylinder, Cone, ExtrudedSurface, RuledSurface, CoonsSurface)


def _surface_derivatives_many(
    surface: SurfaceProtocol, uv: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Exact batch derivatives for every built-in explicit surface."""

    values = np.asarray(uv, dtype=float)
    u, v = values[:, 0], values[:, 1]
    if isinstance(surface, Plane):
        return (
            np.repeat(surface.u_vector[None, :], len(values), axis=0),
            np.repeat(surface.v_vector[None, :], len(values), axis=0),
        )
    if isinstance(surface, (Cylinder, Cone)):
        angles = surface.start_angle + u * surface.sweep_angle
        radial = (
            np.cos(angles)[:, None] * surface.radial_direction
            + np.sin(angles)[:, None] * surface.circumferential_direction
        )
        circumferential = (
            -np.sin(angles)[:, None] * surface.radial_direction
            + np.cos(angles)[:, None] * surface.circumferential_direction
        )
        if isinstance(surface, Cylinder):
            radius = np.full(len(values), surface.radius, dtype=float)
            radial_slope = 0.0
        else:
            radial_slope = surface.radius_end - surface.radius_start
            radius = surface.radius_start + v * radial_slope
        du = (radius * surface.sweep_angle)[:, None] * circumferential
        dv = np.repeat((surface.height * surface.axis)[None, :], len(values), axis=0)
        if radial_slope:
            dv = dv + radial_slope * radial
        return du, dv
    if isinstance(surface, ExtrudedSurface):
        t, _s = surface._parameters(u, v)
        (u0, u1), (v0, v1) = surface.u_range, surface.v_range
        return (
            (u1 - u0) * surface.directrix.derivative(t),
            np.repeat(((v1 - v0) * surface._vector)[None, :], len(values), axis=0),
        )
    if isinstance(surface, RuledSurface):
        first, first_derivative = _piecewise_boundary_many(
            surface.first_boundary, u
        )
        second, second_derivative = _piecewise_boundary_many(
            surface.second_boundary, u
        )
        return (
            (1.0 - v)[:, None] * first_derivative
            + v[:, None] * second_derivative,
            second - first,
        )
    if isinstance(surface, CoonsSurface):
        if not surface.has_boundaries:
            raise GeometryError(
                "topology-backed Coons batch derivatives require GeometryModel"
            )
        assert (
            surface.bottom is not None
            and surface.right is not None
            and surface.top is not None
            and surface.left is not None
        )
        bottom, bottom_derivative = _piecewise_boundary_many(surface.bottom, u)
        top, top_derivative = _piecewise_boundary_many(surface.top, u)
        left, left_derivative = _piecewise_boundary_many(surface.left, v)
        right, right_derivative = _piecewise_boundary_many(surface.right, v)
        corner_00, corner_10 = surface.bottom[0], surface.bottom[-1]
        corner_01, corner_11 = surface.top[0], surface.top[-1]
        blend_du = (
            -(1.0 - v)[:, None] * corner_00
            + (1.0 - v)[:, None] * corner_10
            + v[:, None] * corner_11
            - v[:, None] * corner_01
        )
        blend_dv = (
            -(1.0 - u)[:, None] * corner_00
            - u[:, None] * corner_10
            + u[:, None] * corner_11
            + (1.0 - u)[:, None] * corner_01
        )
        return (
            (1.0 - v)[:, None] * bottom_derivative
            + v[:, None] * top_derivative
            - left
            + right
            - blend_du,
            -bottom
            + top
            + (1.0 - u)[:, None] * left_derivative
            + u[:, None] * right_derivative
            - blend_dv,
        )

    step = 1.0e-6

    def bounded_derivative(axis: int) -> np.ndarray:
        lower = values.copy()
        upper = values.copy()
        parameters = values[:, axis]
        lower[:, axis] = np.where(
            (parameters >= 0.0) & (parameters < step),
            parameters,
            parameters - step,
        )
        upper[:, axis] = np.where(
            (parameters <= 1.0) & (parameters > 1.0 - step),
            parameters,
            parameters + step,
        )
        denominator = upper[:, axis] - lower[:, axis]
        if np.any(denominator == 0.0):
            raise GeometryError("surface has a degenerate parameter direction")
        return (
            _evaluate_surface_many(surface, upper)
            - _evaluate_surface_many(surface, lower)
        ) / denominator[:, None]

    du = bounded_derivative(0)
    dv = bounded_derivative(1)
    return du, dv


ATAN2_ULPS = 2
"""Stated accuracy of ``np.arctan2`` / ``math.atan2`` on binary64 in ulp of the result (owner 2026-12-09, as
decision 19). Platform-tested against mpmath by ``tests/test_r4_angular_window.py``."""


_EPS = float(np.finfo(float).eps)
_UNDERFLOW = 2.0**-1040     # absolute allowance for every gradual-underflow rounding of a bound below
_LIFT_ARITHMETIC = 2.0**-20  # the reduction-error ceiling, and the accuracy a full or multi-turn value must have


def _arithmetic_error(angle, start, sweep) -> float:
    """Bound on main's reduction error in ``_angle_on_sweep`` beyond the direction (see ``_certify_turn``)."""
    return (ATAN2_ULPS * 2.0**-51 + 2.0**-48 * (abs(angle) + abs(start) + abs(sweep) + 8.0)
            + 64.0 * _EPS * max(1.0, abs(angle), abs(start), abs(sweep)))


class AngularWindowRefusal(GeometryError):
    """An angular chart could not certify the azimuth coordinate it reports.

    ``Cylinder.local_uv`` / ``Cone.local_uv`` report the azimuth of a partial chart in the window
    ``start + sweep/2 +- pi`` (``_angle_on_sweep``); a full or multi-turn chart reports one lift.
    Refused: a turn that is neither certified nor a tie at the cut (owner decision A), a full or
    multi-turn value not certified to be a lift of the exact ray, a direction without azimuth, a
    non-finite chart coordinate, a reduction (huge ``|start|``) that cannot identify the lift, a
    NumPy floating-point error raised under strict ``np.errstate`` settings, chart data that is not
    float64 (``_chart_vector`` / ``_chart_scalar``).
    """

    predicate = "angular_window"


class AngularWindowFloatingPointRefusal(AngularWindowRefusal, FloatingPointError):
    """A NumPy floating-point error (strict ``np.errstate``) in an angular chart coordinate: a typed
    refusal that is still a ``FloatingPointError``, so main's handlers and contract keep catching it."""


def _chart_scalar(value, name) -> float:
    """``value`` as a Python float: a float, ``np.float64`` or exactly convertible int; else refused."""
    kind = type(value)
    if kind is float or kind is np.float64:
        return float(value)
    if kind is int and -(2**1023) < value < 2**1023 and float(value) == value:
        return float(value)
    raise AngularWindowRefusal(f"angular_window: {name} is not float64 data ({kind.__name__})")


def _chart_vector(value, name) -> np.ndarray:
    """``value`` as a float64 3-vector: a float64 ``ndarray``, or a tuple/list of ``_chart_scalar`` values.

    R4 supports float64 chart data (owner decision 46). Everything else (other dtypes, ``bool``, array
    subclasses, other shapes) is refused here, before any arithmetic reads it.
    """
    if type(value) is np.ndarray and value.dtype.char == "d" and value.dtype.isnative and value.shape == (3,):
        return value
    if type(value) in (tuple, list) and len(value) == 3:
        return np.array([_chart_scalar(item, name) for item in value], dtype=float)
    described = f"{value.dtype} {value.shape}" if type(value) is np.ndarray else type(value).__name__
    raise AngularWindowRefusal(f"angular_window: {name} is not a float64 3-vector ({described})")


def _l1(vector) -> float:
    first, second, third = vector.tolist()
    return abs(first) + abs(second) + abs(third)


_POINT_TURN_UNCERTIFIED = contextvars.ContextVar("anygeometry_point_turn_uncertified", default=None)


@contextlib.contextmanager
def point_turn_uncertified(support):
    """Within this block ``support.local_uv`` (also via a subclass that delegates to it) does not
    certify its azimuth: the caller replaces it (a cone apex's azimuth is the direction's)."""
    token = _POINT_TURN_UNCERTIFIED.set(support)
    try:
        yield
    finally:
        _POINT_TURN_UNCERTIFIED.reset(token)


def _angular_local_uv(support, point) -> tuple[float, float]:
    """``(u, v)`` of ``point`` on a Cylinder or Cone chart (R4 A3/A4: azimuth certified, values unchanged).

    The values are main's: ``arctan2`` of the rounded radial coordinates, wrapped by
    ``_angle_on_sweep``; every support attribute is read once and the same snapshot feeds the value
    and its certificate (``_certify_azimuth``). The chart data must be float64 (``_chart_vector``,
    ``_chart_scalar``; the first test below is their fast path); ``point`` is converted as main did.
    Not certified inside ``point_turn_uncertified(support)``. The stored tip of a cone has no azimuth to
    certify (``_stored_apex``). A NumPy floating-point error is a typed refusal.
    """
    vector = _vector3(point, "point")
    try:
        origin, axis = support.origin, support.axis
        radial_direction, circumferential = support.radial_direction, support.circumferential_direction
        start, sweep, height = support.start_angle, support.sweep_angle, support.height
        if not (type(start) is float and type(sweep) is float and type(height) is float
                and type(origin) is type(axis) is type(radial_direction) is type(circumferential) is np.ndarray
                and origin.dtype is axis.dtype is radial_direction.dtype is circumferential.dtype is np.dtype(np.float64)
                and origin.shape == axis.shape == radial_direction.shape == circumferential.shape == (3,)):
            origin = _chart_vector(origin, "origin")
            axis = _chart_vector(axis, "axis")
            radial_direction = _chart_vector(radial_direction, "radial_direction")
            circumferential = _chart_vector(circumferential, "circumferential_direction")
            start = _chart_scalar(start, "start_angle")
            sweep = _chart_scalar(sweep, "sweep_angle")
            height = _chart_scalar(height, "height")
        offset = vector - origin
        axial = float(offset @ axis)
        radial = offset - axial * axis
        y = radial @ circumferential
        x = radial @ radial_direction
        angle = float(np.arctan2(y, x))
        delta = _angle_on_sweep(angle, start, sweep)
        u, v = delta / sweep, axial / height
    except FloatingPointError as error:
        raise AngularWindowFloatingPointRefusal(f"angular_window: floating-point error in the chart coordinate ({error})") from error
    if _POINT_TURN_UNCERTIFIED.get() is support:
        return u, v
    frame = max(1.0, _l1(axis), _l1(radial_direction), _l1(circumferential))
    # Four rounded stages of at most three terms (offset, axial dot, radial, dot): below
    # 48 u A K**3 when no result underflows; 128 u = 2**-46 leaves slack for the (1 + u) factors,
    # and _UNDERFLOW covers the absolute error of every gradual-underflow rounding.
    error = 2.0**-46 * (_l1(vector) + _l1(origin)) * (frame * frame * frame) + _UNDERFLOW

    def exact_xy():
        from .exact_predicates import exact

        exact_axis = [exact(value) for value in axis.tolist()]
        exact_offset = [exact(p) - exact(o) for p, o in zip(vector.tolist(), origin.tolist(), strict=True)]
        along_axis = _exact_dot(exact_offset, exact_axis)
        exact_radial = [o - along_axis * a for o, a in zip(exact_offset, exact_axis, strict=True)]
        return (_exact_dot(exact_radial, [exact(value) for value in radial_direction.tolist()]),
                _exact_dot(exact_radial, [exact(value) for value in circumferential.tolist()]))

    try:
        _certify_azimuth(start, sweep, float(x), float(y), error, angle, delta, (u, v), exact_xy, point=True)
    except AngularWindowRefusal:
        apex = _stored_apex(support, vector, origin, axis, height) if math.isfinite(u) else None
        if apex is None:
            raise
        # The tip of a cone: it lies off the axis only by the rounding of its own coordinates, and the exact
        # azimuth asked for above is that of this rounding. Every azimuth names the tip, as for a point on the axis,
        # with the ``v`` of the tip itself: one that is rounded has the radius of the cone times the rounding.
        v = apex
    return u, v


def _stored_apex(support, point, origin, axis, height) -> float | None:
    """``v`` of the tip of a ``Cone`` (0 or 1) when ``point`` is that tip, to the rounding of its own coordinates.

    An end radius of exactly zero, and the point the apex as ``evaluate`` forms it, or within the radial screen of
    ``MaterialDomain.at_apex`` and two last steps of the numbers that make up the coordinate of it, in each by itself:
    a large one says nothing about the others, and the far end nothing about a tip at the origin. Nor does it hide a
    point that lies more than the length tolerance (1e-9) beside the tip by coordinates that can tell. No other point is.
    """
    if not isinstance(support, Cone):
        return None
    start, radius_end = _chart_scalar(support.radius_start, "radius_start"), _chart_scalar(support.radius_end, "radius_end")
    if start != 0.0 and radius_end != 0.0:
        return None
    try:
        apex = origin if start == 0.0 else origin + height * axis
        gap, offset, end = point - apex, point - origin, 0.0 if start == 0.0 else 1.0
        if not np.any(gap):
            return end
        if not float(np.linalg.norm(offset - float(offset @ axis) * axis)) <= 1e-9 * max(start, radius_end):
            return None
        parts = (origin,) if start == 0.0 else (origin, height * axis, apex)
        rounding = 2.0 * np.spacing(np.max(np.abs(parts), axis=0))
        beside = max(1e-9, float(np.linalg.norm(2.0 * np.spacing(np.abs(apex)))))
        return end if bool(np.all(np.abs(gap) <= rounding)) and float(np.linalg.norm(gap)) <= beside else None
    except FloatingPointError:
        return None


def _exact_dot(a, b):
    from fractions import Fraction

    return sum((p * q for p, q in zip(a, b, strict=True)), Fraction(0))


def angular_direction_on_sweep(support, direction) -> float:
    """The certified azimuth of ``direction`` in radians from the chart start (``_angular_direction``)."""
    return _angular_direction(support, direction)[0]


def _angular_direction(support, direction) -> tuple[float, float]:
    """``_angle_on_sweep`` of the azimuth of ``direction`` (a cone apex's chart limit), certified.

    Bit-identical to main's ``atan2(d . c, d . r)`` wrapped by ``_angle_on_sweep``. The direction and the
    chart data must be float64 (``_chart_vector``, ``_chart_scalar``). The two dots have at most
    ``2**-50 |d|_1 K`` rounding each (``gamma_3`` with slack) plus ``_UNDERFLOW``; certified by
    ``_certify_azimuth`` with truth the exact dots of the same stored doubles. A direction without
    azimuth (exact ``X = Y = 0``: a zero derivative, or one along the axis) is refused; so is a NumPy
    floating-point error. Returns ``(delta, sweep)``: a caller forming ``u`` divides by the same
    ``sweep`` that was certified.
    """
    try:
        direction = _chart_vector(direction, "direction")
        radial_direction = _chart_vector(support.radial_direction, "radial_direction")
        circumferential = _chart_vector(support.circumferential_direction, "circumferential_direction")
        start = _chart_scalar(support.start_angle, "start_angle")
        sweep = _chart_scalar(support.sweep_angle, "sweep_angle")
        x = float(direction @ radial_direction)
        y = float(direction @ circumferential)
        angle = math.atan2(y, x)
        delta = _angle_on_sweep(angle, start, sweep)
    except FloatingPointError as error:
        raise AngularWindowFloatingPointRefusal(f"angular_window: floating-point error in the direction azimuth ({error})") from error
    frame = max(1.0, _l1(radial_direction), _l1(circumferential))
    error = 2.0**-50 * _l1(direction) * frame + _UNDERFLOW

    def exact_xy():
        from .exact_predicates import exact

        values = [exact(value) for value in direction.tolist()]
        return (_exact_dot(values, [exact(value) for value in radial_direction.tolist()]),
                _exact_dot(values, [exact(value) for value in circumferential.tolist()]))

    _certify_azimuth(start, sweep, x, y, error, angle, delta, (delta / sweep,), exact_xy, point=False)
    return delta, sweep


def _certify_azimuth(start, sweep, x, y, error, angle, delta, outputs, exact_xy, *, point) -> None:
    """Certify the azimuth coordinate ``delta`` (radians from start) or refuse (``AngularWindowRefusal``).

    Finite ``outputs`` are required. A partial chart (``|sweep| < 2 pi``): the turn, ``_certify_turn``.
    A chart of a full turn or more: every lift of the azimuth inside it is a coordinate of the same point
    (a full turn's seam has two; a chart of more than one turn two over a whole arc); choosing between them
    is a coordinate convention (owner decision 36: main's value is kept; patch decisions on such charts are
    refused by ``angular_patch_contains``, a full turn's material domain lifts along its curves). The value
    must still be a lift of the exact ray: ``start + delta`` within ``_LIFT_ARITHMETIC`` of the exact
    azimuth modulo whole turns. Float filter (as ``_certify_turn``): ``6 error <= rho`` and ``margin <=
    _LIFT_ARITHMETIC``; otherwise ``_exact_ray``. A direction (``point=False``) whose exact ``X = Y = 0``
    has no azimuth and is refused; a point there is on the axis, where every azimuth names it.
    """
    for value in outputs:
        if not math.isfinite(value):
            raise AngularWindowRefusal("angular_window: the chart coordinate is not finite")
    if abs(sweep) < 2.0 * math.pi:
        _certify_turn(start, sweep, x, y, error, angle, delta, exact_xy, point=point)
        return
    rho = math.hypot(x, y)
    arithmetic = _arithmetic_error(angle, start, sweep)
    if math.isfinite(x) and math.isfinite(y) and math.isfinite(rho) and math.isfinite(error) \
            and 0.0 < rho and 6.0 * error <= rho and 5.0 * error / rho + arithmetic <= _LIFT_ARITHMETIC:
        return
    if not arithmetic <= _LIFT_ARITHMETIC:
        raise AngularWindowRefusal("angular_window: main's angle reduction cannot identify the lift")
    _exact_ray(start, delta, *exact_xy(), point=point)


def _no_azimuth(point) -> None:
    if not point:
        raise AngularWindowRefusal("angular_window: the direction has no azimuth (zero or along the axis)")


def _exact_ray(start, delta, x, y, *, point) -> None:
    """Accept when ``start + delta`` is within ``_LIFT_ARITHMETIC`` of the azimuth of exact ``(x, y)``.

    Rotating ``(x, y)`` by ``-(start + delta)`` gives ``(along, across)``; the angle between the ray and the
    reported direction is ``atan2(|across|, along) <= |across| / along`` when ``along > 0``.
    """
    from fractions import Fraction

    from .exact_predicates import L_MAX, Canonical, _BudgetExhausted, exact

    if not x and not y:
        _no_azimuth(point)
        return
    shift = max(abs(x), abs(y))
    scale = Fraction(2) ** -(shift.numerator.bit_length() - shift.denominator.bit_length())
    x, y = x * scale, y * scale
    reported = exact(start) + exact(delta)
    tolerance = Fraction(_LIFT_ARITHMETIC)
    for level in range(1, L_MAX + 1):
        engine = Canonical(level)
        try:
            sine, cosine = engine.sincos(reported)
            along = engine.add(engine.mul(x, cosine), engine.mul(y, sine))
            across = engine.sub(engine.mul(y, cosine), engine.mul(x, sine))
        except _BudgetExhausted:
            continue
        widest = max(abs(across.lo), abs(across.hi))
        if along.lo > 0 and widest <= tolerance * along.lo:
            return
        nearest = Fraction(0) if across.lo <= 0 <= across.hi else min(abs(across.lo), abs(across.hi))
        if along.hi <= 0 or nearest > tolerance * along.hi:
            break                               # proved: not a lift of the exact ray
    raise AngularWindowRefusal("angular_window: the reported value is not certified to be a lift of the exact ray")


def _certify_turn(start, sweep, x, y, error, angle, delta, exact_xy, *, point) -> None:
    """Certify the turn ``delta`` (radians from start) is reported on, or refuse (``AngularWindowRefusal``).

    Truth is the exact-arithmetic value of the same formula on the same stored doubles: ``X, Y`` (the
    caller's ``exact_xy``) and the exact lift ``delta* = theta + sweep/2`` of ``theta = atan2`` of
    ``(X, Y)`` turned to the chart centre ``m = start + sweep/2``, ``theta`` in ``(-pi, pi]``. Certified
    means ``|delta - delta*| < pi``: the reported value is on the exact lift's turn.

    Preconditions: a partial chart (``|sweep| < 2 pi``; see ``_certify_azimuth`` otherwise) and finite
    outputs (an exact orientation never authorizes a non-finite coordinate).

    Float filter, only when ``x``, ``y``, ``rho = hypot(x, y)`` and ``error`` are finite, ``rho > 0``
    and ``6 error <= rho``. The caller bounds ``|x - X|, |y - Y| <= error``; then the direction error
    is at most ``asin(2 sqrt(2) error / rho) <= 5 error / rho``; ``atan2`` adds ``ATAN2_ULPS`` ulp
    (``<= ATAN2_ULPS 2**-51`` for ``|angle| <= pi``); the subtraction, ``% 2 pi`` by the rounded
    ``2 pi`` and the shift in ``_angle_on_sweep`` add less than ``2**-48 (|angle| + |start| + |sweep| + 8)``,
    and its 64-eps snap at most ``64 eps max(1, |angle|, |start|, |sweep|)``. With ``margin`` the sum,
    ``|delta - delta*| <= margin`` modulo whole turns. When the rounded distance of ``delta`` from the
    window edges ``sweep/2 +- pi`` exceeds ``2 margin`` the turn is ``delta*``'s.

    Near the cut (owner decision 2026-12-09, option A) the turn is a coordinate convention and main's
    value is kept: with ``g = pi - |sweep|/2`` the exact azimuth is within ``3 margin`` of the cut, so
    both of its turns lie outside the patch, at distances ``g - eta`` and ``g + eta`` (``|eta| <= 3
    margin < g``); no patch decision depends on the turn, and callers that break the tie (nearest edge,
    a projection seed) own that decision. Only when ``g <= 4 margin`` (the cut meets the patch ends)
    is the turn decided exactly.

    Exact decision (that case, or when the float filter has no bound: near the axis, underflow,
    overflow). It refuses when main's reduction alone may err by more than ``_LIFT_ARITHMETIC`` (a huge
    ``|start|``). On the axis (``X = Y = 0``) every azimuth is the same point; a direction there has no
    azimuth and is refused. Otherwise ``(X, Y)`` is
    scaled by a power of two and ``theta`` enclosed by ``Canonical.atan2``; accepted when ``delta`` is
    within ``pi`` of every ``delta*`` in the enclosure, or (option A) when it is within ``pi`` of the
    other turn ``delta* +- 2 pi`` and both turns lie strictly outside the patch. Where ``atan2`` has no
    enclosure (``across`` touches zero with ``along < 0``: at the cut) the offset from the cut is at most
    ``r = max|across| / -along.hi``; accepted as the tie when ``r < g`` (both turns outside) and
    ``delta`` is within ``pi/2`` of one of the cut's turns ``sweep/2 +- pi``. A failure to prove
    ``outside`` only refines; it never ends the search.
    """
    side = delta - 0.5 * sweep
    arithmetic = _arithmetic_error(angle, start, sweep)
    rho = math.hypot(x, y)
    if math.isfinite(x) and math.isfinite(y) and math.isfinite(rho) and math.isfinite(error) \
            and 0.0 < rho and 6.0 * error <= rho:
        margin = 5.0 * error / rho + arithmetic
        if math.pi - abs(side) > 2.0 * margin:
            return
        if math.pi - 0.5 * abs(sweep) > 4.0 * margin:
            return                       # option A: the tie at the cut, main's value
    if not arithmetic <= _LIFT_ARITHMETIC:
        raise AngularWindowRefusal("angular_window: main's angle reduction cannot identify the lift")
    _exact_turn(start, sweep, *exact_xy(), delta, point=point)


def _exact_turn(start, sweep, x, y, delta, *, point) -> None:
    from fractions import Fraction

    from .exact_predicates import L_MAX, Canonical, _BudgetExhausted, _NotEvaluable, exact

    if not x and not y:
        _no_azimuth(point)              # a direction: no azimuth; a point on the axis: every azimuth
        return
    shift = max(abs(x), abs(y))
    scale = Fraction(2) ** -(shift.numerator.bit_length() - shift.denominator.bit_length())
    x, y = x * scale, y * scale
    centre = exact(start) + exact(sweep) / 2
    half = exact(sweep) / 2
    low, high = min(Fraction(0), exact(sweep)), max(Fraction(0), exact(sweep))
    value = exact(delta)
    for level in range(1, L_MAX + 1):
        engine = Canonical(level)
        try:
            sine, cosine = engine.sincos(centre)
            along = engine.add(engine.mul(x, cosine), engine.mul(y, sine))
            across = engine.sub(engine.mul(y, cosine), engine.mul(x, sine))
            pi = engine.pi()
            gap = engine.sub(pi, engine.box(abs(half)))
            try:
                theta = engine.atan2(across, along)
            except _NotEvaluable:
                if along.hi < 0:
                    offset = max(abs(across.lo), abs(across.hi)) / -along.hi   # >= tan of the offset
                    turned = value - half
                    near = min(max(abs(turned - pi.lo), abs(turned - pi.hi)),
                               max(abs(turned + pi.lo), abs(turned + pi.hi)))
                    if offset < gap.lo and 2 * near < pi.lo:
                        return          # at the cut: both turns outside, the tie (option A)
                continue
            lift = engine.add(theta, engine.box(half))
            if value - lift.lo < pi.lo and lift.hi - value < pi.lo:
                return
            turn = engine.add(lift, engine.mul(2 if value > lift.hi else -2, pi))
            outside = (lift.hi < low or lift.lo > high) and (turn.hi < low or turn.lo > high)
            if outside and value - turn.lo < pi.lo and turn.hi - value < pi.lo:
                return                  # the other turn of a point outside the patch (option A)
        except _BudgetExhausted:
            continue
    raise AngularWindowRefusal("angular_window: the reported turn of the azimuth is not certified")


def _angle_on_sweep(angle: float, start: float, sweep: float) -> float:
    """Main's wrap of an azimuth to a chart's turn: a coordinate, not a decision (R4 A4, R.5).

    Values one whole turn apart are the same point. The 64-eps snap moves the value by at most
    ``64 eps max(1, |angle|, |start|, |sweep|)`` (coordinate rounding). The turn changes only at the
    cut ``start + sweep/2 + pi`` (a full turn: at the start), where both turns are equally far
    outside a partial patch: a symmetric tie whose turn is a coordinate convention (owner decision
    2026-12-09, option A; ``_certify_turn`` certifies the turn away from the cut and decides
    it exactly, or refuses, where the cut meets the patch). A full turn's seam has two coordinates of
    the same point; callers lift them along their curve (``periodic_coordinates``).

    Callers on the default route (reach on d3db2ac, 181 cylinder/cone test files, 2.35M calls), via
    ``Cylinder.local_uv`` / ``Cone.local_uv`` unless noted. Coordinate only: area integrand (axial v
    only) and area boundary values (``material_arrangement``), ``face_local_uv`` /
    ``face_support_local_uv`` coordinates, ``surface_capabilities.invert``, attachment remapping, member
    joints, strict audit projections. Certified elsewhere: patch membership (``angular_patch_contains``),
    ``MaterialDomain.contains`` / ``contains_loop`` (``AngularLoop``), full-turn ``MaterialDomain.uv``
    (``periodic_coordinates``). Decisions taken by the caller on these coordinates, owned by their
    slices (the tie at the cut included): A5 ``_rectangular_cylinder``, ``_child_support``,
    ``_coplanar_traces`` (``batch_intersections``); ``_float_cycle`` default branch and
    ``_cylinder_loop_admitted`` (``material_arrangement``); E4 ``_support_projection`` seed,
    ``_support_trim_loops``, ``qualified_curve_face`` (``curved_intersections``);
    ``predicates.patch_parameters`` (after ``angular_patch_contains``); ``intersections.line_cylinder``;
    ``volume_cut._strictly_inside``; ``_face_contact_residual``; ``material_pair`` query.
    """
    raw = float(angle - start)
    tolerance = 64.0 * np.finfo(float).eps * max(
        1.0, abs(float(angle)), abs(float(start)), abs(float(sweep))
    )
    if abs(raw) <= tolerance:
        return 0.0
    if sweep > 0.0:
        delta = float(raw % (2.0 * np.pi))
        if abs(delta - 2.0 * np.pi) <= tolerance:
            return 0.0
        # For a partial chart, preserve a small residual before its start
        # instead of wrapping it onto a distant, out-of-chart revolution.
        before = delta - 2.0 * np.pi
        return before if delta > sweep and -before < delta - sweep else delta
    delta = -float((-raw) % (2.0 * np.pi))
    if abs(delta + 2.0 * np.pi) <= tolerance:
        return 0.0
    before = delta + 2.0 * np.pi
    return before if delta < sweep and before < sweep - delta else delta


def closest_uv(
    surface: SurfaceProtocol,
    point: object,
    *,
    initial: tuple[float, float] = (0.5, 0.5),
    iterations: int = 30,
) -> tuple[float, float]:
    """Deterministic bounded Gauss-Newton closest-point parameters."""

    return _bounded_closest_uv(surface, point, initial, iterations, fixed_point=False)


def _bounded_closest_uv(surface, point, initial, iterations, *, fixed_point):
    """Allow an exact fixed-point exit only for a known repeatable evaluator."""
    target = _vector3(point, "point")
    start = np.asarray(initial, dtype=float).copy()
    u, v = float(start[0]), float(start[1])
    step = _CLOSEST_UV_STEP
    for _ in range(int(iterations)):
        current = surface.evaluate(u, v)
        # Bounded central differences; the same float operations as a
        # per-axis ``low``/``high`` array copy.
        low_u, high_u = max(0.0, u - step), min(1.0, u + step)
        low_v, high_v = max(0.0, v - step), min(1.0, v + step)
        du = (surface.evaluate(high_u, v) - surface.evaluate(low_u, v)) / (high_u - low_u)
        dv = (surface.evaluate(u, high_v) - surface.evaluate(u, low_v)) / (high_v - low_v)
        jacobian = np.column_stack((du, dv))
        delta, *_ = np.linalg.lstsq(jacobian, target - current, rcond=None)
        old_u, old_v = u, v
        u = _clamp01(u + float(delta[0]))
        v = _clamp01(v + float(delta[1]))
        if float(np.linalg.norm(delta)) <= 1.0e-12:
            break
        # A step pointing out of the box can be large even at a fixed
        # point. Identical input bits give the same five samples and step
        # on a pure patch. Equality alone would merge opposite signed zeros.
        if (fixed_point and u == old_u and v == old_v
                and math.copysign(1., u) == math.copysign(1., old_u)
                and math.copysign(1., v) == math.copysign(1., old_v)):
            break
    return u, v


_CLOSEST_UV_STEP = 1.0e-6


# Optional acceleration for the inspected NumPy implementation. The public
# least-squares function remains authoritative on every unsupported path.
_PUBLIC_LSTSQ = np.linalg.lstsq
try:
    from numpy.linalg import _linalg as _numpy_linalg
    _LSTSQ_GUFUNC = _numpy_linalg._umath_linalg.lstsq
    _LSTSQ_ERROR = _numpy_linalg._raise_linalgerror_lstsq
except (ImportError, AttributeError):
    _numpy_linalg = _LSTSQ_GUFUNC = _LSTSQ_ERROR = None


def _closest_uv_deltas(du, dv, residual):
    """Same float64 LAPACK calls as NumPy2.4.6 public lstsq, or fallback."""
    if (np.__version__ != '2.4.6' or np.linalg.lstsq is not _PUBLIC_LSTSQ
            or _numpy_linalg is None
            or getattr(getattr(_numpy_linalg, "_umath_linalg", None), "lstsq", None) is not _LSTSQ_GUFUNC
            or getattr(_numpy_linalg, '_raise_linalgerror_lstsq', None) is not _LSTSQ_ERROR
            or getattr(_LSTSQ_GUFUNC, 'signature', None)
                != '(m,n),(m,nrhs),()->(n,nrhs),(nrhs),(),(p)'
            or np.geterr() != {'divide': 'warn', 'over': 'warn',
                                  'under': 'ignore', 'invalid': 'warn'}
            or np.geterrcall() is not None):
        return None
    if any(type(a) is not np.ndarray or a.dtype != np.dtype('float64')
           or a.ndim != 2 or a.shape[1] != 3 or not np.all(np.isfinite(a))
           for a in (du, dv, residual)) or du.shape != dv.shape or du.shape != residual.shape:
        return None
    jacobian = np.stack((du, dv), axis=-1)
    try:
        with np.errstate(call=_LSTSQ_ERROR,
                         invalid='call', over='ignore', divide='ignore', under='ignore'):
            result = _LSTSQ_GUFUNC(jacobian, residual[:, :, None],
                                   np.finfo(float).eps*3, signature='ddd->ddid')[0]
        if result.shape != (len(du), 2, 1) or not np.all(np.isfinite(result)):
            return None
        return result[:, :, 0]
    except (np.linalg.LinAlgError, TypeError, ValueError, FloatingPointError):
        # Public calls reproduce their ordinary result/error and row ordering.
        return None


def _closest_uv_many(
    surface: RuledSurface | CoonsSurface,
    points: np.ndarray,
    *,
    iterations: int = 30,
    _evaluate=None,
    _batch_samples: bool = False,
) -> np.ndarray:
    """``closest_uv`` for many points on an explicit ruled or Coons surface.

    Row for row identical to the scalar function: surface evaluation is
    vectorized over the points still iterating, with the scalar evaluation's
    element-wise operation order, and each point keeps its own
    ``np.linalg.lstsq`` step, clamp and convergence test.
    """

    targets = np.asarray(points, dtype=float).reshape((-1, 3))
    evaluate = (lambda parameters: _evaluate_surface_many(surface, parameters)) if _evaluate is None else _evaluate
    uv = np.full((len(targets), 2), 0.5, dtype=float)
    active = np.arange(len(targets))
    step = _CLOSEST_UV_STEP
    for _ in range(int(iterations)):
        if not len(active):
            break
        params = uv[active]
        probes = []
        spans = []
        for axis in range(2):
            low = params.copy()
            high = params.copy()
            low[:, axis] = np.maximum(0.0, params[:, axis] - step)
            high[:, axis] = np.minimum(1.0, params[:, axis] + step)
            span = high[:, axis] - low[:, axis]
            probes.extend((high, low))
            spans.append(span)
        if _batch_samples:
            # These five point evaluations are independent. Coalescing only
            # their rows preserves every per-point operation and Newton step,
            # while the owner callback can share identical chain parameters.
            rows = len(params)
            samples = evaluate(np.concatenate((params, *probes), axis=0))
            current = samples[:rows]
            derivatives = [(samples[(1+2*axis)*rows:(2+2*axis)*rows]
                            - samples[(2+2*axis)*rows:(3+2*axis)*rows]) / spans[axis][:, None]
                           for axis in range(2)]
        else:
            current = evaluate(params)
            derivatives = [(evaluate(probes[2*axis])-evaluate(probes[2*axis+1]))
                           / spans[axis][:, None] for axis in range(2)]
        du, dv = derivatives
        residual = targets[active] - current
        deltas = _closest_uv_deltas(du, dv, residual) if _batch_samples else None
        still: list[int] = []
        for row, index in enumerate(active.tolist()):
            if deltas is None:
                jacobian = np.column_stack((du[row], dv[row]))
                delta, *_ = np.linalg.lstsq(jacobian, residual[row], rcond=None)
            else:
                delta = deltas[row]
            uv[index, 0] = _clamp01(float(uv[index, 0]) + float(delta[0]))
            uv[index, 1] = _clamp01(float(uv[index, 1]) + float(delta[1]))
            if float(np.linalg.norm(delta)) > 1.0e-12:
                still.append(index)
        active = np.asarray(still, dtype=int)
    return uv


def surface_normal(surface: SurfaceProtocol, u: float, v: float) -> np.ndarray:
    """Unit normal using exact built-in derivatives when available."""

    du, dv = _surface_derivatives_many(
        surface, np.asarray(((float(u), float(v)),), dtype=float)
    )
    return _unit(np.cross(du[0], dv[0]), "surface normal")
