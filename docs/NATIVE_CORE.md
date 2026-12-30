# Optional compiled core

The optional C++17 extension `anygeometry._core` uses the CPython stable ABI.
It provides five batch kernels. Each has a Python reference with the same
signature in `anygeometry.reference`.

| Kernel | Operation |
| --- | --- |
| `plane_evaluate` | Evaluate plane points from UV coordinates |
| `bspline_evaluate` | Evaluate B-spline and NURBS curve points and derivatives |
| `bspline_surface_evaluate` | Evaluate tensor-product B-spline and NURBS surface points and chart derivatives |
| `walk_classify` | Classify projected points using previously certified boundary pieces |
| `cover_count` | Count the chart copies that hold a query over the kept boundary rows of a full-turn cylinder face |

See the [expansion plan](NATIVE_CORE_EXPANSION.md) for proposed next steps.
The optional Windows planning helpers have separate build flags in `setup.py`.

## Classifying projections onto trimmed cylinders and cones

`walk_classify(loops, pieces, uv, out)` in `native/include/walk.hpp` reads the
boundary pieces of one face in a snapshot from `WalkTree.snapshot()`.
The kernel compares existing bounds, leaving the construction of geometric
proofs to Python. Its reference is `anygeometry.reference.walk`.

| Buffer | Float64 layout |
| --- | --- |
| `loops` | One offset per loop followed by the total row count. Loop k owns rows `loops[k]:loops[k + 1]`. |
| `pieces` | One row per piece in stack-pop order. The columns give the exclusive subtree end, lower and upper bounds in v, first and last station heights, then the left and right bounds in u for each chart copy. There are 7 columns for one copy and 15 for five. |
| `uv` | One pair of chart coordinates per query. |
| `out` | One code per query. Inside is 1, outside is 0 and unresolved is -1. |

The kernel checks the buffer layouts, output overlap, integral offsets,
subtree nesting, ordered bounds and finite station heights before writing.
Intervals may be unbounded. The kernel copies the validated offsets and subtree
ends into private storage before releasing the GIL. Callers must leave the
buffers unchanged until it returns.

`TreeUse.known` selects this path on the compiled backend for batches of at
least 16 points after a previous query has reached each loop of the face.
The cutoff is provisional. A different visit limit, a small batch or a cold
tree keeps the ordinary Python walk.

The kernel defers out-of-chart or unordered coordinates, missing pieces,
queries requiring further subdivision, multiple containing chart copies and
queries exceeding 1,024 visits in one loop. Python processes deferrals in
input order, preserving cache growth and any errors. An invalid code raises
`ValueError` before refinement. The build field `core_api = 1` identifies the interface
version. Older and current builds share that version. Check for individual
functions on the extension to determine availability. Older builds still
serve their existing kernels. Calling a missing kernel raises `ImportError` with
instructions to rebuild the extension or disable native dispatch.

The backend checks the selected classifier against the imported function
before dispatch. A changed binding raises `RuntimeError`. The planner retains
the Python B-spline reference namespace on both backends and verifies the
selected evaluator separately. The set of trusted runtime stores is unchanged.

## Counting chart copies over the boundary rows of a full-turn cylinder face

`cover_count(rows, queries, out)` in `native/include/cover.hpp` repeats
`LoopCover.count` (`anygeometry.r4_loop_cover`) over the rows that a cover
keeps. It compares stored binary64 numbers. Python still constructs the pads,
rounds the row and station bounds outwards, and checks that the cover can
answer the question. Its reference is `anygeometry.reference.cover`.

| Buffer | Float64 layout |
| --- | --- |
| `rows` | Shape `(copies, rows, 6)` with `u low, u high, v low, v high, v at start, v at end` per piece of each closed chain. |
| `queries` | `(n, 4)` boxes `u low, u high, v low, v high`, or `(n, 2)` points, which are boxes of no area. |
| `out` | The count of chart copies holding each query, or -1 for contact, unordered bounds or NaN. |

If a query overlaps a row in both directions, including equality, the count
is unresolved across all copies. `LoopCover.count` returns `None`. Python
can still check an edge witness or ask the walk. When the count is definite,
each copy with odd ray-crossing parity contributes one. Before it writes,
the kernel checks shapes, output overlap, ordered row bounds and finite
heights. The scan runs without the GIL on the borrowed buffers.
Callers must leave the buffers unchanged until it returns.

Two callers use the compiled kernel.

- `StationCover` calls `LoopCover.count` to confirm the first walk and then
  check intersection stations. The first use packs immutable rows into
  `LoopCover.packed` as bytes. The field is excluded from construction,
  comparison and display. A cover created with `dataclasses.replace` packs
  again. Mutable, irregular or unsupported rows and non-binary64 queries
  such as exact fractions retain the Python scan without conversion.
- `CoverUse.all_inside(uv)` checks whether every projected point is inside.
  A proved cover with at least 16 points (provisional) in an aligned,
  C-contiguous binary64 `(n, 2)` array succeeds when every code is 1.
  Cold or unproved covers, small batches and the Python backend keep the
  original point-by-point checks and their side effects.

An invalid code raises `ValueError`. An older extension without the kernel
still serves the others. Using `cover_count` raises `ImportError` with
instructions to rebuild or to disable native dispatch, and a changed binding
raises `RuntimeError`, as for `walk_classify`.

## Evaluating NURBS surfaces in batches

The public methods `NurbsSurface.evaluate_many`, `derivatives_many` and
`second_derivatives_many` use `backend.bspline_surface`. On a native install,
batches of two or more samples call `bspline_surface_evaluate` in
`native/include/surface.hpp`. Single samples, empty batches and Python-only
installs use `anygeometry.reference.surface`. A changed binding raises
`RuntimeError`. A missing kernel on an older extension raises `ImportError`
when a batch needs it.

The raw signature is
`bspline_surface_evaluate(degree_u, degree_v, knots_u, knots_v, controls, weights, uv, ranges, order, out)`.
The raw kernel accepts integer degrees 1–15. Public surfaces keep their
existing degree limit of 7 and validate the geometry before dispatch.

| Float64 buffer | Layout |
| --- | --- |
| `knots_u`, `knots_v` | Clamped, finite, non-decreasing vectors of length `n + degree + 1` with interior multiplicity at most the degree. |
| `controls` | Finite net of shape `(nu, nv, 3)`. |
| `weights` | Positive finite `(nu, nv)` array scaled by a power of two, or shape `(0,)` for a polynomial surface. |
| `uv` | Shape `(m, 2)` with parameters mapped into the chart ranges by `nurbs._map`. |
| `ranges` | Vector `(u0, u1, v0, v1)` with distinct endpoints on each axis inside the knot domain. Either range may be reversed. |
| `out` | Shape `(m, order + 1, 3)`. Order 0 returns points, order 1 returns `(S_u, S_v)` and order 2 returns `(S_uu, S_uv, S_vv)`. |

Positions use the right-hand span at an interior knot. Derivatives use the
left span at the larger end of each chart range and include the signed chart
scales. Subtracting the first active control before differentiation gives
exact zeros for constant nets and preserves derivatives under translations
that leave the stored control differences unchanged.

Very narrow charts can have representable second derivatives even when
the product of two chart scales rounds to zero. On a chart of width
2^-550, a second derivative of 2^501 in knot coordinates becomes 2^-599.
If the scale product is subnormal, zero or nonfinite, both kernels combine
the mantissas and apply the summed exponent separately.

Inside a knot span, all active basis values are positive. A zero or
subnormal value there, or a product of the smallest positive values in
the two directions below the normal range, triggers a per-sample fallback.
For positions, homogeneous de Boor interpolation computes both blend
weights directly from the distances to the knots. For derivatives,
row-by-row sums multiply the weighted control differences by one basis
factor at a time. These sums can still lose a term if an individual basis
value has already rounded to zero.

The accuracy bounds assume the public coordinate limits, knot span floor
and weight ratio up to 1e6. The raw kernel does not enforce those limits.
The ordinary Python path uses `einsum`, whose summation order can vary
across NumPy versions. The fallback uses elementwise operations.

The numerical loop runs without the GIL. Each sample reuses `find_span`
and `basis_derivatives` and reads the local controls directly. The kernel
checks for overlap and stages all results before writing to `out`. A
non-finite result raises `ValueError` and leaves the output untouched.
Callers must leave all buffers unchanged until the call returns.

See the [expansion plan](NATIVE_CORE_EXPANSION.md) for the component error
bounds used in development. `tests/test_nurbs_surface_exact.py` checks all
six outputs against exact rational interpolation.

## Backend selection and reporting

The backend is chosen once, when `anygeometry` is imported:

| Situation | Backend | `backend_info()["reason"]` |
|---|---|---|
| `ANYGEOMETRY_DISABLE_NATIVE=1` | python | `disabled by ANYGEOMETRY_DISABLE_NATIVE` |
| compiled module not installed | python | `compiled module not installed` |
| compiled module installed and importable | native | `compiled module loaded` |
| compiled module installed but not importable | – | the import of `anygeometry` fails |
| `ANYGEOMETRY_REQUIRE_NATIVE=1` and no native backend | – | the import of `anygeometry` fails |

`anygeometry.backend_info()` returns `{"backend", "reason", "module", "build"}`;
`build` describes the compiler and ABI of the loaded module. Documents and
results never record the backend. Kernels and references are compared by the
differential tests in `tests/test_native_backend.py` (bit identity where the
kernel performs the reference's operations in the same order; otherwise the
bound of owner decision D1).

## Building

Sources: `native/_core.cpp` and `native/include/*.hpp`, outside the package so
they never enter a wheel.

```powershell
$env:ANYGEOMETRY_BUILD_NATIVE = "1"          # opt in while the core is a scaffold
python -m pip wheel --no-deps -w dist .      # -> anygeometry-<v>-cp314-abi3-<platform>.whl
python setup.py build_ext --inplace          # development build next to the sources
```

Without `ANYGEOMETRY_BUILD_NATIVE=1` the build is pure Python
(`py3-none-any`), exactly as before. `ANYGEOMETRY_REQUIRE_NATIVE=1` builds the
extension and makes a failed compile an error; without it a failed compile
yields a pure-Python package.

Compiler settings: MSVC `/std:c++17 /O2 /fp:precise /fp:contract-`;
GCC/Clang `-std=c++17 -O2 -ffp-contract=off -fno-fast-math`. A fast-math build
is refused at compile time.

One `cp314-abi3` wheel per platform serves CPython 3.14 and newer
(`Py_LIMITED_API=0x030E0000`; the Windows planning helper keeps its qualified
`cp311-abi3` identity and `0x030B0000`). Free-threaded interpreters cannot
load abi3 modules and use the Python
references.

## Verification

- `tests/test_native_backend.py`: backend reporting, the environment switches
  in fresh interpreters, differential agreement, buffer validation.
- `tests/test_native_walk.py` compares the native classifier to its Python reference and checks projection against the uncached walk.
- `tests/test_native_cover.py` compares `cover_count` and its reference with `LoopCover.count` and an exact rational
  oracle, checks the refusals before writing, and compares warm projection and station questions with the walk.
- `tests/test_native_surface.py` compares `bspline_surface_evaluate` and its reference with analytic and rational values and with each
  other within the documented bounds, checks the refusals before writing, and checks that the public surface methods reach the kernel.
  It also checks a degree (2, 2) surface with controls near 2^500 on a chart of width 2^-550, forward and reversed, against exact
  rational values for all three orders, and that a batch equals its single samples bytewise.
- `tools/native_wheel_smoke.py --require-native | --expect-python`: run against
  an installed distribution outside the source tree.
- `.github/workflows/native-wheels.yml` (manual): abi3 wheels on Windows,
  Linux (manylinux and musllinux x86_64) and macOS (arm64 and x86_64), each
  wheel installed on Python 3.14, and a pure-Python sdist install. It
  does not publish; the release workflow is unchanged.

## Kernel input contract

The raw walk, cover and surface kernels and their Python references accept compatible
buffer exporters, including NumPy arrays and memoryviews. They borrow storage
without copying. Outputs must be writable and disjoint from inputs.

Kernels assume validated input and check their own buffers (float64,
C-contiguous, aligned, consistent sizes, parameters in the domain); offsets use
`Py_ssize_t`. The validating entry points in `anygeometry.backend` copy to
aligned storage and establish the mathematical contract first. For B-spline
curves (`bspline_curve`): degree 1-15, clamped knots (end multiplicity exactly
degree + 1, interior multiplicity at most the degree, non-empty spans longer
than 64 eps of the knot scale and than 2**-968), finite controls with nonzero
magnitudes in [2**-500, 2**500], positive finite weights with ratio at most 1e6
(owner decision) scaled by an exact power of two. A non-finite result is refused
with `ValueError`, never returned. Accuracy contract, tested against exact
rational evaluation: the k-th derivative is within
`1e3 * eps * R**(k+1) * C * (degree / h)**k` of the exact value (`C` largest control
magnitude, `R` weight ratio, `h` shortest span); errors are absolute relative
to the curve scale.

Open (architecture section 5.4): import-time probes of the effective
floating-point contraction and rounding mode are not implemented yet; the
compiler flags are set in `setup.py` only.
