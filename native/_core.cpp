// anygeometry._core (native/_core.cpp): optional compiled kernels (stable ABI, C++17).
//
// Every exported kernel has a pure-Python reference with the same signature in
// anygeometry.reference; anygeometry.backend selects one of the two at import
// and the differential tests compare them. Kernels take C-contiguous float64
// buffers and write into caller-allocated outputs; they return None or raise.
#include "common.hpp"
#include "bspline.hpp"
#include "cover.hpp"
#include "surface.hpp"
#include "walk.hpp"

#include <algorithm>
#include <cmath>
#include <new>
#include <vector>

namespace {

using anygeometry_core::DoubleBuffer;

// plane_evaluate(frame, uv, out): out[i] = origin + u_i * u_vector + v_i * v_vector.
// ``frame`` holds origin, u_vector and v_vector (9 doubles); ``uv`` is (n, 2);
// ``out`` is (n, 3). Same operation order as the reference.
PyObject* plane_evaluate(PyObject*, PyObject* args) {
    PyObject *frame_object, *uv_object, *out_object;
    if (!PyArg_ParseTuple(args, "OOO", &frame_object, &uv_object, &out_object)) {
        return nullptr;
    }
    DoubleBuffer frame, uv, out;
    if (!frame.acquire(frame_object, false, "frame") || !uv.acquire(uv_object, false, "uv")
            || !out.acquire(out_object, true, "out")) {
        return nullptr;
    }
    if (frame.size() != 9 || uv.size() % 2 != 0 || out.size() != uv.size() / 2 * 3) {
        PyErr_SetString(PyExc_ValueError, "plane_evaluate: inconsistent buffer sizes");
        return nullptr;
    }
    const double* f = frame.data();
    const double* p = uv.data();
    double* o = out.mutable_data();
    const Py_ssize_t count = uv.size() / 2;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < count; ++i) {
        const double u = p[2 * i], v = p[2 * i + 1];
        for (int k = 0; k < 3; ++k) {
            o[3 * i + k] = (f[k] + u * f[3 + k]) + v * f[6 + k];
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// bspline_evaluate(degree, knots, controls, weights, t, order, out): curve points
// and derivatives (reference.bspline.bspline_evaluate). ``controls`` is (n, dim)
// with dim <= 4, ``weights`` is (n,) or empty, ``out`` is (m, order+1, dim).
PyObject* bspline_evaluate(PyObject*, PyObject* args) {
    int degree, order;
    PyObject *knots_object, *controls_object, *weights_object, *t_object, *out_object;
    if (!PyArg_ParseTuple(args, "iOOOOiO", &degree, &knots_object, &controls_object, &weights_object, &t_object,
                          &order, &out_object)) {
        return nullptr;
    }
    DoubleBuffer knots, controls, weights, t, out;
    if (!knots.acquire(knots_object, false, "knots") || !controls.acquire(controls_object, false, "controls")
            || !weights.acquire(weights_object, false, "weights") || !t.acquire(t_object, false, "t")
            || !out.acquire(out_object, true, "out")) {
        return nullptr;
    }
    using namespace anygeometry_core;
    if (degree < 1 || degree > kMaxDegree || order < 0 || order > kMaxOrder || controls.ndim() != 2) {
        PyErr_SetString(PyExc_ValueError, "bspline_evaluate: unsupported degree, order or control shape");
        return nullptr;
    }
    const Py_ssize_t count = controls.extent(0), dim = controls.extent(1), m = t.size();
    if (dim < 1 || dim > kMaxDimension || count < degree + 1 || knots.size() != count + degree + 1
            || (weights.size() != 0 && weights.size() != count) || out.size() != m * (order + 1) * dim) {
        PyErr_SetString(PyExc_ValueError, "bspline_evaluate: inconsistent buffer sizes");
        return nullptr;
    }
    const double* k = knots.data();
    const double lower = k[degree], upper = k[count];
    for (Py_ssize_t i = 0; i < m; ++i) {
        const double value = t.data()[i];
        if (!(value >= lower && value <= upper)) {
            PyErr_SetString(PyExc_ValueError, "bspline_evaluate: parameter outside the knot domain");
            return nullptr;
        }
    }
    const double* w = weights.size() == 0 ? nullptr : weights.data();
    double* o = out.mutable_data();
    const int d = static_cast<int>(dim);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < m; ++i) {
        evaluate_point(degree, k, count, controls.data(), d, w, t.data()[i], order, o + i * (order + 1) * dim);
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

bool shares_memory(const DoubleBuffer& a, const DoubleBuffer& b) {
    if (a.view.len == 0 || b.view.len == 0) {
        return false;
    }
    const auto first = reinterpret_cast<std::uintptr_t>(a.view.buf), second = reinterpret_cast<std::uintptr_t>(b.view.buf);
    return first < second + static_cast<std::uintptr_t>(b.view.len) && second < first + static_cast<std::uintptr_t>(a.view.len);
}

// walk_classify(loops, pieces, uv, out): out[i] is 1.0 (inside the material), 0.0 (outside) or -1.0 (not proved by
// the kept pieces) for the query uv[i] (reference.walk.walk_classify; layout in include/walk.hpp). Everything is
// validated, and the topology copied, before ``out`` is written.
PyObject* walk_classify(PyObject*, PyObject* args) {
    PyObject *loops_object, *pieces_object, *uv_object, *out_object;
    if (!PyArg_ParseTuple(args, "OOOO", &loops_object, &pieces_object, &uv_object, &out_object)) {
        return nullptr;
    }
    DoubleBuffer loops, pieces, uv, out;
    if (!loops.acquire(loops_object, false, "loops") || !pieces.acquire(pieces_object, false, "pieces")
            || !uv.acquire(uv_object, false, "uv") || !out.acquire(out_object, true, "out")) {
        return nullptr;
    }
    if (loops.ndim() != 1 || pieces.ndim() != 2 || uv.ndim() != 2 || uv.extent(1) != 2 || out.ndim() != 1
            || out.extent(0) != uv.extent(0)) {
        PyErr_SetString(PyExc_ValueError, "walk_classify: inconsistent buffer shapes");
        return nullptr;
    }
    if (shares_memory(out, loops) || shares_memory(out, pieces) || shares_memory(out, uv)) {
        PyErr_SetString(PyExc_ValueError, "walk_classify: out must not overlap an input");
        return nullptr;
    }
    anygeometry_core::WalkShape shape;
    const char* problem = nullptr;
    try {
        problem = anygeometry_core::walk_prepare(loops.data(), loops.size(), pieces.data(), pieces.extent(0),
                                                 pieces.extent(1), shape);
    } catch (...) {
        return PyErr_NoMemory();
    }
    if (problem != nullptr) {
        PyErr_SetString(PyExc_ValueError, problem);
        return nullptr;
    }
    const double* rows = pieces.data();
    const double* p = uv.data();
    double* o = out.mutable_data();
    const Py_ssize_t count = uv.extent(0);
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < count; ++i) {
        o[i] = static_cast<double>(anygeometry_core::walk_point(shape, rows, p[2 * i], p[2 * i + 1]));
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// cover_count(rows, queries, out): out[i] is the number of chart copies that hold the query queries[i] over the kept rows,
// or -1.0 when a row is met or the query is not an ordered box of numbers (reference.cover.cover_count; layout in
// include/cover.hpp). ``queries`` is (n, 4) boxes or (n, 2) points. Everything is validated before ``out`` is written.
PyObject* cover_count(PyObject*, PyObject* args) {
    PyObject *rows_object, *queries_object, *out_object;
    if (!PyArg_ParseTuple(args, "OOO", &rows_object, &queries_object, &out_object)) {
        return nullptr;
    }
    DoubleBuffer rows, queries, out;
    if (!rows.acquire(rows_object, false, "rows") || !queries.acquire(queries_object, false, "queries")
            || !out.acquire(out_object, true, "out")) {
        return nullptr;
    }
    if (rows.ndim() != 3 || rows.extent(2) != anygeometry_core::kCoverColumns || queries.ndim() != 2
            || (queries.extent(1) != 2 && queries.extent(1) != 4) || out.ndim() != 1
            || out.extent(0) != queries.extent(0)) {
        PyErr_SetString(PyExc_ValueError, "cover_count: inconsistent buffer shapes");
        return nullptr;
    }
    if (shares_memory(out, rows) || shares_memory(out, queries)) {
        PyErr_SetString(PyExc_ValueError, "cover_count: out must not overlap an input");
        return nullptr;
    }
    const Py_ssize_t copies = rows.extent(0), per = rows.extent(1), width = queries.extent(1), count = queries.extent(0);
    const char* problem = anygeometry_core::cover_prepare(rows.data(), copies * per);
    if (problem != nullptr) {
        PyErr_SetString(PyExc_ValueError, problem);
        return nullptr;
    }
    const double* r = rows.data();
    const double* q = queries.data();
    double* o = out.mutable_data();
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < count; ++i) {
        const double* box = q + i * width;
        o[i] = static_cast<double>(width == 4
            ? anygeometry_core::cover_query(r, copies, per, box[0], box[1], box[2], box[3])
            : anygeometry_core::cover_query(r, copies, per, box[0], box[0], box[1], box[1]));
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// bspline_surface_evaluate(degree_u, degree_v, knots_u, knots_v, controls, weights, uv, ranges, order, out): surface points
// (order 0) or chart derivatives (order 1: S_u, S_v; order 2: S_uu, S_uv, S_vv) at the mapped parameters uv[i]
// (reference.surface.bspline_surface_evaluate; formulas in include/surface.hpp). ``controls`` is (nu, nv, 3), ``weights``
// is (nu, nv) positive (scaled by the caller) or empty, ``ranges`` is (u0, u1, v0, v1) of the chart, ``out`` is
// (m, order + 1, 3). Everything is validated and every result computed in private storage before ``out`` is written.
PyObject* bspline_surface_evaluate(PyObject*, PyObject* args) {
    int degree_u, degree_v, order;
    PyObject *knots_u_object, *knots_v_object, *controls_object, *weights_object, *uv_object, *ranges_object, *out_object;
    if (!PyArg_ParseTuple(args, "iiOOOOOOiO", &degree_u, &degree_v, &knots_u_object, &knots_v_object, &controls_object,
                          &weights_object, &uv_object, &ranges_object, &order, &out_object)) {
        return nullptr;
    }
    DoubleBuffer knots_u, knots_v, controls, weights, uv, ranges, out;
    if (!knots_u.acquire(knots_u_object, false, "knots_u") || !knots_v.acquire(knots_v_object, false, "knots_v")
            || !controls.acquire(controls_object, false, "controls") || !weights.acquire(weights_object, false, "weights")
            || !uv.acquire(uv_object, false, "uv") || !ranges.acquire(ranges_object, false, "ranges")
            || !out.acquire(out_object, true, "out")) {
        return nullptr;
    }
    using namespace anygeometry_core;
    if (degree_u < 1 || degree_u > kMaxDegree || degree_v < 1 || degree_v > kMaxDegree || order < 0 || order > kMaxOrder) {
        PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: unsupported degree or order");
        return nullptr;
    }
    if (controls.ndim() != 3 || controls.extent(2) != kSurfaceDimension || knots_u.ndim() != 1 || knots_v.ndim() != 1
            || uv.ndim() != 2 || uv.extent(1) != 2 || ranges.ndim() != 1 || ranges.extent(0) != 4 || out.ndim() != 3) {
        PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: inconsistent buffer shapes");
        return nullptr;
    }
    const Py_ssize_t count_u = controls.extent(0), count_v = controls.extent(1), m = uv.extent(0);
    if (count_u < degree_u + 1 || count_v < degree_v + 1 || knots_u.size() != count_u + degree_u + 1
            || knots_v.size() != count_v + degree_v + 1 || out.extent(0) != m || out.extent(1) != order + 1
            || out.extent(2) != kSurfaceDimension
            || !((weights.ndim() == 1 && weights.extent(0) == 0)
                 || (weights.ndim() == 2 && weights.extent(0) == count_u && weights.extent(1) == count_v))) {
        PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: inconsistent buffer shapes");
        return nullptr;
    }
    for (const DoubleBuffer* input : {&knots_u, &knots_v, &controls, &weights, &uv, &ranges}) {
        if (shares_memory(out, *input)) {
            PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: out must not overlap an input");
            return nullptr;
        }
    }
    const char* problem = surface_check_knots(degree_u, knots_u.data(), count_u);
    if (problem == nullptr) {
        problem = surface_check_knots(degree_v, knots_v.data(), count_v);
    }
    if (problem != nullptr) {
        PyErr_Format(PyExc_ValueError, "bspline_surface_evaluate: %s", problem);
        return nullptr;
    }
    const double* k_u = knots_u.data();
    const double* k_v = knots_v.data();
    const double* r = ranges.data();
    const double lower_u = k_u[degree_u], upper_u = k_u[count_u], lower_v = k_v[degree_v], upper_v = k_v[count_v];
    if (!(r[0] >= lower_u && r[0] <= upper_u && r[1] >= lower_u && r[1] <= upper_u && r[2] >= lower_v && r[2] <= upper_v
          && r[3] >= lower_v && r[3] <= upper_v)) {
        PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: chart range outside the knot domain");
        return nullptr;
    }
    if (!(r[0] != r[1] && r[2] != r[3])) {
        PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: chart range must have distinct endpoints");
        return nullptr;
    }
    const double chart_lower_u = std::min(r[0], r[1]), chart_upper_u = std::max(r[0], r[1]);
    const double chart_lower_v = std::min(r[2], r[3]), chart_upper_v = std::max(r[2], r[3]);
    const double* p = uv.data();
    for (Py_ssize_t i = 0; i < m; ++i) {
        if (!(p[2 * i] >= chart_lower_u && p[2 * i] <= chart_upper_u && p[2 * i + 1] >= chart_lower_v
              && p[2 * i + 1] <= chart_upper_v)) {
            PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: parameter outside the chart range");
            return nullptr;
        }
    }
    const double* c = controls.data();
    for (Py_ssize_t i = 0; i < controls.size(); ++i) {
        if (!std::isfinite(c[i])) {
            PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: controls must be finite");
            return nullptr;
        }
    }
    const double* w = weights.size() == 0 ? nullptr : weights.data();
    for (Py_ssize_t i = 0; w != nullptr && i < weights.size(); ++i) {
        if (!(w[i] > 0.0 && std::isfinite(w[i]))) {
            PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: weights must be positive and finite");
            return nullptr;
        }
    }
    SurfaceView view{degree_u, degree_v, k_u, k_v, count_u, count_v, controls.data(), w,
                     std::max(r[0], r[1]), std::max(r[2], r[3]), r[1] - r[0], r[3] - r[2]};
    const Py_ssize_t width = (order + 1) * kSurfaceDimension;
    std::vector<double> scratch;
    try {
        scratch.resize(static_cast<std::size_t>(m * width));
    } catch (...) {
        return PyErr_NoMemory();
    }
    double* s = scratch.data();
    bool finite = true;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < m; ++i) {
        surface_sample(view, p[2 * i], p[2 * i + 1], order, s + i * width);
    }
    for (Py_ssize_t i = 0; i < m * width; ++i) {
        if (!std::isfinite(s[i])) {
            finite = false;
            break;
        }
    }
    Py_END_ALLOW_THREADS
    if (!finite) {
        PyErr_SetString(PyExc_ValueError, "bspline_surface_evaluate: result is not representable in float64");
        return nullptr;
    }
    if (m > 0) {
        std::memcpy(out.mutable_data(), s, static_cast<std::size_t>(m * width) * sizeof(double));
    }
    Py_RETURN_NONE;
}

// build_info() -> dict describing how this module was compiled.
PyObject* build_info(PyObject*, PyObject*) {
#if defined(_MSC_VER)
    const char* compiler = "msvc";
    const long compiler_version = _MSC_VER;
#elif defined(__clang__)
    const char* compiler = "clang";
    const long compiler_version = __clang_major__;
#elif defined(__GNUC__)
    const char* compiler = "gcc";
    const long compiler_version = __GNUC__;
#else
    const char* compiler = "unknown";
    const long compiler_version = 0;
#endif
    return Py_BuildValue("{s:s,s:l,s:s,s:i,s:i}", "compiler", compiler, "compiler_version", compiler_version,
                         "abi", "abi3", "limited_api", static_cast<int>(Py_LIMITED_API),
                         "core_api", 1);
}

PyMethodDef methods[] = {
    {"plane_evaluate", plane_evaluate, METH_VARARGS, "Evaluate plane points for (n, 2) parameters."},
    {"bspline_evaluate", bspline_evaluate, METH_VARARGS, "B-spline/NURBS curve points and derivatives."},
    {"walk_classify", walk_classify, METH_VARARGS, "Tri-state classification against kept walk pieces."},
    {"cover_count", cover_count, METH_VARARGS, "Count of chart copies that hold a query over kept cover rows."},
    {"bspline_surface_evaluate", bspline_surface_evaluate, METH_VARARGS,
     "Tensor-product B-spline/NURBS surface points and chart derivatives."},
    {"build_info", build_info, METH_NOARGS, "How this module was compiled."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_core", "Optional compiled kernels for ANYgeometry.", -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&module); }
