// anygeometry._core (native/_core.cpp): optional compiled kernels (stable ABI, C++17).
//
// Every exported kernel has a pure-Python reference with the same signature in
// anygeometry.reference; anygeometry.backend selects one of the two at import
// and the differential tests compare them. Kernels take C-contiguous float64
// buffers and write into caller-allocated outputs; they return None or raise.
#include "common.hpp"
#include "bspline.hpp"
#include "cover.hpp"
#include "walk.hpp"

#include <cmath>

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
    {"build_info", build_info, METH_NOARGS, "How this module was compiled."},
    {nullptr, nullptr, 0, nullptr},
};

PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "_core", "Optional compiled kernels for ANYgeometry.", -1, methods,
    nullptr, nullptr, nullptr, nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__core(void) { return PyModule_Create(&module); }
