// Tensor-product B-spline / NURBS surface evaluation with first and second chart derivatives.
//
// Mirrors anygeometry/reference/surface.py (the formulas of NurbsSurface.evaluate_many, derivatives_many and
// second_derivatives_many). Order 0 is the homogeneous quotient with the right-hand span of every parameter. Orders 1 and 2
// use the inward span at the upper end of the chart and a frame anchored at the first active control P_00:
//   D_ij = P_ij - P_00, E = sum N_i M_j w_ij D_ij / w, D'_ij = D_ij - E,
//   S_u = sum N'_i M_j w_ij D'_ij / w, S_v = sum N_i M'_j w_ij D'_ij / w,
//   S_uu = (sum N''_i M_j w D' - 2 w_u S_u) / w, S_uv = (sum N'_i M'_j w D' - w_u S_v - w_v S_u) / w,
//   S_vv = (sum N_i M''_j w D' - 2 w_v S_v) / w,
// then multiplied by the signed chart scales. No (m, p, q) array is built: one point at a time on the stack.
#pragma once

#include "bspline.hpp"

#include <algorithm>
#include <cmath>

namespace anygeometry_core {

// Output columns are 3-D points. Out layout per sample: (order + 1) rows of 3 doubles.
constexpr int kSurfaceDimension = 3;

// nullptr when ``knots`` (count controls, degree p) is finite, non-decreasing, clamped with end multiplicity exactly
// p + 1 and interior multiplicity at most p; otherwise a message.
inline const char* surface_check_knots(int p, const double* knots, Py_ssize_t count) {
    const Py_ssize_t size = count + p + 1;
    for (Py_ssize_t i = 0; i < size; ++i) {
        if (!std::isfinite(knots[i])) {
            return "knots must be finite";
        }
        if (i > 0 && knots[i] < knots[i - 1]) {
            return "knots must be non-decreasing";
        }
    }
    for (int i = 0; i <= p; ++i) {
        if (knots[i] != knots[p] || knots[count + i] != knots[count]) {
            return "knots must be clamped: each end value repeated degree + 1 times";
        }
    }
    if (!(knots[p] < knots[count]) || knots[p + 1] == knots[p] || knots[count - 1] == knots[count]) {
        return "knots must be clamped with a non-empty domain and end multiplicity degree + 1";
    }
    Py_ssize_t run = 1;
    for (Py_ssize_t i = p + 2; i < count; ++i) {
        run = knots[i] == knots[i - 1] ? run + 1 : 1;
        if (run > p) {
            return "interior knot multiplicity must not exceed the degree";
        }
    }
    return nullptr;
}

// Knot span for one parameter. ``inward`` selects, at the upper end of the chart (s == top) on a knot, the span to the left.
inline Py_ssize_t surface_span(int degree, const double* knots, Py_ssize_t count, double s, double top, bool inward) {
    Py_ssize_t span = find_span(degree, knots, count, s);
    if (inward && s == top && knots[span] == s) {
        const double* end = knots + count + degree + 1;
        const Py_ssize_t left = (std::lower_bound(knots, end, s) - knots) - 1;
        span = std::max(left, static_cast<Py_ssize_t>(degree));
    }
    return span;
}

struct SurfaceView {
    int p, q;
    const double *knots_u, *knots_v;
    Py_ssize_t nu, nv;
    const double* controls;   // (nu, nv, 3)
    const double* weights;    // (nu, nv) positive, or nullptr for uniform weights
    double top_u, top_v, scale_u, scale_v;
};

// One sample: out[k * 3 + d], k < (order + 1) (order 0: S; order 1: S_u, S_v; order 2: S_uu, S_uv, S_vv).
inline void surface_sample(const SurfaceView& s, double u, double v, int order, double* out) {
    const bool inward = order > 0;
    const Py_ssize_t span_u = surface_span(s.p, s.knots_u, s.nu, u, s.top_u, inward);
    const Py_ssize_t span_v = surface_span(s.q, s.knots_v, s.nv, v, s.top_v, inward);
    double bu[(kMaxOrder + 1) * (kMaxDegree + 1)], bv[(kMaxOrder + 1) * (kMaxDegree + 1)];
    basis_derivatives(s.p, s.knots_u, span_u, u, order, bu);
    basis_derivatives(s.q, s.knots_v, span_v, v, order, bv);
    const int wu_width = s.p + 1, wv_width = s.q + 1;
    const Py_ssize_t first_u = span_u - s.p, first_v = span_v - s.q;
    auto index = [&](int i, int j) { return (first_u + i) * s.nv + (first_v + j); };
    // Uniform weights are 0.5 after the reference's power-of-two scaling.
    auto weight = [&](Py_ssize_t at) { return s.weights == nullptr ? 0.5 : s.weights[at]; };

    if (order == 0) {
        double sum[3] = {0.0, 0.0, 0.0}, total = 0.0;
        for (int i = 0; i <= s.p; ++i) {
            for (int j = 0; j <= s.q; ++j) {
                const Py_ssize_t at = index(i, j);
                const double w = weight(at), c = bu[i] * bv[j];
                const double* point = s.controls + 3 * at;
                total += c * w;
                for (int d = 0; d < 3; ++d) {
                    sum[d] += c * (point[d] * w);
                }
            }
        }
        for (int d = 0; d < 3; ++d) {
            out[d] = sum[d] / total;
        }
        return;
    }

    const double* anchor = s.controls + 3 * index(0, 0);
    // Basis rows: bu[a * wu_width + i] is the a-th derivative of the i-th active basis function in u.
    double w = 0.0, w_u = 0.0, w_v = 0.0, offset[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i <= s.p; ++i) {
        for (int j = 0; j <= s.q; ++j) {
            const Py_ssize_t at = index(i, j);
            const double wij = weight(at);
            w += bu[i] * bv[j] * wij;
            if (order == 2) {
                w_u += bu[wu_width + i] * bv[j] * wij;
                w_v += bu[i] * bv[wv_width + j] * wij;
            }
            const double* point = s.controls + 3 * at;
            for (int d = 0; d < 3; ++d) {
                offset[d] += bu[i] * bv[j] * wij * (point[d] - anchor[d]);
            }
        }
    }
    for (int d = 0; d < 3; ++d) {
        offset[d] /= w;
    }
    // m[0] = (1,0), m[1] = (0,1), m[2] = (2,0), m[3] = (1,1), m[4] = (0,2) moments of w D'.
    double m[5][3] = {};
    for (int i = 0; i <= s.p; ++i) {
        for (int j = 0; j <= s.q; ++j) {
            const Py_ssize_t at = index(i, j);
            const double wij = weight(at);
            const double* point = s.controls + 3 * at;
            double difference[3];
            for (int d = 0; d < 3; ++d) {
                difference[d] = (point[d] - anchor[d]) - offset[d];
            }
            const double c10 = bu[wu_width + i] * bv[j] * wij, c01 = bu[i] * bv[wv_width + j] * wij;
            for (int d = 0; d < 3; ++d) {
                m[0][d] += c10 * difference[d];
                m[1][d] += c01 * difference[d];
            }
            if (order == 2) {
                const double c20 = bu[2 * wu_width + i] * bv[j] * wij;
                const double c11 = bu[wu_width + i] * bv[wv_width + j] * wij;
                const double c02 = bu[i] * bv[2 * wv_width + j] * wij;
                for (int d = 0; d < 3; ++d) {
                    m[2][d] += c20 * difference[d];
                    m[3][d] += c11 * difference[d];
                    m[4][d] += c02 * difference[d];
                }
            }
        }
    }
    const double scale_u = s.scale_u, scale_v = s.scale_v;
    for (int d = 0; d < 3; ++d) {
        const double s_u = m[0][d] / w, s_v = m[1][d] / w;
        if (order == 1) {
            out[d] = s_u * scale_u;
            out[3 + d] = s_v * scale_v;
        } else {
            const double s_uu = (m[2][d] - 2.0 * w_u * s_u) / w;
            const double s_uv = (m[3][d] - w_u * s_v - w_v * s_u) / w;
            const double s_vv = (m[4][d] - 2.0 * w_v * s_v) / w;
            out[d] = s_uu * (scale_u * scale_u);
            out[3 + d] = s_uv * (scale_u * scale_v);
            out[6 + d] = s_vv * (scale_v * scale_v);
        }
    }
}

}  // namespace anygeometry_core
