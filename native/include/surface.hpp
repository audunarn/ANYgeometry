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
#include <cfloat>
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

// Uniform weights are 0.5 after the reference's power-of-two scaling.
inline double surface_weight(const SurfaceView& s, Py_ssize_t at) { return s.weights == nullptr ? 0.5 : s.weights[at]; }

// value * a * b without losing a representable result to the product a * b. A normal finite product is used as before (bitwise
// the old expression); a subnormal, zero or overflowing one is replaced by mantissas and a single power-of-two scaling, which
// keeps the sign of reversed axes. The final ldexp rounds once more only when the result itself is subnormal.
inline double surface_scaled2(double value, double a, double b) {
    const double product = a * b;
    if (std::isfinite(product) && std::fabs(product) >= DBL_MIN) {
        return value * product;
    }
    int exponent_a = 0, exponent_b = 0;
    const double mantissa_a = std::frexp(a, &exponent_a), mantissa_b = std::frexp(b, &exponent_b);
    return std::ldexp(value * (mantissa_a * mantissa_b), exponent_a + exponent_b);
}

// Scan one direction's value row. Strictly inside its knot span every active basis function is positive, so a zero or subnormal
// one has underflowed (suspect). ``lowest`` is the smallest non-zero magnitude (1 if none), to judge tensor products.
inline bool surface_scan_basis(const double* b, int count, bool interior, double& lowest) {
    bool suspect = false;
    lowest = 1.0;
    for (int i = 0; i < count; ++i) {
        const double a = std::fabs(b[i]);
        suspect = suspect || (interior && a < DBL_MIN);
        if (a > 0.0 && a < lowest) {
            lowest = a;
        }
    }
    return suspect;
}

// Rare fallback for order 0: local homogeneous de Boor (u, then v) on (w * P, w). Every step is a convex combination, so a
// large control is multiplied by the small factors one at a time instead of by an underflowed basis product. Both factors are
// distances to the bounding knots over the same width (not 1 - alpha), so a small left factor survives alpha rounding to one.
inline void surface_deboor_point(const SurfaceView& s, Py_ssize_t span_u, Py_ssize_t span_v, double u, double v, double* out) {
    const int p = s.p, q = s.q;
    const Py_ssize_t first_u = span_u - p, first_v = span_v - q;
    double column[kMaxDegree + 1][4];
    for (int j = 0; j <= q; ++j) {
        double d[kMaxDegree + 1][4];
        for (int i = 0; i <= p; ++i) {
            const Py_ssize_t at = (first_u + i) * s.nv + (first_v + j);
            const double w = surface_weight(s, at);
            for (int k = 0; k < 3; ++k) {
                d[i][k] = s.controls[3 * at + k] * w;
            }
            d[i][3] = w;
        }
        for (int r = 1; r <= p; ++r) {
            for (int i = p; i >= r; --i) {
                const Py_ssize_t left = first_u + i;
                const double lo = s.knots_u[left], hi = s.knots_u[left + p - r + 1], width = hi - lo;
                const double beta = (hi - u) / width, alpha = (u - lo) / width;
                for (int k = 0; k < 4; ++k) {
                    d[i][k] = beta * d[i - 1][k] + alpha * d[i][k];
                }
            }
        }
        for (int k = 0; k < 4; ++k) {
            column[j][k] = d[p][k];
        }
    }
    for (int r = 1; r <= q; ++r) {
        for (int j = q; j >= r; --j) {
            const Py_ssize_t left = first_v + j;
            const double lo = s.knots_v[left], hi = s.knots_v[left + q - r + 1], width = hi - lo;
            const double beta = (hi - v) / width, alpha = (v - lo) / width;
            for (int k = 0; k < 4; ++k) {
                column[j][k] = beta * column[j - 1][k] + alpha * column[j][k];
            }
        }
    }
    for (int k = 0; k < 3; ++k) {
        out[k] = column[q][k] / column[q][3];
    }
}

// One sample: out[k * 3 + d], k < (order + 1) (order 0: S; order 1: S_u, S_v; order 2: S_uu, S_uv, S_vv).
//
// Raw helper: assumes the public validation limits (finite controls, positive weights, valid clamped knots, parameter inside
// the chart). Ordinary samples keep the exact operation order of the reference formulas. A guarded rare path handles samples
// whose basis values or tensor products underflow while the controls are large: order 0 by de Boor, orders 1 and 2 by
// accumulating row-factored sums. A basis value that is itself zero or subnormal is not recovered by these paths.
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
    auto weight = [&](Py_ssize_t at) { return surface_weight(s, at); };

    double lowest_u = 1.0, lowest_v = 1.0;
    const bool interior_u = s.knots_u[span_u] < u && u < s.knots_u[span_u + 1];
    const bool interior_v = s.knots_v[span_v] < v && v < s.knots_v[span_v + 1];
    const bool suspect_u = surface_scan_basis(bu, wu_width, interior_u, lowest_u);
    const bool suspect_v = surface_scan_basis(bv, wv_width, interior_v, lowest_v);
    const bool guarded = suspect_u || suspect_v || lowest_u * lowest_v < DBL_MIN;

    if (order == 0 && guarded) {
        surface_deboor_point(s, span_u, span_v, u, v, out);
        return;
    }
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
    // Local weights and control differences D_ij = P_ij - P_00, stored row-major (i * wv_width + j).
    double local_weight[(kMaxDegree + 1) * (kMaxDegree + 1)];
    double delta[(kMaxDegree + 1) * (kMaxDegree + 1)][3], difference[(kMaxDegree + 1) * (kMaxDegree + 1)][3];
    for (int i = 0; i <= s.p; ++i) {
        for (int j = 0; j <= s.q; ++j) {
            const Py_ssize_t at = index(i, j);
            const double* point = s.controls + 3 * at;
            local_weight[i * wv_width + j] = weight(at);
            for (int d = 0; d < 3; ++d) {
                delta[i * wv_width + j][d] = point[d] - anchor[d];
            }
        }
    }
    // sum_ij N_i^(a) M_j^(b) w_ij. Ordinary samples: the reference's order, (N M) w. Guarded samples: row-factored.
    auto scalar_moment = [&](int a, int b) {
        double total = 0.0;
        for (int i = 0; i <= s.p; ++i) {
            if (guarded) {
                double inner = 0.0;
                for (int j = 0; j <= s.q; ++j) {
                    inner += bv[b * wv_width + j] * local_weight[i * wv_width + j];
                }
                total += bu[a * wu_width + i] * inner;
            } else {
                for (int j = 0; j <= s.q; ++j) {
                    total += bu[a * wu_width + i] * bv[b * wv_width + j] * local_weight[i * wv_width + j];
                }
            }
        }
        return total;
    };
    // sum_ij N_i^(a) M_j^(b) w_ij g_ij into result[3].
    auto vector_moment = [&](int a, int b, double (*g)[3], double* result) {
        result[0] = result[1] = result[2] = 0.0;
        for (int i = 0; i <= s.p; ++i) {
            if (guarded) {
                double inner[3] = {0.0, 0.0, 0.0};
                for (int j = 0; j <= s.q; ++j) {
                    const double wij = local_weight[i * wv_width + j];
                    for (int d = 0; d < 3; ++d) {
                        inner[d] += bv[b * wv_width + j] * (wij * g[i * wv_width + j][d]);
                    }
                }
                for (int d = 0; d < 3; ++d) {
                    result[d] += bu[a * wu_width + i] * inner[d];
                }
            } else {
                for (int j = 0; j <= s.q; ++j) {
                    const double c = bu[a * wu_width + i] * bv[b * wv_width + j] * local_weight[i * wv_width + j];
                    for (int d = 0; d < 3; ++d) {
                        result[d] += c * g[i * wv_width + j][d];
                    }
                }
            }
        }
    };

    const double w = scalar_moment(0, 0);
    const double w_u = order == 2 ? scalar_moment(1, 0) : 0.0, w_v = order == 2 ? scalar_moment(0, 1) : 0.0;
    double offset[3];
    vector_moment(0, 0, delta, offset);
    for (int d = 0; d < 3; ++d) {
        offset[d] /= w;
    }
    for (int k = 0; k < wu_width * wv_width; ++k) {
        for (int d = 0; d < 3; ++d) {
            difference[k][d] = delta[k][d] - offset[d];
        }
    }
    // m[0] = (1,0), m[1] = (0,1), m[2] = (2,0), m[3] = (1,1), m[4] = (0,2) moments of w D'.
    double m[5][3] = {};
    vector_moment(1, 0, difference, m[0]);
    vector_moment(0, 1, difference, m[1]);
    if (order == 2) {
        vector_moment(2, 0, difference, m[2]);
        vector_moment(1, 1, difference, m[3]);
        vector_moment(0, 2, difference, m[4]);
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
            out[d] = surface_scaled2(s_uu, scale_u, scale_u);
            out[3 + d] = surface_scaled2(s_uv, scale_u, scale_v);
            out[6 + d] = surface_scaled2(s_vv, scale_v, scale_v);
        }
    }
}

}  // namespace anygeometry_core
