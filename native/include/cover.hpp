// Count of chart copies that hold a query over the kept boundary rows of one full-turn cylinder face.
//
// Mirrors ``LoopCover.count`` (anygeometry.r4_loop_cover) and the Python reference in anygeometry.reference.cover,
// comparison for comparison: no new predicate, no arithmetic on the data.
//
// Layout. ``rows`` is a (copies, per, 6) array of the closed chain per chart copy: u low, u high, v low, v high, v at the
// start and v at the end of the piece (all copies hold the same ``per`` pieces). A query is a box (u low, u high, v low,
// v high), or a point (u, v) as a box of no area. The result of a query is the number of copies in which the rightward ray
// of the box crosses the rows an odd number of times, or -1 when the box meets a row (or is not an ordered box of numbers):
// the kept rows do not decide it. All rows are checked before anything is written, so that the scan, which runs without the
// GIL, compares only ordered numbers. The scan reads each row of each copy once and cannot hang.
#pragma once

#include "common.hpp"

#include <cmath>

namespace anygeometry_core {

constexpr Py_ssize_t kCoverColumns = 6;

// nullptr when the ``count`` rows are valid, else the reason.
inline const char* cover_prepare(const double* rows, Py_ssize_t count) {
    for (Py_ssize_t i = 0; i < count; ++i) {
        const double* row = rows + i * kCoverColumns;
        if (std::isnan(row[0]) || std::isnan(row[1]) || !(row[0] <= row[1]) || std::isnan(row[2]) || std::isnan(row[3])
                || !(row[2] <= row[3])) {
            return "cover_count: row bounds must be ordered numbers";
        }
        if (!std::isfinite(row[4]) || !std::isfinite(row[5])) {
            return "cover_count: row heights must be finite";
        }
    }
    return nullptr;
}

// The count of holding copies, or -1 (the box meets a row, or is not an ordered box of numbers).
// Allocation free; never throws.
inline Py_ssize_t cover_query(const double* rows, Py_ssize_t copies, Py_ssize_t per, double low_u, double high_u,
                              double low_v, double high_v) {
    if (!(low_u <= high_u && low_v <= high_v)) {        // false for NaN
        return -1;
    }
    if (per == 0) {
        return 0;
    }
    Py_ssize_t holding = 0;
    for (Py_ssize_t c = 0; c < copies; ++c) {
        bool odd = false;
        const double* row = rows + c * per * kCoverColumns;
        for (Py_ssize_t i = 0; i < per; ++i, row += kCoverColumns) {
            if (high_v < row[2] || low_v > row[3]) {
                continue;
            }
            if (high_u < row[0]) {
                odd = odd != ((row[4] > low_v) != (row[5] > low_v));
            } else if (!(low_u > row[1])) {
                return -1;                              // it meets the row
            }
        }
        holding += odd ? 1 : 0;
    }
    return holding;
}

}  // namespace anygeometry_core
