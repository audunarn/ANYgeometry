// Batch classification against the kept boundary pieces of one trimmed cylinder or cone face.
//
// Mirrors ``WalkTree.holds`` / ``WalkTree._inside`` (anygeometry.r4_walk_tree) and the Python reference in
// anygeometry.reference.walk, comparison for comparison: no new predicate, no arithmetic on the data.
//
// Layout. ``offsets`` holds loops + 1 whole numbers (loop k owns rows offsets[k] .. offsets[k+1]); ``rows`` is a
// (count, 5 + 2 * copies) matrix of the pieces of every loop in preorder, children in the order the Python stack pops
// them: end (exclusive end of the subtree, in rows), low, high, first height, last height, then (left, right) per
// chart copy (1 or 5 copies). A row with end == row + 1 has no kept halves. All topology (offsets, ends) is checked and
// copied into private integers before any output is written, so that the scan, which runs without the GIL, never uses
// a caller-owned double as an index. The scan only moves forward (to row + 1 or to end > row): it cannot hang.
#pragma once

#include "common.hpp"

#include <cmath>
#include <vector>

namespace anygeometry_core {

constexpr Py_ssize_t kWalkVisits = 1024;   // r4_walk_tree._VISITS: pieces entered per loop and query
constexpr Py_ssize_t kWalkLead = 5;        // end, low, high, first height, last height
constexpr int kWalkCopies = 5;             // chart copies of a full turn (a partial turn has one)

struct WalkShape {
    Py_ssize_t width = 0;
    int copies = 0;
    std::vector<Py_ssize_t> loops;         // offsets, loops + 1
    std::vector<Py_ssize_t> ends;          // exclusive end of the subtree of every row
};

inline bool walk_whole(double value, Py_ssize_t limit, Py_ssize_t* result) {
    if (!(value >= 0.0 && value <= static_cast<double>(limit))) {   // false for NaN
        return false;
    }
    const Py_ssize_t whole = static_cast<Py_ssize_t>(value);
    if (static_cast<double>(whole) != value) {
        return false;
    }
    *result = whole;
    return true;
}

// nullptr when the shapes and values are valid (shape is then filled), else the reason. May throw std::bad_alloc.
inline const char* walk_prepare(const double* offsets, Py_ssize_t offset_count, const double* rows, Py_ssize_t count,
                                Py_ssize_t width, WalkShape& shape) {
    if (width == kWalkLead + 2) {
        shape.copies = 1;
    } else if (width == kWalkLead + 2 * kWalkCopies) {
        shape.copies = kWalkCopies;
    } else {
        return "walk_classify: pieces need 7 (one chart copy) or 15 (five chart copies) columns";
    }
    shape.width = width;
    if (offset_count < 2) {
        return "walk_classify: loops needs at least one loop";
    }
    shape.loops.assign(static_cast<size_t>(offset_count), 0);
    for (Py_ssize_t k = 0; k < offset_count; ++k) {
        if (!walk_whole(offsets[k], count, &shape.loops[static_cast<size_t>(k)])
                || (k > 0 && shape.loops[static_cast<size_t>(k)] < shape.loops[static_cast<size_t>(k - 1)])) {
            return "walk_classify: loop offsets must be whole, non-decreasing and within the pieces";
        }
    }
    if (shape.loops.front() != 0 || shape.loops.back() != count) {
        return "walk_classify: loop offsets must start at 0 and end at the number of pieces";
    }
    for (Py_ssize_t i = 0; i < count; ++i) {
        const double* row = rows + i * width;
        if (std::isnan(row[1]) || std::isnan(row[2]) || !(row[1] <= row[2]) || !std::isfinite(row[3])
                || !std::isfinite(row[4])) {
            return "walk_classify: piece heights must be finite and its low/high ordered numbers";
        }
        for (int c = 0; c < shape.copies; ++c) {
            const double left = row[kWalkLead + 2 * c], right = row[kWalkLead + 2 * c + 1];
            if (std::isnan(left) || std::isnan(right) || !(left <= right)) {
                return "walk_classify: piece sides must be ordered numbers";
            }
        }
    }
    shape.ends.assign(static_cast<size_t>(count), 0);
    std::vector<Py_ssize_t> open;
    open.reserve(64);
    for (size_t k = 0; k + 1 < shape.loops.size(); ++k) {
        const Py_ssize_t begin = shape.loops[k], finish = shape.loops[k + 1];
        open.clear();
        for (Py_ssize_t i = begin; i < finish; ++i) {
            while (!open.empty() && open.back() <= i) {
                open.pop_back();
            }
            const Py_ssize_t limit = open.empty() ? finish : open.back();
            Py_ssize_t end = 0;
            if (!walk_whole(rows[i * width], count, &end) || end <= i || end > limit) {
                return "walk_classify: subtree ends must be whole, after their piece and nested";
            }
            shape.ends[static_cast<size_t>(i)] = end;
            if (end > i + 1) {
                open.push_back(end);
            }
        }
    }
    return nullptr;
}

// 1 inside, 0 outside, -1 unknown (not proved by the kept pieces). Allocation free; never throws.
inline int walk_point(const WalkShape& shape, const double* rows, double u, double v) {
    if (!(u >= 0.0 && u <= 1.0 && v >= 0.0 && v <= 1.0)) {
        return -1;
    }
    const Py_ssize_t width = shape.width;
    const int copies = shape.copies;
    for (size_t k = 0; k + 1 < shape.loops.size(); ++k) {
        const Py_ssize_t finish = shape.loops[k + 1];
        Py_ssize_t i = shape.loops[k], visits = 0;
        if (i == finish) {
            return -1;                      // a loop the walk does not answer for
        }
        bool odd[kWalkCopies] = {false, false, false, false, false};
        while (i < finish) {
            if (++visits > kWalkVisits) {
                return -1;
            }
            const double* row = rows + i * width;
            const Py_ssize_t end = shape.ends[static_cast<size_t>(i)];
            if (v < row[1] || v > row[2]) {
                i = end;
                continue;
            }
            bool touching = false;       // not ``near``: a macro of the Windows headers
            for (int c = 0; c < copies; ++c) {
                touching = touching || (row[kWalkLead + 2 * c] <= u && u <= row[kWalkLead + 2 * c + 1]);
            }
            if (touching) {
                if (end == i + 1) {
                    return -1;              // it would have to be halved and has no kept halves
                }
                ++i;
                continue;
            }
            if ((row[3] > v) != (row[4] > v)) {
                for (int c = 0; c < copies; ++c) {
                    if (u < row[kWalkLead + 2 * c]) {
                        odd[c] = !odd[c];
                    }
                }
            }
            i = end;
        }
        int holding = 0;
        for (int c = 0; c < copies; ++c) {
            holding += odd[c] ? 1 : 0;
        }
        if (holding > 1) {
            return -1;
        }
        if ((holding == 1) == (k != 0)) {
            return 0;                       // outside the outer loop, or inside a hole
        }
    }
    return 1;
}

}  // namespace anygeometry_core
