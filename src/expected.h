#pragma once
#include "scene.h"

#include <cmath>
#include <functional>

// The right answer for ray number i, worked out here on the CPU by testing every triangle.
// Ray i starts at (x,y,-1) and goes forward.
static bool expected(int i, const float *shift, float *t, float *u, float *v, int *which, float *det_at = nullptr,
                     const std::function<bool(int, double)> &counts = nullptr) {
    // Moving the whole scene is the same as moving the ray the other way.
    const double o[3] = {(i % 16 + 0.37f) / 8.0f - 1.0f - shift[0],
                         (i / 16 + 0.53f) / 8.0f - 1.0f - shift[1], -1.0 - shift[2]};
    bool hit = false;
    double best = 100.0;
    int number = -1;
    for (const auto &tri : kScene) {
        number++;
        // The test places its objects so that the scene is mirrored (x is negated).
        const double ax = -tri[0], ay = tri[1], az = tri[2];
        const double e1x = -tri[3] - ax, e1y = tri[4] - ay, e1z = tri[5] - az;
        const double e2x = -tri[6] - ax, e2y = tri[7] - ay, e2z = tri[8] - az;
        const double det = e1y * e2x - e1x * e2y;
        if (std::fabs(det) < 1e-12) continue;
        const double sx = o[0] - ax, sy = o[1] - ay, sz = o[2] - az;
        const double bu = (sy * e2x - sx * e2y) / det;
        const double qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const double bv = qz / det;
        const double d = (e2x * qx + e2y * qy + e2z * qz) / det;
        if (bu < 0 || bv < 0 || bu + bv > 1 || d < 0.001 || d > best) continue;
        if (counts && !counts(number, det)) continue;
        best = d;
        *t = (float)d;
        *u = (float)bu;
        *v = (float)bv;
        hit = true;
        *which = number;
        if (det_at) *det_at = (float)det;
    }
    return hit;
}
