// The regularized incomplete beta function, shared by the files that compute t-tests and exact
// binomial intervals. Private to src/.
#pragma once

#include <cmath>

namespace pulsatrix {

// The regularized incomplete beta function I_x(a, b), by its continued fraction (Lentz's method),
// as in Numerical Recipes' betai.
inline double IncompleteBeta(double a, double b, double x) {
    if (x <= 0) return 0;
    if (x >= 1) return 1;
    const double front = std::exp(std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) + a * std::log(x) + b * std::log1p(-x));
    // The fraction converges fast for x < (a + 1) / (a + b + 2); use the symmetry otherwise.
    if (x > (a + 1) / (a + b + 2)) return 1 - IncompleteBeta(b, a, 1 - x);
    constexpr double kTiny = 1e-300;
    double c = 1, d = 1 - (a + b) * x / (a + 1);
    if (std::fabs(d) < kTiny) d = kTiny;
    d = 1 / d;
    double f = d;
    for (int m = 1; m <= 300; ++m) {
        const double m2 = 2.0 * m;
        double num = m * (b - m) * x / ((a + m2 - 1) * (a + m2));
        d = 1 + num * d;
        d = std::fabs(d) < kTiny ? 1 / kTiny : 1 / d;
        c = 1 + num / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        f *= d * c;
        num = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1));
        d = 1 + num * d;
        d = std::fabs(d) < kTiny ? 1 / kTiny : 1 / d;
        c = 1 + num / c;
        if (std::fabs(c) < kTiny) c = kTiny;
        const double delta = d * c;
        f *= delta;
        if (std::fabs(delta - 1) < 1e-15) break;
    }
    return front * f / a;
}

}  // namespace pulsatrix
