// Wilson's score interval for a binomial proportion, shared by PerSliceError() (KS-3) and the QUAL
// statistics (QUAL-1). Private to src/.
#pragma once

#include <algorithm>
#include <cmath>
#include <utility>

namespace pulsatrix {

// Wilson's score interval (Wilson, 1927) for an observed rate over n trials, with z the normal
// quantile of the level (1.96 for 95%, two-sided). Unlike the normal (Wald) interval, it stays
// inside [0, 1] and doesn't collapse to a point when the rate is 0 or 1.
inline std::pair<double, double> WilsonScoreInterval(double rate, double n, double z) {
    const double centre = (rate + z * z / (2 * n)) / (1 + z * z / n);
    const double half = z / (1 + z * z / n) * std::sqrt(rate * (1 - rate) / n + z * z / (4 * n * n));
    return {std::max(0.0, centre - half), std::min(1.0, centre + half)};
}

}  // namespace pulsatrix
