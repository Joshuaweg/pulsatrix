#include "pulsatrix/qual/statistics.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

#include "../incomplete_beta.hpp"
#include "../normal_quantile.hpp"
#include "../portable_random.hpp"
#include "../wilson_interval.hpp"

namespace pulsatrix::qual {
namespace {

[[noreturn]] void Fail(const char* function, const std::string& message) {
    throw std::invalid_argument(std::string(function) + ": " + message);
}

void CheckUnit(const char* function, const char* name, double value) {
    if (!(value > 0.0 && value < 1.0)) Fail(function, std::string(name) + " must be in (0, 1), got " + std::to_string(value));
}

void CheckCounts(const char* function, int64_t events, int64_t trials, int64_t min_trials = 1) {
    if (trials < min_trials) Fail(function, "trials must be at least " + std::to_string(min_trials) + ", got " + std::to_string(trials));
    if (events < 0 || events > trials) {
        Fail(function, "events must be in [0, trials], got " + std::to_string(events) + " of " + std::to_string(trials));
    }
}

void CheckItems(const char* function, const std::vector<ItemCounts>& items, size_t min_items) {
    if (items.size() < min_items) {
        Fail(function, "needs at least " + std::to_string(min_items) + " items, got " + std::to_string(items.size()));
    }
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].trials < 1 || items[i].events < 0 || items[i].events > items[i].trials) {
            Fail(function, "item " + std::to_string(i) + " has " + std::to_string(items[i].events) + " events in " +
                               std::to_string(items[i].trials) + " trials; it needs at least 1 trial and events in [0, trials]");
        }
    }
}

// The x in [0, 1] with I_x(a, b) = q, by bisection: I_x is increasing in x.
double BetaQuantile(double q, double a, double b) {
    double lo = 0.0, hi = 1.0;
    for (int i = 0; i < 200 && hi - lo > 1e-16; ++i) {
        const double mid = 0.5 * (lo + hi);
        (IncompleteBeta(a, b, mid) < q ? lo : hi) = mid;
    }
    return 0.5 * (lo + hi);
}

double LogBeta(double a, double b) { return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b); }

double LogChoose(double n, double k) { return std::lgamma(n + 1) - std::lgamma(k + 1) - std::lgamma(n - k + 1); }

// The two-sided normal quantile for a confidence level: 1.96 at 0.95.
double TwoSidedZ(double confidence) { return NormalQuantile(0.5 + confidence / 2.0); }

}  // namespace

RateEstimate EstimateRate(int64_t events, int64_t trials, double confidence, IntervalMethod method) {
    CheckCounts("EstimateRate", events, trials);
    CheckUnit("EstimateRate", "confidence", confidence);
    RateEstimate r;
    r.events = events;
    r.trials = trials;
    r.rate = static_cast<double>(events) / static_cast<double>(trials);
    r.confidence = confidence;
    r.method = method;
    if (method == IntervalMethod::Wilson) {
        const auto [low, high] = WilsonScoreInterval(r.rate, static_cast<double>(trials), TwoSidedZ(confidence));
        r.interval = {low, high};
    } else {
        const double tail = (1.0 - confidence) / 2.0;
        const auto k = static_cast<double>(events);
        const auto n = static_cast<double>(trials);
        r.interval.low = events == 0 ? 0.0 : BetaQuantile(tail, k, n - k + 1);
        r.interval.high = events == trials ? 1.0 : BetaQuantile(1.0 - tail, k + 1, n - k);
    }
    return r;
}

double UpperConfidenceBound(int64_t events, int64_t trials, double confidence) {
    CheckCounts("UpperConfidenceBound", events, trials);
    CheckUnit("UpperConfidenceBound", "confidence", confidence);
    if (events == trials) return 1.0;
    if (events == 0) return ZeroFailureUpperBound(trials, confidence);
    const auto k = static_cast<double>(events);
    return BetaQuantile(confidence, k + 1, static_cast<double>(trials) - k);
}

double ZeroFailureUpperBound(int64_t trials, double confidence) {
    if (trials < 1) Fail("ZeroFailureUpperBound", "trials must be at least 1, got " + std::to_string(trials));
    CheckUnit("ZeroFailureUpperBound", "confidence", confidence);
    return -std::expm1(std::log1p(-confidence) / static_cast<double>(trials));
}

int64_t RunsForZeroFailures(double max_failure_rate, double confidence) {
    CheckUnit("RunsForZeroFailures", "max_failure_rate", max_failure_rate);
    CheckUnit("RunsForZeroFailures", "confidence", confidence);
    return static_cast<int64_t>(std::ceil(std::log1p(-confidence) / std::log1p(-max_failure_rate)));
}

ClusteredRate EstimateClusteredRate(const std::vector<ItemCounts>& items, double confidence) {
    CheckItems("EstimateClusteredRate", items, 2);
    CheckUnit("EstimateClusteredRate", "confidence", confidence);
    ClusteredRate r;
    r.items = static_cast<int64_t>(items.size());
    r.confidence = confidence;
    for (const ItemCounts& item : items) {
        r.events += item.events;
        r.trials += item.trials;
    }
    const auto total = static_cast<double>(r.trials);
    r.rate = static_cast<double>(r.events) / total;
    // The ratio estimator's sandwich variance: the residual of item i is y_i − r m_i.
    double sum_sq = 0.0;
    for (const ItemCounts& item : items) {
        const double residual = static_cast<double>(item.events) - r.rate * static_cast<double>(item.trials);
        sum_sq += residual * residual;
    }
    const auto g = static_cast<double>(r.items);
    r.standard_error = std::sqrt(g / (g - 1.0) * sum_sq) / total;
    r.naive_standard_error = std::sqrt(r.rate * (1.0 - r.rate) / total);
    r.design_effect = r.naive_standard_error > 0.0 ? std::pow(r.standard_error / r.naive_standard_error, 2) : 0.0;
    const double z = TwoSidedZ(confidence);
    r.interval = {std::max(0.0, r.rate - z * r.standard_error), std::min(1.0, r.rate + z * r.standard_error)};
    return r;
}

Interval ClusterBootstrapInterval(const std::vector<ItemCounts>& items, const BootstrapOptions& options) {
    CheckItems("ClusterBootstrapInterval", items, 2);
    CheckUnit("ClusterBootstrapInterval", "confidence", options.confidence);
    if (options.resamples < 100) {
        Fail("ClusterBootstrapInterval", "resamples must be at least 100, got " + std::to_string(options.resamples));
    }
    PortableRng rng{options.seed};
    const size_t g = items.size();
    std::vector<double> rates(static_cast<size_t>(options.resamples));
    for (double& rate : rates) {
        int64_t events = 0, trials = 0;
        for (size_t i = 0; i < g; ++i) {
            const size_t j = std::min(static_cast<size_t>(rng.uniform() * static_cast<double>(g)), g - 1);
            events += items[j].events;
            trials += items[j].trials;
        }
        rate = static_cast<double>(events) / static_cast<double>(trials);
    }
    std::sort(rates.begin(), rates.end());
    // Linear interpolation between order statistics, numpy's default quantile.
    const auto quantile = [&](double q) {
        const double h = q * static_cast<double>(rates.size() - 1);
        const auto lo = static_cast<size_t>(std::floor(h));
        const size_t hi = std::min(lo + 1, rates.size() - 1);
        return rates[lo] + (h - static_cast<double>(lo)) * (rates[hi] - rates[lo]);
    };
    const double tail = (1.0 - options.confidence) / 2.0;
    return {quantile(tail), quantile(1.0 - tail)};
}

Interval ClusterBootstrapDifference(const std::vector<ItemCounts>& a, const std::vector<ItemCounts>& b, const BootstrapOptions& options) {
    const char* who = "ClusterBootstrapDifference";
    if (a.size() != b.size()) Fail(who, "the two sides must have the same items");
    if (a.size() < 2) Fail(who, "needs at least 2 items");
    CheckUnit(who, "confidence", options.confidence);
    if (options.resamples < 100) Fail(who, "resamples must be at least 100, got " + std::to_string(options.resamples));
    int64_t ta = 0, tb = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        for (const ItemCounts& c : {a[i], b[i]}) {
            if (c.trials < 0 || c.events < 0 || c.events > c.trials) Fail(who, "an item's events must be in [0, trials]");
        }
        ta += a[i].trials;
        tb += b[i].trials;
    }
    if (ta == 0 || tb == 0) Fail(who, "each side needs some trials");
    PortableRng rng{options.seed};
    const size_t g = a.size();
    std::vector<double> diffs(static_cast<size_t>(options.resamples));
    for (double& d : diffs) {
        int64_t ea = 0, na = 0, eb = 0, nb = 0;
        for (size_t i = 0; i < g; ++i) {
            const size_t j = std::min(static_cast<size_t>(rng.uniform() * static_cast<double>(g)), g - 1);
            ea += a[j].events;
            na += a[j].trials;
            eb += b[j].events;
            nb += b[j].trials;
        }
        const double ra = na > 0 ? static_cast<double>(ea) / static_cast<double>(na) : 0.0;
        const double rb = nb > 0 ? static_cast<double>(eb) / static_cast<double>(nb) : 0.0;
        d = ra - rb;
    }
    std::sort(diffs.begin(), diffs.end());
    const auto quantile = [&](double q) {
        const double h = q * static_cast<double>(diffs.size() - 1);
        const auto lo = static_cast<size_t>(std::floor(h));
        const size_t hi = std::min(lo + 1, diffs.size() - 1);
        return diffs[lo] + (h - static_cast<double>(lo)) * (diffs[hi] - diffs[lo]);
    };
    const double tail = (1.0 - options.confidence) / 2.0;
    return {quantile(tail), quantile(1.0 - tail)};
}

McNemarResult McNemarTest(int64_t only_first, int64_t only_second, int64_t exact_below) {
    if (only_first < 0 || only_second < 0) {
        Fail("McNemarTest", "counts must be nonnegative, got " + std::to_string(only_first) + " and " + std::to_string(only_second));
    }
    McNemarResult r;
    r.only_first = only_first;
    r.only_second = only_second;
    const int64_t n = only_first + only_second;
    r.exact = n < exact_below;
    if (n == 0) return r;
    if (r.exact) {
        const int64_t smaller = std::min(only_first, only_second);
        r.statistic = static_cast<double>(smaller);
        double tail = 0.0;
        for (int64_t x = 0; x <= smaller; ++x) {
            tail += std::exp(LogChoose(static_cast<double>(n), static_cast<double>(x)) - static_cast<double>(n) * std::log(2.0));
        }
        r.p_value = std::min(1.0, 2.0 * tail);
    } else {
        const double diff = std::fabs(static_cast<double>(only_first - only_second)) - 1.0;
        r.statistic = diff * diff / static_cast<double>(n);
        r.p_value = std::erfc(std::sqrt(r.statistic / 2.0));
    }
    return r;
}

double PassAtK(int64_t n, int64_t successes, int64_t k) {
    CheckCounts("PassAtK", successes, n);
    if (k < 1 || k > n) Fail("PassAtK", "k must be in [1, n], got " + std::to_string(k) + " with n = " + std::to_string(n));
    if (n - successes < k) return 1.0;
    // 1 − C(n − c, k) / C(n, k) as a product, Chen et al.'s numerically stable form.
    double all_fail = 1.0;
    for (int64_t i = n - successes + 1; i <= n; ++i) all_fail *= 1.0 - static_cast<double>(k) / static_cast<double>(i);
    return 1.0 - all_fail;
}

double PassHatK(int64_t n, int64_t successes, int64_t k) {
    CheckCounts("PassHatK", successes, n);
    if (k < 1 || k > n) Fail("PassHatK", "k must be in [1, n], got " + std::to_string(k) + " with n = " + std::to_string(n));
    if (successes < k) return 0.0;
    double all_pass = 1.0;
    for (int64_t i = 0; i < k; ++i) all_pass *= static_cast<double>(successes - i) / static_cast<double>(n - i);
    return all_pass;
}

double PassAtK(const std::vector<ItemCounts>& items, int64_t k) {
    CheckItems("PassAtK", items, 1);
    double sum = 0.0;
    for (const ItemCounts& item : items) sum += PassAtK(item.trials, item.events, k);
    return sum / static_cast<double>(items.size());
}

double PassHatK(const std::vector<ItemCounts>& items, int64_t k) {
    CheckItems("PassHatK", items, 1);
    double sum = 0.0;
    for (const ItemCounts& item : items) sum += PassHatK(item.trials, item.events, k);
    return sum / static_cast<double>(items.size());
}

BernoulliSprt::BernoulliSprt(const SprtOptions& options) : options_(options) {
    CheckUnit("BernoulliSprt", "null_rate", options.null_rate);
    CheckUnit("BernoulliSprt", "alternative_rate", options.alternative_rate);
    CheckUnit("BernoulliSprt", "alpha", options.alpha);
    CheckUnit("BernoulliSprt", "beta", options.beta);
    if (options.null_rate == options.alternative_rate) Fail("BernoulliSprt", "null_rate and alternative_rate must differ");
    lower_ = std::log(options.beta / (1.0 - options.alpha));
    upper_ = std::log((1.0 - options.beta) / options.alpha);
}

double BernoulliSprt::log_likelihood_ratio() const {
    const double p0 = options_.null_rate, p1 = options_.alternative_rate;
    return static_cast<double>(events_) * std::log(p1 / p0) +
           static_cast<double>(trials_ - events_) * std::log((1.0 - p1) / (1.0 - p0));
}

void BernoulliSprt::decide() {
    if (decision_ != SequentialDecision::Continue) return;
    const double llr = log_likelihood_ratio();
    if (llr >= upper_) {
        decision_ = SequentialDecision::RejectNull;
    } else if (llr <= lower_) {
        decision_ = SequentialDecision::AcceptNull;
    }
}

SequentialDecision BernoulliSprt::add(bool event) {
    if (decision_ != SequentialDecision::Continue) return decision_;
    events_ += event ? 1 : 0;
    trials_ += 1;
    decide();
    return decision_;
}

SequentialDecision BernoulliSprt::add(int64_t events, int64_t trials) {
    CheckCounts("BernoulliSprt::add", events, trials, 0);
    if (decision_ != SequentialDecision::Continue) return decision_;
    events_ += events;
    trials_ += trials;
    decide();
    return decision_;
}

Interval BernoulliConfidenceSequence(int64_t events, int64_t trials, const ConfidenceSequenceOptions& options) {
    CheckCounts("BernoulliConfidenceSequence", events, trials, 0);
    CheckUnit("BernoulliConfidenceSequence", "confidence", options.confidence);
    if (!(options.prior_a > 0.0 && options.prior_b > 0.0)) Fail("BernoulliConfidenceSequence", "prior_a and prior_b must be positive");
    if (trials == 0) return {0.0, 1.0};
    const auto s = static_cast<double>(events);
    const auto f = static_cast<double>(trials - events);
    const double mixture = LogBeta(options.prior_a + s, options.prior_b + f) - LogBeta(options.prior_a, options.prior_b);
    // ln of the mixture likelihood ratio at p. It is convex in p with its minimum at s / n, where
    // it is at most 0, so the rates below the threshold form an interval around s / n.
    const auto log_ratio = [&](double p) {
        return mixture - (s > 0.0 ? s * std::log(p) : 0.0) - (f > 0.0 ? f * std::log1p(-p) : 0.0);
    };
    const double threshold = -std::log1p(-options.confidence);
    const double centre = s / (s + f);
    // The boundary between a point inside (at the centre) and one outside, by bisection.
    const auto boundary = [&](double inside, double outside) {
        for (int i = 0; i < 200 && std::fabs(outside - inside) > 1e-16; ++i) {
            const double mid = 0.5 * (inside + outside);
            (log_ratio(mid) < threshold ? inside : outside) = mid;
        }
        return 0.5 * (inside + outside);
    };
    Interval interval;
    interval.low = events == 0 ? 0.0 : boundary(centre, 0.0);
    interval.high = events == trials ? 1.0 : boundary(centre, 1.0);
    return interval;
}

int64_t RunsToEstimate(double expected_rate, double half_width, double confidence) {
    if (!(expected_rate >= 0.0 && expected_rate <= 1.0)) {
        Fail("RunsToEstimate", "expected_rate must be in [0, 1], got " + std::to_string(expected_rate));
    }
    CheckUnit("RunsToEstimate", "half_width", half_width);
    CheckUnit("RunsToEstimate", "confidence", confidence);
    const double z = TwoSidedZ(confidence);
    const double n = z * z * expected_rate * (1.0 - expected_rate) / (half_width * half_width);
    return std::max<int64_t>(1, static_cast<int64_t>(std::ceil(n)));
}

int64_t RunsToDetectDifference(double rate_a, double rate_b, double alpha, double power) {
    for (const double rate : {rate_a, rate_b}) {
        if (!(rate >= 0.0 && rate <= 1.0)) Fail("RunsToDetectDifference", "rates must be in [0, 1], got " + std::to_string(rate));
    }
    if (rate_a == rate_b) Fail("RunsToDetectDifference", "rate_a and rate_b must differ");
    CheckUnit("RunsToDetectDifference", "alpha", alpha);
    CheckUnit("RunsToDetectDifference", "power", power);
    const double z = NormalQuantile(1.0 - alpha / 2.0) + NormalQuantile(power);
    const double variance = rate_a * (1.0 - rate_a) + rate_b * (1.0 - rate_b);
    const double diff = rate_a - rate_b;
    return std::max<int64_t>(1, static_cast<int64_t>(std::ceil(z * z * variance / (diff * diff))));
}

double SigmaLevel(double failure_rate, double shift) {
    if (!(failure_rate >= 0.0 && failure_rate < 1.0)) Fail("SigmaLevel", "failure_rate must be in [0, 1), got " + std::to_string(failure_rate));
    if (failure_rate == 0.0) return std::numeric_limits<double>::infinity();
    // Φ⁻¹(1 − p) = −Φ⁻¹(p), which keeps its precision for tiny p.
    return -NormalQuantile(failure_rate) + shift;
}

double FailureRateAtSigma(double sigma, double shift) { return 0.5 * std::erfc((sigma - shift) / std::sqrt(2.0)); }

}  // namespace pulsatrix::qual
