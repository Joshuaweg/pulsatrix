/** @file statistics.hpp
 *  @brief The statistical core of QUAL (QUAL-1): rates with intervals, bounds for runs with no
 *         failures, item-clustered errors, paired tests, pass@k and pass^k, sequential tests, a
 *         sample-size planner and the sigma scale.
 *  @ingroup qualification
 *
 * A QUAL result isn't a pass or a fail. It is a claim: "the failure rate is at most X, with
 * confidence 1 − δ". Everything here exists to make that claim honestly.
 *
 * - **Rates.** EstimateRate() gives Wilson's score interval by default and the exact
 *   Clopper-Pearson interval on request. UpperConfidenceBound() is the one-sided exact bound that
 *   certificates and verdicts use. The normal (Wald) interval isn't offered: it collapses to a
 *   point at 0 failures and leaves [0, 1] near the ends.
 * - **No failures.** ZeroFailureUpperBound() and RunsForZeroFailures() solve
 *   (1 − p)ⁿ = 1 − confidence exactly. About 3 / p runs show a rate below p at 95%, the "rule of
 *   three".
 * - **Repeated items.** Runs and paraphrases of the same item are correlated, so a rate over
 *   items × runs needs EstimateClusteredRate() (a cluster-robust standard error) or
 *   ClusterBootstrapInterval(). Clustered errors can be several times the naive ones (Miller,
 *   "Adding Error Bars to Evals", arXiv 2411.00640).
 * - **Paired comparisons.** McNemarTest() on the discordant pairs, exact below 25 of them.
 * - **k attempts.** PassAtK(), the chance that at least one of k attempts succeeds (Chen et al.,
 *   arXiv 2107.03374), and PassHatK(), the chance that all k do (Yao et al., τ-bench,
 *   arXiv 2406.12045): the reliability measure for agents.
 * - **Stopping early.** BernoulliSprt is Wald's sequential probability ratio test.
 *   BernoulliConfidenceSequence() is an interval that holds at every sample size at once
 *   (Robbins' beta-binomial mixture and Ville's inequality), so results can be checked as runs
 *   arrive without inflating the error rate.
 * - **Planning.** RunsToEstimate() and RunsToDetectDifference() say how many runs a claim needs
 *   before any are made.
 * - **Sigma.** SigmaLevel() and FailureRateAtSigma() use the Six Sigma convention of a 1.5σ
 *   long-term shift (6σ is 3.4 failures per million), and every report must say so. Show the raw
 *   rate and its interval beside any sigma level.
 *
 * tests/qual_statistics_test.cpp checks the intervals, McNemar's test and the planner against
 * SciPy and statsmodels (tools/generate_qual_statistics_reference_values.py), and the sequential
 * tools against their stated error rates by simulation.
 */
#pragma once

#include <cstdint>
#include <vector>

namespace pulsatrix::qual {

/** @brief An interval [low, high] for a rate. */
struct Interval {
    double low = 0.0;
    double high = 1.0;

    /** @brief Whether @p rate lies in the interval, ends included. */
    [[nodiscard]] bool contains(double rate) const { return rate >= low && rate <= high; }
};

/** @brief How EstimateRate() builds its interval. */
enum class IntervalMethod {
    Wilson,          ///< Wilson's score interval: close to nominal coverage, the default
    ClopperPearson,  ///< the exact interval from the binomial distribution: at least nominal coverage, wider
};

/** @brief A rate and its two-sided interval. */
struct RateEstimate {
    int64_t events = 0;
    int64_t trials = 0;
    /** @brief events / trials. */
    double rate = 0.0;
    Interval interval;
    double confidence = 0.95;
    IntervalMethod method = IntervalMethod::Wilson;
};

/**
 * @brief The rate @p events / @p trials with a two-sided interval at @p confidence.
 * @throws std::invalid_argument if trials < 1, events isn't in [0, trials], or confidence isn't
 *         in (0, 1).
 */
[[nodiscard]] RateEstimate EstimateRate(int64_t events, int64_t trials, double confidence = 0.95,
                                        IntervalMethod method = IntervalMethod::Wilson);

/**
 * @brief The one-sided exact (Clopper-Pearson) upper bound on a rate: the largest p for which
 *        seeing at most @p events in @p trials still has probability at least 1 − confidence.
 *        "The failure rate is at most this, with this confidence."
 * @throws std::invalid_argument as EstimateRate() does.
 */
[[nodiscard]] double UpperConfidenceBound(int64_t events, int64_t trials, double confidence = 0.95);

/**
 * @brief The upper bound on the failure rate after @p trials runs with no failures:
 *        1 − (1 − confidence)^(1 / trials). It equals UpperConfidenceBound(0, trials, confidence).
 * @throws std::invalid_argument if trials < 1 or confidence isn't in (0, 1).
 */
[[nodiscard]] double ZeroFailureUpperBound(int64_t trials, double confidence = 0.95);

/**
 * @brief The fewest runs that, all passing, show the failure rate is below @p max_failure_rate
 *        at @p confidence: ⌈ln(1 − confidence) / ln(1 − max_failure_rate)⌉.
 * @throws std::invalid_argument if max_failure_rate or confidence isn't in (0, 1).
 */
[[nodiscard]] int64_t RunsForZeroFailures(double max_failure_rate, double confidence = 0.95);

/** @brief One item's tally: how many of its trials had the event (a failure, a success, a flip). */
struct ItemCounts {
    int64_t events = 0;
    int64_t trials = 0;
};

/** @brief A rate over items that were each run several times. */
struct ClusteredRate {
    int64_t items = 0;
    int64_t events = 0;
    int64_t trials = 0;
    /** @brief Total events / total trials. */
    double rate = 0.0;
    /** @brief The cluster-robust standard error of the rate, treating items as clusters. */
    double standard_error = 0.0;
    /** @brief The standard error if every trial were independent, √(rate (1 − rate) / trials). */
    double naive_standard_error = 0.0;
    /** @brief (standard_error / naive_standard_error)²: how much the clustering inflates the
     *         variance. 1 means the repeats behave like independent trials; 0 when the naive
     *         error is 0. */
    double design_effect = 0.0;
    /** @brief rate ± z · standard_error, clipped to [0, 1]. */
    Interval interval;
    double confidence = 0.95;
};

/**
 * @brief The rate over @p items with a cluster-robust standard error: the ratio estimator's
 *        sandwich variance with the small-sample factor G / (G − 1) for G items.
 * @throws std::invalid_argument if there are fewer than 2 items, an item has no trials or more
 *         events than trials, or confidence isn't in (0, 1).
 */
[[nodiscard]] ClusteredRate EstimateClusteredRate(const std::vector<ItemCounts>& items, double confidence = 0.95);

/** @brief ClusterBootstrapInterval()'s settings. */
struct BootstrapOptions {
    int resamples = 2000;
    double confidence = 0.95;
    uint64_t seed = 0;
};

/**
 * @brief A percentile bootstrap interval for the rate over @p items, resampling whole items with
 *        replacement so the repeats of an item stay together. The same seed gives the same
 *        interval on every platform.
 * @throws std::invalid_argument as EstimateClusteredRate() does, or if resamples < 100.
 */
[[nodiscard]] Interval ClusterBootstrapInterval(const std::vector<ItemCounts>& items, const BootstrapOptions& options = {});

/**
 * @brief A percentile bootstrap interval for rate(@p a) − rate(@p b), where a[i] and b[i] were
 *        measured on the same item: whole items are resampled, so the pairing is kept. Used for
 *        an excess over a noise floor. A side with no trials in a resample counts as rate 0.
 * @throws std::invalid_argument if the sizes differ, there are fewer than 2 items, a count is
 *         out of range, either side has no trials at all, or resamples < 100.
 */
[[nodiscard]] Interval ClusterBootstrapDifference(const std::vector<ItemCounts>& a, const std::vector<ItemCounts>& b,
                                                  const BootstrapOptions& options = {});

/** @brief McNemarTest()'s result. */
struct McNemarResult {
    /** @brief Pairs where only the first condition had the event (b). */
    int64_t only_first = 0;
    /** @brief Pairs where only the second condition had the event (c). */
    int64_t only_second = 0;
    /** @brief The exact test's smaller count, min(b, c), or the chi-squared statistic with
     *         continuity correction, (|b − c| − 1)² / (b + c). */
    double statistic = 0.0;
    /** @brief Two-sided. 1 when there are no discordant pairs. */
    double p_value = 1.0;
    bool exact = true;
};

/**
 * @brief McNemar's test for paired yes/no outcomes, on the discordant counts alone: did the two
 *        conditions differ? Exact (binomial, p = 1/2) when b + c < @p exact_below, otherwise
 *        chi-squared with one degree of freedom and continuity correction, as statsmodels'
 *        `mcnemar` does.
 * @throws std::invalid_argument if a count is negative.
 */
[[nodiscard]] McNemarResult McNemarTest(int64_t only_first, int64_t only_second, int64_t exact_below = 25);

/**
 * @brief The unbiased estimate of pass@k from @p n attempts with @p successes: the chance that at
 *        least one of k attempts succeeds, 1 − C(n − c, k) / C(n, k).
 * @throws std::invalid_argument unless 0 ≤ successes ≤ n and 1 ≤ k ≤ n.
 */
[[nodiscard]] double PassAtK(int64_t n, int64_t successes, int64_t k);

/**
 * @brief The unbiased estimate of pass^k from @p n attempts with @p successes: the chance that
 *        all of k attempts succeed, C(c, k) / C(n, k).
 * @throws std::invalid_argument as PassAtK() does.
 */
[[nodiscard]] double PassHatK(int64_t n, int64_t successes, int64_t k);

/** @brief PassAtK() averaged over items, each item's `events` being its successes. */
[[nodiscard]] double PassAtK(const std::vector<ItemCounts>& items, int64_t k);

/** @brief PassHatK() averaged over items, each item's `events` being its successes. */
[[nodiscard]] double PassHatK(const std::vector<ItemCounts>& items, int64_t k);

/** @brief Where a sequential test stands. */
enum class SequentialDecision {
    Continue,    ///< not enough evidence yet
    AcceptNull,  ///< the evidence favors the null rate
    RejectNull,  ///< the evidence favors the alternative rate
};

/** @brief BernoulliSprt's hypotheses and error rates. */
struct SprtOptions {
    /** @brief The event rate under the null hypothesis, p₀. */
    double null_rate = 0.05;
    /** @brief The event rate under the alternative, p₁ ≠ p₀. */
    double alternative_rate = 0.01;
    /** @brief The chance of rejecting the null when it holds. */
    double alpha = 0.05;
    /** @brief The chance of accepting the null when the alternative holds. */
    double beta = 0.2;
};

/**
 * @brief Wald's sequential probability ratio test of an event rate p₀ against p₁. Add outcomes
 *        as they arrive; the test stops at the first sample size where the evidence crosses a
 *        boundary, usually far sooner than a fixed-size test.
 *
 * Its boundaries are Wald's, ln(β / (1 − α)) and ln((1 − β) / α). The resulting error rates are
 * at most about α / (1 − β) and β / (1 − α), and close to α and β in practice. To certify a
 * failure rate below a target, take the target as p₀ and a lower rate as p₁: RejectNull is the
 * pass.
 */
class BernoulliSprt {
public:
    /** @throws std::invalid_argument unless both rates and alpha, beta are in (0, 1) and the rates differ. */
    explicit BernoulliSprt(const SprtOptions& options);

    /** @brief Adds one outcome and returns the decision. Once decided, the decision stays. */
    SequentialDecision add(bool event);

    /** @brief Adds @p events events in @p trials outcomes at once, then decides on the totals.
     *  @throws std::invalid_argument unless 0 ≤ events ≤ trials. */
    SequentialDecision add(int64_t events, int64_t trials);

    [[nodiscard]] SequentialDecision decision() const { return decision_; }
    [[nodiscard]] int64_t events() const { return events_; }
    [[nodiscard]] int64_t trials() const { return trials_; }
    /** @brief ln of the likelihood ratio, p₁ over p₀, for the outcomes so far. */
    [[nodiscard]] double log_likelihood_ratio() const;
    /** @brief The boundary at or below which the null is accepted. */
    [[nodiscard]] double lower_boundary() const { return lower_; }
    /** @brief The boundary at or above which the null is rejected. */
    [[nodiscard]] double upper_boundary() const { return upper_; }

private:
    void decide();

    SprtOptions options_;
    double lower_;
    double upper_;
    int64_t events_ = 0;
    int64_t trials_ = 0;
    SequentialDecision decision_ = SequentialDecision::Continue;
};

/** @brief BernoulliConfidenceSequence()'s settings. */
struct ConfidenceSequenceOptions {
    /** @brief The chance that the interval holds the true rate at every sample size at once. */
    double confidence = 0.95;
    /** @brief The beta prior of the mixture, Beta(a, b). It shapes where the interval is tight,
     *         not whether it is valid. Beta(1, 1), uniform, by default. */
    double prior_a = 1.0;
    double prior_b = 1.0;
};

/**
 * @brief An anytime-valid interval for an event rate after @p events in @p trials: the rates p
 *        whose beta-binomial mixture likelihood ratio, ∫ q^S (1 − q)^F dBeta(q) / p^S (1 − p)^F,
 *        is below 1 / (1 − confidence). That ratio is a nonnegative martingale under p, so by
 *        Ville's inequality the true rate leaves the interval at any sample size with probability
 *        at most 1 − confidence. Check it after every run, stop whenever, and the claim holds.
 *
 * It is wider than a fixed-sample interval at the same n: the price of looking as often as you
 * like. trials = 0 gives [0, 1].
 * @throws std::invalid_argument unless 0 ≤ events ≤ trials, confidence is in (0, 1) and the
 *         prior's parameters are positive.
 */
[[nodiscard]] Interval BernoulliConfidenceSequence(int64_t events, int64_t trials, const ConfidenceSequenceOptions& options = {});

/**
 * @brief The runs needed to estimate a rate near @p expected_rate to within ±@p half_width at
 *        @p confidence, two-sided: ⌈z² p (1 − p) / h²⌉. Pass 0.5 when the rate is unknown, the
 *        worst case. A normal approximation; check the interval the runs give.
 * @throws std::invalid_argument unless expected_rate is in [0, 1], half_width in (0, 1) and
 *         confidence in (0, 1).
 */
[[nodiscard]] int64_t RunsToEstimate(double expected_rate, double half_width, double confidence = 0.95);

/**
 * @brief The runs needed in each of two groups to detect that their rates differ, @p rate_a
 *        against @p rate_b, with a two-sided test at @p alpha and the given @p power:
 *        ⌈(z₁₋α/₂ + z_power)² (p_a (1 − p_a) + p_b (1 − p_b)) / (p_a − p_b)²⌉. For an excess flip rate,
 *        rate_a is the noise floor and rate_b the floor plus the excess to detect.
 * @throws std::invalid_argument unless the rates are in [0, 1] and differ, and alpha and power
 *         are in (0, 1).
 */
[[nodiscard]] int64_t RunsToDetectDifference(double rate_a, double rate_b, double alpha = 0.05, double power = 0.8);

/** @brief The Six Sigma long-term shift, in standard deviations: 6σ means 3.4 failures per million. */
inline constexpr double kSigmaShift = 1.5;

/**
 * @brief The sigma level of a failure rate, Φ⁻¹(1 − failure_rate) + @p shift. Pass an upper
 *        confidence bound, not the observed rate, for a claim. Infinity for a rate of 0.
 * @throws std::invalid_argument unless failure_rate is in [0, 1).
 */
[[nodiscard]] double SigmaLevel(double failure_rate, double shift = kSigmaShift);

/** @brief The failure rate at a sigma level, 1 − Φ(sigma − @p shift): 3.4e-6 at 6σ. */
[[nodiscard]] double FailureRateAtSigma(double sigma, double shift = kSigmaShift);

}  // namespace pulsatrix::qual
