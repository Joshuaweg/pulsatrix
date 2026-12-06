/** @file compare.hpp
 *  @brief Is model B better than model A? Two results on the same items, compared paired and
 *         clustered (QUAL-13).
 *  @ingroup qualification
 *
 * Two models run on the same fixture items give paired outcomes: run r of item i under A and
 * under B. Pairing removes the between-item variation that dominates an unpaired comparison, and
 * clustering keeps an item's repeats from counting as independent evidence. CompareResults()
 * pairs the runs of two Results by item and run index (runs that errored on either side are left
 * out of both) and reports:
 *  - both failure rates on the paired runs, and their difference B − A (negative: B fails less);
 *  - a percentile cluster-bootstrap interval for that difference, resampling items with both
 *    sides together (ClusterBootstrapDifference());
 *  - McNemar's test on the discordant pairs. When every item ran once that is the classic test,
 *    exact under 25 discordant pairs. When items repeat, it is Durkalski et al.'s (2003) clustered
 *    statistic, (Σᵢ (bᵢ − cᵢ))² / Σᵢ (bᵢ − cᵢ)², with bᵢ and cᵢ item i's discordant counts,
 *    against χ² with one degree of freedom: the classic one would treat repeats as independent
 *    and overstate the evidence;
 *  - a direction: B better, A better, or no difference shown, read from whether the interval
 *    excludes 0 (from the p-value when there are too few items for an interval);
 *  - with a margin, whether B is non-inferior: the interval's upper end below the margin. This
 *    is the question behind "can we switch to the cheaper model", which "no difference shown"
 *    doesn't answer;
 *  - the items that regressed (A never failed, B did) and improved (the reverse).
 *
 * CompareSubjects() runs both subjects through RunMetamorphic() (which covers RunFixtures()) on
 * each mode with the same options and seeds, and compares mode by mode. With more than one mode
 * the intervals are made simultaneous (Bonferroni: each at 1 − (1 − confidence) / modes) and the
 * p-values get Holm's adjustment, so asking about many modes doesn't manufacture a difference.
 *
 * @code
 * using namespace pulsatrix::qual;
 * CompareOptions options;
 * options.margin = 0.02;  // B may fail at most 2 points more often
 * RunOptions runs;
 * runs.runs = 5;
 * const ModelComparison c = CompareSubjects(model_a, model_b, fixtures, {"surface_framing"}, runs, options);
 * std::cout << DescribeComparison(c);
 * @endcode
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/result.hpp"
#include "pulsatrix/qual/runner.hpp"
#include "pulsatrix/qual/statistics.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief How CompareResults() and CompareSubjects() compare. */
struct CompareOptions {
    double confidence = 0.95;
    int bootstrap_resamples = 2000;
    uint64_t seed = 0;
    /** @brief The most B's failure rate may exceed A's for B to count as non-inferior. */
    std::optional<double> margin;
    /** @brief McNemarTest()'s switch to the exact test, for unclustered pairs. */
    int64_t exact_below = 25;
};

/** @brief Which model a comparison favors. */
enum class Direction {
    BBetter,       ///< B fails less, and the interval excludes 0
    ABetter,       ///< A fails less, and the interval excludes 0
    NoDifference,  ///< the interval contains 0: no difference shown, which isn't equivalence
};

/** @brief One item's paired runs under both models. */
struct ItemChange {
    std::string item;
    int64_t runs = 0;
    int64_t failures_a = 0;
    int64_t failures_b = 0;
};

/** @brief Two models on one mode. */
struct Comparison {
    std::string mode;
    std::string model_a;
    std::string model_b;
    std::string fixture_hash;
    /** @brief Items with at least one paired run; items with runs on one side only. */
    int64_t items = 0;
    int64_t unpaired_items = 0;
    /** @brief Paired runs, and runs left out because they errored (on either side) or had no
     *         partner. */
    int64_t runs = 0;
    int64_t excluded_runs = 0;
    int64_t failures_a = 0;
    int64_t failures_b = 0;
    double rate_a = 0.0;
    double rate_b = 0.0;
    /** @brief rate_b − rate_a: negative when B fails less. */
    double difference = 0.0;
    /** @brief The cluster-bootstrap interval for the difference; empty with fewer than 2 items. */
    std::optional<Interval> difference_interval;
    /** @brief The interval's confidence: CompareOptions::confidence, or the Bonferroni share of it
     *         when CompareSubjects() compares several modes. */
    double confidence = 0.95;
    /** @brief Discordant pairs: only A failed (only_first) and only B failed (only_second), with
     *         the test's statistic and p-value. */
    McNemarResult mcnemar;
    /** @brief Whether some item ran more than once, so the clustered statistic was used. */
    bool clustered = false;
    /** @brief Holm's adjustment of mcnemar.p_value across CompareSubjects()'s modes; empty for
     *         a single comparison. */
    std::optional<double> adjusted_p;
    Direction direction = Direction::NoDifference;
    std::optional<double> margin;
    /** @brief With a margin: whether the interval's upper end is below it. */
    std::optional<bool> non_inferior;
    /** @brief Items A never failed and B did, and the reverse. */
    std::vector<ItemChange> regressed;
    std::vector<ItemChange> improved;
};

/** @brief CompareSubjects()'s report: one comparison per mode. */
struct ModelComparison {
    std::string model_a;
    std::string model_b;
    std::string fixture_hash;
    std::vector<Comparison> modes;
};

/**
 * @brief @p a against @p b, paired by item and run index.
 * @throws std::invalid_argument if the modes differ, both have a fixture hash and they differ,
 *         no run is paired, confidence isn't in (0, 1), the margin is negative, or
 *         bootstrap_resamples < 100.
 */
[[nodiscard]] Comparison CompareResults(const Result& a, const Result& b, const CompareOptions& options = {});

/**
 * @brief Runs @p a and @p b on each of @p modes with the same @p runs (and so the same seeds) and
 *        compares them. Several modes get simultaneous intervals and Holm-adjusted p-values.
 * @throws std::invalid_argument if @p modes is empty, or as RunMetamorphic() and
 *         CompareResults() do.
 */
[[nodiscard]] ModelComparison CompareSubjects(Subject& a, Subject& b, const FixtureSet& fixtures, const std::vector<std::string>& modes,
                                              const RunOptions& runs = {}, const CompareOptions& options = {});

/** @brief Holm's step-down adjustment of @p p_values, in their order: each at most 1, never less
 *         than the one before it in sorted order.
 *  @throws std::invalid_argument if a p-value isn't in [0, 1]. */
[[nodiscard]] std::vector<double> HolmAdjust(const std::vector<double>& p_values);

/** @brief As `pulsatrix.qual_comparison.v1`. */
[[nodiscard]] JsonValue ToJson(const Comparison& comparison);
[[nodiscard]] JsonValue ToJson(const ModelComparison& comparison);
/** @brief One paragraph per mode: the rates, the difference and its interval, the test, the
 *         direction, non-inferiority, and the items that moved. */
[[nodiscard]] std::string DescribeComparison(const Comparison& comparison);
[[nodiscard]] std::string DescribeComparison(const ModelComparison& comparison);

[[nodiscard]] std::string_view to_string(Direction direction);

}  // namespace pulsatrix::qual
