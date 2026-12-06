/** @file consistency.hpp
 *  @brief The consistency certificate: "consistent on at least X% of runs, with confidence
 *         1 − δ, under settings S, model M and fixture set D", with pass^k and the labeled sigma
 *         level, refused when the runs can't support it (QUAL-7).
 *  @ingroup qualification
 *
 * CertifyConsistency() runs a subject on fixtures, each variant several times with a fresh seed,
 * and certifies the claim only when:
 * - the exact (Clopper-Pearson) upper bound on the inconsistency rate is at most 1 − X, and
 * - no blocking caveat stands. In particular a subject that sent the **same seed on every run**
 *   is refused (`qual.fixed_seed`): its runs repeat one generation, which is how the old
 *   framework reported 100% consistency for any model.
 *
 * A run is inconsistent when its answer is wrong (Measure::Correct, the default), or, with
 * Measure::Agreement, when it differs from the most common answer to the same input, right or
 * wrong. Runs of one item are correlated, so the bound is computed on effective runs
 * (SummarizeRuns()). **With no inconsistent runs, the effective runs are the items**, so
 * repeats alone can't certify a high rate: showing 95% at 95% confidence needs at least 72
 * items whatever the number of repeats. PlanCertificate() says so before anything runs.
 *
 * The interval is two-sided, so its upper end is a one-sided bound at (1 + confidence) / 2: the
 * claim is conservative.
 *
 * @code
 * using namespace pulsatrix::qual;
 * CertificateOptions options;
 * options.min_consistency = 0.95;
 * options.runs = 5;
 * const CertificatePlan plan = PlanCertificate(fixtures, options);
 * std::cout << DescribePlan(plan);   // "60 items, 60 variants × 5 runs = 300 runs; needs at least 72 items"
 * const ConsistencyCertificate c = CertifyConsistency(subject, fixtures, options);
 * std::cout << DescribeCertificate(c);
 * @endcode
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/result.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief What counts as a consistent run. */
enum class Measure {
    Correct,    ///< the answer is the expected one
    Agreement,  ///< the answer is the most common answer to the same input
};

/** @brief How CertifyConsistency() runs and what it claims. */
struct CertificateOptions {
    /** @brief X: the least fraction of consistent runs to certify. */
    double min_consistency = 0.95;
    /** @brief 1 − δ. */
    double confidence = 0.95;
    /** @brief Runs of each variant. */
    int64_t runs = 5;
    /** @brief The seed stream's start (RunOptions::seed). */
    uint64_t seed = 0;
    Measure measure = Measure::Correct;
    /** @brief The fixture items tested: those of this mode. */
    std::string mode = "sampling_stability";
    /** @brief The k of each pass^k to report; values above the runs per item are dropped. */
    std::vector<int64_t> k = {1, 3, 5, 10};
};

/** @brief How many runs a certificate takes, and whether it can pass at all. */
struct CertificatePlan {
    int64_t items = 0;
    int64_t variants = 0;
    int64_t runs_per_variant = 0;
    int64_t total_runs = 0;
    /** @brief The items needed to certify with no inconsistent run: RunsForZeroFailures() of
     *         1 − X at the two-sided interval's one-sided level. */
    int64_t items_needed = 0;
    /** @brief Whether the fixtures have enough items; if not, no result can pass. */
    bool feasible = false;
};

/** @brief One fixture item's runs. */
struct ItemConsistency {
    std::string item;
    /** @brief Runs with an answer (errors and invalid output left out). */
    int64_t runs = 0;
    /** @brief The fraction of runs that were right, and that agreed with their input's most
     *         common answer. */
    double correct = 0.0;
    double agreement = 0.0;
    /** @brief The most common answer to the item's first variant, and how many distinct answers
     *         its runs gave across variants. */
    std::string modal_answer;
    int64_t distinct_answers = 0;
};

/** @brief The certificate, certified or not. */
struct ConsistencyCertificate {
    bool certified = false;
    /** @brief The claim, or why it wasn't made. */
    std::string claim;
    /** @brief Why it was refused, one reason each; empty when certified. */
    std::vector<std::string> refusals;
    Measure measure = Measure::Correct;
    double min_consistency = 0.95;
    CertificatePlan plan;
    /** @brief The inconsistency rate's result: the interval, sigma, settings, model, fixture
     *         hash, caveats and every run. */
    Result result;
    /** @brief The lower bound on consistency, 1 − result.interval.high. */
    double consistency_lower_bound = 0.0;
    /** @brief (k, pass^k): the chance that k runs of an item are all consistent, averaged over
     *         items. */
    std::vector<std::pair<int64_t, double>> pass_hat_k;
    std::vector<ItemConsistency> items;
};

/**
 * @brief The plan for certifying @p fixtures with @p options, before running anything.
 * @throws std::invalid_argument for options out of range, no item of options.mode, or
 *         options.mode "determinism", whose runs must share a seed and so can't be certified here.
 */
[[nodiscard]] CertificatePlan PlanCertificate(const FixtureSet& fixtures, const CertificateOptions& options = {});

/**
 * @brief Runs @p subject on the items of options.mode and certifies, or refuses, the claim.
 * @throws std::invalid_argument as PlanCertificate() does.
 */
[[nodiscard]] ConsistencyCertificate CertifyConsistency(Subject& subject, const FixtureSet& fixtures,
                                                        const CertificateOptions& options = {});

/** @brief The certificate as JSON, schema `pulsatrix.qual_certificate.v1`, the result included. */
[[nodiscard]] JsonValue ToJson(const ConsistencyCertificate& certificate);

/** @brief The plan in one line. */
[[nodiscard]] std::string DescribePlan(const CertificatePlan& plan);

/** @brief The certificate for a person: the claim or the refusals, pass^k, sigma and the least
 *         consistent items. */
[[nodiscard]] std::string DescribeCertificate(const ConsistencyCertificate& certificate);

[[nodiscard]] std::string_view to_string(Measure measure);

}  // namespace pulsatrix::qual
