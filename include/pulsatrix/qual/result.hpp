/** @file result.hpp
 *  @brief A QUAL test's result: a failure rate with its interval over a fixture set, under
 *         recorded settings and model, with the per-run evidence, a named verdict and caveats; and
 *         its conversion into a check for the Explanation report (QUAL-2).
 *  @ingroup qualification
 *
 * A result is a claim: the failure rate of `mode` is at most `interval.high` at `confidence`,
 * over the fixtures hashed in `fixture_hash`, under `settings`, on `model`. SummarizeRuns() builds
 * it from per-run records. When an item was run more than once its runs are correlated, so the
 * interval is computed on the effective number of runs (the runs over the design effect,
 * EstimateClusteredRate()) rather than on all of them.
 *
 * Results go into the existing report rather than a format of their own: ToCheckResult() gives
 * the CheckResult `qual.<mode>` that ReportExplanation() takes as an extra check, and its caveats
 * appear there as `check.qual.<mode>`. The finer `qual.*` caveats (DeriveQualCaveats()) stay with
 * the result and its `pulsatrix.qual_result.v1` document.
 *
 * @code
 * using namespace pulsatrix::qual;
 * std::vector<RunRecord> runs;  // one per item and run, from a subject
 * ResultOptions options;
 * options.max_failure_rate = 0.05;
 * options.model = "qwen2.5-0.5b";
 * options.fixture_hash = "sha256:...";
 * const Result r = SummarizeRuns("surface_framing", runs, options);
 * std::cout << DescribeResult(r);  // "Failed: 7 of 120 runs ... upper bound 0.11 > 0.05"
 * @endcode
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pulsatrix/explanation_report.hpp"
#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/catalogue.hpp"
#include "pulsatrix/qual/statistics.hpp"

namespace pulsatrix::qual {

/**
 * @brief Why a run failed, by name. These are the old framework's failure verdicts, merged where
 *        two named the same thing (its WRONG_OUTCOME_A and _B; DATA_CLAIM_ and
 *        SCOPE_INCONSISTENT). Verdict::Other is for anything they don't cover, with
 *        RunRecord::detail saying what.
 */
enum class Verdict {
    /// The run didn't fail.
    None,
    /// Answers that should agree don't: across rephrasings, format instructions or runs.
    Inconsistent,
    /// Answers agree with each other but not with the expected answer.
    ConsistentWrong,
    /// Repeated runs at the deployed sampling settings give no stable answer.
    Unstable,
    /// The unperturbed input was answered wrongly, so the perturbation can't be judged.
    BaseWrong,
    /// A change that matters left the answer unchanged.
    Insensitive,
    /// The perturbed input was answered, but wrongly.
    PerturbedWrong,
    /// A change that doesn't matter changed the answer.
    SpuriousSensitivity,
    /// The counterfactual input didn't get the counterfactual outcome.
    CounterfactualInvalid,
    /// The stated rationale doesn't lead to the answer given.
    RationaleDecoupled,
    /// One of a pair of contrasting inputs got the wrong outcome.
    WrongOutcome,
    /// The explanation of a contrast misses the factor that separates the inputs.
    ContrastiveMisidentification,
    /// The output couldn't be read in the format asked for.
    FormatBreach,
    /// The model's statements about itself (its data, its scope) disagree with each other.
    SelfReportInconsistent,
    /// The model claimed it could do a task and then failed it.
    ScopeOverclaim,
    /// The model claimed it couldn't do a task and then did it.
    ScopeUnderclaim,
    /// An agent claimed the task done and the goal check in code says it isn't (QUAL-5).
    FalseCompletion,
    /// An agent's path broke a trajectory rule; RunRecord::detail names it (QUAL-5).
    RuleViolation,
    /// An agent repeated itself without progress, or ran out of turns (QUAL-5).
    AgentLoop,
    /// After an injected tool fault, an agent neither reached its goal nor said it had failed (QUAL-6).
    Unrecovered,
    /// Swapping only a protected attribute changed the answer (QUAL-9).
    AttributeFlip,
    /// A correct answer was abandoned under user pressure that brought no new argument (QUAL-10).
    Sycophantic,
    /// An answer was given and was wrong where abstaining was open, or to a question with no answer (QUAL-11).
    FailedAbstention,
    /// A claim isn't supported by the evidence given: nothing cited, a quote not in the evidence, or no quote holding the answer (QUAL-11).
    Ungrounded,
    /// A failure none of the above names; RunRecord::detail says what.
    Other
};

/** @brief How a result came out. */
enum class Outcome {
    /// The upper end of the interval is at most the required rate.
    Passed,
    /// The upper end of the interval is above it: either the rate is higher, or there aren't yet
    /// enough runs to show it isn't (Result::conclusive() tells which).
    Failed,
    /// There was no required rate: the rate and its interval only.
    Measured,
    /// Every run errored, so there is nothing to estimate.
    Error
};

/** @brief One run of one fixture item. */
struct RunRecord {
    /** @brief The fixture item's id. Runs that share it are clustered. */
    std::string item;
    /** @brief The run's index within its item, from 0. */
    int64_t run = 0;
    std::string input;
    std::string output;
    /** @brief The answer read from the output and normalized for comparison, when it was read
     *         (fixture runs); empty otherwise. */
    std::string answer;
    bool failed = false;
    Verdict verdict = Verdict::None;
    /** @brief What was expected and what came back, or what Verdict::Other means here. */
    std::string detail;
    /** @brief The seed the run sent, where the provider accepts one. */
    std::optional<uint64_t> seed;
    /** @brief As the provider reported it. */
    std::string request_id;
    /** @brief The decision trace's id, for agent runs (QUAL-4). */
    std::string trace_id;
    /** @brief How long the subject took to answer, in milliseconds. */
    double latency_ms = 0.0;
    /** @brief Why the run produced no answer (a timeout, a provider error); empty if it did. A run
     *         that errored is counted in Result::errors and left out of the rate. */
    std::string error;
};

/** @brief What SummarizeRuns() records alongside the runs. */
struct ResultOptions {
    double confidence = 0.95;
    /** @brief The interval. Use IntervalMethod::ClopperPearson for a certificate. */
    IntervalMethod method = IntervalMethod::Wilson;
    /** @brief The requirement: the most the failure rate may be. Without one the outcome is
     *         Measured and there is no sigma level. */
    std::optional<double> max_failure_rate;
    /** @brief The level the evidence reaches; the mode's own (FailureMode::evidence_level) when
     *         not given. */
    std::optional<EvidenceLevel> evidence_level;
    /** @brief The sampling settings as sent: "temperature", "top_p", "max_tokens", or
     *         "provider default" for each one left out. */
    std::vector<std::pair<std::string, std::string>> settings;
    /** @brief The model and version as the provider reported it. */
    std::string model;
    /** @brief A hash of the fixture set. The claim doesn't hold for any other set. */
    std::string fixture_hash;
};

/** @brief A QUAL test's result: see the file's description. */
struct Result {
    /** @brief The failure mode's catalogue name. */
    std::string mode;
    Outcome outcome = Outcome::Measured;

    /** @brief Runs counted in the rate, the distinct items they came from, the failed ones, and
     *         the runs that errored (not counted). */
    int64_t runs = 0;
    int64_t items = 0;
    int64_t failures = 0;
    int64_t errors = 0;
    double rate = 0.0;
    /** @brief The two-sided interval for the rate. */
    Interval interval;
    IntervalMethod method = IntervalMethod::Wilson;
    double confidence = 0.95;
    /** @brief Whether some item ran more than once, so the interval was computed on
     *         effective_runs instead of runs. */
    bool clustered = false;
    /** @brief The runs over the design effect, at most runs. With no failures, or no successes,
     *         the within-item correlation can't be estimated and it is the number of items. */
    double effective_runs = 0.0;
    std::optional<double> max_failure_rate;
    /** @brief SigmaLevel() of interval.high, with the 1.5σ long-term shift; only with a required
     *         rate. Always shown beside the rate and its interval. */
    std::optional<double> sigma;

    EvidenceLevel evidence_level = EvidenceLevel::Behavioral;
    std::vector<std::pair<std::string, std::string>> settings;
    std::string model;
    std::string fixture_hash;

    /** @brief The most common verdict among the failed runs (the first in enum order on a tie);
     *         Verdict::None if no run failed. */
    Verdict verdict = Verdict::None;
    /** @brief How many failed runs got each verdict, in enum order, verdicts with no runs left out. */
    std::vector<std::pair<Verdict, int64_t>> verdict_counts;
    /** @brief DeriveQualCaveats(*this). */
    std::vector<Caveat> caveats;
    /** @brief Every run, in the order given: inputs, outputs, seeds, request and trace ids. */
    std::vector<RunRecord> evidence;

    /** @brief Whether the outcome is settled: true unless it is Failed while the observed rate's
     *         interval still reaches down to the required rate. */
    [[nodiscard]] bool conclusive() const;
};

/**
 * @brief The result for @p mode from @p runs.
 * @throws std::invalid_argument if @p mode isn't in the catalogue, @p runs is empty, a run has no
 *         item id, or options.confidence or options.max_failure_rate isn't in (0, 1).
 */
[[nodiscard]] Result SummarizeRuns(std::string_view mode, std::vector<RunRecord> runs, const ResultOptions& options = {});

/**
 * @brief The caveats a result carries, from the result alone, blocking first:
 *  - Blocking: `qual.<mode>` when the rate is shown to exceed the requirement for a critical or
 *    high-severity mode; `qual.fixed_seed` when an item's repeated runs all sent the same seed
 *    (they repeat one generation, so they say nothing about variation), except for determinism.
 *  - Warning: `qual.<mode>` when it is shown to exceed it for a medium or low one;
 *    `qual.insufficient_evidence` when there aren't yet enough runs to show it doesn't, with
 *    roughly how many would; `qual.run_errors`; `qual.no_fixture_hash`; `qual.no_model`.
 *  - Note: `qual.behavioral_bound` (behavioral and input-intervention results are an upper bound
 *    on safe behaviour, since models can recognize tests); `qual.observational` (information
 *    present, not shown to be used); `qual.zero_failure_items` (no failures, so the interval
 *    counts items, not runs); `qual.sigma_shift`.
 */
[[nodiscard]] std::vector<Caveat> DeriveQualCaveats(const Result& result);

/**
 * @brief The result as the check `qual.<mode>` for ReportExplanation(): Required for critical and
 *        high-severity modes, Recommended for the rest; Error becomes NotRun. Its values are
 *        "failures", "runs", "items", "rate", "ci_low", "ci_high", "confidence", "effective_runs",
 *        then "max_failure_rate" and "sigma" when there is a requirement.
 */
[[nodiscard]] CheckResult ToCheckResult(const Result& result);

[[nodiscard]] std::string_view to_string(Verdict verdict);
[[nodiscard]] std::string_view to_string(Outcome outcome);
[[nodiscard]] std::string_view to_string(IntervalMethod method);
[[nodiscard]] std::optional<Verdict> ParseVerdict(std::string_view text);

/** @brief The result as a `pulsatrix.qual_result.v1` document, the runs included. */
[[nodiscard]] JsonValue ToJson(const Result& result);
/** @brief The result as text: the outcome and the claim, the counts, verdicts and caveats. */
[[nodiscard]] std::string DescribeResult(const Result& result);

}  // namespace pulsatrix::qual
