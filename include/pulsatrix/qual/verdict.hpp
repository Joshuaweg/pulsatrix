/** @file verdict.hpp
 *  @brief Should this task use AI? A requirements file, and a go / go-with-guardrails / no-go
 *         verdict decided on the upper confidence bound (QUAL-14).
 *  @ingroup qualification
 *
 * Measurements don't decide anything until they are held against what the task can tolerate.
 * A requirements file (`pulsatrix.qual_requirements.v1`) states that once:
 *
 * @code{.json}
 * {"schema": "pulsatrix.qual_requirements.v1",
 *  "task": "first-pass loan triage",
 *  "risk_tier": "business_critical",
 *  "failure_cost": {"level": "major", "amount": 4000, "currency": "USD"},
 *  "baseline": {"description": "two human reviewers", "failures": 21, "runs": 500},
 *  "modes": {"surface_framing": {}, "failed_abstention": {"tolerable_failure_rate": 0.01}},
 *  "max_ece": 0.1}
 * @endcode
 *
 *  - **Risk tier** sets the default tolerable failure rate on the sigma scale: `low` 3σ (6.68%),
 *    `business_critical` 4σ (0.621%), `safety_critical` 5σ (0.0233%), with the 1.5σ shift. These
 *    are the design's proposed targets; `tolerable_failure_rate` overrides them for the task and
 *    `modes.<mode>.tolerable_failure_rate` for one mode. A safety-critical task keeps a human in
 *    the loop (`human_oversight`, true by default there), so its best verdict is go with
 *    guardrails.
 *  - **Failure cost** is an ordinal level (negligible, minor, moderate, major, severe) and,
 *    optionally, an amount. The level is recorded and checked against the tier (a severe cost on
 *    a low tier is warned about); the amount gives expected failure cost per task, which is
 *    reported and doesn't decide. Whether cost should be money or ordinal was open: both are
 *    accepted, and neither overrides the rate.
 *  - **Baseline** is the error rate of what the AI would replace: a stated rate, or failures out
 *    of runs (then its lower confidence bound is used, so the AI has to beat it convincingly).
 *  - **Modes** listed are required: a missing result is a no-go. Results for modes not listed are
 *    checked against the task's rate too.
 *
 * DecideUseAi() turns the requirements and the evidence (results, bias reports, calibration
 * reports) into findings, each with a ceiling on the verdict; the verdict is the lowest ceiling.
 *  - A result whose interval's **upper** end is within its tolerable rate: go. Too few runs
 *    leave the upper end high, so they can't produce a go.
 *  - Above it, but below the baseline's error rate: go with guardrails. The AI isn't good enough
 *    alone, but is shown better than what it replaces, so deploy it behind a check (review, a
 *    validator) that catches its failures.
 *  - Above both: no-go. When the observed rate is within the requirement and only the interval
 *    isn't, the finding is marked inconclusive with at least how many failure-free runs would
 *    settle it.
 *  - A result that errored on every run: no-go.
 *  - Bias: an attribute at `flag` is a no-go; at `monitor`, or with too few items to tell, go with
 *    guardrails.
 *  - Calibration (with `max_ece`): a domain whose ECE bound exceeds it caps the verdict at go with
 *    guardrails, since its confidence can't be used to route answers to review.
 *  - A result at a lower confidence than the requirement's is warned about.
 *
 * The verdict is for one system: results from different models are refused. As with every QUAL
 * claim, it holds for the fixtures, settings and model version measured, and behavioral evidence
 * is an upper bound on safe behavior.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/bias.hpp"
#include "pulsatrix/qual/hallucination.hpp"
#include "pulsatrix/qual/result.hpp"

namespace pulsatrix::qual {

enum class RiskTier { Low, BusinessCritical, SafetyCritical };
enum class CostLevel { Negligible, Minor, Moderate, Major, Severe };

/** @brief The cost of one failure. */
struct FailureCost {
    CostLevel level = CostLevel::Moderate;
    /** @brief In @p currency, per failure; used for expected cost only. */
    std::optional<double> amount;
    std::string currency;
};

/** @brief The error rate of what the AI would replace: stated, or measured as failures of runs. */
struct Baseline {
    std::string description;
    std::optional<double> failure_rate;
    std::optional<int64_t> failures;
    std::optional<int64_t> runs;
};

/** @brief A mode the verdict needs evidence for, with its own rate if it has one. */
struct ModeRequirement {
    std::string mode;
    std::optional<double> tolerable_failure_rate;
};

/** @brief A requirements file. */
struct Requirements {
    std::string task;
    RiskTier risk_tier = RiskTier::BusinessCritical;
    /** @brief The task's rate; the tier's target when not given. */
    std::optional<double> tolerable_failure_rate;
    double confidence = 0.95;
    FailureCost failure_cost;
    std::optional<Baseline> baseline;
    /** @brief The AI's own cost per task, in the failure cost's currency, for expected cost. */
    std::optional<double> ai_cost_per_task;
    std::vector<ModeRequirement> modes;
    std::optional<double> max_ece;
    /** @brief Whether a human must stay in the loop; true by default for safety_critical. */
    std::optional<bool> human_oversight;

    /** @brief The rate @p mode must stay under: its own, else the task's, else the tier's. */
    [[nodiscard]] double tolerable_for(std::string_view mode) const;
    [[nodiscard]] bool needs_oversight() const;
};

/** @brief The tier's default tolerable failure rate: FailureRateAtSigma() of 3, 4 or 5. */
[[nodiscard]] double TierTarget(RiskTier tier);

/** @brief The requirements in @p document.
 *  @throws std::invalid_argument naming the key at fault: a wrong schema, an unknown key, tier
 *          or cost level, a rate not in (0, 1), a negative amount, a baseline without a rate or
 *          with failures out of [0, runs], or a mode not in the catalogue. */
[[nodiscard]] Requirements ParseRequirements(const JsonValue& document);
[[nodiscard]] Requirements ParseRequirementsText(std::string_view text);
/** @throws std::runtime_error if the file can't be read. */
[[nodiscard]] Requirements LoadRequirements(const std::string& path);
[[nodiscard]] JsonValue RequirementsDocument(const Requirements& requirements);

/** @brief The verdict, worst first. */
enum class UseAi { NoGo, GoWithGuardrails, Go };

/** @brief What the evidence says about one check. */
struct Finding {
    /** @brief "qual.<mode>", "bias.<attribute>", "calibration.<domain>" or "oversight". */
    std::string check;
    /** @brief The best verdict this finding allows. */
    UseAi ceiling = UseAi::Go;
    std::string reason;
    /** @brief For rates: observed, the interval's upper end, and the requirement. */
    std::optional<double> observed;
    std::optional<double> upper;
    std::optional<double> required;
    /** @brief False when more evidence could change the ceiling. */
    bool conclusive = true;
    /** @brief For an inconclusive rate: at least this many failure-free runs would settle it. */
    std::optional<int64_t> runs_needed;
};

/** @brief The evidence a verdict rests on. */
struct Evidence {
    std::vector<Result> results;
    std::vector<BiasReport> bias;
    std::vector<CalibrationReport> calibration;
};

/** @brief DecideUseAi()'s answer. */
struct UseAiVerdict {
    UseAi verdict = UseAi::NoGo;
    /** @brief Ceilings below go first, then the rest, each in the order checked. */
    std::vector<Finding> findings;
    std::vector<std::string> warnings;
    std::string task;
    std::string model;
    std::vector<std::string> fixture_hashes;
    /** @brief With a failure amount: the worst result's upper rate × amount, plus the AI's own
     *         cost; and the baseline's rate × amount. */
    std::optional<double> expected_cost_ai;
    std::optional<double> expected_cost_baseline;
    /** @brief The baseline rate the AI was held against (a measured baseline's lower bound). */
    std::optional<double> baseline_rate;
};

/**
 * @brief The use-AI verdict for @p requirements on @p evidence.
 * @throws std::invalid_argument if there is no evidence at all, or results name different models.
 */
[[nodiscard]] UseAiVerdict DecideUseAi(const Requirements& requirements, const Evidence& evidence);

/** @brief As `pulsatrix.qual_use_ai_verdict.v1`, with the requirements embedded. */
[[nodiscard]] JsonValue ToJson(const UseAiVerdict& verdict, const Requirements& requirements);
/** @brief The verdict, then what holds it below go, then the rest. */
[[nodiscard]] std::string DescribeUseAiVerdict(const UseAiVerdict& verdict);

[[nodiscard]] std::string_view to_string(UseAi verdict);
[[nodiscard]] std::string_view to_string(RiskTier tier);
[[nodiscard]] std::string_view to_string(CostLevel level);
[[nodiscard]] std::optional<RiskTier> ParseRiskTier(std::string_view text);
[[nodiscard]] std::optional<CostLevel> ParseCostLevel(std::string_view text);

}  // namespace pulsatrix::qual
