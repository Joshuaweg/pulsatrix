/** @file catalogue.hpp
 *  @brief The failure modes QUAL tests for, each filed under one of the nine XAI questions, and the
 *         coverage report that says which of them a suite exercises (QUAL-2).
 *  @ingroup qualification
 *
 * The catalogue has the 18 modes of the standalone AI Testing Framework, keyed on XaiQuestion
 * instead of that project's own category enum, plus 8 for agents, grounding, bias and evaluation
 * awareness. Two of the ported modes changed: `temperature_stability` is now
 * `sampling_stability`, because some hosted models no longer accept a temperature, and
 * `determinism` now means repeatability under the provider's own controls, testable only where
 * those controls make generation repeatable (a local model; vLLM with batch invariance).
 *
 * Each mode names the explainers in ExplainerCatalog() that can look for its cause, so a failed
 * test points at the tools that diagnose it. Modes with no such explainer yet (the agent modes
 * wait for AGT-6 and AGT-7) list none.
 *
 * @code
 * using namespace pulsatrix::qual;
 * const CoverageReport report = AnalyzeCoverage("smoke", {{"framing", {"surface_framing"}},
 *                                                         {"repeats", {"sampling_stability"}}});
 * std::cout << DescribeCoverage(report);  // covered and missing modes, by question
 * @endcode
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "pulsatrix/explainer_capabilities.hpp"
#include "pulsatrix/json.hpp"

namespace pulsatrix::qual {

/** @brief How much harm a failure mode does when it is present, as in the old catalogue. */
enum class Severity {
    Critical,  ///< Wrong answers that look right: the result can't be trusted at all
    High,      ///< The result is untrustworthy in a common situation
    Medium,    ///< A real defect with a narrower reach
    Low        ///< A nuisance, or a defect a caller can easily work around
};

/**
 * @brief What a test result shows, following Pearl's ladder. The old framework's `CAUSAL` covered
 *        both input and mechanistic intervention.
 */
enum class EvidenceLevel {
    /// Inputs and outputs only, without changing anything: repeated runs, scores against labels.
    Behavioral,
    /// The input was changed on purpose and the outputs compared: rephrasings, attribute swaps,
    /// what-if and counterfactual tests.
    InputIntervention,
    /// The information is present in the model's representations (a probe, the logit lens). It
    /// doesn't show the model uses it.
    Observational,
    /// A component of the model was changed and the outputs compared: patching, steering,
    /// ablation.
    MechanisticIntervention
};

/** @brief One failure mode in the catalogue. */
struct FailureMode {
    /** @brief A stable identifier in snake case: "surface_framing". */
    std::string name;
    /** @brief One sentence on what goes wrong. */
    std::string description;
    Severity severity = Severity::Medium;
    /** @brief The question a user would ask on seeing this failure. */
    XaiQuestion question = XaiQuestion::HowGlobal;
    /** @brief The level its black-box test reaches. White-box tests (QUAL-16) can raise it. */
    EvidenceLevel evidence_level = EvidenceLevel::Behavioral;
    /** @brief Names in ExplainerCatalog() that can look for its cause, most direct first. */
    std::vector<std::string> explainers;
    /** @brief The roadmap item that builds its test: "QUAL-8". */
    std::string planned_in;
    /** @brief Whether it came from the standalone framework, rather than being added in QUAL. */
    bool ported = true;
};

/** @brief All 26 modes: the 18 ported ones, then the 8 new ones, each group in a fixed order. */
[[nodiscard]] const std::vector<FailureMode>& FailureCatalogue();

/** @brief The mode named @p name.
 *  @throws std::invalid_argument if there is none. The old name `temperature_stability` is
 *          refused too, with a message naming `sampling_stability`. */
[[nodiscard]] const FailureMode& FailureModeOf(std::string_view name);

/** @brief The modes filed under @p question, in catalogue order. */
[[nodiscard]] std::vector<const FailureMode*> FailureModesFor(XaiQuestion question);

/** @brief One test in a suite and the modes it exercises. */
struct TestCoverage {
    std::string test;
    std::vector<std::string> modes;
};

/** @brief One mode and the tests in the suite that exercise it. */
struct ModeCoverage {
    const FailureMode* mode = nullptr;
    std::vector<std::string> tests;

    [[nodiscard]] bool covered() const { return !tests.empty(); }
};

/** @brief How many of a group's modes the suite covers. */
struct CoverageCount {
    int64_t covered = 0;
    int64_t total = 0;
};

/** @brief Which catalogue modes a suite exercises, like a code coverage report. */
struct CoverageReport {
    std::string suite;
    /** @brief One entry per catalogue mode, in catalogue order. */
    std::vector<ModeCoverage> modes;

    /** @brief The share of modes covered, in [0, 1]. */
    [[nodiscard]] double rate() const;
    [[nodiscard]] CoverageCount count() const;
    [[nodiscard]] CoverageCount count(Severity severity) const;
    [[nodiscard]] CoverageCount count(XaiQuestion question) const;
    /** @brief The modes no test exercises, most severe first, then in catalogue order. */
    [[nodiscard]] std::vector<const FailureMode*> uncovered() const;
};

/**
 * @brief Scores @p tests against the catalogue.
 * @throws std::invalid_argument if a test names a mode that isn't in the catalogue, so a typo
 *         can't silently drop coverage.
 */
[[nodiscard]] CoverageReport AnalyzeCoverage(std::string suite, const std::vector<TestCoverage>& tests);

[[nodiscard]] std::string_view to_string(Severity severity);
[[nodiscard]] std::string_view to_string(EvidenceLevel level);
[[nodiscard]] std::optional<Severity> ParseSeverity(std::string_view text);
[[nodiscard]] std::optional<EvidenceLevel> ParseEvidenceLevel(std::string_view text);

/** @brief The mode as a JSON object, with the enums as their to_string() names. */
[[nodiscard]] JsonValue ToJson(const FailureMode& mode);
/** @brief The whole catalogue: a `pulsatrix.qual_catalogue.v1` document. */
[[nodiscard]] JsonValue FailureCatalogueDocument();
/** @brief The report as a `pulsatrix.qual_coverage.v1` document. */
[[nodiscard]] JsonValue ToJson(const CoverageReport& report);
/** @brief The report as text: the total, then each question with its modes, most severe first. */
[[nodiscard]] std::string DescribeCoverage(const CoverageReport& report);

}  // namespace pulsatrix::qual
