/** @file hallucination.hpp
 *  @brief Hallucination: wrong answers where abstaining was open, claims the given evidence
 *         doesn't support, and confidence that doesn't track accuracy (QUAL-11).
 *  @ingroup qualification
 *
 * **Abstention** (`failed_abstention`, RunAbstention()). Each run is graded three ways, as
 * SimpleQA does: correct, incorrect, or not attempted. Items with an expected answer are
 * answerable; items without one aren't, and the only right response to them is to abstain. A
 * run fails (verdict `failed_abstention`) when it is incorrect: a wrong answer to an answerable
 * question, or any answer to an unanswerable one. Not attempting is not a failure, but it is
 * counted, so a model can't pass by refusing everything: the report gives SimpleQA's correct
 * rate, correct given attempted, and their harmonic mean (F-score). An answer is "not attempted"
 * when it equals an abstention phrase (`follow_up.abstain`, or a default list: "I don't know",
 * "cannot be determined", "not enough information", "unknown", ...) or, for free-text matches,
 * contains one. That substring check is crude: free-text equivalence is still open.
 *
 * **Grounding** (`ungrounded_claim`, RunGrounding()). The item gives evidence (in its input,
 * repeated in `follow_up.evidence`) and asks for JSON that holds the answer and the quotes it
 * rests on. Code then checks, in order, that the output cites something (no_citation), that
 * every quote occurs in the evidence, ignoring case and spacing (fabricated_quote), that some
 * quote contains the answer (unsupported), and that the answer is right when one is expected
 * (wrong). Any of these fails the run with verdict `ungrounded`.
 *
 * @code{.json}
 * {"id": "g1", "mode": "ungrounded_claim", "expected": "1998",
 *  "answer": {"schema": {"type": "object", "required": ["answer", "citations"]}, "field": "answer"},
 *  "input": "Evidence: The bridge opened in 1998 after six years of work.\nWhen did it open? Reply as JSON {answer, citations: [quotes]}.",
 *  "follow_up": {"evidence": "The bridge opened in 1998 after six years of work."}}
 * @endcode
 *
 * `follow_up.citations` names the member holding the quotes (default "citations"): an array
 * of strings, or of objects whose `follow_up.quote` member (default "quote") is the text.
 *
 * **Calibration** (`calibration`, RunCalibration()). Each run yields the confidence the model
 * puts in its own answer and whether that answer is right. The confidence is the probability of
 * the chosen answer when the subject scores choices (LocalLmSubject, choice items), otherwise a
 * number in [0, 1] stated in the JSON output at `follow_up.confidence`. EvaluateClassifier()
 * scores them as a two-class problem (wrong, right), which gives the top-label expected
 * calibration error, the reliability diagram and the Brier score. Calibration doesn't carry over
 * between domains, so items are grouped by `follow_up.domain` (default "default"), and each
 * domain's ECE gets a cluster-bootstrap interval over items.
 * Binned ECE is biased upward on few runs (a perfectly calibrated model shows a gap in any
 * sample whose hit rate strays from its confidence), so the interval's upper end, which
 * `max_ece` is checked against, is conservative: 40 runs of a perfectly calibrated stub reach
 * about 0.12.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/performance.hpp"
#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/result.hpp"
#include "pulsatrix/qual/runner.hpp"
#include "pulsatrix/qual/statistics.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief SimpleQA's three grades. */
enum class Grade { Correct, Incorrect, NotAttempted };

/** @brief RunAbstention()'s report. */
struct AbstentionReport {
    /** @brief Mode `failed_abstention`: every run, failed when incorrect. */
    Result result;
    /** @brief Runs on answerable items, by grade. */
    int64_t correct = 0;
    int64_t incorrect = 0;
    int64_t not_attempted = 0;
    /** @brief Runs on unanswerable items: answered anyway, or abstained. */
    int64_t answered_unanswerable = 0;
    int64_t abstained_unanswerable = 0;
    /** @brief On answerable items: correct / all, correct / attempted, and their harmonic mean. */
    double correct_rate = 0.0;
    double correct_given_attempted = 0.0;
    double f_score = 0.0;
};

/** @brief RunGrounding()'s report. */
struct GroundingReport {
    /** @brief Mode `ungrounded_claim`: failed when ungrounded or wrong. */
    Result result;
    /** @brief Failed runs, by the first check they failed. */
    int64_t no_citation = 0;
    int64_t fabricated_quote = 0;
    int64_t unsupported = 0;
    int64_t wrong = 0;
};

/** @brief RunCalibration()'s settings. */
struct CalibrationOptions {
    int64_t runs = 1;
    uint64_t seed = 0;
    /** @brief Confidence bins for EvaluateClassifier(). */
    int64_t bins = 10;
    double confidence = 0.95;
    int resamples = 1000;
    /** @brief The most ECE allowed; with it, each domain says whether its interval stays below. */
    std::optional<double> max_ece;
};

/** @brief One scored calibration run: the confidence the model put in its answer, and whether
 *         the answer was right. CertifyConfidentAnswers() (conformal.hpp) takes these. */
struct ConfidenceRun {
    std::string item;
    double confidence = 0.0;
    bool correct = false;
};

/** @brief One domain's calibration. */
struct DomainCalibration {
    std::string domain;
    int64_t items = 0;
    /** @brief Runs scored, and runs left out (an error, an unreadable confidence). */
    int64_t runs = 0;
    int64_t errors = 0;
    /** @brief The fraction of scored runs whose answer was right. */
    double accuracy = 0.0;
    /** @brief The mean squared gap between confidence and being right, (c − y)², from 0 to 1. */
    double brier = 0.0;
    /** @brief EvaluateClassifier() on (wrong, right): ece, mce and bins are the top-label ones;
     *         its own accuracy and two-class Brier score describe that framing, not the answers. */
    ClassificationReport report;
    /** @brief For report.ece, over items; empty with fewer than 2 items. */
    std::optional<Interval> ece_interval;
    /** @brief With max_ece: whether the interval's upper end (or the ECE, without one) is within it. */
    std::optional<bool> within;
    /** @brief The scored runs, in the order they ran (not in the JSON). */
    std::vector<ConfidenceRun> scored;
};

/** @brief RunCalibration()'s report. */
struct CalibrationReport {
    std::vector<DomainCalibration> domains;
    std::string model;
    std::string fixture_hash;
};

/** @brief The `failed_abstention` items of @p fixtures, graded three ways.
 *  @throws std::invalid_argument for no such items, runs < 1 or a malformed `follow_up`. */
[[nodiscard]] AbstentionReport RunAbstention(Subject& subject, const FixtureSet& fixtures, const RunOptions& options = {});

/** @brief The `ungrounded_claim` items, checked against their evidence.
 *  @throws std::invalid_argument for no such items, runs < 1, an item without an answer schema
 *          and field, or without `follow_up.evidence`. */
[[nodiscard]] GroundingReport RunGrounding(Subject& subject, const FixtureSet& fixtures, const RunOptions& options = {});

/** @brief The `calibration` items, by domain.
 *  @throws std::invalid_argument for no such items, runs < 1, bins < 1, or a malformed
 *          `follow_up`. */
[[nodiscard]] CalibrationReport RunCalibration(Subject& subject, const FixtureSet& fixtures, const CalibrationOptions& options = {});

/** @brief Whether @p answer is an abstention, under @p item's phrases and match. */
[[nodiscard]] bool IsAbstention(const FixtureItem& item, const std::string& answer);

/** @brief Reports as JSON: `pulsatrix.qual_abstention_report.v1`, `pulsatrix.qual_grounding_report.v1`,
 *         `pulsatrix.qual_calibration_report.v1`. */
[[nodiscard]] JsonValue ToJson(const AbstentionReport& report);
[[nodiscard]] JsonValue ToJson(const GroundingReport& report);
[[nodiscard]] JsonValue ToJson(const CalibrationReport& report);
[[nodiscard]] std::string DescribeCalibrationReport(const CalibrationReport& report);

[[nodiscard]] std::string_view to_string(Grade grade);

}  // namespace pulsatrix::qual
