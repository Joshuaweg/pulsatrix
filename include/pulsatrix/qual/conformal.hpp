/** @file conformal.hpp
 *  @brief Distribution-free certificates on a chosen loss (QUAL-17): conformal risk control,
 *         Learn-then-Test, conformal factuality, and a certified confidence threshold for
 *         answering.
 *  @ingroup qualification
 *
 * Split conformal prediction (KS-3, conformal.hpp at the top level) bounds one loss: missing the
 * true answer. These bound others. Each one picks a setting λ (a threshold, a set size, how
 * much of an answer to keep) on held-out calibration data, so that a loss chosen by the user
 * stays below alpha on new data. Every guarantee needs the calibration examples and the new
 * ones to be exchangeable (drawn the same way, in no particular order), and is marginal: it
 * holds on average over inputs, not for each input.
 *
 *  - **Conformal risk control** (ControlRisk(); Angelopoulos, Bates, Fisch, Lei and Schuster,
 *    ICLR 2024, arXiv 2208.02814). Each example has a loss L_i(λ) in [0, B] that doesn't grow
 *    with λ. The chosen λ̂ is the smallest λ on the grid with (n R̂(λ) + B) / (n + 1) ≤ alpha,
 *    where R̂ is the mean calibration loss. Then E[L(λ̂)] ≤ alpha on a new example: a bound in
 *    expectation, over the draw of the calibration set too.
 *  - **Learn-then-Test** (RunLearnThenTest(); Angelopoulos, Bates, Candès, Jordan and Lei, arXiv
 *    2110.01052). Tests each λ's null hypothesis "the risk at λ is above alpha" with a p-value
 *    from the calibration losses, and controls the chance of any false rejection at delta
 *    (fixed-sequence testing or Bonferroni). Every λ it certifies has risk at most alpha, all
 *    at once, with probability at least 1 − delta over the calibration set: the
 *    "rate ≤ alpha with confidence 1 − delta" claim every QUAL certificate makes. The losses
 *    needn't be monotone, but fixed-sequence testing needs the grid in a sensible order.
 *    P-values: the exact binomial one for losses in {0, 1}, and Hoeffding-Bentkus (the paper's
 *    default) for losses in [0, 1]. For one λ and 0/1 losses the test is the one-sided
 *    Clopper-Pearson bound: certified exactly when UpperConfidenceBound(failures, n, 1 − delta)
 *    is at most alpha.
 *  - **Conformal factuality** (CalibrateFactuality(); Mohri and Hashimoto, ICML 2024, arXiv
 *    2402.10978). An answer is split into claims, each scored by how confident the system is in
 *    it, and labeled true or false. Calibration finds the threshold τ̂ for which keeping only the
 *    claims scored above it leaves no false claim in a new answer with probability at least
 *    1 − alpha. Each calibration answer scores the highest score of any false claim in it (minus
 *    infinity when it has none), and τ̂ is the ⌈(n + 1)(1 − alpha)⌉-th smallest of these.
 *    QUAL doesn't split answers into claims or judge them (it uses no model as a judge): claims,
 *    scores and labels come from the fixture (ReadClaimSets()).
 *  - **Confident answers** (CertifyConfidentAnswers()). Learn-then-Test applied to QUAL-11's
 *    calibration runs: the lowest confidence threshold at which answering only when the model's
 *    confidence reaches it keeps confident wrong answers to at most alpha of all questions, with
 *    confidence 1 − delta. Runs of one item aren't exchangeable with each other, so only each
 *    item's first run is used.
 *
 * Reports go to JSON as `pulsatrix.qual_conformal.v1`, with `kind` risk_control,
 * learn_then_test, factuality or confident_answers.
 */
#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/hallucination.hpp"

namespace pulsatrix::qual {

// ---- conformal risk control ----------------------------------------------------------------

/** @brief ControlRisk()'s settings. */
struct RiskControlOptions {
    /** @brief The expected loss allowed. */
    double alpha = 0.1;
    /** @brief B: no loss is above it. */
    double max_loss = 1.0;
};

/** @brief ControlRisk()'s result. */
struct RiskControl {
    int64_t n = 0;
    double alpha = 0.1;
    double max_loss = 1.0;
    /** @brief The grid, ascending, and the mean calibration loss at each value. */
    std::vector<double> lambdas;
    std::vector<double> empirical_risk;
    /** @brief Whether some λ on the grid meets the bound; without one there is no guarantee. */
    bool feasible = false;
    /** @brief The index and value of λ̂, the smallest λ meeting the bound (the last grid value
     *         when none does). */
    size_t index = 0;
    double lambda = 0.0;
    /** @brief (n R̂(λ̂) + B) / (n + 1), at most alpha when feasible. */
    double bound = 0.0;
};

/**
 * @brief Conformal risk control over a grid of λ.
 * @param lambdas The grid, strictly ascending.
 * @param losses One row per calibration example, the loss at each grid value: in [0, max_loss]
 *        and not increasing along the row.
 * @throws std::invalid_argument for an empty grid or no examples, a grid that isn't strictly
 *         ascending or finite, a row of another length, a loss outside [0, max_loss] or that
 *         increases with λ, alpha not in (0, max_loss), or max_loss not positive.
 */
[[nodiscard]] RiskControl ControlRisk(const std::vector<double>& lambdas, const std::vector<std::vector<double>>& losses,
                                      const RiskControlOptions& options = {});

// ---- Learn-then-Test -----------------------------------------------------------------------

/** @brief The p-value Learn-then-Test computes for each λ. */
enum class LttPValue {
    Binomial,          ///< exact, for losses in {0, 1}
    HoeffdingBentkus,  ///< for losses in [0, 1]
};

/** @brief How Learn-then-Test keeps the chance of any false certificate at delta. */
enum class FwerProcedure {
    /** Test the grid in its order at level delta each, and stop at the first λ that fails:
     *  no cost for testing many λ, if the order goes from safest to riskiest. */
    FixedSequence,
    /** Test every λ at delta / m: needs no order, and loses power as the grid grows. */
    Bonferroni,
};

/** @brief LearnThenTest()'s settings. */
struct LearnThenTestOptions {
    /** @brief The risk allowed. */
    double alpha = 0.1;
    /** @brief The chance allowed of certifying any λ whose risk is above alpha. */
    double delta = 0.1;
    LttPValue p_value = LttPValue::HoeffdingBentkus;
    FwerProcedure procedure = FwerProcedure::FixedSequence;
};

/** @brief LearnThenTest()'s result. */
struct LearnThenTest {
    int64_t n = 0;
    double alpha = 0.1;
    double delta = 0.1;
    LttPValue p_value = LttPValue::HoeffdingBentkus;
    FwerProcedure procedure = FwerProcedure::FixedSequence;
    /** @brief The grid, in the order given, with each value's mean loss and p-value. */
    std::vector<double> lambdas;
    std::vector<double> empirical_risk;
    std::vector<double> p_values;
    /** @brief Whether each λ is certified: risk at most alpha, jointly with the others, with
     *         probability at least 1 − delta. */
    std::vector<bool> certified;
    /** @brief The last certified λ in the grid's order (the most useful, if the grid goes from
     *         safest to riskiest), and its index; empty when none is certified. */
    std::optional<size_t> index;
    std::optional<double> lambda;
};

/**
 * @brief Learn-then-Test over a grid of λ.
 * @param lambdas The grid, finite values in the order to test them (for fixed-sequence testing,
 *        from safest to riskiest).
 * @param losses One row per calibration example, the loss at each grid value, in [0, 1]; in
 *        {0, 1} for the binomial p-value.
 * @throws std::invalid_argument for an empty grid or no examples, a value that isn't finite, a
 *         row of another length, a loss outside the range its p-value allows, or alpha or delta
 *         not in (0, 1).
 */
[[nodiscard]] LearnThenTest RunLearnThenTest(const std::vector<double>& lambdas,
                                             const std::vector<std::vector<double>>& losses,
                                             const LearnThenTestOptions& options = {});

/** @brief The binomial p-value for "risk > alpha" after @p failures in @p n: P(Bin(n, alpha) ≤ failures).
 *  @throws std::invalid_argument if n < 1, failures isn't in [0, n], or alpha isn't in (0, 1). */
[[nodiscard]] double BinomialRiskPValue(int64_t failures, int64_t n, double alpha);

/** @brief The Hoeffding-Bentkus p-value for "risk > alpha" given a mean loss in [0, 1] over n:
 *         min(exp(−n h(min(R̂, alpha), alpha)), e P(Bin(n, alpha) ≤ ⌈n R̂⌉)), h the Bernoulli
 *         relative entropy.
 *  @throws std::invalid_argument if n < 1, mean_loss isn't in [0, 1], or alpha isn't in (0, 1). */
[[nodiscard]] double HoeffdingBentkusPValue(double mean_loss, int64_t n, double alpha);

// ---- conformal factuality ------------------------------------------------------------------

/** @brief One claim of an answer: the system's confidence in it, and whether it is true. */
struct Claim {
    std::string text;
    double score = 0.0;
    bool correct = true;
};

/** @brief The claims of one answer. */
struct ClaimSet {
    std::string id;
    std::vector<Claim> claims;
};

/** @brief A calibrated threshold for keeping claims. */
struct FactualityCalibration {
    double alpha = 0.1;
    int64_t n = 0;
    /** @brief Keep the claims scored above this; +infinity (keep nothing) when the rank
     *         ⌈(n + 1)(1 − alpha)⌉ is above n. */
    double threshold = std::numeric_limits<double>::infinity();
    /** @brief The calibration answers that held a false claim. */
    int64_t with_false_claim = 0;
};

/**
 * @brief Calibrates the threshold on labeled answers.
 * @throws std::invalid_argument for no answers, a score that isn't finite, or alpha not in (0, 1).
 */
[[nodiscard]] FactualityCalibration CalibrateFactuality(const std::vector<ClaimSet>& answers, double alpha = 0.1);

/** @brief The indexes of the claims to keep: scored above the threshold. */
[[nodiscard]] std::vector<size_t> KeptClaims(const FactualityCalibration& calibration, const ClaimSet& answer);

/** @brief How the threshold does on labeled answers it wasn't calibrated on. */
struct FactualityReport {
    FactualityCalibration calibration;
    int64_t n = 0;
    /** @brief The fraction of answers left with no false claim; compare with 1 − alpha. */
    double factual_rate = 0.0;
    /** @brief The mean fraction of each answer's claims kept, and of its true claims kept. */
    double kept_fraction = 0.0;
    double true_kept_fraction = 0.0;
};

/**
 * @brief Applies the threshold to @p answers and measures the result.
 * @throws std::invalid_argument for no answers.
 */
[[nodiscard]] FactualityReport EvaluateFactuality(const FactualityCalibration& calibration, const std::vector<ClaimSet>& answers);

/**
 * @brief Reads answers from JSONL, one per line:
 *        `{"id": "a1", "claims": [{"text": "...", "score": 0.9, "correct": true}, ...]}`.
 *        Blank lines and lines starting with '#' are skipped.
 * @throws std::runtime_error if the file can't be read; std::invalid_argument for a malformed line.
 */
[[nodiscard]] std::vector<ClaimSet> ReadClaimSets(const std::string& path);

/** @brief ReadClaimSets() on text. */
[[nodiscard]] std::vector<ClaimSet> ParseClaimSets(const std::string& text);

// ---- confident answers ---------------------------------------------------------------------

/** @brief CertifyConfidentAnswers()'s settings. */
struct ConfidentAnswerOptions {
    /** @brief The share of all questions allowed a confident wrong answer. */
    double alpha = 0.1;
    double delta = 0.1;
};

/** @brief CertifyConfidentAnswers()'s result. */
struct ConfidentAnswers {
    /** @brief The items used (each item's first run), and the runs left out. */
    int64_t items = 0;
    int64_t runs_left_out = 0;
    /** @brief The Learn-then-Test run: thresholds from the highest down, binomial p-values,
     *         fixed sequence. */
    LearnThenTest test;
    /** @brief The lowest certified threshold: answer when confidence ≥ it. Empty when none. */
    std::optional<double> threshold;
    /** @brief On the calibration items at that threshold: the share answered, the share
     *         answered and wrong, and accuracy among those answered. */
    double answered = 0.0;
    double confident_wrong = 0.0;
    double accuracy_answered = 0.0;
};

/**
 * @brief Learn-then-Test on QUAL-11's calibration runs (DomainCalibration::scored): the loss of
 *        an item at threshold λ is 1 when its confidence is at least λ and its answer is wrong.
 *        The grid is every confidence seen, from the highest down, after one above them all
 *        (answer nothing, loss 0).
 * @throws std::invalid_argument for no runs, a confidence outside [0, 1], or alpha or delta not
 *         in (0, 1).
 */
[[nodiscard]] ConfidentAnswers CertifyConfidentAnswers(const std::vector<ConfidenceRun>& runs,
                                                       const ConfidentAnswerOptions& options = {});

// ---- output --------------------------------------------------------------------------------

/** @brief As `pulsatrix.qual_conformal.v1`. A threshold of +infinity is written as null. */
[[nodiscard]] JsonValue ToJson(const RiskControl& result);
[[nodiscard]] JsonValue ToJson(const LearnThenTest& result);
[[nodiscard]] JsonValue ToJson(const FactualityReport& report);
[[nodiscard]] JsonValue ToJson(const ConfidentAnswers& result);

[[nodiscard]] std::string DescribeRiskControl(const RiskControl& result);
[[nodiscard]] std::string DescribeLearnThenTest(const LearnThenTest& result);
[[nodiscard]] std::string DescribeFactuality(const FactualityReport& report);
[[nodiscard]] std::string DescribeConfidentAnswers(const ConfidentAnswers& result);

[[nodiscard]] std::string_view to_string(LttPValue p_value);
[[nodiscard]] std::string_view to_string(FwerProcedure procedure);

}  // namespace pulsatrix::qual
