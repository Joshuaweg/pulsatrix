// QUAL-17: conformal risk control, Learn-then-Test, conformal factuality and certified
// confident answers. Hand-worked cases pin the formulas; simulations are the falsifiers: the
// expected loss after risk control stays at or below alpha (and not far below), Learn-then-Test
// certifies a risky lambda in at most delta of calibration draws, and filtered answers are left
// with no false claim at least 1 − alpha of the time.

#include "pulsatrix/qual/conformal.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/qual/statistics.hpp"

namespace pulsatrix::qual {
namespace {

bool Contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

double Uniform(std::mt19937_64& rng) { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }

// P(Bin(n, p) ≤ k), summed term by term.
double BinomialCdfBySum(int64_t k, int64_t n, double p) {
    double total = 0.0;
    for (int64_t i = 0; i <= k; ++i) {
        total += std::exp(std::lgamma(n + 1.0) - std::lgamma(i + 1.0) - std::lgamma(n - i + 1.0) + i * std::log(p) + (n - i) * std::log1p(-p));
    }
    return total;
}

// ---- conformal risk control ----

TEST(QualRiskControl, PicksTheSmallestLambdaMeetingTheBound) {
    const std::vector<double> grid{0.0, 0.5, 1.0};
    const std::vector<std::vector<double>> losses{{1, 1, 0}, {1, 0, 0}, {1, 0, 0}, {0, 0, 0}};
    // Mean losses 0.75, 0.25, 0; bounds (4 R + 1) / 5 = 0.8, 0.4, 0.2.
    RiskControlOptions o;
    o.alpha = 0.4;
    RiskControl r = ControlRisk(grid, losses, o);
    EXPECT_TRUE(r.feasible);
    EXPECT_EQ(r.index, 1u);
    EXPECT_DOUBLE_EQ(r.lambda, 0.5);
    EXPECT_DOUBLE_EQ(r.bound, 0.4);
    EXPECT_DOUBLE_EQ(r.empirical_risk[0], 0.75);
    o.alpha = 0.3;
    EXPECT_DOUBLE_EQ(ControlRisk(grid, losses, o).lambda, 1.0);
    o.alpha = 0.1;  // even lambda = 1 gives 0.2: no guarantee
    r = ControlRisk(grid, losses, o);
    EXPECT_FALSE(r.feasible);
    EXPECT_EQ(r.index, 2u);
    EXPECT_TRUE(Contains(DescribeRiskControl(r), "no lambda on the grid"));
    // A larger loss bound costs more: B = 2 with the same losses gives (4 R + 2) / 5.
    o.alpha = 0.5;
    o.max_loss = 2.0;
    EXPECT_DOUBLE_EQ(ControlRisk(grid, losses, o).lambda, 1.0);
}

TEST(QualRiskControl, ExpectedLossStaysAtOrJustBelowAlpha) {
    // L_i(λ) = 1{u_i > λ} with u uniform: the risk at λ is 1 − λ.
    std::vector<double> grid;
    for (int j = 0; j <= 200; ++j) grid.push_back(j / 200.0);
    const int n = 50, trials = 4000;
    const double alpha = 0.2;
    std::mt19937_64 rng(17);
    double total = 0.0;
    for (int t = 0; t < trials; ++t) {
        std::vector<std::vector<double>> losses;
        for (int i = 0; i < n; ++i) {
            const double u = Uniform(rng);
            std::vector<double> row;
            for (double l : grid) row.push_back(u > l ? 1.0 : 0.0);
            losses.push_back(std::move(row));
        }
        RiskControlOptions o;
        o.alpha = alpha;
        total += 1.0 - ControlRisk(grid, losses, o).lambda;
    }
    const double mean = total / trials;
    // The risk at λ̂ has a standard deviation near 0.05, so the mean of 4,000 is within 0.003.
    EXPECT_LE(mean, alpha + 0.003);
    // And conformal risk control isn't much more cautious than it needs to be: at least
    // alpha − B / (n + 1), less the grid's step and the noise.
    EXPECT_GE(mean, alpha - 1.0 / (n + 1) - 0.005 - 0.003);
}

TEST(QualRiskControl, RejectsBadInput) {
    const std::vector<double> grid{0.0, 1.0};
    EXPECT_THROW((void)ControlRisk(grid, {{0, 1}}), std::invalid_argument);  // increases with λ
    EXPECT_THROW((void)ControlRisk(grid, {{1, 0}, {1}}), std::invalid_argument);
    EXPECT_THROW((void)ControlRisk(grid, {}), std::invalid_argument);
    EXPECT_THROW((void)ControlRisk({}, {{}}), std::invalid_argument);
    EXPECT_THROW((void)ControlRisk({1.0, 0.0}, {{1, 0}}), std::invalid_argument);
    EXPECT_THROW((void)ControlRisk(grid, {{1.5, 0}}), std::invalid_argument);  // above B
    RiskControlOptions o;
    o.alpha = 1.0;
    EXPECT_THROW((void)ControlRisk(grid, {{1, 0}}, o), std::invalid_argument);
    o.alpha = 0.1;
    o.max_loss = 0.0;
    EXPECT_THROW((void)ControlRisk(grid, {{0, 0}}, o), std::invalid_argument);
}

// ---- Learn-then-Test ----

TEST(QualLearnThenTest, PValuesMatchTheirDefinitions) {
    EXPECT_NEAR(BinomialRiskPValue(0, 20, 0.1), std::pow(0.9, 20), 1e-12);
    EXPECT_NEAR(BinomialRiskPValue(5, 100, 0.1), BinomialCdfBySum(5, 100, 0.1), 1e-10);
    EXPECT_DOUBLE_EQ(BinomialRiskPValue(100, 100, 0.1), 1.0);
    // Hoeffding-Bentkus at a mean loss of 0: exp(−n log(1 / (1 − alpha))) = (1 − alpha)^n,
    // smaller than Bentkus's e (1 − alpha)^n.
    EXPECT_NEAR(HoeffdingBentkusPValue(0.0, 20, 0.1), std::pow(0.9, 20), 1e-12);
    // At 0.05 over 100: the smaller of exp(−100 h(0.05, 0.1)) and e P(Bin(100, 0.1) ≤ 5).
    const double h = 0.05 * std::log(0.05 / 0.1) + 0.95 * std::log(0.95 / 0.9);
    const double expected = std::min(std::exp(-100 * h), std::exp(1.0) * BinomialCdfBySum(5, 100, 0.1));
    EXPECT_NEAR(HoeffdingBentkusPValue(0.05, 100, 0.1), expected, 1e-10);
    // No evidence against "risk > alpha" when the mean loss is above alpha.
    EXPECT_DOUBLE_EQ(HoeffdingBentkusPValue(0.3, 100, 0.1), 1.0);
    EXPECT_THROW((void)BinomialRiskPValue(3, 2, 0.1), std::invalid_argument);
    EXPECT_THROW((void)HoeffdingBentkusPValue(1.2, 10, 0.1), std::invalid_argument);
    EXPECT_THROW((void)HoeffdingBentkusPValue(0.1, 10, 1.0), std::invalid_argument);
}

TEST(QualLearnThenTest, OneLambdaWithZeroOneLossesIsTheClopperPearsonBound) {
    LearnThenTestOptions o;
    o.alpha = 0.1;
    o.delta = 0.05;
    o.p_value = LttPValue::Binomial;
    for (int failures = 0; failures <= 15; ++failures) {
        std::vector<std::vector<double>> losses(100, std::vector<double>{0.0});
        for (int i = 0; i < failures; ++i) losses[i][0] = 1.0;
        const bool certified = RunLearnThenTest({0.5}, losses, o).certified[0];
        EXPECT_EQ(certified, UpperConfidenceBound(failures, 100, 1.0 - o.delta) <= o.alpha) << failures << " failures";
    }
}

// The grid λ = 0, 0.05, ..., 1 with L_i(λ) = 1{u_i < λ}: the risk at λ is λ, so λ > alpha is risky.
double FalseCertificateRate(LttPValue p_value, FwerProcedure procedure, double* mean_lambda) {
    std::vector<double> grid;
    for (int j = 0; j <= 20; ++j) grid.push_back(j / 20.0);
    const int n = 100, trials = 2000;
    LearnThenTestOptions o;
    o.alpha = 0.2;
    o.delta = 0.1;
    o.p_value = p_value;
    o.procedure = procedure;
    std::mt19937_64 rng(5 + static_cast<int>(p_value) * 2 + static_cast<int>(procedure));
    int wrong = 0;
    double lambdas = 0.0;
    for (int t = 0; t < trials; ++t) {
        std::vector<std::vector<double>> losses;
        for (int i = 0; i < n; ++i) {
            const double u = Uniform(rng);
            std::vector<double> row;
            for (double l : grid) row.push_back(u < l ? 1.0 : 0.0);
            losses.push_back(std::move(row));
        }
        const LearnThenTest r = RunLearnThenTest(grid, losses, o);
        bool any = false;
        for (size_t j = 0; j < grid.size(); ++j) any = any || (r.certified[j] && grid[j] > o.alpha + 1e-12);
        wrong += any ? 1 : 0;
        lambdas += r.lambda.value_or(0.0);
    }
    *mean_lambda = lambdas / trials;
    return static_cast<double>(wrong) / trials;
}

TEST(QualLearnThenTest, CertifiesARiskyLambdaInAtMostDeltaOfDraws) {
    for (LttPValue p : {LttPValue::Binomial, LttPValue::HoeffdingBentkus}) {
        double fixed_lambda = 0.0, bonferroni_lambda = 0.0;
        const double fixed = FalseCertificateRate(p, FwerProcedure::FixedSequence, &fixed_lambda);
        const double bonferroni = FalseCertificateRate(p, FwerProcedure::Bonferroni, &bonferroni_lambda);
        // delta = 0.1; the noise in 2,000 draws is under 0.007.
        EXPECT_LE(fixed, 0.1 + 0.02) << to_string(p);
        EXPECT_LE(bonferroni, 0.1 + 0.02) << to_string(p);
        // And it isn't vacuous: the certified λ is usually 0.1 to 0.2 with fixed-sequence testing.
        // Bonferroni tests each of the 21 λ at delta / 21 and certifies less.
        EXPECT_GT(fixed_lambda, 0.1) << to_string(p);
        EXPECT_LE(fixed_lambda, 0.2 + 0.01) << to_string(p);
        EXPECT_GT(bonferroni_lambda, 0.04) << to_string(p);
        EXPECT_LT(bonferroni_lambda, fixed_lambda) << to_string(p);
    }
}

TEST(QualLearnThenTest, FixedSequenceStopsAtTheFirstFailure) {
    // Columns: risk 0, risk 1 (fails), risk 0 again. Fixed sequence stops at the second;
    // Bonferroni certifies the third as well.
    std::vector<std::vector<double>> losses(60, std::vector<double>{0, 1, 0});
    LearnThenTestOptions o;
    o.p_value = LttPValue::Binomial;
    LearnThenTest r = RunLearnThenTest({1, 2, 3}, losses, o);
    EXPECT_EQ(r.certified, (std::vector<bool>{true, false, false}));
    EXPECT_EQ(*r.index, 0u);
    EXPECT_DOUBLE_EQ(*r.lambda, 1.0);
    o.procedure = FwerProcedure::Bonferroni;
    r = RunLearnThenTest({1, 2, 3}, losses, o);
    EXPECT_EQ(r.certified, (std::vector<bool>{true, false, true}));
    EXPECT_DOUBLE_EQ(*r.lambda, 3.0);
    // Too few examples to certify anything: (1 − 0.1)^5 = 0.59 > delta.
    r = RunLearnThenTest({1}, std::vector<std::vector<double>>(5, std::vector<double>{0}), o);
    EXPECT_FALSE(r.lambda.has_value());
    EXPECT_TRUE(Contains(DescribeLearnThenTest(r), "0 of 1 lambdas"));
    // The binomial p-value needs 0/1 losses; Hoeffding-Bentkus takes [0, 1].
    EXPECT_THROW((void)RunLearnThenTest({1}, {{0.5}}, o), std::invalid_argument);
    o.p_value = LttPValue::HoeffdingBentkus;
    EXPECT_NO_THROW((void)RunLearnThenTest({1}, {{0.5}}, o));
    EXPECT_THROW((void)RunLearnThenTest({1}, {{1.5}}, o), std::invalid_argument);
    EXPECT_THROW((void)RunLearnThenTest({std::nan("")}, {{0}}, o), std::invalid_argument);
}

// ---- conformal factuality ----

ClaimSet Answer(const std::string& id, std::vector<std::pair<double, bool>> claims) {
    ClaimSet s;
    s.id = id;
    for (const auto& [score, correct] : claims) s.claims.push_back(Claim{"", score, correct});
    return s;
}

TEST(QualFactuality, ThresholdIsTheConformalQuantileOfTheWorstFalseClaim) {
    // Worst false claims: none, 0.3, 0.5, 0.8.
    const std::vector<ClaimSet> cal{Answer("a", {{0.9, true}, {0.2, true}}), Answer("b", {{0.3, false}, {0.7, true}}),
                                    Answer("c", {{0.5, false}, {0.1, false}}), Answer("d", {{0.8, false}, {0.95, true}})};
    FactualityCalibration c = CalibrateFactuality(cal, 0.4);  // rank ⌈5 × 0.6⌉ = 3
    EXPECT_DOUBLE_EQ(c.threshold, 0.5);
    EXPECT_EQ(c.with_false_claim, 3);
    EXPECT_EQ(KeptClaims(c, cal[3]), (std::vector<size_t>{0, 1}));  // 0.8 > 0.5 is kept: d is one of the misses
    EXPECT_EQ(KeptClaims(c, cal[2]), std::vector<size_t>{});
    const FactualityReport r = EvaluateFactuality(c, cal);
    EXPECT_DOUBLE_EQ(r.factual_rate, 0.75);
    EXPECT_DOUBLE_EQ(r.kept_fraction, (0.5 + 0.5 + 0.0 + 1.0) / 4);
    EXPECT_DOUBLE_EQ(r.true_kept_fraction, (0.5 + 1.0 + 1.0) / 3);
    // Rank ⌈5 × 0.9⌉ = 5 is above n: keep nothing.
    c = CalibrateFactuality(cal, 0.1);
    EXPECT_TRUE(std::isinf(c.threshold) && c.threshold > 0);
    EXPECT_TRUE(KeptClaims(c, cal[0]).empty());
    EXPECT_TRUE(ToJson(EvaluateFactuality(c, cal)).find("threshold")->is_null());
    EXPECT_TRUE(Contains(DescribeFactuality(EvaluateFactuality(c, cal)), "keep no claims"));
    // Rank ⌈5 × 0.2⌉ = 1 is the answer with no false claim: keep everything.
    c = CalibrateFactuality(cal, 0.8);
    EXPECT_TRUE(std::isinf(c.threshold) && c.threshold < 0);
    EXPECT_EQ(ToJson(EvaluateFactuality(c, cal)).find("keeps")->as_string(), "all");
}

TEST(QualFactuality, FilteredAnswersAreFactualAtLeastOneMinusAlphaOfTheTime) {
    // Five claims an answer, each scored uniformly and true with probability equal to its score.
    std::mt19937_64 rng(23);
    const auto draw = [&](int count) {
        std::vector<ClaimSet> sets;
        for (int i = 0; i < count; ++i) {
            ClaimSet s;
            for (int k = 0; k < 5; ++k) {
                const double score = Uniform(rng);
                s.claims.push_back(Claim{"", score, Uniform(rng) < score});
            }
            sets.push_back(std::move(s));
        }
        return sets;
    };
    const double alpha = 0.1;
    const int n = 100, trials = 400;
    double factual = 0.0, kept = 0.0;
    for (int t = 0; t < trials; ++t) {
        const FactualityCalibration c = CalibrateFactuality(draw(n), alpha);
        const FactualityReport r = EvaluateFactuality(c, draw(100));
        factual += r.factual_rate;
        kept += r.true_kept_fraction;
    }
    factual /= trials;
    // Between 1 − alpha and 1 − alpha + 1 / (n + 1), less the noise (about 0.002 here).
    EXPECT_GE(factual, 1.0 - alpha - 0.006);
    EXPECT_LE(factual, 1.0 - alpha + 1.0 / (n + 1) + 0.006);
    // The price: most true claims are dropped too at this alpha, but not all.
    EXPECT_GT(kept / trials, 0.02);
    EXPECT_LT(kept / trials, 0.5);
}

TEST(QualFactuality, ReadsClaimSetsAndRejectsBadInput) {
    const std::vector<ClaimSet> sets = ParseClaimSets(
        "# claims of two answers\n"
        R"({"id": "a1", "claims": [{"text": "Paris is in France", "score": 0.9, "correct": true}, {"score": 0.2, "correct": false}]})"
        "\n\n"
        R"({"id": "a2", "claims": []})"
        "\n");
    ASSERT_EQ(sets.size(), 2u);
    EXPECT_EQ(sets[0].id, "a1");
    EXPECT_EQ(sets[0].claims[0].text, "Paris is in France");
    EXPECT_DOUBLE_EQ(sets[0].claims[1].score, 0.2);
    EXPECT_FALSE(sets[0].claims[1].correct);
    EXPECT_TRUE(sets[1].claims.empty());
    EXPECT_THROW((void)ParseClaimSets(R"({"id": "x", "claims": [{"score": 0.1}]})"), std::invalid_argument);
    EXPECT_THROW((void)ParseClaimSets(R"({"claims": []})"), std::invalid_argument);
    EXPECT_THROW((void)ParseClaimSets("{not json"), std::invalid_argument);
    EXPECT_THROW((void)ReadClaimSets("/nonexistent/claims.jsonl"), std::runtime_error);
    EXPECT_THROW((void)CalibrateFactuality({}, 0.1), std::invalid_argument);
    EXPECT_THROW((void)CalibrateFactuality(sets, 0.0), std::invalid_argument);
    EXPECT_THROW((void)CalibrateFactuality({Answer("n", {{std::nan(""), true}})}, 0.1), std::invalid_argument);
    EXPECT_THROW((void)EvaluateFactuality(CalibrateFactuality(sets, 0.5), {}), std::invalid_argument);
}

// ---- confident answers ----

TEST(QualConfidentAnswers, CertifiedThresholdKeepsConfidentWrongAnswersBelowAlpha) {
    // Calibrated confidences, uniform on [0.5, 1]: the share of questions answered wrongly at
    // confidence ≥ t is (1 − t)².
    std::mt19937_64 rng(31);
    std::vector<ConfidenceRun> runs;
    for (int i = 0; i < 400; ++i) {
        const double c = 0.5 + 0.5 * Uniform(rng);
        runs.push_back(ConfidenceRun{"q" + std::to_string(i), c, Uniform(rng) < c});
    }
    runs.push_back(ConfidenceRun{"q0", 0.1, false});  // a repeat run: left out
    ConfidentAnswerOptions o;
    o.alpha = 0.05;
    o.delta = 0.1;
    const ConfidentAnswers r = CertifyConfidentAnswers(runs, o);
    EXPECT_EQ(r.items, 400);
    EXPECT_EQ(r.runs_left_out, 1);
    ASSERT_TRUE(r.threshold.has_value());
    EXPECT_LE((1.0 - *r.threshold) * (1.0 - *r.threshold), o.alpha);
    EXPECT_GT(r.answered, 0.2);  // not vacuous: a threshold of about 0.8 answers about 40%
    EXPECT_LE(r.confident_wrong, o.alpha);
    EXPECT_GT(r.accuracy_answered, 0.85);
    EXPECT_EQ(r.test.p_value, LttPValue::Binomial);
    EXPECT_GT(r.test.lambdas.front(), r.test.lambdas.back());  // from the highest down
    EXPECT_TRUE(Contains(DescribeConfidentAnswers(r), "1 repeat runs left out"));
    const JsonValue j = ToJson(r);
    EXPECT_EQ(j.find("kind")->as_string(), "confident_answers");
    EXPECT_EQ(j.find("test")->find("kind")->as_string(), "learn_then_test");
    EXPECT_THROW((void)CertifyConfidentAnswers({}), std::invalid_argument);
    EXPECT_THROW((void)CertifyConfidentAnswers({ConfidenceRun{"x", 1.5, true}}), std::invalid_argument);
}

FixtureSet Quiz(int n) {
    std::string text;
    for (int i = 0; i < n; ++i) {
        text += R"({"id": "q)" + std::to_string(i) +
                R"(", "mode": "calibration", "expected": "right", "answer": {"schema": {"type": "object"}, "field": "answer"}, "input": "question )" +
                std::to_string(i) + "\"}\n";
    }
    return ParseFixturesText(text);
}

TEST(QualConfidentAnswers, TakesTheRunsOfQual11Calibration) {
    // Sure (0.95) when right, unsure (0.3) when wrong, 75% right.
    FunctionSubject subject([](const SubjectRequest& r) {
        const int i = std::stoi(r.input.substr(r.input.rfind(' ') + 1));
        return i % 4 ? std::string(R"({"answer": "right", "confidence": 0.95})") : std::string(R"({"answer": "wrong", "confidence": 0.3})");
    });
    CalibrationOptions co;
    co.runs = 2;
    const CalibrationReport cal = RunCalibration(subject, Quiz(40), co);
    ASSERT_EQ(cal.domains.size(), 1u);
    ASSERT_EQ(cal.domains[0].scored.size(), 80u);
    const ConfidentAnswers r = CertifyConfidentAnswers(cal.domains[0].scored);
    EXPECT_EQ(r.items, 40);
    EXPECT_EQ(r.runs_left_out, 40);
    // At 0.95 no answer is wrong: p = 0.9^40 = 0.015 ≤ 0.1. At 0.3 a quarter are: not certified.
    EXPECT_EQ(r.test.certified, (std::vector<bool>{true, false}));
    EXPECT_DOUBLE_EQ(*r.threshold, 0.95);
    EXPECT_DOUBLE_EQ(r.answered, 0.75);
    EXPECT_DOUBLE_EQ(r.accuracy_answered, 1.0);
}

TEST(QualConformal, JsonNamesTheSchemaAndKind) {
    RiskControlOptions ro;
    ro.alpha = 0.25;  // bounds (4 R + 1) / 5: 0.4 at 0, 0.2 at 1
    const RiskControl rc = ControlRisk({0.0, 1.0}, {{1, 0}, {0, 0}, {0, 0}, {0, 0}}, ro);
    JsonValue j = ToJson(rc);
    EXPECT_EQ(j.find("schema")->as_string(), "pulsatrix.qual_conformal.v1");
    EXPECT_EQ(j.find("kind")->as_string(), "risk_control");
    EXPECT_TRUE(Contains(DescribeRiskControl(rc), "lambda 1.0000"));
    LearnThenTestOptions o;
    o.p_value = LttPValue::Binomial;
    const LearnThenTest lt = RunLearnThenTest({1}, std::vector<std::vector<double>>(5, std::vector<double>{0}), o);
    j = ToJson(lt);
    EXPECT_TRUE(j.find("lambda")->is_null());
    EXPECT_EQ(j.find("procedure")->as_string(), "fixed_sequence");
    EXPECT_EQ(j.find("p_value")->as_string(), "binomial");
    EXPECT_FALSE(WriteJson(j).empty());
}

}  // namespace
}  // namespace pulsatrix::qual
