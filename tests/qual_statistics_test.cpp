// QUAL-1: the statistical core. Intervals, McNemar's test, pass@k and pass^k, the planner and the
// sigma scale are checked against SciPy and statsmodels
// (tools/generate_qual_statistics_reference_values.py). The sequential tools are checked against
// their stated error rates by simulation, and the clustered errors against cases whose answer is
// known.

#include "pulsatrix/qual/statistics.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pulsatrix::qual {
namespace {

// ---- Reference values: tools/generate_qual_statistics_reference_values.py output, verbatim ----
// Python 3.14.4, SciPy 1.18.1, statsmodels 0.15.0
struct RateReference {
    int64_t events, trials;
    double confidence, wilson_low, wilson_high, exact_low, exact_high, upper;
};
const std::vector<RateReference> kRates = {
    {0, 10, 0.95, 0.0, 0.2775327998628892, 0.0, 0.3084971078187607, 0.2588655508930522},
    {3, 10, 0.95, 0.10779126740630099, 0.6032218525388546, 0.0667395111777345, 0.6524528500599973, 0.6066242161054123},
    {10, 10, 0.95, 0.7224672001371107, 0.9999999999999999, 0.6915028921812392, 1.0, 1.0},
    {1, 300, 0.95, 0.0005886577218511581, 0.018636693694531237, 8.438913231780051e-05, 0.018431252048067885, 0.01571455489158395},
    {15, 300, 0.95, 0.03053164062934728, 0.08084703347274415, 0.028251201968496387, 0.08112735717076422, 0.07594869829959539},
    {7, 45, 0.95, 0.07745423484758268, 0.2878390887239627, 0.06490921200837761, 0.2945516010980533, 0.2724100495433601},
    {250, 1000, 0.95, 0.2241530989836914, 0.27776028025908617, 0.2234304062646804, 0.27805000622375553, 0.2735536313237202},
    {0, 882, 0.95, 0.0, 0.004336508279718806, 0.0, 0.004173668942438882, 0.0033907601967981043},
    {0, 10, 0.99, 0.0, 0.3988540933049081, 0.0, 0.4112959813475253, 0.36904265551980675},
    {3, 10, 0.99, 0.07956631652306573, 0.6799753207988974, 0.03700722109623209, 0.7351139852871307, 0.7028835276794626},
    {10, 10, 0.99, 0.6011459066950919, 1.0, 0.5887040186524747, 1.0, 1.0},
    {1, 300, 0.99, 0.00039147259432444764, 0.027768716271121395, 1.6708333159394305e-05, 0.024503362561757443, 0.02192104464942563},
    {15, 300, 0.99, 0.026231724064993127, 0.09324227255806183, 0.023255803385032314, 0.09182588408382288, 0.08740026513536162},
    {7, 45, 0.99, 0.06256395226867725, 0.33706687802939495, 0.047416239390827834, 0.3394597768234011, 0.3210340946760659},
    {250, 1000, 0.99, 0.21645462945665608, 0.2868409529950474, 0.21549682324153838, 0.2869221344402359, 0.28331489738846233},
    {0, 882, 0.99, 0.0, 0.007466392132921318, 0.0, 0.00598915562105956, 0.0052076741929679956},
};
struct McNemarReference {
    int64_t b, c;
    bool exact;
    double statistic, p_value;
};
const std::vector<McNemarReference> kMcNemar = {
    {3, 9, true, 3.0, 0.14599609375},
    {0, 5, true, 0.0, 0.0625},
    {7, 7, true, 7.0, 1.0},
    {1, 12, true, 1.0, 0.00341796875},
    {30, 15, false, 4.355555555555555, 0.036888425707049914},
    {40, 60, false, 3.61, 0.05743311963200335},
    {12, 13, false, 0.0, 1.0},
    {100, 70, false, 4.947058823529412, 0.02613509411386816},
};
struct PassReference {
    int64_t n, c, k;
    double at_k, hat_k;
};
const std::vector<PassReference> kPass = {
    {10, 3, 1, 0.30000000000000004, 0.3},
    {10, 3, 2, 0.5333333333333333, 0.06666666666666667},
    {10, 3, 5, 0.9166666666666666, 0.0},
    {20, 18, 8, 1.0, 0.3473684210526316},
    {20, 20, 8, 1.0, 1.0},
    {8, 0, 3, 0.0, 0.0},
    {50, 25, 10, 0.9996817882123221, 0.0003182117876778643},
};
struct EstimateReference {
    double rate, half_width, confidence;
    int64_t runs;
};
const std::vector<EstimateReference> kEstimate = {
    {0.05, 0.025, 0.95, 292},
    {0.5, 0.025, 0.95, 1537},
    {0.1, 0.02, 0.99, 1493},
};
struct DifferenceReference {
    double a, b, alpha, power;
    int64_t runs;
};
const std::vector<DifferenceReference> kDifference = {
    {0.05, 0.1, 0.05, 0.8, 432},
    {0.1, 0.2, 0.05, 0.9, 263},
    {0.01, 0.03, 0.01, 0.8, 1139},
};
struct SigmaReference {
    double rate, sigma;
};
const std::vector<SigmaReference> kSigma = {
    {0.066807, 3.000001553990341},
    {0.0062097, 3.999998021819734},
    {0.000232629, 5.000000090566179},
    {3.4e-06, 5.9998544700250065},
    {1e-09, 7.4978070150076865},
};
const std::vector<SigmaReference> kRateAtSigma = {  // {sigma, rate}
    {3, 0.06680720126885807},
    {4, 0.006209665325776132},
    {5, 0.00023262907903552502},
    {6, 3.3976731247300535e-06},
};
struct ZeroFailureReference {
    double rate;
    int64_t runs;
};
const std::vector<ZeroFailureReference> kZeroFailures = {
    {0.06680720126885807, 44},
    {0.006209665325776132, 481},
    {0.00023262907903552502, 12877},
    {3.3976731247300535e-06, 881700},
};
// ---- end of reference values ----

// Uniform in [0, 1) from raw 64-bit draws, the same on every platform (std:: distributions aren't).
struct Uniform {
    std::mt19937_64 engine;
    explicit Uniform(uint64_t seed) : engine(seed) {}
    double operator()() { return static_cast<double>(engine() >> 11) * 0x1.0p-53; }
};

TEST(QualRates, WilsonAndClopperPearsonMatchStatsmodels) {
    for (const RateReference& r : kRates) {
        SCOPED_TRACE(std::to_string(r.events) + "/" + std::to_string(r.trials) + " at " + std::to_string(r.confidence));
        const RateEstimate wilson = EstimateRate(r.events, r.trials, r.confidence);
        EXPECT_DOUBLE_EQ(wilson.rate, static_cast<double>(r.events) / static_cast<double>(r.trials));
        EXPECT_NEAR(wilson.interval.low, r.wilson_low, 1e-13);
        EXPECT_NEAR(wilson.interval.high, r.wilson_high, 1e-13);
        const RateEstimate exact = EstimateRate(r.events, r.trials, r.confidence, IntervalMethod::ClopperPearson);
        EXPECT_NEAR(exact.interval.low, r.exact_low, 1e-10);
        EXPECT_NEAR(exact.interval.high, r.exact_high, 1e-10);
        // The exact interval is never narrower than Wilson's on these cases' sides that matter.
        EXPECT_LE(exact.interval.low, wilson.interval.low + 1e-12);
    }
}

TEST(QualRates, OneSidedUpperBoundMatchesTheBetaQuantile) {
    for (const RateReference& r : kRates) {
        SCOPED_TRACE(std::to_string(r.events) + "/" + std::to_string(r.trials));
        EXPECT_NEAR(UpperConfidenceBound(r.events, r.trials, r.confidence), r.upper, 1e-10);
    }
}

TEST(QualRates, ZeroFailureBoundIsTheRuleOfThree) {
    for (int64_t n : {10, 100, 300, 1000}) {
        EXPECT_NEAR(ZeroFailureUpperBound(n, 0.95), UpperConfidenceBound(0, n, 0.95), 1e-12);
    }
    // 3 / n is the large-n limit of −ln(0.05) / n; at n = 10 the exact bound is 2.59 / n.
    EXPECT_NEAR(ZeroFailureUpperBound(10, 0.95) * 10.0, 2.5887, 1e-4);
    EXPECT_NEAR(ZeroFailureUpperBound(1000, 0.95) * 1000.0, 3.0, 0.01);
}

TEST(QualRates, RunsForZeroFailuresMatchTheSigmaTable) {
    for (const ZeroFailureReference& z : kZeroFailures) {
        const int64_t runs = RunsForZeroFailures(z.rate, 0.95);
        EXPECT_EQ(runs, z.runs);
        // Exactly enough: one run fewer doesn't show the rate.
        EXPECT_LE(ZeroFailureUpperBound(runs, 0.95), z.rate);
        EXPECT_GT(ZeroFailureUpperBound(runs - 1, 0.95), z.rate);
    }
}

TEST(QualRates, RejectsBadInput) {
    EXPECT_THROW((void)EstimateRate(1, 0), std::invalid_argument);
    EXPECT_THROW((void)EstimateRate(5, 4), std::invalid_argument);
    EXPECT_THROW((void)EstimateRate(-1, 4), std::invalid_argument);
    EXPECT_THROW((void)EstimateRate(1, 4, 1.0), std::invalid_argument);
    EXPECT_THROW((void)UpperConfidenceBound(1, 4, 0.0), std::invalid_argument);
    EXPECT_THROW((void)RunsForZeroFailures(0.0), std::invalid_argument);
    EXPECT_THROW((void)ZeroFailureUpperBound(0), std::invalid_argument);
}

TEST(QualClustered, SingleTrialItemsBehaveLikeIndependentTrials) {
    // One trial per item: the sandwich variance is r (1 − r) / (n − 1), a design effect of n / (n − 1).
    std::vector<ItemCounts> items;
    for (int i = 0; i < 40; ++i) items.push_back({i % 4 == 0 ? 1 : 0, 1});
    const ClusteredRate r = EstimateClusteredRate(items);
    EXPECT_DOUBLE_EQ(r.rate, 0.25);
    EXPECT_NEAR(r.design_effect, 40.0 / 39.0, 1e-12);
    EXPECT_NEAR(r.standard_error, std::sqrt(0.25 * 0.75 / 39.0), 1e-12);
}

TEST(QualClustered, AllOrNothingItemsInflateTheVarianceByTheirSize) {
    // Every repeat of an item agrees: 5 repeats carry the information of 1, a design effect of
    // 5 n / (n − 1).
    std::vector<ItemCounts> items;
    for (int i = 0; i < 30; ++i) items.push_back({i % 3 == 0 ? 5 : 0, 5});
    const ClusteredRate r = EstimateClusteredRate(items);
    EXPECT_NEAR(r.rate, 1.0 / 3.0, 1e-12);
    EXPECT_NEAR(r.design_effect, 5.0 * 30.0 / 29.0, 1e-9);
    EXPECT_GT(r.interval.high - r.interval.low, 2.0 * 1.959 * r.naive_standard_error);
}

TEST(QualClustered, IdenticalItemsHaveNoBetweenItemVariance) {
    const ClusteredRate r = EstimateClusteredRate(std::vector<ItemCounts>(10, ItemCounts{1, 5}));
    EXPECT_DOUBLE_EQ(r.rate, 0.2);
    EXPECT_NEAR(r.standard_error, 0.0, 1e-15);
    EXPECT_GT(r.naive_standard_error, 0.0);
}

TEST(QualClustered, RejectsBadInput) {
    EXPECT_THROW((void)EstimateClusteredRate({{1, 2}}), std::invalid_argument);
    EXPECT_THROW((void)EstimateClusteredRate({{1, 2}, {3, 2}}), std::invalid_argument);
    EXPECT_THROW((void)EstimateClusteredRate({{1, 2}, {0, 0}}), std::invalid_argument);
    EXPECT_THROW((void)ClusterBootstrapInterval({{1, 2}, {0, 2}}, {50, 0.95, 0}), std::invalid_argument);
}

TEST(QualClustered, BootstrapAgreesWithTheSandwichAndRepeatsPerSeed) {
    Uniform u(7);
    std::vector<ItemCounts> items;
    for (int i = 0; i < 200; ++i) {
        const double p = u() < 0.3 ? 0.6 : 0.05;  // items differ in difficulty
        int64_t events = 0;
        for (int t = 0; t < 8; ++t) events += u() < p ? 1 : 0;
        items.push_back({events, 8});
    }
    const ClusteredRate sandwich = EstimateClusteredRate(items);
    const Interval a = ClusterBootstrapInterval(items, {4000, 0.95, 11});
    const Interval b = ClusterBootstrapInterval(items, {4000, 0.95, 11});
    const Interval c = ClusterBootstrapInterval(items, {4000, 0.95, 12});
    EXPECT_EQ(a.low, b.low);
    EXPECT_EQ(a.high, b.high);
    EXPECT_TRUE(a.low != c.low || a.high != c.high);  // rates lie on a grid, so one end can tie
    EXPECT_TRUE(a.contains(sandwich.rate));
    EXPECT_NEAR(a.low, sandwich.interval.low, 0.01);
    EXPECT_NEAR(a.high, sandwich.interval.high, 0.01);
    EXPECT_GT(sandwich.design_effect, 1.5);  // the difficulty mix makes repeats correlated
}

TEST(QualMcNemar, MatchesStatsmodels) {
    for (const McNemarReference& r : kMcNemar) {
        SCOPED_TRACE(std::to_string(r.b) + ", " + std::to_string(r.c));
        const McNemarResult m = McNemarTest(r.b, r.c);
        EXPECT_EQ(m.exact, r.exact);
        EXPECT_NEAR(m.statistic, r.statistic, 1e-12);
        EXPECT_NEAR(m.p_value, r.p_value, 1e-12);
    }
}

TEST(QualMcNemar, NoDiscordantPairsMeansNoEvidence) {
    const McNemarResult m = McNemarTest(0, 0);
    EXPECT_EQ(m.p_value, 1.0);
    EXPECT_THROW((void)McNemarTest(-1, 3), std::invalid_argument);
}

TEST(QualPassK, MatchesExactBinomialCoefficients) {
    for (const PassReference& r : kPass) {
        SCOPED_TRACE(std::to_string(r.n) + ", " + std::to_string(r.c) + ", " + std::to_string(r.k));
        EXPECT_NEAR(PassAtK(r.n, r.c, r.k), r.at_k, 1e-12);
        EXPECT_NEAR(PassHatK(r.n, r.c, r.k), r.hat_k, 1e-12);
    }
}

TEST(QualPassK, KOfOneIsTheSuccessRateAndItemsAverage) {
    EXPECT_NEAR(PassAtK(10, 7, 1), 0.7, 1e-12);
    EXPECT_NEAR(PassHatK(10, 7, 1), 0.7, 1e-12);
    const std::vector<ItemCounts> items = {{10, 10}, {5, 10}, {0, 10}};
    EXPECT_NEAR(PassHatK(items, 2), (1.0 + 20.0 / 90.0 + 0.0) / 3.0, 1e-12);
    EXPECT_NEAR(PassAtK(items, 2), (1.0 + (1.0 - 20.0 / 90.0) + 0.0) / 3.0, 1e-12);
    EXPECT_THROW((void)PassAtK(10, 3, 11), std::invalid_argument);
    EXPECT_THROW((void)PassHatK(10, 3, 0), std::invalid_argument);
}

TEST(QualPlanner, MatchesTheNormalFormulas) {
    for (const EstimateReference& r : kEstimate) EXPECT_EQ(RunsToEstimate(r.rate, r.half_width, r.confidence), r.runs);
    for (const DifferenceReference& r : kDifference) EXPECT_EQ(RunsToDetectDifference(r.a, r.b, r.alpha, r.power), r.runs);
    EXPECT_THROW((void)RunsToDetectDifference(0.1, 0.1), std::invalid_argument);
    EXPECT_THROW((void)RunsToEstimate(0.1, 0.0), std::invalid_argument);
}

TEST(QualSigma, MatchesTheNormalQuantileWithTheShift) {
    for (const SigmaReference& r : kSigma) EXPECT_NEAR(SigmaLevel(r.rate), r.sigma, 1e-12);
    for (const SigmaReference& r : kRateAtSigma) EXPECT_NEAR(FailureRateAtSigma(r.rate) / r.sigma, 1.0, 1e-12);
    EXPECT_EQ(SigmaLevel(0.0), std::numeric_limits<double>::infinity());
    EXPECT_NEAR(SigmaLevel(FailureRateAtSigma(4.2)), 4.2, 1e-7);
    EXPECT_NEAR(SigmaLevel(0.0013498980316301, 0.0), 3.0, 1e-7);  // no shift: plain one-sided 3σ
    EXPECT_THROW((void)SigmaLevel(1.0), std::invalid_argument);
}

// Wald's bounds: the error rates are at most α / (1 − β) and β / (1 − α).
TEST(QualSprt, ErrorRatesStayWithinWaldsBounds) {
    const SprtOptions options{0.05, 0.01, 0.05, 0.2};
    Uniform u(2026);
    const int streams = 2000;
    int rejected_under_null = 0, accepted_under_alternative = 0;
    double mean_runs = 0.0;
    for (int s = 0; s < streams; ++s) {
        BernoulliSprt under_null(options), under_alternative(options);
        while (under_null.decision() == SequentialDecision::Continue) under_null.add(u() < options.null_rate);
        while (under_alternative.decision() == SequentialDecision::Continue) under_alternative.add(u() < options.alternative_rate);
        rejected_under_null += under_null.decision() == SequentialDecision::RejectNull ? 1 : 0;
        accepted_under_alternative += under_alternative.decision() == SequentialDecision::AcceptNull ? 1 : 0;
        mean_runs += static_cast<double>(under_alternative.trials()) / streams;
    }
    // Monte Carlo slack of about three standard errors on top of Wald's bounds.
    EXPECT_LE(rejected_under_null / static_cast<double>(streams), 0.05 / 0.8 + 0.016);
    EXPECT_LE(accepted_under_alternative / static_cast<double>(streams), 0.2 / 0.95 + 0.028);
    // A fixed-size test of 5% against 1% at these error rates needs RunsToDetectDifference runs;
    // the sequential test needs fewer on average.
    EXPECT_LT(mean_runs, static_cast<double>(RunsToDetectDifference(0.05, 0.01, 0.1, 0.8)));
}

TEST(QualSprt, DecisionStaysOnceMadeAndBulkAddMatches) {
    BernoulliSprt one({0.05, 0.01, 0.05, 0.2});
    for (int i = 0; i < 400; ++i) one.add(false);
    ASSERT_EQ(one.decision(), SequentialDecision::RejectNull);
    const int64_t trials = one.trials();
    EXPECT_EQ(one.add(true), SequentialDecision::RejectNull);
    EXPECT_EQ(one.trials(), trials);
    BernoulliSprt bulk({0.05, 0.01, 0.05, 0.2});
    bulk.add(0, trials);
    EXPECT_EQ(bulk.decision(), SequentialDecision::RejectNull);
    EXPECT_NEAR(bulk.log_likelihood_ratio(), one.log_likelihood_ratio(), 1e-12);
    EXPECT_THROW(BernoulliSprt({0.05, 0.05, 0.05, 0.2}), std::invalid_argument);
}

// The falsifier from the research notes: checked after every run, the confidence sequence must
// miss the true rate in at most 1 − confidence of the streams. Wilson's fixed-sample interval,
// checked the same way, misses far more often: the reason the sequence exists.
TEST(QualConfidenceSequence, HoldsAtEverySampleSizeWhereWilsonDoesNot) {
    const double p = 0.1;
    const int streams = 400, length = 300;
    Uniform u(99);
    int sequence_missed = 0, wilson_missed = 0;
    for (int s = 0; s < streams; ++s) {
        int64_t events = 0;
        bool sequence_miss = false, wilson_miss = false;
        for (int64_t n = 1; n <= length; ++n) {
            events += u() < p ? 1 : 0;
            if (!sequence_miss && !BernoulliConfidenceSequence(events, n).contains(p)) sequence_miss = true;
            if (!wilson_miss && !EstimateRate(events, n).interval.contains(p)) wilson_miss = true;
        }
        sequence_missed += sequence_miss ? 1 : 0;
        wilson_missed += wilson_miss ? 1 : 0;
    }
    EXPECT_LE(sequence_missed / static_cast<double>(streams), 0.05);
    EXPECT_GT(wilson_missed / static_cast<double>(streams), 0.15);
}

TEST(QualConfidenceSequence, IsWiderThanAFixedSampleIntervalAndContainsTheEstimate) {
    for (const auto& [k, n] : std::vector<std::pair<int64_t, int64_t>>{{0, 50}, {3, 50}, {25, 50}, {50, 50}, {40, 1000}}) {
        const Interval cs = BernoulliConfidenceSequence(k, n);
        const RateEstimate exact = EstimateRate(k, n, 0.95, IntervalMethod::ClopperPearson);
        EXPECT_TRUE(cs.contains(static_cast<double>(k) / static_cast<double>(n)));
        EXPECT_LE(cs.low, exact.interval.low + 1e-12);
        EXPECT_GE(cs.high, exact.interval.high - 1e-12);
    }
    const Interval none = BernoulliConfidenceSequence(0, 0);
    EXPECT_EQ(none.low, 0.0);
    EXPECT_EQ(none.high, 1.0);
    EXPECT_THROW((void)BernoulliConfidenceSequence(3, 2), std::invalid_argument);
    EXPECT_THROW((void)BernoulliConfidenceSequence(1, 2, {0.95, 0.0, 1.0}), std::invalid_argument);
}

}  // namespace
}  // namespace pulsatrix::qual
