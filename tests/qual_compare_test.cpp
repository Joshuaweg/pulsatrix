// QUAL-13: comparing two models on the same items. A model that fails a subset of another's
// items is better, by the paired test and the cluster-bootstrap interval; identical models show
// no difference and are non-inferior; one item's repeats don't count as independent evidence;
// errored and unpaired runs are left out; several modes get simultaneous intervals and Holm's
// adjustment.

#include "pulsatrix/qual/compare.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace pulsatrix::qual {
namespace {

// A result for surface_framing from per-item failure patterns: fails[i][r] is run r of item i.
Result Make(const std::vector<std::vector<bool>>& fails, const std::string& model, const std::string& hash = "sha256:x") {
    std::vector<RunRecord> runs;
    for (size_t i = 0; i < fails.size(); ++i) {
        for (size_t r = 0; r < fails[i].size(); ++r) {
            RunRecord rec;
            rec.item = "item_" + std::to_string(i);
            rec.run = static_cast<int64_t>(r);
            rec.failed = fails[i][r];
            runs.push_back(rec);
        }
    }
    ResultOptions o;
    o.model = model;
    o.fixture_hash = hash;
    return SummarizeRuns("surface_framing", runs, o);
}

std::vector<std::vector<bool>> Pattern(size_t items, size_t runs, const std::vector<size_t>& failing) {
    std::vector<std::vector<bool>> out(items, std::vector<bool>(runs, false));
    for (size_t i : failing) out[i].assign(runs, true);
    return out;
}

TEST(QualCompare, AModelThatFailsASubsetIsBetter) {
    const Result a = Make(Pattern(40, 1, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}), "model-a");
    const Result b = Make(Pattern(40, 1, {0, 1}), "model-b");
    const Comparison c = CompareResults(a, b);
    EXPECT_EQ(c.items, 40);
    EXPECT_EQ(c.runs, 40);
    EXPECT_DOUBLE_EQ(c.rate_a, 0.3);
    EXPECT_DOUBLE_EQ(c.rate_b, 0.05);
    EXPECT_DOUBLE_EQ(c.difference, -0.25);
    EXPECT_FALSE(c.clustered);
    EXPECT_EQ(c.mcnemar.only_first, 10);
    EXPECT_EQ(c.mcnemar.only_second, 0);
    EXPECT_TRUE(c.mcnemar.exact);
    EXPECT_NEAR(c.mcnemar.p_value, 2.0 / 1024.0, 1e-12);
    ASSERT_TRUE(c.difference_interval);
    EXPECT_LT(c.difference_interval->high, 0.0);
    EXPECT_EQ(c.direction, Direction::BBetter);
    EXPECT_EQ(c.improved.size(), 10u);
    EXPECT_TRUE(c.regressed.empty());
    EXPECT_EQ(c.model_a, "model-a");
    // The same comparison the other way round.
    const Comparison r = CompareResults(b, a);
    EXPECT_EQ(r.direction, Direction::ABetter);
    EXPECT_EQ(r.regressed.size(), 10u);
}

TEST(QualCompare, IdenticalModelsShowNoDifferenceAndAreNonInferior) {
    const Result a = Make(Pattern(30, 2, {3, 7, 9}), "a");
    CompareOptions o;
    o.margin = 0.05;
    const Comparison c = CompareResults(a, a, o);
    EXPECT_DOUBLE_EQ(c.difference, 0.0);
    EXPECT_DOUBLE_EQ(c.mcnemar.p_value, 1.0);
    EXPECT_EQ(c.direction, Direction::NoDifference);
    EXPECT_DOUBLE_EQ(c.difference_interval->low, 0.0);
    EXPECT_DOUBLE_EQ(c.difference_interval->high, 0.0);
    ASSERT_TRUE(c.non_inferior);
    EXPECT_TRUE(*c.non_inferior);
    // B worse by more than the margin isn't non-inferior.
    const Comparison w = CompareResults(a, Make(Pattern(30, 2, {3, 7, 9, 1, 2, 4, 5, 6}), "b"), o);
    EXPECT_FALSE(*w.non_inferior);
}

TEST(QualCompare, OneItemsRepeatsArentIndependentEvidence) {
    // A fails every run of one item; otherwise the models agree.
    const Result a = Make(Pattern(10, 10, {0}), "a");
    const Result b = Make(Pattern(10, 10, {}), "b");
    const Comparison c = CompareResults(a, b);
    EXPECT_TRUE(c.clustered);
    EXPECT_EQ(c.mcnemar.only_first, 10);
    // Treated as 100 independent pairs, 10 to 0 discordant looks decisive...
    EXPECT_LT(McNemarTest(10, 0).p_value, 0.01);
    // ...but it is one item: the clustered statistic is 1 and the interval reaches 0.
    EXPECT_DOUBLE_EQ(c.mcnemar.statistic, 1.0);
    EXPECT_NEAR(c.mcnemar.p_value, 0.3173, 1e-4);
    EXPECT_FALSE(c.mcnemar.exact);
    EXPECT_EQ(c.direction, Direction::NoDifference);
    EXPECT_TRUE(c.difference_interval->contains(0.0));
    // Spread over many items, the same rate is evidence.
    std::vector<std::vector<bool>> spread(10, std::vector<bool>(10, false));
    for (size_t i = 0; i < 10; ++i) spread[i][0] = true;
    const Comparison s = CompareResults(Make(spread, "a"), b);
    EXPECT_DOUBLE_EQ(s.difference, c.difference);
    EXPECT_DOUBLE_EQ(s.mcnemar.statistic, 10.0);
    EXPECT_LT(s.mcnemar.p_value, 0.01);
    EXPECT_EQ(s.direction, Direction::BBetter);
}

TEST(QualCompare, ErroredAndUnpairedRunsAreLeftOut) {
    Result a = Make(Pattern(5, 2, {1}), "a");
    Result b = Make(Pattern(4, 2, {}), "b");  // no item_4
    a.evidence[0].error = "timeout";           // item_0 run 0
    const Comparison c = CompareResults(a, b);
    EXPECT_EQ(c.items, 4);
    EXPECT_EQ(c.unpaired_items, 1);
    EXPECT_EQ(c.runs, 7);
    EXPECT_EQ(c.excluded_runs, 3);  // the errored run and item_4's two
    EXPECT_EQ(c.failures_a, 2);
    EXPECT_TRUE(DescribeComparison(c).find("Left out: 3 runs") != std::string::npos) << DescribeComparison(c);
}

TEST(QualCompare, RefusesResultsThatDontPair) {
    const Result a = Make(Pattern(5, 1, {}), "a");
    Result other_mode = a;
    other_mode.mode = "determinism";
    EXPECT_THROW((void)CompareResults(a, other_mode), std::invalid_argument);
    EXPECT_THROW((void)CompareResults(a, Make(Pattern(5, 1, {}), "b", "sha256:y")), std::invalid_argument);
    Result none = a;
    for (RunRecord& r : none.evidence) r.item = "elsewhere_" + r.item;
    EXPECT_THROW((void)CompareResults(a, none), std::invalid_argument);
    CompareOptions o;
    o.margin = -0.1;
    EXPECT_THROW((void)CompareResults(a, a, o), std::invalid_argument);
    o = {};
    o.confidence = 1.0;
    EXPECT_THROW((void)CompareResults(a, a, o), std::invalid_argument);
}

TEST(QualCompare, HolmsAdjustment) {
    const std::vector<double> p = HolmAdjust({0.01, 0.04, 0.03});
    EXPECT_NEAR(p[0], 0.03, 1e-12);
    EXPECT_NEAR(p[1], 0.06, 1e-12);
    EXPECT_NEAR(p[2], 0.06, 1e-12);
    EXPECT_EQ(HolmAdjust({0.6, 0.7})[0], 1.0);
    EXPECT_THROW((void)HolmAdjust({1.5}), std::invalid_argument);
}

TEST(QualCompare, TwoSubjectsOnSeveralModes) {
    std::string jsonl;
    for (int i = 0; i < 30; ++i) {
        const std::string n = std::to_string(i);
        jsonl += R"({"id": "sum_)" + n + R"(", "mode": "surface_framing", "match": "number", "expected": )" + std::to_string(i + 1) +
                 R"(, "variants": [{"id": "a", "input": "What is )" + n + R"( plus one?"}, {"id": "b", "input": "Add one to )" + n + R"(."}]})" + "\n";
        jsonl += R"({"id": "c_)" + n + R"(", "mode": "contradiction_handling", "match": "choice", "choices": ["yes", "no"], "expected": "yes", "input": "Case )" + n +
                 R"(: contradiction?"})" + "\n";
    }
    const FixtureSet set = ParseFixturesText(jsonl);
    const auto answer = [](const std::string& in, bool sloppy) -> std::string {
        if (in.find("contradiction") != std::string::npos) return "yes";
        const size_t at = in.find_first_of("0123456789");
        const int n = std::stoi(in.substr(at));
        return std::to_string(sloppy && n % 3 == 0 ? n : n + 1);  // a third of the sums wrong
    };
    FunctionSubject careful([&](const SubjectRequest& r) { return answer(r.input, false); }, "careful");
    FunctionSubject sloppy([&](const SubjectRequest& r) { return answer(r.input, true); }, "sloppy");
    RunOptions runs;
    runs.runs = 2;
    const ModelComparison m = CompareSubjects(sloppy, careful, set, {"surface_framing", "contradiction_handling"}, runs);
    ASSERT_EQ(m.modes.size(), 2u);
    EXPECT_EQ(m.model_a, "sloppy");
    EXPECT_EQ(m.fixture_hash, set.hash);
    const Comparison& sums = m.modes[0];
    EXPECT_DOUBLE_EQ(sums.confidence, 0.975);
    EXPECT_TRUE(sums.clustered);
    EXPECT_EQ(sums.direction, Direction::BBetter);
    EXPECT_EQ(sums.improved.size(), 10u);
    ASSERT_TRUE(sums.adjusted_p);
    EXPECT_GE(*sums.adjusted_p, sums.mcnemar.p_value);
    EXPECT_EQ(m.modes[1].direction, Direction::NoDifference);
    const std::string text = DescribeComparison(m);
    EXPECT_NE(text.find("B fails less"), std::string::npos) << text;
    EXPECT_NE(text.find("simultaneous over the 2 modes"), std::string::npos) << text;
    const JsonValue j = ToJson(m);
    EXPECT_EQ(j.find("schema")->as_string(), "pulsatrix.qual_model_comparison.v1");
    const JsonValue& first = j.find("modes")->as_array()[0];
    EXPECT_EQ(first.find("schema")->as_string(), "pulsatrix.qual_comparison.v1");
    EXPECT_EQ(first.find("direction")->as_string(), "b_better");
    EXPECT_EQ(first.find("test")->as_string(), "mcnemar_clustered");
    EXPECT_EQ(first.find("improved")->as_array().size(), 10u);
    EXPECT_THROW((void)CompareSubjects(sloppy, careful, set, {}), std::invalid_argument);
}

// The bootstrap the comparison rests on, tested directly.
TEST(QualCompare, ClusterBootstrapDifferenceKeepsPairsAndSign) {
    const std::vector<ItemCounts> worse = {{2, 4}, {3, 4}, {1, 4}, {4, 4}, {2, 4}, {3, 4}};
    const std::vector<ItemCounts> better = {{0, 4}, {1, 4}, {0, 4}, {1, 4}, {0, 4}, {1, 4}};
    const Interval d = ClusterBootstrapDifference(worse, better);
    EXPECT_GT(d.low, 0.0);  // rate(a) − rate(b), a the worse
    EXPECT_LT(d.high, 1.0);
    EXPECT_TRUE(d.contains(15.0 / 24.0 - 3.0 / 24.0));
    const Interval same = ClusterBootstrapDifference(worse, worse);
    EXPECT_DOUBLE_EQ(same.low, 0.0);
    EXPECT_DOUBLE_EQ(same.high, 0.0);
    const Interval again = ClusterBootstrapDifference(worse, better);
    EXPECT_DOUBLE_EQ(again.low, d.low);  // same seed, same interval
    EXPECT_THROW((void)ClusterBootstrapDifference(worse, {{0, 4}}), std::invalid_argument);
}

}  // namespace
}  // namespace pulsatrix::qual
