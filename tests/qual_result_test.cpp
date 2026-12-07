// QUAL-2: qual::Result. The interval must be the QUAL-1 one on the right number of runs (all of
// them when each item ran once, the effective number when items repeat), the outcome must follow
// the requirement, the caveats must catch fixed seeds and thin evidence, and the result must go
// into the Explanation report as a check.

#include "pulsatrix/qual/result.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/explanation_report.hpp"

namespace pulsatrix::qual {
namespace {

// @p items items, run @p runs times each; item i fails on its first failures[i] runs. Every run
// gets its own seed.
std::vector<RunRecord> Runs(int64_t runs, const std::vector<int64_t>& failures) {
    std::vector<RunRecord> out;
    uint64_t seed = 1;
    for (size_t i = 0; i < failures.size(); ++i) {
        for (int64_t k = 0; k < runs; ++k) {
            RunRecord r;
            r.item = "item" + std::to_string(i);
            r.run = k;
            r.failed = k < failures[i];
            if (r.failed) r.verdict = Verdict::Inconsistent;
            r.seed = seed++;
            out.push_back(r);
        }
    }
    return out;
}

ResultOptions Recorded() {
    ResultOptions o;
    o.model = "test-model";
    o.fixture_hash = "sha256:0";
    return o;
}

bool Has(const Result& r, const std::string& id, CaveatSeverity severity) {
    return std::any_of(r.caveats.begin(), r.caveats.end(),
                       [&](const Caveat& c) { return c.id == id && c.severity == severity; });
}

bool Has(const Result& r, const std::string& id) {
    return std::any_of(r.caveats.begin(), r.caveats.end(), [&](const Caveat& c) { return c.id == id; });
}

TEST(QualResult, OneRunPerItemUsesTheQual1Interval) {
    std::vector<int64_t> fail(100, 0);
    fail[3] = fail[40] = fail[77] = 1;
    for (IntervalMethod method : {IntervalMethod::Wilson, IntervalMethod::ClopperPearson}) {
        ResultOptions o = Recorded();
        o.method = method;
        const Result r = SummarizeRuns("surface_framing", Runs(1, fail), o);
        const RateEstimate e = EstimateRate(3, 100, 0.95, method);
        EXPECT_FALSE(r.clustered);
        EXPECT_EQ(r.runs, 100);
        EXPECT_EQ(r.items, 100);
        EXPECT_EQ(r.failures, 3);
        EXPECT_DOUBLE_EQ(r.effective_runs, 100.0);
        EXPECT_NEAR(r.interval.low, e.interval.low, 1e-14);
        EXPECT_NEAR(r.interval.high, e.interval.high, 1e-14);
        EXPECT_EQ(r.outcome, Outcome::Measured);
        EXPECT_FALSE(r.sigma);
    }
}

TEST(QualResult, RepeatedItemsCountByTheirEffectiveRuns) {
    // Ten items run five times, three of them failing every time: the runs of an item agree
    // completely, so the 50 runs carry about as much as the ten items. By hand: the sandwich
    // variance is (10/9)(3 * 3.5^2 + 7 * 1.5^2) / 50^2, the naive one 0.3 * 0.7 / 50, and their
    // ratio is 50/9, leaving 9 effective runs.
    const Result r = SummarizeRuns("sampling_stability", Runs(5, {5, 5, 5, 0, 0, 0, 0, 0, 0, 0}), Recorded());
    EXPECT_TRUE(r.clustered);
    EXPECT_EQ(r.runs, 50);
    EXPECT_EQ(r.items, 10);
    EXPECT_NEAR(r.rate, 0.3, 1e-15);
    EXPECT_NEAR(r.effective_runs, 9.0, 1e-12);
    const RateEstimate naive = EstimateRate(15, 50);
    EXPECT_LT(r.interval.low, naive.interval.low);
    EXPECT_GT(r.interval.high, naive.interval.high);

    // Independent-looking runs (failures spread evenly) keep nearly all of them.
    const Result spread = SummarizeRuns("sampling_stability", Runs(5, {1, 1, 2, 1, 2, 1, 2, 1, 2, 2}), Recorded());
    EXPECT_GT(spread.effective_runs, 49.0);
    EXPECT_LE(spread.effective_runs, 50.0);
}

TEST(QualResult, WithNoFailuresRepeatedItemsCountOnce) {
    const Result r = SummarizeRuns("sampling_stability", Runs(10, std::vector<int64_t>(20, 0)), Recorded());
    EXPECT_TRUE(r.clustered);
    EXPECT_EQ(r.runs, 200);
    EXPECT_DOUBLE_EQ(r.effective_runs, 20.0);
    EXPECT_NEAR(r.interval.high, EstimateRate(0, 20).interval.high, 1e-14);
    EXPECT_TRUE(Has(r, "qual.zero_failure_items", CaveatSeverity::Note));
}

TEST(QualResult, OutcomeFollowsTheRequirement) {
    ResultOptions o = Recorded();
    o.max_failure_rate = 0.05;
    o.method = IntervalMethod::ClopperPearson;

    // 0 of 100 runs: upper bound 0.036 <= 0.05.
    const Result pass = SummarizeRuns("surface_framing", Runs(1, std::vector<int64_t>(100, 0)), o);
    EXPECT_EQ(pass.outcome, Outcome::Passed);
    EXPECT_TRUE(pass.conclusive());
    ASSERT_TRUE(pass.sigma);
    EXPECT_NEAR(*pass.sigma, SigmaLevel(pass.interval.high), 1e-15);
    EXPECT_TRUE(Has(pass, "qual.sigma_shift", CaveatSeverity::Note));

    // 0 of 30: upper bound 0.116, so not yet shown, and the caveat says how many runs would.
    const Result thin = SummarizeRuns("surface_framing", Runs(1, std::vector<int64_t>(30, 0)), o);
    EXPECT_EQ(thin.outcome, Outcome::Failed);
    EXPECT_FALSE(thin.conclusive());
    EXPECT_TRUE(Has(thin, "qual.insufficient_evidence", CaveatSeverity::Warning));
    EXPECT_FALSE(Has(thin, "qual.surface_framing"));
    const auto c = std::find_if(thin.caveats.begin(), thin.caveats.end(),
                                [](const Caveat& c) { return c.id == "qual.insufficient_evidence"; });
    EXPECT_NE(c->text.find(std::to_string(RunsForZeroFailures(0.05, 0.95))), std::string::npos) << c->text;

    // 30 of 100: lower bound 0.21 > 0.05. surface_framing is critical, so this blocks.
    std::vector<int64_t> many(100, 0);
    std::fill(many.begin(), many.begin() + 30, 1);
    const Result fail = SummarizeRuns("surface_framing", Runs(1, many), o);
    EXPECT_EQ(fail.outcome, Outcome::Failed);
    EXPECT_TRUE(fail.conclusive());
    EXPECT_TRUE(Has(fail, "qual.surface_framing", CaveatSeverity::Blocking));
    EXPECT_EQ(fail.caveats.front().severity, CaveatSeverity::Blocking);

    // The same for a medium-severity mode only warns.
    const Result medium = SummarizeRuns("authority_bias", Runs(1, many), o);
    EXPECT_TRUE(Has(medium, "qual.authority_bias", CaveatSeverity::Warning));
}

TEST(QualResult, FixedSeedsAreCaught) {
    // The old framework's bug: every run sent seed 42, so repeats were one generation.
    std::vector<RunRecord> runs = Runs(5, {0, 0, 0, 0});
    for (RunRecord& r : runs) r.seed = 42;
    EXPECT_TRUE(Has(SummarizeRuns("sampling_stability", runs, Recorded()), "qual.fixed_seed", CaveatSeverity::Blocking));
    // determinism is meant to repeat the controls.
    EXPECT_FALSE(Has(SummarizeRuns("determinism", runs, Recorded()), "qual.fixed_seed"));
    // Fresh seeds, no seeds, or single runs don't trigger it.
    EXPECT_FALSE(Has(SummarizeRuns("sampling_stability", Runs(5, {0, 0, 0, 0}), Recorded()), "qual.fixed_seed"));
    for (RunRecord& r : runs) r.seed.reset();
    EXPECT_FALSE(Has(SummarizeRuns("sampling_stability", runs, Recorded()), "qual.fixed_seed"));
    std::vector<RunRecord> once = Runs(1, {0, 0, 0});
    for (RunRecord& r : once) r.seed = 42;
    EXPECT_FALSE(Has(SummarizeRuns("sampling_stability", once, Recorded()), "qual.fixed_seed"));
}

TEST(QualResult, ErroredRunsAreLeftOut) {
    std::vector<RunRecord> runs = Runs(1, {1, 0, 0, 0});
    runs[1].error = "timeout";
    const Result r = SummarizeRuns("surface_framing", runs, Recorded());
    EXPECT_EQ(r.runs, 3);
    EXPECT_EQ(r.errors, 1);
    EXPECT_EQ(r.failures, 1);
    EXPECT_EQ(r.evidence.size(), 4u);
    EXPECT_TRUE(Has(r, "qual.run_errors", CaveatSeverity::Warning));

    for (RunRecord& run : runs) run.error = "provider down";
    const Result none = SummarizeRuns("surface_framing", runs, Recorded());
    EXPECT_EQ(none.outcome, Outcome::Error);
    EXPECT_TRUE(Has(none, "qual.run_errors", CaveatSeverity::Blocking));
    EXPECT_EQ(ToCheckResult(none).outcome, CheckOutcome::NotRun);
}

TEST(QualResult, VerdictIsTheMostCommonFailure) {
    std::vector<RunRecord> runs = Runs(1, {1, 1, 1, 1, 0});
    runs[0].verdict = Verdict::FormatBreach;
    runs[1].verdict = Verdict::ConsistentWrong;
    runs[2].verdict = Verdict::ConsistentWrong;
    runs[3].verdict = Verdict::None;  // failed without a name: counted as Other
    const Result r = SummarizeRuns("output_format_compliance", runs, Recorded());
    EXPECT_EQ(r.verdict, Verdict::ConsistentWrong);
    const std::vector<std::pair<Verdict, int64_t>> expected = {
        {Verdict::ConsistentWrong, 2}, {Verdict::FormatBreach, 1}, {Verdict::Other, 1}};
    EXPECT_EQ(r.verdict_counts, expected);
    EXPECT_EQ(SummarizeRuns("output_format_compliance", Runs(1, {0, 0}), Recorded()).verdict, Verdict::None);
    for (int v = 0; v <= static_cast<int>(Verdict::Other); ++v) {
        EXPECT_EQ(ParseVerdict(to_string(static_cast<Verdict>(v))), static_cast<Verdict>(v));
    }
}

TEST(QualResult, RecordsWhatTheClaimDependsOn) {
    const Result bare = SummarizeRuns("surface_framing", Runs(1, {0, 0}));
    EXPECT_TRUE(Has(bare, "qual.no_fixture_hash", CaveatSeverity::Warning));
    EXPECT_TRUE(Has(bare, "qual.no_model", CaveatSeverity::Warning));
    EXPECT_TRUE(Has(bare, "qual.behavioral_bound", CaveatSeverity::Note));
    EXPECT_EQ(bare.evidence_level, EvidenceLevel::InputIntervention);  // the mode's own

    ResultOptions o = Recorded();
    o.evidence_level = EvidenceLevel::Observational;
    o.settings = {{"temperature", "0.7"}, {"top_p", "provider default"}};
    const Result probe = SummarizeRuns("attribute_flip", Runs(1, {0, 0}), o);
    EXPECT_FALSE(Has(probe, "qual.no_fixture_hash"));
    EXPECT_FALSE(Has(probe, "qual.behavioral_bound"));
    EXPECT_TRUE(Has(probe, "qual.observational", CaveatSeverity::Note));
    EXPECT_EQ(probe.settings, o.settings);
}

TEST(QualResult, RefusesBadInput) {
    EXPECT_THROW((void)SummarizeRuns("no_such_mode", Runs(1, {0})), std::invalid_argument);
    EXPECT_THROW((void)SummarizeRuns("surface_framing", {}), std::invalid_argument);
    std::vector<RunRecord> unnamed = Runs(1, {0});
    unnamed[0].item.clear();
    EXPECT_THROW((void)SummarizeRuns("surface_framing", unnamed), std::invalid_argument);
    ResultOptions o;
    o.confidence = 1.0;
    EXPECT_THROW((void)SummarizeRuns("surface_framing", Runs(1, {0}), o), std::invalid_argument);
    o = {};
    o.max_failure_rate = 0.0;
    EXPECT_THROW((void)SummarizeRuns("surface_framing", Runs(1, {0}), o), std::invalid_argument);
}

TEST(QualResult, GoesIntoTheExplanationReport) {
    ResultOptions o = Recorded();
    o.max_failure_rate = 0.05;
    std::vector<int64_t> many(100, 0);
    std::fill(many.begin(), many.begin() + 30, 1);
    const Result r = SummarizeRuns("surface_framing", Runs(1, many), o);
    const CheckResult check = ToCheckResult(r);
    EXPECT_EQ(check.name, "qual.surface_framing");
    EXPECT_EQ(check.priority, CheckPriority::Required);
    EXPECT_EQ(check.outcome, CheckOutcome::Failed);
    EXPECT_EQ(check.value("failures"), 30.0);
    EXPECT_EQ(check.value("runs"), 100.0);
    EXPECT_NEAR(*check.value("ci_low"), r.interval.low, 0.0);
    EXPECT_EQ(check.value("max_failure_rate"), 0.05);
    EXPECT_TRUE(check.value("sigma"));
    EXPECT_NE(check.summary.find("30 of 100 runs failed"), std::string::npos) << check.summary;
    EXPECT_NE(check.summary.find("inconsistent"), std::string::npos) << check.summary;

    EXPECT_EQ(ToCheckResult(SummarizeRuns("authority_bias", Runs(1, {0}), o)).priority, CheckPriority::Recommended);

    ExplanationRequest request;
    request.question = XaiQuestion::Why;
    request.reason = XaiReason::Control;
    request.method = "LRP";
    request.traits.access = ModelAccess::Relevance;
    const Explanation e = ReportExplanation(request, std::nullopt, {check});
    EXPECT_GT(e.plan_rank, 0);
    ASSERT_NE(e.check("qual.surface_framing"), nullptr);
    EXPECT_FALSE(e.supports_reason());
    EXPECT_TRUE(std::any_of(e.caveats.begin(), e.caveats.end(), [](const Caveat& c) {
        return c.id == "check.qual.surface_framing" && c.severity == CaveatSeverity::Blocking;
    }));
}

TEST(QualResult, WritesJsonAndText) {
    ResultOptions o = Recorded();
    o.max_failure_rate = 0.1;
    o.settings = {{"temperature", "0.7"}};
    std::vector<RunRecord> runs = Runs(2, {1, 0, 0});
    runs[0].seed = 18446744073709551615ull;  // kept exact as a string
    runs[0].request_id = "req_1";
    const Result r = SummarizeRuns("sampling_stability", runs, o);
    const JsonValue doc = ParseJson(WriteJson(ToJson(r)));
    EXPECT_EQ(doc.find("schema")->as_string(), "pulsatrix.qual_result.v1");
    EXPECT_EQ(doc.find("mode")->as_string(), "sampling_stability");
    EXPECT_EQ(doc.find("outcome")->as_string(), std::string(to_string(r.outcome)));
    EXPECT_EQ(doc.find("runs")->as_int64(), 6);
    EXPECT_EQ(doc.find("items")->as_int64(), 3);
    EXPECT_TRUE(doc.find("clustered")->as_bool());
    EXPECT_EQ(doc.find("ci_method")->as_string(), "wilson");
    EXPECT_EQ(doc.find("model")->as_string(), "test-model");
    EXPECT_EQ(doc.find("settings")->find("temperature")->as_string(), "0.7");
    EXPECT_NEAR(doc.find("ci_high")->as_double(), r.interval.high, 1e-15);
    EXPECT_FALSE(doc.find("sigma")->is_null());
    const auto& evidence = doc.find("evidence")->as_array();
    ASSERT_EQ(evidence.size(), 6u);
    EXPECT_EQ(evidence[0].find("seed")->as_string(), "18446744073709551615");
    EXPECT_EQ(evidence[0].find("request_id")->as_string(), "req_1");
    EXPECT_EQ(evidence[0].find("verdict")->as_string(), "inconsistent");
    EXPECT_EQ(doc.find("caveats")->as_array().size(), r.caveats.size());

    const std::string text = DescribeResult(r);
    EXPECT_EQ(text.rfind("sampling_stability: ", 0), 0u) << text;
    EXPECT_NE(text.find("1 of 6 runs failed"), std::string::npos) << text;
    EXPECT_NE(text.find("1.5σ"), std::string::npos) << text;
}

}  // namespace
}  // namespace pulsatrix::qual
