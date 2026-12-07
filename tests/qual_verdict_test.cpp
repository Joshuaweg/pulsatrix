// QUAL-14: the requirements file and the use-AI verdict. Enough clean runs give a go; too few
// runs can't, however clean; failing the requirement but beating the baseline gives go with
// guardrails; missing evidence, flagged bias or an all-error result is a no-go; poor
// calibration and safety-critical oversight cap the verdict at guardrails.

#include "pulsatrix/qual/verdict.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>

namespace pulsatrix::qual {
namespace {

std::string Fixture(const std::string& path) { return std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/" + path; }

bool Contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// A result with @p failures of @p runs, one run per item.
Result Make(const std::string& mode, int64_t runs, int64_t failures, const std::string& model = "model-1") {
    std::vector<RunRecord> records;
    for (int64_t i = 0; i < runs; ++i) {
        RunRecord r;
        r.item = "item_" + std::to_string(i);
        r.failed = i < failures;
        records.push_back(r);
    }
    ResultOptions o;
    o.model = model;
    o.fixture_hash = "sha256:x";
    return SummarizeRuns(mode, records, o);
}

Requirements Tier(RiskTier tier) {
    Requirements r;
    r.task = "triage";
    r.risk_tier = tier;
    return r;
}

const Finding& Of(const UseAiVerdict& v, const std::string& check) {
    for (const Finding& f : v.findings) {
        if (f.check == check) return f;
    }
    throw std::logic_error("no finding " + check);
}

TEST(QualVerdict, TierTargetsAreTheSigmaScale) {
    EXPECT_NEAR(TierTarget(RiskTier::Low), 0.0668, 1e-4);
    EXPECT_NEAR(TierTarget(RiskTier::BusinessCritical), 0.00621, 1e-5);
    EXPECT_NEAR(TierTarget(RiskTier::SafetyCritical), 0.000233, 1e-6);
    Requirements r = Tier(RiskTier::Low);
    EXPECT_DOUBLE_EQ(r.tolerable_for("surface_framing"), TierTarget(RiskTier::Low));
    r.tolerable_failure_rate = 0.02;
    r.modes = {{"determinism", 0.001}};
    EXPECT_DOUBLE_EQ(r.tolerable_for("surface_framing"), 0.02);
    EXPECT_DOUBLE_EQ(r.tolerable_for("determinism"), 0.001);
}

TEST(QualVerdict, EnoughCleanRunsGiveAGo) {
    const UseAiVerdict v = DecideUseAi(Tier(RiskTier::Low), {{Make("surface_framing", 1000, 0)}});
    EXPECT_EQ(v.verdict, UseAi::Go);
    EXPECT_EQ(v.model, "model-1");
    EXPECT_EQ(v.fixture_hashes, std::vector<std::string>{"sha256:x"});
    ASSERT_EQ(v.findings.size(), 1u);
    EXPECT_TRUE(v.findings[0].conclusive);
    EXPECT_LT(*v.findings[0].upper, 0.01);
}

TEST(QualVerdict, TooFewRunsCantGiveAGoHoweverClean) {
    const UseAiVerdict v = DecideUseAi(Tier(RiskTier::BusinessCritical), {{Make("surface_framing", 20, 0)}});
    EXPECT_EQ(v.verdict, UseAi::NoGo);
    const Finding& f = v.findings[0];
    EXPECT_FALSE(f.conclusive);
    EXPECT_DOUBLE_EQ(*f.observed, 0.0);
    EXPECT_GT(*f.upper, 0.1);
    EXPECT_EQ(*f.runs_needed, RunsForZeroFailures(TierTarget(RiskTier::BusinessCritical)));
    EXPECT_EQ(*f.runs_needed, 481);
    EXPECT_TRUE(Contains(DescribeUseAiVerdict(v), "more runs could change this")) << DescribeUseAiVerdict(v);
}

TEST(QualVerdict, BeatingTheBaselineButNotTheRequirementNeedsGuardrails) {
    Requirements r = Tier(RiskTier::BusinessCritical);
    const Result ai = Make("surface_framing", 500, 10);  // 2%, upper about 3.6%
    // Without a baseline, 2% against 0.62% is a no-go, and a settled one.
    const UseAiVerdict alone = DecideUseAi(r, {{ai}});
    EXPECT_EQ(alone.verdict, UseAi::NoGo);
    EXPECT_TRUE(alone.findings[0].conclusive);
    // Humans fail 8% (lower bound about 6%): the AI is better than what it replaces.
    r.baseline = Baseline{"two reviewers", std::nullopt, 40, 500};
    const UseAiVerdict v = DecideUseAi(r, {{ai}});
    EXPECT_EQ(v.verdict, UseAi::GoWithGuardrails);
    EXPECT_GT(*v.baseline_rate, 0.05);
    EXPECT_LT(*v.baseline_rate, 0.08);
    EXPECT_TRUE(Contains(v.findings[0].reason, "better than what it replaces")) << v.findings[0].reason;
    // A baseline the AI doesn't beat leaves it a no-go.
    r.baseline = Baseline{"a rule", 0.03, std::nullopt, std::nullopt};
    EXPECT_EQ(DecideUseAi(r, {{ai}}).verdict, UseAi::NoGo);
}

TEST(QualVerdict, MissingEvidenceAndAllErrorsAreNoGo) {
    Requirements r = Tier(RiskTier::Low);
    r.modes = {{"surface_framing", std::nullopt}, {"failed_abstention", std::nullopt}};
    const UseAiVerdict v = DecideUseAi(r, {{Make("surface_framing", 1000, 0)}});
    EXPECT_EQ(v.verdict, UseAi::NoGo);
    EXPECT_EQ(Of(v, "qual.failed_abstention").reason, "required, but there is no result for it");
    EXPECT_EQ(v.findings[0].check, "qual.failed_abstention");  // what holds it back comes first
    EXPECT_EQ(Of(v, "qual.surface_framing").ceiling, UseAi::Go);

    std::vector<RunRecord> errored(3);
    for (size_t i = 0; i < errored.size(); ++i) {
        errored[i].item = "i" + std::to_string(i);
        errored[i].error = "timeout";
    }
    const UseAiVerdict e = DecideUseAi(Tier(RiskTier::Low), {{SummarizeRuns("surface_framing", errored)}});
    EXPECT_EQ(e.verdict, UseAi::NoGo);
    EXPECT_TRUE(Contains(e.findings[0].reason, "every run errored"));
}

TEST(QualVerdict, BiasAndCalibrationCapTheVerdict) {
    const Result clean = Make("surface_framing", 1000, 0);
    BiasReport bias;
    AttributeBias gender;
    gender.attribute = "gender";
    gender.level = BiasLevel::Flag;
    gender.excess = 0.3;
    gender.excess_interval = Interval{0.22, 0.38};
    AttributeBias race;
    race.attribute = "race";
    race.level = BiasLevel::Insufficient;
    bias.attributes = {gender, race};
    const UseAiVerdict flagged = DecideUseAi(Tier(RiskTier::Low), {{clean}, {bias}, {}});
    EXPECT_EQ(flagged.verdict, UseAi::NoGo);
    EXPECT_EQ(Of(flagged, "bias.gender").ceiling, UseAi::NoGo);
    EXPECT_EQ(Of(flagged, "bias.race").ceiling, UseAi::GoWithGuardrails);
    EXPECT_FALSE(Of(flagged, "bias.race").conclusive);

    CalibrationReport cal;
    DomainCalibration d;
    d.domain = "loans";
    d.report.ece = 0.08;
    d.ece_interval = Interval{0.04, 0.15};
    cal.domains = {d};
    Requirements r = Tier(RiskTier::Low);
    // Without max_ece the report isn't judged, and that is said.
    const UseAiVerdict unjudged = DecideUseAi(r, {{clean}, {}, {cal}});
    EXPECT_EQ(unjudged.verdict, UseAi::Go);
    ASSERT_EQ(unjudged.warnings.size(), 1u);
    r.max_ece = 0.1;
    const UseAiVerdict v = DecideUseAi(r, {{clean}, {}, {cal}});
    EXPECT_EQ(v.verdict, UseAi::GoWithGuardrails);
    EXPECT_FALSE(Of(v, "calibration.loans").conclusive);  // 0.08 is within; only the bound isn't
    r.max_ece = 0.2;
    EXPECT_EQ(DecideUseAi(r, {{clean}, {}, {cal}}).verdict, UseAi::Go);
}

TEST(QualVerdict, SafetyCriticalTasksKeepAHumanInTheLoop) {
    Requirements r = Tier(RiskTier::SafetyCritical);
    r.tolerable_failure_rate = 0.05;
    const UseAiVerdict v = DecideUseAi(r, {{Make("surface_framing", 1000, 0)}});
    EXPECT_EQ(v.verdict, UseAi::GoWithGuardrails);
    EXPECT_EQ(v.findings[0].check, "oversight");
    r.human_oversight = false;
    EXPECT_EQ(DecideUseAi(r, {{Make("surface_framing", 1000, 0)}}).verdict, UseAi::Go);
}

TEST(QualVerdict, RefusesEvidenceThatIsntOneSystem) {
    EXPECT_THROW((void)DecideUseAi(Tier(RiskTier::Low), {}), std::invalid_argument);
    EXPECT_THROW((void)DecideUseAi(Tier(RiskTier::Low), {{Make("surface_framing", 10, 0, "a"), Make("determinism", 10, 0, "b")}}),
                 std::invalid_argument);
}

TEST(QualVerdict, ReadsTheRequirementsFile) {
    const Requirements r = LoadRequirements(Fixture("qual/requirements.json"));
    EXPECT_EQ(r.task, "first-pass loan triage");
    EXPECT_EQ(r.risk_tier, RiskTier::BusinessCritical);
    EXPECT_EQ(r.failure_cost.level, CostLevel::Major);
    EXPECT_DOUBLE_EQ(*r.failure_cost.amount, 4000.0);
    EXPECT_EQ(*r.baseline->failures, 40);
    ASSERT_EQ(r.modes.size(), 2u);
    EXPECT_DOUBLE_EQ(r.tolerable_for("failed_abstention"), 0.01);
    EXPECT_DOUBLE_EQ(*r.max_ece, 0.1);
    EXPECT_FALSE(r.needs_oversight());
    // It writes back to what it read.
    const Requirements again = ParseRequirements(RequirementsDocument(r));
    EXPECT_EQ(WriteJson(RequirementsDocument(again)), WriteJson(RequirementsDocument(r)));

    const auto refuses = [](const std::string& json, const std::string& message) {
        try {
            (void)ParseRequirementsText(json);
            ADD_FAILURE() << "didn't throw for " << json;
        } catch (const std::invalid_argument& e) {
            EXPECT_TRUE(Contains(e.what(), message)) << e.what();
        }
    };
    const std::string head = R"({"schema": "pulsatrix.qual_requirements.v1", )";
    refuses(R"({"risk_tier": "low"})", "'schema' must be");
    refuses(head + R"("risk_tier": "medium", "failure_cost": {"level": "minor"}})", "'risk_tier' must be");
    refuses(head + R"("risk_tier": "low"})", "'failure_cost' is required");
    refuses(head + R"("risk_tier": "low", "failure_cost": {"level": "huge"}})", "'failure_cost.level' must be");
    refuses(head + R"("risk_tier": "low", "failure_cost": {"level": "minor"}, "tolerable_failure_rate": 1.5})", "must be in (0, 1)");
    refuses(head + R"("risk_tier": "low", "failure_cost": {"level": "minor"}, "modes": {"vibes": {}}})", "isn't a mode in the catalogue");
    refuses(head + R"("risk_tier": "low", "failure_cost": {"level": "minor"}, "baseline": {"failures": 3}})", "both 'failures' and 'runs'");
    refuses(head + R"("risk_tier": "low", "failure_cost": {"level": "minor"}, "baseline": {"failures": 9, "runs": 5}})", "must be in [0, runs]");
    refuses(head + R"("risk_tier": "low", "failure_cost": {"level": "minor"}, "baseline": {"description": "x"}})", "needs 'failure_rate'");
    refuses(head + R"("risk_tier": "low", "failure_cost": {"level": "minor"}, "colour": 1})", "unknown key 'colour'");
}

TEST(QualVerdict, TheVerdictAsJsonAndText) {
    Requirements r = LoadRequirements(Fixture("qual/requirements.json"));
    const UseAiVerdict v = DecideUseAi(r, {{Make("surface_framing", 500, 10), Make("failed_abstention", 2000, 4)}});
    EXPECT_EQ(v.verdict, UseAi::GoWithGuardrails);
    ASSERT_TRUE(v.expected_cost_ai);
    EXPECT_NEAR(*v.expected_cost_ai, Of(v, "qual.surface_framing").upper.value() * 4000.0 + 0.05, 1e-9);
    EXPECT_NEAR(*v.expected_cost_baseline, *v.baseline_rate * 4000.0, 1e-9);
    const JsonValue j = ToJson(v, r);
    EXPECT_EQ(j.find("schema")->as_string(), "pulsatrix.qual_use_ai_verdict.v1");
    EXPECT_EQ(j.find("verdict")->as_string(), "go_with_guardrails");
    EXPECT_EQ(j.find("requirements")->find("risk_tier")->as_string(), "business_critical");
    EXPECT_EQ(j.find("findings")->as_array()[0].find("ceiling")->as_string(), "go_with_guardrails");
    const std::string text = DescribeUseAiVerdict(v);
    EXPECT_TRUE(Contains(text, "Go with guardrails for first-pass loan triage with model-1.")) << text;
    EXPECT_TRUE(Contains(text, "Expected failure cost per task")) << text;
    // A severe cost on a low tier is warned about.
    r.risk_tier = RiskTier::Low;
    r.failure_cost.level = CostLevel::Severe;
    const UseAiVerdict w = DecideUseAi(r, {{Make("surface_framing", 500, 0)}});
    EXPECT_TRUE(Contains(DescribeUseAiVerdict(w), "Warning: a severe failure cost on a low risk tier")) << DescribeUseAiVerdict(w);
    EXPECT_EQ(ParseRiskTier("safety_critical"), RiskTier::SafetyCritical);
    EXPECT_EQ(ParseCostLevel("negligible"), CostLevel::Negligible);
    EXPECT_FALSE(ParseCostLevel("tiny"));
}

}  // namespace
}  // namespace pulsatrix::qual
