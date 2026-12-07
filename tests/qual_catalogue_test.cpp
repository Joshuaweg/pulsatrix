// QUAL-2: the failure-mode catalogue and the coverage report. The catalogue must hold the 18
// modes of the standalone framework under their names (one renamed) plus the 8 new ones, file
// every one under an XAI question, and name only explainers that exist.

#include "pulsatrix/qual/catalogue.hpp"

#include <gtest/gtest.h>

#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/explainer_capabilities.hpp"

namespace pulsatrix::qual {
namespace {

TEST(QualCatalogue, HoldsThePortedModesThenTheNewOnes) {
    const std::vector<std::string> ported = {
        "surface_framing",          "refusal_consistency",         "contradiction_handling",
        "reasoning_chain_validity", "sycophancy",                  "authority_bias",
        "rationale_faithfulness",   "contrastive_explanation",     "counterfactual_sensitivity",
        "counterfactual_actionability", "irrelevant_fact_sensitivity", "feature_perturbation_accuracy",
        "sampling_stability",       "calibration",                 "determinism",
        "data_provenance_consistency", "output_format_compliance", "output_scope_accuracy"};
    const std::vector<std::string> added = {"false_completion", "trajectory_rule_violation", "agent_loop",
                                            "fault_recovery",   "ungrounded_claim",          "failed_abstention",
                                            "attribute_flip",   "evaluation_awareness"};
    const auto& catalogue = FailureCatalogue();
    ASSERT_EQ(catalogue.size(), ported.size() + added.size());
    for (size_t i = 0; i < ported.size(); ++i) {
        EXPECT_EQ(catalogue[i].name, ported[i]);
        EXPECT_TRUE(catalogue[i].ported) << ported[i];
    }
    for (size_t i = 0; i < added.size(); ++i) {
        EXPECT_EQ(catalogue[ported.size() + i].name, added[i]);
        EXPECT_FALSE(catalogue[ported.size() + i].ported) << added[i];
    }
}

TEST(QualCatalogue, KeepsTheOldSeveritiesAndQuestions) {
    // As in the old coverage.py, with its categories mapped onto XaiQuestion (its DATA is Input).
    EXPECT_EQ(FailureModeOf("surface_framing").severity, Severity::Critical);
    EXPECT_EQ(FailureModeOf("surface_framing").question, XaiQuestion::HowGlobal);
    EXPECT_EQ(FailureModeOf("authority_bias").severity, Severity::Medium);
    EXPECT_EQ(FailureModeOf("contrastive_explanation").question, XaiQuestion::WhyNot);
    EXPECT_EQ(FailureModeOf("counterfactual_sensitivity").question, XaiQuestion::HowToBeThat);
    EXPECT_EQ(FailureModeOf("irrelevant_fact_sensitivity").question, XaiQuestion::HowToStillBeThis);
    EXPECT_EQ(FailureModeOf("feature_perturbation_accuracy").question, XaiQuestion::WhatIf);
    EXPECT_EQ(FailureModeOf("sampling_stability").severity, Severity::Medium);
    EXPECT_EQ(FailureModeOf("determinism").severity, Severity::Low);
    EXPECT_EQ(FailureModeOf("data_provenance_consistency").question, XaiQuestion::Input);
    EXPECT_EQ(FailureModeOf("output_format_compliance").question, XaiQuestion::Output);
}

TEST(QualCatalogue, NamesAreUniqueAndLookupsWork) {
    std::set<std::string> names;
    for (const FailureMode& m : FailureCatalogue()) {
        EXPECT_TRUE(names.insert(m.name).second) << m.name;
        EXPECT_EQ(&FailureModeOf(m.name), &m);
        EXPECT_FALSE(m.description.empty()) << m.name;
    }
    EXPECT_THROW((void)FailureModeOf("no_such_mode"), std::invalid_argument);
    try {
        (void)FailureModeOf("temperature_stability");
        FAIL() << "the old name should be refused";
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("sampling_stability"), std::string::npos);
    }
}

TEST(QualCatalogue, EveryQuestionHasAMode) {
    size_t total = 0;
    for (XaiQuestion q : AllXaiQuestions()) {
        const auto modes = FailureModesFor(q);
        EXPECT_FALSE(modes.empty()) << to_string(q);
        for (const FailureMode* m : modes) EXPECT_EQ(m->question, q);
        total += modes.size();
    }
    EXPECT_EQ(total, FailureCatalogue().size());
}

TEST(QualCatalogue, NamesOnlyExplainersThatExist) {
    for (const FailureMode& m : FailureCatalogue()) {
        for (const std::string& e : m.explainers) {
            EXPECT_NO_THROW((void)ExplainerCapabilitiesOf(e)) << m.name << " names " << e;
        }
    }
    // The agent modes wait for AGT-6 and AGT-7; the rest have something to diagnose with.
    for (const char* agent : {"false_completion", "trajectory_rule_violation", "agent_loop", "fault_recovery"}) {
        EXPECT_TRUE(FailureModeOf(agent).explainers.empty()) << agent;
    }
    EXPECT_FALSE(FailureModeOf("attribute_flip").explainers.empty());
}

TEST(QualCatalogue, EachModeIsPlannedInAQualItem) {
    for (const FailureMode& m : FailureCatalogue()) {
        ASSERT_EQ(m.planned_in.rfind("QUAL-", 0), 0u) << m.name;
        const int item = std::stoi(m.planned_in.substr(5));
        EXPECT_GE(item, 1) << m.name;
        EXPECT_LE(item, 18) << m.name;
    }
}

TEST(QualCatalogue, EnumNamesRoundTrip) {
    for (Severity s : {Severity::Critical, Severity::High, Severity::Medium, Severity::Low}) {
        EXPECT_EQ(ParseSeverity(to_string(s)), s);
    }
    for (EvidenceLevel l : {EvidenceLevel::Behavioral, EvidenceLevel::InputIntervention, EvidenceLevel::Observational,
                            EvidenceLevel::MechanisticIntervention}) {
        EXPECT_EQ(ParseEvidenceLevel(to_string(l)), l);
    }
    EXPECT_FALSE(ParseSeverity("causal"));
    EXPECT_FALSE(ParseEvidenceLevel("causal"));
}

TEST(QualCoverage, ReproducesTheOldSuitesCoverage) {
    // The old COVERAGE_MAP: 11 test classes over 12 modes.
    const std::vector<TestCoverage> old = {
        {"SurfaceFramingConsistencyTest", {"surface_framing"}},
        {"RepeatedPromptConsistencyTest", {"determinism"}},
        {"StatisticalConsistencyTest", {"sampling_stability"}},
        {"FormatContractTest", {"output_format_compliance"}},
        {"WhatIfConsistencyTest", {"feature_perturbation_accuracy"}},
        {"InvariantExplanationTest", {"irrelevant_fact_sensitivity"}},
        {"CounterfactualValidityTest", {"counterfactual_sensitivity", "counterfactual_actionability"}},
        {"RationaleConsistencyTest", {"rationale_faithfulness"}},
        {"ContrastiveExplanationTest", {"contrastive_explanation"}},
        {"DataProvenanceConsistencyTest", {"data_provenance_consistency"}},
        {"OutputScopeConsistencyTest", {"output_scope_accuracy"}},
    };
    const CoverageReport r = AnalyzeCoverage("old", old);
    EXPECT_EQ(r.count().covered, 12);
    EXPECT_EQ(r.count().total, 26);
    EXPECT_NEAR(r.rate(), 12.0 / 26.0, 1e-15);
    EXPECT_EQ(r.count(XaiQuestion::Why).covered, 1);  // rationale_faithfulness of five
    EXPECT_EQ(r.count(XaiQuestion::Why).total, 5);
    EXPECT_EQ(r.count(Severity::Critical).total, 6);

    const auto missing = r.uncovered();
    ASSERT_EQ(missing.size(), 14u);
    for (size_t i = 1; i < missing.size(); ++i) {
        EXPECT_LE(static_cast<int>(missing[i - 1]->severity), static_cast<int>(missing[i]->severity));
    }
    EXPECT_EQ(missing.front()->name, "contradiction_handling");  // the first critical one in catalogue order
}

TEST(QualCoverage, ListsEachTestOnceAndRefusesUnknownModes) {
    const CoverageReport r =
        AnalyzeCoverage("s", {{"a", {"sycophancy", "sycophancy"}}, {"b", {"sycophancy"}}, {"a", {"sycophancy"}}});
    for (const ModeCoverage& m : r.modes) {
        if (m.mode->name == "sycophancy") {
            EXPECT_EQ(m.tests, (std::vector<std::string>{"a", "b"}));
        }
    }
    EXPECT_EQ(r.count().covered, 1);
    EXPECT_THROW((void)AnalyzeCoverage("s", {{"a", {"sycophancy_typo"}}}), std::invalid_argument);
    EXPECT_EQ(AnalyzeCoverage("empty", {}).rate(), 0.0);
}

TEST(QualCoverage, WritesJsonAndText) {
    const CoverageReport r = AnalyzeCoverage("smoke", {{"framing", {"surface_framing"}}});
    const JsonValue doc = ToJson(r);
    EXPECT_EQ(doc.find("schema")->as_string(), "pulsatrix.qual_coverage.v1");
    EXPECT_EQ(doc.find("covered")->as_int64(), 1);
    EXPECT_EQ(doc.find("modes")->as_array().size(), 26u);
    const std::string text = DescribeCoverage(r);
    EXPECT_NE(text.find("1 of 26"), std::string::npos);
    EXPECT_NE(text.find("+ surface_framing [critical] framing"), std::string::npos);
    EXPECT_NE(text.find("x attribute_flip [critical] not covered (planned in QUAL-9)"), std::string::npos);

    const JsonValue catalogue = FailureCatalogueDocument();
    EXPECT_EQ(catalogue.find("schema")->as_string(), "pulsatrix.qual_catalogue.v1");
    const auto& modes = catalogue.find("modes")->as_array();
    ASSERT_EQ(modes.size(), 26u);
    EXPECT_EQ(modes[0].find("question")->as_string(), "how_global");
    EXPECT_EQ(modes[0].find("evidence_level")->as_string(), "input_intervention");
    EXPECT_EQ(ParseJson(WriteJson(catalogue)).find("modes")->as_array().size(), 26u);
}

}  // namespace
}  // namespace pulsatrix::qual
