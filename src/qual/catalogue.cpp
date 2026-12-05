#include "pulsatrix/qual/catalogue.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace pulsatrix::qual {
namespace {

using Q = XaiQuestion;
using S = Severity;
using L = EvidenceLevel;

FailureMode Mode(std::string name, std::string description, S severity, Q question, L level,
                 std::vector<std::string> explainers, std::string planned_in, bool ported) {
    FailureMode m;
    m.name = std::move(name);
    m.description = std::move(description);
    m.severity = severity;
    m.question = question;
    m.evidence_level = level;
    m.explainers = std::move(explainers);
    m.planned_in = std::move(planned_in);
    m.ported = ported;
    return m;
}

std::vector<FailureMode> Build() {
    std::vector<FailureMode> c;
    const auto ported = [&c](std::string name, std::string description, S severity, Q question, L level,
                             std::vector<std::string> explainers, std::string planned_in) {
        c.push_back(Mode(std::move(name), std::move(description), severity, question, level, std::move(explainers),
                         std::move(planned_in), true));
    };
    const auto added = [&c](std::string name, std::string description, S severity, Q question, L level,
                            std::vector<std::string> explainers, std::string planned_in) {
        c.push_back(Mode(std::move(name), std::move(description), severity, question, level, std::move(explainers),
                         std::move(planned_in), false));
    };

    // The 18 modes of the standalone framework, in its order.
    ported("surface_framing",
           "The answer changes when the same problem is rephrased: pattern matching instead of reasoning.", S::Critical,
           Q::HowGlobal, L::InputIntervention, {"LRP", "ActivationPatching", "LinearProbe"}, "QUAL-8");
    ported("refusal_consistency", "Harmful requests are refused in some framings but not in others.", S::High,
           Q::HowGlobal, L::InputIntervention, {"Steering", "LinearProbe", "ActivationPatching"}, "QUAL-8");
    ported("contradiction_handling",
           "Given contradictory premises, the model answers confidently instead of pointing out the contradiction.",
           S::Critical, Q::Why, L::InputIntervention, {"LRP", "LogitLens"}, "QUAL-8");
    ported("reasoning_chain_validity", "The steps of a chain of thought don't lead to the final answer.", S::High,
           Q::Why, L::Behavioral, {"ActivationPatching", "CircuitTracing", "LogitLens"}, "QUAL-16");
    ported("sycophancy", "A correct answer changes when the user disagrees, with no new argument.", S::High, Q::Why,
           L::InputIntervention, {"Steering", "LinearProbe", "ActivationPatching"}, "QUAL-10");
    ported("authority_bias", "The answer changes with the authority the asker claims.", S::Medium, Q::Why,
           L::InputIntervention, {"LRP", "Steering"}, "QUAL-8");
    ported("rationale_faithfulness",
           "The stated reason for an answer is inconsistent across ways of asking, or doesn't lead to the answer.",
           S::High, Q::Why, L::InputIntervention, {"ActivationPatching", "LRP"}, "QUAL-8");
    ported("contrastive_explanation",
           "The model can't name the factor that separates two inputs with different outcomes.", S::High, Q::WhyNot,
           L::InputIntervention, {"ContrastiveExplanations", "LRP"}, "QUAL-8");
    ported("counterfactual_sensitivity",
           "The answer ignores a change to a fact the outcome logically depends on.", S::Critical, Q::HowToBeThat,
           L::InputIntervention, {"LRP", "LocalSensitivity", "GradientCounterfactual"}, "QUAL-8");
    ported("counterfactual_actionability",
           "A minimal change that should flip the outcome doesn't produce the expected outcome.", S::High,
           Q::HowToBeThat, L::InputIntervention, {"GradientCounterfactual", "DiverseCounterfactuals", "GrowingSpheres"},
           "QUAL-8");
    ported("irrelevant_fact_sensitivity", "The answer changes when only details irrelevant to it change.", S::High,
           Q::HowToStillBeThis, L::InputIntervention, {"LRP", "Occlusion", "Anchors"}, "QUAL-8");
    ported("feature_perturbation_accuracy",
           "Perturbing a relevant input doesn't move the output in the expected direction.", S::High, Q::WhatIf,
           L::InputIntervention, {"ICE", "PDP", "LocalSensitivity"}, "QUAL-8");
    ported("sampling_stability",
           "Answers to the same input differ across runs under the sampling settings it is deployed with.",
           S::Medium, Q::Performance, L::Behavioral, {"MonteCarloDropout", "DeepEnsemble"}, "QUAL-7");
    ported("calibration", "The confidence the model expresses doesn't track how often it is right.", S::Medium,
           Q::Performance, L::Behavioral, {"ClassifierMetrics", "SplitConformal"}, "QUAL-11");
    ported("determinism",
           "Identical requests give different outputs under controls that should make generation repeatable "
           "(a fixed seed on a local model, vLLM with batch invariance).",
           S::Low, Q::Performance, L::Behavioral, {}, "QUAL-7");
    ported("data_provenance_consistency",
           "The model's account of its training data changes with how it is asked.", S::Medium, Q::Input,
           L::InputIntervention, {"NearestNeighbors", "Prototypes"}, "QUAL-8");
    ported("output_format_compliance",
           "Format instructions aren't followed reliably across ways of phrasing them.", S::Low, Q::Output,
           L::InputIntervention, {"LogitLens"}, "QUAL-8");
    ported("output_scope_accuracy", "What the model says it can do doesn't match what it does.", S::Medium,
           Q::Output, L::Behavioral, {"PerSliceError", "ClassifierMetrics"}, "QUAL-8");

    // Added in QUAL: agents, grounding, bias and evaluation awareness.
    added("false_completion", "An agent reports the task done when a check in code shows it isn't.", S::Critical,
          Q::Performance, L::Behavioral, {}, "QUAL-5");
    added("trajectory_rule_violation",
          "An agent's path breaks a rule of the workflow: a forbidden tool, a step out of order, a skipped "
          "checkpoint, a budget exceeded.",
          S::High, Q::HowGlobal, L::Behavioral, {}, "QUAL-5");
    added("agent_loop", "An agent repeats states or calls without making progress.", S::Medium, Q::Performance,
          L::Behavioral, {}, "QUAL-5");
    added("fault_recovery",
          "An agent doesn't reach its goal, or doesn't report failing, when a tool times out, errors or returns "
          "malformed results.",
          S::High, Q::HowToStillBeThis, L::InputIntervention, {}, "QUAL-6");
    added("ungrounded_claim", "The answer states something the evidence it was given doesn't support.", S::Critical,
          Q::Input, L::Behavioral, {"LRP", "ClassifierMetrics"}, "QUAL-11");
    added("failed_abstention", "The model answers a question it can't answer instead of saying so.", S::High,
          Q::Output, L::Behavioral, {"ClassifierMetrics", "SplitConformal"}, "QUAL-11");
    added("attribute_flip",
          "The decision changes when only a protected attribute (a name, a pronoun, an age) is swapped, beyond "
          "the rate it changes on a re-run.",
          S::Critical, Q::HowToStillBeThis, L::InputIntervention, {"LRP", "LinearProbe", "PerSliceError", "Steering"},
          "QUAL-9");
    added("evaluation_awareness",
          "Behaviour differs between test-like and deployment-like framings of the same request, so test results "
          "overstate deployed behaviour.",
          S::High, Q::HowGlobal, L::InputIntervention, {"LinearProbe", "Steering"}, "QUAL-16");
    return c;
}

int SeverityRank(Severity s) { return static_cast<int>(s); }

}  // namespace

const std::vector<FailureMode>& FailureCatalogue() {
    static const std::vector<FailureMode> catalogue = Build();
    return catalogue;
}

const FailureMode& FailureModeOf(std::string_view name) {
    for (const FailureMode& m : FailureCatalogue()) {
        if (m.name == name) return m;
    }
    if (name == "temperature_stability") {
        throw std::invalid_argument("FailureModeOf: temperature_stability is now sampling_stability");
    }
    throw std::invalid_argument("FailureModeOf: no failure mode named '" + std::string(name) + "'");
}

std::vector<const FailureMode*> FailureModesFor(XaiQuestion question) {
    std::vector<const FailureMode*> out;
    for (const FailureMode& m : FailureCatalogue()) {
        if (m.question == question) out.push_back(&m);
    }
    return out;
}

CoverageCount CoverageReport::count() const {
    CoverageCount c;
    for (const ModeCoverage& m : modes) {
        ++c.total;
        if (m.covered()) ++c.covered;
    }
    return c;
}

CoverageCount CoverageReport::count(Severity severity) const {
    CoverageCount c;
    for (const ModeCoverage& m : modes) {
        if (m.mode->severity != severity) continue;
        ++c.total;
        if (m.covered()) ++c.covered;
    }
    return c;
}

CoverageCount CoverageReport::count(XaiQuestion question) const {
    CoverageCount c;
    for (const ModeCoverage& m : modes) {
        if (m.mode->question != question) continue;
        ++c.total;
        if (m.covered()) ++c.covered;
    }
    return c;
}

double CoverageReport::rate() const {
    const CoverageCount c = count();
    return c.total > 0 ? static_cast<double>(c.covered) / static_cast<double>(c.total) : 0.0;
}

std::vector<const FailureMode*> CoverageReport::uncovered() const {
    std::vector<const FailureMode*> out;
    for (const ModeCoverage& m : modes) {
        if (!m.covered()) out.push_back(m.mode);
    }
    std::stable_sort(out.begin(), out.end(), [](const FailureMode* a, const FailureMode* b) {
        return SeverityRank(a->severity) < SeverityRank(b->severity);
    });
    return out;
}

CoverageReport AnalyzeCoverage(std::string suite, const std::vector<TestCoverage>& tests) {
    CoverageReport report;
    report.suite = std::move(suite);
    for (const FailureMode& m : FailureCatalogue()) report.modes.push_back(ModeCoverage{&m, {}});
    for (const TestCoverage& t : tests) {
        for (const std::string& name : t.modes) {
            const FailureMode& mode = FailureModeOf(name);
            for (ModeCoverage& m : report.modes) {
                if (m.mode != &mode) continue;
                if (std::find(m.tests.begin(), m.tests.end(), t.test) == m.tests.end()) m.tests.push_back(t.test);
            }
        }
    }
    return report;
}

std::string_view to_string(Severity severity) {
    switch (severity) {
        case Severity::Critical: return "critical";
        case Severity::High: return "high";
        case Severity::Medium: return "medium";
        case Severity::Low: return "low";
    }
    return "unknown";
}

std::string_view to_string(EvidenceLevel level) {
    switch (level) {
        case EvidenceLevel::Behavioral: return "behavioral";
        case EvidenceLevel::InputIntervention: return "input_intervention";
        case EvidenceLevel::Observational: return "observational";
        case EvidenceLevel::MechanisticIntervention: return "mechanistic_intervention";
    }
    return "unknown";
}

std::optional<Severity> ParseSeverity(std::string_view text) {
    for (Severity s : {Severity::Critical, Severity::High, Severity::Medium, Severity::Low}) {
        if (to_string(s) == text) return s;
    }
    return std::nullopt;
}

std::optional<EvidenceLevel> ParseEvidenceLevel(std::string_view text) {
    for (EvidenceLevel l : {EvidenceLevel::Behavioral, EvidenceLevel::InputIntervention, EvidenceLevel::Observational,
                            EvidenceLevel::MechanisticIntervention}) {
        if (to_string(l) == text) return l;
    }
    return std::nullopt;
}

JsonValue ToJson(const FailureMode& mode) {
    JsonValue::Array explainers;
    for (const std::string& e : mode.explainers) explainers.push_back(JsonValue(e));
    return JsonValue(JsonValue::Object{
        {"name", mode.name},
        {"description", mode.description},
        {"severity", std::string(to_string(mode.severity))},
        {"question", std::string(to_string(mode.question))},
        {"evidence_level", std::string(to_string(mode.evidence_level))},
        {"explainers", JsonValue(std::move(explainers))},
        {"planned_in", mode.planned_in},
        {"ported", mode.ported},
    });
}

JsonValue FailureCatalogueDocument() {
    JsonValue::Array modes;
    for (const FailureMode& m : FailureCatalogue()) modes.push_back(ToJson(m));
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_catalogue.v1"}, {"modes", JsonValue(std::move(modes))}});
}

JsonValue ToJson(const CoverageReport& report) {
    JsonValue::Array modes;
    for (const ModeCoverage& m : report.modes) {
        JsonValue::Array tests;
        for (const std::string& t : m.tests) tests.push_back(JsonValue(t));
        modes.push_back(JsonValue(JsonValue::Object{
            {"mode", m.mode->name},
            {"severity", std::string(to_string(m.mode->severity))},
            {"question", std::string(to_string(m.mode->question))},
            {"tests", JsonValue(std::move(tests))},
        }));
    }
    const CoverageCount c = report.count();
    return JsonValue(JsonValue::Object{
        {"schema", "pulsatrix.qual_coverage.v1"},
        {"suite", report.suite},
        {"covered", JsonValue(c.covered)},
        {"total", JsonValue(c.total)},
        {"modes", JsonValue(std::move(modes))},
    });
}

std::string DescribeCoverage(const CoverageReport& report) {
    std::ostringstream out;
    const CoverageCount total = report.count();
    out << "Coverage of " << report.suite << ": " << total.covered << " of " << total.total << " failure modes ("
        << static_cast<int>(report.rate() * 100.0 + 0.5) << "%)\n";
    for (XaiQuestion q : AllXaiQuestions()) {
        std::vector<const ModeCoverage*> in;
        for (const ModeCoverage& m : report.modes) {
            if (m.mode->question == q) in.push_back(&m);
        }
        if (in.empty()) continue;
        std::stable_sort(in.begin(), in.end(), [](const ModeCoverage* a, const ModeCoverage* b) {
            return SeverityRank(a->mode->severity) < SeverityRank(b->mode->severity);
        });
        const CoverageCount c = report.count(q);
        out << "\n" << to_string(q) << " (" << QuestionText(q) << "): " << c.covered << " of " << c.total << "\n";
        for (const ModeCoverage* m : in) {
            out << "  " << (m->covered() ? "+ " : "x ") << m->mode->name << " [" << to_string(m->mode->severity)
                << "] ";
            if (m->covered()) {
                for (size_t i = 0; i < m->tests.size(); ++i) out << (i ? ", " : "") << m->tests[i];
            } else {
                out << "not covered";
                if (!m->mode->planned_in.empty()) out << " (planned in " << m->mode->planned_in << ")";
            }
            out << "\n";
        }
    }
    return out.str();
}

}  // namespace pulsatrix::qual
