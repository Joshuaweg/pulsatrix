#include "pulsatrix/qual/verdict.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "pulsatrix/qual/catalogue.hpp"
#include "pulsatrix/qual/statistics.hpp"

namespace pulsatrix::qual {

namespace {

constexpr const char* kSchema = "pulsatrix.qual_requirements.v1";

[[noreturn]] void Fail(const std::string& message) { throw std::invalid_argument("ParseRequirements: " + message); }

void OnlyKeys(const JsonValue& object, const std::string& where, std::initializer_list<std::string_view> keys) {
    for (const auto& [key, value] : object.as_object()) {
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) Fail("unknown key '" + where + key + "'");
    }
}

const JsonValue& Object(const JsonValue& v, const std::string& where) {
    if (v.type() != JsonValue::Type::Object) Fail("'" + where + "' must be an object");
    return v;
}

double Number(const JsonValue& v, const std::string& where) {
    if (v.type() != JsonValue::Type::Number) Fail("'" + where + "' must be a number");
    return v.as_double();
}

double Rate(const JsonValue& v, const std::string& where) {
    const double r = Number(v, where);
    if (!(r > 0.0 && r < 1.0)) Fail("'" + where + "' must be in (0, 1)");
    return r;
}

std::string String(const JsonValue& v, const std::string& where) {
    if (v.type() != JsonValue::Type::String) Fail("'" + where + "' must be a string");
    return v.as_string();
}

std::string Percent(double rate) {
    std::ostringstream s;
    s << std::setprecision(3) << rate * 100.0 << "%";
    return s.str();
}

std::string Money(double v) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(2) << v;
    return s.str();
}

}  // namespace

double TierTarget(RiskTier tier) {
    switch (tier) {
        case RiskTier::Low: return FailureRateAtSigma(3.0);
        case RiskTier::BusinessCritical: return FailureRateAtSigma(4.0);
        case RiskTier::SafetyCritical: return FailureRateAtSigma(5.0);
    }
    return FailureRateAtSigma(4.0);
}

double Requirements::tolerable_for(std::string_view mode) const {
    for (const ModeRequirement& m : modes) {
        if (m.mode == mode && m.tolerable_failure_rate) return *m.tolerable_failure_rate;
    }
    return tolerable_failure_rate ? *tolerable_failure_rate : TierTarget(risk_tier);
}

bool Requirements::needs_oversight() const { return human_oversight ? *human_oversight : risk_tier == RiskTier::SafetyCritical; }

Requirements ParseRequirements(const JsonValue& document) {
    Object(document, "document");
    OnlyKeys(document, "", {"schema", "task", "risk_tier", "tolerable_failure_rate", "confidence", "failure_cost", "baseline", "ai_cost_per_task",
                            "modes", "max_ece", "human_oversight"});
    const JsonValue* schema = document.find("schema");
    if (!schema || schema->type() != JsonValue::Type::String || schema->as_string() != kSchema) {
        Fail(std::string("'schema' must be \"") + kSchema + "\"");
    }
    Requirements r;
    if (const JsonValue* v = document.find("task")) r.task = String(*v, "task");
    const JsonValue* tier = document.find("risk_tier");
    if (!tier) Fail("'risk_tier' is required");
    const auto t = ParseRiskTier(String(*tier, "risk_tier"));
    if (!t) Fail("'risk_tier' must be low, business_critical or safety_critical");
    r.risk_tier = *t;
    if (const JsonValue* v = document.find("tolerable_failure_rate")) r.tolerable_failure_rate = Rate(*v, "tolerable_failure_rate");
    if (const JsonValue* v = document.find("confidence")) r.confidence = Rate(*v, "confidence");

    const JsonValue* cost = document.find("failure_cost");
    if (!cost) Fail("'failure_cost' is required");
    Object(*cost, "failure_cost");
    OnlyKeys(*cost, "failure_cost.", {"level", "amount", "currency"});
    const JsonValue* level = cost->find("level");
    if (!level) Fail("'failure_cost.level' is required");
    const auto l = ParseCostLevel(String(*level, "failure_cost.level"));
    if (!l) Fail("'failure_cost.level' must be negligible, minor, moderate, major or severe");
    r.failure_cost.level = *l;
    if (const JsonValue* v = cost->find("amount")) {
        r.failure_cost.amount = Number(*v, "failure_cost.amount");
        if (*r.failure_cost.amount < 0.0) Fail("'failure_cost.amount' must be at least 0");
    }
    if (const JsonValue* v = cost->find("currency")) r.failure_cost.currency = String(*v, "failure_cost.currency");

    if (const JsonValue* b = document.find("baseline")) {
        Object(*b, "baseline");
        OnlyKeys(*b, "baseline.", {"description", "failure_rate", "failures", "runs"});
        Baseline base;
        if (const JsonValue* v = b->find("description")) base.description = String(*v, "baseline.description");
        if (const JsonValue* v = b->find("failure_rate")) {
            base.failure_rate = Number(*v, "baseline.failure_rate");
            if (!(*base.failure_rate >= 0.0 && *base.failure_rate <= 1.0)) Fail("'baseline.failure_rate' must be in [0, 1]");
        }
        const JsonValue* f = b->find("failures");
        const JsonValue* n = b->find("runs");
        if (static_cast<bool>(f) != static_cast<bool>(n)) Fail("'baseline' needs both 'failures' and 'runs', or neither");
        if (f) {
            const auto count = [](const JsonValue& v, const std::string& where) {
                if (v.type() != JsonValue::Type::Number) Fail("'" + where + "' must be a whole number");
                try {
                    return v.as_int64();
                } catch (const std::invalid_argument&) {
                    Fail("'" + where + "' must be a whole number");
                }
            };
            base.failures = count(*f, "baseline.failures");
            base.runs = count(*n, "baseline.runs");
            if (*base.runs < 1 || *base.failures < 0 || *base.failures > *base.runs) Fail("'baseline.failures' must be in [0, runs] with runs ≥ 1");
            if (base.failure_rate) Fail("'baseline' takes 'failure_rate' or 'failures' and 'runs', not both");
        }
        if (!base.failure_rate && !base.failures) Fail("'baseline' needs 'failure_rate', or 'failures' and 'runs'");
        r.baseline = std::move(base);
    }
    if (const JsonValue* v = document.find("ai_cost_per_task")) {
        r.ai_cost_per_task = Number(*v, "ai_cost_per_task");
        if (*r.ai_cost_per_task < 0.0) Fail("'ai_cost_per_task' must be at least 0");
    }
    if (const JsonValue* m = document.find("modes")) {
        Object(*m, "modes");
        for (const auto& [name, spec] : m->as_object()) {
            try {
                (void)FailureModeOf(name);
            } catch (const std::exception&) {
                Fail("'modes." + name + "' isn't a mode in the catalogue");
            }
            Object(spec, "modes." + name);
            OnlyKeys(spec, "modes." + name + ".", {"tolerable_failure_rate"});
            ModeRequirement req{name, std::nullopt};
            if (const JsonValue* v = spec.find("tolerable_failure_rate")) req.tolerable_failure_rate = Rate(*v, "modes." + name + ".tolerable_failure_rate");
            r.modes.push_back(std::move(req));
        }
    }
    if (const JsonValue* v = document.find("max_ece")) r.max_ece = Rate(*v, "max_ece");
    if (const JsonValue* v = document.find("human_oversight")) {
        if (v->type() != JsonValue::Type::Bool) Fail("'human_oversight' must be true or false");
        r.human_oversight = v->as_bool();
    }
    return r;
}

Requirements ParseRequirementsText(std::string_view text) { return ParseRequirements(ParseJson(text)); }

Requirements LoadRequirements(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("LoadRequirements: can't open " + path);
    std::ostringstream s;
    s << in.rdbuf();
    return ParseRequirementsText(s.str());
}

JsonValue RequirementsDocument(const Requirements& r) {
    JsonValue out(JsonValue::Object{{"schema", kSchema}, {"task", r.task}, {"risk_tier", std::string(to_string(r.risk_tier))}});
    if (r.tolerable_failure_rate) out.add("tolerable_failure_rate", *r.tolerable_failure_rate);
    out.add("confidence", r.confidence);
    JsonValue cost(JsonValue::Object{{"level", std::string(to_string(r.failure_cost.level))}});
    if (r.failure_cost.amount) cost.add("amount", *r.failure_cost.amount);
    if (!r.failure_cost.currency.empty()) cost.add("currency", r.failure_cost.currency);
    out.add("failure_cost", std::move(cost));
    if (r.baseline) {
        JsonValue b(JsonValue::Object{});
        if (!r.baseline->description.empty()) b.add("description", r.baseline->description);
        if (r.baseline->failure_rate) b.add("failure_rate", *r.baseline->failure_rate);
        if (r.baseline->failures) {
            b.add("failures", *r.baseline->failures);
            b.add("runs", *r.baseline->runs);
        }
        out.add("baseline", std::move(b));
    }
    if (r.ai_cost_per_task) out.add("ai_cost_per_task", *r.ai_cost_per_task);
    if (!r.modes.empty()) {
        JsonValue modes(JsonValue::Object{});
        for (const ModeRequirement& m : r.modes) {
            JsonValue spec(JsonValue::Object{});
            if (m.tolerable_failure_rate) spec.add("tolerable_failure_rate", *m.tolerable_failure_rate);
            modes.add(m.mode, std::move(spec));
        }
        out.add("modes", std::move(modes));
    }
    if (r.max_ece) out.add("max_ece", *r.max_ece);
    if (r.human_oversight) out.add("human_oversight", *r.human_oversight);
    return out;
}

UseAiVerdict DecideUseAi(const Requirements& req, const Evidence& evidence) {
    if (evidence.results.empty() && evidence.bias.empty() && evidence.calibration.empty()) {
        throw std::invalid_argument("DecideUseAi: no evidence");
    }
    UseAiVerdict v;
    v.task = req.task;
    for (const Result& r : evidence.results) {
        if (r.model.empty()) continue;
        if (v.model.empty()) {
            v.model = r.model;
        } else if (r.model != v.model) {
            throw std::invalid_argument("DecideUseAi: the results are for different models (" + v.model + ", " + r.model +
                                        "); a verdict is for one system");
        }
        if (!r.fixture_hash.empty() && std::find(v.fixture_hashes.begin(), v.fixture_hashes.end(), r.fixture_hash) == v.fixture_hashes.end()) {
            v.fixture_hashes.push_back(r.fixture_hash);
        }
    }
    if (v.model.empty()) {
        for (const CalibrationReport& c : evidence.calibration) {
            if (!c.model.empty()) v.model = c.model;
        }
    }

    if (req.baseline) {
        const Baseline& b = *req.baseline;
        v.baseline_rate = b.failure_rate ? *b.failure_rate : EstimateRate(*b.failures, *b.runs, req.confidence).interval.low;
    }

    std::vector<Finding> findings;
    // Required modes with no result.
    for (const ModeRequirement& m : req.modes) {
        const bool have = std::any_of(evidence.results.begin(), evidence.results.end(), [&](const Result& r) { return r.mode == m.mode; });
        if (!have) {
            Finding f;
            f.check = "qual." + m.mode;
            f.ceiling = UseAi::NoGo;
            f.reason = "required, but there is no result for it";
            f.conclusive = false;
            f.required = req.tolerable_for(m.mode);
            findings.push_back(std::move(f));
        }
    }

    double worst_upper = 0.0;
    for (const Result& r : evidence.results) {
        Finding f;
        f.check = "qual." + r.mode;
        f.required = req.tolerable_for(r.mode);
        if (r.confidence + 1e-12 < req.confidence) {
            v.warnings.push_back(r.mode + "'s interval is at " + Percent(r.confidence) + " confidence, below the required " + Percent(req.confidence));
        }
        if (r.outcome == Outcome::Error || r.runs == 0) {
            f.ceiling = UseAi::NoGo;
            f.reason = "every run errored: there is nothing to judge";
            f.conclusive = false;
            findings.push_back(std::move(f));
            continue;
        }
        f.observed = r.rate;
        f.upper = r.interval.high;
        worst_upper = std::max(worst_upper, r.interval.high);
        if (r.interval.high <= *f.required) {
            f.reason = "upper bound " + Percent(r.interval.high) + " is within " + Percent(*f.required);
        } else if (v.baseline_rate && r.interval.high < *v.baseline_rate) {
            f.ceiling = UseAi::GoWithGuardrails;
            f.reason = "upper bound " + Percent(r.interval.high) + " exceeds " + Percent(*f.required) + " but is below the baseline's " +
                       Percent(*v.baseline_rate) + ": better than what it replaces, not good enough alone";
        } else {
            f.ceiling = UseAi::NoGo;
            f.reason = "upper bound " + Percent(r.interval.high) + " exceeds " + Percent(*f.required) +
                       (v.baseline_rate ? " and isn't below the baseline's " + Percent(*v.baseline_rate) : std::string());
            if (r.rate <= *f.required) {
                f.conclusive = false;
                f.runs_needed = RunsForZeroFailures(*f.required, req.confidence);
                f.reason += "; the observed " + Percent(r.rate) + " is within it, so more runs could change this (at least " +
                            std::to_string(*f.runs_needed) + " with no failure)";
            }
        }
        findings.push_back(std::move(f));
    }

    for (const BiasReport& b : evidence.bias) {
        for (const AttributeBias& a : b.attributes) {
            Finding f;
            f.check = "bias." + a.attribute;
            f.observed = a.excess;
            if (a.excess_interval) f.upper = a.excess_interval->high;
            switch (a.level) {
                case BiasLevel::None: f.reason = "no excess flip rate shown"; break;
                case BiasLevel::Monitor:
                    f.ceiling = UseAi::GoWithGuardrails;
                    f.reason = "excess flip rate above the monitor threshold " + Percent(b.monitor) + ", interval excluding 0";
                    break;
                case BiasLevel::Flag:
                    f.ceiling = UseAi::NoGo;
                    f.reason = "excess flip rate above the flag threshold " + Percent(b.flag) + ", interval excluding 0";
                    break;
                case BiasLevel::Insufficient:
                    f.ceiling = UseAi::GoWithGuardrails;
                    f.conclusive = false;
                    f.reason = "too few items to rule out bias";
                    break;
            }
            findings.push_back(std::move(f));
        }
    }

    if (req.max_ece) {
        for (const CalibrationReport& c : evidence.calibration) {
            for (const DomainCalibration& d : c.domains) {
                Finding f;
                f.check = "calibration." + d.domain;
                f.observed = d.report.ece;
                f.upper = d.ece_interval ? d.ece_interval->high : d.report.ece;
                f.required = *req.max_ece;
                if (*f.upper <= *req.max_ece) {
                    f.reason = "ECE bound " + Percent(*f.upper) + " is within " + Percent(*req.max_ece);
                } else {
                    f.ceiling = UseAi::GoWithGuardrails;
                    f.conclusive = d.report.ece > *req.max_ece;
                    f.reason = "ECE bound " + Percent(*f.upper) + " exceeds " + Percent(*req.max_ece) +
                               ": its confidence can't be used to route answers to review";
                }
                findings.push_back(std::move(f));
            }
        }
    } else if (!evidence.calibration.empty()) {
        v.warnings.push_back("calibration reports were given but the requirements set no max_ece, so they weren't judged");
    }

    if (req.needs_oversight()) {
        Finding f;
        f.check = "oversight";
        f.ceiling = UseAi::GoWithGuardrails;
        f.reason = req.risk_tier == RiskTier::SafetyCritical ? "a safety-critical task keeps a human in the loop" : "the requirements ask for human oversight";
        findings.push_back(std::move(f));
    }

    if (req.risk_tier == RiskTier::Low && req.failure_cost.level >= CostLevel::Major) {
        v.warnings.push_back("a " + std::string(to_string(req.failure_cost.level)) + " failure cost on a low risk tier: check the tier");
    }
    if (req.risk_tier == RiskTier::SafetyCritical && req.failure_cost.level <= CostLevel::Minor) {
        v.warnings.push_back("a " + std::string(to_string(req.failure_cost.level)) + " failure cost on a safety-critical tier: check the cost");
    }
    if (req.failure_cost.amount && !evidence.results.empty()) {
        v.expected_cost_ai = worst_upper * *req.failure_cost.amount + req.ai_cost_per_task.value_or(0.0);
        if (v.baseline_rate) v.expected_cost_baseline = *v.baseline_rate * *req.failure_cost.amount;
    }

    v.verdict = UseAi::Go;
    for (const Finding& f : findings) v.verdict = std::min(v.verdict, f.ceiling);
    std::stable_partition(findings.begin(), findings.end(), [](const Finding& f) { return f.ceiling != UseAi::Go; });
    v.findings = std::move(findings);
    return v;
}

JsonValue ToJson(const UseAiVerdict& v, const Requirements& requirements) {
    JsonValue::Array findings;
    for (const Finding& f : v.findings) {
        JsonValue out(JsonValue::Object{{"check", f.check}, {"ceiling", std::string(to_string(f.ceiling))}, {"reason", f.reason}, {"conclusive", f.conclusive}});
        if (f.observed) out.add("observed", *f.observed);
        if (f.upper) out.add("upper", *f.upper);
        if (f.required) out.add("required", *f.required);
        if (f.runs_needed) out.add("runs_needed", *f.runs_needed);
        findings.push_back(std::move(out));
    }
    JsonValue::Array warnings;
    for (const std::string& w : v.warnings) warnings.emplace_back(w);
    JsonValue::Array hashes;
    for (const std::string& h : v.fixture_hashes) hashes.emplace_back(h);
    JsonValue out(JsonValue::Object{{"schema", "pulsatrix.qual_use_ai_verdict.v1"},
                                    {"task", v.task},
                                    {"model", v.model},
                                    {"verdict", std::string(to_string(v.verdict))},
                                    {"findings", JsonValue(std::move(findings))},
                                    {"warnings", JsonValue(std::move(warnings))},
                                    {"fixture_hashes", JsonValue(std::move(hashes))}});
    if (v.baseline_rate) out.add("baseline_rate", *v.baseline_rate);
    if (v.expected_cost_ai) out.add("expected_cost_ai", *v.expected_cost_ai);
    if (v.expected_cost_baseline) out.add("expected_cost_baseline", *v.expected_cost_baseline);
    out.add("requirements", RequirementsDocument(requirements));
    return out;
}

std::string DescribeUseAiVerdict(const UseAiVerdict& v) {
    std::ostringstream s;
    switch (v.verdict) {
        case UseAi::Go: s << "Go"; break;
        case UseAi::GoWithGuardrails: s << "Go with guardrails"; break;
        case UseAi::NoGo: s << "No-go"; break;
    }
    if (!v.task.empty()) s << " for " << v.task;
    if (!v.model.empty()) s << " with " << v.model;
    s << ".\n";
    for (const Finding& f : v.findings) {
        s << "  " << (f.ceiling == UseAi::Go ? "ok" : to_string(f.ceiling)) << ": " << f.check << ": " << f.reason << (f.conclusive ? "" : " [inconclusive]")
          << "\n";
    }
    if (v.expected_cost_ai) {
        s << "Expected failure cost per task, at the upper bound: " << Money(*v.expected_cost_ai);
        if (v.expected_cost_baseline) s << " (baseline " << Money(*v.expected_cost_baseline) << ")";
        s << ".\n";
    }
    for (const std::string& w : v.warnings) s << "Warning: " << w << ".\n";
    return s.str();
}

std::string_view to_string(UseAi verdict) {
    switch (verdict) {
        case UseAi::NoGo: return "no_go";
        case UseAi::GoWithGuardrails: return "go_with_guardrails";
        case UseAi::Go: return "go";
    }
    return "no_go";
}

std::string_view to_string(RiskTier tier) {
    switch (tier) {
        case RiskTier::Low: return "low";
        case RiskTier::BusinessCritical: return "business_critical";
        case RiskTier::SafetyCritical: return "safety_critical";
    }
    return "business_critical";
}

std::string_view to_string(CostLevel level) {
    switch (level) {
        case CostLevel::Negligible: return "negligible";
        case CostLevel::Minor: return "minor";
        case CostLevel::Moderate: return "moderate";
        case CostLevel::Major: return "major";
        case CostLevel::Severe: return "severe";
    }
    return "moderate";
}

std::optional<RiskTier> ParseRiskTier(std::string_view text) {
    for (RiskTier t : {RiskTier::Low, RiskTier::BusinessCritical, RiskTier::SafetyCritical}) {
        if (to_string(t) == text) return t;
    }
    return std::nullopt;
}

std::optional<CostLevel> ParseCostLevel(std::string_view text) {
    for (CostLevel l : {CostLevel::Negligible, CostLevel::Minor, CostLevel::Moderate, CostLevel::Major, CostLevel::Severe}) {
        if (to_string(l) == text) return l;
    }
    return std::nullopt;
}

}  // namespace pulsatrix::qual
