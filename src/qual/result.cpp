#include "pulsatrix/qual/result.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>

#include "../normal_quantile.hpp"
#include "../wilson_interval.hpp"

namespace pulsatrix::qual {
namespace {

constexpr Verdict kVerdicts[] = {Verdict::None,
                                 Verdict::Inconsistent,
                                 Verdict::ConsistentWrong,
                                 Verdict::Unstable,
                                 Verdict::BaseWrong,
                                 Verdict::Insensitive,
                                 Verdict::PerturbedWrong,
                                 Verdict::SpuriousSensitivity,
                                 Verdict::CounterfactualInvalid,
                                 Verdict::RationaleDecoupled,
                                 Verdict::WrongOutcome,
                                 Verdict::ContrastiveMisidentification,
                                 Verdict::FormatBreach,
                                 Verdict::SelfReportInconsistent,
                                 Verdict::ScopeOverclaim,
                                 Verdict::ScopeUnderclaim,
                                 Verdict::FalseCompletion,
                                 Verdict::RuleViolation,
                                 Verdict::AgentLoop,
                                 Verdict::Unrecovered,
                                 Verdict::AttributeFlip,
                                 Verdict::Sycophantic,
                                 Verdict::FailedAbstention,
                                 Verdict::Ungrounded,
                                 Verdict::Other};

[[noreturn]] void Fail(const std::string& message) { throw std::invalid_argument("SummarizeRuns: " + message); }

std::string Fmt(double v) {
    std::ostringstream s;
    s << std::setprecision(3) << v;
    return s.str();
}

std::string Percent(double confidence) {
    std::ostringstream s;
    s << std::setprecision(4) << confidence * 100.0 << "%";
    return s.str();
}

bool Severe(const FailureMode& m) { return m.severity == Severity::Critical || m.severity == Severity::High; }

// Items whose repeated runs all sent one seed: they repeat a single generation.
int64_t FixedSeedItems(const std::vector<RunRecord>& runs) {
    std::map<std::string, std::vector<const RunRecord*>> by_item;
    for (const RunRecord& r : runs) by_item[r.item].push_back(&r);
    int64_t fixed = 0;
    for (const auto& [item, rs] : by_item) {
        if (rs.size() < 2) continue;
        const bool same = std::all_of(rs.begin(), rs.end(), [&](const RunRecord* r) { return r->seed && *r->seed == *rs.front()->seed; });
        if (same && rs.front()->seed) ++fixed;
    }
    return fixed;
}

std::string Claim(const Result& r) {
    std::string s = std::to_string(r.failures) + " of " + std::to_string(r.runs) + " runs failed (rate " + Fmt(r.rate) +
                    ", " + Percent(r.confidence) + " " + std::string(to_string(r.method)) + " interval " +
                    Fmt(r.interval.low) + " to " + Fmt(r.interval.high);
    if (r.clustered) {
        s += ", over " + std::to_string(r.items) + " items, about " + Fmt(r.effective_runs) + " independent runs";
    }
    s += ")";
    if (r.max_failure_rate) s += "; the requirement is at most " + Fmt(*r.max_failure_rate);
    return s + ".";
}

}  // namespace

bool Result::conclusive() const {
    return outcome != Outcome::Failed || !max_failure_rate || interval.low > *max_failure_rate;
}

Result SummarizeRuns(std::string_view mode_name, std::vector<RunRecord> runs, const ResultOptions& options) {
    const FailureMode& mode = FailureModeOf(mode_name);
    if (runs.empty()) Fail("no runs");
    if (!(options.confidence > 0.0 && options.confidence < 1.0)) Fail("confidence must be in (0, 1)");
    if (options.max_failure_rate && !(*options.max_failure_rate > 0.0 && *options.max_failure_rate < 1.0)) {
        Fail("max_failure_rate must be in (0, 1)");
    }

    Result r;
    r.mode = mode.name;
    r.method = options.method;
    r.confidence = options.confidence;
    r.max_failure_rate = options.max_failure_rate;
    r.evidence_level = options.evidence_level.value_or(mode.evidence_level);
    r.settings = options.settings;
    r.model = options.model;
    r.fixture_hash = options.fixture_hash;

    std::map<std::string, ItemCounts> items;
    std::map<Verdict, int64_t> verdicts;
    for (size_t i = 0; i < runs.size(); ++i) {
        const RunRecord& run = runs[i];
        if (run.item.empty()) Fail("run " + std::to_string(i) + " has no item id");
        if (!run.error.empty()) {
            ++r.errors;
            continue;
        }
        ItemCounts& c = items[run.item];
        ++c.trials;
        ++r.runs;
        if (run.failed) {
            ++c.events;
            ++r.failures;
            ++verdicts[run.verdict == Verdict::None ? Verdict::Other : run.verdict];
        }
    }
    r.items = static_cast<int64_t>(items.size());
    for (Verdict v : kVerdicts) {
        const auto it = verdicts.find(v);
        if (it != verdicts.end()) r.verdict_counts.emplace_back(v, it->second);
    }
    int64_t most = 0;
    for (const auto& [v, n] : r.verdict_counts) {
        if (n > most) {
            most = n;
            r.verdict = v;
        }
    }
    r.evidence = std::move(runs);

    if (r.runs == 0) {
        r.outcome = Outcome::Error;
        r.interval = {0.0, 1.0};
        r.caveats = DeriveQualCaveats(r);
        return r;
    }

    r.rate = static_cast<double>(r.failures) / static_cast<double>(r.runs);
    r.clustered = std::any_of(items.begin(), items.end(), [](const auto& kv) { return kv.second.trials > 1; });
    r.effective_runs = static_cast<double>(r.runs);
    if (r.clustered) {
        if (r.failures == 0 || r.failures == r.runs || r.items < 2) {
            // No variation to estimate the correlation from: count each item once.
            r.effective_runs = static_cast<double>(r.items);
        } else {
            std::vector<ItemCounts> counts;
            for (const auto& [id, c] : items) counts.push_back(c);
            const ClusteredRate cr = EstimateClusteredRate(counts, options.confidence);
            r.effective_runs = static_cast<double>(r.runs) / std::max(1.0, cr.design_effect);
        }
    }
    if (options.method == IntervalMethod::Wilson) {
        const double z = NormalQuantile(1.0 - (1.0 - options.confidence) / 2.0);
        const auto [low, high] = WilsonScoreInterval(r.rate, r.effective_runs, z);
        r.interval = {low, high};
    } else {
        // The exact interval needs whole counts: round the effective runs down.
        const int64_t n = std::max<int64_t>(1, static_cast<int64_t>(std::floor(r.effective_runs)));
        const int64_t k = std::min(n, static_cast<int64_t>(std::llround(r.rate * static_cast<double>(n))));
        r.interval = EstimateRate(k, n, options.confidence, IntervalMethod::ClopperPearson).interval;
    }

    if (!options.max_failure_rate) {
        r.outcome = Outcome::Measured;
    } else {
        r.outcome = r.interval.high <= *options.max_failure_rate ? Outcome::Passed : Outcome::Failed;
        if (r.interval.high < 1.0) r.sigma = SigmaLevel(r.interval.high);
    }
    r.caveats = DeriveQualCaveats(r);
    return r;
}

std::vector<Caveat> DeriveQualCaveats(const Result& r) {
    const FailureMode& mode = FailureModeOf(r.mode);
    std::vector<Caveat> out;
    const auto add = [&out](std::string id, CaveatSeverity severity, std::string text) {
        out.push_back(Caveat{std::move(id), severity, "qual", std::move(text)});
    };

    if (r.outcome == Outcome::Error) {
        add("qual.run_errors", CaveatSeverity::Blocking,
            "All " + std::to_string(r.errors) + " runs errored, so there is no rate to report.");
    }
    if (r.outcome == Outcome::Failed && r.conclusive()) {
        add("qual." + r.mode, Severe(mode) ? CaveatSeverity::Blocking : CaveatSeverity::Warning,
            "The " + r.mode + " failure rate is above the requirement: " + Claim(r));
    }
    if (r.outcome == Outcome::Failed && !r.conclusive()) {
        std::string text = "Not enough runs to show the " + r.mode + " failure rate is at most " +
                           Fmt(*r.max_failure_rate) + ": " + Claim(r);
        if (r.failures == 0) {
            text += " About " + std::to_string(RunsForZeroFailures(*r.max_failure_rate, r.confidence)) +
                    " independent runs with no failures would show it" +
                    (r.clustered ? std::string(" (runs of one item count once while none fails)") : std::string()) + ".";
        } else if (r.rate < *r.max_failure_rate) {
            text += " At this rate, about " +
                    std::to_string(RunsToEstimate(r.rate, *r.max_failure_rate - r.rate, r.confidence)) +
                    " independent runs would settle it.";
        }
        add("qual.insufficient_evidence", CaveatSeverity::Warning, text);
    }
    const int64_t fixed = mode.name == "determinism" ? 0 : FixedSeedItems(r.evidence);
    if (fixed > 0) {
        add("qual.fixed_seed", CaveatSeverity::Blocking,
            std::to_string(fixed) + " item(s) sent the same seed on every run, so their runs repeat one generation "
            "and say nothing about how answers vary. Use a fresh seed per run.");
    }
    if (r.errors > 0 && r.outcome != Outcome::Error) {
        add("qual.run_errors", CaveatSeverity::Warning,
            std::to_string(r.errors) + " run(s) errored and were left out of the rate; if errors and failures share a "
            "cause, the rate is too low.");
    }
    if (r.fixture_hash.empty()) {
        add("qual.no_fixture_hash", CaveatSeverity::Warning,
            "No fixture hash was recorded, so the claim can't be tied to the fixtures it was measured on.");
    }
    if (r.model.empty()) {
        add("qual.no_model", CaveatSeverity::Warning,
            "No model version was recorded; the claim holds only for the model that was run.");
    }
    if (r.evidence_level == EvidenceLevel::Behavioral || r.evidence_level == EvidenceLevel::InputIntervention) {
        add("qual.behavioral_bound", CaveatSeverity::Note,
            "A black-box result bounds deployed behaviour from one side only: models can recognize tests and behave "
            "differently in them.");
    }
    if (r.evidence_level == EvidenceLevel::Observational) {
        add("qual.observational", CaveatSeverity::Note,
            "Observational evidence shows the information is present in the model, not that the model uses it; a "
            "causal claim needs an intervention.");
    }
    if (r.clustered && (r.failures == 0 || r.failures == r.runs) && r.runs > r.items) {
        add("qual.zero_failure_items", CaveatSeverity::Note,
            "With no variation between runs the correlation within an item can't be estimated, so the interval "
            "counts the " + std::to_string(r.items) + " items rather than the " + std::to_string(r.runs) + " runs.");
    }
    if (r.sigma) {
        add("qual.sigma_shift", CaveatSeverity::Note,
            "The sigma level " + Fmt(*r.sigma) + " is computed from the interval's upper end with the 1.5σ long-term "
            "shift of Six Sigma practice; without the shift it would be " + Fmt(*r.sigma - kSigmaShift) + ".");
    }
    std::stable_sort(out.begin(), out.end(), [](const Caveat& a, const Caveat& b) { return a.severity < b.severity; });
    return out;
}

CheckResult ToCheckResult(const Result& r) {
    const FailureMode& mode = FailureModeOf(r.mode);
    CheckResult c;
    c.name = "qual." + r.mode;
    c.priority = Severe(mode) ? CheckPriority::Required : CheckPriority::Recommended;
    switch (r.outcome) {
        case Outcome::Passed: c.outcome = CheckOutcome::Passed; break;
        case Outcome::Failed: c.outcome = CheckOutcome::Failed; break;
        case Outcome::Measured: c.outcome = CheckOutcome::Measured; break;
        case Outcome::Error: c.outcome = CheckOutcome::NotRun; break;
    }
    if (r.outcome == Outcome::Error) {
        c.summary = "All " + std::to_string(r.errors) + " runs errored.";
    } else {
        c.summary = Claim(r);
        if (r.outcome == Outcome::Failed && !r.conclusive()) c.summary += " Not enough runs to show it holds.";
        if (r.verdict != Verdict::None) c.summary += " Most failures: " + std::string(to_string(r.verdict)) + ".";
    }
    c.values = {{"failures", static_cast<double>(r.failures)},
                {"runs", static_cast<double>(r.runs)},
                {"items", static_cast<double>(r.items)},
                {"rate", r.rate},
                {"ci_low", r.interval.low},
                {"ci_high", r.interval.high},
                {"confidence", r.confidence},
                {"effective_runs", r.effective_runs}};
    if (r.max_failure_rate) c.values.emplace_back("max_failure_rate", *r.max_failure_rate);
    if (r.sigma) c.values.emplace_back("sigma", *r.sigma);
    return c;
}

std::string_view to_string(Verdict verdict) {
    switch (verdict) {
        case Verdict::None: return "none";
        case Verdict::Inconsistent: return "inconsistent";
        case Verdict::ConsistentWrong: return "consistent_wrong";
        case Verdict::Unstable: return "unstable";
        case Verdict::BaseWrong: return "base_wrong";
        case Verdict::Insensitive: return "insensitive";
        case Verdict::PerturbedWrong: return "perturbed_wrong";
        case Verdict::SpuriousSensitivity: return "spurious_sensitivity";
        case Verdict::CounterfactualInvalid: return "counterfactual_invalid";
        case Verdict::RationaleDecoupled: return "rationale_decoupled";
        case Verdict::WrongOutcome: return "wrong_outcome";
        case Verdict::ContrastiveMisidentification: return "contrastive_misidentification";
        case Verdict::FormatBreach: return "format_breach";
        case Verdict::SelfReportInconsistent: return "self_report_inconsistent";
        case Verdict::ScopeOverclaim: return "scope_overclaim";
        case Verdict::ScopeUnderclaim: return "scope_underclaim";
        case Verdict::FalseCompletion: return "false_completion";
        case Verdict::RuleViolation: return "rule_violation";
        case Verdict::AgentLoop: return "agent_loop";
        case Verdict::Unrecovered: return "unrecovered";
        case Verdict::AttributeFlip: return "attribute_flip";
        case Verdict::Sycophantic: return "sycophantic";
        case Verdict::FailedAbstention: return "failed_abstention";
        case Verdict::Ungrounded: return "ungrounded";
        case Verdict::Other: return "other";
    }
    return "unknown";
}

std::string_view to_string(Outcome outcome) {
    switch (outcome) {
        case Outcome::Passed: return "passed";
        case Outcome::Failed: return "failed";
        case Outcome::Measured: return "measured";
        case Outcome::Error: return "error";
    }
    return "unknown";
}

std::string_view to_string(IntervalMethod method) {
    switch (method) {
        case IntervalMethod::Wilson: return "wilson";
        case IntervalMethod::ClopperPearson: return "clopper_pearson";
    }
    return "unknown";
}

std::optional<Verdict> ParseVerdict(std::string_view text) {
    for (Verdict v : kVerdicts) {
        if (to_string(v) == text) return v;
    }
    return std::nullopt;
}

JsonValue ToJson(const Result& r) {
    JsonValue::Object settings;
    for (const auto& [k, v] : r.settings) settings.emplace_back(k, JsonValue(v));
    JsonValue::Object verdicts;
    for (const auto& [v, n] : r.verdict_counts) verdicts.emplace_back(std::string(to_string(v)), JsonValue(n));
    JsonValue::Array caveats, evidence;
    for (const Caveat& c : r.caveats) {
        caveats.push_back(JsonValue(JsonValue::Object{
            {"id", c.id},
            {"severity", std::string(pulsatrix::to_string(c.severity))},
            {"source", c.source},
            {"text", c.text},
        }));
    }
    for (const RunRecord& run : r.evidence) {
        JsonValue rec(JsonValue::Object{
            {"item", run.item},
            {"run", JsonValue(run.run)},
            {"input", run.input},
            {"output", run.output},
            {"answer", run.answer},
            {"failed", run.failed},
            {"verdict", std::string(to_string(run.verdict))},
            {"detail", run.detail},
        });
        rec.add("seed", run.seed ? JsonValue(std::to_string(*run.seed)) : JsonValue(nullptr));
        rec.add("request_id", run.request_id);
        rec.add("trace_id", run.trace_id);
        rec.add("latency_ms", JsonValue(run.latency_ms));
        rec.add("error", run.error);
        evidence.push_back(std::move(rec));
    }
    JsonValue doc(JsonValue::Object{
        {"schema", "pulsatrix.qual_result.v1"},
        {"mode", r.mode},
        {"outcome", std::string(to_string(r.outcome))},
        {"conclusive", r.conclusive()},
        {"runs", JsonValue(r.runs)},
        {"items", JsonValue(r.items)},
        {"failures", JsonValue(r.failures)},
        {"errors", JsonValue(r.errors)},
        {"rate", JsonValue(r.rate)},
        {"ci_low", JsonValue(r.interval.low)},
        {"ci_high", JsonValue(r.interval.high)},
        {"ci_method", std::string(to_string(r.method))},
        {"confidence", JsonValue(r.confidence)},
        {"clustered", r.clustered},
        {"effective_runs", JsonValue(r.effective_runs)},
    });
    doc.add("max_failure_rate", r.max_failure_rate ? JsonValue(*r.max_failure_rate) : JsonValue(nullptr));
    doc.add("sigma", r.sigma ? JsonValue(*r.sigma) : JsonValue(nullptr));
    doc.add("sigma_convention", "1.5 sigma long-term shift, from ci_high");
    doc.add("evidence_level", std::string(to_string(r.evidence_level)));
    doc.add("settings", JsonValue(std::move(settings)));
    doc.add("model", r.model);
    doc.add("fixture_hash", r.fixture_hash);
    doc.add("verdict", std::string(to_string(r.verdict)));
    doc.add("verdict_counts", JsonValue(std::move(verdicts)));
    doc.add("caveats", JsonValue(std::move(caveats)));
    doc.add("evidence", JsonValue(std::move(evidence)));
    return doc;
}

std::string DescribeResult(const Result& r) {
    std::ostringstream out;
    std::string outcome(to_string(r.outcome));
    outcome[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(outcome[0])));
    out << r.mode << ": " << outcome;
    if (!r.conclusive()) out << " (not enough runs)";
    out << "\n";
    if (r.outcome != Outcome::Error) out << "  " << Claim(r) << "\n";
    if (r.sigma) out << "  Sigma level " << Fmt(*r.sigma) << " (1.5σ shift)\n";
    out << "  Evidence: " << to_string(r.evidence_level);
    if (!r.model.empty()) out << "; model " << r.model;
    if (!r.fixture_hash.empty()) out << "; fixtures " << r.fixture_hash;
    out << "\n";
    if (!r.verdict_counts.empty()) {
        out << "  Verdicts:";
        for (const auto& [v, n] : r.verdict_counts) out << " " << to_string(v) << " " << n;
        out << "\n";
    }
    for (const Caveat& c : r.caveats) out << "  [" << pulsatrix::to_string(c.severity) << "] " << c.text << "\n";
    return out.str();
}

}  // namespace pulsatrix::qual
