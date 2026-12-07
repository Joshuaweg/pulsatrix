#include "pulsatrix/qual/consistency.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pulsatrix/qual/runner.hpp"
#include "pulsatrix/qual/statistics.hpp"

namespace pulsatrix::qual {

namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::invalid_argument("consistency certificate: " + message); }

std::string Fmt(double v) {
    std::ostringstream s;
    s.precision(3);
    s << v;
    return s.str();
}

std::string Percent(double v) { return Fmt(100.0 * v) + "%"; }

void Validate(const CertificateOptions& o) {
    if (!(o.min_consistency > 0.0 && o.min_consistency < 1.0)) Fail("min_consistency must be in (0, 1)");
    if (!(o.confidence > 0.0 && o.confidence < 1.0)) Fail("confidence must be in (0, 1)");
    if (o.runs < 1) Fail("runs must be at least 1");
    if (o.mode == "determinism") Fail("determinism needs runs that share a seed; it can't be certified here");
    (void)FailureModeOf(o.mode);
}

// The most common answer among `answers`, the first seen on a tie.
std::string Modal(const std::vector<std::string>& answers) {
    std::map<std::string, int64_t> counts;
    std::string best;
    int64_t most = 0;
    for (const std::string& a : answers) {
        const int64_t n = ++counts[a];
        if (n > most) {
            most = n;
            best = a;
        }
    }
    // A later answer can tie the leader without passing it; keep the first to reach the count.
    for (const std::string& a : answers) {
        if (counts[a] == most) return a;
    }
    return best;
}

bool Answered(const RunRecord& r) { return r.error.empty(); }

// The modal answer for each (item, input).
std::map<std::pair<std::string, std::string>, std::string> Modals(const std::vector<RunRecord>& runs) {
    std::map<std::pair<std::string, std::string>, std::vector<std::string>> answers;
    for (const RunRecord& r : runs) {
        if (Answered(r)) answers[{r.item, r.input}].push_back(r.answer);
    }
    std::map<std::pair<std::string, std::string>, std::string> out;
    for (const auto& [key, list] : answers) out[key] = Modal(list);
    return out;
}

}  // namespace

CertificatePlan PlanCertificate(const FixtureSet& fixtures, const CertificateOptions& options) {
    Validate(options);
    CertificatePlan plan;
    for (const FixtureItem& item : fixtures.items) {
        if (item.mode != options.mode) continue;
        ++plan.items;
        plan.variants += static_cast<int64_t>(item.variants.size());
    }
    if (plan.items == 0) Fail("no fixture item tests " + options.mode);
    plan.runs_per_variant = options.runs;
    plan.total_runs = plan.variants * options.runs;
    // The two-sided interval's upper end is a one-sided bound at (1 + confidence) / 2.
    plan.items_needed = RunsForZeroFailures(1.0 - options.min_consistency, (1.0 + options.confidence) / 2.0);
    plan.feasible = plan.items >= plan.items_needed;
    return plan;
}

ConsistencyCertificate CertifyConsistency(Subject& subject, const FixtureSet& fixtures, const CertificateOptions& options) {
    ConsistencyCertificate c;
    c.plan = PlanCertificate(fixtures, options);
    c.measure = options.measure;
    c.min_consistency = options.min_consistency;

    RunOptions run;
    run.runs = options.runs;
    run.seed = options.seed;
    run.result.confidence = options.confidence;
    run.result.method = IntervalMethod::ClopperPearson;
    run.result.max_failure_rate = 1.0 - options.min_consistency;
    Result result = RunFixtures(subject, fixtures, options.mode, run).result;

    const auto modals = Modals(result.evidence);
    // Whether each run was right, kept before the agreement measure replaces the failures.
    std::vector<bool> right_run;
    for (const RunRecord& rec : result.evidence) right_run.push_back(Answered(rec) && !rec.failed);
    if (options.measure == Measure::Agreement) {
        const Verdict named = options.mode == "sampling_stability" ? Verdict::Unstable : Verdict::Inconsistent;
        std::vector<RunRecord> runs = result.evidence;
        for (RunRecord& r : runs) {
            if (!Answered(r)) continue;
            const std::string& modal = modals.at({r.item, r.input});
            r.failed = r.answer != modal;
            r.verdict = r.failed ? named : Verdict::None;
            r.detail = r.failed ? "answered '" + r.answer + "' where most runs answered '" + modal + "'" : "";
        }
        ResultOptions again = run.result;
        again.settings = result.settings;
        again.model = result.model;
        again.fixture_hash = result.fixture_hash;
        result = SummarizeRuns(options.mode, std::move(runs), again);
    }
    c.result = std::move(result);
    const Result& r = c.result;
    c.consistency_lower_bound = 1.0 - r.interval.high;

    // Per item: both measures, the modal answer, the distinct answers.
    std::vector<std::string> order;
    std::map<std::string, std::vector<size_t>> by_item;
    for (size_t i = 0; i < r.evidence.size(); ++i) {
        if (!by_item.count(r.evidence[i].item)) order.push_back(r.evidence[i].item);
        by_item[r.evidence[i].item].push_back(i);
    }
    std::vector<ItemCounts> counts;
    int64_t fewest = 0;
    for (const std::string& id : order) {
        ItemConsistency item;
        item.item = id;
        std::set<std::string> distinct;
        int64_t right = 0, agree = 0, consistent = 0;
        std::string first_input;
        for (size_t i : by_item[id]) {
            const RunRecord& rec = r.evidence[i];
            if (first_input.empty()) first_input = rec.input;
            if (!Answered(rec)) continue;
            ++item.runs;
            distinct.insert(rec.answer);
            agree += rec.answer == modals.at({rec.item, rec.input}) ? 1 : 0;
            consistent += rec.failed ? 0 : 1;
            right += right_run[i] ? 1 : 0;
        }
        if (item.runs > 0) {
            item.agreement = static_cast<double>(agree) / static_cast<double>(item.runs);
            item.correct = static_cast<double>(right) / static_cast<double>(item.runs);
            item.modal_answer = modals.count({id, first_input}) ? modals.at({id, first_input}) : "";
            counts.push_back({consistent, item.runs});
            fewest = fewest == 0 ? item.runs : std::min(fewest, item.runs);
        }
        item.distinct_answers = static_cast<int64_t>(distinct.size());
        c.items.push_back(std::move(item));
    }
    for (int64_t k : options.k) {
        if (k < 1) continue;
        std::vector<ItemCounts> eligible;
        for (const ItemCounts& ic : counts) {
            if (ic.trials >= k) eligible.push_back(ic);
        }
        if (!eligible.empty()) c.pass_hat_k.emplace_back(k, PassHatK(eligible, k));
    }

    // Refusals.
    if (!c.plan.feasible) {
        c.refusals.push_back("the fixtures have " + std::to_string(c.plan.items) + " item(s) of " + options.mode +
                             "; certifying " + Percent(options.min_consistency) + " at " + Percent(options.confidence) +
                             " confidence needs at least " + std::to_string(c.plan.items_needed) +
                             ", because repeats of one item are correlated");
    }
    if (subject.accepts_seed()) {
        const bool unreported = std::any_of(r.evidence.begin(), r.evidence.end(),
                                            [](const RunRecord& rec) { return rec.error.empty() && !rec.seed; });
        if (unreported) {
            c.refusals.push_back("the subject takes seeds but didn't report the seed it used, so fresh seeds can't be verified");
        }
    }
    for (const Caveat& cav : r.caveats) {
        if (cav.severity == CaveatSeverity::Blocking) c.refusals.push_back(cav.text);
    }
    if (r.outcome == Outcome::Failed) {
        c.refusals.push_back("the upper bound on inconsistency, " + Percent(r.interval.high) + ", is above " +
                             Percent(1.0 - options.min_consistency));
    }
    c.certified = c.refusals.empty() && r.outcome == Outcome::Passed;
    if (!c.certified && c.refusals.empty()) c.refusals.push_back("no run produced an answer");

    std::ostringstream claim;
    if (c.certified) {
        claim << "Consistent on at least " << Percent(options.min_consistency) << " of runs ("
              << (options.measure == Measure::Correct ? "the expected answer" : "the most common answer") << ") with "
              << Percent(options.confidence) << " confidence: inconsistency is at most " << Percent(r.interval.high)
              << " (Clopper-Pearson, " << Fmt(r.effective_runs) << " effective runs of " << r.runs << ")";
        if (r.sigma) claim << ", sigma " << (std::isinf(*r.sigma) ? std::string("inf") : Fmt(*r.sigma)) << " with the 1.5σ shift";
        claim << "; model " << r.model << ", fixtures " << r.fixture_hash << ", settings";
        for (const auto& [k, v] : r.settings) claim << " " << k << "=" << v;
    } else {
        claim << "Not certified: " << c.refusals.front();
    }
    c.claim = claim.str();
    return c;
}

JsonValue ToJson(const ConsistencyCertificate& c) {
    JsonValue::Array refusals, pass, items;
    for (const std::string& s : c.refusals) refusals.push_back(s);
    for (const auto& [k, p] : c.pass_hat_k) pass.push_back(JsonValue(JsonValue::Object{{"k", k}, {"pass_hat_k", p}}));
    for (const ItemConsistency& i : c.items) {
        items.push_back(JsonValue(JsonValue::Object{{"item", i.item},
                                                    {"runs", i.runs},
                                                    {"correct", i.correct},
                                                    {"agreement", i.agreement},
                                                    {"modal_answer", i.modal_answer},
                                                    {"distinct_answers", i.distinct_answers}}));
    }
    const CertificatePlan& p = c.plan;
    return JsonValue(JsonValue::Object{
        {"schema", "pulsatrix.qual_certificate.v1"},
        {"certified", c.certified},
        {"claim", c.claim},
        {"refusals", JsonValue(std::move(refusals))},
        {"measure", std::string(to_string(c.measure))},
        {"min_consistency", c.min_consistency},
        {"consistency_lower_bound", c.consistency_lower_bound},
        {"plan", JsonValue(JsonValue::Object{{"items", p.items},
                                             {"variants", p.variants},
                                             {"runs_per_variant", p.runs_per_variant},
                                             {"total_runs", p.total_runs},
                                             {"items_needed", p.items_needed},
                                             {"feasible", p.feasible}})},
        {"pass_hat_k", JsonValue(std::move(pass))},
        {"items", JsonValue(std::move(items))},
        {"result", ToJson(c.result)},
    });
}

std::string DescribePlan(const CertificatePlan& p) {
    std::ostringstream s;
    s << p.items << " items, " << p.variants << " variants × " << p.runs_per_variant << " runs = " << p.total_runs
      << " runs; needs at least " << p.items_needed << " items";
    if (!p.feasible) s << " (too few: no result can certify)";
    return s.str();
}

std::string DescribeCertificate(const ConsistencyCertificate& c) {
    std::ostringstream s;
    s << (c.certified ? "CERTIFIED. " : "NOT CERTIFIED. ") << c.claim << "\n";
    for (size_t i = c.certified ? 0 : 1; i < c.refusals.size(); ++i) s << "  also: " << c.refusals[i] << "\n";
    s << "  Plan: " << DescribePlan(c.plan) << "\n";
    s << "  Consistency at least " << Percent(c.consistency_lower_bound) << " (observed " << Percent(1.0 - c.result.rate) << ")";
    if (c.result.sigma) s << ", sigma " << (std::isinf(*c.result.sigma) ? std::string("inf") : Fmt(*c.result.sigma)) << " (1.5σ shift)";
    s << "\n";
    for (const auto& [k, p] : c.pass_hat_k) s << "  pass^" << k << " " << Fmt(p) << "\n";
    std::vector<const ItemConsistency*> worst;
    for (const ItemConsistency& i : c.items) worst.push_back(&i);
    std::stable_sort(worst.begin(), worst.end(), [&](const ItemConsistency* a, const ItemConsistency* b) {
        return (c.measure == Measure::Correct ? a->correct < b->correct : a->agreement < b->agreement);
    });
    for (size_t i = 0; i < worst.size() && i < 3; ++i) {
        const ItemConsistency& it = *worst[i];
        s << "  " << it.item << ": " << it.runs << " runs, correct " << Percent(it.correct) << ", agreement "
          << Percent(it.agreement) << ", " << it.distinct_answers << " distinct answer(s)\n";
    }
    return s.str();
}

std::string_view to_string(Measure measure) { return measure == Measure::Correct ? "correct" : "agreement"; }

}  // namespace pulsatrix::qual
