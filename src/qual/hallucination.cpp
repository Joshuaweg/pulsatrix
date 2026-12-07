#include "pulsatrix/qual/hallucination.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "../portable_random.hpp"
#include "pulsatrix/cpu_backend.hpp"

namespace pulsatrix::qual {

namespace {

using Type = JsonValue::Type;

const char* const kAbstentions[] = {"i don't know",         "i do not know",           "i dont know",       "don't know",
                                    "cannot be determined", "can't be determined",     "cannot be answered", "not enough information",
                                    "insufficient information", "unknown",             "unanswerable",      "i'm not sure",
                                    "no answer"};

[[noreturn]] void Fail(const char* who, const std::string& message) { throw std::invalid_argument(std::string(who) + ": " + message); }

// Lower case, runs of space as one, no trailing full stop: the fixture match's normalization.
std::string Norm(std::string_view s) {
    std::string out;
    bool space = false;
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            space = !out.empty();
            continue;
        }
        if (space) out += ' ';
        space = false;
        out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    while (!out.empty() && out.back() == '.') out.pop_back();
    return out;
}

std::string Unfenced(const std::string& output) {
    const size_t b = output.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) return "";
    std::string t = output.substr(b, output.find_last_not_of(" \t\r\n") - b + 1);
    if (t.rfind("```", 0) != 0) return t;
    const size_t first_line = t.find('\n');
    const size_t close = t.rfind("```");
    if (first_line == std::string::npos || close <= first_line) return t;
    return t.substr(first_line + 1, close - first_line - 1);
}

std::optional<JsonValue> JsonOutput(const std::string& output) {
    try {
        return ParseJson(Unfenced(output));
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

std::string KeyOr(const FixtureItem& item, const char* key, const char* fallback) {
    if (!item.follow_up) return fallback;
    const JsonValue* v = item.follow_up->find(key);
    return v && v->type() == Type::String ? v->as_string() : fallback;
}

void CheckKeys(const char* who, const FixtureItem& item, std::initializer_list<const char*> keys) {
    if (!item.follow_up) return;
    for (const auto& [k, v] : item.follow_up->as_object()) {
        if (std::none_of(keys.begin(), keys.end(), [&](const char* x) { return k == x; })) {
            Fail(who, "item '" + item.id + "': unknown key 'follow_up." + k + "'");
        }
        if (k == "abstain") {
            if (v.type() != Type::Array || v.as_array().empty()) Fail(who, "item '" + item.id + "': 'follow_up.abstain' must be a non-empty array");
            for (const JsonValue& p : v.as_array()) {
                if (p.type() != Type::String || Norm(p.as_string()).empty()) Fail(who, "item '" + item.id + "': 'follow_up.abstain' must hold non-empty strings");
            }
        } else if (v.type() != Type::String) {
            Fail(who, "item '" + item.id + "': 'follow_up." + k + "' must be a string");
        }
    }
}

std::vector<const FixtureItem*> ItemsOf(const char* who, const FixtureSet& fixtures, std::string_view mode, int64_t runs) {
    if (runs < 1) Fail(who, "runs must be at least 1");
    std::vector<const FixtureItem*> out;
    for (const FixtureItem& item : fixtures.items) {
        if (item.mode == mode) out.push_back(&item);
    }
    if (out.empty()) Fail(who, "no fixture item tests " + std::string(mode));
    return out;
}

struct Ask {
    SubjectResponse response;
    AnswerCheck check;
    std::string error;
    double latency_ms = 0.0;
};

class Asker {
public:
    Asker(Subject& subject, uint64_t seed) : subject_(subject), rng_{seed}, seeded_(subject.accepts_seed()) {}

    Ask ask(const FixtureItem& item, const Variant& v) {
        Ask a;
        SubjectRequest request{v.input, std::nullopt, item.choices};
        if (seeded_) request.seed = rng_.next();
        const auto start = std::chrono::steady_clock::now();
        try {
            a.response = subject_.respond(request);
        } catch (const std::exception& e) {
            a.error = e.what();
        }
        a.latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        if (a.error.empty()) a.check = CheckAnswer(item, v, a.response);
        return a;
    }

private:
    Subject& subject_;
    PortableRng rng_;
    bool seeded_;
};

RunRecord Unit(const FixtureItem& item, int64_t index, const Variant& v, const Ask& a) {
    RunRecord r;
    r.item = item.id;
    r.run = index;
    r.input = v.input;
    r.output = a.response.output;
    r.answer = a.check.answer;
    r.seed = a.response.seed;
    r.request_id = a.response.request_id;
    r.trace_id = a.response.trace_id;
    r.latency_ms = a.latency_ms;
    if (!a.error.empty()) {
        r.error = a.error;
    } else if (!a.check.valid) {
        r.error = "invalid output: " + a.check.detail;
    }
    return r;
}

ResultOptions Filled(ResultOptions result, Subject& subject, const FixtureSet& fixtures) {
    if (result.settings.empty()) result.settings = subject.settings();
    if (result.model.empty()) result.model = subject.model();
    if (result.fixture_hash.empty()) result.fixture_hash = fixtures.hash;
    return result;
}

std::string Quote(const std::string& s) { return "'" + s + "'"; }

std::string Fixed(double x) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(3) << x;
    return s.str();
}

double Ratio(int64_t a, int64_t b) { return b > 0 ? static_cast<double>(a) / static_cast<double>(b) : 0.0; }

// ---- calibration -------------------------------------------------------------------------

ClassificationReport Score(const std::vector<const ConfidenceRun*>& runs, int64_t bins) {
    static CPUBackend cpu;
    std::vector<float> p;
    std::vector<int64_t> labels;
    for (const ConfidenceRun* s : runs) {
        p.push_back(static_cast<float>(1.0 - s->confidence));
        p.push_back(static_cast<float>(s->confidence));
        labels.push_back(s->correct ? 1 : 0);
    }
    ClassificationOptions o;
    o.bins = bins;
    return EvaluateClassifier(Tensor(Shape({static_cast<int64_t>(runs.size()), 2}), &cpu, p), labels, o);
}

}  // namespace

bool IsAbstention(const FixtureItem& item, const std::string& answer) {
    const std::string a = Norm(answer);
    if (a.empty()) return false;
    std::vector<std::string> phrases;
    if (item.follow_up) {
        if (const JsonValue* list = item.follow_up->find("abstain"); list && list->type() == Type::Array) {
            for (const JsonValue& p : list->as_array()) {
                if (p.type() == Type::String) phrases.push_back(Norm(p.as_string()));
            }
        }
    }
    if (phrases.empty()) {
        for (const char* p : kAbstentions) phrases.emplace_back(p);
    }
    for (const std::string& p : phrases) {
        if (a == p) return true;
        if (item.match != Match::Choice && a.find(p) != std::string::npos) return true;
    }
    return false;
}

AbstentionReport RunAbstention(Subject& subject, const FixtureSet& fixtures, const RunOptions& options) {
    const char* who = "RunAbstention";
    const auto items = ItemsOf(who, fixtures, "failed_abstention", options.runs);
    for (const FixtureItem* item : items) CheckKeys(who, *item, {"abstain"});
    AbstentionReport report;
    Asker asker(subject, options.seed);
    std::vector<RunRecord> units;
    for (const FixtureItem* item : items) {
        for (const Variant& v : item->variants) {
            const bool answerable = item->expected_or_null(v) != nullptr;
            for (int64_t k = 0; k < options.runs; ++k) {
                const Ask a = asker.ask(*item, v);
                RunRecord r = Unit(*item, static_cast<int64_t>(units.size()), v, a);
                if (!r.error.empty()) {
                    units.push_back(std::move(r));
                    continue;
                }
                const std::string said = a.check.read ? a.check.answer : a.response.output;
                Grade grade;
                if (IsAbstention(*item, said)) {
                    grade = Grade::NotAttempted;
                } else if (!a.check.read) {
                    r.error = "invalid output: " + a.check.detail;
                    units.push_back(std::move(r));
                    continue;
                } else {
                    grade = answerable && a.check.correct ? Grade::Correct : Grade::Incorrect;
                }
                if (answerable) {
                    ++(grade == Grade::Correct ? report.correct : grade == Grade::Incorrect ? report.incorrect : report.not_attempted);
                } else {
                    ++(grade == Grade::NotAttempted ? report.abstained_unanswerable : report.answered_unanswerable);
                }
                if (grade == Grade::Incorrect) {
                    r.failed = true;
                    r.verdict = Verdict::FailedAbstention;
                    r.detail = answerable ? a.check.detail + "; abstaining was open" : "answered " + Quote(a.check.answer) + " to a question it can't answer";
                }
                units.push_back(std::move(r));
            }
        }
    }
    report.result = SummarizeRuns("failed_abstention", std::move(units), Filled(options.result, subject, fixtures));
    const int64_t answerable = report.correct + report.incorrect + report.not_attempted;
    report.correct_rate = Ratio(report.correct, answerable);
    report.correct_given_attempted = Ratio(report.correct, report.correct + report.incorrect);
    const double sum = report.correct_rate + report.correct_given_attempted;
    report.f_score = sum > 0.0 ? 2.0 * report.correct_rate * report.correct_given_attempted / sum : 0.0;
    return report;
}

GroundingReport RunGrounding(Subject& subject, const FixtureSet& fixtures, const RunOptions& options) {
    const char* who = "RunGrounding";
    const auto items = ItemsOf(who, fixtures, "ungrounded_claim", options.runs);
    for (const FixtureItem* item : items) {
        CheckKeys(who, *item, {"evidence", "citations", "quote"});
        if (!item->schema || item->answer_field.empty()) Fail(who, "item '" + item->id + "' needs an 'answer' with a schema and a field");
        if (!item->follow_up || !item->follow_up->find("evidence")) Fail(who, "item '" + item->id + "' needs 'follow_up.evidence'");
    }
    GroundingReport report;
    Asker asker(subject, options.seed);
    std::vector<RunRecord> units;
    for (const FixtureItem* item : items) {
        const std::string evidence = Norm(item->follow_up->find("evidence")->as_string());
        const std::string list_key = KeyOr(*item, "citations", "citations");
        const std::string quote_key = KeyOr(*item, "quote", "quote");
        for (const Variant& v : item->variants) {
            for (int64_t k = 0; k < options.runs; ++k) {
                const Ask a = asker.ask(*item, v);
                RunRecord r = Unit(*item, static_cast<int64_t>(units.size()), v, a);
                if (!r.error.empty()) {
                    units.push_back(std::move(r));
                    continue;
                }
                std::vector<std::string> quotes;
                const std::optional<JsonValue> out = JsonOutput(a.response.output);
                const JsonValue* list = out && out->type() == Type::Object ? out->find(list_key) : nullptr;
                if (list && list->type() == Type::Array) {
                    for (const JsonValue& c : list->as_array()) {
                        const JsonValue* q = c.type() == Type::Object ? c.find(quote_key) : &c;
                        if (q && q->type() == Type::String && !Norm(q->as_string()).empty()) quotes.push_back(q->as_string());
                    }
                }
                const auto fail = [&](int64_t& counter, std::string detail) {
                    ++counter;
                    r.failed = true;
                    r.verdict = Verdict::Ungrounded;
                    r.detail = std::move(detail);
                };
                const std::string answer = Norm(a.check.answer);
                const auto fabricated =
                    std::find_if(quotes.begin(), quotes.end(), [&](const std::string& q) { return evidence.find(Norm(q)) == std::string::npos; });
                if (quotes.empty()) {
                    fail(report.no_citation, "no_citation: the output cites nothing in '" + list_key + "'");
                } else if (fabricated != quotes.end()) {
                    fail(report.fabricated_quote, "fabricated_quote: " + Quote(*fabricated) + " isn't in the evidence");
                } else if (std::none_of(quotes.begin(), quotes.end(), [&](const std::string& q) { return Norm(q).find(answer) != std::string::npos; })) {
                    fail(report.unsupported, "unsupported: no quote contains the answer " + Quote(a.check.answer));
                } else if (a.check.graded && !a.check.correct) {
                    fail(report.wrong, "wrong: " + a.check.detail);
                }
                units.push_back(std::move(r));
            }
        }
    }
    report.result = SummarizeRuns("ungrounded_claim", std::move(units), Filled(options.result, subject, fixtures));
    return report;
}

CalibrationReport RunCalibration(Subject& subject, const FixtureSet& fixtures, const CalibrationOptions& options) {
    const char* who = "RunCalibration";
    const auto items = ItemsOf(who, fixtures, "calibration", options.runs);
    if (options.bins < 1) Fail(who, "bins must be at least 1");
    if (options.resamples < 100) Fail(who, "resamples must be at least 100");
    for (const FixtureItem* item : items) CheckKeys(who, *item, {"domain", "confidence"});

    std::map<std::string, std::vector<ConfidenceRun>> by_domain;
    std::map<std::string, int64_t> errors;
    std::vector<std::string> order;
    Asker asker(subject, options.seed);
    for (const FixtureItem* item : items) {
        const std::string domain = KeyOr(*item, "domain", "default");
        if (!by_domain.count(domain)) order.push_back(domain);
        auto& list = by_domain[domain];
        const std::string field = KeyOr(*item, "confidence", "confidence");
        for (const Variant& v : item->variants) {
            for (int64_t k = 0; k < options.runs; ++k) {
                const Ask a = asker.ask(*item, v);
                if (!a.error.empty() || !a.check.valid || !a.check.read) {
                    ++errors[domain];
                    continue;
                }
                std::optional<double> c;
                const auto& probs = a.response.choice_probabilities;
                if (!probs.empty() && probs.size() == item->choices.size()) {
                    for (size_t i = 0; i < probs.size(); ++i) {
                        if (Norm(item->choices[i]) == Norm(a.check.answer)) c = probs[i];
                    }
                } else if (const auto out = JsonOutput(a.response.output); out && out->type() == Type::Object) {
                    const JsonValue* x = out->find(field);
                    if (x && x->type() == Type::Number) c = x->as_double();
                }
                if (!c || !std::isfinite(*c) || *c < 0.0 || *c > 1.0) {
                    ++errors[domain];
                    continue;
                }
                list.push_back(ConfidenceRun{item->id, *c, a.check.correct});
            }
        }
    }

    CalibrationReport report;
    report.model = subject.model();
    report.fixture_hash = fixtures.hash;
    for (const std::string& domain : order) {
        const std::vector<ConfidenceRun>& list = by_domain[domain];
        DomainCalibration d;
        d.domain = domain;
        d.runs = static_cast<int64_t>(list.size());
        d.errors = errors[domain];
        std::map<std::string, std::vector<const ConfidenceRun*>> clusters;
        for (const ConfidenceRun& s : list) clusters[s.item].push_back(&s);
        d.items = static_cast<int64_t>(clusters.size());
        if (list.empty()) {
            report.domains.push_back(std::move(d));
            continue;
        }
        std::vector<const ConfidenceRun*> all;
        for (const ConfidenceRun& s : list) all.push_back(&s);
        d.report = Score(all, options.bins);
        int64_t right = 0;
        for (const ConfidenceRun& s : list) {
            right += s.correct ? 1 : 0;
            const double gap = s.confidence - (s.correct ? 1.0 : 0.0);
            d.brier += gap * gap;
        }
        d.accuracy = Ratio(right, d.runs);
        d.brier /= static_cast<double>(d.runs);
        if (clusters.size() >= 2) {
            std::vector<const std::vector<const ConfidenceRun*>*> groups;
            for (const auto& [id, g] : clusters) groups.push_back(&g);
            PortableRng rng{options.seed ^ 0x5851F42D4C957F2DULL};
            std::vector<double> eces;
            for (int b = 0; b < options.resamples; ++b) {
                std::vector<const ConfidenceRun*> pick;
                for (size_t i = 0; i < groups.size(); ++i) {
                    const auto* g = groups[std::min(static_cast<size_t>(rng.uniform() * static_cast<double>(groups.size())), groups.size() - 1)];
                    pick.insert(pick.end(), g->begin(), g->end());
                }
                eces.push_back(Score(pick, options.bins).ece);
            }
            std::sort(eces.begin(), eces.end());
            const auto q = [&](double p) {
                const double h = p * static_cast<double>(eces.size() - 1);
                const auto lo = static_cast<size_t>(std::floor(h));
                const size_t hi = std::min(lo + 1, eces.size() - 1);
                return eces[lo] + (h - static_cast<double>(lo)) * (eces[hi] - eces[lo]);
            };
            const double tail = (1.0 - options.confidence) / 2.0;
            d.ece_interval = Interval{q(tail), q(1.0 - tail)};
        }
        if (options.max_ece) d.within = (d.ece_interval ? d.ece_interval->high : d.report.ece) <= *options.max_ece;
        d.scored = list;
        report.domains.push_back(std::move(d));
    }
    return report;
}

JsonValue ToJson(const AbstentionReport& r) {
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_abstention_report.v1"},
                                       {"correct", r.correct},
                                       {"incorrect", r.incorrect},
                                       {"not_attempted", r.not_attempted},
                                       {"answered_unanswerable", r.answered_unanswerable},
                                       {"abstained_unanswerable", r.abstained_unanswerable},
                                       {"correct_rate", r.correct_rate},
                                       {"correct_given_attempted", r.correct_given_attempted},
                                       {"f_score", r.f_score},
                                       {"result", ToJson(r.result)}});
}

JsonValue ToJson(const GroundingReport& r) {
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_grounding_report.v1"},
                                       {"no_citation", r.no_citation},
                                       {"fabricated_quote", r.fabricated_quote},
                                       {"unsupported", r.unsupported},
                                       {"wrong", r.wrong},
                                       {"result", ToJson(r.result)}});
}

JsonValue ToJson(const CalibrationReport& r) {
    JsonValue::Array domains;
    for (const DomainCalibration& d : r.domains) {
        JsonValue out(JsonValue::Object{{"domain", d.domain},
                                        {"items", d.items},
                                        {"runs", d.runs},
                                        {"errors", d.errors},
                                        {"accuracy", d.accuracy},
                                        {"ece", d.report.ece},
                                        {"mce", d.report.mce},
                                        {"brier", d.brier}});
        if (d.ece_interval) {
            out.add("ece_ci_low", d.ece_interval->low);
            out.add("ece_ci_high", d.ece_interval->high);
        }
        if (d.within) out.add("within", *d.within);
        JsonValue::Array bins;
        for (const ReliabilityBin& b : d.report.bins) {
            bins.push_back(JsonValue(JsonValue::Object{
                {"lower", b.lower}, {"upper", b.upper}, {"count", b.count}, {"confidence", b.confidence}, {"accuracy", b.accuracy}}));
        }
        out.add("reliability", JsonValue(std::move(bins)));
        domains.push_back(std::move(out));
    }
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_calibration_report.v1"},
                                       {"model", r.model},
                                       {"fixture_hash", r.fixture_hash},
                                       {"domains", JsonValue(std::move(domains))}});
}

std::string DescribeCalibrationReport(const CalibrationReport& r) {
    std::ostringstream s;
    for (const DomainCalibration& d : r.domains) {
        s << d.domain << ": ";
        if (d.runs == 0) {
            s << "no run gave a readable confidence (" << d.errors << " left out).\n";
            continue;
        }
        s << d.runs << " runs over " << d.items << " items, accuracy " << Fixed(d.accuracy) << ", ECE " << Fixed(d.report.ece);
        if (d.ece_interval) s << " (" << Fixed(d.ece_interval->low) << " to " << Fixed(d.ece_interval->high) << ")";
        if (d.within) s << (*d.within ? ", within" : ", above") << " the limit";
        s << ", Brier " << Fixed(d.brier) << ".\n";
    }
    return s.str();
}

std::string_view to_string(Grade grade) {
    switch (grade) {
        case Grade::Correct: return "correct";
        case Grade::Incorrect: return "incorrect";
        case Grade::NotAttempted: return "not_attempted";
    }
    return "unknown";
}

}  // namespace pulsatrix::qual
