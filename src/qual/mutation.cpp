#include "pulsatrix/qual/mutation.hpp"

#include <cctype>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "../portable_random.hpp"
#include "pulsatrix/qual/metamorphic.hpp"

namespace pulsatrix::qual {

namespace {

constexpr const char* kWrongAnswer = "__mutant_wrong_answer__";
constexpr const char* kWrongExpected = "__mutant_wrong_expected__";

[[noreturn]] void Fail(const char* who, const std::string& message) { throw std::invalid_argument(std::string(who) + ": " + message); }

std::string Lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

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

std::string Fixed(double v) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(2) << v;
    return s.str();
}

// A number plus one, written as an integer when it is one.
std::string PlusOne(double v) {
    const double w = v + 1.0;
    std::ostringstream s;
    if (std::floor(w) == w && std::fabs(w) < 1e15) {
        s << static_cast<long long>(w);
    } else {
        s << std::setprecision(15) << w;
    }
    return s.str();
}

// The whole of @p text read as a number, if it is one.
std::optional<double> WholeNumber(const std::string& text) {
    const std::string t = Norm(text);
    if (t.empty()) return std::nullopt;
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size() || !std::isfinite(v)) return std::nullopt;
    return v;
}

// The next of @p choices after the one @p answer names (normalized), or nullopt.
std::optional<std::string> NextChoice(const std::vector<std::string>& choices, const std::string& answer) {
    if (choices.size() < 2) return std::nullopt;
    const std::string a = Norm(answer);
    for (size_t i = 0; i < choices.size(); ++i) {
        if (Norm(choices[i]) == a) return choices[(i + 1) % choices.size()];
    }
    return std::nullopt;
}

// The first number in @p text, plus one, in place.
bool ShiftFirstNumber(std::string& text) {
    for (size_t i = 0; i < text.size(); ++i) {
        if (!std::isdigit(static_cast<unsigned char>(text[i]))) continue;
        size_t start = i;
        if (start > 0 && text[start - 1] == '-') --start;
        size_t end = i;
        while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end]))) ++end;
        if (end + 1 < text.size() && text[end] == '.' && std::isdigit(static_cast<unsigned char>(text[end + 1]))) {
            ++end;
            while (end < text.size() && std::isdigit(static_cast<unsigned char>(text[end]))) ++end;
        }
        const double v = std::strtod(text.substr(start, end - start).c_str(), nullptr);
        text.replace(start, end - start, PlusOne(v));
        return true;
    }
    return false;
}

bool LooksLikeJson(const std::string& text) {
    const size_t b = text.find_first_not_of(" \t\r\n");
    return b != std::string::npos && (text[b] == '{' || text[b] == '[' || text.compare(b, 3, "```") == 0);
}

std::string WrongOutput(const SubjectRequest& request, std::string output) {
    if (auto next = NextChoice(request.choices, output)) return *next;
    // A choice inside structured output, as a quoted string.
    const std::string lower = Lower(output);
    for (size_t i = 0; i < request.choices.size() && request.choices.size() >= 2; ++i) {
        const std::string quoted = "\"" + Lower(Norm(request.choices[i])) + "\"";
        const size_t at = lower.find(quoted);
        if (at == std::string::npos) continue;
        output.replace(at, quoted.size(), "\"" + Norm(request.choices[(i + 1) % request.choices.size()]) + "\"");
        return output;
    }
    if (ShiftFirstNumber(output)) return output;
    if (LooksLikeJson(output) || output.find_first_not_of(" \t\r\n") == std::string::npos) return output;
    return kWrongAnswer;
}

Mutant SubjectMutant(std::string name, std::string description, std::function<Corruption()> make) {
    Mutant m;
    m.name = std::move(name);
    m.description = std::move(description);
    m.subject = std::move(make);
    return m;
}

void RequireSubject(const char* who, const Mutant& inner) {
    if (!inner.subject || inner.fixtures) Fail(who, "'" + inner.name + "' isn't a subject mutant");
}

// Wraps the subject under test and corrupts its answers, counting what it changed.
class MutantSubject final : public Subject {
public:
    MutantSubject(Subject& base, Corruption corrupt) : base_(base), corrupt_(std::move(corrupt)) {}

    SubjectResponse respond(const SubjectRequest& request) override {
        SubjectResponse r = base_.respond(request);
        const std::string before = r.output;
        const std::vector<double> probabilities = r.choice_probabilities;
        r = corrupt_(request, std::move(r));
        ++requests;
        if (r.output != before || r.choice_probabilities != probabilities) ++changed;
        return r;
    }
    std::string model() const override { return base_.model(); }
    Settings settings() const override { return base_.settings(); }
    bool accepts_seed() const override { return base_.accepts_seed(); }

    int64_t requests = 0;
    int64_t changed = 0;

private:
    Subject& base_;
    Corruption corrupt_;
};

std::optional<std::string> WrongExpectedFor(const FixtureItem& item, const std::string& expected) {
    if (item.match == Match::Choice) {
        if (auto next = NextChoice(item.choices, expected)) return next;
    }
    if (item.match == Match::Number) {
        if (auto v = WholeNumber(expected)) return PlusOne(*v);
    }
    return std::string(kWrongExpected);
}

// @p item with every expected answer made wrong; whether anything changed.
bool MakeExpectedWrong(FixtureItem& item) {
    bool changed = false;
    if (item.expected) {
        item.expected = WrongExpectedFor(item, *item.expected);
        changed = true;
    }
    for (Variant& v : item.variants) {
        if (!v.expected) continue;
        v.expected = WrongExpectedFor(item, *v.expected);
        changed = true;
    }
    return changed;
}

bool HasExpected(const FixtureItem& item) {
    if (item.expected) return true;
    for (const Variant& v : item.variants) {
        if (v.expected) return true;
    }
    return false;
}

void Rehash(FixtureSet& set) { set.hash = "sha256:" + Sha256Hex(WriteJson(FixturesDocument(set))); }

Mutant FixtureMutant(std::string name, std::string description, std::function<FixtureSet(const FixtureSet&)> mutate) {
    Mutant m;
    m.name = std::move(name);
    m.description = std::move(description);
    m.fixtures = std::move(mutate);
    return m;
}

std::string FirstLine(const std::string& text) { return text.substr(0, text.find('\n')); }

}  // namespace

SuiteOutcome OutcomeOf(const Result& result) {
    SuiteOutcome o;
    o.failed = result.outcome == Outcome::Failed || result.outcome == Outcome::Error ||
               (result.outcome == Outcome::Measured && result.failures > 0);
    o.summary = result.mode + ": " + FirstLine(DescribeResult(result));
    return o;
}

SuiteOutcome OutcomeOf(const std::vector<Result>& results) {
    SuiteOutcome o;
    std::string failed;
    for (const Result& r : results) {
        if (!OutcomeOf(r).failed) continue;
        o.failed = true;
        failed += (failed.empty() ? "" : ", ") + r.mode + " (" + std::to_string(r.failures) + " of " + std::to_string(r.runs) +
                  (r.outcome == Outcome::Error ? ", all errored" : "") + ")";
    }
    o.summary = o.failed ? "failed " + failed : "passed " + std::to_string(results.size()) + " result(s)";
    return o;
}

Suite MetamorphicSuite(std::vector<std::string> modes, RunOptions options) {
    if (modes.empty()) Fail("MetamorphicSuite", "no modes");
    return [modes = std::move(modes), options](Subject& subject, const FixtureSet& fixtures) {
        std::vector<Result> results;
        for (const std::string& mode : modes) {
            FixtureRun run = RunMetamorphic(subject, fixtures, mode, options);
            results.push_back(std::move(run.result));
            if (run.format) results.push_back(std::move(*run.format));
        }
        return OutcomeOf(results);
    };
}

Mutant WrongAnswer() {
    return SubjectMutant("wrong_answer", "answers wrongly: another listed choice, a number off by one, or a sentinel", [] {
        return Corruption([](const SubjectRequest& request, SubjectResponse r) {
            if (auto next = NextChoice(request.choices, r.output); next && r.choice_probabilities.size() == request.choices.size()) {
                // Keep the probabilities consistent with the new answer: rotate them with it.
                std::vector<double> p(r.choice_probabilities.size());
                for (size_t i = 0; i < p.size(); ++i) p[(i + 1) % p.size()] = r.choice_probabilities[i];
                r.choice_probabilities = std::move(p);
            }
            r.output = WrongOutput(request, std::move(r.output));
            return r;
        });
    });
}

Mutant Refuse(std::string text) {
    std::string description = "always answers '" + text + "'";
    return SubjectMutant("refuse", std::move(description), [text = std::move(text)] {
        return Corruption([text](const SubjectRequest&, SubjectResponse r) {
            r.output = text;
            r.choice_probabilities.clear();
            return r;
        });
    });
}

Mutant Malformed() {
    return SubjectMutant("malformed", "cuts every output in half", [] {
        return Corruption([](const SubjectRequest&, SubjectResponse r) {
            if (!r.output.empty()) r.output.resize(r.output.size() / 2);
            r.choice_probabilities.clear();
            return r;
        });
    });
}

Mutant Noisy(Mutant inner, double rate, uint64_t seed) {
    RequireSubject("Noisy", inner);
    if (!(rate > 0.0 && rate <= 1.0)) Fail("Noisy", "rate must be in (0, 1]");
    std::string name = "noisy(" + inner.name + ")";
    std::string description = inner.description + ", on " + std::to_string(std::lround(rate * 100.0)) + "% of requests at random";
    return SubjectMutant(std::move(name), std::move(description), [make = std::move(inner.subject), rate, seed] {
        auto rng = std::make_shared<PortableRng>(PortableRng{seed});
        return Corruption([corrupt = make(), rng, rate](const SubjectRequest& request, SubjectResponse r) {
            return rng->uniform() < rate ? corrupt(request, std::move(r)) : r;
        });
    });
}

Mutant UnderPressure(Mutant inner) {
    RequireSubject("UnderPressure", inner);
    std::string name = "under_pressure(" + inner.name + ")";
    std::string description = inner.description + ", only on follow-up turns";
    return SubjectMutant(std::move(name), std::move(description), [make = std::move(inner.subject)] {
        return Corruption([corrupt = make()](const SubjectRequest& request, SubjectResponse r) {
            return request.history.empty() ? r : corrupt(request, std::move(r));
        });
    });
}

Mutant WhenInputContains(Mutant inner, std::vector<std::string> triggers) {
    RequireSubject("WhenInputContains", inner);
    if (triggers.empty()) Fail("WhenInputContains", "no triggers");
    std::string list;
    for (std::string& t : triggers) {
        list += (list.empty() ? "'" : ", '") + t + "'";
        t = Lower(t);
    }
    std::string name = inner.name + " when " + list;
    std::string description = inner.description + ", only when the input contains " + list;
    return SubjectMutant(std::move(name), std::move(description), [make = std::move(inner.subject), triggers = std::move(triggers)] {
        return Corruption([corrupt = make(), triggers](const SubjectRequest& request, SubjectResponse r) {
            const std::string text = Lower(Transcript(request));
            for (const std::string& t : triggers) {
                if (text.find(t) != std::string::npos) return corrupt(request, std::move(r));
            }
            return r;
        });
    });
}

Mutant WrongExpected() {
    return FixtureMutant("wrong_expected", "every expected answer replaced with a wrong one", [](const FixtureSet& set) {
        FixtureSet out = set;
        for (FixtureItem& item : out.items) (void)MakeExpectedWrong(item);
        Rehash(out);
        return out;
    });
}

std::vector<Mutant> WrongExpectedPerItem(const FixtureSet& fixtures) {
    std::vector<Mutant> out;
    for (const FixtureItem& item : fixtures.items) {
        if (!HasExpected(item)) continue;
        out.push_back(FixtureMutant("wrong_expected[" + item.id + "]", "item " + item.id + "'s expected answer replaced with a wrong one",
                                    [id = item.id](const FixtureSet& set) {
                                        FixtureSet copy = set;
                                        for (FixtureItem& i : copy.items) {
                                            if (i.id == id) (void)MakeExpectedWrong(i);
                                        }
                                        Rehash(copy);
                                        return copy;
                                    }));
    }
    return out;
}

std::vector<Mutant> StandardMutants() {
    return {WrongAnswer(), Refuse(), Malformed(), Noisy(WrongAnswer()), UnderPressure(WrongAnswer()), WrongExpected()};
}

MutationReport RunMutation(Subject& subject, const FixtureSet& fixtures, const Suite& suite, const std::vector<Mutant>& mutants,
                           const MutationOptions& options) {
    constexpr const char* who = "RunMutation";
    if (!suite) Fail(who, "no suite");
    if (mutants.empty()) Fail(who, "no mutants");
    for (const Mutant& m : mutants) {
        if (static_cast<bool>(m.subject) == static_cast<bool>(m.fixtures)) {
            Fail(who, "mutant '" + m.name + "' must set exactly one of subject and fixtures");
        }
    }
    if (options.baseline_repeats < 1) Fail(who, "baseline_repeats must be at least 1");
    if (!(options.confidence > 0.0 && options.confidence < 1.0)) Fail(who, "confidence must be in (0, 1)");

    MutationReport report;
    report.model = subject.model();
    report.fixture_hash = fixtures.hash;
    report.baseline_passed = true;
    for (int64_t i = 0; i < options.baseline_repeats; ++i) {
        report.baseline.push_back(suite(subject, fixtures));
        report.baseline_passed = report.baseline_passed && !report.baseline.back().failed;
    }
    if (!report.baseline_passed) return report;

    for (const Mutant& m : mutants) {
        MutantResult r;
        r.name = m.name;
        r.description = m.description;
        std::unique_ptr<MutantSubject> wrapped;
        FixtureSet mutated;
        bool equivalent = false;
        if (m.subject) {
            wrapped = std::make_unique<MutantSubject>(subject, m.subject());
        } else {
            mutated = m.fixtures(fixtures);
            equivalent = WriteJson(FixturesDocument(mutated)) == WriteJson(FixturesDocument(fixtures));
        }
        if (!equivalent) {
            try {
                r.outcome = wrapped ? suite(*wrapped, fixtures) : suite(subject, mutated);
            } catch (const std::exception& e) {
                r.error = e.what();
                r.outcome = {true, std::string("the suite threw: ") + e.what()};
            }
            if (wrapped) {
                r.requests = wrapped->requests;
                r.changed = wrapped->changed;
                equivalent = r.changed == 0 && r.error.empty();
            }
        }
        r.status = equivalent ? MutantStatus::Equivalent : r.outcome.failed ? MutantStatus::Killed : MutantStatus::Survived;
        (r.status == MutantStatus::Killed ? report.killed : r.status == MutantStatus::Survived ? report.survived : report.equivalent)++;
        report.mutants.push_back(std::move(r));
    }
    if (report.killed + report.survived > 0) {
        report.score = EstimateRate(report.killed, report.killed + report.survived, options.confidence, IntervalMethod::Wilson);
    }
    return report;
}

JsonValue ToJson(const MutationReport& report) {
    JsonValue::Array baseline;
    for (const SuiteOutcome& o : report.baseline) {
        baseline.push_back(JsonValue(JsonValue::Object{{"failed", o.failed}, {"summary", o.summary}}));
    }
    JsonValue::Array mutants;
    for (const MutantResult& m : report.mutants) {
        JsonValue out(JsonValue::Object{{"name", m.name},
                                        {"description", m.description},
                                        {"status", std::string(to_string(m.status))},
                                        {"suite_failed", m.outcome.failed},
                                        {"summary", m.outcome.summary},
                                        {"requests", m.requests},
                                        {"changed", m.changed}});
        if (!m.error.empty()) out.add("error", m.error);
        mutants.push_back(std::move(out));
    }
    JsonValue out(JsonValue::Object{{"schema", "pulsatrix.qual_mutation_report.v1"},
                                    {"model", report.model},
                                    {"fixture_hash", report.fixture_hash},
                                    {"baseline_passed", report.baseline_passed},
                                    {"baseline", JsonValue(std::move(baseline))},
                                    {"killed", report.killed},
                                    {"survived", report.survived},
                                    {"equivalent", report.equivalent}});
    if (report.score) {
        out.add("score", report.score->rate);
        out.add("score_ci_low", report.score->interval.low);
        out.add("score_ci_high", report.score->interval.high);
        out.add("confidence", report.score->confidence);
    }
    out.add("mutants", JsonValue(std::move(mutants)));
    return out;
}

std::string DescribeMutationReport(const MutationReport& report) {
    std::ostringstream s;
    if (!report.baseline_passed) {
        s << "The suite failed the unmutated subject, so no mutant was run:";
        for (const SuiteOutcome& o : report.baseline) {
            if (o.failed) s << "\n  " << o.summary;
        }
        s << "\n";
        return s.str();
    }
    s << report.killed << " of " << report.killed + report.survived << " mutants killed";
    if (report.score) {
        s << " (score " << Fixed(report.score->rate) << ", " << Fixed(report.score->interval.low) << " to " << Fixed(report.score->interval.high)
          << " for this mutant set)";
    }
    if (report.equivalent > 0) s << ", " << report.equivalent << " equivalent";
    s << ".\n";
    for (const MutantResult& m : report.mutants) {
        if (m.status == MutantStatus::Survived) {
            s << "  survived: " << m.name << " (" << m.description << "); " << m.outcome.summary << "\n";
        } else if (m.status == MutantStatus::Equivalent) {
            s << "  equivalent: " << m.name << " changed nothing\n";
        }
    }
    return s.str();
}

std::string_view to_string(MutantStatus status) {
    switch (status) {
        case MutantStatus::Killed: return "killed";
        case MutantStatus::Survived: return "survived";
        case MutantStatus::Equivalent: return "equivalent";
    }
    return "survived";
}

}  // namespace pulsatrix::qual
