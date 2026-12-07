#include "pulsatrix/qual/runner.hpp"

#include <chrono>
#include <exception>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "../portable_random.hpp"

namespace pulsatrix::qual {

FixtureRun RunFixtures(Subject& subject, const FixtureSet& fixtures, std::string_view mode, const RunOptions& options) {
    (void)FailureModeOf(mode);
    if (options.runs < 1) throw std::invalid_argument("RunFixtures: runs must be at least 1");
    std::vector<const FixtureItem*> items;
    for (const FixtureItem& item : fixtures.items) {
        if (item.mode != mode) continue;
        for (const Variant& v : item.variants) {
            if (!item.expected_or_null(v)) {
                throw std::invalid_argument("RunFixtures: item '" + item.id + "' has no expected answer for variant '" + v.id +
                                            "'; judge it by consistency with RunMetamorphic()");
            }
        }
        items.push_back(&item);
    }
    if (items.empty()) throw std::invalid_argument("RunFixtures: no fixture item tests " + std::string(mode));

    const bool seeded = subject.accepts_seed();
    PortableRng rng{options.seed};
    std::vector<RunRecord> mode_runs, format_runs;
    bool any_schema = false;
    const bool sampling = mode == "sampling_stability" || mode == "determinism";

    for (const FixtureItem* item : items) {
        any_schema = any_schema || item->schema.has_value();
        const size_t first = mode_runs.size();
        std::set<std::string> wrong_answers;
        bool any_correct = false;
        int64_t index = 0;
        for (const Variant& variant : item->variants) {
            for (int64_t k = 0; k < options.runs; ++k, ++index) {
                RunRecord r;
                r.item = item->id;
                r.run = index;
                r.input = variant.input;
                SubjectRequest request{variant.input, std::nullopt, item->choices};
                if (seeded) request.seed = rng.next();
                const auto start = std::chrono::steady_clock::now();
                bool valid = true;
                try {
                    const SubjectResponse response = subject.respond(request);
                    r.latency_ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                    r.output = response.output;
                    r.seed = response.seed;
                    r.request_id = response.request_id;
                    r.trace_id = response.trace_id;
                    const AnswerCheck check = CheckAnswer(*item, variant, response);
                    valid = check.valid;
                    if (!check.valid) {
                        r.error = "invalid output: " + check.detail;
                    } else {
                        r.failed = !check.correct;
                        r.answer = check.answer;
                        r.detail = check.detail;
                        if (check.correct) {
                            any_correct = true;
                        } else {
                            wrong_answers.insert(check.answer);
                        }
                    }
                } catch (const std::exception& e) {
                    r.error = e.what();
                }
                if (item->schema) {
                    RunRecord f = r;
                    if (!valid) {
                        f.error.clear();
                        f.failed = true;
                        f.verdict = Verdict::FormatBreach;
                        f.detail = r.error.substr(std::string("invalid output: ").size());
                    } else {
                        f.failed = false;
                        f.detail.clear();
                    }
                    format_runs.push_back(std::move(f));
                }
                mode_runs.push_back(std::move(r));
            }
        }
        const Verdict named = !any_correct && wrong_answers.size() == 1 ? Verdict::ConsistentWrong
                              : sampling                                ? Verdict::Unstable
                                                                        : Verdict::Inconsistent;
        for (size_t i = first; i < mode_runs.size(); ++i) {
            if (mode_runs[i].failed) mode_runs[i].verdict = named;
        }
    }

    ResultOptions result = options.result;
    if (result.settings.empty()) result.settings = subject.settings();
    if (result.model.empty()) result.model = subject.model();
    if (result.fixture_hash.empty()) result.fixture_hash = fixtures.hash;
    FixtureRun out{SummarizeRuns(mode, std::move(mode_runs), result), std::nullopt};
    if (any_schema) {
        ResultOptions format = result;
        format.evidence_level.reset();
        out.format = SummarizeRuns("output_format_compliance", std::move(format_runs), format);
    }
    return out;
}

}  // namespace pulsatrix::qual
