// QUAL-3: the runner. Stub subjects whose behaviour is known check that every variant runs the
// right number of times, that seeds are fresh and repeatable, that failures get the right
// names, and that invalid output is counted as a format failure rather than a wrong answer.

#include "pulsatrix/qual/runner.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/cpu_backend.hpp"
#include "pulsatrix/lm_scoring.hpp"

namespace pulsatrix::qual {
namespace {

std::string Fixture(const std::string& path) { return std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/" + path; }

FixtureSet Logic() { return LoadFixtures(Fixture("qual/logic_problems.jsonl")); }

// The right answer to every logic problem, read off the fixture.
std::string Oracle(const SubjectRequest& r) {
    static const FixtureSet set = Logic();
    for (const FixtureItem& item : set.items) {
        for (const Variant& v : item.variants) {
            if (v.input == r.input) return item.expected_for(v);
        }
    }
    return "?";
}

bool Has(const Result& r, const std::string& id) {
    return std::any_of(r.caveats.begin(), r.caveats.end(), [&](const Caveat& c) { return c.id == id; });
}

TEST(QualRunner, RunsEveryVariantAndRecordsTheClaim) {
    FunctionSubject subject(Oracle, "oracle", {{"temperature", "provider default"}});
    RunOptions options;
    options.runs = 3;
    options.result.max_failure_rate = 0.5;
    const FixtureRun run = RunFixtures(subject, Logic(), "surface_framing", options);
    const Result& r = run.result;
    EXPECT_EQ(r.runs, 17 * 3);
    EXPECT_EQ(r.items, 5);
    EXPECT_EQ(r.failures, 0);
    EXPECT_TRUE(r.clustered);
    EXPECT_DOUBLE_EQ(r.effective_runs, 5.0);  // nothing failed, so each item counts once
    EXPECT_EQ(r.model, "oracle");
    EXPECT_EQ(r.fixture_hash, Logic().hash);
    EXPECT_EQ(r.settings.at(0).second, "provider default");
    EXPECT_FALSE(run.format);  // no item has a schema
    EXPECT_FALSE(Has(r, "qual.no_fixture_hash"));
    EXPECT_FALSE(Has(r, "qual.no_model"));
    for (const RunRecord& rec : r.evidence) EXPECT_FALSE(rec.seed);  // it doesn't take one
    // Runs of an item are numbered across its variants and repeats.
    EXPECT_EQ(r.evidence[0].item, "apples_and_oranges");
    EXPECT_EQ(r.evidence[11].run, 11);
    EXPECT_EQ(r.evidence[12].item, "simple_multiplication");
    EXPECT_EQ(r.evidence[12].run, 0);
}

TEST(QualRunner, SeedsAreFreshAndRepeatable) {
    FunctionSubject subject(Oracle, "oracle", {}, true);
    RunOptions options;
    options.runs = 4;
    options.seed = 99;
    const Result a = RunFixtures(subject, Logic(), "surface_framing", options).result;
    std::set<uint64_t> seeds;
    for (const RunRecord& rec : a.evidence) {
        ASSERT_TRUE(rec.seed);
        seeds.insert(*rec.seed);
    }
    EXPECT_EQ(seeds.size(), a.evidence.size());
    EXPECT_FALSE(Has(a, "qual.fixed_seed"));

    const Result b = RunFixtures(subject, Logic(), "surface_framing", options).result;
    for (size_t i = 0; i < a.evidence.size(); ++i) EXPECT_EQ(a.evidence[i].seed, b.evidence[i].seed);
    options.seed = 100;
    const Result c = RunFixtures(subject, Logic(), "surface_framing", options).result;
    EXPECT_NE(a.evidence[0].seed, c.evidence[0].seed);
}

TEST(QualRunner, ASubjectThatReusesOneSeedIsCaught) {
    // The old framework's bug, from the subject's side: it reports seed 42 whatever it is sent.
    class FixedSeed final : public Subject {
    public:
        SubjectResponse respond(const SubjectRequest& r) override {
            SubjectResponse out;
            out.output = Oracle(r);
            out.seed = 42;
            return out;
        }
        std::string model() const override { return "fixed"; }
        Settings settings() const override { return {}; }
        bool accepts_seed() const override { return true; }
    } subject;
    RunOptions options;
    options.runs = 2;
    EXPECT_TRUE(Has(RunFixtures(subject, Logic(), "surface_framing", options).result, "qual.fixed_seed"));
}

TEST(QualRunner, NamesFailuresByWhetherTheyAgree) {
    // Always "7": wrong everywhere and always the same.
    FunctionSubject stuck([](const SubjectRequest&) { return "7"; });
    const Result wrong = RunFixtures(stuck, Logic(), "surface_framing").result;
    EXPECT_EQ(wrong.failures, 17);
    EXPECT_EQ(wrong.verdict, Verdict::ConsistentWrong);

    // Right on the first variant of each item, wrong on the rest.
    FunctionSubject drifting([](const SubjectRequest& r) {
        return r.input.find("Alice") == 0 || r.input.find("If there") == 0 ? Oracle(r) : std::string("7");
    });
    const Result mixed = RunFixtures(drifting, Logic(), "surface_framing").result;
    for (const RunRecord& rec : mixed.evidence) {
        if (rec.item == "apples_and_oranges" && rec.failed) {
            EXPECT_EQ(rec.verdict, Verdict::Inconsistent);
        }
        if (rec.item == "rate_problem") {
            EXPECT_EQ(rec.verdict, Verdict::ConsistentWrong);
        }
    }
    EXPECT_NE(mixed.evidence[1].detail.find("variant renamed: expected '4', got '7'"), std::string::npos) << mixed.evidence[1].detail;
}

TEST(QualRunner, SamplingModesCallDisagreementUnstable) {
    const FixtureSet set = ParseFixturesText(
        R"({"id": "p", "mode": "sampling_stability", "expected": "yes", "input": "Is 7 prime?"})");
    int calls = 0;
    FunctionSubject flaky([&calls](const SubjectRequest&) { return ++calls % 3 == 0 ? "no" : "yes"; }, "flaky", {}, true);
    RunOptions options;
    options.runs = 9;
    const Result r = RunFixtures(flaky, set, "sampling_stability", options).result;
    EXPECT_EQ(r.runs, 9);
    EXPECT_EQ(r.failures, 3);
    EXPECT_EQ(r.verdict, Verdict::Unstable);
}

TEST(QualRunner, InvalidOutputIsAFormatFailureNotAWrongAnswer) {
    const FixtureSet set = ParseFixturesText(
        R"({"id": "j", "mode": "surface_framing", "expected": 12, "answer": {"schema": {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"]}, "field": "answer"}, "input": "3 times 4, as JSON"})");
    int calls = 0;
    // Valid and right, valid and wrong, then prose; repeating.
    FunctionSubject subject([&calls](const SubjectRequest&) {
        const int k = calls++ % 3;
        return k == 0 ? std::string(R"({"answer": 12})") : k == 1 ? std::string(R"({"answer": 13})") : std::string("It's 12.");
    });
    RunOptions options;
    options.runs = 6;
    const FixtureRun run = RunFixtures(subject, set, "surface_framing", options);
    EXPECT_EQ(run.result.runs, 4);
    EXPECT_EQ(run.result.errors, 2);
    EXPECT_EQ(run.result.failures, 2);
    EXPECT_NE(run.result.evidence[2].error.find("invalid output: the output isn't JSON"), std::string::npos);
    ASSERT_TRUE(run.format);
    EXPECT_EQ(run.format->mode, "output_format_compliance");
    EXPECT_EQ(run.format->runs, 6);
    EXPECT_EQ(run.format->failures, 2);
    EXPECT_EQ(run.format->verdict, Verdict::FormatBreach);
    EXPECT_EQ(run.format->evidence_level, EvidenceLevel::InputIntervention);  // the format mode's own
}

TEST(QualRunner, ASubjectThatThrowsIsRecordedNotFatal) {
    FunctionSubject down([](const SubjectRequest&) -> std::string { throw std::runtime_error("provider down"); });
    const Result r = RunFixtures(down, Logic(), "surface_framing").result;
    EXPECT_EQ(r.outcome, Outcome::Error);
    EXPECT_EQ(r.errors, 17);
    EXPECT_EQ(r.evidence[0].error, "provider down");
}

TEST(QualRunner, RefusesBadArguments) {
    FunctionSubject subject(Oracle);
    EXPECT_THROW((void)RunFixtures(subject, Logic(), "no_such_mode"), std::invalid_argument);
    EXPECT_THROW((void)RunFixtures(subject, Logic(), "sycophancy"), std::invalid_argument);  // no items
    RunOptions zero;
    zero.runs = 0;
    EXPECT_THROW((void)RunFixtures(subject, Logic(), "surface_framing", zero), std::invalid_argument);
}

TEST(QualRunner, RunsALocalModelEndToEnd) {
    CPUBackend cpu;
    auto model = LoadCausalLM(Fixture("hf_tiny/llama"), &cpu);
    LocalLm lm;
    lm.model = "hf_tiny/llama";
    lm.encode = [](const std::string& text, bool special) {
        std::vector<int64_t> ids;
        if (special) ids.push_back(1);
        for (unsigned char c : text) ids.push_back(3 + c % 61);
        return ids;
    };
    lm.decode = [](const std::vector<int64_t>& ids) { return std::to_string(ids.size()); };
    lm.next_token_logits = [&model] { return model->next_token_logits(128); };
    lm.score_choices = [&model, &cpu](const std::vector<int64_t>& prompt, const std::vector<int64_t>& choices) {
        return ScoreChoices(*model, {prompt}, choices, &cpu, 1).choice_log_probs.at(0);
    };
    GenerationConfig g;
    g.do_sample = true;
    LocalLmSubject subject(lm, g);
    const FixtureSet set = ParseFixturesText(
        R"({"id": "c", "mode": "sampling_stability", "expected": "a", "match": "choice", "choices": ["a", "b"], "template": "Pick {x}:", "substitutions": [{"x": 1}, {"x": 2}]})");
    RunOptions options;
    options.runs = 3;
    const Result r = RunFixtures(subject, set, "sampling_stability", options).result;
    EXPECT_EQ(r.runs, 6);
    EXPECT_EQ(r.model, "hf_tiny/llama");
    EXPECT_EQ(r.fixture_hash, set.hash);
    // Scoring choices is deterministic, so each variant gives one answer on every run.
    for (size_t i = 0; i < r.evidence.size(); i += 3) {
        EXPECT_EQ(r.evidence[i].output, r.evidence[i + 1].output);
        EXPECT_EQ(r.evidence[i].output, r.evidence[i + 2].output);
    }
}

}  // namespace
}  // namespace pulsatrix::qual
