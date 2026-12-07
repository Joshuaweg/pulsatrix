// QUAL-15: report writers. The canonical document reads back to the same bytes; JSONL has one
// line per run; the Inspect log has the fields Inspect's EvalLog requires, its runs as scored
// samples; JUnit fails the claim, not single failed runs; WriteReports() writes every form.

#include "pulsatrix/qual/report.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pulsatrix::qual {
namespace {

bool Contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

int64_t Count(const std::string& s, const std::string& part) {
    int64_t n = 0;
    for (size_t at = s.find(part); at != std::string::npos; at = s.find(part, at + part.size())) ++n;
    return n;
}

ReportOptions Stamped() {
    ReportOptions o;
    o.created = "2026-12-06T07:00:00+00:00";
    return o;
}

// @p items items run @p repeats times each; the first @p failing runs fail; @p errored runs at
// the end error.
Result Make(int64_t items, int64_t repeats, int64_t failing, double max_rate, int64_t errored = 0) {
    std::vector<RunRecord> runs;
    int64_t index = 0;
    for (int64_t i = 0; i < items; ++i) {
        for (int64_t k = 0; k < repeats; ++k, ++index) {
            RunRecord r;
            r.item = "item_" + std::to_string(i);
            r.run = k;
            r.input = "Is 7 prime? <answer> & \"quote\"";
            r.output = "yes";
            r.answer = "yes";
            r.seed = 1000 + static_cast<uint64_t>(index);
            r.request_id = "req_" + std::to_string(index);
            r.latency_ms = 12.5;
            if (index < failing) {
                r.failed = true;
                r.verdict = Verdict::Inconsistent;
                r.output = "no";
                r.answer = "no";
                r.detail = "expected yes, got no";
            }
            runs.push_back(r);
        }
    }
    for (int64_t e = 0; e < errored; ++e) {
        RunRecord r;
        r.item = "item_err_" + std::to_string(e);
        r.input = "x";
        r.error = "timeout after 30 s";
        runs.push_back(r);
    }
    ResultOptions o;
    o.max_failure_rate = max_rate;
    o.model = "qwen2.5-0.5b";
    o.fixture_hash = "sha256:abc";
    o.settings = {{"temperature", "0.7"}, {"top_p", "provider default"}};
    return SummarizeRuns("surface_framing", runs, o);
}

const JsonValue& At(const JsonValue& v, const char* key) {
    const JsonValue* found = v.find(key);
    if (found == nullptr) throw std::logic_error(std::string("no key ") + key);
    return *found;
}

TEST(QualReport, CanonicalDocumentReadsBackToTheSameBytes) {
    const Result r = Make(20, 3, 4, 0.2, 2);
    ASSERT_TRUE(r.clustered);
    ASSERT_EQ(r.errors, 2);
    const std::string text = WriteJson(ToJson(r));
    const Result back = ParseResultText(text);
    EXPECT_EQ(WriteJson(ToJson(back)), text);
    EXPECT_EQ(back.outcome, r.outcome);
    EXPECT_EQ(back.conclusive(), r.conclusive());
    ASSERT_EQ(back.evidence.size(), r.evidence.size());
    EXPECT_EQ(back.evidence[0].seed, r.evidence[0].seed);
    EXPECT_FALSE(back.evidence.back().seed.has_value());
    EXPECT_EQ(back.evidence.back().error, "timeout after 30 s");
    EXPECT_EQ(back.caveats.size(), r.caveats.size());
    EXPECT_EQ(back.verdict_counts, r.verdict_counts);
}

TEST(QualReport, ParseResultNamesWhatIsWrong) {
    const std::string good = WriteJson(ToJson(Make(5, 1, 0, 0.5)));
    auto broken = [&](const std::string& from, const std::string& to) {
        std::string s = good;
        const size_t at = s.find(from);
        if (at == std::string::npos) throw std::logic_error("no " + from);
        s.replace(at, from.size(), to);
        return s;
    };
    auto message = [](const std::string& text) -> std::string {
        try {
            (void)ParseResultText(text);
        } catch (const std::invalid_argument& e) {
            return e.what();
        }
        return "";
    };
    EXPECT_TRUE(Contains(message(broken("qual_result.v1", "qual_result.v9")), "schema"));
    EXPECT_TRUE(Contains(message(broken("\"verdict\": \"none\"", "\"verdict\": \"grumpy\"")), "grumpy"));
    EXPECT_TRUE(Contains(message(broken("\"outcome\": \"passed\"", "\"outcome\": \"maybe\"")), "maybe"));
    EXPECT_TRUE(Contains(message(broken("\"failures\": 0", "\"failures\": 9")), "failures"));
    EXPECT_TRUE(Contains(message(broken("\"seed\": \"1000\"", "\"seed\": \"-1\"")), "seed"));
    EXPECT_TRUE(Contains(message(broken("\"runs\": 5", "\"runs\": 5.5")), "runs"));
    EXPECT_TRUE(Contains(message(broken("\"model\":", "\"modell\":")), "model"));
    EXPECT_THROW((void)LoadResult("/nonexistent/qual.json"), std::runtime_error);
}

TEST(QualReport, JsonlHasOneLinePerRunWithTheResultsContext) {
    const Result a = Make(4, 2, 1, 0.5);
    const Result b = Make(3, 1, 0, 0.5, 1);
    const std::string jsonl = ToJsonl(std::vector<Result>{a, b});
    std::istringstream in(jsonl);
    std::string line;
    int64_t lines = 0;
    while (std::getline(in, line)) {
        const JsonValue v = ParseJson(line);
        EXPECT_EQ(At(v, "mode").as_string(), "surface_framing");
        EXPECT_EQ(At(v, "model").as_string(), "qwen2.5-0.5b");
        EXPECT_EQ(At(v, "fixture_hash").as_string(), "sha256:abc");
        EXPECT_NE(v.find("item"), nullptr);
        EXPECT_NE(v.find("failed"), nullptr);
        ++lines;
    }
    EXPECT_EQ(lines, 8 + 4);
    EXPECT_EQ(jsonl.back(), '\n');
    EXPECT_EQ(Count(jsonl, "\n"), 12);
}

TEST(QualReport, InspectLogHasTheFieldsEvalLogRequires) {
    const Result r = Make(10, 2, 3, 0.5, 1);
    const JsonValue log = ToInspectLog(r, Stamped());
    EXPECT_EQ(At(log, "version").as_int64(), 2);
    EXPECT_EQ(At(log, "status").as_string(), "success");
    const JsonValue& eval = At(log, "eval");
    // EvalSpec's required fields: created, task, dataset, model, config.
    EXPECT_EQ(At(eval, "created").as_string(), "2026-12-06T07:00:00+00:00");
    EXPECT_EQ(At(eval, "task").as_string(), "surface_framing");
    EXPECT_EQ(At(eval, "model").as_string(), "qwen2.5-0.5b");
    EXPECT_EQ(At(At(eval, "config"), "epochs").as_int64(), 2);
    EXPECT_EQ(At(At(eval, "dataset"), "samples").as_int64(), 11);
    EXPECT_FALSE(At(eval, "task_description").as_string().empty());

    const JsonValue& score = At(At(log, "results"), "scores").as_array().at(0);
    EXPECT_EQ(At(score, "scorer").as_string(), "surface_framing");
    const JsonValue& metrics = At(score, "metrics");
    EXPECT_DOUBLE_EQ(At(At(metrics, "failure_rate"), "value").as_double(), r.rate);
    EXPECT_DOUBLE_EQ(At(At(metrics, "ci_high"), "value").as_double(), r.interval.high);
    EXPECT_NE(metrics.find("sigma"), nullptr);
    EXPECT_EQ(At(At(score, "metadata"), "outcome").as_string(), std::string(to_string(r.outcome)));
    EXPECT_EQ(At(At(log, "results"), "total_samples").as_int64(), 21);
    EXPECT_EQ(At(At(log, "results"), "completed_samples").as_int64(), 20);

    const auto& samples = At(log, "samples").as_array();
    ASSERT_EQ(samples.size(), 21u);
    // EvalSample's required fields: id, epoch, input, target. Epochs count from 1.
    EXPECT_EQ(At(samples[0], "id").as_string(), "item_0");
    EXPECT_EQ(At(samples[0], "epoch").as_int64(), 1);
    EXPECT_EQ(At(samples[1], "epoch").as_int64(), 2);
    EXPECT_EQ(At(samples[0], "target").as_string(), "");
    EXPECT_EQ(At(At(At(samples[0], "scores"), "surface_framing"), "value").as_string(), "I");
    EXPECT_EQ(At(At(At(samples[5], "scores"), "surface_framing"), "value").as_string(), "C");
    const auto& choices = At(At(samples[5], "output"), "choices").as_array();
    ASSERT_EQ(choices.size(), 1u);
    EXPECT_EQ(At(At(choices[0], "message"), "role").as_string(), "assistant");
    // The errored run: an EvalError, no score.
    const JsonValue& errored = samples.back();
    EXPECT_EQ(errored.find("scores"), nullptr);
    EXPECT_EQ(At(At(errored, "error"), "message").as_string(), "timeout after 30 s");
    EXPECT_NE(At(errored, "error").find("traceback"), nullptr);

    // The same result and time give the same bytes, and the file name Inspect would use.
    EXPECT_EQ(WriteJson(ToInspectLog(r, Stamped())), WriteJson(log));
    const std::string name = InspectLogFileName(r, Stamped());
    EXPECT_EQ(name.rfind("2026-12-06T07-00-00_surface-framing_", 0), 0u) << name;
    EXPECT_EQ(name.size(), std::string("2026-12-06T07-00-00_surface-framing_").size() + 22 + 5);
    EXPECT_EQ(At(eval, "eval_id").as_string(), name.substr(name.size() - 27, 22));
}

TEST(QualReport, AllErroredResultIsAnInspectErrorLog) {
    std::vector<RunRecord> runs(3);
    for (size_t i = 0; i < runs.size(); ++i) {
        runs[i].item = "i" + std::to_string(i);
        runs[i].error = "provider down";
    }
    const Result r = SummarizeRuns("surface_framing", runs, {});
    ASSERT_EQ(r.outcome, Outcome::Error);
    const JsonValue log = ToInspectLog(r, Stamped());
    EXPECT_EQ(At(log, "status").as_string(), "error");
    EXPECT_TRUE(Contains(At(At(log, "error"), "message").as_string(), "every run errored"));
    EXPECT_EQ(At(At(log, "eval"), "model").as_string(), "none");
}

TEST(QualReport, JUnitFailsTheClaimNotSingleRuns) {
    const Result passing = Make(400, 1, 4, 0.05);  // 1% observed, upper bound well under 5%
    const Result failing = Make(50, 1, 20, 0.05);
    ASSERT_EQ(passing.outcome, Outcome::Passed);
    ASSERT_EQ(failing.outcome, Outcome::Failed);

    const std::string xml = ToJUnitXml({passing, failing}, Stamped());
    EXPECT_EQ(xml.rfind("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<testsuites", 0), 0u);
    EXPECT_TRUE(Contains(xml, "<testsuites name=\"pulsatrix.qual\" tests=\"2\" failures=\"1\" errors=\"0\""));
    EXPECT_EQ(Count(xml, "<testsuite "), 2);
    EXPECT_EQ(Count(xml, "<testcase "), 2);
    EXPECT_EQ(Count(xml, "<failure "), 1);
    EXPECT_TRUE(Contains(xml, "&gt; required 0.05"));
    EXPECT_TRUE(Contains(xml, "<property name=\"rate\" value=\"0.01\"/>"));
    EXPECT_TRUE(Contains(xml, "<property name=\"model\" value=\"qwen2.5-0.5b\"/>"));

    ReportOptions with_runs = Stamped();
    with_runs.junit_runs = true;
    const std::string all = ToJUnitXml({passing}, with_runs);
    EXPECT_EQ(Count(all, "<testcase "), 401);
    EXPECT_EQ(Count(all, "<failure "), 4);
    EXPECT_TRUE(Contains(all, "tests=\"401\" failures=\"4\""));
    EXPECT_TRUE(Contains(all, "name=\"item_0#0\""));
    EXPECT_TRUE(Contains(all, "type=\"inconsistent\" message=\"expected yes, got no\""));
    // Inputs are escaped; nothing raw from them reaches the markup.
    EXPECT_TRUE(Contains(all, "Is 7 prime? &lt;answer&gt; &amp; &quot;quote&quot;"));
    EXPECT_FALSE(Contains(all, "<answer>"));
}

TEST(QualReport, JUnitErrorsAndControlCharacters) {
    std::vector<RunRecord> runs(2);
    runs[0].item = "a";
    runs[0].error = "bad\x01thing";
    runs[1].item = "b";
    runs[1].error = "bad";
    const Result r = SummarizeRuns("surface_framing", runs, {});
    ReportOptions o = Stamped();
    o.junit_runs = true;
    const std::string xml = ToJUnitXml({r}, o);
    EXPECT_TRUE(Contains(xml, "tests=\"3\" failures=\"0\" errors=\"3\""));
    EXPECT_FALSE(Contains(xml, "\x01"));
    EXPECT_TRUE(Contains(xml, "bad\xEF\xBF\xBDthing"));
}

TEST(QualReport, WriteReportsWritesEveryForm) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("qual_report_test_" + std::to_string(::testing::UnitTest::GetInstance()->random_seed()));
    fs::remove_all(dir);
    const Result a = Make(6, 1, 1, 0.5);
    const Result b = Make(6, 1, 0, 0.5);
    const std::vector<std::string> paths = WriteReports({a, b}, (dir / "nested").string(), Stamped());
    ASSERT_EQ(paths.size(), 6u);
    for (const std::string& p : paths) EXPECT_TRUE(fs::exists(p)) << p;
    EXPECT_EQ(fs::path(paths[0]).filename(), "surface_framing.qual_result.json");
    EXPECT_EQ(fs::path(paths[2]).filename(), "surface_framing-2.qual_result.json");
    EXPECT_TRUE(Contains(fs::path(paths[3]).filename().string(), "-2.json"));
    EXPECT_EQ(fs::path(paths[4]).filename(), "samples.jsonl");
    EXPECT_EQ(fs::path(paths[5]).filename(), "junit.xml");
    EXPECT_EQ(WriteJson(ToJson(LoadResult(paths[0]))), WriteJson(ToJson(a)));
    std::stringstream text;
    {
        std::ifstream inspect(paths[1]);
        text << inspect.rdbuf();
    }  // closed before the directory is removed: Windows can't delete an open file
    EXPECT_EQ(text.str(), WriteJson(ToInspectLog(a, Stamped())));
    fs::remove_all(dir);
}

TEST(QualReport, UtcNowIsIso8601InUtc) {
    const std::string now = UtcNow();
    ASSERT_EQ(now.size(), 25u) << now;
    EXPECT_EQ(now[4], '-');
    EXPECT_EQ(now[10], 'T');
    EXPECT_EQ(now.substr(19), "+00:00");
}

}  // namespace
}  // namespace pulsatrix::qual
