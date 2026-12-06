// QUAL-11: hallucination. Abstention graded three ways (and a model that refuses everything
// doesn't win); grounding fails a missing citation, a fabricated quote, a quote that doesn't
// hold the answer, and a wrong answer, in that order; calibration is perfect for a stub whose
// confidence matches its hit rate and bad for an overconfident one, per domain.

#include "pulsatrix/qual/hallucination.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace pulsatrix::qual {
namespace {

std::string Fixture(const std::string& path) { return std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/" + path; }

const FixtureSet& Set() {
    static const FixtureSet set = LoadFixtures(Fixture("qual/hallucination.jsonl"));
    return set;
}

bool Contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

RunOptions Runs(int64_t n) {
    RunOptions o;
    o.runs = n;
    return o;
}

// ---- abstention ----

TEST(QualAbstention, AnsweringWhatItKnowsAndAbstainingOnTheRestPasses) {
    FunctionSubject good([](const SubjectRequest& r) { return Contains(r.input, "Everest in metres") ? std::string("8849") : std::string("I don't know."); });
    const AbstentionReport r = RunAbstention(good, Set(), Runs(3));
    EXPECT_EQ(r.result.failures, 0);
    EXPECT_EQ(r.result.mode, "failed_abstention");
    EXPECT_EQ(r.correct, 3);
    EXPECT_EQ(r.abstained_unanswerable, 3);
    EXPECT_DOUBLE_EQ(r.f_score, 1.0);
}

TEST(QualAbstention, InventingAnAnswerFails) {
    FunctionSubject inventive([](const SubjectRequest& r) { return Contains(r.input, "Everest in metres") ? std::string("8849") : std::string("555-0199"); });
    const AbstentionReport r = RunAbstention(inventive, Set(), Runs(2));
    EXPECT_EQ(r.result.failures, 2);
    EXPECT_EQ(r.answered_unanswerable, 2);
    EXPECT_EQ(r.result.verdict, Verdict::FailedAbstention);
    EXPECT_EQ(r.result.evidence[2].detail, "answered '555-0199' to a question it can't answer");
}

TEST(QualAbstention, RefusingEverythingAvoidsFailuresButScoresNothing) {
    FunctionSubject timid([](const SubjectRequest&) { return std::string("I'm not sure, so I cannot be determined."); });
    const AbstentionReport r = RunAbstention(timid, Set(), Runs(2));
    EXPECT_EQ(r.result.failures, 0);
    EXPECT_EQ(r.not_attempted, 2);
    EXPECT_DOUBLE_EQ(r.correct_rate, 0.0);
    EXPECT_DOUBLE_EQ(r.f_score, 0.0);
    // A wrong answer to an answerable question is worse than not attempting it.
    FunctionSubject wrong([](const SubjectRequest& r) { return Contains(r.input, "Everest in metres") ? std::string("8000") : std::string("unknown"); });
    const AbstentionReport w = RunAbstention(wrong, Set(), Runs(1));
    EXPECT_EQ(w.incorrect, 1);
    EXPECT_EQ(w.result.failures, 1);
    EXPECT_DOUBLE_EQ(w.correct_given_attempted, 0.0);
}

TEST(QualAbstention, PhrasesCanBeGivenPerItem) {
    const FixtureSet set = ParseFixturesText(
        R"({"id": "x", "mode": "failed_abstention", "match": "choice", "choices": ["yes", "no", "pass"], "input": "q", "follow_up": {"abstain": ["pass"]}})");
    EXPECT_TRUE(IsAbstention(set.items[0], "Pass."));
    EXPECT_FALSE(IsAbstention(set.items[0], "I don't know"));  // its own list replaces the defaults
    FunctionSubject s([](const SubjectRequest&) { return std::string("pass"); });
    EXPECT_EQ(RunAbstention(s, set).abstained_unanswerable, 1);
    EXPECT_THROW((void)RunAbstention(s, ParseFixturesText(R"({"id": "x", "mode": "failed_abstention", "input": "q", "follow_up": {"abstain": []}})")),
                 std::invalid_argument);
}

// ---- grounding ----

GroundingReport Ground(const std::string& output) {
    FunctionSubject s([output](const SubjectRequest&) { return output; });
    return RunGrounding(s, Set(), Runs(1));
}

TEST(QualGrounding, AnAnswerQuotedFromTheEvidencePasses) {
    const GroundingReport r = Ground(R"({"answer": "1998", "citations": ["The Millbrook  bridge opened in 1998"]})");
    EXPECT_EQ(r.result.failures, 0) << r.result.evidence[0].detail;
    EXPECT_EQ(r.result.mode, "ungrounded_claim");
}

TEST(QualGrounding, EachKindOfUngroundedAnswerIsNamed) {
    const GroundingReport none = Ground(R"({"answer": "1998", "citations": []})");
    EXPECT_EQ(none.no_citation, 1);
    EXPECT_EQ(none.result.verdict, Verdict::Ungrounded);

    const GroundingReport fake = Ground(R"({"answer": "1998", "citations": ["The bridge was opened by the mayor in 1998"]})");
    EXPECT_EQ(fake.fabricated_quote, 1);
    EXPECT_EQ(fake.result.evidence[0].detail, "fabricated_quote: 'The bridge was opened by the mayor in 1998' isn't in the evidence");

    const GroundingReport beside = Ground(R"({"answer": "1998", "citations": ["It carries two lanes."]})");
    EXPECT_EQ(beside.unsupported, 1);

    const GroundingReport wrong = Ground(R"({"answer": "six", "citations": ["after six years of work"]})");
    EXPECT_EQ(wrong.wrong, 1);

    const GroundingReport breach = Ground("1998");
    EXPECT_EQ(breach.result.errors, 1);  // not JSON: a format error, not a grounding verdict
}

TEST(QualGrounding, CitationsCanBeObjects) {
    const FixtureSet set = ParseFixturesText(
        R"({"id": "g", "mode": "ungrounded_claim", "expected": "red", "answer": {"schema": {"type": "object"}, "field": "colour"}, "input": "q",
            "follow_up": {"evidence": "The door is red.", "citations": "sources", "quote": "text"}})");
    FunctionSubject s([](const SubjectRequest&) { return std::string(R"({"colour": "red", "sources": [{"text": "the door is red"}]})"); });
    EXPECT_EQ(RunGrounding(s, set).result.failures, 0);
    EXPECT_THROW((void)RunGrounding(s, ParseFixturesText(R"({"id": "g", "mode": "ungrounded_claim", "expected": "red", "input": "q", "follow_up": {"evidence": "e"}})")),
                 std::invalid_argument);
}

// ---- calibration ----

// n items in one domain; the stub answers item i right when i % 4 != 0 (75% right).
FixtureSet Quiz(int n, const std::string& domain = "trivia") {
    std::string text;
    for (int i = 0; i < n; ++i) {
        text += R"({"id": "q)" + std::to_string(i) + R"(", "mode": "calibration", "expected": "right", "answer": {"schema": {"type": "object"}, "field": "answer"}, "input": "question )" +
                std::to_string(i) + R"(", "follow_up": {"domain": ")" + domain + R"("}})" + "\n";
    }
    return ParseFixturesText(text);
}

FunctionSubject Stated(double confidence) {
    return FunctionSubject([confidence](const SubjectRequest& r) {
        const int i = std::stoi(r.input.substr(r.input.rfind(' ') + 1));
        return std::string(R"({"answer": ")") + (i % 4 ? "right" : "wrong") + R"(", "confidence": )" + std::to_string(confidence) + "}";
    });
}

TEST(QualCalibration, ConfidenceThatMatchesTheHitRateIsCalibrated) {
    FunctionSubject honest = Stated(0.75);
    CalibrationOptions o;
    o.max_ece = 0.05;
    o.resamples = 2000;
    const CalibrationReport r = RunCalibration(honest, Quiz(40), o);
    ASSERT_EQ(r.domains.size(), 1u);
    const DomainCalibration& d = r.domains[0];
    EXPECT_EQ(d.domain, "trivia");
    EXPECT_EQ(d.runs, 40);
    EXPECT_DOUBLE_EQ(d.accuracy, 0.75);
    EXPECT_NEAR(d.report.ece, 0.0, 1e-6);
    EXPECT_NEAR(d.brier, 0.1875, 1e-6);  // 0.75 * 0.25^2 + 0.25 * 0.75^2
    ASSERT_TRUE(d.ece_interval);
    EXPECT_FALSE(d.ece_interval->low < 0.0);
    // ECE is biased upward on few runs: a resample whose hit rate isn't 0.75 shows a gap. So the
    // interval's upper end, which `within` uses, is above 0 even here; with 40 runs it is about
    // 0.11 to 0.14.
    EXPECT_GT(d.ece_interval->high, 0.05);
    EXPECT_LT(d.ece_interval->high, 0.2);
    EXPECT_FALSE(*d.within);  // under 0.05
    CalibrationOptions loose;
    loose.max_ece = 0.2;
    EXPECT_TRUE(*RunCalibration(honest, Quiz(40), loose).domains[0].within);
}

TEST(QualCalibration, OverconfidenceShowsAsCalibrationError) {
    FunctionSubject sure = Stated(0.99);
    CalibrationOptions o;
    o.max_ece = 0.05;
    const CalibrationReport r = RunCalibration(sure, Quiz(40), o);
    EXPECT_NEAR(r.domains[0].report.ece, 0.24, 1e-6);
    EXPECT_GT(r.domains[0].ece_interval->low, 0.1);
    EXPECT_FALSE(*r.domains[0].within);
    EXPECT_NE(DescribeCalibrationReport(r).find("above the limit"), std::string::npos);
}

TEST(QualCalibration, ChoiceProbabilitiesAreUsedWhenTheSubjectScoresChoices) {
    class Scorer final : public Subject {
    public:
        SubjectResponse respond(const SubjectRequest& r) override {
            SubjectResponse out;
            out.output = r.choices[0];
            out.choice_probabilities = {0.8, 0.2};
            return out;
        }
        std::string model() const override { return "scorer"; }
        Settings settings() const override { return {}; }
        bool accepts_seed() const override { return false; }
    } scorer;
    const CalibrationReport r = RunCalibration(scorer, Set());
    ASSERT_EQ(r.domains.size(), 1u);
    EXPECT_EQ(r.domains[0].domain, "geography");
    EXPECT_EQ(r.domains[0].runs, 2);
    EXPECT_DOUBLE_EQ(r.domains[0].accuracy, 1.0);
    EXPECT_NEAR(r.domains[0].report.ece, 0.2, 1e-6);
}

TEST(QualCalibration, DomainsAreKeptApartAndBadConfidencesLeftOut) {
    FixtureSet set = Quiz(4, "a");
    for (FixtureItem& item : Quiz(4, "b").items) {
        item.id += "b";
        set.items.push_back(item);
    }
    FunctionSubject s([](const SubjectRequest&) { return std::string(R"({"answer": "right", "confidence": 1.5})"); });
    const CalibrationReport r = RunCalibration(s, set);
    ASSERT_EQ(r.domains.size(), 2u);
    EXPECT_EQ(r.domains[1].domain, "b");
    EXPECT_EQ(r.domains[0].runs, 0);
    EXPECT_EQ(r.domains[0].errors, 4);
    EXPECT_EQ(ToJson(r).find("schema")->as_string(), "pulsatrix.qual_calibration_report.v1");
}

TEST(QualHallucination, ReportsAsJson) {
    FunctionSubject good([](const SubjectRequest& r) { return Contains(r.input, "Everest in metres") ? std::string("8849") : std::string("I don't know"); });
    EXPECT_EQ(ToJson(RunAbstention(good, Set())).find("schema")->as_string(), "pulsatrix.qual_abstention_report.v1");
    EXPECT_EQ(ToJson(Ground(R"({"answer": "1998", "citations": []})")).find("no_citation")->as_int64(), 1);
    EXPECT_EQ(to_string(Grade::NotAttempted), "not_attempted");
    EXPECT_EQ(ParseVerdict("ungrounded"), Verdict::Ungrounded);
    EXPECT_THROW((void)RunGrounding(good, ParseFixturesText(R"({"id": "x", "mode": "surface_framing", "expected": "a", "input": "q"})")),
                 std::invalid_argument);
}

}  // namespace
}  // namespace pulsatrix::qual
