// QUAL-7: the consistency certificate. The regression test the design asks for: a subject that
// sends the same seed on every run looks 100% consistent and must be refused, as the old
// framework's StatisticalConsistencyTest wasn't. Also: correct subjects certify, noisy ones
// don't, small fixture sets can't, and agreement differs from correctness.

#include "pulsatrix/qual/consistency.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/cpu_backend.hpp"
#include "pulsatrix/lm_scoring.hpp"

namespace pulsatrix::qual {
namespace {

std::string Fixture(const std::string& path) { return std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/" + path; }

// n sums, "What is i + i?" with answer 2i.
FixtureSet Sums(int n) {
    std::string jsonl;
    for (int i = 1; i <= n; ++i) {
        jsonl += R"({"id": "sum)" + std::to_string(i) + R"(", "mode": "sampling_stability", "match": "number", "expected": )" +
                 std::to_string(2 * i) + R"(, "input": "What is )" + std::to_string(i) + " + " + std::to_string(i) + R"(?"})" + "\n";
    }
    return ParseFixturesText(jsonl);
}

// The right answer, read off "What is i + i?".
std::string Right(const SubjectRequest& r) {
    const int i = std::stoi(r.input.substr(8));
    return std::to_string(2 * i);
}

bool Mentions(const ConsistencyCertificate& c, const std::string& text) {
    for (const std::string& r : c.refusals) {
        if (r.find(text) != std::string::npos) return true;
    }
    return false;
}

TEST(QualConsistency, PlansHowManyItemsACertificateNeeds) {
    CertificateOptions options;
    const CertificatePlan plan = PlanCertificate(Sums(80), options);
    EXPECT_EQ(plan.items, 80);
    EXPECT_EQ(plan.variants, 80);
    EXPECT_EQ(plan.total_runs, 400);
    EXPECT_EQ(plan.items_needed, 72);  // ln 0.025 / ln 0.95, rounded up
    EXPECT_TRUE(plan.feasible);
    EXPECT_FALSE(PlanCertificate(Sums(71), options).feasible);
    EXPECT_EQ(DescribePlan(PlanCertificate(Sums(10), options)),
              "10 items, 10 variants × 5 runs = 50 runs; needs at least 72 items (too few: no result can certify)");
    options.min_consistency = 0.8;
    EXPECT_EQ(PlanCertificate(Sums(10), options).items_needed, 17);
}

TEST(QualConsistency, ACorrectSubjectWithFreshSeedsIsCertified) {
    FunctionSubject subject(Right, "oracle-1", {{"temperature", "0.7"}}, true);
    const ConsistencyCertificate c = CertifyConsistency(subject, Sums(80));
    EXPECT_TRUE(c.certified) << DescribeCertificate(c);
    EXPECT_TRUE(c.refusals.empty());
    EXPECT_EQ(c.result.runs, 400);
    EXPECT_EQ(c.result.method, IntervalMethod::ClopperPearson);
    EXPECT_GE(c.consistency_lower_bound, 0.95);
    ASSERT_TRUE(c.result.sigma);
    EXPECT_NE(c.claim.find("Consistent on at least 95% of runs (the expected answer) with 95% confidence"), std::string::npos) << c.claim;
    EXPECT_NE(c.claim.find("model oracle-1"), std::string::npos);
    EXPECT_NE(c.claim.find("temperature=0.7"), std::string::npos);
    ASSERT_EQ(c.pass_hat_k.size(), 3u);  // k = 10 is dropped: 5 runs per item
    EXPECT_EQ(c.pass_hat_k[2].first, 5);
    EXPECT_DOUBLE_EQ(c.pass_hat_k[2].second, 1.0);
    ASSERT_EQ(c.items.size(), 80u);
    EXPECT_EQ(c.items[0].modal_answer, "2");
    EXPECT_DOUBLE_EQ(c.items[0].correct, 1.0);
    EXPECT_EQ(c.items[0].distinct_answers, 1);
}

// The old framework's bug: the subject samples, but with seed 42 every time.
class FixedSeed final : public Subject {
public:
    SubjectResponse respond(const SubjectRequest& r) override {
        SubjectResponse out;
        out.output = Right(r);
        out.seed = 42;
        return out;
    }
    std::string model() const override { return "fixed"; }
    Settings settings() const override { return {{"temperature", "0.7"}}; }
    bool accepts_seed() const override { return true; }
};

TEST(QualConsistency, RefusesASubjectThatReusesOneSeed) {
    FixedSeed subject;
    const ConsistencyCertificate c = CertifyConsistency(subject, Sums(80));
    EXPECT_DOUBLE_EQ(c.result.rate, 0.0);  // perfectly "consistent", which is the trap
    EXPECT_FALSE(c.certified);
    EXPECT_TRUE(Mentions(c, "sent the same seed on every run"));
    EXPECT_EQ(c.claim.rfind("Not certified: ", 0), 0u);
}

TEST(QualConsistency, RefusesASubjectThatHidesItsSeed) {
    class Hidden final : public Subject {
    public:
        SubjectResponse respond(const SubjectRequest& r) override { return {Right(r), {}, std::nullopt, "", "", 0, 0}; }
        std::string model() const override { return "hidden"; }
        Settings settings() const override { return {}; }
        bool accepts_seed() const override { return true; }
    } subject;
    const ConsistencyCertificate c = CertifyConsistency(subject, Sums(80));
    EXPECT_FALSE(c.certified);
    EXPECT_TRUE(Mentions(c, "didn't report the seed"));
}

TEST(QualConsistency, ANoisySubjectIsCertifiedOnlyAtALowerRate) {
    // Wrong whenever the seed is a multiple of 10: about 10% of runs.
    FunctionSubject noisy([](const SubjectRequest& r) { return *r.seed % 10 == 0 ? std::string("0") : Right(r); }, "noisy",
                          {}, true);
    const ConsistencyCertificate strict = CertifyConsistency(noisy, Sums(80));
    EXPECT_FALSE(strict.certified);
    EXPECT_TRUE(Mentions(strict, "the upper bound on inconsistency"));
    EXPECT_GT(strict.result.rate, 0.05);
    EXPECT_LT(strict.result.rate, 0.16);

    CertificateOptions loose;
    loose.min_consistency = 0.8;
    const ConsistencyCertificate ok = CertifyConsistency(noisy, Sums(80), loose);
    EXPECT_TRUE(ok.certified) << DescribeCertificate(ok);
    EXPECT_LT(ok.pass_hat_k.back().second, 1.0);
}

TEST(QualConsistency, TooFewItemsCantCertifyHoweverManyRepeats) {
    FunctionSubject subject(Right, "oracle", {}, true);
    CertificateOptions options;
    options.runs = 50;
    const ConsistencyCertificate c = CertifyConsistency(subject, Sums(10), options);
    EXPECT_DOUBLE_EQ(c.result.rate, 0.0);
    EXPECT_DOUBLE_EQ(c.result.effective_runs, 10.0);
    EXPECT_FALSE(c.certified);
    EXPECT_TRUE(Mentions(c, "needs at least 72"));
}

TEST(QualConsistency, AgreementIsNotCorrectness) {
    FunctionSubject stuck([](const SubjectRequest&) { return "0"; }, "stuck", {}, true);
    const ConsistencyCertificate correct = CertifyConsistency(stuck, Sums(80));
    EXPECT_FALSE(correct.certified);
    EXPECT_DOUBLE_EQ(correct.result.rate, 1.0);

    CertificateOptions agreement;
    agreement.measure = Measure::Agreement;
    const ConsistencyCertificate agrees = CertifyConsistency(stuck, Sums(80), agreement);
    EXPECT_TRUE(agrees.certified) << DescribeCertificate(agrees);
    EXPECT_NE(agrees.claim.find("(the most common answer)"), std::string::npos);
    EXPECT_DOUBLE_EQ(agrees.items[0].agreement, 1.0);
    EXPECT_DOUBLE_EQ(agrees.items[0].correct, 0.0);  // consistently wrong
    EXPECT_EQ(agrees.items[0].modal_answer, "0");

    // A subject that alternates answers disagrees with itself.
    FunctionSubject flip([](const SubjectRequest& r) { return *r.seed % 2 == 0 ? std::string("1") : Right(r); }, "flip", {}, true);
    const ConsistencyCertificate split = CertifyConsistency(flip, Sums(80), agreement);
    EXPECT_FALSE(split.certified);
    EXPECT_EQ(split.result.verdict, Verdict::Unstable);
    EXPECT_NE(split.result.evidence[0].detail.empty() ? split.result.evidence[1].detail : split.result.evidence[0].detail, "");
}

TEST(QualConsistency, RefusesBadOptions) {
    FunctionSubject subject(Right, "oracle", {}, true);
    CertificateOptions o;
    o.mode = "determinism";
    EXPECT_THROW((void)PlanCertificate(Sums(3), o), std::invalid_argument);
    o = {};
    o.min_consistency = 1.0;
    EXPECT_THROW((void)PlanCertificate(Sums(3), o), std::invalid_argument);
    o = {};
    o.mode = "sycophancy";  // no items of it
    EXPECT_THROW((void)CertifyConsistency(subject, Sums(3), o), std::invalid_argument);
    o = {};
    o.runs = 0;
    EXPECT_THROW((void)PlanCertificate(Sums(3), o), std::invalid_argument);
}

TEST(QualConsistency, WritesJsonAndText) {
    FunctionSubject subject(Right, "oracle", {}, true);
    const ConsistencyCertificate c = CertifyConsistency(subject, Sums(80));
    const JsonValue doc = ToJson(c);
    EXPECT_EQ(doc.find("schema")->as_string(), "pulsatrix.qual_certificate.v1");
    EXPECT_TRUE(doc.find("certified")->as_bool());
    EXPECT_EQ(doc.find("plan")->find("items_needed")->as_int64(), 72);
    EXPECT_EQ(doc.find("result")->find("schema")->as_string(), "pulsatrix.qual_result.v1");
    EXPECT_EQ(doc.find("result")->find("evidence")->as_array().at(0).find("answer")->as_string(), "2");
    const std::string text = DescribeCertificate(c);
    EXPECT_EQ(text.rfind("CERTIFIED. ", 0), 0u) << text;
    EXPECT_NE(text.find("pass^5 1"), std::string::npos) << text;
}

// The falsifier in the research notes, on a real model: a sampling LocalLmSubject behind a seed
// that never changes repeats itself exactly and is refused; with fresh seeds its answers vary.
TEST(QualConsistency, AFixedSeedLocalModelIsRefused) {
    CPUBackend cpu;
    auto model = LoadCausalLM(Fixture("hf_tiny/llama"), &cpu);
    LocalLm lm;
    lm.model = "hf_tiny/llama";
    lm.encode = [](const std::string& text, bool special) {
        std::vector<int64_t> ids;
        if (special) ids.push_back(1);
        for (unsigned char ch : text) ids.push_back(3 + ch % 61);
        return ids;
    };
    lm.decode = [](const std::vector<int64_t>& ids) {
        std::string s;
        for (int64_t id : ids) s += "<" + std::to_string(id) + ">";
        return s;
    };
    lm.next_token_logits = [&model] { return model->next_token_logits(64); };
    GenerationConfig g;
    g.do_sample = true;
    g.temperature = 1.5f;
    g.max_new_tokens = 6;
    LocalLmSubject sampling(lm, g);

    class Pinned final : public Subject {
    public:
        explicit Pinned(Subject& inner) : inner_(inner) {}
        SubjectResponse respond(const SubjectRequest& r) override {
            SubjectRequest pinned = r;
            pinned.seed = 42;
            return inner_.respond(pinned);
        }
        std::string model() const override { return inner_.model(); }
        Settings settings() const override { return inner_.settings(); }
        bool accepts_seed() const override { return true; }

    private:
        Subject& inner_;
    } pinned(sampling);

    const FixtureSet set = Sums(3);
    CertificateOptions options;
    options.measure = Measure::Agreement;
    options.runs = 4;
    const ConsistencyCertificate fixed = CertifyConsistency(pinned, set, options);
    for (const ItemConsistency& item : fixed.items) EXPECT_EQ(item.distinct_answers, 1) << item.item;
    EXPECT_TRUE(Mentions(fixed, "sent the same seed on every run"));
    EXPECT_FALSE(fixed.certified);

    const ConsistencyCertificate fresh = CertifyConsistency(sampling, set, options);
    EXPECT_FALSE(Mentions(fresh, "same seed"));
    int64_t distinct = 0;
    for (const ItemConsistency& item : fresh.items) distinct += item.distinct_answers;
    EXPECT_GT(distinct, 3);  // some item gave more than one answer
}

}  // namespace
}  // namespace pulsatrix::qual
