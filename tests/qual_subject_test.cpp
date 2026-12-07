// QUAL-3: subjects. LocalLmSubject runs the tiny Llama fixture, with a byte-level stand-in for a
// tokenizer so its 64-token vocabulary is enough: a fixed seed must repeat a generation exactly,
// fresh seeds must not, greedy decoding must ignore the seed, and scoring choices must agree with
// ScoreChoices().

#include "pulsatrix/qual/subject.hpp"

#include <gtest/gtest.h>

#include <cmath>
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

// Byte-level ids in [3, 64), and text back as "<id>" for each one: enough to drive the model.
LocalLm ByteLm(CausalLM& model, CPUBackend* cpu) {
    LocalLm lm;
    lm.model = "hf_tiny/llama";
    lm.encode = [](const std::string& text, bool special) {
        std::vector<int64_t> ids;
        if (special) ids.push_back(1);  // BOS
        for (unsigned char c : text) ids.push_back(3 + c % 61);
        return ids;
    };
    lm.decode = [](const std::vector<int64_t>& ids) {
        std::string s;
        for (int64_t id : ids) s += "<" + std::to_string(id) + ">";
        return s;
    };
    lm.next_token_logits = [&model] { return model.next_token_logits(128); };
    lm.score_choices = [&model, cpu](const std::vector<int64_t>& prompt, const std::vector<int64_t>& choices) {
        return ScoreChoices(model, {prompt}, choices, cpu, 1).choice_log_probs.at(0);
    };
    return lm;
}

class LocalLmSubjectTest : public ::testing::Test {
protected:
    void SetUp() override { model_ = LoadCausalLM(Fixture("hf_tiny/llama"), &cpu_); }
    GenerationConfig Sampling() const {
        GenerationConfig g;
        g.do_sample = true;
        g.temperature = 1.5f;
        g.max_new_tokens = 12;
        return g;
    }
    CPUBackend cpu_;
    std::unique_ptr<CausalLM> model_;
};

TEST(QualFunctionSubject, PassesTheSeedOnlyWhenItAcceptsOne) {
    FunctionSubject plain([](const SubjectRequest& r) { return "echo " + r.input; });
    const SubjectResponse a = plain.respond({"hi", 7, {}});
    EXPECT_EQ(a.output, "echo hi");
    EXPECT_FALSE(a.seed);
    EXPECT_FALSE(plain.accepts_seed());
    EXPECT_EQ(plain.model(), "function");

    FunctionSubject seeded([](const SubjectRequest& r) { return std::to_string(r.seed.value_or(0)); }, "stub",
                           {{"temperature", "provider default"}}, true);
    const SubjectResponse b = seeded.respond({"hi", 7, {}});
    EXPECT_EQ(b.output, "7");
    EXPECT_EQ(b.seed, 7u);
    EXPECT_EQ(seeded.settings().at(0).second, "provider default");
    EXPECT_THROW(FunctionSubject(nullptr), std::invalid_argument);
}

TEST_F(LocalLmSubjectTest, AFixedSeedRepeatsAndFreshSeedsDont) {
    LocalLmSubject subject(ByteLm(*model_, &cpu_), Sampling());
    EXPECT_TRUE(subject.accepts_seed());
    const SubjectResponse first = subject.respond({"Is 7 prime?", 42, {}});
    const SubjectResponse again = subject.respond({"Is 7 prime?", 42, {}});
    EXPECT_EQ(first.output, again.output);
    EXPECT_EQ(first.seed, 42u);
    EXPECT_EQ(first.output_tokens, 12);
    EXPECT_EQ(first.input_tokens, 12);  // BOS and 11 bytes

    std::set<std::string> outputs;
    for (uint64_t seed = 1; seed <= 10; ++seed) outputs.insert(subject.respond({"Is 7 prime?", seed, {}}).output);
    EXPECT_GE(outputs.size(), 5u);

    // The same as calling Generate() directly with that seed.
    GenerationConfig g = Sampling();
    g.seed = 42;
    const LocalLm lm = ByteLm(*model_, &cpu_);
    const GenerationResult direct = Generate(lm.next_token_logits(), lm.encode("Is 7 prime?", true), g);
    EXPECT_EQ(first.output, lm.decode(direct.new_tokens));
}

TEST_F(LocalLmSubjectTest, GreedyDecodingIgnoresTheSeed) {
    GenerationConfig greedy;
    greedy.max_new_tokens = 8;
    LocalLmSubject subject(ByteLm(*model_, &cpu_), greedy);
    EXPECT_FALSE(subject.accepts_seed());
    const SubjectResponse a = subject.respond({"abc", 1, {}});
    const SubjectResponse b = subject.respond({"abc", 2, {}});
    EXPECT_EQ(a.output, b.output);
    EXPECT_FALSE(a.seed);
}

TEST_F(LocalLmSubjectTest, ScoresChoicesWithoutSampling) {
    LocalLmSubject subject(ByteLm(*model_, &cpu_), Sampling());
    const std::vector<std::string> choices = {"a", "b", "c"};
    const SubjectResponse r = subject.respond({"Pick one:", 5, choices});
    ASSERT_EQ(r.choice_probabilities.size(), 3u);
    double total = 0.0;
    size_t best = 0;
    for (size_t i = 0; i < 3; ++i) {
        total += r.choice_probabilities[i];
        if (r.choice_probabilities[i] > r.choice_probabilities[best]) best = i;
    }
    EXPECT_NEAR(total, 1.0, 1e-9);
    EXPECT_EQ(r.output, choices[best]);
    EXPECT_FALSE(r.seed);  // nothing was sampled
    EXPECT_EQ(subject.respond({"Pick one:", 6, choices}).output, r.output);

    const LocalLm lm = ByteLm(*model_, &cpu_);
    const ChoiceScores direct = ScoreChoices(*model_, {lm.encode("Pick one:", true)}, {3 + 'a' % 61, 3 + 'b' % 61, 3 + 'c' % 61}, &cpu_);
    for (size_t i = 0; i < 3; ++i) EXPECT_NEAR(r.choice_probabilities[i], std::exp(direct.choice_log_probs[0][i]), 1e-12);

    EXPECT_THROW((void)subject.respond({"Pick one:", 5, {"ab", "c"}}), std::invalid_argument);
}

TEST_F(LocalLmSubjectTest, ReportsItsSettings) {
    GenerationConfig g = Sampling();
    g.top_k = 20;
    g.seed = 9;
    LocalLmSubject subject(ByteLm(*model_, &cpu_), g);
    EXPECT_EQ(subject.model(), "hf_tiny/llama");
    const Settings s = subject.settings();
    const auto value = [&](const std::string& key) {
        for (const auto& [k, v] : s) {
            if (k == key) return v;
        }
        return std::string("missing");
    };
    EXPECT_EQ(value("do_sample"), "true");
    EXPECT_EQ(value("temperature"), "1.5");
    EXPECT_EQ(value("top_k"), "20");
    EXPECT_EQ(value("max_new_tokens"), "12");
    EXPECT_EQ(value("seed"), "9");

    LocalLm broken = ByteLm(*model_, &cpu_);
    broken.decode = nullptr;
    EXPECT_THROW(LocalLmSubject(broken, g), std::invalid_argument);
}

}  // namespace
}  // namespace pulsatrix::qual
