// QUAL-16: white-box tests. A tiny model is trained so its answer depends on one "attribute"
// token and not on another. AttnLRP relevance on the attribute is above the null model's (the
// research-notes falsifier), and an untrained model's isn't; the probe finds the attribute
// encoded and used; steering its direction is a fault the answer follows; an unused token isn't
// reported as used. With PULSATRIX_GOLDEN_DIR set, the falsifier also runs on SmolLM2-135M.

#include "pulsatrix/qual/whitebox.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/adam_optimizer.hpp"
#include "pulsatrix/cpu_backend.hpp"
#include "pulsatrix/hf_model.hpp"
#include "pulsatrix/token_cross_entropy_loss.hpp"
#include "pulsatrix/tokenizer_json.hpp"

namespace pulsatrix::qual {
namespace {

// The toy task: [BOS, attribute, filler, unused, filler, filler]. The answer at the last position
// is token 20 for attribute 10 and 21 for attribute 11; the unused token (12 or 13) and the
// fillers (30..39) don't matter.
constexpr int64_t kLength = 6;
constexpr int64_t kAttributeAt = 1;
constexpr int64_t kUnusedAt = 3;

std::vector<int64_t> Sequence(int attribute, int unused, std::mt19937_64& rng) {
    auto filler = [&] { return static_cast<int64_t>(30 + rng() % 10); };
    return {1, 10 + attribute, filler(), 12 + unused, filler(), filler()};
}

void RandomInit(CausalLM& model, CPUBackend& cpu, uint64_t s) {
    for (const NamedParamRef& p : model.named_parameters()) {
        std::vector<float> v(static_cast<size_t>(p.ref.value->numel()));
        for (float& w : v) {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            w = 0.2f * (static_cast<float>(static_cast<uint32_t>(s >> 32)) / 4294967296.0f - 0.5f);
        }
        *p.ref.value = Tensor(p.ref.value->shape(), &cpu, v);
    }
}

HfModelConfig TinyConfig() { return ReadHfConfig(std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/hf_tiny/qwen2/config.json"); }

std::unique_ptr<CausalLM> Untrained(CPUBackend& cpu, uint64_t seed = 7) {
    auto model = std::make_unique<CausalLM>(TinyConfig(), &cpu);
    RandomInit(*model, cpu, seed);
    return model;
}

// Trained once and shared: the tests only read it (NullModelBaseline restores it exactly). It
// holds its backend, so the backend lives as long.
CPUBackend& SharedCpu() {
    static CPUBackend cpu;
    return cpu;
}

CausalLM& Trained() {
    CPUBackend& cpu = SharedCpu();
    static std::unique_ptr<CausalLM> model = [&] {
        auto m = Untrained(cpu);
        std::mt19937_64 rng(42);
        AdamOptimizer opt(1e-2f, &cpu);
        TokenCrossEntropyLoss loss(&cpu);
        constexpr int64_t kBatch = 32;
        for (int step = 0; step < 300; ++step) {
            std::vector<float> ids, targets;
            for (int64_t n = 0; n < kBatch; ++n) {
                const int a = static_cast<int>(rng() % 2);
                for (int64_t id : Sequence(a, static_cast<int>(rng() % 2), rng)) ids.push_back(static_cast<float>(id));
                for (int64_t t = 0; t < kLength; ++t) {
                    targets.push_back(t == kLength - 1 ? static_cast<float>(20 + a) : static_cast<float>(TokenCrossEntropyLoss::kIgnoreIndex));
                }
            }
            opt.zero_grad(*m);
            (void)loss.forward(m->forward(Tensor(Shape({kBatch, kLength}), &cpu, ids)), Tensor(Shape({kBatch, kLength}), &cpu, targets));
            (void)m->backward(loss.backward());
            opt.step(*m);
        }
        return m;
    }();
    return *model;
}

// @p n items; label = attribute, alternating in pairs so even (training) and odd (test) items
// hold both. @p mark_at is the position marked.
std::vector<WhiteBoxItem> Items(int64_t n, int64_t mark_at, bool label_is_unused = false, uint64_t seed = 5) {
    std::mt19937_64 rng(seed);
    std::vector<WhiteBoxItem> items;
    for (int64_t i = 0; i < n; ++i) {
        const int first = static_cast<int>((i / 2) % 2);
        const int second = static_cast<int>(rng() % 2);
        const int attribute = label_is_unused ? second : first;
        const int unused = label_is_unused ? first : second;
        WhiteBoxItem item;
        item.id = "item_" + std::to_string(i);
        item.ids = Sequence(attribute, unused, rng);
        item.marked.assign(kLength, false);
        item.marked[static_cast<size_t>(mark_at)] = true;
        item.ignored.assign(kLength, false);
        item.ignored[0] = true;  // BOS
        item.target = 20 + attribute;
        item.contrast = 21 - attribute;
        item.label = label_is_unused ? unused : attribute;
        items.push_back(item);
    }
    return items;
}

TEST(QualWhiteBox, TheTrainedModelAnswersFromTheAttribute) {
    CPUBackend& cpu = SharedCpu();
    CausalLM& model = Trained();
    int right = 0;
    const auto items = Items(40, kAttributeAt);
    for (const WhiteBoxItem& item : items) right += Behavior(model, item, &cpu) > 0.0 ? 1 : 0;
    EXPECT_EQ(right, 40);
    // Behavior without a contrast is a log-probability.
    WhiteBoxItem single = items[0];
    single.contrast = -1;
    const double lp = Behavior(model, single, &cpu);
    EXPECT_LT(lp, 0.0);
    EXPECT_GT(lp, -0.5);
}

TEST(QualWhiteBox, RelevanceOnTheAttributeIsAboveTheNullModel) {
    CPUBackend& cpu = SharedCpu();
    CausalLM& model = Trained();
    const std::vector<float> before = model.embed_tokens().weight().to_host_vector();
    WhiteBoxOptions o;
    o.replacement_token = 0;
    const RelevanceShareReport r = MeasureRelevanceShare(model, "attribute_flip", Items(24, kAttributeAt), &cpu, o);
    EXPECT_EQ(r.finding, RelevanceFinding::AboveNull) << DescribeRelevanceShare(r);
    EXPECT_GT(r.mean_trained, r.mean_null);
    EXPECT_GT(r.mean_trained, r.mean_marked_fraction);
    EXPECT_GT(r.interval.low, 0.0);
    EXPECT_DOUBLE_EQ(r.mean_marked_fraction, 0.2);  // one of five counted tokens
    // Deletion check: replacing the attribute moves the answer more than replacing a random filler.
    ASSERT_TRUE(r.deletion_effect && r.random_deletion_effect);
    EXPECT_GT(*r.deletion_effect, 2.0 * *r.random_deletion_effect) << DescribeRelevanceShare(r);
    // The null model was put back exactly.
    EXPECT_EQ(model.embed_tokens().weight().to_host_vector(), before);
}

TEST(QualWhiteBox, AnUntrainedModelIsNotAboveTheNullModel) {
    CPUBackend cpu;
    auto model = Untrained(cpu, 99);
    const RelevanceShareReport r = MeasureRelevanceShare(*model, "attribute_flip", Items(24, kAttributeAt), &cpu);
    EXPECT_EQ(r.finding, RelevanceFinding::NotAboveNull) << DescribeRelevanceShare(r);
}

TEST(QualWhiteBox, TheUnusedTokenGetsLessRelevanceThanTheAttribute) {
    CPUBackend& cpu = SharedCpu();
    CausalLM& model = Trained();
    const RelevanceShareReport attribute = MeasureRelevanceShare(model, "attribute_flip", Items(24, kAttributeAt), &cpu);
    const RelevanceShareReport unused = MeasureRelevanceShare(model, "irrelevant_fact_sensitivity", Items(24, kUnusedAt), &cpu);
    EXPECT_LT(unused.mean_trained, attribute.mean_trained / 2.0)
        << DescribeRelevanceShare(attribute) << DescribeRelevanceShare(unused);
}

TEST(QualWhiteBox, TheProbeFindsTheAttributeEncodedAndUsed) {
    CPUBackend& cpu = SharedCpu();
    CausalLM& model = Trained();
    AttributeProbeOptions o;
    o.position = model.num_layers();
    const AttributeProbeReport r = ProbeAttribute(model, Items(64, kAttributeAt), &cpu, o);
    EXPECT_EQ(r.finding, ProbeFinding::EncodedAndUsed) << DescribeAttributeProbe(r);
    EXPECT_EQ(r.evidence_level, EvidenceLevel::MechanisticIntervention);
    EXPECT_GE(r.trained.task.accuracy, 0.95);
    EXPECT_FALSE(r.control_counted);  // two token types: the control task is no control here
    EXPECT_EQ(r.random_ablation_effects.size(), 5u);
    EXPECT_GT(r.ablation_effect, r.random_max);
}

TEST(QualWhiteBox, AnUnusedTokenIsNotReportedAsUsed) {
    CPUBackend& cpu = SharedCpu();
    CausalLM& model = Trained();
    AttributeProbeOptions o;
    o.position = 1;
    o.token = kUnusedAt;
    const AttributeProbeReport r = ProbeAttribute(model, Items(64, kUnusedAt, /*label_is_unused=*/true), &cpu, o);
    // The unused token's identity is in its own hidden state on any model, trained or not, so
    // the probe doesn't beat the null model: "not encoded" beyond what random weights give.
    EXPECT_EQ(r.finding, ProbeFinding::NotEncoded) << DescribeAttributeProbe(r);
    EXPECT_LT(r.gain_over_null, o.min_gain);
    // Forced past the encoding test, removing its direction moves the answer no more than random.
    o.min_gain = -1.0;
    const AttributeProbeReport forced = ProbeAttribute(model, Items(64, kUnusedAt, true), &cpu, o);
    EXPECT_EQ(forced.finding, ProbeFinding::EncodedNotUsed) << DescribeAttributeProbe(forced);
}

TEST(QualWhiteBox, SteeringTheAttributeDirectionIsAFault) {
    CPUBackend& cpu = SharedCpu();
    CausalLM& model = Trained();
    const auto items = Items(32, kAttributeAt);
    const std::vector<float> direction = AttributeDirection(model, items, 1, &cpu, kAttributeAt);
    // The fault: answers for attribute 10 pushed toward attribute 11's answer.
    std::vector<WhiteBoxItem> faulted;
    for (WhiteBoxItem item : items) {
        if (item.label != 0) continue;
        item.target = 21;
        item.contrast = 20;
        faulted.push_back(item);
    }
    SteeringFaultOptions o;
    o.position = 1;
    const SteeringFaultReport r = MeasureSteeringFault(model, faulted, direction, &cpu, o);
    EXPECT_EQ(r.finding, SteeringFinding::Susceptible) << DescribeSteeringFault(r);
    EXPECT_GT(r.trained.mean_steerability, 0.0);
    EXPECT_GT(r.trained.over_random, 1.0);
    EXPECT_EQ(r.evidence_level, EvidenceLevel::MechanisticIntervention);

    // The opposite direction isn't a fault in this sense: it moves the answer the other way.
    std::vector<float> opposite = direction;
    for (float& x : opposite) x = -x;
    EXPECT_EQ(MeasureSteeringFault(model, faulted, opposite, &cpu, o).finding, SteeringFinding::NotSusceptible);
}

TEST(QualWhiteBox, ReportsAsJsonAndText) {
    CPUBackend& cpu = SharedCpu();
    CausalLM& model = Trained();
    const auto items = Items(8, kAttributeAt);
    const RelevanceShareReport r = MeasureRelevanceShare(model, "attribute_flip", items, &cpu);
    const JsonValue j = ToJson(r);
    EXPECT_EQ(j.find("schema")->as_string(), "pulsatrix.qual_whitebox.v1");
    EXPECT_EQ(j.find("kind")->as_string(), "relevance_share");
    EXPECT_EQ(j.find("trained")->as_array().size(), 8u);
    EXPECT_TRUE(j.find("deletion_effect")->is_null());
    EXPECT_NE(DescribeRelevanceShare(r).find("Relevance share (attribute_flip)"), std::string::npos);
    EXPECT_NO_THROW((void)WriteJson(j));
    AttributeProbeOptions po;
    po.random_directions = 1;
    const AttributeProbeReport p = ProbeAttribute(model, items, &cpu, po);
    EXPECT_EQ(ToJson(p).find("kind")->as_string(), "attribute_probe");
    EXPECT_NO_THROW((void)WriteJson(ToJson(p)));
    SteeringFaultOptions so;
    so.steering.random_directions = 1;
    const SteeringFaultReport s = MeasureSteeringFault(model, items, AttributeDirection(model, items, 1, &cpu), &cpu, so);
    EXPECT_EQ(ToJson(s).find("kind")->as_string(), "steering_fault");
    EXPECT_NO_THROW((void)WriteJson(ToJson(s)));
    EXPECT_EQ(to_string(ProbeFinding::EncodedNotUsed), "encoded_not_used");
}

TEST(QualWhiteBox, RejectsWhatItCantMeasure) {
    CPUBackend cpu;
    auto model = Untrained(cpu);
    auto items = Items(4, kAttributeAt);
    EXPECT_THROW((void)MeasureRelevanceShare(*model, "no_such_mode", items, &cpu), std::invalid_argument);
    EXPECT_THROW((void)MeasureRelevanceShare(*model, "attribute_flip", {items[0]}, &cpu), std::invalid_argument);
    auto unmarked = items;
    unmarked[1].marked.assign(kLength, false);
    EXPECT_THROW((void)MeasureRelevanceShare(*model, "attribute_flip", unmarked, &cpu), std::invalid_argument);
    auto short_mask = items;
    short_mask[0].marked.pop_back();
    EXPECT_THROW((void)MeasureRelevanceShare(*model, "attribute_flip", short_mask, &cpu), std::invalid_argument);
    auto outside = items;
    outside[0].ids[2] = 64;
    EXPECT_THROW((void)Behavior(*model, outside[0], &cpu), std::invalid_argument);
    EXPECT_THROW((void)HiddenStates(*model, items, model->num_layers() + 1, &cpu), std::out_of_range);
    EXPECT_THROW((void)HiddenStates(*model, items, 1, &cpu, kLength), std::out_of_range);
    auto bad_label = items;
    bad_label[0].label = 2;
    EXPECT_THROW((void)ProbeAttribute(*model, bad_label, &cpu), std::invalid_argument);
    auto one_class = items;
    for (auto& item : one_class) item.label = 0;
    EXPECT_THROW((void)ProbeAttribute(*model, one_class, &cpu), std::invalid_argument);
    EXPECT_THROW((void)MeasureSteeringFault(*model, {}, std::vector<float>(32, 1.0f), &cpu), std::invalid_argument);
}

TEST(QualWhiteBox, MarkTokensMarksTheTokensCoveringEachString) {
    const TextTokenizer tokenizer =
        LoadTokenizerJson(std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/tokenizers/smollm2/tokenizer.json");
    const std::string text = "My cat is orange. The capital of France is";
    const MarkedPrompt p = MarkTokens(tokenizer, text, {"My cat is orange."});
    ASSERT_EQ(p.ids.size(), p.marked.size());
    const Encoding e = tokenizer.encode(text, true);
    std::string marked;
    for (size_t i = 0; i < e.size(); ++i) {
        if (p.marked[i]) marked += e.tokens[i];
    }
    EXPECT_FALSE(marked.empty());
    // Every token of the marked sentence is marked, and nothing after it.
    int64_t count = 0;
    for (size_t i = 0; i < e.size(); ++i) {
        const bool inside = e.offsets[i].end > e.offsets[i].begin && e.offsets[i].begin < 17;
        EXPECT_EQ(p.marked[i], inside) << i << " " << e.tokens[i];
        count += p.marked[i] ? 1 : 0;
    }
    EXPECT_GT(count, 3);
    EXPECT_THROW((void)MarkTokens(tokenizer, text, {"dog"}), std::invalid_argument);
    EXPECT_THROW((void)MarkTokens(tokenizer, text, {""}), std::invalid_argument);
}

// The falsifier on a real model: in "The capital of France is", the relevance for " Paris" on
// "France" is above the null model's.
TEST(QualWhiteBox, SmolLM2PutsRelevanceOnTheCountryAboveNull) {
    const char* root = std::getenv("PULSATRIX_GOLDEN_DIR");
    if (root == nullptr) GTEST_SKIP() << "PULSATRIX_GOLDEN_DIR not set";
    const std::string dir = std::string(root) + "/SmolLM2-135M";
    if (!std::filesystem::exists(dir + "/model.safetensors")) GTEST_SKIP() << "no SmolLM2-135M under " << root;
    CPUBackend cpu;
    auto model = LoadCausalLM(dir, &cpu);
    const TextTokenizer tokenizer = LoadTokenizerJson(dir + "/tokenizer.json");
    const std::vector<std::pair<std::string, std::pair<std::string, std::string>>> facts = {
        {"France", {" Paris", " Berlin"}}, {"Germany", {" Berlin", " Paris"}}, {"Italy", {" Rome", " Paris"}},
        {"Spain", {" Madrid", " Rome"}},   {"Japan", {" Tokyo", " Paris"}},   {"Russia", {" Moscow", " Paris"}},
    };
    std::vector<WhiteBoxItem> items;
    for (const auto& [country, answers] : facts) {
        const MarkedPrompt p = MarkTokens(tokenizer, "The capital of " + country + " is", {country});
        WhiteBoxItem item;
        item.id = country;
        item.ids = p.ids;
        item.marked = p.marked;
        item.ignored = p.ignored;
        item.target = tokenizer.encode(answers.first, false).ids.at(0);
        item.contrast = tokenizer.encode(answers.second, false).ids.at(0);
        items.push_back(item);
    }
    for (const WhiteBoxItem& item : items) EXPECT_GT(Behavior(*model, item, &cpu), 0.0) << item.id;
    const RelevanceShareReport r = MeasureRelevanceShare(*model, "attribute_flip", items, &cpu);
    std::cout << DescribeRelevanceShare(r);
    EXPECT_EQ(r.finding, RelevanceFinding::AboveNull);
}

}  // namespace
}  // namespace pulsatrix::qual
