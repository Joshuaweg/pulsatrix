/** @file adversarial_vs_stochastic_decomposition.cpp
 *  @brief Recipe: decomposes one small logit model twice, with VPD's adversarial masks and with
 *         random masks only, then attacks both decompositions and prunes one prediction's
 *         circuit (Bushnaq et al. 2026, Goodfire's VPD). Paired with
 *         docs/recipes/mechanistic-interpretability/adversarial_vs_stochastic_decomposition.md.
 *
 *  adversarial_vs_stochastic_decomposition_recipe [--steps 3000] [--batch 256] [--seed 0]
 */
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "pulsatrix/adam_optimizer.hpp"
#include "pulsatrix/cpu_backend.hpp"
#include "pulsatrix/linear_module.hpp"
#include "pulsatrix/parameter_decomposition.hpp"
#include "pulsatrix/relu_module.hpp"
#include "pulsatrix/sequential_module.hpp"

namespace {

using namespace pulsatrix;

constexpr int64_t kFeatures = 8, kHidden = 16, kClasses = 6, kComponents = 24;
/** @brief Large enough that the logits are confident (the top class near 0.5). */
constexpr double kWeightScale = 6.0;

/** @brief A small portable generator, so every platform prints the same numbers. */
struct Rng {
    uint64_t s;
    double uniform() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<double>(s >> 11) / 9007199254740992.0;
    }
};

/** @brief Sparse inputs: each feature is on with probability 0.15, at a value in [0, 1]. */
Tensor Batch(Rng& rng, int64_t n, CPUBackend* cpu) {
    std::vector<float> x(static_cast<size_t>(n * kFeatures), 0.0f);
    for (float& e : x) {
        if (rng.uniform() < 0.15) e = static_cast<float>(rng.uniform());
    }
    return Tensor(Shape({n, kFeatures}), cpu, x);
}

struct Arm {
    const char* name;
    float stochastic, adversarial;
};

struct Report {
    MaskedDivergences masked;
    MaskAttackResult attack;
    double l0 = 0;
    CircuitScore type1, type2;
    int64_t type1_size = 0, type2_size = 0;
};

Report Decompose(const Arm& arm, int64_t steps, int64_t batch, uint64_t seed, const Tensor& eval_x, const Tensor& prompt, int64_t predict) {
    CPUBackend cpu;
    // The target: 8 sparse features -> 16 -> ReLU -> 6 logits, with fixed random weights.
    Rng wr{seed * 7919 + 17};
    auto weights = [&](int64_t in, int64_t out) {
        std::vector<float> w(static_cast<size_t>(in * out));
        for (float& e : w) e = static_cast<float>((wr.uniform() * 2 - 1) * kWeightScale / std::sqrt(static_cast<double>(in)));
        return w;
    };
    LinearModule l0(kFeatures, kHidden, &cpu), l1(kHidden, kClasses, &cpu);
    l0.set_weight(weights(kFeatures, kHidden));
    l0.set_bias(std::vector<float>(kHidden, -0.1f));
    l1.set_weight(weights(kHidden, kClasses));
    ReluModule relu(&cpu);
    ComponentLinear c0(l0, kComponents, &cpu, 16, seed + 1), c1(l1, kComponents, &cpu, 16, seed + 2);
    SequentialModule model({&c0, &relu, &c1});

    DecompositionOptions o;
    o.method = DecompositionMethod::VPD;
    o.divergence = OutputDivergence::KlOnLogits;
    o.faithfulness_coefficient = 1e3f;
    o.stochastic_coefficient = arm.stochastic;
    o.adversarial_coefficient = arm.adversarial;
    o.importance_coefficient = 1e-3f;
    o.seed = seed;
    ParameterDecomposition d(model, {&c0, &c1}, &cpu, o);
    AdamOptimizer opt(5e-3f, &cpu);
    Rng data{seed * 104729 + 3};
    for (int64_t step = 0; step < steps; ++step) {
        const float t = steps > 1 ? static_cast<float>(step) / static_cast<float>(steps - 1) : 0.0f;
        opt.set_learning_rate(5e-3f * std::cos(1.5707964f * t));
        d.set_p(2.0f + (0.4f - 2.0f) * t);  // annealed from 2 to 0.4, as in the paper
        (void)TrainDecomposition(d, Batch(data, batch, &cpu), opt);
    }

    Report r;
    r.masked = d.masked_divergences(eval_x);
    r.attack = d.attack(eval_x);  // 20, 40, 80, 160 and 320 steps of 0.1
    for (const ImportanceStats& s : MeasureImportance(d, eval_x)) r.l0 += s.l0;

    PruneOptions p1;  // type 1: must survive an adversary
    p1.steps = 1000;
    PruneOptions p2 = p1;  // type 2: the causal importances as masks
    p2.objective = CircuitObjective::CausalImportance;
    p2.importance_coefficient = 1.0f;
    const Circuit g1 = d.prune_circuit(prompt, 0, predict, p1), g2 = d.prune_circuit(prompt, 0, predict, p2);
    r.type1 = d.score_circuit(prompt, 0, predict, g1.importances);
    r.type2 = d.score_circuit(prompt, 0, predict, g2.importances);
    r.type1_size = g1.subcomponents;
    r.type2_size = g2.subcomponents;
    return r;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t steps = 3000, batch = 256;
    uint64_t seed = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--steps") steps = std::atoll(argv[i + 1]);
        else if (a == "--batch") batch = std::atoll(argv[i + 1]);
        else if (a == "--seed") seed = std::strtoull(argv[i + 1], nullptr, 10);
        else {
            std::fprintf(stderr, "usage: adversarial_vs_stochastic_decomposition_recipe [--steps N] [--batch N] [--seed S]\n");
            return 2;
        }
    }
    CPUBackend cpu;
    Rng eval_rng{seed * 31 + 1000003};
    const Tensor eval_x = Batch(eval_rng, 512, &cpu);
    // One input to explain: features 1 and 5 on.
    std::vector<float> one(kFeatures, 0.0f);
    one[1] = 0.8f;
    one[5] = 0.6f;
    const Tensor prompt(Shape({1, kFeatures}), &cpu, one);
    // Explain the target model's top class on it.
    int64_t predict = 0;
    {
        Rng wr{seed * 7919 + 17};
        std::vector<double> w0(kFeatures * kHidden), w1(kHidden * kClasses);
        for (double& e : w0) e = (wr.uniform() * 2 - 1) * kWeightScale / std::sqrt(static_cast<double>(kFeatures));
        for (double& e : w1) e = (wr.uniform() * 2 - 1) * kWeightScale / std::sqrt(static_cast<double>(kHidden));
        std::vector<double> h(kHidden, -0.1), y(kClasses, 0.0);
        for (int64_t k = 0; k < kHidden; ++k) {
            for (int64_t j = 0; j < kFeatures; ++j) h[static_cast<size_t>(k)] += one[static_cast<size_t>(j)] * w0[static_cast<size_t>(j * kHidden + k)];
        }
        for (int64_t c = 0; c < kClasses; ++c) {
            for (int64_t k = 0; k < kHidden; ++k) y[static_cast<size_t>(c)] += std::max(0.0, h[static_cast<size_t>(k)]) * w1[static_cast<size_t>(k * kClasses + c)];
        }
        predict = std::max_element(y.begin(), y.end()) - y.begin();
    }

    std::printf("Adversarial vs stochastic-only parameter decomposition\n");
    std::printf("target: %ld sparse features -> %ld -> ReLU -> %ld logits; %ld subcomponents per layer; %ld steps of %ld\n\n",
                static_cast<long>(kFeatures), static_cast<long>(kHidden), static_cast<long>(kClasses), static_cast<long>(kComponents),
                static_cast<long>(steps), static_cast<long>(batch));
    const Arm arms[] = {{"VPD (adversarial)", 0.5f, 0.5f}, {"stochastic only", 1.0f, 0.0f}};
    Report reports[2];
    for (int a = 0; a < 2; ++a) reports[a] = Decompose(arms[a], steps, batch, seed, eval_x, prompt, predict);

    std::printf("%-34s %18s %18s\n", "", arms[0].name, arms[1].name);
    auto row = [&](const char* label, double a, double b) { std::printf("%-34s %18.4g %18.4g\n", label, a, b); };
    row("active subcomponents per input", reports[0].l0, reports[1].l0);
    row("KL, causal-importance masks", reports[0].masked.ci, reports[1].masked.ci);
    row("KL, random masks", reports[0].masked.stochastic, reports[1].masked.stochastic);
    row("KL, rounded masks", reports[0].masked.rounded, reports[1].masked.rounded);
    for (size_t i = 0; i < reports[0].attack.steps.size(); ++i) {
        const std::string label = "KL, adversary " + std::to_string(reports[0].attack.steps[i]) + " steps";
        row(label.c_str(), reports[0].attack.divergence[i], reports[1].attack.divergence[i]);
    }
    std::printf("\ncircuit for class %ld on one input (target model p = %.3f)\n", static_cast<long>(predict), reports[0].type1.target);
    auto circuit = [&](const char* label, const CircuitScore& a, int64_t na, const CircuitScore& b, int64_t nb) {
        std::printf("%-34s %18ld %18ld\n", (std::string(label) + " subcomponents").c_str(), static_cast<long>(na), static_cast<long>(nb));
        row((std::string(label) + " p, its masks").c_str(), a.ci, b.ci);
        row((std::string(label) + " p, random masks").c_str(), a.stochastic, b.stochastic);
        row((std::string(label) + " p, adversary 4 steps").c_str(), a.adversarial[0], b.adversarial[0]);
        row((std::string(label) + " p, adversary 20 steps").c_str(), a.adversarial[1], b.adversarial[1]);
    };
    circuit("type 1", reports[0].type1, reports[0].type1_size, reports[1].type1, reports[1].type1_size);
    circuit("type 2", reports[0].type2, reports[0].type2_size, reports[1].type2, reports[1].type2_size);
    return 0;
}
