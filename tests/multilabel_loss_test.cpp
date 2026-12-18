// BCEWithLogitsLoss::set_pos_weight and AsymmetricLoss against
// tools/generate_multilabel_loss_reference_values.py (PyTorch 2.16.0+cpu, float64, autograd gradients).
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "pulsatrix/asymmetric_loss.hpp"
#include "pulsatrix/bce_with_logits_loss.hpp"
#include "pulsatrix/cpu_backend.hpp"

namespace pulsatrix {
namespace {

// float32(3 sin(0.9 k + 0.2)), shape (3, 4).
const std::vector<float> kLogits = {0.59600800f,  2.67362213f,  2.72789240f,  0.71774799f,
                                    -1.83557367f, -2.99976969f, -1.89379990f, 0.64535999f,
                                    2.69612432f,  2.70651555f,  0.66866976f,  -1.87521195f};
const std::vector<float> kTargets = {1, 0, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0};
const std::vector<float> kSoftTargets = {0.25f, 0.5f, 0.75f, 1.0f, 0.25f, 0.5f,
                                         0.75f, 1.0f, 0.25f, 0.5f, 0.75f, 1.0f};
const std::vector<float> kPosWeight = {1.0f, 2.5f, 0.5f, 10.0f};

// --- Reference values (transcribed from the generator's output) ---
const double kPosWeightLoss = 1.8421530100;
const std::vector<double> kPosWeightGrad = {-0.0296047942, 0.0779543405,  0.0782210488, -0.2732409036,
                                            0.0114646357,  -0.1984507752, 0.0109009845, 0.0546636739,
                                            -0.0052668699, 0.0781175016,  -0.0141164487, 0.0110783173};
const double kAslDefaultLoss = 0.7120341382;
const std::vector<double> kAslDefaultGrad = {-0.0296047942, 0.0572773115,  0.0564447608, -0.0273240904,
                                             0.0000030720,  -0.0793803101, 0.0000021250, 0.0220233951,
                                             -0.0052668699, 0.0567805440,  -0.0282328973, 0.0000023937};
const double kAslGammasLoss = 0.9244539868;
const std::vector<double> kAslGammasGrad = {-0.0188948981, 0.0940131749,  0.0940627941, -0.0162561995,
                                            0.0006196508,  -0.0870934530, 0.0005340636, 0.0498469260,
                                            -0.0006550098, 0.0940470671,  -0.0172878337, 0.0005600964};
const double kAslPlainBceLoss = 1.1803452153;
const std::vector<double> kAslPlainBceGrad = {-0.0296047942, 0.0779543405,  0.0782210488, -0.0273240904,
                                              0.0114646357,  -0.0793803101, 0.0109009845, 0.0546636739,
                                              -0.0052668699, 0.0781175016,  -0.0282328973, 0.0110783173};
const double kAslHalfGammaLoss = 0.7773444421;
const std::vector<double> kAslHalfGammaGrad = {-0.0246732424, 0.0329176692,  0.0320157168, -0.0220177837,
                                               0.0029682176,  -0.0833551769, 0.0025607192, 0.0418179219,
                                               -0.0019647674, 0.0323715657,  -0.0230671709, 0.0026890800};
const double kAslSoftLoss = 0.8121246428;
const std::vector<double> kAslSoftGrad = {0.0078991961,  0.0259491594,  0.0102769768,  -0.0273240904,
                                          -0.0179648704, -0.0396901550, -0.0543237304, -0.0286696594,
                                          0.0413883780,  0.0257823561,  -0.0154728073, -0.0722550161};
const double kPosWeightSoftLoss = 3.3873636264;
const std::vector<double> kPosWeightSoftGrad = {0.0328952058,  0.0322534293,  0.0176381555,  -0.2732409036,
                                                -0.0093686977, -0.0972488760, -0.0244368847, -0.2866965940,
                                                0.0572331301,  0.0325389611,  0.0031877725,  -0.7225501608};

class MultilabelLossTest : public ::testing::Test {
protected:
    CPUBackend backend;

    Tensor Logits() { return Tensor(Shape({3, 4}), &backend, kLogits); }
    Tensor Targets(const std::vector<float>& t) { return Tensor(Shape({3, 4}), &backend, t); }

    static void ExpectGrad(const Tensor& grad, const std::vector<double>& expected) {
        const std::vector<float> g = grad.to_host_vector();
        ASSERT_EQ(g.size(), expected.size());
        for (size_t i = 0; i < g.size(); ++i) {
            EXPECT_NEAR(g[i], expected[i], 1e-6) << "element " << i;
        }
    }
};

// ---------- pos_weight ----------

TEST_F(MultilabelLossTest, PosWeightMatchesPyTorch) {
    BCEWithLogitsLoss loss(&backend);
    loss.set_pos_weight(kPosWeight);
    EXPECT_NEAR(loss.forward(Logits(), Targets(kTargets)), kPosWeightLoss, 1e-6);
    ExpectGrad(loss.backward(), kPosWeightGrad);
}

TEST_F(MultilabelLossTest, PosWeightMatchesPyTorchOnSoftTargets) {
    BCEWithLogitsLoss loss(&backend);
    loss.set_pos_weight(kPosWeight);
    EXPECT_NEAR(loss.forward(Logits(), Targets(kSoftTargets)), kPosWeightSoftLoss, 1e-5);
    ExpectGrad(loss.backward(), kPosWeightSoftGrad);
}

// All-ones weights must reproduce the fused, unweighted kernel exactly (to float tolerance).
TEST_F(MultilabelLossTest, UnitPosWeightEqualsUnweightedBce) {
    BCEWithLogitsLoss plain(&backend);
    BCEWithLogitsLoss weighted(&backend);
    weighted.set_pos_weight({1.0f, 1.0f, 1.0f, 1.0f});
    EXPECT_NEAR(weighted.forward(Logits(), Targets(kTargets)), plain.forward(Logits(), Targets(kTargets)), 1e-6);
    const std::vector<float> a = weighted.backward().to_host_vector();
    const std::vector<float> b = plain.backward().to_host_vector();
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(a[i], b[i], 1e-7) << "element " << i;
    }
}

TEST_F(MultilabelLossTest, ClearingPosWeightRestoresUnweightedLoss) {
    BCEWithLogitsLoss loss(&backend);
    const float plain = loss.forward(Logits(), Targets(kTargets));
    loss.set_pos_weight(kPosWeight);
    (void)loss.forward(Logits(), Targets(kTargets));
    loss.set_pos_weight({});
    EXPECT_TRUE(loss.pos_weight().empty());
    EXPECT_FLOAT_EQ(loss.forward(Logits(), Targets(kTargets)), plain);
}

TEST_F(MultilabelLossTest, PosWeightRejectsWrongWidthAndBadValues) {
    BCEWithLogitsLoss loss(&backend);
    loss.set_pos_weight({1.0f, 2.0f, 3.0f});
    EXPECT_THROW((void)loss.forward(Logits(), Targets(kTargets)), std::invalid_argument);
    EXPECT_THROW(loss.set_pos_weight({1.0f, 0.0f}), std::invalid_argument);
    EXPECT_THROW(loss.set_pos_weight({1.0f, -1.0f}), std::invalid_argument);
    EXPECT_THROW(loss.set_pos_weight({NAN}), std::invalid_argument);
    EXPECT_THROW(loss.set_pos_weight({INFINITY}), std::invalid_argument);
}

TEST_F(MultilabelLossTest, PosWeightIsFiniteForExtremeLogits) {
    BCEWithLogitsLoss loss(&backend);
    loss.set_pos_weight({3.0f, 3.0f, 3.0f, 3.0f});
    Tensor x(Shape({1, 4}), &backend, {1000.0f, -1000.0f, 89.0f, -89.0f});
    Tensor y(Shape({1, 4}), &backend, {0.0f, 1.0f, 0.0f, 1.0f});
    const float value = loss.forward(x, y);
    // Wrong-label terms collapse to |x| (times w = 3 for the positives): (1000 + 3000 + 89 + 267) / 4.
    EXPECT_NEAR(value, 1089.0f, 1e-2f);
    for (float g : loss.backward().to_host_vector()) {
        EXPECT_TRUE(std::isfinite(g));
    }
}

// ---------- AsymmetricLoss ----------

struct AslCase {
    const char* name;
    AsymmetricLossOptions options;
    const std::vector<float>* targets;
    double loss;
    const std::vector<double>* grad;
};

TEST_F(MultilabelLossTest, AsymmetricLossMatchesPyTorch) {
    const AslCase cases[] = {
        {"default", {0.0f, 4.0f, 0.05f}, &kTargets, kAslDefaultLoss, &kAslDefaultGrad},
        {"gammas", {1.0f, 2.0f, 0.0f}, &kTargets, kAslGammasLoss, &kAslGammasGrad},
        {"plain", {0.0f, 0.0f, 0.0f}, &kTargets, kAslPlainBceLoss, &kAslPlainBceGrad},
        {"half_gamma", {0.5f, 0.5f, 0.1f}, &kTargets, kAslHalfGammaLoss, &kAslHalfGammaGrad},
        {"soft", {0.0f, 4.0f, 0.05f}, &kSoftTargets, kAslSoftLoss, &kAslSoftGrad},
    };
    for (const AslCase& c : cases) {
        SCOPED_TRACE(c.name);
        AsymmetricLoss loss(&backend, c.options);
        EXPECT_NEAR(loss.forward(Logits(), Targets(*c.targets)), c.loss, 1e-6);
        ExpectGrad(loss.backward(), *c.grad);
    }
}

TEST_F(MultilabelLossTest, AsymmetricLossWithZeroHyperparametersEqualsBce) {
    BCEWithLogitsLoss bce(&backend);
    AsymmetricLoss asl(&backend, {0.0f, 0.0f, 0.0f});
    EXPECT_NEAR(asl.forward(Logits(), Targets(kTargets)), bce.forward(Logits(), Targets(kTargets)), 1e-6);
    const std::vector<float> a = asl.backward().to_host_vector();
    const std::vector<float> b = bce.backward().to_host_vector();
    for (size_t i = 0; i < a.size(); ++i) {
        EXPECT_NEAR(a[i], b[i], 1e-7) << "element " << i;
    }
}

// The clip drops easy negatives outright: a negative with sigmoid(x) <= clip adds no loss or gradient.
TEST_F(MultilabelLossTest, AsymmetricLossClipZeroesEasyNegatives) {
    AsymmetricLoss loss(&backend, {0.0f, 4.0f, 0.05f});
    Tensor x(Shape({1, 2}), &backend, {-3.0f, -10.0f});  // sigmoid: 0.047, 4.5e-5, both under 0.05
    Tensor y(Shape({1, 2}), &backend, {0.0f, 0.0f});
    EXPECT_EQ(loss.forward(x, y), 0.0f);
    for (float g : loss.backward().to_host_vector()) {
        EXPECT_EQ(g, 0.0f);
    }
}

TEST_F(MultilabelLossTest, AsymmetricLossIsFiniteForExtremeLogits) {
    for (const AsymmetricLossOptions& o : {AsymmetricLossOptions{0.0f, 4.0f, 0.05f},
                                            AsymmetricLossOptions{1.0f, 2.0f, 0.0f},
                                            AsymmetricLossOptions{0.5f, 0.5f, 0.0f}}) {
        AsymmetricLoss loss(&backend, o);
        Tensor x(Shape({1, 4}), &backend, {1000.0f, -1000.0f, 89.0f, -89.0f});
        Tensor y(Shape({1, 4}), &backend, {0.0f, 1.0f, 1.0f, 0.0f});
        EXPECT_TRUE(std::isfinite(loss.forward(x, y)));
        for (float g : loss.backward().to_host_vector()) {
            EXPECT_TRUE(std::isfinite(g));
        }
    }
}

// Central differences of forward() against backward(), away from the clip kink.
TEST_F(MultilabelLossTest, AsymmetricLossGradientMatchesFiniteDifferences) {
    AsymmetricLoss loss(&backend, {1.0f, 4.0f, 0.05f});
    const Tensor y = Targets(kTargets);
    (void)loss.forward(Logits(), y);
    const std::vector<float> g = loss.backward().to_host_vector();
    const float h = 1e-2f;
    for (size_t i = 0; i < kLogits.size(); ++i) {
        std::vector<float> plus = kLogits;
        std::vector<float> minus = kLogits;
        plus[i] += h;
        minus[i] -= h;
        const double fp = loss.forward(Tensor(Shape({3, 4}), &backend, plus), y);
        const double fm = loss.forward(Tensor(Shape({3, 4}), &backend, minus), y);
        EXPECT_NEAR(g[i], (fp - fm) / (2.0 * h), 2e-4) << "element " << i;
    }
}

TEST_F(MultilabelLossTest, AsymmetricLossRejectsBadOptionsAndInputs) {
    EXPECT_THROW(AsymmetricLoss(&backend, {-1.0f, 4.0f, 0.05f}), std::invalid_argument);
    EXPECT_THROW(AsymmetricLoss(&backend, {0.0f, NAN, 0.05f}), std::invalid_argument);
    EXPECT_THROW(AsymmetricLoss(&backend, {0.0f, 4.0f, 1.0f}), std::invalid_argument);
    EXPECT_THROW(AsymmetricLoss(&backend, {0.0f, 4.0f, -0.1f}), std::invalid_argument);
    AsymmetricLoss loss(&backend);
    EXPECT_THROW((void)loss.backward(), std::logic_error);
    Tensor y(Shape({4, 3}), &backend, kTargets);
    EXPECT_THROW((void)loss.forward(Logits(), y), std::invalid_argument);
}

}  // namespace
}  // namespace pulsatrix
