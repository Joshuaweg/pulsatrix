/** @file asymmetric_loss.hpp
 *  @brief Asymmetric loss (ASL) for multi-label classification on raw logits.
 *  @ingroup dl_modules
 */
#pragma once

#include <vector>

#include "pulsatrix/device_backend.hpp"
#include "pulsatrix/tensor.hpp"

namespace pulsatrix {

/** @brief Hyperparameters of AsymmetricLoss. Defaults are the paper's multi-label defaults. */
struct AsymmetricLossOptions {
    /** @brief Focusing exponent on positives. 0 leaves the positive term as plain BCE. Must be >= 0. */
    float gamma_pos = 0.0f;
    /** @brief Focusing exponent on negatives: larger values down-weight easy negatives more. Must be >= 0. */
    float gamma_neg = 4.0f;
    /** @brief Probability margin: negatives with sigmoid(x) <= clip contribute nothing. In [0, 1). */
    float clip = 0.05f;
};

/**
 * @brief Asymmetric loss (Ridnik et al., ICCV 2021, arXiv 2009.14119) over a logit tensor `x`
 *        and a same-shape target `y`, averaged over every element:
 *
 *            p   = sigmoid(x),   p_m = max(p - clip, 0)
 *            l   = -[ y (1-p)^gamma_pos log p  +  (1-y) p_m^gamma_neg log(1 - p_m) ]
 *            loss = mean(l)
 *
 * Down-weights easy negatives (gamma_neg) and drops very-low-probability negatives outright
 * (clip). The latter also tolerates missing positives, which is why it suits crowd-shelved
 * labels where an absent label is not evidence of a true negative. With
 * gamma_pos = gamma_neg = clip = 0 it equals BCEWithLogitsLoss exactly.
 *
 * @note Mean over N*k elements, like BCEWithLogitsLoss. The authors' reference code returns the
 *       sum; multiply by numel to compare, or rescale the learning rate.
 * @note The gradient flows through the focusing weights (they are not treated as constants).
 * @note Soft targets in [0, 1] are accepted and not range-checked, as in BCEWithLogitsLoss.
 * @note Computed on the host in double precision: the inputs are copied once with
 *       Tensor::to_host_vector() and the gradient is copied back to the logits' device. Correct on
 *       every device; not a fused kernel.
 * @note Not a Module subclass, for BCEWithLogitsLoss's reason: a loss is a graph root.
 */
class AsymmetricLoss {
public:
    /**
     * @param backend Backend to allocate through. Not owned; must outlive this loss.
     * @param options Exponents and clip margin.
     * @throws std::invalid_argument if a gamma is negative or non-finite, or clip is outside [0, 1).
     */
    explicit AsymmetricLoss(DeviceBackend* backend, AsymmetricLossOptions options = {});

    /**
     * @brief Computes the loss and caches what backward() needs.
     * @throws std::invalid_argument if logits and target differ in shape or device.
     */
    [[nodiscard]] float forward(const Tensor& logits, const Tensor& target);

    /**
     * @brief Gradient w.r.t. the logits, same shape and device as the logits passed to forward().
     * @throws std::logic_error if forward() has never been called.
     */
    [[nodiscard]] Tensor backward() const;

    [[nodiscard]] const AsymmetricLossOptions& options() const { return options_; }

private:
    DeviceBackend* backend_;
    AsymmetricLossOptions options_;
    Tensor last_logits_;
    std::vector<float> last_grad_;
    bool has_forwarded_ = false;
};

}  // namespace pulsatrix
