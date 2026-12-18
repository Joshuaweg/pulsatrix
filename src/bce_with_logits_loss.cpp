#include "pulsatrix/bce_with_logits_loss.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

#include "pulsatrix/assert.hpp"

namespace pulsatrix {
namespace {

// log(1 + exp(z)), never exponentiating a positive number.
double Softplus(double z) { return std::max(z, 0.0) + std::log1p(std::exp(-std::abs(z))); }

}  // namespace

BCEWithLogitsLoss::BCEWithLogitsLoss(DeviceBackend* backend)
    : backend_(backend), last_logits_(Shape({0}), backend), last_target_(Shape({0}), backend) {}

float BCEWithLogitsLoss::forward(const Tensor& logits, const Tensor& target) {
    require_device(logits, backend_->device(), "BCEWithLogitsLoss::forward");
    require_device(target, backend_->device(), "BCEWithLogitsLoss::forward");
    if (!(logits.shape() == target.shape())) {
        throw std::invalid_argument("BCEWithLogitsLoss::forward: logits and target must have the same shape");
    }
    if (logits.device() != target.device()) {
        throw std::invalid_argument("BCEWithLogitsLoss::forward: logits and target must be on the same device");
    }
    last_logits_ = logits;
    last_target_ = target;
    has_forwarded_ = true;

    if (!pos_weight_.empty()) {
        const int64_t k = logits.shape().rank() == 0 ? 1 : logits.shape().dim(logits.shape().rank() - 1);
        if (k != static_cast<int64_t>(pos_weight_.size())) {
            throw std::invalid_argument("BCEWithLogitsLoss::forward: logits' last dimension (" + std::to_string(k) +
                                        ") must equal pos_weight size (" + std::to_string(pos_weight_.size()) +
                                        ")");
        }
        // l = w y softplus(-x) + (1-y) softplus(x);  dl/dx = (1-y) sigmoid(x) - w y sigmoid(-x).
        const std::vector<float> x = logits.to_host_vector();
        const std::vector<float> y = target.to_host_vector();
        const size_t n = x.size();
        const double inv_n = n == 0 ? 0.0 : 1.0 / static_cast<double>(n);
        weighted_grad_.assign(n, 0.0f);
        double total = 0.0;
        for (size_t i = 0; i < n; ++i) {
            const double xi = x[i];
            const double yi = y[i];
            const double w = pos_weight_[i % pos_weight_.size()];
            const double sp_neg = Softplus(-xi);
            const double sp_pos = Softplus(xi);
            total += w * yi * sp_neg + (1.0 - yi) * sp_pos;
            const double p = std::exp(-sp_neg);   // sigmoid(x)
            const double q1 = std::exp(-sp_pos);  // sigmoid(-x)
            weighted_grad_[i] = static_cast<float>(((1.0 - yi) * p - w * yi * q1) * inv_n);
        }
        return static_cast<float>(total * inv_n);
    }

    // Device-generic (GPU-native-kernels Mission 1b): per-element terms by the fused kernel,
    // then one reduction; only the scalar crosses to the host.
    const auto n = static_cast<size_t>(logits.numel());
    Tensor terms(logits.shape(), backend_, logits.device());
    backend_->bce_with_logits(logits.data(), target.data(), terms.data(), n);
    return backend_->sum(terms.data(), n) / static_cast<float>(logits.numel());
}

Tensor BCEWithLogitsLoss::backward() const {
    if (!has_forwarded_) {
        throw std::logic_error("BCEWithLogitsLoss::backward called before forward");
    }
    if (!pos_weight_.empty()) {
        return Tensor(last_logits_.shape(), backend_, weighted_grad_, last_logits_.device());
    }
    const int64_t n = last_logits_.numel();
    Tensor grad(last_logits_.shape(), backend_, last_logits_.device());
    backend_->bce_with_logits_grad(last_logits_.data(), last_target_.data(), grad.data(), static_cast<size_t>(n),
                                   1.0f / static_cast<float>(n));
    return grad;
}

void BCEWithLogitsLoss::set_pos_weight(std::vector<float> pos_weight) {
    for (float w : pos_weight) {
        if (!std::isfinite(w) || w <= 0.0f) {
            throw std::invalid_argument("BCEWithLogitsLoss::set_pos_weight: weights must be finite and > 0");
        }
    }
    pos_weight_ = std::move(pos_weight);
}

}  // namespace pulsatrix
