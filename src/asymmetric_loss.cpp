#include "pulsatrix/asymmetric_loss.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

#include "pulsatrix/assert.hpp"

namespace pulsatrix {
namespace {

// log(1 + exp(z)), never exponentiating a positive number.
double Softplus(double z) { return std::max(z, 0.0) + std::log1p(std::exp(-std::abs(z))); }

// sigmoid(z) in the branch-stable form BCEWithLogitsLoss uses.
double Sigmoid(double z) {
    if (z >= 0.0) {
        return 1.0 / (1.0 + std::exp(-z));
    }
    const double e = std::exp(z);
    return e / (1.0 + e);
}

}  // namespace

AsymmetricLoss::AsymmetricLoss(DeviceBackend* backend, AsymmetricLossOptions options)
    : backend_(backend), options_(options), last_logits_(Shape({0}), backend) {
    if (!std::isfinite(options_.gamma_pos) || options_.gamma_pos < 0.0f || !std::isfinite(options_.gamma_neg) ||
        options_.gamma_neg < 0.0f) {
        throw std::invalid_argument("AsymmetricLoss: gamma_pos and gamma_neg must be finite and >= 0");
    }
    if (!std::isfinite(options_.clip) || options_.clip < 0.0f || options_.clip >= 1.0f) {
        throw std::invalid_argument("AsymmetricLoss: clip must be in [0, 1)");
    }
}

float AsymmetricLoss::forward(const Tensor& logits, const Tensor& target) {
    require_device(logits, backend_->device(), "AsymmetricLoss::forward");
    require_device(target, backend_->device(), "AsymmetricLoss::forward");
    if (!(logits.shape() == target.shape())) {
        throw std::invalid_argument("AsymmetricLoss::forward: logits and target must have the same shape");
    }
    if (logits.device() != target.device()) {
        throw std::invalid_argument("AsymmetricLoss::forward: logits and target must be on the same device");
    }
    const std::vector<float> x = logits.to_host_vector();
    const std::vector<float> y = target.to_host_vector();
    const size_t n = x.size();
    const double gp = options_.gamma_pos;
    const double gn = options_.gamma_neg;
    const double clip = options_.clip;
    const double inv_n = n == 0 ? 0.0 : 1.0 / static_cast<double>(n);

    last_grad_.assign(n, 0.0f);
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double xi = x[i];
        const double yi = y[i];
        const double p = Sigmoid(xi);
        const double q1 = Sigmoid(-xi);  // 1 - p without cancellation
        const double log_p = -Softplus(-xi);

        // Positive term: -(1-p)^gp log p; d/dx = gp p (1-p)^gp log p - (1-p)^(gp+1).
        const double w_pos = std::pow(q1, gp);
        const double loss_pos = -w_pos * log_p;
        double grad_pos = -w_pos * q1;
        if (gp != 0.0) {
            grad_pos += gp * p * w_pos * log_p;
        }

        // Negative term on q = max(p - clip, 0): -q^gn log(1-q);
        // d/dx = p(1-p) [ q^gn / (1-q) - gn q^(gn-1) log(1-q) ].
        double loss_neg = 0.0;
        double grad_neg = 0.0;
        const double q = clip > 0.0 ? std::max(p - clip, 0.0) : p;
        if (q > 0.0) {
            const double log_1mq = clip > 0.0 ? std::log1p(-q) : -Softplus(xi);
            const double w_neg = std::pow(q, gn);
            loss_neg = -w_neg * log_1mq;
            // p(1-p)/(1-q): equals p when clip == 0; 1-q = q1 + clip >= clip otherwise.
            const double ratio = clip > 0.0 ? p * q1 / (q1 + clip) : p;
            grad_neg = w_neg * ratio;
            if (gn != 0.0) {
                grad_neg -= gn * w_neg * (log_1mq / q) * p * q1;
            }
        }

        total += yi * loss_pos + (1.0 - yi) * loss_neg;
        last_grad_[i] = static_cast<float>((yi * grad_pos + (1.0 - yi) * grad_neg) * inv_n);
    }
    last_logits_ = logits;
    has_forwarded_ = true;
    return static_cast<float>(total * inv_n);
}

Tensor AsymmetricLoss::backward() const {
    if (!has_forwarded_) {
        throw std::logic_error("AsymmetricLoss::backward called before forward");
    }
    return Tensor(last_logits_.shape(), backend_, last_grad_, last_logits_.device());
}

}  // namespace pulsatrix
