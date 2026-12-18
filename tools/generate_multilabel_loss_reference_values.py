"""Offline, one-time reference-value generator for tests/multilabel_loss_test.cpp:
BCEWithLogitsLoss with pos_weight, and AsymmetricLoss, checked against PyTorch in float64.

Not run by CTest/CI. Run it with torch installed (CPU build is enough) and transcribe the printed
values into tests/multilabel_loss_test.cpp:

    python3 tools/generate_multilabel_loss_reference_values.py

Versions the committed values were generated with: Python 3.12, torch 2.16.0+cpu.

- pos_weight: torch.nn.functional.binary_cross_entropy_with_logits(x, y, pos_weight=w), mean
  reduction. Gradient by torch.autograd.
- AsymmetricLoss: the per-element form of Ridnik et al. (ICCV 2021, arXiv 2009.14119), written
  from the paper rather than copied from the authors' repository:
      p = sigmoid(x); p_m = max(p - clip, 0)
      loss = -[ y (1-p)^gamma_pos log p + (1-y) p_m^gamma_neg log(1 - p_m) ]
  mean over all elements (the authors' code returns the sum; pulsatrix uses the mean, like
  BCEWithLogitsLoss). Gradient by torch.autograd through the focusing weights (not detached).

The logits are float32(3 sin(0.9 k + 0.2)) and the targets 1 where (k * 7) % 5 < 2, k the flat index.
"""
import math

import torch


def inputs(n, k):
    idx = torch.arange(n * k, dtype=torch.float64)
    x = torch.sin(0.9 * idx + 0.2).mul(3).float().double().reshape(n, k)
    y = (((idx * 7) % 5) < 2).double().reshape(n, k)
    return x, y


def asl(x, y, gamma_pos, gamma_neg, clip):
    p = torch.sigmoid(x)
    log_p = torch.nn.functional.logsigmoid(x)
    p_m = (p - clip).clamp(min=0) if clip > 0 else p
    log_1m = torch.log1p(-p_m) if clip > 0 else torch.nn.functional.logsigmoid(-x)
    pos = (1 - p).pow(gamma_pos) * log_p
    neg = p_m.pow(gamma_neg) * log_1m
    return -(y * pos + (1 - y) * neg).mean()


def emit(name, x, y, fn, extra):
    x = x.clone().requires_grad_(True)
    loss = fn(x)
    loss.backward()
    print(f"// {name}: shape {tuple(x.shape)}, {extra}")
    print(f"const double k{name}Loss = {loss.item():.10f};")
    print(f"const std::vector<double> k{name}Grad = {{" +
          ", ".join(f"{v:.10f}" for v in x.grad.reshape(-1).tolist()) + "};")


def main():
    x, y = inputs(3, 4)
    print("// inputs: logits", ", ".join(f"{v:.8f}f" for v in x.reshape(-1).tolist()))
    print("// inputs: targets", ", ".join(f"{v:.0f}" for v in y.reshape(-1).tolist()))
    w = torch.tensor([1.0, 2.5, 0.5, 10.0], dtype=torch.float64)
    emit("PosWeight", x, y,
         lambda t: torch.nn.functional.binary_cross_entropy_with_logits(t, y, pos_weight=w),
         "pos_weight 1, 2.5, 0.5, 10")
    for name, gp, gn, clip in [("AslDefault", 0.0, 4.0, 0.05), ("AslGammas", 1.0, 2.0, 0.0),
                               ("AslPlainBce", 0.0, 0.0, 0.0), ("AslHalfGamma", 0.5, 0.5, 0.1)]:
        emit(name, x, y, lambda t: asl(t, y, gp, gn, clip), f"gamma_pos {gp}, gamma_neg {gn}, clip {clip}")
    # Soft targets (readme §2.1 position weighting): y in (0, 1).
    ys = torch.tensor([0.25, 0.5, 0.75, 1.0] * 3, dtype=torch.float64).reshape(3, 4)
    print("// soft targets: 0.25, 0.5, 0.75, 1 repeated")
    emit("AslSoft", x, ys, lambda t: asl(t, ys, 0.0, 4.0, 0.05), "soft targets, gamma_neg 4, clip 0.05")
    emit("PosWeightSoft", x, ys,
         lambda t: torch.nn.functional.binary_cross_entropy_with_logits(t, ys, pos_weight=w),
         "soft targets, pos_weight 1, 2.5, 0.5, 10")
    assert math.isfinite(asl(x, y, 0, 4, 0.05).item())


if __name__ == "__main__":
    main()
