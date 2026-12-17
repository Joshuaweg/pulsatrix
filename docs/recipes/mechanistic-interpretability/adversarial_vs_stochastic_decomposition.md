# Recipe: Adversarial vs Stochastic Parameter Decomposition

**What you'll build:** two decompositions of the same small model, one trained with VPD's
adversarial masks and one with random masks only. Then you attack both, and prune one
prediction's circuit in each. This is the comparison behind VPD's main claim (Bushnaq et al.
2026): a decomposition trained only on random masks can look faithful and still fall apart
under the worst masks its causal importances allow.

CMake target: `adversarial_vs_stochastic_decomposition_recipe`
(`examples/recipes/adversarial_vs_stochastic_decomposition.cpp`).

Run it: `./build/adversarial_vs_stochastic_decomposition_recipe` (Windows:
`build\Release\adversarial_vs_stochastic_decomposition_recipe.exe`). It takes about 25 seconds
in a Release build. `--steps`, `--batch` and `--seed` change the run.

## Code

```cpp
DecompositionOptions o;
o.method = DecompositionMethod::VPD;
o.divergence = OutputDivergence::KlOnLogits;
o.stochastic_coefficient = 0.5f;   // the stochastic-only arm: 1.0
o.adversarial_coefficient = 0.5f;  // the stochastic-only arm: 0, no adversary
ParameterDecomposition d(model, {&c0, &c1}, &cpu, o);
for (int64_t step = 0; step < steps; ++step) {
    d.set_p(2.0f + (0.4f - 2.0f) * t);  // annealed from 2 to 0.4
    TrainDecomposition(d, NextBatch(), opt);
}

MaskedDivergences masked = d.masked_divergences(eval_x);
MaskAttackResult attack = d.attack(eval_x);              // 20 to 320 sign steps of 0.1

PruneOptions type1;                                  // must survive an adversary
PruneOptions type2 = type1;                          // its own masks only
type2.objective = CircuitObjective::CausalImportance;
type2.importance_coefficient = 1.0f;
Circuit c = d.prune_circuit(prompt, /*row=*/0, predict, type1);
CircuitScore s = d.score_circuit(prompt, 0, predict, c.importances);
```

Full source: [`examples/recipes/adversarial_vs_stochastic_decomposition.cpp`](https://github.com/Joshuaweg/pulsatrix/blob/master/examples/recipes/adversarial_vs_stochastic_decomposition.cpp).

## Expected output

```
Adversarial vs stochastic-only parameter decomposition
target: 8 sparse features -> 16 -> ReLU -> 6 logits; 24 subcomponents per layer; 3000 steps of 256

                                    VPD (adversarial)    stochastic only
active subcomponents per input                  14.15               10.2
KL, causal-importance masks                   0.03434            0.06808
KL, random masks                               0.0139            0.02935
KL, rounded masks                             0.02242            0.04449
KL, adversary 20 steps                        0.04266            0.08481
KL, adversary 40 steps                        0.04266            0.09245
KL, adversary 80 steps                        0.04266            0.09291
KL, adversary 160 steps                       0.04266            0.09291
KL, adversary 320 steps                       0.04266            0.09291

circuit for class 0 on one input (target model p = 0.536)
type 1 subcomponents                               11                 12
type 1 p, its masks                            0.7758             0.8007
type 1 p, random masks                         0.8538             0.8481
type 1 p, adversary 4 steps                     0.275               0.36
type 1 p, adversary 20 steps                   0.2845             0.3918
type 2 subcomponents                                2                  0
type 2 p, its masks                            0.1736             0.1667
type 2 p, random masks                         0.3586             0.2702
type 2 p, adversary 4 steps                  0.005052           0.003594
type 2 p, adversary 20 steps                 0.005048           0.004644
```

The generator is the recipe's own, so the numbers should match on every platform up to
floating-point differences.

## What's happening

**The two arms differ only in the adversary.** Both use VPD's routing and Δ masks. The VPD arm
adds reconstruction under persistent adversarial masks (PGD), which must hold up as the masks
move to hurt the output. The stochastic-only arm sets that loss to 0 and doubles the random-mask
loss, so the total reconstruction weight is the same.

**The attack** starts fresh sources, one per subcomponent shared by all 512 inputs, and moves
each by ±0.1 per step to raise the KL. On this small model it stops gaining by 80 steps: at
0.1 a step, a source can cross from 0 to 1 in ten steps. The stochastic-only arm's own explanation (`ci`) is twice as far from
the target, and the attack raises its KL by 36% against 24% for VPD.

**This model is too small to show the paper's gap.** The adversary here can only move
between the causal-importance explanation and the full weights, and both are close to the
target. The gap opens on a language model, where many subcomponents can be combined in harmful
ways. A run of the same comparison on a 2-layer, 2.6M-parameter language model, with Goodfire's
reference code, gave:

| | VPD | Stochastic only | Stochastic only, importance 1e-4 |
|---|---|---|---|
| Active subcomponents per token | 658 | 331 | 561 |
| KL, causal-importance masks | 0.53 | 7.65 | 4.22 |
| KL, random masks | 0.34 | 0.43 | 0.32 |
| KL, adversary 20 steps | 1.00 | 35.8 | 42.4 |
| KL, adversary 320 steps | 3.48 | 37.7 | 44.6 |

The first two arms used an importance coefficient of 2e-4, and VPD ended up with twice as many
active subcomponents. Halving the stochastic-only arm's coefficient to 1e-4 brought it to 561, close
to VPD, and it did better on random masks, the one thing it trains on. Under attack it did worse, not
better. So VPD's robustness isn't a side effect of keeping more subcomponents. Each arm had one seed,
and the third is still about 15% sparser than VPD.

**The circuits.** Type 1 circuits are bigger, and their own masks overshoot the target model's
probability (0.78 against 0.54), as they did in the language-model run. A 4-step adversary
takes both arms' type 1 circuits below the target model, to 0.28 and 0.36. The paper's type 1 circuits
survive; on this small model and in that language-model run, they don't. Type 2 circuits
collapse to almost nothing, as the paper reports.

See also: [Parameter decomposition](../../mechanistic-interpretability/parameter-decomposition.md#testing-a-decomposition-maskings-and-the-attack).

## References

- Bushnaq et al., "Interpreting Language Model Parameters", Goodfire, 2026
  (goodfire.ai/research/interpreting-lm-parameters).
- Goodfire's reference code: github.com/goodfire-ai/param-decomp (`nano_param_decomp/run.py`).
