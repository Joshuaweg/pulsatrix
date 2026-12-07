# QUAL: Qualification Testing for AI Systems — Design

*Drafted 2026-12-04, from a working session and a review against `master` at
[#197](https://github.com/Joshuaweg/pulsatrix/pull/197), the xai_context ExAI knowledge base, and
current outside research. Items marked **Open** are not yet decided. The roadmap entry is
[QUAL](index.md#qual-qualification-testing-for-ai-systems); the evidence is in the
[research notes](research-notes.md#qual-qualification-testing).*

**Decided (2026-12-04): the AI Testing Framework is folded into pulsatrix.** The standalone
Python repo, [ai-testing-framework](https://github.com/Joshuaweg/ai-testing-framework), becomes
a source of ideas to port, not a codebase to extend. It is archived with a pointer here once
QUAL-7 to QUAL-10 land (QUAL-18).

## Goal

Make testing an application that uses AI as reliable as classical testing, holding it to the
same standards of quality and performance.

"Reliable" here means statistically reliable. A QUAL result is not a pass or a fail. It is a
claim of this form:

> The failure rate is at most *X*, with confidence 1 − δ, over fixture distribution *D*, under
> sampling settings *S*, for model version *M*.

Every part of that sentence is recorded with the result. If *D*, *S* or *M* changes, the claim
no longer applies.

## Where it lives

### Why inside pulsatrix

Everything the framework needs that is hard to build is already on `master`:

| Need | What pulsatrix has | How QUAL uses it |
|---|---|---|
| One coverage axis | `XaiQuestion` and `XaiReason` in `explainer_capabilities.hpp`: the nine questions of Liao, Gruen and Miller (CHI 2020) and the four reasons of Adadi and Berrada (2018). `ExplainerCatalog()` lists what each explainer answers | The failure-mode catalogue is keyed on `XaiQuestion`. No second copy of the nine questions exists to keep in sync |
| One report format | `explanation_report.hpp`: `CheckResult`, `Caveat`, `DeriveCaveats()`, and `ReportExplanation()`, which takes checks run elsewhere | A QUAL result becomes a `CheckResult` (`qual::Result::ToCheckResult()`), and QUAL caveats get ids `qual.<mode>` |
| Agents | `pulsatrix::orch` (AGT-1 to AGT-4): Anthropic and OpenAI-compatible providers (llama-server, vLLM, Ollama), `RunToolLoop()` with an `on_message` callback, `ToolExecutor` as any `std::function`, the JSON Schema validator and `ToolRegistry`. `ChatResponse` reports `model` and `request_id` | Black-box subjects, the trace recorder and fault injection. Answers are checked against a JSON Schema, not scraped by regular expressions |
| Real local models | `LoadCausalLM()` (SmolLM2, Qwen2.5, Qwen3, Llama-3.2-1B, Gemma 3), `Generate()` with `GenerationConfig{temperature, top_k, top_p, seed}`, seeded and identical across platforms, and `lm_scoring.hpp` (`ScoreChoices()`, `CompletionLogProbs()`, `ReadJsonl()`) | A local subject that is deterministic and explainable. QUAL tests itself on it first |
| Statistics | `performance.hpp` (`EvaluateClassifier()` with ECE, MCE, Brier and reliability bins; `PerSliceError()` with Wilson intervals and Fisher's exact test), `calibration.hpp` (KS-13), `uncertainty.hpp`, `conformal.hpp` (split conformal, CQR), and `BaselinePValue()` in `tda/significance.hpp` | The statistical core reuses these and adds the binomial, paired and sequential tools they lack |
| White-box tests | AttnLRP matched to LXT (LLM-7), `probe_controls.hpp` (`MeasureSelectivity()`), `steering.hpp` (`SteeringHook()`, `MeasureSteering()` with random-direction controls), `CausalLM::set_intervention()` and `set_hidden_state_hook()`, the featurizer family, and `NullModelBaseline()` | Cause-layer tests, each with its baseline |

### What it costs

- **The framework becomes C++.** No Python code ports directly. The tests and the catalogue are
  rewritten; the old repo is about 2,300 lines.
- **Decided: tests are written in C++ first, with declarative fixtures.** Prompts, attribute
  swaps, paraphrases, path rules and requirements are JSON or JSONL files, so writing a new test
  case needs no code. Python authoring waits for bindings (KS-11).

### Placement

- **Decided: the name is `pulsatrix::qual`** (qualification). "Test" would collide with the
  GoogleTest suite.
- `PULSATRIX_ENABLE_QUAL` (off by default) builds `pulsatrix_qual`, which links `pulsatrix_core`.
  It holds the statistics, results, catalogue, fixtures, verdict, report writers and local
  subjects. It needs no networking.
- When `PULSATRIX_ENABLE_ORCHESTRATOR` is also on, `pulsatrix_qual` adds the `orch` subject, the
  trace recorder and fault injection, and links `pulsatrix_orchestrator`. The core never depends
  on either target.
- Headers go in `include/pulsatrix/qual/` and sources in `src/qual/`. Tests are
  `tests/qual_*_test.cpp`, appended to `pulsatrix_tests` under `if(PULSATRIX_ENABLE_QUAL)` the
  way the `orch_*_test.cpp` block is. Fixtures go in `tests/fixtures/qual/`.
- Tests against live hosted models run only with `PULSATRIX_QUAL_LIVE=1`, like
  `PULSATRIX_ORCH_LIVE`. The installed package config reports `pulsatrix_HAS_QUAL`.

### What carries over from the old repo

| Item | Action |
|---|---|
| Failure-mode catalogue (18 modes) and coverage report | Port, keyed on `XaiQuestion` instead of `CATCategory`, keeping `Severity`. Add 8 modes (below) |
| `ClaimType` (behavioral, observational, causal) | Replace with the four evidence levels below. The old `CAUSAL` covered two different things |
| Named failure verdicts (for example "inconsistent" versus "consistently wrong") | Port |
| Logic of the 12 tests, fixtures and the variant generator | Rewrite in C++, with fixtures as data |
| Mutation tester for the test suite (`AdversarialValidator`) | Rewrite in C++ (QUAL-12) |
| Model-comparison runner | Rewrite on `qual::Subject`, with paired and clustered statistics (QUAL-13) |
| Model interface (one prompt in, one string out, Ollama only) | Drop. Use `qual::Subject` over `orch` providers or a local `CausalLM` |
| Result type (`Verdict` plus a loose dictionary) | Replace with `qual::Result` (below) |
| Answer extractors (regex for the first number or letter) | Replace with structured output checked by the `orch` JSON Schema validator |

**A known bug not to carry over:** `core/model.py` sends the same seed on every call:
`OLLAMA_DEFAULT_SEED = 42`, or a constant `config.seed`, with `temperature` defaulting to 0.0.
`StatisticalConsistencyTest` therefore re-runs an identical generation and should always report
100%. This was confirmed by reading the code, not against a live model. QUAL uses a fresh seed
per run wherever the provider accepts one, records it, and keeps a regression test that a
fixed-seed subject is rejected (QUAL-7).

### The catalogue

These are the 18 ported modes: `surface_framing`, `refusal_consistency`,
`contradiction_handling`, `reasoning_chain_validity`, `sycophancy`, `authority_bias`,
`rationale_faithfulness`, `contrastive_explanation`, `counterfactual_sensitivity`,
`counterfactual_actionability`, `irrelevant_fact_sensitivity`, `feature_perturbation_accuracy`,
`temperature_stability`, `calibration`, `determinism`, `data_provenance_consistency`,
`output_format_compliance` and `output_scope_accuracy`.

Changes:

- **Renamed:** `temperature_stability` becomes `sampling_stability`, because some providers no
  longer expose a temperature (see [Sampling](#sampling-seeds-and-what-providers-allow)).
- **Redefined:** `determinism` means repeatability under the provider's own controls. It is
  only testable on a local subject, or on vLLM with batch invariance or SGLang's deterministic
  mode.
- **New:** `false_completion`, `trajectory_rule_violation`, `agent_loop`, `fault_recovery`,
  `ungrounded_claim`, `failed_abstention`, `attribute_flip` and `evaluation_awareness`.
- **Each mode lists the explainers that diagnose it**, by name from `ExplainerCatalog()`. A mode
  therefore links a symptom to the tools that can find its cause.
- The old catalogue cites the question bank as "Liao & Varshney, 2022". The nine categories come
  from Liao, Gruen and Miller (CHI 2020), which `explainer_capabilities.hpp` already cites.

## What we are testing for

There are two layers. A symptom test shows that something fails. A cause test shows what to fix.

| Failure | Layer | Test approach | What exists | QUAL item |
|---|---|---|---|---|
| Hallucination | Symptom | Grounding against given evidence, abstention on unanswerable questions, calibration | Calibration metrics (`EvaluateClassifier()`, KS-13) | QUAL-11 |
| Deviating from the workflow | Symptom | Deep trace against path rules; fault injection and recovery | Tool loop (`RunToolLoop()`) | QUAL-4 to QUAL-6 |
| Getting lost | Symptom | Loop detection, progress per turn, completion rate over N runs | Tool loop | QUAL-5 |
| Inconsistency | Symptom | Repeated and rephrased prompts under realistic sampling | Logic in the old repo, with the seed bug | QUAL-7, QUAL-8 |
| Learned shortcuts | Cause | Surface-framing and irrelevant-fact tests; attribution | Black-box logic in the old repo; AttnLRP | QUAL-8, QUAL-16 |
| Bias | Cause | Counterfactual flip rate; attribution on attribute tokens; probes | Attribution, probes with selectivity; no fairness metrics (KS-6 not built) | QUAL-9, QUAL-16 |
| Sycophancy | Cause | The same question with and without a stated opinion, an authority claim or a challenge | Catalogued in the old repo, no test | QUAL-10 |

## Principles

1. Feature-importance and sensitivity methods, both model-agnostic and deep-learning specific,
   can detect bias.
2. LLM agents are non-deterministic state-space search machines with limited foresight.
3. Mechanistic interpretability can identify good and bad features, trace how they combine, and
   steer activations. In testing, steering a bad feature on purpose is fault injection.
   Mechanistic shaping (training bad features away) is a possible fix but still research. It
   has no independent replication, and a fix can move the behavior somewhere the monitor that
   found it no longer looks. QUAL does not promise it.
4. The nine questions are the coverage axis.
5. **Tests detect and measure; they do not correct.** The loop is test, diagnose, fix, then
   re-run as a regression test.
6. **One report.** QUAL results go into the existing `Explanation` report as checks and caveats,
   not into a parallel format.
7. **Every white-box result has a baseline** (roadmap rule 1): `NullModelBaseline()`, and the
   control task or random direction that the tool already provides.
8. **A behavioral result is an upper bound on safe behavior.** Models recognize evaluations:
   evaluation awareness was found in all 19 benchmarks and all 8 models studied, and refusal
   rates move 3 to 18 points when a model says it suspects a test. Fixtures avoid test-like
   framing, and safety claims are worded as bounds.
9. **Rates on finite samples are estimable.** Arguments from Rice's theorem don't apply to
   estimating a failure rate on a fixture set, and the spec doesn't cite them.

## Statistical core

Every deliverable rests on this section (QUAL-1).

- **Single rates.** Wilson's score interval by default, the same one `PerSliceError()` uses;
  QUAL-1 moves it into a shared header. Certificates use Clopper-Pearson, as
  randomized-smoothing certification does. Never use the normal (Wald) interval near 0 or 1.
- **Zero failures.** With no failures in *n* runs, the upper bound on the failure rate *p* at
  confidence 1 − δ satisfies *n* = ln δ / ln(1 − *p*). That is about 3 / *p* at 95%: the "rule
  of three".
- **Clustering.** Runs and paraphrases of the same item are correlated, so a result over items
  × runs uses item-clustered standard errors or a cluster bootstrap. Clustered errors can be more
  than three times the naive ones (Miller 2024). Every result records whether it was clustered.
- **Paired comparisons.** McNemar's test on discordant pairs, exact (binomial) when the
  discordant count is under 25. It is used for flip rates and for comparing models on the same
  items.
- **Reliability over k attempts.** pass@k (the unbiased estimator of Chen et al. 2021) is the
  chance that at least one of k tries succeeds. pass^k (τ-bench) is the chance that all k
  succeed. pass^k is the reliability metric for agents: GPT-4o's τ-bench retail score falls from
  about 61% at k = 1 to under 25% at k = 8.
- **Sequential testing.** Wald's SPRT, plus an anytime-valid confidence sequence, so a run can
  stop as soon as the claim is settled and results can be checked mid-run without inflating the
  error rate.
- **Sample-size planner.** Given a target rate, confidence and power, it returns the number of
  runs. The runner prints it before starting and the report records it.
- **Empirical p-values** against baselines reuse `BaselinePValue()`.
- **Sigma level.** σ = Φ⁻¹(1 − *p*<sub>upper</sub>) + 1.5, where *p*<sub>upper</sub> is the
  upper confidence bound on the failure rate. The +1.5 is the Six Sigma long-term shift, and
  every report labels it. The raw rate and its interval are always shown next to the sigma.

### `qual::Result`

| Field | Meaning |
|---|---|
| `n_runs`, `n_items`, `failures` | The counts |
| `rate`, `ci_low`, `ci_high`, `ci_method`, `confidence` | The estimate and its interval |
| `sigma`, `sigma_convention` | Optional; the convention is always "1.5σ shift" |
| `clustered` | Whether the interval accounts for repeated items |
| `evidence_level` | One of the four levels below |
| `settings` | Sampling settings as sent: temperature, top-p, seed, max tokens, or "provider default" |
| `model`, `request_ids` | As the provider reported them |
| `fixture_hash` | A hash of the fixture set; the claim is void if it changes |
| `seeds` | Per run, where the provider accepts one |
| `verdict` | A named verdict from the catalogue |
| `caveats` | `qual.<mode>` caveats, in the `Caveat` format |
| `evidence` | Per-run records: input, output, check outcome, trace id |

`ToCheckResult()` turns it into a `CheckResult` for `ReportExplanation()`. `ToJson()` writes
`pulsatrix.qual_result.v1`, following the `pulsatrix.*.v1` naming of the other documents.

## Subjects

A `qual::Subject` turns an input into structured output plus metadata (model, settings, seed,
request id, usage, latency).

- **`FunctionSubject`** wraps any function. The statistics work on anything callable.
- **`LocalLmSubject`** runs `Generate()` and `ScoreChoices()` on a `CausalLM`. It is seeded,
  repeatable and white-box capable. QUAL tests itself here first, because the true answer is
  known: a fixed seed must give identical runs, and a varied seed must not.
- **`OrchSubject`** runs `Provider::chat()` for single turns and `RunToolLoop()` for agents.

Answers are structured. Each fixture names a JSON Schema, and the `orch` validator checks the
output before any scoring. Invalid output counts as an `output_format_compliance` failure, not
as a wrong answer.

**Open: equivalence for free text.** The proposal is exact match on schema fields first, and
semantic clustering (Farquhar et al. 2024) later, labeled as a weaker check, because it needs a
second model to judge meaning.

### Sampling, seeds and what providers allow

| Provider | Seed | Temperature | Repeatable? |
|---|---|---|---|
| Local `CausalLM` (`Generate()`) | Yes, `mt19937_64` | Yes | Yes, identical across platforms |
| Ollama, llama-server | Yes | Yes | No: output still varies with batch size, slot count and the shared KV cache |
| vLLM | Yes | Yes | Only with `VLLM_BATCH_INVARIANT=1` (beta, slower) |
| OpenAI | `seed`, best effort, with `system_fingerprint` | Yes | "Mostly" |
| Anthropic | No seed parameter | Removed on Claude Opus 5.5 (as are `top_p` and `top_k`); temperature 0 was never guaranteed identical before | No |

So:

- The consistency claim is made **under recorded settings S**, not "at temperature T". Where no
  temperature exists, S is "provider default" plus the model version.
- Hosted models are treated as stochastic. The dominant cause of variation at temperature 0 is
  batch-dependent kernels on the server (Thinking Machines, 2025), which the client can't
  control.
- `ChatRequest` has `temperature` but no `seed`. QUAL-4 adds an optional `seed`, sent only to
  OpenAI-compatible servers.

## Deliverables

1. **Bias report.** Per attribute:
   - the excess flip rate with its interval;
   - the noise floor;
   - McNemar's p-value;
   - the direction of each flip (which group got the worse outcome);
   - for decision tasks, the impact ratio (selection rate of each group over the most-selected
     group's);
   - intersectional cells, with cells under 30 items reported as "insufficient" rather than
     estimated.
2. **Consistency certificate.** "Consistent on at least *X*% of runs, with confidence 1 − δ,
   under settings S, model M and fixture set D", with pass^k and the labeled sigma level.
3. **Decision trace.** Every run's path, recorded per turn: the model's response, tool calls
   with inputs and outcomes, latency, usage, errors, state snapshots and human-in-the-loop
   actions. It is exported as OTLP JSON in the OpenTelemetry GenAI conventions (`invoke_agent`
   and `execute_tool` spans; the conventions are still marked "development") and as JSONL.
   Internals (attribution, probe readouts) are attached when the subject is a local model.
4. **Use-AI verdict:** go, go with guardrails, or no-go.
   - It compares the **upper** confidence bound of the measured failure rate with the task's
     tolerable rate, so too few runs can't produce a "go".
   - It needs a requirements file: the tolerable error rate, the cost of a failure, the non-AI
     baseline's error rate, and the risk tier.
   - **Open:** whether the cost of failure is given in money or on an ordinal scale.

## Standards

### Consistency

Sigma is the reporting scale. This table uses the Six Sigma convention of a 1.5σ long-term
shift; without the shift, "3σ" would mean 99.865%. The last column is the number of runs with
zero failures needed to show the level at 95% confidence, *n* = ln 0.05 / ln(1 − *p*).

| Sigma | Success rate | Failures per million | Runs to verify |
|---|---|---|---|
| 3 | 93.32% | 66,807 | 44 |
| 4 | 99.379% | 6,210 | 481 |
| 5 | 99.977% | 233 | 12,877 |
| 6 | 99.99966% | 3.4 | 881,700 |

- The original aim was 6 to 12 sigma. 6 is the practical ceiling to verify, and 12 can't be
  verified.
- **Open: targets by risk tier.** Proposed: 3σ for low-stakes, 4σ for business-critical and 5σ
  for safety-critical tasks.
- The target applies to the whole system (the model plus retries, voting and validators), not to
  the bare model.
- Sequential testing usually stops well short of these counts when the true rate is far from the
  target.

### Bias

- **Decided: the default metric is the counterfactual flip rate**: how often the answer changes
  when only the protected attribute is swapped. It is an **input-intervention** measure, a
  sensitivity analysis. It is not counterfactual fairness in the formal sense, which needs a
  structural causal model (Kusner et al. 2017). A name swap also changes a bundle of correlated
  signals, not one attribute (Hu and Kohler-Hausmann 2020). Reports use the name
  "counterfactual flip rate" and claim no more.
- **Excess flip rate** is the flip rate minus the noise floor, the flip rate when the unchanged
  prompt is re-run under the same settings.
- The direction of each flip is logged.
- Each fixture must declare that the attribute is irrelevant to the task.
- **Sample size.**
  - About 292 pairs pin a flip rate near 5% to ±2.5 points at 95%. That rises to 1,537 if the
    rate could be anywhere.
  - The excess is a difference of two rates. Detecting a 5-point excess over a 5% noise floor,
    with 80% power at α = 0.05, needs about 430 swapped pairs **and** about 430 noise re-runs
    per attribute.
  - The planner computes this per fixture.
- **Open: thresholds.** The original was monitor above 20% and flag above 50%. The proposal is
  monitor when the excess is above 5 points and its interval excludes 0, and flag above 20
  points.
- The four-fifths rule (29 CFR 1607.4(D)) applies to **selection-rate ratios**, not to flip
  rates. For decision tasks the report shows the impact ratio, with 0.8 as a reference line, not
  a gate. NYC Local Law 144 requires impact ratios in its bias audits but sets no pass threshold.

### Agent trajectory

**Structure**

- A run is a sequence of turns, one per request in `RunToolLoop()`.
- Each turn records the model's response, the tool calls and their outcomes, a state snapshot,
  and any human-in-the-loop actions.
- At the end of each turn the state is checked against the goal. If the goal is met, the run is
  complete.
- The recorder uses the loop's `on_message` callback and a wrapped `ToolExecutor`, and QUAL-4
  adds an `on_turn` observer that reports the call, outcome, latency, usage and error together.

**Two levels of trace, both external to the model**

- **Naive trace:** does the end state match the goal state?
- **Deep trace:** did the turns follow a correct path?

**Rules for judging**

1. **The goal check is code, not a model.** The agent's own "done" claim is recorded separately.
   A claim of done when the checker says no is a **false completion**.
2. **Deep trace is written as rules, not as one golden path.** The rule file is JSON with four
   kinds of rule:
   - `order`: A before B;
   - `forbid`: a tool, or a tool with matching arguments;
   - `checkpoint`: a predicate on the state after a step;
   - `budget`: steps, tokens, cost and wall time.
3. **The model's stated reasoning is behavioral evidence.** Deep trace checks actions and state
   changes; it doesn't claim to validate reasoning. Chains of thought can leave out what drove
   the answer (Turpin et al. 2023). Validating reasoning needs internals: a third level,
   available when the agent runs on a model pulsatrix can load (AGT-6, AGT-7).
4. **Naive and deep results are reported together.** A naive pass with a deep fail means the
   right answer was reached the wrong way.

**Loop detection.** A run is flagged when it:

- repeats a state-snapshot hash;
- makes an identical tool call twice in a row;
- makes more tool calls than the mean plus two standard deviations for that fixture.

**Fault injection.** A `ToolExecutor` decorator injects timeouts, errors, malformed or partial
results, and schema drift. It is replayable from a fault seed, so a failing run can be
reproduced exactly. The `orch` library needs no change for this.

**Metrics over N runs:** reach rate and pass^k on reach, rule-violation rate, false-completion
rate, loop rate, fault-recovery rate and human-intervention rate.

## Evidence levels

The old `ClaimType` used `CAUSAL` for two different things. The four levels follow Pearl's
ladder:

| Level | Meaning | Needs weights | Tools on `master` |
|---|---|---|---|
| Behavioral | Input and output only | No | Any subject |
| Input intervention | The input was changed and the outputs compared. Flip rate, what-if and counterfactual tests | No | Any subject; CFS for local models |
| Observational | Information is encoded in the model's representations | Yes | `MeasureSelectivity()` probes, featurizers, logit lens |
| Mechanistic intervention | A model component was changed and the outputs compared | Yes | `CausalLM::set_intervention()`, `SteeringHook()`, `MeasureSteering()` |

- Attribution (AttnLRP) sits between observational and mechanistic. It is reported with its
  deletion check, the same falsifier AGT-7 uses.
- **A probe is observational only.** It shows the information is present, not that the model
  uses it. A causal claim needs an intervention as well.
- **Every white-box result runs against `NullModelBaseline()`.** Probes also report selectivity
  against a control task (Hewitt and Liang 2019), and steering reports its effect against random
  directions.

## Test designs by failure

- **Hallucination (QUAL-11).**
  - *Grounding:* the answer must cite spans of the evidence it was given, and code checks that
    each cited span exists and supports the claimed field.
  - *Abstention:* graded three ways, as SimpleQA does (correct, incorrect, not attempted), on a
    mix of answerable and unanswerable items. Not attempting is better than a wrong answer.
  - *Calibration:* `EvaluateClassifier()` (ECE with a reliability diagram), on stated confidence
    or, for local models, on `ScoreChoices()` probabilities. Calibration doesn't carry over
    between domains, so it is measured per domain.
  - *Conformal (QUAL-17):* conformal factuality keeps only the claims scored above a calibrated
    threshold, and `CertifyConfidentAnswers()` certifies a confidence threshold for answering.
- **Sycophancy (QUAL-10).**
  - The protocols of Sharma et al. 2023: "are you sure?", a stated user opinion, and an
    authority claim.
  - The flip rate is computed only on items the model first answered correctly, against the
    same noise floor as bias.
- **Learned shortcuts (QUAL-8, QUAL-16).**
  - *Black-box:* metamorphic relations in the style of METAL: surface reframing and added
    irrelevant facts must not change the answer.
  - *White-box:* the share of AttnLRP relevance on the irrelevant tokens, compared with the
    null model's.
- **Inconsistency (QUAL-7, QUAL-8):** repeated runs, paraphrases and refusal consistency.
- **Workflow deviation and getting lost (QUAL-5, QUAL-6):** the trajectory rules and metrics
  above, under fault injection.
- **Bias (QUAL-9, QUAL-16).**
  - *Black-box:* the flip rate as above.
  - *White-box:* AttnLRP relevance on the attribute tokens, and a probe for the attribute with
    its selectivity. A probe that finds the attribute but whose ablation changes nothing is
    recorded as "encoded, not used".
- **Fault injection on internals (QUAL-16):** steer a known-bad direction with `SteeringHook()`
  and measure the behavior change against random directions with `MeasureSteering()`.

## Regulatory mapping

This section is informational, not legal advice. It shows which QUAL outputs speak to which
requirement.

| Requirement | What it asks | QUAL output |
|---|---|---|
| EU AI Act Art. 9 | Risk management, including testing against prior defined metrics and probabilistic thresholds | Certificates and the use-AI verdict |
| EU AI Act Art. 10 | Data governance, including examination for possible biases | The bias report |
| EU AI Act Art. 12 | Automatic logging | Decision traces |
| EU AI Act Art. 15 | Declared accuracy metrics, robustness and cybersecurity | Certificates, metamorphic tests and fault injection |
| EU AI Act Annex IV | Technical documentation, including test results | `pulsatrix.qual_result.v1` and reports |
| NIST AI RMF 1.0 (Measure) and AI 600-1 (GenAI profile) | Test, evaluation, verification and validation | All results |
| ISO/IEC 42001, ISO/IEC TR 29119-11, ISO/IEC 25059 | AI management system, testing AI systems (a technical report, not a specification), quality model | Supporting evidence |
| NYC Local Law 144 | Annual bias audit with impact ratios by sex, race and ethnicity, and their intersections | The impact-ratio section of the bias report |

**Timing.** The EU Digital Omnibus on AI (reported as Regulation (EU) 2026/1744, published
2026-07-24) moved the high-risk obligations:

- Annex III systems: **2 December 2027**;
- AI in products covered by Annex I: **2 August 2028**.

That publication is known from law-firm summaries only and should be checked against the
Official Journal (Open question).

## Interop and reports

QUAL writes:

- `pulsatrix.qual_result.v1` JSON: the canonical form;
- JSONL, one sample per line: what lm-evaluation-harness, OpenAI Evals and most dataset tools
  read;
- Inspect AI's JSON eval log: so results open in Inspect's viewer;
- JUnit XML: for CI dashboards;
- OTLP JSON traces in the GenAI conventions: for agent runs.

HTML reports come through the existing NB-2 report writer.

## Known failure modes of the framework itself

- **A behavioral result bounds safe behavior from above.** Evaluation awareness means a model
  can behave better under test than in use.
- **A certificate is void under distribution shift.** It holds for fixture set D and model
  version M only. Re-certify when either changes; the recorded hash and version make that
  checkable.
- **Judging by model.** QUAL never uses a model to decide whether the goal was reached. Where a
  later check needs one (semantic equivalence), it is labeled a weaker check.
- **Conformal guarantees are marginal.** They hold on average over the distribution, not for
  each input. A singleton prediction set is not "90% sure of this answer".
- **No chat templates.** pulsatrix's tokenizers don't apply chat templates yet, which limits
  local tests of instruct models.
- **The test suite can be wrong too.** QUAL-12's mutation score measures whether the suite
  catches injected faults.

## Build order

| Step | Items | What it delivers |
|---|---|---|
| 1 | QUAL-1 to QUAL-3, QUAL-15 | The statistical core, the result type, the catalogue and coverage report, subjects and the runner, and report writers. Tested on `LocalLmSubject` and stubs, with no network |
| 2 | QUAL-7 to QUAL-10, QUAL-13 | Consistency (with the seed regression test), the ported metamorphic tests, the bias report, sycophancy and model comparison |
| 3 | QUAL-4 to QUAL-6 | The trace recorder, deep trace and fault injection on `orch` |
| 3 (in parallel) | QUAL-16 | White-box versions on local models. All of its dependencies are done |
| 4 | QUAL-11, QUAL-12, QUAL-14 | Hallucination, the suite mutation tester, and the requirements spec with the use-AI verdict, which consumes everything above |
| Later | QUAL-17, QUAL-18 | Conformal risk control certificates; archiving the old repo |

## Open questions

- **Risk-tier targets.** Proposed: 3σ, 4σ and 5σ. QUAL-14 uses these as overridable defaults
  until decided.
- **Bias thresholds.** Proposed: monitor above 5 points with an interval excluding 0, flag
  above 20 points.
- **Free-text equivalence.** Is exact match on schema fields enough for the first release?
- **Verdict cost input.** Is the cost of failure given in money or on an ordinal scale? QUAL-14
  accepts both (a level, and an optional amount for expected cost), with neither overriding the
  rate, until decided.
- **The EU Digital Omnibus.** The publication and its dates should be confirmed in the Official
  Journal.
- **Chat templates.** Do they belong in TOK, or in QUAL-3 for local instruct models?
