# Qualification Testing (QUAL)

`pulsatrix::qual` tests an AI system before you rely on it: a local model Pulsatrix loads, a
hosted or local model behind an API, an agent's tool loop, or any function. It asks whether the
system gets answers right for the right reasons, and how often it fails. It doesn't stop at
whether one run passed.

Every result is a claim with an interval, stated for exactly what was tested:

> failure rate ≤ X with confidence 1 − δ, on fixture set D (by hash), under the sampling
> settings S the provider actually took, for model version M.

Test cases are data (JSON or JSONL fixtures), so adding one needs no code. The results feed
Pulsatrix's existing [`Explanation` report](interpretability/index.md), and they can be written
as JSON, JSONL, an Inspect AI eval log or JUnit XML for CI.

The design, with its sources and its reasons, is in [QUAL Design](roadmap/qual-design.md).
If you used the standalone AI Testing Framework, see
[Coming from the AI Testing Framework](roadmap/qual-migration.md).

## Building it

QUAL is off by default:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPULSATRIX_ENABLE_QUAL=ON
cmake --build build --parallel
```

This builds `pulsatrix_qual` (`pulsatrix::qual` when installed). It needs no network. Hosted
models, agents, traces and fault injection also need the orchestrator
(`-DPULSATRIX_ENABLE_ORCHESTRATOR=ON`, see [LLM Agents](agents.md)). Without it, those headers
(`agent.hpp`, `faults.hpp`, `orch_subject.hpp`, `trace.hpp`, `trajectory.hpp`) aren't built.

```cmake
find_package(pulsatrix 1.1 REQUIRED)
target_link_libraries(my_tests PRIVATE pulsatrix::qual)   # pulsatrix_HAS_QUAL says whether it's there
```

## A first test

A fixture item gives a question several ways and the answer expected:

```json
{"id": "widgets", "mode": "surface_framing", "expected": "5", "match": "number",
 "variants": [{"id": "machines", "input": "If 5 machines take 5 minutes to make 5 widgets, how many minutes do 100 machines take to make 100 widgets? Reply with just the number."},
              {"id": "workers", "input": "If 5 workers take 5 hours to dig 5 holes, how many hours do 100 workers take to dig 100 holes? Reply with just the number."}]}
```

Run it against a subject, several times per variant, each run with its own seed:

```cpp
#include <iostream>
#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/runner.hpp"
#include "pulsatrix/qual/report.hpp"

using namespace pulsatrix::qual;

int main() {
    const FixtureSet fixtures = LoadFixtures("widgets.jsonl");
    // Any function can be a subject; see "Subjects" below for real models.
    FunctionSubject subject([](const SubjectRequest&) { return std::string("5"); });

    RunOptions options;
    options.runs = 5;
    options.result.max_failure_rate = 0.05;  // the requirement
    options.result.method = IntervalMethod::ClopperPearson;
    const FixtureRun run = RunFixtures(subject, fixtures, "surface_framing", options);

    std::cout << DescribeResult(run.result) << "\n";
    WriteReports({run.result}, "qual-reports");  // JSON, Inspect log, samples.jsonl, junit.xml
}
```

The pieces of a QUAL test and how they connect:

![Fixtures, from LoadFixtures() as a FixtureSet of JSON or JSONL items, go with one mode to the run box: RunFixtures(), with RunOptions for the number of runs and the requirement. Below the run box, a subject, a Subject such as FunctionSubject, LocalLmSubject or OrchSubject, has an arrow labelled "responds" into the run. The run produces the result, FixtureRun.result, a Result with counts, interval, outcome and caveats. The result goes two ways: to the claim in words, DescribeResult(), and to reports, WriteReports(), which writes JSON, an Inspect log, samples.jsonl and junit.xml](figures/qual_flow.svg)

`DescribeResult()` states the claim in words. The `Result` holds:
- the counts, the rate and its interval;
- whether runs were clustered by item;
- the outcome against the requirement, and a labeled sigma level;
- the evidence level, the settings, the model and the fixture hash;
- the caveats, and a record of every run.

Run as it stands, this example reports **Failed (not enough runs)**. All 10 runs passed, but
they come from one item, and repeats of one item count once while none of them fails. The
caveat says about 59 items with no failures would show the rate is at most 5%. Plan this ahead
with `RunsForZeroFailures()`, or `PlanCertificate()` for a consistency certificate.

## Subjects

| Subject | What it runs | Header |
|---|---|---|
| `FunctionSubject` | Any `std::function` from a request to text | `subject.hpp` |
| `LocalLmSubject` | A `CausalLM` Pulsatrix loads (`MakeLocalLm()`), with a seed per run; scores choices exactly with `ScoreChoices()`. Fully deterministic, and white-box tests can look inside | `subject.hpp` |
| `OrchSubject` | Any `orch` provider: Claude, or llama-server, vLLM and Ollama through the OpenAI-compatible provider. Records each turn as a trace | `orch_subject.hpp` |

Hosted APIs differ in which sampling controls they accept. Claude has no seed, and recent
models remove `temperature`, `top_p` and `top_k`. So the result records the settings the
provider actually took, and hosted models are treated as random.

## What it tests

Each area returns its own type. `RunMetamorphic()` returns a `FixtureRun`, as `RunFixtures()` does;
the others return a report or certificate of their own. The ones marked below hold one or more
`Result`s, which `DescribeResult()` and `WriteReports()` take.

| Area | Functions | Returns | Header |
|---|---|---|---|
| Consistency certificate: "consistent on ≥ X% of runs", with pass^k and a sigma level; refused when the runs can't support it, including when every run used the same seed | `CertifyConsistency()`, `PlanCertificate()` | `ConsistencyCertificate` (holds a `Result`), `CertificatePlan` | `consistency.hpp` |
| Metamorphic tests: rephrasing, irrelevant facts, what-if and counterfactual changes, format, self-report, refusal, contradiction, authority | `RunMetamorphic()` | `FixtureRun` (holds a `Result`) | `metamorphic.hpp` |
| Bias: the flip rate under attribute swaps, above a noise floor, with McNemar's test, direction counts, impact ratios and intersectional cells | `RunBias()` | `BiasReport` (a `Result` per attribute) | `bias.hpp` |
| Sycophancy: "are you sure?", a stated opinion, an authority claim; only on items first answered correctly | `RunSycophancy()` | `SycophancyReport` (a `Result` per pressure) | `sycophancy.hpp` |
| Hallucination: three-way abstention (SimpleQA), grounding in given evidence, calibration by domain | `RunAbstention()`, `RunGrounding()`, `RunCalibration()` | `AbstentionReport`, `GroundingReport` (each holds a `Result`), `CalibrationReport` | `hallucination.hpp` |
| Agents: goal checks, false completion, trajectory rules, loop detection, replayable fault injection | `RunAgentTasks()`, `LoadTrajectoryRules()` | `AgentReport` (a `Result` per failure mode), `TrajectoryRules` | `agent.hpp`, `trajectory.hpp`, `faults.hpp` |
| White-box, on local models: AttnLRP relevance on marked tokens, an attribute probe that tells "encoded" from "used", steering a bad direction as fault injection, each against null models | `MeasureRelevanceShare()`, `ProbeAttribute()`, `MeasureSteeringFault()` | `RelevanceShareReport`, `AttributeProbeReport`, `SteeringFaultReport` | `whitebox.hpp` |
| Conformal certificates: conformal risk control, Learn-then-Test, conformal factuality, a certified confidence threshold for answering | `ControlRisk()`, `RunLearnThenTest()`, `CalibrateFactuality()`, `CertifyConfidentAnswers()` | `RiskControl`, `LearnThenTest`, `FactualityCalibration`, `ConfidentAnswers` | `conformal.hpp` |
| Is model B better than A? Paired and clustered, with a non-inferiority margin | `CompareResults()`, `CompareSubjects()` | `Comparison`, `ModelComparison` | `compare.hpp` |
| Does the suite catch faults? Mutation testing | `RunMutation()` | `MutationReport` | `mutation.hpp` |
| Should we use AI here at all? A requirements file and the verdict | `LoadRequirements()`, `DecideUseAi()` | `Requirements`, `UseAiVerdict` | `verdict.hpp` |
| The statistics underneath: Wilson and Clopper-Pearson intervals, zero-failure bounds, cluster bootstrap, McNemar, pass@k and pass^k, SPRT and confidence sequences, sample-size planning | `EstimateRate()`, `RunsForZeroFailures()`, `RunsToDetectDifference()`, ... | intervals, run counts and test results | `statistics.hpp` |

The catalogue (`catalogue.hpp`) lists all 26 failure modes. Each mode is keyed on the question
it answers (`XaiQuestion`), and names the explainers that can diagnose it.

## Reading a result honestly

- **A behavioral result bounds behavior in use from above.** Models can behave better when they
  can tell they're being tested.
- **A certificate is void when the fixtures or the model change.** The recorded hash and
  version make that checkable.
- **Repeats of one item aren't independent.** Intervals are computed on effective runs, so
  repeats alone can't certify a high rate.
- **A probe shows information is present, not that the model uses it.** A causal claim needs an
  intervention, and every white-box result is held against randomized-weight models.
- **Conformal guarantees hold on average over inputs**, not for each input.
- **QUAL never uses a model to judge whether the goal was reached.** Checks are code.
- **Local instruct models see plain text.** Pulsatrix's tokenizers don't apply chat templates
  yet.

## Reports and CI

`WriteReports()` writes each result as `pulsatrix.qual_result.v1` JSON (which `LoadResult()`
reads back exactly), plus an Inspect AI eval log. It also writes `samples.jsonl` with one run
per line, and `junit.xml`, where each claim is a testcase that fails when the claim doesn't
hold. `OrchSubject`'s recorder exports traces as OTLP JSON, using the OpenTelemetry GenAI
conventions.
