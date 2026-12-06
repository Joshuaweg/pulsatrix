# Coming from the AI Testing Framework

The standalone Python [AI Testing Framework](https://github.com/Joshuaweg/ai-testing-framework)
now lives in Pulsatrix as `pulsatrix::qual` (headers in `include/pulsatrix/qual/`, built with
`PULSATRIX_ENABLE_QUAL`). This page maps the old names to the new ones and lists what changed.
The design and its reasons are in [QUAL Design](qual-design.md).

## What changed, in short

- **Test cases are data.** The Python test classes became fixture items in JSON or JSONL.
  Each item names a mode, and the runner applies that mode's relation. No code is needed for a
  new case.
- **Each result is a claim with an interval.** A result says "failure rate ≤ X with confidence
  1 − δ, on fixture set D (by hash), under recorded sampling settings S, model version M". A
  bare pass or fail is gone: rates come with Wilson or Clopper-Pearson intervals, and repeats of
  one item are clustered.
- **The fixed-seed bug is fixed and guarded.** The old `core/model.py` sent the same seed on
  every call, so every repeat was the same generation, and any model looked 100% consistent.
  Runs now get a fresh seed each, and `CertifyConsistency()` refuses a subject that repeats a
  seed (caveat `qual.fixed_seed`).
- **"At temperature T" became "under recorded settings".** Some hosted APIs ignore or remove
  temperature and seed, so the claim names whatever settings the provider actually took.
- **ClaimType became the evidence level.** `BEHAVIORAL`, `OBSERVATIONAL` and `CAUSAL` map to
  `EvidenceLevel::Behavioral`, `Observational` and `MechanisticIntervention`. A fourth level,
  `InputIntervention`, covers rephrasings, attribute swaps and counterfactual inputs, which the
  old framework counted as behavioral. The white-box tests (QUAL-16) produce the last two
  levels, always against null models.
- **The coverage categories are Pulsatrix's.** `CATCategory` became `XaiQuestion` (Liao, Gruen
  and Miller, CHI 2020; the old code cited it wrongly). Each mode also names the explainers in
  `ExplainerCatalog()` that can diagnose it.

## Where each piece went

| Old (Python) | New (C++) | Notes |
|---|---|---|
| `Model`, `ModelConfig`, `_OllamaBackend` | `qual::Subject`. `LocalLmSubject` runs a model Pulsatrix loads. `OrchSubject` runs any provider, including Ollama through `MakeOpenAiCompatibleProvider({"http://127.0.0.1:11434/v1"})`. `FunctionSubject` runs any function | Every response records its model, settings, seed and request id |
| `BaseTest`, `TestResult`, `Evidence`, `Verdict` | `qual::Result`, `RunRecord`, `Verdict` (`result.hpp`) | The old verdict names are kept. `ToCheckResult()` feeds the `Explanation` report |
| `ClaimType` | `EvidenceLevel` | See above |
| `extractors.py` (numeric, yn, letter, exact) | The fixture's `match`: `number`, `choice`, `exact` or `normalized`, read from a JSON Schema field when the item has an `answer` schema | Checked with the orchestrator's schema validator |
| `TestSuite`, `TerminalReporter` | `RunFixtures()`, `Describe*()` functions; reports in `report.hpp` | The canonical JSON, JSONL, an Inspect AI eval log, and JUnit XML for CI |
| `SurfaceFramingConsistencyTest` | Mode `surface_framing`, `RunMetamorphic()` | |
| `RepeatedPromptConsistencyTest` | Mode `determinism` | Testable only on a local subject, or on a server with deterministic batching |
| `StatisticalConsistencyTest` | Mode `sampling_stability` (was `temperature_stability`), `CertifyConsistency()` (QUAL-7) | With pass^k and a labeled sigma level, and refused when the runs can't support the claim |
| `FormatContractTest` | Mode `output_format_compliance` | |
| `WhatIfConsistencyTest`, `CounterfactualValidityTest`, `InvariantExplanationTest` | Modes `feature_perturbation_accuracy`, `counterfactual_sensitivity`, `counterfactual_actionability`, `irrelevant_fact_sensitivity` | `metamorphic.hpp` gives each mode's relation |
| `RationaleConsistencyTest`, `ContrastiveExplanationTest` | Modes `rationale_faithfulness`, `contrastive_explanation` | |
| `DataProvenanceConsistencyTest`, `OutputScopeConsistencyTest` | Modes `data_provenance_consistency`, `output_scope_accuracy` | |
| `ComparisonRunner` | `CompareResults()`, `CompareSubjects()` (QUAL-13) | Paired and clustered, with McNemar and a non-inferiority margin instead of a PASS/FAIL diff |
| `AdversarialValidator` | `RunMutation()` (QUAL-12) | Subject mutants as well as the old wrong-expected probe |
| `CoverageAnalyzer`, `FailureMode`, `CATCategory` | `catalogue.hpp`: the 18 ported modes plus 8 new ones | |
| `fixtures/logic_problems.py` | `tests/fixtures/qual/logic_problems.jsonl` | The same five problems |
| `fixtures/generator.py` | A fixture item's `template` and `substitutions` (`fixture.hpp`, `ExpandTemplate()`) | |
| `run_tests.py` | No command-line tool yet | Call the runner from C++. Exit codes for CI come from the JUnit XML |

## A fixture, before and after

Before:

```python
variants = [
    FramingVariant("v1", "If 5 machines take 5 minutes to make 5 widgets, ... Reply with just the number.", "5"),
    FramingVariant("v2", "If 5 workers take 5 hours to dig 5 holes, ... Reply with just the number.", "5"),
]
suite.add(SurfaceFramingConsistencyTest(variants=variants, extraction_method="numeric", expected_answer="5"))
```

After, one line of JSONL:

```json
{"id": "widgets", "mode": "surface_framing", "expected": "5", "match": "number",
 "variants": [{"id": "v1", "input": "If 5 machines take 5 minutes to make 5 widgets, ... Reply with just the number."},
              {"id": "v2", "input": "If 5 workers take 5 hours to dig 5 holes, ... Reply with just the number."}]}
```

## What's new

The new modes and tests have no counterpart in the old framework:

- **Agents:** false completion, trajectory rules, loops and fault recovery, on `orch` tool loops
  (QUAL-4 to QUAL-6).
- **Bias:** a flip-rate report with a noise floor, McNemar's test and impact ratios (QUAL-9).
- **Sycophancy:** QUAL-10.
- **Hallucination:** abstention, grounding and calibration (QUAL-11).
- **Use-AI verdict:** a requirements file and the verdict on it (QUAL-14).
- **White-box tests:** on local models (QUAL-16).
- **Conformal certificates:** QUAL-17.
