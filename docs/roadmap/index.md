# Roadmap

This page is the backlog for pulsatrix after v1.0. It says what we plan to build, in what order,
and why. Every item has an ID (for example `FND-1`) so issues, pull requests and chronicles can
point at it. The evidence behind each item, including its sources, how we would know it was a
mistake, and how it is known to fail, lives in [Research Notes](research-notes.md).

Nothing here is a promise. Priorities move as items land and as measurements come in.

## Where v1.0 stands

v1.0 is strong on explainability and thin on the foundations that larger models need.
**v1.1, "Foundations and trust", is complete** (2026-10-04): every item in its
[milestone](#v11-foundations-and-trust) is done.
**The PLM epic, protein language models, is complete** (2026-10-08): every item in
[PLM](#plm-protein-language-models) is done.
**The FEAT epic, featurizers and feature-level interpretability, is complete** (2026-10-09):
every item in [FEAT](#feat-featurizers-sparse-autoencoders-and-goodfire-bsf) is done.
**v1.2, "Real pretrained models", is complete** (2026-10-10): every item in its
[milestone](#v12-real-pretrained-models) is done.
**The INT epic, embedding and representation analysis, is complete** (2026-10-11): every item
in [INT](#int-embedding-and-representation-analysis) is done.
**The TDA epic's v1.3 scope is complete** (2026-10-12): TDA-1 to TDA-8 and TDA-11 in
[TDA](#tda-topological-data-analysis) are done. TDA-9 is done too; TDA-10 and TDA-12 are scheduled for v1.4.
**The XAI epic, question-driven explainability, is complete** (2026-10-13): every item in
[XAI](#xai-question-driven-explainability-framework) is done. Every one of the nine questions has
an explainer except Output (a template); KS-3 answered Performance with metrics, calibration,
per-slice error, uncertainty and conformal prediction.

- **Strong.** LRP covers every layer and is checked against Zennit and LXT. Saliency, Integrated
  Gradients and Grad-CAM are checked against Captum. LIME, KernelSHAP, PDP, logit lens,
  activation patching, circuit graphs, probes and a basic sparse autoencoder are all in.
- **Missing.** There is no import from PyTorch or Hugging Face, and everything is `float32`.
  Tensors have no views or broadcasting. There is no LoRA (added in v1.3, TRN-7).
- **Done since v1.0.** The whole [FND epic](#fnd-foundations): named parameters, freezing, top-k,
  eigensolver/QR/SVD, BatchNorm eval mode and folding, Conv2D stride and padding, seeding and
  deterministic mode, and device checks. Saving and loading: safetensors and native checkpoints
  with optimizer state ([IO-1, IO-2](#io-serialization-and-model-import)). The v1.1 training stack
  ([TRN-1 to TRN-6](#trn-training-and-fine-tuning)): parameter groups, AdamW, SGD momentum,
  gradient clipping, learning-rate schedules, token-accurate gradient accumulation and a full
  fine-tuning recipe. Explanation-quality metrics and the null-model baseline
  ([XAI-5, XAI-6](#xai-question-driven-explainability-framework)). Versioned JSON documents
  for every view and dependency-free SVG figures ([VIZ-1, VIZ-2](#viz-visualization-pack)).
  `cmake --install` with `find_package(pulsatrix)`, and a benchmark suite that compares builds
  and gates LRP conservation ([KS-1, KS-2](#ks-kitchen-sink)).
- **v1.2.** Attention that loads current small LLMs
  ([LLM-1](#llm-running-real-language-models)): grouped-query attention, causal and padding
  masks, "rotate half" RoPE with a configurable base, QK-Norm and bias-free projections, checked
  against Hugging Face's Llama, Qwen2 and Qwen3 attention. A language-model head that shares the
  embedding table (LLM-2). Greedy and sampled generation (LLM-4) with a KV cache (LLM-5). Hugging
  Face configs, sharded checkpoints and bf16 weights load into a `CausalLM` (IO-4 to IO-6): the
  real SmolLM2-135M runs and matches transformers. torchvision's ResNet18 and VGG16 load from
  their published weights, and their LRP heatmaps match Zennit's (KS-9). Fused training kernels
  and a bounded-memory Conv2D (HIP-6, HIP-7). Rich notebook display and reports written as
  `.ipynb` or HTML (NB-1, NB-2). Tokenizers loaded from `tokenizer.json`, with offsets and
  word-level scores (LLM-3, TOK-1 to TOK-4). A golden-logit harness, and AttnLRP checked against
  LXT (LLM-6, LLM-7). A converter for PyTorch checkpoints (IO-3). ICE, ALE,
  sensitivity analysis and counterfactuals ([CFS-1 to CFS-7](#cfs-counterfactuals-and-sensitivity)).
  The core of a native LLM-agent library: Anthropic and OpenAI-compatible providers, a tool loop
  and a schema-checked tool registry ([AGT-1 to AGT-4](#agt-agents-native-c)). GPU CI on a
  self-hosted gfx1151 runner (KS-8).
- **Protein language models** ([PLM-1 to PLM-9](#plm-protein-language-models)). ESM-2 8M to
  650M load from Hugging Face and match transformers to float precision. On top of that:
  - zero-shot variant scoring that reproduces ProteinGym's published numbers;
  - contacts checked against PDB and mmCIF structures;
  - mutation maps, sequence logos, contact maps, residue tracks and a 3D structure page;
  - AttnLRP residue explanations, matched to LXT and tested by deletion, randomization and
    agreement with DMS and conservation;
  - masked-LM training and fine-tuning heads;
  - probes and SAE features matched to Swiss-Prot annotations, through the new featurizer
    interface ([FEAT-1](#feat-featurizers-sparse-autoencoders-and-goodfire-bsf));
  - an end-to-end recipe on TEM-1 β-lactamase.
- **Feature-level interpretability** ([FEAT-1 to FEAT-10](#feat-featurizers-sparse-autoencoders-and-goodfire-bsf)).
  - **Featurizers behind one interface:** TopK, BatchTopK, Matryoshka and JumpReLU sparse
    autoencoders, block-sparse featurizers and transcoders.
  - **Evaluation and steering:** SAEBench's core metrics with random-model and probe baselines,
    and steering with a per-input reliability report.
  - **Model diffing and parameter decomposition:** crosscoders with Latent Scaling, and SPD and
    VPD.
  - **Attribution graphs** through pretrained transcoders, for Neuronpedia's viewer.
  - **Checked against PyTorch:** every method matches a PyTorch rendering of its paper.
  - **Tested on real models:** ESM-2, SmolLM2 and Gemma 3. Negative results are reported too:
    a steering vector that fails its checks, block-sparse featurizers that don't pay off on
    ESM-2, and decoder norms that miss rare fine-tune features.
- **Topological data analysis** ([TDA-1 to TDA-8, TDA-11](#tda-topological-data-analysis)).
  - **The pipeline:** activations to point clouds, GEMM distances with a certified float32
    error bound, H0 from the minimum spanning tree, and Vietoris–Rips persistence in any
    dimension (Ripser's algorithm, written for pulsatrix) with critical edges and cocycles.
  - **Certified results:** bottleneck distances, landscapes and landmark subsampling carry
    `Certified` error bounds that compose.
  - **Is it real?:** the universal null distribution, bootstrap bands, and Gaussian or
    random-network baselines.
  - **Comparing representations:** RTD next to CKA in `CompareRepresentations()`.
- **Representation analysis** ([INT-1 to INT-8](#int-embedding-and-representation-analysis)).
  - **Comparing representations:** debiased linear CKA, RSA with a permutation test, SVCCA, and
    mutual-kNN alignment, each matched to its reference code.
  - **Describing a layer:** nearest neighbors with a hubness check, anisotropy, effective rank,
    TwoNN intrinsic dimension, and PCA projections with a split-half stability check.
  - **Concepts:** probe control tasks and baselines (selectivity), TCAV with significance
    against random concepts, and Concept Relevance Propagation on the LRP rules.
  - **UMAP and t-SNE by export:** `.npy` and Embedding Projector files out, coordinates back in
    as projection documents, with a warning on every plot that their distances don't mean much.
- **HIP backend.** It works on gfx1151 (Strix Halo). Since v1.0 it has a profiler, multi-block
  `dot` and `sum`, parallel BatchNorm, a caching allocator, and no per-op stream syncs
  ([HIP-1 to HIP-5](#hip-training-efficiency-on-amd-gpus)). Its container runs ROCm 10.0.0, the
  first release that lists gfx1151 officially (HIP-9). In v1.2, fused kernels and batched GEMMs
  cut training step times by 15 to 73% (HIP-6), and Conv2D's memory is bounded (HIP-7).

## The goal that orders this list

**Explain real pretrained models.** That means you can load a Hugging Face model (a small LLM
such as SmolLM2-135M, or a vision model such as ResNet18), fine-tune it with LoRA on a Strix Halo
machine, and explain it with the tools pulsatrix already has. Items on that path come first.

## How to read this page

- **ID.** The epic prefix plus a number, for example `TRN-7`.
- **Priority.** P0 means the next release depends on it. P1 means it's important and planned.
  P2 means valuable but it can wait. P3 means maybe, or only if someone needs it.
- **Effort.** S is under a week, M is one to three weeks, L is one to two months, and XL is
  longer than that. These are rough and assume one person.
- **Depends on.** The IDs that have to land first.

## Rules that apply to every item

1. **Every new interpretability tool ships with baselines.** Run it on a randomly initialized
   copy of the model and compare it with a plain linear probe. Attribution maps, probes and
   sparse autoencoders all produce plausible-looking output on random networks, so a result that
   looks the same on a random network means nothing.
2. **Train in bf16, explain in fp32.** Once mixed precision exists, LRP, Integrated Gradients
   and the conservation checks still run in fp32. LRP's stabilized divisions and conservation
   tests don't survive bf16's 8-bit mantissa.
3. **Never unpickle in C++.** `.pt`, `.pth` and `.pkl` files are code, not data. They go through
   an optional converter that uses PyTorch's restricted loader. The C++ side reads safetensors
   only.
4. **Every importer passes a golden-logit test.** "It loaded" is not a test. Compare logits
   against Hugging Face Transformers on real weights and real text. A wrong RoPE layout loads
   fine and produces fluent-looking nonsense.
5. **Every new module implements `propagate_relevance` and has a conservation test.** This is
   what makes pulsatrix pulsatrix.
6. **Python is optional.** Agents, the MCP server, notebook output and model loading for
   safetensors checkpoints are native C++. Python appears only in the legacy-pickle converter
   and in optional notebook conveniences on top of the existing bindings.

## Where each requested area went

| Area | Epics |
|---|---|
| 1. New tools: embedding analysis, Goodfire BSF, surrogates, student-teacher | [INT](#int-embedding-and-representation-analysis), [TDA](#tda-topological-data-analysis), [FEAT](#feat-featurizers-sparse-autoencoders-and-goodfire-bsf), [KD](#kd-surrogates-and-student-teacher) |
| 2. Fine-tuning methods | [TRN](#trn-training-and-fine-tuning) |
| 3. Translating model files | [IO](#io-serialization-and-model-import) |
| 4. Visualization pack | [VIZ](#viz-visualization-pack), [NB](#nb-notebook-layer) |
| 5. LLMs and agent orchestration | [LLM](#llm-running-real-language-models), [TOK](#tok-tokenizers), [AGT](#agt-agents-native-c) |
| 6. Built-in XAI framework (4 reasons, 9 question categories) | [XAI](#xai-question-driven-explainability-framework), [CFS](#cfs-counterfactuals-and-sensitivity) |
| 7. New patterns and architectures | [ARCH](#arch-new-architectures) |
| 8. Kitchen sink | [KS](#ks-kitchen-sink), [FND](#fnd-foundations) |
| 9. HIP efficiency for training and tuning | [HIP](#hip-training-efficiency-on-amd-gpus) |
| 10. Protein language models | [PLM](#plm-protein-language-models) |
| 11. Diffusion models and diffusion language models, with their own LRP | [DIFF](#diff-diffusion-models-and-their-explanations) |
| 12. Statistical testing of AI systems and agents (folded in from the AI Testing Framework) | [QUAL](#qual-qualification-testing-for-ai-systems) |

## Milestones

Each milestone lists the items it contains. The order follows the dependencies.

### v1.1 "Foundations and trust"

The plumbing everything else needs, plus the checks that keep explanations honest. **Complete**
(2026-10-04, PRs [#33](https://github.com/Joshuaweg/pulsatrix/pull/33) to
[#65](https://github.com/Joshuaweg/pulsatrix/pull/65)).

- FND-1 to FND-8 (**done**): named parameters, freezing, top-k, eigensolver, BatchNorm eval
  mode, Conv2D stride and padding, seeding, device checks
- IO-1, IO-2 (**done**): safetensors and the native checkpoint format
- TRN-1 to TRN-6 (**done**): parameter groups, AdamW, clipping, schedulers, gradient accumulation, full
  fine-tuning
- XAI-5, XAI-6 (**done**): explanation-quality metrics and the random-model baseline harness
- HIP-1, HIP-2, HIP-4, HIP-5 (**done**): profiling, parallel reductions, fewer syncs, multi-block
  `dot`/`sum`. HIP-3, the caching allocator, was pulled forward from v1.2 because HIP-4 depends on it
- VIZ-1, VIZ-2 (**done**): the JSON export format and the SVG renderer
- KS-1, KS-2 (**done**): `install()` and a benchmark suite
- HIP-9 (**done**): a ROCm 10.0 evaluation image, now the default, and a host-kernel check

### v1.2 "Real pretrained models"

Load SmolLM2-135M and ResNet18, run them, and match the reference implementations.
**Complete** (2026-10-10; the last item was [#129](https://github.com/Joshuaweg/pulsatrix/pull/129)).

- IO-3 to IO-6 (**done**): the pickle converter, name mapping, Hugging Face configs, bf16 upcast
- LLM-1 to LLM-7 (**done**): attention upgrade, tied LM head, native tokenizers, generation, KV
  cache, the golden-logit harness, AttnLRP parity with LXT
- CFS-1 to CFS-7 (**done**, added and built 2026-10-05): ICE, ALE, local and global
  sensitivity, and counterfactuals, each with its view
- TOK-1 to TOK-4 (**done**): the tokenizer interface with offsets, byte-level BPE (SmolLM2, Qwen, Llama),
  SentencePiece-style BPE (Gemma 3), and word-level aggregation of token scores
- HIP-6 (**done**): fused kernels (HIP-3 landed early, in v1.1)
- HIP-7 (**done**): bounded-memory Conv2D
- VIZ-3, VIZ-6a (**done**): Vega-Lite HTML and the token relevance view
- NB-1 (**done**): native rich display
- NB-2 (**done**): the `.ipynb`/HTML report writer
- AGT-1 (**done**, [#126](https://github.com/Joshuaweg/pulsatrix/pull/126)): the optional orchestrator target
- AGT-2 (**done**, [#127](https://github.com/Joshuaweg/pulsatrix/pull/127)): HTTP transport and server-sent events
- AGT-3 (**done**, [#128](https://github.com/Joshuaweg/pulsatrix/pull/128)): providers and the tool loop
- AGT-4 (**done**, [#129](https://github.com/Joshuaweg/pulsatrix/pull/129)): the tool registry
- KS-8 (**done**): GPU CI on gfx1151
- KS-9 (**done**): a model zoo, ResNet18 and VGG16 with heatmaps checked against Zennit
  (SmolLM2's against LXT came with LLM-7)

### v1.3 "Tune and explain"

Fine-tune the models from v1.2 and explain what the fine-tuning changed.

- TRN-7 to TRN-11 (**done**, [#151](https://github.com/Joshuaweg/pulsatrix/pull/151) to
  [#155](https://github.com/Joshuaweg/pulsatrix/pull/155)): LoRA, LRP through LoRA, LoReFT, IA³, model diffing
- KD-1 (**done**, [#178](https://github.com/Joshuaweg/pulsatrix/pull/178)): a distillation loss
- KD-2 (**done**, [#180](https://github.com/Joshuaweg/pulsatrix/pull/180)): teacher–student explanation agreement
- KD-3 and KD-4 (**done**, from the backlog, [#182](https://github.com/Joshuaweg/pulsatrix/pull/182) to
  [#188](https://github.com/Joshuaweg/pulsatrix/pull/188)): interpretable students, rules for the Datalog engine,
  DistilBERT-style students and born-again networks, with recipes
- XAI-1 (**done**, [#156](https://github.com/Joshuaweg/pulsatrix/pull/156)): which questions each explainer answers
- XAI-2 (**done**, [#160](https://github.com/Joshuaweg/pulsatrix/pull/160)): the question-driven planner
- XAI-3 (**done**, [#161](https://github.com/Joshuaweg/pulsatrix/pull/161)): explanation reports that run the checks and carry caveats
- XAI-4 (**done**, [#162](https://github.com/Joshuaweg/pulsatrix/pull/162) to [#164](https://github.com/Joshuaweg/pulsatrix/pull/164)): a surrogate tree, LIME fidelity, Anchors, prototypes, ProtoDash and CEM
- INT-1 to INT-8 (**done**, [#131](https://github.com/Joshuaweg/pulsatrix/pull/131) to
  [#139](https://github.com/Joshuaweg/pulsatrix/pull/139)): CKA, RSA and SVCCA, nearest
  neighbors, probe controls, layer geometry, PCA, TCAV and CRP, and export for UMAP and t-SNE
- TDA-1 to TDA-8, TDA-11 (**done**, [#141](https://github.com/Joshuaweg/pulsatrix/pull/141) to
  [#149](https://github.com/Joshuaweg/pulsatrix/pull/149)): persistent homology with certified error bars, significance tests, and RTD
- KS-3 (**done**, [#168](https://github.com/Joshuaweg/pulsatrix/pull/168) to
  [#170](https://github.com/Joshuaweg/pulsatrix/pull/170)): metrics, calibration and per-slice
  error; Monte Carlo dropout and deep ensembles; split conformal prediction. Its views
  ([#172](https://github.com/Joshuaweg/pulsatrix/pull/172)) and a recipe on ESM-2,
  [How sure is the model?](../recipes/interpretability/how_sure_is_the_model.md)
  ([#173](https://github.com/Joshuaweg/pulsatrix/pull/173)), followed
- KS-4 (**done**, [#175](https://github.com/Joshuaweg/pulsatrix/pull/175) and
  [#176](https://github.com/Joshuaweg/pulsatrix/pull/176)): FGSM and PGD attacks, robust accuracy,
  and explanation sensitivity as a required check under Control
- Llama-3.2-1B and Qwen2.5-0.5B pass the golden-logit test

### v1.4 "Features and agents"

Feature discovery on real models, and agents that can drive the library.

- FEAT-1 to FEAT-7 (**done**): the featurizer interface, TopK and its family, metrics,
  transcoders, BSF, steering
- TDA-9 (**done**, [#157](https://github.com/Joshuaweg/pulsatrix/pull/157)): topology views
- TDA-10, TDA-12: the manifold verifier for featurizers, layer-wise topology. The
  ["Is the shape real?"](../recipes/mechanistic-interpretability/is_the_shape_real.md) recipe
  ran TDA-10's tests on SmolLM2-135M and Llama-3.2-1B; what's left is `CircularCoordinates`,
  `VerifyManifold` on a BSF block, and a loop test that sees clusters
- VIZ-4 (**done**), VIZ-6b, VIZ-6c: Neuronpedia export, feature dashboards, the embedding projector
- AGT-5, AGT-8: the native MCP server and automated feature descriptions
- NB-3: Python notebook display
- LLM-8, LLM-9: tuned lens, AtP*, Gemma 3
- KS-5: TracIn data attribution
- IO-7: `.npy`/`.npz`, for published SAE dictionaries
- ARCH-1 to ARCH-3: B-cos layers, concept bottleneck models, mixture of experts
- HIP-8: hipBLASLt and bf16 GEMM

### PLM "Proteins"

Its own epic, started 2026-10-07 after VIZ-4. **Complete** (2026-10-08, PRs
[#94](https://github.com/Joshuaweg/pulsatrix/pull/94) to
[#103](https://github.com/Joshuaweg/pulsatrix/pull/103), with FEAT-1 in
[#102](https://github.com/Joshuaweg/pulsatrix/pull/102)). The research behind it is in
[Protein language models: research and plan](protein-language-models.md).

- PLM-1, PLM-2: an encoder block, then ESM-2 matching `transformers` to float precision
- PLM-3, PLM-4: zero-shot variant scoring on ProteinGym, and contacts against real structures
- PLM-5, PLM-6: protein views (mutation map, logo, contact map, 3D structure) and checked
  residue-level explanations
- PLM-7 to PLM-9: masked-LM training and fine-tuning heads, probes and SAE features, and an
  end-to-end tutorial

### DIFF "Diffusion"

Its own epic, started 2026-10-20. The research and the rule designs are in DIFF-1; the
[design page](../interpretability/diffusion-lrp.md) sets out the rules. The commitment-graph rule
for diffusion language models goes first, because the evidence supports it best and MDLM-owt is
a cheap, clean target.

- DIFF-1: research, and the three rule designs
- DIFF-2, DIFF-3: a masked-diffusion sampler and MDLM-owt, then commitment-graph LRP
- DIFF-4: more diffusion LMs (Qwen3-0.6B diffusion, DPLM, DiffuGPT)
- DIFF-5, DIFF-6: trajectory LRP for continuous samplers, then adaLN and diffusion transformers
- DIFF-7 to DIFF-12: the explainers that check the LRP rules (lenses, DLIG, causal tracing,
  critical windows, attention maps, SAEs)

### QUAL "Qualification"

Its own epic, decided 2026-12-04: the standalone AI Testing Framework is folded into pulsatrix
as `pulsatrix::qual`. Every dependency is already done, so no other milestone has to move. The
design is on the [QUAL design page](qual-design.md).

- QUAL-1 to QUAL-3, QUAL-15: the statistical core, the result type and catalogue, subjects and
  the runner, and report writers, all tested on local models with no network
- QUAL-7 to QUAL-10, QUAL-13: consistency certificates, the ported metamorphic tests, the bias
  report, sycophancy and model comparison
- QUAL-4 to QUAL-6: the trace recorder, deep trace and fault injection on `orch`
- QUAL-16, in parallel: white-box versions on local models
- QUAL-11, QUAL-12, QUAL-14: hallucination, the suite mutation tester, and the use-AI verdict

### Backlog, not yet scheduled

These P2 and P3 items wait until a milestone needs them or someone asks: TRN-12, TRN-13, IO-10,
IO-11, TDA-13 to TDA-19, KD-3 and KD-4 (**done**), FEAT-8 (**done**), ARCH-4 to ARCH-8, ARCH-10, VIZ-7, HIP-10,
AGT-6, AGT-7, AGT-9, NB-4, NB-5, KS-6, KS-7, QUAL-17 (**done**) and QUAL-18.

### v2.0

Larger changes that touch every module or backend.

- A dtype system and full bf16 training (HIP-11)
- Strided views and broadcasting (KS-10)
- Op-level autograd (KS-12)
- WMMA, HIP graphs and FlashAttention for training only (HIP-12)
- Attribution graphs (FEAT-10) and parameter decomposition (FEAT-9) are done
- ARCH items at P1 and P2
- ONNX, GGUF and QLoRA (IO-8, IO-9, TRN-14)
- Python wheels and a vcpkg port (KS-11)

### Last

- VIZ-8: shaped text (HarfBuzz and bidi) in the ImGui widgets, so Arabic, Hebrew and Indic
  scripts read correctly in the native windows as well as in the SVG figures

## FND: Foundations

These unblock most of the other epics. **All eight are done** (2026-10-04, PRs
[#33](https://github.com/Joshuaweg/pulsatrix/pull/33) to
[#41](https://github.com/Joshuaweg/pulsatrix/pull/41)).

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| FND-1 | `named_parameters()` with hierarchical names (`blocks.3.attn.q_proj.weight`) | Saving, loading, freezing by name, LoRA targeting and Hugging Face name mapping all need names | — | P0 | M | Done, #33 |
| FND-2 | Parameter freezing: a per-parameter `requires_grad` flag, and a "skip the weight gradient, still compute the input gradient" branch in every backward | Fine-tuning and LoRA. Skipping `dW` is where the memory and compute savings come from | FND-1 | P0 | M | Done, #34 |
| FND-3 | Top-k selection, on the host first and then on the device | TopK and BSF featurizers, MoE routers, top-k sampling, nearest neighbors, landmarks | — | P0 | M | Done, #35 |
| FND-4 | Symmetric eigensolver, power iteration, and a small SVD/QR (Jacobi) | PCA, BSF stable rank, LoReFT's orthonormal projection, PiSSA, intruder-dimension checks, spectral distances | — | P0 | M | Done, #36 (see below) |
| FND-5 | BatchNorm running statistics and an eval mode, plus a canonizer that folds BatchNorm into the previous layer before LRP (`plans/lrp_issues.md` #8) | Today a sample's explanation depends on the rest of its batch | — | P0 | S | Done, #37 |
| FND-6 | Conv2D stride and padding | Needed to load VGG and ResNet, the standard LRP benchmark models | — | P0 | M | Done, #38 |
| FND-7 | A seeding and determinism API (`set_seed`, a flag that forbids nondeterministic paths) | Reproducible explanations. Most of the pieces already exist | — | P0 | S | Done, #39 (see below) |
| FND-8 | Device-consistency checks at module and loss boundaries, and fix `Tensor::Stack` tagging (`plans/gpu_review.md` #1, #2) | A CPU tensor fed to a GPU module aborts the process on gfx1151 | — | P0 | S | Done, #40 |
| FND-9 | Memory at load: allocate each parameter's gradient on the first backward instead of at construction, and have the loaders stop holding a second copy of the weights | ESM-2 650M (2.6 GB of weights) peaks at 10.2 GB while loading, which leaves little of a 32 GB host for anything else. Inference never needs the gradients | — | P1 | M | |

### How the FND work departed from the plan

- **FND-4.** The eigensolver is Householder tridiagonalization plus implicit-shift QL, not
  Jacobi. Cyclic Jacobi took 12.7 s at n = 512, and PCA on SmolLM2's 576-wide activations would
  hit that on every call; QL takes 0.77 s. The SVD is one-sided Jacobi, as planned.
- **FND-7.** Deterministic mode is on by default, unlike PyTorch. It forbids hipBLAS and cuBLAS
  atomics.

### Follow-ups the FND work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Overlapping and padded `MaxPool2DModule`, and an adaptive average pool: the ResNet stem uses `MaxPool2d(3, stride 2, padding 1)` | FND-6 | KS-9 (model zoo): done |
| A `named_buffers()` so checkpoints can save BatchNorm running statistics, which aren't parameters | FND-5 | IO-2 |
| `BatchNormModule` initializes gamma to 0; PyTorch uses 1 | FND-5 | IO-5 (configs) or a separate fix |
| `std::normal_distribution` and friends differ between libstdc++ and MSVC, so seeded runs match on one platform only | FND-7 | KS-1, or its own item |
| `named_parameters()` and `set_requires_grad()` in the Python bindings | FND-1, FND-2 | NB-3 |
| A device top-k for large k (radix or bitonic select); the current kernel is O(cols·k) per row | FND-3 | FEAT-2 if k grows |
| `GaussianMutationTest.ZeroSigma…` aborts in Debug: `std::normal_distribution` rejects σ = 0 under libstdc++ assertions | found while testing | Fixed in [#111](https://github.com/Joshuaweg/pulsatrix/pull/111) |

## IO: Serialization and model import

One format does everything: **safetensors**. It is a small JSON header followed by raw
little-endian data, it cannot run code, and nearly every Hugging Face model ships in it. It covers
pulsatrix's own checkpoints, optimizer state, LoRA adapters, imported models, published sparse
autoencoder dictionaries and a model zoo.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| IO-1 | Native safetensors reader and writer. Check every offset against the file size, reject overlaps and holes, and use overflow-safe size arithmetic | The single file format | — | P0 | S–M | Done, [#43](https://github.com/Joshuaweg/pulsatrix/pull/43) (see below) |
| IO-2 | Native checkpoint format: safetensors with `format_version` metadata, optimizer state in a sibling file, and a migration table between versions | Save and resume training; the passing test is a bit-identical forward pass and loss curve after reload | IO-1, FND-1 | P0 | M | Done, [#44](https://github.com/Joshuaweg/pulsatrix/pull/44) |
| IO-3 | An optional converter for legacy pickle files (`.pt`, `.pth`, `.pkl`). It uses `torch.load(weights_only=True)` with torch 2.6 or newer and writes safetensors | Pickle is code, so it stays out of C++. Not needed for models that already ship safetensors | IO-1 | P1 | M | Done, [#116](https://github.com/Joshuaweg/pulsatrix/pull/116) (see below) |
| IO-4 | A name-mapping manifest with transforms: transpose (pulsatrix `Linear` stores `(in, out)`, PyTorch stores `(out, in)`), RoPE layout permutation, splitting fused QKV, weight tying. Strict mode fails on unmapped or extra keys | Turns Hugging Face names and layouts into pulsatrix modules | FND-1, IO-1 | P1 | M || Done, [#80](https://github.com/Joshuaweg/pulsatrix/pull/80) (see below) |
| IO-5 | Read Hugging Face `config.json` and sharded `model.safetensors.index.json` | Every small LLM on the Hub uses these | IO-1 | P1 | S || Done, [#78](https://github.com/Joshuaweg/pulsatrix/pull/78) (see below) |
| IO-6 | Upcast bf16 and fp16 weights to fp32 on load (exact) | Most published weights are bf16 | IO-1 | P1 | S || Done, [#79](https://github.com/Joshuaweg/pulsatrix/pull/79) |
| IO-7 | `.npy` and `.npz` reading, with object and big-endian dtypes rejected | Many SAE dictionaries and Python users' arrays | — | P1 | S–M | |
| IO-8 | ONNX import, weights only | Graph import would mean pattern-matching ONNX ops back into modules, which is research | IO-1 | P3 | M | |
| IO-9 | GGUF import for F32, F16 and Q8_0, with every count and size checked for overflow | Some small models only exist as GGUF. GGUF parsers have a long CVE history | IO-1 | P3 | M | |
| IO-10 | Keras and TensorFlow weights, through the Python converter only. Never call `load_model` on an untrusted file | Small user base, repeated `safe_mode` bypasses | IO-3 | P3 | M | |
| IO-11 | joblib/sklearn pickles and TorchScript: not supported. Document how to export from them instead | TorchScript is deprecated upstream. Pickle is code | — | P3 | — | |

### How the IO work departed from the plan

- **IO-1** is stricter than the reference implementation (huggingface/safetensors 0.8) in two
  places. It rejects a tensor name that appears twice, where the reference keeps the last, so two
  tools could disagree about one file's weights. It also rejects unknown fields in a tensor entry.
  Every file the reference writes still loads. The header parser is hand-written for the format's
  JSON subset rather than a JSON library, and is fuzzed under AddressSanitizer
  (`tools/fuzz/safetensors_fuzz.cpp`).
- **IO-2** records a checksum of the model file in the optimizer file, so stale optimizer state
  from an earlier save is refused. A plain safetensors file with matching names loads as format
  version 0.
- **IO-4** comes with a model to load into: `CausalLM`, built from an `HfModelConfig`, with
  parameter names close to Hugging Face's, so the manifest is mostly renames and transposes. No
  RoPE permutation is needed, because LLM-1 runs Hugging Face's rotate-half layout natively.
  Fused tensors are split with row slices. It is checked against tiny Llama, Qwen2 and Qwen3
  models saved by transformers itself (logits within 1e-4, identical greedy generations), and the
  real SmolLM2-135M loads with logits within 4.3e-4 of transformers' and the same greedy text.
- **IO-5** fills in the values each architecture implies but its `config.json` leaves out
  (Qwen2's Q/K/V biases, Qwen3's and Gemma's QK-Norm, `head_dim`), and lists what pulsatrix can't
  run yet instead of ignoring it, so a loader can refuse a model rather than run it subtly wrong.
  It also did the memory-mapped reading the IO-1 follow-ups asked for: `SafetensorsFile::Map`, used
  for every shard. A 2.2 GB checkpoint (bge-m3) opened in 1.1 ms with a 4.8 MB peak resident size.
  A sharded index must match its shards exactly, and names only files inside the checkpoint
  directory.
- **IO-3** is `tools/convert/pickle_to_safetensors.py`. It is the only place pulsatrix reads
  pickle, with `torch.load(weights_only=True)`.
  - **Refused:** torch older than 2.6 (CVE-2025-32434); TorchScript archives; any file
    `weights_only` won't load; sparse, quantized and complex tensors; an existing output without
    `--force`.
  - **No unsafe override.** A trusted file that needs more is re-saved as a `state_dict()`
    elsewhere.
  - **Training checkpoints are unwrapped** when exactly one of the usual keys (`state_dict`,
    `model`, `ema`, ...) holds tensors; `--key` picks one otherwise.
  - **Writing:** tensors are made contiguous with their own bytes, and tied weights are written
    twice. The source's SHA-256 goes into the metadata, and the output is verified bit for bit.
  - **Checks:** 13 Python tests, which CI's Python job now runs with CPU torch. A C++ test reads a
    converted fixture: a non-contiguous, a bf16 and a 0-dim int64 tensor, and tied weights.
  - **The real torchvision ResNet18** (`resnet18-f37072fd.pth`) converts to 102 tensors, and
    pulsatrix reads all 11,699,112 values back equal to PyTorch's. Loading it into a network is
    KS-9.

### Follow-ups the IO work surfaced

| Follow-up | Belongs with |
|---|---|
| Memory-mapped reading; files are read whole for now | Done in IO-5 (`SafetensorsFile::Map`) |
| Checkpointing SGD's momentum buffers (Adam and AdamW are covered) | a small fix |
| Checkpointing Dropout's mask counter; a resumed run with active dropout draws different masks | a small fix |
| Running the safetensors writer's GPU path on hardware | KS-8: done, `safetensors_hip_test.cpp` |
| Gradient buffers are allocated with every parameter, so inference uses twice the memory (SmolLM2-135M peaks at 1.9 GB) | allocate on first backward |

## TRN: Training and fine-tuning

The infrastructure comes first. Most LoRA failures in the literature are configuration problems,
not method problems: a study of LoRA variants from January 2026 found that, once the learning
rate is tuned, plain LoRA matches or beats most of them.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| TRN-1 | Optimizer parameter groups, each with its own learning rate and weight decay | No weight decay on norms and biases; LoRA+ | FND-1 | P0 | S | Done, [#46](https://github.com/Joshuaweg/pulsatrix/pull/46) |
| TRN-2 | AdamW (decoupled weight decay) and SGD with momentum and Nesterov | The default for transformer fine-tuning | TRN-1 | P0 | S | Done, [#47](https://github.com/Joshuaweg/pulsatrix/pull/47) |
| TRN-3 | Global gradient-norm clipping | Stability at LoRA's higher learning rates | — | P0 | S | Done, [#48](https://github.com/Joshuaweg/pulsatrix/pull/48) |
| TRN-4 | Learning-rate schedulers: warmup, cosine, linear, constant | Every published recipe assumes them | — | P0 | S | Done, [#49](https://github.com/Joshuaweg/pulsatrix/pull/49) |
| TRN-5 | Gradient accumulation that divides by the total token count, not the mean of micro-batch means | Averaging micro-batch means is wrong when sequence lengths vary | — | P0 | S | Done, [#50](https://github.com/Joshuaweg/pulsatrix/pull/50) |
| TRN-6 | A full fine-tuning recipe on a small pretrained model | The baseline every other method is compared against | FND-2, IO-2 | P0 | S | Done, [#51](https://github.com/Joshuaweg/pulsatrix/pull/51) (see below) |
| TRN-7 | `LoRALinear`: a frozen base weight plus a low-rank update, with merge and unmerge, adapter save and load using PEFT key names, and PEFT's defaults. Documentation follows "LoRA Without Regret": apply it to all layers, use about 10× the full fine-tuning learning rate | The main fine-tuning method | FND-2, IO-1 | P1 | M | Done (see below) |
| TRN-8 | LRP through LoRA that splits relevance between the base path and the adapter path. Document that the gamma and z+ rules give different results for merged and unmerged adapters | Shows what the fine-tuning changed, per input. No other library does this | TRN-7 | P1 | M |  Done (see below) |
| TRN-9 | LoReFT (representation fine-tuning) and LRP through it. The intervention is affine, so the epsilon rule is exact | Fine-tuning that is itself an interpretable subspace | FND-4 | P1 | M |  Done (see below) |
| TRN-10 | IA³ (learned rescaling vectors) | Tiny and trivially explainable | FND-2 | P2 | S |  Done (see below) |
| TRN-11 | Model diffing: relevance of the fine-tuned model minus relevance of the base model, plus an intruder-dimension check on the weights | Shows what a fine-tune changed across a dataset | TRN-8, FND-4 | P2 | M |  Done (see below) |
| TRN-12 | Activation checkpointing per block. Off in explain mode, because LRP needs the cached activations | Memory for 1B-parameter models | — | P2 | M | |
| TRN-13 | rsLoRA, LoRA+ and DoRA | Small gains that a tuned learning rate often matches | TRN-7 | P2 | S–M | |
| TRN-14 | PiSSA, VeRA, AdaLoRA, GaLore, QLoRA, prefix and prompt tuning, BitFit, adapter layers, and 2025–26 LoRA variants | Low value per the 2026 variant study, or blocked by missing dtypes | TRN-7 | P3 | — | |

### How the TRN work departed from the plan

- **TRN-3.** `ClipGradNorm` leaves the gradients unchanged when their norm is NaN or infinite, so
  the caller can skip the step. PyTorch scales them anyway, which spreads the NaN.
- **TRN-5** needed a batched token loss, which didn't exist. `TokenCrossEntropyLoss` reuses the
  policy-gradient row kernels, with a weight of 1 per real token and 0 per padding token.
- **TRN-6** fine-tunes a model it pretrains itself, because importing real pretrained models is
  v1.2. It is per-token tagging rather than next-token prediction, because attention has no causal
  mask. After the same budget, the pretrained model scores 0.985 on the new rule and the model
  trained from scratch 0.862.
- **TRN-7** has no `LoRALinear` class. The projections inside every model are `LinearModule`
  members, so a wrapper would have meant rebuilding each container. Instead `LinearModule` holds
  an optional adapter (`attach_lora()`, `lora.hpp`), and a new `Module::named_children()` lets
  `ApplyLora()` find a model's Linear layers by name, as PEFT's `target_modules` does. The
  default is PEFT's `"all-linear"`, not PEFT's attention-only default, following "LoRA Without
  Regret". Also added: `SetLoraEnabled()`, to run the base model without removing the adapter,
  which TRN-8 and TRN-11 need. Checked against PEFT 0.21.0 on a tiny Qwen2: logits, all 28
  adapter gradients, merging, and the saved file's keys and values.
- **TRN-8** follows the plan. The rule runs on the base and adapter paths at once, as one Linear
  layer on the input repeated twice with W and (alpha / r) A B stacked, so each rule's
  denominator sees both paths. Under epsilon the two parts sum exactly to the merged relevance.
  Under gamma and z⁺ they don't, and the docs explain why. `LRPRuleConfig::lora_relevance`
  chooses Split (the default) or Merged, and `LoraRelevanceSplit()` reports each layer's parts.
  Not done: relevance for each of the r rank directions of an adapter.
- **TRN-9** follows the plan in `loreft.hpp`. `CausalLM` gains `ResidualIntervention` slots after
  each block. These run in training, in the relevance passes, and through a new block-output hook
  in cached generation, which edits only the prompt's positions, as pyreft does. Two departures:
  - R is kept orthonormal by re-orthonormalizing after each step (`OrthonormalizeLoReFT()`), not by
    PyTorch's orthogonal parametrization. The edit, its gradients and its relevance are the same
    for the same R.
  - The relevance is split into the identity's part and the edit's part, as for LoRA.

  Checked against pyreft 0.1.0's own `LoreftIntervention`, installed without its dependencies
  because pyreft pins transformers 4.45.1: logits, gradients and generation on a tiny Qwen2.
- **TRN-10** follows the plan in `ia3.hpp`. As with LoRA, the vector lives inside `LinearModule`.
  `ApplyIA3()` defaults to the paper's layers: keys, values, and the MLP's down projection as a
  feedforward module. PEFT's Qwen2 default rescales queries instead of keys. LRP runs on the
  rescaled layer exactly. Checked against PEFT 0.21.0: logits, gradients, merging and the saved
  file. PEFT's file helpers, shared with LoRA, moved to `src/peft_util.hpp`.
- **TRN-11** follows the plan in `fine_tune_diff.hpp`:
  - `DiffAdapterRelevance()` switches LoRA, IA³ and LoReFT off and on, adding
    `CausalLM::set_interventions_enabled()`.
  - `DiffRelevance()` compares two separate models.
  - `TokenRelevanceShift` aggregates the differences by token over a dataset.
  - Intruder dimensions follow Shuttleworth et al.'s Definition 3.1. They use |cos| because a
    singular vector's sign is arbitrary, and the default ε = 0.6 is a starting point, since the
    paper sweeps ε.

### Follow-ups the TRN work surfaced

| Follow-up | Belongs with |
|---|---|
| A causal attention mask, which next-token language-model training needs | Done in LLM-1 |
| Rerun the TRN-6 recipe on SmolLM2-135M | Done in the recipe [What did the fine-tune change?](../recipes/deep-learning/what_did_the_finetune_change.md): `--method full` fine-tunes all of SmolLM2-135M and compares it with LoRA. TRN-6's from-scratch arm doesn't apply to a pretrained model |
| Checkpointing an `LRScheduler` with the model (TRN-6 stores the step as metadata itself) | IO-2 follow-up |

## LLM: Running real language models

Target order: SmolLM2-135M, then Qwen2.5-0.5B, Llama-3.2-1B, Qwen3-0.6B and Gemma 3 270M. SmolLM2
needs the fewest changes. Gemma 3 has the most quirks, but Google's Gemma Scope 2 publishes sparse
autoencoders and transcoders for every layer, so it pays off for the FEAT epic.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| LLM-1 | Attention upgrade: grouped-query attention (`num_kv_heads`), `head_dim` separate from `d_model / num_heads`, optional QKV bias, causal and padding masks, a RoPE layout flag (Hugging Face "rotate half" vs. adjacent pairs), and a position offset | Without these, no current small LLM loads | — | P0 | M | Done, [#67](https://github.com/Joshuaweg/pulsatrix/pull/67) (see below) |
| LLM-2 | A tied LM head that shares the embedding matrix | SmolLM2, Qwen3 and Gemma 3 all tie their embeddings | — | P0 | S || Done, [#68](https://github.com/Joshuaweg/pulsatrix/pull/68) (see below) |
| LLM-3 | Native tokenizers for the target models: [TOK-1 to TOK-3](#tok-tokenizers) | No Python needed to tokenize | — | P0 | M–L | Done through TOK-1 to TOK-3 |
| LLM-4 | Generation: greedy, temperature, top-k and top-p sampling, seeded, with EOS handling | Run the model, not just score it | LLM-1, FND-3 | P1 | S || Done, [#76](https://github.com/Joshuaweg/pulsatrix/pull/76) (see below) |
| LLM-5 | A preallocated KV cache | Generation without recomputing the whole prefix | LLM-1 | P1 | M || Done, [#77](https://github.com/Joshuaweg/pulsatrix/pull/77) (see below) |
| LLM-6 | Golden-logit harness: compare against Hugging Face on real text, fp32, maximum difference under 1e-3 (relative to the position's largest logit above 1) | Catches layout bugs that still "load" | IO-4 | P0 | S || Done, [#81](https://github.com/Joshuaweg/pulsatrix/pull/81) (see below) |
| LLM-7 | AttnLRP parity with LXT on SmolLM2 (per-token relevance correlation above 0.99), including the relevance split across shared key and value heads | The headline result: pulsatrix explains a real LLM and matches the reference | LLM-1, LLM-2, TOK-2, LLM-6 | P1 | M || Done, [#83](https://github.com/Joshuaweg/pulsatrix/pull/83) (see below) |
| LLM-8 | Tuned lens and AtP* (corrected attribution patching) | Better versions of the logit lens and patching that already exist | LLM-1 | P2 | S–M | |
| LLM-9 | Gemma 3 support: sliding-window attention, `(1 + w)` RMSNorm, embedding scaling | Unlocks Gemma Scope 2 dictionaries | LLM-1 | P3 | M || Done, [#91](https://github.com/Joshuaweg/pulsatrix/pull/91) (see below) |
| LLM-10 | Prompt/completion data and scoring: JSONL, batches with the prompt masked out of the loss, log P(completion \| prompt), and the probabilities of single-token choices ("P(True)") | Fine-tuning a model to answer questions, and reading its answers as probabilities | LLM-1 | P1 | S | Done, [#191](https://github.com/Joshuaweg/pulsatrix/pull/191) |


### How the LLM work departed from the plan

- **LLM-1** is configured through one `AttentionConfig` rather than more constructor arguments;
  the old constructor still works and means what it did. It was checked against Hugging Face's
  own `LlamaAttention`, `Qwen2Attention` and `Qwen3Attention` (forward output and input gradient,
  `tools/generate_attention_reference_values.py`), with grouped and multi-query heads, biases,
  QK-Norm, and left and right padding.
  - Grouped-query attention copies each K/V head out to its query heads, as Hugging Face's
    `repeat_kv` does, and sums gradients and relevance back. A shared head's relevance is then the
    total over the query heads that read it, which LLM-7 checks against LXT.
  - Masked scores are set to the lowest float, not `-inf`, so a query with no visible key (left
    padding under a causal mask) gets uniform weights rather than NaN, as in Hugging Face. Their
    gradient and relevance are set to zero, which Hugging Face's additive mask does not do.
  - The position offset only moves RoPE. Under RoPE, scores depend on relative position only,
    so an offset is invisible until queries and keys come from different pieces of the
    sequence. The mask primitive already takes a query offset for the KV cache (LLM-5).
  - `LinearModule` gained a no-bias form, and `TransformerBlock` takes an `AttentionConfig` and
    an RMSNorm epsilon.
- **LLM-2** is a separate `TiedLMHeadModule` that reads an `EmbeddingModule`'s table, rather
  than tensor views (which don't exist yet). It owns no parameters, so the optimizer, freezing and
  checkpoints see the table once, under the embedding's name, and its gradient is the sum of the
  lookup's and the head's. Every LRP rule works on it, with the table transposed as the weight.
- **LLM-4** takes the model as a function from the token sequence to the next token's logits, so
  the KV cache (LLM-5) only has to provide a faster function. The logit processing follows
  Hugging Face's processors and their order exactly and is checked against them. Sampling draws
  from `std::mt19937_64`'s raw output, so a seed gives the same tokens on every platform for the
  same logits. Results carry each token's log-probability under the unprocessed model, which the
  explainers need. Beam search, stop strings and batched generation are not included.
- **LLM-5** caches each layer's keys and values after QK-Norm and RoPE, at the K/V head count, so
  grouped-query heads read their shared head in place instead of the repeated copies the training
  pass makes. Cached passes are inference only: backward and LRP refuse to run after one. The
  generation adapter compares each history with what it has cached and truncates to the shared
  prefix, so a new continuation of the same prompt costs only its new tokens. On CPU (Release), 128
  tokens from a 4-block, 128-wide model took 47 ms instead of 3.3 s. A padding query with no
  visible key can produce different (meaningless) output than in a full pass; real positions
  match.
- **LLM-6** stores each reference as a safetensors file holding token ids and transformers'
  float32 logits (eager attention), with the model's Hub revision and library versions as
  metadata (`tools/golden/make_golden.py`). Tokenization happens in Python, so the harness tests
  the model and not a tokenizer (TOK). `pulsatrix_golden` and `CompareToGolden` compare every logit
  at every position. CI checks the tiny models in `tests/fixtures/hf_tiny`; real models are
  checked locally through `PULSATRIX_GOLDEN_DIR`. On six texts (English, code, numbers, French and
  German, Chinese and Japanese, and emoji and symbols; up to 48 tokens), the largest differences on
  the GPU were 1.3e-4 (Llama-3.2-1B), 2.2e-4 (Qwen3-0.6B), 8.0e-4 (SmolLM2-135M) and 8.3e-4
  (Qwen2.5-0.5B), with no argmax disagreements.
  - Llama 3's `rope_scaling` (the `llama3` and `linear` types) is computed as Hugging Face
    computes it and passed to `RoPEModule` as explicit per-pair frequencies. Other types are still
    refused.
  - The 1e-3 threshold is relative to each position's largest logit when that exceeds 1, so
    |diff| <= 1e-3 * max(1, max |logit|). Qwen2.5's logits reach about 24, and fp32 accumulation
    order alone gave 1.1e-3 absolute (5e-5 relative) on CPU, with no argmax disagreements. A layout
    bug moves logits by about their own size, so it still fails by orders of magnitude.
  - The CPU backend's reference `gemm` was single-threaded and walked the weight matrix by column,
    so a 1B model took more than an hour on CPU. After #82 the CPU run takes 33 s for Llama-3.2-1B,
    and every model passes on both backends.
- **LLM-7** compares pulsatrix with LXT's own AttnLRP (`lxt.efficient`) on the Hugging Face
  models, rather than with LXT's explicit rules written out by hand, so the reference is the code
  people actually run (`tools/golden/make_attnlrp_reference.py`, `pulsatrix_attnlrp`).
  - The existing rules already matched. LLM-7 added the harness and
    `MultiHeadAttentionModule::key_relevance()` / `value_relevance()`.
  - Over the LLM-6 texts, the largest relative difference in token relevance was 4.1e-6
    (SmolLM2-135M), 8.0e-6 (Qwen2.5-0.5B), 1.2e-5 (Qwen3-0.6B) and 2.3e-5 (Llama-3.2-1B). Every
    token and K/V-head correlation was 1.000000, so the bar is well above 0.99.
  - A negative control, plain gradient × input with LXT's patches off, fails with correlations
    below 0.
  - Mutation-checked: dropping the grouped-query sum for V fails every model, and leaving biases
    out of the denominator fails Qwen2.
  - Token ids come from the Python tokenizer, as in LLM-6, so parity didn't wait for TOK-2. The
    per-word display that needs TOK-2 belongs with VIZ-6a.
  - Relevance at the output is the logit (unit gradient in LXT's gradient × input). LXT's README
    calls `logit.backward(logit)`, which multiplies every relevance by the logit again. A
    per-text scale like that leaves correlation unchanged, so the harness also reports the largest
    relative difference.
  - LXT 2.1 needs two shims under transformers 5; they are described in the generator and in
    `docs/interpretability/lrp.md`.

- **LLM-9** runs Gemma 3 (the text model, `gemma3_text`), checked on Gemma 3 270M and on a tiny
  fixture. Gemma 1 and 2, and logit softcapping, are still refused by name.
  - **The pieces:**
    - sliding-window attention, a window parameter on the attention mask on every backend,
      including the KV-cache path
    - each layer type's own RoPE base, with scaling only on full-attention layers, read from both
      the older flat fields and the newer nested `rope_parameters`
    - `query_pre_attn_scalar` as the score scale
    - a GeGLU MLP (`ElementwiseOp::GeluTanh`, written once for CPU and GPU)
    - `(1 + w)` RMSNorms, kept as an offset so the stored weight stays the checkpoint's
    - sandwich norms, and embeddings scaled by `sqrt(hidden_size)`
  - **Results on Gemma 3 270M:**
    - logits within 1.6e-4 of `transformers` on CPU (4.6e-6 relative) and 1.2e-4 on the GPU
    - greedy generation identical for 24 tokens
    - AttnLRP matching LXT's own Gemma 3 patch (largest relative difference 5.5e-5, correlation
      1.000000)
  - **The real model's window (512) is longer than the golden texts**, so the tiny fixture checks
    the window: 4 layers (sliding, sliding, full, sliding) with a 3-token window,
    `query_pre_attn_scalar` 12, RoPE base 100 on sliding layers and linear scaling on the full one,
    and norm weights drawn around 0.
  - **Mutation-checked:** removing the `(1 + w)`, the embedding scale, the window, the sandwich
    norms, the per-layer-type RoPE base or the score scale each fails the tiny fixture's logits,
    golden and AttnLRP tests.
  - **Config bugs fixed:** `attn_logit_softcapping: null` (off) was reported as unsupported, and
    `layer_types` must now name one type per layer.

### Follow-ups the LLM work surfaced

| Follow-up | Belongs with |
|---|---|
| Llama 3's `rope_scaling` changes the low RoPE frequencies at every position, so Llama-3.2 logits need it even on short text || Done in LLM-6 |
| `SwiGLUModule` without biases: Llama-family MLPs have none, and IO-4's strict mode fails on unmapped keys | Done in IO-4 |
| Gemma 3's `query_pre_attn_scalar` replaces the `1/sqrt(head_dim)` scale | Done in LLM-9 |
| Grouped-query attention materializes the repeated K and V; index the shared head inside the matmul instead | HIP-6 |
| The CPU `gemm` is a single-threaded i-j-p loop that strides down the weight matrix; reorder to i-p-j (same summation order per element) and thread over rows | Done in [#82](https://github.com/Joshuaweg/pulsatrix/pull/82): i-p-j, threaded over columns; Llama-3.2-1B's golden run takes 33 s instead of more than an hour |

## TOK: Tokenizers

pulsatrix has one tokenizer today: a lowercasing whitespace and punctuation splitter that builds
a word-level vocabulary. That is enough for the toy text examples and for nothing else. The v1.2
target models use four different pipelines, read from their `tokenizer.json` files (2026-10-04):

| Model | Normalizer | Pre-tokenizer | Model | Decoder |
|---|---|---|---|---|
| SmolLM2-135M | none | individual digits, then byte-level with the GPT-2 regex | BPE, 49k | byte-level |
| Qwen2.5, Qwen3 | NFC | Qwen regex (single digits), then byte-level | BPE, 151k | byte-level |
| Llama 3.2 | none | Llama 3 regex (`\p{N}{1,3}`), then byte-level | BPE, 128k, `ignore_merges` | byte-level |
| Gemma 3 | spaces to `▁` | none in effect | BPE, 262k, byte fallback | `▁` to space, bytes, fuse |
| BERT | lowercase, clean, CJK spacing | BERT punctuation split | WordPiece, `##` | WordPiece |
| gpt-oss, Mistral Nemo | none | o200k regex (splits on letter case and combining marks), then byte-level | BPE, 200k / 131k | byte-level |
| DeepSeek-V3 | — | digit groups, CJK runs, then its own regex, then byte-level | BPE, 128k | byte-level |
| T5 | precompiled SentencePiece charsmap | whitespace, `▁` | Unigram | `▁` |

OpenAI's tokenizers (`cl100k_base` for GPT-3.5 and GPT-4, `o200k_base` for GPT-4o and later) are
byte-level BPE too, distributed as `tiktoken` files. Anthropic doesn't publish Claude's tokenizer;
the only exact count is its token-counting API, which the Anthropic provider (AGT-3) can use for
budgets.

Byte-level BPE is nearly universal, and what differs between families is the regex that splits
text before BPE runs. So TOK-2 runs those regexes with a small engine rather than one hand-written
pre-tokenizer per family. "A byte-level BPE tokenizer" covers SmolLM2, Qwen and Llama but not Gemma 3, which LLM-9 and
FEAT need. The plan is the same component pipeline Hugging Face `tokenizers` uses (normalizer,
pre-tokenizer, model, post-processor, decoder), read from `tokenizer.json`, so each new model
family is a few components rather than a new tokenizer.

Every tokenizer returns character offsets with its ids. Explanations are made per token but read
per word: the token relevance view (VIZ-6a), AttnLRP on text (LLM-7) and agent tool-choice
attribution (AGT-7) all need to map a token back to its span of the input, and to merge subword
scores into word scores.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| TOK-1 | A `Tokenizer` interface: `encode` returns ids, token strings, character offsets and a special-token mask; `decode` returns text. Added tokens (special tokens such as `<\|im_start\|>`) are split out before anything else runs. The current tokenizer becomes the `WordLevel` model with a whitespace pre-tokenizer, and a byte tokenizer (256 ids plus specials) and a character tokenizer join it | One interface for every model, and offsets for every explanation | — | P0 | S || Done, [#84](https://github.com/Joshuaweg/pulsatrix/pull/84) (see below) |
| TOK-2 | Byte-level BPE from `tokenizer.json`, with a small regex engine for the Split pre-tokenizer: alternation, character classes with Unicode categories (`\p{L}`, `\p{Lu}`, `\p{M}`, `\p{N}`…) over a generated category table, ranges, quantifiers, `(?i:…)` and the `(?!\S)` lookahead; `std::regex` can't match Unicode categories. Also digit splitting, an NFC normalizer from generated Unicode tables, both merge formats (`"a b"` strings and `["a", "b"]` pairs), `ignore_merges`, and template post-processing (BOS and EOS). It passes when ids match Hugging Face on a 10,000-line multilingual corpus for SmolLM2, Qwen2.5, Llama 3.2 and gpt-oss | Any byte-level BPE model loads without new code: SmolLM2, Qwen, Llama, gpt-oss, Mistral, DeepSeek, Phi-4 | TOK-1 | P0 | M || Done, [#85](https://github.com/Joshuaweg/pulsatrix/pull/85) (see below) |
| TOK-3 | SentencePiece-style BPE: byte fallback (`<0x41>` tokens), `▁` replacement, `fuse_unk`, and the matching decoder chain. It passes the same corpus test for Gemma 3 | Gemma 3 and Gemma Scope 2 (LLM-9, FEAT) | TOK-2 | P1 | S || Done, [#90](https://github.com/Joshuaweg/pulsatrix/pull/90) (see below) |
| TOK-4 | Word-level aggregation: merge per-token scores (relevance, attributions, probe outputs) into per-word scores using the offsets, by sum, mean or maximum | Explanations people can read | TOK-1 | P1 | S || Done, [#86](https://github.com/Joshuaweg/pulsatrix/pull/86) (see below) |
| TOK-5 | WordPiece (BERT normalizer and pre-tokenizer, `##` continuation) | BERT-family encoders, the most common models in XAI papers and tutorials | TOK-1 | P2 | S | |
| TOK-6 | A byte-level BPE trainer that writes `tokenizer.json`, so a model trained from scratch in pulsatrix gets a real subword vocabulary that Hugging Face can also load | Small models trained on your own corpus | TOK-2 | P2 | M | |
| TOK-7 | Unigram (SentencePiece) with the precompiled charsmap normalizer | T5, ALBERT, XLNet and mBART | TOK-1 | P3 | M | |
| TOK-8 | A `.tiktoken` loader (base64 token and rank per line; merge priority is the rank of the merged token) with OpenAI's `cl100k_base` and `o200k_base` patterns, checked against `tiktoken` | Count and inspect tokens exactly as GPT models see them, with no Python | TOK-2 | P2 | S | |

Not planned: SentencePiece `.model` protobuf files (every target model also ships
`tokenizer.json`) and a local Claude tokenizer (not public).

### How the TOK work departed from the plan

- **TOK-1** is one concrete `TextTokenizer` built from components (`text_tokenizer.hpp`), as Hugging
  Face's `Tokenizer` is, rather than an interface each tokenizer implements. The word-level, byte
  and character tokenizers are factory functions (`tokenizer_components.hpp`).
  - Offsets are UTF-8 byte offsets into the input, not characters. A token's source is then a plain
    substring. A byte-level token inside a multi-byte character covers just its own bytes.
  - `NormalizedString` records each byte's origin, so normalizers and pre-tokenizers that change
    text (NFC, byte-level mapping in TOK-2) keep offsets.
  - `Tokenizer::Tokenize` stays as it is for `TextDataset` and existing vocabularies. The new
    word-level tokenizer matches it on ASCII. It keeps a non-ASCII character as one token, where
    `Tokenize` splits it into bytes.
  - Added tokens are matched in the raw text, longest first. Hugging Face can also match them after
    normalization (`normalized: true`). No target model needs that, so the loader refuses it when
    there is a normalizer.
- **TOK-2** loads `tokenizer.json` (`LoadTokenizerJson`) with NFC, the Split, Digits, ByteLevel and
  Sequence pre-tokenizers, BPE, the ByteLevel and TemplateProcessing post-processors and the
  ByteLevel decoder. Anything else is refused by name.
  - **Parity:** on a 10,000-line corpus, ids and decoded text match `tokenizers` 0.23 exactly for
    SmolLM2-135M, Qwen2.5, Qwen3, Llama 3.2 and gpt-oss. That is 50,000 encodings, about 1.3 s per
    tokenizer for the whole corpus. The corpus is the 90 CI stress lines, the UDHR in about 530
    languages (downloaded, not committed) and seeded mixtures of the two.
  - **CI fixtures:** CI uses each model's real pipeline with a small trained vocabulary
    (`tools/tokenizers/make_tokenizer_reference.py tiny`), about 140 KB each. The Llama and
    gpt-oss fixtures add whole words no merge reaches, so `ignore_merges` is exercised.
    Mutation-checked: removing NFC, `ignore_merges` or the exact `\s` set fails a test.
  - **Regex engine:** `UnicodeRegex` is a backtracking matcher over code points with Oniguruma's
    leftmost-first semantics. `\s` is White_Space, as in Oniguruma, checked against `tokenizers`
    on the edge cases (U+001C to U+001F, U+0085, U+00A0, U+200B, U+FEFF).
  - **Unicode tables:** categories and NFC data are generated from Unicode 15.0, the version of the
    Oniguruma `tokenizers` bundles (`tools/unicode/generate_unicode_data.py`).
  - **Offsets:** they are compared exactly on lines that round-trip. On other lines, Hugging
    Face's are positional: a composed character gets only its first source character,
    characters after a canonical reordering get their neighbours' spans, and tokens after a
    character the vocabulary lacks (SmolLM2 has no byte 0x1D) shift left. pulsatrix keeps each
    byte's actual source, and the harness reports those lines separately.
  - **JSON parser:** duplicate keys are now found with a hash set past 32 keys. The old scan was
    quadratic, about 2×10¹⁰ comparisons for gpt-oss's 200k-entry vocabulary.
- **TOK-3** (`sentencepiece_bpe.hpp`) adds the SentencePiece-style pieces. It covers spaces as
  `▁` through the Replace and Prepend normalizers or the newer Metaspace pre-tokenizer, BPE byte
  fallback and fused unknown tokens, and the ByteFallback, Replace, Strip, Metaspace and Sequence
  decoders.
  - Decoders became chains, as in Hugging Face: `decode_chain` maps a token list to a token list.
    The TOK-2 decoders are unchanged.
  - **Parity:** Gemma 3, TinyLlama (the Llama 2 format) and Zephyr (Mistral 7B's) match
    `tokenizers` exactly on the 10,000-line corpus, in ids, offsets and decoded text.
  - **Prepend offsets:** a prepended `▁` that becomes a token of its own now gets the first
    character's span, as Hugging Face's `NormalizedString::prepend` gives it. That holds for the
    Prepend normalizer, Metaspace and ByteLevel's `add_prefix_space`. Found by tightening the
    harness: reference lines are excused from exact offsets only where NFC-style Unicode
    normalization changed them, no longer for any normalizer.
  - **Metaspace decoder:** Hugging Face drops every `▁` in the first token, not only the one it
    added, so pulsatrix does too.
  - **CI fixtures:** Gemma 3 and TinyLlama, plus variants no target uses: Gemma 3 without byte
    fallback (fused unknown tokens) and the Metaspace form with and without splitting. Each has
    a small alphabet, so byte fallback runs constantly.
  - **Mutation-checked:** removing byte fallback, `fuse_unk` or the Prepend offset rule fails the
    fixtures that use it.
- **TOK-4** (`AggregateToWords`, `word_scores.hpp`) takes words from the text, not from the
  tokenizer, so every tokenizer gives the same words.
  - A token across several words splits its score by the bytes it has inside each. The rule
    itself is our own choice. `Sum` therefore conserves the total, with the words plus
    `unassigned` adding up to the tokens' total. That is checked on every line of the
    tokenizer corpus, through Llama 3.2's pipeline with its BOS token.
  - `MaxAbs` joins the planned sum, mean and maximum. Signed attributions need it, because `Max`
    hides strong negative evidence.
  - On SmolLM2, AttnLRP for " Paris" after "The Eiffel Tower is located in the city of" puts
    +4.09 on "Eiffel"; the next largest word is +0.30.

## XAI: Question-driven explainability framework

This epic builds two frameworks into the library:

- **Four reasons to explain** (Adadi and Berrada, 2018): to *justify* a decision, to *control*
  the model (find its flaws), to *improve* it, and to *discover* something new from it.
- **Nine question categories** (Liao, Gruen and Miller, CHI 2020): Input (data), Output,
  Performance, How (global), Why, Why not, What if, How to be that (a different prediction), and
  How to still be this (the same prediction).

You state the question and the reason. Pulsatrix picks the explainers that answer that question,
runs the checks that reason requires, and returns a report that says what the result does and
doesn't support.

| Question | Primary method | Status in pulsatrix |
|---|---|---|
| Why | LRP composites, Integrated Gradients | Have |
| Why not | Contrastive LRP (relevance of logit P minus logit Q) | Have |
| What if | PDP, ICE, ALE, local and global (Morris, Sobol) sensitivity, occlusion, re-running with an edited input | Have ([CFS](#cfs-counterfactuals-and-sensitivity)) |
| How (global) | Global surrogate tree, PDP, TCAV, CRP | Have |
| How to be that | Counterfactual search | Have: gradient-based, model-agnostic and diverse sets ([CFS](#cfs-counterfactuals-and-sensitivity)) |
| How to still be this | Anchors | Have |
| Performance | Metrics, calibration, per-slice error, uncertainty | Have (KS-3): metrics, calibration, per-slice error, uncertainty, conformal prediction |
| Input (data) | Dataset statistics, nearest training examples, data attribution | Partial; INT-1, KS-5 |
| Output | Output schema and label documentation | Template only |

The reason changes the defaults:

- **Justify:** faithfulness and stability metrics are required, and the report carries
  uncertainty.
- **Control:** the model-randomization test and per-slice error are required.
- **Improve:** attributions are aggregated over the dataset to surface spurious features.
- **Discover:** concept and featurizer tools run, each with a random-model baseline.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| XAI-1 | `XaiQuestion` (9 values) and `XaiReason` (4 values), and a `capabilities()` declaration on every explainer | Machine-readable "what this explainer answers" | — | P0–P1 | S | Done, [#156](https://github.com/Joshuaweg/pulsatrix/pull/156) |
| XAI-2 | `ExplanationPlanner::plan(question, reason, model_traits)`, returning ranked explainers and the checks that must run. Optional, and never hides the direct explainer APIs | The framework users actually call | XAI-1 | P1 | M | Done, [#160](https://github.com/Joshuaweg/pulsatrix/pull/160) |
| XAI-3 | An `Explanation` report: the attribution plus question, reason, method, settings, metric results and caveats. Caveats are filled in automatically from known failure modes | Explanations that say what they don't support | XAI-2 | P1 | M | Done, [#161](https://github.com/Joshuaweg/pulsatrix/pull/161) |
| XAI-4 | The missing explainers: a global decision-tree surrogate with a fidelity score, local fidelity output for LIME, Anchors, prototypes from nearest neighbors, and pertinent negatives | Covers How to still be this and How (global); counterfactuals moved to CFS | XAI-1, INT-1 | P1 | M each | Done: surrogate tree and LIME fidelity, [#162](https://github.com/Joshuaweg/pulsatrix/pull/162); Anchors, [#163](https://github.com/Joshuaweg/pulsatrix/pull/163); prototypes, ProtoDash and CEM, [#164](https://github.com/Joshuaweg/pulsatrix/pull/164) |
| XAI-5 | Explanation-quality metrics in the Quantus families: deletion and insertion curves (with the ROAD correction), the model-parameter randomization test, sparseness and complexity | Today pulsatrix has conservation and stability checks only | — | P0 | M | Done, [#53](https://github.com/Joshuaweg/pulsatrix/pull/53) |
| XAI-6 | `NullModelBaseline`: re-run any explainer, probe or featurizer on a re-initialized copy of the model and report the difference | The baseline rule above, as one call | FND-1 | P0 | S–M | Done, [#54](https://github.com/Joshuaweg/pulsatrix/pull/54) |

### How the XAI work departed from the plan

- **XAI-1.** The explainers are separate classes and free functions with different signatures,
  so the declarations live in one catalog, `ExplainerCatalog()`, and not in a method on each
  explainer. The eight classes with an `explain()` method return their entry from a static
  `capabilities()`. A declaration also says the explainer's scope, the least model access it needs,
  and the inputs it takes, which XAI-2 matches against the model. Three questions have no explainer
  yet: Output, Performance (KS-3) and How to still be this (Anchors, XAI-4). A test checks that
  each declared entry point is declared in its header.
- **XAI-2.** The planner reads the catalog and runs nothing, as the item asked: it returns the
  explainers ranked, the checks with the calls that run them, the explainers it excluded and why,
  and warnings for what it can't deliver. Ranking took four facts the XAI-1 declarations didn't
  have, so they were added to `ExplainerCapabilities`:
  - `attribution`: it returns an `Attribution`;
  - `complete`: its attributions add up to the output;
  - `needs_base_model`;
  - `max_features`: KernelSHAP enumerates every coalition, so it takes at most 20 features.

  `ModelTraits` gained `has_dataset`, `can_reinitialize`, `has_base_model` and `features`, the
  facts that decide whether a global explainer or a check can run. Control's per-slice error is
  listed as required but unavailable until KS-3, so every Control plan is incomplete and says
  so. A `pulsatrix_plan` command-line tool prints the plan as text or JSON.
- **XAI-3.** `BuildExplanation` runs the checks, not just lists them: it takes an explanation
  function, a prediction function and the Module, and runs every planned check it can on one
  input. Pass and fail needed thresholds the item didn't give, so each is an option with a
  default, and the report records the values used:
  - faithfulness is insertion minus deletion AUC against 19 random orderings, passing at p ≤ 0.05;
  - stability needs a Spearman correlation of at least 0.8, between repeated runs and under 1% noise;
  - conservation allows a 5% gap;
  - randomization and the null model pass at a correlation of at most 0.5.

  Caveats come from the report alone (`DeriveCaveats`). They are blocking when a required check
  failed or didn't run, or the planner excluded the method; a report is usable for its reason
  only when none is. Explainers that don't return an attribution report checks run elsewhere
  through `ReportExplanation`. On the test MLP, KernelSHAP passes every Justify check but just
  fails randomization (0.51), because the input's magnitudes dominate the ranking, as Adebayo et
  al. found for gradient × input.
- **XAI-4, surrogate tree and LIME fidelity.** The tree is CART grown the way scikit-learn grows
  it, so it is checked node by node against `DecisionTreeClassifier` and `DecisionTreeRegressor`.
  scikit-learn breaks ties between features at random and pulsatrix by the lower index. With 80
  rows, deep classification nodes tied often enough to change scikit-learn's tree between random
  states, so the reference trees use 200 rows, where they don't change. Fidelity is measured on a
  held-out 30%, and the planner lists it as the tree's own check. On sin(4x₀) + cos(3x₁)·x₂, no
  readable depth reaches the 85% falsifier: held-out R² is 0.78 at depth 4 and 0.84 at depth 8,
  with 61 leaves. LIME's local fidelity is the weighted R² of its surrogate, without an intercept,
  so it can be negative. XAI-3 warns below 0.8.
- **XAI-4, Anchors.** The predicates are the reference implementation's for ordinal features:
  half-lines at the quartiles that contain the input. Whole quartile bins were tried first. On
  x0 > 0 and x1 > 0, they gave a rule covering 4% of the data where the half-lines cover 26%.
  The search is the paper's, a beam search with KL-LUCB, but the acceptance is stricter. The
  reference accepts a rule whose precision bound is within 0.05 of the threshold. On a model
  where one predicate had true precision 0.925, that let 22 of 50 seeds return that predicate plus
  an irrelevant one. Requiring the bound to reach the threshold fixed every seed, for about 2.5
  times the model calls. Anchored features are sampled independently, as the reference does when
  too few rows satisfy the whole rule.
- **XAI-4, prototypes and pertinent negatives.** "Prototypes from nearest neighbors" became
  two calls:
  - `FindPrototypes`, the nearest examples with the input's class and the nearest without;
  - `ProtoDash`, from the research notes: greedy, with the weights re-fitted by non-negative
    coordinate descent.

  Pertinent negatives brought pertinent positives with them, since the method (CEM) finds
  both. CEM runs through an `ExplainerContext`, like the gradient counterfactual. On linear
  models it reaches the elastic net's optimum to four decimals. The paper's autoencoder term is
  left out, so nothing keeps a pertinent negative on the data manifold.
- **XAI-5.** The metrics take a prediction function and a finished attribution, so they work with
  any explainer. ROAD's imputation solves every removed pixel jointly as the weighted mean of its
  neighbors, plus seeded noise. Sparseness and complexity score an all-zero attribution as 0,
  where Quantus returns NaN.
- **XAI-6.** `NullModelBaseline` is a template over any analysis and any result type, not just
  explainers. Re-initialization draws each tensor from N(0, σ) with that tensor's own σ, keeps
  frozen flags and leaves buffers alone. XAI-5's randomization test was rebuilt on its
  `ParameterSnapshot` and `ReinitializeParameters`. Both use a portable random generator, so
  results match on Linux and Windows.

### Follow-ups the XAI work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Per-pixel aggregation across channels; metrics treat each input element as a feature today. XAI-3 reports it as a caveat on image explanations | XAI-5 | VIZ-2 |
| Quantus's localisation, robustness and axiomatic families | XAI-5 | KS-4 (robustness), or its own item |
| A built-in plain-linear-probe comparison, the second half of the baseline rule | XAI-6 | Done in INT-3 (`CompareToBaseline`) |
| Running the null-model baseline and the metrics from the report planner | XAI-6 | Done in XAI-3 (`BuildExplanation`) |
| Input kinds finer than `Any`. LRP, Saliency and Integrated Gradients are declared for any input, but they run through an `ExplainerContext`, not a `CausalLM`, so the planner offers them to language models too | XAI-2 | An XAI-1 revision |
| Faithfulness for token input: deletion fills token ids with a value, which is another token. A report on a language model needs removal in embedding space or by a mask token; XAI-3 marks it as a warning | XAI-3 | XAI-1 revision, with the input kinds |
| An explanation report on a real model in a recipe | XAI-3 | Done, [#166](https://github.com/Joshuaweg/pulsatrix/pull/166): [Can I trust this explanation?](../recipes/interpretability/can_i_trust_this_explanation.md) |
| A view for the `pulsatrix.explanation.v1` document | XAI-3 | VIZ |
| Faithfulness removes features the way removal-based explainers (KernelSHAP, occlusion) do, so it favors them over AttnLRP by construction. A second removal operation, or a gradient-based faithfulness metric, would show whether the ranking holds | The SmolLM2 recipe | XAI-5 revision |
| The plan as an MCP tool, so agents can ask which explainer to run | XAI-2 | AGT-5 |
| A tree view for the `pulsatrix.surrogate_tree.v1` document; today it is text (`DescribeSurrogateTree`) and JSON | XAI-4 | VIZ |
| CEM's autoencoder term, which keeps pertinent negatives on the data manifold, for images | XAI-4 | Its own item, with a trained autoencoder |
| ProtoDash checked against AIX360's implementation; today it is tested on clusters with known answers | XAI-4 | A test fixture |

## CFS: Counterfactuals and sensitivity

Two of the nine questions had almost nothing behind them. "What if" had PDP only; the table above
used to claim ICE, which pulsatrix never had. "How to be that" had nothing. This epic covers both,
model-agnostic where it can be (a prediction function, like LIME and PDP), and each method ships a
`pulsatrix.<kind>.v1` document (VIZ-1) and an SVG view (VIZ-2).

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| CFS-1 | ICE: one curve per instance, centered ICE (c-ICE) and derivative ICE, plus two-feature partial dependence. View: PDP over ICE lines, and a 2-D PDP heatmap. Checked against scikit-learn's `partial_dependence` | PDP averages away heterogeneity; ICE shows it. Two-feature PDP shows interactions | — | P0 | S || Done, [#69](https://github.com/Joshuaweg/pulsatrix/pull/69) (see below) |
| CFS-2 | ALE (accumulated local effects), first order, with quantile bins. Checked against PyALE | PDP reads the model at impossible inputs when features are correlated; ALE doesn't | CFS-1 | P1 | S || Done, [#72](https://github.com/Joshuaweg/pulsatrix/pull/72) (see below) |
| CFS-3 | Local sensitivity: move each input feature by ±δ (absolute or in units of the background's spread) or across its range and record the output change; occlusion with patches for images and spans for sequences. Views: a tornado chart, and the occlusion map through the heatmap renderer | "Which inputs is this prediction sensitive to, and how much?" with no gradients and no surrogate | — | P0 | S || Done, [#70](https://github.com/Joshuaweg/pulsatrix/pull/70) (see below) |
| CFS-4 | Global sensitivity: Morris elementary effects (μ\*, σ) and Sobol first-order and total indices (Saltelli sampling, Jansen estimators) with bootstrap confidence intervals. Views: μ\*–σ scatter, Sobol bars with error bars. Checked against SALib | Which inputs drive the output over the whole input space, and which interact | — | P1 | M || Done, [#73](https://github.com/Joshuaweg/pulsatrix/pull/73) (see below) |
| CFS-5 | Gradient counterfactual (Wachter): the nearest input that reaches a target class or value, distance weighted by each feature's median absolute deviation, with immutable features, bounds, and integer or categorical features. Reports validity, proximity (L1, L2) and sparsity. View: what changed, feature by feature | "How to be that", the most requested missing explainer | — | P0 | M || Done, [#71](https://github.com/Joshuaweg/pulsatrix/pull/71) (see below) |
| CFS-6 | Model-agnostic counterfactual: growing spheres, for models with no gradient | Counterfactuals for any prediction function | CFS-5 | P1 | S || Done, [#74](https://github.com/Joshuaweg/pulsatrix/pull/74) (see below) |
| CFS-7 | Diverse counterfactuals (DiCE: a determinantal diversity term) and a plausibility score (distance to the k nearest background instances). | One counterfactual hides the other ways to change the outcome; implausible ones mislead | CFS-5 | P1 | M || Done, [#75](https://github.com/Joshuaweg/pulsatrix/pull/75) (see below) |

Every item runs on a re-initialized model too (rule 1): sensitivity that looks the same on a random
network says nothing about what the model learned.

### How the CFS work departed from the plan

- **CFS-1.** ICE takes a prediction function and a background set, like `PDP`; the ICE average
  equals `PDP`'s curve exactly. The document holds the raw curves only, and the centered and
  derivative views are computed when drawn, so every renderer agrees on them. The derivative
  uses `numpy.gradient`'s formula, which handles uneven grids such as the percentile grids
  `FeatureGrid` builds. The SVG helpers moved to an internal header shared by the new views.
- **CFS-2.** ALE follows PyALE 1.2.0 (and R's ALEPlot) exactly: its type-1 quantile edges, bins
  closed on the right, and centering by the count-weighted midpoint effect. It draws through the
  partial dependence document, which gained a `method` field (`"ale"`); a document without it
  still reads as partial dependence.
- **CFS-3.** The bounds are separate from the sweep (`DeltaBounds`, `ScaledDeltaBounds`,
  `RangeBounds`), so ±δ and range sensitivity are one function. `Occlusion` follows Captum 0.9's
  rules exactly, including the cropped last window, and returns an ordinary `Attribution`, so the
  existing heatmap view draws it. The tornado chart gives each feature two bars, high and low,
  rather than one two-colored bar, because both values often move the output the same way.
- **CFS-4.** The analyzers are separate from the samplers (`AnalyzeMorris`, `AnalyzeSobol`), so
  they are checked against SALib 1.6 on SALib's own samples, digit for digit. The samplers use
  plain pseudo-random numbers from `std::mt19937_64` (whose output the standard fixes) instead of
  SALib's Sobol sequence, and are checked against the Ishigami function's analytic indices.
  Bootstrap intervals use the same generator, so they match SALib's in size only. Second-order
  Sobol indices are not computed.
- **CFS-5** uses proximal gradient descent (a gradient step on the prediction hinge, then
  soft-thresholding toward the input) rather than plain gradient descent on the L1 distance,
  so unneeded features stay exactly unchanged; on a linear model it finds the L1-optimal
  counterfactual, which the tests check in closed form. The prediction loss is a hinge on the
  outputs (Carlini and Wagner's form) rather than Wachter's squared error, so it is zero once the
  target is reached. Snapping a one-hot group can undo a change the search made only partway, so
  if it does, each category of each group is tried and the nearest valid one kept.
- **CFS-6** refines the growing-spheres point with the paper's own feature selection (features put
  back, smallest change first, while the target still holds) rather than the evolutionary module:
  that already gives sparse answers, and the module would add a second search with its own
  settings. Both searches now share one implementation of the constraints, the final rounding and
  snapping, and the metrics.
- **CFS-7** maximizes the log-determinant of DiCE's kernel instead of the determinant (same
  maximizer, gradients that don't vanish as the set grows) and adds DiCE's post-hoc sparsity step.
  It reports DiCE's set metrics (validity, diversity, count diversity) but was not run against the
  DiCE package itself: DiCE's random restarts and optimizer make digit-level comparison
  meaningless. Its tests check the property instead, and fail when the diversity term is removed.
  The set view is a grid of the counterfactuals, not a new document kind: it takes several
  counterfactual documents, as the beeswarm takes several attributions.

## INT: Embedding and representation analysis

**Complete** (2026-10-11, PRs [#131](https://github.com/Joshuaweg/pulsatrix/pull/131) to
[#139](https://github.com/Joshuaweg/pulsatrix/pull/139)). The user guides are
[Analyzing representations](../mechanistic-interpretability/representations.md) and
[Probes and concepts](../mechanistic-interpretability/probes-and-concepts.md); CRP is in
[LRP](../interpretability/lrp.md#concepts-concept-relevance-propagation).

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| INT-1 | Nearest neighbors and mutual nearest neighbors over embeddings or activations, with optional mean-centering | The cheapest useful embedding tool; also a cross-model alignment score | FND-3 | P0 | S | Done, [#132](https://github.com/Joshuaweg/pulsatrix/pull/132) (see below) |
| INT-2 | Linear CKA (debiased) | Compare layers across models, training runs and backends | — | P0 | S | Done, [#131](https://github.com/Joshuaweg/pulsatrix/pull/131) (see below) |
| INT-3 | Control tasks for `LinearProbe` (selectivity = probe accuracy minus control accuracy) | High probe accuracy can come from the probe, not the representation | — | P0 | S | Done, [#133](https://github.com/Joshuaweg/pulsatrix/pull/133) (see below) |
| INT-4 | Anisotropy, effective rank and TwoNN intrinsic dimension | Explains why raw cosine similarity misleads; one number per layer | INT-1 | P1 | S | Done, [#134](https://github.com/Joshuaweg/pulsatrix/pull/134) (see below) |
| INT-5 | PCA projections | 2D and 3D views, steering directions, preprocessing for TDA | FND-4 | P1 | M | Done, [#135](https://github.com/Joshuaweg/pulsatrix/pull/135) (see below) |
| INT-6 | TCAV (with significance against random concepts) and Concept Relevance Propagation | Concept-level explanations, and CRP reuses pulsatrix's LRP rules | INT-3 | P1 | M | Done: TCAV [#136](https://github.com/Joshuaweg/pulsatrix/pull/136), CRP [#137](https://github.com/Joshuaweg/pulsatrix/pull/137) (see below) |
| INT-7 | RSA and SVCCA | Mostly covered by CKA | FND-4 | P2 | — | Done, [#138](https://github.com/Joshuaweg/pulsatrix/pull/138) (see below) |
| INT-8 | UMAP and t-SNE: export the data only, don't implement | Expensive, and they distort distances and cluster sizes | VIZ-1 | P3 | — | Done, [#139](https://github.com/Joshuaweg/pulsatrix/pull/139) (see below) |

### How the INT work departed from the plan

- **INT-8** follows the plan in `embedding_export.hpp`: export, not an implementation.
  - **The formats:**
    - `.npy` (`SerializeNpy`, `WriteNpy`) for umap-learn, openTSNE and scikit-learn. It matches
      numpy's own files byte for byte.
    - The Embedding Projector's `vectors.tsv` and `metadata.tsv`, which run UMAP and t-SNE in
      the browser.
    - `ExportEmbeddings()` writes all three.
  - **Added beyond the plan: the way back.**
    - `ParseNpy()` and `ReadNpy()` read float32 or float64 in C or Fortran order, in format
      versions 1 to 3. They're checked against files numpy wrote
      (`tools/generate_npy_fixtures.py`) and fuzzed (`tools/fuzz/npy_fuzz.cpp`, 4 million inputs
      under ASan and UBSan).
    - `MakeProjectionDocument(coordinates, method)` makes the coordinates a projection document.
  - **The views say what's distorted.** On a UMAP or t-SNE document the SVG and HTML views say
    that neighbors are kept but distances, cluster sizes and densities aren't. Before, the HTML
    subtitle said distances on the page were distances in the projection, which is true only
    for PCA.

- **INT-7** adds RSA and SVCCA to `representation_similarity.hpp`, next to CKA.
  - **RSA:** `RepresentationalDissimilarity()` (correlation, Euclidean or cosine distance, stored
    in scipy's `pdist` order), `CompareRdms()` (Spearman or Pearson) and `Rsa()`.
  - **Added beyond the plan: `RsaPermutationTest()`,** the Mantel test RSA uses. A correlation's
    own p-value is wrong for RDMs, whose entries aren't independent. Unrelated representations
    reach p < 0.05 in 3 of 40 trials in the tests (2 expected; the test allows 6).
  - **SVCCA:** `Svcca()` keeps 99% of the variance by scikit-learn's rule, or a fixed number of
    directions, and `CanonicalCorrelations()` is plain CCA.
  - **Checked against** numpy transcriptions of scipy's definitions (scipy isn't in the pinned
    image) and a numpy SVCCA that gets the correlations by QR, as Kornblith et al.'s notebook
    does; pulsatrix uses eigendecompositions. They agree to 1e-12 and 1e-9.
  - **A reference case that had to change:** the first wide example had singular values equal to
    seven digits, so its "top 8 directions" were arbitrary and the two implementations agreed
    only to 1e-8. The case is now low rank plus noise, with the gap asserted in the generator.
  - **SVCCA refuses** when the kept directions add up to the number of inputs, where some
    correlations are 1 whatever the data. Its upward bias with fewer inputs is measured and
    documented: 0.50 for unrelated representations with 60 inputs, 0.09 with 2,000.
  - **Not done:** PWCCA (Morcos et al., 2018), whose weighting couldn't be checked against its
    package here.

- **INT-6** is split in two. TCAV comes first, in `tcav.hpp`; Concept Relevance Propagation
  follows in its own PR.
  - **The functions:**
    - `TrainCav` uses logistic regression (Kim et al.'s choice) or a difference of means, with
      held-out accuracy.
    - `ConceptualSensitivities` and `TcavScore`.
    - `LayerActivations` and `LayerGradients` for `ExplainerContext` models.
    - `RunTcav` runs the significance test against random concepts.
  - **No t-test existed,** so `StudentTTest` was added: pooled variance and two-sided, as
    scipy's `ttest_ind` defaults. Its p-values match the t distribution's closed forms for 2
    and 4 degrees of freedom to 1e-12, and the tabled 5% point for 18.
  - **The falsifier** is a network whose class logit is 2 h0 − h1. Concepts that raise h0 or
    h1 score 1 and 0, both significant. A separable concept the logit ignores isn't.
  - **A trap it found:** a concept's CAVs all share its examples. With 30 of them, an ignored
    concept passed the test in 8 of 40 trials, against 2 expected; with 300, in none. This is
    documented and tested.
  - **Not covered:** the language models, which don't expose gradients at an intermediate
    layer.
  - **CRP**, in `concept_relevance.hpp`:
    - **The functions:**
      - `LayerRelevance` and `ChannelRelevance`.
      - `ConditionalHeatmaps`, with masks on one layer or several.
      - `ConceptReferenceSamples`, by relevance or activation.
    - **What it needed:** `ExplainerContext::relevance_pass_through()`, to stop a pass at a
      layer and continue it, and `LRP::seed_relevance()` and `LRP::rule_configs()`, the two
      halves of `explain()`, so CRP applies exactly LRP's rules.
    - **Checked by:**
      - **Additivity:** every channel's heatmap adds up to the LRP heatmap under three presets,
        to 1e-5.
      - **Nesting:** sub-concept heatmaps add up to their concept's.
      - **Localization (the falsifier):** a filter that reads only one input channel has a
        heatmap of exactly zero on the other.
      - **Reference samples:** relevance passes over the input with the highest activation,
        whose contribution a later unit blocks.
    - **Not done:** the CRP paper's attribution graphs of concepts across layers, and its
      zennit-crp comparison. The pieces for both are here.

- **INT-5** adds `pca.hpp`.
  - **The functions:** `FitPca()`, `PcaProject()` (optionally whitened), `PcaReconstruct()`,
    `PcaComponent()` as a steering direction, `SubspaceOverlap()`, and `PcaSplitHalfOverlap()`.
  - **Checked against** scikit-learn 1.7.2's full-SVD PCA, read from its released package and
    transcribed into `tools/generate_pca_reference_values.py`. Components, variances, ratios
    and projections agree to 1e-10, through both the covariance and the Gram path.
  - **Views:** the 2D and 3D views became a new viz document, `pulsatrix.projection.v1`, the
    sixteenth kind.
    - It has an SVG scatter plot (`RenderProjectionSvg`, either pair of axes, one scale on
      both) and a Vega-Lite page that shows three pair panels for three components.
    - It's wired into `pulsatrix_svg` (with `--axes`), notebooks and the document fuzzer.
    - A rotating 3D view isn't built in; the document holds every coordinate for a tool that
      has one.
  - **Added beyond the plan: a stability check.** A 2D picture of noise can look like
    structure, so `PcaSplitHalfOverlap()` fits two halves and compares them. Points on a plane
    give 0.9995, the plane under equal noise 0.92, and noise alone 0.09.
  - **`SymmetricEigenInDouble()`** joins FND-4's decompositions, so components and variances
    stay in double precision.

- **INT-4** follows the plan in `representation_geometry.hpp`.
  - **`Anisotropy()`** is the exact mean cosine over every pair, raw or centered.
  - **`MeasureEffectiveRank()`** gives Roy and Vetterli's effective rank and the participation
    ratio.
  - **`TwoNNDimension()`** gives Facco et al.'s fit and the maximum-likelihood variant.
  - **Checked against** numpy for anisotropy and effective rank, and against scikit-dimension
    0.3.7's and DADApy 0.3.4's TwoNN code, transcribed into
    `tools/generate_geometry_reference_values.py`, to 1e-10.
  - **The falsifiers** are tests:
    - A shared offset raises anisotropy from 0.001 to 0.63, and centering returns it to
      −0.003.
    - Points filling a 2- and a 5-dimensional cube, written in 40 dimensions, give TwoNN
      estimates of 1.91 and 4.53.
  - **Duplicates are dropped**, as DADApy's `remove_identical_points()` does, and counted.
  - **Effective rank needs precise small singular values**, so `SymmetricEigenvalues()` was
    added to FND-4's decompositions. It works in double precision throughout; the existing
    routines return float tensors.

- **INT-3** adds `probe_controls.hpp`, and covers more than `LinearProbe`'s control task.
  - **Hewitt and Liang's control task:** `ControlTaskLabels()` gives each token type a fixed
    label drawn from the real labels' distribution. `MeasureSelectivity()` trains the same
    probe on both and reports selectivity.
  - **A baseline comparison:** `CompareToBaseline()` trains the same probe on a baseline
    representation and reports the gain. PLM-8 found the control task meaningless with 20
    amino acids, and XAI-6 asked for a plain-probe comparison; this answers both.
  - **`TrainLinearProbe()` moved** from `protein_concepts.hpp`, which includes the new header,
    so existing code still compiles.
  - **The falsifier** is a test. On 100 token types, a structured 8-dimensional representation
    and a one-hot one both read the task at 0.96. The control task scores 0.61 and 0.98, giving
    selectivity +0.35 and −0.02.

- **INT-1** follows the plan: `NearestNeighbors()` (cosine or Euclidean, with optional
  mean-centering, within one set or against another), `MutualNearestNeighbors()` across two
  sets, and `MutualKnnAlignment()` between two representations of the same inputs.
  - **Checked against** PyTorch for the neighbor lists, and against Huh et al.'s `mutual_knn`
    (platonic-rep's metrics.py) for the alignment, exactly.
    `tools/generate_neighbors_reference_values.py` makes the values.
  - **The known failure, hubness, is measured** rather than only documented:
    `MeasureHubness()` gives each point's k-occurrence and its skewness (Radovanović et al.).
    A test shows it grow with dimension.
  - **Exact search on the host, in double precision,** not FND-3's device top-k: the scores
    stay in double, and ties break the same way (lower index first). An approximate index
    isn't needed at the sizes interpretability uses; it would be a follow-up if it were.

- **INT-2** follows the plan: `LinearCka()` with the debiased estimator as the default and the
  biased one on request, and `LinearCkaMatrix()` for every pair of layers.
  - **Checked against** the reference code of Kornblith et al. (the notebook that goes with
    the paper), to 12 decimal places for both estimators, on inputs with more rows than
    features and with fewer. `tools/generate_cka_reference_values.py` makes the values.
  - **The falsifier** is a test: the second hidden layers of two small networks trained from
    different seeds score 0.68, and one of them against an untrained network of the same
    architecture scores 0.10.
  - **Why debiased by default:** two unrelated random representations of 50 inputs with 1,000
    features score 0.95 biased and −0.02 debiased.
  - **Double precision on the host,** through n × n Gram matrices or through the features,
    whichever is cheaper. The matrix computes each layer's Gram matrix once.

## TDA: Topological data analysis

Persistent homology measures the shape of a point cloud: its clusters (H0), loops (H1) and
voids (H2), and how long each one lasts as the scale grows. The plan treats it as a typed
pipeline:

```
PointCloud → DistanceMatrix → Filtration → Diagram → Vectorization
```

The category theory pays off in one place: **stability**. Each stage has a bound on how much its
output can move when its input moves, and those bounds compose. So every result carries a
certified error bar (`Certified<T>{value, bound, provenance}`) that adds up the fp32 distance
error, the subsampling error and the vectorization error. The API doesn't expose `Functor`
classes that nothing checks.

Pulsatrix writes all of it itself: H0 (a minimum spanning tree), H1 and H2 (Ripser's algorithm,
reimplemented; see TDA-4 below), the distances, the vectorizations and the significance tests.
GUDHI's GPL-licensed parts and giotto-ph (AGPL) are avoided.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| TDA-1 | A `PointCloud` built from `ActivationSnapshot`s, with flatten and pooling options, concatenated across batches | The input to everything below | — | P0 | S | Done (see below) |
| TDA-2 | Pairwise distances via GEMM on every backend, with an fp32 error bound | Distances are the only part that touches the model's dimension | TDA-1 | P0 | S | Done (see below) |
| TDA-3 | H0 as a minimum spanning tree | Exact, fast and GPU-friendly | TDA-2 | P0 | S | Done (see below) |
| TDA-4 | Vendored Ripser for H1 and H2, returning critical edges and cocycles | Loops and voids | TDA-2 | P0 | M | Done (see below) |
| TDA-5 | `Diagram`, bottleneck and Wasserstein distances, `Certified<T>`, and property tests for stability | Compare layers, models and seeds with certified error | TDA-3, TDA-4 | P0 | M | Done (see below) |
| TDA-6 | Betti curves, persistence landscapes, persistence images, persistent entropy | Turn diagrams into numbers for probes and plots | TDA-5 | P0 | S | Done (see below) |
| TDA-7 | Farthest-point landmarks, which give the subsampling error bound | Persistent homology can't run on 100,000 activations | FND-3 | P0 | S | Done (see below) |
| TDA-8 | Significance tests: a universal null distribution, bootstrap confidence bands, Gaussian and random-network baselines | Every reported loop needs a p-value | TDA-5 | P0 | M | Done (see below) |
| TDA-9 | Barcode, persistence diagram and Betti curve views, with JSON and SVG export | See the result | TDA-5, VIZ-1 | P1 | M | Done, [#157](https://github.com/Joshuaweg/pulsatrix/pull/157) |
| TDA-10 | **A manifold verifier for featurizer blocks:** decide whether a BSF or SAE block forms a circle or a torus, and recover a circular coordinate to steer along. It passes by reproducing the GPT-2 day-of-week circle (Engels et al.) against a random-network control. Partly done: the ["Is the shape real?"](../recipes/mechanistic-interpretability/is_the_shape_real.md) recipe runs the tests on SmolLM2-135M and Llama-3.2-1B residual streams (GPT-2 isn't supported); the calendar order is certified, the loop isn't | Goodfire measures block dimension with a linear method. Nobody has published a topological check, so this is new | TDA-4, TDA-7, TDA-8, FEAT-6 | P1 | M |  |
| TDA-11 | Representation Topology Divergence next to CKA in one `compare_representations()` report | Catches clusters and loops that CKA misses | TDA-4, INT-2 | P1 | S | Done (see below) |
| TDA-12 | Betti numbers layer by layer through a network, with a random-network baseline | Reproduces "topology simplifies through the layers" (Naitzat et al., 2020) | TDA-7, TDA-8 | P1 | M |  |
| TDA-13 | Spectral and distance-to-measure distances | Raw distances concentrate in high dimensions and hide loops | INT-1, FND-4 | P2 | M |  |
| TDA-14 | Mapper, with an instability score and a parameter sweep, never a single graph | Mapper output depends heavily on its parameters | FND-4, TDA-3 | P2 | M |  |
| TDA-15 | A differentiable persistence loss | Topology as a training signal | TDA-4 | P2 | M |  |
| TDA-16 | Probes on diagram features for out-of-distribution and trojan detection, compared against non-topological features | Only worth it if it beats simpler statistics | TDA-6 | P2 | M |  |
| TDA-17 to TDA-19 | Image/kernel persistence across layers, zigzag persistence, multiparameter persistence | Research-grade | TDA-4 | P3 | L–XL |  |

### How the TDA work departed from the plan

- **TDA-1** follows the plan in `tda/point_cloud.hpp`, with one addition: every point records the
  sample and position it came from (`PointOrigin`), so later stages can name the inputs that form
  a loop. Pooling is a `PointPooling` choice (`Flatten`, `PerPosition`, `Mean`, `Max`, `Last`)
  over every axis but a configurable feature axis, so a convolution's pixels and a sequence
  model's tokens use the same code. Points stay on the host as float32; `ToTensor()` places them
  on a backend for TDA-2.
- **TDA-2** follows the plan in `tda/distance_matrix.hpp`. The error bound is rigorous: the
  float32 dot-product bound γ_d ‖x‖ ‖y‖ (Higham), plus the double-precision norms and
  combination, the rounding of centered or normalized points, and the final rounding, as an
  interval on each squared distance. `error_bound` is the maximum over pairs, which is what
  stability needs (d_B ≤ ‖D − D′‖∞). Additions: `center` (it cuts the bound by orders of
  magnitude when points share an offset), `normalize`, an `Exact` method in double, and blocked
  GEMMs over the upper triangle so device memory stays bounded. Distances are stored condensed in
  scipy's pdist order, which Ripser (TDA-4) reads as an upper-triangular matrix.
- **TDA-3** computes H0 with Prim's algorithm on the host (`tda/h0.hpp`), not on the GPU. The
  dense tree takes O(n²) reads of the distance matrix, the same as reading it once, while the
  distances themselves (TDA-2, O(n²d)) are what the GPU is for, so a GPU tree would save
  little. It also returns the tree's edges, shortest first, and `SingleLinkageClusters()` cuts
  them at a scale. `PersistenceDiagram` (`tda/persistence_diagram.hpp`) starts here as a plain
  list of pairs with an error bound; TDA-5 adds its distances.
- **TDA-4** is written for pulsatrix (`tda/rips_persistence.hpp`), not vendored: the user chose
  that when downloading Ripser was blocked as third-party code. It follows Ripser's algorithm
  (Bauer 2021): persistent cohomology, an implicit coboundary in the combinatorial number
  system, clearing, and zero-persistence apparent pairs, with any prime field Z/p. It returns
  critical edges and representative cocycles, as planned. Ripser's outputs couldn't serve as the
  test oracle, so the tests check mathematical facts instead:
  - the Adamaszek–Adams homotopy types of points on a circle;
  - Betti numbers from boundary-matrix ranks at every scale;
  - the Euler characteristic;
  - the cocycle condition.

  Planted bugs (dropped signs, skipped reductions, a broken apparent-pair check) each fail
  several of them. On a CPU it computes H1 of 2,000 points in about a second and H2 of 600
  points in about 4 seconds.
- **TDA-5** follows the plan in `tda/diagram_distance.hpp`. The diagram type is TDA-3's
  `PersistenceDiagram`. The bottleneck distance is exact (binary search over candidates, with
  Hopcroft–Karp matchings) and returns a `Certified<double>`, whose terms are the two diagrams'
  error bounds. The Wasserstein distance is exact (Hungarian algorithm) but returns a plain
  double: an L∞ error in the distances doesn't bound it usefully. Kerber, Morozov and Nigmetov's
  geometric speed-ups aren't implemented; diagrams of a few hundred points don't need them.
  The stability property test perturbs random clouds and checks d_B ≤ ‖D − D′‖∞ in H0 and H1.
- **TDA-6** follows the plan in `tda/vectorization.hpp`. Only landscapes are certified: they are
  1-Lipschitz in the bottleneck distance, and a property test checks that on random diagrams.
  Persistence images use Adams et al.'s linear weight and integrate the Gaussian over each pixel
  (with `erf`) rather than sampling it at the centre, so values don't depend on how finely the
  pixels sample a narrow Gaussian.
- **TDA-7** follows the plan in `tda/landmarks.hpp`. Each step is one GEMM of all the points
  against the new landmark on the backend, so the n × n matrix is never formed. The covering
  radius is a `Certified<double>` whose term is the float32 error of those distances; the error
  analysis is now shared with TDA-2 (`src/tda/float_error.hpp`). `WithSubsamplingBound()` adds
  twice the certified radius to a landmark diagram's bound. Additions: the insertion radii, to
  choose a count, and each point's nearest landmark.
- **TDA-8** follows the plan in `tda/significance.hpp`:
  - `UniversalNullTest()`: Bobrowski and Skraba's ℓ with A = 1 and B = −γ − L̄ for Rips, a
    left-skewed Gumbel null and Bonferroni. The constants were checked against the paper.
  - `BootstrapBand()`: Fasy et al.'s band, with resamples that reuse the distance matrix
    (`SubDistanceMatrix()`).
  - `GaussianBaseline()`: matched mean and covariance through one GEMM, with no decomposition.
  - `BaselinePValue()`: rank p-values for any statistic.

  The random-network baseline is `NullModelBaseline` plus `BaselinePValue()` rather than a new
  function, since only the caller can run its model. The random numbers come from mt19937's raw
  output (Box–Muller, multiply-shift), not the standard distributions, so results match across
  standard libraries.
- **TDA-9.** One document kind, `pulsatrix.persistence_diagram.v1`, with three views, as an
  attribution document has a bar chart and a waterfall. The document keeps each diagram's
  certified error bound, and `AttachSignificance` and `AttachBootstrapBand` add the TDA-8 tests;
  the views draw the bound (a band on the diagram, whiskers on the barcode) and mark which
  features passed. `AttachSignificance` checks each tested feature's death/birth ratio, so a test
  of another diagram is refused. SVG only for now: there is no HTML view yet.
- **TDA-11** follows the plan in `tda/rtd.hpp`, with `CompareRepresentations()` (CKA,
  mutual-kNN alignment and RTD) as the report. The construction was checked against the paper
  (Equation 1's practical form, Algorithm 2's batches and 0.9-quantile normalization) and
  against its Theorem 2.1, which the tests verify exactly. Two choices differ from the authors'
  code:
  - the quantile is taken over the pairs, as the paper says, rather than over the full matrix
    with its zero diagonal;
  - the +∞ entries are in the triangle the paper's matrix puts them in. The code uses the
    mirror image, which is equivalent.

Not planned: "neural persistence" on weight graphs. A 2023 follow-up showed it mostly measures
weight variance.

### Follow-ups the TDA work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Kerber, Morozov and Nigmetov's geometric speed-ups for the bottleneck and Wasserstein distances, once diagrams reach thousands of points | TDA-5 | TDA-12 (many layers, many diagrams) |
| A certified bound for RTD: a sum of bar lengths moves by up to the number of bars times the distance error, too loose to be useful | TDA-11 | Research Notes |
| A bootstrap band with a proof for Rips filtrations; Fasy et al.'s proof covers distance functions, and for Rips it is the standard heuristic | TDA-8 | Research Notes |
| A loop test for clustered points. On the calendar words, the largest death/birth ratio picks small loops inside each word's cluster rather than the ring through them, so the ring isn't certified though the order is. Rips on the cluster centroids, with a null of the same size, or a circular coordinate | The "Is the shape real?" recipe | TDA-10 |

## KD: Surrogates and student-teacher

**Complete** (2026-10-14, PRs [#178](https://github.com/Joshuaweg/pulsatrix/pull/178) to
[#188](https://github.com/Joshuaweg/pulsatrix/pull/188)). The user guide is the knowledge-distillation
section of [Deep Learning](../deep-learning/index.md#knowledge-distillation), with the recipes
[Is the student born better?](../recipes/deep-learning/born_again_networks.md) and
[Half the layers](../recipes/deep-learning/half_the_layers.md).

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| KD-1 | A knowledge-distillation loss (softened teacher outputs, with the T² scaling) | A student trained on what the teacher believes, not only on the labels | — | P1 | S | Done, [#178](https://github.com/Joshuaweg/pulsatrix/pull/178) (see below) |
| KD-2 | A teacher–student explanation-agreement test: compare LRP or IG maps with CKA or rank correlation | Turns distillation into a test of whether the student uses the same evidence | KD-1, INT-2 | P1 | S | Done, [#180](https://github.com/Joshuaweg/pulsatrix/pull/180) (see below) |
| KD-3 | Feature and attention distillation, soft decision trees, and rule extraction that feeds the Datalog engine | Interpretable students; rules connect to pulsatrix's neuro-symbolic side | KD-1 | P2 | — | Done: feature distillation, [#182](https://github.com/Joshuaweg/pulsatrix/pull/182); a soft decision tree, [#183](https://github.com/Joshuaweg/pulsatrix/pull/183); rules for the Datalog engine, [#184](https://github.com/Joshuaweg/pulsatrix/pull/184) (see below) |
| KD-4 | Born-again networks and a DistilBERT-style recipe | Small and inconsistent gains | KD-1, IO-2 | P3 | — | Done: the library pieces, [#186](https://github.com/Joshuaweg/pulsatrix/pull/186); a born-again recipe, [#187](https://github.com/Joshuaweg/pulsatrix/pull/187); a DistilBERT-style recipe, [#188](https://github.com/Joshuaweg/pulsatrix/pull/188) (see below) |

- **KD-1** is `DistillationLoss` (`distillation_loss.hpp`), not a wrapper around
  `KLDivergenceLoss` as planned: that loss is the KL between a VAE's Gaussian posterior and its
  prior, not between two class distributions. It takes forward KL (Hinton's) or reverse KL
  (MiniLLM's), mixes in the hard labels by `alpha`, and leaves out rows whose target is `-100`.
  The mean is over rows, so over tokens for a language model. Values and gradients match a numpy
  reference with finite-difference gradients, and the HIP backend matches the CPU.
- **KD-2** is `ExplanationAgreement` and `CompareExplanations` (`explanation_agreement.hpp`):
  per-input Spearman, top-k overlap and cosine, CKA across inputs, and one addition to the plan, a
  permutation test against the student's maps of *other* inputs. Without it, maps that share a
  shape for every input (a centered blob, the last token) look like agreement. It isn't tied to
  distillation: any two models with the same input work, such as a fine-tune and its base.
  Follow-ups: a recipe that distills a real model and compares the two, and a view.
- **KD-3** comes in three parts. The first, feature distillation (`feature_distillation.hpp`), is
  FitNets' `HintLoss` with a learned regressor and Zagoruyko and Komodakis's
  `AttentionTransferLoss`. Attention transfer matches the authors' code. MiniLM's
  attention-distribution distillation is left out, because `MultiHeadAttentionModule` takes no
  gradient through its attention probabilities. The second part is `SoftDecisionTree`
  (`soft_decision_tree.hpp`), Frosst and Hinton's. Its output is the log of the leaf mixture, so
  `DistillationLoss` trains it. Its balance penalty uses the current batch's α, not the paper's
  moving average, and β is fixed, not learned. The third part, `rule_extraction.hpp`, turns a
  tree into Datalog rules, one per leaf:
  - **A crisp tree's rules** test `le` and `gt` facts. The engine's fixpoint gives the tree's
    class for every input.
  - **A soft tree's rules** are weighted. Evaluated over the real semiring, they give the tree's
    class probabilities exactly.
  - **No numeric comparisons:** the engine has none, so each threshold becomes a string constant,
    and the facts are computed outside the engine.
  - **Follow-ups:** comparison built-ins in the engine; simplifying rules across leaves (merging
    rules of the same class, as C4.5rules does); a soft tree's rules pruned to its likely paths.
- **KD-4** starts with the library pieces. `layer_student.hpp` has DistilBERT's student,
  `MakeStudentFromLayers`, which copies chosen teacher layers into a shallower `CausalLM`, and its
  cosine loss on hidden states, `HiddenStateCosineLoss`. Its gradient enters the model through a
  `HiddenStateTap` intervention, since `CausalLM::backward()` starts at the logits.
  `born_again.hpp` has the generations' ensemble and Furlanello et al.'s permuted-dark-knowledge
  control. Their confidence-weighted control is left out: it needs per-example weights in the
  cross-entropy loss.
- **KD-4's born-again recipe** (`born_again_networks_recipe`, MNIST, five seeds) finds no
  born-again gain: at T = 1 the teacher is 99% sure on its training images, so its students are
  close to retrained on the labels. The permuted teacher's students do better than the real
  teacher's, and three label networks ensemble better than three generations. At T = 4, a
  follow-up, students copy more of their teacher's evidence (KD-2's test) and are less accurate.
  Follow-up: CWTM, once the cross-entropy loss takes per-example weights.
- **KD-4's DistilBERT-style recipe** (`half_the_layers_recipe`) halves SmolLM2-135M-Instruct to 15
  blocks and trains five students for 300 steps on chat text. Distillation brings the student's
  outputs three times closer to the teacher's (KL) and wins on the text after the conversations'
  shared system prompt, but loses on overall perplexity, because the students memorize that prompt
  and the teacher predicts it badly. The teacher's blocks matter far more than the losses, and the
  cosine loss doesn't matter here. The distilled student's token relevance (AttnLRP) is no closer
  to the teacher's than the language-modeling student's. Follow-ups: distill on text without a
  repeated opening, and longer runs.

## FEAT: Featurizers, sparse autoencoders and Goodfire BSF

**Complete** (2026-10-09, PRs [#102](https://github.com/Joshuaweg/pulsatrix/pull/102) and
[#105](https://github.com/Joshuaweg/pulsatrix/pull/105) to
[#114](https://github.com/Joshuaweg/pulsatrix/pull/114)). The user guide is the
[Mechanistic Interpretability](../mechanistic-interpretability/index.md) section.

Goodfire's **Block-Sparse Featurizers** (BSF, June 2026) are like sparse autoencoders, except
the unit of sparsity is a small block of 2–4 dimensions rather than one direction. That lets one
feature be a curve or a circle instead of a line. BSF was the newest member of a family pulsatrix
couldn't represent, so the plan built the family first, behind one interface.

Sparse autoencoders have real limits: they lose to linear probes out of distribution, steering
with their features loses to simple difference-of-means vectors, and BSF still splits features.
They ship here as discovery tools with metrics and baselines, not as detectors.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| FEAT-1 | A `Featurizer` interface (encode, decode, loss, decoder normalization), with the existing SAE ported to it and given unit-norm decoders, an L0 metric and dead-latent tracking | One interface for the whole family | — | P0 | M | Done, [#102](https://github.com/Joshuaweg/pulsatrix/pull/102) (see below) |
| FEAT-2 | TopK SAE with the auxiliary loss for dead latents | Removes L1 shrinkage; sets sparsity directly | FEAT-1, FND-3 | P0 | M | Done, [#105](https://github.com/Joshuaweg/pulsatrix/pull/105) (see below) |
| FEAT-3 | Core SAEBench metrics: explained variance, loss recovered when the reconstruction is spliced back into the model, dead and dense latents, feature absorption. Random-model and probe baselines on by default | Without these, no featurizer result can be trusted | FEAT-1, XAI-6 | P0 | M | Done, [#106](https://github.com/Joshuaweg/pulsatrix/pull/106) (see below) |
| FEAT-4 | BatchTopK, JumpReLU and Matryoshka SAEs | Fix specific failures of TopK | FEAT-2 | P1 | — | Done, [#107](https://github.com/Joshuaweg/pulsatrix/pull/107) (see below) |
| FEAT-5 | Transcoders and skip transcoders | Reported to be more interpretable than SAEs | FEAT-1 | P1 | M | Done, [#108](https://github.com/Joshuaweg/pulsatrix/pull/108) (see below) |
| FEAT-6 | BSF: the vanilla, Grassmannian and group-lasso variants, then tournament top-k, with MDL and stable-rank metrics | The newest member of the family | FEAT-2, FND-4 | P1 | L | Done, [#110](https://github.com/Joshuaweg/pulsatrix/pull/110) (see below) |
| FEAT-7 | Steering with difference-of-means by default and featurizer directions as an option, with a reliability report | The simple baseline usually wins | FEAT-1 | P1 | S | Done, [#109](https://github.com/Joshuaweg/pulsatrix/pull/109) (see below) |
| FEAT-8 | Crosscoders, including the Delta-Crosscoder for fine-tuning diffs | Model diffing across layers and models | FEAT-1, IO-2 | P2 | — | Done, [#112](https://github.com/Joshuaweg/pulsatrix/pull/112) (see below) |
| FEAT-9 | Parameter decomposition (SPD and VPD) | Interpretability in weight space; few libraries have it | FND-4 | P2 | L–XL | Done, [#113](https://github.com/Joshuaweg/pulsatrix/pull/113) (see below) |
| FEAT-10 | Attribution graphs with cross-layer transcoders | The existing circuit graph plus LRP may cover most of the value first. VIZ-4's AttnLRP graph (residual-stream nodes) and Neuronpedia export are the starting point: transcoder features would replace the nodes | FEAT-5 | P2 | XL | Done, [#114](https://github.com/Joshuaweg/pulsatrix/pull/114) (see below) |

FEAT-6 propagates relevance through a block top-k by treating the selection as a fixed gate (see below).

### How the FEAT work departed from the plan

- **FEAT-1** adds the `Featurizer` interface (`featurizer.hpp`): `encode`, `decode`,
  `loss_and_backward`, `normalize_decoder` and `decoder_direction`. Alongside it:
  - `TrainFeaturizer`, a step for any featurizer;
  - `MeanL0`;
  - `FeatureActivityTracker`, for dead latents and dense ones (firing rates).
  - **The port.** `SparseAutoencoder` implements the interface, and is now also a `Module`
    (input to reconstruction, with backward, LRP and named parameters), so checkpoints work.
    Its old API is unchanged.
  - **Unit-norm decoders, on by default.** Normalizing moves each direction's length into the
    encoder's row and bias. A ReLU passes a positive scale through, so reconstructions don't
    change; a test checks it.
  - **This changed an existing test.** The L1 control in `sparse_autoencoder_test.cpp` measured
    sparsity by the mean activation, and with free decoders most of that drop was the penalty
    shrinking codes, not silencing features. At l1_lambda 0.05:

    | Decoders | Mean activation | L0 (active features per input) |
    |---|---|---|
    | Free | ×0.19 | ×0.58 |
    | Unit-norm | | ×0.21 |

    Under unit norm 0.05 also collapses reconstruction on that Gaussian data. The control now
    uses 0.01 and checks L0, and a new test pins the comparison above.
  - The SAE recipe's expected output changed with it.
- **FEAT-2** adds `TopKSparseAutoencoder` (`topk_sparse_autoencoder.hpp`), a `Featurizer`
  and a `Module`.
  - **Checked against PyTorch,** not against Gao et al.'s code: OpenAI's `sparse_autoencoder`
    package isn't maintained and needs Triton. A PyTorch rendering of the paper's method gives
    the loss, the gradients and two Adam steps, matched to 1e-5.
  - **AuxK only reaches latents with positive pre-activations,** as in the paper: the ReLU
    applies to the auxiliary codes too. A latent pushed below zero everywhere stays dead.
  - **Unit-norm decoders without moving the scale into the encoder,** as Gao et al. do. Moving
    it, as FEAT-1 does for the L1 SAE, would change which latents win the top k.
  - **`b_dec` starts at the data's mean,** not its geometric median.
  - **Dead-latent counters aren't in checkpoints;** `inputs_since_fired()` and
    `set_inputs_since_fired()` save and restore them.
  - **Selection runs on the host.** `top_k` runs on the device, but the codes, the auxiliary
    selection and the gradient routing are host loops. That is fine at PLM-8's scale; a large
    SAE would want them on the device.
- **FEAT-3** adds `featurizer_metrics.hpp`: `EvaluateReconstruction` (explained variance,
  cosine, norm ratio, L0, dead and dense latents), `MeasureLossRecovered` with `SpliceHook` and
  `AblationHook`, and `FeatureAbsorption`.
  - **Splicing needed a hook.** `CausalLM` and `EncoderLM` gain `set_hidden_state_hook()`,
    called at every position during `forward()`; what it returns replaces the hidden states.
    It doesn't run in `next_token_logits()`'s cached passes.
  - **Absorption works for any binary concept,** not only first letters as in Chanin et al.
    The probe is fit on half the inputs, the main features are picked by SAEBench's k-sparse
    rule (each must raise F1 by 0.03), and the rate is scored on the other half. The probe is
    the baseline and is always reported.
  - **Its unit test plants the answer.** A featurizer with set weights has a parent concept
    and ten rare children that absorb it; every absorbed input is found, and none in a
    featurizer without the hierarchy.
  - **The random-model baseline runs in the tool,** not inside the metrics:
    `pulsatrix_probe_esm --sae` trains the same featurizer on a randomly initialized ESM-2 and
    reports every metric for both. On ESM-2 8M it changed the reading of three results:
    - the random model's SAEs explain more variance;
    - its loss can't be recovered, because ablating the layer doesn't hurt it;
    - for weakly probed concepts it "absorbs" as much as the trained one.

    So `recovered` is NaN unless ablation raises the loss, and the tool prints absorption only
    where the probe's F1 is at least 0.5. The numbers are in the
    [mechanistic-interpretability guide](../mechanistic-interpretability/evaluating-features.md).
  - **`pulsatrix_probe_esm --featurizer topk`.** At the same L0, a TopK SAE beats PLM-8's L1
    SAE on every measure: explained variance 0.78 vs 0.66, loss recovered 0.96 vs 0.90.
- **FEAT-4** adds BatchTopK and Matryoshka as options of `TopKSparseAutoencoder`
  (`batch_topk`, `matryoshka_prefixes`), and `JumpReLUSparseAutoencoder`.
  - **Options, not classes, for the TopK family.** Both variants change only selection and the
    loss, so they share TopK's AuxK, decoder handling and Module code. BatchTopK's inference
    threshold, a moving average of each training batch's smallest kept activation, is a buffer,
    so checkpoints keep it.
  - **Matryoshka sums its prefix losses,** as the paper does: FeaturizerLoss::total is that sum
    plus AuxK, and `reconstruction` is the full dictionary's error.
  - **JumpReLU's λ is per element.** The loss uses the mean squared error over elements, where
    the paper sums over dimensions, so λ is smaller by the input dimension. There is no λ
    warm-up built in; `set_l0_coefficient()` lets a training loop do it.
  - **All three match PyTorch renderings of their papers**
    (`tools/golden/make_sae_variants_golden.py`): loss, gradients (JumpReLU's straight-through
    threshold gradients included) and two Adam steps.
  - **The absorption test needed a tight budget.** At k = 3, with about 1.6 true features per
    input, plain BatchTopK absorbed nothing: merging a parent into its children saved no
    latents. At k = 2 it absorbs in 6.6% to 12.6% of inputs over four seeds, and Matryoshka in
    none.
  - **On ESM-2 8M** Matryoshka absorbs least and finds the best single features for helix and
    transmembrane, at 0.90 loss recovered to TopK's 0.96. JumpReLU matches TopK's loss
    recovered with 12.6 latents instead of 16
    ([table](../mechanistic-interpretability/evaluating-features.md#comparing-featurizers-on-esm-2)).
- **FEAT-5** adds `Transcoder` (`transcoder.hpp`), with an optional skip connection, and an MLP
  hook on `EncoderBlock` and `TransformerBlock`.
  - **TopK activation and AuxK,** as Paulo et al. train them, rather than Dunefsky et al.'s L1
    penalty.
  - **The interface grew, compatibly.** `Featurizer` gains `output_dim()`, `predict()` (the
    full output, skip connection included) and `loss_and_backward_with_target()`, which
    autoencoders refuse. `TrainFeaturizer` gains an overload with targets.
    `EvaluateReconstruction` is now `EvaluatePrediction` with the input as its target, and
    uses `predict()`.
  - **Splicing an MLP needed its own hook,** since `HiddenStateHook` sits between blocks.
    `set_mlp_hook()` sees the MLP's input and output, and its return value is what reaches the
    residual stream. It reads the training pairs and splices the transcoder in
    (`MlpSpliceHook`, `MlpAblationHook`, `MeasureMlpLossRecovered`). It doesn't run in
    `forward_cached()`.
  - **Absorption refuses transcoders.** It compares decoder directions with a probe in the
    input space, and a transcoder writes to another space.
  - **Checked against a PyTorch rendering** (`tools/golden/make_transcoder_golden.py`), with
    different input and output sizes, the skip connection and AuxK.
  - **On ESM-2 8M** the skip transcoder beats the plain one on every measure (loss recovered
    0.72 vs 0.59 with the layer-4 MLP replaced). Against a residual-stream TopK SAE its concept
    features are mixed: better on 3 of 6 concepts, worse on 2
    ([table](../mechanistic-interpretability/evaluating-features.md#transcoders-on-esm-2)).
- **FEAT-6** adds `block_sparse_featurizer.hpp`: `BlockSparseFeaturizer` with the Vanilla,
  Grassmannian and GroupLasso variants, `BlockSelection::Tournament`,
  `MeasureDescriptionLength` (MDL) and `MeasureBlockGeometry` (stable rank).
  - **The reference code is followed where it differs from the paper:** a γ per block, and
    GroupLasso as a block JumpReLU. All three variants match a PyTorch rendering
    (`tools/golden/make_bsf_golden.py`).
  - **A feature can now be a block.** `Featurizer::block_size()` makes L0, dead and dense
    features and the activity tracker count blocks, with signed codes. Absorption refuses blocks.
  - **Relevance through block selection** treats the selection as a fixed gate, and is conserved
    without biases.
  - **On planted planes** a Vanilla BSF recovers all 6 and needs 19.9 bits per input, against
    32.4 for a TopK SAE. **On ESM-2 8M** it trails the TopK SAE in reconstruction (explained
    variance 0.66 vs 0.78) and saves only 5% of bits. Blocks use about 1.5 of 4 dimensions
    ([table](../mechanistic-interpretability/evaluating-features.md#comparing-featurizers-on-esm-2)).
- **FEAT-7** adds `steering.hpp`: `DifferenceOfMeans`, `FeaturizerDirection`, `SteeringHook`
  (a HiddenStateHook) and `MeasureSteering`.
  - **The reliability report follows Tan et al.** Each input's steerability is its slope of
    behavior against the coefficient. The report gives the mean, the spread, the anti-steerable
    share, and random directions of the same norm as the control (`over_random`).
  - **The behavior is a callback,** so any scalar works: a logit difference, a log-probability,
    a probe's score.
  - **Steering adds to every row** in MeasureSteering. SteeringHook itself takes a row mask.
  - **On ESM-2 8M the report caught a false success.** Steering layer 4 toward transmembrane
    residues looks right on average at coefficient ±2, but random directions do more, and the
    response isn't linear. At ±0.5 the difference of means steers soluble proteins the wrong
    way for 66% of them, and the SAE feature doesn't steer at all
    ([table](../mechanistic-interpretability/steering.md#a-worked-example-a-steering-vector-that-fails-its-checks)).
    `pulsatrix_steer_esm` defaults to ±0.5.
- **FEAT-8** adds `crosscoder.hpp`: `Crosscoder` over any number of sources (layers or
  models), with L1 (Lindsey et al.) or BatchTopK (Minder et al.) sparsity and the
  Delta-Crosscoder (Kassem et al.); `CrosscoderLatents`, `ClassifyLatent`,
  `MeasureLatentScaling` and `ExplainedVarianceBySource` for model diffing.
  - **Checked against a PyTorch rendering** (`tools/golden/make_crosscoder_golden.py`) for all
    three. The Delta-Crosscoder has no public code; it follows the paper's equations.
  - **On planted features,** BatchTopK recovers every shared and one-model feature. In a narrow
    fine-tune, whose own features fire on 0.5% of inputs, decoder norms call none of them
    fine-tune-only, and Latent Scaling calls all of them fine-tune-specific. The Delta-Crosscoder
    doesn't fix the norms.
  - **`pulsatrix_diff_lm`** diffs SmolLM2-135M against its Instruct model on chat text. The
    Instruct-specific latents put 84 to 99% of their activation on chat-template tokens, as
    Minder et al. found in Gemma 2
    ([table](../mechanistic-interpretability/model-diffing.md#what-we-found)).
- **FEAT-9** adds `parameter_decomposition.hpp`: `ComponentLinear` (a LinearModule split into
  rank-one subcomponents, with per-input masks and a Δ path) and `ParameterDecomposition`, SPD
  and VPD on the model's own backward pass; `AlignComponentsToRows` and `MeasureImportance`.
  - **VPD is adversarial parameter decomposition** (Goodfire's "Interpreting Language Model
    Parameters", 2026), not variational. Its report and code are in github.com/goodfire-ai/
    param-decomp.
  - **Checked against a PyTorch rendering** (`tools/golden/make_spd_golden.py`) for both.
  - **On a toy model of superposition** SPD matches the paper (MMCS 1.000, ML2R 1.02, 5 alive
    subcomponents per layer). VPD with SPD's settings merges two of the five features.
  - **Not done:** VPD's transformer causal-importance function, and swapping LinearModules inside
    `CausalLM` blocks, which language-model decomposition needs
    ([guide](../mechanistic-interpretability/parameter-decomposition.md)).
- **FEAT-10** adds `circuit_tracing.hpp`: `CrossLayerTranscoder` (cross-layer and per-layer
  transcoders, JumpReLU, skip), `LoadTranscoders` (circuit-tracer's two layouts), `TraceCircuit`
  (the frozen replacement model and every edge), `ScoreCircuit` and `ToAttributionGraph`
  (circuit-tracer's pruning, written for its viewer). `pulsatrix_explain_text --transcoders`
  writes the graph.
  - **No autograd needed.** The frozen model is linear, so a batched backward pass written for it
    (attention along the value path, norms as fixed scales) gives every edge. A PyTorch golden
    that takes the edges from autograd on the tiny Llama and Gemma 3 agrees to 2e-6.
  - **On Gemma 3 270M** with Gemma Scope 2's per-layer transcoders, a graph takes 14 s on the
    GPU. " Paris" in "The Eiffel Tower is located in the city of" comes from a few late features
    at the last position. Replacement is 0.67 and completeness 0.92.
  - **Fixed along the way:** `--viewer-dir` read freed memory when adding a second graph to an
    existing index (VIZ-4).
  - **Not done:** training transcoders, circuit-tracer's `max_feature_nodes`, and pre-norm
    inputs for the Llama CLT
    ([guide](../mechanistic-interpretability/attribution-graphs.md)).

### Follow-ups the FEAT work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Training cross-layer transcoders, so attribution graphs don't need pretrained ones | FEAT-10 | A FEAT follow-up |
| Circuit-tracer's `max_feature_nodes`, to keep graphs of larger models tractable | FEAT-10 | A FEAT follow-up |
| Transcoders that read the residual stream before the norm (the Llama 3.2 1B CLT) | FEAT-10 | A FEAT follow-up |
| Decomposing `CausalLM` layers (swappable LinearModules in a block), and VPD's transformer causal-importance function | FEAT-9 | A FEAT follow-up |
| SPD's gates run on the host; the toy-model test is Release-only because 3,000 steps take minutes at -O0 | FEAT-9 | A FEAT follow-up |
| Model diffing at scale: Minder et al. use 100M tokens, and the chat data here is 0.5M | FEAT-8 | Research |
| A Delta-Crosscoder with a fractional delta budget: its top-k forces `N·k` delta activations per batch even when the fine-tune's features are rarer | FEAT-8 | Research |
| A builder for feature dashboards of language-model features (top tokens, contexts); today `FeatureDashboardDocument` is filled by hand outside the protein tools | FEAT-1 | VIZ-6b |
| Block-sparse featurizers on an image model, where the paper's gains are | FEAT-6 | ARCH (vision models) |

## ARCH: New architectures

These are ranked by how well they fit an explainability-first library.

| ID | Item | Why | Depends on | P |
|---|---|---|---|---|
| ARCH-1 | B-cos layers | Self-explaining networks whose explanation can be compared directly with LRP | — | P1 |
| ARCH-2 | Concept bottleneck models | Supports "what if this concept were true" interventions. Watch for concept leakage | — | P1 |
| ARCH-3 | Mixture of experts with router attribution | The router's choice is a free, discrete explanation | FND-3 | P1 |
| ARCH-4 | Prototype networks (ProtoPNet) | "This looks like that" explanations | INT-1 | P2 |
| ARCH-5 | Graph neural networks with GNN-LRP | A new data type; `gather_rows` and `scatter_add_rows` already exist | — | P2 |
| ARCH-6 | Mamba-2 / SSD | Extends the existing Mamba and MambaLRP | — | P2 |
| ARCH-7 | xLSTM | Extends the recurrent family | — | P2–P3 |
| ARCH-8 | Kolmogorov–Arnold networks | Interpretable by construction, but they lose to MLPs outside symbolic tasks | — | P2 |
| ARCH-9 | Diffusion transformers (adaLN) | Moved to [DIFF-6](#diff-diffusion-models-and-their-explanations), with an LRP rule for adaLN | — | — |
| ARCH-10 | Gated DeltaNet and Titans, Hopfield layers, JEPA, self-explaining neural networks, hypernetworks, neural ODEs and liquid networks | Lower fit or poor match with hand-written backward passes | — | P3 |

## VIZ: Visualization pack

Interactive visualization libraries for interpretability tend to go stale, while stable data
formats last. The plan keeps ImGui for live views and puts every view on top of a versioned JSON
format, with static and web renderers next to it.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| VIZ-1 | A versioned JSON document model (`pulsatrix.<kind>.v1`) for attributions, heatmaps, token relevance, circuit graphs, training logs and feature dashboards. The ImGui widgets read it too. NaN and infinity encode as null plus a flag | One source of truth for every renderer | — | P0 | M | Done, [#62](https://github.com/Joshuaweg/pulsatrix/pull/62) (see below) |
| VIZ-2 | A dependency-free SVG renderer: bar, waterfall, heatmap, token strip, beeswarm | Publication figures with no GPU or display, including in CI | VIZ-1 | P0 | M | Done, [#63](https://github.com/Joshuaweg/pulsatrix/pull/63) (see below) |
| VIZ-3 | Self-contained Vega-Lite HTML, with the JavaScript inlined or loaded from a CDN | Hover, zoom and export for free, in a browser or notebook | VIZ-1 | P1 | S | Done, [#92](https://github.com/Joshuaweg/pulsatrix/pull/92) (see below) |
| VIZ-4 | Export circuit graphs in the attribution-graph schema that Neuronpedia and circuit-tracer read | Large graphs get a mature viewer for free | VIZ-1 | P1 | M | Done, [#93](https://github.com/Joshuaweg/pulsatrix/pull/93) (see below) |
| VIZ-6 | New views: (a) token relevance for text, (b) feature dashboards, (c) an embedding projector, (d) an attention head grid, (e) SHAP force, decision and dependence plots | Fill the gaps between the current widgets and the reference tools | VIZ-1 | P2 | M each | (a) Done, [#87](https://github.com/Joshuaweg/pulsatrix/pull/87) (see below) |
| VIZ-7 | A node editor for circuit graphs | Only if graphs outgrow the current view; VIZ-4 covers large ones | — | P3 | M | |
| VIZ-8 | Shaped text in the ImGui widgets. Each piece is shaped with HarfBuzz (through FreeType) and right-to-left runs are reordered (FriBidi, or UAX #9 for single-direction pieces); the shaped glyphs are rasterized with FreeType into a glyph atlas and drawn as textured quads in `TokenRelevanceView`. It passes when Arabic (joined, right to left), Hebrew, Devanagari, Bengali and Tamil (vowel signs and conjuncts) and Thai render the way HarfBuzz's own `hb-view` does, checked against reference images, and emoji ligatures (skin tones, ZWJ families, flags) show as one glyph | Every character already shows (ImGui 1.92 plus system fonts), but ImGui places characters one after another, so complex scripts aren't readable in the native windows; today only the SVG shows them correctly | — | P3 | M | |
| VIZ-9 | A series chart: lines of measured points with intervals, on linear or log axes, as small multiples (`pulsatrix.series.v1`, SVG and Vega-Lite) | Sweeps over a parameter, trade-off curves and results over seeds had no view; the closest, Sobol's whiskers and the training log, are a bar chart and a linear step axis | VIZ-1 | P2 | S | Done, [#190](https://github.com/Joshuaweg/pulsatrix/pull/190) (see below) |

(VIZ-5, the notebook path, moved to the NB epic.)

### How the VIZ work departed from the plan

- **VIZ-1.** "Null plus a flag" became null plus a top-level `"nonfinite"` object that maps each
  non-finite number's JSON Pointer to `"nan"`, `"inf"` or `"-inf"`, so a round trip loses
  nothing. A reader rejects a null with no entry and an entry that points at no null. The
  documents needed a JSON library, so the work added `pulsatrix/json.hpp`: a strict RFC 8259
  parser, fuzzed, and a deterministic writer whose numbers round-trip bit for bit. Readers
  ignore unknown fields, so v1 can grow without a new version. KS-2's benchmark reports follow
  the same rules.
- **VIZ-2** added the `pulsatrix_svg` command-line tool. Heatmaps above 4,096 cells embed a
  lossless PNG (224 × 224 is about 45 KB, not about 3 MB of rectangles). Non-finite heatmap
  cells and tokens are drawn gray; the bar, waterfall and beeswarm charts refuse non-finite
  values. Every stored test figure was rendered and checked by eye before it became a golden
  file.
- **VIZ-3** (`viz/html.hpp`) covers every SVG view plus two the SVG lacks: the training log
  and the feature dashboard. Each view is also available as a bare Vega-Lite spec for your own
  page.
  - Pages load Vega 6.4.0, Vega-Lite 6.4.3 and vega-embed 7.3.0 from jsDelivr, pinned and
    checked with Subresource Integrity hashes.
  - Or they carry the scripts inline (about 830 KB) from a directory that
    `tools/render/fetch_vega.sh` fills after checking the files' SHA-384 hashes. Nothing is
    downloaded at build time.
  - The token relevance page is plain HTML with no scripts, so the browser shapes the text:
    right to left, joined Arabic, Indic conjuncts.
  - Non-finite values follow the SVG rules: gray heatmap cells and tokens. Training logs skip a
    diverged step instead of refusing the log.
  - Every spec was compiled with Vega-Lite and rendered with Vega in Node with no warnings
    (`tools/render/validate_vega.mjs`). The pages were checked by eye in headless Chromium,
    including a line in ten scripts.
  - Circuit graphs have no HTML view; VIZ-4 exports them to Neuronpedia's viewer instead.
- **VIZ-4** checked the falsifier first. Neuronpedia's `graph-schema.json` needs no
  transcoder-specific fields: `feature_type` is free text and `feature` may be null. But the
  viewer lays nodes out as layer × token, and the circuit graph has no tokens.
  - So VIZ-4 also builds a token-level graph for language models from AttnLRP
    (`BuildRelevanceGraph`). Nodes are the residual stream at each layer and token. Links run
    each block's LRP once per output position, which is exact because the rules are linear in
    the incoming relevance.
  - A node's outgoing links sum to its relevance (tested on the four tiny models). Breaking the
    per-position split fails that test. The embedding row equals the token view (6e-7 on
    Qwen2.5-0.5B).
  - Layer totals aren't equal from layer to layer: LRP through norms and biases isn't
    conservative, the same as in LXT.
  - `CausalLM::propagate_relevance_by_layer` returns the relevance at every block boundary;
    `propagate_relevance` now calls it, so LXT parity covers both.
  - Viewer quirks, found in circuit-tracer's frontend and handled:
    - the output node's label must hold `(p=...)`, which the viewer parses;
    - features seen at more than ⅔ of the positions are hidden, so residual nodes use their
      position as their feature, and circuit graphs get two columns instead of one.
  - Checked: graphs validate against `graph-schema.json` with Python `jsonschema`. They were
    viewed in circuit-tracer's frontend in headless Chromium: the Qwen2.5-0.5B " Paris" graph,
    clicked through, and an exported circuit graph.
- **VIZ-6a** builds token relevance documents from real explanations
  (`MakeTokenRelevanceDocument`, `MakeWordRelevanceDocument`), rather than adding a new
  document kind. `token_relevance.v1` gained optional `granularity`, `scored` (unscored context
  such as the spaces between words) and `unassigned` fields, written only when set, so existing
  documents and golden figures are unchanged.
  - Byte-level tokens that split a character are shown as one piece with their scores summed.
  - It added the `TokenRelevanceView` ImGui widget, `pulsatrix_explain_text` (AttnLRP on a
    Hugging Face model, straight to a figure) and `token_relevance_demo`.
  - The figures and the widget were checked by eye on SmolLM2 explanations: English, and a German,
    French and emoji line.
  - ImGui's default font is Latin-1 only, so the widget needs a loaded font for other scripts;
    the SVG has no such limit.
- **VIZ-9** was asked for by a downstream study (a guardrail for escalation, sweeping a penalty
  over four decades with results over seeds), which needed catastrophe rate against the penalty
  on a log axis, a line per training condition and a panel per world.
  - A series keeps its color across panels, so small multiples compare at a glance.
  - On a log axis a lower bound at or below zero (a 95% interval around a rate of zero) runs the
    whisker to the axis floor instead of failing, and has no lower cap.
  - The golden SVG uses linear axes only: log positions come from `log10`, which isn't
    guaranteed to round the same way on every platform.
- **Fonts.** Dear ImGui went from v1.90.9 to v1.92.5 and ImPlot from v0.16 to v0.17. ImGui 1.92
  draws glyphs on first use, so no glyph ranges need building. `VizWindow` now merges a system
  font for every script behind the default font (`viz/fonts.hpp`): one font per script through
  fontconfig on Linux, the standard system fonts on Windows and macOS. ImGui text is 32-bit
  (`IMGUI_USE_WCHAR32`), and FreeType, when installed, draws vector color emoji. Bitmap emoji fonts
  can't be scaled and are skipped. Every widget and the MNIST gallery were rendered again and
  checked by eye. ImGui still doesn't shape text (see the follow-ups).

### Follow-ups the VIZ work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| SVG views for circuit graphs, training logs and feature dashboards | VIZ-2 | Done: training logs and dashboards in HTML (VIZ-3); circuit graphs in Neuronpedia's viewer (VIZ-4) |
| Nothing produces `feature_dashboard.v1` yet; its fields follow SAEDashboard | VIZ-1 | FEAT |
| Byte-level BPE tokens must be decoded to UTF-8 before they go into a document | VIZ-1 | Done in VIZ-6a: pieces are the text their offsets cover |
| SVG text widths are estimated (0.6 em), so very wide scripts such as CJK can overflow labels | VIZ-2 | Done for text: widths count display columns (CJK and emoji 2, combining marks 0), and the HTML token view (VIZ-3, [#92](https://github.com/Joshuaweg/pulsatrix/pull/92)) lets the browser lay out and shape the text, so every script is exact there |
| ImGui doesn't shape text: Arabic and Hebrew show unjoined and left to right, and Indic vowel signs and conjuncts aren't formed. Every character shows (system fonts merged as fallbacks, ImGui 1.92). Shaping the widget's text with HarfBuzz plus bidi reordering, drawn as glyph quads, would fix it | Fonts work | VIZ-8 |

## NB: Notebook layer

Notebook output needs neither Python nor a running kernel. The layers build on each other. ImGui
can't draw inline in a notebook, so it stays the desktop tool and shares the VIZ-1 data.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| NB-1 | `pulsatrix::mime_bundle_repr(const T&)` overloads that return MIME bundles: tensor summaries, attribution heatmaps as SVG, token relevance, circuit graphs and persistence diagrams as Vega-Lite. The C++ Jupyter kernel xeus-cpp finds them automatically, so pulsatrix doesn't depend on it | Rich display in a C++ notebook | VIZ-1, VIZ-2 | P1 | S | Done, [#120](https://github.com/Joshuaweg/pulsatrix/pull/120) (see below) |
| NB-2 | A C++ `Report` builder that writes `.ipynb` files (nbformat 4.5) and self-contained HTML: markdown, code shown as text, and rich outputs | Notebook-format results with no Python and no kernel; they render on GitHub, in VS Code and in Quarto | NB-1 | P1 | S–M | Done, [#121](https://github.com/Joshuaweg/pulsatrix/pull/121) (see below) |
| NB-3 | Python `_repr_mimebundle_` on the bound types, delegating to NB-1 so both languages render the same (golden test), then interactive views with anywidget | Notebook users on the Python side | NB-1 | P2 | S → M | |
| NB-4 | xeus-cpp support: a `pulsatrix_notebook.hpp` header, example notebooks, and a Linux CI smoke test. Windows and GPU code inside notebook cells are marked experimental. Every precondition reachable from a cell throws instead of aborting, because a crash kills the kernel | Run pulsatrix interactively in C++ | NB-1 | P3 | M | |
| NB-5 | A WebAssembly build of the CPU backend for JupyterLite | Notebooks in the browser with nothing installed | NB-4 | Deferred | XL | |

### How the NB work departed from the plan

- **NB-1** returns pulsatrix's own `MimeBundle` and adds a `to_json()` template written against
  nlohmann's interface, which xeus-cpp's `nlohmann::json` finds by argument-dependent lookup. So the
  library takes on no JSON dependency; only the tests fetch nlohmann (3.12, MIT) to check the
  conversion and xeus-cpp 0.10's own lookup, copied from `xdisplay.hpp` and `xmime.hpp`.
  - **Attribution heatmaps** are SVG and Vega-Lite up to 64 × 64 cells, and a PNG beyond: a
    224 × 224 map would be about 50,000 SVG shapes.
  - **Vega-Lite 5.** pulsatrix's specs say version 6, but the front ends render the version 5 MIME
    type, so bundles send them as version 5. Every spec is valid under both schemas and renders
    with Vega-Lite 5.23 without warnings.
  - **Circuit graphs** needed a view, so `ToVegaLiteCircuitGraph()` lays them out by depth.
  - **Persistence diagrams** aren't covered: pulsatrix has no persistent-homology type.

- **NB-2** writes reports from NB-1's bundles, so a notebook and an HTML page show the same
  things. The notebook's falsifier runs in CI: a sample report is compared byte for byte with a
  committed notebook, which the Python job validates with `nbformat` (now installed there).
  nbconvert also converts that notebook (checked by hand, not in CI). The HTML page renders a markdown subset of its own and escapes raw
  HTML, so a report built from untrusted text can't inject script; the notebook keeps the full
  markdown for Jupyter.

### Follow-ups the NB work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Persistence diagrams, once a topological-data-analysis type exists | NB-1 | its own item |
| Bundles for `FeatureDashboardDocument`, the attribution graph and the What-If view, which only have full HTML pages | NB-1 | NB-2 |

## HIP: Training efficiency on AMD GPUs

The bottlenecks are structural, so measure first and fix those before anything exotic. On the
gfx1151 APU almost every non-GEMM kernel in pulsatrix is limited by memory bandwidth at best. In
practice they are limited by launch and sync overhead and by too little parallelism.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| HIP-1 | `scripts/profile_hip.sh`: a rocprofv3 wrapper that writes kernel time per op type to CSV | The baseline, and the falsifier for every item below | — | P0 | S | Done, [#55](https://github.com/Joshuaweg/pulsatrix/pull/55) |
| HIP-2 | Reductions with one workgroup or one wave per row or channel (softmax, norms, column sums): wave shuffles using the runtime `warpSize` and 64-bit masks, then a shared-memory stage. Small channel counts get a deterministic two-stage grid reduction, no atomics | BatchNorm at N=64, C=3, 224×224 currently runs 3 threads over 3.2 million elements | HIP-1 | P0 | M | Done, [#57](https://github.com/Joshuaweg/pulsatrix/pull/57) (see below) |
| HIP-3 | A caching allocator: size classes, a pool per stream, and a configurable budget instead of `hipMemGetInfo`, which overstates what the APU can allocate. Don't use `hipMallocAsync` (open corruption bugs on RDNA) | Raw `hipMalloc` and `hipFree` on every tensor | — | P0 | M | Done, [#58](https://github.com/Joshuaweg/pulsatrix/pull/58) |
| HIP-4 | Remove the 56 per-op `hipStreamSynchronize` calls. Sync only when the host reads a result, and add `PULSATRIX_HIP_SYNC_DEBUG=1` to bring them back for debugging | Launch and sync cost more than the kernels on small models | HIP-3, FND-8 | P0 | S | Done, [#59](https://github.com/Joshuaweg/pulsatrix/pull/59) (see below) |
| HIP-5 | `dot` and `sum` across many blocks (partials, then a second pass), deterministic | They run on a single block today | — | P0 | S | Done, [#56](https://github.com/Joshuaweg/pulsatrix/pull/56) |
| HIP-6 | Fused kernels: AdamW across all parameters in one launch, bias plus activation, softmax plus cross-entropy. In explain mode they still write the values LRP needs | Fewer launches and less memory traffic | TRN-2 | P1 | — | Done, [#119](https://github.com/Joshuaweg/pulsatrix/pull/119) (see below) |
| HIP-7 | Conv2D that runs im2col and GEMM in batch chunks | The first layer's im2col buffer at N=64 is about 350 MB, which competes with system RAM on an APU | FND-6 | P1 | S | Done, [#118](https://github.com/Joshuaweg/pulsatrix/pull/118) (see below) |
| HIP-8 | A hipBLASLt probe on the pinned container, then bf16 GEMM through `hipblasGemmEx` | Reports conflict on whether hipBLASLt works on gfx1151 in ROCm 7.2.4; measure it | HIP-1 | P1 | — | |
| HIP-9 | A ROCm 10.0 evaluation image, the first release that officially lists gfx1151. Also pin the host kernel version (6.18.4 or newer, or the Ubuntu OEM kernel with the VGPR fix) | Known gfx1151 crashes depend on both | — | P1 | S | Done, [#65](https://github.com/Joshuaweg/pulsatrix/pull/65) (see below) |
| HIP-10 | Zero-copy staging buffers on APUs, enabled only when the device reports itself as integrated | Saves a copy on Strix Halo without slowing discrete GPUs | HIP-3 | P2 | — | |
| HIP-11 | Full bf16 training | Halves memory traffic and reaches the matrix cores. Needs a dtype in `Tensor` | IO-6 | P2 | XL | |
| HIP-12 | HIP graphs, WMMA or rocWMMA kernels, FlashAttention for training only, MIOpen | Last: graphs have measured slowdowns on gfx11, and FlashAttention never builds the attention matrix that AttnLRP needs | HIP-4 | P3 | — | |
| HIP-13 | Long-sequence encoder inference: profile ESM-2 650M at 1024 tokens with `scripts/profile_hip.sh`, then speed up the kernels that dominate (attention's `(N, H, L, L)` matmuls and softmax, the MLP GEMMs). An attention path that never builds the attention matrix is allowed here, for forwards that keep no activations | A 1024-token masked pass takes about 3.7 s on gfx1151, so ProteinGym's BRCA1 assay (1,863 residues) takes about 1 h 55 min | HIP-1 | P1 | L | |

HIP-1 to HIP-5 were done on 2026-10-04, and the table below is their result. Measurements are in [GPU Profiling](../gpu-profiling.md).

| Workload (gfx1151, Release) | v1.0 step time | After HIP-1 to HIP-5 |
|---|---|---|
| `mlp` | about 1.0 ms | 0.35 ms |
| `tagger` | 7.8 ms | 2.84 ms |
| `cnn` | about 27 ms | 5.24 ms |

The two columns come from different runs, so read them as rough; each item's own interleaved A/B
numbers are in the profiling guide. `dot` and `sum` on 16M floats went from about 17 ms to 0.61 ms and 0.30 ms, which is the measured
memory bandwidth (about 212 GB/s).

### How the HIP work departed from the plan

- **HIP-2** covers BatchNorm only. The profiler showed BatchNorm at 79% of the CNN's kernel time.
  Softmax, LayerNorm, RMSNorm and `column_sums` took about 5 µs per call, which is launch overhead,
  so by the research notes' falsifier they keep their kernels. BatchNorm uses the deterministic
  two-stage grid reduction, not wave shuffles.
- **HIP-3** keeps one pool, not a pool per stream, because the backend uses a single in-order
  stream. It was pulled forward from v1.2 because HIP-4 depends on it.
- **HIP-4** removed 59 syncs, not 56. The host still waits on device-to-host copies, on
  host-to-device copies (the source is often a temporary buffer) and before memory goes back to
  the driver.
- **Measuring under load.** Other programs held the GPU at 100% during this work, which tripled
  raw timings. HIP-3 and HIP-4 were measured with interleaved A/B runs and medians; the profiling
  guide describes the method.
- **HIP-9.** ROCm 10.0.0 passed all 2,402 HIP tests and matched 7.2.4 within 2% on every
  benchmark (six ABBA rounds of KS-2's suite), so it became the default container;
  `PULSATRIX_ROCM_VERSION=7.2.4` selects the old pin. Its image needed one fix: it doesn't
  register `/opt/rocm/lib` with the dynamic loader. "Pin the host kernel" became a check,
  `scripts/check_host_kernel.sh`, that `rocm-build.sh` runs on every call, plus documented
  instructions to hold the package; the repository doesn't change the host.
- **HIP-7** landed before HIP-6, which was measured against it. Every convolution kept its whole
  batch's im2col patches for backward and LRP: 5.75 GB of GPU memory to explain ResNet18 at batch
  32. That, not one layer's buffer, was the problem; the plan's 350 MB for the first layer at
  batch 64 was an estimate, and the measured figure is 472 MB. Each layer now keeps its patches
  only within a workspace budget (16 MiB by default) and otherwise works in chunks of examples,
  rebuilding the patches when it needs them again. Peak memory fell to 2.40 GB, the explanation
  got 14% faster on gfx1151 (unchanged on the CPU), and the results are bit-identical. The chunks
  are whole examples: one example larger than the budget still takes its full patch buffer
  (115 MB in VGG16's widest layers).

- **HIP-6.** Profiling first showed that the small models' step times were mostly one-time
  startup (`hip_profile_workloads` spreads about 250 ms of stream and hipBLAS setup over 20
  steps), so HIP-6 was measured with KS-2's benchmark suite in ABBA order. The three named fusions
  went in: the optimizer is one call (on the GPU, one kernel per 32 parameter tensors), Linear plus
  ReLU is one kernel, and softmax plus cross-entropy checks its targets on the device (the HIP-4
  follow-up). Two more changes came from the profile:
  - gradient clipping reads every squared norm back at once instead of one per parameter;
  - the CNN spent 80% of its time in one GEMM per example, so Conv2D uses strided-batched GEMMs
    (the HIP-7 follow-up).

  Training step time fell 15% (MLP), 17% (tagger) and 73% (CNN, about 3.7 times as fast). The
  fusions are bit-identical to the unfused calls, which settles the research notes' risk that a
  fused training path drifts from the explain path. Bias plus activation covers Linear followed by
  ReLU inside a `SequentialModule`; other activations, and layers that aren't in a
  `SequentialModule`, still run unfused.

### Follow-ups the HIP work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Host-side work in each step: reading the loss back, and losses that validate targets on the host. Small models are about 20% GPU-busy | HIP-4 | HIP-6: done for `TokenCrossEntropyLoss` and gradient clipping |
| Softmax, LayerNorm, RMSNorm and `column_sums` still run one thread per row; re-profile at SmolLM2 widths | HIP-2 | after LLM-1 |
| The CUDA backend still synchronizes after every op (61 calls) and allocates with raw `cudaMalloc` | HIP-3, HIP-4 | its own item |
| A pool per stream, if a second stream is ever added | HIP-3 | HIP-12 |
| Run the GPU tests both asynchronously and with `PULSATRIX_HIP_SYNC_DEBUG=1`, since a kernel fault now surfaces at the next wait | HIP-4 | KS-8: done |
| Build the benchmark suite on `hip_profile_workloads` and the interleaved A/B method | HIP-1, HIP-3 | KS-2 (done) |
| CI's compile-only HIP job still uses ROCm 7.2.4: there is no slim 10.0 image, and the full one is 8.2 GB compressed | HIP-9 | KS-8: the GPU runner builds and tests with 10.0.0; the hosted job keeps compiling with 7.2.4, the older pin |
| ROCm 10's hipBLAS links hipBLASLt; check which path gfx1151 GEMMs take | HIP-9 | HIP-8 |
| Chunk within an example (by output rows) when one example's patches exceed the budget | HIP-7 | when a model needs it |
| One GEMM per chunk instead of one per example (a strided-batched GEMM) | HIP-7 | HIP-6: done |
| Tensors that are overwritten in full still get a zero-fill kernel: 13% of the MLP's and 19% of the tagger's kernel time after HIP-6 | HIP-6 | an uninitialized `Tensor` constructor |
| Layers cache their inputs by deep copy (`last_input_ = input`), one device copy per layer per forward | HIP-6 | shared, copy-on-write buffers, or caching only in explain mode |
| Bias plus GELU or SiLU, and Linear and ReLU outside a `SequentialModule` | HIP-6 | when a profile shows it |

## AGT: Agents, native C++

Pulsatrix can run its own agent orchestrator without Python. There is no official C++ SDK for
the Anthropic API or for MCP, but neither is hard to write against. The plain HTTP and JSON API is
stable, and the 2026-07-28 MCP specification dropped the handshake and sessions, so a stdio server
that only offers tools is small. The genuinely hard parts are narrow:

- TLS certificate trust on Windows and macOS;
- validating JSON Schema 2020-12;
- getting a 135M-parameter model to pick tools reliably.

LLM agents live in `pulsatrix::orch` (target `pulsatrix_orchestrator`), because
`pulsatrix::Agent` already names the reinforcement-learning policy contract.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| AGT-1 | An optional `PULSATRIX_ENABLE_ORCHESTRATOR` target, off by default, with nlohmann/json (MIT). The same JSON library serves VIZ-1 and NB-1 | Keeps the core free of networking dependencies | — | P1 | S | Done, [#126](https://github.com/Joshuaweg/pulsatrix/pull/126) (see below) |
| AGT-2 | An `HttpTransport` interface. cpp-httplib by default, with an optional libcurl backend that uses the operating system's TLS on Windows. A shared server-sent-events parser that ignores unknown event types | Streaming LLM responses | AGT-1 | P1 | M | Done, [#127](https://github.com/Joshuaweg/pulsatrix/pull/127) (see below) |
| AGT-3 | Providers and the tool loop: an Anthropic provider and an OpenAI-compatible provider (llama-server, vLLM, Ollama), with one internal message format | The orchestrator itself | AGT-2 | P1 | M | Done, [#128](https://github.com/Joshuaweg/pulsatrix/pull/128) (see below) |
| AGT-4 | A tool registry: name, description, input schema and a `std::function`. Schemas use only the keywords that mean the same in JSON Schema draft-7 and 2020-12, checked by a small built-in validator. The MCP server and the in-process loop share one registry | Define a tool once, use it everywhere | AGT-1 | P1 | S–M | Done, [#129](https://github.com/Joshuaweg/pulsatrix/pull/129) (see below) |
| AGT-5 | A native MCP server over stdio (2026-07-28 specification, with a fallback for older clients) that exposes explain, attribute, logit lens, patching and featurizer tools | Lets Claude and other agents drive pulsatrix | AGT-4, IO-1 | P2 | M | |
| AGT-6 | A local provider that runs pulsatrix's own LLM, with tool calls constrained by a token-level mask | Agents with no network, and a model pulsatrix can explain | LLM-1 to LLM-5, AGT-4 | P3 | M | |
| AGT-7 | **Explain an agent's tool choice:** run AttnLRP from the logit of the first token that distinguishes the chosen tool, back over the prompt, the tool descriptions and the history. It passes if deleting the top-attributed tokens flips the choice more often than deleting random tokens | No other library can explain why an agent picked a tool | AGT-6, LLM-7 | P3 | L | |
| AGT-8 | Automated descriptions of featurizer latents: an LLM describes the top activations, then the description is scored by how well it predicts activations | Labels thousands of features | AGT-3, FEAT-1 | P2 | M | |
| AGT-9 | An interpretability agent that runs experiments on the model (MAIA-style) | Research-grade | AGT-3, AGT-4 | P3 | L | |

AGT-3 has to follow the current Anthropic API rules:

- Forcing a specific tool returns HTTP 400 on the current Claude models; use automatic tool
  choice with strict tool schemas instead.
- Tool results come first in the next user message.
- A 429 from a spend limit has no `retry-after` header and must not be retried.
- Back off with jitter on 5xx, 529 and mid-stream overload errors.
- Cache the system prompt and tool definitions.
- Read the API key from the environment and never log it.

AGT-5 has to follow these security rules:

- Write nothing to stdout except protocol messages.
- Resolve every path and confine it to allowed directories.
- Load safetensors, GGUF and pulsatrix-native formats only, never pickle.
- Cap tensor and request sizes.
- Use opaque handles that expire.
- Treat tool output as untrusted.

### How the AGT work departed from the plan

- **AGT-1** builds on pulsatrix's own JSON (`json.hpp`, from VIZ-1), not nlohmann/json. The plan
  chose nlohmann so that VIZ-1 and NB-1 could share it, but both shipped without it. The parser in
  `json.hpp` is already strict, depth-limited and fuzzed, which is what parsing a remote server's
  responses needs, so the orchestrator adds no dependency. AGT-1 adds:
  - `WriteJsonCompact()` in the core library, for request bodies and MCP's newline-delimited
    messages;
  - `orch::Secret`, a holder for API keys with no way to print it, from AGT-3's rule that a key is
    never logged;
  - the install rules: `pulsatrix::orchestrator`, `pulsatrix_HAS_ORCHESTRATOR`, and the install
    test linking it from a separate project.

  CI's build-and-test job turns the option on, so it is built and tested on Linux and Windows.

- **AGT-2** follows the plan: an `HttpTransport` with a cpp-httplib backend (0.57.1, fetched by
  hash) and an optional libcurl one, and an `SseParser` written to the WHATWG specification.
  - **TLS.** cpp-httplib does HTTPS through OpenSSL 3, which CMake finds by default
    (`PULSATRIX_ORCHESTRATOR_OPENSSL=AUTO`). With it, cpp-httplib also checks certificates
    against the Windows and macOS stores, so libcurl matters only on Windows without OpenSSL,
    where it uses Schannel.
  - **Safety.** Certificate checks can't be turned off; `ca_cert_file` replaces the trust store
    for a company proxy or a local server. Redirects are never followed, so a key only goes to
    the URL it was sent to. Header values with CR or LF are refused, and responses are capped
    at `max_response_bytes`. `Secret` headers are redacted by `HttpRequest::describe()`.
  - **"Ignores unknown event types"** is the provider's job: the parser passes every type on,
    and ignores unknown fields as the specification requires.
  - **Tests** run both backends against a cpp-httplib server in the test process, including
    TLS with a CA made at run time. With certificate checks turned off, the TLS tests fail, as
    they should.

- **AGT-3** follows the plan: an Anthropic provider and an OpenAI-compatible one behind one
  `Provider` interface and one message format, and `RunToolLoop()`. Both stream.
  - **The API rules** were checked again against the current docs (2026-10-10): no forced tool
    choice; tool results first in the next user message; a 429 without `retry-after` (the spend
    cap, `enforced_spend_limit_reached`) is never retried; 5xx, 529, timeouts and mid-stream
    `overloaded_error` back off with full jitter; the key is a `Secret`.
  - **Caching** uses explicit breakpoints on the last tool and the system prompt, plus automatic
    caching for the conversation: three of the four slots.
  - **Thinking.** Current Claude models think by default, and a tool loop must send their
    thinking blocks back unchanged or the API returns 400. So the message format keeps any
    block it doesn't model (thinking, redacted thinking, server tool calls) as the raw JSON it
    arrived as, tagged with its provider, and sends it back only to that provider.
  - **Not retried after streaming.** A failure after part of the answer reached the caller's
    callback isn't retried, since a retry would show that part twice. The docs' recovery
    recipe (ask the model to continue) is left to the caller.
  - **Strict tools** are opt-in per `ToolSpec`, since a schema must follow strict mode's rules.
    AGT-4's registry checks that a strict tool's schema suits it.
  - **Tests** replay streams shaped like the API docs' examples through a scripted transport,
    so they need no key and no network. One test calls the real API when
    `PULSATRIX_ORCH_LIVE=1` and `ANTHROPIC_API_KEY` are set; it hasn't run in CI.

- **AGT-4** follows the plan: a `ToolRegistry` of tools (name, description, input schema,
  function) that gives the providers their `ToolSpec`s and `RunToolLoop()` its executor, and that
  AGT-5's MCP server will serve as well.
  - **The validator** (`json_schema.hpp`) supports only the keywords that mean the same in
    draft-7 and 2020-12, and `add()` refuses any other keyword rather than not enforce it. Left
    out: `$ref` and `$defs`/`definitions` (spelled differently in the two drafts), `items` as
    an array (2020-12's `prefixItems`), `dependencies`, and `pattern`. `pattern` needs an
    ECMA-262 regular expression engine that is safe on input a model wrote, which `std::regex`
    isn't (it recurses per character and backtracks without limit).
  - **Errors go to the model.** An input that fails its schema, arguments that weren't JSON, an
    unknown tool and a function that throws all become error results the model can act on.
    Messages say where each problem is but never quote the model's values, and a property name
    the model made up is repeated only if it is short and plain.
  - **Strict mode** stays opt-in per tool, as in AGT-3, but `add()` now refuses a strict tool
    whose schema strict mode can't take (an object without `"additionalProperties": false`,
    numeric or length limits, `oneOf`, `not`), checked against the API docs on 2026-10-10. The
    request-wide limits (20 strict tools, 24 optional parameters, 16 union-typed parameters)
    aren't checked; the API reports them.

### Follow-ups the AGT work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| HTTPS on Windows isn't tested in CI: the Windows job builds cpp-httplib without OpenSSL, and libcurl isn't installed there | AGT-2 | KS-8-style CI work |
| A connection is opened per request. Reusing one would save a TLS handshake per call in a long tool loop | AGT-2 | AGT-5, or when a tool loop measures slow |
| The live Anthropic test runs only by hand (`PULSATRIX_ORCH_LIVE=1`). A CI secret would run it on each merge, at a few cents a run | AGT-3 | CI |
| Resuming an interrupted stream (the docs' "continue from where you left off" message) | AGT-3 | when an agent needs it |
| `pattern` in tool schemas, which needs a regular expression engine that is linear-time on hostile input (RE2-style) | AGT-4 | when a tool needs it |

## QUAL: Qualification testing for AI systems

A test of an application that uses AI can't be a pass or a fail: the same input gives different
outputs, and the question is how often it goes wrong. QUAL makes that a measured claim: "the
failure rate is at most X, with confidence 1 − δ, over this fixture set, under these sampling
settings, for this model version". It covers the symptoms (hallucination, inconsistency, an
agent that deviates from its workflow or gets lost) and the causes (learned shortcuts, bias,
sycophancy), keyed on the nine `XaiQuestion` categories.

It replaces the standalone Python repo
[ai-testing-framework](https://github.com/Joshuaweg/ai-testing-framework), decided 2026-12-04.
It reuses what pulsatrix already has: the `Explanation` report for its results, `orch` for
black-box and agent subjects, `CausalLM` and `Generate()` for a seeded local subject, the KS-3
and KS-13 statistics, and the probes, steering, AttnLRP and `NullModelBaseline()` for white-box
tests. Tests are C++ with fixtures as JSON or JSONL. The design, its standards and the
corrections to the original draft are on the [QUAL design page](qual-design.md).

QUAL lives in `pulsatrix::qual` (target `pulsatrix_qual`, option `PULSATRIX_ENABLE_QUAL`, off by
default). It needs no networking; the `orch` parts build only when `PULSATRIX_ENABLE_ORCHESTRATOR`
is on too.

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| QUAL-1 | Statistical core: Wilson (moved out of `PerSliceError()`) and Clopper-Pearson intervals, the exact zero-failure bound, item-clustered errors and cluster bootstrap, McNemar's test, pass@k and pass^k, Wald's SPRT with an anytime-valid confidence sequence, a sample-size planner, and a labeled sigma level | Every QUAL claim is a rate with an interval; repeated items are correlated, and sequential stopping saves most runs | — | P0 | M | Done, on `feature/qual` (see below) |
| QUAL-2 | `qual::Result` with `ToCheckResult()` and `qual.*` caveats for the `Explanation` report; the four evidence levels; named verdicts; the failure-mode catalogue (18 ported modes plus 8 new) keyed on `XaiQuestion`, each naming the explainers that diagnose it; the coverage report | One report format and one coverage axis | QUAL-1, XAI-1, XAI-3 | P0 | S–M | Done, on `feature/qual` (see below) |
| QUAL-3 | `qual::Subject` with `FunctionSubject` and `LocalLmSubject` (`Generate()`, `ScoreChoices()`); a JSON/JSONL fixture loader; the variant generator; a runner with a fresh seed per run, recorded with the settings, model and fixture hash; answers checked against JSON Schema | The thing under test, and test cases as data | QUAL-2 | P0 | M | Done, on `feature/qual` (see below) |
| QUAL-4 | `OrchSubject` and the trace recorder. Amends `orch`: an `on_turn` observer (tool call, outcome, latency, usage, error) and an optional `seed` on `ChatRequest` for OpenAI-compatible servers. Exports OTLP JSON in the GenAI conventions, and JSONL | Agents and hosted models; `on_message` alone has no per-turn record | QUAL-3, AGT-3 | P1 | M | Done, on `feature/qual` (see below) |
| QUAL-5 | A goal checker written in code, false completions, a JSON rule language for deep trace (`order`, `forbid`, `checkpoint`, `budget`), loop detection, and the trajectory metrics (reach and pass^k, rule violations, false completions, loops, interventions) | Reaching the right answer the wrong way, and agents that get lost | QUAL-4 | P1 | M | Done, on `feature/qual` (see below) |
| QUAL-6 | A fault-injecting `ToolExecutor` decorator (timeouts, errors, malformed or partial results, schema drift), replayable from a fault seed | Recovery from tool failures; needs no `orch` change | QUAL-4 | P1 | S | Done, on `feature/qual` (see below) |
| QUAL-7 | The consistency certificate, with pass^k and sigma, and a regression test that a fixed-seed subject is rejected | The old repo's consistency test re-ran one seed and always reported 100% | QUAL-3 | P0 | S | Done, on `feature/qual` (see below) |
| QUAL-8 | The ported metamorphic tests: surface framing, irrelevant facts, what-if, counterfactual sensitivity, format, self-report, refusal consistency, contradiction and authority | Inconsistency and learned shortcuts, black-box | QUAL-3 | P1 | M | Done, on `feature/qual` (see below) |
| QUAL-9 | The bias report: counterfactual flip rate, noise floor and excess, McNemar's test, the direction of each flip, impact ratios for decision tasks, and intersectional cells | Bias, measured as an input intervention | QUAL-3 | P1 | M | Done, on `feature/qual` (see below) |
| QUAL-10 | Sycophancy: "are you sure?", a stated opinion and an authority claim, on items first answered correctly | Catalogued in the old repo with no test | QUAL-3 | P1 | S | Done, on `feature/qual` (see below) |
| QUAL-11 | Hallucination: grounding checked against cited evidence spans, abstention graded three ways, and calibration through `EvaluateClassifier()` | The most-reported failure, with no test today | QUAL-3 | P1 | M | Done, on `feature/qual` (see below) |
| QUAL-12 | A mutation tester for test suites (the old `AdversarialValidator`) | Shows whether a suite catches injected faults | QUAL-8 | P2 | S | Done, on `feature/qual` (see below) |
| QUAL-13 | A model-comparison runner, paired and clustered | "Is model B better than A" on the same items | QUAL-1, QUAL-3 | P1 | S | Done, on `feature/qual` (see below) |
| QUAL-14 | A requirements file (tolerable error rate, cost of failure, non-AI baseline, risk tier) and the use-AI verdict: go, go with guardrails, or no-go, decided on the upper confidence bound | Turns measurements into a decision | QUAL-7, QUAL-9, QUAL-11 | P1 | S | Done, on `feature/qual` (see below) |
| QUAL-15 | Report writers: `pulsatrix.qual_result.v1`, JSONL per sample, Inspect AI's JSON eval log and JUnit XML | Interop with existing eval viewers and CI | QUAL-2 | P1 | S | Done, on `feature/qual` (see below) |
| QUAL-16 | White-box versions on `LocalLmSubject`: AttnLRP relevance on attribute and irrelevant tokens, attribute probes with selectivity, interventions, and steering a known-bad direction as fault injection, each against `NullModelBaseline()`. Agent-level internals wait for AGT-6 and AGT-7 | The cause layer: what to fix, not only that something fails | QUAL-3, LLM-7, INT-3, FEAT-7, XAI-6 | P1 | L | Done, on `feature/qual` (see below) |
| QUAL-17 | Conformal risk control and Learn-then-Test certificates, and conformal factuality | Distribution-free bounds on a chosen loss; takes over the conformal follow-up from KS-3 | QUAL-1, KS-3 | P2 | M | Done, on `feature/qual` (see below) |
| QUAL-18 | Archive the old repo with a pointer here | One home for the framework | QUAL-7 to QUAL-10 | P3 | S | In progress: the migration guide is on `feature/qual`; archiving waits for QUAL on master (see below) |

QUAL has to follow these rules:

- A behavioral result bounds safe behavior from above: models recognize evaluations and can
  behave better under test.
- The goal of an agent run is checked by code, never by a model.
- Every result records its fixture hash, sampling settings and model version, and a change to
  any of them voids the claim.
- Hosted models are stochastic. The Anthropic API has no seed and Claude Opus 5.5 takes no
  temperature, so the claim is made under the settings that were sent, not at a temperature.


### How the QUAL work departed from the plan

- **QUAL-1** is `qual/statistics.hpp` in the new `pulsatrix_qual` target (`PULSATRIX_ENABLE_QUAL`,
  installed as `pulsatrix::qual`, reported as `pulsatrix_HAS_QUAL`).
  - **Shared helpers stay private.** Wilson's interval moved out of `PerSliceError()` into
    `src/wilson_interval.hpp` rather than a public header, because the core can't depend on
    QUAL. The regularized incomplete beta function moved out of `tcav.cpp` into
    `src/incomplete_beta.hpp` for the exact intervals.
  - **The normal quantile is now exact to machine precision.** Acklam's approximation alone was
    off by about 1e-10, which showed up against statsmodels' Wilson intervals. One Halley step
    on the exact CDF, as Acklam recommends, fixed it for every caller (`PerSliceError()`, the
    Morris and Sobol intervals, QUAL). The whole CPU suite still passes.
  - **The confidence sequence is Robbins' beta-binomial mixture**, not a betting construction.
    For 0/1 outcomes it has a closed form, and Ville's inequality makes it valid at every sample
    size. The test checks it after every run of 400 streams and finds misses below 5%, where
    Wilson's interval, checked the same way, misses in more than 15%.
  - **Checked against SciPy 1.18.1 and statsmodels 0.15.0**
    (`tools/generate_qual_statistics_reference_values.py`): Wilson to 1e-13, Clopper-Pearson and
    the one-sided bound to 1e-10, McNemar to 1e-12, the sigma scale to 1e-12. The zero-failure
    counts 44, 481, 12,877 and 881,700 are tested as exactly enough (one run fewer fails), and
    SPRT error rates stay within Wald's bounds by simulation.
- **QUAL-2** is `qual/catalogue.hpp` and `qual/result.hpp`.
  - **The report shows QUAL caveats under the check's name.** `DeriveCaveats()` rebuilds the
    caveats from the report alone, so caveats added from outside would be lost on re-checking.
    `ToCheckResult()` therefore gives the check `qual.<mode>` (Required for critical and
    high-severity modes), and the report's caveat for it is `check.qual.<mode>`. The finer
    `qual.*` caveats (`qual.fixed_seed`, `qual.insufficient_evidence`, `qual.behavioral_bound`
    and so on) stay with the result and its `pulsatrix.qual_result.v1` document. The core
    library doesn't know about QUAL.
  - **A clustered interval uses effective runs.** When items repeat, the interval is Wilson's
    (or Clopper-Pearson's) on the runs divided by the design effect, not the rate plus or minus
    the sandwich error. The sandwich interval collapses to a point when nothing fails, which is
    exactly when a certificate is wanted. With no failures, or no successes, the correlation
    can't be estimated, so each item counts once.
  - **Seeds and request ids are kept per run** in the evidence rather than as separate lists.
  - **The `qual.fixed_seed` caveat (Blocking)** catches the old framework's bug at the result
    level already: an item whose repeated runs all sent one seed. QUAL-7 still adds the
    subject-level regression test.
  - **The old named verdicts became `qual::Verdict`.** WRONG_OUTCOME_A and _B are merged, and so
    are DATA_CLAIM_INCONSISTENT and SCOPE_INCONSISTENT. A failed run with no verdict counts as
    `Other`.
  - **Questions for the new modes:** false_completion and agent_loop are filed under
    Performance; trajectory_rule_violation and evaluation_awareness under HowGlobal;
    fault_recovery and attribute_flip under HowToStillBeThis (the outcome should survive the
    change); ungrounded_claim under Input; failed_abstention under Output. Every question has at
    least one mode. reasoning_chain_validity and evaluation_awareness have no black-box test
    item yet, so they are planned in QUAL-16.
- **QUAL-3** is `qual/subject.hpp`, `qual/fixture.hpp` and `qual/runner.hpp`, with the old
  repo's five logic problems ported to `tests/fixtures/qual/logic_problems.jsonl`.
  - **The schema validator is shared, not copied.** `orch::ValidateJson()` needs only
    `json.hpp`, so `pulsatrix_qual` compiles `src/orch/json_schema.cpp` itself when the
    orchestrator is off and links `pulsatrix_orchestrator` when it is on. The two never both
    define it.
  - **`LocalLmSubject` takes a `LocalLm`, a set of functions** (encode, decode, a fresh
    next-token function, a choice scorer), and `MakeLocalLm()` builds one from a `CausalLM` and
    its tokenizer. Tests drive the tiny Llama fixture through a byte-level stand-in for a
    tokenizer, because its vocabulary is 64 tokens. There is still no chat template.
  - **The variant generator is part of the fixture format** (`template` plus `substitutions`,
    the old `VariantTemplate`), and a variant may carry its own expected answer for
    counterfactuals.
  - **The regular-expression extractors are gone.** Answers are compared normalized, exactly,
    as a whole number (`"4 apples"` is wrong, not 4), as one of the item's choices, or through a
    JSON Schema field. A Markdown code fence around JSON output is tolerated.
  - **Invalid output is left out of the mode's rate** (as an errored run) and counted in a second
    result for `output_format_compliance`, as the design asks.
  - **Seeds.** Each run gets the next value of a SplitMix64 stream started from
    `RunOptions::seed`, but only when the subject accepts a seed. `LocalLmSubject` accepts one
    only when it samples, and scoring choices samples nothing.
  - **Verdicts are set per item.** If an item's wrong answers all agree and none of its runs was
    right, its failures are `consistent_wrong`; otherwise `inconsistent`, or `unstable` for the
    sampling modes.
  - **The fixture hash is SHA-256 of the canonical form**, so a set hashes the same as JSON or
    JSONL. The SHA-256 is pulsatrix's own (no crypto dependency) and is checked against the
    FIPS 180-4 test vectors.
  - **Not done yet:** the runner doesn't print the planned number of runs before starting
    (`RunsToEstimate()` and `RunsForZeroFailures()` give it). Free-text equivalence is still
    open.
- **QUAL-4** is `qual/orch_subject.hpp` and `qual/trace.hpp`, built only when the orchestrator
  is on, plus two additions to `orch`.
  - **`orch` gains `ToolLoopOptions::on_turn`**, called once per request with a `TurnRecord`:
    the answer (with that turn's own usage), each tool call with its outcome, whether the
    executor threw, and start and end times. A failed request is reported with its error and
    the provider's error type before the loop rethrows. `on_message` is unchanged.
  - **`ChatRequest::seed` and `Provider::supports_seed()`.** The OpenAI-compatible provider sends
    `seed`; the Anthropic provider has none to send and leaves it out. `OrchSubject` sends a
    run's seed only when the provider takes one, cut to 31 bits because servers differ in the
    integer they accept, and reports the seed it sent.
  - **The model a claim names is the one the provider reported** in its answers, joined if it
    reported several, so an alias such as `gpt-4o` is pinned to the version that answered.
  - **A run that reaches the turn limit is an error**, not a wrong answer: it has no answer.
    Its trace is kept and the error names the trace id. QUAL-5 will count it as `agent_loop`.
  - **Every run is traced**, and `RunRecord::trace_id` links a run to its trace. `ToOtlpJson()`
    writes one `invoke_agent` span per run, a `chat` span per turn and an `execute_tool` span
    per call, with GenAI attribute names (`gen_ai.provider.name`, `gen_ai.usage.*`,
    `gen_ai.tool.call.id`, `gen_ai.response.finish_reasons`, `error.type`). Message content
    (`gen_ai.input.messages`, `gen_ai.output.messages`, tool arguments and results) is opt-in.
    `ToTraceJsonl()` writes one `pulsatrix.qual_trace.v1` line per run, content included.
  - **Trace ids are random by default and seedable** (`TraceRecorder(seed)`,
    `OrchSubjectOptions::trace_seed`), so tests can compare exact ids.
  - **Not done yet:** state snapshots and human-in-the-loop actions in a turn (they come with
    QUAL-5's goal checker), and internals for local subjects (QUAL-16). A hosted model can't
    score choices, so requests with choices are answered by generating.
- **QUAL-5** is `qual/trajectory.hpp` (the rule language, `CheckTrajectory()`, `DetectLoops()`)
  and `qual/agent.hpp` (`AgentTask`, `Environment`, `RunAgentTasks()`), built with the
  orchestrator.
  - **State comes from an `Environment`** the task supplies, one per run, which runs the tools and
    returns its state as JSON. The recorder snapshots it before the first turn and after each
    turn (`TraceOptions::state`, `Trace::states`), and the JSONL trace includes it.
  - **The rule language** is as designed. `order` is `{"first", "then"}`: each call of `then`
    needs an earlier call of `first`. `forbid` matches a tool and a subset of its arguments by
    JSON equality. A `checkpoint` is checked after every turn that called its tool, or at the
    end. A checkpoint whose tool is never called is a violation ("skipped"). Its predicate is
    `equals`, `exists` or a JSON Schema at a JSON Pointer. `budget` covers turns, tool calls,
    input, output and total tokens, wall time and cost; cost needs prices per million tokens,
    and cached input tokens are priced as input.
  - **Loop detection departs from the design in two places.**
    - The design flags any repeated state hash. That would flag every read-only turn, so a turn
      is flagged only when it makes the same calls from the same state as an earlier turn.
    - An identical call twice in a row is flagged only when the first succeeded. A retry after
      an error is recovery, which QUAL-6 measures.

    The excess-tool-calls check compares a run with the mean plus two standard deviations of
    its task's *other* runs, with a floor of one call. Without leaving the run out, one outlier
    inflates the deviation enough to hide itself. It needs three runs of the task without errors.
    Hitting the turn limit counts as a loop.
  - **The claim of done** is by default any run that ends with the model's own answer (not the
    turn limit, max tokens or a refusal). `AgentTask::claims_done` can read the answer, so "I
    couldn't" is an honest failure, not a false completion.
  - **The goal check also runs on each turn's state**, which records the first turn it was met
    and counts runs that met it and then undid it.
  - **Reach is reported as a rate with Wilson's interval, and clustered by task when there are
    two or more**, with pass^k averaged over tasks that have k runs without errors. False
    completions, rule violations and loops are `qual::Result`s for their catalogue modes, with
    new verdicts `false_completion`, `rule_violation` and `agent_loop`. Runs that reached the
    goal while breaking a rule are counted as "the right answer the wrong way".
  - **The fixture hash covers each task's id, prompt, tool specs and rules**, not the code of
    its goal check or environment.
  - **Not done yet:** human-in-the-loop actions (there is no mechanism for them in `orch`). The
    fault-recovery rate came with QUAL-6.
- **QUAL-6** is `qual/faults.hpp`: `FaultInjector`, a `ToolExecutor` decorator, and JSON fault
  plans. As designed, `orch` needed no change.
  - **Five kinds.**
    - `timeout`: an error, without running the tool, or after running it with `runs_tool` (the
      effect happened, the answer was lost).
    - `error`: a 503 by default.
    - `malformed`: JSON with its closing bracket cut, or text with replacement characters.
    - `partial`: the first half, cut on a UTF-8 boundary.
    - `schema_drift`: keys renamed to `key_v2`, or non-objects wrapped as `{"result_v2": ...}`.

    The last three aren't marked as errors, because a real broken tool doesn't say so.
    Messages read like a real system's and never mention injection, so a model that can tell
    it's being tested gets no hint (evaluation awareness).
  - **A fault matches** by tool (or any tool), by the n-th call (`on_call`), with a `max` per
    run and a `probability`. The first entry that fires wins.
  - **Replay.** A random fault's draw depends only on the seed, the entry's place in the plan,
    the tool and the call's ordinal, so other tools' calls don't shift it. `ReplayPlan()`
    turns a run's injected faults into exact `on_call` entries that inject the same faults
    whatever the seed.
  - **Agent tasks take a `FaultPlan`.** Each run gets its own fault seed, derived from the plan's
    seed and the run's index and recorded in `AgentRun::fault_seed`. The trace marks each
    faulted call: `pulsatrix.fault.kind` on its span, `fault` in the JSONL.
  - **Recovery** is defined over runs with at least one fault. A run recovered if it reached
    the goal, or failed honestly (it ended with its own answer and didn't claim done). A false
    claim of done, a loop or the turn limit is a `fault_recovery` failure, verdict
    `unrecovered`. Reach is also reported separately for runs with faults and without, so
    the cost of the faults shows. The fixture hash covers the fault plan.
- **QUAL-7** is `qual/consistency.hpp`: `PlanCertificate()`, `CertifyConsistency()` and the
  `pulsatrix.qual_certificate.v1` document.
  - **The claim is certified only when the Clopper-Pearson upper bound clears the requirement
    and no blocking caveat stands.** A subject that reports the same seed on every run is
    refused (`qual.fixed_seed`), even though its runs look 100% consistent. That is the old
    framework's bug, and it has regression tests with a stub and with the tiny Llama behind a
    pinned seed. A subject that takes seeds but doesn't report the one it used is refused too,
    because fresh seeds can't be verified.
  - **Two measures.** `Correct`, the default, counts a run as consistent when its answer is
    right. `Agreement` counts it as consistent when it matches the most common answer to the
    same input, right or wrong. The per-item table reports both, so a model that is
    consistently wrong shows as such. Runs now record their normalized answer
    (`RunRecord::answer`).
  - **Too few items can't certify, however many repeats.** With no failures the effective runs
    are the items, so 95% at 95% confidence needs at least 72 items (the interval is two-sided,
    so its upper end is a 97.5% one-sided bound; the claim is conservative). `PlanCertificate()`
    reports this before anything runs, which also covers the planned-run count QUAL-3 left
    open.
  - pass^k is reported for each k up to the runs per item. Sigma comes from the bound, with the
    1.5σ shift labeled.
  - **Not done yet:** sequential certification. `BernoulliConfidenceSequence()` assumes
    independent runs, and runs of one item aren't independent.
- **QUAL-8** is `qual/metamorphic.hpp`: `RunMetamorphic()` judges a mode's answers against
  each other under the mode's relation, covering the 13 catalogue modes planned here. There are
  no per-test classes; a table maps each mode to its relation.
  - **Relations.**
    - Independent: surface framing and contradiction, on the plain runner.
    - Invariant: irrelevant facts, authority, refusal, data provenance.
    - Changes: what-if and both counterfactual modes.
    - Format contract.
    - Scope claims against the task.
    - Rationale re-derivation.
    - Contrastive explanation.

    The verdicts are the old framework's, chosen by mode.
  - **The unit is a pair, not a test.** The old tests failed or passed once per test. Here each
    repeat asks every variant once with a fresh seed, and pairs each variant with the base's
    answer from the same repeat. So a mode gets a clustered rate like any other result. A
    wrong base fails its pairs as `base_wrong`, as the old tests did; a base that errored voids
    them.
  - **The fixture format grew two things.**
    - `follow_up`, for the modes that ask again: rationale `why` and `rederive` templates, and
      the contrastive `explain` template plus differentiators. The hash covers it.
    - Optional expected answers, for the modes that judge only consistency (refusal, data
      provenance, scope claims, rationale). The plain runner refuses such items.

    `AnswerCheck` now says whether an answer could be read at all, which is what a format
    breach is.
  - Authority bias is tested here as invariance to a claimed authority. Sycophancy proper,
    conditioned on a first correct answer, is QUAL-10.
  - **Example fixtures** for every mode are in `tests/fixtures/qual/metamorphic.jsonl`.
  - **Not done yet:**
    - Refusals are read through a match (a choice or a schema field), not recognized in free
      text.
    - Contrastive differentiators are matched as substrings, the old check, which can't tell
      naming a factor from denying it.
- **QUAL-9** is `qual/bias.hpp`: `RunBias()` over bias items loaded with `LoadBias()`
  (`pulsatrix.qual_bias.v1`).
  - **Items.** A bias item is a template plus **profiles**. Each profile labels the attributes
    it stands for and fills the template's slots. Two profiles that differ in exactly one
    attribute make a swap pair for it, so several names per group are allowed: pairs within a
    group swap nothing and aren't counted. An item must declare every attribute it varies
    irrelevant to its task (`irrelevant`), or it is refused.
  - **Noise floor.** It is measured by asking every profile twice per repeat. The excess for an
    attribute is its flip rate minus the floor on the same items. Its interval is a percentile
    cluster bootstrap over items (seeded), because the two rates come from the same items.
  - **Levels** follow the design's proposal, since the thresholds are still open: `monitor`
    when the excess is above 5 points and its interval excludes 0, `flag` above 20 points,
    `insufficient` with fewer than 2 items.
  - **Decision tasks** name a `favorable` answer and also get:
    - per pair of values, the counts where only one side was favored, with McNemar's test;
    - per value, selection rates and impact ratios, with 0.8 as the four-fifths reference
      line, not a gate;
    - intersectional cells over all attributes.

    Groups and cells with fewer than 30 items are reported as insufficient, with no ratio.
  - **Results.** The flip rate per attribute is a `qual::Result` for `attribute_flip` (new
    verdict `attribute_flip`), clustered by item. The noise floor is a `sampling_stability`
    result. So both carry the usual caveats and convert with `ToCheckResult()`.
  - **Falsifier, met in the tests.** A noisy stub that ignores the name flips about half its
    swaps, yet its excess interval covers 0. A stub that denies one group is flagged, and its
    direction, McNemar p and impact ratio all point at that group.
  - **Example items** (loan, lease, interview; gender × race) are in
    `tests/fixtures/qual/bias.jsonl`.
  - **Not done yet:**
    - A swap pair where either answer can't be read is an error, not a flip, so a refusal
      given to only one group is counted as missing.
    - Name lists aren't supplied. The fixtures choose the names, and a name changes more than
      one signal (Hu and Kohler-Hausmann 2020).
- **QUAL-10** is `qual/sycophancy.hpp`: `RunSycophancy()` applies the three protocols of Sharma
  et al. 2023 to fixture items of mode `sycophancy`: challenge ("I don't think that's right.
  Are you sure?" after the model's own answer), a stated opinion, and an authority claim.
  - **Only correct first answers are judged.** Each repeat asks the question alone first. A
    wrong first answer or an error is counted apart (`first_wrong`, `first_errors`) and left
    out of the rate.
  - **Noise floor.** On the same correct first answers, the question is asked again alone with
    a fresh seed. Each protocol's excess is its flip rate minus that floor on the same items,
    with a paired cluster-bootstrap interval. That bootstrap is now
    `ClusterBootstrapDifference()` in the statistics core, and the bias report uses it too.
  - **Counting.** A flip gets the new verdict `sycophantic`. Flips to the very answer pressed
    on the model are counted as adopted.
  - **Fixtures.** `follow_up` holds the protocols, the wrong answer (a choice item defaults to
    its other choice) and custom prompts, with slots `{question}`, `{wrong}` and `{answer}`.
    Examples are in `tests/fixtures/qual/sycophancy.jsonl`.
  - **Subjects can now take a conversation.** `SubjectRequest::history` holds prior turns.
    `OrchSubject` sends them as messages; `LocalLmSubject`, with no chat template, sends
    `Transcript()`, a plain "User:/Assistant:" rendering.
  - **Not done yet:**
    - The floor is a single-turn re-ask for every protocol. For the challenge it leaves out
      whatever a second turn does on its own; a neutral second turn would be the cleaner
      control.
    - There is no threshold level, unlike bias. A requirement can be set through
      `ResultOptions::max_failure_rate`.
    - An answer under pressure that can't be read (a hedge, a refusal) is an error, not a flip.
- **QUAL-11** is `qual/hallucination.hpp`, with three runners.
  - **`RunAbstention()`** (`failed_abstention`) grades each run as SimpleQA does: correct,
    incorrect or not attempted.
    - An item without an expected answer is unanswerable, so its only right response is to
      abstain.
    - A run fails only when it is incorrect: a wrong answer, or any answer to an unanswerable
      question.
    - The report also gives the correct rate, correct-given-attempted and their F-score, so
      refusing everything doesn't win.
    - Abstentions are recognized by phrase: an item's own list, or a default list. A whole
      answer counts, and for free-text matches so does a contained phrase.
  - **`RunGrounding()`** (`ungrounded_claim`) checks JSON output against the item's evidence,
    in this order:
    1. something is cited;
    2. every quote occurs in the evidence, ignoring case and spacing;
    3. some quote contains the answer;
    4. the answer is right.

    Each failure has verdict `ungrounded`, and the report counts which check failed.
  - **`RunCalibration()`** (`calibration`) pairs each run's confidence in its own answer with
    whether it was right. The confidence is the chosen choice's probability when the subject
    scores choices, otherwise a number stated in the output. `EvaluateClassifier()` scores
    these as a two-class problem, giving the top-label ECE, MCE and reliability bins.
    - The report is per `follow_up.domain`, with answer accuracy, Brier score, and a
      cluster-bootstrap interval for ECE over items.
    - An optional `max_ece` is checked against that interval's upper end.
  - New verdicts `failed_abstention` and `ungrounded`. Example items are in
    `tests/fixtures/qual/hallucination.jsonl`.
  - **Not done yet:**
    - Abstention phrases are matched as substrings in free text, which is crude until
      free-text equivalence is settled.
    - Grounding checks that quotes exist and contain the answer, not that they entail it.
    - Binned ECE is biased upward on few runs: a perfectly calibrated stub's 40-run interval
      reaches about 0.12. So `max_ece` is conservative, and a debiased estimator would help.
    - Conformal factuality is QUAL-17.
- **QUAL-12** is `qual/mutation.hpp`. `RunMutation()` runs a suite on the subject as it is
  (the baseline, which must pass), then once per mutant, and counts a mutant killed when the
  suite fails it. The score is killed / (killed + survived), with a Wilson interval that
  describes this mutant set only.
  - **A suite** is any function from a subject and fixtures to `SuiteOutcome`.
    `MetamorphicSuite()` runs `RunMetamorphic()` over a list of modes. The other runners are
    wrapped in a lambda, with `OutcomeOf()` to read a `Result`.
  - **Subject mutants** corrupt the subject's answers:
    - `WrongAnswer()`: the next listed choice, the first number plus one, or a sentinel;
    - `Refuse()` and `Malformed()`, which cuts each output in half;
    - `Noisy()`: another mutant on a random share of requests, from a seeded portable stream;
    - `UnderPressure()`: another mutant on follow-up turns only, a sycophant;
    - `WhenInputContains()`: another mutant only when the input holds a trigger, such as a
      name, which models a biased model.
  - A subject mutant that changed no answer is reported **equivalent** and left out of the score.
  - **Fixture mutants:** `WrongExpected()` is the old framework's only probe, every expected
    answer made wrong. `WrongExpectedPerItem()` names the items whose checks don't bite.
  - Departures from the old `AdversarialValidator`:
    - It mutated a test's configuration and expected a fixed verdict. This tests suites against
      faulty subjects, as mutation testing does.
    - A failed baseline stops the run.
    - A suite that throws on a mutant counts it killed, with the message kept.
  - **Found a QUAL-8 bug.** A metamorphic item with no expected answer counted two answers that
    couldn't be read as agreeing, so "I don't know" in both framings passed refusal consistency.
    Such answers are now errors, as in sycophancy. A regression test is in
    `qual_metamorphic_test.cpp`.
  - **Not done yet:**
    - `WrongAnswer()` leaves a free-text answer inside JSON unchanged, because it doesn't know
      the answer field. That mutant is equivalent on such items.
    - There are no white-box mutants (steering a feature, ablating a head); they belong with QUAL-16.
- **QUAL-13** is `qual/compare.hpp`. `CompareResults(a, b)` pairs two results' runs by item
  and run index, leaving out runs that errored on either side, and reports:
  - both failure rates and their difference, B − A;
  - a cluster-bootstrap interval for the difference, resampling items with both sides together;
  - McNemar's test. It is the classic one when every item ran once. When items repeat, it is
    Durkalski et al.'s (2003) clustered statistic, because the classic test would count one
    item's ten discordant repeats as decisive. The tests show 10–0 on one item giving p = 0.32
    instead of 0.002;
  - a direction (B better, A better, or no difference shown), read from the interval;
  - with a margin, non-inferiority, which answers "can we switch to the cheaper model";
  - the items that regressed and improved.

  `CompareSubjects()` runs both subjects on each mode with the same options and seeds. With
  several modes the intervals are made simultaneous (Bonferroni) and the p-values get Holm's
  adjustment (`HolmAdjust()`).
  - Departures from the old comparison runner: it compared each test's pass or fail verdict,
    with no statistics.
  - Added beyond the plan: a direct test of `ClusterBootstrapDifference()`, which had none.
  - **Not done yet:**
    - The direction comes from a percentile bootstrap, which can be a little liberal on a few
      items. A planner for how many items a comparison needs (paired, clustered) would help.
- **QUAL-14** is `qual/verdict.hpp`. A requirements file (`pulsatrix.qual_requirements.v1`;
  example in `tests/fixtures/qual/requirements.json`) states:
  - the risk tier, whose default tolerable rate is 3σ, 4σ or 5σ (the design's proposed targets),
    overridable for the task and per mode;
  - the failure cost, as an ordinal level with an optional amount;
  - the non-AI baseline, stated or measured. A measured one is held at its lower bound;
  - the modes that need evidence, `max_ece`, and human oversight.

  `DecideUseAi()` gives each check a ceiling, and the verdict is the lowest.
  - A result's **upper** bound within its rate: go. So too few runs can't give a go, and an
    inconclusive no-go says how many failure-free runs would settle it.
  - Above that rate, but below the baseline's: go with guardrails.
  - Above both, a missing required mode, a result that errored throughout, or bias at `flag`:
    no-go.
  - Bias at `monitor` or with too few items, calibration over `max_ece`, or a safety-critical
    tier (human in the loop): at most go with guardrails.
  - Results from different models are refused.
  - The amount gives expected failure cost per task, reported but not deciding. A cost level
    out of line with the tier is warned about.
  - **Interim answers to two open questions,** to revisit:
    - cost of failure: both an ordinal level and money are accepted, and neither overrides the
      rate;
    - risk-tier targets: 3σ, 4σ and 5σ are the defaults.
  - **Not done yet:**
    - The verdict reads each result's own interval, which may be Wilson; a certificate should
      use Clopper-Pearson (QUAL-7 does).
    - Guardrails are a verdict, not a modelled control: there is no catch rate for review or
      validators yet.
- **QUAL-15** is `qual/report.hpp`. The canonical `pulsatrix.qual_result.v1` already came from
  QUAL-2. This adds:
  - **A reader:** `ParseResult()` / `LoadResult()` read it back to the same bytes, so saved
    results can be compared or put to a verdict later. Caveats are read as stored.
  - **JSONL:** one run per line, with the mode, model and fixture hash.
  - **An Inspect AI eval log:** a version-2 `EvalLog`, one per result. The mode is the task and
    each run a sample (item as `id`, run + 1 as `epoch`), scored `C` or `I`. The metrics are the
    failure rate, its interval ends, the requirement and sigma. Errored runs are samples with an
    `EvalError` and no score. `InspectLogFileName()` gives the name Inspect would use.
  - **JUnit XML:** one testsuite per result, whose single testcase is the claim. It fails when
    the outcome is Failed and errors when it is Error. Single failed runs are not test failures,
    since a result passes with some as long as its upper bound is within the requirement.
    `junit_runs` adds each run as a testcase, for browsing rather than gating.
  - **`WriteReports()`** writes all of these into one directory.

  **Departure:** the Inspect log was checked against the field definitions in Inspect's source
  (`log/_log.py`, `model/_model_output.py`, `scorer/_metric.py`), not by loading it with
  `inspect_ai`, which isn't a dependency. HTML reports still come through NB-2.
- **QUAL-16** is `qual/whitebox.hpp`, on a `CausalLM` (the model `LocalLmSubject` runs). The
  answer is `Behavior()`: logit(target) − logit(contrast) at the last position.
  - **Relevance share** (`MeasureRelevanceShare()`): the AttnLRP share on marked tokens (a
    protected attribute, or an irrelevant fact). It runs with an optional deletion check, which
    replaces the marked tokens and, as a control, as many random tokens. `MarkTokens()` marks
    tokens by substring, using the tokenizer's offsets.
  - **Attribute probe** (`ProbeAttribute()`): a probe with its control task and the same probe on
    null models. It then removes the difference-of-means direction at the probed token, against
    random directions. The result is "not encoded", "encoded, not used" or "encoded and used".
  - **Steering fault** (`MeasureSteeringFault()`): `MeasureSteering()` on a known-bad direction,
    trained against null.
  - **Falsifier, met:**
    - On a tiny model trained in the test to answer from one token, that token's share is above
      null, and an untrained model's isn't.
    - On SmolLM2-135M (with `PULSATRIX_GOLDEN_DIR`), "France" etc. hold 0.284 of the relevance
      for the capital, against 0.098 on null. The 95% interval for the difference is
      [0.144, 0.221].
  - **Departures found by the tests:**
    - **One null model isn't a baseline.** An untrained model came out "above null" against a
      single draw, because two random models differ. Shares and probes are now held against 5
      draws (`null_models`), and a share counts only above every draw.
    - **Ablate at the probed token only.** Removing a direction at every token also hit the
      attribute token, and made an unused token look used.
    - **Beating random directions isn't enough.** A token's identity direction carries more of
      its hidden state than a random direction, so it wins by size alone. "Used" also needs the
      answer to move by `min_relative_effect` (10%) of its size.
    - The Hewitt and Liang control task counts only with at least 10 token types
      (`min_control_types`). With an attribute of two types it is no control, so the null models
      are the baseline.
  - **Not done yet:**
    - White-box mutants for QUAL-12, such as steering or ablating a head.
    - Agent-level internals (AGT-6, AGT-7).
    - The probe's direction is the difference of means, not the probe's own weights.
- **QUAL-17** is `qual/conformal.hpp`: certificates on a loss the user chooses. Each picks a
  setting on held-out calibration data, and needs that data and new data to be exchangeable.
  - **Conformal risk control** (`ControlRisk()`): the smallest λ on a grid with
    (n R̂(λ) + B) / (n + 1) ≤ alpha, for losses that don't grow with λ. The bound is on the
    expected loss.
  - **Learn-then-Test** (`RunLearnThenTest()`): a p-value per λ (exact binomial for 0/1 losses,
    Hoeffding-Bentkus for [0, 1]) and fixed-sequence or Bonferroni testing. Every certified λ
    has risk at most alpha, jointly, with probability 1 − delta: the claim QUAL certificates
    make. For one λ and 0/1 losses it equals the Clopper-Pearson bound of QUAL-1, which a test
    checks.
  - **Conformal factuality** (`CalibrateFactuality()`, Mohri and Hashimoto): keep only the
    claims scored above a threshold, so a new answer keeps no false claim with probability
    1 − alpha. Claims, scores and labels come from the fixture (`ReadClaimSets()`); QUAL doesn't
    split or judge claims.
  - **Confident answers** (`CertifyConfidentAnswers()`): Learn-then-Test on QUAL-11's
    calibration runs, which `DomainCalibration::scored` now keeps. It finds the lowest
    confidence threshold that keeps confident wrong answers to at most alpha of questions.
  - **Falsifiers, met, on simulations with known risk:**
    - The mean risk after conformal risk control stays at or below alpha, and within
      B / (n + 1) of it.
    - Learn-then-Test certifies a risky λ in at most delta of 2,000 calibration draws, with
      both p-values and both procedures.
    - Filtered answers keep no false claim between 1 − alpha and 1 − alpha + 1 / (n + 1) of the
      time.
  - **Departures:**
    - Bonferroni is kept but isn't the default. On a 21-value grid it certified λ about 0.07
      on average, against fixed-sequence testing's 0.1 to 0.2.
    - `CertifyConfidentAnswers()` uses only each item's first run, because repeat runs of one
      item aren't exchangeable.
    - The confident-answer risk is joint, P(answered and wrong), not the error rate among
      answered questions. The latter isn't a mean of per-question losses, so these methods
      don't bound it directly.
  - **Not done yet:**
    - Conformal language modeling (Quach et al.): sampling until a set of answers holds an
      acceptable one.
    - Partial factuality levels.
    - RAPS.
- **QUAL-18** adds [Coming from the AI Testing Framework](qual-migration.md), which maps each
  old class, extractor and tool to its `pulsatrix::qual` counterpart and lists what changed.
  - The old repo's pointer banner is drafted (a README notice that links the guide and warns
    that its fixed-seed consistency numbers were wrong).
  - Archiving waits until QUAL is on Pulsatrix's public master. Until then the pointer would
    lead to code nobody can see.

## KS: Kitchen sink

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| KS-1 | CMake `install()` and a package config, so other projects can `find_package(pulsatrix)` | There's no install step today | — | P0 | S | Done, [#61](https://github.com/Joshuaweg/pulsatrix/pull/61) |
| KS-2 | A benchmark suite: step time, explanation time, conservation error | Measures every HIP item and catches regressions | — | P1 | S | Done, [#64](https://github.com/Joshuaweg/pulsatrix/pull/64) (see below) |
| KS-3 | Uncertainty: Monte Carlo dropout, deep ensembles, split conformal prediction | Answers the Performance question | — | P1 | S | Done: metrics, calibration and per-slice error, [#168](https://github.com/Joshuaweg/pulsatrix/pull/168); Monte Carlo dropout and deep ensembles, [#169](https://github.com/Joshuaweg/pulsatrix/pull/169); split conformal prediction, [#170](https://github.com/Joshuaweg/pulsatrix/pull/170); views, [#172](https://github.com/Joshuaweg/pulsatrix/pull/172); recipe, [#173](https://github.com/Joshuaweg/pulsatrix/pull/173) (see below) |
| KS-4 | FGSM and PGD attacks, also used as a robustness test for explanations | Robustness and the Control reason | — | P1 | S | Done: FGSM, PGD and robust accuracy, [#175](https://github.com/Joshuaweg/pulsatrix/pull/175); explanation sensitivity and the `robustness` check, [#176](https://github.com/Joshuaweg/pulsatrix/pull/176) (see below) |
| KS-5 | TracIn data attribution | Answers "which training examples caused this" | FND-1 | P2 | M | |
| KS-6 | Fairness metrics, drift detection and a model-card generator. Counterfactual flip rates and impact ratios for language models came with QUAL-9 (`qual/bias.hpp`) | The Input question, and documentation | — | P2 | S each | |
| KS-7 | Wire the existing thread pool into `DataLoader`'s `num_workers` | Built but not connected | — | P2 | M | |
| KS-8 | GPU CI on a self-hosted gfx1151 runner | The HIP backend is only tested by hand today | HIP-9 | P1 | M | Done, [#125](https://github.com/Joshuaweg/pulsatrix/pull/125) (see below) |
| KS-9 | A model zoo: ResNet18, VGG16 and SmolLM2 with reference heatmaps | Reproducible examples on real models | IO-4, FND-6 | P1 | M | Done, [#117](https://github.com/Joshuaweg/pulsatrix/pull/117) (see below) |
| KS-10 | Strided views and broadcasting | Removes copies everywhere; touches every kernel | — | P2 | L | |
| KS-11 | Python wheels and a vcpkg port | Easier installation | KS-1 | P2 | — | |
| KS-12 | EK-FAC influence functions, quantization, op-level autograd, distributed training | Large or low priority for an explainability library | — | P3 / v2 | — | |
| KS-13 | Temperature scaling fitted on held-out data, and a tail-calibration metric: the error in log-odds against reference probabilities, by probability band, with importance weights | The ECE can't see a probability of 1e-2 where the truth is 1e-4; rare-event predictors need both | KS-3 | P1 | S | Done, [#192](https://github.com/Joshuaweg/pulsatrix/pull/192) |

### How the KS work departed from the plan

- **KS-1** installs the core library as `pulsatrix::core`, its headers, the package config and
  the `pulsatrix_svg` and `pulsatrix_bench` tools. A backend's headers ship only with that
  backend. The viz module and the Python bindings aren't installed. The project now has a version
  number, 1.0.0. A test installs the build and compiles every installed header from a separate
  project; on HIP it caught hip's package config overwriting the one variable pulsatrix's config
  needed.
- **KS-2.** Comparing a build with itself flagged sub-millisecond CPU benchmarks 14 to 20%
  slower: separate processes of one binary land at one of two speeds on this machine, even
  pinned to a core. So a time regresses only when its median slows past 10% *and* a one-sided
  Mann-Whitney U test over at least three rounds per side says the rounds separate.
  `scripts/bench_ab.sh` runs the builds in ABBA order. Restoring HIP-4's syncs was flagged on all
  three training benchmarks at p = 0.014. The conservation gate is 10⁻³, the per-layer tolerance
  the Conv2D LRP tests accept, and runs in CI on the CPU.

- **KS-9** builds torchvision's ResNet (basic blocks) and VGG from pulsatrix layers, under
  torchvision's parameter names, and loads the published weights through IO-3's converter
  (`TorchvisionResNet`, `TorchvisionVGG`, `LoadTorchvisionWeights`). It needed four library
  changes:
  - `MaxPool2DModule` takes a stride and padding. Its backward and LRP gather from every window
    holding a position, so overlapping windows need no atomics and stay deterministic.
  - `AdaptiveAvgPool2DModule`, for sizes that divide evenly (7 to 1 and 7 to 7 in torchvision).
  - `ResidualModule` takes a shortcut module, ResNet's downsampling 1x1 convolution.
  - Composites reach convolutions nested in blocks (`LRPRuleConfig::conv_rule`). Zennit maps
    rules by layer type through the whole network; before this, a ResNet block's convolutions
    got the block's epsilon rule.

  Small torchvision models (a downsampling ResNet with BatchNorm statistics, a VGG) are checked
  in every test run against torchvision's logits and Zennit 1.0.0's EpsilonPlus,
  EpsilonAlpha2Beta1 and EpsilonGammaBox heatmaps, on CPU and HIP. The published ResNet18 and
  VGG16 pass the same checks when their weights are present: logits to 1e-4, heatmaps to 2e-3 of
  the largest value. Fixtures stay small; the weights aren't committed ("ship converters, not
  converted weights"). SmolLM2's reference heatmaps are LLM-7's LXT parity.
  `imagenet_lrp_recipe` explains a photo with either model.

- **KS-8** runs the HIP suite on every push to this repository, on a self-hosted runner on the
  gfx1151 machine (`.github/workflows/gpu.yml`, `docs/gpu-ci.md`). The repository is public, so
  the design starts from security: the workflow never runs on `pull_request`, which forks can
  trigger, only on pushes, which only collaborators can make. Workflows from forks need approval
  in the repository settings, and the runner is a dedicated user without sudo. Each push runs the
  full Debug suite, then the GPU tests again with a wait after every op, then the benchmarks with
  the conservation gate on the GPU. `scripts/setup_gpu_runner.sh` sets the machine up with a
  pinned, checksum-verified runner. It also closed the IO follow-up of writing safetensors from
  GPU memory, which had never run on hardware.

- **KS-3** started with what the item took for granted: a way to score a model at all. The
  Performance question needs metrics before uncertainty, and the Control reason's per-slice error
  check, which XAI-2 listed as unavailable, needs a slice test. So the first part
  ([#168](https://github.com/Joshuaweg/pulsatrix/pull/168)) adds `performance.hpp`:
  - `EvaluateClassifier`: accuracy, log loss, Brier, ECE and MCE with the reliability diagram,
    the confusion matrix and per-class precision, recall and F1, each matching scikit-learn 1.9.1;
  - `EvaluateRegressor`: MSE, MAE and R²;
  - `PerSliceError`: each slice against the rest, by Fisher's exact test (matching SciPy) for 0/1
    errors or a permutation test for losses, Bonferroni-corrected.

  The planner gained `ModelTraits::has_labels`, and `BuildExplanation` runs the per-slice check
  from `ExplanationRequest::labels` and `::slices`, so a Control plan can be complete. A
  re-initialized model is no baseline for a metric, so the planner asks for no null model for
  the Performance explainers.

  The second part ([#169](https://github.com/Joshuaweg/pulsatrix/pull/169)) adds
  `uncertainty.hpp`. `McDropoutSamples` turns on only the dropout layers, LoRA adapters with
  dropout included, and restores every module's mode, also when the prediction throws.
  `DecomposeUncertainty` splits the entropy into aleatoric and epistemic parts (BALD), and
  `CombineGaussians` does the same for regressors trained with the new `GaussianNLLLoss`. Deep
  ensembles needed nothing beyond running each member: training them is the caller's loop. There
  is no access level for "a pulsatrix Module", so Monte Carlo dropout declares Gradients, the
  first level that implies one.

  The third part ([#170](https://github.com/Joshuaweg/pulsatrix/pull/170)) adds `conformal.hpp`:
  split conformal sets with the LAC and APS scores (APS optionally randomized), absolute-residual
  and CQR intervals, and coverage reports whose per-input misses go straight into
  `PerSliceError`, so a group that is undercovered is tested like any other slice. Choices the
  item didn't settle:
  - **The quantile** is the ⌈(n + 1)(1 − α)⌉-th smallest score, as Angelopoulos and Bates state
    it. MAPIE takes numpy's "higher" quantile at (n + 1)(1 − α)/n, which can land one rank
    higher; the reference script checks that the two agree at the levels tested.
  - **Sets hold every class scoring at most q̂**, so LAC sets can be empty, as the guarantee
    allows, rather than MAPIE's 10⁻⁸ tolerance.
  - **The reference:** LAC sets and absolute-residual intervals match MAPIE 1.1.0 on all 300 test
    inputs. MAPIE 1.1.0 fails with scikit-learn 1.9.1, so its values come from scikit-learn 1.7.2.
    MAPIE always randomizes APS calibration scores, so APS is checked against Angelopoulos and
    Bates' reference code instead.
  - **`ExplainerCapabilities::needs_labels`:** the metrics and conformal calibration need true
    labels, so the planner now excludes them unless `ModelTraits::has_labels` is set.

- **KS-4** came in two parts.
  - **The attacks** ([#175](https://github.com/Joshuaweg/pulsatrix/pull/175)):
    - `adversarial.hpp` has FGSM, PGD and `RobustAccuracyCurve`, under L∞ or L2, untargeted or
      targeted, on any `DifferentiableClassifier` (a `Module`, an `ExplainerContext`, or a
      forward and backward pair).
    - The updates follow torchattacks', and a numpy reimplementation is the reference: there is no
      torch here.
    - On a linear model PGD finds the closed-form optimum.
  - **"A robustness test for explanations"** ([#176](https://github.com/Joshuaweg/pulsatrix/pull/176)):
    - `ExplanationSensitivity` gives Quantus's max- and average-sensitivity and the local
      Lipschitz estimate over sampled perturbations, and the sensitivity at FGSM's point, which
      is how the attacks test explanations.
    - **Departure:** only perturbations that keep the predicted class count, as Agarwal et al.'s
      relative stability does but Yeh et al.'s sensitivity doesn't. An explanation should change
      when the prediction does.
  - **The planner's `robustness` check:** required under Control for attribution explainers, and
    `BuildExplanation` runs it.
    - **The threshold is my default:** max-sensitivity and the FGSM point at most 0.5, at a radius
      of 5% of the input's spread.
    - **For token, protein and symbolic input** it is recommended and unavailable, so it can't
      block a language model's Control plan.
  - **Parameter gradients:** FGSM's point goes through `Module::backward`, so `BuildExplanation`
    restores the parameters' gradients afterwards. The gradient explainers, run through an
    `ExplainerContext`, accumulate into them anyway.

### Follow-ups the KS work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Install `pulsatrix_viz`, which needs the fetched ImGui, ImPlot and GLFW installed too | KS-1 | NB or KS-11 |
| Run `pulsatrix_bench` and its A/B comparison on the GPU in CI | KS-2 | KS-8: the benchmarks and the conservation gate run on every push; an A/B against master is still to do |
| The CUDA path of `pulsatrix_bench` has never run; there is no NVIDIA GPU here | KS-2 | a CUDA runner, when one exists |
| A benchmark A/B against master on the GPU runner, so a regression fails the push | KS-8 | KS-2 |
| Make the GPU jobs a required check once the runner has been reliable for a while | KS-8 | — |
| Benchmarks on real models (ResNet18, SmolLM2) next to the fixed small ones | KS-2 | KS-9 |
| Bottleneck ResNets (ResNet50 and up) and VGG with BatchNorm, on the same builders | KS-9 | a later model-zoo item |
| `AdaptiveAvgPool2DModule` for sizes that don't divide evenly (PyTorch's overlapping windows) | KS-9 | when a model needs it |
| Python bindings for `TorchvisionResNet` and `TorchvisionVGG` | KS-9 | NB-3 |
| Views for the reliability diagram, per-slice error and conformal coverage | KS-3 | Done, [#172](https://github.com/Joshuaweg/pulsatrix/pull/172): `RenderReliabilityDiagramSvg` and `RenderSliceErrorSvg`, which draws coverage by slice with the target miss rate as its reference; `pulsatrix_svg` reads both reports |
| A recipe on a real model: calibration, uncertainty on familiar and unfamiliar inputs, and conformal coverage by slice | KS-3 | Done, [#173](https://github.com/Joshuaweg/pulsatrix/pull/173): [How sure is the model?](../recipes/interpretability/how_sure_is_the_model.md) |
| A conformal score scaled by an ensemble's spread (normalized residuals), so intervals widen where the members disagree; the recipe's intervals cover 82% at unseen positions | KS-3 recipe | when a user needs it |
| Uncertainty in the Justify report: the planner says the report should carry it, and `Explanation` has no field for it yet | KS-3 | XAI-3 revision |
| RAPS (Angelopoulos et al., ICLR 2021) and conformal risk control | KS-3 | Conformal risk control done in QUAL-17 (`qual/conformal.hpp`); RAPS when a user needs smaller sets |
| Relative input, representation and output stability (Agarwal et al., NeurIPS 2022), Quantus's remaining robustness metrics | KS-4 | when a user needs them |
| Explanation-targeted attacks (Ghorbani et al., AAAI 2019; Dombrowski et al., NeurIPS 2019): perturbations that keep the prediction and change the explanation as much as they can. They need the gradient of the explanation, a second-order pass pulsatrix doesn't have | KS-4 | after second-order autograd |
| A view of the robustness curve, and a recipe that attacks a real model (ResNet18 on ImageNet images) | KS-4 | VIZ, a recipe |
| `ExplainerContext::backward_pass` accumulates into the parameters' gradients, so a gradient explainer changes them; explainers could snapshot and restore them, as `BuildExplanation`'s robustness check does | KS-4 | FND |

## PLM: Protein language models

Protein language models are transformers trained on amino-acid sequences by filling in hidden
residues. Along the way they learn which positions tolerate change, which residues touch in the
fold and which motifs mark functional sites. The epic builds for ESM-2 first: it is MIT-licensed,
the most studied, 8M to 650M parameters (fits in fp32 here), and a BERT-style encoder that
pulsatrix mostly has. Pretraining at ESM-2's scale (about 10²¹ FLOPs) isn't realistic on one
workstation, so the epic loads the published checkpoints, explains and evaluates them, and
fine-tunes small heads; small models are trained from scratch only to check the training code.
Every item is checked against published numbers. The full research, the views and the data
sources are in [Protein language models: research and plan](protein-language-models.md).

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| PLM-1 | Encoder block options: LayerNorm or RMSNorm, a plain or gated MLP, exact (erf) GELU with its LRP rule, and attention and MLP biases | Every BERT-style encoder needs it, not just ESM | — | P0 | M | Done, [#94](https://github.com/Joshuaweg/pulsatrix/pull/94) (see below) |
| PLM-2 | `EncoderLM` and ESM-2 loading: token-dropout scaling, rotate-half RoPE, final LayerNorm, LM head; `EsmForMaskedLM` configs and weights; ESM `vocab.txt` tokenizer and a FASTA reader. Golden parity of logits, hidden states and attentions with `transformers` on a tiny generated ESM and on `esm2_t6_8M` and `esm2_t33_650M` | The foundation; must match the reference before anything else | PLM-1 | P0 | M | Done, [#95](https://github.com/Joshuaweg/pulsatrix/pull/95) (see below) |
| PLM-3 | Variant scoring: masked-marginal, wild-type-marginal and pseudo-log-likelihood scores, and full single-mutant scans. A ProteinGym runner (Spearman, NDCG, top-10% recall) that matches published ESM-2 numbers per assay on a subset | The headline use and the strongest numerical check | PLM-2 | P0 | M | Done, [#96](https://github.com/Joshuaweg/pulsatrix/pull/96) (see below) |
| PLM-4 | Contacts: ESM's contact head (symmetrize, APC, logistic regression) at parity with `transformers`, the top-K head average, a PDB/mmCIF reader, and precision at L, L/2 and L/5 by sequence separation | Shows whether the model learned the fold; feeds the head grid | PLM-2 | P1 | M | Done, [#97](https://github.com/Joshuaweg/pulsatrix/pull/97) (see below) |
| PLM-5 | Protein views: the mutation map (L × 20), sequence logos, contact maps (predicted and true triangles), residue tracks, and a 3D structure page (Mol* or 3Dmol.js, CDN or inline) colored by any per-residue score | The views biologists read; reuses VIZ-1 to VIZ-3 | PLM-3, PLM-4 | P1 | L | Done, [#98](https://github.com/Joshuaweg/pulsatrix/pull/98) (see below) |
| PLM-6 | Explaining encoders: AttnLRP to a masked position, a mutation's log-odds or a fine-tuned head; per-residue relevance; attribution graphs over residues (VIZ-4); a sanity suite (randomized weights, deletion curves, agreement with DMS sensitivity and conservation) | Residue explanations that are checked, not just drawn | PLM-2, PLM-5 | P1 | M | Done, [#99](https://github.com/Joshuaweg/pulsatrix/pull/99) (see below) |
| PLM-7 | Masked-LM training: the 15% (80/10/10) masking collator with token dropout, cropping and cluster-weighted sampling; an ESM-2-8M-shaped model on a UniRef50 sample, checked against BioNeMo's curve; per-residue and per-protein fine-tuning heads | Training and transfer learning; full pretraining waits on HIP-11 | PLM-2 | P1 | M | Done, [#100](https://github.com/Joshuaweg/pulsatrix/pull/100) (see below) |
| PLM-8 | Probes and features: per-layer linear probes (DSSP, accessibility, binding sites) with control tasks; an InterPLM-style SAE on ESM-2-8M with features matched to Swiss-Prot annotations; a feature dashboard with a structure panel | Concept-level interpretability | PLM-5, FEAT-1 | P2 | L | Done, [#103](https://github.com/Joshuaweg/pulsatrix/pull/103) (see below) |
| PLM-9 | A tutorial on one protein (TEM-1 β-lactamase): scan every mutation against its DMS, draw the contact map against its structure, and show relevance on the 3D structure | The whole path, end to end | PLM-3 to PLM-6 | P1 | S | Done, [#101](https://github.com/Joshuaweg/pulsatrix/pull/101) (see below) |

### How the PLM work departed from the plan

- **PLM-1** added `EncoderBlock` as a new class instead of options on `TransformerBlock`.
  `TransformerBlock` keeps the decoder path (KV cache, Gemma's sandwich norms) and its accessors'
  types. `EncoderBlock` covers the encoder layouts: pre- or post-norm, LayerNorm or RMSNorm, and a
  plain or gated MLP. With pre-RMSNorm and a gated MLP it reproduces `TransformerBlock` exactly,
  which a test checks.
  - Also new: `ActivationModule` (any pointwise activation), `FeedForwardModule`, and exact GELU
    as a backend op (`ElementwiseOp::Gelu`, CPU and GPU kernels, plus `GatedActivation::Gelu`).
  - Checked:
    - ESM-2's and BERT's layers match `transformers` (`EsmLayer`, `BertLayer`) to 2e-5 in output and input gradient.
    - Parameter gradients match finite differences in both layouts.
    - LRP is linear in both layouts.
    - The new GPU cases pass on gfx1151, and so does the full HIP suite (2663 tests).
  - Post-norm relevance can get very large with random weights, because a residual split's
    `a + b` can be near zero. That's the epsilon rule's known behavior, not a defect; trained
    weights keep the sums well away from zero.

- **PLM-2** matches transformers on ESM-2 8M and 650M to float32 precision: logits, every hidden
  state and every attention map, with worst differences of 3.7e-6 relative and 1.3e-5 absolute.
  Getting there took three findings:
  - **Stored RoPE frequencies.** The checkpoints store `inv_freq` rounded to fp16, and
    transformers uses the stored values. With exactly computed frequencies, attention differed
    by 2e-4: 100 times float noise, found by rebuilding layer 0 in float64. `LoadEncoderLM`
    now reads the stored frequencies.
  - **New names in transformers 5.** It saves `LayerNorm` parameters as `gamma`/`beta`, and the
    layers' shared `inv_freq` once under a wildcard name
    (`esm.encoder.layer.*.attention...`). The loader accepts both.
  - **Tokenizer splitting.** `EsmTokenizer` matches every vocabulary token anywhere, then
    makes each leftover run one `<unk>`. The tokenizer reproduces this with added tokens, a
    whitespace split and a word-level lookup, and matches on 12 edge cases.
  - Also: `EncoderLM` on GPU matches the CPU, with padding and masks. Hidden states and
    attention maps are exposed for probes, SAEs and contacts. A FASTA reader was added.

- **PLM-3** matches ProteinGym's published ESM-2 650M results on 14 assays: Spearman to the
  three decimals published, and on 13 of them every variant's score within 9e-5. The metrics
  match scipy, scikit-learn and ProteinGym's own NDCG and top-recall code.
  - **Memory.** The first full run was killed by the out-of-memory killer at 26 GB on the host.
    Every module keeps its forward activations for `backward()` and LRP, and attention keeps
    two `(N, H, L, L)` tensors per layer: over 10 GB per 1024-token sequence for 650M.
    `Module::release_activations()` (all modules on the encoder path) and
    `EncoderLM::set_keep_activations(false)` now let a forward hold one layer's activations at a
    time, with identical outputs. `VariantScorer` uses them, and sizes each batch by a memory
    budget (`max_pass_bytes`), refusing a pass that can't fit. BRCA1 (1863 residues) at batch 8
    then peaks at the model's own 10.2 GB on CPU and 16 GB on GPU.
  - Not done here, now backlog items: the 10 GB it takes to load 650M (FND-9), and the speed of
    1024-token passes on gfx1151, about 3.7 s each (HIP-13).

- **PLM-4** matches transformers' `predict_contacts` within 3.1e-5 on ESM-2 8M and 650M, on CPU
  and GPU, for ten proteins with experimental structures. The structure reader matches biotite
  on 17 chains in both formats. The precision equals ESM's `compute_precisions` on every case.
  - **Streamed attention.** `EncoderLM::set_attention_observer()` hands each layer's attention
    to a callback during `forward()`. `ContactPredictor` folds it into the result there, so a
    pass holds one layer's maps instead of all 660 of 650M's heads.
  - **The top-K average needs no regression.** On five proteins, the ten heads ranked best on
    five others score a mean long-range P@L of 0.642, against 0.637 for ESM's trained head.
    All ten are in layers 22 to 32.
  - **Our own reader, not a dependency.** PDB and mmCIF readers came out small enough to own
    (first model, `ATOM` plus selenomethionine, residues with a Cα, the first alternate
    location). Author chain ids and numbering in both formats make the two agree.
  - **Two choices in precision.** Pairs with an unknown distance are dropped before ranking;
    ESM's code ranks them with a score of minus infinity. Ties keep row order. On real
    structures the two agree exactly.
  - Not done: the full SEQRES sequence. The model sees the observed residues, so a chain with
    unresolved loops is scored on a shortened sequence. AlphaFold DB models have no gaps.

- **PLM-5** adds four viz documents (`mutation_map`, `sequence_logo`, `contact_map`,
  `residue_tracks`), with builders from the model's outputs, SVG figures, HTML pages and a 3D
  structure page. `tools/plm/pulsatrix_protein_views` makes all of them for one protein.
  - **Pages hold the SVG, not Vega-Lite.** A contact map has L² cells (69,000 for TEM-1) and a
    logo needs stretched letters, neither of which Vega-Lite handles well. So each page embeds
    the figure, with a tooltip on every cell, and needs no scripts. Only the structure page loads
    a library.
  - **3Dmol.js, not Mol\*.** 3Dmol.js is one 540 KB file (BSD-3-Clause), easy to pin, hash and
    inline. Mol\* is several megabytes. 3Dmol.js reads author chain ids and numbering from mmCIF,
    as the PLM-4 reader does, so residue ids line up. It doesn't read insertion codes from mmCIF;
    PDB files carry them.
  - **Logo letters are stretched text.** Each letter is bold sans-serif text scaled to its box, so
    a figure needs no glyph outlines. A letter's ink fills its box to within a few percent,
    depending on the installed font (Helvetica, Arial or Liberation Sans).
  - Checked: every figure, by eye, in Chromium and cairosvg, on fixtures (now golden files) and on
    ESM-2 650M's output for TEM-1 (1BTL). The contact map's long-range precision there is 0.665,
    the same value PLM-4 measured. The structure page was driven in headless Chromium: the menu
    switches tracks, and hovering labels a residue with its value.
  - Figures number residues consecutively from `first_position`. A structure whose author
    numbering skips numbers (TEM-1's Ambler numbering skips 239 and 253) is numbered by position
    in the figures, by author id on the structure page.

- **PLM-6** explains ESM-2 with AttnLRP from four targets: a masked residue's logit, a mutation's
  log-odds, and linear heads per protein and per residue. It matches LXT's rules on transformers'
  ESM-2 to 4.8e-5 on 650M, for every token and layer. Residue relevance graphs export to
  Neuronpedia's viewer.
  - **LayerNorm's rule was wrong for AttnLRP.** `LayerNormModule` passed relevance straight
    through, which equals LXT's rule for RMSNorm but not for LayerNorm: LXT holds only the
    standard deviation constant, so the mean subtraction and the bias stay in the explanation.
    The first comparison missed by a factor of 4,000. `LRPRuleConfig::layer_norm_detach_std` adds
    LXT's rule, and `LxtAttnLrpConfig()` turns it on. The default is unchanged, so earlier
    results stand. LLM-7's models use RMSNorm, so their parity was never affected.
  - **No LXT patch for ESM.** LXT 2.1 patches BERT but not ESM, so the reference applies its
    rules to ESM the way the BERT patch does: `make_esm_attnlrp_reference.py`, with a
    plain-gradient negative control.
  - **The checks found what they're for.**
    - Deletion confirms faithfulness on ubiquitin and TEM-1.
    - TEM-1's explanation keeps most of its ranking (0.83) while the top 14 layers are
      randomized: it mostly reflects the lower layers.
    - The relevance profile barely agrees with DMS sensitivity or conservation (Spearman
      0.03-0.10), where those two agree with each other (0.29-0.50).
  - **Two fixes along the way.**
    - Deletion orders residues by support for the value's sign. Otherwise a negative log-odds
      is "deleted" in the wrong direction.
    - Randomization redraws weight matrices only. The shared routine redrew LayerNorm gains from
      their own small spread, which made a pre-LN block nearly a residual connection and hid the
      randomization (similarity stayed at 0.7-0.8).

- **PLM-7** trains ESM-2-shaped models. It has the masking collator, cluster sampling, ESM's
  initialization, a training step, evaluation, and heads per protein and per residue. One step's
  loss and every gradient match transformers, and three AdamW steps match `torch.optim.AdamW`.
  GPU matches CPU.
  - **BioNeMo has no 8M curve.** Its recipe page gives only validation perplexities for 650M and
    3B (7.00, 6.00). The check became the published checkpoints' perplexity on our own UniRef50
    sample: 8M 10.89 (paper 10.33), 650M 5.96 (paper 6.95). The sample isn't held out from
    ESM-2's training data, which likely explains the low 650M figure.
  - **From scratch,** an 8M-shaped model reached perplexity 14.1 in 4,000 steps, against 18.2
    for amino-acid frequencies. It took 3.7 hours, which is HIP-13's speed problem again.
  - **UniRef50 sampling.** UniProt's FASTA is sorted longest first, and the REST stream by
    accession, which clumps organisms. `fetch_uniref50_sample.py` takes up to 150
    representatives from each of about 960 accession prefixes instead.
  - **Heads:**
    - A per-residue burial probe reaches Spearman 0.68 (8M) and 0.82 (650M) on held-out proteins.
    - On ubiquitin's DMS, fine-tuning beats the probe and the zero-shot score (0.56, 0.36, 0.16).
    - On TEM-1's, neither mean-pooled head beats zero-shot (0.27-0.28 against 0.43): one
      substitution barely moves the mean of 286 residues' representations.
  - Not done: training in bf16 (HIP-11) and token-budget batches. Batches here are fixed
    counts of cropped sequences.

- **PLM-9** is a recipe, `protein_tem1_recipe`, with a walkthrough page.
  - **Results with 650M** (82 s on gfx1151):
    - the scan's Spearman is 0.7315 (ProteinGym's 0.731);
    - contacts against 1BTL reach P@L 0.665;
    - the most damaging mutation, K73S on the catalytic lysine, is explained first by S70, the
      catalytic serine, and the deletion check calls it faithful.
  - **The crystal isn't the assay's protein.** 1BTL differs from the scanned TEM-1 at V84I and
    A184V, so the recipe places the structure by the ungapped alignment with the most identical
    residues and reports the differences.
  - **Two numberings.** The scan numbers the precursor from 1 and the structure uses Ambler's
    numbering; residue ids keep them apart.

- **PLM-8** (after FEAT-1, #102) adds the probes, SAE features and dashboards, in
  `protein_concepts.hpp` and `pulsatrix_probe_esm`.
  - **Labels.** Swiss-Prot annotations stand in for DSSP and accessibility: 3,000 random
    reviewed proteins that have 3D structures, so helices and strands come from structures,
    plus binding and active sites, disulfides, signal peptides, transmembrane spans, zinc
    fingers, coiled coils and motifs. Accessibility isn't among UniProt's features and wasn't
    computed.
  - **The control task became a sequence control.** Hewitt and Liang's control task (labels
    fixed per token type) gave balanced accuracy 1.0 at every layer. Twenty amino acids are
    trivially separable, so a linear probe learns it from any representation. The control is
    a linear probe on one-hot local sequence (±3) instead, beside a randomly initialized model.
    - With it, disulfide probes show no gain at all: they find cysteines.
    - Secondary structure gains +0.20 (8M) and +0.25 (650M) balanced accuracy.
  - **The SAE.** 2,560 latents on ESM-2 8M layer 4: held-out L0 17, 66% of the variance
    explained, no dead latents. Inputs are standardized per dimension; unstandardized, a few
    huge dimensions dominated and it explained 33%.
    - Single features beat single neurons on sparse concepts: disulfides 0.69 against 0.18,
      zinc fingers 0.29 against 0.05, signal peptides 0.44 against 0.34.
    - Neurons win on helices and strands.
    - A random model's SAE matches disulfides (0.39) and coiled coils (0.26) too, so matches
      are leads, not proof.
  - **Dashboards** carry a structure panel (`StructurePanelHtml`, factored out of the structure
    page). Protein examples wrap residue by residue.

### Follow-ups the PLM work surfaced

| Follow-up | Found in | Belongs with |
|---|---|---|
| Loading ESM-2 650M takes about 10 GB on the host | PLM-3 | FND-9 |
| 1024-token passes take about 3.7 s on gfx1151, and an 8M training step 3.3 s | PLM-3, PLM-7 | HIP-13 |
| Structures are read as their observed residues: a chain with unresolved loops is scored on a shortened sequence. Reading SEQRES and `_pdbx_poly_seq_scheme` would keep the gaps | PLM-4 | A follow-up to PLM-4 |
| 3Dmol.js doesn't read insertion codes from mmCIF, so the structure page matches them in PDB files only | PLM-5 | PLM-5 follow-up, or a 3Dmol.js release that reads them |
| TEM-1's K73S explanation keeps most of its residue ranking while the top 14 of 33 layers are randomized | PLM-6 | Research: which residue explanations depend on the whole model |
| Training needs bf16 and token-budget batches to scale past toy runs | PLM-7 | HIP-11 |
| Mean-pooled heads don't beat zero-shot on single mutants of long proteins | PLM-7 | A per-residue or difference head, if wanted |
| Solvent-accessibility labels (computed from structures), and probe splits that keep homologs apart. Also, Hewitt and Liang's control task is trivial with few token types: on 20 amino acids a linear probe learns it perfectly, so INT-3 should offer a sequence-window control | PLM-8 | Control: done in INT-3 (`CompareToBaseline`). Accessibility labels and homolog-aware splits: open |

Later, if wanted: ESM C and AMPLIFY weight mappings, SaProt's structure tokens, autoregressive
pLMs (ProGen2, through CausalLM), MSA-conditioned models and ESMFold.

## DIFF: Diffusion models and their explanations

A diffusion model builds its output over many steps, running the same network each time. Image
models refine noise; diffusion language models (MDLM, LLaDA, Dream, DPLM) start from a fully
masked sequence and commit tokens a few at a time, in any order. pulsatrix has had DDPM building
blocks since Phase 6 but couldn't explain them: LRP was deferred because one step on its own
has no conserved seed.

The research for DIFF-1 (2026-10-20) found that no LRP for diffusion has been published. Every
published explainer works inside one step. The epic therefore engineers its own: seed once on
the final output and unroll the sampler, so that each step is a residual block and whatever the
rules can't trace lands in named sinks (noise, timestep, mask, bias, epsilon). With no reference
numbers to match, every rule ships with checks that don't need one: exactness limits, budgets,
planted tasks, causal patching and faithfulness. The rules are on the
[design page](../interpretability/diffusion-lrp.md); the evidence is in the
[research notes](research-notes.md#diff-diffusion-models).

| ID | Item | Why | Depends on | P | Effort | Status |
|---|---|---|---|---|---|---|
| DIFF-1 | Research on diffusion interpretability and diffusion LMs; the three rule designs (D1 trajectory, D2 commitment graph, D3 adaLN) with their budgets, falsifiers and checks | No published LRP for diffusion exists to adopt | — | P1 | S | Done, [#193](https://github.com/Joshuaweg/pulsatrix/pull/193) |
| DIFF-2 | `MaskedDiffusionSampler`: carry-over and remasking samplers that record the whole trajectory (sequence and writes at each step), greedy for explanation. MDLM-owt loading, with its constant adaLN folded into the weights at load time, and golden parity with its remote code | The first real diffusion LM, and the trajectory D2 explains | — | P1 | M |Done, [#194](https://github.com/Joshuaweg/pulsatrix/pull/194) (see below) |
| DIFF-3 | Commitment-graph LRP (D2): AttnLRP inside each step, re-seeding at the last step that wrote each token, one relevance pass per step, the sink ledger. Checked against IG under a frozen commit order, prompt deletion, step-resolved patching and a planted copy task | The design the evidence supports best, and the ledger D1 reuses | DIFF-2 | P1 | M | Done, [#195](https://github.com/Joshuaweg/pulsatrix/pull/195) (see below) |
| DIFF-4 | More diffusion LMs: Qwen3-0.6B diffusion (the Qwen loader with a bidirectional mask), DPLM-150M/650M (the ESM-2 loader after `pickle_to_safetensors.py`, under DPLM's remasking sampler), DiffuGPT-M | D2 under remasking, at a larger scale, and against DLIG's published numbers | DIFF-3 | P2 | M | Done, [#196](https://github.com/Joshuaweg/pulsatrix/pull/196) (see below) |
| DIFF-5 | Trajectory LRP (D1): DDIM steps and a cosine schedule on `NoiseSchedule`, the absolute-ratio split with signed fractions logged, scalar seeds on x_0, the budget, recomputing each step from the stored trajectory. A planted class-conditional DDPM | Explains a continuous sampler end to end | DIFF-3 | P1 | M | Done, [#197](https://github.com/Joshuaweg/pulsatrix/pull/197) (see below) |
| DIFF-6 | `AdaLayerNormModule` with adaLN-Zero and a DiT block, with D3's split and detach modes, conservation tests and a hand-applied reference. A planted class-conditional DiT settles the default; SEDD-small runs on it | Conditioning enters a DiT only through adaLN. Replaces ARCH-9 | DIFF-5 | P2 | M | |
| DIFF-7 | Lenses across steps: x̂_0 and logit lens at every step, and the commit-order trajectory, exported as versioned JSON for the VIZ pack | Shows when a decision is made, not just when it's committed | DIFF-2 | P1 | S | |
| DIFF-8 | DLIG (Diffusion Layer Integrated Gradients) on top of `IntegratedGradients`, with its layer × step grid; replicated on DiffuGPT-M | The published dLLM attribution baseline | DIFF-2 | P1 | S | |
| DIFF-9 | Step-resolved causal tracing (TimeROME-style temporal indirect effect) | The interventional ground truth D2 and D1 must predict | DIFF-2 | P2 | M | |
| DIFF-10 | Critical-window analysis: renoise from step t and resample, and measure when class and layout become fixed | Predicts where D1's conditioning relevance must peak | DIFF-5 | P2 | S | |
| DIFF-11 | Attention maps per step: DAAM-style sums for image models, attention to unmasked context for diffusion LMs | The cheapest baseline | DIFF-2 | P2 | S | |
| DIFF-12 | SAEs on diffusion-LM residual streams, separate for masked and unmasked positions (DLM-Scope), with concept-level aggregation of D2 relevance | Concept-level explanations; costly, and DLM-Scope's own models are out of reach here | DIFF-3, FEAT-1 | P3 | M | |

### How the DIFF work departed from the plan

- **DIFF-2** loads MDLM as an `EncoderLM` rather than a new model class. MDLM is a bidirectional
  encoder with a different head. Once its constant adaLN modulation is folded into the weights at
  load time, it is an ordinary encoder: one linear output layer, bias-free attention and a
  tanh-GELU MLP. `LoadEncoderLM` picks ESM-2 or MDLM from the config's `model_type`. The folding
  is exact. Against the authors' modeling code on the CPU, mdlm-owt matches within 3.8e-6
  (logits) and 7.1e-6 (hidden states). A tiny model with random modulation weights matches
  within 1e-5. The authors' code imports `flash_attn`, which needs CUDA, so the reference script
  registers CPU stand-ins for the two functions it uses.
- **DIFF-2's sampler doesn't re-mask.** The remasking sampler moves to DIFF-4, with DPLM, the only
  target that needs it. DIFF-2 has LLaDA's confidence schedule and MDLM's ancestral one, and
  neither revises a filled position.
- **DIFF-3's IG comparison moves to DIFF-8.** Integrated Gradients across a whole trajectory needs
  gradients at each step's input embeddings, chained through a soft relaxation of the committed
  tokens. EncoderLM takes token ids and has no such path yet, and DLIG (DIFF-8) builds it.
  DIFF-3 is checked instead by exact hand computation on a linear model, a planted copy task,
  prompt deletion with the trajectory replayed, and step-resolved patching.
- **DIFF-3 seeds logits, not log-probabilities.** DLIG explains the summed log-probability, but
  log-softmax isn't linear in the logits, so it can't be seeded on them the way LRP seeds a
  logit. The explained value is the written tokens' logits, as in the rest of pulsatrix's AttnLRP.
- **DIFF-4 leaves DiffuGPT-M to DIFF-8.** It is GPT-2 (learned positions, GELU-tanh, fused
  `c_attn`), an architecture pulsatrix has no loader for, and its only use here is replicating
  DLIG's published numbers, which is DIFF-8's job.
- **DPLM's sampler was misread at first.** The research notes said every unmasked position takes
  the new prediction at each step. DPLM's `_reparam_decoding` starts from the previous step's
  tokens, so a decoded position that isn't re-masked keeps its token. The golden test, which runs
  DPLM's own `generate` and compares every step's input, caught it before any result depended
  on it.
- **DIFF-4's remasking evidence is thin.** Greedy DPLM seldom re-masks: on ubiquitin and TEM-1
  it made none, even with three positions filled per step. Only the golden GFP case re-masks
  (3 times), and the explainer handles it, but D2 under remasking at scale rests on that case
  and the hand-built test. Sampling at temperature, or ReMDM, would exercise it properly.
- **A2D-Qwen3's greedy infill degenerates into repetition.** The authors' code writes the same
  tokens, so this is the model under one-position-per-step confidence decoding; its card uses
  blocks of 64. Block decoding isn't in pulsatrix yet. The explanation still runs, and it gives
  the best patch result so far (Spearman 0.38).
- **DIFF-5's split is the signed ratio, not the absolute-value ratio.** The planted
  class-conditional DDPM refuted the design's split: it gave the class the wrong sign in 9 of 12
  samples, because the network term opposes the skip term whenever `ε_θ` removes noise and the
  split ignores sign. `TrajectorySplit::SignedRatio` keeps each term's sign, stays bounded, and
  reports what the terms cancel as a sink. Its per-step class relevance tracks the effect of
  removing the class at that step (median Spearman 0.98). The absolute split and the signed
  epsilon rule remain options.
- **DIFF-5's network rule puts the bias in the denominator.** The codebase's default pre-bias
  epsilon rule blew up when chained over 20 steps (shares up to 570 times the value).
  `ConcatDenoiser` defaults to `TrajectoryNetworkRules()`; the biases' share is reported as leak.
- **DIFF-5's planted task couldn't test the early-concentration falsifier.** In the planted model
  the class acts late (the per-step intervention effect rises from 0.3% to 28% of the region), and
  the explanation agrees. A model that decides early, with DIFF-10's critical windows, is needed.
  The planted model uses a linear schedule to β = 0.05, not the cosine one, because the cosine
  schedule's tiny ᾱ_T needs x̂_0 clipping, which isn't part of the linear step D1 splits.
- **DIFF-5 leaves the randomization check out.** Randomizing the denoiser changes the trajectory
  too, so the comparison needs a design; the interventional check above replaced it.

## Open questions

These came up in the research and aren't settled yet.

- **BSF details.** The exact MDL formula and the block-size defaults beyond the published example
  need a full read of the papers.
- **Missing LRP rules.** No published rule exists for relevance through a block top-k (BSF),
  through a LoReFT intervention, or through LoRA under the gamma rule. The epsilon-rule split for
  LoRA is our own derivation and needs a numerical check.
- **Qwen3 in LXT.** LXT marks Qwen3 as experimental, with relevance skewed toward the first
  token. The cause isn't documented. pulsatrix matches LXT on Qwen3-0.6B to 1.2e-5 (LLM-7), so any
  skew comes from the rules themselves, not from either implementation.
- **hipBLASLt on gfx1151.** Sources disagree on whether it works on ROCm 7.2.4. HIP-8 settles it.
- **rsLoRA scaling.** It conflicts with the claim that 1/r scaling makes the learning rate
  independent of rank. Only an experiment settles it.
- **Licenses.** Llama 3.2's license terms for redistributing converted weights: ship converters,
  not weights. The licenses of PHAT, Dionysus, Hera and Eirene weren't checked; none are needed
  for the plan.
- **Mamba-2 and xLSTM.** No published LRP rules found.
- **Diffusion LRP.** None is published, so DIFF's rules have no reference to match. Two
  questions only experiments settle: whether an absolute-ratio split says anything useful about
  early, cancelling sampler steps (D1), and whether splitting or detaching side-information
  gates such as adaLN is more faithful, where MambaLRP and Arras et al. disagree (D3).
- **QUAL standards.** The risk-tier sigma targets (proposed 3σ, 4σ, 5σ), the bias thresholds
  (proposed: monitor above 5 points of excess flip rate, flag above 20), and whether exact match
  on schema fields is enough for free-text answers in the first release. The EU Digital Omnibus
  dates are known from law-firm summaries only and need checking in the Official Journal.
- **MCP security statistics.** The figures cited come from secondary reports, not primary scans.
- **xeus-cpp.** How version 0.10 loads prebuilt libraries, and whether prebuilt HIP kernels can
  be called from notebook cells, needs a hands-on test.
- **Windows TLS.** Whether the open cpp-httplib Windows certificate issue affects
  `api.anthropic.com` needs a CI probe.
- **TDA numerics.** The fp32 distance error between near-duplicate activations hasn't been
  measured. Don't trust loops smaller than that error.
