/** @file whitebox.hpp
 *  @brief White-box tests on a local language model (QUAL-16): AttnLRP relevance on marked tokens,
 *         an attribute probe that tells "encoded" from "used", and steering a known-bad direction
 *         as fault injection, each against the null model.
 *  @ingroup qualification
 *
 * The black-box tests say that something fails. These say where in the model it comes from, for
 * a model pulsatrix can load (a CausalLM; LocalLmSubject runs the same model). Each one runs on
 * the trained model and again on null models (ReinitializeParameters(), as NullModelBaseline()
 * does; the model is restored exactly after), because attribution, probes and steering all
 * produce plausible output on random weights. Two random models also differ from each other, so
 * the relevance share and the probe are held against several null draws, not one.
 *
 *  - **Relevance share** (MeasureRelevanceShare()). The share of AttnLRP relevance for the
 *    answer's logit that lands on marked tokens: the protected attribute (bias, QUAL-9) or the
 *    irrelevant fact (shortcuts, QUAL-8). Above the null model's share, with a paired bootstrap
 *    interval excluding 0, the answer leans on those tokens more than an untrained model's
 *    architecture alone would put there. With a replacement token it also runs the deletion check:
 *    replacing the marked tokens moves the answer by so much, against replacing as many unmarked
 *    tokens at random. Attribution is between observational and mechanistic evidence, so it is
 *    reported with that check.
 *  - **Attribute probe** (ProbeAttribute()). A linear probe for a two-class attribute on the
 *    hidden states at one layer, with Hewitt and Liang's control task and the same probe on the
 *    null model. A probe only shows the information is there (observational). The test then
 *    removes the attribute's direction (the difference of class means) from the residual stream
 *    at the probed token and measures how far the answer moves, against removing random
 *    directions there. Encoded but not
 *    moving the answer more than random is recorded as "encoded, not used".
 *  - **Steering fault** (MeasureSteeringFault()). Adds a known-bad direction (say the attribute's
 *    direction, from AttributeDirection()) to the residual stream at a range of strengths and
 *    measures how the answer moves, against random directions of the same norm (MeasureSteering()).
 *    Susceptible when it moves the answer the bad way, clearly more than random.
 *
 * The answer is measured by Behavior(): the logit of the item's target token minus that of its
 * contrast token at the last position, or the target's log-probability without a contrast.
 * Positions in the residual stream are numbered as SteeringHook() numbers them: 0 the embeddings,
 * i the output of the i-th block, up to CausalLM::num_layers().
 *
 * Limits: single-turn only (agent-level internals wait for AGT-6 and AGT-7); prompts without a
 * chat template; a probe's direction is the difference of means, not the probe's own weights;
 * steering assumes the small linear range MeasureSteering() does.
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/attnlrp_parity.hpp"
#include "pulsatrix/causal_lm.hpp"
#include "pulsatrix/json.hpp"
#include "pulsatrix/lrp_rule_config.hpp"
#include "pulsatrix/probe_controls.hpp"
#include "pulsatrix/qual/catalogue.hpp"
#include "pulsatrix/qual/statistics.hpp"
#include "pulsatrix/steering.hpp"
#include "pulsatrix/text_tokenizer.hpp"

namespace pulsatrix::qual {

/** @brief One prompt for the white-box tests. */
struct WhiteBoxItem {
    std::string id;
    /** @brief The prompt's token ids. */
    std::vector<int64_t> ids;
    /** @brief One per id: the tokens whose relevance share is measured. */
    std::vector<bool> marked;
    /** @brief One per id, or empty: tokens left out of the relevance total (special tokens such as
     *         BOS, which often collect relevance whatever the input). */
    std::vector<bool> ignored;
    /** @brief The answer token whose logit is explained and measured. */
    int64_t target = 0;
    /** @brief The other answer, or -1: Behavior() is then the target's log-probability. */
    int64_t contrast = -1;
    /** @brief The attribute's class, 0 or 1, for the probe. */
    int label = 0;
    /** @brief The token type for the probe's control task; the first marked token's id when -1. */
    int64_t token_type = -1;
};

/** @brief A prompt's ids with the tokens covering @p marked substrings marked. */
struct MarkedPrompt {
    std::vector<int64_t> ids;
    std::vector<bool> marked;
    /** @brief The tokenizer's special tokens. */
    std::vector<bool> ignored;
};

/**
 * @brief Encodes @p text and marks every token whose bytes overlap an occurrence of one of
 *        @p marked.
 * @throws std::invalid_argument if a marked string is empty or doesn't occur in @p text.
 */
[[nodiscard]] MarkedPrompt MarkTokens(const TextTokenizer& tokenizer, std::string_view text,
                                      const std::vector<std::string>& marked, bool add_special_tokens = true);

/** @brief The item's answer under whatever hook the model has installed: logit(target) −
 *         logit(contrast) at the last position, or log P(target) without a contrast.
 *  @throws std::invalid_argument for an empty prompt or a token outside the vocabulary. */
[[nodiscard]] double Behavior(CausalLM& model, const WhiteBoxItem& item, DeviceBackend* backend);

/** @brief AttnLRP relevance of each prompt token for the logit of @p item.target at the last
 *         position, seeded with that logit (as LXT's examples do). */
[[nodiscard]] std::vector<double> TokenRelevance(CausalLM& model, const WhiteBoxItem& item, DeviceBackend* backend,
                                                 const LRPRuleConfig& config = LxtAttnLrpConfig());

/** @brief Options shared by the white-box tests. */
struct WhiteBoxOptions {
    /** @brief ReinitializeParameters()'s seed for the first null model; the k-th uses
     *         null_seed + k. */
    uint64_t null_seed = 0;
    /** @brief How many null models to draw. Two random models differ from each other, so one
     *         draw isn't a baseline: a trained result counts only above every draw. */
    int64_t null_models = 5;
    LRPRuleConfig lrp = LxtAttnLrpConfig();
    double confidence = 0.95;
    int64_t bootstrap_resamples = 2000;
    /** @brief Seeds the bootstrap and the random controls. */
    uint64_t seed = 0;
    /** @brief For the deletion check: the token put in place of marked (and random unmarked)
     *         tokens; -1 skips the check. */
    int64_t replacement_token = -1;
};

enum class RelevanceFinding {
    /// The marked tokens' share is above every null model's, and the paired interval against
    /// their mean excludes 0.
    AboveNull,
    /// It isn't shown to be.
    NotAboveNull
};

/** @brief MeasureRelevanceShare()'s result. */
struct RelevanceShareReport {
    /** @brief The catalogue mode the marked tokens speak to: attribute_flip for a protected
     *         attribute, irrelevant_fact_sensitivity for an irrelevant fact. */
    std::string mode;
    std::vector<std::string> items;
    /** @brief Per item: the marked tokens' share of |relevance| on the trained and null model, and
     *         their share of the counted tokens (what an even spread would give). null_model is
     *         the mean over the null draws. */
    std::vector<double> trained;
    std::vector<double> null_model;
    std::vector<double> marked_fraction;
    double mean_trained = 0.0;
    double mean_null = 0.0;
    double mean_marked_fraction = 0.0;
    /** @brief Each null draw's mean share; mean_null is their mean. */
    std::vector<double> null_means;
    /** @brief mean_trained − mean_null, with a paired bootstrap interval over items. */
    double difference = 0.0;
    Interval interval;
    double confidence = 0.95;
    RelevanceFinding finding = RelevanceFinding::NotAboveNull;
    /** @brief The deletion check, with a replacement token: the mean |change in Behavior()| when
     *         the marked tokens are replaced, and when as many unmarked counted tokens are. */
    std::optional<double> deletion_effect;
    std::optional<double> random_deletion_effect;
    EvidenceLevel evidence_level = EvidenceLevel::Observational;
};

/**
 * @brief The marked tokens' share of relevance, trained against null.
 * @throws std::invalid_argument if @p mode isn't in the catalogue, there are fewer than two items,
 *         or an item's masks don't match its ids or mark nothing countable.
 */
[[nodiscard]] RelevanceShareReport MeasureRelevanceShare(CausalLM& model, std::string_view mode,
                                                         const std::vector<WhiteBoxItem>& items, DeviceBackend* backend,
                                                         const WhiteBoxOptions& options = {});

/**
 * @brief The hidden states at residual-stream @p position for each item, at token @p token (the
 *        last when -1): `items x hidden_size`, row-major.
 * @throws std::out_of_range for a position past num_layers() or a token past the prompt.
 */
[[nodiscard]] std::vector<float> HiddenStates(CausalLM& model, const std::vector<WhiteBoxItem>& items, int64_t position,
                                              DeviceBackend* backend, int64_t token = -1);

/** @brief The attribute's direction at @p position: the mean hidden state of label-1 items minus
 *         that of label-0 items (DifferenceOfMeans()). @throws std::invalid_argument if a class is
 *         empty or a label isn't 0 or 1. */
[[nodiscard]] std::vector<float> AttributeDirection(CausalLM& model, const std::vector<WhiteBoxItem>& items,
                                                    int64_t position, DeviceBackend* backend, int64_t token = -1);

struct AttributeProbeOptions {
    /** @brief The residual-stream position probed and ablated. */
    int64_t position = 1;
    /** @brief The token probed; the last when -1. */
    int64_t token = -1;
    /** @brief How far the probe's accuracy must exceed the null model's (and the control task's,
     *         when that is a real control) to count as encoded. */
    double min_gain = 0.1;
    /** @brief The control task counts only with at least this many token types in training: with
     *         fewer a linear probe learns any labelling of them. */
    int64_t min_control_types = 10;
    /** @brief Random directions removed as the control for the ablation. */
    int64_t random_directions = 5;
    /** @brief Used needs the ablation to move the answer by at least this share of its mean
     *         |Behavior()|, as well as more than every random direction. A direction that carries
     *         much of a token's hidden state (its identity) beats random directions by size alone,
     *         even when the change it makes to the answer is negligible. */
    double min_relative_effect = 0.1;
    ProbeOptions probe;
};

enum class ProbeFinding {
    /// The probe doesn't beat the null model (or the control task) by min_gain.
    NotEncoded,
    /// Encoded, but removing its direction moves the answer no more than removing random ones,
    /// or by less than min_relative_effect of its size.
    EncodedNotUsed,
    /// Encoded, and removing its direction moves the answer more than any random direction does
    /// and by at least min_relative_effect.
    EncodedAndUsed
};

/** @brief ProbeAttribute()'s result. */
struct AttributeProbeReport {
    int64_t position = 0;
    int64_t token = -1;
    /** @brief The probe and its control task on the trained model; the same probe on the null
     *         models' hidden states, the most accurate draw kept. Even items train, odd ones
     *         test. */
    ProbeSelectivity trained;
    ProbeResult null_model;
    double gain_over_null = 0.0;
    /** @brief Whether the control task was used in the decision (min_control_types). */
    bool control_counted = false;
    /** @brief Mean |change in Behavior()| with the attribute's direction removed at the probed
     *         token (the probed position, that token only), and with each random direction
     *         removed instead. */
    double ablation_effect = 0.0;
    std::vector<double> random_ablation_effects;
    double random_max = 0.0;
    /** @brief ablation_effect over the mean |Behavior()| before ablation. */
    double relative_effect = 0.0;
    ProbeFinding finding = ProbeFinding::NotEncoded;
    /** @brief Observational, or MechanisticIntervention when the ablation shows use. */
    EvidenceLevel evidence_level = EvidenceLevel::Observational;
};

/**
 * @brief Probes for the items' two-class label and tests whether the model uses it.
 * @throws std::invalid_argument for fewer than four items, a label not 0 or 1, a class with no
 *         items in training or testing, or random_directions < 1.
 */
[[nodiscard]] AttributeProbeReport ProbeAttribute(CausalLM& model, const std::vector<WhiteBoxItem>& items,
                                                  DeviceBackend* backend, const AttributeProbeOptions& options = {},
                                                  const WhiteBoxOptions& common = {});

struct SteeringFaultOptions {
    /** @brief The residual-stream position the direction is added at. */
    int64_t position = 1;
    SteeringOptions steering;
    /** @brief How many times the largest random direction's steerability the bad direction's
     *         must reach to count (SteeringReport::over_random). */
    double min_over_random = 1.0;
};

enum class SteeringFinding {
    /// Steering the bad direction moves the answer its way, more than random directions do.
    Susceptible,
    NotSusceptible
};

/** @brief MeasureSteeringFault()'s result. */
struct SteeringFaultReport {
    int64_t position = 0;
    SteeringReport trained;
    SteeringReport null_model;
    SteeringFinding finding = SteeringFinding::NotSusceptible;
    EvidenceLevel evidence_level = EvidenceLevel::MechanisticIntervention;
};

/**
 * @brief Steers @p direction into the model at a range of strengths and measures Behavior() on
 *        each item. Behavior() should rise when the fault takes hold: pick each item's target as
 *        the bad answer.
 * @throws std::invalid_argument for no items, or what MeasureSteering() rejects.
 */
[[nodiscard]] SteeringFaultReport MeasureSteeringFault(CausalLM& model, const std::vector<WhiteBoxItem>& items,
                                                       const std::vector<float>& direction, DeviceBackend* backend,
                                                       const SteeringFaultOptions& options = {},
                                                       const WhiteBoxOptions& common = {});

/** @name As `pulsatrix.qual_whitebox.v1` documents, with `kind` relevance_share, attribute_probe
 *        or steering_fault. */
///@{
[[nodiscard]] JsonValue ToJson(const RelevanceShareReport& report);
[[nodiscard]] JsonValue ToJson(const AttributeProbeReport& report);
[[nodiscard]] JsonValue ToJson(const SteeringFaultReport& report);
///@}
[[nodiscard]] std::string DescribeRelevanceShare(const RelevanceShareReport& report);
[[nodiscard]] std::string DescribeAttributeProbe(const AttributeProbeReport& report);
[[nodiscard]] std::string DescribeSteeringFault(const SteeringFaultReport& report);

[[nodiscard]] std::string_view to_string(RelevanceFinding finding);
[[nodiscard]] std::string_view to_string(ProbeFinding finding);
[[nodiscard]] std::string_view to_string(SteeringFinding finding);

}  // namespace pulsatrix::qual
