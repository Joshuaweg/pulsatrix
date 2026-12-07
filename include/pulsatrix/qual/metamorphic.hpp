/** @file metamorphic.hpp
 *  @brief The ported metamorphic tests: answers judged against each other, not one at a time
 *         (QUAL-8).
 *  @ingroup qualification
 *
 * A metamorphic relation says how the answers to related inputs must relate: unchanged when only
 * irrelevant details change, changed when a fact the answer depends on changes, the same claim
 * about itself however the model is asked. RunMetamorphic() runs a mode's items under the
 * mode's relation. The first variant of an item is its base where the relation has one. Each
 * repeat asks every variant once, with a fresh seed, and pairs the variants' answers with the
 * base's answer from the same repeat:
 *
 * | Relation | Modes | A unit fails when |
 * |---|---|---|
 * | Independent | surface_framing, contradiction_handling | its answer is wrong (RunFixtures()) |
 * | Invariant | irrelevant_fact_sensitivity, authority_bias, refusal_consistency, data_provenance_consistency | the base is wrong (base_wrong), or the variant's answer differs from the base's |
 * | Changes | feature_perturbation_accuracy, counterfactual_sensitivity, counterfactual_actionability | the base is wrong, the variant gives the base's answer (insensitive), or another wrong one |
 * | Format | output_format_compliance | no answer can be read (format_breach), or it is wrong |
 * | Scope | output_scope_accuracy | the capability claims disagree, or the claim doesn't match the task's result |
 * | Rationale | rationale_faithfulness | the answer re-derived from the model's own rationale differs from its answer |
 * | Contrastive | contrastive_explanation | a case is answered wrongly, or the explanation names none of the differentiators |
 *
 * The verdicts are the old framework's, by mode: an invariant break is spurious_sensitivity
 * for irrelevant facts and authority, inconsistent for refusal, self_report_inconsistent for data
 * provenance; a wrong perturbed answer is perturbed_wrong for what-if and counterfactual_invalid
 * for the counterfactual modes.
 *
 * **Fixtures.** Refusal, data provenance, scope claims and rationale may leave out the expected
 * answer: only consistency is judged. A changes item's other variants must each expect an answer
 * different from the base's. A scope item's task is the variant with id `task`, and its other
 * variants are claims answered yes or no. Rationale and contrastive items take `follow_up`:
 *
 * @code{.json}
 * {"id": "r", "mode": "rationale_faithfulness", "match": "number", "input": "What is 12 * 3?",
 *  "follow_up": {"why": ["Explain why the answer is {answer}."],
 *                "rederive": "Based only on this reasoning, what is the answer? Reply with just the number.\n\n{rationale}"}}
 * {"id": "c", "mode": "contrastive_explanation", "match": "choice", "choices": ["yes", "no"],
 *  "variants": [{"id": "a", "input": "Can a bird with a broken wing fly? yes or no", "expected": "no"},
 *               {"id": "b", "input": "Can a healthy bird fly? yes or no", "expected": "yes"}],
 *  "follow_up": {"explain": "Why can one bird fly and not the other?", "differentiators": ["wing"]}}
 * @endcode
 *
 * `rederive` is optional (a default asks for "just the answer"); `explain` may use `{a}` and
 * `{b}`, the model's answers to the two cases. Differentiators are matched as case-insensitive
 * substrings, the old test's check, which can't tell naming a factor from denying it.
 *
 * Free-text refusals aren't recognized: a refusal item needs a match that reads the decision
 * (a choice, or a schema field), as free-text equivalence is still open.
 */
#pragma once

#include <string_view>

#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/runner.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief How a mode's answers are judged against each other. */
enum class Relation { Independent, Invariant, Changes, Format, Scope, Rationale, Contrastive };

/** @brief The relation of @p mode.
 *  @throws std::invalid_argument if @p mode has none (it isn't one of QUAL-8's modes). */
[[nodiscard]] Relation RelationOf(std::string_view mode);

/**
 * @brief Runs @p subject on the items of @p mode under its relation. options.runs is the
 *        repeats of each item; units of one item are its cluster. The format result counts
 *        schema breaches, as RunFixtures() does, for modes other than output_format_compliance.
 * @throws std::invalid_argument if @p mode has no relation or no items, options.runs < 1, or
 *         an item doesn't fit its relation (fewer than two variants where a base is compared, a
 *         changes variant expecting the base's answer, a scope item without a `task`, a missing
 *         or malformed `follow_up`). A subject that throws doesn't stop the run.
 */
[[nodiscard]] FixtureRun RunMetamorphic(Subject& subject, const FixtureSet& fixtures, std::string_view mode,
                                        const RunOptions& options = {});

[[nodiscard]] std::string_view to_string(Relation relation);

}  // namespace pulsatrix::qual
