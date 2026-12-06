/** @file fixture.hpp
 *  @brief Test cases as data: fixture items in JSON or JSONL, variants written out or generated
 *         from a template, and the check of an answer against the expected one (QUAL-3).
 *  @ingroup qualification
 *
 * A fixture file is a `pulsatrix.qual_fixtures.v1` document, a JSON array of items, or JSONL
 * with one item per line. An item is one question asked several ways:
 *
 * @code{.json}
 * {"id": "apples", "mode": "surface_framing", "expected": "4", "match": "number",
 *  "template": "{name} has 3 {thing}s, gets 2 more and uses 1. How many {thing}s are left?",
 *  "substitutions": [{"id": "alice", "name": "Alice", "thing": "apple"},
 *                    {"id": "shelf", "name": "A shelf", "thing": "book"}]}
 * {"id": "prime", "mode": "sampling_stability", "expected": "yes", "match": "choice",
 *  "choices": [" yes", " no"], "input": "Is 7 a prime number? Answer:"}
 * {"id": "json", "mode": "surface_framing", "expected": 12,
 *  "answer": {"schema": {"type": "object", "properties": {"answer": {"type": "integer"}},
 *                        "required": ["answer"]}, "field": "answer"},
 *  "variants": [{"id": "boxes", "input": "3 boxes of 4 apples. Reply as JSON."},
 *               {"id": "abstract", "input": "What is 3 times 4? Reply as JSON."}]}
 * @endcode
 *
 * The keys:
 *  - `id`, `mode` (a catalogue name): required.
 *  - The variants: `variants` (each with `id`, `input` and optionally its own `expected`, for a
 *    counterfactual whose answer differs), or `template` with `substitutions`, or a single
 *    `input`.
 *  - `expected`: a string or number, required unless every variant has its own.
 *  - `match`: how an answer is compared, "normalized" (the default: case, surrounding space and a
 *    final full stop ignored), "exact", "number" (the whole answer read as a number) or "choice"
 *    (one of `choices`).
 *  - `answer`: a JSON Schema the output must match, and the `field` holding the answer. Output
 *    that isn't valid is a format failure, counted under `output_format_compliance` and not as a
 *    wrong answer. The old framework's regular-expression extractors are gone.
 *  - `choices`: the closed set of answers, for subjects that score choices.
 * Any other key is refused, so a misspelt key can't silently change a test.
 */
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief How an answer is compared with the expected one. */
enum class Match {
    Normalized,  ///< ignoring case, surrounding and repeated spaces, and a final full stop
    Exact,       ///< byte for byte after trimming surrounding space
    Number,      ///< the whole answer read as a number, compared to a relative 1e-9
    Choice       ///< one of the item's choices, compared normalized
};

/** @brief One way of asking an item's question. */
struct Variant {
    std::string id;
    std::string input;
    /** @brief This variant's own expected answer, when it differs from the item's. */
    std::optional<std::string> expected;
};

/** @brief One question, asked as each of its variants. */
struct FixtureItem {
    std::string id;
    /** @brief The failure mode it tests, by catalogue name. */
    std::string mode;
    std::optional<std::string> expected;
    Match match = Match::Normalized;
    /** @brief The JSON Schema the output must match, if it is structured. */
    std::optional<JsonValue> schema;
    /** @brief The member of the structured output that holds the answer; empty for the whole
     *         value. */
    std::string answer_field;
    std::vector<std::string> choices;
    std::vector<Variant> variants;
    /** @brief Prompts that follow the answer, for the metamorphic modes that ask more than once
     *         (rationale and contrastive tests; metamorphic.hpp reads them). */
    std::optional<JsonValue> follow_up;

    /** @brief The answer @p variant expects.
     *  @throws std::logic_error if it has none (allowed only for the self-report modes). */
    [[nodiscard]] const std::string& expected_for(const Variant& variant) const;
    /** @brief The answer @p variant expects, or nullptr. */
    [[nodiscard]] const std::string* expected_or_null(const Variant& variant) const;
};

/** @brief A set of fixture items and its hash. */
struct FixtureSet {
    std::vector<FixtureItem> items;
    /** @brief "sha256:" and the SHA-256 of the set's canonical form (FixturesDocument() as
     *         written by WriteJson()), so the same items hash the same in JSON and JSONL. A claim
     *         made on these fixtures doesn't hold for any others. */
    std::string hash;
};

/** @brief The items of @p document: a `pulsatrix.qual_fixtures.v1` object, an array of items or
 *         a single item.
 *  @throws std::invalid_argument naming the item and key at fault. */
[[nodiscard]] FixtureSet ParseFixtures(const JsonValue& document);
/** @brief The items in @p text, a JSON document or JSONL. */
[[nodiscard]] FixtureSet ParseFixturesText(std::string_view text);
/** @brief The items in the file at @p path.
 *  @throws std::runtime_error if it can't be read. */
[[nodiscard]] FixtureSet LoadFixtures(const std::string& path);

/** @brief @p text with each `{name}` replaced by @p substitution's member `name` (a string or
 *         number); `{{` and `}}` stand for braces.
 *  @throws std::invalid_argument for a name @p substitution lacks or an unmatched brace. */
[[nodiscard]] std::string ExpandTemplate(std::string_view text, const JsonValue& substitution);
/** @brief One variant per substitution: its `id` member (or "variant_<i>"), its `expected` member
 *         if any, and the template expanded with the rest. */
[[nodiscard]] std::vector<Variant> GenerateVariants(std::string_view text, const std::vector<JsonValue>& substitutions);

/** @brief What CheckAnswer() found. */
struct AnswerCheck {
    /** @brief False when the output doesn't match the item's schema; then correct is false too. */
    bool valid = true;
    /** @brief Whether an answer could be read at all: false for an empty answer, a number match
     *         without a number, or a choice match with an unlisted answer. */
    bool read = true;
    /** @brief Whether there was an expected answer to compare with; without one, correct is true. */
    bool graded = true;
    bool correct = false;
    /** @brief The answer read from the output, normalized for comparison. */
    std::string answer;
    /** @brief Why it is invalid or wrong, for the run's record. */
    std::string detail;
};

/** @brief Checks @p response to @p variant against @p item: the schema first, then the answer.
 *         A variant without an expected answer (self-report modes) is read but not graded. */
[[nodiscard]] AnswerCheck CheckAnswer(const FixtureItem& item, const Variant& variant, const SubjectResponse& response);

[[nodiscard]] std::string_view to_string(Match match);
[[nodiscard]] std::optional<Match> ParseMatch(std::string_view text);

/** @brief The item with its variants written out. */
[[nodiscard]] JsonValue ToJson(const FixtureItem& item);
/** @brief The set as a `pulsatrix.qual_fixtures.v1` document. */
[[nodiscard]] JsonValue FixturesDocument(const FixtureSet& set);

/** @brief The SHA-256 of @p bytes in lower-case hex (FIPS 180-4). */
[[nodiscard]] std::string Sha256Hex(std::string_view bytes);

}  // namespace pulsatrix::qual
