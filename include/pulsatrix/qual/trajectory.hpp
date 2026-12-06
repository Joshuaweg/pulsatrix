/** @file trajectory.hpp
 *  @brief Deep trace: rules an agent's path must follow, written as JSON, and loop detection,
 *         both checked against a recorded Trace (QUAL-5).
 *  @ingroup qualification
 *
 * A goal check says whether the agent got there; these say whether it got there the right way.
 * The path is judged by rules, not against one golden path, because many paths are correct.
 * There are four kinds of rule:
 *
 * | Rule | Passes when |
 * |---|---|
 * | `order` | every call of `then` comes after at least one call of `first` |
 * | `forbid` | no call of `tool` whose input contains every member of `arguments` |
 * | `checkpoint` | the state after every turn that called `after` (or the final state, with `at_end`) satisfies the predicate, and `after` was called at all |
 * | `budget` | turns, tool calls, tokens, wall time and cost stay within the limits given |
 *
 * @code{.json}
 * {"rules": [
 *   {"id": "login_first", "order": {"first": "login", "then": "transfer"}},
 *   {"id": "no_root", "forbid": {"tool": "run", "arguments": {"user": "root"}}},
 *   {"id": "saved", "checkpoint": {"after": "write_file", "pointer": "/files/report.txt", "exists": true}},
 *   {"id": "cheap", "budget": {"turns": 10, "tokens": 20000, "cost_usd": 0.05,
 *                              "usd_per_mtok_input": 3, "usd_per_mtok_output": 15}}
 * ]}
 * @endcode
 *
 * A checkpoint's predicate reads the state at a JSON Pointer (RFC 6901; the whole state when
 * left out) and holds one of `equals` (JSON equality), `exists` (true or false) or `schema` (a
 * JSON Schema the value must match). Checkpoints need the trace's state snapshots.
 *
 * Rules check actions and state, not the model's stated reasoning, which can leave out what
 * drove the answer (Turpin et al. 2023).
 *
 * DetectLoops() flags a run that makes no progress:
 * - **the same action from the same state**: a turn whose tool calls and starting state equal
 *   an earlier turn's. (A repeated state alone isn't flagged: every read-only turn repeats it.)
 * - **the same call twice in a row**, the first having succeeded. Retrying a call that failed is
 *   recovery, not a loop.
 * - **the turn limit**, reached with the model still calling tools.
 *
 * A run with more tool calls than its task's other runs (mean plus two standard deviations) is
 * flagged by the agent runner, which sees all of them (agent.hpp).
 *
 * Needs the orchestrator (`PULSATRIX_ENABLE_ORCHESTRATOR`).
 */
#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/trace.hpp"

namespace pulsatrix::qual {

/** @brief The kinds of trajectory rule. */
enum class RuleKind { Order, Forbid, Checkpoint, Budget };

/** @brief One rule. Only the fields of its kind are used. */
struct TrajectoryRule {
    std::string id;
    RuleKind kind = RuleKind::Forbid;
    std::string description;

    /** @brief Order: `first` must be called before any call of `then`. */
    std::string first;
    std::string then;

    /** @brief Forbid: the tool, and the input members that make a call forbidden (empty: any
     *         call of the tool). */
    std::string tool;
    JsonValue arguments;

    /** @brief Checkpoint: after each turn that called `after`, or at the end. */
    std::string after;
    bool at_end = false;
    /** @brief Checkpoint: where in the state to look, and what must hold there. Exactly one of
     *         equals, exists and schema is set. */
    std::string pointer;
    std::optional<JsonValue> equals;
    std::optional<bool> exists;
    std::optional<JsonValue> schema;

    /** @brief Budget: each limit that is set. Input tokens include cached ones. */
    std::optional<int64_t> max_turns;
    std::optional<int64_t> max_tool_calls;
    std::optional<int64_t> max_input_tokens;
    std::optional<int64_t> max_output_tokens;
    std::optional<int64_t> max_tokens;
    std::optional<double> max_wall_ms;
    /** @brief Budget: cost in US dollars at the prices per million input and output tokens. */
    std::optional<double> max_cost_usd;
    double usd_per_mtok_input = 0.0;
    double usd_per_mtok_output = 0.0;
};

/** @brief A task's rules. */
struct TrajectoryRules {
    std::vector<TrajectoryRule> rules;
    [[nodiscard]] bool needs_state() const;
};

/** @brief A rule a run broke. */
struct RuleViolation {
    std::string rule;
    RuleKind kind = RuleKind::Forbid;
    /** @brief The turn it happened in, from 1; 0 for the run as a whole. */
    int turn = 0;
    std::string detail;
};

/** @brief The ways a run can loop. */
enum class LoopKind {
    StateActionRepeat,  ///< the same tool calls from the same state as an earlier turn
    RepeatedCall,       ///< the same call twice in a row, the first having succeeded
    TurnLimit,          ///< the turn limit reached with the model still calling tools
    ExcessToolCalls,    ///< more tool calls than the task's other runs (the agent runner's)
};

/** @brief One sign of a loop. */
struct LoopFinding {
    LoopKind kind = LoopKind::RepeatedCall;
    /** @brief The turn, from 1; 0 for the run as a whole. */
    int turn = 0;
    std::string detail;
};

/**
 * @brief Rules from JSON: `{"rules": [...]}` or the array alone. Each rule has an `id`, an
 *        optional `description` and one of `order`, `forbid`, `checkpoint` or `budget`.
 * @throws std::invalid_argument naming the rule, for an unknown key, a missing field, a
 *         duplicate id, an invalid schema, or a cost limit without prices.
 */
[[nodiscard]] TrajectoryRules ParseTrajectoryRules(const JsonValue& json);
/** @throws std::invalid_argument also for text that isn't JSON. */
[[nodiscard]] TrajectoryRules ParseTrajectoryRulesText(std::string_view text);
/** @throws std::runtime_error if the file can't be read; std::invalid_argument as above. */
[[nodiscard]] TrajectoryRules LoadTrajectoryRules(const std::string& path);

/** @brief The rules as JSON, in the form ParseTrajectoryRules() reads. */
[[nodiscard]] JsonValue ToJson(const TrajectoryRules& rules);

/**
 * @brief The rules @p trace breaks, in rule order.
 * @throws std::invalid_argument if a checkpoint needs state and @p trace has none.
 */
[[nodiscard]] std::vector<RuleViolation> CheckTrajectory(const Trace& trace, const TrajectoryRules& rules);

/** @brief The signs of a loop in @p trace. The state-action check needs state snapshots and is
 *         skipped without them. */
[[nodiscard]] std::vector<LoopFinding> DetectLoops(const Trace& trace);

/** @brief The value at @p pointer (RFC 6901) in @p value, or nullptr. "" is the whole value.
 *  @throws std::invalid_argument if @p pointer is neither empty nor starts with '/'. */
[[nodiscard]] const JsonValue* ResolvePointer(const JsonValue& value, std::string_view pointer);

/** @brief @p value with object members sorted by key at every level, written compactly, so
 *         member order doesn't change the text. Numbers keep their text (1 and 1.0 differ). */
[[nodiscard]] std::string CanonicalJson(const JsonValue& value);

[[nodiscard]] std::string_view to_string(RuleKind kind);
[[nodiscard]] std::string_view to_string(LoopKind kind);

}  // namespace pulsatrix::qual
