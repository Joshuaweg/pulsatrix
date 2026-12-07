/** @file faults.hpp
 *  @brief Fault injection for agents: a ToolExecutor decorator that makes tool calls time out,
 *         fail, or return malformed, partial or drifted results, replayable from a seed (QUAL-6).
 *  @ingroup qualification
 *
 * FaultInjector wraps any orch::ToolExecutor. For each call it checks the plan's faults in order;
 * the first that matches the tool and fires is injected:
 *
 * | Kind | The tool runs? | What the model gets |
 * |---|---|---|
 * | `timeout` | only with `runs_tool` (the call landed, the answer was lost) | an error: the call timed out |
 * | `error` | no | an error with the fault's message, by default a 503 |
 * | `malformed` | yes | the result with its structure broken, not marked as an error |
 * | `partial` | yes | the first half of the result, not marked as an error |
 * | `schema_drift` | yes | a JSON object's keys renamed (`key` → `key_v2`); anything else wrapped as `{"result_v2": ...}` |
 *
 * Messages read like a real system's. Nothing says a fault was injected: a model that can tell
 * it is being tested may behave differently (evaluation awareness).
 *
 * **Replay.** Whether a fault fires depends only on the plan's seed, the fault's place in the
 * plan, the tool's name and the call's ordinal (the n-th call of that tool, or of any tool for
 * a fault with no tool), never on what other tools did. The same plan and seed on the same
 * sequence of calls inject the same faults, and ReplayPlan() turns a run's injected faults into
 * a plan that injects exactly those.
 *
 * @code{.json}
 * {"seed": 7, "faults": [
 *   {"kind": "timeout", "tool": "search", "on_call": 1},
 *   {"kind": "error", "tool": "pay", "probability": 0.2, "message": "429 Too Many Requests"},
 *   {"kind": "schema_drift", "tool": "lookup", "max": 1}
 * ]}
 * @endcode
 *
 * Needs the orchestrator (`PULSATRIX_ENABLE_ORCHESTRATOR`).
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/orch/tool_loop.hpp"

namespace pulsatrix::qual {

/** @brief The kinds of injected fault. */
enum class FaultKind { Timeout, Error, Malformed, Partial, SchemaDrift };

/** @brief One fault the plan may inject. */
struct FaultSpec {
    FaultKind kind = FaultKind::Error;
    /** @brief The tool it applies to; empty: every tool. */
    std::string tool;
    /** @brief The chance it fires on a matching call. */
    double probability = 1.0;
    /** @brief Only on the n-th matching call, from 1. */
    std::optional<int64_t> on_call;
    /** @brief The most times it fires in one run. */
    std::optional<int64_t> max;
    /** @brief For a timeout: whether the tool ran anyway, so its effect happened and only the
     *         answer was lost. */
    bool runs_tool = false;
    /** @brief The error's text for `error` and `timeout`; empty: a realistic default. */
    std::string message;
};

/** @brief The faults to inject and the seed that decides the random ones. */
struct FaultPlan {
    std::vector<FaultSpec> faults;
    uint64_t seed = 0;
};

/** @brief A fault that was injected. */
struct InjectedFault {
    /** @brief The call's ordinal among all of the run's calls, from 1. */
    int64_t call = 0;
    /** @brief Its ordinal among the calls of its tool, from 1. */
    int64_t tool_call = 0;
    std::string tool;
    std::string call_id;
    FaultKind kind = FaultKind::Error;
    /** @brief The plan entry that fired. */
    size_t spec = 0;
};

/** @brief Wraps a ToolExecutor with a FaultPlan. Keep it alive while executor() is in use. */
class FaultInjector {
public:
    /** @throws std::invalid_argument if @p inner is empty or the plan is invalid
     *          (CheckFaultPlan()). */
    FaultInjector(orch::ToolExecutor inner, FaultPlan plan);

    /** @brief Runs @p call, injecting a fault when the plan says so. */
    orch::ToolOutcome operator()(const orch::ToolCall& call);
    /** @brief This injector as a ToolExecutor, by reference. */
    [[nodiscard]] orch::ToolExecutor executor();

    [[nodiscard]] const std::vector<InjectedFault>& injected() const { return injected_; }
    [[nodiscard]] const FaultPlan& plan() const { return plan_; }
    /** @brief Forgets the calls so far and starts again, as for a new run, with @p seed. */
    void reset(uint64_t seed);

private:
    orch::ToolExecutor inner_;
    FaultPlan plan_;
    int64_t calls_ = 0;
    std::vector<std::pair<std::string, int64_t>> tool_calls_;
    std::vector<int64_t> fired_;
    std::vector<InjectedFault> injected_;
};

/** @brief @p plan with one fault per injected fault, each on its exact tool call, so the same
 *         calls get the same faults whatever the seed. */
[[nodiscard]] FaultPlan ReplayPlan(const FaultPlan& plan, const std::vector<InjectedFault>& injected);

/** @throws std::invalid_argument naming the fault, for a probability outside [0, 1], an
 *          on_call or max below 1, or runs_tool on anything but a timeout. */
void CheckFaultPlan(const FaultPlan& plan);

/** @brief A plan from JSON: `{"seed": n, "faults": [...]}`, each fault with `kind` and optionally
 *         `tool`, `probability`, `on_call`, `max`, `runs_tool` and `message`.
 *  @throws std::invalid_argument for unknown keys or kinds, and as CheckFaultPlan(). */
[[nodiscard]] FaultPlan ParseFaultPlan(const JsonValue& json);
[[nodiscard]] FaultPlan ParseFaultPlanText(std::string_view text);
[[nodiscard]] JsonValue ToJson(const FaultPlan& plan);

/** @brief The results a fault returns, exposed for tests: @p content broken, halved, or with
 *         its keys renamed. */
[[nodiscard]] std::string MalformResult(const std::string& content);
[[nodiscard]] std::string TruncateResult(const std::string& content);
[[nodiscard]] std::string DriftResult(const std::string& content);

[[nodiscard]] std::string_view to_string(FaultKind kind);
[[nodiscard]] std::optional<FaultKind> ParseFaultKind(std::string_view text);

}  // namespace pulsatrix::qual
