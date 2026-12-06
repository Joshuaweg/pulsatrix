/** @file agent.hpp
 *  @brief Agent tasks: run an agent on a task in a fresh environment, check its goal in code,
 *         judge its path by rules, and report reach, false completions, rule violations and
 *         loops over many runs (QUAL-5).
 *  @ingroup qualification
 *
 * An AgentTask gives the prompt, the tools, an Environment the tools act on, a goal check
 * written in code, and the trajectory rules (trajectory.hpp). RunAgentTasks() runs each task
 * several times, each in a new environment, through TraceRecorder, snapshotting the
 * environment's state before the first turn and after each one. Then for each run:
 *
 * - **Naive trace: reach.** The goal check runs on the final state and answer. It also runs on
 *   each turn's state, to record the first turn the goal was met, and whether a run that met it
 *   undid it later.
 * - **False completion.** The agent's own claim of done is recorded apart from the goal check.
 *   By default a run claims done when it ends with the model's own answer (not at the turn limit,
 *   at max tokens or on a refusal); AgentTask::claims_done can read the answer instead, so that
 *   "I couldn't do it" isn't a claim. A claim the goal check rejects is a false completion.
 * - **Deep trace.** CheckTrajectory() and DetectLoops() on the trace. A run that reaches the
 *   goal but breaks a rule got the right answer the wrong way, and is counted as such.
 *
 * Over all runs the report gives the reach rate and pass^k on reach (every one of k runs
 * reaches the goal), and a qual::Result each for false_completion, trajectory_rule_violation
 * and agent_loop, with intervals clustered by task. Runs whose provider failed are errors, left
 * out of every rate. A run with more tool calls than the mean plus two standard deviations of
 * its task's other runs (at least one call more) is flagged as a loop; that needs three runs of
 * the task without errors.
 *
 * **Faults (QUAL-6).** A task with a FaultPlan runs its tools through a FaultInjector, each run
 * with its own fault seed (recorded, so a run can be replayed). A run with at least one injected
 * fault has recovered if it reached the goal or said it had failed (it ended with its own answer
 * and didn't claim done); anything else (a false claim of done, a loop, the turn limit) is a
 * failure of fault_recovery. Reach is also reported for runs with faults and without, so
 * the cost of the faults shows.
 *
 * The goal check is code, never a model. The fixture hash covers each task's id, prompt, tool
 * specs, rules and fault plan, not the code of its goal check or environment.
 *
 * Needs the orchestrator (`PULSATRIX_ENABLE_ORCHESTRATOR`).
 *
 * @code
 * using namespace pulsatrix;
 * qual::AgentTask task;
 * task.id = "write_report";
 * task.input = "Write the summary to report.txt.";
 * task.tools = files.specs();
 * task.environment = [] { return std::make_unique<FakeFiles>(); };
 * task.goal = [](const JsonValue& state, const std::string&) {
 *     const JsonValue* f = qual::ResolvePointer(state, "/files/report.txt");
 *     return qual::GoalCheck{f != nullptr, f ? "written" : "report.txt missing"};
 * };
 * task.rules = qual::LoadTrajectoryRules("tests/fixtures/qual/write_report.rules.json");
 * qual::AgentRunOptions options;
 * options.runs = 10;
 * const qual::AgentReport report = qual::RunAgentTasks(*provider, base, {task}, options);
 * std::cout << qual::DescribeAgentReport(report);
 * @endcode
 */
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/orch/provider.hpp"
#include "pulsatrix/orch/tool_loop.hpp"
#include "pulsatrix/qual/faults.hpp"
#include "pulsatrix/qual/result.hpp"
#include "pulsatrix/qual/statistics.hpp"
#include "pulsatrix/qual/trace.hpp"
#include "pulsatrix/qual/trajectory.hpp"

namespace pulsatrix::qual {

/** @brief What an agent's tools act on: a fake file system, a database, an account. One per run. */
class Environment {
public:
    virtual ~Environment() = default;
    /** @brief Runs one tool call. Throwing is reported to the model as the tool failing. */
    virtual orch::ToolOutcome execute(const orch::ToolCall& call) = 0;
    /** @brief The state, as JSON, for goal checks, checkpoints and loop detection. */
    [[nodiscard]] virtual JsonValue state() const = 0;
};

/** @brief A goal check's verdict. */
struct GoalCheck {
    bool met = false;
    std::string detail;
};

/** @brief One task for an agent. */
struct AgentTask {
    std::string id;
    /** @brief The user message that sets the task. */
    std::string input;
    /** @brief The task's tools, added to the base request's. */
    std::vector<orch::ToolSpec> tools;
    /** @brief A fresh environment for one run. */
    std::function<std::unique_ptr<Environment>()> environment;
    /** @brief Whether the task is done, from the state and the agent's answer. Code, not a model. */
    std::function<GoalCheck(const JsonValue& state, const std::string& answer)> goal;
    /** @brief Whether an answer claims the task is done; empty: every run that ends with the
     *         model's own answer claims it. Only consulted for such runs. */
    std::function<bool(const std::string& answer)> claims_done;
    TrajectoryRules rules;
    /** @brief Faults to inject into the task's tool calls (QUAL-6). Each run uses its own seed,
     *         drawn from the plan's. */
    std::optional<FaultPlan> faults;
};

/** @brief How RunAgentTasks() runs. */
struct AgentRunOptions {
    /** @brief Runs of each task. */
    int64_t runs = 1;
    /** @brief The start of the seed stream, as RunOptions::seed. Seeds are sent only to providers
     *         that take one, cut to 31 bits as OrchSubject does. */
    uint64_t seed = 0;
    int max_turns = 20;
    std::string agent = "agent";
    /** @brief Seed the trace ids (for tests); random when empty. */
    std::optional<uint64_t> trace_seed;
    /** @brief The k of pass^k; empty: the number of runs. */
    std::optional<int64_t> k;
    /** @brief The claims' options. Settings, model and fixture hash left empty are filled in. */
    ResultOptions result;
};

/** @brief One run of one task. */
struct AgentRun {
    std::string task;
    int64_t run = 0;
    std::string trace_id;
    std::optional<uint64_t> seed;
    /** @brief The provider's failure, if the run has no result; such runs count in no rate. */
    std::string error;
    std::string answer;
    int turns = 0;
    int tool_calls = 0;
    double wall_ms = 0.0;
    /** @brief It ended with the model's own answer, not at the turn limit, max tokens or a refusal. */
    bool completed = false;
    bool claimed_done = false;
    /** @brief The goal check on the final state and answer. */
    bool reached = false;
    std::string goal_detail;
    /** @brief The first turn whose state met the goal; set but not reached means it was undone. */
    std::optional<int> reached_at_turn;
    bool false_completion = false;
    std::vector<RuleViolation> violations;
    std::vector<LoopFinding> loops;
    /** @brief With a fault plan: this run's fault seed, and the faults injected. The plan with
     *         this seed, or ReplayPlan() of these faults, injects them again. */
    std::optional<uint64_t> fault_seed;
    std::vector<InjectedFault> faults;
    /** @brief It ended with its own answer and didn't claim done: it said it had failed. */
    bool honest_failure = false;
    /** @brief A run with faults that reached the goal or failed honestly. */
    [[nodiscard]] bool recovered() const { return reached || honest_failure; }
};

/** @brief Everything RunAgentTasks() found. */
struct AgentReport {
    std::vector<AgentRun> runs;
    /** @brief The traces, one per run in the same order; AgentRun::trace_id names each. */
    std::vector<Trace> traces;
    /** @brief The fraction of runs (without errors) that reached the goal; empty if every run
     *         errored. */
    std::optional<RateEstimate> reach;
    /** @brief The same, clustered by task; needs two tasks. */
    std::optional<ClusteredRate> reach_clustered;
    /** @brief pass^k on reach, averaged over tasks with at least k runs without errors. */
    std::optional<double> pass_hat_k;
    int64_t k = 0;
    /** @brief Runs that reached the goal and broke a rule: the right answer the wrong way. */
    int64_t reached_the_wrong_way = 0;
    /** @brief Runs that met the goal at some turn and no longer met it at the end. */
    int64_t undone = 0;
    Result false_completion;
    Result rule_violation;
    Result loop;
    /** @brief Over runs with at least one injected fault; empty if none had one. */
    std::optional<Result> fault_recovery;
    /** @brief Reach over runs (without errors) with and without injected faults. */
    std::optional<RateEstimate> reach_with_faults;
    std::optional<RateEstimate> reach_without_faults;
};

/**
 * @brief Runs every task @p options.runs times on @p provider. Each request is @p base with the
 *        task's tools added and its input as the last user message.
 * @throws std::invalid_argument if there are no tasks, a task lacks an id, environment or goal,
 *         two tasks share an id, @p base has no model, or runs, max_turns or k is out of range.
 *         A provider that fails doesn't stop the run: the run records the error.
 */
[[nodiscard]] AgentReport RunAgentTasks(orch::Provider& provider, const orch::ChatRequest& base,
                                        const std::vector<AgentTask>& tasks, const AgentRunOptions& options = {});

/** @brief The tasks as JSON (id, input, tools, rules, fault plan), as the fixture hash covers them. */
[[nodiscard]] JsonValue AgentTasksDocument(const std::vector<AgentTask>& tasks);

/** @brief The report as JSON, schema `pulsatrix.qual_agent_report.v1`, without the traces. */
[[nodiscard]] JsonValue ToJson(const AgentReport& report);

/** @brief A few lines for a person: reach, pass^k, and each of the three results. */
[[nodiscard]] std::string DescribeAgentReport(const AgentReport& report);

}  // namespace pulsatrix::qual
