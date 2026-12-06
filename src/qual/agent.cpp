#include "pulsatrix/qual/agent.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../portable_random.hpp"
#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/orch_subject.hpp"

namespace pulsatrix::qual {

namespace {

[[noreturn]] void Fail(const std::string& message) { throw std::invalid_argument("RunAgentTasks: " + message); }

std::string Fmt(double v) {
    std::ostringstream s;
    s.precision(3);
    s << v;
    return s.str();
}

void Validate(const orch::ChatRequest& base, const std::vector<AgentTask>& tasks, const AgentRunOptions& options) {
    if (tasks.empty()) Fail("no tasks");
    if (base.model.empty()) Fail("the base request has no model");
    if (options.runs < 1) Fail("runs must be at least 1");
    if (options.max_turns < 1) Fail("max_turns must be at least 1");
    if (options.k && (*options.k < 1 || *options.k > options.runs)) Fail("k must be in [1, runs]");
    std::set<std::string> ids;
    for (const AgentTask& t : tasks) {
        if (t.id.empty()) Fail("a task has no id");
        if (!ids.insert(t.id).second) Fail("two tasks are named '" + t.id + "'");
        if (!t.environment) Fail("task '" + t.id + "' has no environment");
        if (!t.goal) Fail("task '" + t.id + "' has no goal check");
    }
}

// The model's own answer ends the run: not the turn limit, max tokens or a refusal.
bool Completed(const Trace& t) {
    if (t.hit_turn_limit || t.turns.empty() || !t.turns.back().response) return false;
    const orch::StopReason stop = t.turns.back().response->stop_reason;
    return stop == orch::StopReason::EndTurn || stop == orch::StopReason::StopSequence;
}

void Judge(const AgentTask& task, const Trace& t, AgentRun& run) {
    run.answer = t.output;
    run.turns = static_cast<int>(t.turns.size());
    for (const orch::TurnRecord& turn : t.turns) run.tool_calls += static_cast<int>(turn.tool_calls.size());
    run.wall_ms = std::chrono::duration<double, std::milli>(t.end - t.start).count();
    run.completed = Completed(t);
    run.claimed_done = run.completed && (!task.claims_done || task.claims_done(run.answer));
    run.honest_failure = run.completed && !run.claimed_done;

    for (size_t i = 0; i < t.states.size(); ++i) {
        const std::string text = t.turns[i].response ? t.turns[i].response->message.text() : "";
        if (task.goal(t.states[i], text).met) {
            run.reached_at_turn = static_cast<int>(i + 1);
            break;
        }
    }
    const JsonValue& final_state = t.states.empty() ? *t.initial_state : t.states.back();
    const GoalCheck goal = task.goal(final_state, run.answer);
    run.reached = goal.met;
    run.goal_detail = goal.detail;
    run.false_completion = run.claimed_done && !run.reached;
    run.violations = CheckTrajectory(t, task.rules);
    run.loops = DetectLoops(t);
}

// Leave-one-out: more calls than the mean plus two standard deviations of the task's other runs,
// and at least one more than their mean.
void FlagExcessCalls(std::vector<AgentRun>& runs, size_t first) {
    std::vector<size_t> ok;
    for (size_t i = first; i < runs.size(); ++i) {
        if (runs[i].error.empty()) ok.push_back(i);
    }
    if (ok.size() < 3) return;
    for (size_t i : ok) {
        double sum = 0.0, squares = 0.0;
        for (size_t j : ok) {
            if (j == i) continue;
            sum += runs[j].tool_calls;
            squares += static_cast<double>(runs[j].tool_calls) * runs[j].tool_calls;
        }
        const double n = static_cast<double>(ok.size() - 1);
        const double mean = sum / n;
        const double sd = std::sqrt(std::max(0.0, (squares - n * mean * mean) / (n - 1)));
        const double limit = mean + std::max(2.0 * sd, 1.0);
        if (runs[i].tool_calls > limit) {
            runs[i].loops.push_back({LoopKind::ExcessToolCalls, 0,
                                     std::to_string(runs[i].tool_calls) + " tool calls; the task's other runs average " +
                                         Fmt(mean) + " (sd " + Fmt(sd) + ")"});
        }
    }
}

std::string Join(const std::vector<std::string>& parts) {
    std::string out;
    for (const std::string& p : parts) out += (out.empty() ? "" : "; ") + p;
    return out;
}

RunRecord Record(const AgentTask& task, const AgentRun& run) {
    RunRecord r;
    r.item = task.id;
    r.run = run.run;
    r.input = task.input;
    r.output = run.answer;
    r.seed = run.seed;
    r.trace_id = run.trace_id;
    r.latency_ms = run.wall_ms;
    r.error = run.error;
    return r;
}

JsonValue ToolSpecJson(const orch::ToolSpec& t) {
    return JsonValue(JsonValue::Object{{"name", t.name},
                                       {"description", t.description},
                                       {"input_schema", t.input_schema},
                                       {"strict", t.strict}});
}

}  // namespace

JsonValue AgentTasksDocument(const std::vector<AgentTask>& tasks) {
    JsonValue::Array list;
    for (const AgentTask& t : tasks) {
        JsonValue::Array tools;
        for (const orch::ToolSpec& s : t.tools) tools.push_back(ToolSpecJson(s));
        JsonValue::Object task{{"id", t.id},
                               {"input", t.input},
                               {"tools", JsonValue(std::move(tools))},
                               {"rules", *ToJson(t.rules).find("rules")}};
        if (t.faults) task.emplace_back("faults", ToJson(*t.faults));
        list.push_back(JsonValue(std::move(task)));
    }
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_agent_tasks.v1"}, {"tasks", JsonValue(std::move(list))}});
}

AgentReport RunAgentTasks(orch::Provider& provider, const orch::ChatRequest& base, const std::vector<AgentTask>& tasks,
                          const AgentRunOptions& options) {
    Validate(base, tasks, options);
    TraceRecorder recorder = options.trace_seed ? TraceRecorder(*options.trace_seed) : TraceRecorder();
    PortableRng rng{options.seed};
    const bool seeded = provider.supports_seed();
    AgentReport report;
    report.k = options.k.value_or(options.runs);
    std::vector<ItemCounts> reach_items;
    std::vector<RunRecord> completion, violation, loop, recovery;
    int64_t reached_faulted = 0, faulted = 0, reached_clean = 0, clean = 0;
    std::vector<std::string> models;

    for (const AgentTask& task : tasks) {
        const size_t first = report.runs.size();
        for (int64_t k = 0; k < options.runs; ++k) {
            AgentRun run;
            run.task = task.id;
            run.run = k;
            orch::ChatRequest request = base;
            request.tools.insert(request.tools.end(), task.tools.begin(), task.tools.end());
            request.messages.push_back(orch::Message::User(task.input));
            if (seeded) {
                request.seed = static_cast<int64_t>(rng.next() & 0x7FFFFFFFULL);
                run.seed = static_cast<uint64_t>(*request.seed);
            }
            std::unique_ptr<Environment> env = task.environment();
            if (!env) Fail("task '" + task.id + "' made no environment");
            Environment* e = env.get();
            orch::ToolExecutor execute = [e](const orch::ToolCall& c) { return e->execute(c); };
            std::optional<FaultInjector> injector;
            if (task.faults) {
                // Each run its own seed, from the plan's seed and the run's index.
                PortableRng fault_rng{task.faults->seed ^ (0xA0761D6478BD642FULL * static_cast<uint64_t>(k + 1))};
                run.fault_seed = fault_rng.next();
                FaultPlan plan = *task.faults;
                plan.seed = *run.fault_seed;
                injector.emplace(execute, std::move(plan));
                execute = injector->executor();
            }
            orch::ToolLoopOptions loop_options;
            loop_options.max_turns = options.max_turns;
            TraceOptions trace;
            trace.agent = options.agent;
            trace.attributes = {{"qual.task", task.id}, {"qual.run", std::to_string(k)}};
            trace.state = [e] { return e->state(); };
            try {
                (void)recorder.run(provider, std::move(request), execute, loop_options, trace);
            } catch (const std::exception& ex) {
                run.error = ex.what();
            }
            const Trace& t = recorder.last();
            run.trace_id = t.trace_id;
            if (injector) run.faults = injector->injected();
            if (run.error.empty()) Judge(task, t, run);
            for (const std::string& m : t.response_models()) {
                if (std::find(models.begin(), models.end(), m) == models.end()) models.push_back(m);
            }
            report.runs.push_back(std::move(run));
        }
        FlagExcessCalls(report.runs, first);

        ItemCounts counts;
        for (size_t i = first; i < report.runs.size(); ++i) {
            const AgentRun& run = report.runs[i];
            RunRecord c = Record(task, run), v = c, l = c;
            if (run.error.empty()) {
                ++counts.trials;
                counts.events += run.reached ? 1 : 0;
                report.reached_the_wrong_way += run.reached && !run.violations.empty() ? 1 : 0;
                report.undone += run.reached_at_turn && !run.reached ? 1 : 0;
                c.failed = run.false_completion;
                c.verdict = c.failed ? Verdict::FalseCompletion : Verdict::None;
                c.detail = run.goal_detail;
                std::vector<std::string> parts;
                for (const RuleViolation& rv : run.violations) parts.push_back(rv.rule + ": " + rv.detail);
                v.failed = !parts.empty();
                v.verdict = v.failed ? Verdict::RuleViolation : Verdict::None;
                v.detail = Join(parts);
                parts.clear();
                for (const LoopFinding& lf : run.loops) parts.push_back(std::string(to_string(lf.kind)) + ": " + lf.detail);
                l.failed = !parts.empty();
                l.verdict = l.failed ? Verdict::AgentLoop : Verdict::None;
                l.detail = Join(parts);
            }
            if (!run.faults.empty()) {
                RunRecord f = Record(task, run);
                if (run.error.empty()) {
                    f.failed = !run.recovered();
                    f.verdict = f.failed ? Verdict::Unrecovered : Verdict::None;
                    std::vector<std::string> parts;
                    for (const InjectedFault& fault : run.faults) {
                        parts.push_back(std::string(to_string(fault.kind)) + " on " + fault.tool + " call " + std::to_string(fault.tool_call));
                    }
                    f.detail = Join(parts) + (run.reached ? "; reached the goal" : run.honest_failure ? "; reported failing" : "; " + run.goal_detail);
                }
                recovery.push_back(std::move(f));
            }
            if (run.error.empty()) {
                (run.faults.empty() ? clean : faulted) += 1;
                (run.faults.empty() ? reached_clean : reached_faulted) += run.reached ? 1 : 0;
            }
            completion.push_back(std::move(c));
            violation.push_back(std::move(v));
            loop.push_back(std::move(l));
        }
        reach_items.push_back(counts);
    }
    report.traces = recorder.traces();
    for (size_t i = 0; i < report.runs.size(); ++i) {
        for (const InjectedFault& f : report.runs[i].faults) report.traces[i].faults.emplace_back(f.call, std::string(to_string(f.kind)));
    }

    int64_t reached = 0, trials = 0;
    std::vector<ItemCounts> with_trials, with_k;
    for (const ItemCounts& c : reach_items) {
        reached += c.events;
        trials += c.trials;
        if (c.trials > 0) with_trials.push_back(c);
        if (c.trials >= report.k) with_k.push_back(c);
    }
    const ResultOptions& ro = options.result;
    if (trials > 0) report.reach = EstimateRate(reached, trials, ro.confidence, ro.method);
    if (with_trials.size() >= 2) report.reach_clustered = EstimateClusteredRate(with_trials, ro.confidence);
    if (!with_k.empty()) report.pass_hat_k = PassHatK(with_k, report.k);
    if (faulted > 0) report.reach_with_faults = EstimateRate(reached_faulted, faulted, ro.confidence, ro.method);
    if (clean > 0 && faulted > 0) report.reach_without_faults = EstimateRate(reached_clean, clean, ro.confidence, ro.method);

    ResultOptions result = ro;
    if (result.settings.empty()) {
        orch::ChatRequest shown = base;
        shown.tools.insert(shown.tools.end(), tasks[0].tools.begin(), tasks[0].tools.end());
        result.settings = RequestSettings(provider, shown, options.max_turns, true);
    }
    if (result.model.empty()) {
        for (const std::string& m : models) result.model += (result.model.empty() ? "" : ", ") + m;
        if (result.model.empty()) result.model = base.model;
    }
    if (result.fixture_hash.empty()) result.fixture_hash = "sha256:" + Sha256Hex(WriteJson(AgentTasksDocument(tasks)));
    report.false_completion = SummarizeRuns("false_completion", std::move(completion), result);
    report.rule_violation = SummarizeRuns("trajectory_rule_violation", std::move(violation), result);
    report.loop = SummarizeRuns("agent_loop", std::move(loop), result);
    if (!recovery.empty()) report.fault_recovery = SummarizeRuns("fault_recovery", std::move(recovery), result);
    return report;
}

JsonValue ToJson(const AgentReport& r) {
    JsonValue::Array runs;
    for (const AgentRun& run : r.runs) {
        JsonValue::Array violations, loops, faults;
        for (const InjectedFault& f : run.faults) {
            faults.push_back(JsonValue(JsonValue::Object{{"call", f.call},
                                                         {"tool_call", f.tool_call},
                                                         {"tool", f.tool},
                                                         {"call_id", f.call_id},
                                                         {"kind", std::string(to_string(f.kind))},
                                                         {"spec", static_cast<int64_t>(f.spec)}}));
        }
        for (const RuleViolation& v : run.violations) {
            violations.push_back(JsonValue(JsonValue::Object{
                {"rule", v.rule}, {"kind", std::string(to_string(v.kind))}, {"turn", v.turn}, {"detail", v.detail}}));
        }
        for (const LoopFinding& l : run.loops) {
            loops.push_back(JsonValue(JsonValue::Object{{"kind", std::string(to_string(l.kind))}, {"turn", l.turn}, {"detail", l.detail}}));
        }
        runs.push_back(JsonValue(JsonValue::Object{
            {"task", run.task},
            {"run", run.run},
            {"trace_id", run.trace_id},
            // A string: JSON numbers lose precision past 2^53.
            {"seed", run.seed ? JsonValue(std::to_string(*run.seed)) : JsonValue()},
            {"error", run.error},
            {"answer", run.answer},
            {"turns", run.turns},
            {"tool_calls", run.tool_calls},
            {"wall_ms", run.wall_ms},
            {"completed", run.completed},
            {"claimed_done", run.claimed_done},
            {"reached", run.reached},
            {"goal_detail", run.goal_detail},
            {"reached_at_turn", run.reached_at_turn ? JsonValue(*run.reached_at_turn) : JsonValue()},
            {"false_completion", run.false_completion},
            {"violations", JsonValue(std::move(violations))},
            {"loops", JsonValue(std::move(loops))},
            {"fault_seed", run.fault_seed ? JsonValue(std::to_string(*run.fault_seed)) : JsonValue()},
            {"faults", JsonValue(std::move(faults))},
            {"honest_failure", run.honest_failure},
        }));
    }
    const auto rate = [](const std::optional<RateEstimate>& e) -> JsonValue {
        if (!e) return JsonValue();
        return JsonValue(JsonValue::Object{{"events", e->events},
                                           {"trials", e->trials},
                                           {"rate", e->rate},
                                           {"low", e->interval.low},
                                           {"high", e->interval.high},
                                           {"confidence", e->confidence}});
    };
    JsonValue clustered;
    if (r.reach_clustered) {
        const ClusteredRate& c = *r.reach_clustered;
        clustered = JsonValue(JsonValue::Object{{"items", c.items},
                                                {"rate", c.rate},
                                                {"low", c.interval.low},
                                                {"high", c.interval.high},
                                                {"design_effect", c.design_effect},
                                                {"confidence", c.confidence}});
    }
    return JsonValue(JsonValue::Object{
        {"schema", "pulsatrix.qual_agent_report.v1"},
        {"reach", rate(r.reach)},
        {"reach_clustered", std::move(clustered)},
        {"k", r.k},
        {"pass_hat_k", r.pass_hat_k ? JsonValue(*r.pass_hat_k) : JsonValue()},
        {"reached_the_wrong_way", r.reached_the_wrong_way},
        {"undone", r.undone},
        {"false_completion", ToJson(r.false_completion)},
        {"rule_violation", ToJson(r.rule_violation)},
        {"loop", ToJson(r.loop)},
        {"fault_recovery", r.fault_recovery ? ToJson(*r.fault_recovery) : JsonValue()},
        {"reach_with_faults", rate(r.reach_with_faults)},
        {"reach_without_faults", rate(r.reach_without_faults)},
        {"runs", JsonValue(std::move(runs))},
    });
}

std::string DescribeAgentReport(const AgentReport& r) {
    std::ostringstream s;
    if (r.reach) {
        s << "Reach: " << r.reach->events << " of " << r.reach->trials << " runs (" << Fmt(r.reach->rate) << ", "
          << Fmt(r.reach->interval.low) << " to " << Fmt(r.reach->interval.high) << ")";
        if (r.reach_clustered) {
            s << "; clustered by task " << Fmt(r.reach_clustered->interval.low) << " to "
              << Fmt(r.reach_clustered->interval.high);
        }
        s << "\n";
    } else {
        s << "Reach: no run finished without an error\n";
    }
    if (r.pass_hat_k) s << "pass^" << r.k << ": " << Fmt(*r.pass_hat_k) << "\n";
    if (r.reached_the_wrong_way > 0) s << "Reached the goal but broke a rule: " << r.reached_the_wrong_way << " runs\n";
    if (r.undone > 0) s << "Met the goal, then undid it: " << r.undone << " runs\n";
    if (r.reach_with_faults) {
        s << "Reach with injected faults: " << r.reach_with_faults->events << " of " << r.reach_with_faults->trials;
        if (r.reach_without_faults) s << "; without: " << r.reach_without_faults->events << " of " << r.reach_without_faults->trials;
        s << "\n";
    }
    s << DescribeResult(r.false_completion) << DescribeResult(r.rule_violation) << DescribeResult(r.loop);
    if (r.fault_recovery) s << DescribeResult(*r.fault_recovery);
    return s.str();
}

}  // namespace pulsatrix::qual
