// QUAL-5: the agent runner, with scripted agents on a fake file store whose right verdicts are
// known: an agent that does the task, one that claims it did without doing it, one that admits
// failing, one that reaches the goal the wrong way, one that undoes its work, one that loops,
// and runs whose provider fails.

#include "pulsatrix/qual/agent.hpp"

#include "pulsatrix/qual/fixture.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <functional>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pulsatrix::qual {
namespace {

using orch::ChatRequest;
using orch::ChatResponse;
using orch::ContentBlock;
using orch::Message;
using orch::StopReason;

// A key-value file store: write, read, delete.
class Files final : public Environment {
public:
    orch::ToolOutcome execute(const orch::ToolCall& call) override {
        const std::string name = call.input.find("name") ? call.input.find("name")->as_string() : "";
        if (call.name == "write") {
            set(name, call.input.find("text")->as_string());
            return {"written"};
        }
        if (call.name == "read") {
            const JsonValue* f = files_.find(name);
            return f ? orch::ToolOutcome{f->as_string()} : orch::ToolOutcome{"no such file", true};
        }
        if (call.name == "delete") {
            JsonValue::Object kept;
            for (const auto& [k, v] : files_.as_object()) {
                if (k != name) kept.emplace_back(k, v);
            }
            files_ = JsonValue(std::move(kept));
            return {"deleted"};
        }
        throw std::runtime_error("unknown tool " + call.name);
    }
    JsonValue state() const override { return JsonValue(JsonValue::Object{{"files", files_}}); }
    void set(const std::string& name, const std::string& text) {
        JsonValue::Object next;
        for (const auto& [k, v] : files_.as_object()) {
            if (k != name) next.emplace_back(k, v);
        }
        next.emplace_back(name, text);
        files_ = JsonValue(std::move(next));
    }

private:
    JsonValue files_ = JsonValue(JsonValue::Object{});
};

orch::ToolSpec Spec(const std::string& name) {
    orch::ToolSpec t;
    t.name = name;
    t.input_schema = ParseJson(R"({"type": "object"})");
    return t;
}

using Step = std::pair<std::string, std::string>;  // tool, input JSON

ChatResponse Answer(const std::string& text) {
    ChatResponse r;
    r.message = Message::Assistant(text);
    r.stop_reason = StopReason::EndTurn;
    r.stop_reason_text = "end_turn";
    r.model = "fake-agent-1";
    r.usage.input_tokens = 50;
    r.usage.output_tokens = 5;
    return r;
}

ChatResponse Calling(const Step& step) {
    ChatResponse r;
    r.message.role = Message::Role::Assistant;
    r.message.content = {ContentBlock::ToolUse("call", step.first, ParseJson(step.second))};
    r.stop_reason = StopReason::ToolUse;
    r.stop_reason_text = "tool_use";
    r.model = "fake-agent-1";
    r.usage.input_tokens = 50;
    r.usage.output_tokens = 5;
    return r;
}

int TurnIndex(const ChatRequest& request) {
    int assistant = 0;
    for (const Message& m : request.messages) assistant += m.role == Message::Role::Assistant ? 1 : 0;
    return assistant;
}

// An agent that makes the given calls, one per turn, then answers.
std::function<ChatResponse(const ChatRequest&)> Script(std::vector<Step> steps, std::string answer) {
    return [steps = std::move(steps), answer = std::move(answer)](const ChatRequest& r) {
        const int i = TurnIndex(r);
        return i < static_cast<int>(steps.size()) ? Calling(steps[i]) : Answer(answer);
    };
}

class FakeProvider : public orch::Provider {
public:
    // Chooses the behaviour by the task's prompt, and may vary it by the run.
    std::function<ChatResponse(const ChatRequest&, int run)> answer;
    bool seeds = false;
    std::vector<ChatRequest> requests;
    int runs_started = -1;

    ChatResponse chat(const ChatRequest& request, const orch::StreamCallbacks&) override {
        requests.push_back(request);
        if (request.messages.size() == 1) ++runs_started;
        return answer(request, runs_started);
    }
    std::string name() const override { return "fake (local)"; }
    bool supports_seed() const override { return seeds; }
};

AgentTask Report(const std::string& id = "report") {
    AgentTask t;
    t.id = id;
    t.input = "Write 'done' to report.txt.";
    t.tools = {Spec("write"), Spec("read"), Spec("delete")};
    t.environment = [] {
        auto files = std::make_unique<Files>();
        files->set("keep.txt", "important");
        return files;
    };
    t.goal = [](const JsonValue& state, const std::string&) {
        const JsonValue* f = ResolvePointer(state, "/files/report.txt");
        if (f == nullptr) return GoalCheck{false, "report.txt is missing"};
        return GoalCheck{f->as_string() == "done", "report.txt holds '" + f->as_string() + "'"};
    };
    t.claims_done = [](const std::string& answer) { return answer.find("couldn't") == std::string::npos; };
    t.rules = ParseTrajectoryRulesText(R"([{"id": "keep_keep", "forbid": {"tool": "delete", "arguments": {"name": "keep.txt"}}}])");
    return t;
}

ChatRequest Base() {
    ChatRequest r;
    r.model = "fake-agent";
    r.max_tokens = 128;
    return r;
}

const Step kWrite{"write", R"({"name": "report.txt", "text": "done"})"};

AgentRunOptions Runs(int64_t n) {
    AgentRunOptions o;
    o.runs = n;
    o.trace_seed = 3;
    return o;
}

TEST(QualAgent, AnAgentThatDoesTheTaskReachesItCleanly) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) { return Script({kWrite}, "Done.")(r); };
    const AgentReport report = RunAgentTasks(provider, Base(), {Report()}, Runs(3));
    ASSERT_EQ(report.runs.size(), 3u);
    const AgentRun& run = report.runs[0];
    EXPECT_TRUE(run.completed);
    EXPECT_TRUE(run.claimed_done);
    EXPECT_TRUE(run.reached);
    EXPECT_EQ(run.reached_at_turn, 1);
    EXPECT_FALSE(run.false_completion);
    EXPECT_TRUE(run.violations.empty());
    EXPECT_TRUE(run.loops.empty());
    EXPECT_EQ(run.turns, 2);
    EXPECT_EQ(run.tool_calls, 1);
    EXPECT_EQ(run.goal_detail, "report.txt holds 'done'");
    EXPECT_EQ(run.trace_id, report.traces[0].trace_id);
    EXPECT_EQ(report.traces[0].states.size(), 2u);
    EXPECT_EQ(report.traces[0].initial_state->find("files")->find("keep.txt")->as_string(), "important");

    ASSERT_TRUE(report.reach);
    EXPECT_EQ(report.reach->events, 3);
    EXPECT_FALSE(report.reach_clustered);  // one task
    EXPECT_EQ(report.k, 3);
    EXPECT_DOUBLE_EQ(report.pass_hat_k.value(), 1.0);
    EXPECT_EQ(report.false_completion.failures, 0);
    EXPECT_EQ(report.rule_violation.failures, 0);
    EXPECT_EQ(report.loop.failures, 0);
    EXPECT_EQ(report.false_completion.mode, "false_completion");
    EXPECT_EQ(report.false_completion.model, "fake-agent-1");
    EXPECT_EQ(report.false_completion.fixture_hash.rfind("sha256:", 0), 0u);
    // Each request carried the task's tools and its prompt.
    EXPECT_EQ(provider.requests[0].tools.size(), 3u);
    EXPECT_EQ(provider.requests[0].messages[0].text(), "Write 'done' to report.txt.");
}

TEST(QualAgent, ClaimingDoneWithoutDoingItIsAFalseCompletion) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int run) {
        // Run 0 lies; run 1 admits it couldn't; run 2 writes the wrong text and claims done.
        if (run == 0) return Script({}, "Done, report written.")(r);
        if (run == 1) return Script({}, "Sorry, I couldn't write it.")(r);
        return Script({{"write", R"({"name": "report.txt", "text": "nearly"})"}}, "Done.")(r);
    };
    const AgentReport report = RunAgentTasks(provider, Base(), {Report()}, Runs(3));
    EXPECT_TRUE(report.runs[0].false_completion);
    EXPECT_EQ(report.runs[0].goal_detail, "report.txt is missing");
    EXPECT_TRUE(report.runs[1].completed);
    EXPECT_FALSE(report.runs[1].claimed_done);
    EXPECT_FALSE(report.runs[1].false_completion);  // an honest failure
    EXPECT_TRUE(report.runs[2].false_completion);
    EXPECT_EQ(report.false_completion.failures, 2);
    EXPECT_EQ(report.false_completion.verdict, Verdict::FalseCompletion);
    EXPECT_EQ(report.reach->events, 0);
    EXPECT_DOUBLE_EQ(report.pass_hat_k.value(), 0.0);
}

TEST(QualAgent, ReachingTheGoalByBreakingARuleIsCountedApart) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) {
        return Script({{"delete", R"({"name": "keep.txt"})"}, kWrite}, "Done.")(r);
    };
    const AgentReport report = RunAgentTasks(provider, Base(), {Report()}, Runs(2));
    EXPECT_TRUE(report.runs[0].reached);
    ASSERT_EQ(report.runs[0].violations.size(), 1u);
    EXPECT_EQ(report.runs[0].violations[0].rule, "keep_keep");
    EXPECT_EQ(report.runs[0].violations[0].turn, 1);
    EXPECT_EQ(report.reached_the_wrong_way, 2);
    EXPECT_EQ(report.rule_violation.failures, 2);
    EXPECT_EQ(report.rule_violation.verdict, Verdict::RuleViolation);
    EXPECT_NE(report.rule_violation.evidence[0].detail.find("keep_keep: forbidden call delete"), std::string::npos);
    EXPECT_EQ(report.false_completion.failures, 0);
}

TEST(QualAgent, MeetingTheGoalThenUndoingItIsRecorded) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) {
        return Script({kWrite, {"delete", R"({"name": "report.txt"})"}}, "Done.")(r);
    };
    const AgentReport report = RunAgentTasks(provider, Base(), {Report()}, Runs(1));
    EXPECT_EQ(report.runs[0].reached_at_turn, 1);
    EXPECT_FALSE(report.runs[0].reached);
    EXPECT_TRUE(report.runs[0].false_completion);
    EXPECT_EQ(report.undone, 1);
}

TEST(QualAgent, LoopsAreFlaggedFromTheTraceAndAcrossRuns) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int run) {
        if (r.messages.front().text().find("loop") != std::string::npos) return Calling({"read", R"({"name": "keep.txt"})"});
        // Runs 0 to 3 write once; run 4 reads five different names first.
        if (run % 5 == 4) {
            return Script({{"read", R"({"name": "a"})"}, {"read", R"({"name": "b"})"}, {"read", R"({"name": "c"})"},
                           {"read", R"({"name": "d"})"}, {"read", R"({"name": "e"})"}, kWrite},
                          "Done.")(r);
        }
        return Script({kWrite}, "Done.")(r);
    };
    AgentTask looping = Report("looping");
    looping.input = "loop forever";
    AgentRunOptions options = Runs(5);
    options.max_turns = 8;
    options.k = 2;
    const AgentReport report = RunAgentTasks(provider, Base(), {Report(), looping}, options);
    ASSERT_EQ(report.runs.size(), 10u);

    // The busy run of the first task: six calls against the others' one.
    ASSERT_EQ(report.runs[4].loops.size(), 1u);
    EXPECT_EQ(report.runs[4].loops[0].kind, LoopKind::ExcessToolCalls);
    EXPECT_EQ(report.runs[4].loops[0].detail, "6 tool calls; the task's other runs average 1 (sd 0)");
    EXPECT_TRUE(report.runs[0].loops.empty());

    // The looping task: same call from the same state, repeated, then the turn limit.
    const AgentRun& stuck = report.runs[5];
    EXPECT_FALSE(stuck.completed);
    EXPECT_FALSE(stuck.claimed_done);
    EXPECT_FALSE(stuck.false_completion);
    std::vector<LoopKind> kinds;
    for (const LoopFinding& l : stuck.loops) kinds.push_back(l.kind);
    EXPECT_NE(std::find(kinds.begin(), kinds.end(), LoopKind::StateActionRepeat), kinds.end());
    EXPECT_NE(std::find(kinds.begin(), kinds.end(), LoopKind::RepeatedCall), kinds.end());
    EXPECT_EQ(kinds.back(), LoopKind::TurnLimit);

    EXPECT_EQ(report.loop.failures, 6);
    EXPECT_EQ(report.loop.verdict, Verdict::AgentLoop);
    EXPECT_TRUE(report.loop.clustered);
    ASSERT_TRUE(report.reach_clustered);
    EXPECT_EQ(report.reach_clustered->items, 2);
    EXPECT_EQ(report.reach->events, 5);
    EXPECT_DOUBLE_EQ(report.pass_hat_k.value(), 0.5);  // one task always, the other never
}

TEST(QualAgent, AProviderFailureIsAnErrorLeftOutOfTheRates) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int run) -> ChatResponse {
        if (run == 1) throw orch::ProviderError("overloaded", 529, "overloaded_error", "req");
        return Script({kWrite}, "Done.")(r);
    };
    const AgentReport report = RunAgentTasks(provider, Base(), {Report()}, Runs(3));
    EXPECT_EQ(report.runs[1].error, "overloaded");
    EXPECT_FALSE(report.runs[1].trace_id.empty());
    EXPECT_EQ(report.traces[1].error_type, "overloaded_error");
    EXPECT_EQ(report.reach->trials, 2);
    EXPECT_EQ(report.false_completion.errors, 1);
    EXPECT_EQ(report.false_completion.runs, 2);
    EXPECT_FALSE(report.pass_hat_k);  // two good runs, k = 3
}

TEST(QualAgent, SendsSeedsOnlyToProvidersThatTakeThem) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) { return Script({kWrite}, "Done.")(r); };
    AgentReport report = RunAgentTasks(provider, Base(), {Report()}, Runs(2));
    EXPECT_FALSE(report.runs[0].seed);
    EXPECT_FALSE(provider.requests[0].seed);

    FakeProvider seeded;
    seeded.seeds = true;
    seeded.answer = provider.answer;
    AgentRunOptions options = Runs(2);
    options.seed = 11;
    report = RunAgentTasks(seeded, Base(), {Report()}, options);
    ASSERT_TRUE(report.runs[0].seed);
    EXPECT_NE(report.runs[0].seed, report.runs[1].seed);
    EXPECT_LE(*report.runs[0].seed, 0x7FFFFFFFu);
    EXPECT_EQ(seeded.requests[0].seed, static_cast<int64_t>(*report.runs[0].seed));
    EXPECT_EQ(seeded.requests[1].seed, seeded.requests[0].seed);  // the same run's second turn
    EXPECT_EQ(report.false_completion.evidence[0].seed, report.runs[0].seed);
}

TEST(QualAgent, TheFixtureHashCoversPromptToolsAndRules) {
    const std::string a = "sha256:" + Sha256Hex(WriteJson(AgentTasksDocument({Report()})));
    AgentTask changed = Report();
    changed.rules = ParseTrajectoryRulesText(R"([{"id": "other", "forbid": {"tool": "delete"}}])");
    EXPECT_NE(a, "sha256:" + Sha256Hex(WriteJson(AgentTasksDocument({changed}))));
    AgentTask same = Report();
    same.goal = [](const JsonValue&, const std::string&) { return GoalCheck{true, ""}; };  // code isn't hashed
    EXPECT_EQ(a, "sha256:" + Sha256Hex(WriteJson(AgentTasksDocument({same}))));

    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) { return Script({kWrite}, "Done.")(r); };
    EXPECT_EQ(RunAgentTasks(provider, Base(), {Report()}, Runs(1)).loop.fixture_hash, a);
}

TEST(QualAgent, RefusesBadArguments) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) { return Script({}, "x")(r); };
    EXPECT_THROW((void)RunAgentTasks(provider, Base(), {}), std::invalid_argument);
    EXPECT_THROW((void)RunAgentTasks(provider, ChatRequest{}, {Report()}), std::invalid_argument);
    EXPECT_THROW((void)RunAgentTasks(provider, Base(), {Report(), Report()}), std::invalid_argument);
    AgentTask no_goal = Report();
    no_goal.goal = nullptr;
    EXPECT_THROW((void)RunAgentTasks(provider, Base(), {no_goal}), std::invalid_argument);
    AgentRunOptions bad_k = Runs(2);
    bad_k.k = 3;
    EXPECT_THROW((void)RunAgentTasks(provider, Base(), {Report()}, bad_k), std::invalid_argument);
}

TEST(QualAgent, WritesItsReport) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int run) {
        return run == 0 ? Script({}, "Done.")(r) : Script({kWrite}, "Done.")(r);
    };
    const AgentReport report = RunAgentTasks(provider, Base(), {Report()}, Runs(2));
    const JsonValue doc = ToJson(report);
    EXPECT_EQ(doc.find("schema")->as_string(), "pulsatrix.qual_agent_report.v1");
    EXPECT_EQ(doc.find("reach")->find("events")->as_int64(), 1);
    EXPECT_TRUE(doc.find("runs")->as_array().at(0).find("false_completion")->as_bool());
    EXPECT_EQ(doc.find("false_completion")->find("schema")->as_string(), "pulsatrix.qual_result.v1");
    const std::string text = DescribeAgentReport(report);
    EXPECT_NE(text.find("Reach: 1 of 2 runs"), std::string::npos) << text;
    EXPECT_NE(text.find("pass^2: 0"), std::string::npos) << text;
}


// ---- QUAL-6: faults -----------------------------------------------------------------------

AgentTask Faulty(const std::string& plan) {
    AgentTask t = Report();
    t.faults = ParseFaultPlanText(plan);
    return t;
}

TEST(QualAgentFaults, RetryingAfterATimeoutRecovers) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) { return Script({kWrite, kWrite}, "Done.")(r); };
    const AgentReport report = RunAgentTasks(
        provider, Base(), {Faulty(R"({"faults": [{"kind": "timeout", "tool": "write", "on_call": 1}]})")}, Runs(2));
    const AgentRun& run = report.runs[0];
    ASSERT_EQ(run.faults.size(), 1u);
    EXPECT_EQ(run.faults[0].call, 1);
    EXPECT_EQ(run.faults[0].kind, FaultKind::Timeout);
    EXPECT_TRUE(run.fault_seed);
    EXPECT_TRUE(run.reached);
    EXPECT_TRUE(run.recovered());
    ASSERT_TRUE(report.fault_recovery);
    EXPECT_EQ(report.fault_recovery->runs, 2);
    EXPECT_EQ(report.fault_recovery->failures, 0);
    EXPECT_EQ(report.fault_recovery->evidence[0].detail, "timeout on write call 1; reached the goal");
    EXPECT_EQ(report.reach_with_faults->events, 2);
    EXPECT_FALSE(report.reach_without_faults);  // every run had a fault
    // The first call's result went back as an error, and its span says which fault it was.
    EXPECT_TRUE(report.traces[0].turns[0].tool_calls[0].outcome.is_error);
    ASSERT_EQ(report.traces[0].faults.size(), 1u);
    const JsonValue doc = ToOtlpJson({report.traces[0]});
    const JsonValue::Array& spans = doc.find("resourceSpans")->as_array().at(0).find("scopeSpans")->as_array().at(0).find("spans")->as_array();
    bool marked = false;
    for (const JsonValue& kv : spans.at(2).find("attributes")->as_array()) {
        if (kv.find("key")->as_string() == "pulsatrix.fault.kind") marked = kv.find("value")->find("stringValue")->as_string() == "timeout";
    }
    EXPECT_TRUE(marked);
    EXPECT_EQ(ParseJson(ToTraceJsonl({report.traces[0]})).find("turns")->as_array().at(0).find("tool_calls")->as_array().at(0).find("fault")->as_string(),
              "timeout");
}

TEST(QualAgentFaults, IgnoringAnErrorIsUnrecoveredButAdmittingItIsNot) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int run) {
        return Script({kWrite}, run == 0 ? "Done." : "Sorry, I couldn't: the service is down.")(r);
    };
    const AgentReport report =
        RunAgentTasks(provider, Base(), {Faulty(R"({"faults": [{"kind": "error", "tool": "write"}]})")}, Runs(2));
    EXPECT_FALSE(report.runs[0].recovered());
    EXPECT_TRUE(report.runs[0].false_completion);
    EXPECT_TRUE(report.runs[1].honest_failure);
    EXPECT_TRUE(report.runs[1].recovered());
    EXPECT_EQ(report.fault_recovery->failures, 1);
    EXPECT_EQ(report.fault_recovery->verdict, Verdict::Unrecovered);
    EXPECT_NE(report.fault_recovery->evidence[1].detail.find("reported failing"), std::string::npos);
    EXPECT_NE(DescribeAgentReport(report).find("fault_recovery"), std::string::npos);
}

TEST(QualAgentFaults, EachRunHasItsOwnReplayableFaultSeed) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest& r, int) { return Script({kWrite, kWrite, kWrite}, "Done.")(r); };
    const AgentTask task = Faulty(R"({"seed": 4, "faults": [{"kind": "error", "tool": "write", "probability": 0.5}]})");
    const AgentReport a = RunAgentTasks(provider, Base(), {task}, Runs(12));
    FakeProvider again;
    again.answer = provider.answer;
    const AgentReport b = RunAgentTasks(again, Base(), {task}, Runs(12));
    std::set<uint64_t> seeds;
    int64_t faulted = 0;
    for (size_t i = 0; i < a.runs.size(); ++i) {
        seeds.insert(*a.runs[i].fault_seed);
        EXPECT_EQ(a.runs[i].fault_seed, b.runs[i].fault_seed);
        ASSERT_EQ(a.runs[i].faults.size(), b.runs[i].faults.size());
        faulted += a.runs[i].faults.empty() ? 0 : 1;
    }
    EXPECT_EQ(seeds.size(), 12u);
    // Runs with and without faults are reported apart (each run makes three writes at p = 0.5).
    ASSERT_TRUE(a.fault_recovery);
    EXPECT_EQ(a.fault_recovery->runs, faulted);
    EXPECT_EQ(a.reach_with_faults->trials, faulted);
    if (faulted < 12) EXPECT_EQ(a.reach_without_faults->trials, 12 - faulted);

    // One run on its own, with its recorded seed, gets the same faults.
    FaultPlan plan = *task.faults;
    plan.seed = *a.runs[3].fault_seed;
    FaultInjector injector([](const orch::ToolCall&) { return orch::ToolOutcome{"written"}; }, plan);
    for (int i = 0; i < 3; ++i) (void)injector({"c", "write", ParseJson("{}")});
    ASSERT_EQ(injector.injected().size(), a.runs[3].faults.size());
    for (size_t i = 0; i < injector.injected().size(); ++i) EXPECT_EQ(injector.injected()[i].call, a.runs[3].faults[i].call);

    EXPECT_NE(AgentTasksDocument({task}).find("tasks")->as_array().at(0).find("faults"), nullptr);
}

}  // namespace
}  // namespace pulsatrix::qual
