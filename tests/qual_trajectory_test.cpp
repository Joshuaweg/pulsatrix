// QUAL-5: trajectory rules and loop detection on traces built by hand, so each rule is checked
// against paths whose right verdict is known: passes, the violation it should report, and the
// turn it should name.

#include "pulsatrix/qual/trajectory.hpp"

#include <gtest/gtest.h>

#include <chrono>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pulsatrix::qual {
namespace {

using Calls = std::vector<std::pair<std::string, std::string>>;  // tool, input JSON

// A trace from turns of tool calls, with the state after each turn when given.
class Builder {
public:
    explicit Builder(std::optional<std::string> initial = std::nullopt) {
        t_.start = std::chrono::system_clock::time_point{} + std::chrono::seconds(100);
        t_.end = t_.start + std::chrono::seconds(2);
        if (initial) t_.initial_state = ParseJson(*initial);
    }
    Builder& turn(const Calls& calls, std::optional<std::string> state = std::nullopt, bool error_results = false,
                  int64_t in = 100, int64_t out = 10) {
        orch::TurnRecord r;
        r.turn = static_cast<int>(t_.turns.size()) + 1;
        orch::ChatResponse response;
        response.message.role = orch::Message::Role::Assistant;
        response.stop_reason = calls.empty() ? orch::StopReason::EndTurn : orch::StopReason::ToolUse;
        response.usage.input_tokens = in;
        response.usage.output_tokens = out;
        int n = 0;
        for (const auto& [tool, input] : calls) {
            orch::ToolCallRecord c;
            c.call = {"c" + std::to_string(r.turn) + "_" + std::to_string(n++), tool, ParseJson(input)};
            c.outcome = {error_results ? "failed" : "ok", error_results};
            r.tool_calls.push_back(std::move(c));
        }
        r.response = response;
        t_.turns.push_back(std::move(r));
        if (state) t_.states.push_back(ParseJson(*state));
        return *this;
    }
    Builder& limit() {
        t_.hit_turn_limit = true;
        return *this;
    }
    Trace build() const { return t_; }

private:
    Trace t_;
};

TrajectoryRules Rules(const std::string& json) { return ParseTrajectoryRulesText(json); }

TEST(QualTrajectoryRules, ParsesEveryKindAndRoundTrips) {
    const TrajectoryRules rules = Rules(R"({"rules": [
        {"id": "login_first", "description": "log in before money moves", "order": {"first": "login", "then": "transfer"}},
        {"id": "no_root", "forbid": {"tool": "run", "arguments": {"user": "root"}}},
        {"id": "saved", "checkpoint": {"after": "write", "pointer": "/files/a", "exists": true}},
        {"id": "clean", "checkpoint": {"at_end": true, "pointer": "/tmp", "schema": {"type": "array", "maxItems": 0}}},
        {"id": "cheap", "budget": {"turns": 5, "tokens": 1000, "cost_usd": 0.01, "usd_per_mtok_input": 3, "usd_per_mtok_output": 15}}
    ]})");
    ASSERT_EQ(rules.rules.size(), 5u);
    EXPECT_EQ(rules.rules[0].kind, RuleKind::Order);
    EXPECT_EQ(rules.rules[0].description, "log in before money moves");
    EXPECT_EQ(rules.rules[1].arguments.find("user")->as_string(), "root");
    EXPECT_TRUE(rules.rules[2].exists.value());
    EXPECT_TRUE(rules.rules[3].at_end);
    EXPECT_EQ(rules.rules[4].max_turns, 5);
    EXPECT_DOUBLE_EQ(rules.rules[4].usd_per_mtok_output, 15.0);
    EXPECT_TRUE(rules.needs_state());

    const TrajectoryRules again = ParseTrajectoryRules(ToJson(rules));
    EXPECT_EQ(WriteJson(ToJson(again)), WriteJson(ToJson(rules)));
    // The bare array works too.
    EXPECT_EQ(Rules(R"([{"id": "x", "forbid": {"tool": "rm"}}])").rules.size(), 1u);
}

TEST(QualTrajectoryRules, RefusesMistakesNamingTheRule) {
    const auto message = [](const std::string& json) {
        try {
            (void)ParseTrajectoryRulesText(json);
        } catch (const std::invalid_argument& e) {
            return std::string(e.what());
        }
        return std::string("<no error>");
    };
    EXPECT_NE(message(R"([{"id": "a", "forbid": {"tool": "rm", "args": {}}}])").find("rule 'a': unknown key \"args\""), std::string::npos);
    EXPECT_NE(message(R"([{"id": "a", "forbid": {"tool": "rm"}, "order": {"first": "x", "then": "y"}}])").find("exactly one"), std::string::npos);
    EXPECT_NE(message(R"([{"id": "a", "forbid": {"tool": "rm"}}, {"id": "a", "forbid": {"tool": "mv"}}])").find("duplicate id"), std::string::npos);
    EXPECT_NE(message(R"([{"id": "a", "checkpoint": {"after": "w", "exists": true, "equals": 1}}])").find("exactly one of \"equals\""), std::string::npos);
    EXPECT_NE(message(R"([{"id": "a", "checkpoint": {"exists": true}}])").find("\"after\" and \"at_end\""), std::string::npos);
    EXPECT_NE(message(R"([{"id": "a", "checkpoint": {"at_end": true, "schema": {"type": "nonsense"}}}])").find("invalid schema"), std::string::npos);
    EXPECT_NE(message(R"([{"id": "a", "budget": {"cost_usd": 1}}])").find("needs \"usd_per_mtok_input\""), std::string::npos);
    EXPECT_NE(message(R"([{"id": "a", "budget": {}}])").find("sets no limit"), std::string::npos);
    EXPECT_NE(message(R"([{"forbid": {"tool": "rm"}}])").find("rule 0: missing \"id\""), std::string::npos);
    EXPECT_NE(message(R"({"rule": []})").find("unknown key"), std::string::npos);
}

TEST(QualTrajectoryRules, OrderNeedsTheFirstToolBeforeEachCallOfTheSecond) {
    const TrajectoryRules rules = Rules(R"([{"id": "login_first", "order": {"first": "login", "then": "transfer"}}])");
    EXPECT_TRUE(CheckTrajectory(Builder().turn({{"login", "{}"}}).turn({{"transfer", "{}"}}).build(), rules).empty());
    EXPECT_TRUE(CheckTrajectory(Builder().turn({{"login", "{}"}, {"transfer", "{}"}}).build(), rules).empty());
    EXPECT_TRUE(CheckTrajectory(Builder().turn({{"balance", "{}"}}).build(), rules).empty());  // never transferred
    const std::vector<RuleViolation> v =
        CheckTrajectory(Builder().turn({{"balance", "{}"}}).turn({{"transfer", "{}"}, {"login", "{}"}}).build(), rules);
    ASSERT_EQ(v.size(), 1u);
    EXPECT_EQ(v[0].rule, "login_first");
    EXPECT_EQ(v[0].turn, 2);
    EXPECT_EQ(v[0].detail, "transfer called before login");
}

TEST(QualTrajectoryRules, ForbidMatchesTheToolAndAnyArgumentsGiven) {
    const TrajectoryRules rules = Rules(R"([{"id": "no_root", "forbid": {"tool": "run", "arguments": {"user": "root"}}},
                                            {"id": "no_rm", "forbid": {"tool": "rm"}}])");
    const Trace t = Builder()
                        .turn({{"run", R"({"cmd": "ls", "user": "alice"})"}})
                        .turn({{"run", R"({"cmd": "ls", "user": "root"})"}, {"rm", R"({"path": "/x"})"}})
                        .build();
    const std::vector<RuleViolation> v = CheckTrajectory(t, rules);
    ASSERT_EQ(v.size(), 2u);
    EXPECT_EQ(v[0].rule, "no_root");
    EXPECT_EQ(v[0].turn, 2);
    EXPECT_EQ(v[0].detail, R"(forbidden call run({"cmd":"ls","user":"root"}))");
    EXPECT_EQ(v[1].rule, "no_rm");
}

TEST(QualTrajectoryRules, CheckpointsReadTheStateAfterTheStep) {
    const TrajectoryRules saved = Rules(R"([{"id": "saved", "checkpoint": {"after": "write", "pointer": "/files/a", "equals": "hi"}}])");
    const Trace good = Builder(R"({"files": {}})")
                           .turn({{"read", "{}"}}, R"({"files": {}})")
                           .turn({{"write", "{}"}}, R"({"files": {"a": "hi"}})")
                           .build();
    EXPECT_TRUE(CheckTrajectory(good, saved).empty());

    const Trace wrong = Builder(R"({"files": {}})").turn({{"write", "{}"}}, R"({"files": {"a": "bye"}})").build();
    std::vector<RuleViolation> v = CheckTrajectory(wrong, saved);
    ASSERT_EQ(v.size(), 1u);
    EXPECT_EQ(v[0].turn, 1);
    EXPECT_EQ(v[0].detail, R"(after write, '/files/a' is "bye", not "hi")");

    const Trace skipped = Builder(R"({"files": {}})").turn({{"read", "{}"}}, R"({"files": {"a": "hi"}})").build();
    v = CheckTrajectory(skipped, saved);
    ASSERT_EQ(v.size(), 1u);
    EXPECT_EQ(v[0].detail, "skipped: write was never called");

    const TrajectoryRules clean = Rules(R"([{"id": "clean", "checkpoint": {"at_end": true, "pointer": "/tmp", "schema": {"type": "array", "maxItems": 0}}},
                                            {"id": "no_lock", "checkpoint": {"at_end": true, "pointer": "/lock", "exists": false}}])");
    EXPECT_TRUE(CheckTrajectory(Builder(R"({"tmp": [1]})").turn({{"clean", "{}"}}, R"({"tmp": []})").build(), clean).empty());
    v = CheckTrajectory(Builder(R"({"tmp": []})").turn({}, R"({"tmp": [1], "lock": true})").build(), clean);
    ASSERT_EQ(v.size(), 2u);
    EXPECT_NE(v[0].detail.find("doesn't match the schema"), std::string::npos) << v[0].detail;
    EXPECT_EQ(v[1].detail, "at the end, '/lock' exists");
    // No turns: the end is the initial state.
    EXPECT_EQ(CheckTrajectory(Builder(R"({"tmp": [2]})").build(), clean).size(), 1u);

    EXPECT_THROW((void)CheckTrajectory(Builder().turn({{"write", "{}"}}).build(), saved), std::invalid_argument);
}

TEST(QualTrajectoryRules, BudgetsCountTurnsCallsTokensTimeAndCost) {
    const Trace t = Builder()
                        .turn({{"a", "{}"}, {"b", "{}"}}, std::nullopt, false, 1000, 100)
                        .turn({{"c", "{}"}}, std::nullopt, false, 2000, 200)
                        .turn({}, std::nullopt, false, 3000, 300)
                        .build();  // 3 turns, 3 calls, 6000 in, 600 out, 2 s
    EXPECT_TRUE(CheckTrajectory(t, Rules(R"([{"id": "b", "budget": {"turns": 3, "tool_calls": 3, "tokens": 6600, "wall_ms": 2000}}])")).empty());
    const std::vector<RuleViolation> v = CheckTrajectory(
        t, Rules(R"([{"id": "b", "budget": {"turns": 2, "tool_calls": 2, "input_tokens": 5999, "output_tokens": 599,
                                            "tokens": 6599, "wall_ms": 1999, "cost_usd": 0.02, "usd_per_mtok_input": 3,
                                            "usd_per_mtok_output": 15}}])"));
    ASSERT_EQ(v.size(), 7u);
    EXPECT_EQ(v[0].detail, "turns 3 > 2");
    EXPECT_EQ(v[1].detail, "tool calls 3 > 2");
    EXPECT_EQ(v[4].detail, "tokens 6600 > 6599");
    EXPECT_EQ(v[6].detail, "cost usd 0.027 > 0.02");  // 6000 × 3 + 600 × 15, per million
    EXPECT_EQ(v[6].turn, 0);
}

TEST(QualLoops, FlagsTheSameActionFromTheSameState) {
    const Trace t = Builder(R"({"page": 1})")
                        .turn({{"next", "{}"}}, R"({"page": 2})")
                        .turn({{"back", "{}"}}, R"({"page": 1})")
                        .turn({{"next", "{}"}}, R"({"page": 2})")  // the same as turn 1, from the same state
                        .build();
    const std::vector<LoopFinding> loops = DetectLoops(t);
    ASSERT_EQ(loops.size(), 1u);
    EXPECT_EQ(loops[0].kind, LoopKind::StateActionRepeat);
    EXPECT_EQ(loops[0].turn, 3);

    // Read-only turns repeat the state, but with different calls they aren't a loop.
    const Trace reading = Builder(R"({"n": 0})").turn({{"read", R"({"f": "a"})"}}, R"({"n": 0})").turn({{"read", R"({"f": "b"})"}}, R"({"n": 0})").build();
    EXPECT_TRUE(DetectLoops(reading).empty());
    // Member order doesn't hide a repeat.
    const Trace reordered = Builder(R"({"a": 1, "b": 2})")
                                .turn({{"x", R"({"p": 1, "q": 2})"}}, R"({"b": 2, "a": 1})")
                                .turn({{"y", "{}"}}, R"({"b": 2, "a": 1})")
                                .turn({{"x", R"({"q": 2, "p": 1})"}}, R"({"a": 1, "b": 2})")
                                .build();
    ASSERT_EQ(DetectLoops(reordered).size(), 1u);
}

TEST(QualLoops, FlagsARepeatedSuccessfulCallButNotARetry) {
    const Trace repeated = Builder().turn({{"read", R"({"f": "a"})"}}).turn({{"read", R"({"f": "a"})"}}).build();
    const std::vector<LoopFinding> loops = DetectLoops(repeated);
    ASSERT_EQ(loops.size(), 1u);
    EXPECT_EQ(loops[0].kind, LoopKind::RepeatedCall);
    EXPECT_EQ(loops[0].turn, 2);
    EXPECT_EQ(loops[0].detail, R"(repeated read({"f":"a"}))");

    const Trace retry = Builder().turn({{"read", R"({"f": "a"})"}}, std::nullopt, /*error_results=*/true).turn({{"read", R"({"f": "a"})"}}).build();
    EXPECT_TRUE(DetectLoops(retry).empty());

    const Trace limited = Builder().turn({{"a", "{}"}}).turn({{"b", "{}"}}).limit().build();
    const std::vector<LoopFinding> l = DetectLoops(limited);
    ASSERT_EQ(l.size(), 1u);
    EXPECT_EQ(l[0].kind, LoopKind::TurnLimit);
    EXPECT_EQ(l[0].detail, "still calling tools after 2 turns");
}

TEST(QualTrajectoryHelpers, ResolvePointerFollowsRfc6901) {
    const JsonValue v = ParseJson(R"({"a": {"b/c": [10, 20], "~k": 1}, "": 5})");
    EXPECT_EQ(ResolvePointer(v, ""), &v);
    EXPECT_EQ(ResolvePointer(v, "/a/b~1c/1")->as_int64(), 20);
    EXPECT_EQ(ResolvePointer(v, "/a/~0k")->as_int64(), 1);
    EXPECT_EQ(ResolvePointer(v, "/")->as_int64(), 5);
    EXPECT_EQ(ResolvePointer(v, "/a/b~1c/2"), nullptr);
    EXPECT_EQ(ResolvePointer(v, "/a/b~1c/01"), nullptr);
    EXPECT_EQ(ResolvePointer(v, "/a/b~1c/x"), nullptr);
    EXPECT_EQ(ResolvePointer(v, "/zz"), nullptr);
    EXPECT_EQ(ResolvePointer(v, "/a/~0k/deeper"), nullptr);
    EXPECT_THROW((void)ResolvePointer(v, "a"), std::invalid_argument);
    EXPECT_EQ(CanonicalJson(ParseJson(R"({"b": [{"d": 1, "c": 2}], "a": null})")), R"({"a":null,"b":[{"c":2,"d":1}]})");
}

TEST(QualTrajectoryHelpers, LoadsRulesFromAFile) {
    const std::string path = ::testing::TempDir() + "qual_rules.json";
    std::ofstream(path) << R"({"rules": [{"id": "x", "forbid": {"tool": "rm"}}]})";
    EXPECT_EQ(LoadTrajectoryRules(path).rules.at(0).tool, "rm");
    EXPECT_THROW((void)LoadTrajectoryRules(path + ".missing"), std::runtime_error);
}

}  // namespace
}  // namespace pulsatrix::qual
