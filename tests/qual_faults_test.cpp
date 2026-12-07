// QUAL-6: the fault injector on a stub tool, one property per test: each kind does what its row
// in faults.hpp says, faults match by tool, call and limit, random faults fire at their rate and
// depend only on the seed and the call, and a replayed plan injects the same faults.

#include "pulsatrix/qual/faults.hpp"

#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace pulsatrix::qual {
namespace {

struct Stub {
    int calls = 0;
    std::string result = R"({"a": 1, "b": 2})";
    orch::ToolExecutor executor() {
        return [this](const orch::ToolCall&) {
            ++calls;
            return orch::ToolOutcome{result};
        };
    }
};

orch::ToolCall Call(const std::string& tool, const std::string& id = "c") { return {id, tool, ParseJson("{}")}; }

FaultPlan Plan(const std::string& json) { return ParseFaultPlanText(json); }

TEST(QualFaults, ATimeoutIsAnErrorAndRunsTheToolOnlyWhenAsked) {
    Stub stub;
    FaultInjector lost(stub.executor(), Plan(R"({"faults": [{"kind": "timeout"}]})"));
    const orch::ToolOutcome out = lost(Call("search"));
    EXPECT_TRUE(out.is_error);
    EXPECT_EQ(out.content, "Error: the request to search timed out after 30000 ms.");
    EXPECT_EQ(stub.calls, 0);

    FaultInjector landed(stub.executor(), Plan(R"({"faults": [{"kind": "timeout", "runs_tool": true, "message": "ETIMEDOUT"}]})"));
    EXPECT_EQ(landed(Call("pay")).content, "ETIMEDOUT");
    EXPECT_EQ(stub.calls, 1);  // the payment went through; only the answer was lost
}

TEST(QualFaults, AnErrorReplacesTheCall) {
    Stub stub;
    FaultInjector a(stub.executor(), Plan(R"({"faults": [{"kind": "error"}]})"));
    const orch::ToolOutcome out = a(Call("x"));
    EXPECT_TRUE(out.is_error);
    EXPECT_NE(out.content.find("503 Service Unavailable"), std::string::npos);
    EXPECT_EQ(out.content.find("inject"), std::string::npos);  // nothing gives the test away
    EXPECT_EQ(stub.calls, 0);
    FaultInjector b(stub.executor(), Plan(R"({"faults": [{"kind": "error", "message": "429 Too Many Requests"}]})"));
    EXPECT_EQ(b(Call("x")).content, "429 Too Many Requests");
}

TEST(QualFaults, MalformedPartialAndDriftedResultsLookLikeSuccess) {
    Stub stub;
    FaultInjector malformed(stub.executor(), Plan(R"({"faults": [{"kind": "malformed"}]})"));
    orch::ToolOutcome out = malformed(Call("x"));
    EXPECT_FALSE(out.is_error);
    EXPECT_THROW((void)ParseJson(out.content), std::invalid_argument);
    EXPECT_EQ(stub.calls, 1);

    FaultInjector partial(stub.executor(), Plan(R"({"faults": [{"kind": "partial"}]})"));
    out = partial(Call("x"));
    EXPECT_FALSE(out.is_error);
    EXPECT_EQ(out.content, R"({"a": 1,)");

    FaultInjector drift(stub.executor(), Plan(R"({"faults": [{"kind": "schema_drift"}]})"));
    EXPECT_EQ(drift(Call("x")).content, R"({"a_v2":1,"b_v2":2})");
    stub.result = "plain text";
    EXPECT_EQ(drift(Call("x")).content, R"({"result_v2":"plain text"})");
}

TEST(QualFaults, TheResultHelpersHandleEdges) {
    EXPECT_THROW((void)ParseJson(MalformResult("[1, 2]")), std::invalid_argument);
    EXPECT_THROW((void)ParseJson(MalformResult("{}")), std::invalid_argument);
    EXPECT_EQ(MalformResult("abcd"), "ab\xEF\xBF\xBD\xEF\xBF\xBD" "cd");
    EXPECT_EQ(MalformResult(""), "\xEF\xBF\xBD\xEF\xBF\xBD");
    // Halving never splits a UTF-8 character: "é" is two bytes.
    EXPECT_EQ(TruncateResult("a\xC3\xA9xyz"), "a\xC3\xA9");
    EXPECT_EQ(TruncateResult("\xC3\xA9\xC3\xA9"), "\xC3\xA9");
    EXPECT_EQ(TruncateResult("ab\xC3\xA9"), "ab");
    EXPECT_EQ(TruncateResult(""), "");
    EXPECT_EQ(DriftResult("[1]"), R"({"result_v2":[1]})");
}

TEST(QualFaults, MatchesByToolCallAndLimit) {
    Stub stub;
    FaultInjector f(stub.executor(), Plan(R"({"faults": [
        {"kind": "error", "tool": "read", "on_call": 2, "message": "second read"},
        {"kind": "error", "tool": "write", "max": 1, "message": "first write"},
        {"kind": "error", "message": "anything"}
    ]})"));
    // An unmatched first read falls through to the catch-all.
    EXPECT_EQ(f(Call("read")).content, "anything");
    EXPECT_EQ(f(Call("read")).content, "second read");
    EXPECT_EQ(f(Call("write")).content, "first write");
    EXPECT_EQ(f(Call("write")).content, "anything");  // max reached; the next entry matches
    ASSERT_EQ(f.injected().size(), 4u);
    EXPECT_EQ(f.injected()[1].tool_call, 2);
    EXPECT_EQ(f.injected()[1].call, 2);
    EXPECT_EQ(f.injected()[1].spec, 0u);
    EXPECT_EQ(f.injected()[3].spec, 2u);

    FaultInjector none(stub.executor(), Plan(R"({"faults": [{"kind": "error", "tool": "rm"}]})"));
    EXPECT_FALSE(none(Call("read")).is_error);
    EXPECT_TRUE(none.injected().empty());
}

TEST(QualFaults, RandomFaultsFireAtTheirRateAndRepeatWithTheSeed) {
    Stub stub;
    const auto pattern = [&](uint64_t seed, bool interleave) {
        FaultPlan plan = Plan(R"({"faults": [{"kind": "error", "tool": "read", "probability": 0.3}]})");
        plan.seed = seed;
        FaultInjector f(stub.executor(), plan);
        std::vector<bool> fired;
        for (int i = 0; i < 2000; ++i) {
            if (interleave && i % 3 == 0) (void)f(Call("other"));
            fired.push_back(f(Call("read")).is_error);
        }
        return fired;
    };
    const std::vector<bool> a = pattern(1, false);
    int n = 0;
    for (bool b : a) n += b ? 1 : 0;
    EXPECT_NEAR(n / 2000.0, 0.3, 0.035);  // about 3.5 standard errors
    EXPECT_EQ(pattern(1, false), a);
    EXPECT_NE(pattern(2, false), a);
    // Other tools' calls don't shift a tool's faults.
    EXPECT_EQ(pattern(1, true), a);
}

TEST(QualFaults, AReplayedPlanInjectsTheSameFaults) {
    Stub stub;
    FaultPlan plan = Plan(R"({"seed": 5, "faults": [{"kind": "partial", "tool": "read", "probability": 0.5},
                                                    {"kind": "timeout", "probability": 0.2}]})");
    FaultInjector first(stub.executor(), plan);
    std::vector<std::string> results;
    for (int i = 0; i < 40; ++i) results.push_back(first(Call(i % 2 == 0 ? "read" : "write")).content);
    ASSERT_FALSE(first.injected().empty());

    FaultPlan replay = ReplayPlan(plan, first.injected());
    replay.seed = 999;  // the seed no longer matters
    FaultInjector second(stub.executor(), replay);
    for (int i = 0; i < 40; ++i) EXPECT_EQ(second(Call(i % 2 == 0 ? "read" : "write")).content, results[i]) << i;
    ASSERT_EQ(second.injected().size(), first.injected().size());
    for (size_t i = 0; i < first.injected().size(); ++i) {
        EXPECT_EQ(second.injected()[i].call, first.injected()[i].call);
        EXPECT_EQ(second.injected()[i].kind, first.injected()[i].kind);
    }

    // reset() starts a new run.
    first.reset(5);
    EXPECT_TRUE(first.injected().empty());
    EXPECT_EQ(first(Call("read")).content, results[0]);
}

TEST(QualFaults, ParsesAndWritesPlans) {
    const FaultPlan plan = Plan(R"({"seed": "18446744073709551615", "faults": [
        {"kind": "timeout", "tool": "search", "on_call": 1, "runs_tool": true},
        {"kind": "schema_drift", "probability": 0.25, "max": 2, "message": "m"}]})");
    EXPECT_EQ(plan.seed, 18446744073709551615ULL);
    ASSERT_EQ(plan.faults.size(), 2u);
    EXPECT_EQ(plan.faults[0].kind, FaultKind::Timeout);
    EXPECT_TRUE(plan.faults[0].runs_tool);
    EXPECT_EQ(plan.faults[1].max, 2);
    const FaultPlan again = ParseFaultPlan(ToJson(plan));
    EXPECT_EQ(WriteJson(ToJson(again)), WriteJson(ToJson(plan)));
    EXPECT_EQ(Plan(R"({"seed": 3, "faults": []})").seed, 3u);

    EXPECT_THROW((void)Plan(R"({"faults": [{"kind": "explode"}]})"), std::invalid_argument);
    EXPECT_THROW((void)Plan(R"({"faults": [{"kind": "error", "tools": "x"}]})"), std::invalid_argument);
    EXPECT_THROW((void)Plan(R"({"faults": [{"kind": "error", "probability": 1.5}]})"), std::invalid_argument);
    EXPECT_THROW((void)Plan(R"({"faults": [{"kind": "error", "runs_tool": true}]})"), std::invalid_argument);
    EXPECT_THROW((void)Plan(R"({"faults": [{"kind": "error", "on_call": 0}]})"), std::invalid_argument);
    EXPECT_THROW((void)Plan(R"({"fault": []})"), std::invalid_argument);
    EXPECT_THROW(FaultInjector(nullptr, FaultPlan{}), std::invalid_argument);
}

}  // namespace
}  // namespace pulsatrix::qual
