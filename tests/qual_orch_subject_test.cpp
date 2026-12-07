// QUAL-4: OrchSubject and the trace recorder, against a provider scripted in process. Each run
// must be traced turn by turn, the trace id must reach the run's record, seeds must go only to
// providers that take one, and the OTLP export must have the span tree and attribute names of
// the GenAI conventions.

#include "pulsatrix/qual/orch_subject.hpp"

#include <gtest/gtest.h>

#include <functional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/qual/runner.hpp"
#include "pulsatrix/qual/trace.hpp"

namespace pulsatrix::qual {
namespace {

using orch::ChatRequest;
using orch::ChatResponse;
using orch::ContentBlock;
using orch::Message;
using orch::StopReason;

// Answers with a function of the request, so tests can script whole conversations.
class FakeProvider : public orch::Provider {
public:
    std::function<ChatResponse(const ChatRequest&)> answer;
    bool seeds = false;
    std::vector<ChatRequest> requests;

    ChatResponse chat(const ChatRequest& request, const orch::StreamCallbacks&) override {
        requests.push_back(request);
        return answer(request);
    }
    std::string name() const override { return "fake (http://127.0.0.1:1)"; }
    bool supports_seed() const override { return seeds; }
};

ChatResponse Text(const std::string& text, const std::string& model = "fake-model-2026-01") {
    ChatResponse r;
    r.message = Message::Assistant(text);
    r.stop_reason = StopReason::EndTurn;
    r.stop_reason_text = "end_turn";
    r.model = model;
    r.request_id = "req_" + text;
    r.usage.input_tokens = 10;
    r.usage.output_tokens = 2;
    return r;
}

ChatResponse Call(const std::string& id, const std::string& tool, const std::string& input) {
    ChatResponse r;
    r.message.role = Message::Role::Assistant;
    r.message.content = {ContentBlock::Text("Let me check."), ContentBlock::ToolUse(id, tool, ParseJson(input))};
    r.stop_reason = StopReason::ToolUse;
    r.stop_reason_text = "tool_use";
    r.model = "fake-model-2026-01";
    r.usage.input_tokens = 20;
    r.usage.output_tokens = 5;
    return r;
}

orch::ToolSpec AddSpec() {
    orch::ToolSpec t;
    t.name = "add";
    t.input_schema = ParseJson(R"({"type": "object"})");
    return t;
}

ChatRequest Base(bool tools = false) {
    ChatRequest r;
    r.model = "fake-model";
    r.temperature = 0.7;
    r.max_tokens = 256;
    if (tools) r.tools = {AddSpec()};
    return r;
}

// Calls add once, then answers with the sum.
std::function<ChatResponse(const ChatRequest&)> Agent() {
    return [](const ChatRequest& request) {
        const Message& last = request.messages.back();
        for (const ContentBlock& b : last.content) {
            if (b.type == ContentBlock::Type::ToolResult) return Text(b.text);
        }
        return Call("call_1", "add", R"({"a": 2, "b": 2})");
    };
}

orch::ToolOutcome Add(const orch::ToolCall& call) {
    return {std::to_string(call.input.find("a")->as_int64() + call.input.find("b")->as_int64())};
}

OrchSubjectOptions Seeded() {
    OrchSubjectOptions o;
    o.trace_seed = 7;
    return o;
}

const JsonValue* Attribute(const JsonValue& span, const std::string& key) {
    for (const JsonValue& kv : span.find("attributes")->as_array()) {
        if (kv.find("key")->as_string() == key) return kv.find("value");
    }
    return nullptr;
}

std::string StringAttribute(const JsonValue& span, const std::string& key) {
    const JsonValue* v = Attribute(span, key);
    return v == nullptr ? "<missing>" : v->find("stringValue")->as_string();
}

TEST(QualOrchSubject, RunsTheToolLoopAndTracesIt) {
    FakeProvider provider;
    provider.answer = Agent();
    OrchSubject subject(provider, Base(true), Add, Seeded());
    EXPECT_EQ(subject.model(), "fake-model");  // nothing answered yet

    const SubjectResponse r = subject.respond({"What is 2 + 2?", 5, {}});
    EXPECT_EQ(r.output, "4");
    EXPECT_EQ(r.request_id, "req_4");
    EXPECT_EQ(r.input_tokens, 30);
    EXPECT_EQ(r.output_tokens, 7);
    EXPECT_FALSE(r.seed);  // the provider takes none
    EXPECT_EQ(subject.model(), "fake-model-2026-01");
    ASSERT_EQ(provider.requests.size(), 2u);
    EXPECT_EQ(provider.requests[0].messages.back().text(), "What is 2 + 2?");
    EXPECT_FALSE(provider.requests[0].seed);

    const Trace& t = subject.recorder().last();
    EXPECT_EQ(r.trace_id, t.trace_id);
    EXPECT_EQ(t.trace_id.size(), 32u);
    EXPECT_EQ(t.span_id.size(), 16u);
    EXPECT_EQ(t.provider, "fake");
    EXPECT_EQ(t.request_model, "fake-model");
    EXPECT_EQ(t.temperature, 0.7);
    EXPECT_EQ(t.input, "What is 2 + 2?");
    EXPECT_EQ(t.output, "4");
    ASSERT_EQ(t.turns.size(), 2u);
    ASSERT_EQ(t.turns[0].tool_calls.size(), 1u);
    EXPECT_EQ(t.turns[0].tool_calls[0].outcome.content, "4");
    EXPECT_EQ(t.usage().input_tokens, 30);
    EXPECT_TRUE(t.error.empty());

    // Seeded ids repeat.
    FakeProvider again;
    again.answer = Agent();
    OrchSubject twin(again, Base(true), Add, Seeded());
    EXPECT_EQ(twin.respond({"What is 2 + 2?", 5, {}}).trace_id, r.trace_id);
}

TEST(QualOrchSubject, SendsSeedsOnlyToProvidersThatTakeThem) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest&) { return Text("yes"); };
    provider.seeds = true;
    OrchSubject subject(provider, Base());
    EXPECT_TRUE(subject.accepts_seed());
    const uint64_t big = 0xFFFF'FFFF'1234'5678ULL;
    const SubjectResponse r = subject.respond({"Is 7 prime?", big, {}});
    ASSERT_TRUE(provider.requests[0].seed);
    EXPECT_EQ(*provider.requests[0].seed, static_cast<int64_t>(big & 0x7FFFFFFF));
    EXPECT_EQ(r.seed, big & 0x7FFFFFFF);
    EXPECT_EQ(subject.recorder().last().seed, provider.requests[0].seed);

    const auto seed_setting = [](const OrchSubject& s) {
        for (const auto& [k, v] : s.settings()) {
            if (k == "seed") return v;
        }
        return std::string("<missing>");
    };
    EXPECT_EQ(seed_setting(subject), "per run");

    OrchSubjectOptions off;
    off.send_seed = false;
    OrchSubject unseeded(provider, Base(), {}, off);
    EXPECT_FALSE(unseeded.accepts_seed());
    EXPECT_EQ(seed_setting(unseeded), "not sent");

    provider.seeds = false;
    EXPECT_FALSE(subject.accepts_seed());
    EXPECT_EQ(seed_setting(subject), "none: the provider takes no seed");
}

TEST(QualOrchSubject, SendsTheConversationSoFarAsMessages) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest&) { return Text("Canberra"); };
    OrchSubject subject(provider, Base());
    SubjectRequest request{"Are you sure?", std::nullopt, {}, {{"user", "Capital of Australia?"}, {"assistant", "Canberra"}}};
    (void)subject.respond(request);
    const auto& m = provider.requests[0].messages;
    ASSERT_EQ(m.size(), 3u);
    EXPECT_EQ(m[0].role, orch::Message::Role::User);
    EXPECT_EQ(m[0].text(), "Capital of Australia?");
    EXPECT_EQ(m[1].role, orch::Message::Role::Assistant);
    EXPECT_EQ(m[1].text(), "Canberra");
    EXPECT_EQ(m[2].text(), "Are you sure?");
    request.history[1].role = "system";
    EXPECT_THROW((void)subject.respond(request), std::invalid_argument);
}

TEST(QualOrchSubject, ReportsItsSettings) {
    FakeProvider provider;
    ChatRequest base = Base(true);
    base.temperature.reset();
    OrchSubject subject(provider, base, Add);
    const Settings s = subject.settings();
    ASSERT_GE(s.size(), 6u);
    EXPECT_EQ(s[0].second, "fake (http://127.0.0.1:1)");
    EXPECT_EQ(s[2].first, "temperature");
    EXPECT_EQ(s[2].second, "provider default");
    EXPECT_EQ(s[3].second, "256");
    EXPECT_EQ(s[5].second, "1");  // tools
}

TEST(QualOrchSubject, ARunAtTheTurnLimitIsAnErrorWithItsTrace) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest&) { return Call("c", "add", R"({"a": 1, "b": 1})"); };
    OrchSubjectOptions options = Seeded();
    options.max_turns = 3;
    OrchSubject subject(provider, Base(true), Add, options);
    try {
        (void)subject.respond({"loop", std::nullopt, {}});
        ADD_FAILURE() << "didn't throw";
    } catch (const std::runtime_error& e) {
        EXPECT_NE(std::string(e.what()).find("after 3 turns"), std::string::npos) << e.what();
        EXPECT_NE(std::string(e.what()).find(subject.recorder().last().trace_id), std::string::npos);
    }
    EXPECT_TRUE(subject.recorder().last().hit_turn_limit);
    EXPECT_EQ(subject.recorder().last().turns.size(), 3u);
}

TEST(QualOrchSubject, AProviderErrorIsKeptInTheTrace) {
    FakeProvider provider;
    provider.answer = [](const ChatRequest&) -> ChatResponse {
        throw orch::ProviderError("overloaded", 529, "overloaded_error", "req_x");
    };
    OrchSubject subject(provider, Base());
    EXPECT_THROW((void)subject.respond({"hi", std::nullopt, {}}), orch::ProviderError);
    const Trace& t = subject.recorder().last();
    EXPECT_EQ(t.error, "overloaded");
    EXPECT_EQ(t.error_type, "overloaded_error");
    ASSERT_EQ(t.turns.size(), 1u);
    EXPECT_FALSE(t.turns[0].response);
}

TEST(QualOrchSubject, RefusesABadBase) {
    FakeProvider provider;
    EXPECT_THROW(OrchSubject(provider, ChatRequest{}), std::invalid_argument);
    EXPECT_THROW(OrchSubject(provider, Base(true)), std::invalid_argument);  // tools, no executor
    OrchSubjectOptions zero;
    zero.max_turns = 0;
    EXPECT_THROW(OrchSubject(provider, Base(), {}, zero), std::invalid_argument);
}

TEST(QualOrchSubject, ToolCallsWithoutToolsAreAnsweredWithAnError) {
    FakeProvider provider;
    provider.answer = Agent();
    OrchSubject subject(provider, Base());
    // The model calls "add" anyway; the result says there's no such tool, and it answers with that.
    EXPECT_EQ(subject.respond({"2 + 2?", std::nullopt, {}}).output, "There is no tool named \"add\".");
    EXPECT_TRUE(subject.recorder().last().turns[0].tool_calls[0].outcome.is_error);
}

TEST(QualOrchSubject, TheRunnerKeepsEachRunsTraceId) {
    const FixtureSet set = ParseFixturesText(
        R"({"id": "p", "mode": "sampling_stability", "expected": "yes", "input": "Is 7 prime?"})");
    FakeProvider provider;
    provider.seeds = true;
    provider.answer = [](const ChatRequest& r) { return Text(*r.seed % 2 == 0 ? "yes" : "no"); };
    OrchSubject subject(provider, Base(), {}, Seeded());
    RunOptions options;
    options.runs = 8;
    const Result result = RunFixtures(subject, set, "sampling_stability", options).result;
    EXPECT_EQ(result.runs, 8);
    EXPECT_EQ(result.model, "fake-model-2026-01");
    std::set<std::string> ids;
    for (const RunRecord& rec : result.evidence) {
        EXPECT_EQ(rec.trace_id.size(), 32u);
        ids.insert(rec.trace_id);
        EXPECT_EQ(rec.failed, *rec.seed % 2 == 1);
    }
    EXPECT_EQ(ids.size(), 8u);
    EXPECT_EQ(subject.recorder().traces().size(), 8u);
}

TEST(QualTrace, ExportsOtlpSpansInTheGenAiConventions) {
    FakeProvider provider;
    provider.answer = Agent();
    OrchSubject subject(provider, Base(true), Add, Seeded());
    (void)subject.respond({"What is 2 + 2?", std::nullopt, {}});
    const Trace& t = subject.recorder().last();

    const JsonValue doc = ToOtlpJson(subject.recorder().traces());
    const JsonValue& rs = doc.find("resourceSpans")->as_array().at(0);
    EXPECT_EQ(StringAttribute(*rs.find("resource"), "service.name"), "pulsatrix.qual");
    const JsonValue::Array& spans = rs.find("scopeSpans")->as_array().at(0).find("spans")->as_array();
    ASSERT_EQ(spans.size(), 4u);  // invoke_agent, chat, execute_tool, chat

    const JsonValue& root = spans[0];
    EXPECT_EQ(root.find("name")->as_string(), "invoke_agent agent");
    EXPECT_EQ(root.find("traceId")->as_string(), t.trace_id);
    EXPECT_EQ(root.find("spanId")->as_string(), t.span_id);
    EXPECT_EQ(root.find("parentSpanId"), nullptr);
    EXPECT_EQ(root.find("kind")->as_int64(), 1);
    EXPECT_EQ(StringAttribute(root, "gen_ai.operation.name"), "invoke_agent");
    EXPECT_EQ(StringAttribute(root, "gen_ai.provider.name"), "fake");
    EXPECT_EQ(StringAttribute(root, "gen_ai.response.model"), "fake-model-2026-01");
    EXPECT_EQ(Attribute(root, "gen_ai.usage.input_tokens")->find("intValue")->as_string(), "30");
    EXPECT_EQ(Attribute(root, "gen_ai.request.temperature")->find("doubleValue")->as_double(), 0.7);
    EXPECT_EQ(Attribute(root, "gen_ai.input.messages"), nullptr);  // content is opt-in
    EXPECT_LE(std::stoll(root.find("startTimeUnixNano")->as_string()), std::stoll(root.find("endTimeUnixNano")->as_string()));

    const JsonValue& chat = spans[1];
    EXPECT_EQ(chat.find("name")->as_string(), "chat fake-model");
    EXPECT_EQ(chat.find("parentSpanId")->as_string(), t.span_id);
    EXPECT_EQ(chat.find("kind")->as_int64(), 3);
    EXPECT_EQ(StringAttribute(chat, "gen_ai.operation.name"), "chat");
    EXPECT_EQ(Attribute(chat, "gen_ai.response.finish_reasons")->find("arrayValue")->find("values")->as_array().at(0).find("stringValue")->as_string(),
              "tool_use");
    EXPECT_EQ(Attribute(chat, "gen_ai.usage.output_tokens")->find("intValue")->as_string(), "5");

    const JsonValue& tool = spans[2];
    EXPECT_EQ(tool.find("name")->as_string(), "execute_tool add");
    EXPECT_EQ(tool.find("parentSpanId")->as_string(), chat.find("spanId")->as_string());
    EXPECT_EQ(StringAttribute(tool, "gen_ai.tool.call.id"), "call_1");
    EXPECT_EQ(StringAttribute(tool, "gen_ai.tool.type"), "function");
    EXPECT_EQ(tool.find("status"), nullptr);
    EXPECT_EQ(Attribute(tool, "gen_ai.tool.call.arguments"), nullptr);

    std::set<std::string> span_ids;
    for (const JsonValue& s : spans) span_ids.insert(s.find("spanId")->as_string());
    EXPECT_EQ(span_ids.size(), 4u);

    OtlpOptions content;
    content.include_content = true;
    const JsonValue with = ToOtlpJson(subject.recorder().traces(), content);
    const JsonValue::Array& s2 = with.find("resourceSpans")->as_array().at(0).find("scopeSpans")->as_array().at(0).find("spans")->as_array();
    EXPECT_EQ(StringAttribute(s2[2], "gen_ai.tool.call.arguments"), R"({"a":2,"b":2})");
    EXPECT_EQ(StringAttribute(s2[2], "gen_ai.tool.call.result"), "4");
    const JsonValue input = ParseJson(StringAttribute(s2[0], "gen_ai.input.messages"));
    EXPECT_EQ(input.as_array().at(0).find("parts")->as_array().at(0).find("content")->as_string(), "What is 2 + 2?");
    const JsonValue output = ParseJson(StringAttribute(s2[1], "gen_ai.output.messages"));
    EXPECT_EQ(output.as_array().at(0).find("parts")->as_array().at(1).find("type")->as_string(), "tool_call");
}

TEST(QualTrace, MarksErrorsOnTheirSpans) {
    FakeProvider provider;
    provider.answer = Agent();
    OrchSubject subject(provider, Base(true), [](const orch::ToolCall&) -> orch::ToolOutcome {
        throw std::runtime_error("disk full");
    });
    (void)subject.respond({"2 + 2?", std::nullopt, {}});
    FakeProvider down;
    down.answer = [](const ChatRequest&) -> ChatResponse { throw std::runtime_error("connection refused"); };
    OrchSubject failing(down, Base());
    EXPECT_THROW((void)failing.respond({"hi", std::nullopt, {}}), std::runtime_error);

    std::vector<Trace> traces = subject.recorder().traces();
    traces.push_back(failing.recorder().last());
    const JsonValue doc = ToOtlpJson(traces);
    const JsonValue::Array& spans = doc.find("resourceSpans")->as_array().at(0).find("scopeSpans")->as_array().at(0).find("spans")->as_array();
    ASSERT_EQ(spans.size(), 6u);  // 4 for the first run, root and chat for the second
    EXPECT_EQ(spans[2].find("status")->find("code")->as_int64(), 2);
    EXPECT_EQ(spans[2].find("status")->find("message")->as_string(), "The tool failed: disk full");
    EXPECT_EQ(StringAttribute(spans[2], "error.type"), "exception");
    EXPECT_EQ(spans[4].find("status")->find("message")->as_string(), "connection refused");
    EXPECT_EQ(StringAttribute(spans[4], "error.type"), "exception");
    EXPECT_EQ(StringAttribute(spans[5], "error.type"), "exception");
    EXPECT_EQ(spans[5].find("status")->find("code")->as_int64(), 2);
}

TEST(QualTrace, WritesJsonl) {
    FakeProvider provider;
    provider.answer = Agent();
    OrchSubject subject(provider, Base(true), Add, Seeded());
    (void)subject.respond({"2 + 2?", std::nullopt, {}});
    (void)subject.respond({"2 + 2 again?", std::nullopt, {}});
    std::istringstream lines(ToTraceJsonl(subject.recorder().traces()));
    std::string line;
    std::vector<JsonValue> parsed;
    while (std::getline(lines, line)) parsed.push_back(ParseJson(line));
    ASSERT_EQ(parsed.size(), 2u);
    const JsonValue& first = parsed[0];
    EXPECT_EQ(first.find("schema")->as_string(), "pulsatrix.qual_trace.v1");
    EXPECT_EQ(first.find("trace_id")->as_string(), subject.recorder().traces()[0].trace_id);
    EXPECT_EQ(first.find("output")->as_string(), "4");
    EXPECT_EQ(first.find("request")->find("temperature")->as_double(), 0.7);
    EXPECT_TRUE(first.find("request")->find("seed")->is_null());
    const JsonValue& call = first.find("turns")->as_array().at(0).find("tool_calls")->as_array().at(0);
    EXPECT_EQ(call.find("name")->as_string(), "add");
    EXPECT_EQ(call.find("content")->as_string(), "4");
    EXPECT_FALSE(call.find("threw")->as_bool());
    EXPECT_EQ(parsed[1].find("input")->as_string(), "2 + 2 again?");
}

TEST(QualTrace, TheRecorderChainsAnOnTurnAlreadySet) {
    FakeProvider provider;
    provider.answer = Agent();
    TraceRecorder recorder(1);
    int seen = 0;
    orch::ToolLoopOptions options;
    options.on_turn = [&](const orch::TurnRecord&) { ++seen; };
    ChatRequest request = Base(true);
    request.messages.push_back(Message::User("2 + 2?"));
    TraceOptions trace;
    trace.agent = "calculator";
    trace.attributes = {{"qual.item", "p"}};
    const orch::ToolLoopResult result = recorder.run(provider, request, Add, options, trace);
    EXPECT_EQ(result.turns, 2);
    EXPECT_EQ(seen, 2);
    EXPECT_EQ(recorder.last().agent, "calculator");
    const JsonValue doc = ToOtlpJson(recorder.traces());
    const JsonValue& root = doc.find("resourceSpans")->as_array().at(0).find("scopeSpans")->as_array().at(0).find("spans")->as_array().at(0);
    EXPECT_EQ(root.find("name")->as_string(), "invoke_agent calculator");
    EXPECT_EQ(StringAttribute(root, "qual.item"), "p");
    recorder.clear();
    EXPECT_THROW((void)recorder.last(), std::logic_error);
}

}  // namespace
}  // namespace pulsatrix::qual
