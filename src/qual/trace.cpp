#include "pulsatrix/qual/trace.hpp"

#include <algorithm>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pulsatrix::qual {

namespace {

using Clock = std::chrono::system_clock;

JsonValue Object() { return JsonValue(JsonValue::Object{}); }
JsonValue Array() { return JsonValue(JsonValue::Array{}); }

int64_t UnixNano(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t.time_since_epoch()).count();
}

double Millis(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// The provider's name before its URL: "anthropic (https://...)" is "anthropic".
std::string ProviderName(const std::string& name) {
    const size_t space = name.find(" (");
    return space == std::string::npos ? name : name.substr(0, space);
}

std::string LastUserText(const orch::ChatRequest& request) {
    for (auto it = request.messages.rbegin(); it != request.messages.rend(); ++it) {
        if (it->role == orch::Message::Role::User) return it->text();
    }
    return "";
}

// ---- OTLP attributes -----------------------------------------------------------------------

JsonValue AnyValue(JsonValue value, const char* kind) {
    JsonValue v = Object();
    v.add(kind, std::move(value));
    return v;
}

class Attributes {
public:
    void str(const std::string& key, const std::string& value) { add(key, AnyValue(value, "stringValue")); }
    // OTLP's JSON encoding writes 64-bit integers as strings.
    void integer(const std::string& key, int64_t value) { add(key, AnyValue(std::to_string(value), "intValue")); }
    void number(const std::string& key, double value) { add(key, AnyValue(value, "doubleValue")); }
    void strings(const std::string& key, const std::vector<std::string>& values) {
        JsonValue array = Object();
        JsonValue list = Array();
        for (const std::string& s : values) list.push_back(AnyValue(s, "stringValue"));
        array.add("values", std::move(list));
        add(key, AnyValue(std::move(array), "arrayValue"));
    }
    JsonValue take() { return std::move(list_); }

private:
    void add(const std::string& key, JsonValue value) {
        JsonValue kv = Object();
        kv.add("key", key);
        kv.add("value", std::move(value));
        list_.push_back(std::move(kv));
    }
    JsonValue list_ = Array();
};

constexpr int kSpanKindInternal = 1;
constexpr int kSpanKindClient = 3;
constexpr int kStatusError = 2;

JsonValue Span(const Trace& t, const std::string& span_id, const std::string& parent, const std::string& name, int kind,
               Clock::time_point start, Clock::time_point end, Attributes attributes, const std::string& error) {
    JsonValue span = Object();
    span.add("traceId", t.trace_id);
    span.add("spanId", span_id);
    if (!parent.empty()) span.add("parentSpanId", parent);
    span.add("name", name);
    span.add("kind", kind);
    span.add("startTimeUnixNano", std::to_string(UnixNano(start)));
    span.add("endTimeUnixNano", std::to_string(UnixNano(end)));
    span.add("attributes", attributes.take());
    if (!error.empty()) {
        JsonValue status = Object();
        status.add("code", kStatusError);
        status.add("message", error);
        span.add("status", std::move(status));
    }
    return span;
}

void Usage(Attributes& a, const orch::Usage& u) {
    a.integer("gen_ai.usage.input_tokens", u.input_tokens);
    a.integer("gen_ai.usage.output_tokens", u.output_tokens);
    if (u.cache_read_input_tokens > 0) a.integer("gen_ai.usage.cache_read.input_tokens", u.cache_read_input_tokens);
    if (u.cache_creation_input_tokens > 0) {
        a.integer("gen_ai.usage.cache_creation.input_tokens", u.cache_creation_input_tokens);
    }
}

void RequestSettings(Attributes& a, const Trace& t) {
    a.str("gen_ai.provider.name", t.provider);
    a.str("gen_ai.request.model", t.request_model);
    if (t.max_tokens > 0) a.integer("gen_ai.request.max_tokens", t.max_tokens);
    if (t.temperature) a.number("gen_ai.request.temperature", *t.temperature);
    if (t.seed) a.integer("gen_ai.request.seed", *t.seed);
}

// The GenAI conventions' message format: role plus parts.
std::string OutputMessages(const orch::Message& m, const std::string& finish_reason) {
    JsonValue parts = Array();
    for (const orch::ContentBlock& b : m.content) {
        JsonValue part = Object();
        if (b.type == orch::ContentBlock::Type::Text) {
            part.add("type", "text");
            part.add("content", b.text);
        } else if (b.type == orch::ContentBlock::Type::ToolUse) {
            part.add("type", "tool_call");
            part.add("id", b.id);
            part.add("name", b.name);
            part.add("arguments", b.input);
        } else if (b.type == orch::ContentBlock::Type::Thinking) {
            part.add("type", "reasoning");
            part.add("content", b.text);
        } else {
            continue;
        }
        parts.push_back(std::move(part));
    }
    JsonValue message = Object();
    message.add("role", "assistant");
    message.add("parts", std::move(parts));
    if (!finish_reason.empty()) message.add("finish_reason", finish_reason);
    JsonValue list = Array();
    list.push_back(std::move(message));
    return WriteJsonCompact(list);
}

std::string InputMessages(const std::string& text) {
    JsonValue part = Object();
    part.add("type", "text");
    part.add("content", text);
    JsonValue parts = Array();
    parts.push_back(std::move(part));
    JsonValue message = Object();
    message.add("role", "user");
    message.add("parts", std::move(parts));
    JsonValue list = Array();
    list.push_back(std::move(message));
    return WriteJsonCompact(list);
}

std::string FaultAt(const Trace& t, int64_t ordinal) {
    for (const auto& [call, kind] : t.faults) {
        if (call == ordinal) return kind;
    }
    return "";
}

void AddSpans(const Trace& t, const OtlpOptions& options, JsonValue& spans) {
    Attributes root;
    root.str("gen_ai.operation.name", "invoke_agent");
    root.str("gen_ai.agent.name", t.agent);
    RequestSettings(root, t);
    const std::vector<std::string> models = t.response_models();
    if (models.size() == 1) root.str("gen_ai.response.model", models[0]);
    Usage(root, t.usage());
    root.integer("pulsatrix.turns", static_cast<int64_t>(t.turns.size()));
    if (t.hit_turn_limit) root.str("pulsatrix.turn_limit", "reached");
    for (const auto& [key, value] : t.attributes) root.str(key, value);
    if (!t.error_type.empty()) root.str("error.type", t.error_type);
    if (options.include_content) {
        root.str("gen_ai.input.messages", InputMessages(t.input));
        if (!t.turns.empty() && t.turns.back().response) {
            const orch::ChatResponse& last = *t.turns.back().response;
            root.str("gen_ai.output.messages", OutputMessages(last.message, last.stop_reason_text));
        }
    }
    spans.push_back(Span(t, t.span_id, "", "invoke_agent " + t.agent, kSpanKindInternal, t.start, t.end, std::move(root), t.error));

    int64_t ordinal = 0;
    for (size_t i = 0; i < t.turns.size(); ++i) {
        const orch::TurnRecord& turn = t.turns[i];
        Attributes chat;
        chat.str("gen_ai.operation.name", "chat");
        RequestSettings(chat, t);
        if (turn.response) {
            const orch::ChatResponse& r = *turn.response;
            if (!r.model.empty()) chat.str("gen_ai.response.model", r.model);
            if (!r.stop_reason_text.empty()) chat.strings("gen_ai.response.finish_reasons", {r.stop_reason_text});
            Usage(chat, r.usage);
            if (!r.request_id.empty()) chat.str("pulsatrix.request_id", r.request_id);
            if (options.include_content) chat.str("gen_ai.output.messages", OutputMessages(r.message, r.stop_reason_text));
        }
        if (!turn.error_type.empty()) chat.str("error.type", turn.error_type);
        spans.push_back(Span(t, t.turn_span_ids[i], t.span_id, "chat " + t.request_model, kSpanKindClient, turn.start,
                             turn.end, std::move(chat), turn.error));

        for (size_t k = 0; k < turn.tool_calls.size(); ++k) {
            const orch::ToolCallRecord& call = turn.tool_calls[k];
            Attributes tool;
            tool.str("gen_ai.operation.name", "execute_tool");
            tool.str("gen_ai.tool.name", call.call.name);
            tool.str("gen_ai.tool.call.id", call.call.id);
            tool.str("gen_ai.tool.type", "function");
            const std::string fault = FaultAt(t, ++ordinal);
            if (!fault.empty()) tool.str("pulsatrix.fault.kind", fault);
            std::string error;
            if (call.outcome.is_error) {
                tool.str("error.type", call.threw ? "exception" : "tool_error");
                error = call.outcome.content;
            }
            if (options.include_content) {
                tool.str("gen_ai.tool.call.arguments", WriteJsonCompact(call.call.input));
                tool.str("gen_ai.tool.call.result", call.outcome.content);
            }
            spans.push_back(Span(t, t.tool_span_ids[i][k], t.turn_span_ids[i], "execute_tool " + call.call.name,
                                 kSpanKindInternal, call.start, call.end, std::move(tool), error));
        }
    }
}

JsonValue UsageJson(const orch::Usage& u) {
    JsonValue v = Object();
    v.add("input_tokens", u.input_tokens);
    v.add("output_tokens", u.output_tokens);
    v.add("cache_creation_input_tokens", u.cache_creation_input_tokens);
    v.add("cache_read_input_tokens", u.cache_read_input_tokens);
    return v;
}

}  // namespace

orch::Usage Trace::usage() const {
    orch::Usage total;
    for (const orch::TurnRecord& turn : turns) {
        if (turn.response) total += turn.response->usage;
    }
    return total;
}

std::vector<std::string> Trace::response_models() const {
    std::vector<std::string> models;
    for (const orch::TurnRecord& turn : turns) {
        if (!turn.response || turn.response->model.empty()) continue;
        if (std::find(models.begin(), models.end(), turn.response->model) == models.end()) {
            models.push_back(turn.response->model);
        }
    }
    return models;
}

TraceRecorder::TraceRecorder() : TraceRecorder((static_cast<uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}()) {}

TraceRecorder::TraceRecorder(uint64_t seed) : state_(seed) {}

std::string TraceRecorder::id(int hex_digits) {
    static const char* const kHex = "0123456789abcdef";
    std::string out;
    while (static_cast<int>(out.size()) < hex_digits) {
        // SplitMix64, as PortableRng.
        state_ += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        for (int i = 0; i < 16 && static_cast<int>(out.size()) < hex_digits; ++i, z >>= 4) out += kHex[z & 0xF];
    }
    // All-zero ids are invalid in OTLP.
    if (out.find_first_not_of('0') == std::string::npos) out.back() = '1';
    return out;
}

const Trace& TraceRecorder::last() const {
    if (traces_.empty()) throw std::logic_error("TraceRecorder: nothing recorded");
    return traces_.back();
}

orch::ToolLoopResult TraceRecorder::run(orch::Provider& provider, orch::ChatRequest request,
                                        const orch::ToolExecutor& execute, orch::ToolLoopOptions options,
                                        const TraceOptions& trace_options) {
    Trace t;
    t.trace_id = id(32);
    t.span_id = id(16);
    t.agent = trace_options.agent;
    t.attributes = trace_options.attributes;
    t.provider = ProviderName(provider.name());
    t.request_model = request.model;
    t.max_tokens = request.max_tokens;
    t.temperature = request.temperature;
    t.seed = request.seed;
    t.input = LastUserText(request);
    if (trace_options.state) t.initial_state = trace_options.state();
    t.start = Clock::now();

    auto chained = std::move(options.on_turn);
    options.on_turn = [this, &t, &chained, &trace_options](const orch::TurnRecord& turn) {
        t.turns.push_back(turn);
        if (trace_options.state) t.states.push_back(trace_options.state());
        t.turn_span_ids.push_back(id(16));
        std::vector<std::string> tools;
        for (size_t k = 0; k < turn.tool_calls.size(); ++k) tools.push_back(id(16));
        t.tool_span_ids.push_back(std::move(tools));
        if (chained) chained(turn);
    };
    try {
        orch::ToolLoopResult result = orch::RunToolLoop(provider, std::move(request), execute, options);
        t.end = Clock::now();
        t.output = result.last.message.text();
        t.hit_turn_limit = result.hit_turn_limit;
        traces_.push_back(std::move(t));
        return result;
    } catch (const std::exception& e) {
        t.end = Clock::now();
        const bool reported = !t.turns.empty() && !t.turns.back().error.empty();
        t.error = reported ? t.turns.back().error : e.what();
        t.error_type = reported ? t.turns.back().error_type : "exception";
        traces_.push_back(std::move(t));
        throw;
    }
}

JsonValue ToOtlpJson(const std::vector<Trace>& traces, const OtlpOptions& options) {
    JsonValue spans = Array();
    for (const Trace& t : traces) AddSpans(t, options, spans);

    JsonValue scope = Object();
    scope.add("name", "pulsatrix.qual");
    JsonValue scope_spans = Object();
    scope_spans.add("scope", std::move(scope));
    scope_spans.add("spans", std::move(spans));
    JsonValue scope_list = Array();
    scope_list.push_back(std::move(scope_spans));

    Attributes resource_attributes;
    resource_attributes.str("service.name", options.service_name);
    JsonValue resource = Object();
    resource.add("attributes", resource_attributes.take());
    JsonValue resource_spans = Object();
    resource_spans.add("resource", std::move(resource));
    resource_spans.add("scopeSpans", std::move(scope_list));
    JsonValue list = Array();
    list.push_back(std::move(resource_spans));
    JsonValue doc = Object();
    doc.add("resourceSpans", std::move(list));
    return doc;
}

JsonValue ToJson(const Trace& t) {
    JsonValue v = Object();
    v.add("schema", "pulsatrix.qual_trace.v1");
    v.add("trace_id", t.trace_id);
    v.add("span_id", t.span_id);
    v.add("agent", t.agent);
    v.add("provider", t.provider);
    JsonValue request = Object();
    request.add("model", t.request_model);
    request.add("max_tokens", t.max_tokens);
    request.add("temperature", t.temperature ? JsonValue(*t.temperature) : JsonValue());
    request.add("seed", t.seed ? JsonValue(*t.seed) : JsonValue());
    v.add("request", std::move(request));
    JsonValue attributes = Object();
    for (const auto& [key, value] : t.attributes) attributes.add(key, value);
    v.add("attributes", std::move(attributes));
    v.add("input", t.input);
    v.add("output", t.output);
    v.add("start_unix_nano", std::to_string(UnixNano(t.start)));
    v.add("duration_ms", Millis(t.start, t.end));
    v.add("hit_turn_limit", t.hit_turn_limit);
    v.add("error", t.error);
    v.add("error_type", t.error_type);
    v.add("usage", UsageJson(t.usage()));
    if (t.initial_state) v.add("initial_state", *t.initial_state);

    JsonValue turns = Array();
    int64_t ordinal = 0;
    for (size_t i = 0; i < t.turns.size(); ++i) {
        const orch::TurnRecord& turn = t.turns[i];
        JsonValue tv = Object();
        tv.add("turn", turn.turn);
        tv.add("span_id", t.turn_span_ids[i]);
        tv.add("latency_ms", Millis(turn.start, turn.end));
        if (turn.response) {
            const orch::ChatResponse& r = *turn.response;
            tv.add("model", r.model);
            tv.add("request_id", r.request_id);
            tv.add("stop_reason", r.stop_reason_text);
            tv.add("text", r.message.text());
            tv.add("usage", UsageJson(r.usage));
        }
        JsonValue calls = Array();
        for (size_t k = 0; k < turn.tool_calls.size(); ++k) {
            ++ordinal;
            const orch::ToolCallRecord& c = turn.tool_calls[k];
            JsonValue cv = Object();
            cv.add("span_id", t.tool_span_ids[i][k]);
            cv.add("id", c.call.id);
            cv.add("name", c.call.name);
            cv.add("input", c.call.input);
            cv.add("content", c.outcome.content);
            cv.add("is_error", c.outcome.is_error);
            cv.add("threw", c.threw);
            cv.add("latency_ms", Millis(c.start, c.end));
            const std::string fault = FaultAt(t, ordinal);
            if (!fault.empty()) cv.add("fault", fault);
            calls.push_back(std::move(cv));
        }
        tv.add("tool_calls", std::move(calls));
        if (i < t.states.size()) tv.add("state", t.states[i]);
        tv.add("error", turn.error);
        tv.add("error_type", turn.error_type);
        turns.push_back(std::move(tv));
    }
    v.add("turns", std::move(turns));
    return v;
}

std::string ToTraceJsonl(const std::vector<Trace>& traces) {
    std::string out;
    for (const Trace& t : traces) out += WriteJsonCompact(ToJson(t)) + "\n";
    return out;
}

}  // namespace pulsatrix::qual
