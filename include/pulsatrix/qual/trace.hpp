/** @file trace.hpp
 *  @brief The decision trace of an agent or hosted model: every turn of a tool loop recorded,
 *         and exported as OTLP JSON in the OpenTelemetry GenAI conventions or as JSONL (QUAL-4).
 *  @ingroup qualification
 *
 * TraceRecorder::run() runs orch::RunToolLoop() with an on_turn observer and keeps one Trace per
 * run: the request's settings, then each turn's answer, usage, latency and tool calls with their
 * outcomes, and the error if a request failed. Recording reads the loop from outside, so it
 * changes nothing the model sees.
 *
 * ToOtlpJson() writes the traces in OTLP's JSON encoding, one `invoke_agent` span per run with a
 * `chat` span per turn and an `execute_tool` span per tool call under it, named and attributed
 * as the GenAI semantic conventions say (`gen_ai.operation.name`, `gen_ai.provider.name`,
 * `gen_ai.usage.input_tokens`, `gen_ai.tool.call.id`, ...). Those conventions are still marked
 * "development", so attribute names may change. Message content is left out unless asked for,
 * as the conventions advise. An OTLP collector accepts the document at `/v1/traces`.
 *
 * Needs the orchestrator (`PULSATRIX_ENABLE_ORCHESTRATOR`).
 *
 * @code
 * using namespace pulsatrix;
 * qual::TraceRecorder recorder;
 * const orch::ToolLoopResult result = recorder.run(*provider, request, registry.executor());
 * std::ofstream("trace.json") << WriteJson(qual::ToOtlpJson(recorder.traces()));
 * @endcode
 */
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/orch/provider.hpp"
#include "pulsatrix/orch/tool_loop.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief One run of a tool loop, turn by turn. */
struct Trace {
    /** @brief 32 lowercase hex digits, as OTLP wants. */
    std::string trace_id;
    /** @brief The run's own span (`invoke_agent`), 16 hex digits. */
    std::string span_id;
    /** @brief `gen_ai.agent.name`. */
    std::string agent;
    /** @brief `gen_ai.provider.name`: the provider's name up to its URL, e.g. "anthropic". */
    std::string provider;
    /** @brief The request's settings. */
    std::string request_model;
    int64_t max_tokens = 0;
    std::optional<double> temperature;
    std::optional<int64_t> seed;
    /** @brief The text of the request's last message, and of the last answer. */
    std::string input;
    std::string output;
    std::chrono::system_clock::time_point start;
    std::chrono::system_clock::time_point end;
    /** @brief The turns, as orch::ToolLoopOptions::on_turn reported them. */
    std::vector<orch::TurnRecord> turns;
    /** @brief The environment's state before the first turn and after each turn, when the run
     *         had a state snapshot (TraceOptions::state); empty otherwise. */
    std::optional<JsonValue> initial_state;
    std::vector<JsonValue> states;
    /** @brief Faults injected into the run's tool calls (faults.hpp): the call's ordinal among
     *         all the run's calls, from 1, and the fault's kind. Set by whoever injected them. */
    std::vector<std::pair<int64_t, std::string>> faults;
    /** @brief The span id of each turn, and of each tool call within it. */
    std::vector<std::string> turn_span_ids;
    std::vector<std::vector<std::string>> tool_span_ids;
    /** @brief Whether the loop stopped at its turn limit with the model still calling tools. */
    bool hit_turn_limit = false;
    /** @brief When the run failed: the message and type (orch::TurnRecord::error_type). */
    std::string error;
    std::string error_type;
    /** @brief More attributes for the run's span, such as `qual.item`. */
    Settings attributes;

    /** @brief Usage summed over the turns. */
    [[nodiscard]] orch::Usage usage() const;
    /** @brief The models the turns' answers named, in order of first appearance. */
    [[nodiscard]] std::vector<std::string> response_models() const;
};

/** @brief What TraceRecorder::run() puts on a trace besides the loop's own record. */
struct TraceOptions {
    std::string agent = "agent";
    Settings attributes;
    /** @brief Snapshots the state of the environment the tools act on. Called before the first
     *         request and after each turn, its results kept in Trace::initial_state and
     *         Trace::states. */
    std::function<JsonValue()> state;
};

/** @brief Runs tool loops and keeps their traces. */
class TraceRecorder {
public:
    /** @brief Trace and span ids from a random seed. */
    TraceRecorder();
    /** @brief Ids from a SplitMix64 stream started at @p seed, so the same runs repeat the same
     *         ids (for tests; ids sent to one collector should be unique). */
    explicit TraceRecorder(uint64_t seed);

    /**
     * @brief orch::RunToolLoop() with @p options, recording each turn. Any on_turn already in
     *        @p options is still called.
     * @throws what RunToolLoop() throws, after keeping the trace with the error.
     */
    orch::ToolLoopResult run(orch::Provider& provider, orch::ChatRequest request, const orch::ToolExecutor& execute,
                             orch::ToolLoopOptions options = {}, const TraceOptions& trace = {});

    [[nodiscard]] const std::vector<Trace>& traces() const { return traces_; }
    /** @throws std::logic_error if nothing has been recorded. */
    [[nodiscard]] const Trace& last() const;
    void clear() { traces_.clear(); }

private:
    std::string id(int hex_digits);
    uint64_t state_;
    std::vector<Trace> traces_;
};

/** @brief How ToOtlpJson() writes. */
struct OtlpOptions {
    /** @brief The resource's `service.name`. */
    std::string service_name = "pulsatrix.qual";
    /** @brief Add message content: `gen_ai.input.messages` and `gen_ai.output.messages` (as JSON
     *         strings), and tools' `gen_ai.tool.call.arguments` and `gen_ai.tool.call.result`.
     *         Off by default: content can hold personal data. */
    bool include_content = false;
};

/** @brief The traces as one OTLP JSON document (`{"resourceSpans": [...]}`). */
[[nodiscard]] JsonValue ToOtlpJson(const std::vector<Trace>& traces, const OtlpOptions& options = {});

/** @brief One trace as JSON, schema `pulsatrix.qual_trace.v1`, content included. */
[[nodiscard]] JsonValue ToJson(const Trace& trace);

/** @brief The traces as JSONL: ToJson() of each, one per line. */
[[nodiscard]] std::string ToTraceJsonl(const std::vector<Trace>& traces);

}  // namespace pulsatrix::qual
