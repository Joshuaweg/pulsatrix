/** @file tool_loop.hpp
 *  @brief The agent loop: ask the model, run the tools it calls, send back the results, repeat.
 *  @ingroup orchestrator
 */
#pragma once

#include <chrono>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "pulsatrix/orch/message.hpp"
#include "pulsatrix/orch/provider.hpp"

namespace pulsatrix::orch {

/** @brief One tool call to run. */
struct ToolCall {
    std::string id;
    std::string name;
    JsonValue input;
};

/** @brief What a tool returned. An error is reported to the model, which can try again. */
struct ToolOutcome {
    std::string content;
    bool is_error = false;
};

/**
 * @brief Runs one tool call. ToolRegistry::executor() provides one; any function works.
 * @note An exception is caught and sent to the model as an error result with its message.
 */
using ToolExecutor = std::function<ToolOutcome(const ToolCall&)>;

/** @brief One tool call of a turn, as the loop ran it. */
struct ToolCallRecord {
    ToolCall call;
    /** @brief What went back to the model; for a tool that threw, the message the loop made. */
    ToolOutcome outcome;
    /** @brief Whether the executor threw rather than returning. */
    bool threw = false;
    std::chrono::system_clock::time_point start;
    std::chrono::system_clock::time_point end;
};

/**
 * @brief One turn of a tool loop: one request to the provider and the tool calls its answer
 *        made, with their timing. ToolLoopOptions::on_turn receives one per request.
 */
struct TurnRecord {
    /** @brief 1 for the first request. */
    int turn = 0;
    /** @brief When the request was sent and when its answer was complete. */
    std::chrono::system_clock::time_point start;
    std::chrono::system_clock::time_point end;
    /** @brief The answer; empty when the request failed. Its usage is this turn's. */
    std::optional<ChatResponse> response;
    /** @brief The calls the answer made, in order, each with its outcome. */
    std::vector<ToolCallRecord> tool_calls;
    /** @brief When the request failed: the exception's message, and the provider's error type
     *         (ProviderError::type()), or "exception" for anything else. The loop rethrows. */
    std::string error;
    std::string error_type;
};

/** @brief Settings for RunToolLoop(). */
struct ToolLoopOptions {
    /** @brief The most requests to make. The loop stops there even if the model wants more tools. */
    int max_turns = 20;
    StreamCallbacks stream;
    /** @brief Called with each message the loop adds: the model's answers and the tool results. */
    std::function<void(const Message&)> on_message;
    /** @brief Called at the end of each turn, after its tool calls ran, with the request's
     *         answer, the calls and their outcomes and timing. Also called for a request that
     *         failed, with the error, before the loop rethrows it. */
    std::function<void(const TurnRecord&)> on_turn;
};

/** @brief How a tool loop ended. */
struct ToolLoopResult {
    /** @brief The whole conversation: the request's messages, then everything the loop added. */
    std::vector<Message> messages;
    /** @brief The last answer. */
    ChatResponse last;
    int turns = 0;
    /** @brief Usage summed over every request. */
    Usage usage;
    /** @brief True if the loop stopped at max_turns while the model still wanted tools. */
    bool hit_turn_limit = false;
};

/**
 * @brief Sends @p request, runs each tool the model calls with @p execute, and sends the results
 *        back, until the model stops calling tools or @p options.max_turns requests have been made.
 * @note The results of one answer's calls go back together, first in the next user message and
 *       in the order of the calls, as the Anthropic API requires. A PauseTurn answer is sent back
 *       as it is, to let the model continue.
 * @throws ProviderError or HttpError as Provider::chat() does.
 */
[[nodiscard]] ToolLoopResult RunToolLoop(Provider& provider, ChatRequest request, const ToolExecutor& execute,
                                         const ToolLoopOptions& options = {});

}  // namespace pulsatrix::orch
