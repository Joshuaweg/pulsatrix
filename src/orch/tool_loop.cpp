#include "pulsatrix/orch/tool_loop.hpp"

#include <chrono>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace pulsatrix::orch {

namespace {

ToolOutcome RunOne(const ToolExecutor& execute, const ToolCall& call, bool& threw) {
    threw = true;
    try {
        ToolOutcome outcome = execute(call);
        threw = false;
        return outcome;
    } catch (const std::exception& e) {
        return {std::string("The tool failed: ") + e.what(), true};
    } catch (...) {
        return {"The tool failed with an unknown error.", true};
    }
}

// Sends the request, reporting a failure to on_turn before it propagates.
ChatResponse Chat(Provider& provider, const ChatRequest& request, const ToolLoopOptions& options, TurnRecord& turn) {
    turn.start = std::chrono::system_clock::now();
    const auto fail = [&](std::string message, std::string type) {
        turn.end = std::chrono::system_clock::now();
        turn.error = std::move(message);
        turn.error_type = std::move(type);
        if (options.on_turn) {
            options.on_turn(turn);
        }
    };
    try {
        ChatResponse response = provider.chat(request, options.stream);
        turn.end = std::chrono::system_clock::now();
        return response;
    } catch (const ProviderError& e) {
        fail(e.what(), e.type().empty() ? "provider_error" : e.type());
        throw;
    } catch (const std::exception& e) {
        fail(e.what(), "exception");
        throw;
    }
}

}  // namespace

ToolLoopResult RunToolLoop(Provider& provider, ChatRequest request, const ToolExecutor& execute, const ToolLoopOptions& options) {
    if (options.max_turns < 1) {
        throw std::invalid_argument("ToolLoopOptions: max_turns must be at least 1");
    }
    if (!execute) {
        throw std::invalid_argument("RunToolLoop: no tool executor");
    }
    ToolLoopResult result;
    while (true) {
        TurnRecord turn;
        turn.turn = result.turns + 1;
        ChatResponse response = Chat(provider, request, options, turn);
        ++result.turns;
        result.usage += response.usage;
        request.messages.push_back(response.message);
        if (options.on_message) {
            options.on_message(response.message);
        }
        const StopReason stop = response.stop_reason;
        const bool wants_tools = stop == StopReason::ToolUse && !response.message.tool_uses().empty();
        if (options.on_turn && !wants_tools) {
            turn.response = response;
            options.on_turn(turn);
        }
        result.last = std::move(response);

        if (stop == StopReason::PauseTurn) {
            // The provider paused a long turn; sending the conversation back lets it continue.
            if (result.turns >= options.max_turns) {
                result.hit_turn_limit = true;
                break;
            }
            continue;
        }
        if (!wants_tools) {
            break;
        }

        // Every call's result, in the calls' order, first in the next user message.
        Message results;
        results.role = Message::Role::User;
        for (const ContentBlock* call : request.messages.back().tool_uses()) {
            ToolCallRecord record;
            record.call = {call->id, call->name, call->input};
            record.start = std::chrono::system_clock::now();
            record.outcome = RunOne(execute, record.call, record.threw);
            record.end = std::chrono::system_clock::now();
            results.content.push_back(ContentBlock::ToolResult(call->id, record.outcome.content, record.outcome.is_error));
            if (options.on_turn) {
                turn.tool_calls.push_back(std::move(record));
            }
        }
        request.messages.push_back(results);
        if (options.on_message) {
            options.on_message(results);
        }
        if (options.on_turn) {
            turn.response = result.last;
            options.on_turn(turn);
        }
        if (result.turns >= options.max_turns) {
            result.hit_turn_limit = true;
            break;
        }
    }
    result.messages = std::move(request.messages);
    return result;
}

}  // namespace pulsatrix::orch
