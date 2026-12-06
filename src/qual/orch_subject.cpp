#include "pulsatrix/qual/orch_subject.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace pulsatrix::qual {

namespace {

TraceRecorder MakeRecorder(const OrchSubjectOptions& options) {
    return options.trace_seed ? TraceRecorder(*options.trace_seed) : TraceRecorder();
}

std::string Number(double v) {
    std::ostringstream os;
    os << v;
    return os.str();
}

}  // namespace

OrchSubject::OrchSubject(orch::Provider& provider, orch::ChatRequest base, orch::ToolExecutor execute,
                         OrchSubjectOptions options)
    : provider_(provider),
      base_(std::move(base)),
      execute_(std::move(execute)),
      options_(std::move(options)),
      recorder_(MakeRecorder(options_)) {
    if (base_.model.empty()) throw std::invalid_argument("OrchSubject: the base request has no model");
    if (!base_.tools.empty() && !execute_) throw std::invalid_argument("OrchSubject: tools but no executor");
    if (options_.max_turns < 1) throw std::invalid_argument("OrchSubject: max_turns must be at least 1");
    if (!execute_) {
        execute_ = [](const orch::ToolCall& call) {
            return orch::ToolOutcome{"There is no tool named \"" + call.name + "\".", true};
        };
    }
}

SubjectResponse OrchSubject::respond(const SubjectRequest& request) {
    orch::ChatRequest chat = base_;
    chat.messages.push_back(orch::Message::User(request.input));
    SubjectResponse out;
    if (request.seed && accepts_seed()) {
        chat.seed = static_cast<int64_t>(*request.seed & 0x7FFFFFFFULL);
        out.seed = static_cast<uint64_t>(*chat.seed);
    }
    orch::ToolLoopOptions loop;
    loop.max_turns = options_.max_turns;
    TraceOptions trace;
    trace.agent = options_.agent;
    const orch::ToolLoopResult result = recorder_.run(provider_, std::move(chat), execute_, loop, trace);
    for (const std::string& m : recorder_.last().response_models()) {
        if (std::find(models_.begin(), models_.end(), m) == models_.end()) models_.push_back(m);
    }
    out.trace_id = recorder_.last().trace_id;
    if (result.hit_turn_limit) {
        throw std::runtime_error("no answer: the model was still calling tools after " + std::to_string(result.turns) +
                                 " turns (trace " + out.trace_id + ")");
    }
    out.output = result.last.message.text();
    out.request_id = result.last.request_id;
    out.input_tokens = result.usage.input_tokens;
    out.output_tokens = result.usage.output_tokens;
    return out;
}

std::string OrchSubject::model() const {
    if (models_.empty()) return base_.model;
    std::string joined;
    for (const std::string& m : models_) joined += (joined.empty() ? "" : ", ") + m;
    return joined;
}

Settings OrchSubject::settings() const {
    Settings s;
    s.emplace_back("provider", provider_.name());
    s.emplace_back("model", base_.model);
    s.emplace_back("temperature", base_.temperature ? Number(*base_.temperature) : "provider default");
    s.emplace_back("max_tokens", std::to_string(base_.max_tokens));
    s.emplace_back("max_turns", std::to_string(options_.max_turns));
    s.emplace_back("tools", std::to_string(base_.tools.size()));
    s.emplace_back("seed", accepts_seed()             ? "per run"
                           : !provider_.supports_seed() ? "none: the provider takes no seed"
                                                        : "not sent");
    return s;
}

bool OrchSubject::accepts_seed() const { return options_.send_seed && provider_.supports_seed(); }

}  // namespace pulsatrix::qual
