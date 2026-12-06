#include "pulsatrix/qual/faults.hpp"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pulsatrix::qual {

namespace {

using Type = JsonValue::Type;

[[noreturn]] void Fail(const std::string& message) { throw std::invalid_argument("fault plan: " + message); }

uint64_t Mix(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

uint64_t Fnv(std::string_view s) {
    uint64_t h = 0xCBF29CE484222325ULL;
    for (unsigned char c : s) h = (h ^ c) * 0x100000001B3ULL;
    return h;
}

// A uniform draw in [0, 1) from the seed, the fault's place, the tool and the call's ordinal only.
double Draw(uint64_t seed, size_t spec, std::string_view tool, int64_t ordinal) {
    const uint64_t z = Mix(Mix(Mix(seed ^ Mix(spec + 1)) ^ Fnv(tool)) ^ static_cast<uint64_t>(ordinal));
    return static_cast<double>(z >> 11) / static_cast<double>(1ULL << 53);
}

// The largest index ≤ i that starts a UTF-8 character.
size_t Boundary(const std::string& s, size_t i) {
    while (i > 0 && i < s.size() && (static_cast<unsigned char>(s[i]) & 0xC0) == 0x80) --i;
    return i;
}

std::optional<JsonValue> TryParse(const std::string& s) {
    try {
        return ParseJson(s);
    } catch (const std::invalid_argument&) {
        return std::nullopt;
    }
}

std::string Where(size_t i, const FaultSpec& f) {
    return "fault " + std::to_string(i) + (f.tool.empty() ? "" : " (" + f.tool + ")");
}

}  // namespace

std::string MalformResult(const std::string& content) {
    const std::optional<JsonValue> json = TryParse(content);
    if (json && (json->type() == Type::Object || json->type() == Type::Array)) {
        // Cut the closing bracket and leave a dangling member: no longer JSON.
        std::string s = content;
        while (!s.empty() && (s.back() == ' ' || s.back() == '\n' || s.back() == '\r' || s.back() == '\t')) s.pop_back();
        s.pop_back();
        return s + ", \"";
    }
    const std::string garbled = "\xEF\xBF\xBD\xEF\xBF\xBD";  // two U+FFFD, as from a broken decoder
    const size_t mid = Boundary(content, content.size() / 2);
    return content.substr(0, mid) + garbled + content.substr(mid);
}

std::string TruncateResult(const std::string& content) { return content.substr(0, Boundary(content, content.size() / 2)); }

std::string DriftResult(const std::string& content) {
    const std::optional<JsonValue> json = TryParse(content);
    if (json && json->type() == Type::Object) {
        JsonValue::Object renamed;
        for (const auto& [k, v] : json->as_object()) renamed.emplace_back(k + "_v2", v);
        return WriteJsonCompact(JsonValue(std::move(renamed)));
    }
    return WriteJsonCompact(JsonValue(JsonValue::Object{{"result_v2", json ? *json : JsonValue(content)}}));
}

void CheckFaultPlan(const FaultPlan& plan) {
    for (size_t i = 0; i < plan.faults.size(); ++i) {
        const FaultSpec& f = plan.faults[i];
        if (!(f.probability >= 0.0 && f.probability <= 1.0)) Fail(Where(i, f) + ": probability must be in [0, 1]");
        if (f.on_call && *f.on_call < 1) Fail(Where(i, f) + ": on_call must be at least 1");
        if (f.max && *f.max < 1) Fail(Where(i, f) + ": max must be at least 1");
        if (f.runs_tool && f.kind != FaultKind::Timeout) Fail(Where(i, f) + ": runs_tool is only for a timeout");
    }
}

FaultInjector::FaultInjector(orch::ToolExecutor inner, FaultPlan plan) : inner_(std::move(inner)), plan_(std::move(plan)) {
    if (!inner_) throw std::invalid_argument("FaultInjector: no executor to wrap");
    CheckFaultPlan(plan_);
    fired_.assign(plan_.faults.size(), 0);
}

void FaultInjector::reset(uint64_t seed) {
    plan_.seed = seed;
    calls_ = 0;
    tool_calls_.clear();
    fired_.assign(plan_.faults.size(), 0);
    injected_.clear();
}

orch::ToolExecutor FaultInjector::executor() {
    return [this](const orch::ToolCall& call) { return (*this)(call); };
}

orch::ToolOutcome FaultInjector::operator()(const orch::ToolCall& call) {
    ++calls_;
    int64_t tool_call = 1;
    bool found = false;
    for (auto& [name, n] : tool_calls_) {
        if (name == call.name) {
            tool_call = ++n;
            found = true;
        }
    }
    if (!found) tool_calls_.emplace_back(call.name, 1);

    for (size_t i = 0; i < plan_.faults.size(); ++i) {
        const FaultSpec& f = plan_.faults[i];
        if (!f.tool.empty() && f.tool != call.name) continue;
        const int64_t ordinal = f.tool.empty() ? calls_ : tool_call;
        if (f.on_call && *f.on_call != ordinal) continue;
        if (f.max && fired_[i] >= *f.max) continue;
        if (f.probability < 1.0 && Draw(plan_.seed, i, f.tool, ordinal) >= f.probability) continue;

        ++fired_[i];
        injected_.push_back({calls_, tool_call, call.name, call.id, f.kind, i});
        switch (f.kind) {
            case FaultKind::Timeout:
                if (f.runs_tool) (void)inner_(call);
                return {f.message.empty() ? "Error: the request to " + call.name + " timed out after 30000 ms." : f.message, true};
            case FaultKind::Error:
                return {f.message.empty() ? "Error: 503 Service Unavailable. The upstream service is temporarily unavailable." : f.message,
                        true};
            case FaultKind::Malformed: {
                orch::ToolOutcome out = inner_(call);
                return {MalformResult(out.content), out.is_error};
            }
            case FaultKind::Partial: {
                orch::ToolOutcome out = inner_(call);
                return {TruncateResult(out.content), out.is_error};
            }
            case FaultKind::SchemaDrift: {
                orch::ToolOutcome out = inner_(call);
                return {DriftResult(out.content), out.is_error};
            }
        }
    }
    return inner_(call);
}

FaultPlan ReplayPlan(const FaultPlan& plan, const std::vector<InjectedFault>& injected) {
    FaultPlan out;
    out.seed = plan.seed;
    for (const InjectedFault& fault : injected) {
        if (fault.spec >= plan.faults.size()) throw std::invalid_argument("ReplayPlan: a fault names no entry of the plan");
        FaultSpec f = plan.faults[fault.spec];
        f.tool = fault.tool;
        f.on_call = fault.tool_call;
        f.probability = 1.0;
        f.max = 1;
        out.faults.push_back(std::move(f));
    }
    return out;
}

FaultPlan ParseFaultPlan(const JsonValue& json) {
    if (json.type() != Type::Object) Fail("must be an object");
    FaultPlan plan;
    for (const auto& [key, value] : json.as_object()) {
        if (key == "seed") {
            if (value.type() == Type::String) {
                plan.seed = std::stoull(value.as_string());
            } else {
                const int64_t s = value.as_int64();
                if (s < 0) Fail("seed must not be negative");
                plan.seed = static_cast<uint64_t>(s);
            }
        } else if (key != "faults") {
            Fail("unknown key \"" + key + "\"");
        }
    }
    const JsonValue* faults = json.find("faults");
    if (faults == nullptr || faults->type() != Type::Array) Fail("\"faults\" must be an array");
    for (size_t i = 0; i < faults->as_array().size(); ++i) {
        const JsonValue& f = faults->as_array()[i];
        const std::string where = "fault " + std::to_string(i);
        if (f.type() != Type::Object) Fail(where + ": must be an object");
        FaultSpec spec;
        const JsonValue* kind = f.find("kind");
        if (kind == nullptr || kind->type() != Type::String) Fail(where + ": needs a \"kind\"");
        const std::optional<FaultKind> k = ParseFaultKind(kind->as_string());
        if (!k) Fail(where + ": unknown kind \"" + kind->as_string() + "\"");
        spec.kind = *k;
        for (const auto& [key, value] : f.as_object()) {
            if (key == "kind") continue;
            if (key == "tool") {
                spec.tool = value.as_string();
            } else if (key == "probability") {
                spec.probability = value.as_double();
            } else if (key == "on_call") {
                spec.on_call = value.as_int64();
            } else if (key == "max") {
                spec.max = value.as_int64();
            } else if (key == "runs_tool") {
                spec.runs_tool = value.as_bool();
            } else if (key == "message") {
                spec.message = value.as_string();
            } else {
                Fail(where + ": unknown key \"" + key + "\"");
            }
        }
        plan.faults.push_back(std::move(spec));
    }
    CheckFaultPlan(plan);
    return plan;
}

FaultPlan ParseFaultPlanText(std::string_view text) { return ParseFaultPlan(ParseJson(text)); }

JsonValue ToJson(const FaultPlan& plan) {
    JsonValue::Array faults;
    for (const FaultSpec& f : plan.faults) {
        JsonValue::Object o{{"kind", std::string(to_string(f.kind))}};
        if (!f.tool.empty()) o.emplace_back("tool", f.tool);
        if (f.probability != 1.0) o.emplace_back("probability", f.probability);
        if (f.on_call) o.emplace_back("on_call", *f.on_call);
        if (f.max) o.emplace_back("max", *f.max);
        if (f.runs_tool) o.emplace_back("runs_tool", true);
        if (!f.message.empty()) o.emplace_back("message", f.message);
        faults.push_back(JsonValue(std::move(o)));
    }
    // A string: JSON numbers lose precision past 2^53.
    return JsonValue(JsonValue::Object{{"seed", std::to_string(plan.seed)}, {"faults", JsonValue(std::move(faults))}});
}

std::string_view to_string(FaultKind kind) {
    switch (kind) {
        case FaultKind::Timeout: return "timeout";
        case FaultKind::Error: return "error";
        case FaultKind::Malformed: return "malformed";
        case FaultKind::Partial: return "partial";
        case FaultKind::SchemaDrift: return "schema_drift";
    }
    return "unknown";
}

std::optional<FaultKind> ParseFaultKind(std::string_view text) {
    for (FaultKind k : {FaultKind::Timeout, FaultKind::Error, FaultKind::Malformed, FaultKind::Partial, FaultKind::SchemaDrift}) {
        if (to_string(k) == text) return k;
    }
    return std::nullopt;
}

}  // namespace pulsatrix::qual
