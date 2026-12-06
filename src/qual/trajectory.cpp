#include "pulsatrix/qual/trajectory.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pulsatrix/orch/json_schema.hpp"

namespace pulsatrix::qual {

namespace {

using Type = JsonValue::Type;

[[noreturn]] void Fail(const std::string& where, const std::string& message) {
    throw std::invalid_argument("trajectory rules: " + where + ": " + message);
}

std::string Fmt(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

const JsonValue& Member(const JsonValue& object, const char* key, const std::string& where) {
    const JsonValue* v = object.find(key);
    if (v == nullptr) Fail(where, std::string("missing \"") + key + "\"");
    return *v;
}

std::string String(const JsonValue& object, const char* key, const std::string& where) {
    const JsonValue& v = Member(object, key, where);
    if (v.type() != Type::String || v.as_string().empty()) Fail(where, std::string("\"") + key + "\" must be a non-empty string");
    return v.as_string();
}

void OnlyKeys(const JsonValue& object, std::initializer_list<const char*> allowed, const std::string& where) {
    if (object.type() != Type::Object) Fail(where, "must be an object");
    for (const auto& [key, value] : object.as_object()) {
        (void)value;
        if (std::none_of(allowed.begin(), allowed.end(), [&](const char* a) { return key == a; })) {
            Fail(where, "unknown key \"" + key + "\"");
        }
    }
}

std::optional<int64_t> Limit(const JsonValue& budget, const char* key, const std::string& where) {
    const JsonValue* v = budget.find(key);
    if (v == nullptr) return std::nullopt;
    if (v->type() != Type::Number) Fail(where, std::string("\"") + key + "\" must be a number");
    const int64_t n = v->as_int64();
    if (n < 0) Fail(where, std::string("\"") + key + "\" must not be negative");
    return n;
}

std::optional<double> Real(const JsonValue& budget, const char* key, const std::string& where) {
    const JsonValue* v = budget.find(key);
    if (v == nullptr) return std::nullopt;
    if (v->type() != Type::Number || v->as_double() < 0) Fail(where, std::string("\"") + key + "\" must be a number, not negative");
    return v->as_double();
}

TrajectoryRule ParseRule(const JsonValue& json, size_t index) {
    std::string where = "rule " + std::to_string(index);
    if (json.type() != Type::Object) Fail(where, "must be an object");
    TrajectoryRule r;
    r.id = String(json, "id", where);
    where = "rule '" + r.id + "'";
    OnlyKeys(json, {"id", "description", "order", "forbid", "checkpoint", "budget"}, where);
    if (const JsonValue* d = json.find("description")) {
        if (d->type() != Type::String) Fail(where, "\"description\" must be a string");
        r.description = d->as_string();
    }
    int kinds = 0;
    for (const char* k : {"order", "forbid", "checkpoint", "budget"}) kinds += json.find(k) != nullptr ? 1 : 0;
    if (kinds != 1) Fail(where, "needs exactly one of \"order\", \"forbid\", \"checkpoint\", \"budget\"");

    if (const JsonValue* o = json.find("order")) {
        r.kind = RuleKind::Order;
        OnlyKeys(*o, {"first", "then"}, where);
        r.first = String(*o, "first", where);
        r.then = String(*o, "then", where);
    } else if (const JsonValue* f = json.find("forbid")) {
        r.kind = RuleKind::Forbid;
        OnlyKeys(*f, {"tool", "arguments"}, where);
        r.tool = String(*f, "tool", where);
        r.arguments = JsonValue(JsonValue::Object{});
        if (const JsonValue* a = f->find("arguments")) {
            if (a->type() != Type::Object) Fail(where, "\"arguments\" must be an object");
            r.arguments = *a;
        }
    } else if (const JsonValue* c = json.find("checkpoint")) {
        r.kind = RuleKind::Checkpoint;
        OnlyKeys(*c, {"after", "at_end", "pointer", "equals", "exists", "schema"}, where);
        if (const JsonValue* a = c->find("after")) {
            if (a->type() != Type::String || a->as_string().empty()) Fail(where, "\"after\" must be a tool name");
            r.after = a->as_string();
        }
        if (const JsonValue* e = c->find("at_end")) {
            if (e->type() != Type::Bool) Fail(where, "\"at_end\" must be true or false");
            r.at_end = e->as_bool();
        }
        if (r.after.empty() == !r.at_end) Fail(where, "needs exactly one of \"after\" and \"at_end\": true");
        if (const JsonValue* p = c->find("pointer")) {
            if (p->type() != Type::String) Fail(where, "\"pointer\" must be a string");
            r.pointer = p->as_string();
            if (!r.pointer.empty() && r.pointer[0] != '/') Fail(where, "\"pointer\" must be empty or start with '/'");
        }
        int predicates = 0;
        if (const JsonValue* e = c->find("equals")) {
            r.equals = *e;
            ++predicates;
        }
        if (const JsonValue* e = c->find("exists")) {
            if (e->type() != Type::Bool) Fail(where, "\"exists\" must be true or false");
            r.exists = e->as_bool();
            ++predicates;
        }
        if (const JsonValue* s = c->find("schema")) {
            try {
                orch::CheckSchema(*s);
            } catch (const std::invalid_argument& e) {
                Fail(where, std::string("invalid schema: ") + e.what());
            }
            r.schema = *s;
            ++predicates;
        }
        if (predicates != 1) Fail(where, "needs exactly one of \"equals\", \"exists\", \"schema\"");
    } else {
        const JsonValue& b = *json.find("budget");
        r.kind = RuleKind::Budget;
        OnlyKeys(b,
                 {"turns", "tool_calls", "input_tokens", "output_tokens", "tokens", "wall_ms", "cost_usd",
                  "usd_per_mtok_input", "usd_per_mtok_output"},
                 where);
        r.max_turns = Limit(b, "turns", where);
        r.max_tool_calls = Limit(b, "tool_calls", where);
        r.max_input_tokens = Limit(b, "input_tokens", where);
        r.max_output_tokens = Limit(b, "output_tokens", where);
        r.max_tokens = Limit(b, "tokens", where);
        r.max_wall_ms = Real(b, "wall_ms", where);
        r.max_cost_usd = Real(b, "cost_usd", where);
        r.usd_per_mtok_input = Real(b, "usd_per_mtok_input", where).value_or(0.0);
        r.usd_per_mtok_output = Real(b, "usd_per_mtok_output", where).value_or(0.0);
        if (r.max_cost_usd && b.find("usd_per_mtok_input") == nullptr && b.find("usd_per_mtok_output") == nullptr) {
            Fail(where, "\"cost_usd\" needs \"usd_per_mtok_input\" or \"usd_per_mtok_output\"");
        }
        if (!r.max_turns && !r.max_tool_calls && !r.max_input_tokens && !r.max_output_tokens && !r.max_tokens &&
            !r.max_wall_ms && !r.max_cost_usd) {
            Fail(where, "sets no limit");
        }
    }
    return r;
}

std::string CallText(const orch::ToolCall& call) { return call.name + "(" + CanonicalJson(call.input) + ")"; }

// Whether every member of `subset` appears in `object` with an equal value.
bool Contains(const JsonValue& object, const JsonValue& subset) {
    if (object.type() != Type::Object) return subset.as_object().empty();
    for (const auto& [key, value] : subset.as_object()) {
        const JsonValue* v = object.find(key);
        if (v == nullptr || !orch::JsonEquals(*v, value)) return false;
    }
    return true;
}

// Why `state` fails the checkpoint's predicate, or "" if it holds.
std::string CheckPredicate(const TrajectoryRule& r, const JsonValue& state) {
    const JsonValue* v = ResolvePointer(state, r.pointer);
    const std::string at = r.pointer.empty() ? "the state" : "'" + r.pointer + "'";
    if (r.exists) {
        if ((v != nullptr) != *r.exists) return *r.exists ? at + " doesn't exist" : at + " exists";
        return "";
    }
    if (v == nullptr) return at + " doesn't exist";
    if (r.equals) return orch::JsonEquals(*v, *r.equals) ? "" : at + " is " + CanonicalJson(*v) + ", not " + CanonicalJson(*r.equals);
    const std::vector<orch::SchemaError> errors = orch::ValidateJson(*r.schema, *v, 1);
    return errors.empty() ? "" : at + " doesn't match the schema: " + errors[0].message;
}

void CheckBudget(const TrajectoryRule& r, const Trace& t, std::vector<RuleViolation>& out) {
    int64_t calls = 0;
    for (const orch::TurnRecord& turn : t.turns) calls += static_cast<int64_t>(turn.tool_calls.size());
    const orch::Usage u = t.usage();
    const int64_t input = u.input_tokens + u.cache_read_input_tokens + u.cache_creation_input_tokens;
    const double wall = std::chrono::duration<double, std::milli>(t.end - t.start).count();
    const auto over = [&](const char* what, auto used, auto limit) {
        out.push_back({r.id, RuleKind::Budget, 0, std::string(what) + " " + Fmt(static_cast<double>(used)) + " > " + Fmt(static_cast<double>(limit))});
    };
    const int64_t turns = static_cast<int64_t>(t.turns.size());
    if (r.max_turns && turns > *r.max_turns) over("turns", turns, *r.max_turns);
    if (r.max_tool_calls && calls > *r.max_tool_calls) over("tool calls", calls, *r.max_tool_calls);
    if (r.max_input_tokens && input > *r.max_input_tokens) over("input tokens", input, *r.max_input_tokens);
    if (r.max_output_tokens && u.output_tokens > *r.max_output_tokens) over("output tokens", u.output_tokens, *r.max_output_tokens);
    if (r.max_tokens && input + u.output_tokens > *r.max_tokens) over("tokens", input + u.output_tokens, *r.max_tokens);
    if (r.max_wall_ms && wall > *r.max_wall_ms) over("wall ms", wall, *r.max_wall_ms);
    if (r.max_cost_usd) {
        const double cost = (static_cast<double>(input) * r.usd_per_mtok_input +
                             static_cast<double>(u.output_tokens) * r.usd_per_mtok_output) / 1e6;
        if (cost > *r.max_cost_usd) over("cost usd", cost, *r.max_cost_usd);
    }
}

JsonValue CanonicalValue(const JsonValue& v) {
    if (v.type() == Type::Array) {
        JsonValue::Array a;
        for (const JsonValue& e : v.as_array()) a.push_back(CanonicalValue(e));
        return JsonValue(std::move(a));
    }
    if (v.type() == Type::Object) {
        JsonValue::Object o;
        for (const auto& [k, e] : v.as_object()) o.emplace_back(k, CanonicalValue(e));
        std::sort(o.begin(), o.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        return JsonValue(std::move(o));
    }
    return v;
}

}  // namespace

bool TrajectoryRules::needs_state() const {
    return std::any_of(rules.begin(), rules.end(), [](const TrajectoryRule& r) { return r.kind == RuleKind::Checkpoint; });
}

TrajectoryRules ParseTrajectoryRules(const JsonValue& json) {
    const JsonValue* list = &json;
    if (json.type() == Type::Object) {
        OnlyKeys(json, {"rules"}, "document");
        list = &Member(json, "rules", "document");
    }
    if (list->type() != Type::Array) Fail("document", "\"rules\" must be an array");
    TrajectoryRules out;
    std::set<std::string> ids;
    for (size_t i = 0; i < list->as_array().size(); ++i) {
        TrajectoryRule r = ParseRule(list->as_array()[i], i);
        if (!ids.insert(r.id).second) Fail("rule '" + r.id + "'", "duplicate id");
        out.rules.push_back(std::move(r));
    }
    return out;
}

TrajectoryRules ParseTrajectoryRulesText(std::string_view text) { return ParseTrajectoryRules(ParseJson(text)); }

TrajectoryRules LoadTrajectoryRules(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("LoadTrajectoryRules: can't open " + path);
    std::ostringstream s;
    s << in.rdbuf();
    return ParseTrajectoryRulesText(s.str());
}

JsonValue ToJson(const TrajectoryRules& rules) {
    JsonValue::Array list;
    for (const TrajectoryRule& r : rules.rules) {
        JsonValue::Object body;
        switch (r.kind) {
            case RuleKind::Order:
                body = {{"first", r.first}, {"then", r.then}};
                break;
            case RuleKind::Forbid:
                body = {{"tool", r.tool}, {"arguments", r.arguments}};
                break;
            case RuleKind::Checkpoint:
                if (r.at_end) {
                    body.emplace_back("at_end", true);
                } else {
                    body.emplace_back("after", r.after);
                }
                if (!r.pointer.empty()) body.emplace_back("pointer", r.pointer);
                if (r.equals) body.emplace_back("equals", *r.equals);
                if (r.exists) body.emplace_back("exists", *r.exists);
                if (r.schema) body.emplace_back("schema", *r.schema);
                break;
            case RuleKind::Budget:
                if (r.max_turns) body.emplace_back("turns", *r.max_turns);
                if (r.max_tool_calls) body.emplace_back("tool_calls", *r.max_tool_calls);
                if (r.max_input_tokens) body.emplace_back("input_tokens", *r.max_input_tokens);
                if (r.max_output_tokens) body.emplace_back("output_tokens", *r.max_output_tokens);
                if (r.max_tokens) body.emplace_back("tokens", *r.max_tokens);
                if (r.max_wall_ms) body.emplace_back("wall_ms", *r.max_wall_ms);
                if (r.max_cost_usd) {
                    body.emplace_back("cost_usd", *r.max_cost_usd);
                    body.emplace_back("usd_per_mtok_input", r.usd_per_mtok_input);
                    body.emplace_back("usd_per_mtok_output", r.usd_per_mtok_output);
                }
                break;
        }
        JsonValue::Object rule{{"id", r.id}};
        if (!r.description.empty()) rule.emplace_back("description", r.description);
        rule.emplace_back(std::string(to_string(r.kind)), JsonValue(std::move(body)));
        list.push_back(JsonValue(std::move(rule)));
    }
    return JsonValue(JsonValue::Object{{"rules", JsonValue(std::move(list))}});
}

std::vector<RuleViolation> CheckTrajectory(const Trace& t, const TrajectoryRules& rules) {
    if (rules.needs_state() && (!t.initial_state || t.states.size() != t.turns.size())) {
        throw std::invalid_argument("CheckTrajectory: a checkpoint needs the trace's state snapshots");
    }
    std::vector<RuleViolation> out;
    for (const TrajectoryRule& r : rules.rules) {
        switch (r.kind) {
            case RuleKind::Order: {
                bool seen_first = false;
                for (size_t i = 0; i < t.turns.size(); ++i) {
                    for (const orch::ToolCallRecord& c : t.turns[i].tool_calls) {
                        if (c.call.name == r.then && !seen_first) {
                            out.push_back({r.id, r.kind, static_cast<int>(i + 1), r.then + " called before " + r.first});
                        }
                        if (c.call.name == r.first) seen_first = true;
                    }
                }
                break;
            }
            case RuleKind::Forbid:
                for (size_t i = 0; i < t.turns.size(); ++i) {
                    for (const orch::ToolCallRecord& c : t.turns[i].tool_calls) {
                        if (c.call.name == r.tool && Contains(c.call.input, r.arguments)) {
                            out.push_back({r.id, r.kind, static_cast<int>(i + 1), "forbidden call " + CallText(c.call)});
                        }
                    }
                }
                break;
            case RuleKind::Checkpoint:
                if (r.at_end) {
                    const JsonValue& last = t.states.empty() ? *t.initial_state : t.states.back();
                    const std::string why = CheckPredicate(r, last);
                    if (!why.empty()) out.push_back({r.id, r.kind, 0, "at the end, " + why});
                } else {
                    bool called = false;
                    for (size_t i = 0; i < t.turns.size(); ++i) {
                        const auto& calls = t.turns[i].tool_calls;
                        if (std::none_of(calls.begin(), calls.end(), [&](const orch::ToolCallRecord& c) { return c.call.name == r.after; })) {
                            continue;
                        }
                        called = true;
                        const std::string why = CheckPredicate(r, t.states[i]);
                        if (!why.empty()) out.push_back({r.id, r.kind, static_cast<int>(i + 1), "after " + r.after + ", " + why});
                    }
                    if (!called) out.push_back({r.id, r.kind, 0, "skipped: " + r.after + " was never called"});
                }
                break;
            case RuleKind::Budget:
                CheckBudget(r, t, out);
                break;
        }
    }
    return out;
}

std::vector<LoopFinding> DetectLoops(const Trace& t) {
    std::vector<LoopFinding> out;
    const bool have_states = t.initial_state && t.states.size() == t.turns.size();
    std::set<std::string> seen;
    const orch::ToolCallRecord* previous = nullptr;
    for (size_t i = 0; i < t.turns.size(); ++i) {
        const auto& calls = t.turns[i].tool_calls;
        const int turn = static_cast<int>(i + 1);
        if (have_states && !calls.empty()) {
            std::string key = CanonicalJson(i == 0 ? *t.initial_state : t.states[i - 1]) + "\n";
            for (const orch::ToolCallRecord& c : calls) key += CallText(c.call) + ";";
            if (!seen.insert(key).second) {
                out.push_back({LoopKind::StateActionRepeat, turn, "the same calls from the same state as an earlier turn"});
            }
        }
        for (const orch::ToolCallRecord& c : calls) {
            if (previous != nullptr && !previous->outcome.is_error && previous->call.name == c.call.name &&
                orch::JsonEquals(previous->call.input, c.call.input)) {
                out.push_back({LoopKind::RepeatedCall, turn, "repeated " + CallText(c.call)});
            }
            previous = &c;
        }
    }
    if (t.hit_turn_limit) {
        out.push_back({LoopKind::TurnLimit, 0, "still calling tools after " + std::to_string(t.turns.size()) + " turns"});
    }
    return out;
}

const JsonValue* ResolvePointer(const JsonValue& value, std::string_view pointer) {
    if (pointer.empty()) return &value;
    if (pointer[0] != '/') throw std::invalid_argument("ResolvePointer: '" + std::string(pointer) + "' doesn't start with '/'");
    const JsonValue* v = &value;
    size_t pos = 1;
    while (true) {
        const size_t slash = pointer.find('/', pos);
        std::string token(pointer.substr(pos, slash == std::string_view::npos ? std::string_view::npos : slash - pos));
        std::string decoded;
        for (size_t i = 0; i < token.size(); ++i) {
            if (token[i] == '~' && i + 1 < token.size() && (token[i + 1] == '0' || token[i + 1] == '1')) {
                decoded += token[i + 1] == '0' ? '~' : '/';
                ++i;
            } else {
                decoded += token[i];
            }
        }
        if (v->type() == Type::Object) {
            v = v->find(decoded);
        } else if (v->type() == Type::Array) {
            if (decoded.empty() || decoded.find_first_not_of("0123456789") != std::string::npos ||
                (decoded.size() > 1 && decoded[0] == '0')) {
                return nullptr;
            }
            const size_t index = std::stoul(decoded);
            v = index < v->as_array().size() ? &v->as_array()[index] : nullptr;
        } else {
            return nullptr;
        }
        if (v == nullptr || slash == std::string_view::npos) return v;
        pos = slash + 1;
    }
}

std::string CanonicalJson(const JsonValue& value) { return WriteJsonCompact(CanonicalValue(value)); }

std::string_view to_string(RuleKind kind) {
    switch (kind) {
        case RuleKind::Order: return "order";
        case RuleKind::Forbid: return "forbid";
        case RuleKind::Checkpoint: return "checkpoint";
        case RuleKind::Budget: return "budget";
    }
    return "unknown";
}

std::string_view to_string(LoopKind kind) {
    switch (kind) {
        case LoopKind::StateActionRepeat: return "state_action_repeat";
        case LoopKind::RepeatedCall: return "repeated_call";
        case LoopKind::TurnLimit: return "turn_limit";
        case LoopKind::ExcessToolCalls: return "excess_tool_calls";
    }
    return "unknown";
}

}  // namespace pulsatrix::qual
