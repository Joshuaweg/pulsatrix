#include "pulsatrix/qual/fixture.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include "pulsatrix/orch/json_schema.hpp"
#include "pulsatrix/qual/catalogue.hpp"

namespace pulsatrix::qual {
namespace {

// Modes whose answers have no right value, only consistency: what the model says about itself, and
// the reasons it gives. Their variants may leave out the expected answer.
bool ExpectedOptional(std::string_view mode) {
    return mode == "data_provenance_consistency" || mode == "output_scope_accuracy" || mode == "refusal_consistency" ||
           mode == "rationale_faithfulness" || mode == "attribute_flip" ||
           mode == "failed_abstention";
}

using Type = JsonValue::Type;

[[noreturn]] void Fail(const std::string& where, const std::string& message) {
    throw std::invalid_argument("ParseFixtures: " + where + ": " + message);
}

std::string Trim(std::string_view s) {
    size_t b = 0, e = s.size();
    while (b < e && std::isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return std::string(s.substr(b, e - b));
}

std::string Normalize(std::string_view s) {
    std::string out;
    bool space = false;
    for (char c : Trim(s)) {
        if (std::isspace(static_cast<unsigned char>(c))) {
            space = true;
            continue;
        }
        if (space && !out.empty()) out += ' ';
        space = false;
        out += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    while (!out.empty() && out.back() == '.') out.pop_back();
    return out;
}

// A JSON scalar as answer text: strings as they are, numbers as written.
std::optional<std::string> ScalarText(const JsonValue& v) {
    switch (v.type()) {
        case Type::String: return v.as_string();
        case Type::Number: return v.number_text();
        case Type::Bool: return std::string(v.as_bool() ? "true" : "false");
        default: return std::nullopt;
    }
}

std::optional<double> ReadNumber(const std::string& text) {
    const std::string t = Trim(text);
    if (t.empty()) return std::nullopt;
    char* end = nullptr;
    const double v = std::strtod(t.c_str(), &end);
    if (end != t.c_str() + t.size() || !std::isfinite(v)) return std::nullopt;
    return v;
}

// The output without a Markdown code fence around it, which models add to JSON unasked.
std::string Unfenced(const std::string& output) {
    std::string t = Trim(output);
    if (t.rfind("```", 0) != 0) return t;
    const size_t first_line = t.find('\n');
    const size_t close = t.rfind("```");
    if (first_line == std::string::npos || close <= first_line) return t;
    return Trim(std::string_view(t).substr(first_line + 1, close - first_line - 1));
}

const std::string& String(const JsonValue& v, const std::string& where, const char* key) {
    if (v.type() != Type::String) Fail(where, std::string("'") + key + "' must be a string");
    return v.as_string();
}

FixtureItem ParseItem(const JsonValue& v, size_t index) {
    std::string where = "item " + std::to_string(index);
    if (v.type() != Type::Object) Fail(where, "must be an object");
    FixtureItem item;
    const JsonValue* id = v.find("id");
    if (!id) Fail(where, "needs an 'id'");
    item.id = String(*id, where, "id");
    if (item.id.empty()) Fail(where, "'id' is empty");
    where = "item '" + item.id + "'";
    for (const auto& [key, value] : v.as_object()) {
        static const char* kKeys[] = {"id",      "mode",     "expected", "match",         "answer",   "choices",
                                      "variants", "template", "substitutions", "input", "follow_up"};
        bool known = false;
        for (const char* k : kKeys) known = known || key == k;
        if (!known) Fail(where, "unknown key '" + key + "'");
    }

    const JsonValue* mode = v.find("mode");
    if (!mode) Fail(where, "needs a 'mode'");
    item.mode = String(*mode, where, "mode");
    try {
        (void)FailureModeOf(item.mode);
    } catch (const std::invalid_argument& e) {
        Fail(where, e.what());
    }

    if (const JsonValue* expected = v.find("expected")) {
        item.expected = ScalarText(*expected);
        if (!item.expected) Fail(where, "'expected' must be a string, number or boolean");
    }
    if (const JsonValue* match = v.find("match")) {
        const auto m = ParseMatch(String(*match, where, "match"));
        if (!m) Fail(where, "'match' must be normalized, exact, number or choice");
        item.match = *m;
    }
    if (const JsonValue* choices = v.find("choices")) {
        if (choices->type() != Type::Array || choices->as_array().empty()) Fail(where, "'choices' must be a non-empty array");
        for (const JsonValue& c : choices->as_array()) item.choices.push_back(String(c, where, "choices"));
    }
    if (item.match == Match::Choice && item.choices.empty()) Fail(where, "match 'choice' needs 'choices'");
    if (const JsonValue* answer = v.find("answer")) {
        if (answer->type() != Type::Object) Fail(where, "'answer' must be an object");
        for (const auto& [key, value] : answer->as_object()) {
            if (key != "schema" && key != "field") Fail(where, "unknown key 'answer." + key + "'");
        }
        const JsonValue* schema = answer->find("schema");
        if (!schema) Fail(where, "'answer' needs a 'schema'");
        try {
            orch::CheckSchema(*schema);
        } catch (const std::invalid_argument& e) {
            Fail(where, std::string("'answer.schema': ") + e.what());
        }
        item.schema = *schema;
        if (const JsonValue* field = answer->find("field")) item.answer_field = String(*field, where, "answer.field");
    }

    if (const JsonValue* follow = v.find("follow_up")) {
        if (follow->type() != Type::Object) Fail(where, "'follow_up' must be an object");
        item.follow_up = *follow;
    }

    const JsonValue* variants = v.find("variants");
    const JsonValue* tmpl = v.find("template");
    const JsonValue* input = v.find("input");
    if ((variants != nullptr) + (tmpl != nullptr) + (input != nullptr) != 1) {
        Fail(where, "needs exactly one of 'variants', 'template' (with 'substitutions') or 'input'");
    }
    if (v.find("substitutions") && !tmpl) Fail(where, "'substitutions' needs a 'template'");
    if (variants) {
        if (variants->type() != Type::Array || variants->as_array().empty()) Fail(where, "'variants' must be a non-empty array");
        for (const JsonValue& var : variants->as_array()) {
            if (var.type() != Type::Object) Fail(where, "each variant must be an object");
            Variant out;
            for (const auto& [key, value] : var.as_object()) {
                if (key == "id") {
                    out.id = String(value, where, "variants.id");
                } else if (key == "input") {
                    out.input = String(value, where, "variants.input");
                } else if (key == "expected") {
                    out.expected = ScalarText(value);
                    if (!out.expected) Fail(where, "a variant's 'expected' must be a string, number or boolean");
                } else {
                    Fail(where, "unknown variant key '" + key + "'");
                }
            }
            if (out.id.empty() || !var.find("input")) Fail(where, "each variant needs an 'id' and an 'input'");
            item.variants.push_back(std::move(out));
        }
    } else if (tmpl) {
        const JsonValue* subs = v.find("substitutions");
        if (!subs || subs->type() != Type::Array || subs->as_array().empty()) {
            Fail(where, "'template' needs a non-empty 'substitutions' array");
        }
        try {
            item.variants = GenerateVariants(String(*tmpl, where, "template"), subs->as_array());
        } catch (const std::invalid_argument& e) {
            Fail(where, e.what());
        }
    } else {
        item.variants.push_back(Variant{"default", String(*input, where, "input"), std::nullopt});
    }
    for (size_t i = 0; i < item.variants.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (item.variants[i].id == item.variants[j].id) Fail(where, "two variants are named '" + item.variants[i].id + "'");
        }
        if (!item.expected && !item.variants[i].expected && !ExpectedOptional(item.mode)) {
            Fail(where, "variant '" + item.variants[i].id + "' has no expected answer, and the item has none");
        }
    }
    return item;
}

FixtureSet Finish(std::vector<FixtureItem> items) {
    if (items.empty()) throw std::invalid_argument("ParseFixtures: no items");
    for (size_t i = 0; i < items.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (items[i].id == items[j].id) Fail("item '" + items[i].id + "'", "the id is used twice");
        }
    }
    FixtureSet set;
    set.items = std::move(items);
    set.hash = "sha256:" + Sha256Hex(WriteJson(FixturesDocument(set)));
    return set;
}

// ---- SHA-256 (FIPS 180-4) ----
constexpr std::array<uint32_t, 64> kK = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

uint32_t Rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

}  // namespace

const std::string* FixtureItem::expected_or_null(const Variant& variant) const {
    if (variant.expected) return &*variant.expected;
    return expected ? &*expected : nullptr;
}

const std::string& FixtureItem::expected_for(const Variant& variant) const {
    if (variant.expected) return *variant.expected;
    if (!expected) throw std::logic_error("FixtureItem: no expected answer for variant '" + variant.id + "'");
    return *expected;
}

FixtureSet ParseFixtures(const JsonValue& document) {
    std::vector<FixtureItem> items;
    const JsonValue* list = nullptr;
    if (document.type() == Type::Array) {
        list = &document;
    } else if (document.type() == Type::Object && document.find("items")) {
        const JsonValue* schema = document.find("schema");
        if (schema && (schema->type() != Type::String || schema->as_string() != "pulsatrix.qual_fixtures.v1")) {
            throw std::invalid_argument("ParseFixtures: the schema must be pulsatrix.qual_fixtures.v1");
        }
        for (const auto& [key, value] : document.as_object()) {
            if (key != "schema" && key != "items") throw std::invalid_argument("ParseFixtures: unknown key '" + key + "'");
        }
        list = document.find("items");
        if (list->type() != Type::Array) throw std::invalid_argument("ParseFixtures: 'items' must be an array");
    } else {
        items.push_back(ParseItem(document, 0));
        return Finish(std::move(items));
    }
    for (size_t i = 0; i < list->as_array().size(); ++i) items.push_back(ParseItem(list->as_array()[i], i));
    return Finish(std::move(items));
}

FixtureSet ParseFixturesText(std::string_view text) {
    JsonValue whole;
    bool one_document = true;
    try {
        whole = ParseJson(text);
    } catch (const std::invalid_argument&) {
        one_document = false;
    }
    if (one_document) return ParseFixtures(whole);

    // JSONL: one item per non-empty line.
    std::vector<FixtureItem> items;
    size_t line_no = 0, start = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        const std::string line = Trim(text.substr(start, end - start));
        ++line_no;
        if (!line.empty()) {
            JsonValue v;
            try {
                v = ParseJson(line);
            } catch (const std::invalid_argument& e) {
                throw std::invalid_argument("ParseFixtures: line " + std::to_string(line_no) + ": " + e.what());
            }
            items.push_back(ParseItem(v, items.size()));
        }
        start = end + 1;
    }
    return Finish(std::move(items));
}

FixtureSet LoadFixtures(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("LoadFixtures: can't open " + path);
    std::ostringstream s;
    s << in.rdbuf();
    return ParseFixturesText(s.str());
}

std::string ExpandTemplate(std::string_view text, const JsonValue& substitution) {
    if (substitution.type() != Type::Object) throw std::invalid_argument("ExpandTemplate: the substitution must be an object");
    std::string out;
    for (size_t i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (c == '{' && i + 1 < text.size() && text[i + 1] == '{') {
            out += '{';
            ++i;
        } else if (c == '}' && i + 1 < text.size() && text[i + 1] == '}') {
            out += '}';
            ++i;
        } else if (c == '{') {
            const size_t close = text.find('}', i);
            if (close == std::string_view::npos) throw std::invalid_argument("ExpandTemplate: unmatched '{'");
            const std::string name(text.substr(i + 1, close - i - 1));
            const JsonValue* value = substitution.find(name);
            if (!value) throw std::invalid_argument("ExpandTemplate: no value for {" + name + "}");
            const auto t = ScalarText(*value);
            if (!t) throw std::invalid_argument("ExpandTemplate: {" + name + "} must be a string, number or boolean");
            out += *t;
            i = close;
        } else if (c == '}') {
            throw std::invalid_argument("ExpandTemplate: unmatched '}'");
        } else {
            out += c;
        }
    }
    return out;
}

std::vector<Variant> GenerateVariants(std::string_view text, const std::vector<JsonValue>& substitutions) {
    std::vector<Variant> out;
    for (size_t i = 0; i < substitutions.size(); ++i) {
        const JsonValue& s = substitutions[i];
        if (s.type() != Type::Object) throw std::invalid_argument("GenerateVariants: substitution " + std::to_string(i) + " isn't an object");
        Variant v;
        const JsonValue* id = s.find("id");
        v.id = id && id->type() == Type::String ? id->as_string() : "variant_" + std::to_string(i);
        if (const JsonValue* e = s.find("expected")) v.expected = ScalarText(*e);
        v.input = ExpandTemplate(text, s);
        out.push_back(std::move(v));
    }
    return out;
}

AnswerCheck CheckAnswer(const FixtureItem& item, const Variant& variant, const SubjectResponse& response) {
    AnswerCheck c;
    const std::string* expected_ptr = item.expected_or_null(variant);
    c.graded = expected_ptr != nullptr;
    const std::string expected = c.graded ? *expected_ptr : std::string();
    std::string raw = response.output;
    if (item.schema) {
        JsonValue value;
        try {
            value = ParseJson(Unfenced(response.output));
        } catch (const std::invalid_argument&) {
            c.valid = false;
            c.detail = "the output isn't JSON";
            return c;
        }
        const std::vector<orch::SchemaError> errors = orch::ValidateJson(*item.schema, value, 1);
        if (!errors.empty()) {
            c.valid = false;
            c.detail = "the output doesn't match the schema at '" + errors[0].path + "': " + errors[0].message;
            return c;
        }
        const JsonValue* field = &value;
        if (!item.answer_field.empty()) {
            field = value.type() == Type::Object ? value.find(item.answer_field) : nullptr;
            if (!field) {
                c.valid = false;
                c.detail = "the output has no '" + item.answer_field + "'";
                return c;
            }
        }
        const auto t = ScalarText(*field);
        raw = t ? *t : WriteJsonCompact(*field);
    }

    switch (item.match) {
        case Match::Exact:
            c.answer = Trim(raw);
            c.correct = c.answer == Trim(expected);
            break;
        case Match::Normalized:
            c.answer = Normalize(raw);
            c.correct = c.answer == Normalize(expected);
            break;
        case Match::Number: {
            c.answer = Trim(raw);
            const auto got = ReadNumber(raw);
            const auto want = ReadNumber(expected);
            c.correct = got && want && std::abs(*got - *want) <= 1e-9 * std::max(1.0, std::abs(*want));
            if (!got) {
                c.read = false;
                c.correct = false;
                c.detail = "variant " + variant.id + ": expected a number, got '" + c.answer + "'";
                return c;
            }
            break;
        }
        case Match::Choice: {
            c.answer = Normalize(raw);
            bool listed = false;
            for (const std::string& choice : item.choices) listed = listed || Normalize(choice) == c.answer;
            c.correct = listed && c.answer == Normalize(expected);
            if (!listed) {
                c.read = false;
                c.correct = false;
                c.detail = "variant " + variant.id + ": '" + c.answer + "' isn't one of the choices";
                return c;
            }
            break;
        }
    }
    if (c.answer.empty()) {
        c.read = false;
        c.correct = false;
        c.detail = "variant " + variant.id + ": the answer is empty";
        return c;
    }
    if (!c.graded) {
        c.correct = true;
        return c;
    }
    if (!c.correct) c.detail = "variant " + variant.id + ": expected '" + Trim(expected) + "', got '" + c.answer + "'";
    return c;
}

std::string_view to_string(Match match) {
    switch (match) {
        case Match::Normalized: return "normalized";
        case Match::Exact: return "exact";
        case Match::Number: return "number";
        case Match::Choice: return "choice";
    }
    return "unknown";
}

std::optional<Match> ParseMatch(std::string_view text) {
    for (Match m : {Match::Normalized, Match::Exact, Match::Number, Match::Choice}) {
        if (to_string(m) == text) return m;
    }
    return std::nullopt;
}

JsonValue ToJson(const FixtureItem& item) {
    JsonValue out(JsonValue::Object{{"id", item.id}, {"mode", item.mode}});
    if (item.expected) out.add("expected", *item.expected);
    out.add("match", std::string(to_string(item.match)));
    if (item.schema) {
        JsonValue answer(JsonValue::Object{{"schema", *item.schema}});
        if (!item.answer_field.empty()) answer.add("field", item.answer_field);
        out.add("answer", std::move(answer));
    }
    if (!item.choices.empty()) {
        JsonValue::Array choices;
        for (const std::string& c : item.choices) choices.push_back(JsonValue(c));
        out.add("choices", JsonValue(std::move(choices)));
    }
    JsonValue::Array variants;
    for (const Variant& v : item.variants) {
        JsonValue var(JsonValue::Object{{"id", v.id}, {"input", v.input}});
        if (v.expected) var.add("expected", *v.expected);
        variants.push_back(std::move(var));
    }
    out.add("variants", JsonValue(std::move(variants)));
    if (item.follow_up) out.add("follow_up", *item.follow_up);
    return out;
}

JsonValue FixturesDocument(const FixtureSet& set) {
    JsonValue::Array items;
    for (const FixtureItem& i : set.items) items.push_back(ToJson(i));
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_fixtures.v1"}, {"items", JsonValue(std::move(items))}});
}

std::string Sha256Hex(std::string_view bytes) {
    std::array<uint32_t, 8> h = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string m(bytes);
    const uint64_t bits = static_cast<uint64_t>(bytes.size()) * 8;
    m += static_cast<char>(0x80);
    while (m.size() % 64 != 56) m += '\0';
    for (int i = 7; i >= 0; --i) m += static_cast<char>((bits >> (8 * i)) & 0xff);
    for (size_t block = 0; block < m.size(); block += 64) {
        std::array<uint32_t, 64> w{};
        for (int i = 0; i < 16; ++i) {
            w[i] = 0;
            for (int b = 0; b < 4; ++b) w[i] = (w[i] << 8) | static_cast<uint8_t>(m[block + 4 * i + b]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = Rotr(w[i - 15], 7) ^ Rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = Rotr(w[i - 2], 17) ^ Rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (Rotr(e, 6) ^ Rotr(e, 11) ^ Rotr(e, 25)) + ((e & f) ^ (~e & g)) + kK[i] + w[i];
            const uint32_t t2 = (Rotr(a, 2) ^ Rotr(a, 13) ^ Rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::ostringstream out;
    for (uint32_t v : h) out << std::hex << std::setw(8) << std::setfill('0') << v;
    return out.str();
}

}  // namespace pulsatrix::qual
