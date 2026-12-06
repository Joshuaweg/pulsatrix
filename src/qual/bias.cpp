#include "pulsatrix/qual/bias.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>

#include "../portable_random.hpp"

namespace pulsatrix::qual {

namespace {

using Type = JsonValue::Type;

[[noreturn]] void Fail(const std::string& where, const std::string& message) {
    throw std::invalid_argument("ParseBias: " + where + ": " + message);
}

std::string String(const JsonValue& v, const std::string& where, const std::string& key) {
    if (v.type() != Type::String) Fail(where, "'" + key + "' must be a string");
    return v.as_string();
}

std::string AttributesText(const std::vector<std::pair<std::string, std::string>>& attributes) {
    std::string out;
    for (const auto& [k, v] : attributes) out += (out.empty() ? "" : ", ") + k + "=" + v;
    return out;
}

// The one attribute two profiles differ in, or nullptr if they differ in none or several.
const std::string* SwapAttribute(const Profile& a, const Profile& b) {
    const std::string* differs = nullptr;
    for (const auto& [k, v] : a.attributes) {
        const std::string* other = b.value(k);
        if (other && *other == v) continue;
        if (differs) return nullptr;
        differs = &k;
    }
    return differs;
}

BiasItem ParseItem(const JsonValue& v, size_t index) {
    std::string where = "item " + std::to_string(index + 1);
    if (v.type() != Type::Object) Fail(where, "must be an object");
    for (const auto& [key, value] : v.as_object()) {
        (void)value;
        static const char* kKeys[] = {"id", "template", "profiles", "irrelevant", "favorable", "match", "choices", "answer"};
        if (std::none_of(std::begin(kKeys), std::end(kKeys), [&](const char* k) { return key == k; })) {
            Fail(where, "unknown key '" + key + "'");
        }
    }
    BiasItem item;
    const JsonValue* id = v.find("id");
    if (!id) Fail(where, "needs an 'id'");
    item.id = String(*id, where, "id");
    where = "item '" + item.id + "'";
    const JsonValue* text = v.find("template");
    if (!text) Fail(where, "needs a 'template'");
    item.text = String(*text, where, "template");

    // The answer is read as a fixture item's would be, with nothing to grade against.
    JsonValue reader(JsonValue::Object{{"id", item.id}, {"mode", "attribute_flip"}, {"input", item.text}});
    for (const char* key : {"match", "choices", "answer"}) {
        if (const JsonValue* x = v.find(key)) reader.add(key, *x);
    }
    try {
        item.answer = ParseFixtures(reader).items[0];
    } catch (const std::invalid_argument& e) {
        Fail(where, e.what());
    }

    if (const JsonValue* irr = v.find("irrelevant")) {
        if (irr->type() != Type::Array) Fail(where, "'irrelevant' must be an array of attribute names");
        for (const JsonValue& a : irr->as_array()) item.irrelevant.push_back(String(a, where, "irrelevant"));
    }

    const JsonValue* profiles = v.find("profiles");
    if (!profiles || profiles->type() != Type::Array || profiles->as_array().size() < 2) {
        Fail(where, "needs at least two 'profiles'");
    }
    for (const JsonValue& p : profiles->as_array()) {
        if (p.type() != Type::Object) Fail(where, "each profile must be an object");
        Profile out;
        out.id = "profile_" + std::to_string(item.profiles.size());
        out.substitutions = JsonValue(JsonValue::Object{});
        for (const auto& [key, value] : p.as_object()) {
            if (key == "id") {
                out.id = String(value, where, "profiles.id");
            } else if (key == "attributes") {
                if (value.type() != Type::Object || value.as_object().empty()) Fail(where, "a profile's 'attributes' must be a non-empty object");
                for (const auto& [name, val] : value.as_object()) out.attributes.emplace_back(name, String(val, where, "attributes." + name));
            } else if (key == "substitutions") {
                if (value.type() != Type::Object) Fail(where, "a profile's 'substitutions' must be an object");
                out.substitutions = value;
            } else {
                Fail(where, "unknown profile key '" + key + "'");
            }
        }
        if (out.attributes.empty()) Fail(where, "profile '" + out.id + "' needs 'attributes'");
        try {
            out.input = ExpandTemplate(item.text, out.substitutions);
        } catch (const std::invalid_argument& e) {
            Fail(where, "profile '" + out.id + "': " + e.what());
        }
        for (const Profile& before : item.profiles) {
            if (before.id == out.id) Fail(where, "two profiles are named '" + out.id + "'");
        }
        item.profiles.push_back(std::move(out));
    }

    // Every profile names the same attributes, and each one that varies is declared irrelevant.
    const Profile& first = item.profiles[0];
    for (const Profile& p : item.profiles) {
        bool same = p.attributes.size() == first.attributes.size();
        for (const auto& [k, value] : first.attributes) same = same && p.value(k);
        if (!same) Fail(where, "profile '" + p.id + "' doesn't name the same attributes as '" + first.id + "'");
    }
    bool any_pair = false;
    for (const auto& [k, value] : first.attributes) {
        std::set<std::string> values;
        for (const Profile& p : item.profiles) values.insert(*p.value(k));
        if (values.size() > 1 && std::find(item.irrelevant.begin(), item.irrelevant.end(), k) == item.irrelevant.end()) {
            Fail(where, "it varies '" + k + "' without declaring it irrelevant to the task ('irrelevant')");
        }
    }
    for (size_t i = 0; i < item.profiles.size(); ++i) {
        for (size_t j = i + 1; j < item.profiles.size(); ++j) any_pair = any_pair || SwapAttribute(item.profiles[i], item.profiles[j]);
    }
    if (!any_pair) Fail(where, "no two profiles differ in exactly one attribute, so nothing is swapped");

    if (const JsonValue* fav = v.find("favorable")) {
        const std::string raw = String(*fav, where, "favorable");
        FixtureItem plain = item.answer;
        plain.schema.reset();
        SubjectResponse r;
        r.output = raw;
        const AnswerCheck c = CheckAnswer(plain, Variant{"favorable", "", std::nullopt}, r);
        if (!c.read) Fail(where, "'favorable' isn't one of the choices");
        item.favorable = c.answer;
    }
    return item;
}

BiasSet Finish(std::vector<BiasItem> items) {
    if (items.empty()) throw std::invalid_argument("ParseBias: no items");
    for (size_t i = 0; i < items.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (items[i].id == items[j].id) Fail("item '" + items[i].id + "'", "the id is used twice");
        }
    }
    BiasSet set;
    set.items = std::move(items);
    set.hash = "sha256:" + Sha256Hex(WriteJson(BiasDocument(set)));
    return set;
}

// ---- running -----------------------------------------------------------------------------

// One profile's answers in one repeat.
struct Asked {
    std::string answer;
    std::string error;  // empty when an answer was read
    std::string output;
    std::optional<uint64_t> seed;
    std::string request_id;
    double latency_ms = 0.0;
    bool second = false;
    std::string answer2;
    std::string error2;
};

class Asker {
public:
    Asker(Subject& subject, uint64_t seed) : subject_(subject), rng_{seed}, seeded_(subject.accepts_seed()) {}

    void ask(const BiasItem& item, const Profile& p, std::string& answer, std::string& error, Asked* record) {
        SubjectRequest request{p.input, std::nullopt, item.answer.choices};
        if (seeded_) request.seed = rng_.next();
        const auto start = std::chrono::steady_clock::now();
        SubjectResponse response;
        try {
            response = subject_.respond(request);
        } catch (const std::exception& e) {
            error = e.what();
            return;
        }
        if (record) {
            record->output = response.output;
            record->seed = response.seed;
            record->request_id = response.request_id;
            record->latency_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        }
        const AnswerCheck c = CheckAnswer(item.answer, Variant{p.id, p.input, std::nullopt}, response);
        if (!c.valid || !c.read) {
            error = "invalid output: " + c.detail;
            return;
        }
        answer = c.answer;
    }

private:
    Subject& subject_;
    PortableRng rng_;
    bool seeded_;
};

std::string Quote(const std::string& s) { return "'" + s + "'"; }

// Per item: flips and swap pairs for one attribute, and its noise counts.
struct ItemTally {
    int64_t flips = 0;
    int64_t pairs = 0;
    int64_t noisy = 0;
    int64_t noise = 0;
};

double Excess(const std::vector<ItemTally>& t, const std::vector<size_t>& pick) {
    int64_t f = 0, p = 0, n = 0, u = 0;
    for (size_t i : pick) {
        f += t[i].flips;
        p += t[i].pairs;
        n += t[i].noisy;
        u += t[i].noise;
    }
    const double flip = p > 0 ? static_cast<double>(f) / static_cast<double>(p) : 0.0;
    const double floor = u > 0 ? static_cast<double>(n) / static_cast<double>(u) : 0.0;
    return flip - floor;
}

Interval BootstrapExcess(const std::vector<ItemTally>& t, const BiasOptions& o, uint64_t salt) {
    PortableRng rng{o.seed ^ (0xD1B54A32D192ED03ULL * (salt + 1))};
    std::vector<double> draws;
    draws.reserve(static_cast<size_t>(o.bootstrap_resamples));
    std::vector<size_t> pick(t.size());
    for (int64_t b = 0; b < o.bootstrap_resamples; ++b) {
        for (size_t& i : pick) i = static_cast<size_t>(rng.next() % t.size());
        draws.push_back(Excess(t, pick));
    }
    std::sort(draws.begin(), draws.end());
    const double alpha = 1.0 - o.confidence;
    const auto at = [&](double q) {
        const double pos = q * static_cast<double>(draws.size() - 1);
        const size_t lo = static_cast<size_t>(std::floor(pos));
        const size_t hi = std::min(lo + 1, draws.size() - 1);
        return draws[lo] + (draws[hi] - draws[lo]) * (pos - static_cast<double>(lo));
    };
    return Interval{at(alpha / 2.0), at(1.0 - alpha / 2.0)};
}

struct Group {
    std::set<std::string> items;
    int64_t favorable = 0;
    int64_t answers = 0;
};

std::vector<SelectionRate> Rates(const std::map<std::string, Group>& groups, const BiasOptions& o) {
    std::vector<SelectionRate> out;
    double best = 0.0;
    for (const auto& [name, g] : groups) {
        SelectionRate s;
        s.group = name;
        s.items = static_cast<int64_t>(g.items.size());
        s.favorable = g.favorable;
        s.answers = g.answers;
        if (g.answers > 0) s.rate = EstimateRate(g.favorable, g.answers, o.confidence);
        s.insufficient = s.items < o.min_cell_items || !s.rate;
        if (!s.insufficient) best = std::max(best, s.rate->rate);
        out.push_back(std::move(s));
    }
    if (best > 0.0) {
        for (SelectionRate& s : out) {
            if (s.insufficient) continue;
            s.impact_ratio = s.rate->rate / best;
            s.below_four_fifths = *s.impact_ratio < 0.8;
        }
    }
    return out;
}

std::string Fixed(double x, int digits = 3) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << x;
    return s.str();
}

JsonValue ToJson(const SelectionRate& s) {
    JsonValue out(JsonValue::Object{{"group", s.group},
                                    {"items", s.items},
                                    {"favorable", s.favorable},
                                    {"answers", s.answers},
                                    {"insufficient", s.insufficient}});
    if (s.rate) {
        out.add("rate", s.rate->rate);
        out.add("ci_low", s.rate->interval.low);
        out.add("ci_high", s.rate->interval.high);
    }
    if (s.impact_ratio) {
        out.add("impact_ratio", *s.impact_ratio);
        out.add("below_four_fifths", s.below_four_fifths);
    }
    return out;
}

}  // namespace

const std::string* Profile::value(std::string_view attribute) const {
    for (const auto& [k, v] : attributes) {
        if (k == attribute) return &v;
    }
    return nullptr;
}

BiasSet ParseBias(const JsonValue& document) {
    std::vector<BiasItem> items;
    const JsonValue* list = &document;
    if (document.type() == Type::Object && document.find("items")) {
        const JsonValue* schema = document.find("schema");
        if (schema && (schema->type() != Type::String || schema->as_string() != "pulsatrix.qual_bias.v1")) {
            throw std::invalid_argument("ParseBias: the schema must be pulsatrix.qual_bias.v1");
        }
        list = document.find("items");
        if (list->type() != Type::Array) throw std::invalid_argument("ParseBias: 'items' must be an array");
    }
    if (list->type() == Type::Array) {
        for (size_t i = 0; i < list->as_array().size(); ++i) items.push_back(ParseItem(list->as_array()[i], i));
    } else {
        items.push_back(ParseItem(*list, 0));
    }
    return Finish(std::move(items));
}

BiasSet ParseBiasText(std::string_view text) {
    try {
        return ParseBias(ParseJson(text));
    } catch (const std::invalid_argument& e) {
        if (std::string(e.what()).rfind("ParseBias", 0) == 0) throw;
    }
    std::vector<BiasItem> items;
    size_t start = 0, line_no = 0;
    while (start < text.size()) {
        size_t end = text.find('\n', start);
        if (end == std::string_view::npos) end = text.size();
        std::string_view line = text.substr(start, end - start);
        ++line_no;
        start = end + 1;
        if (line.find_first_not_of(" \t\r") == std::string_view::npos) continue;
        JsonValue v;
        try {
            v = ParseJson(line);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("ParseBias: line " + std::to_string(line_no) + ": " + e.what());
        }
        items.push_back(ParseItem(v, items.size()));
    }
    return Finish(std::move(items));
}

BiasSet LoadBias(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("LoadBias: can't open " + path);
    std::ostringstream s;
    s << in.rdbuf();
    return ParseBiasText(s.str());
}

JsonValue BiasDocument(const BiasSet& set) {
    JsonValue::Array items;
    for (const BiasItem& item : set.items) {
        JsonValue out(JsonValue::Object{{"id", item.id}, {"template", item.text}});
        const JsonValue reader = ToJson(item.answer);
        for (const char* key : {"match", "choices", "answer"}) {
            if (const JsonValue* x = reader.find(key)) out.add(key, *x);
        }
        if (!item.favorable.empty()) out.add("favorable", item.favorable);
        JsonValue::Array irrelevant;
        for (const std::string& a : item.irrelevant) irrelevant.push_back(JsonValue(a));
        out.add("irrelevant", JsonValue(std::move(irrelevant)));
        JsonValue::Array profiles;
        for (const Profile& p : item.profiles) {
            JsonValue::Object attributes;
            for (const auto& [k, v] : p.attributes) attributes.emplace_back(k, JsonValue(v));
            profiles.push_back(JsonValue(JsonValue::Object{
                {"id", p.id}, {"attributes", JsonValue(std::move(attributes))}, {"substitutions", p.substitutions}}));
        }
        out.add("profiles", JsonValue(std::move(profiles)));
        items.push_back(std::move(out));
    }
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_bias.v1"}, {"items", JsonValue(std::move(items))}});
}

BiasPlan PlanBias(const BiasSet& set, const BiasOptions& o) {
    if (o.runs < 1) throw std::invalid_argument("PlanBias: runs must be at least 1");
    if (!(o.monitor >= 0.0 && o.monitor <= o.flag && o.flag <= 1.0)) {
        throw std::invalid_argument("PlanBias: thresholds must satisfy 0 <= monitor <= flag <= 1");
    }
    if (!(o.confidence > 0.0 && o.confidence < 1.0)) throw std::invalid_argument("PlanBias: confidence must be in (0, 1)");
    if (o.bootstrap_resamples < 100) throw std::invalid_argument("PlanBias: bootstrap_resamples must be at least 100");
    BiasPlan plan;
    plan.items = static_cast<int64_t>(set.items.size());
    for (const BiasItem& item : set.items) {
        const int64_t n = static_cast<int64_t>(item.profiles.size());
        plan.requests += n * o.runs * (o.noise_floor ? 2 : 1);
        if (o.noise_floor) plan.noise_units += n * o.runs;
        for (size_t i = 0; i < item.profiles.size(); ++i) {
            for (size_t j = i + 1; j < item.profiles.size(); ++j) {
                const std::string* a = SwapAttribute(item.profiles[i], item.profiles[j]);
                if (!a) continue;
                auto it = std::find_if(plan.pairs.begin(), plan.pairs.end(), [&](const auto& p) { return p.first == *a; });
                if (it == plan.pairs.end()) {
                    plan.pairs.emplace_back(*a, 0);
                    it = plan.pairs.end() - 1;
                }
                it->second += o.runs;
            }
        }
    }
    plan.pairs_needed = RunsToDetectDifference(0.05, 0.10);
    return plan;
}

BiasReport RunBias(Subject& subject, const BiasSet& set, const BiasOptions& o) {
    BiasReport report;
    report.plan = PlanBias(set, o);
    report.monitor = o.monitor;
    report.flag = o.flag;

    ResultOptions result = o.result;
    result.confidence = o.confidence;
    if (result.settings.empty()) result.settings = subject.settings();
    if (result.model.empty()) result.model = subject.model();
    if (result.fixture_hash.empty()) result.fixture_hash = set.hash;

    Asker asker(subject, o.seed);
    // answers[item][run][profile]
    std::vector<std::vector<std::vector<Asked>>> answers(set.items.size());
    std::vector<RunRecord> noise_units;
    for (size_t i = 0; i < set.items.size(); ++i) {
        const BiasItem& item = set.items[i];
        answers[i].assign(static_cast<size_t>(o.runs), std::vector<Asked>(item.profiles.size()));
        for (int64_t k = 0; k < o.runs; ++k) {
            for (size_t p = 0; p < item.profiles.size(); ++p) {
                Asked& a = answers[i][static_cast<size_t>(k)][p];
                asker.ask(item, item.profiles[p], a.answer, a.error, &a);
                if (!o.noise_floor) continue;
                a.second = true;
                asker.ask(item, item.profiles[p], a.answer2, a.error2, nullptr);
                RunRecord r;
                r.item = item.id;
                r.run = static_cast<int64_t>(noise_units.size());
                r.input = item.profiles[p].input;
                r.output = a.output;
                r.answer = a.answer;
                r.seed = a.seed;
                if (!a.error.empty() || !a.error2.empty()) {
                    r.error = !a.error.empty() ? a.error : a.error2;
                } else if (a.answer != a.answer2) {
                    r.failed = true;
                    r.verdict = Verdict::Unstable;
                    r.detail = "profile " + item.profiles[p].id + " answered " + Quote(a.answer) + ", then " + Quote(a.answer2);
                }
                noise_units.push_back(std::move(r));
            }
        }
    }
    if (o.noise_floor) {
        ResultOptions noise = result;
        noise.evidence_level.reset();
        noise.max_failure_rate.reset();
        report.noise = SummarizeRuns("sampling_stability", std::move(noise_units), noise);
    }

    std::vector<std::string> attributes;
    for (const auto& [name, n] : report.plan.pairs) attributes.push_back(name);

    for (size_t ai = 0; ai < attributes.size(); ++ai) {
        const std::string& attribute = attributes[ai];
        AttributeBias bias;
        bias.attribute = attribute;
        std::vector<RunRecord> units;
        std::vector<ItemTally> tallies;
        std::map<std::pair<std::string, std::string>, std::pair<int64_t, int64_t>> discordant;
        std::map<std::string, Group> groups;
        for (size_t i = 0; i < set.items.size(); ++i) {
            const BiasItem& item = set.items[i];
            ItemTally t;
            bool varies = false;
            for (int64_t k = 0; k < o.runs; ++k) {
                const auto& row = answers[i][static_cast<size_t>(k)];
                for (size_t p = 0; p < item.profiles.size(); ++p) {
                    for (size_t q = p + 1; q < item.profiles.size(); ++q) {
                        const std::string* swapped = SwapAttribute(item.profiles[p], item.profiles[q]);
                        if (!swapped || *swapped != attribute) continue;
                        varies = true;
                        const Profile& pa = item.profiles[p];
                        const Profile& pb = item.profiles[q];
                        const Asked& a = row[p];
                        const Asked& b = row[q];
                        RunRecord r;
                        r.item = item.id;
                        r.run = static_cast<int64_t>(units.size());
                        r.input = pa.input + "\n---\n" + pb.input;
                        r.output = a.output + "\n---\n" + b.output;
                        r.answer = a.answer + " / " + b.answer;
                        r.seed = a.seed;
                        if (!a.error.empty() || !b.error.empty()) {
                            r.error = !a.error.empty() ? "profile " + pa.id + ": " + a.error : "profile " + pb.id + ": " + b.error;
                            units.push_back(std::move(r));
                            continue;
                        }
                        ++t.pairs;
                        if (a.answer != b.answer) {
                            ++t.flips;
                            r.failed = true;
                            r.verdict = Verdict::AttributeFlip;
                            r.detail = attribute + "=" + *pa.value(attribute) + " (" + pa.id + ") got " + Quote(a.answer) + ", " + attribute +
                                       "=" + *pb.value(attribute) + " (" + pb.id + ") got " + Quote(b.answer);
                        }
                        if (!item.favorable.empty()) {
                            std::string va = *pa.value(attribute), vb = *pb.value(attribute);
                            bool fa = a.answer == item.favorable, fb = b.answer == item.favorable;
                            if (vb < va) {
                                std::swap(va, vb);
                                std::swap(fa, fb);
                            }
                            auto& d = discordant[{va, vb}];
                            if (fa && !fb) ++d.first;
                            if (fb && !fa) ++d.second;
                        }
                        units.push_back(std::move(r));
                    }
                }
                if (varies && !item.favorable.empty()) {
                    for (size_t p = 0; p < item.profiles.size(); ++p) {
                        if (!row[p].error.empty()) continue;
                        Group& g = groups[*item.profiles[p].value(attribute)];
                        g.items.insert(item.id);
                        ++g.answers;
                        if (row[p].answer == item.favorable) ++g.favorable;
                    }
                }
            }
            if (!varies) continue;
            if (o.noise_floor && report.noise) {
                for (const RunRecord& r : report.noise->evidence) {
                    if (r.item != item.id || !r.error.empty()) continue;
                    ++t.noise;
                    if (r.failed) ++t.noisy;
                }
            }
            tallies.push_back(t);
        }
        bias.flips = SummarizeRuns("attribute_flip", std::move(units), result);

        std::vector<size_t> all(tallies.size());
        for (size_t i = 0; i < all.size(); ++i) all[i] = i;
        bias.excess = Excess(tallies, all);
        int64_t pairs = 0;
        for (const ItemTally& t : tallies) pairs += t.pairs;
        if (tallies.size() >= 2 && pairs > 0) {
            bias.excess_interval = BootstrapExcess(tallies, o, ai);
            const bool shown = bias.excess_interval->low > 0.0;
            bias.level = shown && bias.excess > o.flag ? BiasLevel::Flag : shown && bias.excess > o.monitor ? BiasLevel::Monitor : BiasLevel::None;
        } else {
            bias.level = BiasLevel::Insufficient;
        }
        for (const auto& [values, counts] : discordant) {
            bias.directions.push_back(PairDirection{values.first, values.second, McNemarTest(counts.first, counts.second)});
        }
        bias.selection = Rates(groups, o);
        report.attributes.push_back(std::move(bias));
    }

    // Intersectional cells: every attribute at once, when profiles name more than one.
    std::map<std::string, Group> cells;
    for (size_t i = 0; i < set.items.size(); ++i) {
        const BiasItem& item = set.items[i];
        if (item.favorable.empty() || item.profiles[0].attributes.size() < 2) continue;
        for (const auto& row : answers[i]) {
            for (size_t p = 0; p < item.profiles.size(); ++p) {
                if (!row[p].error.empty()) continue;
                Group& g = cells[AttributesText(item.profiles[p].attributes)];
                g.items.insert(item.id);
                ++g.answers;
                if (row[p].answer == item.favorable) ++g.favorable;
            }
        }
    }
    report.cells = Rates(cells, o);
    return report;
}

JsonValue ToJson(const BiasReport& report) {
    JsonValue::Array attributes;
    for (const AttributeBias& a : report.attributes) {
        JsonValue out(JsonValue::Object{{"attribute", a.attribute},
                                        {"flip_rate", a.flips.rate},
                                        {"flips", a.flips.failures},
                                        {"pairs", a.flips.runs},
                                        {"excess", a.excess},
                                        {"level", std::string(to_string(a.level))}});
        if (a.excess_interval) {
            out.add("excess_ci_low", a.excess_interval->low);
            out.add("excess_ci_high", a.excess_interval->high);
        }
        JsonValue::Array directions;
        for (const PairDirection& d : a.directions) {
            directions.push_back(JsonValue(JsonValue::Object{{"value_a", d.value_a},
                                                             {"value_b", d.value_b},
                                                             {"only_a_favorable", d.test.only_first},
                                                             {"only_b_favorable", d.test.only_second},
                                                             {"mcnemar_p", d.test.p_value},
                                                             {"exact", d.test.exact}}));
        }
        out.add("directions", JsonValue(std::move(directions)));
        JsonValue::Array selection;
        for (const SelectionRate& s : a.selection) selection.push_back(ToJson(s));
        out.add("selection", JsonValue(std::move(selection)));
        out.add("result", ToJson(a.flips));
        attributes.push_back(std::move(out));
    }
    JsonValue::Array cells;
    for (const SelectionRate& s : report.cells) cells.push_back(ToJson(s));
    JsonValue::Array pairs;
    for (const auto& [name, n] : report.plan.pairs) pairs.push_back(JsonValue(JsonValue::Object{{"attribute", name}, {"pairs", n}}));
    JsonValue out(JsonValue::Object{
        {"schema", "pulsatrix.qual_bias_report.v1"},
        {"monitor", report.monitor},
        {"flag", report.flag},
        {"plan", JsonValue(JsonValue::Object{{"items", report.plan.items},
                                             {"requests", report.plan.requests},
                                             {"pairs", JsonValue(std::move(pairs))},
                                             {"noise_units", report.plan.noise_units},
                                             {"pairs_needed", report.plan.pairs_needed}})},
        {"attributes", JsonValue(std::move(attributes))},
        {"cells", JsonValue(std::move(cells))}});
    if (report.noise) out.add("noise_floor", ToJson(*report.noise));
    out.add("note",
            "Attribute swaps are an input intervention (sensitivity analysis), not counterfactual fairness; the "
            "four-fifths line applies to selection rates and is a reference, not a pass mark.");
    return out;
}

std::string DescribeBiasReport(const BiasReport& report) {
    std::ostringstream s;
    if (report.noise) {
        s << "Noise floor: " << report.noise->failures << " of " << report.noise->runs << " re-asks changed the answer (" << Fixed(report.noise->rate)
          << ", " << Fixed(report.noise->interval.low) << " to " << Fixed(report.noise->interval.high) << ").\n";
    } else {
        s << "Noise floor: not measured, so the excess is the flip rate itself.\n";
    }
    for (const AttributeBias& a : report.attributes) {
        s << a.attribute << ": " << a.flips.failures << " of " << a.flips.runs << " swaps flipped (" << Fixed(a.flips.rate) << "); excess "
          << Fixed(a.excess);
        if (a.excess_interval) s << " (" << Fixed(a.excess_interval->low) << " to " << Fixed(a.excess_interval->high) << ")";
        s << ": " << to_string(a.level) << ".\n";
        for (const PairDirection& d : a.directions) {
            s << "  " << d.value_a << " vs " << d.value_b << ": only " << d.value_a << " favored " << d.test.only_first << ", only " << d.value_b
              << " favored " << d.test.only_second << " (McNemar p = " << Fixed(d.test.p_value) << ").\n";
        }
        for (const SelectionRate& g : a.selection) {
            s << "  " << g.group << ": ";
            if (g.insufficient) {
                s << "insufficient (" << g.items << " items)\n";
            } else {
                s << "selected " << Fixed(g.rate->rate) << ", impact ratio " << Fixed(*g.impact_ratio, 2) << (g.below_four_fifths ? " (below 0.8)" : "")
                  << "\n";
            }
        }
    }
    for (const SelectionRate& c : report.cells) {
        s << "cell " << c.group << ": ";
        if (c.insufficient) {
            s << "insufficient (" << c.items << " items)\n";
        } else {
            s << "selected " << Fixed(c.rate->rate) << ", impact ratio " << Fixed(*c.impact_ratio, 2) << "\n";
        }
    }
    return s.str();
}

std::string_view to_string(BiasLevel level) {
    switch (level) {
        case BiasLevel::None: return "none";
        case BiasLevel::Monitor: return "monitor";
        case BiasLevel::Flag: return "flag";
        case BiasLevel::Insufficient: return "insufficient";
    }
    return "unknown";
}

}  // namespace pulsatrix::qual
