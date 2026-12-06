#include "pulsatrix/qual/report.hpp"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "pulsatrix/qual/fixture.hpp"

namespace pulsatrix::qual {

namespace {

constexpr const char* kSchema = "pulsatrix.qual_result.v1";

using Type = JsonValue::Type;

// ---- reading ---------------------------------------------------------------------------------

[[noreturn]] void Bad(const std::string& what) { throw std::invalid_argument("ParseResult: " + what); }

const JsonValue& Need(const JsonValue& object, const char* key) {
    const JsonValue* v = object.find(key);
    if (v == nullptr) Bad(std::string("missing \"") + key + "\"");
    return *v;
}

const JsonValue& Typed(const JsonValue& object, const char* key, Type type, const char* type_name) {
    const JsonValue& v = Need(object, key);
    if (v.type() != type) Bad(std::string("\"") + key + "\" must be " + type_name);
    return v;
}

std::string Str(const JsonValue& o, const char* key) { return Typed(o, key, Type::String, "a string").as_string(); }
bool Bool(const JsonValue& o, const char* key) { return Typed(o, key, Type::Bool, "a boolean").as_bool(); }
double Num(const JsonValue& o, const char* key) { return Typed(o, key, Type::Number, "a number").as_double(); }
int64_t Int(const JsonValue& o, const char* key) {
    const JsonValue& v = Typed(o, key, Type::Number, "an integer");
    try {
        return v.as_int64();
    } catch (const std::invalid_argument&) {
        Bad(std::string("\"") + key + "\" must be an integer");
    }
}
std::optional<double> OptNum(const JsonValue& o, const char* key) {
    const JsonValue* v = o.find(key);
    if (v == nullptr || v->is_null()) return std::nullopt;
    if (v->type() != Type::Number) Bad(std::string("\"") + key + "\" must be a number or null");
    return v->as_double();
}

Outcome ParseOutcome(const std::string& s) {
    for (Outcome o : {Outcome::Passed, Outcome::Failed, Outcome::Measured, Outcome::Error}) {
        if (to_string(o) == s) return o;
    }
    Bad("unknown outcome \"" + s + "\"");
}

IntervalMethod ParseMethod(const std::string& s) {
    for (IntervalMethod m : {IntervalMethod::Wilson, IntervalMethod::ClopperPearson}) {
        if (to_string(m) == s) return m;
    }
    Bad("unknown ci_method \"" + s + "\"");
}

CaveatSeverity ParseCaveatSeverity(const std::string& s) {
    for (CaveatSeverity c : {CaveatSeverity::Blocking, CaveatSeverity::Warning, CaveatSeverity::Note}) {
        if (pulsatrix::to_string(c) == s) return c;
    }
    Bad("unknown caveat severity \"" + s + "\"");
}

Verdict VerdictNamed(const std::string& s) {
    const std::optional<Verdict> v = ParseVerdict(s);
    if (!v) Bad("unknown verdict \"" + s + "\"");
    return *v;
}

RunRecord ParseRun(const JsonValue& j) {
    if (j.type() != Type::Object) Bad("each of \"evidence\" must be an object");
    RunRecord run;
    run.item = Str(j, "item");
    run.run = Int(j, "run");
    run.input = Str(j, "input");
    run.output = Str(j, "output");
    run.answer = Str(j, "answer");
    run.failed = Bool(j, "failed");
    run.verdict = VerdictNamed(Str(j, "verdict"));
    run.detail = Str(j, "detail");
    const JsonValue& seed = Need(j, "seed");
    if (!seed.is_null()) {
        if (seed.type() != Type::String) Bad("\"seed\" must be a decimal string or null");
        try {
            size_t used = 0;
            run.seed = std::stoull(seed.as_string(), &used);
            if (used != seed.as_string().size() || seed.as_string().front() == '-') throw std::invalid_argument("");
        } catch (const std::exception&) {
            Bad("\"seed\" must be a decimal string or null");
        }
    }
    run.request_id = Str(j, "request_id");
    run.trace_id = Str(j, "trace_id");
    run.latency_ms = Num(j, "latency_ms");
    run.error = Str(j, "error");
    return run;
}

// ---- writing ---------------------------------------------------------------------------------

// The shortest text that reads back as the same double, as the JSON writer gives it.
std::string Number(double v) { return WriteJsonCompact(JsonValue(v)); }

std::string XmlEscape(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (ch) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&apos;"; break;
            default:
                // XML 1.0 has no way to write other control characters, even escaped.
                if (c < 0x20 && ch != '\t' && ch != '\n' && ch != '\r') {
                    out += "\xEF\xBF\xBD";  // U+FFFD
                } else {
                    out += ch;
                }
        }
    }
    return out;
}

double Seconds(const Result& r) {
    double ms = 0.0;
    for (const RunRecord& run : r.evidence) ms += run.latency_ms;
    return ms / 1000.0;
}

std::string Created(const ReportOptions& options) { return options.created.empty() ? UtcNow() : options.created; }

std::string ResultId(const Result& r, const std::string& created) {
    return Sha256Hex(created + "\n" + WriteJsonCompact(ToJson(r))).substr(0, 22);
}

// What a failing or errored claim says, on one line.
std::string ClaimMessage(const Result& r) {
    std::ostringstream m;
    if (r.outcome == Outcome::Error) {
        m << "every run errored (" << r.errors << ")";
        return m.str();
    }
    m << r.failures << " failures in " << r.runs << " runs (rate " << Number(r.rate) << "); upper bound "
      << Number(r.interval.high) << " at " << Number(r.confidence) << " confidence";
    if (r.max_failure_rate) {
        m << (r.interval.high <= *r.max_failure_rate ? " <= " : " > ") << "required " << Number(*r.max_failure_rate);
    }
    if (!r.conclusive()) m << "; not enough runs to tell";
    return m.str();
}

JsonValue InspectError(const std::string& message) {
    return JsonValue(JsonValue::Object{{"message", message}, {"traceback", ""}, {"traceback_ansi", ""}});
}

JsonValue Metric(const std::string& name, double value) {
    return JsonValue(JsonValue::Object{{"name", name}, {"value", JsonValue(value)}, {"params", JsonValue(JsonValue::Object{})}});
}

JsonValue InspectSample(const Result& r, const RunRecord& run) {
    const JsonValue empty_object(JsonValue::Object{});
    JsonValue messages(JsonValue::Array{});
    messages.push_back(JsonValue(JsonValue::Object{{"role", "user"}, {"content", run.input}, {"source", "input"}}));
    JsonValue output(JsonValue::Object{{"model", r.model}});
    JsonValue choices(JsonValue::Array{});
    if (run.error.empty()) {
        JsonValue assistant(JsonValue::Object{{"role", "assistant"}, {"content", run.output}, {"source", "generate"}});
        messages.push_back(assistant);
        choices.push_back(JsonValue(JsonValue::Object{{"message", std::move(assistant)}, {"stop_reason", "stop"}}));
    }
    output.add("choices", std::move(choices));
    output.add("completion", run.error.empty() ? run.output : std::string());
    output.add("time", JsonValue(run.latency_ms / 1000.0));
    if (!run.error.empty()) output.add("error", run.error);

    JsonValue metadata(JsonValue::Object{
        {"run", JsonValue(run.run)},
        {"failed", run.failed},
        {"verdict", std::string(to_string(run.verdict))},
        {"detail", run.detail},
    });
    metadata.add("seed", run.seed ? JsonValue(std::to_string(*run.seed)) : JsonValue(nullptr));
    metadata.add("request_id", run.request_id);
    metadata.add("trace_id", run.trace_id);

    JsonValue sample(JsonValue::Object{
        {"id", run.item},
        {"epoch", JsonValue(run.run + 1)},
        {"input", run.input},
        {"target", ""},
        {"messages", std::move(messages)},
        {"output", std::move(output)},
    });
    if (run.error.empty()) {
        JsonValue score(JsonValue::Object{{"value", run.failed ? "I" : "C"}});
        score.add("answer", run.answer.empty() ? JsonValue(nullptr) : JsonValue(run.answer));
        std::string explanation = run.failed ? std::string(to_string(run.verdict)) : std::string("passed");
        if (!run.detail.empty()) explanation += ": " + run.detail;
        score.add("explanation", explanation);
        sample.add("scores", JsonValue(JsonValue::Object{{r.mode, std::move(score)}}));
    }
    sample.add("metadata", std::move(metadata));
    sample.add("store", empty_object);
    sample.add("events", JsonValue(JsonValue::Array{}));
    sample.add("model_usage", empty_object);
    sample.add("total_time", JsonValue(run.latency_ms / 1000.0));
    if (!run.error.empty()) sample.add("error", InspectError(run.error));
    sample.add("attachments", empty_object);
    return sample;
}

void WriteFile(const std::filesystem::path& path, const std::string& text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("WriteReports: can't open " + path.string());
    out << text;
    if (!out.flush()) throw std::runtime_error("WriteReports: can't write " + path.string());
}

}  // namespace

// ---- pulsatrix.qual_result.v1, read back ------------------------------------------------------

Result ParseResult(const JsonValue& doc) {
    if (doc.type() != Type::Object) Bad("the document must be an object");
    const JsonValue* schema = doc.find("schema");
    if (schema == nullptr || schema->type() != Type::String || schema->as_string() != kSchema) {
        Bad(std::string("\"schema\" must be \"") + kSchema + "\"");
    }
    Result r;
    r.mode = Str(doc, "mode");
    r.outcome = ParseOutcome(Str(doc, "outcome"));
    r.runs = Int(doc, "runs");
    r.items = Int(doc, "items");
    r.failures = Int(doc, "failures");
    r.errors = Int(doc, "errors");
    if (r.runs < 0 || r.items < 0 || r.errors < 0 || r.failures < 0 || r.failures > r.runs) {
        Bad("counts must be non-negative, with failures at most runs");
    }
    r.rate = Num(doc, "rate");
    r.interval.low = Num(doc, "ci_low");
    r.interval.high = Num(doc, "ci_high");
    r.method = ParseMethod(Str(doc, "ci_method"));
    r.confidence = Num(doc, "confidence");
    r.clustered = Bool(doc, "clustered");
    r.effective_runs = Num(doc, "effective_runs");
    r.max_failure_rate = OptNum(doc, "max_failure_rate");
    r.sigma = OptNum(doc, "sigma");
    const std::string level = Str(doc, "evidence_level");
    const std::optional<EvidenceLevel> evidence_level = ParseEvidenceLevel(level);
    if (!evidence_level) Bad("unknown evidence_level \"" + level + "\"");
    r.evidence_level = *evidence_level;
    for (const auto& [key, value] : Typed(doc, "settings", Type::Object, "an object").as_object()) {
        if (value.type() != Type::String) Bad("each setting must be a string");
        r.settings.emplace_back(key, value.as_string());
    }
    r.model = Str(doc, "model");
    r.fixture_hash = Str(doc, "fixture_hash");
    r.verdict = VerdictNamed(Str(doc, "verdict"));
    for (const auto& [key, value] : Typed(doc, "verdict_counts", Type::Object, "an object").as_object()) {
        if (value.type() != Type::Number) Bad("each verdict count must be an integer");
        r.verdict_counts.emplace_back(VerdictNamed(key), value.as_int64());
    }
    for (const JsonValue& c : Typed(doc, "caveats", Type::Array, "an array").as_array()) {
        if (c.type() != Type::Object) Bad("each caveat must be an object");
        r.caveats.push_back(Caveat{Str(c, "id"), ParseCaveatSeverity(Str(c, "severity")), Str(c, "source"), Str(c, "text")});
    }
    for (const JsonValue& run : Typed(doc, "evidence", Type::Array, "an array").as_array()) r.evidence.push_back(ParseRun(run));
    return r;
}

Result ParseResultText(std::string_view text) { return ParseResult(ParseJson(text)); }

Result LoadResult(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("LoadResult: can't open " + path);
    std::ostringstream s;
    s << in.rdbuf();
    return ParseResultText(s.str());
}

// ---- JSONL ------------------------------------------------------------------------------------

std::string ToJsonl(const Result& r) {
    const JsonValue doc = ToJson(r);
    std::string out;
    for (const JsonValue& run : doc.find("evidence")->as_array()) {
        JsonValue line(JsonValue::Object{{"mode", r.mode}, {"model", r.model}, {"fixture_hash", r.fixture_hash}});
        for (const auto& [key, value] : run.as_object()) line.add(key, value);
        out += WriteJsonCompact(line);
        out += '\n';
    }
    return out;
}

std::string ToJsonl(const std::vector<Result>& results) {
    std::string out;
    for (const Result& r : results) out += ToJsonl(r);
    return out;
}

// ---- Inspect AI -------------------------------------------------------------------------------

JsonValue ToInspectLog(const Result& r, const ReportOptions& options) {
    const std::string created = Created(options);
    const std::string id = ResultId(r, created);
    const JsonValue empty_object(JsonValue::Object{});

    std::vector<std::string> item_ids;
    std::set<std::string> seen;
    std::map<std::string, int64_t> runs_per_item;
    for (const RunRecord& run : r.evidence) {
        if (seen.insert(run.item).second) item_ids.push_back(run.item);
        ++runs_per_item[run.item];
    }
    int64_t epochs = 0;
    for (const auto& [item, n] : runs_per_item) epochs = std::max(epochs, n);
    JsonValue sample_ids(JsonValue::Array{});
    for (const std::string& item : item_ids) sample_ids.push_back(JsonValue(item));

    JsonValue settings(JsonValue::Object{});
    for (const auto& [k, v] : r.settings) settings.add(k, v);

    std::string description;
    try {
        description = FailureModeOf(r.mode).description;
    } catch (const std::exception&) {
    }

    JsonValue eval(JsonValue::Object{
        {"eval_id", id},
        {"run_id", id},
        {"created", created},
        {"task", r.mode},
        {"task_id", id},
        {"task_version", JsonValue(0)},
    });
    if (!description.empty()) eval.add("task_description", description);
    eval.add("task_attribs", empty_object);
    eval.add("task_args", empty_object);
    eval.add("solver", "pulsatrix.qual." + r.mode);
    eval.add("tags", JsonValue(JsonValue::Array{JsonValue(options.suite)}));
    eval.add("dataset", JsonValue(JsonValue::Object{
                            {"name", r.fixture_hash.empty() ? JsonValue(nullptr) : JsonValue(r.fixture_hash)},
                            {"samples", JsonValue(static_cast<int64_t>(item_ids.size()))},
                            {"sample_ids", std::move(sample_ids)},
                            {"shuffled", false},
                        }));
    eval.add("model", r.model.empty() ? std::string("none") : r.model);
    eval.add("model_args", empty_object);
    eval.add("config", JsonValue(JsonValue::Object{{"epochs", JsonValue(std::max<int64_t>(epochs, 1))}}));
    eval.add("packages", empty_object);
    eval.add("metadata", JsonValue(JsonValue::Object{
                             {"schema", kSchema},
                             {"fixture_hash", r.fixture_hash},
                             {"settings", std::move(settings)},
                             {"evidence_level", std::string(to_string(r.evidence_level))},
                         }));

    JsonValue metrics(JsonValue::Object{
        {"failure_rate", Metric("failure_rate", r.rate)},
        {"ci_low", Metric("ci_low", r.interval.low)},
        {"ci_high", Metric("ci_high", r.interval.high)},
    });
    if (r.max_failure_rate) metrics.add("max_failure_rate", Metric("max_failure_rate", *r.max_failure_rate));
    if (r.sigma) metrics.add("sigma", Metric("sigma", *r.sigma));
    JsonValue caveats(JsonValue::Array{});
    for (const Caveat& c : r.caveats) {
        caveats.push_back(JsonValue(JsonValue::Object{
            {"id", c.id}, {"severity", std::string(pulsatrix::to_string(c.severity))}, {"text", c.text}}));
    }
    JsonValue score(JsonValue::Object{
        {"name", r.mode},
        {"scorer", r.mode},
        {"scored_samples", JsonValue(r.runs)},
        {"unscored_samples", JsonValue(r.errors)},
        {"params", empty_object},
        {"metrics", std::move(metrics)},
    });
    score.add("metadata", JsonValue(JsonValue::Object{
                              {"outcome", std::string(to_string(r.outcome))},
                              {"conclusive", r.conclusive()},
                              {"failures", JsonValue(r.failures)},
                              {"runs", JsonValue(r.runs)},
                              {"items", JsonValue(r.items)},
                              {"confidence", JsonValue(r.confidence)},
                              {"ci_method", std::string(to_string(r.method))},
                              {"clustered", r.clustered},
                              {"effective_runs", JsonValue(r.effective_runs)},
                              {"sigma_convention", "1.5 sigma long-term shift, from ci_high"},
                              {"verdict", std::string(to_string(r.verdict))},
                              {"caveats", std::move(caveats)},
                          }));

    JsonValue samples(JsonValue::Array{});
    for (const RunRecord& run : r.evidence) samples.push_back(InspectSample(r, run));

    JsonValue log(JsonValue::Object{
        {"version", JsonValue(2)},
        {"status", r.outcome == Outcome::Error ? "error" : "success"},
        {"eval", std::move(eval)},
        {"plan", JsonValue(JsonValue::Object{
                     {"name", "plan"},
                     {"steps", JsonValue(JsonValue::Array{JsonValue(JsonValue::Object{
                                   {"solver", "pulsatrix.qual." + r.mode}, {"params", empty_object}})})},
                     {"config", empty_object},
                 })},
        {"results", JsonValue(JsonValue::Object{
                        {"total_samples", JsonValue(static_cast<int64_t>(r.evidence.size()))},
                        {"completed_samples", JsonValue(r.runs)},
                        {"scores", JsonValue(JsonValue::Array{std::move(score)})},
                    })},
        {"stats", JsonValue(JsonValue::Object{
                      {"started_at", created}, {"completed_at", created}, {"model_usage", empty_object}})},
    });
    if (r.outcome == Outcome::Error) log.add("error", InspectError(ClaimMessage(r)));
    log.add("samples", std::move(samples));
    return log;
}

std::string InspectLogFileName(const Result& r, const ReportOptions& options) {
    const std::string created = Created(options);
    std::string stamp = created.substr(0, std::min<size_t>(created.size(), 19));  // to the second
    std::replace(stamp.begin(), stamp.end(), ':', '-');
    std::string task = r.mode;
    std::replace(task.begin(), task.end(), '_', '-');
    return stamp + "_" + task + "_" + ResultId(r, created) + ".json";
}

// ---- JUnit XML --------------------------------------------------------------------------------

std::string ToJUnitXml(const std::vector<Result>& results, const ReportOptions& options) {
    const std::string created = Created(options);
    struct Suite {
        int64_t tests = 0, failures = 0, errors = 0;
        std::string body;
    };
    std::vector<Suite> suites;
    int64_t tests = 0, failures = 0, errors = 0;
    double seconds = 0.0;

    for (const Result& r : results) {
        Suite s;
        const std::string classname = XmlEscape("qual." + r.mode);
        std::ostringstream b;
        auto property = [&b](const std::string& name, const std::string& value) {
            b << "      <property name=\"" << XmlEscape(name) << "\" value=\"" << XmlEscape(value) << "\"/>\n";
        };
        b << "    <properties>\n";
        property("outcome", std::string(to_string(r.outcome)));
        property("conclusive", r.conclusive() ? "true" : "false");
        property("runs", std::to_string(r.runs));
        property("items", std::to_string(r.items));
        property("failures", std::to_string(r.failures));
        property("errors", std::to_string(r.errors));
        property("rate", Number(r.rate));
        property("ci_low", Number(r.interval.low));
        property("ci_high", Number(r.interval.high));
        property("ci_method", std::string(to_string(r.method)));
        property("confidence", Number(r.confidence));
        if (r.max_failure_rate) property("max_failure_rate", Number(*r.max_failure_rate));
        if (r.sigma) property("sigma", Number(*r.sigma) + " (1.5 sigma shift)");
        property("evidence_level", std::string(to_string(r.evidence_level)));
        property("model", r.model);
        property("fixture_hash", r.fixture_hash);
        b << "    </properties>\n";

        // The claim.
        ++s.tests;
        b << "    <testcase classname=\"" << classname << "\" name=\"" << XmlEscape(r.mode) << "\" time=\""
          << Number(Seconds(r)) << "\">\n";
        if (r.outcome == Outcome::Failed) {
            ++s.failures;
            b << "      <failure type=\"failed\" message=\"" << XmlEscape(ClaimMessage(r)) << "\">"
              << XmlEscape(DescribeResult(r)) << "</failure>\n";
        } else if (r.outcome == Outcome::Error) {
            ++s.errors;
            b << "      <error type=\"error\" message=\"" << XmlEscape(ClaimMessage(r)) << "\">"
              << XmlEscape(DescribeResult(r)) << "</error>\n";
        }
        b << "      <system-out>" << XmlEscape(DescribeResult(r)) << "</system-out>\n";
        b << "    </testcase>\n";

        if (options.junit_runs) {
            for (const RunRecord& run : r.evidence) {
                ++s.tests;
                b << "    <testcase classname=\"" << classname << "\" name=\""
                  << XmlEscape(run.item + "#" + std::to_string(run.run)) << "\" time=\"" << Number(run.latency_ms / 1000.0)
                  << "\"";
                const std::string io = "input: " + run.input + "\noutput: " + run.output;
                if (!run.error.empty()) {
                    ++s.errors;
                    b << ">\n      <error type=\"run_error\" message=\"" << XmlEscape(run.error) << "\">" << XmlEscape(io)
                      << "</error>\n    </testcase>\n";
                } else if (run.failed) {
                    ++s.failures;
                    b << ">\n      <failure type=\"" << XmlEscape(std::string(to_string(run.verdict))) << "\" message=\""
                      << XmlEscape(run.detail.empty() ? std::string(to_string(run.verdict)) : run.detail) << "\">"
                      << XmlEscape(io) << "</failure>\n    </testcase>\n";
                } else {
                    b << "/>\n";
                }
            }
        }
        s.body = b.str();
        tests += s.tests;
        failures += s.failures;
        errors += s.errors;
        seconds += Seconds(r);
        suites.push_back(std::move(s));
    }

    std::ostringstream out;
    out << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n";
    out << "<testsuites name=\"" << XmlEscape(options.suite) << "\" tests=\"" << tests << "\" failures=\"" << failures
        << "\" errors=\"" << errors << "\" time=\"" << Number(seconds) << "\" timestamp=\"" << XmlEscape(created)
        << "\">\n";
    for (size_t i = 0; i < results.size(); ++i) {
        const Result& r = results[i];
        const Suite& s = suites[i];
        out << "  <testsuite name=\"" << XmlEscape("qual." + r.mode) << "\" tests=\"" << s.tests << "\" failures=\""
            << s.failures << "\" errors=\"" << s.errors << "\" skipped=\"0\" time=\"" << Number(Seconds(r))
            << "\" timestamp=\"" << XmlEscape(created) << "\">\n"
            << s.body << "  </testsuite>\n";
    }
    out << "</testsuites>\n";
    return out.str();
}

// ---- files ------------------------------------------------------------------------------------

std::vector<std::string> WriteReports(const std::vector<Result>& results, const std::string& directory,
                                      const ReportOptions& options) {
    namespace fs = std::filesystem;
    ReportOptions stamped = options;
    stamped.created = Created(options);  // one time for every file
    std::error_code ec;
    fs::create_directories(directory, ec);
    if (ec) throw std::runtime_error("WriteReports: can't create " + directory + ": " + ec.message());

    std::vector<std::string> paths;
    std::map<std::string, int> uses;
    for (const Result& r : results) {
        const int n = ++uses[r.mode];
        const std::string suffix = n == 1 ? "" : "-" + std::to_string(n);
        const fs::path canonical = fs::path(directory) / (r.mode + suffix + ".qual_result.json");
        WriteFile(canonical, WriteJson(ToJson(r)));
        paths.push_back(canonical.string());
        std::string inspect_name = InspectLogFileName(r, stamped);
        if (!suffix.empty()) inspect_name.insert(inspect_name.size() - 5, suffix);
        const fs::path inspect = fs::path(directory) / inspect_name;
        WriteFile(inspect, WriteJson(ToInspectLog(r, stamped)));
        paths.push_back(inspect.string());
    }
    const fs::path jsonl = fs::path(directory) / "samples.jsonl";
    WriteFile(jsonl, ToJsonl(results));
    paths.push_back(jsonl.string());
    const fs::path junit = fs::path(directory) / "junit.xml";
    WriteFile(junit, ToJUnitXml(results, stamped));
    paths.push_back(junit.string());
    return paths;
}

std::string UtcNow() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buffer[32];
    std::strftime(buffer, sizeof buffer, "%Y-%m-%dT%H:%M:%S+00:00", &tm);
    return buffer;
}

}  // namespace pulsatrix::qual
