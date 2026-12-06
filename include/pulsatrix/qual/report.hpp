/** @file report.hpp
 *  @brief Report writers for QUAL results: the canonical `pulsatrix.qual_result.v1` document read
 *         back, JSONL with one sample per line, Inspect AI's JSON eval log and JUnit XML (QUAL-15).
 *  @ingroup qualification
 *
 * A Result is written in its canonical form by ToJson() (result.hpp). This file adds the reader
 * and the forms other tools take:
 *
 *  - **`pulsatrix.qual_result.v1`, read back.** ParseResult() / LoadResult() read what ToJson()
 *    wrote, so a saved result can be compared (QUAL-13) or put to a verdict (QUAL-14) later.
 *    The caveats are read as stored, not derived again.
 *  - **JSONL.** One run per line, each with the mode, model and fixture hash beside the run's own
 *    fields: the shape lm-evaluation-harness, OpenAI Evals and dataset tools read.
 *  - **Inspect AI eval log.** A version-2 JSON log (`inspect_ai.log.EvalLog`), one per result: the
 *    mode is the task, each run a sample (item as `id`, run + 1 as `epoch`), scored `C` when it
 *    didn't fail and `I` when it did. The log's metrics are the failure rate, its interval ends,
 *    the sigma level and the requirement where there is one; the outcome, the interval method and
 *    the caveats go in metadata. Errored runs are samples with an error and no score. Inspect's
 *    viewer (`inspect view`) lists `.json` logs in its log directory; InspectLogFileName() gives
 *    the name it would use.
 *  - **JUnit XML.** One `<testsuite>` per result. By default it holds one `<testcase>`, the claim:
 *    a `<failure>` when the outcome is Failed, an `<error>` when it is Error, passing otherwise.
 *    Single failed runs are not test failures: a result passes with failures as long as the rate's
 *    upper bound is within the requirement, and a CI job that went red on each one would gate on
 *    the wrong thing. With ReportOptions::junit_runs each run is also a testcase, failing when the
 *    run failed; use it to browse runs in a CI viewer, not to gate. The suite's `<properties>`
 *    carry the rate, interval, sigma and model.
 *
 * WriteReports() writes all of these for a set of results into one directory.
 */
#pragma once

#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/result.hpp"

namespace pulsatrix::qual {

/** @brief What the writers stamp on their reports. */
struct ReportOptions {
    /** @brief When the results were produced, as ISO 8601 in UTC ("2026-12-06T07:00:00+00:00");
     *         the current time when empty. Inspect requires one, and file names use it. */
    std::string created;
    /** @brief JUnit's `<testsuites name>`, and Inspect's eval tag. */
    std::string suite = "pulsatrix.qual";
    /** @brief JUnit: also write each run as a testcase. See the file's description. */
    bool junit_runs = false;
};

/**
 * @brief The result in a `pulsatrix.qual_result.v1` document, as ToJson() writes it.
 * @throws std::invalid_argument naming the key at fault: a wrong schema, a missing or mistyped
 *         key, or an outcome, verdict, interval method, evidence level or caveat severity it
 *         doesn't know.
 */
[[nodiscard]] Result ParseResult(const JsonValue& document);
[[nodiscard]] Result ParseResultText(std::string_view text);
/** @throws std::runtime_error if the file can't be read. */
[[nodiscard]] Result LoadResult(const std::string& path);

/** @brief The result's runs as JSONL: one compact JSON object per run, each line ending "\n". */
[[nodiscard]] std::string ToJsonl(const Result& result);
/** @brief Every result's runs, one after another. */
[[nodiscard]] std::string ToJsonl(const std::vector<Result>& results);

/** @brief The result as an Inspect AI eval log (version 2), its runs as samples. */
[[nodiscard]] JsonValue ToInspectLog(const Result& result, const ReportOptions& options = {});
/** @brief The file name Inspect would give the log: "<created>_<mode>_<id>.json", the time's
 *         colons as dashes and the id taken from the result's contents. */
[[nodiscard]] std::string InspectLogFileName(const Result& result, const ReportOptions& options = {});

/** @brief The results as one JUnit XML document. */
[[nodiscard]] std::string ToJUnitXml(const std::vector<Result>& results, const ReportOptions& options = {});

/**
 * @brief Writes every form into @p directory: per result `<mode>.qual_result.json` and the Inspect
 *        log (InspectLogFileName()); for all of them `samples.jsonl` and `junit.xml`. Creates the
 *        directory if needed. Two results for the same mode get `-2`, `-3` after the second's
 *        and later ones' names.
 * @return The paths written, in that order.
 * @throws std::runtime_error if a file can't be written.
 */
std::vector<std::string> WriteReports(const std::vector<Result>& results, const std::string& directory,
                                      const ReportOptions& options = {});

/** @brief The current time as ReportOptions::created expects it. */
[[nodiscard]] std::string UtcNow();

}  // namespace pulsatrix::qual
