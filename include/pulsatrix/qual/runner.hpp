/** @file runner.hpp
 *  @brief Runs a subject on fixtures: every variant of every item, several times, each run with
 *         a fresh seed, recorded with the settings, model and fixture hash (QUAL-3).
 *  @ingroup qualification
 *
 * The runs of one item are its cluster, so its variants and repeats are counted as correlated
 * (SummarizeRuns()). A run fails when its answer is wrong. When the wrong answers of an item all
 * agree and none of its runs was right, its failed runs are named consistent_wrong; otherwise
 * inconsistent, or unstable for the sampling modes. Output that doesn't match the item's schema
 * isn't a wrong answer: it is left out of the mode's rate and counted in a second result for
 * output_format_compliance.
 *
 * @code
 * using namespace pulsatrix::qual;
 * const FixtureSet fixtures = LoadFixtures("tests/fixtures/qual/arithmetic.jsonl");
 * RunOptions options;
 * options.runs = 5;
 * options.result.max_failure_rate = 0.05;
 * const FixtureRun run = RunFixtures(subject, fixtures, "surface_framing", options);
 * std::cout << DescribeResult(run.result);
 * @endcode
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/result.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief How RunFixtures() runs. */
struct RunOptions {
    /** @brief Runs of each variant. */
    int64_t runs = 1;
    /** @brief The start of the seed stream: run i of the whole set gets the i-th SplitMix64
     *         output, so seeds are distinct and the same options repeat the same seeds. Only
     *         subjects that accept a seed get one. */
    uint64_t seed = 0;
    /** @brief The claim's options. Settings, model and fixture hash left empty are filled from
     *         the subject and the fixtures. */
    ResultOptions result;
};

/** @brief The result for the mode, and for output format when any item has a schema. */
struct FixtureRun {
    Result result;
    std::optional<Result> format;
};

/**
 * @brief Runs @p subject on the items of @p fixtures whose mode is @p mode.
 * @throws std::invalid_argument if @p mode isn't in the catalogue, no item has it, or
 *         options.runs < 1. A subject that throws doesn't stop the run: its message becomes the
 *         run's error.
 */
[[nodiscard]] FixtureRun RunFixtures(Subject& subject, const FixtureSet& fixtures, std::string_view mode,
                                     const RunOptions& options = {});

}  // namespace pulsatrix::qual
