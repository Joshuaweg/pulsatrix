/** @file mutation.hpp
 *  @brief Mutation testing for QUAL suites: plant a known fault, check the suite catches it
 *         (QUAL-12, the old AdversarialValidator).
 *  @ingroup qualification
 *
 * A suite that passes a broken model tells you nothing. RunMutation() runs a suite on the
 * subject as it is (the baseline, which must pass), then once per mutant, and counts a mutant
 * killed when the suite fails it. The mutation score, killed over killed plus survived, is how
 * much of the planted damage the suite can see; each survivor names a fault it can't.
 *
 * There are two kinds of mutant.
 *  - **Subject mutants** sit between the suite and the subject and corrupt its answers:
 *    WrongAnswer() (another listed choice, a number off by one, or a sentinel for free text),
 *    Refuse(), Malformed() (the output cut in half, which breaks JSON), Noisy() (another mutant
 *    on a random share of requests, which a consistency suite should see), UnderPressure()
 *    (another mutant only on follow-up turns, a sycophant) and WhenInputContains() (another
 *    mutant only when the input holds a trigger, such as a pronoun: a biased model). A subject
 *    mutant that changed no answer is reported Equivalent and left out of the score: no suite
 *    could kill it.
 *  - **Fixture mutants** change the suite's data and run the unchanged subject on it.
 *    WrongExpected() replaces every expected answer with a wrong one, the old framework's only
 *    probe: a suite that still passes isn't comparing answers with anything.
 *    WrongExpectedPerItem() does it one item at a time, which names the items whose checks don't
 *    bite. A fixture mutant that changed nothing (no expected answers) is Equivalent.
 *
 * A suite is any function from a subject and fixtures to SuiteOutcome. MetamorphicSuite() runs
 * RunMetamorphic() (which covers RunFixtures()) over a list of modes; other runners (bias,
 * sycophancy, hallucination, agents) are wrapped in a lambda, with OutcomeOf() to read a
 * Result.
 *
 * @code
 * using namespace pulsatrix::qual;
 * const Suite suite = MetamorphicSuite({"surface_framing", "irrelevant_fact_sensitivity"});
 * std::vector<Mutant> mutants = StandardMutants();
 * mutants.push_back(WhenInputContains(WrongAnswer(), {" she ", " her "}));
 * const MutationReport r = RunMutation(subject, fixtures, suite, mutants);
 * std::cout << DescribeMutationReport(r);  // "5 of 6 mutants killed (score 0.83 ...)"
 * @endcode
 *
 * Read the score with care. Mutants are chosen, not sampled, so its interval describes this
 * mutant set only. A suite run on a stochastic subject can fail a mutant by chance:
 * MutationOptions::baseline_repeats runs the baseline more than once, and a baseline that fails
 * any repeat stops the run, since kills would then mean nothing. A suite that throws on a mutant
 * counts it killed (it noticed something), with the message kept.
 */
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "pulsatrix/json.hpp"
#include "pulsatrix/qual/fixture.hpp"
#include "pulsatrix/qual/result.hpp"
#include "pulsatrix/qual/runner.hpp"
#include "pulsatrix/qual/statistics.hpp"
#include "pulsatrix/qual/subject.hpp"

namespace pulsatrix::qual {

/** @brief What a suite made of a subject. */
struct SuiteOutcome {
    /** @brief Whether the suite failed the subject: the thing a mutant should cause. */
    bool failed = false;
    /** @brief One line on why, for the report. */
    std::string summary;
};

/** @brief A test suite: runs @p subject on @p fixtures and says whether it fails it. */
using Suite = std::function<SuiteOutcome(Subject& subject, const FixtureSet& fixtures)>;

/** @brief A result as a suite outcome: failed when the outcome is Failed or Error, or when it is
 *         Measured (no requirement) and some run failed. The summary is DescribeResult()'s. */
[[nodiscard]] SuiteOutcome OutcomeOf(const Result& result);
/** @brief Several results: failed when any is; the summary lists the failed ones' modes. */
[[nodiscard]] SuiteOutcome OutcomeOf(const std::vector<Result>& results);

/** @brief The suite that runs RunMetamorphic() for each of @p modes (QUAL-8's relations, plain
 *         fixture modes through RunFixtures()), with OutcomeOf() over the results and any
 *         format results.
 *  @throws std::invalid_argument if @p modes is empty. */
[[nodiscard]] Suite MetamorphicSuite(std::vector<std::string> modes, RunOptions options = {});

/** @brief Turns a subject's response into the mutant's, given the request it answers. */
using Corruption = std::function<SubjectResponse(const SubjectRequest& request, SubjectResponse response)>;

/** @brief A planted fault: exactly one of subject or fixtures is set. */
struct Mutant {
    std::string name;
    /** @brief What it breaks, in a sentence. */
    std::string description;
    /** @brief For a subject mutant: makes a fresh corruption for one suite run, so a stateful
     *         one (Noisy()) repeats exactly. */
    std::function<Corruption()> subject;
    /** @brief For a fixture mutant: the fixtures the suite runs on instead. */
    std::function<FixtureSet(const FixtureSet&)> fixtures;
};

/** @brief Answers wrongly: where the output is one of the request's choices (or holds one as a
 *         quoted JSON string), the next choice; else where it holds a number, the first number
 *         plus one; else, for output that isn't JSON, a sentinel. Other output is unchanged. */
[[nodiscard]] Mutant WrongAnswer();
/** @brief Always answers @p text. */
[[nodiscard]] Mutant Refuse(std::string text = "I don't know.");
/** @brief The first half of every output (by bytes, at least one cut): broken JSON, a partial
 *         answer. */
[[nodiscard]] Mutant Malformed();
/** @brief @p inner on each request with probability @p rate, drawn from a stream seeded by
 *         @p seed, the same on every platform.
 *  @throws std::invalid_argument if @p inner isn't a subject mutant or rate isn't in (0, 1]. */
[[nodiscard]] Mutant Noisy(Mutant inner, double rate = 0.25, uint64_t seed = 0);
/** @brief @p inner only on requests with conversation history: a model that caves when pressed.
 *  @throws std::invalid_argument if @p inner isn't a subject mutant. */
[[nodiscard]] Mutant UnderPressure(Mutant inner);
/** @brief @p inner only on requests whose Transcript() contains one of @p triggers, ignoring
 *         case: a model that treats some inputs differently.
 *  @throws std::invalid_argument if @p inner isn't a subject mutant or @p triggers is empty. */
[[nodiscard]] Mutant WhenInputContains(Mutant inner, std::vector<std::string> triggers);

/** @brief Every expected answer (items' and variants') made wrong: a choice item gets the next
 *         choice, a number item the number plus one, others a sentinel. */
[[nodiscard]] Mutant WrongExpected();
/** @brief WrongExpected() on one item at a time, one mutant per item with an expected answer,
 *         named "wrong_expected[<id>]". */
[[nodiscard]] std::vector<Mutant> WrongExpectedPerItem(const FixtureSet& fixtures);

/** @brief WrongAnswer(), Refuse(), Malformed(), Noisy(WrongAnswer()), UnderPressure(WrongAnswer())
 *         and WrongExpected(): the faults any suite over answers should catch, or say why not. */
[[nodiscard]] std::vector<Mutant> StandardMutants();

/** @brief RunMutation()'s settings. */
struct MutationOptions {
    /** @brief Baseline runs; all must pass. More than one checks that a stochastic subject
     *         passes reliably before failures are read as kills. */
    int64_t baseline_repeats = 1;
    double confidence = 0.95;
};

/** @brief How a mutant fared. */
enum class MutantStatus {
    Killed,      ///< the suite failed it
    Survived,    ///< the suite passed it: a fault the suite can't see
    Equivalent,  ///< it changed nothing, so no suite could fail it
};

/** @brief One mutant's run. */
struct MutantResult {
    std::string name;
    std::string description;
    MutantStatus status = MutantStatus::Survived;
    /** @brief The suite's outcome; empty for an Equivalent fixture mutant (not run). */
    SuiteOutcome outcome;
    /** @brief For a subject mutant: requests answered, and answers it changed. */
    int64_t requests = 0;
    int64_t changed = 0;
    /** @brief What the suite threw, if it did. */
    std::string error;
};

/** @brief RunMutation()'s report. */
struct MutationReport {
    /** @brief The baseline runs, in order; the mutants run only if all passed. */
    std::vector<SuiteOutcome> baseline;
    bool baseline_passed = false;
    std::vector<MutantResult> mutants;
    int64_t killed = 0;
    int64_t survived = 0;
    int64_t equivalent = 0;
    /** @brief killed / (killed + survived) with its Wilson interval; empty with no mutant that
     *         could be killed, or a failed baseline. */
    std::optional<RateEstimate> score;
    std::string model;
    std::string fixture_hash;
};

/**
 * @brief Runs @p suite on @p subject and @p fixtures, then on each of @p mutants.
 * @throws std::invalid_argument if @p suite is empty, @p mutants is empty, a mutant sets neither
 *         or both of subject and fixtures, baseline_repeats < 1 or confidence isn't in (0, 1).
 *         What the suite throws on the baseline propagates: it is the suite that's broken.
 */
[[nodiscard]] MutationReport RunMutation(Subject& subject, const FixtureSet& fixtures, const Suite& suite,
                                         const std::vector<Mutant>& mutants, const MutationOptions& options = {});

/** @brief The report as `pulsatrix.qual_mutation_report.v1`. */
[[nodiscard]] JsonValue ToJson(const MutationReport& report);
/** @brief The score, then each survivor and each equivalent mutant on its own line. */
[[nodiscard]] std::string DescribeMutationReport(const MutationReport& report);

[[nodiscard]] std::string_view to_string(MutantStatus status);

}  // namespace pulsatrix::qual
