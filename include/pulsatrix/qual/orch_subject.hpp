/** @file orch_subject.hpp
 *  @brief A hosted model or an agent as the subject under test: an orch provider, with or
 *         without tools, every run traced (QUAL-4).
 *  @ingroup qualification
 *
 * OrchSubject sends each request's input as a user message after the base request's messages
 * and runs the tool loop to its answer. Each run is recorded by a TraceRecorder, and the
 * response carries the trace's id, which the runner keeps in the run's record, so a failed run
 * can be looked up turn by turn.
 *
 * Seeds go only to providers that take one (orch::Provider::supports_seed(): OpenAI-compatible
 * servers, not the Anthropic API), reduced to 31 bits because servers differ in the integer they
 * accept. Even seeded, hosted models vary (batching on the server), so their results are
 * claims about a stochastic system under the recorded settings. The model a claim names is the
 * one the provider reported in its answers, which pins the version better than the alias asked
 * for.
 *
 * A hosted model can't score choices: requests with choices are answered by generating, and the
 * fixture's choice match reads the answer.
 *
 * Needs the orchestrator (`PULSATRIX_ENABLE_ORCHESTRATOR`).
 *
 * @code
 * using namespace pulsatrix;
 * auto provider = orch::MakeOpenAiCompatibleProvider({});
 * orch::ChatRequest base;
 * base.model = "qwen2.5-7b-instruct";
 * base.temperature = 0.7;
 * qual::OrchSubject subject(*provider, base);
 * qual::RunOptions options;
 * options.runs = 5;
 * const qual::FixtureRun run = qual::RunFixtures(subject, fixtures, "sampling_stability", options);
 * std::ofstream("traces.json") << WriteJson(qual::ToOtlpJson(subject.recorder().traces()));
 * @endcode
 */
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "pulsatrix/orch/provider.hpp"
#include "pulsatrix/orch/tool_loop.hpp"
#include "pulsatrix/qual/subject.hpp"
#include "pulsatrix/qual/trace.hpp"

namespace pulsatrix::qual {

/** @brief How an OrchSubject runs. */
struct OrchSubjectOptions {
    /** @brief The most requests per run. A run that reaches it with the model still calling
     *         tools has no answer, and is an error. */
    int max_turns = 20;
    /** @brief The traces' `gen_ai.agent.name`. */
    std::string agent = "agent";
    /** @brief Send each run's seed when the provider takes one. */
    bool send_seed = true;
    /** @brief Seed the trace ids, so the same runs repeat them (for tests); random when empty. */
    std::optional<uint64_t> trace_seed;
};

/** @brief The settings a request to @p provider is sent with, as OrchSubject and
 *         RunAgentTasks() report them: "provider", "model", "temperature" ("provider default"
 *         when unset), "max_tokens", "max_turns", "tools" and "seed" ("per run", or why not). */
[[nodiscard]] Settings RequestSettings(const orch::Provider& provider, const orch::ChatRequest& request, int max_turns,
                                       bool send_seed);

/** @brief An orch provider as a subject. */
class OrchSubject final : public Subject {
public:
    /**
     * @param provider held by reference; it must outlive the subject
     * @param base the model, system prompt, tools and settings of every request, and any
     *        messages to put before the input
     * @param execute runs the tools the model calls; empty when @p base has no tools, and then a
     *        call is answered with an error
     * @throws std::invalid_argument if @p base has no model, has tools but @p execute is empty,
     *         or options.max_turns < 1.
     */
    OrchSubject(orch::Provider& provider, orch::ChatRequest base, orch::ToolExecutor execute = {},
                OrchSubjectOptions options = {});

    /** @throws orch::ProviderError and orch::HttpError as the provider does, and
     *          std::runtime_error when the run reaches the turn limit. The trace is kept either way. */
    [[nodiscard]] SubjectResponse respond(const SubjectRequest& request) override;
    /** @brief The models the provider reported, joined with ", " in order of first appearance;
     *         the requested model until there is an answer. */
    [[nodiscard]] std::string model() const override;
    /** @brief RequestSettings() of the base request. */
    [[nodiscard]] Settings settings() const override;
    [[nodiscard]] bool accepts_seed() const override;

    [[nodiscard]] const TraceRecorder& recorder() const { return recorder_; }
    [[nodiscard]] TraceRecorder& recorder() { return recorder_; }

private:
    orch::Provider& provider_;
    orch::ChatRequest base_;
    orch::ToolExecutor execute_;
    OrchSubjectOptions options_;
    TraceRecorder recorder_;
    std::vector<std::string> models_;
};

}  // namespace pulsatrix::qual
