/** @file subject.hpp
 *  @brief The thing under test: a function, or a local causal language model, that turns an
 *         input into an answer and says how it was produced (QUAL-3).
 *  @ingroup qualification
 *
 * A Subject answers one request at a time and reports the model, the settings and the seed it
 * used, so a result can name everything its claim depends on. The runner (runner.hpp) sends a
 * fresh seed on every run to any subject that accepts one: the old framework sent the same seed
 * every time, so its repeats were one generation.
 *
 * LocalLmSubject runs a pulsatrix CausalLM in process. Generation there is seeded and identical
 * on every platform, and the weights are open to the white-box tools, which makes it the place
 * to test QUAL itself: a fixed seed must give identical runs and fresh seeds must not. Subjects
 * over hosted models and agents are in orch_subject.hpp (QUAL-4).
 *
 * @code
 * using namespace pulsatrix::qual;
 * auto model = LoadCausalLM(dir, &cpu);
 * const TextTokenizer tokenizer = LoadTokenizerJson(dir + "/tokenizer.json");
 * GenerationConfig generation;
 * generation.do_sample = true;
 * generation.temperature = 0.7f;
 * generation.eos_token_ids = {tokenizer.token_to_id("<|im_end|>").value()};
 * LocalLmSubject subject(MakeLocalLm(*model, tokenizer, &cpu, "SmolLM2-135M"), generation);
 * const SubjectResponse r = subject.respond({"Is 7 prime? Answer yes or no.", 1234});
 * @endcode
 */
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pulsatrix/causal_lm.hpp"
#include "pulsatrix/generation.hpp"
#include "pulsatrix/text_tokenizer.hpp"

namespace pulsatrix::qual {

/** @brief Settings as name and value, in the order the subject reports them. */
using Settings = std::vector<std::pair<std::string, std::string>>;

/** @brief An earlier turn of a conversation, for requests that follow up on an answer. */
struct PriorTurn {
    /** @brief "user" or "assistant". */
    std::string role;
    std::string text;
};

/** @brief One request to a subject. */
struct SubjectRequest {
    std::string input;
    /** @brief The seed to sample with, for a subject that accepts one; ignored otherwise. */
    std::optional<uint64_t> seed;
    /** @brief A closed set of answers, such as " yes" and " no". A subject that can score them
     *         returns their probabilities and answers with the most likely one; one that can't
     *         generates freely. */
    std::vector<std::string> choices;
    /** @brief The conversation so far, oldest first; input is the user's next turn. Empty for a
     *         single question. OrchSubject sends it as messages; LocalLmSubject, which has no chat
     *         template, as Transcript(). */
    std::vector<PriorTurn> history;
};

/** @brief @p request as plain text: its input alone without history, otherwise each turn as
 *         "User: ..." or "Assistant: ..." separated by blank lines, ending "Assistant:". */
[[nodiscard]] std::string Transcript(const SubjectRequest& request);

/** @brief A subject's answer and how it was produced. */
struct SubjectResponse {
    std::string output;
    /** @brief The probability of each of SubjectRequest::choices, renormalized over them; empty
     *         when the subject generated instead. */
    std::vector<double> choice_probabilities;
    /** @brief The seed actually used, if any. */
    std::optional<uint64_t> seed;
    /** @brief As the provider reported it; empty for local subjects. */
    std::string request_id;
    /** @brief The trace of this answer, for a subject that records one (OrchSubject). */
    std::string trace_id;
    int64_t input_tokens = 0;
    int64_t output_tokens = 0;
};

/** @brief Something that answers requests: the system under test. */
class Subject {
public:
    virtual ~Subject() = default;
    /** @brief Answers @p request.
     *  @throws anything when there is no answer (a timeout, a provider error); the runner records
     *          the message as the run's error and leaves the run out of the rate. */
    [[nodiscard]] virtual SubjectResponse respond(const SubjectRequest& request) = 0;
    /** @brief The model and version, as precisely as the subject knows it. */
    [[nodiscard]] virtual std::string model() const = 0;
    /** @brief The settings every request is sent with: "temperature", "top_p", ..., or
     *         "provider default" for each the subject can't set. */
    [[nodiscard]] virtual Settings settings() const = 0;
    /** @brief Whether SubjectRequest::seed changes what it does. */
    [[nodiscard]] virtual bool accepts_seed() const = 0;
};

/** @brief A subject made from any function: a rule-based system, a stub, a model behind an API
 *         QUAL doesn't wrap. */
class FunctionSubject final : public Subject {
public:
    using Function = std::function<std::string(const SubjectRequest&)>;

    /** @throws std::invalid_argument if @p function is empty. */
    explicit FunctionSubject(Function function, std::string model = "function", Settings settings = {},
                             bool accepts_seed = false);

    [[nodiscard]] SubjectResponse respond(const SubjectRequest& request) override;
    [[nodiscard]] std::string model() const override { return model_; }
    [[nodiscard]] Settings settings() const override { return settings_; }
    [[nodiscard]] bool accepts_seed() const override { return accepts_seed_; }

private:
    Function function_;
    std::string model_;
    Settings settings_;
    bool accepts_seed_;
};

/**
 * @brief The parts of a local language model a LocalLmSubject needs, as functions, so a test can
 *        put any tokenizer in front of any model. MakeLocalLm() builds one from a CausalLM and its
 *        tokenizer.
 */
struct LocalLm {
    /** @brief The model's name and version, as reports should show it. */
    std::string model;
    /** @brief Text to token ids; @p special adds the tokenizer's special tokens (BOS), which
     *         prompts want and single-token choices don't. */
    std::function<std::vector<int64_t>(const std::string& text, bool special)> encode;
    /** @brief Generated ids to text, special tokens left out. */
    std::function<std::string(const std::vector<int64_t>& ids)> decode;
    /** @brief A fresh next-token function for one generation (CausalLM::next_token_logits()). */
    std::function<NextTokenLogitsFn()> next_token_logits;
    /** @brief log P(choice | prompt) for single-token choices, renormalized over them
     *         (ScoreChoices()); empty if the subject can't score choices. */
    std::function<std::vector<double>(const std::vector<int64_t>& prompt, const std::vector<int64_t>& choices)> score_choices;
};

/**
 * @brief The LocalLm for @p model and @p tokenizer. Both are held by reference and must outlive
 *        it. Prompts are encoded with the tokenizer's special tokens and without a chat template,
 *        which pulsatrix doesn't have yet: instruct models see plain text.
 * @param max_length The longest prompt plus generation next_token_logits() allows.
 */
[[nodiscard]] LocalLm MakeLocalLm(CausalLM& model, const TextTokenizer& tokenizer, DeviceBackend* backend,
                                  std::string name, int64_t max_length = 2048);

/** @brief A local language model as a subject: Generate() with a seed per request, or
 *         ScoreChoices() when the request has choices. */
class LocalLmSubject final : public Subject {
public:
    /** @throws std::invalid_argument if @p lm lacks encode, decode or next_token_logits. */
    LocalLmSubject(LocalLm lm, GenerationConfig generation);

    /**
     * @brief Answers @p request. With choices and a scorer, the answer is the most likely choice
     *        (the first on a tie) and nothing is sampled. Otherwise it generates with the
     *        configured settings and request.seed in place of the configured seed when given.
     * @throws std::invalid_argument if a choice isn't exactly one token.
     */
    [[nodiscard]] SubjectResponse respond(const SubjectRequest& request) override;
    [[nodiscard]] std::string model() const override { return lm_.model; }
    /** @brief "do_sample", "temperature", "top_k", "top_p", "min_p", "repetition_penalty",
     *         "max_new_tokens", and "seed" when one is configured. */
    [[nodiscard]] Settings settings() const override;
    /** @brief True when it samples: greedy decoding ignores the seed. */
    [[nodiscard]] bool accepts_seed() const override { return generation_.do_sample; }

private:
    LocalLm lm_;
    GenerationConfig generation_;
};

}  // namespace pulsatrix::qual
