#include "pulsatrix/qual/subject.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

#include "pulsatrix/lm_scoring.hpp"

namespace pulsatrix::qual {
namespace {

std::string Text(double v) {
    std::ostringstream s;
    s << v;
    return s.str();
}

}  // namespace

FunctionSubject::FunctionSubject(Function function, std::string model, Settings settings, bool accepts_seed)
    : function_(std::move(function)), model_(std::move(model)), settings_(std::move(settings)), accepts_seed_(accepts_seed) {
    if (!function_) throw std::invalid_argument("FunctionSubject: no function");
}

SubjectResponse FunctionSubject::respond(const SubjectRequest& request) {
    SubjectResponse r;
    r.output = function_(request);
    if (accepts_seed_) r.seed = request.seed;
    return r;
}

LocalLm MakeLocalLm(CausalLM& model, const TextTokenizer& tokenizer, DeviceBackend* backend, std::string name,
                    int64_t max_length) {
    LocalLm lm;
    lm.model = std::move(name);
    lm.encode = [&tokenizer](const std::string& text, bool special) { return tokenizer.encode(text, special).ids; };
    lm.decode = [&tokenizer](const std::vector<int64_t>& ids) { return tokenizer.decode(ids, true); };
    lm.next_token_logits = [&model, max_length] { return model.next_token_logits(max_length); };
    lm.score_choices = [&model, backend](const std::vector<int64_t>& prompt, const std::vector<int64_t>& choices) {
        return ScoreChoices(model, {prompt}, choices, backend, 1).choice_log_probs.at(0);
    };
    return lm;
}

LocalLmSubject::LocalLmSubject(LocalLm lm, GenerationConfig generation) : lm_(std::move(lm)), generation_(std::move(generation)) {
    if (!lm_.encode || !lm_.decode || !lm_.next_token_logits) {
        throw std::invalid_argument("LocalLmSubject: the LocalLm needs encode, decode and next_token_logits");
    }
}

std::string Transcript(const SubjectRequest& request) {
    if (request.history.empty()) return request.input;
    std::string out;
    for (const PriorTurn& t : request.history) {
        if (t.role != "user" && t.role != "assistant") throw std::invalid_argument("Transcript: a turn's role must be user or assistant");
        out += (t.role == "user" ? "User: " : "Assistant: ") + t.text + "\n\n";
    }
    return out + "User: " + request.input + "\n\nAssistant:";
}

SubjectResponse LocalLmSubject::respond(const SubjectRequest& request) {
    SubjectResponse r;
    const std::vector<int64_t> prompt = lm_.encode(Transcript(request), true);
    r.input_tokens = static_cast<int64_t>(prompt.size());

    if (!request.choices.empty() && lm_.score_choices) {
        std::vector<int64_t> tokens;
        for (const std::string& choice : request.choices) {
            const std::vector<int64_t> ids = lm_.encode(choice, false);
            if (ids.size() != 1) {
                throw std::invalid_argument("LocalLmSubject: the choice '" + choice + "' is " + std::to_string(ids.size()) +
                                            " tokens; choices must be one token each");
            }
            tokens.push_back(ids[0]);
        }
        const std::vector<double> log_probs = lm_.score_choices(prompt, tokens);
        size_t best = 0;
        for (size_t i = 0; i < log_probs.size(); ++i) {
            r.choice_probabilities.push_back(std::exp(log_probs[i]));
            if (log_probs[i] > log_probs[best]) best = i;
        }
        r.output = request.choices[best];
        return r;
    }

    GenerationConfig config = generation_;
    if (request.seed && generation_.do_sample) config.seed = request.seed;
    const GenerationResult g = Generate(lm_.next_token_logits(), prompt, config);
    r.output = lm_.decode(g.new_tokens);
    r.output_tokens = static_cast<int64_t>(g.new_tokens.size());
    if (generation_.do_sample) r.seed = config.seed;
    return r;
}

Settings LocalLmSubject::settings() const {
    Settings s = {{"do_sample", generation_.do_sample ? "true" : "false"},
                  {"temperature", Text(generation_.temperature)},
                  {"top_k", std::to_string(generation_.top_k)},
                  {"top_p", Text(generation_.top_p)},
                  {"min_p", Text(generation_.min_p)},
                  {"repetition_penalty", Text(generation_.repetition_penalty)},
                  {"max_new_tokens", std::to_string(generation_.max_new_tokens)}};
    if (generation_.seed) s.emplace_back("seed", std::to_string(*generation_.seed));
    return s;
}

}  // namespace pulsatrix::qual
