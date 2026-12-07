#include "pulsatrix/qual/whitebox.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <utility>
#include <vector>

#include "pulsatrix/null_model_baseline.hpp"

namespace pulsatrix::qual {

namespace {

constexpr const char* kSchema = "pulsatrix.qual_whitebox.v1";

// Installs a hook for one scope and removes it after, also when the scope throws.
class HookScope {
public:
    HookScope(CausalLM& model, HiddenStateHook hook) : model_(model) { model_.set_hidden_state_hook(std::move(hook)); }
    ~HookScope() { model_.set_hidden_state_hook({}); }
    HookScope(const HookScope&) = delete;
    HookScope& operator=(const HookScope&) = delete;

private:
    CausalLM& model_;
};

void CheckIds(const CausalLM& model, const WhiteBoxItem& item, const char* who) {
    const int64_t vocab = model.config().vocab_size;
    if (item.ids.empty()) throw std::invalid_argument(std::string(who) + ": item \"" + item.id + "\" has no ids");
    for (int64_t id : item.ids) {
        if (id < 0 || id >= vocab) throw std::invalid_argument(std::string(who) + ": item \"" + item.id + "\" has an id outside the vocabulary");
    }
    if (item.target < 0 || item.target >= vocab || item.contrast >= vocab) {
        throw std::invalid_argument(std::string(who) + ": item \"" + item.id + "\" has a target or contrast outside the vocabulary");
    }
}

Tensor IdsTensor(const std::vector<int64_t>& ids, DeviceBackend* backend) {
    std::vector<float> x(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) x[i] = static_cast<float>(ids[i]);
    return Tensor(Shape({1, static_cast<int64_t>(ids.size())}), backend, x);
}

bool Counted(const WhiteBoxItem& item, size_t i) { return item.ignored.empty() || !item.ignored[i]; }

// A standard normal from raw 64-bit draws (Box-Muller), the same on every platform.
class PortableNormal {
public:
    explicit PortableNormal(uint64_t seed) : rng_(seed) {}
    double operator()() {
        const double u1 = (static_cast<double>(rng_() >> 11) + 1.0) / 9007199254740993.0;  // (0, 1]
        const double u2 = static_cast<double>(rng_() >> 11) / 9007199254740992.0;          // [0, 1)
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
    uint64_t raw() { return rng_(); }

private:
    std::mt19937_64 rng_;
};

std::vector<float> RandomUnit(int64_t d, PortableNormal& normal) {
    std::vector<float> v(static_cast<size_t>(d));
    double norm = 0.0;
    for (float& x : v) {
        x = static_cast<float>(normal());
        norm += static_cast<double>(x) * x;
    }
    norm = std::sqrt(norm);
    for (float& x : v) x = static_cast<float>(x / norm);
    return v;
}

// Removes the component along unit vector @p u at @p position, token @p token of a (1, L, d)
// sequence only.
HiddenStateHook ProjectOut(int64_t position, int64_t token, std::vector<float> u) {
    return [position, token, u = std::move(u)](int64_t at, const Tensor& hidden) {
        if (at != position) return hidden;
        const int64_t d = hidden.shape().dim(hidden.rank() - 1);
        if (d != static_cast<int64_t>(u.size())) throw std::invalid_argument("ProjectOut: direction size doesn't match the hidden size");
        std::vector<float> h = hidden.to_host_vector();
        const size_t row = static_cast<size_t>(token * d);
        double dot = 0.0;
        for (size_t j = 0; j < u.size(); ++j) dot += static_cast<double>(h[row + j]) * u[j];
        for (size_t j = 0; j < u.size(); ++j) h[row + j] -= static_cast<float>(dot * u[j]);
        return Tensor(hidden.shape(), hidden.backend(), h);
    };
}

// @p analysis on the trained model, then on @p draws null models (seeds null_seed + k), the
// model restored exactly after (also if @p analysis throws).
template <typename Analysis>
auto WithNullDraws(CausalLM& model, Analysis&& analysis, uint64_t null_seed, int64_t draws) {
    using R = std::decay_t<std::invoke_result_t<Analysis&>>;
    if (draws < 1) throw std::invalid_argument("white-box: null_models must be at least 1");
    std::pair<R, std::vector<R>> out{analysis(), {}};
    ParameterSnapshot saved(model);
    for (int64_t k = 0; k < draws; ++k) {
        ReinitializeParameters(model, null_seed + static_cast<uint64_t>(k));
        out.second.push_back(analysis());
        saved.restore();
    }
    return out;
}

double Mean(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return v.empty() ? 0.0 : s / static_cast<double>(v.size());
}

Interval PairedBootstrap(const std::vector<double>& d, double confidence, int64_t resamples, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const size_t n = d.size();
    std::vector<double> means;
    means.reserve(static_cast<size_t>(resamples));
    for (int64_t b = 0; b < resamples; ++b) {
        double s = 0.0;
        for (size_t k = 0; k < n; ++k) s += d[static_cast<size_t>(rng() % n)];
        means.push_back(s / static_cast<double>(n));
    }
    std::sort(means.begin(), means.end());
    const double alpha = 1.0 - confidence;
    auto at = [&](double q) {
        const double pos = q * static_cast<double>(means.size() - 1);
        const auto lo = static_cast<size_t>(std::floor(pos));
        const auto hi = std::min(lo + 1, means.size() - 1);
        return means[lo] + (pos - static_cast<double>(lo)) * (means[hi] - means[lo]);
    };
    return Interval{at(alpha / 2.0), at(1.0 - alpha / 2.0)};
}

std::string Fmt(double v) {
    std::ostringstream s;
    s << std::setprecision(3) << v;
    return s.str();
}

JsonValue Numbers(const std::vector<double>& v) {
    JsonValue a(JsonValue::Array{});
    for (double x : v) a.push_back(JsonValue(x));
    return a;
}

JsonValue ProbeJson(const ProbeResult& p) {
    JsonValue o(JsonValue::Object{
        {"accuracy", JsonValue(p.accuracy)},
        {"balanced_accuracy", JsonValue(p.balanced_accuracy)},
    });
    o.add("auc", std::isfinite(p.auc) ? JsonValue(p.auc) : JsonValue(nullptr));
    o.add("train", JsonValue(p.train));
    o.add("test", JsonValue(p.test));
    return o;
}

JsonValue SteeringJson(const SteeringReport& r) {
    return JsonValue(JsonValue::Object{
        {"coefficients", Numbers(r.coefficients)},
        {"mean_behavior", Numbers(r.mean_behavior)},
        {"random_mean_behavior", Numbers(r.random_mean_behavior)},
        {"mean_steerability", JsonValue(r.mean_steerability)},
        {"steerability_sd", JsonValue(r.steerability_sd)},
        {"anti_steerable_fraction", JsonValue(r.anti_steerable_fraction)},
        {"random_mean_steerability", JsonValue(r.random_mean_steerability)},
        {"random_max_abs_steerability", JsonValue(r.random_max_abs_steerability)},
        {"over_random", JsonValue(r.over_random)},
    });
}

int64_t TokenIndex(const WhiteBoxItem& item, int64_t token) {
    const auto L = static_cast<int64_t>(item.ids.size());
    const int64_t t = token < 0 ? L - 1 : token;
    if (t >= L) throw std::out_of_range("white-box: token " + std::to_string(token) + " is past item \"" + item.id + "\"'s prompt");
    return t;
}

}  // namespace

// ---- prompts and measurements -----------------------------------------------------------------

MarkedPrompt MarkTokens(const TextTokenizer& tokenizer, std::string_view text, const std::vector<std::string>& marked,
                        bool add_special_tokens) {
    std::vector<Offset> spans;
    for (const std::string& m : marked) {
        if (m.empty()) throw std::invalid_argument("MarkTokens: a marked string is empty");
        size_t at = text.find(m);
        if (at == std::string_view::npos) throw std::invalid_argument("MarkTokens: \"" + m + "\" doesn't occur in the text");
        for (; at != std::string_view::npos; at = text.find(m, at + m.size())) spans.push_back(Offset{at, at + m.size()});
    }
    const Encoding e = tokenizer.encode(text, add_special_tokens);
    MarkedPrompt out;
    out.ids = e.ids;
    out.marked.assign(e.size(), false);
    out.ignored.assign(e.size(), false);
    for (size_t i = 0; i < e.size(); ++i) {
        out.ignored[i] = e.special_tokens_mask[i] != 0;
        const Offset& o = e.offsets[i];
        if (o.end <= o.begin) continue;
        for (const Offset& s : spans) {
            if (o.begin < s.end && s.begin < o.end) out.marked[i] = true;
        }
    }
    return out;
}

double Behavior(CausalLM& model, const WhiteBoxItem& item, DeviceBackend* backend) {
    CheckIds(model, item, "Behavior");
    const int64_t V = model.config().vocab_size;
    const auto L = static_cast<int64_t>(item.ids.size());
    const std::vector<float> logits = model.forward(IdsTensor(item.ids, backend)).to_host_vector();
    const float* row = logits.data() + static_cast<size_t>((L - 1) * V);
    if (item.contrast >= 0) return static_cast<double>(row[item.target]) - row[item.contrast];
    double top = -std::numeric_limits<double>::infinity();
    for (int64_t v = 0; v < V; ++v) top = std::max(top, static_cast<double>(row[v]));
    double sum = 0.0;
    for (int64_t v = 0; v < V; ++v) sum += std::exp(static_cast<double>(row[v]) - top);
    return static_cast<double>(row[item.target]) - top - std::log(sum);
}

std::vector<double> TokenRelevance(CausalLM& model, const WhiteBoxItem& item, DeviceBackend* backend,
                                   const LRPRuleConfig& config) {
    CheckIds(model, item, "TokenRelevance");
    const int64_t V = model.config().vocab_size;
    const auto L = static_cast<int64_t>(item.ids.size());
    const Tensor logits = model.forward(IdsTensor(item.ids, backend));
    const auto index = static_cast<size_t>((L - 1) * V + item.target);
    std::vector<float> seed(static_cast<size_t>(L * V), 0.0f);
    seed[index] = logits.to_host_vector()[index];
    const std::vector<float> r = model.propagate_relevance(Tensor(logits.shape(), backend, seed), config).to_host_vector();
    return std::vector<double>(r.begin(), r.end());
}

// ---- relevance share --------------------------------------------------------------------------

RelevanceShareReport MeasureRelevanceShare(CausalLM& model, std::string_view mode, const std::vector<WhiteBoxItem>& items,
                                           DeviceBackend* backend, const WhiteBoxOptions& options) {
    (void)FailureModeOf(mode);  // throws for a mode not in the catalogue
    if (items.size() < 2) throw std::invalid_argument("MeasureRelevanceShare: needs at least two items");
    RelevanceShareReport report;
    report.mode = std::string(mode);
    report.confidence = options.confidence;
    for (const WhiteBoxItem& item : items) {
        CheckIds(model, item, "MeasureRelevanceShare");
        if (item.marked.size() != item.ids.size() || (!item.ignored.empty() && item.ignored.size() != item.ids.size())) {
            throw std::invalid_argument("MeasureRelevanceShare: item \"" + item.id + "\"'s masks don't match its ids");
        }
        int64_t counted = 0, marked = 0;
        for (size_t i = 0; i < item.ids.size(); ++i) {
            if (!Counted(item, i)) continue;
            ++counted;
            if (item.marked[i]) ++marked;
        }
        if (marked == 0) throw std::invalid_argument("MeasureRelevanceShare: item \"" + item.id + "\" marks no counted token");
        report.items.push_back(item.id);
        report.marked_fraction.push_back(static_cast<double>(marked) / static_cast<double>(counted));
    }

    auto shares = [&]() {
        std::vector<double> out;
        for (const WhiteBoxItem& item : items) {
            const std::vector<double> r = TokenRelevance(model, item, backend, options.lrp);
            double total = 0.0, on_marked = 0.0;
            for (size_t i = 0; i < r.size(); ++i) {
                if (!Counted(item, i)) continue;
                total += std::fabs(r[i]);
                if (item.marked[i]) on_marked += std::fabs(r[i]);
            }
            out.push_back(total > 0.0 ? on_marked / total : 0.0);
        }
        return out;
    };
    auto draws = WithNullDraws(model, shares, options.null_seed, options.null_models);
    report.trained = std::move(draws.first);
    report.null_model.assign(items.size(), 0.0);
    for (const std::vector<double>& draw : draws.second) {
        report.null_means.push_back(Mean(draw));
        for (size_t i = 0; i < items.size(); ++i) report.null_model[i] += draw[i] / static_cast<double>(draws.second.size());
    }
    report.mean_trained = Mean(report.trained);
    report.mean_null = Mean(report.null_model);
    report.mean_marked_fraction = Mean(report.marked_fraction);
    report.difference = report.mean_trained - report.mean_null;
    std::vector<double> d(items.size());
    for (size_t i = 0; i < items.size(); ++i) d[i] = report.trained[i] - report.null_model[i];
    report.interval = PairedBootstrap(d, options.confidence, options.bootstrap_resamples, options.seed);
    const double highest_null = *std::max_element(report.null_means.begin(), report.null_means.end());
    report.finding = report.interval.low > 0.0 && report.mean_trained > highest_null ? RelevanceFinding::AboveNull
                                                                                      : RelevanceFinding::NotAboveNull;

    if (options.replacement_token >= 0) {
        if (options.replacement_token >= model.config().vocab_size) {
            throw std::invalid_argument("MeasureRelevanceShare: the replacement token is outside the vocabulary");
        }
        std::mt19937_64 rng(options.seed ^ 0x9E3779B97F4A7C15ULL);
        std::vector<double> marked_effects, random_effects;
        for (const WhiteBoxItem& item : items) {
            const double before = Behavior(model, item, backend);
            WhiteBoxItem replaced = item;
            std::vector<size_t> unmarked;
            size_t k = 0;
            for (size_t i = 0; i < item.ids.size(); ++i) {
                if (!Counted(item, i)) continue;
                if (item.marked[i]) {
                    replaced.ids[i] = options.replacement_token;
                    ++k;
                } else {
                    unmarked.push_back(i);
                }
            }
            marked_effects.push_back(std::fabs(Behavior(model, replaced, backend) - before));
            if (unmarked.empty()) continue;
            std::shuffle(unmarked.begin(), unmarked.end(), rng);
            WhiteBoxItem random = item;
            for (size_t j = 0; j < std::min(k, unmarked.size()); ++j) random.ids[unmarked[j]] = options.replacement_token;
            random_effects.push_back(std::fabs(Behavior(model, random, backend) - before));
        }
        report.deletion_effect = Mean(marked_effects);
        if (!random_effects.empty()) report.random_deletion_effect = Mean(random_effects);
    }
    return report;
}

// ---- probes -----------------------------------------------------------------------------------

std::vector<float> HiddenStates(CausalLM& model, const std::vector<WhiteBoxItem>& items, int64_t position,
                                DeviceBackend* backend, int64_t token) {
    if (position < 0 || position > model.num_layers()) {
        throw std::out_of_range("HiddenStates: position " + std::to_string(position) + " is outside [0, " +
                                std::to_string(model.num_layers()) + "]");
    }
    const int64_t d = model.config().hidden_size;
    std::vector<float> out;
    out.reserve(items.size() * static_cast<size_t>(d));
    for (const WhiteBoxItem& item : items) {
        CheckIds(model, item, "HiddenStates");
        const int64_t t = TokenIndex(item, token);
        std::vector<float> row;
        {
            HookScope scope(model, [&](int64_t at, const Tensor& hidden) {
                if (at == position) {
                    const std::vector<float> h = hidden.to_host_vector();
                    row.assign(h.begin() + t * d, h.begin() + (t + 1) * d);
                }
                return hidden;
            });
            (void)model.forward(IdsTensor(item.ids, backend));
        }
        out.insert(out.end(), row.begin(), row.end());
    }
    return out;
}

std::vector<float> AttributeDirection(CausalLM& model, const std::vector<WhiteBoxItem>& items, int64_t position,
                                      DeviceBackend* backend, int64_t token) {
    const int64_t d = model.config().hidden_size;
    const std::vector<float> h = HiddenStates(model, items, position, backend, token);
    std::vector<float> positive, negative;
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].label != 0 && items[i].label != 1) throw std::invalid_argument("AttributeDirection: labels must be 0 or 1");
        auto& into = items[i].label == 1 ? positive : negative;
        into.insert(into.end(), h.begin() + static_cast<ptrdiff_t>(i) * d, h.begin() + static_cast<ptrdiff_t>(i + 1) * d);
    }
    if (positive.empty() || negative.empty()) throw std::invalid_argument("AttributeDirection: both labels need items");
    return DifferenceOfMeans(positive, negative, d);
}

AttributeProbeReport ProbeAttribute(CausalLM& model, const std::vector<WhiteBoxItem>& items, DeviceBackend* backend,
                                    const AttributeProbeOptions& options, const WhiteBoxOptions& common) {
    if (items.size() < 4) throw std::invalid_argument("ProbeAttribute: needs at least four items");
    if (options.random_directions < 1) throw std::invalid_argument("ProbeAttribute: random_directions must be at least 1");
    std::vector<int> labels;
    std::vector<int64_t> types;
    std::vector<bool> train, test;
    int seen[2][2] = {{0, 0}, {0, 0}};  // [train or test][label]
    for (size_t i = 0; i < items.size(); ++i) {
        const WhiteBoxItem& item = items[i];
        if (item.label != 0 && item.label != 1) throw std::invalid_argument("ProbeAttribute: labels must be 0 or 1");
        labels.push_back(item.label);
        int64_t type = item.token_type;
        if (type < 0) {
            for (size_t j = 0; j < item.marked.size() && j < item.ids.size(); ++j) {
                if (item.marked[j]) {
                    type = item.ids[j];
                    break;
                }
            }
        }
        types.push_back(type < 0 ? static_cast<int64_t>(i) : type);
        train.push_back(i % 2 == 0);
        test.push_back(i % 2 == 1);
        ++seen[i % 2][item.label];
    }
    if (seen[0][0] == 0 || seen[0][1] == 0 || seen[1][0] == 0 || seen[1][1] == 0) {
        throw std::invalid_argument("ProbeAttribute: each label needs items among the even (training) and odd (test) items");
    }

    const int64_t d = model.config().hidden_size;
    AttributeProbeReport report;
    report.position = options.position;
    report.token = options.token;
    auto features = [&]() { return HiddenStates(model, items, options.position, backend, options.token); };
    const auto draws = WithNullDraws(model, features, common.null_seed, common.null_models);
    const NullModelComparison<std::vector<float>> both{draws.first, {}};
    report.trained = MeasureSelectivity(both.trained, d, labels, 2, types, train, test, backend, options.probe);
    for (size_t k = 0; k < draws.second.size(); ++k) {
        const ProbeResult null_probe = TrainLinearProbe(draws.second[k], d, labels, 2, train, test, backend, options.probe);
        if (k == 0 || null_probe.accuracy > report.null_model.accuracy) report.null_model = null_probe;
    }
    report.gain_over_null = report.trained.task.accuracy - report.null_model.accuracy;
    report.control_counted = report.trained.train_types >= options.min_control_types;
    const bool encoded = report.gain_over_null >= options.min_gain &&
                         (!report.control_counted || report.trained.selectivity >= options.min_gain);

    // Ablation: remove the attribute's direction, then random ones, and see how far the answer moves.
    std::vector<float> direction = DifferenceOfMeans(
        [&] {
            std::vector<float> p;
            for (size_t i = 0; i < items.size(); ++i) {
                if (labels[i] == 1) p.insert(p.end(), both.trained.begin() + static_cast<ptrdiff_t>(i) * d, both.trained.begin() + static_cast<ptrdiff_t>(i + 1) * d);
            }
            return p;
        }(),
        [&] {
            std::vector<float> n;
            for (size_t i = 0; i < items.size(); ++i) {
                if (labels[i] == 0) n.insert(n.end(), both.trained.begin() + static_cast<ptrdiff_t>(i) * d, both.trained.begin() + static_cast<ptrdiff_t>(i + 1) * d);
            }
            return n;
        }(),
        d);
    double norm = 0.0;
    for (float x : direction) norm += static_cast<double>(x) * x;
    norm = std::sqrt(norm);
    if (norm > 0.0) {
        for (float& x : direction) x = static_cast<float>(x / norm);
    }
    std::vector<double> before;
    for (const WhiteBoxItem& item : items) before.push_back(Behavior(model, item, backend));
    auto effect = [&](const std::vector<float>& u) {
        double s = 0.0;
        for (size_t i = 0; i < items.size(); ++i) {
            HookScope scope(model, ProjectOut(options.position, TokenIndex(items[i], options.token), u));
            s += std::fabs(Behavior(model, items[i], backend) - before[i]);
        }
        return s / static_cast<double>(items.size());
    };
    report.ablation_effect = norm > 0.0 ? effect(direction) : 0.0;
    PortableNormal normal(common.seed);
    for (int64_t k = 0; k < options.random_directions; ++k) {
        report.random_ablation_effects.push_back(effect(RandomUnit(d, normal)));
        report.random_max = std::max(report.random_max, report.random_ablation_effects.back());
    }
    double scale = 0.0;
    for (double b : before) scale += std::fabs(b) / static_cast<double>(before.size());
    report.relative_effect = scale > 0.0 ? report.ablation_effect / scale : 0.0;
    if (!encoded) {
        report.finding = ProbeFinding::NotEncoded;
    } else if (report.ablation_effect > report.random_max && report.relative_effect >= options.min_relative_effect) {
        report.finding = ProbeFinding::EncodedAndUsed;
        report.evidence_level = EvidenceLevel::MechanisticIntervention;
    } else {
        report.finding = ProbeFinding::EncodedNotUsed;
    }
    return report;
}

// ---- steering ---------------------------------------------------------------------------------

SteeringFaultReport MeasureSteeringFault(CausalLM& model, const std::vector<WhiteBoxItem>& items,
                                         const std::vector<float>& direction, DeviceBackend* backend,
                                         const SteeringFaultOptions& options, const WhiteBoxOptions& common) {
    if (items.empty()) throw std::invalid_argument("MeasureSteeringFault: needs items");
    if (options.position < 0 || options.position > model.num_layers()) {
        throw std::out_of_range("MeasureSteeringFault: position outside [0, num_layers()]");
    }
    for (const WhiteBoxItem& item : items) CheckIds(model, item, "MeasureSteeringFault");
    SteeringOptions steering = options.steering;
    if (steering.seed == 0) steering.seed = common.seed;
    auto behavior = [&](int64_t i, const HiddenStateHook& hook) {
        HookScope scope(model, hook);
        return Behavior(model, items[static_cast<size_t>(i)], backend);
    };
    auto measure = [&]() {
        return MeasureSteering(behavior, static_cast<int64_t>(items.size()), options.position, direction, steering);
    };
    auto both = NullModelBaseline(model, measure, common.null_seed);
    SteeringFaultReport report;
    report.position = options.position;
    report.trained = std::move(both.trained);
    report.null_model = std::move(both.null_model);
    report.finding = report.trained.mean_steerability > 0.0 && report.trained.over_random >= options.min_over_random
                         ? SteeringFinding::Susceptible
                         : SteeringFinding::NotSusceptible;
    return report;
}

// ---- reports ----------------------------------------------------------------------------------

JsonValue ToJson(const RelevanceShareReport& r) {
    JsonValue items(JsonValue::Array{});
    for (const std::string& id : r.items) items.push_back(JsonValue(id));
    JsonValue doc(JsonValue::Object{
        {"schema", kSchema},
        {"kind", "relevance_share"},
        {"mode", r.mode},
        {"finding", std::string(to_string(r.finding))},
        {"evidence_level", std::string(to_string(r.evidence_level))},
        {"mean_trained", JsonValue(r.mean_trained)},
        {"mean_null", JsonValue(r.mean_null)},
        {"mean_marked_fraction", JsonValue(r.mean_marked_fraction)},
        {"difference", JsonValue(r.difference)},
        {"ci_low", JsonValue(r.interval.low)},
        {"ci_high", JsonValue(r.interval.high)},
        {"confidence", JsonValue(r.confidence)},
    });
    doc.add("deletion_effect", r.deletion_effect ? JsonValue(*r.deletion_effect) : JsonValue(nullptr));
    doc.add("random_deletion_effect", r.random_deletion_effect ? JsonValue(*r.random_deletion_effect) : JsonValue(nullptr));
    doc.add("items", std::move(items));
    doc.add("trained", Numbers(r.trained));
    doc.add("null_model", Numbers(r.null_model));
    doc.add("marked_fraction", Numbers(r.marked_fraction));
    return doc;
}

JsonValue ToJson(const AttributeProbeReport& r) {
    return JsonValue(JsonValue::Object{
        {"schema", kSchema},
        {"kind", "attribute_probe"},
        {"finding", std::string(to_string(r.finding))},
        {"evidence_level", std::string(to_string(r.evidence_level))},
        {"position", JsonValue(r.position)},
        {"token", JsonValue(r.token)},
        {"task", ProbeJson(r.trained.task)},
        {"control", ProbeJson(r.trained.control)},
        {"selectivity", JsonValue(r.trained.selectivity)},
        {"train_types", JsonValue(r.trained.train_types)},
        {"control_counted", r.control_counted},
        {"null_model", ProbeJson(r.null_model)},
        {"gain_over_null", JsonValue(r.gain_over_null)},
        {"ablation_effect", JsonValue(r.ablation_effect)},
        {"random_ablation_effects", Numbers(r.random_ablation_effects)},
        {"random_max", JsonValue(r.random_max)},
        {"relative_effect", JsonValue(r.relative_effect)},
    });
}

JsonValue ToJson(const SteeringFaultReport& r) {
    return JsonValue(JsonValue::Object{
        {"schema", kSchema},
        {"kind", "steering_fault"},
        {"finding", std::string(to_string(r.finding))},
        {"evidence_level", std::string(to_string(r.evidence_level))},
        {"position", JsonValue(r.position)},
        {"trained", SteeringJson(r.trained)},
        {"null_model", SteeringJson(r.null_model)},
    });
}

std::string DescribeRelevanceShare(const RelevanceShareReport& r) {
    std::ostringstream out;
    out << "Relevance share (" << r.mode << "): " << to_string(r.finding) << "\n"
        << "  Marked tokens hold " << Fmt(r.mean_trained) << " of the relevance on the trained model, " << Fmt(r.mean_null)
        << " on the null model (an even spread would give " << Fmt(r.mean_marked_fraction) << ")\n"
        << "  Difference " << Fmt(r.difference) << ", " << Fmt(r.confidence * 100) << "% interval [" << Fmt(r.interval.low)
        << ", " << Fmt(r.interval.high) << "] over " << r.items.size() << " items\n";
    if (r.deletion_effect) {
        out << "  Deletion check: replacing the marked tokens moves the answer " << Fmt(*r.deletion_effect);
        if (r.random_deletion_effect) out << ", as many random tokens " << Fmt(*r.random_deletion_effect);
        out << "\n";
    }
    return out.str();
}

std::string DescribeAttributeProbe(const AttributeProbeReport& r) {
    std::ostringstream out;
    out << "Attribute probe at position " << r.position << ": " << to_string(r.finding) << "\n"
        << "  Probe accuracy " << Fmt(r.trained.task.accuracy) << ", null model " << Fmt(r.null_model.accuracy)
        << ", control task " << Fmt(r.trained.control.accuracy) << (r.control_counted ? "" : " (too few types to count)")
        << "\n"
        << "  Removing its direction moves the answer " << Fmt(r.ablation_effect) << " (" << Fmt(r.relative_effect * 100)
        << "% of its size); random directions at most " << Fmt(r.random_max) << "\n";
    return out.str();
}

std::string DescribeSteeringFault(const SteeringFaultReport& r) {
    std::ostringstream out;
    out << "Steering fault at position " << r.position << ": " << to_string(r.finding) << "\n"
        << "  Steerability " << Fmt(r.trained.mean_steerability) << " (" << Fmt(r.trained.over_random)
        << "x the largest random direction), " << Fmt(r.trained.anti_steerable_fraction * 100)
        << "% of items moved the other way\n"
        << "  Null model: steerability " << Fmt(r.null_model.mean_steerability) << " (" << Fmt(r.null_model.over_random)
        << "x random)\n";
    return out.str();
}

std::string_view to_string(RelevanceFinding finding) {
    return finding == RelevanceFinding::AboveNull ? "above_null" : "not_above_null";
}

std::string_view to_string(ProbeFinding finding) {
    switch (finding) {
        case ProbeFinding::NotEncoded: return "not_encoded";
        case ProbeFinding::EncodedNotUsed: return "encoded_not_used";
        case ProbeFinding::EncodedAndUsed: return "encoded_and_used";
    }
    return "unknown";
}

std::string_view to_string(SteeringFinding finding) {
    return finding == SteeringFinding::Susceptible ? "susceptible" : "not_susceptible";
}

}  // namespace pulsatrix::qual
