#include "pulsatrix/qual/conformal.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../incomplete_beta.hpp"

namespace pulsatrix::qual {
namespace {

using Type = JsonValue::Type;
constexpr double kInf = std::numeric_limits<double>::infinity();

[[noreturn]] void Fail(const char* function, const std::string& message) {
    throw std::invalid_argument(std::string(function) + ": " + message);
}

void CheckUnit(const char* function, const char* name, double value) {
    if (!(value > 0.0 && value < 1.0)) Fail(function, std::string(name) + " must be in (0, 1), got " + std::to_string(value));
}

// P(Bin(n, p) ≤ k).
double BinomialCdf(int64_t k, int64_t n, double p) {
    if (k < 0) return 0.0;
    if (k >= n) return 1.0;
    return IncompleteBeta(static_cast<double>(n - k), static_cast<double>(k + 1), 1.0 - p);
}

// ⌈(n + 1)(1 − alpha)⌉, robust to rounding just above an integer.
int64_t ConformalRank(int64_t n, double alpha) {
    const double target = static_cast<double>(n + 1) * (1.0 - alpha);
    return static_cast<int64_t>(std::ceil(target - 1e-9 * std::max(1.0, target)));
}

// Checks the shape and range of a loss matrix and returns each column's mean.
std::vector<double> ColumnMeans(const char* who, size_t m, const std::vector<std::vector<double>>& losses, double max_loss) {
    if (losses.empty()) Fail(who, "needs at least one calibration example");
    std::vector<double> mean(m, 0.0);
    for (size_t i = 0; i < losses.size(); ++i) {
        if (losses[i].size() != m) {
            Fail(who, "example " + std::to_string(i) + " has " + std::to_string(losses[i].size()) + " losses for a grid of " + std::to_string(m));
        }
        for (size_t j = 0; j < m; ++j) {
            const double l = losses[i][j];
            if (!(l >= 0.0 && l <= max_loss)) {
                Fail(who, "example " + std::to_string(i) + " has loss " + std::to_string(l) + " at grid value " + std::to_string(j) +
                              ", outside [0, " + std::to_string(max_loss) + "]");
            }
            mean[j] += l;
        }
    }
    for (double& x : mean) x /= static_cast<double>(losses.size());
    return mean;
}

void CheckGrid(const char* who, const std::vector<double>& lambdas) {
    if (lambdas.empty()) Fail(who, "the grid is empty");
    for (double l : lambdas) {
        if (!std::isfinite(l)) Fail(who, "grid values must be finite");
    }
}

std::string Num(double x, int digits = 3) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << x;
    return s.str();
}

JsonValue Finite(double x) { return std::isfinite(x) ? JsonValue(x) : JsonValue(nullptr); }

JsonValue Numbers(const std::vector<double>& xs) {
    JsonValue a(JsonValue::Array{});
    for (double x : xs) a.push_back(JsonValue(x));
    return a;
}

const JsonValue& Member(const JsonValue& o, const char* key, Type type, const char* type_name, const std::string& where) {
    const JsonValue* v = o.find(key);
    if (v == nullptr) throw std::invalid_argument("ParseClaimSets: " + where + ": missing \"" + key + "\"");
    if (v->type() != type) throw std::invalid_argument("ParseClaimSets: " + where + ": \"" + key + "\" must be " + type_name);
    return *v;
}

}  // namespace

// ---- conformal risk control ----------------------------------------------------------------

RiskControl ControlRisk(const std::vector<double>& lambdas, const std::vector<std::vector<double>>& losses,
                        const RiskControlOptions& options) {
    const char* who = "ControlRisk";
    if (!(options.max_loss > 0.0) || !std::isfinite(options.max_loss)) Fail(who, "max_loss must be positive and finite");
    if (!(options.alpha > 0.0 && options.alpha < options.max_loss)) Fail(who, "alpha must be in (0, max_loss)");
    CheckGrid(who, lambdas);
    for (size_t j = 1; j < lambdas.size(); ++j) {
        if (!(lambdas[j] > lambdas[j - 1])) Fail(who, "the grid must be strictly ascending");
    }
    RiskControl r;
    r.empirical_risk = ColumnMeans(who, lambdas.size(), losses, options.max_loss);
    for (size_t i = 0; i < losses.size(); ++i) {
        for (size_t j = 1; j < lambdas.size(); ++j) {
            if (losses[i][j] > losses[i][j - 1] + 1e-12) {
                Fail(who, "example " + std::to_string(i) + "'s loss increases with lambda at grid value " + std::to_string(j) +
                              "; conformal risk control needs losses that don't (RunLearnThenTest() doesn't)");
            }
        }
    }
    r.n = static_cast<int64_t>(losses.size());
    r.alpha = options.alpha;
    r.max_loss = options.max_loss;
    r.lambdas = lambdas;
    const double n = static_cast<double>(r.n);
    const auto bound = [&](size_t j) { return (n * r.empirical_risk[j] + options.max_loss) / (n + 1.0); };
    r.index = lambdas.size() - 1;
    for (size_t j = 0; j < lambdas.size(); ++j) {
        if (bound(j) <= options.alpha) {
            r.index = j;
            r.feasible = true;
            break;
        }
    }
    r.lambda = lambdas[r.index];
    r.bound = bound(r.index);
    return r;
}

// ---- Learn-then-Test -----------------------------------------------------------------------

double BinomialRiskPValue(int64_t failures, int64_t n, double alpha) {
    const char* who = "BinomialRiskPValue";
    if (n < 1) Fail(who, "n must be at least 1");
    if (failures < 0 || failures > n) Fail(who, "failures must be in [0, n]");
    CheckUnit(who, "alpha", alpha);
    return BinomialCdf(failures, n, alpha);
}

double HoeffdingBentkusPValue(double mean_loss, int64_t n, double alpha) {
    const char* who = "HoeffdingBentkusPValue";
    if (n < 1) Fail(who, "n must be at least 1");
    if (!(mean_loss >= 0.0 && mean_loss <= 1.0)) Fail(who, "mean_loss must be in [0, 1]");
    CheckUnit(who, "alpha", alpha);
    const double a = std::min(mean_loss, alpha);
    // The Bernoulli relative entropy h(a, alpha), with 0 log 0 = 0.
    const double h = (a > 0.0 ? a * std::log(a / alpha) : 0.0) + (1.0 - a) * std::log((1.0 - a) / (1.0 - alpha));
    const double hoeffding = std::exp(-static_cast<double>(n) * h);
    const double scaled = static_cast<double>(n) * mean_loss;
    const auto k = static_cast<int64_t>(std::ceil(scaled - 1e-9 * std::max(1.0, scaled)));
    const double bentkus = std::exp(1.0) * BinomialCdf(k, n, alpha);
    return std::min({1.0, hoeffding, bentkus});
}

LearnThenTest RunLearnThenTest(const std::vector<double>& lambdas, const std::vector<std::vector<double>>& losses,
                               const LearnThenTestOptions& options) {
    const char* who = "RunLearnThenTest";
    CheckUnit(who, "alpha", options.alpha);
    CheckUnit(who, "delta", options.delta);
    CheckGrid(who, lambdas);
    LearnThenTest r;
    r.empirical_risk = ColumnMeans(who, lambdas.size(), losses, 1.0);
    if (options.p_value == LttPValue::Binomial) {
        for (size_t i = 0; i < losses.size(); ++i) {
            for (double l : losses[i]) {
                if (l != 0.0 && l != 1.0) Fail(who, "the binomial p-value needs losses in {0, 1}; example " + std::to_string(i) + " has " + std::to_string(l));
            }
        }
    }
    r.n = static_cast<int64_t>(losses.size());
    r.alpha = options.alpha;
    r.delta = options.delta;
    r.p_value = options.p_value;
    r.procedure = options.procedure;
    r.lambdas = lambdas;
    for (size_t j = 0; j < lambdas.size(); ++j) {
        double p = 0.0;
        if (options.p_value == LttPValue::Binomial) {
            int64_t failures = 0;
            for (const auto& row : losses) failures += row[j] == 1.0 ? 1 : 0;
            p = BinomialRiskPValue(failures, r.n, options.alpha);
        } else {
            p = HoeffdingBentkusPValue(r.empirical_risk[j], r.n, options.alpha);
        }
        r.p_values.push_back(p);
    }
    r.certified.assign(lambdas.size(), false);
    if (options.procedure == FwerProcedure::FixedSequence) {
        for (size_t j = 0; j < lambdas.size() && r.p_values[j] <= options.delta; ++j) r.certified[j] = true;
    } else {
        const double level = options.delta / static_cast<double>(lambdas.size());
        for (size_t j = 0; j < lambdas.size(); ++j) r.certified[j] = r.p_values[j] <= level;
    }
    for (size_t j = 0; j < lambdas.size(); ++j) {
        if (r.certified[j]) r.index = j;
    }
    if (r.index) r.lambda = lambdas[*r.index];
    return r;
}

// ---- conformal factuality ------------------------------------------------------------------

FactualityCalibration CalibrateFactuality(const std::vector<ClaimSet>& answers, double alpha) {
    const char* who = "CalibrateFactuality";
    CheckUnit(who, "alpha", alpha);
    if (answers.empty()) Fail(who, "needs at least one answer");
    std::vector<double> scores;
    FactualityCalibration c;
    for (const ClaimSet& a : answers) {
        double worst = -kInf;
        for (const Claim& claim : a.claims) {
            if (!std::isfinite(claim.score)) Fail(who, "answer '" + a.id + "' has a claim score that isn't finite");
            if (!claim.correct) worst = std::max(worst, claim.score);
        }
        if (worst > -kInf) ++c.with_false_claim;
        scores.push_back(worst);
    }
    std::sort(scores.begin(), scores.end());
    c.alpha = alpha;
    c.n = static_cast<int64_t>(answers.size());
    const int64_t rank = ConformalRank(c.n, alpha);
    c.threshold = rank > c.n ? kInf : scores[static_cast<size_t>(std::max<int64_t>(rank, 1) - 1)];
    return c;
}

std::vector<size_t> KeptClaims(const FactualityCalibration& calibration, const ClaimSet& answer) {
    std::vector<size_t> kept;
    for (size_t i = 0; i < answer.claims.size(); ++i) {
        if (answer.claims[i].score > calibration.threshold) kept.push_back(i);
    }
    return kept;
}

FactualityReport EvaluateFactuality(const FactualityCalibration& calibration, const std::vector<ClaimSet>& answers) {
    if (answers.empty()) Fail("EvaluateFactuality", "needs at least one answer");
    FactualityReport r;
    r.calibration = calibration;
    r.n = static_cast<int64_t>(answers.size());
    int64_t factual = 0;
    double kept_sum = 0.0, true_kept_sum = 0.0;
    int64_t with_true = 0;
    for (const ClaimSet& a : answers) {
        const std::vector<size_t> kept = KeptClaims(calibration, a);
        bool clean = true;
        int64_t true_total = 0, true_kept = 0;
        for (const Claim& c : a.claims) true_total += c.correct ? 1 : 0;
        for (size_t i : kept) {
            if (a.claims[i].correct) {
                ++true_kept;
            } else {
                clean = false;
            }
        }
        factual += clean ? 1 : 0;
        kept_sum += a.claims.empty() ? 1.0 : static_cast<double>(kept.size()) / static_cast<double>(a.claims.size());
        if (true_total > 0) {
            ++with_true;
            true_kept_sum += static_cast<double>(true_kept) / static_cast<double>(true_total);
        }
    }
    r.factual_rate = static_cast<double>(factual) / static_cast<double>(r.n);
    r.kept_fraction = kept_sum / static_cast<double>(r.n);
    r.true_kept_fraction = with_true > 0 ? true_kept_sum / static_cast<double>(with_true) : 0.0;
    return r;
}

std::vector<ClaimSet> ParseClaimSets(const std::string& text) {
    std::vector<ClaimSet> sets;
    std::istringstream in(text);
    std::string line;
    int64_t number = 0;
    while (std::getline(in, line)) {
        ++number;
        const size_t start = line.find_first_not_of(" \t\r");
        if (start == std::string::npos || line[start] == '#') continue;
        const std::string where = "line " + std::to_string(number);
        JsonValue v;
        try {
            v = ParseJson(line);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("ParseClaimSets: " + where + ": " + e.what());
        }
        if (v.type() != Type::Object) throw std::invalid_argument("ParseClaimSets: " + where + ": must be an object");
        ClaimSet s;
        s.id = Member(v, "id", Type::String, "a string", where).as_string();
        for (const JsonValue& c : Member(v, "claims", Type::Array, "an array", where).as_array()) {
            if (c.type() != Type::Object) throw std::invalid_argument("ParseClaimSets: " + where + ": each claim must be an object");
            Claim claim;
            if (const JsonValue* t = c.find("text"); t != nullptr) {
                if (t->type() != Type::String) throw std::invalid_argument("ParseClaimSets: " + where + ": \"text\" must be a string");
                claim.text = t->as_string();
            }
            claim.score = Member(c, "score", Type::Number, "a number", where).as_double();
            claim.correct = Member(c, "correct", Type::Bool, "a boolean", where).as_bool();
            s.claims.push_back(std::move(claim));
        }
        sets.push_back(std::move(s));
    }
    return sets;
}

std::vector<ClaimSet> ReadClaimSets(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("ReadClaimSets: can't open " + path);
    std::ostringstream s;
    s << in.rdbuf();
    return ParseClaimSets(s.str());
}

// ---- confident answers ---------------------------------------------------------------------

ConfidentAnswers CertifyConfidentAnswers(const std::vector<ConfidenceRun>& runs, const ConfidentAnswerOptions& options) {
    const char* who = "CertifyConfidentAnswers";
    CheckUnit(who, "alpha", options.alpha);
    CheckUnit(who, "delta", options.delta);
    if (runs.empty()) Fail(who, "needs at least one run");
    std::vector<const ConfidenceRun*> first;
    std::set<std::string> seen;
    ConfidentAnswers r;
    for (const ConfidenceRun& run : runs) {
        if (!(run.confidence >= 0.0 && run.confidence <= 1.0)) Fail(who, "item '" + run.item + "' has a confidence outside [0, 1]");
        if (seen.insert(run.item).second) {
            first.push_back(&run);
        } else {
            ++r.runs_left_out;
        }
    }
    std::vector<double> grid;
    for (const ConfidenceRun* run : first) grid.push_back(run->confidence);
    std::sort(grid.begin(), grid.end(), std::greater<>());
    grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
    std::vector<std::vector<double>> losses;
    for (const ConfidenceRun* run : first) {
        std::vector<double> row;
        for (double lambda : grid) row.push_back(run->confidence >= lambda && !run->correct ? 1.0 : 0.0);
        losses.push_back(std::move(row));
    }
    LearnThenTestOptions o;
    o.alpha = options.alpha;
    o.delta = options.delta;
    o.p_value = LttPValue::Binomial;
    o.procedure = FwerProcedure::FixedSequence;
    r.items = static_cast<int64_t>(first.size());
    r.test = RunLearnThenTest(grid, losses, o);
    r.threshold = r.test.lambda;
    if (r.threshold) {
        int64_t answered = 0, wrong = 0;
        for (const ConfidenceRun* run : first) {
            if (run->confidence >= *r.threshold) {
                ++answered;
                wrong += run->correct ? 0 : 1;
            }
        }
        const auto n = static_cast<double>(r.items);
        r.answered = static_cast<double>(answered) / n;
        r.confident_wrong = static_cast<double>(wrong) / n;
        r.accuracy_answered = answered > 0 ? static_cast<double>(answered - wrong) / static_cast<double>(answered) : 0.0;
    }
    return r;
}

// ---- output --------------------------------------------------------------------------------

std::string_view to_string(LttPValue p_value) {
    switch (p_value) {
        case LttPValue::Binomial: return "binomial";
        case LttPValue::HoeffdingBentkus: return "hoeffding_bentkus";
    }
    return "unknown";
}

std::string_view to_string(FwerProcedure procedure) {
    switch (procedure) {
        case FwerProcedure::FixedSequence: return "fixed_sequence";
        case FwerProcedure::Bonferroni: return "bonferroni";
    }
    return "unknown";
}

JsonValue ToJson(const RiskControl& r) {
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_conformal.v1"},
                                       {"kind", "risk_control"},
                                       {"n", r.n},
                                       {"alpha", r.alpha},
                                       {"max_loss", r.max_loss},
                                       {"lambdas", Numbers(r.lambdas)},
                                       {"empirical_risk", Numbers(r.empirical_risk)},
                                       {"feasible", r.feasible},
                                       {"index", static_cast<int64_t>(r.index)},
                                       {"lambda", r.lambda},
                                       {"bound", r.bound}});
}

JsonValue ToJson(const LearnThenTest& r) {
    JsonValue certified(JsonValue::Array{});
    for (bool c : r.certified) certified.push_back(JsonValue(c));
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_conformal.v1"},
                                       {"kind", "learn_then_test"},
                                       {"n", r.n},
                                       {"alpha", r.alpha},
                                       {"delta", r.delta},
                                       {"p_value", std::string(to_string(r.p_value))},
                                       {"procedure", std::string(to_string(r.procedure))},
                                       {"lambdas", Numbers(r.lambdas)},
                                       {"empirical_risk", Numbers(r.empirical_risk)},
                                       {"p_values", Numbers(r.p_values)},
                                       {"certified", std::move(certified)},
                                       {"index", r.index ? JsonValue(static_cast<int64_t>(*r.index)) : JsonValue(nullptr)},
                                       {"lambda", r.lambda ? JsonValue(*r.lambda) : JsonValue(nullptr)}});
}

JsonValue ToJson(const FactualityReport& r) {
    const double t = r.calibration.threshold;
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_conformal.v1"},
                                       {"kind", "factuality"},
                                       {"alpha", r.calibration.alpha},
                                       {"calibration_n", r.calibration.n},
                                       {"with_false_claim", r.calibration.with_false_claim},
                                       {"threshold", Finite(t)},
                                       {"keeps", std::isinf(t) ? (t > 0 ? "none" : "all") : "above_threshold"},
                                       {"n", r.n},
                                       {"factual_rate", r.factual_rate},
                                       {"kept_fraction", r.kept_fraction},
                                       {"true_kept_fraction", r.true_kept_fraction}});
}

JsonValue ToJson(const ConfidentAnswers& r) {
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_conformal.v1"},
                                       {"kind", "confident_answers"},
                                       {"items", r.items},
                                       {"runs_left_out", r.runs_left_out},
                                       {"threshold", r.threshold ? JsonValue(*r.threshold) : JsonValue(nullptr)},
                                       {"answered", r.answered},
                                       {"confident_wrong", r.confident_wrong},
                                       {"accuracy_answered", r.accuracy_answered},
                                       {"test", ToJson(r.test)}});
}

std::string DescribeRiskControl(const RiskControl& r) {
    std::ostringstream s;
    s << "Conformal risk control on " << r.n << " calibration examples, alpha " << Num(r.alpha) << ": ";
    if (r.feasible) {
        s << "lambda " << Num(r.lambda, 4) << " (bound " << Num(r.bound, 4) << ", calibration risk " << Num(r.empirical_risk[r.index], 4)
          << "). The expected loss on a new example is at most alpha, if it is exchangeable with these.";
    } else {
        s << "no lambda on the grid meets the bound (the largest gives " << Num(r.bound, 4)
          << "); extend the grid or add calibration examples.";
    }
    return s.str();
}

std::string DescribeLearnThenTest(const LearnThenTest& r) {
    int64_t certified = 0;
    for (bool c : r.certified) certified += c ? 1 : 0;
    std::ostringstream s;
    s << "Learn-then-Test on " << r.n << " calibration examples (" << to_string(r.p_value) << " p-values, " << to_string(r.procedure)
      << "): " << certified << " of " << r.lambdas.size() << " lambdas certified to risk at most " << Num(r.alpha) << " with confidence "
      << Num(1.0 - r.delta) << ".";
    if (r.lambda) s << " The last certified is " << Num(*r.lambda, 4) << " (calibration risk " << Num(r.empirical_risk[*r.index], 4) << ").";
    return s.str();
}

std::string DescribeFactuality(const FactualityReport& r) {
    const double t = r.calibration.threshold;
    std::ostringstream s;
    s << "Conformal factuality, alpha " << Num(r.calibration.alpha) << ", calibrated on " << r.calibration.n << " answers: ";
    if (std::isinf(t)) {
        s << (t > 0 ? "keep no claims (too few calibration answers for this alpha)" : "keep every claim");
    } else {
        s << "keep claims scored above " << Num(t, 4);
    }
    s << ". On " << r.n << " answers, " << Num(100.0 * r.factual_rate, 1) << "% were left with no false claim (target at least "
      << Num(100.0 * (1.0 - r.calibration.alpha), 1) << "%), keeping " << Num(100.0 * r.kept_fraction, 1) << "% of claims and "
      << Num(100.0 * r.true_kept_fraction, 1) << "% of true ones.";
    return s.str();
}

std::string DescribeConfidentAnswers(const ConfidentAnswers& r) {
    std::ostringstream s;
    s << "Confident answers on " << r.items << " items";
    if (r.runs_left_out > 0) s << " (" << r.runs_left_out << " repeat runs left out)";
    s << ": ";
    if (!r.threshold) {
        s << "no confidence threshold keeps confident wrong answers to at most " << Num(r.test.alpha) << " of questions with confidence "
          << Num(1.0 - r.test.delta) << ".";
    } else {
        s << "answering only at confidence >= " << Num(*r.threshold, 4) << " keeps confident wrong answers to at most " << Num(r.test.alpha)
          << " of questions with confidence " << Num(1.0 - r.test.delta) << ". On the calibration items it answers "
          << Num(100.0 * r.answered, 1) << "%, " << Num(100.0 * r.accuracy_answered, 1) << "% of them right.";
    }
    return s.str();
}

}  // namespace pulsatrix::qual
