#include "pulsatrix/qual/compare.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "pulsatrix/qual/metamorphic.hpp"

namespace pulsatrix::qual {

namespace {

[[noreturn]] void Fail(const char* who, const std::string& message) { throw std::invalid_argument(std::string(who) + ": " + message); }

std::string Fixed(double v, int digits = 3) {
    std::ostringstream s;
    s << std::fixed << std::setprecision(digits) << v;
    return s.str();
}

std::string Signed(double v) { return (v > 0 ? "+" : "") + Fixed(v); }

struct Paired {
    int64_t runs = 0;
    int64_t failures_a = 0;
    int64_t failures_b = 0;
    int64_t only_a = 0;
    int64_t only_b = 0;
};

JsonValue ChangesJson(const std::vector<ItemChange>& changes) {
    JsonValue::Array out;
    for (const ItemChange& c : changes) {
        out.push_back(JsonValue(JsonValue::Object{{"item", c.item}, {"runs", c.runs}, {"failures_a", c.failures_a}, {"failures_b", c.failures_b}}));
    }
    return JsonValue(std::move(out));
}

std::string ChangesText(const std::vector<ItemChange>& changes) {
    std::string out;
    for (const ItemChange& c : changes) {
        out += (out.empty() ? "" : ", ") + c.item + " (" + std::to_string(c.failures_a) + " → " + std::to_string(c.failures_b) + " of " +
               std::to_string(c.runs) + ")";
    }
    return out;
}

}  // namespace

Comparison CompareResults(const Result& a, const Result& b, const CompareOptions& options) {
    constexpr const char* who = "CompareResults";
    if (a.mode != b.mode) Fail(who, "the results are for different modes: " + a.mode + " and " + b.mode);
    if (!a.fixture_hash.empty() && !b.fixture_hash.empty() && a.fixture_hash != b.fixture_hash) {
        Fail(who, "the results are on different fixtures (" + a.fixture_hash + ", " + b.fixture_hash + ")");
    }
    if (!(options.confidence > 0.0 && options.confidence < 1.0)) Fail(who, "confidence must be in (0, 1)");
    if (options.margin && !(*options.margin >= 0.0)) Fail(who, "the margin must be at least 0");
    if (options.bootstrap_resamples < 100) Fail(who, "bootstrap_resamples must be at least 100");

    Comparison c;
    c.mode = a.mode;
    c.model_a = a.model;
    c.model_b = b.model;
    c.fixture_hash = !a.fixture_hash.empty() ? a.fixture_hash : b.fixture_hash;
    c.confidence = options.confidence;
    c.margin = options.margin;

    // Runs by item, then run index; items kept in first-seen order.
    std::vector<std::string> order;
    std::map<std::string, std::map<int64_t, const RunRecord*>> runs_a, runs_b;
    for (const RunRecord& r : a.evidence) {
        if (!runs_a.count(r.item) && !runs_b.count(r.item)) order.push_back(r.item);
        runs_a[r.item][r.run] = &r;
    }
    for (const RunRecord& r : b.evidence) {
        if (!runs_a.count(r.item) && !runs_b.count(r.item)) order.push_back(r.item);
        runs_b[r.item][r.run] = &r;
    }

    std::vector<std::pair<std::string, Paired>> items;
    for (const std::string& item : order) {
        const auto ia = runs_a.find(item);
        const auto ib = runs_b.find(item);
        if (ia == runs_a.end() || ib == runs_b.end()) {
            ++c.unpaired_items;
            c.excluded_runs += static_cast<int64_t>((ia != runs_a.end() ? ia->second : ib->second).size());
            continue;
        }
        Paired p;
        for (const auto& [run, ra] : ia->second) {
            const auto rb = ib->second.find(run);
            if (rb == ib->second.end() || !ra->error.empty() || !rb->second->error.empty()) {
                ++c.excluded_runs;
                continue;
            }
            ++p.runs;
            p.failures_a += ra->failed;
            p.failures_b += rb->second->failed;
            p.only_a += ra->failed && !rb->second->failed;
            p.only_b += !ra->failed && rb->second->failed;
        }
        for (const auto& [run, rb] : ib->second) {
            if (!ia->second.count(run)) ++c.excluded_runs;
        }
        if (p.runs == 0) {
            ++c.unpaired_items;
            continue;
        }
        items.emplace_back(item, p);
    }
    if (items.empty()) Fail(who, "no run of " + a.mode + " is paired: the results share no (item, run) without an error");

    std::vector<ItemCounts> counts_a, counts_b;
    int64_t only_a = 0, only_b = 0;
    double sum_d = 0.0, sum_d2 = 0.0;
    for (const auto& [item, p] : items) {
        ++c.items;
        c.runs += p.runs;
        c.failures_a += p.failures_a;
        c.failures_b += p.failures_b;
        only_a += p.only_a;
        only_b += p.only_b;
        c.clustered = c.clustered || p.runs > 1;
        const double d = static_cast<double>(p.only_a - p.only_b);
        sum_d += d;
        sum_d2 += d * d;
        counts_a.push_back({p.failures_a, p.runs});
        counts_b.push_back({p.failures_b, p.runs});
        const ItemChange change{item, p.runs, p.failures_a, p.failures_b};
        if (p.failures_a == 0 && p.failures_b > 0) c.regressed.push_back(change);
        if (p.failures_b == 0 && p.failures_a > 0) c.improved.push_back(change);
    }
    c.rate_a = static_cast<double>(c.failures_a) / static_cast<double>(c.runs);
    c.rate_b = static_cast<double>(c.failures_b) / static_cast<double>(c.runs);
    c.difference = c.rate_b - c.rate_a;

    if (c.clustered) {
        // Durkalski et al. (2003): the discordance difference summed over items, against its
        // empirical variance over items; χ²(1).
        c.mcnemar.only_first = only_a;
        c.mcnemar.only_second = only_b;
        c.mcnemar.exact = false;
        c.mcnemar.statistic = sum_d2 > 0.0 ? sum_d * sum_d / sum_d2 : 0.0;
        c.mcnemar.p_value = sum_d2 > 0.0 ? std::erfc(std::sqrt(c.mcnemar.statistic / 2.0)) : 1.0;
    } else {
        c.mcnemar = McNemarTest(only_a, only_b, options.exact_below);
    }

    if (c.items >= 2) {
        BootstrapOptions bootstrap;
        bootstrap.resamples = options.bootstrap_resamples;
        bootstrap.confidence = options.confidence;
        bootstrap.seed = options.seed;
        c.difference_interval = ClusterBootstrapDifference(counts_b, counts_a, bootstrap);
        if (c.difference_interval->high < 0.0) {
            c.direction = Direction::BBetter;
        } else if (c.difference_interval->low > 0.0) {
            c.direction = Direction::ABetter;
        }
        if (c.margin) c.non_inferior = c.difference_interval->high < *c.margin;
    } else if (c.mcnemar.p_value < 1.0 - options.confidence && c.difference != 0.0) {
        c.direction = c.difference < 0.0 ? Direction::BBetter : Direction::ABetter;
    }
    return c;
}

std::vector<double> HolmAdjust(const std::vector<double>& p_values) {
    for (double p : p_values) {
        if (!(p >= 0.0 && p <= 1.0)) Fail("HolmAdjust", "p-values must be in [0, 1]");
    }
    const size_t m = p_values.size();
    std::vector<size_t> idx(m);
    std::iota(idx.begin(), idx.end(), size_t{0});
    std::stable_sort(idx.begin(), idx.end(), [&](size_t x, size_t y) { return p_values[x] < p_values[y]; });
    std::vector<double> out(m);
    double running = 0.0;
    for (size_t k = 0; k < m; ++k) {
        running = std::max(running, std::min(1.0, static_cast<double>(m - k) * p_values[idx[k]]));
        out[idx[k]] = running;
    }
    return out;
}

ModelComparison CompareSubjects(Subject& a, Subject& b, const FixtureSet& fixtures, const std::vector<std::string>& modes, const RunOptions& runs,
                                const CompareOptions& options) {
    if (modes.empty()) Fail("CompareSubjects", "no modes");
    ModelComparison out;
    out.model_a = a.model();
    out.model_b = b.model();
    out.fixture_hash = fixtures.hash;
    CompareOptions each = options;
    if (modes.size() > 1) each.confidence = 1.0 - (1.0 - options.confidence) / static_cast<double>(modes.size());
    for (const std::string& mode : modes) {
        const FixtureRun ra = RunMetamorphic(a, fixtures, mode, runs);
        const FixtureRun rb = RunMetamorphic(b, fixtures, mode, runs);
        out.modes.push_back(CompareResults(ra.result, rb.result, each));
    }
    if (out.modes.size() > 1) {
        std::vector<double> p;
        for (const Comparison& c : out.modes) p.push_back(c.mcnemar.p_value);
        const std::vector<double> adjusted = HolmAdjust(p);
        for (size_t i = 0; i < out.modes.size(); ++i) out.modes[i].adjusted_p = adjusted[i];
    }
    return out;
}

JsonValue ToJson(const Comparison& c) {
    JsonValue out(JsonValue::Object{{"schema", "pulsatrix.qual_comparison.v1"},
                                    {"mode", c.mode},
                                    {"model_a", c.model_a},
                                    {"model_b", c.model_b},
                                    {"fixture_hash", c.fixture_hash},
                                    {"items", c.items},
                                    {"unpaired_items", c.unpaired_items},
                                    {"runs", c.runs},
                                    {"excluded_runs", c.excluded_runs},
                                    {"failures_a", c.failures_a},
                                    {"failures_b", c.failures_b},
                                    {"rate_a", c.rate_a},
                                    {"rate_b", c.rate_b},
                                    {"difference", c.difference},
                                    {"confidence", c.confidence}});
    if (c.difference_interval) {
        out.add("difference_ci_low", c.difference_interval->low);
        out.add("difference_ci_high", c.difference_interval->high);
    }
    out.add("only_a_failed", c.mcnemar.only_first);
    out.add("only_b_failed", c.mcnemar.only_second);
    out.add("test", c.clustered ? "mcnemar_clustered" : c.mcnemar.exact ? "mcnemar_exact" : "mcnemar_chi2");
    out.add("statistic", c.mcnemar.statistic);
    out.add("p_value", c.mcnemar.p_value);
    if (c.adjusted_p) out.add("p_value_holm", *c.adjusted_p);
    out.add("direction", std::string(to_string(c.direction)));
    if (c.margin) out.add("margin", *c.margin);
    if (c.non_inferior) out.add("non_inferior", *c.non_inferior);
    out.add("regressed", ChangesJson(c.regressed));
    out.add("improved", ChangesJson(c.improved));
    return out;
}

JsonValue ToJson(const ModelComparison& c) {
    JsonValue::Array modes;
    for (const Comparison& m : c.modes) modes.push_back(ToJson(m));
    return JsonValue(JsonValue::Object{{"schema", "pulsatrix.qual_model_comparison.v1"},
                                       {"model_a", c.model_a},
                                       {"model_b", c.model_b},
                                       {"fixture_hash", c.fixture_hash},
                                       {"modes", JsonValue(std::move(modes))}});
}

std::string DescribeComparison(const Comparison& c) {
    std::ostringstream s;
    s << c.mode << ": A (" << c.model_a << ") failed " << c.failures_a << " of " << c.runs << " paired runs (" << Fixed(c.rate_a) << "), B ("
      << c.model_b << ") " << c.failures_b << " (" << Fixed(c.rate_b) << "), over " << c.items << " items. Difference B − A "
      << Signed(c.difference);
    if (c.difference_interval) {
        s << " (" << Fixed(c.confidence * 100.0, 1) << "% interval " << Signed(c.difference_interval->low) << " to "
          << Signed(c.difference_interval->high) << ")";
    }
    s << "; " << (c.clustered ? "clustered McNemar" : "McNemar") << " p = " << Fixed(c.mcnemar.p_value, 4);
    if (c.adjusted_p) s << " (Holm " << Fixed(*c.adjusted_p, 4) << ")";
    s << ". ";
    switch (c.direction) {
        case Direction::BBetter: s << "B fails less."; break;
        case Direction::ABetter: s << "A fails less."; break;
        case Direction::NoDifference: s << "No difference shown, which isn't the same as none."; break;
    }
    if (c.non_inferior) {
        s << (*c.non_inferior ? " B is non-inferior within " : " B isn't shown non-inferior within ") << Fixed(*c.margin) << ".";
    }
    if (c.excluded_runs > 0 || c.unpaired_items > 0) {
        s << " Left out: " << c.excluded_runs << " runs (errors or no partner), " << c.unpaired_items << " unpaired items.";
    }
    s << "\n";
    if (!c.regressed.empty()) s << "  regressed: " << ChangesText(c.regressed) << "\n";
    if (!c.improved.empty()) s << "  improved: " << ChangesText(c.improved) << "\n";
    return s.str();
}

std::string DescribeComparison(const ModelComparison& c) {
    std::string out;
    for (const Comparison& m : c.modes) out += DescribeComparison(m);
    if (c.modes.size() > 1) out += "Intervals are simultaneous over the " + std::to_string(c.modes.size()) + " modes (Bonferroni).\n";
    return out;
}

std::string_view to_string(Direction direction) {
    switch (direction) {
        case Direction::BBetter: return "b_better";
        case Direction::ABetter: return "a_better";
        case Direction::NoDifference: return "no_difference";
    }
    return "no_difference";
}

}  // namespace pulsatrix::qual
