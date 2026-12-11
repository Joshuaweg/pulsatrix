// SVG views for the counterfactual and sensitivity tools (CFS epic).

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/viz/svg.hpp"
#include "svg_detail.hpp"

namespace pulsatrix {

using namespace svg_detail;

namespace {

constexpr const char* kIceColor = "#7f9fc6";
constexpr const char* kAverageColor = "#c0392b";

// (lo, hi) of every value, padded by 5% of the span, or +-1 around a constant.
std::pair<double, double> PaddedDomain(const std::vector<const std::vector<float>*>& series) {
    double lo = std::numeric_limits<double>::infinity();
    double hi = -lo;
    for (const std::vector<float>* s : series) {
        for (float v : *s) {
            lo = std::min(lo, static_cast<double>(v));
            hi = std::max(hi, static_cast<double>(v));
        }
    }
    if (hi - lo < 1e-12 * std::max(1.0, std::fabs(lo))) {
        return {lo - 1.0, hi + 1.0};
    }
    const double pad = (hi - lo) * 0.05;
    return {lo - pad, hi + pad};
}

std::string Points(const std::vector<float>& grid, const float* ys, double x0, double x1,
                   double y_top, double y_bottom, double xlo, double xhi, double ylo, double yhi) {
    std::string pts;
    for (size_t k = 0; k < grid.size(); ++k) {
        const double x = x0 + (grid[k] - xlo) / (xhi - xlo) * (x1 - x0);
        const double y = y_bottom - (ys[k] - ylo) / (yhi - ylo) * (y_bottom - y_top);
        if (k > 0) pts += ' ';
        pts += Num(x) + "," + Num(y);
    }
    return pts;
}

}  // namespace

// ---- partial dependence ---------------------------------------------------------------------

std::string RenderPartialDependenceSvg(const PartialDependenceDocument& doc, const PartialDependenceSvgOptions& pd,
                                       const SvgOptions& options) {
    CheckOptions(options);
    if (pd.max_curves < 0) {
        throw std::invalid_argument("RenderPartialDependenceSvg: max_curves must not be negative");
    }
    (void)ToJson(doc);  // the document's own consistency checks
    CheckFinite(doc.grid, "RenderPartialDependenceSvg: grid");
    CheckFinite(doc.partial_dependence, "RenderPartialDependenceSvg: partial dependence");
    CheckFinite(doc.ice, "RenderPartialDependenceSvg: ICE");
    CheckFinite(doc.feature_values, "RenderPartialDependenceSvg: feature values");
    const bool has_ice = doc.num_instances > 0;
    const bool ale = doc.method == "ale";
    if (pd.style != IceStyle::Raw && !has_ice) {
        throw std::invalid_argument("RenderPartialDependenceSvg: centered and derivative views need ICE curves");
    }
    if (pd.style == IceStyle::Derivative && doc.grid.size() < 2) {
        throw std::invalid_argument("RenderPartialDependenceSvg: a derivative needs at least 2 grid points");
    }

    // The curves in the chosen style, and their average.
    const size_t g = doc.grid.size();
    std::vector<float> curves = doc.ice;
    if (has_ice && pd.style != IceStyle::Raw) {
        IceResult r = ToIceResult(doc);
        curves = pd.style == IceStyle::Centered ? r.centered(0) : r.derivative();
    }
    std::vector<float> average = doc.partial_dependence;
    if (pd.style != IceStyle::Raw) {
        IceResult r;
        r.grid = doc.grid;
        r.num_instances = doc.num_instances;
        r.curves = curves;
        average = r.partial_dependence();
    }

    // Which curves to draw: evenly spaced through the instances.
    const auto n = static_cast<size_t>(doc.num_instances);
    std::vector<size_t> shown;
    const size_t limit = std::min(n, static_cast<size_t>(pd.max_curves));
    for (size_t j = 0; j < limit; ++j) {
        shown.push_back(j * n / limit);
    }
    std::vector<std::vector<float>> shown_curves;
    for (size_t i : shown) {
        shown_curves.emplace_back(curves.begin() + static_cast<std::ptrdiff_t>(i * g),
                                  curves.begin() + static_cast<std::ptrdiff_t>((i + 1) * g));
    }
    std::vector<const std::vector<float>*> series{&average};
    for (const auto& c : shown_curves) series.push_back(&c);
    auto [ylo, yhi] = PaddedDomain(series);
    if (pd.style != IceStyle::Raw) {
        ylo = std::min(ylo, 0.0);
        yhi = std::max(yhi, 0.0);
    }
    double xlo = doc.grid.front();
    double xhi = doc.grid.back();
    if (g == 1) {
        xlo -= 1.0;
        xhi += 1.0;
    }

    const std::string feature = doc.feature.empty() ? "feature" : doc.feature;
    const std::string target = doc.target.empty() ? "prediction" : doc.target;
    std::string y_caption = ale ? "accumulated local effect on " + target : target;
    if (pd.style == IceStyle::Centered) {
        y_caption = target + " - " + target + " at " + ValueText(doc.grid.front());
    } else if (pd.style == IceStyle::Derivative) {
        y_caption = "d " + target + " / d " + feature;
    }
    const char* style_name = pd.style == IceStyle::Raw ? "" : pd.style == IceStyle::Centered ? "centered " : "derivative ";
    Figure f(options, ale ? "Accumulated local effects of " + feature + " on " + target
                          : std::string("Partial dependence of ") + target + " on " + feature + " (" + style_name +
                                (has_ice ? "ICE)" : "average)"));
    const double fs = f.fs();
    double label_w = 0;
    for (double t : NiceTicks(ylo, yhi)) {
        label_w = std::max(label_w, TextWidth(ValueText(t), fs * 0.85));
    }
    const double x0 = fs * 2.2 + label_w + fs * 0.6;
    const double x1 = f.width() - fs * 1.5;
    const double y_top = f.top() + fs * 2.0;  // room for the legend
    const double y_bottom = y_top + std::max(120.0, (x1 - x0) * 0.6);

    // Legend.
    {
        double lx = x0;
        const double ly = f.top() + fs * 0.6;
        if (!shown.empty()) {
            f.line("legend-ice", lx, ly, lx + fs * 1.5, ly, kIceColor, 1.0);
            const std::string t = "ICE (" + std::to_string(shown.size()) + " of " + std::to_string(n) + " shown)";
            f.text("legend-label", lx + fs * 2.0, ly + fs * 0.35, t);
            lx += fs * 2.5 + TextWidth(t, fs) + fs;
        }
        f.line("legend-average", lx, ly, lx + fs * 1.5, ly, kAverageColor, 2.5);
        f.text("legend-label", lx + fs * 2.0, ly + fs * 0.35,
               ale ? "accumulated local effect (centered)"
                   : has_ice ? "average of " + std::to_string(n) + " curves" : "partial dependence");
    }

    if ((ale || pd.style != IceStyle::Raw) && ylo < 0.0 && yhi > 0.0) {
        const double zy = y_bottom - (0.0 - ylo) / (yhi - ylo) * (y_bottom - y_top);
        f.line("zero-line", x0, zy, x1, zy, kMutedColor, 1.0, "3 3");
    }
    f.body() += "<g class=\"ice-curves\" fill=\"none\" stroke=\"" + std::string(kIceColor) +
                "\" stroke-width=\"1\" stroke-opacity=\"0.45\">\n";
    for (const auto& c : shown_curves) {
        f.body() += "<polyline class=\"ice\" points=\"" +
                    Points(doc.grid, c.data(), x0, x1, y_top, y_bottom, xlo, xhi, ylo, yhi) + "\"/>\n";
    }
    f.body() += "</g>\n";
    f.body() += "<polyline class=\"average\" fill=\"none\" stroke=\"" + std::string(kAverageColor) +
                "\" stroke-width=\"2.5\" points=\"" +
                Points(doc.grid, average.data(), x0, x1, y_top, y_bottom, xlo, xhi, ylo, yhi) + "\"/>\n";

    // Rug: where the instances' own values fall, inside the grid's range.
    if (!doc.feature_values.empty()) {
        f.body() += "<g class=\"rug\" stroke=\"" + std::string(kTextColor) + "\" stroke-opacity=\"0.5\">\n";
        for (float v : doc.feature_values) {
            if (v < xlo || v > xhi) continue;
            const double x = x0 + (v - xlo) / (xhi - xlo) * (x1 - x0);
            f.body() += "<line x1=\"" + Num(x) + "\" y1=\"" + Num(y_bottom) + "\" x2=\"" + Num(x) + "\" y2=\"" +
                        Num(y_bottom - fs * 0.6) + "\"/>\n";
        }
        f.body() += "</g>\n";
    }

    f.y_axis(x0, y_top, y_bottom, ylo, yhi, y_caption, label_w);
    f.x_axis(y_bottom, x0, x1, xlo, xhi, feature);
    return f.finish(y_bottom + fs * 4.0);
}

// ---- tornado ------------------------------------------------------------------------------------

std::string RenderTornadoSvg(const SensitivityDocument& doc, int top_k, const SvgOptions& options) {
    CheckOptions(options);
    if (doc.features.empty()) {
        throw std::invalid_argument("RenderTornadoSvg: no features");
    }
    if (top_k < 1) {
        throw std::invalid_argument("RenderTornadoSvg: top_k must be at least 1");
    }
    CheckFinite({doc.output}, "RenderTornadoSvg: output");
    for (const auto& f : doc.features) {
        CheckFinite({f.value, f.low, f.high, f.output_low, f.output_high}, "RenderTornadoSvg: feature values");
    }
    // Largest swing first; ties keep document order.
    std::vector<size_t> order(doc.features.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    auto swing = [&](size_t i) { return std::fabs(doc.features[i].output_high - doc.features[i].output_low); };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return swing(a) > swing(b); });
    order.resize(std::min(order.size(), static_cast<size_t>(top_k)));

    double lo = doc.output, hi = doc.output;
    for (size_t i : order) {
        lo = std::min({lo, static_cast<double>(doc.features[i].output_low), static_cast<double>(doc.features[i].output_high)});
        hi = std::max({hi, static_cast<double>(doc.features[i].output_low), static_cast<double>(doc.features[i].output_high)});
    }
    if (hi - lo < 1e-12 * std::max(1.0, std::fabs(lo))) {
        lo -= 1.0;
        hi += 1.0;
    } else {
        const double pad = (hi - lo) * 0.12;  // room for the value labels at the bar ends
        lo -= pad;
        hi += pad;
    }

    const std::string target = doc.target.empty() ? "output" : doc.target;
    Figure f(options, "Sensitivity of " + target + " to " + std::to_string(order.size()) + " features");
    const double fs = f.fs();
    const size_t max_label_chars = static_cast<size_t>(std::max(4.0, f.width() * 0.3 / (kCharWidthEm * fs)));
    std::vector<std::string> labels;
    double label_w = 0;
    for (size_t i : order) {
        labels.push_back(Truncate(doc.features[i].name + " = " + ValueText(doc.features[i].value), max_label_chars));
        label_w = std::max(label_w, TextWidth(labels.back(), fs));
    }
    const double x0 = fs + label_w + fs * 0.75;
    const double x1 = f.width() - fs * 1.5;
    auto X = [&](double v) { return x0 + (v - lo) / (hi - lo) * (x1 - x0); };
    const std::string high_color = Hex(DivergingColormap(0.8f));
    const std::string low_color = Hex(DivergingColormap(-0.8f));

    // Legend.
    const double ly = f.top() + fs * 0.6;
    f.body() += "<rect class=\"legend-high\" x=\"" + Num(x0) + "\" y=\"" + Num(ly - fs * 0.4) + "\" width=\"" +
                Num(fs) + "\" height=\"" + Num(fs * 0.8) + "\" fill=\"" + high_color + "\"/>\n";
    f.text("legend-label", x0 + fs * 1.4, ly + fs * 0.35, "high value");
    const double lx = x0 + fs * 1.4 + TextWidth("high value", fs) + fs;
    f.body() += "<rect class=\"legend-low\" x=\"" + Num(lx) + "\" y=\"" + Num(ly - fs * 0.4) + "\" width=\"" + Num(fs) +
                "\" height=\"" + Num(fs * 0.8) + "\" fill=\"" + low_color + "\"/>\n";
    f.text("legend-label", lx + fs * 1.4, ly + fs * 0.35, "low value");

    const double row_h = fs * 2.6;
    const double bar_h = fs * 0.9;
    const double y0 = f.top() + fs * 1.8;
    const double base_x = X(doc.output);
    const std::string small = " font-size=\"" + Num(fs * 0.8) + "\"";
    for (size_t r = 0; r < order.size(); ++r) {
        const auto& ft = doc.features[order[r]];
        const double cy = y0 + row_h * (static_cast<double>(r) + 0.5);
        f.body() += "<g class=\"feature-row\">\n";
        f.text("feature-label", x0 - fs * 0.75, cy + fs * 0.35, labels[r], "end");
        auto bar = [&](const char* cls, double out, double input, double top, const std::string& color) {
            const double a = std::min(base_x, X(out)), b = std::max(base_x, X(out));
            f.body() += std::string("<rect class=\"") + cls + "\" x=\"" + Num(a) + "\" y=\"" + Num(top) + "\" width=\"" +
                        Num(std::max(b - a, 0.5)) + "\" height=\"" + Num(bar_h) + "\" fill=\"" + color + "\">" +
                        "<title>" + Escape(ft.name + " = " + ValueText(input) + ": " + target + " " + ValueText(out)) +
                        "</title></rect>\n";
            const bool right = X(out) >= base_x;
            f.text("bar-label", right ? b + fs * 0.3 : a - fs * 0.3, top + bar_h * 0.8, ValueText(input),
                   right ? "start" : "end", kMutedColor, small);
        };
        bar("bar-high", ft.output_high, ft.high, cy - bar_h, high_color);
        bar("bar-low", ft.output_low, ft.low, cy, low_color);
        f.body() += "</g>\n";
    }
    const double plot_bottom = y0 + row_h * static_cast<double>(order.size());
    f.line("base-line", base_x, y0, base_x, plot_bottom, kMutedColor, 1.0, "3 3");
    f.x_axis(plot_bottom + fs * 0.25, x0, x1, lo, hi, target + " (unchanged: " + ValueText(doc.output) + ")");
    return f.finish(plot_bottom + fs * 4.0);
}

// ---- counterfactual -------------------------------------------------------------------------

std::string RenderCounterfactualSvg(const CounterfactualDocument& doc, int max_rows, const SvgOptions& options) {
    CheckOptions(options);
    if (max_rows < 1) {
        throw std::invalid_argument("RenderCounterfactualSvg: max_rows must be at least 1");
    }
    CheckFinite({doc.output_before, doc.output_after}, "RenderCounterfactualSvg: outputs");
    std::vector<size_t> changed;
    for (size_t i = 0; i < doc.features.size(); ++i) {
        const auto& f = doc.features[i];
        CheckFinite({f.original, f.counterfactual, f.scale}, "RenderCounterfactualSvg: feature values");
        if (!(f.scale > 0.0f)) {
            throw std::invalid_argument("RenderCounterfactualSvg: every scale must be positive");
        }
        if (std::fabs(f.counterfactual - f.original) > 1e-3f * f.scale) {
            changed.push_back(i);
        }
    }
    auto cost = [&](size_t i) {
        const auto& f = doc.features[i];
        return (f.counterfactual - f.original) / f.scale;
    };
    std::stable_sort(changed.begin(), changed.end(),
                     [&](size_t a, size_t b) { return std::fabs(cost(a)) > std::fabs(cost(b)); });
    double total = 0.0;
    for (size_t i : changed) total += std::fabs(cost(i));
    const size_t shown = std::min(changed.size(), static_cast<size_t>(max_rows));

    const std::string target = doc.target.empty() ? "the target" : doc.target;
    Figure f(options, std::string("Counterfactual ") + (doc.valid ? "reaching " : "not reaching ") + target);
    const double fs = f.fs();
    double y = f.top() + fs * 0.8;
    f.text(doc.valid ? "verdict valid" : "verdict invalid", fs, y,
           std::string(doc.valid ? "Reaches " : "Does not reach ") + target, "start", doc.valid ? "#2e7d32" : "#c62828",
           " font-weight=\"bold\"");
    y += fs * 1.5;
    f.text("outputs", fs, y, "output " + ValueText(doc.output_before) + " \xE2\x86\x92 " + ValueText(doc.output_after), "start",
           kMutedColor);
    y += fs * 1.2;

    // Rows: name | old -> new | bar of the change in scale units, on an axis through zero.
    const size_t max_label_chars = static_cast<size_t>(std::max(4.0, f.width() * 0.25 / (kCharWidthEm * fs)));
    std::vector<std::string> names, values;
    double name_w = 0, value_w = 0, max_abs = 0;
    for (size_t r = 0; r < shown; ++r) {
        const auto& ft = doc.features[changed[r]];
        names.push_back(Truncate(ft.name, max_label_chars));
        values.push_back(ValueText(ft.original) + " \xE2\x86\x92 " + ValueText(ft.counterfactual));
        name_w = std::max(name_w, TextWidth(names.back(), fs));
        value_w = std::max(value_w, TextWidth(values.back(), fs));
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(cost(changed[r]))));
    }
    const double x_name = fs + name_w;
    const double x_value = x_name + fs * 1.0;
    const double x0 = x_value + value_w + fs * 1.5;
    const double x1 = f.width() - fs * 1.5;
    const double lim = max_abs > 0 ? max_abs * 1.05 : 1.0;
    auto X = [&](double v) { return x0 + (v + lim) / (2 * lim) * (x1 - x0); };
    const double row_h = fs * 1.9;
    const double y0 = y + fs * 0.6;
    for (size_t r = 0; r < shown; ++r) {
        const size_t i = changed[r];
        const double cy = y0 + row_h * (static_cast<double>(r) + 0.5);
        const double c = cost(i);
        f.body() += "<g class=\"changed-feature\">\n";
        f.text("feature-label", x_name, cy + fs * 0.35, names[r], "end");
        f.text("feature-change", x_value, cy + fs * 0.35, values[r], "start", kTextColor,
               std::string(" font-family=\"") + kMonoFont + "\"");
        const double a = std::min(X(0), X(c)), b = std::max(X(0), X(c));
        f.body() += "<rect class=\"bar\" x=\"" + Num(a) + "\" y=\"" + Num(cy - fs * 0.45) + "\" width=\"" +
                    Num(std::max(b - a, 0.5)) + "\" height=\"" + Num(fs * 0.9) + "\" fill=\"" +
                    Hex(DivergingColormap(NormalizeSigned(static_cast<float>(c), static_cast<float>(lim)))) +
                    "\" stroke=\"#555555\" stroke-width=\"0.3\"/>\n";
        f.body() += "</g>\n";
    }
    double bottom = y0 + row_h * static_cast<double>(shown);
    if (shown > 0) {
        f.line("zero-line", X(0), y0, X(0), bottom, kMutedColor, 1.0, "3 3");
        f.x_axis(bottom + fs * 0.25, x0, x1, -lim, lim, "change / scale");
        bottom += fs * 3.2;
    }
    std::string summary = std::to_string(changed.size()) + " of " + std::to_string(doc.features.size()) +
                          " features changed, distance " + ValueText(total);
    if (changed.empty()) summary = "No feature changed";
    if (changed.size() > shown) summary += " (" + std::to_string(changed.size() - shown) + " more not shown)";
    f.text("summary", fs, bottom + fs * 0.8, summary, "start", kMutedColor);
    return f.finish(bottom + fs * 1.8);
}

// ---- Morris ---------------------------------------------------------------------------------

namespace {

// A label's box: the estimated width, from an em above the baseline to 0.3 em below it, which
// holds what a browser draws.
struct LabelBox {
    double left, top, right, bottom;
    bool overlaps(const LabelBox& o) const { return left < o.right && o.left < right && top < o.bottom && o.top < bottom; }
};

// Whether the segment (x1, y1)-(x2, y2) passes through @p b, grown by @p pad (Liang-Barsky).
bool SegmentCrosses(const LabelBox& b, double pad, double x1, double y1, double x2, double y2) {
    double t0 = 0, t1 = 1;
    const double dx = x2 - x1, dy = y2 - y1;
    const double p[4] = {-dx, dx, -dy, dy};
    const double q[4] = {x1 - (b.left - pad), (b.right + pad) - x1, y1 - (b.top - pad), (b.bottom + pad) - y1};
    for (int i = 0; i < 4; ++i) {
        if (p[i] == 0) {
            if (q[i] < 0) return false;
            continue;
        }
        const double t = q[i] / p[i];
        if (p[i] < 0) t0 = std::max(t0, t);
        else t1 = std::min(t1, t);
        if (t0 > t1) return false;
    }
    return true;
}

}  // namespace

std::string RenderMorrisSvg(const MorrisDocument& doc, const SvgOptions& options) {
    CheckOptions(options);
    if (doc.features.empty()) {
        throw std::invalid_argument("RenderMorrisSvg: no features");
    }
    double xmax = 0.0, ymax = 0.0;
    for (const auto& f : doc.features) {
        CheckFinite({f.mu, f.mu_star, f.sigma, f.mu_star_conf}, "RenderMorrisSvg: feature values");
        if (f.mu_star < 0.0f || f.sigma < 0.0f || f.mu_star_conf < 0.0f) {
            throw std::invalid_argument("RenderMorrisSvg: mu*, sigma and confidence must not be negative");
        }
        xmax = std::max(xmax, static_cast<double>(f.mu_star + f.mu_star_conf));
        ymax = std::max(ymax, static_cast<double>(f.sigma));
    }
    // One scale for both axes, so the line sigma = mu* is the diagonal.
    const double hi = std::max(std::max(xmax, ymax) * 1.1, 1e-6);
    const std::string target = doc.target.empty() ? "the output" : doc.target;
    Figure f(options, "Morris screening of " + std::to_string(doc.features.size()) + " features for " + target);
    const double fs = f.fs();
    double label_w = 0;
    for (double t : NiceTicks(0.0, hi)) label_w = std::max(label_w, TextWidth(ValueText(t), fs * 0.85));
    const double x0 = fs * 2.2 + label_w + fs * 0.6;
    const double x1 = f.width() - fs * 1.5;
    const double side = std::min(x1 - x0, 520.0);
    const double y_top = f.top() + fs;
    const double y_bottom = y_top + side;
    const double xr = x0 + side;
    auto X = [&](double v) { return x0 + v / hi * side; };
    auto Y = [&](double v) { return y_bottom - v / hi * side; };

    f.line("diagonal", X(0), Y(0), X(hi), Y(hi), kMutedColor, 1.0, "4 3");
    // Below the line's upper end, where no point can sit closer to it than the line itself.
    const std::string diagonal_label = "\xCF\x83 = \xCE\xBC*";
    const double dlx = X(hi) - fs * 0.3, dly = Y(hi * 0.88) + fs * 0.9;
    f.text("diagonal-label", dlx, dly, diagonal_label, "end", kMutedColor, " font-size=\"" + Num(fs * 0.85) + "\"");

    // Each label goes where it crosses no line and covers no point or other label: first on the
    // side of its point away from the diagonal (up and left above it, down and right below), then
    // the other corners, then the same a little further out.
    const double r = fs * 0.35;
    struct Segment {
        double x1, y1, x2, y2;
    };
    std::vector<Segment> lines{{X(0), Y(0), X(hi), Y(hi)}, {x0, y_top, x0, y_bottom}, {x0, y_bottom, xr, y_bottom}};
    for (const auto& ft : doc.features) {
        if (ft.mu_star_conf > 0.0f) {
            lines.push_back({X(std::max(0.0f, ft.mu_star - ft.mu_star_conf)), Y(ft.sigma), X(ft.mu_star + ft.mu_star_conf), Y(ft.sigma)});
        }
    }
    std::vector<LabelBox> taken{{dlx - TextWidth(diagonal_label, fs * 0.85), dly - fs * 0.85, dlx, dly + fs * 0.3}};
    for (const auto& ft : doc.features) {
        const double px = X(ft.mu_star), py = Y(ft.sigma);
        taken.push_back({px - r, py - r, px + r, py + r});
    }
    const double right_edge = f.width() - fs * 0.5;
    std::vector<LabelBox> placed;
    for (const auto& ft : doc.features) {
        const double px = X(ft.mu_star), py = Y(ft.sigma);
        const std::string name = Truncate(ft.name, 24);
        const double w = TextWidth(name, fs);
        const bool above = ft.sigma > ft.mu_star;
        // (dx, dy) picks a corner: -1 left or up, +1 right or down.
        const int corners[4][2] = {{above ? -1 : 1, above ? -1 : 1}, {1, -1}, {-1, 1}, {above ? 1 : -1, above ? 1 : -1}};
        auto box_at = [&](int dx, int dy, double gap) {
            const double left = dx > 0 ? px + r + gap : px - r - gap - w;
            const double baseline = dy > 0 ? py + r + gap + fs : py - r - gap - fs * 0.3;
            return LabelBox{left, baseline - fs, left + w, baseline + fs * 0.3};
        };
        auto clear = [&](const LabelBox& b) {
            if (b.left < fs * 0.25 || b.right > right_edge || b.top < 0 || b.bottom > y_bottom) return false;
            for (const Segment& s : lines) {
                if (SegmentCrosses(b, 1.0, s.x1, s.y1, s.x2, s.y2)) return false;
            }
            for (const LabelBox& t : taken) {
                if (b.overlaps(t)) return false;
            }
            return true;
        };
        LabelBox chosen = box_at(corners[0][0], corners[0][1], fs * 0.15);
        bool found = false;
        for (double gap : {fs * 0.15, fs * 0.8, fs * 1.6}) {
            for (const auto& c : corners) {
                const LabelBox b = box_at(c[0], c[1], gap);
                if (clear(b)) {
                    chosen = b;
                    found = true;
                    break;
                }
            }
            if (found) break;
        }
        taken.push_back(chosen);
        placed.push_back(chosen);
    }

    const std::string point_color = Hex(DivergingColormap(0.8f));
    for (size_t i = 0; i < doc.features.size(); ++i) {
        const auto& ft = doc.features[i];
        const double px = X(ft.mu_star), py = Y(ft.sigma);
        f.body() += "<g class=\"feature\">\n";
        if (ft.mu_star_conf > 0.0f) {
            f.line("conf", X(std::max(0.0f, ft.mu_star - ft.mu_star_conf)), py, X(ft.mu_star + ft.mu_star_conf), py,
                   kTextColor, 1.0);
        }
        f.body() += "<circle class=\"point\" cx=\"" + Num(px) + "\" cy=\"" + Num(py) + "\" r=\"" + Num(fs * 0.35) +
                    "\" fill=\"" + point_color + "\" stroke=\"#333333\" stroke-width=\"0.5\"><title>" +
                    Escape(ft.name + ": \xCE\xBC* " + ValueText(ft.mu_star) + ", \xCF\x83 " + ValueText(ft.sigma) +
                           ", \xCE\xBC " + ValueText(ft.mu)) +
                    "</title></circle>\n";
        f.text("feature-label", placed[i].left, placed[i].bottom - fs * 0.3, Truncate(ft.name, 24));
        f.body() += "</g>\n";
    }
    f.y_axis(x0, y_top, y_bottom, 0.0, hi, "\xCF\x83 (spread of effects)", label_w);
    f.x_axis(y_bottom, x0, xr, 0.0, hi, "\xCE\xBC* (mean |elementary effect|) on " + target);
    return f.finish(y_bottom + fs * 4.0, xr + fs * 1.5);
}

// ---- Sobol ----------------------------------------------------------------------------------

std::string RenderSobolSvg(const SobolDocument& doc, int top_k, const SvgOptions& options) {
    CheckOptions(options);
    if (doc.features.empty()) {
        throw std::invalid_argument("RenderSobolSvg: no features");
    }
    if (top_k < 1) {
        throw std::invalid_argument("RenderSobolSvg: top_k must be at least 1");
    }
    for (const auto& ft : doc.features) {
        CheckFinite({ft.first_order, ft.total_order, ft.first_order_conf, ft.total_order_conf},
                    "RenderSobolSvg: feature values");
    }
    std::vector<size_t> order(doc.features.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t a, size_t b) { return doc.features[a].total_order > doc.features[b].total_order; });
    order.resize(std::min(order.size(), static_cast<size_t>(top_k)));
    double lo = 0.0, hi = 0.0;
    for (size_t i : order) {
        const auto& ft = doc.features[i];
        lo = std::min({lo, static_cast<double>(ft.first_order - ft.first_order_conf),
                       static_cast<double>(ft.total_order - ft.total_order_conf)});
        hi = std::max({hi, static_cast<double>(ft.first_order + ft.first_order_conf),
                       static_cast<double>(ft.total_order + ft.total_order_conf)});
    }
    hi = std::max(hi * 1.05, 1e-6);
    if (lo < 0.0) lo *= 1.05;

    const std::string target = doc.target.empty() ? "the output" : doc.target;
    Figure f(options, "Sobol indices of " + std::to_string(order.size()) + " features for " + target);
    const double fs = f.fs();
    const size_t max_label_chars = static_cast<size_t>(std::max(4.0, f.width() * 0.3 / (kCharWidthEm * fs)));
    double label_w = 0;
    for (size_t i : order) label_w = std::max(label_w, TextWidth(Truncate(doc.features[i].name, max_label_chars), fs));
    const double x0 = fs + label_w + fs * 0.75;
    const double x1 = f.width() - fs * 1.5;
    auto X = [&](double v) { return x0 + (v - lo) / (hi - lo) * (x1 - x0); };
    const std::string first_color = Hex(DivergingColormap(0.85f));
    const std::string total_color = Hex(DivergingColormap(0.35f));

    // Legend.
    const double ly = f.top() + fs * 0.6;
    f.body() += "<rect class=\"legend-first\" x=\"" + Num(x0) + "\" y=\"" + Num(ly - fs * 0.4) + "\" width=\"" + Num(fs) +
                "\" height=\"" + Num(fs * 0.8) + "\" fill=\"" + first_color + "\"/>\n";
    f.text("legend-label", x0 + fs * 1.4, ly + fs * 0.35, "first order (alone)");
    const double lx = x0 + fs * 1.4 + TextWidth("first order (alone)", fs) + fs;
    f.body() += "<rect class=\"legend-total\" x=\"" + Num(lx) + "\" y=\"" + Num(ly - fs * 0.4) + "\" width=\"" + Num(fs) +
                "\" height=\"" + Num(fs * 0.8) + "\" fill=\"" + total_color + "\"/>\n";
    f.text("legend-label", lx + fs * 1.4, ly + fs * 0.35, "total order (with interactions)");

    const double row_h = fs * 2.6;
    const double y0 = f.top() + fs * 1.8;
    // whisker_at: the whisker's height as a fraction of the bar, so the two intervals don't overlap.
    auto bar = [&](const char* cls, double value, double conf, double top, double h, double whisker_at,
                   const std::string& color, const std::string& tip) {
        const double a = std::min(X(0), X(value)), b = std::max(X(0), X(value));
        f.body() += std::string("<rect class=\"") + cls + "\" x=\"" + Num(a) + "\" y=\"" + Num(top) + "\" width=\"" +
                    Num(std::max(b - a, 0.5)) + "\" height=\"" + Num(h) + "\" fill=\"" + color + "\"><title>" +
                    Escape(tip) + "</title></rect>\n";
        if (conf > 0) {
            const double cy = top + h * whisker_at;
            const double tick = fs * 0.2;
            f.line("whisker", X(value - conf), cy, X(value + conf), cy, kTextColor, 1.0);
            f.line("whisker", X(value - conf), cy - tick, X(value - conf), cy + tick, kTextColor, 1.0);
            f.line("whisker", X(value + conf), cy - tick, X(value + conf), cy + tick, kTextColor, 1.0);
        }
    };
    for (size_t r = 0; r < order.size(); ++r) {
        const auto& ft = doc.features[order[r]];
        const double cy = y0 + row_h * (static_cast<double>(r) + 0.5);
        f.body() += "<g class=\"feature-row\">\n";
        f.text("feature-label", x0 - fs * 0.75, cy + fs * 0.35, Truncate(ft.name, max_label_chars), "end");
        bar("bar-total", ft.total_order, ft.total_order_conf, cy - fs * 0.75, fs * 1.5, 0.12, total_color,
            ft.name + ": total order " + ValueText(ft.total_order) + " \xC2\xB1 " + ValueText(ft.total_order_conf));
        bar("bar-first", ft.first_order, ft.first_order_conf, cy - fs * 0.35, fs * 0.7, 0.5, first_color,
            ft.name + ": first order " + ValueText(ft.first_order) + " \xC2\xB1 " + ValueText(ft.first_order_conf));
        f.body() += "</g>\n";
    }
    const double plot_bottom = y0 + row_h * static_cast<double>(order.size());
    f.line("zero-line", X(0), y0, X(0), plot_bottom, kMutedColor, 1.0);
    f.x_axis(plot_bottom + fs * 0.25, x0, x1, lo, hi, "share of the variance of " + target);
    return f.finish(plot_bottom + fs * 4.0);
}

// ---- counterfactual set ---------------------------------------------------------------------

std::string RenderCounterfactualSetSvg(const std::vector<CounterfactualDocument>& docs, const SvgOptions& options) {
    CheckOptions(options);
    if (docs.empty()) {
        throw std::invalid_argument("RenderCounterfactualSetSvg: no counterfactuals");
    }
    const auto& first = docs.front();
    for (const auto& d : docs) {
        if (d.features.size() != first.features.size()) {
            throw std::invalid_argument("RenderCounterfactualSetSvg: the counterfactuals describe different inputs");
        }
        for (size_t j = 0; j < d.features.size(); ++j) {
            const auto& f = d.features[j];
            CheckFinite({f.original, f.counterfactual, f.scale}, "RenderCounterfactualSetSvg: feature values");
            if (f.name != first.features[j].name || f.original != first.features[j].original || !(f.scale > 0.0f)) {
                throw std::invalid_argument("RenderCounterfactualSetSvg: the counterfactuals describe different inputs");
            }
        }
    }
    auto change = [&](size_t c, size_t j) {
        const auto& f = docs[c].features[j];
        return (f.counterfactual - f.original) / f.scale;
    };
    std::vector<size_t> rows;
    float max_abs = 0.0f;
    for (size_t j = 0; j < first.features.size(); ++j) {
        bool any = false;
        for (size_t c = 0; c < docs.size(); ++c) {
            if (std::fabs(change(c, j)) > 1e-3f) {
                any = true;
                max_abs = std::max(max_abs, std::fabs(change(c, j)));
            }
        }
        if (any) rows.push_back(j);
    }

    const std::string target = first.target.empty() ? "the target" : first.target;
    size_t valid = 0;
    for (const auto& d : docs) valid += d.valid ? 1 : 0;
    // Lay out first, so the figure is the requested width: the cells share the width the names
    // leave. Names shorten (to no fewer than 8 characters) before the figure grows past it.
    const double fs = options.font_size;
    const double n_cols = static_cast<double>(docs.size() + 1);
    double cell_w = TextWidth("input", fs);
    for (size_t j : rows) {
        cell_w = std::max(cell_w, TextWidth(ValueText(first.features[j].original), fs));
        for (const auto& d : docs) cell_w = std::max(cell_w, TextWidth(ValueText(d.features[j].counterfactual), fs));
    }
    cell_w += fs * 1.2;
    size_t max_name_chars = 24;
    double name_w = 0;
    while (true) {
        name_w = TextWidth("feature", fs);
        for (size_t j : rows) name_w = std::max(name_w, TextWidth(Truncate(first.features[j].name, max_name_chars), fs));
        if (max_name_chars <= 8 || fs * 3 + name_w + cell_w * n_cols <= options.width) break;
        --max_name_chars;
    }
    const double x_name = fs;
    const double x_cells = x_name + name_w + fs;
    cell_w = std::max(cell_w, (options.width - x_cells - fs) / n_cols);
    SvgOptions sized = options;
    const double needed = x_cells + cell_w * n_cols + fs;
    if (needed > options.width + 1e-6) sized.width = static_cast<int>(std::ceil(needed));
    Figure f(sized, std::to_string(docs.size()) + " counterfactuals for " + target);
    const double row_h = fs * 2.2;
    double y = f.top() + fs * 0.8;
    f.text("summary", fs, y, std::to_string(valid) + " of " + std::to_string(docs.size()) + " reach " + target, "start",
           kMutedColor);
    y += fs * 1.2;

    // Header: the input, then each counterfactual with its verdict.
    const double header_y = y + fs;
    f.text("column-header", x_cells + cell_w / 2, header_y, "input", "middle", kMutedColor);
    for (size_t c = 0; c < docs.size(); ++c) {
        const double cx = x_cells + cell_w * (static_cast<double>(c) + 1.5);
        // In words as well as color: a check-mark glyph isn't in every font.
        f.text(docs[c].valid ? "column-header valid" : "column-header invalid", cx, header_y,
               "#" + std::to_string(c + 1), "middle", docs[c].valid ? "#2e7d32" : "#c62828", " font-weight=\"bold\"");
        f.text("column-verdict", cx, header_y + fs * 1.1, docs[c].valid ? "reaches" : "misses", "middle",
               docs[c].valid ? "#2e7d32" : "#c62828", " font-size=\"" + Num(fs * 0.8) + "\"");
    }
    const double y0 = header_y + fs * 1.6;
    for (size_t r = 0; r < rows.size(); ++r) {
        const size_t j = rows[r];
        const double top = y0 + row_h * static_cast<double>(r);
        const double ty = top + row_h * 0.5 + fs * 0.35;
        f.body() += "<g class=\"feature-row\">\n";
        if (r % 2 == 1) {
            f.body() += "<rect class=\"row-band\" x=\"" + Num(x_name - fs * 0.4) + "\" y=\"" + Num(top) + "\" width=\"" +
                        Num(x_cells + cell_w * static_cast<double>(docs.size() + 1) - x_name + fs * 0.4) +
                        "\" height=\"" + Num(row_h) + "\" fill=\"#f6f6f6\"/>\n";
        }
        f.text("feature-label", x_name, ty, Truncate(first.features[j].name, max_name_chars));
        f.text("original", x_cells + cell_w / 2, ty, ValueText(first.features[j].original), "middle", kTextColor,
               std::string(" font-family=\"") + kMonoFont + "\"");
        for (size_t c = 0; c < docs.size(); ++c) {
            const float ch = change(c, j);
            if (std::fabs(ch) <= 1e-3f) continue;
            const double cx = x_cells + cell_w * (static_cast<double>(c) + 1.0);
            const RgbColor color = DivergingColormap(NormalizeSigned(ch, max_abs) * 0.75f);
            f.body() += "<rect class=\"changed\" x=\"" + Num(cx + 2) + "\" y=\"" + Num(top + 2) + "\" width=\"" +
                        Num(cell_w - 4) + "\" height=\"" + Num(row_h - 4) + "\" rx=\"3\" fill=\"" + Hex(color) + "\"/>\n";
            f.text("value", cx + cell_w / 2, ty, ValueText(docs[c].features[j].counterfactual), "middle", TextOn(color),
                   std::string(" font-family=\"") + kMonoFont + "\"");
        }
        f.body() += "</g>\n";
    }
    double bottom = y0 + row_h * static_cast<double>(rows.size());
    if (rows.empty()) {
        f.text("summary", fs, bottom + fs, "No counterfactual changes any feature", "start", kMutedColor);
        bottom += fs * 1.5;
    }
    return f.finish(bottom + fs);
}

}  // namespace pulsatrix
