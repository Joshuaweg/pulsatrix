#include "pulsatrix/viz/html.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pulsatrix {
namespace {

std::string ReadFixture(const std::string& name) {
    std::ifstream in(std::string(PULSATRIX_TEST_FIXTURES_DIR) + "/viz/" + name, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

const JsonValue& At(const JsonValue& v, std::string_view key) {
    const JsonValue* found = v.find(key);
    if (found == nullptr) throw std::runtime_error("no member " + std::string(key));
    return *found;
}

/** @brief The spec a page embeds, read back the way the page's script reads it. */
JsonValue EmbeddedSpec(const std::string& html) {
    const std::string open = "<script type=\"application/json\" id=\"spec\">";
    const size_t begin = html.find(open);
    if (begin == std::string::npos) throw std::runtime_error("no embedded spec");
    const size_t start = begin + open.size();
    return ParseJson(html.substr(start, html.find("</script>", start) - start));
}

// WCAG 2 contrast ratio of two "#rrggbb" colors, and the color @p t of the way from @p a to @p b
// in RGB (Vega's "rgb" interpolation, rounded the way d3 rounds it).
double Luminance(const std::string& hex) {
    double channel[3];
    for (int i = 0; i < 3; ++i) {
        const double v = std::stoi(hex.substr(1 + 2 * static_cast<size_t>(i), 2), nullptr, 16) / 255.0;
        channel[i] = v <= 0.03928 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
    }
    return 0.2126 * channel[0] + 0.7152 * channel[1] + 0.0722 * channel[2];
}
double ContrastRatio(const std::string& a, const std::string& b) {
    const double la = Luminance(a), lb = Luminance(b);
    return (std::max(la, lb) + 0.05) / (std::min(la, lb) + 0.05);
}
std::string MixRgb(const std::string& a, const std::string& b, double t) {
    char buf[8];
    int c[3];
    for (int i = 0; i < 3; ++i) {
        const int x = std::stoi(a.substr(1 + 2 * static_cast<size_t>(i), 2), nullptr, 16);
        const int y = std::stoi(b.substr(1 + 2 * static_cast<size_t>(i), 2), nullptr, 16);
        c[i] = static_cast<int>(std::lround(x + (y - x) * t));
    }
    std::snprintf(buf, sizeof buf, "#%02x%02x%02x", c[0], c[1], c[2]);
    return buf;
}

size_t Count(const std::string& haystack, const std::string& needle) {
    size_t n = 0;
    for (size_t at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + 1)) ++n;
    return n;
}

TEST(HtmlRender, BarChartKeepsTheTopFeaturesInOrder) {
    const AttributionDocument doc = ParseAttributionDocument(ReadFixture("attribution_features.v1.json"));
    const JsonValue spec = ToVegaLiteBarChart(doc, 3);
    EXPECT_EQ(At(spec, "$schema").as_string(), "https://vega.github.io/schema/vega-lite/v6.json");
    const auto& values = At(At(spec, "data"), "values").as_array();
    ASSERT_EQ(values.size(), 3u);
    EXPECT_EQ(At(values[0], "feature").as_string(), "age");  // the largest |attribution|
    for (size_t i = 1; i < values.size(); ++i) {
        EXPECT_GE(std::abs(At(values[i - 1], "value").as_double()), std::abs(At(values[i], "value").as_double()));
    }
    EXPECT_TRUE(At(At(spec, "encoding"), "tooltip").as_array().size() > 0);
}

TEST(HtmlRender, PageEmbedsTheSpecItDraws) {
    const AttributionDocument doc = ParseAttributionDocument(ReadFixture("attribution_features.v1.json"));
    const std::string html = RenderBarChartHtml(doc, 4);
    EXPECT_EQ(html.rfind("<!doctype html>", 0), 0u);
    EXPECT_EQ(WriteJson(EmbeddedSpec(html)), WriteJson(ToVegaLiteBarChart(doc, 4)));
    EXPECT_NE(html.find("vegaEmbed('#vis'"), std::string::npos);
}

TEST(HtmlRender, CdnScriptsArePinnedAndIntegrityChecked) {
    const std::string html = RenderBarChartHtml(ParseAttributionDocument(ReadFixture("attribution_features.v1.json")));
    EXPECT_NE(html.find(std::string("vega@") + kVegaVersion + "/build/vega.min.js"), std::string::npos);
    EXPECT_NE(html.find(std::string("vega-lite@") + kVegaLiteVersion + "/build/vega-lite.min.js"), std::string::npos);
    EXPECT_NE(html.find(std::string("vega-embed@") + kVegaEmbedVersion + "/build/vega-embed.min.js"), std::string::npos);
    EXPECT_EQ(Count(html, "integrity=\"sha384-"), 3u);
    EXPECT_EQ(Count(html, "crossorigin=\"anonymous\""), 3u);
}

TEST(HtmlRender, LabelsCantCloseTheScriptElement) {
    AttributionDocument doc = ParseAttributionDocument(ReadFixture("attribution_features.v1.json"));
    doc.metadata["feature_names"] = "</script><b>x,b,c,d,e,f";
    const std::string html = RenderBarChartHtml(doc);
    EXPECT_EQ(html.find("</script><b>"), std::string::npos);
    bool found = false;
    const JsonValue spec = EmbeddedSpec(html);
    for (const auto& v : At(At(spec, "data"), "values").as_array()) {
        found = found || At(v, "feature").as_string() == "</script><b>x";
    }
    EXPECT_TRUE(found) << "the label survives intact once the JSON is parsed";
}

TEST(HtmlRender, InlineScriptsAreCopiedInAndEscaped) {
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / "pulsatrix_html_inline_test";
    std::filesystem::create_directories(dir);
    for (const char* name : {"vega.min.js", "vega-lite.min.js", "vega-embed.min.js"}) {
        std::ofstream(dir / name) << "var lib = \"" << name << " </script> end\";";
    }
    HtmlOptions options;
    options.scripts = HtmlScripts::Inline;
    options.script_dir = dir.string();
    const std::string html = RenderBarChartHtml(ParseAttributionDocument(ReadFixture("attribution_features.v1.json")), 10, options);
    EXPECT_EQ(html.find("cdn.jsdelivr.net"), std::string::npos);
    EXPECT_EQ(Count(html, "<\\/script> end"), 3u);
    EXPECT_NE(html.find("vega-lite.min.js <\\/script>"), std::string::npos);
    std::filesystem::remove_all(dir);

    options.script_dir = (dir / "missing").string();
    EXPECT_THROW((void)RenderBarChartHtml(ParseAttributionDocument(ReadFixture("attribution_features.v1.json")), 10, options),
                 std::runtime_error);
    options.script_dir.clear();
    EXPECT_THROW((void)RenderBarChartHtml(ParseAttributionDocument(ReadFixture("attribution_features.v1.json")), 10, options),
                 std::invalid_argument);
}

TEST(HtmlRender, WaterfallRunsFromBaselineToPrediction) {
    const AttributionDocument doc = ParseAttributionDocument(ReadFixture("attribution_features.v1.json"));
    const JsonValue spec = ToVegaLiteWaterfall(doc, 0.5f);
    const auto& values = At(At(spec, "data"), "values").as_array();
    ASSERT_EQ(values.size(), doc.values.size() + 2);
    EXPECT_EQ(At(values.front(), "step").as_string(), "baseline");
    EXPECT_EQ(At(values.back(), "step").as_string(), "prediction");
    double total = 0.5;
    for (float v : doc.values) total += v;
    EXPECT_NEAR(At(values.back(), "top").as_double(), total, 1e-5);
    EXPECT_THROW((void)ToVegaLiteWaterfall(doc, std::numeric_limits<float>::quiet_NaN()), std::invalid_argument);
}

TEST(HtmlRender, HeatmapCellsAreRowMajorAndNonFiniteCellsAreNull) {
    HeatmapDocument doc = ParseHeatmapDocument(ReadFixture("heatmap.v1.json"));
    doc.values[1] = std::numeric_limits<float>::infinity();
    const JsonValue spec = ToVegaLiteHeatmap(doc);
    const auto& values = At(At(spec, "data"), "values").as_array();
    ASSERT_EQ(values.size(), static_cast<size_t>(doc.rows * doc.cols));
    EXPECT_EQ(At(values[1], "r").as_int64(), 0);
    EXPECT_EQ(At(values[1], "c").as_int64(), 1);
    EXPECT_TRUE(At(values[1], "v").is_null());
    EXPECT_NE(WriteJson(spec).find("datum.v === null"), std::string::npos);
}

TEST(HtmlRender, TrainingLogSkipsADivergedLoss) {
    TrainingLogDocument doc = ParseTrainingLogDocument(ReadFixture("training_log.v1.json"));
    doc.scalars[0].values[1] = std::numeric_limits<double>::quiet_NaN();
    const JsonValue spec = ToVegaLiteTrainingLog(doc);
    EXPECT_EQ(At(At(At(spec, "vconcat").as_array()[0], "data"), "values").as_array().size(), doc.scalars[0].steps.size() - 1);
}

TEST(HtmlRender, EveryContinuousChartZooms) {
    const auto zooms = [](const JsonValue& spec) { return WriteJson(spec).find("\"bind\": \"scales\"") != std::string::npos; };
    EXPECT_TRUE(zooms(ToVegaLitePartialDependence(ParsePartialDependenceDocument(ReadFixture("partial_dependence.v1.json")))));
    EXPECT_TRUE(zooms(ToVegaLiteMorris(ParseMorrisDocument(ReadFixture("morris.v1.json")))));
    EXPECT_TRUE(zooms(ToVegaLiteTrainingLog(ParseTrainingLogDocument(ReadFixture("training_log.v1.json")))));
    const AttributionDocument a = ParseAttributionDocument(ReadFixture("attribution.v1.json"));
    EXPECT_TRUE(zooms(ToVegaLiteBeeswarm({a, a}, {0, 1})));
}

TEST(HtmlRender, CenteredIceStartsAtZero) {
    const PartialDependenceDocument doc = ParsePartialDependenceDocument(ReadFixture("partial_dependence.v1.json"));
    PartialDependenceSvgOptions pd;
    pd.style = IceStyle::Centered;
    const JsonValue spec = ToVegaLitePartialDependence(doc, pd);
    for (const auto& layer : At(spec, "layer").as_array()) {
        const JsonValue* data = layer.find("data");
        if (data == nullptr) continue;
        const auto& values = At(*data, "values").as_array();
        if (values.empty() || values[0].find("instance") == nullptr) continue;
        EXPECT_NEAR(At(values[0], "y").as_double(), 0.0, 1e-6);  // each curve's first point
    }
}

TEST(HtmlRender, SensitivityViewsKeepTheirRankings) {
    const JsonValue sobol_spec = ToVegaLiteSobol(ParseSobolDocument(ReadFixture("sobol.v1.json")), 2);
    const auto& sobol = At(At(sobol_spec, "data"), "values").as_array();
    EXPECT_EQ(sobol.size(), 4u);  // two features, two indices each
    EXPECT_EQ(At(sobol[0], "feature").as_string(), "rainfall");
    const JsonValue tornado_spec = ToVegaLiteTornado(ParseSensitivityDocument(ReadFixture("sensitivity.v1.json")), 1);
    const auto& tornado = At(At(tornado_spec, "data"), "values").as_array();
    EXPECT_EQ(tornado.size(), 2u);  // one feature, low and high
    EXPECT_EQ(At(tornado[0], "feature").as_string(), "age");
}

TEST(HtmlRender, MorrisLabelsSitOffTheirRuleAndAwayFromTheDiagonal) {
    // A label beside its point lies on the point's confidence rule, and one up and to the right
    // lies along the dashed line sigma = mu*. Above the line a label goes up and left, else down
    // and right: both away from the line, and off the rule's row.
    const JsonValue spec = ToVegaLiteMorris(ParseMorrisDocument(ReadFixture("morris.v1.json")));
    size_t text_layers = 0;
    for (const auto& layer : At(spec, "layer").as_array()) {
        const JsonValue& mark = At(layer, "mark");
        if (At(mark, "type").as_string() != "text") continue;
        ++text_layers;
        const std::string filter = At(At(layer, "transform").as_array().at(0), "filter").as_string();
        const bool above = filter == "datum.sigma > datum.mu_star";
        EXPECT_TRUE(above || filter == "datum.sigma <= datum.mu_star") << filter;
        EXPECT_EQ(At(mark, "align").as_string(), above ? "right" : "left");
        EXPECT_EQ(At(mark, "baseline").as_string(), above ? "bottom" : "top");
        EXPECT_EQ(At(mark, "dx").as_double() < 0, above);
        EXPECT_EQ(At(mark, "dy").as_double() < 0, above);
    }
    EXPECT_EQ(text_layers, 2u);
}

TEST(HtmlRender, CounterfactualShowsOnlyChangedFeatures) {
    const CounterfactualDocument doc = ParseCounterfactualDocument(ReadFixture("counterfactual.v1.json"));
    const JsonValue spec = ToVegaLiteCounterfactual(doc);
    size_t changed = 0;
    for (const auto& f : doc.features) changed += f.counterfactual != f.original;
    EXPECT_EQ(At(At(spec, "data"), "values").as_array().size(), changed);
    EXPECT_NO_THROW((void)ToVegaLiteCounterfactualSet({doc, doc}));
    CounterfactualDocument other = doc;
    other.features[0].original += 1;
    EXPECT_THROW((void)ToVegaLiteCounterfactualSet({doc, other}), std::invalid_argument);
}

TEST(HtmlRender, FeatureDashboardHasStatsChartAndExamples) {
    const std::string html = RenderFeatureDashboardHtml(ParseFeatureDashboardDocument(ReadFixture("feature_dashboard.v1.json")));
    EXPECT_NE(html.find("feature 42"), std::string::npos);
    EXPECT_NE(html.find("Top examples"), std::string::npos);
    EXPECT_NE(html.find(">Paris</span>"), std::string::npos);
    EXPECT_LT(html.find("active on"), html.find("<div id=\"vis\">"));
}

TEST(HtmlRender, FeatureDashboardTokenTextMeetsWcagAA) {
    // Activations across the whole range, so every token color appears with its text.
    FeatureDashboardDocument doc = ParseFeatureDashboardDocument(ReadFixture("feature_dashboard.v1.json"));
    doc.top_examples[0].tokens.clear();
    doc.top_examples[0].activations.clear();
    for (int i = 0; i <= 100; ++i) {
        doc.top_examples[0].tokens.push_back("t" + std::to_string(i));
        doc.top_examples[0].activations.push_back(doc.max_activation * static_cast<float>(i) / 100.0f);
    }
    const std::string html = RenderFeatureDashboardHtml(doc);
    size_t spans = 0;
    const std::string open = "<span class=\"s\" style=\"background:";
    for (size_t at = html.find(open); at != std::string::npos; at = html.find(open, at + 1)) {
        const std::string background = html.substr(at + open.size(), 7);
        const size_t color = html.find(";color:", at);
        ASSERT_NE(color, std::string::npos);
        const std::string ink = html.substr(color + 7, 7);
        EXPECT_GE(ContrastRatio(background, ink), 4.5) << ink << " on " << background;
        ++spans;
    }
    EXPECT_EQ(spans, 101u);
}

TEST(HtmlRender, FeatureDashboardHistogramTicksCantCollide) {
    FeatureDashboardDocument doc = ParseFeatureDashboardDocument(ReadFixture("feature_dashboard.v1.json"));
    doc.max_activation = 11.0f;
    doc.histogram_edges.clear();
    doc.histogram_counts.clear();
    for (int i = 0; i <= 22; ++i) doc.histogram_edges.push_back(0.5f * static_cast<float>(i));
    for (int i = 0; i < 22; ++i) doc.histogram_counts.push_back(22 - i);
    for (int width : {300, 640, 1000}) {
        HtmlOptions options;
        options.width = width;
        const JsonValue spec = ToVegaLiteFeatureHistogram(doc, options);
        const JsonValue& axis = At(At(At(spec, "encoding"), "x"), "axis");
        EXPECT_EQ(At(axis, "labelOverlap").as_string(), "greedy");  // drop a label rather than overlap it
        EXPECT_GE(At(axis, "labelSeparation").as_double(), 4.0);
        // Room for a label like "10.5" and a gap between ticks.
        EXPECT_LE(At(axis, "tickCount").as_double(), width / 50.0);
        EXPECT_GE(At(axis, "tickCount").as_double(), 2.0);
    }
}

TEST(HtmlRender, CounterfactualSetTextMeetsWcagAAAndTheChartFitsItsWidth) {
    // 40 counterfactuals, each moving one feature by a different amount: every cell color.
    std::vector<CounterfactualDocument> docs;
    for (int k = -20; k <= 20; ++k) {
        if (k == 0) continue;
        docs.push_back(CounterfactualDocument{"y", true, 0.0f, 1.0f, {{"a", 0.0f, static_cast<float>(k) / 20.0f, 1.0f}, {"b", 1.0f, 1.0f, 1.0f}}});
    }
    const JsonValue spec = ToVegaLiteCounterfactualSet(docs);
    const auto& layers = At(spec, "layer").as_array();
    ASSERT_EQ(layers.size(), 2u);
    const JsonValue& scale = At(At(At(layers[0], "encoding"), "color"), "scale");
    EXPECT_EQ(At(scale, "interpolate").as_string(), "rgb");
    const auto& domain = At(scale, "domain").as_array();
    const auto& range = At(scale, "range").as_array();
    ASSERT_EQ(domain.size(), 3u);
    ASSERT_EQ(range.size(), 3u);
    // The text's color comes from the data, unscaled.
    const JsonValue& ink = At(At(layers[1], "encoding"), "color");
    EXPECT_EQ(At(ink, "field").as_string(), "ink");
    EXPECT_TRUE(At(ink, "scale").is_null());
    size_t checked = 0;
    for (const JsonValue& v : At(At(spec, "data"), "values").as_array()) {
        const double change = At(v, "change").as_double();
        const double lo = domain[0].as_double(), mid = domain[1].as_double(), hi = domain[2].as_double();
        const std::string fill = change < mid ? MixRgb(range[0].as_string(), range[1].as_string(), (change - lo) / (mid - lo))
                                              : MixRgb(range[1].as_string(), range[2].as_string(), (change - mid) / (hi - mid));
        EXPECT_GE(ContrastRatio(fill, At(v, "ink").as_string()), 4.5) << At(v, "ink").as_string() << " on " << fill;
        ++checked;
    }
    EXPECT_EQ(checked, docs.size() + 1);  // only "a" changes: the input and one cell per counterfactual
    // The whole chart, legend and labels included, is the requested width.
    const JsonValue& autosize = At(spec, "autosize");
    EXPECT_EQ(At(autosize, "type").as_string(), "fit-x");
    EXPECT_EQ(At(autosize, "contains").as_string(), "padding");
    // And the page scrolls it rather than cutting it off when the window is narrower.
    const std::string html = RenderCounterfactualSetHtml(docs);
    EXPECT_NE(html.find("#vis{overflow-x:auto}"), std::string::npos);
}

TEST(HtmlRender, TokenRelevanceIsPlainHtmlTheBrowserShapes) {
    TokenRelevanceDocument doc = ParseTokenRelevanceDocument(ReadFixture("token_relevance.v1.json"));
    doc.tokens[0] = "\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\xA9 <&>";  // Arabic, and markup to escape
    const std::string html = RenderTokenRelevanceHtml(doc);
    EXPECT_EQ(html.find("<script"), std::string::npos);
    EXPECT_NE(html.find("dir=\"auto\""), std::string::npos);
    EXPECT_NE(html.find("\xD8\xA7\xD9\x84\xD8\xB9\xD8\xB1\xD8\xA8\xD9\x8A\xD8\xA9 &lt;&amp;&gt;"), std::string::npos);
    EXPECT_EQ(Count(html, "<span class=\"s\""), static_cast<size_t>(std::count(doc.scored.begin(), doc.scored.end(), true)) +
                                                    (doc.scored.empty() ? doc.tokens.size() : 0));
}

TEST(HtmlRender, RejectsWhatTheSvgViewsReject) {
    AttributionDocument nonfinite = ParseAttributionDocument(ReadFixture("attribution_nonfinite.v1.json"));
    EXPECT_THROW((void)ToVegaLiteBarChart(nonfinite), std::invalid_argument);
    const AttributionDocument doc = ParseAttributionDocument(ReadFixture("attribution_features.v1.json"));
    EXPECT_THROW((void)ToVegaLiteBarChart(doc, 0), std::invalid_argument);
    HtmlOptions narrow;
    narrow.width = 10;
    EXPECT_THROW((void)ToVegaLiteBarChart(doc, 5, narrow), std::invalid_argument);
    EXPECT_THROW((void)ToVegaLiteBeeswarm({doc}, {99}), std::invalid_argument);
}

}  // namespace
}  // namespace pulsatrix
