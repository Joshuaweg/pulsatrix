// pulsatrix_svg: turns pulsatrix.<kind>.v1 JSON documents into SVG figures (roadmap VIZ-2), or into
// interactive HTML pages (VIZ-3) when the output ends in .html or --html is given.
//
//   pulsatrix_svg explanation.json -o bars.svg                 # attribution -> bar chart
//   pulsatrix_svg explanation.json --waterfall 0.12 -o wf.svg  # attribution -> waterfall
//   pulsatrix_svg run*.json --beeswarm 0,3,7 -o swarm.svg      # many attributions -> beeswarm
//   pulsatrix_svg saliency.json -o map.svg                     # heatmap
//   pulsatrix_svg tokens.json -o text.svg                      # token_relevance
//   pulsatrix_svg pd.json --ice centered -o ice.svg            # partial_dependence (CFS-1)
//   pulsatrix_svg sens.json --top-k 8 -o tornado.svg           # sensitivity: tornado (CFS-3)
//   pulsatrix_svg cf.json -o cf.svg                            # counterfactual (CFS-5)
//   pulsatrix_svg cf1.json cf2.json cf3.json -o set.svg        # counterfactual set (CFS-7)
//   pulsatrix_svg morris.json -o morris.svg                    # morris: mu*-sigma scatter (CFS-4)
//   pulsatrix_svg sobol.json -o sobol.svg                      # sobol: index bars (CFS-4)
//   pulsatrix_svg scan.json -o scan.svg                        # mutation_map (PLM-5)
//   pulsatrix_svg logo.json -o logo.svg                        # sequence_logo (PLM-5)
//   pulsatrix_svg contacts.json -o contacts.svg                # contact_map (PLM-5)
//   pulsatrix_svg tracks.json -o tracks.svg                    # residue_tracks (PLM-5)
//   pulsatrix_svg pca.json --axes 1,3 -o pca13.svg             # projection: PC1 against PC3 (INT-5)
//   pulsatrix_svg ph.json -o diagram.svg                       # persistence_diagram (TDA-9)
//   pulsatrix_svg sweep.json -o sweep.svg                      # series: lines with intervals (VIZ-9)
//   pulsatrix_svg ph.json --view barcode --dims 1 -o bars.svg  # the same, as a barcode of H1
//   pulsatrix_svg ph.json --view betti -o betti.svg            # the same, as Betti curves
//   pulsatrix_svg metrics.json -o reliability.svg              # classification_report: reliability diagram (KS-3)
//   pulsatrix_svg one.json five.json -o reliability.svg        # several, on one diagram
//   pulsatrix_svg slices.json -o slices.svg                    # slice_error: error by slice (KS-3)
//
//   pulsatrix_svg explanation.json -o explanation.html          # interactive: hover, zoom, export
//   pulsatrix_svg run.json -o run.html                          # training_log (HTML only)
//   pulsatrix_svg x.json -o x.html --inline-js vega/            # offline page, scripts copied in
//
//   pulsatrix_svg x.json -o x.html --offline                    # the same, scripts found automatically
//   pulsatrix_svg circuit.json --neuronpedia -o graph.json      # circuit graph for Neuronpedia (VIZ-4)
//
// Options: -o FILE (default stdout), --html, --inline-js DIR (or $PULSATRIX_VEGA_DIR), --offline, --top-k N,
//          --ice raw|centered|derivative, --max-curves N, --axes I,J, --view diagram|barcode|betti, --dims D,...,
//          --width W, --font-size N, --title TEXT (a series or heatmap document draws its own title without it).
// Exit status: 0 on success, 1 if a document can't be read or drawn, 2 on a usage error.
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pulsatrix/viz/attribution_graph.hpp"
#include "pulsatrix/viz/html.hpp"
#include "pulsatrix/viz/performance_views.hpp"
#include "pulsatrix/viz/protein_views.hpp"
#include "pulsatrix/viz/svg.hpp"
#include "pulsatrix/viz/series.hpp"
#include "pulsatrix/viz/topology_views.hpp"

namespace {

constexpr const char* kUsage =
    "usage: pulsatrix_svg DOCUMENT.json... [-o FILE] [--top-k N] [--waterfall BASELINE]\n"
    "                     [--beeswarm I,J,...] [--ice raw|centered|derivative] [--max-curves N] [--axes I,J]\n"
    "                     [--view diagram|barcode|betti] [--dims D,...] [--width W] [--font-size N] [--title TEXT] [--html] [--inline-js DIR] [--offline]\n"
    "                     [--neuronpedia [--slug S] [--scan MODEL_ID]]\n";

[[noreturn]] void Usage(const std::string& problem) {
    std::cerr << "pulsatrix_svg: " << problem << "\n" << kUsage;
    std::exit(2);
}

std::string ReadFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("can't open " + path);
    }
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

long ParseInt(const std::string& s, const char* flag) {
    char* end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (s.empty() || *end != '\0') {
        Usage(std::string(flag) + " needs an integer, got \"" + s + "\"");
    }
    return v;
}

/** @brief Where tools/render/fetch_vega.sh put the Vega scripts: $PULSATRIX_VEGA_DIR, a vega/
 *         directory next to this program, or share/pulsatrix/vega beside its bin/. */
std::string FindVegaScripts(const char* argv0) {
    namespace fs = std::filesystem;
    std::vector<fs::path> candidates;
    if (const char* dir = std::getenv("PULSATRIX_VEGA_DIR"); dir != nullptr && *dir != '\0') candidates.emplace_back(dir);
    std::error_code ec;
    const fs::path exe = fs::weakly_canonical(fs::path(argv0), ec).parent_path();
    candidates.push_back(exe / "vega");
    candidates.push_back(exe / ".." / "share" / "pulsatrix" / "vega");
    for (const fs::path& c : candidates) {
        if (fs::exists(c / "vega.min.js", ec) && fs::exists(c / "vega-lite.min.js", ec) && fs::exists(c / "vega-embed.min.js", ec)) {
            return c.string();
        }
    }
    Usage("--offline: no Vega scripts found; run tools/render/fetch_vega.sh DIR, then pass --inline-js DIR "
          "or set PULSATRIX_VEGA_DIR");
}

/** @brief The HTML view of the inputs (VIZ-3), chosen the same way as the SVG one. */
std::string RenderHtml(const std::vector<std::string>& inputs, int top_k, bool waterfall, float baseline,
                       const std::vector<int64_t>& beeswarm_features, const pulsatrix::PartialDependenceSvgOptions& pd,
                       const pulsatrix::HtmlOptions& options) {
    using namespace pulsatrix;
    if (inputs.size() > 1 && beeswarm_features.empty()) {
        std::vector<CounterfactualDocument> docs;
        for (const std::string& path : inputs) docs.push_back(ParseCounterfactualDocument(ReadFile(path)));
        return RenderCounterfactualSetHtml(docs, options);
    }
    if (!beeswarm_features.empty()) {
        std::vector<AttributionDocument> docs;
        for (const std::string& path : inputs) docs.push_back(ParseAttributionDocument(ReadFile(path)));
        return RenderBeeswarmHtml(docs, beeswarm_features, options);
    }
    const std::string json = ReadFile(inputs.front());
    const std::string kind = VizDocumentKind(json);
    if (kind == "attribution") {
        const AttributionDocument doc = ParseAttributionDocument(json);
        return waterfall ? RenderWaterfallHtml(doc, baseline, options) : RenderBarChartHtml(doc, top_k, options);
    }
    if (kind == "heatmap") return RenderHeatmapHtml(ParseHeatmapDocument(json), options);
    if (kind == "token_relevance") return RenderTokenRelevanceHtml(ParseTokenRelevanceDocument(json), options);
    if (kind == "morris") return RenderMorrisHtml(ParseMorrisDocument(json), options);
    if (kind == "sobol") return RenderSobolHtml(ParseSobolDocument(json), top_k, options);
    if (kind == "counterfactual") return RenderCounterfactualHtml(ParseCounterfactualDocument(json), top_k, options);
    if (kind == "sensitivity") return RenderTornadoHtml(ParseSensitivityDocument(json), top_k, options);
    if (kind == "partial_dependence") return RenderPartialDependenceHtml(ParsePartialDependenceDocument(json), pd, options);
    if (kind == "training_log") return RenderTrainingLogHtml(ParseTrainingLogDocument(json), options);
    if (kind == "feature_dashboard") return RenderFeatureDashboardHtml(ParseFeatureDashboardDocument(json), options);
    if (kind == "mutation_map") return RenderMutationMapHtml(ParseMutationMapDocument(json), options);
    if (kind == "sequence_logo") return RenderSequenceLogoHtml(ParseSequenceLogoDocument(json), options);
    if (kind == "contact_map") return RenderContactMapHtml(ParseContactMapDocument(json), {}, options);
    if (kind == "residue_tracks") return RenderResidueTracksHtml(ParseResidueTracksDocument(json), options);
    if (kind == "projection") return RenderProjectionHtml(ParseProjectionDocument(json), options);
    if (kind == "series") return RenderSeriesHtml(ParseSeriesDocument(json), {}, options);
    throw std::invalid_argument("there is no HTML view for " + kind + " documents yet");
}

}  // namespace

int main(int argc, char** argv) {
    using namespace pulsatrix;
    std::vector<std::string> inputs;
    std::string output;
    SvgOptions options;
    int top_k = 10;
    bool waterfall = false;
    float baseline = 0.0f;
    std::vector<int64_t> beeswarm_features;
    int x_axis = 0, y_axis = 1;  // a projection's axes, from --axes (1-based)
    PartialDependenceSvgOptions pd_options;
    std::string persistence_view = "diagram";  // a persistence diagram's view, from --view
    PersistenceViewOptions persistence_options;
    bool html = false;
    bool neuronpedia = false;
    std::string slug = "circuit-graph", scan = "pulsatrix";
    HtmlOptions html_options;
    if (const char* dir = std::getenv("PULSATRIX_VEGA_DIR"); dir != nullptr && *dir != '\0') {
        html_options.scripts = HtmlScripts::Inline;
        html_options.script_dir = dir;
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) Usage(a + " needs a value");
            return argv[++i];
        };
        if (a == "-o" || a == "--output") {
            output = value();
        } else if (a == "--top-k") {
            top_k = static_cast<int>(ParseInt(value(), "--top-k"));
        } else if (a == "--width") {
            options.width = static_cast<int>(ParseInt(value(), "--width"));
        } else if (a == "--font-size") {
            options.font_size = static_cast<int>(ParseInt(value(), "--font-size"));
        } else if (a == "--title") {
            options.title = value();
        } else if (a == "--waterfall") {
            std::string v = value();
            char* end = nullptr;
            baseline = std::strtof(v.c_str(), &end);
            if (v.empty() || *end != '\0') Usage("--waterfall needs a number, got \"" + v + "\"");
            waterfall = true;
        } else if (a == "--axes") {
            const std::string v = value();
            const size_t comma = v.find(',');
            if (comma == std::string::npos) Usage("--axes needs two axis numbers, such as 1,3");
            x_axis = static_cast<int>(ParseInt(v.substr(0, comma), "--axes")) - 1;
            y_axis = static_cast<int>(ParseInt(v.substr(comma + 1), "--axes")) - 1;
        } else if (a == "--view") {
            persistence_view = value();
            if (persistence_view != "diagram" && persistence_view != "barcode" && persistence_view != "betti") {
                Usage("--view needs diagram, barcode or betti, got \"" + persistence_view + "\"");
            }
        } else if (a == "--dims") {
            std::stringstream list(value());
            std::string item;
            while (std::getline(list, item, ',')) {
                persistence_options.dimensions.push_back(static_cast<int>(ParseInt(item, "--dims")));
            }
            if (persistence_options.dimensions.empty()) Usage("--dims needs homology dimensions, such as 1,2");
        } else if (a == "--beeswarm") {
            std::stringstream list(value());
            std::string item;
            while (std::getline(list, item, ',')) {
                beeswarm_features.push_back(ParseInt(item, "--beeswarm"));
            }
            if (beeswarm_features.empty()) Usage("--beeswarm needs feature indices");
        } else if (a == "--ice") {
            std::string v = value();
            if (v == "raw") {
                pd_options.style = IceStyle::Raw;
            } else if (v == "centered") {
                pd_options.style = IceStyle::Centered;
            } else if (v == "derivative") {
                pd_options.style = IceStyle::Derivative;
            } else {
                Usage("--ice needs raw, centered or derivative, got \"" + v + "\"");
            }
        } else if (a == "--neuronpedia") {
            neuronpedia = true;
        } else if (a == "--slug") {
            slug = value();
        } else if (a == "--scan") {
            scan = value();
        } else if (a == "--html") {
            html = true;
        } else if (a == "--inline-js") {
            html_options.scripts = HtmlScripts::Inline;
            html_options.script_dir = value();
        } else if (a == "--offline") {
            html_options.scripts = HtmlScripts::Inline;
            html_options.script_dir = FindVegaScripts(argv[0]);
        } else if (a == "--max-curves") {
            pd_options.max_curves = static_cast<int>(ParseInt(value(), "--max-curves"));
        } else if (a == "-h" || a == "--help") {
            std::cout << kUsage;
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            Usage("unknown option " + a);
        } else {
            inputs.push_back(a);
        }
    }
    if (inputs.empty()) {
        Usage("no input document");
    }
    if (output.size() >= 5 && output.compare(output.size() - 5, 5, ".html") == 0) html = true;
    html_options.width = options.width;
    html_options.title = options.title;
    if (inputs.size() > 1 && beeswarm_features.empty()) {
        // Several counterfactual documents make a set, and several classification reports one
        // reliability diagram; anything else needs --beeswarm.
        std::string shared_kind;
        try {
            for (const std::string& path : inputs) {
                const std::string kind = VizDocumentKind(ReadFile(path));
                if (shared_kind.empty() || shared_kind == kind) {
                    shared_kind = kind;
                } else {
                    shared_kind = "mixed";
                }
            }
        } catch (const std::exception&) {
            shared_kind.clear();
        }
        if (shared_kind != "counterfactual" && shared_kind != "classification_report") {
            Usage("several documents make a beeswarm (add --beeswarm I,J,...), a counterfactual set or a reliability diagram");
        }
    }

    try {
        std::string svg;
        if (neuronpedia) {
            const std::string json = ReadFile(inputs.front());
            if (inputs.size() != 1 || VizDocumentKind(json) != "circuit_graph") {
                throw std::invalid_argument("--neuronpedia exports one circuit_graph document");
            }
            svg = ToNeuronpediaJson(FromCircuitGraph(ParseCircuitGraphDocument(json), slug, scan));
        } else if (html) {
            svg = RenderHtml(inputs, top_k, waterfall, baseline, beeswarm_features, pd_options, html_options);
        } else if (inputs.size() > 1 && beeswarm_features.empty() && VizDocumentKind(ReadFile(inputs.front())) == "classification_report") {
            // Each classifier is named after its file.
            std::vector<ReliabilitySeries> series;
            for (const std::string& path : inputs) {
                series.push_back({std::filesystem::path(path).stem().string(), ParseClassificationReport(ReadFile(path))});
            }
            svg = RenderReliabilityDiagramSvg(series, options);
        } else if (inputs.size() > 1 && beeswarm_features.empty()) {
            std::vector<CounterfactualDocument> docs;
            for (const std::string& path : inputs) {
                docs.push_back(ParseCounterfactualDocument(ReadFile(path)));
            }
            svg = RenderCounterfactualSetSvg(docs, options);
        } else if (!beeswarm_features.empty()) {
            std::vector<AttributionDocument> docs;
            for (const std::string& path : inputs) {
                docs.push_back(ParseAttributionDocument(ReadFile(path)));
            }
            svg = RenderBeeswarmSvg(docs, beeswarm_features, options);
        } else {
            const std::string json = ReadFile(inputs.front());
            const std::string kind = VizDocumentKind(json);
            if (kind == "attribution") {
                AttributionDocument doc = ParseAttributionDocument(json);
                svg = waterfall ? RenderWaterfallSvg(doc, baseline, options) : RenderBarChartSvg(doc, top_k, options);
            } else if (kind == "heatmap") {
                // The document's own title, unless --title replaces it.
                const HeatmapDocument doc = ParseHeatmapDocument(json);
                SvgOptions titled = options;
                if (titled.title.empty()) titled.title = doc.title;
                svg = RenderHeatmapSvg(doc, titled);
            } else if (kind == "token_relevance") {
                svg = RenderTokenStripSvg(ParseTokenRelevanceDocument(json), options);
            } else if (kind == "morris") {
                svg = RenderMorrisSvg(ParseMorrisDocument(json), options);
            } else if (kind == "sobol") {
                svg = RenderSobolSvg(ParseSobolDocument(json), top_k, options);
            } else if (kind == "counterfactual") {
                svg = RenderCounterfactualSvg(ParseCounterfactualDocument(json), top_k, options);
            } else if (kind == "sensitivity") {
                svg = RenderTornadoSvg(ParseSensitivityDocument(json), top_k, options);
            } else if (kind == "partial_dependence") {
                svg = RenderPartialDependenceSvg(ParsePartialDependenceDocument(json), pd_options, options);
            } else if (kind == "mutation_map") {
                svg = RenderMutationMapSvg(ParseMutationMapDocument(json), options);
            } else if (kind == "sequence_logo") {
                svg = RenderSequenceLogoSvg(ParseSequenceLogoDocument(json), options);
            } else if (kind == "contact_map") {
                svg = RenderContactMapSvg(ParseContactMapDocument(json), {}, options);
            } else if (kind == "residue_tracks") {
                svg = RenderResidueTracksSvg(ParseResidueTracksDocument(json), options);
            } else if (kind == "projection") {
                svg = RenderProjectionSvg(ParseProjectionDocument(json), x_axis, y_axis, options);
            } else if (kind == "series") {
                const SeriesDocument doc = ParseSeriesDocument(json);
                SvgOptions titled = options;
                if (titled.title.empty()) titled.title = doc.title;
                svg = RenderSeriesSvg(doc, {}, titled);
            } else if (kind == "persistence_diagram") {
                const PersistenceDiagramDocument doc = ParsePersistenceDiagramDocument(json);
                svg = persistence_view == "barcode" ? RenderBarcodeSvg(doc, persistence_options, options)
                      : persistence_view == "betti" ? RenderBettiCurveSvg(doc, persistence_options, options)
                                                    : RenderPersistenceDiagramSvg(doc, persistence_options, options);
            } else if (kind == "classification_report") {
                svg = RenderReliabilityDiagramSvg(ParseClassificationReport(json), options);
            } else if (kind == "slice_error") {
                svg = RenderSliceErrorSvg(ParseSliceErrorReport(json), {}, options);
            } else {
                throw std::invalid_argument("there is no SVG view for " + kind + " documents yet");
            }
        }
        if (output.empty()) {
            std::cout << svg;
        } else {
            std::ofstream out(output, std::ios::binary);
            out << svg;
            if (!out) {
                throw std::runtime_error("can't write " + output);
            }
        }
    } catch (const std::exception& e) {
        std::cerr << "pulsatrix_svg: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
