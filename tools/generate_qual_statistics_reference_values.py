"""Offline, one-time reference-value generator for tests/qual_statistics_test.cpp (QUAL-1): the QUAL
statistics checked against SciPy and statsmodels.

Not run by CTest/CI. Run it with SciPy and statsmodels installed and transcribe the printed values
into tests/qual_statistics_test.cpp:

    python3 tools/generate_qual_statistics_reference_values.py

Versions the committed values were generated with are printed on the first line of the output.

What each value is checked against:
  - Wilson and Clopper-Pearson intervals: statsmodels' proportion_confint, methods "wilson" and
    "beta".
  - The one-sided exact upper bound: scipy.stats.beta.ppf(confidence, k + 1, n - k).
  - McNemar's test: statsmodels' mcnemar, exact=True below 25 discordant pairs, otherwise
    exact=False with correction=True.
  - pass@k and pass^k: exact binomial coefficients from scipy.special.comb.
  - The planner and the sigma scale: scipy.stats.norm.
"""

import math
import sys

import scipy
import statsmodels
from scipy.special import comb
from scipy.stats import beta, norm
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.proportion import proportion_confint

print(f"// Python {sys.version.split()[0]}, SciPy {scipy.__version__}, statsmodels {statsmodels.__version__}")

RATES = [(0, 10), (3, 10), (10, 10), (1, 300), (15, 300), (7, 45), (250, 1000), (0, 882)]
print("const std::vector<RateReference> kRates = {")
for conf in (0.95, 0.99):
    for k, n in RATES:
        wl, wh = map(float, proportion_confint(k, n, alpha=1 - conf, method="wilson"))
        cl, ch = map(float, proportion_confint(k, n, alpha=1 - conf, method="beta"))
        cl = 0.0 if k == 0 else cl
        ch = 1.0 if k == n else ch
        up = 1.0 if k == n else float(beta.ppf(conf, k + 1, n - k))
        print(f"    {{{k}, {n}, {conf}, {wl!r}, {wh!r}, {cl!r}, {ch!r}, {up!r}}},")
print("};")

print("const std::vector<McNemarReference> kMcNemar = {")
for b, c in [(3, 9), (0, 5), (7, 7), (1, 12), (30, 15), (40, 60), (12, 13), (100, 70)]:
    exact = b + c < 25
    r = mcnemar([[0, b], [c, 0]], exact=exact, correction=True)
    print(f"    {{{b}, {c}, {str(exact).lower()}, {float(r.statistic)!r}, {float(r.pvalue)!r}}},")
print("};")

print("const std::vector<PassReference> kPass = {")
for n, c, k in [(10, 3, 1), (10, 3, 2), (10, 3, 5), (20, 18, 8), (20, 20, 8), (8, 0, 3), (50, 25, 10)]:
    at = 1.0 - comb(n - c, k, exact=True) / comb(n, k, exact=True)
    hat = comb(c, k, exact=True) / comb(n, k, exact=True)
    print(f"    {{{n}, {c}, {k}, {at!r}, {hat!r}}},")
print("};")

print("// RunsToEstimate: p, half width, confidence, runs")
for p, h, conf in [(0.05, 0.025, 0.95), (0.5, 0.025, 0.95), (0.1, 0.02, 0.99)]:
    z = norm.ppf(0.5 + conf / 2)
    print(f"    {{{p}, {h}, {conf}, {math.ceil(z * z * p * (1 - p) / h / h)}}},")
print("// RunsToDetectDifference: a, b, alpha, power, runs per group")
for a, b, alpha, power in [(0.05, 0.10, 0.05, 0.8), (0.10, 0.20, 0.05, 0.9), (0.01, 0.03, 0.01, 0.8)]:
    z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
    print(f"    {{{a}, {b}, {alpha}, {power}, {math.ceil(z * z * (a * (1 - a) + b * (1 - b)) / (a - b) ** 2)}}},")
print("// Sigma: failure rate, sigma level with the 1.5 shift")
for p in [0.066807, 0.0062097, 0.000232629, 3.4e-6, 1e-9]:
    print(f"    {{{p!r}, {float(norm.isf(p) + 1.5)!r}}},")
print("// FailureRateAtSigma: sigma, rate")
for s in [3, 4, 5, 6]:
    print(f"    {{{s}, {float(norm.sf(s - 1.5))!r}}},")
print("// RunsForZeroFailures at 95%: rate, runs")
for s in [3, 4, 5, 6]:
    p = float(norm.sf(s - 1.5))
    print(f"    {{{p!r}, {math.ceil(math.log(0.05) / math.log1p(-p))}}},")
