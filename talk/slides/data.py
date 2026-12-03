"""Every number shown in the talk, with its source. Scenes import from here only.

Sources: the technical report (figures and tables) and our development log (entries named below by date);
the semantic-prior curves are the Wellcome Global Monitor entry of experiments/data/priors_vs_data.json.
"""

# ── Surveys and their public twins (docs/problem.md §2, report "Evidence on public proxy surveys") ──
SURVEYS = [
    # competition survey: train respondents (final phase: Train + Dev), questions to predict;
    # public twin (log 2026-10-01/02, bench/): respondents, questions to predict, countries
    dict(name="UNICEF", topic="faith & immunisation", n=16_373, J=12,
         twin="Wellcome Global Monitor 2020", twin_topic="science, vaccines & COVID-19", twin_n=10_035, twin_J=69, twin_where="10 countries"),
    dict(name="World Bank", topic="skills & job search", n=5_715, J=76,
         twin="Afrobarometer R9", twin_topic="democracy, governance & economy", twin_n=9_180, twin_J=142, twin_where="6 African countries"),
    dict(name="UNHCR", topic="Syrian refugees", n=8_900, J=213,
         twin="Arab Barometer VIII", twin_topic="governance, economy & migration", twin_n=7_211, twin_J=141, twin_where="Iraq, Jordan, Lebanon"),
]
# the organizers' simulator: invented answers, same schema -> only sanity checks (time budget, legal output)
TIME_BUDGET_S = 900

# ── Slide "Structural prior": skill on each public twin (report table; 0 = crowd marginal) ──
# order: TabPFN-3.5 as published (84M checkpoint, in context; paper App. baselines), + run-time fine-tuning, + rest of the pipeline (full)
# NB: every row already goes through our own pre- and post-processing (paper App. baselines), so
# "TabPFN as published" = published weights in context + our encoding of the table + the floor fix.
PROXY_SKILL = {
    "Wellcome Monitor\n(UNICEF)": (0.0944, 0.0952, 0.0956),
    "Afrobarometer\n(World Bank)": (0.1233, 0.1271, 0.1282),
    "Arab Barometer\n(UNHCR)": (0.1167, 0.1205, 0.1217),
}
SHARE_OFF_THE_SHELF = "96–99%"   # TabPFN as published / full pipeline

# ── Slide "Semantic priors add nothing": WGM (UNICEF's twin), log 2026-10-27 H34 ──
# n = Train respondents the model learns from (nested subsamples, fixed Test);
# base = skill of TabPFN in context (data only);
# oracle = skill added by the TRUE answer shares of each country x gender x age cell, linear-pooled with
#          TabPFN (one weight, fitted on half the test people, scored on the other half)
#          Optimistic (shares from the whole file, test people included, leave-one-out) but not a proof of
#          an upper bound: it covers group-level priors only, combined with a single weight.
# claude = skill added by a country table written by Claude Opus 5.5 from its own knowledge
#          (log 2026-10-08 D5; a real semantic prior).
WGM_CURVE = dict(
    n=[125, 251, 502, 1003, 2006, 4014, 8028],
    base=[0.01434, 0.03305, 0.04723, 0.05948, 0.06719, 0.07337, 0.07831],
    oracle=[0.037062, 0.021453, 0.012312, 0.005084, 0.002396, 0.000835, 0.000222],
    claude=[0.004475, 0.001782, 0.000662, 0.000240, 0.000097, 0.000031, 0.000025],
)
UNICEF_N = 16_373                 # UNICEF final-phase Train + Dev respondents
SEMANTIC_WORTH = "16–45 respondents"   # best LLM / Claude prior, per country (paper §1)
ORACLE_AT_FULL = 0.0002           # oracle group prior (true country x gender x age shares) at full size (WGM)

# ── Slide "Results" (paper App. baselines, Table "Simple baselines"; leaderboard) ──
# development board: what the skip rules on shown facts give alone (crowd marginal + rules), and our skill;
# test board (final, 2 decimals). UNHCR: rules baseline not uploaded (its gates hang on hidden answers).
RESULTS = [
    dict(name="UNICEF", rules=0.2551, dev=0.3499, test=0.34, won=True),
    dict(name="World Bank", rules=0.1434, dev=0.2486, test=0.24, won=False),
    dict(name="UNHCR", rules=None, dev=0.8843, test=0.88, won=False),
]

# ── Takeaways ───────────────────────────────────────────────────────────────
TAKEAWAYS = [
    # (sentence with its line breaks, grey footnote or None); the last one is the outlook ("next")
    ("In distribution, with enough data,\nstructural priors are all you need.", "(semantic priors are negligible)"),
    ("Validate robustly.", None),
    ("Validate downstream:\nefficiency gains in prediction-powered causal inference.", None),
]
X_HANDLE = "x.com/riccardocadeii"
# Motivation slide: Riccardo's papers (venues as he gave them)
REFS = dict(
    methodological=[
        ("Cadei et al.", "Smoke and Mirrors in Causal Downstream Tasks", "NeurIPS 2024"),
        ("Cadei et al.", "Prediction-Powered Causal Inferences", "NeurIPS 2025"),
        ("Yao et al.", "The Third Pillar of Causal Analysis? A Measurement Perspective on Causal Representations", "NeurIPS 2025"),
    ],
    applied=[
        ("Cadei et al.", "From Tokens to Policy: Causal and Interpretable Heterogeneous Treatment Effects Identification", "under review"),
    ],
    applied_note="+ ongoing collaboration with",   # followed by the UNICEF logo (UNICEF Innocenti)
)
REPO_URL = "https://github.com/riccardocadei/SimulacraBench"
