"""LumenIndex Employment Q&A Agent — a grounded, tool-calling agent.

Design (the safe opposite of a text-to-SQL agent):
- Tools are deterministic functions over a local CSV. No SQL, no live
  database, nothing to inject into and nothing to drop.
- The router maps a natural-language question to one tool call; the answer
  is built only from numbers the tool returned, and cites them.
- Observed values are never faked: a missing indicator is reported as a
  gap. Scores follow the dashboard exactly (median-imputed components,
  MinMax 0-100, fixed weights), and say so when a component was imputed.
- Out-of-scope questions are refused with the dataset's scope, never
  answered from general knowledge.

Run headless:  python3 agent.py "Which countries have youth unemployment above 25%?"
Run the UI:    streamlit run agent_app.py
"""

import os
import re
import sys

import numpy as np
import pandas as pd

from forecast import backtest_mae, early_warnings, forecast_score_series

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "employment_wdi_17_countries.csv")

INDICATORS = [
    "lfp_total", "unemployment_total", "lfp_female", "unemployment_youth",
    "employment_agriculture", "vulnerable_employment", "wage_salaried_workers",
]
HIGHER = ["lfp_total", "lfp_female", "employment_agriculture", "wage_salaried_workers"]
WEIGHTS = {
    "lfp_total": 0.20, "unemployment_total": 0.20, "lfp_female": 0.15,
    "unemployment_youth": 0.15, "employment_agriculture": 0.10,
    "vulnerable_employment": 0.10, "wage_salaried_workers": 0.10,
}
LABELS = {
    "lfp_total": "Labour force participation",
    "lfp_female": "Female labour force participation",
    "unemployment_total": "Unemployment rate",
    "unemployment_youth": "Youth unemployment (15-24)",
    "employment_agriculture": "Employment in agriculture",
    "vulnerable_employment": "Vulnerable (informal) employment",
    "wage_salaried_workers": "Wage & salaried workers",
}
# Keyword -> indicator, checked in order (youth before general unemployment).
INDICATOR_KEYWORDS = [
    ("youth", "unemployment_youth"),
    ("female", "lfp_female"),
    ("women", "lfp_female"),
    ("informal", "vulnerable_employment"),
    ("vulnerable", "vulnerable_employment"),
    ("agriculture", "employment_agriculture"),
    ("farm", "employment_agriculture"),
    ("wage", "wage_salaried_workers"),
    ("salaried", "wage_salaried_workers"),
    ("unemployment", "unemployment_total"),
    ("jobless", "unemployment_total"),
    ("participation", "lfp_total"),
    ("labour force", "lfp_total"),
    ("labor force", "lfp_total"),
]

EXAMPLES = [
    "Which countries have youth unemployment above 25%?",
    "What is Peru's employment score?",
    "Compare Peru and Paraguay",
    "Why is Costa Rica's score falling?",
    "What's the forecast for Brazil?",
    "Which countries are at risk?",
    "How is the score calculated?",
]


# ── DATA (scored exactly like the dashboard) ──────────────────────────────────
def load_scored():
    raw = pd.read_csv(DATA_PATH)
    df = raw.pivot_table(index=["country", "year"], columns="indicator", values="value").reset_index()
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import MinMaxScaler

    imputed = SimpleImputer(strategy="median").fit_transform(df[INDICATORS])
    for i, col in enumerate(INDICATORS):
        df[col + "_imp"] = imputed[:, i]
    scaler = MinMaxScaler(feature_range=(0, 100))
    for col in INDICATORS:
        norm = scaler.fit_transform(df[[col + "_imp"]])
        df[col + "_norm"] = norm if col in HIGHER else 100 - norm
    df["employment_score"] = sum(df[c + "_norm"] * WEIGHTS[c] for c in INDICATORS)
    df["tier"] = df["employment_score"].apply(
        lambda s: "High" if s >= 60 else ("Medium" if s >= 35 else "Low")
    )
    return df


DF = load_scored()
COUNTRIES = sorted(DF["country"].unique().tolist())
MIN_YEAR, MAX_YEAR = int(DF["year"].min()), int(DF["year"].max())


def _row(country, year=None):
    g = DF[DF["country"] == country].sort_values("year")
    if year is not None:
        r = g[g["year"] == year]
        return None if r.empty else r.iloc[0]
    return g.iloc[-1]


def _imputed_note(row):
    missing = [LABELS[c] for c in INDICATORS if pd.isna(row[c])]
    if not missing:
        return ""
    return (
        f" Note: {', '.join(missing)} missing for {int(row['year'])} — "
        "median-imputed for scoring, as in the dashboard; the gap stays visible in the observed data."
    )


def _rank(country, year):
    snap = DF[DF["year"] == year].sort_values("employment_score", ascending=False).reset_index(drop=True)
    hit = snap[snap["country"] == country]
    return None if hit.empty else int(hit.index[0]) + 1


# ── TOOLS (deterministic; each returns answer text + the numbers used) ───────
def tool_ranking(n=5, bottom=False, year=None):
    year = year or MAX_YEAR
    snap = DF[DF["year"] == year].sort_values(
        "employment_score", ascending=bottom
    ).head(n)
    lines = [
        f"{i+1}. **{r.country}** — {r.employment_score:.1f} ({r.tier})"
        for i, r in enumerate(snap.itertuples())
    ]
    which = "Bottom" if bottom else "Top"
    text = f"{which} {len(snap)} countries by Employment Score in {year}:\n" + "\n".join(lines)
    chart = {"type": "bar", "title": f"Employment Score, {year}",
             "data": {r.country: round(float(r.employment_score), 1) for r in snap.itertuples()}}
    return text, {"year": year, "countries": snap["country"].tolist(),
                  "scores": [round(s, 1) for s in snap["employment_score"]]}, chart


def tool_country_score(country, year=None):
    row = _row(country, year)
    if row is None:
        return f"No data row for {country} in {year}.", {}
    rank = _rank(country, int(row["year"]))
    text = (
        f"**{country}** scored **{row['employment_score']:.1f}** ({row['tier']} tier) "
        f"in {int(row['year'])}, ranked {rank} of {len(COUNTRIES)}."
        + _imputed_note(row)
    )
    return text, {"country": country, "year": int(row["year"]),
                  "score": round(float(row["employment_score"]), 1), "rank": rank}


def tool_country_summary(country):
    row = _row(country)
    rank = _rank(country, int(row["year"]))
    lines = [f"**{country}** — Employment Score **{row['employment_score']:.1f}** "
             f"({row['tier']}), ranked {rank} of {len(COUNTRIES)} in {int(row['year'])}."]
    for col in INDICATORS:
        val = row[col]
        lines.append(
            f"- {LABELS[col]}: " + ("no observed data (gap)" if pd.isna(val) else f"{val:.1f}%")
        )
    warn = early_warnings(DF[DF["country"] == country])
    if not warn.empty:
        lines.append("Early warnings: " + "; ".join(warn["risk"].tolist()) + ".")
    return "\n".join(lines) + _imputed_note(row), {"country": country,
                                                    "score": round(float(row["employment_score"]), 1)}


def tool_indicator(country, indicator, year=None):
    g = DF[DF["country"] == country].sort_values("year")
    if year is not None:
        row = _row(country, year)
        if row is None or pd.isna(row[indicator]):
            return (f"No observed {LABELS[indicator].lower()} value for {country} in {year} — "
                    "that's a gap in the World Bank data, not a zero."), {}
        return (f"{LABELS[indicator]} in **{country}** was **{row[indicator]:.1f}%** in {year}.",
                {"country": country, "indicator": indicator, "year": year,
                 "value": round(float(row[indicator]), 1)})
    obs = g.dropna(subset=[indicator])
    if obs.empty:
        return f"No observed {LABELS[indicator].lower()} data for {country} at all.", {}
    last = obs.iloc[-1]
    return (f"Latest observed {LABELS[indicator].lower()} in **{country}**: "
            f"**{last[indicator]:.1f}%** in {int(last['year'])}.",
            {"country": country, "indicator": indicator,
             "year": int(last["year"]), "value": round(float(last[indicator]), 1)})


def tool_indicator_filter(indicator, op, threshold):
    rows = []
    for country in COUNTRIES:
        obs = DF[DF["country"] == country].dropna(subset=[indicator]).sort_values("year")
        if obs.empty:
            continue
        last = obs.iloc[-1]
        if (op == "above" and last[indicator] > threshold) or \
           (op == "below" and last[indicator] < threshold):
            rows.append((country, float(last[indicator]), int(last["year"])))
    rows.sort(key=lambda r: -r[1] if op == "above" else r[1])
    if not rows:
        return f"No country has {LABELS[indicator].lower()} {op} {threshold}% in its latest observed year.", {}
    lines = [f"- **{c}** — {v:.1f}% ({y})" for c, v, y in rows]
    text = (f"Countries with {LABELS[indicator].lower()} {op} {threshold}% "
            f"(latest observed year each):\n" + "\n".join(lines))
    chart = {"type": "bar", "title": f"{LABELS[indicator]} (%)",
             "data": {c: round(v, 1) for c, v, _ in rows}}
    return text, {"indicator": indicator, "op": op, "threshold": threshold,
                  "matches": [c for c, _, _ in rows]}, chart


def tool_compare(c1, c2):
    r1, r2 = _row(c1), _row(c2)
    lines = [
        f"**{c1}** {r1['employment_score']:.1f} ({r1['tier']}, rank {_rank(c1, int(r1['year']))}) "
        f"vs **{c2}** {r2['employment_score']:.1f} ({r2['tier']}, rank {_rank(c2, int(r2['year']))}) "
        f"in {int(r1['year'])}.",
        "",
        "| Indicator | " + c1 + " | " + c2 + " |",
        "|---|---|---|",
    ]
    for col in INDICATORS:
        v1 = "gap" if pd.isna(r1[col]) else f"{r1[col]:.1f}%"
        v2 = "gap" if pd.isna(r2[col]) else f"{r2[col]:.1f}%"
        lines.append(f"| {LABELS[col]} | {v1} | {v2} |")
    chart = {"type": "grouped_bar", "title": f"Indicators compared ({int(r1['year'])}, %)",
             "data": {LABELS[c]: {c1: (None if pd.isna(r1[c]) else round(float(r1[c]), 1)),
                                  c2: (None if pd.isna(r2[c]) else round(float(r2[c]), 1))}
                      for c in INDICATORS}}
    return "\n".join(lines), {"countries": [c1, c2],
                              "scores": [round(float(r1["employment_score"]), 1),
                                         round(float(r2["employment_score"]), 1)]}, chart


def tool_explain(country):
    g = DF[DF["country"] == country].sort_values("year")
    last, five = g.iloc[-1], g.iloc[-6] if len(g) >= 6 else g.iloc[0]
    delta = last["employment_score"] - five["employment_score"]
    direction = "risen" if delta > 0 else "fallen"
    weakest = sorted(INDICATORS, key=lambda c: last[c + "_norm"])[:2]
    strongest = sorted(INDICATORS, key=lambda c: -last[c + "_norm"])[:2]
    lines = [
        f"**{country}** has {direction} {abs(delta):.1f} points over the last five years "
        f"({five['employment_score']:.1f} in {int(five['year'])} → "
        f"{last['employment_score']:.1f} in {int(last['year'])}, {last['tier']} tier).",
        "Weakest components now: " + ", ".join(
            f"{LABELS[c].lower()} ({last[c]:.1f}%)" if not pd.isna(last[c]) else f"{LABELS[c].lower()} (gap)"
            for c in weakest) + ".",
        "Strongest components now: " + ", ".join(
            f"{LABELS[c].lower()} ({last[c]:.1f}%)" if not pd.isna(last[c]) else f"{LABELS[c].lower()} (gap)"
            for c in strongest) + ".",
    ]
    warn = early_warnings(DF[DF["country"] == country])
    if not warn.empty:
        lines.append("Active early warnings: " + "; ".join(
            f"{r.risk} ({r.trigger})" for r in warn.itertuples()) + ".")
    return "\n".join(lines) + _imputed_note(last), {"country": country,
                                                     "delta_5y": round(float(delta), 1)}


def tool_forecast(country):
    g = DF[DF["country"] == country].sort_values("year").dropna(subset=["employment_score"])
    fc = forecast_score_series(g["year"].tolist(), g["employment_score"].tolist())
    if fc is None:
        return f"Not enough history to forecast {country}.", {}
    mae, _ = backtest_mae(DF)
    lines = [f"Holt trend forecast for **{country}** (score, with ±1.96σ band):"]
    lines += [f"- {int(r.year)}: **{r.forecast:.1f}** (band {r.lower:.1f}–{r.upper:.1f})"
              for r in fc.itertuples()]
    if mae is not None:
        lines.append(f"Backtest check: same method fitted to 2015 and tested on 2016–2020 "
                     f"missed by {mae:.1f} points on average — treat this as a trend signal, "
                     "not a precise prediction.")
    chart = {"type": "line", "title": f"{country} Employment Score forecast",
             "data": {str(int(r.year)): {"forecast": round(float(r.forecast), 1),
                                         "upper band": round(float(r.upper), 1),
                                         "lower band": round(float(r.lower), 1)}
                      for r in fc.itertuples()}}
    return "\n".join(lines), {"country": country,
                              "forecast": [round(f, 1) for f in fc["forecast"]],
                              "backtest_mae": None if mae is None else round(mae, 1)}, chart


def tool_warnings(country=None):
    warn = early_warnings(DF[DF["country"] == country] if country else DF)
    if warn.empty:
        scope = country or "the 17 countries"
        return f"No early-warning triggers are active for {scope}.", {}
    lines = [f"{len(warn)} active early warning(s)"
             + (f" for {country}" if country else " across the 17 countries") + ":"]
    lines += [f"- **{r.country}** — {r.risk}: {r.trigger}. Suggested: {r.suggested_measure}"
              for r in warn.itertuples()]
    return "\n".join(lines), {"warning_count": len(warn),
                              "risks": warn["risk"].value_counts().to_dict()}


def tool_methodology():
    lines = ["The Employment Score (0–100) combines 7 World Bank indicators with fixed weights:"]
    lines += [f"- {LABELS[c]} — {int(WEIGHTS[c]*100)}%"
              + (" (lower is better, inverted)" if c not in HIGHER else "")
              for c in INDICATORS]
    lines.append("Each indicator is min-max normalised to 0–100 across the dataset. "
                 "Tiers: High ≥ 60, Medium 35–60, Low < 35 — a fixed rule, no ML model. "
                 "Missing values are median-imputed only to compute the score; "
                 "observed values and gaps are always shown as they are.")
    return "\n".join(lines), {"weights": WEIGHTS}


TOOLS = {
    "ranking": ("Top/bottom countries by Employment Score", tool_ranking),
    "country_score": ("One country's score, tier and rank", tool_country_score),
    "country_summary": ("Score plus all 7 indicator values and warnings", tool_country_summary),
    "indicator_value": ("One indicator's observed value for a country", tool_indicator),
    "indicator_filter": ("Countries above/below an indicator threshold", tool_indicator_filter),
    "compare": ("Two countries side by side", tool_compare),
    "explain": ("Why a country's score is rising or falling", tool_explain),
    "forecast": ("3-year Holt trend forecast with backtest error", tool_forecast),
    "warnings": ("Rule-based early warnings with suggested measures", tool_warnings),
    "methodology": ("How the score is calculated", tool_methodology),
}


# ── ROUTER (question -> one tool call) ────────────────────────────────────────
def _extract_countries(q):
    found = []
    for country in sorted(COUNTRIES, key=len, reverse=True):
        m = re.search(r"\b" + re.escape(country) + r"\b", q, re.IGNORECASE)
        if m:
            found.append((m.start(), country))
    return [c for _, c in sorted(found)]  # order of mention in the question


def _extract_indicator(q):
    low = q.lower()
    for keyword, indicator in INDICATOR_KEYWORDS:
        if keyword in low:
            return indicator
    return None


def _refuse():
    return ("I can only answer from the LumenIndex Employment dataset — 17 Latin American "
            f"countries, {MIN_YEAR}–{MAX_YEAR}, 7 employment indicators. I don't answer from "
            "general knowledge. Try one of these:\n"
            + "\n".join(f"- {e}" for e in EXAMPLES))


def answer(question):
    """Route a question to one tool and return {text, tool, args, numbers}."""
    q = question.strip()
    low = q.lower()
    countries = _extract_countries(q)
    indicator = _extract_indicator(q)
    year_match = re.search(r"\b(19\d\d|20\d\d)\b", q)
    year = int(year_match.group(1)) if year_match else None

    def done(tool, args, result):
        text, numbers = result[0], result[1]
        chart = result[2] if len(result) > 2 else None
        return {"text": text, "tool": tool, "args": args, "numbers": numbers, "chart": chart}

    if re.search(r"\b(hi|hello|hey)\b", low) and len(low.split()) <= 3:
        return {"text": "Hi! I answer questions from the LumenIndex Employment dataset "
                        f"({len(COUNTRIES)} countries, {MIN_YEAR}–{MAX_YEAR}). Try:\n"
                        + "\n".join(f"- {e}" for e in EXAMPLES),
                "tool": None, "args": {}, "numbers": {}, "chart": None}
    if any(k in low for k in ["what can you do", "help", "capabilities"]):
        return {"text": "I can answer these kinds of questions:\n"
                        + "\n".join(f"- {e}" for e in EXAMPLES),
                "tool": None, "args": {}, "numbers": {}, "chart": None}
    if any(k in low for k in ["how is the score", "how is it calculated", "methodology",
                              "weights", "tiers", "calculated"]):
        return done("methodology", {}, tool_methodology())
    if any(k in low for k in ["forecast", "predict", "future", "next year"]) or \
            (year and year > MAX_YEAR and countries):
        if countries:
            return done("forecast", {"country": countries[0]}, tool_forecast(countries[0]))
        return {"text": "Which country's forecast do you want? For example: "
                        "\"What's the forecast for Brazil?\"",
                "tool": None, "args": {}, "numbers": {}, "chart": None}
    if any(k in low for k in ["risk", "warning", "at risk", "prevent", "early warning"]):
        country = countries[0] if countries else None
        return done("warnings", {"country": country}, tool_warnings(country))
    if len(countries) >= 2 or "compare" in low or " vs " in low:
        if len(countries) >= 2:
            return done("compare", {"countries": countries[:2]},
                        tool_compare(countries[0], countries[1]))
        return {"text": "Name two countries to compare, e.g. \"Compare Peru and Paraguay\".",
                "tool": None, "args": {}, "numbers": {}, "chart": None}
    if countries and any(k in low for k in ["why", "falling", "rising", "declin",
                                            "improving", "dropped", "explain"]):
        return done("explain", {"country": countries[0]}, tool_explain(countries[0]))
    thresh = re.search(r"(above|over|more than|greater than|below|under|less than)\s+(\d+(?:\.\d+)?)\s*%?", low)
    if indicator and thresh and not countries:
        op = "above" if thresh.group(1) in ("above", "over", "more than", "greater than") else "below"
        value = float(thresh.group(2))
        return done("indicator_filter",
                    {"indicator": indicator, "op": op, "threshold": value},
                    tool_indicator_filter(indicator, op, value))
    if any(k in low for k in ["top", "bottom", "rank", "best", "worst",
                              "highest", "lowest", "which country", "which countries"]):
        n_match = re.search(r"\b(top|bottom)\s+(\d+)\b", low)
        n = int(n_match.group(2)) if n_match else 5
        bottom = any(k in low for k in ["bottom", "worst", "lowest"])
        use_year = year if year and MIN_YEAR <= year <= MAX_YEAR else None
        return done("ranking", {"n": n, "bottom": bottom, "year": use_year},
                    tool_ranking(n=n, bottom=bottom, year=use_year))
    if countries and indicator:
        use_year = year if year and MIN_YEAR <= year <= MAX_YEAR else None
        return done("indicator_value",
                    {"country": countries[0], "indicator": indicator, "year": use_year},
                    tool_indicator(countries[0], indicator, use_year))
    if countries and "score" in low:
        use_year = year if year and MIN_YEAR <= year <= MAX_YEAR else None
        return done("country_score", {"country": countries[0], "year": use_year},
                    tool_country_score(countries[0], use_year))
    if countries:
        return done("country_summary", {"country": countries[0]},
                    tool_country_summary(countries[0]))
    if indicator:
        return {"text": f"Which country? For example: \"What is {LABELS[indicator].lower()} "
                        "in Brazil?\" Or ask across all countries: "
                        f"\"Which countries have {LABELS[indicator].lower()} above 25%?\"",
                "tool": None, "args": {}, "numbers": {}, "chart": None}
    return {"text": _refuse(), "tool": None, "args": {}, "numbers": {}, "chart": None}


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "Which countries have youth unemployment above 25%?"
    result = answer(question)
    print(result["text"])
    if result["tool"]:
        print(f"\n[tool: {result['tool']}  args: {result['args']}]")
