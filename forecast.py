"""Forecasting and early-warning helpers for LumenIndex Employment & Livelihoods.

Everything here is deliberately transparent, so the dashboard can show its
workings instead of hiding behind a black-box model:

- Forecast: Holt's linear-trend exponential smoothing on the Employment Score,
  with a +/-1.96 * residual-std band. No ML model is trained.
- Backtest: train on data up to a cutoff year, forecast the following years,
  and report the mean absolute error against what actually happened.
- Early warnings: deterministic rules on observed values and the score.
  Each warning maps to a suggested preventive measure (decision support for
  the Foundation, not a prescription).
"""

import numpy as np
import pandas as pd

FORECAST_HORIZON = 3
BACKTEST_CUTOFF = 2015
BACKTEST_HORIZON = 5

PLAYBOOK = {
    "Youth jobs at risk": (
        "Vocational training and apprenticeships; first-job hiring incentives; "
        "career guidance in schools."
    ),
    "Informalisation risk": (
        "Formalisation support for small firms; simplified business registration; "
        "extend social protection coverage."
    ),
    "Women leaving the workforce": (
        "Childcare support; safe transport; flexible-work incentives for employers."
    ),
    "Backsliding": (
        "Review which indicator is driving the fall and prioritise the weakest "
        "component in the next programme cycle."
    ),
}


def holt_forecast(values, horizon=FORECAST_HORIZON, alpha=0.3, beta=0.1):
    """Holt's linear trend smoothing.

    `values` is an ordered 1-D series (oldest first, NaNs dropped).
    Returns (forecast_list, resid_std) or (None, None) if too short.
    """
    y = np.asarray(values, dtype=float)
    y = y[~np.isnan(y)]
    if len(y) < 3:
        return None, None
    level, trend = y[0], y[1] - y[0]
    fitted = []
    for val in y:
        prev_level = level
        level = alpha * val + (1 - alpha) * (level + trend)
        trend = beta * (level - prev_level) + (1 - beta) * trend
        fitted.append(level)
    resid = y - np.asarray(fitted)
    resid_std = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
    forecast = [level + (i + 1) * trend for i in range(horizon)]
    return forecast, resid_std


def forecast_score_series(years, scores, horizon=FORECAST_HORIZON):
    """Forecast a country's Employment Score series.

    Returns a DataFrame with year, forecast, lower, upper (band clipped to 0-100),
    or None if the series is too short.
    """
    fc, resid_std = holt_forecast(scores, horizon=horizon)
    if fc is None:
        return None
    last_year = int(max(years))
    rows = []
    for i, f in enumerate(fc):
        band = 1.96 * resid_std
        rows.append(
            {
                "year": last_year + 1 + i,
                "forecast": float(np.clip(f, 0, 100)),
                "lower": float(np.clip(f - band, 0, 100)),
                "upper": float(np.clip(f + band, 0, 100)),
            }
        )
    return pd.DataFrame(rows)


def backtest_mae(df, cutoff=BACKTEST_CUTOFF, horizon=BACKTEST_HORIZON):
    """Time-based backtest of the Holt forecast on the Employment Score.

    For each country: fit on years <= cutoff, forecast the next `horizon`
    years, compare with actuals. Returns (overall_mae, per_country_df).
    """
    errors = []
    per_country = []
    for country, g in df.sort_values("year").groupby("country"):
        g = g.dropna(subset=["employment_score"])
        train = g[g["year"] <= cutoff]["employment_score"].tolist()
        test = g[(g["year"] > cutoff) & (g["year"] <= cutoff + horizon)]
        if len(train) < 3 or test.empty:
            continue
        fc, _ = holt_forecast(train, horizon=len(test))
        if fc is None:
            continue
        actual = test["employment_score"].tolist()
        mae = float(np.mean(np.abs(np.asarray(fc) - np.asarray(actual))))
        errors.extend(np.abs(np.asarray(fc) - np.asarray(actual)).tolist())
        per_country.append({"country": country, "backtest_mae": round(mae, 2)})
    if not errors:
        return None, pd.DataFrame(columns=["country", "backtest_mae"])
    return float(np.mean(errors)), pd.DataFrame(per_country).sort_values("backtest_mae")


def _rising(vals):
    """True if the last 4 observed values rise in each of the last 3 steps."""
    v = [x for x in vals if not pd.isna(x)]
    return len(v) >= 4 and v[-1] > v[-2] > v[-3] > v[-4]


def _falling(vals):
    v = [x for x in vals if not pd.isna(x)]
    return len(v) >= 4 and v[-1] < v[-2] < v[-3] < v[-4]


def early_warnings(df):
    """Rule-based early warnings per country, from observed values and the score.

    Returns a DataFrame: country, risk, trigger, suggested_measure.
    """
    rows = []
    for country, g in df.sort_values("year").groupby("country"):
        latest = g.iloc[-1]

        youth = g["unemployment_youth"].tolist() if "unemployment_youth" in g else []
        if youth and (latest.get("unemployment_youth", np.nan) > 25 or _rising(youth)):
            rows.append(
                {
                    "country": country,
                    "risk": "Youth jobs at risk",
                    "trigger": f"Youth unemployment {latest.get('unemployment_youth', float('nan')):.1f}%"
                    + (" (above 25%)" if latest.get("unemployment_youth", 0) > 25 else " (rising 3 years in a row)"),
                    "suggested_measure": PLAYBOOK["Youth jobs at risk"],
                }
            )

        vuln = g["vulnerable_employment"].tolist() if "vulnerable_employment" in g else []
        if vuln and _rising(vuln):
            rows.append(
                {
                    "country": country,
                    "risk": "Informalisation risk",
                    "trigger": "Vulnerable employment rising 3 years in a row",
                    "suggested_measure": PLAYBOOK["Informalisation risk"],
                }
            )

        flfp = g["lfp_female"].tolist() if "lfp_female" in g else []
        if flfp and _falling(flfp):
            rows.append(
                {
                    "country": country,
                    "risk": "Women leaving the workforce",
                    "trigger": "Female labour force participation falling 3 years in a row",
                    "suggested_measure": PLAYBOOK["Women leaving the workforce"],
                }
            )

        scores = g.dropna(subset=["employment_score"])["employment_score"].tolist()
        if len(scores) >= 3 and scores[-1] < scores[-2] < scores[-3]:
            rows.append(
                {
                    "country": country,
                    "risk": "Backsliding",
                    "trigger": "Employment Score falling 2 years in a row",
                    "suggested_measure": PLAYBOOK["Backsliding"],
                }
            )

    return pd.DataFrame(rows, columns=["country", "risk", "trigger", "suggested_measure"])
