# 💼 LumenIndex Employment Q&A Agent

A grounded, tool-calling agent that answers natural-language questions about
employment in 17 Latin American countries — from the LumenIndex Employment
dataset (World Bank WDI, 1990–2020), and from nothing else.

> This is a personal demo, kept separate from the Foundation's
> `lumenindex-employment` repo. The lead's final review of LumenIndex cut the
> public AI agent; this demo shows how the same idea is done safely.

## Run it

```bash
pip install -r requirements.txt
streamlit run agent_app.py        # chat UI
python3 agent.py "Which countries have youth unemployment above 25%?"   # headless
```

## How it works

```
question ──► router ──► one deterministic tool ──► answer built from returned numbers
```

- **Tools** (`agent.py`, `TOOLS` registry): ranking, country score, country
  summary, indicator lookup, indicator threshold filter, two-country compare,
  trend explanation, Holt forecast with backtest error, rule-based early
  warnings, methodology.
- **Router:** extracts countries, indicator, year and thresholds from the
  question and picks exactly one tool. No tool, no answer.
- **Scoring matches the dashboard exactly:** median-imputed components,
  MinMax 0–100, fixed weights (participation 20%, unemployment 20%, female
  participation 15%, youth unemployment 15%, agriculture 10%, vulnerable
  employment 10%, wage & salaried 10%), tiers High ≥ 60 / Medium 35–60 / Low < 35.

## Guardrails (the point of the demo)

The previous LumenIndex agent was unpublished because its only guard was a
`startswith("SELECT")` check on a live database connection, and it answered
from general knowledge when it couldn't query. This agent is the opposite:

- **No SQL, no live database.** Tools query a local CSV in Python. There is
  nothing to inject into and nothing to drop.
- **Read-only by construction.** The agent cannot write, change or delete data.
- **Every answer cites its numbers** — the UI shows the tool call and the
  values used under "Tool call & numbers used".
- **Gaps stay gaps.** A missing indicator is reported as missing. Scores say
  when a component was median-imputed, exactly as the dashboard does.
- **Out-of-scope questions are refused** with the dataset's scope and example
  questions — never answered from general knowledge.
- **Forecasts carry their error.** The Holt forecast is shown with its
  backtest MAE (fitted to 2015, tested on 2016–2020), not as a precise prediction.

## Example questions

- Which countries have youth unemployment above 25%?
- What is Peru's employment score?
- Compare Peru and Paraguay
- Why is Costa Rica's score falling?
- What's the forecast for Brazil?
- Which countries are at risk?
- How is the score calculated?

## LLM router (optional)

By default the router is deterministic (keyword + entity matching), so the
demo runs anywhere with no API key. To make it LLM-driven, set one key:

```bash
export GEMINI_API_KEY="..."     # free key: https://aistudio.google.com/apikey
# or
export OPENAI_API_KEY="..."
streamlit run agent_app.py
```

The sidebar shows which router is active, and each answer's
"Tool call & numbers used" section names the router that handled it.

How it stays safe: the LLM only *chooses* one of the 10 tools and its
arguments. Arguments are validated against allowlists (country, indicator,
year, threshold) before execution — a hallucinated country or indicator is
rejected and the deterministic router answers instead. The LLM never
produces a number; every figure still comes from a tool reading the CSV.
Out-of-scope questions are refused. On any API error, the agent falls back
to the deterministic router, so the app never breaks.

When deployed on Streamlit Cloud, put the key in the app's Secrets
(`GEMINI_API_KEY = "..."`) instead of an environment variable.
