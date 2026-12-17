"""Optional LLM router for the LumenIndex Employment Agent.

The LLM's only job is to pick which of the 10 deterministic tools to call
and with what arguments. It never produces a number: tool arguments are
validated against allowlists (country, indicator, year, threshold) before
execution, and the answer is built from the tool's returned values exactly
as in the deterministic router.

Activation: set GEMINI_API_KEY or OPENAI_API_KEY in the environment
(or Streamlit secrets when deployed). With no key — or on any API error
or invalid tool call — the agent falls back to the deterministic router,
so the app never breaks.

Get a free Gemini key: https://aistudio.google.com/apikey
"""

import json
import os
import urllib.request

from agent import COUNTRIES, INDICATORS, LABELS, MAX_YEAR, MIN_YEAR, TOOLS, _refuse
from agent import answer as deterministic_answer

# ── TOOL SCHEMAS (what the LLM sees) ──────────────────────────────────────────
_COUNTRY = {"type": "string", "enum": COUNTRIES, "description": "Country name"}
_INDICATOR = {"type": "string", "enum": INDICATORS,
              "description": "Indicator key: " + ", ".join(
                  f"{k}={v}" for k, v in LABELS.items())}
_YEAR = {"type": "integer", "description": f"Year between {MIN_YEAR} and {MAX_YEAR}"}

TOOL_SCHEMAS = {
    "ranking": {"properties": {
        "n": {"type": "integer", "description": "How many countries (default 5)"},
        "bottom": {"type": "boolean", "description": "True for lowest-ranked"},
        "year": _YEAR}, "required": []},
    "country_score": {"properties": {"country": _COUNTRY, "year": _YEAR},
                      "required": ["country"]},
    "country_summary": {"properties": {"country": _COUNTRY}, "required": ["country"]},
    "indicator_value": {"properties": {"country": _COUNTRY, "indicator": _INDICATOR,
                                       "year": _YEAR},
                        "required": ["country", "indicator"]},
    "indicator_filter": {"properties": {
        "indicator": _INDICATOR,
        "op": {"type": "string", "enum": ["above", "below"]},
        "threshold": {"type": "number", "description": "Percentage threshold"}},
        "required": ["indicator", "op", "threshold"]},
    "compare": {"properties": {"c1": _COUNTRY, "c2": _COUNTRY}, "required": ["c1", "c2"]},
    "explain": {"properties": {"country": _COUNTRY}, "required": ["country"]},
    "forecast": {"properties": {"country": _COUNTRY}, "required": ["country"]},
    "warnings": {"properties": {"country": _COUNTRY},
                 "required": []},  # omit country for all 17
    "methodology": {"properties": {}, "required": []},
}

SYSTEM_PROMPT = (
    "You route questions about Latin American employment data to exactly one tool. "
    f"The dataset covers 17 countries ({', '.join(COUNTRIES)}), {MIN_YEAR}-{MAX_YEAR}, "
    "7 employment indicators. Call exactly one function with the right arguments. "
    "If the question is outside this dataset, call no function and reply with exactly: "
    "OUT_OF_SCOPE. Never answer the question yourself and never invent numbers."
)


def active_provider():
    if os.environ.get("GEMINI_API_KEY"):
        return "gemini"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    return None


# ── ARGUMENT VALIDATION (the guardrail between LLM and tools) ────────────────
def _canon_country(value):
    if not isinstance(value, str):
        return None
    for c in COUNTRIES:
        if c.lower() == value.strip().lower():
            return c
    return None


def validate_args(tool, args):
    """Return cleaned args, or None if anything is outside the allowlists."""
    if tool not in TOOLS or not isinstance(args, dict):
        return None
    clean = {}
    for key, value in args.items():
        if key in ("country", "c1", "c2"):
            canon = _canon_country(value)
            if canon is None:
                return None
            clean[key] = canon
        elif key == "indicator":
            if value not in INDICATORS:
                return None
            clean[key] = value
        elif key == "year":
            if not isinstance(value, (int, float)) or not (MIN_YEAR <= int(value) <= MAX_YEAR + 3):
                return None
            clean[key] = int(value)
        elif key == "n":
            if not isinstance(value, (int, float)) or not (1 <= int(value) <= len(COUNTRIES)):
                return None
            clean[key] = int(value)
        elif key == "bottom":
            clean[key] = bool(value)
        elif key == "op":
            if value not in ("above", "below"):
                return None
            clean[key] = value
        elif key == "threshold":
            if not isinstance(value, (int, float)) or not (0 <= value <= 100):
                return None
            clean[key] = float(value)
        else:
            return None  # unknown argument name
    for required in TOOL_SCHEMAS[tool]["required"]:
        if required not in clean:
            return None
    return clean


def _dispatch(tool, args):
    """Execute a validated tool call; returns the standard answer dict."""
    fn = TOOLS[tool][1]
    if tool == "compare":
        result = fn(args["c1"], args["c2"])
    elif tool == "warnings":
        result = fn(args.get("country"))
    elif tool == "methodology":
        result = fn()
    elif tool == "ranking":
        result = fn(n=args.get("n", 5), bottom=args.get("bottom", False),
                    year=args.get("year"))
    elif tool == "country_score":
        result = fn(args["country"], args.get("year"))
    elif tool == "indicator_value":
        result = fn(args["country"], args["indicator"], args.get("year"))
    elif tool == "indicator_filter":
        result = fn(args["indicator"], args["op"], args["threshold"])
    else:  # country_summary, explain, forecast
        result = fn(args["country"])
    text, numbers = result[0], result[1]
    chart = result[2] if len(result) > 2 else None
    return {"text": text, "tool": tool, "args": args, "numbers": numbers, "chart": chart}


# ── PROVIDER CALLS (stdlib HTTP, no new dependencies) ────────────────────────
def _post_json(url, payload, headers):
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_gemini(question):
    declarations = [
        {"name": name, "description": TOOLS[name][0],
         "parameters": {"type": "object", **TOOL_SCHEMAS[name]}}
        for name in TOOLS
    ]
    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "tools": [{"functionDeclarations": declarations}],
        "tool_config": {"function_calling_config": {"mode": "AUTO"}},
    }
    url = ("https://generativelanguage.googleapis.com/v1beta/models/"
           "gemini-2.0-flash:generateContent")
    data = _post_json(url, payload, {"x-goog-api-key": os.environ["GEMINI_API_KEY"]})
    parts = data["candidates"][0]["content"]["parts"]
    for part in parts:
        if "functionCall" in part:
            call = part["functionCall"]
            return call["name"], call.get("args", {})
        if "OUT_OF_SCOPE" in part.get("text", ""):
            return "OUT_OF_SCOPE", {}
    return None, {}


def _call_openai(question):
    tools = [
        {"type": "function",
         "function": {"name": name, "description": TOOLS[name][0],
                      "parameters": {"type": "object", **TOOL_SCHEMAS[name]}}}
        for name in TOOLS
    ]
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": question}],
        "tools": tools,
        "tool_choice": "auto",
    }
    data = _post_json("https://api.openai.com/v1/chat/completions", payload,
                      {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    message = data["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if calls:
        fn = calls[0]["function"]
        return fn["name"], json.loads(fn.get("arguments") or "{}")
    if "OUT_OF_SCOPE" in (message.get("content") or ""):
        return "OUT_OF_SCOPE", {}
    return None, {}


# ── PUBLIC ENTRY POINT ────────────────────────────────────────────────────────
def answer_with_llm(question):
    """LLM-routed answer, or None to fall back to the deterministic router."""
    provider = active_provider()
    if provider is None:
        return None
    try:
        tool, args = _call_gemini(question) if provider == "gemini" else _call_openai(question)
    except Exception:
        return None  # API/network error -> deterministic fallback
    if tool == "OUT_OF_SCOPE":
        return {"text": _refuse(), "tool": None, "args": {}, "numbers": {}, "chart": None}
    clean = validate_args(tool, args) if tool else None
    if clean is None:
        return None  # invalid tool call -> deterministic fallback
    result = _dispatch(tool, clean)
    result["router"] = f"llm ({provider})"
    return result


def answer_smart(question):
    """LLM router when a key is configured, deterministic router otherwise."""
    result = answer_with_llm(question)
    if result is not None:
        return result
    result = deterministic_answer(question)
    result["router"] = "deterministic"
    return result


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "Which countries have youth unemployment above 25%?"
    print(f"[provider: {active_provider() or 'none — deterministic fallback'}]")
    r = answer_smart(q)
    print(r["text"])
    print(f"\n[router: {r['router']}  tool: {r['tool']}  args: {r['args']}]")
