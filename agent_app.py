"""Streamlit chat UI for the LumenIndex Employment Q&A Agent.

Run:  streamlit run agent_app.py
"""

import pandas as pd
import streamlit as st

from agent import COUNTRIES, DF, EXAMPLES, MAX_YEAR, MIN_YEAR, TOOLS
from llm_router import active_provider, answer_smart
from forecast import early_warnings

st.set_page_config(page_title="LumenIndex Employment Agent", page_icon="💼", layout="wide")

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(180deg, #eef2ff 0%, #f8fafc 220px, #ffffff 100%); }
    .block-container { max-width: 880px; padding-top: 1.2rem; }
    .hero {
        background: linear-gradient(120deg, #1e3a8a 0%, #0f766e 100%);
        border-radius: 18px; padding: 26px 30px; color: #ffffff;
        box-shadow: 0 10px 30px rgba(30, 58, 138, 0.25); margin-bottom: 18px;
    }
    .hero h1 { margin: 0; font-size: 1.9rem; color: #ffffff; }
    .hero p { margin: 6px 0 0 0; color: #dbeafe; font-size: 0.98rem; }
    .kpi-row { display: flex; gap: 12px; margin-bottom: 18px; flex-wrap: wrap; }
    .kpi {
        flex: 1 1 150px; background: #ffffff; border: 1px solid #e2e8f0;
        border-radius: 14px; padding: 14px 16px; text-align: center;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.05);
    }
    .kpi .value { font-size: 1.45rem; font-weight: 700; color: #1e3a8a; }
    .kpi .label { font-size: 0.78rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.06em; }
    .stChatMessage {
        background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
    }
    .stButton > button {
        border-radius: 999px; border: 1px solid #c7d2fe; background: #eef2ff;
        color: #1e3a8a; font-size: 0.85rem; padding: 6px 14px; width: 100%;
    }
    .stButton > button:hover { background: #e0e7ff; border-color: #818cf8; color: #1e3a8a; }
    [data-testid="stSidebar"] { background: #0f172a; }
    [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
    [data-testid="stSidebar"] code { background: #1e293b; color: #5eead4 !important; }
    .footer { color: #94a3b8; font-size: 0.8rem; text-align: center; margin-top: 22px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 💼 Employment Agent")
    st.markdown(
        f"Grounded Q&A over the LumenIndex Employment dataset: "
        f"**{len(COUNTRIES)} countries**, **{MIN_YEAR}–{MAX_YEAR}**, 7 World Bank indicators."
    )
    st.markdown("#### 🛡️ Guardrails")
    st.markdown(
        "- Read-only: queries a local CSV in Python — no SQL, no live database\n"
        "- Every answer cites the numbers it used\n"
        "- Missing data is reported as a gap, never filled in silently\n"
        "- Out-of-scope questions are refused, not answered from general knowledge"
    )
    provider = active_provider()
    st.markdown("#### 🧭 Router")
    st.markdown(
        f"LLM router active ({provider}) — the LLM picks the tool, "
        "arguments are validated, numbers come only from tools."
        if provider else
        "Deterministic router (no API key set). Set `GEMINI_API_KEY` or "
        "`OPENAI_API_KEY` to enable the LLM router."
    )
    st.markdown("#### 🧰 Tools the agent can call")
    for name, (desc, _) in TOOLS.items():
        st.markdown(f"- `{name}` — {desc}")

# ── HEADER + KPIs ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>💼 LumenIndex Employment Agent</h1>
        <p>Ask about jobs and livelihoods in 17 Latin American countries.
        Every answer comes from the dataset, with the numbers shown.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

warning_count = len(early_warnings(DF))
st.markdown(
    f"""
    <div class="kpi-row">
        <div class="kpi"><div class="value">{len(COUNTRIES)}</div><div class="label">Countries</div></div>
        <div class="kpi"><div class="value">{MIN_YEAR}–{MAX_YEAR}</div><div class="label">Years</div></div>
        <div class="kpi"><div class="value">7</div><div class="label">Indicators</div></div>
        <div class="kpi"><div class="value">{warning_count}</div><div class="label">Active warnings</div></div>
    </div>
    """,
    unsafe_allow_html=True,
)


def render_chart(chart):
    if not chart:
        return
    st.caption(chart["title"])
    if chart["type"] == "bar":
        data = pd.DataFrame({"value": chart["data"]})
        st.bar_chart(data, color="#0f766e", height=280)
    elif chart["type"] == "grouped_bar":
        data = pd.DataFrame(chart["data"]).T
        st.bar_chart(data, height=320)
    elif chart["type"] == "line":
        data = pd.DataFrame(chart["data"]).T
        st.line_chart(data, height=280)


# ── CHAT ──────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    avatar = "🧑" if msg["role"] == "user" else "💼"
    with st.chat_message(msg["role"], avatar=avatar):
        st.markdown(msg["text"])
        render_chart(msg.get("chart"))
        if msg.get("tool"):
            with st.expander("🔍 Tool call & numbers used"):
                st.markdown(f"**Router:** {msg.get('router', 'deterministic')}  \n"
                            f"**Tool:** `{msg['tool']}`  \n**Args:** `{msg['args']}`")
                st.json(msg["numbers"])

st.markdown("**Try one — or type your own question below:**")
cols = st.columns(2)
for i, example in enumerate(EXAMPLES):
    if cols[i % 2].button(example, key=f"ex_{i}"):
        st.session_state.pending = example

question = st.chat_input("Ask about employment in Latin America…")
if "pending" in st.session_state:
    question = st.session_state.pop("pending")

if question:
    st.session_state.messages.append({"role": "user", "text": question})
    result = answer_smart(question)
    st.session_state.messages.append(
        {"role": "assistant", "text": result["text"], "tool": result["tool"],
         "args": result["args"], "numbers": result["numbers"], "chart": result.get("chart"),
         "router": result.get("router", "deterministic")}
    )
    st.rerun()

st.markdown(
    '<div class="footer">Data: World Bank World Development Indicators · '
    "Companion to LumenIndex, Living Stones Foundation / Applied Data & Digital Innovation Lab (LATAM)</div>",
    unsafe_allow_html=True,
)
