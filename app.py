import asyncio
import html as html_lib
import os
import uuid

import streamlit as st
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

from observability import configure_observability
from pdf_export import generate_pdf
from telemetry_store import finish_run, start_run
from travel_workflow import DEFAULT_GROQ_MODEL, build_travel_workflow
from workflow_stream import SUPERVISOR_NAME, stream_agent_messages

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Travel Assistant (LangChain + Groq)",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)
configure_observability()

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    :root {
        --bg-primary: #f5f8ff;
        --bg-secondary: #ffffff;
        --text-primary: #1f2937;
        --text-secondary: #6b7280;
        --accent: #2563eb;
        --accent-soft: #dbeafe;
        --border: #e5e7eb;
        --card-shadow: 0 6px 24px rgba(15, 23, 42, 0.08);
    }

    .stApp {
        font-family: 'Inter', sans-serif;
        color: var(--text-primary);
    }

    .stApp.theme-light {
        background: linear-gradient(180deg, #f8fbff 0%, #f3f7ff 45%, #eef3ff 100%);
    }

    .stApp.theme-ocean {
        background: linear-gradient(180deg, #eef8ff 0%, #ecfeff 45%, #f0f9ff 100%);
    }

    .hero-title {
        font-family: 'Inter', sans-serif;
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(90deg, #2563eb, #0ea5e9, #3b82f6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0;
        letter-spacing: -0.5px;
    }
    .hero-sub {
        font-family: 'Inter', sans-serif;
        font-size: 1.05rem;
        color: var(--text-secondary);
        text-align: center;
        margin-top: 4px;
        margin-bottom: 30px;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: #ffffff;
        border-right: 1px solid var(--border);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #1e3a8a !important;
        font-family: 'Inter', sans-serif;
    }

    /* Agent card */
    .agent-card {
        background: #ffffff;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 14px;
        transition: border-color 0.3s;
        box-shadow: var(--card-shadow);
    }
    .agent-card:hover { border-color: #93c5fd; }
    .agent-name {
        font-family: 'Inter', sans-serif;
        font-weight: 600;
        font-size: 0.95rem;
        color: var(--text-primary);
        margin-bottom: 2px;
    }
    .agent-desc {
        font-family: 'Inter', sans-serif;
        font-size: 0.82rem;
        color: var(--text-secondary);
    }

    /* Status pill */
    .status-connected {
        display: inline-block;
        background: #dcfce7;
        color: #166534;
        border: 1px solid #86efac;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.78rem;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
    }
    .status-disconnected {
        display: inline-block;
        background: #fee2e2;
        color: #991b1b;
        border: 1px solid #fca5a5;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.78rem;
        font-family: 'Inter', sans-serif;
        font-weight: 600;
    }

    /* Chat messages */
    .user-msg {
        background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
        color: #ffffff;
        border-radius: 18px 18px 4px 18px;
        padding: 14px 20px;
        margin: 8px 0 8px auto;
        max-width: 75%;
        font-family: 'Inter', sans-serif;
        font-size: 0.95rem;
        box-shadow: 0 6px 18px rgba(37, 99, 235, 0.25);
        width: fit-content;
        margin-left: auto;
    }
    .bot-msg {
        background: #ffffff;
        border: 1px solid var(--border);
        color: var(--text-primary);
        border-radius: 18px 18px 18px 4px;
        padding: 14px 20px;
        margin: 8px auto 8px 0;
        max-width: 85%;
        font-family: 'Inter', sans-serif;
        font-size: 0.93rem;
        box-shadow: var(--card-shadow);
        line-height: 1.6;
    }
    .bot-msg table { width: 100%; border-collapse: collapse; margin: 10px 0; }
    .bot-msg th { background: #eff6ff; color: #1e3a8a; padding: 8px 12px; text-align: left; border-bottom: 1px solid #bfdbfe; font-size: 0.85rem; }
    .bot-msg td { padding: 7px 12px; border-bottom: 1px solid #e5e7eb; font-size: 0.85rem; }
    .bot-msg a { color: #2563eb; text-decoration: none; }
    .bot-msg a:hover { text-decoration: underline; }

    .agent-label {
        font-family: 'Inter', sans-serif;
        font-size: 0.72rem;
        font-weight: 600;
        color: #2563eb;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 4px;
    }

    /* Thinking spinner */
    .thinking-box {
        display: flex;
        align-items: center;
        gap: 10px;
        background: #eff6ff;
        border: 1px solid #bfdbfe;
        border-radius: 12px;
        padding: 12px 18px;
        margin: 8px 0;
        color: #1e3a8a;
        font-family: 'Inter', sans-serif;
        font-size: 0.88rem;
    }
    .pulse-dot {
        width: 8px; height: 8px;
        background: #2563eb;
        border-radius: 50%;
        animation: pulse 1.2s ease-in-out infinite;
    }
    @keyframes pulse {
        0%, 100% { opacity: 0.3; transform: scale(0.8); }
        50% { opacity: 1; transform: scale(1.2); }
    }

    /* Quick prompts */
    .quick-btn button {
        background: #ffffff !important;
        border: 1px solid #bfdbfe !important;
        color: #1e3a8a !important;
        border-radius: 20px !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 0.82rem !important;
        transition: all 0.3s !important;
    }
    .quick-btn button:hover {
        background: #eff6ff !important;
        border-color: #60a5fa !important;
    }

    /* Input */
    .stChatInput > div { border-color: #bfdbfe !important; background: #ffffff !important; }
    .stChatInput input { color: var(--text-primary) !important; font-family: 'Inter', sans-serif !important; }

    .footer-text {
        text-align: center;
        color: #6b7280;
        font-size: 0.75rem;
        font-family: 'Inter', sans-serif;
        margin-top: 30px;
        padding: 10px;
    }

    /* Divider */
    .section-divider {
        border: 0;
        height: 1px;
        background: linear-gradient(90deg, transparent, #bfdbfe, transparent);
        margin: 20px 0;
    }

    button[kind="secondary"] {
        transition: all 0.3s !important;
    }
</style>
""", unsafe_allow_html=True)

# ── Helpers ──────────────────────────────────────────────────────────────────
AGENT_ICONS = {
    "FlightAgent": "✈️",
    "HotelAgent": "🏨",
    "SightseeingAgent": "🗺️",
    "TripAdvisorAgent": "⭐",
    "CostCalculatorAgent": "💰",
    "ItineraryAgent": "📋",
    SUPERVISOR_NAME: "🧠",
}


def get_icon(name: str) -> str:
    return AGENT_ICONS.get(name, "🤖")


AGENT_LABELS = {
    "FlightAgent": "Flight options",
    "HotelAgent": "Hotel recommendations",
    "SightseeingAgent": "Things to do",
    "TripAdvisorAgent": "Top attractions",
    "CostCalculatorAgent": "Budget summary",
    "ItineraryAgent": "Final itinerary",
    SUPERVISOR_NAME: "Trip planner",
}


def get_display_label(name: str) -> str:
    return AGENT_LABELS.get(name, "Travel assistant")


def safe_html(text: str) -> str:
    """Escape user-provided text for safe HTML rendering."""
    return html_lib.escape(text)


GROQ_MODEL_OPTIONS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]

# ── Session state defaults ───────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "ui_theme" not in st.session_state:
    st.session_state.ui_theme = "Light"

if "configured" not in st.session_state:
    env_groq_key = os.getenv("GROQ_API_KEY")
    env_groq_model = os.getenv("GROQ_MODEL_NAME") or DEFAULT_GROQ_MODEL
    env_serp_key = os.getenv("SERPAPI_KEY")

    if all([env_groq_key, env_serp_key]):
        st.session_state.groq_api_key = env_groq_key
        st.session_state.groq_model = env_groq_model
        st.session_state.serp_api_key = env_serp_key
        st.session_state.configured = True
        os.environ["SERPAPI_KEY"] = env_serp_key
    else:
        st.session_state.configured = False

# ── Sidebar — Credentials & Agent Team ───────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔑 System Status")

    selected_theme = st.selectbox(
        "Theme",
        ["Light", "Ocean"],
        index=0 if st.session_state.ui_theme == "Light" else 1,
        key="theme_selector",
        help="Choose a dynamic professional light theme.",
    )
    st.session_state.ui_theme = selected_theme

    if st.session_state.configured:
        os.environ["SERPAPI_KEY"] = st.session_state.serp_api_key

        model_choices = list(GROQ_MODEL_OPTIONS)
        if st.session_state.groq_model not in model_choices:
            model_choices.insert(0, st.session_state.groq_model)
        st.session_state.groq_model = st.selectbox(
            "Groq Model",
            model_choices,
            index=model_choices.index(st.session_state.groq_model),
            key="groq_model_selector",
            help="Groq LLM used by the LangChain supervisor and specialist agents.",
        )

        st.markdown('<span class="status-connected">● Connected (Groq)</span>', unsafe_allow_html=True)
        st.caption(f"Model: `{st.session_state.groq_model}`")

        if st.session_state.messages:
            if st.button("🔄 Start Fresh", key="sidebar_start_fresh", use_container_width=True):
                st.session_state.messages = []
                st.session_state.pop("last_responses", None)
                st.session_state.pop("pdf_bytes", None)
                st.rerun()
    else:
        st.markdown('<span class="status-disconnected">● Configuration Missing</span>', unsafe_allow_html=True)
        st.error("Please ensure your `.env` file contains `GROQ_API_KEY` and `SERPAPI_KEY`.")

    st.markdown("---")
    st.markdown("### 🧳 Planning modules")
    agents_info = [
        ("FlightAgent", "Best flight options by schedule and fare also use latest date"),
        ("HotelAgent", "Hotel picks by value, rating, and location"),
        ("SightseeingAgent", "Daily activities and must-visit places"),
        ("TripAdvisorAgent", "Traveler-favorite attractions"),
        ("CostCalculatorAgent", "End-to-end trip budget estimate"),
        ("ItineraryAgent", "Structured day-by-day plan"),
    ]
    for name, desc in agents_info:
        st.markdown(
            f'<div class="agent-card">'
            f'<div class="agent-name">{get_icon(name)} {get_display_label(name)}</div>'
            f'<div class="agent-desc">{desc}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### ✅ Included in your plan")
    st.markdown(
        '<div style="color:#6b7280; font-size:0.82rem; font-family:\'Inter\',sans-serif; line-height:1.8;">'
        "Flight shortlist with timing and fares<br>"
        "Hotel shortlist with nightly pricing<br>"
        "Attractions and local experiences<br>"
        "Detailed day-wise itinerary + total budget"
        "</div>",
        unsafe_allow_html=True,
    )

st.markdown(
    f"<script>document.body.querySelector('.stApp')?.classList.add('theme-{'ocean' if st.session_state.ui_theme == 'Ocean' else 'light'}');</script>",
    unsafe_allow_html=True,
)

# ── Header ───────────────────────────────────────────────────────────────────
hcol1, hcol2, hcol3 = st.columns([1, 6, 1])
with hcol1:
    st.write("")
with hcol2:
    st.markdown('<div class="hero-title">✈️ Travel Assistant</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">LangChain + Groq multi-agent trip planning with flights, hotels, attractions, and day-wise itinerary</div>',
        unsafe_allow_html=True,
    )
with hcol3:
    st.write("")
    if st.session_state.configured and st.session_state.messages:
        if st.button("🔄 Start Fresh", key="start_fresh", use_container_width=True):
            st.session_state.messages = []
            st.session_state.pop("last_responses", None)
            st.session_state.pop("pdf_bytes", None)
            st.rerun()

# ── Guard: must be configured ────────────────────────────────────────────────
if not st.session_state.configured:
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(
            """
            <div style="text-align:center; padding:40px 20px;">
                <div style="font-size:3rem; margin-bottom:12px;">🔑</div>
                <div style="color:#4b5563; font-family:'Inter',sans-serif; font-size:1rem; line-height:1.8;">
                    <strong style="color:#1e3a8a;">Environment Configuration Missing</strong><br>
                    Please ensure your <code>.env</code> file contains the following:<br>
                    <div style="text-align:left; background:#eff6ff; border:1px solid #bfdbfe; padding:15px; border-radius:8px; margin-top:15px; font-family:monospace; font-size:0.85rem; color:#1e293b;">
                        GROQ_API_KEY=...<br>
                        GROQ_MODEL_NAME=llama-3.3-70b-versatile<br>
                        SERPAPI_KEY=...
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.stop()

# ── Render chat history ─────────────────────────────────────────────────────
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-msg">{safe_html(msg["content"])}</div>', unsafe_allow_html=True)
    else:
        icon = get_icon(msg.get("agent", ""))
        agent_name = msg.get("agent", "Assistant")
        st.markdown(f'<div class="agent-label">{icon} {get_display_label(agent_name)}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="bot-msg">{msg["content"]}</div>', unsafe_allow_html=True)

# ── Quick prompts ────────────────────────────────────────────────────────────
if not st.session_state.messages:
    st.markdown("<br>", unsafe_allow_html=True)
    cols = st.columns(3)
    prompts = [
        "Plan a budget trip from Delhi to Bali for 10-18 Feb 2027 with flights, hotels, sightseeing & total cost in INR",
        "Find the cheapest flights and best-rated hotels from Mumbai to Tokyo, 15-25 March 2027",
        "Suggest a 5-day Paris itinerary from London for 10-15 April 2027 with attractions, hotels & estimated cost in GBP",
    ]
    for i, p in enumerate(prompts):
        with cols[i]:
            st.markdown('<div class="quick-btn">', unsafe_allow_html=True)
            if st.button(p[:60] + "…" if len(p) > 60 else p, key=f"qp_{i}"):
                st.session_state["pending_prompt"] = p
                st.rerun()
            st.markdown("</div>", unsafe_allow_html=True)

# ── Search / Prompt bar ──────────────────────────────────────────────────────
st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

default_query = st.session_state.pop("pending_prompt", "")

search_col1, search_col2 = st.columns([5, 1])
with search_col1:
    user_input = st.text_input(
        "🔍 Search",
        value=default_query,
        placeholder="Where would you like to travel? e.g. Plan a trip from Delhi to Bali, 10-18 Feb 2027…",
        label_visibility="collapsed",
        key="search_query",
    )
with search_col2:
    search_clicked = st.button("🚀 Plan Trip", use_container_width=True, key="plan_btn")

if default_query:
    search_clicked = True

if search_clicked and user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    st.markdown(f'<div class="user-msg">{safe_html(user_input)}</div>', unsafe_allow_html=True)

    run_id = str(uuid.uuid4())
    start_run(user_input, st.session_state.groq_model, run_id=run_id)

    try:
        workflow = build_travel_workflow(
            api_key=st.session_state.groq_api_key,
            model_name=st.session_state.groq_model,
            run_id=run_id,
        )
    except Exception as exc:
        finish_run(run_id, "failed", type(exc).__name__)
        st.error(f"Failed to initialize Groq LangChain workflow: {exc}")
        st.stop()

    thinking = st.empty()
    thinking.markdown(
        '<div class="thinking-box">'
        '<div class="pulse-dot"></div>'
        "LangChain & Groq agents are collaborating on your travel plan…"
        "</div>",
        unsafe_allow_html=True,
    )

    results_container = st.empty()
    responses: list[tuple[str, str]] = []
    agent_texts: dict[str, str] = {}
    agent_order: list[str] = []

    _COLORS = {
        "FlightAgent": "#00d2ff",
        "HotelAgent": "#7b2ff7",
        "SightseeingAgent": "#00c853",
        "TripAdvisorAgent": "#ff6b6b",
        "CostCalculatorAgent": "#ffab40",
        "ItineraryAgent": "#e040fb",
        SUPERVISOR_NAME: "#40c4ff",
    }

    def _build_live_html() -> str:
        parts: list[str] = ['<div style="font-family:\'Inter\',sans-serif;">']
        for name in agent_order[:-1]:
            clr = _COLORS.get(name, "#7b2ff7")
            ico = get_icon(name)
            snippet = agent_texts[name][:500]
            if len(agent_texts[name]) > 500:
                snippet += "…"
            snippet = html_lib.escape(snippet)
            parts.append(
                f'<details style="background:#ffffff;border:1px solid {clr}55;'
                f'border-radius:12px;padding:10px 16px;margin-bottom:8px;">'
                f'<summary style="color:{clr};font-weight:600;font-size:0.88rem;list-style:none;'
                f'display:flex;align-items:center;gap:8px;cursor:pointer;">'
                f'<span style="font-size:1.1rem;">{ico}</span>{get_display_label(name)}'
                f'<span style="margin-left:auto;color:#16a34a;font-size:0.75rem;font-weight:700;">✓ Done</span>'
                f'</summary>'
                f'<div style="color:#4b5563;font-size:0.83rem;margin-top:8px;line-height:1.6;">{snippet}</div>'
                f'</details>'
            )
        if agent_order:
            cur = agent_order[-1]
            clr = _COLORS.get(cur, "#7b2ff7")
            ico = get_icon(cur)
            live_text = html_lib.escape(agent_texts[cur])
            parts.append(
                f'<div style="background:#ffffff;border:2px solid {clr};border-radius:18px;'
                f'padding:28px;box-shadow:0 8px 30px {clr}22;margin-top:8px;">'
                f'<div style="display:flex;align-items:center;gap:14px;margin-bottom:18px;'
                f'padding-bottom:14px;border-bottom:1px solid {clr}33;">'
                f'<span style="font-size:2.2rem;">{ico}</span>'
                f'<div><div style="color:{clr};font-size:1.15rem;font-weight:700;">{get_display_label(cur)}</div>'
                f'<div style="color:#6b7280;font-size:0.78rem;">Completed via Groq</div></div>'
                f'<div style="margin-left:auto;background:{clr}22;border:1px solid {clr}66;'
                f'border-radius:20px;padding:4px 14px;color:{clr};font-size:0.78rem;font-weight:700;">● LIVE</div>'
                f'</div>'
                f'<div style="color:#1f2937;font-size:0.95rem;line-height:1.8;white-space:pre-wrap;">{live_text}</div>'
                f'</div>'
            )
        parts.append("</div>")
        return "".join(parts)

    async def collect() -> None:
        async for agent_name, text in stream_agent_messages(workflow, user_input, run_id):
            responses.append((agent_name, text))
            st.session_state.messages.append({"role": "assistant", "agent": agent_name, "content": text})
            if agent_name not in agent_texts:
                agent_texts[agent_name] = ""
                agent_order.append(agent_name)
            else:
                agent_texts[agent_name] += "\n\n"
            agent_texts[agent_name] += text
            results_container.markdown(_build_live_html(), unsafe_allow_html=True)

    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

    try:
        loop.run_until_complete(collect())
    except Exception as exc:
        finish_run(run_id, "failed", type(exc).__name__)
        thinking.empty()
        st.error(f"The travel-planning run failed ({type(exc).__name__}). See the admin dashboard for its run ID and error details.")
        raise
    else:
        finish_run(run_id, "completed")
    thinking.empty()
    results_container.empty()

    # ── Final structured layout ──────────────────────────────────────────────
    _FINAL_AGENTS = {"ItineraryAgent", SUPERVISOR_NAME}
    specialist_names = [n for n in agent_order if n not in _FINAL_AGENTS]
    final_names = [n for n in agent_order if n in _FINAL_AGENTS]

    if specialist_names:
        st.markdown(
            '<div style="color:#606070;font-family:\'Inter\',sans-serif;font-size:0.75rem;'
            'font-weight:700;letter-spacing:1.8px;text-transform:uppercase;margin:28px 0 10px;">'
            "◈ TRAVEL PLANNING DETAILS</div>",
            unsafe_allow_html=True,
        )
        for name in specialist_names:
            ico = get_icon(name)
            with st.expander(f"{ico}  {get_display_label(name)}", expanded=False):
                st.markdown(agent_texts[name])

    for name in final_names:
        clr = _COLORS.get(name, "#40c4ff")
        ico = get_icon(name)
        st.markdown(
            f'<div style="margin-top:32px;background:#ffffff;'
            f'border:1px solid {clr}55;border-radius:20px;padding:24px 30px;box-shadow:0 6px 24px rgba(15,23,42,0.06);">'
            f'<div style="display:flex;align-items:center;gap:14px;">'
            f'<span style="font-size:2.2rem;">{ico}</span>'
            f'<div><div style="color:{clr};font-family:\'Inter\',sans-serif;font-size:1.3rem;font-weight:700;">'
            f"{get_display_label(name)}</div>"
            f'<div style="color:#6b7280;font-size:0.82rem;">Ready for review and booking</div></div>'
            f"</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown(agent_texts[name])

    st.session_state.last_responses = responses

    if responses:
        st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
        st.markdown(
            '<div style="text-align:center; color:#2563eb; font-family:\'Inter\',sans-serif; font-size:0.85rem; font-weight:600;">'
            f"✅ {len(responses)} agent responses received — scroll up to review the full plan"
            "</div>",
            unsafe_allow_html=True,
        )

# ── PDF Export Button ────────────────────────────────────────────────────────
if st.session_state.get("last_responses"):
    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)
    pdf_col1, pdf_col2, pdf_col3 = st.columns([2, 2, 2])
    with pdf_col2:
        if st.button("📄 Generate Itinerary PDF", use_container_width=True, key="gen_pdf_btn"):
            with st.spinner("Generating PDF…"):
                pdf_bytes = generate_pdf(st.session_state.last_responses)
                st.session_state.pdf_bytes = pdf_bytes

    if "pdf_bytes" in st.session_state:
        with pdf_col2:
            st.download_button(
                label="⬇️ Download Itinerary PDF",
                data=st.session_state.pdf_bytes,
                file_name="travel_itinerary.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="download_pdf_btn",
            )

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown('<div class="footer-text">Built with LangChain, LangGraph & Groq</div>', unsafe_allow_html=True)
