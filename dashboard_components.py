"""Presentation helpers for the admin observability dashboard.

Everything here is pure (data in, HTML or chart spec out) so it can be tested without
a running Streamlit server. Dynamic text is always HTML-escaped.
"""

from datetime import datetime
import html
import json
import os
from typing import Any

import altair as alt
import pandas as pd

ACCENT_CYAN = "#00d2ff"
ACCENT_PURPLE = "#7b2ff7"
ACCENT_PINK = "#ff6b6b"
ACCENT_GREEN = "#00c853"
ACCENT_AMBER = "#ffab40"
ACCENT_MAGENTA = "#e040fb"
ACCENT_BLUE = "#40c4ff"
TEXT_MUTED = "#a0a0c0"

AGENT_COLORS = {
    "FlightAgent": ACCENT_CYAN,
    "HotelAgent": ACCENT_PURPLE,
    "SightseeingAgent": ACCENT_GREEN,
    "TripAdvisorAgent": ACCENT_PINK,
    "CostCalculatorAgent": ACCENT_AMBER,
    "ItineraryAgent": ACCENT_MAGENTA,
    "TravelSupervisor": ACCENT_BLUE,
    "MagenticManager": ACCENT_BLUE,
}
AGENT_ICONS = {
    "FlightAgent": "✈️",
    "HotelAgent": "🏨",
    "SightseeingAgent": "🗺️",
    "TripAdvisorAgent": "⭐",
    "CostCalculatorAgent": "💰",
    "ItineraryAgent": "📅",
    "TravelSupervisor": "🧭",
    "MagenticManager": "🧭",
}
EVENT_META = {
    "tool_call": ("🛠", "Tool call", ACCENT_AMBER),
    "model_call": ("🧠", "Model call", ACCENT_PURPLE),
    "agent_message": ("💬", "Agent message", ACCENT_GREEN),
    "orchestrator": ("🧭", "Orchestrator", ACCENT_BLUE),
}
STATUS_COLORS = {"completed": ACCENT_GREEN, "failed": ACCENT_PINK, "running": ACCENT_AMBER}

DASHBOARD_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    .stApp { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%); }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a3e 0%, #16163a 100%);
        border-right: 1px solid rgba(123, 47, 247, 0.15);
    }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding-top: 2rem; max-width: 1500px; }

    .hero { display: flex; align-items: center; justify-content: space-between; gap: 18px;
        padding: 22px 28px; border-radius: 20px; margin-bottom: 22px;
        background: linear-gradient(120deg, rgba(0,210,255,0.10), rgba(123,47,247,0.18) 55%, rgba(255,107,107,0.10));
        border: 1px solid rgba(123,47,247,0.30); box-shadow: 0 10px 40px rgba(0,0,0,0.25); }
    .hero-title { font-size: 2rem; font-weight: 700; letter-spacing: -0.5px; margin: 0;
        background: linear-gradient(90deg, #00d2ff, #7b2ff7, #ff6b6b);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
    .hero-sub { color: #a0a0c0; font-size: 0.92rem; margin-top: 4px; }
    .live-pill { display: inline-flex; align-items: center; gap: 8px; padding: 6px 14px; border-radius: 999px;
        font-size: 0.78rem; font-weight: 600; white-space: nowrap; }
    .live-pill.on { background: rgba(0,200,83,0.14); color: #00e676; border: 1px solid rgba(0,200,83,0.35); }
    .live-pill.off { background: rgba(255,171,64,0.12); color: #ffab40; border: 1px solid rgba(255,171,64,0.35); }
    .live-dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; animation: pulse 1.4s ease-in-out infinite; }
    @keyframes pulse { 0%,100% { opacity: .35; transform: scale(.8); } 50% { opacity: 1; transform: scale(1.15); } }

    .kpi { position: relative; overflow: hidden; border-radius: 16px; padding: 16px 18px; height: 100%;
        background: rgba(255,255,255,0.045); border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(6px); }
    .kpi::before { content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px; background: var(--accent); }
    .kpi-label { color: #9090b0; font-size: 0.72rem; font-weight: 600; text-transform: uppercase; letter-spacing: 1.2px; }
    .kpi-value { color: #f0f0ff; font-size: 1.85rem; font-weight: 700; margin-top: 4px; line-height: 1.1; }
    .kpi-sub { color: #8080a0; font-size: 0.78rem; margin-top: 6px; }
    .kpi-icon { position: absolute; right: 14px; top: 12px; font-size: 1.5rem; opacity: .85; }

    .section-title { color: #e0e0ff; font-size: 1.15rem; font-weight: 600; margin: 26px 0 2px; }
    .section-sub { color: #8080a0; font-size: 0.82rem; margin-bottom: 12px; }

    .chip { display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px; border-radius: 999px;
        font-size: 0.74rem; font-weight: 600; margin: 2px 6px 2px 0; border: 1px solid var(--c); color: var(--c);
        background: color-mix(in srgb, var(--c) 14%, transparent); white-space: nowrap; }
    .chip.plain { --c: #a0a0c0; }

    .ev-head { display: flex; align-items: center; gap: 12px; padding: 2px 0 6px; }
    .ev-icon { font-size: 1.5rem; width: 42px; height: 42px; display: flex; align-items: center; justify-content: center;
        border-radius: 12px; background: color-mix(in srgb, var(--c) 18%, transparent); border: 1px solid var(--c); }
    .ev-title { color: #f0f0ff; font-weight: 600; font-size: 1rem; }
    .ev-time { margin-left: auto; color: #7070a0; font-size: 0.76rem; white-space: nowrap; }
    .ev-chips { padding-left: 54px; }

    .tool-card { border-radius: 16px; padding: 16px 18px; background: rgba(255,255,255,0.045);
        border: 1px solid rgba(255,255,255,0.08); border-top: 3px solid var(--c); height: 100%; }
    .tool-card .name { color: #f0f0ff; font-weight: 600; font-size: 1rem; }
    .tool-card .desc { color: #8080a0; font-size: 0.78rem; margin: 4px 0 10px; min-height: 2.2em; }
    .metric-row { display: flex; justify-content: space-between; gap: 8px; }
    .metric { text-align: left; }
    .metric b { display: block; color: #f0f0ff; font-size: 1.05rem; }
    .metric span { color: #8080a0; font-size: 0.7rem; text-transform: uppercase; letter-spacing: 1px; }
    .bar { height: 6px; border-radius: 6px; background: rgba(255,255,255,0.08); margin: 10px 0 2px; overflow: hidden; }
    .bar > div { height: 100%; border-radius: 6px; background: var(--c); }

    .notice { border-radius: 14px; padding: 12px 16px; margin: 4px 0 16px; font-size: 0.85rem;
        background: rgba(255,171,64,0.10); border: 1px solid rgba(255,171,64,0.35); color: #ffd9a0; }
    .notice.ok { background: rgba(0,200,83,0.09); border-color: rgba(0,200,83,0.35); color: #a8f0c4; }

    .login-card { max-width: 440px; margin: 8vh auto 0; padding: 34px 34px 10px; border-radius: 22px; text-align: center;
        background: rgba(255,255,255,0.05); border: 1px solid rgba(123,47,247,0.35);
        box-shadow: 0 20px 60px rgba(0,0,0,0.35); backdrop-filter: blur(8px); }
    .login-card h2 { margin: 6px 0 2px; font-size: 1.6rem; color: #f0f0ff; }
    .login-card p { color: #9090b0; font-size: 0.88rem; }

    div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 16px; }
    button[data-baseweb="tab"] { font-weight: 600; }
</style>
"""


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def agent_color(name: str) -> str:
    if name in AGENT_COLORS:
        return AGENT_COLORS[name]
    palette = list(AGENT_COLORS.values())
    return palette[sum(map(ord, name or "")) % len(palette)]


def fmt_int(value: Any) -> str:
    if value is None or pd.isna(value):
        return "—"
    number = float(value)
    for limit, suffix in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(number) >= limit:
            return f"{number / limit:.1f}{suffix}"
    return f"{int(number):,}"


def fmt_duration(ms: Any) -> str:
    if ms is None or pd.isna(ms):
        return "—"
    ms = float(ms)
    if ms < 1000:
        return f"{ms:.0f} ms"
    seconds = ms / 1000
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}m {rest:02d}s"


def fmt_cost(value: float | None) -> str:
    if value is None:
        return "—"
    return f"${value:,.4f}" if value < 1 else f"${value:,.2f}"


def fmt_time(value: Any) -> str:
    if value is None or pd.isna(value):
        return "—"
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is not None:
        stamp = stamp.tz_convert(datetime.now().astimezone().tzinfo)
    return stamp.strftime("%d %b %H:%M:%S")


def fmt_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{size} B"


def pricing() -> tuple[float, float] | None:
    """USD per 1M input/output tokens, from MODEL_INPUT_PRICE_PER_1M / MODEL_OUTPUT_PRICE_PER_1M."""
    try:
        return (
            float(os.environ["MODEL_INPUT_PRICE_PER_1M"]),
            float(os.environ["MODEL_OUTPUT_PRICE_PER_1M"]),
        )
    except (KeyError, ValueError):
        return None


def estimate_cost(input_tokens: float, output_tokens: float) -> float | None:
    prices = pricing()
    if prices is None:
        return None
    return (input_tokens * prices[0] + output_tokens * prices[1]) / 1_000_000


def loads(text: Any) -> Any:
    if not text or (not isinstance(text, str) and pd.isna(text)):
        return None
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return text


# ── HTML building blocks ─────────────────────────────────────────────────────


def hero(title: str, subtitle: str, live: bool) -> str:
    pill = (
        '<span class="live-pill on"><span class="live-dot"></span>LIVE · auto-refresh</span>'
        if live
        else '<span class="live-pill off">Paused · manual refresh</span>'
    )
    return (
        f'<div class="hero"><div><div class="hero-title">{esc(title)}</div>'
        f'<div class="hero-sub">{esc(subtitle)}</div></div>{pill}</div>'
    )


def section(title: str, subtitle: str = "") -> str:
    sub = f'<div class="section-sub">{esc(subtitle)}</div>' if subtitle else ""
    return f'<div class="section-title">{esc(title)}</div>{sub}'


def kpi(label: str, value: str, sub: str = "", accent: str = ACCENT_PURPLE, icon: str = "") -> str:
    return (
        f'<div class="kpi" style="--accent:{accent}"><div class="kpi-icon">{icon}</div>'
        f'<div class="kpi-label">{esc(label)}</div><div class="kpi-value">{esc(value)}</div>'
        f'<div class="kpi-sub">{esc(sub)}</div></div>'
    )


def chip(text: str, color: str | None = None) -> str:
    if color is None:
        return f'<span class="chip plain">{esc(text)}</span>'
    return f'<span class="chip" style="--c:{color}">{esc(text)}</span>'


def notice(text: str, ok: bool = False) -> str:
    return f'<div class="notice{" ok" if ok else ""}">{esc(text)}</div>'


def _is_missing(value: Any) -> bool:
    return value is None or (not isinstance(value, (list, dict, str)) and pd.isna(value))


def event_header(event: dict[str, Any]) -> str:
    """Icon, title and metric chips for one trace event."""
    kind = event["event_type"]
    icon, label, color = EVENT_META.get(kind, ("•", kind, TEXT_MUTED))
    agent = event["agent_name"]
    chips = [chip(f"{AGENT_ICONS.get(agent, '🤖')} {agent}", agent_color(agent))]
    details = loads(event.get("details_json"))
    if not isinstance(details, dict):
        details = {}
    title = label

    if kind == "tool_call":
        title = f"{event.get('tool_name') or 'tool'}"
    elif kind == "agent_message":
        title = f"{agent} response"
        if details.get("final"):
            chips.append(chip("FINAL ANSWER", ACCENT_BLUE))
    elif kind == "orchestrator":
        title = "Orchestrator · " + str(details.get("kind", "event")).replace("_", " ")

    failed = event.get("status") == "failed"
    if kind in ("tool_call", "model_call"):
        chips.append(chip("✗ failed" if failed else "✓ completed", ACCENT_PINK if failed else ACCENT_GREEN))
    if not _is_missing(event.get("duration_ms")):
        chips.append(chip(f"⏱ {fmt_duration(event['duration_ms'])}", ACCENT_CYAN))

    if kind == "model_call":
        if event.get("model"):
            chips.append(chip(str(event["model"]), ACCENT_PURPLE))
        if not _is_missing(event.get("input_tokens")) or not _is_missing(event.get("output_tokens")):
            chips.append(
                chip(f"tokens {fmt_int(event.get('input_tokens'))} → {fmt_int(event.get('output_tokens'))}", ACCENT_AMBER)
            )
        output = event.get("output_tokens")
        duration = event.get("duration_ms")
        if not _is_missing(output) and not _is_missing(duration) and duration:
            chips.append(chip(f"{float(output) / (float(duration) / 1000):.0f} tok/s", ACCENT_GREEN))
        if event.get("finish_reason"):
            chips.append(chip(f"finish: {event['finish_reason']}"))
        requested_tools = loads(event.get("requested_tools_json"))
        for requested in requested_tools if isinstance(requested_tools, list) else []:
            if isinstance(requested, dict):
                chips.append(chip(f"→ calls {requested.get('name')}", ACCENT_AMBER))
    elif kind == "tool_call":
        if not _is_missing(event.get("payload_chars")):
            chips.append(chip(f"result {fmt_int(event['payload_chars'])} chars"))
    elif kind == "agent_message":
        if not _is_missing(event.get("payload_chars")):
            chips.append(chip(f"{fmt_int(event['payload_chars'])} chars"))
    elif kind == "orchestrator":
        if details.get("next_speaker"):
            chips.append(chip(f"next: {details['next_speaker']}", agent_color(str(details["next_speaker"]))))
        if details.get("request_satisfied") is not None:
            chips.append(chip("satisfied" if details["request_satisfied"] else "in progress", ACCENT_GREEN if details["request_satisfied"] else ACCENT_AMBER))
        if details.get("in_loop"):
            chips.append(chip("loop detected", ACCENT_PINK))

    if event.get("error_type"):
        chips.append(chip(f"error: {event['error_type']}", ACCENT_PINK))

    return (
        f'<div class="ev-head" style="--c:{color}"><div class="ev-icon">{icon}</div>'
        f'<div class="ev-title">{esc(title)}</div>'
        f'<div class="ev-time">{esc(fmt_time(event.get("occurred_at")))}</div></div>'
        f'<div class="ev-chips">{"".join(chips)}</div>'
    )


def tool_card(row: pd.Series, description: str | None, max_calls: int) -> str:
    color = ACCENT_PINK if row["failures"] else ACCENT_GREEN
    share = 100 * row["calls"] / max_calls if max_calls else 0
    return (
        f'<div class="tool-card" style="--c:{color}"><div class="name">🛠 {esc(row["tool"])}</div>'
        f'<div class="desc">{esc(description or "No description captured")}</div>'
        f'<div class="metric-row">'
        f'<div class="metric"><b>{fmt_int(row["calls"])}</b><span>calls</span></div>'
        f'<div class="metric"><b>{row["success_rate"]:.0f}%</b><span>success</span></div>'
        f'<div class="metric"><b>{fmt_duration(row["avg_ms"])}</b><span>avg</span></div>'
        f'<div class="metric"><b>{fmt_duration(row["p95_ms"])}</b><span>p95</span></div></div>'
        f'<div class="bar"><div style="width:{share:.0f}%"></div></div></div>'
    )


# ── Data preparation ─────────────────────────────────────────────────────────

EVENT_FRAME_COLUMNS = [
    "event_id", "run_id", "occurred_at", "started_at", "agent_name", "event_type", "tool_name",
    "status", "error_type", "duration_ms", "model", "finish_reason", "input_tokens", "output_tokens",
    "total_tokens", "cached_tokens", "reasoning_tokens", "payload_chars", "details_json",
]
_NUMERIC = ("duration_ms", "input_tokens", "output_tokens", "total_tokens", "cached_tokens",
            "reasoning_tokens", "payload_chars")


def events_frame(events: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(events)
    for column in EVENT_FRAME_COLUMNS:
        if column not in frame:
            frame[column] = pd.Series(dtype="object")
    for column in ("occurred_at", "started_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    frame["started_at"] = frame["started_at"].fillna(frame["occurred_at"])
    for column in _NUMERIC:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def runs_frame(runs: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(runs)
    if frame.empty:
        return frame
    for column in ("started_at", "finished_at"):
        frame[column] = pd.to_datetime(frame[column], utc=True, errors="coerce")
    frame["duration_ms"] = (frame["finished_at"] - frame["started_at"]).dt.total_seconds() * 1000
    return frame


def tool_summary(events: pd.DataFrame) -> pd.DataFrame:
    tools = events[events["event_type"] == "tool_call"]
    columns = ["tool", "calls", "failures", "success_rate", "avg_ms", "p95_ms", "max_ms", "avg_chars", "agents"]
    if tools.empty:
        return pd.DataFrame(columns=columns)
    grouped = tools.groupby("tool_name")
    summary = pd.DataFrame(
        {
            "calls": grouped.size(),
            "failures": grouped["status"].apply(lambda s: int((s == "failed").sum())),
            "avg_ms": grouped["duration_ms"].mean(),
            "p95_ms": grouped["duration_ms"].quantile(0.95),
            "max_ms": grouped["duration_ms"].max(),
            "avg_chars": grouped["payload_chars"].mean(),
            "agents": grouped["agent_name"].apply(lambda s: ", ".join(sorted(set(s)))),
        }
    ).reset_index().rename(columns={"tool_name": "tool"})
    summary["success_rate"] = 100 * (summary["calls"] - summary["failures"]) / summary["calls"]
    return summary[columns].sort_values("calls", ascending=False).reset_index(drop=True)


def agent_summary(events: pd.DataFrame) -> pd.DataFrame:
    columns = ["agent", "model_calls", "tool_calls", "tool_failures", "input_tokens", "output_tokens",
               "total_tokens", "avg_model_ms", "avg_tool_ms", "tools", "messages"]
    active = events[events["event_type"].isin(["model_call", "tool_call", "agent_message"])]
    if active.empty:
        return pd.DataFrame(columns=columns)
    rows = []
    for agent, group in active.groupby("agent_name"):
        model = group[group["event_type"] == "model_call"]
        tools = group[group["event_type"] == "tool_call"]
        rows.append(
            {
                "agent": agent,
                "model_calls": len(model),
                "tool_calls": len(tools),
                "tool_failures": int((tools["status"] == "failed").sum()),
                "input_tokens": model["input_tokens"].sum(),
                "output_tokens": model["output_tokens"].sum(),
                "total_tokens": model["total_tokens"].sum(),
                "avg_model_ms": model["duration_ms"].mean(),
                "avg_tool_ms": tools["duration_ms"].mean(),
                "tools": ", ".join(sorted(set(tools["tool_name"].dropna()))),
                "messages": int((group["event_type"] == "agent_message").sum()),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values("total_tokens", ascending=False).reset_index(drop=True)


# ── Charts ───────────────────────────────────────────────────────────────────


def style_chart(chart: Any, height: int = 280) -> Any:
    return (
        chart.properties(height=height, background="transparent")
        .configure_axis(labelColor=TEXT_MUTED, titleColor="#c0c0ff", gridColor="rgba(255,255,255,0.07)",
                        domainColor="rgba(255,255,255,0.15)", tickColor="rgba(255,255,255,0.15)")
        .configure_legend(labelColor=TEXT_MUTED, titleColor="#c0c0ff", orient="top", direction="horizontal")
        .configure_view(strokeWidth=0)
        .configure_title(color="#e0e0ff")
    )


def _bucket_frequency(events: pd.DataFrame) -> str:
    span = events["occurred_at"].max() - events["occurred_at"].min()
    if span <= pd.Timedelta(hours=2):
        return "1min"
    if span <= pd.Timedelta(days=2):
        return "1h"
    return "1D"


def tokens_over_time_chart(events: pd.DataFrame) -> Any:
    model = events[events["event_type"] == "model_call"].dropna(subset=["occurred_at"])
    if model.empty:
        return None
    buckets = (
        model.groupby(pd.Grouper(key="occurred_at", freq=_bucket_frequency(model)))[
            ["input_tokens", "output_tokens"]
        ].sum().reset_index()
    )
    long = buckets.melt("occurred_at", var_name="kind", value_name="tokens")
    long["kind"] = long["kind"].map({"input_tokens": "Input", "output_tokens": "Output"})
    chart = alt.Chart(long).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        x=alt.X("occurred_at:T", title=None),
        y=alt.Y("tokens:Q", title="Tokens"),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Input", "Output"], range=[ACCENT_CYAN, ACCENT_PURPLE])),
        tooltip=[alt.Tooltip("occurred_at:T", title="Time"), "kind:N", alt.Tooltip("tokens:Q", format=",")],
    )
    return style_chart(chart)


def tool_usage_chart(summary: pd.DataFrame) -> Any:
    if summary.empty:
        return None
    long = pd.concat(
        [
            summary.assign(outcome="Succeeded", count=summary["calls"] - summary["failures"]),
            summary.assign(outcome="Failed", count=summary["failures"]),
        ]
    )[["tool", "outcome", "count"]]
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("tool:N", sort="-x", title=None),
        x=alt.X("count:Q", title="Calls"),
        color=alt.Color("outcome:N", title=None, scale=alt.Scale(domain=["Succeeded", "Failed"], range=[ACCENT_GREEN, ACCENT_PINK])),
        tooltip=["tool:N", "outcome:N", "count:Q"],
    )
    return style_chart(chart)


def latency_chart(summary: pd.DataFrame) -> Any:
    if summary.empty:
        return None
    base = alt.Chart(summary).encode(y=alt.Y("tool:N", sort="-x", title=None))
    average = base.mark_bar(cornerRadiusEnd=4, color=ACCENT_PURPLE).encode(
        x=alt.X("avg_ms:Q", title="Latency (ms)"),
        tooltip=["tool:N", alt.Tooltip("avg_ms:Q", title="avg ms", format=",.0f"), alt.Tooltip("p95_ms:Q", title="p95 ms", format=",.0f")],
    )
    p95 = base.mark_tick(color=ACCENT_PINK, thickness=3, size=18).encode(x="p95_ms:Q")
    return style_chart(alt.layer(average, p95))


def agent_tokens_chart(summary: pd.DataFrame) -> Any:
    if summary.empty or summary["total_tokens"].fillna(0).sum() == 0:
        return None
    long = summary.melt("agent", value_vars=["input_tokens", "output_tokens"], var_name="kind", value_name="tokens")
    long["kind"] = long["kind"].map({"input_tokens": "Input", "output_tokens": "Output"})
    chart = alt.Chart(long).mark_bar(cornerRadiusEnd=4).encode(
        y=alt.Y("agent:N", sort="-x", title=None),
        x=alt.X("tokens:Q", title="Tokens"),
        color=alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Input", "Output"], range=[ACCENT_CYAN, ACCENT_PURPLE])),
        tooltip=["agent:N", "kind:N", alt.Tooltip("tokens:Q", format=",")],
    )
    return style_chart(chart)


def run_status_chart(runs: pd.DataFrame) -> Any:
    if runs.empty:
        return None
    counts = runs.groupby("status").size().reset_index(name="runs")
    chart = alt.Chart(counts).mark_arc(innerRadius=62, stroke="#16163a", strokeWidth=2).encode(
        theta="runs:Q",
        color=alt.Color("status:N", title=None, scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values()))),
        tooltip=["status:N", "runs:Q"],
    )
    return style_chart(chart, height=240)


def timeline_chart(events: pd.DataFrame) -> Any:
    """Waterfall of model and tool calls per agent for a single run."""
    timed = events[events["event_type"].isin(["model_call", "tool_call"])].dropna(subset=["started_at", "duration_ms"]).copy()
    if timed.empty:
        return None
    span = (timed["occurred_at"].max() - timed["started_at"].min()).total_seconds() * 1000
    minimum = max(span * 0.006, 1)
    timed["ended_at"] = timed["started_at"] + pd.to_timedelta(timed["duration_ms"].clip(lower=minimum), unit="ms")
    timed["label"] = timed["tool_name"].fillna(timed["event_type"].map({"model_call": "model call"}))
    chart = alt.Chart(timed).mark_bar(cornerRadius=4, height=18).encode(
        x=alt.X("started_at:T", title=None),
        x2="ended_at:T",
        y=alt.Y("agent_name:N", title=None, sort=alt.EncodingSortField(field="started_at", op="min")),
        color=alt.Color("event_type:N", title=None, scale=alt.Scale(domain=["model_call", "tool_call"], range=[ACCENT_PURPLE, ACCENT_AMBER])),
        opacity=alt.condition(alt.datum.status == "failed", alt.value(1), alt.value(0.9)),
        stroke=alt.condition(alt.datum.status == "failed", alt.value(ACCENT_PINK), alt.value("transparent")),
        strokeWidth=alt.value(2),
        tooltip=["agent_name:N", "label:N", "status:N", alt.Tooltip("duration_ms:Q", title="ms", format=",.0f"),
                 alt.Tooltip("input_tokens:Q", title="in tokens"), alt.Tooltip("output_tokens:Q", title="out tokens")],
    )
    return style_chart(chart, height=max(160, 46 * timed["agent_name"].nunique() + 50))


def agent_tool_heatmap(events: pd.DataFrame) -> Any:
    tools = events[events["event_type"] == "tool_call"]
    if tools.empty:
        return None
    matrix = tools.groupby(["agent_name", "tool_name"]).size().reset_index(name="calls")
    chart = alt.Chart(matrix).mark_rect(cornerRadius=6).encode(
        x=alt.X("tool_name:N", title=None, axis=alt.Axis(labelAngle=-25)),
        y=alt.Y("agent_name:N", title=None),
        color=alt.Color("calls:Q", title="Calls", scale=alt.Scale(range=["#2a2a5a", ACCENT_PURPLE, ACCENT_CYAN])),
        tooltip=["agent_name:N", "tool_name:N", "calls:Q"],
    )
    return style_chart(chart, height=max(150, 44 * matrix["agent_name"].nunique() + 70))


def model_latency_chart(events: pd.DataFrame) -> Any:
    model = events[events["event_type"] == "model_call"].dropna(subset=["duration_ms", "output_tokens"])
    if model.empty:
        return None
    chart = alt.Chart(model).mark_circle(size=90, opacity=0.85).encode(
        x=alt.X("output_tokens:Q", title="Output tokens"),
        y=alt.Y("duration_ms:Q", title="Latency (ms)"),
        color=alt.Color("agent_name:N", title=None, scale=alt.Scale(domain=list(AGENT_COLORS), range=list(AGENT_COLORS.values()))),
        tooltip=["agent_name:N", "model:N", alt.Tooltip("input_tokens:Q", title="in"), alt.Tooltip("output_tokens:Q", title="out"),
                 alt.Tooltip("duration_ms:Q", title="ms", format=",.0f")],
    )
    return style_chart(chart)
