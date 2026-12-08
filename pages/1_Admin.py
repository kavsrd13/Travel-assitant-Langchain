"""Password-protected observability dashboard for the LangChain + Groq travel assistant agents."""

from datetime import datetime
import importlib.metadata as metadata
import json
import os
import platform
import time
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import dashboard_components as ui
from admin_auth import verify_admin_credentials
from telemetry_store import database_info, get_event, get_events, get_runs, sensitive_data_enabled

load_dotenv()

st.set_page_config(page_title="Agent Control Center", page_icon="📊", layout="wide")
st.markdown(ui.DASHBOARD_CSS, unsafe_allow_html=True)

MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 30
TIME_RANGES: dict[str, float | None] = {
    "Last 15 minutes": 0.25,
    "Last hour": 1,
    "Last 24 hours": 24,
    "Last 7 days": 168,
    "All time": None,
}
MAX_TRACE_EVENTS = 400
LOCAL_TZ = datetime.now().astimezone().tzinfo


def require_login() -> None:
    if st.session_state.get("admin_authenticated", False):
        return

    st.markdown(
        '<div class="login-card"><div style="font-size:2.6rem">🛡️</div>'
        "<h2>Agent Control Center</h2>"
        "<p>Sign in to inspect LangChain agent runs, tool calls, messages and Groq token usage.</p></div>",
        unsafe_allow_html=True,
    )
    if not all(os.getenv(name) for name in ("ADMIN_USERNAME", "ADMIN_PASSWORD_HASH", "ADMIN_PASSWORD_SALT")):
        st.error("Admin credentials are not configured. Run `python admin_auth.py` and see the README.")
        st.stop()

    locked_for = st.session_state.get("locked_until", 0) - time.time()
    _, middle, _ = st.columns([1, 1.1, 1])
    with middle:
        if locked_for > 0:
            st.warning(f"Too many failed attempts. Try again in {int(locked_for) + 1}s.")
        with st.form("admin_login"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign in", width="stretch", disabled=locked_for > 0)
        if submitted:
            if verify_admin_credentials(username, password):
                st.session_state.admin_authenticated = True
                st.session_state.failed_logins = 0
                st.rerun()
            failures = st.session_state.get("failed_logins", 0) + 1
            if failures >= MAX_FAILED_LOGINS:
                st.session_state.locked_until = time.time() + LOCKOUT_SECONDS
                failures = 0
            st.session_state.failed_logins = failures
            st.error("Invalid username or password.")
    st.stop()


def chart(spec: Any, empty: str = "Not enough data yet.") -> None:
    if spec is None:
        st.caption(empty)
    else:
        st.altair_chart(spec, theme=None, width="stretch")


def local_time(frame: pd.DataFrame, column: str) -> pd.Series:
    return frame[column].dt.tz_convert(LOCAL_TZ)


def show_payload(raw: Any, empty_hint: str) -> None:
    value = ui.loads(raw)
    if value is None:
        st.caption(empty_hint)
    elif isinstance(value, (dict, list)):
        st.json(value, expanded=2)
    else:
        st.code(str(value), language=None, wrap_lines=True)


CAPTURE_HINT = "Payload not captured. Set ENABLE_SENSITIVE_DATA=true in .env and restart to record it."


def render_event(event: dict[str, Any]) -> None:
    """One trace entry: a header plus the full payloads behind it."""
    kind = event["event_type"]
    with st.container(border=True):
        st.markdown(ui.event_header(event), unsafe_allow_html=True)

        if kind == "tool_call":
            with st.expander("Arguments and result"):
                left, right = st.columns(2)
                with left:
                    st.markdown("**Arguments**")
                    show_payload(event.get("arguments_json"), "No arguments recorded.")
                with right:
                    st.markdown("**Result (tool message)**")
                    show_payload(event.get("result_json"), CAPTURE_HINT)
            details = ui.loads(event.get("details_json"))
            if isinstance(details, dict) and details.get("error_message"):
                st.error(details["error_message"])

        elif kind == "model_call":
            if event.get("output_text"):
                with st.expander("Model output", expanded=False):
                    st.markdown(event["output_text"])
            requested = ui.loads(event.get("requested_tools_json"))
            if requested:
                with st.expander(f"Tool calls requested by the model ({len(requested)})"):
                    st.json(requested, expanded=2)
            messages = ui.loads(event.get("input_json"))
            count = event.get("input_message_count")
            label = f"Prompt sent to the model ({count} messages)" if count is not None else "Prompt sent to the model"
            with st.expander(label):
                if not isinstance(messages, list):
                    st.caption(CAPTURE_HINT)
                else:
                    if len(messages) > 10:
                        st.caption(f"Showing the last 10 of {len(messages)} messages.")
                    for message in messages[-10:]:
                        role = message.get("role", "assistant")
                        with st.chat_message("user" if role == "user" else "assistant"):
                            st.caption(f"{role}{' · ' + message['author'] if message.get('author') else ''}")
                            for part in message.get("parts", []):
                                if part.get("type") == "text":
                                    st.markdown(part.get("text") or "")
                                elif part.get("type") == "function_call":
                                    st.code(f"{part.get('name')}({json.dumps(part.get('arguments'), ensure_ascii=False)})", language="python")
                                elif part.get("type") == "function_result":
                                    st.code(str(part.get("result")), language=None, wrap_lines=True)
            if event.get("status") == "failed":
                details = ui.loads(event.get("details_json"))
                if isinstance(details, dict) and details.get("error_message"):
                    st.error(details["error_message"])

        elif kind == "agent_message":
            details = ui.loads(event.get("details_json")) or {}
            with st.expander("Message", expanded=bool(details.get("final"))):
                if event.get("output_text"):
                    st.markdown(event["output_text"])
                else:
                    st.caption(CAPTURE_HINT)

        elif kind == "orchestrator":
            details = ui.loads(event.get("details_json")) or {}
            if details.get("plan"):
                with st.expander("Plan"):
                    st.markdown(details["plan"])
            if details.get("instruction"):
                st.info(f"Instruction to {details.get('next_speaker') or 'agent'}: {details['instruction']}")
            if details.get("ledger"):
                with st.expander("Progress ledger"):
                    st.json(details["ledger"], expanded=2)


def kpi_rows(runs: pd.DataFrame, events: pd.DataFrame) -> None:
    finished = runs[runs["status"].isin(["completed", "failed"])]
    completed = int((runs["status"] == "completed").sum())
    failed = int((runs["status"] == "failed").sum())
    tools = events[events["event_type"] == "tool_call"]
    models = events[events["event_type"] == "model_call"]
    tool_failures = int((tools["status"] == "failed").sum())
    in_tokens, out_tokens = models["input_tokens"].sum(), models["output_tokens"].sum()
    total_tokens = models["total_tokens"].sum()
    cost = ui.estimate_cost(in_tokens, out_tokens)

    first = st.columns(6)
    cards = [
        ui.kpi("Runs", ui.fmt_int(len(runs)), f"{completed} completed · {failed} failed", ui.ACCENT_PURPLE, "🚀"),
        ui.kpi("Success rate", f"{100 * completed / len(finished):.0f}%" if len(finished) else "—", "finished runs", ui.ACCENT_GREEN, "✅"),
        ui.kpi("Avg run time", ui.fmt_duration(finished["duration_ms"].mean()) if len(finished) else "—", "end to end", ui.ACCENT_CYAN, "⏱"),
        ui.kpi("Tool calls", ui.fmt_int(len(tools)), f"{tool_failures} failed", ui.ACCENT_AMBER, "🛠"),
        ui.kpi("Tokens", ui.fmt_int(total_tokens), f"{ui.fmt_int(in_tokens)} in · {ui.fmt_int(out_tokens)} out", ui.ACCENT_MAGENTA, "🔤"),
        ui.kpi("Est. cost", ui.fmt_cost(cost), "from token prices" if cost is not None else "set MODEL_*_PRICE_PER_1M", ui.ACCENT_PINK, "💵"),
    ]
    for column, card in zip(first, cards):
        column.markdown(card, unsafe_allow_html=True)

    st.write("")
    second = st.columns(6)
    cards = [
        ui.kpi("Model calls", ui.fmt_int(len(models)), f"{ui.fmt_int(models['cached_tokens'].sum())} cached tokens", ui.ACCENT_PURPLE, "🧠"),
        ui.kpi("Avg model latency", ui.fmt_duration(models["duration_ms"].mean()), "per model call", ui.ACCENT_CYAN, "⚡"),
        ui.kpi("Avg tool latency", ui.fmt_duration(tools["duration_ms"].mean()), "per tool call", ui.ACCENT_AMBER, "🔧"),
        ui.kpi("Tool failure rate", f"{100 * tool_failures / len(tools):.1f}%" if len(tools) else "—", "incl. errors returned by tools", ui.ACCENT_PINK, "⚠️"),
        ui.kpi("Active agents", ui.fmt_int(events[events["event_type"].isin(["model_call", "tool_call"])]["agent_name"].nunique()), "in this window", ui.ACCENT_GREEN, "🤖"),
        ui.kpi("Tokens / run", ui.fmt_int(total_tokens / len(runs)) if len(runs) else "—", "average", ui.ACCENT_BLUE, "📊"),
    ]
    for column, card in zip(second, cards):
        column.markdown(card, unsafe_allow_html=True)


def overview_tab(runs: pd.DataFrame, events: pd.DataFrame, tools: pd.DataFrame, agents: pd.DataFrame) -> None:
    left, right = st.columns([2, 1])
    with left:
        st.markdown(ui.section("Token usage over time", "Input and output tokens reported by Groq"), unsafe_allow_html=True)
        chart(ui.tokens_over_time_chart(events), "No model calls with token usage in this window.")
    with right:
        st.markdown(ui.section("Run outcomes"), unsafe_allow_html=True)
        chart(ui.run_status_chart(runs))

    left, right = st.columns(2)
    with left:
        st.markdown(ui.section("Tool usage", "Calls per tool, split by outcome"), unsafe_allow_html=True)
        chart(ui.tool_usage_chart(tools), "No tool calls in this window.")
    with right:
        st.markdown(ui.section("Tool latency", "Bar = average, pink tick = 95th percentile"), unsafe_allow_html=True)
        chart(ui.latency_chart(tools), "No tool calls in this window.")

    left, right = st.columns(2)
    with left:
        st.markdown(ui.section("Tokens by agent"), unsafe_allow_html=True)
        chart(ui.agent_tokens_chart(agents), "No token usage in this window.")
    with right:
        st.markdown(ui.section("Recent runs"), unsafe_allow_html=True)
        recent = runs.head(8)
        st.dataframe(
            pd.DataFrame(
                {
                    "Started": local_time(recent, "started_at"),
                    "Status": recent["status"],
                    "Duration": recent["duration_ms"].map(ui.fmt_duration),
                    "Tools": recent["tool_calls"],
                    "Tokens": recent["total_tokens"],
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={"Started": st.column_config.DatetimeColumn(format="DD MMM, HH:mm:ss")},
        )

    failures = events[events["status"] == "failed"].tail(10).iloc[::-1]
    st.markdown(ui.section("Recent failures", "Failed model calls and tool calls, including errors returned by tools"), unsafe_allow_html=True)
    if failures.empty:
        st.markdown(ui.notice("No failures in this window.", ok=True), unsafe_allow_html=True)
    else:
        st.dataframe(
            pd.DataFrame(
                {
                    "When": local_time(failures, "occurred_at"),
                    "Agent": failures["agent_name"],
                    "Event": failures["event_type"],
                    "Tool": failures["tool_name"],
                    "Error": failures["error_type"],
                    "Latency": failures["duration_ms"].map(ui.fmt_duration),
                }
            ),
            hide_index=True,
            width="stretch",
            column_config={"When": st.column_config.DatetimeColumn(format="DD MMM, HH:mm:ss")},
        )


def run_explorer_tab(runs: pd.DataFrame) -> None:
    labels: dict[str, str] = {}
    for run in runs.itertuples():
        stamp = ui.fmt_time(run.started_at)
        summary = (run.prompt or "")[:60] or run.run_id[:8]
        icon = {"completed": "🟢", "failed": "🔴"}.get(run.status, "🟡")
        labels[f"{icon} {stamp} · {summary}"] = run.run_id
    chosen = st.selectbox("Select a run", list(labels))
    run_id = labels[chosen]
    run = runs[runs["run_id"] == run_id].iloc[0]
    events = get_events(run_id=run_id)
    frame = ui.events_frame(events)

    cards = [
        ui.kpi("Status", str(run["status"]).title(), str(run["error_type"] or "no errors"), ui.STATUS_COLORS.get(run["status"], ui.ACCENT_AMBER), "📌"),
        ui.kpi("Duration", ui.fmt_duration(run["duration_ms"]), "start to finish", ui.ACCENT_CYAN, "⏱"),
        ui.kpi("Model calls", ui.fmt_int(run["model_calls"]), str(run["model_name"]), ui.ACCENT_PURPLE, "🧠"),
        ui.kpi("Tool calls", ui.fmt_int(run["tool_calls"]), f"{int(run['tool_errors'])} failed", ui.ACCENT_AMBER, "🛠"),
        ui.kpi("Tokens", ui.fmt_int(run["total_tokens"]), f"{ui.fmt_int(run['input_tokens'])} in · {ui.fmt_int(run['output_tokens'])} out", ui.ACCENT_MAGENTA, "🔤"),
        ui.kpi("Agents involved", ui.fmt_int(run["agents"]), "with model or tool activity", ui.ACCENT_GREEN, "🤖"),
    ]
    for column, card in zip(st.columns(6), cards):
        column.markdown(card, unsafe_allow_html=True)

    if run["prompt"]:
        with st.expander("Prompt"):
            st.write(run["prompt"])

    st.markdown(ui.section("Execution timeline", "Every model call and tool call, by agent — failed calls are outlined in red"), unsafe_allow_html=True)
    chart(ui.timeline_chart(frame), "This run has no timed model or tool calls.")

    st.markdown(ui.section("Execution trace", "Everything that happened, in order — expand an entry for its full payload"), unsafe_allow_html=True)
    if not events:
        st.info("This run has no recorded events.")
        return
    left, right = st.columns(2)
    kinds = sorted({event["event_type"] for event in events})
    with left:
        selected_kinds = st.multiselect(
            "Event types", kinds, default=kinds, format_func=lambda kind: ui.EVENT_META.get(kind, ("", kind, ""))[1]
        )
    agent_names = sorted({event["agent_name"] for event in events})
    with right:
        selected_agents = st.multiselect("Agents", agent_names, default=agent_names)
    shown = [e for e in events if e["event_type"] in selected_kinds and e["agent_name"] in selected_agents]
    if len(shown) > MAX_TRACE_EVENTS:
        st.caption(f"Showing the first {MAX_TRACE_EVENTS} of {len(shown)} events.")
    for event in shown[:MAX_TRACE_EVENTS]:
        render_event(event)


def tools_tab(events: pd.DataFrame, tools: pd.DataFrame) -> None:
    if tools.empty:
        st.info("No tool calls in this window.")
        return
    descriptions: dict[str, str] = {}
    for row in events[events["event_type"] == "tool_call"].itertuples():
        details = ui.loads(row.details_json)
        if isinstance(details, dict) and details.get("description"):
            descriptions[row.tool_name] = details["description"]

    st.markdown(ui.section("Tools at a glance", "Success rate and latency for every tool the agents have called"), unsafe_allow_html=True)
    top = tools.head(9)
    peak = int(top["calls"].max())
    for start in range(0, len(top), 3):
        for column, (_, row) in zip(st.columns(3), top.iloc[start : start + 3].iterrows()):
            column.markdown(ui.tool_card(row, descriptions.get(row["tool"]), peak), unsafe_allow_html=True)
        st.write("")

    st.markdown(ui.section("Tool statistics"), unsafe_allow_html=True)
    st.dataframe(
        tools,
        hide_index=True,
        width="stretch",
        column_config={
            "tool": "Tool",
            "calls": st.column_config.NumberColumn("Calls"),
            "failures": st.column_config.NumberColumn("Failures"),
            "success_rate": st.column_config.ProgressColumn("Success", min_value=0, max_value=100, format="%.0f%%"),
            "avg_ms": st.column_config.NumberColumn("Avg ms", format="%.0f"),
            "p95_ms": st.column_config.NumberColumn("p95 ms", format="%.0f"),
            "max_ms": st.column_config.NumberColumn("Max ms", format="%.0f"),
            "avg_chars": st.column_config.NumberColumn("Avg result chars", format="%.0f"),
            "agents": "Used by",
        },
    )

    st.markdown(ui.section("Tool call log", "Select a row to inspect that call's arguments and result"), unsafe_allow_html=True)
    left, right = st.columns([3, 1])
    with left:
        names = sorted(tools["tool"])
        chosen = st.multiselect("Tools", names, default=names)
    with right:
        only_failed = st.toggle("Only failed", value=False)
    log = events[(events["event_type"] == "tool_call") & events["tool_name"].isin(chosen)]
    if only_failed:
        log = log[log["status"] == "failed"]
    log = log.sort_values("occurred_at", ascending=False).head(500).reset_index(drop=True)
    table = pd.DataFrame(
        {
            "When": local_time(log, "occurred_at"),
            "Agent": log["agent_name"],
            "Tool": log["tool_name"],
            "Status": log["status"].map({"completed": "✅ completed", "failed": "❌ failed"}),
            "Latency (ms)": log["duration_ms"],
            "Result chars": log["payload_chars"],
            "Error": log["error_type"],
            "Run": log["run_id"].str[:8],
        }
    )
    selection = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="tool_log",
        column_config={
            "When": st.column_config.DatetimeColumn(format="DD MMM, HH:mm:ss"),
            "Latency (ms)": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    rows = selection.selection.rows
    if rows and rows[0] < len(log):
        event = get_event(int(log.loc[rows[0], "event_id"]))
        if event:
            render_event(event)


def agents_tab(events: pd.DataFrame, agents: pd.DataFrame) -> None:
    if agents.empty:
        st.info("No agent activity in this window.")
        return
    st.markdown(ui.section("Agent roster", "What each agent did in this window"), unsafe_allow_html=True)
    for start in range(0, len(agents), 3):
        for column, (_, row) in zip(st.columns(3), agents.iloc[start : start + 3].iterrows()):
            color = ui.agent_color(row["agent"])
            failures = int(row["tool_failures"])
            column.markdown(
                f'<div class="tool-card" style="--c:{color}">'
                f'<div class="name">{ui.AGENT_ICONS.get(row["agent"], "🤖")} {ui.esc(row["agent"])}</div>'
                f'<div class="desc">{ui.esc(row["tools"] or "No tools called")}</div>'
                f'<div class="metric-row">'
                f'<div class="metric"><b>{ui.fmt_int(row["model_calls"])}</b><span>model calls</span></div>'
                f'<div class="metric"><b>{ui.fmt_int(row["tool_calls"])}</b><span>tool calls</span></div>'
                f'<div class="metric"><b>{ui.fmt_int(row["total_tokens"])}</b><span>tokens</span></div>'
                f'<div class="metric"><b>{failures}</b><span>failures</span></div></div>'
                f'<div class="bar"><div style="width:{100 * row["total_tokens"] / max(agents["total_tokens"].max(), 1):.0f}%"></div></div></div>',
                unsafe_allow_html=True,
            )
        st.write("")

    left, right = st.columns(2)
    with left:
        st.markdown(ui.section("Which agent calls which tool"), unsafe_allow_html=True)
        chart(ui.agent_tool_heatmap(events), "No tool calls in this window.")
    with right:
        st.markdown(ui.section("Tokens by agent"), unsafe_allow_html=True)
        chart(ui.agent_tokens_chart(agents), "No token usage in this window.")

    st.dataframe(
        agents,
        hide_index=True,
        width="stretch",
        column_config={
            "agent": "Agent", "model_calls": "Model calls", "tool_calls": "Tool calls",
            "tool_failures": "Tool failures", "input_tokens": "Input tokens",
            "output_tokens": "Output tokens", "total_tokens": "Total tokens",
            "avg_model_ms": st.column_config.NumberColumn("Avg model ms", format="%.0f"),
            "avg_tool_ms": st.column_config.NumberColumn("Avg tool ms", format="%.0f"),
            "tools": "Tools used", "messages": "Messages",
        },
    )


def models_tab(events: pd.DataFrame) -> None:
    models = events[events["event_type"] == "model_call"]
    if models.empty:
        st.info("No model calls in this window.")
        return
    left, right = st.columns([2, 1])
    with left:
        st.markdown(ui.section("Latency vs output size", "Each dot is one model call"), unsafe_allow_html=True)
        chart(ui.model_latency_chart(events))
    with right:
        st.markdown(ui.section("Finish reasons"), unsafe_allow_html=True)
        reasons = models["finish_reason"].fillna("unknown").value_counts().rename_axis("reason").reset_index(name="calls")
        st.dataframe(reasons, hide_index=True, width="stretch")
        missing = int(models["total_tokens"].isna().sum())
        if missing:
            st.markdown(ui.notice(f"{missing} model calls reported no token usage."), unsafe_allow_html=True)

    st.markdown(ui.section("Model call log", "Select a row to read the prompt and output"), unsafe_allow_html=True)
    log = models.sort_values("occurred_at", ascending=False).head(500).reset_index(drop=True)
    seconds = (log["duration_ms"] / 1000).where(log["duration_ms"] > 0)
    table = pd.DataFrame(
        {
            "When": local_time(log, "occurred_at"),
            "Agent": log["agent_name"],
            "Model": log["model"].fillna(log["run_model"]),
            "In": log["input_tokens"],
            "Out": log["output_tokens"],
            "Total": log["total_tokens"],
            "Cached": log["cached_tokens"],
            "Reasoning": log["reasoning_tokens"],
            "Latency (ms)": log["duration_ms"],
            "Tokens/s": log["output_tokens"] / seconds,
            "Finish": log["finish_reason"],
            "Status": log["status"].map({"completed": "✅", "failed": "❌"}),
        }
    )
    selection = st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        on_select="rerun",
        selection_mode="single-row",
        key="model_log",
        column_config={
            "When": st.column_config.DatetimeColumn(format="DD MMM, HH:mm:ss"),
            "Latency (ms)": st.column_config.NumberColumn(format="%.0f"),
            "Tokens/s": st.column_config.NumberColumn(format="%.0f"),
        },
    )
    rows = selection.selection.rows
    if rows and rows[0] < len(log):
        event = get_event(int(log.loc[rows[0], "event_id"]))
        if event:
            render_event(event)


def system_tab(runs: pd.DataFrame, events: pd.DataFrame) -> None:
    info = database_info()
    capture = sensitive_data_enabled()
    st.markdown(
        ui.notice(
            "Payload capture is ON: prompts, tool arguments, tool results and model output are stored locally. Secret-like keys are always masked."
            if capture
            else "Payload capture is OFF: only metadata and token counts are stored. Set ENABLE_SENSITIVE_DATA=true in .env to record tool arguments, tool results and messages.",
            ok=capture,
        ),
        unsafe_allow_html=True,
    )

    def version(package: str) -> str:
        try:
            return metadata.version(package)
        except metadata.PackageNotFoundError:
            return "not installed"

    left, right = st.columns(2)
    with left:
        st.markdown(ui.section("Telemetry store"), unsafe_allow_html=True)
        st.dataframe(
            pd.DataFrame(
                {
                    "Setting": ["Database", "Size", "Runs stored", "Events stored", "Max payload chars"],
                    "Value": [
                        info["path"], ui.fmt_bytes(info["size_bytes"]), f"{info['runs']:,}", f"{info['events']:,}",
                        os.getenv("TELEMETRY_MAX_PAYLOAD_CHARS", "20000"),
                    ],
                }
            ),
            hide_index=True, width="stretch",
        )
    with right:
        st.markdown(ui.section("Runtime and exporters"), unsafe_allow_html=True)
        otlp = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT") or os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
        prices = ui.pricing()
        st.dataframe(
            pd.DataFrame(
                {
                    "Setting": [
                        "Python", "langchain", "langchain-core", "langchain-groq", "langgraph",
                        "OTLP endpoint", "Console exporters", "Token pricing (USD / 1M in, out)",
                    ],
                    "Value": [
                        platform.python_version(),
                        version("langchain"),
                        version("langchain-core"),
                        version("langchain-groq"),
                        version("langgraph"),
                        otlp or "not configured",
                        os.getenv("ENABLE_CONSOLE_EXPORTERS", "false"),
                        f"{prices[0]} / {prices[1]}" if prices else "not configured",
                    ],
                }
            ),
            hide_index=True, width="stretch",
        )

    st.markdown(ui.section("Export", "Download what is currently shown (payloads included only when capture is on)"), unsafe_allow_html=True)
    export_runs = runs.assign(started_at=runs["started_at"].astype(str), finished_at=runs["finished_at"].astype(str))
    columns = st.columns(2)
    columns[0].download_button("⬇️ Runs (CSV)", export_runs.to_csv(index=False), "agent_runs.csv", "text/csv", width="stretch")
    export_events = events.assign(occurred_at=events["occurred_at"].astype(str), started_at=events["started_at"].astype(str))
    columns[1].download_button("⬇️ Events (CSV)", export_events.to_csv(index=False), "agent_events.csv", "text/csv", width="stretch")


def dashboard(hours: float | None, statuses: list[str], live: bool) -> None:
    runs = ui.runs_frame(get_runs(since_hours=hours))
    st.markdown(
        ui.hero("Agent Control Center", "Observability for the LangChain + Groq Travel Assistant multi-agent system", live),
        unsafe_allow_html=True,
    )
    if runs.empty:
        st.markdown(ui.notice("No agent runs recorded in this window yet. Plan a trip in the main app, then come back."), unsafe_allow_html=True)
        return

    runs = runs[runs["status"].isin(statuses)]
    events = ui.events_frame(get_events(since_hours=hours, lite=True))
    events = events[events["run_id"].isin(runs["run_id"])]
    agent_names = sorted(events["agent_name"].unique())
    selected = st.multiselect("Filter by agent", agent_names, default=[], placeholder="All agents")
    if selected:
        events = events[events["agent_name"].isin(selected)]
    if runs.empty:
        st.info("No runs match the selected statuses.")
        return

    if not sensitive_data_enabled():
        st.markdown(
            ui.notice("Payload capture is off, so tool arguments, tool results and messages are hidden. Set ENABLE_SENSITIVE_DATA=true in .env to see them."),
            unsafe_allow_html=True,
        )

    kpi_rows(runs, events)
    tools = ui.tool_summary(events)
    agents = ui.agent_summary(events)

    tab_overview, tab_runs, tab_tools, tab_agents, tab_models, tab_system = st.tabs(
        ["📈 Overview", "🧭 Run explorer", "🛠 Tool calls", "🤖 Agents", "🧠 Model calls", "⚙️ System"]
    )
    with tab_overview:
        overview_tab(runs, events, tools, agents)
    with tab_runs:
        run_explorer_tab(runs)
    with tab_tools:
        tools_tab(events, tools)
    with tab_agents:
        agents_tab(events, agents)
    with tab_models:
        models_tab(events)
    with tab_system:
        system_tab(runs, events)


require_login()

with st.sidebar:
    st.markdown("### 🛡️ Control Center")
    range_label = st.selectbox("Time range", list(TIME_RANGES), index=2)
    status_filter = st.multiselect("Run status", ["completed", "failed", "running"], default=["completed", "failed", "running"])
    live_refresh = st.toggle("Live refresh (every 5 s)", value=False)
    if st.button("🔄 Refresh now", width="stretch"):
        st.rerun()
    st.divider()
    st.caption("🔓 Payload capture on" if sensitive_data_enabled() else "🔒 Payload capture off")
    if st.button("Sign out", key="admin_sign_out", width="stretch"):
        st.session_state.admin_authenticated = False
        st.rerun()

render = st.fragment(run_every=5)(dashboard) if live_refresh else dashboard
render(TIME_RANGES[range_label], status_filter, live_refresh)
