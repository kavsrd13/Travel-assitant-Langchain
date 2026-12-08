"""Local telemetry storage for the travel assistant.

Metadata (agent, tool, status, latency, token counts) is always recorded. Payloads
(prompts, tool arguments and results, model output) are recorded only when
ENABLE_SENSITIVE_DATA is true, and values under secret-like keys are always masked.
"""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import dataclasses
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
from typing import Any
import uuid


_DEFAULT_DB_PATH = Path(__file__).resolve().parent / ".data" / "agent_observability.sqlite3"
_DEFAULT_MAX_PAYLOAD_CHARS = 20_000
_MAX_DEPTH = 8
_REDACTED = "[REDACTED]"
_SECRET_KEY = re.compile(
    r"(api[_-]?key|secret|password|passwd|authorization|credential|bearer|"
    r"(access|auth|refresh|id)[_-]?token|^token$)",
    re.IGNORECASE,
)

_EVENT_COLUMNS: dict[str, str] = {
    "started_at": "TEXT",
    "model": "TEXT",
    "finish_reason": "TEXT",
    "cached_tokens": "INTEGER",
    "reasoning_tokens": "INTEGER",
    "input_message_count": "INTEGER",
    "input_json": "TEXT",
    "output_text": "TEXT",
    "result_json": "TEXT",
    "payload_chars": "INTEGER",
    "requested_tools_json": "TEXT",
    "details_json": "TEXT",
}


def _database_path() -> Path:
    return Path(os.getenv("TELEMETRY_DB_PATH", str(_DEFAULT_DB_PATH))).expanduser()


def database_path() -> Path:
    return _database_path()


def sensitive_data_enabled() -> bool:
    return os.getenv("ENABLE_SENSITIVE_DATA", "").strip().lower() in {"1", "true", "yes", "on"}


def _max_payload_chars() -> int:
    try:
        return max(200, int(os.getenv("TELEMETRY_MAX_PAYLOAD_CHARS", _DEFAULT_MAX_PAYLOAD_CHARS)))
    except ValueError:
        return _DEFAULT_MAX_PAYLOAD_CHARS


def to_plain(value: Any, _depth: int = 0) -> Any:
    """Convert SDK, pydantic and dataclass objects into JSON-friendly values."""
    if _depth > _MAX_DEPTH:
        return str(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): to_plain(item, _depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_plain(item, _depth + 1) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return to_plain(value.model_dump(), _depth + 1)
        except Exception:
            return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_plain(dataclasses.asdict(value), _depth + 1)
    if hasattr(value, "to_dict"):
        try:
            return to_plain(value.to_dict(), _depth + 1)
        except Exception:
            return str(value)
    return str(value)


def sanitize(value: Any, _depth: int = 0) -> Any:
    """Mask values stored under secret-like keys, regardless of capture mode."""
    plain = to_plain(value) if _depth == 0 else value
    if isinstance(plain, dict):
        return {
            key: _REDACTED if _SECRET_KEY.search(key) else sanitize(item, _depth + 1)
            for key, item in plain.items()
        }
    if isinstance(plain, list):
        return [sanitize(item, _depth + 1) for item in plain]
    return plain


def clip_text(text: str | None) -> str | None:
    if text is None:
        return None
    limit = _max_payload_chars()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}… [truncated {len(text) - limit} chars]"


def to_json(value: Any) -> str | None:
    if value is None:
        return None
    text = json.dumps(sanitize(value), ensure_ascii=False, default=str)
    limit = _max_payload_chars()
    if len(text) <= limit:
        return text
    return json.dumps({"_truncated": True, "_total_chars": len(text), "preview": text[:limit]})


def payload_size(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, str):
        return len(value)
    return len(json.dumps(to_plain(value), ensure_ascii=False, default=str))


def _connect() -> sqlite3.Connection:
    path = _database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 10000")
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


@contextmanager
def _connection() -> Iterator[sqlite3.Connection]:
    connection = _connect()
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize_telemetry_store() -> None:
    with _connection() as connection:
        connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                status TEXT NOT NULL,
                model_name TEXT NOT NULL,
                prompt TEXT,
                error_type TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                occurred_at TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                event_type TEXT NOT NULL,
                tool_name TEXT,
                arguments_json TEXT,
                status TEXT NOT NULL,
                error_type TEXT,
                duration_ms REAL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                total_tokens INTEGER
            );
            CREATE INDEX IF NOT EXISTS events_run_id_idx ON events(run_id);
            CREATE INDEX IF NOT EXISTS events_occurred_at_idx ON events(occurred_at);
            """
        )
        existing = {row["name"] for row in connection.execute("PRAGMA table_info(events)")}
        for column, column_type in _EVENT_COLUMNS.items():
            if column not in existing:
                connection.execute(f"ALTER TABLE events ADD COLUMN {column} {column_type}")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def start_run(prompt: str, model_name: str, run_id: str | None = None) -> str:
    initialize_telemetry_store()
    run_id = run_id or str(uuid.uuid4())
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO runs (run_id, started_at, status, model_name, prompt)
            VALUES (?, ?, 'running', ?, ?)
            """,
            (
                run_id,
                _now().isoformat(),
                model_name,
                prompt if sensitive_data_enabled() else None,
            ),
        )
    return run_id


def finish_run(run_id: str, status: str, error_type: str | None = None) -> None:
    if status not in {"completed", "failed"}:
        raise ValueError(f"Unsupported run status: {status}")
    with _connection() as connection:
        connection.execute(
            "UPDATE runs SET finished_at = ?, status = ?, error_type = ? WHERE run_id = ?",
            (_now().isoformat(), status, error_type, run_id),
        )


def record_event(
    *,
    run_id: str,
    agent_name: str,
    event_type: str,
    status: str,
    tool_name: str | None = None,
    arguments: Mapping[str, Any] | None = None,
    result: Any = None,
    output_text: str | None = None,
    input_messages: list[Any] | None = None,
    requested_tools: list[Mapping[str, Any]] | None = None,
    details: Mapping[str, Any] | None = None,
    sensitive_details: Mapping[str, Any] | None = None,
    error_type: str | None = None,
    duration_ms: float | None = None,
    started_at: datetime | None = None,
    occurred_at: datetime | None = None,
    model: str | None = None,
    finish_reason: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    total_tokens: int | None = None,
    cached_tokens: int | None = None,
    reasoning_tokens: int | None = None,
) -> None:
    """Persist one event. Payload arguments are captured only in sensitive mode."""
    capture = sensitive_data_enabled()
    occurred_at = occurred_at or _now()
    if started_at is None:
        started_at = occurred_at - timedelta(milliseconds=duration_ms or 0)

    arguments_json = None
    if arguments is not None:
        plain_arguments = to_plain(arguments)
        arguments_json = to_json(plain_arguments) if capture else json.dumps(
            {key: _REDACTED for key in plain_arguments}
        )

    tools_json = None
    if requested_tools:
        tools_json = to_json(
            [
                {key: value for key, value in to_plain(tool).items() if capture or key != "arguments"}
                for tool in requested_tools
            ]
        )

    merged_details = dict(details or {})
    if capture and sensitive_details:
        merged_details.update(sensitive_details)

    chars = payload_size(result if result is not None else output_text)
    with _connection() as connection:
        connection.execute(
            """
            INSERT INTO events (
                run_id, occurred_at, started_at, agent_name, event_type, tool_name,
                arguments_json, status, error_type, duration_ms, model, finish_reason,
                input_tokens, output_tokens, total_tokens, cached_tokens, reasoning_tokens,
                input_message_count, input_json, output_text, result_json, payload_chars,
                requested_tools_json, details_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                occurred_at.isoformat(),
                started_at.isoformat(),
                agent_name,
                event_type,
                tool_name,
                arguments_json,
                status,
                error_type,
                duration_ms,
                model,
                finish_reason,
                input_tokens,
                output_tokens,
                total_tokens,
                cached_tokens,
                reasoning_tokens,
                len(input_messages) if input_messages is not None else None,
                to_json(input_messages) if capture and input_messages else None,
                clip_text(output_text) if capture else None,
                to_json(result) if capture and result is not None else None,
                chars,
                tools_json,
                to_json(merged_details) if merged_details else None,
            ),
        )


def _since_iso(hours: float | None) -> str | None:
    if hours is None:
        return None
    return (_now() - timedelta(hours=hours)).isoformat()


def get_runs(since_hours: float | None = None, limit: int = 500) -> list[dict[str, Any]]:
    """Runs with per-run aggregates, newest first."""
    initialize_telemetry_store()
    since = _since_iso(since_hours)
    with _connection() as connection:
        rows = connection.execute(
            """
            SELECT r.run_id, r.started_at, r.finished_at, r.status, r.model_name,
                   r.prompt, r.error_type,
                   COALESCE(a.tool_calls, 0) AS tool_calls,
                   COALESCE(a.tool_errors, 0) AS tool_errors,
                   COALESCE(a.model_calls, 0) AS model_calls,
                   COALESCE(a.input_tokens, 0) AS input_tokens,
                   COALESCE(a.output_tokens, 0) AS output_tokens,
                   COALESCE(a.total_tokens, 0) AS total_tokens,
                   COALESCE(a.agents, 0) AS agents
            FROM runs r
            LEFT JOIN (
                SELECT run_id,
                       SUM(event_type = 'tool_call') AS tool_calls,
                       SUM(event_type = 'tool_call' AND status = 'failed') AS tool_errors,
                       SUM(event_type = 'model_call') AS model_calls,
                       SUM(input_tokens) AS input_tokens,
                       SUM(output_tokens) AS output_tokens,
                       SUM(total_tokens) AS total_tokens,
                       COUNT(DISTINCT CASE WHEN event_type IN ('tool_call', 'model_call')
                                           THEN agent_name END) AS agents
                FROM events GROUP BY run_id
            ) a ON a.run_id = r.run_id
            WHERE (? IS NULL OR r.started_at >= ?)
            ORDER BY r.started_at DESC
            LIMIT ?
            """,
            (since, since, limit),
        ).fetchall()
    return [dict(row) for row in rows]


_LITE_COLUMNS = (
    "e.event_id, e.run_id, e.occurred_at, e.started_at, e.agent_name, e.event_type, e.tool_name, "
    "e.status, e.error_type, e.duration_ms, e.model, e.finish_reason, e.input_tokens, "
    "e.output_tokens, e.total_tokens, e.cached_tokens, e.reasoning_tokens, e.payload_chars, "
    "e.input_message_count, "
    "CASE WHEN e.event_type = 'orchestrator' THEN NULL ELSE e.details_json END AS details_json"
)


def get_events(
    run_id: str | None = None,
    since_hours: float | None = None,
    limit: int = 20_000,
    lite: bool = False,
) -> list[dict[str, Any]]:
    """Events in chronological order (the newest `limit` events when truncated).

    `lite` skips the large payload columns, which suits aggregate charts and tables.
    """
    initialize_telemetry_store()
    since = _since_iso(since_hours)
    columns = _LITE_COLUMNS if lite else "e.*"
    with _connection() as connection:
        rows = connection.execute(
            f"""
            SELECT {columns}, r.model_name AS run_model
            FROM events e JOIN runs r ON r.run_id = e.run_id
            WHERE (? IS NULL OR e.run_id = ?) AND (? IS NULL OR e.occurred_at >= ?)
            ORDER BY e.event_id DESC
            LIMIT ?
            """,
            (run_id, run_id, since, since, limit),
        ).fetchall()
    return [dict(row) for row in reversed(rows)]


def get_event(event_id: int) -> dict[str, Any] | None:
    initialize_telemetry_store()
    with _connection() as connection:
        row = connection.execute("SELECT * FROM events WHERE event_id = ?", (event_id,)).fetchone()
    return dict(row) if row else None


def get_recent_runs(limit: int = 100) -> list[dict[str, Any]]:
    return get_runs(limit=limit)


def get_run_events(run_id: str) -> list[dict[str, Any]]:
    return get_events(run_id=run_id)


def database_info() -> dict[str, Any]:
    initialize_telemetry_store()
    path = _database_path()
    with _connection() as connection:
        run_count = connection.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        event_count = connection.execute("SELECT COUNT(*) FROM events").fetchone()[0]
    return {
        "path": str(path),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "runs": run_count,
        "events": event_count,
    }
