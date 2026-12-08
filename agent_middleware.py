"""LangChain AgentMiddleware implementations that record tool calls and model usage."""

from collections.abc import Awaitable, Callable, Mapping
from datetime import datetime, timezone
import json
import logging
import time
from typing import Any

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command

from telemetry_store import clip_text, record_event, to_plain

logger = logging.getLogger(__name__)


def _safe_record(**kwargs: Any) -> None:
    """Telemetry must never break an agent run."""
    try:
        record_event(**kwargs)
    except Exception:
        logger.exception("Failed to record telemetry event")


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) to plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, Mapping) and item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
        return "".join(chunks)
    return str(content)


def _parse_tool_payload(content: Any) -> Any:
    """Parse JSON tool output strings back into structured Python values when possible."""
    if isinstance(content, str):
        stripped = content.strip()
        if stripped.startswith(("{", "[")):
            try:
                return json.loads(stripped)
            except ValueError:
                return content
    return content


def summarize_message(message: BaseMessage | Mapping[str, Any]) -> dict[str, Any]:
    """Convert a LangChain message into the dashboard's compact prompt-inspector schema."""
    if isinstance(message, Mapping):
        role = str(message.get("role", ""))
        author = message.get("name")
        content = message.get("content", "")
        tool_calls = message.get("tool_calls") or []
        tool_call_id = message.get("tool_call_id")
    else:
        role_map = {
            "human": "user",
            "ai": "assistant",
            "system": "system",
            "tool": "tool",
        }
        raw_type = getattr(message, "type", "")
        role = role_map.get(raw_type, str(raw_type))
        author = getattr(message, "name", None)
        content = getattr(message, "content", "")
        tool_calls = getattr(message, "tool_calls", None) or []
        tool_call_id = getattr(message, "tool_call_id", None)

    parts: list[dict[str, Any]] = []
    if role == "tool":
        parts.append(
            {
                "type": "function_result",
                "call_id": tool_call_id,
                "result": clip_text(str(to_plain(_extract_text(content)))),
            }
        )
    else:
        text = _extract_text(content)
        if text:
            parts.append({"type": "text", "text": clip_text(text)})
        for call in tool_calls:
            if isinstance(call, Mapping):
                parts.append(
                    {
                        "type": "function_call",
                        "name": call.get("name"),
                        "call_id": call.get("id"),
                        "arguments": to_plain(call.get("args")),
                    }
                )

    return {
        "role": role,
        "author": author,
        "parts": parts,
    }


def summarize_model_response(response: ModelResponse | Any) -> dict[str, Any]:
    """Extract text, requested tools, model metadata, and token counts from a ModelResponse."""
    messages = list(getattr(response, "result", None) or [])
    requested_tools: list[dict[str, Any]] = []
    texts: list[str] = []
    model_name: str | None = None
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None

    for msg in messages:
        if isinstance(msg, AIMessage) or getattr(msg, "type", None) == "ai":
            text = _extract_text(getattr(msg, "content", ""))
            if text:
                texts.append(text)
            for call in getattr(msg, "tool_calls", None) or []:
                if isinstance(call, Mapping):
                    requested_tools.append(
                        {
                            "name": call.get("name"),
                            "call_id": call.get("id"),
                            "arguments": to_plain(call.get("args")),
                        }
                    )

            resp_meta = getattr(msg, "response_metadata", None) or {}
            if isinstance(resp_meta, Mapping):
                model_name = model_name or resp_meta.get("model_name") or resp_meta.get("model")
                if resp_meta.get("finish_reason") is not None:
                    finish_reason = str(resp_meta.get("finish_reason"))

            usage = getattr(msg, "usage_metadata", None)
            if isinstance(usage, Mapping):
                in_tok = _int_or_none(usage.get("input_tokens"))
                out_tok = _int_or_none(usage.get("output_tokens"))
                tot_tok = _int_or_none(usage.get("total_tokens"))
                if in_tok is not None:
                    input_tokens = (input_tokens or 0) + in_tok
                if out_tok is not None:
                    output_tokens = (output_tokens or 0) + out_tok
                if tot_tok is not None:
                    total_tokens = (total_tokens or 0) + tot_tok

                in_details = usage.get("input_token_details")
                if isinstance(in_details, Mapping):
                    cache_read = _int_or_none(in_details.get("cache_read"))
                    if cache_read is not None:
                        cached_tokens = (cached_tokens or 0) + cache_read

                out_details = usage.get("output_token_details")
                if isinstance(out_details, Mapping):
                    reasoning = _int_or_none(out_details.get("reasoning"))
                    if reasoning is not None:
                        reasoning_tokens = (reasoning_tokens or 0) + reasoning
            elif isinstance(resp_meta, Mapping) and isinstance(resp_meta.get("token_usage"), Mapping):
                raw_usage = resp_meta["token_usage"]
                in_tok = _int_or_none(raw_usage.get("prompt_tokens") or raw_usage.get("input_tokens"))
                out_tok = _int_or_none(raw_usage.get("completion_tokens") or raw_usage.get("output_tokens"))
                tot_tok = _int_or_none(raw_usage.get("total_tokens"))
                if in_tok is not None:
                    input_tokens = (input_tokens or 0) + in_tok
                if out_tok is not None:
                    output_tokens = (output_tokens or 0) + out_tok
                if tot_tok is not None:
                    total_tokens = (total_tokens or 0) + tot_tok

    combined_text = "\n".join(texts).strip() or None
    return {
        "text": combined_text,
        "model": str(model_name) if model_name else None,
        "finish_reason": finish_reason,
        "requested_tools": requested_tools,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cached_tokens": cached_tokens,
        "reasoning_tokens": reasoning_tokens,
    }


def _reported_error(result: Any) -> str | None:
    """The bundled tools return {"error": ...} instead of raising; surface that as a failure."""
    payload = result.content if isinstance(result, ToolMessage) else result
    plain = to_plain(_parse_tool_payload(payload))
    if isinstance(plain, list) and plain:
        plain = plain[0]
    if isinstance(plain, dict) and plain.get("error"):
        return str(plain["error"])[:300]
    if isinstance(result, ToolMessage) and getattr(result, "status", None) == "error":
        return str(result.content)[:300]
    return None


def _ensure_nonempty_tool_message(result: Any) -> Any:
    """Groq rejects role='tool' messages whose content is an empty list or empty string."""
    if isinstance(result, ToolMessage):
        content = result.content
        if content is None or content == "" or (isinstance(content, list) and len(content) == 0):
            replacement = "[]" if isinstance(content, list) else "(empty)"
            return result.model_copy(update={"content": replacement})
    return result


class ToolAuditMiddleware(AgentMiddleware):
    """LangChain AgentMiddleware that records each tool call with arguments, result, latency, and outcome."""

    def __init__(self, *, run_id: str, agent_name: str) -> None:
        super().__init__()
        self.run_id = run_id
        self.agent_name = agent_name

    def _prepare_common(self, request: ToolCallRequest) -> tuple[datetime, float, dict[str, Any], dict[str, Any]]:
        started_at = datetime.now(timezone.utc)
        started = time.perf_counter()
        tool_call = request.tool_call or {}
        tool_name = tool_call.get("name") or getattr(request.tool, "name", None) or "unknown_tool"
        arguments = to_plain(tool_call.get("args"))
        details = {"description": getattr(request.tool, "description", None)}
        common = {
            "run_id": self.run_id,
            "agent_name": self.agent_name,
            "event_type": "tool_call",
            "tool_name": tool_name,
            "arguments": arguments if isinstance(arguments, Mapping) else {"raw": arguments},
            "started_at": started_at,
        }
        return started_at, started, details, common

    def _record_result(self, started: float, details: dict[str, Any], common: dict[str, Any], result: Any) -> None:
        raw_content = result.content if isinstance(result, ToolMessage) else result
        parsed_result = _parse_tool_payload(raw_content)
        reported_error = _reported_error(result)
        _safe_record(
            **common,
            status="failed" if reported_error else "completed",
            error_type="ToolReportedError" if reported_error else None,
            details={**details, "error_message": reported_error} if reported_error else details,
            result=parsed_result,
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    def _record_failure(self, started: float, details: dict[str, Any], common: dict[str, Any], error: Exception) -> None:
        _safe_record(
            **common,
            status="failed",
            error_type=type(error).__name__,
            details={**details, "error_message": str(error)[:300]},
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        _, started, details, common = self._prepare_common(request)
        try:
            result = handler(request)
        except Exception as error:
            self._record_failure(started, details, common, error)
            raise
        result = _ensure_nonempty_tool_message(result)
        self._record_result(started, details, common, result)
        return result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        _, started, details, common = self._prepare_common(request)
        try:
            result = await handler(request)
        except Exception as error:
            self._record_failure(started, details, common, error)
            raise
        result = _ensure_nonempty_tool_message(result)
        self._record_result(started, details, common, result)
        return result


class TokenUsageMiddleware(AgentMiddleware):
    """LangChain AgentMiddleware that records every model call with prompt, output, latency, and token usage."""

    def __init__(self, *, run_id: str, agent_name: str) -> None:
        super().__init__()
        self.run_id = run_id
        self.agent_name = agent_name

    def _input_messages(self, request: ModelRequest) -> list[dict[str, Any]]:
        messages: list[Any] = []
        if getattr(request, "system_message", None) is not None:
            messages.append(request.system_message)
        messages.extend(getattr(request, "messages", None) or [])
        return [summarize_message(message) for message in messages]

    def _record_success(
        self,
        started_at: datetime,
        started: float,
        input_messages: list[dict[str, Any]],
        response: ModelResponse,
    ) -> None:
        summary = summarize_model_response(response)
        _safe_record(
            run_id=self.run_id,
            agent_name=self.agent_name,
            event_type="model_call",
            status="completed",
            started_at=started_at,
            duration_ms=(time.perf_counter() - started) * 1000,
            input_messages=input_messages,
            output_text=summary["text"],
            requested_tools=summary["requested_tools"],
            model=summary["model"],
            finish_reason=summary["finish_reason"],
            input_tokens=summary["input_tokens"],
            output_tokens=summary["output_tokens"],
            total_tokens=summary["total_tokens"],
            cached_tokens=summary["cached_tokens"],
            reasoning_tokens=summary["reasoning_tokens"],
        )

    def _record_failure(
        self,
        started_at: datetime,
        started: float,
        input_messages: list[dict[str, Any]],
        error: Exception,
    ) -> None:
        _safe_record(
            run_id=self.run_id,
            agent_name=self.agent_name,
            event_type="model_call",
            status="failed",
            started_at=started_at,
            error_type=type(error).__name__,
            details={"error_message": str(error)[:300]},
            input_messages=input_messages,
            duration_ms=(time.perf_counter() - started) * 1000,
        )

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        started_at = datetime.now(timezone.utc)
        started = time.perf_counter()
        input_messages = self._input_messages(request)
        try:
            response = handler(request)
        except Exception as error:
            self._record_failure(started_at, started, input_messages, error)
            raise
        self._record_success(started_at, started, input_messages, response)
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        started_at = datetime.now(timezone.utc)
        started = time.perf_counter()
        input_messages = self._input_messages(request)
        try:
            response = await handler(request)
        except Exception as error:
            self._record_failure(started_at, started, input_messages, error)
            raise
        self._record_success(started_at, started, input_messages, response)
        return response
