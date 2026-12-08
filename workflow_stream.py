"""Adapt LangChain/LangGraph multi-agent workflow events into per-agent messages and telemetry."""

from collections.abc import AsyncIterator
from dataclasses import dataclass, field
import logging
from typing import Any

from telemetry_store import record_event

logger = logging.getLogger(__name__)

SUPERVISOR_NAME = "TravelSupervisor"


@dataclass(slots=True)
class WorkflowEvent:
    """Normalized event emitted by TravelWorkflow.stream()."""

    event_type: str  # "orchestrator" | "agent_message"
    agent_name: str
    text: str | None = None
    final: bool = False
    details: dict[str, Any] = field(default_factory=dict)
    sensitive_details: dict[str, Any] = field(default_factory=dict)


def _record_orchestrator_event(run_id: str, event: WorkflowEvent) -> None:
    try:
        record_event(
            run_id=run_id,
            agent_name=event.agent_name or SUPERVISOR_NAME,
            event_type="orchestrator",
            status="completed",
            details=event.details,
            sensitive_details=event.sensitive_details,
        )
    except Exception:
        logger.exception("Failed to record orchestrator event")


def _record_agent_message(run_id: str, agent_name: str, text: str, final: bool) -> None:
    try:
        record_event(
            run_id=run_id,
            agent_name=agent_name,
            event_type="agent_message",
            status="completed",
            output_text=text,
            details={"final": final},
        )
    except Exception:
        logger.exception("Failed to record agent message")


async def stream_agent_messages(
    workflow: Any,
    task: str,
    run_id: str | None = None,
) -> AsyncIterator[tuple[str, str]]:
    """Yield (agent_name, text) once per completed agent turn and persist telemetry."""
    emitted_final = False
    stream = workflow.stream(task)

    async for event in stream:
        if isinstance(event, WorkflowEvent):
            if event.event_type == "orchestrator":
                if run_id:
                    _record_orchestrator_event(run_id, event)
                continue

            if event.event_type == "agent_message":
                text = (event.text or "").strip()
                if not text:
                    continue
                emitted_final = emitted_final or event.final
                if run_id:
                    _record_agent_message(run_id, event.agent_name, text, event.final)
                yield event.agent_name, text
        elif isinstance(event, tuple) and len(event) == 2:
            agent_name, raw_text = event
            text = (raw_text or "").strip()
            if not text:
                continue
            final = agent_name == SUPERVISOR_NAME
            emitted_final = emitted_final or final
            if run_id:
                _record_agent_message(run_id, agent_name, text, final)
            yield agent_name, text

    if not emitted_final and hasattr(stream, "get_final_response"):
        try:
            final_text = (await stream.get_final_response() or "").strip()
        except Exception:
            logger.exception("Could not read the final workflow response")
            final_text = ""
        if final_text:
            if run_id:
                _record_agent_message(run_id, SUPERVISOR_NAME, final_text, True)
            yield SUPERVISOR_NAME, final_text
