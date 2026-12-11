"""LangChain + Groq multi-agent travel planning workflow using the Supervisor/Subagents pattern."""

import asyncio
from collections.abc import AsyncIterator
import contextvars
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import Field
from typing_extensions import Annotated

from agent_middleware import TokenUsageMiddleware, ToolAuditMiddleware, _extract_text
from agents.cost_calculator import calculate_trip_cost
from agents.flightsearch import search_flights
from agents.hotels import search_hotels
from agents.itinerary_generator import generate_itinerary
from agents.sightseeing import search_sightseeing
from agents.tripadvisor import search_tripadvisor
from workflow_stream import SUPERVISOR_NAME, WorkflowEvent

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

_active_queue: contextvars.ContextVar[asyncio.Queue[WorkflowEvent | None] | None] = (
    contextvars.ContextVar("_active_queue", default=None)
)
_active_semaphore: contextvars.ContextVar[asyncio.Semaphore | None] = (
    contextvars.ContextVar("_active_semaphore", default=None)
)


def create_groq_model(
    api_key: str,
    model_name: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.1,
) -> ChatGroq:
    """Create a configured ChatGroq chat model with automatic retries for transient rate limits."""
    return ChatGroq(
        model=model_name,
        groq_api_key=api_key,
        temperature=temperature,
        max_retries=4,
    )


def _extract_final_ai_text(messages: list[Any]) -> str:
    """Return the final non-empty assistant response text from a LangGraph message list."""
    for message in reversed(messages):
        if isinstance(message, AIMessage) or getattr(message, "type", None) == "ai":
            text = _extract_text(getattr(message, "content", "")).strip()
            if text:
                return text
    return ""


async def _emit_event(event: WorkflowEvent) -> None:
    queue = _active_queue.get()
    if queue is not None:
        await queue.put(event)


class TravelWorkflow:
    """Runnable multi-agent travel planning workflow backed by LangChain agents and ChatGroq."""

    def __init__(self, supervisor: Any, model_name: str) -> None:
        self.supervisor = supervisor
        self.model_name = model_name

    async def stream(self, task: str) -> AsyncIterator[WorkflowEvent]:
        """Execute the supervisor workflow and yield normalized WorkflowEvent objects as subagents finish."""
        queue: asyncio.Queue[WorkflowEvent | None] = asyncio.Queue()
        semaphore = asyncio.Semaphore(1)
        q_token = _active_queue.set(queue)
        s_token = _active_semaphore.set(semaphore)

        async def _run() -> None:
            try:
                await queue.put(
                    WorkflowEvent(
                        event_type="orchestrator",
                        agent_name=SUPERVISOR_NAME,
                        details={"kind": "plan_created"},
                        sensitive_details={
                            "plan": (
                                "1. Delegate flight, hotel, sightseeing, and TripAdvisor searches\n"
                                "2. Calculate total trip budget with CostCalculatorAgent\n"
                                "3. Compile day-by-day itinerary with ItineraryAgent\n"
                                "4. generate a pdf report with all the findings and suggestion for the traveller"
                            )
                        },
                    )
                )
                result = await self.supervisor.ainvoke(
                    {"messages": [{"role": "user", "content": task}]},
                    config={"recursion_limit": 40},
                )
                final_text = _extract_final_ai_text(result.get("messages", []))
                await queue.put(
                    WorkflowEvent(
                        event_type="orchestrator",
                        agent_name=SUPERVISOR_NAME,
                        details={
                            "kind": "workflow_completed",
                            "request_satisfied": True,
                            "in_loop": False,
                            "making_progress": True,
                            "next_speaker": SUPERVISOR_NAME,
                        },
                        sensitive_details={"instruction": "Present the final consolidated travel report."},
                    )
                )
                if final_text:
                    await queue.put(
                        WorkflowEvent(
                            event_type="agent_message",
                            agent_name=SUPERVISOR_NAME,
                            text=final_text,
                            final=True,
                        )
                    )
            finally:
                await queue.put(None)

        runner = asyncio.create_task(_run())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
            await runner
        finally:
            if not runner.done():
                runner.cancel()
            _active_queue.reset(q_token)
            _active_semaphore.reset(s_token)


def build_travel_workflow(
    *,
    api_key: str = "",
    model_name: str = DEFAULT_GROQ_MODEL,
    run_id: str,
    model: BaseChatModel | None = None,
) -> TravelWorkflow:
    """Build the LangChain multi-agent travel workflow using Groq (or a provided BaseChatModel)."""
    llm = model or create_groq_model(api_key=api_key, model_name=model_name)

    def make_specialist(name: str, system_prompt: str, tools: list[Any]):
        return create_agent(
            model=llm,
            tools=tools,
            system_prompt=system_prompt,
            middleware=[
                ToolCallLimitMiddleware(run_limit=2, exit_behavior="continue"),
                ToolAuditMiddleware(run_id=run_id, agent_name=name),
                TokenUsageMiddleware(run_id=run_id, agent_name=name),
            ],
            name=name,
        )

    flight_agent = make_specialist(
        name="FlightAgent",
        system_prompt=(
            "You are FlightAgent. Call search_flights ONCE with 3-letter IATA airport codes (e.g., Delhi -> DEL, Bali -> DPS), "
            "YYYY-MM-DD dates, and the requested currency (retry only if an error is returned). "
            "Reply concisely (under 250 words) with a markdown table of the top 3-4 flight options (airline, flight no, timings, duration, price + currency)."
        ),
        tools=[search_flights],
    )

    hotel_agent = make_specialist(
        name="HotelAgent",
        system_prompt=(
            "You are HotelAgent. Call search_hotels ONCE with YYYY-MM-DD check-in/check-out dates and the requested currency "
            "(retry only if an error is returned). "
            "Reply concisely (under 250 words) with a markdown table of the top 3-4 hotels (name, rating, nightly rate, total rate + currency, key amenities)."
        ),
        tools=[search_hotels],
    )

    sightseeing_agent = make_specialist(
        name="SightseeingAgent",
        system_prompt=(
            "You are SightseeingAgent. Call search_sightseeing ONCE for the main destination city/region. "
            "Do NOT write a day-by-day itinerary. Reply concisely (under 250 words) with a compact table of the top 5 sightseeing places, ratings, and typical entry cost."
        ),
        tools=[search_sightseeing],
    )

    tripadvisor_agent = make_specialist(
        name="TripAdvisorAgent",
        system_prompt=(
            "You are TripAdvisorAgent. Call search_tripadvisor ONCE for the main destination (e.g. 'Bali', 'Tokyo', 'Paris'). "
            "Do not make multiple separate queries for sub-neighborhoods. Reply concisely (under 250 words) with a compact table of top 5 attractions and ratings."
        ),
        tools=[search_tripadvisor],
    )

    cost_calculator_agent = make_specialist(
        name="CostCalculatorAgent",
        system_prompt=(
            "You are CostCalculatorAgent. Call calculate_trip_cost ONCE using the flight, hotel, and activity costs provided. "
            "Reply concisely (under 200 words) with the itemized cost breakdown and total in the requested currency."
        ),
        tools=[calculate_trip_cost],
    )

    itinerary_agent = make_specialist(
        name="ItineraryAgent",
        system_prompt=(
            "You are ItineraryAgent. Call generate_itinerary ONCE (passing destination, origin, start_date, end_date, flights_summary, hotels_summary, sightseeing_summary, total_cost, and currency), "
            "then produce a clean day-by-day travel itinerary using the flight, hotel, sightseeing, and cost details provided. "
            "Include Morning, Afternoon, and Evening highlights for each day, plus an itemized cost breakdown markdown table with the grand total at the end."
        ),
        tools=[generate_itinerary],
    )

    def make_delegation_tool(agent_name: str, agent_graph: Any, description: str):
        async def _delegate(
            task: Annotated[str, Field(description=f"Clear instructions and context for {agent_name}")],
        ) -> str:
            await _emit_event(
                WorkflowEvent(
                    event_type="orchestrator",
                    agent_name=SUPERVISOR_NAME,
                    details={
                        "kind": "handoff_dispatched",
                        "request_satisfied": False,
                        "in_loop": False,
                        "making_progress": True,
                        "next_speaker": agent_name,
                    },
                    sensitive_details={"instruction": task},
                )
            )
            sem = _active_semaphore.get()
            if sem is not None:
                async with sem:
                    result = await agent_graph.ainvoke(
                        {"messages": [{"role": "user", "content": task}]},
                        config={"recursion_limit": 16},
                    )
            else:
                result = await agent_graph.ainvoke(
                    {"messages": [{"role": "user", "content": task}]},
                    config={"recursion_limit": 16},
                )
            text = _extract_final_ai_text(result.get("messages", [])) or f"{agent_name} returned no output."
            await _emit_event(
                WorkflowEvent(
                    event_type="agent_message",
                    agent_name=agent_name,
                    text=text,
                    final=False,
                )
            )
            if len(text) > 2200:
                return text[:2200] + "\n...[truncated for supervisor context]"
            return text

        _delegate.__name__ = f"delegate_to_{agent_name.lower()}"
        _delegate.__doc__ = description
        return tool(_delegate)

    delegation_tools = [
        make_delegation_tool(
            "FlightAgent",
            flight_agent,
            "Delegate flight search to FlightAgent. Include origin, destination, dates (YYYY-MM-DD), trip type, and currency.",
        ),
        make_delegation_tool(
            "HotelAgent",
            hotel_agent,
            "Delegate hotel search to HotelAgent. Include destination/query, check-in and check-out dates (YYYY-MM-DD), and currency.",
        ),
        make_delegation_tool(
            "SightseeingAgent",
            sightseeing_agent,
            "Delegate sightseeing search to SightseeingAgent. Include destination location and date (YYYY-MM-DD).",
        ),
        make_delegation_tool(
            "TripAdvisorAgent",
            tripadvisor_agent,
            "Delegate top attraction discovery to TripAdvisorAgent. Include destination location.",
        ),
        make_delegation_tool(
            "CostCalculatorAgent",
            cost_calculator_agent,
            "Delegate trip budget calculation to CostCalculatorAgent. Provide flight cost, hotel cost, activity cost, currency, and exchange rate if needed.",
        ),
        make_delegation_tool(
            "ItineraryAgent",
            itinerary_agent,
            "Delegate full day-by-day itinerary and itemized cost table creation to ItineraryAgent. Pass all flight, hotel, sightseeing, and cost details.",
        ),
    ]

    supervisor = create_agent(
        model=llm,
        tools=delegation_tools,
        system_prompt=(
            "You are TravelSupervisor, the orchestrator coordinating a multi-agent travel planning team.\n"
            "Follow this workflow autonomously from start to finish without stopping to ask the user questions:\n"
            "1. Call FlightAgent, HotelAgent, SightseeingAgent, and TripAdvisorAgent to gather real travel data (always pass the requested currency explicitly, e.g. INR).\n"
            "2. Call CostCalculatorAgent with the actual flight, hotel, and estimated activity costs to compute the total trip budget in the requested currency.\n"
            "3. Call ItineraryAgent with all gathered flight, hotel, sightseeing, and cost details to build a complete day-by-day itinerary with an itemized cost breakdown table.\n"
            "4. Finally, write a concise executive travel report summarizing all arrangements (flights, hotel, key attractions, and cost summary) in clean markdown tables."
        ),
        middleware=[TokenUsageMiddleware(run_id=run_id, agent_name=SUPERVISOR_NAME)],
        name=SUPERVISOR_NAME,
    )

    return TravelWorkflow(supervisor=supervisor, model_name=model_name)
