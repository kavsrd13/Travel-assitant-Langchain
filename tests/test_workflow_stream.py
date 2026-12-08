import asyncio
import os
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from async_helpers import drain
from telemetry_store import get_events, start_run
from travel_workflow import build_travel_workflow
from workflow_stream import SUPERVISOR_NAME, WorkflowEvent, stream_agent_messages


class FakeStream:
    def __init__(self, events, final_text=None):
        self.events = events
        self.final_text = final_text

    async def __aiter__(self):
        for event in self.events:
            yield event

    async def get_final_response(self):
        return self.final_text


class FakeWorkflow:
    def __init__(self, stream):
        self._stream = stream

    def stream(self, task):
        return self._stream


class ScriptedChatModel(BaseChatModel):
    """Deterministic fake chat model that cycles through scripted AIMessages."""

    scripted_responses: list
    cursor: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-groq-fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        msg = self.scripted_responses[self.cursor]
        self.cursor += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


class WorkflowStreamTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.env = patch.dict(
            os.environ,
            {"TELEMETRY_DB_PATH": os.path.join(self.temp_dir.name, "telemetry.db"), "ENABLE_SENSITIVE_DATA": "true"},
            clear=False,
        )
        self.env.start()
        self.run_id = start_run("", "llama-3.3-70b-versatile")

    def tearDown(self):
        self.env.stop()
        self.temp_dir.cleanup()

    def test_workflow_events_yield_messages_and_record_telemetry(self):
        events = [
            WorkflowEvent(event_type="agent_message", agent_name="FlightAgent", text="Found 3 flights", final=False),
            WorkflowEvent(event_type="agent_message", agent_name="HotelAgent", text="Two hotels", final=False),
            WorkflowEvent(event_type="agent_message", agent_name=SUPERVISOR_NAME, text="Final plan", final=True),
        ]
        messages = drain(stream_agent_messages(FakeWorkflow(FakeStream(events)), "task", self.run_id))

        self.assertEqual(
            messages,
            [("FlightAgent", "Found 3 flights"), ("HotelAgent", "Two hotels"), (SUPERVISOR_NAME, "Final plan")],
        )
        stored = [(e["agent_name"], e["output_text"]) for e in get_events(run_id=self.run_id)]
        self.assertEqual(stored, messages)

    def test_final_answer_falls_back_to_final_response(self):
        stream = FakeStream(
            [WorkflowEvent(event_type="agent_message", agent_name="FlightAgent", text="Done", final=False)],
            final_text="Summary",
        )
        messages = drain(stream_agent_messages(FakeWorkflow(stream), "task", self.run_id))
        self.assertEqual(messages[-1], (SUPERVISOR_NAME, "Summary"))

    def test_orchestrator_events_are_recorded(self):
        events = [
            WorkflowEvent(
                event_type="orchestrator",
                agent_name=SUPERVISOR_NAME,
                details={"kind": "plan_created"},
                sensitive_details={"plan": "The plan"},
            )
        ]
        drain(stream_agent_messages(FakeWorkflow(FakeStream(events)), "task", self.run_id))

        event = get_events(run_id=self.run_id)[0]
        self.assertEqual(event["event_type"], "orchestrator")
        self.assertIn("plan_created", event["details_json"])
        self.assertIn("The plan", event["details_json"])

    def test_end_to_end_langchain_supervisor_and_subagent_with_middleware(self):
        fake_llm = ScriptedChatModel(
            scripted_responses=[
                # 1. Supervisor delegates to CostCalculatorAgent
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "delegate_to_costcalculatoragent",
                            "args": {"task": "Calculate total cost for 10000 flight, 20000 hotel, 5000 activities in INR"},
                            "id": "sup_call_1",
                            "type": "tool_call",
                        }
                    ],
                    usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
                    response_metadata={"model_name": "llama-3.3-70b-versatile", "finish_reason": "tool_calls"},
                ),
                # 2. CostCalculatorAgent calls calculate_trip_cost tool
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "calculate_trip_cost",
                            "args": {
                                "flight_cost": 10000.0,
                                "hotel_cost": 20000.0,
                                "activity_cost": 5000.0,
                                "currency": "INR",
                                "exchange_rate": 1.0,
                            },
                            "id": "cost_call_1",
                            "type": "tool_call",
                        }
                    ],
                    usage_metadata={"input_tokens": 80, "output_tokens": 25, "total_tokens": 105},
                    response_metadata={"model_name": "llama-3.3-70b-versatile", "finish_reason": "tool_calls"},
                ),
                # 3. CostCalculatorAgent summarizes result
                AIMessage(
                    content="Total trip cost is INR 35,000.",
                    usage_metadata={"input_tokens": 110, "output_tokens": 15, "total_tokens": 125},
                    response_metadata={"model_name": "llama-3.3-70b-versatile", "finish_reason": "stop"},
                ),
                # 4. Supervisor presents final report
                AIMessage(
                    content="# Final Travel Report\n\nTotal estimated cost: INR 35,000.",
                    usage_metadata={"input_tokens": 150, "output_tokens": 25, "total_tokens": 175},
                    response_metadata={"model_name": "llama-3.3-70b-versatile", "finish_reason": "stop"},
                ),
            ]
        )

        workflow = build_travel_workflow(run_id=self.run_id, model=fake_llm)

        async def _collect():
            out = []
            async for item in stream_agent_messages(workflow, "Estimate trip cost", self.run_id):
                out.append(item)
            return out

        messages = asyncio.run(_collect())
        self.assertEqual(
            messages,
            [
                ("CostCalculatorAgent", "Total trip cost is INR 35,000."),
                (SUPERVISOR_NAME, "# Final Travel Report\n\nTotal estimated cost: INR 35,000."),
            ],
        )

        events = get_events(run_id=self.run_id)
        event_types = [e["event_type"] for e in events]
        self.assertIn("orchestrator", event_types)
        self.assertIn("model_call", event_types)
        self.assertIn("tool_call", event_types)
        self.assertIn("agent_message", event_types)

        tool_events = [e for e in events if e["event_type"] == "tool_call"]
        self.assertEqual(tool_events[0]["tool_name"], "calculate_trip_cost")
        self.assertEqual(tool_events[0]["status"], "completed")


if __name__ == "__main__":
    unittest.main()
