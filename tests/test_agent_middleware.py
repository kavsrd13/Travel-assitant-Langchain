import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from langchain.agents.middleware import ModelResponse
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent_middleware import TokenUsageMiddleware, ToolAuditMiddleware
from async_helpers import run_immediately
from telemetry_store import get_events, start_run


class AgentMiddlewareTests(unittest.TestCase):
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

    def tool_request(self, name="search_tripadvisor", args=None):
        return SimpleNamespace(
            tool_call={"name": name, "args": args or {"location": "Bali"}, "id": "call_1", "type": "tool_call"},
            tool=SimpleNamespace(name=name, description="Find attractions."),
            state={},
            runtime=None,
        )

    def test_tool_middleware_records_arguments_result_and_latency(self):
        middleware = ToolAuditMiddleware(run_id=self.run_id, agent_name="TripAdvisorAgent")
        payload = {"results": [{"title": "Temple"}], "result_count": 1}

        async def handler(_req):
            return ToolMessage(content=json.dumps(payload), tool_call_id="call_1", name="search_tripadvisor")

        run_immediately(middleware.awrap_tool_call(self.tool_request(), handler))

        event = get_events(run_id=self.run_id)[0]
        self.assertEqual((event["event_type"], event["status"]), ("tool_call", "completed"))
        self.assertEqual(json.loads(event["arguments_json"]), {"location": "Bali"})
        self.assertEqual(json.loads(event["result_json"])["result_count"], 1)
        self.assertEqual(json.loads(event["details_json"])["description"], "Find attractions.")
        self.assertGreaterEqual(event["duration_ms"], 0)

    def test_tool_returned_error_is_recorded_as_failure(self):
        middleware = ToolAuditMiddleware(run_id=self.run_id, agent_name="TripAdvisorAgent")

        async def handler(_req):
            return ToolMessage(content=json.dumps([{"error": "SerpAPI timed out"}]), tool_call_id="call_1", name="search_tripadvisor")

        run_immediately(middleware.awrap_tool_call(self.tool_request(), handler))

        event = get_events(run_id=self.run_id)[0]
        self.assertEqual((event["status"], event["error_type"]), ("failed", "ToolReportedError"))
        self.assertIn("timed out", json.loads(event["details_json"])["error_message"])

    def test_tool_exception_is_recorded_and_reraised(self):
        async def boom(_req):
            raise ValueError("bad input")

        middleware = ToolAuditMiddleware(run_id=self.run_id, agent_name="FlightAgent")
        with self.assertRaises(ValueError):
            run_immediately(middleware.awrap_tool_call(self.tool_request("search_flights"), boom))
        event = get_events(run_id=self.run_id)[0]
        self.assertEqual((event["status"], event["error_type"]), ("failed", "ValueError"))

    def test_empty_tool_list_content_is_normalized_for_groq(self):
        middleware = ToolAuditMiddleware(run_id=self.run_id, agent_name="SightseeingAgent")

        async def handler(_req):
            return ToolMessage(content=[], tool_call_id="call_1", name="search_sightseeing")

        res = run_immediately(middleware.awrap_tool_call(self.tool_request("search_sightseeing"), handler))
        self.assertEqual(res.content, "[]")

    def model_request(self):
        return SimpleNamespace(
            system_message=SystemMessage(content="You are FlightAgent."),
            messages=[HumanMessage(content="Plan a trip")],
        )

    def model_response(self):
        return ModelResponse(
            result=[
                AIMessage(
                    content="Checking flights",
                    tool_calls=[{"name": "search_flights", "args": {"departure_id": "DEL"}, "id": "c1", "type": "tool_call"}],
                    usage_metadata={
                        "input_tokens": 17,
                        "output_tokens": 9,
                        "total_tokens": 26,
                        "input_token_details": {"cache_read": 4},
                    },
                    response_metadata={"model_name": "llama-3.3-70b-versatile", "finish_reason": "tool_calls"},
                )
            ]
        )

    def test_model_middleware_records_groq_usage_metadata(self):
        middleware = TokenUsageMiddleware(run_id=self.run_id, agent_name="FlightAgent")

        async def handler(_req):
            return self.model_response()

        run_immediately(middleware.awrap_model_call(self.model_request(), handler))

        event = get_events(run_id=self.run_id)[0]
        self.assertEqual((event["input_tokens"], event["output_tokens"], event["total_tokens"]), (17, 9, 26))
        self.assertEqual(event["cached_tokens"], 4)
        self.assertEqual((event["model"], event["finish_reason"]), ("llama-3.3-70b-versatile", "tool_calls"))
        self.assertEqual(event["output_text"], "Checking flights")
        self.assertEqual(json.loads(event["requested_tools_json"])[0]["name"], "search_flights")
        inputs = json.loads(event["input_json"])
        self.assertEqual(inputs[0]["role"], "system")
        self.assertEqual(inputs[1]["parts"][0]["text"], "Plan a trip")

    def test_telemetry_failure_does_not_break_the_run(self):
        middleware = TokenUsageMiddleware(run_id=self.run_id, agent_name="FlightAgent")

        async def handler(_req):
            return self.model_response()

        with patch("agent_middleware.record_event", side_effect=RuntimeError("disk full")):
            with self.assertLogs("agent_middleware", level="ERROR"):
                run_immediately(middleware.awrap_model_call(self.model_request(), handler))


if __name__ == "__main__":
    unittest.main()
