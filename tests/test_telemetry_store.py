import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from telemetry_store import (
    database_info,
    finish_run,
    get_event,
    get_events,
    get_runs,
    record_event,
    start_run,
)


class TelemetryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "telemetry.db")
        self.env = patch.dict(os.environ, {"TELEMETRY_DB_PATH": self.db_path}, clear=False)
        self.env.start()
        os.environ.pop("ENABLE_SENSITIVE_DATA", None)

    def tearDown(self):
        self.env.stop()
        self.temp_dir.cleanup()

    def test_default_mode_stores_metadata_but_no_payloads(self):
        run_id = start_run("private prompt", "llama-3.3-70b-versatile")
        record_event(
            run_id=run_id, agent_name="FlightAgent", event_type="tool_call", tool_name="search_flights",
            arguments={"departure_id": "DEL"}, result=[{"price": 100}], status="completed", duration_ms=50,
        )
        record_event(
            run_id=run_id, agent_name="FlightAgent", event_type="model_call", status="completed",
            output_text="secret itinerary", input_tokens=12, output_tokens=8, total_tokens=20,
        )
        finish_run(run_id, "completed")

        run = get_runs()[0]
        tool, model = get_events(run_id=run_id)
        self.assertIsNone(run["prompt"])
        self.assertEqual(json.loads(tool["arguments_json"]), {"departure_id": "[REDACTED]"})
        self.assertIsNone(tool["result_json"])
        self.assertGreater(tool["payload_chars"], 0)
        self.assertIsNone(model["output_text"])
        self.assertEqual((run["tool_calls"], run["model_calls"], run["total_tokens"]), (1, 1, 20))

    def test_sensitive_mode_stores_payloads_and_still_masks_secrets(self):
        with patch.dict(os.environ, {"ENABLE_SENSITIVE_DATA": "true"}):
            run_id = start_run("captured prompt", "llama-3.3-70b-versatile")
            record_event(
                run_id=run_id, agent_name="HotelAgent", event_type="tool_call", tool_name="search_hotels",
                arguments={"query": "Bali", "api_key": "sk-live", "nested": {"password": "pw"}},
                result={"hotels": [1, 2], "max_tokens": 5, "access_token": "t"}, status="completed",
            )
        run = get_runs()[0]
        event = get_events(run_id=run_id)[0]
        self.assertEqual(run["prompt"], "captured prompt")
        arguments = json.loads(event["arguments_json"])
        self.assertEqual(arguments["query"], "Bali")
        self.assertEqual(arguments["api_key"], "[REDACTED]")
        self.assertEqual(arguments["nested"]["password"], "[REDACTED]")
        result = json.loads(event["result_json"])
        self.assertEqual(result["hotels"], [1, 2])
        self.assertEqual(result["max_tokens"], 5)
        self.assertEqual(result["access_token"], "[REDACTED]")

    def test_large_payloads_are_truncated_as_valid_json(self):
        with patch.dict(os.environ, {"ENABLE_SENSITIVE_DATA": "true", "TELEMETRY_MAX_PAYLOAD_CHARS": "300"}):
            run_id = start_run("", "m")
            record_event(run_id=run_id, agent_name="A", event_type="tool_call", tool_name="t",
                         result={"blob": "x" * 5000}, status="completed")
        stored = json.loads(get_events(run_id=run_id)[0]["result_json"])
        self.assertTrue(stored["_truncated"])

    def test_lite_events_omit_payload_columns(self):
        with patch.dict(os.environ, {"ENABLE_SENSITIVE_DATA": "true"}):
            run_id = start_run("", "m")
            record_event(run_id=run_id, agent_name="A", event_type="tool_call", tool_name="t",
                         arguments={"q": 1}, result={"r": 1}, status="completed")
        lite = get_events(lite=True)[0]
        self.assertNotIn("result_json", lite)
        self.assertNotIn("arguments_json", lite)
        self.assertIn("result_json", get_event(lite["event_id"]))

    def test_existing_database_is_migrated(self):
        connection = sqlite3.connect(self.db_path)
        try:
            connection.executescript(
                """
                CREATE TABLE runs (run_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, finished_at TEXT,
                    status TEXT NOT NULL, model_name TEXT NOT NULL, prompt TEXT, error_type TEXT);
                CREATE TABLE events (event_id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
                    occurred_at TEXT NOT NULL, agent_name TEXT NOT NULL, event_type TEXT NOT NULL,
                    tool_name TEXT, arguments_json TEXT, status TEXT NOT NULL, error_type TEXT,
                    duration_ms REAL, input_tokens INTEGER, output_tokens INTEGER, total_tokens INTEGER);
                """
            )
        finally:
            connection.close()
        run_id = start_run("", "m")
        record_event(run_id=run_id, agent_name="A", event_type="tool_call", status="completed", tool_name="t")
        self.assertEqual(database_info()["events"], 1)


if __name__ == "__main__":
    unittest.main()
