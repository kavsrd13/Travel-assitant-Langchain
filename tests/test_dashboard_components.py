import json
import os
import unittest
from unittest.mock import patch

import dashboard_components as ui


def event(**overrides):
    base = {
        "event_id": 1, "run_id": "r1", "occurred_at": "2026-12-07T10:00:05+00:00", "started_at": "2026-12-07T10:00:03+00:00",
        "agent_name": "FlightAgent", "event_type": "tool_call", "tool_name": "search_flights", "status": "completed",
        "error_type": None, "duration_ms": 2000.0, "model": None, "finish_reason": None, "input_tokens": None,
        "output_tokens": None, "total_tokens": None, "cached_tokens": None, "reasoning_tokens": None,
        "payload_chars": 120, "details_json": json.dumps({"description": "Search flights."}),
    }
    return {**base, **overrides}


def model_event(**overrides):
    return event(
        event_id=2, event_type="model_call", tool_name=None, duration_ms=1500.0, model="llama-3.3-70b-versatile", finish_reason="stop",
        input_tokens=1000, output_tokens=200, total_tokens=1200, **overrides,
    )


class FormattingTests(unittest.TestCase):
    def test_compact_numbers_durations_and_cost(self):
        self.assertEqual(ui.fmt_int(None), "—")
        self.assertEqual(ui.fmt_int(1234), "1.2K")
        self.assertEqual(ui.fmt_int(2_500_000), "2.5M")
        self.assertEqual(ui.fmt_duration(850), "850 ms")
        self.assertEqual(ui.fmt_duration(12_300), "12.3 s")
        self.assertEqual(ui.fmt_duration(125_000), "2m 05s")
        self.assertEqual(ui.fmt_cost(None), "—")

    def test_cost_requires_both_prices(self):
        with patch.dict(os.environ, {"MODEL_INPUT_PRICE_PER_1M": "2", "MODEL_OUTPUT_PRICE_PER_1M": "8"}):
            self.assertAlmostEqual(ui.estimate_cost(1_000_000, 500_000), 6.0)
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(ui.estimate_cost(10, 10))

    def test_dynamic_text_is_escaped_in_html(self):
        header = ui.event_header(event(tool_name="<script>alert(1)</script>", agent_name="<b>x</b>"))
        self.assertNotIn("<script>", header)
        self.assertNotIn("<b>x</b>", header)
        self.assertNotIn("<img", ui.kpi("<img src=x>", "<b>1</b>"))


class FrameAndChartTests(unittest.TestCase):
    def frame(self):
        return ui.events_frame([
            event(),
            event(event_id=3, status="failed", error_type="ToolReportedError", tool_name="search_hotels", agent_name="HotelAgent"),
            model_event(),
        ])

    def test_summaries(self):
        frame = self.frame()
        tools = ui.tool_summary(frame)
        self.assertEqual(set(tools["tool"]), {"search_flights", "search_hotels"})
        self.assertEqual(float(tools.loc[tools["tool"] == "search_hotels", "success_rate"].iloc[0]), 0.0)
        agents = ui.agent_summary(frame)
        flight = agents[agents["agent"] == "FlightAgent"].iloc[0]
        self.assertEqual((flight["model_calls"], flight["tool_calls"], flight["total_tokens"]), (1, 1, 1200))

    def test_empty_data_produces_empty_frames_and_no_charts(self):
        frame = ui.events_frame([])
        self.assertTrue(ui.tool_summary(frame).empty)
        self.assertTrue(ui.agent_summary(frame).empty)
        self.assertIsNone(ui.tokens_over_time_chart(frame))
        self.assertIsNone(ui.timeline_chart(frame))

    def test_every_chart_builds_a_valid_vega_lite_spec(self):
        frame = self.frame()
        runs = ui.runs_frame([{"run_id": "r1", "started_at": "2026-12-07T10:00:00+00:00",
                               "finished_at": "2026-12-07T10:00:09+00:00", "status": "completed"}])
        charts = [
            ui.tokens_over_time_chart(frame), ui.tool_usage_chart(ui.tool_summary(frame)),
            ui.latency_chart(ui.tool_summary(frame)), ui.agent_tokens_chart(ui.agent_summary(frame)),
            ui.run_status_chart(runs), ui.timeline_chart(frame), ui.agent_tool_heatmap(frame),
            ui.model_latency_chart(frame),
        ]
        for chart in charts:
            self.assertIsNotNone(chart)
            chart.to_dict()

    def test_event_headers_show_key_facts(self):
        self.assertIn("search_flights", ui.event_header(event()))
        header = ui.event_header(model_event(requested_tools_json=json.dumps([{"name": "search_flights"}])))
        self.assertIn("1.0K → 200", header)
        self.assertIn("calls search_flights", header)
        failed = ui.event_header(event(status="failed", error_type="ToolReportedError"))
        self.assertIn("failed", failed)
        self.assertIn("ToolReportedError", failed)


if __name__ == "__main__":
    unittest.main()
