"""Populate a demo telemetry database so the admin dashboard can be previewed without API keys.

    python scripts/seed_demo_data.py
    set TELEMETRY_DB_PATH=.data\\demo_agent_observability.sqlite3   (PowerShell: $env:TELEMETRY_DB_PATH=...)
    streamlit run app.py

The database path must contain "demo" so real telemetry is never overwritten.
"""

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import random
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TELEMETRY_DB_PATH", str(ROOT / ".data" / "demo_agent_observability.sqlite3"))
os.environ["ENABLE_SENSITIVE_DATA"] = "true"

from telemetry_store import database_path, finish_run, initialize_telemetry_store, record_event, start_run  # noqa: E402

MODEL = "llama-3.3-70b-versatile"
TRIPS = [
    ("Delhi", "Bali", "DEL", "DPS", 20.5, False),
    ("Mumbai", "Tokyo", "BOM", "HND", 15.0, False),
    ("London", "Paris", "LHR", "CDG", 9.0, False),
    ("New York", "Rome", "JFK", "FCO", 5.5, False),
    ("Bengaluru", "Dubai", "BLR", "DXB", 2.5, False),
    ("Delhi", "Singapore", "DEL", "SIN", 0.6, True),
]


def simulate_run(rng: random.Random, started: datetime, trip: tuple) -> None:
    origin, destination, from_code, to_code, _, should_fail = trip
    prompt = f"Plan a budget trip from {origin} to {destination} with flights, hotels, sightseeing and total cost."
    run_id = start_run(prompt, MODEL)
    clock = started

    def emit(agent: str, kind: str, seconds: float | None = None, **fields) -> None:
        nonlocal clock
        begin = clock
        fields.setdefault("status", "completed")
        if seconds:
            clock += timedelta(seconds=seconds)
        record_event(
            run_id=run_id, agent_name=agent, event_type=kind, started_at=begin, occurred_at=clock,
            duration_ms=seconds * 1000 if seconds else None, **fields,
        )
        clock += timedelta(milliseconds=rng.randint(60, 240))

    def model_call(agent: str, tool: str | None, text: str) -> None:
        tokens_in = rng.randint(900, 3200)
        tokens_out = rng.randint(30, 90) if tool else rng.randint(220, 620)
        emit(
            agent, "model_call", rng.uniform(0.3, 1.8) if not tool else rng.uniform(0.2, 0.9),
            model=MODEL, finish_reason="tool_calls" if tool else "stop",
            input_tokens=tokens_in, output_tokens=tokens_out, total_tokens=tokens_in + tokens_out,
            cached_tokens=0, output_text=None if tool else text,
            requested_tools=[{"name": tool, "call_id": f"call_{rng.randint(1000, 9999)}", "arguments": {}}] if tool else None,
            input_messages=[
                {"role": "system", "author": None, "parts": [{"type": "text", "text": f"You are the {agent}."}]},
                {"role": "user", "author": None, "parts": [{"type": "text", "text": prompt}]},
            ],
        )

    emit("TravelSupervisor", "orchestrator", details={"kind": "plan_created"},
         sensitive_details={"plan": f"1. Search flights {from_code}→{to_code}\n2. Find hotels\n3. Collect sightseeing and top attractions\n4. Estimate total cost\n5. Compile the day-by-day itinerary"})

    steps = [
        ("FlightAgent", "search_flights", {"departure_id": from_code, "arrival_id": to_code, "outbound_date": "2026-06-01", "currency": "INR"},
         [{"flights": [{"airline": "Garuda Indonesia", "flight_number": "GA 827", "duration": "8h 40m"}], "price": rng.randint(24000, 52000), "type": "Round trip"}],
         "Search flights between airports on given dates."),
        ("HotelAgent", "search_hotels", {"query": f"budget hotels in {destination}", "check_in_date": "2026-06-01", "check_out_date": "2026-06-10", "currency": "INR"},
         [{"name": f"{destination} Palm Resort", "rate_per_night": rng.randint(2400, 6200), "overall_rating": 4.4}, {"name": f"{destination} City Stay", "rate_per_night": rng.randint(1800, 3800), "overall_rating": 4.1}],
         "Search hotels at a destination."),
        ("SightseeingAgent", "search_sightseeing", {"location": destination, "date": "2026-06-03"},
         [{"title": f"Old Town {destination}", "rating": 4.7}, {"title": "Sunset viewpoint", "rating": 4.6}], "Search sightseeing options."),
        ("TripAdvisorAgent", "search_tripadvisor", {"location": destination},
         {"location": destination, "result_count": 12, "results": [{"title": "Top rated museum", "rating": 4.5}]}, "Search top attractions on TripAdvisor."),
        ("CostCalculatorAgent", "calculate_trip_cost", {"flight_cost": 38000, "hotel_cost": 36000, "activity_cost": 9000, "currency": "INR", "exchange_rate": 1.0},
         {"total_cost": 83000, "currency": "INR", "total_cost_inr": 83000.0}, "Calculate the total estimated trip cost."),
        ("ItineraryAgent", "generate_itinerary", {"destination": destination, "origin": origin, "start_date": "2026-06-01", "end_date": "2026-06-10", "total_cost": "83000 INR", "api_key": "sk-demo-never-stored"},
         {"status": "itinerary_ready", "destination": destination}, "Generate a structured day-by-day itinerary."),
    ]
    for agent, tool, arguments, result, description in steps:
        emit("TravelSupervisor", "orchestrator",
             details={"kind": "handoff_dispatched", "request_satisfied": False, "in_loop": False, "making_progress": True, "next_speaker": agent},
             sensitive_details={"instruction": f"Use {tool} and report the best options."})
        model_call(agent, tool, "")
        failing = should_fail and agent == "SightseeingAgent"
        if failing:
            result = [{"error": "SerpAPI request timed out", "hint": "Check the location name is correctly spelled."}]
        emit(agent, "tool_call", rng.uniform(0.02, 0.2) if tool == "calculate_trip_cost" else rng.uniform(0.9, 4.2),
             tool_name=tool, arguments=arguments, result=result,
             status="failed" if failing else "completed", error_type="ToolReportedError" if failing else None,
             details={"description": description, **({"error_message": "SerpAPI request timed out"} if failing else {})})
        summary = f"**{agent}** finished: found the best {tool.replace('search_', '').replace('_', ' ')} options for **{destination}**.\n\n| Item | Detail |\n|---|---|\n| Source | {tool} |\n| Currency | INR |"
        model_call(agent, None, summary)
        emit(agent, "agent_message", output_text=summary, details={"final": False}, status="completed")

    if should_fail:
        emit("TravelSupervisor", "model_call", 3.2, status="failed", error_type="TimeoutError", model=MODEL,
             details={"error_message": "The request to the model timed out."})
        finish_run(run_id, "failed", "TimeoutError")
    else:
        emit("TravelSupervisor", "orchestrator",
             details={"kind": "workflow_completed", "request_satisfied": True, "in_loop": False, "making_progress": True, "next_speaker": "ItineraryAgent"},
             sensitive_details={"instruction": "Compile the final report."})
        model_call("TravelSupervisor", None, f"# Your {destination} trip\n\nEstimated total: **₹83,000** for 10 days.")
        emit("TravelSupervisor", "agent_message", output_text=f"# Your {destination} trip\n\nEstimated total: **₹83,000** for 10 days.",
             details={"final": True}, status="completed")
        finish_run(run_id, "completed")

    with sqlite3.connect(database_path()) as connection:
        connection.execute("UPDATE runs SET started_at = ?, finished_at = ? WHERE run_id = ?",
                           (started.isoformat(), clock.isoformat(), run_id))


def main() -> None:
    path = database_path()
    if "demo" not in path.name:
        sys.exit(f"Refusing to seed {path}: the file name must contain 'demo'.")
    path.unlink(missing_ok=True)
    initialize_telemetry_store()
    rng = random.Random(7)
    now = datetime.now(timezone.utc)
    for trip in TRIPS:
        simulate_run(rng, now - timedelta(hours=trip[4]), trip)
    print(f"Seeded {len(TRIPS)} demo runs into {path}")


if __name__ == "__main__":
    main()
