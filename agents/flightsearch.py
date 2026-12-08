import os
import re
import serpapi
from typing_extensions import Annotated
from pydantic import Field
from langchain_core.tools import tool


def _normalize_date(date_str: str) -> str:
    """Convert common date formats to YYYY-MM-DD required by SerpAPI."""
    date_str = date_str.strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", date_str):
        return date_str
    m = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{4})$", date_str)
    if m:
        return f"{m.group(3)}-{m.group(2).zfill(2)}-{m.group(1).zfill(2)}"
    m = re.match(r"^(\d{4})/(\d{1,2})/(\d{1,2})$", date_str)
    if m:
        return f"{m.group(1)}-{m.group(2).zfill(2)}-{m.group(3).zfill(2)}"
    return date_str


def _compact_flights(flights: list, currency: str, limit: int = 4, leg_label: str | None = None) -> list:
    """Keep high-signal flight fields to stay well within Groq context/TPM limits."""
    compact = []
    for item in flights[:limit]:
        if not isinstance(item, dict):
            compact.append(item)
            continue
        legs = []
        for leg in item.get("flights", []):
            legs.append(
                {
                    "airline": leg.get("airline"),
                    "flight_number": leg.get("flight_number"),
                    "departure_airport": leg.get("departure_airport"),
                    "arrival_airport": leg.get("arrival_airport"),
                    "duration": leg.get("duration"),
                    "travel_class": leg.get("travel_class"),
                }
            )
        entry = {
            "flights": legs,
            "layovers": item.get("layovers", []),
            "total_duration": item.get("total_duration"),
            "price": item.get("price"),
            "currency": currency,
            "type": item.get("type"),
            "carbon_emissions": item.get("carbon_emissions"),
        }
        if leg_label:
            entry["leg"] = leg_label
        compact.append(entry)
    return compact


@tool
def search_flights(
    departure_id: Annotated[str, Field(description="IATA airport code of departure city, e.g. DEL")],
    arrival_id: Annotated[str, Field(description="IATA airport code of arrival city, e.g. DPS")],
    outbound_date: Annotated[str, Field(description="Departure date in YYYY-MM-DD format")],
    return_date: Annotated[str, Field(description="Return date in YYYY-MM-DD format, leave empty for one-way")] = "",
    flight_type: Annotated[str, Field(description="Flight type: 1 for round trip, 2 for one way")] = "1",
    currency: Annotated[str, Field(description="Currency code, e.g. USD, INR")] = "USD",
) -> list:
    """Search for flights between two airports on given dates using Google Flights."""
    api_key = os.getenv("SERPAPI_KEY")
    dep = departure_id.upper().strip()
    arr = arrival_id.upper().strip()
    cur = currency.upper().strip() or "USD"
    outbound_date = _normalize_date(outbound_date)
    if return_date:
        return_date = _normalize_date(return_date)
    params = {
        "engine": "google_flights",
        "departure_id": dep,
        "arrival_id": arr,
        "outbound_date": outbound_date,
        "type": flight_type,
        "currency": cur,
    }
    if return_date:
        params["return_date"] = return_date
    else:
        # round-trip requires return_date; fall back to one-way
        params["type"] = "2"
    try:
        client = serpapi.Client(api_key=api_key)
        results = client.search(params)
        flights = results.get("best_flights") or results.get("other_flights") or []
        if flights:
            return _compact_flights(flights, cur)

        # If a round-trip query returned no combined fares, search outbound + return one-way legs
        if return_date and params["type"] == "1":
            outbound_res = client.search(
                {
                    "engine": "google_flights",
                    "departure_id": dep,
                    "arrival_id": arr,
                    "outbound_date": outbound_date,
                    "type": "2",
                    "currency": cur,
                }
            )
            return_res = client.search(
                {
                    "engine": "google_flights",
                    "departure_id": arr,
                    "arrival_id": dep,
                    "outbound_date": return_date,
                    "type": "2",
                    "currency": cur,
                }
            )
            out_flights = outbound_res.get("best_flights") or outbound_res.get("other_flights") or []
            ret_flights = return_res.get("best_flights") or return_res.get("other_flights") or []
            combined = _compact_flights(out_flights, cur, limit=4, leg_label="outbound") + _compact_flights(
                ret_flights, cur, limit=4, leg_label="return"
            )
            if combined:
                return combined

        return [{"info": "No flights found for this route and date. Try different dates."}]
    except Exception as e:
        return [
            {
                "error": str(e),
                "hint": "Ensure dates are YYYY-MM-DD, IATA codes are correct, and outbound_date is a future date.",
            }
        ]
