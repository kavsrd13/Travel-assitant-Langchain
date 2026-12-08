import os
import serpapi
from typing_extensions import Annotated
from pydantic import Field
from langchain_core.tools import tool


def _compact_hotels(properties: list, currency: str, limit: int = 4) -> list:
    """Keep essential hotel fields to stay well within Groq context/TPM limits."""
    compact = []
    for prop in properties[:limit]:
        if not isinstance(prop, dict):
            compact.append(prop)
            continue
        desc = prop.get("description") or ""
        compact.append(
            {
                "name": prop.get("name"),
                "type": prop.get("type"),
                "description": desc[:150] + ("..." if len(desc) > 150 else ""),
                "currency": currency,
                "rate_per_night": prop.get("rate_per_night"),
                "total_rate": prop.get("total_rate"),
                "overall_rating": prop.get("overall_rating"),
                "reviews": prop.get("reviews"),
                "hotel_class": prop.get("hotel_class"),
                "amenities": (prop.get("amenities") or [])[:5],
            }
        )
    return compact


@tool
def search_hotels(
    query: Annotated[str, Field(description="Hotel search query, e.g. 'budget hotels in Bali'")],
    check_in_date: Annotated[str, Field(description="Check-in date in YYYY-MM-DD format")],
    check_out_date: Annotated[str, Field(description="Check-out date in YYYY-MM-DD format")],
    currency: Annotated[str, Field(description="Currency code, e.g. USD, INR")] = "USD",
) -> list:
    """Search for hotels at a destination with check-in and check-out dates using Google Hotels."""
    api_key = os.getenv("SERPAPI_KEY")
    cur = currency.upper().strip() or "USD"
    params = {
        "engine": "google_hotels",
        "q": query,
        "check_in_date": check_in_date,
        "check_out_date": check_out_date,
        "currency": cur,
    }
    try:
        client = serpapi.Client(api_key=api_key)
        results = client.search(params)
        properties = results.get("properties", [])
        if not properties:
            return [{"info": "No hotels found. Try a different location or date range."}]
        return _compact_hotels(properties, cur)
    except Exception as e:
        return [
            {
                "error": str(e),
                "hint": "Check that check_in_date and check_out_date are in YYYY-MM-DD format and are future dates.",
            }
        ]
