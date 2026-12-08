import os
import serpapi
from typing_extensions import Annotated
from pydantic import Field
from langchain_core.tools import tool


def _compact_tripadvisor_places(places: list, limit: int = 5) -> list:
    compact = []
    for place in places:
        if not isinstance(place, dict):
            compact.append(place)
            continue
        if place.get("place_type") in {"GEO", "ACCOMMODATION"}:
            continue
        desc = place.get("description") or ""
        compact.append(
            {
                "title": place.get("title"),
                "rating": place.get("rating"),
                "reviews": place.get("reviews"),
                "category": place.get("category") or place.get("place_type"),
                "location": place.get("location"),
                "description": desc[:140] + ("..." if len(desc) > 140 else ""),
            }
        )
        if len(compact) >= limit:
            break
    return compact


@tool
def search_tripadvisor(
    location: Annotated[str, Field(description="The location to search for attractions on TripAdvisor")],
) -> dict:
    """Search for top attractions and places on TripAdvisor for a given location."""
    api_key = os.getenv("SERPAPI_KEY")
    params = {
        "engine": "tripadvisor",
        "q": location,
        "ssrc": "a",
    }
    try:
        client = serpapi.Client(api_key=api_key)
        results = client.search(params)
        places = results.get("places", [])
        return {
            "location": location,
            "results": _compact_tripadvisor_places(places),
            "result_count": len(places),
        }
    except Exception as e:
        return {
            "error": str(e),
            "location": location,
            "results": [],
        }
