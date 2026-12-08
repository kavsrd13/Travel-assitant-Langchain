import os
import serpapi
from typing_extensions import Annotated
from pydantic import Field
from langchain_core.tools import tool


def _compact_places(places: list, limit: int = 5) -> list:
    compact = []
    for place in places[:limit]:
        if not isinstance(place, dict):
            compact.append(place)
            continue
        desc = place.get("description") or ""
        compact.append(
            {
                "title": place.get("title"),
                "type": place.get("type"),
                "rating": place.get("rating"),
                "reviews": place.get("reviews"),
                "price": place.get("price"),
                "address": place.get("address"),
                "description": desc[:140] + ("..." if len(desc) > 140 else ""),
            }
        )
    return compact


@tool
def search_sightseeing(
    location: Annotated[str, Field(description="The location to get sightseeing options for, e.g. Bali")],
    date: Annotated[str, Field(description="The date for sightseeing in YYYY-MM-DD format")] = "",
) -> list:
    """Search for sightseeing options in a given location and date using Google Maps."""
    api_key = os.getenv("SERPAPI_KEY")
    params = {
        "engine": "google_maps",
        "q": f"sightseeing in {location}",
    }
    try:
        client = serpapi.Client(api_key=api_key)
        results = client.search(params)
        places = results.get("local_results") or []
        if not places and isinstance(results.get("place_results"), dict):
            places = [results["place_results"]]
        if not places:
            return [{"info": f"No sightseeing options found for '{location}'. Try a broader destination name."}]
        return _compact_places(places)
    except Exception as e:
        return [{"error": str(e), "hint": "Check the location name is correctly spelled."}]
