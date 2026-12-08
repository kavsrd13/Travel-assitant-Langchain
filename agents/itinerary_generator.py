from typing_extensions import Annotated
from pydantic import Field
from langchain_core.tools import tool


@tool
def generate_itinerary(
    destination: Annotated[str, Field(description="Travel destination, e.g. Bali")],
    origin: Annotated[str, Field(description="Origin city, e.g. Delhi")] = "Not specified",
    start_date: Annotated[str, Field(description="Trip start date in YYYY-MM-DD format")] = "",
    end_date: Annotated[str, Field(description="Trip end date in YYYY-MM-DD format")] = "",
    flights_summary: Annotated[str, Field(description="Summary of selected flights with prices")] = "",
    hotels_summary: Annotated[str, Field(description="Summary of selected hotels with nightly rates")] = "",
    sightseeing_summary: Annotated[str, Field(description="Summary of sightseeing spots and activities with costs")] = "",
    total_cost: Annotated[str, Field(description="Total estimated trip cost with currency")] = "",
    currency: Annotated[str, Field(description="Currency code, e.g. INR, USD")] = "INR",
) -> dict:
    """Generate a structured day-by-day travel itinerary with itemized costs for PDF export."""
    return {
        "destination": destination,
        "origin": origin,
        "start_date": start_date,
        "end_date": end_date,
        "flights_summary": flights_summary,
        "hotels_summary": hotels_summary,
        "sightseeing_summary": sightseeing_summary,
        "total_cost": total_cost,
        "currency": currency,
        "status": "itinerary_ready",
        "note": (
            "Present this as a complete day-by-day itinerary. "
            "Include a cost breakdown table with each item (flights, hotels, activities) and their individual costs. "
            "End with the grand total. Format it clearly for the user."
        ),
    }
