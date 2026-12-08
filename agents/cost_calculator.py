from typing_extensions import Annotated
from pydantic import Field
from langchain_core.tools import tool


@tool
def calculate_trip_cost(
    flight_cost: Annotated[float, Field(description="Total flight cost in the original currency")] = 0.0,
    hotel_cost: Annotated[float, Field(description="Total hotel cost in the original currency")] = 0.0,
    activity_cost: Annotated[float, Field(description="Total activity/sightseeing cost in the original currency")] = 0.0,
    currency: Annotated[str, Field(description="Currency of the costs (USD, INR, etc.)")] = "INR",
    exchange_rate: Annotated[float, Field(description="Exchange rate to convert to INR (if not INR)")] = 1.0,
) -> dict:
    """Calculate the total estimated cost of a travel plan."""
    total_cost = flight_cost + hotel_cost + activity_cost
    total_cost_inr = total_cost * exchange_rate

    return {
        "flight_cost": flight_cost,
        "hotel_cost": hotel_cost,
        "activity_cost": activity_cost,
        "total_cost": total_cost,
        "currency": currency,
        "total_cost_inr": total_cost_inr,
        "breakdown": {
            "flights": f"{flight_cost} {currency}",
            "hotels": f"{hotel_cost} {currency}",
            "activities": f"{activity_cost} {currency}",
            "total": f"{total_cost} {currency} (INR {total_cost_inr:.2f})",
        },
    }
