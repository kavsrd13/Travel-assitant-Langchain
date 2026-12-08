"""
API Health Check Script for TravelAssistant (LangChain + Groq) Project
Checks: Google Flights, Google Hotels, Google Maps (Sightseeing), TripAdvisor, and Groq API
"""

import os
import pprint
import serpapi
from dotenv import load_dotenv

load_dotenv()

pp = pprint.PrettyPrinter(indent=2, width=120)

API_KEY = os.getenv("SERPAPI_KEY")


def check_flights():
    params = {
        "engine": "google_flights",
        "departure_id": "CDG",
        "arrival_id": "JFK",
        "currency": "USD",
        "type": "2",
        "outbound_date": "2027-02-10",
    }
    try:
        client = serpapi.Client(api_key=API_KEY)
        results = client.search(params)
        print("\n=== Flights API ===")
        if results.get("best_flights"):
            print("Status: OK\nBest Flights:")
            pp.pprint(results["best_flights"])
        else:
            print("Status: No results")
    except Exception as e:
        print("Status: ERROR\nFlights API Error:", e)


def check_hotels():
    params = {
        "engine": "google_hotels",
        "q": "Bali Resorts",
        "check_in_date": "2027-02-10",
        "check_out_date": "2027-02-15",
    }
    try:
        client = serpapi.Client(api_key=API_KEY)
        results = client.search(params)
        print("\n=== Hotels API ===")
        if results.get("properties"):
            print("Status: OK\nProperties:")
            pp.pprint(results["properties"])
        else:
            print("Status: No results")
    except Exception as e:
        print("Status: ERROR\nHotels API Error:", e)


def check_sightseeing():
    params = {
        "engine": "google_maps",
        "q": "sightseeing in Bali",
    }
    try:
        client = serpapi.Client(api_key=API_KEY)
        results = client.search(params)
        print("\n=== Sightseeing API ===")
        if results.get("local_results"):
            print("Status: OK\nLocal Results:")
            pp.pprint(results["local_results"])
        else:
            print("Status: No results")
    except Exception as e:
        print("Status: ERROR\nSightseeing API Error:", e)


def check_tripadvisor():
    params = {
        "engine": "tripadvisor",
        "q": "Rome",
        "ssrc": "a",
    }
    try:
        client = serpapi.Client(api_key=API_KEY)
        results = client.search(params)
        print("\n=== TripAdvisor API ===")
        if results.get("places"):
            print("Status: OK\nPlaces:")
            pp.pprint(results["places"])
        else:
            print("Status: No results")
    except Exception as e:
        print("Status: ERROR\nTripAdvisor API Error:", e)


def check_groq():
    from langchain_groq import ChatGroq

    model_name = os.getenv("GROQ_MODEL_NAME", "openai/gpt-oss-120b")
    try:
        llm = ChatGroq(model=model_name, groq_api_key=os.getenv("GROQ_API_KEY"), temperature=0)
        response = llm.invoke("Reply with 'Groq OK' in two words.")
        print("\n=== Groq LLM API ===")
        print(f"Model: {model_name}")
        print(f"Status: OK -> {response.content}")
    except Exception as e:
        print("\n=== Groq LLM API ===")
        print("Status: ERROR\nGroq API Error:", e)


if __name__ == "__main__":
    print("\n==============================\n   API Health Check Results\n==============================")
    check_groq()
    check_flights()
    check_hotels()
    check_sightseeing()
    check_tripadvisor()
