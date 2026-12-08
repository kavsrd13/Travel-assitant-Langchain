import asyncio
import os
import uuid
from dotenv import load_dotenv

from observability import configure_observability
from telemetry_store import finish_run, start_run
from travel_workflow import DEFAULT_GROQ_MODEL, build_travel_workflow
from workflow_stream import stream_agent_messages

# Load environment variables
load_dotenv()
configure_observability()


async def run_travel_workflow(task: str) -> None:
    api_key = os.getenv("GROQ_API_KEY", "")
    model_name = os.getenv("GROQ_MODEL_NAME") or DEFAULT_GROQ_MODEL
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing. Set it in your .env file.")

    run_id = str(uuid.uuid4())
    workflow = build_travel_workflow(api_key=api_key, model_name=model_name, run_id=run_id)

    start_run(task, model_name, run_id=run_id)
    try:
        async for agent_name, response in stream_agent_messages(workflow, task, run_id):
            print(f"\n--- {agent_name} ---\n")
            print(response)
    except Exception as error:
        finish_run(run_id, "failed", type(error).__name__)
        raise
    else:
        finish_run(run_id, "completed")


if __name__ == "__main__":
    task = (
        "Plan a trip from Delhi to Bali, including economy flight options, and budget hotels recommendations, "
        "sightseeing suggestions, and top attractions for 10 Feb 2027 to 18 Feb 2027. "
        "Also, provide an estimated total cost for the trip in INR"
    )
    asyncio.run(run_travel_workflow(task))
