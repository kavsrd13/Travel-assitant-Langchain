# Travel Assistant (LangChain + Groq)

> **New here?** Follow the interactive step-by-step student lab on **GitHub Pages**:
> 👉 **[https://kavsrd13.github.io/Travel-assitant-Langchain/](https://kavsrd13.github.io/Travel-assitant-Langchain/)** (also available in [HANDS_ON_EXERCISES.md](HANDS_ON_EXERCISES.md) and [docs/index.html](docs/index.html))
> 1. **Exercise 1:** Forking, setting up `.venv`, installing libraries, and running the multi-agent app locally
> 2. **Exercise 2:** Deploying to Azure Container Apps
> 3. **Exercise 3:** Modifying an agent and auto-deploying via GitHub Actions CI/CD

This project is a multi-agent travel planner converted to **LangChain (`langchain.agents.create_agent`)**, **LangGraph**, and **Groq (`langchain-groq` / `ChatGroq`)**.

In simple words:
- You ask for a trip.
- A `TravelSupervisor` orchestrator delegates tasks to six specialized LangChain subagents (`FlightAgent`, `HotelAgent`, `SightseeingAgent`, `TripAdvisorAgent`, `CostCalculatorAgent`, and `ItineraryAgent`).
- Real-time flight, hotel, sightseeing, and attraction data are fetched via SerpAPI tools.
- LangChain `AgentMiddleware` (`ToolAuditMiddleware` and `TokenUsageMiddleware`) records every tool call, model call, latency, error, and Groq token usage metric to a local SQLite telemetry store.
- A Streamlit UI streams agent progress live, exports an executive PDF itinerary, and provides a password-protected Admin Control Center.

---

## What you need

- Python 3.11+
- A **Groq API key** (`GROQ_API_KEY`) from [console.groq.com](https://console.groq.com)
- A **SerpAPI key** (`SERPAPI_KEY`)

---

## Architecture (LangChain + Groq)

- **LLM Provider (`langchain-groq`)**: `ChatGroq` using `openai/gpt-oss-120b` (configurable via `GROQ_MODEL_NAME` or the Streamlit sidebar).
- **Multi-Agent Pattern**: LangChain **Supervisor / Subagents-as-Tools** (`travel_workflow.py`) built with `langchain.agents.create_agent`.
- **Middleware (`agent_middleware.py`)**: Subclasses `langchain.agents.middleware.AgentMiddleware` (`awrap_tool_call` / `wrap_tool_call` and `awrap_model_call` / `wrap_model_call`) to log tool payloads, model prompts, outputs, and Groq `usage_metadata`.
- **Tools (`agents/*.py`)**: `@tool`-decorated functions using `langchain_core.tools.tool` and Pydantic `Field` annotations (`search_flights`, `search_hotels`, `search_sightseeing`, `search_tripadvisor`, `calculate_trip_cost`, `generate_itinerary`).

---

## Run from scratch (step by step)

### 1) Create virtual environment

```powershell
uv venv .venv --python 3.11
```

### 2) Install dependencies

```powershell
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
```

### 3) Configure environment variables

Copy `.env.example` to `.env` and fill in your keys:

```env
GROQ_API_KEY=your_groq_api_key
GROQ_MODEL_NAME=openai/gpt-oss-120b
SERPAPI_KEY=your_serpapi_key
```

Set admin login in the same `.env` using the PBKDF2 generator:

```powershell
.\.venv\Scripts\python.exe admin_auth.py
```

### 4) Start the Streamlit app

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open:
- User app: `http://localhost:8501`
- Admin Control Center: `http://localhost:8501/Admin`

### 5) (Optional) Run the CLI workflow

```powershell
.\.venv\Scripts\python.exe main.py
```

### 6) (Optional) Seed demo telemetry data

```powershell
.\.venv\Scripts\python.exe scripts/seed_demo_data.py
```

### 7) Run unit tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

---

## Main files

- `app.py` → main Streamlit web app
- `main.py` → CLI entry point
- `travel_workflow.py` → LangChain `create_agent` supervisor + 6 specialist subagents powered by `ChatGroq`
- `agent_middleware.py` → LangChain `AgentMiddleware` for tool & Groq token telemetry
- `workflow_stream.py` → async workflow event adapter & telemetry persistence
- `agents/` → `@tool` definitions for flights, hotels, sightseeing, TripAdvisor, cost calculation, and itinerary generation
- `pages/1_Admin.py` → password-protected admin observability dashboard
- `telemetry_store.py` → local SQLite telemetry DB logic with secret masking
- `pdf_export.py` → executive travel report PDF generator

---

## Security note

- Do **not** commit `.env`.
- Keep `ENABLE_SENSITIVE_DATA=false` in shared or production environments if you do not want prompts and tool payloads persisted locally.

---

## CI/CD & Deploy to Azure Container Apps

The app is packaged in the included [Dockerfile](Dockerfile). The GitHub Actions workflow (`.github/workflows/deploy-azure.yml`) runs two stages:
1. **CI (`test` job)**: Runs on every push/PR to `main` — installs dependencies, runs `python -m unittest discover -s tests -v`, and compile-checks all Python modules.
2. **CD (`deploy` job)**: Runs after `test` passes on pushes to `main` (or manual `workflow_dispatch`) — builds from `Dockerfile` and deploys to Azure Container Apps via `scripts/deploy-azure.sh`.

### Student Guide: Fork, Modify Agents & Auto-Deploy

1. **Fork** this repository (`kavsrd13/Travel-assitant-Langchain`) to your own GitHub account.
2. Open the **Actions** tab in your fork and click **I understand my workflows, go ahead and enable them** (GitHub disables forked workflows by default).
3. Complete the Azure & GitHub setup below in **your forked repository's Settings → Secrets and variables → Actions** (GitHub does not copy secrets/variables when forking).
4. Make your changes to the agents (e.g., `travel_workflow.py` or `agents/*.py`) and push to `main`:
   ```bash
   git add .
   git commit -m "Customize travel agents"
   git push origin main
   ```
   GitHub Actions will automatically run the test suite and deploy your updated app to your Azure Container App.

### One-time Azure setup

1. Install the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli) and sign in:

   ```bash
   az login
   ```

2. Create a resource group:

   ```bash
   az group create --name travel-assistant-rg --location eastus
   ```

3. Bootstrap the Container App once from `Travel-Assistant-LangChain`:

   ```bash
   az containerapp up --name travel-assistant-langchain --resource-group travel-assistant-rg --location eastus --source . --ingress external --target-port 8501
   ```

4. Create a GitHub Actions service principal scoped to the resource group (with `Contributor` + `User Access Administrator` so `az containerapp up` can assign ACR pull permissions automatically on first deploy) and save its JSON output into the GitHub secret `AZURE_CREDENTIALS`:

   ```powershell
   $SUBSCRIPTION_ID = az account show --query id --output tsv
   az ad sp create-for-rbac --name travel-assistant-github --role Contributor --scopes "/subscriptions/$SUBSCRIPTION_ID/resourceGroups/travel-assistant-rg" --json-auth
   $CLIENT_ID = "<clientId from the JSON response>"
   az role assignment create --assignee $CLIENT_ID --role "User Access Administrator" --scope "/subscriptions/$SUBSCRIPTION_ID/resourceGroups/travel-assistant-rg"
   ```

5. Grant `AcrPush` permission on the Container Registry created during bootstrap:

   ```powershell
   $CLIENT_ID = "<clientId from the JSON response>"
   $ACR_NAME = az acr list --resource-group travel-assistant-rg --query "[0].name" --output tsv
   $ACR_ID = az acr show --name $ACR_NAME --query id --output tsv
   az role assignment create --assignee $CLIENT_ID --role AcrPush --scope $ACR_ID
   ```

### GitHub configuration

In **Settings → Secrets and variables → Actions**, add:

**Secrets**

| Name | Value |
| --- | --- |
| `AZURE_CREDENTIALS` | JSON from the service-principal command above |
| `GROQ_API_KEY` | Groq API key |
| `SERPAPI_KEY` | SerpAPI key |
| `ADMIN_USERNAME` | Admin dashboard username (optional) |
| `ADMIN_PASSWORD_SALT` | Generated via `python admin_auth.py` (optional) |
| `ADMIN_PASSWORD_HASH` | Generated via `python admin_auth.py` (optional) |

**Variables**

| Name | Example |
| --- | --- |
| `AZURE_RESOURCE_GROUP` | `travel-assistant-rg` |
| `AZURE_LOCATION` | `eastus` |
| `AZURE_CONTAINER_APP_NAME` | `travel-assistant-langchain` |
| `GROQ_MODEL_NAME` | `openai/gpt-oss-120b` |

### Troubleshoot Azure login: no subscriptions found

If `Sign in to Azure` reports `No subscriptions found`, the service principal in `AZURE_CREDENTIALS` cannot see an enabled subscription in its tenant. The secret being present does not verify its access. Have an Azure administrator:

1. Check that the secret's `tenantId`, `subscriptionId`, and `clientId` identify the intended tenant, subscription, and service principal. Do not print or share the JSON or `clientSecret`. Confirm that the subscription is enabled and contains the target resource group.
2. Sign in to that tenant with an account allowed to manage role assignments, select the intended subscription, and inspect the principal's resource-group access:

   ```powershell
   az login --tenant "<tenantId>"
   az account set --subscription "<subscriptionId>"
   az account show --query "{subscription:id, tenant:tenantId, state:state}" --output table
   $CLIENT_ID = "<clientId>"
   $SP_OBJECT_ID = az ad sp show --id $CLIENT_ID --query id --output tsv
   $RG_SCOPE = "/subscriptions/<subscriptionId>/resourceGroups/travel-assistant-rg"
   az role assignment list --assignee $SP_OBJECT_ID --scope $RG_SCOPE --include-inherited --output table
   ```

3. If missing, grant the resource-group `Contributor` role using the service principal's object ID (and restore the other roles described in the setup above if needed):

   ```powershell
   az role assignment create --assignee-object-id $SP_OBJECT_ID --assignee-principal-type ServicePrincipal --role Contributor --scope $RG_SCOPE
   ```

If the credentials refer to the wrong principal or tenant, update the GitHub secret with the correct service-principal JSON instead. Allow time for role assignments to propagate, then rerun the failed workflow. Do not use `allow-no-subscriptions`: deployment requires a usable subscription.

### Local container smoke test

```bash
docker build -t travel-assistant-langchain .
docker run --rm -p 8501:8501 --env-file .env travel-assistant-langchain
```

Open `http://localhost:8501`.
