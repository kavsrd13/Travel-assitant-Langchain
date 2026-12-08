# Hands-On Lab: Multi-Agent Travel Assistant (LangChain + Groq + Azure Container Apps CI/CD)

This lab guides you step by step from **forking the repository** to **running the LangChain + Groq multi-agent system locally**, **deploying it to Azure Container Apps**, and **modifying an agent with automated CI/CD via GitHub Actions**.

> **Repository to fork:** `https://github.com/kavsrd13/Travel-assitant-Langchain`

---

## Prerequisites Checklist

Before starting, make sure you have:

1. **GitHub account** (logged in at [github.com](https://github.com))
2. **Git** installed (`git --version`)
3. **Python 3.11+** installed (`python --version`)
4. **`uv`** (optional, faster virtual environments: `uv --version`) — standard `python -m venv` also works
5. **Groq API Key** from [console.groq.com](https://console.groq.com) (`GROQ_API_KEY`)
6. **SerpAPI Key** from [serpapi.com](https://serpapi.com) (`SERPAPI_KEY`)
7. **Azure Account + Azure CLI** (`az --version`) for Exercises 2 and 3
8. **Docker Desktop** (optional, for the local container smoke test in Exercise 2)

---

## Exercise 1: Build & Run the Multi-Agent System Locally

In this exercise, you will fork and clone the project, create an isolated Python virtual environment, install dependencies, configure your Groq, SerpAPI, and Admin keys, verify the unit tests and APIs, and run the multi-agent Travel Assistant locally.

### Step 1.1 — Fork the GitHub Repository

1. Open `https://github.com/kavsrd13/Travel-assitant-Langchain` in your browser.
2. Click **Fork** (top-right corner).
3. Keep the repository name `Travel-assitant-Langchain` (or choose your preferred name) and leave **Copy the `main` branch only** checked.
4. Click **Create fork**.

### Step 1.2 — Clone Your Fork Locally

Replace `<YOUR_GITHUB_USERNAME>` with your GitHub username:

```bash
git clone https://github.com/<YOUR_GITHUB_USERNAME>/Travel-assitant-Langchain.git
cd Travel-assitant-Langchain
```

Verify you are on the `main` branch and inspect the project layout:

```bash
git status
git branch -a
```

Key files you will work with:
- `travel_workflow.py` — LangChain `create_agent` supervisor (`TravelSupervisor`) + 6 specialist subagents powered by `ChatGroq`
- `agents/` — LangChain `@tool` implementations (`search_flights`, `search_hotels`, `search_sightseeing`, `search_tripadvisor`, `calculate_trip_cost`, `generate_itinerary`)
- `agent_middleware.py` — LangChain `AgentMiddleware` (`ToolAuditMiddleware`, `TokenUsageMiddleware`)
- `telemetry_store.py` — SQLite observability store
- `app.py` — Streamlit user interface + PDF export (`pdf_export.py`)
- `pages/1_Admin.py` — Password-protected Admin Control Center dashboard
- `main.py` — CLI entry point

### Step 1.3 — Create a Python Virtual Environment

#### Option A: Using `uv` (recommended)

```powershell
# Windows PowerShell
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
uv venv .venv --python 3.11
source .venv/bin/activate
```

#### Option B: Using standard `venv`

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

Confirm the virtual environment Python is active:

```bash
python --version
```

### Step 1.4 — Install Required Libraries

#### Using `uv`:

```bash
uv pip install -r requirements.txt
```

#### Or using `pip`:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Verify key LangChain and Groq packages installed:

```bash
python -c "import langchain, langchain_groq, langgraph, streamlit; print('Imports OK:', langchain.__version__)"
```

### Step 1.5 — Configure Environment Variables (`.env`)

1. Copy `.env.example` to `.env`:

   ```powershell
   # Windows PowerShell
   Copy-Item .env.example .env
   ```

   ```bash
   # macOS / Linux
   cp .env.example .env
   ```

2. Generate secure PBKDF2 admin credentials for the `/Admin` dashboard:

   ```bash
   python admin_auth.py
   ```

   Enter an admin username (for example `admin`) and a password when prompted. Copy the three printed lines (`ADMIN_USERNAME`, `ADMIN_PASSWORD_SALT`, `ADMIN_PASSWORD_HASH`).

3. Open `.env` in your editor and fill in your keys and admin credentials:

   ```env
   GROQ_API_KEY=gsk_your_groq_api_key_here
   GROQ_MODEL_NAME=openai/gpt-oss-120b
   SERPAPI_KEY=your_serpapi_key_here

   ADMIN_USERNAME=admin
   ADMIN_PASSWORD_SALT=<paste_salt_from_admin_auth.py>
   ADMIN_PASSWORD_HASH=<paste_hash_from_admin_auth.py>

   ENABLE_SENSITIVE_DATA=true
   TELEMETRY_MAX_PAYLOAD_CHARS=20000
   ENABLE_CONSOLE_EXPORTERS=false
   ```

   > **Important:** Never commit `.env` to GitHub (`.gitignore` excludes it automatically).

### Step 1.6 — Run Unit Tests & API Health Checks

1. Run the offline unit test suite (25 tests covering middleware, tools, telemetry DB, PDF export, admin auth, and workflow streaming):

   ```bash
   python -m unittest discover -s tests -v
   ```

   Confirm output ends with `Ran 25 tests ... OK`.

2. Verify live Groq and SerpAPI connectivity:

   ```bash
   python Test/check_apis.py
   ```

   Confirm you see:
   - `=== Groq LLM API ===` → `Status: OK -> Groq OK`
   - `=== Flights API ===` → `Status: OK`
   - `=== Hotels API ===` → `Status: OK`
   - `=== Sightseeing API ===` → `Status: OK`
   - `=== TripAdvisor API ===` → `Status: OK`

### Step 1.7 — Run the Multi-Agent Workflow via CLI

Run the standalone CLI runner to watch each agent collaborate in your terminal:

```bash
python main.py
```

You should see sequential output sections for:
1. `--- FlightAgent ---`
2. `--- HotelAgent ---`
3. `--- SightseeingAgent ---`
4. `--- TripAdvisorAgent ---`
5. `--- CostCalculatorAgent ---`
6. `--- ItineraryAgent ---`
7. `--- TravelSupervisor ---`

### Step 1.8 — Launch the Streamlit Web App & Admin Control Center

Start Streamlit locally:

```bash
python -m streamlit run app.py
```

1. Open `http://localhost:8501` in your browser.
2. In the left sidebar, verify:
   - Status pill reads **`● Connected (Groq)`**
   - **Groq Model** shows `openai/gpt-oss-120b` (you can also switch to `openai/gpt-oss-20b` if your free-tier daily quota on `120b` runs low)
   - All 6 planning modules appear
3. Enter a prompt (use **future travel dates**, e.g., 2027) or click one of the quick prompt buttons, then click **🚀 Plan Trip**:
   ```text
   Plan a 3-day budget trip from Delhi to Goa for 10-13 Feb 2027 with flights, hotels, sightseeing & total cost in INR
   ```
4. Wait for the specialist agents and final itinerary to complete.
5. Scroll down, click **📄 Generate Itinerary PDF**, then click **⬇️ Download Itinerary PDF** and verify `travel_itinerary.pdf` opens properly.
6. Open `http://localhost:8501/Admin` in a new tab, sign in with your `ADMIN_USERNAME` and password, and inspect:
   - **Overview**: Token usage, tool call outcomes, latency, recent runs
   - **Run explorer**: Waterfall timeline + full prompt/tool execution trace
   - **Model calls**: Groq `input_tokens`, `output_tokens`, `total_tokens`, and latency

✅ **Exercise 1 Checkpoint:** You have the multi-agent Travel Assistant running locally with live Groq + SerpAPI calls, PDF export, and SQLite observability.

---

## Exercise 2: Deploy the App to Azure Container Apps

In this exercise, you will optionally smoke-test the Docker container locally and then deploy your LangChain + Groq application to **Azure Container Apps**.

### Step 2.1 — (Optional) Local Docker Smoke Test

If Docker Desktop is running, verify the container builds and starts cleanly:

```bash
docker build -t travel-assistant-langchain .
docker run --rm -p 8501:8501 --env-file .env travel-assistant-langchain
```

Open `http://localhost:8501` to confirm the containerized app works, then press `Ctrl+C` to stop it.

### Step 2.2 — Sign In to Azure & Check Subscription

```bash
az login
az account show --query "{name:name, id:id, tenantId:tenantId}" -o table
```

If you have multiple subscriptions, select the one you want to use:

```bash
az account set --subscription "<YOUR_SUBSCRIPTION_ID>"
```

### Step 2.3 — Install Container Apps Extension & Register Providers

```bash
az extension add --name containerapp --upgrade --yes
az provider register --namespace Microsoft.App --wait
az provider register --namespace Microsoft.OperationalInsights --wait
az provider register --namespace Microsoft.ContainerRegistry --wait
```

### Step 2.4 — Create a Resource Group

Choose a unique resource group name and supported region (e.g., `eastus`):

```bash
az group create --name travel-assistant-rg --location eastus
```

### Step 2.5 — Build and Deploy with `az containerapp up`

Choose a **globally unique, lowercase** container app name (only lowercase letters `a-z`, digits `0-9`, and hyphens `-`, max 32 characters—for example `travel-assistant-<your-initials>`):

```bash
az containerapp up \
  --name travel-assistant-<your-initials> \
  --resource-group travel-assistant-rg \
  --location eastus \
  --source . \
  --ingress external \
  --target-port 8501
```

Wait 2–4 minutes while Azure builds the Docker image in Azure Container Registry (ACR), provisions the Container Apps Environment, and starts the container.

### Step 2.6 — Configure Secrets, Environment Variables & Scaling

1. Store sensitive keys as Container App secrets (never pass raw API keys as plain environment variables):

   ```bash
   az containerapp secret set \
     --name travel-assistant-<your-initials> \
     --resource-group travel-assistant-rg \
     --secrets \
       "groq-api-key=<YOUR_GROQ_API_KEY>" \
       "serpapi-key=<YOUR_SERPAPI_KEY>" \
       "admin-username=<YOUR_ADMIN_USERNAME>" \
       "admin-password-salt=<YOUR_ADMIN_PASSWORD_SALT>" \
       "admin-password-hash=<YOUR_ADMIN_PASSWORD_HASH>"
   ```

2. Wire the secrets into environment variables, set `GROQ_MODEL_NAME`, disable sensitive payload capture (`ENABLE_SENSITIVE_DATA=false`), and set cost-guard scaling (`0–2` replicas):

   ```bash
   az containerapp update \
     --name travel-assistant-<your-initials> \
     --resource-group travel-assistant-rg \
     --set-env-vars \
       "GROQ_MODEL_NAME=openai/gpt-oss-120b" \
       "GROQ_API_KEY=secretref:groq-api-key" \
       "SERPAPI_KEY=secretref:serpapi-key" \
       "ADMIN_USERNAME=secretref:admin-username" \
       "ADMIN_PASSWORD_SALT=secretref:admin-password-salt" \
       "ADMIN_PASSWORD_HASH=secretref:admin-password-hash" \
       "ENABLE_SENSITIVE_DATA=false" \
       "TELEMETRY_DB_PATH=/tmp/agent_observability.sqlite3" \
     --min-replicas 0 \
     --max-replicas 2
   ```

### Step 2.7 — Verify the Live Cloud Deployment

Retrieve your public HTTPS URL:

```bash
az containerapp show \
  --name travel-assistant-<your-initials> \
  --resource-group travel-assistant-rg \
  --query "properties.configuration.ingress.fqdn" \
  --output tsv
```

Open `https://<your-fqdn>` in your browser (wait ~10 seconds if scaling from zero), run a trip planning query, and check `https://<your-fqdn>/Admin`.

✅ **Exercise 2 Checkpoint:** Your LangChain + Groq Travel Assistant is running live on Azure Container Apps over HTTPS.

---

## Exercise 3: CI/CD Pipeline — Modify an Agent & Auto-Deploy via GitHub Actions

In this exercise, you will wire GitHub Actions to your Azure resource group, modify an agent's instructions locally, commit and push to GitHub, and watch GitHub Actions automatically test and redeploy your updated app.

### Step 3.1 — Create an Azure Service Principal for GitHub Actions

Create a Service Principal scoped strictly to your resource group (`travel-assistant-rg`) and grant both **`Contributor`** and **`User Access Administrator`** (so `az containerapp up` can assign ACR pull permissions if creating/updating container apps), plus **`AcrPush`** on your Azure Container Registry:

#### PowerShell:

```powershell
$SUBSCRIPTION_ID = az account show --query id --output tsv
$RG = "travel-assistant-rg"
$RG_SCOPE = "/subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RG"

# 1. Create Service Principal and capture JSON credentials
$SP_JSON = az ad sp create-for-rbac `
  --name "travel-assistant-github-<your-initials>" `
  --role Contributor `
  --scopes $RG_SCOPE `
  --json-auth

# 2. Grant User Access Administrator on the Resource Group
$CLIENT_ID = ($SP_JSON | ConvertFrom-Json).clientId
az role assignment create --assignee $CLIENT_ID --role "User Access Administrator" --scope $RG_SCOPE

# 3. Grant AcrPush on the Container Registry
$ACR_NAME = az acr list --resource-group $RG --query "[0].name" --output tsv
$ACR_ID = az acr show --name $ACR_NAME --query id --output tsv
az role assignment create --assignee $CLIENT_ID --role AcrPush --scope $ACR_ID

# 4. Print the JSON to copy into GitHub secret AZURE_CREDENTIALS (keep private!)
$SP_JSON
```

#### Bash (macOS / Linux):

```bash
SUBSCRIPTION_ID=$(az account show --query id --output tsv)
RG="travel-assistant-rg"
RG_SCOPE="/subscriptions/$SUBSCRIPTION_ID/resourceGroups/$RG"

SP_JSON=$(az ad sp create-for-rbac \
  --name "travel-assistant-github-<your-initials>" \
  --role Contributor \
  --scopes "$RG_SCOPE" \
  --json-auth)

CLIENT_ID=$(echo "$SP_JSON" | python3 -c "import sys, json; print(json.load(sys.stdin)['clientId'])")
az role assignment create --assignee "$CLIENT_ID" --role "User Access Administrator" --scope "$RG_SCOPE"

ACR_NAME=$(az acr list --resource-group "$RG" --query "[0].name" --output tsv)
ACR_ID=$(az acr show --name "$ACR_NAME" --query id --output tsv)
az role assignment create --assignee "$CLIENT_ID" --role AcrPush --scope "$ACR_ID"

echo "$SP_JSON"
```

> **Security note:** Never commit this JSON output to any file in your repository.

### Step 3.2 — Enable GitHub Actions on Your Fork

1. Open your forked repository on GitHub (`https://github.com/<YOUR_GITHUB_USERNAME>/Travel-assitant-Langchain`).
2. Click the **Actions** tab.
3. Because GitHub disables workflows on newly forked repositories by default, click **I understand my workflows, go ahead and enable them**.

### Step 3.3 — Add GitHub Repository Secrets & Variables

In your forked repository, go to **Settings → Secrets and variables → Actions**.

1. Under the **Secrets** tab, click **New repository secret** and add:

   | Secret Name | Value |
   | --- | --- |
   | `AZURE_CREDENTIALS` | Complete JSON output from Step 3.1 |
   | `GROQ_API_KEY` | Your Groq API key (`gsk_...`) |
   | `SERPAPI_KEY` | Your SerpAPI key |
   | `ADMIN_USERNAME` | Your admin username from `.env` |
   | `ADMIN_PASSWORD_SALT` | Your `ADMIN_PASSWORD_SALT` from `.env` |
   | `ADMIN_PASSWORD_HASH` | Your `ADMIN_PASSWORD_HASH` from `.env` |

2. Switch to the **Variables** tab, click **New repository variable** and add:

   | Variable Name | Example Value |
   | --- | --- |
   | `AZURE_RESOURCE_GROUP` | `travel-assistant-rg` |
   | `AZURE_LOCATION` | `eastus` |
   | `AZURE_CONTAINER_APP_NAME` | `travel-assistant-<your-initials>` |
   | `GROQ_MODEL_NAME` | `openai/gpt-oss-120b` |

### Step 3.4 — Review the CI/CD Pipeline Files

Open `.github/workflows/deploy-azure.yml` and `scripts/deploy-azure.sh` to see how automation works:
1. Every push to `main` triggers **Job 1 (`test`)**: installs `requirements.txt`, runs `python -m unittest discover -s tests -v`, and runs `python -m py_compile` on all modules.
2. Only if `test` passes, **Job 2 (`deploy`)** runs: verifies required secrets/variables exist, logs into Azure via `azure/login@v2`, and executes `bash scripts/deploy-azure.sh` to rebuild and deploy your Container App.

### Step 3.5 — Modify an Agent's Instructions Locally

Now customize the multi-agent behavior by editing `travel_workflow.py`:

1. Open `travel_workflow.py` and locate `itinerary_agent` (around line 213):

   ```python
    itinerary_agent = make_specialist(
        name="ItineraryAgent",
        system_prompt=(
            "You are ItineraryAgent. Call generate_itinerary ONCE (passing destination, origin, start_date, end_date, flights_summary, hotels_summary, sightseeing_summary, total_cost, and currency), "
            "then produce a clean day-by-day travel itinerary using the flight, hotel, sightseeing, and cost details provided. "
            "Include Morning, Afternoon, and Evening highlights for each day, plus an itemized cost breakdown markdown table with the grand total at the end."
        ),
        tools=[generate_itinerary],
    )
   ```

2. Update the `system_prompt` to also include **local travel tips & packing advice**:

   ```python
    itinerary_agent = make_specialist(
        name="ItineraryAgent",
        system_prompt=(
            "You are ItineraryAgent. Call generate_itinerary ONCE (passing destination, origin, start_date, end_date, flights_summary, hotels_summary, sightseeing_summary, total_cost, and currency), "
            "then produce a clean day-by-day travel itinerary using the flight, hotel, sightseeing, and cost details provided. "
            "Include Morning, Afternoon, and Evening highlights for each day, an itemized cost breakdown markdown table with the grand total, "
            "and a short 'Local Travel & Packing Tips' section tailored to the destination and travel dates."
        ),
        tools=[generate_itinerary],
    )
   ```

3. Run the local unit tests to confirm your edit doesn't break syntax or tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

### Step 3.6 — Commit & Push to Trigger Automated CI/CD

```bash
git status
git diff travel_workflow.py
git add travel_workflow.py
git commit -m "Add local travel and packing tips to ItineraryAgent instructions"
git push origin main
```

### Step 3.7 — Monitor GitHub Actions & Verify the Redeployed App

1. Open your repository's **Actions** tab on GitHub (or run `gh run watch` if you use GitHub CLI).
2. Watch the **CI & Deploy Travel Assistant to Azure** workflow:
   - Wait for **Run Tests & Syntax Checks** (`test`) to turn green.
   - Wait for **Build & Deploy to Azure Container Apps** (`deploy`) to complete (~3–4 minutes).
3. Expand the `Build and deploy to Azure Container Apps` step log and confirm the final line prints:
   ```text
   Travel Assistant is available at https://travel-assistant-<your-initials>.<region>.azurecontainerapps.io
   ```
4. Open that URL in your browser, submit a trip query, and verify that the final **Final itinerary** output now includes your new **Local Travel & Packing Tips** section!

✅ **Exercise 3 Checkpoint:** You have modified an agent prompt, committed to GitHub, passed automated CI tests, and automatically deployed the new revision to Azure Container Apps.

---

## Troubleshooting Quick Reference

| Issue | Cause & Fix |
| --- | --- |
| `Configuration Missing` in Streamlit | Ensure `.env` exists locally (or Secrets/Variables are set in Azure/GitHub) with `GROQ_API_KEY` and `SERPAPI_KEY`. |
| Groq `404 model_not_found` | Switch `GROQ_MODEL_NAME` to `openai/gpt-oss-120b` or `openai/gpt-oss-20b`. |
| Groq `429 RateLimitError` (TPD limit) | Free tier has a daily token limit per model; switch the sidebar **Groq Model** dropdown from `openai/gpt-oss-120b` to `openai/gpt-oss-20b` or wait for the reset timer. |
| GitHub Actions `Missing required GitHub Actions secret/var` | Verify all 3 required Secrets (`AZURE_CREDENTIALS`, `GROQ_API_KEY`, `SERPAPI_KEY`) and 3 required Variables (`AZURE_RESOURCE_GROUP`, `AZURE_LOCATION`, `AZURE_CONTAINER_APP_NAME`) are set on **your fork** (not upstream). |
| `AuthorizationFailed` on `roleAssignments/write` during deploy | Grant `User Access Administrator` on your Resource Group to your Service Principal (Step 3.1). |
