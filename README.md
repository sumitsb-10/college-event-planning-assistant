# College Event Planning Assistant

A learning prototype that turns an event request into a cited proposal, checks it with agents, routes venue policy review to a separate A2A process, records a faculty decision, and can send the approved result through n8n.

> The documents in `data/sample/` are fictional coursework examples, not official college policy or vendor quotes. Replace them with approved documents before real use.

## Roles and architecture

- **RAG** (`src/app.py`): extracts Markdown/text sections and PDF pages, scores them with TF-IDF, and returns up to three source citations.
- **CrewAI** (`src/agents.py`): Event Planner drafts; Budget Reviewer checks prices and math; Policy Reviewer flags venue/policy conflicts. The planner and in-process reviewers run as a sequential crew.
- **LangGraph** (`src/api.py`): routes retrieval → CrewAI → remote review and records status in shared workflow state.
- **A2A** (`src/policy_server.py`, `src/a2a_client.py`): a separate HTTP process publishes a policy reviewer Agent Card; the API discovers and calls it.
- **Faculty + n8n**: the API exposes a decision endpoint. `n8n/college_event_approval.json` imports a webhook workflow that creates the proposal, pauses for faculty email approval, writes the decision back to the API, and sends the approved proposal to the supplied test inbox.

```mermaid
flowchart LR
  U[Event request] --> N[n8n webhook]
  N --> A[FastAPI + LangGraph]
  A --> R[RAG: cited source sections/pages]
  R --> C[CrewAI planner + budget + policy]
  C --> P[A2A HTTP call]
  P --> S[Separate policy reviewer process]
  S --> A
  A --> J[JSON decision ledger]
  A --> H[Pending faculty approval]
  H --> N
  N --> G[Faculty approves or declines by email]
  G --> D[Decision persisted by API]
  D -->|approved| E[Email proposal to test inbox]
```

## Requirements

- Windows 10/11, Python 3.11 or 3.12, Git.
- Gemini API key for CrewAI's Google GenAI model.
- n8n local installation and an SMTP credential for the faculty approval and test email.

## Setup (Windows Command Prompt)

```bat
cd /d C:\path\to\college-event-assistant
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
notepad .env
```

Put your Gemini key in `.env`; never commit that file. `.gitignore` excludes it.

## Run

Open two Command Prompt windows at the project directory and activate `.venv` in each.

**Window 1 — A2A policy reviewer:**

```bat
python src\policy_server.py
```

Keep this process running. It listens locally on port 41241.

**Window 2 — API:**

```bat
python -m uvicorn api:api --app-dir src --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs`. Submit `POST /proposals` with:

```json
{"event_request":"Plan a one-day technical workshop for 100 students in the main seminar hall, 10 AM to 5 PM, with tea, printed programmes, and a maximum budget of Rs 25,000."}
```

The response includes citations, draft, remote review, and a `request_id`. The JSON record is saved under `data/decisions/`. To record faculty approval or rejection, use `POST /proposals/{request_id}/decision` with `{"decision":"approve","reviewer":"Faculty Coordinator","note":"Reviewed"}`. An approval or rejection cannot be changed after it is recorded.

Add authoritative Markdown, text, or PDF documents to `data/`; Markdown headings become section citations and PDF citations include page numbers. The RAG code refuses to invent a citation when retrieval finds no matching evidence; the workflow escalates that case.

## n8n workflow

Import `n8n/college_event_approval.json` in n8n. Create an SMTP credential for the three Send Email nodes. For Gmail, use `smtp.gmail.com`, port `465` with SSL/TLS (or port `587` with STARTTLS), and your Gmail address plus a Google App Password. Enter the App Password only in n8n; do not put it in this repository. Google requires 2-Step Verification before creating an App Password. Then set the Webhook node's production URL and activate the workflow. POST JSON with `event_request`, `sender_email`, `faculty_email`, `test_inbox`, and `reviewer_name` to its production webhook URL. Ensure this local API is reachable by n8n: use `http://127.0.0.1:8000` when n8n runs directly on Windows; when n8n runs in Docker, change the HTTP Request node base URL to `http://host.docker.internal:8000`.

The proposal and final decision persist in local JSON files. n8n execution history records the workflow run. The final email branch runs only after the faculty approval step returns approval. Verify delivery by opening the test inbox and saving a screenshot as submission evidence; a successful node alone does not prove receipt.

## Evidence to capture for submission

1. Swagger response showing source and section/page citations.
2. A2A server terminal Agent Card discovery and policy response.
3. A conflict run (for example, request 200 attendees in the 180-capacity hall) and its escalation/reviewer warning.
4. Faculty approve and reject runs, including JSON status under `data/decisions/`.
5. n8n execution showing the approval gate and email node, plus the received email in the test inbox.
6. Export the configured n8n workflow before submission; do not include credentials.

## Git safety

```bat
git init
git add .
git status
```

Before committing, confirm `.env` and `.venv/` are absent from the staged list. Then commit and push to a GitHub repository you own. Never paste API keys into source, screenshots, or GitHub.
