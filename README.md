# 📄 APAD — A Paper A Day

> Automatically turn scientific papers in a Google Drive folder into beginner-friendly digest emails — synced, analyzed by an LLM, stored in MongoDB, and delivered on a schedule.

APAD watches a Google Drive folder for PDFs, runs each paper through an LLM analysis pipeline (LangChain), persists structured results in MongoDB, and emails a clean HTML digest. Everything runs on a daily scheduler, with on-demand API endpoints for manual control.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.13+-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white">
  <img alt="MongoDB" src="https://img.shields.io/badge/MongoDB-Atlas-47A248?logo=mongodb&logoColor=white">
  <img alt="LangChain" src="https://img.shields.io/badge/LangChain-core_1.x-1C3C3C">
  <img alt="Docker" src="https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-MIT-yellow">
</p>

---

## ✨ Features

- **Drive sync** — discovers new PDFs in a configured Drive folder and tracks them in MongoDB.
- **PDF upload API** — push PDFs into the Drive folder over HTTP.
- **LLM analysis pipeline** — extracts text, tables, and figures, then produces a structured analysis.
- **Beginner-friendly output** — every paper gets a plain-English "story" alongside a dense technical summary.
- **Resilient LLM layer** — primary provider with automatic fallback on any 4xx/5xx or connection error.
- **Atomic FIFO queue** — papers are claimed atomically so they're never double-processed.
- **HTML digest emails** — one batched email per run, sent over SMTP (Gmail app password).
- **Daily scheduler** — sync → analyze → email runs automatically (APScheduler), with optional run-on-startup.
- **Containerized** — `Dockerfile` + `compose.yaml` for one-command local dev and deployment.

---

## 🧱 Tech Stack

| Layer | Technology |
|-------|-----------|
| **API** | FastAPI · Uvicorn · Pydantic v2 |
| **Database** | MongoDB (Atlas) via PyMongo |
| **LLM / Orchestration** | LangChain Core · `langchain-groq` · `langchain-openai` (OpenRouter) |
| **PDF parsing** | PyMuPDF (text + images) · pdfplumber (tables) |
| **Integrations** | Google Drive API (service account) · SMTP email (fastapi-mail) |
| **Scheduling** | APScheduler (cron) |
| **Packaging / Runtime** | `uv` · Docker · Docker Compose |

> **LLM defaults:** Groq `llama-3.3-70b-versatile` (primary) with OpenRouter `meta-llama/llama-3.3-70b-instruct:free` (fallback). Both are OpenAI-compatible, so any provider/model can be swapped in via environment variables.

---

## 🏗️ Architecture

```
                         ┌─────────────────────────────────────────────┐
                         │                FastAPI app                   │
                         │  /drive   /papers   /task   /health          │
                         └───────┬───────────────┬──────────────┬───────┘
                                 │               │              │
                  upload / list  │      sync /   │   analyze /  │
                                 ▼      query     ▼   process    ▼
        ┌──────────────┐   ┌──────────────┐  ┌──────────────────────────┐
        │ Google Drive │◄─►│   Services    │  │   LangChain LLM layer     │
        │   (PDFs)     │   │  drive / sync │  │  primary ──► fallback ──► │
        └──────────────┘   │  pipeline     │  │  (Groq)     (OpenRouter)  │
                           │  analyze      │  └──────────────────────────┘
                           │  pdf_extract  │
                           │  digest/email │
                           └──────┬────────┘
                                  │  persist papers / analysis / digests
                                  ▼
                           ┌──────────────┐
                           │   MongoDB     │  collections: papers, digests
                           └──────────────┘

        ┌──────────────────────────────────────────────────────────────┐
        │  APScheduler (daily @ SYNC_HOUR):                              │
        │     sync_drive_folder ─► pipeline.process_next ─► send_digest  │
        └──────────────────────────────────────────────────────────────┘
```

### Project layout

```
app/
├── main.py            # FastAPI app + lifespan (DB init, scheduler start/stop)
├── database.py        # MongoDB client + index setup
├── scheduler.py       # APScheduler daily cycle
├── models/
│   └── paper.py       # Pydantic models: Paper, PaperMetadata, PaperAnalysis, Digest
├── routes/
│   ├── drive.py       # /drive   — Drive file upload/list/download
│   ├── papers.py      # /papers  — list / stats / get / sync
│   └── task.py        # /task    — analyze / process-next / send-digest
└── services/
    ├── drive.py       # Google Drive API wrapper (service account)
    ├── sync.py        # Drive folder → papers collection
    ├── pdf_extract.py # PyMuPDF text/images + pdfplumber tables → multimodal message
    ├── llm.py         # LangChain chat client with provider fallback chain
    ├── analyze.py     # prompt + invoke + JSON parse/repair → metadata & analysis
    ├── pipeline.py    # atomic FIFO queue: claim → download → analyze → store
    ├── papers.py      # MongoDB paper queries
    ├── digest.py      # HTML digest builder
    └── email.py       # SMTP sender (fastapi-mail)
```

---

## 🔄 Processing Flow

```
START
  │
  ├─ Sync Drive folder ───────────► new PDFs upserted as PENDING papers
  │
  ├─ Claim next PENDING (atomic) ─► marked PROCESSING (FIFO by created_at)
  │
  ├─ Download PDF from Drive
  │
  ├─ Extract text (PyMuPDF) + tables (pdfplumber) [+ images, optional]
  │
  ├─ Build multimodal LangChain message + system prompt
  │
  ├─ Invoke LLM ──► primary provider ──(on error)──► fallback ──► (optional) tier 3
  │
  ├─ Parse & repair JSON response  ──► PaperMetadata + PaperAnalysis
  │
  ├─ Store results ──► status = COMPLETED, processed_at stamped
  │
  ├─ Build HTML digest of unsent COMPLETED papers
  │
  ├─ Send email (SMTP) ──► flag papers email_sent, record Digest
  │
END
```

The LLM is asked to return a single JSON object containing:

- **The Story** — plain-English explanation, written for a curious 15-year-old.
- **Technical Summary** — dense, precise, with real numbers (never fabricated).
- **Contributions** — the core 2–5 points of what the authors did.
- **Future Work** — admitted limitations + what comes next.
- **Keyword Definitions** — key terms explained simply.
- **Data & Code Availability** — quoted statements, or `null` if not stated.

---

## 🗄️ Data Model

**`papers` collection**

| Field | Description |
|-------|-------------|
| `drive_file_id` | Source Drive file (unique index) |
| `filename`, `mime_type`, `size`, `web_view_link` | Drive metadata |
| `status` | `pending` · `processing` · `completed` · `failed` |
| `error` | Failure reason (if `failed`) |
| `paper_metadata` | title, authors, abstract, venue, published, doi, keywords |
| `analysis` | story, summary, contributions, future_work, keyword_definitions, data/code availability, model |
| `email_sent`, `email_sent_at` | Digest delivery tracking |
| `created_at`, `updated_at`, `processed_at` | Timestamps |

**`digests` collection** — audit trail of sent emails: `recipients`, `subject`, `paper_ids`, `sent_at`.

**Indexes:** unique `drive_file_id`; `(status, created_at)`; `(email_sent, status)`; `digests.sent_at` desc.

---

## 🌐 API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Welcome message |
| `GET`  | `/health` | Health check |
| `GET`  | `/drive/files` | List Drive files (paginated, filterable) |
| `POST` | `/drive/files` | Upload a PDF to the Drive folder |
| `GET`  | `/drive/files/{file_id}` | Get Drive file metadata |
| `GET`  | `/drive/files/{file_id}/download` | Download a file from Drive |
| `GET`  | `/papers` | List papers (filter by status, paginated) |
| `GET`  | `/papers/stats` | Count papers per status |
| `GET`  | `/papers/{paper_id}` | Get a single paper |
| `POST` | `/papers/sync` | Manually trigger a Drive folder sync |
| `POST` | `/task/analyze` | Download + analyze a Drive PDF and persist it |
| `POST` | `/task/process-next` | Process the oldest PENDING paper, then digest |
| `POST` | `/task/send-digest` | Email all unsent COMPLETED papers |

Interactive docs are available at **`/docs`** (Swagger) and **`/redoc`** once running.

---

## 🚀 Getting Started

### Prerequisites

- Python **3.13+** and [`uv`](https://docs.astral.sh/uv/) (or Docker)
- A **MongoDB** connection string (e.g. MongoDB Atlas)
- A **Google service account** with access to your Drive folder
- An LLM API key — **Groq** ([console.groq.com/keys](https://console.groq.com/keys)) and/or **OpenRouter** ([openrouter.ai/keys](https://openrouter.ai/keys))
- A Gmail account with an **App Password** ([myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords), requires 2-Step Verification)

### 1. Configure

```bash
cp .env.example .env
# then fill in the values (see Configuration below)
```

### 2. Run with Docker (recommended)

```bash
docker compose up --build
```

### 2b. Or run locally with uv

```bash
uv sync
uv run uvicorn app.main:app --reload
```

The API will be available at **http://localhost:8000** (docs at **/docs**).

---

## ⚙️ Configuration

All configuration is via environment variables (see [`.env.example`](.env.example)).

### Required

| Variable | Purpose |
|----------|---------|
| `MONGODB_URI` | MongoDB connection string |
| `MONGODB_DB` | Database name |
| `GDRIVE_FOLDER_ID` | Drive folder to sync / upload to |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | Service account key (full JSON, single line) |
| `MAIL_USERNAME` / `MAIL_PASSWORD` | SMTP login (Gmail app password) |
| `GROQ_API_KEY` | Primary LLM key |
| `OPENROUTER_API_KEY` | Fallback LLM key |

### Notable optional settings

| Variable | Default | Purpose |
|----------|---------|---------|
| `MAIL_SERVER` / `MAIL_PORT` | `smtp.gmail.com` / `587` | SMTP server (587 = STARTTLS, 465 = SSL) |
| `DIGEST_RECIPIENTS` | falls back to sender | Comma-separated recipient list |
| `DIGEST_SUBJECT_PREFIX` | `📄 A Paper A Day` | Email subject prefix |
| `SYNC_HOUR` | `6` | Daily run hour (0–23, server local time) |
| `RUN_SYNC_ON_STARTUP` | `0` | Run the full cycle once at boot |
| `GOOGLE_IMPERSONATE_SUBJECT` | — | Workspace user to impersonate (domain-wide delegation) |
| `LLM_PRIMARY_PROVIDER` / `LLM_PRIMARY_MODEL` | `groq` / `llama-3.3-70b-versatile` | Primary provider/model |
| `LLM_FALLBACK_PROVIDER` / `LLM_FALLBACK_MODEL` | `openrouter` / `meta-llama/llama-3.3-70b-instruct:free` | Fallback provider/model |
| `LLM_TEMPERATURE` / `LLM_MAX_TOKENS` / `LLM_TIMEOUT` | `0.2` / `4096` / `120` | Generation parameters |

---

## 📜 License

[MIT](LICENSE)
