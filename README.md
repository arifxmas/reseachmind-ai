## ResearchMind AI — Autonomous Multi-Agent Research System

**Deploy a team of AI agents. Get a research report in minutes.**

ResearchMind AI is a production-grade, portfolio-quality research assistant that orchestrates **5 specialized AI agents** (Orchestrator, Researcher, Analyst, Writer, Fact-Checker) to turn an open-ended query into a **fact-checked, citation-rich Markdown report**.

- **Live demo (placeholder)**: `https://researchmind.vercel.app`
- **Backend**: FastAPI · LangGraph · Postgres · Redis
- **LLMs**: Gemini 2.0 Flash, Gemini 1.5 Flash, Groq Llama 3.3, Mixtral 8x7B

---

### Tech Stack & Agents

**Core stack**

- **Backend**: FastAPI, LangGraph, LangChain, async SQLAlchemy, Postgres, Redis
- **Agents**: Google Gemini, Groq (Llama 3.3, Mixtral), Tavily, Pinecone-ready memory
- **Frontend**: Next.js 14 (App Router), TypeScript, Tailwind CSS
- **Infra**: Docker, Docker Compose, Railway (backend), Vercel (frontend)

**Agents & models**

| Agent          | Responsibility                                   | Model / Provider                     |
| -------------- | ------------------------------------------------- | ------------------------------------ |
| Orchestrator   | Decompose query, design research strategy         | `gemini-2.0-flash` (Google Gemini)   |
| Researcher     | Web search, source gathering, scraping            | `llama-3.3-70b-versatile` (Groq)     |
| Analyst        | Synthesize findings, themes, contradictions       | `gemini-1.5-flash` (Google Gemini)   |
| Writer         | Draft professional research report (Markdown)     | `mixtral-8x7b-32768` (Groq) + Gemini |
| Fact-Checker   | Verify claims, score confidence, inject warnings  | `gemini-2.0-flash` (Google Gemini)   |

---

### Architecture Overview

High-level flow:

1. **User** submits a research query via the Next.js UI (`/`).
2. **FastAPI** creates a `research_job` in Postgres and enqueues a background workflow.
3. **LangGraph workflow** (`app/graph/workflow.py`) drives the state machine:

   ```text
   START
     ↓
   Orchestrator (Gemini 2.0)  ──► generates sub_tasks, research strategy
     ↓
   Researcher (Groq Llama 3.3 + Tavily + scraper)
     ├─ parallel web search & scraping
     └─ dedupe + LLM-based ranking
     ↓
   Analyst (Gemini 1.5 Flash)
     └─ structured AnalysisOutput (key findings, themes, contradictions, data points)
     ↓
   Writer (Groq Mixtral 8x7B with Gemini fallback)
     └─ 800–1500 word Markdown report with sections + [Source N] markers
     ↓
   Fact-Checker (Gemini 2.0 Flash)
     ├─ extract factual claims from the draft
     ├─ label VERIFIED / UNVERIFIED / CONTRADICTED
     └─ compute confidence_score and inject inline labels
     ↓
   END (status, confidence_score, verified_report persisted to Postgres)
   ```

4. **Frontend** polls `GET /api/v1/research/{id}` and renders agent progress (`AgentProgress`) and the final report (`ReportViewer`).
5. **Reports** can be downloaded as Markdown, shared via URL, or revisited in `/history`.

---

### Quick Start (Local with Docker)

**Prerequisites**

- Docker & Docker Compose
- Python 3.12 (only if you want to run backend without Docker)

**1. Clone the repo**

```bash
git clone https://github.com/your-username/researchmind-ai.git
cd researchmind-ai
```

**2. Configure environment**

```bash
cp backend/.env.example backend/.env
```

Fill in your API keys (see **Environment Variables** below).

**3. Start the full stack**

```bash
docker-compose up --build
```

Services:

- Backend API: `http://localhost:8000` (`/docs` for Swagger)
- Frontend UI: `http://localhost:3000`
- Postgres: `localhost:5432`
- Redis: `localhost:6379`

**4. Run backend tests (optional, outside Docker)**

```bash
cd backend
pip install -r requirements.txt
pytest tests/ -v
```

---

### API Endpoints

Base URL: `http://localhost:8000/api/v1`

| Method | Path                            | Description                                       |
| ------ | -------------------------------- | ------------------------------------------------- |
| POST   | `/research`                     | Create a new research job                         |
| GET    | `/research/{research_id}`       | Get status + partial/final report for a job      |
| GET    | `/research/{research_id}/download` | Download final report as Markdown file        |
| GET    | `/history`                      | List recent research jobs                         |
| GET    | `/health`                       | Health + dependency status (LLMs, DB)             |

**Example: Create a job**

```bash
curl -X POST http://localhost:8000/api/v1/research \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Analyze the competitive landscape of Indian fintech startups in 2025.",
    "depth": "standard"
  }'
```

---

### Environment Variables

Set these in `backend/.env` (or your deployment environment).

| Name                   | Required | Description / Where to get it free                           |
| ---------------------- | -------- | ------------------------------------------------------------- |
| `GOOGLE_API_KEY`       | Yes      | Gemini API key — get from `https://aistudio.google.com`      |
| `GROQ_API_KEY`         | Yes      | Groq API key — get from `https://console.groq.com`           |
| `TAVILY_API_KEY`       | Yes      | Tavily Search key — get from `https://app.tavily.com`        |
| `PINECONE_API_KEY`     | Optional | Pinecone index key — `https://app.pinecone.io`               |
| `PINECONE_INDEX_NAME`  | Optional | Pinecone index name (e.g. `researchmind`)                    |
| `PINECONE_ENVIRONMENT` | Optional | Pinecone environment (e.g. `us-east-1-aws`)                  |
| `DATABASE_URL`         | Yes      | Postgres DSN (Docker: `postgresql+asyncpg://postgres:password@postgres:5432/researchmind`) |
| `REDIS_URL`            | Yes      | Redis URL (Docker: `redis://redis:6379/0`)                   |
| `LANGSMITH_API_KEY`    | Optional | LangSmith key — `https://smith.langchain.com`                |
| `LANGSMITH_PROJECT`    | Optional | LangSmith project name (e.g. `researchmind-ai`)              |
| `LANGCHAIN_TRACING_V2` | Optional | `"true"` to enable LangSmith tracing                         |
| `SECRET_KEY`           | Yes      | 32-byte hex — `python -c "import secrets; print(secrets.token_hex(32))"` |
| `ALLOWED_ORIGINS`      | Yes      | CORS origins, comma-separated (e.g. `http://localhost:3000,https://researchmind.vercel.app`) |
| `APP_ENV`              | Yes      | `development` or `production`                                |
| `RATE_LIMIT_PER_MINUTE`| Yes      | Global rate-limit hint (default `10`)                        |

---

### Deployment

#### Backend — Railway

1. **Create a Railway project** and add a new service from GitHub pointing to this repo.
2. Set environment variables in Railway using the same values as `backend/.env`.
3. Ensure the Dockerfile used is `backend/Dockerfile`.
4. Add `RAILWAY_TOKEN` as a GitHub secret (for CI deploys).
5. On push to `main`, GitHub Actions job **deploy-backend** will run:

   ```bash
   railway up --service backend
   ```

#### Frontend — Vercel

1. Create a Vercel project from the `frontend/` directory.
2. Set `NEXT_PUBLIC_API_URL` to your deployed backend URL (e.g. `https://your-backend.onrailway.app`).
3. Add GitHub secrets:
   - `VERCEL_TOKEN`
   - `VERCEL_ORG_ID`
   - `VERCEL_PROJECT_ID`
4. On push to `main`, GitHub Actions job **deploy-frontend** will run:

   ```bash
   vercel --prod --token=$VERCEL_TOKEN
   ```

---

### License

MIT License

Copyright (c) 2026

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
