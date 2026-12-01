# SEC 10-K Financial Risk Multi-Agent GraphRAG

[![CI Pipeline](https://github.com/<YOUR_USERNAME>/sec-10k-graphrag/actions/workflows/ci.yml/badge.svg)]
(https://github.com/yash2598/sec-10k-graphrag/actions/workflows/ci.yml)
[![Nightly Live Evals](https://github.com/<YOUR_USERNAME>/sec-10k-graphrag/actions/workflows/nightly-evals.yml/badge.svg)]
(https://github.com/yash2598/sec-10k-graphrag/actions/workflows/nightly-evals.yml)
![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Parallel_DAG-1C3C3C)
![Neo4j 5](https://img.shields.io/badge/Neo4j-5.26_HNSW_%2B_BM25-008CC1?logo=neo4j&logoColor=white)
![Angular 19](https://img.shields.io/badge/Angular-19_Signals-DD0031?logo=angular&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Multi--Stage-2496ED?logo=docker&logoColor=white)

> **Multi-hop supply-chain contagion & SEC 10-K/20-F risk analysis platform** combining Hybrid Vector +
BM25 Reciprocal Rank Fusion (RRF), defense-in-depth Neo4j Text2Cypher traversal, a parallel LangGraph
workflow, automated DeepEval/G-Eval CI gates, and a Signal-driven Angular dashboard.

---

## 🎯 Problem & Domain Boundary

Standard flat-text RAG breaks on institutional financial risk questions like *"What is the second-order
blast radius if ASML EUV lithography shipments halt?"* because the causal chain (`NVDA / AAPL / AMD → TSMC → ASML`)
spans multiple separate SEC filings—and companies refer to the same supplier under inconsistent names (*"TSMC"*,
*"Taiwan Semiconductor"*, *"Taiwan Semiconductor Manufacturing Company Limited"*).

* **What this system does:** Ingests real public SEC **Form 10-K** (US issuers) and **Form 20-F**
(foreign issuers) via SEC EDGAR, canonicalizes entities by SEC **CIK**, fuses dense semantic + sparse BM25
retrieval with multi-hop Neo4j traversal in parallel, and produces inline-cited executive risk briefs (`[NVDA -
FY2025 Item 1A]`).
* **What this system refuses:** Out-of-scope queries return a deterministic zero-LLM refusal when evidence falls
below the similarity threshold. This tool is for **filings-grounded risk research only**—it does not provide investment
advice or ingest private/non-public documents.

<!-- TODO: Replace with a 15-second GIF or screenshot of your Angular Dashboard + LangGraph Pipeline Stepper -->
<!-- ![Angular Risk Analyst Dashboard Demo](docs/demo.gif) -->

---

## 🏗️ System Architecture

```mermaid
flowchart LR
    UI["Angular 19 Dashboard<br/>(Signals + Pipeline Stepper)"] -->|POST /api/v1/risk/analyze| API["FastAPI + Uvicorn<br/>(Pydantic v2 + Threadpool)"]

    subgraph LG["Parallel LangGraph Diamond (backend/src/ai/graph.py)"]
        direction LR
        START((START)) --> VA["Branch A: HybridRetriever<br/>HNSW Vector + Lucene BM25<br/>+ RRF & Exact-Cosine Fallback"]
        START --> GB["Branch B: GraphTraverserAgent<br/>Structured Text2Cypher<br/>+ 1-Shot Self-Healing Repair"]
        VA --> SYN["RiskSynthesizerAgent<br/>Zero-Evidence Short-Circuit<br/>+ Cited Executive Brief"]
        GB --> SYN
    end

    API --> START
    VA --> DB[("Neo4j 5.26<br/>Read-Only Driver + 5s Timeout<br/>4-Layer Cypher Sanitizer")]
    GB --> DB
    SYN --> API
```

---

## ✨ Key Engineering Highlights

| Capability | Implementation | Why It Matters in Production |
|---|---|---|
| **4-Layer Cypher Security** | `backend/src/ai/tools/neo4j_db.py` | Comment stripping, write/admin keyword blocking, strict `CALL` allowlist, `*1..3` hop cap, `RoutingControl.READ`, PEP 675 `LiteralString`, and 5.0s `Query` timeout. |
| **1-Shot Self-Healing & Graceful Fallback** | `backend/src/ai/agents/traverser.py` | Feeds Neo4j syntax or `CypherSecurityError` messages back to OpenAI once inside the agent; degrades cleanly to vector-only mode (`graph_degraded: true`) with **zero HTTP 500s**. |
| **Anti-Starvation Hybrid RRF** | `backend/src/ai/tools/vector_db.py` | Fuses HNSW cosine + Lucene BM25 via `1 / (60 + rank)`, escapes Lucene special characters, dynamically oversamples `fetch_k`, and falls back to ticker-scoped exact cosine similarity. |
| **Out-of-Scope Defense (Layers 1 & 2)** | `vector_db.py`, `synthesizer.py` | Enforces `min_vector_score = 0.35` in Neo4j and short-circuits synthesis with a deterministic refusal (0 LLM tokens spent) when both branches return empty. |
| **Idempotent SEC EDGAR ETL** | `pipelines/fetch_edgar.py`, `ingest_10k.py` | Auto-handles `10-K` and `20-F`, caches Silver JSON locally, canonicalizes supplier aliases via SEC CIK, and uses multi-label `:Company:Supplier` `MERGE` + `UNWIND`. |
| **Observable Angular UX** | `frontend/src/app/features/pipeline-trace/` | Live **Visual LangGraph Pipeline Stepper** showing parallel branch states (*Healthy*, *1-Shot Self-Healed*, *Degraded*) with click-to-inspect evidence tabs. |

---

## 🧰 Tech Stack

* **AI & Orchestration:** Python 3.12, LangGraph, LangChain Core, OpenAI (`gpt-4o-mini`, `text-embedding-3-small`)
* **Knowledge Graph & Search:** Neo4j 5.26 (+ APOC), Native HNSW Vector Index (`1536` dims, cosine), Lucene BM25
Full-Text Index
* **Data Pipeline:** `edgartools` (SEC EDGAR API), Pydantic v2 Structured Outputs
* **Backend API:** FastAPI, Uvicorn, Pydantic-Settings, structured JSON logging
* **Frontend:** Angular 19+ (Standalone Components, Signals, `HttpClient`), TypeScript, CSS
* **MLOps, Testing & DevOps:** Pytest (39+ deterministic tests), DeepEval + G-Eval (`FaithfulnessMetric`,
`AnswerRelevancyMetric`, custom rubrics), Multi-Stage Non-Root Docker, Docker Compose, GitHub Actions

---

## 🚀 Quickstart

### Prerequisites
* **Docker Desktop** (for Neo4j 5.26 + containerized FastAPI)
* **Python 3.12+** and **Node.js 20+**
* **OpenAI API Key** (required for live ETL embeddings, synthesis, and nightly evals;
**not** required for offline unit tests or `--mode mock`)

### 1. Configure Environment
```bash
cp .env.example .env
# Edit .env with your OPENAI_API_KEY, Neo4j credentials, and SEC_EDGAR_IDENTITY="YourName your@email.com"
```

### 2. Boot Neo4j & FastAPI with Docker Compose
```bash
docker compose up --build -d
docker compose ps   # Wait until sec10k-neo4j and sec10k-backend report (healthy)
```

### 3. Run Offline SEC EDGAR ETL (Preparation Step)
> **Note:** Step 3A fetches live SEC filings and calls OpenAI Structured Outputs (~\$0.02 total) and
caches them to `data/edgar_10k.json`. Step 3B loads Neo4j idempotently (safe to re-run).

```bash
python -m venv .venv
# Activate: .venv\Scripts\activate.bat (Windows CMD) | source .venv/bin/activate (macOS/Linux)
pip install -r backend/requirements.txt -r pipelines/requirements.txt

# 3A. Fetch & cache real 10-K / 20-F filings
python -m pipelines.fetch_edgar --tickers NVDA AAPL AMD TSM ASML

# 3B. Create Neo4j constraints/indexes and ingest graph + embeddings
python -m pipelines.ingest_10k --input data/edgar_10k.json
```

### 4. Launch the Angular Risk Analyst Dashboard
```bash
cd frontend
npm install
npm start
# Open http://localhost:4200 (Swagger API docs available at http://localhost:8000/docs)
```

---

## 📡 API Reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Shallow liveness probe for Docker/Kubernetes (`200 OK`) |
| `GET` | `/ready` | Deep readiness probe verifying Neo4j connectivity (`200` or `503`) |
| `GET` | `/api/v1/companies` | Lists indexed public companies (`ticker`, `name`, `cik`) |
| `POST` | `/api/v1/risk/analyze` | Executes parallel Hybrid RRF + Text2Cypher risk synthesis |

```bash
curl -s -X POST http://localhost:8000/api/v1/risk/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the second-order blast radius if ASML EUV shipments halt?",
    "tickers": ["NVDA", "AMD", "AAPL"],
    "fiscal_year": 2025
  }'
```

---

## 🧪 Testing, Evaluation & CI Quality Gates

Testing is split cleanly between **fast, zero-cost PR CI** and **scheduled nightly live evaluations**:

| Suite | Command | Runs In | API Cost |
|---|---|---|---|
| **Backend Unit & API Tests (26)** | `cd backend && pytest -v` | PR CI (`ci.yml`) | `$0` |
| **ETL & EDGAR Tests (10)** | `pytest pipelines/tests -v` | PR CI (`ci.yml`) | `$0` |
| **Eval Harness & Mock Gate (3+)** | `pytest evals/tests -v && python -m evals.run_evals --mode mock` | PR CI (`ci.yml`) | `$0` |
| **Live GraphRAG Telemetry Evals** | `python -m evals.run_evals --mode live` | Nightly CI (`nightly-evals.yml`) | `~$0.002` |
| **DeepEval + G-Eval 4-Metric Suite** | `deepeval test run evals/deepeval_suite/test_graphrag_deepeval.py -v` | Nightly CI (`nightly-evals.yml`) | `~$0.03` |

### Quality Gate Thresholds
* **Faithfulness:** $\ge 0.85$ (atomic-claim verification against exact serialized 10-K + Neo4j evidence—zero
train/eval skew)
* **Answer Relevancy & Multi-Hop Contagion (G-Eval):** $\ge 0.80$
* **SEC Citation & Fallback Discipline (G-Eval):** $\ge 0.85$
* **Deterministic Entity Recall:** $\ge 0.80$ · **Graph Degradation Rate:** $\le 0.25$

---

## ⚖️ Engineering Trade-offs & Roadmap

* **Why Offline DeepEval Instead of Online LLM Judges?** Running LLM-as-a-Judge synchronously on live traffic
doubles user latency and burns tokens on every query. Live searches rely on 7 sub-5ms deterministic guardrails,
while DeepEval runs strictly on a nightly GitHub Actions schedule.
* **Why Synchronous Neo4j Driver + `run_in_threadpool`?** Neo4j's thread-safe sync driver pairs cleanly with
LangGraph's `ThreadPoolExecutor` for parallel branch execution while keeping FastAPI's async event loop non-blocking.
* **Next Planned Upgrades:**
  * [ ] Interactive **Cytoscape.js** supply-chain contagion graph canvas in Angular
  * [ ] Clickable inline `[TICKER - FY2025 Item 1A]` citation-to-chunk cross-highlighting
  * [ ] Expanding `evals/golden_dataset.json` from 4 to 20+ multi-sector filings (including negative refusal benchmarks)

---

## 📜 License

MIT License — see `LICENSE` for details.
