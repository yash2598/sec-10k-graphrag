# SEC Risk GraphRAG

[![CI](https://github.com/yash2598/sec-10k-graphrag/actions/workflows/ci.yml/badge.svg)](https://github.com/yash2598/sec-10k-graphrag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-1C3C3C)
![Neo4j](https://img.shields.io/badge/Neo4j-5.x-008CC1?logo=neo4j&logoColor=white)
![Angular](https://img.shields.io/badge/Angular-19-DD0031?logo=angular&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-5.x-3178C6?logo=typescript&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)

**An SEC-filings-grounded financial and supply-chain risk research application.** SEC Form 10-K and Form 20-F excerpts are indexed in Neo4j and combined with supplier-relationship traversal using a LangGraph workflow. The application brings together semantic retrieval, BM25 keyword search, Reciprocal Rank Fusion (RRF), bounded graph traversal, and LLM-based synthesis in an Angular analyst interface.

> This is a research and portfolio project, not an investment-advice product or a production-certified financial decision system. Answers are limited to the filings and graph records ingested into the application.

## What it does

A vector-only RAG system can retrieve relevant passages about one company, but questions about shared suppliers and multi-hop exposure also require entity relationships. This project combines both evidence types:

- **Filing evidence:** dense vector retrieval and sparse BM25 search over indexed 10-K / 20-F excerpts.
- **Graph evidence:** Neo4j traversal of bounded supplier-dependency paths and stored risk factors.
- **Risk synthesis:** combines retrieved passages and graph records into a concise, citation-oriented brief.
- **Observability:** returns citations, graph records, request IDs, Cypher details, and execution telemetry.

Example questions include NVIDIA foundry concentration, supplier dependencies shared by NVIDIA and AMD, or disclosed geopolitical and export-control risks across selected issuers. The system surfaces disclosed relationships; it does not predict market prices or prove that a relationship will cause a particular financial outcome.

## Architecture

A deterministic scope check runs first. In-scope questions fan out to the hybrid filing retriever and the Neo4j graph traverser in parallel. The synthesizer receives both outputs and returns one structured response.

```mermaid
flowchart TD
    UI[Angular Analyst UI] --> API[FastAPI REST API]
    API --> SG[Deterministic Scope Guard]
    SG -->|In scope| D[LangGraph Dispatch]
    SG -->|Out of scope| REFUSE[Deterministic Refusal]
    D --> RET[Hybrid Filing Retriever]
    D --> GRAPH[Neo4j Graph Traverser]
    subgraph HYBRID[Hybrid Filing Retrieval]
        EMBED[Query Embedding] --> VECTOR[Neo4j Vector Search]
        EMBED --> BM25[Neo4j Full-Text / BM25]
        VECTOR --> RRF[Reciprocal Rank Fusion]
        BM25 --> RRF
    end
    RET --> HYBRID
    GRAPH --> DB[(Neo4j Knowledge Graph)]
    RRF --> SYN[Risk Synthesizer]
    DB --> GRAPH
    GRAPH --> SYN
    SYN --> RESULT[Brief + Citations + Graph Records + Telemetry]
    REFUSE --> RESULT
    RESULT --> API
```

### Request flow

1. FastAPI validates the query, selected tickers, and optional fiscal-year filter.
2. A deterministic scope guard screens selected unsupported requests, including personal buy/sell/hold advice, real-time market-price questions, and clearly unrelated questions.
3. The hybrid retriever embeds the query, runs vector and full-text retrieval, and fuses ranked candidates using RRF. It also includes ticker-coverage selection and a scoped exact-vector fallback for requested issuers missing from the initial candidate pool.
4. The graph traverser executes a fixed, parameterized Cypher query with dependency paths bounded to two hops.
5. The synthesizer combines the filing and graph context. If both retrieval branches return no evidence, it returns a no-evidence response without making a synthesis LLM call.
6. The API returns the brief, filing citations, graph records, and telemetry as JSON.

## Engineering highlights

| Capability | Implementation | Why it matters |
|---|---|---|
| Parallel retrieval | LangGraph fans out to the hybrid retriever and graph traverser | Independent evidence sources are gathered concurrently. |
| Hybrid search | Neo4j vector search + full-text/BM25 + RRF | Combines semantic similarity and keyword matching. |
| Candidate coverage | Configurable candidate limits, ticker coverage, exact-vector fallback | Helps retain results for each requested issuer. |
| Optional reranking | FlashRank cross-encoder; disabled by default | Supports a second ranking stage when enabled. |
| Bounded graph query | Fixed, parameterized, read-oriented Cypher with up to two hops | Avoids generating arbitrary Cypher from user prompts. |
| Neo4j query safeguards | Comment removal, write/privileged keyword blocking, procedure allowlist, bounded traversal checks, read routing, query timeout | Reduces risks from unsafe or unbounded database queries. |
| Deterministic scope checks | Pre-retrieval checks for selected out-of-scope query patterns | Avoids retrieval and LLM calls for requests explicitly declined by the application. |
| Incremental ingestion | SHA-256 chunk hashes and changed-chunk embedding updates | Avoids re-embedding unchanged chunks and prunes stale chunks in the processed ticker/year scope. |
| Observability | Stage-level latency logs and response telemetry | Makes retrieval, graph, and synthesis behavior easier to inspect. |

## Data pipeline and graph model

The ETL pipeline fetches SEC filings, extracts relevant sections and structured supplier/risk information, caches the result as JSON, then chunks, embeds, and writes the content to Neo4j.

```mermaid
flowchart LR
    SEC[SEC EDGAR] --> FETCH[Fetch 10-K / 20-F]
    FETCH --> EXTRACT[Extract sections and structured entities]
    EXTRACT --> JSON[Local JSON cache]
    JSON --> CHUNK[Recursive text chunking]
    CHUNK --> HASH[Content hashing]
    HASH --> EMBED[Embed changed chunks]
    EMBED --> NEO[(Neo4j documents, chunks and graph records)]
```

| Graph element | Purpose |
|---|---|
| `Company` | Issuer identity; public issuers use canonical CIK-based records. |
| `Document` | SEC filing metadata, including form and fiscal year. |
| `Chunk` | Searchable filing excerpt with section, embedding, and content hash. |
| `Supplier` | Supplier/dependency entity; public suppliers may also carry the `Company` label. |
| `RiskFactor` | Normalized risk extracted from filing content. |
| `(:Company)-[:FILED]->(:Document)` | Connects an issuer to a filing. |
| `(:Document)-[:HAS_CHUNK]->(:Chunk)` | Connects a filing to its excerpts. |
| `(:Company)-[:DEPENDS_ON]->(:Supplier)` | Stores supplier dependency, fiscal year, and criticality metadata. |
| `(:Company)-[:HAS_RISK]->(:RiskFactor)` | Connects an issuer to its extracted risks. |

The preconfigured public-company registry contains **NVDA, AAPL, AMD, TSM, ASML, and MSFT**. Adding issuers requires extending and validating the canonical entity mapping; fetching an arbitrary ticker alone does not automatically add it to this registry.

The current local filing-selection change uses the filing's reporting period (`period_of_report`) to derive fiscal year rather than treating the filing calendar year as the fiscal year. The fetcher supports US Form 10-K and foreign-issuer Form 20-F filings.

## Tech stack

| Layer | Technologies |
|---|---|
| LLM and embeddings | OpenAI chat model configured by environment settings; `text-embedding-3-small` default embedding model; Pydantic structured outputs for extraction |
| Orchestration | LangGraph, LangChain |
| Retrieval | Neo4j vector and full-text indexes, BM25, Reciprocal Rank Fusion, optional FlashRank |
| Knowledge graph | Neo4j 5.x, parameterized Cypher, read-oriented runtime client |
| Data pipeline | Python 3.12, EdgarTools, Pydantic, RecursiveCharacterTextSplitter |
| Backend | FastAPI, Uvicorn, Pydantic Settings |
| Frontend | Angular 19, TypeScript, Signals, standalone components, RxJS, HttpClient |
| Quality and delivery | Pytest, custom evaluation harness, optional DeepEval G-Eval, Docker, Docker Compose, GitHub Actions |

## Quick start

The development workflow below runs Neo4j in Docker and the API and Angular UI locally.

### Prerequisites

- Python **3.12**
- Node.js **20+** and npm
- Docker Desktop / Docker Engine
- OpenAI API key for extraction, embeddings, and live synthesis
- SEC EDGAR identity string (name and email) for filing downloads

### 1. Clone and configure

```bash
git clone https://github.com/yash2598/sec-10k-graphrag.git
cd sec-10k-graphrag

# Windows CMD
copy .env.example .env

# macOS / Linux
# cp .env.example .env
```

For the local Neo4j container, set these values in `.env` (use the same password for the local database and the development read/write credentials):

```dotenv
NEO4J_URI=bolt://localhost:7687
NEO4J_LOCAL_PASSWORD=your_local_neo4j_password
NEO4J_READ_USER=neo4j
NEO4J_READ_PASSWORD=your_local_neo4j_password
NEO4J_WRITE_USER=neo4j
NEO4J_WRITE_PASSWORD=your_local_neo4j_password
NEO4J_DATABASE=neo4j

OPENAI_API_KEY=your_openai_api_key
SEC_EDGAR_IDENTITY="Your Name your.email@example.com"
```

Keep `.env` private. For deployed environments, use a dedicated least-privilege Neo4j read account for the API instead of reusing an administrator account.

### 2. Start Neo4j

```bash
docker compose up -d neo4j
docker compose ps
```

Neo4j Browser: <http://localhost:7474> · Bolt: `bolt://localhost:7687`

### 3. Create the Python environment

Run from the repository root:

```bash
# Windows CMD
py -3.12 -m venv .venv
.venv\Scripts\activate

# macOS / Linux
# python3.12 -m venv .venv
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r backend/requirements.txt -r pipelines/requirements.txt
```

### 4. Fetch and ingest filings

Fetch the six configured demo issuers:

```bash
python -m pipelines.fetch_edgar --tickers AMD NVDA AAPL MSFT TSM ASML --force --output data/edgar_10k.json
```

`--force` refreshes the selected tickers instead of reusing cached records. Then ingest the JSON cache:

```bash
python -m pipelines.ingest_10k
```

The ingester reads `EDGAR_DATA_PATH` from `.env`; if it is unset, it uses `data/edgar_10k.json` under the repository root. The current `ingest_10k` entry point does **not** accept an `--input` CLI option. Neo4j indexes and constraints are applied during ingestion.

Re-ingestion can reuse embeddings for unchanged chunks through the content-hash delta check. New or changed chunks require embedding calls; costs depend on the filings and chunks that changed.

### 5. Start the API

From the repository root, with the virtual environment active:

```bash
uvicorn src.main:app --app-dir backend --reload --host 127.0.0.1 --port 8000
```

- API: <http://localhost:8000>
- Swagger UI: <http://localhost:8000/docs>
- Liveness: <http://localhost:8000/health>
- Readiness (Neo4j check): <http://localhost:8000/ready>

### 6. Start Angular

Open a second terminal:

```bash
cd frontend
npm ci
npm start
```

Open <http://localhost:4200>. The current frontend API service points to `http://localhost:8000`; update `apiBase` in `frontend/src/app/services/risk-api.service.ts` if the backend runs elsewhere.

## Using the application

1. Wait for the header to show that Neo4j is connected.
2. Select one or more indexed tickers and a fiscal year (or All Years).
3. Enter a question or select a built-in query preset.
4. Run the analysis.
5. Review the Executive Risk Brief, then inspect filing citations, graph records, and Cypher/telemetry tabs.

If graph traversal fails, the API can return a degraded-mode result with available filing evidence and graph diagnostic metadata.

## API reference

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Liveness probe. |
| `GET` | `/ready` | Readiness probe that checks Neo4j connectivity. |
| `GET` | `/api/v1/companies` | Lists indexed companies for the UI ticker selector. |
| `POST` | `/api/v1/risk/analyze` | Runs scope checks, parallel retrieval, and risk synthesis. |

Example request:

```bash
curl -X POST http://localhost:8000/api/v1/risk/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the disclosed supply-chain risks for NVIDIA and AMD?",
    "tickers": ["NVDA", "AMD"],
    "fiscal_year": null
  }'
```

The response contains `synthesis`, `citations`, `graph_records`, `telemetry`, and `request_id`. Citation records include ticker, fiscal year, section, excerpt text, RRF score, and retrieval source labels (`vector` and/or `bm25`). Telemetry includes executed Cypher, graph error/degradation metadata, retrieval counts, and latency.

## Testing and CI

Run from the repository root unless noted:

```bash
# Backend tests
cd backend
pytest -v
cd ..

# ETL and filing tests
pytest pipelines/tests -v

# Evaluation-harness tests
pytest evals/tests -v

# Offline/mock evaluation
python -m evals.run_evals --mode mock
```

The GitHub Actions workflow (`.github/workflows/ci.yml`) runs backend tests, ETL tests, evaluation-harness tests, and the mock evaluation gate, then verifies that the backend Docker image builds. The mock run is a deterministic CI smoke test, not a replacement for live retrieval evaluation.

### Live evaluation

With Neo4j populated and the required OpenAI settings configured:

```bash
python -m evals.run_evals --mode live --skip-triad
```

The report is written to `evals/eval_report.json` by default. The command exits non-zero when configured quality gates fail; that indicates a benchmark gate failure, not necessarily an application startup/runtime failure.

Optional LLM-as-judge evaluation uses DeepEval G-Eval for context relevancy, faithfulness, and answer relevancy. Install its dependencies and omit `--skip-triad`:

```bash
pip install -r evals/requirements.txt
python -m evals.run_evals --mode live
```

LLM-judge evaluation makes additional model calls and is not part of the current pull-request CI workflow.

## Evaluation snapshot

This is a **historical live-evaluation report supplied with the project**, generated on **2026-12-23** with dataset version **2.0.0**. It contains 20 cases: 15 answerable and 5 designated refusal cases.

| Metric | Result |
|---|---:|
| Error cases | 0 |
| Entity recall | **1.0000** |
| Citation recall | **0.8944** |
| Refusal accuracy | **1.0000** (5 refusal cases) |
| Graph degradation rate | **0.0000** |
| Recall@5 | 0.4622 (12 relevance-scored cases) |
| Precision@5 | 0.4667 (12 relevance-scored cases) |
| MRR@5 | 1.0000 |
| NDCG@5 | **0.6413** (quality-gate target: 0.75) |
| P50 / P95 latency | 3,545.61 ms / 5,407.90 ms |
| Maximum latency | 5,621.74 ms |
| Reported cost for 20 queries | $0.005097 / ₹0.4697 |
| Reported cost per 1,000 queries | $0.2548 / ₹23.48 |

**Evaluation gate: not passed.** The only listed failure in this report was `avg_ndcg@5 = 0.6413`, below the required `0.75`. Entity recall, citation recall, refusal accuracy, and graph availability were strong in this benchmark, but the top-five retrieval ranking still needs improvement. MRR@5 of 1.0 means a relevant result appeared first in the scored cases; NDCG evaluates the quality of the wider ranked list and shows remaining ranking issues.

**RAG Triad was not evaluated in this report** (`evaluated_cases: 0`). Context relevancy, faithfulness, answer relevancy, and Triad pass rate are therefore unmeasured—not passed and not zero-scored.

These figures describe one dataset, model configuration, indexed corpus, and evaluation environment. Re-run the live evaluation after material changes before presenting newer performance claims.

## Security, scope, and limitations

- Runtime graph access uses a read-oriented Neo4j client. Keep write credentials limited to the ETL process.
- The Neo4j client removes comments, blocks write/privileged keywords, restricts procedure calls to an allowlist, and checks variable-length traversal bounds. The graph traverser uses a fixed parameterized query rather than LLM-generated Cypher.
- The deterministic scope guard covers selected unsupported request patterns; it is not a complete financial-advice or prompt-injection classifier.
- Supplier and risk extraction is model-assisted and can contain classification errors. Review important relationships against the source filing before relying on them.
- The canonical public-company registry currently covers six demo issuers. Additional issuers need canonical mapping and validation.
- The application does not provide real-time market data or investment advice and should not be the sole basis for investment, credit, procurement, or operational decisions.

### Current improvement priorities

1. Improve top-five retrieval ranking and validate changes against relevance-labelled cases; the supplied NDCG@5 result is below target.
2. Expand the golden evaluation set and relevance labels; this report has 20 cases, with IR metrics available for 12.
3. Run and record the optional RAG Triad evaluation to measure context relevancy, faithfulness, and answer relevancy.
4. Continue validating supplier extraction and expand the canonical issuer registry carefully.

## Repository structure

```text
.
├── backend/
│   ├── src/
│   │   ├── ai/
│   │   │   ├── agents/          # Graph traversal and risk synthesis
│   │   │   ├── prompts/         # LLM prompt templates
│   │   │   ├── tools/           # Neo4j client and hybrid retriever
│   │   │   ├── graph.py         # LangGraph workflow
│   │   │   └── state.py         # Shared workflow state
│   │   ├── api/                 # Request and response schemas
│   │   ├── core/                # Settings, enums and logging
│   │   └── main.py              # FastAPI routes
│   ├── tests/
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/src/app/            # Angular UI, models and API service
├── pipelines/                  # SEC fetch, extraction, ingestion and schema setup
├── evals/                      # Golden set, metrics, runner and evaluation tests
├── .github/workflows/ci.yml     # Pull-request and branch CI
├── docker-compose.yml
├── .env.example
└── README.md
```

## License

No `LICENSE` file is included in the current repository snapshot. Until a license is added, do not assume the code is available for reuse under an open-source license.
