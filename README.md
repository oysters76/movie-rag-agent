<h1 align="center">Movie RAG Agent</h1>

<p align="center">
  <strong>A tool-calling movie assistant that only recommends films it can find in its database, and answers questions about your own documents with citations.</strong>
</p>

<p align="center">
  <a href="https://github.com/oysters76/movie-rag-agent/actions/workflows/pr-tests.yml"><img src="https://img.shields.io/github/actions/workflow/status/oysters76/movie-rag-agent/pr-tests.yml?branch=main&style=flat-square&label=tests" alt="Tests"></a>
  <img src="https://img.shields.io/badge/python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12+">
  <img src="https://img.shields.io/badge/LangGraph-agent-1C3C3C?style=flat-square" alt="LangGraph">
  <img src="https://img.shields.io/badge/Postgres-pgvector-4169E1?style=flat-square&logo=postgresql&logoColor=white" alt="Postgres and pgvector">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-yellow?style=flat-square" alt="MIT license"></a>
</p>

Ask for a film and the agent searches a catalogue of 4,803 movies with SQL tools before it answers. A fact checker then compares every title in the reply with what the tools returned, so it can't recommend a film that isn't there. Upload a PDF, text or Markdown file and the same agent can answer questions about it, citing the file, page and chunk each claim came from.

The point of the project is the plumbing around the model: guardrails on the way in and out, retrieval with query rewriting and cross-encoder reranking, background ingestion, conversation memory in Postgres, and a five-layer test suite that keeps the cheap tests on every PR and the paid ones nightly.

Python 3.12, FastAPI, LangGraph, Postgres with pgvector, arq on Redis for ingestion, and a React + Vite frontend. Gemini or OpenAI for the models.

## Architecture

```mermaid
flowchart LR
    WEB[React chat] --> API[FastAPI]
    API --> G[LangGraph agent]
    G --> T[Movie SQL tools]
    G --> R[Document search]
    T --> DB[(Postgres<br/>movies + pgvector)]
    R --> DB
    API -- upload --> Q[Redis / arq]
    Q --> W[Ingestion worker]
    W -- parse, chunk, embed --> DB
    G -. checkpoints .-> DB
    G --> LLM[Gemini / OpenAI]
```

### What happens to a message

```mermaid
flowchart LR
    IN[input_guard] -->|safe, on topic| QP[query_processor]
    IN -->|rejected| END1((end))
    QP --> A[agent]
    A -->|tool calls| TO[tools]
    TO --> RR[reranker]
    RR --> A
    A -->|final answer| FC[fact_checker]
    FC --> END2((end))
```

1. **Input guard.** A small model checks the message for toxicity, then for topic. Anything that isn't about movies or entertainment gets a polite refusal and never reaches the agent.
2. **Query processor.** If the message looks like a question about uploaded documents, the model rewrites it into a few search queries and sub-questions. Otherwise it passes straight through, at no cost.
3. **Agent.** A tool-calling model chooses between keyword search, top-rated search, movie details and document search, and loops until it has an answer.
4. **Reranker.** Retrieved document chunks are rescored with a FlashRank cross-encoder. Chunks below the threshold are dropped, keeping at least one and at most five.
5. **Fact checker.** Every movie title in the answer must appear in a tool result. For document answers, each claim is checked against the chunk it came from and turned into a structured citation. Unsupported claims are flagged in the reply instead of passing silently.

Conversation state is checkpointed in Postgres, so passing the same `thread_id` continues a conversation.

## Document ingestion

`POST /api/v1/documents/upload` takes PDF, plain text or Markdown up to 10 MB, saves the file and queues a job. The arq worker then:

- extracts text page by page, so citations can point at a page;
- splits it into 2,000-character chunks with 200 characters of overlap, recording the page number and nearest heading for each chunk;
- embeds the chunks (`text-embedding-3-small` at 1,536 dimensions by default) and stores them in pgvector behind an HNSW index.

Uploads, listing and deletion need a JWT from `/api/v1/auth/register` or `/api/v1/auth/login`.

## Testing

The tests are split by cost, so the expensive ones never block a PR:

| Layer | Marker | What it covers | Runs |
| --- | --- | --- | --- |
| 1 | `unit` | parsing, chunking, prompts, routing, rate limiting, request validation, tool output | every PR |
| 2 | `db` | the SQL tools against a real pgvector Postgres | every PR |
| 3 | `integration` | the whole graph and the HTTP routes, with scripted fake models | every PR |
| 4 | `e2e` | the whole graph against a real model and database | nightly |
| 5 | `eval` | LLM-as-judge grading of answers against written criteria | nightly |

Layers 1–3 are 103 tests and need no API key. The Layer 5 cases live in [`api/tests/evals/cases.yaml`](api/tests/evals/cases.yaml), one block per case with the input, the criteria the judge checks and a category. They cover recommendations, details, family-friendly requests, off-topic refusals and rating filters.

```sh
cd api
uv run pytest -m "not e2e and not eval"   # Layers 1-3
uv run pytest -m "e2e or eval"            # Layers 4-5, needs a model API key
```

The nightly workflow runs Layers 4–5 when the `GOOGLE_API_KEY` repository secret is set, and skips them otherwise.

## Running it

You need Docker. Copy the example environment file and add a model key:

```sh
cp .env.example .env
# set GOOGLE_API_KEY (or OPENAI_API_KEY and CHAT_MODEL_PROVIDER=openai) and CHAT_MODEL_NAME
docker compose up --build
```

Compose starts Postgres, runs the migrations (which seed the movie catalogue), and starts Redis, the API, the ingestion worker and the web app.

- Web app: <http://localhost:8080>
- API: <http://localhost:8000>, with OpenAPI docs at `/docs`
- Health: `/api/v1/health/live` and `/api/v1/health/ready`

Try it from the command line:

```sh
curl -s http://localhost:8000/api/v1/chat/message \
  -H 'content-type: application/json' \
  -d '{"message":"Recommend a sci-fi film from the 90s"}'
```

To work on the API outside Docker, see `api/.env.example`, then `cd api && uv sync --extra dev && uv run uvicorn app.main:app --reload`.

## Further reading

[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) walks through every layer in detail: the data model and HNSW index, the ingestion pipeline, each graph node, the tools, prompt management and the test strategy.

## Notes

- The movie catalogue is a fixed snapshot. The agent only knows films in `api/seeds/movies.csv`.
- The topic guard is tuned for movies, so a question about an uploaded document that has nothing to do with film can be refused.
- Rate limiting is in-process (20 requests per minute per IP by default), which is fine for one API instance only.
- Prompts are versioned YAML files in `api/app/agent/prompts/`.

MIT licensed. Built by [Risira Nissanka](https://risira.dev).
