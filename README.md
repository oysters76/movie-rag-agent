# Monorepo starter

Production-oriented starter for a FastAPI REST API and a separate React web app.

## Repository layout

- `api/` — Python API, PostgreSQL integration and migrations, tests, LangChain,
  LangGraph, and LangChain's PostgreSQL/pgvector integration
- `web/` — React, TypeScript, and Vite frontend
- `compose.yaml` — local PostgreSQL, API, and web services

## Run with Docker Compose

Copy `.env.example` to `.env`, then run:

```sh
docker compose up --build
```

The web app is at <http://localhost:8080>, the API at <http://localhost:8000>,
and the OpenAPI docs at <http://localhost:8000/docs>. Compose uses local
development credentials; replace them and configure secrets through the
deployment environment before deploying.

Health endpoints are available at `/api/v1/health/live` (process liveness) and
`/api/v1/health/ready` (database readiness).

Compose runs database migrations before starting the API. The migration creates
the `movies` table and seeds it from the versioned CSV at
`api/seeds/movies.csv`, so each fresh database gets the same 4,803 movie rows.
For an existing deployment, rebuild the API image with the included seed file
and apply migrations before starting the API:

```sh
docker compose exec api alembic upgrade head
```

The initial migration enables PostgreSQL's `vector` extension. The database
container uses a pgvector-enabled PostgreSQL 16 image. LangChain vector-store
tables can be created through `langchain_postgres.PGVector`. Use the same
database credentials with a `postgresql+psycopg://` connection URL for the
vector store; the API's SQLAlchemy sessions use `postgresql+asyncpg://`.

## Local development

### API

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/):

```sh
cd api
uv sync --extra dev
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
uv run pytest
```

Set `DATABASE_URL` to a running PostgreSQL database before starting the API.
The default URL is intended for the Compose service.

### Web

Requires Node.js 20.19+ or 22.12+:

```sh
cd web
npm install
npm run dev
```

Vite proxies `/api` requests to `http://localhost:8000`. Set
`VITE_API_BASE_URL` when the API is hosted at a different origin.

## Configuration

API configuration is read from environment variables (or `api/.env` for local
development). See [api/.env.example](api/.env.example). The API is versioned
under `/api/v1`; interactive OpenAPI documentation is available at `/docs`.

Run `uv run alembic revision --autogenerate -m "describe change"` from `api/`
to create a migration after adding models, then review the generated migration
before applying it.
