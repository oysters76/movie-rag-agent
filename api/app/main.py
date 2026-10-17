from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

from app.api.v1.router import api_router
from app.core.config import settings
from app.db.session import engine


def _checkpointer_conninfo() -> str:
    """Convert the asyncpg DATABASE_URL to a psycopg-compatible conninfo."""
    return settings.database_url.replace("postgresql+asyncpg", "postgresql", 1)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    pool = AsyncConnectionPool(
        conninfo=_checkpointer_conninfo(),
        max_size=5,
        open=False,
    )
    await pool.open()

    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()

    from app.agent import graph as graph_module
    graph_module.chat_graph = graph_module.build_graph(checkpointer=checkpointer)

    yield

    await pool.close()
    await engine.dispose()


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(api_router, prefix="/api/v1")
