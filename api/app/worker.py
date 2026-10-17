from uuid import UUID

from arq.connections import RedisSettings

from app.core.config import settings
from app.services.ingestion import ingest_document


async def process_document(ctx: dict, document_id: str, user_id: str) -> None:
    await ingest_document(UUID(document_id), UUID(user_id))


class WorkerSettings:
    functions = [process_document]
    redis_settings = RedisSettings.from_dsn(settings.redis_url)
    max_jobs = 5
    job_timeout = 300
