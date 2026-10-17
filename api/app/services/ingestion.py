from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.models import Document, DocumentChunk
from app.services.chunker import chunk_text
from app.services.embeddings import embed_texts
from app.services.parser import parse_text
from app.services.storage import read_upload


async def ingest_document(document_id: UUID, user_id: UUID) -> None:
    engine = create_async_engine(settings.database_url, pool_pre_ping=True)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as db:
        result = await db.get(Document, document_id)
        if result is None or result.user_id != user_id:
            return

        document = result
        document.status = "processing"
        await db.commit()

        try:
            content = await read_upload(user_id, document_id)
            pages = parse_text(content, document.content_type)

            if not any(p.text.strip() for p in pages):
                raise ValueError("Document contains no extractable text")

            chunks = chunk_text(pages)
            embeddings = await embed_texts([c["content"] for c in chunks])

            for chunk, embedding in zip(chunks, embeddings, strict=False):
                db.add(
                    DocumentChunk(
                        document_id=document.id,
                        user_id=document.user_id,
                        chunk_index=chunk["chunk_index"],
                        content=chunk["content"],
                        token_count=chunk["token_count"],
                        embedding=embedding,
                        metadata_=chunk.get("metadata"),
                    )
                )

            document.status = "ready"
            document.chunk_count = len(chunks)
            await db.commit()

        except Exception as exc:
            await db.rollback()
            document.status = "failed"
            document.error_message = str(exc)[:500]
            await db.commit()
            raise

    await engine.dispose()
