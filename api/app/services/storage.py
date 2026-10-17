from pathlib import Path
from uuid import UUID

UPLOAD_DIR = Path("/app/uploads")


def upload_path(user_id: UUID, document_id: UUID) -> Path:
    return UPLOAD_DIR / str(user_id) / str(document_id)


async def save_upload(user_id: UUID, document_id: UUID, content: bytes) -> Path:
    path = upload_path(user_id, document_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


async def read_upload(user_id: UUID, document_id: UUID) -> bytes:
    return upload_path(user_id, document_id).read_bytes()


async def delete_upload(user_id: UUID, document_id: UUID) -> None:
    path = upload_path(user_id, document_id)
    path.unlink(missing_ok=True)
