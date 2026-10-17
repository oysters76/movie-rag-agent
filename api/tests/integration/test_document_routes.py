"""Layer 3 — integration tests for document CRUD routes.

Tests the /api/v1/documents endpoints using httpx.AsyncClient with a
FakeAsyncSession and monkeypatched storage / task-queue dependencies.
Auth is overridden via app.dependency_overrides so every request is
authenticated as the fake_user.
"""

import uuid

import pytest

from app.db.models import Document

pytestmark = [pytest.mark.integration, pytest.mark.timeout(10)]

DOC_ID = uuid.UUID("11111111-2222-3333-4444-555555555555")


def _make_document(user_id: uuid.UUID, **overrides) -> Document:
    defaults = {
        "id": DOC_ID,
        "user_id": user_id,
        "filename": "test.txt",
        "content_type": "text/plain",
        "size_bytes": 42,
        "status": "ready",
        "chunk_count": 3,
        "error_message": None,
    }
    defaults.update(overrides)
    return Document(**defaults)


class _FakeTaskQueue:
    """Records enqueue_job calls without needing Redis."""

    def __init__(self):
        self.jobs: list[tuple] = []

    async def enqueue_job(self, func_name, *args, **kwargs):
        self.jobs.append((func_name, args, kwargs))

    async def aclose(self):
        pass


@pytest.fixture()
def task_queue():
    return _FakeTaskQueue()


@pytest.fixture()
def _patch_documents(monkeypatch, override_auth, fake_session, task_queue):
    """Wire up all mocks needed by the document routes."""

    async def _fake_get_task_queue():
        return task_queue

    monkeypatch.setattr(
        "app.api.v1.routes.documents.get_task_queue", _fake_get_task_queue
    )

    saved_files: dict[tuple, bytes] = {}

    async def _fake_save(user_id, doc_id, content):
        saved_files[(str(user_id), str(doc_id))] = content
        from pathlib import Path
        return Path(f"/fake/{user_id}/{doc_id}")

    async def _fake_delete(user_id, doc_id):
        saved_files.pop((str(user_id), str(doc_id)), None)

    monkeypatch.setattr("app.api.v1.routes.documents.save_upload", _fake_save)
    monkeypatch.setattr("app.api.v1.routes.documents.delete_upload", _fake_delete)

    return saved_files


class TestUploadDocument:
    async def test_upload_text_file_returns_201(
        self, async_client, _patch_documents, fake_session
    ):
        response = await async_client.post(
            "/api/v1/documents/upload",
            files={"file": ("hello.txt", b"hello world", "text/plain")},
        )
        assert response.status_code == 201
        data = response.json()
        assert data["filename"] == "hello.txt"
        assert data["content_type"] == "text/plain"
        assert data["size_bytes"] == 11
        assert data["status"] == "pending"

    async def test_upload_rejects_unsupported_type(
        self, async_client, _patch_documents
    ):
        response = await async_client.post(
            "/api/v1/documents/upload",
            files={"file": ("pic.png", b"\x89PNG", "image/png")},
        )
        assert response.status_code == 415

    async def test_upload_rejects_oversized_file(
        self, async_client, _patch_documents, monkeypatch
    ):
        monkeypatch.setattr("app.api.v1.routes.documents.settings.max_upload_size_mb", 0)
        response = await async_client.post(
            "/api/v1/documents/upload",
            files={"file": ("big.txt", b"x" * 100, "text/plain")},
        )
        assert response.status_code == 413

    async def test_upload_enqueues_processing_job(
        self, async_client, _patch_documents, task_queue
    ):
        await async_client.post(
            "/api/v1/documents/upload",
            files={"file": ("doc.txt", b"content", "text/plain")},
        )
        assert len(task_queue.jobs) == 1
        func_name, args, _ = task_queue.jobs[0]
        assert func_name == "process_document"
        assert len(args) == 2


class TestGetDocument:
    async def test_get_existing_document(
        self, async_client, _patch_documents, fake_session, fake_user
    ):
        doc = _make_document(fake_user.id)
        fake_session.queue_result(doc)

        response = await async_client.get(f"/api/v1/documents/{DOC_ID}")
        assert response.status_code == 200
        assert response.json()["id"] == str(DOC_ID)

    async def test_get_nonexistent_returns_404(
        self, async_client, _patch_documents, fake_session
    ):
        response = await async_client.get(f"/api/v1/documents/{uuid.uuid4()}")
        assert response.status_code == 404


class TestListDocuments:
    async def test_list_returns_documents(
        self, async_client, _patch_documents, fake_session, fake_user
    ):
        doc = _make_document(fake_user.id)
        fake_session.queue_result(doc)
        fake_session.queue_result(1)

        response = await async_client.get("/api/v1/documents")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 1
        assert len(data["documents"]) == 1

    async def test_list_empty_returns_zero(
        self, async_client, _patch_documents, fake_session
    ):
        fake_session.queue_result()
        fake_session.queue_result(0)

        response = await async_client.get("/api/v1/documents")
        assert response.status_code == 200
        data = response.json()
        assert data["documents"] == []
        assert data["total"] == 0


class TestDeleteDocument:
    async def test_delete_returns_204(
        self, async_client, _patch_documents, fake_session, fake_user
    ):
        doc = _make_document(fake_user.id)
        fake_session.queue_result(doc)

        response = await async_client.delete(f"/api/v1/documents/{DOC_ID}")
        assert response.status_code == 204

    async def test_delete_nonexistent_returns_404(
        self, async_client, _patch_documents, fake_session
    ):
        response = await async_client.delete(f"/api/v1/documents/{uuid.uuid4()}")
        assert response.status_code == 404

    async def test_delete_removes_from_storage(
        self, async_client, _patch_documents, fake_session, fake_user
    ):
        doc = _make_document(fake_user.id)
        fake_session.queue_result(doc)
        saved = _patch_documents
        saved[(str(fake_user.id), str(DOC_ID))] = b"file content"

        await async_client.delete(f"/api/v1/documents/{DOC_ID}")
        assert (str(fake_user.id), str(DOC_ID)) not in saved
