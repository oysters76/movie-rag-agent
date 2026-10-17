"""Layer 1 — unit tests for file storage helpers.

Tests save_upload, read_upload, and delete_upload. Each test monkeypatches
UPLOAD_DIR to pytest's tmp_path so no real filesystem at /app/uploads is
touched.
"""

import uuid

import pytest

from app.services.storage import delete_upload, read_upload, save_upload

pytestmark = pytest.mark.unit

USER_ID = uuid.UUID("aaaaaaaa-0000-0000-0000-000000000001")
DOC_ID = uuid.UUID("bbbbbbbb-0000-0000-0000-000000000001")


class TestStorage:
    async def test_save_creates_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr("app.services.storage.UPLOAD_DIR", tmp_path)
        path = await save_upload(USER_ID, DOC_ID, b"file content")
        assert path.exists()

    async def test_save_returns_correct_path(self, monkeypatch, tmp_path):
        monkeypatch.setattr("app.services.storage.UPLOAD_DIR", tmp_path)
        path = await save_upload(USER_ID, DOC_ID, b"data")
        assert path == tmp_path / str(USER_ID) / str(DOC_ID)

    async def test_read_returns_saved_content(self, monkeypatch, tmp_path):
        monkeypatch.setattr("app.services.storage.UPLOAD_DIR", tmp_path)
        content = b"round-trip content"
        await save_upload(USER_ID, DOC_ID, content)
        assert await read_upload(USER_ID, DOC_ID) == content

    async def test_delete_removes_file(self, monkeypatch, tmp_path):
        monkeypatch.setattr("app.services.storage.UPLOAD_DIR", tmp_path)
        await save_upload(USER_ID, DOC_ID, b"to delete")
        await delete_upload(USER_ID, DOC_ID)
        assert not (tmp_path / str(USER_ID) / str(DOC_ID)).exists()

    async def test_delete_missing_file_no_error(self, monkeypatch, tmp_path):
        monkeypatch.setattr("app.services.storage.UPLOAD_DIR", tmp_path)
        await delete_upload(USER_ID, DOC_ID)

    async def test_save_creates_parent_dirs(self, monkeypatch, tmp_path):
        monkeypatch.setattr("app.services.storage.UPLOAD_DIR", tmp_path)
        new_user = uuid.uuid4()
        new_doc = uuid.uuid4()
        await save_upload(new_user, new_doc, b"nested")
        assert (tmp_path / str(new_user) / str(new_doc)).exists()
