"""Layer 3 — integration tests for auth routes (register / login).

Tests POST /api/v1/auth/register and /api/v1/auth/login using
httpx.AsyncClient against the real FastAPI app with a FakeAsyncSession
so no database is needed.
"""

import pytest

from app.core.security import decode_access_token, hash_password
from app.db.models import User

pytestmark = [pytest.mark.integration, pytest.mark.timeout(10)]


class TestRegister:
    async def test_register_returns_201_with_token(self, async_client, fake_session):
        response = await async_client.post(
            "/api/v1/auth/register",
            json={"email": "new@example.com", "password": "strongpass123"},
        )
        assert response.status_code == 201
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

    async def test_register_duplicate_email_returns_409(self, async_client, fake_session):
        existing = User(
            email="taken@example.com",
            hashed_password=hash_password("irrelevant"),
        )
        fake_session.queue_result(existing)

        response = await async_client.post(
            "/api/v1/auth/register",
            json={"email": "taken@example.com", "password": "strongpass123"},
        )
        assert response.status_code == 409

    async def test_register_invalid_email_returns_422(self, async_client, fake_session):
        response = await async_client.post(
            "/api/v1/auth/register",
            json={"email": "not-an-email", "password": "strongpass123"},
        )
        assert response.status_code == 422

    async def test_register_short_password_returns_422(self, async_client, fake_session):
        response = await async_client.post(
            "/api/v1/auth/register",
            json={"email": "test@example.com", "password": "short"},
        )
        assert response.status_code == 422


class TestLogin:
    async def test_login_valid_credentials(self, async_client, fake_session):
        user = User(
            email="user@example.com",
            hashed_password=hash_password("correctpassword"),
        )
        fake_session.queue_result(user)

        response = await async_client.post(
            "/api/v1/auth/login",
            json={"email": "user@example.com", "password": "correctpassword"},
        )
        assert response.status_code == 200
        data = response.json()
        assert "access_token" in data
        assert data["token_type"] == "bearer"

    async def test_login_wrong_password_returns_401(self, async_client, fake_session):
        user = User(
            email="user@example.com",
            hashed_password=hash_password("rightpassword"),
        )
        fake_session.queue_result(user)

        response = await async_client.post(
            "/api/v1/auth/login",
            json={"email": "user@example.com", "password": "wrongpassword"},
        )
        assert response.status_code == 401

    async def test_login_nonexistent_email_returns_401(self, async_client, fake_session):
        response = await async_client.post(
            "/api/v1/auth/login",
            json={"email": "nobody@example.com", "password": "anypassword1"},
        )
        assert response.status_code == 401

    async def test_login_token_contains_user_id(self, async_client, fake_session):
        user = User(
            email="user@example.com",
            hashed_password=hash_password("mypassword1"),
        )
        fake_session.queue_result(user)

        response = await async_client.post(
            "/api/v1/auth/login",
            json={"email": "user@example.com", "password": "mypassword1"},
        )
        token = response.json()["access_token"]
        decoded_id = decode_access_token(token)
        assert decoded_id == str(user.id)
