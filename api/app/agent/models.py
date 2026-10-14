from functools import lru_cache

from langchain_core.language_models import BaseChatModel

from app.core.config import settings


@lru_cache(maxsize=1)
def get_chat_model() -> BaseChatModel:
    """Primary model — used for the agent reasoning node."""
    return _build_model(settings.chat_model_provider, settings.chat_model_name)


@lru_cache(maxsize=1)
def get_guard_model() -> BaseChatModel:
    """Cheap/fast model — used for input guard, output guard, toxicity check.

    Falls back to the main chat model if no guard model is configured.
    """
    provider = settings.guard_model_provider or settings.chat_model_provider
    name = settings.guard_model_name or settings.chat_model_name
    return _build_model(provider, name)


def _build_model(provider: str, model_name: str) -> BaseChatModel:
    if not model_name.strip():
        raise RuntimeError("Model name must be set")

    if provider == "google":
        if not settings.google_api_key or not settings.google_api_key.get_secret_value().strip():
            raise RuntimeError("GOOGLE_API_KEY is required when using the Google provider")

        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=settings.google_api_key.get_secret_value(),
            temperature=0,
        )

    if provider == "openai":
        if not settings.openai_api_key or not settings.openai_api_key.get_secret_value().strip():
            raise RuntimeError("OPENAI_API_KEY is required when using the OpenAI provider")

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=model_name,
            api_key=settings.openai_api_key.get_secret_value(),
            temperature=0,
        )

    raise RuntimeError(f"Unsupported chat model provider: {provider}")
