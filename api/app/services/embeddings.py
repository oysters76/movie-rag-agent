from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings

from app.core.config import settings


def get_embedding_model():
    if settings.embedding_provider == "openai":
        return OpenAIEmbeddings(
            model=settings.embedding_model_name,
            dimensions=settings.embedding_dimensions,
        )
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model_name,
    )


async def embed_texts(texts: list[str]) -> list[list[float]]:
    model = get_embedding_model()
    return await model.aembed_documents(texts)
