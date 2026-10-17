"""Tool registry. Import all tools here so the graph and tests have one import."""

from app.agent.tools.details import get_movie_details
from app.agent.tools.rag import search_user_documents
from app.agent.tools.search import search_movies_by_keyword, search_movies_by_rating

all_tools = [
    search_movies_by_keyword,
    get_movie_details,
    search_movies_by_rating,
    search_user_documents,
]
