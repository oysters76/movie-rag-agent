"""Tool registry. Import all tools here so the graph and tests have one import."""

from app.agent.tools.details import get_movie_details
from app.agent.tools.search import search_movies_by_keyword, search_movies_by_rating

# The single list the agent node binds to.
# Add new tools here — that's the only change needed to give the agent new capabilities.
all_tools = [search_movies_by_keyword, get_movie_details, search_movies_by_rating]
