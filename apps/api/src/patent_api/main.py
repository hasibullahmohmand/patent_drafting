"""Patent Asistanı API.

Usage (from the repository root, with apps/api/src on PYTHONPATH):
    python -m uvicorn patent_api.main:app --port 8010
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres import PostgresSaver

from packages.graphs.drafting import build_drafting_graph
from packages.models.embeddings import GemmaEmbedder
from packages.models.llm import get_llm
from patent_api.config import Settings
from patent_api.db.connection import open_pool
from patent_api.repositories.corporate import DatabaseSearch
from patent_api.repositories.projects import ProjectRepository
from patent_api.routes import corporate, projects
from patent_api.services.drafting import DraftingService


def create_app(settings: Settings | None = None, llm=None, embedder=None) -> FastAPI:
    """Tests pass their own model and embedder."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = open_pool(settings.database_url)
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        app.state.model_name = settings.model
        app.state.llm = llm or get_llm(settings.model, confidential=True)  # refuses cloud models
        app.state.checkpointer = checkpointer
        app.state.search = DatabaseSearch(pool, embedder or GemmaEmbedder())
        app.state.projects = ProjectRepository(pool)
        app.state.drafting = DraftingService(
            build_drafting_graph(app.state.llm, app.state.search, checkpointer), app.state.projects)
        yield
        app.state.drafting.close()
        pool.close()

    app = FastAPI(title="Patent Asistanı", lifespan=lifespan)
    app.include_router(projects.router)
    app.include_router(corporate.router)
    return app


app = create_app()
