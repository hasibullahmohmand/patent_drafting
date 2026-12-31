"""Patent Asistanı API.

Usage (from the repository root, with apps/api/src on PYTHONPATH):
    python -m uvicorn patent_api.main:app --port 8010
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres import PostgresSaver

from packages.graphs.drafting import build_drafting_graph
from packages.models.embeddings import get_embedder
from packages.models.llm import get_llm
from patent_api.config import Settings
from patent_api.db.connection import open_pool
from patent_api.repositories.corporate import DatabaseSearch, WithoutMemory
from patent_api.repositories.projects import ProjectRepository
from patent_api.routes import corporate, projects
from patent_api.services.drafting import DraftingService


def create_app(settings: Settings | None = None, llm=None, embedder=None, cloud_llm=None) -> FastAPI:
    """Tests pass their own models and embedder."""
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = open_pool(settings.database_url)
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        app.state.model_name = settings.model
        app.state.llm = llm or get_llm(settings.model, confidential=True)  # refuses cloud models
        app.state.cloud_llm = cloud_llm
        if llm is None and settings.cloud_model and os.getenv("OPENROUTER_API_KEY"):
            app.state.cloud_llm = get_llm(settings.cloud_model, confidential=False)  # see DraftingService.llm_of
        app.state.cloud_model_name = settings.cloud_model.split("/")[-1] if app.state.cloud_llm else ""
        app.state.checkpointer = checkpointer
        app.state.search = DatabaseSearch(pool, embedder or get_embedder(settings.embedding_model))
        app.state.search.check_model()
        app.state.projects = ProjectRepository(pool)
        cloud_graph = None
        if app.state.cloud_llm:
            cloud_graph = build_drafting_graph(app.state.cloud_llm, WithoutMemory(app.state.search), checkpointer, large_model=True)
        app.state.drafting = DraftingService(
            build_drafting_graph(app.state.llm, app.state.search, checkpointer), app.state.projects, cloud_graph)
        yield
        app.state.drafting.close()
        pool.close()

    app = FastAPI(title="Patent Asistanı", lifespan=lifespan)
    app.include_router(projects.router)
    app.include_router(corporate.router)
    return app


app = create_app()
