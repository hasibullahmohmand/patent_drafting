"""Information about the corporate table, the memory and the evaluation numbers."""

from fastapi import APIRouter, Request

router = APIRouter(prefix="/api")


@router.get("/status")
def status(request: Request) -> dict:
    return {**request.app.state.search.counts(), "model": request.app.state.model_name,
            "cloud_model": request.app.state.cloud_model_name}


@router.get("/memory")
def memory(request: Request) -> list[dict]:
    return request.app.state.search.memory()


@router.get("/metrics")
def metrics(request: Request) -> dict:
    return request.app.state.projects.metrics()
