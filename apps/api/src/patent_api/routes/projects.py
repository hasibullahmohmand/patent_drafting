"""HTTP endpoints of the drafting flow."""

from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field, StringConstraints

from packages.agents.claims import Style
from packages.agents.paraphrase import rewrite_definition
from packages.domain.schemas import Claim
from patent_api.services.documents import hide_private_data, read_document
from patent_api.services.drafting import explain
from patent_api.services.export import word_file
from patent_api.services.figures import add_figure_list, clean_image

router = APIRouter(prefix="/api/projects")
MAX_FILE = 30 * 1024 * 1024
WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Step = Literal["parts", "definitions", "plan", "claims"]


class NewProject(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=30, max_length=200_000)]
    documents: list[str] = []
    exclude_patents: list[str] = []  # for trials with a published patent


class Part(BaseModel):
    name: Text
    function: str = ""
    relations: list[str] = []
    evidence: str = ""


class Definition(BaseModel):
    name: Text
    text: Text


class Plan(BaseModel):
    independent: list[str] = Field(min_length=1)
    new: list[str] = []
    style: Style = "characterized"


class PartsAnswer(BaseModel):
    step: Literal["parts"]
    answer: list[Part] = Field(min_length=1)


class DefinitionsAnswer(BaseModel):
    step: Literal["definitions"]
    answer: list[Definition] = Field(min_length=1)


class PlanAnswer(BaseModel):
    step: Literal["plan"]
    answer: Plan


class ClaimsAnswer(BaseModel):
    step: Literal["claims"]
    answer: list[Claim] = Field(min_length=1)


Answer = Annotated[PartsAnswer | DefinitionsAnswer | PlanAnswer | ClaimsAnswer, Field(discriminator="step")]


class RewriteRequest(BaseModel):
    name: Text
    text: Text
    direction: Annotated[str, StringConstraints(max_length=300)] = ""


class Mark(BaseModel):
    name: Text
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)


class FigureUpdate(BaseModel):
    caption: Annotated[str, StringConstraints(strip_whitespace=True, max_length=500)] = ""
    marks: list[Mark] = Field(default=[], max_length=200)


def find(request: Request, project_id: UUID) -> dict:
    project = request.app.state.projects.get(str(project_id))
    if project is None:
        raise HTTPException(404, "Proje bulunamadı.")
    return project


def accepted(ok: bool) -> dict:
    if not ok:
        raise HTTPException(409, "Proje şu anda bu işlemi beklemiyor. Sayfayı yenileyin.")
    return {"status": "running"}


@router.post("/read-file")
def read_file(file: UploadFile) -> dict:
    """Text of a document, so the expert can check and shorten it before the analysis."""
    content = file.file.read(MAX_FILE + 1)
    if len(content) > MAX_FILE:
        raise HTTPException(413, "Dosya 30 MB'tan büyük.")
    try:
        return {"name": file.filename, "text": read_document(file.filename or "", content)}
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.get("")
def list_projects(request: Request) -> list[dict]:
    return request.app.state.projects.newest_first()


@router.post("", status_code=201)
def create_project(request: Request, body: NewProject) -> dict:
    return {"id": request.app.state.drafting.create(
        body.title, hide_private_data(body.text), body.documents, body.exclude_patents)}


@router.get("/{project_id}")
def get_project(request: Request, project_id: UUID) -> dict:
    project = find(request, project_id)
    figures = request.app.state.projects.figures(str(project_id))
    state = add_figure_list(request.app.state.drafting.state(str(project_id)), figures)
    return {**project, "state": state, "figures": figures}


@router.delete("/{project_id}", status_code=204)
def delete_project(request: Request, project_id: UUID) -> None:
    project = find(request, project_id)
    if project["status"] == "running":
        raise HTTPException(409, "Çalışan bir proje silinemez.")
    request.app.state.checkpointer.delete_thread(str(project_id))
    request.app.state.projects.delete(str(project_id))


@router.post("/{project_id}/answer")
def answer(request: Request, project_id: UUID, body: Answer) -> dict:
    """The decision of the expert. The flow goes on in the background."""
    find(request, project_id)
    value = [item.model_dump() for item in body.answer] if isinstance(body.answer, list) else body.answer.model_dump()
    return accepted(request.app.state.drafting.answer(str(project_id), body.step, value, "uzman"))


@router.post("/{project_id}/reopen/{step}")
def reopen(request: Request, project_id: UUID, step: Step) -> dict:
    find(request, project_id)
    needed = {"parts": "candidates", "definitions": "suggestions", "plan": "plan", "claims": "claims"}[step]
    if needed not in request.app.state.drafting.state(str(project_id)):
        raise HTTPException(409, "Proje bu adıma henüz gelmedi.")
    return accepted(request.app.state.drafting.reopen(str(project_id), step))


@router.post("/{project_id}/retry")
def retry(request: Request, project_id: UUID) -> dict:
    find(request, project_id)
    return accepted(request.app.state.drafting.retry(str(project_id)))


@router.post("/{project_id}/rewrite")
def rewrite(request: Request, project_id: UUID, body: RewriteRequest) -> dict:
    find(request, project_id)
    names = [element["name"] for element in request.app.state.drafting.state(str(project_id)).get("elements", [])]
    try:
        result = rewrite_definition(request.app.state.llm, body.name, body.text, names, body.direction)
    except ValueError as error:
        raise HTTPException(502, "Model bu metni yeniden yazamadı.") from error
    except Exception as error:
        raise HTTPException(503, explain(error)) from error
    return {"text": result.text, "warnings": result.warnings, "is_safe": result.is_safe}


@router.get("/{project_id}/history")
def history(request: Request, project_id: UUID) -> dict:
    find(request, project_id)
    return request.app.state.projects.history(str(project_id))


@router.post("/{project_id}/share")
def share(request: Request, project_id: UUID) -> dict:
    """Add the approved definitions to the corporate memory. Other projects can then see them."""
    if find(request, project_id)["status"] != "done":
        raise HTTPException(409, "Önce projeyi tamamlayın.")
    try:
        return {"shared": request.app.state.search.share(str(project_id))}
    except Exception as error:
        raise HTTPException(503, explain(error)) from error


@router.get("/{project_id}/word")
def word(request: Request, project_id: UUID) -> Response:
    project = find(request, project_id)
    state = request.app.state.drafting.state(str(project_id))
    if not state.get("claims"):
        raise HTTPException(409, "Henüz istem yok.")
    figures = request.app.state.projects.figures(str(project_id), with_image=True)
    name = quote(f"{project['title'][:80]} - taslak.docx")
    return Response(word_file(project["title"], state, figures), media_type=WORD,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})


@router.get("/{project_id}/terms")
def terms(request: Request, project_id: UUID) -> list[dict]:
    """Is every name also used in the earlier patents? If not, which more common names are similar?"""
    find(request, project_id)
    parts = request.app.state.drafting.state(str(project_id)).get("candidates", [])
    try:
        return [request.app.state.search.term_status(part["name"], part["function"]) for part in parts]
    except Exception as error:
        raise HTTPException(503, explain(error)) from error


@router.post("/{project_id}/figures", status_code=201)
def add_figure(request: Request, project_id: UUID, file: UploadFile) -> list[dict]:
    find(request, project_id)
    content = file.file.read(MAX_FILE + 1)
    if len(content) > MAX_FILE:
        raise HTTPException(413, "Dosya 30 MB'tan büyük.")
    try:
        request.app.state.projects.add_figure(str(project_id), clean_image(content))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return request.app.state.projects.figures(str(project_id))


@router.get("/{project_id}/figures/{figure_id}")
def figure_image(request: Request, project_id: UUID, figure_id: int) -> Response:
    image = request.app.state.projects.figure_image(str(project_id), figure_id)
    if image is None:
        raise HTTPException(404, "Çizim bulunamadı.")
    return Response(image, media_type="image/png")


@router.put("/{project_id}/figures/{figure_id}")
def update_figure(request: Request, project_id: UUID, figure_id: int, body: FigureUpdate) -> list[dict]:
    marks = [mark.model_dump() for mark in body.marks]
    if not request.app.state.projects.update_figure(str(project_id), figure_id, body.caption, marks):
        raise HTTPException(404, "Çizim bulunamadı.")
    return request.app.state.projects.figures(str(project_id))


@router.delete("/{project_id}/figures/{figure_id}")
def delete_figure(request: Request, project_id: UUID, figure_id: int) -> list[dict]:
    request.app.state.projects.delete_figure(str(project_id), figure_id)
    return request.app.state.projects.figures(str(project_id))
