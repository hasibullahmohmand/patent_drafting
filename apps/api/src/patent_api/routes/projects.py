"""HTTP endpoints of the drafting flow."""

import io
from base64 import b64encode
from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request, Response, UploadFile
from PIL import Image
from pydantic import BaseModel, Field, StringConstraints

from packages.agents.claims import Style
from packages.agents.figure_labels import label_meanings, read_labels, with_meanings
from packages.agents.figure_split import can_be_divided
from packages.agents.figure_reader import read_figure
from packages.agents.line_drawing import is_line_drawing, to_line_drawing
from packages.agents.paraphrase import rewrite_definition
from packages.agents.questions import statements
from packages.agents.scan_reader import read_scan
from packages.domain.schemas import Claim
from packages.domain.research import ResearchFeature
from packages.domain.review import EvidenceNote, ReviewResolution, SpecificationSection
from packages.graphs.drafting import own_options, sentences_about
from patent_api.services.company_documents import read_form, read_report
from patent_api.services.documents import hide_private_data, read_document, scanned_pages
from patent_api.services.document_pictures import pictures
from patent_api.services.drafting import CloudMissing, explain
from patent_api.services.export import question_file, read_answers, word_file
from patent_api.services.figures import add_figure_list, as_shown, clean_image, divided

router = APIRouter(prefix="/api/projects")
MAX_FILE = 30 * 1024 * 1024
MAX_ANSWER = 20_000  # a whole question and answer document
WORD = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Step = Literal["parts", "questions", "revision", "patents", "definitions", "plan", "claims", "specification"]


class ReportElement(ResearchFeature):
    pass


class NewProject(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=300)]
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=30, max_length=200_000)]
    documents: list[str] = []
    exclude_patents: list[str] = []  # for trials with a published patent
    report: list[ReportElement] = Field(default=[], max_length=50)
    report_documents: list[Annotated[str, StringConstraints(max_length=30)]] = Field(default=[], max_length=30)
    report_review_note: str = Field(default="", max_length=1000)
    uses_cloud: bool = False  # only if the expert says that the invention is invented or published


class Part(BaseModel):
    name: Text
    function: str = ""
    relations: list[str] = []
    evidence: str = ""
    role: Literal["", "known", "new", "dependent"] = ""
    report_numbers: list[int] = Field(default_factory=list, max_length=50)
    text_name: str = Field(default="", max_length=200)  # name in the document, if the patent uses another one


class InventorAnswer(BaseModel):
    part: str = ""
    kind: Literal["function", "place", "general"] = "general"
    question: Text
    answer: Annotated[str, StringConstraints(strip_whitespace=True, max_length=MAX_ANSWER)] = ""


class Definition(BaseModel):
    name: Text
    text: Text
    source_ids: list[str] = Field(default_factory=list, max_length=20)


class GeneralName(BaseModel):
    """A common name in claim 1 for parts that replace each other."""

    name: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=2000)
    members: list[str] = Field(min_length=2, max_length=50)


class Plan(BaseModel):
    independent: list[str] = []  # can be empty if the common name is the only part
    general: GeneralName | None = None
    new: list[str] = []
    style: Style = "characterized"
    decision_reason: str = Field(default="", max_length=2000)


class PartsAnswer(BaseModel):
    step: Literal["parts"]
    answer: list[Part] = Field(min_length=1)


class QuestionsAnswer(BaseModel):
    step: Literal["questions"]
    answer: list[InventorAnswer]  # may be empty: the inventor cannot always be asked


class RevisionAnswer(BaseModel):
    step: Literal["revision"]
    answer: list[Part] = Field(min_length=1)


class PatentChoice(BaseModel):
    chosen: list[Annotated[str, StringConstraints(max_length=100)]] = Field(max_length=10)  # empty: search in all patents
    itself: list[Annotated[str, StringConstraints(max_length=100)]] = Field(default_factory=list, max_length=10)  # this invention, already published


class PatentsAnswer(BaseModel):
    step: Literal["patents"]
    answer: PatentChoice


class DefinitionsAnswer(BaseModel):
    step: Literal["definitions"]
    answer: list[Definition] = Field(min_length=1)


class PlanAnswer(BaseModel):
    step: Literal["plan"]
    answer: Plan


class ClaimsAnswer(BaseModel):
    step: Literal["claims"]
    answer: list[Claim] = Field(min_length=1)
    resolutions: list[ReviewResolution] = Field(default_factory=list, max_length=100)
    evidence: list[EvidenceNote] = Field(default_factory=list, max_length=50)


class SpecificationAnswer(BaseModel):
    step: Literal["specification"]
    answer: list[SpecificationSection] = Field(min_length=1, max_length=20)
    resolutions: list[ReviewResolution] = Field(default_factory=list, max_length=100)
    evidence: list[EvidenceNote] = Field(default_factory=list, max_length=50)


Answer = Annotated[PartsAnswer | QuestionsAnswer | RevisionAnswer | PatentsAnswer | DefinitionsAnswer | PlanAnswer | ClaimsAnswer | SpecificationAnswer, Field(discriminator="step")]


class ScannedText(BaseModel):
    name: str = Field(max_length=300)
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200_000)]


class SuggestRequest(BaseModel):
    name: str = Field(min_length=1, max_length=200)


class RewriteRequest(BaseModel):
    name: Text
    text: Text
    direction: Annotated[str, StringConstraints(max_length=300)] = ""


class Mark(BaseModel):
    name: Text
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    suggested: bool = False  # proposed by the model, not accepted yet


class LineDrawing(BaseModel):
    detail: int = Field(ge=0, le=3)


class LabelChoice(BaseModel):
    text: str = Field(max_length=300)
    name: str = Field(default="", max_length=300)  # empty: paint the label over
    keep: bool = False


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


def editable_figures(request: Request, project_id: UUID) -> None:
    project = find(request, project_id)
    if project["status"] == "running" and project["step"] in ("specification", "done"):
        raise HTTPException(409, "Son denetim sırasında çizimleri değiştirmeyin; işlemin tamamlanmasını bekleyin.")


def llm_of(request: Request, project: dict):
    """The model on this computer, unless the expert allowed the cloud model for this project."""
    if not project["uses_cloud"]:
        return request.app.state.llm
    if request.app.state.cloud_llm is None:
        raise HTTPException(409, explain(CloudMissing()))
    return request.app.state.cloud_llm


def small_enough(file: UploadFile) -> bytes:
    content = file.file.read(MAX_FILE + 1)
    if len(content) > MAX_FILE:
        raise HTTPException(413, "Dosya 30 MB'tan büyük.")
    return content


def understood(name: str, text: str) -> dict:
    """Only the parts about the invention, if the text is one of the two company templates."""
    form, report = read_form(text), read_report(text)
    if form is not None and not form:
        raise HTTPException(422, "Formdaki buluş bölümleri boş görünüyor.")
    return {"name": name, "text": form or (report and report["text"]) or text, "report": report,
            "kind": "form" if form is not None else "report" if report else "", "pictures": [], "scanned_pages": 0}


@router.post("/read-file")
def read_file(file: UploadFile, answers: bool = False) -> dict:
    """Text of a document, so the expert can check and shorten it before the analysis."""
    name, content = file.filename or "", small_enough(file)
    if pages := scanned_pages(name, content):
        return {"name": name, "text": "", "report": None, "kind": "scan", "pictures": [], "scanned_pages": len(pages)}
    try:
        text = read_document(name, content)
        read = understood(name, statements(text) or text if answers else text)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return {**read, "pictures": [{**p, "image": b64encode(p["image"]).decode()} for p in pictures(name, content)]}


@router.post("/read-scan")
def read_scanned_page(request: Request, file: UploadFile, page: int) -> dict:
    """One page at a time, because the local model needs a while for each."""
    pages = scanned_pages(file.filename or "", small_enough(file))
    if not 0 <= page < len(pages):
        raise HTTPException(404, "Bu sayfa yok.")
    try:
        return {"text": hide_private_data(read_scan(request.app.state.llm, pages[page]))}
    except Exception as error:
        raise HTTPException(503, explain(error)) from error


@router.post("/read-text")
def read_text(body: ScannedText) -> dict:
    """The text of all scanned pages: take only the parts about the invention."""
    return understood(body.name, hide_private_data(body.text))


@router.get("")
def list_projects(request: Request) -> list[dict]:
    return request.app.state.projects.newest_first()


@router.post("", status_code=201)
def create_project(request: Request, body: NewProject) -> dict:
    try:
        return {"id": request.app.state.drafting.create(
            body.title, hide_private_data(body.text), body.documents, body.exclude_patents,
            [item.model_dump() for item in body.report], body.report_documents, body.report_review_note, body.uses_cloud)}
    except CloudMissing as error:
        raise HTTPException(409, explain(error)) from error


@router.get("/{project_id}")
def get_project(request: Request, project_id: UUID) -> dict:
    project = find(request, project_id)
    figures = request.app.state.projects.figures(str(project_id))
    state = request.app.state.drafting.state(str(project_id))
    return {**project, "state": add_figure_list(state, figures), "figures": figures}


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
    value = [item if isinstance(item, str) else item.model_dump() for item in body.answer] if isinstance(body.answer, list) else body.answer.model_dump()
    if body.step == "questions":
        value = [{**item, "answer": hide_private_data(item["answer"])} for item in value]
    elif body.step in ("claims", "specification"):
        value = {"claims" if body.step == "claims" else "sections": value,
                 "resolutions": [{key: hide_private_data(text) for key, text in item.model_dump().items()} for item in body.resolutions],
                 "evidence": [{**item.model_dump(), "text": hide_private_data(item.text), "source": hide_private_data(item.source)} for item in body.evidence]}
    try:
        return accepted(request.app.state.drafting.answer(str(project_id), body.step, value, "uzman"))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@router.post("/{project_id}/reopen/{step}")
def reopen(request: Request, project_id: UUID, step: Step) -> dict:
    find(request, project_id)
    needed = {"parts": "candidates", "questions": "questions", "revision": "changed", "patents": "patents", "definitions": "suggestions", "plan": "plan", "claims": "claims", "specification": "specification"}[step]
    value = request.app.state.drafting.state(str(project_id)).get(needed)
    if value is None or (step == "revision" and not value):  # without answers there was nothing to correct
        raise HTTPException(409, "Proje bu adıma henüz gelmedi.")
    return accepted(request.app.state.drafting.reopen(str(project_id), step))


@router.post("/{project_id}/retry")
def retry(request: Request, project_id: UUID) -> dict:
    find(request, project_id)
    return accepted(request.app.state.drafting.retry(str(project_id)))


@router.post("/{project_id}/rewrite")
def rewrite(request: Request, project_id: UUID, body: RewriteRequest) -> dict:
    project = find(request, project_id)
    names = [element["name"] for element in request.app.state.drafting.state(str(project_id)).get("elements", [])]
    try:
        result = rewrite_definition(llm_of(request, project), body.name, body.text, names, body.direction)
    except ValueError as error:
        raise HTTPException(502, "Model bu metni yeniden yazamadı.") from error
    except Exception as error:
        raise HTTPException(503, explain(error)) from error
    return {"text": result.text, "warnings": result.warnings, "is_safe": result.is_safe}


@router.post("/{project_id}/suggest")
def suggest(request: Request, project_id: UUID, body: SuggestRequest) -> dict:
    """Three definitions written for this invention, if the corporate records do not fit."""
    project = find(request, project_id)
    state = request.app.state.drafting.state(str(project_id))
    element = next((e for e in state.get("elements", []) if e["name"] == body.name), None)
    if element is None:
        raise HTTPException(404, "Bu unsur projede yok.")
    try:
        options, problems = own_options(llm_of(request, project), element, project["title"], state["text"], state["elements"])
    except ValueError as error:
        raise HTTPException(502, "Model bu unsur için öneri yazamadı.") from error
    except Exception as error:
        raise HTTPException(503, explain(error)) from error
    return {"options": options, "problems": problems}


@router.get("/{project_id}/history")
def history(request: Request, project_id: UUID) -> dict:
    find(request, project_id)
    return request.app.state.projects.history(str(project_id))


@router.post("/{project_id}/share")
def share(request: Request, project_id: UUID) -> dict:
    """Add the approved definitions to the corporate memory. Other projects can then see them."""
    if find(request, project_id)["status"] != "done" or not request.app.state.drafting.state(str(project_id)).get("specification_approved"):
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
    if project["status"] == "running" or project["step"] not in ("claims", "specification", "done"):
        raise HTTPException(409, "Geçerli istem taslağının hazırlanmasını bekleyin.")
    if project["status"] == "done" and not state.get("specification_approved"):
        raise HTTPException(409, "Bu eski taslağı dışa aktarmadan önce istem ve tarifname denetimini yeniden tamamlayın.")
    figures = request.app.state.projects.figures(str(project_id), with_image=True)
    if project["step"] == "claims":
        state = {**state, "specification": [], "specification_approved": False}
    name = quote(f"{project['title'][:80]} - taslak.docx")
    return Response(word_file(project["title"], state, figures), media_type=WORD,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})


@router.get("/{project_id}/terms")
def terms(request: Request, project_id: UUID) -> list[dict]:
    """Is every name also used in the earlier patents? If not, which more common names are similar?"""
    project = find(request, project_id)
    state = request.app.state.drafting.state(str(project_id))
    parts = (state.get("revised") if project["step"] == "revision" else None) or state.get("candidates", [])
    try:
        return [request.app.state.search.term_status(part["name"], part["function"]) for part in parts]
    except Exception as error:
        raise HTTPException(503, explain(error)) from error


@router.post("/{project_id}/figures", status_code=201)
def add_figure(request: Request, project_id: UUID, file: UploadFile) -> list[dict]:
    editable_figures(request, project_id)
    content = file.file.read(MAX_FILE + 1)
    if len(content) > MAX_FILE:
        raise HTTPException(413, "Dosya 30 MB'tan büyük.")
    try:
        picture = clean_image(content)
        request.app.state.projects.add_figure(str(project_id), picture, is_line_drawing(picture))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    return request.app.state.projects.figures(str(project_id))


@router.get("/{project_id}/figures/{figure_id}")
def figure_image(request: Request, project_id: UUID, figure_id: int) -> Response:
    image = request.app.state.projects.figure_image(str(project_id), figure_id)
    if image is None:
        raise HTTPException(404, "Çizim bulunamadı.")
    figure = next(f for f in request.app.state.projects.figures(str(project_id)) if f["id"] == figure_id)
    if figure["labels"] is not None:
        image = as_shown(image, figure["labels"], request.app.state.drafting.state(str(project_id)).get("references", {}))
    return Response(image, media_type="image/png")


@router.post("/{project_id}/figures/prepare")
def prepare_figures(request: Request, project_id: UUID) -> list[dict]:
    """Black lines instead of colours, and a proposal for every old numeral and word in the pictures."""
    editable_figures(request, project_id)
    project = find(request, project_id)
    projects = request.app.state.projects
    state = request.app.state.drafting.state(str(project_id))
    if not state.get("references"):
        raise HTTPException(409, "Numaralar istemlerden gelir. Önce istemleri onaylayın.")
    figures = projects.figures(str(project_id))
    # What was decided for a label stays, so the expert does not have to correct it again.
    decided = {}
    for label in sorted((label for f in figures for label in f["labels"] or []), key=lambda label: bool(label["name"] or label["keep"])):
        if label["keep"] or not label["name"] or label["name"] in state["references"].values():
            decided[label["text"]] = label
    figures = [f for f in figures if f["part_of"] is None]  # a divided picture is read again as a whole
    originals = {f["id"]: projects.whole_picture(str(project_id), f["id"]) for f in figures}
    try:
        labels = {f["id"]: read_labels(originals[f["id"]]) for f in figures}
        texts = sorted({label["text"] for found in labels.values() for label in found if not label["text_new"] and label["text"] not in decided})
        parts = {e["name"]: e["function"] for e in state["elements"] if e["name"] in state["references"].values()}
        shown = [(f["number"], f["caption"], originals[f["id"]]) for f in figures if labels[f["id"]]]
        meanings = label_meanings(llm_of(request, project), shown, texts, parts) if texts else {}
        meanings |= {text: label["name"] for text, label in decided.items()}
    except HTTPException:
        raise
    except ImportError as error:
        raise HTTPException(503, "Resimdeki yazıları okuyan paket kurulu değil. Komut: .venv\\Scripts\\python.exe -m pip install rapidocr-onnxruntime") from error
    except Exception as error:
        raise HTTPException(503, explain(error)) from error
    for figure in figures:
        found = [{**label, "keep": bool(decided.get(label["text"], {}).get("keep"))} for label in with_meanings(labels[figure["id"]], meanings)]
        if can_be_divided(Image.open(io.BytesIO(originals[figure["id"]]))):
            projects.divide_figure(str(project_id), figure["id"], originals[figure["id"]], divided(originals[figure["id"]], found, figure["caption"]))
            continue
        projects.set_labels(str(project_id), figure["id"], found)
        if figure["detail"] == 0:
            projects.set_line_drawing(str(project_id), figure["id"], to_line_drawing(originals[figure["id"]]), 2)
    return projects.figures(str(project_id))


@router.put("/{project_id}/figures/labels")
def choose_label(request: Request, project_id: UUID, body: LabelChoice) -> list[dict]:
    """The expert corrects one label. The same text means the same part in every picture."""
    editable_figures(request, project_id)
    if body.name and body.name not in request.app.state.drafting.state(str(project_id)).get("references", {}).values():
        raise HTTPException(422, "Bu unsur istemlerde yok.")
    projects = request.app.state.projects
    for figure in projects.figures(str(project_id)):
        if any(label["text"] == body.text for label in figure["labels"] or []):
            projects.set_labels(str(project_id), figure["id"], [
                {**label, "name": body.name, "keep": body.keep} if label["text"] == body.text else label for label in figure["labels"]])
    return projects.figures(str(project_id))


@router.put("/{project_id}/figures/{figure_id}")
def update_figure(request: Request, project_id: UUID, figure_id: int, body: FigureUpdate) -> list[dict]:
    editable_figures(request, project_id)
    marks = [mark.model_dump() for mark in body.marks]
    if not request.app.state.projects.update_figure(str(project_id), figure_id, body.caption, marks):
        raise HTTPException(404, "Çizim bulunamadı.")
    return request.app.state.projects.figures(str(project_id))


@router.post("/{project_id}/figures/{figure_id}/lines")
def line_drawing(request: Request, project_id: UUID, figure_id: int, body: LineDrawing) -> list[dict]:
    """Make a black line drawing from the picture of the inventor, or go back to the picture (detail 0)."""
    editable_figures(request, project_id)
    projects = request.app.state.projects
    original = projects.original_picture(str(project_id), figure_id)
    if original is None:
        raise HTTPException(404, "Çizim bulunamadı.")
    image = to_line_drawing(original, body.detail) if body.detail else original
    projects.set_line_drawing(str(project_id), figure_id, image, body.detail)
    return projects.figures(str(project_id))


@router.post("/{project_id}/figures/{figure_id}/read")
def suggest_marks(request: Request, project_id: UUID, figure_id: int) -> list[dict]:
    """The model proposes places for the parts that are not marked yet. Accepted marks stay."""
    editable_figures(request, project_id)
    project = find(request, project_id)
    projects = request.app.state.projects
    figure = next((f for f in projects.figures(str(project_id)) if f["id"] == figure_id), None)
    if figure is None:
        raise HTTPException(404, "Çizim bulunamadı.")
    accepted_marks = [mark for mark in figure["marks"] if not mark.get("suggested")]
    done = {mark["name"] for mark in accepted_marks}
    state = request.app.state.drafting.state(str(project_id))
    parts = {e["name"]: " ".join(dict.fromkeys([e["function"], *sentences_about(e["name"], state["text"])]))
             for e in state.get("elements", []) if e["name"] not in done}
    if not parts:
        raise HTTPException(409, "İşaretlenecek unsur kalmadı.")
    try:
        marks = read_figure(llm_of(request, project), projects.original_picture(str(project_id), figure_id), parts)
    except Exception as error:
        raise HTTPException(503, explain(error)) from error
    projects.update_figure(str(project_id), figure_id, figure["caption"], [*accepted_marks, *marks])
    return projects.figures(str(project_id))


@router.delete("/{project_id}/figures/{figure_id}")
def delete_figure(request: Request, project_id: UUID, figure_id: int) -> list[dict]:
    editable_figures(request, project_id)
    request.app.state.projects.delete_figure(str(project_id), figure_id)
    return request.app.state.projects.figures(str(project_id))


@router.get("/{project_id}/questions/word")
def questions_word(request: Request, project_id: UUID) -> Response:
    project = find(request, project_id)
    questions = request.app.state.drafting.state(str(project_id)).get("questions", [])
    if not questions:
        raise HTTPException(409, "Bu proje için soru yok.")
    name = quote(f"{project['title'][:80]} - sorular.docx")
    return Response(question_file(project["title"], questions), media_type=WORD,
                    headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})


@router.post("/{project_id}/questions/word")
def upload_answers(request: Request, project_id: UUID, file: UploadFile) -> dict:
    """Read a filled question file of the program, or any other document with questions and answers.

    The expert checks the text before it is used.
    """
    find(request, project_id)
    name, content = file.filename or "", small_enough(file)
    questions = request.app.state.drafting.state(str(project_id)).get("questions", [])
    try:
        answers = read_answers(content, questions) if name.lower().endswith(".docx") else []
        said = "" if answers else hide_private_data(statements(read_document(name, content)))
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    if not answers and not said:
        raise HTTPException(422, "Bu dosyada soruların dışında bir bilgi bulamadım.")
    return {"answers": [{**item, "answer": hide_private_data(item["answer"])} for item in answers], "said": said[:MAX_ANSWER]}
