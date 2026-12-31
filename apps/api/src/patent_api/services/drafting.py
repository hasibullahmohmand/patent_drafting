"""Runs the drafting flow in the background and saves what the expert approves."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from langgraph.types import Command

from packages.graphs.drafting import reopen, validate_plan_answer, checked_definitions
from patent_api.repositories.projects import ProjectRepository
from patent_api.services.figures import add_figure_list, caption_lines

log = logging.getLogger(__name__)
SECTIONS = ("report", "report_unclear", "report_review_note", "plan_warnings", "general_proposal", "general", "plan_decision_reason", "candidates", "dropped", "left_out", "revised_left_out", "elements", "questions", "answers", "revised", "changed",
            "patents", "chosen_patents", "suggestions", "definitions", "plan", "style", "claims", "references",
            "problems", "specification", "text", "claims_review", "specification_review", "claim_resolutions",
            "specification_resolutions", "expert_evidence", "claim_traceability", "specification_approved")


class DraftingService:
    def __init__(self, graph, projects: ProjectRepository, cloud_graph=None):
        self._graph = graph
        self._cloud_graph = cloud_graph  # the same steps and the same saved states, with the cloud model
        self._projects = projects
        self._worker = ThreadPoolExecutor(max_workers=1)  # one local model, so one job at a time
        projects.mark_interrupted()

    @staticmethod
    def _config(project_id: str) -> dict:
        return {"configurable": {"thread_id": project_id}}

    def state(self, project_id: str) -> dict:
        values = self._graph.get_state(self._config(project_id)).values
        return {key: values[key] for key in SECTIONS if key in values}

    def create(self, title: str, text: str, documents: list[str], exclude_patents: list[str],
               report: list[dict] = (), report_documents: list[str] = (), report_review_note: str = "", uses_cloud: bool = False) -> str:
        if uses_cloud and self._cloud_graph is None:
            raise CloudMissing
        project_id = self._projects.create(title, documents, uses_cloud)
        self._submit(project_id, {"title": title, "text": text, "exclude_patents": exclude_patents,
                                  "report": list(report), "report_documents": list(report_documents),
                                  "report_review_note": report_review_note}, "parts")
        return project_id

    def answer(self, project_id: str, step: str, answer, approved_by: str) -> bool:
        """False if the project is not waiting for this answer."""
        project = self._projects.get(project_id)
        if not project or project["status"] != "waiting" or project["step"] != step:
            return False
        thinking = self._projects.seconds_since_update(project_id)
        state = self.state(project_id)
        if step == "plan":
            validate_plan_answer(answer, state)
        elif step == "definitions":
            checked_definitions(answer, state)
        elif step == "claims":
            answer = {**answer, "figure_captions": caption_lines(self._projects.figures(project_id), state.get("elements", []))}
        elif step == "specification":  # the captions come from the drawings page
            answer = {**answer, "sections": add_figure_list({"specification": answer["sections"], "elements": state.get("elements", [])}, self._projects.figures(project_id))["specification"]}
        if not self._projects.start(project_id, ["waiting"], step):
            return False
        self._projects.add_event(project_id, f"expert:{step}", thinking)
        if step == "definitions":
            self._projects.save_definitions(project_id, answer, state["suggestions"], approved_by)
        self._submit(project_id, Command(resume=answer), step)
        return True

    def reopen(self, project_id: str, step: str) -> bool:
        if not self._projects.start(project_id, ["waiting", "done", "error"]):
            return False
        reopen(self._graph, self._config(project_id), step)
        self._submit(project_id, None, step)
        return True

    def retry(self, project_id: str) -> bool:
        """Continue with the step that failed."""
        if not self._projects.start(project_id, ["error"]):
            return False
        started = self._graph.get_state(self._config(project_id)).created_at is not None
        if not started:
            self._projects.finish(project_id, "error", error="Bu proje hiç başlamamış. Yeni proje oluşturun.")
            return True
        self._submit(project_id, None, "retry")
        return True

    def _submit(self, project_id: str, data, name: str) -> None:
        self._worker.submit(self._run, project_id, data, name)

    def _run(self, project_id: str, data, name: str) -> None:
        start = time.time()
        config = self._config(project_id)
        try:
            graph = self._cloud_graph if self._projects.get(project_id)["uses_cloud"] else self._graph
            if graph is None:
                raise CloudMissing
            for progress in graph.stream(data, config, stream_mode="custom"):
                self._projects.set_progress(project_id, progress)
            state = self._graph.get_state(config)
            stops = [stop for task in state.tasks for stop in task.interrupts]
            if name == "claims" or (stops and stops[0].value["step"] == "claims"):
                self._projects.save_claims(project_id, state.values["claims"], state.values["problems"], state.values.get("claims_review", {}))
            if name in ("claims", "specification") and state.values.get("specification"):
                self._projects.save_specification(project_id, state.values["specification"], state.values.get("specification_review", {}),
                                                   state.values.get("specification_approved", False))
            self._projects.add_event(project_id, f"model:{name}", time.time() - start)
            if stops:
                self._projects.finish(project_id, "waiting", stops[0].value["step"])
            else:
                self._projects.finish(project_id, "done", "done")
        except Exception as error:  # the reason is shown to the user, the project can be continued
            log.exception("Project %s stopped", project_id)
            self._projects.add_event(project_id, "error", time.time() - start)
            self._projects.finish(project_id, "error", error=explain(error))

    def close(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)


class CloudMissing(Exception):
    """The project was made for the cloud model, but there is no key for it now."""


def explain(error: Exception) -> str:
    kind = type(error).__name__
    if kind == "CloudMissing":
        return "Bulut modeli kapalı. OPENROUTER_API_KEY .env dosyasında yok."
    if kind in ("APIConnectionError", "APITimeoutError"):
        return "Bulut modeline ulaşılamadı. İnternet bağlantısını kontrol edip yeniden deneyin."
    if kind in ("AuthenticationError", "PermissionDeniedError"):
        return "OpenRouter anahtarı kabul edilmedi. .env dosyasını kontrol edin."
    if kind == "RateLimitError":
        return "Bulut modeli şu an yoğun. Biraz sonra yeniden deneyin."
    if kind == "APIStatusError" and getattr(error, "status_code", 0) == 402:
        return "OpenRouter hesabında bakiye kalmamış."
    if kind in ("ConnectError", "ConnectionError", "ConnectTimeout"):
        return "Yerel modele ulaşılamadı. Ollama açık mı?"
    if kind == "ResponseError":
        return f"Ollama hata verdi: {error}"
    return f"Bu adım tamamlanamadı ({kind}). Yeniden deneyin."
