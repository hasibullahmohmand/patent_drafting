"""Runs the drafting flow in the background and saves what the expert approves."""

import logging
import time
from concurrent.futures import ThreadPoolExecutor

from langgraph.types import Command

from packages.graphs.drafting import reopen
from patent_api.repositories.projects import ProjectRepository

log = logging.getLogger(__name__)
SECTIONS = ("candidates", "dropped", "elements", "suggestions", "definitions", "plan", "style", "claims", "references",
            "problems", "specification", "text")


class DraftingService:
    def __init__(self, graph, projects: ProjectRepository):
        self._graph = graph
        self._projects = projects
        self._worker = ThreadPoolExecutor(max_workers=1)  # one local model, so one job at a time
        projects.mark_interrupted()

    @staticmethod
    def _config(project_id: str) -> dict:
        return {"configurable": {"thread_id": project_id}}

    def state(self, project_id: str) -> dict:
        values = self._graph.get_state(self._config(project_id)).values
        return {key: values[key] for key in SECTIONS if key in values}

    def create(self, title: str, text: str, documents: list[str], exclude_patents: list[str]) -> str:
        project_id = self._projects.create(title, documents)
        self._submit(project_id, {"title": title, "text": text, "exclude_patents": exclude_patents}, "parts")
        return project_id

    def answer(self, project_id: str, step: str, answer, approved_by: str) -> bool:
        """False if the project is not waiting for this answer."""
        thinking = self._projects.seconds_since_update(project_id)
        if not self._projects.start(project_id, ["waiting"], step):
            return False
        self._projects.add_event(project_id, f"expert:{step}", thinking)
        state = self.state(project_id)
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
            for progress in self._graph.stream(data, config, stream_mode="custom"):
                self._projects.set_progress(project_id, progress)
            state = self._graph.get_state(config)
            stops = [stop for task in state.tasks for stop in task.interrupts]
            if name == "claims" or (stops and stops[0].value["step"] == "claims"):
                self._projects.save_claims(project_id, state.values["claims"], state.values["problems"])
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


def explain(error: Exception) -> str:
    kind = type(error).__name__
    if kind in ("ConnectError", "ConnectionError", "ConnectTimeout"):
        return "Yerel modele ulaşılamadı. Ollama açık mı?"
    if kind == "ResponseError":
        return f"Ollama hata verdi: {error}"
    return f"Bu adım tamamlanamadı ({kind}). Yeniden deneyin."
