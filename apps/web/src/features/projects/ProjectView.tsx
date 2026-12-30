"use client";

import { useCallback, useEffect, useState } from "react";
import { DraftPanel } from "@/components/DraftPanel";
import { ClaimsStep } from "@/features/claims/ClaimsStep";
import { DefinitionsStep } from "@/features/claims/DefinitionsStep";
import { FinishedStep } from "@/features/claims/FinishedStep";
import { PlanStep } from "@/features/claims/PlanStep";
import { FiguresView } from "@/features/projects/FiguresView";
import { PartsStep } from "@/features/projects/PartsStep";
import { api, message, type Answer } from "@/lib/api";
import type { Project, Step } from "@/lib/types";

const STEPS: { key: Step | "done"; label: string }[] = [
  { key: "parts", label: "Unsurlar" },
  { key: "definitions", label: "Tanımlar" },
  { key: "plan", label: "İstem planı" },
  { key: "claims", label: "İstemler" },
  { key: "done", label: "Tarifname" },
];

const WORKING: Record<string, string> = {
  "": "Metin okunuyor, unsurlar aranıyor",
  parts: "Her unsur için kurumsal kayıtlar aranıyor ve tanımlar yazılıyor",
  definitions: "İstem planı hazırlanıyor",
  plan: "İstemler kuruluyor",
  claims: "Tarifname taslağı yazılıyor",
};

interface Props {
  id: string;
  onChange: () => void;
  onDeleted: () => void;
}

export function ProjectView({ id, onChange, onDeleted }: Props) {
  const [project, setProject] = useState<Project>();
  const [error, setError] = useState("");
  const [showFigures, setShowFigures] = useState(false);

  const load = useCallback(async () => {
    try {
      setProject(await api.project(id));
      setError("");
    } catch (problem) {
      setError(message(problem));
    }
  }, [id]);

  useEffect(() => { void load(); }, [load]);

  const running = project?.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(() => void load(), 1500);
    return () => { clearInterval(timer); onChange(); };
  }, [running, load, onChange]);

  async function act(action: () => Promise<unknown>) {
    setError("");
    try {
      await action();
      await load();
      onChange();
    } catch (problem) {
      setError(message(problem));
    }
  }

  const answer = (value: Answer) => act(() => api.answer(id, value));

  function goBack(step: Step) {
    if (window.confirm("Bu adıma dönerseniz sonraki adımlar yeni kararınıza göre yeniden yazılır. Devam edilsin mi?")) {
      void act(() => api.reopen(id, step));
    }
  }

  async function remove() {
    if (!window.confirm("Proje ve bütün sürümleri kalıcı olarak silinecek. Emin misiniz?")) return;
    try {
      await api.remove(id);
      onDeleted();
    } catch (problem) {
      setError(message(problem));
    }
  }

  if (!project) return <main className="work"><p className="muted">{error || "Yükleniyor…"}</p></main>;

  const { state, status, step, progress } = project;
  const position = STEPS.findIndex((item) => item.key === step);
  const percent = progress.total ? Math.round((100 * (progress.done ?? 0)) / progress.total) : undefined;
  // After going back, the old claims no longer belong to the draft (they stay under "Sürümler").
  const draft = position < 3 ? { ...state, claims: undefined, problems: undefined, specification: undefined }
    : step === "claims" ? { ...state, specification: undefined } : state;
  const formKey = `${step}-${project.updated_at}`; // a new form for every new question

  return (
    <div className={draft.definitions ? "project-layout" : "project-layout single"}>
      <main className="work">
        <header className="project-header">
          <div>
            <h1>{project.title}</h1>
            <p className="small muted">{project.documents.length ? project.documents.join(" · ") : "Metin elle girildi"}</p>
          </div>
          <div className="header-actions">
            {state.elements && (
              <button type="button" className="secondary" aria-pressed={showFigures} onClick={() => setShowFigures(!showFigures)}>
                {showFigures ? "← Adımlara dön" : `Çizimler (${project.figures.length})`}
              </button>
            )}
            <button type="button" className="link danger" disabled={running} onClick={() => void remove()}>Projeyi sil</button>
          </div>
        </header>
        {showFigures && <FiguresView id={id} figures={project.figures} state={state} onChange={(figures) => { setProject({ ...project, figures }); void load(); }} />}
        <div hidden={showFigures}>
        <ol className="steps">
          {STEPS.map((item, index) => {
            const past = index < position;
            return (
              <li key={item.key}>
                <button type="button" className={index === position ? "pill current" : past ? "pill past" : "pill"}
                  aria-current={index === position ? "step" : undefined} disabled={!past || running}
                  title={past ? "Bu adıma dön" : undefined} onClick={() => goBack(item.key as Step)}>
                  {past ? "✓" : index + 1} {item.label}
                </button>
              </li>
            );
          })}
        </ol>

        {error && <p className="problem" role="alert">{error}</p>}
        {status === "running" && (
          <section className="working" aria-live="polite">
            <div className="spinner" aria-hidden />
            <p><strong>{WORKING[step] ?? "Çalışıyor"}…</strong></p>
            {percent !== undefined && (
              <>
                <progress max={100} value={percent} />
                <p className="small muted">{(progress.done ?? 0) + 1} / {progress.total}{progress.name ? ` · ${progress.name}` : ""}</p>
              </>
            )}
            <p className="small muted">Model bu bilgisayarda çalışıyor. Sayfayı kapatsanız da işlem sürer.</p>
          </section>
        )}
        {status === "error" && (
          <section className="card stopped">
            <h2>Bu adım yarıda kaldı</h2>
            <p>{project.error}</p>
            <button type="button" className="primary" onClick={() => void act(() => api.retry(id))}>Kaldığı yerden devam et</button>
          </section>
        )}
        {status === "waiting" && step === "parts" && <PartsStep key={formKey} id={id} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "definitions" && <DefinitionsStep key={formKey} id={id} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "plan" && <PlanStep key={formKey} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "claims" && <ClaimsStep key={formKey} state={state} onAnswer={answer} />}
        {status === "done" && <FinishedStep id={id} state={state} onShared={onChange} />}
        </div>
      </main>
      {draft.definitions && <DraftPanel id={id} state={draft} version={project.updated_at} />}
    </div>
  );
}
