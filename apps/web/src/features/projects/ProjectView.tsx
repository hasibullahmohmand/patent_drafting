"use client";

import { useCallback, useEffect, useState } from "react";
import { DraftPanel } from "@/components/DraftPanel";
import { ClaimsStep } from "@/features/claims/ClaimsStep";
import { DefinitionsStep } from "@/features/claims/DefinitionsStep";
import { FinishedStep } from "@/features/claims/FinishedStep";
import { SpecificationStep } from "@/features/claims/SpecificationStep";
import { PlanStep } from "@/features/claims/PlanStep";
import { figureVersion } from "@/lib/figures";
import { FiguresView } from "@/features/projects/FiguresView";
import { PartsStep } from "@/features/projects/PartsStep";
import { PatentsStep } from "@/features/projects/PatentsStep";
import { QuestionsStep } from "@/features/projects/QuestionsStep";
import { api, message, type Answer } from "@/lib/api";
import type { Project, Step } from "@/lib/types";

const STEPS: { key: Step | "done"; label: string }[] = [
  { key: "parts", label: "Unsurlar" },
  { key: "questions", label: "Ek sorular" },
  { key: "revision", label: "Düzeltme" },
  { key: "patents", label: "Benzer patentler" },
  { key: "definitions", label: "Tanımlar" },
  { key: "plan", label: "İstem planı" },
  { key: "claims", label: "İstemler" },
  { key: "specification", label: "Tarifname" },
  { key: "done", label: "Tamamlandı" },
];

const WORKING: Record<string, string> = {
  "": "Metin okunuyor, unsurlar aranıyor",
  parts: "Eksik bilgiler aranıyor, buluşçuya sorulacak sorular yazılıyor",
  questions: "Cevaplar işleniyor, benzer patentler aranıyor",
  revision: "Benzer patentler aranıyor",
  patents: "Her unsur için kurumsal kayıtlar aranıyor ve tanımlar hazırlanıyor",
  definitions: "İstem planı hazırlanıyor",
  plan: "İstemler kuruluyor",
  claims: "İstemler denetleniyor ve uygun bulunursa tarifname yazılıyor",
  specification: "Tarifname ve istem uyumu denetleniyor",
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
  const draft = position < STEPS.findIndex((item) => item.key === "claims") ? { ...state, claims: undefined, problems: undefined, specification: undefined }
    : step === "claims" ? { ...state, specification: undefined } : state;
  const formKey = `${step}-${project.updated_at}`; // a new form for every new question

  return (
    <div className={draft.definitions ? "project-layout" : "project-layout single"}>
      <main className="work">
        <header className="project-header">
          <div>
            <h1>{project.title}</h1>
            <p className="small muted">{project.documents.length ? project.documents.join(" · ") : "Metin elle girildi"}{project.uses_cloud && <> <span className="badge warn">Bulut modeli kullanılıyor</span></>}</p>
          </div>
          <div className="header-actions">
            {(state.elements || project.figures.length > 0) && (
              <button type="button" className="secondary" aria-pressed={showFigures} onClick={() => setShowFigures(!showFigures)}>
                {showFigures ? "← Adımlara dön" : `Çizimler (${project.figures.length})`}
              </button>
            )}
            <button type="button" className="link danger" disabled={running} onClick={() => void remove()}>Projeyi sil</button>
          </div>
        </header>
        {showFigures && <FiguresView id={id} usesCloud={project.uses_cloud} figures={project.figures} state={state} onChange={(figures) => { setProject({ ...project, figures }); void load(); }} />}
        <div hidden={showFigures}>
        <ol className="steps">
          {STEPS.map((item, index) => {
            const past = index < position;
            // Older projects have no questions, and without answers there is no correction.
            const skipped = (item.key === "questions" && !state.questions) || (item.key === "revision" && !state.changed?.length) || (item.key === "patents" && !state.patents?.length);
            return (
              <li key={item.key}>
                <button type="button" className={index === position ? "pill current" : past && !skipped ? "pill past" : "pill"}
                  aria-current={index === position ? "step" : undefined} disabled={!past || skipped || running}
                  title={skipped && past ? "Bu adım atlandı" : past ? "Bu adıma dön" : undefined} onClick={() => goBack(item.key as Step)}>
                  {past ? (skipped ? "–" : "✓") : index + 1} {item.label}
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
            <p className="small muted">{project.uses_cloud ? "İnternetteki model çalışıyor." : "Model bu bilgisayarda çalışıyor."} Sayfayı kapatsanız da işlem sürer.</p>
          </section>
        )}
        {status === "error" && (
          <section className="card stopped">
            <h2>Bu adım yarıda kaldı</h2>
            <p>{project.error}</p>
            <button type="button" className="primary" onClick={() => void act(() => api.retry(id))}>Kaldığı yerden devam et</button>
          </section>
        )}
        {status === "waiting" && ["parts", "questions", "revision"].includes(step) && project.figures.length > 0 && (
          <div className="thumbs wide-thumbs">
            {project.figures.map((figure) => (
              <a key={figure.id} href={api.figureUrl(id, figure.id, figureVersion(figure, state.references))} target="_blank" rel="noreferrer" title={`Şekil ${figure.number}, büyütmek için tıklayın`}>
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={api.figureUrl(id, figure.id, figureVersion(figure, state.references))} alt={figure.caption || `Şekil ${figure.number}`} />
              </a>
            ))}
          </div>
        )}
        {status === "waiting" && step === "parts" && <PartsStep key={formKey} id={id} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "questions" && <QuestionsStep key={formKey} id={id} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "revision" && <PartsStep key={formKey} id={id} state={state} revision onAnswer={answer} />}
        {status === "waiting" && step === "patents" && <PatentsStep key={formKey} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "definitions" && <DefinitionsStep key={formKey} id={id} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "plan" && <PlanStep key={formKey} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "claims" && <ClaimsStep key={formKey} state={state} onAnswer={answer} />}
        {status === "waiting" && step === "specification" && <SpecificationStep key={formKey} state={state} onAnswer={answer} />}
        {status === "done" && <FinishedStep id={id} state={state} onShared={onChange} onReview={() => goBack("claims")} />}
        </div>
      </main>
      {draft.definitions && <DraftPanel id={id} state={draft} version={project.updated_at} />}
    </div>
  );
}
