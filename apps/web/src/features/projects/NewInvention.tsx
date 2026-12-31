"use client";

import { useState } from "react";
import {
  advanceWorkflow,
  createProject,
  uploadSource,
  type DocumentRole,
  type Runtime,
} from "@/lib/api";
import { InputZones, type InputFile } from "./InputZones";
import { errorText } from "./labels";
import { Progress } from "./Progress";
import { Notice } from "./WorkspacePanels";

interface Staged {
  id: string;
  role: DocumentRole;
  file: File;
}

/** Three inputs, one button. Title, field and corporate patent code come from the documents. */
export function NewInvention({
  projectKey,
  runtime,
  onReady,
}: {
  projectKey: string;
  runtime: Runtime | null;
  onReady: (key: string, node: string, problem?: string) => void;
}) {
  const [staged, setStaged] = useState<Staged[]>([]);
  const [allowed, setAllowed] = useState(false);
  const [step, setStep] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const external = runtime?.llm_locality === "external_api";
  const hasReport = staged.some((s) => s.role === "research_report");

  const files: Partial<Record<DocumentRole, InputFile[]>> = {};
  for (const s of staged) (files[s.role] ??= []).push({ id: s.id, name: s.file.name });

  function add(role: DocumentRole, added: File[]) {
    setError(null);
    setStaged((now) => [
      ...now,
      ...added
        .map((file) => ({ id: `${role}/${file.name}/${file.size}`, role, file }))
        .filter((s) => !now.some((x) => x.id === s.id)),
    ]);
  }

  async function start() {
    setError(null);
    let created = false;
    try {
      setStep("Belgeler okunuyor…");
      await createProject({
        project_key: projectKey,
        title: "",
        data_classification: external ? "public" : "restricted",
      });
      created = true;
      // The report first: it gives the invention its name.
      const ordered = [...staged].sort(
        (a, b) => Number(b.role === "research_report") - Number(a.role === "research_report"),
      );
      for (const { role, file } of ordered) await uploadSource(projectKey, file, undefined, role);
      setStep("Unsurlar ve bağlantıları çıkarılıyor…");
      await advanceWorkflow(projectKey, {
        paraphrase_claims: false,
        paraphrase_specification: false,
        acknowledge_critic: false,
      });
      onReady(projectKey, "expert_technical_review");
    } catch (e) {
      setStep(null);
      // The uploaded documents are kept; the document step shows them and can start again.
      if (created) onReady(projectKey, "source_registration", errorText(e));
      else setError(errorText(e));
    }
  }

  return (
    <div className="page">
      <header className="page-head">
        <h1>Yeni buluş</h1>
        <p>Elinizdeki belgeleri bırakın. Başlığı, unsurları ve bağlantıları sistem çıkarır.</p>
      </header>
      {step && (
        <div className="toasts">
          <Progress projectKey={projectKey} fallback={step} />
        </div>
      )}
      {error && <Notice tone="bad">{error}</Notice>}
      {runtime?.is_mock_llm && (
        <Notice tone="wait">
          Bağlı olan deneme modeli. Belgeleri okur ama gerçek bir rapordan anlamlı unsur çıkaramaz.
        </Notice>
      )}
      <InputZones
        files={files}
        busy={Boolean(step)}
        onAdd={add}
        onRemove={(id) => setStaged((now) => now.filter((s) => s.id !== id))}
      />
      <div className="start">
        {external && (
          <label className="consent">
            <input
              type="checkbox"
              checked={allowed}
              disabled={Boolean(step)}
              onChange={(e) => setAllowed(e.target.checked)}
            />
            <span>
              Bu belgelerin inceleme için {runtime?.llm_model_id} modeline gönderilmesine izin
              veriyorum.
            </span>
          </label>
        )}
        <button
          type="button"
          className="primary"
          disabled={Boolean(step) || !hasReport || (external && !allowed)}
          onClick={() => void start()}
        >
          {step ?? "İncelemeyi başlat"}
        </button>
        {!hasReport && <p className="hint">Başlamak için araştırma raporu yeterli.</p>}
      </div>
    </div>
  );
}
