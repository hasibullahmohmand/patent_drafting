"use client";

import { useState } from "react";
import { changeSourceRole, uploadSource, type DocumentRole } from "@/lib/api";
import { DOCUMENT_ROLES, PARSE_STATUS, fileLabel, isInside } from "./labels";
import { FigureCard, isImage } from "./Figures";
import { INPUTS, InputZones, type InputFile } from "./InputZones";
import type { WorkspaceData } from "./workspaceData";
import { Decision, Navigator, Notice, Tag, type RunAction } from "./WorkspacePanels";

const OTHER_ROLES = DOCUMENT_ROLES.filter((r) => !INPUTS.some((i) => i.role === r.value));
const describes = (role?: string) =>
  !["prior_art_reference", "reference_specification"].includes(role ?? "");

export function SourcesStep({
  projectKey,
  token,
  data,
  busy,
  run,
  onContinue,
}: {
  projectKey: string;
  token?: string;
  data: WorkspaceData;
  busy: boolean;
  run: RunAction;
  onContinue: () => void;
}) {
  const [role, setRole] = useState<DocumentRole>("prior_art_reference");
  const [selected, setSelected] = useState("upload");

  const newest = new Map<string, WorkspaceData["sources"][number]>();
  for (const s of data.sources)
    if ((newest.get(s.file_name)?.version ?? 0) < s.version) newest.set(s.file_name, s);
  const sources = [...newest.values()];
  const describesInvention = sources.some((s) => describes(s.source_role));
  const hasReport = sources.some((s) => s.source_role === "research_report");
  const source = sources.find((s) => s.source_key === selected);
  const document = data.documents.find((d) => d.source_id === source?.id);

  const ignored =
    describes(source?.source_role) && document
      ? document.spans.filter((s) => !data.inventionSpans.has(s.span_id)).length
      : 0;
  const zones: Partial<Record<DocumentRole, InputFile[]>> = {};
  for (const s of sources)
    (zones[s.source_role ?? "invention_disclosure"] ??= []).push({
      id: s.source_key,
      name: fileLabel(s.file_name),
      problem:
        PARSE_STATUS[s.parse_status]?.tone === "bad"
          ? PARSE_STATUS[s.parse_status].label
          : undefined,
    });

  const upload = (kind: DocumentRole, files: File[]) =>
    run(files.length > 1 ? `${files.length} belge yüklendi` : "Belge yüklendi", async () => {
      for (const file of files) await uploadSource(projectKey, file, token, kind);
    });

  const setSourceRole = (key: string, next: DocumentRole) =>
    run("Belge rolü değiştirildi", async () => {
      await changeSourceRole(projectKey, key, next, token);
    });

  return (
    <>
      <Navigator
        title="Belgeler"
        selected={source ? selected : "upload"}
        onSelect={setSelected}
        groups={[
          { items: [{ id: "upload", label: "Bütün belgeler" }] },
          ...DOCUMENT_ROLES.map((r) => ({
            label: r.label,
            items: sources
              .filter((s) => (s.source_role ?? "invention_disclosure") === r.value)
              .map((s) => ({ id: s.source_key, label: fileLabel(s.file_name) })),
          })),
        ]}
      />

      <div className="work">
        {!source ? (
          <>
            <header className="work-head">
              <h1>Buluşun belgeleri</h1>
              <p>Okunan metni görmek için dosya adına basın.</p>
            </header>
            <InputZones
              files={zones}
              busy={busy}
              onAdd={(kind, files) => void upload(kind, files)}
              onOpen={setSelected}
            />
            <details>
              <summary>Başka bir belge ekle</summary>
              <div className="row other-file">
                <select
                  aria-label="Belge türü"
                  value={role}
                  onChange={(e) => setRole(e.target.value as DocumentRole)}
                >
                  {OTHER_ROLES.map((r) => (
                    <option key={r.value} value={r.value}>
                      {r.label}: {r.hint}
                    </option>
                  ))}
                </select>
                <label className="zone-pick">
                  <input
                    type="file"
                    multiple
                    aria-label="Diğer belgeyi seç"
                    accept=".txt,.md,.docx,.pdf,.png,.jpg,.jpeg"
                    disabled={busy}
                    onChange={(e) => {
                      if (e.target.files?.length) void upload(role, [...e.target.files]);
                      e.target.value = "";
                    }}
                  />
                  Dosya seç
                </label>
              </div>
            </details>
          </>
        ) : (
          <>
            <header className="work-head">
              <h1>{fileLabel(source.file_name)}</h1>
              <p>
                Sürüm {source.version}{" "}
                <Tag tone={PARSE_STATUS[source.parse_status]?.tone}>
                  {PARSE_STATUS[source.parse_status]?.label ?? source.parse_status}
                </Tag>
              </p>
            </header>
            <label className="field field-inline">
              <span>Belgenin rolü</span>
              <select
                value={source.source_role ?? "invention_disclosure"}
                disabled={busy}
                onChange={(e) =>
                  void setSourceRole(source.source_key, e.target.value as DocumentRole)
                }
              >
                {DOCUMENT_ROLES.map((r) => (
                  <option key={r.value} value={r.value}>
                    {r.label}
                  </option>
                ))}
              </select>
            </label>
            {isImage(source.file_name) ? (
              <FigureCard
                key={source.source_key}
                projectKey={projectKey}
                token={token}
                source={source}
                data={data}
              />
            ) : (
              <section className="document" aria-label="Okunan metin">
                {ignored > 0 && (
                  <p className="hint">
                    Soluk {ignored} paragraf buluşu anlatmıyor: arama anahtarı, başka patent, soru
                    veya uzman kararı. Unsur çıkarımı bunları okumaz.
                  </p>
                )}
                {(document?.spans ?? []).map((s, i) => (
                  <p
                    key={s.span_id}
                    className={ignored && !data.inventionSpans.has(s.span_id) ? "aside" : undefined}
                  >
                    <span className="margin-number">{s.paragraph_number ?? i + 1}</span>
                    {s.text}
                  </p>
                ))}
                {!document?.spans.length && <p>Bu belgeden metin okunamadı.</p>}
              </section>
            )}
          </>
        )}
      </div>

      <Decision
        title="Belgeleri incele"
        blockers={describesInvention ? [] : ["Araştırma raporunu ekleyin."]}
        action={{ label: "Belgeleri incele", onClick: onContinue, disabled: busy }}
      >
        <p>
          {sources.length === 0
            ? "Henüz belge yok."
            : `${sources.filter((s) => !isInside(s.file_name)).length} dosya, içlerinden ayrılan ${sources.filter((s) => isInside(s.file_name)).length} görsel. İnceleme; unsurları, işlevlerini ve aralarındaki bağlantıları kaynaklarıyla çıkarır.`}
        </p>
        {sources.length > 0 && !hasReport && (
          <Notice tone="wait">
            Araştırma raporu yok. Koruma önerileri uzman araştırmasına dayanmadan hazırlanır.
          </Notice>
        )}
      </Decision>
    </>
  );
}
