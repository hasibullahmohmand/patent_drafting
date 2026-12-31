"use client";

import { useState } from "react";
import { downloadExport, editSpecificationSection, generateSpecification } from "@/lib/api";
import { SECTION_TITLE, issueText } from "./labels";
import { draftIsCurrent, specificationIsCurrent, type WorkspaceData } from "./workspaceData";
import { Decision, Navigator, Notice, Tag, type RunAction } from "./WorkspacePanels";

type Jurisdiction = "TR-SMK" | "EP-EPC" | "USPTO";
const JURISDICTIONS: Record<Jurisdiction, string> = {
  "TR-SMK": "Türkiye",
  "EP-EPC": "Avrupa",
  USPTO: "ABD",
};

const percent = (r: { value: number | null; numerator: number; denominator: number } | null) =>
  r && r.value !== null
    ? `%${Math.round(r.value * 100)} (${r.numerator}/${r.denominator})`
    : "Ölçülmedi";

export function SpecificationStep({
  projectKey,
  token,
  data,
  busy,
  run,
  onApprove,
}: {
  projectKey: string;
  token?: string;
  data: WorkspaceData;
  busy: boolean;
  run: RunAction;
  onApprove: () => void;
}) {
  const spec = data.specification;
  const [selected, setSelected] = useState("title");
  const [editing, setEditing] = useState<{ key: string; text: string } | null>(null);
  const [jurisdiction, setJurisdiction] = useState<Jurisdiction>(
    (spec?.jurisdiction as Jurisdiction) ?? "TR-SMK",
  );
  const claimsReady = draftIsCurrent(data) && data.draft?.status === "approved";
  const current = specificationIsCurrent(data);
  const generate = () =>
    void run(spec ? "Tarifname yenilendi" : "Tarifname yazıldı", () =>
      generateSpecification(projectKey, jurisdiction, token),
    );
  const profile = (
    <label className="field">
      <span>Yazım kuralları</span>
      <select
        value={jurisdiction}
        onChange={(e) => setJurisdiction(e.target.value as Jurisdiction)}
      >
        {Object.entries(JURISDICTIONS).map(([id, label]) => (
          <option key={id} value={id}>
            {label}
          </option>
        ))}
      </select>
    </label>
  );

  if (!spec)
    return (
      <>
        <div className="work work-start">
          <header className="work-head">
            <h1>{claimsReady ? "Tarifname yazılmaya hazır" : "Önce istemleri onaylayın"}</h1>
            <p>
              Model belgelerin tamamını ve çizimleri okur, onayladığınız her istemi ayrıca açıklar.
            </p>
          </header>
        </div>
        <Decision
          title="Tarifname"
          blockers={claimsReady ? [] : ["İstemler henüz onaylı değil."]}
          action={{ label: "Tarifnameyi yaz", onClick: generate, disabled: busy }}
        >
          {profile}
        </Decision>
      </>
    );

  const issues = spec.validation_summary.issues ?? [];
  const passed = spec.validation_summary.passed !== false;
  const approved = current && spec.status === "approved" && spec.approved_by;
  const show = (key: string) => {
    setSelected(key);
    document
      .getElementById(`section-${key}`)
      ?.scrollIntoView({ block: "start", behavior: "smooth" });
  };

  return (
    <>
      <Navigator
        title="Tarifname bölümleri"
        selected={selected}
        onSelect={show}
        groups={[
          {
            label: "Bölümler",
            items: spec.sections.map((s) => ({
              id: s.section_key,
              label: SECTION_TITLE[s.section_key] ?? s.title,
              note: s.stale ? "yenilenmeli" : undefined,
            })),
          },
        ]}
      />
      <div className="work">
        {!current && (
          <Notice tone="wait">
            İstemler değişti; bu metin eski istemlere ait. Yenilediğinizde etkilenmeyen bölümlerdeki
            düzeltmeleriniz korunur.
          </Notice>
        )}
        <article className="sheet">
          {spec.sections.map((s) => (
            <section key={s.section_key} id={`section-${s.section_key}`}>
              <header>
                <h2>{SECTION_TITLE[s.section_key] ?? s.title}</h2>
                {s.stale && <Tag tone="wait">Yenilenmeli</Tag>}
                {current && editing?.key !== s.section_key && s.section_key !== "claims" && (
                  <button
                    type="button"
                    className="quiet"
                    aria-label={`${SECTION_TITLE[s.section_key] ?? s.title} bölümünü düzenle`}
                    onClick={() => setEditing({ key: s.section_key, text: s.content })}
                  >
                    Düzenle
                  </button>
                )}
              </header>
              {[
                ...(s.notes ?? []),
                ...issues
                  .filter((i) => i.section_key === s.section_key && current)
                  .map((i) => issueText(i.rule_id, i.message)),
              ].map((text) => (
                <Notice key={text} tone="wait">
                  {text}
                </Notice>
              ))}
              {editing?.key === s.section_key ? (
                <>
                  <textarea
                    rows={Math.min(18, 3 + Math.ceil(editing.text.length / 80))}
                    aria-label={SECTION_TITLE[s.section_key] ?? s.title}
                    value={editing.text}
                    onChange={(e) => setEditing({ key: s.section_key, text: e.target.value })}
                  />
                  <div className="row">
                    <button
                      type="button"
                      disabled={busy || !editing.text.trim() || editing.text === s.content}
                      onClick={async () => {
                        const ok = await run("Bölüm kaydedildi", () =>
                          editSpecificationSection(projectKey, s.section_key, editing.text, token),
                        );
                        if (ok) setEditing(null);
                      }}
                    >
                      Bölümü kaydet
                    </button>
                    <button type="button" className="quiet" onClick={() => setEditing(null)}>
                      Vazgeç
                    </button>
                  </div>
                </>
              ) : (
                s.content
                  .split("\n")
                  .filter(Boolean)
                  .map((line, i) => <p key={i}>{line}</p>)
              )}
              {(s.quotes ?? []).length > 0 && (
                <details>
                  <summary>Dayandığı cümleler ({s.quotes?.length})</summary>
                  {s.quotes?.map((q) => (
                    <blockquote key={q}>{q}</blockquote>
                  ))}
                </details>
              )}
            </section>
          ))}
        </article>
      </div>
      <Decision
        title={current ? "Son onay" : "Tarifname"}
        approved={approved ? { by: approved, version: spec.version_number } : null}
        blockers={[
          ...(claimsReady ? [] : ["İstemler henüz onaylı değil."]),
          ...(current && !passed
            ? issues
                .filter((i) => i.severity !== "warning")
                .map((i) => issueText(i.rule_id, i.message))
            : []),
        ]}
        action={
          !current
            ? { label: "Tarifnameyi yenile", onClick: generate, disabled: busy }
            : approved
              ? {
                  label: "Tam metni indir (Word)",
                  disabled: busy,
                  onClick: () =>
                    void run("Tam metin indirildi", () =>
                      downloadExport(projectKey, "specification", token),
                    ),
                }
              : { label: "Tarifnameyi onayla", onClick: onApprove, disabled: busy }
        }
        extra={
          <>
            {approved && (
              <button
                type="button"
                disabled={busy}
                onClick={() =>
                  void run("İstemler indirildi", () => downloadExport(projectKey, "claims", token))
                }
              >
                Yalnızca istemleri indir
              </button>
            )}
            <dl className="metrics">
              <dt>Terim tutarlılığı</dt>
              <dd>{percent(data.metrics.term_consistency)}</dd>
              <dt>Önerilerin değişmeden kabulü</dt>
              <dd>{percent(data.metrics.acceptance_rate)}</dd>
            </dl>
            {data.metrics.term_violations.map((v) => (
              <Notice key={v} tone="bad">
                {v.replace(/^[^:]+: /, "")}
              </Notice>
            ))}
            {current && (
              <details>
                <summary>Başka yazım kurallarıyla yeniden yaz</summary>
                {profile}
                <button type="button" disabled={busy} onClick={generate}>
                  Yeniden yaz
                </button>
              </details>
            )}
          </>
        }
      >
        <p>
          {current && passed
            ? "Bölümler arasındaki terim, referans ve istem uyumu kontrol edildi."
            : "Çıktı bir taslaktır; başvuru kararı size aittir."}
        </p>
      </Decision>
    </>
  );
}
