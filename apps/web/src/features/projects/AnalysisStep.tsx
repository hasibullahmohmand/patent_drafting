"use client";

import { useState } from "react";
import {
  advanceWorkflow,
  runExtraction,
  type AnalysisReviewPayload,
  type ElementRecord,
} from "@/lib/api";
import { Icon } from "@/features/shell/Icon";
import { FigureGallery, pictures } from "./Figures";
import {
  STATEMENT_KIND,
  evidencePlace,
  fileLabel,
  outcomeText,
  propertyName,
  questionText,
} from "./labels";
import type { WorkspaceData } from "./workspaceData";
import { Decision, Field, Navigator, Numeral, type Tone, type RunAction } from "./WorkspacePanels";

type Snapshot = NonNullable<WorkspaceData["analysis"]>["snapshot"];
const toggle = (list: string[] | undefined, id: string) =>
  list?.includes(id) ? list.filter((x) => x !== id) : [...(list ?? []), id];

export const hasEdits = (edits: AnalysisReviewPayload) =>
  Object.values(edits).some((v) => (Array.isArray(v) ? v.length : Object.keys(v ?? {}).length) > 0);

/** More parts than this cannot be read in one drawing. */
const FIGURE_LIMIT = 12;

/** The parts and connections laid out like a numbered patent figure; `around` shows one part. */
function RelationFigure({
  snapshot,
  around,
  onSelect,
}: {
  snapshot: Snapshot;
  around?: string;
  onSelect: (id: string) => void;
}) {
  const propositions = snapshot.propositions.filter(
    (p) => !around || p.subject_element_id === around || p.target_element_id === around,
  );
  const elements = snapshot.elements.filter(
    (e) =>
      !around ||
      e.element_id === around ||
      propositions.some(
        (p) =>
          p.status !== "rejected" &&
          [p.subject_element_id, p.target_element_id].includes(e.element_id),
      ),
  );
  const links = propositions.filter(
    (p) =>
      p.target_element_id &&
      p.status !== "rejected" &&
      p.target_element_id !== p.subject_element_id,
  );
  if (elements.length < 2 || elements.length > FIGURE_LIMIT) return null;
  const width = 720;
  const height = Math.min(420, 210 + elements.length * 12);
  const at = (i: number) => {
    const angle = Math.PI + (i / elements.length) * Math.PI * 2;
    return {
      x: width / 2 + Math.cos(angle) * 230,
      y: height / 2 + Math.sin(angle) * (height / 2 - 46),
    };
  };
  const place = new Map(elements.map((e, i) => [e.element_id, at(i)]));
  return (
    <figure className="figure">
      <svg viewBox={`0 0 ${width} ${height}`} role="group" aria-label="Unsurlar ve bağlantıları">
        {links.map((p) => {
          const a = place.get(p.subject_element_id);
          const b = place.get(p.target_element_id ?? "");
          if (!a || !b) return null;
          return (
            <g key={p.proposition_id}>
              <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} />
              <text x={(a.x + b.x) / 2} y={(a.y + b.y) / 2 - 8} className="figure-link">
                {p.predicate.length > 28 ? `${p.predicate.slice(0, 27)}…` : p.predicate}
              </text>
            </g>
          );
        })}
        {elements.map((e) => {
          const p = place.get(e.element_id)!;
          return (
            <g
              key={e.element_id}
              className="figure-part"
              role="button"
              tabIndex={0}
              aria-label={e.canonical_name}
              onClick={() => onSelect(e.element_id)}
              onKeyDown={(ev) => {
                if (ev.key === "Enter" || ev.key === " ") onSelect(e.element_id);
              }}
            >
              <circle cx={p.x} cy={p.y} r={19} />
              <text x={p.x} y={p.y + 5} className="figure-numeral">
                {e.reference_numbers[0] ?? "–"}
              </text>
              <text x={p.x} y={p.y + (p.y > height / 2 ? 38 : -28)} className="figure-name">
                {e.canonical_name}
              </text>
            </g>
          );
        })}
      </svg>
      <figcaption>
        {around
          ? "Bu unsurun kaynaklarda geçen bağlantıları"
          : "Buluşun unsurları ve kaynaklarda geçen bağlantıları"}
      </figcaption>
    </figure>
  );
}

function Relations({
  snapshot,
  edits,
  only,
  onChange,
  fileOf,
}: {
  snapshot: Snapshot;
  edits: AnalysisReviewPayload;
  only?: string;
  onChange: (e: AnalysisReviewPayload) => void;
  fileOf: (id: string) => string;
}) {
  const [draft, setDraft] = useState({ predicate: "", target: "", condition: "" });
  const nameOf = (id: string) =>
    snapshot.elements.find((e) => e.element_id === id)?.canonical_name ?? id;
  const shown = snapshot.propositions.filter(
    (p) => !only || p.subject_element_id === only || p.target_element_id === only,
  );
  const added = (edits.added_propositions ?? []).filter(
    (p) => !only || p.subject_element_id === only || p.target_element_id === only,
  );
  return (
    <section className="block">
      <h2>Bağlantılar</h2>
      {shown.length + added.length === 0 && (
        <p className="empty">Kaynaklarda bağlantı bulunmadı.</p>
      )}
      <ul className="facts">
        {shown.map((p) => {
          const rejected = edits.rejected_proposition_ids?.includes(p.proposition_id);
          return (
            <li key={p.proposition_id} className={rejected ? "struck" : undefined}>
              <span>
                <strong>
                  {nameOf(p.subject_element_id)} →{" "}
                  {p.target_element_id ? nameOf(p.target_element_id) : p.object_value}
                </strong>
                : {p.predicate}
                {p.condition && ` (koşul: ${p.condition})`}
                {p.evidence?.[0] && <small>{evidencePlace(p.evidence[0], fileOf)}</small>}
              </span>
              <button
                type="button"
                className="quiet"
                onClick={() =>
                  onChange({
                    ...edits,
                    rejected_proposition_ids: toggle(
                      edits.rejected_proposition_ids,
                      p.proposition_id,
                    ),
                  })
                }
              >
                {rejected ? "Geri al" : "Çıkar"}
              </button>
            </li>
          );
        })}
        {added.map((p, i) => (
          <li key={i} className="new">
            <span>
              <strong>
                {nameOf(p.subject_element_id)} → {p.object_value}
              </strong>
              : {p.predicate}
              {p.condition && ` (koşul: ${p.condition})`}
              <small>Onayla birlikte eklenecek</small>
            </span>
            <button
              type="button"
              className="quiet"
              onClick={() =>
                onChange({
                  ...edits,
                  added_propositions: edits.added_propositions?.filter((x) => x !== p),
                })
              }
            >
              Vazgeç
            </button>
          </li>
        ))}
      </ul>
      {only && snapshot.elements.length > 1 && (
        <details>
          <summary>Bağlantı ekle</summary>
          <div className="grid-form">
            <Field label={`${nameOf(only)} ne yapıyor?`}>
              <input
                value={draft.predicate}
                placeholder="veri gönderir"
                onChange={(e) => setDraft({ ...draft, predicate: e.target.value })}
              />
            </Field>
            <Field label="Hangi unsura?">
              <select
                value={draft.target}
                onChange={(e) => setDraft({ ...draft, target: e.target.value })}
              >
                <option value="">Seçin</option>
                {snapshot.elements
                  .filter((e) => e.element_id !== only)
                  .map((e) => (
                    <option key={e.element_id} value={e.element_id}>
                      {e.canonical_name}
                    </option>
                  ))}
              </select>
            </Field>
            <Field label="Koşul (varsa)">
              <input
                value={draft.condition}
                placeholder="basınç 5 bar üstünde"
                onChange={(e) => setDraft({ ...draft, condition: e.target.value })}
              />
            </Field>
            <button
              type="button"
              disabled={!draft.predicate.trim() || !draft.target}
              onClick={() => {
                onChange({
                  ...edits,
                  added_propositions: [
                    ...(edits.added_propositions ?? []),
                    {
                      subject_element_id: only,
                      predicate: draft.predicate.trim(),
                      object_value: nameOf(draft.target),
                      target_element_id: draft.target,
                      ...(draft.condition.trim() ? { condition: draft.condition.trim() } : {}),
                    },
                  ],
                });
                setDraft({ predicate: "", target: "", condition: "" });
              }}
            >
              Bağlantıyı ekle
            </button>
          </div>
        </details>
      )}
    </section>
  );
}

function ElementDetail({
  element,
  snapshot,
  data,
  edits,
  onChange,
  onSelect,
  fileOf,
}: {
  element: ElementRecord;
  snapshot: Snapshot;
  data: WorkspaceData;
  edits: AnalysisReviewPayload;
  onSelect: (id: string) => void;
  onChange: (e: AnalysisReviewPayload) => void;
  fileOf: (id: string) => string;
}) {
  const id = element.element_id;
  const [draft, setDraft] = useState({ name: "", value: "", unit: "" });
  const rejected = edits.rejected_element_ids?.includes(id);
  const added = (edits.added_properties ?? []).filter((p) => p.element_id === id);
  const inText = element.evidence.filter((ev) => ev.evidence_type !== "visual_observation");
  const quoted = inText.length ? inText : element.evidence.slice(0, 1);
  const drawn = data.visuals
    .filter((v) => v.observations.some((o) => o.matched_element_id === id))
    .map((v) => data.captions.get(v.source_id)?.split(/\s*:/)[0] || `Şekil ${v.figure_number}`)
    .reverse();
  return (
    <>
      <header className="work-head element-head">
        <Numeral value={element.reference_numbers[0]} />
        <h1 className={rejected ? "struck" : undefined}>{element.canonical_name}</h1>
        <button
          type="button"
          className="quiet"
          onClick={() =>
            onChange({ ...edits, rejected_element_ids: toggle(edits.rejected_element_ids, id) })
          }
        >
          {rejected ? "Unsuru geri al" : "Unsuru çıkar"}
        </button>
      </header>
      <div className="grid-form">
        <Field label="Adı">
          <input
            value={edits.renamed_elements?.[id] ?? element.canonical_name}
            onChange={(e) =>
              onChange({
                ...edits,
                renamed_elements: { ...edits.renamed_elements, [id]: e.target.value },
              })
            }
          />
        </Field>
        <Field label="Referans numarası">
          <input
            value={edits.updated_numerals?.[id] ?? element.reference_numbers[0] ?? ""}
            placeholder="Boşsa onayda verilir"
            maxLength={7}
            onChange={(e) =>
              onChange({
                ...edits,
                updated_numerals: { ...edits.updated_numerals, [id]: e.target.value },
              })
            }
          />
        </Field>
        <Field label="Hangi unsurun parçası?">
          <select
            value={
              (edits.updated_parents && id in edits.updated_parents
                ? edits.updated_parents[id]
                : element.parent_element_id) ?? ""
            }
            onChange={(e) =>
              onChange({
                ...edits,
                updated_parents: { ...edits.updated_parents, [id]: e.target.value || null },
              })
            }
          >
            <option value="">Hiçbirinin</option>
            {snapshot.elements
              .filter((e) => e.element_id !== id)
              .map((e) => (
                <option key={e.element_id} value={e.element_id}>
                  {e.canonical_name}
                </option>
              ))}
          </select>
        </Field>
        <Field label="Bu buluştaki işlevi" wide>
          <textarea
            rows={2}
            value={edits.updated_functions?.[id] ?? element.technical_function ?? ""}
            onChange={(e) =>
              onChange({
                ...edits,
                updated_functions: { ...edits.updated_functions, [id]: e.target.value },
              })
            }
          />
          {!element.technical_function && (
            <small>
              Belgelerde bu unsurun işlevi yazmıyor. Biliyorsanız ekleyin; boş da bırakabilirsiniz.
            </small>
          )}
        </Field>
      </div>

      <section className="block">
        <h2>Kaynağı</h2>
        {quoted.map((ev, i) => (
          <blockquote key={i}>
            {ev.excerpt}
            <cite>{evidencePlace(ev, fileOf)}</cite>
          </blockquote>
        ))}
        {(element.alternatives ?? []).length > 0 && (
          <p className="hint">Alternatif biçimleri: {element.alternatives?.join(", ")}</p>
        )}
        {drawn.length > 0 && <p className="hint">Göründüğü yer: {drawn.join(", ")}</p>}
      </section>

      <section className="block">
        <h2>Özellikler</h2>
        {(element.properties ?? []).length + added.length === 0 && (
          <p className="empty">Ölçü, malzeme veya çalışma koşulu belirtilmemiş.</p>
        )}
        {(element.properties ?? []).map((p) => (
          <label key={p.property_id} className="field field-inline">
            <span>
              {propertyName(p.name)}
              {p.condition && ` (${p.condition})`}
            </span>
            <input
              value={edits.updated_properties?.[p.property_id] ?? p.value}
              onChange={(e) =>
                onChange({
                  ...edits,
                  updated_properties: {
                    ...edits.updated_properties,
                    [p.property_id]: e.target.value,
                  },
                })
              }
            />
          </label>
        ))}
        {added.map((p, i) => (
          <p key={i} className="new">
            {p.name}: {p.value} {p.unit} <small>Onayla birlikte eklenecek</small>
          </p>
        ))}
        <details>
          <summary>Özellik ekle</summary>
          <div className="grid-form">
            <Field label="Özellik">
              <input
                value={draft.name}
                placeholder="çalışma basıncı"
                onChange={(e) => setDraft({ ...draft, name: e.target.value })}
              />
            </Field>
            <Field label="Değer">
              <input
                value={draft.value}
                placeholder="0–10"
                onChange={(e) => setDraft({ ...draft, value: e.target.value })}
              />
            </Field>
            <Field label="Birim (varsa)">
              <input
                value={draft.unit}
                placeholder="bar"
                onChange={(e) => setDraft({ ...draft, unit: e.target.value })}
              />
            </Field>
            <button
              type="button"
              disabled={!draft.name.trim() || !draft.value.trim()}
              onClick={() => {
                onChange({
                  ...edits,
                  added_properties: [
                    ...(edits.added_properties ?? []),
                    {
                      element_id: id,
                      name: draft.name.trim(),
                      value: draft.value.trim(),
                      ...(draft.unit.trim() ? { unit: draft.unit.trim() } : {}),
                    },
                  ],
                });
                setDraft({ name: "", value: "", unit: "" });
              }}
            >
              Özelliği ekle
            </button>
          </div>
        </details>
      </section>

      <Relations snapshot={snapshot} edits={edits} only={id} onChange={onChange} fileOf={fileOf} />
      {snapshot.elements.length > FIGURE_LIMIT && (
        <RelationFigure snapshot={snapshot} around={id} onSelect={onSelect} />
      )}
    </>
  );
}

/** Every part listed directly under the element it belongs to. */
function partsUnderWholes(
  elements: ElementRecord[],
  edited: AnalysisReviewPayload["updated_parents"],
) {
  const parentOf = (e: ElementRecord) =>
    edited && e.element_id in edited ? edited[e.element_id] : e.parent_element_id;
  const listed: Array<{ e: ElementRecord; depth: number }> = [];
  const add = (e: ElementRecord, depth: number) => {
    if (listed.some((x) => x.e === e)) return;
    listed.push({ e, depth });
    elements.filter((x) => parentOf(x) === e.element_id).forEach((x) => add(x, depth + 1));
  };
  elements
    .filter((e) => !elements.some((x) => x.element_id === parentOf(e)))
    .forEach((e) => add(e, 0));
  // A circular choice is refused by the server; until then nothing may disappear.
  elements.forEach((e) => add(e, 0));
  return listed;
}

/** Everything worth a look before approving; nothing here blocks the approval. */
function Checks({
  data,
  silent,
  onElement,
  onAdd,
}: {
  data: WorkspaceData;
  silent: ElementRecord[];
  onElement: (id: string) => void;
  onAdd: (part: { name: string; ref: string }) => void;
}) {
  const record = data.extraction;
  const checks = record.evidence_checks ?? [];
  const notable = checks.filter((c) => outcomeText(c.outcome));
  const excluded = record.excluded_candidates ?? [];
  const clashes = data.issues.filter((i) => i.kind !== "missing_information");
  const drawnOnly = checks.filter((c) => c.outcome === "figure_only").length;
  const found = checks.filter((c) => ["verified", "relocated"].includes(c.outcome)).length;
  return (
    <>
      {clashes.length > 0 && (
        <section className="block">
          <h2>Çelişen bilgiler</h2>
          <ul className="plain">
            {clashes.map((i) => (
              <li key={i.issue_id}>{questionText(i.description)}</li>
            ))}
          </ul>
        </section>
      )}
      {silent.length > 0 && (
        <section className="block">
          <h2>İşlevi belgelerde yazmayan unsurlar</h2>
          <p className="hint">Biliyorsanız unsura basıp yazın. Boş kalması onayı engellemez.</p>
          <div className="figure-choices">
            {silent.map((e) => (
              <button key={e.element_id} type="button" onClick={() => onElement(e.element_id)}>
                {e.canonical_name}
              </button>
            ))}
          </div>
        </section>
      )}
      {(record.notes ?? []).length > 0 && (
        <section className="block">
          <h2>Modelin belirsiz bulduğu noktalar</h2>
          <ul className="plain">
            {(record.notes ?? []).map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </section>
      )}
      {excluded.length > 0 && (
        <section className="block">
          <h2>Unsur sayılmayanlar</h2>
          <ul className="facts">
            {excluded.map((c) => (
              <li key={c.name}>
                <span>
                  <strong>{c.name}</strong>
                  <small>{c.reason}</small>
                </span>
                <button
                  type="button"
                  className="quiet"
                  onClick={() => onAdd({ name: c.name, ref: "" })}
                >
                  Unsur ekle
                </button>
              </li>
            ))}
          </ul>
        </section>
      )}
      {checks.length > 0 && (
        <section className="block">
          <h2>Kaynak denetimi</h2>
          <p>
            {checks.length} bilgiden {found} tanesinin alıntısı belgede birebir bulundu.
            {drawnOnly > 0 && ` ${drawnOnly} tanesi yalnızca şekle dayanıyor.`}
          </p>
          {notable.length > 0 && (
            <ul className="facts">
              {notable.map((c, i) => (
                <li key={i}>
                  <span>
                    <strong>{c.name}</strong> {c.note}
                    <small>{outcomeText(c.outcome)}</small>
                  </span>
                </li>
              ))}
            </ul>
          )}
        </section>
      )}
    </>
  );
}

type Tab = "summary" | "figures" | "relations" | "checks";

export function AnalysisStep({
  projectKey,
  token,
  data,
  busy,
  run,
  edits,
  onEdit,
  onApprove,
  onNumber,
}: {
  projectKey: string;
  token?: string;
  data: WorkspaceData;
  busy: boolean;
  run: RunAction;
  edits: AnalysisReviewPayload;
  onEdit: (e: AnalysisReviewPayload) => void;
  onApprove: () => void;
  onNumber: () => void;
}) {
  const [selected, setSelected] = useState("overview");
  const [tab, setTab] = useState<Tab>("summary");
  const [feedback, setFeedback] = useState("");
  const [part, setPart] = useState({ name: "", fn: "", ref: "" });
  const analysis = data.analysis;
  if (!analysis)
    return (
      <div className="work work-alone">
        <header className="work-head">
          <h1>Önce belgeleri inceleyin</h1>
          <p>Unsurlar ve bağlantılar, belgeler incelendikten sonra burada görünür.</p>
        </header>
      </div>
    );

  const { snapshot } = analysis;
  const fileOf = (id: string) =>
    id.startsWith("expert-statement:")
      ? "Uzman beyanı"
      : fileLabel(
          data.sources.find((s) => s.source_key === id || String(s.id) === id)?.file_name ?? id,
        );
  const element = snapshot.elements.find((e) => e.element_id === selected);
  const changed = hasEdits(edits);
  const approved = analysis.status === "approved" && analysis.approved_by;
  const silent = snapshot.elements.filter(
    (e) => !(edits.updated_functions?.[e.element_id] ?? e.technical_function),
  );
  const statements = snapshot.grounded_statements ?? [];
  const addPart = (p: { name: string; ref: string }) => {
    setPart({ ...p, fn: "" });
    setSelected("add");
  };
  const unnumbered = snapshot.elements.filter(
    (e) => !e.reference_numbers.length && e.status === "verified",
  ).length;
  const summary = edits.summary ?? snapshot.summary ?? "";
  // The program hides these by itself; the same rule as in the corporate search.
  const codesInFiles = [
    ...new Set(
      data.sources.flatMap((s) =>
        (s.file_name.match(/(?<![A-Za-z0-9])P\d{4}(?!\d)/gi) ?? []).map((c) => c.toUpperCase()),
      ),
    ),
  ];
  const tabs: Array<{ id: Tab; label: string; count?: number }> = [
    { id: "summary", label: "Özet" },
    { id: "figures", label: "Görseller", count: pictures(data).own.length },
    { id: "relations", label: "Bağlantılar", count: snapshot.propositions.length },
    {
      id: "checks",
      label: "Kontrol",
      count:
        silent.length +
        (data.extraction.excluded_candidates ?? []).length +
        data.issues.filter((i) => i.kind !== "missing_information").length,
    },
  ];
  const toneOf = (e: ElementRecord): Tone =>
    edits.rejected_element_ids?.includes(e.element_id) || e.status === "rejected"
      ? "bad"
      : e.status === "verified"
        ? "ok"
        : "plain";

  return (
    <>
      <Navigator
        title="Teknik model"
        selected={element || selected === "add" ? selected : "overview"}
        onSelect={setSelected}
        groups={[
          {
            items: [{ id: "overview", label: "Buluşun geneli" }],
          },
          {
            label: "Unsurlar",
            items: [
              ...partsUnderWholes(snapshot.elements, edits.updated_parents).map(({ e, depth }) => ({
                id: e.element_id,
                depth,
                label: edits.renamed_elements?.[e.element_id] ?? e.canonical_name,
                numeral: edits.updated_numerals?.[e.element_id] || (e.reference_numbers[0] ?? "–"),
                tone: toneOf(e),
                mark: silent.includes(e) ? "İşlevi belgelerde yazmıyor" : undefined,
              })),
              { id: "add", label: "Unsur ekle", numeral: "+" },
            ],
          },
        ]}
      />

      <div className="work">
        {(element || selected === "add") && (
          <button type="button" className="back" onClick={() => setSelected("overview")}>
            <Icon name="right" size={15} />
            Buluşun geneli: özet, görseller, kontrol
          </button>
        )}
        {element ? (
          <>
            <ElementDetail
              key={element.element_id}
              element={element}
              snapshot={snapshot}
              data={data}
              edits={edits}
              onSelect={setSelected}
              onChange={onEdit}
              fileOf={fileOf}
            />
          </>
        ) : selected === "add" ? (
          <>
            <header className="work-head">
              <h1>Unsur ekle</h1>
              <p>Belgede eksik kalan bir parçayı siz tanımlayın. Kaynağı uzman beyanı olur.</p>
            </header>
            <div className="grid-form">
              <Field label="Adı">
                <input
                  value={part.name}
                  onChange={(e) => setPart({ ...part, name: e.target.value })}
                />
              </Field>
              <Field label="Referans numarası (varsa)">
                <input
                  value={part.ref}
                  onChange={(e) => setPart({ ...part, ref: e.target.value })}
                />
              </Field>
              <Field label="Bu buluştaki işlevi" wide>
                <textarea
                  rows={2}
                  value={part.fn}
                  onChange={(e) => setPart({ ...part, fn: e.target.value })}
                />
              </Field>
              <button
                type="button"
                disabled={!part.name.trim() || !part.fn.trim()}
                onClick={() => {
                  onEdit({
                    ...edits,
                    added_elements: [
                      ...(edits.added_elements ?? []),
                      {
                        canonical_name: part.name.trim(),
                        technical_function: part.fn.trim(),
                        ...(part.ref.trim() ? { reference_number: part.ref.trim() } : {}),
                      },
                    ],
                  });
                  setPart({ name: "", fn: "", ref: "" });
                }}
              >
                Unsuru ekle
              </button>
            </div>
            <ul className="facts">
              {(edits.added_elements ?? []).map((e) => (
                <li key={e.canonical_name} className="new">
                  <span>
                    <strong>{e.canonical_name}</strong> {e.technical_function}
                    <small>Onayla birlikte eklenecek</small>
                  </span>
                  <button
                    type="button"
                    className="quiet"
                    onClick={() =>
                      onEdit({
                        ...edits,
                        added_elements: edits.added_elements?.filter((x) => x !== e),
                      })
                    }
                  >
                    Vazgeç
                  </button>
                </li>
              ))}
            </ul>
          </>
        ) : (
          <>
            <div className="tabs" role="tablist" aria-label="Buluşun geneli">
              {tabs.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={t.id === tab}
                  onClick={() => setTab(t.id)}
                >
                  {t.label} {t.count ? <span>{t.count}</span> : null}
                </button>
              ))}
            </div>
            {tab === "summary" && (
              <>
                <Field label="Buluşun başlığı">
                  <input
                    value={edits.title ?? snapshot.title}
                    onChange={(e) => onEdit({ ...edits, title: e.target.value })}
                  />
                </Field>
                <Field label="Buluşun özeti">
                  <textarea
                    className="reading"
                    rows={Math.max(5, Math.ceil(summary.length / 85) + 1)}
                    value={summary}
                    placeholder="Bu analizde özet çıkarılmadı. Kendiniz yazabilirsiniz."
                    onChange={(e) => onEdit({ ...edits, summary: e.target.value })}
                  />
                  <small>
                    Tanım, istem ve tarifname yazılırken kullanılır. Benzer patentler özetle değil,
                    onayladığınız unsur listesiyle aranır.
                  </small>
                </Field>
                <Field label="Bu buluş kurumsal veritabanında varsa patent numarası">
                  <input
                    value={edits.known_patent ?? data.knownPatent}
                    placeholder="Örnek: P0257"
                    onChange={(e) => onEdit({ ...edits, known_patent: e.target.value })}
                  />
                  <small>
                    {codesInFiles.length > 0
                      ? `Dosya adından bulundu: ${codesInFiles.join(", ")}. Bu patentin unsurları ve tanımları kendiliğinden gizlenir, yazmanız gerekmez.`
                      : "Bu patentin unsurları ve tanımları aramadan gizlenir. Yeni bir buluşta boş kalmalı."}
                  </small>
                </Field>
                {statements.length > 0 && (
                  <details>
                    <summary>Belgeden alınan ifadeler ({statements.length})</summary>
                    <ul className="facts">
                      {statements.map((s) => {
                        const rejected = edits.rejected_statement_ids?.includes(s.statement_id);
                        return (
                          <li key={s.statement_id} className={rejected ? "struck" : undefined}>
                            <span>
                              <strong>{STATEMENT_KIND[s.kind] ?? s.kind}</strong> {s.text}
                              {s.evidence?.[0] && (
                                <small>{evidencePlace(s.evidence[0], fileOf)}</small>
                              )}
                            </span>
                            <button
                              type="button"
                              className="quiet"
                              onClick={() =>
                                onEdit({
                                  ...edits,
                                  rejected_statement_ids: toggle(
                                    edits.rejected_statement_ids,
                                    s.statement_id,
                                  ),
                                })
                              }
                            >
                              {rejected ? "Geri al" : "Çıkar"}
                            </button>
                          </li>
                        );
                      })}
                    </ul>
                  </details>
                )}
              </>
            )}
            {tab === "figures" && (
              <FigureGallery
                projectKey={projectKey}
                token={token}
                data={data}
                onElement={setSelected}
                onAdd={addPart}
              />
            )}
            {tab === "relations" && (
              <>
                <RelationFigure snapshot={snapshot} onSelect={setSelected} />
                <Relations snapshot={snapshot} edits={edits} onChange={onEdit} fileOf={fileOf} />
              </>
            )}
            {tab === "checks" && (
              <>
                <Checks data={data} silent={silent} onElement={setSelected} onAdd={addPart} />
                <section className="block">
                  <h2>Listeyi modele düzelttirin</h2>
                  <p className="hint">
                    Neyin yanlış veya eksik olduğunu yazın; model belgeleri bu notla yeniden okur.
                    Tek bir ad veya işlev için unsuru kendiniz düzeltmeniz yeterlidir.
                  </p>
                  <Field label="Modele notunuz">
                    <textarea
                      rows={3}
                      value={feedback}
                      placeholder="Örnek: 7 numaralı parçanın adı belgede yok, çıkar. Sabit ve döner kanatçıkları ayrı tut."
                      onChange={(e) => setFeedback(e.target.value)}
                    />
                  </Field>
                  <button
                    type="button"
                    disabled={busy || feedback.trim().length < 5}
                    onClick={() =>
                      void run("Unsurlar notunuzla yeniden çıkarıldı", async () => {
                        await runExtraction(projectKey, token, feedback.trim());
                        await advanceWorkflow(
                          projectKey,
                          {
                            paraphrase_claims: false,
                            paraphrase_specification: false,
                            acknowledge_critic: false,
                          },
                          token,
                        );
                        onEdit({});
                        setFeedback("");
                      })
                    }
                  >
                    Notumla yeniden çıkar
                  </button>
                </section>
              </>
            )}
          </>
        )}
      </div>

      <Decision
        title="Teknik analiz"
        approved={approved && !changed ? { by: approved, version: analysis.version_number } : null}
        blockers={[]}
        action={{
          label: approved
            ? changed
              ? "Değişiklikleri onayla"
              : "Terimlere geç"
            : "Teknik analizi onayla",
          onClick: onApprove,
          disabled: busy,
        }}
        extra={
          approved && !changed && unnumbered > 0 ? (
            <button type="button" disabled={busy} onClick={onNumber}>
              Numarasız {unnumbered} unsura numara ver
            </button>
          ) : (
            changed && (
              <button type="button" className="quiet" onClick={() => onEdit({})}>
                Değişikliklerden vazgeç
              </button>
            )
          )
        }
      >
        <p>
          {snapshot.elements.length} unsur ve {snapshot.propositions.length} bağlantı. Yalnızca
          onayladıklarınız istemlere girebilir.
        </p>
      </Decision>
    </>
  );
}
