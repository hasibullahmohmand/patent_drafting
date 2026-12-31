"use client";

import { useState } from "react";
import {
  advanceWorkflow,
  promoteTerm,
  rejectPromotion,
  returnWorkflowStage,
  reviewTerminology,
  type DefinitionRecord,
  type ElementRecord,
} from "@/lib/api";
import {
  NO_SAME_KIND,
  TERM_STATUS,
  VERDICT,
  corporateSource,
  evidencePlace,
  limitationText,
  methodText,
  onlyOtherKinds,
  rationaleText,
} from "./labels";
import { SearchSettings } from "./SearchSettings";
import {
  definitionsMissing,
  isUnwritten,
  termDecision,
  termsPending,
  verifiedElements,
  type WorkspaceData,
} from "./workspaceData";
import { Decision, Field, Navigator, Numeral, Tag, type RunAction } from "./WorkspacePanels";

/** Ask the model again only for the definitions that it has not written. */
export async function writeMissingDefinitions(projectKey: string, token?: string) {
  await returnWorkflowStage(projectKey, "element_definition", token);
  await advanceWorkflow(
    projectKey,
    { paraphrase_claims: false, paraphrase_specification: false, acknowledge_critic: false },
    token,
  );
}

/** A definition ends in the name of its element: "…sağlayan bir kilit somunu (6)". */
function renameEnd(definition: string, from: string, to: string): string {
  const text = definition.trimEnd();
  const number = / \([^()]*\)$/.exec(text)?.[0] ?? "";
  const body = text.slice(0, text.length - number.length);
  return from && body.toLocaleLowerCase("tr").endsWith(from.toLocaleLowerCase("tr"))
    ? body.slice(0, body.length - from.length) + to + number
    : definition;
}

/** The two origins of the proposed wording, side by side. */
function DefinitionOrigin({
  record,
  results,
}: {
  record: DefinitionRecord;
  results: WorkspaceData["runs"][number]["results"];
}) {
  const { general, case: own, synthesis } = record;
  if (!general && !own) return null;
  const notes = [
    ...(general?.not_transferable ?? []).map((t) => `Eski patente özgü, alınmadı: ${t}`),
    ...(synthesis?.omitted_general_points ?? []).map((t) => `Birleştirirken çıkarıldı: ${t}`),
    ...(own?.conflicts ?? []).map((t) => `Belgede belirsiz: ${t}`),
    ...(synthesis?.note ? [synthesis.note] : []),
  ];
  return (
    <section className="block">
      <h2>Önerilen tanım nasıl oluştu?</h2>
      <div className="origin">
        <section>
          <h3>Genel bölüm, eski patentlerden</h3>
          <p>{record.general_concept_definition ?? general?.note ?? "Yazılmadı."}</p>
          {(general?.definition_ids ?? []).map((id) => {
            const source = results.find((r) => r.definition_id === id);
            return (
              source && (
                <small key={id} className="source">
                  {corporateSource(source.source_file_name, source.excel_row_number)}
                </small>
              )
            );
          })}
        </section>
        <section>
          <h3>Özgü bölüm, bu buluşun belgelerinden</h3>
          <p>{own?.note ?? record.case_specific_definition}</p>
          {(own?.quotes ?? []).map((q) => (
            <small key={q}>“{q}”</small>
          ))}
        </section>
      </div>
      {notes.length > 0 && (
        <ul className="plain">
          {notes.map((n) => (
            <li key={n}>{n}</li>
          ))}
        </ul>
      )}
    </section>
  );
}

function TermEditor({
  projectKey,
  token,
  element,
  data,
  busy,
  run,
  onApproved,
}: {
  projectKey: string;
  token?: string;
  element: ElementRecord;
  data: WorkspaceData;
  busy: boolean;
  run: RunAction;
  onApproved: () => void;
}) {
  const id = element.element_id;
  const decision = termDecision(data, id);
  const search = data.runs.find((r) => r.element_id === id);
  const status = search?.query_payload?.term_status;
  const [term, setTerm] = useState(decision?.canonical_term ?? element.canonical_name);
  const failed = definitionsMissing(data).some((e) => e.element_id === id);
  const unwritten = decision?.status === "proposed" && isUnwritten(data, id);
  // Without a model wording the function from the documents is the honest starting point.
  const offered = unwritten
    ? (element.technical_function ?? decision.definition_text)
    : (decision?.definition_text ?? element.technical_function ?? "");
  const [definition, setDefinition] = useState(unwritten && failed ? "" : offered);
  const [chosen, setChosen] = useState<number>();
  const [reason, setReason] = useState("");
  const approved = decision?.status === "approved";
  const edited =
    !approved || term !== decision.canonical_term || definition !== decision.definition_text;
  const promotion = data.promotions
    .filter((p) => p.source_element_id === id && p.decision_status === "promoted")
    .sort((a, b) => b.version_number - a.version_number)[0];
  const fileOf = (key: string) =>
    data.sources.find((s) => s.source_key === key || String(s.id) === key)?.file_name ??
    "Uzman beyanı";

  function rename(name: string, source?: number) {
    setDefinition(renameEnd(definition, term.trim(), name));
    setTerm(name);
    setChosen(source);
  }

  async function review(choice: "approved" | "rejected") {
    const ok = await run(
      choice === "approved" ? `“${term.trim()}” terimi onaylandı` : "Terim reddedildi",
      () =>
        reviewTerminology(
          projectKey,
          {
            element_id: id,
            canonical_term: term.trim(),
            definition_text: definition.trim(),
            decision: choice,
            ...(chosen ? { selected_definition_id: chosen } : {}),
          },
          token,
        ),
    );
    if (ok && choice === "approved") onApproved();
  }

  return (
    <>
      <header className="work-head element-head">
        <Numeral value={element.reference_numbers[0]} />
        <h1>{element.canonical_name}</h1>
        {status && <Tag tone={TERM_STATUS[status].tone}>{TERM_STATUS[status].label}</Tag>}
      </header>

      <div className="compare">
        <section>
          <h2>Bu buluşta</h2>
          <p>{element.technical_function ?? "İşlevi belirtilmemiş."}</p>
          {element.evidence[0] && <small>{evidencePlace(element.evidence[0], fileOf)}</small>}
        </section>
        <section className="chosen">
          <h2>Tarifnamede kullanılacak</h2>
          <Field label="Terim">
            <input value={term} onChange={(e) => setTerm(e.target.value)} />
          </Field>
          {term.trim() !== element.canonical_name && (
            <p className="hint">
              Buluştaki adı: <strong>{element.canonical_name}</strong>. Ad değişince tanımın içeriği
              değişmez.{" "}
              <button
                type="button"
                className="quiet"
                onClick={() => rename(element.canonical_name)}
              >
                Buluştaki ada dön
              </button>
            </p>
          )}
          <Field label="Tanım">
            <textarea
              rows={5}
              value={definition}
              placeholder={failed ? "Bu tanım yazılamadı." : undefined}
              onChange={(e) => setDefinition(e.target.value)}
            />
          </Field>
          <div className="row">
            <button
              type="button"
              className={edited ? "strong" : undefined}
              disabled={busy || !edited || !term.trim() || !definition.trim()}
              onClick={() => void review("approved")}
            >
              {approved && !edited ? "Terim onaylı" : "Terimi onayla"}
            </button>
            {!approved && decision?.status !== "rejected" && (
              <button
                type="button"
                className="quiet"
                disabled={busy}
                onClick={() => void review("rejected")}
              >
                Öneriyi reddet
              </button>
            )}
          </div>
        </section>
      </div>

      {data.definitions[id] && (
        <DefinitionOrigin record={data.definitions[id]} results={search?.results ?? []} />
      )}

      <section className="block">
        <h2>Kurumun geçmiş tanımları</h2>
        <p className="hint">
          Buradan seçim yapmanız gerekmez; yukarıdaki ad ve tanım hazırdır. Kurum aynı parçaya başka
          bir ad veriyorsa yalnızca adını alabilirsiniz. Eski tanım başka bir buluşu anlattığı için
          alınmaz.
        </p>
        {!search?.results.length && (
          <p className="empty">Bu unsur için uygun bir kayıt bulunmadı.</p>
        )}
        {onlyOtherKinds(search?.results ?? []) && <p className="hint">{NO_SAME_KIND}</p>}
        <ol className="candidates">
          {(search?.results ?? []).map((c) => (
            <li
              key={c.definition_id}
              className={chosen === c.definition_id ? "candidate picked" : "candidate"}
            >
              <div>
                <h3>
                  {c.suggested_term}{" "}
                  <Tag tone={VERDICT[c.suitability_verdict]?.tone}>
                    {VERDICT[c.suitability_verdict]?.label ?? c.suitability_verdict}
                  </Tag>
                </h3>
                <p>{c.corporate_definition}</p>
                <small>
                  {rationaleText(c.suitability_rationale)}
                  {(c.unmatched_limitations ?? []).length > 0 &&
                    ` Eski patente özgü sınırlama: ${c.unmatched_limitations?.map(limitationText).join(", ")}.`}
                </small>
                <small className="source">
                  {corporateSource(c.source_file_name, c.excel_row_number)}
                  {c.selected_patent_rank && `, buluşa en yakın ${c.selected_patent_rank}. patent`}
                </small>
              </div>
              <button
                type="button"
                disabled={busy || chosen === c.definition_id}
                onClick={() => rename(c.suggested_term, c.definition_id)}
              >
                {chosen === c.definition_id ? "Adı alındı" : "Yalnızca adını al"}
              </button>
            </li>
          ))}
        </ol>
        {search && (
          <p className="hint">
            {methodText(search.method)}
            {search.query_payload?.search_scope === "nearest" &&
              (search.query_payload.widened
                ? `, en benzer ${search.query_payload.patent_count ?? 5} patentte bu tür bir parça yok, bütün veritabanında arandı`
                : `, en benzer ${search.query_payload.patent_count ?? 5} patentteki aynı tür kayıtlar önde, ardından bütün veritabanı`)}
            {search.query_payload?.search_scope === "chosen" &&
              ", sizin seçtiğiniz patentlerde arandı"}
            {search.query_payload?.search_scope === "all" && ", bütün veritabanında arandı"}
            {search.query_payload?.reranker && `, son sıralama ${search.query_payload.reranker}`}
          </p>
        )}
        {(search?.query_payload?.selected_patents ?? []).length > 0 && (
          <details>
            <summary>Buluşa en yakın patentler</summary>
            <ol className="plain nearest">
              {search?.query_payload?.selected_patents?.map((p) => (
                <li key={p.file_name}>
                  {p.title} <small>{p.file_name}</small>
                </li>
              ))}
            </ol>
          </details>
        )}
        {(search?.query_payload?.excluded_patents ?? []).length > 0 && (
          <p className="hint">
            Buluşun kendisi olduğu için gizlendi:{" "}
            {search?.query_payload?.excluded_patents?.join(", ")}
          </p>
        )}
      </section>

      {approved && (
        <section className="block">
          <h2>Kurumsal hafıza</h2>
          <p className="hint">
            {promotion
              ? `Bu terim kurumsal hafızada, sürüm ${promotion.version_number}. Sonraki projelerde öneri olarak çıkar.`
              : "Terimi eklerseniz sonraki projelerde öneri olarak çıkar. Tanımda bu buluşa özgü gizli bilgi bırakmayın."}
          </p>
          <Field label={promotion ? "Gerekçe" : "Tanımı değiştirdiyseniz gerekçesi"}>
            <input value={reason} onChange={(e) => setReason(e.target.value)} />
          </Field>
          <div className="row">
            <button
              type="button"
              disabled={busy}
              onClick={() =>
                void run("Terim kurumsal hafızaya eklendi", () =>
                  promoteTerm(
                    projectKey,
                    {
                      element_id: id,
                      canonical_term: decision.canonical_term,
                      definition_text: definition.trim(),
                      data_classification: "internal",
                      ...(reason.trim() ? { definition_revision_reason: reason.trim() } : {}),
                    },
                    token,
                  ),
                )
              }
            >
              {promotion ? "Hafızadaki tanımı yenile" : "Kurumsal hafızaya ekle"}
            </button>
            {promotion && (
              <button
                type="button"
                className="quiet"
                disabled={busy || reason.trim().length < 5}
                onClick={() =>
                  void run("Terim kurumsal hafızadan çıkarıldı", () =>
                    rejectPromotion(projectKey, promotion.id, reason.trim(), token),
                  )
                }
              >
                Hafızadan çıkar
              </button>
            )}
          </div>
        </section>
      )}
    </>
  );
}

export function TermsStep({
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
  const elements = verifiedElements(data);
  const pending = termsPending(data);
  const [selected, setSelected] = useState(() => (pending[0] ?? elements[0])?.element_id ?? "");
  const element = elements.find((e) => e.element_id === selected) ?? elements[0];

  if (data.analysis?.status !== "approved" || !element)
    return (
      <div className="work work-alone">
        <header className="work-head">
          <h1>Önce teknik analizi onaylayın</h1>
          <p>Terimler, onayladığınız unsurlar için kurumsal kayıtlarda aranır.</p>
        </header>
      </div>
    );

  const decision = termDecision(data, element.element_id);
  const missing = definitionsMissing(data);
  return (
    <>
      <Navigator
        title="Terimler"
        selected={element.element_id}
        onSelect={setSelected}
        groups={[
          {
            label: "Unsurlar",
            items: elements.map((e) => {
              const d = termDecision(data, e.element_id);
              return {
                id: e.element_id,
                label: d?.status === "approved" ? d.canonical_term : e.canonical_name,
                numeral: e.reference_numbers[0] ?? "–",
                tone: d?.status === "approved" ? "ok" : d?.status === "rejected" ? "bad" : "plain",
                note: d?.status === "approved" ? "onaylı" : undefined,
              };
            }),
          },
        ]}
      />
      <div className="work">
        <TermEditor
          key={`${element.element_id}:${decision?.id ?? 0}`}
          projectKey={projectKey}
          token={token}
          element={element}
          data={data}
          busy={busy}
          run={run}
          onApproved={() => {
            const next = pending.find((e) => e.element_id !== element.element_id);
            if (next) setSelected(next.element_id);
          }}
        />
      </div>
      <Decision
        title="Terimler"
        blockers={[
          ...(missing.length
            ? [`Tanımı eksik kalan unsur: ${missing.map((e) => e.canonical_name).join(", ")}`]
            : []),
          ...(pending.length
            ? [`Onay bekleyen terim: ${pending.map((e) => e.canonical_name).join(", ")}`]
            : []),
        ]}
        action={{ label: "Koruma stratejisine geç", onClick: onContinue, disabled: busy }}
        extra={
          <>
            {missing.length > 0 && (
              <button
                type="button"
                className="strong"
                disabled={busy}
                onClick={() =>
                  void run("Tanımlar yeniden istendi", () =>
                    writeMissingDefinitions(projectKey, token),
                  )
                }
              >
                Eksik {missing.length} tanımı yazdır
              </button>
            )}
            <details>
              <summary>Arama ayarı</summary>
              <SearchSettings
                projectKey={projectKey}
                token={token}
                data={data}
                busy={busy}
                run={run}
              />
            </details>
          </>
        }
      >
        <p>
          {elements.length - pending.length} / {elements.length} terim onaylı. Onaylanan terim istem
          ve tarifnamenin her yerinde aynı kullanılır.
        </p>
      </Decision>
    </>
  );
}
