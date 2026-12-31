"use client";

import { useState } from "react";
import {
  approvePriorArt,
  assembleClaims,
  editClaimModule,
  planClaims,
  runPriorArtAnalysis,
  selectClaimExpression,
} from "@/lib/api";
import { ClaimPlan } from "./ClaimPlan";
import { COMPARISON, CRITIC_CATEGORY, issueText } from "./labels";
import { draftIsCurrent, termsPending, type WorkspaceData } from "./workspaceData";
import {
  Decision,
  Field,
  Navigator,
  Notice,
  Tag,
  type NavItem,
  type RunAction,
} from "./WorkspacePanels";

type Claim = NonNullable<WorkspaceData["draft"]>["claims"][number];

/** Claims in reading order, each under the claim it depends on. */
function claimTree(claims: Claim[], failing: Set<string>, titles: Map<string, string>): NavItem[] {
  const items: NavItem[] = [];
  const add = (claim: Claim, depth: number) => {
    if (items.some((i) => i.id === claim.claim_id)) return;
    items.push({
      id: claim.claim_id,
      label:
        titles.get(claim.modules[0]?.target_ids?.[0] ?? "") ??
        (claim.is_independent ? "Bağımsız istem" : "Bağımlı istem"),
      numeral: String(claim.claim_number),
      tone: failing.has(claim.claim_id) ? "bad" : "plain",
      depth,
    });
    claims
      .filter((c) => c.depends_on_claim_ids.includes(claim.claim_id))
      .forEach((c) => add(c, depth + 1));
  };
  claims.filter((c) => c.is_independent).forEach((c) => add(c, 0));
  claims.forEach((c) => add(c, 1));
  return items;
}

/** Same rule as the claim assembler: marked targets, or the essential ones when none is marked. */
const independentTargets = (targets: WorkspaceData["strategies"][number]["targets"]) => {
  const marked = targets.filter((t) => t.is_independent_target);
  return new Set(
    (marked.length ? marked : targets.filter((t) => t.priority === "essential")).map(
      (t) => t.target_id,
    ),
  );
};

function ClaimDetail({
  projectKey,
  token,
  claim,
  data,
  busy,
  run,
}: {
  projectKey: string;
  token?: string;
  claim: Claim;
  data: WorkspaceData;
  busy: boolean;
  run: RunAction;
}) {
  const [texts, setTexts] = useState<Record<string, string>>({});
  const issues = (data.draft?.validation_summary.issues ?? []).filter(
    (i) => !i.claim_id || i.claim_id === claim.claim_id,
  );
  const notes = (data.draft?.critic_summary?.suggestions ?? []).filter(
    (s) => s.claim_id === claim.claim_id,
  );
  const parents = claim.depends_on_claim_ids
    .map((id) => data.draft?.claims.find((c) => c.claim_id === id)?.claim_number)
    .filter(Boolean);
  return (
    <>
      <header className="work-head">
        <h1>İstem {claim.claim_number}</h1>
        <p>
          {claim.is_independent
            ? "Bağımsız istem: korumanın en geniş hâli."
            : `İstem ${parents.join(", ")} üzerine ek sınırlama getirir.`}
        </p>
      </header>
      <p className="claim-text">{claim.assembled_text}</p>
      {issues.map((i, n) => (
        <Notice key={n} tone={i.severity === "error" ? "bad" : "wait"}>
          {issueText(i.rule_id, i.message)}
        </Notice>
      ))}
      {claim.modules.map((m) => {
        const text = texts[m.module_id] ?? m.text;
        const options = (
          data.expressions.find((e) => e.module_id === m.module_id)?.options ?? []
        ).filter((o) => o.text !== m.text);
        return (
          <section key={m.module_id} className="block">
            <h2>Teknik ifade</h2>
            <Field label="Kendi sözcüklerinizle düzenleyin" wide>
              <textarea
                rows={3}
                value={text}
                onChange={(e) => setTexts((prev) => ({ ...prev, [m.module_id]: e.target.value }))}
              />
            </Field>
            <div className="row">
              <button
                type="button"
                disabled={busy || !text.trim() || text === m.text}
                onClick={() =>
                  void run("İstem ifadesi kaydedildi", () =>
                    editClaimModule(projectKey, claim.claim_id, m.module_id, text.trim(), token),
                  )
                }
              >
                İfadeyi kaydet
              </button>
              {text !== m.text && (
                <button
                  type="button"
                  className="quiet"
                  onClick={() => setTexts(({ [m.module_id]: _gone, ...rest }) => rest)}
                >
                  Vazgeç
                </button>
              )}
            </div>
            {options.length > 0 && (
              <>
                <h3>Diğer seçenekler</h3>
                <ol className="candidates">
                  {options.map((o) => {
                    const missing = o.term_sources
                      .filter((t) => t.status === "no_corporate_source")
                      .map((t) => t.term);
                    return (
                      <li key={o.option_id} className="candidate">
                        <div>
                          <p>{o.text}</p>
                          <small>
                            {o.scope_note}
                            {missing.length > 0 &&
                              `. Kurumda karşılığı olmayan terim: ${missing.join(", ")}`}
                          </small>
                        </div>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() =>
                            void run("İstem ifadesi değiştirildi", () =>
                              selectClaimExpression(projectKey, o.option_id, token),
                            )
                          }
                        >
                          Bu ifadeyi kullan
                        </button>
                      </li>
                    );
                  })}
                </ol>
              </>
            )}
          </section>
        );
      })}
      {notes.length > 0 && (
        <section className="block">
          <h2>Denetçi notları</h2>
          <ul className="plain">
            {notes.map((s, i) => (
              <li key={i}>
                <strong>{CRITIC_CATEGORY[s.category] ?? s.category}:</strong>{" "}
                {s.suggestion.replace("[MOCK CRITIC] ", "")}
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

export function ClaimsStep({
  projectKey,
  token,
  data,
  busy,
  run,
  startWith,
  onAssembled,
  onApprove,
}: {
  projectKey: string;
  token?: string;
  data: WorkspaceData;
  busy: boolean;
  run: RunAction;
  startWith: "strategy" | "claims";
  onAssembled: () => void;
  onApprove: (paraphrase: boolean) => void;
}) {
  const draft = data.draft;
  const current = draftIsCurrent(data);
  const [selected, setSelected] = useState(
    startWith === "claims" && current && draft ? draft.claims[0].claim_id : "strategy",
  );
  const [picked, setPicked] = useState("");
  const [paraphrase, setParaphrase] = useState(false);
  const [reference, setReference] = useState({ label: "", text: "" });
  const pending = termsPending(data);

  if (data.analysis?.status !== "approved")
    return (
      <div className="work work-alone">
        <header className="work-head">
          <h1>Önce teknik analizi onaylayın</h1>
          <p>Koruma önerileri yalnızca onaylı unsur ve bağlantılardan hazırlanır.</p>
        </header>
      </div>
    );

  const strategy = data.strategies.find((s) => s.alternative_id === picked) ?? data.strategies[0];
  const issues = draft?.validation_summary.issues ?? [];
  const failing = new Set(
    issues.filter((i) => i.severity === "error").map((i) => i.claim_id ?? ""),
  );
  const claim = current ? draft?.claims.find((c) => c.claim_id === selected) : undefined;
  const view = claim ? "claim" : selected === "prior" ? "prior" : "strategy";
  const names = new Map(
    (data.analysis.snapshot.elements ?? []).map((e) => [e.element_id, e.canonical_name]),
  );

  const titles = new Map(
    data.strategyPlanned
      ? data.strategies.flatMap((s) => s.targets.map((t) => [t.target_id, t.title] as const))
      : [],
  );

  return (
    <>
      <Navigator
        title="Koruma ve istemler"
        selected={view === "claim" ? selected : view}
        onSelect={setSelected}
        groups={[
          {
            items: [
              {
                id: "prior",
                label: "Önceki teknik",
                note: data.priorArt.length ? String(data.priorArt.length) : undefined,
              },
              { id: "strategy", label: "Koruma stratejisi" },
            ],
          },
          {
            label: "İstem ağacı",
            items: current && draft ? claimTree(draft.claims, failing, titles) : [],
          },
        ]}
      />

      <div className="work">
        {claim ? (
          <ClaimDetail
            key={`${claim.claim_id}:${draft?.id}`}
            projectKey={projectKey}
            token={token}
            claim={claim}
            data={data}
            busy={busy}
            run={run}
          />
        ) : view === "prior" ? (
          <>
            <header className="work-head">
              <h1>Önceki teknikle karşılaştırma</h1>
              <p>Benzerlik tek başına yenilik kararı değildir; farkları siz onaylarsınız.</p>
            </header>
            {data.priorArt.map((p) => (
              <section key={p.id} className="block">
                <h2>
                  {p.reference_doc_label}{" "}
                  {p.status === "approved" ? (
                    <Tag tone="ok">Onaylı</Tag>
                  ) : (
                    p.status === "stale" && <Tag tone="wait">Eski analize ait</Tag>
                  )}
                </h2>
                <table>
                  <thead>
                    <tr>
                      <th>Buluşun özelliği</th>
                      <th>Referansta</th>
                    </tr>
                  </thead>
                  <tbody>
                    {p.comparison_matrix.map((r, i) => (
                      <tr key={i}>
                        <td>{r.invention_feature}</td>
                        <td>
                          <Tag tone={COMPARISON[r.comparison_status]?.tone}>
                            {COMPARISON[r.comparison_status]?.label ?? r.comparison_status}
                          </Tag>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                {p.status !== "approved" && p.status !== "stale" && (
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() =>
                      void run("Karşılaştırma onaylandı", () =>
                        approvePriorArt(projectKey, p.id, token),
                      )
                    }
                  >
                    Karşılaştırmayı onayla
                  </button>
                )}
              </section>
            ))}
            {data.priorArt.length === 0 && (
              <p className="empty">
                Karşılaştırılan belge yok. Belgeler adımında önceki teknik ekleyin veya metnini
                buraya yazın.
              </p>
            )}
            <details>
              <summary>Referans metni yazarak karşılaştır</summary>
              <div className="grid-form">
                <Field label="Belge adı">
                  <input
                    value={reference.label}
                    placeholder="D1"
                    onChange={(e) => setReference({ ...reference, label: e.target.value })}
                  />
                </Field>
                <Field label="İlgili metin" wide>
                  <textarea
                    rows={4}
                    value={reference.text}
                    onChange={(e) => setReference({ ...reference, text: e.target.value })}
                  />
                </Field>
                <button
                  type="button"
                  disabled={busy || !reference.label.trim() || !reference.text.trim()}
                  onClick={() =>
                    void run("Önceki teknik karşılaştırıldı", async () => {
                      await runPriorArtAnalysis(
                        projectKey,
                        {
                          reference_doc_label: reference.label.trim(),
                          reference_text: reference.text.trim(),
                        },
                        token,
                      );
                      setReference({ label: "", text: "" });
                    })
                  }
                >
                  Karşılaştır
                </button>
              </div>
            </details>
          </>
        ) : (
          <>
            <header className="work-head">
              <h1>{data.strategyPlanned ? "İstem planı" : "Neyi korumak istiyorsunuz?"}</h1>
              <p>
                {data.strategyPlanned
                  ? "İstemler bu plana göre yazılacak. İlk istemde buluşun çalışması için birlikte gereken parçalar bulunmalı."
                  : "Her seçenek yalnızca onaylı unsurlardan kuruldu."}{" "}
                Patentlenebilirlik garantisi değildir.
              </p>
            </header>
            {data.strategyWarnings.map((w) => (
              <Notice key={w} tone="wait">
                {w}
              </Notice>
            ))}
            {draft && !current && (
              <Notice tone="wait">
                Dayandığı bilgiler değiştiği için eski istemler geçersiz. Stratejiyi yeniden
                onaylayın; değişmeyen kısımlardaki kendi ifadeleriniz korunur.
              </Notice>
            )}
            {data.strategyPlanned && strategy ? (
              <ClaimPlan
                projectKey={projectKey}
                token={token}
                data={data}
                targets={strategy.targets}
                busy={busy}
                run={run}
              />
            ) : (
              <>
                {data.canPlanClaims && data.strategies.length > 0 && (
                  <div className="row">
                    <button
                      type="button"
                      className="strong"
                      disabled={busy}
                      onClick={() =>
                        void run("İstem planı yazıldı", () => planClaims(projectKey, "", token))
                      }
                    >
                      İstem planını yaz
                    </button>
                  </div>
                )}
                <fieldset className="strategies">
                  <legend className="visually-hidden">Koruma stratejisi</legend>
                  {data.strategies.map((s) => {
                    const independent = independentTargets(s.targets);
                    return (
                      <label key={s.alternative_id} className="strategy">
                        <input
                          type="radio"
                          name="strategy"
                          checked={s.alternative_id === strategy?.alternative_id}
                          onChange={() => setPicked(s.alternative_id)}
                        />
                        <span>
                          <strong>{s.label.replace(/\s*\(.*\)$/, "")}</strong>
                          <small>{s.rationale}</small>
                          <span className="targets">
                            {s.targets.map((t) => (
                              <span
                                key={t.target_id}
                                className={
                                  independent.has(t.target_id) ? "target" : "target target-child"
                                }
                              >
                                <em>
                                  {independent.has(t.target_id)
                                    ? "Bağımsız istem"
                                    : "Bağımlı istem"}
                                </em>
                                {t.element_ids.map((id) => names.get(id) ?? id).join(" + ") ||
                                  t.title}
                              </span>
                            ))}
                          </span>
                        </span>
                      </label>
                    );
                  })}
                </fieldset>
              </>
            )}
            {data.strategies.length === 0 && <p className="empty">Önerilecek onaylı unsur yok.</p>}
          </>
        )}
      </div>

      {view !== "claim" ? (
        <Decision
          title="Koruma stratejisi"
          blockers={
            pending.length
              ? [`Önce şu terimleri onaylayın: ${pending.map((e) => e.canonical_name).join(", ")}`]
              : []
          }
          action={
            strategy && {
              label: draft
                ? "Stratejiyi onayla, istemleri yenile"
                : "Stratejiyi onayla, istemleri yaz",
              disabled: busy,
              onClick: () =>
                void run("Strateji onaylandı ve istemler yazıldı", () =>
                  assembleClaims(projectKey, strategy.targets, token),
                ).then((ok) => ok && onAssembled()),
            }
          }
        >
          {strategy && (
            <p>
              {!data.strategyPlanned && `Seçili: ${strategy.label.replace(/\s*\(.*\)$/, "")}. `}
              Onayınızla {strategy.targets.length} istem yazılır.
            </p>
          )}
        </Decision>
      ) : (
        <Decision
          title="İstemler"
          approved={
            draft?.status === "approved" && draft.approved_by
              ? { by: draft.approved_by, version: draft.version_number }
              : null
          }
          blockers={
            draft?.validation_summary.passed === false
              ? [`${Math.max(failing.size, 1)} istemde düzeltilmesi gereken yer var.`]
              : []
          }
          action={{
            label: draft?.status === "approved" ? "Tarifnameye geç" : "İstemleri onayla",
            onClick: () => onApprove(paraphrase),
            disabled: busy,
          }}
        >
          <p>
            {draft?.claims.length} istem.{" "}
            {draft?.validation_summary.passed !== false &&
              "Numara, bağımlılık, kaynak ve terim kontrollerinden geçti."}
          </p>
          <label className="check">
            <input
              type="checkbox"
              checked={paraphrase}
              onChange={(e) => setParaphrase(e.target.checked)}
            />
            Alternatif ifadeler de öner
          </label>
        </Decision>
      )}
    </>
  );
}
