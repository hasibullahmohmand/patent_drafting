"use client";

import { useState } from "react";
import { planClaims } from "@/lib/api";
import type { WorkspaceData } from "./workspaceData";
import { Field, type RunAction } from "./WorkspacePanels";

type Target = WorkspaceData["strategies"][number]["targets"][number];

/** "İstem 1", "İstem 1 veya 3" for the claims a planned claim builds on. */
const parentsText = (target: Target, number: Map<string, number>) =>
  target.depends_on_target_ids
    .map((id) => number.get(id))
    .filter(Boolean)
    .join(" veya ");

/** What every claim will protect, before a single claim is written. */
export function ClaimPlan({
  projectKey,
  token,
  data,
  targets,
  busy,
  run,
}: {
  projectKey: string;
  token?: string;
  data: WorkspaceData;
  targets: Target[];
  busy: boolean;
  run: RunAction;
}) {
  const [wish, setWish] = useState("");
  const elements = new Map((data.analysis?.snapshot.elements ?? []).map((e) => [e.element_id, e]));
  const number = new Map(targets.map((t, i) => [t.target_id, i + 1]));
  const chips = (ids: string[]) => (
    <span className="plan-parts">
      {ids.map((id) => (
        <span key={id} className="plan-part">
          {elements.get(id)?.canonical_name ?? id}
          {elements.get(id)?.reference_numbers[0] && (
            <small>{elements.get(id)?.reference_numbers[0]}</small>
          )}
        </span>
      ))}
    </span>
  );
  return (
    <>
      <ol className="plan">
        {targets.map((t) => {
          const distinct = t.characterizing_element_ids ?? [];
          const base = t.element_ids.filter((id) => !distinct.includes(id));
          return (
            <li key={t.target_id} className={t.is_independent_target ? "plan-main" : undefined}>
              <span className="place">{number.get(t.target_id)}</span>
              <div>
                <h3>{t.title}</h3>
                <p className="hint">
                  {t.is_independent_target
                    ? "Bağımsız istem"
                    : `İstem ${parentsText(t, number)} üzerine`}
                  {t.alternative_group && ". Aynı işin başka bir seçeneği"}
                  {t.rationale && `. ${t.rationale}`}
                </p>
                {t.is_independent_target ? (
                  <dl>
                    {base.length > 0 && (
                      <>
                        <dt>Bilinen bölüm</dt>
                        <dd>{chips(base)}</dd>
                      </>
                    )}
                    <dt>Buluşu ayıran bölüm</dt>
                    <dd>{chips(distinct)}</dd>
                  </dl>
                ) : (
                  chips(t.element_ids)
                )}
                {(t.features ?? []).length > 0 && (
                  <ul className="plain">
                    {t.features?.map((f) => (
                      <li key={f.text}>
                        {f.text}
                        {f.quotes[0] && (
                          <details>
                            <summary>Kaynağı</summary>
                            {f.quotes.map((q) => (
                              <blockquote key={q}>{q}</blockquote>
                            ))}
                          </details>
                        )}
                      </li>
                    ))}
                  </ul>
                )}
              </div>
            </li>
          );
        })}
      </ol>
      {data.strategyNotes.length > 0 && (
        <section className="block">
          <h2>Plan notları</h2>
          <ul className="plain">
            {data.strategyNotes.map((n) => (
              <li key={n}>{n}</li>
            ))}
          </ul>
        </section>
      )}
      <section className="block">
        <h2>Planda bir şeyi değiştirin</h2>
        <Field label="Ne farklı olsun?" wide>
          <textarea
            rows={3}
            value={wish}
            placeholder="Örnek: Yay 1. isteme girsin. 4. ve 5. istem birleşsin."
            onChange={(e) => setWish(e.target.value)}
          />
        </Field>
        <button
          type="button"
          disabled={busy || !wish.trim()}
          onClick={() =>
            void run("İstem planı düzeltildi", () =>
              planClaims(projectKey, wish.trim(), token),
            ).then((ok) => ok && setWish(""))
          }
        >
          Planı düzelt
        </button>
      </section>
    </>
  );
}
