"use client";

import { useEffect, useState } from "react";
import {
  advanceWorkflow,
  listNearestPatents,
  runCorporateRetrieval,
  type NearestPatent,
} from "@/lib/api";
import type { WorkspaceData } from "./workspaceData";
import { Field, type RunAction } from "./WorkspacePanels";

/** Where the corporate search looks and what it compares; starts from the last search. */
export function SearchSettings({
  projectKey,
  token,
  data,
  busy,
  run,
}: {
  projectKey: string;
  token?: string;
  data: WorkspaceData;
  busy: boolean;
  run: RunAction;
}) {
  const last = data.runs[0]?.query_payload;
  const [where, setWhere] = useState(
    last?.search_scope === "nearest" || !last?.search_scope
      ? `nearest-${last?.patent_count === 5 ? 5 : 10}`
      : last.search_scope,
  );
  const scope = where.startsWith("nearest") ? "nearest" : where === "all" ? "all" : "chosen";
  const [picked, setPicked] = useState<string[]>(
    (last?.selected_patents ?? []).map((p) => p.file_name),
  );
  const [listed, setListed] = useState<NearestPatent[]>();
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (scope !== "chosen" || listed) return;
    listNearestPatents(projectKey, token)
      .then((r) => setListed(r.patents))
      .catch(() => setFailed(true));
  }, [scope, listed, projectKey, token]);
  const [representation, setRepresentation] = useState<"A" | "B" | "C">(
    data.runs[0]?.representation_type ?? "B",
  );
  return (
    <div className="search-settings">
      <Field label="Nerede aransın?">
        <select value={where} onChange={(e) => setWhere(e.target.value)}>
          <option value="nearest-10">Buluşa en benzer 10 patent (önerilen)</option>
          <option value="nearest-5">Buluşa en benzer 5 patent</option>
          <option value="chosen">Kendi seçtiğim patentler</option>
          <option value="all">Bütün veritabanı</option>
        </select>
      </Field>
      {scope === "chosen" && (
        <fieldset className="patent-picks">
          <legend>Unsur listenize en çok benzeyen patentler</legend>
          {failed && <p className="empty">Patent listesi alınamadı.</p>}
          {!listed && !failed && <p className="empty">Patentler sıralanıyor…</p>}
          {(listed ?? []).map((p) => (
            <label key={p.file_name}>
              <input
                type="checkbox"
                checked={picked.includes(p.file_name)}
                onChange={() =>
                  setPicked(
                    picked.includes(p.file_name)
                      ? picked.filter((x) => x !== p.file_name)
                      : [...picked, p.file_name],
                  )
                }
              />
              <span title={p.element_names.join(", ")}>
                {p.rank}. {p.title || p.file_name}
                <small>
                  {p.file_name.replace(/\.xlsx$/i, "")}
                  {p.shared_elements.length > 0 && `, ortak: ${p.shared_elements.join(", ")}`}
                </small>
              </span>
            </label>
          ))}
        </fieldset>
      )}
      <Field label="Neyle karşılaştırılsın?">
        <select
          value={representation}
          onChange={(e) => setRepresentation(e.target.value as "A" | "B" | "C")}
        >
          <option value="A">Yalnızca tanım</option>
          <option value="B">Unsur adı ve tanım</option>
          <option value="C">Ad, tanım ve patentin bağlamı</option>
        </select>
      </Field>
      <button
        type="button"
        disabled={busy || (scope === "chosen" && picked.length === 0)}
        onClick={() =>
          void run("Kurumsal kayıtlar yeniden arandı", async () => {
            await runCorporateRetrieval(projectKey, token, representation, {
              scope,
              patentCount: where === "nearest-5" ? 5 : 10,
              patents: picked,
            });
            // Proposed definitions are written from the records found.
            await advanceWorkflow(
              projectKey,
              {
                paraphrase_claims: false,
                paraphrase_specification: false,
                acknowledge_critic: false,
              },
              token,
            );
          })
        }
      >
        Yeniden ara
      </button>
    </div>
  );
}
