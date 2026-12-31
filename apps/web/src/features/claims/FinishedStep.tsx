"use client";

import { useState } from "react";
import { SpecificationText } from "@/components/SpecificationText";
import { api, message } from "@/lib/api";
import type { DraftState } from "@/lib/types";

export function FinishedStep({ id, state, onShared, onReview }: { id: string; state: DraftState; onShared: () => void; onReview: () => void }) {
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);

  async function share() {
    if (!window.confirm("Bu projenin onaylı tanımları diğer projelerde de görünecek. Buluş henüz gizliyse eklemeyin. Devam edilsin mi?")) return;
    setBusy(true);
    try {
      const { shared } = await api.share(id);
      setNote(`${shared} tanım kurumsal hafızaya eklendi.`);
      onShared();
    } catch (problem) {
      setNote(message(problem));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section>
      <p className="says">{state.specification_approved ? "İstem ve tarifname denetimleri tamamlandı, uzman onayı kaydedildi. Taslak hazır." : "Bu eski taslağın son denetimi ve tarifname onayı henüz tamamlanmamış."}</p>
      <div className="actions left">
        {state.specification_approved ? <>
          <a className="primary" href={api.wordUrl(id)}>Word olarak indir</a>
          <button type="button" className="secondary" disabled={busy} onClick={() => void share()}>{busy ? "Ekleniyor…" : "Kurumsal hafızaya ekle"}</button>
        </> : <button type="button" className="primary" onClick={onReview}>İstem denetimini başlat</button>}
        <span className="small" role="status">{note}</span>
      </div>
      <article className="paper"><SpecificationText sections={state.specification ?? []} /></article>
    </section>
  );
}
