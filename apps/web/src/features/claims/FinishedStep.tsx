"use client";

import { useState } from "react";
import { SpecificationText } from "@/components/SpecificationText";
import { api, message } from "@/lib/api";
import type { DraftState } from "@/lib/types";

export function FinishedStep({ id, state, onShared }: { id: string; state: DraftState; onShared: () => void }) {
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
      <p className="says">Taslak hazır. <span className="todo">[UZMAN]</span> ile başlayan yerleri siz doldurmalısınız; sorun ve amaç bölümlerini model yazdı, kontrol edin.</p>
      <div className="actions left">
        <a className="primary" href={api.wordUrl(id)}>Word olarak indir</a>
        <button type="button" className="secondary" disabled={busy} onClick={() => void share()}>{busy ? "Ekleniyor…" : "Kurumsal hafızaya ekle"}</button>
        <span className="small" role="status">{note}</span>
      </div>
      <article className="paper"><SpecificationText sections={state.specification ?? []} /></article>
    </section>
  );
}
