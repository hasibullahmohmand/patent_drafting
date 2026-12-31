"use client";
// New-run upload screen: four independent, initially empty upload cards. The document role comes from the card, the title
// from the filename, and every upload is classified confidential (local only) - no classification/title/role controls.
// External processing needs the explicit, recorded declaration under "Geliştirici Ayarları"; the backend enforces it.
import React, { useState } from "react";
import { API_BASE, apiGet, apiUpload } from "../lib/api";
import { DocumentPreview } from "./StageViews";
import { ErrorBox } from "./ui";

type Card = { key: string; role: string; title: string; hint: string; accept: string; types: string; required?: boolean; multiple?: boolean };
const CARDS: Card[] = [
  { key: "bbf", role: "invention_disclosure_form", title: "Buluş Bildirim Formu (BBF)", hint: "Buluşun ana kaynak metni", accept: ".pdf,.docx,.txt,.md", types: "PDF, DOCX, TXT, MD", required: true },
  { key: "research", role: "research_report", title: "Araştırma Raporu", hint: "Önceki teknik araştırma raporu", accept: ".pdf,.docx,.txt,.md", types: "PDF, DOCX, TXT, MD", multiple: true },
  { key: "drawings", role: "technical_drawings", title: "Teknik Görseller", hint: "Teknik çizimler ve görseller", accept: ".pdf,.png,.jpg,.jpeg", types: "PDF, PNG, JPG", multiple: true },
  { key: "qa", role: "inventor_qa", title: "Buluş Soru-Cevapları", hint: "İsteğe bağlı mucit yanıtları", accept: ".pdf,.docx,.txt,.md", types: "PDF, DOCX, TXT, MD", multiple: true },
];
const CLASSIFICATION = "corporate_confidential"; // default: processed locally, never sent to external models
const AUTH_STATEMENT = "Bu belgeler kendi yüklediğim kamuya açık veya sentetik test belgeleridir; harici işlemeye izin veriyorum";

function UploadCard({ card, docs, busy, onFiles, onPreview, onRemove }: {
  card: Card; docs: any[]; busy: boolean; onFiles: (c: Card, f: FileList | null) => void; onPreview: (d: any) => void; onRemove: (c: Card, d: any) => void;
}) {
  const [over, setOver] = useState(false);
  const inputId = `up-${card.key}`;
  return (
    <div className="upcard">
      <div className="upcard-head">
        <b>{card.title}</b>
        <span className={card.required ? "up-req" : "up-opt"}>{card.required ? "zorunlu" : "isteğe bağlı"}</span>
      </div>
      <div className="muted upcard-hint">{card.hint}</div>
      <label htmlFor={inputId} className={`dropzone ${over ? "over" : ""} ${busy ? "busy" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); if (!busy) onFiles(card, e.dataTransfer.files); }}>
        <span className="dz-icon">⇪</span>
        <span>{busy ? "Yerel olarak işleniyor…" : "Dosyayı buraya sürükleyin veya tıklayıp seçin"}</span>
        <span className="muted dz-types">{card.types}</span>
      </label>
      <input id={inputId} type="file" hidden accept={card.accept} multiple={!!card.multiple} disabled={busy}
        onChange={(e) => { onFiles(card, e.target.files); e.currentTarget.value = ""; }} />
      {docs.length > 0 && (
        <ul className="upfiles">
          {docs.map((d) => (
            <li key={d.document_id}>
              <span className="upname" title={d.filename}>{d.filename}</span>
              <span className="muted">{d.counts?.pages ? `${d.counts.pages} sf · ` : ""}{d.counts?.images ?? 0} görsel</span>
              <button onClick={() => onPreview(d)}>Önizle</button>
              <button className="danger" onClick={() => onRemove(card, d)}>Kaldır</button>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export function UploadPanel({ onStart, busy, health }: { onStart: (req: any) => void; busy: boolean; health: any }) {
  const [files, setFiles] = useState<Record<string, any[]>>({});
  const [patentId, setPatentId] = useState("");
  const [mode, setMode] = useState<"local" | "openrouter">("local");
  const [authorized, setAuthorized] = useState(false);
  const [authName, setAuthName] = useState("");
  const [declared, setDeclared] = useState<"public_authorized" | "synthetic">("public_authorized");
  const [elementPolicy, setElementPolicy] = useState("interrupt");
  const [selectionPolicy, setSelectionPolicy] = useState("interrupt");
  const [preview, setPreview] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [upBusy, setUpBusy] = useState<string | null>(null);

  const upload = async (card: Card, list: FileList | null) => {
    if (!list?.length) return;
    setUpBusy(card.key); setErr(null);
    try {
      const added: any[] = [];
      for (const f of Array.from(card.multiple ? list : [list[0]])) {
        const form = new FormData();
        form.append("file", f); form.append("role", card.role); form.append("data_classification", CLASSIFICATION); form.append("title", f.name);
        added.push(await apiUpload("/api/documents", form));
      }
      setFiles((cur) => ({ ...cur, [card.key]: card.multiple ? [...(cur[card.key] ?? []), ...added] : added }));
    } catch (e: any) { setErr(e.message); }
    setUpBusy(null);
  };
  const remove = async (card: Card, d: any) => {
    setErr(null);
    try {
      const res = await fetch(`${API_BASE}/api/documents/${d.document_id}`, { method: "DELETE" });
      if (!res.ok && res.status !== 404) throw new Error(`Kaldırılamadı (${res.status})`);
      setFiles((cur) => ({ ...cur, [card.key]: (cur[card.key] ?? []).filter((x) => x.document_id !== d.document_id) }));
      if (preview?.document_id === d.document_id) setPreview(null);
    } catch (e: any) { setErr(e.message); }
  };
  const showPreview = (d: any) => apiGet(`/api/documents/${d.document_id}`).then(setPreview).catch((e) => setErr(e.message));

  const all = CARDS.flatMap((c) => files[c.key] ?? []);
  const hasBbf = (files.bbf ?? []).length > 0;
  const authOk = authorized && authName.trim().length > 0;
  const blocker = !hasBbf ? "İşleme başlamak için Buluş Bildirim Formu (BBF) yükleyin."
    : mode === "local" ? "Belgeler yerel olarak işlendi ve önizlenebilir. Bu kurulumda yerel üretici model yüklü değil; taslak üretimi için yetkili harici işleme gerekir."
    : !authOk ? "Gizli şirket belgeleri harici modellere gönderilmez. Yalnızca kendi yüklediğiniz kamuya açık veya sentetik test belgeleri için beyanı onaylayıp adınızı girin."
    : !health?.external_calls_enabled ? "Bu sunucuda harici model çağrıları kapalı (ARIES_ALLOW_EXTERNAL_CALLS=1 ile başlatın). Kayıtlı çalıştırmaları üst menüden açabilirsiniz."
    : null;

  const process = () => onStart({
    source_type: "documents", document_ids: all.map((d) => d.document_id), exclude_family: patentId.trim() || null,
    element_policy: elementPolicy, selection_policy: selectionPolicy, execution_mode: mode,
    authorization: mode === "openrouter" && authOk ? { name: authName.trim(), statement: AUTH_STATEMENT, declared_classification: declared } : null,
  });

  return (
    <div className="upload-screen">
      <h2>Belge Yükleme</h2>
      <p className="muted">Belgeler yerel olarak işlenir (PyMuPDF, python-docx, yerel OCR). Gizli belgeler harici modellere gönderilmez.</p>
      <div className="upgrid">
        {CARDS.map((c) => (
          <UploadCard key={c.key} card={c} docs={files[c.key] ?? []} busy={upBusy === c.key} onFiles={upload} onPreview={showPreview} onRemove={remove} />
        ))}
      </div>

      <div className="upcard up-patent">
        <label htmlFor="patent-id"><b>Patent / Buluş No</b> <span className="muted">(sızıntı koruması için)</span></label>
        <input id="patent-id" type="text" placeholder="Örn. P9102" value={patentId} onChange={(e) => setPatentId(e.target.value)} />
        <span className="muted">Bu patent ailesine ait geçmiş tanımlar bilgi tabanı aramasından çıkarılır.</span>
      </div>

      <ErrorBox error={err} />
      {preview && <DocumentPreview doc={preview} onClose={() => setPreview(null)} />}

      <details className="coll dev-settings">
        <summary>Geliştirici Ayarları</summary>
        <div className="coll-body">
          <div className="row">
            <label><input type="radio" checked={mode === "local"} onChange={() => setMode("local")} /> Yerel model</label>
            <label><input type="radio" checked={mode === "openrouter"} onChange={() => setMode("openrouter")} /> OpenRouter (yalnızca yetkili harici işleme · {health?.default_model ?? "–"})</label>
          </div>
          {mode === "openrouter" && (
            <div className="auth-box">
              <label><input type="checkbox" checked={authorized} onChange={(e) => setAuthorized(e.target.checked)} /> {AUTH_STATEMENT}.</label>
              <div className="row">
                <label>Belge türü:</label>
                <select value={declared} onChange={(e) => setDeclared(e.target.value as any)}>
                  <option value="public_authorized">kamuya açık</option>
                  <option value="synthetic">sentetik</option>
                </select>
                <label>Onaylayan:</label>
                <input type="text" placeholder="Ad Soyad" value={authName} onChange={(e) => setAuthName(e.target.value)} />
              </div>
              <span className="muted">Beyan, zaman damgasıyla oturum kaydına yazılır. Şirket içi gizli belgeler için kullanmayın.</span>
            </div>
          )}
          <div className="row">
            <label>Eleman onayı:</label>
            <select value={elementPolicy} onChange={(e) => setElementPolicy(e.target.value)}>
              <option value="interrupt">manuel onay (inceleyen karar verir)</option>
              <option value="auto">otomatik (insan incelemesi değil olarak etiketlenir)</option>
            </select>
            <label>Tanım seçimi:</label>
            <select value={selectionPolicy} onChange={(e) => setSelectionPolicy(e.target.value)}>
              <option value="interrupt">manuel onay (AI önerisi kullanılabilir)</option>
              <option value="ai_recommendation">AI önerisi (uzman incelemesi değil olarak etiketlenir)</option>
            </select>
          </div>
        </div>
      </details>

      {blocker && <div className="banner warn">{blocker}</div>}
      <div className="up-actions">
        <button className="primary big" disabled={!!blocker || busy} onClick={process}>Belgeleri İşle</button>
      </div>
    </div>
  );
}
