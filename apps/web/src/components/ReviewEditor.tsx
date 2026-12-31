"use client";

import { Fragment, useState } from "react";
import type { EvidenceNote, Review, ReviewResolution } from "@/lib/types";

const CHECKED = "Uzman kontrol etti ve doğru buldu.";

export function ReviewEditor({ review, resolutions, onResolutions }: {
  review?: Review; resolutions: ReviewResolution[]; onResolutions: (items: ReviewResolution[]) => void;
}) {
  const [open, setOpen] = useState(""); // the finding whose reason is written, only one at a time
  if (!review) return <p className="warning">Bu taslağın son denetimi henüz tamamlanmadı.</p>;
  const update = (id: string, patch: Partial<ReviewResolution>) => {
    const old = resolutions.find((item) => item.issue_id === id) ?? { issue_id: id, evidence: "", reason: "" };
    onResolutions([...resolutions.filter((item) => item.issue_id !== id), { ...old, ...patch }]);
  };
  return <div aria-label="Kaynak ve tutarlılık denetimi">
    {review.passed && <p className="badge good">Son denetimde açık sorun kalmadı</p>}
    {!review.checked && <p className="problem">Kaynak denetimi tamamlanamadı. Yeniden denetleyerek devam edin.</p>}
    {review.issues.length > 0 && <>
      <p className="hint"><strong>{review.issues.length} uyarı.</strong> Metni düzeltin. Denetçi yanılıyorsa <strong>Doğru</strong> sütununu işaretleyin.</p>
      <div className="table-wrap"><table className="grid sheet notes">
        <thead><tr><th title="Kontrol ettim, metin doğru">Doğru</th><th>Yer</th><th className="wide">Uyarı</th><th>Metindeki ifade</th><th><span className="sr-only">Ayrıntı</span></th></tr></thead>
        <tbody>{review.issues.map((issue) => {
          const resolution = resolutions.find((item) => item.issue_id === issue.id) ?? issue.resolution;
          const checked = (resolution?.reason ?? "").trim().length >= 10;
          return <Fragment key={issue.id}>
            <tr className={checked || issue.resolved ? "off" : ""}>
              <td>{issue.resolvable
                ? <input type="checkbox" aria-label={`${issue.location}: kontrol ettim, doğru`} checked={checked}
                    onChange={(e) => update(issue.id, e.target.checked ? { reason: CHECKED } : { reason: "", evidence: "" })} />
                : <span className="problem" title="Bu uyarı geçilemez, metin düzeltilmeli">düzeltin</span>}</td>
              <td>{issue.location}</td>
              <td className="wide wrap">{issue.explanation}</td>
              <td className="cut muted" title={issue.quote}>{issue.quote}</td>
              <td>{issue.resolvable && <button type="button" className="link" aria-expanded={open === issue.id} onClick={() => setOpen(open === issue.id ? "" : issue.id)}>{open === issue.id ? "Kapat" : "Gerekçe"}</button>}</td>
            </tr>
            {open === issue.id && <tr className="more"><td colSpan={5}>
              <p className="muted">“{issue.quote}”</p>
              <label className="field"><span>Gerekçe (isteğe bağlı)</span>
                <textarea rows={2} value={resolution?.reason ?? ""} maxLength={2000} onChange={(e) => update(issue.id, { reason: e.target.value })} /></label>
              <label className="field"><span>Kaynak cümlesi ({issue.source_scope === "specification" ? "tarifnameden" : "buluş metninden"} aynen, isteğe bağlı)</span>
                <textarea rows={2} value={resolution?.evidence ?? ""} maxLength={10000} onChange={(e) => update(issue.id, { evidence: e.target.value })} /></label>
            </td></tr>}
          </Fragment>;
        })}</tbody>
      </table></div>
    </>}
  </div>;
}

export function EvidenceEditor({ stored, notes, onChange, background = false }: {
  stored: EvidenceNote[]; notes: EvidenceNote[]; onChange: (items: EvidenceNote[]) => void; background?: boolean;
}) {
  const update = (index: number, patch: Partial<EvidenceNote>) => onChange(notes.map((item, i) => i === index ? { ...item, ...patch } : item));
  return <details className="records">
    <summary>Doğruladığınız ek kaynak bilgisi {stored.length ? `(${stored.length} kayıtlı)` : ""}</summary>
    <p className="small muted">Yalnızca belge veya buluşçu yanıtıyla doğruladığınız bilgiyi ve kaynağını yazın. Önceki teknik bilgisi, yeni buluşun özelliği için kanıt olarak kullanılmaz.</p>
    {stored.map((item, index) => <div key={index}><strong>{item.source}</strong> · {item.kind === "prior_art" ? "Önceki teknik" : "Güncel buluş"}<p className="quote">{item.text}</p></div>)}
    {notes.map((item, index) => <div key={index} className="card">
      <label className="field"><span>Kaynak adı ve yeri</span><input value={item.source} maxLength={500} onChange={(e) => update(index, { source: e.target.value })} placeholder="Belge adı, sayfa veya buluşçu yanıtı" /></label>
      {background && <label className="field"><span>Bilgi türü</span><select value={item.kind} onChange={(e) => update(index, { kind: e.target.value as EvidenceNote["kind"] })}>
        <option value="current_invention">Güncel buluş</option><option value="prior_art">Önceki teknik</option>
      </select></label>}
      <label className="field"><span>Doğrulanan kaynak bilgisi</span><textarea rows={3} value={item.text} maxLength={10000} onChange={(e) => update(index, { text: e.target.value })} /></label>
      <button type="button" className="link" onClick={() => onChange(notes.filter((_, i) => i !== index))}>Ek bilgiyi çıkar</button>
    </div>)}
    <button type="button" className="secondary" onClick={() => onChange([...notes, { source: "", text: "", kind: "current_invention" }])}>+ Kaynak bilgisi ekle</button>
  </details>;
}
