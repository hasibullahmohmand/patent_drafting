"use client";

import { useState } from "react";
import { EvidenceEditor, ReviewEditor } from "@/components/ReviewEditor";
import type { Answer } from "@/lib/api";
import type { DraftState, EvidenceNote, ReviewResolution } from "@/lib/types";

export function SpecificationStep({ state, onAnswer }: { state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const [sections, setSections] = useState(state.specification ?? []);
  const [resolutions, setResolutions] = useState<ReviewResolution[]>([
    ...(state.claim_resolutions ?? []), ...(state.specification_resolutions ?? []),
  ]);
  const [evidence, setEvidence] = useState<EvidenceNote[]>([]);
  const [sending, setSending] = useState(false);
  async function send() {
    setSending(true);
    await onAnswer({ step: "specification", answer: sections, evidence,
      resolutions: resolutions.filter((r) => r.reason.trim().length >= 10) });
    setSending(false);
  }
  return <section>
    <p className="says">Tarifnameyi inceleyin, <strong>[UZMAN]</strong> alanlarını tamamlayın. Kaynak desteği, referanslar ve istem–tarifname uyumu kontrol edilmeden taslak tamamlanmaz.</p>
    {!state.claims_review?.passed && <ReviewEditor review={state.claims_review} resolutions={resolutions} onResolutions={setResolutions} />}
    <ReviewEditor review={state.specification_review} resolutions={resolutions} onResolutions={setResolutions} />
    <div className="table-wrap"><table className="grid sheet texts">
      <thead><tr><th>Bölüm</th><th>Paragraf</th><th className="wide">Metin (düzeltmek için tıklayın)</th></tr></thead>
      <tbody>{sections.map((section, index) => section.paragraphs.map((paragraph, position) => (
        <tr key={`${section.title}-${position}`} className={paragraph.includes("[UZMAN") ? "changed" : ""}>
          <td className="wrap">{position === 0 && <strong>{section.title}</strong>}</td>
          <td className="number">{position + 1}</td>
          <td className="wide"><textarea aria-label={`${section.title}, paragraf ${position + 1}`} value={paragraph}
            readOnly={section.title === "PARÇA REFERANSLARI" || (section.title === "ŞEKİLLERİN KISA AÇIKLAMASI" && paragraph.startsWith("Şekil "))}
            onChange={(event) => {
              setSections((old) => old.map((s, i) => i === index ? { ...s, paragraphs: s.paragraphs.map((p, j) => j === position ? event.target.value : p) } : s));
              setResolutions([]);
            }} />{position === 0 && section.warnings.map((warning) => <p key={warning} className="warning">{warning}</p>)}</td>
        </tr>)))}</tbody>
    </table></div>
    <EvidenceEditor stored={state.expert_evidence ?? []} notes={evidence} onChange={setEvidence} background />
    <footer className="actions">
      <button type="button" className="primary" disabled={sending || evidence.some((n) => n.text.trim().length < 10 || n.source.trim().length < 3)} onClick={() => void send()}>
        {sending ? "Denetleniyor…" : "Son denetimi yap ve taslağı onayla"}
      </button>
    </footer>
  </section>;
}
