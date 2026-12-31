"use client";

import { useState } from "react";
import type { Answer } from "@/lib/api";
import type { DraftState, EvidenceNote, ReviewResolution } from "@/lib/types";
import { EvidenceEditor, ReviewEditor } from "@/components/ReviewEditor";

export function ClaimsStep({ state, onAnswer }: { state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const [claims, setClaims] = useState(state.claims ?? []);
  const [sending, setSending] = useState(false);
  const [resolutions, setResolutions] = useState<ReviewResolution[]>(state.claim_resolutions ?? []);
  const [evidence, setEvidence] = useState<EvidenceNote[]>([]);
  // The findings of the review have their own table; an unknown part is reported there too.
  const listed = new Set((state.claims_review?.issues ?? []).map((issue) => `${issue.location}: ${issue.explanation} (${issue.quote})`));
  const others = (state.problems ?? []).filter((problem) => !listed.has(problem) && !(state.claims_review && problem.includes("ama bağlı olduğu")));

  async function send() {
    setSending(true);
    await onAnswer({ step: "claims", answer: claims, evidence,
      resolutions: resolutions.filter((r) => r.reason.trim().length >= 10) });
    setSending(false);
  }

  return (
    <section>
      <p className="says">
        İstemleri onayladığınız tanımlardan <strong>kelimelerini değiştirmeden</strong> kurdum ve numaraları ekledim. Son düzeltmeleri burada yapabilirsiniz.
      </p>
      {others.map((problem) => <p key={problem} className="warning">{problem}</p>)}
      <ReviewEditor review={state.claims_review} resolutions={resolutions} onResolutions={setResolutions} />
      <div className="table-wrap"><table className="grid sheet texts">
        <thead><tr><th>İstem</th><th>Bağlı</th><th className="wide">Metin (düzeltmek için tıklayın)</th></tr></thead>
        <tbody>{claims.map((claim, index) => (
          <tr key={claim.number}>
            <td className="number">{claim.number}</td>
            <td>{claim.depends_on ? `→ ${claim.depends_on}` : "bağımsız"}</td>
            <td className="wide"><textarea aria-label={`İstem ${claim.number}`} value={claim.text}
              onChange={(e) => { setClaims((old) => old.map((item, i) => (i === index ? { ...item, text: e.target.value } : item))); setResolutions([]); }} /></td>
          </tr>
        ))}</tbody>
      </table></div>
      <EvidenceEditor stored={state.expert_evidence ?? []} notes={evidence} onChange={setEvidence} />
      <footer className="actions">
        <button type="button" className="primary" disabled={sending || claims.some((claim) => !claim.text.trim()) || evidence.some((n) => n.text.trim().length < 10 || n.source.trim().length < 3)} onClick={() => void send()}>
          İstemleri denetle ve onayla
        </button>
      </footer>
    </section>
  );
}
