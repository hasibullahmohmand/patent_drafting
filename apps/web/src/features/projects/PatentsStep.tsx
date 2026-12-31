"use client";

import { useState } from "react";
import type { Answer } from "@/lib/api";
import type { DraftState } from "@/lib/types";

const FIRST = 5;

/** The expert chooses the earlier patents whose definitions are looked at first. */
export function PatentsStep({ state, onAnswer }: { state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const [itself, setItself] = useState<string[]>([]); // the published patent of this invention, in a trial
  const patents = (state.patents ?? []).filter((patent) => !itself.includes(patent.code));
  const codes = patents.map((patent) => patent.code);
  const before = (state.chosen_patents ?? []).filter((code) => codes.includes(code));
  // A patent with a record for every part, far before the second one, is probably this invention itself.
  const total = state.elements?.length ?? 0;
  const suspect = total >= 5 && patents.length > 1 && patents[0].parts.length >= 0.9 * total && patents[1].parts.length <= 0.8 * total ? patents[0] : undefined;
  const [chosen, setChosen] = useState<string[]>(before.length ? before : codes.slice(0, FIRST));
  const count = codes.filter((code) => chosen.includes(code)).length;
  const [everywhere, setEverywhere] = useState(false);
  const [sending, setSending] = useState(false);

  async function send() {
    setSending(true);
    await onAnswer({ step: "patents", answer: { chosen: everywhere ? [] : codes.filter((code) => chosen.includes(code)), itself } });
    setSending(false);
  }

  return (
    <section>
      <p className="says">
        Tanımlar nereden aransın? Buluşa en çok benzeyen <strong>{patents.length} eski patenti</strong> aşağıda bulabilirsiniz.
      </p>
      <div className="scopes" role="radiogroup" aria-label="Tanımlar nereden aransın?">
        <label className={everywhere ? "" : "on"}>
          <input type="radio" name="where" checked={!everywhere} onChange={() => setEverywhere(false)} />
          <span><strong>Benzer patentler</strong><br />Seçtiğiniz patentlerin tanımları gelir. Tanım ekranında tüm veritabanına da geçebilirsiniz.</span>
        </label>
        <label className={everywhere ? "on" : ""}>
          <input type="radio" name="where" checked={everywhere} onChange={() => setEverywhere(true)} />
          <span><strong>Tüm veritabanı</strong><br />Patent seçmeden, bütün kurumsal kayıtlarda aranır.</span>
        </label>
      </div>
      {suspect && <p className="warning">{suspect.code} ({suspect.title}) unsurların {suspect.parts.length === total ? "hepsiyle" : "neredeyse hepsiyle"} eşleşti, bu buluşun yayımlanmış patenti olabilir. Öyleyse{" "}
        <button type="button" className="link" onClick={() => setItself((old) => [...old, suspect.code])}>{suspect.code} kullanılmasın</button>, yoksa sistem hazır tanımları bulur.</p>}
      {!everywhere && <><div className="table-wrap">
        <table className="grid">
          <thead><tr><th><span className="sr-only">Seç</span></th><th>Sıra</th><th>Kod</th><th>Patent</th><th>Kayıt bulunan unsurlar</th></tr></thead>
          <tbody>
            {patents.map((patent, index) => (
              <tr key={patent.code} className={chosen.includes(patent.code) ? "" : "off"}>
                <td><input type="checkbox" aria-label={`${patent.code} kullanılsın`} checked={chosen.includes(patent.code)}
                  onChange={(e) => setChosen((old) => e.target.checked ? [...old, patent.code] : old.filter((code) => code !== patent.code))} /></td>
                <td className="number">{index + 1}</td>
                <td className="small">{patent.code}</td>
                <td className="text"><strong>{patent.title}</strong><br /><button type="button" className="link small" title="Yayımlanmış bir patentle deneme yapıyorsanız kullanın" onClick={() => setItself((old) => [...old, patent.code])}>Bu, buluşun kendisi</button></td>
                <td className="text">{patent.parts.join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <button type="button" className="secondary" onClick={() => setChosen(codes.slice(0, FIRST))}>İlk {Math.min(FIRST, codes.length)} patenti seç</button></>}
      {itself.length > 0 && <p className="hint">{itself.join(", ")} bu buluşun kendisi. Tanımları hiçbir aramada kullanılmayacak. <button type="button" className="link small" onClick={() => setItself([])}>Geri al</button></p>}
      <footer className="actions">
        <button type="button" className="primary" disabled={sending || (!everywhere && count === 0)} onClick={() => void send()}>
          {everywhere ? "Tüm veritabanında ara" : `Seçilen ${count} patentte ara`}
        </button>
      </footer>
    </section>
  );
}
