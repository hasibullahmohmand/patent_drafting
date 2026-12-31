"use client";

import { useState } from "react";
import { Records } from "@/features/sources/Records";
import { api, message, type Answer } from "@/lib/api";
import type { DraftState, Suggestion } from "@/lib/types";

interface Choice {
  text: string;
  skipped: boolean;
  warnings: string[];
  source_ids: string[];
}

/** The program writes these sentences to the model; the expert only needs the first part. */
const forExpert = (problem: string) => problem.replace(/\s*(Bunları çıkar|Cümle değil, isim tamlaması yaz).*$/, "");

const UNCHANGED = "Model farklı bir metin yazamadı.";

/** "… taşıyan gövde" -> "… taşıyan en az bir gövde", or nothing if a number is already there. */
function withAtLeast(text: string, name: string) {
  const start = text.trimEnd().toLocaleLowerCase("tr").lastIndexOf(name.toLocaleLowerCase("tr"));
  if (start < 0 || start + name.length !== text.trimEnd().length) return undefined;
  if (/(en az \S+|tek|bir|iki|üç|dört)\s*$/i.test(text.slice(0, start))) return undefined;
  return `${text.slice(0, start)}en az bir ${text.slice(start)}`;
}

const EMPTY: Choice = { text: "", skipped: false, warnings: [], source_ids: [] };

type Scope = "chosen" | "all";
const SCOPES: { key: Scope; label: string }[] = [
  { key: "chosen", label: "Benzer patentler" },
  { key: "all", label: "Tüm veritabanı" },
];

export function DefinitionsStep({ id, state, onAnswer }: { id: string; state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const suggestions = state.suggestions ?? [];
  const [choices, setChoices] = useState<Record<string, Choice>>(() =>
    Object.fromEntries((state.definitions ?? []).map((item) => [item.name, { ...EMPTY, text: item.text, source_ids: item.source_ids ?? [] }])));
  const [current, setCurrent] = useState(0);
  const [own, setOwn] = useState<Record<string, Pick<Suggestion, "options" | "problems">>>({});  // written for this invention on request
  const [scope, setScope] = useState<Scope>("chosen");
  const [direction, setDirection] = useState("");
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");
  const [refused, setRefused] = useState<{ text: string; warnings: string[] }>();

  const suggestion = suggestions[current];
  if (!suggestion) return null;
  const choice = choices[suggestion.name] ?? EMPTY;
  const decided = (name: string) => !!choices[name]?.skipped || !!choices[name]?.text.trim();
  const count = suggestions.filter((item) => decided(item.name)).length;
  const answer = suggestions.filter((item) => !choices[item.name]?.skipped && choices[item.name]?.text.trim())
    .map((item) => ({ name: item.name, text: choices[item.name].text.trim(), source_ids: choices[item.name].source_ids }));

  const set = (values: Partial<Choice>) => setChoices((old) => ({ ...old, [suggestion.name]: { ...EMPTY, ...old[suggestion.name], ...values } }));
  const show = (index: number) => { setCurrent(index); setDirection(""); setError(""); setRefused(undefined); };

  async function writeOwn() {
    const name = suggestion.name;
    setBusy("own");
    setError("");
    try {
      const result = await api.suggest(id, name);
      setOwn((old) => ({ ...old, [name]: result }));
    } catch (problem) {
      setError(message(problem));
    }
    setBusy("");
  }

  async function rewrite() {
    const { name } = suggestion;
    setBusy("rewrite");
    setError("");
    setRefused(undefined);
    try {
      const result = await api.rewrite(id, name, choice.text, direction);
      setDirection("");
      if (result.is_safe) setChoices((old) => ({ ...old, [name]: { ...old[name], text: result.text, warnings: result.warnings, skipped: false } }));
      else setRefused(result);
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy("");
    }
  }

  /** The expert still reads and approves; this only saves a click per part. */
  const first = (item: Suggestion) => item.options.find((option) => !option.scope && !option.warnings.length) ?? item.options.find((option) => !option.scope) ?? item.options[0];
  const open = suggestions.filter((item) => !decided(item.name) && first(item));
  function takeFirst() {
    setChoices((old) => ({ ...old, ...Object.fromEntries(open.map((item) => {
      const option = first(item);
      return [item.name, { text: option.text, skipped: false, warnings: option.warnings, source_ids: option.source_ids ?? [] }];
    })) }));
  }

  async function send() {
    setBusy("send");
    await onAnswer({ step: "definitions", answer });
    setBusy("");
  }

  const inScope = (key: Scope) => suggestion.options.filter((option) => !option.scope || !suggestion.patents?.length || option.scope === key);

  return (
    <section>
      <div className="chips" role="tablist" aria-label="Unsurlar">
        {suggestions.map((item, index) => (
          <button key={item.name} type="button" role="tab" aria-selected={index === current}
            className={`chip ${index === current ? "current" : ""} ${decided(item.name) ? "decided" : ""}`} onClick={() => show(index)}>
            {decided(item.name) ? "✓ " : ""}{item.name}
          </button>
        ))}
      </div>

      <h2 className="element-title">{suggestion.name}</h2>
      <p className="quote">{suggestion.element.evidence}</p>
      {suggestion.problems.map((problem) => <p key={problem} className="problem">⚠ {forExpert(problem)}</p>)}

      {suggestion.options.some((option) => option.scope) && suggestion.options.some((option) => !option.scope)
        ? <p className="small muted">İlk öneriler bu buluşa göre, kurumsal ifade biçimiyle yazıldı. Sonrakiler eski patentlerdeki tanımların kendisidir.</p>
        : suggestion.records.length > 0
        ? <p className="small muted">Önce kurumsal tanım adayları sunuldu. Birini seçip güncel buluşun işlev ve bağlantılarına göre düzenleyebilirsiniz.</p>
        : <p className="warning">Uygun kurumsal karşılık bulunamadı. Aşağıdaki ifadeler kurumsal kaynaksız taslak önerilerdir.</p>}

      {!!suggestion.patents?.length && (
        <div className="segments scope" role="radiogroup" aria-label="Tanımlar nereden gelsin?">
          {SCOPES.map((item) => (
            <label key={item.key} className={scope === item.key ? "segment on" : "segment"}>
              <input type="radio" name="scope" checked={scope === item.key} onChange={() => setScope(item.key)} />
              {item.label} ({inScope(item.key).filter((option) => option.scope).length})
            </label>
          ))}
        </div>
      )}
      {!!suggestion.patents?.length && !inScope(scope).some((option) => option.scope) && (
        <p className="warning">{scope === "chosen" ? "Seçtiğiniz benzer patentlerde bu unsur için uygun kayıt yok. “Tüm veritabanı” seçeneğine bakın." : "Veritabanında uygun kayıt yok."}</p>
      )}
      <div className="options">
        {[...inScope(scope), ...(own[suggestion.name]?.options ?? [])].map((option, index) => {
          const selected = choice.text === option.text && !choice.skipped;
          return (
            <button key={index} type="button" className={selected ? "option selected" : "option"} aria-pressed={selected}
              onClick={() => set({ text: option.text, skipped: false, warnings: option.warnings, source_ids: option.source_ids ?? [] })}>
              <span className="option-title">Öneri {index + 1}{selected ? " · seçili" : ""}</span>
              <span>{option.text}</span>
              <span className="small muted">{option.source_ids?.length ? `Kaynak: ${option.source_ids.join(", ")}` : "Kurumsal kaynaksız taslak öneri"}</span>
              {option.warnings.length === 0
                ? <span className="badge good" title="Metinde olmayan bilgiye, ters yer ilişkisine ve eksik eke bakar. Dil bilgisini siz kontrol edin.">Denetçi sorun görmedi</span>
                : <span className="badge warn">Dayanağını kontrol edin</span>}
              {option.warnings.map((warning) => <span key={warning} className="warning">⚠ {warning}</span>)}
            </button>
          );
        })}
      </div>

      {suggestion.options.every((option) => option.scope) && !own[suggestion.name] && (
        <button type="button" className="secondary" disabled={busy !== ""} onClick={() => void writeOwn()}>
          {busy === "own" ? "Yazılıyor…" : "Bu buluşa göre 3 öneri yazdır"}
        </button>
      )}

      <label className="field">
        <span>Seçilen tanım (düzenleyebilirsiniz)</span>
        <textarea rows={3} value={choice.text} placeholder="Bir öneri seçin veya kendiniz yazın"
          onChange={(e) => set({ text: e.target.value, skipped: false, warnings: [] })} />
      </label>
      {!!choice.source_ids.length && <p className="small muted">Seçilen tanımın kaynakları: {choice.source_ids.join(", ")}</p>}
      {withAtLeast(choice.text, suggestion.name) && (
        <button type="button" className="chip at-least" onClick={() => set({ text: withAtLeast(choice.text, suggestion.name) })}>+ en az bir</button>
      )}
      {choice.text && choice.warnings.map((warning) => <p key={warning} className="warning">⚠ {warning}</p>)}
      {refused && (
        <div className="card stopped" role="status">
          {refused.warnings.includes(UNCHANGED) ? (
            <p><strong>Tanımınız aynı kaldı.</strong> {UNCHANGED} İsteğinizi daha açık yazın veya metni kutuda kendiniz düzeltin.</p>
          ) : (
            <>
              <p><strong>Tanımınız değişmedi.</strong> Modelin yazdığı metin anlamı veya kapsamı bozuyor:</p>
              <p className="quote">{refused.text}</p>
              <ul className="problem-list">{refused.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
            </>
          )}
        </div>
      )}
      {error && <p className="problem" role="alert">{error}</p>}
      <Records records={suggestion.records} />

      <footer className="dock inside">
        <form className="composer slim" onSubmit={(e) => { e.preventDefault(); if (choice.text.trim() && !busy) void rewrite(); }}>
          <input aria-label="Yeniden yazma isteği" value={direction} maxLength={300} onChange={(e) => setDirection(e.target.value)}
            placeholder={choice.text.trim() ? `“${suggestion.name}” tanımı nasıl değişsin? Örneğin: daha kısa yaz, işlevi öne al…` : "Önce bir öneri seçin, sonra nasıl değişeceğini yazın"} />
          <button type="submit" className="send" aria-label="Yeniden yaz" title="Yeniden yaz" disabled={!choice.text.trim() || busy !== ""}>{busy === "rewrite" ? "…" : "↑"}</button>
        </form>
        <div className="actions">
          <span className="small muted">{count} / {suggestions.length} unsur için karar verildi</span>
          {open.length > 0 && <button type="button" className="link" title="Sonra tek tek okuyup düzeltebilirsiniz" onClick={takeFirst}>Kalan {open.length} unsur için ilk öneriyi seç</button>}
          <button type="button" className="link" onClick={() => set({ skipped: !choice.skipped })}>
            {choice.skipped ? "Bu unsuru geri al" : "Bu unsuru isteme alma"}
          </button>
          {current < suggestions.length - 1 && <button type="button" className="secondary" onClick={() => show(current + 1)}>Sonraki unsur →</button>}
          <button type="button" className="primary" disabled={busy !== "" || count < suggestions.length || answer.length === 0} onClick={() => void send()}>
            Tanımları onayla
          </button>
        </div>
      </footer>
    </section>
  );
}
