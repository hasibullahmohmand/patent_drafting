"use client";

import { useState } from "react";
import { Records } from "@/features/sources/Records";
import { api, message, type Answer } from "@/lib/api";
import type { DraftState } from "@/lib/types";

interface Choice {
  text: string;
  skipped: boolean;
  warnings: string[];
}

const EMPTY: Choice = { text: "", skipped: false, warnings: [] };

export function DefinitionsStep({ id, state, onAnswer }: { id: string; state: DraftState; onAnswer: (answer: Answer) => Promise<void> }) {
  const suggestions = state.suggestions ?? [];
  const [choices, setChoices] = useState<Record<string, Choice>>(() =>
    Object.fromEntries((state.definitions ?? []).map((item) => [item.name, { ...EMPTY, text: item.text }])));
  const [current, setCurrent] = useState(0);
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
    .map((item) => ({ name: item.name, text: choices[item.name].text.trim() }));

  const set = (values: Partial<Choice>) => setChoices((old) => ({ ...old, [suggestion.name]: { ...EMPTY, ...old[suggestion.name], ...values } }));
  const show = (index: number) => { setCurrent(index); setDirection(""); setError(""); setRefused(undefined); };

  async function rewrite() {
    const { name } = suggestion;
    setBusy("rewrite");
    setError("");
    setRefused(undefined);
    try {
      const result = await api.rewrite(id, name, choice.text, direction);
      setDirection("");
      if (result.is_safe) setChoices((old) => ({ ...old, [name]: { text: result.text, warnings: result.warnings, skipped: false } }));
      else setRefused(result);
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy("");
    }
  }

  async function send() {
    setBusy("send");
    await onAnswer({ step: "definitions", answer });
    setBusy("");
  }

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
      {suggestion.problems.map((problem) => <p key={problem} className="problem">⚠ {problem}</p>)}

      <div className="options">
        {suggestion.options.map((option, index) => {
          const selected = choice.text === option.text && !choice.skipped;
          return (
            <button key={index} type="button" className={selected ? "option selected" : "option"} aria-pressed={selected}
              onClick={() => set({ text: option.text, skipped: false, warnings: option.warnings })}>
              <span className="option-title">Öneri {index + 1}{selected ? " · seçili" : ""}</span>
              <span>{option.text}</span>
              {option.warnings.length === 0
                ? <span className="badge good">Denetçi sorun görmedi</span>
                : <span className="badge warn">Dayanağını kontrol edin</span>}
              {option.warnings.map((warning) => <span key={warning} className="warning">⚠ {warning}</span>)}
            </button>
          );
        })}
      </div>

      <label className="field">
        <span>Seçilen tanım (düzenleyebilirsiniz)</span>
        <textarea rows={3} value={choice.text} placeholder="Bir öneri seçin veya kendiniz yazın"
          onChange={(e) => set({ text: e.target.value, skipped: false, warnings: [] })} />
      </label>
      {choice.text && choice.warnings.map((warning) => <p key={warning} className="warning">⚠ {warning}</p>)}
      {refused && (
        <div className="card stopped" role="status">
          <p><strong>Tanımınız değişmedi.</strong> Modelin yazdığı metin anlamı veya kapsamı bozuyor:</p>
          <p className="quote">{refused.text}</p>
          <ul className="problem-list">{refused.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul>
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
