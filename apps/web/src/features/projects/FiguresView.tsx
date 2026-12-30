"use client";

import { useState, type MouseEvent } from "react";
import { api, message } from "@/lib/api";
import type { DraftState, Figure } from "@/lib/types";

interface Props {
  id: string;
  figures: Figure[];
  state: DraftState;
  onChange: (figures: Figure[]) => void;
}

export function FiguresView({ id, figures, state, onChange }: Props) {
  const [part, setPart] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  // The numerals always come from the claims, so a drawing can never have another number.
  const numerals = Object.fromEntries(Object.entries(state.references ?? {}).map(([number, name]) => [name, number]));
  const parts = (state.elements ?? []).map((element) => element.name);

  async function run(action: () => Promise<Figure[]>) {
    setBusy(true);
    setError("");
    try {
      onChange(await action());
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy(false);
    }
  }

  function place(event: MouseEvent<HTMLElement>, figure: Figure) {
    if (!part || busy) return;
    const box = event.currentTarget.getBoundingClientRect();
    const mark = { name: part, x: (event.clientX - box.left) / box.width, y: (event.clientY - box.top) / box.height };
    void run(() => api.saveFigure(id, { ...figure, marks: [...figure.marks, mark] }));
  }

  return (
    <section className="figures">
      <h2>Çizimler</h2>
      <p className="says">
        Buluşçunun çizimini ekleyin. <strong>Önce bir unsur seçin, sonra çizimde yerine tıklayın.</strong> Numara istemlerden gelir ve
        istem değişirse kendiliğinden güncellenir. Numarayı silmek için üstüne tıklayın.
      </p>
      <div className="chips part-picker" role="radiogroup" aria-label="İşaretlenecek unsur">
        {parts.map((name) => (
          <button key={name} type="button" role="radio" aria-checked={part === name} className={part === name ? "chip current" : "chip"} onClick={() => setPart(part === name ? "" : name)}>
            {numerals[name] ? `${numerals[name]} · ` : ""}{name}
          </button>
        ))}
      </div>
      {!state.references && <p className="small muted">Numaralar istemler kurulunca belli olur. O zamana kadar işaretler adıyla görünür.</p>}
      {error && <p className="problem" role="alert">{error}</p>}

      {figures.map((figure) => {
        const missing = parts.filter((name) => numerals[name] && !figures.some((item) => item.marks.some((mark) => mark.name === name)));
        return (
          <figure key={figure.id} className="card">
            <div className="figure-head">
              <strong>Şekil {figure.number}</strong>
              <button type="button" className="link danger" disabled={busy}
                onClick={() => { if (window.confirm("Bu çizim silinsin mi?")) void run(() => api.removeFigure(id, figure.id)); }}>Sil</button>
            </div>
            <div className={part ? "drawing placing" : "drawing"} onClick={(event) => place(event, figure)}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={api.figureUrl(id, figure.id)} alt={figure.caption || `Şekil ${figure.number}`} />
              {figure.marks.map((mark, index) => (
                <button key={index} type="button" className="mark" style={{ left: `${mark.x * 100}%`, top: `${mark.y * 100}%` }}
                  title={`${mark.name}: silmek için tıklayın`} aria-label={`${mark.name} işaretini sil`}
                  onClick={(event) => { event.stopPropagation(); void run(() => api.saveFigure(id, { ...figure, marks: figure.marks.filter((_, i) => i !== index) })); }}>
                  {numerals[mark.name] ?? mark.name}
                </button>
              ))}
            </div>
            <label className="field">
              <span>Şeklin açıklaması</span>
              <input defaultValue={figure.caption} maxLength={500} placeholder="Örneğin: Buluş konusu kelepçe düzeneğinin perspektif görünümüdür."
                onBlur={(event) => { if (event.target.value.trim() !== figure.caption) void run(() => api.saveFigure(id, { ...figure, caption: event.target.value })); }} />
            </label>
            {figure.number === figures.length && missing.length > 0 && <p className="warning">Henüz hiçbir çizimde gösterilmeyenler: {missing.join(", ")}</p>}
          </figure>
        );
      })}

      <label className="attach add-figure">
        {busy ? "İşleniyor…" : "+ Çizim ekle (PNG, JPG)"}
        <input type="file" accept="image/png,image/jpeg" disabled={busy}
          onChange={(event) => { const file = event.target.files?.[0]; if (file) void run(() => api.addFigure(id, file)); event.target.value = ""; }} />
      </label>
    </section>
  );
}
