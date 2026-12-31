"use client";

import { useState, type MouseEvent } from "react";
import { api, message } from "@/lib/api";
import { figureVersion } from "@/lib/figures";
import type { DraftState, Figure } from "@/lib/types";

const DETAILS = [{ value: 1, label: "Az ayrıntı" }, { value: 2, label: "Orta" }, { value: 3, label: "Çok ayrıntı" }];

interface Props {
  id: string;
  figures: Figure[];
  state: DraftState;
  usesCloud: boolean;
  onChange: (figures: Figure[]) => void;
}

export function FiguresView({ id, figures, state, usesCloud, onChange }: Props) {
  const [part, setPart] = useState("");
  const [busy, setBusy] = useState(false);
  const [preparing, setPreparing] = useState(false);
  const [reading, setReading] = useState(0);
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

  async function read(figure: Figure) {
    setReading(figure.id);
    await run(async () => {
      const result = await api.readFigure(id, figure.id);
      const seen = result.find((item) => item.id === figure.id);
      if (!seen?.marks.some((mark) => mark.suggested)) throw new Error("Model bu çizimde unsurları bulamadı. Numaraları elle koyun.");
      return result;
    });
    setReading(0);
  }

  // One by one: the model is often wrong, so there is no button that accepts everything.
  const accept = (figure: Figure, only: number) => run(() => api.saveFigure(id, {
    ...figure, marks: figure.marks.map((mark, index) => (only === index ? { ...mark, suggested: false } : mark)) }));
  const drop = (figure: Figure) => run(() => api.saveFigure(id, { ...figure, marks: figure.marks.filter((mark) => !mark.suggested) }));

  async function prepare() {
    setPreparing(true);
    await run(() => api.prepareFigures(id));
    setPreparing(false);
  }

  // One row per printed text: the same numeral means the same part in every drawing.
  const labels = new Map<string, { text: string; name: string; keep: boolean; figures: number[] }>();
  for (const figure of figures) {
    for (const label of figure.labels ?? []) {
      if (label.text_new) continue;
      const row = labels.get(label.text) ?? { ...label, figures: [] };
      if (!row.figures.includes(figure.number)) row.figures.push(figure.number);
      if (label.name) row.name = label.name;
      labels.set(label.text, row);
    }
  }
  const rows = [...labels.values()].sort((a, b) => a.text.localeCompare(b.text, "tr", { numeric: true }));
  const unread = figures.some((figure) => figure.labels === null);

  function place(event: MouseEvent<HTMLElement>, figure: Figure) {
    if (!part || busy) return;
    const box = event.currentTarget.getBoundingClientRect();
    const mark = { name: part, x: (event.clientX - box.left) / box.width, y: (event.clientY - box.top) / box.height };
    const others = figure.marks.filter((item) => !(item.suggested && item.name === part)); // the click corrects the proposal
    void run(() => api.saveFigure(id, { ...figure, marks: [...others, mark] }));
  }

  return (
    <section className="figures">
      <h2>Çizimler</h2>
      {figures.length > 0 && state.references && (
        <div className="actions left">
          <button type="button" className={unread ? "primary" : "secondary"} disabled={busy} onClick={() => void prepare()}>
            {preparing ? "Çizimler hazırlanıyor…" : unread ? "Çizimleri hazırla" : "Baştan hazırla"}
          </button>
          <span className={unread ? "warning" : "small muted"}>
            {unread ? "Resimlerde raporun eski numaraları var ve istemlerdekilerle uyuşmuyor." : "Yeni numaralar resimlere yazıldı."} Bu düğme resimleri siyah-beyaz yapar, içindeki ayrı çizimleri ayrı şekillere böler ve eski yazıların yerine istemlerdeki numaraları yazar. Şekil adlarını sonra kontrol edin.
          </span>
        </div>
      )}
      {rows.length > 0 && (
        <div className="table-wrap"><table className="grid sheet">
          <thead><tr><th>Resimde</th><th>Şekil</th><th>Unsur</th><th>Yeni numara</th></tr></thead>
          <tbody>
            {rows.map((row) => (
              <tr key={row.text}>
                <td>{row.text}</td>
                <td>{row.figures.join(", ")}</td>
                <td>
                  <select aria-label={`${row.text} hangi unsur?`} disabled={busy} value={row.keep ? "*" : row.name}
                    onChange={(event) => { const value = event.target.value; void run(() => api.chooseLabel(id, { text: row.text, name: value === "*" ? "" : value, keep: value === "*" })); }}>
                    <option value="">Yazıyı sil</option>
                    <option value="*">Olduğu gibi bırak</option>
                    {parts.filter((name) => numerals[name]).map((name) => <option key={name} value={name}>{name}</option>)}
                  </select>
                </td>
                <td><strong>{row.keep ? row.text : numerals[row.name] ?? "–"}</strong></td>
              </tr>
            ))}
          </tbody>
        </table></div>
      )}
      <p className="says">
        Buluşçunun çizimini ekleyin. <strong>Yerleri modele önerttirin</strong> veya <strong>bir unsur seçip çizimde yerine tıklayın.</strong> Numara istemlerden gelir ve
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
        const missing = parts.filter((name) => numerals[name] && !figures.some((item) => item.marks.some((mark) => mark.name === name && !mark.suggested)));
        return (
          <figure key={figure.id} className="card">
            <div className="figure-head">
              <strong>Şekil {figure.number}</strong>
              <button type="button" className="link danger" disabled={busy}
                onClick={() => { if (window.confirm("Bu çizim silinsin mi?")) void run(() => api.removeFigure(id, figure.id)); }}>Sil</button>
            </div>
            {!figure.is_line && (
              <div className="actions left">
                {figure.detail === 0 ? (
                  <>
                    <button type="button" className="primary" disabled={busy} onClick={() => void run(() => api.lineDrawing(id, figure.id, 2))}>Çizgi çizime çevir</button>
                    <span className="warning">Bu renkli bir görsel. Patent başvurusunda siyah-beyaz çizgi çizim kullanılır.</span>
                  </>
                ) : (
                  <>
                    <div className="segments" role="radiogroup" aria-label="Çizginin ayrıntısı">
                      {DETAILS.map((detail) => (
                        <label key={detail.value} className={figure.detail === detail.value ? "segment on" : "segment"}>
                          <input type="radio" name={`detail-${figure.id}`} checked={figure.detail === detail.value} disabled={busy}
                            onChange={() => void run(() => api.lineDrawing(id, figure.id, detail.value))} />
                          {detail.label}
                        </label>
                      ))}
                    </div>
                    <button type="button" className="link" disabled={busy} onClick={() => void run(() => api.lineDrawing(id, figure.id, 0))}>Aslına dön</button>
                    <span className="small muted">Çizgiler buluşçunun görselindeki kenarlardan çıkarıldı, yeni parça eklenmedi.</span>
                  </>
                )}
              </div>
            )}
            <div className="actions left">
              <button type="button" className="secondary" disabled={busy || parts.length === 0} onClick={() => void read(figure)}>
                {reading === figure.id ? "Model çizime bakıyor…" : "Yerleri modele önerttir"}
              </button>
              {figure.marks.some((mark) => mark.suggested) && (
                <>
                  <span className="warning">{usesCloud ? <><strong>Öneri:</strong> her birini kontrol edin.</> : <><strong>Deneysel:</strong> küçük yerel modelin önerilerinin yaklaşık yarısı yanlış, her birini kontrol edin.</>} Kesikli olanlar öneridir, Word’e çıkmaz. Doğru olana tıklayıp onaylayın, yanlışsa unsuru seçip doğru yere tıklayın.</span>
                  <button type="button" className="link danger" disabled={busy} onClick={() => void drop(figure)}>Önerileri sil</button>
                  {parts.some((name) => !figure.marks.some((mark) => mark.name === name)) && (
                    <span className="small muted">Modelin bulamadıkları, elle koyun: {parts.filter((name) => !figure.marks.some((mark) => mark.name === name)).join(", ")}</span>
                  )}
                </>
              )}
            </div>
            <div className={part ? "drawing placing" : "drawing"} onClick={(event) => place(event, figure)}>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={api.figureUrl(id, figure.id, figureVersion(figure, state.references))} alt={figure.caption || `Şekil ${figure.number}`} />
              {figure.marks.map((mark, index) => (
                <button key={index} type="button" className={mark.suggested ? "mark suggested" : "mark"} style={{ left: `${mark.x * 100}%`, top: `${mark.y * 100}%` }}
                  title={mark.suggested ? `${mark.name} önerisi: onaylamak için tıklayın` : `${mark.name}: silmek için tıklayın`}
                  aria-label={mark.suggested ? `${mark.name} önerisini onayla` : `${mark.name} işaretini sil`}
                  onClick={(event) => {
                    event.stopPropagation();
                    if (mark.suggested) void accept(figure, index);
                    else void run(() => api.saveFigure(id, { ...figure, marks: figure.marks.filter((_, i) => i !== index) }));
                  }}>
                  {numerals[mark.name] ? (mark.suggested ? `${numerals[mark.name]} ${mark.name}?` : numerals[mark.name]) : mark.name}
                </button>
              ))}
            </div>
            <label className="field">
              <span>Şeklin açıklaması</span>
              <input key={figure.caption} defaultValue={figure.caption} maxLength={500} placeholder="Örneğin: Buluş konusu kelepçe düzeneğinin perspektif görünümüdür."
                onBlur={(event) => { if (event.target.value.trim() !== figure.caption) void run(() => api.saveFigure(id, { ...figure, caption: event.target.value })); }} />
            </label>
            {figure.number === figures.length && missing.length > 0 && <p className="warning">Henüz hiçbir çizimde gösterilmeyenler: {missing.join(", ")}</p>}
          </figure>
        );
      })}

      <label className="attach add-figure">
        {busy ? "İşleniyor…" : "+ Çizim veya görsel ekle (PNG, JPG)"}
        <input type="file" accept="image/png,image/jpeg" disabled={busy}
          onChange={(event) => { const file = event.target.files?.[0]; if (file) void run(() => api.addFigure(id, file)); event.target.value = ""; }} />
      </label>
    </section>
  );
}
