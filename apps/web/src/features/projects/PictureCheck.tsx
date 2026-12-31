"use client";

import type { Drawing } from "./NewProject";

const ROLE: Record<Drawing["role"], { label: string; style: string }> = {
  current: { label: "Bu buluşun", style: "badge good" },
  prior: { label: "Önceki patent", style: "badge warn" },
  unknown: { label: "Belirsiz", style: "badge" },
};

interface Props {
  pictures: Drawing[];
  chosen: string[]; // urls
  onChange: (chosen: string[]) => void;
  onDone: () => void;
}

/** The pictures of the documents, before the analysis: the expert removes logos, symbols and earlier patents. */
export function PictureCheck({ pictures, chosen, onChange, onDone }: Props) {
  const toggle = (url: string) => onChange(chosen.includes(url) ? chosen.filter((item) => item !== url) : [...chosen, url]);
  const own = pictures.filter((picture) => picture.role !== "prior");
  const prior = pictures.filter((picture) => picture.role === "prior");
  const card = (picture: Drawing) => {
    const index = (picture.role === "prior" ? prior : own).indexOf(picture);
    const on = chosen.includes(picture.url);
    return (
      <li key={picture.url} className={on ? "on" : ""}>
        <label>
          {/* eslint-disable-next-line @next/next/no-img-element */}
          <img src={picture.url} alt={picture.caption || `Görsel ${index + 1}`} />
          <span className="check"><input type="checkbox" checked={on} onChange={() => toggle(picture.url)} /> Görsel {index + 1} <span className={ROLE[picture.role].style}>{ROLE[picture.role].label}</span></span>
        </label>
        <p className="small muted">{picture.caption || "Belgede başlığı yok"} · <a href={picture.url} target="_blank" rel="noreferrer">Büyüt</a></p>
      </li>
    );
  };
  return (
    <main className="picture-check">
      <h1>Belgedeki görselleri kontrol edin</h1>
      <p className="says">
        Bu buluşa ait olabilecek <strong>{own.length} görsel</strong> buldum. Logo, sembol gibi gereksiz olanların işaretini kaldırın.
      </p>
      <ul>
        {own.map(card)}
      </ul>
      {prior.length > 0 && (
        <details className="dropped">
          <summary>Raporun karşılaştırdığı eski patentlere ait {prior.length} görsel (projeye eklenmez)</summary>
          <ul>{prior.map(card)}</ul>
        </details>
      )}
      <footer className="actions">
        <button type="button" className="secondary" onClick={() => onChange([])}>Hiçbirini seçme</button>
        <button type="button" className="primary" onClick={onDone}>{chosen.length ? `Seçilen ${chosen.length} görseli onayla` : "Görselsiz devam et"}</button>
      </footer>
    </main>
  );
}
