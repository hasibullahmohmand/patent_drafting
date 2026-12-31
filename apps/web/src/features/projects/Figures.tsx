"use client";

import { useEffect, useRef, useState } from "react";
import { fetchSourceImage } from "@/lib/api";
import { fileLabel } from "./labels";
import type { WorkspaceData } from "./workspaceData";
import { Numeral, Tag } from "./WorkspacePanels";

type Source = WorkspaceData["sources"][number];

export const isImage = (name: string) => /\.(png|jpe?g)$/i.test(name);

/** Fetched with the Authorization header, which a plain image address could not send. */
function Picture({
  projectKey,
  token,
  source,
  caption,
}: {
  projectKey: string;
  token?: string;
  source: Source;
  caption: string;
}) {
  const [url, setUrl] = useState<string>();
  const [failed, setFailed] = useState(false);
  const large = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    let made: string | undefined;
    let gone = false;
    fetchSourceImage(projectKey, source.source_key, token)
      .then((blob) => {
        if (gone) return;
        made = URL.createObjectURL(blob);
        setUrl(made);
      })
      .catch(() => !gone && setFailed(true));
    return () => {
      gone = true;
      if (made) URL.revokeObjectURL(made);
    };
  }, [projectKey, source.source_key, token]);

  if (failed) return <p className="empty">Görsel açılamadı.</p>;
  if (!url) return <p className="empty">Görsel yükleniyor…</p>;
  return (
    <>
      <button
        type="button"
        className="picture"
        aria-label={`${caption} görselini büyüt`}
        onClick={() => large.current?.showModal()}
      >
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={url} alt={caption} />
      </button>
      <dialog ref={large} className="picture-large" aria-label={caption}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={url} alt={caption} />
        <form method="dialog" className="row">
          <p className="grow">{caption}</p>
          <button type="submit">Kapat</button>
        </form>
      </dialog>
    </>
  );
}

type Observation = WorkspaceData["visuals"][number]["observations"][number];

/** What the model read from one picture, under the names of the element list. */
function Reading({
  source,
  data,
  onElement,
  onAdd,
}: {
  source: Source;
  data: WorkspaceData;
  onElement?: (id: string) => void;
  onAdd?: (part: { name: string; ref: string }) => void;
}) {
  const reading = data.visuals.find((v) => v.source_id === source.id);
  if (source.source_role !== "technical_drawing")
    return (
      <p className="hint">
        Başka bir patentin veya yayının çizimi olarak ayrıldı, model bunu okumadı. Buluşa aitse
        Belgeler adımında rolünü “Teknik çizim” yapın.
      </p>
    );
  if (!reading) return <p className="empty">Bu görsel henüz okunmadı.</p>;
  if (!reading.observations.length)
    return <p className="empty">Model bu şekilde parça veya numara okumadı.</p>;

  const elementOf = (o: Observation) =>
    data.analysis?.snapshot.elements.find((e) => e.element_id === o.matched_element_id);
  const once = new Map<string, Observation>();
  for (const o of reading.observations) {
    const key = elementOf(o)?.element_id ?? `${o.reference_number ?? ""}|${o.label.toLowerCase()}`;
    if (!once.has(key)) once.set(key, o);
  }
  const seen = [...once.values()];
  const known = seen.filter(elementOf);
  const unknown = seen.filter((o) => !elementOf(o));
  return (
    <>
      {known.length > 0 && (
        <section>
          <h3>Unsur listesinde olanlar</h3>
          <ul className="read-list">
            {known.map((o) => {
              const e = elementOf(o)!;
              const same = o.label
                .toLocaleLowerCase("tr")
                .startsWith(e.canonical_name.toLocaleLowerCase("tr"));
              return (
                <li key={o.observation_id}>
                  <Numeral value={o.reference_number || undefined} />
                  <span className="grow">
                    <button
                      type="button"
                      className="link"
                      onClick={() => onElement?.(e.element_id)}
                    >
                      {e.canonical_name}
                    </button>
                    {!same && <small>Model şekilde şunu yazdı: {o.label}</small>}
                  </span>
                  {o.certainty === "uncertain" && <Tag tone="wait">yeri belirsiz</Tag>}
                </li>
              );
            })}
          </ul>
        </section>
      )}
      {unknown.length > 0 && (
        <section>
          <h3>Yalnızca şekilde görülenler</h3>
          <ul className="read-list">
            {unknown.map((o) => (
              <li key={o.observation_id}>
                <Numeral value={o.reference_number || undefined} />
                <span className="grow">
                  {o.label}
                  {o.certainty === "uncertain" && <small>Yeri belirsiz</small>}
                </span>
                {onAdd && (
                  <button
                    type="button"
                    className="quiet"
                    onClick={() => onAdd({ name: o.label, ref: o.reference_number ?? "" })}
                  >
                    Unsur ekle
                  </button>
                )}
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

const captionFor = (data: WorkspaceData, s: Source) =>
  data.captions.get(s.id) || fileLabel(s.file_name);

/** One picture next to its reading. */
export function FigureCard({
  projectKey,
  token,
  source,
  data,
  onElement,
  onAdd,
}: {
  projectKey: string;
  token?: string;
  source: Source;
  data: WorkspaceData;
  onElement?: (id: string) => void;
  onAdd?: (part: { name: string; ref: string }) => void;
}) {
  const caption = captionFor(data, source);
  return (
    <div className="figure-card">
      <figure>
        <Picture projectKey={projectKey} token={token} source={source} caption={caption} />
        <figcaption>{caption}</figcaption>
      </figure>
      <div className="figure-reading">
        <Reading source={source} data={data} onElement={onElement} onAdd={onAdd} />
      </div>
    </div>
  );
}

export const pictures = (data: WorkspaceData) => {
  const all = data.sources.filter((s) => isImage(s.file_name)).sort((a, b) => a.id - b.id);
  return {
    own: all.filter((s) => s.source_role === "technical_drawing"),
    others: all.filter((s) => s.source_role !== "technical_drawing"),
  };
};

/** One picture at a time: a short list to choose from, the picture, and its reading. */
export function FigureGallery(props: {
  projectKey: string;
  token?: string;
  data: WorkspaceData;
  onElement: (id: string) => void;
  onAdd: (part: { name: string; ref: string }) => void;
}) {
  const { data } = props;
  const { own, others } = pictures(data);
  const [chosen, setChosen] = useState<number>();
  const [all, setAll] = useState(false);
  const shown = [...own, ...others].find((s) => s.id === chosen) ?? own[0] ?? others[0];
  if (!shown) return <p className="empty">Belgelerde görsel yok.</p>;
  const choice = (s: Source, i: number) => {
    const caption = captionFor(data, s);
    return (
      <button
        key={s.source_key}
        type="button"
        title={caption}
        aria-pressed={s.id === shown.id}
        onClick={() => setChosen(s.id)}
      >
        {/^[Şş]ekil\s*\d+/.exec(caption)?.[0] ?? `Görsel ${i + 1}`}
      </button>
    );
  };
  return (
    <>
      <div className="figure-choices" role="group" aria-label="Buluşun şekilleri">
        {own.map(choice)}
        {others.length > 0 && (
          <button type="button" className="quiet" onClick={() => setAll(!all)} aria-expanded={all}>
            {all ? "Başka patentlerinkini gizle" : `Başka patentlere ait ${others.length} görsel`}
          </button>
        )}
      </div>
      {all && (
        <div className="figure-choices" role="group" aria-label="Başka patentlerin şekilleri">
          {others.map(choice)}
        </div>
      )}
      <FigureCard key={shown.source_key} {...props} source={shown} />
    </>
  );
}
