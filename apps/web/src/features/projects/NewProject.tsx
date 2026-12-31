"use client";

import { useEffect, useState, type ClipboardEvent } from "react";
import { api, message } from "@/lib/api";
import type { FoundPicture, ReadFile } from "@/lib/types";
import { PictureCheck } from "./PictureCheck";
import { EXAMPLES, type Example } from "@/lib/examples";

const INPUTS = [
  { key: "form", title: "Buluş bildirim formu" },
  { key: "answers", title: "Hazır soru-cevap" },
  { key: "report", title: "Araştırma raporu" },
] as const;

export interface Drawing {
  file: File;
  url: string;
  caption: string;
  role: FoundPicture["role"];
}

function toDrawing(file: File, caption = "", role: FoundPicture["role"] = "current"): Drawing {
  return { file, caption, role, url: URL.createObjectURL(file) };
}

function fromDocument(picture: FoundPicture, number: number): Drawing {
  const bytes = Uint8Array.from(atob(picture.image), (letter) => letter.charCodeAt(0));
  return toDrawing(new File([bytes], `cizim-${number}.png`, { type: "image/png" }), picture.caption, picture.role);
}

export function NewProject({ onCreated }: { onCreated: (id: string) => void }) {
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [excluded, setExcluded] = useState("");
  const [files, setFiles] = useState<Record<string, string>>({});
  const [kinds, setKinds] = useState<string[]>([]);
  const [report, setReport] = useState<ReadFile["report"]>(null);
  const [drawings, setDrawings] = useState<Drawing[]>([]);
  const [found, setFound] = useState<Drawing[]>([]); // all pictures of the documents
  const [chosen, setChosen] = useState<string[]>([]); // urls of those that show this invention
  const [toCheck, setToCheck] = useState(false); // the expert must confirm the pictures first
  const [scan, setScan] = useState<{ key: string; file: File; pages: number }>();
  const [scanned, setScanned] = useState(false);
  const [progress, setProgress] = useState("");
  const [cloudModel, setCloudModel] = useState(""); // empty: no cloud model on this computer
  const [usesCloud, setUsesCloud] = useState(false);
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  useEffect(() => { api.status().then((status) => setCloudModel(status.cloud_model), () => undefined); }, []);

  async function addFile(key: string, file?: File) {
    if (!file) return;
    setBusy(key);
    setError("");
    try {
      const read = await api.readFile(file, key === "answers");
      if (read.kind === "scan") setScan({ key, file, pages: read.scanned_pages });
      else take(key, read);
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy("");
    }
  }

  async function readScan() {
    if (!scan) return;
    setBusy("scan");
    setError("");
    try {
      const pages: string[] = [];
      for (let page = 0; page < scan.pages; page += 1) {
        setProgress(`${page + 1} / ${scan.pages}`);
        pages.push((await api.readScan(scan.file, page)).text);
      }
      take(scan.key, await api.readText(scan.file.name, pages.join("\n")));
      setScanned(true);
      setScan(undefined);
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy("");
    }
  }

  function take(key: string, read: ReadFile) {
    setText((old) => (old ? `${old.trim()}\n\n${read.text}` : read.text));
    setFiles((old) => ({ ...old, [key]: read.name }));
    setKinds((old) => [...new Set([...old, read.kind || "other"])]);
    if (read.report) {
      setReport(read.report);
      setTitle((old) => old || (read.report?.title ?? ""));
    }
    const pictures = read.pictures.map((picture, index) => fromDocument(picture, index + 1));
    if (pictures.length) {
      setFound((old) => [...old, ...pictures]);
      setChosen((old) => [...old, ...pictures.filter((item) => item.role === "current").map((item) => item.url)]);
      setToCheck(true);
    }
  }

  function addDrawings(list: Iterable<File>) {
    const images = [...list].filter((file) => file.type === "image/png" || file.type === "image/jpeg");
    if (images.length) setDrawings((old) => [...old, ...images.map((file) => toDrawing(file))]);
    return images.length > 0;
  }

  function paste(event: ClipboardEvent) {
    if (addDrawings(event.clipboardData.files)) event.preventDefault();
  }

  function tryExample(example: Example) {
    setTitle(example.title);
    setText(example.text);
    setExcluded(example.patent);
    setFiles({});
    setKinds([]);
    setReport(null);
    setDrawings([]);
    setFound([]);
    setChosen([]);
    setToCheck(false);
    setScan(undefined);
    setScanned(false);
  }


  async function create() {
    const names = Object.values(files);
    if (usesCloud && names.length && !window.confirm(`Bu belgelerin içeriği internetteki modele gönderilecek:\n${names.join("\n")}\n\nGönderilen geri alınamaz. İzin varsa Tamam'a basın.`)) return;
    setBusy("create");
    setError("");
    try {
      const { id } = await api.create(title, text, Object.values(files), excluded.toUpperCase().match(/P\d+/g) ?? [], report, usesCloud);
      // The project exists now. A drawing that cannot be read must not create it a second time.
      const failed: string[] = [];
      for (const { file, caption } of all) {
        try {
          const added = (await api.addFigure(id, file)).at(-1);
          if (added && caption) await api.saveFigure(id, { ...added, caption });
        } catch {
          failed.push(file.name);
        }
      }
      if (failed.length) window.alert(`Bu çizimler eklenemedi, projede “Çizimler” bölümünden yeniden deneyin: ${failed.join(", ")}`);
      onCreated(id);
    } catch (problem) {
      setError(message(problem));
      setBusy("");
    }
  }

  const kept = found.filter((item) => chosen.includes(item.url));
  const all = [...kept, ...drawings];
  function remove(url: string) {
    setChosen((old) => old.filter((item) => item !== url));
    setDrawings((old) => old.filter((item) => item.url !== url));
  }

  const ready = title.trim().length >= 3 && text.trim().length >= 30;
  if (toCheck) {
    return <PictureCheck pictures={found} chosen={chosen} onChange={setChosen} onDone={() => setToCheck(false)} />;
  }
  return (
    <main className="chat-page">
      <div className="welcome">
        <h1>Bugün hangi buluşu yazıyoruz?</h1>
        <p className="lead">Buluşu anlatın veya raporu ekleyin; unsurları, tanımları ve istemleri birlikte kuralım.</p>
        <div className="chips examples">
          {EXAMPLES.map((example) => (
            <button key={example.patent} type="button" className="chip" onClick={() => tryExample(example)}>{example.title} örneği</button>
          ))}
        </div>
      </div>

      <div className="dock">
        {error && <p className="problem" role="alert">{error}</p>}
        {Object.keys(files).length > 0 && (
          <p className="hint">
            {kinds.includes("form") && <>Formdan yalnızca <strong>buluş anlatımı</strong> alındı, kişi bilgileri alınmadı. </>}
            {report && <>Rapordan özet ve <strong>{report.elements.length} unsur</strong> alındı, uzmanın yenilik kararı öneri olarak kullanılacak. </>}
            {kinds.includes("other") && <><strong>Göndermeden önce:</strong> eski patentleri anlatan bölümleri metinden silin, yoksa onların parçaları da bu buluşun parçası sanılabilir.</>}
          </p>
        )}
        {scan && (
          <div className="card" role="status">
            <p><strong>{scan.file.name}</strong> taranmış bir belge, içinde okunabilir yazı yok ({scan.pages} sayfa).</p>
            <div className="actions left">
              <button type="button" className="primary" disabled={busy !== ""} onClick={() => void readScan()}>{busy === "scan" ? `Okunuyor ${progress}…` : "Yerel modele okut"}</button>
              <button type="button" className="secondary" disabled={busy !== ""} onClick={() => setScan(undefined)}>Metni kendim yazacağım</button>
            </div>
          </div>
        )}
        {scanned && <p className="warning">Taranmış belgeyi model okudu, yanlış okumuş olabilir. Metni belgeyle karşılaştırın ve kişi adlarını silin.</p>}
        {!toCheck && found.length > 0 && (
          <p className="hint">Belgelerdeki {found.length} görselden {kept.length} tanesi seçildi. <button type="button" className="link" onClick={() => setToCheck(true)}>Görselleri yeniden seç</button></p>
        )}
        <div className="composer" onPaste={paste}>
          {all.length > 0 && (
            <ul className="thumbs" aria-label="Eklenecek çizimler">
              {all.map((drawing, index) => (
                <li key={drawing.url}>
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img src={drawing.url} title={drawing.caption} alt={`Çizim ${index + 1}: ${drawing.caption || drawing.file.name}`} />
                  <button type="button" aria-label={`Çizim ${index + 1} çıkar`} title="Çıkar" onClick={() => remove(drawing.url)}>×</button>
                </li>
              ))}
            </ul>
          )}
          <input className="composer-title" aria-label="Buluş başlığı" value={title} maxLength={300}
            onChange={(e) => setTitle(e.target.value)} placeholder="Buluş başlığı" />
          <textarea aria-label="Buluş metni" rows={3} value={text} onChange={(e) => setText(e.target.value)}
            placeholder="Buluşu anlatın: hangi sorunu çözüyor, hangi parçalardan oluşuyor, nasıl çalışıyor?" />
          <div className="composer-bar">
            {INPUTS.map((input) => (
              <label key={input.key} className={files[input.key] ? "attach filled" : "attach"} title=".docx, .pdf veya .txt">
                {busy === input.key ? "Okunuyor…" : files[input.key] ? `✓ ${files[input.key]}` : `+ ${input.title}`}
                <input type="file" accept=".docx,.pdf,.txt" disabled={busy !== ""}
                  onChange={(e) => { void addFile(input.key, e.target.files?.[0]); e.target.value = ""; }} />
              </label>
            ))}
            <label className={all.length ? "attach filled" : "attach"} title="PNG veya JPG. Belgelerdeki görseller önce size gösterilir.">
              {all.length ? `✓ ${all.length} çizim` : "+ Çizimler"}
              <input type="file" accept="image/png,image/jpeg" multiple disabled={busy !== ""}
                onChange={(e) => { addDrawings(e.target.files ?? []); e.target.value = ""; }} />
            </label>
            <input className={excluded ? "code filled" : "code"} aria-label="Aramadan çıkarılacak patent kodu" value={excluded} onChange={(e) => setExcluded(e.target.value)}
              placeholder="Patent kodu" title="Yayımlanmış bir patentle deneme yapıyorsanız kodunu yazın (örneğin P0485). Kayıtları aramadan çıkarılır, yoksa sistem hazır cevabı bulur." />
            <button type="button" className="send" aria-label="Unsurları çıkar" title={ready ? "Unsurları çıkar" : "Önce başlığı ve buluşu yazın"}
              disabled={!ready || busy !== ""} onClick={() => void create()}>{busy === "create" ? "…" : "↑"}</button>
          </div>
        </div>
        {cloudModel && (
          <label className={usesCloud ? "check cloud on" : "check cloud"}>
            <input type="checkbox" checked={usesCloud} onChange={(e) => setUsesCloud(e.target.checked)} />
            <span><strong>İnternetteki güçlü model kullanılsın</strong> ({cloudModel}). Yalnızca belgelerin gönderilmesine izin varsa işaretleyin.</span>
          </label>
        )}
        <p className="fine">{usesCloud ? <strong>Buluş metni ve çizimler internetteki modele gönderilecek. </strong> : "Buluş metni bu bilgisayardan çıkmaz. "}Kimlik no, e-posta, telefon ve IBAN gizlenir. Son karar uzmanındır.</p>
      </div>
    </main>
  );
}
