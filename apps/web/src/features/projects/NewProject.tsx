"use client";

import { useState } from "react";
import { api, message } from "@/lib/api";
import { EXAMPLES, type Example } from "@/lib/examples";

const INPUTS = [
  { key: "report", title: "Araştırma raporu" },
  { key: "answers", title: "Soru-cevap" },
] as const;

export function NewProject({ onCreated }: { onCreated: (id: string) => void }) {
  const [title, setTitle] = useState("");
  const [text, setText] = useState("");
  const [excluded, setExcluded] = useState("");
  const [files, setFiles] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState("");
  const [error, setError] = useState("");

  async function addFile(key: string, file?: File) {
    if (!file) return;
    setBusy(key);
    setError("");
    try {
      const read = await api.readFile(file);
      setText((old) => (old ? `${old.trim()}\n\n${read.text}` : read.text));
      setFiles((old) => ({ ...old, [key]: read.name }));
    } catch (problem) {
      setError(message(problem));
    } finally {
      setBusy("");
    }
  }

  function tryExample(example: Example) {
    setTitle(example.title);
    setText(example.text);
    setExcluded(example.patent);
    setFiles({});
  }

  async function create() {
    setBusy("create");
    setError("");
    try {
      onCreated((await api.create(title, text, Object.values(files), excluded.toUpperCase().match(/P\d+/g) ?? [])).id);
    } catch (problem) {
      setError(message(problem));
      setBusy("");
    }
  }

  const ready = title.trim().length >= 3 && text.trim().length >= 30;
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
          <p className="hint"><strong>Göndermeden önce:</strong> eski patentleri anlatan bölümleri metinden silin, yoksa onların parçaları da bu buluşun parçası sanılabilir.</p>
        )}
        <div className="composer">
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
            <input className={excluded ? "code filled" : "code"} aria-label="Aramadan çıkarılacak patent kodu" value={excluded} onChange={(e) => setExcluded(e.target.value)}
              placeholder="Patent kodu" title="Yayımlanmış bir patentle deneme yapıyorsanız kodunu yazın (örneğin P0485). Kayıtları aramadan çıkarılır, yoksa sistem hazır cevabı bulur." />
            <button type="button" className="send" aria-label="Unsurları çıkar" title={ready ? "Unsurları çıkar" : "Önce başlığı ve buluşu yazın"}
              disabled={!ready || busy !== ""} onClick={() => void create()}>{busy === "create" ? "…" : "↑"}</button>
          </div>
        </div>
        <p className="fine">Buluş metni bu bilgisayardan çıkmaz. Kimlik no, e-posta, telefon ve IBAN gizlenir. Son karar uzmanındır.</p>
      </div>
    </main>
  );
}
