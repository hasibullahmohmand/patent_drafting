"use client";

import { useState } from "react";
import { api, message, type Answer } from "@/lib/api";
import type { DraftState } from "@/lib/types";

const EMPTY = ["", "bilinmiyor", "yok", "belirtilmemiş"];
const OWN = "Buluşçunun eklemek istediği başka bir bilgi var mı?";
const isEmpty = (text: string) => EMPTY.includes(text.trim().replace(/\.$/, "").toLocaleLowerCase("tr"));

interface Props {
  id: string;
  state: DraftState;
  onAnswer: (answer: Answer) => Promise<void>;
}

export function QuestionsStep({ id, state, onAnswer }: Props) {
  const questions = state.questions ?? [];
  const [answers, setAnswers] = useState<Record<string, string>>(
    () => Object.fromEntries((state.answers ?? []).map((item) => [item.question, item.answer])));
  const [own, setOwn] = useState((state.answers ?? []).find((item) => item.question === OWN)?.answer ?? "");
  const [busy, setBusy] = useState(false);
  const [note, setNote] = useState("");
  const [error, setError] = useState("");

  const listed = questions.filter((item) => item.question !== OWN);
  const tooShort = (part: string, text: string) => !part && !isEmpty(text) && text.trim().split(/\s+/).length < 3;
  const filled = listed.filter((item) => !isEmpty(answers[item.question] ?? "")).length + (isEmpty(own) ? 0 : 1);
  const blocked = listed.some((item) => tooShort(item.part, answers[item.question] ?? "")) || tooShort("", own);

  async function readFile(file?: File) {
    if (!file) return;
    setError("");
    setNote("");
    try {
      const { answers: found, said } = await api.readAnswers(id, file);
      if (said) {
        setOwn((old) => (old.trim() ? `${old.trim()}\n${said}` : said));
        setNote("Bu, programın soru dosyası değil, hazır bir soru-cevap belgesi. Sorularını çıkarıp içindeki bilgileri en alttaki kutuya koydum. Kontrol edin, kişi adlarını silin, sonra cevabı işleyin.");
        return;
      }
      const read = found.filter((item) => item.answer);
      setAnswers((old) => ({ ...old, ...Object.fromEntries(read.map((item) => [item.question, item.answer])) }));
      setNote(`Dosyadan ${read.length} cevap okundu. Göndermeden önce kontrol edin.`);
    } catch (problem) {
      setError(message(problem));
    }
  }

  async function send(skip: boolean) {
    setBusy(true);
    const given = listed.map((item) => ({ ...item, answer: answers[item.question] ?? "" }));
    await onAnswer({ step: "questions", answer: skip ? [] : [...given, { part: "", kind: "general", question: OWN, answer: own }] });
    setBusy(false);
  }

  return (
    <section>
      <p className="says">
        {listed.length > 0
          ? <>Metinde bulamadığım <strong>{listed.length} bilgi</strong> var. Buluşçuyla konuşurken buraya yazın veya soruları Word olarak gönderin. Buluşçuyla önceden yapılmış bir soru-cevap varsa belgesini ekleyin. Bilinmeyenleri boş bırakabilirsiniz.</>
          : <>Metinde eksik bir bilgi bulmadım. Buluşçudan öğrendiğiniz başka bir şey varsa aşağıya yazabilirsiniz.</>}
      </p>
      <div className="actions left">
        {listed.length > 0 && <a className="secondary" href={api.questionsUrl(id)}>Soruları Word olarak indir</a>}
        <label className="attach">+ Soru-cevap belgesi ekle
          <input type="file" accept=".docx,.pdf,.txt" onChange={(event) => { void readFile(event.target.files?.[0]); event.target.value = ""; }} />
        </label>
      </div>
      {note && <p className="hint" role="status">{note}</p>}
      {error && <p className="problem" role="alert">{error}</p>}
      <ol className="questions">
        {listed.map((item, index) => (
          <li key={item.question}>
            <label className="field">
              <span>{index + 1}. {item.question}</span>
              <textarea rows={2} value={answers[item.question] ?? ""} placeholder="Tam cümleyle yazın"
                onChange={(event) => setAnswers((old) => ({ ...old, [item.question]: event.target.value }))} />
            </label>
            {tooShort(item.part, answers[item.question] ?? "") && <p className="warning">Tam cümle yazın. “Evet” gibi bir cevap sorusu olmadan anlaşılmaz.</p>}
          </li>
        ))}
        <li>
          <label className="field">
            <span>Buluşçunun eklemek istediği başka bir bilgi</span>
            <textarea rows={2} value={own} placeholder="Örneğin: Bağlayıcı olarak perçin de kullanılabilir." onChange={(event) => setOwn(event.target.value)} />
          </label>
          {tooShort("", own) && <p className="warning">Tam cümle yazın.</p>}
        </li>
      </ol>
      <footer className="actions">
        <button type="button" className="secondary" disabled={busy} onClick={() => void send(true)}>Cevapsız devam et</button>
        <button type="button" className="primary" disabled={busy || filled === 0 || blocked} onClick={() => void send(false)}>{filled} cevabı işle</button>
      </footer>
    </section>
  );
}
