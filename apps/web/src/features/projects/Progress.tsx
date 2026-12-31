"use client";

import { useEffect, useState } from "react";
import { getProgress, type ActionProgress, type RunRecord } from "@/lib/api";
import { NODES } from "./flow";

const POLL_MS = 1500;

/** The step behind an action that runs outside the workflow. */
const DIRECT: Array<[RegExp, string]> = [
  [/extract$/, "technical_extraction"],
  [/retrieval$/, "corporate_retrieval"],
  [/^POST sources/, "document_parsing"],
  [/visual/, "visual_analysis"],
  [/prior-art/, "prior_art_analysis"],
  [/strategy/, "claim_assembly"],
  [/specification/, "specification_generation"],
];

const clock = (ms: number) => {
  const seconds = Math.floor(ms / 1000);
  return seconds < 60 ? `${seconds} sn` : `${Math.floor(seconds / 60)} dk ${seconds % 60} sn`;
};

/** Always in sight while something runs: the step, the time so far, the model requests. */
export function Progress({
  projectKey,
  token,
  runs = [],
  fallback = "İşleniyor",
}: {
  projectKey: string;
  token?: string;
  runs?: RunRecord[];
  fallback?: string;
}) {
  const [started] = useState(() => Date.now());
  const [now, setNow] = useState(started);
  const [seen, setSeen] = useState<ActionProgress | null>(null);

  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    const ask = async () => {
      // A missed answer only means that the last known step stays on screen.
      const next = await getProgress(projectKey, token).catch(() => null);
      if (!active) return;
      if (next?.active) setSeen(next);
      timer = setTimeout(() => void ask(), POLL_MS);
    };
    void ask();
    return () => {
      active = false;
      clearTimeout(timer);
    };
  }, [projectKey, token]);

  const id = seen?.stage ?? DIRECT.find(([pattern]) => pattern.test(seen?.action ?? ""))?.[1];
  const node = NODES.find((n) => n.id === id);
  const before = runs.flatMap((r) => r.nodes).find((n) => n.stage === id)?.duration_ms ?? 0;
  const calls = seen?.llm_calls ?? 0;
  return (
    <div className="progress-bar" role="status" data-phase={node?.phase}>
      <span className="spinner" aria-hidden />
      <div className="grow">
        <strong>{node?.label ?? fallback}</strong>
        <p>
          {seen?.rate_limited
            ? "Model sağlayıcısının dakikalık istek sınırı doldu. Sıra bekleniyor, işlem kendiliğinden sürecek."
            : (node?.what ?? "Sunucudan yanıt bekleniyor.")}
        </p>
      </div>
      <div className="progress-facts" aria-live="off">
        <strong>{clock(Math.max(now - started, seen?.elapsed_ms ?? 0))}</strong>
        <small>
          {[
            calls > 0 && `${calls} model isteği tamamlandı`,
            before > 5000 && `bu adım geçen sefer ${clock(before)} sürdü`,
          ]
            .filter(Boolean)
            .join(", ") || "Sayfayı kapatmayın"}
        </small>
      </div>
      <span className="progress-track" aria-hidden />
    </div>
  );
}
