"use client";

import { useState } from "react";
import type { Exchange, Runtime } from "@/lib/api";
import { Icon, Ring } from "@/features/shell/Icon";
import { errorText } from "@/features/projects/labels";
import { duration, pretty } from "@/features/projects/NodeInspector";
import { Notice } from "@/features/projects/WorkspacePanels";
import { CHECKS, runScenario, type Result } from "./scenario";

const LIMIT = 6000;
const shorten = (text: string) =>
  text.length > LIMIT ? `${text.slice(0, LIMIT)}\n… (${text.length - LIMIT} karakter daha)` : text;

function Exchanges({ items }: { items: Exchange[] }) {
  return (
    <ol className="exchanges">
      {items.map((e, i) => (
        <li key={i}>
          <details>
            <summary>
              <code>{e.method}</code>
              <code className="path">{decodeURIComponent(e.path)}</code>
              <code className={e.status >= 400 ? "refused" : undefined}>{e.status}</code>
              <code>{duration(e.duration_ms)}</code>
            </summary>
            {e.sent && (
              <>
                <h4>Gönderilen</h4>
                <pre>{shorten(pretty(e.sent))}</pre>
              </>
            )}
            <h4>Gelen</h4>
            <pre>{shorten(pretty(e.received))}</pre>
          </details>
        </li>
      ))}
    </ol>
  );
}

const MARK = { waiting: "Bekliyor", running: "Çalışıyor", ok: "Geçti", bad: "Kaldı" };

export function TestsPage({
  runtime,
  onOpenStep,
}: {
  runtime: Runtime | null;
  onOpenStep: (project: string, node: string) => void;
}) {
  const [results, setResults] = useState<Record<string, Result | "running">>({});
  const [exchanges, setExchanges] = useState<Record<string, Exchange[]>>({});
  const [project, setProject] = useState<string | null>(null);
  const [state, setState] = useState<"idle" | "running" | "finished">("idle");
  const settled = Object.values(results).filter((r): r is Result => r !== "running");
  const passed = settled.filter((r) => r.ok).length;

  async function start() {
    setResults({});
    setExchanges({});
    setProject(null);
    setState("running");
    await runScenario(
      (id, result) => setResults((prev) => ({ ...prev, [id]: result })),
      setProject,
      (id, e) => setExchanges((prev) => ({ ...prev, [id]: [...(prev[id] ?? []), e] })),
    );
    setState("finished");
  }

  return (
    <div className="page">
      <header className="hero">
        <Ring
          value={passed}
          total={CHECKS.length}
          bad={state === "finished" && passed < CHECKS.length}
        />
        <div className="grow">
          <h1>Testler</h1>
          <p>
            Hazır bir örnek buluşu belgeden Word çıktısına kadar götürür ve kuralları tek tek dener.
            Kendi buluşlarınıza dokunmaz.
          </p>
          <p aria-live="polite">
            <strong>
              {state === "finished"
                ? `${passed} / ${CHECKS.length} test geçti`
                : state === "running"
                  ? "Testler çalışıyor"
                  : "Henüz çalıştırılmadı"}
            </strong>
          </p>
        </div>
        <button
          type="button"
          className="primary big"
          disabled={state === "running"}
          onClick={() => void start()}
        >
          {state === "running"
            ? "Çalışıyor…"
            : state === "finished"
              ? "Yeniden çalıştır"
              : "Bütün testleri çalıştır"}
        </button>
      </header>
      <div className="messages">
        {runtime && !runtime.is_mock_llm && state === "idle" && (
          <Notice tone="wait">
            Gerçek model bağlı ({runtime.llm_model_id}). Bu test model isteği gönderir ve
            bütçenizden harcar.
          </Notice>
        )}
        {state === "finished" && settled.length < CHECKS.length && (
          <Notice tone="bad">
            Bir test durunca ona bağlı olan sonraki testler çalıştırılmadı.
          </Notice>
        )}
      </div>

      <ol className="card checks">
        {CHECKS.map((c, i) => {
          const r = results[c.id];
          const look = !r ? "waiting" : r === "running" ? "running" : r.ok ? "ok" : "bad";
          const seen = r && r !== "running" ? r : null;
          const calls = exchanges[c.id] ?? [];
          return (
            <li key={c.id} className={`check-${look}`}>
              <details>
                <summary>
                  <span className="check-icon">
                    {look === "ok" ? (
                      <Icon name="check" size={16} />
                    ) : look === "bad" ? (
                      <Icon name="cross" size={16} />
                    ) : (
                      i + 1
                    )}
                  </span>
                  <strong>{c.name}</strong>
                  <span className="seen">
                    {seen && (seen.ok ? seen.seen : errorText(new Error(seen.seen)))}
                  </span>
                  <span className="check-mark">{MARK[look]}</span>
                </summary>
                <div className="check-body">
                  <dl>
                    <dt>Beklenen</dt>
                    <dd>{c.why}</dd>
                    <dt>Görülen</dt>
                    <dd>
                      {seen
                        ? seen.ok
                          ? seen.seen
                          : errorText(new Error(seen.seen))
                        : "Test henüz sonuçlanmadı."}
                    </dd>
                  </dl>
                  {project && state === "finished" && seen && (
                    <button type="button" onClick={() => onOpenStep(project, c.node)}>
                      Bu adımı akışta incele
                    </button>
                  )}
                  {calls.length > 0 && (
                    <>
                      <h3>Sunucuyla konuşma, {calls.length} istek</h3>
                      <Exchanges items={calls} />
                    </>
                  )}
                </div>
              </details>
            </li>
          );
        })}
      </ol>
    </div>
  );
}
