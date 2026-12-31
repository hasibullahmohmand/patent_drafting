"use client";

import type { ProjectSummary, Runtime } from "@/lib/api";
import { PHASES } from "@/features/projects/flow";
import { CHECKS } from "@/features/tests/scenario";
import { Icon } from "./Icon";
import { isTestProject, type View } from "./Shell";

const PRIVACY: Record<string, string> = {
  restricted: "gizli",
  internal: "kurum içi",
  public: "dış modele açık",
};

/** The list only knows the step the workflow stopped at; its phase is enough to find your way. */
function Inventions({ items, onOpen }: { items: ProjectSummary[]; onOpen: (key: string) => void }) {
  return (
    <ul className="inventions">
      {items.map((p) => {
        const phase = PHASES.find((x) => x.nodes.some((n) => n.id === p.workflow_stage));
        return (
          <li key={p.project_key} data-phase={phase?.id}>
            <button type="button" onClick={() => onOpen(p.project_key)}>
              <span className="grow">
                <strong>{p.title}</strong>
                <small>
                  {p.project_key}, {PRIVACY[p.data_classification]}
                </small>
              </span>
              <span className={phase ? "phase-tag" : "phase-tag is-complete"}>
                {phase?.label ?? "Tamamlandı"}
              </span>
              <Icon name="right" size={16} />
            </button>
          </li>
        );
      })}
    </ul>
  );
}

export function HomeView({
  projects,
  runtime,
  busy,
  onView,
  onOpen,
  onSample,
}: {
  projects: ProjectSummary[];
  runtime: Runtime | null;
  busy: boolean;
  onView: (view: View) => void;
  onOpen: (key: string) => void;
  onSample: () => void;
}) {
  const fromTests = projects.filter((p) => isTestProject(p.project_key));
  const own = projects.filter((p) => !isTestProject(p.project_key));
  return (
    <div className="page">
      <header className="page-head">
        <h1>Ne yapmak istersiniz?</h1>
      </header>
      <div className="modes">
        <section className="mode mode-new">
          <Icon name="file" size={26} />
          <h2>Yeni bir buluş yazdırın</h2>
          <p>Belgeleri yükleyin; analizden Word tarifnameye kadar her adımı siz onaylayın.</p>
          <button type="button" className="primary" onClick={() => onView("new")}>
            Buluş oluştur
          </button>
        </section>
        <section className="mode mode-sample">
          <Icon name="play" size={26} />
          <h2>Hazır örnekle deneyin</h2>
          <p>Dört belgeli, uydurma bir valf sistemi. Kendi belgeniz gerekmez.</p>
          <button type="button" disabled={busy} onClick={onSample}>
            {busy ? "Örnek hazırlanıyor…" : "Örnek buluşu aç"}
          </button>
        </section>
        <section className="mode mode-tests">
          <Icon name="tests" size={26} />
          <h2>Sistemi test edin</h2>
          <p>{CHECKS.length} kuralı baştan sona dener ve sunucuyla konuşmayı gösterir.</p>
          <button type="button" onClick={() => onView("tests")}>
            Testlere git
          </button>
        </section>
      </div>
      <div className="split">
        <section className="card">
          <h2>Buluşlar</h2>
          {own.length ? (
            <Inventions items={own} onOpen={onOpen} />
          ) : (
            <p className="empty">Henüz buluş yok. Yukarıdaki örnekle başlayabilirsiniz.</p>
          )}
          {fromTests.length > 0 && (
            <details>
              <summary>Otomatik testlerden kalan {fromTests.length} kayıt</summary>
              <Inventions items={fromTests} onOpen={onOpen} />
            </details>
          )}
        </section>
        <section className="card">
          <h2>Sistem durumu</h2>
          {runtime ? (
            <dl className="facts-list">
              <dt>Dil modeli</dt>
              <dd>{runtime.is_mock_llm ? "Deneme modeli" : runtime.llm_model_id}</dd>
              <dt>Şekil okuyan model</dt>
              <dd>{runtime.is_mock_llm ? "Deneme modeli" : runtime.vision_model_id}</dd>
              <dt>Çizimler</dt>
              <dd>
                {runtime.reads_figures_with_text ? "Metinle birlikte okunur" : "Ayrı adımda okunur"}
              </dd>
              <dt>Belgeler nereye gider?</dt>
              <dd>
                {runtime.llm_locality === "external_api"
                  ? "Yalnızca izin verilen buluşlar dış modele"
                  : "Bu bilgisayardan çıkmaz"}
              </dd>
              <dt>Kurumun eski tanımları</dt>
              <dd>
                {runtime.llm_locality !== "external_api"
                  ? "Bu bilgisayardan çıkmaz"
                  : runtime.corporate_definitions_shared
                    ? "Dış modele gönderilir"
                    : "Dış modele gönderilmez"}
              </dd>
              <dt>Aramada son sıralama</dt>
              <dd>{runtime.reranker ?? "Birleşik sıralama"}</dd>
              <dt>Metin yazan adımlar</dt>
              <dd>
                {runtime.semantic_agents_mode === "llm" ? "Dil modeliyle" : "Kural tabanlı sürümle"}
              </dd>
              <dt>Çalışma kaydı</dt>
              <dd>{runtime.run_recording ? "Açık" : "Kapalı"}</dd>
            </dl>
          ) : (
            <p className="empty">Sunucu bilgisi alınamadı.</p>
          )}
        </section>
      </div>
    </div>
  );
}
