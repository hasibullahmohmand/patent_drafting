import type { ProjectSummary, SystemStatus } from "@/lib/types";

const STEP_NAMES: Record<string, string> = {
  parts: "Unsurlar onay bekliyor",
  questions: "Ek sorular cevap bekliyor",
  revision: "Düzeltmeler onay bekliyor",
  patents: "Benzer patentler onay bekliyor",
  definitions: "Tanımlar onay bekliyor",
  plan: "İstem planı onay bekliyor",
  claims: "İstemler onay bekliyor",
  specification: "Tarifname onay bekliyor",
};

function describe(project: ProjectSummary): { text: string; tone: string } {
  if (project.status === "running") return { text: "Çalışıyor…", tone: "busy" };
  if (project.status === "error") return { text: "Yarıda kaldı", tone: "bad" };
  if (project.status === "done") return { text: "Tamamlandı", tone: "good" };
  return { text: STEP_NAMES[project.step] ?? "Bekliyor", tone: "wait" };
}

interface Props {
  projects: ProjectSummary[];
  status?: SystemStatus;
  active: string;
  onOpen: (id: string) => void;
  onMemory: () => void;
  onMetrics: () => void;
}

export function Sidebar({ projects, status, active, onOpen, onMemory, onMetrics }: Props) {
  return (
    <nav className="sidebar" aria-label="Projeler">
      <div className="brand">
        <span className="logo" aria-hidden>P</span> Patent Asistanı
      </div>
      <button type="button" className="primary wide" onClick={() => onOpen("")}>+ Yeni proje</button>
      <h2 className="side-title">Projeler</h2>
      <ul className="project-list">
        {projects.length === 0 && <li className="muted small">Henüz proje yok.</li>}
        {projects.map((project) => {
          const { text, tone } = describe(project);
          return (
            <li key={project.id}>
              <button type="button" className={active === project.id ? "project active" : "project"}
                aria-current={active === project.id} onClick={() => onOpen(project.id)}>
                <span className="project-title">{project.title}</span>
                <span className="project-status"><i className={`dot ${tone}`} aria-hidden /> {text} · {new Date(project.updated_at).toLocaleString("tr-TR", { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" })}</span>
              </button>
            </li>
          );
        })}
      </ul>
      <button type="button" className={active === "olcumler" ? "project active" : "project"} onClick={onMetrics}><span className="project-title">Ölçümler</span></button>
      <button type="button" className="corpus" onClick={onMemory}>
        <span className="small muted">Kurumsal unsur–tanım tablosu</span>
        <strong>{status ? `${status.definitions.toLocaleString("tr-TR")} kayıt` : "…"}</strong>
        <span className="small muted">+ {status?.memory ?? 0} onaylı hafıza kaydı</span>
        <span className="small local">Bu bilgisayarda · {status?.model ?? ""}</span>
      </button>
    </nav>
  );
}
