import type {
  Suggestion,
  Claim, ClaimStyle, Definition, EvidenceNote, Figure, GeneralName, History, InventorAnswer, MemoryItem, Metrics, Part, Plan, Project, ProjectSummary, ReadFile, ReviewResolution, Section, Step, SystemStatus, TermStatus,
} from "./types";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`/api${path}`, { cache: "no-store", ...init });
  } catch {
    throw new Error("Servise ulaşılamadı. API çalışıyor mu?");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    if (typeof body?.detail === "string") throw new Error(body.detail);
    throw new Error(response.status === 422 ? "Eksik veya hatalı bilgi var." : "Servis yanıt vermedi. API çalışıyor mu?");
  }
  return response.status === 204 ? (undefined as T) : response.json();
}

const send = <T>(method: string, path: string, body?: unknown) =>
  request<T>(path, { method, headers: { "Content-Type": "application/json" }, body: body === undefined ? undefined : JSON.stringify(body) });

const post = <T>(path: string, body?: unknown) => send<T>("POST", path, body);

function upload<T>(path: string, file: File) {
  const body = new FormData();
  body.append("file", file);
  return request<T>(path, { method: "POST", body });
}

export type Answer =
  | { step: "parts" | "revision"; answer: Part[] }
  | { step: "questions"; answer: InventorAnswer[] }
  | { step: "patents"; answer: { chosen: string[]; itself: string[] } }
  | { step: "definitions"; answer: Definition[] }
  | { step: "plan"; answer: Plan & { style: ClaimStyle; decision_reason?: string; general?: GeneralName | null } }
  | { step: "claims"; answer: Claim[]; resolutions?: ReviewResolution[]; evidence?: EvidenceNote[] }
  | { step: "specification"; answer: Section[]; resolutions?: ReviewResolution[]; evidence?: EvidenceNote[] };

export const api = {
  status: () => request<SystemStatus>("/status"),
  memory: () => request<MemoryItem[]>("/memory"),
  projects: () => request<ProjectSummary[]>("/projects"),
  project: (id: string) => request<Project>(`/projects/${id}`),
  history: (id: string) => request<History>(`/projects/${id}/history`),
  create: (title: string, text: string, documents: string[], excluded: string[], report: ReadFile["report"], usesCloud: boolean) =>
    post<{ id: string }>("/projects", { title, text, documents, exclude_patents: excluded, report: report?.elements ?? [], report_documents: report?.documents ?? [], report_review_note: report?.review_note ?? "", uses_cloud: usesCloud }),
  remove: (id: string) => request<void>(`/projects/${id}`, { method: "DELETE" }),
  answer: (id: string, answer: Answer) => post(`/projects/${id}/answer`, answer),
  reopen: (id: string, step: Step) => post(`/projects/${id}/reopen/${step}`),
  retry: (id: string) => post(`/projects/${id}/retry`),
  share: (id: string) => post<{ shared: number }>(`/projects/${id}/share`),
  suggest: (id: string, name: string) => post<{ options: Suggestion["options"]; problems: string[] }>(`/projects/${id}/suggest`, { name }),
  rewrite: (id: string, name: string, text: string, direction: string) =>
    post<{ text: string; warnings: string[]; is_safe: boolean }>(`/projects/${id}/rewrite`, { name, text, direction }),
  readFile: (file: File, answers = false) => upload<ReadFile>(`/projects/read-file?answers=${answers}`, file),
  readScan: (file: File, page: number) => upload<{ text: string }>(`/projects/read-scan?page=${page}`, file),
  readText: (name: string, text: string) => post<ReadFile>("/projects/read-text", { name, text }),
  metrics: () => request<Metrics>("/metrics"),
  terms: (id: string) => request<TermStatus[]>(`/projects/${id}/terms`),
  addFigure: (id: string, file: File) => upload<Figure[]>(`/projects/${id}/figures`, file),
  saveFigure: (id: string, figure: Figure) =>
    send<Figure[]>("PUT", `/projects/${id}/figures/${figure.id}`, { caption: figure.caption, marks: figure.marks }),
  removeFigure: (id: string, figure: number) => send<Figure[]>("DELETE", `/projects/${id}/figures/${figure}`),
  readFigure: (id: string, figure: number) => post<Figure[]>(`/projects/${id}/figures/${figure}/read`),
  lineDrawing: (id: string, figure: number, detail: number) => post<Figure[]>(`/projects/${id}/figures/${figure}/lines`, { detail }),
  prepareFigures: (id: string) => post<Figure[]>(`/projects/${id}/figures/prepare`),
  chooseLabel: (id: string, choice: { text: string; name: string; keep: boolean }) => send<Figure[]>("PUT", `/projects/${id}/figures/labels`, choice),
  figureUrl: (id: string, figure: number, version: string) => `/api/projects/${id}/figures/${figure}?v=${encodeURIComponent(version)}`,
  questionsUrl: (id: string) => `/api/projects/${id}/questions/word`,
  readAnswers: (id: string, file: File) => upload<{ answers: InventorAnswer[]; said: string }>(`/projects/${id}/questions/word`, file),
  wordUrl: (id: string) => `/api/projects/${id}/word`,
};

export const message = (error: unknown) => (error instanceof Error ? error.message : "Bilinmeyen bir hata oluştu.");
