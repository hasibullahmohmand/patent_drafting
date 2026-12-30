import type {
  Claim, ClaimStyle, Definition, Figure, History, MemoryItem, Metrics, Part, Plan, Project, ProjectSummary, Step, SystemStatus, TermStatus,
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
  | { step: "parts"; answer: Part[] }
  | { step: "definitions"; answer: Definition[] }
  | { step: "plan"; answer: Plan & { style: ClaimStyle } }
  | { step: "claims"; answer: Claim[] };

export const api = {
  status: () => request<SystemStatus>("/status"),
  memory: () => request<MemoryItem[]>("/memory"),
  projects: () => request<ProjectSummary[]>("/projects"),
  project: (id: string) => request<Project>(`/projects/${id}`),
  history: (id: string) => request<History>(`/projects/${id}/history`),
  create: (title: string, text: string, documents: string[], excluded: string[]) =>
    post<{ id: string }>("/projects", { title, text, documents, exclude_patents: excluded }),
  remove: (id: string) => request<void>(`/projects/${id}`, { method: "DELETE" }),
  answer: (id: string, answer: Answer) => post(`/projects/${id}/answer`, answer),
  reopen: (id: string, step: Step) => post(`/projects/${id}/reopen/${step}`),
  retry: (id: string) => post(`/projects/${id}/retry`),
  share: (id: string) => post<{ shared: number }>(`/projects/${id}/share`),
  rewrite: (id: string, name: string, text: string, direction: string) =>
    post<{ text: string; warnings: string[]; is_safe: boolean }>(`/projects/${id}/rewrite`, { name, text, direction }),
  readFile: (file: File) => upload<{ name: string; text: string }>("/projects/read-file", file),
  metrics: () => request<Metrics>("/metrics"),
  terms: (id: string) => request<TermStatus[]>(`/projects/${id}/terms`),
  addFigure: (id: string, file: File) => upload<Figure[]>(`/projects/${id}/figures`, file),
  saveFigure: (id: string, figure: Figure) =>
    send<Figure[]>("PUT", `/projects/${id}/figures/${figure.id}`, { caption: figure.caption, marks: figure.marks }),
  removeFigure: (id: string, figure: number) => send<Figure[]>("DELETE", `/projects/${id}/figures/${figure}`),
  figureUrl: (id: string, figure: number) => `/api/projects/${id}/figures/${figure}`,
  wordUrl: (id: string) => `/api/projects/${id}/word`,
};

export const message = (error: unknown) => (error instanceof Error ? error.message : "Bilinmeyen bir hata oluştu.");
