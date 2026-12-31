// Thin client for the local ARIES Patent Studio API (FastAPI, default http://localhost:8000).
export const API_BASE = process.env.NEXT_PUBLIC_API_BASE ?? "http://localhost:8000";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
  }
}

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* keep statusText */
    }
    throw new ApiError(res.status, detail);
  }
  return res.json() as Promise<T>;
}

export async function apiGet<T = any>(path: string): Promise<T> {
  return handle<T>(await fetch(`${API_BASE}${path}`, { cache: "no-store" }));
}

export async function apiPost<T = any>(path: string, body: unknown): Promise<T> {
  return handle<T>(
    await fetch(`${API_BASE}${path}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }),
  );
}

export async function apiUpload<T = any>(path: string, form: FormData): Promise<T> {
  return handle<T>(await fetch(`${API_BASE}${path}`, { method: "POST", body: form }));
}

export const enc = (s: string) => encodeURIComponent(s);
