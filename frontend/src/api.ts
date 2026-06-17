import type { AnyObj } from "./types";

export async function requestJson<T = AnyObj>(url: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  const isForm = init.body instanceof FormData;
  if (!isForm && init.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(url, { ...init, headers });
  const text = await response.text();
  let data: any = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      data = text;
    }
  }
  if (!response.ok) {
    const detail = data && typeof data === "object" && "detail" in data ? data.detail : `HTTP ${response.status}`;
    throw new Error(String(detail));
  }
  return data as T;
}

export const api = {
  health: () => requestJson("/api/health"),

  // Project APIs
  projects: () => requestJson<{ projects: AnyObj[] }>("/api/projects"),
  createProject: (body: { name: string; description?: string }) =>
    requestJson("/api/projects", {
      method: "POST",
      body: JSON.stringify(body)
    }),

  // Document delete
  deleteDocument: (documentId: string) =>
    requestJson(`/api/documents/${encodeURIComponent(documentId)}`, {
      method: "DELETE"
    }),

  // Document APIs
  documents: (projectId?: string) => {
    const params = projectId ? `?project_id=${encodeURIComponent(projectId)}` : "";
    return requestJson<{ documents: AnyObj[] }>(`/api/documents${params}`);
  },
  status: (documentId: string) => requestJson(`/api/documents/${encodeURIComponent(documentId)}/status`),
  documentDetail: (documentId: string) =>
    requestJson<AnyObj>(`/api/documents/${encodeURIComponent(documentId)}`),
  upload: (file: File, projectId: string = "default") => {
    const form = new FormData();
    form.append("file", file);
    return requestJson(`/api/documents/upload?project_id=${encodeURIComponent(projectId)}`, { method: "POST", body: form });
  },
  prepare: (documentId: string, body: AnyObj) =>
    requestJson(`/api/documents/${encodeURIComponent(documentId)}/prepare`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  ask: (documentId: string, body: AnyObj) =>
    requestJson(`/api/documents/${encodeURIComponent(documentId)}/ask`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  askProject: (projectId: string, body: AnyObj) =>
    requestJson(`/api/projects/${encodeURIComponent(projectId)}/ask`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  projectMessages: (projectId: string, sessionId?: string) => {
    const params = sessionId ? `?session_id=${encodeURIComponent(sessionId)}&limit=200` : "?limit=200";
    return requestJson(`/api/projects/${encodeURIComponent(projectId)}/messages${params}`);
  },
  projectSessions: (projectId: string) =>
    requestJson(`/api/projects/${encodeURIComponent(projectId)}/sessions`),
  createProjectSession: (projectId: string, body: AnyObj = {}) =>
    requestJson(`/api/projects/${encodeURIComponent(projectId)}/sessions`, {
      method: "POST",
      body: JSON.stringify(body)
    }),
  updateProjectSession: (projectId: string, sessionId: string, body: { title: string }) =>
    requestJson(`/api/projects/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}`, {
      method: "PATCH",
      body: JSON.stringify(body)
    }),
  deleteProjectSession: (projectId: string, sessionId: string) =>
    requestJson(`/api/projects/${encodeURIComponent(projectId)}/sessions/${encodeURIComponent(sessionId)}`, {
      method: "DELETE"
    }),
  evaluationLatest: () => requestJson("/api/evaluation/latest")
};
