import type { RetrievalMode } from "./types";

export const MODE_LABELS: Record<RetrievalMode, string> = {
  text: "Text",
  summary: "Summary",
  multimodal: "Multimodal",
};

export const PROCESSING_STATUSES = new Set(["uploaded", "pending", "processing", "running"]);

export function sleep(ms: number) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

export function messageId(prefix: string) {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

export function errorText(error: unknown) {
  return error instanceof Error ? error.message : "未知错误";
}
