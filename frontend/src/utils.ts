import type { AnyObj } from "./types";

export function asArray<T = AnyObj>(value: unknown): T[] {
  return Array.isArray(value) ? (value as T[]) : [];
}
