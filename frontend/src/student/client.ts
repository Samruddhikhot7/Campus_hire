// Student API calls through the generated client (src/api/schema.ts: operations and pathFor).
// Auth headers come from session.ts; a 401 tries one token refresh. Every JSON response is
// passed to provenance.observe so simulation mode is detected wherever it appears.
import { ApiError } from "../api";
import { type OperationName, operations, pathFor } from "../api/schema";
import { observe } from "./provenance";
import { authHeaders, DEV_AUTH, refresh } from "./session";

type CallOptions = {
  params?: Record<string, string>;
  query?: Record<string, string | undefined>;
  body?: unknown;
  form?: FormData;
  headers?: Record<string, string>;
};

export function url(op: OperationName, options: Pick<CallOptions, "params" | "query"> = {}): string {
  const path = pathFor(op, options.params);
  const query = Object.entries(options.query ?? {}).filter((kv): kv is [string, string] => kv[1] !== undefined);
  return query.length ? `${path}?${new URLSearchParams(query)}` : path;
}

async function problem(response: Response): Promise<ApiError> {
  let code = "http_error";
  let message = `${response.status} ${response.statusText}`;
  let body: Record<string, unknown> = {};
  try {
    body = (await response.json()) as Record<string, unknown>;
    code = (body.code as string) ?? code;
    message = (body.detail as string) || (body.title as string) || message;
  } catch {
    // not problem+json
  }
  return new ApiError(response.status, code, message, body);
}

export async function raw(op: OperationName, options: CallOptions = {}, retry = true): Promise<Response> {
  const json = options.body !== undefined;
  const response = await fetch(url(op, options), {
    method: operations[op].method,
    credentials: "include",
    body: options.form ?? (json ? JSON.stringify(options.body) : undefined),
    headers: { ...(json ? { "Content-Type": "application/json" } : {}), ...authHeaders(), ...options.headers },
  });
  if (response.status === 401 && retry && !DEV_AUTH && (await refresh())) return raw(op, options, false);
  if (!response.ok) throw await problem(response);
  return response;
}

export async function call<T>(op: OperationName, options: CallOptions = {}): Promise<T> {
  const response = await raw(op, options);
  if (response.status === 204) return undefined as T;
  const out = (await response.json()) as T;
  observe(out);
  return out;
}

// 409 with a model-related code: no serving model is available (shown as one sentence only).
export const isNoModel = (e: unknown): boolean => e instanceof ApiError && e.status === 409 && /model/.test(e.code);
export const isNoModelCode = (code: string | null | undefined): boolean => !!code && /model_unavailable|no_model|no_serving_model/.test(code);
