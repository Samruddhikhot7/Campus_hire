// Admin API calls through the generated client (src/api/schema.ts: operations and pathFor), with
// the interim X-Dev-* identity (src/api.ts). Responses are passed through unchanged: every
// number on the dashboard comes from the API, none is computed here.
import { ApiError, type Identity, identityHeaders } from "../api";
import { type OperationName, operations, pathFor } from "../api/schema";

export type CallOptions = {
  params?: Record<string, string>;
  query?: Record<string, string | number | boolean | null | undefined>;
  body?: unknown;
  form?: FormData;
  purpose?: string; // X-Purpose: required for a view of one student and for the real-data check
  headers?: Record<string, string>;
};

export function url(op: OperationName, options: Pick<CallOptions, "params" | "query"> = {}): string {
  const path = pathFor(op, options.params);
  const query = Object.entries(options.query ?? {})
    .filter(([, v]) => v !== undefined && v !== null && v !== "")
    .map(([k, v]) => [k, String(v)]);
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

export async function raw(identity: Identity, op: OperationName, options: CallOptions = {}): Promise<Response> {
  const json = options.body !== undefined;
  const response = await fetch(url(op, options), {
    method: operations[op].method,
    body: options.form ?? (json ? JSON.stringify(options.body) : undefined),
    headers: {
      ...(json ? { "Content-Type": "application/json" } : {}),
      ...identityHeaders(identity),
      ...(options.purpose ? { "X-Purpose": options.purpose } : {}),
      ...options.headers,
    },
  });
  if (!response.ok) throw await problem(response);
  return response;
}

export async function call<T>(identity: Identity, op: OperationName, options: CallOptions = {}): Promise<T> {
  const response = await raw(identity, op, options);
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

// 404 report_not_found: the offline step that writes the file has not been run yet.
export const isNotFound = (e: unknown): boolean => e instanceof ApiError && e.status === 404;
