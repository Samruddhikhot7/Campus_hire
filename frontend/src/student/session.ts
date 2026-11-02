// The student's session. The access token lives in this module only (memory): never in
// localStorage or sessionStorage. The refresh token is an HttpOnly cookie set by the API, so
// script never sees it; POST /auth/refresh (credentials: "include") returns a new access token.
//
// /auth/login and /auth/refresh are module M9 (docs/architecture.md, API architecture) and do
// not exist in the API yet. Until they do, development builds (VITE_DEV_AUTH=true, with
// DEV_AUTH_ENABLED=true on the API) sign in with the interim X-Dev-Student-Id header, also kept
// in memory only.

export const DEV_AUTH = import.meta.env.VITE_DEV_AUTH === "true";

let accessToken: string | null = null;
let devStudentId: string | null = null;
const listeners = new Set<() => void>();

function changed(): void {
  listeners.forEach((fn) => fn());
}

export function subscribe(fn: () => void): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export const signedIn = (): boolean => accessToken !== null || devStudentId !== null;

export function authHeaders(): Record<string, string> {
  if (accessToken) return { Authorization: `Bearer ${accessToken}` };
  if (devStudentId) return { "X-Dev-Student-Id": devStudentId };
  return {};
}

async function tokenCall(path: string, body?: URLSearchParams): Promise<boolean> {
  const response = await fetch(`/api/v1/auth/${path}`, { method: "POST", body, credentials: "include" });
  if (!response.ok) return false;
  const out = (await response.json()) as { access_token?: string };
  accessToken = out.access_token ?? null;
  changed();
  return accessToken !== null;
}

// OAuth2 password flow (form-encoded username and password).
export async function login(username: string, password: string): Promise<boolean> {
  return tokenCall("login", new URLSearchParams({ username, password }));
}

export async function refresh(): Promise<boolean> {
  if (DEV_AUTH && devStudentId) return false;
  try {
    return await tokenCall("refresh");
  } catch {
    return false;
  }
}

export function devSignIn(studentId: string): void {
  devStudentId = studentId;
  changed();
}

export async function signOut(): Promise<void> {
  if (accessToken) {
    await fetch("/api/v1/auth/logout", { method: "POST", credentials: "include", headers: authHeaders() }).catch(() => undefined);
  }
  accessToken = null;
  devStudentId = null;
  changed();
}
