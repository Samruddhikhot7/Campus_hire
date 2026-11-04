// Typed fetch helpers. Interim identity: the X-Dev-* headers (DEV_AUTH_ENABLED=true on the
// API), replaced by JWT authentication in module M9.

export type Role = "student" | "admin_viewer" | "admin_editor";
// adminId is the dev identity's id for every role (a student's id when role is "student").
export type Identity = { adminId: string; role: Role };

const KEY = "campus.devIdentity";

export function loadIdentity(): Identity | null {
  try {
    const raw = localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as Identity) : null;
  } catch {
    return null;
  }
}

export function saveIdentity(identity: Identity): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(identity));
  } catch {
    // storage unavailable: identity lasts for this page only
  }
}

export class ApiError extends Error {
  constructor(
    public status: number,
    public code: string,
    message: string,
    public problem: Record<string, unknown> = {},
  ) {
    super(message);
  }
}

export function identityHeaders(identity: Identity): Record<string, string> {
  return identity.role === "student"
    ? { "X-Dev-Student-Id": identity.adminId }
    : { "X-Dev-Admin-Id": identity.adminId, "X-Dev-Role": identity.role };
}

async function send<T>(path: string, init: RequestInit): Promise<T> {
  const response = await fetch(`/api/v1${path}`, init);
  if (!response.ok) {
    let code = "http_error";
    let message = `${response.status} ${response.statusText}`;
    let problem: Record<string, unknown> = {};
    try {
      problem = await response.json();
      code = (problem.code as string) ?? code;
      message = (problem.detail as string) || (problem.title as string) || message;
    } catch {
      // not problem+json
    }
    throw new ApiError(response.status, code, message, problem);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export async function api<T>(identity: Identity, path: string, init?: RequestInit): Promise<T> {
  return send<T>(path, {
    ...init,
    headers: { "Content-Type": "application/json", ...identityHeaders(identity), ...(init?.headers ?? {}) },
  });
}

// multipart/form-data: the browser sets the boundary, so no Content-Type here.
export async function upload<T>(identity: Identity, path: string, form: FormData): Promise<T> {
  return send<T>(path, { method: "POST", body: form, headers: identityHeaders(identity) });
}

// Poll fn every intervalMs until done(result) or the attempts run out (long jobs: BERT on a CPU).
export async function poll<T>(fn: () => Promise<T>, done: (r: T) => boolean, intervalMs = 1500, attempts = 120): Promise<T> {
  for (let i = 0; ; i++) {
    const r = await fn();
    if (done(r) || i >= attempts) return r;
    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
}

export type AnnotationConfig = {
  roles: string[];
  guidelines_version: string;
  rating_scale: Record<string, string>;
};

export type AnnotationItem = {
  resume_id: string;
  external_ref: string | null;
  n_annotators: number;
  mine: Record<string, unknown> | null;
};

export type AnnotationResume = {
  resume_id: string;
  external_ref: string | null;
  text_masked: string;
  mine: Record<string, unknown> | null;
};

export type PostingSummary = {
  posting_id: string;
  version: number;
  company: string;
  title: string;
  role_family?: string | null;
  drive_date?: string | null;
  match_threshold?: number | null;
  status?: string;
  n_skills?: number;
  visible_to_students?: boolean;
  valid_until?: string | null;
};

export type PostingSkill = { skill: string; requirement_type: "mandatory" | "preferred"; weight: number; category?: string };

export type Posting = PostingSummary & {
  version_id: string;
  description: string;
  eligibility: { min_cgpa?: number; branches?: string[]; graduation_years?: number[] };
  skills: PostingSkill[];
};

export type Resume = { id: string; file_type: string; parse_status: string; parse_error: string | null; parse_warnings: string[]; created_at: string };

export type ProfileItem = {
  id: string;
  item_type: string;
  data: { fields?: Record<string, { value: unknown; flagged?: boolean; confidence?: number }> };
  confidence: number;
  flagged: boolean;
  confirmed_by_student: boolean;
};

export type Signal = { score: number | null };
export type Match = {
  match_id: string;
  status: string;
  error: string | null;
  score: number | null;
  weights_validated: boolean | null;
  signals: {
    coverage: Signal & { matched: { skill: string; requirement_type: string; evidence?: string }[]; missing: { skill: string; requirement_type: string }[] };
    lexical: Signal & { available: boolean };
    semantic: Signal & { by_section: Record<string, number> };
  } | null;
  weights: { weights_used?: Record<string, number> } | null;
};

export type Prediction = {
  prediction_id: string;
  status: "pending" | "ready" | "failed";
  kind: "probability" | "readiness";
  model_version: string;
  data_gate_status: string;
  data_provenance: string;
  banner?: string;
  scope_note?: string | null;
  label?: string;
  probability?: number;
  interval?: [number | null, number | null];
  band?: string;
  threshold?: number;
  precision_at_threshold?: number;
  recall_at_threshold?: number;
  placed_rate?: number;
  n_positives?: number;
  academics_source?: string;
  approximations?: string[];
  readiness?: { score: number; eligibility: string; eligibility_reasons: string[] };
  error?: string;
};

export type Explanation = {
  status: "pending" | "ready" | "failed";
  banner?: string;
  explanation?: { baseline: number; output: number; contributions: Record<string, number>; sentences: string[] };
  error?: string;
};

export type RecommendationRow = {
  skill: string;
  requirement_type?: string;
  reason: string;
  evidence_level: number;
  priority: number | null; // null when no posting is open (demand unavailable, docs/recommend.md)
  order: number;
  resource: { title: string; provider: string; url: string; hours: number | null; cost: string }[] | null;
  resource_note: string | null;
  done: boolean;
  what_if: { delta: number; interval: [number | null, number | null] } | null;
};

export type Recommendations = {
  recommendation_id: string;
  status: "pending" | "ready" | "below_threshold";
  focus_skills: RecommendationRow[];
  improve_skills: RecommendationRow[];
  ordering_note?: string | null;
  note?: string;
  scope_note: string;
  data_provenance: string;
  banner?: string;
  what_if: { status: string; reason?: string; label?: string };
};

export type ExperimentCell = {
  task: string;
  representation: string;
  algorithm: string;
  arm: string;
  metric: string;
  mean: number | null;
  sd: number | null;
  ci_low: number | null;
  ci_high: number | null;
  n_folds: number | null;
};

export type ExperimentRun = {
  run_id: string;
  study: string;
  dataset_name: string;
  dataset_sha256: string;
  n_samples: number;
  fold_scheme: string | null;
  finished_at: string;
  summary: {
    tasks?: {
      task: string;
      n: number;
      comparison: { verdict: string; best: string | null; tied_with_best?: string[] };
      shuffled_check: { at_chance: boolean; mean: number; chance: number };
    }[];
    annotator_agreement?: { kappa_per_role?: Record<string, number | null> };
  };
  cells: ExperimentCell[];
};

export const fmt = (x: number | null | undefined, digits = 3): string =>
  x === null || x === undefined ? "–" : x.toFixed(digits);

export const pct = (x: number | null | undefined, digits = 0): string =>
  x === null || x === undefined ? "–" : `${(100 * x).toFixed(digits)}%`;
