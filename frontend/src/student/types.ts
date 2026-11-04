// Shapes of the student-facing responses that the generated client types as
// Record<string, unknown>. They mirror backend/app/services/analyses.py (bundle),
// predictions.py (response), explanations.py (response), recommendations.py (response) and
// backend/app/api/me.py. Every field is optional where the API may leave it out.
import type { PostingOut, PostingSummary, ProfileOut, ResumeOut } from "../api/schema";

export type { PostingOut, PostingSummary, ProfileOut, ResumeOut };

export type ConsentRow = { granted: boolean; policy_version: string; at: string };

export type Me = {
  id: string;
  role: string;
  consent: { active: boolean | null; policy_version: string; purposes?: string[]; latest: ConsentRow | null };
};

export type Company = { id: string; name: string; sector: string | null; active: boolean };

export type SkillRef = { skill: string; requirement_type?: string; evidence?: string };

export type MatchPayload = {
  match_id: string;
  score: number | null;
  coverage: number | null;
  lexical: number | null;
  semantic: number | null;
  matched_skills: SkillRef[];
  missing_skills: SkillRef[];
  weights: Record<string, number> | null;
  weights_status: "validated" | "unvalidated";
  model_version: string | null;
  data_provenance: string;
};

// Why a similarity score is below the threshold, from the stored numbers only (skill_report.py).
export type LowScoreReasons = {
  summary: string;
  points_short: number | null;
  signals: { signal: string; label: string; available: boolean; score?: number; score_100?: number; weight?: number; contribution?: number; not_added?: number }[];
  reasons: { code: string; text: string; skills?: string[] }[];
  basis: string;
};

export type GatePayload = {
  score: number | null;
  score_100?: number | null; // floor(100 × score): a shown 25 always means passed
  threshold: number;
  threshold_source: string;
  threshold_policy?: string;
  passed: boolean;
  message: string | null;
  reasons?: LowScoreReasons | null;
};

export type Readiness = {
  score: number;
  eligibility: string;
  eligibility_reasons: string[];
  academics_source?: string;
  data_gate?: { status: string; reasons?: string[]; more_positives_needed?: number | null };
};

export type PredictionPayload = {
  prediction_id: string;
  status: "pending" | "ready" | "failed";
  kind: "probability" | "readiness";
  model_version: string;
  data_gate_status: string;
  data_provenance: string;
  created_at?: string | null;
  banner?: string;
  scope_note?: string | null;
  note?: string;
  label?: string;
  probability?: number;
  interval?: [number | null, number | null];
  interval_note?: string;
  band?: string;
  threshold?: number;
  precision_at_threshold?: number;
  recall_at_threshold?: number;
  placed_rate?: number;
  n_positives?: number;
  academics_source?: string;
  approximations?: string[];
  readiness?: Readiness;
  error?: string | null;
};

export type Contribution = { section?: string; feature?: string; label: string; value?: unknown; contribution: number };

export type ExplanationPart = {
  method?: string;
  units?: string;
  baseline?: number;
  output?: number;
  contributions?: Contribution[] | Record<string, number>;
  top_positive?: Contribution[];
  top_negative?: Contribution[];
  sentences?: string[];
  note?: string;
  label?: string;
  model?: string;
  fidelity?: Record<string, number>;
};

export type ExplanationPayload = {
  explanation_id: string;
  status: "pending" | "ready" | "failed";
  model_version: string;
  data_gate_status: string;
  data_provenance: string;
  banner?: string;
  scope_note?: string | null;
  method?: string;
  explanation?: ExplanationPart;
  companion?: ExplanationPart | null;
  error?: string | null;
};

export type Resource = { title: string; provider: string; url: string; hours: number | null; cost: string };

export type PlanRow = {
  skill: string;
  requirement_type?: string;
  reason: string;
  order: number;
  priority?: number | null; // null when no posting is open (demand unavailable)
  resource: Resource[] | null;
  resource_note: string | null;
  done: boolean;
  what_if: { delta: number; interval: [number | null, number | null] } | null;
};

export type PlanPayload = {
  recommendation_id: string;
  status: "pending" | "ready" | "below_threshold";
  company?: string | null;
  method?: string[];
  focus_skills: PlanRow[];
  improve_skills: PlanRow[];
  ordering_note?: string | null;
  note?: string;
  scope_note?: string;
  model_version?: string;
  data_gate_status?: string;
  data_provenance: string;
  banner?: string;
  what_if: { status: string; reason?: string; label?: string };
  skill_categories?: SkillCategories;
  job_suggestions?: { items: Suggestion[]; n: number; note: string };
};

export type CategoryRow = { skill: string; requirement_type: string; weight: number; evidence_level: number | null; evidence: string | null; counted_in_similarity: boolean | null };
export type SkillCategories = {
  matched: CategoryRow[];
  weak: CategoryRow[];
  missing: CategoryRow[];
  counts: Record<"matched" | "weak" | "missing", number>;
  definitions: Record<"matched" | "weak" | "missing", string>;
  source: string;
};
export type Suggestion = { order?: number; code: string; skill: string; requirement_type: string; category: string; text: string; basis: string; resource: Resource[] | null; resource_note: string | null };

type Stage<P> = { status: string; payload?: P; prediction_id?: string; recommendation_id?: string; reason?: string; request?: string };

export type AnalysisBundle = {
  analysis_id: string;
  status: "queued" | "running" | "ready" | "failed";
  resume_id: string;
  posting_id: string;
  posting_version: number;
  created_at: string | null;
  finished_at: string | null;
  error: string | null;
  below_threshold: boolean;
  message: string | null;
  model_version: string | null;
  data_provenance: string;
  banner: string | null;
  scope_note: string | null;
  stages: {
    profile: Stage<{ academics_source?: string }>;
    match: Stage<MatchPayload>;
    gate: Stage<GatePayload>;
    predict: Stage<PredictionPayload>;
    explain: Stage<ExplanationPayload>;
    recommend: Stage<PlanPayload>;
  };
};

export type AnalysisSummary = { analysis_id: string; status: string; posting_id: string; posting_version: number; created_at: string | null };

export type Job = { id: string; status: string; error: string | null };

// Student applications (GET /applications, /applications/{id}). Not a placement outcome.
export type Qualification = "qualified" | "below_threshold" | "pending" | "analysis_failed";
export type AnalysisLine = {
  analysis_id: string;
  status: string;
  qualification: Qualification;
  posting_version: number;
  threshold_policy: string;
  similarity: { score: number | null; score_100: number | null; passed: boolean | null };
  outlook: { status: string | null; kind: "probability" | "readiness" | null; prediction_id: string | null };
  error: string | null;
  created_at: string | null;
};
export type ApplicationSummary = {
  application_id: string;
  status: string;
  posting_id: string;
  posting_version_applied: number | null;
  title: string | null;
  company: string | null;
  applied_at: string | null;
  threshold_100: number;
  threshold_source: string;
  qualification: Qualification;
  latest_analysis_id: string | null;
  latest: AnalysisLine | null;
};
export type ApplicationDetail = ApplicationSummary & { analysis: AnalysisBundle | null; history: AnalysisLine[] };
