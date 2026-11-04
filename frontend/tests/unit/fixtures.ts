// FIXTURE responses for the component tests only. Shapes follow
// backend/app/services/analyses.py::bundle; every value here is test data, not a result.
import type { AnalysisBundle, PlanPayload, PredictionPayload } from "../../src/student/types";

export const FIXTURE_BANNER = "FIXTURE SIMULATION banner text from the API";

const match = {
  match_id: "fixture-match",
  score: 0.71,
  coverage: 0.8,
  lexical: 0.55,
  semantic: 0.66,
  matched_skills: [{ skill: "Python", requirement_type: "mandatory" }],
  missing_skills: [{ skill: "Docker", requirement_type: "preferred" }],
  weights: { coverage: 0.5, lexical: 0.25, semantic: 0.25 },
  weights_status: "unvalidated" as const,
  model_version: "fixture-match-v1",
  data_provenance: "not_applicable",
};

export const plan = (provenance: string): PlanPayload => ({
  recommendation_id: "fixture-rec",
  status: "ready",
  focus_skills: [
    { skill: "Docker", requirement_type: "preferred", reason: "FIXTURE preferred requirement; not found", order: 1, resource: null, resource_note: "no curated resource yet", done: false, what_if: { delta: 0.02, interval: [0.01, 0.03] } },
  ],
  improve_skills: [],
  scope_note: "FIXTURE scope of the plan",
  model_version: "fixture-plan",
  data_provenance: provenance,
  what_if: { status: "ready", label: "association learned from simulated outcomes, not advice about real hiring" },
});

export const prediction = (over: Partial<PredictionPayload> = {}): PredictionPayload => ({
  prediction_id: "fixture-pred",
  status: "ready",
  kind: "probability",
  model_version: "fixture-model-2026-10-01",
  data_gate_status: "passed (synthetic: not evidence for real students)",
  data_provenance: "synthetic",
  created_at: "2026-10-30T10:00:00Z",
  banner: FIXTURE_BANNER,
  label: "likely_placed",
  probability: 0.62,
  interval: [0.5, 0.73],
  band: "medium",
  threshold: 0.41,
  precision_at_threshold: 0.68,
  recall_at_threshold: 0.74,
  placed_rate: 0.3,
  n_positives: 412,
  scope_note: null,
  ...over,
});

export function bundle(over: { provenance?: string; below?: boolean; predict?: PredictionPayload | null; error?: string | null } = {}): AnalysisBundle {
  const provenance = over.provenance ?? "synthetic";
  const below = over.below ?? false;
  const p = over.predict === undefined ? prediction({ data_provenance: provenance, banner: provenance === "synthetic" ? FIXTURE_BANNER : undefined }) : over.predict;
  // Below the fixed 0.25 the stored score is low and the gate keeps the reasons (skill_report.py).
  const m = below ? { ...match, score: 0.249, coverage: 0.2, lexical: 0.25, semantic: 0.3 } : match;
  const reasons = below
    ? {
        summary: "FIXTURE: Your similarity score is 24 out of 100 and the threshold is 25, so it is 1 point short.",
        points_short: 1,
        signals: [],
        reasons: [{ code: "preferred_skills_not_found", text: "FIXTURE: 1 of this posting's 1 preferred skills were not found", skills: ["Docker"] }],
        basis: "the stored similarity result fixture-match",
      }
    : null;
  const recommend = plan(below ? "not_applicable" : provenance);
  if (below) {
    recommend.skill_categories = {
      matched: [{ skill: "Python", requirement_type: "mandatory", weight: 1, evidence_level: 1, evidence: "FIXTURE project", counted_in_similarity: true }],
      weak: [{ skill: "SQL", requirement_type: "mandatory", weight: 1, evidence_level: 0, evidence: "FIXTURE listed only", counted_in_similarity: true }],
      missing: [{ skill: "Docker", requirement_type: "preferred", weight: 0.5, evidence_level: null, evidence: null, counted_in_similarity: false }],
      counts: { matched: 1, weak: 1, missing: 1 },
      definitions: { matched: "FIXTURE matched", weak: "FIXTURE weak", missing: "FIXTURE missing" },
      source: "FIXTURE",
    };
    recommend.job_suggestions = {
      items: [{ code: "add_evidence", skill: "SQL", requirement_type: "mandatory", category: "weak", text: "FIXTURE: Show SQL in a project description", basis: "FIXTURE", resource: null, resource_note: "no curated resource yet" }],
      n: 1,
      note: "FIXTURE suggestions note",
    };
  }
  return {
    analysis_id: "fixture-analysis",
    status: over.error ? "failed" : "ready",
    resume_id: "fixture-resume",
    posting_id: "fixture-posting",
    posting_version: 1,
    created_at: "2026-10-30T10:00:00Z",
    finished_at: "2026-10-30T10:00:05Z",
    error: over.error ?? null,
    below_threshold: below,
    message: below ? "Not a close match for this role yet. Here is how your résumé compares with the job description and the skills to focus on." : null,
    model_version: p?.model_version ?? null,
    data_provenance: below ? "not_applicable" : (p?.data_provenance ?? "not_applicable"),
    banner: below ? null : (p?.banner ?? null),
    scope_note: p?.scope_note ?? null,
    stages: {
      profile: { status: "ready", payload: { academics_source: "as stated on your résumé (unverified)" } },
      match: { status: "ready", payload: m },
      gate: { status: "ready", payload: { score: m.score, score_100: Math.floor(100 * m.score), threshold: 0.25, threshold_source: "fixed policy (2026-11-02), not validated", threshold_policy: "fixed_0.25", passed: !below, message: null, reasons } },
      predict: below ? { status: "skipped_below_threshold" } : p ? { status: p.status, prediction_id: p.prediction_id, payload: p } : { status: "pending" },
      explain: below ? { status: "skipped_below_threshold" } : { status: "available", request: "/api/v1/analyses/fixture-analysis/explain" },
      recommend: { status: below ? "below_threshold" : "ready", recommendation_id: "fixture-rec", payload: recommend },
    },
  };
}
