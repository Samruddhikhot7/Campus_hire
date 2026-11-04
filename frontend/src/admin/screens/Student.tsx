// Admin 4: one student's case. Opening it needs a stated purpose, sent as X-Purpose and written
// to the audit log with the view. Admin viewers see no personal text (the API leaves out the
// masked résumé text and the profile items for them).
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";

import type { Identity } from "../../api";
import { call } from "../client";
import { DataTable, EmptyState, ErrorNote, fmt, Loading, Metric, Note, Panel, pct, PurposeForm, SimBadge, SimulationBanner } from "../ui";

type Outlook = {
  status: string;
  kind: string;
  label?: string;
  probability?: number;
  interval?: [number | null, number | null];
  threshold?: number;
  precision_at_threshold?: number;
  recall_at_threshold?: number;
  placed_rate?: number;
  n_positives?: number;
  model_version: string;
  data_gate_status: string;
  data_provenance: string;
  banner?: string;
  scope_note?: string | null;
  readiness?: { score: number; eligibility: string };
};
type Explanation = { status: string; explanation?: { sentences?: string[]; contributions?: Record<string, number> }; model_version: string; data_provenance: string };
type Detail = {
  student_id: string;
  personal_text: boolean;
  profile: {
    academics: Record<string, unknown>[];
    academics_source: string;
    skills: { skill: string; source: string; confirmed_by_student: boolean }[];
    item_counts: Record<string, number>;
    items?: { id: string; item_type: string; data: { fields?: Record<string, { value: unknown } | unknown> } }[];
  };
  resumes: { resume_id: string; parse_status: string; parse_error: string | null; file_type: string; created_at: string }[];
  resume_text_masked: string | null;
  analyses: {
    analysis_id: string;
    posting_title: string | null;
    company: string | null;
    posting_version: number;
    status: string;
    match: { score: number | null; coverage: number | null; lexical: number | null; semantic: number | null; matched_skills: { skill: string; requirement_type: string }[]; missing_skills: { skill: string; requirement_type: string }[]; weights_status: string } | null;
    gate: { score: number | null; threshold: number | null; passed: boolean | null } | null;
    outlook: Outlook | null;
    explanation: Explanation | null;
    created_at: string | null;
  }[];
  audit_trail: { at: string; actor_id: string; actor_role: string; action: string; purpose: string | null }[];
  banner: string | null;
  audit_note: string;
};

const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const value = (v: unknown) => (v && typeof v === "object" && "value" in (v as object) ? (v as { value: unknown }).value : v);

function OutlookView({ o }: { o: Outlook }) {
  if (o.status !== "ready") return <p className="text-sm">Outlook {o.status}.</p>;
  return (
    <div className="text-sm">
      <SimulationBanner banner={o.banner} />
      {o.kind === "probability" ? (
        <>
          <p>
            <b>{o.label}</b> · <Metric value={o.probability} ci={o.interval} percent digits={0} label="outlook" />
            <SimBadge show={o.data_provenance === "synthetic"} />
          </p>
          <p className="text-xs text-gray-800">
            At threshold {fmt(o.threshold, 2)}: precision {pct(o.precision_at_threshold, 0)}, recall {pct(o.recall_at_threshold, 0)}; placed rate {pct(o.placed_rate)}, {o.n_positives} positives.
          </p>
        </>
      ) : (
        <p>Readiness score (indicative): {fmt(o.readiness?.score, 2)} · eligibility {o.readiness?.eligibility}</p>
      )}
      <p className="text-xs text-gray-700">
        model {o.model_version} · data gate {o.data_gate_status} · data {o.data_provenance}
      </p>
      {o.scope_note && <p className="text-xs text-gray-800">{o.scope_note}</p>}
    </div>
  );
}

export default function Student({ identity }: { identity: Identity }) {
  const { studentId = "" } = useParams();
  const [search] = useSearchParams();
  const [purpose, setPurpose] = useState<string | null>(null);
  const isStudent = UUID.test(studentId);
  const q = useQuery({
    queryKey: ["student", studentId, purpose],
    queryFn: () => call<Detail>(identity, "studentDetailApiV1AdminStudentsStudentIdGet", { params: { student_id: studentId }, purpose: purpose ?? "" }),
    enabled: !!purpose && isStudent,
    retry: false,
    gcTime: 0, // personal data: not kept in the cache after leaving the page
  });

  if (!purpose)
    return (
      <Panel title={`Student ${studentId.slice(0, 12)}`}>
        <PurposeForm prompt="Why are you opening this student's record? Your purpose is written to the audit log with the view." action="Open the record" onSubmit={setPurpose} />
        <Link className="text-sm underline" to={search.get("from") === "study" ? "/admin/analytics/models" : "/admin/applicants"}>
          Back
        </Link>
      </Panel>
    );
  if (!isStudent)
    return (
      <Panel title={`Study record ${studentId}`} simulated>
        <Note>
          This id is a record of the simulated study's test split, not a student of this deployment, so there is no profile, résumé or audit trail to show. Simulated records are read only by the study runner.
        </Note>
        <Link className="text-sm underline" to="/admin/analytics/models">
          Back to the models page
        </Link>
      </Panel>
    );
  if (q.isLoading) return <Loading />;
  if (q.error || !q.data) return <ErrorNote error={q.error} />;
  const d = q.data;
  return (
    <div className="space-y-4">
      <Note>
        {d.audit_note}: “{purpose}”.
      </Note>
      <SimulationBanner banner={d.banner} />
      <Panel title={`Profile: student ${d.student_id.slice(0, 8)}`}>
        <h3 className="font-semibold">Academics ({d.profile.academics_source})</h3>
        {d.profile.academics.length === 0 ? (
          <p className="text-sm">No education entry was parsed.</p>
        ) : (
          <DataTable
            caption={`Academics, ${d.profile.academics_source}`}
            columns={[...new Set(d.profile.academics.flatMap((a) => Object.keys(a)))].map((k) => ({ key: k, label: k.replace(/_/g, " ") }))}
            rows={d.profile.academics.map((a) => Object.fromEntries(Object.entries(a).map(([k, v]) => [k, String(v ?? "–")])))}
          />
        )}
        <h3 className="mt-3 font-semibold">Skills</h3>
        <p className="text-sm">{d.profile.skills.map((s) => `${s.skill}${s.confirmed_by_student ? "" : " (unconfirmed)"}`).join(", ") || "none"}</p>
        <p className="mt-2 text-xs text-gray-700">Profile items: {Object.entries(d.profile.item_counts).map(([k, n]) => `${n} ${k}`).join(", ") || "none"}.</p>
        {d.personal_text && d.profile.items && (
          <details className="mt-2 text-sm">
            <summary>Profile items (personal text)</summary>
            <ul className="ml-5 list-disc">
              {d.profile.items.map((i) => (
                <li key={i.id}>
                  {i.item_type}:{" "}
                  {Object.entries(i.data.fields ?? {})
                    .map(([k, v]) => `${k} ${String(value(v))}`)
                    .join("; ")}
                </li>
              ))}
            </ul>
          </details>
        )}
        {!d.personal_text && <p className="mt-1 text-xs text-gray-700">Personal text (résumé text and profile items) is shown to admin editors only.</p>}
      </Panel>
      <Panel title="Résumé">
        <DataTable
          caption="Résumé versions"
          columns={[
            { key: "at", label: "Uploaded" },
            { key: "t", label: "Type" },
            { key: "s", label: "Parse status" },
          ]}
          rows={d.resumes.map((r) => ({ at: new Date(r.created_at).toLocaleString(), t: r.file_type, s: r.parse_error ? `${r.parse_status} (${r.parse_error})` : r.parse_status }))}
        />
        {d.resume_text_masked && (
          <details className="mt-2 text-sm">
            <summary>Latest résumé text (name, e-mail and phone masked)</summary>
            <pre className="max-h-96 overflow-auto whitespace-pre-wrap rounded bg-gray-100 p-2 text-xs">{d.resume_text_masked}</pre>
          </details>
        )}
      </Panel>
      <Panel title="Matches, outlooks and explanations">
        {d.analyses.length === 0 && <EmptyState>No analysis yet.</EmptyState>}
        <div className="space-y-3">
          {d.analyses.map((a) => (
            <article key={a.analysis_id} className="rounded border border-gray-300 p-2">
              <h3 className="font-semibold">
                {a.company}: {a.posting_title} (v{a.posting_version}) · {a.status}
              </h3>
              {a.match && (
                <p className="text-sm">
                  Match {pct(a.match.score, 0)} (threshold {pct(a.gate?.threshold, 0)}{a.gate?.passed === false ? ", below" : ""}): skills {pct(a.match.coverage, 0)} · wording {pct(a.match.lexical, 0)} · meaning {pct(a.match.semantic, 0)}; weights {a.match.weights_status}. Matched:{" "}
                  {a.match.matched_skills.map((s) => s.skill).join(", ") || "none"}; missing: {a.match.missing_skills.map((s) => `${s.skill} (${s.requirement_type})`).join(", ") || "none"}.
                </p>
              )}
              {a.outlook ? <OutlookView o={a.outlook} /> : <p className="text-sm text-gray-700">No outlook (below the threshold or not computed).</p>}
              {a.explanation?.status === "ready" && a.explanation.explanation && (
                <div className="mt-1 text-sm">
                  <p className="font-medium">
                    Explanation <SimBadge show={a.explanation.data_provenance === "synthetic"} />
                  </p>
                  <ul className="ml-5 list-disc">
                    {(a.explanation.explanation.sentences ?? []).map((s) => (
                      <li key={s}>{s}</li>
                    ))}
                  </ul>
                  <DataTable
                    caption="Section contributions"
                    columns={[
                      { key: "k", label: "Section" },
                      { key: "v", label: "Contribution" },
                    ]}
                    rows={Object.entries(a.explanation.explanation.contributions ?? {}).map(([k, v]) => ({ k, v: fmt(v, 4) }))}
                  />
                </div>
              )}
            </article>
          ))}
        </div>
      </Panel>
      <Panel title="Audit trail of this record">
        <DataTable
          caption="Audit trail"
          columns={[
            { key: "at", label: "When" },
            { key: "who", label: "Who" },
            { key: "a", label: "Action" },
            { key: "p", label: "Purpose" },
          ]}
          rows={d.audit_trail.map((e) => ({ at: new Date(e.at).toLocaleString(), who: `${e.actor_role} ${e.actor_id.slice(0, 8)}`, a: e.action, p: e.purpose ?? "–" }))}
        />
      </Panel>
    </div>
  );
}
