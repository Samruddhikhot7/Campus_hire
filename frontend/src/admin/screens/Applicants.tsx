// Applicants › Applications: the students who applied to one posting (student_applications),
// ranked by the raw similarity score. Filters, not tabs: all, qualified (>= 25), below the
// threshold, pending, analysis failed. Qualifying is not a selection; decisions are people's.
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";

import type { Identity } from "../../api";
import type { PostingSummary } from "../../api/schema";
import { call, raw } from "../client";
import { downloadText, EmptyState, ErrorNote, Loading, Metric, Panel, PurposeForm, SimBadge, SimulationBanner } from "../ui";

const FILTERS = [
  ["all", "All"],
  ["qualified", "Qualified (≥ 25)"],
  ["below_threshold", "Below threshold"],
  ["pending", "Pending"],
  ["analysis_failed", "Analysis failed"],
] as const;
type Filter = (typeof FILTERS)[number][0];

type Outlook = {
  status: string | null;
  kind: "probability" | "readiness" | null;
  label?: string | null;
  placement_probability: number | null;
  interval?: [number, number] | null;
  readiness: { score: number } | null;
  data_provenance: string | null;
};
type Row = {
  application_id: string;
  student_id: string;
  applied_at: string | null;
  application_status: string;
  qualification: Filter;
  similarity_score_100: number | null;
  threshold_100: number;
  passed_threshold: boolean | null;
  outlook: Outlook;
  n_analyses: number;
};
type Applicants = {
  posting_version: number;
  counts: Record<Filter, number>;
  threshold_source: string;
  applicants: Row[];
  outlook_data_provenance: string | null;
  banner: string | null;
  note: string;
};

const QUALIFICATION: Record<Filter, string> = {
  all: "",
  qualified: "qualified",
  below_threshold: "below the threshold",
  pending: "analysis pending",
  analysis_failed: "analysis failed",
};

function OutlookCell({ o }: { o: Outlook }) {
  if (o.placement_probability !== null)
    return (
      <>
        <Metric value={o.placement_probability} ci={o.interval ?? undefined} percent digits={0} label="placement probability" />
        <SimBadge show={o.data_provenance === "synthetic"} />
        {o.label && <span className="block text-xs">{o.label === "likely_placed" ? "at or above" : "below"} the model's decision threshold</span>}
      </>
    );
  if (o.readiness) return <span>indicative readiness {o.readiness.score.toFixed(0)} / 100 (not a placement probability)</span>;
  return <span className="text-gray-700">{o.status === "skipped_below_threshold" ? "no prediction (threshold not met)" : (o.status ?? "none")}</span>;
}

export default function ApplicantsScreen({ identity }: { identity: Identity }) {
  const postings = useQuery({ queryKey: ["postings"], queryFn: () => call<PostingSummary[]>(identity, "listPostingsApiV1PostingsGet", { query: { include_closed: true } }) });
  const [postingId, setPostingId] = useState("");
  const [filter, setFilter] = useState<Filter>("all");
  const [exporting, setExporting] = useState(false);
  const [exportError, setExportError] = useState<unknown>(null);
  const list = useQuery({
    queryKey: ["applicants", postingId, filter],
    queryFn: () => call<Applicants>(identity, "listApplicantsApiV1AdminPostingsPostingIdApplicantsGet", { params: { posting_id: postingId }, query: { qualification: filter, limit: 500 } }),
    enabled: !!postingId,
  });

  async function exportCsv(purpose: string) {
    setExportError(null);
    try {
      const r = await raw(identity, "listApplicantsApiV1AdminPostingsPostingIdApplicantsGet", { params: { posting_id: postingId }, query: { qualification: filter, format: "csv", limit: 500 }, purpose });
      downloadText(`applicants-${postingId}-${filter}.csv`, await r.text()); // the API adds the SIMULATION line when outlooks are synthetic
      setExporting(false);
    } catch (e) {
      setExportError(e);
    }
  }

  const d = list.data;
  return (
    <div className="space-y-4">
      <label className="block text-sm">
        Posting
        <select aria-label="Posting" className="input max-w-xl" value={postingId} onChange={(e) => setPostingId(e.target.value)}>
          <option value="">Choose a posting</option>
          {(postings.data ?? []).map((p) => (
            <option key={p.posting_id} value={p.posting_id}>
              {p.company}: {p.title} (v{p.version}, {p.status})
            </option>
          ))}
        </select>
      </label>
      {!postingId && <EmptyState>Choose a posting to see who applied.</EmptyState>}
      {postingId && (
        <div role="group" aria-label="Filter applicants" className="flex flex-wrap gap-1">
          {FILTERS.map(([key, label]) => (
            <button key={key} aria-pressed={filter === key} className={filter === key ? "btn-primary" : "btn-secondary"} onClick={() => setFilter(key)}>
              {label}
              {d ? ` (${d.counts[key]})` : ""}
            </button>
          ))}
        </div>
      )}
      {postingId && list.isLoading && <Loading />}
      <ErrorNote error={list.error ?? exportError} />
      {d && (
        <Panel
          title={`Applications (version ${d.posting_version}; similarity threshold 25 / 100, ${d.threshold_source})`}
          simulated={d.outlook_data_provenance === "synthetic"}
          actions={
            <button className="btn-secondary" onClick={() => setExporting(true)}>
              Export CSV
            </button>
          }
        >
          <SimulationBanner banner={d.banner} />
          {exporting && <PurposeForm prompt="Why are you exporting this list? It leaves the system." action="Download CSV" onSubmit={(p) => void exportCsv(p)} onCancel={() => setExporting(false)} />}
          {d.applicants.length === 0 ? (
            <EmptyState>No application in this filter.</EmptyState>
          ) : (
            <div className="max-w-full overflow-x-auto">
              <table className="text-sm" aria-label="Applications">
                <thead>
                  <tr className="border-b border-gray-300 text-left align-bottom">
                    <th scope="col" className="pr-3">Student</th>
                    <th scope="col" className="pr-3">Applied</th>
                    <th scope="col" className="pr-3">Similarity (threshold 25)</th>
                    <th scope="col" className="pr-3">Qualification</th>
                    <th scope="col" className="pr-3">Placement outlook</th>
                    <th scope="col" className="pr-3">Analyses</th>
                  </tr>
                </thead>
                <tbody>
                  {d.applicants.map((r) => (
                    <tr key={r.application_id} className="border-b border-gray-100 align-top">
                      <td className="pr-3 font-mono">
                        <Link className="underline" to={`/admin/students/${r.student_id}`}>
                          {r.student_id.slice(0, 8)}
                        </Link>
                      </td>
                      <td className="pr-3">{r.applied_at ? new Date(r.applied_at).toLocaleDateString() : "–"}</td>
                      <td className="pr-3 font-mono">{r.similarity_score_100 === null ? "–" : `${r.similarity_score_100} / 100`}</td>
                      <td className="pr-3">{QUALIFICATION[r.qualification]}</td>
                      <td className="pr-3">
                        <OutlookCell o={r.outlook} />
                      </td>
                      <td className="pr-3 font-mono">{r.n_analyses}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="mt-2 text-xs text-gray-700">{d.note}</p>
        </Panel>
      )}
    </div>
  );
}
