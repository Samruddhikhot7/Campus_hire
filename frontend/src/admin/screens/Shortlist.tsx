// Admin 3: the shortlist for one posting. Students who ran an analysis, ranked by match score
// then outlook. It supports people's decisions and makes none: every manual change is an
// override with a reason, kept in the log.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";

import type { Identity } from "../../api";
import type { PostingSummary } from "../../api/schema";
import { call, raw } from "../client";
import { can } from "../roles";
import { DataTable, downloadText, EmptyState, ErrorNote, fmt, Loading, Metric, Panel, pct, SimBadge, SimulationBanner } from "../ui";

type Row = {
  rank: number;
  student_id: string;
  match_score: number | null;
  threshold: number | null;
  passed_gate: boolean | null;
  breakdown: { coverage: number | null; lexical: number | null; semantic: number | null };
  weights_status: string | null;
  reason: string;
  outlook_probability: number | null;
  outlook_interval: [number | null, number | null] | null;
  outlook_label: string | null;
  outlook_data_provenance: string | null;
  outlook_quality: { threshold: number; precision_at_threshold: number; recall_at_threshold: number; placed_rate: number; n_positives: number } | null;
  override: { action: string; reason: string; at: string } | null;
};
type Shortlist = { posting_id: string; posting_version: number; threshold: number | null; n: number; students: Row[]; banner: string | null; note: string; outlook_data_provenance: string | null };
type Override = { student_id: string; action: string; reason: string; by: string; at: string };

function OverrideForm({ identity, postingId, studentId, onDone }: { identity: Identity; postingId: string; studentId: string; onDone: () => void }) {
  const [action, setAction] = useState<"include" | "exclude">("include");
  const [reason, setReason] = useState("");
  const add = useMutation({
    mutationFn: () => call(identity, "addOverrideApiV1AdminShortlistOverridesPost", { body: { posting_id: postingId, student_id: studentId, action, reason } }),
    onSuccess: onDone,
  });
  return (
    <form
      aria-label={`Override for ${studentId}`}
      className="mt-1 flex flex-wrap items-end gap-2"
      onSubmit={(e) => {
        e.preventDefault();
        if (reason.trim()) add.mutate();
      }}
    >
      <select aria-label="Override action" className="rounded border border-gray-500 px-1" value={action} onChange={(e) => setAction(e.target.value as "include" | "exclude")}>
        <option value="include">include</option>
        <option value="exclude">exclude</option>
      </select>
      <input aria-label="Reason (required)" className="input w-48" required placeholder="Reason (required)" value={reason} onChange={(e) => setReason(e.target.value)} />
      <button className="btn-secondary" disabled={!reason.trim() || add.isPending}>
        Record override
      </button>
      <ErrorNote error={add.error} />
    </form>
  );
}

export default function ShortlistScreen({ identity }: { identity: Identity }) {
  const qc = useQueryClient();
  const editor = can(identity.role, "override_shortlist");
  const postings = useQuery({ queryKey: ["postings"], queryFn: () => call<PostingSummary[]>(identity, "listPostingsApiV1PostingsGet", { query: { include_closed: true } }) });
  const [postingId, setPostingId] = useState("");
  const [overriding, setOverriding] = useState<string | null>(null);
  const [exportError, setExportError] = useState<unknown>(null);
  const list = useQuery({ queryKey: ["shortlist", postingId], queryFn: () => call<Shortlist>(identity, "shortlistApiV1AdminShortlistGet", { query: { posting_id: postingId, limit: 500 } }), enabled: !!postingId });
  const log = useQuery({ queryKey: ["overrides", postingId], queryFn: () => call<Override[]>(identity, "listOverridesApiV1AdminShortlistOverridesGet", { query: { posting_id: postingId } }), enabled: !!postingId });

  async function exportCsv() {
    setExportError(null);
    try {
      const r = await raw(identity, "shortlistApiV1AdminShortlistGet", { query: { posting_id: postingId, format: "csv", limit: 500 } });
      downloadText(`shortlist-${postingId}.csv`, await r.text()); // the API adds the SIMULATION line when outlooks are synthetic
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
      {!postingId && <EmptyState>Choose a posting to see its shortlist.</EmptyState>}
      {postingId && list.isLoading && <Loading />}
      <ErrorNote error={list.error ?? exportError} />
      {d && (
        <Panel
          title={`Shortlist (version ${d.posting_version}, threshold ${d.threshold === null ? "not set" : pct(d.threshold, 0)})`}
          simulated={d.outlook_data_provenance === "synthetic"}
          actions={
            <button className="btn-secondary" onClick={exportCsv}>
              Export CSV
            </button>
          }
        >
          <SimulationBanner banner={d.banner} />
          {d.students.length === 0 ? (
            <EmptyState>No student has run an analysis for this posting yet.</EmptyState>
          ) : (
            <div className="max-w-full overflow-x-auto">
              <table className="text-sm" aria-label="Shortlist">
                <thead>
                  <tr className="border-b border-gray-300 text-left align-bottom">
                    <th scope="col" className="pr-3">
                      Rank
                    </th>
                    <th scope="col" className="pr-3">
                      Student
                    </th>
                    <th scope="col" className="pr-3">
                      Match (threshold)
                    </th>
                    <th scope="col" className="pr-3">
                      Breakdown: skills · wording · meaning
                    </th>
                    <th scope="col" className="pr-3">
                      Reason
                    </th>
                    <th scope="col" className="pr-3">
                      Outlook [95% CI]
                    </th>
                    <th scope="col" className="pr-3">
                      Override
                    </th>
                  </tr>
                </thead>
                <tbody>
                  {d.students.map((r) => (
                    <tr key={r.student_id} className="border-b border-gray-100 align-top">
                      <td className="pr-3 font-mono">{r.rank}</td>
                      <td className="pr-3 font-mono">
                        <Link className="underline" to={`/admin/students/${r.student_id}`}>
                          {r.student_id.slice(0, 8)}
                        </Link>
                      </td>
                      <td className="pr-3 font-mono">
                        {pct(r.match_score, 0)} ({pct(r.threshold, 0)}){r.passed_gate === false && <span className="block text-xs">below threshold</span>}
                      </td>
                      <td className="pr-3 font-mono">
                        {pct(r.breakdown.coverage, 0)} · {pct(r.breakdown.lexical, 0)} · {pct(r.breakdown.semantic, 0)}
                        <span className="block text-xs font-sans text-gray-700">weights {r.weights_status ?? "–"}</span>
                      </td>
                      <td className="max-w-xs pr-3">{r.reason}</td>
                      <td className="pr-3">
                        {r.outlook_probability === null ? (
                          <span className="text-gray-700">{r.outlook_label ?? "none"}</span>
                        ) : (
                          <>
                            <Metric value={r.outlook_probability} ci={r.outlook_interval} percent digits={0} label="outlook" />
                            <SimBadge show={r.outlook_data_provenance === "synthetic"} />
                            <span className="block text-xs">{r.outlook_label}</span>
                            {r.outlook_quality && (
                              <span className="block text-xs text-gray-700">
                                at threshold {fmt(r.outlook_quality.threshold, 2)}: precision {pct(r.outlook_quality.precision_at_threshold, 0)}, recall {pct(r.outlook_quality.recall_at_threshold, 0)}, placed rate{" "}
                                {pct(r.outlook_quality.placed_rate)}, {r.outlook_quality.n_positives} positives
                              </span>
                            )}
                          </>
                        )}
                      </td>
                      <td className="pr-3">
                        {r.override ? (
                          <span>
                            <b>{r.override.action}</b>: {r.override.reason}
                          </span>
                        ) : (
                          "–"
                        )}
                        {editor &&
                          (overriding === r.student_id ? (
                            <OverrideForm
                              identity={identity}
                              postingId={postingId}
                              studentId={r.student_id}
                              onDone={() => {
                                setOverriding(null);
                                qc.invalidateQueries({ queryKey: ["shortlist", postingId] });
                                qc.invalidateQueries({ queryKey: ["overrides", postingId] });
                              }}
                            />
                          ) : (
                            <button className="btn-secondary mt-1 block" onClick={() => setOverriding(r.student_id)}>
                              Override…
                            </button>
                          ))}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
          <p className="mt-2 text-xs text-gray-700">{d.note}</p>
        </Panel>
      )}
      {postingId && (
        <Panel title="Override log">
          {log.data && log.data.length > 0 ? (
            <DataTable
              caption="Override log"
              columns={[
                { key: "at", label: "When" },
                { key: "s", label: "Student" },
                { key: "a", label: "Action" },
                { key: "r", label: "Reason" },
                { key: "by", label: "By" },
              ]}
              rows={log.data.map((o) => ({ at: new Date(o.at).toLocaleString(), s: o.student_id.slice(0, 8), a: o.action, r: o.reason, by: o.by.slice(0, 8) }))}
            />
          ) : (
            <EmptyState>No overrides recorded.</EmptyState>
          )}
        </Panel>
      )}
    </div>
  );
}
