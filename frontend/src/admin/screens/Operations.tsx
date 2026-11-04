// Dashboard › System health: job queue, parser failures, job latency and drift indicators; and
// the audit-log search (Audit & Privacy › Admin access log). Ids and error codes only: no résumé text.
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";

import type { Identity } from "../../api";
import { call } from "../client";
import { DataTable, EmptyState, ErrorNote, fmt, Loading, Metric, Panel, pct } from "../ui";

type Q = { n: number; p50: number | null; p90: number | null; max: number | null };
type Ops = {
  queue: { type: string; status: string; count: number }[];
  latency_seconds: Record<string, { run: Q; wait: Q }>;
  latency_note: string;
  parser_failures: { by_code: Record<string, number>; recent: { resume_id: string; code: string; at: string }[] };
  drift: {
    note: string;
    parse_failure_by_week: { week: string; k: number; n: number; rate: number | null; ci95: [number, number] | null }[];
    match_score_by_week: { week: string; n: number; mean: number }[];
    real_data_vocabulary: { real_mean: number | null; training_reference: { mean: number; p10: number; p90: number } | null } | null | undefined;
  };
};
type DeadLetter = { jobs: { job_id: string; type: string; entity: string; error: string | null; attempts: number; finished_at: string | null }[]; rq_failed_registries: Record<string, number | null> };
type AuditRow = { id: string; at: string; actor_id: string; actor_role: string; action: string; entity: string; entity_id: string | null; purpose: string | null };

export function AuditSearch({ identity }: { identity: Identity }) {
  const [action, setAction] = useState("");
  const [entity, setEntity] = useState("");
  const [query, setQuery] = useState({ action: "", entity: "" });
  const q = useQuery({ queryKey: ["audit", query], queryFn: () => call<AuditRow[]>(identity, "auditLogApiV1AdminAuditLogGet", { query: { action: query.action, entity: query.entity, limit: 100 } }) });
  return (
    <Panel title="Audit-log search">
      <form
        aria-label="Audit-log search"
        className="mb-2 flex flex-wrap items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          setQuery({ action, entity });
        }}
      >
        <label className="text-sm">
          Action (for example student.view)
          <input className="input" value={action} onChange={(e) => setAction(e.target.value)} />
        </label>
        <label className="text-sm">
          Entity (for example posting)
          <input className="input" value={entity} onChange={(e) => setEntity(e.target.value)} />
        </label>
        <button className="btn-secondary">Search</button>
      </form>
      <ErrorNote error={q.error} />
      {q.data && (
        <DataTable
          caption="Audit log"
          columns={[
            { key: "at", label: "When" },
            { key: "who", label: "Who" },
            { key: "a", label: "Action" },
            { key: "e", label: "Entity" },
            { key: "p", label: "Purpose" },
          ]}
          rows={q.data.map((r) => ({ at: new Date(r.at).toLocaleString(), who: `${r.actor_role} ${r.actor_id.slice(0, 8)}`, a: r.action, e: `${r.entity} ${r.entity_id?.slice(0, 8) ?? ""}`, p: r.purpose ?? "–" }))}
        />
      )}
    </Panel>
  );
}

// System health. The audit-log search is its own subtab under Audit & Privacy (audit=false here).
export default function Operations({ identity, audit = true }: { identity: Identity; audit?: boolean }) {
  const q = useQuery({ queryKey: ["operations"], queryFn: () => call<Ops>(identity, "operationsApiV1AdminOperationsGet"), refetchInterval: 15_000 });
  const dead = useQuery({ queryKey: ["dead-letter"], queryFn: () => call<DeadLetter>(identity, "deadLetterApiV1AdminJobsDeadLetterGet") });
  if (q.isLoading) return <Loading />;
  if (q.error || !q.data) return <ErrorNote error={q.error} />;
  const d = q.data;
  return (
    <div className="space-y-4">
      <Panel title="Job queue">
        {d.queue.length === 0 ? <EmptyState>No jobs yet.</EmptyState> : <DataTable caption="Jobs by type and status" columns={[{ key: "t", label: "Type" }, { key: "s", label: "Status" }, { key: "n", label: "Jobs" }]} rows={d.queue.map((r) => ({ t: r.type, s: r.status, n: r.count }))} />}
        {dead.data && (
          <p className="mt-2 text-sm">
            Failed after their last retry: {dead.data.jobs.length} jobs. RQ failed registries:{" "}
            {Object.entries(dead.data.rq_failed_registries)
              .map(([k, v]) => `${k} ${v ?? "–"}`)
              .join(" · ") || "unavailable"}
            .
          </p>
        )}
      </Panel>
      <Panel title="Job latency (seconds, last 30 days)">
        <DataTable
          caption="Job latency"
          columns={[
            { key: "t", label: "Type" },
            { key: "n", label: "Jobs" },
            { key: "run", label: "Run p50 / p90 / max" },
            { key: "wait", label: "Queue wait p50 / p90" },
          ]}
          rows={Object.entries(d.latency_seconds).map(([t, v]) => ({ t, n: v.run.n, run: `${fmt(v.run.p50, 1)} / ${fmt(v.run.p90, 1)} / ${fmt(v.run.max, 1)}`, wait: `${fmt(v.wait.p50, 1)} / ${fmt(v.wait.p90, 1)}` }))}
        />
        <p className="mt-1 text-xs text-gray-700">{d.latency_note}.</p>
      </Panel>
      <Panel title="Parser failures">
        <DataTable caption="Parser failures by code" columns={[{ key: "c", label: "Code" }, { key: "n", label: "Résumés" }]} rows={Object.entries(d.parser_failures.by_code).map(([c, n]) => ({ c, n }))} />
        {d.parser_failures.recent.length > 0 && (
          <details className="mt-2 text-sm">
            <summary>Recent failures (ids and codes)</summary>
            <DataTable caption="Recent parser failures" columns={[{ key: "at", label: "When" }, { key: "id", label: "Résumé" }, { key: "c", label: "Code" }]} rows={d.parser_failures.recent.map((r) => ({ at: new Date(r.at).toLocaleString(), id: r.resume_id.slice(0, 8), c: r.code }))} />
          </details>
        )}
      </Panel>
      <Panel title="Drift indicators">
        <p className="text-sm text-gray-800">{d.drift.note}.</p>
        <DataTable
          caption="Weekly parse-failure rate and mean match score"
          columns={[
            { key: "w", label: "Week" },
            { key: "f", label: "Parse-failure rate [95% CI]" },
            { key: "m", label: "Mean match score (n)" },
          ]}
          rows={d.drift.parse_failure_by_week.map((r) => {
            const m = d.drift.match_score_by_week.find((x) => x.week === r.week);
            return { w: r.week, f: <Metric value={r.rate} ci={r.ci95} percent label="parse_failure_rate" />, m: m ? `${pct(m.mean, 0)} (${m.n})` : "–" };
          })}
        />
        <p className="mt-2 text-sm">
          Real-data vocabulary coverage: {pct(d.drift.real_data_vocabulary?.real_mean)} against the training reference {pct(d.drift.real_data_vocabulary?.training_reference?.mean)} (10th–90th percentile{" "}
          {pct(d.drift.real_data_vocabulary?.training_reference?.p10)}–{pct(d.drift.real_data_vocabulary?.training_reference?.p90)}).
        </p>
      </Panel>
      {audit && <AuditSearch identity={identity} />}
    </div>
  );
}
