// Admin 8: data governance. Consent, deletion requests, retention and annotation progress.
import { useQuery } from "@tanstack/react-query";

import type { Identity } from "../../api";
import { call } from "../client";
import { DataTable, ErrorNote, Loading, Note, Panel, Stat } from "../ui";

type Governance = {
  consent: { policy_version: string; active: number; withdrawn: number; older_policy: number; students_in_log: number };
  deletion_requests: Record<string, number>;
  deletion_pending_oldest_days: number | null;
  retention: { status: string; note: string };
  annotations: number;
  annotation_progress: { resumes_loaded_for_annotation: number; by_task: { task: string; labels: number; resumes: number; annotators: number }[] };
  audit_entries_last_30_days: number;
};

export default function GovernanceScreen({ identity }: { identity: Identity }) {
  const q = useQuery({ queryKey: ["governance"], queryFn: () => call<Governance>(identity, "governanceApiV1AdminGovernanceGet") });
  if (q.isLoading) return <Loading />;
  if (q.error || !q.data) return <ErrorNote error={q.error} />;
  const d = q.data;
  return (
    <div className="space-y-4">
      <Panel title={`Consent (policy ${d.consent.policy_version})`}>
        <dl className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <Stat label="Active consent">{d.consent.active}</Stat>
          <Stat label="Withdrawn">{d.consent.withdrawn}</Stat>
          <Stat label="Consented to an older policy">{d.consent.older_policy}</Stat>
          <Stat label="Students in the consent log">{d.consent.students_in_log}</Stat>
        </dl>
      </Panel>
      <Panel title="Deletion requests and retention">
        <DataTable caption="Deletion requests by status" columns={[{ key: "s", label: "Status" }, { key: "n", label: "Requests" }]} rows={Object.entries(d.deletion_requests).map(([s, n]) => ({ s, n }))} />
        {Object.keys(d.deletion_requests).length === 0 && <p className="text-sm">No deletion requests.</p>}
        {d.deletion_pending_oldest_days !== null && <p className="mt-1 text-sm">Oldest open request: {d.deletion_pending_oldest_days} days.</p>}
        <Note>
          Retention jobs: {d.retention.status.replace(/_/g, " ")}. {d.retention.note}.
        </Note>
      </Panel>
      <Panel title="Annotation progress">
        <p className="text-sm">{d.annotation_progress.resumes_loaded_for_annotation} résumés loaded for annotation.</p>
        {d.annotation_progress.by_task.length === 0 ? (
          <p className="text-sm">No annotations yet.</p>
        ) : (
          <DataTable
            caption="Annotations by task"
            columns={[
              { key: "t", label: "Task" },
              { key: "l", label: "Labels" },
              { key: "r", label: "Résumés labelled" },
              { key: "a", label: "Annotators" },
            ]}
            rows={d.annotation_progress.by_task.map((t) => ({ t: t.task, l: t.labels, r: t.resumes, a: t.annotators }))}
          />
        )}
        <p className="mt-1 text-xs text-gray-700">Rater agreement (kappa, alpha) is on the Annotation page.</p>
      </Panel>
      <p className="text-xs text-gray-700">{d.audit_entries_last_30_days} audit-log entries in the last 30 days.</p>
    </div>
  );
}
