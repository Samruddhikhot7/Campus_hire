// Admin 7: feedback analytics. Aspect x sentiment counts per company or drive from the lexicon
// baseline, and an import form for admin editors. The API returns counts only: no feedback
// text and no student identifier, for any role (docs/feedback.md).
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import type { Identity } from "../../api";
import { call } from "../client";
import { can } from "../roles";
import { sequential } from "../study/derive";
import { ChartFrame, DataTable, EmptyState, ErrorNote, Loading, Note, Panel } from "../ui";

type Group = { drive_or_company: string; n_feedback: number; cells: Record<string, Record<string, number>> };
type Analytics = {
  status: "empty" | "ready";
  message?: string;
  data_provenance?: string;
  method?: string;
  method_note?: string;
  aspects?: string[];
  sentiments?: string[];
  n_feedback?: number;
  n_feedback_unmatched_company?: number;
  groups: Group[];
  rows?: { drive_or_company: string; aspect: string; sentiment: string; count: number }[];
  model_confidence?: { per_text: null; note: string };
};

function ImportForm({ identity }: { identity: Identity }) {
  const qc = useQueryClient();
  const [file, setFile] = useState<File | null>(null);
  const run = useMutation({
    mutationFn: () => {
      const form = new FormData();
      form.append("file", file as File);
      return call<{ rows_total: number; rows_imported: number; rows_dropped_no_consent: number; rows_dropped_invalid: number; rows_dropped_unknown_company?: number }>(identity, "importFeedbackApiV1AdminFeedbackImportPost", {
        form,
        headers: { "Idempotency-Key": crypto.randomUUID() },
      });
    },
    onSuccess: () => qc.invalidateQueries({ queryKey: ["feedback"] }),
  });
  return (
    <Panel title="Import feedback">
      <form
        aria-label="Import feedback"
        className="flex flex-wrap items-end gap-2"
        onSubmit={(e) => {
          e.preventDefault();
          if (file) run.mutate();
        }}
      >
        <label className="text-sm">
          CSV file (drive_or_company, text, date, consent)
          <input className="input" type="file" accept=".csv,text/csv" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
        </label>
        <button className="btn-primary" disabled={!file || run.isPending}>
          Import
        </button>
      </form>
      <p className="mt-1 text-xs text-gray-700">
        Only rows with consent are kept; drive_or_company must be the name of a company already in the system; text is masked before it is stored; other columns are ignored.
      </p>
      <ErrorNote error={run.error} />
      {run.data && (
        <Note>
          Imported {run.data.rows_imported} of {run.data.rows_total} rows; {run.data.rows_dropped_no_consent} dropped without consent, {run.data.rows_dropped_invalid} invalid
          {run.data.rows_dropped_unknown_company ? `, ${run.data.rows_dropped_unknown_company} not a known company (not stored)` : ""}.
        </Note>
      )}
    </Panel>
  );
}

function Heat({ g, aspects, sentiments }: { g: Group; aspects: string[]; sentiments: string[] }) {
  const max = Math.max(1, ...aspects.flatMap((a) => sentiments.map((s) => g.cells[a]?.[s] ?? 0)));
  const rows = aspects.map((a) => ({ aspect: a, ...Object.fromEntries(sentiments.map((s) => [s, g.cells[a]?.[s] ?? 0])) }));
  return (
    <ChartFrame
      title={`${g.drive_or_company} (${g.n_feedback} comments)`}
      simulated={false}
      summary={`Aspect by sentiment counts for ${g.drive_or_company}, ${g.n_feedback} comments.`}
      chart={
        <table className="text-sm" aria-label={`Aspect by sentiment: ${g.drive_or_company}`}>
          <thead>
            <tr>
              <th scope="col" className="p-1 text-left">
                Aspect
              </th>
              {sentiments.map((s) => (
                <th key={s} scope="col" className="p-1">
                  {s}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {aspects.map((a) => (
              <tr key={a}>
                <th scope="row" className="p-1 text-left font-normal">
                  {a}
                </th>
                {sentiments.map((s) => {
                  const n = g.cells[a]?.[s] ?? 0;
                  const c = sequential(n, 0, max);
                  return (
                    <td key={s} className="border-2 border-white p-2 text-center font-mono" style={{ background: c.fill, color: c.ink }}>
                      {n}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      }
      table={<DataTable caption={g.drive_or_company} columns={[{ key: "aspect", label: "Aspect" }, ...sentiments.map((s) => ({ key: s, label: s }))]} rows={rows} />}
      note="Counts of comments mentioning each aspect. Darker: more comments."
    />
  );
}

export default function Feedback({ identity }: { identity: Identity }) {
  const q = useQuery({ queryKey: ["feedback"], queryFn: () => call<Analytics>(identity, "feedbackAnalyticsApiV1AdminFeedbackAnalyticsGet") });
  const editor = can(identity.role, "import_feedback");
  const d = q.data;
  return (
    <div className="space-y-4">
      {editor && <ImportForm identity={identity} />}
      {q.isLoading && <Loading />}
      <ErrorNote error={q.error} />
      {d?.status === "empty" && <EmptyState>{d.message ?? "no feedback imported"}</EmptyState>}
      {d?.status === "ready" && (
        <>
          <Note>
            {d.n_feedback} consented comments · method {d.method}: {d.method_note}. Model confidence: {d.model_confidence?.note}.
          </Note>
          {d.groups.map((g) => (
            <Heat key={g.drive_or_company} g={g} aspects={d.aspects ?? []} sentiments={d.sentiments ?? []} />
          ))}
          {!!d.n_feedback_unmatched_company && <p className="text-xs text-gray-700">{d.n_feedback_unmatched_company} older comments name no known company and are not shown by name.</p>}
          <p className="text-xs text-gray-700">Counts only: no comment text and no student identifier is shown, for any role.</p>
        </>
      )}
    </div>
  );
}
