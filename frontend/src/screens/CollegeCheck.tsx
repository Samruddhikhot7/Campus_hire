import { useEffect, useState } from "react";

import { api, type Identity } from "../api";
import { ErrorNote, message, Note, Panel } from "./common";

type Check = {
  data_provenance: string;
  dataset: string;
  source_sha256: string;
  importer_version: string;
  generated_at: string;
  n_records: number;
  label: { field: string; positives: number; definition: string };
  data_gate: { passed: boolean; positives: number; reasons: string[] };
  branches: Record<string, number> | null;
  end_years: Record<string, number> | null;
  cgpa_missing: number | null;
  flag_counts: Record<string, number> | null;
  use: string;
};

const counts = (c: Record<string, number> | null) =>
  c
    ? Object.entries(c)
        .map(([k, v]) => `${k} ${v}`)
        .join(" · ")
    : "–";

// Admin: the real college dataset, checked on its own (never mixed with the simulated data).
export default function CollegeCheck({ identity }: { identity: Identity }) {
  const [check, setCheck] = useState<Check | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api<Check>(identity, "/admin/college-check")
      .then(setCheck)
      .catch((e) => setError(message(e)));
  }, [identity]);

  if (error) return <ErrorNote error={error.includes("No college") ? `${error}. Run make college-import.` : error} />;
  if (!check) return <p>Loading…</p>;
  return (
    <Panel title={`Real college dataset: ${check.dataset}`}>
      <p className="text-sm text-gray-600">
        data: {check.data_provenance} · {check.importer_version} · generated {check.generated_at.slice(0, 10)} · source sha256 <span className="font-mono">{check.source_sha256.slice(0, 12)}…</span>
      </p>
      <Note>{check.use}</Note>
      <dl className="grid gap-x-4 gap-y-1 break-words text-sm sm:grid-cols-[max-content_1fr]">
        <dt className="font-medium">Records</dt>
        <dd>{check.n_records}</dd>
        <dt className="font-medium">Label</dt>
        <dd>
          {check.label.field}: {check.label.positives} positives. {check.label.definition}
        </dd>
        <dt className="font-medium">Data gate</dt>
        <dd className={check.data_gate.passed ? "" : "text-red-800"}>
          {check.data_gate.passed ? "passed" : "not passed"}: {check.data_gate.reasons.join("; ")}
        </dd>
        <dt className="font-medium">Branches (as stated)</dt>
        <dd>{counts(check.branches)}</dd>
        <dt className="font-medium">End years</dt>
        <dd>{counts(check.end_years)}</dd>
        <dt className="font-medium">CGPA missing</dt>
        <dd>{check.cgpa_missing ?? "–"}</dd>
        <dt className="font-medium">Quality flags</dt>
        <dd>{counts(check.flag_counts)}</dd>
      </dl>
    </Panel>
  );
}
