import { useEffect, useState } from "react";

import { api, fmt, type Identity } from "../api";
import { ErrorNote, message, Panel } from "./common";

type Report = {
  generated_at: string;
  role_labels: {
    n_resumes: number;
    n_resumes_double_annotated: number;
    kappa_per_role: Record<string, number | null>;
    kappa_target: number;
    kappa_note: string;
    pairs: { annotators: string[]; n_shared: number; kappa_primary: number | null }[];
    flagged: { resume_id: string; external_ref: string | null; disputed_roles: string[]; primary_disagrees: boolean }[];
  };
  fit_ratings: {
    n_pairs: number;
    n_pairs_multi_rated: number;
    n_raters: number;
    krippendorff_alpha_ordinal: number | null;
    alpha_target: number;
    flagged: { pair: string; ratings: number[]; spread: number }[];
  };
};

export default function Agreement({ identity }: { identity: Identity }) {
  const [report, setReport] = useState<Report | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api<Report>(identity, "/admin/annotations/agreement")
      .then(setReport)
      .catch((e) => setError(message(e)));
  }, [identity]);

  const download = () => {
    if (!report) return;
    const url = URL.createObjectURL(new Blob([JSON.stringify(report, null, 1)], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = `agreement-${report.generated_at.slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  if (error) return <ErrorNote error={error} />;
  if (!report) return <p>Loading…</p>;
  const roles = report.role_labels;
  const ratings = report.fit_ratings;
  return (
    <div className="grid gap-4">
      <button className="w-fit rounded border px-3 py-1 text-sm" onClick={download}>
        Export agreement report (JSON)
      </button>
      <Panel title="Role labels: Cohen's κ per role">
        <p className="mb-2 text-sm text-gray-600">
          {roles.n_resumes_double_annotated} of {roles.n_resumes} labelled résumés have two or more annotators. {roles.kappa_note}. Target κ ≥{" "}
          {roles.kappa_target}.
        </p>
        <table className="text-sm">
          <tbody>
            {Object.entries(roles.kappa_per_role).map(([role, k]) => (
              <tr key={role}>
                <td className="pr-4">{role}</td>
                <td className={`font-mono ${k !== null && k < roles.kappa_target ? "text-red-700" : ""}`}>{fmt(k, 2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <h3 className="mt-4 font-medium">Disagreements ({roles.flagged.length})</h3>
        <ul className="text-sm">
          {roles.flagged.map((f) => (
            <li key={f.resume_id}>
              <span className="font-mono">{f.external_ref ?? f.resume_id.slice(0, 8)}</span>: {f.disputed_roles.join(", ") || "roles agree"}
              {f.primary_disagrees ? "; primary role differs" : ""}
            </li>
          ))}
        </ul>
      </Panel>
      <Panel title="Fit ratings: Krippendorff's α (ordinal)">
        <p className="text-sm">
          α = <span className="font-mono">{fmt(ratings.krippendorff_alpha_ordinal, 2)}</span> over {ratings.n_pairs_multi_rated} pairs rated
          by two or more of {ratings.n_raters} raters (target ≥ {ratings.alpha_target}).
        </p>
        <h3 className="mt-4 font-medium">Pairs with a spread of 2 or more ({ratings.flagged.length})</h3>
        <ul className="font-mono text-sm">
          {ratings.flagged.map((f) => (
            <li key={f.pair}>
              {f.pair.slice(0, 8)}… ratings {f.ratings.join(", ")}
            </li>
          ))}
        </ul>
      </Panel>
    </div>
  );
}
