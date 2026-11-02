import { useEffect, useState } from "react";

import { api, type ExperimentCell, type ExperimentRun, fmt, type Identity } from "../api";
import { ErrorNote, message, Panel } from "./common";

const METRICS = ["macro_f1", "balanced_accuracy", "mcc", "log_loss"];

function value(cell: ExperimentCell | undefined) {
  if (!cell) return "–";
  const ci = cell.ci_low !== null ? ` [${fmt(cell.ci_low)}, ${fmt(cell.ci_high)}]` : "";
  return `${fmt(cell.mean)}${ci}`;
}

// Models and experiments: the 12-combination results with 95% bootstrap intervals.
export default function Experiments({ identity }: { identity: Identity }) {
  const [runs, setRuns] = useState<ExperimentRun[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api<ExperimentRun[]>(identity, "/admin/experiments")
      .then(setRuns)
      .catch((e) => setError(message(e)));
  }, [identity]);

  if (error) return <ErrorNote error={error} />;
  if (!runs) return <p>Loading…</p>;
  if (runs.length === 0)
    return (
      <Panel title="Models and experiments">
        <p className="text-sm">No study has been imported yet. It needs real role labels: annotate, then run make role-labels-export and make role-study.</p>
      </Panel>
    );
  const run = runs[0];
  return (
    <div className="grid gap-4">
      <Panel title={`${run.study}: ${run.dataset_name}`}>
        <p className="text-sm text-gray-600">
          n = {run.n_samples} résumés · {run.fold_scheme} · dataset sha256 <span className="font-mono">{run.dataset_sha256.slice(0, 12)}…</span> ·{" "}
          {run.finished_at.slice(0, 10)}
        </p>
        {run.summary.annotator_agreement?.kappa_per_role && (
          <p className="mt-1 text-sm">
            Annotator κ:{" "}
            {Object.entries(run.summary.annotator_agreement.kappa_per_role)
              .map(([r, k]) => `${r} ${fmt(k, 2)}`)
              .join(" · ")}
          </p>
        )}
      </Panel>
      {(run.summary.tasks ?? []).map((task) => {
        const cells = run.cells.filter((c) => c.task === task.task);
        const keys = [...new Set(cells.filter((c) => c.arm !== "extra").map((c) => `${c.arm}|${c.representation}|${c.algorithm}`))];
        const metrics = task.task === "primary" ? [...METRICS.slice(0, 3), "accuracy", "log_loss"] : METRICS;
        return (
          <Panel key={task.task} title={`${task.task === "multilabel" ? "Role suitability (multi-label)" : "Primary role (single-label)"}, n = ${task.n}`}>
            <p className={`mb-2 text-sm font-medium ${task.comparison.verdict.startsWith("winner") ? "text-green-800" : ""}`}>
              Verdict: {task.comparison.verdict}
              {task.comparison.best ? ` (highest mean: ${task.comparison.best})` : ""}
            </p>
            {!task.shuffled_check.at_chance && (
              <ErrorNote error="The shuffled-label control is not at chance: check for leakage before trusting these numbers." />
            )}
            <div className="overflow-x-auto">
              <table className="text-sm">
                <thead>
                  <tr className="text-left">
                    <th className="pr-3">Arm</th>
                    <th className="pr-3">Representation</th>
                    <th className="pr-3">Classifier</th>
                    {metrics.map((m) => (
                      <th key={m} className="pr-3">
                        {m}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {keys.map((key) => {
                    const [arm, rep, alg] = key.split("|");
                    const of = (m: string) => cells.find((c) => c.arm === arm && c.representation === rep && c.algorithm === alg && c.metric === m);
                    return (
                      <tr key={key} className={arm === "control" ? "text-gray-500" : ""}>
                        <td className="pr-3">{arm}</td>
                        <td className="pr-3">{rep}</td>
                        <td className="pr-3">{alg}</td>
                        {metrics.map((m) => (
                          <td key={m} className="whitespace-nowrap pr-3 font-mono">
                            {value(of(m))}
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
            <p className="mt-2 text-xs text-gray-500">Mean over outer folds [95% bootstrap interval over students]. Accuracy is shown only for the single-label arm.</p>
          </Panel>
        );
      })}
    </div>
  );
}
