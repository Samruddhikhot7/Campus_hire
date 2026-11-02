// Shared admin components. Rules carried here so each screen gets them for free:
// - every metric is shown with its 95% interval (Metric), or says that none is stored;
// - accuracy is never shown without the predict-everyone-not-placed baseline (AccuracyCell);
// - synthetic results carry the banner at the top and a "simulation" badge on each title;
// - every chart has a "view as table" toggle with the same numbers, and CSV exports of
//   synthetic tables start with the line "SIMULATION: synthetic data".
import { type ReactNode, useId, useState } from "react";

export const fmt = (x: number | null | undefined, digits = 3): string =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : x.toFixed(digits);
export const pct = (x: number | null | undefined, digits = 1): string =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : `${(100 * x).toFixed(digits)}%`;
export const message = (e: unknown): string => (e instanceof Error ? e.message : String(e));

export type Interval = [number | null, number | null] | null | undefined;

export function ErrorNote({ error }: { error: unknown }) {
  if (!error) return null;
  return (
    <p role="alert" className="my-2 rounded border border-red-300 bg-red-50 p-2 text-sm text-red-900">
      {message(error)}
    </p>
  );
}

export function Note({ children }: { children: ReactNode }) {
  return <p className="my-2 rounded border border-blue-200 bg-blue-50 p-2 text-sm text-blue-950">{children}</p>;
}

export function EmptyState({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="rounded border border-dashed border-gray-400 bg-white p-6 text-center text-sm text-gray-800">
      {children}
    </p>
  );
}

export function Loading() {
  return (
    <p role="status" className="text-sm text-gray-700">
      Loading…
    </p>
  );
}

// The text comes from the API (CLAUDE.md rule 1).
export function SimulationBanner({ banner }: { banner?: string | null }) {
  if (!banner) return null;
  return (
    <p role="note" aria-label="Simulation mode" className="my-2 rounded border-2 border-amber-500 bg-amber-50 p-2 text-sm font-semibold text-amber-950">
      {banner}
    </p>
  );
}

export function DemonstrationBanner({ banner }: { banner?: string | null }) {
  if (!banner) return null;
  return (
    <p role="note" aria-label="Demonstration on real résumés" className="my-2 rounded border-2 border-violet-600 bg-violet-50 p-2 text-sm font-semibold text-violet-950">
      {banner}
    </p>
  );
}

export function SimBadge({ show = true }: { show?: boolean }) {
  if (!show) return null;
  return <span className="ml-2 rounded bg-amber-200 px-1.5 py-0.5 align-middle text-xs font-semibold text-amber-950">simulation</span>;
}

export function Panel({ title, simulated, actions, children, id }: { title: string; simulated?: boolean; actions?: ReactNode; children: ReactNode; id?: string }) {
  const auto = useId();
  const headingId = `${id ?? auto}-title`;
  return (
    <section aria-labelledby={headingId} id={id} className="min-w-0 rounded border border-gray-300 bg-white p-4">
      <div className="mb-3 flex flex-wrap items-start gap-2">
        <h2 id={headingId} className="text-lg font-semibold text-gray-950">
          {title}
          <SimBadge show={!!simulated} />
        </h2>
        {actions && <div className="flex min-w-0 max-w-full flex-wrap gap-2 sm:ml-auto">{actions}</div>}
      </div>
      {children}
    </section>
  );
}

// A value with its 95% interval. data-metric and data-ci let the tests check that every
// rendered metric carries an interval (or says plainly that none was stored).
export function Metric({ value, ci, digits, percent = false, label }: { value: number | null | undefined; ci?: Interval; digits?: number; percent?: boolean; label?: string }) {
  digits = digits ?? (percent ? 1 : 3);
  const f = (x: number | null | undefined) => (percent ? pct(x, digits) : fmt(x, digits));
  const has = !!ci && ci[0] !== null && ci[1] !== null;
  return (
    <span data-metric={label ?? ""} data-ci={has ? `${ci![0]},${ci![1]}` : "none"} className="font-mono">
      {f(value)}
      {has ? (
        <span className="whitespace-nowrap text-gray-700">
          {" "}
          [{f(ci![0])}, {f(ci![1])}]
        </span>
      ) : (
        value !== null && value !== undefined && <span className="text-xs text-gray-700"> (no interval stored)</span>
      )}
    </span>
  );
}

// Accuracy only ever beside the predict-everyone-not-placed baseline (CLAUDE.md rule 9).
export function AccuracyCell({ accuracy, baseline, ci, baselineCi }: { accuracy: number | null | undefined; baseline: number | null | undefined; ci?: Interval; baselineCi?: Interval }) {
  return (
    <span className="whitespace-nowrap">
      <Metric value={accuracy} ci={ci} percent label="accuracy" /> <span className="text-xs text-gray-700">vs all-not-placed</span>{" "}
      <Metric value={baseline} ci={baselineCi} percent label="accuracy_all_not_placed" />
    </span>
  );
}

// The CSV text: synthetic tables start with the simulation line (CLAUDE.md rule 1).
export function toCsv(header: string[], rows: (string | number | null | undefined)[][], synthetic: boolean): string {
  const cell = (v: string | number | null | undefined) => {
    const s = v === null || v === undefined ? "" : String(v);
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };
  const lines = [header, ...rows].map((r) => r.map(cell).join(","));
  return (synthetic ? ["SIMULATION: synthetic data", ...lines] : lines).join("\n") + "\n";
}

export function downloadText(name: string, text: string, type = "text/csv") {
  const blob = new Blob([text], { type });
  const href = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = href;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}

export function CsvButton({ name, header, rows, synthetic }: { name: string; header: string[]; rows: (string | number | null | undefined)[][]; synthetic: boolean }) {
  return (
    <button type="button" className="btn-secondary" onClick={() => downloadText(name, toCsv(header, rows, synthetic))}>
      Export CSV
    </button>
  );
}

export type Column = { key: string; label: string };

export function DataTable({ columns, rows, caption }: { columns: Column[]; rows: Record<string, ReactNode>[]; caption: string }) {
  return (
    <div className="max-w-full overflow-x-auto">
      <table className="min-w-full text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead>
          <tr className="border-b border-gray-300 text-left align-bottom">
            {columns.map((c) => (
              <th key={c.key} scope="col" className="py-1 pr-3 font-semibold">
                {c.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-gray-100">
              {columns.map((c) => (
                <td key={c.key} className="py-1 pr-3 align-top">
                  {r[c.key]}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// A chart with its "view as table" toggle and a text summary for screen readers. Recharts'
// accessibility layer makes each plot a tab stop whose tooltip moves with the arrow keys.
export function ChartFrame({ title, summary, simulated, chart, table, note, actions, warnings }: { title: string; summary: string; simulated: boolean; chart: ReactNode; table: ReactNode; note?: ReactNode; actions?: ReactNode; warnings?: string[] }) {
  const [asTable, setAsTable] = useState(false);
  return (
    <Panel
      title={title}
      simulated={simulated}
      actions={
        <>
          {actions}
          <button type="button" className="btn-secondary" aria-pressed={asTable} onClick={() => setAsTable(!asTable)}>
            {asTable ? "View as chart" : "View as table"}
          </button>
        </>
      }
    >
      {warnings && warnings.length > 0 && (
        <details className="mb-2 rounded border border-orange-400 bg-orange-50 p-1 text-xs text-orange-950">
          <summary>{warnings.length} grid-edge warnings stored with these cells</summary>
          <ul aria-label="Grid-edge warnings" className="list-disc pl-6">
            {warnings.map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </details>
      )}
      {asTable ? (
        table
      ) : (
        <figure className="w-full">
          <figcaption className="sr-only">{summary}</figcaption>
          {chart}
        </figure>
      )}
      {note && <div className="mt-2 text-xs text-gray-700">{note}</div>}
    </Panel>
  );
}

// A stated purpose before a view of one student or a run on the real dataset; it is sent as
// X-Purpose and written to the audit log with the action.
export function PurposeForm({ prompt, action, onSubmit, onCancel }: { prompt: string; action: string; onSubmit: (purpose: string) => void; onCancel?: () => void }) {
  const [purpose, setPurpose] = useState("");
  const id = useId();
  return (
    <form
      className="my-2 space-y-2 rounded border border-gray-400 bg-gray-50 p-3"
      onSubmit={(e) => {
        e.preventDefault();
        if (purpose.trim()) onSubmit(purpose.trim());
      }}
    >
      <label htmlFor={id} className="block text-sm font-medium">
        {prompt}
      </label>
      <input id={id} className="input" value={purpose} onChange={(e) => setPurpose(e.target.value)} required placeholder="Purpose (written to the audit log)" />
      <div className="flex gap-2">
        <button className="btn-primary" disabled={!purpose.trim()}>
          {action}
        </button>
        {onCancel && (
          <button type="button" className="btn-secondary" onClick={onCancel}>
            Cancel
          </button>
        )}
      </div>
    </form>
  );
}

export function Stat({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="rounded border border-gray-300 bg-white p-3">
      <dt className="text-xs text-gray-700">{label}</dt>
      <dd className="mt-1 text-lg font-semibold text-gray-950">{children}</dd>
    </div>
  );
}
