// The 16 panels of the Models and experiments page. Every number is read from the stored study
// results (/admin/placement-study and its detail routes); the only thing that moves in the
// browser is the marker along a saved threshold sweep. All 12 cells and every reference arm
// appear in every chart and table; the serving model has the one accent colour.
import { useState } from "react";
import { Link } from "react-router-dom";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";

import { AccuracyCell, ChartFrame, CsvButton, DataTable, fmt, Metric, Note, Panel, pct, SimulationBanner } from "../ui";
import {
  armLabel,
  CLASSIFIERS,
  clfLabel,
  confusionAt,
  diverging,
  heatmap,
  METRICS,
  type MetricKey,
  NEUTRAL_COLOUR,
  nearestSweepIndex,
  pairStat,
  repLabel,
  REPRESENTATIONS,
  scoresFor,
  SERVING_COLOUR,
  sequential,
  type SortDir,
  type SortKey,
  sortArms,
} from "./derive";
import type { Arm, CellDetail, ComparisonMatrix, LearningCurves, ModelRecord, Scores, Study } from "./types";

export type StudyData = {
  study: Study;
  cells: Record<string, CellDetail | undefined>;
  matrix: ComparisonMatrix | null;
  learning: LearningCurves | null;
};

const SIM = true; // every panel here is derived from the synthetic study
const ci = (s: Scores | null | undefined, k: string) => s?.ci95?.[k] ?? null;
const shown = (study: Study) => study.arms.filter((a) => a.kind !== "control");
const dash = (a: Arm) => (a.kind === "reference" ? "6 3" : a.kind === "control" ? "2 3" : undefined);
const stroke = (a: Arm) => (a.is_serving_cell ? SERVING_COLOUR : NEUTRAL_COLOUR);
const width = (a: Arm) => (a.is_serving_cell ? 3 : 1);
const warningText = (a: Arm) => a.grid_edge_warnings.map((w) => `${armLabel(a)}: ${w.param} = ${String(w.value)} on the ${w.edge} edge of the grid (${w.action})`);
const allWarnings = (arms: Arm[]) => arms.flatMap(warningText);

function ScenarioSelect({ study, value, onChange, id }: { study: Study; value: string; onChange: (s: string) => void; id: string }) {
  return (
    <label htmlFor={id} className="text-sm">
      Academic scenario{" "}
      <select id={id} className="w-full rounded border border-gray-500 px-1 py-0.5 sm:w-auto" value={value} onChange={(e) => onChange(e.target.value)}>
        {Object.entries(study.scenarios).map(([k, label]) => (
          <option key={k} value={k}>
            ({k}) {label}
          </option>
        ))}
      </select>
    </label>
  );
}

function MetricSelect({ value, onChange, id, keys }: { value: MetricKey; onChange: (m: MetricKey) => void; id: string; keys?: MetricKey[] }) {
  return (
    <label htmlFor={id} className="text-sm">
      Metric{" "}
      <select id={id} className="w-full rounded border border-gray-500 px-1 py-0.5 sm:w-auto" value={value} onChange={(e) => onChange(e.target.value as MetricKey)}>
        {METRICS.filter((m) => !keys || keys.includes(m.key)).map((m) => (
          <option key={m.key} value={m.key}>
            {m.label}
          </option>
        ))}
      </select>
    </label>
  );
}

function ArmName({ a }: { a: Arm }) {
  return (
    <span className={a.is_serving_cell ? "font-semibold text-blue-900" : ""}>
      {armLabel(a)}
      {a.is_serving_cell && <span className="ml-1 rounded bg-blue-800 px-1 text-xs text-white">serving</span>}
      {a.kind === "reference" && <span className="ml-1 rounded border border-gray-500 px-1 text-xs">reference</span>}
      {a.kind === "control" && <span className="ml-1 rounded border border-gray-500 px-1 text-xs">control</span>}
      {a.grid_edge_warnings.length > 0 && (
        <span className="ml-1 rounded bg-orange-200 px-1 text-xs text-orange-950" title={warningText(a).join("; ")}>
          grid edge
        </span>
      )}
    </span>
  );
}

// ---------------------------------------------------------------------------- 1 serving model

export function ServingPanel({ study, models, editor, onApprove, onPromote, busy }: { study: Study; models: ModelRecord[] | undefined; editor: boolean; onApprove: (id: string) => void; onPromote: (id: string) => void; busy: boolean }) {
  const serving = study.arms.find((a) => a.is_serving_cell);
  const pool = study.arms.filter((a) => a.kind !== "control").length;
  const t = serving?.test;
  const reg = study.serving_registered;
  const record = models?.[0] as (ModelRecord & { approvals?: { by: string; at: string }[] }) | undefined;
  return (
    <Panel title="1 · Serving model: TF-IDF + BERT + Random Forest" simulated={SIM} id="panel-serving">
      <p className="text-sm text-gray-800">Fixed by project decision (configs/placement_study.yaml: serving.cell). The study ranks it; it does not choose it.</p>
      {study.serving_statement && <Note>{study.serving_statement}</Note>}
      {serving && t ? (
        <dl className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2">
          <dt className="text-gray-700">Rank (of {pool}: 12 cells and the reference arms)</dt>
          <dd>
            validation {study.serving_rank.validation_rank ?? "–"} · test {study.serving_rank.test_rank ?? "–"}
          </dd>
          <dt className="text-gray-700">Validation PR-AUC ± bootstrap SE</dt>
          <dd className="font-mono" data-metric="validation_pr_auc" data-ci={serving.validation?.pr_auc_bootstrap_se != null ? "se" : "none"}>
            {fmt(serving.validation?.pr_auc)} ± {fmt(serving.validation?.pr_auc_bootstrap_se)} ({serving.validation?.n_positives} positives)
          </dd>
          <dt className="text-gray-700">Test PR-AUC [95% CI]</dt>
          <dd>
            <Metric value={t.pr_auc} ci={ci(t, "pr_auc")} label="pr_auc" />
          </dd>
          <dt className="text-gray-700">Test ROC-AUC [95% CI]</dt>
          <dd>
            <Metric value={t.roc_auc} ci={ci(t, "roc_auc")} label="roc_auc" />
          </dd>
          <dt className="text-gray-700">Study threshold (max F1 on validation)</dt>
          <dd className="font-mono">{fmt(serving.threshold)}</dd>
          <dt className="text-gray-700">Test precision / recall at that threshold</dt>
          <dd>
            <Metric value={t.precision} ci={ci(t, "precision")} label="precision" /> / <Metric value={t.recall} ci={ci(t, "recall")} label="recall" />
          </dd>
          <dt className="text-gray-700">Placed rate · positives (test)</dt>
          <dd className="font-mono">
            {pct(t.placed_rate)} · {t.n_positives} of {t.n}
          </dd>
          {reg && (
            <>
              <dt className="text-gray-700">Served threshold (calibrated model, chosen on validation)</dt>
              <dd className="font-mono" data-metric="served_threshold" data-ci="none">
                {fmt(reg.threshold)} · precision {pct(reg.validation_precision)} · recall {pct(reg.validation_recall)} (validation, no interval stored)
              </dd>
            </>
          )}
          {study.serving_paired_difference && (
            <>
              <dt className="text-gray-700">Test PR-AUC minus the best arm ({study.serving_best_by_test})</dt>
              <dd>
                <Metric value={study.serving_paired_difference.difference} ci={study.serving_paired_difference.ci95} label="paired_difference" /> · Holm p {fmt(study.serving_paired_difference.p_holm, 3)}
              </dd>
            </>
          )}
        </dl>
      ) : (
        <p className="text-sm">The serving cell has no stored result yet.</p>
      )}
      <h3 className="mt-4 font-semibold">Status and promotion</h3>
      {!models && <p className="text-sm">Loading the registry…</p>}
      {models?.length === 0 && <p className="text-sm">No serving-cell record is registered (make placement-study-register).</p>}
      {record && (
        <div className="text-sm">
          <p>
            <span className="break-all font-mono">{record.version}</span> · status <b>{record.status}</b> · data gate {record.gate?.display_status ?? record.data_gate_status} · data {record.data_provenance}
          </p>
          <ul aria-label="Promotion checklist" className="ml-5 mt-1 list-disc">
            {(record.promotion_checklist ?? []).map((c) => (
              <li key={c.item} className={c.passed ? "" : "text-red-900"}>
                {c.passed ? "✓" : "✗"} {c.item}: {c.passed ? "passed" : "not passed"}
                {c.detail ? ` (${c.detail})` : ""}
              </li>
            ))}
            <li className={record.approvals?.length ? "" : "text-red-900"}>
              {record.approvals?.length ? "✓" : "✗"} second approver: {record.approvals?.length ? `approved by ${record.approvals.map((a) => a.by.slice(0, 8)).join(", ")}` : "no approval yet"}
            </li>
          </ul>
          {editor && record.status === "candidate" && (
            <div className="mt-2 flex gap-2">
              <button className="btn-secondary" disabled={busy} onClick={() => onApprove(record.id)}>
                Approve (second approver)
              </button>
              <button className="btn-primary" disabled={busy} onClick={() => onPromote(record.id)}>
                Promote
              </button>
            </div>
          )}
        </div>
      )}
    </Panel>
  );
}

// ---------------------------------------------------------------------------- 2 leaderboard

export function LeaderboardPanel({ study }: { study: Study }) {
  const [scenario, setScenario] = useState("a");
  const [sort, setSort] = useState<{ key: SortKey; dir: SortDir }>({ key: "pr_auc", dir: "desc" });
  const rows = sortArms(study.arms, scenario, sort.key, sort.dir);
  const toggle = (key: SortKey) => setSort((s) => ({ key, dir: s.key === key && s.dir === "desc" ? "asc" : "desc" }));
  const header = (key: SortKey, label: string) => (
    <th key={key} scope="col" aria-sort={sort.key === key ? (sort.dir === "asc" ? "ascending" : "descending") : "none"} className="py-1 pr-3">
      <button type="button" className="font-semibold underline decoration-dotted" onClick={() => toggle(key)}>
        {label}
        {sort.key === key ? (sort.dir === "asc" ? " ▲" : " ▼") : ""}
      </button>
    </th>
  );
  const metrics = METRICS.filter((m) => m.key !== "accuracy");
  const csvRows = rows.map((a) => {
    const s = scoresFor(a, scenario);
    return [
      a.arm,
      a.kind,
      ...metrics.flatMap((m) => [s?.[m.key] ?? null, ci(s, m.key)?.[0] ?? null, ci(s, m.key)?.[1] ?? null]),
      s?.accuracy ?? null,
      s?.accuracy_all_not_placed ?? null,
      s?.n_positives ?? null,
      s?.n ?? null,
    ];
  });
  return (
    <Panel
      title="2 · Leaderboard (test split)"
      simulated={SIM}
      id="panel-leaderboard"
      actions={
        <CsvButton
          name={`placement-study-leaderboard-${scenario}.csv`}
          synthetic
          header={["arm", "kind", ...metrics.flatMap((m) => [m.key, `${m.key}_ci_low`, `${m.key}_ci_high`]), "accuracy", "accuracy_all_not_placed", "n_positives", "n"]}
          rows={csvRows}
        />
      }
    >
      <div className="mb-2">
        <ScenarioSelect study={study} value={scenario} onChange={setScenario} id="leaderboard-scenario" />
      </div>
      {allWarnings(study.arms).length > 0 && (
        <details className="mb-2 rounded border border-orange-400 bg-orange-50 p-1 text-xs text-orange-950">
          <summary>{allWarnings(study.arms).length} grid-edge warnings stored with the cells (marked "grid edge" beside each arm)</summary>
          <ul aria-label="Grid-edge warnings" className="list-disc pl-6">
            {allWarnings(study.arms).map((w) => (
              <li key={w}>{w}</li>
            ))}
          </ul>
        </details>
      )}
      <div className="max-w-full overflow-x-auto">
        <table className="text-sm" aria-label="Leaderboard">
          <thead>
            <tr className="border-b border-gray-300 text-left align-bottom">
              {header("arm", "Arm")}
              {metrics.map((m) => header(m.key, `${m.label} [95% CI]`))}
              {header("accuracy", "Accuracy vs all-not-placed [95% CI]")}
              {header("n_positives", "Positives / n")}
            </tr>
          </thead>
          <tbody>
            {rows.map((a) => {
              const s = scoresFor(a, scenario);
              return (
                <tr key={a.arm} data-arm={a.arm} className={`border-b border-gray-100 ${a.is_serving_cell ? "bg-blue-50" : ""}`}>
                  <th scope="row" className="min-w-[15rem] py-1 pr-3 text-left font-normal">
                    <ArmName a={a} />
                  </th>
                  {metrics.map((m) => (
                    <td key={m.key} className="py-1 pr-3">
                      {s ? <Metric value={s[m.key]} ci={ci(s, m.key)} label={m.key} /> : "not scored"}
                    </td>
                  ))}
                  <td className="py-1 pr-3">{s ? <AccuracyCell accuracy={s.accuracy} baseline={s.accuracy_all_not_placed} ci={ci(s, "accuracy")} baselineCi={ci(s, "accuracy_all_not_placed")} /> : "–"}</td>
                  <td className="py-1 pr-3 font-mono">{s ? `${s.n_positives} / ${s.n}` : "–"}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-gray-700">
        Precision, recall, F1, MCC and accuracy are at each arm's threshold chosen on validation (maximum F1). Scenarios (b) and (c) reuse the model trained in (a). The shuffled-label control should score
        at chance.
      </p>
    </Panel>
  );
}

// ---------------------------------------------------------------------------- 3 heat map

export function HeatmapPanel({ study }: { study: Study }) {
  const [metric, setMetric] = useState<MetricKey>("pr_auc");
  const grid = heatmap(study.arms, metric, "a");
  const values = grid.flat().map((c) => c.value).filter((v): v is number => v !== null);
  const lo = Math.min(...values);
  const hi = Math.max(...values);
  const lower = METRICS.find((m) => m.key === metric)?.higherIsBetter === false;
  const label = METRICS.find((m) => m.key === metric)?.label ?? metric;
  const plain = grid.flat().map((c) => ({
    rep: repLabel(c.representation),
    clf: clfLabel(c.classifier),
    value: <Metric value={c.value} ci={c.ci} label={metric} />,
    pos: c.n_positives ?? "–",
  }));
  return (
    <ChartFrame
      title="3 · Heat map: 4 representations × 3 classifiers"
      simulated={SIM}
      summary={`${label} on the test split for the 12 cells, rows are representations and columns are classifiers. Values range from ${fmt(lo)} to ${fmt(hi)}.`}
      warnings={allWarnings(study.arms.filter((a) => a.kind === "cell"))}
      actions={<MetricSelect value={metric} onChange={setMetric} id="heatmap-metric" />}
      chart={
        <div className="max-w-full overflow-x-auto">
          <table className="text-sm" aria-label={`Heat map of ${label}`}>
            <thead>
              <tr>
                <th scope="col" className="p-1 text-left">
                  Representation
                </th>
                {CLASSIFIERS.map((c) => (
                  <th key={c} scope="col" className="p-1 text-left">
                    {clfLabel(c)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {grid.map((row, i) => (
                <tr key={REPRESENTATIONS[i]}>
                  <th scope="row" className="p-1 text-left font-normal">
                    {repLabel(REPRESENTATIONS[i])}
                  </th>
                  {row.map((c) => {
                    const colour = sequential(lower && c.value !== null ? hi + lo - c.value : c.value, lo, hi);
                    return (
                      <td
                        key={c.classifier}
                        data-heat={`${c.representation}__${c.classifier}`}
                        className={`border-2 p-2 ${c.arm?.is_serving_cell ? "border-blue-950" : "border-white"}`}
                        style={{ background: colour.fill, color: colour.ink }}
                      >
                        <span className="block font-mono font-semibold">{fmt(c.value)}</span>
                        <span className="block font-mono text-xs" data-metric={metric} data-ci={c.ci ? `${c.ci[0]},${c.ci[1]}` : "none"}>
                          [{fmt(c.ci?.[0])}, {fmt(c.ci?.[1])}]
                        </span>
                        <span className="block text-xs">{c.n_positives ?? "–"} positives</span>
                        {c.arm?.is_serving_cell && <span className="block text-xs font-semibold">serving</span>}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      }
      table={
        <DataTable
          caption={`${label} by representation and classifier`}
          columns={[
            { key: "rep", label: "Representation" },
            { key: "clf", label: "Classifier" },
            { key: "value", label: `${label} [95% CI]` },
            { key: "pos", label: "Positives" },
          ]}
          rows={plain}
        />
      }
      note={`Scenario (a). Darker is ${lower ? "lower (better for Brier)" : "higher"}; the serving cell has a dark border. Value and interval are printed in each cell.`}
    />
  );
}

// ---------------------------------------------------------------------------- 4 forest plot

export function ForestPanel({ study }: { study: Study }) {
  const [scenario, setScenario] = useState("a");
  const arms = study.arms;
  const rowH = 22;
  const left = 330;
  const plotW = 260;
  const gap = 40;
  const top = 26;
  const h = top + arms.length * rowH + 24;
  const placed = scoresFor(arms[0], scenario)?.placed_rate ?? null;
  const ceiling = study.ceiling;
  const columns: { key: "pr_auc" | "roc_auc"; label: string; chance: number | null; ceiling: number | null; domain: [number, number] }[] = (
    [
      { key: "pr_auc", label: "PR-AUC", chance: placed, ceiling: ceiling?.pr_auc ?? null },
      { key: "roc_auc", label: "ROC-AUC", chance: 0.5, ceiling: ceiling?.roc_auc ?? null },
    ] as const
  ).map((c) => {
    // The axis spans the stored intervals, chance and the ceiling (rounded out to 0.05).
    const ends = arms.flatMap((a) => {
      const s = scoresFor(a, scenario);
      return [s?.[c.key], ...(ci(s, c.key) ?? [])].filter((v): v is number => v !== null && v !== undefined);
    });
    const all = [...ends, ...(c.chance !== null ? [c.chance] : []), ...(c.ceiling !== null ? [c.ceiling] : [])];
    const lo = Math.max(0, Math.floor(Math.min(...all) * 20) / 20);
    const hi = Math.min(1, Math.ceil(Math.max(...all) * 20) / 20);
    return { ...c, domain: [lo, hi > lo ? hi : lo + 0.05] as [number, number] };
  });
  const x = (v: number, col: number) => {
    const [lo, hi] = columns[col].domain;
    return left + col * (plotW + gap) + ((v - lo) / (hi - lo)) * plotW;
  };
  const ticks = (col: number) => {
    const [lo, hi] = columns[col].domain;
    return [0, 0.25, 0.5, 0.75, 1].map((t) => lo + t * (hi - lo));
  };
  const svgW = left + 2 * plotW + gap + 10;
  return (
    <ChartFrame
      title="4 · Forest plot: test PR-AUC and ROC-AUC with 95% intervals"
      simulated={SIM}
      summary={`Point estimates and 95% bootstrap intervals for ${arms.length} arms, scenario ${scenario}. Chance line at the placed rate for PR-AUC and 0.5 for ROC-AUC.`}
      actions={<ScenarioSelect study={study} value={scenario} onChange={setScenario} id="forest-scenario" />}
      warnings={allWarnings(arms)}
      chart={
        <div className="max-w-full overflow-x-auto">
          <svg width={svgW} height={h} className="text-xs" aria-hidden="true">
            {columns.map((c, col) => (
              <g key={c.key}>
                <text x={left + col * (plotW + gap) + plotW / 2} y={14} textAnchor="middle" className="fill-gray-900 font-semibold">
                  {c.label}
                </text>
                {ticks(col).map((t) => (
                  <g key={t}>
                    <line x1={x(t, col)} x2={x(t, col)} y1={top} y2={h - 18} stroke="#e1e0d9" />
                    <text x={x(t, col)} y={h - 4} textAnchor="middle" className="fill-gray-700">
                      {fmt(t, 2)}
                    </text>
                  </g>
                ))}
                {c.chance !== null && <line x1={x(c.chance, col)} x2={x(c.chance, col)} y1={top} y2={h - 18} stroke="#0b0b0b" strokeDasharray="4 3" />}
                {c.ceiling !== null && <line x1={x(c.ceiling, col)} x2={x(c.ceiling, col)} y1={top} y2={h - 18} stroke="#6250d6" strokeDasharray="1 3" strokeWidth={2} />}
              </g>
            ))}
            {arms.map((a, i) => {
              const s = scoresFor(a, scenario);
              const y = top + i * rowH + rowH / 2;
              return (
                <g key={a.arm}>
                  <text x={left - 8} y={y + 4} textAnchor="end" className={a.is_serving_cell ? "fill-blue-900 font-semibold" : "fill-gray-900"}>
                    {armLabel(a).slice(0, 52)}
                  </text>
                  {s &&
                    columns.map((c, col) => {
                      const v = s[c.key];
                      const iv = ci(s, c.key);
                      if (v === null) return null;
                      return (
                        <g key={c.key}>
                          {iv && iv[0] !== null && iv[1] !== null && <line x1={x(iv[0], col)} x2={x(iv[1], col)} y1={y} y2={y} stroke={stroke(a)} strokeWidth={a.is_serving_cell ? 3 : 2} />}
                          <rect x={x(v, col) - 4} y={y - 4} width={8} height={8} rx={a.kind === "cell" ? 4 : 0} fill={stroke(a)} stroke="#ffffff" strokeWidth={2} />
                        </g>
                      );
                    })}
                </g>
              );
            })}
          </svg>
        </div>
      }
      table={
        <DataTable
          caption="Forest plot values"
          columns={[
            { key: "arm", label: "Arm" },
            { key: "pr", label: "PR-AUC [95% CI]" },
            { key: "roc", label: "ROC-AUC [95% CI]" },
            { key: "pos", label: "Positives / n" },
          ]}
          rows={arms.map((a) => {
            const s = scoresFor(a, scenario);
            return {
              arm: <ArmName a={a} />,
              pr: <Metric value={s?.pr_auc} ci={ci(s, "pr_auc")} label="pr_auc" />,
              roc: <Metric value={s?.roc_auc} ci={ci(s, "roc_auc")} label="roc_auc" />,
              pos: s ? `${s.n_positives} / ${s.n}` : "–",
            };
          })}
        />
      }
      note={
        <>
          Each axis spans the stored intervals. Dashed black line: chance (PR-AUC at the placed rate {pct(placed)}; ROC-AUC 0.5). Round markers: the 12 cells; square markers: reference arms and the control.{" "}
          {ceiling ? (
            <span>
              Dotted violet line: ceiling from the study config (PR-AUC {fmt(ceiling.pr_auc)}, ROC-AUC {fmt(ceiling.roc_auc)}). Source: {ceiling.source}
            </span>
          ) : (
            <span>No ceiling is configured (study config key `ceiling`, with its source).</span>
          )}
        </>
      }
    />
  );
}

// ---------------------------------------------------------------------------- 5, 6 curves

type XY = { x: number; y: number };

function CurveChart({ series, xLabel, yLabel, reference }: { series: { arm: Arm; points: XY[] }[]; xLabel: string; yLabel: string; reference?: { kind: "diagonal" } | { kind: "horizontal"; y: number; label: string } }) {
  const ordered = [...series].sort((a, b) => Number(a.arm.is_serving_cell) - Number(b.arm.is_serving_cell)); // serving drawn last, on top
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
        <CartesianGrid stroke="#e1e0d9" />
        <XAxis type="number" dataKey="x" domain={[0, 1]} label={{ value: xLabel, position: "insideBottom", offset: -12 }} tick={{ fontSize: 11 }} />
        <YAxis type="number" domain={[0, 1]} label={{ value: yLabel, angle: -90, position: "insideLeft" }} tick={{ fontSize: 11 }} />
        <Tooltip formatter={(v) => fmt(Number(v))} labelFormatter={(v) => `${xLabel} ${fmt(Number(v))}`} />
        {reference?.kind === "diagonal" && <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#0b0b0b" strokeDasharray="4 3" label={{ value: "chance", position: "insideTopLeft", fontSize: 11 }} />}
        {reference?.kind === "horizontal" && <ReferenceLine y={reference.y} stroke="#0b0b0b" strokeDasharray="4 3" label={{ value: reference.label, position: "insideTopRight", fontSize: 11 }} />}
        {ordered.map(({ arm, points }) => (
          <Line key={arm.arm} data={points} dataKey="y" name={armLabel(arm)} type="linear" dot={false} stroke={stroke(arm)} strokeWidth={width(arm)} strokeDasharray={dash(arm)} isAnimationActive={false} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

function ArmPicker({ arms, selected, onChange, label }: { arms: Arm[]; selected: Set<string>; onChange: (s: Set<string>) => void; label: string }) {
  return (
    <fieldset className="mb-2 text-xs">
      <legend className="font-medium">{label}</legend>
      <div className="flex flex-wrap gap-x-3 gap-y-1">
        {arms.map((a) => (
          <label key={a.arm} className="flex items-center gap-1">
            <input
              type="checkbox"
              className="h-6 w-6"
              checked={selected.has(a.arm)}
              onChange={(e) => {
                const next = new Set(selected);
                if (e.target.checked) next.add(a.arm);
                else next.delete(a.arm);
                onChange(next);
              }}
            />
            <span className={a.is_serving_cell ? "font-semibold text-blue-900" : ""}>{armLabel(a)}</span>
          </label>
        ))}
      </div>
    </fieldset>
  );
}

function curveTable(series: { arm: Arm; points: XY[] }[], xKey: string, yKey: string) {
  return (
    <div className="max-h-80 overflow-auto">
      {series.map(({ arm, points }) => (
        <details key={arm.arm} className="mb-1 text-sm">
          <summary>
            {armLabel(arm)} ({points.length} stored points)
          </summary>
          <DataTable caption={`${armLabel(arm)} curve`} columns={[{ key: "x", label: xKey }, { key: "y", label: yKey }]} rows={points.map((p) => ({ x: fmt(p.x), y: fmt(p.y) }))} />
        </details>
      ))}
    </div>
  );
}

export function RocPanel({ data }: { data: StudyData }) {
  const arms = shown(data.study);
  const [selected, setSelected] = useState<Set<string>>(() => new Set(arms.map((a) => a.arm)));
  const series = arms
    .filter((a) => selected.has(a.arm))
    .map((arm) => {
      const c = data.cells[arm.arm]?.curves.roc;
      return { arm, points: c ? c.fpr.map((x, i) => ({ x, y: c.tpr[i] })) : [] };
    });
  return (
    <ChartFrame
      title="5 · ROC curves (test, scenario a)"
      simulated={SIM}
      summary={`ROC curves of ${series.length} arms; the serving cell is the thick blue line, other cells are grey, reference arms dashed. The dashed diagonal is chance.`}
      chart={
        <>
          <ArmPicker arms={arms} selected={selected} onChange={setSelected} label="Arms on the chart (all 12 cells and the reference arms by default)" />
          <CurveChart series={series} xLabel="False positive rate" yLabel="True positive rate" reference={{ kind: "diagonal" }} />
        </>
      }
      table={curveTable(series, "False positive rate", "True positive rate")}
      note={<>ROC-AUC with intervals for each arm is in the leaderboard. {data.study.sample_sizes.positives?.test ?? "–"} positives in the test split.</>}
    />
  );
}

export function PrPanel({ data }: { data: StudyData }) {
  const arms = shown(data.study);
  const [selected, setSelected] = useState<Set<string>>(() => new Set(arms.map((a) => a.arm)));
  const placed = data.study.arms[0]?.test?.placed_rate ?? null;
  const series = arms
    .filter((a) => selected.has(a.arm))
    .map((arm) => {
      const c = data.cells[arm.arm]?.curves.pr;
      return { arm, points: c ? c.recall.map((x, i) => ({ x, y: c.precision[i] })).sort((p, q) => p.x - q.x) : [] };
    });
  return (
    <ChartFrame
      title="6 · Precision-recall curves (test, scenario a)"
      simulated={SIM}
      summary={`Precision against recall for ${series.length} arms. The dashed line is the placed rate ${pct(placed)}, the precision of guessing.`}
      chart={
        <>
          <ArmPicker arms={arms} selected={selected} onChange={setSelected} label="Arms on the chart" />
          <CurveChart series={series} xLabel="Recall" yLabel="Precision" reference={placed !== null ? { kind: "horizontal", y: placed, label: `placed rate ${pct(placed)}` } : undefined} />
        </>
      }
      table={curveTable(series, "Recall", "Precision")}
      note={<>{data.study.sample_sizes.positives?.test ?? "–"} positives in the test split. PR-AUC with intervals is in the leaderboard.</>}
    />
  );
}

// ---------------------------------------------------------------------------- 7 threshold explorer

export function ThresholdPanel({ data }: { data: StudyData }) {
  const arms = data.study.arms.filter((a) => a.classifier !== "majority");
  const [armName, setArmName] = useState(() => data.study.serving_cell ?? arms[0]?.arm ?? "");
  const arm = arms.find((a) => a.arm === armName);
  const curves = data.cells[armName]?.curves;
  const sweep = curves?.threshold_sweep ?? [];
  const chosen = nearestSweepIndex(sweep, arm?.threshold);
  const [index, setIndex] = useState<number | null>(null);
  const at = index ?? chosen;
  const point = sweep[at];
  const t = arm?.test;
  const n = t?.n ?? 0;
  const positives = t?.n_positives ?? 0;
  const cm = point ? confusionAt(point, n, positives) : null;
  const atChosen = at === chosen && curves;
  const shownCm = atChosen ? curves.confusion_matrix : cm;
  const rows = sweep.map((p) => ({ x: p.threshold, precision: p.precision, recall: p.recall, f1: p.f1, flagged: p.n_flagged }));
  return (
    <ChartFrame
      title="7 · Threshold explorer (saved sweep, test split)"
      simulated={SIM}
      summary={`Precision, recall and F1 of ${arm ? armLabel(arm) : "the arm"} along ${sweep.length} saved thresholds. Marker at ${point ? fmt(point.threshold, 2) : "–"}; chosen threshold ${fmt(arm?.threshold)}.`}
      actions={
        <label className="text-sm" htmlFor="threshold-arm">
          Arm{" "}
          <select
            id="threshold-arm"
            className="w-full rounded border border-gray-500 px-1 py-0.5 sm:w-auto"
            value={armName}
            onChange={(e) => {
              setArmName(e.target.value);
              setIndex(null);
            }}
          >
            {arms.map((a) => (
              <option key={a.arm} value={a.arm}>
                {armLabel(a)}
                {a.is_serving_cell ? " (serving)" : ""}
              </option>
            ))}
          </select>
        </label>
      }
      chart={
        sweep.length === 0 ? (
          <p className="text-sm">No saved sweep for this arm.</p>
        ) : (
          <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
            <div>
              <ResponsiveContainer width="100%" height={260}>
                <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
                  <CartesianGrid stroke="#e1e0d9" />
                  <XAxis type="number" dataKey="x" domain={[0, 1]} label={{ value: "Threshold", position: "insideBottom", offset: -12 }} tick={{ fontSize: 11 }} />
                  <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                  <Tooltip formatter={(v) => fmt(Number(v))} labelFormatter={(v) => `threshold ${fmt(Number(v), 2)}`} />
                  <Line dataKey="precision" name="Precision" stroke="#2a78d6" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line dataKey="recall" name="Recall" stroke="#eb6834" strokeWidth={2} strokeDasharray="6 3" dot={false} isAnimationActive={false} />
                  <Line dataKey="f1" name="F1" stroke="#0b0b0b" strokeWidth={2} strokeDasharray="2 2" dot={false} isAnimationActive={false} />
                  {arm?.threshold != null && <ReferenceLine x={arm.threshold} stroke="#6250d6" strokeDasharray="4 3" label={{ value: "chosen", fontSize: 11, position: "insideBottomLeft" }} />}
                  {point && <ReferenceLine x={point.threshold} stroke="#0b0b0b" strokeWidth={2} label={{ value: "marker", fontSize: 11, position: "insideTopRight" }} />}
                </LineChart>
              </ResponsiveContainer>
              <p className="text-xs text-gray-800">Legend: Precision (blue, solid) · Recall (orange, dashed) · F1 (black, dotted). Number flagged is drawn below on its own axis.</p>
              <ResponsiveContainer width="100%" height={140}>
                <LineChart data={rows} margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
                  <CartesianGrid stroke="#e1e0d9" />
                  <XAxis type="number" dataKey="x" domain={[0, 1]} label={{ value: "Threshold", position: "insideBottom", offset: -12 }} tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} label={{ value: "Flagged", angle: -90, position: "insideLeft" }} />
                  <Tooltip />
                  <Line dataKey="flagged" name="Number flagged" stroke={NEUTRAL_COLOUR} strokeWidth={2} dot={false} isAnimationActive={false} />
                  {point && <ReferenceLine x={point.threshold} stroke="#0b0b0b" strokeWidth={2} />}
                </LineChart>
              </ResponsiveContainer>
            </div>
            <div>
              <label htmlFor="threshold-marker" className="block text-sm font-medium">
                Move the marker along the saved sweep
              </label>
              <input
                id="threshold-marker"
                type="range"
                min={0}
                max={sweep.length - 1}
                step={1}
                value={at}
                aria-valuetext={`threshold ${fmt(point?.threshold, 2)}`}
                onChange={(e) => setIndex(Number(e.target.value))}
                className="w-full"
              />
              <div className="flex gap-2">
                <button type="button" className="btn-secondary" onClick={() => setIndex(Math.max(0, at - 1))}>
                  Lower
                </button>
                <button type="button" className="btn-secondary" onClick={() => setIndex(Math.min(sweep.length - 1, at + 1))}>
                  Higher
                </button>
                <button type="button" className="btn-secondary" onClick={() => setIndex(null)}>
                  Back to chosen
                </button>
              </div>
              <p className="mt-2 text-sm" data-testid="threshold-readout">
                Threshold <b className="font-mono">{fmt(point?.threshold, 2)}</b>
                {at === chosen ? " (nearest saved point to the chosen threshold)" : ""}: precision {pct(point?.precision)}, recall {pct(point?.recall)}, F1 {fmt(point?.f1)}, flagged {point?.n_flagged}
              </p>
              <ConfusionTable cm={shownCm} caption={atChosen ? `Confusion matrix at the chosen threshold ${fmt(arm?.threshold)}` : `Confusion matrix at threshold ${fmt(point?.threshold, 2)}`} />
              <p className="text-xs text-gray-700">
                {positives} positives of {n} test rows (placed rate {pct(t?.placed_rate)}). Point values along the sweep: intervals for the chosen threshold are in the leaderboard.
              </p>
            </div>
          </div>
        )
      }
      table={<DataTable caption="Saved threshold sweep" columns={[{ key: "x", label: "Threshold" }, { key: "p", label: "Precision" }, { key: "r", label: "Recall" }, { key: "f", label: "F1" }, { key: "n", label: "Flagged" }]} rows={sweep.map((p) => ({ x: fmt(p.threshold, 2), p: fmt(p.precision), r: fmt(p.recall), f: fmt(p.f1), n: p.n_flagged }))} />}
    />
  );
}

function ConfusionTable({ cm, caption }: { cm: { tp: number; fp: number; fn: number; tn: number } | null | undefined; caption: string }) {
  if (!cm) return null;
  return (
    <table className="my-2 border-collapse text-sm" data-testid="confusion-matrix">
      <caption className="text-left text-xs text-gray-800">{caption}</caption>
      <thead>
        <tr>
          <td />
          <th scope="col" className="border border-gray-300 px-2">
            Flagged
          </th>
          <th scope="col" className="border border-gray-300 px-2">
            Not flagged
          </th>
        </tr>
      </thead>
      <tbody>
        <tr>
          <th scope="row" className="border border-gray-300 px-2 text-left">
            Placed
          </th>
          <td className="border border-gray-300 px-2 font-mono" data-cell="tp">
            TP {cm.tp}
          </td>
          <td className="border border-gray-300 px-2 font-mono" data-cell="fn">
            FN {cm.fn}
          </td>
        </tr>
        <tr>
          <th scope="row" className="border border-gray-300 px-2 text-left">
            Not placed
          </th>
          <td className="border border-gray-300 px-2 font-mono" data-cell="fp">
            FP {cm.fp}
          </td>
          <td className="border border-gray-300 px-2 font-mono" data-cell="tn">
            TN {cm.tn}
          </td>
        </tr>
      </tbody>
    </table>
  );
}

// ---------------------------------------------------------------------------- 8 confusion matrices

export function ConfusionPanel({ data }: { data: StudyData }) {
  const arms = data.study.arms;
  return (
    <Panel title="8 · Confusion matrices at each arm's chosen threshold (test, scenario a)" simulated={SIM} id="panel-confusion">
      <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4">
        {arms.map((a) => {
          const t = a.test;
          return (
            <div key={a.arm} className={`rounded border p-2 ${a.is_serving_cell ? "border-2 border-blue-800" : "border-gray-300"}`}>
              <p className="text-sm">
                <ArmName a={a} />
              </p>
              <ConfusionTable cm={data.cells[a.arm]?.curves.confusion_matrix ?? (t && t.tp !== null ? { tp: t.tp, fp: t.fp ?? 0, fn: t.fn ?? 0, tn: t.tn ?? 0 } : null)} caption={`threshold ${a.threshold === null ? "none (predicts everyone not placed)" : fmt(a.threshold)}`} />
              <p className="text-xs">
                precision <Metric value={t?.precision} ci={ci(t, "precision")} label="precision" digits={2} />
                <br />
                recall <Metric value={t?.recall} ci={ci(t, "recall")} label="recall" digits={2} />
                <br />
                {t?.n_positives} positives of {t?.n}
              </p>
            </div>
          );
        })}
      </div>
    </Panel>
  );
}

// ---------------------------------------------------------------------------- 9 calibration

export function CalibrationPanel({ data }: { data: StudyData }) {
  const arms = shown(data.study);
  const series = arms.map((arm) => ({ arm, points: (data.cells[arm.arm]?.curves.calibration_bins ?? []).map((b) => ({ x: b.mean_predicted, y: b.observed_rate })) }));
  return (
    <ChartFrame
      title="9 · Calibration curves and Brier scores (test, scenario a)"
      simulated={SIM}
      summary="Observed placed rate against mean predicted probability in ten bins for each arm; the diagonal is perfect calibration."
      chart={
        <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
          <CurveChart series={series} xLabel="Mean predicted probability" yLabel="Observed placed rate" reference={{ kind: "diagonal" }} />
          <DataTable
            caption="Brier scores"
            columns={[
              { key: "arm", label: "Arm" },
              { key: "brier", label: "Brier [95% CI] (lower is better)" },
            ]}
            rows={data.study.arms.map((a) => ({ arm: <ArmName a={a} />, brier: <Metric value={a.test?.brier} ci={ci(a.test, "brier")} label="brier" /> }))}
          />
        </div>
      }
      table={
        <div className="max-h-80 overflow-auto">
          {arms.map((arm) => (
            <details key={arm.arm} className="mb-1 text-sm">
              <summary>{armLabel(arm)}</summary>
              <DataTable
                caption={`${armLabel(arm)} calibration bins`}
                columns={[
                  { key: "range", label: "Bin" },
                  { key: "n", label: "n" },
                  { key: "p", label: "Mean predicted" },
                  { key: "o", label: "Observed rate" },
                ]}
                rows={(data.cells[arm.arm]?.curves.calibration_bins ?? []).map((b) => ({ range: `${fmt(b.lower)}–${fmt(b.upper)}`, n: b.n, p: fmt(b.mean_predicted), o: fmt(b.observed_rate) }))}
              />
            </details>
          ))}
        </div>
      }
      note="These are the study arms' raw scores; the served model is calibrated separately on validation (panel 1)."
    />
  );
}

// ---------------------------------------------------------------------------- 10 paired comparisons

export function PairedPanel({ data }: { data: StudyData }) {
  const [metric, setMetric] = useState<"pr_auc" | "roc_auc">("pr_auc");
  const arms = shown(data.study);
  const limit = Math.max(0.01, ...(data.matrix?.pairs ?? []).map((p) => Math.abs(p[metric].difference)));
  if (!data.matrix || data.matrix.pairs.length === 0)
    return (
      <Panel title="10 · Paired comparisons" simulated={SIM} id="panel-paired">
        <p className="text-sm">No stored comparison matrix.</p>
      </Panel>
    );
  return (
    <ChartFrame
      title="10 · Paired comparisons: row minus column (test, scenario a)"
      simulated={SIM}
      summary={`Matrix of paired bootstrap differences in ${metric === "pr_auc" ? "PR-AUC" : "ROC-AUC"} between ${arms.length} arms, with 95% intervals and Holm-adjusted p-values.`}
      actions={<MetricSelect value={metric} onChange={(m) => setMetric(m as "pr_auc" | "roc_auc")} id="paired-metric" keys={["pr_auc", "roc_auc"]} />}
      chart={
        <div className="max-w-full overflow-x-auto">
          <table className="border-collapse text-[11px]" aria-label="Paired differences">
            <thead>
              <tr>
                <th scope="col" className="p-1 text-left">
                  Row − column
                </th>
                {arms.map((b) => (
                  <th key={b.arm} scope="col" className={`max-w-[5rem] p-1 align-bottom font-normal ${b.is_serving_cell ? "font-semibold text-blue-900" : ""}`}>
                    {armLabel(b)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {arms.map((a) => (
                <tr key={a.arm}>
                  <th scope="row" className={`whitespace-nowrap p-1 text-left font-normal ${a.is_serving_cell ? "font-semibold text-blue-900" : ""}`}>
                    {armLabel(a)}
                  </th>
                  {arms.map((b) => {
                    if (a.arm === b.arm) return <td key={b.arm} className="border border-white bg-gray-200" />;
                    const s = pairStat(data.matrix, a.arm, b.arm, metric);
                    const colour = diverging(s?.difference ?? null, limit);
                    const significant = !!s && s.p_holm < 0.05;
                    return (
                      <td key={b.arm} className="border border-white p-1 font-mono" style={{ background: colour.fill, color: colour.ink }} title={s ? `${armLabel(a)} − ${armLabel(b)}: ${fmt(s.difference)} [${fmt(s.ci95[0])}, ${fmt(s.ci95[1])}], Holm p ${fmt(s.p_holm, 3)}` : ""}>
                        {s ? (
                          <>
                            <span className={significant ? "font-bold" : ""}>
                              {fmt(s.difference, 2)}
                              {significant ? "*" : ""}
                            </span>
                            <span className="block" data-metric="paired_difference" data-ci={`${s.ci95[0]},${s.ci95[1]}`}>
                              [{fmt(s.ci95[0], 2)}, {fmt(s.ci95[1], 2)}]
                            </span>
                            <span className="block">p {fmt(s.p_holm, 2)}</span>
                          </>
                        ) : (
                          "–"
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      }
      table={
        <DataTable
          caption="Paired differences"
          columns={[
            { key: "a", label: "Arm A" },
            { key: "b", label: "Arm B" },
            { key: "d", label: "A − B [95% CI]" },
            { key: "p", label: "p" },
            { key: "h", label: "Holm p" },
          ]}
          rows={data.matrix.pairs.map((p) => ({ a: p.a, b: p.b, d: <Metric value={p[metric].difference} ci={p[metric].ci95} label="paired_difference" />, p: fmt(p[metric].p, 3), h: fmt(p[metric].p_holm, 3) }))}
        />
      }
      note={`Blue: the row arm scores higher; red: lower; grey: about equal. * Holm-adjusted p < 0.05 (also bold). ${data.study.sample_sizes.positives?.test ?? "–"} test positives. The shuffled-label control is left out of the comparisons, as in the stored matrix.`}
    />
  );
}

// ---------------------------------------------------------------------------- 11 learning curves

export function LearningPanel({ data }: { data: StudyData }) {
  const arms = data.study.arms.filter((a) => (data.learning?.arms[a.arm] ?? []).length > 0);
  const series = arms.map((arm) => ({ arm, points: (data.learning?.arms[arm.arm] ?? []).map((p) => ({ x: p.n_train, y: p.validation_pr_auc ?? Number.NaN })) }));
  const maxN = Math.max(1, ...series.flatMap((s) => s.points.map((p) => p.x)));
  return (
    <ChartFrame
      title="11 · Learning curves: validation PR-AUC against training size"
      simulated={SIM}
      summary={`Validation PR-AUC at ${series[0]?.points.length ?? 0} training sizes for ${series.length} arms.`}
      chart={
        <ResponsiveContainer width="100%" height={300}>
          <LineChart margin={{ top: 8, right: 16, bottom: 24, left: 8 }}>
            <CartesianGrid stroke="#e1e0d9" />
            <XAxis type="number" dataKey="x" domain={[0, maxN]} label={{ value: "Training résumés", position: "insideBottom", offset: -12 }} tick={{ fontSize: 11 }} />
            <YAxis type="number" label={{ value: "Validation PR-AUC", angle: -90, position: "insideLeft" }} tick={{ fontSize: 11 }} />
            <Tooltip formatter={(v) => fmt(Number(v))} />
            {[...series]
              .sort((a, b) => Number(a.arm.is_serving_cell) - Number(b.arm.is_serving_cell))
              .map(({ arm, points }) => (
                <Line key={arm.arm} data={points} dataKey="y" name={armLabel(arm)} stroke={stroke(arm)} strokeWidth={width(arm)} strokeDasharray={dash(arm)} dot={{ r: arm.is_serving_cell ? 4 : 2 }} isAnimationActive={false} />
              ))}
          </LineChart>
        </ResponsiveContainer>
      }
      table={
        <DataTable
          caption="Learning curve points"
          columns={[
            { key: "arm", label: "Arm" },
            { key: "n", label: "Training rows (positives)" },
            { key: "v", label: "Validation PR-AUC" },
          ]}
          rows={series.flatMap(({ arm, points }) =>
            (data.learning?.arms[arm.arm] ?? []).map((p, i) => ({ arm: armLabel(arm), n: `${p.n_train} (${p.n_train_positives})`, v: <Metric value={points[i].y} label="validation_pr_auc" /> })),
          )}
        />
      }
      note={`${data.learning?.metric ?? ""}. The study stores one score per training size and no interval for these points; the validation split has ${data.study.sample_sizes.positives?.validation ?? "–"} positives. The majority baseline and the control have no curve.`}
    />
  );
}

// ---------------------------------------------------------------------------- 12 cost

export function CostPanel({ study }: { study: Study }) {
  const arms = study.arms;
  const views: { key: string; label: string; value: (a: Arm) => number | null }[] = [
    { key: "fit", label: "Fit time (s)", value: (a) => (a.timings ? (a.timings.representation_fit_seconds ?? 0) + (a.timings.classifier_fit_seconds ?? 0) : null) },
    { key: "infer", label: "Inference per 1,000 résumés (s)", value: (a) => a.timings?.inference_seconds_per_1000 ?? null },
    { key: "size", label: "Model size (MB)", value: (a) => (a.model_size_bytes === null ? null : a.model_size_bytes / 1e6) },
  ];
  return (
    <ChartFrame
      title="12 · Cost against test PR-AUC"
      simulated={SIM}
      summary="Three scatter plots: fit time, inference time per 1,000 résumés and model size, each against test PR-AUC, one point per arm."
      chart={
        <div className="grid gap-4 lg:grid-cols-3">
          {views.map((v) => {
            const points = arms.filter((a) => v.value(a) !== null && a.test?.pr_auc != null).map((a) => ({ x: v.value(a) as number, y: a.test?.pr_auc as number, name: armLabel(a), serving: a.is_serving_cell }));
            return (
              <div key={v.key}>
                <ResponsiveContainer width="100%" height={240}>
                  <ScatterChart margin={{ top: 8, right: 16, bottom: 28, left: 8 }}>
                    <CartesianGrid stroke="#e1e0d9" />
                    <XAxis type="number" dataKey="x" name={v.label} label={{ value: v.label, position: "insideBottom", offset: -14 }} tick={{ fontSize: 11 }} />
                    <YAxis type="number" dataKey="y" name="Test PR-AUC" tick={{ fontSize: 11 }} />
                    <Tooltip formatter={(val) => fmt(Number(val))} />
                    <Scatter name="other arms" data={points.filter((p) => !p.serving)} fill={NEUTRAL_COLOUR} isAnimationActive={false} />
                    <Scatter name="serving" data={points.filter((p) => p.serving)} fill={SERVING_COLOUR} shape="diamond" isAnimationActive={false} />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            );
          })}
        </div>
      }
      table={
        <DataTable
          caption="Cost of each arm"
          columns={[
            { key: "arm", label: "Arm" },
            { key: "fit", label: "Fit time (s)" },
            { key: "infer", label: "Inference / 1,000 (s)" },
            { key: "size", label: "Size (MB)" },
            { key: "pr", label: "Test PR-AUC [95% CI]" },
          ]}
          rows={arms.map((a) => ({ arm: <ArmName a={a} />, fit: fmt(views[0].value(a), 2), infer: fmt(views[1].value(a), 3), size: fmt(views[2].value(a), 2), pr: <Metric value={a.test?.pr_auc} ci={ci(a.test, "pr_auc")} label="pr_auc" /> }))}
        />
      }
      note="The serving cell is the blue diamond. Inference time excludes BERT encoding of a new résumé, which is measured separately (latency_cpu). Times are from the machine that ran the study."
    />
  );
}

// ---------------------------------------------------------------------------- 13 diagnostics

export function DiagnosticsPanel({ study }: { study: Study }) {
  const missing = study.arms.filter((a) => !a.diagnostics).length;
  const join = (o: Record<string, unknown> | undefined, f: (v: never) => string) => (o && Object.keys(o).length ? Object.entries(o).map(([k, v]) => `${k}: ${f(v as never)}`).join("; ") : "–");
  return (
    <Panel title="13 · Representation diagnostics" simulated={SIM} id="panel-diagnostics">
      {missing > 0 && <Note>{missing} arms were run before diagnostics were recorded: their vocabulary, explained variance and coverage show as "not recorded"; re-run them (make placement-study CELLS=…) to record them.</Note>}
      <DataTable
        caption="Representation diagnostics"
        columns={[
          { key: "arm", label: "Arm" },
          { key: "dim", label: "Feature dimension" },
          { key: "vocab", label: "TF-IDF vocabulary" },
          { key: "svd", label: "SVD explained variance" },
          { key: "pca", label: "PCA explained variance" },
          { key: "cov", label: "Embedding coverage" },
        ]}
        rows={study.arms.map((a) => {
          const d = a.diagnostics;
          return {
            arm: <ArmName a={a} />,
            dim: a.feature_dimension ?? d?.feature_dimension ?? "–",
            vocab: d ? join(d.tfidf_vocabulary, (v: number) => String(v)) : "not recorded",
            svd: d ? join(d.svd_explained_variance, (v: { components: number; explained_variance: number }) => `${pct(v.explained_variance)} with ${v.components} components`) : "not recorded",
            pca: d ? join(d.pca_explained_variance, (v: { components: number; explained_variance: number }) => `${pct(v.explained_variance)} with ${v.components} components`) : "not recorded",
            cov: d ? join(d.embedding_coverage, (v: { kind: string; value: number | null }) => (v.value === null ? v.kind : `${pct(v.value)} (${v.kind})`)) : "not recorded",
          };
        })}
      />
    </Panel>
  );
}

// ---------------------------------------------------------------------------- 14 error analysis

export function ErrorsPanel({ data }: { data: StudyData }) {
  const arms = data.study.arms.filter((a) => a.classifier !== "majority");
  const [armName, setArmName] = useState(() => data.study.serving_cell ?? arms[0]?.arm ?? "");
  const curves = data.cells[armName]?.curves;
  const list = (ids: string[] | undefined, label: string) => (
    <div>
      <h3 className="font-semibold">{label}</h3>
      {ids && ids.length ? (
        <ol className="ml-5 list-decimal font-mono text-sm">
          {ids.map((id) => (
            <li key={id}>
              <Link className="inline-block py-1 underline" to={`/admin/students/${encodeURIComponent(id)}?from=study`}>
                {id}
              </Link>
            </li>
          ))}
        </ol>
      ) : (
        <p className="text-sm">None stored.</p>
      )}
    </div>
  );
  return (
    <Panel
      title="14 · Error analysis (test, scenario a)"
      simulated={SIM}
      id="panel-errors"
      actions={
        <label htmlFor="errors-arm" className="text-sm">
          Arm{" "}
          <select id="errors-arm" className="w-full rounded border border-gray-500 px-1 py-0.5 sm:w-auto" value={armName} onChange={(e) => setArmName(e.target.value)}>
            {arms.map((a) => (
              <option key={a.arm} value={a.arm}>
                {armLabel(a)}
              </option>
            ))}
          </select>
        </label>
      }
    >
      <p className="mb-2 text-sm text-gray-800">Record ids only. Opening one goes to the drill-down, which asks for your purpose first.</p>
      <div className="grid gap-4 sm:grid-cols-2">
        {list(curves?.top_false_positive_ids, "Top false positives (highest scores, not placed)")}
        {list(curves?.lowest_false_negative_ids, "False negatives with the lowest scores (placed)")}
      </div>
    </Panel>
  );
}

// ---------------------------------------------------------------------------- 15 reproducibility

export function ReproPanel({ study, editor, onRun, runState }: { study: Study; editor: boolean; onRun: () => void; runState: string | null }) {
  const r = study.reproducibility;
  const datasets = Object.entries(study.data).filter(([, v]) => v && typeof v === "object" && "sha256" in (v as object)) as [string, { sha256: string; file: string; synthetic: boolean }][];
  const env = r?.arm_environments?.[0] ?? r?.aggregated_with ?? null;
  return (
    <Panel title="15 · Reproducibility" simulated={SIM} id="panel-repro" actions={editor ? <button className="btn-primary" onClick={onRun}>Run again</button> : undefined}>
      {runState && <Note>{runState}</Note>}
      <dl className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-[14rem_1fr]">
        {datasets.map(([name, d]) => (
          <div key={name} className="contents">
            <dt className="text-gray-700">Dataset fingerprint: {name}</dt>
            <dd className="break-all font-mono">
              {d.sha256} ({d.file})
            </dd>
          </div>
        ))}
        <dt className="text-gray-700">Seed</dt>
        <dd className="font-mono">{r?.seed ?? "not recorded"}</dd>
        <dt className="text-gray-700">Config hash</dt>
        <dd className="break-all font-mono">{r?.config_hash ?? "not recorded"}</dd>
        <dt className="text-gray-700">Run time</dt>
        <dd>{r ? `arms finished ${r.first_arm_finished_at ?? "–"} to ${r.last_arm_finished_at ?? "–"}; ${fmt(r.fit_seconds_total, 0)} s of fitting in total; aggregated ${r.aggregated_at ?? "–"}` : "not recorded"}</dd>
        <dt className="text-gray-700">Library versions</dt>
        <dd>
          {env ? (
            <span className="font-mono">
              Python {env.python} · {Object.entries(env.libraries).map(([k, v]) => `${k} ${v ?? "absent"}`).join(" · ")}
            </span>
          ) : (
            "not recorded"
          )}
          {r && r.arms_without_environment.length > 0 && <span className="block text-xs text-gray-700">Recorded at aggregation: {r.arms_without_environment.length} arms ran before the environment was stored per arm.</span>}
        </dd>
      </dl>
      {r?.config && (
        <details className="mt-2 text-sm">
          <summary>Configuration</summary>
          <pre className="max-h-80 overflow-auto rounded bg-gray-100 p-2 text-xs">{JSON.stringify(r.config, null, 2)}</pre>
        </details>
      )}
    </Panel>
  );
}

// ---------------------------------------------------------------------------- 16 provenance

export function ProvenancePanel({ study }: { study: Study }) {
  const rows = study.sample_sizes.rows ?? {};
  const pos = study.sample_sizes.positives ?? {};
  const datasets = Object.entries(study.data).filter(([, v]) => v && typeof v === "object" && "synthetic" in (v as object)) as [string, { synthetic: boolean }][];
  return (
    <Panel title="16 · Provenance" simulated={SIM} id="panel-provenance">
      <SimulationBanner banner={study.banner} />
      <p className="text-sm">
        data_provenance: <b>{study.data_provenance}</b>. {datasets.map(([n, d]) => `${n}: ${d.synthetic ? "synthetic" : "real"}`).join("; ")}. Synthetic and real results are never combined; the real-data check has its own page.
      </p>
      <DataTable
        caption="Sample sizes"
        columns={[
          { key: "split", label: "Split" },
          { key: "n", label: "Rows" },
          { key: "p", label: "Positives" },
          { key: "r", label: "Placed rate" },
        ]}
        rows={Object.keys(rows).map((k) => ({ split: k, n: rows[k], p: pos[k] ?? "–", r: pos[k] !== undefined && rows[k] ? pct(pos[k] / rows[k], 2) : "–" }))}
      />
      <p className="mt-2 text-xs text-gray-700">
        {study.n_arms_done} arms done{study.arms_missing?.length ? `; missing: ${study.arms_missing.join(", ")}` : ""}. Similarity features: {study.similarity_ablation}.
      </p>
    </Panel>
  );
}
