// Admin 1: cohort overview. Filters are batch (graduation year as stated on the résumé) and
// company only: no sensitive attribute is collected, so none can be a filter.
import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { Identity } from "../../api";
import { call } from "../client";
import { NEUTRAL_COLOUR } from "../study/derive";
import { ChartFrame, DataTable, EmptyState, ErrorNote, fmt, Loading, Metric, Panel, pct, SimulationBanner, Stat } from "../ui";

type Rate = { k: number; n: number; rate: number | null; ci95: [number, number] | null };
export type OverviewData = {
  filters: { batch: number | null; company_id: string | null; batches: number[]; companies: { id: string; name: string }[]; note: string };
  students: number;
  resumes: number;
  resumes_parsed: number;
  parse_failure: Rate;
  analyses: number;
  match_distribution: Record<string, { n: number; histogram: { from: number; to: number; count: number }[] }>;
  below_threshold: { posting_id: string; title: string | null; company: string | null; threshold: number | null; share_below: Rate }[];
  outlook_labels: { n: number; counts: Record<string, number>; shares: Record<string, Rate>; model_data_provenance: string[] };
  banner: string | null;
  note: string;
};

export default function Overview({ identity }: { identity: Identity }) {
  const [batch, setBatch] = useState("");
  const [company, setCompany] = useState("");
  const q = useQuery({
    queryKey: ["overview", batch, company],
    queryFn: () => call<OverviewData>(identity, "overviewApiV1AdminOverviewGet", { query: { batch: batch || undefined, company_id: company || undefined } }),
  });
  if (q.isLoading) return <Loading />;
  if (q.error || !q.data) return <ErrorNote error={q.error} />;
  const d = q.data;
  const simulated = d.outlook_labels.model_data_provenance.includes("synthetic");
  return (
    <div className="space-y-4">
      <form className="flex flex-wrap items-end gap-3 rounded border border-gray-300 bg-white p-3" aria-label="Filters" onSubmit={(e) => e.preventDefault()}>
        <label className="text-sm">
          Batch (graduation year on the résumé)
          <select aria-label="Batch" className="input" value={batch} onChange={(e) => setBatch(e.target.value)}>
            <option value="">All batches</option>
            {d.filters.batches.map((b) => (
              <option key={b} value={b}>
                {b}
              </option>
            ))}
          </select>
        </label>
        <label className="text-sm">
          Company
          <select aria-label="Company" className="input" value={company} onChange={(e) => setCompany(e.target.value)}>
            <option value="">All companies</option>
            {d.filters.companies.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </label>
        <p className="text-xs text-gray-700">{d.filters.note}</p>
      </form>
      <dl className="grid grid-cols-1 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        <Stat label="Registered students (with a résumé)">{d.students}</Stat>
        <Stat label="Résumés uploaded">{d.resumes}</Stat>
        <Stat label="Résumés parsed">{d.resumes_parsed}</Stat>
        <Stat label="Parse-failure rate [95% CI]">
          <Metric value={d.parse_failure.rate} ci={d.parse_failure.ci95} percent label="parse_failure_rate" />
          <span className="block text-xs font-normal text-gray-700">
            {d.parse_failure.k} of {d.parse_failure.n}
          </span>
        </Stat>
        <Stat label="Analyses run">{d.analyses}</Stat>
      </dl>
      <Panel title="Share below each posting's threshold">
        {d.below_threshold.length === 0 ? (
          <EmptyState>No analysis has been run for any posting yet.</EmptyState>
        ) : (
          <DataTable
            caption="Share of analyses below each posting's threshold"
            columns={[
              { key: "posting", label: "Posting" },
              { key: "threshold", label: "Threshold" },
              { key: "share", label: "Below threshold [95% CI]" },
              { key: "n", label: "Below / analyses" },
            ]}
            rows={d.below_threshold.map((r) => ({
              posting: `${r.company ?? "–"}: ${r.title ?? r.posting_id}`,
              threshold: r.threshold === null ? "not set" : pct(r.threshold, 0),
              share: <Metric value={r.share_below.rate} ci={r.share_below.ci95} percent label="share_below" />,
              n: `${r.share_below.k} / ${r.share_below.n}`,
            }))}
          />
        )}
      </Panel>
      <Panel title="Outlook counts by label" simulated={simulated}>
        <SimulationBanner banner={d.banner} />
        {d.outlook_labels.n === 0 ? (
          <EmptyState>No outlook has been given yet.</EmptyState>
        ) : (
          <DataTable
            caption="Outlooks by label"
            columns={[
              { key: "label", label: "Label" },
              { key: "count", label: "Count" },
              { key: "share", label: "Share [95% CI]" },
            ]}
            rows={Object.entries(d.outlook_labels.counts).map(([label, count]) => ({
              label,
              count,
              share: <Metric value={d.outlook_labels.shares[label]?.rate} ci={d.outlook_labels.shares[label]?.ci95} percent label="outlook_share" />,
            }))}
          />
        )}
        <p className="mt-2 text-xs text-gray-700">
          {d.outlook_labels.n} outlooks. {d.note}
        </p>
      </Panel>
      {Object.entries(d.match_distribution).map(([family, m]) => (
        <ChartFrame
          key={family}
          title={`Match scores: ${family}`}
          simulated={false}
          summary={`Histogram of ${m.n} combined match scores for role family ${family}, in ten bins from 0 to 1.`}
          chart={
            <ResponsiveContainer width="100%" height={200}>
              <BarChart data={m.histogram.map((b) => ({ bin: `${fmt(b.from, 1)}–${fmt(b.to, 1)}`, count: b.count }))}>
                <CartesianGrid stroke="#e1e0d9" vertical={false} />
                <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                <Tooltip />
                <Bar dataKey="count" fill={NEUTRAL_COLOUR} radius={[4, 4, 0, 0]} isAnimationActive={false} />
              </BarChart>
            </ResponsiveContainer>
          }
          table={<DataTable caption={`Match scores: ${family}`} columns={[{ key: "bin", label: "Score" }, { key: "count", label: "Count" }]} rows={m.histogram.map((b) => ({ bin: `${fmt(b.from, 1)}–${fmt(b.to, 1)}`, count: b.count }))} />}
          note={`${m.n} matches. The match score is unsupervised (no outcome labels); its weights are unvalidated until the similarity validation has run.`}
        />
      ))}
    </div>
  );
}
