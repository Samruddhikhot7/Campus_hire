// Admin 6: the real-data check. The serving model (trained on simulated data) scores the
// registered college dataset as a DEMONSTRATION. Its results are real-provenance and are never
// drawn on the same chart as the simulation study.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";

import type { Identity } from "../../api";
import CollegeCheck from "../../screens/CollegeCheck";
import { call } from "../client";
import { can } from "../roles";
import { NEUTRAL_COLOUR } from "../study/derive";
import { ChartFrame, DataTable, DemonstrationBanner, EmptyState, ErrorNote, fmt, Loading, Note, Panel, pct, PurposeForm, Stat } from "../ui";

type Check = {
  status: "empty" | "queued" | "running" | "ready" | "failed" | string;
  message?: string;
  error?: string | null;
  detail?: string | null;
  run_id?: string;
  dataset?: string;
  dataset_sha256?: string;
  model_version?: string;
  data_provenance: "real";
  model_data_provenance?: string;
  created_at?: string;
  banner?: string;
  n_resumes?: number;
  n_parse_failures?: number;
  vocabulary_coverage?: { real_mean: number | null; training_reference: { mean: number; p10: number; p50: number; p90: number; n: number; split: string } | null; note: string };
  score_histogram?: { from: number; to: number; count: number }[];
  threshold?: number | null;
  n_flagged_at_threshold?: number;
  labelled_placed?: { record_ref: string; rank: number | null; of: number; percentile: number | null; probability: number | null }[];
};

const PENDING = ["queued", "running"];
const FALLBACK_BANNER =
  "DEMONSTRATION on real résumés: the model was trained on simulated data; the number of placed résumés in the dataset is shown once a run has finished; this is not a measured accuracy";

export default function RealCheck({ identity }: { identity: Identity }) {
  const qc = useQueryClient();
  const editor = can(identity.role, "run_real_data_check");
  const [asking, setAsking] = useState(false);
  const q = useQuery({
    queryKey: ["real-data-check"],
    queryFn: () => call<Check>(identity, "getCheckApiV1AdminRealDataCheckGet"),
    refetchInterval: (query) => (PENDING.includes(query.state.data?.status ?? "") ? 3000 : false),
  });
  const run = useMutation({
    mutationFn: (purpose: string) => call<{ run_id: string; status: string }>(identity, "runCheckApiV1AdminRealDataCheckRunPost", { purpose }),
    onSuccess: () => {
      setAsking(false);
      qc.invalidateQueries({ queryKey: ["real-data-check"] });
    },
  });
  const d = q.data;
  return (
    <div className="space-y-4">
      <DemonstrationBanner banner={d?.banner ?? FALLBACK_BANNER} />
      <Panel title="Run the model on the college dataset">
        <p className="text-sm text-gray-800">The model never trains on this dataset and never writes to its folder. The run is refused unless the dataset is registered as real, has a consent basis and matches its fingerprint.</p>
        {editor &&
          (asking ? (
            <PurposeForm prompt="Why are you running the check? Your purpose is written to the audit log." action="Run the check" onSubmit={(p) => run.mutate(p)} onCancel={() => setAsking(false)} />
          ) : (
            <button className="btn-primary mt-2" disabled={PENDING.includes(d?.status ?? "")} onClick={() => setAsking(true)}>
              Run the model on the college dataset
            </button>
          ))}
        <ErrorNote error={run.error} />
      </Panel>
      {q.isLoading && <Loading />}
      <ErrorNote error={q.error} />
      {d?.status === "empty" && <EmptyState>No real-data check has been run yet.</EmptyState>}
      {d && PENDING.includes(d.status) && <Note>The check is {d.status}…</Note>}
      {d?.status === "failed" && <ErrorNote error={`The last run did not finish: ${d.error ?? "unknown"}${d.detail ? ` (${d.detail})` : ""}`} />}
      {d?.status === "ready" && (
        <>
          <dl className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Résumés">{d.n_resumes}</Stat>
            <Stat label="Parse failures">{d.n_parse_failures}</Stat>
            <Stat label={`Flagged at the serving threshold ${fmt(d.threshold, 3)}`}>{d.n_flagged_at_threshold}</Stat>
            <Stat label="Labelled placed in the dataset">{d.labelled_placed?.length ?? 0}</Stat>
          </dl>
          <Panel title="Vocabulary coverage against the training data (domain shift)">
            <p className="text-sm">
              Mean coverage on these résumés: <b className="font-mono">{pct(d.vocabulary_coverage?.real_mean)}</b>. Training reference ({d.vocabulary_coverage?.training_reference?.split ?? "–"}, n ={" "}
              {d.vocabulary_coverage?.training_reference?.n ?? "–"}, simulated): mean {pct(d.vocabulary_coverage?.training_reference?.mean)}, 10th to 90th percentile {pct(d.vocabulary_coverage?.training_reference?.p10)} to{" "}
              {pct(d.vocabulary_coverage?.training_reference?.p90)}.
            </p>
            <p className="text-xs text-gray-700">{d.vocabulary_coverage?.note}</p>
          </Panel>
          <ChartFrame
            title="Score histogram (real résumés)"
            simulated={false}
            summary={`Histogram of ${d.n_resumes} scores in ten bins; ${d.n_flagged_at_threshold} at or above the serving threshold ${fmt(d.threshold)}.`}
            chart={
              <ResponsiveContainer width="100%" height={220}>
                <BarChart data={(d.score_histogram ?? []).map((b) => ({ x: (b.from + b.to) / 2, bin: `${fmt(b.from, 1)}–${fmt(b.to, 1)}`, count: b.count }))}>
                  <CartesianGrid stroke="#e1e0d9" vertical={false} />
                  <XAxis dataKey="bin" tick={{ fontSize: 11 }} />
                  <YAxis allowDecimals={false} tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill={NEUTRAL_COLOUR} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                  {d.threshold != null && <ReferenceLine x={`${fmt(Math.floor(d.threshold * 10) / 10, 1)}–${fmt(Math.floor(d.threshold * 10) / 10 + 0.1, 1)}`} stroke="#0b0b0b" strokeDasharray="4 3" label={{ value: "threshold bin", fontSize: 11 }} />}
                </BarChart>
              </ResponsiveContainer>
            }
            table={<DataTable caption="Score histogram" columns={[{ key: "bin", label: "Score" }, { key: "count", label: "Résumés" }]} rows={(d.score_histogram ?? []).map((b) => ({ bin: `${fmt(b.from, 1)}–${fmt(b.to, 1)}`, count: b.count }))} />}
            note="Counts only: with this few placed résumés no precision, recall or accuracy can be estimated."
          />
          <Panel title="Résumés labelled placed: rank among all scored">
            {(d.labelled_placed ?? []).length === 0 ? (
              <EmptyState>No résumé is labelled placed in this dataset.</EmptyState>
            ) : (
              <DataTable
                caption="Rank and percentile of each résumé labelled placed"
                columns={[
                  { key: "ref", label: "Record" },
                  { key: "rank", label: "Rank" },
                  { key: "pct", label: "Percentile" },
                  { key: "p", label: "Score" },
                ]}
                rows={(d.labelled_placed ?? []).map((r) => ({ ref: r.record_ref, rank: r.rank === null ? "not scored" : `${r.rank} of ${r.of}`, pct: r.percentile === null ? "–" : `${fmt(r.percentile, 0)}th`, p: fmt(r.probability) }))}
              />
            )}
          </Panel>
          <p className="text-xs text-gray-700">
            Run {d.run_id} · {d.created_at} · dataset {d.dataset} ({d.dataset_sha256}) · model {d.model_version} (trained on {d.model_data_provenance} data) · data_provenance {d.data_provenance}
          </p>
        </>
      )}
      <CollegeCheck identity={identity} />
    </div>
  );
}
