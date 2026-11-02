// Admin 5: Models and experiments. One page, 16 panels, all from the stored study results.
import { useMutation, useQueries, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import type { Identity } from "../../api";
import { call, isNotFound } from "../client";
import { can } from "../roles";
import {
  CalibrationPanel,
  ConfusionPanel,
  CostPanel,
  DiagnosticsPanel,
  ErrorsPanel,
  ForestPanel,
  HeatmapPanel,
  LeaderboardPanel,
  LearningPanel,
  PairedPanel,
  PrPanel,
  ProvenancePanel,
  ReproPanel,
  RocPanel,
  ServingPanel,
  type StudyData,
  ThresholdPanel,
} from "../study/panels";
import type { CellDetail, ComparisonMatrix, LearningCurves, ModelRecord, Study } from "../study/types";
import { EmptyState, ErrorNote, Loading, message, Note, SimulationBanner } from "../ui";

export default function Models({ identity }: { identity: Identity }) {
  const qc = useQueryClient();
  const editor = can(identity.role, "promote_model");
  const [runState, setRunState] = useState<string | null>(null);
  const study = useQuery({ queryKey: ["study", identity.role], queryFn: () => call<Study>(identity, "placementStudyApiV1AdminPlacementStudyGet"), retry: false });
  const arms = study.data?.arms ?? [];
  const cells = useQueries({
    queries: arms.map((a) => ({
      queryKey: ["study-cell", a.arm],
      queryFn: () => call<CellDetail>(identity, "placementStudyCellApiV1AdminPlacementStudyCellsCellGet", { params: { cell: a.arm } }),
      retry: false,
    })),
  });
  const matrix = useQuery({ queryKey: ["study-matrix"], queryFn: () => call<ComparisonMatrix>(identity, "placementStudyMatrixApiV1AdminPlacementStudyCompareMatrixGet"), enabled: !!study.data, retry: false });
  const learning = useQuery({ queryKey: ["study-learning"], queryFn: () => call<LearningCurves>(identity, "placementStudyLearningCurvesApiV1AdminPlacementStudyLearningCurvesGet"), enabled: !!study.data, retry: false });
  const models = useQuery({ queryKey: ["model-candidates"], queryFn: () => call<ModelRecord[]>(identity, "listCandidatesApiV1AdminModelsCandidatesGet") });
  const act = useMutation({
    mutationFn: ({ op, id }: { op: "approve" | "promote"; id: string }) =>
      call(identity, op === "approve" ? "approveModelApiV1AdminModelsModelIdApprovePost" : "promoteModelApiV1AdminModelsModelIdPromotePost", { params: { model_id: id } }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["model-candidates"] }),
  });
  const run = useMutation({
    mutationFn: () => call<{ job_id: string; status: string }>(identity, "placementStudyRunApiV1AdminPlacementStudyRunPost", { body: { provenance: "synthetic" } }),
    onSuccess: (r) => setRunState(`Study queued on the study queue (job ${r.job_id}, ${r.status}). It needs a host worker: make study-worker.`),
    onError: (e) => setRunState(message(e)),
  });

  if (study.isLoading) return <Loading />;
  if (study.error && isNotFound(study.error))
    return (
      <div className="space-y-3">
        <EmptyState>Run the study to see results.</EmptyState>
        <p className="text-sm text-gray-800">No stored study summary was found (make placement-study, then make placement-study-select).</p>
        {editor && (
          <button className="btn-primary" onClick={() => run.mutate()}>
            Run the study (SIMULATION)
          </button>
        )}
        {runState && <Note>{runState}</Note>}
      </div>
    );
  if (study.error || !study.data) return <ErrorNote error={study.error} />;

  const data: StudyData = {
    study: study.data,
    cells: Object.fromEntries(arms.map((a, i) => [a.arm, cells[i]?.data])),
    matrix: matrix.data ?? null,
    learning: learning.data ?? null,
  };
  const s = study.data;
  return (
    <div className="space-y-4">
      <SimulationBanner banner={s.banner} />
      <p className="break-words text-sm text-gray-800">
        {s.arms.filter((a) => a.kind === "cell").length} cells and {s.arms.filter((a) => a.kind !== "cell").length} reference and control arms, read from the stored study (model {s.model_version ?? "not registered"}). Nothing is
        recomputed here.
      </p>
      {cells.some((c) => c.error) && <ErrorNote error={`Some arms' curves could not be read: ${cells.filter((c) => c.error).length} of ${cells.length}.`} />}
      <ErrorNote error={act.error} />
      <ServingPanel study={s} models={models.data} editor={editor} busy={act.isPending} onApprove={(id) => act.mutate({ op: "approve", id })} onPromote={(id) => act.mutate({ op: "promote", id })} />
      <LeaderboardPanel study={s} />
      <HeatmapPanel study={s} />
      <ForestPanel study={s} />
      <RocPanel data={data} />
      <PrPanel data={data} />
      <ThresholdPanel data={data} />
      <ConfusionPanel data={data} />
      <CalibrationPanel data={data} />
      <PairedPanel data={data} />
      <LearningPanel data={data} />
      <CostPanel study={s} />
      <DiagnosticsPanel study={s} />
      <ErrorsPanel data={data} />
      <ReproPanel study={s} editor={can(identity.role, "run_study")} onRun={() => run.mutate()} runState={runState} />
      <ProvenancePanel study={s} />
    </div>
  );
}
