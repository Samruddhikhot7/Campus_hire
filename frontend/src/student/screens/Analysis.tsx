// The main screen: one analysis, live. The event stream (GET /analyses/{id}/events) pushes
// stage changes; each one refetches the bundle. Polling in queries.ts covers a lost stream.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useEffect } from "react";
import { Link, useParams } from "react-router-dom";

import { AnalysisView } from "../analysis";
import { call, isNoModel, isNoModelCode, url } from "../client";
import { keys, usePosting, useBundle } from "../queries";
import { stream } from "../sse";
import { ErrorState, Loading, NoModel, PageTitle } from "../ui";

export default function AnalysisScreen() {
  const { analysisId = "" } = useParams();
  const qc = useQueryClient();
  const bundle = useBundle(analysisId);
  const posting = usePosting(bundle.data?.posting_id);

  useEffect(() => {
    const abort = new AbortController();
    const path = url("streamAnalysisApiV1AnalysesAnalysisIdEventsGet", { params: { analysis_id: analysisId } });
    stream(path, (e) => e.event === "stages" && void qc.invalidateQueries({ queryKey: keys.analysis(analysisId) }), abort.signal)
      .then(() => qc.invalidateQueries({ queryKey: keys.analysis(analysisId) }))
      .catch(() => undefined); // polling continues
    return () => abort.abort();
  }, [analysisId, qc]);

  const explain = useMutation({
    mutationFn: () => call("explainAnalysisApiV1AnalysesAnalysisIdExplainPost", { params: { analysis_id: analysisId } }),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.analysis(analysisId) }),
  });
  const progress = useMutation({
    mutationFn: ({ id, skill, done }: { id: string; skill: string; done: boolean }) =>
      call("markProgressApiV1RecommendationsRecommendationIdProgressPost", { params: { recommendation_id: id }, body: { skill, done } }),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.analysis(analysisId) }),
  });

  // 409, no model available: that sentence and nothing else.
  if (isNoModel(bundle.error) || isNoModelCode(bundle.data?.error) || isNoModel(explain.error)) return <NoModel />;
  const title = posting.data ? `${posting.data.company}: ${posting.data.title}` : "Analysis";
  return (
    <div className="space-y-4">
      <PageTitle>{title}</PageTitle>
      <p className="text-sm">
        <Link to="/companies" className="text-blue-800 underline">
          Back to companies and jobs
        </Link>
      </p>
      {bundle.isPending && <Loading what="the analysis" />}
      {bundle.isError && <ErrorState error={bundle.error} retry={() => void bundle.refetch()} />}
      {bundle.data && (
        <AnalysisView
          b={bundle.data}
          onExplain={() => explain.mutate()}
          explaining={explain.isPending}
          onToggle={(skill, done) => {
            const id = bundle.data.stages.recommend.recommendation_id;
            if (id) progress.mutate({ id, skill, done });
          }}
        />
      )}
      {explain.isError && <ErrorState error={explain.error} />}
      {progress.isError && <ErrorState error={progress.error} />}
    </div>
  );
}
