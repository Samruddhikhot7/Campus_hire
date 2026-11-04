// My Applications: every application with its latest similarity score against the fixed
// threshold and its outlook, and one application's detail with every analysis behind it.
// An application has no outcome: qualifying is not a selection (CLAUDE.md rule 12).
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link, useParams } from "react-router-dom";

import { AnalysisView } from "../analysis";
import { call, isNoModel, isNoModelCode } from "../client";
import { keys, useApplication, useApplications } from "../queries";
import type { AnalysisLine, Qualification } from "../types";
import { Card, Empty, ErrorState, Loading, NoModel, Notice, PageTitle } from "../ui";
import { day, soften } from "../words";

const QUALIFICATION: Record<Qualification, string> = {
  qualified: "at or above the threshold",
  below_threshold: "matching threshold not met",
  pending: "being analysed",
  analysis_failed: "analysis did not complete",
};

const score = (a: AnalysisLine | null): string => (a?.similarity.score_100 === null || a?.similarity.score_100 === undefined ? "–" : `${a.similarity.score_100} / 100`);

function outlookWord(a: AnalysisLine | null): string {
  if (!a || a.qualification === "pending") return "–";
  if (a.qualification === "below_threshold") return "no placement prediction generated";
  if (a.outlook.kind === "probability") return "placement probability";
  if (a.outlook.kind === "readiness") return "indicative readiness (not a probability)";
  return a.outlook.status ? soften(a.outlook.status) : "–";
}

export function Applications() {
  const list = useApplications();
  return (
    <div className="space-y-4">
      <PageTitle>My Applications</PageTitle>
      {list.isPending && <Loading what="your applications" />}
      {list.isError && <ErrorState error={list.error} retry={() => void list.refetch()} />}
      {list.data?.length === 0 && (
        <Empty>
          No applications yet. <Link to="/companies" className="underline">Choose a job and apply</Link>.
        </Empty>
      )}
      <ul className="space-y-3">
        {list.data?.map((a) => (
          <li key={a.application_id}>
            <Card title={`${a.company ?? "A company"}: ${a.title ?? "a posting"}`} id={`application-${a.application_id}`}>
              <dl className="grid gap-x-4 text-sm sm:grid-cols-4">
                <div>
                  <dt className="text-gray-700">Applied</dt>
                  <dd>{day(a.applied_at)}</dd>
                </div>
                <div>
                  <dt className="text-gray-700">Similarity (threshold {a.threshold_100})</dt>
                  <dd>{score(a.latest)}</dd>
                </div>
                <div>
                  <dt className="text-gray-700">Result</dt>
                  <dd>{QUALIFICATION[a.qualification]}</dd>
                </div>
                <div>
                  <dt className="text-gray-700">Outlook</dt>
                  <dd>{outlookWord(a.latest)}</dd>
                </div>
              </dl>
              <Link to={`/applications/${a.application_id}`} className="text-sm text-blue-800 underline">
                Open
              </Link>
            </Card>
          </li>
        ))}
      </ul>
    </div>
  );
}

export function ApplicationScreen() {
  const { applicationId = "" } = useParams();
  const qc = useQueryClient();
  const app = useApplication(applicationId);
  const again = useMutation({
    mutationFn: () => call("reanalyseApiV1ApplicationsApplicationIdReanalysePost", { params: { application_id: applicationId } }),
    onSettled: () => {
      void qc.invalidateQueries({ queryKey: keys.application(applicationId) });
      void qc.invalidateQueries({ queryKey: keys.applications });
    },
  });
  const explain = useMutation({
    mutationFn: (analysisId: string) => call("explainAnalysisApiV1AnalysesAnalysisIdExplainPost", { params: { analysis_id: analysisId } }),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.application(applicationId) }),
  });
  const progress = useMutation({
    mutationFn: ({ id, skill, done }: { id: string; skill: string; done: boolean }) =>
      call("markProgressApiV1RecommendationsRecommendationIdProgressPost", { params: { recommendation_id: id }, body: { skill, done } }),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.application(applicationId) }),
  });

  if (isNoModel(app.error) || isNoModelCode(app.data?.analysis?.error) || isNoModel(explain.error)) return <NoModel />;
  if (app.isPending) return <Loading what="the application" />;
  if (app.isError) return <ErrorState error={app.error} retry={() => void app.refetch()} />;
  const d = app.data;
  const b = d.analysis;
  return (
    <div className="space-y-4">
      <PageTitle>{`${d.company ?? "A company"}: ${d.title ?? "a posting"}`}</PageTitle>
      <p className="text-sm">
        <Link to="/applications" className="text-blue-800 underline">
          Back to My Applications
        </Link>{" "}
        · applied {day(d.applied_at)} · {QUALIFICATION[d.qualification]}
      </p>
      {b ? (
        <AnalysisView
          b={b}
          onExplain={() => explain.mutate(b.analysis_id)}
          explaining={explain.isPending}
          onToggle={(skill, done) => {
            const id = b.stages.recommend.recommendation_id;
            if (id) progress.mutate({ id, skill, done });
          }}
        />
      ) : (
        <Empty>The analysis has not started yet.</Empty>
      )}
      {explain.isError && <ErrorState error={explain.error} />}
      {progress.isError && <ErrorState error={progress.error} />}
      <Card title="Update résumé and analyse again" id="again-title">
        <p className="text-sm">
          Changed your résumé? <Link to="/resume" className="text-blue-800 underline">Upload a new version and confirm it</Link>, then analyse this application again. Every earlier analysis stays in the history below.
        </p>
        <button className="btn-primary mt-2" disabled={again.isPending} onClick={() => again.mutate()}>
          {again.isPending ? "Starting…" : "Analyse again"}
        </button>
        {again.isError && <Notice tone="warn">{again.error instanceof Error ? soften(again.error.message) : "Could not start."}</Notice>}
      </Card>
      <Card title="Every analysis of this application" id="history-title">
        <table className="text-sm" aria-label="Analysis history">
          <thead>
            <tr className="text-left">
              <th scope="col" className="pr-3">Date</th>
              <th scope="col" className="pr-3">Posting version</th>
              <th scope="col" className="pr-3">Similarity</th>
              <th scope="col" className="pr-3">Result</th>
              <th scope="col" className="pr-3">Outlook</th>
              <th scope="col" />
            </tr>
          </thead>
          <tbody>
            {d.history.map((a) => (
              <tr key={a.analysis_id} className="border-t border-gray-200">
                <td className="pr-3">{day(a.created_at)}</td>
                <td className="pr-3">v{a.posting_version}</td>
                <td className="pr-3">{score(a)}</td>
                <td className="pr-3">{QUALIFICATION[a.qualification]}</td>
                <td className="pr-3">{outlookWord(a)}</td>
                <td>
                  {a.analysis_id === d.latest_analysis_id ? (
                    "latest"
                  ) : (
                    <Link className="text-blue-800 underline" to={`/applications/${applicationId}/analyses/${a.analysis_id}`}>
                      Open
                    </Link>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </Card>
    </div>
  );
}
