import { Link } from "react-router-dom";

import { useAnalyses, useBundle, useMe, usePostings, useResumes } from "../queries";
import type { AnalysisBundle } from "../types";
import { Card, Empty, ErrorState, Loading, PageTitle, Score } from "../ui";
import { day, NO_PREDICTION_BELOW, parseWord, pct, READINESS_LABEL, score100 } from "../words";

type Action = { to: string; text: string };

function nextActions(consent: boolean, hasResume: boolean, parsed: boolean, latest: AnalysisBundle | undefined): Action[] {
  const out: Action[] = [];
  if (!consent) out.push({ to: "/consent", text: "Give consent so your résumé can be analysed" });
  if (!hasResume) out.push({ to: "/resume", text: "Upload your résumé" });
  else if (parsed && !latest) out.push({ to: "/resume", text: "Check and confirm your parsed profile" });
  out.push({ to: "/companies", text: "Choose a job and apply" });
  // Then the first skills of the latest plan, in the plan's own order.
  const plan = latest?.stages.recommend.payload;
  for (const r of [...(plan?.focus_skills ?? []), ...(plan?.improve_skills ?? [])].filter((r) => !r.done).sort((a, b) => a.order - b.order))
    out.push({ to: "/skills", text: `Work on ${r.skill}: ${r.reason}` });
  return out.slice(0, 3);
}

export default function Home() {
  const me = useMe();
  const resumes = useResumes();
  const analyses = useAnalyses();
  const postings = usePostings();
  const latestId = analyses.data?.[0]?.analysis_id;
  const latest = useBundle(latestId);
  const resume = resumes.data?.[0];
  const posting = postings.data?.find((p) => p.posting_id === latest.data?.posting_id);

  if (me.isPending || resumes.isPending || analyses.isPending) return <Loading what="your dashboard" />;
  const error = me.error ?? resumes.error ?? analyses.error;
  if (error) return <ErrorState error={error} />;

  const b = latest.data;
  const pred = b?.stages.predict.payload;
  const actions = nextActions(!!me.data?.consent.active, !!resume, resume?.parse_status === "parsed", b);
  return (
    <div className="space-y-4">
      <PageTitle>Dashboard</PageTitle>
      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Your résumé" id="home-resume">
          {resume ? (
            <p className="text-sm">
              Latest version uploaded {day(resume.created_at)} ({resume.file_type.toUpperCase()}): {parseWord(resume.parse_status)}.{" "}
              <Link to="/resume" className="text-blue-800 underline">
                Review
              </Link>
            </p>
          ) : (
            <Empty>No résumé yet.</Empty>
          )}
        </Card>
        <Card title="Latest analysis" id="home-latest">
          {!latestId && <Empty>No analysis yet.</Empty>}
          {latestId && latest.isPending && <Loading what="the latest analysis" />}
          {latest.isError && <ErrorState error={latest.error} />}
          {b && (
            <div className="space-y-2">
              <p className="text-sm font-medium">{posting ? `${posting.company}: ${posting.title}` : "Posting no longer published"}</p>
              <Score label="Similarity score" value={score100(b.stages.match.payload?.score)} provenance={b.data_provenance} meta={`analysed ${day(b.created_at)}`} />
              {b.below_threshold && <p className="text-sm">{NO_PREDICTION_BELOW}</p>}
              {pred?.status === "ready" && pred.kind === "probability" && pred.data_gate_status.startsWith("passed") && (
                <Score
                  label="Placement probability"
                  value={pct(pred.probability, 1)}
                  provenance={pred.data_provenance}
                  meta={`95% interval ${pct(pred.interval?.[0], 1)} to ${pct(pred.interval?.[1], 1)} · ${pred.n_positives} positives · model ${pred.model_version}`}
                />
              )}
              {pred?.status === "ready" && pred.kind === "readiness" && pred.readiness && <Score label={READINESS_LABEL} value={`${pred.readiness.score.toFixed(0)} / 100`} provenance={pred.data_provenance} />}
              <Link to={`/analysis/${b.analysis_id}`} className="text-sm text-blue-800 underline">
                Open the analysis
              </Link>
            </div>
          )}
        </Card>
      </div>
      <Card title="Your next three actions" id="home-actions">
        <ol className="ml-5 list-decimal space-y-1 text-sm">
          {actions.map((a) => (
            <li key={a.text}>
              <Link to={a.to} className="text-blue-800 underline">
                {a.text}
              </Link>
            </li>
          ))}
        </ol>
      </Card>
    </div>
  );
}
