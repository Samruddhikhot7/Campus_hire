import { useMutation, useQueries } from "@tanstack/react-query";
import { Link, useNavigate } from "react-router-dom";

import { ApiError } from "../../api";
import { call, isNoModel } from "../client";
import { keys, useApplications, usePostings, useResumes } from "../queries";
import type { ApplicationSummary, PostingOut } from "../types";
import { Card, Empty, ErrorState, Loading, NoModel, Notice, PageTitle } from "../ui";
import { day } from "../words";

function StartError({ error }: { error: unknown }) {
  if (error instanceof ApiError && error.code === "consent_required")
    return (
      <Notice tone="warn">
        Consent is needed first. <Link to="/consent" className="underline">Give consent</Link>
      </Notice>
    );
  if (error instanceof ApiError && (error.code === "profile_not_confirmed" || error.code === "resume_not_parsed"))
    return (
      <Notice tone="warn">
        Confirm your résumé profile first. <Link to="/resume" className="underline">Review your résumé</Link>
      </Notice>
    );
  return <ErrorState error={error} />;
}

export default function Companies() {
  const postings = usePostings();
  const resumes = useResumes();
  const navigate = useNavigate();
  const details = useQueries({
    queries: (postings.data ?? []).map((p) => ({
      queryKey: keys.posting(p.posting_id),
      queryFn: () => call<PostingOut>("getPostingApiV1PostingsPostingIdGet", { params: { posting_id: p.posting_id } }),
      refetchInterval: 60_000,
    })),
  });
  const resume = resumes.data?.find((r) => r.parse_status === "parsed");
  const applications = useApplications();
  const applied = new Map((applications.data ?? []).map((a) => [a.posting_id, a.application_id]));
  // Apply: one application per posting; it starts the analysis of the latest confirmed résumé.
  const start = useMutation({
    mutationFn: (postingId: string) => call<ApplicationSummary>("applyApiV1ApplicationsPost", { body: { posting_id: postingId } }),
    onSuccess: (a) => navigate(`/applications/${a.application_id}`),
  });

  if (isNoModel(start.error)) return <NoModel />;
  return (
    <div className="space-y-4">
      <PageTitle>Companies</PageTitle>
      <p className="text-sm text-gray-800">Job descriptions published by the placement cell. Apply to one to compare it with your confirmed résumé.</p>
      {!resumes.isPending && !resume && (
        <Notice tone="warn">
          Upload and confirm a PDF résumé before applying. <Link to="/resume" className="underline">Go to My Resume</Link>
        </Notice>
      )}
      {start.isError && <StartError error={start.error} />}
      {postings.isPending && <Loading what="published jobs" />}
      {postings.isError && <ErrorState error={postings.error} retry={() => void postings.refetch()} />}
      {postings.data?.length === 0 && <Empty>No jobs are published yet. The placement cell adds them; this page updates by itself.</Empty>}
      <ul className="space-y-3">
        {postings.data?.map((p, i) => {
          const d = details[i]?.data;
          return (
            <li key={p.posting_id}>
              <Card title={`${p.company}: ${p.title}`} id={`posting-${p.posting_id}`}>
                <p className="text-sm text-gray-800">
                  Closing date: <span className="font-medium">{p.valid_until ? day(p.valid_until) : "not stated"}</span>
                  {p.drive_date && ` · drive ${day(p.drive_date)}`}
                  {p.role_family && ` · ${p.role_family}`} · version {p.version}
                </p>
                {details[i]?.isPending && <Loading what="the job description" />}
                {details[i]?.isError && <ErrorState error={details[i].error} />}
                {d && (
                  <>
                    <p className="mt-2 line-clamp-6 whitespace-pre-wrap text-sm">{d.description}</p>
                    <p className="mt-2 text-sm">
                      <span className="font-medium">Skills required:</span>{" "}
                      {d.skills.length ? d.skills.map((s) => `${s.skill}${s.requirement_type ? ` (${s.requirement_type})` : ""}`).join(", ") : "none listed"}
                    </p>
                  </>
                )}
                {applied.has(p.posting_id) ? (
                  <p className="mt-3 text-sm">
                    You applied.{" "}
                    <Link to={`/applications/${applied.get(p.posting_id)}`} className="text-blue-800 underline">
                      Open the application
                    </Link>
                  </p>
                ) : (
                  <button className="btn-primary mt-3" disabled={!resume || start.isPending} onClick={() => start.mutate(p.posting_id)} aria-label={`Apply to ${p.company}: ${p.title}`}>
                    {start.isPending && start.variables === p.posting_id ? "Applying…" : "Apply"}
                  </button>
                )}
              </Card>
            </li>
          );
        })}
      </ul>
    </div>
  );
}
