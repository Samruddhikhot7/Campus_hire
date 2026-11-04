// Skill Development: for the most recent analysis (or the one chosen), the matched, weakly
// evidenced and missing skills, the job-specific suggestions and the plan with tick-off.
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Link } from "react-router-dom";

import { JobSuggestions, SkillGroups, SkillsPlan } from "../analysis";
import { call } from "../client";
import { keys, useAnalyses, useBundle, usePostings } from "../queries";
import { Empty, ErrorState, Loading, PageTitle } from "../ui";
import { day } from "../words";

export default function Plan() {
  const analyses = useAnalyses();
  const postings = usePostings();
  const [chosen, setChosen] = useState<string>("");
  const ready = (analyses.data ?? []).filter((a) => a.status === "ready");
  const id = chosen || ready[0]?.analysis_id;
  const bundle = useBundle(id);
  const qc = useQueryClient();
  const progress = useMutation({
    mutationFn: ({ rid, skill, done }: { rid: string; skill: string; done: boolean }) =>
      call("markProgressApiV1RecommendationsRecommendationIdProgressPost", { params: { recommendation_id: rid }, body: { skill, done } }),
    onSettled: () => qc.invalidateQueries({ queryKey: keys.analysis(id ?? "") }),
  });
  const name = (pid: string) => {
    const p = postings.data?.find((x) => x.posting_id === pid);
    return p ? `${p.company}: ${p.title}` : "a posting no longer published";
  };

  return (
    <div className="space-y-4">
      <PageTitle>Skill Development</PageTitle>
      {analyses.isPending && <Loading what="your analyses" />}
      {analyses.isError && <ErrorState error={analyses.error} retry={() => void analyses.refetch()} />}
      {analyses.data && ready.length === 0 && (
        <Empty>
          No skills plan yet. <Link to="/companies" className="underline">Apply to a job</Link> to get one.
        </Empty>
      )}
      {ready.length > 1 && (
        <div>
          <label htmlFor="plan-for" className="block text-sm font-medium">
            Plan for
          </label>
          <select id="plan-for" className="input max-w-md" value={id} onChange={(e) => setChosen(e.target.value)}>
            {ready.map((a) => (
              <option key={a.analysis_id} value={a.analysis_id}>
                {name(a.posting_id)} ({day(a.created_at)})
              </option>
            ))}
          </select>
        </div>
      )}
      {id && bundle.isPending && <Loading what="the skills plan" />}
      {bundle.isError && <ErrorState error={bundle.error} />}
      {bundle.data?.stages.recommend.payload?.skill_categories && <SkillGroups c={bundle.data.stages.recommend.payload.skill_categories} />}
      {bundle.data?.stages.recommend.payload?.job_suggestions && bundle.data.stages.recommend.payload.job_suggestions.items.length > 0 && <JobSuggestions s={bundle.data.stages.recommend.payload.job_suggestions} />}
      {bundle.data?.stages.recommend.payload && (
        <SkillsPlan
          plan={bundle.data.stages.recommend.payload}
          onToggle={(skill, done) => {
            const rid = bundle.data.stages.recommend.recommendation_id;
            if (rid) progress.mutate({ rid, skill, done });
          }}
        />
      )}
      {bundle.data && !bundle.data.stages.recommend.payload && <Empty>The plan for this analysis is not ready yet.</Empty>}
    </div>
  );
}
