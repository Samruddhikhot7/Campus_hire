// React Query hooks for the student's own data. Postings refetch every minute and on focus, so
// postings the placement cell adds or edits appear without a code change or a reload.
import { useQuery } from "@tanstack/react-query";

import { call } from "./client";
import type { AnalysisBundle, AnalysisSummary, ApplicationDetail, ApplicationSummary, Me, PostingOut, PostingSummary, ResumeOut } from "./types";

export const keys = {
  me: ["me"] as const,
  resumes: ["resumes"] as const,
  analyses: ["analyses"] as const,
  analysis: (id: string) => ["analysis", id] as const,
  postings: ["postings"] as const,
  posting: (id: string) => ["posting", id] as const,
  profile: (id: string) => ["profile", id] as const,
  consents: ["consents"] as const,
  applications: ["applications"] as const,
  application: (id: string) => ["application", id] as const,
};

export const useMe = () => useQuery({ queryKey: keys.me, queryFn: () => call<Me>("getMeApiV1MeGet") });

export const useResumes = () => useQuery({ queryKey: keys.resumes, queryFn: () => call<ResumeOut[]>("listResumesApiV1ResumesGet") });

export const useAnalyses = () => useQuery({ queryKey: keys.analyses, queryFn: () => call<AnalysisSummary[]>("listAnalysesApiV1AnalysesGet") });

export const usePostings = () =>
  useQuery({ queryKey: keys.postings, queryFn: () => call<PostingSummary[]>("listPostingsApiV1PostingsGet"), refetchInterval: 60_000 });

export const usePosting = (id: string | undefined) =>
  useQuery({
    queryKey: keys.posting(id ?? ""),
    queryFn: () => call<PostingOut>("getPostingApiV1PostingsPostingIdGet", { params: { posting_id: id ?? "" } }),
    enabled: !!id,
    refetchInterval: 60_000,
  });

const settled = (b: AnalysisBundle | undefined): boolean =>
  !!b && (b.status === "failed" || (b.status === "ready" && !["pending", "waiting"].includes(b.stages.predict.status) && b.stages.explain.payload?.status !== "pending" && b.stages.recommend.status !== "pending"));

export const fetchBundle = (id: string) => call<AnalysisBundle>("getAnalysisApiV1AnalysesAnalysisIdGet", { params: { analysis_id: id } });

// While a stage is still running the bundle is polled as a fallback to the event stream.
export const useBundle = (id: string | undefined) =>
  useQuery({
    queryKey: keys.analysis(id ?? ""),
    queryFn: () => fetchBundle(id ?? ""),
    enabled: !!id,
    refetchInterval: (q) => (settled(q.state.data) ? false : 4000),
  });

export const useApplications = () =>
  useQuery({ queryKey: keys.applications, queryFn: () => call<ApplicationSummary[]>("listApplicationsApiV1ApplicationsGet") });

// The latest analysis in full and every earlier one; polled while the latest is still running.
export const useApplication = (id: string | undefined) =>
  useQuery({
    queryKey: keys.application(id ?? ""),
    queryFn: () => call<ApplicationDetail>("getApplicationApiV1ApplicationsApplicationIdGet", { params: { application_id: id ?? "" } }),
    enabled: !!id,
    refetchInterval: (q) => (q.state.data && (q.state.data.analysis === null || settled(q.state.data.analysis)) ? false : 4000),
  });
