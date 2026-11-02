// A timeline of résumé versions and analyses, newest first, with match and outlook side by side.
import { useQueries } from "@tanstack/react-query";
import { Link } from "react-router-dom";

import { fetchBundle, keys, useAnalyses, usePostings, useResumes } from "../queries";
import type { AnalysisBundle } from "../types";
import { Empty, ErrorState, Loading, PageTitle, SimBadge } from "../ui";
import { day, parseWord, pct } from "../words";

const MAX = 30;

function outlook(b: AnalysisBundle | undefined): string {
  if (!b) return "…";
  if (b.below_threshold) return "not shown (below the match threshold)";
  const p = b.stages.predict.payload;
  if (!p || p.status === "pending") return "being prepared";
  if (p.status !== "ready") return "not available";
  if (p.kind === "readiness" && p.readiness) return `readiness ${p.readiness.score.toFixed(0)} / 100 (indicative)`;
  if (!p.data_gate_status.startsWith("passed")) return "not shown";
  return `${p.label === "likely_placed" ? "likely" : "unlikely"} to be placed, ${pct(p.probability, 1)} (95% interval ${pct(p.interval?.[0], 1)} to ${pct(p.interval?.[1], 1)})`;
}

export default function History() {
  const resumes = useResumes();
  const analyses = useAnalyses();
  const postings = usePostings();
  const shown = (analyses.data ?? []).slice(0, MAX);
  const bundles = useQueries({ queries: shown.map((a) => ({ queryKey: keys.analysis(a.analysis_id), queryFn: () => fetchBundle(a.analysis_id) })) });

  if (resumes.isPending || analyses.isPending) return <Loading what="your history" />;
  const error = resumes.error ?? analyses.error;
  if (error) return <ErrorState error={error} />;

  type Entry = { at: string; key: string; node: React.ReactNode };
  const entries: Entry[] = [
    ...(resumes.data ?? []).map((r, i, all) => ({
      at: r.created_at,
      key: `r-${r.id}`,
      node: (
        <>
          <p className="font-medium">Résumé version {all.length - i} uploaded</p>
          <p className="text-sm text-gray-800">
            {r.file_type.toUpperCase()} · {parseWord(r.parse_status)}
          </p>
        </>
      ),
    })),
    ...shown.map((a, i) => {
      const b = bundles[i]?.data;
      const p = postings.data?.find((x) => x.posting_id === a.posting_id);
      return {
        at: a.created_at ?? "",
        key: `a-${a.analysis_id}`,
        node: (
          <>
            <p className="font-medium">
              Analysis: {p ? `${p.company}: ${p.title}` : "a posting no longer published"} (version {a.posting_version})
            </p>
            <dl className="mt-1 grid gap-x-4 text-sm sm:grid-cols-2">
              <div>
                <dt className="text-gray-700">Match</dt>
                <dd>
                  {b ? pct(b.stages.match.payload?.score) : "…"}
                  <SimBadge provenance={b?.data_provenance} />
                </dd>
              </div>
              <div>
                <dt className="text-gray-700">Outlook</dt>
                <dd>
                  {outlook(b)}
                  <SimBadge provenance={b?.data_provenance} />
                </dd>
              </div>
            </dl>
            <Link to={`/analysis/${a.analysis_id}`} className="text-sm text-blue-800 underline">
              Open
            </Link>
          </>
        ),
      };
    }),
  ].sort((x, y) => y.at.localeCompare(x.at));

  return (
    <div className="space-y-4">
      <PageTitle>History</PageTitle>
      {entries.length === 0 ? (
        <Empty>Nothing yet. Your résumé versions and analyses will appear here.</Empty>
      ) : (
        <ol className="relative space-y-3 border-l-2 border-gray-300 pl-4">
          {entries.map((e) => (
            <li key={e.key} className="rounded border border-gray-300 bg-white p-3">
              <p className="text-xs text-gray-700">
                <time dateTime={e.at}>{day(e.at)}</time>
              </p>
              {e.node}
            </li>
          ))}
        </ol>
      )}
      {(analyses.data?.length ?? 0) > MAX && <p className="text-xs text-gray-700">Showing the {MAX} most recent analyses.</p>}
    </div>
  );
}
