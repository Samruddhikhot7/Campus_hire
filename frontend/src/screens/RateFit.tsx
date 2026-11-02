import { useEffect, useState } from "react";

import {
  api,
  type AnnotationConfig,
  type AnnotationItem,
  type AnnotationResume,
  type Identity,
  type PostingSummary,
} from "../api";
import { ErrorNote, message, Panel } from "./common";

// 1-5 fit ratings for résumé-posting pairs. No system score is shown: ratings must be blind.
export default function RateFit({ identity, config }: { identity: Identity; config: AnnotationConfig }) {
  const [postings, setPostings] = useState<PostingSummary[]>([]);
  const [postingId, setPostingId] = useState<string>("");
  const [description, setDescription] = useState<string>("");
  const [items, setItems] = useState<AnnotationItem[]>([]);
  const [current, setCurrent] = useState<AnnotationResume | null>(null);
  const [error, setError] = useState<string | null>(null);
  const canEdit = identity.role === "admin_editor";

  useEffect(() => {
    api<PostingSummary[]>(identity, "/postings")
      .then(setPostings)
      .catch((e) => setError(message(e)));
  }, [identity]);

  const load = async (pid: string) => {
    setPostingId(pid);
    setCurrent(null);
    if (!pid) return;
    try {
      const posting = await api<{ description: string }>(identity, `/postings/${pid}`);
      setDescription(posting.description);
      setItems(await api<AnnotationItem[]>(identity, `/admin/annotations/resumes?task=fit_rating&posting_id=${pid}`));
    } catch (e) {
      setError(message(e));
    }
  };

  const open = async (id: string) => {
    try {
      setCurrent(await api<AnnotationResume>(identity, `/admin/annotations/resumes/${id}?task=fit_rating&posting_id=${postingId}`));
    } catch (e) {
      setError(message(e));
    }
  };

  const rate = async (rating: number) => {
    if (!current) return;
    setError(null);
    try {
      await api(identity, "/admin/annotations", {
        method: "POST",
        body: JSON.stringify({ task: "fit_rating", resume_id: current.resume_id, posting_id: postingId, label: { rating } }),
      });
      const updated = await api<AnnotationItem[]>(identity, `/admin/annotations/resumes?task=fit_rating&posting_id=${postingId}`);
      setItems(updated);
      const next = updated.find((i) => !i.mine && i.resume_id !== current.resume_id);
      if (next) await open(next.resume_id);
      else setCurrent(null);
    } catch (e) {
      setError(message(e));
    }
  };

  return (
    <div className="grid gap-4">
      <Panel title="Posting to rate against">
        <ErrorNote error={error} />
        <select className="rounded border px-2 py-1" value={postingId} onChange={(e) => load(e.target.value)}>
          <option value="">Choose a posting…</option>
          {postings.map((p) => (
            <option key={p.posting_id} value={p.posting_id}>
              {p.company}: {p.title} (v{p.version})
            </option>
          ))}
        </select>
        {postings.length === 0 && <p className="mt-2 text-sm text-gray-600">No open postings. Real postings are entered by the placement office.</p>}
      </Panel>
      {postingId && (
        <div className="grid gap-4 md:grid-cols-2">
          <Panel title="Job description">
            <pre className="max-h-[60vh] overflow-y-auto whitespace-pre-wrap text-sm">{description}</pre>
          </Panel>
          <Panel title={current ? `Résumé ${current.external_ref ?? current.resume_id.slice(0, 8)}` : `Résumés (${items.filter((i) => i.mine).length}/${items.length} rated by you)`}>
            {!current && (
              <ul className="max-h-[60vh] overflow-y-auto text-sm">
                {items.map((i) => (
                  <li key={i.resume_id}>
                    <button className="w-full px-2 py-1 text-left hover:bg-gray-100" onClick={() => open(i.resume_id)}>
                      <span className="font-mono">{i.external_ref ?? i.resume_id.slice(0, 8)}</span>
                      <span className="float-right text-gray-500">{i.mine ? `you: ${String(i.mine.rating)}` : ""}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
            {current && (
              <>
                <div className="mb-3 flex flex-wrap gap-2">
                  {[1, 2, 3, 4, 5].map((n) => (
                    <button
                      key={n}
                      className={`rounded border px-3 py-1 text-sm disabled:opacity-50 ${current.mine?.rating === n ? "bg-blue-600 text-white" : "hover:bg-gray-100"}`}
                      onClick={() => rate(n)}
                      disabled={!canEdit}
                    >
                      {n}: {config.rating_scale[String(n)]}
                    </button>
                  ))}
                  <button className="text-sm underline" onClick={() => setCurrent(null)}>
                    back to list
                  </button>
                </div>
                <pre className="max-h-[50vh] overflow-y-auto whitespace-pre-wrap rounded bg-gray-50 p-3 text-sm">{current.text_masked}</pre>
              </>
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}
