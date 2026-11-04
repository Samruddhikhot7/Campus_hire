// Admin 2: companies and their job descriptions (the placement cell's main task). Admin editors
// create, edit and archive; admin viewers read. Every save is a new posting version, and
// students see the saved version on their next request. Descriptions are entered exactly as
// the company supplied them: the app never writes job descriptions.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";

import type { Identity } from "../../api";
import type { ExtractSkillsOut, PostingOut, PostingSkillIn, PostingSummary, SkillProposal } from "../../api/schema";
import { call } from "../client";
import { can } from "../roles";
import { DataTable, EmptyState, ErrorNote, fmt, Loading, Metric, Note, Panel } from "../ui";

type Company = { id: string; name: string; sector: string | null; active: boolean };
type Validation = {
  status: "not_run" | "ready";
  message?: string;
  created_utc?: string;
  n_pairs_scored?: number;
  n_pairs_with_min_raters?: number;
  krippendorff_alpha_ordinal?: number | null;
  agreement_sufficient?: boolean;
  weights_validated?: boolean;
  metrics?: Record<string, { value: number | null; ci_low: number | null; ci_high: number | null }>;
};

// CLAUDE.md rule 11: the same for every posting, never sent by this form, never editable.
const FIXED_THRESHOLD = "25 / 100 (fixed)";
const THRESHOLD_SOURCE = "fixed policy (2026-11-02), not validated";

type Draft = {
  company: string;
  title: string;
  description: string;
  role_family: string;
  status: "open" | "closed";
  visible: boolean;
  closing: string;
  skills: PostingSkillIn[];
};

const blank = (company = ""): Draft => ({ company, title: "", description: "", role_family: "", status: "open", visible: true, closing: "", skills: [] });

const toDraft = (p: PostingOut): Draft => ({
  company: p.company,
  title: p.title,
  description: p.description,
  role_family: p.role_family ?? "",
  status: p.status === "closed" ? "closed" : "open",
  visible: p.visible_to_students ?? true,
  closing: p.valid_until ?? "",
  skills: p.skills.map(({ skill, requirement_type, weight }) => ({ skill, requirement_type, weight })),
});

const toBody = (d: Draft, eligibility: PostingOut["eligibility"] | undefined) => ({
  company: d.company,
  title: d.title,
  description: d.description,
  role_family: d.role_family || null,
  status: d.status,
  visible_to_students: d.visible,
  valid_until: d.closing || null,
  skills: d.skills.filter((s) => s.skill.trim()),
  eligibility: eligibility ?? {},
});

function ValidationBanner({ v }: { v: Validation | undefined }) {
  if (!v) return null;
  if (v.status !== "ready" || !v.weights_validated)
    return (
      <p role="note" aria-label="Unvalidated thresholds" className="rounded border-2 border-orange-500 bg-orange-50 p-2 text-sm text-orange-950">
        Thresholds and skill weights are <b>unvalidated</b> until the similarity validation has been run on faculty fit ratings.{" "}
        {v.status === "ready" ? (
          <a className="underline" href="#similarity-validation">
            See the validation result
          </a>
        ) : (
          "It has not been run yet (make similarity-validate)."
        )}
      </p>
    );
  return (
    <p role="note" className="rounded border border-green-700 bg-green-50 p-2 text-sm text-green-950">
      The similarity validation has been run and fitted the weights.{" "}
      <a className="underline" href="#similarity-validation">
        See the validation result
      </a>
      .
    </p>
  );
}

function CompaniesPanel({ identity, companies, onPick, picked }: { identity: Identity; companies: Company[]; onPick: (c: Company) => void; picked: string }) {
  const qc = useQueryClient();
  const editor = can(identity.role, "edit_companies");
  const [form, setForm] = useState<{ id: string | null; name: string; sector: string } | null>(null);
  const save = useMutation({
    mutationFn: (c: { id: string | null; name: string; sector: string; active: boolean }) =>
      c.id
        ? call<Company>(identity, "updateCompanyApiV1CompaniesCompanyIdPut", { params: { company_id: c.id }, body: { name: c.name, sector: c.sector || null, active: c.active } })
        : call<Company>(identity, "createCompanyApiV1CompaniesPost", { body: { name: c.name, sector: c.sector || null, active: c.active } }),
    onSuccess: () => {
      setForm(null);
      qc.invalidateQueries({ queryKey: ["companies"] });
      qc.invalidateQueries({ queryKey: ["postings"] });
    },
  });
  return (
    <Panel title="Companies" actions={editor && <button className="btn-primary" onClick={() => setForm({ id: null, name: "", sector: "" })}>New company</button>}>
      <ErrorNote error={save.error} />
      {form && (
        <form
          aria-label={form.id ? "Edit company" : "New company"}
          className="mb-3 grid gap-2 rounded border border-gray-300 p-2 text-sm"
          onSubmit={(e) => {
            e.preventDefault();
            save.mutate({ ...form, active: true });
          }}
        >
          <label>
            Company name
            <input className="input" required value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} />
          </label>
          <label>
            Sector
            <input className="input" value={form.sector} onChange={(e) => setForm({ ...form, sector: e.target.value })} />
          </label>
          <div className="flex gap-2">
            <button className="btn-primary">Save company</button>
            <button type="button" className="btn-secondary" onClick={() => setForm(null)}>
              Cancel
            </button>
          </div>
        </form>
      )}
      {companies.length === 0 ? (
        <EmptyState>No companies yet.</EmptyState>
      ) : (
        <ul className="divide-y divide-gray-200 text-sm">
          {companies.map((c) => (
            <li key={c.id} className="flex flex-wrap items-center gap-2 py-1">
              <button className={`text-left underline ${picked === c.name ? "font-semibold" : ""}`} onClick={() => onPick(c)}>
                {c.name}
              </button>
              <span className="text-gray-700">{c.sector ?? "no sector"}</span>
              {!c.active && <span className="rounded bg-gray-200 px-1 text-xs">archived</span>}
              {editor && (
                <span className="ml-auto flex gap-1">
                  <button className="btn-secondary" onClick={() => setForm({ id: c.id, name: c.name, sector: c.sector ?? "" })}>
                    Edit
                  </button>
                  <button className="btn-secondary" onClick={() => save.mutate({ id: c.id, name: c.name, sector: c.sector ?? "", active: !c.active })}>
                    {c.active ? "Archive" : "Restore"}
                  </button>
                </span>
              )}
            </li>
          ))}
        </ul>
      )}
      <p className="mt-2 text-xs text-gray-700">An archived company's postings are hidden from students.</p>
    </Panel>
  );
}

function Proposals({ proposals, onApply, editor }: { proposals: SkillProposal[]; onApply: (skills: PostingSkillIn[]) => void; editor: boolean }) {
  const [rows, setRows] = useState(() => proposals.map((p) => ({ ...p, keep: true })));
  return (
    <div className="rounded border border-blue-300 bg-blue-50 p-2">
      <h3 className="font-semibold">Skills the system extracted from the saved description</h3>
      {rows.length === 0 ? (
        <p className="text-sm">No skill from the taxonomy was found in the description.</p>
      ) : (
        <table className="mt-1 text-sm" aria-label="Extracted skills">
          <thead>
            <tr className="text-left">
              <th scope="col" className="pr-2">
                Keep
              </th>
              <th scope="col" className="pr-2">
                Skill
              </th>
              <th scope="col" className="pr-2">
                Evidence
              </th>
              <th scope="col" className="pr-2">
                Requirement
              </th>
              <th scope="col">Weight</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={r.skill}>
                <td className="pr-2">
                  <input type="checkbox" aria-label={`Keep ${r.skill}`} checked={r.keep} disabled={!editor} onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, keep: e.target.checked } : x)))} />
                </td>
                <td className="pr-2 font-medium">{r.skill}</td>
                <td className="max-w-xs pr-2 text-xs text-gray-800">
                  “{r.evidence}” ({r.section}, confidence {fmt(r.confidence, 2)})
                </td>
                <td className="pr-2">
                  <select aria-label={`Requirement for ${r.skill}`} className="rounded border border-gray-500 px-1" value={r.requirement_type} disabled={!editor} onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, requirement_type: e.target.value as "mandatory" | "preferred" } : x)))}>
                    <option value="mandatory">mandatory</option>
                    <option value="preferred">preferred</option>
                  </select>
                </td>
                <td>
                  <input aria-label={`Weight for ${r.skill}`} type="number" min={0} step={0.1} className="w-20 rounded border border-gray-500 px-1" value={r.weight} disabled={!editor} onChange={(e) => setRows(rows.map((x, j) => (j === i ? { ...x, weight: Number(e.target.value) } : x)))} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {editor && rows.length > 0 && (
        <button className="btn-primary mt-2" onClick={() => onApply(rows.filter((r) => r.keep).map(({ skill, requirement_type, weight }) => ({ skill, requirement_type, weight })))}>
          Save these skills (new version)
        </button>
      )}
    </div>
  );
}

function PostingEditor({ identity, posting, companies, initialCompany, onSaved }: { identity: Identity; posting: PostingOut | null; companies: Company[]; initialCompany: string; onSaved: (p: PostingOut) => void }) {
  const qc = useQueryClient();
  const editor = can(identity.role, "edit_companies");
  const [draft, setDraft] = useState<Draft>(() => (posting ? toDraft(posting) : blank(initialCompany)));
  const [saved, setSaved] = useState<PostingOut | null>(posting);
  const [proposals, setProposals] = useState<ExtractSkillsOut | null>(null);
  const [note, setNote] = useState<string | null>(null);
  const versions = useQuery({
    queryKey: ["versions", saved?.posting_id, saved?.version],
    queryFn: () => call<PostingSummary[]>(identity, "listVersionsApiV1PostingsPostingIdVersionsGet", { params: { posting_id: saved?.posting_id ?? "" } }),
    enabled: !!saved,
  });
  const save = useMutation({
    mutationFn: async (d: Draft) => {
      const body = toBody(d, saved?.eligibility as PostingOut["eligibility"]);
      const p = saved
        ? await call<PostingOut>(identity, "updatePostingApiV1PostingsPostingIdPut", { params: { posting_id: saved.posting_id }, body: { ...body, base_version: saved.version } })
        : await call<PostingOut>(identity, "createPostingApiV1PostingsPost", { body });
      return p;
    },
    onSuccess: async (p) => {
      setSaved(p);
      setDraft(toDraft(p));
      setNote(`Saved as version ${p.version}. Students see this version on their next request${p.visible_to_students && p.status === "open" ? "" : " (it is hidden from students: not open or not visible)"}.`);
      qc.invalidateQueries({ queryKey: ["postings"] });
      onSaved(p);
      try {
        setProposals(await call<ExtractSkillsOut>(identity, "extractSkillsApiV1PostingsPostingIdExtractSkillsPost", { params: { posting_id: p.posting_id }, body: {} }));
      } catch (e) {
        setProposals(null);
        setNote((n) => `${n} Skill extraction is unavailable: ${e instanceof Error ? e.message : String(e)}`);
      }
    },
  });
  const archive = useMutation({
    mutationFn: () => call(identity, "archivePostingApiV1PostingsPostingIdDelete", { params: { posting_id: saved?.posting_id ?? "" } }),
    onSuccess: () => {
      setNote("Archived: students no longer see this posting. Its history is kept.");
      qc.invalidateQueries({ queryKey: ["postings"] });
    },
  });
  // Publish / unpublish change the current version in place (audited); applications are kept.
  const publish = useMutation({
    mutationFn: (on: boolean) =>
      call<PostingOut>(identity, on ? "publishPostingApiV1PostingsPostingIdPublishPost" : "unpublishPostingApiV1PostingsPostingIdUnpublishPost", { params: { posting_id: saved?.posting_id ?? "" } }),
    onSuccess: (p, on) => {
      setSaved(p);
      setDraft((d) => ({ ...d, visible: p.visible_to_students ?? on }));
      setNote(on ? "Published: students can see and apply to this posting." : "Unpublished: students no longer see it; existing applications are kept.");
      qc.invalidateQueries({ queryKey: ["postings"] });
    },
  });
  const set = (k: keyof Draft) => (e: { target: { value: string } }) => setDraft({ ...draft, [k]: e.target.value });
  const setSkill = (i: number, patch: Partial<PostingSkillIn>) => setDraft({ ...draft, skills: draft.skills.map((s, j) => (j === i ? { ...s, ...patch } : s)) });

  return (
    <Panel title={saved ? `${saved.company}: ${saved.title} (version ${saved.version})` : "New posting"}>
      <ErrorNote error={save.error ?? archive.error ?? publish.error} />
      {note && <Note>{note}</Note>}
      <form
        aria-label="Posting"
        onSubmit={(e) => {
          e.preventDefault();
          save.mutate(draft);
        }}
      >
        <fieldset disabled={!editor} className="grid gap-2 text-sm">
          <label>
            Company
            <select aria-label="Company" className="input" required value={draft.company} onChange={set("company")}>
              <option value="">Choose a company</option>
              {companies
                .filter((c) => c.active || c.name === draft.company)
                .map((c) => (
                  <option key={c.id} value={c.name}>
                    {c.name}
                  </option>
                ))}
            </select>
          </label>
          <label>
            Title
            <input className="input" required value={draft.title} onChange={set("title")} />
          </label>
          <label>
            Job description, exactly as the company supplied it
            <textarea className="input h-48" required value={draft.description} onChange={set("description")} />
          </label>
          <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
            <label>
              Role family
              <input className="input" value={draft.role_family} onChange={set("role_family")} />
            </label>
            <div>
              Similarity threshold
              <p aria-label="Similarity threshold" className="input bg-gray-100">25 out of 100 (fixed)</p>
            </div>
            <label>
              Closing date
              <input type="date" className="input" value={draft.closing} onChange={set("closing")} />
            </label>
            <label>
              Status
              <select aria-label="Status" className="input" value={draft.status} onChange={set("status")}>
                <option value="open">open</option>
                <option value="closed">closed</option>
              </select>
            </label>
          </div>
          <label className="flex items-center gap-2">
            <input type="checkbox" checked={draft.visible} onChange={(e) => setDraft({ ...draft, visible: e.target.checked })} />
            Visible to students
          </label>
          <p className="text-xs text-gray-700">The similarity threshold is fixed at 25 out of 100 for every posting ({THRESHOLD_SOURCE}). A placement outlook is given only when a student's similarity score is at or above it; below it, the student gets skill recommendations instead.</p>
          <div>
            <p className="font-medium">Skills on this version</p>
            {draft.skills.length === 0 && <p className="text-xs text-gray-700">None yet: save the description to see the skills the system extracts.</p>}
            <table className="mt-1" aria-label="Posting skills">
              <tbody>
                {draft.skills.map((s, i) => (
                  <tr key={i}>
                    <td className="pr-2">
                      <input aria-label="Skill" className="rounded border border-gray-500 px-1" value={s.skill} onChange={(e) => setSkill(i, { skill: e.target.value })} />
                    </td>
                    <td className="pr-2">
                      <select aria-label={`Requirement for ${s.skill || "skill"}`} className="rounded border border-gray-500 px-1" value={s.requirement_type ?? "mandatory"} onChange={(e) => setSkill(i, { requirement_type: e.target.value as "mandatory" | "preferred" })}>
                        <option value="mandatory">mandatory</option>
                        <option value="preferred">preferred</option>
                      </select>
                    </td>
                    <td className="pr-2">
                      <input aria-label={`Weight for ${s.skill || "skill"}`} type="number" min={0} step={0.1} className="w-20 rounded border border-gray-500 px-1" value={s.weight} onChange={(e) => setSkill(i, { weight: Number(e.target.value) })} />
                    </td>
                    <td>
                      {editor && (
                        <button type="button" className="text-red-900 underline" onClick={() => setDraft({ ...draft, skills: draft.skills.filter((_, j) => j !== i) })}>
                          remove
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {editor && (
              <button type="button" className="mt-1 underline" onClick={() => setDraft({ ...draft, skills: [...draft.skills, { skill: "", requirement_type: "mandatory", weight: 1 }] })}>
                add skill
              </button>
            )}
          </div>
          {editor && (
            <div className="flex flex-wrap gap-2">
              <button className="btn-primary" disabled={save.isPending}>
                {saved ? "Save new version" : "Save posting"}
              </button>
              {saved && saved.status === "open" && (
                <button type="button" className="btn-secondary" disabled={publish.isPending} onClick={() => publish.mutate(!saved.visible_to_students)}>
                  {saved.visible_to_students ? "Unpublish" : "Publish"}
                </button>
              )}
              {saved && saved.status !== "archived" && (
                <button type="button" className="btn-danger" onClick={() => archive.mutate()}>
                  Archive posting
                </button>
              )}
            </div>
          )}
        </fieldset>
      </form>
      {proposals && (
        <div className="mt-3">
          <Proposals
            key={`${proposals.posting_id}-${proposals.version}`}
            proposals={proposals.proposals}
            editor={editor}
            onApply={(skills) => {
              const merged = [...draft.skills.filter((s) => !skills.some((k) => k.skill === s.skill)), ...skills];
              setProposals(null);
              save.mutate({ ...draft, skills: merged });
            }}
          />
          <p className="text-xs text-gray-700">
            Taxonomy {proposals.taxonomy_version}, matcher {proposals.matcher_version}. Proposals are not saved until you save them.
          </p>
        </div>
      )}
      {saved && (
        <div className="mt-4">
          <h3 className="font-semibold">Version history</h3>
          {versions.data ? (
            <DataTable
              caption="Version history"
              columns={[
                { key: "v", label: "Version" },
                { key: "at", label: "Saved" },
                { key: "t", label: "Threshold" },
                { key: "s", label: "Skills" },
                { key: "st", label: "Status" },
                { key: "vis", label: "Visible" },
                { key: "c", label: "Closing date" },
              ]}
              rows={[...versions.data].reverse().map((v) => ({
                v: v.version,
                at: v.created_at ? new Date(v.created_at).toLocaleString() : "–",
                t: FIXED_THRESHOLD,
                s: v.n_skills,
                st: v.status,
                vis: v.visible_to_students ? "yes" : "no",
                c: v.valid_until ?? "–",
              }))}
            />
          ) : (
            <Loading />
          )}
        </div>
      )}
    </Panel>
  );
}

function ValidationResult({ v }: { v: Validation }) {
  if (v.status !== "ready") return null;
  return (
    <Panel title="Similarity validation result" id="similarity-validation">
      <p className="text-sm">
        Run {v.created_utc}: {v.n_pairs_scored} rated pairs scored, {v.n_pairs_with_min_raters} with enough raters; Krippendorff's alpha {fmt(v.krippendorff_alpha_ordinal)} (
        {v.agreement_sufficient ? "agreement sufficient" : "agreement below the minimum"}); weights {v.weights_validated ? "fitted" : "not fitted"}.
      </p>
      <DataTable
        caption="Similarity validation metrics"
        columns={[
          { key: "m", label: "Signal" },
          { key: "v", label: "Value [95% CI]" },
        ]}
        rows={Object.entries(v.metrics ?? {}).map(([m, x]) => ({ m, v: <Metric value={x.value} ci={[x.ci_low, x.ci_high]} label={m} /> }))}
      />
    </Panel>
  );
}

export default function Companies({ identity }: { identity: Identity }) {
  const editor = can(identity.role, "edit_companies");
  const companies = useQuery({ queryKey: ["companies"], queryFn: () => call<Company[]>(identity, "listCompaniesApiV1CompaniesGet") });
  const postings = useQuery({ queryKey: ["postings"], queryFn: () => call<PostingSummary[]>(identity, "listPostingsApiV1PostingsGet", { query: { include_closed: true } }) });
  const validation = useQuery({ queryKey: ["similarity-validation"], queryFn: () => call<Validation>(identity, "similarityValidationApiV1AdminSimilarityValidationGet") });
  const [company, setCompany] = useState("");
  const [open, setOpen] = useState<{ key: string; posting: PostingOut | null } | null>(null);
  const [error, setError] = useState<unknown>(null);

  async function edit(id: string) {
    setError(null);
    try {
      const p = await call<PostingOut>(identity, "getPostingApiV1PostingsPostingIdGet", { params: { posting_id: id } });
      setOpen({ key: `${id}-${p.version}`, posting: p });
    } catch (e) {
      setError(e);
    }
  }

  if (companies.isLoading || postings.isLoading) return <Loading />;
  const list = (postings.data ?? []).filter((p) => !company || p.company === company);
  return (
    <div className="space-y-4">
      <ValidationBanner v={validation.data} />
      <ErrorNote error={companies.error ?? postings.error ?? error} />
      <div className="grid gap-4 lg:grid-cols-[1fr_2fr]">
        <div className="space-y-4">
          <CompaniesPanel identity={identity} companies={companies.data ?? []} picked={company} onPick={(c) => setCompany(company === c.name ? "" : c.name)} />
          <Panel title={company ? `Postings: ${company}` : "Postings"} actions={editor && <button className="btn-primary" onClick={() => setOpen({ key: `new-${Date.now()}`, posting: null })}>New posting</button>}>
            {list.length === 0 ? (
              <EmptyState>No postings{company ? ` for ${company}` : ""} yet.</EmptyState>
            ) : (
              <ul className="divide-y divide-gray-200 text-sm">
                {list.map((p) => (
                  <li key={p.posting_id} className="py-1">
                    <button className="text-left underline" onClick={() => edit(p.posting_id)}>
                      {p.company}: {p.title}
                    </button>
                    <span className="block text-xs text-gray-700">
                      v{p.version} · {p.status} · threshold {FIXED_THRESHOLD} · {p.visible_to_students ? "visible" : "hidden"} to students · closes {p.valid_until ?? "–"} · {p.n_skills} skills
                    </span>
                  </li>
                ))}
              </ul>
            )}
          </Panel>
        </div>
        {open ? (
          <PostingEditor key={open.key} identity={identity} posting={open.posting} companies={companies.data ?? []} initialCompany={company} onSaved={() => undefined} />
        ) : (
          <EmptyState>Choose a posting{editor ? " or create one" : ""}.</EmptyState>
        )}
      </div>
      {validation.data && <ValidationResult v={validation.data} />}
    </div>
  );
}
