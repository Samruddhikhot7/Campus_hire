// Upload (drag and drop or a file picker), live parsing progress over server-sent events, and
// the parsed profile as editable cards the student confirms before any analysis, and the timeline
// of résumé versions.
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import { Link } from "react-router-dom";

import type { ProfileItemOut, ProfilePatch, SkillOut, UploadAccepted } from "../../api/schema";
import { call } from "../client";
import { keys, useResumes } from "../queries";
import { stream } from "../sse";
import type { Job, ProfileOut, ResumeOut } from "../types";
import { Card, Empty, ErrorState, Loading, Notice, PageTitle } from "../ui";
import { day, parseWord, soften } from "../words";

// Student uploads are PDF only (CLAUDE.md rule 13); the API answers 415 for anything else.
const ACCEPT = ".pdf,application/pdf";
const isPdf = (f: File) => f.type === "application/pdf" || f.name.toLowerCase().endsWith(".pdf");

const GROUPS: [string, string][] = [
  ["education", "Academic details"],
  ["project", "Projects"],
  ["internship", "Internships"],
  ["certification", "Certifications"],
  ["achievement", "Achievements"],
];

const FIELD_LABELS: Record<string, string> = {
  institution: "Institution",
  degree: "Degree",
  field_of_study: "Field of study",
  start: "Start (YYYY or YYYY-MM)",
  end: "End (YYYY, YYYY-MM or present)",
  date: "Date (YYYY or YYYY-MM)",
  cgpa: "CGPA (10-point scale)",
  tenth_percentage: "10th percentage",
  twelfth_percentage: "12th percentage",
  entrance_percentile: "Entrance percentile",
  branch: "Branch",
  graduation_year: "Graduation year",
  title: "Title",
  technologies: "Technologies (comma separated)",
  description: "Description",
  links: "Links (comma separated)",
  organisation: "Organisation",
  role: "Role",
  issuer: "Issuer",
};
const NUMERIC = new Set(["cgpa", "tenth_percentage", "twelfth_percentage", "entrance_percentile", "graduation_year"]);
const LISTS = new Set(["technologies", "links"]);

type Field = { value: unknown; flagged?: boolean; confidence?: number };
type Fields = Record<string, Field>;

function show(v: unknown): string {
  if (Array.isArray(v)) return v.join(", ");
  return v === null || v === undefined ? "" : String(v);
}

function parseValue(name: string, text: string): unknown {
  if (text.trim() === "") return null;
  if (NUMERIC.has(name)) return Number(text);
  if (LISTS.has(name))
    return text
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);
  return text;
}

// ----------------------------------------------------------------------------- upload

function Upload({ onDone }: { onDone: () => void }) {
  const [drag, setDrag] = useState(false);
  const [progress, setProgress] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const abort = useRef<AbortController | null>(null);
  useEffect(() => () => abort.current?.abort(), []);

  async function follow(accepted: UploadAccepted) {
    abort.current = new AbortController();
    let last: Job | null = null;
    try {
      await stream(
        accepted.events_url,
        (e) => {
          if (e.event === "status") {
            last = e.data as Job;
            setProgress(`Your résumé is ${parseWord(last.status)}…`);
          }
        },
        abort.current.signal,
      );
    } catch {
      // The stream is unavailable (a proxy, an old browser): poll the job instead.
      for (let i = 0; i < 120 && !(last && ["succeeded", "failed"].includes((last as Job).status)); i++) {
        last = await call<Job>("getJobApiV1JobsJobIdGet", { params: { job_id: accepted.job_id } });
        setProgress(`Your résumé is ${parseWord(last.status)}…`);
        await new Promise((r) => setTimeout(r, 1500));
      }
    }
    return last as Job | null;
  }

  async function send(file: File) {
    setError(null);
    if (!isPdf(file)) {
      setProgress(null);
      setError(new Error("Please upload your résumé as a PDF."));
      return;
    }
    setProgress("Uploading…");
    try {
      const form = new FormData();
      form.append("file", file);
      const accepted = await call<UploadAccepted>("uploadResumeApiV1ResumesPost", { form, headers: { "Idempotency-Key": crypto.randomUUID() } });
      setProgress("Uploaded. Waiting for the reader…");
      const job = await follow(accepted);
      setProgress(job?.status === "succeeded" ? "Your résumé has been read. Check the profile below." : `Your résumé ${parseWord(job?.status ?? "queued")}${job?.error ? ` (${soften(job.error)})` : ""}.`);
      onDone();
    } catch (e) {
      setProgress(null);
      setError(e);
    }
  }

  return (
    <Card title="Upload a résumé" id="upload-title">
      <label
        htmlFor="resume-file"
        onDragOver={(e) => {
          e.preventDefault();
          setDrag(true);
        }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDrag(false);
          const f = e.dataTransfer.files[0];
          if (f) void send(f);
        }}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border-2 border-dashed p-6 text-center focus-within:outline focus-within:outline-2 focus-within:outline-blue-800 ${drag ? "border-blue-800 bg-blue-50" : "border-gray-400 bg-white"}`}
      >
        <span className="font-medium">Drop your résumé here, or choose a file</span>
        <span className="text-sm text-gray-700">PDF only. At most 5 MB.</span>
        <input
          id="resume-file"
          type="file"
          accept={ACCEPT}
          className="sr-only"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void send(f);
            e.target.value = "";
          }}
        />
      </label>
      <p role="status" aria-live="polite" className="mt-2 text-sm">
        {progress}
      </p>
      {error !== null && <ErrorState error={error} />}
    </Card>
  );
}

// ----------------------------------------------------------------------------- review

function ItemCard({ item, edits, onEdit, removed, onRemove }: { item: ProfileItemOut; edits: Record<string, string>; onEdit: (field: string, text: string) => void; removed: boolean; onRemove: (r: boolean) => void }) {
  const fields = ((item.data as { fields?: Fields }).fields ?? {}) as Fields;
  const names = Object.keys(fields).filter((n) => !n.endsWith("_original"));
  const academic = item.item_type === "education";
  return (
    <li className={`rounded border p-3 ${removed ? "border-gray-300 bg-gray-100 opacity-70" : "border-gray-300 bg-white"}`}>
      <div className="mb-2 flex flex-wrap items-center gap-2 text-xs">
        {item.confirmed_by_student ? (
          <span className="rounded bg-green-100 px-1.5 py-0.5 font-medium text-green-900">confirmed by you</span>
        ) : item.flagged ? (
          <span className="rounded bg-amber-100 px-1.5 py-0.5 font-medium text-amber-950">please check: low reading confidence</span>
        ) : (
          <span className="rounded bg-gray-100 px-1.5 py-0.5 text-gray-900">read with confidence {item.confidence.toFixed(2)}</span>
        )}
        {academic && <span className="rounded border border-gray-400 px-1.5 py-0.5 text-gray-900">as stated on your résumé (unverified)</span>}
        <button type="button" className="ml-auto text-sm text-blue-800 underline" onClick={() => onRemove(!removed)}>
          {removed ? "Keep this item" : "Remove this item"}
        </button>
      </div>
      {names.length === 0 && <p className="text-sm text-gray-700">No fields were read.</p>}
      <div className="grid gap-2 sm:grid-cols-2">
        {names.map((name) => {
          const f = fields[name];
          const id = `${item.id}-${name}`;
          const original = fields[`${name}_original`]?.value;
          return (
            <div key={name} className={name === "description" ? "sm:col-span-2" : ""}>
              <label htmlFor={id} className="block text-xs font-medium text-gray-800">
                {FIELD_LABELS[name] ?? name}
                {f.flagged && !item.confirmed_by_student && <span className="ml-1 text-amber-950">(check)</span>}
              </label>
              {name === "description" ? (
                <textarea id={id} className="input" rows={3} disabled={removed} value={edits[name] ?? show(f.value)} onChange={(e) => onEdit(name, e.target.value)} />
              ) : (
                <input
                  id={id}
                  className="input"
                  disabled={removed}
                  inputMode={NUMERIC.has(name) ? "decimal" : undefined}
                  value={edits[name] ?? show(f.value)}
                  onChange={(e) => onEdit(name, e.target.value)}
                />
              )}
              {original !== undefined && <p className="text-xs text-gray-700">read on the résumé as: {show(original)}</p>}
            </div>
          );
        })}
      </div>
    </li>
  );
}

function Review({ resume }: { resume: ResumeOut }) {
  const qc = useQueryClient();
  const profile = useQuery({
    queryKey: keys.profile(resume.id),
    queryFn: () => call<ProfileOut>("getProfileApiV1ResumesResumeIdProfileGet", { params: { resume_id: resume.id } }),
  });
  const taxonomy = useQuery({ queryKey: ["skills"], queryFn: () => call<SkillOut[]>("listSkillsApiV1SkillsGet"), staleTime: 3_600_000 });
  const [edits, setEdits] = useState<Record<string, Record<string, string>>>({});
  const [removedItems, setRemovedItems] = useState<Set<string>>(new Set());
  const [removedSkills, setRemovedSkills] = useState<Set<string>>(new Set());
  const [added, setAdded] = useState<string[]>([]);
  const [newSkill, setNewSkill] = useState("");

  const confirm = useMutation({
    mutationFn: () => {
      const p = profile.data as ProfileOut;
      const body: ProfilePatch = {
        items: p.items.map((i) =>
          removedItems.has(i.id) ? { id: i.id, remove: true } : { id: i.id, fields: Object.fromEntries(Object.entries(edits[i.id] ?? {}).map(([k, v]) => [k, parseValue(k, v)])) },
        ),
        skills: [...(p.skills ?? []).map((s) => ({ skill: s.skill, remove: removedSkills.has(s.skill) })), ...added.map((skill) => ({ skill }))],
      };
      return call<ProfileOut>("patchProfileApiV1ResumesResumeIdProfilePatch", { params: { resume_id: resume.id }, body });
    },
    onSuccess: (p) => {
      qc.setQueryData(keys.profile(resume.id), p);
      setEdits({});
      setRemovedItems(new Set());
      setRemovedSkills(new Set());
      setAdded([]);
    },
  });

  const known = useMemo(() => new Set((taxonomy.data ?? []).map((s) => s.canonical_name)), [taxonomy.data]);
  if (profile.isPending) return <Loading what="your parsed profile" />;
  if (profile.isError) return <ErrorState error={profile.error} retry={() => void profile.refetch()} />;
  const p = profile.data;
  const skills = p.skills ?? [];
  const allConfirmed = p.items.length > 0 && p.items.every((i) => i.confirmed_by_student) && skills.every((s) => s.confirmed_by_student);
  const dirty = Object.keys(edits).length > 0 || removedItems.size > 0 || removedSkills.size > 0 || added.length > 0;

  return (
    <div className="space-y-4">
      {allConfirmed && !dirty ? (
        <Notice>
          Your profile is confirmed. <Link to="/companies" className="underline">Choose a job to analyse</Link>
        </Notice>
      ) : (
        <Notice tone="warn">Check every card, correct anything that was misread, then confirm your profile. Analyses use only the confirmed profile.</Notice>
      )}
      {GROUPS.map(([type, title]) => {
        const group = p.items.filter((i) => i.item_type === type);
        return (
          <Card key={type} title={type === "education" ? `${title}: as stated on your résumé (unverified)` : title} id={`group-${type}`}>
            {group.length === 0 ? (
              <p className="text-sm text-gray-700">Nothing was read for this section.</p>
            ) : (
              <ul className="space-y-2">
                {group.map((i) => (
                  <ItemCard
                    key={i.id}
                    item={i}
                    edits={edits[i.id] ?? {}}
                    onEdit={(f, t) => setEdits((e) => ({ ...e, [i.id]: { ...(e[i.id] ?? {}), [f]: t } }))}
                    removed={removedItems.has(i.id)}
                    onRemove={(r) =>
                      setRemovedItems((s) => {
                        const n = new Set(s);
                        if (r) n.add(i.id);
                        else n.delete(i.id);
                        return n;
                      })
                    }
                  />
                ))}
              </ul>
            )}
          </Card>
        );
      })}
      <Card title="Skills" id="group-skills">
        <ul className="flex flex-wrap gap-2">
          {skills.map((s) => {
            const off = removedSkills.has(s.skill);
            return (
              <li key={s.skill} className={`flex items-center gap-1 rounded border px-2 py-1 text-sm ${off ? "border-gray-300 bg-gray-100 line-through" : "border-gray-400 bg-white"}`}>
                <span>{s.skill}</span>
                <span className="text-xs text-gray-700">{s.confirmed_by_student ? "· confirmed" : s.source === "student" ? "· added by you" : "· found in your résumé, please check"}</span>
                <button
                  type="button"
                  className="ml-1 rounded px-1 text-blue-800 underline"
                  aria-label={off ? `Keep ${s.skill}` : `Remove ${s.skill}`}
                  onClick={() =>
                    setRemovedSkills((x) => {
                      const n = new Set(x);
                      if (off) n.delete(s.skill);
                      else n.add(s.skill);
                      return n;
                    })
                  }
                >
                  {off ? "keep" : "remove"}
                </button>
              </li>
            );
          })}
          {added.map((s) => (
            <li key={s} className="rounded border border-blue-700 bg-blue-50 px-2 py-1 text-sm">
              {s} <span className="text-xs">· to add</span>
            </li>
          ))}
        </ul>
        <form
          className="mt-3 flex flex-wrap items-end gap-2"
          onSubmit={(e) => {
            e.preventDefault();
            if (known.has(newSkill) && !added.includes(newSkill) && !skills.some((s) => s.skill === newSkill)) setAdded((a) => [...a, newSkill]);
            setNewSkill("");
          }}
        >
          <div>
            <label htmlFor="new-skill" className="block text-xs font-medium">
              Add a skill (from the college skill list)
            </label>
            <input id="new-skill" list="skill-list" className="input" value={newSkill} onChange={(e) => setNewSkill(e.target.value)} />
            <datalist id="skill-list">
              {taxonomy.data?.map((s) => (
                <option key={s.id} value={s.canonical_name} />
              ))}
            </datalist>
          </div>
          <button className="btn-secondary" disabled={!known.has(newSkill)}>
            Add
          </button>
        </form>
      </Card>
      <div className="sticky bottom-0 border-t border-gray-300 bg-gray-50 py-3">
        <button className="btn-primary" onClick={() => confirm.mutate()} disabled={confirm.isPending || (allConfirmed && !dirty)}>
          {confirm.isPending ? "Saving…" : allConfirmed && !dirty ? "Profile confirmed" : "Confirm my profile"}
        </button>
        {confirm.isError && <ErrorState error={confirm.error} />}
      </div>
    </div>
  );
}

export default function ResumeScreen() {
  const resumes = useResumes();
  const qc = useQueryClient();
  const latest = resumes.data?.[0];
  return (
    <div className="space-y-4">
      <PageTitle>My Resume</PageTitle>
      <Upload onDone={() => void qc.invalidateQueries({ queryKey: keys.resumes })} />
      {resumes.isPending && <Loading what="your résumés" />}
      {resumes.isError && <ErrorState error={resumes.error} retry={() => void resumes.refetch()} />}
      {resumes.data?.length === 0 && <Empty>No résumé yet. Upload one above; you can upload a new version at any time.</Empty>}
      {latest && (
        <>
          <p className="text-sm">
            Latest version: {latest.file_type.toUpperCase()}, uploaded {day(latest.created_at)}, {parseWord(latest.parse_status)}
            {latest.parse_error ? ` (${soften(latest.parse_error)})` : ""}.
          </p>
          {latest.parse_warnings.length > 0 && <Notice tone="warn">{latest.parse_warnings.map(soften).join(" · ")}</Notice>}
          {latest.parse_status === "parsed" && <Review key={latest.id} resume={latest} />}
        </>
      )}
      {resumes.data && resumes.data.length > 0 && (
        <Card title="Résumé versions" id="versions-title">
          <ol className="relative space-y-2 border-l-2 border-gray-300 pl-4 text-sm">
            {resumes.data.map((r, i, all) => (
              <li key={r.id}>
                <time dateTime={r.created_at} className="text-xs text-gray-700">
                  {day(r.created_at)}
                </time>
                <p>
                  Version {all.length - i}
                  {i === 0 ? " (latest)" : ""}: {r.file_type.toUpperCase()}, {parseWord(r.parse_status)}
                </p>
              </li>
            ))}
          </ol>
        </Card>
      )}
    </div>
  );
}
