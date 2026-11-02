import { useCallback, useEffect, useState } from "react";

import { api, type AnnotationConfig, type AnnotationItem, type AnnotationResume, type Identity } from "../api";
import { ErrorNote, message, Panel } from "./common";

// Label each résumé with every role family it suits, and one primary role. Annotators work
// independently: other people's labels are never shown here.
export default function AnnotateRoles({ identity, config }: { identity: Identity; config: AnnotationConfig }) {
  const [items, setItems] = useState<AnnotationItem[]>([]);
  const [current, setCurrent] = useState<AnnotationResume | null>(null);
  const [roles, setRoles] = useState<string[]>([]);
  const [primary, setPrimary] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [saved, setSaved] = useState(false);
  const canEdit = identity.role === "admin_editor";

  const refresh = useCallback(() => {
    api<AnnotationItem[]>(identity, "/admin/annotations/resumes?task=role_labels")
      .then(setItems)
      .catch((e) => setError(message(e)));
  }, [identity]);
  useEffect(refresh, [refresh]);

  const open = async (id: string) => {
    setError(null);
    setSaved(false);
    try {
      const item = await api<AnnotationResume>(identity, `/admin/annotations/resumes/${id}`);
      setCurrent(item);
      setRoles((item.mine?.roles as string[] | undefined) ?? []);
      setPrimary((item.mine?.primary as string | null | undefined) ?? null);
    } catch (e) {
      setError(message(e));
    }
  };

  const toggle = (role: string) => {
    const next = roles.includes(role) ? roles.filter((r) => r !== role) : [...roles, role];
    setRoles(next);
    if (primary && !next.includes(primary)) setPrimary(null);
  };

  const save = async () => {
    if (!current) return;
    setError(null);
    try {
      await api(identity, "/admin/annotations", {
        method: "POST",
        body: JSON.stringify({ task: "role_labels", resume_id: current.resume_id, label: { roles, primary } }),
      });
      setSaved(true);
      refresh();
      const index = items.findIndex((i) => i.resume_id === current.resume_id);
      const next = items.slice(index + 1).find((i) => !i.mine);
      if (next) await open(next.resume_id);
    } catch (e) {
      setError(message(e));
    }
  };

  const done = items.filter((i) => i.mine).length;
  return (
    <div className="grid gap-4 md:grid-cols-[18rem_1fr]">
      <Panel title={`Résumés (${done}/${items.length} labelled by you)`}>
        <ul className="max-h-[70vh] overflow-y-auto text-sm">
          {items.map((i) => (
            <li key={i.resume_id}>
              <button
                className={`w-full rounded px-2 py-1 text-left hover:bg-gray-100 ${current?.resume_id === i.resume_id ? "bg-blue-50" : ""}`}
                onClick={() => open(i.resume_id)}
              >
                <span className="font-mono">{i.external_ref ?? i.resume_id.slice(0, 8)}</span>
                <span className="float-right text-gray-500">
                  {i.mine ? "✓ " : ""}
                  {i.n_annotators} ann.
                </span>
              </button>
            </li>
          ))}
        </ul>
      </Panel>
      <Panel title={current ? `Label ${current.external_ref ?? current.resume_id}` : "Pick a résumé"}>
        <ErrorNote error={error} />
        {current && (
          <>
            <fieldset className="mb-3">
              <legend className="mb-1 text-sm font-medium">Suits these role families (all that apply)</legend>
              <div className="flex flex-wrap gap-3">
                {config.roles.map((role) => (
                  <label key={role} className="flex items-center gap-1 text-sm">
                    <input type="checkbox" checked={roles.includes(role)} onChange={() => toggle(role)} disabled={!canEdit} />
                    {role}
                  </label>
                ))}
              </div>
            </fieldset>
            <label className="mb-3 block text-sm">
              Primary role{" "}
              <select
                className="ml-2 rounded border px-2 py-1"
                value={primary ?? ""}
                onChange={(e) => setPrimary(e.target.value || null)}
                disabled={!canEdit}
              >
                <option value="">(none)</option>
                {roles.map((r) => (
                  <option key={r}>{r}</option>
                ))}
              </select>
            </label>
            <button
              className="rounded bg-blue-600 px-3 py-1 text-white disabled:bg-gray-400"
              onClick={save}
              disabled={!canEdit}
              title={canEdit ? "" : "admin_editor role required"}
            >
              Save and next
            </button>
            {saved && <span className="ml-2 text-sm text-green-700">Saved.</span>}
            <pre className="mt-4 max-h-[55vh] overflow-y-auto whitespace-pre-wrap rounded bg-gray-50 p-3 text-sm">
              {current.text_masked}
            </pre>
            <p className="mt-1 text-xs text-gray-500">Guidelines {config.guidelines_version}. Text is masked.</p>
          </>
        )}
      </Panel>
    </div>
  );
}
