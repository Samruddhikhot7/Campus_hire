// The admin dashboard (/admin/*), behind role checks: admin_viewer reads (and sees no personal
// text); admin_editor also changes companies, postings and thresholds and runs actions.
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import { Navigate, NavLink, Route, Routes } from "react-router-dom";

import { api, type AnnotationConfig, type Identity, loadIdentity, type Role, saveIdentity } from "./api";
import { SCREENS } from "./admin/roles";
import Companies from "./admin/screens/Companies";
import Feedback from "./admin/screens/Feedback";
import Governance from "./admin/screens/Governance";
import Models from "./admin/screens/Models";
import Operations from "./admin/screens/Operations";
import Overview from "./admin/screens/Overview";
import RealCheck from "./admin/screens/RealCheck";
import Shortlist from "./admin/screens/Shortlist";
import Student from "./admin/screens/Student";
import { ErrorNote, message } from "./admin/ui";
import Agreement from "./screens/Agreement";
import AnnotateRoles from "./screens/AnnotateRoles";
import Experiments from "./screens/Experiments";
import RateFit from "./screens/RateFit";

export function makeAdminQueryClient() {
  return new QueryClient({ defaultOptions: { queries: { retry: 1, refetchOnWindowFocus: true, staleTime: 5_000 } } });
}

function DevIdentity({ onSet }: { onSet: (identity: Identity) => void }) {
  const [adminId, setAdminId] = useState<string>(() => crypto.randomUUID());
  const [role, setRole] = useState<Role>("admin_viewer");
  return (
    <main className="min-h-screen bg-gray-50 p-4">
      <form
        aria-label="Development sign-in"
        className="mx-auto mt-10 max-w-md space-y-3 rounded border border-gray-300 bg-white p-6"
        onSubmit={(e) => {
          e.preventDefault();
          const identity = { adminId, role };
          saveIdentity(identity);
          onSet(identity);
        }}
      >
        <h1 className="text-lg font-semibold">Development sign-in</h1>
        <p className="text-sm text-gray-800">
          Interim identity until authentication exists (needs DEV_AUTH_ENABLED=true). Each annotator keeps one id: it is the pseudonymous annotator code in every export.
        </p>
        <label className="block text-sm">
          Admin id
          <input className="input font-mono" value={adminId} onChange={(e) => setAdminId(e.target.value)} />
        </label>
        <label className="block text-sm">
          Role
          <select className="input" value={role} onChange={(e) => setRole(e.target.value as Role)}>
            <option value="admin_viewer">admin_viewer (read only)</option>
            <option value="admin_editor">admin_editor (can change and run)</option>
            <option value="student">student</option>
          </select>
        </label>
        <button className="btn-primary">Continue</button>
      </form>
    </main>
  );
}

function Annotation({ identity }: { identity: Identity }) {
  const [tab, setTab] = useState<"roles" | "ratings" | "agreement" | "experiments">("agreement");
  const [config, setConfig] = useState<AnnotationConfig | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api<AnnotationConfig>(identity, "/admin/annotations/config")
      .then(setConfig)
      .catch((e) => setError(message(e)));
  }, [identity]);
  const tabs = [
    ["agreement", "Agreement"],
    ["experiments", "Role study"],
    ...(identity.role === "admin_editor" ? [["roles", "Annotate roles"], ["ratings", "Rate fit"]] : []),
  ] as [typeof tab, string][];
  return (
    <div className="space-y-3">
      <div role="tablist" aria-label="Annotation" className="flex flex-wrap gap-1">
        {tabs.map(([k, label]) => (
          <button key={k} role="tab" aria-selected={tab === k} className={tab === k ? "btn-primary" : "btn-secondary"} onClick={() => setTab(k)}>
            {label}
          </button>
        ))}
      </div>
      <ErrorNote error={error} />
      {config && tab === "roles" && <AnnotateRoles identity={identity} config={config} />}
      {config && tab === "ratings" && <RateFit identity={identity} config={config} />}
      {tab === "agreement" && <Agreement identity={identity} />}
      {tab === "experiments" && <Experiments identity={identity} />}
    </div>
  );
}

export function AdminRoutes({ identity }: { identity: Identity }) {
  return (
    <Routes>
      <Route index element={<Navigate to="overview" replace />} />
      <Route path="overview" element={<Overview identity={identity} />} />
      <Route path="companies" element={<Companies identity={identity} />} />
      <Route path="shortlist" element={<Shortlist identity={identity} />} />
      <Route path="students/:studentId" element={<Student identity={identity} />} />
      <Route path="models" element={<Models identity={identity} />} />
      <Route path="real-data" element={<RealCheck identity={identity} />} />
      <Route path="feedback" element={<Feedback identity={identity} />} />
      <Route path="governance" element={<Governance identity={identity} />} />
      <Route path="operations" element={<Operations identity={identity} />} />
      <Route path="annotate" element={<Annotation identity={identity} />} />
      <Route path="*" element={<Navigate to="overview" replace />} />
    </Routes>
  );
}

export function AdminLayout({ identity, onSignOut, children }: { identity: Identity; onSignOut: () => void; children: React.ReactNode }) {
  return (
    <div className="min-h-screen bg-gray-50 font-sans text-gray-950">
      <a href="#admin-main" className="sr-only focus:not-sr-only focus:absolute focus:left-2 focus:top-2 focus:z-10 focus:rounded focus:bg-white focus:p-2">
        Skip to content
      </a>
      <header className="border-b border-gray-300 bg-white px-4 py-3">
        <div className="flex flex-wrap items-center gap-3">
          <h1 className="text-xl font-semibold">Campus Placement · Admin</h1>
          <span className="ml-auto text-sm text-gray-800">
            <span className="rounded bg-gray-200 px-1.5 py-0.5 font-medium">{identity.role === "admin_viewer" ? "admin_viewer (read only)" : identity.role}</span> <span className="font-mono">{identity.adminId.slice(0, 8)}</span>{" "}
            <button className="underline" onClick={onSignOut}>
              change
            </button>
          </span>
        </div>
        <nav aria-label="Admin" className="mt-2">
          <ul className="flex flex-wrap gap-1">
            {SCREENS.map((s) => (
              <li key={s.path}>
                <NavLink to={`/admin/${s.path}`} className={({ isActive }) => `block rounded px-3 py-1 text-sm ${isActive ? "bg-blue-800 text-white" : "bg-white text-gray-950 hover:bg-gray-100"}`}>
                  {s.label}
                </NavLink>
              </li>
            ))}
          </ul>
        </nav>
      </header>
      <main id="admin-main" className="mx-auto max-w-[110rem] p-4">
        {children}
      </main>
    </div>
  );
}

export default function App() {
  const [identity, setIdentity] = useState<Identity | null>(loadIdentity);
  const client = useMemo(makeAdminQueryClient, []);
  if (!identity) return <DevIdentity onSet={setIdentity} />;
  if (identity.role === "student")
    return (
      <main className="m-6 text-sm">
        <h1 className="text-lg font-semibold">Admin dashboard</h1>
        <p>
          The admin dashboard needs an admin role. Students use the student dashboard at{" "}
          <a className="underline" href="/">
            /
          </a>
          .{" "}
          <button className="underline" onClick={() => setIdentity(null)}>
            change identity
          </button>
        </p>
      </main>
    );
  return (
    <QueryClientProvider client={client}>
      <AdminLayout
        identity={identity}
        onSignOut={() => {
          client.clear(); // nothing from one identity is shown to the next
          setIdentity(null);
        }}
      >
        <AdminRoutes identity={identity} />
      </AdminLayout>
    </QueryClientProvider>
  );
}
